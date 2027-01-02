#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Pure-`onnxruntime` stateful KV/hybrid-state LLM backend for LiteNPU.

Supports:
  * Single-prompt context-managed runner (`LitenpuOrtRunner`) with CustomOp
    (`liblitenpu_ort.so`) and Plugin-EP (`liblitenpu_ort_ep.so`) execution,
    dynamic-M prefill/decode, optional HOST CPU IoBinding, opt-in ORT profiling,
    `inputs_embeds` sidecar resolution, hybrid conv/recurrent states, and
    Qwen3.5 multimodal vision + 3D MRoPE.
  * Persistent multi-turn backend (`OrtMultiTurnBackend`) with incremental KV
    caching, O(1) rollback (`OrtStateSnapshot`), host-RAM multi-slot KV/state
    export & import (`OrtKvSlotState`), and streaming `on_delta` callbacks.

Completely independent of `onnxruntime_genai` and `backend/genai.py`.
"""

from __future__ import annotations

from collections.abc import Set as AbstractSet
import contextlib
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Iterator, Sequence
from urllib.parse import unquote, urlparse

import numpy as np
import onnxruntime as ort

from litenpu.software.llm.backend.base import (
    BaseLlmRunner,
    BaseMultiTurnBackend,
    ChatImageRecord,
    OrtExecutionOptions,
    clean_prefix_token_count,
    compute_utf8_safe_delta,
    image_unsupported_hint,
    parse_cpu_affinity_spec,
    parse_ort_spin_flag,
    stream_holdback_chars,
    trim_stop_strings,
)
from litenpu.software.llm.common.sampling import (
    apply_logit_transforms_f64,
    is_greedy_sampling,
    sample_next_token as _common_sample_next_token,
    sample_token_greedy_fast,
    sample_token_with_config,
)
from litenpu.software.llm.common.telemetry import (
    collect_hw_fingerprint,
    query_device_telemetry,
    resolve_ep_plugin_path as _common_resolve_ep_plugin_path,
    sanitize_telemetry_path,
    scrub_paths_in_text,
    summarize_hw_telemetry_delta,
    summarize_ort_profile_json,
)
from litenpu.software.llm.common.tokenizer import (
    SPECIAL_STOP_TOKENS,
    detect_chat_template,
    encode_hf_ids,
    format_chat_prompt,
    load_hf_tokenizer,
)
from litenpu.software.llm.model.config import LlmModelConfig, load_llm_model_config
from litenpu.software.llm.model.registry import detect_model_adapter

EXECUTION_PROVIDERS: tuple[str, ...] = ("custom_op", "plugin_ep")
DEFAULT_EXECUTION_PROVIDER: str = "custom_op"
LITENPU_EP_NAME: str = "LiteNPUExecutionProvider"


# --------------------------------------------------------------------------- #
# ORT Plugin EP Helpers (Self-Contained — Zero `adapters/` Import)            #
# --------------------------------------------------------------------------- #


def _resolve_ep_plugin_path(
    ep_plugin_so: Path | str | None = None,
    *,
    plugin_path: Path | str | None = None,
    search_dirs: Sequence[Path | str] = (),
) -> Path:
    return _common_resolve_ep_plugin_path(
        ep_plugin_so,
        plugin_path=plugin_path,
        search_dirs=search_dirs,
    )


def _ensure_plugin_ep_registered(
    ep_plugin_so: Path | str,
    *,
    provider_name: str = LITENPU_EP_NAME,
) -> Any:
    existing = [d for d in ort.get_ep_devices() if d.ep_name == provider_name]
    if existing:
        return existing[0]
    p = Path(ep_plugin_so)
    if not p.is_file():
        raise FileNotFoundError(f"ORT Plugin EP library not found: {p}")
    ort.register_execution_provider_library(provider_name, str(p.resolve()))
    existing = [d for d in ort.get_ep_devices() if d.ep_name == provider_name]
    if not existing:
        raise RuntimeError(
            f"Registered '{provider_name}' but ort.get_ep_devices() found no device."
        )
    return existing[0]


def _create_plugin_ep_session(
    model_path: Path,
    *,
    ep_plugin_so: Path,
    ep_dev: Any,
    device_uri: str,
    engine_mask: int | str | None,
    fallback_policy: str | None,
    base_dir: Path,
    sess_options: ort.SessionOptions,
) -> ort.InferenceSession:
    del ep_plugin_so
    opts: dict[str, str] = {
        "device_uri": str(device_uri),
        "base_dir": str(base_dir.resolve()),
    }
    if engine_mask is not None and str(engine_mask).strip():
        opts["engine_mask"] = (
            hex(engine_mask) if isinstance(engine_mask, int) else str(engine_mask).strip()
        )
    if fallback_policy is not None and str(fallback_policy).strip():
        opts["fallback_policy"] = str(fallback_policy).strip()
    sess_options.add_provider_for_devices([ep_dev], opts)
    return ort.InferenceSession(str(model_path), sess_options=sess_options)


# --------------------------------------------------------------------------- #
# Token Sampling Delegates                                                    #
# --------------------------------------------------------------------------- #


def sample_next_token(
    logits: np.ndarray,
    generated_ids: Sequence[int],
    *,
    temperature: float = 0.0,
    top_p: float = 0.9,
    top_k: int = 0,
    repetition_penalty: float = 1.1,
    rng: np.random.Generator | None = None,
) -> int:
    return _common_sample_next_token(
        logits,
        generated_ids,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        repetition_window=64,
        rng=rng,
    )


def _is_greedy_sampling(cfg: Any, *, do_sample: bool | None = None) -> bool:
    return is_greedy_sampling(
        temperature=float(getattr(cfg, "temperature", 0.0)),
        top_k=int(getattr(cfg, "top_k", 0)),
        do_sample=do_sample,
    )


def _apply_logit_transforms_f64(
    logits: np.ndarray,
    recent_ids: Sequence[int],
    cfg: Any,
    *,
    banned_token_ids: Sequence[int] | AbstractSet[int] | None = None,
    logit_mask: np.ndarray | None = None,
) -> np.ndarray:
    return apply_logit_transforms_f64(
        logits,
        recent_ids,
        repetition_penalty=float(getattr(cfg, "repetition_penalty", 1.0)),
        repetition_window=int(getattr(cfg, "repetition_window", 128)),
        banned_token_ids=banned_token_ids,
        logit_mask=logit_mask,
    )


def _sample_token_greedy_fast(
    logits: np.ndarray,
    recent_ids: Sequence[int],
    cfg: Any,
    *,
    banned_token_ids: Sequence[int] | AbstractSet[int] | None = None,
    logit_mask: np.ndarray | None = None,
) -> int:
    return sample_token_greedy_fast(
        logits,
        recent_ids,
        repetition_penalty=float(getattr(cfg, "repetition_penalty", 1.0)),
        repetition_window=int(getattr(cfg, "repetition_window", 128)),
        banned_token_ids=banned_token_ids,
        logit_mask=logit_mask,
    )


def sample_token_ort(
    logits: np.ndarray,
    recent_ids: Sequence[int],
    cfg: Any,
    rng: np.random.Generator | None = None,
    *,
    do_sample: bool | None = None,
    banned_token_ids: Sequence[int] | AbstractSet[int] | None = None,
    logit_mask: np.ndarray | None = None,
) -> int:
    return sample_token_with_config(
        logits,
        recent_ids,
        cfg,
        rng,
        do_sample=do_sample,
        banned_token_ids=banned_token_ids,
        logit_mask=logit_mask,
    )


# --------------------------------------------------------------------------- #
# ORT Host Thread / CPU Affinity Helpers                                      #
# --------------------------------------------------------------------------- #


def apply_process_cpu_affinity(
    cpus: Sequence[int] | None,
) -> tuple[set[int] | None, dict[str, Any]]:
    """Best-effort apply 0-based process CPU affinity; never raises on OS/CPU limits.

    Returns `(previous_affinity_to_restore, status_dict)`.
    """
    if cpus is None:
        return None, {"requested": None, "applied": False, "warning": None}
    req = tuple(sorted(set(int(c) for c in cpus)))
    if not req:
        return None, {"requested": [], "applied": False, "warning": None}
    get_aff = getattr(os, "sched_getaffinity", None)
    set_aff = getattr(os, "sched_setaffinity", None)
    if not callable(get_aff) or not callable(set_aff):
        return None, {
            "requested": list(req),
            "applied": False,
            "warning": "os.sched_setaffinity unavailable on this platform",
        }
    try:
        prev = set(get_aff(0))
    except OSError as exc:
        return None, {
            "requested": list(req),
            "applied": False,
            "warning": f"sched_getaffinity failed: {exc}",
        }
    valid = tuple(c for c in req if c in prev)
    if not valid:
        return None, {
            "requested": list(req),
            "applied": False,
            "warning": f"requested CPUs {list(req)} unavailable in allowed set {sorted(prev)}",
        }
    try:
        set_aff(0, set(valid))
    except OSError as exc:
        return None, {
            "requested": list(req),
            "applied": False,
            "warning": f"sched_setaffinity failed: {exc}",
        }
    warn = None
    if len(valid) < len(req):
        dropped = [c for c in req if c not in prev]
        warn = f"dropped unavailable CPUs {dropped}; pinned to {list(valid)}"
    return prev, {
        "requested": list(req),
        "applied": True,
        "applied_cpus": list(valid),
        "warning": warn,
    }


def _format_ort_thread_affinities(
    cpus: Sequence[int],
    intra_threads: int,
) -> str | None:
    """Format 1-based ORT `session.intra_op_thread_affinities` for `intra_threads - 1` workers."""
    n_workers = int(intra_threads) - 1
    if n_workers <= 0 or not cpus:
        return None
    ordered = [int(c) for c in cpus if int(c) >= 0]
    if not ordered:
        return None
    worker_ids = [
        str(ordered[(i + 1) % len(ordered)] + 1) for i in range(n_workers)
    ]
    return ";".join(worker_ids)


def apply_ort_session_options(
    so: Any,
    opts: OrtExecutionOptions | None,
    *,
    effective_intra_threads: int | None = None,
    allowed_cpus: AbstractSet[int] | None = None,
) -> dict[str, Any]:
    """Apply explicit `OrtExecutionOptions` onto `so` gracefully (no-op when default)."""
    status: dict[str, Any] = {
        "is_default": bool(opts is None or opts.is_default),
        "intra_op_num_threads": getattr(so, "intra_op_num_threads", None),
        "inter_op_num_threads": getattr(so, "inter_op_num_threads", None),
        "allow_spinning": None,
        "intra_op_thread_affinities": None,
        "warnings": [],
    }
    if opts is None or opts.is_default:
        return status

    if opts.intra_op_num_threads is not None:
        so.intra_op_num_threads = max(1, int(opts.intra_op_num_threads))
        status["intra_op_num_threads"] = int(so.intra_op_num_threads)
    if opts.inter_op_num_threads is not None:
        so.inter_op_num_threads = max(1, int(opts.inter_op_num_threads))
        status["inter_op_num_threads"] = int(so.inter_op_num_threads)

    add_cfg = getattr(so, "add_session_config_entry", None)
    if opts.allow_spinning is not None:
        spin_val = "1" if opts.allow_spinning else "0"
        if callable(add_cfg):
            applied_spin = True
            for key in ("session.intra_op.allow_spinning", "session.inter_op.allow_spinning"):
                try:
                    add_cfg(key, spin_val)
                except Exception as exc:
                    applied_spin = False
                    status["warnings"].append(f"{key} unsupported: {exc}")
            if applied_spin:
                status["allow_spinning"] = bool(opts.allow_spinning)
        else:
            status["warnings"].append("SessionOptions.add_session_config_entry unavailable")

    if opts.cpu_affinity is not None:
        if allowed_cpus is None:
            get_aff = getattr(os, "sched_getaffinity", None)
            if callable(get_aff):
                try:
                    avail: AbstractSet[int] = set(get_aff(0))
                except OSError:
                    avail = set(range(os.cpu_count() or 1))
            else:
                avail = set(range(os.cpu_count() or 1))
        else:
            avail = {int(c) for c in allowed_cpus}
        valid_cpus = tuple(c for c in opts.cpu_affinity if c in avail)
        if not valid_cpus:
            status["warnings"].append(
                f"cpu_affinity {list(opts.cpu_affinity)} unavailable on host; skipping ORT thread affinity"
            )
        else:
            intra_n = (
                int(effective_intra_threads)
                if effective_intra_threads is not None
                else int(getattr(so, "intra_op_num_threads", 1) or 1)
            )
            aff_str = _format_ort_thread_affinities(valid_cpus, intra_n)
            if aff_str is not None:
                if callable(add_cfg):
                    try:
                        add_cfg("session.intra_op_thread_affinities", aff_str)
                        status["intra_op_thread_affinities"] = aff_str
                    except Exception as exc:
                        status["warnings"].append(
                            f"session.intra_op_thread_affinities unsupported: {exc}"
                        )
                else:
                    status["warnings"].append(
                        "SessionOptions.add_session_config_entry unavailable"
                    )
    return status


# --------------------------------------------------------------------------- #
# Stateful KV / Hybrid-State Graph Inspection & Position Helpers              #
# --------------------------------------------------------------------------- #

_ORT_TYPE_TO_NP: dict[str, Any] = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(int16)": np.int16,
    "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8,
    "tensor(bool)": np.bool_,
}


def _ort_type_to_np(type_name: str | None, default: Any = np.float32) -> np.dtype:
    return np.dtype(_ORT_TYPE_TO_NP.get(str(type_name or ""), default))


_FIXED_STATE_MARKERS: tuple[str, ...] = (
    "past_conv",
    "past_recurrent",
    "conv_state",
    "recurrent_state",
    "ssm_state",
    "linear_state",
)

_NON_STATE_INPUT_NAMES: frozenset[str] = frozenset(
    {
        "input_ids",
        "inputs_embeds",
        "attention_mask",
        "position_ids",
        "cache_position",
        "use_cache_branch",
        "num_logits_to_keep",
    }
)


def is_state_input_name(input_name: str) -> bool:
    """Return True for stateful graph inputs (`past*`, `*_state`, `*.state`)."""
    low = str(input_name).strip().lower()
    if low in _NON_STATE_INPUT_NAMES:
        return False
    return (
        "past" in low
        or low.endswith("_state")
        or low.endswith(".state")
        or "conv_state" in low
        or "recurrent_state" in low
        or "ssm_state" in low
    )


def is_fixed_state_name(input_name: str) -> bool:
    """Return True for non-token-sliceable recurrent/conv hybrid states."""
    low = str(input_name).lower()
    if "past_key_values" in low:
        return False
    if any(marker in low for marker in _FIXED_STATE_MARKERS):
        return True
    if "key" in low or "value" in low:
        return False
    return any(tok in low for tok in ("recurrent", "conv", "ssm"))


def _symbolic_dim_is_sequence(input_name: str, axis: int, dim: Any) -> bool:
    if "past_key_values" in str(input_name).lower() and axis == 2:
        return True
    if not isinstance(dim, str):
        return False
    low = dim.lower()
    return ("seq" in low) or ("past" in low)


def infer_state_initial_shape(
    input_name: str,
    shape: Sequence[Any] | None,
    *,
    fallback_n_kv: int | None = None,
    fallback_head_dim: int | None = None,
) -> tuple[int, ...]:
    """Infer zero-token initial shape for a past-state input from ORT metadata."""
    if not shape:
        if is_fixed_state_name(input_name):
            return ()
        n_kv = int(fallback_n_kv) if fallback_n_kv else 1
        head_dim = int(fallback_head_dim) if fallback_head_dim else 1
        return (1, n_kv, 0, head_dim)
    fixed = is_fixed_state_name(input_name)
    dims: list[int] = []
    for axis, raw_dim in enumerate(shape):
        if isinstance(raw_dim, (int, np.integer)):
            dims.append(max(0, int(raw_dim)))
            continue
        is_dyn = (not fixed) and _symbolic_dim_is_sequence(input_name, axis, raw_dim)
        dims.append(0 if is_dyn else 1)
    return tuple(dims)


def infer_state_dynamic_axis(
    input_name: str,
    shape: Sequence[Any] | None,
    initial_shape: Sequence[int],
) -> int | None:
    """Return the token-length axis for sliceable KV states, or None for fixed states."""
    if is_fixed_state_name(input_name):
        return None
    raw_shape = list(shape or [])
    for axis, raw_dim in enumerate(raw_shape):
        if isinstance(raw_dim, str) and _symbolic_dim_is_sequence(input_name, axis, raw_dim):
            return axis
    if "past_key_values" in str(input_name).lower() and len(initial_shape) >= 3:
        return 2
    if len(initial_shape) >= 3:
        return 2
    return None


def resolve_present_output_name(input_name: str, output_names: Sequence[str]) -> str | None:
    """Map a `past_*` state input name to its corresponding `present*` output name."""
    out_set = set(output_names)
    candidates: list[str] = []
    if input_name.startswith("past_key_values."):
        suffix = input_name[len("past_key_values."):]
        candidates.append(f"present.{suffix}")
        candidates.append(f"present_key_values.{suffix}")
    elif input_name.startswith("past_conv."):
        suffix = input_name[len("past_conv."):]
        candidates.append(f"present_conv.{suffix}")
    elif input_name.startswith("past_recurrent."):
        suffix = input_name[len("past_recurrent."):]
        candidates.append(f"present_recurrent.{suffix}")
    generic = input_name.replace("past", "present", 1)
    if generic not in candidates:
        candidates.append(generic)
    for cand in candidates:
        if cand in out_set:
            return cand
    return None


@dataclass(frozen=True)
class StateSpec:
    """Generic metadata for one stateful `past_*` input / `present*` output pair."""

    input_name: str
    output_name: str
    output_idx: int
    dtype: np.dtype
    init_shape: tuple[int, ...]
    dynamic_len_axis: int | None

    @property
    def is_sliceable(self) -> bool:
        return self.dynamic_len_axis is not None

    @property
    def is_fixed(self) -> bool:
        return self.dynamic_len_axis is None

    @property
    def name(self) -> str:
        return self.input_name

    @property
    def past_name(self) -> str:
        return self.input_name

    @property
    def present_name(self) -> str:
        return self.output_name

    @property
    def shape(self) -> tuple[int, ...]:
        return self.init_shape

    @property
    def initial_shape(self) -> tuple[int, ...]:
        return self.init_shape

    @property
    def dynamic_axis(self) -> int | None:
        return self.dynamic_len_axis


def build_state_specs(
    inputs: Sequence[Any],
    output_names: Sequence[str],
    *,
    logits_out_idx: int = 0,
    fallback_n_kv: int | None = None,
    fallback_head_dim: int | None = None,
) -> list[StateSpec]:
    """Build generic `StateSpec`s for every ORT graph input representing past state."""
    out_name_to_idx = {str(nm): i for i, nm in enumerate(output_names)}
    non_logits_outs = [i for i, _ in enumerate(output_names) if i != int(logits_out_idx)]
    used_out_indices: set[int] = set()
    specs: list[StateSpec] = []
    fallback_cursor = 0
    for inp in inputs:
        nm = str(getattr(inp, "name", ""))
        if not is_state_input_name(nm):
            continue
        resolved_name = resolve_present_output_name(nm, output_names)
        if resolved_name is not None:
            out_idx = int(out_name_to_idx[resolved_name])
            used_out_indices.add(out_idx)
        else:
            out_idx = -1
            while fallback_cursor < len(non_logits_outs):
                cand = int(non_logits_outs[fallback_cursor])
                fallback_cursor += 1
                if cand not in used_out_indices:
                    out_idx = cand
                    break
            if out_idx < 0:
                raise ValueError(
                    f"No matching output tensor found for state input '{nm}' "
                    f"(outputs={list(output_names)})."
                )
            resolved_name = str(output_names[out_idx])
            used_out_indices.add(out_idx)
        shape = tuple(getattr(inp, "shape", None) or ())
        init_shape = infer_state_initial_shape(
            nm, shape, fallback_n_kv=fallback_n_kv, fallback_head_dim=fallback_head_dim
        )
        dyn_axis = infer_state_dynamic_axis(nm, shape, init_shape)
        dtype = _ort_type_to_np(getattr(inp, "type", None), np.float32)
        specs.append(
            StateSpec(
                input_name=nm,
                output_name=resolved_name,
                output_idx=out_idx,
                dtype=dtype,
                init_shape=init_shape,
                dynamic_len_axis=dyn_axis,
            )
        )
    return specs


def build_text_position_ids(
    past_len: int,
    seq_len: int,
    *,
    dtype: Any = np.int64,
    rank: int = 2,
    batch: int = 1,
) -> np.ndarray:
    """Build token positions matching 2D `[B,S]` or 3D M-RoPE `[3,B,S]` graph inputs."""
    pos = np.arange(int(past_len), int(past_len) + int(seq_len), dtype=dtype)
    if rank <= 1:
        return pos
    if rank == 2:
        return np.broadcast_to(pos.reshape(1, int(seq_len)), (int(batch), int(seq_len))).copy()
    return np.broadcast_to(
        pos.reshape(1, 1, int(seq_len)),
        (3, int(batch), int(seq_len)),
    ).copy()


def prepare_position_ids(
    position_ids: Any,
    *,
    rank: int,
    past_len: int,
    seq_len: int,
    dtype: Any = np.int64,
    batch: int = 1,
) -> np.ndarray:
    """Normalize caller-supplied 1D/2D/3D positions to the graph input rank."""
    del past_len, seq_len, batch
    arr = np.asarray(position_ids)
    if arr.ndim == 3:
        if rank >= 3:
            return np.ascontiguousarray(arr.astype(dtype, copy=False))
        return np.ascontiguousarray(arr[0].astype(dtype, copy=False))
    if arr.ndim == 2:
        if rank >= 3:
            if arr.shape[0] == 3:
                return np.ascontiguousarray(arr[:, None, :].astype(dtype, copy=False))
            return (
                np.broadcast_to(
                    arr.reshape(1, arr.shape[0], arr.shape[1]),
                    (3, arr.shape[0], arr.shape[1]),
                )
                .copy()
                .astype(dtype, copy=False)
            )
        return np.ascontiguousarray(arr.astype(dtype, copy=False))
    if arr.ndim == 1:
        if rank <= 1:
            return arr.astype(dtype, copy=False)
        if rank == 2:
            return arr.reshape(1, -1).astype(dtype, copy=False)
        return (
            np.broadcast_to(
                arr.reshape(1, 1, arr.shape[0]),
                (3, 1, arr.shape[0]),
            )
            .copy()
            .astype(dtype, copy=False)
        )
    raise ValueError(f"Unsupported position_ids rank {arr.ndim}; expected 1D/2D/3D.")


# --------------------------------------------------------------------------- #
# Lazy Vision Module Loader                                                   #
# --------------------------------------------------------------------------- #


def _load_qwen35_vision_module() -> Any:
    from litenpu.software.llm.model import qwen35_vision as _qvis

    return _qvis


# --------------------------------------------------------------------------- #
# Stateful KV-Cache Pure-ORT Runner                                           #
# --------------------------------------------------------------------------- #


class LitenpuOrtRunner(BaseLlmRunner):
    """Context-managed pure-`onnxruntime` LLM runner reusing one resident FPGA session."""

    engine: str = "onnxruntime"

    def __init__(
        self,
        bundle_dir: Path,
        plugin_so: Path | None,
        uri: str = "npu://",
        *,
        intra_op_num_threads: int | None = None,
        hw_dir: Path | None = None,
        enable_ort_profile: bool = False,
        ort_profile_dir: Path | None = None,
        use_host_iobinding: bool = False,
        execution_provider: str = DEFAULT_EXECUTION_PROVIDER,
        ep_plugin_so: Path | None = None,
        engine_mask: int | str | None = None,
        fallback_policy: str | None = None,
    ) -> None:
        if execution_provider not in EXECUTION_PROVIDERS:
            raise ValueError(
                f"Unsupported execution_provider={execution_provider!r}; "
                f"expected one of {EXECUTION_PROVIDERS}."
            )
        self.bundle_dir = Path(bundle_dir)
        self.execution_provider: str = str(execution_provider)
        self.engine_mask: int | str | None = engine_mask
        self.fallback_policy: str | None = fallback_policy
        self.ep_dev: Any = None
        if self.execution_provider == "custom_op":
            if plugin_so is None:
                raise ValueError("plugin_so is required when execution_provider='custom_op'.")
            self.plugin_so: Path | None = Path(plugin_so)
            self.ep_plugin_so: Path | None = None
            self.lib_so = self.plugin_so.parent / "liblitenpu.so"
        else:
            self.plugin_so = Path(plugin_so) if plugin_so is not None else None
            self.ep_plugin_so = _resolve_ep_plugin_path(
                ep_plugin_so,
                plugin_path=self.plugin_so,
                search_dirs=(self.bundle_dir,),
            )
            cand_lib = self.ep_plugin_so.parent / "liblitenpu.so"
            if not cand_lib.is_file() and self.plugin_so is not None:
                cand_lib = self.plugin_so.parent / "liblitenpu.so"
            self.lib_so = cand_lib
        self.uri = str(uri)
        self.hw_dir: Path | None = Path(hw_dir) if hw_dir is not None else None
        self.enable_ort_profile: bool = bool(enable_ort_profile)
        self.ort_profile_dir: Path | None = (
            Path(ort_profile_dir) if ort_profile_dir is not None else None
        )
        # Opt-in A2.4 experiment (default OFF): HOST CPU IoBinding only (NOT
        # device zero-copy; device-resident IoBinding belongs strictly to Stage
        # 3B ORT >= 1.23 Plugin EP).
        self.use_host_iobinding: bool = bool(use_host_iobinding)
        self._host_iobinding: Any = None
        self._host_iobinding_inputs: dict[str, np.ndarray] = {}
        self._host_iobinding_owned: set[str] = set()
        self._attn_mask_buf: np.ndarray | None = None
        self._scalar_feed_cache: dict[tuple[str, Any], np.ndarray] = {}
        self._resolved_ort_profile_dir: Path | None = None
        self._ort_profile_active: bool = False
        self.ort_profile_path: Path | None = None
        self.ort_profile_error: str | None = None
        self.ort_profile_summary: dict[str, Any] | None = None
        self.hw_fingerprint: dict[str, Any] | None = None
        self.intra_op_num_threads = (
            int(intra_op_num_threads)
            if intra_op_num_threads is not None
            else min(4, os.cpu_count() or 1)
        )
        self.manifest = json.loads(
            (self.bundle_dir / "llm_manifest.json").read_text(encoding="utf-8")
        )
        self.lcfg = self.manifest["llm_config"]
        try:
            self.model_config: LlmModelConfig = load_llm_model_config(self.bundle_dir)
        except Exception:
            self.model_config = LlmModelConfig.from_manifest_dict(self.lcfg)
        self.model_adapter = detect_model_adapter(
            self.bundle_dir, model_config=self.model_config
        )
        self.n_layers = int(self.lcfg["num_hidden_layers"])
        self.n_kv = int(self.lcfg["num_key_value_heads"])
        self.head_dim = int(self.lcfg["head_dim"])
        self.eos_ids: set[int] = set(int(x) for x in self.lcfg["eos_token_ids"])

        self.tok = load_hf_tokenizer(self.bundle_dir / "tokenizer.json")
        for special in SPECIAL_STOP_TOKENS:
            tid = self.tok.token_to_id(special)
            if tid is not None:
                self.eos_ids.add(int(tid))

        self.sess: ort.InferenceSession | None = None
        self.out_names: list[str] = []
        self.logits_out_idx: int = 0
        self.in_meta: dict[str, Any] = {}
        self.state_specs: list[StateSpec] = []
        self.embed_mode: str = "input_ids"
        self.embed_model_path: Path | None = None
        self.embed_sess: ort.InferenceSession | None = None
        self._embed_input_name: str | None = None
        self._embed_input_dtype: np.dtype = np.dtype(np.int64)
        self._embed_input_rank: int = 2
        self._embed_output_name: str | None = None
        self._embed_target_dtype: np.dtype = np.dtype(np.float32)
        self.num_logits_to_keep_value: int = 1
        self.load_s = 0.0
        self.vram_allocated_mib: float | None = None
        self.vram_total_mib: float | None = None
        self.device_name: str | None = None
        self._prev_uri: str | None = None
        self._prev_pkg_dir: str | None = None
        self.vision_encoder: Any = None
        self.vision_model_path: Path | None = None
        self._fallback_vision_adapter: Any = None
        self._vision_feature_cache: dict[tuple[Any, ...], tuple[Any, np.ndarray]] = {}

    def query_hw_telemetry(self) -> dict[str, Any] | None:
        return query_device_telemetry(self.lib_so, self.uri)

    def __enter__(self) -> LitenpuOrtRunner:
        tele_before = query_device_telemetry(self.lib_so, self.uri)
        self._prev_uri = os.environ.get("LITENPU_DEVICE_URI")
        self._prev_pkg_dir = os.environ.get("LITENPU_ORT_PKG_DIR")
        if self.execution_provider == "custom_op":
            os.environ["LITENPU_DEVICE_URI"] = self.uri
            os.environ["LITENPU_ORT_PKG_DIR"] = str(self.bundle_dir / "pkgs")
        try:
            return self._enter_open(tele_before)
        except Exception:
            self.close()
            raise

    def _configure_ort_profiling(self, so: ort.SessionOptions) -> None:
        """Enable opt-in ORT profiling on `so`; non-fatal on setup errors."""
        prof_dir: Path | None = None
        try:
            if self.ort_profile_dir is not None:
                prof_dir = Path(self.ort_profile_dir)
            else:
                from litenpu.common import get_build_dir

                prof_dir = get_build_dir("verify", "ort_profiles")
            if prof_dir.exists() and not prof_dir.is_dir():
                raise NotADirectoryError(
                    f"ORT profile directory path is not a directory: {prof_dir.name}"
                )
            prof_dir.mkdir(parents=True, exist_ok=True)
            if not os.access(prof_dir, os.W_OK):
                raise PermissionError(
                    f"ORT profile directory is not writable: {prof_dir.name}"
                )
            self._resolved_ort_profile_dir = prof_dir
            so.enable_profiling = True
            so.profile_file_prefix = str(prof_dir / "litenpu_ort_profile")
            self._ort_profile_active = True
        except Exception as exc:
            self._ort_profile_active = False
            self.ort_profile_error = scrub_paths_in_text(str(exc), (prof_dir,))
            try:
                so.enable_profiling = False
            except Exception:
                pass

    def end_ort_profiling(self) -> dict[str, Any] | None:
        """Finalize opt-in ORT profiling and return a portable summary (never raises)."""
        if not self.enable_ort_profile:
            return None
        if self.ort_profile_summary is not None:
            return self.ort_profile_summary
        if not self._ort_profile_active:
            self.ort_profile_summary = {
                "enabled": True,
                "status": "error",
                "error": self.ort_profile_error or "ORT profiling was not enabled",
                "profile_file": None,
            }
            return self.ort_profile_summary

        self._ort_profile_active = False
        try:
            if self.sess is None:
                raise RuntimeError("ORT session is not open")
            raw_prof_path = self.sess.end_profiling()
            if not raw_prof_path:
                raise RuntimeError("ORT end_profiling() returned an empty path")
            self.ort_profile_path = Path(str(raw_prof_path))
            self.ort_profile_summary = summarize_ort_profile_json(
                self.ort_profile_path,
                base_dir=self._resolved_ort_profile_dir,
            )
        except Exception as exc:
            self.ort_profile_error = scrub_paths_in_text(
                str(exc), (self._resolved_ort_profile_dir, self.ort_profile_path)
            )
            self.ort_profile_summary = {
                "enabled": True,
                "status": "error",
                "error": self.ort_profile_error,
                "profile_file": sanitize_telemetry_path(
                    self.ort_profile_path, base_dir=self._resolved_ort_profile_dir
                ),
            }
        return self.ort_profile_summary

    def _enter_open(self, tele_before: dict[str, Any] | None) -> LitenpuOrtRunner:
        t0 = time.monotonic()
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = max(1, int(self.intra_op_num_threads))
        so.inter_op_num_threads = 1
        if self.enable_ort_profile:
            self._configure_ort_profiling(so)
        model_path = self.bundle_dir / "model.onnx"
        if self.execution_provider == "plugin_ep":
            assert self.ep_plugin_so is not None
            resolved_model_path = model_path.resolve()
            self.ep_dev = _ensure_plugin_ep_registered(self.ep_plugin_so)
            self.sess = _create_plugin_ep_session(
                resolved_model_path,
                ep_plugin_so=self.ep_plugin_so,
                ep_dev=self.ep_dev,
                device_uri=self.uri,
                engine_mask=self.engine_mask,
                fallback_policy=self.fallback_policy,
                base_dir=resolved_model_path.parent,
                sess_options=so,
            )
        else:
            so.register_custom_ops_library(str(self.plugin_so))
            self.sess = ort.InferenceSession(
                str(model_path),
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )
        self.load_s = time.monotonic() - t0
        self.out_names = [o.name for o in self.sess.get_outputs()]
        out_name_to_idx = {nm: idx for idx, nm in enumerate(self.out_names)}
        self.logits_out_idx = out_name_to_idx.get("logits", 0)

        inputs = self.sess.get_inputs()
        self.in_meta = {inp.name: inp for inp in inputs}
        self.state_specs = build_state_specs(
            inputs,
            self.out_names,
            logits_out_idx=self.logits_out_idx,
            fallback_n_kv=self.n_kv,
            fallback_head_dim=self.head_dim,
        )
        if "input_ids" in self.in_meta:
            self.embed_mode = "input_ids"
        elif "inputs_embeds" in self.in_meta:
            self.embed_mode = "inputs_embeds"
            self._init_embed_session()
        else:
            raise RuntimeError(
                f"Model '{self.bundle_dir / 'model.onnx'}' exposes neither 'input_ids' nor "
                f"'inputs_embeds' (inputs={sorted(self.in_meta)})."
            )

        tele_loaded = query_device_telemetry(self.lib_so, self.uri)
        if tele_before and tele_loaded:
            self.device_name = tele_loaded["name"]
            self.vram_allocated_mib = round(
                (tele_loaded["mem_used_bytes"] - tele_before["mem_used_bytes"]) / (1024 * 1024),
                2,
            )
            self.vram_total_mib = round(tele_loaded["mem_total_bytes"] / (1024 * 1024), 1)
        self.hw_fingerprint = collect_hw_fingerprint(
            lib_so=self.lib_so,
            uri=self.uri,
            hw_dir=self.hw_dir,
            bundle_dir=self.bundle_dir,
            manifest=self.manifest,
        )
        return self

    def close(self) -> None:
        if self.enable_ort_profile and self.ort_profile_summary is None:
            self.end_ort_profiling()
        iob_inputs = getattr(self, "_host_iobinding_inputs", None)
        if isinstance(iob_inputs, dict):
            iob_inputs.clear()
        iob_owned = getattr(self, "_host_iobinding_owned", None)
        if isinstance(iob_owned, set):
            iob_owned.clear()
        if hasattr(self, "_host_iobinding"):
            self._host_iobinding = None
        if hasattr(self, "_attn_mask_buf"):
            self._attn_mask_buf = None
        sc_cache = getattr(self, "_scalar_feed_cache", None)
        if isinstance(sc_cache, dict):
            sc_cache.clear()
        self.sess = None
        self.embed_sess = None
        if self.vision_encoder is not None:
            self.vision_encoder.close()
        if self._fallback_vision_adapter is not None:
            self._fallback_vision_adapter.close()
        if self.model_adapter is not None:
            self.model_adapter.close()
        self._vision_feature_cache.clear()
        if self._prev_uri is None:
            os.environ.pop("LITENPU_DEVICE_URI", None)
        else:
            os.environ["LITENPU_DEVICE_URI"] = self._prev_uri
        if self._prev_pkg_dir is None:
            os.environ.pop("LITENPU_ORT_PKG_DIR", None)
        else:
            os.environ["LITENPU_ORT_PKG_DIR"] = self._prev_pkg_dir

    @property
    def has_fixed_states(self) -> bool:
        return any(spec.dynamic_len_axis is None for spec in self.state_specs)

    @property
    def kv_specs(self) -> list[tuple[str, int, Any, int, int]]:
        """Backward-compatible tuple view of sliceable KV state specs."""
        out: list[tuple[str, int, Any, int, int]] = []
        for spec in self.state_specs:
            if spec.dynamic_len_axis is None:
                continue
            n_kv = (
                int(spec.init_shape[1])
                if len(spec.init_shape) >= 2 and spec.init_shape[1] > 0
                else self.n_kv
            )
            h_d = (
                int(spec.init_shape[3])
                if len(spec.init_shape) >= 4 and spec.init_shape[3] > 0
                else self.head_dim
            )
            out.append((spec.input_name, spec.output_idx, spec.dtype, n_kv, h_d))
        return out

    def _resolve_embed_model_path(self) -> Path:
        manifest = self.manifest
        raw: Any = None
        containers: list[dict[str, Any]] = [manifest]
        for key in ("artifacts", "files", "models", "extra_models"):
            sub = manifest.get(key)
            if isinstance(sub, dict):
                containers.append(sub)
        for cont in containers:
            for key in (
                "embed_tokens_model",
                "embed_tokens",
                "embedding_model",
                "embed_model",
                "embed_path",
            ):
                if cont.get(key):
                    raw = cont[key]
                    break
            if raw is not None:
                break
        if raw is not None:
            if isinstance(raw, dict):
                for key in ("path", "file", "filename", "model", "name"):
                    if raw.get(key):
                        raw = raw[key]
                        break
                else:
                    raw = None
            if raw:
                raw_s = str(raw)
                p = Path(raw_s)
                candidates = [p] if p.is_absolute() else [self.bundle_dir / p, p]
                for cand in candidates:
                    if cand.is_file():
                        return cand
                base = self.bundle_dir / Path(raw_s).name
                if base.is_file():
                    return base
                raise FileNotFoundError(
                    f"Manifest embed_tokens_model '{raw_s}' was not found in bundle '{self.bundle_dir}'."
                )
        search_dirs = [
            self.bundle_dir,
            self.bundle_dir / "onnx",
            self.bundle_dir.parent / "onnx",
            self.bundle_dir.parent / "source" / "onnx",
            self.bundle_dir.parent.parent / "source" / "onnx",
        ]
        stem_low = str(self.manifest.get("source_onnx_name", "")).lower()
        for d in search_dirs:
            if not d.is_dir():
                continue
            for pattern in ("embed_tokens*.onnx", "embedding*.onnx", "embed*.onnx"):
                hits = sorted(p for p in d.glob(pattern) if p.is_file())
                if not hits:
                    continue
                for tag in ("q4f16", "fp16", "q4", "int8", "q8", "f32"):
                    if tag in stem_low:
                        for hit in hits:
                            if tag in hit.name.lower():
                                return hit
                        break
                return hits[0]
        raise FileNotFoundError(
            f"Model '{self.bundle_dir / 'model.onnx'}' expects 'inputs_embeds' but no "
            f"embedding sidecar ONNX was found. Place embed_tokens*.onnx (+ .onnx_data) "
            f"in '{self.bundle_dir}' or set manifest['embed_tokens_model']."
        )

    def _init_embed_session(self) -> None:
        path = self._resolve_embed_model_path()
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = max(1, int(self.intra_op_num_threads))
        so.inter_op_num_threads = 1
        try:
            sess = ort.InferenceSession(
                str(path), sess_options=so, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to load embedding sidecar '{path}': {exc}") from exc
        inps = sess.get_inputs()
        outs = sess.get_outputs()
        if not inps or not outs:
            raise RuntimeError(
                f"Embedding sidecar '{path}' must have at least one input and output."
            )
        in_meta = next((m for m in inps if m.name == "input_ids"), inps[0])
        out_meta = next((m for m in outs if m.name == "inputs_embeds"), outs[0])
        self.embed_model_path = path
        self.embed_sess = sess
        self._embed_input_name = str(in_meta.name)
        self._embed_input_dtype = _ort_type_to_np(getattr(in_meta, "type", None), np.int64)
        self._embed_input_rank = len(getattr(in_meta, "shape", None) or ())
        self._embed_output_name = str(out_meta.name)
        self._embed_target_dtype = _ort_type_to_np(
            getattr(self.in_meta.get("inputs_embeds"), "type", None), np.float32
        )

    def embed_token_ids(self, token_ids: Sequence[int]) -> np.ndarray:
        if (
            self.embed_sess is None
            or self._embed_input_name is None
            or self._embed_output_name is None
        ):
            raise RuntimeError(
                "Embedding sidecar session is not initialized; enter LitenpuOrtRunner first."
            )
        ids = np.asarray([int(t) for t in token_ids], dtype=self._embed_input_dtype)
        n_tok = int(ids.shape[0])
        feed_ids = ids if self._embed_input_rank <= 1 else ids.reshape(1, n_tok)
        out_arr = np.asarray(
            self.embed_sess.run([self._embed_output_name], {self._embed_input_name: feed_ids})[0]
        )
        if out_arr.ndim == 3:
            if out_arr.shape[0] != 1 or out_arr.shape[1] != n_tok:
                raise RuntimeError(
                    f"Embedding sidecar produced shape {out_arr.shape} for {n_tok} tokens; "
                    f"expected [1,{n_tok},H]."
                )
            emb = out_arr
        elif out_arr.ndim == 2 and out_arr.shape[0] == n_tok:
            emb = out_arr.reshape(1, n_tok, out_arr.shape[-1])
        elif out_arr.ndim == 2 and n_tok == 1 and out_arr.shape[0] == 1:
            emb = out_arr.reshape(1, 1, out_arr.shape[-1])
        else:
            raise RuntimeError(
                f"Embedding sidecar produced unsupported shape {out_arr.shape} for {n_tok} tokens."
            )
        return np.ascontiguousarray(emb.astype(self._embed_target_dtype, copy=False))

    def init_states(self) -> dict[str, np.ndarray]:
        return {
            spec.input_name: np.zeros(spec.init_shape, dtype=spec.dtype)
            for spec in self.state_specs
        }

    def apply_state_outputs(
        self, states: dict[str, np.ndarray], outputs: Sequence[np.ndarray]
    ) -> dict[str, np.ndarray]:
        next_states = dict(states)
        for spec in self.state_specs:
            if spec.output_idx < 0 or spec.output_idx >= len(outputs):
                raise ValueError(
                    f"State '{spec.input_name}' maps to missing output index {spec.output_idx}."
                )
            next_states[spec.input_name] = np.ascontiguousarray(outputs[spec.output_idx])
        return next_states

    def extract_logits(self, outputs: Sequence[np.ndarray]) -> np.ndarray:
        if not outputs:
            raise ValueError("ORT session returned no outputs.")
        arr = np.asarray(outputs[self.logits_out_idx])
        if arr.ndim == 3:
            if arr.shape[0] < 1 or arr.shape[1] < 1:
                raise ValueError(f"Logits output has empty batch/sequence dims: {arr.shape}.")
            vec = arr[0, -1, :]
        elif arr.ndim == 2:
            if arr.shape[0] < 1:
                raise ValueError(f"Logits output has empty sequence dim: {arr.shape}.")
            vec = arr[-1, :]
        elif arr.ndim == 1:
            vec = arr
        else:
            flat = arr.reshape(-1, arr.shape[-1])
            if flat.shape[0] < 1:
                raise ValueError(f"Logits output has empty leading dims: {arr.shape}.")
            vec = flat[-1, :]
        return np.asarray(vec, dtype=np.float32)

    @staticmethod
    def _make_scalar_input_feed(meta: Any, value: Any) -> np.ndarray:
        dt = _ort_type_to_np(getattr(meta, "type", None), np.int64)
        if np.issubdtype(dt, np.bool_):
            scalar: Any = bool(value)
        elif np.issubdtype(dt, np.integer):
            scalar = int(value)
        else:
            scalar = float(value)
        shape = list(getattr(meta, "shape", None) or ())
        if not shape:
            return np.asarray(scalar, dtype=dt)
        dims = [int(d) if isinstance(d, int) and int(d) > 0 else 1 for d in shape]
        return np.full(tuple(dims), scalar, dtype=dt)

    def build_step_feeds(
        self,
        token_ids: Sequence[int] | None,
        past_len: int,
        past_kv: dict[str, np.ndarray],
        *,
        inputs_embeds: np.ndarray | None = None,
        position_ids: np.ndarray | None = None,
        attention_mask: np.ndarray | None = None,
        num_logits_to_keep: int | None = None,
    ) -> dict[str, np.ndarray]:
        past_len = int(past_len)
        feeds: dict[str, np.ndarray] = {}
        for spec in self.state_specs:
            if spec.input_name not in past_kv:
                raise KeyError(f"Missing state tensor '{spec.input_name}' in state dict.")
            feeds[spec.input_name] = past_kv[spec.input_name]

        emb_override = inputs_embeds
        if emb_override is not None:
            emb_arr = np.asarray(emb_override)
            if emb_arr.ndim == 2:
                emb_arr = emb_arr[None, :, :]
            if emb_arr.ndim != 3 or emb_arr.shape[0] != 1:
                raise ValueError(
                    f"inputs_embeds override must have shape [1,S,H], got {emb_arr.shape}."
                )
            cur_len = int(emb_arr.shape[1])
        else:
            if token_ids is None:
                raise ValueError("token_ids is required when inputs_embeds is not supplied.")
            cur_len = len(token_ids)
        total_len = past_len + cur_len

        if self.embed_mode == "inputs_embeds":
            if emb_override is not None:
                emb = np.asarray(emb_override)
                if emb.ndim == 2:
                    emb = emb[None, :, :]
            else:
                assert token_ids is not None
                emb = self.embed_token_ids(token_ids)
            target_dt = _ort_type_to_np(self.in_meta["inputs_embeds"].type, np.float32)
            emb = np.asarray(emb, dtype=target_dt)
            if emb.ndim != 3 or emb.shape[0] != 1 or emb.shape[1] != cur_len:
                raise ValueError(
                    f"inputs_embeds shape {emb.shape} does not match [1,{cur_len},H]."
                )
            feeds["inputs_embeds"] = np.ascontiguousarray(emb)
        else:
            if token_ids is None:
                raise ValueError("token_ids is required for input_ids graphs.")
            id_dt = _ort_type_to_np(self.in_meta["input_ids"].type, np.int64)
            id_arr = np.asarray([int(t) for t in token_ids], dtype=id_dt)
            in_rank = len(getattr(self.in_meta["input_ids"], "shape", None) or ())
            feeds["input_ids"] = id_arr if in_rank <= 1 else id_arr.reshape(1, cur_len)

        if "attention_mask" in self.in_meta:
            m_dt = _ort_type_to_np(self.in_meta["attention_mask"].type, np.int64)
            if attention_mask is not None:
                am = np.ascontiguousarray(np.asarray(attention_mask, dtype=m_dt))
            else:
                # Reuse a growing C-contiguous 1xN ones buffer across decode steps (zero-copy view).
                buf = getattr(self, "_attn_mask_buf", None)
                if buf is None or buf.dtype != m_dt or buf.shape[1] < total_len:
                    cap = max(total_len, 256 if buf is None else max(total_len, buf.shape[1] * 2))
                    buf = np.ones((1, cap), dtype=m_dt)
                    self._attn_mask_buf = buf
                am = buf[:, :total_len]
            feeds["attention_mask"] = am
        if "position_ids" in self.in_meta:
            p_meta = self.in_meta["position_ids"]
            p_dt = _ort_type_to_np(p_meta.type, np.int64)
            p_rank = len(getattr(p_meta, "shape", None) or ())
            if position_ids is not None:
                pos = prepare_position_ids(
                    position_ids, rank=p_rank, past_len=past_len, seq_len=cur_len, dtype=p_dt
                )
            else:
                pos = build_text_position_ids(past_len, cur_len, dtype=p_dt, rank=p_rank)
            feeds["position_ids"] = np.ascontiguousarray(pos)
        if "cache_position" in self.in_meta:
            c_meta = self.in_meta["cache_position"]
            c_dt = _ort_type_to_np(c_meta.type, np.int64)
            c_rank = len(getattr(c_meta, "shape", None) or ())
            cpos = np.arange(past_len, total_len, dtype=c_dt)
            if c_rank == 2:
                cpos = cpos.reshape(1, cur_len)
            feeds["cache_position"] = np.ascontiguousarray(cpos)
        if "use_cache_branch" in self.in_meta:
            u_dt = _ort_type_to_np(self.in_meta["use_cache_branch"].type, np.bool_)
            u_flag = bool(past_len > 0)
            sc_cache = getattr(self, "_scalar_feed_cache", None)
            if sc_cache is None:
                sc_cache = {}
                self._scalar_feed_cache = sc_cache
            u_key = ("use_cache_branch", u_flag)
            u_arr = sc_cache.get(u_key)
            if u_arr is None or u_arr.dtype != u_dt:
                u_arr = np.asarray([u_flag], dtype=u_dt)
                sc_cache[u_key] = u_arr
            feeds["use_cache_branch"] = u_arr
        if "num_logits_to_keep" in self.in_meta:
            n_val = (
                int(self.num_logits_to_keep_value)
                if num_logits_to_keep is None
                else int(num_logits_to_keep)
            )
            sc_cache = getattr(self, "_scalar_feed_cache", None)
            if sc_cache is None:
                sc_cache = {}
                self._scalar_feed_cache = sc_cache
            n_key = ("num_logits_to_keep", n_val)
            n_arr = sc_cache.get(n_key)
            if n_arr is None:
                n_arr = self._make_scalar_input_feed(
                    self.in_meta["num_logits_to_keep"], n_val
                )
                sc_cache[n_key] = n_arr
            feeds["num_logits_to_keep"] = n_arr
        return feeds

    def _run_session_step(self, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        """Run one decoder step via legacy `session.run()` or opt-in HOST CPU IoBinding."""
        assert self.sess is not None, "LitenpuOrtRunner must be entered via 'with'"
        if not getattr(self, "use_host_iobinding", False):
            return list(self.sess.run(self.out_names, feeds))

        iob = getattr(self, "_host_iobinding", None)
        inputs_cache = getattr(self, "_host_iobinding_inputs", None)
        owned_inputs = getattr(self, "_host_iobinding_owned", None)
        if inputs_cache is None:
            inputs_cache = {}
            self._host_iobinding_inputs = inputs_cache
        if owned_inputs is None:
            owned_inputs = set()
            self._host_iobinding_owned = owned_inputs
        if iob is None:
            iob = self.sess.io_binding()
            self._host_iobinding = iob
            inputs_cache.clear()
            owned_inputs.clear()
        elif inputs_cache and set(inputs_cache.keys()) != set(feeds.keys()):
            if hasattr(iob, "clear_binding_inputs"):
                iob.clear_binding_inputs()
            inputs_cache.clear()
            owned_inputs.clear()
        sliceable_names = {
            spec.input_name
            for spec in (getattr(self, "state_specs", None) or ())
            if spec.is_sliceable
        }
        for name, raw_val in feeds.items():
            arr = (
                raw_val
                if (isinstance(raw_val, np.ndarray) and raw_val.flags["C_CONTIGUOUS"])
                else np.ascontiguousarray(np.asarray(raw_val))
            )
            if name in sliceable_names:
                # Growing KV-cache tensors change shape on every decode token; bind the
                # contiguous array directly without an extra full-cache allocation + copy.
                inputs_cache[name] = arr
                owned_inputs.discard(name)
                iob.bind_cpu_input(name, arr)
                continue
            buf = inputs_cache.get(name)
            if (
                buf is not None
                and name in owned_inputs
                and buf.shape == arr.shape
                and buf.dtype == arr.dtype
                and buf.flags["C_CONTIGUOUS"]
            ):
                np.copyto(buf, arr)
            else:
                buf = np.empty(arr.shape, dtype=arr.dtype, order="C")
                np.copyto(buf, arr)
                inputs_cache[name] = buf
                owned_inputs.add(name)
                iob.bind_cpu_input(name, buf)
        if hasattr(iob, "clear_binding_outputs"):
            iob.clear_binding_outputs()
        for out_name in self.out_names:
            iob.bind_output(out_name, device_type="cpu")
        self.sess.run_with_iobinding(iob)
        return [np.asarray(out) for out in iob.copy_outputs_to_cpu()]

    def run_step(
        self,
        token_ids: Sequence[int] | None,
        past_len: int,
        states: dict[str, np.ndarray],
        *,
        inputs_embeds: np.ndarray | None = None,
        position_ids: np.ndarray | None = None,
        attention_mask: np.ndarray | None = None,
        num_logits_to_keep: int | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        assert self.sess is not None, "LitenpuOrtRunner must be entered via 'with'"
        feeds = self.build_step_feeds(
            token_ids,
            past_len,
            states,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            num_logits_to_keep=num_logits_to_keep,
        )
        outs = self._run_session_step(feeds)
        logits = self.extract_logits(outs)
        next_states = self.apply_state_outputs(states, outs)
        return logits, next_states

    # ------------------------------------------------------------------ #
    # Vision Routing (via `self.model_adapter.vision_adapter`)           #
    # ------------------------------------------------------------------ #

    def _get_vision_adapter(self) -> Any:
        va = getattr(self.model_adapter, "vision_adapter", None)
        if va is not None:
            if hasattr(va, "intra_op_num_threads"):
                va.intra_op_num_threads = self.intra_op_num_threads
            return va
        if self.manifest.get("vision_encoder_model"):
            if self._fallback_vision_adapter is None:
                qvis = _load_qwen35_vision_module()
                self._fallback_vision_adapter = qvis.Qwen35VisionAdapter(
                    model_config=self.model_config,
                    intra_op_num_threads=self.intra_op_num_threads,
                )
            return self._fallback_vision_adapter
        return None

    def _resolve_vision_encoder(self) -> Any:
        qvis = _load_qwen35_vision_module()
        path = qvis.resolve_vision_encoder_model_path(self.bundle_dir, self.manifest)
        if self.vision_encoder is None or self.vision_model_path != path:
            hidden = int(self.lcfg.get("hidden_size", 0)) or None
            self.vision_encoder = qvis.Qwen35VisionEncoder(
                path,
                intra_op_num_threads=self.intra_op_num_threads,
                expected_hidden_size=hidden,
            )
            self.vision_model_path = path
        return self.vision_encoder

    def image_support(self, *, max_pixels: int | None = None) -> dict[str, Any]:
        """Return image-input capability metadata for this bundle/session."""
        manifest = self.manifest
        lcfg = self.lcfg
        if not manifest.get("vision_encoder_model"):
            return {
                "supported": False,
                "reason": (
                    "bundle manifest has no 'vision_encoder_model' "
                    "(not a Qwen3.5 image-capable bundle)"
                ),
            }
        qvis = _load_qwen35_vision_module()
        try:
            path = qvis.resolve_vision_encoder_model_path(self.bundle_dir, manifest)
        except Exception as exc:
            return {
                "supported": False,
                "reason": f"vision encoder asset unavailable: {exc}",
            }
        try:
            qvis.vision_token_ids_from_llm_config(lcfg)
        except Exception as exc:
            return {"supported": False, "reason": str(exc)}
        if self.sess is not None:
            if self.embed_mode != "inputs_embeds" or self.embed_sess is None:
                return {
                    "supported": False,
                    "reason": (
                        "image input requires an 'inputs_embeds' decoder graph with an "
                        "embedding sidecar ONNX"
                    ),
                }
            pos_meta = self.in_meta.get("position_ids")
            if pos_meta is None:
                return {
                    "supported": False,
                    "reason": "image input requires a decoder graph with a 'position_ids' input",
                }
            pos_rank = len(getattr(pos_meta, "shape", None) or ())
            if pos_rank < 3:
                return {
                    "supported": False,
                    "reason": (
                        "image input requires rank-3 MRoPE position_ids; "
                        f"graph exposes rank {pos_rank}"
                    ),
                }
        try:
            cfg = qvis.load_vision_processor_config(self.bundle_dir, manifest)
            eff_max_pixels = cfg.effective_max_pixels(max_pixels)
        except Exception as exc:
            return {
                "supported": False,
                "reason": f"vision processor config error: {exc}",
            }
        return {
            "supported": True,
            "reason": None,
            "max_pixels": int(eff_max_pixels),
            "vision_model": path.name,
        }

    def _encode_image_paths(
        self,
        image_paths: Sequence[Any],
        max_pixels: int | None,
    ) -> tuple[
        list[tuple[Any, np.ndarray]],
        Any,
        int,
        float,
        float,
    ]:
        qvis = _load_qwen35_vision_module()
        va = self._get_vision_adapter()
        cfg = qvis.load_vision_processor_config(self.bundle_dir, self.manifest)
        cap = cfg.effective_max_pixels(max_pixels)
        results: list[tuple[Any, np.ndarray] | None] = [None] * len(image_paths)
        pending: list[tuple[int, tuple[Any, ...] | None, Any]] = []
        t_pre0 = time.monotonic()
        for idx, raw_item in enumerate(image_paths):
            key: tuple[Any, ...] | None = None
            if isinstance(raw_item, (str, Path)):
                raw_s = str(raw_item).strip()
                if not raw_s.startswith(("data:", "http://", "https://")):
                    local_s = (
                        unquote(urlparse(raw_s).path) if raw_s.startswith("file://") else raw_s
                    )
                    p = Path(local_s)
                    if not p.is_file():
                        raise FileNotFoundError(f"Image file not found: {p}")
                    st = p.stat()
                    key = (
                        str(p.resolve()),
                        int(st.st_mtime_ns),
                        int(st.st_size),
                        int(cap),
                        int(cfg.patch_size),
                        int(cfg.temporal_patch_size),
                        int(cfg.merge_size),
                        tuple(float(x) for x in cfg.image_mean),
                        tuple(float(x) for x in cfg.image_std),
                        float(cfg.rescale_factor),
                    )
                    cached = self._vision_feature_cache.get(key)
                    if cached is not None:
                        results[idx] = cached
                        continue
            pre = qvis.preprocess_image_any(raw_item, config=cfg, max_pixels=cap)
            pending.append((idx, key, pre))
        preprocess_s = time.monotonic() - t_pre0
        encode_s = 0.0
        if pending:
            t_enc0 = time.monotonic()
            if va is not None and hasattr(va, "_get_encoder") and hasattr(va, "resolve_artifacts"):
                artifacts = va.resolve_artifacts(self.bundle_dir, manifest=self.manifest)
                encoder = va._get_encoder(artifacts, self.manifest)
                self.vision_encoder = encoder
                self.vision_model_path = artifacts.vision_encoder_path
            else:
                encoder = self._resolve_vision_encoder()
            feats_list = qvis.encode_preprocessed_images(
                encoder, [pre for _, _, pre in pending]
            )
            encode_s = time.monotonic() - t_enc0
            for (idx, key, pre), feats in zip(pending, feats_list):
                item = (pre, feats)
                results[idx] = item
                if key is not None:
                    self._vision_feature_cache[key] = item
        final_results: list[tuple[Any, np.ndarray]] = []
        for item in results:
            if item is None:
                raise RuntimeError("Internal error: missing encoded image result.")
            final_results.append(item)
        return final_results, cfg, int(cap), float(preprocess_s), float(encode_s)

    def encode_image_paths(
        self,
        image_paths: Sequence[Any],
        max_pixels: int | None = None,
    ) -> tuple[
        list[tuple[Any, np.ndarray]],
        Any,
        int,
        float,
        float,
    ]:
        """Public wrapper: preprocess + host-CPU vision-encode image inputs (cached)."""
        return self._encode_image_paths(image_paths, max_pixels)

    def vision_token_spec(self) -> Any:
        qvis = _load_qwen35_vision_module()
        return qvis.vision_token_ids_from_llm_config(self.lcfg)

    def validate_image_placeholders(
        self,
        base_ids: Sequence[int],
        num_images: int,
        token_ids_spec: Any | None = None,
    ) -> Any:
        """Validate one wrapped `<|image_pad|>` placeholder per supplied image."""
        spec = token_ids_spec or self.vision_token_spec()
        va = self._get_vision_adapter()
        if va is not None and hasattr(va, "validate_placeholders"):
            return va.validate_placeholders(base_ids, num_images, token_ids_spec=spec)
        placeholder_positions = [
            i for i, tid in enumerate(base_ids) if int(tid) == int(spec.image_token_id)
        ]
        if len(placeholder_positions) != int(num_images):
            raise ValueError(
                f"Formatted prompt contains {len(placeholder_positions)} image "
                f"placeholder token(s) but {int(num_images)} image(s) were supplied."
            )
        for pos_idx in placeholder_positions:
            if (
                pos_idx <= 0
                or pos_idx + 1 >= len(base_ids)
                or int(base_ids[pos_idx - 1]) != int(spec.vision_start_token_id)
                or int(base_ids[pos_idx + 1]) != int(spec.vision_end_token_id)
            ):
                raise ValueError(
                    "Image placeholder token is not wrapped by "
                    "<|vision_start|>...<|vision_end|> in the tokenized prompt."
                )
        return spec

    def _generate_with_images(
        self,
        prompt: str,
        image_paths: Sequence[Any],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        raw_prompt: bool,
        stream: bool,
        seed: int,
        thinking: bool,
        effort: str | None,
        max_pixels: int | None,
        on_delta: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        if raw_prompt:
            raise ValueError(
                "Image input cannot be combined with raw_prompt; use chat formatting "
                "(chatml/Qwen3.5) so <|vision_start|>/<|image_pad|>/<|vision_end|> are emitted."
            )
        if self.embed_mode != "inputs_embeds" or self.embed_sess is None:
            raise RuntimeError(
                "Image input requires an 'inputs_embeds' decoder graph with an "
                "embedding sidecar ONNX."
            )
        pos_meta = self.in_meta.get("position_ids")
        if pos_meta is None:
            raise RuntimeError(
                "Image input requires a decoder graph with a 'position_ids' input."
            )
        pos_rank = len(getattr(pos_meta, "shape", None) or ())
        if pos_rank < 3:
            raise RuntimeError(
                f"Image input requires rank-3 MRoPE position_ids; graph exposes rank {pos_rank}."
            )
        qvis = _load_qwen35_vision_module()
        token_ids_spec = qvis.vision_token_ids_from_llm_config(self.lcfg)

        formatted = format_chat_prompt(
            prompt,
            self.bundle_dir,
            raw_prompt=False,
            thinking=thinking,
            effort=effort,
            num_images=len(image_paths),
        )
        template_spec = detect_chat_template(self.bundle_dir)
        base_ids = encode_hf_ids(
            self.tok,
            formatted,
            add_special_tokens=not template_spec.template_owns_special_tokens,
        )
        if not base_ids:
            raise RuntimeError("Formatted image prompt tokenized to zero tokens.")
        self.validate_image_placeholders(base_ids, len(image_paths), token_ids_spec)

        tele_start = query_device_telemetry(self.lib_so, self.uri)
        encoded, cfg, max_pixels_used, preprocess_s, encode_s = self._encode_image_paths(
            image_paths, max_pixels
        )
        grids = np.concatenate([pre.image_grid_thw for pre, _ in encoded], axis=0)
        expanded = qvis.expand_image_placeholders(
            base_ids,
            grids,
            image_token_id=token_ids_spec.image_token_id,
            spatial_merge_size=cfg.merge_size,
        )
        total_feature_rows = int(sum(feat.shape[0] for _, feat in encoded))
        if expanded.num_image_tokens != total_feature_rows:
            raise RuntimeError(
                f"Expanded image tokens {expanded.num_image_tokens} != vision feature "
                f"rows {total_feature_rows}."
            )
        pos_flat, rope_delta = qvis.build_mrope_position_ids(
            expanded.input_ids,
            expanded.mm_token_type_ids,
            grids,
            spatial_merge_size=cfg.merge_size,
        )
        prompt_len = expanded.seq_len
        max_pos = self.lcfg.get("max_position_embeddings")
        if max_pos is not None and prompt_len + int(max_new_tokens) > int(max_pos):
            raise RuntimeError(
                f"Image prompt expands to {prompt_len} tokens + max_new_tokens="
                f"{max_new_tokens}, exceeding max_position_embeddings={max_pos}."
            )

        past_kv = self.init_states()
        token_embeds = self.embed_token_ids(expanded.input_ids.tolist())
        merged_embeds = qvis.merge_image_embeddings(
            token_embeds,
            [feat for _, feat in encoded],
            expanded.input_ids,
            image_token_id=token_ids_spec.image_token_id,
        )
        rng = np.random.default_rng(seed)

        # 1. Multimodal prefill over merged text+image embeddings with 3D MRoPE.
        t_pre0 = time.monotonic()
        logits, past_kv = self.run_step(
            None,
            0,
            past_kv,
            inputs_embeds=merged_embeds,
            position_ids=pos_flat[:, None, :],
            attention_mask=np.ones((1, prompt_len), dtype=np.int64),
        )
        ttft_s = time.monotonic() - t_pre0

        generated: list[int] = []
        next_tok = sample_next_token(
            logits,
            generated,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            rng=rng,
        )
        prev_emitted_len = 0
        emit_deltas = bool(stream or on_delta is not None)

        # 2. Decode loop: position = past_len + rope_delta across all 3 axes.
        t_dec0 = time.monotonic()
        decode_steps = 0
        past_len = prompt_len
        decode_pos = prompt_len + int(rope_delta)
        while len(generated) < max_new_tokens:
            if next_tok in self.eos_ids:
                break
            generated.append(next_tok)
            if emit_deltas:
                cur_text = self.tok.decode(generated, skip_special_tokens=True)
                delta, prev_emitted_len = compute_utf8_safe_delta(
                    prev_emitted_len, cur_text
                )
                if delta:
                    if stream:
                        print(delta, end="", flush=True)
                    if on_delta is not None:
                        on_delta(delta)
            if len(generated) >= max_new_tokens:
                break

            logits, past_kv = self.run_step(
                [next_tok],
                past_len,
                past_kv,
                position_ids=np.full((3, 1, 1), decode_pos, dtype=np.int64),
            )
            decode_steps += 1
            past_len += 1
            decode_pos += 1
            next_tok = sample_next_token(
                logits,
                generated,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                rng=rng,
            )

        dec_s = time.monotonic() - t_dec0
        response_text = self.tok.decode(generated, skip_special_tokens=True)
        if emit_deltas:
            tail, prev_emitted_len = compute_utf8_safe_delta(
                prev_emitted_len, response_text, final=True
            )
            if tail:
                if stream:
                    print(tail, end="", flush=True)
                if on_delta is not None:
                    on_delta(tail)
        if stream:
            print("", flush=True)

        tele_end = query_device_telemetry(self.lib_so, self.uri)
        image_meta = [
            {
                "path": sanitize_telemetry_path(pre.source_path),
                "orig_height": pre.orig_height,
                "orig_width": pre.orig_width,
                "resized_height": pre.resized_height,
                "resized_width": pre.resized_width,
                "grid_h": pre.grid_h,
                "grid_w": pre.grid_w,
                "visual_tokens": pre.visual_tokens,
                "max_pixels_used": pre.max_pixels_used,
            }
            for pre, _ in encoded
        ]
        result: dict[str, Any] = {
            "engine": "onnxruntime",
            "repo_id": self.manifest.get("repo_id"),
            "uri": self.uri,
            "prompt": prompt,
            "prompt_tokens": prompt_len,
            "text_prompt_tokens": expanded.base_token_count,
            "image_count": len(image_meta),
            "image_tokens": expanded.num_image_tokens,
            "image_grids": [pre.image_grid_thw[0].tolist() for pre, _ in encoded],
            "image_meta": image_meta,
            "image_token_spans": [list(span) for span in expanded.image_token_spans],
            "rope_delta": int(rope_delta),
            "max_pixels_used": int(max_pixels_used),
            "vision_preprocess_s": round(preprocess_s, 3),
            "vision_encode_s": round(encode_s, 3),
            "generated_tokens": len(generated),
            "generated_ids": generated,
            "response": response_text,
            "session_load_s": round(self.load_s, 3),
            "ttft_ms": round(ttft_s * 1000.0, 2),
            "prefill_tok_s": round(prompt_len / max(ttft_s, 1e-6), 2),
            "decode_steps": decode_steps,
            "decode_ms_per_tok": round((dec_s * 1000.0) / max(decode_steps, 1), 2),
            "decode_tok_s": round(decode_steps / max(dec_s, 1e-6), 2)
            if decode_steps > 0
            else 0.0,
            "estimated_vram_1x_mib": round(
                self.manifest.get("estimated_vram_1x_bytes", 0) / (1024 * 1024), 2
            ),
        }
        if self.execution_provider == "plugin_ep":
            result["execution_provider"] = "plugin_ep"
        if self.vision_encoder is not None:
            result["vision_model"] = self.vision_encoder.model_path.name
            result["vision_model_load_s"] = round(self.vision_encoder.load_s, 3)
        if self.hw_fingerprint is not None:
            result["hw_fingerprint"] = self.hw_fingerprint
        hw_tele = summarize_hw_telemetry_delta(
            tele_start,
            tele_end,
            device_name=self.device_name,
            vram_allocated_mib=self.vram_allocated_mib,
            vram_total_mib=self.vram_total_mib,
        )
        if hw_tele is not None:
            result["hw_telemetry"] = hw_tele
        return result

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 0.9,
        top_k: int = 0,
        repetition_penalty: float = 1.1,
        raw_prompt: bool = False,
        stream: bool = True,
        seed: int = 42,
        thinking: bool = False,
        effort: str | None = None,
        image_paths: Sequence[Any] | None = None,
        max_pixels: int | None = None,
        on_delta: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        assert self.sess is not None, "LitenpuOrtRunner must be entered via 'with'"
        if image_paths is not None:
            if isinstance(image_paths, (str, Path, bytes, bytearray, memoryview, np.ndarray)):
                image_list: list[Any] = [image_paths]
            else:
                image_list = list(image_paths)
        else:
            image_list = []
        if image_list:
            return self._generate_with_images(
                prompt,
                image_list,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                raw_prompt=raw_prompt,
                stream=stream,
                seed=seed,
                thinking=thinking,
                effort=effort,
                max_pixels=max_pixels,
                on_delta=on_delta,
            )
        tele_start = query_device_telemetry(self.lib_so, self.uri)

        template_spec = detect_chat_template(self.bundle_dir)
        formatted = format_chat_prompt(
            prompt,
            self.bundle_dir,
            raw_prompt=raw_prompt,
            thinking=thinking,
            effort=effort,
        )
        prompt_ids = encode_hf_ids(
            self.tok,
            formatted,
            add_special_tokens=(
                True if raw_prompt else not template_spec.template_owns_special_tokens
            ),
        )
        if not prompt_ids:
            prompt_ids = [int(self.lcfg.get("bos_token_id") or 1)]
        prompt_len = len(prompt_ids)

        past_kv = self.init_states()
        rng = np.random.default_rng(seed)

        # 1. Prefill pass (S = prompt_len)
        t_pre0 = time.monotonic()
        logits, past_kv = self.run_step(prompt_ids, 0, past_kv)
        ttft_s = time.monotonic() - t_pre0

        generated: list[int] = []
        next_tok = sample_next_token(
            logits,
            generated,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            rng=rng,
        )
        prev_emitted_len = 0
        emit_deltas = bool(stream or on_delta is not None)

        # 2. Autoregressive decode loop (S = 1)
        t_dec0 = time.monotonic()
        decode_steps = 0
        pos = prompt_len
        while len(generated) < max_new_tokens:
            if next_tok in self.eos_ids:
                break
            generated.append(next_tok)
            if emit_deltas:
                cur_text = self.tok.decode(generated, skip_special_tokens=True)
                delta, prev_emitted_len = compute_utf8_safe_delta(
                    prev_emitted_len, cur_text
                )
                if delta:
                    if stream:
                        print(delta, end="", flush=True)
                    if on_delta is not None:
                        on_delta(delta)
            if len(generated) >= max_new_tokens:
                break

            logits, past_kv = self.run_step([next_tok], pos, past_kv)
            decode_steps += 1
            pos += 1
            next_tok = sample_next_token(
                logits,
                generated,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                rng=rng,
            )

        dec_s = time.monotonic() - t_dec0
        response_text = self.tok.decode(generated, skip_special_tokens=True)
        if emit_deltas:
            tail, prev_emitted_len = compute_utf8_safe_delta(
                prev_emitted_len, response_text, final=True
            )
            if tail:
                if stream:
                    print(tail, end="", flush=True)
                if on_delta is not None:
                    on_delta(tail)
        if stream:
            print("", flush=True)

        tele_end = query_device_telemetry(self.lib_so, self.uri)
        result: dict[str, Any] = {
            "engine": "onnxruntime",
            "repo_id": self.manifest.get("repo_id"),
            "uri": self.uri,
            "prompt": prompt,
            "prompt_tokens": prompt_len,
            "generated_tokens": len(generated),
            "generated_ids": generated,
            "response": response_text,
            "session_load_s": round(self.load_s, 3),
            "ttft_ms": round(ttft_s * 1000.0, 2),
            "prefill_tok_s": round(prompt_len / max(ttft_s, 1e-6), 2),
            "decode_steps": decode_steps,
            "decode_ms_per_tok": round((dec_s * 1000.0) / max(decode_steps, 1), 2),
            "decode_tok_s": round(decode_steps / max(dec_s, 1e-6), 2)
            if decode_steps > 0
            else 0.0,
            "estimated_vram_1x_mib": round(
                self.manifest.get("estimated_vram_1x_bytes", 0) / (1024 * 1024), 2
            ),
        }
        if self.execution_provider == "plugin_ep":
            result["execution_provider"] = "plugin_ep"
        if self.hw_fingerprint is not None:
            result["hw_fingerprint"] = self.hw_fingerprint
        hw_tele = summarize_hw_telemetry_delta(
            tele_start,
            tele_end,
            device_name=self.device_name,
            vram_allocated_mib=self.vram_allocated_mib,
            vram_total_mib=self.vram_total_mib,
        )
        if hw_tele is not None:
            result["hw_telemetry"] = hw_tele
        return result


# Backward-compatible alias within the ORT backend module.
LitenpuLlmRunner = LitenpuOrtRunner


def generate_text(
    bundle_dir: Path,
    plugin_so: Path | None,
    uri: str,
    prompt: str,
    *,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 0.9,
    top_k: int = 0,
    repetition_penalty: float = 1.1,
    raw_prompt: bool = False,
    stream: bool = True,
    seed: int = 42,
    thinking: bool = False,
    effort: str | None = None,
    image_paths: Sequence[Any] | None = None,
    max_pixels: int | None = None,
    on_delta: Callable[[str], None] | None = None,
    hw_dir: Path | None = None,
    enable_ort_profile: bool = False,
    ort_profile_dir: Path | None = None,
    use_host_iobinding: bool = False,
    execution_provider: str = DEFAULT_EXECUTION_PROVIDER,
    ep_plugin_so: Path | None = None,
    engine_mask: int | str | None = None,
    fallback_policy: str | None = None,
) -> dict[str, Any]:
    """Convenience single-prompt wrapper around `LitenpuOrtRunner`."""
    with LitenpuOrtRunner(
        bundle_dir,
        plugin_so,
        uri,
        hw_dir=hw_dir,
        enable_ort_profile=enable_ort_profile,
        ort_profile_dir=ort_profile_dir,
        use_host_iobinding=use_host_iobinding,
        execution_provider=execution_provider,
        ep_plugin_so=ep_plugin_so,
        engine_mask=engine_mask,
        fallback_policy=fallback_policy,
    ) as runner:
        return runner.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            raw_prompt=raw_prompt,
            stream=stream,
            seed=seed,
            thinking=thinking,
            effort=effort,
            image_paths=image_paths,
            max_pixels=max_pixels,
            on_delta=on_delta,
        )


# --------------------------------------------------------------------------- #
# Multi-Turn Snapshots & Host-RAM KV/State Slot Export                        #
# --------------------------------------------------------------------------- #


@dataclass
class OrtStateSnapshot:
    """Opaque ORT multi-turn state snapshot (unpacks as `(keep_len, pending_ids)`)."""

    keep_len: int
    pending_ids: list[int]
    fixed_states: dict[str, np.ndarray]
    rope_delta: int | None = None
    mm_token_type_ids: list[int] | None = None
    cached_grids: tuple[tuple[int, int, int], ...] | None = None
    cached_image_features: tuple[np.ndarray, ...] | None = None

    def __iter__(self) -> Iterator[Any]:
        yield self.keep_len
        yield self.pending_ids

    def __len__(self) -> int:
        return 2

    def __getitem__(self, idx: Any) -> Any:
        values = (self.keep_len, self.pending_ids)
        return values[idx]


@dataclass
class OrtKvSlotState:
    """Portable host-RAM snapshot of ORT KV/hybrid states for multi-slot reuse."""

    past_kv: dict[str, np.ndarray]
    cached_ids: list[int]
    pending_ids: list[int]
    mm_token_type_ids: list[int]
    cached_grids: tuple[tuple[int, int, int], ...]
    cached_image_features: tuple[np.ndarray, ...]
    image_signatures: tuple[str, ...]
    rope_delta: int
    has_fixed_states: bool
    nbytes: int

    @property
    def full_token_ids(self) -> list[int]:
        return list(self.cached_ids) + list(self.pending_ids)


@dataclass
class _ParsedSnapshot:
    keep_len: int
    pending_ids: list[int]
    fixed_states: dict[str, np.ndarray] | None
    rope_delta: int | None
    mm_token_type_ids: list[int] | None
    cached_grids: tuple[tuple[int, int, int], ...] | None
    cached_image_features: tuple[np.ndarray, ...] | None


def _is_image_record_like(obj: Any) -> bool:
    return (
        isinstance(obj, ChatImageRecord)
        or (
            hasattr(obj, "feature_key")
            and hasattr(obj, "grid_thw")
            and hasattr(obj, "visual_tokens")
            and hasattr(obj, "path")
        )
    )


# --------------------------------------------------------------------------- #
# Persistent Multi-Turn Pure-ORT Backend                                      #
# --------------------------------------------------------------------------- #


class OrtMultiTurnBackend(BaseMultiTurnBackend):
    """Pure `onnxruntime` incremental KV-cache backend reusing one `LitenpuOrtRunner`."""

    supports_kv_slot_export: bool = True
    engine: str = "ort"

    def __init__(
        self,
        bundle_dir: Path,
        plugin_so: Path | None,
        uri: str,
        cfg: Any,
        *,
        intra_op_num_threads: int | None = None,
        inter_op_num_threads: int | None = None,
        allow_spinning: bool | None = None,
        cpu_affinity: str | Sequence[int] | None = None,
        ort_exec_options: OrtExecutionOptions | None = None,
        merge_pending_token: bool | None = None,
        hw_dir: Path | None = None,
        enable_ort_profile: bool = False,
        ort_profile_dir: Path | None = None,
        use_host_iobinding: bool = False,
        execution_provider: str = DEFAULT_EXECUTION_PROVIDER,
        ep_plugin_so: Path | None = None,
        engine_mask: int | str | None = None,
        fallback_policy: str | None = None,
    ) -> None:
        self.engine = "ort"
        self.bundle_dir = Path(bundle_dir)
        base_opts = (
            ort_exec_options if ort_exec_options is not None else OrtExecutionOptions()
        )
        resolved_affinity = (
            parse_cpu_affinity_spec(cpu_affinity)
            if cpu_affinity is not None
            else base_opts.cpu_affinity
        )
        self.ort_exec_options = OrtExecutionOptions(
            intra_op_num_threads=(
                intra_op_num_threads
                if intra_op_num_threads is not None
                else base_opts.intra_op_num_threads
            ),
            inter_op_num_threads=(
                inter_op_num_threads
                if inter_op_num_threads is not None
                else base_opts.inter_op_num_threads
            ),
            allow_spinning=(
                allow_spinning
                if allow_spinning is not None
                else base_opts.allow_spinning
            ),
            cpu_affinity=resolved_affinity,
        )
        self._merge_pending_token_override: bool | None = (
            None if merge_pending_token is None else bool(merge_pending_token)
        )
        self._prev_cpu_affinity: set[int] | None = None
        self.ort_exec_status: dict[str, Any] = {
            "options": self.ort_exec_options.to_dict(),
            "is_default": self.ort_exec_options.is_default,
            "process_affinity": None,
            "sessions": [],
        }
        self.runner = LitenpuOrtRunner(
            bundle_dir,
            plugin_so,
            uri,
            intra_op_num_threads=self.ort_exec_options.intra_op_num_threads,
            hw_dir=hw_dir,
            enable_ort_profile=enable_ort_profile,
            ort_profile_dir=ort_profile_dir,
            use_host_iobinding=use_host_iobinding,
            execution_provider=execution_provider,
            ep_plugin_so=ep_plugin_so,
            engine_mask=engine_mask,
            fallback_policy=fallback_policy,
        )
        self.cfg = cfg
        self.rng = np.random.default_rng(int(getattr(cfg, "seed", 42)))
        self.past_kv: dict[str, np.ndarray] = {}
        self.cached_ids: list[int] = []
        self.pending_ids: list[int] = []
        self._template_owns_special_tokens = False
        self._template_family = ""
        # Multimodal sequence bookkeeping (all aligned with cached KV prefix).
        self.mm_token_type_ids: list[int] = []
        self.cached_grids: list[tuple[int, int, int]] = []
        self.cached_image_features: list[np.ndarray] = []
        self.rope_delta: int = 0
        # Opaque vision feature cache (persists across reset/rebuild for this session).
        self._image_features_by_key: dict[str, np.ndarray] = {}
        self._image_records_by_key: dict[str, ChatImageRecord] = {}
        self._image_metrics_by_key: dict[str, dict[str, float]] = {}
        self._merge_size_cache: int | None = None

    @property
    def merge_pending_token(self) -> bool:
        if self._merge_pending_token_override is not None:
            return bool(self._merge_pending_token_override)
        return bool(getattr(self.cfg, "merge_pending_token", True))

    def execution_options_info(self) -> dict[str, Any]:
        return {
            "options": self.ort_exec_options.to_dict(),
            "is_default": bool(self.ort_exec_options.is_default),
            "effective_intra_op_num_threads": int(self.runner.intra_op_num_threads),
            "process_affinity": self.ort_exec_status.get("process_affinity"),
            "sessions": list(self.ort_exec_status.get("sessions", [])),
        }

    def _restore_cpu_affinity(self) -> None:
        if self._prev_cpu_affinity is not None:
            prev = self._prev_cpu_affinity
            self._prev_cpu_affinity = None
            set_aff = getattr(os, "sched_setaffinity", None)
            if callable(set_aff):
                try:
                    set_aff(0, prev)
                except OSError:
                    pass

    @contextlib.contextmanager
    def _ort_session_override_ctx(self) -> Iterator[None]:
        if not self.ort_exec_options.has_session_overrides:
            yield
            return
        orig_ctor = ort.InferenceSession
        opts = self.ort_exec_options
        sessions_log = self.ort_exec_status["sessions"]

        def _wrapped_inference_session(*args: Any, **kwargs: Any) -> Any:
            so = kwargs.get("sess_options")
            if so is None and len(args) >= 2:
                so = args[1]
            if so is not None:
                st = apply_ort_session_options(so, opts)
                sessions_log.append(st)
            return orig_ctor(*args, **kwargs)

        ort.InferenceSession = _wrapped_inference_session  # type: ignore[misc]
        try:
            yield
        finally:
            ort.InferenceSession = orig_ctor  # type: ignore[misc]

    def __enter__(self) -> OrtMultiTurnBackend:
        if self.ort_exec_options.cpu_affinity is not None:
            prev_aff, aff_status = apply_process_cpu_affinity(
                self.ort_exec_options.cpu_affinity
            )
            self._prev_cpu_affinity = prev_aff
            self.ort_exec_status["process_affinity"] = aff_status
        try:
            with self._ort_session_override_ctx():
                self.runner.__enter__()
            self.reset()
        except Exception:
            self._restore_cpu_affinity()
            raise
        return self

    def close(self) -> None:
        self.past_kv.clear()
        self.cached_ids.clear()
        self.pending_ids.clear()
        self.mm_token_type_ids.clear()
        self.cached_grids.clear()
        self.cached_image_features.clear()
        self._image_features_by_key.clear()
        self._image_records_by_key.clear()
        self._image_metrics_by_key.clear()
        try:
            self.runner.close()
        finally:
            self._restore_cpu_affinity()

    @property
    def manifest(self) -> dict[str, Any]:
        return self.runner.manifest

    @property
    def model_config(self) -> LlmModelConfig:
        return self.runner.model_config

    @property
    def model_adapter(self) -> Any:
        return self.runner.model_adapter

    @property
    def load_s(self) -> float:
        return self.runner.load_s

    @property
    def vram_allocated_mib(self) -> float | None:
        return self.runner.vram_allocated_mib

    @property
    def device_name(self) -> str | None:
        return self.runner.device_name

    def query_hw_telemetry(self) -> dict[str, Any] | None:
        return query_device_telemetry(self.runner.lib_so, self.runner.uri)

    def set_template_spec(self, spec: Any) -> None:
        self._template_owns_special_tokens = bool(
            getattr(spec, "template_owns_special_tokens", False)
        )
        self._template_family = str(getattr(spec, "family", "") or "")

    def encode(self, text: str) -> list[int]:
        return encode_hf_ids(
            self.runner.tok,
            text,
            add_special_tokens=not self._template_owns_special_tokens,
        )

    def decode(self, ids: list[int]) -> str:
        return str(self.runner.tok.decode(ids, skip_special_tokens=True)) if ids else ""

    def token_to_id(self, tok_str: str) -> int | None:
        tid = self.runner.tok.token_to_id(tok_str)
        return int(tid) if tid is not None else None

    def kv_token_count(self) -> int:
        return len(self.cached_ids) + len(self.pending_ids)

    def prev_turn_closed(self, turn_end_tok_id: int | None) -> bool:
        if turn_end_tok_id is None:
            return False
        if self.pending_ids:
            return self.pending_ids[-1] == turn_end_tok_id
        if self.cached_ids:
            return self.cached_ids[-1] == turn_end_tok_id
        return False

    # ------------------------------------------------------------------ #
    # Multimodal Capability, Vision Feature Cache & Token Expansion      #
    # ------------------------------------------------------------------ #

    def image_support(self) -> dict[str, Any]:
        """Return engine/image capability metadata for this bundle."""
        return self.runner.image_support(
            max_pixels=getattr(self.cfg, "image_max_pixels", None)
        )

    def _make_feature_key(self, source_item: Any, meta: Any) -> str:
        if isinstance(source_item, (str, Path)):
            raw_s = str(source_item)
            if raw_s.startswith("data:"):
                digest = hashlib.sha256(raw_s.encode("utf-8")).hexdigest()[:16]
                resolved = f"data:{digest}"
                stamp = str(len(raw_s))
            else:
                p = Path(raw_s)
                try:
                    resolved = str(p.resolve())
                    st = p.stat()
                    stamp = f"{int(st.st_mtime_ns)}:{int(st.st_size)}"
                except OSError:
                    resolved = str(p)
                    stamp = "nofile"
        elif isinstance(source_item, (bytes, bytearray, memoryview)):
            raw_b = bytes(source_item)
            digest = hashlib.sha256(raw_b).hexdigest()[:16]
            resolved = f"bytes:{digest}"
            stamp = str(len(raw_b))
        elif isinstance(source_item, np.ndarray):
            digest = hashlib.sha256(
                np.ascontiguousarray(source_item).tobytes()
            ).hexdigest()[:16]
            resolved = f"ndarray:{digest}"
            stamp = f"{source_item.shape}:{source_item.dtype}"
        else:
            resolved = str(getattr(meta, "source_path", "<memory>"))
            stamp = "mem"
        return (
            f"{resolved}|{stamp}|{int(meta.resized_height)}x{int(meta.resized_width)}|"
            f"{int(meta.visual_tokens)}|{int(meta.max_pixels_used)}|"
            f"{meta.image_grid_thw[0].tolist()}"
        )

    @staticmethod
    def _record_from_preprocessed(
        pre: Any, path_str: str, feature_key: str
    ) -> ChatImageRecord:
        grid = tuple(int(x) for x in pre.image_grid_thw[0].tolist())
        return ChatImageRecord(
            path=path_str,
            orig_height=int(pre.orig_height),
            orig_width=int(pre.orig_width),
            resized_height=int(pre.resized_height),
            resized_width=int(pre.resized_width),
            grid_h=int(pre.grid_h),
            grid_w=int(pre.grid_w),
            grid_thw=(grid[0], grid[1], grid[2]),
            visual_tokens=int(pre.visual_tokens),
            max_pixels_used=int(pre.max_pixels_used),
            feature_key=feature_key,
        )

    def prepare_images(
        self,
        images: Sequence[Any],
        *,
        max_pixels: int | None = None,
    ) -> list[ChatImageRecord]:
        """Preprocess/encode image inputs (or validate cached records) into records.

        Accepts `ChatImageRecord` (or duck-typed equivalents), file paths (`Path`/
        `str`), `data:`/`file://` URIs, raw image bytes, `np.ndarray`, or
        `PreprocessedImage`. Vision features are cached per content/grid key.
        """
        support = self.image_support()
        if not support["supported"]:
            raise ValueError(image_unsupported_hint(support.get("reason")))
        items = list(images)
        if not items:
            return []
        requested = (
            getattr(self.cfg, "image_max_pixels", None)
            if max_pixels is None
            else max_pixels
        )
        out: list[ChatImageRecord | None] = [None] * len(items)
        pending_inputs: list[Any] = []
        pending_labels: list[str] = []
        pending_slots: list[int] = []
        for idx, item in enumerate(items):
            if _is_image_record_like(item):
                fkey = str(getattr(item, "feature_key", "") or "")
                if fkey and fkey in self._image_features_by_key:
                    out[idx] = item
                    continue
                ipath = str(getattr(item, "path", "") or "")
                if not ipath:
                    raise FileNotFoundError(
                        "Image record has no cached vision features and no path to re-encode."
                    )
                if ipath.startswith("data:"):
                    pending_inputs.append(ipath)
                    pending_labels.append("<data-uri>")
                    pending_slots.append(idx)
                else:
                    p = Path(ipath)
                    if not p.is_file():
                        raise FileNotFoundError(
                            f"Image file not found for cached record '{ipath}'."
                        )
                    pending_inputs.append(p)
                    pending_labels.append(str(p))
                    pending_slots.append(idx)
            elif isinstance(item, (str, Path)):
                raw_s = str(item).strip()
                if raw_s.startswith("data:"):
                    pending_inputs.append(raw_s)
                    pending_labels.append("<data-uri>")
                    pending_slots.append(idx)
                else:
                    local_s = (
                        unquote(urlparse(raw_s).path)
                        if raw_s.startswith("file://")
                        else raw_s
                    )
                    p = Path(local_s)
                    if not p.is_file():
                        raise FileNotFoundError(f"Image file not found: {p}")
                    pending_inputs.append(p)
                    pending_labels.append(str(p))
                    pending_slots.append(idx)
            elif isinstance(item, (bytes, bytearray, memoryview, np.ndarray)) or hasattr(
                item, "pixel_values"
            ):
                pending_inputs.append(item)
                pending_labels.append(str(getattr(item, "source_path", "<memory>")))
                pending_slots.append(idx)
            else:
                raise TypeError(
                    f"Unsupported image input type {type(item).__name__}; "
                    f"expected path, URI, bytes, ndarray, or ChatImageRecord."
                )
        if pending_inputs:
            with self._ort_session_override_ctx():
                encoded, _cfg, _cap, pre_s, enc_s = self.runner.encode_image_paths(
                    pending_inputs, max_pixels=requested
                )
            first_metric = True
            for slot, src_item, label, (pre, feat) in zip(
                pending_slots, pending_inputs, pending_labels, encoded
            ):
                key = self._make_feature_key(src_item, pre)
                feat_arr = np.ascontiguousarray(np.asarray(feat, dtype=np.float32))
                self._image_features_by_key[key] = feat_arr
                rec = self._record_from_preprocessed(pre, label, key)
                self._image_records_by_key[key] = rec
                if first_metric:
                    self._image_metrics_by_key[key] = {
                        "vision_preprocess_s": float(pre_s),
                        "vision_encode_s": float(enc_s),
                    }
                    first_metric = False
                else:
                    self._image_metrics_by_key[key] = {
                        "vision_preprocess_s": 0.0,
                        "vision_encode_s": 0.0,
                    }
                out[slot] = rec
        records: list[ChatImageRecord] = []
        for rec in out:
            if rec is None:
                raise RuntimeError("Internal error: missing prepared image record.")
            records.append(rec)
        return records

    def _ensure_record_features(
        self, records: Sequence[ChatImageRecord]
    ) -> list[ChatImageRecord]:
        out = list(records)
        missing = [
            idx
            for idx, rec in enumerate(out)
            if not rec.feature_key or rec.feature_key not in self._image_features_by_key
        ]
        if missing:
            updated = self.prepare_images([out[idx] for idx in missing])
            for idx, rec in zip(missing, updated):
                out[idx] = rec
        return out

    def _vision_merge_size(self) -> int:
        if self._merge_size_cache is None:
            qvis = _load_qwen35_vision_module()
            cfg = qvis.load_vision_processor_config(
                self.runner.bundle_dir, self.runner.manifest
            )
            self._merge_size_cache = int(cfg.merge_size)
        return int(self._merge_size_cache)

    def _validate_image_prompt_base(
        self,
        base_ids: Sequence[int],
        records: Sequence[ChatImageRecord],
    ) -> Any:
        spec = self.runner.vision_token_spec()
        self.runner.validate_image_placeholders(base_ids, len(records), spec)
        return spec

    def expanded_token_count(
        self,
        base_ids: Sequence[int],
        images: Sequence[ChatImageRecord],
    ) -> int:
        records = list(images)
        if not records:
            return len(base_ids)
        qvis = _load_qwen35_vision_module()
        spec = self._validate_image_prompt_base(base_ids, records)
        cfg = qvis.load_vision_processor_config(
            self.runner.bundle_dir, self.runner.manifest
        )
        grids = np.asarray([rec.grid_thw for rec in records], dtype=np.int64)
        expanded = qvis.expand_image_placeholders(
            list(base_ids),
            grids,
            image_token_id=spec.image_token_id,
            spatial_merge_size=cfg.merge_size,
        )
        return int(expanded.seq_len)

    def _expand_with_records(
        self,
        base_ids: Sequence[int],
        records: Sequence[ChatImageRecord],
    ) -> tuple[Any, np.ndarray, list[np.ndarray], Any, list[ChatImageRecord]]:
        qvis = _load_qwen35_vision_module()
        records_list = self._ensure_record_features(records)
        spec = self._validate_image_prompt_base(base_ids, records_list)
        cfg = qvis.load_vision_processor_config(
            self.runner.bundle_dir, self.runner.manifest
        )
        grids = np.asarray([rec.grid_thw for rec in records_list], dtype=np.int64)
        expanded = qvis.expand_image_placeholders(
            list(base_ids),
            grids,
            image_token_id=spec.image_token_id,
            spatial_merge_size=cfg.merge_size,
        )
        feats: list[np.ndarray] = []
        for rec in records_list:
            feat = self._image_features_by_key.get(rec.feature_key)
            if feat is None:
                raise RuntimeError(
                    f"Vision features missing for image '{rec.path}' (key={rec.feature_key})."
                )
            if int(feat.shape[0]) != int(rec.visual_tokens):
                raise RuntimeError(
                    f"Cached vision features for '{rec.path}' have {feat.shape[0]} rows; "
                    f"expected {rec.visual_tokens} visual tokens."
                )
            feats.append(feat)
        if int(expanded.num_image_tokens) != int(sum(f.shape[0] for f in feats)):
            raise RuntimeError(
                f"Expanded image tokens {expanded.num_image_tokens} != vision feature rows "
                f"{sum(f.shape[0] for f in feats)}."
            )
        return expanded, grids, feats, cfg, records_list

    def _vision_metrics_for_records(
        self, records: Sequence[ChatImageRecord]
    ) -> dict[str, Any]:
        pre_s = 0.0
        enc_s = 0.0
        for rec in records:
            m = self._image_metrics_by_key.get(rec.feature_key, {})
            pre_s += float(m.get("vision_preprocess_s", 0.0))
            enc_s += float(m.get("vision_encode_s", 0.0))
        return {
            "vision_preprocess_s": round(pre_s, 3),
            "vision_encode_s": round(enc_s, 3),
        }

    def image_stats(self) -> dict[str, Any]:
        grids = [[int(x) for x in g] for g in self.cached_grids]
        vision_model = None
        if self.runner.vision_model_path is not None:
            vision_model = self.runner.vision_model_path.name
        elif self.runner.vision_encoder is not None:
            vision_model = self.runner.vision_encoder.model_path.name
        return {
            "rope_delta": int(self.rope_delta),
            "has_images": bool(self.cached_grids or any(self.mm_token_type_ids)),
            "images_in_kv": len(self.cached_grids),
            "image_tokens_in_kv": int(sum(1 for t in self.mm_token_type_ids if int(t) == 1)),
            "cached_image_grids": grids,
            "vision_model": vision_model,
        }

    # ------------------------------------------------------------------ #
    # State Snapshot / Rollback / Rebuild / Host-RAM Slot Export-Import  #
    # ------------------------------------------------------------------ #

    def _capture_fixed_states(self) -> dict[str, np.ndarray]:
        return {
            spec.input_name: np.array(self.past_kv[spec.input_name], copy=True)
            for spec in self.runner.state_specs
            if spec.dynamic_len_axis is None
        }

    @staticmethod
    def _parse_snapshot(snap: Any) -> _ParsedSnapshot:
        if isinstance(snap, OrtStateSnapshot):
            return _ParsedSnapshot(
                keep_len=int(snap.keep_len),
                pending_ids=list(snap.pending_ids),
                fixed_states=snap.fixed_states,
                rope_delta=None if snap.rope_delta is None else int(snap.rope_delta),
                mm_token_type_ids=(
                    None
                    if snap.mm_token_type_ids is None
                    else [int(x) for x in snap.mm_token_type_ids]
                ),
                cached_grids=snap.cached_grids,
                cached_image_features=snap.cached_image_features,
            )
        if isinstance(snap, (tuple, list)) and len(snap) >= 2:
            fixed = snap[2] if len(snap) > 2 and isinstance(snap[2], dict) else None
            return _ParsedSnapshot(
                keep_len=int(snap[0]),
                pending_ids=list(snap[1]),
                fixed_states=fixed,
                rope_delta=None,
                mm_token_type_ids=None,
                cached_grids=None,
                cached_image_features=None,
            )
        if isinstance(snap, int):
            return _ParsedSnapshot(
                keep_len=int(snap),
                pending_ids=[],
                fixed_states=None,
                rope_delta=None,
                mm_token_type_ids=None,
                cached_grids=None,
                cached_image_features=None,
            )
        raise TypeError(f"Unsupported ORT state snapshot type: {type(snap).__name__}")

    def snapshot(self) -> OrtStateSnapshot:
        return OrtStateSnapshot(
            keep_len=len(self.cached_ids),
            pending_ids=list(self.pending_ids),
            fixed_states=self._capture_fixed_states(),
            rope_delta=int(self.rope_delta),
            mm_token_type_ids=list(self.mm_token_type_ids),
            cached_grids=tuple(self.cached_grids),
            cached_image_features=tuple(self.cached_image_features),
        )

    def can_rollback(self, snap: Any) -> bool:
        p = self._parse_snapshot(snap)
        return int(p.keep_len) > 0 or len(p.pending_ids) > 0

    def export_kv_slot(
        self,
        *,
        copy_arrays: bool = True,
        image_signatures: Sequence[str] = (),
    ) -> OrtKvSlotState:
        """Export live KV/hybrid states + sequence metadata into an `OrtKvSlotState`."""
        exported_kv: dict[str, np.ndarray] = {}
        for name, arr in self.past_kv.items():
            if copy_arrays:
                exported_kv[name] = np.ascontiguousarray(np.array(arr, copy=True))
            else:
                exported_kv[name] = np.ascontiguousarray(arr)
        exported_feats: list[np.ndarray] = []
        for feat in self.cached_image_features:
            if copy_arrays:
                exported_feats.append(np.ascontiguousarray(np.array(feat, copy=True)))
            else:
                exported_feats.append(np.ascontiguousarray(feat))
        nbytes = int(sum(a.nbytes for a in exported_kv.values())) + int(
            sum(f.nbytes for f in exported_feats)
        )
        return OrtKvSlotState(
            past_kv=exported_kv,
            cached_ids=[int(t) for t in self.cached_ids],
            pending_ids=[int(t) for t in self.pending_ids],
            mm_token_type_ids=[int(x) for x in self.mm_token_type_ids],
            cached_grids=tuple(
                (int(g[0]), int(g[1]), int(g[2])) for g in self.cached_grids
            ),
            cached_image_features=tuple(exported_feats),
            image_signatures=tuple(str(s) for s in image_signatures),
            rope_delta=int(self.rope_delta),
            has_fixed_states=bool(self.runner.has_fixed_states),
            nbytes=nbytes,
        )

    def import_kv_slot(
        self,
        slot: OrtKvSlotState,
        *,
        truncate_len: int | None = None,
        copy_arrays: bool = True,
    ) -> None:
        """Restore live KV/hybrid states from a host-RAM `OrtKvSlotState`.

        Supports:
          * `target_len == 0`: resets state to empty.
          * Case A (`target_len >= len(slot.cached_ids)`): exact continuation, valid
            for both KV-only and hybrid GDN (`has_fixed_states=True`) models.
          * Case B (`0 < target_len < len(slot.cached_ids)`): proper-prefix slice
            for KV-only models (raises `ValueError` for fixed hybrid states, validates
            multimodal boundaries before mutating `self`, and never mutates `slot`).
        """
        for spec in self.runner.state_specs:
            if spec.input_name not in slot.past_kv:
                raise KeyError(
                    f"Slot past_kv is missing required state tensor '{spec.input_name}'."
                )

        cached_len = len(slot.cached_ids)
        full_len = cached_len + len(slot.pending_ids)
        target_len = full_len if truncate_len is None else int(truncate_len)
        if target_len < 0 or target_len > full_len:
            raise ValueError(
                f"Invalid truncate_len={target_len}; must satisfy 0 <= target_len <= {full_len}."
            )
        if target_len == 0:
            self.reset()
            return

        # Case A — Exact continuation (valid for BOTH KV-only and hybrid GDN).
        if target_len >= cached_len:
            new_past_kv: dict[str, np.ndarray] = {}
            for spec in self.runner.state_specs:
                arr = slot.past_kv[spec.input_name]
                if copy_arrays:
                    new_past_kv[spec.input_name] = np.ascontiguousarray(
                        np.array(arr, copy=True)
                    )
                else:
                    new_past_kv[spec.input_name] = np.ascontiguousarray(arr)
            new_mm = [int(x) for x in slot.mm_token_type_ids[:cached_len]]
            if len(new_mm) < cached_len:
                new_mm.extend([0] * (cached_len - len(new_mm)))
            new_grids = [
                (int(g[0]), int(g[1]), int(g[2])) for g in slot.cached_grids
            ]
            new_feats = [
                np.ascontiguousarray(np.array(f, copy=True))
                if copy_arrays
                else np.ascontiguousarray(f)
                for f in slot.cached_image_features
            ]
            if len(new_grids) != len(new_feats):
                raise ValueError(
                    "Invalid slot multimodal state: cached_grids/cached_image_features mismatch."
                )
            self.past_kv = new_past_kv
            self.cached_ids = [int(t) for t in slot.cached_ids]
            self.pending_ids = [
                int(t) for t in slot.pending_ids[: target_len - cached_len]
            ]
            self.mm_token_type_ids = new_mm
            self.cached_grids = new_grids
            self.cached_image_features = new_feats
            self.rope_delta = int(slot.rope_delta)
            return

        # Case B — Proper prefix slice (0 < target_len < cached_len).
        if self.runner.has_fixed_states or slot.has_fixed_states:
            raise ValueError(
                "Cannot slice fixed hybrid states to a proper prefix; "
                "exact state continuation required."
            )
        new_mm = [int(x) for x in slot.mm_token_type_ids[:target_len]]
        if len(new_mm) < target_len:
            new_mm.extend([0] * (target_len - len(new_mm)))
        raw_grids = [(int(g[0]), int(g[1]), int(g[2])) for g in slot.cached_grids]
        raw_feats = list(slot.cached_image_features)
        if len(raw_grids) != len(raw_feats):
            raise ValueError(
                "Invalid slot multimodal state: cached_grids/cached_image_features mismatch."
            )
        # Validate multimodal block boundaries BEFORE mutating self.
        kept_grids, kept_feats_raw = self._grids_for_mm_prefix(
            new_mm, raw_grids, raw_feats
        )
        sliced_past_kv: dict[str, np.ndarray] = {}
        for spec in self.runner.state_specs:
            axis = spec.dynamic_len_axis
            if axis is None:
                raise ValueError(
                    "Cannot slice fixed hybrid states to a proper prefix; "
                    "exact state continuation required."
                )
            arr = slot.past_kv[spec.input_name]
            if int(axis) >= arr.ndim:
                raise ValueError(
                    f"State '{spec.input_name}' rank {arr.ndim} has no token axis {axis}."
                )
            if int(arr.shape[int(axis)]) < target_len:
                raise ValueError(
                    f"State '{spec.input_name}' axis {axis} length {arr.shape[int(axis)]} "
                    f"< target_len {target_len}."
                )
            idx = [slice(None)] * arr.ndim
            idx[int(axis)] = slice(0, target_len)
            # Always copy sliced prefix so slot.past_kv is never aliased or mutated.
            sliced_past_kv[spec.input_name] = np.ascontiguousarray(
                np.array(arr[tuple(idx)], copy=True)
            )
        new_cached_ids = [int(t) for t in slot.cached_ids[:target_len]]
        if kept_grids:
            qvis = _load_qwen35_vision_module()
            grids_np = np.asarray(kept_grids, dtype=np.int64)
            _, delta = qvis.build_mrope_position_ids(
                new_cached_ids,
                new_mm,
                grids_np,
                spatial_merge_size=self._vision_merge_size(),
            )
            new_rope_delta = int(delta)
        else:
            new_rope_delta = 0
        kept_feats = [
            np.ascontiguousarray(np.array(f, copy=True))
            if copy_arrays
            else np.ascontiguousarray(f)
            for f in kept_feats_raw
        ]
        # Apply validated mutations atomically.
        self.past_kv = sliced_past_kv
        self.cached_ids = new_cached_ids
        self.pending_ids = []
        self.mm_token_type_ids = new_mm
        self.cached_grids = kept_grids
        self.cached_image_features = kept_feats
        self.rope_delta = new_rope_delta

    def _grids_for_mm_prefix(
        self,
        mm_types: Sequence[int],
        grids: Sequence[tuple[int, int, int]],
        features: Sequence[np.ndarray],
    ) -> tuple[list[tuple[int, int, int]], list[np.ndarray]]:
        image_tokens = int(sum(1 for t in mm_types if int(t) == 1))
        if image_tokens == 0:
            return [], []
        merge = self._vision_merge_size()
        merge_area = merge * merge
        runs = 0
        prev = 0
        for t in mm_types:
            typ = int(t)
            if typ == 1 and prev != 1:
                runs += 1
            prev = typ
        if runs > len(grids) or runs > len(features):
            raise ValueError(
                f"Cannot slice multimodal prefix: {runs} image run(s) but only "
                f"{len(grids)} grid(s) / {len(features)} feature block(s) available."
            )
        kept_grids = [
            (int(g[0]), int(g[1]), int(g[2])) for g in grids[:runs]
        ]
        kept_feats = list(features[:runs])
        expected = int(
            sum((int(g[0]) * int(g[1]) * int(g[2])) // merge_area for g in kept_grids)
        )
        if image_tokens != expected:
            raise ValueError(
                f"Cannot slice multimodal prefix: {image_tokens} image token(s) in prefix "
                f"do not form complete image block(s) ({expected} expected from {runs} grid(s)); "
                f"refusing to split an image token block."
            )
        return kept_grids, kept_feats

    def _recompute_prefix_state(
        self,
        ids: list[int],
        mm_types: list[int],
        grids: list[tuple[int, int, int]],
        features: list[np.ndarray],
        *,
        past_kv: dict[str, np.ndarray] | None = None,
    ) -> tuple[dict[str, np.ndarray], int]:
        if not grids:
            assert past_kv is not None
            _, next_kv = self.runner.run_step(ids, 0, past_kv)
            return next_kv, 0
        qvis = _load_qwen35_vision_module()
        cfg = qvis.load_vision_processor_config(
            self.runner.bundle_dir, self.runner.manifest
        )
        spec = self.runner.vision_token_spec()
        grids_np = np.asarray(grids, dtype=np.int64)
        positions, rope_delta = qvis.build_mrope_position_ids(
            ids,
            mm_types,
            grids_np,
            spatial_merge_size=cfg.merge_size,
        )
        token_embeds = self.runner.embed_token_ids(ids)
        merged = qvis.merge_image_embeddings(
            token_embeds,
            features,
            ids,
            image_token_id=spec.image_token_id,
        )
        states = past_kv if past_kv is not None else self.runner.init_states()
        _, next_kv = self.runner.run_step(
            None,
            0,
            states,
            inputs_embeds=merged,
            position_ids=positions[:, None, :],
            attention_mask=np.ones((1, len(ids)), dtype=np.int64),
        )
        return next_kv, int(rope_delta)

    def rollback(self, snap: Any) -> None:
        p = self._parse_snapshot(snap)
        keep_len = int(p.keep_len)
        if keep_len < 0:
            raise ValueError(f"Invalid state rollback length: {keep_len}")
        if keep_len > len(self.cached_ids):
            raise ValueError(
                f"Snapshot keep_len {keep_len} exceeds current cached token count {len(self.cached_ids)}."
            )
        if p.mm_token_type_ids is not None and len(p.mm_token_type_ids) < keep_len:
            raise ValueError(
                f"Snapshot mm_token_type_ids length {len(p.mm_token_type_ids)} < keep_len {keep_len}."
            )
        # Validate every state and multimodal precondition before mutating anything.
        state_plan: list[tuple[str, np.ndarray]] = []
        for spec in self.runner.state_specs:
            cur = self.past_kv[spec.input_name]
            if spec.dynamic_len_axis is not None:
                axis = int(spec.dynamic_len_axis)
                if axis >= cur.ndim:
                    raise ValueError(
                        f"State '{spec.input_name}' rank {cur.ndim} has no token axis {axis}."
                    )
                idx = [slice(None)] * cur.ndim
                idx[axis] = slice(0, keep_len)
                state_plan.append((spec.input_name, np.ascontiguousarray(cur[tuple(idx)])))
            else:
                if p.fixed_states is None or spec.input_name not in p.fixed_states:
                    raise ValueError(
                        f"Rollback of fixed hybrid state '{spec.input_name}' requires a "
                        f"snapshot captured by OrtMultiTurnBackend.snapshot()."
                    )
                state_plan.append(
                    (
                        spec.input_name,
                        np.ascontiguousarray(
                            np.array(p.fixed_states[spec.input_name], copy=True)
                        ),
                    )
                )
        if p.mm_token_type_ids is not None:
            new_mm = list(p.mm_token_type_ids[:keep_len])
        else:
            new_mm = list(self.mm_token_type_ids[:keep_len])
            if len(new_mm) < keep_len:
                new_mm.extend([0] * (keep_len - len(new_mm)))
        new_cached_ids = list(self.cached_ids[:keep_len])
        if p.cached_grids is not None:
            grids = [(int(g[0]), int(g[1]), int(g[2])) for g in p.cached_grids]
            feats = list(p.cached_image_features or ())
            if len(grids) != len(feats):
                raise ValueError(
                    "Invalid multimodal snapshot: cached_grids/cached_image_features length mismatch."
                )
        else:
            grids = list(self.cached_grids)
            feats = list(self.cached_image_features)
        grids, feats = self._grids_for_mm_prefix(new_mm, grids, feats)
        if p.rope_delta is not None:
            new_rope_delta = int(p.rope_delta)
        elif grids:
            qvis = _load_qwen35_vision_module()
            grids_np = np.asarray(grids, dtype=np.int64)
            _, delta = qvis.build_mrope_position_ids(
                new_cached_ids,
                new_mm,
                grids_np,
                spatial_merge_size=self._vision_merge_size(),
            )
            new_rope_delta = int(delta)
        else:
            new_rope_delta = 0
        new_pending = list(p.pending_ids)
        # Apply all validated mutations.
        for name, arr in state_plan:
            self.past_kv[name] = arr
        self.mm_token_type_ids = new_mm
        self.cached_ids = new_cached_ids
        self.cached_grids = grids
        self.cached_image_features = feats
        self.rope_delta = new_rope_delta
        self.pending_ids = new_pending

    def reset(self) -> None:
        self.past_kv = self.runner.init_states()
        self.cached_ids = []
        self.pending_ids = []
        self.mm_token_type_ids = []
        self.cached_grids = []
        self.cached_image_features = []
        self.rope_delta = 0

    def rebuild_from_ids(
        self,
        full_ids: list[int],
        *,
        images: Sequence[Any] | None = None,
    ) -> None:
        ids_in = [int(t) for t in full_ids]
        records = list(images) if images else []
        if records:
            records = self._ensure_record_features(records)
            expanded, _grids_np, feats, _cfg, records = self._expand_with_records(
                ids_in, records
            )
            ids = [int(x) for x in expanded.input_ids.tolist()]
            mm = [int(x) for x in expanded.mm_token_type_ids.tolist()]
            self.reset()
            if not ids:
                return
            self.past_kv, rope_delta = self._recompute_prefix_state(
                ids,
                mm,
                [tuple(r.grid_thw) for r in records],
                feats,
                past_kv=self.past_kv,
            )
            self.cached_ids = ids
            self.pending_ids = []
            self.mm_token_type_ids = mm
            self.cached_grids = [tuple(r.grid_thw) for r in records]
            self.cached_image_features = list(feats)
            self.rope_delta = int(rope_delta)
            return
        self.reset()
        if not ids_in:
            return
        _, self.past_kv = self.runner.run_step(ids_in, 0, self.past_kv)
        self.cached_ids = ids_in
        self.pending_ids = []
        self.mm_token_type_ids = [0] * len(ids_in)

    def _restore_token_length(
        self,
        target_len: int,
        *,
        fixed_states: dict[str, np.ndarray] | None,
    ) -> None:
        target_len = int(target_len)
        if target_len < 0 or target_len > len(self.cached_ids):
            raise ValueError(
                f"Invalid token rollback length {target_len} for {len(self.cached_ids)} cached tokens."
            )
        for spec in self.runner.state_specs:
            cur = self.past_kv[spec.input_name]
            if spec.dynamic_len_axis is not None:
                axis = int(spec.dynamic_len_axis)
                idx = [slice(None)] * cur.ndim
                idx[axis] = slice(0, target_len)
                self.past_kv[spec.input_name] = np.ascontiguousarray(cur[tuple(idx)])
            else:
                if fixed_states is None or spec.input_name not in fixed_states:
                    raise ValueError(
                        f"Rollback of fixed hybrid state '{spec.input_name}' requires fixed states."
                    )
                self.past_kv[spec.input_name] = np.ascontiguousarray(
                    np.array(fixed_states[spec.input_name], copy=True)
                )
        self.cached_ids = list(self.cached_ids[:target_len])
        self.pending_ids = []
        self.mm_token_type_ids = list(self.mm_token_type_ids[:target_len])
        self.cached_grids, self.cached_image_features = self._grids_for_mm_prefix(
            self.mm_token_type_ids, self.cached_grids, self.cached_image_features
        )
        if self.cached_grids:
            qvis = _load_qwen35_vision_module()
            grids_np = np.asarray(self.cached_grids, dtype=np.int64)
            _, delta = qvis.build_mrope_position_ids(
                self.cached_ids,
                self.mm_token_type_ids,
                grids_np,
                spatial_merge_size=self._vision_merge_size(),
            )
            self.rope_delta = int(delta)
        else:
            self.rope_delta = 0

    def _rebuild_prefix_to_length(self, target_len: int) -> None:
        target_len = int(target_len)
        if target_len < 0 or target_len > len(self.cached_ids):
            raise ValueError(
                f"Invalid prefix rebuild length {target_len} for {len(self.cached_ids)} cached tokens."
            )
        ids = list(self.cached_ids[:target_len])
        mm = list(self.mm_token_type_ids[:target_len])
        grids, feats = self._grids_for_mm_prefix(
            mm, self.cached_grids, self.cached_image_features
        )
        fresh_states = self.runner.init_states()
        self.past_kv, rope_delta = self._recompute_prefix_state(
            ids, mm, grids, feats, past_kv=fresh_states
        )
        self.cached_ids = ids
        self.pending_ids = []
        self.mm_token_type_ids = mm
        self.cached_grids = grids
        self.cached_image_features = feats
        self.rope_delta = int(rope_delta)

    def _rollback_to_token_length(
        self,
        target_len: int,
        *,
        reference_len: int | None = None,
        reference_fixed_states: dict[str, np.ndarray] | None = None,
    ) -> None:
        target_len = int(target_len)
        has_images = bool(self.cached_grids) or any(
            int(t) == 1 for t in self.mm_token_type_ids[:target_len]
        )
        if not self.runner.has_fixed_states:
            self._restore_token_length(target_len, fixed_states=None)
            return
        if (
            reference_len is not None
            and target_len == int(reference_len)
            and reference_fixed_states
        ):
            self._restore_token_length(target_len, fixed_states=reference_fixed_states)
            return
        if not has_images:
            prefix = [int(t) for t in self.cached_ids[:target_len]]
            self.rebuild_from_ids(prefix)
            return
        self._rebuild_prefix_to_length(target_len)

    def on_sampling_updated(self) -> None:
        # Pure-ORT reads `self.cfg` dynamically on every step — zero generator rebuild needed.
        pass

    def kv_stats(self) -> dict[str, Any]:
        kv_bytes = int(sum(arr.nbytes for arr in self.past_kv.values()))
        if not self.past_kv:
            kv_dt = "float32"
        else:
            dtypes = sorted({str(arr.dtype) for arr in self.past_kv.values()})
            kv_dt = dtypes[0] if len(dtypes) == 1 else f"mixed({','.join(dtypes)})"
        return {
            "kv_tokens": self.kv_token_count(),
            "kv_cached_tokens": len(self.cached_ids),
            "kv_ram_mib": round(kv_bytes / (1024 * 1024), 2),
            "kv_dtype": kv_dt,
        }

    def prefill_and_decode(
        self,
        delta_ids: list[int],
        *,
        stop_strings: tuple[str, ...],
        stream: bool,
        images: Sequence[Any] | None = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        assert self.runner.sess is not None
        pre_turn_snap = self.snapshot()
        t_pre0 = time.monotonic()
        try:
            return self._prefill_and_decode_impl(
                delta_ids,
                stop_strings=stop_strings,
                stream=stream,
                images=images,
                on_delta=on_delta,
                t_pre0=t_pre0,
            )
        except Exception:
            self.rollback(pre_turn_snap)
            raise

    def _prefill_and_decode_impl(
        self,
        delta_ids: list[int],
        *,
        stop_strings: tuple[str, ...],
        stream: bool,
        images: Sequence[Any] | None = None,
        on_delta: Callable[[str], None] | None = None,
        t_pre0: float,
    ) -> dict[str, Any]:
        turn_records = list(images) if images else []
        if turn_records:
            turn_records = self._ensure_record_features(turn_records)
        had_multimodal_before = bool(self.cached_grids) or any(
            int(t) == 1 for t in self.mm_token_type_ids
        )
        merge_pending = bool(self.merge_pending_token)
        merged_pend_ids: list[int] = []
        if self.pending_ids:
            if merge_pending:
                merged_pend_ids = [int(x) for x in self.pending_ids]
            else:
                pend_len = len(self.cached_ids)
                if had_multimodal_before:
                    pend_pos = (
                        np.arange(
                            pend_len, pend_len + len(self.pending_ids), dtype=np.int64
                        )
                        + int(self.rope_delta)
                    )
                    pos3d = np.broadcast_to(
                        pend_pos.reshape(1, 1, -1),
                        (3, 1, len(self.pending_ids)),
                    ).copy()
                    _, self.past_kv = self.runner.run_step(
                        self.pending_ids,
                        pend_len,
                        self.past_kv,
                        position_ids=pos3d,
                    )
                else:
                    _, self.past_kv = self.runner.run_step(
                        self.pending_ids, pend_len, self.past_kv
                    )
                self.cached_ids.extend(self.pending_ids)
                self.mm_token_type_ids.extend([0] * len(self.pending_ids))
                self.pending_ids = []

        expanded = None
        delta_grids: list[tuple[int, int, int]] = []
        delta_feats: list[np.ndarray] = []
        spec = None
        merge_size = 2
        if turn_records:
            expanded, _grids_np, delta_feats, cfg, turn_records = (
                self._expand_with_records(delta_ids, turn_records)
            )
            delta_step_in = [int(x) for x in expanded.input_ids.tolist()]
            delta_mm = [int(x) for x in expanded.mm_token_type_ids.tolist()]
            delta_grids = [
                (int(r.grid_thw[0]), int(r.grid_thw[1]), int(r.grid_thw[2]))
                for r in turn_records
            ]
            spec = self.runner.vision_token_spec()
            merge_size = int(cfg.merge_size)
        else:
            delta_step_in = [int(x) for x in delta_ids]
            delta_mm = [0] * len(delta_step_in)
            if had_multimodal_before:
                merge_size = self._vision_merge_size()

        past_len_actual = len(self.cached_ids)
        merged_pend_len = len(merged_pend_ids)
        if merged_pend_len > 0:
            step_in = merged_pend_ids + delta_step_in
            step_mm = [0] * merged_pend_len + delta_mm
        else:
            step_in = delta_step_in
            step_mm = delta_mm

        kv_reused = past_len_actual + merged_pend_len
        prefill_new = len(delta_step_in)
        multimodal_after = had_multimodal_before or bool(turn_records)

        if turn_records:
            qvis = _load_qwen35_vision_module()
            full_ids = self.cached_ids + step_in
            full_mm = self.mm_token_type_ids + step_mm
            all_grids = list(self.cached_grids) + delta_grids
            all_grids_np = np.asarray(all_grids, dtype=np.int64).reshape(-1, 3)
            pos_full, new_rope_delta = qvis.build_mrope_position_ids(
                full_ids,
                full_mm,
                all_grids_np,
                spatial_merge_size=merge_size,
            )
            delta_pos = pos_full[:, past_len_actual : past_len_actual + len(step_in)]
            assert spec is not None
            token_embeds = self.runner.embed_token_ids(step_in)
            if merged_pend_len > 0:
                delta_merged = qvis.merge_image_embeddings(
                    token_embeds[:, merged_pend_len:, :],
                    delta_feats,
                    delta_step_in,
                    image_token_id=spec.image_token_id,
                )
                merged = np.ascontiguousarray(
                    np.concatenate(
                        [token_embeds[:, :merged_pend_len, :], delta_merged], axis=1
                    )
                )
            else:
                merged = qvis.merge_image_embeddings(
                    token_embeds,
                    delta_feats,
                    step_in,
                    image_token_id=spec.image_token_id,
                )
            logits, next_kv = self.runner.run_step(
                None,
                past_len_actual,
                self.past_kv,
                inputs_embeds=merged,
                position_ids=delta_pos[:, None, :],
                attention_mask=np.ones((1, past_len_actual + len(step_in)), dtype=np.int64),
            )
            self.past_kv = next_kv
            self.cached_ids.extend(step_in)
            self.mm_token_type_ids.extend(step_mm)
            self.cached_grids.extend(delta_grids)
            self.cached_image_features.extend(delta_feats)
            self.rope_delta = int(new_rope_delta)
        elif had_multimodal_before:
            delta_len = len(step_in)
            base_pos = (
                np.arange(past_len_actual, past_len_actual + delta_len, dtype=np.int64)
                + int(self.rope_delta)
            )
            delta_pos = np.broadcast_to(
                base_pos.reshape(1, 1, delta_len),
                (3, 1, delta_len),
            ).copy()
            logits, next_kv = self.runner.run_step(
                step_in,
                past_len_actual,
                self.past_kv,
                position_ids=delta_pos,
            )
            self.past_kv = next_kv
            self.cached_ids.extend(step_in)
            self.mm_token_type_ids.extend(step_mm)
        else:
            logits, next_kv = self.runner.run_step(
                step_in, past_len_actual, self.past_kv
            )
            self.past_kv = next_kv
            self.cached_ids.extend(step_in)
            self.mm_token_type_ids.extend(step_mm)

        ttft_s = time.monotonic() - t_pre0
        self.pending_ids = []
        prefill_end_len = len(self.cached_ids)
        prefill_fixed_snap = (
            self._capture_fixed_states() if self.runner.has_fixed_states else {}
        )

        generated: list[int] = []
        prev_text = ""
        prev_printed = ""
        holdback = stream_holdback_chars(stop_strings)
        emit_deltas = bool(stream or on_delta is not None)
        interrupted = False
        stopped_by_eos = False
        decode_steps = 0
        max_ctx_len = int(getattr(self.cfg, "max_context_len", 2048))
        max_gen = min(
            int(getattr(self.cfg, "max_new_tokens", 256)),
            max(1, max_ctx_len - len(self.cached_ids)),
        )

        next_tok = sample_token_ort(logits, self.cached_ids, self.cfg, self.rng)
        t_dec0 = time.monotonic()
        try:
            while len(generated) < max_gen:
                if next_tok in self.runner.eos_ids:
                    stopped_by_eos = True
                    break
                generated.append(next_tok)
                cur_text = self.decode(generated)
                trimmed, hit_stop = trim_stop_strings(cur_text, stop_strings)
                prev_text = trimmed
                if hit_stop:
                    keep_k = clean_prefix_token_count(self.decode, generated, trimmed)
                    generated = generated[:keep_k]
                    target_cached = prefill_end_len + keep_k
                    if target_cached < len(self.cached_ids):
                        self._rollback_to_token_length(
                            target_cached,
                            reference_len=prefill_end_len,
                            reference_fixed_states=prefill_fixed_snap,
                        )
                    else:
                        self.pending_ids = []
                    break
                if emit_deltas:
                    safe = trimmed.rstrip("\ufffd")
                    printable = (
                        (safe[:-holdback] if len(safe) > holdback else "")
                        if holdback > 0
                        else safe
                    )
                    if len(printable) > len(prev_printed):
                        chunk = printable[len(prev_printed) :]
                        if stream:
                            print(chunk, end="", flush=True)
                        if on_delta is not None:
                            on_delta(chunk)
                        prev_printed = printable
                if len(generated) >= max_gen or (len(self.cached_ids) + 1) >= max_ctx_len:
                    self.pending_ids = [next_tok]
                    break

                if multimodal_after:
                    dec_pos = np.full(
                        (3, 1, 1),
                        len(self.cached_ids) + int(self.rope_delta),
                        dtype=np.int64,
                    )
                    logits, self.past_kv = self.runner.run_step(
                        [next_tok],
                        len(self.cached_ids),
                        self.past_kv,
                        position_ids=dec_pos,
                    )
                else:
                    logits, self.past_kv = self.runner.run_step(
                        [next_tok], len(self.cached_ids), self.past_kv
                    )
                decode_steps += 1
                self.cached_ids.append(next_tok)
                self.mm_token_type_ids.append(0)
                next_tok = sample_token_ort(logits, self.cached_ids, self.cfg, self.rng)
        except KeyboardInterrupt:
            interrupted = True
            if generated and (not self.cached_ids or self.cached_ids[-1] != generated[-1]):
                self.pending_ids = [generated[-1]]

        dec_s = time.monotonic() - t_dec0
        if emit_deltas:
            final_printable = prev_text.rstrip("\ufffd")
            if len(final_printable) > len(prev_printed):
                tail = final_printable[len(prev_printed) :]
                if stream:
                    print(tail, end="", flush=True)
                if on_delta is not None:
                    on_delta(tail)
        if stream:
            print("", flush=True)

        result: dict[str, Any] = {
            "response": prev_text,
            "generated_ids": generated,
            "kv_reused_tokens": kv_reused,
            "prefill_new_tokens": prefill_new,
            "ttft_s": ttft_s,
            "decode_steps": decode_steps,
            "decode_s": dec_s,
            "interrupted": interrupted,
            "stopped_by_eos": stopped_by_eos,
        }
        if expanded is not None and turn_records:
            result["text_prompt_tokens"] = int(expanded.base_token_count)
            result["image_tokens"] = int(expanded.num_image_tokens)
            result["image_grids"] = [[int(x) for x in g] for g in delta_grids]
            result["image_token_spans"] = [
                [int(s[0]), int(s[1])] for s in expanded.image_token_spans
            ]
            result.update(self._vision_metrics_for_records(turn_records))
            if self.runner.vision_model_path is not None:
                result["vision_model"] = self.runner.vision_model_path.name
            elif self.runner.vision_encoder is not None:
                result["vision_model"] = self.runner.vision_encoder.model_path.name
        if multimodal_after:
            result["rope_delta"] = int(self.rope_delta)
        if merge_pending:
            result["merged_pending_tokens"] = int(merged_pend_len)
        return result


__all__ = [
    "ChatImageRecord",
    "DEFAULT_EXECUTION_PROVIDER",
    "EXECUTION_PROVIDERS",
    "LITENPU_EP_NAME",
    "LitenpuLlmRunner",
    "LitenpuOrtRunner",
    "OrtExecutionOptions",
    "OrtKvSlotState",
    "OrtMultiTurnBackend",
    "OrtStateSnapshot",
    "StateSpec",
    "_create_plugin_ep_session",
    "_ensure_plugin_ep_registered",
    "_resolve_ep_plugin_path",
    "apply_ort_session_options",
    "apply_process_cpu_affinity",
    "build_state_specs",
    "build_text_position_ids",
    "generate_text",
    "infer_state_dynamic_axis",
    "infer_state_initial_shape",
    "is_fixed_state_name",
    "is_state_input_name",
    "parse_cpu_affinity_spec",
    "parse_ort_spin_flag",
    "prepare_position_ids",
    "query_device_telemetry",
    "resolve_present_output_name",
    "sample_next_token",
    "sample_token_ort",
]
