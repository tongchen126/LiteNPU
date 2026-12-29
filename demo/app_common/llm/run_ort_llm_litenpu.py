#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Standalone Pure-`onnxruntime` Stateful KV-Cache LLM Runner for LiteNPU.

Loads an exported or rewritten LiteNPU LLM bundle (`model.onnx` +
`pkgs/*.pkg.bin` + `llm_manifest.json` + `tokenizer.json`), registers
`liblitenpu_ort.so`, runs prefill (`{M=32}` strip-mining + multi-core sharding)
and autoregressive decode (`{M=1}` zero-copy dual-core fast path), prints
latency/VRAM/dual-core hardware telemetry, and optionally verifies 0-ULP
bit-exact silicon parity against `GoldenTileEmulator`.

Completely independent of `onnxruntime-genai` (see `run_genai_litenpu.py` for
the standalone `onnxruntime-genai` runner).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort

_LLM_DIR = Path(__file__).resolve().parent
_LITENPU_ROOT = _LLM_DIR.parents[2]
if str(_LITENPU_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_LITENPU_ROOT.parent))
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu", str(_LITENPU_ROOT / "__init__.py"), submodule_search_locations=[str(_LITENPU_ROOT)]
    )
    if _spec is not None and _spec.loader is not None:
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules["litenpu"] = _mod
        _spec.loader.exec_module(_mod)

from litenpu.demo.app_common.llm.chat_common import (
    detect_chat_template,
    resolve_capability_settings,
)
from litenpu.demo.app_common.llm.llm_common import (
    SPECIAL_STOP_TOKENS,
    _scrub_paths_in_text,
    collect_hw_fingerprint,
    encode_hf_ids,
    format_chat_prompt,
    load_hf_tokenizer,
    query_device_telemetry,
    sanitize_telemetry_path,
    summarize_hw_telemetry_delta,
    summarize_ort_profile_json,
    verify_bundle_hw_parity,
)
from litenpu.demo.app_common.llm.qwen35_vision import (
    PreprocessedImage,
    Qwen35VisionEncoder,
    build_mrope_position_ids,
    encode_preprocessed_images,
    expand_image_placeholders,
    load_vision_processor_config,
    merge_image_embeddings,
    preprocess_image,
    resolve_vision_encoder_model_path,
    vision_token_ids_from_llm_config,
    VisionTokenIds,
)

EXECUTION_PROVIDERS: tuple[str, ...] = ("custom_op", "plugin_ep")
DEFAULT_EXECUTION_PROVIDER: str = "custom_op"
LITENPU_EP_NAME: str = "LiteNPUExecutionProvider"

try:
    from litenpu.adapters.onnxruntime.run_ort_litenpu import (
        create_litenpu_ort_session as _shared_create_litenpu_ort_session,
        ensure_plugin_ep_registered as _shared_ensure_plugin_ep_registered,
        resolve_ep_plugin_path as _shared_resolve_ep_plugin_path,
    )
except ImportError:
    _shared_create_litenpu_ort_session = None  # type: ignore[assignment]
    _shared_ensure_plugin_ep_registered = None  # type: ignore[assignment]
    _shared_resolve_ep_plugin_path = None  # type: ignore[assignment]


def _resolve_ep_plugin_path(
    ep_plugin_so: Path | str | None = None,
    *,
    plugin_path: Path | str | None = None,
    search_dirs: Sequence[Path | str] = (),
) -> Path:
    if _shared_resolve_ep_plugin_path is not None:
        return _shared_resolve_ep_plugin_path(
            ep_plugin_so, plugin_path=plugin_path, search_dirs=search_dirs
        )
    if ep_plugin_so is not None:
        p = Path(ep_plugin_so)
        if not p.is_file():
            raise FileNotFoundError(f"ORT Plugin EP library not found: {p}")
        return p
    cands: list[Path] = []
    if plugin_path is not None:
        pp = Path(plugin_path)
        if pp.name == "liblitenpu_ort_ep.so":
            cands.append(pp)
        cands.append(pp.parent / "liblitenpu_ort_ep.so")
    for d in search_dirs:
        if d is not None:
            cands.append(Path(d) / "liblitenpu_ort_ep.so")
    from litenpu.common import get_build_dir

    cands.extend(
        (
            get_build_dir("stage3b_drv_x86", "liblitenpu_ort_ep.so"),
            get_build_dir("driver", "liblitenpu_ort_ep.so"),
            get_build_dir("ort_adapter", "liblitenpu_ort_ep.so"),
            get_build_dir("demo_pcie_linux", "liblitenpu_ort_ep.so"),
            get_build_dir("stage3b_mock", "liblitenpu_ort_ep.so"),
        )
    )
    for cand in cands:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "liblitenpu_ort_ep.so not found; pass --ep-plugin or build with `make -C driver ort_plugin_ep`."
    )


def _ensure_plugin_ep_registered(
    ep_plugin_so: Path | str,
    *,
    provider_name: str = LITENPU_EP_NAME,
) -> Any:
    if _shared_ensure_plugin_ep_registered is not None:
        return _shared_ensure_plugin_ep_registered(ep_plugin_so, provider_name=provider_name)
    existing = [d for d in ort.get_ep_devices() if d.ep_name == provider_name]
    if existing:
        return existing[0]
    p = Path(ep_plugin_so)
    if not p.is_file():
        raise FileNotFoundError(f"ORT Plugin EP library not found: {p}")
    ort.register_execution_provider_library(provider_name, str(p.resolve()))
    existing = [d for d in ort.get_ep_devices() if d.ep_name == provider_name]
    if not existing:
        raise RuntimeError(f"Registered '{provider_name}' but ort.get_ep_devices() found no device.")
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
    if _shared_create_litenpu_ort_session is not None:
        return _shared_create_litenpu_ort_session(
            model_path,
            execution_provider="plugin_ep",
            ep_plugin_path=ep_plugin_so,
            ep_dev=ep_dev,
            device_uri=device_uri,
            engine_mask=engine_mask,
            fallback_policy=fallback_policy,
            base_dir=base_dir,
            sess_options=sess_options,
        )
    opts: dict[str, str] = {"device_uri": str(device_uri), "base_dir": str(base_dir.resolve())}
    if engine_mask is not None and str(engine_mask).strip():
        opts["engine_mask"] = hex(engine_mask) if isinstance(engine_mask, int) else str(engine_mask).strip()
    if fallback_policy is not None and str(fallback_policy).strip():
        opts["fallback_policy"] = str(fallback_policy).strip()
    sess_options.add_provider_for_devices([ep_dev], opts)
    return ort.InferenceSession(str(model_path), sess_options=sess_options)


# --------------------------------------------------------------------------- #
# Token Sampling                                                              #
# --------------------------------------------------------------------------- #


def sample_next_token(
    logits: np.ndarray,
    generated_ids: list[int],
    *,
    temperature: float = 0.0,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    rng: np.random.Generator | None = None,
) -> int:
    vec = logits.astype(np.float64).copy()
    if repetition_penalty > 1.0 and generated_ids:
        for tid in set(generated_ids[-64:]):
            if 0 <= tid < vec.size:
                if vec[tid] > 0.0:
                    vec[tid] /= repetition_penalty
                else:
                    vec[tid] *= repetition_penalty
    if temperature <= 1e-6:
        return int(np.argmax(vec))
    vec = vec / float(temperature)
    vec -= np.max(vec)
    probs = np.exp(vec)
    probs /= np.sum(probs)
    order = np.argsort(probs)[::-1]
    sorted_p = probs[order]
    cdf = np.cumsum(sorted_p)
    cutoff = int(np.searchsorted(cdf, top_p)) + 1
    top_idx = order[: max(1, cutoff)]
    top_probs = probs[top_idx]
    top_probs /= np.sum(top_probs)
    gen = rng if rng is not None else np.random.default_rng()
    return int(gen.choice(top_idx, p=top_probs))


# --------------------------------------------------------------------------- #
# Stateful KV-Cache Pure-ORT Runner                                           #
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
    """Infer zero-token initial shape for a past-state input from ORT metadata.

    Fixed positive integer dimensions are preserved; symbolic/None dims become
    `0` on the token-sequence axis and `1` elsewhere (batch/head dims).
    """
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
    # Legacy/exported KV graphs grow along axis 2 (past_sequence_length).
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
    """Build generic `StateSpec`s for every ORT graph input with `past` in its name."""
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
    """Normalize caller-supplied 1D/2D/3D positions to the graph input rank.

    A 3D `[3,B,S]` tensor is accepted as-is for future multimodal/image support;
    a caller-supplied 2D `[B,S]` text tensor is replicated across the 3 M-RoPE axes
    when the graph expects rank 3.
    """
    arr = np.asarray(position_ids)
    if arr.ndim == 3:
        if rank >= 3:
            return np.ascontiguousarray(arr.astype(dtype, copy=False))
        return np.ascontiguousarray(arr[0].astype(dtype, copy=False))
    if arr.ndim == 2:
        if rank >= 3:
            if arr.shape[0] == 3:
                return np.ascontiguousarray(arr[:, None, :].astype(dtype, copy=False))
            return np.broadcast_to(
                arr.reshape(1, arr.shape[0], arr.shape[1]),
                (3, arr.shape[0], arr.shape[1]),
            ).copy().astype(dtype, copy=False)
        return np.ascontiguousarray(arr.astype(dtype, copy=False))
    if arr.ndim == 1:
        if rank <= 1:
            return arr.astype(dtype, copy=False)
        if rank == 2:
            return arr.reshape(1, -1).astype(dtype, copy=False)
        return np.broadcast_to(
            arr.reshape(1, 1, arr.shape[0]),
            (3, 1, arr.shape[0]),
        ).copy().astype(dtype, copy=False)
    raise ValueError(f"Unsupported position_ids rank {arr.ndim}; expected 1D/2D/3D.")


class LitenpuOrtRunner:
    """Context-managed pure-`onnxruntime` LLM runner reusing one resident FPGA session."""

    def __init__(
        self,
        bundle_dir: Path,
        plugin_so: Path | None,
        uri: str,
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
                f"Unsupported execution_provider={execution_provider!r}; expected one of {EXECUTION_PROVIDERS}."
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
        self.uri = uri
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
        self.manifest = json.loads((self.bundle_dir / "llm_manifest.json").read_text(encoding="utf-8"))
        self.lcfg = self.manifest["llm_config"]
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
        self.vision_encoder: Qwen35VisionEncoder | None = None
        self.vision_model_path: Path | None = None
        self._vision_feature_cache: dict[
            tuple[Any, ...], tuple[PreprocessedImage, np.ndarray]
        ] = {}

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
            self.ort_profile_error = _scrub_paths_in_text(str(exc), (prof_dir,))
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
            self.ort_profile_error = _scrub_paths_in_text(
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
        # Match onnxruntime-genai's default ORT_ENABLE_ALL so host FP16/FP32 RMSNorm/Cast ops
        # fuse cleanly (all NPU linear ops are opaque LiteNPUSubgraph CustomOps, unaffected by CPU QDQ bugs).
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Cap ORT CPU spin-wait threads so host threads do not contend with PCIe NPU IRQ wakeups
        # during multi-core parallel group execution.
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
                (tele_loaded["mem_used_bytes"] - tele_before["mem_used_bytes"]) / (1024 * 1024), 2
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
        if hasattr(self, "_host_iobinding"):
            self._host_iobinding = None
        self.sess = None
        self.embed_sess = None
        if self.vision_encoder is not None:
            self.vision_encoder.close()
        if self._prev_uri is None:
            os.environ.pop("LITENPU_DEVICE_URI", None)
        else:
            os.environ["LITENPU_DEVICE_URI"] = self._prev_uri
        if self._prev_pkg_dir is None:
            os.environ.pop("LITENPU_ORT_PKG_DIR", None)
        else:
            os.environ["LITENPU_ORT_PKG_DIR"] = self._prev_pkg_dir

    def __exit__(self, *args: object) -> None:
        self.close()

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
            n_kv = int(spec.init_shape[1]) if len(spec.init_shape) >= 2 and spec.init_shape[1] > 0 else self.n_kv
            h_d = int(spec.init_shape[3]) if len(spec.init_shape) >= 4 and spec.init_shape[3] > 0 else self.head_dim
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
            for key in ("embed_tokens_model", "embed_tokens", "embedding_model", "embed_model", "embed_path"):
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
            raise RuntimeError(f"Embedding sidecar '{path}' must have at least one input and output.")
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
            raise RuntimeError("Embedding sidecar session is not initialized; enter LitenpuOrtRunner first.")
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
            scalar = bool(value)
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
                am = np.asarray(attention_mask, dtype=m_dt)
            else:
                am = np.ones((1, total_len), dtype=m_dt)
            feeds["attention_mask"] = np.ascontiguousarray(am)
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
            feeds["use_cache_branch"] = np.asarray([past_len > 0], dtype=u_dt)
        if "num_logits_to_keep" in self.in_meta:
            n_val = (
                int(self.num_logits_to_keep_value)
                if num_logits_to_keep is None
                else int(num_logits_to_keep)
            )
            feeds["num_logits_to_keep"] = self._make_scalar_input_feed(
                self.in_meta["num_logits_to_keep"], n_val
            )
        return feeds

    def _run_session_step(self, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        """Run one decoder step via legacy `session.run()` or opt-in HOST CPU IoBinding.

        When `use_host_iobinding=False` (default), runs the legacy `self.sess.run()`
        path unchanged. When `use_host_iobinding=True`, uses ORT **HOST CPU**
        `session.io_binding()` with pre-bound contiguous host NumPy input buffers
        (`bind_cpu_input`) and CPU output binding (`bind_output(..., device_type="cpu")`).
        This is HOST CPU IoBinding only (NOT device zero-copy; device-resident
        IoBinding belongs strictly to Stage 3B ORT >= 1.23 Plugin EP).
        """
        assert self.sess is not None, "LitenpuOrtRunner must be entered via 'with'"
        if not getattr(self, "use_host_iobinding", False):
            return list(self.sess.run(self.out_names, feeds))

        iob = getattr(self, "_host_iobinding", None)
        inputs_cache = getattr(self, "_host_iobinding_inputs", None)
        if inputs_cache is None:
            inputs_cache = {}
            self._host_iobinding_inputs = inputs_cache
        if iob is None:
            iob = self.sess.io_binding()
            self._host_iobinding = iob
            inputs_cache.clear()
        elif inputs_cache and set(inputs_cache.keys()) != set(feeds.keys()):
            if hasattr(iob, "clear_binding_inputs"):
                iob.clear_binding_inputs()
            inputs_cache.clear()
        for name, raw_val in feeds.items():
            arr = (
                np.ascontiguousarray(raw_val)
                if isinstance(raw_val, np.ndarray)
                else np.ascontiguousarray(np.asarray(raw_val))
            )
            buf = inputs_cache.get(name)
            if (
                buf is not None
                and buf.shape == arr.shape
                and buf.dtype == arr.dtype
                and buf.flags["C_CONTIGUOUS"]
            ):
                np.copyto(buf, arr)
            else:
                buf = np.empty(arr.shape, dtype=arr.dtype, order="C")
                np.copyto(buf, arr)
                inputs_cache[name] = buf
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

    def _resolve_vision_encoder(self) -> Qwen35VisionEncoder:
        path = resolve_vision_encoder_model_path(self.bundle_dir, self.manifest)
        if self.vision_encoder is None or self.vision_model_path != path:
            hidden = int(self.lcfg.get("hidden_size", 0)) or None
            self.vision_encoder = Qwen35VisionEncoder(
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
        try:
            path = resolve_vision_encoder_model_path(self.bundle_dir, manifest)
        except Exception as exc:
            return {
                "supported": False,
                "reason": f"vision encoder asset unavailable: {exc}",
            }
        try:
            vision_token_ids_from_llm_config(lcfg)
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
            cfg = load_vision_processor_config(self.bundle_dir, manifest)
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
        image_paths: Sequence[str | Path],
        max_pixels: int | None,
    ) -> tuple[
        list[tuple[PreprocessedImage, np.ndarray]],
        Any,
        int,
        float,
        float,
    ]:
        cfg = load_vision_processor_config(self.bundle_dir, self.manifest)
        cap = cfg.effective_max_pixels(max_pixels)
        results: list[tuple[PreprocessedImage, np.ndarray] | None] = [None] * len(
            image_paths
        )
        pending: list[tuple[int, tuple[Any, ...], PreprocessedImage]] = []
        t_pre0 = time.monotonic()
        for idx, raw_path in enumerate(image_paths):
            p = Path(raw_path)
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
            pre = preprocess_image(p, config=cfg, max_pixels=cap)
            pending.append((idx, key, pre))
        preprocess_s = time.monotonic() - t_pre0
        encode_s = 0.0
        if pending:
            t_enc0 = time.monotonic()
            encoder = self._resolve_vision_encoder()
            feats_list = encode_preprocessed_images(
                encoder, [pre for _, _, pre in pending]
            )
            encode_s = time.monotonic() - t_enc0
            for (idx, key, pre), feats in zip(pending, feats_list):
                item = (pre, feats)
                results[idx] = item
                self._vision_feature_cache[key] = item
        final_results: list[tuple[PreprocessedImage, np.ndarray]] = []
        for item in results:
            if item is None:
                raise RuntimeError("Internal error: missing encoded image result.")
            final_results.append(item)
        return final_results, cfg, int(cap), float(preprocess_s), float(encode_s)

    def encode_image_paths(
        self,
        image_paths: Sequence[str | Path],
        max_pixels: int | None = None,
    ) -> tuple[
        list[tuple[PreprocessedImage, np.ndarray]],
        Any,
        int,
        float,
        float,
    ]:
        """Public wrapper: preprocess + host-CPU vision-encode image paths (cached)."""
        return self._encode_image_paths(image_paths, max_pixels)

    def vision_token_spec(self) -> VisionTokenIds:
        return vision_token_ids_from_llm_config(self.lcfg)

    def validate_image_placeholders(
        self,
        base_ids: Sequence[int],
        num_images: int,
        token_ids_spec: VisionTokenIds | None = None,
    ) -> VisionTokenIds:
        """Validate one wrapped `<|image_pad|>` placeholder per supplied image."""
        spec = token_ids_spec or self.vision_token_spec()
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
        image_paths: Sequence[Path],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        raw_prompt: bool,
        stream: bool,
        seed: int,
        thinking: bool,
        effort: str | None,
        max_pixels: int | None,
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
        token_ids_spec = vision_token_ids_from_llm_config(self.lcfg)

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
        expanded = expand_image_placeholders(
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
        pos_flat, rope_delta = build_mrope_position_ids(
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
        merged_embeds = merge_image_embeddings(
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
            repetition_penalty=repetition_penalty,
            rng=rng,
        )
        prev_text = ""

        # 2. Decode loop: position = past_len + rope_delta across all 3 axes.
        t_dec0 = time.monotonic()
        decode_steps = 0
        past_len = prompt_len
        decode_pos = prompt_len + int(rope_delta)
        while len(generated) < max_new_tokens:
            if next_tok in self.eos_ids:
                break
            generated.append(next_tok)
            if stream:
                cur_text = self.tok.decode(generated, skip_special_tokens=True)
                delta = cur_text[len(prev_text) :]
                if delta:
                    print(delta, end="", flush=True)
                prev_text = cur_text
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
                repetition_penalty=repetition_penalty,
                rng=rng,
            )

        dec_s = time.monotonic() - t_dec0
        if stream:
            print("", flush=True)

        tele_end = query_device_telemetry(self.lib_so, self.uri)
        response_text = self.tok.decode(generated, skip_special_tokens=True)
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
        repetition_penalty: float = 1.1,
        raw_prompt: bool = False,
        stream: bool = True,
        seed: int = 42,
        thinking: bool = False,
        effort: str | None = None,
        image_paths: Sequence[str | Path] | None = None,
        max_pixels: int | None = None,
    ) -> dict[str, Any]:
        assert self.sess is not None, "LitenpuOrtRunner must be entered via 'with'"
        if image_paths is not None:
            if isinstance(image_paths, (str, Path)):
                image_list = [Path(image_paths)]
            else:
                image_list = [Path(p) for p in image_paths]
        else:
            image_list = []
        if image_list:
            return self._generate_with_images(
                prompt,
                image_list,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                raw_prompt=raw_prompt,
                stream=stream,
                seed=seed,
                thinking=thinking,
                effort=effort,
                max_pixels=max_pixels,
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

        # 1. Prefill pass (S = prompt_len, exercises {M=32} strip-mining / dual-core sharding)
        t_pre0 = time.monotonic()
        logits, past_kv = self.run_step(prompt_ids, 0, past_kv)
        ttft_s = time.monotonic() - t_pre0

        generated: list[int] = []
        next_tok = sample_next_token(
            logits,
            generated,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            rng=rng,
        )
        prev_text = ""

        # 2. Autoregressive Decode loop (S = 1, exercises {M=1} dual-core fast path)
        t_dec0 = time.monotonic()
        decode_steps = 0
        pos = prompt_len
        while len(generated) < max_new_tokens:
            if next_tok in self.eos_ids:
                break
            generated.append(next_tok)
            if stream:
                cur_text = self.tok.decode(generated, skip_special_tokens=True)
                delta = cur_text[len(prev_text) :]
                if delta:
                    print(delta, end="", flush=True)
                prev_text = cur_text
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
                repetition_penalty=repetition_penalty,
                rng=rng,
            )

        dec_s = time.monotonic() - t_dec0
        if stream:
            print("", flush=True)

        tele_end = query_device_telemetry(self.lib_so, self.uri)
        response_text = self.tok.decode(generated, skip_special_tokens=True)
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
            "decode_tok_s": round(decode_steps / max(dec_s, 1e-6), 2) if decode_steps > 0 else 0.0,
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


# Backward-compatible alias within the standalone ORT runner module.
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
    repetition_penalty: float = 1.1,
    raw_prompt: bool = False,
    stream: bool = True,
    seed: int = 42,
    thinking: bool = False,
    effort: str | None = None,
    image_paths: Sequence[str | Path] | None = None,
    max_pixels: int | None = None,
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
            repetition_penalty=repetition_penalty,
            raw_prompt=raw_prompt,
            stream=stream,
            seed=seed,
            thinking=thinking,
            effort=effort,
            image_paths=image_paths,
            max_pixels=max_pixels,
        )


def _build_ort_metrics_summary(
    manifest: dict[str, Any],
    runs: Sequence[dict[str, Any]],
    *,
    vram_allocated_mib: float | None,
    vram_total_mib: float | None,
    ort_profile_enabled: bool,
) -> dict[str, Any]:
    """Aggregate per-model prefill/decode/VRAM/telemetry metrics across CLI runs."""
    ttft_vals = [float(r["ttft_ms"]) for r in runs if r.get("ttft_ms") is not None]
    pre_tps = [float(r["prefill_tok_s"]) for r in runs if r.get("prefill_tok_s") is not None]
    dec_ms = [
        float(r["decode_ms_per_tok"])
        for r in runs
        if int(r.get("decode_steps", 0)) > 0 and r.get("decode_ms_per_tok") is not None
    ]
    dec_tps = [
        float(r["decode_tok_s"])
        for r in runs
        if int(r.get("decode_steps", 0)) > 0 and r.get("decode_tok_s") is not None
    ]
    hw_runs = [r["hw_telemetry"] for r in runs if isinstance(r.get("hw_telemetry"), dict)]
    h2c_vals = [int(t["h2c_bytes"]) for t in hw_runs if t.get("h2c_bytes") is not None]
    c2h_vals = [int(t["c2h_bytes"]) for t in hw_runs if t.get("c2h_bytes") is not None]
    jobs_vals = [int(t["jobs_completed"]) for t in hw_runs if t.get("jobs_completed") is not None]
    cyc_vals = [int(t["hw_cycles"]) for t in hw_runs if t.get("hw_cycles") is not None]
    fail_vals = [int(t["failed_jobs"]) for t in hw_runs if t.get("failed_jobs") is not None]

    return {
        "model": manifest.get("repo_id"),
        "architecture": manifest.get("architecture"),
        "parallel_profile": manifest.get("parallel_profile"),
        "prefill_m": manifest.get("prefill_m"),
        "runs_count": len(runs),
        "session_load_s": runs[0].get("session_load_s") if runs else None,
        "ttft_ms_mean": round(float(np.mean(ttft_vals)), 2) if ttft_vals else None,
        "ttft_ms_median": round(float(np.median(ttft_vals)), 2) if ttft_vals else None,
        "prefill_tok_s_mean": round(float(np.mean(pre_tps)), 2) if pre_tps else None,
        "decode_ms_per_tok_mean": round(float(np.mean(dec_ms)), 2) if dec_ms else None,
        "decode_tok_s_mean": round(float(np.mean(dec_tps)), 2) if dec_tps else None,
        "estimated_vram_1x_mib": round(
            manifest.get("estimated_vram_1x_bytes", 0) / (1024 * 1024), 2
        ),
        "vram_allocated_mib": vram_allocated_mib,
        "vram_total_mib": vram_total_mib,
        "h2c_bytes_total": int(sum(h2c_vals)) if h2c_vals else None,
        "c2h_bytes_total": int(sum(c2h_vals)) if c2h_vals else None,
        "jobs_completed_total": int(sum(jobs_vals)) if jobs_vals else None,
        "hw_cycles_total": int(sum(cyc_vals)) if cyc_vals else None,
        "failed_jobs_total": int(sum(fail_vals)) if fail_vals else None,
        "ort_profile_enabled": bool(ort_profile_enabled),
    }


def _print_image_unsupported(reason: str | None = None) -> None:
    detail = f": {reason}" if reason else ""
    print(
        f"[ort] 当前模型不支持图像输入 (unsupported){detail}. "
        "Image input requires a Qwen3.5 vision bundle (manifest vision_encoder_model, "
        "vision token ids in llm_config, an inputs_embeds decoder with rank-3 position_ids "
        "and embedding sidecar), a chatml chat template, and cv2.",
        file=sys.stderr,
        flush=True,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run exported/rewritten LiteNPU W4A8 LLM bundle via pure ONNX Runtime."
    )
    p.add_argument("--bundle-dir", type=Path, required=True, help="Exported bundle directory (model.onnx, pkgs/, llm_manifest.json).")
    p.add_argument(
        "--execution-provider",
        choices=EXECUTION_PROVIDERS,
        default=DEFAULT_EXECUTION_PROVIDER,
        help="Execution backend: custom_op (default, liblitenpu_ort.so) or plugin_ep (LiteNPUExecutionProvider, liblitenpu_ort_ep.so).",
    )
    p.add_argument("--plugin", type=Path, default=None, help="Path to liblitenpu_ort.so (required when --execution-provider=custom_op).")
    p.add_argument(
        "--ep-plugin",
        type=Path,
        default=None,
        help="Path to liblitenpu_ort_ep.so (when --execution-provider=plugin_ep; auto-resolves sibling/bundle/build dir if omitted).",
    )
    p.add_argument(
        "--engine-mask",
        type=str,
        default=None,
        help="Optional engine bitmask forwarded to LiteNPUExecutionProvider (e.g. 0x1, 0x3).",
    )
    p.add_argument(
        "--fallback-policy",
        choices=("disabled", "auto_cpu", "force_cpu", "inherit"),
        default=None,
        help="Optional fallback policy forwarded to LiteNPUExecutionProvider.",
    )
    p.add_argument("--hw-dir", type=Path, default=None, help="Optional HW build directory for --verify-hw-parity.")
    p.add_argument("--uri", type=str, default="npu://", help="LiteNPU device URI (default: npu://).")
    p.add_argument("--prompt", type=str, action="append", default=None, help="Prompt string (repeatable).")
    p.add_argument(
        "--image",
        type=Path,
        action="append",
        default=None,
        help="Image file attached to each prompt before its text (repeatable; Qwen3.5 multimodal).",
    )
    p.add_argument(
        "--image-max-pixels",
        type=int,
        default=None,
        help=(
            "Maximum resized-image pixels (default: min(processor longest_edge, 262144); "
            "1080p input is safely downscaled; must be >= processor shortest_edge)."
        ),
    )
    p.add_argument("--raw-prompt", action="store_true", help="Do not apply chat template.")
    p.add_argument("--max-new-tokens", type=int, default=64, help="Maximum generated tokens per prompt.")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = greedy).")
    p.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling top-p.")
    p.add_argument("--repetition-penalty", type=float, default=1.1, help="Repetition penalty (>= 1.0).")
    think_group = p.add_mutually_exclusive_group()
    think_group.add_argument(
        "--thinking",
        dest="thinking",
        action="store_true",
        default=None,
        help="Enable model thinking mode in the chat template (if supported; default off).",
    )
    think_group.add_argument(
        "--no-thinking",
        dest="thinking",
        action="store_false",
        default=None,
        help="Disable model thinking mode in the chat template (default).",
    )
    p.add_argument(
        "--effort",
        type=str.lower,
        default=None,
        choices=("low", "medium", "high", "off"),
        help="Reasoning effort (currently unsupported: native template reasoning_effort rendering is not implemented; prints a hint when non-off is requested).",
    )
    p.set_defaults(thinking=None)
    p.add_argument("--intra-threads", type=int, default=None, help="ORT intra-op CPU thread cap (default: min(4, cpu_count)).")
    p.add_argument("--verify-hw-parity", action="store_true", help="Verify 0-ULP silicon parity against GoldenTileEmulator.")
    p.add_argument("--parity-layers", type=int, default=2, help="Number of layers to check for --verify-hw-parity.")
    p.add_argument(
        "--ort-profile",
        action="store_true",
        default=False,
        help="Enable opt-in ONNX Runtime per-operator profiling (default: off; non-fatal on profiling errors).",
    )
    p.add_argument(
        "--ort-profile-dir",
        type=Path,
        default=None,
        help="Optional directory for ORT profile trace JSON files when --ort-profile is enabled.",
    )
    p.add_argument(
        "--host-iobinding",
        action="store_true",
        default=False,
        help=(
            "Experimental opt-in (default: off): run ORT decoder steps via HOST CPU "
            "io_binding() with pre-bound contiguous host input buffers (NOT device zero-copy; "
            "device IoBinding belongs strictly to Stage 3B ORT >= 1.23 Plugin EP)."
        ),
    )
    p.add_argument(
        "--json-out",
        "--metrics-json",
        dest="json_out",
        type=Path,
        default=None,
        help="Optional path to save benchmark JSON metrics & hardware fingerprint report.",
    )
    args = p.parse_args(argv)
    if args.execution_provider == "custom_op" and args.plugin is None:
        p.error("--plugin is required when --execution-provider=custom_op.")
    if args.image and args.raw_prompt:
        p.error("--image cannot be combined with --raw-prompt.")
    if args.image_max_pixels is not None and int(args.image_max_pixels) <= 0:
        p.error("--image-max-pixels must be a positive integer.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    prompts = args.prompt or ["Explain what an FPGA is in two simple sentences."]
    report: dict[str, Any] = {
        "engine": "onnxruntime",
        "bundle_dir": sanitize_telemetry_path(args.bundle_dir),
        "uri": args.uri,
        "runs": [],
    }
    if args.execution_provider == "plugin_ep":
        report["execution_provider"] = "plugin_ep"
    if args.image:
        report["image_paths"] = [sanitize_telemetry_path(p) for p in args.image]
        for raw_image in args.image:
            image_p = Path(raw_image)
            if not image_p.is_file():
                print(
                    f"[ort] Image file not found: {image_p}",
                    file=sys.stderr,
                    flush=True,
                )
                return 2

    if args.verify_hw_parity:
        parity_plugin = (
            args.plugin
            if args.plugin is not None
            else _resolve_ep_plugin_path(
                args.ep_plugin,
                plugin_path=args.plugin,
                search_dirs=(args.bundle_dir,),
            )
        )
        print(f"[parity] Checking 0-ULP hardware parity on {args.uri}...", flush=True)
        parity = verify_bundle_hw_parity(
            args.bundle_dir, parity_plugin, args.hw_dir, args.uri, max_layers_check=args.parity_layers
        )
        report["hw_parity"] = parity
        print(f"[parity] {parity}", flush=True)

    template_spec = detect_chat_template(args.bundle_dir)
    try:
        eff_thinking, eff_effort, cap_hints = resolve_capability_settings(
            template_spec,
            thinking=args.thinking,
            effort=args.effort,
        )
    except ValueError as exc:
        raise SystemExit(f"invalid --effort: {exc}") from exc
    for hint in cap_hints:
        print(hint, flush=True)

    eff_profile_dir = args.ort_profile_dir
    if args.ort_profile and eff_profile_dir is None and args.json_out is not None:
        eff_profile_dir = args.json_out.parent

    with LitenpuOrtRunner(
        args.bundle_dir,
        args.plugin,
        args.uri,
        intra_op_num_threads=args.intra_threads,
        hw_dir=args.hw_dir,
        enable_ort_profile=bool(args.ort_profile),
        ort_profile_dir=eff_profile_dir,
        use_host_iobinding=bool(args.host_iobinding),
        execution_provider=args.execution_provider,
        ep_plugin_so=args.ep_plugin,
        engine_mask=args.engine_mask,
        fallback_policy=args.fallback_policy,
    ) as runner:
        if args.image:
            if template_spec.family != "chatml":
                _print_image_unsupported(
                    "image input requires a chatml chat template; "
                    f"bundle template family is '{template_spec.family}'"
                )
                return 2
            image_cap = runner.image_support(max_pixels=args.image_max_pixels)
            if not image_cap["supported"]:
                _print_image_unsupported(
                    str(image_cap.get("reason") or "unsupported image bundle")
                )
                return 2
        for idx, pr in enumerate(prompts):
            if args.image:
                print(
                    f"\n=== [ort] Prompt {idx + 1} (+{len(args.image)} image(s)): {pr} ===",
                    flush=True,
                )
            else:
                print(f"\n=== [ort] Prompt {idx + 1}: {pr} ===", flush=True)
            try:
                res = runner.generate(
                    pr,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    repetition_penalty=args.repetition_penalty,
                    raw_prompt=args.raw_prompt,
                    stream=True,
                    thinking=eff_thinking,
                    effort=eff_effort,
                    image_paths=args.image,
                    max_pixels=args.image_max_pixels,
                )
            except (FileNotFoundError, ValueError, RuntimeError) as exc:
                if args.image:
                    print(f"[ort] Image input error: {exc}", file=sys.stderr, flush=True)
                    return 2
                raise
            report["runs"].append(res)
            print(
                f"[metrics] engine=onnxruntime prompt_toks={res['prompt_tokens']} "
                f"gen_toks={res['generated_tokens']} TTFT={res['ttft_ms']}ms ({res['prefill_tok_s']} tok/s) "
                f"decode={res['decode_ms_per_tok']}ms/tok ({res['decode_tok_s']} tok/s) "
                f"load={res['session_load_s']}s",
                flush=True,
            )
            if "image_tokens" in res:
                print(
                    f"[image] count={res['image_count']} visual_tokens={res['image_tokens']} "
                    f"text_prompt_toks={res['text_prompt_tokens']} grids={res['image_grids']} "
                    f"rope_delta={res['rope_delta']} max_pixels={res['max_pixels_used']} "
                    f"preprocess={res['vision_preprocess_s']}s vision_encode={res['vision_encode_s']}s",
                    flush=True,
                )
            if "hw_telemetry" in res:
                t = res["hw_telemetry"]
                print(
                    f"[hw] device={t['device']} vram_alloc={t['vram_allocated_mib']} MiB "
                    f"(est_1x={res['estimated_vram_1x_mib']} MiB) jobs={t['jobs_completed']} "
                    f"per_core={t['per_core_jobs']} cycles={t['hw_cycles']} failed={t['failed_jobs']}",
                    flush=True,
                )

        report["hw_fingerprint"] = runner.hw_fingerprint
        report["metrics_summary"] = _build_ort_metrics_summary(
            runner.manifest,
            report["runs"],
            vram_allocated_mib=runner.vram_allocated_mib,
            vram_total_mib=runner.vram_total_mib,
            ort_profile_enabled=bool(args.ort_profile),
        )
        if args.host_iobinding:
            report["host_iobinding"] = True
        if args.ort_profile:
            ort_prof = runner.end_ort_profiling()
            if ort_prof is not None:
                report["ort_profile"] = ort_prof
                if ort_prof.get("status") == "ok":
                    print(
                        f"[ort-profile] status=ok file={ort_prof.get('profile_file')} "
                        f"node_events={ort_prof.get('total_node_events')} "
                        f"custom_op_us={ort_prof.get('litenpu_custom_op_us')} "
                        f"host_op_us={ort_prof.get('host_op_us')}",
                        flush=True,
                    )
                else:
                    print(
                        f"[ort-profile] status=error error={ort_prof.get('error')}",
                        flush=True,
                    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
