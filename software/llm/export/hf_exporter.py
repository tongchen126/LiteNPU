#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Export HuggingFace Decoder-Only LLMs (SafeTensors) to LiteNPU W4A8 + ORT Bundles.

Architecture ("1-Homogeneous Per-Token Dynamic W4A8 4-Island Split"):
  * Modern LLMs exhibit "Massive Activations" (BOS attention sinks reaching
    1,700–26,000 while normal tokens remain in ±5–100). Keeping the residual
    stream (`Add`, `RMSNorm`, `SwiGLU`, `RoPE`, `GQA`) in FP32 on host ORT
    (<0.2% of FLOPs) while delegating ALL 7 linear projections per decoder
    layer (~99.8% of MACs and 99.9% of weights) to 4 pure-linear 1-homogeneous
    `W4A8 MatMulNBits` `LiteNPUSubgraph` islands gives true per-token dynamic
    INT8 activation scaling on static-scale NPU hardware with zero RTL changes:
      ``x @ W^T == alpha * ((x / alpha) @ W^T)``,  ``alpha = max(|x|) + 1e-6``
      1. `layer_{i:02d}_qkv`:     `u1 [M, D] -> (q_u, k_u, v_u)` (3 outputs)
      2. `layer_{i:02d}_o`:       `u2 [M, D_q] -> o_u`
      3. `layer_{i:02d}_gate_up`: `u3 [M, D] -> (gate_u, up_u)` (2 outputs)
      4. `layer_{i:02d}_down`:    `u4 [M, FFN] -> down_u`
  * Each island uses fixed input scale `1/127` (`u in [-1, +1]`), asymmetric
    per-group `UINT4` (`block_size=32`), SmoothQuant migration folded into
    `RMSNorm` + `Q/K/V` and `Gate/Up`, and bounded unit-input output scales.
  * Each island compiles `{M=1, M=prefill_m}` sibling `.pkg.bin` files sharing
    `1x` read-only weight/epilogue VRAM BOs via `litenpu_model_load_buffer_shared`.
  * Pure-NumPy memory-mapped `.safetensors` reader (no `torch` or `onnxruntime`
    dependency), layer-streaming export, external `model.onnx.data`, and
    external per-island `.pkg.bin` files scale cleanly from `135M` to `7B+`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
import mmap
import os
from pathlib import Path
import struct
import time
from typing import Any, Mapping, Sequence

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.adapters import (
    LITENPU_CUSTOM_OP_DOMAIN,
    LITENPU_CUSTOM_OP_NAME,
)
from litenpu.adapters.onnxruntime import ep_context as _ep_context
from litenpu.adapters.parallel_policy import resolve_parallel_profile
from litenpu.common import HardwareConfig
from litenpu.compiler.plan_payload import (
    parse_internal_tile_blocked_mode,
    parse_onchip_io_staging_mode,
)
from litenpu.software.llm.common.quant_compile import (
    CALIBRATION_PROMPTS as _CALIBRATION_PROMPTS,
    DEFAULT_HF_ENDPOINT,
    SUPPORTED_W4_SCHEMES,
    UNIT_INPUT_SCALE,
    compile_planned_w4_islands_batch,
    dequant_w4_group_asym as _dequant_w4_group_asym,
    download_hub_file as _download_file,
    evaluate_w4_quant_accuracy,
    fuse_litenpu_island_wrappers,
    make_llm_policy_signal_model,
    parse_prefill_m_tiers,
    quantize_w4_group_asym,
    quantize_w4_group_calibrated,
    resolve_w4_calib_mode,
    unit_output_scale as _unit_output_scale,
    validate_w4_block_size,
    validate_w4_hw_support,
)
from litenpu.software.llm.common.tokenizer import load_hf_tokenizer
from litenpu.software.llm.export.base import (
    BaseLlmExporter,
    LmHeadOffloadDecision,
    LlmExportOptions,
    attach_optional_manifest_fields,
    build_hw_geometry_dict,
    copy_bundle_metadata_files,
    decide_lm_head_offload,
    emit_llm_ep_context_model,
    emit_llm_ep_context_node,
    emit_portable_genai_config,
    estimate_w4_lm_head_weight_bytes,
    read_hw_bandwidth_metadata,
    write_llm_manifest,
)
from litenpu.software.llm.model.config import LlmConfig


# --------------------------------------------------------------------------- #
# Pure-NumPy Memory-Mapped SafeTensors Store                                  #
# --------------------------------------------------------------------------- #


def _decode_safetensors_bytes(raw: memoryview, dtype_str: str, shape: list[int]) -> np.ndarray:
    """Decode raw safetensors bytes (`BF16`, `F16`, `F32`) into contiguous float32."""
    if dtype_str == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if dtype_str == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype_str == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        return (u16.astype(np.uint32) << 16).view(np.float32)
    raise ValueError(f"Unsupported safetensors dtype '{dtype_str}'.")


class SafeTensorsStore:
    """Memory-mapped reader supporting single and sharded `.safetensors` files."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        self._files: list[Any] = []
        self._mmaps: dict[str, tuple[mmap.mmap, int]] = {}
        self._index: dict[str, tuple[str, str, list[int], int, int]] = {}

        idx_path = self.model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            shard_names = sorted(set(idx_data["weight_map"].values()))
            for shard in shard_names:
                self._register_file(self.model_dir / shard)
        else:
            single = self.model_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(
                    f"Neither model.safetensors nor model.safetensors.index.json found in {self.model_dir}"
                )
            self._register_file(single)

    def _register_file(self, path: Path) -> None:
        f = open(path, "rb")
        self._files.append(f)
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        hdr_len = struct.unpack("<Q", mm[:8])[0]
        header = json.loads(mm[8 : 8 + hdr_len].decode("utf-8"))
        data_base = 8 + hdr_len
        key = path.name
        self._mmaps[key] = (mm, data_base)
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            self._index[name] = (
                key,
                str(meta["dtype"]),
                [int(d) for d in meta["shape"]],
                off0,
                off1,
            )

    def has(self, name: str) -> bool:
        return name in self._index

    def get_f32(self, name: str) -> np.ndarray:
        shard, dtype_str, shape, off0, off1 = self._index[name]
        mm, base = self._mmaps[shard]
        view = memoryview(mm)[base + off0 : base + off1]
        try:
            return _decode_safetensors_bytes(view, dtype_str, shape)
        finally:
            view.release()

    def close(self) -> None:
        for mm, _ in self._mmaps.values():
            mm.close()
        self._mmaps.clear()
        for f in self._files:
            f.close()
        self._files.clear()

    def __enter__(self) -> SafeTensorsStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def download_hf_model(
    repo_id: str,
    dest_dir: Path,
    hf_endpoint: str | None = None,
) -> Path:
    """Download HuggingFace/ModelScope config, tokenizer, and safetensors shards."""
    base = (hf_endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_HF_ENDPOINT).rstrip("/")
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    rev = "master" if "modelscope" in base.lower() else "main"

    def _url(filename: str) -> str:
        return f"{base}/{repo_id}/resolve/{rev}/{filename}"

    _download_file(_url("config.json"), dest_dir / "config.json", optional=False)
    cfg_raw = json.loads((dest_dir / "config.json").read_text(encoding="utf-8"))
    cfg = LlmConfig.from_hf_dict(cfg_raw)
    validate_hf_exporter_config(cfg, cfg_raw)
    for opt in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        _download_file(_url(opt), dest_dir / opt, optional=True)

    if _download_file(_url("model.safetensors.index.json"), dest_dir / "model.safetensors.index.json", optional=True):
        idx = json.loads((dest_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        for shard in sorted(set(idx["weight_map"].values())):
            _download_file(_url(shard), dest_dir / shard, optional=False)
    else:
        _download_file(_url("model.safetensors"), dest_dir / "model.safetensors", optional=False)
    return dest_dir


# --------------------------------------------------------------------------- #
# Architecture Resolution, Prefix Discovery & Upfront Config Validation       #
# --------------------------------------------------------------------------- #


def _resolve_lm_tensor_prefix(store: SafeTensorsStore) -> str:
    """Resolve SafeTensors language-model weight prefix (`model` or `model.language_model`)."""
    if store.has("model.embed_tokens.weight"):
        return "model"
    if store.has("model.language_model.embed_tokens.weight"):
        return "model.language_model"
    prefixes = sorted({
        ".".join(k.split(".")[:2]) if "." in k else k
        for k in store._index.keys()
    })
    raise KeyError(
        "Could not locate language-model embed_tokens.weight in SafeTensorsStore "
        "(expected 'model.embed_tokens.weight' or 'model.language_model.embed_tokens.weight'; "
        f"discovered top-level prefixes: {prefixes[:16]})."
    )


def _get_lm_head_weight_f32(
    store: SafeTensorsStore,
    cfg: LlmConfig,
    lm_prefix: str,
    embed_f32: np.ndarray,
) -> np.ndarray:
    """Load `lm_head.weight` (top-level or `{lm_prefix}.lm_head.weight`), or tied `embed_f32`."""
    if not cfg.tie_word_embeddings:
        if store.has("lm_head.weight"):
            return store.get_f32("lm_head.weight")
        prefixed = f"{lm_prefix}.lm_head.weight"
        if store.has(prefixed):
            return store.get_f32(prefixed)
    return embed_f32


def _uses_offset_rmsnorm(cfg: LlmConfig) -> bool:
    """Return True when the model stores RMSNorm scales as zero-centered deltas (`1 + w`)."""
    mtype = str(cfg.model_type or "").strip().lower()
    tmtype = str(cfg.text_model_type or "").strip().lower()
    return mtype in ("qwen3_5", "qwen3_5_text") or tmtype in ("qwen3_5", "qwen3_5_text")


def _load_rms_weight(store: SafeTensorsStore, name: str, offset_rms: bool) -> np.ndarray:
    """Load a layer/qk/final RMSNorm weight, adding `+1.0` for offset-RMSNorm models."""
    w = store.get_f32(name)
    return (np.float32(1.0) + w) if offset_rms else w


def _resolve_layer_types(cfg: LlmConfig) -> tuple[str, ...]:
    """Resolve per-layer attention kind (`full_attention` or `linear_attention`)."""
    n_layers = int(cfg.num_hidden_layers)
    if cfg.layer_types:
        if len(cfg.layer_types) < n_layers:
            raise ValueError(
                f"layer_types length ({len(cfg.layer_types)}) < num_hidden_layers ({n_layers})."
            )
        return tuple(str(t) for t in cfg.layer_types[:n_layers])
    if int(cfg.full_attention_interval) > 0:
        interval = int(cfg.full_attention_interval)
        return tuple(
            "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(n_layers)
        )
    return ("full_attention",) * n_layers


def _rotary_dim(cfg: LlmConfig) -> int:
    """Return effective rotary channel count (`head_dim * partial_rotary_factor`)."""
    factor = float(cfg.partial_rotary_factor if cfg.partial_rotary_factor else 1.0)
    rot_dim = int(round(int(cfg.head_dim) * factor))
    if rot_dim < 2 or rot_dim > int(cfg.head_dim) or (rot_dim % 2) != 0:
        raise ValueError(
            f"Invalid rotary_dim={rot_dim} derived from head_dim={cfg.head_dim} "
            f"and partial_rotary_factor={cfg.partial_rotary_factor}; "
            f"expected an even integer in [2, {cfg.head_dim}]."
        )
    return rot_dim


def _mrope_selector_mask_np(mrope_section: Sequence[int], interleaved: bool) -> np.ndarray:
    """Build `[3, 1, 1, half]` one-hot float32 frequency selector mask for 3D MRoPE."""
    sec = [int(v) for v in mrope_section]
    if len(sec) != 3 or any(v < 0 for v in sec) or sum(sec) <= 0:
        raise ValueError(
            f"mrope_section must be 3 non-negative ints with positive sum, got {mrope_section!r}."
        )
    half = sum(sec)
    if interleaved:
        owner = [0] * half
        for dim in (1, 2):
            length = sec[dim] * 3
            for idx in range(dim, min(length, half), 3):
                owner[idx] = dim
    else:
        owner = [0] * sec[0] + [1] * sec[1] + [2] * sec[2]
    mask = np.zeros((3, 1, 1, half), dtype=np.float32)
    for col, dim in enumerate(owner):
        mask[dim, 0, 0, col] = 1.0
    return mask


def validate_hf_exporter_config(
    cfg: LlmConfig,
    raw_cfg: Mapping[str, Any] | None = None,
) -> None:
    """Fail fast on architectures/host ops unsupported by `HfSafetensorsExporter` (`--from-hf`)."""
    hint = "Use `--from-onnx <onnx_repo_or_path>` instead."
    mtype = str(cfg.model_type or "").strip().lower()
    tmtype = str(cfg.text_model_type or "").strip().lower()

    is_moe = ("moe" in mtype) or ("moe" in tmtype)
    if not is_moe and isinstance(raw_cfg, Mapping):
        sources: list[Mapping[str, Any]] = [raw_cfg]
        text_sub = raw_cfg.get("text_config")
        if isinstance(text_sub, Mapping):
            sources.append(text_sub)
        for src in sources:
            for key in ("num_experts", "num_local_experts"):
                val = src.get(key)
                if val is not None and int(val) > 1:
                    is_moe = True
                    break
            if is_moe:
                break
    if is_moe:
        raise ValueError(
            f"MoE architecture (model_type={cfg.model_type!r}, text_model_type={cfg.text_model_type!r}) "
            f"is not supported by --from-hf SafeTensors export. {hint}"
        )

    if mtype.startswith("gemma") or tmtype.startswith("gemma"):
        raise ValueError(
            f"Gemma architecture (model_type={cfg.model_type!r}, text_model_type={cfg.text_model_type!r}) "
            f"is not supported by --from-hf SafeTensors export. {hint}"
        )
    if cfg.attn_logit_softcapping is not None:
        raise ValueError(
            f"attn_logit_softcapping={cfg.attn_logit_softcapping} is not supported by --from-hf "
            f"SafeTensors export. {hint}"
        )
    if cfg.final_logit_softcapping is not None:
        raise ValueError(
            f"final_logit_softcapping={cfg.final_logit_softcapping} is not supported by --from-hf "
            f"SafeTensors export. {hint}"
        )
    if cfg.query_pre_attn_scalar is not None:
        raise ValueError(
            f"query_pre_attn_scalar={cfg.query_pre_attn_scalar} is not supported by --from-hf "
            f"SafeTensors export. {hint}"
        )
    if int(cfg.sliding_window or 0) > 0:
        raise ValueError(
            f"sliding_window={cfg.sliding_window} is not supported by --from-hf SafeTensors export. {hint}"
        )
    act_norm = str(cfg.hidden_activation or "silu").strip().lower()
    if act_norm not in ("silu", "swiglu"):
        raise ValueError(
            f"hidden_activation={cfg.hidden_activation!r} is not supported by --from-hf "
            f"SafeTensors export (only 'silu'/'swiglu' MLP is supported). {hint}"
        )

    layer_types = _resolve_layer_types(cfg)
    unsupported_layers = sorted({t for t in layer_types if t not in ("full_attention", "linear_attention")})
    if unsupported_layers:
        raise ValueError(
            f"Unsupported layer_types {unsupported_layers} in --from-hf SafeTensors export "
            f"(only 'full_attention' and 'linear_attention' are supported). {hint}"
        )

    if any(t == "linear_attention" for t in layer_types):
        hk = int(cfg.linear_num_key_heads)
        hv = int(cfg.linear_num_value_heads)
        dk = int(cfg.linear_key_head_dim)
        dv = int(cfg.linear_value_head_dim)
        conv_k = int(cfg.linear_conv_kernel_dim)
        if hk <= 0 or hv <= 0 or dk <= 0 or dv <= 0 or conv_k < 2 or (hv % hk) != 0:
            raise ValueError(
                f"Invalid linear_attention geometry for --from-hf SafeTensors export: "
                f"linear_num_key_heads={hk}, linear_num_value_heads={hv}, "
                f"linear_key_head_dim={dk}, linear_value_head_dim={dv}, "
                f"linear_conv_kernel_dim={conv_k} (require positive dims, conv_kernel_dim >= 2, "
                f"and linear_num_value_heads % linear_num_key_heads == 0). {hint}"
            )

    _rotary_dim(cfg)


# --------------------------------------------------------------------------- #
# Per-Token Dynamic Calibration Helpers                                       #
# --------------------------------------------------------------------------- #


def _rmsnorm_np(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps))
    return (x / rms) * w


def _rope_tables_np(
    max_pos: int,
    head_dim: int,
    theta: float,
    rope_scaling: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))
    if rope_scaling and str(rope_scaling.get("rope_type", rope_scaling.get("type", ""))) == "llama3":
        factor = float(rope_scaling.get("factor", 8.0))
        low_f = float(rope_scaling.get("low_freq_factor", 1.0))
        high_f = float(rope_scaling.get("high_freq_factor", 4.0))
        old_ctx = float(rope_scaling.get("original_max_position_embeddings", 8192.0))
        low_wavelen = old_ctx / low_f
        high_wavelen = old_ctx / high_f
        new_freqs = []
        for f in inv_freq:
            wavelen = 2.0 * math.pi / float(f)
            if wavelen < high_wavelen:
                new_freqs.append(f)
            elif wavelen > low_wavelen:
                new_freqs.append(f / factor)
            else:
                smooth = (old_ctx / wavelen - low_f) / (high_f - low_f)
                new_freqs.append((1.0 - smooth) * (f / factor) + smooth * f)
        inv_freq = np.asarray(new_freqs, dtype=np.float64)
    pos = np.arange(max_pos, dtype=np.float64)
    freqs = np.outer(pos, inv_freq)
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def _apply_rope_np(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    half = int(cos.shape[-1])
    rot_dim = half * 2
    x_rot = x[..., :rot_dim]
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    c = cos[None, :, :]
    s = sin[None, :, :]
    out_rot = np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)
    if rot_dim < int(x.shape[-1]):
        return np.concatenate([out_rot, x[..., rot_dim:]], axis=-1)
    return out_rot


def _unit_normalize_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    alpha = np.max(np.abs(x), axis=-1, keepdims=True) + np.float32(1e-6)
    return (x / alpha).astype(np.float32), alpha.astype(np.float32)


def _channel_rms(x: np.ndarray) -> np.ndarray:
    """Vectorized per-input-channel RMS across `[M, K]` activation rows."""
    x2d = np.asarray(x, dtype=np.float32).reshape(-1, int(x.shape[-1]))
    return np.sqrt(np.mean(x2d * x2d, axis=0, dtype=np.float64) + 1e-12).astype(np.float32)


@dataclass
class LayerCalibData:
    out_scales: dict[str, float]
    pre_smooth: np.ndarray
    post_smooth: np.ndarray
    lm_head_out_scale: float | None = None
    act_rms: dict[str, np.ndarray] | None = None
    lm_head_act_rms: np.ndarray | None = None


def _tokenize_calibration_prompts(
    model_dir: Path, cfg: LlmConfig, max_tokens: int = 32
) -> list[np.ndarray]:
    tok_path = model_dir / "tokenizer.json"
    seqs: list[np.ndarray] = []
    if tok_path.is_file():
        try:
            tok = load_hf_tokenizer(tok_path)
            for prompt in _CALIBRATION_PROMPTS:
                ids = tok.encode(prompt).ids[:max_tokens]
                if len(ids) >= 4:
                    seqs.append(np.asarray(ids, dtype=np.int64))
        except Exception:
            seqs = []
    if not seqs:
        rng = np.random.default_rng(1234)
        for _ in range(4):
            seqs.append(rng.integers(0, cfg.vocab_size, size=(16,), dtype=np.int64))
    return seqs


def calibrate_llm_layers(
    store: SafeTensorsStore,
    cfg: LlmConfig,
    model_dir: Path,
    *,
    smooth_alpha: float = 0.5,
    block_size: int = 32,
    calibrate_lm_head: bool = False,
    w4_scheme: str = "asym",
    w4_calib: str = "auto",
) -> list[LayerCalibData]:
    """Stream layer-by-layer SmoothQuant + unit-input output scale calibration."""
    eff_bs = validate_w4_block_size(block_size)
    lm_prefix = _resolve_lm_tensor_prefix(store)
    layer_types = _resolve_layer_types(cfg)
    offset_rms = _uses_offset_rmsnorm(cfg)
    rot_dim = _rotary_dim(cfg)

    seqs = _tokenize_calibration_prompts(model_dir, cfg)
    embed = store.get_f32(f"{lm_prefix}.embed_tokens.weight")
    hiddens = [embed[ids] for ids in seqs]
    if not calibrate_lm_head:
        del embed

    max_s = max(h.shape[0] for h in hiddens)
    cos_all, sin_all = _rope_tables_np(max(max_s, 64), rot_dim, cfg.rope_theta, cfg.rope_scaling)
    n_rep = cfg.num_attention_heads // cfg.num_key_value_heads
    inv_sqrt_d = np.float32(1.0 / np.sqrt(float(cfg.head_dim)))

    calib_list: list[LayerCalibData] = []
    for i in range(cfg.num_hidden_layers):
        pfx = f"{lm_prefix}.layers.{i}"
        ltype = layer_types[i]
        rms1_w = _load_rms_weight(store, f"{pfx}.input_layernorm.weight", offset_rms)
        rms2_w = _load_rms_weight(store, f"{pfx}.post_attention_layernorm.weight", offset_rms)
        wgate = store.get_f32(f"{pfx}.mlp.gate_proj.weight")
        wup = store.get_f32(f"{pfx}.mlp.up_proj.weight")
        wdown = store.get_f32(f"{pfx}.mlp.down_proj.weight")

        x_cat = np.concatenate(hiddens, axis=0)
        rms1_cat = _rmsnorm_np(x_cat, rms1_w, cfg.rms_norm_eps)

        if ltype == "linear_attention":
            hk = int(cfg.linear_num_key_heads)
            hv = int(cfg.linear_num_value_heads)
            dk = int(cfg.linear_key_head_dim)
            dv = int(cfg.linear_value_head_dim)
            conv_k = int(cfg.linear_conv_kernel_dim)
            key_dim = hk * dk
            val_dim = hv * dv
            conv_dim = 2 * key_dim + val_dim
            gdn_rep = hv // hk
            gdn_scale = np.float32(1.0 / math.sqrt(float(dk)))

            w_qkv = store.get_f32(f"{pfx}.linear_attn.in_proj_qkv.weight")
            w_z = store.get_f32(f"{pfx}.linear_attn.in_proj_z.weight")
            w_b = store.get_f32(f"{pfx}.linear_attn.in_proj_b.weight")
            w_a = store.get_f32(f"{pfx}.linear_attn.in_proj_a.weight")
            conv_w = store.get_f32(f"{pfx}.linear_attn.conv1d.weight")
            a_log = store.get_f32(f"{pfx}.linear_attn.A_log")
            dt_bias = store.get_f32(f"{pfx}.linear_attn.dt_bias")
            gdn_norm_w = store.get_f32(f"{pfx}.linear_attn.norm.weight")
            w_out = store.get_f32(f"{pfx}.linear_attn.out_proj.weight")

            if smooth_alpha > 0.0:
                act_max1 = np.maximum(np.max(np.abs(rms1_cat), axis=0), 1e-4)
                w_max1 = np.maximum(
                    np.max(np.abs(w_qkv), axis=0),
                    np.maximum(np.max(np.abs(w_z), axis=0), 1e-4),
                )
                pre_smooth = np.clip(
                    (act_max1 ** smooth_alpha) / (w_max1 ** (1.0 - smooth_alpha)), 0.15, 6.0
                ).astype(np.float32)
            else:
                pre_smooth = np.ones((cfg.hidden_size,), dtype=np.float32)

            rms1_sm = rms1_cat / pre_smooth[None, :]
            qkv_rms = _channel_rms(rms1_sm)
            w_qkv_q = _dequant_w4_group_asym(
                *quantize_w4_group_calibrated(
                    w_qkv * pre_smooth[None, :],
                    eff_bs,
                    scheme=w4_scheme,
                    calib=w4_calib,
                    act_rms=qkv_rms,
                ),
                *w_qkv.shape,
                eff_bs,
            )
            w_z_q = _dequant_w4_group_asym(
                *quantize_w4_group_calibrated(
                    w_z * pre_smooth[None, :],
                    eff_bs,
                    scheme=w4_scheme,
                    calib=w4_calib,
                    act_rms=qkv_rms,
                ),
                *w_z.shape,
                eff_bs,
            )
            u1_cat, _ = _unit_normalize_rows(rms1_sm)
            s_qkv = _unit_output_scale(u1_cat @ w_qkv_q.T)
            s_z = _unit_output_scale(u1_cat @ w_z_q.T)

            w_b_sm = w_b * pre_smooth[None, :]
            w_a_sm = w_a * pre_smooth[None, :]
            neg_exp_a = (-np.exp(a_log.astype(np.float64))).astype(np.float32)

            attn_list = []
            for h in hiddens:
                s_len = h.shape[0]
                h_rms = _rmsnorm_np(h, rms1_w / pre_smooth, cfg.rms_norm_eps)
                u1, a1 = _unit_normalize_rows(h_rms)
                qkv_out = (u1 @ w_qkv_q.T) * a1
                z_out = (u1 @ w_z_q.T) * a1
                b_out = h_rms @ w_b_sm.T
                a_out = h_rms @ w_a_sm.T

                x_pad = np.pad(qkv_out.T, ((0, 0), (conv_k - 1, 0)), mode="constant")
                conv_np = np.zeros((conv_dim, s_len), dtype=np.float32)
                for j in range(conv_k):
                    conv_np += x_pad[:, j : j + s_len] * conv_w[:, 0, j : j + 1]
                conv_np = conv_np / (np.float32(1.0) + np.exp(-np.clip(conv_np, -30.0, 30.0)))
                conv_sc = conv_np.T

                q_raw = conv_sc[:, :key_dim].reshape(s_len, hk, dk)
                k_raw = conv_sc[:, key_dim : 2 * key_dim].reshape(s_len, hk, dk)
                v_h = conv_sc[:, 2 * key_dim :].reshape(s_len, hv, dv)
                q_l2 = q_raw / np.sqrt(np.sum(q_raw * q_raw, axis=-1, keepdims=True) + np.float32(1e-6))
                k_l2 = k_raw / np.sqrt(np.sum(k_raw * k_raw, axis=-1, keepdims=True) + np.float32(1e-6))
                if gdn_rep > 1:
                    q_l2 = np.repeat(q_l2, gdn_rep, axis=1)
                    k_l2 = np.repeat(k_l2, gdn_rep, axis=1)

                beta = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(b_out, -30.0, 30.0)))
                a_shifted = a_out + dt_bias[None, :]
                sp = np.where(
                    a_shifted > np.float32(20.0),
                    a_shifted,
                    np.log1p(np.exp(np.clip(a_shifted, -30.0, 20.0))),
                ).astype(np.float32)
                decay = neg_exp_a[None, :] * sp

                st = np.zeros((hv, dk, dv), dtype=np.float32)
                ot_rows = np.empty((s_len, hv, dv), dtype=np.float32)
                for t in range(s_len):
                    st = st * np.exp(decay[t])[:, None, None]
                    mem = np.einsum("hk,hkd->hd", k_l2[t], st)
                    st = st + np.einsum("hk,hd->hkd", k_l2[t], (v_h[t] - mem) * beta[t][:, None])
                    ot_rows[t] = np.einsum("hk,hkd->hd", q_l2[t] * gdn_scale, st)

                ot_norm = _rmsnorm_np(ot_rows, gdn_norm_w, cfg.rms_norm_eps)
                z_4d = z_out.reshape(s_len, hv, dv)
                z_silu = z_4d / (np.float32(1.0) + np.exp(-np.clip(z_4d, -30.0, 30.0)))
                attn_list.append((ot_norm * z_silu).reshape(s_len, val_dim))

            attn_cat = np.concatenate(attn_list, axis=0)
            o_rms = _channel_rms(attn_cat)
            wo_q = _dequant_w4_group_asym(
                *quantize_w4_group_calibrated(
                    w_out, eff_bs, scheme=w4_scheme, calib=w4_calib, act_rms=o_rms
                ),
                *w_out.shape,
                eff_bs,
            )
            u2_cat, a2_cat = _unit_normalize_rows(attn_cat)
            o_u_cat = u2_cat @ wo_q.T
            s_o = _unit_output_scale(o_u_cat)
            h1_cat = x_cat + o_u_cat * a2_cat
            attn_out_scales = {"qkv": s_qkv, "z": s_z, "o": s_o}
        else:
            wq = store.get_f32(f"{pfx}.self_attn.q_proj.weight")
            wk = store.get_f32(f"{pfx}.self_attn.k_proj.weight")
            wv = store.get_f32(f"{pfx}.self_attn.v_proj.weight")
            bq = store.get_f32(f"{pfx}.self_attn.q_proj.bias") if store.has(f"{pfx}.self_attn.q_proj.bias") else None
            bk = store.get_f32(f"{pfx}.self_attn.k_proj.bias") if store.has(f"{pfx}.self_attn.k_proj.bias") else None
            bv = store.get_f32(f"{pfx}.self_attn.v_proj.bias") if store.has(f"{pfx}.self_attn.v_proj.bias") else None
            wo = store.get_f32(f"{pfx}.self_attn.o_proj.weight")
            bo = store.get_f32(f"{pfx}.self_attn.o_proj.bias") if store.has(f"{pfx}.self_attn.o_proj.bias") else None
            q_norm_w = (
                _load_rms_weight(store, f"{pfx}.self_attn.q_norm.weight", offset_rms)
                if store.has(f"{pfx}.self_attn.q_norm.weight")
                else None
            )
            k_norm_w = (
                _load_rms_weight(store, f"{pfx}.self_attn.k_norm.weight", offset_rms)
                if store.has(f"{pfx}.self_attn.k_norm.weight")
                else None
            )

            if smooth_alpha > 0.0:
                act_max1 = np.maximum(np.max(np.abs(rms1_cat), axis=0), 1e-4)
                w_max1 = np.maximum(
                    np.maximum(np.max(np.abs(wq), axis=0), np.max(np.abs(wk), axis=0)),
                    np.maximum(np.max(np.abs(wv), axis=0), 1e-4),
                )
                pre_smooth = np.clip(
                    (act_max1 ** smooth_alpha) / (w_max1 ** (1.0 - smooth_alpha)), 0.15, 6.0
                ).astype(np.float32)
            else:
                pre_smooth = np.ones((cfg.hidden_size,), dtype=np.float32)

            rms1_sm = rms1_cat / pre_smooth[None, :]
            qkv_rms = _channel_rms(rms1_sm)
            wq_q = _dequant_w4_group_asym(
                *quantize_w4_group_calibrated(
                    wq * pre_smooth[None, :], eff_bs, scheme=w4_scheme, calib=w4_calib, act_rms=qkv_rms
                ),
                *wq.shape,
                eff_bs,
            )
            wk_q = _dequant_w4_group_asym(
                *quantize_w4_group_calibrated(
                    wk * pre_smooth[None, :], eff_bs, scheme=w4_scheme, calib=w4_calib, act_rms=qkv_rms
                ),
                *wk.shape,
                eff_bs,
            )
            wv_q = _dequant_w4_group_asym(
                *quantize_w4_group_calibrated(
                    wv * pre_smooth[None, :], eff_bs, scheme=w4_scheme, calib=w4_calib, act_rms=qkv_rms
                ),
                *wv.shape,
                eff_bs,
            )

            u1_cat, _ = _unit_normalize_rows(rms1_sm)
            s_q = _unit_output_scale(u1_cat @ wq_q.T)
            s_k = _unit_output_scale(u1_cat @ wk_q.T)
            s_v = _unit_output_scale(u1_cat @ wv_q.T)

            attn_list = []
            for h in hiddens:
                s_len = h.shape[0]
                h_rms = _rmsnorm_np(h, rms1_w / pre_smooth, cfg.rms_norm_eps)
                u1, a1 = _unit_normalize_rows(h_rms)
                q = (u1 @ wq_q.T) * a1 + (bq if bq is not None else 0.0)
                k = (u1 @ wk_q.T) * a1 + (bk if bk is not None else 0.0)
                v = (u1 @ wv_q.T) * a1 + (bv if bv is not None else 0.0)

                gate_flat: np.ndarray | None = None
                if cfg.attn_output_gate:
                    q_gate = q.reshape(s_len, cfg.num_attention_heads, 2 * cfg.head_dim)
                    qh = q_gate[:, :, : cfg.head_dim].transpose(1, 0, 2)
                    gate_flat = q_gate[:, :, cfg.head_dim :].reshape(
                        s_len, cfg.num_attention_heads * cfg.head_dim
                    )
                else:
                    qh = q.reshape(s_len, cfg.num_attention_heads, cfg.head_dim).transpose(1, 0, 2)
                kh = k.reshape(s_len, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 0, 2)
                vh = v.reshape(s_len, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 0, 2)
                if q_norm_w is not None:
                    qh = _rmsnorm_np(qh, q_norm_w, cfg.rms_norm_eps)
                if k_norm_w is not None:
                    kh = _rmsnorm_np(kh, k_norm_w, cfg.rms_norm_eps)
                qh = _apply_rope_np(qh, cos_all[:s_len], sin_all[:s_len])
                kh = _apply_rope_np(kh, cos_all[:s_len], sin_all[:s_len])
                if n_rep > 1:
                    kh = np.repeat(kh, n_rep, axis=0)
                    vh = np.repeat(vh, n_rep, axis=0)
                scores = np.matmul(qh, kh.transpose(0, 2, 1)) * inv_sqrt_d
                mask = np.triu(np.full((s_len, s_len), -1e9, dtype=np.float32), k=1)
                scores = scores + mask[None, :, :]
                scores = scores - np.max(scores, axis=-1, keepdims=True)
                probs = np.exp(scores)
                probs = probs / np.sum(probs, axis=-1, keepdims=True)
                ctx = np.matmul(probs, vh).transpose(1, 0, 2).reshape(
                    s_len, cfg.num_attention_heads * cfg.head_dim
                )
                if gate_flat is not None:
                    ctx = ctx * (
                        np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(gate_flat, -30.0, 30.0)))
                    )
                attn_list.append(ctx)

            attn_cat = np.concatenate(attn_list, axis=0)
            o_rms = _channel_rms(attn_cat)
            wo_q = _dequant_w4_group_asym(
                *quantize_w4_group_calibrated(wo, eff_bs, scheme=w4_scheme, calib=w4_calib, act_rms=o_rms),
                *wo.shape,
                eff_bs,
            )
            u2_cat, a2_cat = _unit_normalize_rows(attn_cat)
            o_u_cat = u2_cat @ wo_q.T
            s_o = _unit_output_scale(o_u_cat)
            h1_cat = x_cat + o_u_cat * a2_cat + (bo if bo is not None else 0.0)
            attn_out_scales = {"q": s_q, "k": s_k, "v": s_v, "o": s_o}

        h1_rms_cat = _rmsnorm_np(h1_cat, rms2_w, cfg.rms_norm_eps)

        if smooth_alpha > 0.0:
            act_max2 = np.maximum(np.max(np.abs(h1_rms_cat), axis=0), 1e-4)
            w_max2 = np.maximum(
                np.max(np.abs(wgate), axis=0),
                np.maximum(np.max(np.abs(wup), axis=0), 1e-4),
            )
            post_smooth = np.clip(
                (act_max2 ** smooth_alpha) / (w_max2 ** (1.0 - smooth_alpha)), 0.15, 6.0
            ).astype(np.float32)
        else:
            post_smooth = np.ones((cfg.hidden_size,), dtype=np.float32)

        h1_rms_sm = h1_rms_cat / post_smooth[None, :]
        gate_up_rms = _channel_rms(h1_rms_sm)
        wgate_q = _dequant_w4_group_asym(
            *quantize_w4_group_calibrated(
                wgate * post_smooth[None, :], eff_bs, scheme=w4_scheme, calib=w4_calib, act_rms=gate_up_rms
            ),
            *wgate.shape,
            eff_bs,
        )
        wup_q = _dequant_w4_group_asym(
            *quantize_w4_group_calibrated(
                wup * post_smooth[None, :], eff_bs, scheme=w4_scheme, calib=w4_calib, act_rms=gate_up_rms
            ),
            *wup.shape,
            eff_bs,
        )

        u3_cat, a3_cat = _unit_normalize_rows(h1_rms_sm)
        gate_u_cat = u3_cat @ wgate_q.T
        up_u_cat = u3_cat @ wup_q.T
        s_gate = _unit_output_scale(gate_u_cat)
        s_up = _unit_output_scale(up_u_cat)

        gate_cat = gate_u_cat * a3_cat
        up_cat = up_u_cat * a3_cat
        sw_cat = (gate_cat / (1.0 + np.exp(-np.clip(gate_cat, -30.0, 30.0)))) * up_cat
        down_rms = _channel_rms(sw_cat)
        wdown_q = _dequant_w4_group_asym(
            *quantize_w4_group_calibrated(wdown, eff_bs, scheme=w4_scheme, calib=w4_calib, act_rms=down_rms),
            *wdown.shape,
            eff_bs,
        )
        u4_cat, a4_cat = _unit_normalize_rows(sw_cat)
        down_u_cat = u4_cat @ wdown_q.T
        s_down = _unit_output_scale(down_u_cat)
        y_cat = h1_cat + down_u_cat * a4_cat

        out_scales = {
            **attn_out_scales,
            "gate": s_gate,
            "up": s_up,
            "down": s_down,
        }
        act_rms_map = {
            "qkv": qkv_rms,
            "o": o_rms,
            "gate_up": gate_up_rms,
            "down": down_rms,
        }
        calib_list.append(
            LayerCalibData(
                out_scales=out_scales,
                pre_smooth=pre_smooth,
                post_smooth=post_smooth,
                act_rms=act_rms_map,
            )
        )

        next_hiddens: list[np.ndarray] = []
        off = 0
        for h in hiddens:
            s_len = h.shape[0]
            next_hiddens.append(y_cat[off : off + s_len])
            off += s_len
        hiddens = next_hiddens

    if calibrate_lm_head and calib_list:
        final_norm_w = _load_rms_weight(store, f"{lm_prefix}.norm.weight", offset_rms)
        lm_w = _get_lm_head_weight_f32(store, cfg, lm_prefix, embed)
        z_cat = np.concatenate(hiddens, axis=0)
        if z_cat.shape[0] > 16:
            sel = np.unique(np.linspace(0, z_cat.shape[0] - 1, num=16).round().astype(np.int64))
            z_sel = z_cat[sel]
        else:
            z_sel = z_cat
        h_norm = _rmsnorm_np(z_sel, final_norm_w, cfg.rms_norm_eps)
        lm_rms = _channel_rms(h_norm)
        u_lm, _ = _unit_normalize_rows(h_norm)
        lm_w_q = _dequant_w4_group_asym(
            *quantize_w4_group_calibrated(lm_w, eff_bs, scheme=w4_scheme, calib=w4_calib, act_rms=lm_rms),
            *lm_w.shape,
            eff_bs,
        )
        lm_scale = float(_unit_output_scale(u_lm @ lm_w_q.T))
        last = calib_list[-1]
        calib_list[-1] = LayerCalibData(
            out_scales=last.out_scales,
            pre_smooth=last.pre_smooth,
            post_smooth=last.post_smooth,
            lm_head_out_scale=lm_scale,
            act_rms=last.act_rms,
            lm_head_act_rms=lm_rms,
        )
        del lm_w, lm_w_q
    if calibrate_lm_head:
        del embed

    return calib_list


# --------------------------------------------------------------------------- #
# Pure-Linear 1-Homogeneous W4A8 Island Builder                               #
# --------------------------------------------------------------------------- #


def build_linear_w4_island_onnx(
    m_rows: int,
    in_dim: int,
    projections: list[tuple[str, np.ndarray, float]],
    *,
    graph_name: str = "linear_w4",
    block_size: int = 32,
    w4_scheme: str = "asym",
    w4_calib: str = "auto",
    act_rms: np.ndarray | None = None,
) -> onnx.ModelProto:
    """Build a pure-linear 1-homogeneous W4A8 `MatMulNBits` island (`in_scale = 1/127`).

    Each entry in `projections` is `(output_name, w_nk [N, K], out_scale_f32)`.
    All outputs share the single unit-normalized input `u [m_rows, in_dim]`.
    """
    eff_bs = validate_w4_block_size(block_size, k_dim=in_dim, label=graph_name)
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = [
        numpy_helper.from_array(np.array(UNIT_INPUT_SCALE, dtype=np.float32), "u_in_sc"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "u_in_zp"),
    ]
    nodes.append(helper.make_node("QuantizeLinear", ["u", "u_in_sc", "u_in_zp"], ["u_q"]))
    nodes.append(helper.make_node("DequantizeLinear", ["u_q", "u_in_sc", "u_in_zp"], ["u_dq"]))

    out_infos: list[onnx.ValueInfoProto] = []
    for out_name, w_nk, out_scale in projections:
        n_dim, k_dim = int(w_nk.shape[0]), int(w_nk.shape[1])
        if k_dim != int(in_dim):
            raise ValueError(f"Projection '{out_name}' K={k_dim} != in_dim={in_dim}.")
        b_pack, scales, zp = quantize_w4_group_calibrated(
            w_nk,
            block_size=eff_bs,
            scheme=w4_scheme,
            calib=w4_calib,
            act_rms=act_rms,
        )
        inits.extend([
            numpy_helper.from_array(b_pack, f"{out_name}_B"),
            numpy_helper.from_array(scales, f"{out_name}_S"),
            numpy_helper.from_array(zp, f"{out_name}_Z"),
            numpy_helper.from_array(np.array(float(out_scale), dtype=np.float32), f"{out_name}_sc"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), f"{out_name}_zp"),
        ])
        nodes.append(
            helper.make_node(
                "MatMulNBits",
                ["u_dq", f"{out_name}_B", f"{out_name}_S", f"{out_name}_Z"],
                [f"{out_name}_mm"],
                name=f"{out_name}_proj",
                domain="com.microsoft",
                K=k_dim,
                N=n_dim,
                bits=4,
                block_size=eff_bs,
            )
        )
        nodes.append(
            helper.make_node("QuantizeLinear", [f"{out_name}_mm", f"{out_name}_sc", f"{out_name}_zp"], [f"{out_name}_q"])
        )
        nodes.append(
            helper.make_node("DequantizeLinear", [f"{out_name}_q", f"{out_name}_sc", f"{out_name}_zp"], [out_name])
        )
        out_infos.append(helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [m_rows, n_dim]))

    graph = helper.make_graph(
        nodes,
        graph_name,
        [helper.make_tensor_value_info("u", TensorProto.FLOAT, [m_rows, in_dim])],
        out_infos,
        initializer=inits,
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
        ir_version=8,
    )


# --------------------------------------------------------------------------- #
# Stateful KV-Cache Top-Level ONNX Graph Builder                              #
# --------------------------------------------------------------------------- #


def _add_rmsnorm_opset17(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    inp: str,
    weight_f32: np.ndarray,
    eps: float,
    prefix: str,
) -> str:
    inits.append(numpy_helper.from_array(weight_f32.astype(np.float32), f"{prefix}_w"))
    inits.append(numpy_helper.from_array(np.array(eps, dtype=np.float32), f"{prefix}_eps"))
    nodes.append(helper.make_node("Mul", [inp, inp], [f"{prefix}_sq"]))
    nodes.append(helper.make_node("ReduceMean", [f"{prefix}_sq"], [f"{prefix}_mean"], axes=[-1], keepdims=1))
    nodes.append(helper.make_node("Add", [f"{prefix}_mean", f"{prefix}_eps"], [f"{prefix}_var"]))
    nodes.append(helper.make_node("Sqrt", [f"{prefix}_var"], [f"{prefix}_std"]))
    nodes.append(helper.make_node("Div", [inp, f"{prefix}_std"], [f"{prefix}_norm"]))
    nodes.append(helper.make_node("Mul", [f"{prefix}_norm", f"{prefix}_w"], [f"{prefix}_out"]))
    return f"{prefix}_out"


def _add_per_token_unit_norm(
    nodes: list[onnx.NodeProto],
    inp: str,
    prefix: str,
) -> tuple[str, str]:
    """Normalize each token row `x` to `u = x / alpha in [-1, +1]`, returning `(u, alpha)`."""
    nodes.append(helper.make_node("Abs", [inp], [f"{prefix}_abs"]))
    nodes.append(helper.make_node("ReduceMax", [f"{prefix}_abs"], [f"{prefix}_rmax"], axes=[-1], keepdims=1))
    nodes.append(helper.make_node("Add", [f"{prefix}_rmax", "const_norm_eps"], [f"{prefix}_alpha"]))
    nodes.append(helper.make_node("Div", [inp, f"{prefix}_alpha"], [f"{prefix}_u"]))
    return f"{prefix}_u", f"{prefix}_alpha"


_INT64_MAX = 9223372036854775807


def build_stateful_llm_onnx(
    store: SafeTensorsStore,
    cfg: LlmConfig,
    calibs: list[LayerCalibData],
    pkg_rel_paths: list[dict[str, Any]],
    *,
    max_seq_len: int = 2048,
    lm_head_dtype: str = "fp16",
    block_size: int = 32,
    lm_head_pkg: dict[str, Any] | None = None,
    lm_head_out_scale: float | None = None,
    slice_lm_head_last_token: bool = True,
) -> onnx.ModelProto:
    """Assemble the top-level stateful KV/GDN ONNX model with per-token dynamic W4A8 islands."""
    lm_prefix = _resolve_lm_tensor_prefix(store)
    layer_types = _resolve_layer_types(cfg)
    offset_rms = _uses_offset_rmsnorm(cfg)
    rot_dim = _rotary_dim(cfg)
    rot_half = rot_dim // 2
    has_linear = any(t == "linear_attention" for t in layer_types)
    has_full = any(t == "full_attention" for t in layer_types)
    use_mrope = bool(cfg.mrope_section) and sum(int(v) for v in cfg.mrope_section) == rot_half

    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    value_infos: list[onnx.ValueInfoProto] = []
    pos_shape: list[int | str] = [3, "B", "S"] if use_mrope else ["B", "S"]
    inputs: list[onnx.ValueInfoProto] = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["B", "S"]),
        helper.make_tensor_value_info("position_ids", TensorProto.INT64, pos_shape),
    ]
    lm_head_last_token_sliced = bool(slice_lm_head_last_token and lm_head_dtype != "w4")
    logits_seq_dim: int | str = 1 if lm_head_last_token_sliced else "S"
    outputs: list[onnx.ValueInfoProto] = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", logits_seq_dim, cfg.vocab_size]),
    ]

    q_dim = cfg.num_attention_heads * cfg.head_dim
    q_proj_dim = (2 * q_dim) if cfg.attn_output_gate else q_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    ffn_dim = cfg.intermediate_size
    n_rep = cfg.num_attention_heads // cfg.num_key_value_heads
    inv_sqrt_d = np.float32(1.0 / np.sqrt(float(cfg.head_dim)))

    inits.append(numpy_helper.from_array(np.array(1e-6, dtype=np.float32), "const_norm_eps"))

    if has_full:
        cos_tbl, sin_tbl = _rope_tables_np(
            min(cfg.max_position_embeddings, max_seq_len), rot_dim, cfg.rope_theta, cfg.rope_scaling
        )
        inits.extend([
            numpy_helper.from_array(cos_tbl, "rope_cos_table"),
            numpy_helper.from_array(sin_tbl, "rope_sin_table"),
            numpy_helper.from_array(np.array([1], dtype=np.int64), "const_axis1"),
            numpy_helper.from_array(np.array([2], dtype=np.int64), "const_axis2"),
            numpy_helper.from_array(np.array([0], dtype=np.int64), "const_zero_i64"),
            numpy_helper.from_array(np.array(0, dtype=np.int64), "const_zero_s"),
            numpy_helper.from_array(np.array(1, dtype=np.int64), "const_one_s"),
            numpy_helper.from_array(np.array([0, 0, cfg.num_key_value_heads, cfg.head_dim], dtype=np.int64), "shape_kv_4d"),
            numpy_helper.from_array(np.array([0, 0, q_dim], dtype=np.int64), "shape_attn_3d"),
            numpy_helper.from_array(np.array(inv_sqrt_d, dtype=np.float32), "const_inv_sqrt_d"),
            numpy_helper.from_array(np.array(-1e9, dtype=np.float32), "const_neg_inf"),
            numpy_helper.from_array(np.array(0.0, dtype=np.float32), "const_zero_f32"),
            numpy_helper.from_array(np.array([rot_half, rot_half], dtype=np.int64), "const_rope_split"),
            numpy_helper.from_array(np.array([1, 1, 1, -1], dtype=np.int64), "shape_key_pos"),
            numpy_helper.from_array(np.array([1, 3], dtype=np.int64), "const_axes_1_3"),
        ])
        if cfg.attn_output_gate:
            inits.extend([
                numpy_helper.from_array(
                    np.array([0, 0, cfg.num_attention_heads, 2 * cfg.head_dim], dtype=np.int64),
                    "shape_q_gate_4d",
                ),
                numpy_helper.from_array(
                    np.array([cfg.head_dim, cfg.head_dim], dtype=np.int64),
                    "const_q_gate_split",
                ),
            ])
        else:
            inits.append(
                numpy_helper.from_array(
                    np.array([0, 0, cfg.num_attention_heads, cfg.head_dim], dtype=np.int64),
                    "shape_q_4d",
                )
            )
        if rot_dim < cfg.head_dim:
            inits.append(
                numpy_helper.from_array(
                    np.array([rot_dim, cfg.head_dim - rot_dim], dtype=np.int64),
                    "const_partial_rope_split",
                )
            )
        if n_rep > 1:
            inits.extend([
                numpy_helper.from_array(np.array([1, 1, n_rep, 1, 1], dtype=np.int64), "const_kv_tile"),
                numpy_helper.from_array(np.array([0, cfg.num_attention_heads, -1, cfg.head_dim], dtype=np.int64), "shape_kv_rep"),
            ])

    hk = int(cfg.linear_num_key_heads)
    hv = int(cfg.linear_num_value_heads)
    dk = int(cfg.linear_key_head_dim)
    dv = int(cfg.linear_value_head_dim)
    conv_k = int(cfg.linear_conv_kernel_dim)
    key_dim = hk * dk
    val_dim = hv * dv
    conv_dim = 2 * key_dim + val_dim
    if has_linear:
        inits.extend([
            numpy_helper.from_array(np.array([-1], dtype=np.int64), "const_neg1_i64"),
            numpy_helper.from_array(np.array([key_dim, key_dim, val_dim], dtype=np.int64), "const_gdn_qkv_split"),
            numpy_helper.from_array(np.array([0, 0, hk, dk], dtype=np.int64), "shape_gdn_k_4d"),
            numpy_helper.from_array(np.array([0, 0, key_dim], dtype=np.int64), "shape_gdn_k_3d"),
            numpy_helper.from_array(np.array([0, 0, hv, dv], dtype=np.int64), "shape_gdn_v_4d"),
            numpy_helper.from_array(np.array([0, 0, val_dim], dtype=np.int64), "shape_gdn_v_3d"),
            numpy_helper.from_array(np.array(1e-6, dtype=np.float32), "const_gdn_l2_eps"),
        ])

    embed_f32 = store.get_f32(f"{lm_prefix}.embed_tokens.weight")
    inits.append(numpy_helper.from_array(embed_f32.astype(np.float16), "embed_tokens_f16"))
    nodes.append(helper.make_node("Gather", ["embed_tokens_f16", "input_ids"], ["h0_f16"], axis=0))
    nodes.append(helper.make_node("Cast", ["h0_f16"], ["h_0"], to=TensorProto.FLOAT))
    value_infos.append(helper.make_tensor_value_info("h_0", TensorProto.FLOAT, ["B", "S", cfg.hidden_size]))

    if has_full:
        if use_mrope:
            mrope_mask = _mrope_selector_mask_np(cfg.mrope_section, cfg.mrope_interleaved)
            inits.append(numpy_helper.from_array(mrope_mask, "mrope_selector_mask"))
            nodes.append(helper.make_node("Gather", ["rope_cos_table", "position_ids"], ["rope_cos_mrope"], axis=0))
            nodes.append(helper.make_node("Gather", ["rope_sin_table", "position_ids"], ["rope_sin_mrope"], axis=0))
            nodes.append(helper.make_node("Mul", ["rope_cos_mrope", "mrope_selector_mask"], ["rope_cos_masked"]))
            nodes.append(helper.make_node("Mul", ["rope_sin_mrope", "mrope_selector_mask"], ["rope_sin_masked"]))
            nodes.append(helper.make_node("ReduceSum", ["rope_cos_masked", "const_zero_i64"], ["rope_cos_3d"], keepdims=0))
            nodes.append(helper.make_node("ReduceSum", ["rope_sin_masked", "const_zero_i64"], ["rope_sin_3d"], keepdims=0))
            nodes.append(helper.make_node("Unsqueeze", ["rope_cos_3d", "const_axis1"], ["rope_cos"]))
            nodes.append(helper.make_node("Unsqueeze", ["rope_sin_3d", "const_axis1"], ["rope_sin"]))
            nodes.append(helper.make_node("Gather", ["position_ids", "const_zero_s"], ["pos_ids_2d"], axis=0))
            nodes.append(helper.make_node("Unsqueeze", ["pos_ids_2d", "const_axes_1_3"], ["q_pos_4d"]))
        else:
            nodes.append(helper.make_node("Gather", ["rope_cos_table", "position_ids"], ["rope_cos_3d"], axis=0))
            nodes.append(helper.make_node("Gather", ["rope_sin_table", "position_ids"], ["rope_sin_3d"], axis=0))
            nodes.append(helper.make_node("Unsqueeze", ["rope_cos_3d", "const_axis1"], ["rope_cos"]))
            nodes.append(helper.make_node("Unsqueeze", ["rope_sin_3d", "const_axis1"], ["rope_sin"]))
            nodes.append(helper.make_node("Unsqueeze", ["position_ids", "const_axes_1_3"], ["q_pos_4d"]))

    def _npu_attrs(island_key: str, m1_key: str, m32_key: str, layer_pkgs: dict[str, Any]) -> dict[str, Any]:
        explicit = layer_pkgs.get(f"{island_key}_attrs")
        if isinstance(explicit, dict):
            return dict(explicit)
        attrs: dict[str, Any] = {
            "fallback_policy": "disabled",
            "litenpu_pkg_path": layer_pkgs[m1_key],
        }
        if layer_pkgs.get(m32_key):
            attrs["litenpu_pkg_prefill_path"] = layer_pkgs[m32_key]
        return attrs

    built_causal_mask = False
    h_cur = "h_0"
    for i in range(cfg.num_hidden_layers):
        pfx = f"{lm_prefix}.layers.{i}"
        ltype = layer_types[i]

        # 1. Host RMSNorm1 (SmoothQuant pre_smooth folded) + per-token unit norm
        rms1_w = _load_rms_weight(store, f"{pfx}.input_layernorm.weight", offset_rms) / calibs[i].pre_smooth
        hr1 = _add_rmsnorm_opset17(nodes, inits, h_cur, rms1_w, cfg.rms_norm_eps, f"l{i}_rms1")
        u1, alpha1 = _add_per_token_unit_norm(nodes, hr1, f"l{i}_u1")

        if ltype == "linear_attention":
            p_conv_in, p_conv_out = f"past_conv.{i}", f"present_conv.{i}"
            p_rec_in, p_rec_out = f"past_recurrent.{i}", f"present_recurrent.{i}"
            inputs.append(helper.make_tensor_value_info(p_conv_in, TensorProto.FLOAT, ["B", conv_dim, conv_k - 1]))
            inputs.append(helper.make_tensor_value_info(p_rec_in, TensorProto.FLOAT, ["B", hv, dk, dv]))
            outputs.append(helper.make_tensor_value_info(p_conv_out, TensorProto.FLOAT, ["B", conv_dim, conv_k - 1]))
            outputs.append(helper.make_tensor_value_info(p_rec_out, TensorProto.FLOAT, ["B", hv, dk, dv]))

            # Island 1: in_proj_qkv + in_proj_z
            qkv_u, z_u = f"l{i}_qkv_u", f"l{i}_z_u"
            nodes.append(
                helper.make_node(
                    LITENPU_CUSTOM_OP_NAME,
                    [u1],
                    [qkv_u, z_u],
                    name=f"layer_{i:02d}_qkv",
                    domain=LITENPU_CUSTOM_OP_DOMAIN,
                    **_npu_attrs("qkv", "qkv_m1", "qkv_m32", pkg_rel_paths[i]),
                )
            )
            value_infos.extend([
                helper.make_tensor_value_info(qkv_u, TensorProto.FLOAT, ["B", "S", conv_dim]),
                helper.make_tensor_value_info(z_u, TensorProto.FLOAT, ["B", "S", val_dim]),
            ])
            nodes.append(helper.make_node("Mul", [qkv_u, alpha1], [f"l{i}_qkv"]))
            nodes.append(helper.make_node("Mul", [z_u, alpha1], [f"l{i}_z"]))

            # Dense FP16->FP32 host MatMul for in_proj_b and in_proj_a on hr1
            w_b_sm = store.get_f32(f"{pfx}.linear_attn.in_proj_b.weight") * calibs[i].pre_smooth[None, :]
            w_a_sm = store.get_f32(f"{pfx}.linear_attn.in_proj_a.weight") * calibs[i].pre_smooth[None, :]
            inits.extend([
                numpy_helper.from_array(w_b_sm.T.astype(np.float16), f"l{i}_wb_f16"),
                numpy_helper.from_array(w_a_sm.T.astype(np.float16), f"l{i}_wa_f16"),
            ])
            nodes.append(helper.make_node("Cast", [f"l{i}_wb_f16"], [f"l{i}_wb_f32"], to=TensorProto.FLOAT))
            nodes.append(helper.make_node("MatMul", [hr1, f"l{i}_wb_f32"], [f"l{i}_b_raw"]))
            nodes.append(helper.make_node("Cast", [f"l{i}_wa_f16"], [f"l{i}_wa_f32"], to=TensorProto.FLOAT))
            nodes.append(helper.make_node("MatMul", [hr1, f"l{i}_wa_f32"], [f"l{i}_a_raw"]))

            # CausalConvWithState (depthwise 1D causal conv + SiLU)
            conv_w = store.get_f32(f"{pfx}.linear_attn.conv1d.weight").astype(np.float32)
            inits.append(numpy_helper.from_array(conv_w, f"l{i}_conv_w"))
            nodes.append(helper.make_node("Transpose", [f"l{i}_qkv"], [f"l{i}_qkv_bcs"], perm=[0, 2, 1]))
            nodes.append(
                helper.make_node(
                    "CausalConvWithState",
                    [f"l{i}_qkv_bcs", f"l{i}_conv_w", "", p_conv_in],
                    [f"l{i}_conv_bcs", p_conv_out],
                    name=f"layer_{i:02d}_causal_conv",
                    domain="com.microsoft",
                    ndim=1,
                    activation="silu",
                    channels_last=0,
                )
            )
            nodes.append(helper.make_node("Transpose", [f"l{i}_conv_bcs"], [f"l{i}_conv_bsc"], perm=[0, 2, 1]))

            # Split into q, k, v + per-head L2-norm on q and k
            nodes.append(
                helper.make_node(
                    "Split",
                    [f"l{i}_conv_bsc", "const_gdn_qkv_split"],
                    [f"l{i}_gdn_q_raw", f"l{i}_gdn_k_raw", f"l{i}_gdn_v"],
                    axis=-1,
                )
            )
            for tag, raw_t, out_t in (
                ("q", f"l{i}_gdn_q_raw", f"l{i}_gdn_q"),
                ("k", f"l{i}_gdn_k_raw", f"l{i}_gdn_k"),
            ):
                nodes.append(helper.make_node("Reshape", [raw_t, "shape_gdn_k_4d"], [f"l{i}_gdn_{tag}4d"]))
                nodes.append(helper.make_node("Mul", [f"l{i}_gdn_{tag}4d", f"l{i}_gdn_{tag}4d"], [f"l{i}_gdn_{tag}sq"]))
                nodes.append(
                    helper.make_node(
                        "ReduceSum",
                        [f"l{i}_gdn_{tag}sq", "const_neg1_i64"],
                        [f"l{i}_gdn_{tag}sum"],
                        keepdims=1,
                    )
                )
                nodes.append(helper.make_node("Add", [f"l{i}_gdn_{tag}sum", "const_gdn_l2_eps"], [f"l{i}_gdn_{tag}var"]))
                nodes.append(helper.make_node("Sqrt", [f"l{i}_gdn_{tag}var"], [f"l{i}_gdn_{tag}std"]))
                nodes.append(helper.make_node("Div", [f"l{i}_gdn_{tag}4d", f"l{i}_gdn_{tag}std"], [f"l{i}_gdn_{tag}norm"]))
                nodes.append(helper.make_node("Reshape", [f"l{i}_gdn_{tag}norm", "shape_gdn_k_3d"], [out_t]))

            # Sigmoid(b_raw) and (-exp(A_log)) * Softplus(a_raw + dt_bias)
            a_log = store.get_f32(f"{pfx}.linear_attn.A_log")
            dt_bias = store.get_f32(f"{pfx}.linear_attn.dt_bias").astype(np.float32)
            neg_exp_a = (-np.exp(a_log.astype(np.float64))).astype(np.float32)
            inits.extend([
                numpy_helper.from_array(dt_bias, f"l{i}_dt_bias"),
                numpy_helper.from_array(neg_exp_a, f"l{i}_neg_exp_a"),
            ])
            nodes.append(helper.make_node("Sigmoid", [f"l{i}_b_raw"], [f"l{i}_beta"]))
            nodes.append(helper.make_node("Add", [f"l{i}_a_raw", f"l{i}_dt_bias"], [f"l{i}_a_bias"]))
            nodes.append(helper.make_node("Softplus", [f"l{i}_a_bias"], [f"l{i}_a_sp"]))
            nodes.append(helper.make_node("Mul", [f"l{i}_a_sp", f"l{i}_neg_exp_a"], [f"l{i}_decay"]))

            # Gated DeltaNet LinearAttention recurrence
            nodes.append(
                helper.make_node(
                    "LinearAttention",
                    [f"l{i}_gdn_q", f"l{i}_gdn_k", f"l{i}_gdn_v", p_rec_in, f"l{i}_decay", f"l{i}_beta"],
                    [f"l{i}_la_out", p_rec_out],
                    name=f"layer_{i:02d}_linear_attn",
                    domain="com.microsoft",
                    q_num_heads=hk,
                    kv_num_heads=hv,
                    update_rule="gated_delta",
                    scale=float(1.0 / math.sqrt(float(dk))),
                )
            )

            # GatedRMSNorm (linear_attn.norm.weight is NEVER +1.0)
            gdn_norm_w = store.get_f32(f"{pfx}.linear_attn.norm.weight")
            nodes.append(helper.make_node("Reshape", [f"l{i}_la_out", "shape_gdn_v_4d"], [f"l{i}_la_4d"]))
            la_norm = _add_rmsnorm_opset17(
                nodes, inits, f"l{i}_la_4d", gdn_norm_w, cfg.rms_norm_eps, f"l{i}_gdn_norm"
            )
            nodes.append(helper.make_node("Reshape", [f"l{i}_z", "shape_gdn_v_4d"], [f"l{i}_z_4d"]))
            nodes.append(helper.make_node("Sigmoid", [f"l{i}_z_4d"], [f"l{i}_z_sig"]))
            nodes.append(helper.make_node("Mul", [f"l{i}_z_4d", f"l{i}_z_sig"], [f"l{i}_z_silu"]))
            nodes.append(helper.make_node("Mul", [la_norm, f"l{i}_z_silu"], [f"l{i}_gdn_gated_4d"]))
            nodes.append(helper.make_node("Reshape", [f"l{i}_gdn_gated_4d", "shape_gdn_v_3d"], [f"l{i}_attn_out"]))
            o_bias_key = f"{pfx}.linear_attn.out_proj.bias"
        else:
            pk_in, pv_in = f"past_key_values.{i}.key", f"past_key_values.{i}.value"
            pk_out, pv_out = f"present.{i}.key", f"present.{i}.value"
            inputs.append(helper.make_tensor_value_info(pk_in, TensorProto.FLOAT, ["B", cfg.num_key_value_heads, "past_S", cfg.head_dim]))
            inputs.append(helper.make_tensor_value_info(pv_in, TensorProto.FLOAT, ["B", cfg.num_key_value_heads, "past_S", cfg.head_dim]))
            outputs.append(helper.make_tensor_value_info(pk_out, TensorProto.FLOAT, ["B", cfg.num_key_value_heads, "total_S", cfg.head_dim]))
            outputs.append(helper.make_tensor_value_info(pv_out, TensorProto.FLOAT, ["B", cfg.num_key_value_heads, "total_S", cfg.head_dim]))

            qu, ku, vu = f"l{i}_q_u", f"l{i}_k_u", f"l{i}_v_u"
            nodes.append(
                helper.make_node(
                    LITENPU_CUSTOM_OP_NAME,
                    [u1],
                    [qu, ku, vu],
                    name=f"layer_{i:02d}_qkv",
                    domain=LITENPU_CUSTOM_OP_DOMAIN,
                    **_npu_attrs("qkv", "qkv_m1", "qkv_m32", pkg_rel_paths[i]),
                )
            )
            value_infos.extend([
                helper.make_tensor_value_info(qu, TensorProto.FLOAT, ["B", "S", q_proj_dim]),
                helper.make_tensor_value_info(ku, TensorProto.FLOAT, ["B", "S", kv_dim]),
                helper.make_tensor_value_info(vu, TensorProto.FLOAT, ["B", "S", kv_dim]),
            ])

            # Rescale by alpha1 + optional FP32 bias
            q_flat, k_flat, v_flat = f"l{i}_q_sc", f"l{i}_k_sc", f"l{i}_v_sc"
            nodes.append(helper.make_node("Mul", [qu, alpha1], [q_flat]))
            nodes.append(helper.make_node("Mul", [ku, alpha1], [k_flat]))
            nodes.append(helper.make_node("Mul", [vu, alpha1], [v_flat]))
            for proj_k, cur_t in (("q_proj", q_flat), ("k_proj", k_flat), ("v_proj", v_flat)):
                bkey = f"{pfx}.self_attn.{proj_k}.bias"
                if store.has(bkey):
                    bname = f"l{i}_{proj_k}_b"
                    inits.append(numpy_helper.from_array(store.get_f32(bkey), bname))
                    out_t = f"l{i}_{proj_k}_b_out"
                    nodes.append(helper.make_node("Add", [cur_t, bname], [out_t]))
                    if proj_k == "q_proj":
                        q_flat = out_t
                    elif proj_k == "k_proj":
                        k_flat = out_t
                    else:
                        v_flat = out_t

            # Attention: Reshape (+ optional attn_output_gate split) -> optional q/k norm -> RoPE -> KV Concat -> GQA SDPA
            if cfg.attn_output_gate:
                nodes.append(helper.make_node("Reshape", [q_flat, "shape_q_gate_4d"], [f"l{i}_q_gate_4d"]))
                nodes.append(
                    helper.make_node(
                        "Split",
                        [f"l{i}_q_gate_4d", "const_q_gate_split"],
                        [f"l{i}_q4d", f"l{i}_gate4d"],
                        axis=-1,
                    )
                )
                nodes.append(helper.make_node("Reshape", [f"l{i}_gate4d", "shape_attn_3d"], [f"l{i}_gate3d"]))
            else:
                nodes.append(helper.make_node("Reshape", [q_flat, "shape_q_4d"], [f"l{i}_q4d"]))
            nodes.append(helper.make_node("Reshape", [k_flat, "shape_kv_4d"], [f"l{i}_k4d"]))
            nodes.append(helper.make_node("Reshape", [v_flat, "shape_kv_4d"], [f"l{i}_v4d"]))

            q_pre_t, k_pre_t = f"l{i}_q4d", f"l{i}_k4d"
            if store.has(f"{pfx}.self_attn.q_norm.weight"):
                q_pre_t = _add_rmsnorm_opset17(
                    nodes,
                    inits,
                    q_pre_t,
                    _load_rms_weight(store, f"{pfx}.self_attn.q_norm.weight", offset_rms),
                    cfg.rms_norm_eps,
                    f"l{i}_qnorm",
                )
            if store.has(f"{pfx}.self_attn.k_norm.weight"):
                k_pre_t = _add_rmsnorm_opset17(
                    nodes,
                    inits,
                    k_pre_t,
                    _load_rms_weight(store, f"{pfx}.self_attn.k_norm.weight", offset_rms),
                    cfg.rms_norm_eps,
                    f"l{i}_knorm",
                )

            nodes.append(helper.make_node("Transpose", [q_pre_t], [f"l{i}_qh"], perm=[0, 2, 1, 3]))
            nodes.append(helper.make_node("Transpose", [k_pre_t], [f"l{i}_kh"], perm=[0, 2, 1, 3]))
            nodes.append(helper.make_node("Transpose", [f"l{i}_v4d"], [f"l{i}_vh"], perm=[0, 2, 1, 3]))

            for tag, src_t, dst_t in (("q", f"l{i}_qh", f"l{i}_q_rot"), ("k", f"l{i}_kh", f"l{i}_k_rot")):
                if rot_dim < cfg.head_dim:
                    rot_in, pass_t = f"l{i}_{tag}_rot_in", f"l{i}_{tag}_pass"
                    rot_out = f"l{i}_{tag}_rot_out"
                    nodes.append(
                        helper.make_node(
                            "Split",
                            [src_t, "const_partial_rope_split"],
                            [rot_in, pass_t],
                            axis=-1,
                        )
                    )
                else:
                    rot_in, pass_t, rot_out = src_t, None, dst_t
                a, b = f"l{i}_{tag}_a", f"l{i}_{tag}_b"
                nodes.append(helper.make_node("Split", [rot_in, "const_rope_split"], [a, b], axis=-1))
                nodes.append(helper.make_node("Mul", [a, "rope_cos"], [f"l{i}_{tag}_ac"]))
                nodes.append(helper.make_node("Mul", [b, "rope_sin"], [f"l{i}_{tag}_bs"]))
                nodes.append(helper.make_node("Sub", [f"l{i}_{tag}_ac", f"l{i}_{tag}_bs"], [f"l{i}_{tag}_r1"]))
                nodes.append(helper.make_node("Mul", [b, "rope_cos"], [f"l{i}_{tag}_bc"]))
                nodes.append(helper.make_node("Mul", [a, "rope_sin"], [f"l{i}_{tag}_as"]))
                nodes.append(helper.make_node("Add", [f"l{i}_{tag}_bc", f"l{i}_{tag}_as"], [f"l{i}_{tag}_r2"]))
                nodes.append(helper.make_node("Concat", [f"l{i}_{tag}_r1", f"l{i}_{tag}_r2"], [rot_out], axis=-1))
                if pass_t is not None:
                    nodes.append(helper.make_node("Concat", [rot_out, pass_t], [dst_t], axis=-1))

            nodes.append(helper.make_node("Concat", [pk_in, f"l{i}_k_rot"], [pk_out], axis=2))
            nodes.append(helper.make_node("Concat", [pv_in, f"l{i}_vh"], [pv_out], axis=2))

            if n_rep > 1:
                nodes.append(helper.make_node("Unsqueeze", [pk_out, "const_axis2"], [f"l{i}_k_unsq"]))
                nodes.append(helper.make_node("Tile", [f"l{i}_k_unsq", "const_kv_tile"], [f"l{i}_k_tile"]))
                nodes.append(helper.make_node("Reshape", [f"l{i}_k_tile", "shape_kv_rep"], [f"l{i}_k_rep"]))
                nodes.append(helper.make_node("Unsqueeze", [pv_out, "const_axis2"], [f"l{i}_v_unsq"]))
                nodes.append(helper.make_node("Tile", [f"l{i}_v_unsq", "const_kv_tile"], [f"l{i}_v_tile"]))
                nodes.append(helper.make_node("Reshape", [f"l{i}_v_tile", "shape_kv_rep"], [f"l{i}_v_rep"]))
                k_attn, v_attn = f"l{i}_k_rep", f"l{i}_v_rep"
            else:
                k_attn, v_attn = pk_out, pv_out

            if not built_causal_mask:
                nodes.append(helper.make_node("Shape", [pk_out], ["k_shape_0"]))
                nodes.append(helper.make_node("Gather", ["k_shape_0", "const_axis2"], ["total_s_1d"], axis=0))
                nodes.append(helper.make_node("Squeeze", ["total_s_1d", "const_zero_i64"], ["total_s_scalar"]))
                nodes.append(helper.make_node("Range", ["const_zero_s", "total_s_scalar", "const_one_s"], ["k_pos_1d"]))
                nodes.append(helper.make_node("Reshape", ["k_pos_1d", "shape_key_pos"], ["k_pos_4d"]))
                nodes.append(helper.make_node("Greater", ["k_pos_4d", "q_pos_4d"], ["causal_mask_bool"]))
                nodes.append(helper.make_node("Where", ["causal_mask_bool", "const_neg_inf", "const_zero_f32"], ["causal_mask_f32"]))
                built_causal_mask = True

            nodes.append(helper.make_node("Transpose", [k_attn], [f"l{i}_kt"], perm=[0, 1, 3, 2]))
            nodes.append(helper.make_node("MatMul", [f"l{i}_q_rot", f"l{i}_kt"], [f"l{i}_qk"]))
            nodes.append(helper.make_node("Mul", [f"l{i}_qk", "const_inv_sqrt_d"], [f"l{i}_qk_sc"]))
            nodes.append(helper.make_node("Add", [f"l{i}_qk_sc", "causal_mask_f32"], [f"l{i}_qk_m"]))
            nodes.append(helper.make_node("Softmax", [f"l{i}_qk_m"], [f"l{i}_probs"], axis=-1))
            nodes.append(helper.make_node("MatMul", [f"l{i}_probs", v_attn], [f"l{i}_ctx4d"]))
            nodes.append(helper.make_node("Transpose", [f"l{i}_ctx4d"], [f"l{i}_ctx_t"], perm=[0, 2, 1, 3]))
            if cfg.attn_output_gate:
                nodes.append(helper.make_node("Reshape", [f"l{i}_ctx_t", "shape_attn_3d"], [f"l{i}_sdpa_out"]))
                nodes.append(helper.make_node("Sigmoid", [f"l{i}_gate3d"], [f"l{i}_attn_gate_sig"]))
                nodes.append(helper.make_node("Mul", [f"l{i}_sdpa_out", f"l{i}_attn_gate_sig"], [f"l{i}_attn_out"]))
            else:
                nodes.append(helper.make_node("Reshape", [f"l{i}_ctx_t", "shape_attn_3d"], [f"l{i}_attn_out"]))
            o_bias_key = f"{pfx}.self_attn.o_proj.bias"

        # 2. Island 2: O_proj / out_proj -> rescale * alpha2 + FP32 residual Add
        u2, alpha2 = _add_per_token_unit_norm(nodes, f"l{i}_attn_out", f"l{i}_u2")
        o_u = f"l{i}_o_u"
        nodes.append(
            helper.make_node(
                LITENPU_CUSTOM_OP_NAME,
                [u2],
                [o_u],
                name=f"layer_{i:02d}_o",
                domain=LITENPU_CUSTOM_OP_DOMAIN,
                **_npu_attrs("o", "o_m1", "o_m32", pkg_rel_paths[i]),
            )
        )
        value_infos.append(helper.make_tensor_value_info(o_u, TensorProto.FLOAT, ["B", "S", cfg.hidden_size]))
        o_sc = f"l{i}_o_sc"
        nodes.append(helper.make_node("Mul", [o_u, alpha2], [o_sc]))
        if store.has(o_bias_key):
            ob = f"l{i}_o_b"
            inits.append(numpy_helper.from_array(store.get_f32(o_bias_key), ob))
            nodes.append(helper.make_node("Add", [o_sc, ob], [f"l{i}_o_b_out"]))
            o_sc = f"l{i}_o_b_out"
        h1 = f"l{i}_h1"
        nodes.append(helper.make_node("Add", [h_cur, o_sc], [h1]))

        # 3. Host RMSNorm2 (SmoothQuant post_smooth folded) -> Island 3: Gate + Up -> FP32 SwiGLU
        rms2_w = _load_rms_weight(store, f"{pfx}.post_attention_layernorm.weight", offset_rms) / calibs[i].post_smooth
        hr2 = _add_rmsnorm_opset17(nodes, inits, h1, rms2_w, cfg.rms_norm_eps, f"l{i}_rms2")
        u3, alpha3 = _add_per_token_unit_norm(nodes, hr2, f"l{i}_u3")
        gu, uu = f"l{i}_gate_u", f"l{i}_up_u"
        nodes.append(
            helper.make_node(
                LITENPU_CUSTOM_OP_NAME,
                [u3],
                [gu, uu],
                name=f"layer_{i:02d}_gate_up",
                domain=LITENPU_CUSTOM_OP_DOMAIN,
                **_npu_attrs("gate_up", "gate_up_m1", "gate_up_m32", pkg_rel_paths[i]),
            )
        )
        value_infos.extend([
            helper.make_tensor_value_info(gu, TensorProto.FLOAT, ["B", "S", ffn_dim]),
            helper.make_tensor_value_info(uu, TensorProto.FLOAT, ["B", "S", ffn_dim]),
        ])
        nodes.append(helper.make_node("Mul", [gu, alpha3], [f"l{i}_gate"]))
        nodes.append(helper.make_node("Mul", [uu, alpha3], [f"l{i}_up"]))
        nodes.append(helper.make_node("Sigmoid", [f"l{i}_gate"], [f"l{i}_gate_sig"]))
        nodes.append(helper.make_node("Mul", [f"l{i}_gate", f"l{i}_gate_sig"], [f"l{i}_gate_silu"]))
        nodes.append(helper.make_node("Mul", [f"l{i}_gate_silu", f"l{i}_up"], [f"l{i}_swiglu"]))

        # 4. Island 4: Down_proj -> rescale * alpha4 + FP32 residual Add
        u4, alpha4 = _add_per_token_unit_norm(nodes, f"l{i}_swiglu", f"l{i}_u4")
        dn_u = f"l{i}_down_u"
        nodes.append(
            helper.make_node(
                LITENPU_CUSTOM_OP_NAME,
                [u4],
                [dn_u],
                name=f"layer_{i:02d}_down",
                domain=LITENPU_CUSTOM_OP_DOMAIN,
                **_npu_attrs("down", "down_m1", "down_m32", pkg_rel_paths[i]),
            )
        )
        value_infos.append(helper.make_tensor_value_info(dn_u, TensorProto.FLOAT, ["B", "S", cfg.hidden_size]))
        nodes.append(helper.make_node("Mul", [dn_u, alpha4], [f"l{i}_down_sc"]))
        h_next = f"h_{i + 1}"
        nodes.append(helper.make_node("Add", [h1, f"l{i}_down_sc"], [h_next]))
        h_cur = h_next

    # Final RMSNorm + LM Head
    h_for_final_norm = h_cur
    if lm_head_last_token_sliced:
        inits.extend([
            numpy_helper.from_array(np.array([-1], dtype=np.int64), "__lnpu_lm_slice_starts"),
            numpy_helper.from_array(np.array([_INT64_MAX], dtype=np.int64), "__lnpu_lm_slice_ends"),
            numpy_helper.from_array(np.array([1], dtype=np.int64), "__lnpu_lm_slice_axes"),
        ])
        nodes.append(
            helper.make_node(
                "Slice",
                [h_cur, "__lnpu_lm_slice_starts", "__lnpu_lm_slice_ends", "__lnpu_lm_slice_axes"],
                ["__lnpu_lm_slice_out"],
                name="__lnpu_lm_head_last_token_slice",
            )
        )
        h_for_final_norm = "__lnpu_lm_slice_out"

    final_norm_w = _load_rms_weight(store, f"{lm_prefix}.norm.weight", offset_rms)
    h_norm = _add_rmsnorm_opset17(nodes, inits, h_for_final_norm, final_norm_w, cfg.rms_norm_eps, "final_norm")

    opsets = [
        helper.make_opsetid("", 17),
        helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1),
    ]
    if has_linear:
        opsets.append(helper.make_opsetid("com.microsoft", 1))

    if lm_head_dtype == "w4":
        if lm_head_pkg is None or not isinstance(lm_head_pkg.get("attrs"), dict):
            raise ValueError("lm_head_dtype='w4' requires a compiled LM head NPU package.")
        if lm_head_out_scale is None:
            raise ValueError("lm_head_dtype='w4' requires a calibrated LM head output scale.")
        u_lm, alpha_lm = _add_per_token_unit_norm(nodes, h_norm, "lm_head_u")
        lm_npu_yu = "lm_head_yu"
        nodes.append(
            helper.make_node(
                LITENPU_CUSTOM_OP_NAME,
                [u_lm],
                [lm_npu_yu],
                name="lm_head",
                domain=LITENPU_CUSTOM_OP_DOMAIN,
                **lm_head_pkg["attrs"],
            )
        )
        value_infos.append(helper.make_tensor_value_info(lm_npu_yu, TensorProto.FLOAT, ["B", "S", cfg.vocab_size]))
        nodes.append(helper.make_node("Mul", [lm_npu_yu, alpha_lm], ["logits"]))
    else:
        lm_w = _get_lm_head_weight_f32(store, cfg, lm_prefix, embed_f32)
        inits.append(numpy_helper.from_array(lm_w.T.astype(np.float16), "lm_head_wt_f16"))
        nodes.append(helper.make_node("Cast", ["lm_head_wt_f16"], ["lm_head_wt_f32"], to=TensorProto.FLOAT))
        nodes.append(helper.make_node("MatMul", [h_norm, "lm_head_wt_f32"], ["logits"], name="lm_head_fp16"))

    graph = helper.make_graph(
        nodes,
        "litenpu_stateful_llm",
        inputs,
        outputs,
        initializer=inits,
        value_info=value_infos,
    )
    return helper.make_model(graph, opset_imports=opsets, ir_version=8)


# --------------------------------------------------------------------------- #
# End-to-End SafeTensors Export Driver                                        #
# --------------------------------------------------------------------------- #


def export_llm_bundle(
    model_dir: Path,
    hw_cfg: HardwareConfig,
    out_dir: Path,
    *,
    prefill_m: int = 32,
    prefill_m_tiers: str | Sequence[int] | None = None,
    allow_more_tiers: bool = False,
    enable_wrapper_fusion: bool = True,
    onchip_io_staging: str = "force_m1",
    internal_tile_blocked: str = "auto",
    block_size: int = 32,
    w4_calib: str = "auto",
    w4_scheme: str = "asym",
    smooth_alpha: float = 0.5,
    max_layers: int | None = None,
    max_seq_len: int = 2048,
    lm_head_dtype: str = "fp16",
    slice_lm_head_last_token: bool = True,
    workers: int = 4,
    repo_id: str | None = None,
    parallel_profile: str | None = None,
    num_cores: int | None = None,
    dma_num_ports: int | None = None,
    npu_clk_hz: float | None = None,
    measured_bw_gbps: float | None = None,
    hw_dir: Path | str | None = None,
    policy_path: Path | str | None = None,
    output_format: str = "custom_op",
    ep_embed_mode: int = 0,
) -> dict[str, Any]:
    """Export a HuggingFace safetensors LLM directory into a LiteNPU ORT bundle."""
    t0 = time.monotonic()
    validate_w4_hw_support(hw_cfg, hw_dir=hw_dir)
    out_fmt = _ep_context.normalize_output_format(output_format)
    embed_mode_norm = _ep_context.validate_embed_mode(ep_embed_mode)
    norm_onchip = parse_onchip_io_staging_mode(onchip_io_staging)
    norm_tb = parse_internal_tile_blocked_mode(internal_tile_blocked)
    eff_bs = validate_w4_block_size(block_size, hw_cfg)
    eff_scheme = str(w4_scheme).strip().lower()
    if eff_scheme not in SUPPORTED_W4_SCHEMES:
        raise ValueError(
            f"Unsupported w4_scheme={w4_scheme!r}; expected one of {SUPPORTED_W4_SCHEMES}."
        )
    eff_calib_mode = resolve_w4_calib_mode(w4_calib, eff_bs, has_act_rms=True)
    record_calib_meta = (
        eff_bs != 32
        or eff_scheme != "asym"
        or str(w4_calib).strip().lower() != "auto"
    )
    resolved_tiers = parse_prefill_m_tiers(prefill_m_tiers, allow_more_tiers=allow_more_tiers)
    eff_prefill_m = int(resolved_tiers[-1]) if resolved_tiers is not None else int(prefill_m)
    model_dir = Path(model_dir)
    out_dir = Path(out_dir)

    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = LlmConfig.from_hf_dict(cfg_raw, max_layers=max_layers)
    validate_hf_exporter_config(cfg, cfg_raw)
    layer_types = _resolve_layer_types(cfg)
    has_full = any(t == "full_attention" for t in layer_types)
    has_linear = any(t == "linear_attention" for t in layer_types)
    is_hybrid = has_linear
    emit_top_level_islands = is_hybrid or bool(cfg.attn_output_gate)

    # Fail fast before calibration if any linear projection K is incompatible with block_size.
    q_dim_cfg = int(cfg.num_attention_heads) * int(cfg.head_dim)
    val_dim_cfg = int(cfg.linear_num_value_heads) * int(cfg.linear_value_head_dim)
    validate_w4_block_size(eff_bs, hw_cfg, k_dim=cfg.hidden_size, label="hidden_size")
    validate_w4_block_size(eff_bs, hw_cfg, k_dim=cfg.intermediate_size, label="down_proj")
    if has_full:
        validate_w4_block_size(eff_bs, hw_cfg, k_dim=q_dim_cfg, label="o_proj")
    if has_linear:
        validate_w4_block_size(eff_bs, hw_cfg, k_dim=val_dim_cfg, label="linear_attn.out_proj")

    pkgs_dir = out_dir / "pkgs"
    pkgs_dir.mkdir(parents=True, exist_ok=True)
    par_prof = resolve_parallel_profile(
        parallel_profile,
        model=make_llm_policy_signal_model(),
        hw_config=hw_cfg,
        num_cores=num_cores,
        hw_dir=hw_dir,
        policy_path=policy_path,
    )
    eff_cores = par_prof.num_cores
    shard_target = par_prof.tensor_shard_max_shards if par_prof.tensor_shard_enabled else 1

    lm_head_norm = str(lm_head_dtype).strip().lower()
    if lm_head_norm not in ("fp16", "w4", "auto"):
        raise ValueError(
            f"Unsupported lm_head_dtype={lm_head_dtype!r}; expected 'fp16', 'w4', or 'auto'."
        )
    lm_head_offload_decision: LmHeadOffloadDecision | None = None
    if lm_head_norm == "auto":
        bw_meta = read_hw_bandwidth_metadata(hw_dir)
        eff_ports = int(dma_num_ports) if dma_num_ports is not None else int(bw_meta["dma_num_ports"])
        eff_clk = float(npu_clk_hz) if npu_clk_hz is not None else bw_meta["npu_clk_hz"]
        eff_meas_bw = (
            float(measured_bw_gbps)
            if measured_bw_gbps is not None
            else bw_meta["measured_bw_gbps"]
        )
        lm_w4_bytes = estimate_w4_lm_head_weight_bytes(cfg.vocab_size, cfg.hidden_size, eff_bs)
        # Approximate 1x W4 decoder weight footprint across layers for VRAM headroom check.
        kv_dim_cfg = int(cfg.num_key_value_heads) * int(cfg.head_dim)
        per_layer_w4 = (
            estimate_w4_lm_head_weight_bytes(q_dim_cfg + 2 * kv_dim_cfg, cfg.hidden_size, eff_bs)
            + estimate_w4_lm_head_weight_bytes(cfg.hidden_size, q_dim_cfg, eff_bs)
            + estimate_w4_lm_head_weight_bytes(2 * cfg.intermediate_size, cfg.hidden_size, eff_bs)
            + estimate_w4_lm_head_weight_bytes(cfg.hidden_size, cfg.intermediate_size, eff_bs)
        )
        est_decoder_vram = int(cfg.num_hidden_layers) * per_layer_w4
        lm_head_offload_decision = decide_lm_head_offload(
            hw_cfg,
            lm_w4_bytes,
            host_dtype="fp16",
            num_cores=eff_cores,
            dma_num_ports=eff_ports,
            npu_clk_hz=eff_clk,
            decoder_vram_bytes=est_decoder_vram,
            measured_bw_gbps=eff_meas_bw,
        )
        lm_head_dtype = lm_head_offload_decision.resolved_dtype
    else:
        lm_head_dtype = lm_head_norm

    tiers_desc = f" prefill_m_tiers={list(resolved_tiers)}" if resolved_tiers is not None else ""
    wf_desc = " wrapper_fusion=on" if enable_wrapper_fusion else " wrapper_fusion=off"
    bs_desc = (
        f" block_size={eff_bs} w4={eff_scheme}/{eff_calib_mode}"
        if record_calib_meta
        else f" block_size={eff_bs}"
    )
    print(
        f"[export] model={repo_id or model_dir.name} layers={cfg.num_hidden_layers} "
        f"D={cfg.hidden_size} FFN={cfg.intermediate_size} H={cfg.num_attention_heads}/{cfg.num_key_value_heads} "
        f"V={cfg.vocab_size} prefill_m={eff_prefill_m}{tiers_desc}{wf_desc} "
        f"onchip_io_staging={norm_onchip} internal_tile_blocked={norm_tb}{bs_desc} "
        f"parallel={par_prof.name} (cores={eff_cores}, max_shards={shard_target})",
        flush=True,
    )

    lm_head_compiled: dict[str, Any] | None = None
    lm_head_manifest: dict[str, Any] | None = None
    lm_head_out_scale: float | None = None
    quant_acc_records: list[dict[str, float]] = []
    island_records: list[dict[str, Any]] = []

    with SafeTensorsStore(model_dir) as store:
        lm_prefix = _resolve_lm_tensor_prefix(store)
        t_cal0 = time.monotonic()
        calibs = calibrate_llm_layers(
            store,
            cfg,
            model_dir,
            smooth_alpha=smooth_alpha,
            block_size=eff_bs,
            calibrate_lm_head=(lm_head_dtype == "w4"),
            w4_scheme=eff_scheme,
            w4_calib=w4_calib,
        )
        t_cal = time.monotonic() - t_cal0
        print(f"[export] Per-token SmoothQuant calibration done in {t_cal:.1f}s", flush=True)

        pkg_rel_paths: list[dict[str, Any]] = []
        layer_stats: list[dict[str, Any]] = []
        total_vram_1x = 0
        total_hw_steps = 0
        sharded_island_count = 0
        onchip_staged_pkg_count = 0
        onchip_staged_m1_pkg_count = 0
        onchip_staged_mgt1_pkg_count = 0
        max_onchip_arena_used_bytes = 0

        n_workers = max(1, int(workers))
        pool = ProcessPoolExecutor(max_workers=n_workers) if n_workers > 1 else None
        try:
            for i in range(cfg.num_hidden_layers):
                pfx = f"{lm_prefix}.layers.{i}"
                ltype = layer_types[i]
                sm1 = calibs[i].pre_smooth
                sm2 = calibs[i].post_smooth
                sc = calibs[i].out_scales
                rms_map = calibs[i].act_rms or {}

                wgate = store.get_f32(f"{pfx}.mlp.gate_proj.weight") * sm2[None, :]
                wup = store.get_f32(f"{pfx}.mlp.up_proj.weight") * sm2[None, :]
                wdown = store.get_f32(f"{pfx}.mlp.down_proj.weight")

                if ltype == "linear_attention":
                    w_qkv = store.get_f32(f"{pfx}.linear_attn.in_proj_qkv.weight") * sm1[None, :]
                    w_z = store.get_f32(f"{pfx}.linear_attn.in_proj_z.weight") * sm1[None, :]
                    w_out = store.get_f32(f"{pfx}.linear_attn.out_proj.weight")
                    island_specs = [
                        ("qkv", cfg.hidden_size, [("qkv", w_qkv, sc["qkv"]), ("z", w_z, sc["z"])]),
                        ("o", int(w_out.shape[1]), [("o", w_out, sc["o"])]),
                        ("gate_up", cfg.hidden_size, [("gate", wgate, sc["gate"]), ("up", wup, sc["up"])]),
                        ("down", cfg.intermediate_size, [("down", wdown, sc["down"])]),
                    ]
                else:
                    wq = store.get_f32(f"{pfx}.self_attn.q_proj.weight") * sm1[None, :]
                    wk = store.get_f32(f"{pfx}.self_attn.k_proj.weight") * sm1[None, :]
                    wv = store.get_f32(f"{pfx}.self_attn.v_proj.weight") * sm1[None, :]
                    wo = store.get_f32(f"{pfx}.self_attn.o_proj.weight")
                    island_specs = [
                        ("qkv", cfg.hidden_size, [("q", wq, sc["q"]), ("k", wk, sc["k"]), ("v", wv, sc["v"])]),
                        ("o", int(wo.shape[1]), [("o", wo, sc["o"])]),
                        ("gate_up", cfg.hidden_size, [("gate", wgate, sc["gate"]), ("up", wup, sc["up"])]),
                        ("down", cfg.intermediate_size, [("down", wdown, sc["down"])]),
                    ]

                layer_rel: dict[str, Any] = {}
                layer_batch: list[tuple[str, str, int, list[Any]]] = []
                in_d_map: dict[str, int] = {}
                outs_meta_map: dict[str, list[dict[str, Any]]] = {}
                for iname, in_d, projs in island_specs:
                    projs_packed = []
                    outs_meta: list[dict[str, Any]] = []
                    isl_rms = rms_map.get(iname)
                    for o_name, w_nk, osc in projs:
                        n_d, k_d = int(w_nk.shape[0]), int(w_nk.shape[1])
                        validate_w4_block_size(eff_bs, hw_cfg, k_dim=k_d, label=f"layer_{i:02d}_{o_name}")
                        bp, scales, zp = quantize_w4_group_calibrated(
                            w_nk,
                            block_size=eff_bs,
                            scheme=eff_scheme,
                            calib=w4_calib,
                            act_rms=isl_rms,
                        )
                        if record_calib_meta:
                            quant_acc_records.append(
                                evaluate_w4_quant_accuracy(w_nk, bp, scales, zp, eff_bs)
                            )
                        projs_packed.append((o_name, bp, scales, zp, n_d, k_d, eff_bs, float(osc)))
                        outs_meta.append({
                            "name": o_name,
                            "out_dim": n_d,
                            "out_scale": float(osc),
                            "block_size": eff_bs,
                        })
                    in_d_map[iname] = int(in_d)
                    outs_meta_map[iname] = outs_meta
                    layer_batch.append((iname, f"layer_{i:02d}_{iname}", in_d, projs_packed))

                compiled_islands = compile_planned_w4_islands_batch(
                    layer_batch,
                    pkgs_dir=pkgs_dir,
                    hw_cfg=hw_cfg,
                    par_prof=par_prof,
                    prefill_m=eff_prefill_m,
                    pool=pool,
                    prefill_m_tiers=resolved_tiers,
                    allow_more_tiers=allow_more_tiers,
                    onchip_io_staging=norm_onchip,
                    internal_tile_blocked=norm_tb,
                )

                m1_stats: dict[str, dict[str, int]] = {}
                layer_shards_meta: dict[str, list[dict[str, Any]]] = {}
                layer_tiers_meta: dict[str, list[str]] = {}
                for rec_i in compiled_islands:
                    iname = str(rec_i["key"])
                    layer_rel[f"{iname}_attrs"] = rec_i["attrs"]
                    if rec_i["num_shards"] == 1:
                        layer_rel[f"{iname}_m1"] = rec_i["m1_file"]
                        layer_rel[f"{iname}_m32"] = rec_i["prefill_file"]
                        if resolved_tiers is not None:
                            layer_tiers_meta[iname] = list(rec_i["tier_files"])
                    else:
                        sharded_island_count += 1
                        layer_shards_meta[iname] = rec_i["shards_manifest"]
                    m1_stats[iname] = rec_i["m1_stats"]
                    total_vram_1x += int(rec_i["vram_1x_bytes"])
                    total_hw_steps += int(rec_i["steps"])
                    onchip_staged_pkg_count += int(rec_i.get("onchip_staged_pkg_count", 0))
                    onchip_staged_m1_pkg_count += int(rec_i.get("onchip_staged_m1_pkg_count", 0))
                    onchip_staged_mgt1_pkg_count += int(rec_i.get("onchip_staged_mgt1_pkg_count", 0))
                    max_onchip_arena_used_bytes = max(
                        max_onchip_arena_used_bytes,
                        int(rec_i.get("max_onchip_arena_used_bytes", 0)),
                    )
                    if emit_top_level_islands:
                        isl_entry: dict[str, Any] = {
                            "name": f"layer_{i:02d}_{iname}",
                            "layer_idx": i,
                            "in_dim": in_d_map[iname],
                            "num_shards": int(rec_i["num_shards"]),
                            "m1_pkg": rec_i["m1_file"] if int(rec_i["num_shards"]) == 1 else "",
                            "prefill_pkg": rec_i["prefill_file"] if int(rec_i["num_shards"]) == 1 else "",
                            "outputs": outs_meta_map[iname],
                            "m1_stats": rec_i["m1_stats"],
                        }
                        if int(rec_i["num_shards"]) == 1 and resolved_tiers is not None:
                            isl_entry["tier_pkg_paths"] = list(rec_i["tier_files"])
                        if int(rec_i["num_shards"]) > 1:
                            isl_entry["shards"] = rec_i["shards_manifest"]
                        island_records.append(isl_entry)

                pkg_rel_paths.append(layer_rel)
                layer_rec: dict[str, Any] = {
                    "layer": i,
                    "islands_m1": m1_stats,
                    "out_scales": sc,
                }
                if layer_tiers_meta:
                    layer_rec["islands_tiers"] = layer_tiers_meta
                if layer_shards_meta:
                    layer_rec["islands_shards"] = layer_shards_meta
                layer_stats.append(layer_rec)
                if (i + 1) % 6 == 0 or (i + 1) == cfg.num_hidden_layers:
                    print(
                        f"  [export] compiled layer {i + 1}/{cfg.num_hidden_layers} "
                        f"(sharded={sharded_island_count}, cumulative 1x weight VRAM = {total_vram_1x / (1024 * 1024):.1f} MiB)",
                        flush=True,
                    )

            if lm_head_dtype == "w4":
                lm_head_out_scale = calibs[-1].lm_head_out_scale if calibs else None
                if lm_head_out_scale is None:
                    raise RuntimeError("LM head W4 calibration did not produce an output scale.")
                embed_for_lm = store.get_f32(f"{lm_prefix}.embed_tokens.weight")
                lm_w = _get_lm_head_weight_f32(store, cfg, lm_prefix, embed_for_lm)
                if lm_w is not embed_for_lm:
                    del embed_for_lm
                lm_rms = calibs[-1].lm_head_act_rms if calibs else None
                lm_b, lm_s, lm_z = quantize_w4_group_calibrated(
                    lm_w,
                    block_size=eff_bs,
                    scheme=eff_scheme,
                    calib=w4_calib,
                    act_rms=lm_rms,
                )
                if record_calib_meta:
                    quant_acc_records.append(
                        evaluate_w4_quant_accuracy(lm_w, lm_b, lm_s, lm_z, eff_bs)
                    )
                lm_projs_packed = [(
                    "o0",
                    lm_b,
                    lm_s,
                    lm_z,
                    int(cfg.vocab_size),
                    int(cfg.hidden_size),
                    eff_bs,
                    float(lm_head_out_scale),
                )]
                compiled_lm = compile_planned_w4_islands_batch(
                    [("lm_head", "lm_head", int(cfg.hidden_size), lm_projs_packed)],
                    pkgs_dir=pkgs_dir,
                    hw_cfg=hw_cfg,
                    par_prof=par_prof,
                    prefill_m=eff_prefill_m,
                    pool=pool,
                    prefill_m_tiers=resolved_tiers,
                    allow_more_tiers=allow_more_tiers,
                    onchip_io_staging=norm_onchip,
                    internal_tile_blocked=norm_tb,
                )[0]
                lm_head_compiled = {
                    "attrs": compiled_lm["attrs"],
                    "m1_file": compiled_lm["m1_file"],
                    "prefill_file": compiled_lm["prefill_file"],
                    "num_shards": int(compiled_lm["num_shards"]),
                    "shards_manifest": compiled_lm["shards_manifest"],
                    "m1_stats": compiled_lm["m1_stats"],
                }
                total_vram_1x += int(compiled_lm["vram_1x_bytes"])
                total_hw_steps += int(compiled_lm["steps"])
                onchip_staged_pkg_count += int(compiled_lm.get("onchip_staged_pkg_count", 0))
                onchip_staged_m1_pkg_count += int(compiled_lm.get("onchip_staged_m1_pkg_count", 0))
                onchip_staged_mgt1_pkg_count += int(compiled_lm.get("onchip_staged_mgt1_pkg_count", 0))
                max_onchip_arena_used_bytes = max(
                    max_onchip_arena_used_bytes,
                    int(compiled_lm.get("max_onchip_arena_used_bytes", 0)),
                )
                if int(compiled_lm["num_shards"]) > 1:
                    sharded_island_count += 1
                lm_head_manifest = {
                    "name": "lm_head",
                    "num_shards": int(compiled_lm["num_shards"]),
                    "m1_pkg": compiled_lm["m1_file"] if int(compiled_lm["num_shards"]) == 1 else "",
                    "prefill_pkg": compiled_lm["prefill_file"] if int(compiled_lm["num_shards"]) == 1 else "",
                    "in_dim": int(cfg.hidden_size),
                    "outputs": [{
                        "name": "o0",
                        "out_dim": int(cfg.vocab_size),
                        "out_scale": float(lm_head_out_scale),
                        "block_size": eff_bs,
                    }],
                    "m1_stats": compiled_lm["m1_stats"],
                }
                if int(compiled_lm["num_shards"]) == 1 and resolved_tiers is not None:
                    lm_head_manifest["tier_pkg_paths"] = list(compiled_lm["tier_files"])
                if int(compiled_lm["num_shards"]) > 1:
                    lm_head_manifest["shards"] = compiled_lm["shards_manifest"]
                if emit_top_level_islands:
                    island_records.append(lm_head_manifest)
                del lm_w, lm_b, lm_s, lm_z, lm_projs_packed
                print(
                    f"  [export] compiled lm_head NPU island "
                    f"(shards={lm_head_manifest['num_shards']}, out_scale={lm_head_out_scale:.6g})",
                    flush=True,
                )
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

        top_model = build_stateful_llm_onnx(
            store,
            cfg,
            calibs,
            pkg_rel_paths,
            max_seq_len=max_seq_len,
            lm_head_dtype=lm_head_dtype,
            block_size=eff_bs,
            lm_head_pkg=lm_head_compiled,
            lm_head_out_scale=lm_head_out_scale,
            slice_lm_head_last_token=slice_lm_head_last_token,
        )

    wrapper_fusion_stats: dict[str, int] | None = None
    if enable_wrapper_fusion:
        wrapper_fusion_stats = fuse_litenpu_island_wrappers(top_model)

    if out_fmt == "epcontext":
        top_model = emit_llm_ep_context_model(
            top_model,
            hw_cfg=hw_cfg,
            embed_mode=embed_mode_norm,
            out_dir=out_dir,
            pkgs_dir=pkgs_dir,
        )

    onnx_path = out_dir / "model.onnx"
    ext_data = out_dir / "model.onnx.data"
    if ext_data.exists():
        ext_data.unlink()
    onnx.save_model(
        top_model,
        str(onnx_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model.onnx.data",
        size_threshold=4096,
    )

    copy_bundle_metadata_files([model_dir], out_dir)

    eff_max_seq_len = min(int(cfg.max_position_embeddings), int(max_seq_len))
    emit_portable_genai_config(
        onnx_path,
        asdict(cfg),
        out_dir,
        max_seq_len=eff_max_seq_len,
    )

    lm_head_last_token_sliced = bool(slice_lm_head_last_token and lm_head_dtype != "w4")
    lm_head_slice_note: str | None = None
    if slice_lm_head_last_token:
        if lm_head_dtype == "w4":
            lm_head_slice_note = "skipped: lm_head_dtype='w4' (only applies to retained host lm_head)"
        else:
            lm_head_slice_note = "sliced before final_norm -> lm_head (MatMul)"

    manifest: dict[str, Any] = {
        "schema_version": 2,
        "architecture": "per_token_dynamic_w4a8_4island",
        "repo_id": repo_id or model_dir.name,
        "llm_config": asdict(cfg),
        "max_seq_len": eff_max_seq_len,
        "prefill_m": int(eff_prefill_m),
        "block_size": eff_bs,
        "onchip_io_staging": norm_onchip,
        "internal_tile_blocked": norm_tb,
        "onchip_staged_pkg_count": int(onchip_staged_pkg_count),
        "onchip_staged_m1_pkg_count": int(onchip_staged_m1_pkg_count),
        "onchip_staged_mgt1_pkg_count": int(onchip_staged_mgt1_pkg_count),
        "max_onchip_arena_used_bytes": int(max_onchip_arena_used_bytes),
        "smooth_alpha": float(smooth_alpha),
        "lm_head_dtype": lm_head_dtype,
        "lm_head_offloaded": bool(lm_head_manifest is not None),
        "lm_head_last_token_sliced": bool(lm_head_last_token_sliced),
        "parallel_profile": par_prof.name,
        "target_cores": int(eff_cores),
        "sharded_islands": int(sharded_island_count),
        "hw_geometry": build_hw_geometry_dict(hw_cfg),
        "total_hw_steps": int(total_hw_steps),
        "total_cpu_fallback_steps": 0,
        "estimated_vram_1x_bytes": int(total_vram_1x),
        "onnx_proto_bytes": onnx_path.stat().st_size,
        "onnx_external_data_bytes": ext_data.stat().st_size if ext_data.is_file() else 0,
        "export_elapsed_s": round(time.monotonic() - t0, 2),
        "layers": layer_stats,
    }
    if emit_top_level_islands:
        manifest["islands"] = island_records
    attach_optional_manifest_fields(
        manifest,
        lm_head_slice_note=lm_head_slice_note,
        lm_head_offload_decision=lm_head_offload_decision,
        resolved_tiers=resolved_tiers,
        enable_wrapper_fusion=enable_wrapper_fusion,
        wrapper_fusion_stats=wrapper_fusion_stats,
        output_format=out_fmt,
        ep_embed_mode=embed_mode_norm,
        record_calib_meta=record_calib_meta,
        quant_acc_records=quant_acc_records,
        block_size=eff_bs,
        scheme=eff_scheme,
        calib_requested=str(w4_calib).strip().lower(),
        calib_effective=eff_calib_mode,
    )
    if lm_head_manifest is not None:
        manifest["lm_head_island"] = lm_head_manifest
    write_llm_manifest(out_dir, manifest)
    print(
        f"[export] DONE in {manifest['export_elapsed_s']:.1f}s -> {out_dir} "
        f"(model.onnx={manifest['onnx_proto_bytes'] / 1024:.1f} KiB, "
        f"1x_vram={total_vram_1x / (1024 * 1024):.1f} MiB, hw_steps={total_hw_steps}, cpu_fb=0)",
        flush=True,
    )
    return manifest


class HfSafetensorsExporter(BaseLlmExporter):
    """HuggingFace / ModelScope SafeTensors exporter (`name='hf'`, default `lm_head_dtype='fp16'`)."""

    name: str = "hf"
    default_lm_head_dtype: str = "fp16"
    description: str = (
        "HuggingFace / ModelScope SafeTensors -> LiteNPU W4A8 stateful "
        "ONNX bundle exporter (pure NumPy, zero torch/ORT dependency)."
    )

    def export(
        self,
        source: Path | str,
        hw_cfg: HardwareConfig,
        out_dir: Path,
        options: LlmExportOptions | None = None,
    ) -> dict[str, Any]:
        opts = options or LlmExportOptions()
        lm_head_dtype = self.resolve_lm_head_dtype(opts.lm_head_dtype)
        return export_llm_bundle(
            model_dir=Path(source),
            hw_cfg=hw_cfg,
            out_dir=Path(out_dir),
            prefill_m=opts.prefill_m,
            prefill_m_tiers=opts.prefill_m_tiers,
            allow_more_tiers=opts.allow_more_tiers,
            enable_wrapper_fusion=opts.enable_wrapper_fusion,
            onchip_io_staging=opts.onchip_io_staging,
            internal_tile_blocked=opts.internal_tile_blocked,
            block_size=opts.block_size,
            w4_calib=opts.w4_calib,
            w4_scheme=opts.w4_scheme,
            smooth_alpha=opts.smooth_alpha,
            max_layers=opts.max_layers,
            max_seq_len=opts.max_seq_len,
            lm_head_dtype=lm_head_dtype,
            slice_lm_head_last_token=opts.slice_lm_head_last_token,
            workers=opts.workers,
            repo_id=opts.repo_id,
            parallel_profile=opts.parallel_profile,
            num_cores=opts.num_cores,
            dma_num_ports=opts.dma_num_ports,
            npu_clk_hz=opts.npu_clk_hz,
            measured_bw_gbps=opts.measured_bw_gbps,
            hw_dir=opts.hw_dir,
            policy_path=opts.policy_path,
            output_format=opts.output_format,
            ep_embed_mode=opts.ep_embed_mode,
        )


__all__ = [
    "HfSafetensorsExporter",
    "LayerCalibData",
    "SafeTensorsStore",
    "build_linear_w4_island_onnx",
    "build_stateful_llm_onnx",
    "calibrate_llm_layers",
    "download_hf_model",
    "emit_llm_ep_context_model",
    "emit_llm_ep_context_node",
    "export_llm_bundle",
    "quantize_w4_group_asym",
    "validate_hf_exporter_config",
]
