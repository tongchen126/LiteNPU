#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Shared helpers for `demo/app_common/llm/` (strict acyclic DAG, engine-neutral).

Depends only on `litenpu.adapters` (top-level public op-name constants),
`litenpu.adapters.parallel_policy`, `litenpu.common`,
`litenpu.compiler.plan_builder`, `litenpu.compiler.plan_schema`,
`litenpu.demo.app_common.llm.chat_common` (pure-Python chat template leaf),
`numpy`, and `onnx` — zero sibling imports from `export_llm_litenpu`,
`rewrite_onnx_llm_litenpu`, `run_ort_llm_litenpu`, `run_genai_litenpu`,
`chat_ort_litenpu`, or `chat_genai_litenpu`.
"""

from __future__ import annotations

from copy import deepcopy
import ctypes
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.request

import numpy as np
import onnx

from litenpu.adapters import (
    LITENPU_CUSTOM_OP_DOMAIN,
    LITENPU_CUSTOM_OP_NAME,
)
from litenpu.adapters.parallel_policy import (
    MAX_BATCH_SUBMIT_ITEMS_HARD_LIMIT,
    MAX_PARALLEL_SHARDS_HARD_LIMIT,
    OUT_MAP_SLICE_AXIS,
    OUT_MAP_WHOLE,
    PARALLEL_MODE_TENSOR_SHARD,
    ShardOutputBinding,
    encode_sharded_subgraph_attrs,
)
from litenpu.common import HardwareConfig, LOWBIT_GROUP_SIZES
from litenpu.compiler import plan_builder as pb
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.demo.app_common.llm.chat_common import (
    # Re-exported from the engine-neutral chat template leaf
    # (`<|vision_start|><|image_pad|><|vision_end|>`).
    IMAGE_CONTENT_PLACEHOLDER,
    ChatConfig,
    _scrub_paths_in_text,
    collect_hw_fingerprint,
    detect_chat_template,
    query_device_hw_info,
    sanitize_telemetry_path,
)


DEFAULT_HF_ENDPOINT = "https://modelscope.cn/models"
UNIT_INPUT_SCALE = float(1.0 / 127.0)

# --------------------------------------------------------------------------- #
# G-04 Frozen Multi-M Tier & Per-Island Wrapper Fusion Contract Constants     #
# --------------------------------------------------------------------------- #
G04_ATTRS_CONTRACT_VERSION = 1
DEFAULT_MAX_M_TIERS = 4  # Total tiers including base decode M=1 (e.g. {1, 8, 16, 32}).
HARD_MAX_M_TIERS = 8     # Hard cap even when --allow-more-tiers is explicitly passed.

WRAPPER_FUSION_VERSION = 1
WRAPPER_NORM_NONE = 0
WRAPPER_NORM_PER_TOKEN_ABSMAX = 1
WRAPPER_DENORM_NONE = 0
WRAPPER_DENORM_PER_TOKEN_ALPHA = 1
WRAPPER_BIAS_ORDER_NONE = 0
WRAPPER_BIAS_ORDER_BEFORE_CAST = 1
WRAPPER_BIAS_ORDER_AFTER_CAST = 2
WRAPPER_CAST_NONE = 0
WRAPPER_CAST_MIXED = -1
WRAPPER_SUPPORTED_CAST_DTYPES: tuple[int, ...] = (int(onnx.TensorProto.FLOAT16),)

SPECIAL_STOP_TOKENS: tuple[str, ...] = (
    "<|im_end|>",
    "<|eot_id|>",
    "<|end_of_text|>",
    "<|endoftext|>",
    "</s>",
)

CALIBRATION_PROMPTS: tuple[str, ...] = (
    "Explain how a CPU cache improves memory access latency in modern computers.",
    "Write a Python function that computes the Fibonacci sequence iteratively.",
    "What are the main differences between TCP and UDP networking protocols?",
    "Summarize the water cycle in three concise sentences.",
    "The capital of France is Paris, and the capital of Japan is Tokyo.",
    "In linear algebra, matrix multiplication combines rows and columns via dot products.",
    "Calculate 17 * 24 step by step and verify the final result.",
    "Briefly describe how neural network quantization reduces memory bandwidth.",
    "请用简洁的中文解释什么是人工智能以及它的常见应用场景。",
    "FPGA 硬件加速器通过流水线与并行计算提升神经网络推理效率。",
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:",
    "Question: Why is the sky blue during a clear day? Answer: Rayleigh scattering",
)

# Canonical HF/model-config `model_type` -> onnxruntime-genai **text decoder**
# `model.type` mapping.  onnxruntime-genai 0.20 reserves bare `gemma3` and
# `qwen3_5` for the multimodal model-package API (direct `og.Config(dir)` fails
# with "Loading a model package from a directory path is not supported"); flat
# `model.onnx` decoder bundles must use the `*_text` decoder types.  DeepSeek
# R1 Distill Qwen models are standard Qwen2 decoders (`qwen2`), not a separate
# GenAI type.
_KNOWN_GENAI_MODEL_TYPES: dict[str, str] = {
    "llama": "llama",
    "llama3": "llama",
    "qwen2": "qwen2",
    "qwen3": "qwen3",
    "qwen3_5": "qwen3_5_text",
    "qwen3_5_text": "qwen3_5_text",
    "qwen3_5_moe": "qwen3_5_moe_text",
    "qwen3_5_moe_text": "qwen3_5_moe_text",
    "qwen2_5_vl_text": "qwen2_5_vl_text",
    "qwen3_vl_text": "qwen3_vl_text",
    "mistral": "mistral",
    "phi": "phi",
    "phi3": "phi3",
    "gemma": "gemma",
    "gemma2": "gemma2",
    "gemma3": "gemma3_text",
    "gemma3_text": "gemma3_text",
    "gemma3_vl_text": "gemma3_text",
    "gpt2": "gpt2",
}

GENAI_SUPPORTED_TEXT_MODEL_TYPES: frozenset[str] = frozenset(_KNOWN_GENAI_MODEL_TYPES.values())

STATE_LAYOUT_KV_ONLY = "kv_only"
STATE_LAYOUT_HYBRID_GDN = "hybrid_gdn"


def normalize_model_type(model_type: Any, default: str = "llama") -> str:
    """Return a lowercase, stripped HF `model_type` (or `default` when absent)."""
    if model_type is None:
        return default
    text = str(model_type).strip().lower()
    return text if text else default


def genai_model_type_for_config(llm_cfg: dict[str, Any]) -> str:
    """Map an HF model config / manifest `llm_config` to a GenAI text decoder type."""
    if not isinstance(llm_cfg, dict):
        return "llama"
    raw_type = normalize_model_type(llm_cfg.get("model_type"), default="")
    text_type = normalize_model_type(llm_cfg.get("text_model_type"), default="")
    for candidate in (raw_type, text_type):
        if candidate in _KNOWN_GENAI_MODEL_TYPES:
            return _KNOWN_GENAI_MODEL_TYPES[candidate]
    return "llama"


def resolve_text_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a flat text-model config mapping for top-level or nested HF configs.

    Standard decoder-only configs (Llama/Qwen2/Qwen3/Qwen2.5) are returned as a
    shallow copy. Wrapper configs (Qwen3.5 `qwen3_5`, multimodal Gemma3 `gemma3`)
    start from top-level keys and apply the nested `text_config` on top, so any
    key present in both (including token ids such as `bos_token_id` /
    `eos_token_id`) takes the `text_config` value. Top-level metadata not
    repeated in `text_config` (e.g. `architectures`, `vision_config`, vision
    token ids) remains available. The wrapper `model_type` is normalized and
    kept from the top level when present (falling back to the nested text type);
    the nested text type is exposed separately via `LlmConfig.text_model_type`
    and `resolve_model_types()`.
    """
    if not isinstance(cfg, dict):
        raise TypeError(f"HF config must be a dict, got {type(cfg).__name__}.")
    text = cfg.get("text_config")
    if not isinstance(text, dict):
        return dict(cfg)
    merged = {k: v for k, v in cfg.items() if k != "text_config"}
    merged.update(text)
    top_type = normalize_model_type(cfg.get("model_type"), default="")
    text_type = normalize_model_type(text.get("model_type"), default="")
    if top_type:
        merged["model_type"] = top_type
    elif text_type:
        merged["model_type"] = text_type
    return merged


def resolve_model_types(cfg: dict[str, Any]) -> tuple[str, str]:
    """Return normalized `(model_type, text_model_type)` for a top-level or nested HF config."""
    top_type = normalize_model_type(cfg.get("model_type"), default="")
    text = cfg.get("text_config")
    text_type = (
        normalize_model_type(text.get("model_type"), default="")
        if isinstance(text, dict)
        else ""
    )
    model_type = top_type or text_type or "llama"
    nested_text_type = text_type or model_type
    return model_type, nested_text_type


def _opt_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _int_or_zero(value: Any) -> int:
    return 0 if value is None else int(value)


_ROPE_MAIN_BLOCK_KEYS = ("full_attention", "global_attention")
_ROPE_LOCAL_BLOCK_KEYS = ("sliding_attention", "local_attention")
_ROPE_BASE_KEYS = frozenset({"rope_theta", "rope_type", "type", "partial_rotary_factor"})


def _is_nested_rope_parameters(raw_rp: dict[str, Any]) -> bool:
    if not raw_rp:
        return False
    if any(k in raw_rp for k in (*_ROPE_MAIN_BLOCK_KEYS, *_ROPE_LOCAL_BLOCK_KEYS)):
        return True
    return all(isinstance(v, dict) for v in raw_rp.values())


def _rope_parameters_parts(
    raw_rp: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Split HF `rope_parameters` into `(flat, main_block, local_block)`.

    HF configs use either a flat parameter mapping (e.g. Qwen3.5
    `rope_parameters.rope_theta` / `mrope_section`) or per-attention-type nested
    blocks (e.g. Gemma3 `rope_parameters.full_attention` / `sliding_attention`).
    """
    if not isinstance(raw_rp, dict):
        return {}, {}, {}
    if not _is_nested_rope_parameters(raw_rp):
        return dict(raw_rp), {}, {}
    main: dict[str, Any] = {}
    for key in _ROPE_MAIN_BLOCK_KEYS:
        block = raw_rp.get(key)
        if isinstance(block, dict):
            main = block
            break
    if not main:
        main = next((v for v in raw_rp.values() if isinstance(v, dict)), {})
    local: dict[str, Any] = {}
    for key in _ROPE_LOCAL_BLOCK_KEYS:
        block = raw_rp.get(key)
        if isinstance(block, dict):
            local = block
            break
    return {}, main, local


def _rope_block_has_scaling(block: dict[str, Any]) -> bool:
    rope_type = block.get("rope_type", block.get("type"))
    if rope_type is not None and str(rope_type).strip().lower() not in ("", "default"):
        return True
    return any(key not in _ROPE_BASE_KEYS for key in block)


def _nested_rope_scaling(
    main: dict[str, Any], local: dict[str, Any]
) -> dict[str, Any] | None:
    """Return a scaling dict for nested `rope_parameters` only if scaling is configured."""
    if _rope_block_has_scaling(main):
        return dict(main)
    if _rope_block_has_scaling(local):
        return dict(local)
    return None


# --------------------------------------------------------------------------- #
# Shared Model Config & Hub Download Helper                                   #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class LlmConfig:
    model_type: str
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    bos_token_id: int | None
    eos_token_ids: tuple[int, ...]
    rope_scaling: dict[str, Any] | None = None
    rope_local_base_freq: float | None = None
    layer_types: tuple[str, ...] = ()
    full_attention_interval: int = 0
    linear_num_key_heads: int = 0
    linear_num_value_heads: int = 0
    linear_key_head_dim: int = 0
    linear_value_head_dim: int = 0
    linear_conv_kernel_dim: int = 0
    attn_output_gate: bool = False
    partial_rotary_factor: float = 1.0
    mrope_section: tuple[int, ...] = ()
    mrope_interleaved: bool = False
    attn_logit_softcapping: float | None = None
    final_logit_softcapping: float | None = None
    sliding_window: int = 0
    sliding_window_pattern: int = 0
    query_pre_attn_scalar: float | None = None
    hidden_activation: str = "silu"
    architectures: tuple[str, ...] = ()
    text_model_type: str = ""
    vision_config: dict[str, Any] | None = None
    image_token_id: int | None = None
    video_token_id: int | None = None
    vision_start_token_id: int | None = None
    vision_end_token_id: int | None = None

    @classmethod
    def from_hf_dict(cls, cfg: dict[str, Any], max_layers: int | None = None) -> LlmConfig:
        tc = resolve_text_config(cfg)
        model_type, text_model_type = resolve_model_types(cfg)
        hidden = int(tc["hidden_size"])
        n_heads = int(tc["num_attention_heads"])
        raw_n_kv = tc.get("num_key_value_heads")
        n_kv = int(raw_n_kv) if raw_n_kv is not None else n_heads
        raw_head_dim = tc.get("head_dim")
        head_dim = int(raw_head_dim) if raw_head_dim is not None else hidden // n_heads
        n_layers = int(tc["num_hidden_layers"])
        slice_layers = False
        if max_layers is not None and max_layers > 0:
            clamped = min(n_layers, int(max_layers))
            slice_layers = clamped != n_layers
            n_layers = clamped
        raw_eos = tc.get("eos_token_id", 2)
        if isinstance(raw_eos, (list, tuple)):
            eos_ids = tuple(int(x) for x in raw_eos)
        elif raw_eos is None:
            eos_ids = (2,)
        else:
            eos_ids = (int(raw_eos),)
        raw_bos = tc.get("bos_token_id")
        bos_id = int(raw_bos) if raw_bos is not None else None
        raw_rs = tc.get("rope_scaling")
        raw_rp = tc.get("rope_parameters")
        rope_flat, rope_main, rope_local = _rope_parameters_parts(raw_rp)
        if isinstance(raw_rs, dict):
            rope_scaling = dict(raw_rs)
        elif rope_flat:
            rope_scaling = dict(rope_flat)
        elif rope_main or rope_local:
            rope_scaling = _nested_rope_scaling(rope_main, rope_local)
        else:
            rope_scaling = None
        rope_theta = tc.get("rope_theta")
        if rope_theta is None:
            rope_theta = rope_flat.get("rope_theta")
        if rope_theta is None:
            rope_theta = rope_main.get("rope_theta")
        raw_rope_local = tc.get("rope_local_base_freq")
        if raw_rope_local is None:
            raw_rope_local = rope_flat.get("rope_local_base_freq")
        if raw_rope_local is None:
            raw_rope_local = rope_main.get("rope_local_base_freq")
        if raw_rope_local is None:
            raw_rope_local = rope_local.get("rope_theta")
        partial_rotary = tc.get("partial_rotary_factor")
        if partial_rotary is None:
            partial_rotary = rope_flat.get("partial_rotary_factor")
        if partial_rotary is None:
            partial_rotary = rope_main.get("partial_rotary_factor")
        if partial_rotary is None:
            partial_rotary = 1.0
        raw_mrope = tc.get("mrope_section")
        if raw_mrope is None:
            raw_mrope = rope_flat.get("mrope_section")
        if raw_mrope is None:
            raw_mrope = rope_main.get("mrope_section")
        mrope_section = (
            tuple(int(x) for x in raw_mrope)
            if isinstance(raw_mrope, (list, tuple))
            else ()
        )
        raw_mrope_interleaved = tc.get("mrope_interleaved")
        if raw_mrope_interleaved is None:
            raw_mrope_interleaved = rope_flat.get("mrope_interleaved")
        if raw_mrope_interleaved is None:
            raw_mrope_interleaved = rope_main.get("mrope_interleaved")
        raw_layer_types = tc.get("layer_types")
        layer_types = (
            tuple(str(x) for x in raw_layer_types)
            if isinstance(raw_layer_types, (list, tuple))
            else ()
        )
        if slice_layers and layer_types:
            layer_types = layer_types[:n_layers]
        raw_arch = tc.get("architectures")
        architectures = (
            tuple(str(x) for x in raw_arch)
            if isinstance(raw_arch, (list, tuple))
            else ()
        )
        raw_vision = tc.get("vision_config")
        vision_config = dict(raw_vision) if isinstance(raw_vision, dict) else None
        hidden_activation = tc.get("hidden_activation")
        if hidden_activation is None:
            hidden_activation = tc.get("hidden_act", "silu")
        return cls(
            model_type=model_type,
            hidden_size=hidden,
            intermediate_size=int(tc["intermediate_size"]),
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=head_dim,
            vocab_size=int(tc["vocab_size"]),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-5)),
            rope_theta=float(rope_theta) if rope_theta is not None else 10000.0,
            max_position_embeddings=int(tc.get("max_position_embeddings", 4096)),
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", False)),
            bos_token_id=bos_id,
            eos_token_ids=eos_ids,
            rope_scaling=rope_scaling,
            rope_local_base_freq=_opt_float(raw_rope_local),
            layer_types=layer_types,
            full_attention_interval=_int_or_zero(tc.get("full_attention_interval")),
            linear_num_key_heads=_int_or_zero(tc.get("linear_num_key_heads")),
            linear_num_value_heads=_int_or_zero(tc.get("linear_num_value_heads")),
            linear_key_head_dim=_int_or_zero(tc.get("linear_key_head_dim")),
            linear_value_head_dim=_int_or_zero(tc.get("linear_value_head_dim")),
            linear_conv_kernel_dim=_int_or_zero(tc.get("linear_conv_kernel_dim")),
            attn_output_gate=bool(tc.get("attn_output_gate", False)),
            partial_rotary_factor=float(partial_rotary),
            mrope_section=mrope_section,
            mrope_interleaved=bool(raw_mrope_interleaved) if raw_mrope_interleaved is not None else False,
            attn_logit_softcapping=_opt_float(tc.get("attn_logit_softcapping")),
            final_logit_softcapping=_opt_float(tc.get("final_logit_softcapping")),
            sliding_window=_int_or_zero(tc.get("sliding_window")),
            sliding_window_pattern=_int_or_zero(tc.get("sliding_window_pattern")),
            query_pre_attn_scalar=_opt_float(tc.get("query_pre_attn_scalar")),
            hidden_activation=str(hidden_activation or "silu"),
            architectures=architectures,
            text_model_type=text_model_type,
            vision_config=vision_config,
            image_token_id=(
                int(tc["image_token_id"]) if tc.get("image_token_id") is not None else None
            ),
            video_token_id=(
                int(tc["video_token_id"]) if tc.get("video_token_id") is not None else None
            ),
            vision_start_token_id=(
                int(tc["vision_start_token_id"]) if tc.get("vision_start_token_id") is not None else None
            ),
            vision_end_token_id=(
                int(tc["vision_end_token_id"]) if tc.get("vision_end_token_id") is not None else None
            ),
        )


@dataclass(frozen=True)
class ModelCapabilities:
    """Architecture/capability summary derived from an HF config or `LlmConfig`.

    Phase 2 owns tokenizer chat-template capabilities (e.g. `/thinking` or
    `/effort`); this dataclass intentionally covers only model architecture,
    state layout, and multimodal/vision metadata.
    """
    architecture: str
    model_type: str
    text_model_type: str
    is_hybrid_linear_attention: bool
    state_layout: str
    supports_image: bool
    supports_video: bool
    has_vision_tower: bool
    sliding_window: int
    sliding_window_pattern: int
    attn_logit_softcapping: float | None
    final_logit_softcapping: float | None
    query_pre_attn_scalar: float | None
    num_full_attention_layers: int
    num_linear_attention_layers: int
    vision_hidden_size: int = 0
    vision_depth: int = 0
    vision_patch_size: int = 0
    vision_out_hidden_size: int = 0
    vision_num_heads: int = 0
    image_token_id: int | None = None
    video_token_id: int | None = None
    vision_start_token_id: int | None = None
    vision_end_token_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)


def detect_model_capabilities(config: LlmConfig | dict[str, Any]) -> ModelCapabilities:
    """Summarize architecture/state/multimodal capabilities from a config or `LlmConfig`."""
    cfg = config if isinstance(config, LlmConfig) else LlmConfig.from_hf_dict(config)
    if cfg.layer_types:
        layer_types = cfg.layer_types
    elif cfg.full_attention_interval > 0 and cfg.num_hidden_layers > 0:
        interval = int(cfg.full_attention_interval)
        layer_types = tuple(
            "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(int(cfg.num_hidden_layers))
        )
    else:
        layer_types = ("full_attention",) * int(cfg.num_hidden_layers)
    linear_layers = sum(
        1 for t in layer_types if t == "linear_attention" or t.startswith("linear")
    )
    full_layers = sum(1 for t in layer_types if "full_attention" in t)
    is_hybrid = linear_layers > 0
    vision = cfg.vision_config or {}
    has_vision_tower = bool(vision)
    return ModelCapabilities(
        architecture=cfg.architectures[0] if cfg.architectures else cfg.model_type,
        model_type=cfg.model_type,
        text_model_type=cfg.text_model_type or cfg.model_type,
        is_hybrid_linear_attention=is_hybrid,
        state_layout=STATE_LAYOUT_HYBRID_GDN if is_hybrid else STATE_LAYOUT_KV_ONLY,
        supports_image=has_vision_tower or cfg.image_token_id is not None,
        supports_video=cfg.video_token_id is not None,
        has_vision_tower=has_vision_tower,
        sliding_window=cfg.sliding_window,
        sliding_window_pattern=cfg.sliding_window_pattern,
        attn_logit_softcapping=cfg.attn_logit_softcapping,
        final_logit_softcapping=cfg.final_logit_softcapping,
        query_pre_attn_scalar=cfg.query_pre_attn_scalar,
        num_full_attention_layers=full_layers,
        num_linear_attention_layers=linear_layers,
        vision_hidden_size=_int_or_zero(vision.get("hidden_size")),
        vision_depth=_int_or_zero(vision.get("depth", vision.get("num_hidden_layers"))),
        vision_patch_size=_int_or_zero(vision.get("patch_size")),
        vision_out_hidden_size=_int_or_zero(vision.get("out_hidden_size")),
        vision_num_heads=_int_or_zero(vision.get("num_heads", vision.get("num_attention_heads"))),
        image_token_id=cfg.image_token_id,
        video_token_id=cfg.video_token_id,
        vision_start_token_id=cfg.vision_start_token_id,
        vision_end_token_id=cfg.vision_end_token_id,
    )


def download_hub_file(url: str, dst: Path, optional: bool = False) -> bool:
    """Download one file atomically with progress reporting for >10 MB artifacts."""
    if dst.is_file() and dst.stat().st_size > 0:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "LiteNPU-LLM-Exporter/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length", "0") or "0")
            done = 0
            last_pct = -10
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total > 10_000_000:
                    pct = int((done * 100) // total)
                    if pct >= last_pct + 20:
                        print(
                            f"  [download] {dst.name}: {pct}% ({done / 1e6:.1f}/{total / 1e6:.1f} MB)",
                            flush=True,
                        )
                        last_pct = pct
        tmp.replace(dst)
        return True
    except urllib.error.HTTPError as exc:
        if tmp.exists():
            tmp.unlink()
        if optional and exc.code in (404, 403):
            return False
        raise


# --------------------------------------------------------------------------- #
# W4A8 Asymmetric Group Quantization & Pure-HW Island Compilation             #
# --------------------------------------------------------------------------- #

def quantize_w4_group_asym(
    w_nk: np.ndarray, block_size: int = 32
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Asymmetric per-group UINT4 quantization (`zp in [0..15]`) for `MatMulNBits`."""
    n_dim, k_dim = w_nk.shape
    if k_dim % block_size != 0:
        raise ValueError(f"Weight K={k_dim} must be divisible by block_size={block_size}.")
    n_blocks = k_dim // block_size
    w_grp = w_nk.reshape(n_dim, n_blocks, block_size).astype(np.float32)
    w_min = np.min(w_grp, axis=2)
    w_max = np.max(w_grp, axis=2)
    span = np.maximum(w_max - w_min, 1e-6)
    scales = (span / 15.0).astype(np.float32)
    zp = np.clip(np.round(-w_min / scales), 0.0, 15.0).astype(np.uint8)
    q = np.clip(np.round(w_grp / scales[:, :, None]) + zp[:, :, None], 0.0, 15.0).astype(np.uint8)
    pairs = q.reshape(n_dim, k_dim // 2, 2)
    packed = (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).astype(np.uint8)
    return (
        packed.reshape(n_dim, n_blocks, block_size // 2),
        scales.reshape(n_dim * n_blocks),
        zp.reshape(n_dim * n_blocks),
    )


def pack_ort_u4_zero_points(zp: np.ndarray, n_dim: int, n_blocks: int) -> np.ndarray:
    """Pack unpacked uint8 zero-points into 4-bit nibble pairs for ORT CPU `MatMulNBits`."""
    zp_2d = zp.reshape(n_dim, n_blocks).astype(np.uint8)
    if n_blocks % 2 != 0:
        zp_2d = np.pad(zp_2d, ((0, 0), (0, 1)), constant_values=0)
    return np.ascontiguousarray((zp_2d[:, 0::2] | (zp_2d[:, 1::2] << 4)).astype(np.uint8))


def dequant_w4_group_asym(
    b_pack: np.ndarray, scales: np.ndarray, zp: np.ndarray, n_dim: int, k_dim: int, block_size: int = 32
) -> np.ndarray:
    """Dequantize packed UINT4 per-group weights back to float32 `[N, K]`."""
    n_blocks = k_dim // block_size
    raw = b_pack.reshape(n_dim, k_dim // 2)
    lo = (raw & 0x0F).astype(np.float32)
    hi = ((raw >> 4) & 0x0F).astype(np.float32)
    q = np.stack([lo, hi], axis=2).reshape(n_dim, n_blocks, block_size)
    sc = scales.reshape(n_dim, n_blocks, 1)
    zv = zp.reshape(n_dim, n_blocks, 1).astype(np.float32)
    return ((q - zv) * sc).reshape(n_dim, k_dim)


# --------------------------------------------------------------------------- #
# Vectorized W4 Group-Size Validation, Quantization & Calibration (L2.6/RW3.3)#
# --------------------------------------------------------------------------- #

SUPPORTED_W4_SCHEMES: tuple[str, ...] = ("asym", "sym")
SUPPORTED_W4_CALIB_MODES: tuple[str, ...] = ("auto", "minmax", "mse", "awq_mse")


def validate_w4_block_size(
    block_size: int,
    hw_cfg: HardwareConfig | None = None,
    *,
    k_dim: int | None = None,
    label: str | None = None,
) -> int:
    """Validate W4A8 group `block_size` against `LOWBIT_GROUP_SIZES`, `hw_cfg.tile_k`, and `K`."""
    if isinstance(block_size, bool) or not isinstance(block_size, (int, np.integer)):
        raise ValueError(f"block_size must be an integer, got {block_size!r}.")
    bs = int(block_size)
    if bs <= 0 or bs not in LOWBIT_GROUP_SIZES:
        raise ValueError(
            f"Unsupported block_size={bs}; expected one of {LOWBIT_GROUP_SIZES}."
        )
    if hw_cfg is not None:
        tk = int(hw_cfg.tile_k)
        if tk <= 0 or bs < tk or (bs % tk) != 0:
            supported_for_hw = tuple(g for g in LOWBIT_GROUP_SIZES if g >= tk and (g % tk) == 0)
            raise ValueError(
                f"block_size={bs} is incompatible with hardware tile_k={tk}; "
                f"expected one of {supported_for_hw}."
            )
    if k_dim is not None:
        kd = int(k_dim)
        if kd <= 0 or (kd % bs) != 0:
            ctx_s = f" for '{label}'" if label else ""
            raise ValueError(
                f"Weight K={kd}{ctx_s} is not divisible by block_size={bs}."
            )
    return bs


def resolve_w4_calib_mode(
    calib: str,
    block_size: int,
    *,
    has_act_rms: bool = False,
) -> str:
    """Resolve `calib='auto'` into a concrete mode (`minmax` for <=32, `awq_mse`/`mse` for >=64)."""
    mode = str(calib).strip().lower()
    if mode not in SUPPORTED_W4_CALIB_MODES:
        raise ValueError(
            f"Unsupported w4_calib={calib!r}; expected one of {SUPPORTED_W4_CALIB_MODES}."
        )
    if mode == "auto":
        if int(block_size) <= 32:
            return "minmax"
        return "awq_mse" if has_act_rms else "mse"
    if mode == "awq_mse" and not has_act_rms:
        return "mse"
    return mode


def quantize_w4_group_calibrated(
    w_nk: np.ndarray,
    block_size: int = 32,
    *,
    scheme: str = "asym",
    calib: str = "auto",
    act_rms: np.ndarray | None = None,
    clip_steps: int = 10,
    clip_min_ratio: float = 0.55,
    row_chunk: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy vectorized per-group W4 quantization with MSE / AWQ-MSE clipping.

    Returns `(b_pack_u8 [N, n_blocks, block_size // 2], scales_f32 [N * n_blocks], zp_u8 [N * n_blocks])`
    compatible with ONNX `MatMulNBits` (`bits=4`) and LiteNPU hardware `UINT4` `GROUP_QUANT`.
    When `scheme='asym'` and `calib` resolves to `'minmax'` (the default for `block_size=32`),
    delegates directly to `quantize_w4_group_asym` for 100% bit-exact legacy parity.
    """
    w_arr = np.asarray(w_nk, dtype=np.float32)
    if w_arr.ndim != 2:
        raise ValueError(f"Expected 2D [N, K] weight matrix, got shape {w_arr.shape}.")
    n_dim, k_dim = int(w_arr.shape[0]), int(w_arr.shape[1])
    bs = validate_w4_block_size(block_size, k_dim=k_dim)
    sch = str(scheme).strip().lower()
    if sch not in SUPPORTED_W4_SCHEMES:
        raise ValueError(
            f"Unsupported w4_scheme={scheme!r}; expected one of {SUPPORTED_W4_SCHEMES}."
        )

    act_w_grp: np.ndarray | None = None
    if act_rms is not None:
        act_v = np.asarray(act_rms, dtype=np.float32).reshape(-1)
        if act_v.size != k_dim:
            raise ValueError(f"act_rms length {act_v.size} != weight K={k_dim}.")
        act_abs = np.abs(act_v)
        floor = max(float(np.mean(act_abs)) * 1e-3, 1e-6)
        act_w_grp = np.maximum(act_abs, np.float32(floor)).reshape(1, k_dim // bs, bs)

    eff_calib = resolve_w4_calib_mode(calib, bs, has_act_rms=(act_w_grp is not None))
    if sch == "asym" and eff_calib == "minmax":
        return quantize_w4_group_asym(w_arr, block_size=bs)

    n_blocks = k_dim // bs
    if eff_calib == "minmax":
        # Symmetric UINT4 (`zp = 8`, effective signed range `[-7..+7]` around zero).
        w_grp = w_arr.reshape(n_dim, n_blocks, bs)
        amax = np.max(np.abs(w_grp), axis=2)
        scales = np.maximum(amax / np.float32(7.0), np.float32(1e-6)).astype(np.float32)
        q = np.clip(
            np.round(w_grp / scales[:, :, None]) + np.float32(8.0), 0.0, 15.0
        ).astype(np.uint8)
        pairs = q.reshape(n_dim, k_dim // 2, 2)
        packed = (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).astype(np.uint8)
        zp = np.full((n_dim * n_blocks,), 8, dtype=np.uint8)
        return packed.reshape(n_dim, n_blocks, bs // 2), scales.reshape(-1), zp

    # Vectorized MSE / activation-weighted MSE clipping grid search over bounded row chunks.
    n_steps = max(2, int(clip_steps))
    min_r = float(clip_min_ratio)
    if not (0.2 <= min_r < 1.0):
        raise ValueError(f"clip_min_ratio must be in [0.2, 1.0), got {clip_min_ratio!r}.")
    # Start at r=1.0 so ties strictly preserve the unclipped baseline.
    ratios = np.linspace(1.0, min_r, num=n_steps, dtype=np.float32)
    chunk_n = max(1, int(row_chunk))

    out_packed = np.empty((n_dim, n_blocks, bs // 2), dtype=np.uint8)
    out_scales = np.empty((n_dim, n_blocks), dtype=np.float32)
    out_zp = np.empty((n_dim, n_blocks), dtype=np.uint8)
    use_act_w = (eff_calib == "awq_mse") and (act_w_grp is not None)

    for r0 in range(0, n_dim, chunk_n):
        r1 = min(n_dim, r0 + chunk_n)
        rows = r1 - r0
        w_c = w_arr[r0:r1].reshape(rows, n_blocks, bs)
        best_err = np.full((rows, n_blocks), np.inf, dtype=np.float32)
        best_sc = np.empty((rows, n_blocks), dtype=np.float32)
        best_zp = np.empty((rows, n_blocks), dtype=np.uint8)
        best_q = np.empty((rows, n_blocks, bs), dtype=np.uint8)

        if sch == "asym":
            w_min = np.min(w_c, axis=2)
            w_max = np.max(w_c, axis=2)
            mid = np.float32(0.5) * (w_max + w_min)
            half = np.float32(0.5) * (w_max - w_min)
            for ratio in ratios:
                # Keep 0.0 inside [lo, hi] so UINT4 affine (q - zp) * s with zp in [0..15]
                # represents the full clipped dynamic range without one-sided saturation.
                lo = np.minimum(mid - ratio * half, np.float32(0.0))
                hi = np.maximum(mid + ratio * half, np.float32(0.0))
                span = np.maximum(hi - lo, np.float32(1e-6))
                sc = (span / np.float32(15.0)).astype(np.float32)
                zp_f = np.clip(np.round(-lo / sc), 0.0, 15.0).astype(np.float32)
                q_f = np.clip(np.round(w_c / sc[:, :, None]) + zp_f[:, :, None], 0.0, 15.0)
                diff = w_c - (q_f - zp_f[:, :, None]) * sc[:, :, None]
                if use_act_w:
                    assert act_w_grp is not None
                    diff = diff * act_w_grp
                err = np.mean(diff * diff, axis=2)
                better = err < best_err
                if np.any(better):
                    best_err = np.where(better, err, best_err)
                    best_sc = np.where(better, sc, best_sc)
                    best_zp = np.where(better, zp_f.astype(np.uint8), best_zp)
                    best_q = np.where(better[:, :, None], q_f.astype(np.uint8), best_q)
        else:
            amax = np.max(np.abs(w_c), axis=2)
            for ratio in ratios:
                sc = np.maximum((ratio * amax) / np.float32(7.0), np.float32(1e-6)).astype(np.float32)
                q_f = np.clip(np.round(w_c / sc[:, :, None]) + np.float32(8.0), 0.0, 15.0)
                diff = w_c - (q_f - np.float32(8.0)) * sc[:, :, None]
                if use_act_w:
                    assert act_w_grp is not None
                    diff = diff * act_w_grp
                err = np.mean(diff * diff, axis=2)
                better = err < best_err
                if np.any(better):
                    best_err = np.where(better, err, best_err)
                    best_sc = np.where(better, sc, best_sc)
                    best_q = np.where(better[:, :, None], q_f.astype(np.uint8), best_q)
            best_zp.fill(np.uint8(8))

        pairs = best_q.reshape(rows, k_dim // 2, 2)
        out_packed[r0:r1] = (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).reshape(rows, n_blocks, bs // 2)
        out_scales[r0:r1] = best_sc
        out_zp[r0:r1] = best_zp

    return out_packed, out_scales.reshape(-1), out_zp.reshape(-1)


def evaluate_w4_quant_accuracy(
    w_ref_nk: np.ndarray,
    b_pack: np.ndarray,
    scales: np.ndarray,
    zp: np.ndarray,
    block_size: int,
    *,
    x_samples: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute vectorized weight (and optional activation-output) cosine similarity & rel-RMSE."""
    w_ref = np.asarray(w_ref_nk, dtype=np.float32)
    n_dim, k_dim = int(w_ref.shape[0]), int(w_ref.shape[1])
    w_hat = dequant_w4_group_asym(b_pack, scales, zp, n_dim, k_dim, int(block_size))
    r64 = w_ref.astype(np.float64, copy=False).reshape(-1)
    h64 = w_hat.astype(np.float64, copy=False).reshape(-1)
    rn = float(np.linalg.norm(r64))
    hn = float(np.linalg.norm(h64))
    diff_n = float(np.linalg.norm(r64 - h64))
    out: dict[str, float] = {
        "weight_cos_sim": float(np.dot(r64, h64) / (rn * hn + 1e-12)),
        "weight_rel_rmse": float(diff_n / (rn + 1e-12)),
    }
    if x_samples is not None:
        x32 = np.asarray(x_samples, dtype=np.float32).reshape(-1, k_dim)
        y_ref = (x32 @ w_ref.T).astype(np.float64).reshape(-1)
        y_hat = (x32 @ w_hat.T).astype(np.float64).reshape(-1)
        yrn = float(np.linalg.norm(y_ref))
        yhn = float(np.linalg.norm(y_hat))
        out["output_cos_sim"] = float(np.dot(y_ref, y_hat) / (yrn * yhn + 1e-12))
        out["output_rel_rmse"] = float(np.linalg.norm(y_ref - y_hat) / (yrn + 1e-12))
    return out


def summarize_w4_accuracy_records(
    records: Sequence[dict[str, float]],
    *,
    block_size: int,
    scheme: str,
    calib_requested: str,
    calib_effective: str,
) -> dict[str, Any]:
    """Aggregate per-projection W4 quantization accuracy metrics for manifest reporting."""
    summary: dict[str, Any] = {
        "block_size": int(block_size),
        "scheme": str(scheme),
        "calib_requested": str(calib_requested),
        "calib_effective": str(calib_effective),
        "quantized_projections": len(records),
    }
    if records:
        w_cos = [float(r["weight_cos_sim"]) for r in records]
        w_rmse = [float(r["weight_rel_rmse"]) for r in records]
        summary["min_weight_cos_sim"] = round(min(w_cos), 6)
        summary["mean_weight_cos_sim"] = round(sum(w_cos) / len(w_cos), 6)
        summary["max_weight_rel_rmse"] = round(max(w_rmse), 6)
        summary["mean_weight_rel_rmse"] = round(sum(w_rmse) / len(w_rmse), 6)
    return summary


def unit_output_scale(arr: np.ndarray) -> float:
    """Calibrate symmetric INT8 output scale for unit-normalized linear output."""
    abs_v = np.abs(arr.astype(np.float32)).reshape(-1)
    if abs_v.size == 0:
        return 1e-3
    p9995 = float(np.percentile(abs_v, 99.95))
    vmax = float(np.max(abs_v))
    clip_v = min(vmax, max(p9995 * 1.15, vmax * 0.85))
    return max(clip_v / 127.0, 1e-6)


def assert_pure_hw_package(res: pb.V6CompileResult, label: str) -> dict[str, int]:
    """Assert 100% HW_ACCELERATED compilation and extract compact v6 package stats."""
    non_hw = [s for s in res.plan.steps if int(s.kind) != int(ps.StepKind.COMPUTE_HW)]
    if non_hw:
        raise RuntimeError(
            f"Compiled island '{label}' contains {len(non_hw)} non-HW step(s); "
            f"expected 100% HW_ACCELERATED."
        )
    # Fixed v6 ABI buffer slots: slot[1]=WEIGHTS, slot[2]=EPILOGUE (see spec/plan_contract.json).
    w_bytes = int(res.plan.buffers[1].size) if len(res.plan.buffers) > 1 else 0
    e_bytes = int(res.plan.buffers[2].size) if len(res.plan.buffers) > 2 else 0
    onchip_meta = (res.metadata or {}).get("onchip_staging") or {}
    staged_roots = onchip_meta.get("staged_roots") or ()
    return {
        "steps": len(res.plan.steps),
        "templates": int(res.stats.template_count),
        "relocs": int(res.stats.reloc_count),
        "pkg_bytes": len(res.pkg_bytes),
        "vram_1x_bytes": w_bytes + e_bytes,
        "onchip_staging_steps": int(onchip_meta.get("staging_step_count", 0)),
        "onchip_staged_tensors": int(len(staged_roots)),
        "onchip_arena_used_bytes": int(onchip_meta.get("total_onchip_bytes", 0)),
    }


def compile_island_worker(
    args: (
        tuple[bytes, HardwareConfig, str, str]
        | tuple[bytes, HardwareConfig, str, str, str, str]
    ),
) -> dict[str, int]:
    """Process-pool worker compiling one ONNX island into a validated v6 `.pkg.bin`."""
    if len(args) == 4:
        onnx_bytes, hw_cfg, out_path_str, label = args
        norm_onchip = pp.parse_onchip_io_staging_mode("off")
        norm_tb = pp.parse_internal_tile_blocked_mode("auto")
    elif len(args) == 6:
        onnx_bytes, hw_cfg, out_path_str, label, raw_onchip, raw_tb = args
        norm_onchip = pp.parse_onchip_io_staging_mode(raw_onchip)
        norm_tb = pp.parse_internal_tile_blocked_mode(raw_tb)
    else:
        raise ValueError(
            f"compile_island_worker expected 4-tuple or 6-tuple args, got length {len(args)}."
        )
    model = onnx.load_from_string(onnx_bytes)
    res = pb.compile_onnx_to_v6_package(
        model,
        hw_config=hw_cfg,
        output_pkg_path=out_path_str,
        onchip_io_staging=norm_onchip,
        internal_tile_blocked=norm_tb,
    )
    return assert_pure_hw_package(res, label)


def load_hf_tokenizer(tokenizer_json: Path | str) -> Any:
    """Load a HuggingFace Rust `tokenizer.json` with a clear dependency error message."""
    try:
        from tokenizers import Tokenizer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Missing Python dependency 'tokenizers'; install via 'pip install tokenizers'."
        ) from exc

    tok = Tokenizer.from_file(str(tokenizer_json))
    if hasattr(tok, "compile") and not hasattr(tok, "encode"):
        tok = tok.compile()
    return tok


def encode_hf_ids(
    tok: Any,
    text: str,
    *,
    add_special_tokens: bool = True,
) -> list[int]:
    """Encode text with a HF tokenizer, optionally suppressing post-processor special tokens.

    Manual chat-template formatters emit complete template-native prompts
    (including any BOS/role markers). Encoding those with
    `add_special_tokens=False` avoids a tokenizer post-processor duplicating
    BOS (e.g. DeepSeek's TemplateProcessing) on first-turn/delta/replay text.
    """
    if add_special_tokens:
        return [int(x) for x in tok.encode(text).ids]
    try:
        enc = tok.encode(text, add_special_tokens=False)
    except TypeError:
        enc = tok.encode(text)
    return [int(x) for x in enc.ids]


def make_llm_policy_signal_model() -> onnx.ModelProto:
    """Build a minimal in-memory ONNX LLM signal stub for `resolve_parallel_profile()` `auto_rules`."""
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("MatMulNBits", ["x", "w", "s"], ["y"], domain="com.microsoft")],
        "llm_policy_signal",
        [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 1]),
            helper.make_tensor_value_info("past_key_values.0.key", TensorProto.FLOAT, [1, 1, 0, 1]),
        ],
        [
            helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, 1]),
            helper.make_tensor_value_info("present.0.key", TensorProto.FLOAT, [1, 1, 1, 1]),
        ],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)])


def validate_relative_pkg_path(rel_path: str) -> str:
    """Validate that a `.pkg.bin` path attribute/manifest entry is strictly relative."""
    if not isinstance(rel_path, str):
        raise ValueError(f"Package path must be str, got {type(rel_path).__name__}.")
    text = rel_path.strip()
    if not text:
        raise ValueError("Package path must not be empty.")
    if text.startswith("/") or "\\" in text or (len(text) >= 2 and text[1] == ":"):
        raise ValueError(f"Package path must be relative (zero absolute paths): {rel_path!r}")
    if any(part == ".." for part in Path(text).parts):
        raise ValueError(f"Package path must not contain '..' traversal: {rel_path!r}")
    return text


def parse_prefill_m_tiers(
    raw: str | Sequence[int] | None,
    *,
    allow_more_tiers: bool = False,
) -> tuple[int, ...] | None:
    """Parse & validate opt-in `--prefill-m-tiers` (strictly sorted positive unique ints).

    Base decode `M=1` is always exported as `litenpu_pkg_path`; if `1` is supplied
    as the first entry (e.g. `1,8,16,32`), it is normalized away from the returned
    prefill-only tier tuple `(8, 16, 32)` while still counting toward the total
    tier cap (`total_tiers = 1 + len(prefill_tiers)`).

    Default cap enforces `total_tiers <= 4` (e.g. `{1, 8, 16, 32}`) unless
    `allow_more_tiers=True` (still hard-capped at `HARD_MAX_M_TIERS = 8`).
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            raise ValueError("prefill_m_tiers must not be empty.")
        vals: list[int] = []
        for tok in (t.strip() for t in stripped.split(",")):
            if not tok:
                raise ValueError(f"Empty tier entry in prefill_m_tiers={raw!r}.")
            try:
                vals.append(int(tok, 10))
            except ValueError as exc:
                raise ValueError(
                    f"Invalid integer {tok!r} in prefill_m_tiers={raw!r}."
                ) from exc
    else:
        if isinstance(raw, (bytes, bytearray)):
            raise ValueError("prefill_m_tiers must be a comma-separated string or sequence of ints.")
        vals = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
                raise ValueError(f"Invalid tier entry {item!r}; expected positive int.")
            vals.append(int(item))
        if not vals:
            raise ValueError("prefill_m_tiers must not be empty.")

    for v in vals:
        if v <= 0:
            raise ValueError(f"prefill_m_tiers entries must be positive ints, got {vals!r}.")
    for a, b in zip(vals, vals[1:]):
        if a >= b:
            raise ValueError(
                f"prefill_m_tiers must be strictly sorted unique ascending ints, got {vals!r}."
            )

    prefill_only = tuple(v for v in vals if v > 1)
    if not prefill_only:
        raise ValueError(
            "prefill_m_tiers must include at least one prefill tier M >= 2 "
            "(use --prefill-m 1 for decode-only export)."
        )

    total_tiers = 1 + len(prefill_only)  # Decode M=1 + prefill tiers M >= 2.
    if total_tiers > HARD_MAX_M_TIERS:
        raise ValueError(
            f"Requested {total_tiers} total M-tiers ({(1, *prefill_only)}) exceeds hard limit "
            f"{HARD_MAX_M_TIERS}."
        )
    if not allow_more_tiers and total_tiers > DEFAULT_MAX_M_TIERS:
        raise ValueError(
            f"Requested {total_tiers} total M-tiers ({(1, *prefill_only)}) exceeds default cap "
            f"<= {DEFAULT_MAX_M_TIERS} tiers (e.g. 8,16,32 -> {{1, 8, 16, 32}}); "
            f"pass --allow-more-tiers to override (up to {HARD_MAX_M_TIERS})."
        )
    return prefill_only


def build_llm_island_subgraph_attrs(
    shard_files: Sequence[tuple[str, str]],
    shard_bindings: Sequence[Sequence[ShardOutputBinding]],
    *,
    strip_batch_enable: bool = True,
    batch_split_max_chunk: int = MAX_BATCH_SUBMIT_ITEMS_HARD_LIMIT,
    prefill_m_tiers: Sequence[int] | None = None,
    shard_tier_files: Sequence[Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Build canonical `LiteNPUSubgraph` node attributes for a 1-shard or N-shard W4A8 island."""
    tiers_list: list[int] | None = None
    norm_shard_tiers: list[list[str]] | None = None
    if prefill_m_tiers is not None:
        tiers_list = [int(m) for m in prefill_m_tiers]
        if not tiers_list or any(m < 2 for m in tiers_list):
            raise ValueError(f"prefill_m_tiers must be non-empty ints >= 2, got {tiers_list!r}.")
        for a, b in zip(tiers_list, tiers_list[1:]):
            if a >= b:
                raise ValueError(f"prefill_m_tiers must be strictly ascending, got {tiers_list!r}.")
        if shard_tier_files is None or len(shard_tier_files) != len(shard_files):
            raise ValueError(
                "shard_tier_files must match shard_files length when prefill_m_tiers is set."
            )
        norm_shard_tiers = []
        for s_i, t_files in enumerate(shard_tier_files):
            if len(t_files) != len(tiers_list):
                raise ValueError(
                    f"shard {s_i} tier path count {len(t_files)} != len(prefill_m_tiers) {len(tiers_list)}."
                )
            norm_shard_tiers.append([validate_relative_pkg_path(str(p)) for p in t_files])

    if len(shard_files) == 1:
        m1_file, mp_file = shard_files[0]
        attrs: dict[str, Any] = {
            "fallback_policy": "disabled",
            "litenpu_pkg_path": validate_relative_pkg_path(str(m1_file)) if tiers_list is not None else str(m1_file),
            "strip_batch_enable": 1 if strip_batch_enable else 0,
            "batch_split_max_chunk": int(batch_split_max_chunk),
        }
        if mp_file:
            attrs["litenpu_pkg_prefill_path"] = (
                validate_relative_pkg_path(str(mp_file)) if tiers_list is not None else str(mp_file)
            )
        if tiers_list is not None and norm_shard_tiers is not None:
            attrs["prefill_m_tiers"] = list(tiers_list)
            attrs["litenpu_pkg_tier_paths"] = list(norm_shard_tiers[0])
            for t_i, t_path in enumerate(norm_shard_tiers[0]):
                attrs[f"litenpu_pkg_tier_{t_i}_path"] = t_path
        return attrs

    attrs = {"fallback_policy": "disabled"}
    for s_i, (m1_file, mp_file) in enumerate(shard_files):
        attrs[f"shard_{s_i}_pkg_path"] = (
            validate_relative_pkg_path(str(m1_file)) if tiers_list is not None else str(m1_file)
        )
        if mp_file:
            attrs[f"shard_{s_i}_prefill_path"] = (
                validate_relative_pkg_path(str(mp_file)) if tiers_list is not None else str(mp_file)
            )
    attrs.update(
        encode_sharded_subgraph_attrs(
            PARALLEL_MODE_TENSOR_SHARD,
            [[0] for _ in shard_files],
            shard_bindings,
            batch_split_enable=False,
            batch_split_max_chunk=int(batch_split_max_chunk),
            strip_batch_enable=strip_batch_enable,
        )
    )
    if tiers_list is not None and norm_shard_tiers is not None:
        attrs["prefill_m_tiers"] = list(tiers_list)
        for s_i, t_paths in enumerate(norm_shard_tiers):
            attrs[f"shard_{s_i}_tier_paths"] = list(t_paths)
            for t_i, t_path in enumerate(t_paths):
                attrs[f"shard_{s_i}_tier_{t_i}_path"] = t_path
    return attrs


def _w4_island_limits(tile_n: int) -> tuple[int, int]:
    """Return `(max_shard_tiles, max_shard_out_channels)` for v6 W4A8 linear islands.

    v6 OpRecord stores `in_c`/`out_c`/`n_padded` as uint16, each package step caps its
    templates at `LP_MAX_TEMPLATE_BYTES` (64B/template), and plan header limits cap
    per-package templates/relocs. One output tile corresponds to one 64B template and
    4 relocations, so a shard may hold at most
    `min(65535 // tile_n, LP_MAX_TEMPLATE_BYTES // 64, LP_MAX_TEMPLATES, LP_MAX_RELOCS // 4)`
    tiles without splitting one projection into multiple ONNX output steps.
    """
    tn = max(1, int(tile_n))
    max_step_tiles = max(1, int(ps.LP_MAX_TEMPLATE_BYTES) // int(ps.LP_HW_TILE_DESC_BYTES))
    max_tiles = min(int(ps.LP_MAX_TEMPLATES), max(1, int(ps.LP_MAX_RELOCS) // 4))
    max_chunks = max(1, min(0xFFFF // tn, int(max_step_tiles), int(max_tiles)))
    return max_chunks, max_chunks * tn


def _w4_island_min_shards(
    projections: Sequence[W4ProjectionSpec],
    *,
    tile_n: int,
) -> int:
    """Minimum tensor-shard count so every shard fits v6 u16 out_c + template/reloc limits."""
    if not projections:
        return 1
    tn = max(1, int(tile_n))
    max_chunks, _ = _w4_island_limits(tn)
    total_chunks = sum(max(1, (int(p[4]) + tn - 1) // tn) for p in projections)
    return max(1, (total_chunks + max_chunks - 1) // max_chunks)


def compile_planned_w4_islands_batch(
    islands: Sequence[tuple[str, str, int, list[W4ProjectionSpec]]],
    *,
    pkgs_dir: Path,
    hw_cfg: HardwareConfig,
    par_prof: Any,
    prefill_m: int,
    pool: Any = None,
    prefill_m_tiers: str | Sequence[int] | None = None,
    allow_more_tiers: bool = False,
    onchip_io_staging: str = "force_m1",
    internal_tile_blocked: str = "auto",
) -> list[dict[str, Any]]:
    """Plan shards, compile `{M=1, M=prefill_m}` (or multi-M tier) v6 packages, and assemble attrs/manifests.

    Each entry in `islands` is `(island_key, file_stem, in_dim, projs_packed)`.
    Shared by both `export_llm_litenpu.py` and `rewrite_onnx_llm_litenpu.py`.
    """
    norm_onchip = pp.parse_onchip_io_staging_mode(onchip_io_staging)
    norm_tb = pp.parse_internal_tile_blocked_mode(internal_tile_blocked)
    resolved_tiers = parse_prefill_m_tiers(prefill_m_tiers, allow_more_tiers=allow_more_tiers)
    shard_target = par_prof.tensor_shard_max_shards if par_prof.tensor_shard_enabled else 1
    max_shards = min(
        MAX_PARALLEL_SHARDS_HARD_LIMIT,
        max(1, int(getattr(par_prof, "max_parallel_shards", MAX_PARALLEL_SHARDS_HARD_LIMIT))),
    )
    strip_batch_enable = bool(par_prof.row_strip_enabled and par_prof.row_strip_batch_across_cores)

    raw_jobs: list[tuple[bytes, HardwareConfig, str, str, str, str]] = []
    planned: list[
        tuple[str, list[tuple[str, str, list[str], list[ShardOutputBinding], int, list[int]]]]
    ] = []
    for island_key, file_stem, in_d, projs_packed in islands:
        min_shards = _w4_island_min_shards(projs_packed, tile_n=hw_cfg.tile_n)
        eff_num_shards = max(1, int(shard_target), int(min_shards))
        if eff_num_shards > max_shards:
            raise ValueError(
                f"Island '{island_key}' requires at least {min_shards} tensor shards to satisfy "
                f"v6 u16 out_c / per-step template limits (tile_n={hw_cfg.tile_n}), but "
                f"max_parallel_shards={max_shards}."
            )
        shard_specs = plan_llm_w4_island_shards(
            projs_packed,
            tile_n=hw_cfg.tile_n,
            num_shards=eff_num_shards,
            min_out_channels=par_prof.tensor_shard_min_out_channels,
            min_macs=par_prof.tensor_shard_min_macs,
            prefer_sibling_split=par_prof.tensor_shard_prefer_sibling_split,
            min_required_shards=min_shards,
        )
        shard_entries: list[tuple[str, str, list[str], list[ShardOutputBinding], int, list[int]]] = []
        if len(shard_specs) == 1:
            m1_file = f"{file_stem}_m1.pkg.bin"
            m1_idx = len(raw_jobs)
            m1_onnx = build_prepacked_w4_island_onnx(1, in_d, shard_specs[0][0], graph_name=f"{file_stem}_m1")
            raw_jobs.append(
                (m1_onnx.SerializeToString(), hw_cfg, str(pkgs_dir / m1_file), m1_file, norm_onchip, norm_tb)
            )
            tier_files: list[str] = []
            mgt1_indices: list[int] = []
            if resolved_tiers is not None:
                for m_val in resolved_tiers:
                    t_file = f"{file_stem}_m{m_val}.pkg.bin"
                    t_onnx = build_prepacked_w4_island_onnx(
                        m_val, in_d, shard_specs[0][0], graph_name=f"{file_stem}_m{m_val}"
                    )
                    mgt1_indices.append(len(raw_jobs))
                    raw_jobs.append(
                        (t_onnx.SerializeToString(), hw_cfg, str(pkgs_dir / t_file), t_file, norm_onchip, norm_tb)
                    )
                    tier_files.append(t_file)
                mp_file = tier_files[-1]
            else:
                mp_file = f"{file_stem}_m{prefill_m}.pkg.bin" if prefill_m > 1 else ""
                if prefill_m > 1:
                    mp_onnx = build_prepacked_w4_island_onnx(
                        prefill_m, in_d, shard_specs[0][0], graph_name=f"{file_stem}_m{prefill_m}"
                    )
                    mgt1_indices.append(len(raw_jobs))
                    raw_jobs.append(
                        (mp_onnx.SerializeToString(), hw_cfg, str(pkgs_dir / mp_file), mp_file, norm_onchip, norm_tb)
                    )
            shard_entries.append((m1_file, mp_file, tier_files, shard_specs[0][1], m1_idx, mgt1_indices))
        else:
            for s_i, (s_projs, s_binds) in enumerate(shard_specs):
                m1_file = f"{file_stem}_s{s_i}_m1.pkg.bin"
                m1_idx = len(raw_jobs)
                m1_onnx = build_prepacked_w4_island_onnx(
                    1, in_d, s_projs, graph_name=f"{file_stem}_s{s_i}_m1"
                )
                raw_jobs.append(
                    (m1_onnx.SerializeToString(), hw_cfg, str(pkgs_dir / m1_file), m1_file, norm_onchip, norm_tb)
                )
                tier_files = []
                mgt1_indices = []
                if resolved_tiers is not None:
                    for m_val in resolved_tiers:
                        t_file = f"{file_stem}_s{s_i}_m{m_val}.pkg.bin"
                        t_onnx = build_prepacked_w4_island_onnx(
                            m_val, in_d, s_projs, graph_name=f"{file_stem}_s{s_i}_m{m_val}"
                        )
                        mgt1_indices.append(len(raw_jobs))
                        raw_jobs.append(
                            (t_onnx.SerializeToString(), hw_cfg, str(pkgs_dir / t_file), t_file, norm_onchip, norm_tb)
                        )
                        tier_files.append(t_file)
                    mp_file = tier_files[-1]
                else:
                    mp_file = f"{file_stem}_s{s_i}_m{prefill_m}.pkg.bin" if prefill_m > 1 else ""
                    if prefill_m > 1:
                        mp_onnx = build_prepacked_w4_island_onnx(
                            prefill_m, in_d, s_projs, graph_name=f"{file_stem}_s{s_i}_m{prefill_m}"
                        )
                        mgt1_indices.append(len(raw_jobs))
                        raw_jobs.append(
                            (mp_onnx.SerializeToString(), hw_cfg, str(pkgs_dir / mp_file), mp_file, norm_onchip, norm_tb)
                        )
                shard_entries.append((m1_file, mp_file, tier_files, s_binds, m1_idx, mgt1_indices))
        planned.append((island_key, shard_entries))

    if pool is not None:
        futs = [pool.submit(compile_island_worker, j) for j in raw_jobs]
        res_list = [f.result() for f in futs]
    else:
        res_list = [compile_island_worker(j) for j in raw_jobs]

    compiled_out: list[dict[str, Any]] = []
    for island_key, shard_entries in planned:
        shard_files = [(m1_f, mp_f) for m1_f, mp_f, _tf, _b, _idx, _pidxs in shard_entries]
        shard_binds = [s_b for _m1, _mp, _tf, s_b, _idx, _pidxs in shard_entries]
        shard_tier_files = (
            [t_f for _m1, _mp, t_f, _b, _idx, _pidxs in shard_entries]
            if resolved_tiers is not None
            else None
        )
        attrs = build_llm_island_subgraph_attrs(
            shard_files,
            shard_binds,
            strip_batch_enable=strip_batch_enable,
            batch_split_max_chunk=int(par_prof.batch_split_max_chunk),
            prefill_m_tiers=resolved_tiers,
            shard_tier_files=shard_tier_files,
        )
        isl_staged_m1_pkgs = 0
        isl_staged_mgt1_pkgs = 0
        isl_max_onchip_bytes = 0
        for _m1_f, _mp_f, _tf, _b, m1_idx, mgt1_indices in shard_entries:
            st_m1 = res_list[m1_idx]
            if int(st_m1.get("onchip_staged_tensors", 0)) > 0:
                isl_staged_m1_pkgs += 1
            isl_max_onchip_bytes = max(
                isl_max_onchip_bytes, int(st_m1.get("onchip_arena_used_bytes", 0))
            )
            for p_idx in mgt1_indices:
                st_p = res_list[p_idx]
                if int(st_p.get("onchip_staged_tensors", 0)) > 0:
                    isl_staged_mgt1_pkgs += 1
                isl_max_onchip_bytes = max(
                    isl_max_onchip_bytes, int(st_p.get("onchip_arena_used_bytes", 0))
                )

        if len(shard_entries) == 1:
            m1_file, mp_file, tier_files, _binds, m1_idx, _mgt1_indices = shard_entries[0]
            st_m1 = res_list[m1_idx]
            entry_out: dict[str, Any] = {
                "key": island_key,
                "attrs": attrs,
                "m1_file": m1_file,
                "prefill_file": mp_file,
                "m1_stats": st_m1,
                "shards_manifest": None,
                "num_shards": 1,
                "vram_1x_bytes": int(st_m1["vram_1x_bytes"]),
                "steps": int(st_m1["steps"]),
                "onchip_io_staging": norm_onchip,
                "internal_tile_blocked": norm_tb,
                "onchip_staged_pkg_count": int(isl_staged_m1_pkgs + isl_staged_mgt1_pkgs),
                "onchip_staged_m1_pkg_count": int(isl_staged_m1_pkgs),
                "onchip_staged_mgt1_pkg_count": int(isl_staged_mgt1_pkgs),
                "max_onchip_arena_used_bytes": int(isl_max_onchip_bytes),
            }
            if resolved_tiers is not None:
                entry_out["prefill_m_tiers"] = list(resolved_tiers)
                entry_out["tier_files"] = list(tier_files)
            compiled_out.append(entry_out)
        else:
            shards_manifest: list[dict[str, Any]] = []
            isl_vram = 0
            isl_steps = 0
            isl_m1_staging_steps = 0
            isl_m1_staged_tensors = 0
            isl_m1_max_onchip_bytes = 0
            for s_i, (m1_file, mp_file, tier_files, s_binds, m1_idx, _mgt1_indices) in enumerate(shard_entries):
                st_m1 = res_list[m1_idx]
                isl_vram += int(st_m1["vram_1x_bytes"])
                isl_steps += int(st_m1["steps"])
                isl_m1_staging_steps += int(st_m1.get("onchip_staging_steps", 0))
                isl_m1_staged_tensors += int(st_m1.get("onchip_staged_tensors", 0))
                isl_m1_max_onchip_bytes = max(
                    isl_m1_max_onchip_bytes, int(st_m1.get("onchip_arena_used_bytes", 0))
                )
                shard_rec: dict[str, Any] = {
                    "shard": s_i,
                    "m1_pkg": m1_file,
                    "prefill_pkg": mp_file,
                    "out_bindings": [
                        {
                            "node_out_idx": b.node_out_idx,
                            "map_mode": b.map_mode,
                            "axis": b.axis,
                            "slice_offset": b.slice_offset,
                            "slice_extent": b.slice_extent,
                        }
                        for b in s_binds
                    ],
                    "m1_stats": st_m1,
                }
                if resolved_tiers is not None:
                    shard_rec["tier_pkg_paths"] = list(tier_files)
                shards_manifest.append(shard_rec)
            entry_out = {
                "key": island_key,
                "attrs": attrs,
                "m1_file": "",
                "prefill_file": "",
                "m1_stats": {
                    "steps": isl_steps,
                    "vram_1x_bytes": isl_vram,
                    "onchip_staging_steps": isl_m1_staging_steps,
                    "onchip_staged_tensors": isl_m1_staged_tensors,
                    "onchip_arena_used_bytes": isl_m1_max_onchip_bytes,
                },
                "shards_manifest": shards_manifest,
                "num_shards": len(shard_entries),
                "vram_1x_bytes": isl_vram,
                "steps": isl_steps,
                "onchip_io_staging": norm_onchip,
                "internal_tile_blocked": norm_tb,
                "onchip_staged_pkg_count": int(isl_staged_m1_pkgs + isl_staged_mgt1_pkgs),
                "onchip_staged_m1_pkg_count": int(isl_staged_m1_pkgs),
                "onchip_staged_mgt1_pkg_count": int(isl_staged_mgt1_pkgs),
                "max_onchip_arena_used_bytes": int(isl_max_onchip_bytes),
            }
            if resolved_tiers is not None:
                entry_out["prefill_m_tiers"] = list(resolved_tiers)
            compiled_out.append(entry_out)
    return compiled_out


# --------------------------------------------------------------------------- #
# A4.1a: Default-Off Adapter-Local Per-Island Wrapper Fusion Pass             #
# --------------------------------------------------------------------------- #

def _node_int_attr(node: onnx.NodeProto, name: str, default: int = 0) -> int:
    for a in node.attribute:
        if a.name == name:
            return int(a.i)
    return int(default)


def _node_ints_attr(node: onnx.NodeProto, name: str) -> list[int] | None:
    for a in node.attribute:
        if a.name == name:
            return [int(v) for v in a.ints]
    return None


def _node_has_attr(node: onnx.NodeProto, name: str) -> bool:
    return any(a.name == name for a in node.attribute)


def _load_const_tensor(
    name: str,
    init_map: Mapping[str, onnx.TensorProto],
    const_node_map: Mapping[str, tuple[int, onnx.NodeProto]],
    base_dir: Path | None,
) -> tuple[np.ndarray, int] | None:
    """Load a constant ONNX initializer or `Constant` node output as `(ndarray, elem_type)`."""
    from onnx import TensorProto, external_data_helper, numpy_helper

    tp = init_map.get(name)
    if tp is not None:
        cp = onnx.TensorProto()
        cp.CopyFrom(tp)
        if cp.data_location == TensorProto.EXTERNAL:
            if base_dir is None:
                return None
            external_data_helper.load_external_data_for_tensor(cp, str(base_dir))
        if cp.data_type == TensorProto.BFLOAT16:
            return None
        return np.asarray(numpy_helper.to_array(cp)), int(cp.data_type)

    c_entry = const_node_map.get(name)
    if c_entry is not None:
        _c_idx, c_nd = c_entry
        for a in c_nd.attribute:
            if a.name == "value" and a.type == onnx.AttributeProto.TENSOR:
                if a.t.data_type == TensorProto.BFLOAT16:
                    return None
                return np.asarray(numpy_helper.to_array(a.t)), int(a.t.data_type)
            if a.name == "value_float" and a.type == onnx.AttributeProto.FLOAT:
                return np.asarray(float(a.f), dtype=np.float32), int(TensorProto.FLOAT)
            if a.name == "value_int" and a.type == onnx.AttributeProto.INT:
                return np.asarray(int(a.i), dtype=np.int64), int(TensorProto.INT64)
            if a.name == "value_ints" and a.type == onnx.AttributeProto.INTS:
                return np.asarray([int(v) for v in a.ints], dtype=np.int64), int(TensorProto.INT64)
    return None


def _const_scalar_f32(
    name: str,
    init_map: Mapping[str, onnx.TensorProto],
    const_node_map: Mapping[str, tuple[int, onnx.NodeProto]],
    base_dir: Path | None,
) -> float | None:
    """Return finite FP32 scalar value if `name` is a 1-element `FLOAT` constant."""
    from onnx import TensorProto

    loaded = _load_const_tensor(name, init_map, const_node_map, base_dir)
    if loaded is None:
        return None
    arr, dt = loaded
    if dt != int(TensorProto.FLOAT) or arr.size != 1:
        return None
    val = float(arr.reshape(-1)[0])
    if not np.isfinite(val):
        return None
    return val


def _const_bias_1d(
    name: str,
    init_map: Mapping[str, onnx.TensorProto],
    const_node_map: Mapping[str, tuple[int, onnx.NodeProto]],
    base_dir: Path | None,
    *,
    allowed_dtypes: tuple[int, ...],
) -> tuple[np.ndarray, int] | None:
    """Return contiguous 1D finite bias array `(arr_1d, elem_type)` for constant 1D/scalar bias."""
    loaded = _load_const_tensor(name, init_map, const_node_map, base_dir)
    if loaded is None:
        return None
    arr, dt = loaded
    if dt not in allowed_dtypes or arr.size == 0:
        return None
    # Accept scalar (), 1D (N,), or singleton-prefixed broadcastable (1, ..., 1, N).
    if arr.ndim > 1 and not all(int(d) == 1 for d in arr.shape[:-1]):
        return None
    if not bool(np.isfinite(arr.astype(np.float32)).all()):
        return None
    return np.ascontiguousarray(arr.reshape(-1)), dt


def _is_reduce_max_last_axis(
    node: onnx.NodeProto,
    init_map: Mapping[str, onnx.TensorProto],
    const_node_map: Mapping[str, tuple[int, onnx.NodeProto]],
    base_dir: Path | None,
) -> bool:
    """Check whether `node` is `ReduceMax(..., axes=[-1], keepdims=1)` (opset <18 or >=18)."""
    if node.op_type != "ReduceMax" or len(node.input) not in (1, 2):
        return False
    if _node_int_attr(node, "keepdims", 1) == 0:
        return False
    if len(node.input) == 1:
        axes = _node_ints_attr(node, "axes")
        return axes == [-1]
    loaded = _load_const_tensor(node.input[1], init_map, const_node_map, base_dir)
    if loaded is None:
        return False
    arr, _dt = loaded
    return arr.size == 1 and int(arr.reshape(-1)[0]) == -1


def fuse_litenpu_island_wrappers(
    model_proto: onnx.ModelProto,
    *,
    base_dir: Path | None = None,
    tensor_elem_types: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Fuse safe, bit-exact per-island wrapper ops into `LiteNPUSubgraph` G-04 attributes.

    Strictly opt-in (only invoked when `--enable-wrapper-fusion` is active).
    Fuses ONLY safe adapter-local wrappers directly surrounding single-input
    `com.litenpu::LiteNPUSubgraph` nodes:
      * Dynamic per-token absmax unit-norm (`[Cast(FP16->FP32)] -> Abs ->
        ReduceMax(axes=-1, keepdims=1) -> Add(eps) -> Div`) paired with
        per-output `Mul(alpha)` + optional constant 1D `Add(bias)` + optional
        `Cast(FP32->FP16)`.
      * Static scalar/cast/bias wrappers (`[Cast(FP16->FP32)] -> [Mul(scalar)]
        -> [Add(const_bias)]` and per-output `[Mul(scalar)] -> [Add(const_bias)]
        -> [Cast(FP32->FP16)] -> [Add(const_bias)]`).

    NEVER touches FFN/SwiGLU (`Sigmoid`/`Silu`/dynamic `Mul`), residual dynamic
    `Add`, non-scalar `Mul` (e.g. RMSNorm weights), BF16/integer casts, multi-
    consumer intermediate tensors, or graph I/O names/types.
    """
    from onnx import TensorProto, helper, numpy_helper

    graph = model_proto.graph
    init_map: dict[str, onnx.TensorProto] = {t.name: t for t in graph.initializer}
    const_node_map: dict[str, tuple[int, onnx.NodeProto]] = {}
    prod_map: dict[str, tuple[int, onnx.NodeProto]] = {}
    cons_map: dict[str, list[tuple[int, onnx.NodeProto]]] = {}

    for idx, nd in enumerate(graph.node):
        for o in nd.output:
            if o:
                prod_map[o] = (idx, nd)
                if nd.op_type == "Constant":
                    const_node_map[o] = (idx, nd)
        for inp in nd.input:
            if inp:
                cons_map.setdefault(inp, []).append((idx, nd))

    graph_out_names = {o.name for o in graph.output if o.name}

    elem_types: dict[str, int] = {}
    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        if vi.name and vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type:
            elem_types[vi.name] = int(vi.type.tensor_type.elem_type)
    for t in graph.initializer:
        if t.name and t.data_type:
            elem_types.setdefault(t.name, int(t.data_type))
    for nd in graph.node:
        if nd.op_type == "Cast" and nd.output and nd.output[0]:
            to_dt = _node_int_attr(nd, "to", 0)
            if to_dt:
                elem_types.setdefault(nd.output[0], to_dt)
    if tensor_elem_types is not None:
        for k, v in tensor_elem_types.items():
            elem_types[str(k)] = int(v)

    def _single_consumer(t_name: str, expected_idx: int) -> bool:
        if not t_name or t_name in graph_out_names:
            return False
        cs = cons_map.get(t_name, ())
        return len(cs) == 1 and cs[0][0] == expected_idx

    stats: dict[str, int] = {
        "fused_islands": 0,
        "removed_nodes": 0,
        "fused_in_casts": 0,
        "fused_in_norms": 0,
        "fused_in_scales": 0,
        "fused_in_biases": 0,
        "fused_out_denorms": 0,
        "fused_out_scales": 0,
        "fused_out_biases": 0,
        "fused_out_casts": 0,
    }

    removed_node_indices: set[int] = set()
    removed_const_inputs: set[str] = set()
    fused_output_vi_updates: dict[str, tuple[str, int]] = {}  # new_out_name -> (old_yu_name, elem_type)

    def _match_output_post_ops(
        cur_t: str,
        local_removed: list[int],
        local_consts: list[str],
    ) -> tuple[str, int, int, str | None, np.ndarray | None]:
        """Match optional `[Add(bias_f32)] -> [Cast(FP16)]` or `[Cast(FP16)] -> [Add(bias_f16)]`."""
        out_cast = WRAPPER_CAST_NONE
        bias_order = WRAPPER_BIAS_ORDER_NONE
        bias_name: str | None = None
        bias_arr: np.ndarray | None = None

        def _next_single(t_name: str) -> tuple[int, onnx.NodeProto] | None:
            if not t_name or t_name in graph_out_names:
                return None
            cs = cons_map.get(t_name, ())
            if len(cs) != 1:
                return None
            c_idx, c_nd = cs[0]
            if c_idx in removed_node_indices or c_idx in local_removed:
                return None
            return c_idx, c_nd

        # Check Add(f32 bias) before Cast.
        nxt = _next_single(cur_t)
        if nxt is not None and nxt[1].op_type == "Add" and len(nxt[1].input) == 2 and nxt[1].output:
            a_idx, a_nd = nxt
            other = a_nd.input[1] if a_nd.input[0] == cur_t else a_nd.input[0]
            b_res = _const_bias_1d(
                other, init_map, const_node_map, base_dir, allowed_dtypes=(int(TensorProto.FLOAT),)
            )
            if b_res is not None:
                bias_arr = b_res[0]
                bias_name = other
                bias_order = WRAPPER_BIAS_ORDER_BEFORE_CAST
                local_removed.append(a_idx)
                local_consts.append(other)
                cur_t = a_nd.output[0]

        # Check Cast(FP32 -> FP16).
        nxt = _next_single(cur_t)
        if nxt is not None and nxt[1].op_type == "Cast" and len(nxt[1].input) == 1 and nxt[1].output:
            c_idx, c_nd = nxt
            to_dt = _node_int_attr(c_nd, "to", 0)
            if to_dt in WRAPPER_SUPPORTED_CAST_DTYPES:
                out_cast = to_dt
                local_removed.append(c_idx)
                cur_t = c_nd.output[0]

        # If Cast(FP16) matched and no bias yet, check Add(fp16 bias) after Cast.
        if out_cast != WRAPPER_CAST_NONE and bias_order == WRAPPER_BIAS_ORDER_NONE:
            nxt = _next_single(cur_t)
            if nxt is not None and nxt[1].op_type == "Add" and len(nxt[1].input) == 2 and nxt[1].output:
                a_idx, a_nd = nxt
                other = a_nd.input[1] if a_nd.input[0] == cur_t else a_nd.input[0]
                b_res = _const_bias_1d(
                    other, init_map, const_node_map, base_dir, allowed_dtypes=(out_cast,)
                )
                if b_res is not None:
                    bias_arr = b_res[0]
                    bias_name = other
                    bias_order = WRAPPER_BIAS_ORDER_AFTER_CAST
                    local_removed.append(a_idx)
                    local_consts.append(other)
                    cur_t = a_nd.output[0]

        return cur_t, out_cast, bias_order, bias_name, bias_arr

    for npu_idx, npu_nd in enumerate(graph.node):
        if (
            npu_nd.domain != LITENPU_CUSTOM_OP_DOMAIN
            or npu_nd.op_type != LITENPU_CUSTOM_OP_NAME
            or len(npu_nd.input) != 1
            or len(npu_nd.output) < 1
            or _node_has_attr(npu_nd, "wrapper_fusion_version")
        ):
            continue

        num_outs = len(npu_nd.output)
        local_removed: list[int] = []
        local_consts: list[str] = []

        new_in_name = npu_nd.input[0]
        new_out_names = list(npu_nd.output)

        in_cast = WRAPPER_CAST_NONE
        in_norm_mode = WRAPPER_NORM_NONE
        in_norm_eps: float | None = None
        in_scale: float | None = None
        in_bias_name: str | None = None
        in_bias_arr: np.ndarray | None = None

        out_denorm_mode = WRAPPER_DENORM_NONE
        out_scales: list[float | None] = [None] * num_outs
        out_casts: list[int] = [WRAPPER_CAST_NONE] * num_outs
        out_bias_orders: list[int] = [WRAPPER_BIAS_ORDER_NONE] * num_outs
        out_bias_names: list[str | None] = [None] * num_outs
        out_bias_arrs: list[np.ndarray | None] = [None] * num_outs

        # ------------------------------------------------------------------ #
        # Pattern 1: Dynamic per-token absmax unit-norm + per-output alpha   #
        # ------------------------------------------------------------------ #
        matched_dyn_norm = False
        u_name = npu_nd.input[0]
        div_prod = prod_map.get(u_name)
        if (
            div_prod is not None
            and div_prod[1].op_type == "Div"
            and len(div_prod[1].input) == 2
            and div_prod[0] not in removed_node_indices
            and _single_consumer(u_name, npu_idx)
        ):
            div_idx, div_nd = div_prod
            x_f32_cand, alpha_cand = div_nd.input[0], div_nd.input[1]
            add_prod = prod_map.get(alpha_cand)
            if (
                add_prod is not None
                and add_prod[1].op_type == "Add"
                and len(add_prod[1].input) == 2
                and add_prod[0] not in removed_node_indices
                and alpha_cand not in graph_out_names
            ):
                add_idx, add_nd = add_prod
                eps_val: float | None = None
                rmax_cand: str | None = None
                eps_name: str | None = None
                for i_a, i_b in ((0, 1), (1, 0)):
                    ev = _const_scalar_f32(add_nd.input[i_b], init_map, const_node_map, base_dir)
                    if ev is not None and ev > 0.0:
                        eps_val = ev
                        rmax_cand = add_nd.input[i_a]
                        eps_name = add_nd.input[i_b]
                        break
                rmax_prod = prod_map.get(rmax_cand) if rmax_cand else None
                if (
                    eps_val is not None
                    and rmax_cand is not None
                    and eps_name is not None
                    and rmax_prod is not None
                    and rmax_prod[0] not in removed_node_indices
                    and _single_consumer(rmax_cand, add_idx)
                    and _is_reduce_max_last_axis(rmax_prod[1], init_map, const_node_map, base_dir)
                ):
                    rmax_idx, rmax_nd = rmax_prod
                    abs_cand = rmax_nd.input[0]
                    abs_prod = prod_map.get(abs_cand)
                    if (
                        abs_prod is not None
                        and abs_prod[1].op_type == "Abs"
                        and len(abs_prod[1].input) == 1
                        and abs_prod[1].input[0] == x_f32_cand
                        and abs_prod[0] not in removed_node_indices
                        and _single_consumer(abs_cand, rmax_idx)
                    ):
                        abs_idx, _abs_nd = abs_prod
                        # Verify every NPU output is exclusively consumed by Mul(yu_j, alpha_cand)
                        # and alpha_cand has zero external consumers.
                        out_mul_nodes: list[tuple[int, onnx.NodeProto]] = []
                        all_outs_ok = True
                        for yu_j in npu_nd.output:
                            if yu_j in graph_out_names:
                                all_outs_ok = False
                                break
                            cs = cons_map.get(yu_j, ())
                            if len(cs) != 1:
                                all_outs_ok = False
                                break
                            m_idx, m_nd = cs[0]
                            if (
                                m_idx in removed_node_indices
                                or m_nd.op_type != "Mul"
                                or len(m_nd.input) != 2
                                or not m_nd.output
                                or set(m_nd.input) != {yu_j, alpha_cand}
                            ):
                                all_outs_ok = False
                                break
                            out_mul_nodes.append((m_idx, m_nd))
                        alpha_cons = cons_map.get(alpha_cand, ())
                        expected_alpha_cons = {div_idx, *(m_idx for m_idx, _ in out_mul_nodes)}
                        if (
                            all_outs_ok
                            and len(alpha_cons) == len(expected_alpha_cons)
                            and {c_idx for c_idx, _ in alpha_cons} == expected_alpha_cons
                        ):
                            matched_dyn_norm = True
                            in_norm_mode = WRAPPER_NORM_PER_TOKEN_ABSMAX
                            in_norm_eps = eps_val
                            out_denorm_mode = WRAPPER_DENORM_PER_TOKEN_ALPHA
                            local_removed.extend([abs_idx, rmax_idx, add_idx, div_idx])
                            local_consts.append(eps_name)
                            if len(rmax_nd.input) == 2:
                                local_consts.append(rmax_nd.input[1])

                            # Optional preceding Cast(FP16 -> FP32) feeding only Abs & Div.
                            new_in_name = x_f32_cand
                            cast_prod = prod_map.get(x_f32_cand)
                            if (
                                cast_prod is not None
                                and cast_prod[1].op_type == "Cast"
                                and len(cast_prod[1].input) == 1
                                and cast_prod[0] not in removed_node_indices
                                and x_f32_cand not in graph_out_names
                                and _node_int_attr(cast_prod[1], "to", 0) == int(TensorProto.FLOAT)
                            ):
                                x_src = cast_prod[1].input[0]
                                x_f32_cons = cons_map.get(x_f32_cand, ())
                                if (
                                    elem_types.get(x_src) in WRAPPER_SUPPORTED_CAST_DTYPES
                                    and len(x_f32_cons) == 2
                                    and {c_idx for c_idx, _ in x_f32_cons} == {abs_idx, div_idx}
                                ):
                                    in_cast = int(elem_types[x_src])
                                    new_in_name = x_src
                                    local_removed.append(cast_prod[0])

                            # Match each output's Mul(alpha) + optional Add(bias) / Cast(FP16).
                            for j, (m_idx, m_nd) in enumerate(out_mul_nodes):
                                local_removed.append(m_idx)
                                fin_t, oc, bo, bn, ba = _match_output_post_ops(
                                    m_nd.output[0], local_removed, local_consts
                                )
                                new_out_names[j] = fin_t
                                out_casts[j] = oc
                                out_bias_orders[j] = bo
                                out_bias_names[j] = bn
                                out_bias_arrs[j] = ba

        # ------------------------------------------------------------------ #
        # Pattern 2: Static scalar / cast / bias wrappers                    #
        # ------------------------------------------------------------------ #
        if not matched_dyn_norm:
            # Walk backward on input: [Add(bias_f32)] <- [Mul(scalar_f32)] <- [Cast(FP16->FP32)].
            cur_in = npu_nd.input[0]
            downstream_idx = npu_idx

            # 2a. Optional input Add(const 1D/scalar FP32 bias).
            p_add = prod_map.get(cur_in)
            if (
                p_add is not None
                and p_add[1].op_type == "Add"
                and len(p_add[1].input) == 2
                and p_add[0] not in removed_node_indices
                and _single_consumer(cur_in, downstream_idx)
            ):
                for i_x, i_b in ((0, 1), (1, 0)):
                    b_res = _const_bias_1d(
                        p_add[1].input[i_b],
                        init_map,
                        const_node_map,
                        base_dir,
                        allowed_dtypes=(int(TensorProto.FLOAT),),
                    )
                    if b_res is not None and p_add[1].input[i_x] not in init_map:
                        in_bias_arr = b_res[0]
                        in_bias_name = p_add[1].input[i_b]
                        local_removed.append(p_add[0])
                        local_consts.append(in_bias_name)
                        cur_in = p_add[1].input[i_x]
                        downstream_idx = p_add[0]
                        break

            # 2b. Optional input Mul(const scalar FP32 scale).
            p_mul = prod_map.get(cur_in)
            if (
                p_mul is not None
                and p_mul[1].op_type == "Mul"
                and len(p_mul[1].input) == 2
                and p_mul[0] not in removed_node_indices
                and _single_consumer(cur_in, downstream_idx)
            ):
                for i_x, i_s in ((0, 1), (1, 0)):
                    sv = _const_scalar_f32(p_mul[1].input[i_s], init_map, const_node_map, base_dir)
                    if sv is not None and p_mul[1].input[i_x] not in init_map:
                        in_scale = sv
                        local_removed.append(p_mul[0])
                        local_consts.append(p_mul[1].input[i_s])
                        cur_in = p_mul[1].input[i_x]
                        downstream_idx = p_mul[0]
                        break

            # 2c. Optional input Cast(FP16 -> FP32).
            p_cast = prod_map.get(cur_in)
            if (
                p_cast is not None
                and p_cast[1].op_type == "Cast"
                and len(p_cast[1].input) == 1
                and p_cast[0] not in removed_node_indices
                and _single_consumer(cur_in, downstream_idx)
                and _node_int_attr(p_cast[1], "to", 0) == int(TensorProto.FLOAT)
            ):
                x_src = p_cast[1].input[0]
                if elem_types.get(x_src) in WRAPPER_SUPPORTED_CAST_DTYPES:
                    in_cast = int(elem_types[x_src])
                    local_removed.append(p_cast[0])
                    cur_in = x_src

            new_in_name = cur_in

            # Walk forward on each output: [Mul(scalar_f32)] -> [Add(bias)] / [Cast(FP16)].
            for j, yu_j in enumerate(npu_nd.output):
                cur_out = yu_j
                if cur_out not in graph_out_names:
                    cs = cons_map.get(cur_out, ())
                    if len(cs) == 1:
                        m_idx, m_nd = cs[0]
                        if (
                            m_idx not in removed_node_indices
                            and m_idx not in local_removed
                            and m_nd.op_type == "Mul"
                            and len(m_nd.input) == 2
                            and m_nd.output
                        ):
                            other = m_nd.input[1] if m_nd.input[0] == cur_out else m_nd.input[0]
                            sv = _const_scalar_f32(other, init_map, const_node_map, base_dir)
                            if sv is not None:
                                out_scales[j] = sv
                                local_removed.append(m_idx)
                                local_consts.append(other)
                                cur_out = m_nd.output[0]

                fin_t, oc, bo, bn, ba = _match_output_post_ops(cur_out, local_removed, local_consts)
                new_out_names[j] = fin_t
                out_casts[j] = oc
                out_bias_orders[j] = bo
                out_bias_names[j] = bn
                out_bias_arrs[j] = ba

        if not local_removed:
            continue

        # Rewire node I/O and emit frozen G-04 wrapper attributes.
        old_outs = list(npu_nd.output)
        npu_nd.input[0] = new_in_name
        for j, fin_t in enumerate(new_out_names):
            npu_nd.output[j] = fin_t
            if fin_t != old_outs[j] and fin_t not in graph_out_names:
                out_dt = out_casts[j] if out_casts[j] != WRAPPER_CAST_NONE else int(TensorProto.FLOAT)
                fused_output_vi_updates[fin_t] = (old_outs[j], out_dt)

        w_attrs: list[onnx.AttributeProto] = [
            helper.make_attribute("wrapper_fusion_version", int(WRAPPER_FUSION_VERSION)),
            helper.make_attribute("wrapper_in_cast", int(in_cast)),
        ]
        if in_norm_mode != WRAPPER_NORM_NONE:
            assert in_norm_eps is not None
            w_attrs.append(helper.make_attribute("wrapper_in_norm_mode", int(in_norm_mode)))
            w_attrs.append(helper.make_attribute("wrapper_in_norm_eps", float(in_norm_eps)))
            w_attrs.append(helper.make_attribute("wrapper_out_denorm_mode", int(out_denorm_mode)))
        if in_scale is not None:
            w_attrs.append(helper.make_attribute("wrapper_in_scale", float(in_scale)))
        if in_bias_name is not None and in_bias_arr is not None:
            w_attrs.append(helper.make_attribute("wrapper_in_bias_init", str(in_bias_name)))
            w_attrs.append(
                helper.make_attribute(
                    "wrapper_in_bias_tensor",
                    numpy_helper.from_array(in_bias_arr, name=str(in_bias_name)),
                )
            )

        if any(s is not None for s in out_scales):
            eff_scales = [1.0 if s is None else float(s) for s in out_scales]
            if len(eff_scales) == 1 or all(s == eff_scales[0] for s in eff_scales):
                w_attrs.append(helper.make_attribute("wrapper_out_scale", float(eff_scales[0])))
            w_attrs.append(helper.make_attribute("wrapper_out_scales", eff_scales))

        uniform_out_cast = out_casts[0] if all(c == out_casts[0] for c in out_casts) else WRAPPER_CAST_MIXED
        w_attrs.append(helper.make_attribute("wrapper_out_cast", int(uniform_out_cast)))
        if any(c != WRAPPER_CAST_NONE for c in out_casts):
            w_attrs.append(helper.make_attribute("wrapper_out_casts", [int(c) for c in out_casts]))

        if any(o != WRAPPER_BIAS_ORDER_NONE for o in out_bias_orders):
            w_attrs.append(helper.make_attribute("wrapper_out_bias_order", [int(o) for o in out_bias_orders]))
            if out_bias_orders[0] != WRAPPER_BIAS_ORDER_NONE and out_bias_names[0] is not None:
                w_attrs.append(helper.make_attribute("wrapper_out_bias_init", str(out_bias_names[0])))
            for j in range(num_outs):
                if out_bias_orders[j] != WRAPPER_BIAS_ORDER_NONE:
                    assert out_bias_names[j] is not None and out_bias_arrs[j] is not None
                    w_attrs.append(
                        helper.make_attribute(f"wrapper_out_bias_{j}_init", str(out_bias_names[j]))
                    )
                    w_attrs.append(
                        helper.make_attribute(
                            f"wrapper_out_bias_{j}_tensor",
                            numpy_helper.from_array(out_bias_arrs[j], name=str(out_bias_names[j])),
                        )
                    )

        npu_nd.attribute.extend(w_attrs)
        removed_node_indices.update(local_removed)
        removed_const_inputs.update(local_consts)

        stats["fused_islands"] += 1
        stats["removed_nodes"] += len(local_removed)
        if in_cast != WRAPPER_CAST_NONE:
            stats["fused_in_casts"] += 1
        if in_norm_mode != WRAPPER_NORM_NONE:
            stats["fused_in_norms"] += 1
            stats["fused_out_denorms"] += num_outs
        if in_scale is not None:
            stats["fused_in_scales"] += 1
        if in_bias_name is not None:
            stats["fused_in_biases"] += 1
        stats["fused_out_scales"] += sum(1 for s in out_scales if s is not None)
        stats["fused_out_biases"] += sum(1 for o in out_bias_orders if o != WRAPPER_BIAS_ORDER_NONE)
        stats["fused_out_casts"] += sum(1 for c in out_casts if c != WRAPPER_CAST_NONE)

    if not removed_node_indices:
        return stats

    # Drop fused wrapper nodes, then drop any `Constant` nodes made dead exclusively by fusion.
    kept_nodes = [nd for idx, nd in enumerate(graph.node) if idx not in removed_node_indices]
    used_after = set(graph_out_names)
    for nd in kept_nodes:
        for inp in nd.input:
            if inp:
                used_after.add(inp)
    final_nodes: list[onnx.NodeProto] = []
    for nd in kept_nodes:
        if (
            nd.op_type == "Constant"
            and nd.output
            and all(o in removed_const_inputs and o not in used_after for o in nd.output if o)
        ):
            stats["removed_nodes"] += 1
            continue
        final_nodes.append(nd)
    graph.ClearField("node")
    graph.node.extend(final_nodes)

    # Prune ONLY initializers referenced by removed wrapper nodes that now have zero consumers.
    used_inits_after = set(graph_out_names)
    for nd in graph.node:
        for inp in nd.input:
            if inp:
                used_inits_after.add(inp)
    kept_inits = [
        t for t in graph.initializer
        if (t.name not in removed_const_inputs) or (t.name in used_inits_after)
    ]
    graph.ClearField("initializer")
    graph.initializer.extend(kept_inits)

    # Keep value_info consistent: drop removed intermediates, update fused output dtypes.
    old_vi_map = {vi.name: vi for vi in graph.value_info if vi.name}
    live_outputs = {o for nd in graph.node for o in nd.output if o}
    new_vis: list[onnx.ValueInfoProto] = []
    seen_vis: set[str] = set()
    for vi in graph.value_info:
        if vi.name in live_outputs and vi.name not in graph_out_names and vi.name not in seen_vis:
            new_vis.append(vi)
            seen_vis.add(vi.name)
    for fin_t, (old_yu, out_dt) in fused_output_vi_updates.items():
        if fin_t in seen_vis or fin_t in graph_out_names or fin_t not in live_outputs:
            continue
        src_vi = old_vi_map.get(old_yu)
        if src_vi is not None and src_vi.type.HasField("tensor_type"):
            dims_list: list[str | int] = []
            for d in src_vi.type.tensor_type.shape.dim:
                if d.dim_param:
                    dims_list.append(d.dim_param)
                elif d.dim_value > 0:
                    dims_list.append(int(d.dim_value))
                else:
                    dims_list.append(0)
            new_vis.append(helper.make_tensor_value_info(fin_t, out_dt, dims_list))
            seen_vis.add(fin_t)
    graph.ClearField("value_info")
    graph.value_info.extend(new_vis)

    return stats


def build_g04_llm_attrs_contract() -> dict[str, Any]:
    """Return the frozen G-04 Multi-M Tier & Wrapper Fusion CustomOp/Manifest contract."""
    return {
        "schema_version": G04_ATTRS_CONTRACT_VERSION,
        "contract_id": "G-04",
        "contract_name": "litenpu_llm_mtier_and_wrapper_fusion_attrs_contract",
        "status": "FROZEN",
        "applies_to_op": {
            "domain": LITENPU_CUSTOM_OP_DOMAIN,
            "op_type": LITENPU_CUSTOM_OP_NAME,
        },
        "producers": [
            "demo/app_common/llm/llm_common.py",
            "demo/app_common/llm/rewrite_onnx_llm_litenpu.py",
            "demo/app_common/llm/export_llm_litenpu.py",
        ],
        "consumers": [
            "adapters/onnxruntime/litenpu_ort_custom_op.c",
            "adapters/onnxruntime/ep_context.py",
            "spec/ep_context.json",
        ],
        "compatibility_policy": {
            "default_mode_byte_identical": True,
            "legacy_attrs_preserved": [
                "fallback_policy",
                "litenpu_pkg_path",
                "litenpu_pkg_prefill_path",
                "strip_batch_enable",
                "batch_split_max_chunk",
                "num_shards",
                "parallel_mode",
                "shard_in_offsets",
                "shard_in_indices",
                "shard_out_offsets",
                "shard_out_map",
                "shard_{s}_pkg_path",
                "shard_{s}_prefill_path",
            ],
            "legacy_manifest_fields_preserved": [
                "schema_version",
                "prefill_m",
                "lm_head_dtype",
                "islands[*].m1_pkg",
                "islands[*].prefill_pkg",
                "islands[*].shards[*].m1_pkg",
                "islands[*].shards[*].prefill_pkg",
                "layers[*].islands_m1",
                "lm_head_island.m1_pkg",
                "lm_head_island.prefill_pkg",
            ],
            "relative_paths_only": True,
            "zero_public_runtime_llm_fields": True,
            "frozen_cpu_fallback_untouched": True,
            "spec_ops_json_untouched": True,
            "deferred_scope": [
                "A4.2_FFN_SwiGLU_full_fusion",
                "L2.7_A3.3_package_family_disk_dedup",
            ],
        },
        "multi_m_tier_contract": {
            "wp": "A3.1+L2.5a / A3.2+L2.5b",
            "cli_flag": "--prefill-m-tiers",
            "cli_default": None,
            "override_flag": "--allow-more-tiers",
            "default_max_total_tiers": DEFAULT_MAX_M_TIERS,
            "hard_max_total_tiers": HARD_MAX_M_TIERS,
            "default_preset_example": [1, 8, 16, 32],
            "shared_weight_bo_contract": {
                "runtime_api": "litenpu_model_load_buffer_shared",
                "shared_v6_slots": [1, 2],
                "shared_v6_slot_names": ["WEIGHTS", "EPILOGUE"],
                "extra_weight_bo_allowed": 0,
                "vram_multiplier": 1,
                "host_rss_rule": (
                    "A3.2+L2.5b MUST load tier .pkg.bin files via read-only mmap with "
                    "copy_pkg_blob=false, refcounted mmap lifetime spanning donor+borrowers, "
                    "and lazy on-demand tier loading."
                ),
            },
            "legacy_compatibility": {
                "decode_attr": "litenpu_pkg_path (1-shard) / shard_{s}_pkg_path (N-shard) -> M=1",
                "prefill_attr": "litenpu_pkg_prefill_path (1-shard) / shard_{s}_prefill_path (N-shard) -> max(prefill_m_tiers)",
                "manifest_prefill_m": "max(prefill_m_tiers)",
            },
            "custom_op_attributes": [
                {
                    "name": "prefill_m_tiers",
                    "onnx_type": "INTS",
                    "ort_c_getter": "KernelInfoGetAttributeArray_int64",
                    "scope": "single_shard_and_multi_shard",
                    "presence": "optional_only_when_mtier_active",
                    "semantics": "Strictly ascending unique positive prefill M values >= 2 (e.g. [8, 16, 32]).",
                },
                {
                    "name": "litenpu_pkg_tier_paths",
                    "onnx_type": "STRINGS",
                    "ort_c_getter": None,
                    "ort_c_note": (
                        "Canonical ONNX/Python/EPContext relative path list matching prefill_m_tiers; "
                        "ORT C API v17-v21 lacks KernelInfoGetAttributeArray_string so C adapters read "
                        "litenpu_pkg_tier_{t}_path."
                    ),
                    "scope": "single_shard",
                    "presence": "optional_only_when_mtier_active",
                    "semantics": "Relative .pkg.bin filenames matching prefill_m_tiers (zero absolute paths).",
                },
                {
                    "name": "litenpu_pkg_tier_{t}_path",
                    "onnx_type": "STRING",
                    "ort_c_getter": "KernelInfoGetAttribute_string",
                    "scope": "single_shard",
                    "presence": "optional_only_when_mtier_active",
                    "semantics": "Indexed companion relative .pkg.bin filename for tier t in 0..len(prefill_m_tiers)-1.",
                },
                {
                    "name": "shard_{s}_tier_paths",
                    "onnx_type": "STRINGS",
                    "ort_c_getter": None,
                    "scope": "multi_shard",
                    "presence": "optional_only_when_mtier_active",
                    "semantics": "Canonical relative .pkg.bin path list for shard s matching prefill_m_tiers.",
                },
                {
                    "name": "shard_{s}_tier_{t}_path",
                    "onnx_type": "STRING",
                    "ort_c_getter": "KernelInfoGetAttribute_string",
                    "scope": "multi_shard",
                    "presence": "optional_only_when_mtier_active",
                    "semantics": "Indexed companion relative .pkg.bin filename for shard s, tier t.",
                },
            ],
            "manifest_fields": {
                "top_level": ["prefill_m_tiers"],
                "rewrite_single_shard_island": ["tier_pkg_paths"],
                "sharded_island_shard_entry": ["tier_pkg_paths"],
                "export_layer_unsharded": ["islands_tiers"],
                "export_lm_head_unsharded": ["tier_pkg_paths"],
            },
            "rejection_boundaries": [
                "Empty prefill_m_tiers or any entry <= 0",
                "Unsorted or duplicate prefill_m_tiers entries",
                "No prefill tier M >= 2 (use --prefill-m 1 for decode-only)",
                "Total tiers (1 + len(prefill_m_tiers)) > 4 without --allow-more-tiers",
                "Total tiers (1 + len(prefill_m_tiers)) > 8 even with --allow-more-tiers",
                "Mismatch between len(tier_paths) and len(prefill_m_tiers)",
                "Absolute path, drive prefix, backslash, or '..' traversal in any tier path",
                "In A3.2+L2.5b: cross-device donor, uninitialized/destroyed donor, or non-identical WEIGHTS/EPILOGUE bytes must never borrow donor BO",
            ],
        },
        "wrapper_fusion_contract": {
            "wp": "A4.1a / A4.1b",
            "cli_flag": "--enable-wrapper-fusion",
            "cli_default": False,
            "version": WRAPPER_FUSION_VERSION,
            "bit_exact_requirement": "0-ULP FP32 evaluation order across FP32/FP16/multi-output/bias boundaries",
            "supported_cast_dtypes": {
                "FLOAT16": int(onnx.TensorProto.FLOAT16),
            },
            "enum_codes": {
                "wrapper_in_norm_mode": {
                    "NONE": WRAPPER_NORM_NONE,
                    "PER_TOKEN_ABSMAX_UNIT": WRAPPER_NORM_PER_TOKEN_ABSMAX,
                },
                "wrapper_out_denorm_mode": {
                    "NONE": WRAPPER_DENORM_NONE,
                    "PER_TOKEN_ALPHA_MUL": WRAPPER_DENORM_PER_TOKEN_ALPHA,
                },
                "wrapper_cast": {
                    "MIXED": WRAPPER_CAST_MIXED,
                    "NONE": WRAPPER_CAST_NONE,
                    "FLOAT16": int(onnx.TensorProto.FLOAT16),
                },
                "wrapper_out_bias_order": {
                    "NONE": WRAPPER_BIAS_ORDER_NONE,
                    "BEFORE_CAST_F32": WRAPPER_BIAS_ORDER_BEFORE_CAST,
                    "AFTER_CAST_NATIVE": WRAPPER_BIAS_ORDER_AFTER_CAST,
                },
            },
            "custom_op_attributes": [
                {
                    "name": "wrapper_fusion_version",
                    "onnx_type": "INT",
                    "ort_c_getter": "KernelInfoGetAttribute_int64",
                    "presence": "required_when_fused",
                    "semantics": "Contract version (1). Absent when wrapper fusion is disabled or 0 ops fused on node.",
                },
                {
                    "name": "wrapper_in_cast",
                    "onnx_type": "INT",
                    "ort_c_getter": "KernelInfoGetAttribute_int64",
                    "presence": "required_when_fused",
                    "semantics": "Input source TensorProto dtype cast to FP32 before norm/scale: 0=none, 10=FLOAT16.",
                },
                {
                    "name": "wrapper_in_norm_mode",
                    "onnx_type": "INT",
                    "ort_c_getter": "KernelInfoGetAttribute_int64",
                    "presence": "optional_when_dynamic_norm_fused",
                    "semantics": "0=none/static (default if absent), 1=PER_TOKEN_ABSMAX_UNIT.",
                },
                {
                    "name": "wrapper_in_norm_eps",
                    "onnx_type": "FLOAT",
                    "ort_c_getter": "KernelInfoGetAttribute_float",
                    "presence": "required_when_in_norm_mode_1",
                    "semantics": "Positive finite FP32 epsilon added to row absmax before division (e.g. 1e-6).",
                },
                {
                    "name": "wrapper_in_scale",
                    "onnx_type": "FLOAT",
                    "ort_c_getter": "KernelInfoGetAttribute_float",
                    "presence": "optional_when_static_in_scale_fused",
                    "semantics": "Finite FP32 scalar multiplier applied to input after wrapper_in_cast.",
                },
                {
                    "name": "wrapper_in_bias_init",
                    "onnx_type": "STRING",
                    "ort_c_getter": "KernelInfoGetAttribute_string",
                    "presence": "optional_when_static_in_bias_fused",
                    "semantics": "Metadata name of fused input bias initializer (paired with wrapper_in_bias_tensor).",
                },
                {
                    "name": "wrapper_in_bias_tensor",
                    "onnx_type": "TENSOR",
                    "ort_c_getter": "KernelInfoGetAttribute_tensor",
                    "presence": "required_when_in_bias_init_present",
                    "semantics": "Contiguous 1D/scalar FLOAT bias tensor payload.",
                },
                {
                    "name": "wrapper_out_denorm_mode",
                    "onnx_type": "INT",
                    "ort_c_getter": "KernelInfoGetAttribute_int64",
                    "presence": "required_when_in_norm_mode_1",
                    "semantics": "0=none/static (default if absent), 1=PER_TOKEN_ALPHA_MUL (multiply every output by row alpha in FP32).",
                },
                {
                    "name": "wrapper_out_scale",
                    "onnx_type": "FLOAT",
                    "ort_c_getter": "KernelInfoGetAttribute_float",
                    "presence": "optional_when_uniform_static_out_scale_fused",
                    "semantics": "Finite FP32 scalar output multiplier when single-output or uniform across outputs.",
                },
                {
                    "name": "wrapper_out_scales",
                    "onnx_type": "FLOATS",
                    "ort_c_getter": "KernelInfoGetAttributeArray_float",
                    "presence": "optional_when_any_static_out_scale_fused",
                    "semantics": "Per-output finite FP32 scalar multipliers (length == num_outputs; 1.0 if none).",
                },
                {
                    "name": "wrapper_out_cast",
                    "onnx_type": "INT",
                    "ort_c_getter": "KernelInfoGetAttribute_int64",
                    "presence": "required_when_fused",
                    "semantics": "Uniform output cast target dtype (0=none, 10=FLOAT16) or -1=MIXED (read wrapper_out_casts).",
                },
                {
                    "name": "wrapper_out_casts",
                    "onnx_type": "INTS",
                    "ort_c_getter": "KernelInfoGetAttributeArray_int64",
                    "presence": "optional_when_any_out_cast_fused",
                    "semantics": "Per-output target cast dtype array (length == num_outputs; each in {0, 10}).",
                },
                {
                    "name": "wrapper_out_bias_order",
                    "onnx_type": "INTS",
                    "ort_c_getter": "KernelInfoGetAttributeArray_int64",
                    "presence": "optional_when_any_out_bias_fused",
                    "semantics": "Per-output bias order (length == num_outputs): 0=none, 1=add FP32 before cast, 2=cast then add native bias.",
                },
                {
                    "name": "wrapper_out_bias_init",
                    "onnx_type": "STRING",
                    "ort_c_getter": "KernelInfoGetAttribute_string",
                    "presence": "optional_when_output_0_bias_fused",
                    "semantics": "Alias metadata name for output 0 fused bias initializer (equals wrapper_out_bias_0_init).",
                },
                {
                    "name": "wrapper_out_bias_{j}_init",
                    "onnx_type": "STRING",
                    "ort_c_getter": "KernelInfoGetAttribute_string",
                    "presence": "required_for_each_j_with_bias_order_nonzero",
                    "semantics": "Metadata name of fused bias initializer for output index j.",
                },
                {
                    "name": "wrapper_out_bias_{j}_tensor",
                    "onnx_type": "TENSOR",
                    "ort_c_getter": "KernelInfoGetAttribute_tensor",
                    "presence": "required_for_each_j_with_bias_order_nonzero",
                    "semantics": "Contiguous 1D/scalar FLOAT (order=1) or FLOAT16 (order=2) bias tensor payload for output j.",
                },
            ],
            "manifest_fields": {
                "top_level": [
                    "wrapper_fusion_enabled",
                    "wrapper_fusion_version",
                    "wrapper_fusion_stats",
                ],
            },
            "non_eligible_ops_never_fused": [
                "Sigmoid",
                "Silu",
                "SwiGLU",
                "Softmax",
                "RMSNorm",
                "LayerNormalization",
                "SkipSimplifiedLayerNormalization",
                "MatMul",
                "MatMulNBits",
                "Gemm",
                "Conv",
                "dynamic_Mul",
                "non_scalar_Mul",
                "dynamic_residual_Add",
                "Cast_BFLOAT16",
                "Cast_INT",
            ],
            "rejection_boundaries": [
                "wrapper_fusion_version != 1",
                "wrapper_in_cast not in {0, 10}",
                "wrapper_out_cast not in {-1, 0, 10}, or wrapper_out_casts length != num_outputs or element not in {0, 10}",
                "wrapper_in_norm_mode not in {0, 1} or wrapper_out_denorm_mode != wrapper_in_norm_mode",
                "wrapper_in_norm_mode == 1 with missing, non-finite, or <= 0 wrapper_in_norm_eps",
                "Non-finite wrapper_in_scale or wrapper_out_scales[j], or len(wrapper_out_scales) != num_outputs",
                "len(wrapper_out_bias_order) != num_outputs or element not in {0, 1, 2}",
                "wrapper_out_bias_order[j] == 2 when output j cast is 0 (no cast)",
                "wrapper_out_bias_order[j] != 0 with missing/wrong-dtype/wrong-length wrapper_out_bias_{j}_tensor",
            ],
        },
    }


# --------------------------------------------------------------------------- #
# Prepacked W4A8 Island Builder & Multi-Core Tile-Aligned Projection Sharding #
# --------------------------------------------------------------------------- #

W4ProjectionSpec = tuple[str, np.ndarray, np.ndarray, np.ndarray | None, int, int, int, float]


def build_prepacked_w4_island_onnx(
    m_rows: int,
    in_dim: int,
    projections: list[W4ProjectionSpec],
    *,
    graph_name: str = "linear_w4_rewrite",
) -> onnx.ModelProto:
    """Build a pure-linear 1-homogeneous W4A8 `MatMulNBits` island from prepacked weights.

    Each projection tuple is `(out_name, b_pack_u8, scales_f32, zp_or_None, n_dim, k_dim, block_size, out_scale_f32)`.
    """
    from onnx import TensorProto, helper, numpy_helper

    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = [
        numpy_helper.from_array(np.array(UNIT_INPUT_SCALE, dtype=np.float32), "u_in_sc"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "u_in_zp"),
    ]
    nodes.append(helper.make_node("QuantizeLinear", ["u", "u_in_sc", "u_in_zp"], ["u_q"]))
    nodes.append(helper.make_node("DequantizeLinear", ["u_q", "u_in_sc", "u_in_zp"], ["u_dq"]))

    out_infos: list[onnx.ValueInfoProto] = []
    for out_name, b_pack, scales, zp_opt, n_dim, k_dim, bs, out_scale in projections:
        if k_dim != int(in_dim):
            raise ValueError(f"Projection '{out_name}' K={k_dim} != in_dim={in_dim}.")
        inits.extend([
            numpy_helper.from_array(np.ascontiguousarray(b_pack, dtype=np.uint8), f"{out_name}_B"),
            numpy_helper.from_array(np.ascontiguousarray(scales, dtype=np.float32), f"{out_name}_S"),
            numpy_helper.from_array(np.array(float(out_scale), dtype=np.float32), f"{out_name}_sc"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), f"{out_name}_zp"),
        ])
        mm_inputs = ["u_dq", f"{out_name}_B", f"{out_name}_S"]
        if zp_opt is not None:
            inits.append(numpy_helper.from_array(np.ascontiguousarray(zp_opt, dtype=np.uint8), f"{out_name}_Z"))
            mm_inputs.append(f"{out_name}_Z")
        nodes.append(
            helper.make_node(
                "MatMulNBits",
                mm_inputs,
                [f"{out_name}_mm"],
                name=f"{out_name}_proj",
                domain="com.microsoft",
                K=int(k_dim),
                N=int(n_dim),
                bits=4,
                block_size=int(bs),
            )
        )
        nodes.append(
            helper.make_node("QuantizeLinear", [f"{out_name}_mm", f"{out_name}_sc", f"{out_name}_zp"], [f"{out_name}_q"])
        )
        nodes.append(
            helper.make_node("DequantizeLinear", [f"{out_name}_q", f"{out_name}_sc", f"{out_name}_zp"], [out_name])
        )
        out_infos.append(helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [m_rows, int(n_dim)]))

    graph = helper.make_graph(
        nodes,
        graph_name,
        [helper.make_tensor_value_info("u", TensorProto.FLOAT, [m_rows, int(in_dim)])],
        out_infos,
        initializer=inits,
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
        ir_version=8,
    )


def plan_llm_w4_island_shards(
    projections: list[W4ProjectionSpec],
    *,
    tile_n: int,
    num_shards: int,
    min_out_channels: int,
    min_macs: int,
    prefer_sibling_split: bool = True,
    min_required_shards: int = 1,
) -> list[tuple[list[W4ProjectionSpec], list[ShardOutputBinding]]]:
    """Partition prepacked W4A8 island projections across `<= num_shards` cores at 0-ULP & 1x VRAM.

    Guarantees:
      * Exact 1.0x total weight VRAM (every output channel belongs to exactly one shard).
      * Zero re-quantization loss (slices prepacked `(b_pack, scales, zp)` along `N` while
        preserving identical scalar `out_scale`).
      * Every local slice offset is aligned to `tile_n` (`hw_cfg.tile_n`), delivering bit-exact
        0-ULP equality with the unsharded single-core island.
      * Sibling-projection islands (e.g. `gate_proj` + `up_proj` on 2 cores) assign 1 whole
        projection per shard (`OUT_MAP_WHOLE`) for 100% zero-copy on both Prefill and Decode.
      * `min_required_shards > 1` forces splitting even below policy thresholds so that every
        shard respects the v6 u16 `out_c` / template / reloc per-package limits.
    """
    if not projections:
        return []
    unsharded = [(list(projections), [ShardOutputBinding(j, OUT_MAP_WHOLE) for j in range(len(projections))])]
    p_req = max(int(num_shards), max(1, int(min_required_shards)))
    if p_req <= 1:
        return unsharded

    n_dims = [int(p[4]) for p in projections]
    total_n = sum(n_dims)
    k_dim = int(projections[0][5])
    if int(min_required_shards) <= 1 and (
        total_n < int(min_out_channels) or (total_n * k_dim) < int(min_macs)
    ):
        return unsharded
    _, max_shard_channels = _w4_island_limits(tile_n)

    # Fast zero-copy sibling split (e.g., gate_proj || up_proj on 2 cores).
    if (
        prefer_sibling_split
        and len(projections) == p_req
        and min(n_dims) > 0
        and float(max(n_dims)) <= 1.25 * float(min(n_dims))
        and max(n_dims) <= max_shard_channels
    ):
        return [
            ([projections[s]], [ShardOutputBinding(s, OUT_MAP_WHOLE)])
            for s in range(len(projections))
        ]

    # Tile-N aligned output-channel chunk partitioning across single or multi-output islands.
    step = max(1, int(tile_n))
    chunks: list[tuple[int, int, int]] = []
    for j, proj in enumerate(projections):
        n_j = int(proj[4])
        for c0 in range(0, n_j, step):
            chunks.append((j, c0, min(c0 + step, n_j)))

    if len(chunks) < 2:
        return unsharded

    eff_shards = min(p_req, len(chunks))
    base = len(chunks) // eff_shards
    rem = len(chunks) % eff_shards

    shard_specs: list[tuple[list[W4ProjectionSpec], list[ShardOutputBinding]]] = []
    cursor = 0
    for s in range(eff_shards):
        cnt = base + (1 if s < rem else 0)
        s_chunks = chunks[cursor : cursor + cnt]
        cursor += cnt

        # Merge contiguous chunks belonging to the same projection `j`.
        merged_spans: list[tuple[int, int, int]] = []
        for j, c0, c1 in s_chunks:
            if merged_spans and merged_spans[-1][0] == j and merged_spans[-1][2] == c0:
                merged_spans[-1] = (j, merged_spans[-1][1], c1)
            else:
                merged_spans.append((j, c0, c1))

        s_projs: list[W4ProjectionSpec] = []
        s_binds: list[ShardOutputBinding] = []
        for j, c0, c1 in merged_spans:
            o_name, b_pack, scales, zp_opt, n_j, k_j, bs, osc = projections[j]
            if c0 == 0 and c1 == n_j:
                s_projs.append(projections[j])
                s_binds.append(ShardOutputBinding(j, OUT_MAP_WHOLE))
            else:
                sub_n = c1 - c0
                n_blocks = k_j // bs
                b_sub = np.ascontiguousarray(
                    np.asarray(b_pack, dtype=np.uint8).reshape(n_j, n_blocks, bs // 2)[c0:c1]
                )
                s_sub = np.ascontiguousarray(
                    np.asarray(scales, dtype=np.float32).reshape(n_j, n_blocks)[c0:c1].reshape(-1)
                )
                if zp_opt is None:
                    z_sub: np.ndarray | None = None
                else:
                    z_arr = np.asarray(zp_opt, dtype=np.uint8)
                    z_2d = np.ascontiguousarray(z_arr.reshape(n_j, -1)[c0:c1])
                    z_sub = z_2d.reshape(-1) if z_arr.ndim == 1 else z_2d
                s_projs.append((f"{o_name}_s{s}", b_sub, s_sub, z_sub, sub_n, k_j, bs, osc))
                s_binds.append(
                    ShardOutputBinding(
                        node_out_idx=j,
                        map_mode=OUT_MAP_SLICE_AXIS,
                        axis=-1,
                        slice_offset=c0,
                        slice_extent=sub_n,
                    )
                )
        shard_specs.append((s_projs, s_binds))

    return shard_specs


# --------------------------------------------------------------------------- #
# Portable `genai_config.json` Synthesis & Normalization                      #
# --------------------------------------------------------------------------- #

_STATE_FAMILY_FILTERS = ("past_key", "past_value", "present_key", "present_value",
                         "past_conv", "past_recurrent", "present_conv", "present_recurrent")
_GENAI_INPUT_TEMPLATE_FAMILIES = {
    "past_key_names": "past_key",
    "past_value_names": "past_value",
    "past_conv_names": "past_conv",
    "past_recurrent_names": "past_recurrent",
}
_GENAI_OUTPUT_TEMPLATE_FAMILIES = {
    "present_key_names": "present_key",
    "present_value_names": "present_value",
    "present_conv_names": "present_conv",
    "present_recurrent_names": "present_recurrent",
}
_GENAI_DIRECT_INPUT_KEYS = ("input_ids", "inputs_embeds", "attention_mask", "position_ids")


def _state_family_names(names: Sequence[str], family: str) -> list[str]:
    out: list[str] = []
    for nm in names:
        l = str(nm).lower()
        if family == "past_key":
            ok = "past" in l and (l.endswith(".key") or l.endswith("_key")) and "conv" not in l and "recurrent" not in l
        elif family == "past_value":
            ok = "past" in l and (l.endswith(".value") or l.endswith("_value") or l.endswith(".val") or l.endswith("_val")) and "conv" not in l and "recurrent" not in l
        elif family == "present_key":
            ok = "present" in l and (l.endswith(".key") or l.endswith("_key")) and "conv" not in l and "recurrent" not in l
        elif family == "present_value":
            ok = "present" in l and (l.endswith(".value") or l.endswith("_value") or l.endswith(".val") or l.endswith("_val")) and "conv" not in l and "recurrent" not in l
        elif family == "past_conv":
            ok = "past" in l and "conv" in l
        elif family == "past_recurrent":
            ok = "past" in l and "recurrent" in l
        elif family == "present_conv":
            ok = "present" in l and "conv" in l
        elif family == "present_recurrent":
            ok = "present" in l and "recurrent" in l
        else:
            ok = False
        if ok:
            out.append(str(nm))
    return out


def _template_from_state_name(name: str) -> str | None:
    matches = list(re.finditer(r"(?<!\d)(\d+)(?!\d)", name))
    if not matches:
        return None
    start, end = matches[-1].span(1)
    return f"{name[:start]}%d{name[end:]}"


def _validate_state_template(tmpl: Any, family_names: Sequence[str]) -> bool:
    if not isinstance(tmpl, str) or tmpl.count("%d") != 1 or not family_names:
        return False
    prefix, suffix = tmpl.split("%d")
    ids: list[int] = []
    for nm in family_names:
        if not nm.startswith(prefix) or (suffix and not nm.endswith(suffix)):
            return False
        end = len(nm) - len(suffix) if suffix else len(nm)
        mid = nm[len(prefix) : end]
        if not mid.isdigit():
            return False
        ids.append(int(mid))
    if len(set(ids)) != len(ids):
        return False
    return {tmpl % i for i in ids} == set(family_names)


def _discover_state_template(family_names: Sequence[str]) -> str | None:
    if not family_names:
        return None
    candidates = [_template_from_state_name(nm) for nm in family_names]
    candidates.append(_template_from_state_name(family_names[0]))
    for tmpl in candidates:
        if tmpl is not None and _validate_state_template(tmpl, family_names):
            return tmpl
    return None


def _derive_genai_graph_io(onnx_path: Path) -> dict[str, Any]:
    m = onnx.load(str(onnx_path), load_external_data=False)
    in_names = [i.name for i in m.graph.input]
    out_names = [o.name for o in m.graph.output]
    in_set = set(in_names)
    out_set = set(out_names)
    in_families = {fam: _state_family_names(in_names, fam) for fam in _STATE_FAMILY_FILTERS}
    out_families = {fam: _state_family_names(out_names, fam) for fam in _STATE_FAMILY_FILTERS}
    templates: dict[str, str] = {}
    for fam in _STATE_FAMILY_FILTERS:
        fam_names = in_families[fam] if fam.startswith("past_") else out_families[fam]
        tmpl = _discover_state_template(fam_names)
        if tmpl is not None:
            templates[fam] = tmpl

    inputs_cfg: dict[str, str] = {}
    if "input_ids" in in_set:
        inputs_cfg["input_ids"] = "input_ids"
    elif "inputs_embeds" in in_set:
        inputs_cfg["inputs_embeds"] = "inputs_embeds"
    else:
        inputs_cfg["input_ids"] = "input_ids"
    if "past_key" in templates:
        inputs_cfg["past_key_names"] = templates["past_key"]
    if "past_value" in templates:
        inputs_cfg["past_value_names"] = templates["past_value"]
    if "past_conv" in templates:
        inputs_cfg["past_conv_names"] = templates["past_conv"]
    if "past_recurrent" in templates:
        inputs_cfg["past_recurrent_names"] = templates["past_recurrent"]
    if "attention_mask" in in_set:
        inputs_cfg["attention_mask"] = "attention_mask"
    if "position_ids" in in_set:
        inputs_cfg["position_ids"] = "position_ids"

    logits_name = "logits" if "logits" in out_names else (out_names[0] if out_names else "logits")
    outputs_cfg: dict[str, str] = {"logits": logits_name}
    if "present_key" in templates:
        outputs_cfg["present_key_names"] = templates["present_key"]
    if "present_value" in templates:
        outputs_cfg["present_value_names"] = templates["present_value"]
    if "present_conv" in templates:
        outputs_cfg["present_conv_names"] = templates["present_conv"]
    if "present_recurrent" in templates:
        outputs_cfg["present_recurrent_names"] = templates["present_recurrent"]

    return {
        "inputs": inputs_cfg,
        "outputs": outputs_cfg,
        "in_names": in_names,
        "out_names": out_names,
        "in_set": in_set,
        "out_set": out_set,
        "in_families": in_families,
        "out_families": out_families,
        "templates": templates,
    }


def _normalize_genai_io_sections(
    dec_sec: dict[str, Any],
    graph_io: dict[str, Any],
    *,
    repair_existing: bool = False,
) -> None:
    in_set = graph_io["in_set"]
    out_set = graph_io["out_set"]
    in_families = graph_io["in_families"]
    out_families = graph_io["out_families"]
    inputs_default = graph_io["inputs"]
    outputs_default = graph_io["outputs"]

    raw_inputs = dec_sec.get("inputs")
    if isinstance(raw_inputs, dict) and raw_inputs:
        inp = dict(raw_inputs)
        if repair_existing:
            for key in _GENAI_DIRECT_INPUT_KEYS:
                if key in inp and (key not in in_set or inp[key] not in in_set):
                    inp.pop(key, None)
            for key, fam in _GENAI_INPUT_TEMPLATE_FAMILIES.items():
                if key in inp and not _validate_state_template(inp[key], in_families[fam]):
                    inp.pop(key, None)
            for key, val in inputs_default.items():
                if key not in inp:
                    inp[key] = val
            if "input_ids" not in in_set:
                inp.pop("input_ids", None)
            if "inputs_embeds" not in in_set:
                inp.pop("inputs_embeds", None)
        dec_sec["inputs"] = inp
    else:
        dec_sec["inputs"] = deepcopy(inputs_default)

    raw_outputs = dec_sec.get("outputs")
    if isinstance(raw_outputs, dict) and raw_outputs:
        out = dict(raw_outputs)
        if repair_existing:
            if "logits" in out and out["logits"] not in out_set:
                out.pop("logits", None)
            for key, fam in _GENAI_OUTPUT_TEMPLATE_FAMILIES.items():
                if key in out and not _validate_state_template(out[key], out_families[fam]):
                    out.pop(key, None)
            for key, val in outputs_default.items():
                if key not in out:
                    out[key] = val
        dec_sec["outputs"] = out
    else:
        dec_sec["outputs"] = deepcopy(outputs_default)


def _default_genai_search_cfg(ctx_len: int) -> dict[str, Any]:
    return {
        "do_sample": False,
        "early_stopping": True,
        "length_penalty": 1.0,
        "max_length": min(ctx_len, 4096),
        "min_length": 0,
        "num_beams": 1,
        "num_return_sequences": 1,
        "past_present_share_buffer": False,
        "repetition_penalty": 1.0,
        "temperature": 1.0,
        "top_k": 50,
        "top_p": 0.9,
    }


def build_genai_config_dict(
    onnx_path: Path,
    llm_cfg: dict[str, Any],
    existing_genai_cfg: dict[str, Any] | None = None,
    *,
    max_seq_len: int | None = None,
    repair_existing_io: bool = False,
) -> dict[str, Any]:
    """Build or normalize a portable `genai_config.json` dict matching `model.onnx` IO.

    Model type is normalized to an onnxruntime-genai **text decoder** type
    (e.g. Gemma3 `gemma3`/`gemma3_text` -> `gemma3_text`, Qwen3.5 -> `qwen3_5_text`).
    Input/output mappings are derived from the actual `model.onnx` tensors
    (including `inputs_embeds`-only decoders and hybrid conv/recurrent state
    templates). Existing config mappings are preserved by default (upstream
    packed KV/custom fields); pass `repair_existing_io=True` (used by
    `ensure_genai_config`) to validate/drop stale standard mappings against the
    graph and fill missing graph-derived mappings. Machine-local
    `custom_ops_library` paths are always removed.
    """
    onnx_path = Path(onnx_path)
    graph_io = _derive_genai_graph_io(onnx_path)
    genai_type = genai_model_type_for_config(llm_cfg)

    if existing_genai_cfg is not None:
        cfg = deepcopy(existing_genai_cfg)
        model_sec = cfg.setdefault("model", {})
        dec_sec = model_sec.setdefault("decoder", {})
        model_sec["type"] = genai_type
        dec_sec["filename"] = onnx_path.name
        sess_opts = dec_sec.setdefault("session_options", {})
        sess_opts.pop("custom_ops_library", None)
        sess_opts.pop("custom_ops_libraries", None)
        sess_opts.setdefault("log_id", "onnxruntime-genai")
        sess_opts.setdefault("provider_options", [])

        # Fill missing decoder geometry from the manifest config while preserving
        # existing values the caller already supplied.
        geometry_defaults = {
            "head_size": llm_cfg.get("head_dim"),
            "hidden_size": llm_cfg.get("hidden_size"),
            "num_attention_heads": llm_cfg.get("num_attention_heads"),
            "num_hidden_layers": llm_cfg.get("num_hidden_layers"),
            "num_key_value_heads": llm_cfg.get("num_key_value_heads"),
        }
        for key, val in geometry_defaults.items():
            if key not in dec_sec and val is not None:
                dec_sec[key] = int(val)
        if "context_length" not in model_sec and llm_cfg.get("max_position_embeddings") is not None:
            model_sec["context_length"] = int(llm_cfg["max_position_embeddings"])
        raw_eos = llm_cfg.get("eos_token_ids", [2])
        eos_list = sorted(
            {int(x) for x in raw_eos} if isinstance(raw_eos, (list, tuple)) else {int(raw_eos)}
        )
        if "eos_token_id" not in model_sec and eos_list:
            model_sec["eos_token_id"] = eos_list if len(eos_list) > 1 else eos_list[0]
        if "bos_token_id" not in model_sec:
            model_sec["bos_token_id"] = (
                int(llm_cfg["bos_token_id"]) if llm_cfg.get("bos_token_id") is not None else eos_list[0]
            )
        if "pad_token_id" not in model_sec:
            model_sec["pad_token_id"] = eos_list[0]
        if "vocab_size" not in model_sec and llm_cfg.get("vocab_size") is not None:
            model_sec["vocab_size"] = int(llm_cfg["vocab_size"])
        ctx_len = int(model_sec.get("context_length", llm_cfg.get("max_position_embeddings", 4096)))
        if not isinstance(cfg.get("search"), dict):
            cfg["search"] = _default_genai_search_cfg(ctx_len)

        _normalize_genai_io_sections(
            dec_sec, graph_io, repair_existing=bool(repair_existing_io)
        )
        if max_seq_len is not None and max_seq_len > 0:
            cur_ctx = int(model_sec.get("context_length", max_seq_len))
            clamped_ctx = min(cur_ctx, int(max_seq_len))
            model_sec["context_length"] = clamped_ctx
            search_sec = cfg.get("search")
            if isinstance(search_sec, dict) and search_sec.get("max_length") is not None:
                search_sec["max_length"] = min(int(search_sec["max_length"]), clamped_ctx)
        return cfg

    raw_eos = llm_cfg.get("eos_token_ids", [2])
    eos_set: set[int] = set(int(x) for x in raw_eos) if isinstance(raw_eos, (list, tuple)) else {int(raw_eos)}
    tok_json = onnx_path.parent / "tokenizer.json"
    if tok_json.is_file():
        try:
            tok = load_hf_tokenizer(tok_json)
            for sp in SPECIAL_STOP_TOKENS:
                tid = tok.token_to_id(sp)
                if tid is not None:
                    eos_set.add(int(tid))
        except Exception:
            pass
    eos_list = sorted(eos_set)
    bos_id = int(llm_cfg["bos_token_id"]) if llm_cfg.get("bos_token_id") is not None else eos_list[0]
    pad_id = eos_list[0]
    ctx_len = int(llm_cfg.get("max_position_embeddings", 4096))
    if max_seq_len is not None and max_seq_len > 0:
        ctx_len = min(ctx_len, int(max_seq_len))

    return {
        "model": {
            "bos_token_id": bos_id,
            "context_length": ctx_len,
            "decoder": {
                "session_options": {
                    "log_id": "onnxruntime-genai",
                    "provider_options": [],
                },
                "filename": onnx_path.name,
                "head_size": int(llm_cfg["head_dim"]),
                "hidden_size": int(llm_cfg["hidden_size"]),
                "inputs": graph_io["inputs"],
                "outputs": graph_io["outputs"],
                "num_attention_heads": int(llm_cfg["num_attention_heads"]),
                "num_hidden_layers": int(llm_cfg["num_hidden_layers"]),
                "num_key_value_heads": int(llm_cfg["num_key_value_heads"]),
            },
            "eos_token_id": eos_list if len(eos_list) > 1 else eos_list[0],
            "pad_token_id": pad_id,
            "type": genai_type,
            "vocab_size": int(llm_cfg["vocab_size"]),
        },
        "search": _default_genai_search_cfg(ctx_len),
    }


# --------------------------------------------------------------------------- #
# GenAI Bundle Compatibility Preflight & Truthful Pure-ORT Fallback           #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class GenaiBundleCompatibility:
    """Pure static compatibility check result for the onnxruntime-genai path."""
    supported: bool
    model_type: str
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "supported": bool(self.supported),
            "model_type": self.model_type,
            "reasons": list(self.reasons),
        }


def genai_pure_ort_fallback_hint(bundle_dir: Path | str | None = None) -> str:
    """Return copy-pasteable pure-ORT runner/chat commands for unsupported bundles."""
    bdir = str(bundle_dir) if bundle_dir is not None else "<bundle_dir>"
    return (
        "Use the pure onnxruntime path instead (full input_ids/hybrid-GDN/vision support):\n"
        f"  python3 demo/app_common/llm/run_ort_llm_litenpu.py --bundle-dir {bdir} "
        "--plugin <liblitenpu_ort.so> --uri npu:// --prompt \"...\" "
        "[--image <image.png> for Qwen3.5 vision bundles]\n"
        f"  python3 demo/app_common/llm/chat_ort_litenpu.py --bundle-dir {bdir} "
        "--plugin <liblitenpu_ort.so> --uri npu://"
    )


class GenaiBundleError(RuntimeError):
    """Clean GenAI runner configuration/preflight error (no traceback in CLIs)."""


class GenaiUnsupportedBundleError(GenaiBundleError):
    """Raised before `og.Config`/`og.Model` when a bundle cannot use GenAI."""

    def __init__(
        self,
        compatibility: GenaiBundleCompatibility,
        bundle_dir: Path | None = None,
    ) -> None:
        self.compatibility = compatibility
        self.bundle_dir = bundle_dir
        detail = "\n".join(f"  - {r}" for r in compatibility.reasons) or "  - unsupported bundle"
        super().__init__(
            f"onnxruntime-genai path does not support this bundle:\n{detail}\n"
            f"{genai_pure_ort_fallback_hint(bundle_dir)}"
        )


def inspect_genai_bundle(bundle_dir: Path) -> GenaiBundleCompatibility:
    """Statically inspect bundle metadata/model IO for GenAI Generator compatibility.

    Detects known runtime/bundle incompatibilities without importing
    `onnxruntime_genai` or constructing `og.Config`/`og.Model`:
      * hybrid GDN / linear-attention state layouts (`state_layout=hybrid_gdn`,
        `layer_types` containing `linear_attention`, conv/recurrent states),
      * vision/multimodal bundles (`vision_encoder_model`, `vision_config`,
        `image_token_id`),
      * `inputs_embeds`-only decoders / separate `embed_tokens_model` sidecars,
      * special scalar `num_logits_to_keep` graph inputs,
      * unknown/unsupported `model_type` values.
    """
    bundle_dir = Path(bundle_dir)
    reasons: list[str] = []

    manifest: dict[str, Any] = {}
    manifest_p = bundle_dir / "llm_manifest.json"
    if manifest_p.is_file():
        try:
            raw_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            if isinstance(raw_manifest, dict):
                manifest = raw_manifest
        except Exception as exc:
            reasons.append(f"failed to parse llm_manifest.json: {exc}")
    lcfg = manifest.get("llm_config") if isinstance(manifest.get("llm_config"), dict) else {}

    hf_cfg: dict[str, Any] = {}
    cfg_p = bundle_dir / "config.json"
    if cfg_p.is_file():
        try:
            raw_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            if isinstance(raw_cfg, dict):
                hf_cfg = raw_cfg
        except Exception:
            hf_cfg = {}
    text_cfg = hf_cfg.get("text_config") if isinstance(hf_cfg.get("text_config"), dict) else {}

    existing_type = ""
    genai_p = bundle_dir / "genai_config.json"
    if genai_p.is_file():
        try:
            raw_g = json.loads(genai_p.read_text(encoding="utf-8"))
            msec = raw_g.get("model") if isinstance(raw_g, dict) else None
            if isinstance(msec, dict):
                existing_type = normalize_model_type(msec.get("type"), default="")
        except Exception:
            existing_type = ""

    raw_top = normalize_model_type(
        lcfg.get("model_type") if lcfg.get("model_type") is not None else hf_cfg.get("model_type"),
        default="",
    )
    raw_text = normalize_model_type(
        lcfg.get("text_model_type") if lcfg.get("text_model_type") is not None else text_cfg.get("model_type"),
        default="",
    )
    if not raw_top and not raw_text:
        raw_top = existing_type

    for role, candidate in (("model_type", raw_top), ("text_model_type", raw_text)):
        if candidate and candidate not in _KNOWN_GENAI_MODEL_TYPES:
            reasons.append(
                f"unsupported {role} '{candidate}' for onnxruntime-genai "
                "(supported text decoders include qwen2, qwen3, gemma3_text, llama)"
            )
    model_type = genai_model_type_for_config({"model_type": raw_top, "text_model_type": raw_text})
    if not raw_top and not raw_text:
        reasons.append("missing model_type metadata for onnxruntime-genai")

    layer_types: list[Any] = []
    for src in (lcfg, hf_cfg, text_cfg):
        if isinstance(src, dict) and isinstance(src.get("layer_types"), (list, tuple)) and src.get("layer_types"):
            layer_types = list(src["layer_types"])
            break
    state_layout = str(
        lcfg.get("state_layout") or manifest.get("state_layout") or hf_cfg.get("state_layout") or ""
    ).strip().lower()
    linear_layers = [str(t) for t in layer_types if "linear" in str(t).lower()]
    linear_fields = {
        k: int(v)
        for k, v in {
            "linear_num_key_heads": lcfg.get("linear_num_key_heads", text_cfg.get("linear_num_key_heads")),
            "linear_num_value_heads": lcfg.get("linear_num_value_heads", text_cfg.get("linear_num_value_heads")),
            "linear_conv_kernel_dim": lcfg.get("linear_conv_kernel_dim", text_cfg.get("linear_conv_kernel_dim")),
        }.items()
        if v is not None and int(v) > 0
    }
    full_interval = int(lcfg.get("full_attention_interval", text_cfg.get("full_attention_interval", 0)) or 0)
    hybrid_manifest = bool(
        state_layout == STATE_LAYOUT_HYBRID_GDN
        or linear_layers
        or linear_fields
        or full_interval > 0
    )

    vision_sidecar = manifest.get("vision_encoder_model")
    vision_config = lcfg.get("vision_config") or text_cfg.get("vision_config") or hf_cfg.get("vision_config")
    image_token_present = any(
        src.get("image_token_id") is not None for src in (lcfg, text_cfg, hf_cfg)
    )
    vision_bundle = bool(vision_sidecar or vision_config or image_token_present)

    in_names: list[str] = []
    out_names: list[str] = []
    graph_ok = False
    model_p = bundle_dir / "model.onnx"
    if model_p.is_file():
        try:
            m = onnx.load(str(model_p), load_external_data=False)
            in_names = [i.name for i in m.graph.input]
            out_names = [o.name for o in m.graph.output]
            graph_ok = True
        except Exception as exc:
            reasons.append(f"failed to load model.onnx: {exc}")
    else:
        reasons.append(f"model.onnx not found in bundle: {model_p}")

    in_set = set(in_names)
    out_set = set(out_names)
    has_input_ids = "input_ids" in in_set
    inputs_embeds_only = "inputs_embeds" in in_set and not has_input_ids
    has_num_logits_to_keep = "num_logits_to_keep" in in_set
    embed_sidecar = manifest.get("embed_tokens_model")
    hybrid_graph_states = any(
        str(nm).lower().startswith(("past_conv", "past_recurrent")) for nm in in_names
    ) or any(str(nm).lower().startswith(("present_conv", "present_recurrent")) for nm in out_names)

    if hybrid_manifest or hybrid_graph_states:
        details: list[str] = []
        if state_layout == STATE_LAYOUT_HYBRID_GDN:
            details.append("state_layout=hybrid_gdn")
        if linear_layers:
            details.append(f"layer_types contains {len(linear_layers)} linear_attention layer(s)")
        if linear_fields:
            details.append(", ".join(f"{k}={v}" for k, v in linear_fields.items()))
        if full_interval > 0:
            details.append(f"full_attention_interval={full_interval}")
        if hybrid_graph_states:
            details.append("model.onnx uses past_conv/past_recurrent fixed states")
        reasons.append(
            "hybrid linear-attention / GDN state layout is unsupported by the current "
            f"GenAI Generator bundle/runner ({'; '.join(details)})"
        )

    if vision_bundle:
        v_details: list[str] = []
        if vision_sidecar:
            v_details.append(f"vision_encoder_model={vision_sidecar}")
        if vision_config:
            v_details.append("vision_config present")
        if image_token_present:
            v_details.append("image_token_id present")
        reasons.append(
            "vision/multimodal image input is unsupported by the GenAI bundle/runner "
            f"({'; '.join(v_details)}); use run_ort_llm_litenpu.py --image <path>"
        )

    if embed_sidecar or inputs_embeds_only:
        e_details: list[str] = []
        if embed_sidecar:
            e_details.append(f"embed_tokens_model={embed_sidecar}")
        if inputs_embeds_only:
            e_details.append("model.onnx requires inputs_embeds with no input_ids")
        reasons.append(
            "decoder is not token-id driven for the GenAI Generator "
            f"({'; '.join(e_details)})"
        )

    if has_num_logits_to_keep:
        reasons.append(
            "model.onnx requires scalar num_logits_to_keep input "
            "(onnxruntime-genai feeds an incompatible shape)"
        )

    if graph_ok and "logits" not in out_set:
        reasons.append("model.onnx has no 'logits' output")

    return GenaiBundleCompatibility(
        supported=not reasons,
        model_type=model_type,
        reasons=tuple(reasons),
    )


def require_genai_bundle_supported(bundle_dir: Path) -> GenaiBundleCompatibility:
    """Return compatibility info or raise `GenaiUnsupportedBundleError` with ORT hint."""
    compat = inspect_genai_bundle(bundle_dir)
    if not compat.supported:
        raise GenaiUnsupportedBundleError(compat, Path(bundle_dir))
    return compat


# --------------------------------------------------------------------------- #
# Public `liblitenpu.so` Telemetry, Prompt Template & 0-ULP Parity Helpers    #
# --------------------------------------------------------------------------- #

class _LitenpuDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("drv_version", ctypes.c_uint32),
        ("num_cores", ctypes.c_uint32),
        ("tile_m", ctypes.c_uint32),
        ("tile_n", ctypes.c_uint32),
        ("tile_k", ctypes.c_uint32),
        ("simd_k", ctypes.c_uint32),
        ("lanes_n", ctypes.c_uint32),
        ("dma_bytes", ctypes.c_uint32),
        ("feature_mask", ctypes.c_uint32),
        ("feature_mask_any", ctypes.c_uint32),
        ("dtype_mask", ctypes.c_uint32),
        ("mem_is_device_local", ctypes.c_uint8),
        ("address_bits", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 6),
        ("mem_total_bytes", ctypes.c_uint64),
        ("mem_free_bytes", ctypes.c_uint64),
        ("onchip_total_bytes", ctypes.c_uint64),
        ("name", ctypes.c_char * 32),
    ]


class _LitenpuDeviceStats(ctypes.Structure):
    _fields_ = [
        ("num_cores", ctypes.c_uint32),
        ("watchdog_resets", ctypes.c_uint32),
        ("submitted_jobs", ctypes.c_uint64),
        ("completed_jobs", ctypes.c_uint64),
        ("failed_jobs", ctypes.c_uint64),
        ("active_jobs", ctypes.c_uint32),
        ("peak_qdepth", ctypes.c_uint32),
        ("total_hw_cycles", ctypes.c_uint64),
        ("total_stall_cycles", ctypes.c_uint64),
        ("per_core_completed", ctypes.c_uint64 * 8),
    ]


_MONITOR_MAX_CORES = 8
_MONITOR_CORE_SIZE = 56
_MONITOR_SNAPSHOT_SIZE = 544


class _LitenpuMonitorCore(ctypes.Structure):
    """Frozen public 56-byte `litenpu_monitor_core_t` from `driver/include/litenpu_monitor.h`."""

    _fields_ = [
        ("busy_cycles", ctypes.c_uint64),
        ("stall_cycles", ctypes.c_uint64),
        ("completed_jobs", ctypes.c_uint64),
        ("active_jobs", ctypes.c_uint32),
        ("in_flight_descs", ctypes.c_uint32),
        ("queued_descs", ctypes.c_uint32),
        ("watchdog_resets", ctypes.c_uint32),
        ("reset_epoch", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 3),
    ]


class _LitenpuMonitorSnapshot(ctypes.Structure):
    """Frozen public 544-byte `litenpu_monitor_snapshot_t` from `driver/include/litenpu_monitor.h`."""

    _fields_ = [
        ("timestamp_ns", ctypes.c_uint64),
        ("num_cores", ctypes.c_uint32),
        ("bus_type", ctypes.c_uint32),
        ("mem_total_bytes", ctypes.c_uint64),
        ("mem_free_bytes", ctypes.c_uint64),
        ("mem_used_bytes", ctypes.c_uint64),
        ("h2c_bytes", ctypes.c_uint64),
        ("c2h_bytes", ctypes.c_uint64),
        ("submitted_jobs", ctypes.c_uint64),
        ("completed_jobs", ctypes.c_uint64),
        ("failed_jobs", ctypes.c_uint64),
        ("active_jobs", ctypes.c_uint32),
        ("peak_qdepth", ctypes.c_uint32),
        ("watchdog_resets", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("cores", _LitenpuMonitorCore * _MONITOR_MAX_CORES),
    ]


def query_monitor_telemetry(
    lib_so: Path | str | None,
    uri: str | None,
) -> dict[str, Any] | None:
    """Query live PCIe H2C/C2H and per-core monitor telemetry via public `liblitenpu.so`."""
    if lib_so is None or not uri or str(uri).startswith("mock://"):
        return None
    if (
        ctypes.sizeof(_LitenpuMonitorCore) != _MONITOR_CORE_SIZE
        or ctypes.sizeof(_LitenpuMonitorSnapshot) != _MONITOR_SNAPSHOT_SIZE
    ):
        return None
    lib_path = Path(lib_so)
    if not lib_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        open_fn = lib.litenpu_monitor_open
        query_fn = lib.litenpu_monitor_query
        close_fn = lib.litenpu_monitor_close
    except (OSError, AttributeError):
        return None

    open_fn.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    open_fn.restype = ctypes.c_int
    query_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_LitenpuMonitorSnapshot)]
    query_fn.restype = ctypes.c_int
    close_fn.argtypes = [ctypes.c_void_p]
    close_fn.restype = None

    mon = ctypes.c_void_p()
    try:
        rc = int(open_fn(str(uri).encode("utf-8"), ctypes.byref(mon)))
    except Exception:
        return None
    if rc != 0 or not mon.value:
        if mon.value:
            try:
                close_fn(mon)
            except Exception:
                pass
        return None
    try:
        snap = _LitenpuMonitorSnapshot()
        if int(query_fn(mon, ctypes.byref(snap))) != 0:
            return None
        ncores = min(int(snap.num_cores), _MONITOR_MAX_CORES)
        return {
            "timestamp_ns": int(snap.timestamp_ns),
            "num_cores": ncores,
            "bus_type": int(snap.bus_type),
            "mem_total_bytes": int(snap.mem_total_bytes),
            "mem_free_bytes": int(snap.mem_free_bytes),
            "mem_used_bytes": int(snap.mem_used_bytes),
            "h2c_bytes": int(snap.h2c_bytes),
            "c2h_bytes": int(snap.c2h_bytes),
            "submitted_jobs": int(snap.submitted_jobs),
            "completed_jobs": int(snap.completed_jobs),
            "failed_jobs": int(snap.failed_jobs),
            "active_jobs": int(snap.active_jobs),
            "peak_qdepth": int(snap.peak_qdepth),
            "watchdog_resets": int(snap.watchdog_resets),
            "per_core_busy_cycles": [int(snap.cores[c].busy_cycles) for c in range(ncores)],
            "per_core_stall_cycles": [int(snap.cores[c].stall_cycles) for c in range(ncores)],
            "per_core_completed": [int(snap.cores[c].completed_jobs) for c in range(ncores)],
        }
    except Exception:
        return None
    finally:
        try:
            close_fn(mon)
        except Exception:
            pass


def query_device_telemetry(lib_so: Path, uri: str) -> dict[str, Any] | None:
    """Query live VRAM, per-core job, and optional monitor H2C/C2H telemetry via `liblitenpu.so`."""
    if not lib_so.is_file() or uri.startswith("mock://"):
        return None
    try:
        lib = ctypes.CDLL(str(lib_so))
        lib.litenpu_open_uri.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.litenpu_open_uri.restype = ctypes.c_int
        lib.litenpu_close.argtypes = [ctypes.c_void_p]
        lib.litenpu_get_device_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_LitenpuDeviceInfo)]
        lib.litenpu_get_device_info.restype = ctypes.c_int
        lib.litenpu_get_device_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_LitenpuDeviceStats)]
        lib.litenpu_get_device_stats.restype = ctypes.c_int

        dev = ctypes.c_void_p()
        if lib.litenpu_open_uri(uri.encode("utf-8"), None, ctypes.byref(dev)) != 0 or not dev:
            return None
        try:
            info = _LitenpuDeviceInfo()
            stats = _LitenpuDeviceStats()
            lib.litenpu_get_device_info(dev, ctypes.byref(info))
            lib.litenpu_get_device_stats(dev, ctypes.byref(stats))
            ncores = min(int(info.num_cores), _MONITOR_MAX_CORES)
            tele: dict[str, Any] = {
                "name": info.name.decode("utf-8", errors="replace"),
                "num_cores": ncores,
                "mem_total_bytes": int(info.mem_total_bytes),
                "mem_free_bytes": int(info.mem_free_bytes),
                "mem_used_bytes": int(info.mem_total_bytes - info.mem_free_bytes),
                "completed_jobs": int(stats.completed_jobs),
                "failed_jobs": int(stats.failed_jobs),
                "total_hw_cycles": int(stats.total_hw_cycles),
                "total_stall_cycles": int(stats.total_stall_cycles),
                "per_core_completed": [int(stats.per_core_completed[c]) for c in range(ncores)],
            }
        finally:
            lib.litenpu_close(dev)

        mon = query_monitor_telemetry(lib_so, uri)
        if mon is not None:
            tele["h2c_bytes"] = int(mon["h2c_bytes"])
            tele["c2h_bytes"] = int(mon["c2h_bytes"])
            tele["per_core_busy_cycles"] = list(mon["per_core_busy_cycles"])
            tele["per_core_stall_cycles"] = list(mon["per_core_stall_cycles"])
            if mon["per_core_stall_cycles"]:
                tele["total_stall_cycles"] = int(sum(mon["per_core_stall_cycles"]))
        return tele
    except Exception:
        return None


def summarize_hw_telemetry_delta(
    tele_start: dict[str, Any] | None,
    tele_end: dict[str, Any] | None,
    *,
    device_name: str | None = None,
    vram_allocated_mib: float | None = None,
    vram_total_mib: float | None = None,
) -> dict[str, Any] | None:
    """Compute a per-run hardware telemetry delta (preserving legacy keys + optional H2C/C2H)."""
    if not tele_start or not tele_end:
        return None
    ncores = min(
        int(tele_end.get("num_cores", 0)),
        len(tele_start.get("per_core_completed", ())),
        len(tele_end.get("per_core_completed", ())),
    )
    out: dict[str, Any] = {
        "device": device_name or tele_end.get("name"),
        "vram_allocated_mib": vram_allocated_mib,
        "vram_total_mib": vram_total_mib,
        "jobs_completed": int(tele_end["completed_jobs"] - tele_start["completed_jobs"]),
        "per_core_jobs": [
            int(tele_end["per_core_completed"][c] - tele_start["per_core_completed"][c])
            for c in range(ncores)
        ],
        "hw_cycles": int(tele_end["total_hw_cycles"] - tele_start["total_hw_cycles"]),
        "failed_jobs": int(tele_end["failed_jobs"] - tele_start["failed_jobs"]),
    }
    if tele_start.get("h2c_bytes") is not None and tele_end.get("h2c_bytes") is not None:
        out["h2c_bytes"] = max(0, int(tele_end["h2c_bytes"]) - int(tele_start["h2c_bytes"]))
    if tele_start.get("c2h_bytes") is not None and tele_end.get("c2h_bytes") is not None:
        out["c2h_bytes"] = max(0, int(tele_end["c2h_bytes"]) - int(tele_start["c2h_bytes"]))
    if (
        tele_start.get("total_stall_cycles") is not None
        and tele_end.get("total_stall_cycles") is not None
    ):
        out["stall_cycles"] = max(
            0, int(tele_end["total_stall_cycles"]) - int(tele_start["total_stall_cycles"])
        )
    return out


def summarize_ort_profile_json(
    profile_path: Path | str,
    *,
    base_dir: Path | str | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Parse an ONNX Runtime Chrome-trace profile JSON into a portable summary dict.

    Never emits absolute filesystem paths and raises on malformed files so callers
    can wrap it in non-fatal error handling.
    """
    p = Path(profile_path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"ORT profile JSON root must be a list, got {type(raw).__name__}.")

    by_op: dict[str, dict[str, int]] = {}
    total_node_events = 0
    total_node_us = 0
    custom_op_count = 0
    custom_op_us = 0
    host_op_count = 0
    host_op_us = 0

    for ev in raw:
        if not isinstance(ev, dict):
            continue
        if str(ev.get("cat", "")) != "Node":
            continue
        dur = ev.get("dur")
        if not isinstance(dur, (int, float)) or isinstance(dur, bool):
            continue
        dur_us = max(0, int(round(float(dur))))
        args = ev.get("args")
        op_name = (
            str(args.get("op_name", ""))
            if isinstance(args, dict) and args.get("op_name")
            else str(ev.get("name", "unknown"))
        )
        total_node_events += 1
        total_node_us += dur_us
        if op_name == LITENPU_CUSTOM_OP_NAME:
            custom_op_count += 1
            custom_op_us += dur_us
        else:
            host_op_count += 1
            host_op_us += dur_us
        rec = by_op.get(op_name)
        if rec is None:
            by_op[op_name] = {"count": 1, "total_us": dur_us, "max_us": dur_us}
        else:
            rec["count"] += 1
            rec["total_us"] += dur_us
            if dur_us > rec["max_us"]:
                rec["max_us"] = dur_us

    ranked = sorted(
        (
            {
                "op_name": op_name,
                "count": int(st["count"]),
                "total_us": int(st["total_us"]),
                "max_us": int(st["max_us"]),
            }
            for op_name, st in by_op.items()
        ),
        key=lambda item: (-item["total_us"], item["op_name"]),
    )
    cap = max(1, int(top_k))
    return {
        "enabled": True,
        "status": "ok",
        "profile_file": sanitize_telemetry_path(p, base_dir=base_dir),
        "total_events": len(raw),
        "total_node_events": int(total_node_events),
        "total_node_us": int(total_node_us),
        "litenpu_custom_op_count": int(custom_op_count),
        "litenpu_custom_op_us": int(custom_op_us),
        "host_op_count": int(host_op_count),
        "host_op_us": int(host_op_us),
        "top_ops": ranked[:cap],
    }


def format_chat_prompt(
    prompt: str,
    bundle_dir: Path,
    raw_prompt: bool = False,
    *,
    thinking: bool = False,
    effort: str | None = None,
    num_images: int = 0,
) -> str:
    """Format a single-turn chat prompt using the shared `chat_common` template protocol.

    When `num_images > 0`, each image emits the Qwen3.5 chat-template content
    placeholder `<|vision_start|><|image_pad|><|vision_end|>` before the user
    text (images-first convention matching content list `[image, text]`). The
    text-only path (`num_images == 0`) is byte-identical to previous behavior.
    """
    n_img = int(num_images)
    if n_img < 0:
        raise ValueError(f"num_images must be >= 0, got {num_images}.")
    if raw_prompt:
        if n_img > 0:
            raise ValueError("Raw prompts cannot be combined with image inputs; use chat formatting.")
        return prompt
    spec = detect_chat_template(Path(bundle_dir))
    if spec.family == "plain":
        if n_img > 0:
            raise ValueError(
                "Image prompt formatting requires a chatml chat template "
                "(Qwen3.5 multimodal); bundle template family is 'plain'."
            )
        return prompt
    user_content = prompt
    if n_img > 0:
        if spec.family != "chatml":
            raise ValueError(
                f"Image prompt formatting requires a chatml chat template; got family "
                f"'{spec.family}'."
            )
        user_content = (IMAGE_CONTENT_PLACEHOLDER * n_img) + prompt
    return spec.format_first_turn(
        ChatConfig.system_prompt,
        user_content,
        thinking=thinking,
        effort=effort,
    )


def _select_manifest_island_records(
    manifest: dict[str, Any],
    *,
    max_layers_check: int,
    include_lm_head: bool = True,
) -> list[dict[str, Any]]:
    """Select decoder islands up to `max_layers_check` plus the `lm_head` island.

    Rewrite manifests keep 4 decoder islands per layer followed by the optional
    `lm_head` island at the end; export manifests use `layers` + `lm_head_island`
    and do not take this path.
    """
    islands = manifest.get("islands")
    if not isinstance(islands, list):
        return []
    records = [rec for rec in islands if isinstance(rec, dict)]
    n_decoder = max(1, int(max_layers_check)) * 4
    selected = list(records[:n_decoder])
    if not include_lm_head:
        return selected

    lm_head_rec: dict[str, Any] | None = None
    for rec in records:
        if str(rec.get("name", "")) == "lm_head":
            lm_head_rec = rec
            break
    if lm_head_rec is None:
        for rec in records:
            outputs = rec.get("outputs")
            if not isinstance(outputs, list):
                continue
            if any(
                isinstance(out, dict) and str(out.get("orig_output", "")) == "logits"
                for out in outputs
            ):
                lm_head_rec = rec
                break
    if lm_head_rec is not None and all(rec is not lm_head_rec for rec in selected):
        selected.append(lm_head_rec)
    return selected


def verify_bundle_hw_parity(
    bundle_dir: Path,
    plugin_so: Path,
    hw_dir: Path | None,
    uri: str,
    max_layers_check: int = 2,
    seq_lens: tuple[int, ...] = (1, 35),
    include_lm_head: bool = True,
) -> dict[str, Any]:
    """Verify 0-ULP bit-exact parity between live ORT `LiteNPUSubgraph` and `GoldenTileEmulator`."""
    from onnx import TensorProto, helper
    import onnxruntime as ort

    from litenpu.common import HWFeature, load_hw_config_from_dir
    from litenpu.compiler.emulator import GoldenTileEmulator

    bundle_dir = Path(bundle_dir)
    manifest = json.loads((bundle_dir / "llm_manifest.json").read_text(encoding="utf-8"))
    if hw_dir is not None:
        hw_cfg = load_hw_config_from_dir(hw_dir)
    else:
        g = manifest["hw_geometry"]
        hw_cfg = HardwareConfig(
            tile_m=int(g["tile_m"]),
            tile_n=int(g["tile_n"]),
            tile_k=int(g["tile_k"]),
            simd_k=int(g["simd_k"]),
            lanes_n=int(g["lanes_n"]),
            dma_bus_width=int(g["dma_bus_width"]),
            onchip_arena_bytes=int(g["onchip_arena_bytes"]),
            features=HWFeature(int(g["feature_mask"])),
        )

    pkgs_dir = bundle_dir / "pkgs"
    unit_in_scale = float(UNIT_INPUT_SCALE)

    # Build unified list of `(label, m1_pkg, prefill_pkg, shards_meta, in_dim, [(out_name, out_dim, out_scale)])`.
    probe_islands: list[
        tuple[str, str, str, list[dict[str, Any]] | None, int, list[tuple[str, int, float]]]
    ] = []

    def _append_island_record(rec: dict[str, Any]) -> None:
        shards_rec = rec.get("shards") if int(rec.get("num_shards", 1)) >= 2 else None
        probe_islands.append((
            str(rec["name"]),
            str(rec.get("m1_pkg", "")),
            str(rec.get("prefill_pkg", "")),
            shards_rec,
            int(rec["in_dim"]),
            [(str(o["name"]), int(o["out_dim"]), float(o["out_scale"])) for o in rec["outputs"]],
        ))

    if "islands" in manifest:
        n_layers = min(int(manifest["llm_config"]["num_hidden_layers"]), int(max_layers_check))
        for rec in _select_manifest_island_records(
            manifest,
            max_layers_check=max_layers_check,
            include_lm_head=include_lm_head,
        ):
            _append_island_record(rec)
    else:
        lcfg = manifest["llm_config"]
        d_model = int(lcfg["hidden_size"])
        d_ffn = int(lcfg["intermediate_size"])
        q_dim = int(lcfg["num_attention_heads"]) * int(lcfg["head_dim"])
        kv_dim = int(lcfg["num_key_value_heads"]) * int(lcfg["head_dim"])
        n_layers = min(int(lcfg["num_hidden_layers"]), max_layers_check)
        prefill_m = int(manifest.get("prefill_m", 32))
        for i in range(n_layers):
            layer_rec = manifest["layers"][i]
            sc = layer_rec["out_scales"]
            layer_shards = layer_rec.get("islands_shards", {})
            for iname, in_d, outs_meta in (
                ("qkv", d_model, [("q", q_dim, sc["q"]), ("k", kv_dim, sc["k"]), ("v", kv_dim, sc["v"])]),
                ("o", q_dim, [("o", d_model, sc["o"])]),
                ("gate_up", d_model, [("gate", d_ffn, sc["gate"]), ("up", d_ffn, sc["up"])]),
                ("down", d_ffn, [("down", d_model, sc["down"])]),
            ):
                shards_rec = layer_shards.get(iname)
                if shards_rec and len(shards_rec) >= 2:
                    probe_islands.append((f"l{i}_{iname}", "", "", shards_rec, in_d, outs_meta))
                else:
                    m1_name = f"layer_{i:02d}_{iname}_m1.pkg.bin"
                    mp_name = f"layer_{i:02d}_{iname}_m{prefill_m}.pkg.bin" if prefill_m > 1 else ""
                    probe_islands.append((f"l{i}_{iname}", m1_name, mp_name, None, in_d, outs_meta))
        lm_head_rec = manifest.get("lm_head_island")
        if include_lm_head and isinstance(lm_head_rec, dict):
            _append_island_record(lm_head_rec)

    prev_uri = os.environ.get("LITENPU_DEVICE_URI")
    prev_pkg_dir = os.environ.get("LITENPU_ORT_PKG_DIR")
    os.environ["LITENPU_DEVICE_URI"] = uri
    os.environ["LITENPU_ORT_PKG_DIR"] = str(pkgs_dir)
    checked = 0
    max_diff_all = 0.0
    rng = np.random.default_rng(999)

    try:
        for label, m1_name, mp_name, shards_rec, in_d, outs_meta in probe_islands:
            if shards_rec is not None and len(shards_rec) >= 2:
                shard_files = [(str(s_info["m1_pkg"]), str(s_info.get("prefill_pkg") or "")) for s_info in shards_rec]
                all_binds = [
                    [
                        ShardOutputBinding(
                            node_out_idx=int(b["node_out_idx"]),
                            map_mode=int(b["map_mode"]),
                            axis=int(b["axis"]),
                            slice_offset=int(b["slice_offset"]),
                            slice_extent=int(b["slice_extent"]),
                        )
                        for b in s_info["out_bindings"]
                    ]
                    for s_info in shards_rec
                ]
                attrs = build_llm_island_subgraph_attrs(shard_files, all_binds, strip_batch_enable=True)
            else:
                attrs = build_llm_island_subgraph_attrs([(m1_name, mp_name)], [[]], strip_batch_enable=True)

            out_names = [om[0] for om in outs_meta]
            probe_g = helper.make_graph(
                [helper.make_node(LITENPU_CUSTOM_OP_NAME, ["u"], out_names, domain=LITENPU_CUSTOM_OP_DOMAIN, **attrs)],
                f"parity_{label}",
                [helper.make_tensor_value_info("u", TensorProto.FLOAT, ["B", "S", in_d])],
                [helper.make_tensor_value_info(n, TensorProto.FLOAT, ["B", "S", od]) for n, od, _ in outs_meta],
            )
            probe_m = helper.make_model(
                probe_g,
                opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1)],
                ir_version=8,
            )
            so = ort.SessionOptions()
            so.register_custom_ops_library(str(plugin_so))
            sess = ort.InferenceSession(probe_m.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
            # Huge LM-head islands (e.g. 32K-248K vocab) would take minutes if the Python
            # golden emulator ran every sequence row; still 0-ULP check the full output width
            # on the first & last row of every requested sequence length.
            huge_output = max((int(od) for _, od, _ in outs_meta), default=0) > 32768

            if shards_rec is not None and len(shards_rec) >= 2:
                shard_emus = [
                    GoldenTileEmulator(str(pkgs_dir / str(s_info["m1_pkg"])), hw_config=hw_cfg)
                    for s_info in shards_rec
                ]
                for seq_len in seq_lens:
                    uq_all = rng.integers(-127, 128, size=(1, seq_len, in_d), dtype=np.int8)
                    u = uq_all.astype(np.float32) * np.float32(unit_in_scale)
                    got_list = sess.run(None, {"u": u})
                    row_indices = (
                        sorted({0, seq_len - 1}) if huge_output else list(range(seq_len))
                    )
                    for r in row_indices:
                        uq = uq_all[0, r : r + 1]
                        for s_i, s_info in enumerate(shards_rec):
                            ref_list = list(shard_emus[s_i].run_multi([uq]).values())
                            for local_j, b in enumerate(s_info["out_bindings"]):
                                oi = int(b["node_out_idx"])
                                _, od, osc = outs_meta[oi]
                                if int(b["map_mode"]) == OUT_MAP_WHOLE:
                                    y_ref = ref_list[local_j].reshape(1, od).astype(np.float32) * np.float32(osc)
                                    got_slice = got_list[oi][0, r : r + 1]
                                else:
                                    c0 = int(b["slice_offset"])
                                    ext = int(b["slice_extent"])
                                    y_ref = ref_list[local_j].reshape(1, ext).astype(np.float32) * np.float32(osc)
                                    got_slice = got_list[oi][0, r : r + 1, c0 : c0 + ext]
                                diff = float(np.max(np.abs(got_slice - y_ref)))
                                max_diff_all = max(max_diff_all, diff)
                                if diff > 0.0:
                                    raise AssertionError(
                                        f"Sharded island {label} shard={s_i} out={oi} seq_len={seq_len} row={r} mismatch: diff={diff}"
                                    )
                    checked += 1
            else:
                emu = GoldenTileEmulator(str(pkgs_dir / m1_name), hw_config=hw_cfg)
                for seq_len in seq_lens:
                    # Sample exact INT8-grid FP32 inputs so FP32->INT8 rounding has zero
                    # half-tie ambiguity between Python float64 and C float32 quantization.
                    uq_all = rng.integers(-127, 128, size=(1, seq_len, in_d), dtype=np.int8)
                    u = uq_all.astype(np.float32) * np.float32(unit_in_scale)
                    got_list = sess.run(None, {"u": u})
                    row_indices = (
                        sorted({0, seq_len - 1}) if huge_output else list(range(seq_len))
                    )
                    for r in row_indices:
                        uq = uq_all[0, r : r + 1]
                        ref_list = list(emu.run_multi([uq]).values())
                        for j, (_, od, osc) in enumerate(outs_meta):
                            y_ref = ref_list[j].reshape(1, od).astype(np.float32) * np.float32(osc)
                            diff = float(np.max(np.abs(got_list[j][0, r : r + 1] - y_ref)))
                            max_diff_all = max(max_diff_all, diff)
                            if diff > 0.0:
                                raise AssertionError(
                                    f"Island {label} out={j} seq_len={seq_len} row={r} mismatch: diff={diff}"
                                )
                    checked += 1
            del sess
    finally:
        if prev_uri is None:
            os.environ.pop("LITENPU_DEVICE_URI", None)
        else:
            os.environ["LITENPU_DEVICE_URI"] = prev_uri
        if prev_pkg_dir is None:
            os.environ.pop("LITENPU_ORT_PKG_DIR", None)
        else:
            os.environ["LITENPU_ORT_PKG_DIR"] = prev_pkg_dir

    return {
        "layers_checked": n_layers,
        "cases_checked": checked,
        "max_abs_diff": max_diff_all,
        "verdict": "PASS (0-ULP)" if max_diff_all == 0.0 else "FAIL",
    }
