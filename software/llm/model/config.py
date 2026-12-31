#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Model configuration parsing, normalization, and capability summary.

Pure stdlib module (no `onnx`, `onnxruntime`, `cv2`, or sibling imports outside
`software/llm/model/`). Preserves exact field/behavior fidelity with legacy
`llm_common.LlmConfig` while adding `load_llm_model_config` for bundle and HF
model directories.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping


SPECIAL_STOP_TOKENS: tuple[str, ...] = (
    "<|im_end|>",
    "<|eot_id|>",
    "<|end_of_text|>",
    "<|endoftext|>",
    "</s>",
)

# Canonical HF/model-config `model_type` -> onnxruntime-genai **text decoder**
# `model.type` mapping.  onnxruntime-genai 0.20 reserves bare `gemma3` and
# `qwen3_5` for the multimodal model-package API; flat `model.onnx` decoder
# bundles must use the `*_text` decoder types.  DeepSeek R1 Distill Qwen models
# are standard Qwen2 decoders (`qwen2`), not a separate GenAI type.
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

GENAI_SUPPORTED_TEXT_MODEL_TYPES: frozenset[str] = frozenset(
    _KNOWN_GENAI_MODEL_TYPES.values()
)

STATE_LAYOUT_KV_ONLY = "kv_only"
STATE_LAYOUT_HYBRID_GDN = "hybrid_gdn"


def normalize_model_type(model_type: Any, default: str = "llama") -> str:
    """Return a lowercase, stripped HF `model_type` (or `default` when absent)."""
    if model_type is None:
        return default
    text = str(model_type).strip().lower()
    return text if text else default


def genai_model_type_for_config(llm_cfg: Mapping[str, Any] | LlmModelConfig) -> str:
    """Map an HF model config / manifest `llm_config` to a GenAI text decoder type."""
    if isinstance(llm_cfg, LlmModelConfig):
        raw_type = normalize_model_type(llm_cfg.model_type, default="")
        text_type = normalize_model_type(llm_cfg.text_model_type, default="")
    elif isinstance(llm_cfg, Mapping):
        raw_type = normalize_model_type(llm_cfg.get("model_type"), default="")
        text_type = normalize_model_type(llm_cfg.get("text_model_type"), default="")
    else:
        return "llama"
    for candidate in (raw_type, text_type):
        if candidate in _KNOWN_GENAI_MODEL_TYPES:
            return _KNOWN_GENAI_MODEL_TYPES[candidate]
    return "llama"


def resolve_text_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Return a flat text-model config mapping for top-level or nested HF configs.

    Standard decoder-only configs (Llama/Qwen2/Qwen3/Qwen2.5) are returned as a
    shallow copy. Wrapper configs (Qwen3.5 `qwen3_5`, multimodal Gemma3 `gemma3`)
    start from top-level keys and apply the nested `text_config` on top, so any
    key present in both (including token ids such as `bos_token_id` /
    `eos_token_id`) takes the `text_config` value. Top-level metadata not
    repeated in `text_config` (e.g. `architectures`, `vision_config`, vision
    token ids) remains available. The wrapper `model_type` is normalized and
    kept from the top level when present (falling back to the nested text type);
    the nested text type is exposed separately via `LlmModelConfig.text_model_type`
    and `resolve_model_types()`.
    """
    if not isinstance(cfg, Mapping):
        raise TypeError(f"HF config must be a dict, got {type(cfg).__name__}.")
    text = cfg.get("text_config")
    if not isinstance(text, Mapping):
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


def resolve_model_types(cfg: Mapping[str, Any]) -> tuple[str, str]:
    """Return normalized `(model_type, text_model_type)` for a top-level or nested HF config."""
    top_type = normalize_model_type(cfg.get("model_type"), default="")
    text = cfg.get("text_config")
    text_type = (
        normalize_model_type(text.get("model_type"), default="")
        if isinstance(text, Mapping)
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


def _is_nested_rope_parameters(raw_rp: Mapping[str, Any]) -> bool:
    if not raw_rp:
        return False
    if any(k in raw_rp for k in (*_ROPE_MAIN_BLOCK_KEYS, *_ROPE_LOCAL_BLOCK_KEYS)):
        return True
    return all(isinstance(v, Mapping) for v in raw_rp.values())


def _rope_parameters_parts(
    raw_rp: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Split HF `rope_parameters` into `(flat, main_block, local_block)`.

    HF configs use either a flat parameter mapping (e.g. Qwen3.5
    `rope_parameters.rope_theta` / `mrope_section`) or per-attention-type nested
    blocks (e.g. Gemma3 `rope_parameters.full_attention` / `sliding_attention`).
    """
    if not isinstance(raw_rp, Mapping):
        return {}, {}, {}
    if not _is_nested_rope_parameters(raw_rp):
        return dict(raw_rp), {}, {}
    main: dict[str, Any] = {}
    for key in _ROPE_MAIN_BLOCK_KEYS:
        block = raw_rp.get(key)
        if isinstance(block, Mapping):
            main = dict(block)
            break
    if not main:
        main = next(
            (dict(v) for v in raw_rp.values() if isinstance(v, Mapping)),
            {},
        )
    local: dict[str, Any] = {}
    for key in _ROPE_LOCAL_BLOCK_KEYS:
        block = raw_rp.get(key)
        if isinstance(block, Mapping):
            local = dict(block)
            break
    return {}, main, local


def _rope_block_has_scaling(block: Mapping[str, Any]) -> bool:
    rope_type = block.get("rope_type", block.get("type"))
    if rope_type is not None and str(rope_type).strip().lower() not in ("", "default"):
        return True
    return any(key not in _ROPE_BASE_KEYS for key in block)


def _nested_rope_scaling(
    main: Mapping[str, Any], local: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Return a scaling dict for nested `rope_parameters` only if scaling is configured."""
    if _rope_block_has_scaling(main):
        return dict(main)
    if _rope_block_has_scaling(local):
        return dict(local)
    return None


@dataclass(frozen=True)
class LlmModelConfig:
    """Normalized LLM architecture/config dataclass (ported from `llm_common.LlmConfig`)."""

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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_hf_dict(
        cls, cfg: Mapping[str, Any], max_layers: int | None = None
    ) -> LlmModelConfig:
        tc = resolve_text_config(cfg)
        model_type, text_model_type = resolve_model_types(cfg)
        if "text_model_type" in tc and tc["text_model_type"] and not isinstance(
            cfg.get("text_config"), Mapping
        ):
            text_model_type = normalize_model_type(tc["text_model_type"], default=model_type)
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
        if "eos_token_id" in tc:
            raw_eos = tc.get("eos_token_id")
        elif "eos_token_ids" in tc:
            raw_eos = tc.get("eos_token_ids")
        else:
            raw_eos = 2
        if isinstance(raw_eos, (list, tuple)):
            eos_ids = tuple(int(x) for x in raw_eos) if raw_eos else (2,)
        elif raw_eos is None:
            eos_ids = (2,)
        else:
            eos_ids = (int(raw_eos),)
        raw_bos = tc.get("bos_token_id")
        bos_id = int(raw_bos) if raw_bos is not None else None
        raw_rs = tc.get("rope_scaling")
        raw_rp = tc.get("rope_parameters")
        rope_flat, rope_main, rope_local = _rope_parameters_parts(raw_rp)
        if isinstance(raw_rs, Mapping):
            rope_scaling: dict[str, Any] | None = dict(raw_rs)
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
        vision_config = dict(raw_vision) if isinstance(raw_vision, Mapping) else None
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
            mrope_interleaved=(
                bool(raw_mrope_interleaved) if raw_mrope_interleaved is not None else False
            ),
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
                int(tc["vision_start_token_id"])
                if tc.get("vision_start_token_id") is not None
                else None
            ),
            vision_end_token_id=(
                int(tc["vision_end_token_id"])
                if tc.get("vision_end_token_id") is not None
                else None
            ),
        )

    @classmethod
    def from_manifest_dict(
        cls, data: Mapping[str, Any], max_layers: int | None = None
    ) -> LlmModelConfig:
        """Parse a bundle `llm_manifest.json` `llm_config` dict (tolerating partial test stubs)."""
        if not isinstance(data, Mapping):
            raise TypeError(f"Manifest llm_config must be a mapping, got {type(data).__name__}.")
        filled = dict(data)
        hidden = int(filled.get("hidden_size", 0) or 0)
        head_dim = int(filled.get("head_dim", 0) or 0)
        n_kv = filled.get("num_key_value_heads")
        if "num_attention_heads" not in filled or filled["num_attention_heads"] is None:
            if hidden > 0 and head_dim > 0 and hidden % head_dim == 0:
                filled["num_attention_heads"] = hidden // head_dim
            elif n_kv is not None and int(n_kv) > 0:
                filled["num_attention_heads"] = int(n_kv)
            else:
                filled["num_attention_heads"] = 1
        filled.setdefault("hidden_size", hidden)
        filled.setdefault("intermediate_size", 0)
        filled.setdefault("num_hidden_layers", 0)
        filled.setdefault("vocab_size", 0)
        return cls.from_hf_dict(filled, max_layers=max_layers)


# Legacy name alias for seamless compatibility with `llm_common.LlmConfig`.
LlmConfig = LlmModelConfig


def load_llm_model_config(
    path_or_dir: Path | str,
    *,
    max_layers: int | None = None,
) -> LlmModelConfig:
    """Load `LlmModelConfig` from a bundle/model directory, `config.json`, or `llm_manifest.json`."""
    target = Path(path_or_dir)
    if target.is_file():
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected JSON object in '{target}', got {type(raw).__name__}.")
        if isinstance(raw.get("llm_config"), Mapping):
            sibling_cfg = target.parent / "config.json"
            if sibling_cfg.is_file():
                base_raw = json.loads(sibling_cfg.read_text(encoding="utf-8"))
                if isinstance(base_raw, Mapping):
                    merged = resolve_text_config(base_raw)
                    merged.update(raw["llm_config"])
                    return LlmModelConfig.from_manifest_dict(merged, max_layers=max_layers)
            return LlmModelConfig.from_manifest_dict(raw["llm_config"], max_layers=max_layers)
        return LlmModelConfig.from_hf_dict(raw, max_layers=max_layers)

    if not target.is_dir():
        raise FileNotFoundError(f"Model config path not found: {target}")

    manifest_path = target / "llm_manifest.json"
    config_path = target / "config.json"
    manifest_lcfg: Mapping[str, Any] | None = None
    hf_raw: Mapping[str, Any] | None = None

    if manifest_path.is_file():
        raw_m = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(raw_m, Mapping) and isinstance(raw_m.get("llm_config"), Mapping):
            manifest_lcfg = raw_m["llm_config"]
    if config_path.is_file():
        raw_c = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(raw_c, Mapping):
            hf_raw = raw_c

    if hf_raw is not None and manifest_lcfg is not None:
        merged = resolve_text_config(hf_raw)
        _, nested_text_type = resolve_model_types(hf_raw)
        merged.setdefault("text_model_type", nested_text_type)
        for k, v in manifest_lcfg.items():
            if v is not None and not (k in ("model_type", "text_model_type") and v == ""):
                merged[k] = v
        return LlmModelConfig.from_manifest_dict(merged, max_layers=max_layers)
    if manifest_lcfg is not None:
        return LlmModelConfig.from_manifest_dict(manifest_lcfg, max_layers=max_layers)
    if hf_raw is not None:
        return LlmModelConfig.from_hf_dict(hf_raw, max_layers=max_layers)

    raise FileNotFoundError(
        f"Neither 'llm_manifest.json' nor 'config.json' found in '{target}'."
    )


def load_tokenizer_config(bundle_dir: Path | str) -> dict[str, Any]:
    """Load `tokenizer_config.json` from `bundle_dir` (returns `{}` if absent)."""
    p = Path(bundle_dir)
    tc_path = p if p.is_file() else p / "tokenizer_config.json"
    if not tc_path.is_file():
        return {}
    raw = json.loads(tc_path.read_text(encoding="utf-8"))
    return dict(raw) if isinstance(raw, Mapping) else {}


@dataclass(frozen=True)
class ModelCapabilities:
    """Architecture/capability summary derived from an HF config or `LlmModelConfig`."""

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
        return asdict(self)


def detect_model_capabilities(
    config: LlmModelConfig | Mapping[str, Any],
) -> ModelCapabilities:
    """Summarize architecture/state/multimodal capabilities from a config or `LlmModelConfig`."""
    cfg = config if isinstance(config, LlmModelConfig) else LlmModelConfig.from_hf_dict(config)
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
        vision_num_heads=_int_or_zero(
            vision.get("num_heads", vision.get("num_attention_heads"))
        ),
        image_token_id=cfg.image_token_id,
        video_token_id=cfg.video_token_id,
        vision_start_token_id=cfg.vision_start_token_id,
        vision_end_token_id=cfg.vision_end_token_id,
    )
