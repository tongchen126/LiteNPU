#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""`onnxruntime-genai` execution backend (`LitenpuGenaiRunner` & `GenaiMultiTurnBackend`).

Strict isolation contract:
  * ZERO imports of `onnxruntime`, `litenpu.software.llm.backend.ort`,
    `frontend/*`, `targets/*`, or legacy flat `software/llm/*.py` modules.
  * Loads `onnxruntime_genai` cleanly (without pulling `onnxruntime`) and
    keeps bundle inspection / config normalization usable even on hosts
    without `onnxruntime_genai` installed.
  * Registers `liblitenpu_ort.so` dynamically in memory via `og.Config.overlay`
    so on-disk `genai_config.json` remains 100% portable (zero absolute paths).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Sequence

import onnx
from onnx import TensorProto

try:
    import onnxruntime_genai as _og_mod  # type: ignore
except ImportError:
    _og_mod = None

from litenpu.software.llm.backend.base import (
    BaseLlmRunner,
    BaseMultiTurnBackend,
    clean_prefix_token_count,
    image_unsupported_hint,
    stream_holdback_chars,
    trim_stop_strings,
)
from litenpu.software.llm.common.telemetry import (
    collect_hw_fingerprint,
    query_device_telemetry,
    summarize_hw_telemetry_delta,
)
from litenpu.software.llm.common.tokenizer import (
    SPECIAL_STOP_TOKENS,
    format_chat_prompt,
    load_hf_tokenizer,
)
from litenpu.software.llm.model.config import (
    GENAI_SUPPORTED_TEXT_MODEL_TYPES,
    LlmModelConfig,
    STATE_LAYOUT_HYBRID_GDN,
    genai_model_type_for_config,
    load_llm_model_config,
    normalize_model_type,
)
from litenpu.software.llm.model.registry import detect_model_adapter


# --------------------------------------------------------------------------- #
# Portable `genai_config.json` Synthesis & Normalization                      #
# --------------------------------------------------------------------------- #

_KNOWN_GENAI_INPUT_MODEL_TYPES: frozenset[str] = frozenset(
    set(GENAI_SUPPORTED_TEXT_MODEL_TYPES)
    | {"llama3", "qwen3_5", "qwen3_5_moe", "gemma3", "gemma3_vl_text"}
)

_STATE_FAMILY_FILTERS: tuple[str, ...] = (
    "past_key",
    "past_value",
    "present_key",
    "present_value",
    "past_conv",
    "past_recurrent",
    "present_conv",
    "present_recurrent",
)

_GENAI_INPUT_TEMPLATE_FAMILIES: dict[str, str] = {
    "past_key_names": "past_key",
    "past_value_names": "past_value",
    "past_conv_names": "past_conv",
    "past_recurrent_names": "past_recurrent",
}

_GENAI_OUTPUT_TEMPLATE_FAMILIES: dict[str, str] = {
    "present_key_names": "present_key",
    "present_value_names": "present_value",
    "present_conv_names": "present_conv",
    "present_recurrent_names": "present_recurrent",
}

_GENAI_DIRECT_INPUT_KEYS: tuple[str, ...] = (
    "input_ids",
    "inputs_embeds",
    "attention_mask",
    "position_ids",
)


def _state_family_names(names: Sequence[str], family: str) -> list[str]:
    out: list[str] = []
    for nm in names:
        low = str(nm).lower()
        if family == "past_key":
            ok = (
                "past" in low
                and (low.endswith(".key") or low.endswith("_key"))
                and "conv" not in low
                and "recurrent" not in low
            )
        elif family == "past_value":
            ok = (
                "past" in low
                and (
                    low.endswith(".value")
                    or low.endswith("_value")
                    or low.endswith(".val")
                    or low.endswith("_val")
                )
                and "conv" not in low
                and "recurrent" not in low
            )
        elif family == "present_key":
            ok = (
                "present" in low
                and (low.endswith(".key") or low.endswith("_key"))
                and "conv" not in low
                and "recurrent" not in low
            )
        elif family == "present_value":
            ok = (
                "present" in low
                and (
                    low.endswith(".value")
                    or low.endswith("_value")
                    or low.endswith(".val")
                    or low.endswith("_val")
                )
                and "conv" not in low
                and "recurrent" not in low
            )
        elif family == "past_conv":
            ok = "past" in low and "conv" in low
        elif family == "past_recurrent":
            ok = "past" in low and "recurrent" in low
        elif family == "present_conv":
            ok = "present" in low and "conv" in low
        elif family == "present_recurrent":
            ok = "present" in low and "recurrent" in low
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

    logits_name = (
        "logits" if "logits" in out_names else (out_names[0] if out_names else "logits")
    )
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
    onnx_path: Path | str,
    llm_cfg: dict[str, Any],
    existing_genai_cfg: dict[str, Any] | None = None,
    *,
    max_seq_len: int | None = None,
    repair_existing_io: bool = False,
) -> dict[str, Any]:
    """Build or normalize a portable `genai_config.json` dict matching `model.onnx` IO."""
    onnx_p = Path(onnx_path)
    graph_io = _derive_genai_graph_io(onnx_p)
    genai_type = genai_model_type_for_config(llm_cfg)

    if existing_genai_cfg is not None:
        cfg = deepcopy(existing_genai_cfg)
        model_sec = cfg.setdefault("model", {})
        dec_sec = model_sec.setdefault("decoder", {})
        model_sec["type"] = genai_type
        dec_sec["filename"] = onnx_p.name
        sess_opts = dec_sec.setdefault("session_options", {})
        sess_opts.pop("custom_ops_library", None)
        sess_opts.pop("custom_ops_libraries", None)
        sess_opts.setdefault("log_id", "onnxruntime-genai")
        sess_opts.setdefault("provider_options", [])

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
            {int(x) for x in raw_eos}
            if isinstance(raw_eos, (list, tuple))
            else {int(raw_eos)}
        )
        if "eos_token_id" not in model_sec and eos_list:
            model_sec["eos_token_id"] = eos_list if len(eos_list) > 1 else eos_list[0]
        if "bos_token_id" not in model_sec:
            model_sec["bos_token_id"] = (
                int(llm_cfg["bos_token_id"])
                if llm_cfg.get("bos_token_id") is not None
                else eos_list[0]
            )
        if "pad_token_id" not in model_sec:
            model_sec["pad_token_id"] = eos_list[0]
        if "vocab_size" not in model_sec and llm_cfg.get("vocab_size") is not None:
            model_sec["vocab_size"] = int(llm_cfg["vocab_size"])
        ctx_len = int(
            model_sec.get("context_length", llm_cfg.get("max_position_embeddings", 4096))
        )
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
    eos_set: set[int] = (
        set(int(x) for x in raw_eos)
        if isinstance(raw_eos, (list, tuple))
        else {int(raw_eos)}
    )
    tok_json = onnx_p.parent / "tokenizer.json"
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
    bos_id = (
        int(llm_cfg["bos_token_id"])
        if llm_cfg.get("bos_token_id") is not None
        else eos_list[0]
    )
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
                "filename": onnx_p.name,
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


def ensure_genai_config(bundle_dir: Path | str, *, overwrite: bool = False) -> Path:
    """Ensure `bundle_dir / 'genai_config.json'` exists and is normalized for `model.onnx`."""
    bdir = Path(bundle_dir)
    dst = bdir / "genai_config.json"
    manifest = json.loads((bdir / "llm_manifest.json").read_text(encoding="utf-8"))
    existing = None
    if dst.is_file():
        try:
            raw_existing = json.loads(dst.read_text(encoding="utf-8"))
            if isinstance(raw_existing, dict):
                existing = raw_existing
        except Exception:
            existing = None
    max_seq = manifest.get("max_seq_len")
    cfg_dict = build_genai_config_dict(
        bdir / "model.onnx",
        manifest["llm_config"],
        existing,
        max_seq_len=int(max_seq) if max_seq is not None else None,
        repair_existing_io=True,
    )
    if overwrite or existing is None or cfg_dict != existing:
        dst.write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    return dst


# --------------------------------------------------------------------------- #
# GenAI Bundle Compatibility Preflight & Plugin Overlay Validation            #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GenaiBundleInspection:
    """Pure static compatibility check result for the onnxruntime-genai backend."""

    supported: bool
    model_type: str
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "supported": bool(self.supported),
            "model_type": self.model_type,
            "reasons": list(self.reasons),
        }


# Backward-compatible name alias matching legacy `llm_common.GenaiBundleCompatibility`.
GenaiBundleCompatibility = GenaiBundleInspection


def genai_pure_ort_fallback_hint(bundle_dir: Path | str | None = None) -> str:
    """Return copy-pasteable unified ORT backend CLI commands for unsupported bundles."""
    bdir = str(bundle_dir) if bundle_dir is not None else "<bundle_dir>"
    return (
        "Use the pure onnxruntime backend instead (full input_ids/hybrid-GDN/vision support):\n"
        f"  python3 software/llm/chat_llm.py --backend ort --bundle-dir {bdir} "
        "--plugin <liblitenpu_ort.so> --uri npu:// --prompt \"...\" "
        "[--image <image.png> for Qwen3.5 vision bundles]\n"
        f"  python3 software/llm/chat_llm.py --backend ort --chat --bundle-dir {bdir} "
        "--plugin <liblitenpu_ort.so> --uri npu://"
    )


class GenaiBundleError(RuntimeError):
    """Clean GenAI backend configuration/preflight error (no traceback in CLIs)."""


class GenaiUnsupportedBundleError(GenaiBundleError):
    """Raised before `og.Config`/`og.Model` when a bundle cannot use GenAI."""

    def __init__(
        self,
        compatibility: GenaiBundleInspection,
        bundle_dir: Path | None = None,
    ) -> None:
        self.compatibility = compatibility
        self.inspection = compatibility
        self.bundle_dir = bundle_dir
        detail = "\n".join(f"  - {r}" for r in compatibility.reasons) or "  - unsupported bundle"
        super().__init__(
            f"onnxruntime-genai path does not support this bundle:\n{detail}\n"
            f"{genai_pure_ort_fallback_hint(bundle_dir)}"
        )


def check_plugin_overlay_path(plugin_so: Path | str, bundle_dir: Path | str) -> Path:
    """Validate `liblitenpu_ort.so` is within onnxruntime-genai's allowed overlay dirs."""
    plugin = Path(plugin_so).resolve()
    if not plugin.is_file():
        raise GenaiBundleError(f"custom ops plugin not found: {plugin}")
    cwd = Path.cwd().resolve()
    model_dir = Path(bundle_dir).resolve()
    if not (plugin.is_relative_to(cwd) or plugin.is_relative_to(model_dir)):
        raise GenaiBundleError(
            "custom ops library path is not within an onnxruntime-genai allowed directory "
            f"(model folder or current working directory): {plugin}. Run from the repository "
            "root (cwd containing build/) or place the plugin inside the bundle directory."
        )
    return plugin


def inspect_genai_bundle(bundle_dir: Path | str) -> GenaiBundleInspection:
    """Statically inspect bundle metadata/model IO for GenAI Generator compatibility."""
    bdir = Path(bundle_dir)
    reasons: list[str] = []

    manifest: dict[str, Any] = {}
    manifest_p = bdir / "llm_manifest.json"
    if manifest_p.is_file():
        try:
            raw_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            if isinstance(raw_manifest, dict):
                manifest = raw_manifest
        except Exception as exc:
            reasons.append(f"failed to parse llm_manifest.json: {exc}")
    lcfg = manifest.get("llm_config") if isinstance(manifest.get("llm_config"), dict) else {}

    hf_cfg: dict[str, Any] = {}
    cfg_p = bdir / "config.json"
    if cfg_p.is_file():
        try:
            raw_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            if isinstance(raw_cfg, dict):
                hf_cfg = raw_cfg
        except Exception:
            hf_cfg = {}
    text_cfg = hf_cfg.get("text_config") if isinstance(hf_cfg.get("text_config"), dict) else {}

    existing_type = ""
    genai_p = bdir / "genai_config.json"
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
        lcfg.get("text_model_type")
        if lcfg.get("text_model_type") is not None
        else text_cfg.get("model_type"),
        default="",
    )
    if not raw_top and not raw_text:
        raw_top = existing_type

    for role, candidate in (("model_type", raw_top), ("text_model_type", raw_text)):
        if candidate and candidate not in _KNOWN_GENAI_INPUT_MODEL_TYPES:
            reasons.append(
                f"unsupported {role} '{candidate}' for onnxruntime-genai "
                "(supported text decoders include qwen2, qwen3, gemma3_text, llama)"
            )
    model_type = genai_model_type_for_config({"model_type": raw_top, "text_model_type": raw_text})
    if not raw_top and not raw_text:
        reasons.append("missing model_type metadata for onnxruntime-genai")

    layer_types: list[Any] = []
    for src in (lcfg, hf_cfg, text_cfg):
        if (
            isinstance(src, dict)
            and isinstance(src.get("layer_types"), (list, tuple))
            and src.get("layer_types")
        ):
            layer_types = list(src["layer_types"])
            break
    state_layout = str(
        lcfg.get("state_layout")
        or manifest.get("state_layout")
        or hf_cfg.get("state_layout")
        or ""
    ).strip().lower()
    linear_layers = [str(t) for t in layer_types if "linear" in str(t).lower()]
    linear_fields = {
        k: int(v)
        for k, v in {
            "linear_num_key_heads": lcfg.get(
                "linear_num_key_heads", text_cfg.get("linear_num_key_heads")
            ),
            "linear_num_value_heads": lcfg.get(
                "linear_num_value_heads", text_cfg.get("linear_num_value_heads")
            ),
            "linear_conv_kernel_dim": lcfg.get(
                "linear_conv_kernel_dim", text_cfg.get("linear_conv_kernel_dim")
            ),
        }.items()
        if v is not None and int(v) > 0
    }
    full_interval = int(
        lcfg.get("full_attention_interval", text_cfg.get("full_attention_interval", 0)) or 0
    )
    hybrid_manifest = bool(
        state_layout == STATE_LAYOUT_HYBRID_GDN
        or linear_layers
        or linear_fields
        or full_interval > 0
    )

    vision_sidecar = manifest.get("vision_encoder_model")
    vision_config = (
        lcfg.get("vision_config")
        or text_cfg.get("vision_config")
        or hf_cfg.get("vision_config")
    )
    image_token_present = any(
        src.get("image_token_id") is not None for src in (lcfg, text_cfg, hf_cfg)
    )
    vision_bundle = bool(vision_sidecar or vision_config or image_token_present)

    in_names: list[str] = []
    out_names: list[str] = []
    graph_ok = False
    model_p = bdir / "model.onnx"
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
    ) or any(
        str(nm).lower().startswith(("present_conv", "present_recurrent")) for nm in out_names
    )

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
            f"({'; '.join(v_details)}); use `software/llm/chat_llm.py --backend ort --image <path>`"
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

    return GenaiBundleInspection(
        supported=not reasons,
        model_type=model_type,
        reasons=tuple(reasons),
    )


def require_genai_bundle_supported(bundle_dir: Path | str) -> GenaiBundleInspection:
    """Return compatibility info or raise `GenaiUnsupportedBundleError` with ORT hint."""
    bdir = Path(bundle_dir)
    compat = inspect_genai_bundle(bdir)
    if not compat.supported:
        raise GenaiUnsupportedBundleError(compat, bdir)
    return compat


def _import_og() -> Any:
    if _og_mod is not None:
        return _og_mod
    try:
        import onnxruntime_genai as og  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime-genai is not installed. Install a version matching your "
            "onnxruntime (e.g. `pip install --no-deps onnxruntime-genai`) or run "
            "with `software/llm/chat_llm.py --backend ort`."
        ) from exc
    return og


# --------------------------------------------------------------------------- #
# Single-Turn & Multi-Turn GenAI Runners                                      #
# --------------------------------------------------------------------------- #


class LitenpuGenaiRunner(BaseLlmRunner):
    """Context-managed `onnxruntime-genai` LLM runner backed by LiteNPU `liblitenpu_ort.so`."""

    engine: str = "onnxruntime-genai"

    def __init__(
        self,
        bundle_dir: Path | str,
        plugin_so: Path | str,
        uri: str,
        *,
        hw_dir: Path | str | None = None,
    ) -> None:
        self.engine = "onnxruntime-genai"
        self.bundle_dir = Path(bundle_dir)
        self.plugin_so = Path(plugin_so)
        self.uri = str(uri)
        self.hw_dir: Path | None = Path(hw_dir) if hw_dir is not None else None
        self.lib_so = self.plugin_so.parent / "liblitenpu.so"
        self.manifest = json.loads(
            (self.bundle_dir / "llm_manifest.json").read_text(encoding="utf-8")
        )
        self.lcfg = self.manifest["llm_config"]
        try:
            self.model_config = load_llm_model_config(self.bundle_dir)
        except Exception:
            self.model_config = LlmModelConfig.from_manifest_dict(self.lcfg)
        self.model_adapter = detect_model_adapter(
            self.bundle_dir, model_config=self.model_config
        )

        self.og: Any = None
        self.model: Any = None
        self.og_tok: Any = None
        self.load_s: float = 0.0
        self.vram_allocated_mib: float | None = None
        self.vram_total_mib: float | None = None
        self.device_name: str | None = None
        self.hw_fingerprint: dict[str, Any] | None = None
        self._prev_uri: str | None = None
        self._prev_pkg_dir: str | None = None

    def __enter__(self) -> LitenpuGenaiRunner:
        # Fail fast with a truthful pure-ORT hint BEFORE importing/building og.Config/Model.
        require_genai_bundle_supported(self.bundle_dir)
        self.og = _import_og()
        check_plugin_overlay_path(self.plugin_so, self.bundle_dir)
        ensure_genai_config(self.bundle_dir, overwrite=False)

        tele_before = query_device_telemetry(self.lib_so, self.uri)
        self._prev_uri = os.environ.get("LITENPU_DEVICE_URI")
        self._prev_pkg_dir = os.environ.get("LITENPU_ORT_PKG_DIR")
        os.environ["LITENPU_DEVICE_URI"] = self.uri
        os.environ["LITENPU_ORT_PKG_DIR"] = str(self.bundle_dir / "pkgs")

        try:
            t0 = time.monotonic()
            cfg = self.og.Config(str(self.bundle_dir))
            overlay = {
                "model": {
                    "decoder": {
                        "session_options": {
                            "custom_ops_library": str(self.plugin_so.resolve()),
                        }
                    }
                }
            }
            cfg.overlay(json.dumps(overlay))
            self.model = self.og.Model(cfg)
            self.og_tok = self.og.Tokenizer(self.model)
            self.load_s = time.monotonic() - t0
        except Exception:
            self.close()
            raise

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
        self.og_tok = None
        self.model = None
        if self._prev_uri is None:
            os.environ.pop("LITENPU_DEVICE_URI", None)
        else:
            os.environ["LITENPU_DEVICE_URI"] = self._prev_uri
        if self._prev_pkg_dir is None:
            os.environ.pop("LITENPU_ORT_PKG_DIR", None)
        else:
            os.environ["LITENPU_ORT_PKG_DIR"] = self._prev_pkg_dir

    def query_hw_telemetry(self) -> dict[str, Any] | None:
        return query_device_telemetry(self.lib_so, self.uri)

    def _format_prompt(
        self,
        prompt: str,
        raw_prompt: bool,
        *,
        thinking: bool = False,
        effort: str | None = None,
    ) -> str:
        if raw_prompt:
            return prompt
        return format_chat_prompt(
            prompt,
            self.bundle_dir,
            raw_prompt=False,
            thinking=thinking,
            effort=effort,
        )

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.0,
        num_beams: int = 1,
        raw_prompt: bool = False,
        stream: bool = True,
        seed: int = 42,
        thinking: bool = False,
        effort: str | None = None,
        on_delta: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        assert (
            self.model is not None and self.og_tok is not None
        ), "LitenpuGenaiRunner must be entered via 'with'"
        del seed, kwargs  # seed handled by onnxruntime-genai search config
        tele_start = query_device_telemetry(self.lib_so, self.uri)

        formatted = self._format_prompt(
            prompt,
            raw_prompt=raw_prompt,
            thinking=thinking,
            effort=effort,
        )
        prompt_tokens = self.og_tok.encode(formatted)
        prompt_len = int(len(prompt_tokens))
        if prompt_len == 0:
            prompt_tokens = [int(self.lcfg.get("bos_token_id") or 1)]
            prompt_len = 1

        eos_ids: set[int] = set(int(x) for x in self.lcfg.get("eos_token_ids", []))
        try:
            eos_ids.update(int(x) for x in self.og_tok.eos_token_ids)
        except Exception:
            pass
        for special in SPECIAL_STOP_TOKENS:
            try:
                tid = int(self.og_tok.to_token_id(special))
                if tid >= 0:
                    eos_ids.add(tid)
            except Exception:
                pass

        params = self.og.GeneratorParams(self.model)
        do_sample = bool(temperature > 1e-6)
        search_opts: dict[str, Any] = {
            "max_length": int(prompt_len + max_new_tokens),
            "do_sample": do_sample,
            "num_beams": int(num_beams),
            "repetition_penalty": float(repetition_penalty),
        }
        if do_sample:
            search_opts["temperature"] = float(temperature)
            search_opts["top_p"] = float(top_p)
            search_opts["top_k"] = int(top_k)
        params.set_search_options(**search_opts)

        generator = self.og.Generator(self.model, params)
        tok_stream = self.og_tok.create_stream()

        def _emit_piece(tok_id: int) -> None:
            if not stream and on_delta is None:
                return
            piece = tok_stream.decode(tok_id)
            if piece:
                if stream:
                    print(piece, end="", flush=True)
                if on_delta is not None:
                    on_delta(piece)

        # 1. Prefill + first generated token (TTFT)
        t_pre0 = time.monotonic()
        generator.append_tokens(prompt_tokens)
        generated: list[int] = []
        ttft_s = 0.0
        if not generator.is_done():
            prev_cnt = int(generator.token_count())
            generator.generate_next_token()
            ttft_s = time.monotonic() - t_pre0
            if int(generator.token_count()) > prev_cnt:
                first_tok = int(generator.get_next_tokens()[0])
                if first_tok not in eos_ids:
                    generated.append(first_tok)
                    _emit_piece(first_tok)
        else:
            ttft_s = time.monotonic() - t_pre0

        # 2. Autoregressive Decode loop managed entirely in C++ by onnxruntime-genai
        t_dec0 = time.monotonic()
        decode_steps = 0
        while not generator.is_done() and len(generated) < max_new_tokens:
            if generated and generated[-1] in eos_ids:
                break
            prev_cnt = int(generator.token_count())
            generator.generate_next_token()
            decode_steps += 1
            if int(generator.token_count()) <= prev_cnt:
                break
            new_tok = int(generator.get_next_tokens()[0])
            if new_tok in eos_ids:
                break
            generated.append(new_tok)
            _emit_piece(new_tok)

        dec_s = time.monotonic() - t_dec0
        if stream:
            print("", flush=True)

        tele_end = query_device_telemetry(self.lib_so, self.uri)
        response_text = str(self.og_tok.decode(generated)) if generated else ""
        result: dict[str, Any] = {
            "engine": "onnxruntime-genai",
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


class GenaiMultiTurnBackend(BaseMultiTurnBackend):
    """`onnxruntime-genai` persistent C++ `og.Generator` incremental KV-cache backend."""

    supports_kv_slot_export: bool = False
    engine: str = "genai"

    def __init__(
        self,
        bundle_dir: Path | str,
        plugin_so: Path | str,
        uri: str,
        cfg: Any,
        *,
        hw_dir: Path | str | None = None,
    ) -> None:
        self.engine = "genai"
        self.bundle_dir = Path(bundle_dir)
        self.runner = LitenpuGenaiRunner(bundle_dir, plugin_so, uri, hw_dir=hw_dir)
        self.cfg = cfg
        self.gen: Any = None
        self.eos_ids: set[int] = set()
        self._kv_elem_bytes = 4
        self._kv_dtype = "float32"
        # Coalesce consecutive rollback() calls into a single `og.Generator.rewind_to()` before
        # the next `append_tokens()`, avoiding an upstream ort-genai 0.20 double-rewind quirk.
        self._pending_rewind_len: int | None = None

    def _flush_pending_rewind(self) -> None:
        if self._pending_rewind_len is None:
            return
        target = self._pending_rewind_len
        self._pending_rewind_len = None
        if target <= 0:
            self.gen = self._build_generator()
        elif self.gen is not None and int(self.gen.token_count()) > target:
            self.gen.rewind_to(int(target))

    def _detect_kv_dtype(self) -> None:
        try:
            m = onnx.load(str(self.bundle_dir / "model.onnx"), load_external_data=False)
        except Exception as exc:
            raise GenaiBundleError(
                f"failed to load model.onnx for KV-cache dtype detection: {exc}"
            ) from exc
        for inp in m.graph.input:
            if "past" in inp.name and inp.type.HasField("tensor_type"):
                if inp.type.tensor_type.elem_type == TensorProto.FLOAT16:
                    self._kv_elem_bytes = 2
                    self._kv_dtype = "float16"
                else:
                    self._kv_elem_bytes = 4
                    self._kv_dtype = "float32"
                break

    def _build_generator(self) -> Any:
        assert self.runner.og is not None and self.runner.model is not None
        params = self.runner.og.GeneratorParams(self.runner.model)
        temperature = float(getattr(self.cfg, "temperature", 0.0))
        do_sample = bool(temperature > 1e-6)
        opts: dict[str, Any] = {
            "max_length": int(getattr(self.cfg, "max_context_len", 2048)),
            "do_sample": do_sample,
            "repetition_penalty": float(getattr(self.cfg, "repetition_penalty", 1.05)),
        }
        if do_sample:
            opts["temperature"] = temperature
            opts["top_p"] = float(getattr(self.cfg, "top_p", 0.9))
            opts["top_k"] = int(getattr(self.cfg, "top_k", 50))
        params.set_search_options(**opts)
        return self.runner.og.Generator(self.runner.model, params)

    def __enter__(self) -> GenaiMultiTurnBackend:
        self.runner.__enter__()
        self._detect_kv_dtype()
        assert self.runner.og_tok is not None
        self.eos_ids = set(int(x) for x in self.runner.lcfg.get("eos_token_ids", []))
        try:
            self.eos_ids.update(int(x) for x in self.runner.og_tok.eos_token_ids)
        except Exception:
            pass
        for sp in SPECIAL_STOP_TOKENS:
            tid = self.token_to_id(sp)
            if tid is not None:
                self.eos_ids.add(tid)
        self.gen = self._build_generator()
        return self

    def close(self) -> None:
        self.gen = None
        self.runner.close()

    @property
    def manifest(self) -> dict[str, Any]:
        return self.runner.manifest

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

    def encode(self, text: str) -> list[int]:
        assert self.runner.og_tok is not None
        return [int(x) for x in self.runner.og_tok.encode(text)]

    def decode(self, ids: list[int]) -> str:
        assert self.runner.og_tok is not None
        return str(self.runner.og_tok.decode(ids)) if ids else ""

    def token_to_id(self, tok_str: str) -> int | None:
        assert self.runner.og_tok is not None
        try:
            tid = int(self.runner.og_tok.to_token_id(tok_str))
            return tid if tid >= 0 else None
        except Exception:
            return None

    def kv_token_count(self) -> int:
        if self._pending_rewind_len is not None:
            return int(self._pending_rewind_len)
        return int(self.gen.token_count()) if self.gen is not None else 0

    def prev_turn_closed(self, turn_end_tok_id: int | None) -> bool:
        if turn_end_tok_id is None or self.gen is None:
            return False
        cnt = self.kv_token_count()
        if cnt <= 0:
            return False
        seq = self.gen.get_sequence(0)
        return int(seq[cnt - 1]) == turn_end_tok_id

    def snapshot(self) -> int:
        return self.kv_token_count()

    def can_rollback(self, snap: Any) -> bool:
        return int(snap) > 0

    def rollback(self, snap: Any) -> None:
        snap_len = int(snap)
        if snap_len <= 0:
            self.reset()
        else:
            self._pending_rewind_len = snap_len

    def reset(self) -> None:
        self._pending_rewind_len = None
        self.gen = self._build_generator()

    def rebuild_from_ids(
        self,
        full_ids: list[int],
        *,
        images: Sequence[Any] | None = None,
    ) -> None:
        if images:
            raise ValueError(image_unsupported_hint("onnxruntime-genai backend does not support images"))
        assert self.gen is not None
        self.gen.append_tokens(full_ids)

    def on_sampling_updated(self) -> None:
        if self.gen is None:
            return
        cur_cnt = self.kv_token_count()
        saved = [int(x) for x in self.gen.get_sequence(0)[:cur_cnt]] if cur_cnt > 0 else []
        self._pending_rewind_len = None
        self.gen = self._build_generator()
        if saved:
            self.gen.append_tokens(saved)

    def kv_stats(self) -> dict[str, Any]:
        lcfg = self.runner.lcfg
        toks = self.kv_token_count()
        kv_bytes = (
            2
            * int(lcfg["num_hidden_layers"])
            * int(lcfg["num_key_value_heads"])
            * toks
            * int(lcfg["head_dim"])
            * self._kv_elem_bytes
        )
        return {
            "kv_tokens": toks,
            "kv_cached_tokens": toks,
            "kv_ram_mib": round(kv_bytes / (1024 * 1024), 2),
            "kv_dtype": self._kv_dtype,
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
        if images:
            raise ValueError(
                image_unsupported_hint("onnxruntime-genai backend does not support images")
            )
        self._flush_pending_rewind()
        assert self.gen is not None and self.runner.og_tok is not None
        kv_reused = int(self.gen.token_count())
        prefill_new = len(delta_ids)
        max_new = int(getattr(self.cfg, "max_new_tokens", 256))
        max_ctx = int(getattr(self.cfg, "max_context_len", 2048))
        max_gen = min(
            max_new,
            max(1, max_ctx - (kv_reused + prefill_new)),
        )

        t_pre0 = time.monotonic()
        self.gen.append_tokens(delta_ids)
        prefill_end_cnt = kv_reused + prefill_new
        generated: list[int] = []
        prev_text = ""
        prev_emitted = ""
        holdback = stream_holdback_chars(stop_strings)
        interrupted = False
        stopped_by_eos = False
        decode_steps = 0
        ttft_s = 0.0
        hit_stop = False

        def _emit_chunk(chunk: str) -> None:
            if not chunk:
                return
            if stream:
                print(chunk, end="", flush=True)
            if on_delta is not None:
                on_delta(chunk)

        if not self.gen.is_done():
            prev_cnt = int(self.gen.token_count())
            self.gen.generate_next_token()
            ttft_s = time.monotonic() - t_pre0
            if int(self.gen.token_count()) > prev_cnt:
                first_tok = int(self.gen.get_next_tokens()[0])
                if first_tok in self.eos_ids:
                    stopped_by_eos = True
                else:
                    generated.append(first_tok)
                    cur_text = self.decode(generated)
                    trimmed, hit_stop = trim_stop_strings(cur_text, stop_strings)
                    prev_text = trimmed
                    if hit_stop:
                        keep_k = clean_prefix_token_count(self.decode, generated, trimmed)
                        generated = generated[:keep_k]
                        self.rollback(prefill_end_cnt + keep_k)
                    elif stream or on_delta is not None:
                        safe = trimmed.rstrip("\ufffd")
                        printable = (
                            (safe[:-holdback] if len(safe) > holdback else "")
                            if holdback > 0
                            else safe
                        )
                        if printable:
                            _emit_chunk(printable)
                            prev_emitted = printable
            else:
                stopped_by_eos = True
        else:
            ttft_s = time.monotonic() - t_pre0
            stopped_by_eos = True

        t_dec0 = time.monotonic()
        try:
            while (
                not stopped_by_eos
                and not hit_stop
                and not self.gen.is_done()
                and len(generated) < max_gen
            ):
                prev_cnt = int(self.gen.token_count())
                self.gen.generate_next_token()
                decode_steps += 1
                if int(self.gen.token_count()) <= prev_cnt:
                    stopped_by_eos = True
                    break
                new_tok = int(self.gen.get_next_tokens()[0])
                if new_tok in self.eos_ids:
                    stopped_by_eos = True
                    break
                generated.append(new_tok)
                cur_text = self.decode(generated)
                trimmed, hit_stop = trim_stop_strings(cur_text, stop_strings)
                prev_text = trimmed
                if hit_stop:
                    keep_k = clean_prefix_token_count(self.decode, generated, trimmed)
                    generated = generated[:keep_k]
                    self.rollback(prefill_end_cnt + keep_k)
                    break
                if stream or on_delta is not None:
                    safe = trimmed.rstrip("\ufffd")
                    printable = (
                        (safe[:-holdback] if len(safe) > holdback else "")
                        if holdback > 0
                        else safe
                    )
                    if len(printable) > len(prev_emitted):
                        _emit_chunk(printable[len(prev_emitted) :])
                        prev_emitted = printable
        except KeyboardInterrupt:
            interrupted = True

        dec_s = time.monotonic() - t_dec0
        if stream or on_delta is not None:
            final_printable = prev_text.rstrip("\ufffd")
            if len(final_printable) > len(prev_emitted):
                _emit_chunk(final_printable[len(prev_emitted) :])
            if stream:
                print("", flush=True)

        return {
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


__all__ = [
    "GenaiBundleCompatibility",
    "GenaiBundleError",
    "GenaiBundleInspection",
    "GenaiMultiTurnBackend",
    "GenaiUnsupportedBundleError",
    "LitenpuGenaiRunner",
    "build_genai_config_dict",
    "check_plugin_overlay_path",
    "ensure_genai_config",
    "genai_pure_ort_fallback_hint",
    "inspect_genai_bundle",
    "require_genai_bundle_supported",
]
