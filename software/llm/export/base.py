#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Exporter contracts, shared options, EPContext helpers, and bundle finalization.

Lightweight contract module for `software/llm/export/`:
  * NEVER imports `onnxruntime`, `onnxruntime_genai`, `fastapi`, `targets/`,
    or `software/llm/frontend/*`.
  * Lazily imports `build_genai_config_dict` from `software.llm.backend.genai`
    only inside `emit_portable_genai_config()`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    import onnx
    from litenpu.common import HardwareConfig


DEFAULT_BUNDLE_METADATA_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "config.json",
    "special_tokens_map.json",
)


@dataclass
class LlmExportOptions:
    """Shared compiler, quantization, sharding, and packaging options for LLM exporters."""

    prefill_m: int = 32
    prefill_m_tiers: str | Sequence[int] | None = None
    allow_more_tiers: bool = False
    enable_wrapper_fusion: bool = True
    onchip_io_staging: str = "force_m1"
    internal_tile_blocked: str = "auto"
    block_size: int = 32
    w4_calib: str = "auto"
    w4_scheme: str = "asym"
    reblock_nbits: bool = False
    smooth_alpha: float = 0.5
    lm_head_dtype: str | None = None
    slice_lm_head_last_token: bool = True
    max_layers: int | None = None
    max_seq_len: int = 2048
    max_offload_out_features: int = 65536
    calib_prompts: int = 6
    max_calib_tokens: int = 64
    parallel_profile: str | None = None
    num_cores: int | None = None
    hw_dir: Path | str | None = None
    output_format: str = "custom_op"
    ep_embed_mode: int = 0
    workers: int = 4
    repo_id: str | None = None
    tokenizer_dir: Path | None = None
    policy_path: Path | str | None = None


class BaseLlmExporter(ABC):
    """Abstract base class for pluggable LiteNPU LLM exporters (`hf`, `onnx`, ...)."""

    name: str = "base"
    default_lm_head_dtype: str = "keep"
    description: str = ""

    @classmethod
    def resolve_lm_head_dtype(cls, requested: str | None) -> str:
        """Resolve an optional CLI/API `lm_head_dtype` against this exporter's default."""
        if requested is None:
            return cls.default_lm_head_dtype
        norm = str(requested).strip().lower()
        if norm == "w4":
            return "w4"
        if norm in ("fp16", "keep"):
            return cls.default_lm_head_dtype
        raise ValueError(
            f"Unsupported lm_head_dtype={requested!r} for exporter {cls.name!r}; "
            f"expected 'w4', {cls.default_lm_head_dtype!r}, or None."
        )

    @abstractmethod
    def export(
        self,
        source: Path | str,
        hw_cfg: HardwareConfig,
        out_dir: Path,
        options: LlmExportOptions | None = None,
    ) -> dict[str, Any]:
        """Export `source` into a LiteNPU W4A8 bundle at `out_dir` and return the manifest dict."""


@dataclass(frozen=True)
class ExporterSpec:
    """Lazy metadata descriptor for a registered LLM exporter."""

    name: str
    module_path: str
    exporter_cls_name: str
    default_lm_head_dtype: str
    description: str = ""
    exporter_cls: type[BaseLlmExporter] | None = None


def emit_llm_ep_context_model(
    model_proto: onnx.ModelProto,
    *,
    hw_cfg: HardwareConfig,
    embed_mode: int = 1,
    out_dir: Path | str | None = None,
    pkgs_dir: Path | str | None = None,
    sidecar_subdir: str = "epctx",
    onnx_model_filename: str = "",
    ep_sdk_version: str | None = None,
    notes: str = "",
    hw_config_id: int = 0,
    max_size: int | None = None,
) -> onnx.ModelProto:
    """Convert LLM `LiteNPUSubgraph` nodes into canonical `com.microsoft::EPContext` nodes via `ep_context.py`."""
    from litenpu.adapters.onnxruntime import ep_context as _ep_context

    return _ep_context.convert_litenpu_model_to_ep_context(
        model_proto,
        hw_config=hw_cfg,
        embed_mode=embed_mode,
        sidecar_dir=out_dir,
        pkgs_dir=pkgs_dir,
        sidecar_subdir=sidecar_subdir,
        onnx_model_filename=onnx_model_filename,
        ep_sdk_version=ep_sdk_version,
        notes=notes,
        hw_config_id=hw_config_id,
        max_size=max_size,
    )


def emit_llm_ep_context_node(**kwargs: Any) -> onnx.NodeProto:
    """Emit one canonical `com.microsoft::EPContext` node via the single `ep_context.py` serializer."""
    from litenpu.adapters.onnxruntime import ep_context as _ep_context

    return _ep_context.build_ep_context_node_from_subgraph(**kwargs)


def copy_bundle_metadata_files(
    search_dirs: Sequence[Path],
    out_dir: Path,
    filenames: Sequence[str] = DEFAULT_BUNDLE_METADATA_FILES,
) -> list[str]:
    """Copy available tokenizer/config JSON files from `search_dirs` into `out_dir`."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for fname in filenames:
        src: Path | None = None
        for d in search_dirs:
            cand = Path(d) / fname
            if cand.is_file():
                src = cand
                break
        if src is None:
            continue
        dst = out_path / fname
        if src.resolve() != dst.resolve():
            dst.write_bytes(src.read_bytes())
        copied.append(str(fname))
    return copied


def emit_portable_genai_config(
    onnx_path: Path,
    llm_cfg_dict: dict[str, Any],
    out_dir: Path,
    *,
    max_seq_len: int | None = None,
    existing_genai_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit a portable `genai_config.json` matching `onnx_path` IO into `out_dir`."""
    from litenpu.software.llm.backend.genai import build_genai_config_dict

    genai_cfg = build_genai_config_dict(
        onnx_path,
        llm_cfg_dict,
        existing_genai_cfg=existing_genai_cfg,
        max_seq_len=max_seq_len,
    )
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "genai_config.json").write_text(
        json.dumps(genai_cfg, indent=2), encoding="utf-8"
    )
    return genai_cfg


def build_hw_geometry_dict(hw_cfg: HardwareConfig) -> dict[str, int]:
    """Serialize `HardwareConfig` tile/DMA/feature geometry for `llm_manifest.json`."""
    return {
        "tile_m": hw_cfg.tile_m,
        "tile_n": hw_cfg.tile_n,
        "tile_k": hw_cfg.tile_k,
        "simd_k": hw_cfg.simd_k,
        "lanes_n": hw_cfg.lanes_n,
        "dma_bus_width": hw_cfg.dma_bus_width,
        "onchip_arena_bytes": hw_cfg.onchip_arena_bytes,
        "feature_mask": int(hw_cfg.feature_mask),
    }


def attach_optional_manifest_fields(
    manifest: dict[str, Any],
    *,
    lm_head_slice_note: str | None = None,
    resolved_tiers: Sequence[int] | None = None,
    enable_wrapper_fusion: bool = False,
    wrapper_fusion_stats: dict[str, Any] | None = None,
    output_format: str = "custom_op",
    ep_embed_mode: int = 0,
    record_calib_meta: bool = False,
    quant_acc_records: Sequence[dict[str, Any]] = (),
    block_size: int = 32,
    scheme: str = "asym",
    calib_requested: str = "auto",
    calib_effective: str = "minmax",
) -> dict[str, Any]:
    """Attach optional SW2.1/G-04/Stage-3A/L2.6 metadata fields to `manifest` in place."""
    if lm_head_slice_note is not None:
        manifest["lm_head_last_token_slice_note"] = lm_head_slice_note
    if resolved_tiers is not None:
        manifest["prefill_m_tiers"] = [int(m) for m in resolved_tiers]
    if enable_wrapper_fusion and wrapper_fusion_stats is not None:
        from litenpu.software.llm.common.quant_compile import WRAPPER_FUSION_VERSION

        manifest["wrapper_fusion_enabled"] = True
        manifest["wrapper_fusion_version"] = int(WRAPPER_FUSION_VERSION)
        manifest["wrapper_fusion_stats"] = wrapper_fusion_stats
    if output_format == "epcontext":
        manifest["output_format"] = "epcontext"
        manifest["ep_embed_mode"] = int(ep_embed_mode)
    if record_calib_meta:
        from litenpu.software.llm.common.quant_compile import summarize_w4_accuracy_records

        manifest["w4_quant_calibration"] = summarize_w4_accuracy_records(
            quant_acc_records,
            block_size=block_size,
            scheme=scheme,
            calib_requested=calib_requested,
            calib_effective=calib_effective,
        )
    return manifest


def write_llm_manifest(out_dir: Path, manifest: dict[str, Any]) -> Path:
    """Write `llm_manifest.json` under `out_dir` and return its path."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest_path = out_path / "llm_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


__all__ = [
    "BaseLlmExporter",
    "DEFAULT_BUNDLE_METADATA_FILES",
    "ExporterSpec",
    "LlmExportOptions",
    "attach_optional_manifest_fields",
    "build_hw_geometry_dict",
    "copy_bundle_metadata_files",
    "emit_llm_ep_context_model",
    "emit_llm_ep_context_node",
    "emit_portable_genai_config",
    "write_llm_manifest",
]
