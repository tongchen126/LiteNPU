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
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    import onnx
    from litenpu.common import HardwareConfig


DEFAULT_LM_HEAD_HOST_CPU_BW_GBPS: float = 7.7
DEFAULT_LM_HEAD_NPU_EFFICIENCY: float = 0.65
DEFAULT_LM_HEAD_DISPATCH_OVERHEAD_MS: float = 0.5
DEFAULT_LM_HEAD_MIN_SPEEDUP_RATIO: float = 1.25
DEFAULT_LM_HEAD_VRAM_HEADROOM_RATIO: float = 0.85
DEFAULT_LM_HEAD_FALLBACK_CLK_HZ: float = 200e6


@dataclass(frozen=True)
class LmHeadOffloadDecision:
    """Quantitative bandwidth- and VRAM-driven `lm_head` placement decision."""

    offload_to_npu: bool
    resolved_dtype: str
    est_port_bw_gbps: float
    est_eff_bw_gbps: float
    est_npu_ms: float
    est_host_ms: float
    reason: str
    weight_bytes: int
    host_weight_bytes: int
    decoder_vram_bytes: int
    vram_bytes: int
    vram_cap_bytes: int | None
    vram_fits: bool
    num_cores: int
    dma_num_ports: int
    dma_bus_width: int
    npu_clk_hz: float
    measured_bw_override: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "offload_to_npu": bool(self.offload_to_npu),
            "resolved_dtype": str(self.resolved_dtype),
            "est_port_bw_gbps": round(float(self.est_port_bw_gbps), 4),
            "est_eff_bw_gbps": round(float(self.est_eff_bw_gbps), 4),
            "est_npu_ms": round(float(self.est_npu_ms), 4),
            "est_host_ms": round(float(self.est_host_ms), 4),
            "reason": str(self.reason),
            "weight_bytes": int(self.weight_bytes),
            "host_weight_bytes": int(self.host_weight_bytes),
            "decoder_vram_bytes": int(self.decoder_vram_bytes),
            "vram_bytes": int(self.vram_bytes),
            "vram_cap_bytes": None if self.vram_cap_bytes is None else int(self.vram_cap_bytes),
            "vram_fits": bool(self.vram_fits),
            "num_cores": int(self.num_cores),
            "dma_num_ports": int(self.dma_num_ports),
            "dma_bus_width": int(self.dma_bus_width),
            "npu_clk_hz": float(self.npu_clk_hz),
            "measured_bw_override": bool(self.measured_bw_override),
        }


def estimate_w4_lm_head_weight_bytes(
    vocab_size: int,
    hidden_size: int,
    block_size: int = 32,
) -> int:
    """Estimate packed W4 `lm_head` weight + group-quant header bytes (`vocab * hidden / 2 + meta`)."""
    vocab = int(vocab_size)
    hidden = int(hidden_size)
    bs = int(block_size)
    if vocab <= 0 or hidden <= 0 or bs <= 0:
        raise ValueError(
            f"vocab_size ({vocab}), hidden_size ({hidden}), and block_size ({bs}) must be positive."
        )
    nibble_bytes = vocab * ((hidden + 1) // 2)
    groups_per_row = (hidden + bs - 1) // bs
    total_groups = vocab * groups_per_row
    # 2 bytes scale (fp16) + 0.5 bytes packed 4-bit zero-point per group.
    group_header_bytes = (total_groups * 5 + 1) // 2
    return int(nibble_bytes + group_header_bytes)


def read_hw_bandwidth_metadata(hw_dir: Path | str | None) -> dict[str, Any]:
    """Read optional quantitative clock/port/bandwidth constants from `hw_dir` (`csr.csv`/manifest)."""
    meta: dict[str, Any] = {
        "npu_clk_hz": None,
        "dma_num_ports": 1,
        "num_cores": None,
        "measured_bw_gbps": None,
    }
    if hw_dir is None:
        return meta
    from litenpu.common import read_board_constant

    for key in ("litenpu_npu_clk_freq", "npu_clk_freq", "config_clock_frequency"):
        val = read_board_constant(hw_dir, key)
        if val is not None:
            try:
                clk = float(val)
            except (TypeError, ValueError):
                clk = 0.0
            if clk > 0.0:
                meta["npu_clk_hz"] = clk
                break

    for key in ("litenpu_dma_num_ports", "dma_num_ports"):
        val = read_board_constant(hw_dir, key)
        if val is not None:
            try:
                ports = int(val)
            except (TypeError, ValueError):
                ports = 0
            if ports >= 1:
                meta["dma_num_ports"] = ports
                break

    for key in ("litenpu_num_cores", "num_cores"):
        val = read_board_constant(hw_dir, key)
        if val is not None:
            try:
                cores = int(val)
            except (TypeError, ValueError):
                cores = 0
            if cores >= 1:
                meta["num_cores"] = cores
                break

    for key in ("litenpu_measured_bw_gbps", "measured_bw_gbps"):
        val = read_board_constant(hw_dir, key)
        if val is not None:
            try:
                bw = float(val)
            except (TypeError, ValueError):
                bw = 0.0
            if bw > 0.0:
                meta["measured_bw_gbps"] = bw
                break

    return meta


def decide_lm_head_offload(
    hw_config: HardwareConfig,
    weight_bytes: int,
    *,
    host_dtype: str = "keep",
    num_cores: int | None = None,
    dma_num_ports: int = 1,
    npu_clk_hz: float | None = None,
    decoder_vram_bytes: int = 0,
    host_weight_bytes: int | None = None,
    measured_bw_gbps: float | None = None,
    host_cpu_bw_gbps: float = DEFAULT_LM_HEAD_HOST_CPU_BW_GBPS,
    efficiency: float = DEFAULT_LM_HEAD_NPU_EFFICIENCY,
    dispatch_overhead_ms: float = DEFAULT_LM_HEAD_DISPATCH_OVERHEAD_MS,
    min_speedup_ratio: float = DEFAULT_LM_HEAD_MIN_SPEEDUP_RATIO,
    vram_headroom_ratio: float = DEFAULT_LM_HEAD_VRAM_HEADROOM_RATIO,
) -> LmHeadOffloadDecision:
    """Decide quantitatively whether `lm_head` should offload to NPU (`"w4"`) or stay on host CPU.

    Driven strictly by physical hardware capability parameters (`dma_bus_width`, `npu_clk_hz`,
    `num_cores`, `dma_num_ports`, `vram_bytes`, optional `measured_bw_gbps`) with zero board-
    or medium-name conditionals.
    """
    w_bytes = int(weight_bytes)
    h_bytes = int(w_bytes if host_weight_bytes is None else host_weight_bytes)
    dec_bytes = max(0, int(decoder_vram_bytes))
    bus_bits = int(getattr(hw_config, "dma_bus_width", 0))
    vram_bytes = max(0, int(getattr(hw_config, "vram_bytes", 0)))
    eff_cores = (
        int(num_cores)
        if num_cores is not None
        else max(1, int(getattr(hw_config, "num_engines", 1)))
    )
    eff_ports = int(dma_num_ports)
    if npu_clk_hz is not None:
        eff_clk_hz = float(npu_clk_hz)
    else:
        cfg_clk = getattr(hw_config, "npu_clk_freq", None)
        eff_clk_hz = float(cfg_clk) if cfg_clk is not None and float(cfg_clk) > 0.0 else DEFAULT_LM_HEAD_FALLBACK_CLK_HZ

    if w_bytes <= 0:
        raise ValueError(f"weight_bytes must be positive, got {weight_bytes!r}.")
    if h_bytes <= 0:
        raise ValueError(f"host_weight_bytes must be positive, got {host_weight_bytes!r}.")
    if bus_bits <= 0:
        raise ValueError(f"hw_config.dma_bus_width must be positive, got {bus_bits!r}.")
    if eff_cores <= 0:
        raise ValueError(f"num_cores must be positive, got {eff_cores!r}.")
    if eff_ports <= 0:
        raise ValueError(f"dma_num_ports must be positive, got {eff_ports!r}.")
    if eff_clk_hz <= 0.0:
        raise ValueError(f"npu_clk_hz must be positive, got {eff_clk_hz!r}.")
    if float(host_cpu_bw_gbps) <= 0.0:
        raise ValueError(f"host_cpu_bw_gbps must be positive, got {host_cpu_bw_gbps!r}.")
    if not (0.0 < float(efficiency) <= 1.0):
        raise ValueError(f"efficiency must be in (0, 1], got {efficiency!r}.")
    if float(dispatch_overhead_ms) < 0.0:
        raise ValueError(f"dispatch_overhead_ms must be >= 0, got {dispatch_overhead_ms!r}.")
    if float(min_speedup_ratio) <= 0.0:
        raise ValueError(f"min_speedup_ratio must be positive, got {min_speedup_ratio!r}.")
    if not (0.0 < float(vram_headroom_ratio) <= 1.0):
        raise ValueError(f"vram_headroom_ratio must be in (0, 1], got {vram_headroom_ratio!r}.")
    if measured_bw_gbps is not None and float(measured_bw_gbps) <= 0.0:
        raise ValueError(f"measured_bw_gbps must be positive when set, got {measured_bw_gbps!r}.")

    est_port_bw_gbps = (float(bus_bits) / 8.0) * float(eff_ports) * float(eff_cores) * (eff_clk_hz / 1e9)
    used_measured = measured_bw_gbps is not None
    est_eff_bw_gbps = (
        float(measured_bw_gbps)
        if measured_bw_gbps is not None
        else (est_port_bw_gbps * float(efficiency))
    )

    # Bandwidth in GB/s = 1e9 B/s; convert read time to milliseconds.
    est_npu_ms = (float(w_bytes) / (est_eff_bw_gbps * 1e9)) * 1e3 + float(dispatch_overhead_ms)
    est_host_ms = (float(h_bytes) / (float(host_cpu_bw_gbps) * 1e9)) * 1e3

    vram_cap_bytes: int | None = None
    vram_fits = True
    if vram_bytes > 0:
        vram_cap_bytes = int(float(vram_bytes) * float(vram_headroom_ratio))
        vram_fits = (w_bytes + dec_bytes) <= vram_cap_bytes

    speedup = est_host_ms / est_npu_ms if est_npu_ms > 0.0 else float("inf")
    if not vram_fits:
        offload = False
        reason = "vram_headroom_insufficient"
    elif speedup >= float(min_speedup_ratio):
        offload = True
        reason = "npu_bandwidth_advantage"
    else:
        offload = False
        reason = "host_cpu_faster_or_below_speedup_threshold"

    resolved = "w4" if offload else str(host_dtype)
    return LmHeadOffloadDecision(
        offload_to_npu=offload,
        resolved_dtype=resolved,
        est_port_bw_gbps=est_port_bw_gbps,
        est_eff_bw_gbps=est_eff_bw_gbps,
        est_npu_ms=est_npu_ms,
        est_host_ms=est_host_ms,
        reason=reason,
        weight_bytes=w_bytes,
        host_weight_bytes=h_bytes,
        decoder_vram_bytes=dec_bytes,
        vram_bytes=vram_bytes,
        vram_cap_bytes=vram_cap_bytes,
        vram_fits=vram_fits,
        num_cores=eff_cores,
        dma_num_ports=eff_ports,
        dma_bus_width=bus_bits,
        npu_clk_hz=eff_clk_hz,
        measured_bw_override=used_measured,
    )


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
    dma_num_ports: int | None = None
    npu_clk_hz: float | None = None
    measured_bw_gbps: float | None = None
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
        if norm in ("w4", "auto"):
            return norm
        if norm in ("fp16", "keep"):
            return cls.default_lm_head_dtype
        raise ValueError(
            f"Unsupported lm_head_dtype={requested!r} for exporter {cls.name!r}; "
            f"expected 'w4', 'auto', {cls.default_lm_head_dtype!r}, or None."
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
    lm_head_offload_decision: LmHeadOffloadDecision | Mapping[str, Any] | None = None,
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
    """Attach optional SW2.1/G-04/Stage-3A/L2.6/Phase-1 metadata fields to `manifest` in place."""
    if lm_head_slice_note is not None:
        manifest["lm_head_last_token_slice_note"] = lm_head_slice_note
    if lm_head_offload_decision is not None:
        manifest["lm_head_offload_policy"] = (
            lm_head_offload_decision.to_dict()
            if isinstance(lm_head_offload_decision, LmHeadOffloadDecision)
            else dict(lm_head_offload_decision)
        )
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
    "DEFAULT_LM_HEAD_DISPATCH_OVERHEAD_MS",
    "DEFAULT_LM_HEAD_FALLBACK_CLK_HZ",
    "DEFAULT_LM_HEAD_HOST_CPU_BW_GBPS",
    "DEFAULT_LM_HEAD_MIN_SPEEDUP_RATIO",
    "DEFAULT_LM_HEAD_NPU_EFFICIENCY",
    "DEFAULT_LM_HEAD_VRAM_HEADROOM_RATIO",
    "ExporterSpec",
    "LmHeadOffloadDecision",
    "LlmExportOptions",
    "attach_optional_manifest_fields",
    "build_hw_geometry_dict",
    "copy_bundle_metadata_files",
    "decide_lm_head_offload",
    "emit_llm_ep_context_model",
    "emit_llm_ep_context_node",
    "emit_portable_genai_config",
    "estimate_w4_lm_head_weight_bytes",
    "read_hw_bandwidth_metadata",
    "write_llm_manifest",
]
