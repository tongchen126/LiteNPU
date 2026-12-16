#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# LiteNPU Bottleneck, Roofline & Workload Analysis Utility (`bench/analyze_bottlenecks.py`).
#
# Provides production, board-agnostic analysis paths:
#   1. `--suite models`: Level 1–3 real-model accuracy & performance benchmark via
#      `litenpu.bench.runners` (emulator backend).
#   2. `--suite roofline`: Offline static workload profiles, zero-stall cycle estimates,
#      and analytical TileEngine roofline ceilings (no board hardware required).
#
# Board execution and device selection live in the production runtime/deploy stack and
# canonical backend URIs (`npu://`, `baremetal://`, opt-in test-only `mock://`).
#
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

_LITENPU_ROOT = Path(__file__).resolve().parent.parent
if str(_LITENPU_ROOT) not in sys.path:
    sys.path.insert(0, str(_LITENPU_ROOT))
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu", _LITENPU_ROOT / "__init__.py", submodule_search_locations=[str(_LITENPU_ROOT)]
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["litenpu"] = _mod
    _spec.loader.exec_module(_mod)

from litenpu.common import HardwareConfig, get_build_dir


# Post-Optimization Roofline Analysis (Pure Analyzers) ---------------------------------------------

def analyze_step10_post_opt_bottlenecks(
    exp_a_rows: list[dict[str, Any]],
    exp_b_data: dict[str, Any],
    exp_c_tracks: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Synthesize Experiment D post-optimization hardware roofline & bottleneck boundary analysis."""
    # 1. Eliminated baseline soft-core bottlenecks (`CORE_BASE` -> `FULL` / `CNN` / `VIT` / `SEQ_TF`):
    eliminated: list[dict[str, Any]] = []
    for track_name, rows in exp_c_tracks.items():
        by_arch: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_arch.setdefault(r["arch_id"], []).append(r)
        for arch_id, a_rows in by_arch.items():
            base_r = next((x for x in a_rows if x["bitstream"] == "core_base"), None)
            best_r = a_rows[-1]
            if base_r is None or best_r is base_r:
                continue
            eliminated.append({
                "arch_id":              arch_id,
                "track":                track_name,
                "from_features":        base_r["features"],
                "to_features":          best_r["features"],
                "base_e2e_ms":          base_r["info_e2e_ms"],
                "opt_e2e_ms":           best_r["info_e2e_ms"],
                "e2e_speedup_x":        round(base_r["info_e2e_cycles"] / max(best_r["info_e2e_cycles"], 1.0), 2),
                "im2col_cyc_before":    base_r["im2col_cycles"],
                "im2col_cyc_after":     best_r["im2col_cycles"],
                "cpu_op_cyc_before":    base_r["cpu_op_cycles"],
                "cpu_op_cyc_after":     best_r["cpu_op_cycles"],
                "compact_cyc_before":   base_r["compact_cycles"],
                "compact_cyc_after":    best_r["compact_cycles"],
                "sync_cyc_before":      base_r["sync_cycles"],
                "sync_cyc_after":       best_r["sync_cycles"],
                "arena_bytes_before":   base_r["arena_bytes"],
                "arena_bytes_after":    best_r["arena_bytes"],
                "pkg_bytes_before":     base_r["pkg_bytes"],
                "pkg_bytes_after":      best_r["pkg_bytes"],
                "post_opt_regime":      best_r["roofline"]["regime"],
            })

    # 2. Extract empirical 4-regime roofline anchors from silicon measurements:
    w8_peak_row = max(
        (r for r in exp_b_data["large_gemm_runs"] if r["quant_mode"] == "w8_per_ch"),
        key=lambda x: x["hw_padded_gops"],
    )
    w4_peak_row = max(
        (r for r in exp_b_data["large_gemm_runs"] if r["quant_mode"] == "w4_per_ch"),
        key=lambda x: x["hw_padded_gops"],
    )
    m1_w8 = next(r for r in exp_b_data["gemv_msweep_runs"] if r["m_rows"] == 1 and r["quant_mode"] == "w8_per_ch")
    m1_w4 = next(r for r in exp_b_data["gemv_msweep_runs"] if r["m_rows"] == 1 and r["quant_mode"] == "w4_per_ch")

    b4_bw_rows = [r for r in exp_a_rows if r["group"] == "B4_DMA2D_OP"]
    max_dma_bw = max(b4_bw_rows, key=lambda x: x["hw_ddr_bw"]["gb_per_s"]) if b4_bw_rows else None

    dw_row = next((r for r in exp_a_rows if r["op_id"] == "b2_dwconv3x3_32x32x64"), None)
    k64_w4 = next((r for r in exp_b_data["k_sweep_runs"] if r["k_cols"] == 64 and r["quant_mode"] == "w4_per_ch"), None)

    return {
        "eliminated_legacy_bottlenecks": eliminated,
        "roofline_boundaries": {
            "1_compute_bound_ceiling": {
                "w8a8_theoretical_peak_gops": 12.8,
                "w8a8_measured_peak_gops":    w8_peak_row["hw_padded_gops"],
                "w8a8_util_of_peak_pct":      round(100.0 * w8_peak_row["hw_padded_gops"] / 12.8, 2),
                "w8a8_workload":              w8_peak_row["run_name"],
                "w4a8_theoretical_peak_gops": 25.6,
                "w4a8_measured_peak_gops":    w4_peak_row["hw_padded_gops"],
                "w4a8_util_of_peak_pct":      round(100.0 * w4_peak_row["hw_padded_gops"] / 25.6, 2),
                "w4a8_vs_w8a8_silicon_x":     round(w4_peak_row["hw_padded_gops"] / max(w8_peak_row["hw_padded_gops"], 1e-6), 3),
                "w4a8_workload":              w4_peak_row["run_name"],
            },
            "2_ddr2_bandwidth_ceiling": {
                "measured_nativeport_peak_gbps": 1.41,
                "m1_gemv_w8_bw_gbps":            m1_w8["ddr_bw_hw"]["gb_per_s"],
                "m1_gemv_w8_stall_pct":          m1_w8["hw_stall_pct_of_hw"],
                "m1_gemv_w4_bw_gbps":            m1_w4["ddr_bw_hw"]["gb_per_s"],
                "m1_gemv_w4_stall_pct":          m1_w4["hw_stall_pct_of_hw"],
                "m1_gemv_w4_vs_w8_hw_speedup_x": m1_w4["hw_speedup_vs_w8_x"],
                "m1_gemv_w4_vs_w8_e2e_speedup_x": m1_w4["e2e_speedup_vs_w8_x"],
                "dma2d_peak_op":                 max_dma_bw["op_id"] if max_dma_bw else None,
                "dma2d_peak_gbps":               max_dma_bw["hw_ddr_bw"]["gb_per_s"] if max_dma_bw else 0.0,
                "dma2d_peak_gibps":              max_dma_bw["hw_ddr_bw"]["gib_per_s"] if max_dma_bw else 0.0,
            },
            "3_tile_geometry_and_dwconv_utilization": {
                "dwconv_op_id":          dw_row["op_id"] if dw_row else None,
                "dwconv_hw_gops":        dw_row["hw_logical_gops"] if dw_row else 0.0,
                "dwconv_stall_pct":      dw_row["hw_stall_pct"] if dw_row else 0.0,
                "dwconv_speedup_vs_cpu": dw_row["e2e_speedup_x"] if dw_row else 0.0,
                "explanation": (
                    "DW_CONV activates 1 column (8 multipliers) of the 64-MAC SIMDPEArray while streaming "
                    "kh*kw 16B spatial windows from DDR2; M<16 token decode gates inactive M-rows via m_valid "
                    "(`m_eff * 2` or `m_eff * 4` compute cycles) shifting tiles into weight-DMA bound regime."
                ),
            },
            "4_rv32_mmio_tile_dispatch_floor": {
                "w4_k64_hw_cycles_per_tile":   round(k64_w4["hw_cycles"] / max(k64_w4["tile_dispatches"], 1), 1) if k64_w4 else 0.0,
                "w4_k64_mmio_cycles_per_tile": k64_w4["mmio_cycles_per_tile"] if k64_w4 else 0.0,
                "w4_k64_mmio_pct_of_e2e":      k64_w4["pct_e2e"]["mmio_disp"] if k64_w4 else 0.0,
                "explanation": (
                    "With FEAT_LOWBIT cutting single K-tile COMPUTE from 64 -> 32 cycles (0.32 us @ 100 MHz), "
                    "small-K tiles approach ~150-220 HW cycles/tile while VexRiscv synchronous CSR programming "
                    "+ status polling costs ~75-110 cycles/tile (~25-35% of e2e on small K)."
                ),
            },
        },
    }


def render_step10_markdown_report(rep: dict[str, Any]) -> str:
    """Format comprehensive Markdown tables for Experiments A, B, C & D."""
    lines = [
        "# Step 10 — Physical `XC7K70T` Silicon Performance, `W4A8` Scaling & Roofline Bottleneck Report",
        "",
        f"- **Board / Silicon**: `{rep['board']}` @ **{rep['sys_clk_mhz']:.1f} MHz**",
        f"- **DMA Interface**: `{rep['dma_mode']}`",
        f"- **Configuration Safety**: `{rep['jtag_mode']}`",
        f"- **0-ULP Bit-Exactness**: **{rep['total_mismatches']} mismatches** across **{rep['total_checked_bytes']:,} silicon output bytes** (`zero_ulp_verified = {rep['zero_ulp_verified']}`)",
        "",
        "---",
        "",
        "## 1. Experiment A — Operator-Level Silicon Microbenchmarks (Hardware vs VexRiscv CPU)",
        "",
        "| Group | Operator Workload | HW Engine (ms) | HW In-Graph (ms) | CPU/Base In-Graph (ms) | Kernel Speedup | In-Graph Speedup | Stall% | HW Throughput |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rep["exp_a_operator_microbenchmarks"]["pairs"]:
        if r["hw_logical_gops"] >= 0.20:
            tput = f"{r['hw_logical_gops']:.2f} GOPS"
        elif r["hw_ddr_bw"]["mib_per_s"] > 0:
            tput = f"{r['hw_ddr_bw']['mib_per_s']:.1f} MiB/s ({r['hw_ddr_bw']['gib_per_s']:.3f} GiB/s)"
        else:
            tput = "-"
        lines.append(
            f"| `{r['group']}` | {r['description']} | {r['hw_engine_ms']:.4f} | {r['hw_in_graph_ms']:.4f} | "
            f"{r['cpu_in_graph_ms']:.4f} | **{r['kernel_speedup_x']:.2f}x** | **{r['in_graph_speedup_x']:.2f}x** | "
            f"{r['hw_stall_pct']:.1f}% | {tput} |"
        )

    fl = rep["exp_a_operator_microbenchmarks"].get("fused_lut_ablation") or {}
    if fl:
        lines.extend([
            "",
            "### 1.1 `FUSED_LUT` Zero-Overhead Epilogue Fusion Proof (`Conv1x1 [1,32,32,32->64] + HardSwish`)",
            f"- **Bare `Conv1x1` (no LUT)**: `{fl['bare_conv1x1_no_lut_hw_cycles']:.0f}` HW cycles (`{fl['bare_conv1x1_no_lut_e2e_cycles']:.0f}` E2E cycles)",
            f"- **1-Pass `Conv1x1 + FUSED_LUT`**: `{fl['fused_lut_1pass_hw_cycles']:.0f}` HW cycles (`+{fl['fused_incremental_hw_cycles']:.0f}` incremental cycles = 16-beat 256B LUT preload!) / `{fl['fused_lut_1pass_e2e_cycles']:.0f}` E2E cycles",
            f"- **2-Pass `Conv1x1 + Standalone HW LUT_ACT`**: `{fl['unfused_2pass_hw_lut_e2e_cycles']:.0f}` E2E cycles (**`{fl['speedup_vs_unfused_hw_lut_x']:.2f}x`** slower due to extra 128 KiB DDR round-trip)",
            f"- **2-Pass `Conv1x1 + VexRiscv CPU LUT_ACT`**: `{fl['conv1x1_plus_cpu_lut_e2e_cycles']:.0f}` E2E cycles (**`{fl['speedup_vs_separate_cpu_lut_x']:.2f}x`** slower)",
        ])

    b_data = rep["exp_b_lowbit_scaling_and_bandwidth"]
    lines.extend([
        "",
        "---",
        "",
        "## 2. Experiment B — Real-Silicon `W4A8` (`128 MAC/cycle`) vs `W8A8` (`64 MAC/cycle`) Scaling & Bandwidth",
        "",
        "### 2.1a Empirical Per-Output-Tile K-Reduction Linear Model (`K = 64..512`, Open-Page Regime)",
        "| Quantization Mode | `C_fixed` (cyc/tile) | `C_ktile` Slope (cyc/`TK=16`) | Non-Stall Slope | Stall Slope | Asymptotic DDR2 GOPS | Fit `R^2` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for qm, fit in b_data["k_linear_fits_k64_to_512_open_page"].items():
        asym_gops = (8192.0 * 0.1) / max(fit["cycles_per_ktile"], 1.0)
        lines.append(
            f"| `{qm}` | {fit['fixed_cycles_per_output_tile']:.2f} | **{fit['cycles_per_ktile']:.2f}** | "
            f"{fit['non_stall_cycles_per_ktile']:.2f} | {fit['stall_cycles_per_ktile']:.2f} | "
            f"**{asym_gops:.2f} GOPS** | {fit['r2_fit']:.6f} |"
        )

    lines.extend([
        "",
        "### 2.1b Full-Range K-Sweep Fit (`K = 64..1024`, Including `K=1024` Power-of-2 DDR2 Bank-Row Conflict)",
        "| Quantization Mode | `C_fixed` (cyc/tile) | `C_ktile` Slope (cyc/`TK=16`) | Non-Stall Slope | Stall Slope | Fit `R^2` |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for qm, fit in b_data["k_linear_fits_per_output_tile"].items():
        lines.append(
            f"| `{qm}` | {fit['fixed_cycles_per_output_tile']:.2f} | **{fit['cycles_per_ktile']:.2f}** | "
            f"{fit['non_stall_cycles_per_ktile']:.2f} | {fit['stall_cycles_per_ktile']:.2f} | {fit['r2_fit']:.6f} |"
        )

    lines.extend([
        "",
        "### 2.2 Compute-Bound Large-Matrix Peak Silicon GOPS (`[128, K] @ [K, 128]`)",
        "| Workload | Mode | Pkg Bytes | E2E (ms) | HW (ms) | Stall% | HW Padded GOPS | E2E GOPS | HW Speedup vs `W8A8` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in b_data["large_gemm_runs"]:
        lines.append(
            f"| `{r['run_name']}` | `{r['quant_mode']}` | {r['pkg_bytes']:,} | {r['info_e2e_ms']:.4f} | "
            f"{r['hw_ms']:.4f} | {r['hw_stall_pct_of_hw']:.1f}% | **{r['hw_padded_gops']:.3f}** | "
            f"{r['e2e_logical_gops']:.3f} | **{r['hw_speedup_vs_w8_x']:.2f}x** |"
        )

    lines.extend([
        "",
        "### 2.3 Memory-Bound Small-`M` `GEMV` / Token-Decode Sweep (`[M, 512] @ [512, 256]`, `M = 1..64`)",
        "| `M` | Mode | E2E (ms) | HW Cyc | Stall% | Effective DDR2 BW | HW Logical GOPS | HW Speedup vs `W8` | E2E Speedup vs `W8` |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in b_data["gemv_msweep_runs"]:
        bw = r["ddr_bw_hw"]
        lines.append(
            f"| {r['m_rows']} | `{r['quant_mode']}` | {r['info_e2e_ms']:.4f} | {r['hw_cycles']:.0f} | "
            f"{r['hw_stall_pct_of_hw']:.1f}% | {bw['gb_per_s']:.3f} GB/s ({bw['gib_per_s']:.3f} GiB/s) | "
            f"{r['hw_logical_gops']:.3f} | **{r['hw_speedup_vs_w8_x']:.2f}x** | **{r['e2e_speedup_vs_w8_x']:.2f}x** |"
        )

    lines.extend([
        "",
        "### 2.4 Spatial `3x3 Conv2D` (`[1, 16, 16, 64 -> 128]`) `W4A8` vs `W8A8`",
        "| Mode | Pkg Bytes (`W8 / W4`) | E2E (ms) | HW (ms) | Stall% | HW Logical GOPS | E2E GOPS | Speedup vs `W8A8` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in b_data["spatial_conv_runs"]:
        lines.append(
            f"| `{r['quant_mode']}` | {r['pkg_bytes']:,} ({r['pkg_reduction_vs_w8']:.2f}x) | {r['info_e2e_ms']:.4f} | "
            f"{r['hw_ms']:.4f} | {r['hw_stall_pct_of_hw']:.1f}% | **{r['hw_logical_gops']:.3f}** | "
            f"{r['e2e_logical_gops']:.3f} | **{r['e2e_speedup_vs_w8_x']:.2f}x** |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Experiment C — End-to-End Progressive `HWFeature` Ablation (`INFO` E2E + `PROFILE` Decomposition)",
        "",
        "| Track / Model | Bitstream (`Features`) | Prec | HW/Tot Layers | Arena (B) | Pkg (B) | INFO E2E (ms) | Speedup | HW% | Stall% | im2col% | CPU_Op% | Compact% | Sync% | MMIO% | Regime |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for _track, rows in rep["exp_c_progressive_feature_ablation"].items():
        for r in rows:
            p = r["pct_e2e"]
            lines.append(
                f"| `{r['arch_id']}` | `{r['features']}` | `{r['precision']}` | {r['hw_layers']}/{r['num_layers']} | "
                f"{r['arena_bytes']:,} | {r['pkg_bytes']:,} | **{r['info_e2e_ms']:.4f}** | **{r['speedup_vs_base_x']:.2f}x** | "
                f"{p['hw_compute']:.1f}% | {p['dram_stall']:.1f}% | {p['im2col_pad']:.1f}% | {p['cpu_ops']:.1f}% | "
                f"{p['compact']:.1f}% | {p['cache_sync']:.1f}% | {p['mmio_disp']:.1f}% | `{r['roofline']['regime']}` |"
            )

    d_data = rep["exp_d_post_opt_roofline_analysis"]
    rb     = d_data["roofline_boundaries"]
    c1     = rb["1_compute_bound_ceiling"]
    c2     = rb["2_ddr2_bandwidth_ceiling"]
    c3     = rb["3_tile_geometry_and_dwconv_utilization"]
    c4     = rb["4_rv32_mmio_tile_dispatch_floor"]

    lines.extend([
        "",
        "---",
        "",
        "## 4. Experiment D — Post-Optimization Roofline Boundaries on `XC7K70T` (`100 MHz`, DDR2-800)",
        "",
        f"1. **Compute Roofline (`SIMDPEArray` + `WeightUnpacker`)**: "
        f"`W8A8` reaches **{c1['w8a8_measured_peak_gops']:.3f} / 12.800 GOPS ({c1['w8a8_util_of_peak_pct']:.1f}%)** on `{c1['w8a8_workload']}`, "
        f"while `W4A8` (`FEAT_LOWBIT` `128 MAC/cycle`) reaches **{c1['w4a8_measured_peak_gops']:.3f} / 25.600 GOPS ({c1['w4a8_util_of_peak_pct']:.1f}%)** "
        f"on `{c1['w4a8_workload']}` (**{c1['w4a8_vs_w8a8_silicon_x']:.2f}x** real-silicon compute scaling).",
        f"2. **DDR2-800 NativePort Bandwidth Roofline (`1.41 GB/s` ceiling)**: "
        f"At `M=1` single-token decode (`[1,512]@[512,256]`), `W8A8` streams at **{c2['m1_gemv_w8_bw_gbps']:.3f} GB/s** (`{c2['m1_gemv_w8_stall_pct']:.1f}%` stall); "
        f"`W4A8` halves weight traffic to deliver **{c2['m1_gemv_w4_vs_w8_hw_speedup_x']:.2f}x** HW (`{c2['m1_gemv_w4_vs_w8_e2e_speedup_x']:.2f}x` E2E) speedup. "
        f"`DMA2DOpEngine` (`{c2['dma2d_peak_op']}`) sustains **{c2['dma2d_peak_gbps']:.3f} GB/s ({c2['dma2d_peak_gibps']:.3f} GiB/s)**.",
        f"3. **Tile Geometry & `DW_CONV` Utilization Boundary**: "
        f"`{c3['dwconv_op_id']}` achieves **{c3['dwconv_speedup_vs_cpu']:.2f}x** over VexRiscv CPU (`{c3['dwconv_hw_gops']:.3f} GOPS`, `{c3['dwconv_stall_pct']:.1f}%` DDR2 window stall).",
        f"4. **Soft-Core RV32 MMIO Dispatch Floor**: "
        f"On `W4A8` `K=64` tiles (`{c4['w4_k64_hw_cycles_per_tile']:.1f}` HW cycles/tile), VexRiscv CSR setup + poll costs "
        f"`{c4['w4_k64_mmio_cycles_per_tile']:.1f}` cycles/tile (`{c4['w4_k64_mmio_pct_of_e2e']:.1f}%` of E2E).",
        "",
    ])
    return "\n".join(lines)


# Offline Static Workload & Roofline Analysis ------------------------------------------------------

def run_roofline_suite(
    *,
    hw_cfg: HardwareConfig,
    sys_clk_freq: int = 100_000_000,
    npu_clk_freq: int | None = None,
) -> dict[str, Any]:
    """Build offline static cycle/roofline profiles from production microbenchmark workloads."""
    from litenpu.bench.bottlenecks.suites import summarize_workload_static_profile
    from litenpu.bench.profiler import compute_analytical_roofline
    from litenpu.bench.workloads import (
        build_conv_and_cpu_micro_suite,
        build_tile_gemm_micro_suite,
    )

    workloads = [
        *build_tile_gemm_micro_suite(hw_cfg),
        *build_conv_and_cpu_micro_suite(hw_cfg),
    ]
    rows: list[dict[str, Any]] = []
    for w in workloads:
        profile  = summarize_workload_static_profile(w, hw_cfg)
        w4_macs  = int(profile.get("logical_w4_macs_per_inf", 0))
        roofline = compute_analytical_roofline(
            hw_cfg,
            logical_ops  = int(profile["logical_ops_per_inf"]),
            padded_ops   = int(profile["padded_ops_per_inf"]),
            has_w4_macs  = w4_macs > 0,
            sys_clk_freq = sys_clk_freq,
            npu_clk_freq = npu_clk_freq,
        )
        rows.append({
            **profile,
            "description":             w.description,
            "estimated_zero_stall_ms": round(float(profile["est_zero_st_cyc"]) * 1e3 / float(sys_clk_freq), 4),
            "roofline":                roofline,
        })

    eff_npu   = int(npu_clk_freq if npu_clk_freq is not None else sys_clk_freq)
    peak_gops = (2.0 * hw_cfg.simd_k * hw_cfg.lanes_n * max(1, hw_cfg.num_engines) * eff_npu) / 1e9
    return {
        "hw_features":     hw_cfg.features_expr,
        "hw_feature_mask": hw_cfg.feature_mask,
        "sys_clk_freq":    int(sys_clk_freq),
        "npu_clk_freq":    eff_npu,
        "peak_int8_gops":  round(peak_gops, 3),
        "workloads":       rows,
    }


def render_roofline_markdown_report(report: dict[str, Any]) -> str:
    """Format offline static workload & analytical roofline estimates as Markdown."""
    lines = [
        "# LiteNPU Offline Workload & Roofline Analysis",
        "",
        f"- **Features**: `{report['hw_features']}` (mask `0x{int(report['hw_feature_mask']):02x}`)",
        f"- **Clock**: sys `{report['sys_clk_freq'] / 1e6:.1f} MHz`, "
        f"NPU `{report['npu_clk_freq'] / 1e6:.1f} MHz`, "
        f"peak INT8 `{report['peak_int8_gops']:.3f} GOPS`",
        "",
        "| Workload | Category | Layers | Pkg (B) | Arena (B) | Logical Ops | Padded Ops | "
        "Zero-Stall Cycles | Est. HW (ms) | Pad Eff% | Peak GOPS |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["workloads"]:
        pad_eff = (
            f"{100.0 * r['logical_ops_per_inf'] / r['padded_ops_per_inf']:.1f}%"
            if r["padded_ops_per_inf"] > 0 else "N/A"
        )
        lines.append(
            f"| `{r['name']}` | `{r['category']}` | {r['num_layers']} | {r['pkg_bytes']:,} | "
            f"{r['arena_bytes']:,} | {r['logical_ops_per_inf']:,} | {r['padded_ops_per_inf']:,} | "
            f"{r['est_zero_st_cyc']:,.1f} | {r['estimated_zero_stall_ms']:.4f} | {pad_eff} | "
            f"{r['roofline']['peak_gops']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


# Main Runner CLI ----------------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description = "Run LiteNPU benchmark suites, analytical roofline, and bottleneck analysis.",
    )
    p.add_argument("--suite",         choices=["models", "roofline"], default="models",
                   help="Suite: `models` (Level 1–3 real models) or `roofline` (offline static analysis).")
    p.add_argument("--backends",      default="emulator",
                   help="Comma-separated production backends for `--suite models` (default: emulator).")
    p.add_argument("--levels",        default="1,2,3",
                   help="Comma-separated model complexity levels to run (default: 1,2,3).")
    p.add_argument("--models",        default=None,
                   help="Optional comma-separated model_id filter for `--suite models`.")
    p.add_argument("--num-samples",   default=24, type=int,
                   help="Number of test samples evaluated per model (default: 24).")
    p.add_argument("--features",      default="FULL",
                   help="Target HWFeature expression when `--hw-dir` is omitted (default: FULL).")
    p.add_argument("--hw-dir",        default=None, type=Path,
                   help="Hardware artifact directory (`hw_manifest.json` / `csr.csv`) for hardware/roofline config.")
    p.add_argument("--cache-dir",     default=None, type=Path,
                   help="Optional cache directory for real model artifacts and datasets.")
    p.add_argument("--mnist-dir",     default=None, type=Path,
                   help="Optional directory containing standard IDX MNIST files.")
    p.add_argument("--work-dir",      default=get_build_dir("bench_results"), type=Path,
                   help="Output directory for generated JSON telemetry and Markdown reports.")
    p.add_argument("--out-json",      default=None, type=Path, help="Optional explicit JSON output path.")
    p.add_argument("--out-md",        default=None, type=Path, help="Optional explicit Markdown report output path.")
    return p


def main(argv: list[str] | None = None) -> int:
    args     = build_arg_parser().parse_args(argv)
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.suite == "models":
        from litenpu.bench.runners import run_benchmark_suite, write_benchmark_reports

        backends  = [b.strip() for b in args.backends.split(",") if b.strip()]
        levels    = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
        model_ids = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
        hw_dir    = args.hw_dir.resolve() if args.hw_dir is not None else None

        rep = run_benchmark_suite(
            work_dir     = work_dir,
            backends     = backends,
            levels       = levels,
            model_ids    = model_ids,
            num_samples  = args.num_samples,
            hw_dir       = hw_dir,
            features     = args.features,
            cache_dir    = args.cache_dir.resolve() if args.cache_dir is not None else None,
            mnist_dir    = args.mnist_dir.resolve() if args.mnist_dir is not None else None,
        )
        paths = write_benchmark_reports(rep, work_dir, stem=f"{args.suite}_report")
        if args.out_json is not None:
            args.out_json.resolve().write_text(Path(paths["json_path"]).read_text(encoding="utf-8"), encoding="utf-8")
        if args.out_md is not None:
            args.out_md.resolve().write_text(Path(paths["md_path"]).read_text(encoding="utf-8"), encoding="utf-8")
        print(Path(paths["md_path"]).read_text(encoding="utf-8"))
        return 0 if rep["all_0ulp_exact"] else 1

    # Offline static roofline / workload analysis:
    if args.hw_dir is not None:
        from litenpu.deploy.transport import parse_soc_metadata

        meta      = parse_soc_metadata(args.hw_dir.resolve())
        hw_cfg    = meta["hw_config"]
        sys_clk   = int(meta["sys_clk_freq"])
        npu_clk   = int(meta["npu_clk_freq"])
    else:
        hw_cfg    = HardwareConfig(features=args.features)
        sys_clk   = 100_000_000
        npu_clk   = None

    report = run_roofline_suite(hw_cfg=hw_cfg, sys_clk_freq=sys_clk, npu_clk_freq=npu_clk)
    json_out = (args.out_json or (work_dir / "roofline_report.json")).resolve()
    md_out   = (args.out_md   or (work_dir / "roofline_report.md")).resolve()
    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_text = render_roofline_markdown_report(report)
    md_out.write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    print(f"\n[SAVED] JSON -> {json_out}")
    print(f"[SAVED] Markdown -> {md_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
