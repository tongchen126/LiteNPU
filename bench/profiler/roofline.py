#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Analytical `TileEngine` + `CommandRing` cycle model, K-sweep regression & Roofline analyzer (`bench.profiler`)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from litexnn.common import HWFeature, HardwareConfig, align_up, is_w4_double_k


def theoretical_tile_fsm_breakdown(
    hw_cfg: HardwareConfig,
    k_len: int,
    accum_out: bool = True,
    *,
    reuse_epi: bool = False,
    w_bits: int = 8,
    m_valid: int | None = None,
    group_size: int = 0,
    sys_clk_freq: int = 100_000_000,
    npu_clk_freq: int | None = None,
    cmd_ring: bool = True,
    cmdq_depth: int = 32,
) -> dict[str, Any]:
    """Compute exact zero-stall Ping-Pong RTL state cycle counts of `TileEngine` (+ `CommandRing` vs CSR)."""
    tm        = hw_cfg.tile_m
    tn        = hw_cfg.tile_n
    tk        = hw_cfg.tile_k
    sk        = hw_cfg.simd_k
    ln        = hw_cfg.lanes_n
    dma_bytes = hw_cfg.dma_bus_width // 8
    u32_pbeat = hw_cfg.dma_bus_width // 32
    n_ktiles  = max(1, k_len // tk)
    m_eff     = tm if (m_valid is None or m_valid <= 0 or m_valid > tm) else int(m_valid)

    use_w4_2x = (
        w_bits == 4 and
        (HWFeature.LOWBIT in hw_cfg.features) and
        is_w4_double_k(hw_cfg)
    )
    use_w4_half_bw = (w_bits == 4) and (HWFeature.LOWBIT in hw_cfg.features)

    drain_lanes    = math.gcd(ln, dma_bytes)
    epi_bytes      = align_up(12 * tn, dma_bytes)
    epi_beats      = epi_bytes // dma_bytes
    epi_per_beat   = 1 if (u32_pbeat <= 3 * drain_lanes) else u32_pbeat
    epi_zero_stall = 0 if (not accum_out or reuse_epi) else (1 + epi_beats * epi_per_beat)

    act_beats_per_k = align_up(m_eff * tk, dma_bytes) // dma_bytes
    w_beats_per_k   = ((tn * tk) // 2) // dma_bytes if use_w4_half_bw else ((tn * tk) // dma_bytes)

    grp_hdr_beats = 0
    kt_per_grp    = 0
    if use_w4_half_bw and group_size > 0:
        grp_hdr_beats = align_up(2 * tn, dma_bytes) // dma_bytes
        kt_per_grp    = max(1, group_size // tk)

    base_ld_cyc_per_k = (1 + act_beats_per_k) + (1 + w_beats_per_k)
    avg_grp_extra     = ((1 + grp_hdr_beats + 4) / float(kt_per_grp)) if kt_per_grp > 0 else 0.0
    ld_cyc_per_k      = base_ld_cyc_per_k + avg_grp_extra

    k_steps_eff     = max(1, (tk // sk) // (2 if use_w4_2x else 1))
    pe_issues_per_k = k_steps_eff * m_eff * (tn // ln)
    ktile_zero_st   = max(ld_cyc_per_k, float(pe_issues_per_k))

    drain_zero_st   = (1 + ((m_eff * tn) // drain_lanes + 5) + 1) if accum_out else 0
    total_zero_st   = (
        epi_zero_stall
        + ld_cyc_per_k
        + max(0, n_ktiles - 1) * ktile_zero_st
        + (pe_issues_per_k + 3)
        + drain_zero_st
    )
    pure_mac_cycles = n_ktiles * pe_issues_per_k
    macs_per_cycle  = (2 if use_w4_2x else 1) * sk * ln
    eff_npu_clk     = float(npu_clk_freq if npu_clk_freq is not None else sys_clk_freq)
    peak_gops       = (2.0 * macs_per_cycle * eff_npu_clk) / 1e9

    beats_per_desc  = max(1, 64 // dma_bytes)
    ring_amortized  = (2.0 + (2.0 + cmdq_depth * beats_per_desc) / max(1, cmdq_depth)) if cmd_ring else 2698.0

    return {
        "w_bits":                            4 if use_w4_half_bw else 8,
        "m_effective":                       m_eff,
        "group_size":                        group_size,
        "k_len":                             k_len,
        "num_ktiles":                        n_ktiles,
        "macs_per_cycle":                    macs_per_cycle,
        "peak_gops":                         round(peak_gops, 3),
        "epi_zero_stall_cycles":             epi_zero_stall,
        "act_load_beats_per_ktile":          act_beats_per_k,
        "weight_load_beats_per_ktile":       w_beats_per_k,
        "group_hdr_beats_per_group":         grp_hdr_beats,
        "pe_mac_issue_cycles_per_ktile":     pe_issues_per_k,
        "compute_fsm_cycles_per_ktile":      pe_issues_per_k,
        "ktile_zero_stall_cycles":           round(ktile_zero_st, 2),
        "drain_epilogue_zero_stall_cycles":  drain_zero_st,
        "total_zero_stall_cycles":           round(total_zero_st, 2),
        "est_dispatch_cycles_per_tile":      round(ring_amortized, 2),
        "pure_pe_mac_active_cycles":         pure_mac_cycles,
        "zero_stall_pe_duty_pct":            round(100.0 * pure_mac_cycles / max(total_zero_st, 1.0), 2),
        "asymptotic_zero_stall_pe_duty_pct": round(100.0 * pe_issues_per_k / max(ktile_zero_st, 1.0), 2),
    }


def fit_linear_ktile_model(
    k_sweep_points: list[dict[str, Any]],
    tile_k: int,
    num_output_tiles: int = 1,
) -> dict[str, float]:
    """Fit per-output-tile `hw_cycles = C_fixed + C_ktile * (K / tile_k)` across a K-sweep."""
    scale  = float(max(1, num_output_tiles))
    ks     = np.array([pt["k_len"] / float(tile_k) for pt in k_sweep_points], dtype=np.float64)
    hw_c   = np.array([pt["hw_cycles"] / scale for pt in k_sweep_points], dtype=np.float64)
    st_c   = np.array([pt["hw_stall_cycles"] / scale for pt in k_sweep_points], dtype=np.float64)
    nost_c = hw_c - st_c

    c_slope, c_inter = np.polyfit(ks, hw_c, 1)
    s_slope, s_inter = np.polyfit(ks, st_c, 1)
    n_slope, n_inter = np.polyfit(ks, nost_c, 1)

    hw_pred = c_inter + c_slope * ks
    ss_res  = float(np.sum((hw_c - hw_pred) ** 2))
    ss_tot  = float(np.sum((hw_c - np.mean(hw_c)) ** 2))
    r2      = 1.0 - (ss_res / ss_tot if ss_tot > 0 else 0.0)

    out: dict[str, float] = {
        "num_output_tiles_normalized":        int(max(1, num_output_tiles)),
        "fixed_cycles_per_output_tile":       round(float(c_inter), 2),
        "cycles_per_ktile":                   round(float(c_slope), 2),
        "fixed_stall_cycles_per_output_tile": round(float(s_inter), 2),
        "stall_cycles_per_ktile":             round(float(s_slope), 2),
        "non_stall_fixed_cycles":             round(float(n_inter), 2),
        "non_stall_cycles_per_ktile":         round(float(n_slope), 2),
        "r2_fit":                             round(r2, 6),
    }
    if all("e2e_cycles" in pt for pt in k_sweep_points):
        e2e_c = np.array([pt["e2e_cycles"] / scale for pt in k_sweep_points], dtype=np.float64)
        mmio_c = np.maximum(0.0, e2e_c - hw_c)
        out["mean_dispatch_cycles_per_tile"] = round(float(np.mean(mmio_c)), 2)
    return out


def compute_ddr_bandwidth_metrics(
    bytes_moved: int,
    cycles: float,
    sys_clk_freq: int = 100_000_000,
    measured_ddr_peak_bps: float = 1.41e9,
) -> dict[str, float]:
    """Compute effective DDR throughput (`MB/s`, `MiB/s`, `GB/s`, `GiB/s`, and `%` of peak)."""
    if cycles <= 0 or bytes_moved <= 0:
        return {
            "bytes_moved":       int(max(0, bytes_moved)),
            "bytes_per_cycle":   0.0,
            "mb_per_s":          0.0,
            "mib_per_s":         0.0,
            "gb_per_s":          0.0,
            "gib_per_s":         0.0,
            "ddr_peak_util_pct": 0.0,
        }
    bps = (float(bytes_moved) * float(sys_clk_freq)) / float(cycles)
    return {
        "bytes_moved":       int(bytes_moved),
        "bytes_per_cycle":   round(float(bytes_moved) / float(cycles), 4),
        "mb_per_s":          round(bps / 1e6, 2),
        "mib_per_s":         round(bps / float(1024 ** 2), 2),
        "gb_per_s":          round(bps / 1e9, 4),
        "gib_per_s":         round(bps / float(1024 ** 3), 4),
        "ddr_peak_util_pct": round(100.0 * bps / max(measured_ddr_peak_bps, 1.0), 2),
    }


def compute_analytical_roofline(
    hw_cfg: HardwareConfig,
    *,
    logical_ops: int,
    padded_ops: int,
    has_w4_macs: bool = False,
    e2e_cycles: float = 0.0,
    hw_cycles: float = 0.0,
    sys_clk_freq: int = 100_000_000,
    npu_clk_freq: int | None = None,
) -> dict[str, float]:
    """Compute board-agnostic peak GOPS ceiling & achieved E2E / HW Roofline utilization."""
    eff_npu_clk  = float(npu_clk_freq if npu_clk_freq is not None else sys_clk_freq)
    use_w4_peak  = bool(has_w4_macs and (HWFeature.LOWBIT in hw_cfg.features) and is_w4_double_k(hw_cfg))
    macs_per_cyc = (2 if use_w4_peak else 1) * hw_cfg.simd_k * hw_cfg.lanes_n * max(1, hw_cfg.num_engines)
    peak_gops    = (2.0 * macs_per_cyc * eff_npu_clk) / 1e9

    e2e_log_gops = (float(logical_ops) * float(sys_clk_freq) / (e2e_cycles * 1e9)) if e2e_cycles > 0 else 0.0
    hw_log_gops  = (float(logical_ops) * eff_npu_clk / (hw_cycles * 1e9))          if hw_cycles > 0  else 0.0
    hw_pad_gops  = (float(padded_ops)  * eff_npu_clk / (hw_cycles * 1e9))          if hw_cycles > 0  else 0.0

    return {
        "peak_gops":             round(peak_gops, 4),
        "e2e_logical_gops":      round(e2e_log_gops, 4),
        "hw_logical_gops":       round(hw_log_gops, 4),
        "hw_padded_gops":        round(hw_pad_gops, 4),
        "e2e_roofline_util_pct": round(100.0 * e2e_log_gops / max(peak_gops, 1e-9), 2),
        "hw_roofline_util_pct":  round(min(100.0, 100.0 * hw_log_gops / max(peak_gops, 1e-9)), 2),
    }


def classify_post_opt_roofline(
    *,
    e2e_cycles: float,
    hw_cycles: float,
    hw_stall_cycles: float,
    mmio_cycles: float,
    im2col_cycles: float = 0.0,
    cpu_op_cycles: float = 0.0,
    compact_cycles: float = 0.0,
    sync_cycles: float = 0.0,
    logical_ops: int = 0,
    padded_ops: int = 0,
    has_w4_macs: bool = False,
    bytes_moved: int = 0,
    sys_clk_freq: int = 100_000_000,
    npu_clk_freq: int | None = None,
) -> dict[str, Any]:
    """Classify a workload into its hardware roofline regime across any LiteX FPGA target."""
    eff_npu     = int(npu_clk_freq if npu_clk_freq is not None else sys_clk_freq)
    sys_per_npu = float(max(sys_clk_freq, 1)) / float(max(eff_npu, 1))
    e2e         = max(float(e2e_cycles), 1.0)
    hw          = max(float(hw_cycles), 0.0)
    st          = max(float(hw_stall_cycles), 0.0)
    cmp         = max(0.0, hw - st)

    cpu_legacy  = float(im2col_cycles + cpu_op_cycles + compact_cycles)
    sw_disp     = max(0.0, e2e - (hw * sys_per_npu) - cpu_legacy - float(sync_cycles))
    pad_eff     = (float(logical_ops) / float(padded_ops)) if padded_ops > 0 else 1.0
    hw_pad_gops = (float(padded_ops) * float(eff_npu) / (hw * 1e9)) if hw > 0 else 0.0
    hw_log_gops = (float(logical_ops) * float(eff_npu) / (hw * 1e9)) if hw > 0 else 0.0
    bw_info     = compute_ddr_bandwidth_metrics(
        bytes_moved, hw if hw > 0 else e2e, sys_clk_freq=(eff_npu if hw > 0 else sys_clk_freq)
    )
    w8_ceiling  = (2.0 * 64.0 * float(eff_npu)) / 1e9

    if cpu_legacy / e2e >= 0.30:
        regime = "CPU_FALLBACK_BOUND"
    elif sw_disp / e2e >= 0.35 or float(mmio_cycles) / e2e >= 0.25:
        regime = "SW_MMIO_DISPATCH_BOUND"
    elif hw > 0 and (st / hw >= 0.35 or bw_info["ddr_peak_util_pct"] >= 45.0):
        regime = "DDR2_BANDWIDTH_BOUND"
    elif padded_ops > 0 and pad_eff < 0.55:
        regime = "TILE_GEOMETRY_UNDERUTIL"
    elif has_w4_macs and hw_pad_gops > w8_ceiling:
        regime = "W4_128MAC_COMPUTE_ROOFLINE"
    else:
        regime = "W8_64MAC_COMPUTE_ROOFLINE"

    return {
        "regime":                regime,
        "hw_padded_gops":        round(hw_pad_gops, 4),
        "hw_logical_gops":       round(hw_log_gops, 4),
        "pad_efficiency_pct":    round(100.0 * pad_eff, 2),
        "hw_compute_share_pct":  round(100.0 * cmp / e2e, 2),
        "ddr_stall_share_pct":   round(100.0 * st / e2e, 2),
        "sw_dispatch_share_pct": round(100.0 * sw_disp / e2e, 2),
        "cpu_legacy_share_pct":  round(100.0 * cpu_legacy / e2e, 2),
        "ddr_bw":                bw_info,
    }
