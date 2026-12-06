#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Structured `[SCHED]` telemetry parser, analytical `TileEngine` cycle model & roofline classifier."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from litexnn.common import HWFeature, HardwareConfig, align_up, is_w4_double_k
from litexnn.deploy.transport import strip_ansi


# Regular Expressions for `LITEXNN_SCHED_DEBUG_INFO` / `PROFILE` Logs ------------------------------

_MODEL_INIT_RE = re.compile(
    r"\[SCHED\]\s+stage=MODEL_INIT\s+job=(\d+)\s+pkg=(0x[0-9a-fA-F]+)\s+bytes=(\d+)\s+"
    r"layers=(\d+)\(hw=(\d+),cpu=(\d+)\)\s+arena=(\d+)B/(\d+)B\s+"
    r"tile=(\d+)x(\d+)x(\d+)\s+init_cyc=(\d+)"
)

_DONE_RE = re.compile(
    r"\[SCHED\]\s+stage=DONE\s+job=(\d+)\s+slot=(-?\d+)\s+rc=0\(OK\)\s+done=(\d+)/(\d+)\s+"
    r"\(total_ok=(\d+)\s+fail=(\d+)\s+cancel=(\d+)\s+rem=(-?\d+)\)"
    r"(?:\s+lat=[\d.]+us)?\s+\|\s+"
    r"cyc:\s+e2e=(\d+)\s+hw=(\d+)\([\d.]+%\)\s+stall=(\d+)\([\d.]+%\)\s+"
    r"im2col=(\d+)\([\d.]+%\)\s+cpu_op=(\d+)\([\d.]+%\)\s+compact=(\d+)\([\d.]+%\)\s+"
    r"sync=(\d+)\([\d.]+%,n=(\d+)\)\s+io=(\d+)\s+mmio=(\d+)\s+tiles=(\d+)\s+\|\s+bound=([A-Z0-9_]+)"
)

_HW_LAYER_RE = re.compile(
    r"\[SCHED\]\s+layer\[(\d+)\]\s+op=([A-Z0-9_]+)\(HW\)\s+"
    r"shape=(\d+)x(\d+)x(\d+)->(\d+)x(\d+)x(\d+)\s+"
    r"mnk=(\d+)x(\d+)x(\d+)\(pad=(\d+)x(\d+)x(\d+),util=([\d.]+)%\)\s+"
    r"tiles=(\d+)\s+cyc=(\d+)\s+hw=(\d+)\s+stall=(\d+)\([\d.]+%\)\s+"
    r"im2col=(\d+)\s+compact=(\d+)\s+sync=(\d+)"
)

_CPU_LAYER_RE = re.compile(
    r"\[SCHED\]\s+layer\[(\d+)\]\s+op=([A-Z0-9_]+)\((CPU|ALIAS)\)\s+"
    r"shape=(\d+)x(\d+)x(\d+)->(\d+)x(\d+)x(\d+)\s+"
    r"cyc=(\d+)\s+cpu_op=(\d+)\s+sync=(\d+)"
)


# Log Parser ---------------------------------------------------------------------------------------

def parse_detailed_profile_log(raw_log: str) -> dict[str, Any]:
    """Parse per-job `MODEL_INIT`, `DONE` breakdown, and per-layer `layer[i]` telemetry from UART log."""
    clean = strip_ansi(raw_log)
    inits_by_job: dict[int, dict[str, Any]] = {}
    jobs_by_id: dict[int, dict[str, Any]]   = {}
    current_done_job_id: int | None         = None

    for raw_line in clean.splitlines():
        line = raw_line.strip()
        if not line.startswith("[SCHED]"):
            continue

        m_init = _MODEL_INIT_RE.match(line)
        if m_init:
            jid = int(m_init.group(1))
            inits_by_job[jid] = {
                "job_id":      jid,
                "pkg_addr":    m_init.group(2),
                "pkg_bytes":   int(m_init.group(3)),
                "num_layers":  int(m_init.group(4)),
                "hw_layers":   int(m_init.group(5)),
                "cpu_layers":  int(m_init.group(6)),
                "arena_used":  int(m_init.group(7)),
                "arena_cap":   int(m_init.group(8)),
                "init_cycles": int(m_init.group(12)),
            }
            continue

        m_done = _DONE_RE.match(line)
        if m_done:
            jid        = int(m_done.group(1))
            e2e        = int(m_done.group(9))
            hw         = int(m_done.group(10))
            stall      = int(m_done.group(11))
            im2col     = int(m_done.group(12))
            cpu_op     = int(m_done.group(13))
            compact    = int(m_done.group(14))
            sync       = int(m_done.group(15))
            sync_cnt   = int(m_done.group(16))
            io_cyc     = int(m_done.group(17))
            mmio       = int(m_done.group(18))
            tiles      = int(m_done.group(19))
            bound      = m_done.group(20)
            accounted  = hw + mmio + im2col + cpu_op + compact + sync + io_cyc
            loop_other = max(0, e2e - accounted)
            hw_compute = max(0, hw - stall)

            jobs_by_id[jid] = {
                "job_id":            jid,
                "slot":              int(m_done.group(2)),
                "e2e_cycles":        e2e,
                "hw_cycles":         hw,
                "hw_compute_cycles": hw_compute,
                "hw_stall_cycles":   stall,
                "mmio_cycles":       mmio,
                "im2col_cycles":     im2col,
                "cpu_op_cycles":     cpu_op,
                "compact_cycles":    compact,
                "sync_cycles":       sync,
                "sync_count":        sync_cnt,
                "io_cycles":         io_cyc,
                "graph_loop_cycles": loop_other,
                "tile_dispatches":   tiles,
                "bottleneck_tag":    bound,
                "init_info":         inits_by_job.get(jid),
                "layers":            [],
            }
            current_done_job_id = jid
            continue

        m_hw_ly = _HW_LAYER_RE.match(line)
        if m_hw_ly and current_done_job_id is not None:
            l_tot  = int(m_hw_ly.group(17))
            l_hw   = int(m_hw_ly.group(18))
            l_st   = int(m_hw_ly.group(19))
            l_im   = int(m_hw_ly.group(20))
            l_cp   = int(m_hw_ly.group(21))
            l_sy   = int(m_hw_ly.group(22))
            l_mmio = max(0, l_tot - (l_hw + l_im + l_cp + l_sy))
            jobs_by_id[current_done_job_id]["layers"].append({
                "layer_idx":       int(m_hw_ly.group(1)),
                "op":              m_hw_ly.group(2),
                "exec_mode":       "HW",
                "in_shape":        [int(m_hw_ly.group(3)), int(m_hw_ly.group(4)), int(m_hw_ly.group(5))],
                "out_shape":       [int(m_hw_ly.group(6)), int(m_hw_ly.group(7)), int(m_hw_ly.group(8))],
                "mnk_logical":     [int(m_hw_ly.group(9)), int(m_hw_ly.group(10)), int(m_hw_ly.group(11))],
                "mnk_padded":      [int(m_hw_ly.group(12)), int(m_hw_ly.group(13)), int(m_hw_ly.group(14))],
                "tile_util_pct":   float(m_hw_ly.group(15)),
                "tiles":           int(m_hw_ly.group(16)),
                "total_cycles":    l_tot,
                "hw_cycles":       l_hw,
                "hw_stall_cycles": l_st,
                "im2col_cycles":   l_im,
                "compact_cycles":  l_cp,
                "cpu_op_cycles":   0,
                "sync_cycles":     l_sy,
                "mmio_est_cycles": l_mmio,
            })
            continue

        m_cpu_ly = _CPU_LAYER_RE.match(line)
        if m_cpu_ly and current_done_job_id is not None:
            jobs_by_id[current_done_job_id]["layers"].append({
                "layer_idx":       int(m_cpu_ly.group(1)),
                "op":              m_cpu_ly.group(2),
                "exec_mode":       m_cpu_ly.group(3),
                "in_shape":        [int(m_cpu_ly.group(4)), int(m_cpu_ly.group(5)), int(m_cpu_ly.group(6))],
                "out_shape":       [int(m_cpu_ly.group(7)), int(m_cpu_ly.group(8)), int(m_cpu_ly.group(9))],
                "mnk_logical":     None,
                "mnk_padded":      None,
                "tile_util_pct":   None,
                "tiles":           0,
                "total_cycles":    int(m_cpu_ly.group(10)),
                "hw_cycles":       0,
                "hw_stall_cycles": 0,
                "im2col_cycles":   0,
                "compact_cycles":  0,
                "cpu_op_cycles":   int(m_cpu_ly.group(11)),
                "sync_cycles":     int(m_cpu_ly.group(12)),
                "mmio_est_cycles": 0,
            })

    return {
        "inits_by_job": inits_by_job,
        "jobs_by_id":   jobs_by_id,
    }


# RTL Micro-Architecture Cycle Decomposition Model -------------------------------------------------

def theoretical_tile_fsm_breakdown(
    hw_cfg: HardwareConfig,
    k_len: int,
    accum_out: bool = True,
    *,
    w_bits: int = 8,
    m_valid: int | None = None,
    group_size: int = 0,
    sys_clk_freq: int = 100_000_000,
) -> dict[str, Any]:
    """Compute exact zero-stall Ping-Pong RTL state cycle counts of `TileEngine` for one output tile.

    Supports both `W8A8` (`64 MAC/cycle`, `64` issue cycles per `TK=16`) and `W4A8` (`FEAT_LOWBIT`,
    `128 MAC/cycle`, `32` issue cycles per `TK=16` + `0.5x` weight DMA beats + optional `GROUP_QUANT`
    scale headers), as well as dynamic `m_valid` (`1 <= m_valid <= TM`) row gating.
    """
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
    epi_zero_stall = (1 + epi_beats * epi_per_beat) if accum_out else 0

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
    peak_gops       = (2.0 * macs_per_cycle * sys_clk_freq) / 1e9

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

    return {
        "num_output_tiles_normalized":        int(max(1, num_output_tiles)),
        "fixed_cycles_per_output_tile":       round(float(c_inter), 2),
        "cycles_per_ktile":                   round(float(c_slope), 2),
        "fixed_stall_cycles_per_output_tile": round(float(s_inter), 2),
        "stall_cycles_per_ktile":             round(float(s_slope), 2),
        "non_stall_fixed_cycles":             round(float(n_inter), 2),
        "non_stall_cycles_per_ktile":         round(float(n_slope), 2),
        "r2_fit":                             round(r2, 6),
    }


# DDR2 Bandwidth & Post-Optimization Roofline Classification ---------------------------------------

def compute_ddr_bandwidth_metrics(
    bytes_moved: int,
    cycles: float,
    sys_clk_freq: int = 100_000_000,
    measured_ddr_peak_bps: float = 1.41e9,
) -> dict[str, float]:
    """Compute effective DDR throughput (`MB/s`, `MiB/s`, `GB/s`, `GiB/s`, and `%` of `1.41 GB/s`)."""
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
) -> dict[str, Any]:
    """Classify a workload into its post-Phase-4 hardware roofline regime on `XC7K70T`."""
    e2e = max(float(e2e_cycles), 1.0)
    hw  = max(float(hw_cycles), 0.0)
    st  = max(float(hw_stall_cycles), 0.0)
    cmp = max(0.0, hw - st)

    cpu_legacy = float(im2col_cycles + cpu_op_cycles + compact_cycles)
    sw_disp    = max(0.0, e2e - hw - cpu_legacy - float(sync_cycles))
    pad_eff    = (float(logical_ops) / float(padded_ops)) if padded_ops > 0 else 1.0
    hw_pad_gops = (float(padded_ops) * sys_clk_freq / (hw * 1e9)) if hw > 0 else 0.0
    hw_log_gops = (float(logical_ops) * sys_clk_freq / (hw * 1e9)) if hw > 0 else 0.0
    bw_info    = compute_ddr_bandwidth_metrics(bytes_moved, hw if hw > 0 else e2e, sys_clk_freq=sys_clk_freq)

    if cpu_legacy / e2e >= 0.30:
        regime = "CPU_FALLBACK_BOUND"
    elif sw_disp / e2e >= 0.35 or float(mmio_cycles) / e2e >= 0.25:
        regime = "SW_MMIO_DISPATCH_BOUND"
    elif hw > 0 and (st / hw >= 0.35 or bw_info["ddr_peak_util_pct"] >= 45.0):
        regime = "DDR2_BANDWIDTH_BOUND"
    elif padded_ops > 0 and pad_eff < 0.55:
        regime = "TILE_GEOMETRY_UNDERUTIL"
    elif has_w4_macs and hw_pad_gops > 12.8:
        regime = "W4_128MAC_COMPUTE_ROOFLINE"
    else:
        regime = "W8_64MAC_COMPUTE_ROOFLINE"

    return {
        "regime":              regime,
        "hw_padded_gops":      round(hw_pad_gops, 4),
        "hw_logical_gops":     round(hw_log_gops, 4),
        "pad_efficiency_pct":  round(100.0 * pad_eff, 2),
        "hw_compute_share_pct": round(100.0 * cmp / e2e, 2),
        "ddr_stall_share_pct": round(100.0 * st / e2e, 2),
        "sw_dispatch_share_pct": round(100.0 * sw_disp / e2e, 2),
        "cpu_legacy_share_pct": round(100.0 * cpu_legacy / e2e, 2),
        "ddr_bw":              bw_info,
    }
