#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Structured `[SCHED]` UART telemetry parser & MMIO/Stall cycle decomposition (`bench.profiler`)."""

from __future__ import annotations

import re
from typing import Any

from litenpu.deploy.transport import strip_ansi


# Regular Expressions for `LITENPU_SCHED_DEBUG_INFO` / `PROFILE` Logs ------------------------------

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


def decompose_job_cycle_shares(
    *,
    e2e_cycles: float,
    hw_cycles: float,
    hw_stall_cycles: float,
    mmio_cycles: float | None = None,
    im2col_cycles: float = 0.0,
    cpu_op_cycles: float = 0.0,
    compact_cycles: float = 0.0,
    sync_cycles: float = 0.0,
    io_cycles: float = 0.0,
    tile_dispatches: int = 0,
    sys_clk_freq: int = 100_000_000,
    npu_clk_freq: int | None = None,
) -> dict[str, float]:
    """Compute normalized cycle/millisecond/percentage breakdown across HW compute, stall, MMIO & CPU."""
    sys_clk  = float(max(sys_clk_freq, 1))
    npu_clk  = float(max(npu_clk_freq if npu_clk_freq is not None else sys_clk_freq, 1))
    sys_per_npu = sys_clk / npu_clk

    e2e   = max(float(e2e_cycles), 0.0)
    hw    = max(float(hw_cycles), 0.0)
    stall = max(float(hw_stall_cycles), 0.0)
    comp  = max(0.0, hw - stall)

    hw_sys    = hw * sys_per_npu
    stall_sys = stall * sys_per_npu
    comp_sys  = comp * sys_per_npu
    cpu_aux   = float(im2col_cycles + cpu_op_cycles + compact_cycles + sync_cycles + io_cycles)
    mmio      = (
        float(mmio_cycles)
        if mmio_cycles is not None
        else max(0.0, e2e - hw_sys - cpu_aux)
    )
    denom = max(e2e, hw_sys, 1.0)
    return {
        "e2e_ms":                round(1e3 * e2e / sys_clk, 4),
        "hw_ms":                 round(1e3 * hw / npu_clk, 4),
        "hw_compute_pct_of_e2e": round(100.0 * comp_sys / denom, 2),
        "hw_stall_pct_of_hw":    round(100.0 * stall / max(hw, 1.0), 2),
        "hw_stall_pct_of_e2e":   round(100.0 * stall_sys / denom, 2),
        "mmio_pct_of_e2e":       round(100.0 * mmio / denom, 2),
        "cpu_aux_pct_of_e2e":    round(100.0 * cpu_aux / denom, 2),
        "mmio_cycles_per_tile":  round(mmio / max(1, int(tile_dispatches)), 2),
    }
