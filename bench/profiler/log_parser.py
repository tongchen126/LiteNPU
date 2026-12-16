#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Cycle-share decomposition helpers for LiteNPU profiling telemetry (`bench.profiler`)."""

from __future__ import annotations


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


__all__ = [
    "decompose_job_cycle_shares",
]
