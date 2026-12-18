#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Static analytical workload profile helper (`bench.bottlenecks`)."""

from __future__ import annotations

from typing import Any

from litenpu.bench.profiler import (
    classify_post_opt_roofline,
    compute_ddr_bandwidth_metrics,
    fit_linear_ktile_model,
    theoretical_tile_fsm_breakdown,
)
from litenpu.bench.workloads import (
    BenchWorkload,
    OperatorBenchPair,
    build_conv_and_cpu_micro_suite,
    build_tile_gemm_micro_suite,
)
from litenpu.common import HardwareConfig
from litenpu.compiler import plan_payload as pp
from litenpu.compiler.packer import compute_layer_ops, parse_package


def summarize_workload_static_profile(workload: BenchWorkload, hw_cfg: HardwareConfig) -> dict[str, Any]:
    """Compute static analytical cycle & roofline metrics for a v6 `BenchWorkload` without a board."""
    parsed = parse_package(workload.pkg_bytes)
    ops_info = compute_layer_ops(parsed, tile_m=hw_cfg.tile_m)
    const_hdr = pp.unpack_constants_header(parsed.constants)
    op_raw = parsed.constants[
        const_hdr.op_records_offset:const_hdr.op_records_offset + const_hdr.op_records_size
    ]
    op_records = pp.unpack_op_records(op_raw, len(parsed.steps))
    layers = [rec for rec in op_records if int(rec.op_type) != 0]  # skip NOP records
    est_hw_cyc = 0.0
    for d in layers:
        if d.k_padded > 0 and d.m_padded > 0 and d.n_padded > 0:
            mt_cnt = max(1, d.m_padded // hw_cfg.tile_m)
            nt_cnt = max(1, d.n_padded // hw_cfg.tile_n)
            wb = 4 if int(d.w_dtype) in (5, 6) else 8
            tf_first = theoretical_tile_fsm_breakdown(hw_cfg, int(d.k_padded), w_bits=wb, reuse_epi=False)
            tf_reuse = theoretical_tile_fsm_breakdown(hw_cfg, int(d.k_padded), w_bits=wb, reuse_epi=True)
            est_hw_cyc += nt_cnt * (
                float(tf_first["total_zero_stall_cycles"]) +
                max(0, mt_cnt - 1) * float(tf_reuse["total_zero_stall_cycles"])
            )
    return {
        "name":             workload.name,
        "category":         workload.category,
        "pkg_bytes":        len(workload.pkg_bytes),
        "arena_bytes":      int(parsed.plan_header.total_arena_bytes),
        "num_layers":       len(layers),
        "est_zero_st_cyc":  round(est_hw_cyc, 1),
        **ops_info,
    }


__all__ = [
    "BenchWorkload",
    "OperatorBenchPair",
    "build_tile_gemm_micro_suite",
    "build_conv_and_cpu_micro_suite",
    "summarize_workload_static_profile",
    "classify_post_opt_roofline",
    "compute_ddr_bandwidth_metrics",
    "fit_linear_ktile_model",
    "theoretical_tile_fsm_breakdown",
]
