#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Modular bottleneck microbenchmarks, W4A8 scaling, CommandRing A/B & HWFeature ablation (`bench.bottlenecks`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from litenpu.bench.models import build_or_load_real_model, compile_real_model_for_hw
from litenpu.bench.profiler import (
    classify_post_opt_roofline,
    compute_analytical_roofline,
    compute_ddr_bandwidth_metrics,
    decompose_job_cycle_shares,
    fit_linear_ktile_model,
    theoretical_tile_fsm_breakdown,
)
from litenpu.bench.workloads import (
    BenchWorkload,
    OperatorBenchPair,
    build_conv_and_cpu_micro_suite,
    build_exp_a_operator_microbench_suite,
    build_exp_b_lowbit_scaling_suite,
    build_exp_c_ablation_suite,
    build_gemm_microbench,
    build_onnx_architecture_suite,
    build_tile_gemm_micro_suite,
)
from litenpu.common import HardwareConfig
from litenpu.compiler import plan_payload as pp
from litenpu.compiler.packer import compute_layer_ops, parse_package


def build_cmd_ring_ab_workloads(
    hw_cfg: HardwareConfig | None = None,
    cache_dir: Path | str | None = None,
) -> list[BenchWorkload]:
    """Build representative multi-tile & multi-layer workloads for CommandRing ON vs OFF A/B comparison."""
    cfg = hw_cfg or HardwareConfig(features="FULL")
    workloads: list[BenchWorkload] = [
        build_gemm_microbench(
            name        = "ab_gemm_many_small_tiles_64x64x64",
            category    = "cmd_ring_ab",
            m_rows      = 64,
            n_cols      = 64,
            k_cols      = 64,
            hw_cfg      = cfg,
            seed        = 501,
            description = "16-tile GEMM [64,64]@[64,64] (dispatch-sensitive small K=64)",
        ),
        build_gemm_microbench(
            name        = "ab_gemm_medium_tiles_128x128x128",
            category    = "cmd_ring_ab",
            m_rows      = 128,
            n_cols      = 128,
            k_cols      = 128,
            hw_cfg      = cfg,
            seed        = 502,
            description = "64-tile GEMM [128,128]@[128,128]",
        ),
    ]

    for mid in ("l1_mnist_lenet_int8", "l2_resnet8_cifar_int8", "l3_tinyllm_w4a8_grp"):
        art = build_or_load_real_model(mid, cache_dir=cache_dir)
        if (int(art.min_features) & ~int(cfg.features)) != 0:
            continue
        res      = compile_real_model_for_hw(art, cfg)
        compiled = res["compiled"]
        q_in0    = art.quantize_inputs(compiled.header.input_scale, compiled.header.input_zp, num_samples=1)[0]
        workloads.append(BenchWorkload(
            name        = f"ab_{mid}",
            category    = "cmd_ring_ab",
            description = f"{art.description} [CommandRing ON vs OFF]",
            pkg_bytes   = compiled.pkg_bytes,
            input_i8    = q_in0,
            extra_meta  = {
                "model_id":   mid,
                "num_layers": compiled.header.num_layers,
                **res["ops_info"],
            },
        ))
    return workloads


def make_cmd_ring_ab_job_specs(
    workloads: list[BenchWorkload],
    reps: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create production bundle `models` and `jobs` specs for CommandRing A/B workloads.

    Production bundles stage each workload identity once; repeated entries request multiple
    steady-state inferences. Dispatch-mode selection belongs to the production runtime and
    is not encoded as a per-job bundle flag.
    """
    models_spec = [
        {
            "name":       w.name,
            "pkg_bytes":  w.pkg_bytes,
            "extra_meta": {"category": w.category, "description": w.description, **w.extra_meta},
        }
        for w in workloads
    ]
    jobs_spec: list[dict[str, Any]] = []
    jid = 1
    for w in workloads:
        for _ in range(max(1, reps)):
            jobs_spec.append({
                "job_id":      jid,
                "run_name":    w.name,
                "model":       w.name,
                "input":       w.input_i8.tobytes(),
                "max_k_chunk": 0,
                "priority":    0,
            })
            jid += 1
    return models_spec, jobs_spec


def summarize_cmd_ring_ab_pair(
    *,
    name: str,
    ring_on: dict[str, Any],
    ring_off: dict[str, Any],
    hw_cfg: HardwareConfig,
    sys_clk_freq: int = 100_000_000,
) -> dict[str, Any]:
    """Compute speedup & MMIO% difference between CommandRing ON and single-tile CSR OFF baselines."""
    e2e_on  = float(ring_on.get("e2e_cycles", 0.0))
    e2e_off = float(ring_off.get("e2e_cycles", 0.0))
    hw_on   = float(ring_on.get("hw_cycles", 0.0))
    hw_off  = float(ring_off.get("hw_cycles", 0.0))
    st_on   = float(ring_on.get("hw_stall_cycles", 0.0))
    st_off  = float(ring_off.get("hw_stall_cycles", 0.0))

    sh_on  = decompose_job_cycle_shares(
        e2e_cycles=e2e_on, hw_cycles=hw_on, hw_stall_cycles=st_on,
        mmio_cycles=ring_on.get("mmio_cycles"),
        tile_dispatches=int(ring_on.get("tile_dispatches", 0)),
        sys_clk_freq=sys_clk_freq,
    )
    sh_off = decompose_job_cycle_shares(
        e2e_cycles=e2e_off, hw_cycles=hw_off, hw_stall_cycles=st_off,
        mmio_cycles=ring_off.get("mmio_cycles"),
        tile_dispatches=int(ring_off.get("tile_dispatches", 0)),
        sys_clk_freq=sys_clk_freq,
    )
    rf_on = compute_analytical_roofline(
        hw_cfg,
        logical_ops  = int(ring_on.get("logical_ops_per_inf", 0)),
        padded_ops   = int(ring_on.get("padded_ops_per_inf", 0)),
        has_w4_macs  = int(ring_on.get("logical_w4_macs_per_inf", 0)) > 0,
        e2e_cycles   = e2e_on,
        hw_cycles    = hw_on,
        sys_clk_freq = sys_clk_freq,
    )

    return {
        "workload":               name,
        "ring_on_e2e_cycles":     round(e2e_on, 1),
        "ring_off_e2e_cycles":    round(e2e_off, 1),
        "e2e_speedup_x":          round(e2e_off / max(e2e_on, 1.0), 3) if e2e_on > 0 else 1.0,
        "ring_on_mmio_pct":       sh_on["mmio_pct_of_e2e"],
        "ring_off_mmio_pct":      sh_off["mmio_pct_of_e2e"],
        "ring_on_mmio_per_tile":  sh_on["mmio_cycles_per_tile"],
        "ring_off_mmio_per_tile": sh_off["mmio_cycles_per_tile"],
        "ring_on_e2e_gops":       rf_on["e2e_logical_gops"],
        "ring_on_hw_gops":        rf_on["hw_padded_gops"],
    }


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
    "build_onnx_architecture_suite",
    "build_exp_a_operator_microbench_suite",
    "build_exp_b_lowbit_scaling_suite",
    "build_exp_c_ablation_suite",
    "build_cmd_ring_ab_workloads",
    "make_cmd_ring_ab_job_specs",
    "summarize_cmd_ring_ab_pair",
    "summarize_workload_static_profile",
    "classify_post_opt_roofline",
    "compute_ddr_bandwidth_metrics",
    "fit_linear_ktile_model",
    "theoretical_tile_fsm_breakdown",
]
