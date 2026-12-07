#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Operator microbenchmarks, W4A8 scaling, CommandRing A/B & HWFeature ablation (`litexnn.bench.bottlenecks`)."""

from litexnn.bench.bottlenecks.suites import (
    BenchWorkload,
    OperatorBenchPair,
    build_cmd_ring_ab_workloads,
    build_conv_and_cpu_micro_suite,
    build_exp_a_operator_microbench_suite,
    build_exp_b_lowbit_scaling_suite,
    build_exp_c_ablation_suite,
    build_onnx_architecture_suite,
    build_tile_gemm_micro_suite,
    make_cmd_ring_ab_job_specs,
    summarize_cmd_ring_ab_pair,
    summarize_workload_static_profile,
)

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
]
