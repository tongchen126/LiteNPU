#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""LiteXNN hardware verification, serial output analysis, and performance benchmark runners."""

from litexnn.bench.profiler import (
    classify_post_opt_roofline,
    compute_ddr_bandwidth_metrics,
    fit_linear_ktile_model,
    parse_detailed_profile_log,
    theoretical_tile_fsm_breakdown,
)
from litexnn.bench.workloads import (
    BenchWorkload,
    assemble_custom_pkg,
    build_conv2d_microbench,
    build_conv_and_cpu_micro_suite,
    build_cpu_op_microbench,
    build_exp_a_operator_microbench_suite,
    build_exp_b_lowbit_scaling_suite,
    build_exp_c_ablation_suite,
    build_gemm_microbench,
    build_onnx_architecture_suite,
    build_tile_gemm_micro_suite,
)

__all__ = [
    "BenchWorkload",
    "assemble_custom_pkg",
    "build_conv2d_microbench",
    "build_conv_and_cpu_micro_suite",
    "build_cpu_op_microbench",
    "build_exp_a_operator_microbench_suite",
    "build_exp_b_lowbit_scaling_suite",
    "build_exp_c_ablation_suite",
    "build_gemm_microbench",
    "build_onnx_architecture_suite",
    "build_tile_gemm_micro_suite",
    "classify_post_opt_roofline",
    "compute_ddr_bandwidth_metrics",
    "fit_linear_ktile_model",
    "parse_detailed_profile_log",
    "theoretical_tile_fsm_breakdown",
]
