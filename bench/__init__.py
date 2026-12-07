#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""LiteXNN hardware verification, serial output analysis, and performance benchmark runners."""

from litexnn.bench.profiler import (
    classify_post_opt_roofline,
    compute_analytical_roofline,
    compute_ddr_bandwidth_metrics,
    decompose_job_cycle_shares,
    fit_linear_ktile_model,
    parse_detailed_profile_log,
    theoretical_tile_fsm_breakdown,
)
from litexnn.bench.bottlenecks import (
    build_cmd_ring_ab_workloads,
    make_cmd_ring_ab_job_specs,
    summarize_cmd_ring_ab_pair,
    summarize_workload_static_profile,
)
from litexnn.bench.models import (
    DEFAULT_BENCH_CACHE_DIR,
    MODEL_ZOO_CATALOG,
    RealModelArtifact,
    build_or_load_real_model,
    compile_real_model_for_hw,
    compute_accuracy_metrics,
    list_zoo_models,
)
from litexnn.bench.runners import (
    BenchHostCSWRunner,
    format_benchmark_markdown,
    run_benchmark_suite,
    write_benchmark_reports,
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
    "DEFAULT_BENCH_CACHE_DIR",
    "MODEL_ZOO_CATALOG",
    "RealModelArtifact",
    "BenchHostCSWRunner",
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
    "build_cmd_ring_ab_workloads",
    "make_cmd_ring_ab_job_specs",
    "summarize_cmd_ring_ab_pair",
    "summarize_workload_static_profile",
    "list_zoo_models",
    "build_or_load_real_model",
    "compile_real_model_for_hw",
    "compute_accuracy_metrics",
    "run_benchmark_suite",
    "format_benchmark_markdown",
    "write_benchmark_reports",
    "classify_post_opt_roofline",
    "compute_analytical_roofline",
    "compute_ddr_bandwidth_metrics",
    "decompose_job_cycle_shares",
    "fit_linear_ktile_model",
    "parse_detailed_profile_log",
    "theoretical_tile_fsm_breakdown",
]
