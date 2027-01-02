#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Pure-stdlib benchmark suite for upstream ``llama.cpp`` + ``libggml-litenpu.so``.

Mirrors ``bench/onnx_llm/`` while remaining 100% Python stdlib +
``software/llamacpp/launcher.py`` (zero imports from ``software/llm/``,
``onnxruntime``, ``numpy``, ``fastapi``, or ``uvicorn``).

Suites:
  * ``llama_bench``: Native ``llama-bench -nkvo 1 -o json`` across Dense and MoE
    GGUF models (including MoE ablation and optional CPU baseline) with live
    NPU telemetry and ``LITENPU_MOE_STATS=1`` capture.
  * ``reference``: Managed ``software/llamacpp/serve.py`` (or ``--endpoint``)
    512p+64 HTTP/SSE reference measuring prefill tok/s, TTFT, and stream decode.
  * ``concurrency``: Multi-user concurrent decode (``M > 1``) across configurable
    concurrency levels (default ``1,2,4,8``) with aggregate/per-request throughput,
    latency distribution, and NPU cycle/DMA telemetry.
"""

from .bench import (
    DEFAULT_CONCURRENCY,
    DEFAULT_CONCURRENCY_MAX_TOKENS,
    DEFAULT_GEN_TOKENS,
    DEFAULT_PROMPT_TOKENS,
    DEFAULT_REFERENCE_MAX_TOKENS,
    DEFAULT_REFERENCE_PROMPT_TOKENS,
    DEFAULT_REPETITIONS,
    DEFAULT_SERVER_CTX_SIZE,
    DEFAULT_SUITES,
    LITENPU_HW_INFO_FLAG_CLOCKS_VALID,
    MOE_MODES,
    BenchConfig,
    LlamaBenchRunPlan,
    LlamaCppBenchError,
    LlamaServerClient,
    LitenpuHwInfo,
    NpuTelemetryMonitor,
    build_llama_bench_plan,
    build_model_plans,
    build_serve_command,
    compute_telemetry_delta,
    format_benchmark_markdown,
    format_dry_run_plan,
    make_prompt,
    parse_int_csv,
    parse_llama_bench_json,
    parse_moe_stats_stderr,
    parse_suites,
    resolve_devices,
    resolve_model_paths,
    resolve_regimes_for_model,
    run_benchmarks,
    run_concurrency_suite,
    run_reference_suite,
    summarize_gguf_model,
    summarize_llama_bench_rows,
)

__all__ = [
    "DEFAULT_CONCURRENCY",
    "DEFAULT_CONCURRENCY_MAX_TOKENS",
    "DEFAULT_GEN_TOKENS",
    "DEFAULT_PROMPT_TOKENS",
    "DEFAULT_REFERENCE_MAX_TOKENS",
    "DEFAULT_REFERENCE_PROMPT_TOKENS",
    "DEFAULT_REPETITIONS",
    "DEFAULT_SERVER_CTX_SIZE",
    "DEFAULT_SUITES",
    "LITENPU_HW_INFO_FLAG_CLOCKS_VALID",
    "MOE_MODES",
    "BenchConfig",
    "LlamaBenchRunPlan",
    "LlamaCppBenchError",
    "LlamaServerClient",
    "LitenpuHwInfo",
    "NpuTelemetryMonitor",
    "build_llama_bench_plan",
    "build_model_plans",
    "build_serve_command",
    "compute_telemetry_delta",
    "format_benchmark_markdown",
    "format_dry_run_plan",
    "make_prompt",
    "parse_int_csv",
    "parse_llama_bench_json",
    "parse_moe_stats_stderr",
    "parse_suites",
    "resolve_devices",
    "resolve_model_paths",
    "resolve_regimes_for_model",
    "run_benchmarks",
    "run_concurrency_suite",
    "run_reference_suite",
    "summarize_gguf_model",
    "summarize_llama_bench_rows",
]
