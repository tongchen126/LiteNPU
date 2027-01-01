#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Generalized LLM benchmark suite for LiteNPU ONNX/LLM bundles (`bench.onnx_llm`).

Measures end-to-end prefill, decode, streaming TTFT, concurrency, and an
openTPU-style 512-token prefill / 64-token decode reference point against the
existing OpenAI-compatible `software/llm/serve_llm.py` server.  Works with any
bundle accepted by the LLM toolchain (`ort` or `genai` backend, `npu://` or
`baremetal://` device URI).
"""

from litenpu.bench.onnx_llm.bench import (
    DEFAULT_CONCURRENCY,
    DEFAULT_DECODE_MAX_TOKENS,
    DEFAULT_PREFILL_TARGETS,
    DEFAULT_SUITES,
    DEFAULT_STREAM_CASES,
    LLMBenchError,
    ServerConfig,
    fit_linear,
    format_llm_benchmark_markdown,
    load_bundle_summary,
    make_prompt,
    parse_targets_csv,
    run_llm_benchmark,
    run_llm_benchmarks,
)

__all__ = [
    "DEFAULT_CONCURRENCY",
    "DEFAULT_DECODE_MAX_TOKENS",
    "DEFAULT_PREFILL_TARGETS",
    "DEFAULT_SUITES",
    "DEFAULT_STREAM_CASES",
    "LLMBenchError",
    "ServerConfig",
    "fit_linear",
    "format_llm_benchmark_markdown",
    "load_bundle_summary",
    "make_prompt",
    "parse_targets_csv",
    "run_llm_benchmark",
    "run_llm_benchmarks",
]
