#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""CLI entrypoint for `litenpu.bench.onnx_llm`: generalized LiteNPU LLM benchmark."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys

_LITENPU_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_LITENPU_ROOT) not in sys.path:
    sys.path.insert(0, str(_LITENPU_ROOT))
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu",
        _LITENPU_ROOT / "__init__.py",
        submodule_search_locations=[str(_LITENPU_ROOT)],
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["litenpu"] = _mod
    _spec.loader.exec_module(_mod)

from litenpu.bench.onnx_llm.bench import (
    DEFAULT_CONCURRENCY,
    DEFAULT_DECODE_MAX_TOKENS,
    DEFAULT_PREFILL_TARGETS,
    DEFAULT_SUITES,
    DEFAULT_STREAM_CASES,
    LLMBenchError,
    ServerConfig,
    format_llm_benchmark_markdown,
    parse_targets_csv,
    run_llm_benchmarks,
)
from litenpu.common import get_build_dir


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bench_onnx_llm",
        description=(
            "Generalized LiteNPU LLM benchmark: prefill, decode, streaming TTFT, "
            "concurrency, and openTPU-style 512p/64t reference throughput over the "
            "OpenAI-compatible HTTP/SSE server."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--bundle-dir",
        type=Path,
        action="append",
        required=False,
        help="Compiled LiteNPU LLM bundle directory (repeatable for multi-model runs).",
    )
    p.add_argument(
        "--endpoint",
        type=str,
        default=None,
        help=(
            "Benchmark an already-running OpenAI-compatible endpoint (e.g. "
            "http://127.0.0.1:8000/v1) instead of spawning managed servers."
        ),
    )
    p.add_argument(
        "--api",
        choices=("chat", "completions"),
        default="chat",
        help="OpenAI endpoint kind: chat (/v1/chat/completions) or completions (default: chat).",
    )
    p.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Optional Bearer API key for the HTTP server.",
    )
    p.add_argument(
        "--backend",
        choices=("ort", "genai"),
        default="ort",
        help="Managed-server LLM backend (default: ort).",
    )
    p.add_argument(
        "--plugin",
        type=Path,
        default=None,
        help="Path to liblitenpu_ort.so (default: <hw-dir>/liblitenpu_ort.so when present).",
    )
    p.add_argument(
        "--ep",
        choices=("custom_op", "plugin_ep"),
        default="custom_op",
        help="ORT execution provider mode for managed servers (default: custom_op).",
    )
    p.add_argument("--ep-plugin", type=Path, default=None, help="Path to liblitenpu_ort_ep.so.")
    p.add_argument("--engine-mask", type=str, default=None, help="Optional EP engine mask.")
    p.add_argument("--fallback-policy", type=str, default=None, help="Optional EP fallback policy.")
    p.add_argument(
        "--uri",
        type=str,
        default="npu://",
        help="LiteNPU device URI for managed servers (default: npu://).",
    )
    p.add_argument(
        "--hw-dir",
        type=Path,
        default=None,
        help="Hardware build directory (csr.csv / hw_manifest.json) for managed servers.",
    )
    p.add_argument("--template", type=str, default=None, help="Optional model adapter template override.")
    p.add_argument(
        "--max-kv-slots",
        type=int,
        default=0,
        help=(
            "Server host-RAM KV slots for prefix reuse (0 disables for clean fresh-prefill "
            "measurements; default: 0)."
        ),
    )
    p.add_argument(
        "--max-kv-ram-mib",
        type=float,
        default=0.0,
        help="Server host-RAM KV cache cap in MiB (0 = unlimited; default: 0).",
    )
    p.add_argument(
        "--max-context-len",
        type=int,
        default=2048,
        help="Server max context length (default: 2048).",
    )
    p.add_argument("--ort-threads", type=int, default=None, help="Server ORT intra-op thread cap.")
    p.add_argument(
        "--inter-op-threads", type=int, default=None, help="Server ORT inter-op thread cap."
    )
    p.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Optional explicit OpenAI model id passed to managed servers.",
    )
    p.add_argument(
        "--extra-server-arg",
        action="append",
        default=[],
        help="Extra argument forwarded to serve_llm.py (repeatable).",
    )
    p.add_argument(
        "--server-start-timeout",
        type=float,
        default=180.0,
        help="Seconds to wait for managed server /health readiness (default: 180).",
    )
    p.add_argument(
        "--suites",
        default=",".join(DEFAULT_SUITES),
        help=(
            "Comma-separated suites to run: "
            + ",".join(DEFAULT_SUITES)
            + " or 'all' (default: all)."
        ),
    )
    p.add_argument(
        "--prefill-targets",
        default=",".join(str(x) for x in DEFAULT_PREFILL_TARGETS),
        help="Comma-separated target prompt token lengths for prefill fit.",
    )
    p.add_argument(
        "--decode-max-tokens",
        default=",".join(str(x) for x in DEFAULT_DECODE_MAX_TOKENS),
        help="Comma-separated completion lengths for decode fit.",
    )
    p.add_argument(
        "--concurrency",
        default=",".join(str(x) for x in DEFAULT_CONCURRENCY),
        help="Comma-separated concurrent request counts.",
    )
    p.add_argument(
        "--concurrency-max-tokens",
        type=int,
        default=48,
        help="Completion tokens per concurrent request (default: 48).",
    )
    p.add_argument(
        "--reference-prompt-tokens",
        type=int,
        default=512,
        help="Prompt length target for the openTPU-style reference suite (default: 512).",
    )
    p.add_argument(
        "--reference-max-tokens",
        type=int,
        default=64,
        help="Decode completion length for the openTPU-style reference suite (default: 64).",
    )
    p.add_argument(
        "--request-timeout",
        type=float,
        default=600.0,
        help="Per-request HTTP timeout in seconds (default: 600).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=get_build_dir("llm_benchmark"),
        help="Output directory for per-model JSON, summary JSON/Markdown and server logs.",
    )
    p.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional explicit output JSON path (single report or combined summary).",
    )
    p.add_argument(
        "--out-md",
        type=Path,
        default=None,
        help="Optional explicit output Markdown summary path.",
    )
    p.add_argument(
        "--fail-fast",
        action="store_true",
        default=False,
        help="Abort on the first model error instead of recording it and continuing.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        prefill_targets = parse_targets_csv(args.prefill_targets)
        decode_max_tokens = parse_targets_csv(args.decode_max_tokens)
        concurrency_levels = parse_targets_csv(args.concurrency)
    except (LLMBenchError, ValueError) as exc:
        print(f"[bench_onnx_llm] error: {exc}", file=sys.stderr)
        return 2
    server_cfg = ServerConfig(
        bundle_dir=Path("."),
        backend=args.backend,
        uri=args.uri,
        plugin=args.plugin,
        ep=args.ep,
        ep_plugin=args.ep_plugin,
        engine_mask=args.engine_mask,
        fallback_policy=args.fallback_policy,
        hw_dir=args.hw_dir,
        template=args.template,
        max_kv_slots=args.max_kv_slots,
        max_kv_ram_mib=args.max_kv_ram_mib,
        max_context_len=args.max_context_len,
        ort_threads=args.ort_threads,
        inter_op_threads=args.inter_op_threads,
        api_key=args.api_key,
        model_id=args.model_id,
        extra_args=tuple(args.extra_server_arg or ()),
        start_timeout_s=args.server_start_timeout,
    )
    try:
        reports, errors = run_llm_benchmarks(
            bundle_dirs=args.bundle_dir,
            endpoint=args.endpoint,
            out_dir=args.out_dir,
            out_json=args.out_json,
            out_md=args.out_md,
            suites=[args.suites],
            prefill_targets=prefill_targets,
            decode_max_tokens=decode_max_tokens,
            concurrency_levels=concurrency_levels,
            stream_cases=DEFAULT_STREAM_CASES,
            decode_concurrency_tokens=args.concurrency_max_tokens,
            reference_prompt_tokens=args.reference_prompt_tokens,
            reference_max_tokens=args.reference_max_tokens,
            server_cfg=server_cfg,
            api=args.api,
            api_key=args.api_key,
            request_timeout=args.request_timeout,
            allow_error=not args.fail_fast,
        )
    except (LLMBenchError, ValueError) as exc:
        print(f"[bench_onnx_llm] error: {exc}", file=sys.stderr)
        return 2

    if reports:
        print(format_llm_benchmark_markdown(reports))
    out_root = Path(args.out_dir)
    print(f"[bench_onnx_llm] reports={len(reports)} errors={len(errors)}")
    print(f"[bench_onnx_llm] JSON summary: {out_root / 'llm_bench_summary.json'}")
    print(f"[bench_onnx_llm] MD summary:   {out_root / 'llm_bench_summary.md'}")
    for err in errors:
        print(
            f"[bench_onnx_llm] ERROR {err.get('model')}: {err.get('error')}",
            file=sys.stderr,
        )
    if errors:
        return 1
    return 0 if reports else 1


if __name__ == "__main__":
    raise SystemExit(main())
