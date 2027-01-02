#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""CLI entrypoint for ``bench/llamacpp_llm``: LiteNPU ``llama.cpp`` benchmark suite.

Supports both direct script execution and module execution without ``PYTHONPATH``:
    python3 bench/llamacpp_llm/cli.py --model path/to/model.gguf --dry-run
    python3 -m litenpu.bench.llamacpp_llm.cli --model path/to/model.gguf --dry-run
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
from typing import Sequence

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from software.llamacpp import launcher as _launcher  # noqa: E402

if __package__ in (None, ""):
    _spec = importlib.util.spec_from_file_location(
        "_litenpu_llamacpp_bench",
        _THIS_DIR / "bench.py",
    )
    assert _spec is not None and _spec.loader is not None
    _bench = importlib.util.module_from_spec(_spec)
    sys.modules["_litenpu_llamacpp_bench"] = _bench
    _spec.loader.exec_module(_bench)
else:
    from . import bench as _bench  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bench_llamacpp_llm",
        description=(
            "Pure-stdlib LiteNPU llama.cpp benchmark suite: native llama-bench "
            "(Dense, MoE cache, MoE ablation, CPU baseline), HTTP/SSE 512p+64 "
            "reference, and multi-user concurrency (M > 1) with live NPU telemetry."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    src = p.add_argument_group("Models & target endpoint")
    src.add_argument(
        "-m",
        "--model",
        type=Path,
        action="append",
        default=[],
        help="Path to a GGUF model file (repeatable for multi-model sweeps).",
    )
    src.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Directory scanned recursively for *.gguf model files.",
    )
    src.add_argument(
        "--endpoint",
        type=str,
        default=None,
        help=(
            "Attach to an already-running OpenAI-compatible endpoint (e.g. "
            "http://127.0.0.1:8000/v1) for reference/concurrency suites."
        ),
    )
    src.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Optional Bearer API key for the OpenAI server.",
    )
    src.add_argument(
        "--uri",
        type=str,
        default=None,
        help=(
            "LiteNPU device URI or comma-separated list (e.g. npu://0, npu://0,npu://1, "
            "mock://2). Defaults to $LITENPU_HW_URI / auto-discovery."
        ),
    )

    suite = p.add_argument_group("Suites & llama-bench parameters")
    suite.add_argument(
        "--suites",
        default="all",
        help=(
            "Comma-separated suites to run: "
            + ",".join(_bench.DEFAULT_SUITES)
            + " or 'all' (default: all)."
        ),
    )
    suite.add_argument(
        "-p",
        "--prompt-tokens",
        type=int,
        default=_bench.DEFAULT_PROMPT_TOKENS,
        help=f"llama-bench prompt tokens (-p; default: {_bench.DEFAULT_PROMPT_TOKENS}).",
    )
    suite.add_argument(
        "-n",
        "--gen-tokens",
        type=int,
        default=_bench.DEFAULT_GEN_TOKENS,
        help=f"llama-bench generated tokens (-n; default: {_bench.DEFAULT_GEN_TOKENS}).",
    )
    suite.add_argument(
        "-r",
        "--repetitions",
        type=int,
        default=_bench.DEFAULT_REPETITIONS,
        help=f"llama-bench repetitions (-r; default: {_bench.DEFAULT_REPETITIONS}).",
    )
    suite.add_argument(
        "-t",
        "--threads",
        type=int,
        default=None,
        help="CPU threads passed to -t for llama-bench and serve.py.",
    )
    suite.add_argument(
        "-ngl",
        "--ngl",
        "--n-gpu-layers",
        dest="ngl",
        default=None,
        help="Number of layers offloaded to LiteNPU (default: 99 unless --fit-target is set).",
    )
    suite.add_argument(
        "--fit-target",
        type=int,
        default=None,
        help="VRAM margin in MiB passed to llama-bench -fitt / llama-server --fit-target.",
    )
    suite.add_argument(
        "--kv-offload",
        action="store_true",
        default=False,
        help="Allow KV cache offload to NPU VRAM (passes -nkvo 0 instead of -nkvo 1).",
    )
    suite.add_argument(
        "--include-cpu-baseline",
        action="store_true",
        default=False,
        help="Also run a pure CPU llama-bench baseline (-ngl 0) for each model.",
    )
    suite.add_argument(
        "--extra-bench-arg",
        action="append",
        default=[],
        help="Extra verbatim argument passed to llama-bench (repeatable).",
    )

    moe = p.add_argument_group("MoE & multi-NPU placement")
    moe.add_argument(
        "--moe-mode",
        choices=_bench.MOE_MODES,
        default="auto",
        help=(
            "MoE placement policy: auto, cache, cpu-moe, none, or ablation "
            "(ablation runs cpu-moe + cache:additive + cache:npu_first on MoE models)."
        ),
    )
    moe.add_argument(
        "--moe-sched-mode",
        choices=("auto", "additive", "npu_first"),
        default=None,
        help="Optional LITENPU_MOE_SCHED_MODE override.",
    )
    moe.add_argument(
        "--moe-npu-cap",
        type=int,
        default=None,
        help="Optional LITENPU_MOE_NPU_CAP override.",
    )
    moe.add_argument(
        "--moe-vram-budget-mb",
        type=int,
        default=None,
        help="Optional LITENPU_MOE_VRAM_BUDGET_MB override (MiB).",
    )
    moe.add_argument(
        "--moe-bg-promote",
        choices=("0", "1"),
        default=None,
        help="Optional LITENPU_MOE_BG_PROMOTE override.",
    )
    moe.add_argument(
        "--moe-promote-interval",
        type=int,
        default=None,
        help="Optional LITENPU_MOE_PROMOTE_INTERVAL override.",
    )
    moe.add_argument(
        "--moe-cpu-threads",
        type=int,
        default=None,
        help="Optional LITENPU_MOE_CPU_THREADS override.",
    )
    moe.add_argument(
        "--offload-lm-head",
        action="store_true",
        default=False,
        help="Set LITENPU_GGML_OFFLOAD_LM_HEAD=1.",
    )
    moe.add_argument(
        "--multi-npu",
        choices=("auto", "layer", "off"),
        default="auto",
        help="Multi-card layer split mode (default: auto).",
    )
    moe.add_argument(
        "--tensor-split",
        default=None,
        help="Explicit split weights (default: dynamic VRAM ratio).",
    )
    moe.add_argument(
        "--num-layers",
        type=int,
        default=None,
        help="Override block_count when GGUF file is absent during --dry-run.",
    )

    http_g = p.add_argument_group("HTTP/SSE reference & concurrency")
    http_g.add_argument(
        "-c",
        "--ctx-size",
        type=int,
        default=_bench.DEFAULT_SERVER_CTX_SIZE,
        help=f"Minimum llama-server context window (default: {_bench.DEFAULT_SERVER_CTX_SIZE}).",
    )
    http_g.add_argument(
        "--reference-prompt-tokens",
        type=int,
        default=_bench.DEFAULT_REFERENCE_PROMPT_TOKENS,
        help=f"Target prompt tokens for reference suite (default: {_bench.DEFAULT_REFERENCE_PROMPT_TOKENS}).",
    )
    http_g.add_argument(
        "--reference-max-tokens",
        type=int,
        default=_bench.DEFAULT_REFERENCE_MAX_TOKENS,
        help=f"Decode tokens for reference suite (default: {_bench.DEFAULT_REFERENCE_MAX_TOKENS}).",
    )
    http_g.add_argument(
        "--concurrency",
        default=",".join(str(x) for x in _bench.DEFAULT_CONCURRENCY),
        help="Comma-separated concurrency levels (default: 1,2,4,8; e.g. 1,2,4,8,16).",
    )
    http_g.add_argument(
        "--concurrency-max-tokens",
        type=int,
        default=_bench.DEFAULT_CONCURRENCY_MAX_TOKENS,
        help=f"Completion tokens per concurrent request (default: {_bench.DEFAULT_CONCURRENCY_MAX_TOKENS}).",
    )
    http_g.add_argument(
        "--server-start-timeout",
        type=float,
        default=180.0,
        help="Seconds to wait for managed serve.py /health readiness (default: 180).",
    )
    http_g.add_argument(
        "--request-timeout",
        type=float,
        default=600.0,
        help="Per-request HTTP timeout in seconds (default: 600).",
    )
    http_g.add_argument(
        "--extra-server-arg",
        action="append",
        default=[],
        help="Extra verbatim argument passed through serve.py to llama-server (repeatable).",
    )

    out_g = p.add_argument_group("Discovery, telemetry & outputs")
    out_g.add_argument(
        "--llama-cpp-dir",
        default=None,
        help="Path to llama.cpp checkout (default: $LLAMA_CPP_DIR or <build_dir>/llama.cpp).",
    )
    out_g.add_argument(
        "--plugin-dir",
        default=None,
        help="Directory containing libggml-litenpu.so (default: $LITENPU_GGML_PLUGIN_DIR or auto).",
    )
    out_g.add_argument(
        "--driver-dir",
        default=None,
        help="Directory containing liblitenpu.so (default: $LITENPU_DRIVER_DIR or auto).",
    )
    out_g.add_argument(
        "--npu-hz",
        type=float,
        default=None,
        help="Optional NPU clock override in Hz for duty-cycle calculation (defaults to hw_info / $LITENPU_NPU_HZ).",
    )
    out_g.add_argument(
        "--out-dir",
        type=Path,
        default=_launcher.get_build_dir() / "llamacpp_benchmark",
        help="Output directory for JSON/Markdown summaries and logs (default: $LITENPU_BUILD_DIR/llamacpp_benchmark).",
    )
    out_g.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional explicit summary JSON output path.",
    )
    out_g.add_argument(
        "--out-md",
        type=Path,
        default=None,
        help="Optional explicit summary Markdown output path.",
    )
    out_g.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print planned models, GGUF metadata, and commands without touching FPGA hardware.",
    )
    out_g.add_argument(
        "--fail-fast",
        action="store_true",
        default=False,
        help="Abort on the first model error instead of recording it and continuing.",
    )
    return p


def _config_from_args(args: argparse.Namespace) -> _bench.BenchConfig:
    concurrency_levels = _bench.parse_int_csv(args.concurrency, min_value=1)
    return _bench.BenchConfig(
        uri=args.uri,
        prompt_tokens=args.prompt_tokens,
        gen_tokens=args.gen_tokens,
        repetitions=args.repetitions,
        threads=args.threads,
        ngl=args.ngl,
        fit_target=args.fit_target,
        kv_offload=args.kv_offload,
        moe_mode=args.moe_mode,
        moe_sched_mode=args.moe_sched_mode,
        moe_npu_cap=args.moe_npu_cap,
        moe_vram_budget_mb=args.moe_vram_budget_mb,
        moe_bg_promote=args.moe_bg_promote,
        moe_promote_interval=args.moe_promote_interval,
        moe_cpu_threads=args.moe_cpu_threads,
        offload_lm_head=args.offload_lm_head,
        multi_npu=args.multi_npu,
        tensor_split=args.tensor_split,
        num_layers=args.num_layers,
        include_cpu_baseline=args.include_cpu_baseline,
        ctx_size=args.ctx_size,
        concurrency_levels=concurrency_levels,
        concurrency_max_tokens=args.concurrency_max_tokens,
        reference_prompt_tokens=args.reference_prompt_tokens,
        reference_max_tokens=args.reference_max_tokens,
        api_key=args.api_key,
        llama_cpp_dir=args.llama_cpp_dir,
        plugin_dir=args.plugin_dir,
        driver_dir=args.driver_dir,
        npu_hz=args.npu_hz,
        server_start_timeout_s=args.server_start_timeout,
        request_timeout_s=args.request_timeout,
        extra_bench_args=tuple(args.extra_bench_arg or ()),
        extra_server_args=tuple(args.extra_server_arg or ()),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        suites = _bench.parse_suites(args.suites)
        cfg = _config_from_args(args)
        model_paths = _bench.resolve_model_paths(args.model, args.models_dir)
    except (_bench.LlamaCppBenchError, ValueError) as exc:
        print(f"[bench_llamacpp_llm] error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        if not model_paths and not args.endpoint:
            print(
                "[bench_llamacpp_llm] error: Provide --model, --models-dir, or --endpoint.",
                file=sys.stderr,
            )
            return 2
        if args.endpoint and not model_paths:
            print("[LiteNPU llama.cpp Benchmark Dry-Run Plan]")
            print(f"  suites   : {', '.join(suites)}")
            print(f"  endpoint : {args.endpoint}")
            return 0
        try:
            plans = _bench.build_model_plans(
                model_paths,
                cfg,
                suites=suites,
                probe_hw=False,
            )
        except (_bench.LlamaCppBenchError, ValueError) as exc:
            print(f"[bench_llamacpp_llm] error: {exc}", file=sys.stderr)
            return 2
        print(_bench.format_dry_run_plan(plans))
        return 0

    try:
        summary, errors = _bench.run_benchmarks(
            models=model_paths,
            endpoint=args.endpoint,
            suites=suites,
            cfg=cfg,
            out_dir=args.out_dir,
            out_json=args.out_json,
            out_md=args.out_md,
            allow_error=not args.fail_fast,
        )
    except (_bench.LlamaCppBenchError, ValueError) as exc:
        print(f"[bench_llamacpp_llm] error: {exc}", file=sys.stderr)
        return 2

    if summary.get("results"):
        print(_bench.format_benchmark_markdown(summary))
    out_root = Path(args.out_dir)
    print(
        f"[bench_llamacpp_llm] results={len(summary.get('results') or [])} "
        f"errors={len(errors)}"
    )
    print(f"[bench_llamacpp_llm] JSON summary: {out_root / 'llamacpp_bench_summary.json'}")
    print(f"[bench_llamacpp_llm] MD summary:   {out_root / 'llamacpp_bench_summary.md'}")
    for err in errors:
        print(
            f"[bench_llamacpp_llm] ERROR {err.get('model')}: {err.get('error')}",
            file=sys.stderr,
        )
    if errors:
        return 1
    return 0 if summary.get("results") else 1


if __name__ == "__main__":
    raise SystemExit(main())
