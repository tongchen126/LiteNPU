#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Thin CLI launcher for interactive chat & single-turn prompts via ``llama.cpp`` on LiteNPU.

Supports both direct script execution and module execution without ``PYTHONPATH``:
    python3 software/llamacpp/chat.py -m model.gguf -p "Hello" --dry-run
    python3 -m litenpu.software.llamacpp.chat -m model.gguf -p "Hello" --dry-run
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Mapping, Sequence

if __package__ in (None, ""):
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    import launcher as _launcher
else:
    from . import launcher as _launcher


_CHAT_EPILOG = r"""Examples:
  # Single-card dense or MoE (auto-detects MoE from GGUF header)
  python3 software/llamacpp/chat.py -m path/to/model.gguf -p "Explain FPGAs briefly."

  # Force single-card MoE dynamic slab cache with additive scheduling + stats
  python3 software/llamacpp/chat.py -m path/to/moe.gguf --moe-mode cache \
      --moe-sched-mode additive --moe-stats -p "Hello"

  # Multi-card layer split across two NPUs (dry-run inspection)
  python3 software/llamacpp/chat.py -m path/to/moe.gguf --uri npu://0,npu://1 \
      --multi-npu layer --dry-run

  # Forward extra upstream llama.cpp arguments after `--`
  python3 software/llamacpp/chat.py -m path/to/model.gguf -p "Hi" -- --seed 42 --flash-attn on
"""


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``software/llamacpp/chat.py``."""
    parser = argparse.ArgumentParser(
        prog="litenpu-llamacpp-chat",
        description=(
            "Thin pure-stdlib launcher for upstream llama-cli / llama-completion "
            "backed by libggml-litenpu.so."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_CHAT_EPILOG,
    )
    _launcher.add_common_args(parser, default_ctx_size=None)

    gen = parser.add_argument_group("Prompt & sampling")
    gen.add_argument(
        "-p",
        "--prompt",
        default=None,
        help="Single-turn prompt (runs with -st / single-turn when set; omit for interactive).",
    )
    gen.add_argument(
        "--system",
        default=None,
        help="System prompt passed via -sys to llama.cpp.",
    )
    gen.add_argument(
        "-n",
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum number of tokens to predict (-n).",
    )
    gen.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (--temp).",
    )
    gen.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Nucleus sampling top-p (--top-p).",
    )
    gen.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Top-k sampling (--top-k).",
    )
    gen.add_argument(
        "--binary",
        choices=("auto", "llama-cli", "llama-completion"),
        default="auto",
        help=(
            "Upstream binary selection: auto (prefers llama-cli, falls back to "
            "llama-completion), llama-cli, or llama-completion."
        ),
    )
    return parser


def build_chat_launch_plan(
    argv: Sequence[str] | None = None,
    *,
    base_env: Mapping[str, str] | None = None,
) -> tuple[argparse.Namespace, _launcher.LaunchPlan]:
    """Parse CLI arguments and assemble the ``LaunchPlan`` for chat/prompt execution."""
    parser = build_arg_parser()
    launcher_argv, passthrough = _launcher.split_passthrough_args(argv, parser=parser)
    args = parser.parse_args(launcher_argv)

    tool_args: list[str] = []
    if args.system is not None:
        tool_args.extend(["-sys", str(args.system)])
    if args.max_tokens is not None:
        tool_args.extend(["-n", str(args.max_tokens)])
    if args.temperature is not None:
        tool_args.extend(["--temp", str(args.temperature)])
    if args.top_p is not None:
        tool_args.extend(["--top-p", str(args.top_p)])
    if args.top_k is not None:
        tool_args.extend(["--top-k", str(args.top_k)])
    if args.prompt is not None:
        tool_args.extend(["-p", str(args.prompt), "-st"])

    if args.binary == "auto":
        primary_bin = "llama-cli"
        fallback_bins: tuple[str, ...] = ("llama-completion",)
    else:
        primary_bin = str(args.binary)
        fallback_bins = ()

    extra_args = list(args.extra_arg or []) + passthrough
    plan = _launcher.build_launch_plan(
        binary_name=primary_bin,
        fallback_binaries=fallback_bins,
        model_path=args.model,
        uri=args.uri,
        ngl=args.ngl,
        fit=args.fit,
        kv_offload=args.kv_offload,
        ctx_size=args.ctx_size,
        threads=args.threads,
        moe_mode=args.moe_mode,
        moe_sched_mode=args.moe_sched_mode,
        moe_npu_cap=args.moe_npu_cap,
        moe_vram_budget_mb=args.moe_vram_budget_mb,
        moe_bg_promote=args.moe_bg_promote,
        moe_promote_interval=args.moe_promote_interval,
        moe_cpu_threads=args.moe_cpu_threads,
        moe_stats=args.moe_stats,
        offload_lm_head=args.offload_lm_head,
        multi_npu=args.multi_npu,
        tensor_split=args.tensor_split,
        num_layers=args.num_layers,
        llama_cpp_dir=args.llama_cpp_dir,
        plugin_dir=args.plugin_dir,
        driver_dir=args.driver_dir,
        tool_args=tool_args,
        extra_args=extra_args,
        base_env=base_env,
    )
    return args, plan


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``software/llamacpp/chat.py``."""
    try:
        args, plan = build_chat_launch_plan(argv)
    except ValueError as exc:
        print(f"[litenpu-llamacpp-chat] Error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(_launcher.format_launch_plan(plan))
        return 0

    return _launcher.run_launch_plan(plan)


if __name__ == "__main__":
    raise SystemExit(main())
