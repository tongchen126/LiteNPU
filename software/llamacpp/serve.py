#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Thin CLI launcher for the OpenAI-compatible ``llama-server`` on LiteNPU.

Supports both direct script execution and module execution without ``PYTHONPATH``:
    python3 software/llamacpp/serve.py -m model.gguf --port 8000 --dry-run
    python3 -m litenpu.software.llamacpp.serve -m model.gguf --port 8000 --dry-run
"""

from __future__ import annotations

import argparse
import os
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


_SERVE_EPILOG = r"""Examples:
  # Serve a GGUF model on port 8000 (auto-detects MoE vs dense)
  python3 software/llamacpp/serve.py -m path/to/model.gguf --host 0.0.0.0 --port 8000

  # Serve an MoE model with explicit alias, API key, and additive cache scheduling
  python3 software/llamacpp/serve.py -m path/to/moe.gguf --alias my-moe \
      --api-key secret-token --moe-mode cache --moe-sched-mode additive --dry-run

  # Multi-card layer-split OpenAI server
  python3 software/llamacpp/serve.py -m path/to/moe.gguf --uri npu://0,npu://1 \
      --multi-npu layer -c 8192 -np 2 --dry-run
"""


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``software/llamacpp/serve.py``."""
    parser = argparse.ArgumentParser(
        prog="litenpu-llamacpp-serve",
        description=(
            "Thin pure-stdlib launcher for upstream OpenAI-compatible llama-server "
            "backed by libggml-litenpu.so."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_SERVE_EPILOG,
    )
    _launcher.add_common_args(parser, default_ctx_size=4096)

    srv = parser.add_argument_group("OpenAI server")
    srv.add_argument(
        "--host",
        default="0.0.0.0",
        help="Listen address passed to --host (default: 0.0.0.0).",
    )
    srv.add_argument(
        "--port",
        type=int,
        default=8000,
        help="TCP port passed to --port (default: 8000).",
    )
    srv.add_argument(
        "--alias",
        "--model-id",
        dest="alias",
        default=None,
        help="Model alias/ID exposed by /v1/models (passed to --alias).",
    )
    srv.add_argument(
        "--api-key",
        default=None,
        help="Optional bearer API key passed to --api-key.",
    )
    srv.add_argument(
        "-np",
        "--parallel",
        type=int,
        default=1,
        help="Number of parallel server slots passed to -np (default: 1).",
    )
    srv.add_argument(
        "--jinja",
        action="store_true",
        default=False,
        help="Enable Jinja chat template engine (--jinja).",
    )
    return parser


def build_serve_launch_plan(
    argv: Sequence[str] | None = None,
    *,
    base_env: Mapping[str, str] | None = None,
) -> tuple[argparse.Namespace, _launcher.LaunchPlan]:
    """Parse CLI arguments and assemble the ``LaunchPlan`` for ``llama-server``."""
    parser = build_arg_parser()
    launcher_argv, passthrough = _launcher.split_passthrough_args(argv, parser=parser)
    args = parser.parse_args(launcher_argv)

    tool_args: list[str] = [
        "--host",
        str(args.host),
        "--port",
        str(args.port),
        "-np",
        str(args.parallel),
    ]
    if args.alias:
        tool_args.extend(["--alias", str(args.alias)])
    if args.api_key:
        tool_args.extend(["--api-key", str(args.api_key)])
    if args.jinja:
        tool_args.append("--jinja")

    extra_args = list(args.extra_arg or []) + passthrough
    plan = _launcher.build_launch_plan(
        binary_name="llama-server",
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
    """CLI entrypoint for ``software/llamacpp/serve.py``."""
    try:
        args, plan = build_serve_launch_plan(argv)
    except ValueError as exc:
        print(f"[litenpu-llamacpp-serve] Error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(_launcher.format_launch_plan(plan))
        return 0

    return _launcher.run_launch_plan(plan, exec_replace=(os.name == "posix"))


if __name__ == "__main__":
    raise SystemExit(main())
