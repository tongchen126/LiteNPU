#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Thin CLI entrypoint for the LiteNPU OpenAI-compatible LLM HTTP/SSE server."""

from __future__ import annotations

from pathlib import Path
import sys


def _bootstrap_repo_root() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    repo_str = str(repo_root)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def main() -> int:
    _bootstrap_repo_root()
    from litenpu.software.llm.frontend.openai_server import main as _server_main

    return int(_server_main())


if __name__ == "__main__":
    raise SystemExit(main())
