#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unified CLI entrypoint for LiteNPU LLM single-turn inference and multi-turn chat.

Thin launcher delegating directly to `litenpu.software.llm.frontend.cli.main`.
Supports running directly from the repository root without `PYTHONPATH`:
    python3 software/llm/chat_llm.py --backend ort --bundle-dir <dir> --prompt "..."
    python3 software/llm/chat_llm.py --backend genai --bundle-dir <dir> --chat
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

_LLM_DIR = Path(__file__).resolve().parent
_LITENPU_ROOT = _LLM_DIR.parents[1]
if str(_LITENPU_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_LITENPU_ROOT.parent))
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu",
        str(_LITENPU_ROOT / "__init__.py"),
        submodule_search_locations=[str(_LITENPU_ROOT)],
    )
    if _spec is not None and _spec.loader is not None:
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules["litenpu"] = _mod
        _spec.loader.exec_module(_mod)

from litenpu.software.llm.frontend.cli import (
    CliLlmFrontend,
    build_unified_arg_parser,
    main,
    resolve_cli_mode,
    run_chat_cli,
)

build_arg_parser = build_unified_arg_parser

__all__ = [
    "CliLlmFrontend",
    "build_arg_parser",
    "build_unified_arg_parser",
    "main",
    "resolve_cli_mode",
    "run_chat_cli",
]

if __name__ == "__main__":
    raise SystemExit(main())
