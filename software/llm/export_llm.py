#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unified CLI entrypoint for exporting LLMs to LiteNPU W4A8 + ONNX Runtime bundles.

Thin launcher delegating directly to `litenpu.software.llm.export.cli.main`.
Supports running directly from the repository root without `PYTHONPATH`:
    python3 software/llm/export_llm.py --from-onnx onnx-community/Qwen3.5-0.8B-ONNX ...
    python3 software/llm/export_llm.py --from-hf Qwen/Qwen3.5-0.8B ...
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

from litenpu.software.llm.export.cli import (
    _parse_args,
    build_export_arg_parser,
    main,
)

__all__ = [
    "_parse_args",
    "build_export_arg_parser",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
