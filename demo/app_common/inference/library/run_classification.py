#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Direct-executable liblitenpu classification video demo.

Usage:
    python3 demo/app_common/inference/library/run_classification.py \
        --synthetic --max-frames 4
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _entry():
    path = Path(__file__).resolve().parents[1] / "_entry.py"
    spec = importlib.util.spec_from_file_location("_litenpu_inference_entry", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load inference entry helper: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    return _entry().run_vision("library", "classification", argv)


if __name__ == "__main__":
    raise SystemExit(main())
