#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Userspace W4A8 LLM export, ONNX rewriter, inference runners, and multi-turn chat demos.

Lightweight package root using PEP 562 lazy attribute resolution so importing
`litenpu.software.llm` never eagerly pulls `numpy`, `onnx`, `onnxruntime`,
`onnxruntime_genai`, `cv2`, `fastapi`, or `uvicorn`.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_SUBPACKAGES = frozenset({"common", "model", "backend", "frontend", "export"})

__all__ = [
    "backend",
    "common",
    "export",
    "frontend",
    "model",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBPACKAGES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_SUBPACKAGES)
