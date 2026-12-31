#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Engine-neutral common leaves for `litenpu.software.llm`.

Import discipline:
  * Pure-stdlib leaf submodules (`streaming`, `telemetry`) may be imported
    without pulling `numpy`, `onnx`, `onnxruntime`, `onnxruntime_genai`,
    `cv2`, `fastapi`, or `uvicorn`.
  * Heavier submodules (`tokenizer`, `sampling`, `quant_compile`) are resolved
    lazily via PEP 562 `__getattr__` so lightweight callers pay zero import cost.
"""

from __future__ import annotations

import importlib
from typing import Any

from . import streaming, telemetry

_LAZY_SUBMODULES = frozenset({"tokenizer", "sampling", "quant_compile"})

__all__ = [
    "quant_compile",
    "sampling",
    "streaming",
    "telemetry",
    "tokenizer",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_SUBMODULES)
