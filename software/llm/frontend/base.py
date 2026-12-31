#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Lightweight frontend contracts for `software/llm/frontend/`.

Pure stdlib module:
  * ZERO imports of `fastapi`, `uvicorn`, `onnxruntime`, `onnxruntime_genai`,
    `cv2`, `numpy`, `onnx`, `targets/`, or legacy flat `software/llm/*.py`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import argparse
from dataclasses import dataclass


class BaseLlmFrontend(ABC):
    """Abstract base class for pluggable LiteNPU LLM frontends (CLI, OpenAI server, etc.)."""

    name: str = "base"
    description: str = ""

    @classmethod
    def build_arg_parser(cls) -> argparse.ArgumentParser:
        """Build an argument parser for this frontend."""
        return argparse.ArgumentParser(description=cls.description or None)

    @abstractmethod
    def run(self, args: argparse.Namespace) -> int:
        """Execute this frontend with parsed CLI arguments and return a process exit code."""


@dataclass(frozen=True)
class FrontendSpec:
    """Lazy metadata descriptor for a registered LLM frontend."""

    name: str
    module_path: str
    frontend_cls_name: str
    description: str = ""
    frontend_cls: type[BaseLlmFrontend] | None = None


__all__ = [
    "BaseLlmFrontend",
    "FrontendSpec",
]
