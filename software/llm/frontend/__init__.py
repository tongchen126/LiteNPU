#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteNPU LLM frontend contracts and strictly lazy frontend registry.

Importing this package NEVER eagerly imports `cli`, `chat_session`,
`openai_server`, `fastapi`, `uvicorn`, `onnxruntime`, or `onnxruntime_genai`.
"""

from __future__ import annotations

from litenpu.software.llm.frontend.base import BaseLlmFrontend, FrontendSpec
from litenpu.software.llm.frontend.registry import (
    create_frontend,
    get_frontend_class,
    get_frontend_spec,
    list_frontends,
    register_frontend,
    unregister_frontend,
)

__all__ = [
    "BaseLlmFrontend",
    "FrontendSpec",
    "create_frontend",
    "get_frontend_class",
    "get_frontend_spec",
    "list_frontends",
    "register_frontend",
    "unregister_frontend",
]
