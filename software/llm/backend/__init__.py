#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteNPU LLM execution backend contracts and lazy backend registry.

Importing this package NEVER eagerly imports `onnxruntime`, `onnxruntime_genai`,
`litenpu.software.llm.backend.ort`, or `litenpu.software.llm.backend.genai`.
"""

from __future__ import annotations

from litenpu.software.llm.backend.base import (
    BackendSpec,
    BaseLlmRunner,
    BaseMultiTurnBackend,
    ChatImageRecord,
    OrtExecutionOptions,
    parse_cpu_affinity_spec,
    parse_ort_spin_flag,
)
from litenpu.software.llm.backend.registry import (
    create_multiturn_backend,
    create_runner,
    get_backend_spec,
    get_multiturn_backend_class,
    get_runner_class,
    list_backends,
    register_backend,
    unregister_backend,
)

__all__ = [
    "BackendSpec",
    "BaseLlmRunner",
    "BaseMultiTurnBackend",
    "ChatImageRecord",
    "OrtExecutionOptions",
    "create_multiturn_backend",
    "create_runner",
    "get_backend_spec",
    "get_multiturn_backend_class",
    "get_runner_class",
    "list_backends",
    "parse_cpu_affinity_spec",
    "parse_ort_spin_flag",
    "register_backend",
    "unregister_backend",
]
