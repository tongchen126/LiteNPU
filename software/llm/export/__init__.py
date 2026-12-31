#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteNPU LLM exporter contracts, shared helpers, and strictly lazy registry.

Importing this package NEVER eagerly imports `hf_exporter`, `onnx_exporter`,
`onnxruntime`, `onnxruntime_genai`, or `fastapi`.
"""

from __future__ import annotations

from litenpu.software.llm.export.base import (
    BaseLlmExporter,
    ExporterSpec,
    LlmExportOptions,
    attach_optional_manifest_fields,
    build_hw_geometry_dict,
    copy_bundle_metadata_files,
    emit_llm_ep_context_model,
    emit_llm_ep_context_node,
    emit_portable_genai_config,
    write_llm_manifest,
)
from litenpu.software.llm.export.registry import (
    create_exporter,
    get_exporter_class,
    get_exporter_spec,
    list_exporters,
    register_exporter,
    unregister_exporter,
)

__all__ = [
    "BaseLlmExporter",
    "ExporterSpec",
    "LlmExportOptions",
    "attach_optional_manifest_fields",
    "build_hw_geometry_dict",
    "copy_bundle_metadata_files",
    "create_exporter",
    "emit_llm_ep_context_model",
    "emit_llm_ep_context_node",
    "emit_portable_genai_config",
    "get_exporter_class",
    "get_exporter_spec",
    "list_exporters",
    "register_exporter",
    "unregister_exporter",
    "write_llm_manifest",
]
