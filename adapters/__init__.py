#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Framework adapters for ExecuTorch (`adapters.executorch`) and ONNX Runtime (`adapters.onnxruntime`)."""

from __future__ import annotations

from typing import Any

LITENPU_CUSTOM_OP_DOMAIN = "com.litenpu"
LITENPU_CUSTOM_OP_NAME = "LiteNPUSubgraph"

__all__ = [
    "LITENPU_CUSTOM_OP_DOMAIN",
    "LITENPU_CUSTOM_OP_NAME",
    "can_partition_onnx_node",
    "compile_subgraph_to_delegate_blob",
    "partition_onnx_for_litenpu",
    "unpack_delegate_blob",
]

_ET_EXPORTS = frozenset({
    "can_partition_onnx_node",
    "compile_subgraph_to_delegate_blob",
    "unpack_delegate_blob",
})


def __getattr__(name: str) -> Any:
    if name == "partition_onnx_for_litenpu":
        try:
            from litenpu.adapters.onnxruntime.ep_partitioner import (
                partition_onnx_for_litenpu,
            )
        except ImportError:
            from adapters.onnxruntime.ep_partitioner import (
                partition_onnx_for_litenpu,
            )
        return partition_onnx_for_litenpu
    if name in _ET_EXPORTS:
        try:
            from litenpu.adapters.executorch import aot_partitioner as _et
        except ImportError:
            from adapters.executorch import aot_partitioner as _et
        return getattr(_et, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
