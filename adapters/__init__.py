#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Framework adapters for ExecuTorch (`adapters.executorch`) and ONNX Runtime (`adapters.onnxruntime`)."""

try:
    try:
        from litenpu.adapters.executorch.aot_partitioner import (
            can_partition_onnx_node,
            compile_subgraph_to_delegate_blob,
            unpack_delegate_blob,
        )
        from litenpu.adapters.onnxruntime.ep_partitioner import (
            LITENPU_CUSTOM_OP_DOMAIN,
            LITENPU_CUSTOM_OP_NAME,
            partition_onnx_for_litenpu,
        )
    except ImportError:
        from adapters.executorch.aot_partitioner import (
            can_partition_onnx_node,
            compile_subgraph_to_delegate_blob,
            unpack_delegate_blob,
        )
        from adapters.onnxruntime.ep_partitioner import (
            LITENPU_CUSTOM_OP_DOMAIN,
            LITENPU_CUSTOM_OP_NAME,
            partition_onnx_for_litenpu,
        )

    __all__ = [
        "LITENPU_CUSTOM_OP_DOMAIN",
        "LITENPU_CUSTOM_OP_NAME",
        "can_partition_onnx_node",
        "compile_subgraph_to_delegate_blob",
        "partition_onnx_for_litenpu",
        "unpack_delegate_blob",
    ]
except ImportError:
    __all__ = []
