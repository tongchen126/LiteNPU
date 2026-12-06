#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteXNN offline compiler package (Units U1-U3: ONNX QDQ frontend, lowering, packer, golden emulator)."""

from litexnn.compiler.ir import GraphIR, LayerIR, TensorIR, TransposeSubOp
from litexnn.compiler.frontend_onnx import (
    dequantize_output,
    evaluate_graph_ir,
    extract_onnx_graph_ir,
    extract_onnx_qdq_graph,
    quantize_input_nchw_to_nhwc,
    quantize_input_sequence,
)
from litexnn.compiler.lowering import (
    ArenaAllocation,
    LoweredProgram,
    lower_graph_ir,
    pack_depthwise_weights_to_tiles,
    pack_spatial_im2col_weights_to_tiles,
    pack_weights_nhwc_to_tiles,
    unpack_weights_from_tiles,
)
from litexnn.compiler.packer import (
    CompiledPackage,
    build_metadata_dict,
    compile_onnx_to_package,
    compute_layer_ops,
    format_c_header,
    parse_package,
    serialize_package,
)
from litexnn.compiler.emulator import (
    GoldenTileEmulator,
    emulate_single_tile,
    export_golden_tile_vectors,
    materialize_hw_input_buffer,
)

__all__ = [
    "GraphIR",
    "LayerIR",
    "TensorIR",
    "TransposeSubOp",
    "quantize_input_nchw_to_nhwc",
    "quantize_input_sequence",
    "dequantize_output",
    "extract_onnx_qdq_graph",
    "extract_onnx_graph_ir",
    "evaluate_graph_ir",
    "ArenaAllocation",
    "LoweredProgram",
    "pack_weights_nhwc_to_tiles",
    "pack_spatial_im2col_weights_to_tiles",
    "pack_depthwise_weights_to_tiles",
    "unpack_weights_from_tiles",
    "lower_graph_ir",
    "CompiledPackage",
    "serialize_package",
    "parse_package",
    "format_c_header",
    "compute_layer_ops",
    "build_metadata_dict",
    "compile_onnx_to_package",
    "GoldenTileEmulator",
    "emulate_single_tile",
    "materialize_hw_input_buffer",
    "export_golden_tile_vectors",
]
