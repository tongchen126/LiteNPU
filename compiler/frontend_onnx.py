#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ONNX QDQ / QLinear graph extractor orchestrator & backward-compatible facade (Unit U1)."""

from typing import Callable

import onnx

from litenpu.compiler.ir import GraphIR
from litenpu.compiler.onnx_frontend import (
    _NONLINEAR_OPS,
    _STATIC_CONST_OPS,
    OnnxFrontendContext,
    _compute_clamp_bounds_for_dtype,
    _dtype_from_np,
    _dtype_from_onnx_elem,
    _eval_linear_hw_exact,
    _extract_value_dtypes,
    _extract_value_shapes,
    _get_attr,
    _im2col_nhwc_ref,
    _make_nonlinear_fn,
    _np_dtype_for,
    _onnx_shape_to_nhwc,
    _scalar_zp,
    _seq_logical_to_nhwc,
    _toposort_nodes,
    build_lut_256,
    dequantize_output,
    emit_matched_gelu_subgraph,
    evaluate_graph_ir,
    evaluate_graph_ir_multi,
    handle_argmax_node,
    handle_batchnorm_node,
    handle_concat_node,
    handle_conv_node,
    handle_conv_transpose_node,
    handle_depth_to_space_node,
    handle_elemwise_arith_node,
    handle_expand_or_tile_node,
    handle_gemm_or_matmul_node,
    handle_groupnorm_node,
    handle_identity_or_dropout_node,
    handle_matmul_nbits_node,
    handle_nonlinear_or_clip_node,
    handle_norm_node,
    handle_pad_node,
    handle_pool_node,
    handle_pow_node,
    handle_prelu_node,
    handle_reduce_mean_node,
    handle_reduce_node,
    handle_reshape_family_node,
    handle_resize_node,
    handle_slice_or_gather_node,
    handle_softmax_node,
    handle_split_node,
    handle_standalone_quantize_node,
    handle_transpose_node,
    handle_where_node,
    quantize_input_nchw_to_nhwc,
    quantize_input_sequence,
    scan_decomposed_gelu_subgraphs,
)


# Operator Family Dispatch Table -------------------------------------------------------------------

_NODE_DISPATCH: dict[str, Callable[[OnnxFrontendContext, onnx.NodeProto], None]] = {
    "Conv":                         handle_conv_node,
    "QLinearConv":                  handle_conv_node,
    "ConvTranspose":                handle_conv_transpose_node,
    "QLinearConvTranspose":         handle_conv_transpose_node,
    "LayerNormalization":           handle_norm_node,
    "SimplifiedLayerNormalization": handle_norm_node,
    "RMSNormalization":             handle_norm_node,
    "GroupNormalization":           handle_groupnorm_node,
    "InstanceNormalization":        handle_groupnorm_node,
    "BatchNormalization":           handle_batchnorm_node,
    "ReduceMean":                   handle_reduce_node,
    "ReduceMax":                    handle_reduce_node,
    "ReduceMin":                    handle_reduce_node,
    "ReduceSum":                    handle_reduce_node,
    "Pow":                          handle_pow_node,
    "Gemm":                         handle_gemm_or_matmul_node,
    "MatMul":                       handle_gemm_or_matmul_node,
    "QLinearMatMul":                handle_gemm_or_matmul_node,
    "MatMulNBits":                  handle_matmul_nbits_node,
    "MaxPool":                      handle_pool_node,
    "AveragePool":                  handle_pool_node,
    "GlobalAveragePool":            handle_pool_node,
    "GlobalMaxPool":                handle_pool_node,
    "QLinearAveragePool":           handle_pool_node,
    "QLinearGlobalAveragePool":     handle_pool_node,
    "Flatten":                      handle_reshape_family_node,
    "Reshape":                      handle_reshape_family_node,
    "Squeeze":                      handle_reshape_family_node,
    "Unsqueeze":                    handle_reshape_family_node,
    "Expand":                       handle_expand_or_tile_node,
    "Tile":                         handle_expand_or_tile_node,
    "Transpose":                    handle_transpose_node,
    "Relu":                         handle_nonlinear_or_clip_node,
    "Clip":                         handle_nonlinear_or_clip_node,
    "PRelu":                        handle_prelu_node,
    "QLinearSigmoid":               handle_nonlinear_or_clip_node,
    "QLinearLeakyRelu":             handle_nonlinear_or_clip_node,
    **{nl_op: handle_nonlinear_or_clip_node for nl_op in _NONLINEAR_OPS},
    "Add":                          handle_elemwise_arith_node,
    "Mul":                          handle_elemwise_arith_node,
    "Sub":                          handle_elemwise_arith_node,
    "Div":                          handle_elemwise_arith_node,
    "QLinearAdd":                   handle_elemwise_arith_node,
    "QLinearMul":                   handle_elemwise_arith_node,
    "Where":                        handle_where_node,
    "Concat":                       handle_concat_node,
    "QLinearConcat":                handle_concat_node,
    "Slice":                        handle_slice_or_gather_node,
    "Gather":                       handle_slice_or_gather_node,
    "Split":                        handle_split_node,
    "Pad":                          handle_pad_node,
    "Resize":                       handle_resize_node,
    "Upsample":                     handle_resize_node,
    "DepthToSpace":                 handle_depth_to_space_node,
    "SpaceToDepth":                 handle_depth_to_space_node,
    "Softmax":                      handle_softmax_node,
    "ArgMax":                       handle_argmax_node,
    "Identity":                     handle_identity_or_dropout_node,
    "Dropout":                      handle_identity_or_dropout_node,
    "Cast":                         handle_identity_or_dropout_node,
    "QuantizeLinear":               handle_standalone_quantize_node,
}


# Public Entrypoints -------------------------------------------------------------------------------

def extract_onnx_qdq_graph(onnx_model_or_path: str | onnx.ModelProto) -> GraphIR:
    """Parse an INT8 / UINT8 QDQ, QLinear, or W4A8 ONNX model into a canonical NHWC `GraphIR`."""
    model = onnx.load(onnx_model_or_path) if isinstance(onnx_model_or_path, str) else onnx_model_or_path
    ctx   = OnnxFrontendContext(model)

    gelu_subgraphs_by_entry = scan_decomposed_gelu_subgraphs(ctx)

    for node in ctx.nodes:
        if id(node) in ctx.consumed_nodes:
            continue
        if id(node) in gelu_subgraphs_by_entry:
            emit_matched_gelu_subgraph(ctx, node, gelu_subgraphs_by_entry[id(node)])
            continue

        handler = _NODE_DISPATCH.get(node.op_type)
        if handler is None:
            raise ValueError(f"Unsupported ONNX operator '{node.op_type}' (node '{node.name}').")
        handler(ctx, node)

    return ctx.finalize_graph_ir()


extract_onnx_graph_ir = extract_onnx_qdq_graph

__all__ = [
    "quantize_input_nchw_to_nhwc",
    "quantize_input_sequence",
    "dequantize_output",
    "build_lut_256",
    "extract_onnx_qdq_graph",
    "extract_onnx_graph_ir",
    "evaluate_graph_ir",
    "evaluate_graph_ir_multi",
]
