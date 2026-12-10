#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Modular ONNX QDQ/QLinear frontend subpackage (`litenpu.compiler.onnx_frontend`)."""

from litenpu.compiler.onnx_frontend.context import OnnxFrontendContext
from litenpu.compiler.onnx_frontend.evaluator import (
    _eval_linear_hw_exact,
    _im2col_nhwc_ref,
    evaluate_graph_ir,
)
from litenpu.compiler.onnx_frontend.ops_conv_spatial import (
    handle_concat_node,
    handle_conv_node,
    handle_conv_transpose_node,
    handle_pad_node,
    handle_pool_node,
    handle_reshape_family_node,
    handle_resize_node,
    handle_slice_or_gather_node,
    handle_split_node,
)
from litenpu.compiler.onnx_frontend.ops_gemm_lowbit import (
    handle_gemm_or_matmul_node,
    handle_matmul_nbits_node,
)
from litenpu.compiler.onnx_frontend.ops_pointwise import (
    emit_matched_gelu_subgraph,
    handle_elemwise_arith_node,
    handle_identity_or_dropout_node,
    handle_nonlinear_or_clip_node,
    handle_standalone_quantize_node,
    scan_decomposed_gelu_subgraphs,
)
from litenpu.compiler.onnx_frontend.ops_transformer import (
    emit_norm_layer,
    emit_softmax_layer,
    handle_argmax_node,
    handle_norm_node,
    handle_pow_node,
    handle_reduce_mean_node,
    handle_softmax_node,
    handle_transpose_node,
    try_match_decomposed_layernorm,
    try_match_decomposed_rmsnorm,
)
from litenpu.compiler.onnx_frontend.utils import (
    _NONLINEAR_OPS,
    _STATIC_CONST_OPS,
    _compute_clamp_bounds_for_dtype,
    _dtype_from_np,
    _dtype_from_onnx_elem,
    _extract_value_dtypes,
    _extract_value_shapes,
    _get_attr,
    _make_nonlinear_fn,
    _np_dtype_for,
    _onnx_shape_to_nhwc,
    _scalar_zp,
    _seq_logical_to_nhwc,
    _toposort_nodes,
    build_lut_256,
    dequantize_output,
    quantize_input_nchw_to_nhwc,
    quantize_input_sequence,
)

__all__ = [
    "OnnxFrontendContext",
    "quantize_input_nchw_to_nhwc",
    "quantize_input_sequence",
    "dequantize_output",
    "build_lut_256",
    "evaluate_graph_ir",
    "_NONLINEAR_OPS",
    "_STATIC_CONST_OPS",
    "_np_dtype_for",
    "_dtype_from_np",
    "_dtype_from_onnx_elem",
    "_make_nonlinear_fn",
    "_get_attr",
    "_extract_value_shapes",
    "_extract_value_dtypes",
    "_toposort_nodes",
    "_seq_logical_to_nhwc",
    "_onnx_shape_to_nhwc",
    "_scalar_zp",
    "_compute_clamp_bounds_for_dtype",
    "_im2col_nhwc_ref",
    "_eval_linear_hw_exact",
    "scan_decomposed_gelu_subgraphs",
    "emit_matched_gelu_subgraph",
    "try_match_decomposed_layernorm",
    "try_match_decomposed_rmsnorm",
    "emit_norm_layer",
    "handle_conv_node",
    "handle_conv_transpose_node",
    "handle_pool_node",
    "handle_reshape_family_node",
    "handle_concat_node",
    "handle_slice_or_gather_node",
    "handle_split_node",
    "handle_pad_node",
    "handle_resize_node",
    "handle_gemm_or_matmul_node",
    "handle_matmul_nbits_node",
    "handle_nonlinear_or_clip_node",
    "handle_elemwise_arith_node",
    "handle_identity_or_dropout_node",
    "handle_standalone_quantize_node",
    "handle_norm_node",
    "handle_reduce_mean_node",
    "handle_pow_node",
    "handle_transpose_node",
    "handle_softmax_node",
    "handle_argmax_node",
]
