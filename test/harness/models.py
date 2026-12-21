#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Compatibility re-exports for shared ONNX model builders (`litenpu.model_builders`)."""

from litenpu.model_builders import (
    ModelSpec,
    OnnxQDQGraphBuilder,
    _ListCalibrationReader,
    _build_or_reuse_mnist_cnn,
    build_and_export_mnist_demo,
    build_parametric_causal_decoder_onnx,
    build_parametric_deconv_onnx,
    build_parametric_embedding_gather_onnx,
    build_parametric_gemm_onnx,
    build_parametric_pointwise_dma_onnx,
    build_parametric_resnet_onnx,
    build_parametric_spatial2d_onnx,
    build_parametric_transformer_onnx,
    build_parametric_unet_yolo_sppf_onnx,
    build_parametric_vit_onnx,
    build_transformer_odd_ops_onnx,
    build_w4a8_comprehensive_onnx,
    get_model_catalog,
    quantize_fp32_onnx_static,
    select_model_specs,
)

__all__ = [
    "ModelSpec",
    "OnnxQDQGraphBuilder",
    "build_and_export_mnist_demo",
    "build_parametric_causal_decoder_onnx",
    "build_parametric_deconv_onnx",
    "build_parametric_embedding_gather_onnx",
    "build_parametric_gemm_onnx",
    "build_parametric_pointwise_dma_onnx",
    "build_parametric_resnet_onnx",
    "build_parametric_spatial2d_onnx",
    "build_parametric_transformer_onnx",
    "build_parametric_unet_yolo_sppf_onnx",
    "build_parametric_vit_onnx",
    "build_transformer_odd_ops_onnx",
    "build_w4a8_comprehensive_onnx",
    "get_model_catalog",
    "quantize_fp32_onnx_static",
    "select_model_specs",
]
