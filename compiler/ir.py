#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Canonical typed intermediate representation (GraphIR) for LiteXNN Unit U1."""

from dataclasses import dataclass, field

import numpy as np

from litexnn.common import ActType, DType, OpType, QuantScheme

# Tensor & Layer Intermediate Representations ------------------------------------------------------

@dataclass
class TensorIR:
    """Typed quantized tensor descriptor in canonical NHWC / 2D layout.

    Spatial layout invariants:
      - 4D feature maps use NHWC logical dimensions `(in_h=H, in_w=W, in_c=C)` with batch=1.
      - 2D vectors use `(in_h=1, in_w=1, in_c=C)`.
      - `orig_nchw_shape` records `(1, C, H, W)` when this tensor originated from an NCHW feature
        map so a downstream `Flatten -> Gemm` can permute weight columns from `[C, H, W]` to
        `[H, W, C]` and keep runtime `Flatten` zero-copy.
    """
    name:            str
    shape_nhwc:      tuple[int, int, int]          # (H, W, C)
    dtype:           DType       = DType.INT8
    quant_scheme:    QuantScheme = QuantScheme.PER_TENSOR_AFFINE
    scale:           np.ndarray  = field(default_factory=lambda: np.array(1.0, dtype=np.float32))
    zero_point:      int         = 0
    orig_nchw_shape: tuple[int, int, int, int] | None = None
    onnx_q_name:     str | None  = None            # Corresponding quantized tensor name in ONNX graph.
    onnx_dq_name:    str | None  = None            # Corresponding float/dequantized tensor name in ONNX graph.

    @property
    def num_elements(self) -> int:
        h, w, c = self.shape_nhwc
        return int(h * w * c)

    @property
    def nbytes(self) -> int:
        return (self.num_elements * self.dtype.bitwidth + 7) // 8


@dataclass
class LayerIR:
    """Canonical single-operator IR node produced by `frontend_onnx` and consumed by `lowering`."""
    name:               str
    op_type:            OpType
    inputs:             list[str]
    output:             str
    act_type:           ActType     = ActType.NONE
    in_dtype:           DType       = DType.INT8
    w_dtype:            DType       = DType.INT8
    out_dtype:          DType       = DType.INT8
    quant_scheme:       QuantScheme = QuantScheme.PER_TENSOR_AFFINE

    # Logical spatial & channel shapes (NHWC):
    in_h:               int = 1
    in_w:               int = 1
    in_c:               int = 1
    out_h:              int = 1
    out_w:              int = 1
    out_c:              int = 1

    # Conv / Pool spatial parameters:
    kernel_shape:       tuple[int, int]           = (1, 1)
    strides:            tuple[int, int]           = (1, 1)
    pads:               tuple[int, int, int, int] = (0, 0, 0, 0)  # (top, left, bottom, right)

    # Quantization & epilogue parameters:
    in_zp:              int = 0
    in2_zp:             int = 0
    out_zp:             int = 0
    clamp_min:          int = -128
    clamp_max:          int = 127

    # Dense / Conv2D weights in NHWC inner-product order `[N_out, K_in]` (int8):
    #   - GEMM   : `[out_c, in_c]` (already permuted if preceded by NCHW Flatten)
    #   - CONV2D : `[out_c, kh * kw * in_c]` matching NHWC patch `[kh, kw, ic]`
    weights_nhwc_i8:    np.ndarray | None = None
    raw_bias_i32:       np.ndarray | None = None
    effective_bias_i32: np.ndarray | None = None
    mult_i32:           np.ndarray | None = None
    rshift_u8:          np.ndarray | None = None

    # Dual-input requantization parameters for `ELEMWISE_ADD` (Q0.30 / explicit scales):
    in1_scale:          float = 1.0
    in2_scale:          float = 1.0
    out_scale:          float = 1.0


@dataclass
class GraphIR:
    """Complete canonical quantized graph extracted from an ONNX QDQ model."""
    name:              str
    tensors:           dict[str, TensorIR]
    layers:            list[LayerIR]
    input_name:        str
    output_name:       str
    input_nchw_shape:  tuple[int, ...]
    output_onnx_shape: tuple[int, ...]
    input_scale:       float
    input_zp:          int
    output_scale:      float
    output_zp:         int
    input_is_float:    bool = True
    output_is_float:   bool = True

    @property
    def input_tensor(self) -> TensorIR:
        return self.tensors[self.input_name]

    @property
    def output_tensor(self) -> TensorIR:
        return self.tensors[self.output_name]
