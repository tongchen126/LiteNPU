#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Canonical typed intermediate representation (GraphIR) for LiteNPU Unit U1."""

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from litenpu.common import (
    TRANSPOSE_SUBOP_MAT2D,
    TRANSPOSE_SUBOP_SWAP_MID,
    ActType,
    DType,
    OpType,
    QuantScheme,
)

# Source-operator provenance sentinel (matches v6 plan `SOURCE_OP_INDEX_NONE` / `0xFFFF`) --------

SOURCE_OP_INDEX_NONE = 0xFFFF


# Sub-Operation Enumerations -----------------------------------------------------------------------

class TransposeSubOp(IntEnum):
    """Sub-operation codes for `OpType.TRANSPOSE_2D`."""
    MAT2D    = TRANSPOSE_SUBOP_MAT2D     # Batched 2D matrix transpose `[B, M, N] -> [B, N, M]`.
    SWAP_MID = TRANSPOSE_SUBOP_SWAP_MID  # 4D middle-axis swap `[B, D1, D2, C] -> [B, D2, D1, C]`.


# Tensor & Layer Intermediate Representations ------------------------------------------------------

@dataclass
class TensorIR:
    """Typed quantized tensor descriptor in canonical NHWC / sequence row-major layout.

    Spatial & sequence layout invariants:
      - 4D CNN feature maps use NHWC logical dimensions `(in_h=H, in_w=W, in_c=C)` with batch=1
        and `orig_nchw_shape = (1, C, H, W)`.
      - 2D vectors `[1, C]` use `(in_h=1, in_w=1, in_c=C)`.
      - 3D sequence tensors `[B, S, C]` use `(in_h=B, in_w=S, in_c=C)` (`orig_nchw_shape=None`).
      - 4D attention tensors `[B, H, S, D]` use `(in_h=B*H, in_w=S, in_c=D)` (`orig_nchw_shape=None`).
      - `logical_shape` records the exact ONNX logical tensor shape (e.g. `(1, S, C)`, `(1, H, S, D)`).
      - `orig_nchw_shape` records `(1, C, H, W)` when this tensor originated from an NCHW feature
        map so a downstream `Flatten -> Gemm` can permute weight columns from `[C, H, W]` to
        `[H, W, C]` and keep runtime `Flatten` zero-copy.
    """
    name:              str
    shape_nhwc:        tuple[int, int, int]          # (H, W, C)
    dtype:             DType       = DType.INT8
    quant_scheme:      QuantScheme = QuantScheme.PER_TENSOR_AFFINE
    scale:             np.ndarray  = field(default_factory=lambda: np.array(1.0, dtype=np.float32))
    zero_point:        int         = 0
    orig_nchw_shape:   tuple[int, int, int, int] | None = None
    logical_shape:     tuple[int, ...] | None           = None
    nchw_flattened_cs: bool                             = False
    onnx_q_name:       str | None  = None            # Corresponding quantized tensor name in ONNX graph.
    onnx_dq_name:      str | None  = None            # Corresponding float/dequantized tensor name in ONNX graph.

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
    in2_dtype:          DType       = DType.INT8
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

    # Conv / Pool / Slice / Pad / Resize spatial & group parameters:
    kernel_shape:       tuple[int, int]           = (1, 1)
    strides:            tuple[int, int]           = (1, 1)
    dilations:          tuple[int, int]           = (1, 1)
    pads:               tuple[int, int, int, int] = (0, 0, 0, 0)  # (top, left, bottom, right)
    output_padding:     tuple[int, int]           = (0, 0)
    group:              int                       = 1
    count_include_pad:  bool                      = True
    deconv_interleave:  bool                      = False

    # Quantization & epilogue parameters:
    in_zp:              int = 0
    in2_zp:             int = 0
    out_zp:             int = 0
    clamp_min:          int = -128
    clamp_max:          int = 127

    # Dense / Conv2D weights in NHWC inner-product order `[N_out, K_in]` (raw byte pattern viewed as int8):
    #   - GEMM   : `[out_c, in_c]` (already permuted if preceded by NCHW Flatten)
    #   - CONV2D : `[out_c, kh * kw * (in_c // group)]` matching NHWC patch `[kh, kw, ic_g]`
    weights_nhwc_i8:    np.ndarray | None = None
    w_zp_s8:            np.ndarray | None = None  # Shifted signed `z'_w[n]` per output channel.
    w_zp_raw:           np.ndarray | None = None  # Raw weight zero-point byte per output channel.
    raw_bias_i32:       np.ndarray | None = None
    effective_bias_i32: np.ndarray | None = None
    mult_i32:           np.ndarray | None = None
    rshift_u8:          np.ndarray | None = None

    # Programmable 256-byte LUT & Pointwise / DMA parameters:
    lut_bytes:          bytes | None          = None
    fused_lut:          bool                  = False
    pre_lut_dtype:      DType | None          = None
    broadcast_in2:      bool                  = False
    concat_axis:        int                   = 2              # NHWC axis: 0=H, 1=W, 2=C
    aux_offset:         int                   = 0              # Channel/row offset for Concat/Slice/Pad
    slice_starts:       tuple[int, int, int]  = (0, 0, 0)      # (start_h, start_w, start_c)
    slice_steps:        tuple[int, int, int]  = (1, 1, 1)      # (step_h, step_w, step_c)
    pad_channels:       tuple[int, int]       = (0, 0)         # (pad_c_before, pad_c_after)
    pad_value:          int                   = 0              # Raw quantized fill byte for Pad
    resize_scales:      tuple[int, int]       = (1, 1)         # (scale_h, scale_w)

    # Dual-input requantization parameters for `ELEMWISE_ADD` / `ELEMWISE_MUL` / `BATCHED_MATMUL`:
    in1_scale:          float = 1.0
    in2_scale:          float = 1.0
    out_scale:          float = 1.0

    # Transformer / Attention / Normalization parameters (`FEAT_TRANSFORMER`):
    transpose_b:        bool              = False
    transpose_subop:    int               = TRANSPOSE_SUBOP_MAT2D
    batch_count:        int               = 1
    kv_head_repeat:     int               = 1
    swap_d1:            int               = 1
    swap_d2:            int               = 1
    attn_scale:         float             = 1.0
    eps:                float             = 1e-5
    norm_eps:           float             = 1e-5
    norm_gamma:         np.ndarray | None = None
    norm_beta:          np.ndarray | None = None
    eps_q16:            int               = 1
    gamma_q16:          np.ndarray | None = None
    beta_q16:           np.ndarray | None = None
    causal_mask:        bool              = False  # Lower-triangular causal Softmax (`NORM_AUX_CAUSAL_ROW_INC`).
    causal_base:        int               = 1      # `c_valid_base` (`>= 1`) on row 0 of each head.
    vocab_rows:         int               = 0      # Upper-bound vocabulary/row count for `OpType.GATHER`.
    gather_indices_i32: np.ndarray | None = None   # Constant `int32` index array for `OpType.GATHER`.

    # Expanded CPU-fallback operator metadata (`PAD` edge/reflect, `RESIZE_BILINEAR`, `PRELU`, `REDUCE_OP`, `WHERE_SELECT`):
    pad_mode:           int               = 0
    resize_mode:        int               = 0
    prelu_slopes_q16:   np.ndarray | None = None
    reduce_mode:        int               = 0
    reduce_axis_mask:   int               = 0
    where_scalar_flags: int               = 0
    where_x_scalar:     int               = 0
    where_y_scalar:     int               = 0
    where_bcast_mask:   int               = 0
    where_x_lut:        bytes | None      = None
    where_y_lut:        bytes | None      = None

    # Low-Bit `W4A8` (`INT4`/`UINT4`) & `GROUP_QUANT` parameters (`FEAT_LOWBIT`):
    group_size:         int               = 0     # 0 = per-tensor/per-channel; {16, 32, 64, 128} = group-wise along K.
    w_scales_ng:        np.ndarray | None = None  # `[N, num_groups]` float scales when `group_size > 0`, or `[N]` per-channel.
    w_zp_ng:            np.ndarray | None = None  # `[N, num_groups]` raw 4-bit zero-points when `group_size > 0`.
    g_mult_u16:         np.ndarray | None = None  # `[N, num_groups]` uint16 group multipliers in `[0..1023]`.
    g_wzp_s8:           np.ndarray | None = None  # `[N, num_groups]` int8 shifted zero-points `z'_w[n, g]`.
    raw_bias_fp32:      np.ndarray | None = None  # `[N]` exact FP32 bias before integer quantization.

    # Provenance / metadata (backward-compatible defaults):
    source_op_index:    int               = SOURCE_OP_INDEX_NONE  # Original GraphIR layer ordinal or NONE (0xFFFF).

    @property
    def asym_w_zp(self) -> int:
        return 1 if (self.w_zp_s8 is not None and bool(np.any(self.w_zp_s8 != 0))) else 0


def _truncate_utf8(name: str, max_bytes: int = 23) -> str:
    """Truncate `name` at a UTF-8 character boundary so its encoded byte length is `<= max_bytes`."""
    raw = str(name).encode("utf-8")
    if len(raw) <= max_bytes:
        return str(name)
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def _disambiguate_io_names(
    ir_names: list[str],
    onnx_names: list[str],
    max_bytes: int = 23,
) -> list[str]:
    """Resolve `PackageIOBinding.name` values (`<= max_bytes` UTF-8 bytes) without collisions.

    Distinct non-aliased IR names fitting within `max_bytes` are preserved verbatim. When two
    outputs alias the same IR tensor or collide under `max_bytes` truncation, prefer distinct
    ONNX output names and fall back to deterministic `_{idx}` suffixes.
    """
    n = len(ir_names)
    if n == 0:
        return []
    ir_counts: dict[str, int] = {}
    trunc_counts: dict[str, int] = {}
    trunc_ir: list[str] = []
    for nm in ir_names:
        ir_counts[nm] = ir_counts.get(nm, 0) + 1
        t_nm = _truncate_utf8(nm, max_bytes)
        trunc_ir.append(t_nm)
        trunc_counts[t_nm] = trunc_counts.get(t_nm, 0) + 1

    out: list[str | None] = [None] * n
    used: set[str] = set()
    for i in range(n):
        nm = ir_names[i]
        t_nm = trunc_ir[i]
        if ir_counts[nm] == 1 and trunc_counts[t_nm] == 1 and t_nm and t_nm not in used:
            out[i] = t_nm
            used.add(t_nm)

    for i in range(n):
        if out[i] is not None:
            continue
        ir_nm = ir_names[i]
        ox_nm = onnx_names[i] if i < len(onnx_names) else ""
        candidates: list[str] = []
        if ir_counts[ir_nm] > 1 and ox_nm:
            candidates.append(_truncate_utf8(ox_nm, max_bytes))
            candidates.append(trunc_ir[i])
        else:
            candidates.append(trunc_ir[i])
            if ox_nm:
                candidates.append(_truncate_utf8(ox_nm, max_bytes))

        chosen: str | None = None
        for c in candidates:
            if c and c not in used:
                chosen = c
                break
        if chosen is None:
            stem = ox_nm if (ir_counts[ir_nm] > 1 and ox_nm) else (ir_nm or ox_nm or "io")
            for k in (i, *range(n + 256)):
                sfx = f"_{k}"
                sfx_b = len(sfx.encode("utf-8"))
                cand = _truncate_utf8(stem, max(1, max_bytes - sfx_b)) + sfx
                if cand not in used:
                    chosen = cand
                    break
            assert chosen is not None
        out[i] = chosen
        used.add(chosen)

    return [str(x) for x in out]


@dataclass
class GraphIR:
    """Complete canonical quantized graph extracted from an ONNX QDQ / QLinear model."""
    name:               str
    tensors:            dict[str, TensorIR]
    layers:             list[LayerIR]
    input_name:         str
    output_name:        str
    input_nchw_shape:   tuple[int, ...]
    output_onnx_shape:  tuple[int, ...]
    input_scale:        float
    input_zp:           int
    output_scale:       float
    output_zp:          int
    input_dtype:        DType = DType.INT8
    output_dtype:       DType = DType.INT8
    input_is_float:     bool  = True
    output_is_float:    bool  = True
    input_names:        list[str] | None              = None
    output_names:       list[str] | None              = None
    onnx_input_names:   list[str] | None              = None
    onnx_output_names:  list[str] | None              = None
    input_onnx_shapes:  list[tuple[int, ...]] | None  = None
    output_onnx_shapes: list[tuple[int, ...]] | None  = None
    input_is_floats:    list[bool] | None             = None
    output_is_floats:   list[bool] | None             = None

    def __post_init__(self) -> None:
        if self.input_names is None:
            self.input_names = [self.input_name]
        elif self.input_names and not self.input_name:
            self.input_name = self.input_names[0]
        if self.output_names is None:
            self.output_names = [self.output_name]
        elif self.output_names and not self.output_name:
            self.output_name = self.output_names[0]
        if self.onnx_input_names is None:
            self.onnx_input_names = list(self.input_names)
        if self.onnx_output_names is None:
            self.onnx_output_names = list(self.output_names)
        if self.input_onnx_shapes is None:
            self.input_onnx_shapes = [self.input_nchw_shape]
        if self.output_onnx_shapes is None:
            self.output_onnx_shapes = [self.output_onnx_shape]
        if self.input_is_floats is None:
            self.input_is_floats = [self.input_is_float]
        if self.output_is_floats is None:
            self.output_is_floats = [self.output_is_float]

    @property
    def input_tensor(self) -> TensorIR:
        return self.tensors[self.input_name]

    @property
    def output_tensor(self) -> TensorIR:
        return self.tensors[self.output_name]

    @property
    def input_tensors(self) -> list[TensorIR]:
        return [self.tensors[n] for n in (self.input_names or [self.input_name])]

    @property
    def output_tensors(self) -> list[TensorIR]:
        return [self.tensors[n] for n in (self.output_names or [self.output_name])]

    @property
    def input_binding_names(self) -> list[str]:
        ir_ns   = list(self.input_names or [self.input_name])
        onnx_ns = list(self.onnx_input_names or ir_ns)
        return _disambiguate_io_names(ir_ns, onnx_ns, max_bytes=23)

    @property
    def output_binding_names(self) -> list[str]:
        ir_ns   = list(self.output_names or [self.output_name])
        onnx_ns = list(self.onnx_output_names or ir_ns)
        return _disambiguate_io_names(ir_ns, onnx_ns, max_bytes=23)
