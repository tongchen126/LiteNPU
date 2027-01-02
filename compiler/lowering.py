#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Tile padding, canonical weight packing, and `GraphIR -> LoweredProgram` lowering (Unit U2)."""

import math
import struct
from dataclasses import dataclass, field, replace

import numpy as np

from litenpu.common import (
    GATHER_R0_CONST_INDICES,
    GATHER_R0_WEIGHT_TABLE,
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_LAYOUT_NCL,
    IO_LAYOUT_NCHW,
    IO_LAYOUT_RAW,
    IO_PREPACK_CH_PAD_NHWC,
    IO_PREPACK_NONE,
    dtype_element_bytes,
    LAYER_SPACE_IN_ONCHIP,
    LAYER_SPACE_IN2_ONCHIP,
    LAYER_SPACE_OUT_ONCHIP,
    LITENPU_ALIGN_BYTES,
    LOWBIT_GROUP_SIZES,
    PAD_MODE_CONSTANT,
    R0_PAD64_IN2,
    SOFTMAX_R0_CAUSAL_MASK,
    SUBFLAG_AXIS_H,
    SUBFLAG_AXIS_W,
    SUBFLAG_DECONV_INTERLEAVE,
    SUBFLAG_FLAT_STREAM,
    SUBFLAG_IN2_UINT8,
    SUBFLAG_POOL_EXCLUDE_PAD,
    SUBFLAG_PRE_LUT_UINT8,
    SUBFLAG_STRIDED_IN2,
    TRANSPOSE_SUBOP_MAT2D,
    ActType,
    ChannelEpilogue,
    DType,
    HWFeature,
    HardwareConfig,
    LayerDesc,
    LayerFlags,
    OpType,
    PackageIOBinding,
    align_up,
    compute_group_quant_params,
    compute_norm_epilogue_params,
    compute_w4_per_channel_params,
    pack_int4_nibbles,
    pack_norm_epilogue_records,
    pack_spatial_im2col_weights_w4_to_tiles,
    pack_weights_w4_to_tiles,
    quantize_multiplier,
)
from litenpu.compiler.ir import GraphIR, LayerIR, TensorIR
from litenpu.compiler import capabilities as _capabilities
from litenpu.compiler.geometry import validate_geometry, validate_group_size
from litenpu.compiler.lowering_context import (
    EntryPrepackSpec,
    LoweringContext,
    LoweringIR,
    PassDiagnosticRecord,
    PassDiagnostics,
    SOURCE_OP_PROVENANCE_POLICY,
)
from litenpu.compiler.passes.activation_placement import tile_blocked_alloc_bytes
from litenpu.compiler.lowering_passes import (
    ArenaAllocation,
    _bmm_can_hw,
    _bmm_dims,
    _build_alias_map,
    _compute_pad64_roots,
    _compute_strided_roots,
    _compute_tile_blocked_roots,
    _conv_can_use_spatial_im2col,
    _conv_or_gemm_needs_im2col,
    _decompose_conv_transpose_layers,
    _fuse_post_lut_layers,
    _gather_can_hw,
    _insert_spatial2d_entry_pad_if_needed,
    _insert_transformer_entry_stride_pad_if_needed,
    _norm_or_softmax_can_hw,
    _plan_static_arena,
    _resolve_alias_root,
    _spatial_dw_or_pool_can_hw,
    _tensor_root_stride,
    _transpose_can_hw,
)


# Weight Packing Helpers ---------------------------------------------------------------------------

def pack_weights_nhwc_to_tiles(
    weights_nhwc_i8: np.ndarray,
    tile_n: int,
    tile_k: int,
    simd_k: int,
    w_zp_raw: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int]:
    """Pad `(N, K)` INT8/UINT8-byte weights to `(N_padded, K_padded)` and pack for burst DMA."""
    if weights_nhwc_i8.ndim != 2 or weights_nhwc_i8.dtype not in (np.int8, np.uint8):
        raise ValueError(
            f"Expected 2D 8-bit weights `[N, K]`, got shape={weights_nhwc_i8.shape}, dtype={weights_nhwc_i8.dtype}."
        )
    w_i8_view      = weights_nhwc_i8.view(np.int8)
    n_orig, k_orig = w_i8_view.shape
    n_padded       = align_up(n_orig, tile_n)
    k_padded       = align_up(k_orig, tile_k)

    w_padded                   = np.zeros((n_padded, k_padded), dtype=np.int8)
    w_padded[:n_orig, :k_orig] = w_i8_view
    if w_zp_raw is not None and k_padded > k_orig:
        zp_col                     = np.broadcast_to(np.asarray(w_zp_raw, dtype=np.uint8).reshape(-1), (n_orig,)).view(np.int8)
        w_padded[:n_orig, k_orig:] = zp_col[:, None]

    w_packed = np.ascontiguousarray(
        w_padded.reshape(n_padded // tile_n, tile_n, k_padded // simd_k, simd_k).transpose(0, 2, 1, 3)
    )
    return w_packed, n_padded, k_padded


def unpack_weights_from_tiles(
    w_packed_i8: np.ndarray,
    n_padded: int,
    k_padded: int,
    tile_n: int,
    simd_k: int,
) -> np.ndarray:
    """Inverse of `pack_weights_nhwc_to_tiles`, returning `(n_padded, k_padded)` `int8`."""
    reshaped = w_packed_i8.reshape(n_padded // tile_n, k_padded // simd_k, tile_n, simd_k)
    return np.ascontiguousarray(reshaped.transpose(0, 2, 1, 3).reshape(n_padded, k_padded))


def pack_spatial_im2col_weights_to_tiles(
    weights_nhwc_i8: np.ndarray,
    kh: int,
    kw: int,
    c_in_g: int,
    tile_n: int,
    tile_k: int,
    simd_k: int,
    w_zp_raw: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int]:
    """Pack `[n_orig, kh * kw * c_in_g]` Conv weights into `(kh, kw, align_up(c_in_g, tile_k))` K-tiles."""
    w_i8_view = weights_nhwc_i8.view(np.int8)
    n_orig    = w_i8_view.shape[0]
    c_k_pad   = align_up(c_in_g, tile_k)
    w_4d      = w_i8_view.reshape(n_orig, kh, kw, c_in_g)

    w_pad_4d = np.zeros((n_orig, kh, kw, c_k_pad), dtype=np.int8)
    if w_zp_raw is not None and c_k_pad > c_in_g:
        zp_col                     = np.broadcast_to(np.asarray(w_zp_raw, dtype=np.uint8).reshape(-1), (n_orig,)).view(np.int8)
        w_pad_4d[:, :, :, c_in_g:] = zp_col[:, None, None, None]
    w_pad_4d[:, :, :, :c_in_g] = w_4d

    return pack_weights_nhwc_to_tiles(
        w_pad_4d.reshape(n_orig, kh * kw * c_k_pad),
        tile_n   = tile_n,
        tile_k   = tile_k,
        simd_k   = simd_k,
        w_zp_raw = w_zp_raw,
    )


def pack_depthwise_weights_to_tiles(
    weights_dw_i8: np.ndarray,
    kh: int,
    kw: int,
    tile_n: int,
    w_zp_raw: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Pack `[c_orig, kh * kw]` depthwise weights into `[n_padded // tile_n, kh * kw, tile_n]`."""
    w_i8_view    = weights_dw_i8.view(np.int8)
    c_orig, taps = w_i8_view.shape
    assert taps == kh * kw
    n_padded = align_up(c_orig, tile_n)
    w_padded = np.zeros((n_padded, taps), dtype=np.int8)
    if w_zp_raw is not None and n_padded > c_orig:
        w_padded[c_orig:, :] = 0
    w_padded[:c_orig, :] = w_i8_view
    w_packed = np.ascontiguousarray(
        w_padded.reshape(n_padded // tile_n, tile_n, taps).transpose(0, 2, 1)
    )
    return w_packed, n_padded


# Lowered Program Container ------------------------------------------------------------------------

@dataclass
class LoweredProgram:
    """Lowered schedule, packed blobs, and static arena plan ready for serialization."""
    graph_name:        str
    hw_config:         HardwareConfig
    layer_descs:       list[LayerDesc]
    layer_names:       list[str]
    weights_blob:      bytes
    epilogue_blob:     bytes
    arena_bytes:       int
    arena_plan:        dict[str, ArenaAllocation]
    scratch_offset:    int
    scratch_bytes:     int
    input_offset:      int
    input_bytes:       int
    output_offset:     int
    output_bytes:      int
    input_zp:          int
    output_zp:         int
    input_scale:       float
    output_scale:      float
    input_nchw_shape:  tuple[int, ...]
    output_shape:      tuple[int, ...]
    input_dtype:       DType                         = DType.INT8
    output_dtype:      DType                         = DType.INT8
    required_features: HWFeature                     = HWFeature.CORE_BASE
    onchip_bytes_used: int                           = 0
    input_names:       tuple[str, ...]               = ()
    output_names:      tuple[str, ...]               = ()
    io_bindings:       tuple[PackageIOBinding, ...]  = ()
    # Phase 4 WP2 metadata for WP3 full v6 layout/plan builder (in-memory only; LCP2/OO records
    # carry serialized equivalents). Blob ranges include builder 64B alignment padding.
    effective_layers:  tuple[LayerIR, ...]           = ()
    layer_input_names: tuple[tuple[str, ...], ...]   = ()
    layer_output_names: tuple[str, ...]              = ()
    layer_source_op_indices: tuple[int, ...]         = ()
    layer_weight_ranges:   tuple[tuple[int, int], ...] = ()
    layer_epilogue_ranges: tuple[tuple[int, int], ...] = ()
    entry_prepack_specs: dict[str, EntryPrepackSpec] = field(default_factory=dict)
    source_op_count:     int                         = 0
    source_op_provenance_policy: str                 = SOURCE_OP_PROVENANCE_POLICY
    pass_diagnostics:    tuple[PassDiagnosticRecord, ...] = ()

    @property
    def required_onchip_kb(self) -> int:
        return align_up(self.onchip_bytes_used, 1024) // 1024

    @property
    def pipeline_diagnostics(self) -> PassDiagnostics:
        return PassDiagnostics(records=tuple(self.pass_diagnostics))

    def pass_diagnostics_to_dict(self) -> dict:
        return self.pipeline_diagnostics.to_dict()


# Shared Descriptor, Blob & Feature Helpers --------------------------------------------------------

class _PackageBlobBuilder:
    """Accumulates 64B-aligned weight, epilogue, and fused-LUT blobs during lowering."""

    def __init__(self) -> None:
        self.weights_chunks: list[bytes]  = []
        self.weights_cursor: int          = 0
        self.epilogue_chunks: list[bytes] = []
        self.epilogue_cursor: int         = 0

    def append_weights(self, raw: bytes) -> int:
        off     = self.weights_cursor
        pad_len = align_up(len(raw), LITENPU_ALIGN_BYTES) - len(raw)
        self.weights_chunks.append(raw + b"\x00" * pad_len)
        self.weights_cursor += len(raw) + pad_len
        return off

    def append_epilogue(
        self,
        raw: bytes,
        layer: LayerIR | None = None,
        lut_align: int = LITENPU_ALIGN_BYTES,
        min_bytes: int = 0,
    ) -> int:
        if layer is not None and layer.fused_lut:
            assert layer.lut_bytes is not None and len(layer.lut_bytes) == 256
            epi_pad = align_up(len(raw), lut_align) - len(raw)
            raw     = raw + (b"\x00" * epi_pad) + layer.lut_bytes
        if len(raw) < int(min_bytes):
            raw = raw + (b"\x00" * (int(min_bytes) - len(raw)))
        off     = self.epilogue_cursor
        pad_len = align_up(len(raw), LITENPU_ALIGN_BYTES) - len(raw)
        self.epilogue_chunks.append(raw + b"\x00" * pad_len)
        self.epilogue_cursor += len(raw) + pad_len
        return off


def _pack_dilations_byte(dilations: tuple[int, int]) -> int:
    dh, dw = dilations
    return 0 if (dh, dw) == (1, 1) else (((dh & 0xF) << 4) | (dw & 0xF))


def _build_layer_desc(
    layer: LayerIR,
    *,
    op_type: int | OpType | None = None,
    act_type: int | ActType | None = None,
    w_dtype: int | DType = DType.INT8,
    out_dtype_field: int,
    flags: int | LayerFlags,
    m_padded: int,
    n_padded: int,
    k_padded: int,
    in_off: int,
    out_off: int,
    in2_off: int = 0,
    weight_pkg_off: int = 0,
    epilogue_pkg_off: int = 0,
    kernel_packed: int = 0,
    pads_packed: int = 0,
    include_clamp: bool = True,
    include_zp: bool = True,
    reserved0: int = 0,
    reserved1: int = 0,
    reserved2: int = 0,
    aux_u16: int | None = None,
    sub_flags: int = 0,
) -> LayerDesc:
    """Construct a `LayerDesc` with layer-common geometry, quantization, and auxiliary fields."""
    aux_lo, aux_hi = LayerDesc.pack_aux_u16(aux_u16) if aux_u16 is not None else (0, 0)
    return LayerDesc(
        op_type          = int(layer.op_type if op_type is None else op_type),
        act_type         = int(layer.act_type if act_type is None else act_type),
        in_dtype         = int(layer.in_dtype),
        w_dtype          = int(w_dtype),
        out_dtype        = out_dtype_field,
        flags            = int(flags),
        in_h             = layer.in_h,
        in_w             = layer.in_w,
        in_c             = layer.in_c,
        out_h            = layer.out_h,
        out_w            = layer.out_w,
        out_c            = layer.out_c,
        m_padded         = m_padded,
        n_padded         = n_padded,
        k_padded         = k_padded,
        kernel_packed    = kernel_packed,
        in_arena_off     = in_off,
        in2_arena_off    = in2_off,
        out_arena_off    = out_off,
        weight_pkg_off   = weight_pkg_off,
        epilogue_pkg_off = epilogue_pkg_off,
        pads_packed      = pads_packed,
        clamp_min        = layer.clamp_min if include_clamp else -128,
        clamp_max        = layer.clamp_max if include_clamp else 127,
        in_zp            = layer.in_zp     if include_zp    else 0,
        out_zp           = layer.out_zp    if include_zp    else 0,
        reserved0        = reserved0,
        reserved1        = reserved1,
        reserved2        = reserved2,
        reserved3        = aux_lo,
        reserved4        = aux_hi,
        reserved5        = sub_flags,
    )


def _producer_desc_row_dense_for_reshape(
    desc: LayerDesc,
    layer: LayerIR,
) -> bool:
    """Return True when a previous HW layer writes dense logical rows for ``layer`` input."""
    flags = int(desc.flags)
    if (flags & int(LayerFlags.HW_ACCELERATED)) == 0:
        return False
    if flags & (int(LayerFlags.PAD64_OUT) | int(LayerFlags.TILE_BLOCKED_OUT)):
        return False
    op = OpType(int(desc.op_type))
    if op not in (
        OpType.GEMM, OpType.CONV2D, OpType.DEPTHWISE_CONV2D,
        OpType.MAXPOOL2D, OpType.AVGPOOL2D,
        OpType.GLOBAL_AVGPOOL2D, OpType.GLOBAL_MAXPOOL2D,
        OpType.BATCHED_MATMUL,
    ):
        return False
    if int(desc.out_c) != int(layer.in_c):
        return False
    if int(desc.out_h) * int(desc.out_w) != int(layer.in_h) * int(layer.in_w):
        return False
    # These ops store their physical row width as desc.n_padded; padded rows require a
    # real compaction step, not an IN_PLACE_ALIAS no-op.
    return int(desc.n_padded) == int(desc.out_c)


def _flatten_reshape_in_place_alias(
    layer: LayerIR,
    *,
    in_off: int,
    out_off: int,
    in_onchip: bool,
    out_onchip: bool,
    s1_stride: int,
    dst_stride: int,
    root_has_layout_flag: bool,
    producer_desc: LayerDesc | None,
) -> bool:
    """Conservative lowering proof for a byte-identical in-place reshape view.

    ``layout_normalize_full`` performs the final physical-layout-exact check against the
    canonical tensor descriptors; this lowering predicate only avoids flagging obvious
    non-identity compaction copies (padded-row/stride reshapes).
    """
    if int(layer.in_dtype) != int(layer.out_dtype):
        return False
    if in_off != out_off or bool(in_onchip) != bool(out_onchip):
        return False
    in_rows = int(layer.in_h) * int(layer.in_w)
    out_rows = int(layer.out_h) * int(layer.out_w)
    in_cols = int(layer.in_c)
    out_cols = int(layer.out_c)
    if in_rows <= 0 or out_rows <= 0 or in_cols <= 0 or out_cols <= 0:
        return False
    if in_rows * in_cols != out_rows * out_cols:
        return False
    if in_rows == 1 and out_rows == 1:
        return True
    if root_has_layout_flag:
        # Same-view strided/padded/tile-blocked roots are refined by layout_normalize_full;
        # do not guess the physical root layout here.
        return False
    in_dense = int(s1_stride) == in_cols
    out_dense = int(dst_stride) == out_cols
    if not (in_dense and out_dense):
        return False
    if producer_desc is not None:
        return _producer_desc_row_dense_for_reshape(producer_desc, layer)
    # No prior producer descriptor (graph input / alias chain): layout_normalize_full
    # proves the exact physical descriptor layout without relying on lowering hints.
    return False


def _pack_linear_group(
    layer: LayerIR,
    *,
    sl: slice,
    c_out_g: int,
    n_pad_g: int,
    c_in_g: int,
    use_sp_im2col: bool,
    hw_config: HardwareConfig,
    eff_b_full: np.ndarray | None,
    mult_full: np.ndarray | None,
    rsh_full: np.ndarray | None,
    wzp_s8_full: np.ndarray,
    wzp_raw_full: np.ndarray | None,
) -> tuple[bytes, bytes, int, bool]:
    """Pack weights and `ChannelEpilogue` records for one Conv/GEMM channel group."""
    tn, tk, sk = hw_config.tile_n, hw_config.tile_k, hw_config.simd_k
    kh, kw     = layer.kernel_shape
    is_w4      = layer.w_dtype in (DType.INT4, DType.UINT4)
    is_u4      = (layer.w_dtype == DType.UINT4)
    grp_sz     = int(layer.group_size)
    found_asym = False

    if is_w4:
        w_sl_val = layer.weights_nhwc_i8[sl].astype(np.uint8 if is_u4 else np.int8)
        if grp_sz > 0:
            k_target_pad = (
                (kh * kw * align_up(c_in_g, tk))
                if use_sp_im2col
                else align_up(int(w_sl_val.shape[1]), tk)
            )
            need_num_grps = (k_target_pad + grp_sz - 1) // grp_sz
            if (
                layer.g_mult_u16 is not None and
                eff_b_full is not None and
                mult_full is not None and
                rsh_full is not None and
                tk == 16 and
                layer.g_mult_u16.shape[1] == need_num_grps
            ):
                eb_g           = np.zeros((n_pad_g,), dtype=np.int32)
                mu_g           = np.zeros((n_pad_g,), dtype=np.int32)
                rs_g           = np.zeros((n_pad_g,), dtype=np.uint8)
                eb_g[:c_out_g] = eff_b_full[sl]
                mu_g[:c_out_g] = mult_full[sl]
                rs_g[:c_out_g] = rsh_full[sl]
                gm_g           = layer.g_mult_u16[sl]
                gz_g           = layer.g_wzp_s8[sl] if layer.g_wzp_s8 is not None else np.zeros_like(gm_g, dtype=np.int8)
            elif layer.w_scales_ng is not None:
                eb_g, mu_g, rs_g, gm_g, gz_g = compute_group_quant_params(
                    weights_nk  = w_sl_val,
                    in_scale    = layer.in1_scale,
                    in_zp       = layer.in_zp,
                    in_dtype    = layer.in_dtype,
                    w_scales_ng = layer.w_scales_ng[sl],
                    out_scale   = layer.out_scale,
                    group_size  = grp_sz,
                    w_zp_ng     = layer.w_zp_ng[sl]      if layer.w_zp_ng is not None      else None,
                    bias_fp32   = layer.raw_bias_fp32[sl] if layer.raw_bias_fp32 is not None else None,
                    is_uint4    = is_u4,
                    n_padded    = n_pad_g,
                    k_padded    = k_target_pad,
                    tile_k      = tk,
                )
            else:
                if layer.g_mult_u16 is None or eff_b_full is None or mult_full is None or rsh_full is None:
                    raise ValueError(f"Layer '{layer.name}' GROUP_QUANT missing w_scales_ng / g_mult_u16.")
                eb_g           = np.zeros((n_pad_g,), dtype=np.int32)
                mu_g           = np.zeros((n_pad_g,), dtype=np.int32)
                rs_g           = np.zeros((n_pad_g,), dtype=np.uint8)
                eb_g[:c_out_g] = eff_b_full[sl]
                mu_g[:c_out_g] = mult_full[sl]
                rs_g[:c_out_g] = rsh_full[sl]
                gm_g           = layer.g_mult_u16[sl]
                gz_g           = layer.g_wzp_s8[sl] if layer.g_wzp_s8 is not None else np.zeros_like(gm_g, dtype=np.int8)

            wz_g = np.zeros((n_pad_g,), dtype=np.int8)
            if use_sp_im2col:
                w_bytes_g, _, k_pad_g = pack_spatial_im2col_weights_w4_to_tiles(
                    w_sl_val, kh=kh, kw=kw, c_in_g=c_in_g, cfg=hw_config,
                    is_uint4=is_u4, group_size=grp_sz, g_mult_ng=gm_g, g_wzp_ng=gz_g,
                )
            else:
                w_bytes_g, _, k_pad_g = pack_weights_w4_to_tiles(
                    w_sl_val, cfg=hw_config, is_uint4=is_u4,
                    group_size=grp_sz, g_mult_ng=gm_g, g_wzp_ng=gz_g,
                )
        else:
            if eff_b_full is None and layer.w_scales_ng is not None:
                eb_g, mu_g, rs_g, wz_g = compute_w4_per_channel_params(
                    weights_nk = w_sl_val,
                    in_scale   = layer.in1_scale,
                    in_zp      = layer.in_zp,
                    in_dtype   = layer.in_dtype,
                    w_scales   = layer.w_scales_ng[sl],
                    out_scale  = layer.out_scale,
                    w_zp_raw   = wzp_raw_full[sl]       if wzp_raw_full is not None       else None,
                    bias_fp32  = layer.raw_bias_fp32[sl] if layer.raw_bias_fp32 is not None else None,
                    is_uint4   = is_u4,
                    n_padded   = n_pad_g,
                )
                found_asym = bool(np.any(wz_g != 0))
            else:
                assert eff_b_full is not None and mult_full is not None and rsh_full is not None
                eb_g           = np.zeros((n_pad_g,), dtype=np.int32)
                mu_g           = np.zeros((n_pad_g,), dtype=np.int32)
                rs_g           = np.zeros((n_pad_g,), dtype=np.uint8)
                wz_g           = np.zeros((n_pad_g,), dtype=np.int8)
                eb_g[:c_out_g] = eff_b_full[sl]
                mu_g[:c_out_g] = mult_full[sl]
                rs_g[:c_out_g] = rsh_full[sl]
                wz_g[:c_out_g] = wzp_s8_full[sl]

            wzp_sl = wzp_raw_full[sl] if wzp_raw_full is not None else None
            if use_sp_im2col:
                w_bytes_g, _, k_pad_g = pack_spatial_im2col_weights_w4_to_tiles(
                    w_sl_val, kh=kh, kw=kw, c_in_g=c_in_g, cfg=hw_config,
                    is_uint4=is_u4, w_zp_raw=wzp_sl, group_size=0,
                )
            else:
                w_bytes_g, _, k_pad_g = pack_weights_w4_to_tiles(
                    w_sl_val, cfg=hw_config, is_uint4=is_u4, w_zp_raw=wzp_sl, group_size=0,
                )
    else:
        assert eff_b_full is not None and mult_full is not None and rsh_full is not None
        wzp_sl = wzp_raw_full[sl] if wzp_raw_full is not None else None
        if use_sp_im2col:
            w_pack_g, _, k_pad_g = pack_spatial_im2col_weights_to_tiles(
                layer.weights_nhwc_i8[sl], kh=kh, kw=kw, c_in_g=c_in_g,
                tile_n=tn, tile_k=tk, simd_k=sk, w_zp_raw=wzp_sl,
            )
        else:
            w_pack_g, _, k_pad_g = pack_weights_nhwc_to_tiles(
                layer.weights_nhwc_i8[sl], tile_n=tn, tile_k=tk, simd_k=sk, w_zp_raw=wzp_sl,
            )
        w_bytes_g      = w_pack_g.tobytes()
        eb_g           = np.zeros((n_pad_g,), dtype=np.int32)
        mu_g           = np.zeros((n_pad_g,), dtype=np.int32)
        rs_g           = np.zeros((n_pad_g,), dtype=np.uint8)
        wz_g           = np.zeros((n_pad_g,), dtype=np.int8)
        eb_g[:c_out_g] = eff_b_full[sl]
        mu_g[:c_out_g] = mult_full[sl]
        rs_g[:c_out_g] = rsh_full[sl]
        wz_g[:c_out_g] = wzp_s8_full[sl]

    epi_bytes = b"".join(
        ChannelEpilogue(int(eb_g[c]), int(mu_g[c]), int(rs_g[c]), int(wz_g[c])).pack()
        for c in range(n_pad_g)
    )
    return w_bytes_g, epi_bytes, k_pad_g, found_asym


# Program Emission (LoweringIR -> LoweredProgram) --------------------------------------------------

def emit_lowered_program(ir: LoweringIR, ctx: LoweringContext) -> LoweredProgram:
    """Emit tile-aligned `LayerDesc`s, packed weights/epilogues, and arena/IO metadata from `LoweringIR`."""
    hw_config = ctx.hw_config
    geo = validate_geometry(hw_config)
    tm, tn, tk    = geo.tile_m, geo.tile_n, geo.tile_k
    dma_bytes     = hw_config.dma_bus_width // 8
    has_pointwise = HWFeature.POINTWISE in hw_config.features
    has_spatial2d = HWFeature.SPATIAL2D in hw_config.features
    has_lowbit    = HWFeature.LOWBIT in hw_config.features

    layers_eff          = list(ir.layers)
    tensors_eff         = ir.tensor_copy()
    entry_prepack_specs = dict(ir.entry_prepack_specs)
    alias_parent        = dict(ir.alias_parent)
    strided_roots       = set(ir.strided_roots)
    tile_blocked_roots  = set(ir.tile_blocked_roots)
    pad64_roots         = set(ir.pad64_roots)
    arena_plan          = dict(ir.arena_plan)
    arena_bytes         = int(ir.arena_bytes)
    scratch_offset      = int(ir.scratch_offset)
    scratch_bytes       = int(ir.scratch_bytes)
    onchip_bytes_used   = int(ir.onchip_bytes_used)

    blobs                       = _PackageBlobBuilder()
    layer_descs: list[LayerDesc] = []
    layer_names: list[str]      = []
    layer_input_names: list[tuple[str, ...]] = []
    layer_output_names: list[str] = []
    layer_source_op_indices: list[int] = []
    layer_weight_ranges: list[tuple[int, int]] = []
    layer_epilogue_ranges: list[tuple[int, int]] = []
    desc_producers: dict[str, LayerDesc] = {}
    req_features                = HWFeature.CORE_BASE

    for layer in layers_eff:
        w_start = blobs.weights_cursor
        e_start = blobs.epilogue_cursor
        r_in1           = _resolve_alias_root(alias_parent, layer.inputs[0])
        r_out           = _resolve_alias_root(alias_parent, layer.output)
        in1_strided     = (r_in1 in strided_roots)
        out_strided     = (r_out in strided_roots)
        in1_pad64       = (r_in1 in pad64_roots)
        out_pad64       = (r_out in pad64_roots)
        in1_tb          = (r_in1 in tile_blocked_roots)
        out_tb          = (r_out in tile_blocked_roots)
        s1_stride       = _tensor_root_stride(layer.in_c, tn, in1_strided, in1_pad64)
        dst_stride      = _tensor_root_stride(layer.out_c, tn, out_strided, out_pad64)
        in_alloc        = arena_plan[layer.inputs[0]]
        out_alloc       = arena_plan[layer.output]
        in_off          = in_alloc.offset
        out_off         = out_alloc.offset
        out_dtype_field = (
            (int(layer.quant_scheme) << 8) |
            int(layer.out_dtype) |
            (LAYER_SPACE_IN_ONCHIP  if in_alloc.onchip  else 0) |
            (LAYER_SPACE_OUT_ONCHIP if out_alloc.onchip else 0)
        )
        pre_dt          = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype

        base_flags = LayerFlags.NONE
        if in1_strided:
            base_flags |= LayerFlags.STRIDED_IN
        if out_strided:
            base_flags |= LayerFlags.STRIDED_OUT
        if in1_pad64:
            base_flags |= LayerFlags.PAD64_IN
        if out_pad64:
            base_flags |= LayerFlags.PAD64_OUT
        if in1_tb:
            base_flags |= LayerFlags.TILE_BLOCKED_IN
        if out_tb:
            base_flags |= LayerFlags.TILE_BLOCKED_OUT

        sub_flags = SUBFLAG_PRE_LUT_UINT8 if (layer.fused_lut and layer.pre_lut_dtype == DType.UINT8) else 0

        if layer.op_type in (OpType.CONV2D, OpType.GEMM):
            groups        = max(1, int(layer.group)) if layer.op_type == OpType.CONV2D else 1
            c_out_g       = layer.out_c // groups
            n_pad_g       = align_up(c_out_g, tn)
            n_padded      = groups * n_pad_g
            is_w4         = layer.w_dtype in (DType.INT4, DType.UINT4)
            is_u4         = (layer.w_dtype == DType.UINT4)
            grp_sz        = int(layer.group_size)
            can_hw_linear = (not is_w4) or has_lowbit

            if grp_sz > 0:
                try:
                    validate_group_size(grp_sz, tk, w_dtype=layer.w_dtype)
                except ValueError as exc:
                    if not is_w4:
                        raise _capabilities.CapabilityError(
                            f"Layer '{layer.name}' GROUP_QUANT requires INT4/UINT4 weights, got {layer.w_dtype.name}.",
                            code=_capabilities.ERROR_CODE_UNSUPPORTED_DTYPE,
                            details={"layer": layer.name, "constraint": "UNSUPPORTED_GROUP_SIZE"},
                        ) from exc
                    raise _capabilities.CapabilityError(
                        f"Layer '{layer.name}' group_size={grp_sz} must be in {LOWBIT_GROUP_SIZES} "
                        f"and a multiple of tile_k={tk}.",
                        code=_capabilities.ERROR_CODE_HW_CAPS_MISMATCH,
                        details={"layer": layer.name, "constraint": "UNSUPPORTED_GROUP_SIZE"},
                    ) from exc

            eff_b_full   = np.broadcast_to(layer.effective_bias_i32, (layer.out_c,)) if layer.effective_bias_i32 is not None else None
            mult_full    = np.broadcast_to(layer.mult_i32, (layer.out_c,))           if layer.mult_i32 is not None           else None
            rsh_full     = np.broadcast_to(layer.rshift_u8, (layer.out_c,))          if layer.rshift_u8 is not None          else None
            wzp_s8_full  = np.broadcast_to(layer.w_zp_s8, (layer.out_c,))            if layer.w_zp_s8 is not None            else np.zeros((layer.out_c,), dtype=np.int8)
            wzp_raw_full = (
                np.broadcast_to(layer.w_zp_raw, (layer.out_c,))
                if layer.w_zp_raw is not None
                else (
                    np.full((layer.out_c,), 128, dtype=np.uint8) if layer.w_dtype == DType.UINT8
                    else (np.full((layer.out_c,), 8, dtype=np.uint8) if is_u4 else None)
                )
            )
            has_asym_wzp = (grp_sz == 0) and bool(np.any(wzp_s8_full != 0))
            needs_pw     = (
                layer.in_dtype == DType.UINT8 or
                layer.w_dtype == DType.UINT8 or
                pre_dt == DType.UINT8 or
                layer.fused_lut or
                (not is_w4 and has_asym_wzp)
            )
            can_hw_linear = can_hw_linear and ((not needs_pw) or has_pointwise)
            if can_hw_linear and needs_pw:
                req_features |= HWFeature.POINTWISE

            use_sp_im2col = can_hw_linear and _conv_can_use_spatial_im2col(
                layer, in1_strided, hw_config, in1_pad64, in1_tb
            )
            c_in_g        = layer.in_c // groups
            w_group_blobs = []
            epi_group_raw = []
            k_padded      = 0
            for g in range(groups):
                sl = slice(g * c_out_g, (g + 1) * c_out_g)
                wb_g, eb_g_bytes, k_pad_g, found_asym = _pack_linear_group(
                    layer, sl=sl, c_out_g=c_out_g, n_pad_g=n_pad_g, c_in_g=c_in_g,
                    use_sp_im2col=use_sp_im2col, hw_config=hw_config,
                    eff_b_full=eff_b_full, mult_full=mult_full, rsh_full=rsh_full,
                    wzp_s8_full=wzp_s8_full, wzp_raw_full=wzp_raw_full,
                )
                has_asym_wzp = has_asym_wzp or found_asym
                k_padded     = k_pad_g
                w_group_blobs.append(wb_g)
                epi_group_raw.append(eb_g_bytes)

            m_logical = layer.out_h * layer.out_w
            flags     = base_flags | LayerFlags.PER_CHANNEL_REQ
            res1_val  = 0
            if can_hw_linear:
                flags |= LayerFlags.HW_ACCELERATED
                if is_w4:
                    req_features |= HWFeature.LOWBIT
                m_padded     = align_up(m_logical, tm)
                needs_im2col = (not use_sp_im2col) and _conv_or_gemm_needs_im2col(
                    layer, in1_strided, hw_config, in1_pad64, in1_tb
                )
                if use_sp_im2col:
                    flags        |= LayerFlags.SPATIAL_IM2COL
                    req_features |= HWFeature.SPATIAL2D
                elif needs_im2col:
                    flags |= LayerFlags.IM2COL_NEEDED
            else:
                m_padded     = m_logical
                needs_im2col = False

            if grp_sz > 0:
                flags   |= LayerFlags.GROUP_QUANT
                res1_val = int(round(math.log2(grp_sz)))
            elif has_asym_wzp:
                flags |= LayerFlags.ASYM_WEIGHT_ZP
            if layer.fused_lut:
                flags |= LayerFlags.FUSED_LUT

            w_pkg_off   = blobs.append_weights(b"".join(w_group_blobs))
            epi_pkg_off = blobs.append_epilogue(b"".join(epi_group_raw), layer)
            kh, kw      = layer.kernel_shape
            sh, sw      = layer.strides
            kp_u16, k_hi = LayerDesc.pack_kernel_ext(kh, kw, sh, sw)
            desc        = _build_layer_desc(
                layer,
                w_dtype          = layer.w_dtype,
                out_dtype_field  = out_dtype_field,
                flags            = flags,
                m_padded         = m_padded,
                n_padded         = n_padded,
                k_padded         = k_padded,
                in_off           = in_off,
                in2_off          = scratch_offset if needs_im2col else 0,
                out_off          = out_off,
                weight_pkg_off   = w_pkg_off,
                epilogue_pkg_off = epi_pkg_off,
                kernel_packed    = kp_u16,
                pads_packed      = LayerDesc.pack_pads(*layer.pads),
                reserved0        = _pack_dilations_byte(layer.dilations),
                reserved1        = (res1_val & 0x0F) | (k_hi & 0xF0),
                aux_u16          = groups if groups > 1 else 0,
                sub_flags        = sub_flags,
            )

        elif layer.op_type == OpType.DEPTHWISE_CONV2D:
            kh, kw       = layer.kernel_shape
            sh, sw       = layer.strides
            eff_b_full   = np.broadcast_to(layer.effective_bias_i32, (layer.out_c,))
            mult_full    = np.broadcast_to(layer.mult_i32, (layer.out_c,))
            rsh_full     = np.broadcast_to(layer.rshift_u8, (layer.out_c,))
            wzp_s8_full  = np.broadcast_to(layer.w_zp_s8, (layer.out_c,)) if layer.w_zp_s8 is not None else np.zeros((layer.out_c,), dtype=np.int8)
            wzp_raw_full = (
                np.broadcast_to(layer.w_zp_raw, (layer.out_c,))
                if layer.w_zp_raw is not None
                else (np.full((layer.out_c,), 128, dtype=np.uint8) if layer.w_dtype == DType.UINT8 else None)
            )
            has_asym_wzp  = bool(np.any(wzp_s8_full != 0))
            needs_pw      = (
                layer.in_dtype == DType.UINT8 or
                layer.w_dtype == DType.UINT8 or
                pre_dt == DType.UINT8 or
                has_asym_wzp or
                layer.fused_lut
            )

            w_packed_dw, n_padded = pack_depthwise_weights_to_tiles(
                layer.weights_nhwc_i8, kh=kh, kw=kw, tile_n=tn, w_zp_raw=wzp_raw_full,
            )
            w_pkg_off = blobs.append_weights(w_packed_dw.tobytes())

            eb_p, mu_p   = np.zeros((n_padded,), dtype=np.int32), np.zeros((n_padded,), dtype=np.int32)
            rs_p, wz_p   = np.zeros((n_padded,), dtype=np.uint8), np.zeros((n_padded,), dtype=np.int8)
            eb_p[:layer.out_c], mu_p[:layer.out_c] = eff_b_full, mult_full
            rs_p[:layer.out_c], wz_p[:layer.out_c] = rsh_full, wzp_s8_full
            epi_raw = b"".join(
                ChannelEpilogue(int(eb_p[c]), int(mu_p[c]), int(rs_p[c]), int(wz_p[c])).pack()
                for c in range(n_padded)
            )
            epi_pkg_off = blobs.append_epilogue(epi_raw, layer)

            can_hw = (
                has_spatial2d and
                ((not needs_pw) or has_pointwise) and
                _spatial_dw_or_pool_can_hw(layer, in1_strided, hw_config, in1_pad64)
            )
            flags  = base_flags | LayerFlags.PER_CHANNEL_REQ
            if can_hw:
                flags        |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.SPATIAL2D
                if needs_pw:
                    req_features |= HWFeature.POINTWISE
                m_padded      = align_up(layer.out_h * layer.out_w, tm)
            else:
                m_padded = layer.out_h * layer.out_w
            if has_asym_wzp:
                flags |= LayerFlags.ASYM_WEIGHT_ZP
            if layer.fused_lut:
                flags |= LayerFlags.FUSED_LUT

            kp_u16, k_hi = LayerDesc.pack_kernel_ext(kh, kw, sh, sw)
            desc = _build_layer_desc(
                layer,
                op_type          = OpType.DEPTHWISE_CONV2D,
                w_dtype          = layer.w_dtype,
                out_dtype_field  = out_dtype_field,
                flags            = flags,
                m_padded         = m_padded,
                n_padded         = n_padded,
                k_padded         = align_up(kh * kw, tk),
                in_off           = in_off,
                out_off          = out_off,
                weight_pkg_off   = w_pkg_off,
                epilogue_pkg_off = epi_pkg_off,
                kernel_packed    = kp_u16,
                pads_packed      = LayerDesc.pack_pads(*layer.pads),
                reserved0        = _pack_dilations_byte(layer.dilations),
                reserved1        = k_hi & 0xF0,
                aux_u16          = tn,
                sub_flags        = sub_flags,
            )

        elif layer.op_type == OpType.CONV_TRANSPOSE2D:
            sh, sw         = layer.strides
            pt, pl, pb, pr = layer.pads
            if layer.deconv_interleave:
                sub_flags |= SUBFLAG_DECONV_INTERLEAVE
                desc       = _build_layer_desc(
                    layer,
                    op_type         = OpType.CONV_TRANSPOSE2D,
                    act_type        = ActType.NONE,
                    out_dtype_field = out_dtype_field,
                    flags           = base_flags,
                    m_padded        = layer.out_h * layer.out_w,
                    n_padded        = dst_stride,
                    k_padded        = s1_stride,
                    in_off          = in_off,
                    out_off         = out_off,
                    pads_packed     = LayerDesc.pack_pads(pt, pl, 0, 0),
                    include_clamp   = False,
                    reserved1       = (((sh & 0xF) << 4) | (sw & 0xF)),
                    sub_flags       = sub_flags,
                )
            else:
                kh, kw       = layer.kernel_shape
                groups       = max(1, int(layer.group))
                is_w4        = layer.w_dtype in (DType.INT4, DType.UINT4)
                is_u4        = (layer.w_dtype == DType.UINT4)
                grp_sz       = int(layer.group_size)
                eff_b_full   = np.broadcast_to(layer.effective_bias_i32, (layer.out_c,))
                mult_full    = np.broadcast_to(layer.mult_i32, (layer.out_c,))
                rsh_full     = np.broadcast_to(layer.rshift_u8, (layer.out_c,))
                wzp_s8_full  = np.broadcast_to(layer.w_zp_s8, (layer.out_c,)) if layer.w_zp_s8 is not None else np.zeros((layer.out_c,), dtype=np.int8)
                has_asym_wzp = (grp_sz == 0) and bool(np.any(wzp_s8_full != 0))

                if is_w4:
                    w_val = layer.weights_nhwc_i8.astype(np.uint8 if is_u4 else np.int8)
                    if grp_sz > 0:
                        if grp_sz not in LOWBIT_GROUP_SIZES:
                            raise ValueError(f"Unsupported ConvTranspose group_size={grp_sz}.")
                        k_per_oc = kh * kw * (layer.in_c // groups)
                        num_grps = (k_per_oc + grp_sz - 1) // grp_sz
                        gm_all   = np.asarray(layer.g_mult_u16, dtype=np.int32)
                        gz_all   = np.asarray(layer.g_wzp_s8, dtype=np.int32) if layer.g_wzp_s8 is not None else np.zeros_like(gm_all, dtype=np.int32)
                        oc_blobs = []
                        for oc in range(layer.out_c):
                            hdr_words = ((gm_all[oc, :num_grps] & 0x03FF) | ((gz_all[oc, :num_grps] & 0x3F) << 10)).astype("<u2")
                            oc_blobs.append(hdr_words.tobytes() + pack_int4_nibbles(w_val[oc], is_uint4=is_u4).tobytes())
                        w_raw_bytes = b"".join(oc_blobs)
                    else:
                        w_raw_bytes = pack_int4_nibbles(w_val, is_uint4=is_u4).tobytes()
                else:
                    w_raw_bytes = np.ascontiguousarray(layer.weights_nhwc_i8.view(np.int8)).tobytes()

                w_pkg_off = blobs.append_weights(w_raw_bytes)
                epi_raw   = b"".join(
                    ChannelEpilogue(int(eff_b_full[c]), int(mult_full[c]), int(rsh_full[c]), int(wzp_s8_full[c])).pack()
                    for c in range(layer.out_c)
                )
                epi_pkg_off = blobs.append_epilogue(epi_raw, layer)

                flags = base_flags | LayerFlags.PER_CHANNEL_REQ
                if grp_sz > 0:
                    flags |= LayerFlags.GROUP_QUANT
                elif has_asym_wzp:
                    flags |= LayerFlags.ASYM_WEIGHT_ZP
                if layer.fused_lut:
                    flags |= LayerFlags.FUSED_LUT

                desc = _build_layer_desc(
                    layer,
                    op_type          = OpType.CONV_TRANSPOSE2D,
                    w_dtype          = layer.w_dtype,
                    out_dtype_field  = out_dtype_field,
                    flags            = flags,
                    m_padded         = layer.out_h * layer.out_w,
                    n_padded         = dst_stride,
                    k_padded         = kh * kw * (layer.in_c // groups),
                    in_off           = in_off,
                    out_off          = out_off,
                    weight_pkg_off   = w_pkg_off,
                    epilogue_pkg_off = epi_pkg_off,
                    kernel_packed    = LayerDesc.pack_kernel(kh, kw, sh, sw),
                    pads_packed      = LayerDesc.pack_pads(pt, pl, pb, pr),
                    reserved0        = _pack_dilations_byte(layer.dilations),
                    reserved1        = int(round(math.log2(grp_sz))) if grp_sz > 0 else 0,
                    aux_u16          = groups if groups > 1 else 0,
                    sub_flags        = sub_flags,
                )

        elif layer.op_type in (
            OpType.MAXPOOL2D,
            OpType.AVGPOOL2D,
            OpType.GLOBAL_AVGPOOL2D,
            OpType.GLOBAL_MAXPOOL2D,
        ):
            kh, kw         = layer.kernel_shape
            sh, sw         = layer.strides
            pt, pl, pb, pr = layer.pads
            if not layer.count_include_pad and (pt, pl, pb, pr) != (0, 0, 0, 0):
                sub_flags |= SUBFLAG_POOL_EXCLUDE_PAD

            needs_pw = (layer.in_dtype == DType.UINT8 or pre_dt == DType.UINT8 or layer.fused_lut)
            can_hw   = (
                has_spatial2d and
                ((not needs_pw) or has_pointwise) and
                _spatial_dw_or_pool_can_hw(layer, in1_strided, hw_config, in1_pad64)
            )
            if can_hw and needs_pw:
                req_features |= HWFeature.POINTWISE

            pool_needs_requant = (
                layer.op_type in (OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D) or
                layer.in_zp != layer.out_zp or
                layer.in_dtype != pre_dt or
                not np.isclose(layer.in1_scale, layer.out_scale)
            )
            raw_epi = b""
            if pool_needs_requant:
                denom    = (kh * kw) if layer.op_type in (OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D) else 1
                m_s, r_s = quantize_multiplier((layer.in1_scale / layer.out_scale) / float(denom))
                raw_epi  = ChannelEpilogue(int(-denom * layer.in_zp), int(m_s), int(r_s)).pack()

            flags = base_flags
            if can_hw:
                flags        |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.SPATIAL2D
                m_padded      = align_up(layer.out_h * layer.out_w, tm)
                n_padded      = align_up(layer.out_c, tn)
            else:
                m_padded = layer.out_h * layer.out_w
                n_padded = dst_stride

            if layer.fused_lut:
                flags |= LayerFlags.FUSED_LUT

            if layer.op_type in (OpType.GLOBAL_AVGPOOL2D, OpType.GLOBAL_MAXPOOL2D):
                kp_u16, k_hi = 0, 0
            else:
                kp_u16, k_hi = LayerDesc.pack_kernel_ext(kh, kw, sh, sw)

            # Hardware `EpilogueParamBuffer` bursts one full `tile_n`-record bank
            # (`tile_n * 12 B`, zero-padded to 64 B alignment) for non-per-channel pool tiles even
            # though only record 0 is broadcast. Reserve that span so pool epilogue BOs never
            # under-allocate versus the DMA burst; fused-LUT pools keep their existing 64 B LUT
            # offset contract with `plan_emitter._emit_pool` / `litenpu_cpu_step.c`.
            pool_epi_min = (
                int(tn) * int(ChannelEpilogue.SIZE_BYTES)
                if (can_hw and (raw_epi or layer.fused_lut)) else 0
            )
            epi_pkg_off = (
                blobs.append_epilogue(raw_epi, layer, min_bytes=pool_epi_min)
                if (raw_epi or layer.fused_lut) else 0
            )
            desc        = _build_layer_desc(
                layer,
                out_dtype_field  = out_dtype_field,
                flags            = flags,
                m_padded         = m_padded,
                n_padded         = n_padded,
                k_padded         = layer.in_c,
                in_off           = in_off,
                out_off          = out_off,
                epilogue_pkg_off = epi_pkg_off,
                kernel_packed    = kp_u16,
                pads_packed      = LayerDesc.pack_pads(pt, pl, pb, pr),
                reserved0        = _pack_dilations_byte(layer.dilations),
                reserved1        = (1 if pool_needs_requant else 0) | (k_hi & 0xF0),
                sub_flags        = sub_flags,
            )

        elif layer.op_type == OpType.FLATTEN_RESHAPE:
            root_has_layout_flag = bool(
                in1_strided or out_strided or in1_pad64 or out_pad64
                or in1_tb or out_tb
            )
            in_place_alias = _flatten_reshape_in_place_alias(
                layer,
                in_off=in_off,
                out_off=out_off,
                in_onchip=in_alloc.onchip,
                out_onchip=out_alloc.onchip,
                s1_stride=s1_stride,
                dst_stride=dst_stride,
                root_has_layout_flag=root_has_layout_flag,
                producer_desc=desc_producers.get(str(layer.inputs[0])),
            )
            desc = _build_layer_desc(
                layer,
                op_type         = OpType.FLATTEN_RESHAPE,
                act_type        = ActType.NONE,
                out_dtype_field = out_dtype_field,
                flags           = (
                    LayerFlags.IN_PLACE_ALIAS
                    if in_place_alias
                    else LayerFlags.NONE
                ),
                m_padded        = layer.out_h * layer.out_w,
                n_padded        = layer.out_c,
                k_padded        = layer.in_c,
                in_off          = in_off,
                out_off         = out_off,
                include_clamp   = False,
            )

        elif layer.op_type in (OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL):
            r_in2       = _resolve_alias_root(alias_parent, layer.inputs[1])
            in2_strided = (r_in2 in strided_roots)
            in2_pad64   = (r_in2 in pad64_roots)
            in2_tb      = (r_in2 in tile_blocked_roots)
            s2_stride   = _tensor_root_stride(layer.in_c, tn, in2_strided, in2_pad64)
            in2_alloc   = arena_plan[layer.inputs[1]]
            in2_off     = in2_alloc.offset
            if in2_alloc.onchip:
                out_dtype_field |= LAYER_SPACE_IN2_ONCHIP

            if layer.in2_dtype == DType.UINT8:
                sub_flags |= SUBFLAG_IN2_UINT8
            if in2_strided:
                sub_flags |= SUBFLAG_STRIDED_IN2

            flags = base_flags
            if layer.broadcast_in2:
                flags |= LayerFlags.BROADCAST_IN2
            if layer.fused_lut:
                flags |= LayerFlags.FUSED_LUT

            any_tb = in1_tb or in2_tb or out_tb
            if any_tb:
                tb_bytes = tile_blocked_alloc_bytes(layer.out_h * layer.out_w, layer.out_c, tm, tk)
                can_tb_hw = (
                    has_pointwise and
                    in1_tb and in2_tb and out_tb and
                    (not layer.broadcast_in2) and
                    (tn == tk) and
                    (layer.out_c > 0) and
                    (layer.out_c % tn == 0) and
                    (tb_bytes > 0) and
                    (tb_bytes % dma_bytes == 0)
                )
                if can_tb_hw:
                    flags        |= LayerFlags.HW_ACCELERATED
                    req_features |= HWFeature.POINTWISE
            else:
                can_flat = (
                    not layer.broadcast_in2 and
                    not in1_strided and not in2_strided and not out_strided and
                    not in1_pad64 and not in2_pad64 and not out_pad64
                )
                row_bytes_aligned = align_up(layer.out_c, dma_bytes)
                can_row_hw        = (
                    (s1_stride % dma_bytes == 0) and
                    (layer.broadcast_in2 or (s2_stride % dma_bytes == 0)) and
                    (dst_stride % dma_bytes == 0) and
                    row_bytes_aligned <= s1_stride and
                    (layer.broadcast_in2 or row_bytes_aligned <= s2_stride) and
                    row_bytes_aligned <= dst_stride
                )
                if has_pointwise and (can_row_hw or can_flat):
                    flags        |= LayerFlags.HW_ACCELERATED
                    req_features |= HWFeature.POINTWISE
                    if not can_row_hw and can_flat:
                        sub_flags |= SUBFLAG_FLAT_STREAM

            if layer.op_type == OpType.ELEMWISE_ADD:
                z1_s    = (int(layer.in_zp) - 128)  if layer.in_dtype == DType.UINT8  else int(layer.in_zp)
                z2_s    = (int(layer.in2_zp) - 128) if layer.in2_dtype == DType.UINT8 else int(layer.in2_zp)
                raw_epi = (
                    ChannelEpilogue(-z1_s, int(layer.mult_i32[0]), int(layer.rshift_u8[0])).pack() +
                    ChannelEpilogue(-z2_s, int(layer.mult_i32[1]), int(layer.rshift_u8[1])).pack()
                )
            else:
                raw_epi = ChannelEpilogue(0, int(layer.mult_i32[0]), int(layer.rshift_u8[0])).pack()

            epi_pkg_off = blobs.append_epilogue(raw_epi, layer, lut_align=64)
            desc        = _build_layer_desc(
                layer,
                w_dtype          = layer.in2_dtype,
                out_dtype_field  = out_dtype_field,
                flags            = flags,
                m_padded         = layer.out_h * layer.out_w,
                n_padded         = dst_stride,
                k_padded         = s1_stride,
                in_off           = in_off,
                in2_off          = in2_off,
                out_off          = out_off,
                epilogue_pkg_off = epi_pkg_off,
                reserved0        = R0_PAD64_IN2 if in2_pad64 else 0,
                reserved2        = layer.in2_zp & 0xFF,
                sub_flags        = sub_flags,
            )

        elif layer.op_type == OpType.LUT_ACT:
            assert layer.lut_bytes is not None and len(layer.lut_bytes) == 256
            epi_pkg_off = blobs.append_epilogue(layer.lut_bytes)
            flags       = base_flags
            if in1_tb or out_tb:
                tb_bytes = tile_blocked_alloc_bytes(layer.out_h * layer.out_w, layer.out_c, tm, tk)
                can_tb_hw = (
                    has_pointwise and
                    in1_tb and out_tb and
                    (tn == tk) and
                    (layer.out_c > 0) and
                    (layer.out_c % tn == 0) and
                    (tb_bytes > 0) and
                    (tb_bytes % dma_bytes == 0)
                )
                if can_tb_hw:
                    flags        |= LayerFlags.HW_ACCELERATED
                    req_features |= HWFeature.POINTWISE
            else:
                can_flat    = (not in1_strided) and (not out_strided) and (not in1_pad64) and (not out_pad64)
                can_row_hw  = (
                    (s1_stride % dma_bytes == 0) and
                    (dst_stride % dma_bytes == 0) and
                    align_up(layer.out_c, dma_bytes) <= s1_stride and
                    align_up(layer.out_c, dma_bytes) <= dst_stride
                )
                if has_pointwise and (can_row_hw or can_flat):
                    flags        |= LayerFlags.HW_ACCELERATED
                    req_features |= HWFeature.POINTWISE
                    if not can_row_hw and can_flat:
                        sub_flags |= SUBFLAG_FLAT_STREAM

            desc = _build_layer_desc(
                layer,
                op_type          = OpType.LUT_ACT,
                act_type         = ActType.NONE,
                out_dtype_field  = out_dtype_field,
                flags            = flags,
                m_padded         = layer.out_h * layer.out_w,
                n_padded         = dst_stride,
                k_padded         = s1_stride,
                in_off           = in_off,
                out_off          = out_off,
                epilogue_pkg_off = epi_pkg_off,
                sub_flags        = sub_flags,
            )

        elif layer.op_type == OpType.CONCAT:
            flags       = base_flags
            epi_pkg_off = 0
            if layer.fused_lut and layer.lut_bytes is not None:
                flags      |= LayerFlags.FUSED_LUT
                epi_pkg_off = blobs.append_epilogue(layer.lut_bytes)

            if layer.concat_axis == 0:
                sub_flags |= SUBFLAG_AXIS_H
                can_hw     = (
                    ((layer.aux_offset * layer.out_w * dst_stride) % dma_bytes == 0) and
                    (
                        (s1_stride == dst_stride == layer.in_c and ((layer.in_h * layer.in_w * layer.in_c) % dma_bytes == 0)) or
                        ((s1_stride % dma_bytes == 0) and (dst_stride % dma_bytes == 0) and align_up(layer.in_c, dma_bytes) <= dst_stride)
                    )
                )
            elif layer.concat_axis == 1:
                sub_flags |= SUBFLAG_AXIS_W
                can_hw     = (
                    layer.in_h <= 65535 and
                    s1_stride == layer.in_c and
                    dst_stride == layer.out_c and
                    ((layer.aux_offset * dst_stride) % dma_bytes == 0) and
                    ((layer.in_w * s1_stride) % dma_bytes == 0) and
                    ((layer.out_w * dst_stride) % dma_bytes == 0)
                )
            else:
                can_hw = (
                    (layer.aux_offset % dma_bytes == 0) and
                    (s1_stride % dma_bytes == 0) and
                    (dst_stride % dma_bytes == 0) and
                    (
                        (layer.in_c % dma_bytes == 0) or
                        ((out_strided or out_pad64) and (layer.aux_offset + layer.in_c == layer.out_c) and
                         (layer.aux_offset + align_up(layer.in_c, dma_bytes) <= dst_stride))
                    )
                )

            if has_pointwise and can_hw:
                flags        |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.POINTWISE

            desc = _build_layer_desc(
                layer,
                op_type          = OpType.CONCAT,
                out_dtype_field  = out_dtype_field,
                flags            = flags,
                m_padded         = layer.out_h * layer.out_w,
                n_padded         = dst_stride,
                k_padded         = s1_stride,
                in_off           = in_off,
                out_off          = out_off,
                epilogue_pkg_off = epi_pkg_off,
                aux_u16          = layer.aux_offset,
                sub_flags        = sub_flags,
            )

        elif layer.op_type == OpType.SLICE:
            h0, w0, c0 = layer.slice_starts
            hs, ws, cs = layer.slice_steps
            flags      = base_flags
            can_hw     = False
            if (hs, ws, cs) == (1, 1, 1):
                if c0 == 0 and layer.out_c == layer.in_c and s1_stride == dst_stride:
                    can_hw = (layer.out_h <= 65535) and ((s1_stride % dma_bytes) == 0)
                elif h0 == 0 and w0 == 0 and layer.out_h == layer.in_h and layer.out_w == layer.in_w:
                    row_b  = align_up(layer.out_c, dma_bytes)
                    can_hw = (
                        (c0 % dma_bytes == 0) and
                        (s1_stride % dma_bytes == 0) and
                        (dst_stride % dma_bytes == 0) and
                        (
                            (layer.out_c % dma_bytes == 0) or
                            ((out_strided or out_pad64) and (c0 + row_b <= s1_stride) and (row_b <= dst_stride))
                        )
                    )
            if has_pointwise and can_hw:
                flags        |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.POINTWISE

            desc = _build_layer_desc(
                layer,
                op_type         = OpType.SLICE,
                act_type        = ActType.NONE,
                out_dtype_field = out_dtype_field,
                flags           = flags,
                m_padded        = layer.out_h * layer.out_w,
                n_padded        = dst_stride,
                k_padded        = s1_stride,
                in_off          = in_off,
                out_off         = out_off,
                kernel_packed   = 0 if (hs, ws, cs) == (1, 1, 1) else LayerDesc.pack_kernel(hs, ws, cs, 1),
                pads_packed     = LayerDesc.pack_pads(h0 & 0xFF, w0 & 0xFF, (h0 >> 8) & 0xFF, (w0 >> 8) & 0xFF),
                include_clamp   = False,
                aux_u16         = c0,
                sub_flags       = sub_flags,
            )

        elif layer.op_type == OpType.PAD:
            pc0, pc1 = layer.pad_channels
            flags    = base_flags
            can_hw   = (
                layer.pad_mode == PAD_MODE_CONSTANT and
                pc0 == 0 and pc1 == 0 and
                layer.out_h <= 65535 and
                s1_stride == dst_stride and
                (s1_stride % dma_bytes == 0)
            )
            if has_pointwise and can_hw:
                flags        |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.POINTWISE

            desc = _build_layer_desc(
                layer,
                op_type         = OpType.PAD,
                act_type        = ActType.NONE,
                out_dtype_field = out_dtype_field,
                flags           = flags,
                m_padded        = layer.out_h * layer.out_w,
                n_padded        = dst_stride,
                k_padded        = s1_stride,
                in_off          = in_off,
                out_off         = out_off,
                pads_packed     = LayerDesc.pack_pads(*layer.pads),
                include_clamp   = False,
                reserved0       = int(layer.pad_mode) & 0xFF,
                reserved2       = layer.pad_value & 0xFF,
                aux_u16         = pc0,
                sub_flags       = sub_flags,
            )

        elif layer.op_type == OpType.RESIZE_NEAREST:
            sh, sw = layer.resize_scales
            flags  = base_flags
            can_hw = (
                1 <= sh <= 15 and
                1 <= sw <= 15 and
                layer.in_h <= 65535 and
                layer.in_w <= 65535 and
                s1_stride == dst_stride and
                (s1_stride % dma_bytes == 0) and
                s1_stride <= int(hw_config.resize_max_pixel_bytes)
            )
            if has_pointwise and can_hw:
                flags        |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.POINTWISE

            desc = _build_layer_desc(
                layer,
                op_type         = OpType.RESIZE_NEAREST,
                act_type        = ActType.NONE,
                out_dtype_field = out_dtype_field,
                flags           = flags,
                m_padded        = layer.out_h * layer.out_w,
                n_padded        = dst_stride,
                k_padded        = s1_stride,
                in_off          = in_off,
                out_off         = out_off,
                include_clamp   = False,
                reserved1       = (((sh & 0xF) << 4) | (sw & 0xF)) if (sh <= 15 and sw <= 15) else 0,
                sub_flags       = sub_flags,
            )

        elif layer.op_type == OpType.RESIZE_BILINEAR:
            needs_req = (
                layer.in_zp != layer.out_zp or
                layer.in_dtype != layer.out_dtype or
                not np.isclose(layer.in1_scale, layer.out_scale) or
                layer.act_type != ActType.NONE
            )
            epi_pkg_off = 0
            if needs_req:
                m_s, r_s    = quantize_multiplier(float(layer.in1_scale) / float(layer.out_scale))
                epi_pkg_off = blobs.append_epilogue(ChannelEpilogue(-int(layer.in_zp), int(m_s), int(r_s)).pack())
            desc = _build_layer_desc(
                layer,
                op_type          = OpType.RESIZE_BILINEAR,
                out_dtype_field  = out_dtype_field,
                flags            = base_flags,
                m_padded         = layer.out_h * layer.out_w,
                n_padded         = dst_stride,
                k_padded         = s1_stride,
                in_off           = in_off,
                out_off          = out_off,
                epilogue_pkg_off = epi_pkg_off,
                reserved0        = int(layer.resize_mode) & 0xFF,
                reserved1        = 1 if needs_req else 0,
                sub_flags        = sub_flags,
            )

        elif layer.op_type == OpType.DEPTH_TO_SPACE:
            desc = _build_layer_desc(
                layer,
                op_type         = OpType.DEPTH_TO_SPACE,
                act_type        = ActType.NONE,
                out_dtype_field = out_dtype_field,
                flags           = base_flags,
                m_padded        = layer.out_h * layer.out_w,
                n_padded        = dst_stride,
                k_padded        = s1_stride,
                in_off          = in_off,
                out_off         = out_off,
                include_clamp   = False,
                reserved0       = int(layer.aux_offset) & 0xFF,
                reserved1       = int(layer.group) & 0xFF,
                aux_u16         = int(layer.group),
                sub_flags       = sub_flags,
            )

        elif layer.op_type == OpType.GATHER:
            m_rows    = layer.out_h * layer.out_w
            row_bytes = align_up(layer.out_c, dma_bytes)
            can_hw    = _gather_can_hw(layer, in1_strided, out_strided, hw_config, in1_pad64, out_pad64)
            flags     = base_flags
            in2_off   = 0
            w_pkg_off = 0
            res0_gath = 0

            if layer.weights_nhwc_i8 is not None:
                res0_gath |= GATHER_R0_WEIGHT_TABLE
                flags     &= ~(LayerFlags.STRIDED_IN | LayerFlags.PAD64_IN)
                w_mat      = layer.weights_nhwc_i8.view(np.uint8)
                v_rows     = int(layer.vocab_rows) if layer.vocab_rows > 0 else int(w_mat.shape[0])
                tbl_stride = row_bytes
                tbl_pad    = np.full((v_rows, tbl_stride), int(layer.out_zp) & 0xFF, dtype=np.uint8)
                tbl_pad[:, :layer.out_c] = w_mat[:v_rows, :layer.out_c]
                w_pkg_off  = blobs.append_weights(tbl_pad.tobytes())
                k_padded_g = tbl_stride
            elif layer.gather_indices_i32 is not None:
                res0_gath |= GATHER_R0_CONST_INDICES
                v_rows     = int(layer.vocab_rows) if layer.vocab_rows > 0 else (layer.in_h * layer.in_w)
                idx_bytes  = np.asarray(layer.gather_indices_i32, dtype="<i4").reshape(-1).tobytes()
                if len(idx_bytes) % dma_bytes != 0:
                    idx_bytes += b"\x00" * (align_up(len(idx_bytes), dma_bytes) - len(idx_bytes))
                w_pkg_off  = blobs.append_weights(idx_bytes)
                k_padded_g = s1_stride
            else:
                v_rows    = int(layer.vocab_rows) if layer.vocab_rows > 0 else (layer.in_h * layer.in_w)
                in2_alloc = arena_plan[layer.inputs[1]]
                in2_off   = in2_alloc.offset
                if in2_alloc.onchip:
                    out_dtype_field |= LAYER_SPACE_IN2_ONCHIP
                k_padded_g = s1_stride

            if has_pointwise and can_hw:
                flags        |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.POINTWISE
                n_padded      = dst_stride if (out_strided or out_pad64) else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_bytes)
            else:
                n_padded = dst_stride

            desc = _build_layer_desc(
                layer,
                op_type         = OpType.GATHER,
                act_type        = ActType.NONE,
                w_dtype         = layer.w_dtype,
                out_dtype_field = out_dtype_field,
                flags           = flags,
                m_padded        = min(65535, m_rows),
                n_padded        = n_padded,
                k_padded        = k_padded_g,
                in_off          = in_off,
                in2_off         = in2_off,
                out_off         = out_off,
                weight_pkg_off  = w_pkg_off,
                pads_packed     = v_rows & 0xFFFFFFFF,
                include_clamp   = False,
                reserved0       = res0_gath,
                sub_flags       = sub_flags,
            )

        elif layer.op_type == OpType.BATCHED_MATMUL:
            r_in2                                      = _resolve_alias_root(alias_parent, layer.inputs[1])
            batch, m_per, tot_m, b_cols, _, b_tot_rows = _bmm_dims(layer)
            in2_strided                                = (
                (r_in2 in strided_roots) or
                (b_tot_rows == 1 and align_up(b_cols, tn) > b_cols and (align_up(b_cols, tn) % dma_bytes) == 0)
            )
            in2_pad64 = (r_in2 in pad64_roots)
            in2_alloc = arena_plan[layer.inputs[1]]
            in2_off   = in2_alloc.offset
            if in2_alloc.onchip:
                out_dtype_field |= LAYER_SPACE_IN2_ONCHIP

            if layer.in2_dtype == DType.UINT8:
                sub_flags |= SUBFLAG_IN2_UINT8
            if in2_strided:
                sub_flags |= SUBFLAG_STRIDED_IN2

            b_dt     = layer.in2_dtype
            needs_pw = (layer.in_dtype == DType.UINT8 or b_dt == DType.UINT8 or pre_dt == DType.UINT8 or layer.fused_lut)

            k_padded  = align_up(layer.in_c, tk)
            n_padded  = align_up(layer.out_c, tn)
            can_hw    = ((not needs_pw) or has_pointwise) and _bmm_can_hw(
                layer, in1_strided, in2_strided, hw_config, in1_pad64, in2_pad64
            )
            if can_hw and needs_pw:
                req_features |= HWFeature.POINTWISE
            raw_b_arr = np.asarray(layer.raw_bias_i32, dtype=np.int32).reshape(-1) if layer.raw_bias_i32 is not None else np.zeros((1,), dtype=np.int32)
            mult_arr  = np.asarray(layer.mult_i32, dtype=np.int32).reshape(-1)
            rsh_arr   = np.asarray(layer.rshift_u8, dtype=np.uint8).reshape(-1)
            per_ch    = (layer.out_c > 1) and (
                int(np.unique(mult_arr).size) > 1 or
                int(np.unique(rsh_arr).size) > 1 or
                int(np.unique(raw_b_arr).size) > 1
            )

            za_s8        = (int(layer.in_zp) - 128)  if layer.in_dtype == DType.UINT8 else int(layer.in_zp)
            zb_s8        = (int(layer.in2_zp) - 128) if b_dt == DType.UINT8           else int(layer.in2_zp)
            zp_bias_term = int(k_padded) * za_s8 * zb_s8

            if per_ch:
                n_epi                 = n_padded if can_hw else layer.out_c
                eb_vec                = np.zeros((n_epi,), dtype=np.int32)
                mu_vec                = np.zeros((n_epi,), dtype=np.int32)
                rs_vec                = np.zeros((n_epi,), dtype=np.uint8)
                rb_full               = np.broadcast_to(raw_b_arr, (layer.out_c,)).astype(np.int64)
                eb_vec[:layer.out_c]  = ((rb_full + zp_bias_term) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
                mu_vec[:layer.out_c]  = np.broadcast_to(mult_arr, (layer.out_c,))
                rs_vec[:layer.out_c]  = np.broadcast_to(rsh_arr, (layer.out_c,))
                epi_raw               = b"".join(
                    ChannelEpilogue(int(eb_vec[c]), int(mu_vec[c]), int(rs_vec[c]), 0).pack()
                    for c in range(n_epi)
                )
            else:
                u32_b0  = (int(raw_b_arr[0]) + zp_bias_term) & 0xFFFFFFFF
                eff_b0  = u32_b0 - (1 << 32) if u32_b0 >= (1 << 31) else u32_b0
                epi_raw = ChannelEpilogue(int(eff_b0), int(mult_arr[0]), int(rsh_arr[0]), 0).pack()

            epi_pkg_off = blobs.append_epilogue(epi_raw, layer)
            flags       = base_flags
            if can_hw:
                flags        |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.TRANSFORMER
                m_pad_per     = align_up(m_per, tm)
                m_padded      = (batch * m_pad_per) if (batch * m_pad_per) <= 65535 else m_pad_per
            else:
                m_padded = min(65535, tot_m)
            if per_ch:
                flags |= LayerFlags.PER_CHANNEL_REQ
            if layer.broadcast_in2:
                flags |= LayerFlags.BROADCAST_IN2
            if layer.transpose_b:
                flags |= LayerFlags.TRANSPOSE_B
            if layer.fused_lut:
                flags |= LayerFlags.FUSED_LUT

            kv_rep = max(1, int(layer.kv_head_repeat))
            desc = _build_layer_desc(
                layer,
                op_type          = OpType.BATCHED_MATMUL,
                w_dtype          = b_dt,
                out_dtype_field  = out_dtype_field,
                flags            = flags,
                m_padded         = m_padded,
                n_padded         = n_padded,
                k_padded         = k_padded,
                in_off           = in_off,
                in2_off          = in2_off,
                out_off          = out_off,
                epilogue_pkg_off = epi_pkg_off,
                kernel_packed    = kv_rep if kv_rep > 1 else 0,
                reserved0        = R0_PAD64_IN2 if in2_pad64 else 0,
                reserved2        = layer.in2_zp & 0xFF,
                aux_u16          = batch,
                sub_flags        = sub_flags,
            )

        elif layer.op_type == OpType.TRANSPOSE_2D:
            batch       = max(1, int(layer.batch_count))
            needs_pw_dt = (layer.in_dtype == DType.UINT8 or layer.out_dtype == DType.UINT8)
            can_hw      = _transpose_can_hw(layer, in1_strided, out_strided, hw_config, in1_pad64, out_pad64)
            flags       = base_flags
            if can_hw:
                flags        |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.TRANSFORMER if layer.transpose_subop == TRANSPOSE_SUBOP_MAT2D else HWFeature.POINTWISE
                if needs_pw_dt:
                    req_features |= HWFeature.POINTWISE

            if layer.transpose_subop == TRANSPOSE_SUBOP_MAT2D:
                m_r        = layer.out_c
                hw_out_str = (
                    dst_stride
                    if ((out_strided or out_pad64) and dst_stride >= align_up(m_r, tm) and (dst_stride % dma_bytes) == 0)
                    else align_up(m_r, tm)
                )
                m_padded = min(65535, batch * align_up(m_r, tm)) if can_hw else min(65535, layer.out_h * layer.out_w)
                n_padded = hw_out_str                            if can_hw else dst_stride
            else:
                m_padded = min(65535, layer.out_h * layer.out_w)
                n_padded = dst_stride

            desc = _build_layer_desc(
                layer,
                op_type         = OpType.TRANSPOSE_2D,
                act_type        = ActType.NONE,
                out_dtype_field = out_dtype_field,
                flags           = flags,
                m_padded        = m_padded,
                n_padded        = n_padded,
                k_padded        = s1_stride,
                in_off          = in_off,
                out_off         = out_off,
                reserved0       = int(layer.transpose_subop) & 0xFF,
                aux_u16         = batch,
                sub_flags       = sub_flags,
            )

        elif layer.op_type in (OpType.LAYERNORM, OpType.RMSNORM):
            is_rms   = (layer.op_type == OpType.RMSNORM)
            needs_pw = (layer.in_dtype == DType.UINT8 or pre_dt == DType.UINT8 or layer.fused_lut)

            if layer.gamma_q16 is not None:
                eps_q16   = int(layer.eps_q16)
                gamma_q16 = np.broadcast_to(np.asarray(layer.gamma_q16, dtype=np.int32).reshape(-1), (layer.in_c,))
                beta_q16  = (
                    None
                    if is_rms
                    else (
                        np.broadcast_to(np.asarray(layer.beta_q16, dtype=np.int32).reshape(-1), (layer.in_c,))
                        if layer.beta_q16 is not None else np.zeros((layer.in_c,), dtype=np.int32)
                    )
                )
            else:
                eps_v = layer.norm_eps if layer.norm_eps != 1e-5 else layer.eps
                eps_q16, gamma_q16, beta_q16 = compute_norm_epilogue_params(
                    in_scale     = layer.in1_scale,
                    out_scale    = layer.out_scale,
                    eps          = eps_v,
                    gamma        = layer.norm_gamma,
                    beta         = None if is_rms else layer.norm_beta,
                    num_channels = layer.in_c,
                )

            per_ch = (layer.in_c > 1) and (
                int(np.unique(gamma_q16).size) > 1 or
                (beta_q16 is not None and int(np.unique(beta_q16).size) > 1)
            )
            raw_epi = pack_norm_epilogue_records(
                eps_q16=eps_q16, gamma_q16=gamma_q16, beta_q16=None if is_rms else beta_q16,
                per_channel=per_ch, align=1,
            )
            epi_pkg_off = blobs.append_epilogue(raw_epi, layer)

            m_rows    = layer.out_h * layer.out_w
            row_bytes = align_up(layer.in_c, dma_bytes)
            can_hw    = ((not needs_pw) or has_pointwise) and _norm_or_softmax_can_hw(
                layer, in1_strided, out_strided, hw_config, in1_pad64, out_pad64
            )
            flags     = base_flags
            if per_ch:
                flags |= LayerFlags.PER_CHANNEL_REQ
            if layer.fused_lut:
                flags |= LayerFlags.FUSED_LUT
            if can_hw:
                flags        |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.TRANSFORMER
                if needs_pw:
                    req_features |= HWFeature.POINTWISE
                n_padded      = dst_stride if (out_strided or out_pad64) else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_bytes)
            else:
                n_padded = dst_stride

            desc = _build_layer_desc(
                layer,
                out_dtype_field  = out_dtype_field,
                flags            = flags,
                m_padded         = min(65535, m_rows),
                n_padded         = n_padded,
                k_padded         = s1_stride,
                in_off           = in_off,
                out_off          = out_off,
                epilogue_pkg_off = epi_pkg_off,
                sub_flags        = sub_flags,
            )

        elif layer.op_type == OpType.SOFTMAX:
            needs_pw = (layer.in_dtype == DType.UINT8 or pre_dt == DType.UINT8 or layer.fused_lut)
            exp_mult_arr, exp_shift_arr = quantize_multiplier(float(layer.in1_scale) * 32.0)
            inv_out_q16                 = max(1, int(math.floor((1.0 / float(layer.out_scale)) * 65536.0 + 0.5)))
            inv_i32                     = inv_out_q16 if inv_out_q16 < (1 << 31) else (inv_out_q16 - (1 << 32))
            raw_epi                     = ChannelEpilogue(int(inv_i32), int(exp_mult_arr), int(exp_shift_arr)).pack()
            epi_pkg_off                 = blobs.append_epilogue(raw_epi, layer)

            m_rows    = layer.out_h * layer.out_w
            row_bytes = align_up(layer.in_c, dma_bytes)
            can_hw    = ((not needs_pw) or has_pointwise) and _norm_or_softmax_can_hw(
                layer, in1_strided, out_strided, hw_config, in1_pad64, out_pad64
            )
            flags     = base_flags
            if layer.fused_lut:
                flags |= LayerFlags.FUSED_LUT
            if can_hw:
                flags        |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.TRANSFORMER
                if needs_pw:
                    req_features |= HWFeature.POINTWISE
                n_padded      = dst_stride if (out_strided or out_pad64) else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_bytes)
            else:
                n_padded = dst_stride

            c_base_sm = min(layer.in_c, max(1, int(layer.causal_base))) if layer.causal_mask else 0
            desc = _build_layer_desc(
                layer,
                op_type          = OpType.SOFTMAX,
                act_type         = ActType.NONE,
                out_dtype_field  = out_dtype_field,
                flags            = flags,
                m_padded         = min(65535, m_rows),
                n_padded         = n_padded,
                k_padded         = s1_stride,
                in_off           = in_off,
                out_off          = out_off,
                epilogue_pkg_off = epi_pkg_off,
                reserved0        = SOFTMAX_R0_CAUSAL_MASK if layer.causal_mask else 0,
                aux_u16          = c_base_sm,
                sub_flags        = sub_flags,
            )

        elif layer.op_type == OpType.GROUPNORM:
            if layer.gamma_q16 is not None:
                eps_q16   = int(layer.eps_q16)
                gamma_q16 = np.broadcast_to(np.asarray(layer.gamma_q16, dtype=np.int32).reshape(-1), (layer.out_c,))
                beta_q16  = (
                    np.broadcast_to(np.asarray(layer.beta_q16, dtype=np.int32).reshape(-1), (layer.out_c,))
                    if layer.beta_q16 is not None else np.zeros((layer.out_c,), dtype=np.int32)
                )
            else:
                eps_v = layer.norm_eps if layer.norm_eps != 1e-5 else layer.eps
                eps_q16, gamma_q16, beta_q16 = compute_norm_epilogue_params(
                    in_scale     = layer.in1_scale,
                    out_scale    = layer.out_scale,
                    eps          = eps_v,
                    gamma        = layer.norm_gamma,
                    beta         = layer.norm_beta,
                    num_channels = layer.out_c,
                )
            gn_hdr  = struct.pack("<iiii", int(eps_q16), 0, 0, 0)
            gn_body = np.column_stack([
                gamma_q16.astype(np.int32),
                beta_q16.astype(np.int32),
            ]).astype("<i4").tobytes()
            w_pkg_off = blobs.append_weights(gn_hdr + gn_body)
            desc = _build_layer_desc(
                layer,
                op_type         = OpType.GROUPNORM,
                out_dtype_field = out_dtype_field,
                flags           = base_flags,
                m_padded        = layer.out_h * layer.out_w,
                n_padded        = dst_stride,
                k_padded        = s1_stride,
                in_off          = in_off,
                out_off         = out_off,
                weight_pkg_off  = w_pkg_off,
                aux_u16         = max(1, int(layer.group)),
                sub_flags       = sub_flags,
            )

        elif layer.op_type == OpType.REDUCE_OP:
            eff_b = int(layer.effective_bias_i32.reshape(-1)[0]) if layer.effective_bias_i32 is not None else -int(layer.in_zp)
            m_s   = int(layer.mult_i32.reshape(-1)[0])           if layer.mult_i32 is not None           else (1 << 30)
            r_s   = int(layer.rshift_u8.reshape(-1)[0])          if layer.rshift_u8 is not None          else 30
            epi_pkg_off = blobs.append_epilogue(ChannelEpilogue(eff_b, m_s, r_s).pack())
            desc = _build_layer_desc(
                layer,
                op_type          = OpType.REDUCE_OP,
                out_dtype_field  = out_dtype_field,
                flags            = base_flags,
                m_padded         = layer.out_h * layer.out_w,
                n_padded         = dst_stride,
                k_padded         = s1_stride,
                in_off           = in_off,
                out_off          = out_off,
                epilogue_pkg_off = epi_pkg_off,
                reserved0        = int(layer.reduce_mode) & 0xFF,
                reserved1        = int(layer.reduce_axis_mask) & 0xFF,
                sub_flags        = sub_flags,
            )

        elif layer.op_type == OpType.WHERE_SELECT:
            x_is_sc = bool(layer.where_scalar_flags & 1)
            y_is_sc = bool(layer.where_scalar_flags & 2)
            ptr_idx = 1
            if not x_is_sc:
                x_name = layer.inputs[ptr_idx]
                ptr_idx += 1
                r_x      = _resolve_alias_root(alias_parent, x_name)
                x_alloc  = arena_plan[x_name]
                x_off    = x_alloc.offset
                x_stride = _tensor_root_stride(tensors_eff[x_name].shape_nhwc[2], tn, r_x in strided_roots, r_x in pad64_roots)
            else:
                x_off, x_stride = 0, 0
            if not y_is_sc:
                y_name = layer.inputs[ptr_idx]
                ptr_idx += 1
                r_y      = _resolve_alias_root(alias_parent, y_name)
                y_alloc  = arena_plan[y_name]
                y_off    = y_alloc.offset
                y_stride = _tensor_root_stride(tensors_eff[y_name].shape_nhwc[2], tn, r_y in strided_roots, r_y in pad64_roots)
            else:
                y_off, y_stride = 0, 0

            epi_parts: list[bytes] = []
            w_sub = 0
            if layer.where_x_lut is not None:
                w_sub |= 1
                epi_parts.append(layer.where_x_lut)
            if layer.where_y_lut is not None:
                w_sub |= 2
                epi_parts.append(layer.where_y_lut)
            epi_pkg_off = blobs.append_epilogue(b"".join(epi_parts)) if epi_parts else 0
            if int(x_stride) > 0xFFFF:
                raise ValueError(
                    f"WHERE_SELECT layer '{layer.name}' x_stride={x_stride} exceeds 16-bit kernel_packed limit (65535)."
                )
            desc = _build_layer_desc(
                layer,
                op_type          = OpType.WHERE_SELECT,
                out_dtype_field  = out_dtype_field,
                flags            = base_flags,
                m_padded         = layer.out_h * layer.out_w,
                n_padded         = dst_stride,
                k_padded         = s1_stride,
                kernel_packed    = int(x_stride) & 0xFFFF,
                in_off           = in_off,
                in2_off          = x_off,
                out_off          = out_off,
                weight_pkg_off   = y_stride,
                epilogue_pkg_off = epi_pkg_off,
                pads_packed      = y_off & 0xFFFFFFFF,
                reserved0        = int(layer.where_scalar_flags) & 0xFF,
                reserved1        = int(layer.where_x_scalar) & 0xFF,
                reserved2        = int(layer.where_y_scalar) & 0xFF,
                aux_u16          = int(layer.where_bcast_mask) & 0xFFFF,
                sub_flags        = w_sub,
            )

        elif layer.op_type == OpType.PRELU:
            assert layer.prelu_slopes_q16 is not None
            slopes_bytes = np.asarray(layer.prelu_slopes_q16, dtype="<i4").reshape(layer.out_c).tobytes()
            w_pkg_off    = blobs.append_weights(slopes_bytes)
            eff_b        = int(layer.effective_bias_i32.reshape(-1)[0]) if layer.effective_bias_i32 is not None else -int(layer.in_zp)
            m_pos        = int(layer.mult_i32.reshape(-1)[0])
            r_pos        = int(layer.rshift_u8.reshape(-1)[0])
            epi_pkg_off  = blobs.append_epilogue(ChannelEpilogue(eff_b, m_pos, r_pos).pack())
            desc = _build_layer_desc(
                layer,
                op_type          = OpType.PRELU,
                out_dtype_field  = out_dtype_field,
                flags            = base_flags,
                m_padded         = layer.out_h * layer.out_w,
                n_padded         = dst_stride,
                k_padded         = s1_stride,
                in_off           = in_off,
                out_off          = out_off,
                weight_pkg_off   = w_pkg_off,
                epilogue_pkg_off = epi_pkg_off,
                sub_flags        = sub_flags,
            )

        elif layer.op_type == OpType.ARGMAX:
            desc = _build_layer_desc(
                layer,
                op_type         = OpType.ARGMAX,
                act_type        = ActType.NONE,
                out_dtype_field = out_dtype_field,
                flags           = base_flags & (LayerFlags.STRIDED_IN | LayerFlags.PAD64_IN),
                m_padded        = layer.in_h * layer.in_w,
                n_padded        = 1,
                k_padded        = s1_stride,
                in_off          = in_off,
                out_off         = out_off,
                include_clamp   = False,
                include_zp      = False,
            )

        else:
            raise _capabilities.CapabilityError(
                f"Cannot lower unsupported OpType {layer.op_type}.",
                code=_capabilities.ERROR_CODE_UNSUPPORTED_OP,
                details={"layer": layer.name, "op_type": str(layer.op_type)},
            )

        layer_descs.append(desc)
        desc_producers[str(layer.output)] = desc
        layer_names.append(layer.name)
        layer_input_names.append(tuple(str(n) for n in layer.inputs))
        layer_output_names.append(str(layer.output))
        layer_source_op_indices.append(int(getattr(layer, "source_op_index", 0xFFFF)))
        layer_weight_ranges.append((int(w_start), int(blobs.weights_cursor - w_start)))
        layer_epilogue_ranges.append((int(e_start), int(blobs.epilogue_cursor - e_start)))

    missing_req = _capabilities.missing_features(req_features, hw_config.features)
    if int(missing_req) != 0:
        raise _capabilities.CapabilityError(
            f"Compiled model requires HWFeature {HWFeature.format_expr(req_features)!r}, "
            f"which exceeds target HardwareConfig features {hw_config.features_expr!r}.",
            code=_capabilities.ERROR_CODE_HW_CAPS_MISMATCH,
            details={
                "required_features": int(req_features),
                "available_features": int(hw_config.features),
                "missing_features": int(missing_req),
                "constraint": "required_features_exceed_target",
            },
        )

    def _is_nchw_4d_tensor(t_obj: TensorIR) -> bool:
        return t_obj.orig_nchw_shape is not None and (
            t_obj.logical_shape is None or len(t_obj.logical_shape) == 4
        )

    def _is_ncl_3d_tensor(t_obj: TensorIR) -> bool:
        if t_obj.nchw_flattened_cs:
            return t_obj.logical_shape is not None and len(t_obj.logical_shape) == 3
        return (
            t_obj.orig_nchw_shape is not None and
            t_obj.logical_shape is not None and
            len(t_obj.logical_shape) == 3
        )

    # Track 3D tensors whose DDR storage stays [1, L, C] (`NLC`) while `logical_shape` is
    # `[1, C, L]` (`NCL`), without misclassifying genuine 3D sequence tensors `[B, S, C]`.
    ncl_3d_tensors: set[str] = {
        tn for tn, tobj in tensors_eff.items() if _is_ncl_3d_tensor(tobj)
    }
    for layer in layers_eff:
        if not layer.inputs or layer.output not in tensors_eff:
            continue
        t_out = tensors_eff[layer.output]
        if _is_ncl_3d_tensor(t_out):
            ncl_3d_tensors.add(layer.output)
            continue
        if (
            t_out.orig_nchw_shape is not None or
            t_out.logical_shape is None or
            len(t_out.logical_shape) != 3
        ):
            continue
        t_in = tensors_eff.get(layer.inputs[0])
        if t_in is None:
            continue
        lshape_out = t_out.logical_shape
        if not (
            lshape_out[0] == 1 and
            lshape_out[1] == layer.out_c and
            lshape_out[2] == (layer.out_h * layer.out_w)
        ):
            continue
        in_is_nchw_4d = _is_nchw_4d_tensor(t_in)
        in_is_ncl_3d  = layer.inputs[0] in ncl_3d_tensors
        if layer.op_type == OpType.REDUCE_OP and in_is_nchw_4d:
            # Dropping H (mask=1) or W (mask=2) from 4D NCHW keeps DDR in NLC while
            # logical_shape is [1, C, W]/[1, C, H]; reducing C (mask=4) stays RAW.
            if layer.reduce_axis_mask in (1, 2):
                ncl_3d_tensors.add(layer.output)
        elif layer.op_type == OpType.SLICE and in_is_nchw_4d:
            # Scalar Gather dropping H or W preserves out_c == in_c and keeps DDR in NLC.
            if layer.out_c == layer.in_c and (layer.out_h == 1 or layer.out_w == 1):
                ncl_3d_tensors.add(layer.output)
        elif in_is_ncl_3d and layer.op_type in (
            OpType.LUT_ACT,
            OpType.ELEMWISE_ADD,
            OpType.ELEMWISE_MUL,
            OpType.PRELU,
        ):
            ncl_3d_tensors.add(layer.output)

    def _make_io_binding(direction: int, tname: str, bname: str) -> PackageIOBinding:
        t     = tensors_eff[tname]
        alloc = arena_plan[tname]
        lshape = (
            t.logical_shape
            if t.logical_shape is not None
            else (t.orig_nchw_shape if t.orig_nchw_shape is not None else (1, t.shape_nhwc[2], t.shape_nhwc[0], t.shape_nhwc[1]))
        )
        if tname in ncl_3d_tensors or (t.orig_nchw_shape is not None and len(lshape) == 3):
            io_layout = IO_LAYOUT_NCL
        elif t.orig_nchw_shape is not None:
            if len(lshape) == 4:
                io_layout = IO_LAYOUT_NCHW
            else:
                io_layout = IO_LAYOUT_RAW
        else:
            io_layout = IO_LAYOUT_RAW
        ndim       = max(1, min(4, len(lshape)))
        s_pad      = [int(d) for d in lshape[:4]] + [1] * (4 - min(4, len(lshape)))
        elem_bytes = dtype_element_bytes(int(t.dtype))
        prepack       = entry_prepack_specs.get(tname) if direction == IO_DIR_INPUT else None
        if prepack is not None:
            bind_byte_size = int(prepack.logical_bytes)
            bind_row_stride = int(prepack.row_stride_bytes)
            prepack_kind = IO_PREPACK_CH_PAD_NHWC
            prepack_pad_value = int(prepack.pad_value)
        else:
            bind_byte_size = int(t.nbytes)
            bind_row_stride = int(t.shape_nhwc[2]) * elem_bytes
            prepack_kind = IO_PREPACK_NONE
            prepack_pad_value = 0
        return PackageIOBinding(
            direction         = direction,
            dtype             = int(t.dtype),
            zp                = int(t.zero_point),
            ndim              = ndim,
            arena_offset      = int(alloc.offset),
            byte_size         = bind_byte_size,
            row_stride_bytes  = bind_row_stride,
            scale             = float(t.scale.reshape(-1)[0]),
            shape0            = s_pad[0],
            shape1            = s_pad[1],
            shape2            = s_pad[2],
            shape3            = s_pad[3],
            name              = bname,
            layout            = io_layout,
            prepack_kind      = prepack_kind,
            prepack_pad_value = prepack_pad_value,
            prepack_flags     = 0,
        )

    in_b_names  = tuple(ir.input_binding_names) if ir.input_binding_names else tuple(ir.input_names)
    out_b_names = tuple(ir.output_binding_names) if ir.output_binding_names else tuple(ir.output_names)
    io_bindings = tuple(
        [_make_io_binding(IO_DIR_INPUT, tn_i, bn_i) for tn_i, bn_i in zip(ir.input_names, in_b_names)] +
        [_make_io_binding(IO_DIR_OUTPUT, tn_o, bn_o) for tn_o, bn_o in zip(ir.output_names, out_b_names)]
    )

    return LoweredProgram(
        graph_name        = ir.graph_name,
        hw_config         = hw_config,
        layer_descs       = layer_descs,
        layer_names       = layer_names,
        weights_blob      = b"".join(blobs.weights_chunks),
        epilogue_blob     = b"".join(blobs.epilogue_chunks),
        arena_bytes       = arena_bytes,
        arena_plan        = arena_plan,
        scratch_offset    = scratch_offset,
        scratch_bytes     = scratch_bytes,
        input_offset      = arena_plan[ir.input_name].offset,
        input_bytes       = int(ir.input_bytes),
        output_offset     = arena_plan[ir.output_name].offset,
        output_bytes      = int(ir.output_bytes),
        input_zp          = int(ir.input_zp),
        output_zp         = int(ir.output_zp),
        input_scale       = float(ir.input_scale),
        output_scale      = float(ir.output_scale),
        input_nchw_shape  = tuple(ir.input_nchw_shape),
        output_shape      = tuple(ir.output_shape),
        input_dtype       = ir.input_dtype,
        output_dtype      = ir.output_dtype,
        required_features = req_features,
        onchip_bytes_used = onchip_bytes_used,
        input_names       = tuple(ir.input_names),
        output_names      = tuple(ir.output_names),
        io_bindings       = io_bindings,
        effective_layers  = tuple(layers_eff),
        layer_input_names = tuple(layer_input_names),
        layer_output_names= tuple(layer_output_names),
        layer_source_op_indices = tuple(layer_source_op_indices),
        layer_weight_ranges   = tuple(layer_weight_ranges),
        layer_epilogue_ranges = tuple(layer_epilogue_ranges),
        entry_prepack_specs = dict(entry_prepack_specs),
        source_op_count   = int(ir.source_op_count),
        source_op_provenance_policy = SOURCE_OP_PROVENANCE_POLICY,
    )


# GraphIR -> LoweredProgram (Explicit Pass Pipeline) ----------------------------------------------

def lower_graph_ir_with_diagnostics(
    graph_ir: GraphIR,
    hw_config: HardwareConfig = HardwareConfig(),
    *,
    allow_tile_blocked: bool = True,
    allow_pad64: bool = True,
    fold_identity_layout: bool = True,
) -> tuple[LoweredProgram, PassDiagnostics]:
    """Lower `GraphIR` through the explicit pass pipeline and return `(program, pass_diagnostics)`."""
    from litenpu.compiler.passes.pipeline import run_lowering_pipeline

    ctx = LoweringContext.create(
        hw_config,
        allow_tile_blocked=allow_tile_blocked,
        allow_pad64=allow_pad64,
        fold_identity_layout=fold_identity_layout,
    )
    program, diagnostics, _final_ctx = run_lowering_pipeline(graph_ir, ctx)
    program = replace(program, pass_diagnostics=tuple(diagnostics.records))
    return program, diagnostics


def lower_graph_ir(
    graph_ir: GraphIR,
    hw_config: HardwareConfig = HardwareConfig(),
    *,
    allow_tile_blocked: bool = True,
    allow_pad64: bool = True,
    fold_identity_layout: bool = True,
) -> LoweredProgram:
    """Lower canonical `GraphIR` into tile-aligned `LayerDesc`s, packed weights, and epilogue tables."""
    program, _diagnostics = lower_graph_ir_with_diagnostics(
        graph_ir,
        hw_config=hw_config,
        allow_tile_blocked=allow_tile_blocked,
        allow_pad64=allow_pad64,
        fold_identity_layout=fold_identity_layout,
    )
    return program
