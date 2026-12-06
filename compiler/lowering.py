#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Tile padding, canonical weight packing, A4 strided layout, and static arena planner (Unit U2)."""

import math
from dataclasses import dataclass, replace

import numpy as np

from litexnn.common import (
    LITEXNN_ALIGN_BYTES,
    LOWBIT_GROUP_SIZES,
    SUBFLAG_AXIS_H,
    SUBFLAG_AXIS_W,
    SUBFLAG_DECONV_INTERLEAVE,
    SUBFLAG_FLAT_STREAM,
    SUBFLAG_IN2_UINT8,
    SUBFLAG_POOL_EXCLUDE_PAD,
    SUBFLAG_PRE_LUT_UINT8,
    SUBFLAG_STRIDED_IN2,
    TRANSPOSE_SUBOP_MAT2D,
    TRANSPOSE_SUBOP_SWAP_MID,
    ActType,
    ChannelEpilogue,
    DType,
    HWFeature,
    HardwareConfig,
    LayerDesc,
    LayerFlags,
    OpType,
    QuantScheme,
    _from_s8_for_dtype,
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
from litexnn.compiler.ir import GraphIR, LayerIR, TensorIR

# Weight Packing Helpers ---------------------------------------------------------------------------

def pack_weights_nhwc_to_tiles(
    weights_nhwc_i8: np.ndarray,
    tile_n: int,
    tile_k: int,
    simd_k: int,
    w_zp_raw: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int]:
    """Pad `(N, K)` INT8/UINT8-byte weights to `(N_padded, K_padded)` and pack for burst DMA.

    Canonical LiteXNN packed weight layout:
        shape = `(N_padded // tile_n, K_padded // simd_k, tile_n, simd_k)`, `dtype = int8`

    When `w_zp_raw` is provided (for `UINT8` or asymmetric `INT8` weights), K-tail columns
    `[k_orig : k_padded]` on active output channels `[0 : n_orig]` are padded with `w_zp_raw[n]`
    so `(w_s8[n, k] - z'_w[n]) == 0` identically for all `k >= k_orig`.
    """
    if weights_nhwc_i8.ndim != 2 or weights_nhwc_i8.dtype not in (np.int8, np.uint8):
        raise ValueError(
            f"Expected 2D 8-bit weights `[N, K]`, got shape={weights_nhwc_i8.shape}, dtype={weights_nhwc_i8.dtype}."
        )
    w_i8_view = weights_nhwc_i8.view(np.int8)
    n_orig, k_orig = w_i8_view.shape
    n_padded = align_up(n_orig, tile_n)
    k_padded = align_up(k_orig, tile_k)

    w_padded = np.zeros((n_padded, k_padded), dtype=np.int8)
    w_padded[:n_orig, :k_orig] = w_i8_view
    if w_zp_raw is not None and k_padded > k_orig:
        zp_col = np.broadcast_to(np.asarray(w_zp_raw, dtype=np.uint8).reshape(-1), (n_orig,)).view(np.int8)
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
    n_orig = w_i8_view.shape[0]
    c_k_pad = align_up(c_in_g, tile_k)
    w_4d = w_i8_view.reshape(n_orig, kh, kw, c_in_g)

    w_pad_4d = np.zeros((n_orig, kh, kw, c_k_pad), dtype=np.int8)
    if w_zp_raw is not None and c_k_pad > c_in_g:
        zp_col = np.broadcast_to(np.asarray(w_zp_raw, dtype=np.uint8).reshape(-1), (n_orig,)).view(np.int8)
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
    w_i8_view = weights_dw_i8.view(np.int8)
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


# Static Liveness Arena Allocator ------------------------------------------------------------------

@dataclass(frozen=True)
class ArenaAllocation:
    """Static byte interval `[offset, offset + size_bytes)` assigned to a tensor in DDR arena."""
    name:        str
    offset:      int
    size_bytes:  int
    first_step:  int
    last_step:   int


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
    input_dtype:       DType     = DType.INT8
    output_dtype:      DType     = DType.INT8
    required_features: HWFeature = HWFeature.CORE_BASE


# Fused LUT & A4 Strided Arena Analyses ------------------------------------------------------------

_FUSABLE_PRE_OPS = (
    OpType.CONV2D,
    OpType.DEPTHWISE_CONV2D,
    OpType.CONV_TRANSPOSE2D,
    OpType.GEMM,
    OpType.BATCHED_MATMUL,
    OpType.ELEMWISE_ADD,
    OpType.ELEMWISE_MUL,
)

_SPATIAL_POOL_OPS = (
    OpType.MAXPOOL2D,
    OpType.AVGPOOL2D,
    OpType.GLOBAL_AVGPOOL2D,
)


def _decompose_conv_transpose_layers(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
) -> tuple[list[LayerIR], dict[str, TensorIR]]:
    """Lower eligible `CONV_TRANSPOSE2D` (`dh==1, dw==1, group==1`) into HW `CONV2D` + sub-pixel interleave."""
    out_layers: list[LayerIR] = []
    out_tensors = dict(tensors)

    for ly in layers:
        if ly.op_type != OpType.CONV_TRANSPOSE2D:
            out_layers.append(ly)
            continue

        kh, kw = ly.kernel_shape
        sh, sw = ly.strides
        dh, dw = ly.dilations
        pad_t, pad_l, pad_b, pad_r = ly.pads
        sub_kh = (kh + sh - 1) // sh
        sub_kw = (kw + sw - 1) // sw
        sub_out_c = ly.out_c * sh * sw

        can_decompose = (
            ly.w_dtype in (DType.INT8, DType.UINT8, DType.INT4, DType.UINT4) and
            (ly.group_size == 0 or (ly.in_c % ly.group_size) == 0) and
            (dh, dw) == (1, 1) and
            ly.group == 1 and
            1 <= sh <= 15 and
            1 <= sw <= 15 and
            1 <= sub_kh <= 15 and
            1 <= sub_kw <= 15 and
            sub_out_c <= 65535
        )
        if not can_decompose:
            out_layers.append(ly)
            continue

        if sh == 1 and sw == 1:
            # Stride-1 ConvTranspose2D is mathematically identical to flipped-kernel Conv2D!
            w_4d = ly.weights_nhwc_i8.reshape(ly.out_c, kh, kw, ly.in_c)
            w_flip = np.ascontiguousarray(w_4d[:, ::-1, ::-1, :]).reshape(ly.out_c, kh * kw * ly.in_c)
            eff_pt = kh - 1 - pad_t
            eff_pl = kw - 1 - pad_l
            eff_pb = ly.out_h - ly.in_h + kh - 1 - eff_pt
            eff_pr = ly.out_w - ly.in_w + kw - 1 - eff_pl
            if min(eff_pt, eff_pl, eff_pb, eff_pr) >= 0 and max(eff_pt, eff_pl, eff_pb, eff_pr) <= 255:
                gm_flip = ly.g_mult_u16
                gz_flip = ly.g_wzp_s8
                sc_flip = ly.w_scales_ng
                zp_flip = ly.w_zp_ng
                if ly.group_size > 0:
                    g_per_tap = ly.in_c // ly.group_size
                    if gm_flip is not None:
                        gm_flip = np.ascontiguousarray(
                            gm_flip.reshape(ly.out_c, kh, kw, g_per_tap)[:, ::-1, ::-1, :]
                        ).reshape(ly.out_c, -1)
                    if gz_flip is not None:
                        gz_flip = np.ascontiguousarray(
                            gz_flip.reshape(ly.out_c, kh, kw, g_per_tap)[:, ::-1, ::-1, :]
                        ).reshape(ly.out_c, -1)
                    if sc_flip is not None:
                        sc_flip = np.ascontiguousarray(
                            sc_flip.reshape(ly.out_c, kh, kw, g_per_tap)[:, ::-1, ::-1, :]
                        ).reshape(ly.out_c, -1)
                    if zp_flip is not None:
                        zp_flip = np.ascontiguousarray(
                            zp_flip.reshape(ly.out_c, kh, kw, g_per_tap)[:, ::-1, ::-1, :]
                        ).reshape(ly.out_c, -1)
                out_layers.append(replace(
                    ly,
                    op_type         = OpType.CONV2D,
                    pads            = (eff_pt, eff_pl, eff_pb, eff_pr),
                    weights_nhwc_i8 = w_flip,
                    g_mult_u16      = gm_flip,
                    g_wzp_s8        = gz_flip,
                    w_scales_ng     = sc_flip,
                    w_zp_ng         = zp_flip,
                ))
                continue
            out_layers.append(ly)
            continue

        # General `sh x sw` sub-pixel phase decomposition:
        if pad_t > 255 or pad_l > 255 or (sub_kh - 1) > 255 or (sub_kw - 1) > 255:
            out_layers.append(ly)
            continue

        c_in = ly.in_c
        is_w4 = ly.w_dtype in (DType.INT4, DType.UINT4)
        is_u4 = (ly.w_dtype == DType.UINT4)
        zx_s = (int(ly.in_zp) - 128) if ly.in_dtype == DType.UINT8 else int(ly.in_zp)
        w_orig = ly.weights_nhwc_i8.reshape(ly.out_c, kh, kw, c_in)
        wzp_raw_oc = (
            np.broadcast_to(ly.w_zp_raw, (ly.out_c,)).astype(np.uint8)
            if ly.w_zp_raw is not None
            else np.full(
                (ly.out_c,),
                128 if ly.w_dtype == DType.UINT8 else (8 if is_u4 else 0),
                dtype=np.uint8,
            )
        )
        wzp_s8_oc = (
            np.broadcast_to(ly.w_zp_s8, (ly.out_c,)).astype(np.int8)
            if ly.w_zp_s8 is not None
            else np.zeros((ly.out_c,), dtype=np.int8)
        )
        eff_b_oc = np.broadcast_to(ly.effective_bias_i32, (ly.out_c,)).astype(np.int64)
        mult_oc = np.broadcast_to(ly.mult_i32, (ly.out_c,)).astype(np.int32)
        rsh_oc = np.broadcast_to(ly.rshift_u8, (ly.out_c,)).astype(np.uint8)
        mult_sub = np.tile(mult_oc, sh * sw)
        rsh_sub = np.tile(rsh_oc, sh * sw)
        wzp_raw_sub = np.tile(wzp_raw_oc, sh * sw)
        wzp_s8_sub = np.tile(wzp_s8_oc, sh * sw)

        gm_sub_2d: np.ndarray | None = None
        gz_sub_2d: np.ndarray | None = None
        sc_sub_2d: np.ndarray | None = None
        zp_sub_2d: np.ndarray | None = None

        if ly.group_size > 0:
            gsz = int(ly.group_size)
            g_per_tap = c_in // gsz
            gm_orig = ly.g_mult_u16.reshape(ly.out_c, kh, kw, g_per_tap)
            gz_orig = (
                ly.g_wzp_s8.reshape(ly.out_c, kh, kw, g_per_tap)
                if ly.g_wzp_s8 is not None
                else np.zeros((ly.out_c, kh, kw, g_per_tap), dtype=np.int8)
            )
            orig_w_s = (w_orig.astype(np.int32) - 8) if is_u4 else w_orig.astype(np.int32)
            orig_w_blk = orig_w_s.reshape(ly.out_c, kh, kw, g_per_tap, gsz)
            orig_weighted_sum = (
                (orig_w_blk - gz_orig.astype(np.int32)[..., None]).astype(np.int64).sum(axis=-1) *
                gm_orig.astype(np.int64)
            ).sum(axis=(1, 2, 3))
            b_int_oc = eff_b_oc + np.int64(zx_s) * orig_weighted_sum

            w_sub = np.full((sh * sw, ly.out_c, sub_kh, sub_kw, c_in), 8 if is_u4 else 0, dtype=np.int8)
            gm_sub = np.zeros((sh * sw, ly.out_c, sub_kh, sub_kw, g_per_tap), dtype=np.uint16)
            gz_sub = np.zeros((sh * sw, ly.out_c, sub_kh, sub_kw, g_per_tap), dtype=np.int8)
            sc_sub = (
                np.zeros((sh * sw, ly.out_c, sub_kh, sub_kw, g_per_tap), dtype=np.float32)
                if ly.w_scales_ng is not None else None
            )
            zp_sub = (
                np.full(
                    (sh * sw, ly.out_c, sub_kh, sub_kw, g_per_tap),
                    8 if is_u4 else 0,
                    dtype=(np.uint8 if is_u4 else np.int8),
                )
                if ly.w_zp_ng is not None else None
            )
            sc_orig = ly.w_scales_ng.reshape(ly.out_c, kh, kw, g_per_tap) if sc_sub is not None else None
            zp_orig = ly.w_zp_ng.reshape(ly.out_c, kh, kw, g_per_tap) if zp_sub is not None else None

            for kh_i in range(kh):
                ph, qh = kh_i % sh, kh_i // sh
                uh = sub_kh - 1 - qh
                for kw_i in range(kw):
                    pw, qw = kw_i % sw, kw_i // sw
                    uw = sub_kw - 1 - qw
                    p_idx = ph * sw + pw
                    w_sub[p_idx, :, uh, uw, :] = w_orig[:, kh_i, kw_i, :]
                    gm_sub[p_idx, :, uh, uw, :] = gm_orig[:, kh_i, kw_i, :]
                    gz_sub[p_idx, :, uh, uw, :] = gz_orig[:, kh_i, kw_i, :]
                    if sc_sub is not None and sc_orig is not None:
                        sc_sub[p_idx, :, uh, uw, :] = sc_orig[:, kh_i, kw_i, :]
                    if zp_sub is not None and zp_orig is not None:
                        zp_sub[p_idx, :, uh, uw, :] = zp_orig[:, kh_i, kw_i, :]

            w_sub_2d = np.ascontiguousarray(w_sub.reshape(sub_out_c, sub_kh * sub_kw * c_in))
            gm_sub_2d = np.ascontiguousarray(gm_sub.reshape(sub_out_c, -1))
            gz_sub_2d = np.ascontiguousarray(gz_sub.reshape(sub_out_c, -1))
            if sc_sub is not None:
                sc_sub_2d = np.ascontiguousarray(sc_sub.reshape(sub_out_c, -1))
            if zp_sub is not None:
                zp_sub_2d = np.ascontiguousarray(zp_sub.reshape(sub_out_c, -1))

            sub_w_s = (w_sub_2d.astype(np.int32) - 8) if is_u4 else w_sub_2d.astype(np.int32)
            sub_w_blk = sub_w_s.reshape(sub_out_c, -1, gsz)
            sub_weighted_sum = (
                (sub_w_blk - gz_sub_2d.astype(np.int32)[..., None]).astype(np.int64).sum(axis=-1) *
                gm_sub_2d.astype(np.int64)
            ).sum(axis=1)
            b_int_sub = np.tile(b_int_oc, sh * sw)
            eff_b_sub = np.clip(b_int_sub - np.int64(zx_s) * sub_weighted_sum, -2147483648, 2147483647).astype(np.int32)
            raw_b_sub = np.zeros((sub_out_c,), dtype=np.int32)
        else:
            # Build `[sh * sw, out_c, sub_kh, sub_kw, c_in]` initialized to channel ZP so unused taps contribute 0!
            fill_oc = (
                (wzp_raw_oc.astype(np.int8) if is_u4 else wzp_s8_oc.astype(np.int8))
                if is_w4
                else wzp_raw_oc.view(np.int8)
            )
            w_sub = np.empty((sh * sw, ly.out_c, sub_kh, sub_kw, c_in), dtype=np.int8)
            for p in range(sh * sw):
                w_sub[p] = fill_oc[:, None, None, None]

            for kh_i in range(kh):
                ph, qh = kh_i % sh, kh_i // sh
                uh = sub_kh - 1 - qh
                for kw_i in range(kw):
                    pw, qw = kw_i % sw, kw_i // sw
                    uw = sub_kw - 1 - qw
                    w_sub[ph * sw + pw, :, uh, uw, :] = w_orig[:, kh_i, kw_i, :]

            w_sub_2d = np.ascontiguousarray(w_sub.reshape(sub_out_c, sub_kh * sub_kw * c_in))
            if is_w4:
                orig_s = (w_orig.reshape(ly.out_c, -1).astype(np.int32) - 8) if is_u4 else w_orig.reshape(ly.out_c, -1).astype(np.int32)
                orig_diff_sum = (orig_s - wzp_s8_oc.astype(np.int32)[:, None]).astype(np.int64).sum(axis=1)
                b_int_oc = eff_b_oc + np.int64(zx_s) * orig_diff_sum
                w_sub_s = (w_sub_2d.astype(np.int32) - 8) if is_u4 else w_sub_2d.astype(np.int32)
                w_diff_sum = (w_sub_s - wzp_s8_sub.astype(np.int32)[:, None]).astype(np.int64).sum(axis=1)
                eff_b_sub = np.clip(np.tile(b_int_oc, sh * sw) - np.int64(zx_s) * w_diff_sum, -2147483648, 2147483647).astype(np.int32)
                raw_b_sub = np.zeros((sub_out_c,), dtype=np.int32)
            else:
                b_int_oc = (
                    np.broadcast_to(ly.raw_bias_i32, (ly.out_c,)).astype(np.int64)
                    if ly.raw_bias_i32 is not None
                    else np.zeros((ly.out_c,), dtype=np.int64)
                )
                raw_b_sub = np.tile(b_int_oc.astype(np.int32), sh * sw)
                w_sub_s8 = (w_sub_2d.view(np.uint8).astype(np.int32) - 128) if ly.w_dtype == DType.UINT8 else w_sub_2d.astype(np.int32)
                w_diff_sum = (w_sub_s8 - wzp_s8_sub.astype(np.int32)[:, None]).astype(np.int64).sum(axis=1)
                eff_b_sub = (raw_b_sub.astype(np.int64) - np.int64(zx_s) * w_diff_sum).astype(np.int32)

        sub_h = ly.in_h + sub_kh - 1
        sub_w = ly.in_w + sub_kw - 1
        mid_name = f"{ly.output}__deconv_sub_{len(out_tensors)}"
        t_orig_out = out_tensors[ly.output]
        out_tensors[mid_name] = TensorIR(
            name         = mid_name,
            shape_nhwc   = (sub_h, sub_w, sub_out_c),
            dtype        = ly.out_dtype,
            quant_scheme = ly.quant_scheme,
            scale        = t_orig_out.scale.copy(),
            zero_point   = int(t_orig_out.zero_point),
        )

        # If `ly` had `fused_lut`, apply the LUT during `sub_conv` AND also map `out_zp` for trailing OOB border fill!
        interleave_fill_zp = int(t_orig_out.zero_point)
        if ly.fused_lut and ly.lut_bytes is not None:
            if np.any(b_int_oc != 0) and (
                (ly.out_h + pad_t) > (sub_h * sh) or (ly.out_w + pad_l) > (sub_w * sw)
            ):
                # Rare `output_padding` beyond kernel reach with non-zero bias: keep exact `CONV_TRANSPOSE2D` fallback.
                del out_tensors[mid_name]
                out_layers.append(ly)
                continue
            pre_zp_idx = ly.out_zp & 0xFF
            interleave_fill_zp = _from_s8_for_dtype(int(ly.lut_bytes[pre_zp_idx]), int(ly.out_dtype))
        elif np.any(b_int_oc != 0) and (
            (ly.out_h + pad_t) > (sub_h * sh) or (ly.out_w + pad_l) > (sub_w * sw)
        ):
            del out_tensors[mid_name]
            out_layers.append(ly)
            continue

        sub_conv = LayerIR(
            name               = f"{ly.name}_subconv",
            op_type            = OpType.CONV2D,
            inputs             = [ly.inputs[0]],
            output             = mid_name,
            act_type           = ly.act_type,
            in_dtype           = ly.in_dtype,
            w_dtype            = ly.w_dtype,
            out_dtype          = ly.out_dtype,
            quant_scheme       = ly.quant_scheme,
            in_h               = ly.in_h,
            in_w               = ly.in_w,
            in_c               = c_in,
            out_h              = sub_h,
            out_w              = sub_w,
            out_c              = sub_out_c,
            kernel_shape       = (sub_kh, sub_kw),
            strides            = (1, 1),
            dilations          = (1, 1),
            pads               = (sub_kh - 1, sub_kw - 1, sub_kh - 1, sub_kw - 1),
            group              = 1,
            in_zp              = ly.in_zp,
            out_zp             = ly.out_zp,
            clamp_min          = ly.clamp_min,
            clamp_max          = ly.clamp_max,
            weights_nhwc_i8    = w_sub_2d,
            w_zp_s8            = wzp_s8_sub,
            w_zp_raw           = wzp_raw_sub,
            raw_bias_i32       = raw_b_sub,
            effective_bias_i32 = eff_b_sub,
            mult_i32           = mult_sub,
            rshift_u8          = rsh_sub,
            lut_bytes          = ly.lut_bytes,
            fused_lut          = ly.fused_lut,
            pre_lut_dtype      = ly.pre_lut_dtype,
            in1_scale          = ly.in1_scale,
            out_scale          = ly.out_scale,
            group_size         = ly.group_size,
            w_scales_ng        = sc_sub_2d,
            w_zp_ng            = zp_sub_2d,
            g_mult_u16         = gm_sub_2d,
            g_wzp_s8           = gz_sub_2d,
        )
        interleave = LayerIR(
            name              = f"{ly.name}_interleave",
            op_type           = OpType.CONV_TRANSPOSE2D,
            inputs            = [mid_name],
            output            = ly.output,
            in_dtype          = ly.out_dtype,
            out_dtype         = ly.out_dtype,
            quant_scheme      = ly.quant_scheme,
            in_h              = sub_h,
            in_w              = sub_w,
            in_c              = sub_out_c,
            out_h             = ly.out_h,
            out_w             = ly.out_w,
            out_c             = ly.out_c,
            strides           = (sh, sw),
            pads              = (pad_t, pad_l, 0, 0),
            in_zp             = interleave_fill_zp,
            out_zp            = interleave_fill_zp,
            deconv_interleave = True,
            in1_scale         = ly.out_scale,
            out_scale         = ly.out_scale,
        )
        out_layers.append(sub_conv)
        out_layers.append(interleave)

    return out_layers, out_tensors


def _insert_spatial2d_entry_pad_if_needed(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
    input_name: str,
    hw_config: HardwareConfig,
) -> tuple[list[LayerIR], dict[str, TensorIR]]:
    """Insert a fast 16B channel-align `PAD` on unaligned entry tensors consumed by `SPATIAL2D` ops."""
    if HWFeature.SPATIAL2D not in hw_config.features:
        return layers, tensors

    dma_bytes = hw_config.dma_bus_width // 8
    tk = hw_config.tile_k
    tn = hw_config.tile_n
    t_in = tensors[input_name]
    in_h, in_w, in_c = t_in.shape_nhwc
    if (in_c % max(dma_bytes, tk, tn)) == 0 or (in_h * in_w) <= 1:
        return layers, tensors

    c_aligned = align_up(in_c, max(dma_bytes, tk, tn))

    def _wants_spatial2d_on_entry(ly: LayerIR) -> bool:
        if not ly.inputs or ly.inputs[0] != input_name:
            return False
        if ly.group_size > 0:
            return False
        if ly.w_dtype in (DType.INT4, DType.UINT4) and HWFeature.LOWBIT not in hw_config.features:
            return False
        kh, kw = ly.kernel_shape
        sh, sw = ly.strides
        dh, dw = ly.dilations
        pt, pl, _, _ = ly.pads
        if ly.op_type == OpType.CONV2D and ly.group == 1:
            is_spatial = (kh, kw) != (1, 1) or (sh, sw) != (1, 1) or ly.pads != (0, 0, 0, 0) or (dh, dw) != (1, 1)
            return (
                is_spatial and
                1 <= kh <= 15 and 1 <= kw <= 15 and
                1 <= sh <= 15 and 1 <= sw <= 15 and
                1 <= dh <= 15 and 1 <= dw <= 15 and
                pt <= 255 and pl <= 255 and
                in_h <= 65535 and in_w <= 65535 and ly.out_w <= 65535 and
                (kh * kw * c_aligned) <= 65535
            )
        return False

    if not any(_wants_spatial2d_on_entry(ly) for ly in layers):
        return layers, tensors
    pad_name = f"{input_name}__ch_pad16"
    out_tensors = dict(tensors)
    out_tensors[pad_name] = TensorIR(
        name            = pad_name,
        shape_nhwc      = (in_h, in_w, c_aligned),
        dtype           = t_in.dtype,
        quant_scheme    = t_in.quant_scheme,
        scale           = t_in.scale.copy(),
        zero_point      = int(t_in.zero_point),
        orig_nchw_shape = (1, c_aligned, in_h, in_w),
    )

    pad_layer = LayerIR(
        name         = "entry_ch_align_pad",
        op_type      = OpType.PAD,
        inputs       = [input_name],
        output       = pad_name,
        in_dtype     = t_in.dtype,
        out_dtype    = t_in.dtype,
        quant_scheme = t_in.quant_scheme,
        in_h         = in_h,
        in_w         = in_w,
        in_c         = in_c,
        out_h        = in_h,
        out_w        = in_w,
        out_c        = c_aligned,
        pads         = (0, 0, 0, 0),
        pad_channels = (0, c_aligned - in_c),
        aux_offset   = 0,
        pad_value    = int(t_in.zero_point) & 0xFF,
        in_zp        = int(t_in.zero_point),
        out_zp       = int(t_in.zero_point),
        in1_scale    = float(t_in.scale.reshape(-1)[0]),
        out_scale    = float(t_in.scale.reshape(-1)[0]),
    )

    new_layers: list[LayerIR] = [pad_layer]
    for ly in layers:
        if _wants_spatial2d_on_entry(ly) and ly.op_type == OpType.CONV2D and ly.group == 1:
            # Pad Conv2D input channel weights `[out_c, kh, kw, in_c]` -> `[out_c, kh, kw, c_aligned]`
            # with `w_zp_raw` so padded channels `(in_zp - in_zp) * (w_zp - w_zp) == 0` identically!
            kh, kw = ly.kernel_shape
            w_4d = ly.weights_nhwc_i8.reshape(ly.out_c, kh, kw, in_c)
            w_ext = np.zeros((ly.out_c, kh, kw, c_aligned), dtype=np.int8)
            if ly.w_dtype == DType.INT4:
                if ly.w_zp_s8 is not None:
                    zp_c = np.broadcast_to(ly.w_zp_s8, (ly.out_c,)).astype(np.int8)
                    w_ext[:, :, :, in_c:] = zp_c[:, None, None, None]
            elif ly.w_dtype == DType.UINT4:
                if ly.w_zp_raw is not None:
                    zp_c = np.broadcast_to(ly.w_zp_raw, (ly.out_c,)).astype(np.int8)
                    w_ext[:, :, :, in_c:] = zp_c[:, None, None, None]
                else:
                    w_ext[:, :, :, in_c:] = np.int8(8)
            elif ly.w_zp_raw is not None:
                zp_c = np.broadcast_to(ly.w_zp_raw, (ly.out_c,)).view(np.int8)
                w_ext[:, :, :, in_c:] = zp_c[:, None, None, None]
            elif ly.w_dtype == DType.UINT8:
                w_ext[:, :, :, in_c:] = np.uint8(128).view(np.int8)
            w_ext[:, :, :, :in_c] = w_4d
            new_layers.append(replace(
                ly,
                inputs          = [pad_name, *ly.inputs[1:]],
                in_c            = c_aligned,
                weights_nhwc_i8 = np.ascontiguousarray(w_ext.reshape(ly.out_c, kh * kw * c_aligned)),
            ))
        else:
            new_layers.append(ly)

    return new_layers, out_tensors


def _insert_transformer_entry_stride_pad_if_needed(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
    input_name: str,
    output_name: str,
    hw_config: HardwareConfig,
) -> tuple[list[LayerIR], dict[str, TensorIR]]:
    """Scatter unaligned multi-row entry tensors to `STRIDED_OUT` when consumed by `TRANSFORMER` HW ops."""
    if HWFeature.TRANSFORMER not in hw_config.features or input_name == output_name:
        return layers, tensors

    dma_bytes = hw_config.dma_bus_width // 8
    tm, tn, tk = hw_config.tile_m, hw_config.tile_n, hw_config.tile_k
    t_in = tensors[input_name]
    in_h, in_w, in_c = t_in.shape_nhwc
    s_aligned = align_up(in_c, tn)
    if (
        (in_h * in_w) <= 1 or
        s_aligned <= in_c or
        (s_aligned % dma_bytes) != 0 or
        t_in.dtype not in hw_config.supported_dtypes
    ):
        return layers, tensors

    has_pw = HWFeature.POINTWISE in hw_config.features

    def _unlocks_tf_hw(ly: LayerIR) -> bool:
        if input_name not in ly.inputs:
            return False
        if ly.op_type in (OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX):
            rb = align_up(in_c, dma_bytes)
            return (
                not ly.fused_lut and
                1 <= in_c <= 2048 and
                rb <= 2048 and
                s_aligned >= rb and
                ly.out_dtype in hw_config.supported_dtypes
            )
        if ly.op_type == OpType.BATCHED_MATMUL:
            pre_dt = ly.pre_lut_dtype if (ly.fused_lut and ly.pre_lut_dtype is not None) else ly.out_dtype
            if (ly.fused_lut or ly.in_dtype == DType.UINT8 or ly.in2_dtype == DType.UINT8 or pre_dt == DType.UINT8) and not has_pw:
                return False
            need_align = align_up(in_c, tk) if (ly.inputs[0] == input_name or ly.transpose_b) else align_up(in_c, tn)
            return s_aligned >= need_align
        if ly.op_type == OpType.TRANSPOSE_2D and ly.transpose_subop == TRANSPOSE_SUBOP_MAT2D:
            return (
                not ly.fused_lut and
                tm >= dma_bytes and (tm % dma_bytes) == 0 and
                tn >= dma_bytes and (tn % dma_bytes) == 0 and
                ly.out_dtype in hw_config.supported_dtypes
            )
        return False

    if not any(_unlocks_tf_hw(ly) for ly in layers):
        return layers, tensors

    pad_name = f"{input_name}__tf_strided"
    out_tensors = dict(tensors)
    out_tensors[pad_name] = TensorIR(
        name          = pad_name,
        shape_nhwc    = (in_h, in_w, in_c),
        dtype         = t_in.dtype,
        quant_scheme  = t_in.quant_scheme,
        scale         = t_in.scale.copy(),
        zero_point    = int(t_in.zero_point),
        logical_shape = t_in.logical_shape,
    )
    pad_layer = LayerIR(
        name         = "entry_tf_stride_pad",
        op_type      = OpType.PAD,
        inputs       = [input_name],
        output       = pad_name,
        in_dtype     = t_in.dtype,
        out_dtype    = t_in.dtype,
        quant_scheme = t_in.quant_scheme,
        in_h         = in_h,
        in_w         = in_w,
        in_c         = in_c,
        out_h        = in_h,
        out_w        = in_w,
        out_c        = in_c,
        pads         = (0, 0, 0, 0),
        pad_channels = (0, 0),
        aux_offset   = 0,
        pad_value    = int(t_in.zero_point) & 0xFF,
        in_zp        = int(t_in.zero_point),
        out_zp       = int(t_in.zero_point),
        in1_scale    = float(t_in.scale.reshape(-1)[0]),
        out_scale    = float(t_in.scale.reshape(-1)[0]),
    )
    new_layers: list[LayerIR] = [pad_layer]
    for ly in layers:
        if _unlocks_tf_hw(ly):
            new_layers.append(replace(
                ly,
                inputs=[pad_name if inp == input_name else inp for inp in ly.inputs],
            ))
        else:
            new_layers.append(ly)
    return new_layers, out_tensors


def _fuse_post_lut_layers(
    layers: list[LayerIR],
    output_name: str,
    hw_config: HardwareConfig,
) -> list[LayerIR]:
    """Fuse single-consumer `LUT_ACT` onto preceding `CONV2D` / `DW` / `GEMM` / `ADD` / `MUL` (and HW `POOL`)."""
    has_sp2d = HWFeature.SPATIAL2D in hw_config.features
    use_counts: dict[str, int] = {}
    for ly in layers:
        for inp in ly.inputs:
            use_counts[inp] = use_counts.get(inp, 0) + 1
    use_counts[output_name] = use_counts.get(output_name, 0) + 1

    fused: list[LayerIR] = []
    idx = 0
    n = len(layers)
    while idx < n:
        cur = layers[idx]
        can_fuse_cur = cur.op_type in _FUSABLE_PRE_OPS
        if (not can_fuse_cur) and has_sp2d and cur.op_type in _SPATIAL_POOL_OPS:
            # Fuse LUT onto Pool only when Pool is guaranteed to run on Spatial2D HW:
            kh, kw = cur.kernel_shape
            sh, sw = cur.strides
            dh, dw = cur.dilations
            pt, pl, _, _ = cur.pads
            dma_b = hw_config.dma_bus_width // 8
            c_ok = (cur.in_c >= hw_config.tile_n and (cur.in_c % dma_b) == 0)
            win_ok = (
                cur.op_type == OpType.GLOBAL_AVGPOOL2D or
                (1 <= kh <= 15 and 1 <= kw <= 15 and 1 <= sh <= 15 and 1 <= sw <= 15 and
                 1 <= dh <= 15 and 1 <= dw <= 15 and pt <= 255 and pl <= 255)
            )
            can_fuse_cur = c_ok and win_ok and cur.in_h <= 65535 and cur.in_w <= 65535 and cur.out_w <= 65535

        if (
            idx + 1 < n and
            can_fuse_cur and
            not cur.fused_lut and
            use_counts.get(cur.output, 0) == 1 and
            layers[idx + 1].op_type == OpType.LUT_ACT and
            layers[idx + 1].inputs[0] == cur.output
        ):
            nxt = layers[idx + 1]
            merged = replace(
                cur,
                output        = nxt.output,
                pre_lut_dtype = cur.out_dtype,
                out_dtype     = nxt.out_dtype,
                quant_scheme  = nxt.quant_scheme,
                lut_bytes     = nxt.lut_bytes,
                fused_lut     = True,
            )
            fused.append(merged)
            idx += 2
            continue
        fused.append(cur)
        idx += 1
    return fused


def _build_alias_map(layers: list[LayerIR]) -> tuple[dict[str, str], set[str]]:
    """Build zero-copy `FLATTEN_RESHAPE` parent map and set of roots with shape-changing views."""
    alias_parent: dict[str, str] = {}
    reshaped_roots: set[str] = set()

    def _root(tname: str) -> str:
        while tname in alias_parent:
            tname = alias_parent[tname]
        return tname

    for ly in layers:
        if ly.op_type == OpType.FLATTEN_RESHAPE:
            src = ly.inputs[0]
            dst = ly.output
            r = _root(src)
            alias_parent[dst] = r
            if (ly.in_h * ly.in_w) != (ly.out_h * ly.out_w) or ly.in_c != ly.out_c:
                reshaped_roots.add(r)

    return alias_parent, reshaped_roots


def _compute_strided_roots(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
    input_name: str,
    output_name: str,
    hw_config: HardwareConfig,
    alias_parent: dict[str, str],
    reshaped_roots: set[str],
) -> set[str]:
    """Identify intermediate tensor roots eligible for A4 `STRIDED_OUT` (`align_up(C, tile_n)`)."""
    tn = hw_config.tile_n

    def _root(tname: str) -> str:
        while tname in alias_parent:
            tname = alias_parent[tname]
        return tname

    in_root = _root(input_name)
    out_root = _root(output_name)

    producers_by_root: dict[str, list[LayerIR]] = {}
    for ly in layers:
        if ly.op_type == OpType.FLATTEN_RESHAPE:
            continue
        producers_by_root.setdefault(_root(ly.output), []).append(ly)

    strided_roots: set[str] = set()
    for rname, prods in producers_by_root.items():
        if rname in (in_root, out_root) or rname in reshaped_roots:
            continue
        if len(prods) != 1:
            # Multi-branch outputs (e.g. CONCAT) stay compact unless naturally tile_n-aligned.
            continue
        prod = prods[0]
        if prod.op_type in (OpType.GLOBAL_AVGPOOL2D, OpType.ARGMAX):
            continue
        if (
            prod.op_type == OpType.TRANSPOSE_2D and
            prod.transpose_subop == TRANSPOSE_SUBOP_MAT2D and
            HWFeature.TRANSFORMER in hw_config.features and
            align_up(prod.out_c, tn) < align_up(prod.out_c, hw_config.tile_m)
        ):
            continue
        if prod.op_type == OpType.CONV2D and prod.group > 1:
            c_out_g = prod.out_c // prod.group
            if (c_out_g % tn) != 0:
                continue
        t_ir = tensors[prod.output]
        h, w, c = t_ir.shape_nhwc
        if (h * w) > 1 and align_up(c, tn) > c:
            strided_roots.add(rname)

    return strided_roots


def _conv_can_use_spatial_im2col(
    layer: LayerIR,
    src_is_strided: bool,
    hw_config: HardwareConfig,
) -> bool:
    """Return True when a spatial `CONV2D` can execute via hardware `spatial_im2col` (0 scratch)."""
    if layer.op_type != OpType.CONV2D or HWFeature.SPATIAL2D not in hw_config.features:
        return False
    if layer.w_dtype in (DType.INT4, DType.UINT4) and HWFeature.LOWBIT not in hw_config.features:
        return False
    kh, kw = layer.kernel_shape
    sh, sw = layer.strides
    dh, dw = layer.dilations
    pt, pl, _, _ = layer.pads
    if (kh, kw) == (1, 1) and (sh, sw) == (1, 1) and layer.pads == (0, 0, 0, 0) and (dh, dw) == (1, 1):
        return False
    if not (1 <= kh <= 15 and 1 <= kw <= 15 and 1 <= sh <= 15 and 1 <= sw <= 15 and 1 <= dh <= 15 and 1 <= dw <= 15):
        return False
    if pt > 255 or pl > 255 or layer.in_h > 65535 or layer.in_w > 65535 or layer.out_w > 65535:
        return False

    tk = hw_config.tile_k
    tn = hw_config.tile_n
    dma_bytes = hw_config.dma_bus_width // 8
    groups = max(1, int(layer.group))
    c_in_g = layer.in_c // groups
    if layer.group_size > 0 and (c_in_g % tk) != 0:
        return False
    s1_stride = align_up(layer.in_c, tn) if src_is_strided else layer.in_c

    if (s1_stride % dma_bytes) != 0 or s1_stride < tk:
        return False
    if groups > 1 and (c_in_g % max(tk, dma_bytes)) != 0:
        return False
    if groups == 1 and align_up(c_in_g, tk) > s1_stride:
        return False

    c_k_pad = align_up(c_in_g, tk)
    k_padded = kh * kw * c_k_pad
    if k_padded > 65535:
        return False
    return True


def _spatial_dw_or_pool_can_hw(
    layer: LayerIR,
    src_is_strided: bool,
    hw_config: HardwareConfig,
) -> bool:
    """Return True when `DEPTHWISE_CONV2D` / `MAXPOOL2D` / `AVGPOOL2D` / `GLOBAL_AVGPOOL2D` runs on HW."""
    if HWFeature.SPATIAL2D not in hw_config.features:
        return False
    tn = hw_config.tile_n
    dma_bytes = hw_config.dma_bus_width // 8
    s1_stride = align_up(layer.in_c, tn) if src_is_strided else layer.in_c
    if (s1_stride % dma_bytes) != 0 or s1_stride < tn:
        return False
    if layer.in_h > 65535 or layer.in_w > 65535 or layer.out_w > 65535:
        return False
    if layer.op_type == OpType.GLOBAL_AVGPOOL2D:
        return True
    kh, kw = layer.kernel_shape
    sh, sw = layer.strides
    dh, dw = layer.dilations
    pt, pl, _, _ = layer.pads
    return (
        1 <= kh <= 15 and 1 <= kw <= 15 and
        1 <= sh <= 15 and 1 <= sw <= 15 and
        1 <= dh <= 15 and 1 <= dw <= 15 and
        pt <= 255 and pl <= 255
    )


def _conv_or_gemm_needs_im2col(
    layer: LayerIR,
    src_is_strided: bool,
    hw_config: HardwareConfig,
) -> bool:
    if layer.w_dtype in (DType.INT4, DType.UINT4) and HWFeature.LOWBIT not in hw_config.features:
        return False
    if _conv_can_use_spatial_im2col(layer, src_is_strided, hw_config):
        return False

    tk = hw_config.tile_k
    tn = hw_config.tile_n
    groups = max(1, int(layer.group)) if layer.op_type == OpType.CONV2D else 1
    c_in_g = layer.in_c // groups
    kh, kw = layer.kernel_shape
    k_logical = (kh * kw * c_in_g) if layer.op_type == OpType.CONV2D else layer.in_c
    k_padded = align_up(k_logical, tk)

    if layer.op_type == OpType.CONV2D:
        if (kh, kw) != (1, 1) or layer.strides != (1, 1) or layer.pads != (0, 0, 0, 0) or layer.dilations != (1, 1):
            return True
        if groups > 1:
            return (c_in_g % tk) != 0
    if k_logical == k_padded:
        return False
    # A4 bonus: if input is `STRIDED_IN` (`row_stride = align_up(in_c, tn) == k_padded`),
    # weights have `(w_s8 - z'_w) == 0` on `[in_c : k_padded]`, so direct DMA read needs NO pad_2d!
    if src_is_strided and groups == 1 and align_up(layer.in_c, tn) == k_padded:
        return False
    return True


def _bmm_dims(layer: LayerIR) -> tuple[int, int, int, int, int, int]:
    """Return `(batch, m_per, tot_m, b_cols, b_rows_pb, b_tot_rows)` for `BATCHED_MATMUL`."""
    batch = max(1, int(layer.batch_count))
    m_per = (
        layer.in_w
        if (batch > 1 and layer.in_h == batch and layer.out_h == batch)
        else (layer.out_h * layer.out_w)
    )
    tot_m = batch * m_per
    b_cols = layer.in_c if layer.transpose_b else layer.out_c
    b_rows_pb = layer.out_c if layer.transpose_b else layer.in_c
    b_batches = 1 if layer.broadcast_in2 else batch
    b_tot_rows = b_batches * b_rows_pb
    return batch, m_per, tot_m, b_cols, b_rows_pb, b_tot_rows


def _bmm_can_hw(
    layer: LayerIR,
    in1_strided: bool,
    in2_strided: bool,
    hw_config: HardwareConfig,
) -> bool:
    """Return True when `BATCHED_MATMUL` satisfies all `TileEngine` `BMM_DYN` hardware invariants."""
    if HWFeature.TRANSFORMER not in hw_config.features:
        return False
    tm, tn, tk = hw_config.tile_m, hw_config.tile_n, hw_config.tile_k
    dma_bytes = hw_config.dma_bus_width // 8
    has_pw = HWFeature.POINTWISE in hw_config.features
    b_dt = layer.in2_dtype
    pre_dt = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
    if (layer.in_dtype == DType.UINT8 or b_dt == DType.UINT8 or pre_dt == DType.UINT8 or layer.fused_lut) and not has_pw:
        return False
    if (
        layer.in_dtype not in hw_config.supported_dtypes or
        b_dt not in hw_config.supported_dtypes or
        pre_dt not in hw_config.supported_dtypes
    ):
        return False

    batch, m_per, tot_m, b_cols, _, b_tot_rows = _bmm_dims(layer)
    if layer.in_c <= 0 or layer.out_c <= 0 or m_per <= 0 or batch > 65535:
        return False
    k_padded = align_up(layer.in_c, tk)
    n_padded = align_up(layer.out_c, tn)
    m_pad_per = align_up(m_per, tm)
    if k_padded > 65535 or n_padded > 65535 or m_pad_per > 65535:
        return False

    s1_str = align_up(layer.in_c, tn) if in1_strided else layer.in_c
    if tot_m > 1 and ((s1_str % dma_bytes) != 0 or s1_str < k_padded):
        return False

    s2_str = align_up(b_cols, tn) if in2_strided else b_cols
    b_min_s = tk if layer.transpose_b else tn
    b_row_tail = k_padded if layer.transpose_b else n_padded
    if (s2_str % dma_bytes) != 0 or s2_str < b_min_s:
        return False
    if b_tot_rows > 1 and s2_str < b_row_tail:
        return False
    return True


def _transpose_can_hw(
    layer: LayerIR,
    in1_strided: bool,
    out_strided: bool,
    hw_config: HardwareConfig,
) -> bool:
    """Return True when `TRANSPOSE_2D` (`MAT2D` or `SWAP_MID`) runs on `TileEngine` hardware."""
    if layer.fused_lut:
        return False
    tm, tn = hw_config.tile_m, hw_config.tile_n
    dma_bytes = hw_config.dma_bus_width // 8
    has_pw = HWFeature.POINTWISE in hw_config.features
    has_tf = HWFeature.TRANSFORMER in hw_config.features
    s1_str = align_up(layer.in_c, tn) if in1_strided else layer.in_c
    dst_str = align_up(layer.out_c, tn) if out_strided else layer.out_c
    batch = max(1, int(layer.batch_count))

    if layer.transpose_subop == TRANSPOSE_SUBOP_MAT2D:
        if not has_tf:
            return False
        if (layer.in_dtype == DType.UINT8 or layer.out_dtype == DType.UINT8) and not has_pw:
            return False
        if layer.in_dtype not in hw_config.supported_dtypes or layer.out_dtype not in hw_config.supported_dtypes:
            return False
        if tm < dma_bytes or (tm % dma_bytes) != 0 or tn < dma_bytes or (tn % dma_bytes) != 0:
            return False
        if layer.in_c <= 0 or layer.out_c <= 0 or batch > 65535:
            return False
        if (s1_str % dma_bytes) != 0 or s1_str < align_up(layer.in_c, tn):
            return False
        if out_strided and ((dst_str % dma_bytes) != 0 or dst_str < align_up(layer.out_c, tm)):
            return False
        return True

    if layer.transpose_subop == TRANSPOSE_SUBOP_SWAP_MID:
        if not has_pw:
            return False
        if layer.in_c <= 0 or layer.in_c != layer.out_c or layer.in_w <= 0 or layer.out_w <= 0 or batch > 65535:
            return False
        row_b = align_up(layer.in_c, dma_bytes)
        if (s1_str % dma_bytes) != 0 or s1_str < row_b or (dst_str % dma_bytes) != 0 or dst_str < row_b:
            return False
        if (layer.in_c % dma_bytes) != 0 and not out_strided:
            return False
        return True

    return False


def _norm_or_softmax_can_hw(
    layer: LayerIR,
    in1_strided: bool,
    out_strided: bool,
    hw_config: HardwareConfig,
) -> bool:
    """Return True when `LAYERNORM` / `RMSNORM` / `SOFTMAX` runs on `NormReduceEngine` hardware."""
    if HWFeature.TRANSFORMER not in hw_config.features or layer.fused_lut:
        return False
    tn = hw_config.tile_n
    dma_bytes = hw_config.dma_bus_width // 8
    has_pw = HWFeature.POINTWISE in hw_config.features
    if (layer.in_dtype == DType.UINT8 or layer.out_dtype == DType.UINT8) and not has_pw:
        return False
    if layer.in_dtype not in hw_config.supported_dtypes or layer.out_dtype not in hw_config.supported_dtypes:
        return False

    row_bytes = align_up(layer.in_c, dma_bytes)
    m_rows = layer.out_h * layer.out_w
    if layer.in_c <= 0 or layer.in_c != layer.out_c or m_rows <= 0 or row_bytes > 2048:
        return False

    s1_str = align_up(layer.in_c, tn) if in1_strided else layer.in_c
    dst_str = align_up(layer.out_c, tn) if out_strided else layer.out_c
    hw_out_str = dst_str if out_strided else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_bytes)
    if m_rows > 1:
        if (s1_str % dma_bytes) != 0 or s1_str < row_bytes:
            return False
        if (hw_out_str % dma_bytes) != 0 or hw_out_str < row_bytes:
            return False
    return True


def _plan_static_arena(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
    input_name: str,
    output_name: str,
    hw_config: HardwareConfig,
    alias_parent: dict[str, str],
    strided_roots: set[str],
) -> tuple[dict[str, ArenaAllocation], int, int, int]:
    """Compute non-overlapping 64B-aligned static offsets for all tensors + shared im2col scratch."""
    tm, tn, tk = hw_config.tile_m, hw_config.tile_n, hw_config.tile_k
    num_layers = len(layers)

    def _root(tname: str) -> str:
        while tname in alias_parent:
            tname = alias_parent[tname]
        return tname

    root_size: dict[str, int] = {}
    birth: dict[str, int] = {}
    death: dict[str, int] = {}

    in_root = _root(input_name)
    root_size[in_root] = align_up(tensors[input_name].nbytes, LITEXNN_ALIGN_BYTES)
    birth[in_root] = 0
    death[in_root] = 0

    max_scratch_bytes = 0

    for idx, layer in enumerate(layers):
        step = idx + 1
        for inp in layer.inputs:
            r_in = _root(inp)
            death[r_in] = max(death.get(r_in, step), step)

        r_out = _root(layer.output)
        if r_out not in birth:
            birth[r_out] = step
        death[r_out] = max(death.get(r_out, step), step)

        m_rows = layer.out_h * layer.out_w
        dst_stride = align_up(layer.out_c, tn) if (r_out in strided_roots) else layer.out_c
        logical_out_bytes = max(tensors[layer.output].nbytes, m_rows * dst_stride)

        if layer.op_type in (OpType.CONV2D, OpType.GEMM):
            r_in = _root(layer.inputs[0])
            in_is_strided = (r_in in strided_roots)
            is_w4_lin = layer.w_dtype in (DType.INT4, DType.UINT4)
            can_hw_lin = (not is_w4_lin) or (HWFeature.LOWBIT in hw_config.features)
            if not can_hw_lin:
                req_out = align_up(logical_out_bytes, LITEXNN_ALIGN_BYTES)
                src_s = align_up(layer.in_c, tn) if in_is_strided else layer.in_c
                in_req = align_up((layer.in_h * layer.in_w) * src_s, LITEXNN_ALIGN_BYTES)
                root_size[r_in] = max(root_size.get(r_in, 0), in_req)
            else:
                use_sp_im2col = _conv_can_use_spatial_im2col(layer, in_is_strided, hw_config)
                groups = max(1, int(layer.group)) if layer.op_type == OpType.CONV2D else 1
                c_in_g = layer.in_c // groups
                c_out_g = layer.out_c // groups
                if use_sp_im2col:
                    k_pad = layer.kernel_shape[0] * layer.kernel_shape[1] * align_up(c_in_g, tk)
                else:
                    k_logical = (
                        layer.kernel_shape[0] * layer.kernel_shape[1] * c_in_g
                        if layer.op_type == OpType.CONV2D else layer.in_c
                    )
                    k_pad = align_up(k_logical, tk)
                m_pad = align_up(m_rows, tm)
                n_pad = groups * align_up(c_out_g, tn)
                req_out = align_up(m_pad * n_pad, LITEXNN_ALIGN_BYTES)

                needs_im2col = (not use_sp_im2col) and _conv_or_gemm_needs_im2col(layer, in_is_strided, hw_config)
                if needs_im2col:
                    max_scratch_bytes = max(max_scratch_bytes, align_up(m_pad * k_pad, LITEXNN_ALIGN_BYTES))
                elif use_sp_im2col:
                    src_s = align_up(layer.in_c, tn) if in_is_strided else layer.in_c
                    in_req = align_up((layer.in_h * layer.in_w) * src_s, LITEXNN_ALIGN_BYTES)
                    root_size[r_in] = max(root_size.get(r_in, 0), in_req)
                else:
                    src_s = align_up(layer.in_c, tn) if in_is_strided else layer.in_c
                    in_req = align_up(m_pad * max(src_s, k_pad), LITEXNN_ALIGN_BYTES)
                    root_size[r_in] = max(root_size.get(r_in, 0), in_req)
        elif layer.op_type in (OpType.DEPTHWISE_CONV2D, OpType.MAXPOOL2D, OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D):
            r_in = _root(layer.inputs[0])
            if _spatial_dw_or_pool_can_hw(layer, r_in in strided_roots, hw_config):
                m_pad = align_up(m_rows, tm)
                n_pad = align_up(layer.out_c, tn)
                req_out = align_up(m_pad * n_pad, LITEXNN_ALIGN_BYTES)
                src_s = align_up(layer.in_c, tn) if (r_in in strided_roots) else layer.in_c
                in_req = align_up((layer.in_h * layer.in_w) * src_s, LITEXNN_ALIGN_BYTES)
                root_size[r_in] = max(root_size.get(r_in, 0), in_req)
            else:
                req_out = align_up(logical_out_bytes, LITEXNN_ALIGN_BYTES)
        elif layer.op_type == OpType.BATCHED_MATMUL:
            dma_bytes = hw_config.dma_bus_width // 8
            r_in1 = _root(layer.inputs[0])
            r_in2 = _root(layer.inputs[1])
            batch, m_per, tot_m, b_cols, _, b_tot_rows = _bmm_dims(layer)
            in1_strided = (r_in1 in strided_roots)
            in2_strided = (
                (r_in2 in strided_roots) or
                (b_tot_rows == 1 and align_up(b_cols, tn) > b_cols and (align_up(b_cols, tn) % dma_bytes) == 0)
            )
            s1_s = align_up(layer.in_c, tn) if in1_strided else layer.in_c
            s2_s = align_up(b_cols, tn) if in2_strided else b_cols
            if _bmm_can_hw(layer, in1_strided, in2_strided, hw_config):
                k_pad = align_up(layer.in_c, tk)
                n_pad = align_up(layer.out_c, tn)
                b_tail = k_pad if layer.transpose_b else n_pad
                in1_req = align_up(((tot_m - 1) * s1_s + k_pad) if tot_m > 0 else 0, LITEXNN_ALIGN_BYTES)
                in2_req = align_up(((b_tot_rows - 1) * s2_s + b_tail) if b_tot_rows > 0 else 0, LITEXNN_ALIGN_BYTES)
                req_out = align_up(max(logical_out_bytes, batch * align_up(m_per, tm) * n_pad), LITEXNN_ALIGN_BYTES)
                root_size[r_in1] = max(root_size.get(r_in1, 0), in1_req)
                root_size[r_in2] = max(root_size.get(r_in2, 0), in2_req)
            else:
                root_size[r_in1] = max(root_size.get(r_in1, 0), align_up(tot_m * s1_s, LITEXNN_ALIGN_BYTES))
                root_size[r_in2] = max(root_size.get(r_in2, 0), align_up(b_tot_rows * s2_s, LITEXNN_ALIGN_BYTES))
                req_out = align_up(logical_out_bytes, LITEXNN_ALIGN_BYTES)
        elif layer.op_type == OpType.TRANSPOSE_2D:
            dma_bytes = hw_config.dma_bus_width // 8
            r_in1 = _root(layer.inputs[0])
            in1_strided = (r_in1 in strided_roots)
            out_strided = (r_out in strided_roots)
            s1_s = align_up(layer.in_c, tn) if in1_strided else layer.in_c
            batch = max(1, int(layer.batch_count))
            if _transpose_can_hw(layer, in1_strided, out_strided, hw_config):
                if layer.transpose_subop == TRANSPOSE_SUBOP_MAT2D:
                    m_r, n_c = layer.out_c, layer.in_c
                    hw_out_s = (
                        dst_stride
                        if (out_strided and dst_stride >= align_up(m_r, tm) and (dst_stride % dma_bytes) == 0)
                        else align_up(m_r, tm)
                    )
                    in1_req = align_up((batch * m_r - 1) * s1_s + align_up(n_c, tn), LITEXNN_ALIGN_BYTES)
                    req_out = align_up(max(logical_out_bytes, batch * n_c * hw_out_s), LITEXNN_ALIGN_BYTES)
                    root_size[r_in1] = max(root_size.get(r_in1, 0), in1_req)
                else:
                    d1, d2 = layer.out_w, layer.in_w
                    row_b = align_up(layer.in_c, dma_bytes)
                    in1_req = align_up((batch * d1 * d2 - 1) * s1_s + row_b, LITEXNN_ALIGN_BYTES)
                    req_out = align_up(max(logical_out_bytes, (batch * d2 * d1 - 1) * dst_stride + row_b), LITEXNN_ALIGN_BYTES)
                    root_size[r_in1] = max(root_size.get(r_in1, 0), in1_req)
            else:
                req_out = align_up(logical_out_bytes, LITEXNN_ALIGN_BYTES)
        elif layer.op_type in (OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX):
            dma_bytes = hw_config.dma_bus_width // 8
            r_in1 = _root(layer.inputs[0])
            in1_strided = (r_in1 in strided_roots)
            out_strided = (r_out in strided_roots)
            s1_s = align_up(layer.in_c, tn) if in1_strided else layer.in_c
            if _norm_or_softmax_can_hw(layer, in1_strided, out_strided, hw_config):
                row_b = align_up(layer.in_c, dma_bytes)
                hw_out_s = dst_stride if out_strided else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_b)
                in1_req = align_up((m_rows - 1) * s1_s + row_b, LITEXNN_ALIGN_BYTES)
                req_out = align_up(max(logical_out_bytes, (m_rows - 1) * hw_out_s + row_b), LITEXNN_ALIGN_BYTES)
                root_size[r_in1] = max(root_size.get(r_in1, 0), in1_req)
            else:
                req_out = align_up(logical_out_bytes, LITEXNN_ALIGN_BYTES)
        else:
            req_out = align_up(logical_out_bytes, LITEXNN_ALIGN_BYTES)

        root_size[r_out] = max(root_size.get(r_out, 0), req_out)

    out_root = _root(output_name)
    death[out_root] = num_layers + 1

    active: list[ArenaAllocation] = []
    free_blocks: list[tuple[int, int]] = []
    arena_top = 0
    root_allocs: dict[str, ArenaAllocation] = {}

    def _coalesce_free(blocks: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if not blocks:
            return []
        blocks = sorted(blocks, key=lambda b: b[0])
        merged = [blocks[0]]
        for off, sz in blocks[1:]:
            prev_off, prev_sz = merged[-1]
            if prev_off + prev_sz == off:
                merged[-1] = (prev_off, prev_sz + sz)
            else:
                merged.append((off, sz))
        return merged

    roots_by_birth = sorted(birth.keys(), key=lambda r: (birth[r], -root_size[r]))
    cur_step = -1
    for rname in roots_by_birth:
        b_step = birth[rname]
        if b_step > cur_step:
            cur_step = b_step
            still_live: list[ArenaAllocation] = []
            for alloc in active:
                if alloc.last_step < cur_step:
                    free_blocks.append((alloc.offset, alloc.size_bytes))
                else:
                    still_live.append(alloc)
            active = still_live
            free_blocks = _coalesce_free(free_blocks)

        req_sz = root_size[rname]
        chosen_idx = -1
        for i, (f_off, f_sz) in enumerate(free_blocks):
            if f_sz >= req_sz:
                chosen_idx = i
                break

        if chosen_idx >= 0:
            f_off, f_sz = free_blocks.pop(chosen_idx)
            alloc_off = f_off
            if f_sz > req_sz:
                free_blocks.append((f_off + req_sz, f_sz - req_sz))
                free_blocks = _coalesce_free(free_blocks)
        else:
            alloc_off = arena_top
            arena_top += req_sz

        alloc = ArenaAllocation(
            name       = rname,
            offset     = alloc_off,
            size_bytes = req_sz,
            first_step = birth[rname],
            last_step  = death[rname],
        )
        root_allocs[rname] = alloc
        active.append(alloc)

    all_allocs: dict[str, ArenaAllocation] = {}
    for tname in tensors:
        r = _root(tname)
        if r in root_allocs:
            ra = root_allocs[r]
            all_allocs[tname] = ArenaAllocation(
                name       = tname,
                offset     = ra.offset,
                size_bytes = ra.size_bytes,
                first_step = ra.first_step,
                last_step  = ra.last_step,
            )

    scratch_offset = arena_top if max_scratch_bytes > 0 else 0
    total_arena_bytes = align_up(arena_top + max_scratch_bytes, LITEXNN_ALIGN_BYTES)
    return all_allocs, total_arena_bytes, scratch_offset, max_scratch_bytes


# GraphIR -> LoweredProgram ------------------------------------------------------------------------

def lower_graph_ir(
    graph_ir: GraphIR,
    hw_config: HardwareConfig = HardwareConfig(),
) -> LoweredProgram:
    """Lower canonical `GraphIR` into tile-aligned `LayerDesc`s, packed weights, and epilogue tables."""
    hw_config.validate()
    tm, tn, tk, sk = hw_config.tile_m, hw_config.tile_n, hw_config.tile_k, hw_config.simd_k
    dma_bytes = hw_config.dma_bus_width // 8
    has_pointwise = HWFeature.POINTWISE in hw_config.features
    has_spatial2d = HWFeature.SPATIAL2D in hw_config.features
    has_lowbit = HWFeature.LOWBIT in hw_config.features

    layers_eff = (
        _fuse_post_lut_layers(graph_ir.layers, graph_ir.output_name, hw_config)
        if has_pointwise else list(graph_ir.layers)
    )
    layers_eff, tensors_eff = _decompose_conv_transpose_layers(layers_eff, graph_ir.tensors)
    layers_eff, tensors_eff = _insert_spatial2d_entry_pad_if_needed(
        layers_eff, tensors_eff, graph_ir.input_name, hw_config
    )
    layers_eff, tensors_eff = _insert_transformer_entry_stride_pad_if_needed(
        layers_eff, tensors_eff, graph_ir.input_name, graph_ir.output_name, hw_config
    )

    alias_parent, reshaped_roots = _build_alias_map(layers_eff)

    def _root(tname: str) -> str:
        while tname in alias_parent:
            tname = alias_parent[tname]
        return tname

    strided_roots = _compute_strided_roots(
        layers_eff,
        tensors_eff,
        graph_ir.input_name,
        graph_ir.output_name,
        hw_config,
        alias_parent,
        reshaped_roots,
    )

    arena_plan, arena_bytes, scratch_offset, scratch_bytes = _plan_static_arena(
        layers_eff,
        tensors_eff,
        graph_ir.input_name,
        graph_ir.output_name,
        hw_config,
        alias_parent,
        strided_roots,
    )

    weights_chunks: list[bytes] = []
    weights_cursor = 0
    epilogue_chunks: list[bytes] = []
    epilogue_cursor = 0

    def _append_epilogue_aligned(raw: bytes) -> int:
        nonlocal epilogue_cursor
        off = epilogue_cursor
        pad = align_up(len(raw), LITEXNN_ALIGN_BYTES) - len(raw)
        epilogue_chunks.append(raw + b"\x00" * pad)
        epilogue_cursor += len(raw) + pad
        return off

    layer_descs: list[LayerDesc] = []
    layer_names: list[str] = []
    req_features = HWFeature.CORE_BASE

    if graph_ir.input_dtype == DType.UINT8 or graph_ir.output_dtype == DType.UINT8:
        req_features |= HWFeature.POINTWISE

    for layer in layers_eff:
        r_in1 = _root(layer.inputs[0])
        r_out = _root(layer.output)
        in1_strided = (r_in1 in strided_roots)
        out_strided = (r_out in strided_roots)
        s1_stride = align_up(layer.in_c, tn) if in1_strided else layer.in_c
        dst_stride = align_up(layer.out_c, tn) if out_strided else layer.out_c

        in_off = arena_plan[layer.inputs[0]].offset
        out_off = arena_plan[layer.output].offset
        out_dtype_field = (int(layer.quant_scheme) << 8) | int(layer.out_dtype)

        base_flags = LayerFlags.NONE
        if in1_strided:
            base_flags |= LayerFlags.STRIDED_IN
        if out_strided:
            base_flags |= LayerFlags.STRIDED_OUT

        sub_flags = 0
        if layer.fused_lut and layer.pre_lut_dtype == DType.UINT8:
            sub_flags |= SUBFLAG_PRE_LUT_UINT8

        if layer.op_type in (OpType.CONV2D, OpType.GEMM):
            groups = max(1, int(layer.group)) if layer.op_type == OpType.CONV2D else 1
            c_out_g = layer.out_c // groups
            n_pad_g = align_up(c_out_g, tn)
            n_padded = groups * n_pad_g
            is_w4 = layer.w_dtype in (DType.INT4, DType.UINT4)
            is_u4 = (layer.w_dtype == DType.UINT4)
            grp_sz = int(layer.group_size)
            can_hw_linear = (not is_w4) or has_lowbit

            if grp_sz > 0:
                if not is_w4:
                    raise ValueError(
                        f"Layer '{layer.name}' GROUP_QUANT requires INT4/UINT4 weights, got {layer.w_dtype.name}."
                    )
                if grp_sz not in LOWBIT_GROUP_SIZES or (grp_sz % tk) != 0:
                    raise ValueError(
                        f"Layer '{layer.name}' group_size={grp_sz} must be in {LOWBIT_GROUP_SIZES} "
                        f"and a multiple of tile_k={tk}."
                    )

            w_group_blobs = []
            epi_group_records = []
            k_padded = 0

            eff_b_full = (
                np.broadcast_to(layer.effective_bias_i32, (layer.out_c,))
                if layer.effective_bias_i32 is not None else None
            )
            mult_full = (
                np.broadcast_to(layer.mult_i32, (layer.out_c,))
                if layer.mult_i32 is not None else None
            )
            rsh_full = (
                np.broadcast_to(layer.rshift_u8, (layer.out_c,))
                if layer.rshift_u8 is not None else None
            )
            wzp_s8_full = (
                np.broadcast_to(layer.w_zp_s8, (layer.out_c,))
                if layer.w_zp_s8 is not None else np.zeros((layer.out_c,), dtype=np.int8)
            )
            wzp_raw_full = (
                np.broadcast_to(layer.w_zp_raw, (layer.out_c,))
                if layer.w_zp_raw is not None
                else (
                    np.full((layer.out_c,), 128, dtype=np.uint8) if layer.w_dtype == DType.UINT8
                    else (np.full((layer.out_c,), 8, dtype=np.uint8) if is_u4 else None)
                )
            )
            has_asym_wzp = (grp_sz == 0) and bool(np.any(wzp_s8_full != 0))

            pre_dt = layer.pre_lut_dtype if layer.fused_lut and layer.pre_lut_dtype is not None else layer.out_dtype
            if can_hw_linear:
                needs_pw = (
                    layer.in_dtype == DType.UINT8 or
                    layer.w_dtype == DType.UINT8 or
                    pre_dt == DType.UINT8 or
                    layer.fused_lut or
                    (not is_w4 and has_asym_wzp)
                )
                if needs_pw:
                    if not has_pointwise:
                        raise ValueError(
                            f"Layer '{layer.name}' requires HWFeature.POINTWISE "
                            f"(dtypes=({layer.in_dtype.name},{layer.w_dtype.name},{pre_dt.name}), "
                            f"asym_w_zp={has_asym_wzp}, fused_lut={layer.fused_lut}), "
                            f"but target features={hw_config.features_expr!r}."
                        )
                    req_features |= HWFeature.POINTWISE
            else:
                if layer.in_dtype == DType.UINT8 or pre_dt == DType.UINT8 or layer.fused_lut:
                    if has_pointwise:
                        req_features |= HWFeature.POINTWISE
                    elif layer.fused_lut:
                        raise ValueError(
                            f"Layer '{layer.name}' with fused_lut requires HWFeature.POINTWISE, "
                            f"but target features={hw_config.features_expr!r}."
                        )

            use_sp_im2col = can_hw_linear and _conv_can_use_spatial_im2col(layer, in1_strided, hw_config)
            c_in_g = layer.in_c // groups
            kh, kw = layer.kernel_shape
            for g in range(groups):
                sl = slice(g * c_out_g, (g + 1) * c_out_g)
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
                            eb_g = np.zeros((n_pad_g,), dtype=np.int32)
                            mu_g = np.zeros((n_pad_g,), dtype=np.int32)
                            rs_g = np.zeros((n_pad_g,), dtype=np.uint8)
                            eb_g[:c_out_g] = eff_b_full[sl]
                            mu_g[:c_out_g] = mult_full[sl]
                            rs_g[:c_out_g] = rsh_full[sl]
                            gm_g = layer.g_mult_u16[sl]
                            gz_g = (
                                layer.g_wzp_s8[sl]
                                if layer.g_wzp_s8 is not None
                                else np.zeros_like(gm_g, dtype=np.int8)
                            )
                        elif layer.w_scales_ng is not None:
                            eb_g, mu_g, rs_g, gm_g, gz_g = compute_group_quant_params(
                                weights_nk  = w_sl_val,
                                in_scale    = layer.in1_scale,
                                in_zp       = layer.in_zp,
                                in_dtype    = layer.in_dtype,
                                w_scales_ng = layer.w_scales_ng[sl],
                                out_scale   = layer.out_scale,
                                group_size  = grp_sz,
                                w_zp_ng     = layer.w_zp_ng[sl] if layer.w_zp_ng is not None else None,
                                bias_fp32   = layer.raw_bias_fp32[sl] if layer.raw_bias_fp32 is not None else None,
                                is_uint4    = is_u4,
                                n_padded    = n_pad_g,
                                k_padded    = k_target_pad,
                                tile_k      = tk,
                            )
                        else:
                            if layer.g_mult_u16 is None or eff_b_full is None or mult_full is None or rsh_full is None:
                                raise ValueError(
                                    f"Layer '{layer.name}' GROUP_QUANT missing w_scales_ng / g_mult_u16."
                                )
                            eb_g = np.zeros((n_pad_g,), dtype=np.int32)
                            mu_g = np.zeros((n_pad_g,), dtype=np.int32)
                            rs_g = np.zeros((n_pad_g,), dtype=np.uint8)
                            eb_g[:c_out_g] = eff_b_full[sl]
                            mu_g[:c_out_g] = mult_full[sl]
                            rs_g[:c_out_g] = rsh_full[sl]
                            gm_g = layer.g_mult_u16[sl]
                            gz_g = (
                                layer.g_wzp_s8[sl]
                                if layer.g_wzp_s8 is not None
                                else np.zeros_like(gm_g, dtype=np.int8)
                            )
                        wz_g = np.zeros((n_pad_g,), dtype=np.int8)
                        if use_sp_im2col:
                            w_bytes_g, _, k_pad_g = pack_spatial_im2col_weights_w4_to_tiles(
                                w_sl_val,
                                kh         = kh,
                                kw         = kw,
                                c_in_g     = c_in_g,
                                cfg        = hw_config,
                                is_uint4   = is_u4,
                                group_size = grp_sz,
                                g_mult_ng  = gm_g,
                                g_wzp_ng   = gz_g,
                            )
                        else:
                            w_bytes_g, _, k_pad_g = pack_weights_w4_to_tiles(
                                w_sl_val,
                                cfg        = hw_config,
                                is_uint4   = is_u4,
                                group_size = grp_sz,
                                g_mult_ng  = gm_g,
                                g_wzp_ng   = gz_g,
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
                                w_zp_raw   = wzp_raw_full[sl] if wzp_raw_full is not None else None,
                                bias_fp32  = layer.raw_bias_fp32[sl] if layer.raw_bias_fp32 is not None else None,
                                is_uint4   = is_u4,
                                n_padded   = n_pad_g,
                            )
                            if np.any(wz_g != 0):
                                has_asym_wzp = True
                        else:
                            assert eff_b_full is not None and mult_full is not None and rsh_full is not None
                            eb_g = np.zeros((n_pad_g,), dtype=np.int32)
                            mu_g = np.zeros((n_pad_g,), dtype=np.int32)
                            rs_g = np.zeros((n_pad_g,), dtype=np.uint8)
                            wz_g = np.zeros((n_pad_g,), dtype=np.int8)
                            eb_g[:c_out_g] = eff_b_full[sl]
                            mu_g[:c_out_g] = mult_full[sl]
                            rs_g[:c_out_g] = rsh_full[sl]
                            wz_g[:c_out_g] = wzp_s8_full[sl]

                        wzp_sl = wzp_raw_full[sl] if wzp_raw_full is not None else None
                        if use_sp_im2col:
                            w_bytes_g, _, k_pad_g = pack_spatial_im2col_weights_w4_to_tiles(
                                w_sl_val,
                                kh         = kh,
                                kw         = kw,
                                c_in_g     = c_in_g,
                                cfg        = hw_config,
                                is_uint4   = is_u4,
                                w_zp_raw   = wzp_sl,
                                group_size = 0,
                            )
                        else:
                            w_bytes_g, _, k_pad_g = pack_weights_w4_to_tiles(
                                w_sl_val,
                                cfg        = hw_config,
                                is_uint4   = is_u4,
                                w_zp_raw   = wzp_sl,
                                group_size = 0,
                            )
                    k_padded = k_pad_g
                    w_group_blobs.append(w_bytes_g)
                else:
                    assert eff_b_full is not None and mult_full is not None and rsh_full is not None
                    if use_sp_im2col:
                        w_pack_g, _, k_pad_g = pack_spatial_im2col_weights_to_tiles(
                            layer.weights_nhwc_i8[sl],
                            kh       = kh,
                            kw       = kw,
                            c_in_g   = c_in_g,
                            tile_n   = tn,
                            tile_k   = tk,
                            simd_k   = sk,
                            w_zp_raw = wzp_raw_full[sl] if wzp_raw_full is not None else None,
                        )
                    else:
                        w_pack_g, _, k_pad_g = pack_weights_nhwc_to_tiles(
                            layer.weights_nhwc_i8[sl],
                            tile_n   = tn,
                            tile_k   = tk,
                            simd_k   = sk,
                            w_zp_raw = wzp_raw_full[sl] if wzp_raw_full is not None else None,
                        )
                    k_padded = k_pad_g
                    w_group_blobs.append(w_pack_g.tobytes())

                    eb_g = np.zeros((n_pad_g,), dtype=np.int32)
                    mu_g = np.zeros((n_pad_g,), dtype=np.int32)
                    rs_g = np.zeros((n_pad_g,), dtype=np.uint8)
                    wz_g = np.zeros((n_pad_g,), dtype=np.int8)
                    eb_g[:c_out_g] = eff_b_full[sl]
                    mu_g[:c_out_g] = mult_full[sl]
                    rs_g[:c_out_g] = rsh_full[sl]
                    wz_g[:c_out_g] = wzp_s8_full[sl]

                for c in range(n_pad_g):
                    epi_group_records.append(
                        ChannelEpilogue(
                            effective_bias = int(eb_g[c]),
                            mult           = int(mu_g[c]),
                            rshift         = int(rs_g[c]),
                            w_zp           = int(wz_g[c]),
                        ).pack()
                    )

            m_logical = layer.out_h * layer.out_w
            flags = base_flags | LayerFlags.PER_CHANNEL_REQ
            res1_val = 0

            if can_hw_linear:
                flags |= LayerFlags.HW_ACCELERATED
                if is_w4:
                    req_features |= HWFeature.LOWBIT
                m_padded = align_up(m_logical, tm)
                needs_im2col = (not use_sp_im2col) and _conv_or_gemm_needs_im2col(layer, in1_strided, hw_config)
                if use_sp_im2col:
                    flags |= LayerFlags.SPATIAL_IM2COL
                    req_features |= HWFeature.SPATIAL2D
                elif needs_im2col:
                    flags |= LayerFlags.IM2COL_NEEDED
            else:
                m_padded = m_logical
                needs_im2col = False

            if grp_sz > 0:
                flags |= LayerFlags.GROUP_QUANT
                res1_val = int(round(math.log2(grp_sz)))
            elif has_asym_wzp:
                flags |= LayerFlags.ASYM_WEIGHT_ZP
            if layer.fused_lut:
                flags |= LayerFlags.FUSED_LUT

            w_raw_bytes = b"".join(w_group_blobs)
            w_pad_len = align_up(len(w_raw_bytes), LITEXNN_ALIGN_BYTES) - len(w_raw_bytes)
            w_pkg_off = weights_cursor
            weights_chunks.append(w_raw_bytes + b"\x00" * w_pad_len)
            weights_cursor += len(w_raw_bytes) + w_pad_len

            epi_raw = b"".join(epi_group_records)
            if layer.fused_lut:
                assert layer.lut_bytes is not None and len(layer.lut_bytes) == 256
                epi_pad = align_up(len(epi_raw), LITEXNN_ALIGN_BYTES) - len(epi_raw)
                epi_raw = epi_raw + (b"\x00" * epi_pad) + layer.lut_bytes
            epi_pkg_off = _append_epilogue_aligned(epi_raw)

            kh, kw = layer.kernel_shape
            sh, sw = layer.strides
            dh, dw = layer.dilations
            pt, pl, pb, pr = layer.pads
            dil_packed = 0 if (dh, dw) == (1, 1) else (((dh & 0xF) << 4) | (dw & 0xF))
            aux_lo, aux_hi = LayerDesc.pack_aux_u16(groups if groups > 1 else 0)

            desc = LayerDesc(
                op_type          = int(layer.op_type),
                act_type         = int(layer.act_type),
                in_dtype         = int(layer.in_dtype),
                w_dtype          = int(layer.w_dtype),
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
                kernel_packed    = LayerDesc.pack_kernel(kh, kw, sh, sw),
                in_arena_off     = in_off,
                in2_arena_off    = scratch_offset if needs_im2col else 0,
                out_arena_off    = out_off,
                weight_pkg_off   = w_pkg_off,
                epilogue_pkg_off = epi_pkg_off,
                pads_packed      = LayerDesc.pack_pads(pt, pl, pb, pr),
                clamp_min        = layer.clamp_min,
                clamp_max        = layer.clamp_max,
                in_zp            = layer.in_zp,
                out_zp           = layer.out_zp,
                reserved0        = dil_packed,
                reserved1        = res1_val,
                reserved3        = aux_lo,
                reserved4        = aux_hi,
                reserved5        = sub_flags,
            )

        elif layer.op_type == OpType.DEPTHWISE_CONV2D:
            kh, kw = layer.kernel_shape
            sh, sw = layer.strides
            dh, dw = layer.dilations
            pt, pl, pb, pr = layer.pads

            eff_b_full = np.broadcast_to(layer.effective_bias_i32, (layer.out_c,))
            mult_full = np.broadcast_to(layer.mult_i32, (layer.out_c,))
            rsh_full = np.broadcast_to(layer.rshift_u8, (layer.out_c,))
            wzp_s8_full = (
                np.broadcast_to(layer.w_zp_s8, (layer.out_c,))
                if layer.w_zp_s8 is not None else np.zeros((layer.out_c,), dtype=np.int8)
            )
            wzp_raw_full = (
                np.broadcast_to(layer.w_zp_raw, (layer.out_c,))
                if layer.w_zp_raw is not None
                else (np.full((layer.out_c,), 128, dtype=np.uint8) if layer.w_dtype == DType.UINT8 else None)
            )
            has_asym_wzp = bool(np.any(wzp_s8_full != 0))
            pre_dt = layer.pre_lut_dtype if layer.fused_lut and layer.pre_lut_dtype is not None else layer.out_dtype

            if (
                layer.in_dtype == DType.UINT8 or
                layer.w_dtype == DType.UINT8 or
                pre_dt == DType.UINT8 or
                has_asym_wzp or
                layer.fused_lut
            ):
                if not has_pointwise:
                    raise ValueError(
                        f"Depthwise layer '{layer.name}' requires HWFeature.POINTWISE, "
                        f"but target features={hw_config.features_expr!r}."
                    )
                req_features |= HWFeature.POINTWISE

            w_packed_dw, n_padded = pack_depthwise_weights_to_tiles(
                layer.weights_nhwc_i8,
                kh       = kh,
                kw       = kw,
                tile_n   = tn,
                w_zp_raw = wzp_raw_full,
            )
            w_raw_bytes = w_packed_dw.tobytes()
            w_pad_len = align_up(len(w_raw_bytes), LITEXNN_ALIGN_BYTES) - len(w_raw_bytes)
            w_pkg_off = weights_cursor
            weights_chunks.append(w_raw_bytes + b"\x00" * w_pad_len)
            weights_cursor += len(w_raw_bytes) + w_pad_len

            eb_p = np.zeros((n_padded,), dtype=np.int32)
            mu_p = np.zeros((n_padded,), dtype=np.int32)
            rs_p = np.zeros((n_padded,), dtype=np.uint8)
            wz_p = np.zeros((n_padded,), dtype=np.int8)
            eb_p[:layer.out_c] = eff_b_full
            mu_p[:layer.out_c] = mult_full
            rs_p[:layer.out_c] = rsh_full
            wz_p[:layer.out_c] = wzp_s8_full
            epi_raw = b"".join(
                ChannelEpilogue(int(eb_p[c]), int(mu_p[c]), int(rs_p[c]), int(wz_p[c])).pack()
                for c in range(n_padded)
            )
            if layer.fused_lut:
                assert layer.lut_bytes is not None and len(layer.lut_bytes) == 256
                epi_pad = align_up(len(epi_raw), LITEXNN_ALIGN_BYTES) - len(epi_raw)
                epi_raw = epi_raw + (b"\x00" * epi_pad) + layer.lut_bytes
            epi_pkg_off = _append_epilogue_aligned(epi_raw)

            can_hw = has_spatial2d and _spatial_dw_or_pool_can_hw(layer, in1_strided, hw_config)
            flags = base_flags | LayerFlags.PER_CHANNEL_REQ
            if can_hw:
                flags |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.SPATIAL2D
                m_padded = align_up(layer.out_h * layer.out_w, tm)
            else:
                m_padded = layer.out_h * layer.out_w
            if has_asym_wzp:
                flags |= LayerFlags.ASYM_WEIGHT_ZP
            if layer.fused_lut:
                flags |= LayerFlags.FUSED_LUT

            dil_packed = 0 if (dh, dw) == (1, 1) else (((dh & 0xF) << 4) | (dw & 0xF))
            aux_lo, aux_hi = LayerDesc.pack_aux_u16(tn)
            desc = LayerDesc(
                op_type          = int(OpType.DEPTHWISE_CONV2D),
                act_type         = int(layer.act_type),
                in_dtype         = int(layer.in_dtype),
                w_dtype          = int(layer.w_dtype),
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
                k_padded         = align_up(kh * kw, tk),
                kernel_packed    = LayerDesc.pack_kernel(kh, kw, sh, sw),
                in_arena_off     = in_off,
                out_arena_off    = out_off,
                weight_pkg_off   = w_pkg_off,
                epilogue_pkg_off = epi_pkg_off,
                pads_packed      = LayerDesc.pack_pads(pt, pl, pb, pr),
                clamp_min        = layer.clamp_min,
                clamp_max        = layer.clamp_max,
                in_zp            = layer.in_zp,
                out_zp           = layer.out_zp,
                reserved0        = dil_packed,
                reserved3        = aux_lo,
                reserved4        = aux_hi,
                reserved5        = sub_flags,
            )

        elif layer.op_type == OpType.CONV_TRANSPOSE2D:
            sh, sw = layer.strides
            pt, pl, pb, pr = layer.pads
            if layer.deconv_interleave:
                sub_flags |= SUBFLAG_DECONV_INTERLEAVE
                rsz_pack = (((sh & 0xF) << 4) | (sw & 0xF))
                desc = LayerDesc(
                    op_type       = int(OpType.CONV_TRANSPOSE2D),
                    act_type      = int(ActType.NONE),
                    in_dtype      = int(layer.in_dtype),
                    w_dtype       = int(DType.INT8),
                    out_dtype     = out_dtype_field,
                    flags         = int(base_flags),
                    in_h          = layer.in_h,
                    in_w          = layer.in_w,
                    in_c          = layer.in_c,
                    out_h         = layer.out_h,
                    out_w         = layer.out_w,
                    out_c         = layer.out_c,
                    m_padded      = layer.out_h * layer.out_w,
                    n_padded      = dst_stride,
                    k_padded      = s1_stride,
                    in_arena_off  = in_off,
                    out_arena_off = out_off,
                    pads_packed   = LayerDesc.pack_pads(pt, pl, 0, 0),
                    in_zp         = layer.in_zp,
                    out_zp        = layer.out_zp,
                    reserved1     = rsz_pack,
                    reserved5     = sub_flags,
                )
            else:
                kh, kw = layer.kernel_shape
                dh, dw = layer.dilations
                groups = max(1, int(layer.group))
                is_w4 = layer.w_dtype in (DType.INT4, DType.UINT4)
                is_u4 = (layer.w_dtype == DType.UINT4)
                grp_sz = int(layer.group_size)
                eff_b_full = np.broadcast_to(layer.effective_bias_i32, (layer.out_c,))
                mult_full = np.broadcast_to(layer.mult_i32, (layer.out_c,))
                rsh_full = np.broadcast_to(layer.rshift_u8, (layer.out_c,))
                wzp_s8_full = (
                    np.broadcast_to(layer.w_zp_s8, (layer.out_c,))
                    if layer.w_zp_s8 is not None else np.zeros((layer.out_c,), dtype=np.int8)
                )
                has_asym_wzp = (grp_sz == 0) and bool(np.any(wzp_s8_full != 0))
                pre_dt = layer.pre_lut_dtype if layer.fused_lut and layer.pre_lut_dtype is not None else layer.out_dtype
                if (
                    layer.in_dtype == DType.UINT8 or
                    layer.w_dtype == DType.UINT8 or
                    pre_dt == DType.UINT8 or
                    (not is_w4 and has_asym_wzp) or
                    layer.fused_lut
                ):
                    if not has_pointwise:
                        raise ValueError(
                            f"ConvTranspose layer '{layer.name}' requires HWFeature.POINTWISE, "
                            f"but target features={hw_config.features_expr!r}."
                        )
                    req_features |= HWFeature.POINTWISE

                if is_w4:
                    w_val = layer.weights_nhwc_i8.astype(np.uint8 if is_u4 else np.int8)
                    if grp_sz > 0:
                        if grp_sz not in LOWBIT_GROUP_SIZES:
                            raise ValueError(f"Unsupported ConvTranspose group_size={grp_sz}.")
                        k_per_oc = kh * kw * (layer.in_c // groups)
                        num_grps = (k_per_oc + grp_sz - 1) // grp_sz
                        gm_all = np.asarray(layer.g_mult_u16, dtype=np.int32)
                        gz_all = (
                            np.asarray(layer.g_wzp_s8, dtype=np.int32)
                            if layer.g_wzp_s8 is not None
                            else np.zeros_like(gm_all, dtype=np.int32)
                        )
                        oc_blobs = []
                        for oc in range(layer.out_c):
                            hdr_words = (
                                (gm_all[oc, :num_grps] & 0x03FF) |
                                ((gz_all[oc, :num_grps] & 0x3F) << 10)
                            ).astype("<u2")
                            nib_b = pack_int4_nibbles(w_val[oc], is_uint4=is_u4).tobytes()
                            oc_blobs.append(hdr_words.tobytes() + nib_b)
                        w_raw_bytes = b"".join(oc_blobs)
                    else:
                        w_raw_bytes = pack_int4_nibbles(w_val, is_uint4=is_u4).tobytes()
                else:
                    w_raw_bytes = np.ascontiguousarray(layer.weights_nhwc_i8.view(np.int8)).tobytes()
                w_pad_len = align_up(len(w_raw_bytes), LITEXNN_ALIGN_BYTES) - len(w_raw_bytes)
                w_pkg_off = weights_cursor
                weights_chunks.append(w_raw_bytes + b"\x00" * w_pad_len)
                weights_cursor += len(w_raw_bytes) + w_pad_len

                epi_raw = b"".join(
                    ChannelEpilogue(int(eff_b_full[c]), int(mult_full[c]), int(rsh_full[c]), int(wzp_s8_full[c])).pack()
                    for c in range(layer.out_c)
                )
                if layer.fused_lut:
                    assert layer.lut_bytes is not None and len(layer.lut_bytes) == 256
                    epi_pad = align_up(len(epi_raw), LITEXNN_ALIGN_BYTES) - len(epi_raw)
                    epi_raw = epi_raw + (b"\x00" * epi_pad) + layer.lut_bytes
                epi_pkg_off = _append_epilogue_aligned(epi_raw)

                flags = base_flags | LayerFlags.PER_CHANNEL_REQ
                if grp_sz > 0:
                    flags |= LayerFlags.GROUP_QUANT
                elif has_asym_wzp:
                    flags |= LayerFlags.ASYM_WEIGHT_ZP
                if layer.fused_lut:
                    flags |= LayerFlags.FUSED_LUT
                dil_packed = 0 if (dh, dw) == (1, 1) else (((dh & 0xF) << 4) | (dw & 0xF))
                grp_log2_u8 = int(round(math.log2(grp_sz))) if grp_sz > 0 else 0
                aux_lo, aux_hi = LayerDesc.pack_aux_u16(groups if groups > 1 else 0)
                desc = LayerDesc(
                    op_type          = int(OpType.CONV_TRANSPOSE2D),
                    act_type         = int(layer.act_type),
                    in_dtype         = int(layer.in_dtype),
                    w_dtype          = int(layer.w_dtype),
                    out_dtype        = out_dtype_field,
                    flags            = int(flags),
                    in_h             = layer.in_h,
                    in_w             = layer.in_w,
                    in_c             = layer.in_c,
                    out_h            = layer.out_h,
                    out_w            = layer.out_w,
                    out_c            = layer.out_c,
                    m_padded         = layer.out_h * layer.out_w,
                    n_padded         = dst_stride,
                    k_padded         = kh * kw * (layer.in_c // groups),
                    kernel_packed    = LayerDesc.pack_kernel(kh, kw, sh, sw),
                    in_arena_off     = in_off,
                    out_arena_off    = out_off,
                    weight_pkg_off   = w_pkg_off,
                    epilogue_pkg_off = epi_pkg_off,
                    pads_packed      = LayerDesc.pack_pads(pt, pl, pb, pr),
                    clamp_min        = layer.clamp_min,
                    clamp_max        = layer.clamp_max,
                    in_zp            = layer.in_zp,
                    out_zp           = layer.out_zp,
                    reserved0        = dil_packed,
                    reserved1        = grp_log2_u8,
                    reserved3        = aux_lo,
                    reserved4        = aux_hi,
                    reserved5        = sub_flags,
                )

        elif layer.op_type in (OpType.MAXPOOL2D, OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D):
            kh, kw = layer.kernel_shape
            sh, sw = layer.strides
            dh, dw = layer.dilations
            pt, pl, pb, pr = layer.pads
            if not layer.count_include_pad and (pt, pl, pb, pr) != (0, 0, 0, 0):
                sub_flags |= SUBFLAG_POOL_EXCLUDE_PAD

            pre_dt = layer.pre_lut_dtype if layer.fused_lut and layer.pre_lut_dtype is not None else layer.out_dtype
            can_hw = has_spatial2d and _spatial_dw_or_pool_can_hw(layer, in1_strided, hw_config)
            if can_hw and (layer.in_dtype == DType.UINT8 or pre_dt == DType.UINT8 or layer.fused_lut):
                if not has_pointwise:
                    can_hw = False
                else:
                    req_features |= HWFeature.POINTWISE

            epi_pkg_off = 0
            pool_needs_requant = (
                layer.op_type in (OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D) or
                layer.in_zp != layer.out_zp or
                layer.in_dtype != pre_dt or
                not np.isclose(layer.in1_scale, layer.out_scale)
            )
            raw_epi = b""
            if pool_needs_requant:
                denom = (kh * kw) if layer.op_type in (OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D) else 1
                m_s, r_s = quantize_multiplier((layer.in1_scale / layer.out_scale) / float(denom))
                raw_epi = ChannelEpilogue(
                    effective_bias = int(-denom * layer.in_zp),
                    mult           = int(m_s),
                    rshift         = int(r_s),
                ).pack()

            flags = base_flags
            if can_hw:
                flags |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.SPATIAL2D
                m_padded = align_up(layer.out_h * layer.out_w, tm)
                n_padded = align_up(layer.out_c, tn)
            else:
                m_padded = layer.out_h * layer.out_w
                n_padded = dst_stride

            if layer.fused_lut:
                assert layer.lut_bytes is not None and len(layer.lut_bytes) == 256
                flags |= LayerFlags.FUSED_LUT
                req_features |= HWFeature.POINTWISE
                epi_pad = align_up(len(raw_epi), LITEXNN_ALIGN_BYTES) - len(raw_epi)
                raw_epi = raw_epi + (b"\x00" * epi_pad) + layer.lut_bytes

            if raw_epi:
                epi_pkg_off = _append_epilogue_aligned(raw_epi)

            k_pack = 0 if layer.op_type == OpType.GLOBAL_AVGPOOL2D else LayerDesc.pack_kernel(kh, kw, sh, sw)
            dil_packed = 0 if (dh, dw) == (1, 1) else (((dh & 0xF) << 4) | (dw & 0xF))

            desc = LayerDesc(
                op_type          = int(layer.op_type),
                act_type         = int(layer.act_type),
                in_dtype         = int(layer.in_dtype),
                w_dtype          = int(DType.INT8),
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
                k_padded         = layer.in_c,
                kernel_packed    = k_pack,
                in_arena_off     = in_off,
                in2_arena_off    = 0,
                out_arena_off    = out_off,
                weight_pkg_off   = 0,
                epilogue_pkg_off = epi_pkg_off,
                pads_packed      = LayerDesc.pack_pads(pt, pl, pb, pr),
                clamp_min        = layer.clamp_min,
                clamp_max        = layer.clamp_max,
                in_zp            = layer.in_zp,
                out_zp           = layer.out_zp,
                reserved0        = dil_packed,
                reserved1        = 1 if pool_needs_requant else 0,
                reserved5        = sub_flags,
            )

        elif layer.op_type == OpType.FLATTEN_RESHAPE:
            flags = LayerFlags.IN_PLACE_ALIAS if in_off == out_off else LayerFlags.NONE
            desc = LayerDesc(
                op_type       = int(OpType.FLATTEN_RESHAPE),
                act_type      = int(ActType.NONE),
                in_dtype      = int(layer.in_dtype),
                w_dtype       = int(DType.INT8),
                out_dtype     = out_dtype_field,
                flags         = int(flags),
                in_h          = layer.in_h,
                in_w          = layer.in_w,
                in_c          = layer.in_c,
                out_h         = layer.out_h,
                out_w         = layer.out_w,
                out_c         = layer.out_c,
                m_padded      = layer.out_h * layer.out_w,
                n_padded      = layer.out_c,
                k_padded      = layer.in_c,
                in_arena_off  = in_off,
                out_arena_off = out_off,
                in_zp         = layer.in_zp,
                out_zp        = layer.out_zp,
            )

        elif layer.op_type in (OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL):
            r_in2 = _root(layer.inputs[1])
            in2_strided = (r_in2 in strided_roots)
            s2_stride = align_up(layer.in_c, tn) if in2_strided else layer.in_c
            in2_off = arena_plan[layer.inputs[1]].offset

            if layer.in2_dtype == DType.UINT8:
                sub_flags |= SUBFLAG_IN2_UINT8
            if in2_strided:
                sub_flags |= SUBFLAG_STRIDED_IN2

            flags = base_flags
            if layer.broadcast_in2:
                flags |= LayerFlags.BROADCAST_IN2
            if layer.fused_lut:
                flags |= LayerFlags.FUSED_LUT

            can_flat = (
                not layer.broadcast_in2 and
                not in1_strided and
                not in2_strided and
                not out_strided
            )
            row_bytes_aligned = align_up(layer.out_c, dma_bytes)
            can_row_hw = (
                (s1_stride % dma_bytes == 0) and
                (layer.broadcast_in2 or (s2_stride % dma_bytes == 0)) and
                (dst_stride % dma_bytes == 0) and
                row_bytes_aligned <= s1_stride and
                (layer.broadcast_in2 or row_bytes_aligned <= s2_stride) and
                row_bytes_aligned <= dst_stride
            )

            if has_pointwise and (can_row_hw or can_flat):
                flags |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.POINTWISE
                if not can_row_hw and can_flat:
                    sub_flags |= SUBFLAG_FLAT_STREAM

            if layer.op_type == OpType.ELEMWISE_ADD:
                z1_s = (int(layer.in_zp) - 128) if layer.in_dtype == DType.UINT8 else int(layer.in_zp)
                z2_s = (int(layer.in2_zp) - 128) if layer.in2_dtype == DType.UINT8 else int(layer.in2_zp)
                raw_epi = (
                    ChannelEpilogue(-z1_s, int(layer.mult_i32[0]), int(layer.rshift_u8[0])).pack() +
                    ChannelEpilogue(-z2_s, int(layer.mult_i32[1]), int(layer.rshift_u8[1])).pack()
                )
            else:
                raw_epi = ChannelEpilogue(0, int(layer.mult_i32[0]), int(layer.rshift_u8[0])).pack()

            if layer.fused_lut:
                assert layer.lut_bytes is not None and len(layer.lut_bytes) == 256
                raw_epi = raw_epi + (b"\x00" * (64 - len(raw_epi))) + layer.lut_bytes
            epi_pkg_off = _append_epilogue_aligned(raw_epi)

            desc = LayerDesc(
                op_type          = int(layer.op_type),
                act_type         = int(layer.act_type),
                in_dtype         = int(layer.in_dtype),
                w_dtype          = int(layer.in2_dtype),
                out_dtype        = out_dtype_field,
                flags            = int(flags),
                in_h             = layer.in_h,
                in_w             = layer.in_w,
                in_c             = layer.in_c,
                out_h            = layer.out_h,
                out_w            = layer.out_w,
                out_c            = layer.out_c,
                m_padded         = layer.out_h * layer.out_w,
                n_padded         = dst_stride,
                k_padded         = s1_stride,
                in_arena_off     = in_off,
                in2_arena_off    = in2_off,
                out_arena_off    = out_off,
                epilogue_pkg_off = epi_pkg_off,
                clamp_min        = layer.clamp_min,
                clamp_max        = layer.clamp_max,
                in_zp            = layer.in_zp,
                out_zp           = layer.out_zp,
                reserved2        = layer.in2_zp & 0xFF,
                reserved5        = sub_flags,
            )

        elif layer.op_type == OpType.LUT_ACT:
            assert layer.lut_bytes is not None and len(layer.lut_bytes) == 256
            epi_pkg_off = _append_epilogue_aligned(layer.lut_bytes)
            flags = base_flags
            can_flat = (not in1_strided) and (not out_strided)
            can_row_hw = (
                (s1_stride % dma_bytes == 0) and
                (dst_stride % dma_bytes == 0) and
                align_up(layer.out_c, dma_bytes) <= s1_stride and
                align_up(layer.out_c, dma_bytes) <= dst_stride
            )
            if has_pointwise and (can_row_hw or can_flat):
                flags |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.POINTWISE
                if not can_row_hw and can_flat:
                    sub_flags |= SUBFLAG_FLAT_STREAM

            desc = LayerDesc(
                op_type          = int(OpType.LUT_ACT),
                act_type         = int(ActType.NONE),
                in_dtype         = int(layer.in_dtype),
                w_dtype          = int(DType.INT8),
                out_dtype        = out_dtype_field,
                flags            = int(flags),
                in_h             = layer.in_h,
                in_w             = layer.in_w,
                in_c             = layer.in_c,
                out_h            = layer.out_h,
                out_w            = layer.out_w,
                out_c            = layer.out_c,
                m_padded         = layer.out_h * layer.out_w,
                n_padded         = dst_stride,
                k_padded         = s1_stride,
                in_arena_off     = in_off,
                out_arena_off    = out_off,
                epilogue_pkg_off = epi_pkg_off,
                clamp_min        = layer.clamp_min,
                clamp_max        = layer.clamp_max,
                in_zp            = layer.in_zp,
                out_zp           = layer.out_zp,
                reserved5        = sub_flags,
            )

        elif layer.op_type == OpType.CONCAT:
            flags = base_flags
            epi_pkg_off = 0
            if layer.fused_lut and layer.lut_bytes is not None:
                flags |= LayerFlags.FUSED_LUT
                epi_pkg_off = _append_epilogue_aligned(layer.lut_bytes)

            if layer.concat_axis == 0:
                sub_flags |= SUBFLAG_AXIS_H
                can_hw = (
                    ((layer.aux_offset * layer.out_w * dst_stride) % dma_bytes == 0) and
                    (
                        (s1_stride == dst_stride == layer.in_c and ((layer.in_h * layer.in_w * layer.in_c) % dma_bytes == 0)) or
                        ((s1_stride % dma_bytes == 0) and (dst_stride % dma_bytes == 0) and align_up(layer.in_c, dma_bytes) <= dst_stride)
                    )
                )
            elif layer.concat_axis == 1:
                sub_flags |= SUBFLAG_AXIS_W
                can_hw = (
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
                        (out_strided and (layer.aux_offset + layer.in_c == layer.out_c) and
                         (layer.aux_offset + align_up(layer.in_c, dma_bytes) <= dst_stride))
                    )
                )

            if has_pointwise and can_hw:
                flags |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.POINTWISE

            aux_lo, aux_hi = LayerDesc.pack_aux_u16(layer.aux_offset)
            desc = LayerDesc(
                op_type          = int(OpType.CONCAT),
                act_type         = int(layer.act_type),
                in_dtype         = int(layer.in_dtype),
                w_dtype          = int(DType.INT8),
                out_dtype        = out_dtype_field,
                flags            = int(flags),
                in_h             = layer.in_h,
                in_w             = layer.in_w,
                in_c             = layer.in_c,
                out_h            = layer.out_h,
                out_w            = layer.out_w,
                out_c            = layer.out_c,
                m_padded         = layer.out_h * layer.out_w,
                n_padded         = dst_stride,
                k_padded         = s1_stride,
                in_arena_off     = in_off,
                out_arena_off    = out_off,
                epilogue_pkg_off = epi_pkg_off,
                clamp_min        = layer.clamp_min,
                clamp_max        = layer.clamp_max,
                in_zp            = layer.in_zp,
                out_zp           = layer.out_zp,
                reserved3        = aux_lo,
                reserved4        = aux_hi,
                reserved5        = sub_flags,
            )

        elif layer.op_type == OpType.SLICE:
            h0, w0, c0 = layer.slice_starts
            hs, ws, cs = layer.slice_steps
            flags = base_flags

            can_hw = False
            if (hs, ws, cs) == (1, 1, 1):
                if c0 == 0 and layer.out_c == layer.in_c and s1_stride == dst_stride:
                    can_hw = (layer.out_h <= 65535) and ((s1_stride % dma_bytes) == 0)
                elif h0 == 0 and w0 == 0 and layer.out_h == layer.in_h and layer.out_w == layer.in_w:
                    row_b = align_up(layer.out_c, dma_bytes)
                    can_hw = (
                        (c0 % dma_bytes == 0) and
                        (s1_stride % dma_bytes == 0) and
                        (dst_stride % dma_bytes == 0) and
                        (
                            (layer.out_c % dma_bytes == 0) or
                            (out_strided and (c0 + row_b <= s1_stride) and (row_b <= dst_stride))
                        )
                    )

            if has_pointwise and can_hw:
                flags |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.POINTWISE

            pads_slice = LayerDesc.pack_pads(h0 & 0xFF, w0 & 0xFF, (h0 >> 8) & 0xFF, (w0 >> 8) & 0xFF)
            steps_pack = 0 if (hs, ws, cs) == (1, 1, 1) else LayerDesc.pack_kernel(hs, ws, cs, 1)
            aux_lo, aux_hi = LayerDesc.pack_aux_u16(c0)

            desc = LayerDesc(
                op_type       = int(OpType.SLICE),
                act_type      = int(ActType.NONE),
                in_dtype      = int(layer.in_dtype),
                w_dtype       = int(DType.INT8),
                out_dtype     = out_dtype_field,
                flags         = int(flags),
                in_h          = layer.in_h,
                in_w          = layer.in_w,
                in_c          = layer.in_c,
                out_h         = layer.out_h,
                out_w         = layer.out_w,
                out_c         = layer.out_c,
                m_padded      = layer.out_h * layer.out_w,
                n_padded      = dst_stride,
                k_padded      = s1_stride,
                kernel_packed = steps_pack,
                in_arena_off  = in_off,
                out_arena_off = out_off,
                pads_packed   = pads_slice,
                in_zp         = layer.in_zp,
                out_zp        = layer.out_zp,
                reserved3     = aux_lo,
                reserved4     = aux_hi,
                reserved5     = sub_flags,
            )

        elif layer.op_type == OpType.PAD:
            pt, pl, pb, pr = layer.pads
            pc0, pc1 = layer.pad_channels
            flags = base_flags
            can_hw = (
                pc0 == 0 and pc1 == 0 and
                layer.out_h <= 65535 and
                s1_stride == dst_stride and
                (s1_stride % dma_bytes == 0)
            )
            if has_pointwise and can_hw:
                flags |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.POINTWISE

            aux_lo, aux_hi = LayerDesc.pack_aux_u16(pc0)
            desc = LayerDesc(
                op_type       = int(OpType.PAD),
                act_type      = int(ActType.NONE),
                in_dtype      = int(layer.in_dtype),
                w_dtype       = int(DType.INT8),
                out_dtype     = out_dtype_field,
                flags         = int(flags),
                in_h          = layer.in_h,
                in_w          = layer.in_w,
                in_c          = layer.in_c,
                out_h         = layer.out_h,
                out_w         = layer.out_w,
                out_c         = layer.out_c,
                m_padded      = layer.out_h * layer.out_w,
                n_padded      = dst_stride,
                k_padded      = s1_stride,
                in_arena_off  = in_off,
                out_arena_off = out_off,
                pads_packed   = LayerDesc.pack_pads(pt, pl, pb, pr),
                in_zp         = layer.in_zp,
                out_zp        = layer.out_zp,
                reserved2     = layer.pad_value & 0xFF,
                reserved3     = aux_lo,
                reserved4     = aux_hi,
                reserved5     = sub_flags,
            )

        elif layer.op_type == OpType.RESIZE_NEAREST:
            sh, sw = layer.resize_scales
            flags = base_flags
            can_hw = (
                1 <= sh <= 15 and
                1 <= sw <= 15 and
                layer.in_h <= 65535 and
                layer.in_w <= 65535 and
                s1_stride == dst_stride and
                (s1_stride % dma_bytes == 0) and
                s1_stride <= (tm * tk)
            )
            if has_pointwise and can_hw:
                flags |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.POINTWISE

            rsz_pack = (((sh & 0xF) << 4) | (sw & 0xF)) if (sh <= 15 and sw <= 15) else 0
            desc = LayerDesc(
                op_type       = int(OpType.RESIZE_NEAREST),
                act_type      = int(ActType.NONE),
                in_dtype      = int(layer.in_dtype),
                w_dtype       = int(DType.INT8),
                out_dtype     = out_dtype_field,
                flags         = int(flags),
                in_h          = layer.in_h,
                in_w          = layer.in_w,
                in_c          = layer.in_c,
                out_h         = layer.out_h,
                out_w         = layer.out_w,
                out_c         = layer.out_c,
                m_padded      = layer.out_h * layer.out_w,
                n_padded      = dst_stride,
                k_padded      = s1_stride,
                in_arena_off  = in_off,
                out_arena_off = out_off,
                in_zp         = layer.in_zp,
                out_zp        = layer.out_zp,
                reserved1     = rsz_pack,
                reserved5     = sub_flags,
            )

        elif layer.op_type == OpType.BATCHED_MATMUL:
            r_in2 = _root(layer.inputs[1])
            batch, m_per, tot_m, b_cols, _, b_tot_rows = _bmm_dims(layer)
            in2_strided = (
                (r_in2 in strided_roots) or
                (b_tot_rows == 1 and align_up(b_cols, tn) > b_cols and (align_up(b_cols, tn) % dma_bytes) == 0)
            )
            in2_off = arena_plan[layer.inputs[1]].offset

            if layer.in2_dtype == DType.UINT8:
                sub_flags |= SUBFLAG_IN2_UINT8
            if in2_strided:
                sub_flags |= SUBFLAG_STRIDED_IN2

            b_dt = layer.in2_dtype
            pre_dt = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
            needs_pw = (
                layer.in_dtype == DType.UINT8 or
                b_dt == DType.UINT8 or
                pre_dt == DType.UINT8 or
                layer.fused_lut
            )
            if needs_pw:
                if not has_pointwise:
                    raise ValueError(
                        f"BatchedMatMul layer '{layer.name}' requires HWFeature.POINTWISE, "
                        f"but target features={hw_config.features_expr!r}."
                    )
                req_features |= HWFeature.POINTWISE

            k_padded = align_up(layer.in_c, tk)
            n_padded = align_up(layer.out_c, tn)
            can_hw = _bmm_can_hw(layer, in1_strided, in2_strided, hw_config)

            raw_b_arr = (
                np.asarray(layer.raw_bias_i32, dtype=np.int32).reshape(-1)
                if layer.raw_bias_i32 is not None else np.zeros((1,), dtype=np.int32)
            )
            mult_arr = np.asarray(layer.mult_i32, dtype=np.int32).reshape(-1)
            rsh_arr = np.asarray(layer.rshift_u8, dtype=np.uint8).reshape(-1)
            per_ch = (layer.out_c > 1) and (
                int(np.unique(mult_arr).size) > 1 or
                int(np.unique(rsh_arr).size) > 1 or
                int(np.unique(raw_b_arr).size) > 1
            )

            za_s8 = (int(layer.in_zp) - 128) if layer.in_dtype == DType.UINT8 else int(layer.in_zp)
            zb_s8 = (int(layer.in2_zp) - 128) if b_dt == DType.UINT8 else int(layer.in2_zp)
            zp_bias_term = int(k_padded) * za_s8 * zb_s8

            if per_ch:
                n_epi = n_padded if can_hw else layer.out_c
                eb_vec = np.zeros((n_epi,), dtype=np.int32)
                mu_vec = np.zeros((n_epi,), dtype=np.int32)
                rs_vec = np.zeros((n_epi,), dtype=np.uint8)
                rb_full = np.broadcast_to(raw_b_arr, (layer.out_c,)).astype(np.int64)
                eb_vec[:layer.out_c] = ((rb_full + zp_bias_term) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
                mu_vec[:layer.out_c] = np.broadcast_to(mult_arr, (layer.out_c,))
                rs_vec[:layer.out_c] = np.broadcast_to(rsh_arr, (layer.out_c,))
                epi_raw = b"".join(
                    ChannelEpilogue(int(eb_vec[c]), int(mu_vec[c]), int(rs_vec[c]), 0).pack()
                    for c in range(n_epi)
                )
            else:
                u32_b0 = (int(raw_b_arr[0]) + zp_bias_term) & 0xFFFFFFFF
                eff_b0 = u32_b0 - (1 << 32) if u32_b0 >= (1 << 31) else u32_b0
                epi_raw = ChannelEpilogue(int(eff_b0), int(mult_arr[0]), int(rsh_arr[0]), 0).pack()

            if layer.fused_lut:
                assert layer.lut_bytes is not None and len(layer.lut_bytes) == 256
                epi_pad = align_up(len(epi_raw), LITEXNN_ALIGN_BYTES) - len(epi_raw)
                epi_raw = epi_raw + (b"\x00" * epi_pad) + layer.lut_bytes
            epi_pkg_off = _append_epilogue_aligned(epi_raw)

            flags = base_flags
            if can_hw:
                flags |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.TRANSFORMER
                m_pad_per = align_up(m_per, tm)
                m_padded = (batch * m_pad_per) if (batch * m_pad_per) <= 65535 else m_pad_per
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

            aux_lo, aux_hi = LayerDesc.pack_aux_u16(batch)
            desc = LayerDesc(
                op_type          = int(OpType.BATCHED_MATMUL),
                act_type         = int(layer.act_type),
                in_dtype         = int(layer.in_dtype),
                w_dtype          = int(b_dt),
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
                in_arena_off     = in_off,
                in2_arena_off    = in2_off,
                out_arena_off    = out_off,
                epilogue_pkg_off = epi_pkg_off,
                clamp_min        = layer.clamp_min,
                clamp_max        = layer.clamp_max,
                in_zp            = layer.in_zp,
                out_zp           = layer.out_zp,
                reserved2        = layer.in2_zp & 0xFF,
                reserved3        = aux_lo,
                reserved4        = aux_hi,
                reserved5        = sub_flags,
            )

        elif layer.op_type == OpType.TRANSPOSE_2D:
            batch = max(1, int(layer.batch_count))
            if layer.in_dtype == DType.UINT8 or layer.out_dtype == DType.UINT8:
                if not has_pointwise:
                    raise ValueError(
                        f"Transpose layer '{layer.name}' with UINT8 requires HWFeature.POINTWISE, "
                        f"but target features={hw_config.features_expr!r}."
                    )
                req_features |= HWFeature.POINTWISE

            can_hw = _transpose_can_hw(layer, in1_strided, out_strided, hw_config)
            flags = base_flags
            if can_hw:
                flags |= LayerFlags.HW_ACCELERATED
                if layer.transpose_subop == TRANSPOSE_SUBOP_MAT2D:
                    req_features |= HWFeature.TRANSFORMER
                else:
                    req_features |= HWFeature.POINTWISE

            if layer.transpose_subop == TRANSPOSE_SUBOP_MAT2D:
                m_r = layer.out_c
                hw_out_str = (
                    dst_stride
                    if (out_strided and dst_stride >= align_up(m_r, tm) and (dst_stride % dma_bytes) == 0)
                    else align_up(m_r, tm)
                )
                m_padded = min(65535, batch * align_up(m_r, tm)) if can_hw else min(65535, layer.out_h * layer.out_w)
                n_padded = hw_out_str if can_hw else dst_stride
            else:
                m_padded = min(65535, layer.out_h * layer.out_w)
                n_padded = dst_stride

            aux_lo, aux_hi = LayerDesc.pack_aux_u16(batch)
            desc = LayerDesc(
                op_type       = int(OpType.TRANSPOSE_2D),
                act_type      = int(ActType.NONE),
                in_dtype      = int(layer.in_dtype),
                w_dtype       = int(DType.INT8),
                out_dtype     = out_dtype_field,
                flags         = int(flags),
                in_h          = layer.in_h,
                in_w          = layer.in_w,
                in_c          = layer.in_c,
                out_h          = layer.out_h,
                out_w          = layer.out_w,
                out_c          = layer.out_c,
                m_padded      = m_padded,
                n_padded      = n_padded,
                k_padded      = s1_stride,
                in_arena_off  = in_off,
                out_arena_off = out_off,
                clamp_min     = layer.clamp_min,
                clamp_max     = layer.clamp_max,
                in_zp         = layer.in_zp,
                out_zp        = layer.out_zp,
                reserved0     = int(layer.transpose_subop) & 0xFF,
                reserved3     = aux_lo,
                reserved4     = aux_hi,
                reserved5     = sub_flags,
            )

        elif layer.op_type in (OpType.LAYERNORM, OpType.RMSNORM):
            is_rms = (layer.op_type == OpType.RMSNORM)
            pre_dt = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
            if layer.in_dtype == DType.UINT8 or pre_dt == DType.UINT8 or layer.fused_lut:
                if not has_pointwise:
                    raise ValueError(
                        f"Norm layer '{layer.name}' requires HWFeature.POINTWISE, "
                        f"but target features={hw_config.features_expr!r}."
                    )
                req_features |= HWFeature.POINTWISE

            if layer.gamma_q16 is not None:
                eps_q16 = int(layer.eps_q16)
                gamma_q16 = np.broadcast_to(np.asarray(layer.gamma_q16, dtype=np.int32).reshape(-1), (layer.in_c,))
                beta_q16 = (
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
                eps_q16     = eps_q16,
                gamma_q16   = gamma_q16,
                beta_q16    = None if is_rms else beta_q16,
                per_channel = per_ch,
                align       = 1,
            )
            if layer.fused_lut:
                assert layer.lut_bytes is not None and len(layer.lut_bytes) == 256
                epi_pad = align_up(len(raw_epi), LITEXNN_ALIGN_BYTES) - len(raw_epi)
                raw_epi = raw_epi + (b"\x00" * epi_pad) + layer.lut_bytes
            epi_pkg_off = _append_epilogue_aligned(raw_epi)

            m_rows = layer.out_h * layer.out_w
            row_bytes = align_up(layer.in_c, dma_bytes)
            can_hw = _norm_or_softmax_can_hw(layer, in1_strided, out_strided, hw_config)
            flags = base_flags
            if per_ch:
                flags |= LayerFlags.PER_CHANNEL_REQ
            if layer.fused_lut:
                flags |= LayerFlags.FUSED_LUT
            if can_hw:
                flags |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.TRANSFORMER
                hw_out_str = dst_stride if out_strided else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_bytes)
                n_padded = dst_stride if out_strided else hw_out_str
            else:
                n_padded = dst_stride

            desc = LayerDesc(
                op_type          = int(layer.op_type),
                act_type         = int(layer.act_type),
                in_dtype         = int(layer.in_dtype),
                w_dtype          = int(DType.INT8),
                out_dtype        = out_dtype_field,
                flags            = int(flags),
                in_h             = layer.in_h,
                in_w             = layer.in_w,
                in_c             = layer.in_c,
                out_h            = layer.out_h,
                out_w            = layer.out_w,
                out_c            = layer.out_c,
                m_padded         = min(65535, m_rows),
                n_padded         = n_padded,
                k_padded         = s1_stride,
                in_arena_off     = in_off,
                out_arena_off    = out_off,
                epilogue_pkg_off = epi_pkg_off,
                clamp_min        = layer.clamp_min,
                clamp_max        = layer.clamp_max,
                in_zp            = layer.in_zp,
                out_zp           = layer.out_zp,
                reserved5        = sub_flags,
            )

        elif layer.op_type == OpType.SOFTMAX:
            pre_dt = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
            if layer.in_dtype == DType.UINT8 or pre_dt == DType.UINT8 or layer.fused_lut:
                if not has_pointwise:
                    raise ValueError(
                        f"Softmax layer '{layer.name}' requires HWFeature.POINTWISE, "
                        f"but target features={hw_config.features_expr!r}."
                    )
                req_features |= HWFeature.POINTWISE

            exp_mult_arr, exp_shift_arr = quantize_multiplier(float(layer.in1_scale) * 32.0)
            inv_out_q16 = max(1, int(math.floor((1.0 / float(layer.out_scale)) * 65536.0 + 0.5)))
            inv_i32 = inv_out_q16 if inv_out_q16 < (1 << 31) else (inv_out_q16 - (1 << 32))
            raw_epi = ChannelEpilogue(
                effective_bias = int(inv_i32),
                mult           = int(exp_mult_arr),
                rshift         = int(exp_shift_arr),
            ).pack()
            if layer.fused_lut:
                assert layer.lut_bytes is not None and len(layer.lut_bytes) == 256
                epi_pad = align_up(len(raw_epi), LITEXNN_ALIGN_BYTES) - len(raw_epi)
                raw_epi = raw_epi + (b"\x00" * epi_pad) + layer.lut_bytes
            epi_pkg_off = _append_epilogue_aligned(raw_epi)

            m_rows = layer.out_h * layer.out_w
            row_bytes = align_up(layer.in_c, dma_bytes)
            can_hw = _norm_or_softmax_can_hw(layer, in1_strided, out_strided, hw_config)
            flags = base_flags
            if layer.fused_lut:
                flags |= LayerFlags.FUSED_LUT
            if can_hw:
                flags |= LayerFlags.HW_ACCELERATED
                req_features |= HWFeature.TRANSFORMER
                hw_out_str = dst_stride if out_strided else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_bytes)
                n_padded = dst_stride if out_strided else hw_out_str
            else:
                n_padded = dst_stride

            desc = LayerDesc(
                op_type          = int(OpType.SOFTMAX),
                act_type         = int(ActType.NONE),
                in_dtype         = int(layer.in_dtype),
                w_dtype          = int(DType.INT8),
                out_dtype        = out_dtype_field,
                flags            = int(flags),
                in_h             = layer.in_h,
                in_w             = layer.in_w,
                in_c             = layer.in_c,
                out_h            = layer.out_h,
                out_w            = layer.out_w,
                out_c            = layer.out_c,
                m_padded         = min(65535, m_rows),
                n_padded         = n_padded,
                k_padded         = s1_stride,
                in_arena_off     = in_off,
                out_arena_off    = out_off,
                epilogue_pkg_off = epi_pkg_off,
                clamp_min        = layer.clamp_min,
                clamp_max        = layer.clamp_max,
                in_zp            = layer.in_zp,
                out_zp           = layer.out_zp,
                reserved5        = sub_flags,
            )

        elif layer.op_type == OpType.ARGMAX:
            desc = LayerDesc(
                op_type       = int(OpType.ARGMAX),
                act_type      = int(ActType.NONE),
                in_dtype      = int(layer.in_dtype),
                w_dtype       = int(DType.INT8),
                out_dtype     = out_dtype_field,
                flags         = int(base_flags & LayerFlags.STRIDED_IN),
                in_h          = layer.in_h,
                in_w          = layer.in_w,
                in_c          = layer.in_c,
                out_h         = layer.out_h,
                out_w         = layer.out_w,
                out_c         = 1,
                m_padded      = layer.in_h * layer.in_w,
                n_padded      = 1,
                k_padded      = s1_stride,
                in_arena_off  = in_off,
                out_arena_off = out_off,
            )

        else:
            raise ValueError(f"Cannot lower unsupported OpType {layer.op_type}.")

        layer_descs.append(desc)
        layer_names.append(layer.name)

    if (int(req_features) & ~int(hw_config.features)) != 0:
        raise ValueError(
            f"Compiled model requires HWFeature {HWFeature.format_expr(req_features)!r}, "
            f"which exceeds target HardwareConfig features {hw_config.features_expr!r}."
        )

    return LoweredProgram(
        graph_name        = graph_ir.name,
        hw_config         = hw_config,
        layer_descs       = layer_descs,
        layer_names       = layer_names,
        weights_blob      = b"".join(weights_chunks),
        epilogue_blob     = b"".join(epilogue_chunks),
        arena_bytes       = arena_bytes,
        arena_plan        = arena_plan,
        scratch_offset    = scratch_offset,
        scratch_bytes     = scratch_bytes,
        input_offset      = arena_plan[graph_ir.input_name].offset,
        input_bytes       = graph_ir.input_tensor.nbytes,
        output_offset     = arena_plan[graph_ir.output_name].offset,
        output_bytes      = graph_ir.output_tensor.nbytes,
        input_zp          = graph_ir.input_zp,
        output_zp         = graph_ir.output_zp,
        input_scale       = graph_ir.input_scale,
        output_scale      = graph_ir.output_scale,
        input_nchw_shape  = graph_ir.input_nchw_shape,
        output_shape      = graph_ir.output_onnx_shape,
        input_dtype       = graph_ir.input_dtype,
        output_dtype      = graph_ir.output_dtype,
        required_features = req_features,
    )
