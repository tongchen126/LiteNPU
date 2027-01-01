#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Private clean-room numerical, packing, stride, and transform helpers for the v6 oracle.

The clean-room v6 numpy golden oracle (`litenpu.compiler.emulator`) is the independent
referee for compiler output.  It must not share function-level math, packing, stride,
quantization, or geometry-transform implementations with the ONNX frontend, compiler
passes, or mock runtime, otherwise a single rounding/layout bug could pass both player
and referee.  Every function in this module therefore owns an independent implementation
with exact numerical semantics; only pure constants and closed enums/types are imported
from `litenpu.common`.  This module never imports ONNX, compiler plan/layout/pass/
emitter/packer/diagnostics modules, or driver/runtime code.
"""

from __future__ import annotations

import math

import numpy as np

from litenpu.common import (
    DType,
    IO_LAYOUT_NCHW,
    IO_LAYOUT_NCL,
    IO_PREPACK_CH_PAD_NHWC,
    IO_PREPACK_NONE,
    LITENPU_ALIGN_BYTES,
    LITENPU_PAD64_CONFLICT_MOD,
    LITENPU_PAD64_EXTRA_BYTES,
    LITENPU_PAD64_MIN_STRIDE,
    LOWBIT_GROUP_ENTRY_BYTES,
    LOWBIT_GROUP_SIZES,
    RESIZE_COORD_ALIGN_CORNERS,
    RESIZE_COORD_ASYMMETRIC,
    RESIZE_MODE_BILINEAR,
)


# Deterministic Integer Requantization / Alignment / Stride Helpers ---------------------------------

def requantize_int32(
    acc_i32: np.ndarray,
    effective_bias_i32: np.ndarray,
    mult_i32: np.ndarray,
    total_rshift_u8: np.ndarray,
    zp_out: int,
    clamp_min: int = -128,
    clamp_max: int = 127,
    out_dtype: np.dtype = np.int8,
) -> np.ndarray:
    """Bit-exact integer epilogue requantization (64-bit intermediates, zero float ops)."""
    acc   = np.asarray(acc_i32, dtype=np.int64) + np.asarray(effective_bias_i32, dtype=np.int64)
    mult  = np.asarray(mult_i32, dtype=np.int64)
    shift = np.asarray(total_rshift_u8, dtype=np.int64)

    prod  = acc * mult
    round_offset = np.where(shift > 0, np.int64(1) << np.maximum(shift - 1, 0), np.int64(0))
    scaled = ((prod + round_offset) >> shift) + np.int64(zp_out)
    clamped = np.clip(scaled, clamp_min, clamp_max)
    return clamped.astype(out_dtype)


def align_up(value: int, alignment: int = LITENPU_ALIGN_BYTES) -> int:
    """Round `value` up to the next multiple of `alignment`."""
    return ((value + alignment - 1) // alignment) * alignment


def _needs_anti_conflict_pad64(row_bytes: int) -> bool:
    """Return True when `row_bytes` (`>= 1024` and `% 512 == 0`) hits the DDR conflict pattern."""
    return (
        int(row_bytes) >= LITENPU_PAD64_MIN_STRIDE
        and (int(row_bytes) % LITENPU_PAD64_CONFLICT_MOD) == 0
    )


def anti_conflict_row_stride(row_bytes: int) -> int:
    """Pad conflict-prone `512B`-multiple row strides (`>= 1024B`) by `+64` bytes."""
    rb = int(row_bytes)
    if _needs_anti_conflict_pad64(rb):
        return align_up(rb, LITENPU_ALIGN_BYTES) + LITENPU_PAD64_EXTRA_BYTES
    return rb


# IO Binding Prepack Geometry / Byte Helpers --------------------------------------------------------

def _dtype_element_bytes(dtype: int | DType) -> int:
    """Return unpacked element byte size for IO dtype codes (`INT4/UINT4` packed -> 1)."""
    try:
        dt = DType(int(dtype))
    except (TypeError, ValueError):
        return 0
    if dt in (DType.INT4, DType.UINT4):
        return 1
    return max(1, (int(dt.bitwidth) + 7) // 8)


def _io_binding_logical_channels(b) -> int:
    """Return logical channel count for a binding using its declared layout/shape."""
    ndim  = max(1, min(4, int(b.ndim)))
    shape = [int(b.shape0), int(b.shape1), int(b.shape2), int(b.shape3)][:ndim]
    layout = int(b.layout)
    if layout in (IO_LAYOUT_NCHW, IO_LAYOUT_NCL) and ndim >= 2:
        return max(0, shape[1])
    return max(0, shape[-1])


def _io_binding_logical_rows(b) -> int:
    """Return logical row count (`N*H*W` / `N*L` / flattened rows) for a binding."""
    ndim  = max(1, min(4, int(b.ndim)))
    shape = [int(b.shape0), int(b.shape1), int(b.shape2), int(b.shape3)][:ndim]
    layout = int(b.layout)
    if layout == IO_LAYOUT_NCHW and ndim >= 4:
        return max(0, shape[0] * shape[2] * shape[3])
    if layout == IO_LAYOUT_NCHW and ndim == 3:
        return max(0, shape[0] * shape[2])
    if layout == IO_LAYOUT_NCL and ndim >= 3:
        return max(0, shape[0] * shape[2])
    prod = 1
    for v in shape:
        if v <= 0:
            return 0
        prod *= v
    ch = _io_binding_logical_channels(b)
    if ch <= 0 or (prod % ch) != 0:
        return 0
    return max(0, prod // ch)


def io_binding_requires_prepack(b) -> bool:
    """Return True when a binding requests the v6 input-prepack kind."""
    return int(getattr(b, "prepack_kind", IO_PREPACK_NONE)) != IO_PREPACK_NONE


def io_binding_storage_bytes(b) -> int:
    """Return bytes occupied by this binding inside the internal arena/staging buffer."""
    if not io_binding_requires_prepack(b):
        return int(b.byte_size)
    if int(b.prepack_kind) != IO_PREPACK_CH_PAD_NHWC:
        raise ValueError(f"Unsupported IO prepack kind {int(b.prepack_kind)}.")
    if int(b.dtype) not in (int(DType.INT8), int(DType.UINT8)):
        raise ValueError(f"CH_PAD_NHWC prepack requires INT8/UINT8 dtype, got {int(b.dtype)}.")
    elem = _dtype_element_bytes(int(b.dtype))
    if elem != 1:
        raise ValueError(f"CH_PAD_NHWC prepack requires 8-bit IO dtype, got {int(b.dtype)}.")
    rows = _io_binding_logical_rows(b)
    ch   = _io_binding_logical_channels(b)
    rs   = int(b.row_stride_bytes)
    if rows <= 0 or ch <= 0 or rs < ch * elem or rs > 0xFFFFFFFF:
        raise ValueError(
            f"Invalid prepack geometry rows={rows}, logical_ch={ch}, row_stride_bytes={rs}."
        )
    logical_bytes = rows * ch * elem
    if int(b.byte_size) != logical_bytes:
        raise ValueError(
            f"Prepack binding byte_size={int(b.byte_size)} != logical {rows}*{ch}*{elem}={logical_bytes}."
        )
    storage_bytes = rows * rs
    if storage_bytes > 0xFFFFFFFF:
        raise ValueError(f"Prepack storage bytes {storage_bytes} exceeds 32-bit limit.")
    return storage_bytes


def prepack_io_bytes(b, data: bytes | bytearray | memoryview | np.ndarray) -> bytes:
    """Apply the v6 IO-record input-prepack contract to logical native-layout bytes."""
    raw = (
        np.ascontiguousarray(data).view(np.uint8).reshape(-1).tobytes()
        if isinstance(data, np.ndarray)
        else bytes(data)
    )
    if not io_binding_requires_prepack(b):
        return raw
    if len(raw) != int(b.byte_size):
        raise ValueError(f"Prepack input length {len(raw)} != logical byte_size {int(b.byte_size)}.")
    if int(b.prepack_kind) != IO_PREPACK_CH_PAD_NHWC:
        raise ValueError(f"Unsupported IO prepack kind {int(b.prepack_kind)}.")
    if int(b.dtype) not in (int(DType.INT8), int(DType.UINT8)):
        raise ValueError(f"CH_PAD_NHWC prepack requires INT8/UINT8 dtype, got {int(b.dtype)}.")
    elem = _dtype_element_bytes(int(b.dtype))
    if elem != 1:
        raise ValueError(f"CH_PAD_NHWC prepack requires 8-bit IO dtype, got {int(b.dtype)}.")
    rows = _io_binding_logical_rows(b)
    ch   = _io_binding_logical_channels(b)
    rs   = int(b.row_stride_bytes)
    storage_bytes = io_binding_storage_bytes(b)
    pad_b = int(b.prepack_pad_value) & 0xFF
    out = bytearray([pad_b] * storage_bytes)
    logical_row_bytes = ch * elem
    for r in range(rows):
        src_off = r * logical_row_bytes
        dst_off = r * rs
        out[dst_off:dst_off + logical_row_bytes] = raw[src_off:src_off + logical_row_bytes]
    return bytes(out)


# Pure-Integer Spatial / Norm / Activation / Select Reference Evaluators ----------------------------

def _resize_coord_q16(out_i: int, in_sz: int, out_sz: int, coord_mode: int) -> int:
    """Compute Q16 source coordinate matching the integer bilinear resize contract."""
    if in_sz <= 1 or out_sz <= 0:
        return 0
    max_q16 = (in_sz - 1) << 16
    if coord_mode == RESIZE_COORD_ALIGN_CORNERS:
        if out_sz <= 1:
            return 0
        q16 = (out_i * (in_sz - 1) * 65536) // (out_sz - 1)
    elif coord_mode == RESIZE_COORD_ASYMMETRIC:
        q16 = (out_i * in_sz * 65536) // out_sz
    else:  # half-pixel (default)
        q16 = ((out_i * 2 + 1) * in_sz * 32768) // out_sz - 32768
    if q16 < 0:
        return 0
    if q16 > max_q16:
        return max_q16
    return int(q16)


def eval_resize_bilinear_q16(
    x_nhwc: np.ndarray,
    out_h: int,
    out_w: int,
    resize_mode: int,
    in_zp: int,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    out_dtype: np.dtype,
    requant: bool = False,
    mult_i32: int = 0,
    rshift_u8: int = 0,
) -> np.ndarray:
    """Pure integer Q16 deterministic bilinear (or non-integer nearest) resize."""
    in_h, in_w, in_c = x_nhwc.shape
    is_bilinear = (int(resize_mode) & RESIZE_MODE_BILINEAR) != 0
    coord_mode  = int(resize_mode) & ~RESIZE_MODE_BILINEAR
    x_i64       = x_nhwc.astype(np.int64)

    y_coords = [_resize_coord_q16(oh, in_h, out_h, coord_mode) for oh in range(out_h)]
    x_coords = [_resize_coord_q16(ow, in_w, out_w, coord_mode) for ow in range(out_w)]

    out_i64 = np.empty((out_h, out_w, in_c), dtype=np.int64)
    if is_bilinear:
        for oh, y_q16 in enumerate(y_coords):
            y0   = y_q16 >> 16
            y1   = min(y0 + 1, in_h - 1)
            wy   = y_q16 & 0xFFFF
            w0_y = 65536 - wy
            for ow, x_q16 in enumerate(x_coords):
                x0   = x_q16 >> 16
                x1   = min(x0 + 1, in_w - 1)
                wx   = x_q16 & 0xFFFF
                w0_x = 65536 - wx
                row0 = ((x_i64[y0, x0] * w0_x + x_i64[y0, x1] * wx) + 32768) >> 16
                row1 = ((x_i64[y1, x0] * w0_x + x_i64[y1, x1] * wx) + 32768) >> 16
                out_i64[oh, ow] = ((row0 * w0_y + row1 * wy) + 32768) >> 16
    else:
        for oh, y_q16 in enumerate(y_coords):
            yi = (y_q16 >> 16) if coord_mode == RESIZE_COORD_ASYMMETRIC else ((y_q16 + 32768) >> 16)
            yi = min(in_h - 1, max(0, yi))
            for ow, x_q16 in enumerate(x_coords):
                xi = (x_q16 >> 16) if coord_mode == RESIZE_COORD_ASYMMETRIC else ((x_q16 + 32768) >> 16)
                xi = min(in_w - 1, max(0, xi))
                out_i64[oh, ow] = x_i64[yi, xi]

    if requant:
        return requantize_int32(
            out_i64,
            np.int64(-int(in_zp)),
            np.int32(mult_i32),
            np.uint8(rshift_u8),
            zp_out    = int(out_zp),
            clamp_min = int(clamp_min),
            clamp_max = int(clamp_max),
            out_dtype = out_dtype,
        )
    return np.clip(out_i64, int(clamp_min), int(clamp_max)).astype(out_dtype)


def eval_depth_to_space(
    x_nhwc: np.ndarray,
    blocksize: int,
    is_crd: bool = False,
    is_s2d: bool = False,
) -> np.ndarray:
    """NHWC `DepthToSpace` (`DCR` / `CRD`) and `SpaceToDepth` byte permutation."""
    in_h, in_w, in_c = x_nhwc.shape
    bs = int(blocksize)
    if is_s2d:
        oh, ow, oc = in_h // bs, in_w // bs, in_c * bs * bs
        return np.ascontiguousarray(
            x_nhwc.reshape(oh, bs, ow, bs, in_c).transpose(0, 2, 1, 3, 4).reshape(oh, ow, oc)
        )
    oh, ow, oc = in_h * bs, in_w * bs, in_c // (bs * bs)
    if is_crd:
        return np.ascontiguousarray(
            x_nhwc.reshape(in_h, in_w, oc, bs, bs).transpose(0, 3, 1, 4, 2).reshape(oh, ow, oc)
        )
    return np.ascontiguousarray(
        x_nhwc.reshape(in_h, in_w, bs, bs, oc).transpose(0, 2, 1, 3, 4).reshape(oh, ow, oc)
    )


def eval_groupnorm_integer(
    x_nhwc: np.ndarray,
    num_groups: int,
    in_zp: int,
    eps_q16: int,
    gamma_q16: np.ndarray,
    beta_q16: np.ndarray,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    out_dtype: np.dtype,
) -> np.ndarray:
    """Pure integer Q8/Q16/Q20/Q32 GroupNorm / InstanceNorm evaluator."""
    in_h, in_w, in_c = x_nhwc.shape
    g_cnt   = max(1, int(num_groups))
    c_per_g = in_c // g_cnt
    hw      = in_h * in_w
    n_elems = hw * c_per_g
    eff_eps = max(1, int(eps_q16) & 0xFFFFFFFF)

    d_all   = x_nhwc.reshape(hw, in_c).astype(np.int64) - np.int64(int(in_zp))
    g_arr   = np.asarray(gamma_q16, dtype=np.int64).reshape(in_c)
    b_arr   = np.asarray(beta_q16, dtype=np.int64).reshape(in_c)
    out_i64 = np.empty((hw, in_c), dtype=np.int64)

    for g in range(g_cnt):
        c0    = g * c_per_g
        c1    = c0 + c_per_g
        grp_d = d_all[:, c0:c1]
        sum_d = int(grp_d.sum())
        if sum_d >= 0:
            mean_q8 = ((sum_d << 8) + (n_elems // 2)) // n_elems
        else:
            mean_q8 = -((((-sum_d) << 8) + (n_elems // 2)) // n_elems)

        diff_q8     = (grp_d << 8) - mean_q8
        sum_sq      = int((diff_q8 * diff_q8).sum())
        var_q16     = ((sum_sq + (n_elems // 2)) // n_elems) + eff_eps
        std_q16     = max(1, math.isqrt(var_q16 << 16))
        inv_std_q20 = ((1 << 36) + (std_q16 >> 1)) // std_q16

        prod_norm = diff_q8 * inv_std_q20
        norm_q16  = (prod_norm + (1 << 11)) >> 12
        acc_q32   = norm_q16 * g_arr[None, c0:c1] + (b_arr[None, c0:c1] << 16)
        out_i64[:, c0:c1] = ((acc_q32 + (1 << 31)) >> 32) + int(out_zp)

    return np.clip(out_i64, int(clamp_min), int(clamp_max)).astype(out_dtype).reshape(in_h, in_w, in_c)


def eval_prelu_integer(
    x_nhwc: np.ndarray,
    in_zp: int,
    slopes_q16: np.ndarray,
    pos_mult: int,
    pos_rshift: int,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    out_dtype: np.dtype,
) -> np.ndarray:
    """Pure integer per-channel PRelu evaluator."""
    in_h, in_w, in_c = x_nhwc.shape
    d        = x_nhwc.reshape(-1, in_c).astype(np.int64) - np.int64(int(in_zp))
    sl_q16   = np.asarray(slopes_q16, dtype=np.int64).reshape(1, in_c)
    mult64   = np.int64(int(pos_mult))
    rsh      = int(pos_rshift)

    rnd_pos  = (1 << (rsh - 1)) if rsh > 0 else 0
    pos_val  = ((d * mult64 + rnd_pos) >> rsh) + int(out_zp)

    if rsh <= 46:
        rsh_neg = rsh + 16
        rnd_neg = (1 << (rsh_neg - 1)) if rsh_neg > 0 else 0
        neg_val = (((d * sl_q16) * mult64 + rnd_neg) >> rsh_neg) + int(out_zp)
    else:
        d_sl    = (d * sl_q16 + 32768) >> 16
        neg_val = ((d_sl * mult64 + rnd_pos) >> rsh) + int(out_zp)

    y = np.where(d >= 0, pos_val, neg_val)
    return np.clip(y, int(clamp_min), int(clamp_max)).astype(out_dtype).reshape(in_h, in_w, in_c)


def eval_where_bytes(
    cond_arr: np.ndarray,
    x_arr: np.ndarray | int,
    y_arr: np.ndarray | int,
    out_shape: tuple[int, int, int],
    x_lut: bytes | None = None,
    y_lut: bytes | None = None,
) -> np.ndarray:
    """Byte-exact `Where(cond != 0, X, Y)` with optional 256B LUT rescaling."""
    cond_b = np.broadcast_to(cond_arr != 0, out_shape)
    if isinstance(x_arr, int):
        x_u8 = np.uint8(x_arr & 0xFF)
    else:
        x_raw = x_arr.view(np.uint8)
        if x_lut is not None:
            x_raw = np.frombuffer(x_lut, dtype=np.uint8, count=256)[x_raw]
        x_u8 = np.broadcast_to(x_raw, out_shape)
    if isinstance(y_arr, int):
        y_u8 = np.uint8(y_arr & 0xFF)
    else:
        y_raw = y_arr.view(np.uint8)
        if y_lut is not None:
            y_raw = np.frombuffer(y_lut, dtype=np.uint8, count=256)[y_raw]
        y_u8 = np.broadcast_to(y_raw, out_shape)
    return np.ascontiguousarray(np.where(cond_b, x_u8, y_u8))


# Pure-Integer Softmax / LayerNorm / RMSNorm Evaluators ---------------------------------------------

_SOFTMAX_EXP_LUT_Q16 = tuple(
    int(math.floor(math.exp(-i / 32.0) * 65536.0 + 0.5))
    for i in range(513)
)


def eval_softmax_rows_from_params(
    x: np.ndarray,
    exp_mult: int,
    exp_rshift: int,
    inv_out_q16: int,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    out_dtype: np.dtype = np.int8,
    *,
    causal_mask: bool = False,
    causal_base: int = 1,
    seq_rows_per_head: int | None = None,
) -> np.ndarray:
    """Evaluate row-wise quantized Softmax strictly from integer epilogue parameters."""
    orig_shape = x.shape
    c_len = int(orig_shape[-1])
    rows = x.reshape(-1, c_len).astype(np.int32)
    lut = np.asarray(_SOFTMAX_EXP_LUT_Q16, dtype=np.int64)
    eff_mult = 0 if (int(exp_mult) < 0 or int(exp_rshift) > 62) else int(exp_mult)
    eff_rsh  = int(exp_rshift)

    if not causal_mask:
        r_max = rows.max(axis=1, keepdims=True)
        diffs = (r_max - rows).astype(np.int64)  # >= 0

        prod = diffs * np.int64(eff_mult)
        if 0 < eff_rsh <= 47:
            idx = (prod + (np.int64(1) << (eff_rsh - 1))) >> eff_rsh
        elif eff_rsh == 0:
            idx = prod
        else:
            idx = np.zeros_like(prod)
        idx = np.clip(idx, 0, 512)

        weights = lut[idx]
        sum_w = weights.sum(axis=1, keepdims=True)

        num = weights * np.int64(inv_out_q16)
        den = sum_w << 16
        q_in = np.minimum((num + (den >> 1)) // den, 512)
        q_scaled = q_in + np.int64(out_zp)
        q_clamped = np.clip(q_scaled, int(clamp_min), int(clamp_max)).astype(out_dtype)
        return q_clamped.reshape(orig_shape)

    tot_rows = int(rows.shape[0])
    s_q = (
        int(seq_rows_per_head)
        if (seq_rows_per_head is not None and int(seq_rows_per_head) > 0)
        else (int(orig_shape[-2]) if len(orig_shape) >= 2 else max(1, tot_rows))
    )
    c_base = max(1, int(causal_base))
    masked_zero_q = int(np.clip(int(out_zp), int(clamp_min), int(clamp_max)))
    out_2d = np.full((tot_rows, c_len), masked_zero_q, dtype=out_dtype)

    for r_idx in range(tot_rows):
        rv = min(c_len, c_base + (r_idx % s_q))
        sub = rows[r_idx, :rv]
        r_m = int(sub.max())
        diffs = (r_m - sub).astype(np.int64)
        prod = diffs * np.int64(eff_mult)
        if 0 < eff_rsh <= 47:
            idx = (prod + (np.int64(1) << (eff_rsh - 1))) >> eff_rsh
        elif eff_rsh == 0:
            idx = prod
        else:
            idx = np.zeros_like(prod)
        idx = np.clip(idx, 0, 512)
        w = lut[idx]
        sum_w = np.int64(w.sum())
        num = w * np.int64(inv_out_q16)
        den = sum_w << 16
        q_in = np.minimum((num + (den >> 1)) // den, 512)
        q_scaled = q_in + np.int64(out_zp)
        out_2d[r_idx, :rv] = np.clip(q_scaled, int(clamp_min), int(clamp_max)).astype(out_dtype)

    return out_2d.reshape(orig_shape)


def _sdiv_round_half_away(num: np.ndarray, den: int) -> np.ndarray:
    """Exact signed symmetric round-half-away-from-zero integer division by positive `den`."""
    n = np.asarray(num, dtype=np.int64)
    d = np.int64(den)
    half = np.int64(den // 2)
    return np.where(n >= 0, (n + half) // d, -(((-n) + half) // d))


def _eval_norm_rows(
    x: np.ndarray,
    in_zp: int,
    eps_q16: int,
    gamma_q16: np.ndarray | int,
    beta_q16: np.ndarray | int | None,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    out_dtype: np.dtype,
    subtract_mean: bool,
) -> np.ndarray:
    """Shared deterministic integer evaluator for LayerNorm (`subtract_mean=True`) & RMSNorm."""
    orig_shape = x.shape
    c_len = int(orig_shape[-1])
    if c_len <= 0:
        raise ValueError(f"Normalization channel dimension must be >= 1, got shape {orig_shape}.")

    rows = x.reshape(-1, c_len).astype(np.int64)
    d = rows - np.int64(int(in_zp))

    if subtract_mean:
        sum_d = d.sum(axis=1, keepdims=True)
        mean_q8 = _sdiv_round_half_away(sum_d << 8, c_len)
    else:
        mean_q8 = np.zeros((rows.shape[0], 1), dtype=np.int64)

    diff_q8 = (d << 8) - mean_q8
    sq_q16 = diff_q8 * diff_q8
    sum_sq = sq_q16.sum(axis=1)

    eff_eps = max(1, int(eps_q16) & 0xFFFFFFFF)
    var_q16 = ((sum_sq + (c_len // 2)) // c_len) + np.int64(eff_eps)
    std_q16 = np.array([max(1, math.isqrt(int(v) << 16)) for v in var_q16], dtype=np.int64)
    inv_std_q20 = (((np.int64(1) << 36) + (std_q16 >> 1)) // std_q16)[:, None]

    prod_norm = diff_q8 * inv_std_q20
    norm_q16 = (prod_norm + np.int64(1 << 11)) >> 12

    g_q16 = np.broadcast_to(np.asarray(gamma_q16, dtype=np.int64).reshape(-1), (c_len,))[None, :]
    if beta_q16 is None:
        b_q16 = np.zeros((1, c_len), dtype=np.int64)
    else:
        b_q16 = np.broadcast_to(np.asarray(beta_q16, dtype=np.int64).reshape(-1), (c_len,))[None, :]

    acc_q32 = norm_q16 * g_q16 + (b_q16 << 16)
    q_scaled = ((acc_q32 + (np.int64(1) << 31)) >> 32) + np.int64(int(out_zp))
    q_clamped = np.clip(q_scaled, int(clamp_min), int(clamp_max)).astype(out_dtype)
    return q_clamped.reshape(orig_shape)


def eval_layernorm_rows_from_params(
    x: np.ndarray,
    in_zp: int,
    eps_q16: int,
    gamma_q16: np.ndarray | int,
    beta_q16: np.ndarray | int,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    out_dtype: np.dtype = np.int8,
) -> np.ndarray:
    """Evaluate row-wise quantized LayerNorm strictly from integer parameters."""
    return _eval_norm_rows(
        x             = x,
        in_zp         = in_zp,
        eps_q16       = eps_q16,
        gamma_q16     = gamma_q16,
        beta_q16      = beta_q16,
        out_zp        = out_zp,
        clamp_min     = clamp_min,
        clamp_max     = clamp_max,
        out_dtype     = out_dtype,
        subtract_mean = True,
    )


def eval_rmsnorm_rows_from_params(
    x: np.ndarray,
    in_zp: int,
    eps_q16: int,
    gamma_q16: np.ndarray | int,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    out_dtype: np.dtype = np.int8,
    beta_q16: np.ndarray | int | None = None,
) -> np.ndarray:
    """Evaluate row-wise quantized RMSNorm strictly from integer parameters."""
    return _eval_norm_rows(
        x             = x,
        in_zp         = in_zp,
        eps_q16       = eps_q16,
        gamma_q16     = gamma_q16,
        beta_q16      = beta_q16,
        out_zp        = out_zp,
        clamp_min     = clamp_min,
        clamp_max     = clamp_max,
        out_dtype     = out_dtype,
        subtract_mean = False,
    )


# Deterministic Low-Bit (`W4A8` INT4/UINT4 & `GROUP_QUANT`) Oracle Helpers --------------------------

def _to_s8(val: int) -> int:
    b = int(val) & 0xFF
    return b - 256 if b >= 128 else b


def is_w4_double_k(cfg) -> bool:
    """Return True when the tile config executes 4-bit weights at `2 * simd_k` K-elements/cycle."""
    k_steps = cfg.tile_k // cfg.simd_k
    act_chunks_pword = cfg.dma_bus_width // (cfg.simd_k * 8)
    w_step_bits = cfg.lanes_n * cfg.simd_k * 8
    return ((k_steps % 2) == 0) and (act_chunks_pword >= 2) and (w_step_bits >= cfg.dma_bus_width)


def unpack_int4_nibbles(
    packed_u8: np.ndarray | bytes | memoryview,
    count: int | None = None,
    is_uint4: bool = False,
) -> np.ndarray:
    """Unpack 2-per-byte `INT4` (`int8` in `[-8..7]`) or `UINT4` (`uint8` in `[0..15]`) nibbles."""
    if isinstance(packed_u8, (bytes, bytearray, memoryview)):
        raw = np.frombuffer(packed_u8, dtype=np.uint8)
    else:
        raw = np.asarray(packed_u8, dtype=np.uint8)

    lo = raw & 0x0F
    hi = (raw >> 4) & 0x0F
    interleaved = np.empty((*raw.shape[:-1], raw.shape[-1] * 2), dtype=np.uint8)
    interleaved[..., 0::2] = lo
    interleaved[..., 1::2] = hi
    if count is not None:
        interleaved = interleaved[..., :int(count)]

    if is_uint4:
        return np.ascontiguousarray(interleaved)
    signed = np.where(interleaved >= 8, interleaved.astype(np.int16) - 16, interleaved.astype(np.int16))
    return np.ascontiguousarray(signed.astype(np.int8))


def _unpack_group_quant_header(buf: bytes | bytearray | memoryview, tile_n: int):
    """Unpack `(g_mult_u16[tile_n], g_wzp_i8[tile_n])` from a packed N-tile group header."""
    need = int(tile_n) * LOWBIT_GROUP_ENTRY_BYTES
    if len(buf) < need:
        raise ValueError(f"Buffer too short for group header ({len(buf)} < {need}).")
    words = np.frombuffer(memoryview(buf)[:need], dtype="<u2")
    g_mult = (words & 0x03FF).astype(np.uint16)
    raw6 = ((words >> 10) & 0x3F).astype(np.int16)
    g_wzp = np.where(raw6 >= 32, raw6 - 64, raw6).astype(np.int8)
    return g_mult, g_wzp


def _unpack_w4_ktile_bytes(buf: bytes | bytearray | memoryview, cfg, is_uint4: bool = False) -> np.ndarray:
    """Inverse packed W4 K-tile unpacker: returns `(tile_n, tile_k)` nibbles."""
    tn = int(cfg.tile_n)
    tk = int(cfg.tile_k)
    sk = int(cfg.simd_k)
    ln = int(cfg.lanes_n)
    need = (tn * tk) // 2
    if len(buf) < need:
        raise ValueError(f"Buffer too short for W4 K-tile ({len(buf)} < {need}).")

    nibs = unpack_int4_nibbles(memoryview(buf)[:need], count=tn * tk, is_uint4=True)
    k_steps = tk // sk
    n_groups = tn // ln
    if is_w4_double_k(cfg):
        ks_pairs = k_steps // 2
        grid = nibs.reshape(ks_pairs, n_groups, ln, 2, sk).transpose(1, 2, 0, 3, 4).reshape(tn, tk)
    else:
        grid = nibs.reshape(k_steps, n_groups, ln, sk).transpose(1, 2, 0, 3).reshape(tn, tk)

    if is_uint4:
        return np.ascontiguousarray(grid.astype(np.uint8))
    signed = np.where(grid >= 8, grid.astype(np.int16) - 16, grid.astype(np.int16))
    return np.ascontiguousarray(signed.astype(np.int8))


def w4_ntile_weight_bytes(
    k_padded: int,
    cfg,
    group_size: int = 0,
) -> int:
    """Return exact packed byte size of one `TN`-channel weight N-tile across `k_padded` K-elements."""
    tn = int(cfg.tile_n)
    tk = int(cfg.tile_k)
    dma_bytes = int(cfg.dma_bus_width) // 8
    if k_padded <= 0 or (k_padded % tk) != 0:
        raise ValueError(f"k_padded ({k_padded}) must be a positive multiple of tile_k ({tk}).")
    num_kt = int(k_padded) // tk
    ktile_w4_bytes = (tn * tk) // 2
    if group_size <= 0:
        return num_kt * ktile_w4_bytes
    if group_size not in LOWBIT_GROUP_SIZES or (group_size % tk) != 0:
        raise ValueError(
            f"group_size ({group_size}) must be in {LOWBIT_GROUP_SIZES} and a multiple of tile_k ({tk})."
        )
    num_groups = (int(k_padded) + int(group_size) - 1) // int(group_size)
    grp_hdr_bytes = align_up(LOWBIT_GROUP_ENTRY_BYTES * tn, dma_bytes)
    return num_groups * grp_hdr_bytes + num_kt * ktile_w4_bytes


def unpack_weights_w4_from_tiles(
    w_packed_bytes: bytes | bytearray | memoryview,
    n_padded: int,
    k_padded: int,
    cfg,
    is_uint4: bool = False,
    group_size: int = 0,
):
    """Unpack `[n_padded, k_padded]` 4-bit weights (plus `(g_mult, g_wzp)` when `group_size > 0`)."""
    tn = int(cfg.tile_n)
    tk = int(cfg.tile_k)
    dma_bytes = int(cfg.dma_bus_width) // 8
    nt_count = int(n_padded) // tn
    num_ktiles = int(k_padded) // tk
    ktile_bytes = (tn * tk) // 2
    mv = memoryview(w_packed_bytes)

    out_dt = np.uint8 if is_uint4 else np.int8
    w_out = np.zeros((n_padded, k_padded), dtype=out_dt)

    if group_size > 0:
        kt_per_grp = int(group_size) // tk
        num_k_groups = (int(k_padded) + int(group_size) - 1) // int(group_size)
        grp_hdr_bytes = align_up(LOWBIT_GROUP_ENTRY_BYTES * tn, dma_bytes)
        gm_out = np.zeros((n_padded, num_k_groups), dtype=np.uint16)
        gz_out = np.zeros((n_padded, num_k_groups), dtype=np.int8)
        cursor = 0
        for nt in range(nt_count):
            c0, c1 = nt * tn, (nt + 1) * tn
            for kt in range(num_ktiles):
                if (kt % kt_per_grp) == 0:
                    g_idx = kt // kt_per_grp
                    gm_t, gz_t = _unpack_group_quant_header(mv[cursor : cursor + grp_hdr_bytes], tn)
                    gm_out[c0:c1, g_idx] = gm_t
                    gz_out[c0:c1, g_idx] = gz_t
                    cursor += grp_hdr_bytes
                w_out[c0:c1, kt * tk : (kt + 1) * tk] = _unpack_w4_ktile_bytes(
                    mv[cursor : cursor + ktile_bytes], cfg, is_uint4=is_uint4
                )
                cursor += ktile_bytes
        return w_out, gm_out, gz_out

    cursor = 0
    for nt in range(nt_count):
        c0, c1 = nt * tn, (nt + 1) * tn
        for kt in range(num_ktiles):
            w_out[c0:c1, kt * tk : (kt + 1) * tk] = _unpack_w4_ktile_bytes(
                mv[cursor : cursor + ktile_bytes], cfg, is_uint4=is_uint4
            )
            cursor += ktile_bytes
    return w_out, None, None


def eval_w4_gemm_from_params(
    x_mk: np.ndarray,
    w_nk: np.ndarray,
    eff_bias_i32: np.ndarray,
    mult_i32: np.ndarray,
    rshift_u8: np.ndarray,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    in_dtype: DType = DType.INT8,
    w_dtype: DType = DType.INT4,
    out_dtype: DType = DType.INT8,
    wzp_s8: np.ndarray | int = 0,
    group_size: int = 0,
    g_mult_u16: np.ndarray | None = None,
    g_wzp_s8: np.ndarray | None = None,
    lut_bytes: bytes | bytearray | memoryview | None = None,
) -> np.ndarray:
    """Bit-exact 0-float reference evaluator for `W4A8` (`INT4`/`UINT4`, Per-Channel & `GROUP_QUANT`)."""
    in_dt  = DType(int(in_dtype))
    w_dt   = DType(int(w_dtype))
    out_dt = DType(int(out_dtype))

    x_raw = np.asarray(x_mk).view(np.uint8)
    x_s8  = ((x_raw ^ 0x80).view(np.int8) if in_dt == DType.UINT8 else x_raw.view(np.int8)).astype(np.int32)
    m_rows, k_cols = x_s8.shape

    w_arr = np.asarray(w_nk, dtype=np.int32)
    n_cols = int(w_arr.shape[0])
    w_s4 = (w_arr - 8) if w_dt == DType.UINT4 else w_arr

    if group_size > 0:
        if g_mult_u16 is None:
            raise ValueError("g_mult_u16 is required when group_size > 0.")
        num_groups = (k_cols + int(group_size) - 1) // int(group_size)
        gm = np.asarray(g_mult_u16, dtype=np.int32)[:n_cols, :num_groups]
        gz = (
            np.zeros((n_cols, num_groups), dtype=np.int32)
            if g_wzp_s8 is None
            else np.asarray(g_wzp_s8, dtype=np.int32)[:n_cols, :num_groups]
        )
        acc = np.zeros((m_rows, n_cols), dtype=np.int32)
        for g in range(num_groups):
            k0 = g * int(group_size)
            k1 = min(k_cols, (g + 1) * int(group_size))
            w_diff_g = w_s4[:, k0:k1] - gz[:, g : g + 1]
            dot_g = (x_s8[:, k0:k1] @ w_diff_g.T).astype(np.int64)
            contrib = (dot_g * gm[:, g].astype(np.int64)[None, :]) & 0xFFFFFFFF
            acc = ((acc.astype(np.uint32) + contrib.astype(np.uint32)) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
    else:
        wz = (
            np.zeros((n_cols,), dtype=np.int32)
            if wzp_s8 is None
            else np.broadcast_to(np.asarray(wzp_s8, dtype=np.int32).reshape(-1), (n_cols,))
        )
        row_sum = x_s8.sum(axis=1, dtype=np.int64)
        raw_dot = (x_s8 @ w_s4.T).astype(np.int64)
        acc = ((raw_dot - (row_sum[:, None] * wz.astype(np.int64)[None, :])) & 0xFFFFFFFF).astype(
            np.uint32
        ).view(np.int32)

    if out_dt == DType.INT32:
        if lut_bytes is not None:
            raise ValueError("lut_bytes is not supported when out_dtype == DType.INT32.")
        return acc.astype(np.int32)

    out_is_u8 = (out_dt == DType.UINT8)
    zp_s8  = _to_s8((int(out_zp) & 0xFF) ^ 0x80) if out_is_u8 else _to_s8(int(out_zp))
    cmin_s = _to_s8(max(0, min(255, int(clamp_min))) ^ 0x80) if out_is_u8 else max(-128, min(127, int(clamp_min)))
    cmax_s = _to_s8(max(0, min(255, int(clamp_max))) ^ 0x80) if out_is_u8 else max(-128, min(127, int(clamp_max)))

    q_s8 = requantize_int32(
        acc_i32            = acc,
        effective_bias_i32 = np.asarray(eff_bias_i32, dtype=np.int32)[:n_cols][None, :],
        mult_i32           = np.asarray(mult_i32, dtype=np.int32)[:n_cols][None, :],
        total_rshift_u8    = np.asarray(rshift_u8, dtype=np.uint8)[:n_cols][None, :],
        zp_out             = zp_s8,
        clamp_min          = cmin_s,
        clamp_max          = cmax_s,
        out_dtype          = np.int8,
    )
    pre_u8 = (q_s8.view(np.uint8) ^ 0x80) if out_is_u8 else q_s8.view(np.uint8)
    if lut_bytes is not None:
        lut_arr = np.frombuffer(lut_bytes, dtype=np.uint8, count=256)
        pre_u8 = lut_arr[pre_u8]
    return pre_u8.astype(np.uint8) if out_is_u8 else pre_u8.view(np.int8)
