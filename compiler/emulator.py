#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Bit-exact Python Golden Tile Emulator operating solely on `litenpu_pkg.bin` (Unit U3)."""

import numpy as np

from litenpu.common import (
    D2S_FLAG_CRD,
    D2S_FLAG_S2D,
    GATHER_R0_CONST_INDICES,
    GATHER_R0_WEIGHT_TABLE,
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    LITENPU_ALIGN_BYTES,
    prepack_io_bytes,
    io_binding_requires_prepack,
    LOWBIT_GROUP_SIZES,
    PAD_MODE_EDGE,
    PAD_MODE_REFLECT,
    R0_PAD64_IN2,
    REDUCE_MODE_MAX,
    REDUCE_MODE_MIN,
    SOFTMAX_R0_CAUSAL_MASK,
    SUBFLAG_AXIS_H,
    SUBFLAG_AXIS_W,
    SUBFLAG_DECONV_INTERLEAVE,
    SUBFLAG_IN2_UINT8,
    SUBFLAG_POOL_EXCLUDE_PAD,
    SUBFLAG_PRE_LUT_UINT8,
    SUBFLAG_STRIDED_IN2,
    TRANSPOSE_SUBOP_MAT2D,
    TRANSPOSE_SUBOP_SWAP_MID,
    ChannelEpilogue,
    DType,
    HWFeature,
    HardwareConfig,
    LayerDesc,
    LayerFlags,
    OpType,
    PackageHeader,
    PackageIOBinding,
    align_up,
    anti_conflict_row_stride,
    eval_layernorm_rows_from_params,
    eval_rmsnorm_rows_from_params,
    eval_softmax_rows_from_params,
    eval_w4_gemm_from_params,
    is_w4_double_k,
    requantize_int32,
    unpack_int4_nibbles,
    unpack_package_io_bindings,
    unpack_weights_w4_from_tiles,
    w4_ntile_weight_bytes,
)
from litenpu.compiler.lowering import unpack_weights_from_tiles
from litenpu.compiler.onnx_frontend.utils import (
    eval_depth_to_space,
    eval_groupnorm_integer,
    eval_prelu_integer,
    eval_resize_bilinear_q16,
    eval_where_bytes,
)
from litenpu.compiler.packer import parse_package

# Low-Level Kernel Unpack & NHWC Lowering Helpers --------------------------------------------------

def _unpack_pads(pads_packed: int) -> tuple[int, int, int, int]:
    pad_t = (pads_packed >> 24) & 0xFF
    pad_l = (pads_packed >> 16) & 0xFF
    pad_b = (pads_packed >> 8) & 0xFF
    pad_r = pads_packed & 0xFF
    return pad_t, pad_l, pad_b, pad_r


def _s8_from_byte(val: int) -> int:
    b = int(val) & 0xFF
    return b - 256 if b >= 128 else b
def _np_dt(dt_code: int) -> np.dtype:
    code = int(dt_code) & 0xFF
    if code == int(DType.UINT8):
        return np.dtype(np.uint8)
    if code == int(DType.INT32):
        return np.dtype(np.int32)
    return np.dtype(np.int8)


class _DualArena:
    """Pairs simulated DDR Arena (`ddr`) with On-Chip Block-RAM Scratchpad (`onchip`)."""

    def __init__(self, ddr_bytes: int, onchip_bytes: int = 0):
        self.ddr    = bytearray(max(64, int(ddr_bytes)))
        self.onchip = bytearray(int(onchip_bytes)) if int(onchip_bytes) > 0 else bytearray()

    def __bytes__(self) -> bytes:
        return bytes(self.ddr)

    def __len__(self) -> int:
        return len(self.ddr)


def _arena_target(arena: bytearray | _DualArena, onchip: bool = False) -> bytearray:
    if isinstance(arena, _DualArena):
        if onchip:
            if len(arena.onchip) == 0:
                raise ValueError("On-chip arena accessed when onchip_arena_bytes == 0.")
            return arena.onchip
        return arena.ddr
    return arena


def _resolve_mem(arena: bytearray | _DualArena, offset: int, onchip: bool = False) -> tuple[bytearray, int]:
    off = int(offset)
    if off < 0:
        raise ValueError(f"Negative arena offset {off}.")
    return _arena_target(arena, onchip), off


def _write_blob(arena: bytearray | _DualArena, offset: int, data: bytes) -> None:
    buf, off = _resolve_mem(arena, offset)
    if off + len(data) > len(buf):
        raise ValueError(f"Arena write out of bounds: off=0x{off:x}, len={len(data)}, cap={len(buf)}.")
    buf[off : off + len(data)] = data


def _read_blob(arena: bytearray | _DualArena, offset: int, nbytes: int) -> bytes:
    buf, off = _resolve_mem(arena, offset)
    if off + nbytes > len(buf):
        raise ValueError(f"Arena read out of bounds: off=0x{off:x}, len={nbytes}, cap={len(buf)}.")
    return bytes(buf[off : off + nbytes])


def _src1_stride(layer: LayerDesc, tile_n: int) -> int:
    base = align_up(int(layer.in_c), tile_n) if (layer.flags & int(LayerFlags.STRIDED_IN)) else int(layer.in_c)
    if layer.flags & int(LayerFlags.PAD64_IN):
        return anti_conflict_row_stride(base)
    return base


def _src2_stride(layer: LayerDesc, tile_n: int) -> int:
    if layer.op_type == int(OpType.BATCHED_MATMUL):
        cols = int(layer.in_c) if (layer.flags & int(LayerFlags.TRANSPOSE_B)) else int(layer.out_c)
    else:
        cols = int(layer.in_c)
    base = align_up(cols, tile_n) if (layer.reserved5 & SUBFLAG_STRIDED_IN2) else cols
    if layer.op_type in (int(OpType.ELEMWISE_ADD), int(OpType.ELEMWISE_MUL), int(OpType.BATCHED_MATMUL)) and (
        layer.reserved0 & R0_PAD64_IN2
    ):
        return anti_conflict_row_stride(base)
    return base


def _dst_stride(layer: LayerDesc, tile_n: int) -> int:
    base = align_up(int(layer.out_c), tile_n) if (layer.flags & int(LayerFlags.STRIDED_OUT)) else int(layer.out_c)
    if layer.flags & int(LayerFlags.PAD64_OUT):
        return anti_conflict_row_stride(base)
    return base


def _read_rows_2d(
    arena: bytearray | _DualArena,
    offset: int,
    num_rows: int,
    logical_cols: int,
    row_stride: int,
    np_dt: np.dtype,
) -> np.ndarray:
    dt = np.dtype(np_dt)
    if num_rows == 0 or logical_cols == 0:
        return np.empty((num_rows, logical_cols), dtype=dt)
    buf, base_off = _resolve_mem(arena, offset)
    elem_b = int(dt.itemsize)
    row_bytes = int(logical_cols) * elem_b
    stride_bytes = int(row_stride) * elem_b
    if row_stride == logical_cols:
        end_off = base_off + num_rows * row_bytes
        if end_off > len(buf):
            raise ValueError(
                f"Arena read out of bounds: off=0x{base_off:x}, len={num_rows * row_bytes}, cap={len(buf)}."
            )
        return np.frombuffer(buf, dtype=dt, count=num_rows * logical_cols, offset=base_off).reshape(
            num_rows, logical_cols
        ).copy()
    span_bytes = (num_rows - 1) * stride_bytes + row_bytes
    if base_off + span_bytes > len(buf):
        raise ValueError(
            f"Arena read out of bounds: off=0x{base_off:x}, len={span_bytes}, cap={len(buf)}."
        )
    out = np.empty((num_rows, logical_cols), dtype=dt)
    for r in range(num_rows):
        roff = base_off + r * stride_bytes
        out[r] = np.frombuffer(buf, dtype=dt, count=logical_cols, offset=roff)
    return out


def _write_rows_2d(
    arena: bytearray | _DualArena,
    offset: int,
    mat_2d: np.ndarray,
    row_stride: int,
) -> None:
    num_rows, cols = mat_2d.shape
    if num_rows == 0 or cols == 0:
        return
    elem_b = int(mat_2d.dtype.itemsize)
    row_bytes = int(cols) * elem_b
    stride_bytes = int(row_stride) * elem_b
    raw_bytes = np.ascontiguousarray(mat_2d).view(np.uint8).reshape(num_rows, row_bytes)
    buf, base_off = _resolve_mem(arena, offset)
    if row_stride == cols:
        end_off = base_off + num_rows * row_bytes
        if end_off > len(buf):
            raise ValueError(
                f"Arena write out of bounds: off=0x{base_off:x}, len={num_rows * row_bytes}, cap={len(buf)}."
            )
        buf[base_off:end_off] = raw_bytes.tobytes()
        return
    span_bytes = (num_rows - 1) * stride_bytes + row_bytes
    if base_off + span_bytes > len(buf):
        raise ValueError(
            f"Arena write out of bounds: off=0x{base_off:x}, len={span_bytes}, cap={len(buf)}."
        )
    for r in range(num_rows):
        roff = base_off + r * stride_bytes
        buf[roff:roff + row_bytes] = raw_bytes[r].tobytes()


def _nhwc_shape_from_io_binding(ob: PackageIOBinding, elem_bytes: int) -> tuple[int, ...] | None:
    """Derive canonical NHWC `(H, W, C)` shape from a `PackageIOBinding` when producer metadata is absent/aliased."""
    if elem_bytes <= 0 or int(ob.byte_size) <= 0 or (int(ob.byte_size) % elem_bytes) != 0:
        return None
    n_elem = int(ob.byte_size) // elem_bytes
    rs_b   = int(ob.row_stride_bytes)
    c      = (rs_b // elem_bytes) if (rs_b >= elem_bytes and (rs_b % elem_bytes) == 0) else 0
    ndim   = max(0, min(4, int(ob.ndim)))
    shp    = (int(ob.shape0), int(ob.shape1), int(ob.shape2), int(ob.shape3))[:ndim]
    if c > 0 and (n_elem % c) == 0:
        m_rows = n_elem // c
        if len(shp) == 4:
            if shp[0] == 1 and shp[1] == c and (shp[2] * shp[3]) == m_rows and shp[3] != c:
                return (shp[2], shp[3], c)
            if shp[3] == c and (shp[0] * shp[1] * shp[2]) == m_rows:
                return (shp[0] * shp[1], shp[2], c)
            if shp[0] == 1 and shp[1] == c and (shp[2] * shp[3]) == m_rows:
                return (shp[2], shp[3], c)
            return (1, m_rows, c)
        if len(shp) == 3:
            if shp[0] == 1 and shp[1] == c and shp[2] == m_rows and shp[2] != c:
                return (1, shp[2], c)
            if shp[2] == c and (shp[0] * shp[1]) == m_rows:
                return (shp[0], shp[1], c)
            if shp[0] == 1 and shp[1] == c and shp[2] == m_rows:
                return (1, shp[2], c)
            return (1, m_rows, c)
        if len(shp) == 2:
            if shp[1] == c and shp[0] == m_rows and shp[0] > 1:
                return (shp[0], 1, c)
            return (1, m_rows, c)
        return (1, m_rows, c)
    if ndim > 0 and int(np.prod(shp)) == n_elem:
        return shp
    return None


def _read_gemm_act_tile(
    arena: bytearray | _DualArena,
    act_base: int,
    act_stride: int,
    mt: int,
    eff_m: int,
    k_padded: int,
    tile_m: int,
    tile_k: int,
    tile_blocked: bool,
) -> np.ndarray:
    """Read `[tile_m, k_padded]` activation rows in either row-major or `[M/TM, K/TK, TM, TK]` layout."""
    buf, base_off = _resolve_mem(arena, act_base)
    act_rows = np.zeros((tile_m, k_padded), dtype=np.int8)
    if tile_blocked:
        k_tiles   = k_padded // tile_k
        tile_step = tile_m * tile_k
        mt_base   = base_off + mt * k_tiles * tile_step
        for kt in range(k_tiles):
            k_off = mt_base + kt * tile_step
            blk   = np.frombuffer(buf, dtype=np.int8, count=eff_m * tile_k, offset=k_off).reshape(eff_m, tile_k)
            act_rows[:eff_m, kt * tile_k : (kt + 1) * tile_k] = blk
    else:
        for r in range(eff_m):
            roff = base_off + (mt * tile_m + r) * act_stride
            act_rows[r] = np.frombuffer(buf, dtype=np.int8, count=k_padded, offset=roff)
    return act_rows


def _read_tile_blocked_2d(
    arena: bytearray | _DualArena,
    offset: int,
    num_rows: int,
    logical_cols: int,
    tile_m: int,
    tile_k: int,
    np_dt: np.dtype,
) -> np.ndarray:
    """Read logical `[num_rows, logical_cols]` from a `[ceil(M/TM), ceil(K/TK), TM, TK]` buffer."""
    if num_rows == 0 or logical_cols == 0:
        return np.empty((num_rows, logical_cols), dtype=np_dt)
    k_padded = align_up(logical_cols, tile_k)
    m_tiles  = align_up(num_rows, tile_m) // tile_m
    out      = np.empty((num_rows, k_padded), dtype=np.int8)
    for mt in range(m_tiles):
        eff_m = min(tile_m, num_rows - mt * tile_m)
        tile  = _read_gemm_act_tile(arena, offset, k_padded, mt, eff_m, k_padded, tile_m, tile_k, tile_blocked=True)
        out[mt * tile_m : mt * tile_m + eff_m] = tile[:eff_m]
    return out[:, :logical_cols].view(np_dt).copy()


def _extract_spatial_im2col_tile(
    arena: bytearray,
    layer: LayerDesc,
    act_base: int,
    act_stride: int,
    m_tile: int,
    tile_m: int,
    tile_k: int,
) -> np.ndarray:
    """Assemble the exact `[tile_m, k_padded]` activation sub-tile produced by `Spatial2DUnit`."""
    kh, kw, sh, sw = layer.unpack_kernel()
    sh = sh or 1
    sw = sw or 1
    dh = ((layer.reserved0 >> 4) & 0xF) or 1
    dw = (layer.reserved0 & 0xF) or 1
    pad_t, pad_l, _, _ = _unpack_pads(layer.pads_packed)

    m_logical = layer.out_h * layer.out_w or layer.m_padded
    eff_m = min(tile_m, max(0, m_logical - m_tile * tile_m))
    k_padded = layer.k_padded
    taps = kh * kw
    c_k_pad = k_padded // taps
    c_blks = c_k_pad // tile_k
    out_w = max(1, int(layer.out_w))

    buf, act_base_off = _resolve_mem(arena, act_base)
    act_u8 = np.zeros((tile_m, k_padded), dtype=np.uint8)
    zp_b = np.uint8(layer.in_zp & 0xFF)

    for r in range(eff_m):
        m_idx = m_tile * tile_m + r
        oh = m_idx // out_w
        ow = m_idx % out_w
        for kh_i in range(kh):
            ih = oh * sh + kh_i * dh - pad_t
            for kw_i in range(kw):
                iw = ow * sw + kw_i * dw - pad_l
                tap_idx = kh_i * kw + kw_i
                col0 = tap_idx * c_k_pad
                if ih < 0 or ih >= layer.in_h or iw < 0 or iw >= layer.in_w:
                    act_u8[r, col0:col0 + c_k_pad] = zp_b
                else:
                    pix_off = act_base_off + (ih * layer.in_w + iw) * act_stride
                    for b in range(c_blks):
                        boff = pix_off + b * tile_k
                        act_u8[r, col0 + b * tile_k:col0 + (b + 1) * tile_k] = np.frombuffer(
                            buf, dtype=np.uint8, count=tile_k, offset=boff
                        )
    return act_u8.view(np.int8)


def materialize_hw_input_buffer(
    arena: bytearray,
    layer: LayerDesc,
    tile_n: int = 16,
    group_idx: int = 0,
    num_groups: int = 1,
) -> None:
    """Materialize `[m_padded, k_padded]` activation scratch buffer at `layer.in2_arena_off`."""
    m_logical = layer.out_h * layer.out_w
    dst_bytes = layer.m_padded * layer.k_padded
    s1_str = _src1_stride(layer, tile_n)
    in_np_dt = _np_dt(layer.in_dtype)

    k_pad_u8 = (
        (layer.in_zp & 0xFF)
        if (
            (layer.flags & (int(LayerFlags.ASYM_WEIGHT_ZP) | int(LayerFlags.GROUP_QUANT))) or
            layer.in_dtype == int(DType.UINT8)
        )
        else 0
    )
    scratch = np.full((layer.m_padded, layer.k_padded), k_pad_u8, dtype=np.uint8)

    in_rows = layer.in_h * layer.in_w
    in_mem  = _arena_target(arena, layer.in_onchip)
    ddr_mem = _arena_target(arena, False)
    x_2d = _read_rows_2d(in_mem, layer.in_arena_off, in_rows, layer.in_c, s1_str, in_np_dt)
    x_nhwc = x_2d.reshape(layer.in_h, layer.in_w, layer.in_c)

    if layer.op_type == int(OpType.CONV2D):
        kh, kw, sh, sw = layer.unpack_kernel()
        pad_t, pad_l, pad_b, pad_r = _unpack_pads(layer.pads_packed)
        dh = (layer.reserved0 >> 4) & 0xF or 1
        dw = layer.reserved0 & 0xF or 1
        groups = max(1, int(num_groups))
        c_in_g = layer.in_c // groups
        k_logical = kh * kw * c_in_g
        xg = np.ascontiguousarray(x_nhwc[:, :, group_idx * c_in_g:(group_idx + 1) * c_in_g])

        if pad_t or pad_l or pad_b or pad_r:
            zp_cast = np.uint8(layer.in_zp & 0xFF).view(in_np_dt)
            x_pad = np.pad(
                xg,
                ((pad_t, pad_b), (pad_l, pad_r), (0, 0)),
                mode="constant",
                constant_values=zp_cast,
            )
        else:
            x_pad = xg

        s_h, s_w, s_c = x_pad.strides
        patches = np.lib.stride_tricks.as_strided(
            x_pad,
            shape=(layer.out_h, layer.out_w, kh, kw, c_in_g),
            strides=(s_h * sh, s_w * sw, s_h * dh, s_w * dw, s_c),
        )
        scratch[:m_logical, :k_logical] = np.ascontiguousarray(patches).view(np.uint8).reshape(m_logical, k_logical)
    else:
        scratch[:m_logical, :layer.in_c] = x_2d.view(np.uint8)

    _write_blob(ddr_mem, layer.in2_arena_off, scratch.tobytes())


# Single-Tile Hardware Datapath Emulation ----------------------------------------------------------

def emulate_single_tile(
    act_rows_i8: np.ndarray,
    weight_tile_packed_i8: np.ndarray | None,
    epilogue_bytes: bytes | memoryview,
    tile_m: int,
    tile_n: int,
    simd_k: int,
    per_channel: bool,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    accum_init: bool = True,
    accum_out: bool = True,
    prev_acc_i32: np.ndarray | None = None,
    in_dtype: int = int(DType.INT8),
    w_dtype: int = int(DType.INT8),
    out_dtype: int = int(DType.INT8),
    asym_w_zp: bool = False,
    fused_lut: bool = False,
    lut_bytes: bytes | memoryview | None = None,
    prev_row_sum_i32: np.ndarray | None = None,
    tile_k: int = 16,
    w4_unpacked_nk: np.ndarray | None = None,
    group_size: int = 0,
    g_mult_ng: np.ndarray | None = None,
    g_wzp_ng: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Bit-exact emulation of a single `[tile_m, tile_n]` Hardware Tile Engine GEMM job (`W8A8` & `W4A8`)."""
    k_len = act_rows_i8.shape[1]
    assert act_rows_i8.shape == (tile_m, k_len)

    if accum_init or prev_acc_i32 is None:
        acc = np.zeros((tile_m, tile_n), dtype=np.int32)
        row_sum = np.zeros((tile_m,), dtype=np.int32)
    else:
        acc = prev_acc_i32.astype(np.int32).copy()
        row_sum = (
            prev_row_sum_i32.astype(np.int32).copy()
            if prev_row_sum_i32 is not None else np.zeros((tile_m,), dtype=np.int32)
        )

    act_raw = act_rows_i8.view(np.uint8)
    act_s8 = ((act_raw ^ 0x80).view(np.int8) if int(in_dtype) == int(DType.UINT8) else act_raw.view(np.int8))
    w_is_4b = int(w_dtype) in (int(DType.INT4), int(DType.UINT4))

    if w_is_4b:
        assert w4_unpacked_nk is not None and w4_unpacked_nk.shape == (tile_n, k_len)
        w_s4 = (
            (w4_unpacked_nk.astype(np.int32) - 8)
            if int(w_dtype) == int(DType.UINT4)
            else w4_unpacked_nk.astype(np.int32)
        )
        act_i32 = act_s8.astype(np.int32)
        row_sum = ((row_sum.astype(np.int64) + act_i32.sum(axis=1, dtype=np.int64)) & 0xFFFFFFFF).astype(
            np.uint32
        ).view(np.int32)
        if group_size > 0:
            assert g_mult_ng is not None
            num_kt = k_len // tile_k
            kt_per_grp = group_size // tile_k
            gm_i64 = np.asarray(g_mult_ng, dtype=np.int64)
            gz_i32 = (
                np.zeros_like(gm_i64, dtype=np.int32)
                if g_wzp_ng is None
                else np.asarray(g_wzp_ng, dtype=np.int32)
            )
            for kt in range(num_kt):
                g_idx = kt // kt_per_grp
                k0, k1 = kt * tile_k, (kt + 1) * tile_k
                w_diff_kt = w_s4[:, k0:k1] - gz_i32[:, g_idx : g_idx + 1]
                dot_kt = (act_i32[:, k0:k1] @ w_diff_kt.T).astype(np.int64)
                contrib = (dot_kt * gm_i64[:, g_idx][None, :]) & 0xFFFFFFFF
                acc = ((acc.astype(np.uint32) + contrib.astype(np.uint32)) & 0xFFFFFFFF).astype(
                    np.uint32
                ).view(np.int32)
        else:
            for kt in range(k_len // tile_k):
                k0, k1 = kt * tile_k, (kt + 1) * tile_k
                dot_kt = (act_i32[:, k0:k1] @ w_s4[:, k0:k1].T).astype(np.int64)
                acc = ((acc.astype(np.uint32) + (dot_kt & 0xFFFFFFFF).astype(np.uint32)) & 0xFFFFFFFF).astype(
                    np.uint32
                ).view(np.int32)
    else:
        assert weight_tile_packed_i8 is not None
        assert weight_tile_packed_i8.shape == (k_len // simd_k, tile_n, simd_k)
        w_raw = weight_tile_packed_i8.view(np.uint8)
        w_s8 = ((w_raw ^ 0x80).view(np.int8) if int(w_dtype) == int(DType.UINT8) else w_raw.view(np.int8))
        act_steps = act_s8.reshape(tile_m, k_len // simd_k, simd_k).astype(np.int32)
        w_steps = w_s8.astype(np.int32)
        for ks in range(k_len // simd_k):
            row_sum = (row_sum + act_steps[:, ks, :].sum(axis=1)).astype(np.int32)
            acc = (acc + (act_steps[:, ks, :] @ w_steps[ks, :, :].T)).astype(np.int32)

    if prev_row_sum_i32 is not None:
        prev_row_sum_i32[:] = row_sum

    if not accum_out:
        return acc, None

    eff_bias = np.zeros((tile_n,), dtype=np.int32)
    mult = np.zeros((tile_n,), dtype=np.int32)
    rshift = np.zeros((tile_n,), dtype=np.uint8)
    w_zp = np.zeros((tile_n,), dtype=np.int32)

    if per_channel:
        for nl in range(tile_n):
            rec = ChannelEpilogue.unpack(epilogue_bytes[nl * 12:(nl + 1) * 12])
            eff_bias[nl] = rec.effective_bias
            mult[nl] = rec.mult
            rshift[nl] = rec.rshift
            w_zp[nl] = rec.w_zp
    else:
        rec = ChannelEpilogue.unpack(epilogue_bytes[:12])
        eff_bias[:] = rec.effective_bias
        mult[:] = rec.mult
        rshift[:] = rec.rshift
        w_zp[:] = rec.w_zp

    acc_eff = (
        ((acc.astype(np.int64) - row_sum.astype(np.int64)[:, None] * w_zp.astype(np.int64)[None, :]) & 0xFFFFFFFF)
        .astype(np.uint32)
        .view(np.int32)
        if (asym_w_zp and group_size == 0)
        else acc
    )

    out_is_u8 = (int(out_dtype) == int(DType.UINT8))
    zp_s8 = _s8_from_byte((out_zp & 0xFF) ^ 0x80) if out_is_u8 else _s8_from_byte(out_zp)
    if out_is_u8:
        cmin_s = _s8_from_byte(max(0, min(255, int(clamp_min))) ^ 0x80)
        cmax_s = _s8_from_byte(max(0, min(255, int(clamp_max))) ^ 0x80)
    else:
        cmin_s = max(-128, min(127, int(clamp_min)))
        cmax_s = max(-128, min(127, int(clamp_max)))

    q_s8 = requantize_int32(
        acc_i32            = acc_eff,
        effective_bias_i32 = eff_bias[None, :],
        mult_i32           = mult[None, :],
        total_rshift_u8    = rshift[None, :],
        zp_out             = zp_s8,
        clamp_min          = cmin_s,
        clamp_max          = cmax_s,
        out_dtype          = np.int8,
    )
    pre_u8 = (q_s8.view(np.uint8) ^ 0x80) if out_is_u8 else q_s8.view(np.uint8)
    if fused_lut and lut_bytes is not None:
        lut_arr = np.frombuffer(lut_bytes, dtype=np.uint8, count=256)
        final_u8 = lut_arr[pre_u8]
    else:
        final_u8 = pre_u8

    return acc, final_u8.view(np.int8)


# Full-Package Golden Tile Emulator ----------------------------------------------------------------

class GoldenTileEmulator:
    """Bit-exact reference executor operating strictly on `litenpu_pkg.bin` + quantized input."""

    def __init__(
        self,
        pkg_bytes_or_path: bytes | str,
        hw_config: HardwareConfig | None = None,
        max_k_chunk: int = 0,
    ):
        if isinstance(pkg_bytes_or_path, str):
            with open(pkg_bytes_or_path, "rb") as f:
                self.pkg_bytes = f.read()
        else:
            self.pkg_bytes = bytes(pkg_bytes_or_path)

        self.header, self.layers, self.weights_mv, self.epilogue_mv = parse_package(self.pkg_bytes)
        self.tile_m = int(self.header.tile_m)
        self.tile_n = int(self.header.tile_n)
        self.tile_k = int(self.header.tile_k)
        # Canonical trailer rule (common.package_trailer_layout); `parse_package` already validated the length.
        self.io_bindings = unpack_package_io_bindings(self.pkg_bytes, self.header)
        # `simd_k` comes from the package header (`flags[15:8]`); 0 = unspecified -> target config, else 8.
        hdr_sk = int(self.header.simd_k)
        if hw_config is not None:
            if hdr_sk != 0 and hdr_sk != int(hw_config.simd_k):
                raise ValueError(
                    f"Package was packed for simd_k={hdr_sk}, but target hw_config.simd_k={hw_config.simd_k}."
                )
            self.simd_k = int(hw_config.simd_k)
        else:
            self.simd_k = hdr_sk if hdr_sk != 0 else 8
        self.hw_config = hw_config
        self.max_k_chunk = max(0, int(max_k_chunk))
        self.last_hw_cycles: int = 0
        self.layer_hw_cycles: list[int] = []
        self.last_onchip_arena: bytearray = bytearray()

        if hw_config is not None:
            req = int(self.header.flags) & 0xFF
            if (req & ~hw_config.feature_mask) != 0:
                raise ValueError(
                    f"Package requires HWFeature {HWFeature.format_expr(req)!r} "
                    f"(0x{req:02x}), missing in target {hw_config.features_expr!r} "
                    f"(0x{hw_config.feature_mask:04x})."
                )
            if self.header.required_onchip_bytes > hw_config.onchip_arena_bytes:
                raise ValueError(
                    f"Package requires {self.header.required_onchip_kb} KiB on-chip scratchpad, "
                    f"exceeding target {hw_config.onchip_arena_kb} KiB."
                )
            for idx_l, ly in enumerate(self.layers):
                if not (ly.flags & int(LayerFlags.HW_ACCELERATED)):
                    continue
                lop = OpType(ly.op_type)
                w_is_4b = ly.w_dtype in (int(DType.INT4), int(DType.UINT4))
                grp_q = bool(ly.flags & int(LayerFlags.GROUP_QUANT))
                if w_is_4b or grp_q:
                    if HWFeature.LOWBIT not in hw_config.features:
                        raise ValueError(
                            f"Layer {idx_l} ({lop.name}) requires HWFeature.LOWBIT, "
                            f"missing in target {hw_config.features_expr!r}."
                        )
                if (ly.flags & int(LayerFlags.SPATIAL_IM2COL)) or lop in (
                    OpType.DEPTHWISE_CONV2D, OpType.MAXPOOL2D, OpType.AVGPOOL2D,
                    OpType.GLOBAL_AVGPOOL2D, OpType.GLOBAL_MAXPOOL2D,
                ):
                    if HWFeature.SPATIAL2D not in hw_config.features:
                        raise ValueError(
                            f"Layer {idx_l} ({lop.name}) requires HWFeature.SPATIAL2D, "
                            f"missing in target {hw_config.features_expr!r}."
                        )
                if lop in (OpType.BATCHED_MATMUL, OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX) or (
                    lop == OpType.TRANSPOSE_2D and ly.reserved0 == TRANSPOSE_SUBOP_MAT2D
                ):
                    if HWFeature.TRANSFORMER not in hw_config.features:
                        raise ValueError(
                            f"Layer {idx_l} ({lop.name}) requires HWFeature.TRANSFORMER, "
                            f"missing in target {hw_config.features_expr!r}."
                        )
                elif (
                    lop == OpType.GATHER or
                    (lop == OpType.TRANSPOSE_2D and ly.reserved0 == TRANSPOSE_SUBOP_SWAP_MID)
                ):
                    if HWFeature.POINTWISE not in hw_config.features:
                        raise ValueError(
                            f"Layer {idx_l} ({lop.name}) requires HWFeature.POINTWISE, "
                            f"missing in target {hw_config.features_expr!r}."
                        )
                pre_dt = (
                    int(DType.UINT8)
                    if ((ly.flags & int(LayerFlags.FUSED_LUT)) and (ly.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                    else (int(DType.INT8) if (ly.flags & int(LayerFlags.FUSED_LUT)) else ly.out_dtype_code)
                )
                if (
                    ly.in_dtype == int(DType.UINT8) or
                    pre_dt == int(DType.UINT8) or
                    bool(ly.flags & int(LayerFlags.FUSED_LUT)) or
                    (lop in (OpType.GEMM, OpType.CONV2D) and (not w_is_4b) and bool(ly.flags & int(LayerFlags.ASYM_WEIGHT_ZP)))
                ):
                    if HWFeature.POINTWISE not in hw_config.features:
                        raise ValueError(
                            f"Layer {idx_l} ({lop.name}) requires HWFeature.POINTWISE, "
                            f"missing in target {hw_config.features_expr!r}."
                        )

    def _effective_hw_config(self) -> HardwareConfig:
        if self.hw_config is not None:
            return self.hw_config
        return HardwareConfig(
            tile_m   = self.tile_m,
            tile_n   = self.tile_n,
            tile_k   = self.tile_k,
            simd_k   = self.simd_k,
            features = HWFeature.FULL,
        )

    def _primary_input_binding(self) -> PackageIOBinding | None:
        return next(
            (b for b in self.io_bindings if int(b.direction) in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)),
            None,
        )

    def _prepack_primary_input(self, input_q: np.ndarray) -> tuple[bytes, int]:
        """Return `(arena_bytes, arena_offset)` applying package ABI v5 input-prepack metadata."""
        in_raw = np.ascontiguousarray(input_q).view(np.uint8).reshape(-1)
        b = self._primary_input_binding()
        if b is not None and io_binding_requires_prepack(b):
            if in_raw.nbytes != int(b.byte_size):
                raise ValueError(
                    f"Input byte length mismatch: expected logical {int(b.byte_size)}, got {in_raw.nbytes}."
                )
            return prepack_io_bytes(b, in_raw), int(b.arena_offset)
        if in_raw.nbytes != self.header.input_bytes:
            raise ValueError(
                f"Input byte length mismatch: expected {self.header.input_bytes}, got {in_raw.nbytes}."
            )
        return in_raw.tobytes(), int(self.header.input_offset)

    def run(
        self,
        input_q: np.ndarray,
        return_arena: bool = False,
        max_k_chunk: int | None = None,
    ) -> np.ndarray | tuple[np.ndarray, bytearray]:
        """Execute all layers in topological order inside a simulated physical DDR arena."""
        in_arena, in_off = self._prepack_primary_input(input_q)

        eff_onchip_bytes = (
            self.hw_config.onchip_arena_bytes
            if self.hw_config is not None
            else max(self.header.required_onchip_bytes, 0)
        )
        dual_arena = _DualArena(self.header.arena_bytes, eff_onchip_bytes)
        _write_blob(dual_arena, in_off, in_arena)

        prev_k_chunk = self.max_k_chunk
        if max_k_chunk is not None:
            self.max_k_chunk = max(0, int(max_k_chunk))
        try:
            self.last_hw_cycles = 0
            self.layer_hw_cycles = []
            for layer in self.layers:
                cyc_before = self.last_hw_cycles
                self._execute_layer(dual_arena, layer)
                self.layer_hw_cycles.append(self.last_hw_cycles - cyc_before)
        finally:
            self.max_k_chunk = prev_k_chunk

        self.last_onchip_arena = dual_arena.onchip
        out_np_dt = _np_dt(self.header.output_dtype)
        out_buf = np.frombuffer(
            dual_arena.ddr,
            dtype=out_np_dt,
            count=self.header.output_bytes // out_np_dt.itemsize,
            offset=self.header.output_offset,
        ).copy()
        prod_layer = next(
            (
                ly for ly in reversed(self.layers)
                if not ly.out_onchip and ly.op_type != int(OpType.NOP) and int(ly.out_arena_off) == int(self.header.output_offset)
            ),
            self.layers[-1] if self.layers else None,
        )
        if prod_layer is not None and (prod_layer.out_h * prod_layer.out_w * prod_layer.out_c * out_np_dt.itemsize) == self.header.output_bytes:
            out_shaped = out_buf.reshape(prod_layer.out_h, prod_layer.out_w, prod_layer.out_c)
        else:
            out_shaped = out_buf

        if return_arena:
            return out_shaped, dual_arena.ddr
        return out_shaped

    def run_multi(
        self,
        inputs: dict[str, np.ndarray] | list[np.ndarray] | tuple[np.ndarray, ...],
        return_arena: bool = False,
        max_k_chunk: int | None = None,
    ) -> dict[str, np.ndarray] | tuple[dict[str, np.ndarray], bytearray]:
        """Execute multi-input / multi-output packages and return named NHWC outputs."""
        if not self.io_bindings:
            if isinstance(inputs, dict):
                if len(inputs) != 1:
                    raise ValueError(f"Single-IO package requires 1 input, got {len(inputs)}.")
                x_in = next(iter(inputs.values()))
            else:
                if len(inputs) != 1:
                    raise ValueError(f"Single-IO package requires 1 input, got {len(inputs)}.")
                x_in = inputs[0]
            res = self.run(x_in, return_arena=return_arena, max_k_chunk=max_k_chunk)
            if return_arena:
                out_arr, ddr_buf = res
                return {"output": out_arr}, ddr_buf
            return {"output": res}

        in_bindings  = [b for b in self.io_bindings if b.direction in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)]
        out_bindings = [b for b in self.io_bindings if b.direction in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)]
        if isinstance(inputs, dict):
            in_map = inputs
        else:
            if len(inputs) != len(in_bindings):
                raise ValueError(f"Expected {len(in_bindings)} positional inputs, got {len(inputs)}.")
            in_map = {b.name: arr for b, arr in zip(in_bindings, inputs)}

        eff_onchip_bytes = (
            self.hw_config.onchip_arena_bytes
            if self.hw_config is not None
            else max(self.header.required_onchip_bytes, 0)
        )
        dual_arena = _DualArena(self.header.arena_bytes, eff_onchip_bytes)
        for b in in_bindings:
            if b.name in in_map:
                arr_in = in_map[b.name]
            elif len(in_bindings) == 1 and len(in_map) == 1:
                arr_in = next(iter(in_map.values()))
            else:
                raise KeyError(f"Missing required input '{b.name}' for package.")
            in_raw = np.ascontiguousarray(arr_in).view(np.uint8).reshape(-1)
            if in_raw.nbytes != b.byte_size:
                raise ValueError(
                    f"Input '{b.name}' byte length mismatch: expected {b.byte_size}, got {in_raw.nbytes}."
                )
            if io_binding_requires_prepack(b):
                in_arena = prepack_io_bytes(b, in_raw)
            else:
                in_arena = in_raw.tobytes()
            _write_blob(dual_arena, b.arena_offset, in_arena)

        prev_k_chunk = self.max_k_chunk
        if max_k_chunk is not None:
            self.max_k_chunk = max(0, int(max_k_chunk))
        try:
            self.last_hw_cycles = 0
            self.layer_hw_cycles = []
            for layer in self.layers:
                cyc_before = self.last_hw_cycles
                self._execute_layer(dual_arena, layer)
                self.layer_hw_cycles.append(self.last_hw_cycles - cyc_before)
        finally:
            self.max_k_chunk = prev_k_chunk

        self.last_onchip_arena = dual_arena.onchip
        alias_counts: dict[int, int] = {}
        for ob in out_bindings:
            off = int(ob.arena_offset)
            alias_counts[off] = alias_counts.get(off, 0) + 1

        outputs: dict[str, np.ndarray] = {}
        for idx, ob in enumerate(out_bindings):
            out_np_dt = _np_dt(ob.dtype)
            elem_b    = int(out_np_dt.itemsize)
            out_buf = np.frombuffer(
                dual_arena.ddr,
                dtype=out_np_dt,
                count=ob.byte_size // elem_b,
                offset=ob.arena_offset,
            ).copy()
            c_hint = (int(ob.row_stride_bytes) // elem_b) if (
                int(ob.row_stride_bytes) >= elem_b and (int(ob.row_stride_bytes) % elem_b) == 0
            ) else 0
            prod_layer = next(
                (
                    ly for ly in reversed(self.layers)
                    if (not ly.out_onchip) and
                    ly.op_type != int(OpType.NOP) and
                    int(ly.out_arena_off) == int(ob.arena_offset) and
                    (c_hint == 0 or int(ly.out_c) == c_hint)
                ),
                None,
            )
            if (
                alias_counts.get(int(ob.arena_offset), 0) <= 1 and
                prod_layer is not None and
                (prod_layer.out_h * prod_layer.out_w * prod_layer.out_c * elem_b) == ob.byte_size
            ):
                out_arr = out_buf.reshape(prod_layer.out_h, prod_layer.out_w, prod_layer.out_c)
            else:
                ob_shp = _nhwc_shape_from_io_binding(ob, elem_b)
                if ob_shp is not None:
                    out_arr = out_buf.reshape(ob_shp)
                elif prod_layer is not None and (prod_layer.out_h * prod_layer.out_w * prod_layer.out_c * elem_b) == ob.byte_size:
                    out_arr = out_buf.reshape(prod_layer.out_h, prod_layer.out_w, prod_layer.out_c)
                else:
                    out_arr = out_buf
            out_key = ob.name if ob.name else (f"output_{idx}" if len(out_bindings) > 1 else "output")
            outputs[out_key] = out_arr

        if return_arena:
            return outputs, dual_arena.ddr
        return outputs

    def _execute_layer(self, arena: bytearray | _DualArena, layer: LayerDesc) -> None:
        flags = LayerFlags(layer.flags)
        op = OpType(layer.op_type)
        if op == OpType.NOP:
            return
        tn = self.tile_n
        s1_str = _src1_stride(layer, tn)
        s2_str = _src2_stride(layer, tn)
        dst_str = _dst_stride(layer, tn)
        out_np_dt = _np_dt(layer.out_dtype_code)
        in_mem  = _arena_target(arena, layer.in_onchip)
        in2_mem = _arena_target(arena, layer.in2_onchip)
        out_mem = _arena_target(arena, layer.out_onchip)
        ddr_mem = _arena_target(arena, False)

        if op in (OpType.GEMM, OpType.CONV2D) and (LayerFlags.HW_ACCELERATED in flags):
            tm, tk, sk = self.tile_m, self.tile_k, self.simd_k
            eff_cfg = self._effective_hw_config()
            m_logical = layer.out_h * layer.out_w or layer.m_padded
            m_tiles = align_up(m_logical, tm) // tm
            groups = max(1, int(layer.aux_u16)) if op == OpType.CONV2D else 1
            c_in_g = layer.in_c // groups
            c_out_g = layer.out_c // groups
            n_pad_g = layer.n_padded // groups
            n_tiles_g = n_pad_g // tn
            k_padded = layer.k_padded
            per_ch = (LayerFlags.PER_CHANNEL_REQ in flags)
            fused_lut = (LayerFlags.FUSED_LUT in flags)
            asym_wzp = (LayerFlags.ASYM_WEIGHT_ZP in flags)
            w_is_4b = layer.w_dtype in (int(DType.INT4), int(DType.UINT4))
            w_is_u4 = (layer.w_dtype == int(DType.UINT4))
            grp_quant = (LayerFlags.GROUP_QUANT in flags)
            group_size = (1 << (int(layer.reserved1) & 0x0F)) if grp_quant else 0
            if grp_quant and (not w_is_4b or group_size not in LOWBIT_GROUP_SIZES or (group_size % tk) != 0):
                raise ValueError(f"Invalid GROUP_QUANT configuration: w_dtype={layer.w_dtype}, group_size={group_size}.")

            pre_dt = (
                int(DType.UINT8)
                if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
            )

            lut_slice = None
            if fused_lut:
                epi_rec_bytes = (layer.n_padded * 12) if per_ch else 12
                lut_off = layer.epilogue_pkg_off + align_up(epi_rec_bytes, LITENPU_ALIGN_BYTES)
                lut_slice = self.epilogue_mv[lut_off:lut_off + 256]

            out_mat = np.zeros((layer.m_padded, layer.n_padded), dtype=np.int8)
            in_tile_blocked  = (LayerFlags.TILE_BLOCKED_IN in flags) and (LayerFlags.IM2COL_NEEDED not in flags) and (LayerFlags.SPATIAL_IM2COL not in flags)
            out_tile_blocked = (LayerFlags.TILE_BLOCKED_OUT in flags)
            out_pad64        = (LayerFlags.PAD64_OUT in flags)

            n_groups_lanes = (tn + eff_cfg.lanes_n - 1) // max(1, eff_cfg.lanes_n)
            k_steps = k_padded // sk
            double_k = w_is_4b and is_w4_double_k(eff_cfg)
            nt_w_bytes = (
                w4_ntile_weight_bytes(k_padded, eff_cfg, group_size)
                if w_is_4b else (tn * k_padded)
            )
            w_grp_bytes = n_tiles_g * nt_w_bytes

            for g in range(groups):
                if LayerFlags.IM2COL_NEEDED in flags:
                    materialize_hw_input_buffer(arena, layer, tile_n=tn, group_idx=g, num_groups=groups)
                    act_mem = ddr_mem
                    act_base = layer.in2_arena_off
                    act_stride = k_padded
                elif LayerFlags.SPATIAL_IM2COL in flags:
                    act_mem = in_mem
                    act_base = layer.in_arena_off + g * align_up(c_in_g, tk)
                    act_stride = s1_str
                else:
                    act_mem = in_mem
                    act_base = layer.in_arena_off + g * c_in_g
                    act_stride = s1_str

                w_g_off = layer.weight_pkg_off + g * w_grp_bytes
                w_group = None
                w4_unp_g = None
                gm_unp_g = None
                gz_unp_g = None
                if w_is_4b:
                    w4_unp_g, gm_unp_g, gz_unp_g = unpack_weights_w4_from_tiles(
                        self.weights_mv[w_g_off:w_g_off + w_grp_bytes],
                        n_padded   = n_pad_g,
                        k_padded   = k_padded,
                        cfg        = eff_cfg,
                        is_uint4   = w_is_u4,
                        group_size = group_size,
                    )
                else:
                    w_group = np.frombuffer(
                        self.weights_mv,
                        dtype=np.int8,
                        count=n_pad_g * k_padded,
                        offset=w_g_off,
                    ).reshape(n_tiles_g, k_padded // sk, tn, sk)

                epi_g_base = layer.epilogue_pkg_off + (g * n_pad_g * 12 if per_ch else 0)

                for nt in range(n_tiles_g):
                    epi_off = epi_g_base + (nt * tn * 12 if per_ch else 0)
                    epi_len = (tn * 12) if per_ch else 12
                    epi_slice = self.epilogue_mv[epi_off:epi_off + epi_len]
                    c0_nt, c1_nt = nt * tn, (nt + 1) * tn

                    for mt in range(m_tiles):
                        eff_m = min(tm, m_logical - mt * tm)
                        if LayerFlags.SPATIAL_IM2COL in flags:
                            act_rows = _extract_spatial_im2col_tile(
                                act_mem, layer, act_base, act_stride, mt, tm, tk
                            )
                        else:
                            act_rows = _read_gemm_act_tile(
                                act_mem, act_base, act_stride, mt, eff_m, k_padded, tm, tk,
                                tile_blocked=in_tile_blocked,
                            )

                        if self.max_k_chunk > 0 and (LayerFlags.SPATIAL_IM2COL not in flags):
                            k_unit = max(tk, group_size)
                            k_step_max = max(k_unit, (self.max_k_chunk // k_unit) * k_unit)
                            acc_cur: np.ndarray | None = None
                            rsum_cur = np.zeros((tm,), dtype=np.int32)
                            out_tile = None
                            for k_off in range(0, k_padded, k_step_max):
                                k_chunk = min(k_step_max, k_padded - k_off)
                                is_last = (k_off + k_chunk) >= k_padded
                                ks0, ks1 = k_off // sk, (k_off + k_chunk) // sk
                                g0 = (k_off // group_size) if group_size > 0 else 0
                                g1 = ((k_off + k_chunk + group_size - 1) // group_size) if group_size > 0 else 0
                                acc_cur, out_tile = emulate_single_tile(
                                    act_rows_i8           = act_rows[:, k_off : k_off + k_chunk],
                                    weight_tile_packed_i8 = None if w_is_4b else w_group[nt, ks0:ks1],
                                    epilogue_bytes        = epi_slice,
                                    tile_m                = tm,
                                    tile_n                = tn,
                                    simd_k                = sk,
                                    per_channel           = per_ch,
                                    out_zp                = layer.out_zp,
                                    clamp_min             = layer.clamp_min,
                                    clamp_max             = layer.clamp_max,
                                    accum_init            = (k_off == 0),
                                    accum_out             = is_last,
                                    prev_acc_i32          = acc_cur,
                                    prev_row_sum_i32      = rsum_cur,
                                    in_dtype              = layer.in_dtype,
                                    w_dtype               = layer.w_dtype,
                                    out_dtype             = pre_dt,
                                    asym_w_zp             = asym_wzp,
                                    fused_lut             = fused_lut,
                                    lut_bytes             = lut_slice,
                                    tile_k                = tk,
                                    w4_unpacked_nk        = w4_unp_g[c0_nt:c1_nt, k_off : k_off + k_chunk] if w_is_4b else None,
                                    group_size            = group_size,
                                    g_mult_ng             = gm_unp_g[c0_nt:c1_nt, g0:g1] if (w_is_4b and gm_unp_g is not None) else None,
                                    g_wzp_ng              = gz_unp_g[c0_nt:c1_nt, g0:g1] if (w_is_4b and gz_unp_g is not None) else None,
                                )
                            assert out_tile is not None
                        else:
                            _, out_tile = emulate_single_tile(
                                act_rows_i8           = act_rows,
                                weight_tile_packed_i8 = None if w_is_4b else w_group[nt],
                                epilogue_bytes        = epi_slice,
                                tile_m                = tm,
                                tile_n                = tn,
                                simd_k                = sk,
                                per_channel           = per_ch,
                                out_zp                = layer.out_zp,
                                clamp_min             = layer.clamp_min,
                                clamp_max             = layer.clamp_max,
                                in_dtype              = layer.in_dtype,
                                w_dtype               = layer.w_dtype,
                                out_dtype             = pre_dt,
                                asym_w_zp             = asym_wzp,
                                fused_lut             = fused_lut,
                                lut_bytes             = lut_slice,
                                tile_k                = tk,
                                w4_unpacked_nk        = w4_unp_g[c0_nt:c1_nt] if w_is_4b else None,
                                group_size            = group_size,
                                g_mult_ng             = gm_unp_g[c0_nt:c1_nt] if (w_is_4b and gm_unp_g is not None) else None,
                                g_wzp_ng              = gz_unp_g[c0_nt:c1_nt] if (w_is_4b and gz_unp_g is not None) else None,
                            )
                        col0 = g * n_pad_g + nt * tn
                        out_mat[mt * tm:mt * tm + eff_m, col0:col0 + tn] = out_tile[:eff_m]
                        if out_tile_blocked:
                            tb_off = layer.out_arena_off + (mt * (layer.n_padded // tn) + (g * n_tiles_g + nt)) * (tm * tn)
                            _write_blob(out_mem, tb_off, np.ascontiguousarray(out_tile[:eff_m]).tobytes())
                        tile_cyc = (
                            ((k_steps // 2) * eff_m * n_groups_lanes)
                            if double_k
                            else (k_steps * eff_m * n_groups_lanes)
                        )
                        self.last_hw_cycles += max(1, int(tile_cyc))

            if out_tile_blocked:
                pass
            elif groups > 1 and n_pad_g > c_out_g:
                gathered = np.empty((m_logical, layer.out_c), dtype=np.int8)
                for g in range(groups):
                    gathered[:, g * c_out_g:(g + 1) * c_out_g] = (
                        out_mat[:m_logical, g * n_pad_g:g * n_pad_g + c_out_g]
                    )
                _write_rows_2d(out_mem, layer.out_arena_off, gathered, dst_str)
            elif out_pad64:
                _write_rows_2d(out_mem, layer.out_arena_off, out_mat[:m_logical, :layer.n_padded], dst_str)
            elif (LayerFlags.STRIDED_OUT not in flags) and layer.n_padded > layer.out_c and m_logical > 1:
                compacted = np.ascontiguousarray(out_mat[:m_logical, :layer.out_c])
                _write_blob(out_mem, layer.out_arena_off, compacted.tobytes())
            else:
                _write_blob(out_mem, layer.out_arena_off, np.ascontiguousarray(out_mat[:m_logical]).tobytes())

        elif op in (OpType.GEMM, OpType.CONV2D):
            # CPU fallback path (`HW_ACCELERATED == 0`), matching `litenpu_gemm_ex` / `litenpu_conv2d_nhwc_ex`.
            tk, sk = self.tile_k, self.simd_k
            eff_cfg = self._effective_hw_config()
            m_rows = layer.out_h * layer.out_w
            groups = max(1, int(layer.aux_u16)) if op == OpType.CONV2D else 1
            c_in_g = layer.in_c // groups
            c_out_g = layer.out_c // groups
            n_pad_g = align_up(c_out_g, tn)
            n_tiles_g = n_pad_g // tn
            per_ch = (LayerFlags.PER_CHANNEL_REQ in flags)
            fused_lut = (LayerFlags.FUSED_LUT in flags)
            asym_wzp = (LayerFlags.ASYM_WEIGHT_ZP in flags)
            sp_im2col = (LayerFlags.SPATIAL_IM2COL in flags)
            w_is_4b = layer.w_dtype in (int(DType.INT4), int(DType.UINT4))
            w_is_u4 = (layer.w_dtype == int(DType.UINT4))
            grp_quant = (LayerFlags.GROUP_QUANT in flags)
            group_size = (1 << (int(layer.reserved1) & 0x0F)) if grp_quant else 0
            pre_dt = (
                int(DType.UINT8)
                if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
            )
            in_np_dt = _np_dt(layer.in_dtype)
            if LayerFlags.TILE_BLOCKED_IN in flags:
                x_in_2d = _read_tile_blocked_2d(
                    in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, self.tile_m, tk, in_np_dt
                )
            else:
                x_in_2d = _read_rows_2d(in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, in_np_dt)

            lut_slice = None
            if fused_lut:
                n_rec_cnt = layer.n_padded if layer.n_padded >= layer.out_c else align_up(layer.out_c, tn)
                epi_rec_b = (n_rec_cnt * 12) if per_ch else 12
                lut_off = layer.epilogue_pkg_off + align_up(epi_rec_b, LITENPU_ALIGN_BYTES)
                lut_slice = self.epilogue_mv[lut_off:lut_off + 256]

            if op == OpType.CONV2D:
                kh, kw, sh, sw = layer.unpack_kernel()
                dh = ((layer.reserved0 >> 4) & 0xF) or 1
                dw = (layer.reserved0 & 0xF) or 1
                pad_t, pad_l, pad_b, pad_r = _unpack_pads(layer.pads_packed)
                c_k_step = align_up(c_in_g, tk) if sp_im2col else c_in_g
                k_total = kh * kw * c_k_step
            else:
                kh = kw = sh = sw = dh = dw = 1
                pad_t = pad_l = pad_b = pad_r = 0
                c_k_step = c_in_g
                k_total = c_in_g

            k_padded = layer.k_padded if layer.k_padded >= k_total else align_up(k_total, tk)
            nt_w_bytes = (
                w4_ntile_weight_bytes(k_padded, eff_cfg, group_size)
                if w_is_4b else (tn * k_padded)
            )
            w_grp_bytes = n_tiles_g * nt_w_bytes
            x_nhwc = x_in_2d.reshape(layer.in_h, layer.in_w, layer.in_c)
            zp_cast = np.uint8(layer.in_zp & 0xFF).view(in_np_dt)

            y_groups: list[np.ndarray] = []
            for g in range(groups):
                if op == OpType.CONV2D:
                    xg = np.ascontiguousarray(x_nhwc[:, :, g * c_in_g:(g + 1) * c_in_g])
                    if pad_t or pad_l or pad_b or pad_r:
                        xg_pad = np.pad(xg, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=zp_cast)
                    else:
                        xg_pad = xg
                    s_h, s_w, s_c = xg_pad.strides
                    patches = np.lib.stride_tricks.as_strided(
                        xg_pad,
                        shape=(layer.out_h, layer.out_w, kh, kw, c_in_g),
                        strides=(s_h * sh, s_w * sw, s_h * dh, s_w * dw, s_c),
                    )
                    if sp_im2col and c_k_step > c_in_g:
                        p_pad = np.full((layer.out_h, layer.out_w, kh, kw, c_k_step), zp_cast, dtype=in_np_dt)
                        p_pad[..., :c_in_g] = patches
                        x_mat = p_pad.reshape(m_rows, k_total)
                    else:
                        x_mat = np.ascontiguousarray(patches).reshape(m_rows, k_total)
                else:
                    x_mat = x_in_2d

                w_g_off = layer.weight_pkg_off + g * w_grp_bytes
                eff_b_g = np.zeros((c_out_g,), dtype=np.int32)
                mult_g = np.zeros((c_out_g,), dtype=np.int32)
                rsh_g = np.zeros((c_out_g,), dtype=np.uint8)
                wzp_g = np.zeros((c_out_g,), dtype=np.int8)
                for oc_g in range(c_out_g):
                    epi_idx = (
                        (g * n_pad_g + oc_g)
                        if (groups > 1 and layer.n_padded >= groups * n_pad_g)
                        else (g * c_out_g + oc_g)
                    ) if per_ch else 0
                    rec = ChannelEpilogue.unpack(
                        self.epilogue_mv[layer.epilogue_pkg_off + epi_idx * 12:layer.epilogue_pkg_off + (epi_idx + 1) * 12]
                    )
                    eff_b_g[oc_g] = rec.effective_bias
                    mult_g[oc_g] = rec.mult
                    rsh_g[oc_g] = rec.rshift
                    wzp_g[oc_g] = rec.w_zp if asym_wzp else 0

                if w_is_4b:
                    w4_pad, gm_pad, gz_pad = unpack_weights_w4_from_tiles(
                        self.weights_mv[w_g_off:w_g_off + w_grp_bytes],
                        n_padded   = n_pad_g,
                        k_padded   = k_padded,
                        cfg        = eff_cfg,
                        is_uint4   = w_is_u4,
                        group_size = group_size,
                    )
                    yg_u8 = eval_w4_gemm_from_params(
                        x_mk         = x_mat,
                        w_nk         = w4_pad[:c_out_g, :k_total],
                        eff_bias_i32 = eff_b_g,
                        mult_i32     = mult_g,
                        rshift_u8    = rsh_g,
                        out_zp       = layer.out_zp,
                        clamp_min    = layer.clamp_min,
                        clamp_max    = layer.clamp_max,
                        in_dtype     = DType(layer.in_dtype),
                        w_dtype      = DType(layer.w_dtype),
                        out_dtype    = DType(pre_dt),
                        wzp_s8       = wzp_g,
                        group_size   = group_size,
                        g_mult_u16   = gm_pad[:c_out_g] if gm_pad is not None else None,
                        g_wzp_s8     = gz_pad[:c_out_g] if gz_pad is not None else None,
                        lut_bytes    = lut_slice,
                    ).view(np.uint8)
                else:
                    w8_pack = np.frombuffer(
                        self.weights_mv, dtype=np.int8, count=n_pad_g * k_padded, offset=w_g_off
                    )
                    w8_pad = unpack_weights_from_tiles(w8_pack, n_pad_g, k_padded, tn, sk)[:c_out_g, :k_total]
                    x_s8 = ((x_mat.view(np.uint8) ^ 0x80).view(np.int8) if layer.in_dtype == int(DType.UINT8) else x_mat.view(np.int8)).astype(np.int32)
                    w_s8 = ((w8_pad.view(np.uint8) ^ 0x80).view(np.int8) if layer.w_dtype == int(DType.UINT8) else w8_pad).astype(np.int32)
                    acc_g = (x_s8 @ (w_s8 - wzp_g.astype(np.int32)[:, None]).T).astype(np.int32)
                    pre_is_u8 = (pre_dt == int(DType.UINT8))
                    zp_s8 = _s8_from_byte((layer.out_zp & 0xFF) ^ 0x80) if pre_is_u8 else _s8_from_byte(layer.out_zp)
                    cmin_s = _s8_from_byte(max(0, min(255, int(layer.clamp_min))) ^ 0x80) if pre_is_u8 else max(-128, min(127, int(layer.clamp_min)))
                    cmax_s = _s8_from_byte(max(0, min(255, int(layer.clamp_max))) ^ 0x80) if pre_is_u8 else max(-128, min(127, int(layer.clamp_max)))
                    q_s8 = requantize_int32(acc_g, eff_b_g[None, :], mult_g[None, :], rsh_g[None, :], zp_out=zp_s8, clamp_min=cmin_s, clamp_max=cmax_s, out_dtype=np.int8)
                    yg_u8 = (q_s8.view(np.uint8) ^ 0x80) if pre_is_u8 else q_s8.view(np.uint8)
                    if lut_slice is not None:
                        lut_arr = np.frombuffer(lut_slice, dtype=np.uint8, count=256)
                        yg_u8 = lut_arr[yg_u8]
                y_groups.append(yg_u8)

            out_u8_2d = np.concatenate(y_groups, axis=1) if groups > 1 else y_groups[0]
            if LayerFlags.TILE_BLOCKED_OUT in flags:
                tm_c       = self.tile_m
                n_pad_tot  = groups * n_pad_g
                n_tiles_c  = n_pad_tot // tn
                m_tiles_c  = align_up(m_rows, tm_c) // tm_c
                lut_arr_t  = np.frombuffer(lut_slice, dtype=np.uint8, count=256) if lut_slice is not None else None
                tail_b     = int(lut_arr_t[layer.out_zp & 0xFF]) if lut_arr_t is not None else (layer.out_zp & 0xFF)
                pad_mat    = np.full((m_tiles_c * tm_c, n_pad_tot), tail_b, dtype=np.uint8)
                pad_mat[:m_rows, :layer.out_c] = out_u8_2d
                for mt_c in range(m_tiles_c):
                    eff_m_c = min(tm_c, m_rows - mt_c * tm_c)
                    for nt_c in range(n_tiles_c):
                        tb_off = layer.out_arena_off + (mt_c * n_tiles_c + nt_c) * (tm_c * tn)
                        blk    = np.ascontiguousarray(pad_mat[mt_c * tm_c : mt_c * tm_c + eff_m_c, nt_c * tn : (nt_c + 1) * tn])
                        _write_blob(out_mem, tb_off, blk.tobytes())
            elif ((LayerFlags.STRIDED_OUT in flags) or (LayerFlags.PAD64_OUT in flags)) and dst_str > layer.out_c:
                lut_arr_t = np.frombuffer(lut_slice, dtype=np.uint8, count=256) if lut_slice is not None else None
                tail_b = int(lut_arr_t[layer.out_zp & 0xFF]) if lut_arr_t is not None else (layer.out_zp & 0xFF)
                padded_out = np.full((m_rows, dst_str), tail_b, dtype=np.uint8)
                padded_out[:, :layer.out_c] = out_u8_2d
                _write_blob(out_mem, layer.out_arena_off, padded_out.tobytes())
            else:
                _write_rows_2d(out_mem, layer.out_arena_off, out_u8_2d.view(out_np_dt), dst_str)

        elif op == OpType.DEPTHWISE_CONV2D:
            kh, kw, sh, sw = layer.unpack_kernel()
            dh = ((layer.reserved0 >> 4) & 0xF) or 1
            dw = (layer.reserved0 & 0xF) or 1
            pad_t, pad_l, pad_b, pad_r = _unpack_pads(layer.pads_packed)
            per_ch = (LayerFlags.PER_CHANNEL_REQ in flags)
            fused_lut = (LayerFlags.FUSED_LUT in flags)
            asym_wzp = (LayerFlags.ASYM_WEIGHT_ZP in flags)
            pre_dt = (
                int(DType.UINT8)
                if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
            )

            in_u8 = _read_rows_2d(
                in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, np.uint8
            ).reshape(layer.in_h, layer.in_w, layer.in_c)
            zp_b = np.uint8(layer.in_zp & 0xFF)
            if pad_t or pad_l or pad_b or pad_r:
                x_pad = np.pad(in_u8, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=zp_b)
            else:
                x_pad = in_u8

            in_is_u8 = (layer.in_dtype == int(DType.UINT8))
            w_is_u8 = (layer.w_dtype == int(DType.UINT8))
            x_s8_pad = ((x_pad ^ 0x80).view(np.int8) if in_is_u8 else x_pad.view(np.int8)).astype(np.int32)

            taps = kh * kw
            tn_pack = layer.aux_u16 or tn
            n_pad_w = max(int(layer.n_padded), align_up(int(layer.out_c), tn_pack))
            w_packed = np.frombuffer(
                self.weights_mv,
                dtype=np.uint8,
                count=n_pad_w * taps,
                offset=layer.weight_pkg_off,
            ).reshape(n_pad_w // tn_pack, taps, tn_pack)
            w_taps_c = w_packed.transpose(1, 0, 2).reshape(taps, n_pad_w)[:, :layer.out_c]
            w_s8 = ((w_taps_c ^ 0x80).view(np.int8) if w_is_u8 else w_taps_c.view(np.int8)).astype(np.int32)

            eff_b = np.zeros((layer.out_c,), dtype=np.int32)
            mult = np.zeros((layer.out_c,), dtype=np.int32)
            rsh = np.zeros((layer.out_c,), dtype=np.uint8)
            wzp = np.zeros((layer.out_c,), dtype=np.int32)
            if per_ch:
                for c in range(layer.out_c):
                    rec = ChannelEpilogue.unpack(
                        self.epilogue_mv[layer.epilogue_pkg_off + c * 12:layer.epilogue_pkg_off + (c + 1) * 12]
                    )
                    eff_b[c] = rec.effective_bias
                    mult[c] = rec.mult
                    rsh[c] = rec.rshift
                    wzp[c] = rec.w_zp if asym_wzp else 0
            else:
                rec = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + 12])
                eff_b[:] = rec.effective_bias
                mult[:] = rec.mult
                rsh[:] = rec.rshift
                wzp[:] = rec.w_zp if asym_wzp else 0

            w_diff = w_s8 - wzp[None, :]  # [taps, out_c]
            acc_2d = np.zeros((layer.out_h * layer.out_w, layer.out_c), dtype=np.int32)
            tap_i = 0
            for r in range(kh):
                for s in range(kw):
                    win = x_s8_pad[
                        r * dh:r * dh + layer.out_h * sh:sh,
                        s * dw:s * dw + layer.out_w * sw:sw,
                        :,
                    ].reshape(-1, layer.out_c)
                    acc_2d = (acc_2d + win * w_diff[tap_i][None, :]).astype(np.int32)
                    tap_i += 1

            pre_is_u8 = (pre_dt == int(DType.UINT8))
            zp_s8 = _s8_from_byte((layer.out_zp & 0xFF) ^ 0x80) if pre_is_u8 else _s8_from_byte(layer.out_zp)
            if pre_is_u8:
                cmin_s = _s8_from_byte(max(0, min(255, int(layer.clamp_min))) ^ 0x80)
                cmax_s = _s8_from_byte(max(0, min(255, int(layer.clamp_max))) ^ 0x80)
            else:
                cmin_s = max(-128, min(127, int(layer.clamp_min)))
                cmax_s = max(-128, min(127, int(layer.clamp_max)))

            q_s8 = requantize_int32(
                acc_2d, eff_b[None, :], mult[None, :], rsh[None, :],
                zp_out=zp_s8, clamp_min=cmin_s, clamp_max=cmax_s, out_dtype=np.int8,
            )
            pre_u8 = (q_s8.view(np.uint8) ^ 0x80) if pre_is_u8 else q_s8.view(np.uint8)
            if fused_lut:
                epi_rec_b = ((layer.n_padded if (LayerFlags.HW_ACCELERATED in flags) else n_pad_w) * 12) if per_ch else 12
                lut_off = layer.epilogue_pkg_off + align_up(epi_rec_b, LITENPU_ALIGN_BYTES)
                lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=lut_off)
                out_u8 = lut_arr[pre_u8]
            else:
                out_u8 = pre_u8
            _write_rows_2d(out_mem, layer.out_arena_off, out_u8.view(out_np_dt), dst_str)

        elif op == OpType.CONV_TRANSPOSE2D:
            if layer.reserved5 & SUBFLAG_DECONV_INTERLEAVE:
                sh = (layer.reserved1 >> 4) & 0xF
                sw = layer.reserved1 & 0xF
                crop_t, crop_l, _, _ = _unpack_pads(layer.pads_packed)
                in_u8 = _read_rows_2d(
                    in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, np.uint8
                ).reshape(layer.in_h, layer.in_w, sh, sw, layer.out_c)
                grid = np.ascontiguousarray(in_u8.transpose(0, 2, 1, 3, 4)).reshape(
                    layer.in_h * sh, layer.in_w * sw, layer.out_c
                )
                out_u8 = np.full((layer.out_h, layer.out_w, layer.out_c), np.uint8(layer.out_zp & 0xFF), dtype=np.uint8)
                vh = min(layer.out_h, max(0, grid.shape[0] - crop_t))
                vw = min(layer.out_w, max(0, grid.shape[1] - crop_l))
                if vh > 0 and vw > 0:
                    out_u8[:vh, :vw, :] = grid[crop_t:crop_t + vh, crop_l:crop_l + vw, :]
                _write_rows_2d(out_mem, layer.out_arena_off, out_u8.view(out_np_dt).reshape(-1, layer.out_c), dst_str)
            else:
                kh, kw, sh, sw = layer.unpack_kernel()
                dh = ((layer.reserved0 >> 4) & 0xF) or 1
                dw = (layer.reserved0 & 0xF) or 1
                pad_t, pad_l, _, _ = _unpack_pads(layer.pads_packed)
                groups = max(1, int(layer.aux_u16))
                c_in_g = layer.in_c // groups
                c_out_g = layer.out_c // groups
                per_ch = (LayerFlags.PER_CHANNEL_REQ in flags)
                fused_lut = (LayerFlags.FUSED_LUT in flags)
                asym_wzp = (LayerFlags.ASYM_WEIGHT_ZP in flags)
                pre_dt = (
                    int(DType.UINT8)
                    if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                    else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
                )
                in_is_u8 = (layer.in_dtype == int(DType.UINT8))
                w_is_u8 = (layer.w_dtype == int(DType.UINT8))
                w_is_4b = layer.w_dtype in (int(DType.INT4), int(DType.UINT4))
                w_is_u4 = (layer.w_dtype == int(DType.UINT4))
                grp_quant = (LayerFlags.GROUP_QUANT in flags)
                group_size = (1 << (int(layer.reserved1) & 0x0F)) if grp_quant else 0
                k_per_oc = kh * kw * c_in_g
                in_u8 = _read_rows_2d(
                    in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, np.uint8
                )
                x_s8 = ((in_u8 ^ 0x80).view(np.int8) if in_is_u8 else in_u8.view(np.int8)).astype(np.int32)
                zx_s8 = _s8_from_byte((layer.in_zp & 0xFF) ^ (0x80 if in_is_u8 else 0))

                eff_b = np.zeros((layer.out_c,), dtype=np.int32)
                mult = np.zeros((layer.out_c,), dtype=np.int32)
                rsh = np.zeros((layer.out_c,), dtype=np.uint8)
                wzp = np.zeros((layer.out_c,), dtype=np.int32)
                for c in range(layer.out_c):
                    idx_e = c if per_ch else 0
                    rec = ChannelEpilogue.unpack(
                        self.epilogue_mv[layer.epilogue_pkg_off + idx_e * 12:layer.epilogue_pkg_off + (idx_e + 1) * 12]
                    )
                    eff_b[c] = rec.effective_bias
                    mult[c] = rec.mult
                    rsh[c] = rec.rshift
                    wzp[c] = rec.w_zp if (asym_wzp and not grp_quant) else 0

                if w_is_4b:
                    nib_bytes = (k_per_oc + 1) // 2
                    if grp_quant:
                        num_grps = (k_per_oc + group_size - 1) // group_size
                        hdr_b = num_grps * 2
                        oc_stride = hdr_b + nib_bytes
                        w_weighted = np.empty((layer.out_c, k_per_oc), dtype=np.int32)
                        for oc in range(layer.out_c):
                            base_oc = layer.weight_pkg_off + oc * oc_stride
                            words = np.frombuffer(
                                self.weights_mv[base_oc:base_oc + hdr_b], dtype="<u2"
                            )
                            gm_oc = (words & 0x03FF).astype(np.int32)
                            raw6 = ((words >> 10) & 0x3F).astype(np.int32)
                            gz_oc = np.where(raw6 >= 32, raw6 - 64, raw6)
                            nibs = unpack_int4_nibbles(
                                self.weights_mv[base_oc + hdr_b:base_oc + oc_stride],
                                count=k_per_oc,
                                is_uint4=w_is_u4,
                            ).astype(np.int32)
                            w_s4 = (nibs - 8) if w_is_u4 else nibs
                            for k_col in range(k_per_oc):
                                g_col = k_col // group_size
                                w_weighted[oc, k_col] = (w_s4[k_col] - gz_oc[g_col]) * gm_oc[g_col]
                        w_diff = w_weighted.reshape(groups, c_out_g, kh, kw, c_in_g)
                    else:
                        packed_rows = np.frombuffer(
                            self.weights_mv,
                            dtype=np.uint8,
                            count=layer.out_c * nib_bytes,
                            offset=layer.weight_pkg_off,
                        ).reshape(layer.out_c, nib_bytes)
                        nibs = unpack_int4_nibbles(packed_rows, count=k_per_oc, is_uint4=w_is_u4).astype(np.int32)
                        w_s4 = (nibs - 8) if w_is_u4 else nibs
                        w_diff = (w_s4 - wzp[:, None]).reshape(groups, c_out_g, kh, kw, c_in_g)
                else:
                    w_u8 = np.frombuffer(
                        self.weights_mv,
                        dtype=np.uint8,
                        count=layer.out_c * k_per_oc,
                        offset=layer.weight_pkg_off,
                    )
                    w_s8 = ((w_u8 ^ 0x80).view(np.int8) if w_is_u8 else w_u8.view(np.int8)).astype(np.int32).reshape(
                        layer.out_c, k_per_oc
                    )
                    w_diff = (w_s8 - wzp[:, None]).reshape(groups, c_out_g, kh, kw, c_in_g)
                acc_full = np.empty((layer.out_h, layer.out_w, groups, c_out_g), dtype=np.int32)
                acc_full[:] = (zx_s8 * w_diff.sum(axis=(2, 3, 4)))[None, None, :, :]
                x_zc = x_s8.reshape(layer.in_h, layer.in_w, groups, c_in_g) - zx_s8

                for kh_i in range(kh):
                    for kw_i in range(kw):
                        for ih in range(layer.in_h):
                            oh = ih * sh + kh_i * dh - pad_t
                            if oh < 0 or oh >= layer.out_h:
                                continue
                            for iw in range(layer.in_w):
                                ow = iw * sw + kw_i * dw - pad_l
                                if ow < 0 or ow >= layer.out_w:
                                    continue
                                acc_full[oh, ow] = (
                                    acc_full[oh, ow] +
                                    np.einsum("gc,goc->go", x_zc[ih, iw], w_diff[:, :, kh_i, kw_i, :], dtype=np.int32)
                                ).astype(np.int32)

                pre_is_u8 = (pre_dt == int(DType.UINT8))
                zp_s8 = _s8_from_byte((layer.out_zp & 0xFF) ^ 0x80) if pre_is_u8 else _s8_from_byte(layer.out_zp)
                cmin_s = (
                    _s8_from_byte(max(0, min(255, int(layer.clamp_min))) ^ 0x80)
                    if pre_is_u8 else max(-128, min(127, int(layer.clamp_min)))
                )
                cmax_s = (
                    _s8_from_byte(max(0, min(255, int(layer.clamp_max))) ^ 0x80)
                    if pre_is_u8 else max(-128, min(127, int(layer.clamp_max)))
                )
                q_s8 = requantize_int32(
                    acc_full.reshape(-1, layer.out_c), eff_b[None, :], mult[None, :], rsh[None, :],
                    zp_out=zp_s8, clamp_min=cmin_s, clamp_max=cmax_s, out_dtype=np.int8,
                )
                pre_u8 = (q_s8.view(np.uint8) ^ 0x80) if pre_is_u8 else q_s8.view(np.uint8)
                if fused_lut:
                    epi_rec_b = (layer.out_c * 12) if per_ch else 12
                    lut_off = layer.epilogue_pkg_off + align_up(epi_rec_b, LITENPU_ALIGN_BYTES)
                    lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=lut_off)
                    out_u8 = lut_arr[pre_u8]
                else:
                    out_u8 = pre_u8
                _write_rows_2d(out_mem, layer.out_arena_off, out_u8.view(out_np_dt), dst_str)

        elif op in (OpType.MAXPOOL2D, OpType.GLOBAL_MAXPOOL2D):
            fused_lut = (LayerFlags.FUSED_LUT in flags)
            pre_dt = (
                int(DType.UINT8)
                if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
            )
            pre_np_dt = _np_dt(pre_dt)
            in_np_dt = _np_dt(layer.in_dtype)
            x = _read_rows_2d(
                in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, in_np_dt
            ).reshape(layer.in_h, layer.in_w, layer.in_c)

            if op == OpType.GLOBAL_MAXPOOL2D:
                out = x.reshape(layer.in_h * layer.in_w, layer.in_c).max(axis=0).reshape(1, 1, layer.out_c)
            else:
                kh, kw, sh, sw = layer.unpack_kernel()
                dh = ((layer.reserved0 >> 4) & 0xF) or 1
                dw = (layer.reserved0 & 0xF) or 1
                pad_t, pad_l, pad_b, pad_r = _unpack_pads(layer.pads_packed)
                qmin_cast = np.uint8(0) if layer.in_dtype == int(DType.UINT8) else np.int8(-128)
                x_pad = (
                    np.pad(x, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=qmin_cast)
                    if (pad_t or pad_l or pad_b or pad_r) else x
                )
                out = np.empty((layer.out_h, layer.out_w, layer.out_c), dtype=in_np_dt)
                for oh in range(layer.out_h):
                    hs = oh * sh
                    for ow in range(layer.out_w):
                        ws = ow * sw
                        out[oh, ow] = x_pad[hs:hs + kh * dh:dh, ws:ws + kw * dw:dw, :].max(axis=(0, 1))

            pre_zp_val = (layer.out_zp & 0xFF) if pre_dt == int(DType.UINT8) else _s8_from_byte(layer.out_zp)
            req_flag = int(layer.reserved1) & 0x0F
            has_epi = (
                req_flag != 0 or
                (layer.reserved0 == 1 and req_flag == 0) or
                layer.in_zp_val != pre_zp_val or
                layer.in_dtype != pre_dt
            )
            if has_epi:
                rec = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + 12])
                if rec.mult != 0:
                    out_q = requantize_int32(
                        out.astype(np.int32),
                        np.int32(rec.effective_bias),
                        np.int32(rec.mult),
                        np.uint8(rec.rshift),
                        zp_out    = pre_zp_val,
                        clamp_min = layer.clamp_min,
                        clamp_max = layer.clamp_max,
                        out_dtype = pre_np_dt,
                    )
                else:
                    out_q = np.clip(out.astype(np.int32), layer.clamp_min, layer.clamp_max).astype(pre_np_dt)
            else:
                out_q = np.clip(out.astype(np.int32), layer.clamp_min, layer.clamp_max).astype(pre_np_dt)

            if fused_lut:
                epi_rec_b = 12 if (req_flag != 0 or (layer.reserved0 == 1 and req_flag == 0)) else 0
                lut_off = layer.epilogue_pkg_off + align_up(epi_rec_b, LITENPU_ALIGN_BYTES)
                lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=lut_off)
                out_q = lut_arr[out_q.view(np.uint8)].view(out_np_dt)
            _write_rows_2d(out_mem, layer.out_arena_off, out_q.reshape(-1, layer.out_c), dst_str)

        elif op in (OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D):
            if op == OpType.GLOBAL_AVGPOOL2D:
                kh, kw, sh, sw = layer.in_h, layer.in_w, 1, 1
                pad_t, pad_l, pad_b, pad_r = 0, 0, 0, 0
            else:
                kh, kw, sh, sw = layer.unpack_kernel()
                pad_t, pad_l, pad_b, pad_r = _unpack_pads(layer.pads_packed)

            fused_lut = (LayerFlags.FUSED_LUT in flags)
            pre_dt = (
                int(DType.UINT8)
                if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
            )
            pre_np_dt = _np_dt(pre_dt)
            pre_zp_val = (layer.out_zp & 0xFF) if pre_dt == int(DType.UINT8) else _s8_from_byte(layer.out_zp)

            in_np_dt = _np_dt(layer.in_dtype)
            x = _read_rows_2d(
                in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, in_np_dt
            ).reshape(layer.in_h, layer.in_w, layer.in_c)
            rec = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + 12])
            denom = kh * kw
            excl_pad = bool(layer.reserved5 & SUBFLAG_POOL_EXCLUDE_PAD)

            if not excl_pad or (pad_t, pad_l, pad_b, pad_r) == (0, 0, 0, 0):
                zp_cast = np.uint8(layer.in_zp & 0xFF).view(in_np_dt)
                x_pad = (
                    np.pad(x, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=zp_cast)
                    if (pad_t or pad_l or pad_b or pad_r) else x
                )
                sums = np.empty((layer.out_h, layer.out_w, layer.out_c), dtype=np.int32)
                for oh in range(layer.out_h):
                    hs = oh * sh
                    for ow in range(layer.out_w):
                        ws = ow * sw
                        sums[oh, ow] = x_pad[hs:hs + kh, ws:ws + kw, :].astype(np.int32).sum(axis=(0, 1))
                out_q = requantize_int32(
                    sums,
                    np.int32(rec.effective_bias),
                    np.int32(rec.mult),
                    np.uint8(rec.rshift),
                    zp_out    = pre_zp_val,
                    clamp_min = layer.clamp_min,
                    clamp_max = layer.clamp_max,
                    out_dtype = pre_np_dt,
                )
            else:
                out_q = np.empty((layer.out_h, layer.out_w, layer.out_c), dtype=pre_np_dt)
                for oh in range(layer.out_h):
                    ih0 = max(0, oh * sh - pad_t)
                    ih1 = min(layer.in_h, oh * sh - pad_t + kh)
                    for ow in range(layer.out_w):
                        iw0 = max(0, ow * sw - pad_l)
                        iw1 = min(layer.in_w, ow * sw - pad_l + kw)
                        vcnt = max(1, (ih1 - ih0) * (iw1 - iw0))
                        s_val = x[ih0:ih1, iw0:iw1, :].astype(np.int32).sum(axis=(0, 1))
                        if vcnt == denom:
                            adj = s_val
                        else:
                            diff = s_val - vcnt * layer.in_zp_val
                            num_sc = diff.astype(np.int64) * np.int64(denom)
                            adj_diff = np.where(
                                num_sc >= 0,
                                (num_sc + (vcnt // 2)) // vcnt,
                                -((-num_sc + (vcnt // 2)) // vcnt),
                            ).astype(np.int32)
                            adj = adj_diff - int(rec.effective_bias)
                        out_q[oh, ow] = requantize_int32(
                            adj, np.int32(rec.effective_bias), np.int32(rec.mult), np.uint8(rec.rshift),
                            zp_out=pre_zp_val, clamp_min=layer.clamp_min, clamp_max=layer.clamp_max,
                            out_dtype=pre_np_dt,
                        )
            if fused_lut:
                lut_off = layer.epilogue_pkg_off + LITENPU_ALIGN_BYTES
                lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=lut_off)
                out_q = lut_arr[out_q.view(np.uint8)].view(out_np_dt)
            _write_rows_2d(out_mem, layer.out_arena_off, out_q.reshape(-1, layer.out_c), dst_str)

        elif op == OpType.FLATTEN_RESHAPE:
            if (
                LayerFlags.IN_PLACE_ALIAS in flags and
                layer.in_arena_off == layer.out_arena_off and
                layer.in_onchip == layer.out_onchip
            ):
                return
            elem_b = 4 if int(layer.in_dtype) == int(DType.INT32) else 1
            nbytes = layer.out_h * layer.out_w * layer.out_c * elem_b
            _write_blob(out_mem, layer.out_arena_off, _read_blob(in_mem, layer.in_arena_off, nbytes))

        elif op == OpType.ELEMWISE_ADD:
            m_rows = layer.out_h * layer.out_w
            bcast = (LayerFlags.BROADCAST_IN2 in flags)
            fused_lut = (LayerFlags.FUSED_LUT in flags)
            in1_u8 = (layer.in_dtype == int(DType.UINT8))
            in2_u8 = bool(layer.reserved5 & SUBFLAG_IN2_UINT8) or (layer.w_dtype == int(DType.UINT8))
            pre_u8 = (
                bool(layer.reserved5 & SUBFLAG_PRE_LUT_UINT8)
                if fused_lut else (layer.out_dtype_code == int(DType.UINT8))
            )

            x1_u8 = _read_rows_2d(in_mem, layer.in_arena_off, m_rows, layer.out_c, s1_str, np.uint8)
            x2_u8 = _read_rows_2d(in2_mem, layer.in2_arena_off, 1 if bcast else m_rows, layer.out_c, s2_str, np.uint8)
            s1_s8 = ((x1_u8 ^ 0x80).view(np.int8) if in1_u8 else x1_u8.view(np.int8)).astype(np.int64)
            s2_s8 = ((x2_u8 ^ 0x80).view(np.int8) if in2_u8 else x2_u8.view(np.int8)).astype(np.int64)

            rec0 = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + 12])
            rec1 = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off + 12:layer.epilogue_pkg_off + 24])
            d1 = s1_s8 + np.int64(rec0.effective_bias)
            d2 = s2_s8 + np.int64(rec1.effective_bias)
            r1, r2 = int(rec0.rshift), int(rec1.rshift)
            sh1 = (d1 * np.int64(rec0.mult) + (np.int64(1) << (r1 - 1) if r1 > 0 else 0)) >> r1 if r1 <= 62 else np.zeros_like(d1)
            sh2 = (d2 * np.int64(rec1.mult) + (np.int64(1) << (r2 - 1) if r2 > 0 else 0)) >> r2 if r2 <= 62 else np.zeros_like(d2)

            zp_raw = (layer.out_zp & 0xFF) ^ (0x80 if pre_u8 else 0)
            zp_s = zp_raw - 256 if zp_raw >= 128 else zp_raw
            cmin_s = (int(layer.clamp_min) - 128) if pre_u8 else int(layer.clamp_min)
            cmax_s = (int(layer.clamp_max) - 128) if pre_u8 else int(layer.clamp_max)

            y_s = np.clip(sh1 + sh2 + np.int64(zp_s), cmin_s, cmax_s).astype(np.int8)
            pre_b = (y_s.view(np.uint8) ^ 0x80) if pre_u8 else y_s.view(np.uint8)
            if fused_lut:
                lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=layer.epilogue_pkg_off + 64)
                out_b = lut_arr[pre_b]
            else:
                out_b = pre_b
            _write_rows_2d(out_mem, layer.out_arena_off, out_b, dst_str)

        elif op == OpType.ELEMWISE_MUL:
            m_rows = layer.out_h * layer.out_w
            bcast = (LayerFlags.BROADCAST_IN2 in flags)
            fused_lut = (LayerFlags.FUSED_LUT in flags)
            in1_dt = _np_dt(layer.in_dtype)
            in2_u8 = bool(layer.reserved5 & SUBFLAG_IN2_UINT8) or (layer.w_dtype == int(DType.UINT8))
            in2_dt = np.dtype(np.uint8 if in2_u8 else np.int8)
            pre_u8 = (
                bool(layer.reserved5 & SUBFLAG_PRE_LUT_UINT8)
                if fused_lut else (layer.out_dtype_code == int(DType.UINT8))
            )

            x1 = _read_rows_2d(in_mem, layer.in_arena_off, m_rows, layer.out_c, s1_str, in1_dt).astype(np.int32)
            x2 = _read_rows_2d(in2_mem, layer.in2_arena_off, 1 if bcast else m_rows, layer.out_c, s2_str, in2_dt).astype(np.int32)
            zp1 = layer.in_zp_val
            zp2 = (layer.reserved2 & 0xFF) if in2_u8 else (
                (layer.reserved2 & 0xFF) - 256 if (layer.reserved2 & 0xFF) >= 128 else (layer.reserved2 & 0xFF)
            )
            prod = (x1 - zp1) * (x2 - zp2)

            rec0 = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + 12])
            zp_raw = (layer.out_zp & 0xFF) ^ (0x80 if pre_u8 else 0)
            zp_s = zp_raw - 256 if zp_raw >= 128 else zp_raw
            cmin_s = (int(layer.clamp_min) - 128) if pre_u8 else int(layer.clamp_min)
            cmax_s = (int(layer.clamp_max) - 128) if pre_u8 else int(layer.clamp_max)

            q_s8 = requantize_int32(
                prod, np.int32(rec0.effective_bias), np.int32(rec0.mult), np.uint8(rec0.rshift),
                zp_out=zp_s, clamp_min=cmin_s, clamp_max=cmax_s, out_dtype=np.int8,
            )
            pre_b = (q_s8.view(np.uint8) ^ 0x80) if pre_u8 else q_s8.view(np.uint8)
            if fused_lut:
                lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=layer.epilogue_pkg_off + 64)
                out_b = lut_arr[pre_b]
            else:
                out_b = pre_b
            _write_rows_2d(out_mem, layer.out_arena_off, out_b, dst_str)

        elif op == OpType.LUT_ACT:
            m_rows = layer.out_h * layer.out_w
            x_u8 = _read_rows_2d(in_mem, layer.in_arena_off, m_rows, layer.out_c, s1_str, np.uint8)
            lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=layer.epilogue_pkg_off)
            _write_rows_2d(out_mem, layer.out_arena_off, lut_arr[x_u8], dst_str)

        elif op == OpType.CONCAT:
            in_rows = layer.in_h * layer.in_w
            x_u8 = _read_rows_2d(in_mem, layer.in_arena_off, in_rows, layer.in_c, s1_str, np.uint8)
            if LayerFlags.FUSED_LUT in flags:
                lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=layer.epilogue_pkg_off)
                x_u8 = lut_arr[x_u8]
            offset = layer.aux_u16

            if layer.reserved5 & SUBFLAG_AXIS_H:
                row_off = offset * layer.out_w
                _write_rows_2d(out_mem, layer.out_arena_off + row_off * dst_str, x_u8, dst_str)
            elif layer.reserved5 & SUBFLAG_AXIS_W:
                x_3d = x_u8.reshape(layer.in_h, layer.in_w, layer.in_c)
                for h in range(layer.in_h):
                    for w in range(layer.in_w):
                        doff = layer.out_arena_off + (h * layer.out_w + offset + w) * dst_str
                        _write_blob(out_mem, doff, x_3d[h, w].tobytes())
            else:
                m_rows = layer.out_h * layer.out_w
                for m in range(m_rows):
                    doff = layer.out_arena_off + m * dst_str + offset
                    _write_blob(out_mem, doff, x_u8[m].tobytes())

        elif op == OpType.SLICE:
            in_rows = layer.in_h * layer.in_w
            x_3d = _read_rows_2d(in_mem, layer.in_arena_off, in_rows, layer.in_c, s1_str, np.uint8).reshape(
                layer.in_h, layer.in_w, layer.in_c
            )
            h0 = ((layer.pads_packed >> 24) & 0xFF) | (((layer.pads_packed >> 8) & 0xFF) << 8)
            w0 = ((layer.pads_packed >> 16) & 0xFF) | ((layer.pads_packed & 0xFF) << 8)
            c0 = layer.aux_u16
            hs = ((layer.kernel_packed >> 12) & 0xF) or 1
            ws = ((layer.kernel_packed >> 8) & 0xF) or 1
            cs = ((layer.kernel_packed >> 4) & 0xF) or 1
            sliced = np.ascontiguousarray(
                x_3d[h0:h0 + layer.out_h * hs:hs, w0:w0 + layer.out_w * ws:ws, c0:c0 + layer.out_c * cs:cs]
            )
            _write_rows_2d(out_mem, layer.out_arena_off, sliced.reshape(-1, layer.out_c), dst_str)

        elif op == OpType.PAD:
            pt, pl, pb, pr = _unpack_pads(layer.pads_packed)
            pc0 = layer.aux_u16
            pc1 = layer.out_c - pc0 - layer.in_c
            in_rows = layer.in_h * layer.in_w
            x_3d = _read_rows_2d(in_mem, layer.in_arena_off, in_rows, layer.in_c, s1_str, np.uint8).reshape(
                layer.in_h, layer.in_w, layer.in_c
            )
            pad_mode = int(layer.reserved0) & 0xFF
            if pad_mode == PAD_MODE_EDGE:
                padded = np.pad(x_3d, ((pt, pb), (pl, pr), (0, 0)), mode="edge")
                if pc0 or pc1:
                    padded = np.pad(padded, ((0, 0), (0, 0), (pc0, pc1)), mode="constant", constant_values=np.uint8(layer.reserved2 & 0xFF))
            elif pad_mode == PAD_MODE_REFLECT:
                padded = np.pad(x_3d, ((pt, pb), (pl, pr), (0, 0)), mode="reflect")
                if pc0 or pc1:
                    padded = np.pad(padded, ((0, 0), (0, 0), (pc0, pc1)), mode="constant", constant_values=np.uint8(layer.reserved2 & 0xFF))
            else:
                padded = np.pad(
                    x_3d,
                    ((pt, pb), (pl, pr), (pc0, pc1)),
                    mode="constant",
                    constant_values=np.uint8(layer.reserved2 & 0xFF),
                )
            _write_rows_2d(out_mem, layer.out_arena_off, padded.reshape(-1, layer.out_c), dst_str)

        elif op == OpType.RESIZE_NEAREST:
            sh = ((layer.reserved1 >> 4) & 0xF) or (layer.out_h // layer.in_h)
            sw = (layer.reserved1 & 0xF) or (layer.out_w // layer.in_w)
            in_rows = layer.in_h * layer.in_w
            x_3d = _read_rows_2d(in_mem, layer.in_arena_off, in_rows, layer.in_c, s1_str, np.uint8).reshape(
                layer.in_h, layer.in_w, layer.in_c
            )
            resized = np.ascontiguousarray(np.repeat(np.repeat(x_3d, sh, axis=0), sw, axis=1))
            _write_rows_2d(out_mem, layer.out_arena_off, resized.reshape(-1, layer.out_c), dst_str)

        elif op == OpType.RESIZE_BILINEAR:
            in_np_dt = _np_dt(layer.in_dtype)
            x_3d = _read_rows_2d(in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, in_np_dt).reshape(
                layer.in_h, layer.in_w, layer.in_c
            )
            needs_req = (int(layer.reserved1) & 0x0F) != 0
            if needs_req:
                rec = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + 12])
                mult_i32, rsh_u8, eff_in_zp = int(rec.mult), int(rec.rshift), -int(rec.effective_bias)
            else:
                mult_i32, rsh_u8, eff_in_zp = 0, 0, int(layer.in_zp_val)
            out_q = eval_resize_bilinear_q16(
                x_3d,
                out_h       = layer.out_h,
                out_w       = layer.out_w,
                resize_mode = int(layer.reserved0) & 0xFF,
                in_zp       = eff_in_zp,
                out_zp      = layer.out_zp_val,
                clamp_min   = layer.clamp_min,
                clamp_max   = layer.clamp_max,
                out_dtype   = out_np_dt,
                requant     = needs_req,
                mult_i32    = mult_i32,
                rshift_u8   = rsh_u8,
            )
            _write_rows_2d(out_mem, layer.out_arena_off, out_q.reshape(-1, layer.out_c), dst_str)

        elif op == OpType.DEPTH_TO_SPACE:
            x_3d = _read_rows_2d(
                in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, out_np_dt
            ).reshape(layer.in_h, layer.in_w, layer.in_c)
            bs = int(layer.aux_u16) if int(layer.aux_u16) > 0 else int(layer.reserved1)
            d2s_flags = int(layer.reserved0) & 0xFF
            out_q = eval_depth_to_space(
                x_3d,
                blocksize = bs,
                is_crd    = bool(d2s_flags & D2S_FLAG_CRD),
                is_s2d    = bool(d2s_flags & D2S_FLAG_S2D),
            )
            _write_rows_2d(out_mem, layer.out_arena_off, out_q.reshape(-1, layer.out_c), dst_str)

        elif op == OpType.GATHER:
            m_rows     = int(layer.out_h) * int(layer.out_w)
            out_c      = int(layer.out_c)
            vocab_rows = int(layer.pads_packed)
            eff_cfg    = self._effective_hw_config()
            dma_bytes  = eff_cfg.dma_bus_width // 8

            if layer.reserved0 & GATHER_R0_WEIGHT_TABLE:
                t_str   = int(layer.k_padded) if int(layer.k_padded) > 0 else out_c
                idx_raw = _read_blob(in_mem, layer.in_arena_off, m_rows * 4)
                idx_vec = np.frombuffer(idx_raw, dtype="<i4", count=m_rows).astype(np.int64)
                if np.any(idx_vec < 0) or (vocab_rows > 0 and np.any(idx_vec >= vocab_rows)):
                    raise ValueError(f"GATHER index out of bounds [0, {vocab_rows}).")
                gathered = np.empty((m_rows, out_c), dtype=np.uint8)
                for r, ix in enumerate(idx_vec):
                    woff = layer.weight_pkg_off + int(ix) * t_str
                    gathered[r] = np.frombuffer(self.weights_mv, dtype=np.uint8, count=out_c, offset=woff)
            elif layer.reserved0 & GATHER_R0_CONST_INDICES:
                v_lim   = vocab_rows if vocab_rows > 0 else (int(layer.in_h) * int(layer.in_w))
                tbl_2d  = _read_rows_2d(in_mem, layer.in_arena_off, v_lim, out_c, s1_str, np.uint8)
                idx_vec = np.frombuffer(
                    self.weights_mv, dtype="<i4", count=m_rows, offset=layer.weight_pkg_off
                ).astype(np.int64)
                if np.any(idx_vec < 0) or (vocab_rows > 0 and np.any(idx_vec >= vocab_rows)):
                    raise ValueError(f"GATHER index out of bounds [0, {vocab_rows}).")
                gathered = np.ascontiguousarray(tbl_2d[idx_vec])
            else:
                v_lim   = vocab_rows if vocab_rows > 0 else (int(layer.in_h) * int(layer.in_w))
                tbl_2d  = _read_rows_2d(in_mem, layer.in_arena_off, v_lim, out_c, s1_str, np.uint8)
                idx_raw = _read_blob(in2_mem, layer.in2_arena_off, m_rows * 4)
                idx_vec = np.frombuffer(idx_raw, dtype="<i4", count=m_rows).astype(np.int64)
                if np.any(idx_vec < 0) or (vocab_rows > 0 and np.any(idx_vec >= vocab_rows)):
                    raise ValueError(f"GATHER index out of bounds [0, {vocab_rows}).")
                gathered = np.ascontiguousarray(tbl_2d[idx_vec])

            if ((LayerFlags.STRIDED_OUT in flags) or (LayerFlags.PAD64_OUT in flags)) and dst_str > out_c:
                padded_out = np.full((m_rows, dst_str), layer.out_zp & 0xFF, dtype=np.uint8)
                padded_out[:, :out_c] = gathered
                _write_blob(out_mem, layer.out_arena_off, padded_out.tobytes())
            else:
                _write_rows_2d(out_mem, layer.out_arena_off, gathered, dst_str)

            if LayerFlags.HW_ACCELERATED in flags:
                row_b = align_up(out_c, dma_bytes)
                self.last_hw_cycles += (m_rows * row_b) // dma_bytes + align_up(m_rows * 4, dma_bytes) // dma_bytes

        elif op == OpType.BATCHED_MATMUL:
            aux_b = int(layer.aux_u16)
            batch = aux_b if aux_b > 0 else 1
            m_per = (
                int(layer.in_w)
                if (batch > 1 and layer.in_h == batch and layer.out_h == batch)
                else (int(layer.out_h) * int(layer.out_w))
            )
            tot_m = batch * m_per
            k_cols = int(layer.in_c)
            n_cols = int(layer.out_c)
            k_padded = int(layer.k_padded)
            n_padded = int(layer.n_padded)
            trans_b = (LayerFlags.TRANSPOSE_B in flags)
            bcast_b = (LayerFlags.BROADCAST_IN2 in flags)
            per_ch = (LayerFlags.PER_CHANNEL_REQ in flags)
            fused_lut = (LayerFlags.FUSED_LUT in flags)
            hw_accel = (LayerFlags.HW_ACCELERATED in flags)

            in1_is_u8 = (layer.in_dtype == int(DType.UINT8))
            in2_is_u8 = bool(layer.reserved5 & SUBFLAG_IN2_UINT8) or (layer.w_dtype == int(DType.UINT8))
            pre_dt = (
                int(DType.UINT8)
                if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
            )
            pre_is_u8 = (pre_dt == int(DType.UINT8))

            b_cols = k_cols if trans_b else n_cols
            b_rows = n_cols if trans_b else k_cols
            kv_rep = max(1, int(layer.kernel_packed))
            b_batches = 1 if bcast_b else max(1, batch // kv_rep)

            a_u8 = _read_rows_2d(in_mem, layer.in_arena_off, tot_m, k_cols, s1_str, np.uint8).reshape(batch, m_per, k_cols)
            b_u8 = _read_rows_2d(in2_mem, layer.in2_arena_off, b_batches * b_rows, b_cols, s2_str, np.uint8).reshape(
                b_batches, b_rows, b_cols
            )

            zpa_raw = layer.in_zp & 0xFF
            zpb_raw = layer.reserved2 & 0xFF
            za_s8 = _s8_from_byte(zpa_raw ^ (0x80 if in1_is_u8 else 0))
            zb_s8 = _s8_from_byte(zpb_raw ^ (0x80 if in2_is_u8 else 0))

            zp_s8 = _s8_from_byte((layer.out_zp & 0xFF) ^ 0x80) if pre_is_u8 else _s8_from_byte(layer.out_zp)
            if pre_is_u8:
                cmin_s = _s8_from_byte(max(0, min(255, int(layer.clamp_min))) ^ 0x80)
                cmax_s = _s8_from_byte(max(0, min(255, int(layer.clamp_max))) ^ 0x80)
            else:
                cmin_s = max(-128, min(127, int(layer.clamp_min)))
                cmax_s = max(-128, min(127, int(layer.clamp_max)))

            n_epi = (n_padded if hw_accel else n_cols) if per_ch else 1
            eff_b = np.zeros((n_epi,), dtype=np.int32)
            mult = np.zeros((n_epi,), dtype=np.int32)
            rsh = np.zeros((n_epi,), dtype=np.uint8)
            for c in range(n_epi):
                rec = ChannelEpilogue.unpack(
                    self.epilogue_mv[layer.epilogue_pkg_off + c * 12:layer.epilogue_pkg_off + (c + 1) * 12]
                )
                eff_b[c] = rec.effective_bias
                mult[c] = rec.mult
                rsh[c] = rec.rshift

            lut_arr = None
            if fused_lut:
                epi_rec_b = ((n_padded if hw_accel else n_cols) * 12) if per_ch else 12
                lut_off = layer.epilogue_pkg_off + align_up(epi_rec_b, LITENPU_ALIGN_BYTES)
                lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=lut_off)

            if hw_accel:
                # Pad A to `[batch, m_per, k_padded]` with `za_s8` and B to `[b_batches, k_padded, n_padded]` with `zb_s8`,
                # matching `TileEngine` `BMM_DYN` (`acc_val = a_s8 @ b_s8 - zb_s8 * row_sum_x - za_s8 * col_sum_b`).
                a_pad_s8 = np.full((batch, m_per, k_padded), za_s8, dtype=np.int8)
                a_pad_s8[:, :, :k_cols] = (a_u8 ^ 0x80).view(np.int8) if in1_is_u8 else a_u8.view(np.int8)

                b_pad_s8 = np.full((b_batches, k_padded, n_padded), zb_s8, dtype=np.int8)
                b_in_s8 = (b_u8 ^ 0x80).view(np.int8) if in2_is_u8 else b_u8.view(np.int8)
                b_kn_s8 = np.swapaxes(b_in_s8, -1, -2) if trans_b else b_in_s8
                b_pad_s8[:, :k_cols, :n_cols] = b_kn_s8
                if not bcast_b and kv_rep > 1:
                    b_pad_s8 = np.repeat(b_pad_s8, kv_rep, axis=0)

                a_i64 = a_pad_s8.astype(np.int64)
                b_i64 = b_pad_s8.astype(np.int64)
                raw_mac = np.matmul(a_i64, b_i64)
                rsum_a = a_i64.sum(axis=-1, keepdims=True)
                csum_b = b_i64.sum(axis=-2, keepdims=True)
                acc_hw = ((raw_mac - np.int64(zb_s8) * rsum_a - np.int64(za_s8) * csum_b) & 0xFFFFFFFF).astype(
                    np.uint32
                ).view(np.int32).reshape(tot_m, n_padded)

                q_s8 = requantize_int32(
                    acc_hw,
                    eff_b[None, :],
                    mult[None, :],
                    rsh[None, :],
                    zp_out    = zp_s8,
                    clamp_min = cmin_s,
                    clamp_max = cmax_s,
                    out_dtype = np.int8,
                )
                pre_b = (q_s8.view(np.uint8) ^ 0x80) if pre_is_u8 else q_s8.view(np.uint8)
                out_hw_u8 = lut_arr[pre_b] if lut_arr is not None else pre_b

                if LayerFlags.PAD64_OUT in flags:
                    _write_rows_2d(out_mem, layer.out_arena_off, out_hw_u8, dst_str)
                else:
                    _write_blob(out_mem, layer.out_arena_off, out_hw_u8.tobytes())
                    if (LayerFlags.STRIDED_OUT not in flags) and n_padded > n_cols and tot_m > 1:
                        compacted = np.ascontiguousarray(out_hw_u8[:, :n_cols])
                        _write_blob(out_mem, layer.out_arena_off, compacted.tobytes())
            else:
                zp1_v = int(zpa_raw) if in1_is_u8 else _s8_from_byte(zpa_raw)
                zp2_v = int(zpb_raw) if in2_is_u8 else _s8_from_byte(zpb_raw)
                a_i32 = (a_u8.astype(np.int32) if in1_is_u8 else a_u8.view(np.int8).astype(np.int32)) - zp1_v
                b_raw_i32 = (b_u8.astype(np.int32) if in2_is_u8 else b_u8.view(np.int8).astype(np.int32)) - zp2_v
                b_i32 = np.swapaxes(b_raw_i32, -1, -2) if trans_b else b_raw_i32
                if not bcast_b and kv_rep > 1:
                    b_i32 = np.repeat(b_i32, kv_rep, axis=0)
                dots = np.matmul(a_i32, b_i32).astype(np.int32).reshape(tot_m, n_cols)

                zp_u32 = (int(k_padded) * za_s8 * zb_s8) & 0xFFFFFFFF
                zp_bias = zp_u32 - (1 << 32) if zp_u32 >= (1 << 31) else zp_u32
                acc_cpu = ((dots.astype(np.int64) - np.int64(zp_bias)) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
                q_s8 = requantize_int32(
                    acc_cpu,
                    eff_b[None, :],
                    mult[None, :],
                    rsh[None, :],
                    zp_out    = zp_s8,
                    clamp_min = cmin_s,
                    clamp_max = cmax_s,
                    out_dtype = np.int8,
                )
                pre_b = (q_s8.view(np.uint8) ^ 0x80) if pre_is_u8 else q_s8.view(np.uint8)
                out_u8 = lut_arr[pre_b] if lut_arr is not None else pre_b
                if ((LayerFlags.STRIDED_OUT in flags) or (LayerFlags.PAD64_OUT in flags)) and dst_str > n_cols:
                    tail_b = int(lut_arr[layer.out_zp & 0xFF]) if lut_arr is not None else (layer.out_zp & 0xFF)
                    padded_out = np.full((tot_m, dst_str), tail_b, dtype=np.uint8)
                    padded_out[:, :n_cols] = out_u8
                    _write_blob(out_mem, layer.out_arena_off, padded_out.tobytes())
                else:
                    _write_rows_2d(out_mem, layer.out_arena_off, out_u8, dst_str)

        elif op == OpType.TRANSPOSE_2D:
            subop = int(layer.reserved0)
            fill_b = layer.in_zp & 0xFF
            if subop == TRANSPOSE_SUBOP_MAT2D:
                m_rows = int(layer.out_c)
                n_cols = int(layer.in_c)
                aux_b = int(layer.aux_u16)
                in_tot = int(layer.in_h) * int(layer.in_w)
                batch = aux_b if aux_b > 1 else (in_tot // m_rows if m_rows > 0 and in_tot >= m_rows else 1)

                x_3d = _read_rows_2d(in_mem, layer.in_arena_off, batch * m_rows, n_cols, s1_str, np.uint8).reshape(
                    batch, m_rows, n_cols
                )
                y_2d = np.ascontiguousarray(x_3d.transpose(0, 2, 1)).reshape(batch * n_cols, m_rows)
                tot_out_rows = batch * n_cols

                out_any_str = (LayerFlags.STRIDED_OUT in flags) or (LayerFlags.PAD64_OUT in flags)
                if LayerFlags.HW_ACCELERATED in flags:
                    tm = self.tile_m
                    dma_bytes = (self.hw_config.dma_bus_width // 8) if self.hw_config is not None else 16
                    m_pad_tm = align_up(m_rows, tm)
                    hw_out_str = (
                        dst_str
                        if (out_any_str and dst_str >= m_pad_tm and (dst_str % dma_bytes) == 0)
                        else m_pad_tm
                    )
                    hw_mat = np.full((tot_out_rows, m_pad_tm), fill_b, dtype=np.uint8)
                    hw_mat[:, :m_rows] = y_2d
                    _write_rows_2d(out_mem, layer.out_arena_off, hw_mat, hw_out_str)
                    if (not out_any_str) and hw_out_str > m_rows and tot_out_rows > 1:
                        _write_blob(out_mem, layer.out_arena_off, y_2d.tobytes())
                elif out_any_str and dst_str > m_rows:
                    padded_out = np.full((tot_out_rows, dst_str), fill_b, dtype=np.uint8)
                    padded_out[:, :m_rows] = y_2d
                    _write_blob(out_mem, layer.out_arena_off, padded_out.tobytes())
                else:
                    _write_rows_2d(out_mem, layer.out_arena_off, y_2d, dst_str)

            elif subop == TRANSPOSE_SUBOP_SWAP_MID:
                ch = int(layer.in_c)
                d1 = int(layer.out_w)
                d2 = int(layer.in_w)
                aux_b = int(layer.aux_u16)
                batch = (aux_b if aux_b > 0 else 1) if (layer.in_h == d1 and layer.out_h == d2) else (layer.in_h // d1)

                if LayerFlags.HW_ACCELERATED in flags:
                    dma_bytes = (self.hw_config.dma_bus_width // 8) if self.hw_config is not None else 16
                    row_bytes = align_up(ch, dma_bytes)
                    x_4d = _read_rows_2d(in_mem, layer.in_arena_off, batch * d1 * d2, row_bytes, s1_str, np.uint8).reshape(
                        batch, d1, d2, row_bytes
                    )
                    y_2d = np.ascontiguousarray(x_4d.transpose(0, 2, 1, 3)).reshape(batch * d2 * d1, row_bytes)
                    _write_rows_2d(out_mem, layer.out_arena_off, y_2d, dst_str)
                else:
                    x_4d = _read_rows_2d(in_mem, layer.in_arena_off, batch * d1 * d2, ch, s1_str, np.uint8).reshape(
                        batch, d1, d2, ch
                    )
                    y_2d = np.ascontiguousarray(x_4d.transpose(0, 2, 1, 3)).reshape(batch * d2 * d1, ch)
                    if ((LayerFlags.STRIDED_OUT in flags) or (LayerFlags.PAD64_OUT in flags)) and dst_str > ch:
                        padded_out = np.full((batch * d2 * d1, dst_str), fill_b, dtype=np.uint8)
                        padded_out[:, :ch] = y_2d
                        _write_blob(out_mem, layer.out_arena_off, padded_out.tobytes())
                    else:
                        _write_rows_2d(out_mem, layer.out_arena_off, y_2d, dst_str)
            else:
                raise ValueError(f"Unsupported TRANSPOSE_2D subop={subop}.")

        elif op in (OpType.LAYERNORM, OpType.RMSNORM):
            is_rms = (op == OpType.RMSNORM)
            base_m = int(layer.out_h) * int(layer.out_w)
            batch = int(layer.aux_u16) if (int(layer.aux_u16) > 1 and int(layer.m_padded) != base_m) else 1
            m_rows = base_m * batch
            ch = int(layer.in_c)
            per_ch = (LayerFlags.PER_CHANNEL_REQ in flags)
            fused_lut = (LayerFlags.FUSED_LUT in flags)
            pre_dt = (
                int(DType.UINT8)
                if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
            )
            pre_np_dt = _np_dt(pre_dt)
            pre_zp_val = (layer.out_zp & 0xFF) if pre_dt == int(DType.UINT8) else _s8_from_byte(layer.out_zp)

            in_np_dt = _np_dt(layer.in_dtype)
            x_2d = _read_rows_2d(in_mem, layer.in_arena_off, m_rows, ch, s1_str, in_np_dt)

            hdr_rec = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + 12])
            raw_eps = int(hdr_rec.effective_bias) & 0xFFFFFFFF
            eps_q16 = 1 if raw_eps == 0 else raw_eps

            n_aff = ch if per_ch else 1
            gamma_q16 = np.zeros((n_aff,), dtype=np.int32)
            beta_q16 = np.zeros((n_aff,), dtype=np.int32)
            for c in range(n_aff):
                aff = ChannelEpilogue.unpack(
                    self.epilogue_mv[layer.epilogue_pkg_off + (c + 1) * 12:layer.epilogue_pkg_off + (c + 2) * 12]
                )
                gamma_q16[c] = aff.mult
                beta_q16[c] = aff.effective_bias

            if is_rms:
                out_q = eval_rmsnorm_rows_from_params(
                    x         = x_2d,
                    in_zp     = layer.in_zp_val,
                    eps_q16   = eps_q16,
                    gamma_q16 = gamma_q16,
                    out_zp    = pre_zp_val,
                    clamp_min = layer.clamp_min,
                    clamp_max = layer.clamp_max,
                    out_dtype = pre_np_dt,
                )
            else:
                out_q = eval_layernorm_rows_from_params(
                    x         = x_2d,
                    in_zp     = layer.in_zp_val,
                    eps_q16   = eps_q16,
                    gamma_q16 = gamma_q16,
                    beta_q16  = beta_q16,
                    out_zp    = pre_zp_val,
                    clamp_min = layer.clamp_min,
                    clamp_max = layer.clamp_max,
                    out_dtype = pre_np_dt,
                )

            out_u8 = out_q.view(np.uint8)
            lut_arr = None
            if fused_lut:
                epi_rec_b = (1 + n_aff) * 12
                lut_off = layer.epilogue_pkg_off + align_up(epi_rec_b, LITENPU_ALIGN_BYTES)
                lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=lut_off)
                out_u8 = lut_arr[out_u8]

            if ((LayerFlags.STRIDED_OUT in flags) or (LayerFlags.PAD64_OUT in flags)) and dst_str > ch:
                tail_b = int(lut_arr[layer.out_zp & 0xFF]) if lut_arr is not None else (layer.out_zp & 0xFF)
                padded_out = np.full((m_rows, dst_str), tail_b, dtype=np.uint8)
                padded_out[:, :ch] = out_u8
                _write_blob(out_mem, layer.out_arena_off, padded_out.tobytes())
            else:
                _write_rows_2d(out_mem, layer.out_arena_off, out_u8.view(out_np_dt), dst_str)

        elif op == OpType.SOFTMAX:
            is_causal = bool(layer.reserved0 & SOFTMAX_R0_CAUSAL_MASK)
            base_m = int(layer.out_h) * int(layer.out_w)
            batch = int(layer.aux_u16) if ((not is_causal) and int(layer.aux_u16) > 1 and int(layer.m_padded) != base_m) else 1
            m_rows = base_m * batch
            ch = int(layer.in_c)
            c_base = max(1, int(layer.aux_u16)) if is_causal else 1
            s_q = max(1, int(layer.out_w))
            fused_lut = (LayerFlags.FUSED_LUT in flags)
            pre_dt = (
                int(DType.UINT8)
                if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
            )
            pre_np_dt = _np_dt(pre_dt)
            pre_zp_val = (layer.out_zp & 0xFF) if pre_dt == int(DType.UINT8) else _s8_from_byte(layer.out_zp)

            in_np_dt = _np_dt(layer.in_dtype)
            x_2d = _read_rows_2d(in_mem, layer.in_arena_off, m_rows, ch, s1_str, in_np_dt)
            rec = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + 12])
            inv_out_q16 = int(rec.effective_bias) & 0xFFFFFFFF
            out_q = eval_softmax_rows_from_params(
                x                 = x_2d,
                exp_mult          = int(rec.mult),
                exp_rshift        = int(rec.rshift),
                inv_out_q16       = inv_out_q16,
                out_zp            = pre_zp_val,
                clamp_min         = layer.clamp_min,
                clamp_max         = layer.clamp_max,
                out_dtype         = pre_np_dt,
                causal_mask       = is_causal,
                causal_base       = c_base,
                seq_rows_per_head = s_q,
            )
            out_u8 = out_q.view(np.uint8)
            lut_arr = None
            if fused_lut:
                lut_off = layer.epilogue_pkg_off + LITENPU_ALIGN_BYTES
                lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=lut_off)
                out_u8 = lut_arr[out_u8]

            if ((LayerFlags.STRIDED_OUT in flags) or (LayerFlags.PAD64_OUT in flags)) and dst_str > ch:
                mz_b = int(np.clip(int(pre_zp_val), int(layer.clamp_min), int(layer.clamp_max))) & 0xFF
                raw_tail = mz_b if is_causal else (layer.out_zp & 0xFF)
                tail_b = int(lut_arr[raw_tail]) if lut_arr is not None else raw_tail
                padded_out = np.full((m_rows, dst_str), tail_b, dtype=np.uint8)
                padded_out[:, :ch] = out_u8
                _write_blob(out_mem, layer.out_arena_off, padded_out.tobytes())
            else:
                _write_rows_2d(out_mem, layer.out_arena_off, out_u8.view(out_np_dt), dst_str)

        elif op == OpType.GROUPNORM:
            in_np_dt = _np_dt(layer.in_dtype)
            x_3d = _read_rows_2d(
                in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, in_np_dt
            ).reshape(layer.in_h, layer.in_w, layer.in_c)
            hdr = np.frombuffer(self.weights_mv, dtype="<i4", count=4, offset=layer.weight_pkg_off)
            gb  = np.frombuffer(
                self.weights_mv, dtype="<i4", count=layer.out_c * 2, offset=layer.weight_pkg_off + 16
            ).reshape(layer.out_c, 2)
            out_q = eval_groupnorm_integer(
                x_3d,
                num_groups = max(1, int(layer.aux_u16)),
                in_zp      = layer.in_zp_val,
                eps_q16    = int(hdr[0]),
                gamma_q16  = gb[:, 0],
                beta_q16   = gb[:, 1],
                out_zp     = layer.out_zp_val,
                clamp_min  = layer.clamp_min,
                clamp_max  = layer.clamp_max,
                out_dtype  = out_np_dt,
            )
            _write_rows_2d(out_mem, layer.out_arena_off, out_q.reshape(-1, layer.out_c), dst_str)

        elif op == OpType.REDUCE_OP:
            in_np_dt = _np_dt(layer.in_dtype)
            x_3d = _read_rows_2d(
                in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, in_np_dt
            ).reshape(layer.in_h, layer.in_w, layer.in_c)
            rmode = int(layer.reserved0) & 0xFF
            amask = int(layer.reserved1) & 0xFF
            axes  = tuple(ax for ax in (0, 1, 2) if (amask & (1 << ax)) != 0)
            x_i64 = x_3d.astype(np.int64)
            if not axes:
                val = x_i64
            elif rmode == REDUCE_MODE_MAX:
                val = x_i64.max(axis=axes, keepdims=True)
            elif rmode == REDUCE_MODE_MIN:
                val = x_i64.min(axis=axes, keepdims=True)
            else:
                val = x_i64.sum(axis=axes, keepdims=True)
            rec = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + 12])
            out_q = requantize_int32(
                val,
                np.int64(rec.effective_bias),
                np.int32(rec.mult),
                np.uint8(rec.rshift),
                zp_out    = layer.out_zp_val,
                clamp_min = layer.clamp_min,
                clamp_max = layer.clamp_max,
                out_dtype = out_np_dt,
            )
            _write_rows_2d(out_mem, layer.out_arena_off, out_q.reshape(-1, layer.out_c), dst_str)

        elif op == OpType.WHERE_SELECT:
            out_shape  = (layer.out_h, layer.out_w, layer.out_c)
            sflags     = int(layer.reserved0) & 0xFF
            bmask      = int(layer.aux_u16)
            cond_bcast = bmask & 0x3
            x_bcast    = (bmask >> 2) & 0x3
            y_bcast    = (bmask >> 4) & 0x3

            def _bshape(code: int) -> tuple[int, int, int]:
                if code == 1:
                    return (1, 1, layer.out_c)
                if code == 2:
                    return (layer.out_h, layer.out_w, 1)
                if code == 3:
                    return (1, 1, 1)
                return out_shape

            c_sh = _bshape(cond_bcast)
            if sflags & 4:
                c_bytes = _read_rows_2d(
                    in_mem, layer.in_arena_off, c_sh[0] * c_sh[1], c_sh[2] * 4, max(s1_str, c_sh[2] * 4), np.uint8
                )
                cond_arr = c_bytes.view(np.int32).reshape(c_sh)
            else:
                cond_arr = _read_rows_2d(
                    in_mem, layer.in_arena_off, c_sh[0] * c_sh[1], c_sh[2], s1_str, np.uint8
                ).reshape(c_sh)

            if sflags & 1:
                x_val: np.ndarray | int = int(layer.reserved1) & 0xFF
            else:
                x_sh = _bshape(x_bcast)
                x_val = _read_rows_2d(
                    in2_mem, layer.in2_arena_off, x_sh[0] * x_sh[1], x_sh[2], int(layer.kernel_packed), np.uint8
                ).reshape(x_sh)

            if sflags & 2:
                y_val: np.ndarray | int = int(layer.reserved2) & 0xFF
            else:
                y_sh = _bshape(y_bcast)
                y_val = _read_rows_2d(
                    ddr_mem, layer.pads_packed, y_sh[0] * y_sh[1], y_sh[2], int(layer.weight_pkg_off), np.uint8
                ).reshape(y_sh)

            w_sub = int(layer.reserved5)
            epi_c = layer.epilogue_pkg_off
            x_lut = None
            y_lut = None
            if w_sub & 1:
                x_lut = bytes(self.epilogue_mv[epi_c:epi_c + 256])
                epi_c += 256
            if w_sub & 2:
                y_lut = bytes(self.epilogue_mv[epi_c:epi_c + 256])

            out_u8 = eval_where_bytes(cond_arr, x_val, y_val, out_shape, x_lut=x_lut, y_lut=y_lut)
            _write_rows_2d(out_mem, layer.out_arena_off, out_u8.view(out_np_dt).reshape(-1, layer.out_c), dst_str)

        elif op == OpType.PRELU:
            in_np_dt = _np_dt(layer.in_dtype)
            x_3d = _read_rows_2d(
                in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, in_np_dt
            ).reshape(layer.in_h, layer.in_w, layer.in_c)
            slopes_q16 = np.frombuffer(
                self.weights_mv, dtype="<i4", count=layer.out_c, offset=layer.weight_pkg_off
            )
            rec = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + 12])
            out_q = eval_prelu_integer(
                x_3d,
                in_zp      = -int(rec.effective_bias),
                slopes_q16 = slopes_q16,
                pos_mult   = int(rec.mult),
                pos_rshift = int(rec.rshift),
                out_zp     = layer.out_zp_val,
                clamp_min  = layer.clamp_min,
                clamp_max  = layer.clamp_max,
                out_dtype  = out_np_dt,
            )
            _write_rows_2d(out_mem, layer.out_arena_off, out_q.reshape(-1, layer.out_c), dst_str)

        elif op == OpType.ARGMAX:
            m_rows   = layer.in_h * layer.in_w
            in_np_dt = _np_dt(layer.in_dtype)
            x_2d     = _read_rows_2d(in_mem, layer.in_arena_off, m_rows, layer.in_c, s1_str, in_np_dt)
            am_idx   = x_2d.argmax(axis=1)
            if layer.out_dtype_code == int(DType.INT32):
                out = am_idx.astype("<i4")
            elif layer.out_dtype_code == int(DType.UINT8):
                out = np.minimum(am_idx, 255).astype(np.uint8)
            else:
                out = np.minimum(am_idx, 127).astype(np.int8)
            _write_blob(out_mem, layer.out_arena_off, out.tobytes())

        elif op == OpType.NOP:
            return

        else:
            raise ValueError(f"Unsupported LayerDesc op_type={layer.op_type}.")


# Hardware / RTL Test Vector Exporter (Feeds Units U4 & U5) ----------------------------------------

def export_golden_tile_vectors(
    pkg_bytes_or_path: bytes | str,
    input_i8: np.ndarray,
    layer_idx: int = 0,
    m_tile: int = 0,
    n_tile: int = 0,
    hw_config: HardwareConfig | None = None,
) -> dict:
    """Export exact bit-true stimulus & golden outputs for a single `[TM, TN]` tile of `layer_idx`."""
    emu = GoldenTileEmulator(pkg_bytes_or_path, hw_config=hw_config)
    if not (0 <= layer_idx < len(emu.layers)):
        raise ValueError(f"layer_idx {layer_idx} out of range [0, {len(emu.layers) - 1}].")

    in_arena, in_off = emu._prepack_primary_input(input_i8)
    arena = _DualArena(emu.header.arena_bytes, max(emu.header.required_onchip_bytes, 0))
    _write_blob(arena, in_off, in_arena)

    for idx in range(layer_idx):
        emu._execute_layer(arena, emu.layers[idx])

    layer = emu.layers[layer_idx]
    flags = LayerFlags(layer.flags)
    if LayerFlags.HW_ACCELERATED not in flags:
        raise ValueError(f"Layer {layer_idx} (op={OpType(layer.op_type).name}) is not HW_ACCELERATED.")

    tm, tn, sk = emu.tile_m, emu.tile_n, emu.simd_k
    k_padded = layer.k_padded
    if LayerFlags.IM2COL_NEEDED in flags:
        materialize_hw_input_buffer(arena, layer, tile_n=tn)
        act_mem = _arena_target(arena, False)
        act_base = layer.in2_arena_off
        act_stride = k_padded
    else:
        act_mem = _arena_target(arena, layer.in_onchip)
        act_base = layer.in_arena_off
        act_stride = _src1_stride(layer, tn)

    m_tiles = layer.m_padded // tm
    n_tiles = layer.n_padded // tn
    if not (0 <= m_tile < m_tiles) or not (0 <= n_tile < n_tiles):
        raise ValueError(f"(m_tile={m_tile}, n_tile={n_tile}) out of bounds ({m_tiles}, {n_tiles}).")

    per_ch = (LayerFlags.PER_CHANNEL_REQ in flags)
    fused_lut = (LayerFlags.FUSED_LUT in flags)
    asym_wzp = (LayerFlags.ASYM_WEIGHT_ZP in flags)
    pre_dt = (
        int(DType.UINT8)
        if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
        else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
    )

    m_logical = layer.out_h * layer.out_w or layer.m_padded
    eff_m = min(tm, max(0, m_logical - m_tile * tm))
    if LayerFlags.SPATIAL_IM2COL in flags:
        act_tile_i8 = _extract_spatial_im2col_tile(
            act_mem, layer, act_base, act_stride, m_tile, tm, emu.tile_k
        )
    else:
        in_tb = (LayerFlags.TILE_BLOCKED_IN in flags) and (LayerFlags.IM2COL_NEEDED not in flags)
        act_tile_i8 = _read_gemm_act_tile(
            act_mem, act_base, act_stride, m_tile, eff_m, k_padded, tm, emu.tile_k, tile_blocked=in_tb
        )

    w_is_4b = layer.w_dtype in (int(DType.INT4), int(DType.UINT4))
    w_is_u4 = (layer.w_dtype == int(DType.UINT4))
    grp_quant = (LayerFlags.GROUP_QUANT in flags)
    group_size = (1 << (int(layer.reserved1) & 0x0F)) if grp_quant else 0
    eff_cfg = emu._effective_hw_config()
    nt_w_bytes = (
        w4_ntile_weight_bytes(k_padded, eff_cfg, group_size)
        if w_is_4b else (tn * k_padded)
    )
    if w_is_4b:
        w_off_nt = layer.weight_pkg_off + n_tile * nt_w_bytes
        weight_tile_raw = bytes(emu.weights_mv[w_off_nt:w_off_nt + nt_w_bytes])
        w4_unp_nt, gm_unp_nt, gz_unp_nt = unpack_weights_w4_from_tiles(
            weight_tile_raw, n_padded=tn, k_padded=k_padded, cfg=eff_cfg, is_uint4=w_is_u4, group_size=group_size
        )
        weight_tile_packed_i8 = np.frombuffer(weight_tile_raw, dtype=np.int8).copy()
    else:
        w_layer = np.frombuffer(
            emu.weights_mv,
            dtype=np.int8,
            count=layer.n_padded * k_padded,
            offset=layer.weight_pkg_off,
        ).reshape(n_tiles, k_padded // sk, tn, sk)
        weight_tile_packed_i8 = np.ascontiguousarray(w_layer[n_tile].copy())
        w4_unp_nt = gm_unp_nt = gz_unp_nt = None

    epi_off = layer.epilogue_pkg_off + (n_tile * tn * 12 if per_ch else 0)
    epi_bytes = bytes(emu.epilogue_mv[epi_off:epi_off + (tn * 12 if per_ch else 12)])
    if not per_ch:
        epi_bytes = epi_bytes * tn

    lut_bytes = None
    if fused_lut:
        epi_rec_bytes = (layer.n_padded * 12) if per_ch else 12
        lut_off = layer.epilogue_pkg_off + align_up(epi_rec_bytes, LITENPU_ALIGN_BYTES)
        lut_bytes = bytes(emu.epilogue_mv[lut_off:lut_off + 256])

    acc_i32, out_tile_i8 = emulate_single_tile(
        act_rows_i8           = act_tile_i8,
        weight_tile_packed_i8 = None if w_is_4b else weight_tile_packed_i8,
        epilogue_bytes        = epi_bytes,
        tile_m                = tm,
        tile_n                = tn,
        simd_k                = sk,
        per_channel           = per_ch,
        out_zp                = layer.out_zp,
        clamp_min             = layer.clamp_min,
        clamp_max             = layer.clamp_max,
        in_dtype              = layer.in_dtype,
        w_dtype               = layer.w_dtype,
        out_dtype             = pre_dt,
        asym_w_zp             = asym_wzp,
        fused_lut             = fused_lut,
        lut_bytes             = lut_bytes,
        tile_k                = emu.tile_k,
        w4_unpacked_nk        = w4_unp_nt,
        group_size            = group_size,
        g_mult_ng             = gm_unp_nt,
        g_wzp_ng              = gz_unp_nt,
    )

    arena_before_layer = bytes(arena)
    emu._execute_layer(arena, layer)
    arena_after_layer = bytes(arena)

    return {
        "layer_idx":             layer_idx,
        "layer_desc":            layer,
        "m_tile":                m_tile,
        "n_tile":                n_tile,
        "tile_m":                tm,
        "tile_n":                tn,
        "tile_k":                emu.tile_k,
        "simd_k":                sk,
        "k_padded":              k_padded,
        "in_row_stride":         act_stride,
        "out_row_stride":        layer.n_padded,
        "per_channel":           per_ch,
        "out_zp":                int(layer.out_zp),
        "clamp_min":             int(layer.clamp_min),
        "clamp_max":             int(layer.clamp_max),
        "act_base_off":          int(act_base + m_tile * tm * act_stride),
        "weight_base_off":       int(emu.header.weights_offset + layer.weight_pkg_off + n_tile * nt_w_bytes),
        "epilogue_base_off":     int(emu.header.epilogue_offset + epi_off),
        "out_base_off":          int(layer.out_arena_off + m_tile * tm * layer.n_padded + n_tile * tn),
        "act_tile_i8":           act_tile_i8,
        "weight_tile_packed_i8": weight_tile_packed_i8,
        "epilogue_bytes":        epi_bytes,
        "lut_bytes":             lut_bytes,
        "acc_i32":               acc_i32,
        "out_tile_i8":           out_tile_i8,
        "arena_before_layer":    arena_before_layer,
        "arena_after_layer":     arena_after_layer,
    }
