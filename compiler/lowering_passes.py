#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Pre-lowering graph transforms, HW capability predicates, and static liveness arena planner (Unit U2)."""

from dataclasses import dataclass, replace

import numpy as np

from litenpu.common import (
    LITENPU_ALIGN_BYTES,
    PAD_MODE_CONSTANT,
    TRANSPOSE_SUBOP_MAT2D,
    TRANSPOSE_SUBOP_SWAP_MID,
    AddrSpaceID,
    DType,
    HWFeature,
    HardwareConfig,
    OpType,
    _from_s8_for_dtype,
    align_up,
    anti_conflict_row_stride,
    needs_anti_conflict_pad64,
)
from litenpu.compiler.ir import LayerIR, TensorIR


# Arena Allocation Struct --------------------------------------------------------------------------

@dataclass(frozen=True)
class ArenaAllocation:
    """Static byte interval `[offset, offset + size_bytes)` assigned to a tensor in DDR or On-Chip arena."""
    name:       str
    offset:     int
    size_bytes: int
    first_step: int
    last_step:  int
    onchip:     bool = False
    space_id:   int  = int(AddrSpaceID.ARENA)


@dataclass(frozen=True)
class EntryPrepackSpec:
    """Package ABI v5 input-prepack contract metadata for a padded spatial entry tensor."""
    logical_channels:  int
    padded_channels:   int
    pad_value:         int   # Raw byte fill for trailing channels (input zero-point).
    logical_bytes:     int
    row_stride_bytes:  int


# Fused LUT & Pre-Lowering Graph Transforms --------------------------------------------------------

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
    OpType.GLOBAL_MAXPOOL2D,
)


def _as_name_tuple(names: str | list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Normalize a single tensor name or sequence of tensor names to a tuple."""
    return (names,) if isinstance(names, str) else tuple(names)


def _resolve_alias_root(alias_parent: dict[str, str], tname: str) -> str:
    while tname in alias_parent:
        tname = alias_parent[tname]
    return tname


def _decompose_conv_transpose_layers(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
) -> tuple[list[LayerIR], dict[str, TensorIR]]:
    """Lower eligible `CONV_TRANSPOSE2D` (`dh==1, dw==1, group==1`) into HW `CONV2D` + sub-pixel interleave."""
    out_layers: list[LayerIR] = []
    out_tensors               = dict(tensors)

    for ly in layers:
        if ly.op_type != OpType.CONV_TRANSPOSE2D:
            out_layers.append(ly)
            continue

        kh, kw                     = ly.kernel_shape
        sh, sw                     = ly.strides
        dh, dw                     = ly.dilations
        pad_t, pad_l, pad_b, pad_r = ly.pads
        sub_kh                     = (kh + sh - 1) // sh
        sub_kw                     = (kw + sw - 1) // sw
        sub_out_c                  = ly.out_c * sh * sw

        can_decompose = (
            ly.w_dtype in (DType.INT8, DType.UINT8, DType.INT4, DType.UINT4) and
            (ly.group_size == 0 or (ly.in_c % ly.group_size) == 0) and
            (dh, dw) == (1, 1) and
            ly.group == 1 and
            1 <= sh <= 15 and
            1 <= sw <= 15 and
            1 <= sub_kh <= 31 and
            1 <= sub_kw <= 31 and
            sub_out_c <= 65535
        )
        if not can_decompose:
            out_layers.append(ly)
            continue

        if sh == 1 and sw == 1:
            w_4d   = ly.weights_nhwc_i8.reshape(ly.out_c, kh, kw, ly.in_c)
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

                    def _flip_tap_grid(arr: np.ndarray | None) -> np.ndarray | None:
                        if arr is None:
                            return None
                        return np.ascontiguousarray(
                            arr.reshape(ly.out_c, kh, kw, g_per_tap)[:, ::-1, ::-1, :]
                        ).reshape(ly.out_c, -1)

                    gm_flip = _flip_tap_grid(gm_flip)
                    gz_flip = _flip_tap_grid(gz_flip)
                    sc_flip = _flip_tap_grid(sc_flip)
                    zp_flip = _flip_tap_grid(zp_flip)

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

        if pad_t > 255 or pad_l > 255 or (sub_kh - 1) > 255 or (sub_kw - 1) > 255:
            out_layers.append(ly)
            continue

        c_in       = ly.in_c
        is_w4      = ly.w_dtype in (DType.INT4, DType.UINT4)
        is_u4      = (ly.w_dtype == DType.UINT4)
        zx_s       = (int(ly.in_zp) - 128) if ly.in_dtype == DType.UINT8 else int(ly.in_zp)
        w_orig     = ly.weights_nhwc_i8.reshape(ly.out_c, kh, kw, c_in)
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
        eff_b_oc    = np.broadcast_to(ly.effective_bias_i32, (ly.out_c,)).astype(np.int64)
        mult_oc     = np.broadcast_to(ly.mult_i32, (ly.out_c,)).astype(np.int32)
        rsh_oc      = np.broadcast_to(ly.rshift_u8, (ly.out_c,)).astype(np.uint8)
        mult_sub    = np.tile(mult_oc, sh * sw)
        rsh_sub     = np.tile(rsh_oc, sh * sw)
        wzp_raw_sub = np.tile(wzp_raw_oc, sh * sw)
        wzp_s8_sub  = np.tile(wzp_s8_oc, sh * sw)

        gm_sub_2d: np.ndarray | None = None
        gz_sub_2d: np.ndarray | None = None
        sc_sub_2d: np.ndarray | None = None
        zp_sub_2d: np.ndarray | None = None

        if ly.group_size > 0:
            gsz       = int(ly.group_size)
            g_per_tap = c_in // gsz
            gm_orig   = ly.g_mult_u16.reshape(ly.out_c, kh, kw, g_per_tap)
            gz_orig   = (
                ly.g_wzp_s8.reshape(ly.out_c, kh, kw, g_per_tap)
                if ly.g_wzp_s8 is not None
                else np.zeros((ly.out_c, kh, kw, g_per_tap), dtype=np.int8)
            )
            orig_w_s   = (w_orig.astype(np.int32) - 8) if is_u4 else w_orig.astype(np.int32)
            orig_w_blk = orig_w_s.reshape(ly.out_c, kh, kw, g_per_tap, gsz)
            orig_weighted_sum = (
                (orig_w_blk - gz_orig.astype(np.int32)[..., None]).astype(np.int64).sum(axis=-1) *
                gm_orig.astype(np.int64)
            ).sum(axis=(1, 2, 3))
            b_int_oc = eff_b_oc + np.int64(zx_s) * orig_weighted_sum

            w_sub  = np.full((sh * sw, ly.out_c, sub_kh, sub_kw, c_in), 8 if is_u4 else 0, dtype=np.int8)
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
            zp_orig = ly.w_zp_ng.reshape(ly.out_c, kh, kw, g_per_tap)     if zp_sub is not None else None

            for kh_i in range(kh):
                ph, qh = kh_i % sh, kh_i // sh
                uh     = sub_kh - 1 - qh
                for kw_i in range(kw):
                    pw, qw                     = kw_i % sw, kw_i // sw
                    uw                         = sub_kw - 1 - qw
                    p_idx                      = ph * sw + pw
                    w_sub[p_idx, :, uh, uw, :]  = w_orig[:, kh_i, kw_i, :]
                    gm_sub[p_idx, :, uh, uw, :] = gm_orig[:, kh_i, kw_i, :]
                    gz_sub[p_idx, :, uh, uw, :] = gz_orig[:, kh_i, kw_i, :]
                    if sc_sub is not None and sc_orig is not None:
                        sc_sub[p_idx, :, uh, uw, :] = sc_orig[:, kh_i, kw_i, :]
                    if zp_sub is not None and zp_orig is not None:
                        zp_sub[p_idx, :, uh, uw, :] = zp_orig[:, kh_i, kw_i, :]

            w_sub_2d  = np.ascontiguousarray(w_sub.reshape(sub_out_c, sub_kh * sub_kw * c_in))
            gm_sub_2d = np.ascontiguousarray(gm_sub.reshape(sub_out_c, -1))
            gz_sub_2d = np.ascontiguousarray(gz_sub.reshape(sub_out_c, -1))
            if sc_sub is not None:
                sc_sub_2d = np.ascontiguousarray(sc_sub.reshape(sub_out_c, -1))
            if zp_sub is not None:
                zp_sub_2d = np.ascontiguousarray(zp_sub.reshape(sub_out_c, -1))

            sub_w_s   = (w_sub_2d.astype(np.int32) - 8) if is_u4 else w_sub_2d.astype(np.int32)
            sub_w_blk = sub_w_s.reshape(sub_out_c, -1, gsz)
            sub_weighted_sum = (
                (sub_w_blk - gz_sub_2d.astype(np.int32)[..., None]).astype(np.int64).sum(axis=-1) *
                gm_sub_2d.astype(np.int64)
            ).sum(axis=1)
            b_int_sub = np.tile(b_int_oc, sh * sw)
            eff_b_sub = np.clip(b_int_sub - np.int64(zx_s) * sub_weighted_sum, -2147483648, 2147483647).astype(np.int32)
            raw_b_sub = np.zeros((sub_out_c,), dtype=np.int32)
        else:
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
                uh     = sub_kh - 1 - qh
                for kw_i in range(kw):
                    pw, qw                            = kw_i % sw, kw_i // sw
                    uw                                = sub_kw - 1 - qw
                    w_sub[ph * sw + pw, :, uh, uw, :] = w_orig[:, kh_i, kw_i, :]

            w_sub_2d = np.ascontiguousarray(w_sub.reshape(sub_out_c, sub_kh * sub_kw * c_in))
            if is_w4:
                orig_s        = (w_orig.reshape(ly.out_c, -1).astype(np.int32) - 8) if is_u4 else w_orig.reshape(ly.out_c, -1).astype(np.int32)
                orig_diff_sum = (orig_s - wzp_s8_oc.astype(np.int32)[:, None]).astype(np.int64).sum(axis=1)
                b_int_oc      = eff_b_oc + np.int64(zx_s) * orig_diff_sum
                w_sub_s       = (w_sub_2d.astype(np.int32) - 8) if is_u4 else w_sub_2d.astype(np.int32)
                w_diff_sum    = (w_sub_s - wzp_s8_sub.astype(np.int32)[:, None]).astype(np.int64).sum(axis=1)
                eff_b_sub     = np.clip(np.tile(b_int_oc, sh * sw) - np.int64(zx_s) * w_diff_sum, -2147483648, 2147483647).astype(np.int32)
                raw_b_sub     = np.zeros((sub_out_c,), dtype=np.int32)
            else:
                b_int_oc = (
                    np.broadcast_to(ly.raw_bias_i32, (ly.out_c,)).astype(np.int64)
                    if ly.raw_bias_i32 is not None
                    else np.zeros((ly.out_c,), dtype=np.int64)
                )
                raw_b_sub  = np.tile(b_int_oc.astype(np.int32), sh * sw)
                w_sub_s8   = (w_sub_2d.view(np.uint8).astype(np.int32) - 128) if ly.w_dtype == DType.UINT8 else w_sub_2d.astype(np.int32)
                w_diff_sum = (w_sub_s8 - wzp_s8_sub.astype(np.int32)[:, None]).astype(np.int64).sum(axis=1)
                eff_b_sub  = (raw_b_sub.astype(np.int64) - np.int64(zx_s) * w_diff_sum).astype(np.int32)

        sub_h      = ly.in_h + sub_kh - 1
        sub_w      = ly.in_w + sub_kw - 1
        mid_name   = f"{ly.output}__deconv_sub_{len(out_tensors)}"
        t_orig_out = out_tensors[ly.output]
        out_tensors[mid_name] = TensorIR(
            name         = mid_name,
            shape_nhwc   = (sub_h, sub_w, sub_out_c),
            dtype        = ly.out_dtype,
            quant_scheme = ly.quant_scheme,
            scale        = t_orig_out.scale.copy(),
            zero_point   = int(t_orig_out.zero_point),
        )

        interleave_fill_zp = int(t_orig_out.zero_point)
        if np.any(b_int_oc != 0) and (
            (ly.out_h + pad_t) > (sub_h * sh) or (ly.out_w + pad_l) > (sub_w * sw)
        ):
            del out_tensors[mid_name]
            out_layers.append(ly)
            continue
        if ly.fused_lut and ly.lut_bytes is not None:
            pre_zp_idx         = ly.out_zp & 0xFF
            interleave_fill_zp = _from_s8_for_dtype(int(ly.lut_bytes[pre_zp_idx]), int(ly.out_dtype))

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


def _linear_needs_pointwise(layer: LayerIR) -> bool:
    """Return True when a GEMM/CONV2D layer requires `HWFeature.POINTWISE` (matches `lowering.py`)."""
    is_w4  = layer.w_dtype in (DType.INT4, DType.UINT4)
    pre_dt = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
    return (
        layer.in_dtype == DType.UINT8 or
        layer.w_dtype == DType.UINT8 or
        pre_dt == DType.UINT8 or
        layer.fused_lut or
        ((not is_w4) and layer.asym_w_zp != 0)
    )


def _insert_spatial2d_entry_pad_if_needed(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
    input_name: str | list[str] | tuple[str, ...],
    hw_config: HardwareConfig,
) -> tuple[list[LayerIR], dict[str, TensorIR], dict[str, EntryPrepackSpec]]:
    """Align unaligned entry tensors consumed by `SPATIAL2D` ops.

    Package ABI v5: when every consumer of the entry tensor is a matching spatial `CONV2D`, the
    input tensor itself is declared with padded channel rows and the first conv weights are
    zero-point-extended. No CPU `PAD` layer is inserted; instead an :class:`EntryPrepackSpec`
    is returned so the packer/runtime/session/emulator prepack logical input rows into the
    padded internal arena layout (trailing channels filled with the input zero-point byte).

    If the entry tensor also has other consumers that require the unpadded layout, fall back to
    the legacy graph-inserted channel `PAD` layer (old CPU fallback behavior) for correctness.
    """
    if HWFeature.SPATIAL2D not in hw_config.features:
        return layers, tensors, {}

    dma_bytes = hw_config.dma_bus_width // 8
    tk, tn    = hw_config.tile_k, hw_config.tile_n
    cur_layers  = layers
    cur_tensors = dict(tensors)
    prepack_specs: dict[str, EntryPrepackSpec] = {}

    for in_name in _as_name_tuple(input_name):
        t_in             = cur_tensors[in_name]
        in_h, in_w, in_c = t_in.shape_nhwc
        if (in_c % max(dma_bytes, tk, tn)) == 0 or (in_h * in_w) <= 1:
            continue

        c_aligned = align_up(in_c, max(dma_bytes, tk, tn))

        def _wants_spatial2d_on_entry(ly: LayerIR, _in_n: str = in_name, _c_al: int = c_aligned, _ih: int = in_h, _iw: int = in_w) -> bool:
            if not ly.inputs or ly.inputs[0] != _in_n:
                return False
            if ly.group_size > 0:
                return False
            if ly.w_dtype in (DType.INT4, DType.UINT4) and HWFeature.LOWBIT not in hw_config.features:
                return False
            if _linear_needs_pointwise(ly) and HWFeature.POINTWISE not in hw_config.features:
                return False
            kh, kw       = ly.kernel_shape
            sh, sw       = ly.strides
            dh, dw       = ly.dilations
            pt, pl, _, _ = ly.pads
            if ly.op_type == OpType.CONV2D and ly.group == 1:
                is_spatial = (kh, kw) != (1, 1) or (sh, sw) != (1, 1) or ly.pads != (0, 0, 0, 0) or (dh, dw) != (1, 1)
                return (
                    is_spatial and
                    1 <= kh <= 31 and 1 <= kw <= 31 and
                    1 <= sh <= 31 and 1 <= sw <= 31 and
                    1 <= dh <= 15 and 1 <= dw <= 15 and
                    pt <= 255 and pl <= 255 and
                    _ih <= 65535 and _iw <= 65535 and ly.out_w <= 65535 and
                    (kh * kw * _c_al) <= 65535
                )
            return False

        def _can_consume_padded_gemm(ly: LayerIR, _in_n: str = in_name) -> bool:
            """Single-row constant/GEMM consumers can read the padded entry rows with zero-point weights."""
            if not ly.inputs or len(ly.inputs) != 1 or ly.inputs[0] != _in_n:
                return False
            if ly.op_type != OpType.GEMM or ly.group_size != 0:
                return False
            if ly.weights_nhwc_i8 is None or ly.weights_nhwc_i8.ndim != 2:
                return False
            if ly.in_h != 1 or ly.in_w != 1 or ly.out_h != 1 or ly.out_w != 1:
                return False
            return ly.w_dtype in (DType.INT8, DType.UINT8, DType.INT4, DType.UINT4)

        entry_consumers = [ly for ly in cur_layers if in_name in ly.inputs]
        matching_convs  = [ly for ly in entry_consumers if _wants_spatial2d_on_entry(ly)]
        if not matching_convs:
            continue
        matching_entries = [
            ly for ly in entry_consumers
            if (_wants_spatial2d_on_entry(ly) and ly.op_type == OpType.CONV2D and ly.group == 1 and ly.inputs[0] == in_name)
            or _can_consume_padded_gemm(ly)
        ]

        # New v5 prepack path is only sound when every consumer reads the padded entry layout directly
        # and the activation dtype is an 8-bit code the prepack ABI supports.
        can_prepack = (
            len(matching_entries) == len(entry_consumers) and
            len(matching_entries) > 0 and
            t_in.dtype in (DType.INT8, DType.UINT8)
        )

        if can_prepack:
            elem_bytes = max(1, (int(t_in.dtype.bitwidth) + 7) // 8)
            pad_value  = int(t_in.zero_point) & 0xFF
            logical_bytes    = int(in_h) * int(in_w) * int(in_c) * elem_bytes
            row_stride_bytes = int(c_aligned) * elem_bytes
            prepack_specs[in_name] = EntryPrepackSpec(
                logical_channels = int(in_c),
                padded_channels  = int(c_aligned),
                pad_value        = int(pad_value),
                logical_bytes    = int(logical_bytes),
                row_stride_bytes = int(row_stride_bytes),
            )
            cur_tensors[in_name] = replace(
                t_in,
                shape_nhwc = (in_h, in_w, c_aligned),
            )

            def _zp_col_for_layer(ly: LayerIR) -> np.ndarray | None:
                if ly.w_dtype == DType.INT4:
                    if ly.w_zp_s8 is not None:
                        return np.broadcast_to(ly.w_zp_s8, (ly.out_c,)).astype(np.int8)
                    return None
                if ly.w_dtype == DType.UINT4:
                    if ly.w_zp_raw is not None:
                        return np.broadcast_to(ly.w_zp_raw, (ly.out_c,)).astype(np.int8)
                    return np.full((ly.out_c,), 8, dtype=np.int8)
                if ly.w_zp_raw is not None:
                    return np.broadcast_to(ly.w_zp_raw, (ly.out_c,)).view(np.int8)
                if ly.w_dtype == DType.UINT8:
                    return np.full((ly.out_c,), np.uint8(128).view(np.int8), dtype=np.int8)
                return None

            new_layers: list[LayerIR] = []
            for ly in cur_layers:
                if _wants_spatial2d_on_entry(ly) and ly.op_type == OpType.CONV2D and ly.group == 1:
                    kh, kw = ly.kernel_shape
                    w_4d   = ly.weights_nhwc_i8.reshape(ly.out_c, kh, kw, in_c)
                    w_ext  = np.zeros((ly.out_c, kh, kw, c_aligned), dtype=np.int8)
                    zp_c   = _zp_col_for_layer(ly)
                    if zp_c is not None:
                        w_ext[:, :, :, in_c:] = zp_c[:, None, None, None]
                    w_ext[:, :, :, :in_c] = w_4d
                    new_layers.append(replace(
                        ly,
                        in_c            = c_aligned,
                        weights_nhwc_i8 = np.ascontiguousarray(w_ext.reshape(ly.out_c, kh * kw * c_aligned)),
                    ))
                elif _can_consume_padded_gemm(ly):
                    w_2d  = np.asarray(ly.weights_nhwc_i8, dtype=np.int8).reshape(ly.out_c, in_c)
                    w_ext = np.zeros((ly.out_c, c_aligned), dtype=np.int8)
                    zp_c  = _zp_col_for_layer(ly)
                    if zp_c is not None:
                        w_ext[:, in_c:] = zp_c[:, None]
                    w_ext[:, :in_c] = w_2d
                    new_layers.append(replace(
                        ly,
                        in_c            = c_aligned,
                        weights_nhwc_i8 = np.ascontiguousarray(w_ext),
                    ))
                else:
                    new_layers.append(ly)
            cur_layers = new_layers
            continue

        # Legacy fallback: graph-inserted channel PAD layer (CPU fallback) for multi-consumer entries.
        pad_name = f"{in_name}__ch_pad16"
        cur_tensors[pad_name] = TensorIR(
            name            = pad_name,
            shape_nhwc      = (in_h, in_w, c_aligned),
            dtype           = t_in.dtype,
            quant_scheme    = t_in.quant_scheme,
            scale           = t_in.scale.copy(),
            zero_point      = int(t_in.zero_point),
            orig_nchw_shape = (1, c_aligned, in_h, in_w),
        )

        pad_layer = LayerIR(
            name         = f"entry_ch_align_pad_{in_name}" if len(_as_name_tuple(input_name)) > 1 else "entry_ch_align_pad",
            op_type      = OpType.PAD,
            inputs       = [in_name],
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
        for ly in cur_layers:
            if _wants_spatial2d_on_entry(ly) and ly.op_type == OpType.CONV2D and ly.group == 1:
                kh, kw = ly.kernel_shape
                w_4d   = ly.weights_nhwc_i8.reshape(ly.out_c, kh, kw, in_c)
                w_ext  = np.zeros((ly.out_c, kh, kw, c_aligned), dtype=np.int8)
                if ly.w_dtype == DType.INT4:
                    if ly.w_zp_s8 is not None:
                        zp_c                  = np.broadcast_to(ly.w_zp_s8, (ly.out_c,)).astype(np.int8)
                        w_ext[:, :, :, in_c:] = zp_c[:, None, None, None]
                elif ly.w_dtype == DType.UINT4:
                    if ly.w_zp_raw is not None:
                        zp_c                  = np.broadcast_to(ly.w_zp_raw, (ly.out_c,)).astype(np.int8)
                        w_ext[:, :, :, in_c:] = zp_c[:, None, None, None]
                    else:
                        w_ext[:, :, :, in_c:] = np.int8(8)
                elif ly.w_zp_raw is not None:
                    zp_c                  = np.broadcast_to(ly.w_zp_raw, (ly.out_c,)).view(np.int8)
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
        cur_layers = new_layers

    return cur_layers, cur_tensors, prepack_specs


def _insert_transformer_entry_stride_pad_if_needed(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
    input_name: str | list[str] | tuple[str, ...],
    output_name: str | list[str] | tuple[str, ...],
    hw_config: HardwareConfig,
) -> tuple[list[LayerIR], dict[str, TensorIR]]:
    """Scatter unaligned multi-row entry tensors to `STRIDED_OUT` when consumed by `TRANSFORMER` HW ops."""
    if HWFeature.TRANSFORMER not in hw_config.features:
        return layers, tensors

    dma_bytes    = hw_config.dma_bus_width // 8
    tm, tn, tk   = hw_config.tile_m, hw_config.tile_n, hw_config.tile_k
    has_pw       = HWFeature.POINTWISE in hw_config.features
    max_norm_rb  = int(hw_config.norm_max_row_bytes)
    out_name_set = set(_as_name_tuple(output_name))
    cur_layers   = layers
    cur_tensors  = dict(tensors)

    for in_name in _as_name_tuple(input_name):
        if in_name in out_name_set:
            continue
        t_in             = cur_tensors[in_name]
        in_h, in_w, in_c = t_in.shape_nhwc
        s_aligned        = align_up(in_c, tn)
        if (
            (in_h * in_w) <= 1 or
            s_aligned <= in_c or
            (s_aligned % dma_bytes) != 0 or
            t_in.dtype not in hw_config.supported_dtypes
        ):
            continue

        def _unlocks_tf_hw(
            ly: LayerIR,
            _in_n: str = in_name,
            _in_c: int = in_c,
            _s_al: int = s_aligned,
        ) -> bool:
            if _in_n not in ly.inputs:
                return False
            if ly.op_type in (OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX):
                rb = align_up(_in_c, dma_bytes)
                return (
                    not ly.fused_lut and
                    1 <= _in_c <= max_norm_rb and
                    rb <= max_norm_rb and
                    _s_al >= rb and
                    ly.out_dtype in hw_config.supported_dtypes
                )
            if ly.op_type == OpType.BATCHED_MATMUL:
                pre_dt = ly.pre_lut_dtype if (ly.fused_lut and ly.pre_lut_dtype is not None) else ly.out_dtype
                if (ly.fused_lut or ly.in_dtype == DType.UINT8 or ly.in2_dtype == DType.UINT8 or pre_dt == DType.UINT8) and not has_pw:
                    return False
                need_align = align_up(_in_c, tk) if (ly.inputs[0] == _in_n or ly.transpose_b) else align_up(_in_c, tn)
                return _s_al >= need_align
            if ly.op_type == OpType.TRANSPOSE_2D and ly.transpose_subop == TRANSPOSE_SUBOP_MAT2D:
                return (
                    not ly.fused_lut and
                    tm >= dma_bytes and (tm % dma_bytes) == 0 and
                    tn >= dma_bytes and (tn % dma_bytes) == 0 and
                    ly.out_dtype in hw_config.supported_dtypes
                )
            return False

        if not any(_unlocks_tf_hw(ly) for ly in cur_layers):
            continue

        pad_name = f"{in_name}__tf_strided"
        cur_tensors[pad_name] = TensorIR(
            name          = pad_name,
            shape_nhwc    = (in_h, in_w, in_c),
            dtype         = t_in.dtype,
            quant_scheme  = t_in.quant_scheme,
            scale         = t_in.scale.copy(),
            zero_point    = int(t_in.zero_point),
            logical_shape = t_in.logical_shape,
        )
        pad_layer = LayerIR(
            name         = f"entry_tf_stride_pad_{in_name}" if len(_as_name_tuple(input_name)) > 1 else "entry_tf_stride_pad",
            op_type      = OpType.PAD,
            inputs       = [in_name],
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
        for ly in cur_layers:
            if _unlocks_tf_hw(ly):
                new_layers.append(replace(
                    ly,
                    inputs=[pad_name if inp == in_name else inp for inp in ly.inputs],
                ))
            else:
                new_layers.append(ly)
        cur_layers = new_layers

    return cur_layers, cur_tensors


def _fuse_post_lut_layers(
    layers: list[LayerIR],
    output_name: str | list[str] | tuple[str, ...],
    hw_config: HardwareConfig,
) -> list[LayerIR]:
    """Fuse single-consumer `LUT_ACT` onto preceding `CONV2D` / `DW` / `GEMM` / `ADD` / `MUL` (and HW `POOL`)."""
    # Do not fuse post-LUT when POINTWISE hardware is disabled; let both execute on CPU fallback.
    if HWFeature.POINTWISE not in hw_config.features:
        return layers

    has_sp2d   = HWFeature.SPATIAL2D in hw_config.features
    use_counts: dict[str, int] = {}
    for ly in layers:
        for inp in ly.inputs:
            use_counts[inp] = use_counts.get(inp, 0) + 1
    for out_n in _as_name_tuple(output_name):
        use_counts[out_n] = use_counts.get(out_n, 0) + 1

    fused: list[LayerIR] = []
    idx                  = 0
    n                    = len(layers)
    while idx < n:
        cur          = layers[idx]
        can_fuse_cur = cur.op_type in _FUSABLE_PRE_OPS
        if (not can_fuse_cur) and has_sp2d and cur.op_type in _SPATIAL_POOL_OPS:
            kh, kw       = cur.kernel_shape
            sh, sw       = cur.strides
            dh, dw       = cur.dilations
            pt, pl, _, _ = cur.pads
            dma_b        = hw_config.dma_bus_width // 8
            c_ok         = (cur.in_c >= hw_config.tile_n and (cur.in_c % dma_b) == 0)
            win_ok       = (
                cur.op_type in (OpType.GLOBAL_AVGPOOL2D, OpType.GLOBAL_MAXPOOL2D) or
                (1 <= kh <= 31 and 1 <= kw <= 31 and 1 <= sh <= 31 and 1 <= sw <= 31 and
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
            nxt    = layers[idx + 1]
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


# Alias Tracking, Strided Root Selection & HW Capability Predicates --------------------------------

def _build_alias_map(layers: list[LayerIR]) -> tuple[dict[str, str], set[str]]:
    """Build zero-copy `FLATTEN_RESHAPE` parent map and set of roots with shape-changing views."""
    alias_parent: dict[str, str] = {}
    reshaped_roots: set[str]     = set()

    for ly in layers:
        if ly.op_type == OpType.FLATTEN_RESHAPE:
            r                     = _resolve_alias_root(alias_parent, ly.inputs[0])
            alias_parent[ly.output] = r
            if (ly.in_h * ly.in_w) != (ly.out_h * ly.out_w) or ly.in_c != ly.out_c:
                reshaped_roots.add(r)

    return alias_parent, reshaped_roots


def _compute_strided_roots(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
    input_name: str | list[str] | tuple[str, ...],
    output_name: str | list[str] | tuple[str, ...],
    hw_config: HardwareConfig,
    alias_parent: dict[str, str],
    reshaped_roots: set[str],
) -> set[str]:
    """Identify intermediate tensor roots eligible for A4 `STRIDED_OUT` (`align_up(C, tile_n)`)."""
    tn       = hw_config.tile_n
    io_roots = {
        _resolve_alias_root(alias_parent, n)
        for n in (*_as_name_tuple(input_name), *_as_name_tuple(output_name))
    }

    producers_by_root: dict[str, list[LayerIR]] = {}
    for ly in layers:
        if ly.op_type == OpType.FLATTEN_RESHAPE:
            continue
        producers_by_root.setdefault(_resolve_alias_root(alias_parent, ly.output), []).append(ly)

    strided_roots: set[str] = set()
    for rname, prods in producers_by_root.items():
        if rname in io_roots or rname in reshaped_roots:
            continue
        if len(prods) != 1:
            continue
        prod = prods[0]
        if prod.op_type in (OpType.GLOBAL_AVGPOOL2D, OpType.GLOBAL_MAXPOOL2D, OpType.ARGMAX):
            continue
        if tensors[prod.output].dtype not in (DType.INT8, DType.UINT8):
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
        h, w, c = tensors[prod.output].shape_nhwc
        if (h * w) > 1 and align_up(c, tn) > c:
            strided_roots.add(rname)

    return strided_roots


def _tensor_root_stride(cols: int, tile_n: int, is_strided: bool, is_pad64: bool = False) -> int:
    """Compute physical row byte stride for a tensor given `STRIDED` and `+64B` `PAD64` layout flags."""
    base = align_up(cols, tile_n) if is_strided else cols
    return anti_conflict_row_stride(base) if is_pad64 else base


def _is_direct_hw_gemm_consumer(layer: LayerIR, hw_config: HardwareConfig) -> bool:
    """Return True when `layer` reads `inputs[0]` directly as a 2D `[M, K]` matrix on `TileEngine`."""
    if layer.op_type not in (OpType.GEMM, OpType.CONV2D):
        return False
    if layer.w_dtype in (DType.INT4, DType.UINT4) and HWFeature.LOWBIT not in hw_config.features:
        return False
    if _linear_needs_pointwise(layer) and HWFeature.POINTWISE not in hw_config.features:
        return False
    if max(1, int(layer.group)) != 1:
        return False
    if layer.op_type == OpType.CONV2D:
        return (
            layer.kernel_shape == (1, 1) and
            layer.strides == (1, 1) and
            layer.pads == (0, 0, 0, 0) and
            layer.dilations == (1, 1)
        )
    return True


def _compute_tile_blocked_roots(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
    input_name: str | list[str] | tuple[str, ...],
    output_name: str | list[str] | tuple[str, ...],
    hw_config: HardwareConfig,
    alias_parent: dict[str, str],
    reshaped_roots: set[str],
    enabled: bool = True,
) -> set[str]:
    """Identify intermediate tensor roots eligible for `[ceil(M/TM), ceil(K/TK), TM, TK]` 256B tile-blocking."""
    if not enabled or hw_config.tile_n != hw_config.tile_k:
        return set()

    io_roots = {
        _resolve_alias_root(alias_parent, n)
        for n in (*_as_name_tuple(input_name), *_as_name_tuple(output_name))
    }
    has_lowbit = HWFeature.LOWBIT in hw_config.features
    has_pw     = HWFeature.POINTWISE in hw_config.features

    producers_by_root: dict[str, list[LayerIR]] = {}
    consumers_by_root: dict[str, list[tuple[LayerIR, int]]] = {}
    for ly in layers:
        if ly.op_type == OpType.FLATTEN_RESHAPE:
            continue
        producers_by_root.setdefault(_resolve_alias_root(alias_parent, ly.output), []).append(ly)
        for port_idx, inp in enumerate(ly.inputs):
            consumers_by_root.setdefault(_resolve_alias_root(alias_parent, inp), []).append((ly, port_idx))

    tile_blocked_roots: set[str] = set()
    for rname, prods in producers_by_root.items():
        if rname in io_roots or rname in reshaped_roots or len(prods) != 1:
            continue
        prod = prods[0]
        if prod.op_type not in (OpType.GEMM, OpType.CONV2D):
            continue
        if prod.w_dtype in (DType.INT4, DType.UINT4) and not has_lowbit:
            continue
        if _linear_needs_pointwise(prod) and not has_pw:
            continue
        if max(1, int(prod.group)) != 1:
            continue
        h, w, _ = tensors[prod.output].shape_nhwc
        if (h * w) <= 1:
            continue
        cons_list = consumers_by_root.get(rname, [])
        if not cons_list:
            continue
        if all(port_idx == 0 and _is_direct_hw_gemm_consumer(cons, hw_config) for cons, port_idx in cons_list):
            tile_blocked_roots.add(rname)

    return tile_blocked_roots


def _compute_pad64_roots(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
    input_name: str | list[str] | tuple[str, ...],
    output_name: str | list[str] | tuple[str, ...],
    hw_config: HardwareConfig,
    alias_parent: dict[str, str],
    reshaped_roots: set[str],
    strided_roots: set[str],
    tile_blocked_roots: set[str],
    enabled: bool = True,
) -> set[str]:
    """Identify intermediate tensor roots whose `$2^k$`/`512B` row stride gets `+64B` anti-conflict padding."""
    if not enabled:
        return set()

    tn       = hw_config.tile_n
    io_roots = {
        _resolve_alias_root(alias_parent, n)
        for n in (*_as_name_tuple(input_name), *_as_name_tuple(output_name))
    }

    producers_by_root: dict[str, list[LayerIR]] = {}
    consumers_by_root: dict[str, list[LayerIR]] = {}
    for ly in layers:
        if ly.op_type == OpType.FLATTEN_RESHAPE:
            continue
        producers_by_root.setdefault(_resolve_alias_root(alias_parent, ly.output), []).append(ly)
        for inp in ly.inputs:
            consumers_by_root.setdefault(_resolve_alias_root(alias_parent, inp), []).append(ly)

    pad64_roots: set[str] = set()
    for rname, prods in producers_by_root.items():
        if (
            rname in io_roots or
            rname in reshaped_roots or
            rname in tile_blocked_roots or
            len(prods) != 1
        ):
            continue
        prod = prods[0]
        if prod.op_type in (OpType.GLOBAL_AVGPOOL2D, OpType.GLOBAL_MAXPOOL2D, OpType.ARGMAX, OpType.CONV_TRANSPOSE2D):
            continue
        if tensors[prod.output].dtype not in (DType.INT8, DType.UINT8):
            continue
        if (
            prod.op_type == OpType.TRANSPOSE_2D and
            prod.transpose_subop == TRANSPOSE_SUBOP_MAT2D and
            HWFeature.TRANSFORMER in hw_config.features and
            align_up(prod.out_c, tn) < align_up(prod.out_c, hw_config.tile_m)
        ):
            continue
        if prod.op_type == OpType.CONV2D and prod.group > 1:
            if ((prod.out_c // prod.group) % tn) != 0:
                continue

        cons_list = consumers_by_root.get(rname, [])
        if any(
            c.op_type in (OpType.PAD, OpType.RESIZE_NEAREST, OpType.CONV_TRANSPOSE2D) or
            (c.op_type == OpType.CONCAT and c.concat_axis != 2) or
            (c.op_type == OpType.SLICE and c.slice_starts[2] == 0 and c.out_c == c.in_c)
            for c in cons_list
        ):
            continue

        h, w, c = tensors[prod.output].shape_nhwc
        base_s  = align_up(c, tn) if (rname in strided_roots) else c
        if (h * w) > 1 and needs_anti_conflict_pad64(base_s):
            pad64_roots.add(rname)

    return pad64_roots


def _conv_can_use_spatial_im2col(
    layer: LayerIR,
    src_is_strided: bool,
    hw_config: HardwareConfig,
    src_is_pad64: bool = False,
    src_is_tile_blocked: bool = False,
) -> bool:
    """Return True when a spatial `CONV2D` can execute via hardware `spatial_im2col` (0 scratch)."""
    if src_is_tile_blocked:
        return False
    if layer.op_type != OpType.CONV2D or HWFeature.SPATIAL2D not in hw_config.features:
        return False
    if layer.w_dtype in (DType.INT4, DType.UINT4) and HWFeature.LOWBIT not in hw_config.features:
        return False
    kh, kw       = layer.kernel_shape
    sh, sw       = layer.strides
    dh, dw       = layer.dilations
    pt, pl, _, _ = layer.pads
    if (kh, kw) == (1, 1) and (sh, sw) == (1, 1) and layer.pads == (0, 0, 0, 0) and (dh, dw) == (1, 1):
        return False
    if not (1 <= kh <= 31 and 1 <= kw <= 31 and 1 <= sh <= 31 and 1 <= sw <= 31 and 1 <= dh <= 15 and 1 <= dw <= 15):
        return False
    if pt > 255 or pl > 255 or layer.in_h > 65535 or layer.in_w > 65535 or layer.out_w > 65535:
        return False

    tk        = hw_config.tile_k
    tn        = hw_config.tile_n
    dma_bytes = hw_config.dma_bus_width // 8
    groups    = max(1, int(layer.group))
    c_in_g    = layer.in_c // groups
    if layer.group_size > 0 and (c_in_g % tk) != 0:
        return False
    s1_stride = _tensor_root_stride(layer.in_c, tn, src_is_strided, src_is_pad64)

    if (s1_stride % dma_bytes) != 0 or s1_stride < tk:
        return False
    if groups > 1 and (c_in_g % max(tk, dma_bytes)) != 0:
        return False
    if groups == 1 and align_up(c_in_g, tk) > s1_stride:
        return False

    c_k_pad  = align_up(c_in_g, tk)
    k_padded = kh * kw * c_k_pad
    return k_padded <= 65535


def _spatial_dw_or_pool_can_hw(
    layer: LayerIR,
    src_is_strided: bool,
    hw_config: HardwareConfig,
    src_is_pad64: bool = False,
) -> bool:
    """Return True when `DEPTHWISE_CONV2D` / `MAXPOOL2D` / `AVGPOOL2D` / `GLOBAL_*POOL2D` runs on HW."""
    if HWFeature.SPATIAL2D not in hw_config.features:
        return False
    pre_dt = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
    if (layer.in_dtype == DType.UINT8 or pre_dt == DType.UINT8 or layer.fused_lut) and (
        HWFeature.POINTWISE not in hw_config.features
    ):
        return False
    tn        = hw_config.tile_n
    dma_bytes = hw_config.dma_bus_width // 8
    s1_stride = _tensor_root_stride(layer.in_c, tn, src_is_strided, src_is_pad64)
    if (s1_stride % dma_bytes) != 0 or s1_stride < tn:
        return False
    if layer.in_h > 65535 or layer.in_w > 65535 or layer.out_w > 65535 or layer.in_c > 65535:
        return False
    if layer.op_type in (OpType.GLOBAL_AVGPOOL2D, OpType.GLOBAL_MAXPOOL2D):
        return True
    kh, kw       = layer.kernel_shape
    sh, sw       = layer.strides
    dh, dw       = layer.dilations
    pt, pl, _, _ = layer.pads
    return (
        1 <= kh <= 31 and 1 <= kw <= 31 and
        1 <= sh <= 31 and 1 <= sw <= 31 and
        1 <= dh <= 15 and 1 <= dw <= 15 and
        pt <= 255 and pl <= 255
    )


def _conv_or_gemm_needs_im2col(
    layer: LayerIR,
    src_is_strided: bool,
    hw_config: HardwareConfig,
    src_is_pad64: bool = False,
    src_is_tile_blocked: bool = False,
) -> bool:
    if layer.w_dtype in (DType.INT4, DType.UINT4) and HWFeature.LOWBIT not in hw_config.features:
        return False
    if src_is_tile_blocked:
        return False
    if _conv_can_use_spatial_im2col(layer, src_is_strided, hw_config, src_is_pad64=src_is_pad64):
        return False

    tk        = hw_config.tile_k
    tn        = hw_config.tile_n
    groups    = max(1, int(layer.group)) if layer.op_type == OpType.CONV2D else 1
    c_in_g    = layer.in_c // groups
    kh, kw    = layer.kernel_shape
    k_logical = (kh * kw * c_in_g) if layer.op_type == OpType.CONV2D else layer.in_c
    k_padded  = align_up(k_logical, tk)

    if layer.op_type == OpType.CONV2D:
        if (kh, kw) != (1, 1) or layer.strides != (1, 1) or layer.pads != (0, 0, 0, 0) or layer.dilations != (1, 1):
            return True
        if groups > 1:
            return (c_in_g % tk) != 0
    if k_logical == k_padded:
        return False
    s1_s = _tensor_root_stride(layer.in_c, tn, src_is_strided, src_is_pad64)
    if (src_is_strided or src_is_pad64) and groups == 1 and s1_s >= k_padded and (s1_s % (hw_config.dma_bus_width // 8)) == 0:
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
    tot_m      = batch * m_per
    b_cols     = layer.in_c if layer.transpose_b else layer.out_c
    b_rows_pb  = layer.out_c if layer.transpose_b else layer.in_c
    kv_rep     = max(1, int(layer.kv_head_repeat))
    b_batches  = 1 if layer.broadcast_in2 else max(1, batch // kv_rep)
    b_tot_rows = b_batches * b_rows_pb
    return batch, m_per, tot_m, b_cols, b_rows_pb, b_tot_rows


def _bmm_can_hw(
    layer: LayerIR,
    in1_strided: bool,
    in2_strided: bool,
    hw_config: HardwareConfig,
    in1_pad64: bool = False,
    in2_pad64: bool = False,
) -> bool:
    """Return True when `BATCHED_MATMUL` satisfies all `TileEngine` `BMM_DYN` hardware invariants."""
    if HWFeature.TRANSFORMER not in hw_config.features:
        return False
    tm, tn, tk = hw_config.tile_m, hw_config.tile_n, hw_config.tile_k
    dma_bytes  = hw_config.dma_bus_width // 8
    has_pw     = HWFeature.POINTWISE in hw_config.features
    b_dt       = layer.in2_dtype
    pre_dt     = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype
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
    k_padded  = align_up(layer.in_c, tk)
    n_padded  = align_up(layer.out_c, tn)
    m_pad_per = align_up(m_per, tm)
    if k_padded > 65535 or n_padded > 65535 or m_pad_per > 65535:
        return False

    s1_str = _tensor_root_stride(layer.in_c, tn, in1_strided, in1_pad64)
    if tot_m > 1 and ((s1_str % dma_bytes) != 0 or s1_str < k_padded):
        return False

    s2_str     = _tensor_root_stride(b_cols, tn, in2_strided, in2_pad64)
    b_min_s    = tk if layer.transpose_b else tn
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
    in1_pad64: bool = False,
    out_pad64: bool = False,
) -> bool:
    """Return True when `TRANSPOSE_2D` (`MAT2D` or `SWAP_MID`) runs on `TileEngine` hardware."""
    if layer.fused_lut:
        return False
    tm, tn    = hw_config.tile_m, hw_config.tile_n
    dma_bytes = hw_config.dma_bus_width // 8
    has_pw    = HWFeature.POINTWISE in hw_config.features
    has_tf    = HWFeature.TRANSFORMER in hw_config.features
    s1_str    = _tensor_root_stride(layer.in_c, tn, in1_strided, in1_pad64)
    dst_str   = _tensor_root_stride(layer.out_c, tn, out_strided, out_pad64)
    out_any_s = out_strided or out_pad64
    batch     = max(1, int(layer.batch_count))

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
        if out_any_s and ((dst_str % dma_bytes) != 0 or dst_str < align_up(layer.out_c, tm)):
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
        if (layer.in_c % dma_bytes) != 0 and not out_any_s:
            return False
        return True

    return False


def _gather_can_hw(
    layer: LayerIR,
    in1_strided: bool,
    out_strided: bool,
    hw_config: HardwareConfig,
    in1_pad64: bool = False,
    out_pad64: bool = False,
) -> bool:
    """Return True when `OpType.GATHER` runs on `DMA2DOpEngine` (`GATHER_ROWS`)."""
    if HWFeature.POINTWISE not in hw_config.features:
        return False
    tn        = hw_config.tile_n
    dma_bytes = hw_config.dma_bus_width // 8
    m_rows    = layer.out_h * layer.out_w
    row_bytes = align_up(layer.out_c, dma_bytes)
    v_rows    = layer.vocab_rows if layer.vocab_rows > 0 else (
        int(layer.weights_nhwc_i8.shape[0]) if layer.weights_nhwc_i8 is not None else (layer.in_h * layer.in_w)
    )
    if layer.out_c <= 0 or m_rows <= 0 or v_rows <= 0:
        return False
    dst_str   = _tensor_root_stride(layer.out_c, tn, out_strided, out_pad64)
    out_any_s = out_strided or out_pad64
    hw_out_s  = dst_str if out_any_s else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_bytes)
    if m_rows > 1 and ((hw_out_s % dma_bytes) != 0 or hw_out_s < row_bytes):
        return False
    if layer.weights_nhwc_i8 is None:
        s1_str = _tensor_root_stride(layer.in_c, tn, in1_strided, in1_pad64)
        if (s1_str % dma_bytes) != 0 or s1_str < row_bytes:
            return False
    return True


def _norm_or_softmax_can_hw(
    layer: LayerIR,
    in1_strided: bool,
    out_strided: bool,
    hw_config: HardwareConfig,
    in1_pad64: bool = False,
    out_pad64: bool = False,
) -> bool:
    """Return True when `LAYERNORM` / `RMSNORM` / `SOFTMAX` runs on `NormReduceEngine` hardware."""
    if HWFeature.TRANSFORMER not in hw_config.features or layer.fused_lut:
        return False
    tn        = hw_config.tile_n
    dma_bytes = hw_config.dma_bus_width // 8
    has_pw    = HWFeature.POINTWISE in hw_config.features
    if (layer.in_dtype == DType.UINT8 or layer.out_dtype == DType.UINT8) and not has_pw:
        return False
    if layer.in_dtype not in hw_config.supported_dtypes or layer.out_dtype not in hw_config.supported_dtypes:
        return False

    row_bytes     = align_up(layer.in_c, dma_bytes)
    m_rows        = layer.out_h * layer.out_w
    max_row_bytes = int(hw_config.norm_max_row_bytes)
    if layer.in_c <= 0 or layer.in_c != layer.out_c or m_rows <= 0 or row_bytes > max_row_bytes:
        return False

    s1_str     = _tensor_root_stride(layer.in_c, tn, in1_strided, in1_pad64)
    dst_str    = _tensor_root_stride(layer.out_c, tn, out_strided, out_pad64)
    out_any_s  = out_strided or out_pad64
    hw_out_str = dst_str if out_any_s else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_bytes)
    if m_rows > 1:
        if (s1_str % dma_bytes) != 0 or s1_str < row_bytes:
            return False
        if (hw_out_str % dma_bytes) != 0 or hw_out_str < row_bytes:
            return False
    return True


def _classify_layer_hw_io(
    layer: LayerIR,
    alias_parent: dict[str, str],
    strided_roots: set[str],
    pad64_roots: set[str],
    tile_blocked_roots: set[str],
    hw_config: HardwareConfig,
) -> tuple[bool, bool, float]:
    """Return `(inputs_pure_hw, output_pure_hw, traffic_weight)` for On-Chip Scratchpad eligibility."""
    tm, tn, tk    = hw_config.tile_m, hw_config.tile_n, hw_config.tile_k
    dma_bytes     = hw_config.dma_bus_width // 8
    has_pointwise = HWFeature.POINTWISE in hw_config.features
    has_spatial2d = HWFeature.SPATIAL2D in hw_config.features
    has_lowbit    = HWFeature.LOWBIT in hw_config.features

    if layer.op_type == OpType.FLATTEN_RESHAPE:
        return True, True, 0.0
    if layer.op_type == OpType.NOP:
        return True, True, 0.0
    if layer.op_type in (OpType.CONV_TRANSPOSE2D, OpType.ARGMAX):
        return False, False, 1.0

    r_in1     = _resolve_alias_root(alias_parent, layer.inputs[0])
    r_out     = _resolve_alias_root(alias_parent, layer.output)
    in1_str   = r_in1 in strided_roots
    in1_p64   = r_in1 in pad64_roots
    in1_tb    = r_in1 in tile_blocked_roots
    out_str   = r_out in strided_roots
    out_p64   = r_out in pad64_roots
    out_tb    = r_out in tile_blocked_roots
    out_any_s = out_str or out_p64 or out_tb
    s1_s      = _tensor_root_stride(layer.in_c, tn, in1_str, in1_p64)
    dst_s     = _tensor_root_stride(layer.out_c, tn, out_str, out_p64)
    m_rows    = layer.out_h * layer.out_w
    pre_dt    = layer.pre_lut_dtype if (layer.fused_lut and layer.pre_lut_dtype is not None) else layer.out_dtype

    if layer.op_type in (OpType.CONV2D, OpType.GEMM):
        is_w4    = layer.w_dtype in (DType.INT4, DType.UINT4)
        needs_pw = _linear_needs_pointwise(layer)
        can_hw   = ((not is_w4) or has_lowbit) and ((not needs_pw) or has_pointwise)
        if not can_hw:
            return False, False, 1.0
        groups       = max(1, int(layer.group)) if layer.op_type == OpType.CONV2D else 1
        c_out_g      = layer.out_c // groups
        n_pad_g      = align_up(c_out_g, tn)
        n_padded     = groups * n_pad_g
        use_sp       = _conv_can_use_spatial_im2col(layer, in1_str, hw_config, in1_p64, in1_tb)
        needs_im2col = (not use_sp) and _conv_or_gemm_needs_im2col(layer, in1_str, hw_config, in1_p64, in1_tb)
        needs_comp   = (groups > 1 and n_pad_g > c_out_g) or ((not out_any_s) and n_padded > layer.out_c and m_rows > 1)
        n_tiles      = max(1, n_padded // tn)
        return (not needs_im2col), (not needs_comp), float(n_tiles)

    if layer.op_type in (
        OpType.DEPTHWISE_CONV2D,
        OpType.MAXPOOL2D,
        OpType.AVGPOOL2D,
        OpType.GLOBAL_AVGPOOL2D,
        OpType.GLOBAL_MAXPOOL2D,
    ):
        if in1_tb or out_tb:
            return False, False, 1.0
        can_hw = has_spatial2d and _spatial_dw_or_pool_can_hw(layer, in1_str, hw_config, in1_p64)
        if not can_hw:
            return False, False, 1.0
        n_padded   = align_up(layer.out_c, tn)
        needs_comp = (not out_any_s) and n_padded > layer.out_c and m_rows > 1
        return True, (not needs_comp), 1.2

    if layer.op_type in (OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL):
        r_in2   = _resolve_alias_root(alias_parent, layer.inputs[1])
        in2_str = r_in2 in strided_roots
        in2_p64 = r_in2 in pad64_roots
        in2_tb  = r_in2 in tile_blocked_roots
        if in1_tb or in2_tb or out_tb or not has_pointwise:
            return False, False, 1.0
        s2_s     = _tensor_root_stride(layer.in_c, tn, in2_str, in2_p64)
        can_flat = (
            not layer.broadcast_in2 and
            not in1_str and not in2_str and not out_str and
            not in1_p64 and not in2_p64 and not out_p64
        )
        row_b      = align_up(layer.out_c, dma_bytes)
        can_row_hw = (
            (s1_s % dma_bytes == 0) and
            (layer.broadcast_in2 or (s2_s % dma_bytes == 0)) and
            (dst_s % dma_bytes == 0) and
            row_b <= s1_s and
            (layer.broadcast_in2 or row_b <= s2_s) and
            row_b <= dst_s
        )
        can_hw = can_row_hw or can_flat
        return can_hw, can_hw, 1.5

    if layer.op_type == OpType.LUT_ACT:
        if in1_tb or out_tb or not has_pointwise:
            return False, False, 1.0
        can_flat = (not in1_str) and (not out_str) and (not in1_p64) and (not out_p64)
        row_b    = align_up(layer.out_c, dma_bytes)
        can_row  = (s1_s % dma_bytes == 0) and (dst_s % dma_bytes == 0) and row_b <= s1_s and row_b <= dst_s
        can_hw   = can_row or can_flat
        return can_hw, can_hw, 1.0

    if layer.op_type == OpType.CONCAT:
        if in1_tb or out_tb or not has_pointwise:
            return False, False, 1.0
        if layer.concat_axis == 0:
            can_hw = (
                ((layer.aux_offset * layer.out_w * dst_s) % dma_bytes == 0) and
                (
                    (s1_s == dst_s == layer.in_c and ((layer.in_h * layer.in_w * layer.in_c) % dma_bytes == 0)) or
                    ((s1_s % dma_bytes == 0) and (dst_s % dma_bytes == 0) and align_up(layer.in_c, dma_bytes) <= dst_s)
                )
            )
        elif layer.concat_axis == 1:
            can_hw = (
                layer.in_h <= 65535 and s1_s == layer.in_c and dst_s == layer.out_c and
                ((layer.aux_offset * dst_s) % dma_bytes == 0) and
                ((layer.in_w * s1_s) % dma_bytes == 0) and
                ((layer.out_w * dst_s) % dma_bytes == 0)
            )
        else:
            can_hw = (
                (layer.aux_offset % dma_bytes == 0) and (s1_s % dma_bytes == 0) and (dst_s % dma_bytes == 0) and
                (
                    (layer.in_c % dma_bytes == 0) or
                    ((out_str or out_p64) and (layer.aux_offset + layer.in_c == layer.out_c) and
                     (layer.aux_offset + align_up(layer.in_c, dma_bytes) <= dst_s))
                )
            )
        return can_hw, can_hw, 1.0

    if layer.op_type == OpType.SLICE:
        if in1_tb or out_tb or not has_pointwise:
            return False, False, 1.0
        h0, w0, c0 = layer.slice_starts
        hs, ws, cs = layer.slice_steps
        can_hw     = False
        if (hs, ws, cs) == (1, 1, 1):
            if c0 == 0 and layer.out_c == layer.in_c and s1_s == dst_s:
                can_hw = (layer.out_h <= 65535) and ((s1_s % dma_bytes) == 0)
            elif h0 == 0 and w0 == 0 and layer.out_h == layer.in_h and layer.out_w == layer.in_w:
                row_b  = align_up(layer.out_c, dma_bytes)
                can_hw = (
                    (c0 % dma_bytes == 0) and (s1_s % dma_bytes == 0) and (dst_s % dma_bytes == 0) and
                    ((layer.out_c % dma_bytes == 0) or ((out_str or out_p64) and (c0 + row_b <= s1_s) and (row_b <= dst_s)))
                )
        return can_hw, can_hw, 1.0

    if layer.op_type == OpType.PAD:
        if in1_tb or out_tb or not has_pointwise or layer.pad_mode != PAD_MODE_CONSTANT:
            return False, False, 1.0
        pc0, pc1 = layer.pad_channels
        can_hw   = (pc0 == 0 and pc1 == 0 and layer.out_h <= 65535 and s1_s == dst_s and (s1_s % dma_bytes == 0))
        return can_hw, can_hw, 1.0

    if layer.op_type == OpType.RESIZE_NEAREST:
        if in1_tb or out_tb or not has_pointwise:
            return False, False, 1.0
        sh, sw = layer.resize_scales
        can_hw = (
            1 <= sh <= 15 and 1 <= sw <= 15 and layer.in_h <= 65535 and layer.in_w <= 65535 and
            s1_s == dst_s and (s1_s % dma_bytes == 0) and s1_s <= int(hw_config.resize_max_pixel_bytes)
        )
        return can_hw, can_hw, 1.0

    if layer.op_type == OpType.GATHER:
        if in1_tb or out_tb or (len(layer.inputs) > 1 and _resolve_alias_root(alias_parent, layer.inputs[1]) in tile_blocked_roots):
            return False, False, 1.0
        can_hw = _gather_can_hw(layer, in1_str, out_str, hw_config, in1_p64, out_p64)
        if not can_hw:
            return False, False, 1.0
        row_b      = align_up(layer.out_c, dma_bytes)
        hw_out_s   = dst_s if (out_str or out_p64) else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_b)
        needs_comp = (not out_any_s) and hw_out_s > layer.out_c and m_rows > 1
        return True, (not needs_comp), 1.2

    if layer.op_type == OpType.BATCHED_MATMUL:
        r_in2                                      = _resolve_alias_root(alias_parent, layer.inputs[1])
        batch, m_per, tot_m, b_cols, _, b_tot_rows = _bmm_dims(layer)
        in2_str                                    = (
            (r_in2 in strided_roots) or
            (b_tot_rows == 1 and align_up(b_cols, tn) > b_cols and (align_up(b_cols, tn) % dma_bytes) == 0)
        )
        in2_p64 = r_in2 in pad64_roots
        if in1_tb or (r_in2 in tile_blocked_roots) or out_tb:
            return False, False, 1.0
        can_hw = _bmm_can_hw(layer, in1_str, in2_str, hw_config, in1_p64, in2_p64)
        if not can_hw:
            return False, False, 1.0
        n_padded   = align_up(layer.out_c, tn)
        needs_comp = (not out_any_s) and n_padded > layer.out_c and tot_m > 1
        return True, (not needs_comp), float(max(1, n_padded // tn))

    if layer.op_type == OpType.TRANSPOSE_2D:
        if in1_tb or out_tb:
            return False, False, 1.0
        can_hw = _transpose_can_hw(layer, in1_str, out_str, hw_config, in1_p64, out_p64)
        if not can_hw:
            return False, False, 1.0
        if layer.transpose_subop == TRANSPOSE_SUBOP_MAT2D:
            m_r      = layer.out_c
            hw_out_s = (
                dst_s
                if ((out_str or out_p64) and dst_s >= align_up(m_r, tm) and (dst_s % dma_bytes) == 0)
                else align_up(m_r, tm)
            )
            tot_out    = max(1, int(layer.batch_count)) * layer.in_c
            needs_comp = (not out_any_s) and hw_out_s > m_r and tot_out > 1
            return True, (not needs_comp), 1.3
        return True, True, 1.2

    if layer.op_type in (OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX):
        if in1_tb or out_tb:
            return False, False, 1.0
        can_hw = _norm_or_softmax_can_hw(layer, in1_str, out_str, hw_config, in1_p64, out_p64)
        if not can_hw:
            return False, False, 1.0
        row_b      = align_up(layer.in_c, dma_bytes)
        hw_out_s   = dst_s if (out_str or out_p64) else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_b)
        needs_comp = (not out_any_s) and hw_out_s > layer.out_c and m_rows > 1
        return True, (not needs_comp), 1.3

    return False, False, 1.0


def _pack_liveness_pool(
    roots: list[str],
    birth: dict[str, int],
    death: dict[str, int],
    root_size: dict[str, int],
    inplace_parent: dict[str, str],
    onchip: bool = False,
    capacity_limit: int | None = None,
) -> tuple[dict[str, ArenaAllocation], int]:
    """Pack `roots` into `[0 .. arena_top)` (optionally bounded by `capacity_limit`) with liveness reuse."""
    space_id = int(AddrSpaceID.ONCHIP if onchip else AddrSpaceID.ARENA)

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

    if capacity_limit is not None:
        # Priority greedy packing for bounded On-Chip Scratchpad (`roots` already ordered by priority).
        placed: dict[str, ArenaAllocation] = {}
        raw_intervals: list[tuple[int, int, int, int]] = []  # (off, end, first_step, last_step)

        def _eff_span(r: str) -> tuple[int, int]:
            b_s, d_s = birth[r], death[r]
            for child, par in inplace_parent.items():
                cur = par
                while cur in inplace_parent:
                    cur = inplace_parent[cur]
                if cur == r:
                    d_s = max(d_s, death[child])
            return b_s, d_s

        for rname in roots:
            if rname in inplace_parent:
                continue
            req_sz = root_size[rname]
            if req_sz > capacity_limit:
                continue
            b_s, d_s = _eff_span(rname)
            # Collect overlapping already-placed byte intervals `[off, end)`.
            overlaps = sorted(
                (off, end)
                for off, end, fb, ld in raw_intervals
                if not (ld < b_s or d_s < fb)
            )
            cand_off = 0
            for ov_off, ov_end in overlaps:
                if cand_off + req_sz <= ov_off:
                    break
                if ov_end > cand_off:
                    cand_off = ov_end
            if cand_off + req_sz <= capacity_limit:
                raw_intervals.append((cand_off, cand_off + req_sz, b_s, d_s))
                placed[rname] = ArenaAllocation(
                    name       = rname,
                    offset     = cand_off,
                    size_bytes = req_sz,
                    first_step = birth[rname],
                    last_step  = death[rname],
                    onchip     = onchip,
                    space_id   = space_id,
                )

        # Propagate in-place residual children whose chain root was placed in the pool.
        for rname in roots:
            if rname not in inplace_parent:
                continue
            par = rname
            while par in inplace_parent:
                par = inplace_parent[par]
            if par in placed:
                placed[rname] = ArenaAllocation(
                    name       = rname,
                    offset     = placed[par].offset,
                    size_bytes = root_size[rname],
                    first_step = birth[rname],
                    last_step  = death[rname],
                    onchip     = onchip,
                    space_id   = space_id,
                )

        max_end = max((a.offset + a.size_bytes for a in placed.values()), default=0)
        return placed, max_end

    # Unbounded DDR Arena liveness packer.
    eff_death = dict(death)
    for child, par in inplace_parent.items():
        if child in roots and par in roots:
            cur = par
            while cur in inplace_parent and inplace_parent[cur] in roots:
                cur = inplace_parent[cur]
            eff_death[cur] = max(eff_death.get(cur, 0), death[child])

    primary_roots  = [r for r in roots if not (r in inplace_parent and inplace_parent[r] in roots)]
    roots_by_birth = sorted(primary_roots, key=lambda r: (birth[r], -root_size[r]))
    active: list[tuple[int, int, int]] = []  # (raw_off, sz, eff_last_step)
    free_blocks: list[tuple[int, int]] = []
    arena_top                          = 0
    allocs: dict[str, ArenaAllocation] = {}

    cur_step = -1
    for rname in roots_by_birth:
        b_step = birth[rname]
        if b_step > cur_step:
            cur_step   = b_step
            still_live = []
            for raw_off, sz, l_step in active:
                if l_step < cur_step:
                    free_blocks.append((raw_off, sz))
                else:
                    still_live.append((raw_off, sz, l_step))
            active      = still_live
            free_blocks = _coalesce_free(free_blocks)

        req_sz     = root_size[rname]
        chosen_idx = -1
        for i, (f_off, f_sz) in enumerate(free_blocks):
            if f_sz >= req_sz:
                chosen_idx = i
                break

        if chosen_idx >= 0:
            f_off, f_sz = free_blocks.pop(chosen_idx)
            alloc_off   = f_off
            if f_sz > req_sz:
                free_blocks.append((f_off + req_sz, f_sz - req_sz))
                free_blocks = _coalesce_free(free_blocks)
        else:
            alloc_off  = arena_top
            arena_top += req_sz

        allocs[rname] = ArenaAllocation(
            name       = rname,
            offset     = alloc_off,
            size_bytes = req_sz,
            first_step = birth[rname],
            last_step  = death[rname],
            onchip     = onchip,
            space_id   = space_id,
        )
        active.append((alloc_off, req_sz, eff_death[rname]))

    for rname in roots:
        if rname in allocs:
            continue
        par = rname
        while par in inplace_parent and inplace_parent[par] in roots:
            par = inplace_parent[par]
        allocs[rname] = ArenaAllocation(
            name       = rname,
            offset     = allocs[par].offset,
            size_bytes = root_size[rname],
            first_step = birth[rname],
            last_step  = death[rname],
            onchip     = onchip,
            space_id   = space_id,
        )

    return allocs, arena_top


# Static Liveness Arena Allocator ------------------------------------------------------------------

def _plan_static_arena(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
    input_name: str | list[str] | tuple[str, ...],
    output_name: str | list[str] | tuple[str, ...],
    hw_config: HardwareConfig,
    alias_parent: dict[str, str],
    strided_roots: set[str],
    pad64_roots: set[str] | None = None,
    tile_blocked_roots: set[str] | None = None,
    reshaped_roots: set[str] | None = None,
) -> tuple[dict[str, ArenaAllocation], int, int, int, int]:
    """Compute non-overlapping 64B-aligned static offsets across DDR Arena + On-Chip Scratchpad."""
    tm, tn, tk = hw_config.tile_m, hw_config.tile_n, hw_config.tile_k
    num_layers = len(layers)
    p64_roots  = set() if pad64_roots is None        else pad64_roots
    tb_roots   = set() if tile_blocked_roots is None else tile_blocked_roots
    rsh_roots  = set() if reshaped_roots is None     else reshaped_roots

    root_size: dict[str, int] = {}
    birth: dict[str, int]     = {}
    death: dict[str, int]     = {}

    in_names  = _as_name_tuple(input_name)
    out_names = _as_name_tuple(output_name)
    in_roots  = {_resolve_alias_root(alias_parent, n) for n in in_names}
    out_roots = {_resolve_alias_root(alias_parent, n) for n in out_names}
    io_roots  = in_roots | out_roots

    for in_n in in_names:
        in_r            = _resolve_alias_root(alias_parent, in_n)
        root_size[in_r] = max(
            root_size.get(in_r, 0),
            align_up(tensors[in_n].nbytes, LITENPU_ALIGN_BYTES),
        )
        birth[in_r] = 0
        death[in_r] = max(death.get(in_r, 0), 0)

    max_scratch_bytes = 0

    for idx, layer in enumerate(layers):
        step = idx + 1
        for inp in layer.inputs:
            r_in        = _resolve_alias_root(alias_parent, inp)
            death[r_in] = max(death.get(r_in, step), step)

        r_out = _resolve_alias_root(alias_parent, layer.output)
        if r_out not in birth:
            birth[r_out] = step
        death[r_out] = max(death.get(r_out, step), step)

        m_rows            = layer.out_h * layer.out_w
        out_is_strided    = r_out in strided_roots
        out_is_p64        = r_out in p64_roots
        out_is_tb         = r_out in tb_roots
        dst_stride        = _tensor_root_stride(layer.out_c, tn, out_is_strided, out_is_p64)
        logical_out_bytes = max(tensors[layer.output].nbytes, m_rows * dst_stride)

        if layer.op_type in (OpType.CONV2D, OpType.GEMM):
            r_in          = _resolve_alias_root(alias_parent, layer.inputs[0])
            in_is_strided = r_in in strided_roots
            in_is_p64     = r_in in p64_roots
            in_is_tb      = r_in in tb_roots
            src_s         = _tensor_root_stride(layer.in_c, tn, in_is_strided, in_is_p64)
            is_w4_lin     = layer.w_dtype in (DType.INT4, DType.UINT4)
            needs_pw_lin  = _linear_needs_pointwise(layer)
            can_hw_lin = (
                ((not is_w4_lin) or (HWFeature.LOWBIT in hw_config.features)) and
                ((not needs_pw_lin) or (HWFeature.POINTWISE in hw_config.features))
            )
            if not can_hw_lin:
                req_out         = align_up(logical_out_bytes, LITENPU_ALIGN_BYTES)
                in_req          = align_up((layer.in_h * layer.in_w) * src_s, LITENPU_ALIGN_BYTES)
                root_size[r_in] = max(root_size.get(r_in, 0), in_req)
            else:
                use_sp_im2col = _conv_can_use_spatial_im2col(layer, in_is_strided, hw_config, in_is_p64, in_is_tb)
                groups        = max(1, int(layer.group)) if layer.op_type == OpType.CONV2D else 1
                c_in_g        = layer.in_c // groups
                c_out_g       = layer.out_c // groups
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
                if out_is_tb:
                    req_out = align_up(m_pad * n_pad, LITENPU_ALIGN_BYTES)
                elif out_is_p64:
                    hw_out_span = ((m_pad - 1) * dst_stride + n_pad) if m_pad > 0 else 0
                    req_out     = align_up(max(logical_out_bytes, hw_out_span), LITENPU_ALIGN_BYTES)
                else:
                    req_out = align_up(max(logical_out_bytes, m_pad * n_pad), LITENPU_ALIGN_BYTES)

                needs_im2col = (not use_sp_im2col) and _conv_or_gemm_needs_im2col(
                    layer, in_is_strided, hw_config, in_is_p64, in_is_tb
                )
                if needs_im2col:
                    max_scratch_bytes = max(max_scratch_bytes, align_up(m_pad * k_pad, LITENPU_ALIGN_BYTES))
                    in_req            = align_up((layer.in_h * layer.in_w) * src_s, LITENPU_ALIGN_BYTES)
                    root_size[r_in]   = max(root_size.get(r_in, 0), in_req)
                elif use_sp_im2col:
                    in_req          = align_up((layer.in_h * layer.in_w) * src_s, LITENPU_ALIGN_BYTES)
                    root_size[r_in] = max(root_size.get(r_in, 0), in_req)
                elif in_is_tb:
                    in_req          = align_up(m_pad * k_pad, LITENPU_ALIGN_BYTES)
                    root_size[r_in] = max(root_size.get(r_in, 0), in_req)
                else:
                    in_span         = ((m_pad - 1) * max(src_s, k_pad) + k_pad) if m_pad > 0 else 0
                    in_req          = align_up(max(m_rows * src_s, in_span), LITENPU_ALIGN_BYTES)
                    root_size[r_in] = max(root_size.get(r_in, 0), in_req)
        elif layer.op_type in (
            OpType.DEPTHWISE_CONV2D,
            OpType.MAXPOOL2D,
            OpType.AVGPOOL2D,
            OpType.GLOBAL_AVGPOOL2D,
            OpType.GLOBAL_MAXPOOL2D,
        ):
            r_in      = _resolve_alias_root(alias_parent, layer.inputs[0])
            in_is_str = r_in in strided_roots
            in_is_p64 = r_in in p64_roots
            if _spatial_dw_or_pool_can_hw(layer, in_is_str, hw_config, in_is_p64):
                m_pad           = align_up(m_rows, tm)
                n_pad           = align_up(layer.out_c, tn)
                out_s           = dst_stride if out_is_p64 else n_pad
                hw_span         = ((m_pad - 1) * out_s + n_pad) if m_pad > 0 else 0
                req_out         = align_up(max(logical_out_bytes, hw_span), LITENPU_ALIGN_BYTES)
                src_s           = _tensor_root_stride(layer.in_c, tn, in_is_str, in_is_p64)
                in_req          = align_up((layer.in_h * layer.in_w) * src_s, LITENPU_ALIGN_BYTES)
                root_size[r_in] = max(root_size.get(r_in, 0), in_req)
            else:
                req_out = align_up(logical_out_bytes, LITENPU_ALIGN_BYTES)
        elif layer.op_type == OpType.BATCHED_MATMUL:
            dma_bytes                                  = hw_config.dma_bus_width // 8
            r_in1                                      = _resolve_alias_root(alias_parent, layer.inputs[0])
            r_in2                                      = _resolve_alias_root(alias_parent, layer.inputs[1])
            batch, m_per, tot_m, b_cols, _, b_tot_rows = _bmm_dims(layer)
            in1_strided                                = r_in1 in strided_roots
            in1_p64                                    = r_in1 in p64_roots
            in2_strided                                = (
                (r_in2 in strided_roots) or
                (b_tot_rows == 1 and align_up(b_cols, tn) > b_cols and (align_up(b_cols, tn) % dma_bytes) == 0)
            )
            in2_p64 = r_in2 in p64_roots
            s1_s    = _tensor_root_stride(layer.in_c, tn, in1_strided, in1_p64)
            s2_s    = _tensor_root_stride(b_cols, tn, in2_strided, in2_p64)
            if _bmm_can_hw(layer, in1_strided, in2_strided, hw_config, in1_p64, in2_p64):
                k_pad            = align_up(layer.in_c, tk)
                n_pad            = align_up(layer.out_c, tn)
                b_tail           = k_pad if layer.transpose_b else n_pad
                out_s            = dst_stride if out_is_p64 else n_pad
                in1_req          = align_up(((tot_m - 1) * s1_s + k_pad) if tot_m > 0 else 0, LITENPU_ALIGN_BYTES)
                in2_req          = align_up(((b_tot_rows - 1) * s2_s + b_tail) if b_tot_rows > 0 else 0, LITENPU_ALIGN_BYTES)
                req_out          = align_up(max(logical_out_bytes, batch * align_up(m_per, tm) * out_s), LITENPU_ALIGN_BYTES)
                root_size[r_in1] = max(root_size.get(r_in1, 0), in1_req)
                root_size[r_in2] = max(root_size.get(r_in2, 0), in2_req)
            else:
                root_size[r_in1] = max(root_size.get(r_in1, 0), align_up(tot_m * s1_s, LITENPU_ALIGN_BYTES))
                root_size[r_in2] = max(root_size.get(r_in2, 0), align_up(b_tot_rows * s2_s, LITENPU_ALIGN_BYTES))
                req_out          = align_up(logical_out_bytes, LITENPU_ALIGN_BYTES)
        elif layer.op_type == OpType.TRANSPOSE_2D:
            dma_bytes   = hw_config.dma_bus_width // 8
            r_in1       = _resolve_alias_root(alias_parent, layer.inputs[0])
            in1_strided = r_in1 in strided_roots
            in1_p64     = r_in1 in p64_roots
            s1_s        = _tensor_root_stride(layer.in_c, tn, in1_strided, in1_p64)
            batch       = max(1, int(layer.batch_count))
            if _transpose_can_hw(layer, in1_strided, out_is_strided, hw_config, in1_p64, out_is_p64):
                if layer.transpose_subop == TRANSPOSE_SUBOP_MAT2D:
                    m_r, n_c = layer.out_c, layer.in_c
                    hw_out_s = (
                        dst_stride
                        if ((out_is_strided or out_is_p64) and dst_stride >= align_up(m_r, tm) and (dst_stride % dma_bytes) == 0)
                        else align_up(m_r, tm)
                    )
                    in1_req          = align_up((batch * m_r - 1) * s1_s + align_up(n_c, tn), LITENPU_ALIGN_BYTES)
                    req_out          = align_up(max(logical_out_bytes, batch * n_c * hw_out_s), LITENPU_ALIGN_BYTES)
                    root_size[r_in1] = max(root_size.get(r_in1, 0), in1_req)
                else:
                    d1, d2           = layer.out_w, layer.in_w
                    row_b            = align_up(layer.in_c, dma_bytes)
                    in1_req          = align_up((batch * d1 * d2 - 1) * s1_s + row_b, LITENPU_ALIGN_BYTES)
                    req_out          = align_up(max(logical_out_bytes, (batch * d2 * d1 - 1) * dst_stride + row_b), LITENPU_ALIGN_BYTES)
                    root_size[r_in1] = max(root_size.get(r_in1, 0), in1_req)
            else:
                req_out = align_up(logical_out_bytes, LITENPU_ALIGN_BYTES)
        elif layer.op_type in (OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX):
            dma_bytes   = hw_config.dma_bus_width // 8
            r_in1       = _resolve_alias_root(alias_parent, layer.inputs[0])
            in1_strided = r_in1 in strided_roots
            in1_p64     = r_in1 in p64_roots
            s1_s        = _tensor_root_stride(layer.in_c, tn, in1_strided, in1_p64)
            if _norm_or_softmax_can_hw(layer, in1_strided, out_is_strided, hw_config, in1_p64, out_is_p64):
                row_b            = align_up(layer.in_c, dma_bytes)
                hw_out_s         = dst_stride if (out_is_strided or out_is_p64) else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_b)
                in1_req          = align_up((m_rows - 1) * s1_s + row_b, LITENPU_ALIGN_BYTES)
                req_out          = align_up(max(logical_out_bytes, (m_rows - 1) * hw_out_s + row_b), LITENPU_ALIGN_BYTES)
                root_size[r_in1] = max(root_size.get(r_in1, 0), in1_req)
            else:
                req_out = align_up(logical_out_bytes, LITENPU_ALIGN_BYTES)
        elif layer.op_type == OpType.GATHER:
            dma_bytes   = hw_config.dma_bus_width // 8
            r_in1       = _resolve_alias_root(alias_parent, layer.inputs[0])
            in1_strided = r_in1 in strided_roots
            in1_p64     = r_in1 in p64_roots
            can_hw_g    = _gather_can_hw(layer, in1_strided, out_is_strided, hw_config, in1_p64, out_is_p64)
            row_b       = align_up(layer.out_c, dma_bytes)
            idx_req     = align_up(align_up(m_rows * 4, dma_bytes) if can_hw_g else (m_rows * 4), LITENPU_ALIGN_BYTES)
            if layer.weights_nhwc_i8 is not None:
                root_size[r_in1] = max(root_size.get(r_in1, 0), idx_req)
            else:
                s1_s    = _tensor_root_stride(layer.in_c, tn, in1_strided, in1_p64)
                v_rows  = max(1, layer.vocab_rows if layer.vocab_rows > 0 else (layer.in_h * layer.in_w))
                tbl_req = align_up((v_rows - 1) * s1_s + (row_b if can_hw_g else layer.out_c), LITENPU_ALIGN_BYTES)
                root_size[r_in1] = max(root_size.get(r_in1, 0), tbl_req)
                if len(layer.inputs) > 1:
                    r_in2            = _resolve_alias_root(alias_parent, layer.inputs[1])
                    root_size[r_in2] = max(root_size.get(r_in2, 0), idx_req)
            if can_hw_g:
                hw_out_s = dst_stride if (out_is_strided or out_is_p64) else (align_up(layer.out_c, max(tn, dma_bytes)) if m_rows > 1 else row_b)
                req_out  = align_up(max(logical_out_bytes, (m_rows - 1) * hw_out_s + row_b), LITENPU_ALIGN_BYTES)
            else:
                req_out = align_up(logical_out_bytes, LITENPU_ALIGN_BYTES)
        else:
            req_out = align_up(logical_out_bytes, LITENPU_ALIGN_BYTES)

        root_size[r_out] = max(root_size.get(r_out, 0), req_out)

    for out_n in out_names:
        out_r = _resolve_alias_root(alias_parent, out_n)
        if out_r not in birth:
            birth[out_r] = 0
        if out_r not in root_size:
            root_size[out_r] = align_up(tensors[out_n].nbytes, LITENPU_ALIGN_BYTES)
        death[out_r] = num_layers + 1

    # Analyze pure-HW eligibility, traffic score, and safe in-place residual `ElemwiseAdd` reuse.
    root_pure_hw: dict[str, bool]   = {r: (r not in io_roots) for r in birth}
    root_traffic: dict[str, float]  = {r: 0.0 for r in birth}
    inplace_cand: dict[str, str]    = {}
    prod_count: dict[str, int]      = {}

    for ly in layers:
        if ly.op_type == OpType.FLATTEN_RESHAPE:
            continue
        r_o = _resolve_alias_root(alias_parent, ly.output)
        prod_count[r_o] = prod_count.get(r_o, 0) + 1

    for idx, ly in enumerate(layers):
        step = idx + 1
        in_ok, out_ok, weight = _classify_layer_hw_io(
            ly, alias_parent, strided_roots, p64_roots, tb_roots, hw_config
        )
        r_o = _resolve_alias_root(alias_parent, ly.output)
        if not out_ok:
            root_pure_hw[r_o] = False
        root_traffic[r_o] = root_traffic.get(r_o, 0.0) + float(root_size.get(r_o, 64)) * weight

        for inp in ly.inputs:
            r_i = _resolve_alias_root(alias_parent, inp)
            if not in_ok:
                root_pure_hw[r_i] = False
            root_traffic[r_i] = root_traffic.get(r_i, 0.0) + float(root_size.get(r_i, 64)) * weight

        # In-place residual `ElemwiseAdd` streamlining: overwrite dying main branch `r_in1` in place!
        if (
            ly.op_type == OpType.ELEMWISE_ADD and
            not ly.broadcast_in2 and
            in_ok and out_ok and
            prod_count.get(r_o, 0) == 1
        ):
            r_in1 = _resolve_alias_root(alias_parent, ly.inputs[0])
            r_in2 = _resolve_alias_root(alias_parent, ly.inputs[1])
            s1_st = _tensor_root_stride(ly.in_c, tn, r_in1 in strided_roots, r_in1 in p64_roots)
            ds_st = _tensor_root_stride(ly.out_c, tn, r_o in strided_roots, r_o in p64_roots)
            if (
                r_in1 not in io_roots and
                r_in1 not in (r_in2, r_o) and
                r_o not in io_roots and
                r_in1 not in rsh_roots and r_o not in rsh_roots and
                r_in1 not in tb_roots and r_o not in tb_roots and
                birth.get(r_o) == step and
                death.get(r_in1) == step and
                s1_st == ds_st and
                root_size.get(r_in1) == root_size.get(r_o)
            ):
                inplace_cand[r_o] = r_in1

    onchip_cap                        = int(hw_config.onchip_arena_bytes)
    onchip_allocs: dict[str, ArenaAllocation] = {}
    onchip_bytes_used                 = 0

    if onchip_cap > 0:
        eligible = [
            r for r in birth
            if root_pure_hw.get(r, False) and root_size[r] <= onchip_cap
        ]
        # Keep in-place child paired with its parent only when both are pure-HW eligible.
        onchip_inplace = {
            ch: par for ch, par in inplace_cand.items()
            if ch in eligible and par in eligible
        }
        eligible_sorted = sorted(
            eligible,
            key=lambda r: (
                -root_traffic.get(r, 0.0) / float(max(64, root_size[r])),
                birth[r],
                r,
            ),
        )
        onchip_allocs, raw_onchip_end = _pack_liveness_pool(
            eligible_sorted,
            birth          = birth,
            death          = death,
            root_size      = root_size,
            inplace_parent = onchip_inplace,
            onchip         = True,
            capacity_limit = onchip_cap,
        )
        onchip_bytes_used = align_up(raw_onchip_end, LITENPU_ALIGN_BYTES)

    ddr_roots = [r for r in birth if r not in onchip_allocs]
    ddr_inplace = {
        ch: par for ch, par in inplace_cand.items()
        if ch in ddr_roots and par in ddr_roots
    }
    ddr_allocs, arena_top = _pack_liveness_pool(
        ddr_roots,
        birth          = birth,
        death          = death,
        root_size      = root_size,
        inplace_parent = ddr_inplace,
        onchip         = False,
        capacity_limit = None,
    )

    root_allocs = {**ddr_allocs, **onchip_allocs}
    all_allocs: dict[str, ArenaAllocation] = {}
    for tname in tensors:
        r = _resolve_alias_root(alias_parent, tname)
        if r in root_allocs:
            ra = root_allocs[r]
            all_allocs[tname] = ArenaAllocation(
                name       = tname,
                offset     = ra.offset,
                size_bytes = ra.size_bytes,
                first_step = ra.first_step,
                last_step  = ra.last_step,
                onchip     = ra.onchip,
                space_id   = ra.space_id,
            )

    scratch_offset    = arena_top if max_scratch_bytes > 0 else 0
    total_arena_bytes = align_up(max(LITENPU_ALIGN_BYTES, arena_top + max_scratch_bytes), LITENPU_ALIGN_BYTES)
    return all_allocs, total_arena_bytes, scratch_offset, max_scratch_bytes, onchip_bytes_used
