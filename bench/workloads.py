#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Parametric synthetic `.pkg.bin` microbenchmarks & Phase 1–4 QDQ ONNX suites for silicon profiling."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from litenpu.common import (
    LITENPU_PKG_ABI_VERSION,
    LITENPU_ALIGN_BYTES,
    LITENPU_PKG_MAGIC,
    SUBFLAG_STRIDED_IN2,
    ActType,
    ChannelEpilogue,
    DType,
    HWFeature,
    HardwareConfig,
    LayerDesc,
    LayerFlags,
    OpType,
    PackageHeader,
    QuantScheme,
    align_up,
    compute_crc32,
    pack_package_flags,
    pack_int4_nibbles,
    quantize_multiplier,
)
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.frontend_onnx import (
    quantize_input_nchw_to_nhwc,
    quantize_input_sequence,
)
from litenpu.compiler.lowering import pack_weights_nhwc_to_tiles
from litenpu.compiler.packer import (
    compile_onnx_to_package,
    compute_layer_ops,
    parse_package,
    serialize_package,
)


# Workload Descriptors -----------------------------------------------------------------------------

@dataclass
class BenchWorkload:
    """Self-contained compiled `.pkg.bin` workload + deterministic input vector for HW profiling."""
    name:        str
    category:    str
    description: str
    pkg_bytes:   bytes
    input_i8:    np.ndarray
    extra_meta:  dict = field(default_factory=dict)


@dataclass
class OperatorBenchPair:
    """Matched Hardware (`TileEngine` / sub-engine) vs VexRiscv CPU fallback microbenchmark pair."""
    op_id:            str
    group:            str
    description:      str
    hw_workload:      BenchWorkload
    cpu_workload:     BenchWorkload
    ddr_bytes_moved:  int = 0
    extra_variants:   list[BenchWorkload] = field(default_factory=list)


# Low-Level Package Builder Helpers ----------------------------------------------------------------

def assemble_custom_pkg(
    *,
    layers: list[LayerDesc],
    weights_blob: bytes,
    epilogue_blob: bytes,
    arena_bytes: int,
    input_offset: int,
    input_bytes: int,
    output_offset: int,
    output_bytes: int,
    hw_cfg: HardwareConfig,
    input_zp: int = 0,
    output_zp: int = 0,
    required_features: HWFeature | int = 0,
    input_dtype: DType = DType.INT8,
    output_dtype: DType = DType.INT8,
) -> bytes:
    """Pack a custom single- or multi-layer `LayerDesc` list into a valid 64B-aligned `litenpu_pkg.bin`."""
    layers_bytes = b"".join(d.pack() for d in layers)
    layers_end   = PackageHeader.SIZE_BYTES + len(layers_bytes)

    weights_off  = align_up(layers_end, LITENPU_ALIGN_BYTES)
    pad_layers   = b"\x00" * (weights_off - layers_end)

    epi_off      = align_up(weights_off + len(weights_blob), LITENPU_ALIGN_BYTES)
    pad_weights  = b"\x00" * (epi_off - (weights_off + len(weights_blob)))

    raw_end      = epi_off + len(epilogue_blob)
    aligned_end  = align_up(raw_end, LITENPU_ALIGN_BYTES)
    pad_end      = b"\x00" * (aligned_end - raw_end)

    payload = layers_bytes + pad_layers + weights_blob + pad_weights + epilogue_blob + pad_end
    hdr = PackageHeader(
        magic           = LITENPU_PKG_MAGIC,
        abi_version     = LITENPU_PKG_ABI_VERSION,
        flags           = pack_package_flags(int(required_features) & 0xFF, int(hw_cfg.simd_k)),
        num_layers      = len(layers),
        arena_bytes     = align_up(arena_bytes, LITENPU_ALIGN_BYTES),
        input_offset    = input_offset,
        input_bytes     = input_bytes,
        output_offset   = output_offset,
        output_bytes    = output_bytes,
        tile_m          = hw_cfg.tile_m,
        tile_n          = hw_cfg.tile_n,
        tile_k          = hw_cfg.tile_k,
        reserved_u8     = 0,
        input_dtype     = int(input_dtype),
        output_dtype    = int(output_dtype),
        input_zp        = input_zp,
        output_zp       = output_zp,
        weights_offset  = weights_off,
        weights_bytes   = len(weights_blob),
        epilogue_offset = epi_off,
        epilogue_bytes  = len(epilogue_blob),
        payload_crc32   = compute_crc32(payload),
    )
    return hdr.pack() + payload


def build_gemm_microbench(
    *,
    name: str,
    category: str,
    m_rows: int,
    n_cols: int,
    k_cols: int,
    hw_cfg: HardwareConfig,
    seed: int = 101,
    description: str = "",
) -> BenchWorkload:
    """Build a single-layer INT8 GEMM `[m_rows, k_cols] x [n_cols, k_cols]^T -> [m_rows, n_cols]`."""
    rng    = np.random.default_rng(seed)
    in_zp  = -12
    out_zp = -4
    tm, tn, tk, sk = hw_cfg.tile_m, hw_cfg.tile_n, hw_cfg.tile_k, hw_cfg.simd_k

    m_pad = align_up(m_rows, tm)
    w_i8  = rng.integers(-48, 48, size=(n_cols, k_cols), dtype=np.int8)
    b_i32 = rng.integers(-1024, 1024, size=(n_cols,), dtype=np.int32)
    w_packed, n_pad, k_pad = pack_weights_nhwc_to_tiles(w_i8, tn, tk, sk)

    w_raw  = w_packed.tobytes()
    w_blob = w_raw + b"\x00" * (align_up(len(w_raw), LITENPU_ALIGN_BYTES) - len(w_raw))

    eff_b = np.zeros((n_pad,), dtype=np.int32)
    mult  = np.zeros((n_pad,), dtype=np.int32)
    rsh   = np.zeros((n_pad,), dtype=np.uint8)

    w_sum = w_i8.astype(np.int32).sum(axis=1)
    eff_b[:n_cols] = b_i32 - in_zp * w_sum
    m_arr, r_arr   = quantize_multiplier(rng.uniform(0.002, 0.015, size=(n_cols,)))
    mult[:n_cols]  = m_arr
    rsh[:n_cols]   = r_arr

    epi_raw  = b"".join(ChannelEpilogue(int(eff_b[c]), int(mult[c]), int(rsh[c])).pack() for c in range(n_pad))
    epi_blob = epi_raw + b"\x00" * (align_up(len(epi_raw), LITENPU_ALIGN_BYTES) - len(epi_raw))

    needs_pad = (k_cols != k_pad)
    flags     = LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ
    if needs_pad:
        flags |= LayerFlags.IM2COL_NEEDED

    in_bytes  = m_rows * k_cols
    out_bytes = m_rows * n_cols
    in_off    = 0
    out_off   = align_up(max(in_bytes, m_pad * k_pad if not needs_pad else in_bytes), LITENPU_ALIGN_BYTES)
    hw_out_sz = align_up(m_pad * n_pad, LITENPU_ALIGN_BYTES)
    scr_off   = align_up(out_off + hw_out_sz, LITENPU_ALIGN_BYTES) if needs_pad else 0
    arena_sz  = align_up((scr_off + m_pad * k_pad) if needs_pad else (out_off + hw_out_sz), LITENPU_ALIGN_BYTES)

    out_dtype_field = (int(QuantScheme.PER_CHANNEL_SYM) << 8) | int(DType.INT8)
    layer = LayerDesc(
        op_type          = int(OpType.GEMM),
        act_type         = int(ActType.RELU),
        in_dtype         = int(DType.INT8),
        w_dtype          = int(DType.INT8),
        out_dtype        = out_dtype_field,
        flags            = int(flags),
        in_h             = m_rows,
        in_w             = 1,
        in_c             = k_cols,
        out_h            = m_rows,
        out_w            = 1,
        out_c            = n_cols,
        m_padded         = m_pad,
        n_padded         = n_pad,
        k_padded         = k_pad,
        in_arena_off     = in_off,
        in2_arena_off    = scr_off,
        out_arena_off    = out_off,
        weight_pkg_off   = 0,
        epilogue_pkg_off = 0,
        clamp_min        = out_zp,
        clamp_max        = 127,
        in_zp            = in_zp,
        out_zp           = out_zp,
    )
    pkg_bytes = assemble_custom_pkg(
        layers        = [layer],
        weights_blob  = w_blob,
        epilogue_blob = epi_blob,
        arena_bytes   = arena_sz,
        input_offset  = in_off,
        input_bytes   = in_bytes,
        output_offset = out_off,
        output_bytes  = out_bytes,
        hw_cfg        = hw_cfg,
        input_zp      = in_zp,
        output_zp     = out_zp,
    )
    x_i8 = rng.integers(-128, 128, size=(in_bytes,), dtype=np.int8)
    ops  = compute_layer_ops([layer], tile_m=tm)
    return BenchWorkload(
        name        = name,
        category    = category,
        description = description or f"GEMM M={m_rows} N={n_cols} K={k_cols} (pad={m_pad}x{n_pad}x{k_pad})",
        pkg_bytes   = pkg_bytes,
        input_i8    = x_i8,
        extra_meta  = {
            "m_logical": m_rows, "n_logical": n_cols, "k_logical": k_cols,
            "m_padded": m_pad,   "n_padded": n_pad,   "k_padded": k_pad,
            "needs_im2col_pad": needs_pad,
            "needs_compact":    n_pad > n_cols,
            **ops,
        },
    )


def build_conv2d_microbench(
    *,
    name: str,
    category: str,
    in_h: int,
    in_w: int,
    in_c: int,
    out_c: int,
    kh: int,
    kw: int,
    stride: int,
    pad: int,
    hw_cfg: HardwareConfig,
    seed: int = 202,
    description: str = "",
) -> BenchWorkload:
    """Build a single-layer INT8 Conv2D `[in_h, in_w, in_c] -> [out_h, out_w, out_c]`."""
    rng    = np.random.default_rng(seed)
    in_zp  = -16
    out_zp = -8
    tm, tn, tk, sk = hw_cfg.tile_m, hw_cfg.tile_n, hw_cfg.tile_k, hw_cfg.simd_k

    out_h     = (in_h + 2 * pad - kh) // stride + 1
    out_w     = (in_w + 2 * pad - kw) // stride + 1
    m_logical = out_h * out_w
    k_logical = kh * kw * in_c
    m_pad     = align_up(m_logical, tm)

    w_i8  = rng.integers(-40, 40, size=(out_c, k_logical), dtype=np.int8)
    b_i32 = rng.integers(-1024, 1024, size=(out_c,), dtype=np.int32)
    w_packed, n_pad, k_pad = pack_weights_nhwc_to_tiles(w_i8, tn, tk, sk)

    w_raw  = w_packed.tobytes()
    w_blob = w_raw + b"\x00" * (align_up(len(w_raw), LITENPU_ALIGN_BYTES) - len(w_raw))

    eff_b = np.zeros((n_pad,), dtype=np.int32)
    mult  = np.zeros((n_pad,), dtype=np.int32)
    rsh   = np.zeros((n_pad,), dtype=np.uint8)

    eff_b[:out_c] = b_i32 - in_zp * w_i8.astype(np.int32).sum(axis=1)
    m_arr, r_arr  = quantize_multiplier(rng.uniform(0.002, 0.012, size=(out_c,)))
    mult[:out_c]  = m_arr
    rsh[:out_c]   = r_arr

    epi_raw  = b"".join(ChannelEpilogue(int(eff_b[c]), int(mult[c]), int(rsh[c])).pack() for c in range(n_pad))
    epi_blob = epi_raw + b"\x00" * (align_up(len(epi_raw), LITENPU_ALIGN_BYTES) - len(epi_raw))

    needs_im2col = (kh != 1) or (kw != 1) or (stride != 1) or (pad != 0) or (k_logical != k_pad)
    flags        = LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ
    if needs_im2col:
        flags |= LayerFlags.IM2COL_NEEDED

    in_bytes  = in_h * in_w * in_c
    out_bytes = out_h * out_w * out_c
    in_off    = 0
    in_alloc  = align_up(max(in_bytes, 0 if needs_im2col else m_pad * k_pad), LITENPU_ALIGN_BYTES)
    out_off   = in_alloc
    hw_out_sz = align_up(m_pad * n_pad, LITENPU_ALIGN_BYTES)
    scr_off   = align_up(out_off + hw_out_sz, LITENPU_ALIGN_BYTES) if needs_im2col else 0
    arena_sz  = align_up((scr_off + m_pad * k_pad) if needs_im2col else (out_off + hw_out_sz), LITENPU_ALIGN_BYTES)

    out_dtype_field = (int(QuantScheme.PER_CHANNEL_SYM) << 8) | int(DType.INT8)
    layer = LayerDesc(
        op_type          = int(OpType.CONV2D),
        act_type         = int(ActType.RELU),
        in_dtype         = int(DType.INT8),
        w_dtype          = int(DType.INT8),
        out_dtype        = out_dtype_field,
        flags            = int(flags),
        in_h             = in_h,
        in_w             = in_w,
        in_c             = in_c,
        out_h            = out_h,
        out_w            = out_w,
        out_c            = out_c,
        m_padded         = m_pad,
        n_padded         = n_pad,
        k_padded         = k_pad,
        kernel_packed    = LayerDesc.pack_kernel(kh, kw, stride, stride),
        in_arena_off     = in_off,
        in2_arena_off    = scr_off,
        out_arena_off    = out_off,
        weight_pkg_off   = 0,
        epilogue_pkg_off = 0,
        pads_packed      = LayerDesc.pack_pads(pad, pad, pad, pad),
        clamp_min        = out_zp,
        clamp_max        = 127,
        in_zp            = in_zp,
        out_zp           = out_zp,
    )
    pkg_bytes = assemble_custom_pkg(
        layers        = [layer],
        weights_blob  = w_blob,
        epilogue_blob = epi_blob,
        arena_bytes   = arena_sz,
        input_offset  = in_off,
        input_bytes   = in_bytes,
        output_offset = out_off,
        output_bytes  = out_bytes,
        hw_cfg        = hw_cfg,
        input_zp      = in_zp,
        output_zp     = out_zp,
    )
    x_i8 = rng.integers(-128, 128, size=(in_bytes,), dtype=np.int8)
    ops  = compute_layer_ops([layer], tile_m=tm)
    return BenchWorkload(
        name        = name,
        category    = category,
        description = description or f"Conv{kh}x{kw} {in_h}x{in_w}x{in_c}->{out_h}x{out_w}x{out_c} (s={stride},p={pad})",
        pkg_bytes   = pkg_bytes,
        input_i8    = x_i8,
        extra_meta  = {
            "in_shape": [in_h, in_w, in_c],
            "out_shape": [out_h, out_w, out_c],
            "kernel": [kh, kw], "stride": stride, "pad": pad,
            "m_logical": m_logical, "n_logical": out_c, "k_logical": k_logical,
            "m_padded": m_pad,      "n_padded": n_pad,  "k_padded": k_pad,
            "needs_im2col_pad": needs_im2col,
            "needs_compact":    n_pad > out_c,
            **ops,
        },
    )


def build_cpu_op_microbench(
    *,
    name: str,
    category: str,
    op_kind: str,
    in_h: int,
    in_w: int,
    channels: int,
    hw_cfg: HardwareConfig,
    seed: int = 303,
) -> BenchWorkload:
    """Build a standalone CPU fallback operator microbenchmark (`maxpool`, `maxpool_req`, `avgpool`, `gap`, `add`)."""
    rng      = np.random.default_rng(seed)
    in_bytes = in_h * in_w * channels
    in_off   = 0
    out_off  = align_up(in_bytes, LITENPU_ALIGN_BYTES)

    if op_kind in ("maxpool", "maxpool_req", "avgpool"):
        out_h, out_w = in_h // 2, in_w // 2
        out_bytes    = out_h * out_w * channels
        in_zp        = -20
        out_zp       = -10 if op_kind == "maxpool_req" else -20
        needs_req    = (op_kind in ("maxpool_req", "avgpool"))
        denom        = 4 if op_kind == "avgpool" else 1
        if needs_req:
            m_s, r_s = quantize_multiplier((0.85 if op_kind == "maxpool_req" else 1.0) / float(denom))
            rec      = ChannelEpilogue(int(-denom * in_zp), int(m_s), int(r_s)).pack()
            epi_blob = rec + b"\x00" * (LITENPU_ALIGN_BYTES - len(rec))
        else:
            epi_blob = b""
        layer = LayerDesc(
            op_type          = int(OpType.AVGPOOL2D if op_kind == "avgpool" else OpType.MAXPOOL2D),
            act_type         = int(ActType.NONE),
            in_dtype         = int(DType.INT8),
            w_dtype          = int(DType.INT8),
            out_dtype        = int(DType.INT8),
            flags            = int(LayerFlags.NONE),
            in_h             = in_h, in_w=in_w, in_c=channels,
            out_h            = out_h, out_w=out_w, out_c=channels,
            m_padded         = out_h * out_w, n_padded=channels, k_padded=channels,
            kernel_packed    = LayerDesc.pack_kernel(2, 2, 2, 2),
            in_arena_off     = in_off,
            out_arena_off    = out_off,
            epilogue_pkg_off = 0,
            clamp_min        = -128,
            clamp_max        = 127,
            in_zp            = in_zp,
            out_zp           = out_zp,
            reserved1        = 1 if needs_req else 0,
        )
        desc_str = f"{op_kind.upper()} {in_h}x{in_w}x{channels}->{out_h}x{out_w}x{channels}"

    elif op_kind == "gap":
        out_h, out_w = 1, 1
        out_bytes    = channels
        in_zp        = -15
        out_zp       = -5
        denom        = in_h * in_w
        m_s, r_s     = quantize_multiplier(0.95 / float(denom))
        rec          = ChannelEpilogue(int(-denom * in_zp), int(m_s), int(r_s)).pack()
        epi_blob     = rec + b"\x00" * (LITENPU_ALIGN_BYTES - len(rec))
        layer = LayerDesc(
            op_type          = int(OpType.GLOBAL_AVGPOOL2D),
            act_type         = int(ActType.NONE),
            in_dtype         = int(DType.INT8),
            w_dtype          = int(DType.INT8),
            out_dtype        = int(DType.INT8),
            flags            = int(LayerFlags.NONE),
            in_h             = in_h, in_w=in_w, in_c=channels,
            out_h            = 1, out_w=1, out_c=channels,
            m_padded         = 1, n_padded=channels, k_padded=channels,
            kernel_packed    = 0,
            in_arena_off     = in_off,
            out_arena_off    = out_off,
            epilogue_pkg_off = 0,
            clamp_min        = -128,
            clamp_max        = 127,
            in_zp            = in_zp,
            out_zp           = out_zp,
            reserved1        = 1,
        )
        desc_str = f"GlobalAvgPool {in_h}x{in_w}x{channels}->1x1x{channels}"

    elif op_kind == "add":
        out_h, out_w = in_h, in_w
        out_bytes    = in_bytes
        in_zp        = -10
        out_zp       = -6
        m_arr, r_arr = quantize_multiplier(np.array([0.55, 0.45], dtype=np.float64))
        raw_epi = (
            ChannelEpilogue(int(-in_zp), int(m_arr[0]), int(r_arr[0])).pack() +
            ChannelEpilogue(int(-in_zp), int(m_arr[1]), int(r_arr[1])).pack()
        )
        epi_blob = raw_epi + b"\x00" * (LITENPU_ALIGN_BYTES - len(raw_epi))
        layer = LayerDesc(
            op_type          = int(OpType.ELEMWISE_ADD),
            act_type         = int(ActType.RELU),
            in_dtype         = int(DType.INT8),
            w_dtype          = int(DType.INT8),
            out_dtype        = int(DType.INT8),
            flags            = int(LayerFlags.NONE),
            in_h             = in_h, in_w=in_w, in_c=channels,
            out_h            = in_h, out_w=in_w, out_c=channels,
            m_padded         = in_h * in_w, n_padded=channels, k_padded=channels,
            in_arena_off     = in_off,
            in2_arena_off    = in_off,
            out_arena_off    = out_off,
            epilogue_pkg_off = 0,
            clamp_min        = out_zp,
            clamp_max        = 127,
            in_zp            = in_zp,
            out_zp           = out_zp,
            reserved2        = in_zp & 0xFF,
        )
        desc_str = f"ElemwiseAdd {in_h}x{in_w}x{channels}"

    else:
        raise ValueError(f"Unsupported CPU op_kind={op_kind!r}.")

    arena_sz  = align_up(out_off + align_up(out_bytes, LITENPU_ALIGN_BYTES), LITENPU_ALIGN_BYTES)
    pkg_bytes = assemble_custom_pkg(
        layers        = [layer],
        weights_blob  = b"",
        epilogue_blob = epi_blob,
        arena_bytes   = arena_sz,
        input_offset  = in_off,
        input_bytes   = in_bytes,
        output_offset = out_off,
        output_bytes  = out_bytes,
        hw_cfg        = hw_cfg,
        input_zp      = in_zp,
        output_zp     = out_zp,
    )
    x_i8 = rng.integers(-128, 128, size=(in_bytes,), dtype=np.int8)
    return BenchWorkload(
        name        = name,
        category    = category,
        description = desc_str,
        pkg_bytes   = pkg_bytes,
        input_i8    = x_i8,
        extra_meta  = {
            "op_kind":             op_kind,
            "in_elements":         in_bytes,
            "out_elements":        out_bytes,
            "logical_ops_per_inf": 0,
            "padded_ops_per_inf":  0,
        },
    )


# Self-Contained Direct QDQ / Low-Bit ONNX Construction Helpers ------------------------------------

class _RandCalibReader(CalibrationDataReader):
    def __init__(self, input_name: str, samples: list[np.ndarray]):
        self._items = [{input_name: s} for s in samples]
        self._it    = iter(self._items)

    def get_next(self):
        return next(self._it, None)

    def rewind(self):
        self._it = iter(self._items)


def _append_qdq(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    src_name: str,
    tag: str,
    scale: float,
    zp: int,
    tp_dtype: int = TensorProto.INT8,
) -> str:
    """Append scalar `QuantizeLinear -> DequantizeLinear` nodes and return the DQ output tensor name."""
    np_dt = np.uint8 if tp_dtype == TensorProto.UINT8 else np.int8
    sc_n  = f"{tag}_sc"
    zp_n  = f"{tag}_zp"
    q_n   = f"{tag}_q"
    dq_n  = f"{tag}_dq"
    inits.extend([
        numpy_helper.from_array(np.array(scale, dtype=np.float32), sc_n),
        numpy_helper.from_array(np.array(zp, dtype=np_dt), zp_n),
    ])
    nodes.append(helper.make_node("QuantizeLinear", [src_name, sc_n, zp_n], [q_n]))
    nodes.append(helper.make_node("DequantizeLinear", [q_n, sc_n, zp_n], [dq_n]))
    return dq_n


def _add_w_dq_2d(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    rng: np.random.Generator,
    prefix: str,
    k_cols: int,
    n_cols: int,
    w_bits: int = 8,
    is_uint: bool = False,
    group_size: int = 0,
    asym_w_zp: bool = False,
    w_kn_fp: np.ndarray | None = None,
) -> str:
    """Append a 2D `[K, N]` `DequantizeLinear` weight initializer (`INT8`/`INT4`/`UINT4`)."""
    mat = (
        np.ascontiguousarray(w_kn_fp, dtype=np.float32)
        if w_kn_fp is not None
        else (rng.standard_normal((k_cols, n_cols)) * 0.16).astype(np.float32)
    )
    if w_bits == 8:
        sc_n = np.maximum(np.max(np.abs(mat), axis=0) / 127.0, 1e-5).astype(np.float32)
        w_q  = np.clip(np.rint(mat / sc_n[None, :]), -127, 127).astype(np.int8)
        inits.extend([
            numpy_helper.from_array(w_q, f"{prefix}_wq"),
            numpy_helper.from_array(sc_n, f"{prefix}_wsc"),
            numpy_helper.from_array(np.zeros((n_cols,), dtype=np.int8), f"{prefix}_wzp"),
        ])
        nodes.append(helper.make_node(
            "DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"],
            [f"{prefix}_wdq"], axis=1,
        ))
        return f"{prefix}_wdq"

    tp_dt = TensorProto.UINT4 if is_uint else TensorProto.INT4
    if group_size > 0:
        n_grps = (k_cols + group_size - 1) // group_size
        sc_gn  = np.zeros((n_grps, n_cols), dtype=np.float32)
        zp_gn  = np.zeros((n_grps, n_cols), dtype=(np.uint8 if is_uint else np.int8))
        w_q    = np.zeros((k_cols, n_cols), dtype=(np.uint8 if is_uint else np.int8))
        for g in range(n_grps):
            k0, k1 = g * group_size, min(k_cols, (g + 1) * group_size)
            blk = mat[k0:k1, :]
            if is_uint:
                sc = np.maximum(np.max(np.abs(blk), axis=0) / 7.0, 1e-5).astype(np.float32)
                zp = np.full((n_cols,), 6 if asym_w_zp else 8, dtype=np.uint8)
                q_blk = np.clip(np.rint(blk / sc[None, :]) + zp[None, :], 0, 15).astype(np.uint8)
            else:
                sc = np.maximum(np.max(np.abs(blk), axis=0) / 7.0, 1e-5).astype(np.float32)
                zp = np.full((n_cols,), -2 if asym_w_zp else 0, dtype=np.int8)
                q_blk = np.clip(np.rint(blk / sc[None, :]) + zp[None, :], -8, 7).astype(np.int8)
            sc_gn[g] = sc
            zp_gn[g] = zp
            w_q[k0:k1] = q_blk
        inits.extend([
            helper.make_tensor(f"{prefix}_wq", tp_dt, [k_cols, n_cols], w_q.flatten().tolist()),
            numpy_helper.from_array(sc_gn, f"{prefix}_wsc"),
            helper.make_tensor(f"{prefix}_wzp", tp_dt, [n_grps, n_cols], zp_gn.flatten().tolist()),
        ])
        nodes.append(helper.make_node(
            "DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"],
            [f"{prefix}_wdq"], axis=0, block_size=group_size,
        ))
        return f"{prefix}_wdq"

    sc_n = np.maximum(np.max(np.abs(mat), axis=0) / 7.0, 1e-5).astype(np.float32)
    if is_uint:
        zp_n = np.full((n_cols,), 5 if asym_w_zp else 8, dtype=np.uint8)
        w_q  = np.clip(np.rint(mat / sc_n[None, :]) + zp_n[None, :], 0, 15).astype(np.uint8)
    else:
        zp_n = np.full((n_cols,), -2 if asym_w_zp else 0, dtype=np.int8)
        w_q  = np.clip(np.rint(mat / sc_n[None, :]) + zp_n[None, :], -8, 7).astype(np.int8)
    inits.extend([
        helper.make_tensor(f"{prefix}_wq", tp_dt, [k_cols, n_cols], w_q.flatten().tolist()),
        numpy_helper.from_array(sc_n, f"{prefix}_wsc"),
        helper.make_tensor(f"{prefix}_wzp", tp_dt, [n_cols], zp_n.flatten().tolist()),
    ])
    nodes.append(helper.make_node(
        "DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"],
        [f"{prefix}_wdq"], axis=1,
    ))
    return f"{prefix}_wdq"


def _add_conv_w_dq_4d(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    rng: np.random.Generator,
    prefix: str,
    shape_4d: tuple[int, int, int, int],
    w_bits: int = 8,
    is_uint: bool = False,
    group_size: int = 0,
    asym_w_zp: bool = False,
    is_deconv_iohw: bool = False,
    w_fp_override: np.ndarray | None = None,
) -> str:
    """Append a 4D `Conv` (`OIHW`) or `ConvTranspose` (`IOHW`) `DequantizeLinear` weight tensor."""
    d0, d1, _kh, _kw = shape_4d
    w_fp = (
        np.ascontiguousarray(w_fp_override, dtype=np.float32)
        if w_fp_override is not None
        else (rng.standard_normal(shape_4d) * 0.14).astype(np.float32)
    )
    ch_ax  = 1 if is_deconv_iohw else 0
    ic_ax  = 0 if is_deconv_iohw else 1
    out_ch = d1 if is_deconv_iohw else d0
    in_ch  = d0 if is_deconv_iohw else d1

    if w_bits == 8:
        moved = np.moveaxis(w_fp, ch_ax, 0).reshape(out_ch, -1)
        sc_1d = np.maximum(np.max(np.abs(moved), axis=1) / 127.0, 1e-5).astype(np.float32)
        bsh   = [1, 1, 1, 1]
        bsh[ch_ax] = out_ch
        w_q   = np.clip(np.rint(w_fp / sc_1d.reshape(bsh)), -127, 127).astype(np.int8)
        inits.extend([
            numpy_helper.from_array(w_q, f"{prefix}_wq"),
            numpy_helper.from_array(sc_1d, f"{prefix}_wsc"),
            numpy_helper.from_array(np.zeros((out_ch,), dtype=np.int8), f"{prefix}_wzp"),
        ])
        nodes.append(helper.make_node(
            "DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"],
            [f"{prefix}_wdq"], axis=ch_ax,
        ))
        return f"{prefix}_wdq"

    tp_dt = TensorProto.UINT4 if is_uint else TensorProto.INT4
    if group_size > 0:
        n_blk = in_ch // group_size
        sc_sh = list(shape_4d)
        sc_sh[ic_ax] = n_blk
        sc_4d = np.zeros(sc_sh, dtype=np.float32)
        zp_4d = np.zeros(sc_sh, dtype=(np.uint8 if is_uint else np.int8))
        w_q   = np.zeros(shape_4d, dtype=(np.uint8 if is_uint else np.int8))
        for b in range(n_blk):
            c0, c1 = b * group_size, (b + 1) * group_size
            sl   = [slice(None)] * 4
            sl[ic_ax] = slice(c0, c1)
            sl_b = [slice(None)] * 4
            sl_b[ic_ax] = b
            sub  = w_fp[tuple(sl)]
            sc   = np.maximum(np.max(np.abs(sub), axis=ic_ax) / 7.0, 1e-5).astype(np.float32)
            if is_uint:
                zp = np.full(sc.shape, 6 if asym_w_zp else 8, dtype=np.uint8)
                q_sub = np.clip(np.rint(sub / np.expand_dims(sc, axis=ic_ax)) + np.expand_dims(zp, axis=ic_ax), 0, 15).astype(np.uint8)
            else:
                zp = np.full(sc.shape, -2 if asym_w_zp else 0, dtype=np.int8)
                q_sub = np.clip(np.rint(sub / np.expand_dims(sc, axis=ic_ax)) + np.expand_dims(zp, axis=ic_ax), -8, 7).astype(np.int8)
            sc_4d[tuple(sl_b)] = sc
            zp_4d[tuple(sl_b)] = zp
            w_q[tuple(sl)]     = q_sub
        inits.extend([
            helper.make_tensor(f"{prefix}_wq", tp_dt, list(shape_4d), w_q.flatten().tolist()),
            numpy_helper.from_array(sc_4d, f"{prefix}_wsc"),
            helper.make_tensor(f"{prefix}_wzp", tp_dt, sc_sh, zp_4d.flatten().tolist()),
        ])
        nodes.append(helper.make_node(
            "DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"],
            [f"{prefix}_wdq"], axis=ic_ax, block_size=group_size,
        ))
        return f"{prefix}_wdq"

    moved = np.moveaxis(w_fp, ch_ax, 0).reshape(out_ch, -1)
    bsh   = [1, 1, 1, 1]
    bsh[ch_ax] = out_ch
    sc_1d = np.maximum(np.max(np.abs(moved), axis=1) / 7.0, 1e-5).astype(np.float32)
    if is_uint:
        zp_1d = np.full((out_ch,), 5 if asym_w_zp else 8, dtype=np.uint8)
        w_q   = np.clip(np.rint(w_fp / sc_1d.reshape(bsh)) + zp_1d.reshape(bsh), 0, 15).astype(np.uint8)
    else:
        zp_1d = np.full((out_ch,), -2 if asym_w_zp else 0, dtype=np.int8)
        w_q   = np.clip(np.rint(w_fp / sc_1d.reshape(bsh)) + zp_1d.reshape(bsh), -8, 7).astype(np.int8)
    inits.extend([
        helper.make_tensor(f"{prefix}_wq", tp_dt, list(shape_4d), w_q.flatten().tolist()),
        numpy_helper.from_array(sc_1d, f"{prefix}_wsc"),
        helper.make_tensor(f"{prefix}_wzp", tp_dt, [out_ch], zp_1d.flatten().tolist()),
    ])
    nodes.append(helper.make_node(
        "DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"],
        [f"{prefix}_wdq"], axis=ch_ax,
    ))
    return f"{prefix}_wdq"


def _append_matmul_nbits_or_w8_proj(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    rng: np.random.Generator,
    prefix: str,
    x_name: str,
    k_cols: int,
    n_cols: int,
    w_bits: int,
    block_size: int,
    out_sc: float,
    out_zp: int = 0,
    act_dt: int = TensorProto.INT8,
    explicit_zp: bool = False,
) -> str:
    """Append either a `com.microsoft::MatMulNBits` (`w_bits=4`) or standard `W8` `MatMul+Add` projection."""
    n_blocks = (k_cols + block_size - 1) // block_size
    w_pad_k  = n_blocks * block_size
    w_u4     = np.full((n_cols, w_pad_k), 8, dtype=np.uint8)
    w_u4[:, :k_cols] = rng.integers(1, 15, size=(n_cols, k_cols), dtype=np.uint8)
    scales   = rng.uniform(0.010, 0.032, size=(n_cols, n_blocks)).astype(np.float32)
    bias_fp  = rng.uniform(-0.04, 0.04, size=(n_cols,)).astype(np.float32)
    zp_u4    = (
        rng.integers(5, 11, size=(n_cols, n_blocks), dtype=np.uint8)
        if explicit_zp
        else np.full((n_cols, n_blocks), 8, dtype=np.uint8)
    )
    if explicit_zp and k_cols < w_pad_k:
        w_u4[:, k_cols:] = zp_u4[:, -1:]

    if w_bits == 8:
        w_deq_nk = (
            (w_u4.reshape(n_cols, n_blocks, block_size).astype(np.float32) - zp_u4[:, :, None].astype(np.float32))
            * scales[:, :, None]
        ).reshape(n_cols, w_pad_k)[:, :k_cols]
        w_kn_fp = np.ascontiguousarray(w_deq_nk.T, dtype=np.float32)
        w_dq = _add_w_dq_2d(nodes, inits, rng, prefix, k_cols, n_cols, w_bits=8, w_kn_fp=w_kn_fp)
        inits.append(numpy_helper.from_array(bias_fp, f"{prefix}_bias"))
        nodes.append(helper.make_node("MatMul", [x_name, w_dq], [f"{prefix}_mm"], name=f"{prefix}_mm"))
        nodes.append(helper.make_node("Add", [f"{prefix}_mm", f"{prefix}_bias"], [f"{prefix}_raw"], name=f"{prefix}_add"))
        return _append_qdq(nodes, inits, f"{prefix}_raw", f"{prefix}_q", out_sc, out_zp, act_dt)

    mm_ins = [x_name, f"{prefix}_B", f"{prefix}_sc"]
    if explicit_zp:
        inits.append(numpy_helper.from_array(pack_int4_nibbles(zp_u4, is_uint4=True), f"{prefix}_zp"))
        mm_ins.append(f"{prefix}_zp")
    else:
        mm_ins.append("")
    mm_ins.extend(["", f"{prefix}_bias"])

    inits.extend([
        numpy_helper.from_array(pack_int4_nibbles(w_u4.reshape(n_cols, n_blocks, block_size), is_uint4=True), f"{prefix}_B"),
        numpy_helper.from_array(scales, f"{prefix}_sc"),
        numpy_helper.from_array(bias_fp, f"{prefix}_bias"),
    ])
    nodes.append(helper.make_node(
        "MatMulNBits", mm_ins, [f"{prefix}_raw"],
        domain="com.microsoft", K=k_cols, N=n_cols, bits=4, block_size=block_size, name=prefix,
    ))
    return _append_qdq(nodes, inits, f"{prefix}_raw", f"{prefix}_q", out_sc, out_zp, act_dt)


def _quantize_and_compile_fp32_onnx(
    *,
    name: str,
    category: str,
    description: str,
    fp32_model: onnx.ModelProto,
    input_shape: tuple[int, ...],
    hw_cfg: HardwareConfig,
    work_dir: Path,
    seed: int = 404,
) -> BenchWorkload:
    """Run ONNX `quant_pre_process` -> `quantize_static(QDQ)` -> `compile_onnx_to_package`."""
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_p   = work_dir / f"{name}_raw.onnx"
    prep_p  = work_dir / f"{name}_prep.onnx"
    qdq_p   = work_dir / f"{name}_qdq.onnx"
    pkg_p   = work_dir / f"{name}.pkg.bin"
    in_name = fp32_model.graph.input[0].name

    onnx.save(fp32_model, str(raw_p))
    quant_pre_process(
        input_model_path    = str(raw_p),
        output_model_path   = str(prep_p),
        skip_symbolic_shape = True,
    )
    rng   = np.random.default_rng(seed)
    calib = [rng.uniform(-1.0, 1.0, size=input_shape).astype(np.float32) for _ in range(8)]

    quantize_static(
        model_input             = str(prep_p),
        model_output            = str(qdq_p),
        calibration_data_reader = _RandCalibReader(in_name, calib),
        quant_format            = QuantFormat.QDQ,
        activation_type         = QuantType.QInt8,
        weight_type             = QuantType.QInt8,
        per_channel             = True,
        extra_options           = {
            "ActivationSymmetric": False,
            "WeightSymmetric":     True,
        },
    )
    compiled = compile_onnx_to_package(str(qdq_p), hw_config=hw_cfg, output_pkg_path=str(pkg_p))
    in_i8    = rng.integers(-128, 128, size=(compiled.header.input_bytes,), dtype=np.int8)
    ops_info = compute_layer_ops(compiled.lowered.layer_descs, tile_m=hw_cfg.tile_m)
    return BenchWorkload(
        name        = name,
        category    = category,
        description = description,
        pkg_bytes   = compiled.pkg_bytes,
        input_i8    = in_i8,
        extra_meta  = {
            "input_nchw_shape": list(input_shape),
            "num_layers":       compiled.header.num_layers,
            **ops_info,
        },
    )


def _compile_qdq_proto_to_workload(
    *,
    name: str,
    category: str,
    description: str,
    model_proto: onnx.ModelProto,
    hw_cfg: HardwareConfig,
    input_vec: np.ndarray,
    extra_meta: dict[str, Any] | None = None,
) -> BenchWorkload:
    compiled = compile_onnx_to_package(model_proto, hw_config=hw_cfg)
    ops_info = compute_layer_ops(compiled.lowered.layer_descs, tile_m=hw_cfg.tile_m)
    return BenchWorkload(
        name        = name,
        category    = category,
        description = description,
        pkg_bytes   = compiled.pkg_bytes,
        input_i8    = input_vec,
        extra_meta  = {
            "features":         hw_cfg.features_expr,
            "required_features": HWFeature.format_expr(compiled.header.required_features),
            "num_layers":       compiled.header.num_layers,
            "hw_layers":        sum(1 for d in compiled.lowered.layer_descs if (d.flags & int(LayerFlags.HW_ACCELERATED))),
            "weights_bytes":    compiled.header.weights_bytes,
            "epilogue_bytes":   compiled.header.epilogue_bytes,
            "arena_bytes":      compiled.header.arena_bytes,
            **ops_info,
            **(extra_meta or {}),
        },
    )


def _strip_slices_to_dual_input_pkg(
    compiled_pkg_bytes: bytes,
    in1_bytes: int,
    in2_bytes: int,
    out_bytes: int,
    hw_cfg: HardwareConfig,
    keep_tail_layers: int = 1,
) -> bytes:
    """Convert `[Slice->A, Slice->B, Op(A,B)]` into a pure 1-layer (or 2-layer Concat) dual-input package."""
    hdr, layers, w_mv, e_mv = parse_package(compiled_pkg_bytes)
    tail = layers[-keep_tail_layers:]

    in1_off = LITENPU_ALIGN_BYTES
    in2_off = align_up(in1_off + max(1, in1_bytes), LITENPU_ALIGN_BYTES)
    in_tot  = align_up(in2_off + max(1, in2_bytes), LITENPU_ALIGN_BYTES)
    out_off = in_tot

    max_hw_out = out_bytes
    new_layers: list[LayerDesc] = []
    if keep_tail_layers == 2 and tail[0].op_type == int(OpType.CONCAT) and tail[1].op_type == int(OpType.CONCAT):
        for idx_c, d in enumerate(tail):
            clean_flags = d.flags & ~(int(LayerFlags.STRIDED_IN) | int(LayerFlags.STRIDED_OUT))
            new_layers.append(replace(
                d,
                flags         = clean_flags,
                in_arena_off  = in1_off if idx_c == 0 else in2_off,
                out_arena_off = out_off,
            ))
    else:
        d = tail[0]
        clean_flags = d.flags & ~(int(LayerFlags.STRIDED_IN) | int(LayerFlags.STRIDED_OUT))
        clean_sub   = d.reserved5 & ~SUBFLAG_STRIDED_IN2
        if d.op_type == int(OpType.BATCHED_MATMUL) and (clean_flags & int(LayerFlags.HW_ACCELERATED)):
            batch = max(1, int(d.aux_u16))
            m_per = int(d.in_w) if (batch > 1 and d.in_h == batch and d.out_h == batch) else (int(d.out_h) * int(d.out_w))
            max_hw_out = max(max_hw_out, batch * align_up(m_per, hw_cfg.tile_m) * int(d.n_padded))
        new_layers.append(replace(
            d,
            flags         = clean_flags,
            reserved5     = clean_sub,
            in_arena_off  = in1_off,
            in2_arena_off = in2_off,
            out_arena_off = out_off,
        ))

    arena_sz = align_up(out_off + align_up(max_hw_out, LITENPU_ALIGN_BYTES) + LITENPU_ALIGN_BYTES, LITENPU_ALIGN_BYTES)
    req_feat = 0
    for d in new_layers:
        if d.flags & int(LayerFlags.HW_ACCELERATED):
            if d.op_type in (int(OpType.ELEMWISE_ADD), int(OpType.ELEMWISE_MUL), int(OpType.CONCAT)):
                req_feat |= int(HWFeature.POINTWISE)
            elif d.op_type == int(OpType.BATCHED_MATMUL):
                req_feat |= int(HWFeature.TRANSFORMER)

    return assemble_custom_pkg(
        layers            = new_layers,
        weights_blob      = bytes(w_mv),
        epilogue_blob     = bytes(e_mv),
        arena_bytes       = arena_sz,
        input_offset      = 0,
        input_bytes       = in_tot,
        output_offset     = out_off,
        output_bytes      = out_bytes,
        hw_cfg            = hw_cfg,
        input_zp          = hdr.input_zp,
        output_zp         = hdr.output_zp,
        required_features = req_feat,
        input_dtype       = DType(hdr.input_dtype),
        output_dtype      = DType(hdr.output_dtype),
    )


# Experiment A: Phase 1–4 Operator-Level Microbenchmarks (HW vs VexRiscv CPU) ----------------------

def _build_a4_strided_pair(
    *,
    op_id: str,
    description: str,
    is_conv1x1: bool,
    m_dim: int,
    c_io: int,
    c_mid: int,
    seed: int,
) -> OperatorBenchPair:
    """Build matched A4 `STRIDED_IN/OUT` ON vs OFF (`compact + pad_2d`) 3-layer non-aligned chains."""
    rng   = np.random.default_rng(seed)
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    x0 = _append_qdq(nodes, inits, "X", "in0", 0.04, -4)

    if is_conv1x1:
        side = int(round(math.sqrt(m_dim)))
        in_vi  = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, c_io, side, side])
        out_vi = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, c_io, side, side])
        cur = x0
        for idx, (ci, co) in enumerate([(c_io, c_mid), (c_mid, c_mid), (c_mid, c_io)]):
            wq = _add_conv_w_dq_4d(nodes, inits, rng, f"c{idx}", (co, ci, 1, 1), w_bits=8)
            inits.append(numpy_helper.from_array((rng.standard_normal((co,)) * 0.02).astype(np.float32), f"b{idx}"))
            nodes.append(helper.make_node("Conv", [cur, wq, f"b{idx}"], [f"conv{idx}"], kernel_shape=[1, 1]))
            nodes.append(helper.make_node("Relu", [f"conv{idx}"], [f"relu{idx}"]))
            cur = _append_qdq(nodes, inits, f"relu{idx}", f"a{idx}", 0.05, -8)
    else:
        in_vi  = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, m_dim, c_io])
        out_vi = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, m_dim, c_io])
        cur = x0
        for idx, (ci, co) in enumerate([(c_io, c_mid), (c_mid, c_mid), (c_mid, c_io)]):
            wq = _add_w_dq_2d(nodes, inits, rng, f"l{idx}", ci, co, w_bits=8)
            inits.append(numpy_helper.from_array((rng.standard_normal((co,)) * 0.02).astype(np.float32), f"b{idx}"))
            nodes.append(helper.make_node("MatMul", [cur, wq], [f"mm{idx}"]))
            nodes.append(helper.make_node("Add", [f"mm{idx}", f"b{idx}"], [f" bias{idx}"]))
            nodes.append(helper.make_node("Relu", [f" bias{idx}"], [f"relu{idx}"]))
            cur = _append_qdq(nodes, inits, f"relu{idx}", f"a{idx}", 0.05, -8)

    nodes.append(helper.make_node("Identity", [cur], ["Y"]))
    proto = helper.make_model(
        helper.make_graph(nodes, op_id, [in_vi], [out_vi], inits),
        opset_imports=[helper.make_opsetid("", 21)], ir_version=10,
    )

    cfg_base = HardwareConfig(features="CORE_BASE")
    comp_a4  = compile_onnx_to_package(proto, hw_config=cfg_base)
    in_vec   = rng.integers(-128, 128, size=(comp_a4.header.input_bytes,), dtype=np.int8)

    # Construct exact A4-disabled twin: clear STRIDED_IN/OUT and add IM2COL_NEEDED (`pad_2d`) + scratch!
    hdr, ldescs, w_mv, e_mv = parse_package(comp_a4.pkg_bytes)
    max_k_pad = max(int(d.k_padded) for d in ldescs)
    max_m_pad = max(int(d.m_padded) for d in ldescs)
    scr_off   = align_up(hdr.arena_bytes + LITENPU_ALIGN_BYTES, LITENPU_ALIGN_BYTES)
    scr_bytes = align_up(max_m_pad * max_k_pad, LITENPU_ALIGN_BYTES)

    legacy_layers: list[LayerDesc] = []
    for d in ldescs:
        nf = d.flags & ~(
            int(LayerFlags.STRIDED_IN)
            | int(LayerFlags.STRIDED_OUT)
            | int(LayerFlags.PAD64_IN)
            | int(LayerFlags.PAD64_OUT)
            | int(LayerFlags.TILE_BLOCKED_IN)
            | int(LayerFlags.TILE_BLOCKED_OUT)
        )
        in2_off = d.in2_arena_off
        if int(d.in_c) != int(d.k_padded):
            nf |= int(LayerFlags.IM2COL_NEEDED)
            in2_off = scr_off
        legacy_layers.append(replace(d, flags=nf, in2_arena_off=in2_off, reserved0=(int(d.reserved0) & ~1)))

    legacy_pkg = assemble_custom_pkg(
        layers            = legacy_layers,
        weights_blob      = bytes(w_mv),
        epilogue_blob     = bytes(e_mv),
        arena_bytes       = scr_off + scr_bytes,
        input_offset      = hdr.input_offset,
        input_bytes       = hdr.input_bytes,
        output_offset     = hdr.output_offset,
        output_bytes      = hdr.output_bytes,
        hw_cfg            = cfg_base,
        input_zp          = hdr.input_zp,
        output_zp         = hdr.output_zp,
        required_features = HWFeature.CORE_BASE,
    )

    out_a4  = GoldenTileEmulator(comp_a4.pkg_bytes, hw_config=cfg_base).run(in_vec)
    out_leg = GoldenTileEmulator(legacy_pkg, hw_config=cfg_base).run(in_vec)
    assert np.array_equal(out_a4, out_leg), f"A4 parity mismatch on {op_id}"

    ops = compute_layer_ops(ldescs, tile_m=cfg_base.tile_m)
    w_hw = BenchWorkload(
        name=f"{op_id}_hw_a4", category="exp_a_a4",
        description=f"{description} [A4 STRIDED_IN/OUT]",
        pkg_bytes=comp_a4.pkg_bytes, input_i8=in_vec,
        extra_meta={"mode": "HW_A4", "op_id": op_id, **ops},
    )
    w_cpu = BenchWorkload(
        name=f"{op_id}_legacy_compact", category="exp_a_a4",
        description=f"{description} [Legacy CPU compact+pad2d]",
        pkg_bytes=legacy_pkg, input_i8=in_vec,
        extra_meta={"mode": "CPU_COMPACT", "op_id": op_id, **ops},
    )
    return OperatorBenchPair(
        op_id=op_id, group="A4_STRIDED", description=description,
        hw_workload=w_hw, cpu_workload=w_cpu,
        ddr_bytes_moved=2 * m_dim * (c_io + 2 * c_mid),
    )


def build_exp_a_operator_microbench_suite(work_dir: Path | None = None) -> list[OperatorBenchPair]:
    """Build 25 matched Hardware vs VexRiscv CPU operator pairs across Phase 1–3 (`A4, A1, B4, A2/A3/B2, C1/B5/C2`)."""
    del work_dir
    cfg_full = HardwareConfig(features="FULL")
    cfg_base = HardwareConfig(features="CORE_BASE")
    opset21  = [helper.make_opsetid("", 21)]
    pairs: list[OperatorBenchPair] = []

    def _assert_pair_0ulp(p: OperatorBenchPair) -> OperatorBenchPair:
        e_hw  = GoldenTileEmulator(p.hw_workload.pkg_bytes, hw_config=cfg_full).run(p.hw_workload.input_i8)
        e_cpu = GoldenTileEmulator(p.cpu_workload.pkg_bytes, hw_config=cfg_base).run(p.cpu_workload.input_i8)
        if not np.array_equal(e_hw, e_cpu):
            raise AssertionError(f"0-ULP mismatch between HW and CPU packages for {p.op_id}!")
        for v in p.extra_variants:
            if v.extra_meta.get("skip_strict_match"):
                continue
            e_v = GoldenTileEmulator(v.pkg_bytes, hw_config=cfg_full).run(v.input_i8)
            if not np.array_equal(e_hw, e_v):
                raise AssertionError(f"0-ULP mismatch on extra variant {v.name} for {p.op_id}!")
        return p

    # --- 1. A4: Row-compaction & K-pad elimination on non-16-aligned channels ---
    pairs.append(_build_a4_strided_pair(
        op_id="a4_conv1x1_c24_32x32",
        description="3x Conv1x1 [1,32,32,16->24->24->16] (non-16-aligned C=24)",
        is_conv1x1=True, m_dim=1024, c_io=16, c_mid=24, seed=1001,
    ))
    pairs.append(_build_a4_strided_pair(
        op_id="a4_seq_linear_d40_s128",
        description="3x Linear [1,128,32->40->40->32] (non-16-aligned D=40)",
        is_conv1x1=False, m_dim=128, c_io=32, c_mid=40, seed=1002,
    ))

    # Helper for pure 1-layer dual-input Pointwise / Concat / BMM microbenchmarks:
    def _build_dual_op(
        op_id: str,
        group: str,
        desc: str,
        op_node_type: str,
        sh_a: tuple[int, ...],
        sh_b: tuple[int, ...],
        sh_out: tuple[int, ...],
        seed: int,
        ddr_bytes: int,
        axis_attr: dict[str, Any] | None = None,
        trans_b_for_bmm: bool = False,
    ) -> OperatorBenchPair:
        rng = np.random.default_rng(seed)
        nodes: list[onnx.NodeProto] = []
        inits: list[onnx.TensorProto] = []

        if sh_a == sh_b:
            cat_ax = 1
            comb_sh = list(sh_a)
            comb_sh[cat_ax] = sh_a[cat_ax] * 2
            x_dq = _append_qdq(nodes, inits, "X", "xin", 0.045, -6)
            inits.extend([
                numpy_helper.from_array(np.array([0], dtype=np.int64), "s0"),
                numpy_helper.from_array(np.array([sh_a[cat_ax]], dtype=np.int64), "s1"),
                numpy_helper.from_array(np.array([comb_sh[cat_ax]], dtype=np.int64), "s2"),
                numpy_helper.from_array(np.array([cat_ax], dtype=np.int64), "ax"),
            ])
            nodes.append(helper.make_node("Slice", [x_dq, "s0", "s1", "ax"], ["a_raw"]))
            nodes.append(helper.make_node("Slice", [x_dq, "s1", "s2", "ax"], ["b_raw"]))
            b_sc, b_zp = (0.045, -6) if op_node_type == "Concat" else (0.052, 4)
            a_dq = _append_qdq(nodes, inits, "a_raw", "qa", 0.045, -6)
            b_dq = _append_qdq(nodes, inits, "b_raw", "qb", b_sc, b_zp)
        elif len(sh_a) == 4 and sh_b == (1, sh_a[1], 1, 1):
            # Broadcast [1, C, H, W] op [1, C, 1, 1] via GlobalAveragePool branch on X
            comb_sh = list(sh_a)
            x_dq = _append_qdq(nodes, inits, "X", "xin", 0.045, -6)
            nodes.append(helper.make_node("GlobalAveragePool", [x_dq], ["b_gap"]))
            a_dq = x_dq
            b_dq = _append_qdq(nodes, inits, "b_gap", "qb", 1.0 / 128.0, -128)
        else:
            # BMM Attn @ V where A=[1, H, S, S] and B=[1, H, S, D]
            h_cnt, s_len, d_dim = sh_b[1], sh_b[2], sh_b[3]
            comb_sh = [1, h_cnt, s_len, s_len + d_dim]
            x_dq = _append_qdq(nodes, inits, "X", "xin", 0.045, 0)
            inits.extend([
                numpy_helper.from_array(np.array([0], dtype=np.int64), "s0"),
                numpy_helper.from_array(np.array([s_len], dtype=np.int64), "s1"),
                numpy_helper.from_array(np.array([s_len + d_dim], dtype=np.int64), "s2"),
                numpy_helper.from_array(np.array([3], dtype=np.int64), "ax"),
            ])
            nodes.append(helper.make_node("Slice", [x_dq, "s0", "s1", "ax"], ["a_raw"]))
            nodes.append(helper.make_node("Slice", [x_dq, "s1", "s2", "ax"], ["b_raw"]))
            a_dq = _append_qdq(nodes, inits, "a_raw", "qa", 1.0 / 128.0, -128)
            b_dq = _append_qdq(nodes, inits, "b_raw", "qb", 0.050, 0)

        b_in = b_dq
        if trans_b_for_bmm:
            nodes.append(helper.make_node("Transpose", [b_dq], ["b_tr"], perm=[0, 1, 3, 2]))
            b_in = "b_tr"

        out_sc = 0.045 if op_node_type == "Concat" else 0.062
        out_zp = -6 if op_node_type == "Concat" else -2
        nodes.append(helper.make_node(op_node_type, [a_dq, b_in], ["op_raw"], **(axis_attr or {})))
        y_dq = _append_qdq(nodes, inits, "op_raw", "yout", out_sc, out_zp)
        nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))

        proto = helper.make_model(
            helper.make_graph(
                nodes, op_id,
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, comb_sh)],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, list(sh_out))],
                inits,
            ),
            opset_imports=opset21, ir_version=10,
        )
        c_hw  = compile_onnx_to_package(proto, hw_config=cfg_full)
        c_cpu = compile_onnx_to_package(proto, hw_config=cfg_base)

        keep_n   = 2 if op_node_type == "Concat" else 1
        in1_b    = int(np.prod(sh_a))
        in2_b    = int(np.prod(sh_b))
        out_b    = int(np.prod(sh_out))
        pkg_hw   = _strip_slices_to_dual_input_pkg(c_hw.pkg_bytes,  in1_b, in2_b, out_b, cfg_full, keep_tail_layers=keep_n)
        pkg_cpu  = _strip_slices_to_dual_input_pkg(c_cpu.pkg_bytes, in1_b, in2_b, out_b, cfg_base, keep_tail_layers=keep_n)

        hdr_hw, ld_hw, _, _ = parse_package(pkg_hw)
        in_vec = rng.integers(-128, 128, size=(hdr_hw.input_bytes,), dtype=np.int8)
        ops_hw = compute_layer_ops(ld_hw, tile_m=cfg_full.tile_m)

        w_hw = BenchWorkload(
            name=f"{op_id}_hw", category=f"exp_a_{group.lower()}",
            description=f"{desc} [HW]", pkg_bytes=pkg_hw, input_i8=in_vec,
            extra_meta={"mode": "HW", "op_id": op_id, "ddr_bytes_moved": ddr_bytes, **ops_hw},
        )
        w_cpu = BenchWorkload(
            name=f"{op_id}_cpu", category=f"exp_a_{group.lower()}",
            description=f"{desc} [CPU]", pkg_bytes=pkg_cpu, input_i8=in_vec,
            extra_meta={"mode": "CPU", "op_id": op_id, "ddr_bytes_moved": ddr_bytes, **ops_hw},
        )
        return _assert_pair_0ulp(OperatorBenchPair(
            op_id=op_id, group=group, description=desc,
            hw_workload=w_hw, cpu_workload=w_cpu, ddr_bytes_moved=ddr_bytes,
        ))

    # --- 2. A1: Pointwise Add / Mul / Broadcast / 256B LUT_ACT / FUSED_LUT ---
    pairs.append(_build_dual_op(
        "a1_elemwise_add_std", "A1_POINTWISE",
        "ElemwiseAdd [1,32,32,32] + [1,32,32,32] (32 KiB)",
        "Add", (1, 32, 32, 32), (1, 32, 32, 32), (1, 32, 32, 32),
        seed=1101, ddr_bytes=3 * 32768,
    ))
    pairs.append(_build_dual_op(
        "a1_elemwise_add_bcast", "A1_POINTWISE",
        "ElemwiseAdd Broadcast [1,32,32,64] + [1,1,1,64]",
        "Add", (1, 64, 32, 32), (1, 64, 1, 1), (1, 64, 32, 32),
        seed=1102, ddr_bytes=2 * 65536 + 64,
    ))
    pairs.append(_build_dual_op(
        "a1_elemwise_mul_std", "A1_POINTWISE",
        "ElemwiseMul [1,32,32,32] * [1,32,32,32] (32 KiB)",
        "Mul", (1, 32, 32, 32), (1, 32, 32, 32), (1, 32, 32, 32),
        seed=1103, ddr_bytes=3 * 32768,
    ))
    pairs.append(_build_dual_op(
        "a1_elemwise_mul_bcast_se", "A1_POINTWISE",
        "ElemwiseMul SE-Broadcast [1,32,32,64] * [1,1,1,64]",
        "Mul", (1, 64, 32, 32), (1, 64, 1, 1), (1, 64, 32, 32),
        seed=1104, ddr_bytes=2 * 65536 + 64,
    ))

    master_in = np.random.default_rng(20261206).integers(-128, 128, size=(196608,), dtype=np.int8)

    # Standalone 256B LUT_ACT (`HardSwish` on [1, 64, 32, 32] = 65,536 elements)
    def _build_single_onnx_pair(
        op_id: str,
        group: str,
        desc: str,
        proto: onnx.ModelProto,
        seed: int,
        ddr_bytes: int,
        extra_variants: list[BenchWorkload] | None = None,
    ) -> OperatorBenchPair:
        del seed
        c_hw   = compile_onnx_to_package(proto, hw_config=cfg_full)
        in_vec = master_in[:c_hw.header.input_bytes].copy()
        w_hw   = _compile_qdq_proto_to_workload(
            name=f"{op_id}_hw", category=f"exp_a_{group.lower()}",
            description=f"{desc} [HW]", model_proto=proto, hw_cfg=cfg_full, input_vec=in_vec,
            extra_meta={"mode": "HW", "op_id": op_id, "ddr_bytes_moved": ddr_bytes},
        )
        w_cpu  = _compile_qdq_proto_to_workload(
            name=f"{op_id}_cpu", category=f"exp_a_{group.lower()}",
            description=f"{desc} [CPU/CORE_BASE]", model_proto=proto, hw_cfg=cfg_base, input_vec=in_vec,
            extra_meta={"mode": "CPU", "op_id": op_id, "ddr_bytes_moved": ddr_bytes},
        )
        return _assert_pair_0ulp(OperatorBenchPair(
            op_id=op_id, group=group, description=desc,
            hw_workload=w_hw, cpu_workload=w_cpu, ddr_bytes_moved=ddr_bytes,
            extra_variants=extra_variants or [],
        ))

    # Standalone 256B LUT_ACT (`HardSwish` [1, 64, 32, 32])
    hs_nodes, hs_inits = [], []
    hs_x = _append_qdq(hs_nodes, hs_inits, "X", "xin", 0.05, -4)
    hs_nodes.append(helper.make_node("HardSwish", [hs_x], ["hs_raw"]))
    hs_y = _append_qdq(hs_nodes, hs_inits, "hs_raw", "yout", 0.05, -12)
    hs_nodes.append(helper.make_node("Identity", [hs_y], ["Y"]))
    hs_proto = helper.make_model(
        helper.make_graph(
            hs_nodes, "lut_hs",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 64, 32, 32])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 64, 32, 32])],
            hs_inits,
        ),
        opset_imports=opset21, ir_version=10,
    )
    pairs.append(_build_single_onnx_pair(
        "a1_lut_act_standalone", "A1_POINTWISE",
        "256B LUT_ACT HardSwish [1,32,32,64] (64 KiB)",
        hs_proto, seed=1105, ddr_bytes=2 * 65536 + 256,
    ))

    # Fused 256B LUT (`Conv1x1 [1, 32, 32, 32->64] + HardSwish` — FUSED_LUT vs Unfused HW LUT vs CORE_BASE CPU LUT)
    rng_fl = np.random.default_rng(1106)
    fl_nodes, fl_inits = [], []
    fl_x = _append_qdq(fl_nodes, fl_inits, "X", "xin", 0.045, 0)
    fl_w = _add_conv_w_dq_4d(fl_nodes, fl_inits, rng_fl, "pw", (64, 32, 1, 1), w_bits=8)
    fl_inits.append(numpy_helper.from_array((rng_fl.standard_normal((64,)) * 0.03).astype(np.float32), "pw_b"))
    fl_nodes.append(helper.make_node("Conv", [fl_x, fl_w, "pw_b"], ["pw_raw"], kernel_shape=[1, 1]))
    fl_pre = _append_qdq(fl_nodes, fl_inits, "pw_raw", "pw_pre", 0.06, 0)
    fl_nodes.append(helper.make_node("HardSwish", [fl_pre], ["hs_raw"]))
    fl_y = _append_qdq(fl_nodes, fl_inits, "hs_raw", "yout", 0.055, -10)
    fl_nodes.append(helper.make_node("Identity", [fl_y], ["Y"]))
    fl_proto = helper.make_model(
        helper.make_graph(
            fl_nodes, "fused_lut_conv",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 32, 32, 32])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 64, 32, 32])],
            fl_inits,
        ),
        opset_imports=opset21, ir_version=10,
    )
    # Plain Conv1x1 without LUT (to prove FUSED_LUT adds ~0 cycles over bare Conv1x1!)
    pl_nodes = list(fl_nodes[:6]) + [helper.make_node("Identity", [fl_pre], ["Y"])]
    pl_proto = helper.make_model(
        helper.make_graph(
            pl_nodes, "plain_conv_nolut",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 32, 32, 32])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 64, 32, 32])],
            list(fl_inits[:8]),
        ),
        opset_imports=opset21, ir_version=10,
    )
    in_fl = master_in[:32 * 32 * 32].copy()
    # Build unfused 2-layer HW (`CONV2D(HW) + LUT_ACT(HW)`) by flipping `LUT_ACT` to `HW_ACCELERATED` on `CORE_BASE` lowered IR
    c_base_fl = compile_onnx_to_package(fl_proto, hw_config=cfg_base)
    hdr_bfl, ld_bfl, w_bfl, e_bfl = parse_package(c_base_fl.pkg_bytes)
    unfused_hw_lds = [
        replace(d, flags=(d.flags | int(LayerFlags.HW_ACCELERATED))) if d.op_type == int(OpType.LUT_ACT) else d
        for d in ld_bfl
    ]
    unfused_hw_pkg = assemble_custom_pkg(
        layers=unfused_hw_lds, weights_blob=bytes(w_bfl), epilogue_blob=bytes(e_bfl),
        arena_bytes=hdr_bfl.arena_bytes, input_offset=hdr_bfl.input_offset, input_bytes=hdr_bfl.input_bytes,
        output_offset=hdr_bfl.output_offset, output_bytes=hdr_bfl.output_bytes,
        hw_cfg=cfg_full, input_zp=hdr_bfl.input_zp, output_zp=hdr_bfl.output_zp,
        required_features=HWFeature.POINTWISE,
    )
    w_unfused_hw = BenchWorkload(
        name="a1_fused_lut_conv1x1_unfused_hw", category="exp_a_a1_pointwise",
        description="Conv1x1 [1,32,32,32->64] + Separate HW LUT_ACT (2 passes)",
        pkg_bytes=unfused_hw_pkg, input_i8=in_fl,
        extra_meta={"mode": "UNFUSED_HW_LUT", "op_id": "a1_fused_lut_conv1x1", **compute_layer_ops(unfused_hw_lds)},
    )
    w_plain_conv = _compile_qdq_proto_to_workload(
        name="a1_fused_lut_conv1x1_nolut_ref", category="exp_a_a1_pointwise",
        description="Conv1x1 [1,32,32,32->64] Bare Reference (no LUT)",
        model_proto=pl_proto, hw_cfg=cfg_full, input_vec=in_fl,
        extra_meta={"mode": "BARE_CONV_REF", "op_id": "a1_fused_lut_conv1x1", "skip_strict_match": True},
    )
    pairs.append(_build_single_onnx_pair(
        "a1_fused_lut_conv1x1", "A1_POINTWISE",
        "Conv1x1 [1,32,32,32->64] + HardSwish (FUSED_LUT vs Separate LUT)",
        fl_proto, seed=1106, ddr_bytes=(32768 + 65536 + 2048),
        extra_variants=[w_unfused_hw, w_plain_conv],
    ))

    # --- 3. B4: DMA2DOpEngine (`Concat`, `Slice`, `Pad`, `ResizeNearest 2x2`) ---
    pairs.append(_build_dual_op(
        "b4_concat_ch", "B4_DMA2D_OP",
        "Concat Channel [1,32,32,32]+[1,32,32,32]->[1,32,32,64] (128 KiB)",
        "Concat", (1, 32, 32, 32), (1, 32, 32, 32), (1, 64, 32, 32),
        seed=1201, ddr_bytes=131072, axis_attr={"axis": 1},
    ))

    # Slice `[1, 64, 32, 32] -> [1, 32, 32, 32]` (channels 16..48)
    sl_nodes, sl_inits = [], [
        numpy_helper.from_array(np.array([16], dtype=np.int64), "st"),
        numpy_helper.from_array(np.array([48], dtype=np.int64), "en"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "ax"),
    ]
    sl_x = _append_qdq(sl_nodes, sl_inits, "X", "xin", 0.045, -5)
    sl_nodes.append(helper.make_node("Slice", [sl_x, "st", "en", "ax"], ["sl_raw"]))
    sl_y = _append_qdq(sl_nodes, sl_inits, "sl_raw", "yout", 0.045, -5)
    sl_nodes.append(helper.make_node("Identity", [sl_y], ["Y"]))
    sl_proto = helper.make_model(
        helper.make_graph(
            sl_nodes, "b4_slice",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 64, 32, 32])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 32, 32, 32])],
            sl_inits,
        ),
        opset_imports=opset21, ir_version=10,
    )
    pairs.append(_build_single_onnx_pair(
        "b4_slice_ch", "B4_DMA2D_OP",
        "Slice Channel [1,32,32,64]->[1,32,32,32] (64 KiB strided)",
        sl_proto, seed=1202, ddr_bytes=65536,
    ))

    # Pad `[1, 32, 30, 30] -> [1, 32, 32, 32]` (spatial pad=1)
    pd_nodes, pd_inits = [], [
        numpy_helper.from_array(np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64), "pads"),
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), "cval"),
    ]
    pd_x = _append_qdq(pd_nodes, pd_inits, "X", "xin", 0.045, 0)
    pd_nodes.append(helper.make_node("Pad", [pd_x, "pads", "cval"], ["pd_raw"], mode="constant"))
    pd_y = _append_qdq(pd_nodes, pd_inits, "pd_raw", "yout", 0.045, 0)
    pd_nodes.append(helper.make_node("Identity", [pd_y], ["Y"]))
    pd_proto = helper.make_model(
        helper.make_graph(
            pd_nodes, "b4_pad",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 32, 30, 30])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 32, 32, 32])],
            pd_inits,
        ),
        opset_imports=opset21, ir_version=10,
    )
    pairs.append(_build_single_onnx_pair(
        "b4_pad_spatial", "B4_DMA2D_OP",
        "Pad Spatial [1,30,30,32]->[1,32,32,32] (FILL_CONST + COPY_2D)",
        pd_proto, seed=1203, ddr_bytes=(32 * 32 * 32) + 2 * (30 * 30 * 32),
    ))

    # ResizeNearest 2x2 `[1, 64, 16, 16] -> [1, 64, 32, 32]`
    rz_nodes, rz_inits = [], [
        numpy_helper.from_array(np.array([], dtype=np.float32), "roi"),
        numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), "scales"),
    ]
    rz_x = _append_qdq(rz_nodes, rz_inits, "X", "xin", 0.045, -3)
    rz_nodes.append(helper.make_node("Resize", [rz_x, "roi", "scales"], ["rz_raw"], mode="nearest"))
    rz_y = _append_qdq(rz_nodes, rz_inits, "rz_raw", "yout", 0.045, -3)
    rz_nodes.append(helper.make_node("Identity", [rz_y], ["Y"]))
    rz_proto = helper.make_model(
        helper.make_graph(
            rz_nodes, "b4_resize",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 64, 16, 16])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 64, 32, 32])],
            rz_inits,
        ),
        opset_imports=opset21, ir_version=10,
    )
    pairs.append(_build_single_onnx_pair(
        "b4_resize_nearest_2x2", "B4_DMA2D_OP",
        "ResizeNearest 2x2 [1,16,16,64]->[1,32,32,64] (80 KiB)",
        rz_proto, seed=1204, ddr_bytes=16384 + 65536,
    ))

    # --- 4. A2 + A3 + B2: Spatial2DUnit (On-the-Fly Conv2D, Dilated Conv, DWConv, Pool) ---
    def _make_conv_proto(name: str, h: int, w: int, ci: int, co: int, kh: int, pad: int, dil: int, grp: int, seed: int) -> onnx.ModelProto:
        r = np.random.default_rng(seed)
        ns, ins = [], []
        x = _append_qdq(ns, ins, "X", "xin", 0.045, -8)
        wq = _add_conv_w_dq_4d(ns, ins, r, "cw", (co, ci // grp, kh, kh), w_bits=8)
        ins.append(numpy_helper.from_array((r.standard_normal((co,)) * 0.03).astype(np.float32), "cb"))
        ns.append(helper.make_node(
            "Conv", [x, wq, "cb"], ["c_raw"],
            kernel_shape=[kh, kh], pads=[pad, pad, pad, pad], dilations=[dil, dil], group=grp,
        ))
        ns.append(helper.make_node("Relu", ["c_raw"], ["c_relu"]))
        y = _append_qdq(ns, ins, "c_relu", "yout", 0.055, -12)
        ns.append(helper.make_node("Identity", [y], ["Y"]))
        return helper.make_model(
            helper.make_graph(
                ns, name,
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, ci, h, w])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, co, h, w])],
                ins,
            ),
            opset_imports=opset21, ir_version=10,
        )

    pairs.append(_build_single_onnx_pair(
        "a3_conv3x3_32x32_32to64_d1", "A3_SPATIAL2D",
        "Conv3x3 [1,32,32,32->64] d=1 (SPATIAL_IM2COL vs CORE_BASE im2col+GEMM)",
        _make_conv_proto("c32_d1", 32, 32, 32, 64, 3, 1, 1, 1, 1301),
        seed=1301, ddr_bytes=32768 + 65536 + 18432,
    ))
    pairs.append(_build_single_onnx_pair(
        "a3_conv3x3_16x16_64to64_d1", "A3_SPATIAL2D",
        "Conv3x3 [1,16,16,64->64] d=1 (SPATIAL_IM2COL vs CORE_BASE im2col+GEMM)",
        _make_conv_proto("c16_d1", 16, 16, 64, 64, 3, 1, 1, 1, 1302),
        seed=1302, ddr_bytes=16384 + 16384 + 36864,
    ))
    pairs.append(_build_single_onnx_pair(
        "a3_conv3x3_16x16_64to64_d2", "A3_SPATIAL2D",
        "Dilated Conv3x3 [1,16,16,64->64] d=2 (SPATIAL_IM2COL vs CORE_BASE im2col+GEMM)",
        _make_conv_proto("c16_d2", 16, 16, 64, 64, 3, 2, 2, 1, 1303),
        seed=1303, ddr_bytes=16384 + 16384 + 36864,
    ))
    pairs.append(_build_single_onnx_pair(
        "b2_dwconv3x3_32x32x64", "B2_SPATIAL2D",
        "DepthwiseConv3x3 [1,32,32,64] (HW DW_CONV vs VexRiscv CPU)",
        _make_conv_proto("dw32", 32, 32, 64, 64, 3, 1, 1, 64, 1304),
        seed=1304, ddr_bytes=65536 + 65536 + 576,
    ))

    # Pool microbenchmarks (`MaxPool 2x2`, `MaxPool 3x3 s=1`, `AvgPool 2x2`, `GlobalAvgPool`)
    def _make_pool_proto(name: str, op: str, h: int, w: int, c: int, kh: int = 2, st: int = 2, pad: int = 0, out_sc: float = 0.045) -> onnx.ModelProto:
        ns, ins = [], []
        x = _append_qdq(ns, ins, "X", "xin", 0.045, -10)
        if op == "GlobalAveragePool":
            ns.append(helper.make_node("GlobalAveragePool", [x], ["p_raw"]))
            oh, ow = 1, 1
        else:
            ns.append(helper.make_node(op, [x], ["p_raw"], kernel_shape=[kh, kh], strides=[st, st], pads=[pad, pad, pad, pad]))
            oh = (h + 2 * pad - kh) // st + 1
            ow = (w + 2 * pad - kh) // st + 1
        y = _append_qdq(ns, ins, "p_raw", "yout", out_sc, -10 if op == "MaxPool" and out_sc == 0.045 else -6)
        ns.append(helper.make_node("Identity", [y], ["Y"]))
        return helper.make_model(
            helper.make_graph(
                ns, name,
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, c, h, w])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, c, oh, ow])],
                ins,
            ),
            opset_imports=opset21, ir_version=10,
        )

    pairs.append(_build_single_onnx_pair(
        "a2_maxpool_2x2_32x32x64", "A2_SPATIAL2D",
        "MaxPool2D 2x2 s=2 [1,32,32,64]->[1,16,16,64]",
        _make_pool_proto("mp2", "MaxPool", 32, 32, 64, kh=2, st=2, pad=0),
        seed=1305, ddr_bytes=65536 + 16384,
    ))
    pairs.append(_build_single_onnx_pair(
        "a2_maxpool_3x3_16x16x64", "A2_SPATIAL2D",
        "MaxPool2D 3x3 s=1 p=1 [1,16,16,64]->[1,16,16,64] (YOLOv8 SPPF)",
        _make_pool_proto("mp3", "MaxPool", 16, 16, 64, kh=3, st=1, pad=1),
        seed=1306, ddr_bytes=16384 + 16384,
    ))
    pairs.append(_build_single_onnx_pair(
        "a2_avgpool_2x2_32x32x64", "A2_SPATIAL2D",
        "AvgPool2D 2x2 s=2 [1,32,32,64]->[1,16,16,64]",
        _make_pool_proto("ap2", "AveragePool", 32, 32, 64, kh=2, st=2, pad=0, out_sc=0.048),
        seed=1307, ddr_bytes=65536 + 16384,
    ))
    pairs.append(_build_single_onnx_pair(
        "a2_gap_16x16x64", "A2_SPATIAL2D",
        "GlobalAvgPool2D [1,16,16,64]->[1,1,64]",
        _make_pool_proto("gap16", "GlobalAveragePool", 16, 16, 64, out_sc=0.048),
        seed=1308, ddr_bytes=16384 + 64,
    ))

    # --- 5. C1 + B5 + C2: TileTransposeUnit + NormReduceEngine ---
    pairs.append(_build_dual_op(
        "c1_bmm_qkt_transb1", "C1_TRANSFORMER",
        "BatchedMatMul Q@K^T [H=4,S=64,D=32] transB=1 (1.05M OPs)",
        "MatMul", (1, 4, 64, 32), (1, 4, 64, 32), (1, 4, 64, 64),
        seed=1401, ddr_bytes=8192 + 8192 + 16384, trans_b_for_bmm=True,
    ))
    pairs.append(_build_dual_op(
        "c1_bmm_attnv_transb0", "C1_TRANSFORMER",
        "BatchedMatMul Attn@V [H=4,S=64,S=64]@[H=4,S=64,D=32] transB=0",
        "MatMul", (1, 4, 64, 64), (1, 4, 64, 32), (1, 4, 64, 32),
        seed=1402, ddr_bytes=16384 + 8192 + 8192, trans_b_for_bmm=False,
    ))

    # Transpose MAT2D `[1, 128, 128] -> [1, 128, 128]`
    tr2_nodes, tr2_inits = [], []
    tr2_x = _append_qdq(tr2_nodes, tr2_inits, "X", "xin", 0.04, 0)
    tr2_nodes.append(helper.make_node("Transpose", [tr2_x], ["tr_raw"], perm=[0, 2, 1]))
    tr2_y = _append_qdq(tr2_nodes, tr2_inits, "tr_raw", "yout", 0.04, 0)
    tr2_nodes.append(helper.make_node("Identity", [tr2_y], ["Y"]))
    tr2_proto = helper.make_model(
        helper.make_graph(
            tr2_nodes, "b5_mat2d",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 128, 128])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 128, 128])],
            tr2_inits,
        ),
        opset_imports=opset21, ir_version=10,
    )
    pairs.append(_build_single_onnx_pair(
        "b5_transpose_mat2d_128x128", "B5_TRANSFORMER",
        "Transpose2D MAT2D [128,128]->[128,128] (TileTransposeUnit)",
        tr2_proto, seed=1403, ddr_bytes=32768,
    ))

    # Transpose SWAP_MID `[1, 64, 4, 32] -> [1, 4, 64, 32]` (flattened to 3D sequence input via Reshape)
    sw_nodes, sw_inits = [], [
        numpy_helper.from_array(np.array([1, 64, 4, 32], dtype=np.int64), "sh4_in"),
        numpy_helper.from_array(np.array([1, 256, 32], dtype=np.int64), "sh3_out"),
    ]
    sw_x = _append_qdq(sw_nodes, sw_inits, "X", "xin", 0.04, 0)
    sw_nodes.extend([
        helper.make_node("Reshape", [sw_x, "sh4_in"], ["x4"]),
        helper.make_node("Transpose", ["x4"], ["tr4"], perm=[0, 2, 1, 3]),
        helper.make_node("Reshape", ["tr4", "sh3_out"], ["tr3"]),
    ])
    sw_y = _append_qdq(sw_nodes, sw_inits, "tr3", "yout", 0.04, 0)
    sw_nodes.append(helper.make_node("Identity", [sw_y], ["Y"]))
    sw_proto = helper.make_model(
        helper.make_graph(
            sw_nodes, "b5_swapmid",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 256, 32])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 256, 32])],
            sw_inits,
        ),
        opset_imports=opset21, ir_version=10,
    )
    pairs.append(_build_single_onnx_pair(
        "b5_transpose_swapmid_1x64x4x32", "B5_TRANSFORMER",
        "Transpose SWAP_MID [1,64,4,32]->[1,4,64,32] (MHSA head split)",
        sw_proto, seed=1404, ddr_bytes=16384,
    ))

    # LayerNorm / RMSNorm / Row-Softmax (`NormReduceEngine` vs CPU)
    def _make_norm_or_sm_proto(name: str, kind: str, rows: int, cols: int, seed: int) -> onnx.ModelProto:
        r = np.random.default_rng(seed)
        ns, ins = [], []
        x = _append_qdq(ns, ins, "X", "xin", 0.05, 0)
        if kind == "layernorm":
            ins.extend([
                numpy_helper.from_array(r.uniform(0.85, 1.15, size=(cols,)).astype(np.float32), "g"),
                numpy_helper.from_array(r.uniform(-0.04, 0.04, size=(cols,)).astype(np.float32), "b"),
            ])
            ns.append(helper.make_node("LayerNormalization", [x, "g", "b"], ["n_raw"], axis=-1, epsilon=1e-5))
            y = _append_qdq(ns, ins, "n_raw", "yout", 0.055, 0)
        elif kind == "rmsnorm":
            ins.append(numpy_helper.from_array(r.uniform(0.85, 1.15, size=(cols,)).astype(np.float32), "g"))
            ns.append(helper.make_node("SimplifiedLayerNormalization", [x, "g"], ["n_raw"], axis=-1, epsilon=1e-5))
            y = _append_qdq(ns, ins, "n_raw", "yout", 0.055, 0)
        else:
            ns.append(helper.make_node("Softmax", [x], ["n_raw"], axis=-1))
            y = _append_qdq(ns, ins, "n_raw", "yout", 1.0 / 128.0, -128)
        ns.append(helper.make_node("Identity", [y], ["Y"]))
        return helper.make_model(
            helper.make_graph(
                ns, name,
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, rows, cols])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, rows, cols])],
                ins,
            ),
            opset_imports=opset21, ir_version=10,
        )

    for tag, rows, cols, sd in [
        ("c2_layernorm_64x128", 64, 128, 1405),
        ("c2_layernorm_50x192", 50, 192, 1406),
        ("c2_layernorm_16x512", 16, 512, 1407),
    ]:
        pairs.append(_build_single_onnx_pair(
            tag, "C2_NORM_REDUCE", f"LayerNorm [{rows},{cols}] (NormReduceEngine vs CPU)",
            _make_norm_or_sm_proto(tag, "layernorm", rows, cols, sd),
            seed=sd, ddr_bytes=2 * rows * cols + 12 * cols,
        ))

    for tag, rows, cols, sd in [
        ("c2_rmsnorm_64x128", 64, 128, 1408),
        ("c2_rmsnorm_16x512", 16, 512, 1409),
    ]:
        pairs.append(_build_single_onnx_pair(
            tag, "C2_NORM_REDUCE", f"RMSNorm [{rows},{cols}] (NormReduceEngine vs CPU)",
            _make_norm_or_sm_proto(tag, "rmsnorm", rows, cols, sd),
            seed=sd, ddr_bytes=2 * rows * cols + 12 * cols,
        ))

    pairs.append(_build_single_onnx_pair(
        "c2_softmax_4x64x64", "C2_NORM_REDUCE",
        "RowSoftmax [4,64,64] (256 rows x 64, NormReduceEngine vs CPU)",
        _make_norm_or_sm_proto("sm_256x64", "softmax", 256, 64, 1410),
        seed=1410, ddr_bytes=2 * 256 * 64,
    ))
    pairs.append(_build_single_onnx_pair(
        "c2_softmax_50x197", "C2_NORM_REDUCE",
        "RowSoftmax [50,197] (ViT non-16-aligned S=197, NormReduceEngine vs CPU)",
        _make_norm_or_sm_proto("sm_50x197", "softmax", 50, 197, 1411),
        seed=1411, ddr_bytes=2 * 50 * 208,
    ))

    return pairs


# Experiment B: `W4A8` (`128 MAC/cyc`) vs `W8A8` (`64 MAC/cyc`) Scaling & Bandwidth Curve ----------

def build_exp_b_lowbit_scaling_suite() -> dict[str, list[BenchWorkload]]:
    """Build real-silicon `W4A8` vs `W8A8` K-sweep, large-GEMM, small-`M` GEMV & Spatial Conv workloads."""
    cfg_full = HardwareConfig(features="FULL")
    opset21  = [helper.make_opsetid("", 21)]

    def _make_gemm_wl(
        name: str,
        cat: str,
        m_rows: int,
        k_cols: int,
        n_cols: int,
        w_bits: int,
        group_size: int,
        in_vec: np.ndarray,
        w_kn_fp: np.ndarray,
        b_fp: np.ndarray,
    ) -> BenchWorkload:
        rng = np.random.default_rng(2000 + k_cols + n_cols + w_bits + group_size)
        ns, ins = [], []
        x = _append_qdq(ns, ins, "X", "xin", 0.042, -5)
        w = _add_w_dq_2d(ns, ins, rng, "gw", k_cols, n_cols, w_bits=w_bits, group_size=group_size, w_kn_fp=w_kn_fp)
        ins.append(numpy_helper.from_array(b_fp, "gb"))
        ns.append(helper.make_node("MatMul", [x, w], ["mm_raw"]))
        ns.append(helper.make_node("Add", ["mm_raw", "gb"], ["mm_b"]))
        y = _append_qdq(ns, ins, "mm_b", "yout", 0.075, 2)
        ns.append(helper.make_node("Identity", [y], ["Y"]))
        proto = helper.make_model(
            helper.make_graph(
                ns, name,
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, m_rows, k_cols])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, m_rows, n_cols])],
                ins,
            ),
            opset_imports=opset21, ir_version=10,
        )
        m_tiles = align_up(m_rows, cfg_full.tile_m) // cfg_full.tile_m
        n_tiles = align_up(n_cols, cfg_full.tile_n) // cfg_full.tile_n
        comp    = compile_onnx_to_package(proto, hw_config=cfg_full)
        # Compute exact DDR bytes moved across all `(m_tiles, n_tiles)` tile dispatches:
        w_bytes_per_nt = comp.header.weights_bytes // max(1, n_tiles)
        epi_bytes_tot  = align_up(12 * align_up(n_cols, cfg_full.tile_n), 16)
        ddr_moved = (
            m_tiles * n_tiles * w_bytes_per_nt +
            n_tiles * (m_rows * k_cols) +
            m_tiles * epi_bytes_tot +
            (m_rows * n_cols)
        )
        q_tag = f"w8_per_ch" if w_bits == 8 else (f"w4_g{group_size}" if group_size > 0 else "w4_per_ch")
        return _compile_qdq_proto_to_workload(
            name=name, category=cat,
            description=f"GEMM [{m_rows},{k_cols}]@[{k_cols},{n_cols}] ({q_tag})",
            model_proto=proto, hw_cfg=cfg_full, input_vec=in_vec,
            extra_meta={
                "m_logical": m_rows, "k_logical": k_cols, "n_logical": n_cols,
                "w_bits": w_bits, "group_size": group_size, "quant_mode": q_tag,
                "output_tiles": m_tiles * n_tiles,
                "ddr_bytes_moved": ddr_moved,
            },
        )

    quant_modes = [
        ("w8_per_ch", 8, 0),
        ("w4_per_ch", 4, 0),
        ("w4_g128",   4, 128),
        ("w4_g64",    4, 64),
        ("w4_g32",    4, 32),
        ("w4_g16",    4, 16),
    ]

    # B1. Compute-Bound `[64, K] @ [K, 64]` K-Sweep (`K = 64, 128, 256, 512, 1024`) + Large Square/Rect GEMMs
    k_sweep_wls: list[BenchWorkload] = []
    for k in (64, 128, 256, 512, 1024):
        rng_k = np.random.default_rng(2100 + k)
        in_k  = rng_k.integers(-128, 128, size=(64 * k,), dtype=np.int8)
        w_k   = (rng_k.standard_normal((k, 64)) * 0.14).astype(np.float32)
        b_k   = (rng_k.standard_normal((64,)) * 0.03).astype(np.float32)
        for q_tag, wb, gs in quant_modes:
            k_sweep_wls.append(_make_gemm_wl(
                f"ksweep_64x{k}x64_{q_tag}", "exp_b_ksweep",
                64, k, 64, wb, gs, in_k, w_k, b_k,
            ))

    large_gemm_wls: list[BenchWorkload] = []
    # `[128, 256] @ [256, 128]` across all 6 modes + `[128, 512] @ [512, 128]` & `[128, 1024] @ [1024, 128]` peak probes
    rng_l1 = np.random.default_rng(2256)
    in_l1  = rng_l1.integers(-128, 128, size=(128 * 256,), dtype=np.int8)
    w_l1   = (rng_l1.standard_normal((256, 128)) * 0.14).astype(np.float32)
    b_l1   = (rng_l1.standard_normal((128,)) * 0.03).astype(np.float32)
    for q_tag, wb, gs in quant_modes:
        large_gemm_wls.append(_make_gemm_wl(
            f"gemm_128x256x128_{q_tag}", "exp_b_large_gemm",
            128, 256, 128, wb, gs, in_l1, w_l1, b_l1,
        ))

    for m_b, k_big, n_b in [(128, 512, 128), (128, 1024, 128), (64, 240, 128), (16, 496, 128)]:
        rng_lb = np.random.default_rng(2300 + m_b + k_big)
        in_lb  = rng_lb.integers(-128, 128, size=(m_b * k_big,), dtype=np.int8)
        w_lb   = (rng_lb.standard_normal((k_big, n_b)) * 0.14).astype(np.float32)
        b_lb   = (rng_lb.standard_normal((n_b,)) * 0.03).astype(np.float32)
        q_list = [("w8_per_ch", 8, 0), ("w4_per_ch", 4, 0)]
        if (k_big % 128) == 0:
            q_list.extend([("w4_g128", 4, 128), ("w4_g64", 4, 64)])
        else:
            q_list.append(("w4_g16", 4, 16))
        for q_tag, wb, gs in q_list:
            large_gemm_wls.append(_make_gemm_wl(
                f"gemm_{m_b}x{k_big}x{n_b}_{q_tag}", "exp_b_large_gemm",
                m_b, k_big, n_b, wb, gs, in_lb, w_lb, b_lb,
            ))

    # B2. Memory-Bound Small-`M` `GEMV` / Token-Decode Sweep (`M = 1, 2, 4, 8, 16, 32, 64` on `[M, 512] @ [512, 256]`)
    gemv_m_wls: list[BenchWorkload] = []
    rng_mv = np.random.default_rng(2400)
    w_mv   = (rng_mv.standard_normal((512, 256)) * 0.14).astype(np.float32)
    b_mv   = (rng_mv.standard_normal((256,)) * 0.03).astype(np.float32)
    in_m64 = rng_mv.integers(-128, 128, size=(64, 512), dtype=np.int8)
    for m_rows in (1, 2, 4, 8, 16, 32, 64):
        in_sub = np.ascontiguousarray(in_m64[:m_rows].reshape(-1))
        for q_tag, wb, gs in [("w8_per_ch", 8, 0), ("w4_per_ch", 4, 0), ("w4_g64", 4, 64)]:
            gemv_m_wls.append(_make_gemm_wl(
                f"gemv_m{m_rows}_512x256_{q_tag}", "exp_b_gemv_msweep",
                m_rows, 512, 256, wb, gs, in_sub, w_mv, b_mv,
            ))

    # B3. Spatial `3x3 Conv2D` `W4A8` vs `W8A8` (`[1, 16, 16, 64 -> 128]`)
    spatial_conv_wls: list[BenchWorkload] = []
    rng_sc = np.random.default_rng(2500)
    in_sc  = rng_sc.integers(-128, 128, size=(16 * 16 * 64,), dtype=np.int8)
    w_sc4d = (rng_sc.standard_normal((128, 64, 3, 3)) * 0.13).astype(np.float32)
    b_sc   = (rng_sc.standard_normal((128,)) * 0.03).astype(np.float32)
    for q_tag, wb, gs in [("w8_per_ch", 8, 0), ("w4_per_ch", 4, 0), ("w4_g64", 4, 64), ("w4_g32", 4, 32)]:
        ns, ins = [], []
        x = _append_qdq(ns, ins, "X", "xin", 0.045, -6)
        w = _add_conv_w_dq_4d(ns, ins, rng_sc, "cw", (128, 64, 3, 3), w_bits=wb, group_size=gs, w_fp_override=w_sc4d)
        ins.append(numpy_helper.from_array(b_sc, "cb"))
        ns.append(helper.make_node("Conv", [x, w, "cb"], ["c_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        ns.append(helper.make_node("Relu", ["c_raw"], ["c_relu"]))
        y = _append_qdq(ns, ins, "c_relu", "yout", 0.06, -10)
        ns.append(helper.make_node("Identity", [y], ["Y"]))
        proto = helper.make_model(
            helper.make_graph(
                ns, f"conv3x3_w4_vs_w8_{q_tag}",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 64, 16, 16])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 128, 16, 16])],
                ins,
            ),
            opset_imports=opset21, ir_version=10,
        )
        spatial_conv_wls.append(_compile_qdq_proto_to_workload(
            name=f"conv3x3_16x16_64to128_{q_tag}", category="exp_b_spatial_conv",
            description=f"Conv3x3 [1,16,16,64->128] ({q_tag})",
            model_proto=proto, hw_cfg=cfg_full, input_vec=in_sc,
            extra_meta={"w_bits": wb, "group_size": gs, "quant_mode": q_tag},
        ))

    return {
        "k_sweep":      k_sweep_wls,
        "large_gemm":   large_gemm_wls,
        "gemv_msweep":  gemv_m_wls,
        "spatial_conv": spatial_conv_wls,
    }


# Experiment C: End-to-End Progressive `HWFeature` Ablation Network Builders -----------------------

def _build_ablation_resnet_onnx(w4_body: bool, seed: int = 3101) -> onnx.ModelProto:
    """ResNet Backbone (`16x16x3 -> Stem16 -> ResBlock16 -> s=2 ResBlock32 -> Dilated d=2 Conv32 -> GAP -> FC12`)."""
    rng = np.random.default_rng(seed)
    wb  = 4 if w4_body else 8
    gs  = 16 if w4_body else 0
    ns, ins = [], []

    x0 = _append_qdq(ns, ins, "X", "in0", 0.035, 0)
    w0 = _add_conv_w_dq_4d(ns, ins, rng, "stem", (16, 3, 3, 3), w_bits=8)
    ins.append(numpy_helper.from_array((rng.standard_normal((16,)) * 0.03).astype(np.float32), "stem_b"))
    ns.extend([
        helper.make_node("Conv", [x0, w0, "stem_b"], ["st_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["st_raw"], ["st_r"]),
    ])
    s0 = _append_qdq(ns, ins, "st_r", "s0", 0.05, 0)

    # Residual Block 1 (`16 -> 16 -> Add`)
    w1 = _add_conv_w_dq_4d(ns, ins, rng, "r1a", (16, 16, 3, 3), w_bits=wb, group_size=gs)
    w2 = _add_conv_w_dq_4d(ns, ins, rng, "r1b", (16, 16, 3, 3), w_bits=wb, group_size=gs)
    ns.extend([
        helper.make_node("Conv", [s0, w1], ["r1a_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["r1a_raw"], ["r1a_r"]),
    ])
    r1a = _append_qdq(ns, ins, "r1a_raw" if False else "r1a_r", "r1a_q", 0.05, 0)
    ns.append(helper.make_node("Conv", [r1a, w2], ["r1b_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
    r1b = _append_qdq(ns, ins, "r1b_raw", "r1b_q", 0.05, 0)
    ns.extend([
        helper.make_node("Add", [s0, r1b], ["res1_raw"]),
        helper.make_node("Relu", ["res1_raw"], ["res1_r"]),
    ])
    x1 = _append_qdq(ns, ins, "res1_r", "x1_q", 0.055, 0)

    # Stride-2 Downsample Residual Block (`16 -> 32`, `8x8x32`) + Dilated `d=2` `3x3` (`32 -> 32`)
    w_ds  = _add_conv_w_dq_4d(ns, ins, rng, "ds", (32, 16, 3, 3), w_bits=wb, group_size=gs)
    w_sk  = _add_conv_w_dq_4d(ns, ins, rng, "sk", (32, 16, 1, 1), w_bits=wb, group_size=gs)
    w_dil = _add_conv_w_dq_4d(ns, ins, rng, "dil", (32, 32, 3, 3), w_bits=wb, group_size=32 if w4_body else 0)
    ns.extend([
        helper.make_node("Conv", [x1, w_ds], ["ds_raw"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["ds_raw"], ["ds_r"]),
    ])
    ds_q = _append_qdq(ns, ins, "ds_r", "ds_q", 0.055, 0)
    ns.append(helper.make_node("Conv", [ds_q, w_dil], ["dil_raw"], kernel_shape=[3, 3], dilations=[2, 2], pads=[2, 2, 2, 2]))
    dil_q = _append_qdq(ns, ins, "dil_raw", "dil_q", 0.055, 0)
    ns.append(helper.make_node("Conv", [x1, w_sk], ["sk_raw"], kernel_shape=[1, 1], strides=[2, 2]))
    sk_q = _append_qdq(ns, ins, "sk_raw", "sk_q", 0.055, 0)
    ns.extend([
        helper.make_node("Add", [sk_q, dil_q], ["res2_raw"]),
        helper.make_node("Relu", ["res2_raw"], ["res2_r"]),
    ])
    x2 = _append_qdq(ns, ins, "res2_r", "x2_q", 0.06, 0)

    # GAP -> Flatten -> W8 FC(32 -> 12)
    ns.append(helper.make_node("GlobalAveragePool", [x2], ["gap_raw"]))
    gap_q = _append_qdq(ns, ins, "gap_raw", "gap_q", 0.06, 0)
    ns.append(helper.make_node("Flatten", [gap_q], ["flat"], axis=1))
    w_fc = _add_w_dq_2d(ns, ins, rng, "fc", 32, 12, w_bits=8)
    ins.append(numpy_helper.from_array((rng.standard_normal((12,)) * 0.03).astype(np.float32), "fc_b"))
    ns.extend([
        helper.make_node("MatMul", ["flat", w_fc], ["fc_mm"]),
        helper.make_node("Add", ["fc_mm", "fc_b"], ["fc_raw"]),
    ])
    y = _append_qdq(ns, ins, "fc_raw", "yout", 0.075, 0)
    ns.append(helper.make_node("Identity", [y], ["Y"]))

    return helper.make_model(
        helper.make_graph(
            ns, f"ablation_resnet_w{wb}",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 16, 16])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 12])],
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 21)], ir_version=10,
    )


def _build_ablation_mbv3_yolo_unet_onnx(kind: str, w4_body: bool, seed: int = 3201) -> onnx.ModelProto:
    """Build matched `W8A8` (`w4_body=False`) & `W4A8` (`w4_body=True`) MobileNetV3-SE, YOLOv8-SPPF & U-Net models."""
    rng = np.random.default_rng(seed)
    wb  = 4 if w4_body else 8
    gs  = 16 if w4_body else 0
    ns, ins = [], []

    if kind == "mbv3_se":
        # MobileNetV3-SE: W8 Stem(16) + SiLU -> W4/W8 Expand1x1(32) + HardSwish -> DWConv3x3(32,s=2) -> SE(GAP+W4/W8+Sigmoid+Mul) -> Proj1x1(32) -> GAP -> W8 FC(10)
        x0 = _append_qdq(ns, ins, "X", "in0", 0.035, 0)
        w_st = _add_conv_w_dq_4d(ns, ins, rng, "st", (16, 3, 3, 3), w_bits=8)
        ns.append(helper.make_node("Conv", [x0, w_st], ["st_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        st_q = _append_qdq(ns, ins, "st_raw", "st_q", 0.05, 0)
        ns.append(helper.make_node("Sigmoid", [st_q], ["st_sig"]))
        st_sg = _append_qdq(ns, ins, "st_sig", "st_sg", 1.0 / 128.0, -128)
        ns.append(helper.make_node("Mul", [st_q, st_sg], ["st_silu"]))
        x1 = _append_qdq(ns, ins, "st_silu", "x1", 0.048, 0)

        w_ex = _add_conv_w_dq_4d(ns, ins, rng, "ex", (32, 16, 1, 1), w_bits=wb, group_size=gs)
        ns.append(helper.make_node("Conv", [x1, w_ex], ["ex_raw"], kernel_shape=[1, 1]))
        ex_q = _append_qdq(ns, ins, "ex_raw", "ex_q", 0.055, 0)
        ns.append(helper.make_node("HardSwish", [ex_q], ["ex_hs"]))
        x2 = _append_qdq(ns, ins, "ex_hs", "x2", 0.055, 0)

        w_dw = _add_conv_w_dq_4d(ns, ins, rng, "dw", (32, 1, 3, 3), w_bits=8)
        ns.extend([
            helper.make_node("Conv", [x2, w_dw], ["dw_raw"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], group=32),
            helper.make_node("Relu", ["dw_raw"], ["dw_r"]),
        ])
        x_dw = _append_qdq(ns, ins, "dw_r", "xdw", 0.055, 0)

        ns.append(helper.make_node("GlobalAveragePool", [x_dw], ["gap1"]))
        g1 = _append_qdq(ns, ins, "gap1", "g1", 0.055, 0)
        w_s1 = _add_conv_w_dq_4d(ns, ins, rng, "s1", (16, 32, 1, 1), w_bits=wb, group_size=gs)
        w_s2 = _add_conv_w_dq_4d(ns, ins, rng, "s2", (32, 16, 1, 1), w_bits=wb, group_size=gs)
        ns.extend([
            helper.make_node("Conv", [g1, w_s1], ["s1_raw"], kernel_shape=[1, 1]),
            helper.make_node("Relu", ["s1_raw"], ["s1_r"]),
        ])
        s1_q = _append_qdq(ns, ins, "s1_r", "s1_q", 0.05, 0)
        ns.append(helper.make_node("Conv", [s1_q, w_s2], ["s2_raw"], kernel_shape=[1, 1]))
        s2_q = _append_qdq(ns, ins, "s2_raw", "s2_q", 0.06, 0)
        ns.append(helper.make_node("Sigmoid", [s2_q], ["se_sig"]))
        se_g = _append_qdq(ns, ins, "se_sig", "se_g", 1.0 / 128.0, -128)
        ns.append(helper.make_node("Mul", [x_dw, se_g], ["se_mul"]))
        x3 = _append_qdq(ns, ins, "se_mul", "x3", 0.055, 0)

        w_pj = _add_conv_w_dq_4d(ns, ins, rng, "pj", (32, 32, 1, 1), w_bits=wb, group_size=gs)
        ns.append(helper.make_node("Conv", [x3, w_pj], ["pj_raw"], kernel_shape=[1, 1]))
        x4 = _append_qdq(ns, ins, "pj_raw", "x4", 0.06, 0)
        ns.append(helper.make_node("GlobalAveragePool", [x4], ["gap2"]))
        g2 = _append_qdq(ns, ins, "gap2", "g2", 0.06, 0)
        ns.append(helper.make_node("Flatten", [g2], ["flat"], axis=1))
        w_fc = _add_w_dq_2d(ns, ins, rng, "fc", 32, 10, w_bits=8)
        ns.append(helper.make_node("MatMul", ["flat", w_fc], ["y_raw"]))
        y = _append_qdq(ns, ins, "y_raw", "yout", 0.075, 0)
        ns.append(helper.make_node("Identity", [y], ["Y"]))
        return helper.make_model(
            helper.make_graph(
                ns, f"mbv3_se_w{wb}",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 16, 16])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 10])],
                ins,
            ),
            opset_imports=[helper.make_opsetid("", 21)], ir_version=10,
        )

    if kind == "yolov8_sppf":
        # YOLOv8-SPPF Neck+Head: Stem(16,s=2) -> Conv(32,s=2) -> SPPF(3x MaxPool5x5 + Concat128 -> Conv1x1 32) -> Resize2x + Concat -> Conv3x3(32)
        x0 = _append_qdq(ns, ins, "X", "in0", 0.035, 0)
        w1 = _add_conv_w_dq_4d(ns, ins, rng, "c1", (16, 3, 3, 3), w_bits=8)
        w2 = _add_conv_w_dq_4d(ns, ins, rng, "c2", (32, 16, 3, 3), w_bits=wb, group_size=gs)
        ns.extend([
            helper.make_node("Conv", [x0, w1], ["c1_raw"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["c1_raw"], ["c1_r"]),
        ])
        p3 = _append_qdq(ns, ins, "c1_r", "p3", 0.05, 0)  # [1, 16, 10, 10]
        ns.extend([
            helper.make_node("Conv", [p3, w2], ["c2_raw"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["c2_raw"], ["c2_r"]),
        ])
        p4 = _append_qdq(ns, ins, "c2_r", "p4", 0.05, 0)  # [1, 32, 5, 5]

        # SPPF: 3x MaxPool 3x3 s=1 p=1 + 4-way Concat -> Conv1x1(128 -> 32)
        ns.append(helper.make_node("MaxPool", [p4], ["m1_raw"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]))
        m1 = _append_qdq(ns, ins, "m1_raw", "m1", 0.05, 0)
        ns.append(helper.make_node("MaxPool", [m1], ["m2_raw"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]))
        m2 = _append_qdq(ns, ins, "m2_raw", "m2", 0.05, 0)
        ns.append(helper.make_node("MaxPool", [m2], ["m3_raw"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]))
        m3 = _append_qdq(ns, ins, "m3_raw", "m3", 0.05, 0)
        ns.append(helper.make_node("Concat", [p4, m1, m2, m3], ["sppf_cat_raw"], axis=1))
        sppf_cat = _append_qdq(ns, ins, "sppf_cat_raw", "sppf_cat", 0.05, 0)

        w_sp = _add_conv_w_dq_4d(ns, ins, rng, "sp_cv", (32, 128, 1, 1), w_bits=wb, group_size=32 if w4_body else 0)
        ns.extend([
            helper.make_node("Conv", [sppf_cat, w_sp], ["sp_raw"], kernel_shape=[1, 1]),
            helper.make_node("HardSwish", [_append_qdq(ns, ins, "sp_raw", "sp_pre", 0.055, 0)], ["sp_hs"]),
        ])
        sp_out = _append_qdq(ns, ins, "sp_hs", "sp_out", 0.05, 0)

        ins.extend([
            numpy_helper.from_array(np.array([], dtype=np.float32), "roi"),
            numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), "sc2x"),
        ])
        ns.append(helper.make_node("Resize", [sp_out, "roi", "sc2x"], ["up_raw"], mode="nearest"))
        up_q = _append_qdq(ns, ins, "up_raw", "up_q", 0.05, 0)
        ns.append(helper.make_node("Concat", [p3, up_q], ["neck_cat_raw"], axis=1))
        neck_cat = _append_qdq(ns, ins, "neck_cat_raw", "neck_cat", 0.05, 0)

        w_hd = _add_conv_w_dq_4d(ns, ins, rng, "hd", (32, 48, 3, 3), w_bits=wb, group_size=gs)
        ns.extend([
            helper.make_node("Conv", [neck_cat, w_hd], ["hd_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["hd_raw"], ["hd_r"]),
        ])
        y = _append_qdq(ns, ins, "hd_r", "yout", 0.06, 0)
        ns.append(helper.make_node("Identity", [y], ["Y"]))
        return helper.make_model(
            helper.make_graph(
                ns, f"yolov8_sppf_w{wb}",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 20, 20])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 32, 10, 10])],
                ins,
            ),
            opset_imports=[helper.make_opsetid("", 21)], ir_version=10,
        )

    # U-Net Deconv + ASPP Neck (`[1, 3, 16, 16] -> Enc16 -> MaxPool -> Bottleneck32 + d=2 ASPP -> ConvTranspose2D 2x2 -> Skip Concat -> FuseConv -> SegHead`)
    x0 = _append_qdq(ns, ins, "X", "in0", 0.035, 0)
    w_e1 = _add_conv_w_dq_4d(ns, ins, rng, "e1", (16, 3, 3, 3), w_bits=8)
    ns.extend([
        helper.make_node("Conv", [x0, w_e1], ["e1_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["e1_raw"], ["e1_r"]),
    ])
    enc1 = _append_qdq(ns, ins, "e1_r", "enc1", 0.05, 0)
    ns.append(helper.make_node("MaxPool", [enc1], ["mp_raw"], kernel_shape=[2, 2], strides=[2, 2]))
    mp1 = _append_qdq(ns, ins, "mp_raw", "mp1", 0.05, 0)

    w_bn  = _add_conv_w_dq_4d(ns, ins, rng, "bn", (32, 16, 3, 3), w_bits=wb, group_size=gs)
    w_asp = _add_conv_w_dq_4d(ns, ins, rng, "asp", (32, 32, 3, 3), w_bits=wb, group_size=32 if w4_body else 0)
    ns.extend([
        helper.make_node("Conv", [mp1, w_bn], ["bn_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["bn_raw"], ["bn_r"]),
    ])
    bn_q = _append_qdq(ns, ins, "bn_r", "bn_q", 0.055, 0)
    ns.extend([
        helper.make_node("Conv", [bn_q, w_asp], ["asp_raw"], kernel_shape=[3, 3], dilations=[2, 2], pads=[2, 2, 2, 2]),
        helper.make_node("Relu", ["asp_raw"], ["asp_r"]),
    ])
    asp_q = _append_qdq(ns, ins, "asp_r", "asp_q", 0.055, 0)

    w_up = _add_conv_w_dq_4d(ns, ins, rng, "up", (32, 16, 2, 2), w_bits=wb, group_size=32 if w4_body else 0, is_deconv_iohw=True)
    ns.append(helper.make_node("ConvTranspose", [asp_q, w_up], ["up_raw"], kernel_shape=[2, 2], strides=[2, 2]))
    up_q = _append_qdq(ns, ins, "up_raw", "up_q", 0.05, 0)
    ns.append(helper.make_node("Concat", [enc1, up_q], ["cat_raw"], axis=1))
    cat_q = _append_qdq(ns, ins, "cat_raw", "cat_q", 0.05, 0)

    w_fu = _add_conv_w_dq_4d(ns, ins, rng, "fu", (16, 32, 3, 3), w_bits=wb, group_size=32 if w4_body else 0)
    ns.extend([
        helper.make_node("Conv", [cat_q, w_fu], ["fu_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["fu_raw"], ["fu_r"]),
    ])
    y = _append_qdq(ns, ins, "fu_r", "yout", 0.06, 0)
    ns.append(helper.make_node("Identity", [y], ["Y"]))
    return helper.make_model(
        helper.make_graph(
            ns, f"unet_deconv_w{wb}",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 16, 16])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 16, 16, 16])],
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 21)], ir_version=10,
    )


def _append_qdq_mhsa(
    ns: list[onnx.NodeProto],
    ins: list[onnx.TensorProto],
    rng: np.random.Generator,
    prefix: str,
    x_in: str,
    seq_len: int,
    d_model: int,
    n_heads: int,
    w_bits: int,
    block_size: int = 16,
    act_dt: int = TensorProto.INT8,
    zp: int = 0,
) -> str:
    """Append a QDQ Multi-Head Self-Attention block supporting both `W8A8` and `W4A8` (`MatMulNBits`)."""
    head_dim = d_model // n_heads
    ins.extend([
        numpy_helper.from_array(np.array([1, seq_len, n_heads, head_dim], dtype=np.int64), f"{prefix}_sh4"),
        numpy_helper.from_array(np.array([1, seq_len, d_model], dtype=np.int64), f"{prefix}_sh3"),
        numpy_helper.from_array(np.array(1.0 / math.sqrt(head_dim), dtype=np.float32), f"{prefix}_sc"),
    ])
    q = _append_matmul_nbits_or_w8_proj(ns, ins, rng, f"{prefix}_q", x_in, d_model, d_model, w_bits, block_size, 0.055, zp, act_dt)
    k = _append_matmul_nbits_or_w8_proj(ns, ins, rng, f"{prefix}_k", x_in, d_model, d_model, w_bits, block_size, 0.055, zp, act_dt, explicit_zp=True)
    v = _append_matmul_nbits_or_w8_proj(ns, ins, rng, f"{prefix}_v", x_in, d_model, d_model, w_bits, block_size, 0.055, zp, act_dt, explicit_zp=True)

    for tag, src in [("q", q), ("k", k), ("v", v)]:
        ns.append(helper.make_node("Reshape", [src, f"{prefix}_sh4"], [f"{prefix}_{tag}4"]))
    ns.append(helper.make_node("Transpose", [f"{prefix}_q4"], [f"{prefix}_qh"], perm=[0, 2, 1, 3]))
    ns.append(helper.make_node("Transpose", [f"{prefix}_v4"], [f"{prefix}_vh"], perm=[0, 2, 1, 3]))
    ns.append(helper.make_node("Transpose", [f"{prefix}_k4"], [f"{prefix}_kh"], perm=[0, 2, 1, 3]))
    ns.append(helper.make_node("Transpose", [f"{prefix}_kh"], [f"{prefix}_kt"], perm=[0, 1, 3, 2]))

    ns.append(helper.make_node("MatMul", [f"{prefix}_qh", f"{prefix}_kt"], [f"{prefix}_qk_raw"]))
    ns.append(helper.make_node("Mul", [f"{prefix}_qk_raw", f"{prefix}_sc"], [f"{prefix}_qk_sc"]))
    qk_q = _append_qdq(ns, ins, f"{prefix}_qk_sc", f"{prefix}_qk_q", 0.075, zp, act_dt)
    ns.append(helper.make_node("Softmax", [qk_q], [f"{prefix}_sm_raw"], axis=-1))
    sm_zp = 0 if act_dt == TensorProto.UINT8 else -128
    sm_sc = (1.0 / 255.0) if act_dt == TensorProto.UINT8 else (1.0 / 128.0)
    sm_q  = _append_qdq(ns, ins, f"{prefix}_sm_raw", f"{prefix}_sm_q", sm_sc, sm_zp, act_dt)
    ns.append(helper.make_node("MatMul", [sm_q, f"{prefix}_vh"], [f"{prefix}_ctx_raw"]))
    ctx_q = _append_qdq(ns, ins, f"{prefix}_ctx_raw", f"{prefix}_ctx_q", 0.055, zp, act_dt)
    ns.append(helper.make_node("Transpose", [ctx_q], [f"{prefix}_ctx_tr"], perm=[0, 2, 1, 3]))
    ns.append(helper.make_node("Reshape", [f"{prefix}_ctx_tr", f"{prefix}_sh3"], [f"{prefix}_ctx3"]))
    return _append_matmul_nbits_or_w8_proj(ns, ins, rng, f"{prefix}_o", f"{prefix}_ctx3", d_model, d_model, w_bits, block_size, 0.06, zp, act_dt)


def _build_ablation_seq_transformer_onnx(kind: str, w_bits: int, seq_len: int, d_model: int, n_heads: int, ffn_dim: int, n_blocks: int, seed: int) -> onnx.ModelProto:
    """Build matched `W8A8` & `W4A8` (`MatMulNBits`) BERT (`LayerNorm+GELU`) or LLaMA (`RMSNorm+SwiGLU`) models."""
    rng = np.random.default_rng(seed)
    ns, ins = [], []
    cur = _append_qdq(ns, ins, "X", "in0", 0.045, 0)

    for b in range(n_blocks):
        pfx = f"b{b}"
        if kind == "bert":
            ins.extend([
                numpy_helper.from_array(rng.uniform(0.88, 1.12, size=(d_model,)).astype(np.float32), f"{pfx}_ln1_g"),
                numpy_helper.from_array(rng.uniform(-0.03, 0.03, size=(d_model,)).astype(np.float32), f"{pfx}_ln1_b"),
                numpy_helper.from_array(rng.uniform(0.88, 1.12, size=(d_model,)).astype(np.float32), f"{pfx}_ln2_g"),
                numpy_helper.from_array(rng.uniform(-0.03, 0.03, size=(d_model,)).astype(np.float32), f"{pfx}_ln2_b"),
            ])
            ns.append(helper.make_node("LayerNormalization", [cur, f"{pfx}_ln1_g", f"{pfx}_ln1_b"], [f"{pfx}_ln1_r"], axis=-1, epsilon=1e-5))
            n1 = _append_qdq(ns, ins, f"{pfx}_ln1_r", f"{pfx}_ln1", 0.048, 0)
            at = _append_qdq_mhsa(ns, ins, rng, f"{pfx}_mhsa", n1, seq_len, d_model, n_heads, w_bits, block_size=16)
            ns.append(helper.make_node("Add", [cur, at], [f"{pfx}_r1_raw"]))
            r1 = _append_qdq(ns, ins, f"{pfx}_r1_raw", f"{pfx}_r1", 0.06, 0)

            ns.append(helper.make_node("LayerNormalization", [r1, f"{pfx}_ln2_g", f"{pfx}_ln2_b"], [f"{pfx}_ln2_r"], axis=-1, epsilon=1e-5))
            n2  = _append_qdq(ns, ins, f"{pfx}_ln2_r", f"{pfx}_ln2", 0.05, 0)
            fc1 = _append_matmul_nbits_or_w8_proj(ns, ins, rng, f"{pfx}_fc1", n2, d_model, ffn_dim, w_bits, 16, 0.065, 0)
            ns.append(helper.make_node("Gelu", [fc1], [f"{pfx}_gelu_r"]))
            act = _append_qdq(ns, ins, f"{pfx}_gelu_r", f"{pfx}_gelu", 0.06, -12)
            fc2 = _append_matmul_nbits_or_w8_proj(ns, ins, rng, f"{pfx}_fc2", act, ffn_dim, d_model, w_bits, 32, 0.065, 0)
            ns.append(helper.make_node("Add", [r1, fc2], [f"{pfx}_r2_raw"]))
            cur = _append_qdq(ns, ins, f"{pfx}_r2_raw", f"{pfx}_r2", 0.065, 0)
        else:
            # LLaMA / LLM Decoder (`RMSNorm + MHSA + SwiGLU`)
            ins.extend([
                numpy_helper.from_array(rng.uniform(0.88, 1.12, size=(d_model,)).astype(np.float32), f"{pfx}_rms1_g"),
                numpy_helper.from_array(rng.uniform(0.88, 1.12, size=(d_model,)).astype(np.float32), f"{pfx}_rms2_g"),
            ])
            ns.append(helper.make_node("SimplifiedLayerNormalization", [cur, f"{pfx}_rms1_g"], [f"{pfx}_rms1_r"], axis=-1, epsilon=1e-5))
            n1 = _append_qdq(ns, ins, f"{pfx}_rms1_r", f"{pfx}_rms1", 0.048, 0)
            bs_attn = 32 if d_model >= 64 else 16
            at = _append_qdq_mhsa(ns, ins, rng, f"{pfx}_mhsa", n1, seq_len, d_model, n_heads, w_bits, block_size=bs_attn)
            ns.append(helper.make_node("Add", [cur, at], [f"{pfx}_r1_raw"]))
            r1 = _append_qdq(ns, ins, f"{pfx}_r1_raw", f"{pfx}_r1", 0.06, 0)

            ns.append(helper.make_node("SimplifiedLayerNormalization", [r1, f"{pfx}_rms2_g"], [f"{pfx}_rms2_r"], axis=-1, epsilon=1e-5))
            n2   = _append_qdq(ns, ins, f"{pfx}_rms2_r", f"{pfx}_rms2", 0.05, 0)
            gate = _append_matmul_nbits_or_w8_proj(ns, ins, rng, f"{pfx}_gate", n2, d_model, ffn_dim, w_bits, 16, 0.068, 0, explicit_zp=True)
            ns.append(helper.make_node("Sigmoid", [gate], [f"{pfx}_gsig_r"]))
            gsig = _append_qdq(ns, ins, f"{pfx}_gsig_r", f"{pfx}_gsig", 1.0 / 128.0, -128)
            ns.append(helper.make_node("Mul", [gate, gsig], [f"{pfx}_silu_r"]))
            silu = _append_qdq(ns, ins, f"{pfx}_silu_r", f"{pfx}_silu", 0.065, 0)
            up   = _append_matmul_nbits_or_w8_proj(ns, ins, rng, f"{pfx}_up", n2, d_model, ffn_dim, w_bits, bs_attn, 0.065, 0)
            ns.append(helper.make_node("Mul", [silu, up], [f"{pfx}_sw_r"]))
            sw   = _append_qdq(ns, ins, f"{pfx}_sw_r", f"{pfx}_sw", 0.065, 0)
            bs_dn = 64 if ffn_dim >= 128 else 16
            down = _append_matmul_nbits_or_w8_proj(ns, ins, rng, f"{pfx}_dn", sw, ffn_dim, d_model, w_bits, bs_dn, 0.065, 0, explicit_zp=True)
            ns.append(helper.make_node("Add", [r1, down], [f"{pfx}_r2_raw"]))
            cur  = _append_qdq(ns, ins, f"{pfx}_r2_raw", f"{pfx}_r2", 0.07, 0)

    ns.append(helper.make_node("Identity", [cur], ["Y"]))
    opsets = [helper.make_opsetid("", 21)]
    if w_bits == 4:
        opsets.append(helper.make_opsetid("com.microsoft", 1))
    return helper.make_model(
        helper.make_graph(
            ns, f"{kind}_s{seq_len}_d{d_model}_w{w_bits}",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, seq_len, d_model])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, seq_len, d_model])],
            ins,
        ),
        opset_imports=opsets, ir_version=10,
    )


def _build_ablation_vit_or_mobilevit_onnx(kind: str, w4_attn: bool, seed: int) -> onnx.ModelProto:
    """Build matched `W8A8` & `W8+W4` hybrid ViT-Tiny (`S=50`) and MobileViT-PSA models (`INT8` so `CORE_BASE` runs!)."""
    rng = np.random.default_rng(seed)
    wb  = 4 if w4_attn else 8
    ns, ins = [], []

    if kind == "vit_tiny_s50":
        d_model, n_heads, ffn_dim, seq_len = 32, 2, 64, 50
        x0   = _append_qdq(ns, ins, "X", "in0", 0.035, 0)
        w_pt = _add_conv_w_dq_4d(ns, ins, rng, "patch", (d_model, 3, 4, 4), w_bits=8)
        ins.extend([
            numpy_helper.from_array((rng.standard_normal((d_model,)) * 0.03).astype(np.float32), "patch_b"),
            numpy_helper.from_array(np.array([1, d_model, 49], dtype=np.int64), "sh_cs"),
            numpy_helper.from_array(np.clip(np.rint(rng.normal(0.0, 0.20, (1, 1, d_model)) / 0.05), -127, 127).astype(np.int8), "cls_q"),
            numpy_helper.from_array(np.array(0.05, dtype=np.float32), "cls_sc"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "cls_zp"),
            numpy_helper.from_array(np.clip(np.rint(rng.normal(0.0, 0.08, (1, seq_len, d_model)) / 0.02), -127, 127).astype(np.int8), "pos_q"),
            numpy_helper.from_array(np.array(0.02, dtype=np.float32), "pos_sc"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "pos_zp"),
        ])
        ns.append(helper.make_node("Conv", [x0, w_pt, "patch_b"], ["pt_raw"], kernel_shape=[4, 4], strides=[4, 4]))
        pt_q = _append_qdq(ns, ins, "pt_raw", "pt_q", 0.05, 0)
        ns.extend([
            helper.make_node("Reshape", [pt_q, "sh_cs"], ["pt_cs"]),
            helper.make_node("Transpose", ["pt_cs"], ["tok49"], perm=[0, 2, 1]),
            helper.make_node("DequantizeLinear", ["cls_q", "cls_sc", "cls_zp"], ["cls_dq"]),
            helper.make_node("Concat", ["cls_dq", "tok49"], ["tok50_r"], axis=1),
        ])
        tok50 = _append_qdq(ns, ins, "tok50_r", "tok50", 0.05, 0)
        ns.extend([
            helper.make_node("DequantizeLinear", ["pos_q", "pos_sc", "pos_zp"], ["pos_dq"]),
            helper.make_node("Add", [tok50, "pos_dq"], ["pos_add_r"]),
        ])
        cur = _append_qdq(ns, ins, "pos_add_r", "tok_in", 0.055, 0)

        ins.extend([
            numpy_helper.from_array(rng.uniform(0.88, 1.12, size=(d_model,)).astype(np.float32), "ln1_g"),
            numpy_helper.from_array(rng.uniform(-0.03, 0.03, size=(d_model,)).astype(np.float32), "ln1_b"),
            numpy_helper.from_array(rng.uniform(0.88, 1.12, size=(d_model,)).astype(np.float32), "ln2_g"),
            numpy_helper.from_array(rng.uniform(-0.03, 0.03, size=(d_model,)).astype(np.float32), "ln2_b"),
            numpy_helper.from_array(rng.uniform(0.88, 1.12, size=(d_model,)).astype(np.float32), "lnf_g"),
            numpy_helper.from_array(rng.uniform(-0.03, 0.03, size=(d_model,)).astype(np.float32), "lnf_b"),
            numpy_helper.from_array(np.array([0], dtype=np.int64), "sl0"),
            numpy_helper.from_array(np.array([1], dtype=np.int64), "sl1"),
            numpy_helper.from_array(np.array([1], dtype=np.int64), "sl_ax"),
            numpy_helper.from_array(np.array([1, d_model], dtype=np.int64), "sh_cls"),
        ])
        ns.append(helper.make_node("LayerNormalization", [cur, "ln1_g", "ln1_b"], ["ln1_r"], axis=-1, epsilon=1e-5))
        n1 = _append_qdq(ns, ins, "ln1_r", "ln1", 0.05, 0)
        at = _append_qdq_mhsa(ns, ins, rng, "v_mhsa", n1, seq_len, d_model, n_heads, wb, block_size=16)
        ns.append(helper.make_node("Add", [cur, at], ["r1_raw"]))
        r1 = _append_qdq(ns, ins, "r1_raw", "r1", 0.06, 0)

        ns.append(helper.make_node("LayerNormalization", [r1, "ln2_g", "ln2_b"], ["ln2_r"], axis=-1, epsilon=1e-5))
        n2  = _append_qdq(ns, ins, "ln2_r", "ln2", 0.05, 0)
        fc1 = _append_matmul_nbits_or_w8_proj(ns, ins, rng, "v_fc1", n2, d_model, ffn_dim, wb, 16, 0.065, 0)
        ns.append(helper.make_node("Gelu", [fc1], ["gelu_r"]))
        gel = _append_qdq(ns, ins, "gelu_r", "gelu", 0.06, -12)
        fc2 = _append_matmul_nbits_or_w8_proj(ns, ins, rng, "v_fc2", gel, ffn_dim, d_model, wb, 32, 0.065, 0)
        ns.append(helper.make_node("Add", [r1, fc2], ["r2_raw"]))
        r2  = _append_qdq(ns, ins, "r2_raw", "r2", 0.065, 0)

        ns.append(helper.make_node("LayerNormalization", [r2, "lnf_g", "lnf_b"], ["lnf_r"], axis=-1, epsilon=1e-5))
        lnf = _append_qdq(ns, ins, "lnf_r", "lnf", 0.06, 0)
        ns.extend([
            helper.make_node("Slice", [lnf, "sl0", "sl1", "sl_ax"], ["cls3"]),
            helper.make_node("Reshape", ["cls3", "sh_cls"], ["cls2"]),
        ])
        w_hd = _add_w_dq_2d(ns, ins, rng, "vhd", d_model, 10, w_bits=8)
        ns.append(helper.make_node("MatMul", ["cls2", w_hd], ["y_raw"]))
        y = _append_qdq(ns, ins, "y_raw", "yout", 0.075, 0)
        ns.append(helper.make_node("Identity", [y], ["Y"]))
        opsets = [helper.make_opsetid("", 21)] + ([helper.make_opsetid("com.microsoft", 1)] if wb == 4 else [])
        return helper.make_model(
            helper.make_graph(
                ns, f"vit_s50_w{wb}",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 28, 28])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 10])],
                ins,
            ),
            opset_imports=opsets, ir_version=10,
        )

    # Hybrid MobileViT-PSA (`[1, 3, 14, 14]` -> Conv3x3+SiLU -> DWConv3x3 -> s=2 Conv32 -> S=49 MHSA+GELU -> 1x1 Proj -> Resize2x + Skip Concat -> FuseConv3x3 -> GAP -> Head)
    x0   = _append_qdq(ns, ins, "X", "in0", 0.035, 0)
    w_st = _add_conv_w_dq_4d(ns, ins, rng, "st", (16, 3, 3, 3), w_bits=8)
    w_dw = _add_conv_w_dq_4d(ns, ins, rng, "dw", (16, 1, 3, 3), w_bits=8)
    w_ds = _add_conv_w_dq_4d(ns, ins, rng, "ds", (32, 16, 3, 3), w_bits=wb, group_size=16 if wb == 4 else 0)
    ins.extend([
        numpy_helper.from_array(np.array([1, 49, 32], dtype=np.int64), "sh_seq"),
        numpy_helper.from_array(np.array([1, 7, 7, 32], dtype=np.int64), "sh_nhwc"),
        numpy_helper.from_array(np.array([], dtype=np.float32), "roi"),
        numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), "sc2x"),
        numpy_helper.from_array(rng.uniform(0.88, 1.12, size=(32,)).astype(np.float32), "ln1_g"),
        numpy_helper.from_array(rng.uniform(-0.03, 0.03, size=(32,)).astype(np.float32), "ln1_b"),
        numpy_helper.from_array(rng.uniform(0.88, 1.12, size=(32,)).astype(np.float32), "ln2_g"),
        numpy_helper.from_array(rng.uniform(-0.03, 0.03, size=(32,)).astype(np.float32), "ln2_b"),
    ])
    ns.append(helper.make_node("Conv", [x0, w_st], ["st_r"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
    st_q = _append_qdq(ns, ins, "st_r", "st_q", 0.05, 0)
    ns.append(helper.make_node("HardSwish", [st_q], ["st_hs"]))
    st_a = _append_qdq(ns, ins, "st_hs", "st_a", 0.05, 0)
    ns.extend([
        helper.make_node("Conv", [st_a, w_dw], ["dw_r"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=16),
        helper.make_node("Relu", ["dw_r"], ["dw_rl"]),
    ])
    dw_q = _append_qdq(ns, ins, "dw_rl", "dw_q", 0.05, 0)
    ns.append(helper.make_node("Conv", [dw_q, w_ds], ["ds_r"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]))
    ds_q = _append_qdq(ns, ins, "ds_r", "ds_q", 0.055, 0)
    ns.extend([
        helper.make_node("Transpose", [ds_q], ["ds_nhwc"], perm=[0, 2, 3, 1]),
        helper.make_node("Reshape", ["ds_nhwc", "sh_seq"], ["tok_in"]),
    ])
    ns.append(helper.make_node("LayerNormalization", ["tok_in", "ln1_g", "ln1_b"], ["ln1_r"], axis=-1, epsilon=1e-5))
    n1 = _append_qdq(ns, ins, "ln1_r", "ln1", 0.05, 0)
    at = _append_qdq_mhsa(ns, ins, rng, "mv_mhsa", n1, 49, 32, 2, wb, block_size=16)
    ns.append(helper.make_node("Add", ["tok_in", at], ["r1_raw"]))
    r1 = _append_qdq(ns, ins, "r1_raw", "r1", 0.06, 0)
    ns.append(helper.make_node("LayerNormalization", [r1, "ln2_g", "ln2_b"], ["ln2_r"], axis=-1, epsilon=1e-5))
    n2  = _append_qdq(ns, ins, "ln2_r", "ln2", 0.05, 0)
    fc1 = _append_matmul_nbits_or_w8_proj(ns, ins, rng, "mv_fc1", n2, 32, 64, wb, 16, 0.065, 0)
    ns.append(helper.make_node("Gelu", [fc1], ["gel_r"]))
    gel = _append_qdq(ns, ins, "gel_r", "gel", 0.06, -12)
    fc2 = _append_matmul_nbits_or_w8_proj(ns, ins, rng, "mv_fc2", gel, 64, 32, wb, 32, 0.065, 0)
    ns.append(helper.make_node("Add", [r1, fc2], ["tok_out_r"]))
    tok_out = _append_qdq(ns, ins, "tok_out_r", "tok_out", 0.06, 0)
    ns.extend([
        helper.make_node("Reshape", [tok_out, "sh_nhwc"], ["mv4_nhwc"]),
        helper.make_node("Transpose", ["mv4_nhwc"], ["mv4_nchw"], perm=[0, 3, 1, 2]),
    ])
    w_pj = _add_conv_w_dq_4d(ns, ins, rng, "pj", (16, 32, 1, 1), w_bits=wb, group_size=32 if wb == 4 else 0)
    w_fu = _add_conv_w_dq_4d(ns, ins, rng, "fu", (16, 32, 3, 3), w_bits=wb, group_size=16 if wb == 4 else 0)
    ns.append(helper.make_node("Conv", ["mv4_nchw", w_pj], ["pj_r"], kernel_shape=[1, 1]))
    pj_q = _append_qdq(ns, ins, "pj_r", "pj_q", 0.05, 0)
    ns.append(helper.make_node("Resize", [pj_q, "roi", "sc2x"], ["up_r"], mode="nearest"))
    up_q = _append_qdq(ns, ins, "up_r", "up_q", 0.05, 0)
    ns.append(helper.make_node("Concat", [dw_q, up_q], ["cat_r"], axis=1))
    cat_q = _append_qdq(ns, ins, "cat_r", "cat_q", 0.05, 0)
    ns.extend([
        helper.make_node("Conv", [cat_q, w_fu], ["fu_r"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["fu_r"], ["fu_rl"]),
    ])
    fu_q = _append_qdq(ns, ins, "fu_rl", "fu_q", 0.06, 0)
    ns.append(helper.make_node("GlobalAveragePool", [fu_q], ["gap_r"]))
    gap_q = _append_qdq(ns, ins, "gap_r", "gap_q", 0.06, 0)
    ns.append(helper.make_node("Flatten", [gap_q], ["flat"], axis=1))
    w_hd = _add_w_dq_2d(ns, ins, rng, "mvhd", 16, 8, w_bits=8)
    ns.append(helper.make_node("MatMul", ["flat", w_hd], ["y_raw"]))
    y = _append_qdq(ns, ins, "y_raw", "yout", 0.075, 0)
    ns.append(helper.make_node("Identity", [y], ["Y"]))
    opsets = [helper.make_opsetid("", 21)] + ([helper.make_opsetid("com.microsoft", 1)] if wb == 4 else [])
    return helper.make_model(
        helper.make_graph(
            ns, f"mobilevit_psa_w{wb}",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 14, 14])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])],
            ins,
        ),
        opset_imports=opsets, ir_version=10,
    )


def build_exp_c_ablation_suite() -> dict[str, list[BenchWorkload]]:
    """Build progressive `HWFeature` end-to-end network ablation workloads grouped by target bitstream."""
    by_bitstream: dict[str, list[BenchWorkload]] = {
        "core_base":  [],
        "cnn":        [],
        "seq_tf":     [],
        "vit":        [],
        "cnn_lowbit": [],
        "full":       [],
    }
    cfgs = {
        "core_base":  HardwareConfig(features="CORE_BASE"),
        "cnn":        HardwareConfig(features="CNN"),
        "seq_tf":     HardwareConfig(features="SEQ_TF"),
        "vit":        HardwareConfig(features="VIT"),
        "cnn_lowbit": HardwareConfig(features="CNN+LOWBIT"),
        "full":       HardwareConfig(features="FULL"),
    }

    def _stage(
        track: str,
        arch_id: str,
        desc: str,
        bkey: str,
        proto: onnx.ModelProto,
        in_vec: np.ndarray,
        prec_tag: str,
    ) -> None:
        wl = _compile_qdq_proto_to_workload(
            name=f"ablate_{arch_id}_{bkey}_{prec_tag}",
            category=f"exp_c_{track}",
            description=f"{desc} @ {cfgs[bkey].features_expr} ({prec_tag.upper()})",
            model_proto=proto,
            hw_cfg=cfgs[bkey],
            input_vec=in_vec,
            extra_meta={
                "track": track,
                "arch_id": arch_id,
                "bitstream": bkey,
                "precision": prec_tag,
            },
        )
        by_bitstream[bkey].append(wl)

    # Track 1: ResNet Backbone & Strided CIFAR-CNN (`CORE_BASE -> CNN -> CNN+LOWBIT -> FULL`)
    res_w8 = _build_ablation_resnet_onnx(w4_body=False, seed=3101)
    res_w4 = _build_ablation_resnet_onnx(w4_body=True,  seed=3101)
    in_res = np.random.default_rng(3101).integers(-128, 128, size=(3 * 16 * 16,), dtype=np.int8)
    _stage("track1_resnet", "resnet_backbone", "ResNet-Backbone (16x16, Stem+Res+Dilated+GAP)", "core_base",  res_w8, in_res, "w8a8")
    _stage("track1_resnet", "resnet_backbone", "ResNet-Backbone (16x16, Stem+Res+Dilated+GAP)", "cnn",        res_w8, in_res, "w8a8")
    _stage("track1_resnet", "resnet_backbone", "ResNet-Backbone (16x16, Stem+Res+Dilated+GAP)", "cnn_lowbit", res_w4, in_res, "w4a8")
    _stage("track1_resnet", "resnet_backbone", "ResNet-Backbone (16x16, Stem+Res+Dilated+GAP)", "full",       res_w4, in_res, "w4a8")

    def _build_cifar_ablation(w4_body: bool) -> onnx.ModelProto:
        rcf = np.random.default_rng(3102)
        wb  = 4 if w4_body else 8
        ns, ins = [], []
        x0 = _append_qdq(ns, ins, "X", "in0", 0.035, 0)
        w1 = _add_conv_w_dq_4d(ns, ins, rcf, "c1", (16, 3, 3, 3), w_bits=8)
        w2 = _add_conv_w_dq_4d(ns, ins, rcf, "c2", (32, 16, 3, 3), w_bits=wb, group_size=16 if w4_body else 0)
        w3 = _add_conv_w_dq_4d(ns, ins, rcf, "c3", (64, 32, 3, 3), w_bits=wb, group_size=32 if w4_body else 0)
        w4 = _add_w_dq_2d(ns, ins, rcf, "fc", 64, 10, w_bits=8)
        ns.extend([
            helper.make_node("Conv", [x0, w1], ["c1_r"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["c1_r"], ["c1_a"]),
        ])
        a1 = _append_qdq(ns, ins, "c1_a", "a1", 0.05, 0)
        ns.extend([
            helper.make_node("Conv", [a1, w2], ["c2_r"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["c2_r"], ["c2_a"]),
        ])
        a2 = _append_qdq(ns, ins, "c2_a", "a2", 0.055, 0)
        ns.extend([
            helper.make_node("Conv", [a2, w3], ["c3_r"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["c3_r"], ["c3_a"]),
        ])
        a3 = _append_qdq(ns, ins, "c3_a", "a3", 0.06, 0)
        ns.append(helper.make_node("GlobalAveragePool", [a3], ["gap_r"]))
        gp = _append_qdq(ns, ins, "gap_r", "gp", 0.06, 0)
        ns.extend([
            helper.make_node("Flatten", [gp], ["fl"], axis=1),
            helper.make_node("MatMul", ["fl", w4], ["y_r"]),
        ])
        y = _append_qdq(ns, ins, "y_r", "yout", 0.075, 0)
        ns.append(helper.make_node("Identity", [y], ["Y"]))
        return helper.make_model(
            helper.make_graph(
                ns, f"cifar_strided_w{wb}",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 32, 32])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 10])],
                ins,
            ),
            opset_imports=[helper.make_opsetid("", 21)], ir_version=10,
        )

    cif_w8 = _build_cifar_ablation(False)
    cif_w4 = _build_cifar_ablation(True)
    in_cif = np.random.default_rng(3102).integers(-128, 128, size=(3 * 32 * 32,), dtype=np.int8)
    _stage("track1_resnet", "cifar_strided", "CIFAR-32 Strided CNN (32x32x3->16->32->64->GAP->10)", "core_base",  cif_w8, in_cif, "w8a8")
    _stage("track1_resnet", "cifar_strided", "CIFAR-32 Strided CNN (32x32x3->16->32->64->GAP->10)", "cnn",        cif_w8, in_cif, "w8a8")
    _stage("track1_resnet", "cifar_strided", "CIFAR-32 Strided CNN (32x32x3->16->32->64->GAP->10)", "cnn_lowbit", cif_w4, in_cif, "w4a8")
    _stage("track1_resnet", "cifar_strided", "CIFAR-32 Strided CNN (32x32x3->16->32->64->GAP->10)", "full",       cif_w4, in_cif, "w4a8")

    # Track 2: MobileNetV3-SE, YOLOv8-SPPF & U-Net Deconv (`CORE_BASE -> CNN -> CNN+LOWBIT -> FULL`)
    for arch_id, kind, desc, in_sh, sd in [
        ("mbv3_se",     "mbv3_se",     "MobileNetV3-SE (DWConv+SE+HardSwish)",      (3, 16, 16), 3201),
        ("yolov8_sppf", "yolov8_sppf", "YOLOv8-SPPF Neck+Head (3xPool+Concat+Up)",  (3, 20, 20), 3202),
        ("unet_deconv", "unet_deconv", "U-Net ASPP+ConvTranspose2D Decoder",        (3, 16, 16), 3203),
    ]:
        p_w8 = _build_ablation_mbv3_yolo_unet_onnx(kind, w4_body=False, seed=sd)
        p_w4 = _build_ablation_mbv3_yolo_unet_onnx(kind, w4_body=True,  seed=sd)
        in_v = np.random.default_rng(sd).integers(-128, 128, size=(int(np.prod(in_sh)),), dtype=np.int8)
        _stage("track2_vision", arch_id, desc, "core_base",  p_w8, in_v, "w8a8")
        _stage("track2_vision", arch_id, desc, "cnn",        p_w8, in_v, "w8a8")
        _stage("track2_vision", arch_id, desc, "cnn_lowbit", p_w4, in_v, "w4a8")
        _stage("track2_vision", arch_id, desc, "full",       p_w4, in_v, "w4a8")

    # Track 3: 2-Layer BERT & 2-Layer LLaMA Sequence Transformers (`CORE_BASE -> SEQ_TF -> FULL`)
    for arch_id, kind, desc, sl, dm, nh, fd, sd in [
        ("bert_2layer",  "bert",  "2-Layer BERT (S=37, D=48, LayerNorm+MHSA+GELU)",   37, 48, 3, 96, 3301),
        ("llama_2layer", "llama", "2-Layer LLaMA (S=33, D=48, RMSNorm+MHSA+SwiGLU)",  33, 48, 3, 96, 3302),
    ]:
        p_w8 = _build_ablation_seq_transformer_onnx(kind, 8, sl, dm, nh, fd, 2, sd)
        p_w4 = _build_ablation_seq_transformer_onnx(kind, 4, sl, dm, nh, fd, 2, sd)
        in_v = np.random.default_rng(sd).integers(-128, 128, size=(sl * dm,), dtype=np.int8)
        _stage("track3_seq_tf", arch_id, desc, "core_base", p_w8, in_v, "w8a8")
        _stage("track3_seq_tf", arch_id, desc, "seq_tf",    p_w8, in_v, "w8a8")
        _stage("track3_seq_tf", arch_id, desc, "full",      p_w8, in_v, "w8a8")
        _stage("track3_seq_tf", arch_id, desc, "full",      p_w4, in_v, "w4a8")

    # Track 4: ViT-Tiny (`S=50`) & Hybrid MobileViT-PSA (`CORE_BASE -> CNN -> VIT -> FULL`)
    for arch_id, kind, desc, in_sh, sd in [
        ("vit_tiny_s50",  "vit_tiny_s50",  "ViT-Tiny (28x28, S=50 CLS, PatchConv+MHSA+GELU)",  (3, 28, 28), 3401),
        ("mobilevit_psa", "mobilevit_psa", "Hybrid MobileViT-PSA (Conv+DW+MHSA+Resize+Concat)", (3, 14, 14), 3402),
    ]:
        p_w8 = _build_ablation_vit_or_mobilevit_onnx(kind, w4_attn=False, seed=sd)
        p_w4 = _build_ablation_vit_or_mobilevit_onnx(kind, w4_attn=True,  seed=sd)
        in_v = np.random.default_rng(sd).integers(-128, 128, size=(int(np.prod(in_sh)),), dtype=np.int8)
        _stage("track4_vit", arch_id, desc, "core_base", p_w8, in_v, "w8a8")
        _stage("track4_vit", arch_id, desc, "cnn",       p_w8, in_v, "w8a8")
        _stage("track4_vit", arch_id, desc, "vit",       p_w8, in_v, "w8a8")
        _stage("track4_vit", arch_id, desc, "full",      p_w4, in_v, "w8w4")

    # Track 5: LLM Decoder Block (`M=1` Decode vs `M=29` Prefill, `D=64` & `D=128`: `CORE_BASE -> SEQ_TF -> CNN+LOWBIT -> FULL`)
    for arch_id, desc, sl, dm, nh, fd, sd in [
        ("llm_d64_m1_decode",    "LLM Decoder M=1 Decode (D=64, FFN=128)",    1,  64,  4, 128, 3501),
        ("llm_d64_m29_prefill",  "LLM Decoder M=29 Prefill (D=64, FFN=128)",  29, 64,  4, 128, 3502),
        ("llm_d128_m1_decode",   "LLM Decoder M=1 Decode (D=128, FFN=256)",   1,  128, 4, 256, 3503),
        ("llm_d128_m29_prefill", "LLM Decoder M=29 Prefill (D=128, FFN=256)", 29, 128, 4, 256, 3504),
    ]:
        p_w8 = _build_ablation_seq_transformer_onnx("llama", 8, sl, dm, nh, fd, 1, sd)
        p_w4 = _build_ablation_seq_transformer_onnx("llama", 4, sl, dm, nh, fd, 1, sd)
        in_v = np.random.default_rng(sd).integers(-128, 128, size=(sl * dm,), dtype=np.int8)
        _stage("track5_llm", arch_id, desc, "core_base",  p_w8, in_v, "w8a8")
        _stage("track5_llm", arch_id, desc, "seq_tf",     p_w8, in_v, "w8a8")
        _stage("track5_llm", arch_id, desc, "cnn_lowbit", p_w4, in_v, "w4a8")
        _stage("track5_llm", arch_id, desc, "full",       p_w4, in_v, "w4a8")

    return by_bitstream


# Legacy Synthetic INT8 QDQ ONNX End-to-End Architecture Builders ----------------------------------

def build_onnx_architecture_suite(hw_cfg: HardwareConfig, work_dir: Path) -> list[BenchWorkload]:
    """Construct 6 diverse INT8 QDQ ONNX neural network architectures spanning MLP, CNN, ResNet & 1x1 Token-MLP."""
    rng   = np.random.default_rng(2026)
    opset = [helper.make_opsetid("", 17)]
    suite: list[BenchWorkload] = []

    def _w(name: str, shape: tuple[int, ...], fan_in: int):
        arr = rng.normal(0.0, np.sqrt(2.0 / fan_in), shape).astype(np.float32)
        return numpy_helper.from_array(arr, name)

    def _b(name: str, dim: int):
        return numpy_helper.from_array(np.zeros((dim,), dtype=np.float32), name)

    # 1. MNIST-MLP-Small (784 -> 64 -> 10)
    m1 = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Flatten", ["input"], ["flat"], name="flat0", axis=1),
                helper.make_node("Gemm", ["flat", "w1", "b1"], ["fc1"], name="fc1", transB=1),
                helper.make_node("Relu", ["fc1"], ["r1"], name="r1"),
                helper.make_node("Gemm", ["r1", "w2", "b2"], ["output"], name="fc2", transB=1),
            ],
            "mnist_mlp_s",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 28, 28])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10])],
            [_w("w1", (64, 784), 784), _b("b1", 64), _w("w2", (10, 64), 64), _b("b2", 10)],
        ),
        opset_imports=opset, ir_version=8,
    )
    suite.append(_quantize_and_compile_fp32_onnx(
        name="onnx_mlp_small", category="e2e_onnx",
        description="MNIST MLP Small (784->64->10, batch=1 M=1)",
        fp32_model=m1, input_shape=(1, 1, 28, 28), hw_cfg=hw_cfg, work_dir=work_dir / "mlp_s", seed=410,
    ))

    # 2. MNIST-MLP-DeepWide (784 -> 128 -> 64 -> 10)
    m2 = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Flatten", ["input"], ["flat"], name="flat0", axis=1),
                helper.make_node("Gemm", ["flat", "w1", "b1"], ["fc1"], name="fc1", transB=1),
                helper.make_node("Relu", ["fc1"], ["r1"], name="r1"),
                helper.make_node("Gemm", ["r1", "w2", "b2"], ["fc2"], name="fc2", transB=1),
                helper.make_node("Relu", ["fc2"], ["r2"], name="r2"),
                helper.make_node("Gemm", ["r2", "w3", "b3"], ["output"], name="fc3", transB=1),
            ],
            "mnist_mlp_dw",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 28, 28])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10])],
            [
                _w("w1", (128, 784), 784), _b("b1", 128),
                _w("w2", (64, 128), 128),  _b("b2", 64),
                _w("w3", (10, 64), 64),    _b("b3", 10),
            ],
        ),
        opset_imports=opset, ir_version=8,
    )
    suite.append(_quantize_and_compile_fp32_onnx(
        name="onnx_mlp_wide", category="e2e_onnx",
        description="MNIST MLP 3-Layer (784->128->64->10, batch=1 M=1)",
        fp32_model=m2, input_shape=(1, 1, 28, 28), hw_cfg=hw_cfg, work_dir=work_dir / "mlp_dw", seed=411,
    ))

    # 3. MNIST-CNN-MaxPool (28x28x1 -> Conv3x3(8)->MP -> Conv3x3(16)->MP -> FC(32)->FC(10))
    m3 = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Conv", ["input", "cw1", "cb1"], ["c1"], name="c1", kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]),
                helper.make_node("Relu", ["c1"], ["r1"], name="r1"),
                helper.make_node("MaxPool", ["r1"], ["p1"], name="mp1", kernel_shape=[2, 2], strides=[2, 2]),
                helper.make_node("Conv", ["p1", "cw2", "cb2"], ["c2"], name="c2", kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]),
                helper.make_node("Relu", ["c2"], ["r2"], name="r2"),
                helper.make_node("MaxPool", ["r2"], ["p2"], name="mp2", kernel_shape=[2, 2], strides=[2, 2]),
                helper.make_node("Flatten", ["p2"], ["flat"], name="flat0", axis=1),
                helper.make_node("Gemm", ["flat", "fw1", "fb1"], ["fc1"], name="fc1", transB=1),
                helper.make_node("Relu", ["fc1"], ["r3"], name="r3"),
                helper.make_node("Gemm", ["r3", "fw2", "fb2"], ["output"], name="fc2", transB=1),
            ],
            "mnist_cnn_mp",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 28, 28])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10])],
            [
                _w("cw1", (8, 1, 3, 3), 9),    _b("cb1", 8),
                _w("cw2", (16, 8, 3, 3), 72),  _b("cb2", 16),
                _w("fw1", (32, 784), 784),     _b("fb1", 32),
                _w("fw2", (10, 32), 32),       _b("fb2", 10),
            ],
        ),
        opset_imports=opset, ir_version=8,
    )
    suite.append(_quantize_and_compile_fp32_onnx(
        name="onnx_mnist_cnn", category="e2e_onnx",
        description="MNIST LeNet-CNN (Conv8->MaxPool->Conv16->MaxPool->FC32->FC10)",
        fp32_model=m3, input_shape=(1, 1, 28, 28), hw_cfg=hw_cfg, work_dir=work_dir / "mnist_cnn", seed=412,
    ))

    # 4. Strided CIFAR-CNN (3x32x32 -> Conv3x3(16,s=2) -> Conv3x3(32,s=2) -> Conv3x3(64,s=2) -> GAP -> FC(10))
    m4 = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Conv", ["input", "cw1", "cb1"], ["c1"], name="c1", kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[2, 2]),
                helper.make_node("Relu", ["c1"], ["r1"], name="r1"),
                helper.make_node("Conv", ["r1", "cw2", "cb2"], ["c2"], name="c2", kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[2, 2]),
                helper.make_node("Relu", ["c2"], ["r2"], name="r2"),
                helper.make_node("Conv", ["r2", "cw3", "cb3"], ["c3"], name="c3", kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[2, 2]),
                helper.make_node("Relu", ["c3"], ["r3"], name="r3"),
                helper.make_node("GlobalAveragePool", ["r3"], ["gap"], name="gap0"),
                helper.make_node("Flatten", ["gap"], ["flat"], name="flat0", axis=1),
                helper.make_node("Gemm", ["flat", "fw1", "fb1"], ["output"], name="fc1", transB=1),
            ],
            "cifar_strided_cnn",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 32, 32])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10])],
            [
                _w("cw1", (16, 3, 3, 3), 27),   _b("cb1", 16),
                _w("cw2", (32, 16, 3, 3), 144), _b("cb2", 32),
                _w("cw3", (64, 32, 3, 3), 288), _b("cb3", 64),
                _w("fw1", (10, 64), 64),        _b("fb1", 10),
            ],
        ),
        opset_imports=opset, ir_version=8,
    )
    suite.append(_quantize_and_compile_fp32_onnx(
        name="onnx_cifar_strided", category="e2e_onnx",
        description="CIFAR-32 Strided CNN (32x32x3->16->32->64->GAP->10, no MaxPool)",
        fp32_model=m4, input_shape=(1, 3, 32, 32), hw_cfg=hw_cfg, work_dir=work_dir / "cifar_cnn", seed=413,
    ))

    # 5. ResNet-Tiny Residual Block
    m5 = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Conv", ["input", "cw0", "cb0"], ["c0"], name="stem", kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]),
                helper.make_node("Relu", ["c0"], ["s0"], name="stem_relu"),
                helper.make_node("Conv", ["s0", "cw1", "cb1"], ["c1"], name="res_c1", kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]),
                helper.make_node("Relu", ["c1"], ["r1"], name="res_r1"),
                helper.make_node("Conv", ["r1", "cw2", "cb2"], ["c2"], name="res_c2", kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]),
                helper.make_node("Add", ["s0", "c2"], ["add_out"], name="res_add"),
                helper.make_node("Relu", ["add_out"], ["r2"], name="res_r2"),
                helper.make_node("GlobalAveragePool", ["r2"], ["gap"], name="gap0"),
                helper.make_node("Flatten", ["gap"], ["flat"], name="flat0", axis=1),
                helper.make_node("Gemm", ["flat", "fw1", "fb1"], ["output"], name="fc1", transB=1),
            ],
            "resnet_tiny",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 16, 16])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10])],
            [
                _w("cw0", (16, 3, 3, 3), 27),   _b("cb0", 16),
                _w("cw1", (16, 16, 3, 3), 144), _b("cb1", 16),
                _w("cw2", (16, 16, 3, 3), 144), _b("cb2", 16),
                _w("fw1", (10, 16), 16),        _b("fb1", 10),
            ],
        ),
        opset_imports=opset, ir_version=8,
    )
    suite.append(_quantize_and_compile_fp32_onnx(
        name="onnx_resnet_tiny", category="e2e_onnx",
        description="ResNet-Tiny Residual Block (16x16, Conv16x3 + ElemwiseAdd + GAP)",
        fp32_model=m5, input_shape=(1, 3, 16, 16), hw_cfg=hw_cfg, work_dir=work_dir / "resnet_tiny", seed=414,
    ))

    # 6. Pointwise 1x1 Patch/Token MLP
    m6 = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Conv", ["input", "pw1", "pb1"], ["p1"], name="pw1_conv", kernel_shape=[1, 1], pads=[0, 0, 0, 0], strides=[1, 1]),
                helper.make_node("Relu", ["p1"], ["r1"], name="r1"),
                helper.make_node("Conv", ["r1", "pw2", "pb2"], ["p2"], name="pw2_conv", kernel_shape=[1, 1], pads=[0, 0, 0, 0], strides=[1, 1]),
                helper.make_node("Relu", ["p2"], ["output"], name="r2"),
            ],
            "pointwise_token_mlp",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 64, 8, 8])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 64, 8, 8])],
            [
                _w("pw1", (128, 64, 1, 1), 64),  _b("pb1", 128),
                _w("pw2", (64, 128, 1, 1), 128), _b("pb2", 64),
            ],
        ),
        opset_imports=opset, ir_version=8,
    )
    suite.append(_quantize_and_compile_fp32_onnx(
        name="onnx_token_mlp", category="e2e_onnx",
        description="Pointwise 1x1 Patch/Token FFN (64 tokens x 64->128->64, zero im2col/compact)",
        fp32_model=m6, input_shape=(1, 64, 8, 8), hw_cfg=hw_cfg, work_dir=work_dir / "token_mlp", seed=415,
    ))

    return suite


# Preset Microbenchmark Suite Builders -------------------------------------------------------------

def build_tile_gemm_micro_suite(hw_cfg: HardwareConfig) -> list[BenchWorkload]:
    """Suite 1: Pure TileEngine + DMA + MMIO GEMM scaling across K, M*N, and M-padding."""
    workloads: list[BenchWorkload] = []

    for k in (16, 32, 64, 128, 256, 512, 1024):
        workloads.append(build_gemm_microbench(
            name        = f"gemm_16x16x{k}",
            category    = "k_sweep",
            m_rows      = 16,
            n_cols      = 16,
            k_cols      = k,
            hw_cfg      = hw_cfg,
            seed        = 500 + k,
            description = f"1-Tile K-Sweep [16, 16] x K={k}",
        ))

    for m, n, k in [
        (32,  32,  32),
        (64,  64,  64),
        (64,  64,  256),
        (128, 128, 128),
        (256, 128, 256),
        (256, 256, 256),
    ]:
        workloads.append(build_gemm_microbench(
            name        = f"gemm_{m}x{n}x{k}",
            category    = "mnk_scale",
            m_rows      = m,
            n_cols      = n,
            k_cols      = k,
            hw_cfg      = hw_cfg,
            seed        = 600 + m + n + k,
            description = f"Aligned Multi-Tile GEMM {m}x{n}x{k}",
        ))

    for m in (1, 4, 8, 16):
        workloads.append(build_gemm_microbench(
            name        = f"gemm_m{m}_128x256",
            category    = "m_util",
            m_rows      = m,
            n_cols      = 128,
            k_cols      = 256,
            hw_cfg      = hw_cfg,
            seed        = 700 + m,
            description = f"M-Row Utilization GEMM M={m}, N=128, K=256 (util={100.0*m/16:.2f}%)",
        ))

    return workloads


def build_conv_and_cpu_micro_suite(hw_cfg: HardwareConfig) -> list[BenchWorkload]:
    """Suite 2: Conv2D `im2col`/`compact` isolation + CPU fallback operator microbenchmarks."""
    workloads: list[BenchWorkload] = [
        build_conv2d_microbench(
            name="conv1x1_16x16_c16_o16", category="conv_micro",
            in_h=16, in_w=16, in_c=16, out_c=16, kh=1, kw=1, stride=1, pad=0, hw_cfg=hw_cfg, seed=801,
            description="Conv1x1 16x16 C=16->16 (0 im2col, 0 compact)",
        ),
        build_conv2d_microbench(
            name="conv3x3_28x28_c1_o8", category="conv_micro",
            in_h=28, in_w=28, in_c=1, out_c=8, kh=3, kw=3, stride=1, pad=1, hw_cfg=hw_cfg, seed=802,
            description="Conv3x3 28x28 C=1->8 (1B memcpy im2col + 16->8 compact)",
        ),
        build_conv2d_microbench(
            name="conv3x3_28x28_c1_o16", category="conv_micro",
            in_h=28, in_w=28, in_c=1, out_c=16, kh=3, kw=3, stride=1, pad=1, hw_cfg=hw_cfg, seed=803,
            description="Conv3x3 28x28 C=1->16 (1B memcpy im2col, NO compact)",
        ),
        build_conv2d_microbench(
            name="conv3x3_14x14_c8_o16", category="conv_micro",
            in_h=14, in_w=14, in_c=8, out_c=16, kh=3, kw=3, stride=1, pad=1, hw_cfg=hw_cfg, seed=804,
            description="Conv3x3 14x14 C=8->16 (8B memcpy im2col, NO compact)",
        ),
        build_conv2d_microbench(
            name="conv3x3_14x14_c16_o32", category="conv_micro",
            in_h=14, in_w=14, in_c=16, out_c=32, kh=3, kw=3, stride=1, pad=1, hw_cfg=hw_cfg, seed=805,
            description="Conv3x3 14x14 C=16->32 (16B memcpy im2col, TN-aligned)",
        ),
        build_conv2d_microbench(
            name="conv3x3_14x14_c32_o64", category="conv_micro",
            in_h=14, in_w=14, in_c=32, out_c=64, kh=3, kw=3, stride=1, pad=1, hw_cfg=hw_cfg, seed=806,
            description="Conv3x3 14x14 C=32->64 (32B memcpy im2col, 7.2M MACs)",
        ),
        build_cpu_op_microbench(
            name="cpu_maxpool_samezp_28x28x16", category="cpu_op",
            op_kind="maxpool", in_h=28, in_w=28, channels=16, hw_cfg=hw_cfg, seed=810,
        ),
        build_cpu_op_microbench(
            name="cpu_maxpool_requant_28x28x16", category="cpu_op",
            op_kind="maxpool_req", in_h=28, in_w=28, channels=16, hw_cfg=hw_cfg, seed=811,
        ),
        build_cpu_op_microbench(
            name="cpu_avgpool_28x28x16", category="cpu_op",
            op_kind="avgpool", in_h=28, in_w=28, channels=16, hw_cfg=hw_cfg, seed=812,
        ),
        build_cpu_op_microbench(
            name="cpu_gap_14x14x32", category="cpu_op",
            op_kind="gap", in_h=14, in_w=14, channels=32, hw_cfg=hw_cfg, seed=813,
        ),
        build_cpu_op_microbench(
            name="cpu_elemwise_add_14x14x32", category="cpu_op",
            op_kind="add", in_h=14, in_w=14, channels=32, hw_cfg=hw_cfg, seed=814,
        ),
    ]
    return workloads
