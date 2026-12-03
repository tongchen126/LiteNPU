#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Parametric synthetic `.pkg.bin` microbenchmarks & INT8 QDQ ONNX model suite for bottleneck analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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

from litexnn.common import (
    LITEXNN_ABI_VERSION,
    LITEXNN_ALIGN_BYTES,
    LITEXNN_PKG_MAGIC,
    ActType,
    ChannelEpilogue,
    DType,
    HardwareConfig,
    LayerDesc,
    LayerFlags,
    OpType,
    PackageHeader,
    QuantScheme,
    align_up,
    compute_crc32,
    quantize_multiplier,
)
from litexnn.compiler.lowering import pack_weights_nhwc_to_tiles
from litexnn.compiler.packer import compile_onnx_to_package, compute_layer_ops


# Workload Descriptor ------------------------------------------------------------------------------

@dataclass
class BenchWorkload:
    """Self-contained compiled `.pkg.bin` workload + deterministic input vector for HW profiling."""
    name:        str
    category:    str
    description: str
    pkg_bytes:   bytes
    input_i8:    np.ndarray
    extra_meta:  dict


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
) -> bytes:
    """Pack a custom single- or multi-layer `LayerDesc` list into a valid 64B-aligned `litexnn_pkg.bin`."""
    layers_bytes = b"".join(d.pack() for d in layers)
    layers_end   = PackageHeader.SIZE_BYTES + len(layers_bytes)

    weights_off  = align_up(layers_end, LITEXNN_ALIGN_BYTES)
    pad_layers   = b"\x00" * (weights_off - layers_end)

    epi_off      = align_up(weights_off + len(weights_blob), LITEXNN_ALIGN_BYTES)
    pad_weights  = b"\x00" * (epi_off - (weights_off + len(weights_blob)))

    raw_end      = epi_off + len(epilogue_blob)
    aligned_end  = align_up(raw_end, LITEXNN_ALIGN_BYTES)
    pad_end      = b"\x00" * (aligned_end - raw_end)

    payload = layers_bytes + pad_layers + weights_blob + pad_weights + epilogue_blob + pad_end
    hdr = PackageHeader(
        magic           = LITEXNN_PKG_MAGIC,
        abi_version     = LITEXNN_ABI_VERSION,
        flags           = 0,
        num_layers      = len(layers),
        arena_bytes     = align_up(arena_bytes, LITEXNN_ALIGN_BYTES),
        input_offset    = input_offset,
        input_bytes     = input_bytes,
        output_offset   = output_offset,
        output_bytes    = output_bytes,
        tile_m          = hw_cfg.tile_m,
        tile_n          = hw_cfg.tile_n,
        tile_k          = hw_cfg.tile_k,
        reserved_u8     = hw_cfg.simd_k,
        input_dtype     = int(DType.INT8),
        output_dtype    = int(DType.INT8),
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
    w_blob = w_raw + b"\x00" * (align_up(len(w_raw), LITEXNN_ALIGN_BYTES) - len(w_raw))

    eff_b = np.zeros((n_pad,), dtype=np.int32)
    mult  = np.zeros((n_pad,), dtype=np.int32)
    rsh   = np.zeros((n_pad,), dtype=np.uint8)

    w_sum = w_i8.astype(np.int32).sum(axis=1)
    eff_b[:n_cols] = b_i32 - in_zp * w_sum
    m_arr, r_arr   = quantize_multiplier(rng.uniform(0.002, 0.015, size=(n_cols,)))
    mult[:n_cols]  = m_arr
    rsh[:n_cols]   = r_arr

    epi_raw  = b"".join(ChannelEpilogue(int(eff_b[c]), int(mult[c]), int(rsh[c])).pack() for c in range(n_pad))
    epi_blob = epi_raw + b"\x00" * (align_up(len(epi_raw), LITEXNN_ALIGN_BYTES) - len(epi_raw))

    needs_pad = (k_cols != k_pad)
    flags     = LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ
    if needs_pad:
        flags |= LayerFlags.IM2COL_NEEDED

    in_bytes  = m_rows * k_cols
    out_bytes = m_rows * n_cols
    in_off    = 0
    out_off   = align_up(max(in_bytes, m_pad * k_pad if not needs_pad else in_bytes), LITEXNN_ALIGN_BYTES)
    hw_out_sz = align_up(m_pad * n_pad, LITEXNN_ALIGN_BYTES)
    scr_off   = align_up(out_off + hw_out_sz, LITEXNN_ALIGN_BYTES) if needs_pad else 0
    arena_sz  = align_up((scr_off + m_pad * k_pad) if needs_pad else (out_off + hw_out_sz), LITEXNN_ALIGN_BYTES)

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
    ops  = compute_layer_ops([layer])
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
    w_blob = w_raw + b"\x00" * (align_up(len(w_raw), LITEXNN_ALIGN_BYTES) - len(w_raw))

    eff_b = np.zeros((n_pad,), dtype=np.int32)
    mult  = np.zeros((n_pad,), dtype=np.int32)
    rsh   = np.zeros((n_pad,), dtype=np.uint8)

    eff_b[:out_c] = b_i32 - in_zp * w_i8.astype(np.int32).sum(axis=1)
    m_arr, r_arr  = quantize_multiplier(rng.uniform(0.002, 0.012, size=(out_c,)))
    mult[:out_c]  = m_arr
    rsh[:out_c]   = r_arr

    epi_raw  = b"".join(ChannelEpilogue(int(eff_b[c]), int(mult[c]), int(rsh[c])).pack() for c in range(n_pad))
    epi_blob = epi_raw + b"\x00" * (align_up(len(epi_raw), LITEXNN_ALIGN_BYTES) - len(epi_raw))

    needs_im2col = (kh != 1) or (kw != 1) or (stride != 1) or (pad != 0) or (k_logical != k_pad)
    flags        = LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ
    if needs_im2col:
        flags |= LayerFlags.IM2COL_NEEDED

    in_bytes  = in_h * in_w * in_c
    out_bytes = out_h * out_w * out_c
    in_off    = 0
    in_alloc  = align_up(max(in_bytes, 0 if needs_im2col else m_pad * k_pad), LITEXNN_ALIGN_BYTES)
    out_off   = in_alloc
    hw_out_sz = align_up(m_pad * n_pad, LITEXNN_ALIGN_BYTES)
    scr_off   = align_up(out_off + hw_out_sz, LITEXNN_ALIGN_BYTES) if needs_im2col else 0
    arena_sz  = align_up((scr_off + m_pad * k_pad) if needs_im2col else (out_off + hw_out_sz), LITEXNN_ALIGN_BYTES)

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
    ops  = compute_layer_ops([layer])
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
    out_off  = align_up(in_bytes, LITEXNN_ALIGN_BYTES)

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
            epi_blob = rec + b"\x00" * (LITEXNN_ALIGN_BYTES - len(rec))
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
            reserved0        = 1 if needs_req else 0,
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
        epi_blob     = rec + b"\x00" * (LITEXNN_ALIGN_BYTES - len(rec))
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
            reserved0        = 1,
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
        epi_blob = raw_epi + b"\x00" * (LITEXNN_ALIGN_BYTES - len(raw_epi))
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
            in2_arena_off    = in_off,  # Self-residual `x + x` so single primary input buffer suffices.
            out_arena_off    = out_off,
            epilogue_pkg_off = 0,
            clamp_min        = out_zp,
            clamp_max        = 127,
            in_zp            = in_zp,
            out_zp           = out_zp,
            reserved0        = in_zp & 0xFF,
        )
        desc_str = f"ElemwiseAdd {in_h}x{in_w}x{channels}"

    else:
        raise ValueError(f"Unsupported CPU op_kind={op_kind!r}.")

    arena_sz  = align_up(out_off + align_up(out_bytes, LITEXNN_ALIGN_BYTES), LITEXNN_ALIGN_BYTES)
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
            "op_kind":      op_kind,
            "in_elements":  in_bytes,
            "out_elements": out_bytes,
            "logical_ops_per_inf": 0,
            "padded_ops_per_inf":  0,
        },
    )


# Synthetic INT8 QDQ ONNX End-to-End Architecture Builders -----------------------------------------

class _RandCalibReader(CalibrationDataReader):
    def __init__(self, samples: np.ndarray):
        self._items = [{"input": samples[i : i + 1]} for i in range(samples.shape[0])]
        self._it    = iter(self._items)

    def get_next(self):
        return next(self._it, None)

    def rewind(self):
        self._it = iter(self._items)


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
    raw_p  = work_dir / f"{name}_raw.onnx"
    prep_p = work_dir / f"{name}_prep.onnx"
    qdq_p  = work_dir / f"{name}_qdq.onnx"
    pkg_p  = work_dir / f"{name}.pkg.bin"

    onnx.save(fp32_model, str(raw_p))
    quant_pre_process(
        input_model_path    = str(raw_p),
        output_model_path   = str(prep_p),
        skip_symbolic_shape = True,
    )
    rng   = np.random.default_rng(seed)
    calib = rng.uniform(-1.0, 1.0, size=(8, *input_shape[1:])).astype(np.float32)
    calib = calib.reshape(8, *input_shape[1:])

    quantize_static(
        model_input             = str(prep_p),
        model_output            = str(qdq_p),
        calibration_data_reader = _RandCalibReader(calib),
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
    ops_info = compute_layer_ops(compiled.lowered.layer_descs)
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

    # 5. ResNet-Tiny Residual Block (3x16x16 -> Conv16 -> [Conv16->Relu->Conv16 + Add->Relu] -> GAP -> FC10)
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

    # 6. Pointwise 1x1 Patch/Token MLP (1x64x8x8 -> Conv1x1(64->128)->Relu -> Conv1x1(128->64)->Relu)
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

    # 1A. K-reduction sweep on a single `[16, 16]` output tile (extracts exact fixed + per-TK cycle model).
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

    # 1B. Multi-tile square/large GEMM scaling (aligned, zero im2col/compact).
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

    # 1C. Batch-size / M-row utilization sweep (`M = 1, 4, 8, 16` at `N=128, K=256`).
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
        # Fast-path 1x1 Conv (zero im2col, zero compact) vs 3x3 Conv across channel widths & alignments.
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
        # Standalone CPU fallback operators.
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
