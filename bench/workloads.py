#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Parametric synthetic `.pkg.bin` microbenchmark builders for silicon profiling."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import (
    HWFeature,
    HardwareConfig,
    LayerFlags,
)
from litenpu.compiler.packer import (
    compile_onnx_to_package,
    compute_layer_ops,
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


# Low-Level Compile Helpers -----------------------------------------------------------------------

def _first_layer_desc(compiled):
    descs = list(compiled.lowered.layer_descs)
    if not descs:
        raise ValueError("Compiled workload has no lowered layers.")
    return descs[0]


def _layer_padding(desc) -> tuple[int, int, int]:
    return int(desc.m_padded), int(desc.n_padded), int(desc.k_padded)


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
    """Build a single-layer INT8 GEMM v6 workload `[m_rows, k_cols] x [n_cols, k_cols]^T -> [m_rows, n_cols]`."""
    rng    = np.random.default_rng(seed)
    in_zp  = -12
    out_zp = -4
    tm = int(hw_cfg.tile_m)

    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    x_dq = _append_qdq(nodes, inits, "X", "xin", 0.04, in_zp)
    w_dq = _add_w_dq_2d(nodes, inits, rng, "gw", k_cols, n_cols, w_bits=8)
    nodes.append(helper.make_node("MatMul", [x_dq, w_dq], ["mm_raw"]))
    nodes.append(helper.make_node("Relu", ["mm_raw"], ["mm_relu"]))
    y_dq = _append_qdq(nodes, inits, "mm_relu", "yout", 0.06, out_zp)
    nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))
    proto = helper.make_model(
        helper.make_graph(
            nodes, name,
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, m_rows, k_cols])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, m_rows, n_cols])],
            inits,
        ),
        opset_imports=[helper.make_opsetid("", 21)], ir_version=10,
    )
    compiled = compile_onnx_to_package(proto, hw_config=hw_cfg)
    desc = _first_layer_desc(compiled)
    m_pad, n_pad, k_pad = _layer_padding(desc)
    in_bytes = int(compiled.header.input_bytes)
    x_i8 = rng.integers(-128, 128, size=(in_bytes,), dtype=np.int8)
    ops = compute_layer_ops(compiled, tile_m=tm)
    return BenchWorkload(
        name        = name,
        category    = category,
        description = description or f"GEMM M={m_rows} N={n_cols} K={k_cols} (pad={m_pad}x{n_pad}x{k_pad})",
        pkg_bytes   = compiled.pkg_bytes,
        input_i8    = x_i8,
        extra_meta  = {
            "m_logical": m_rows, "n_logical": n_cols, "k_logical": k_cols,
            "m_padded": m_pad,   "n_padded": n_pad,   "k_padded": k_pad,
            "needs_im2col_pad": k_cols != k_pad,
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
    """Build a single-layer INT8 Conv2D v6 workload `[in_h, in_w, in_c] -> [out_h, out_w, out_c]`."""
    rng    = np.random.default_rng(seed)
    in_zp  = -16
    out_zp = -8
    tm = int(hw_cfg.tile_m)

    out_h     = (in_h + 2 * pad - kh) // stride + 1
    out_w     = (in_w + 2 * pad - kw) // stride + 1
    m_logical = out_h * out_w
    k_logical = kh * kw * in_c

    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    x_dq = _append_qdq(nodes, inits, "X", "xin", 0.045, in_zp)
    w_dq = _add_conv_w_dq_4d(nodes, inits, rng, "cw", (out_c, in_c, kh, kw), w_bits=8)
    b_name = "cw_b"
    inits.append(numpy_helper.from_array((rng.standard_normal((out_c,)) * 0.03).astype(np.float32), b_name))
    nodes.append(helper.make_node(
        "Conv", [x_dq, w_dq, b_name], ["c_raw"],
        kernel_shape=[kh, kw], strides=[stride, stride], pads=[pad, pad, pad, pad],
    ))
    nodes.append(helper.make_node("Relu", ["c_raw"], ["c_relu"]))
    y_dq = _append_qdq(nodes, inits, "c_relu", "yout", 0.055, out_zp)
    nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))
    proto = helper.make_model(
        helper.make_graph(
            nodes, name,
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, in_c, in_h, in_w])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, out_c, out_h, out_w])],
            inits,
        ),
        opset_imports=[helper.make_opsetid("", 21)], ir_version=10,
    )
    compiled = compile_onnx_to_package(proto, hw_config=hw_cfg)
    desc = _first_layer_desc(compiled)
    m_pad, n_pad, k_pad = _layer_padding(desc)
    in_bytes = int(compiled.header.input_bytes)
    x_i8 = rng.integers(-128, 128, size=(in_bytes,), dtype=np.int8)
    ops = compute_layer_ops(compiled, tile_m=tm)
    needs_im2col = bool(int(desc.flags) & int(LayerFlags.IM2COL_NEEDED))
    return BenchWorkload(
        name        = name,
        category    = category,
        description = description or f"Conv{kh}x{kw} {in_h}x{in_w}x{in_c}->{out_h}x{out_w}x{out_c} (s={stride},p={pad})",
        pkg_bytes   = compiled.pkg_bytes,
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
    """Build a standalone CPU fallback operator v6 workload (`maxpool`, `maxpool_req`, `avgpool`, `gap`, `add`)."""
    rng      = np.random.default_rng(seed)
    in_bytes = in_h * in_w * channels

    if op_kind in ("maxpool", "maxpool_req", "avgpool"):
        out_h, out_w = in_h // 2, in_w // 2
        out_bytes    = out_h * out_w * channels
        in_zp        = -20
        out_zp       = -10 if op_kind == "maxpool_req" else -20
        in_scale     = 0.045
        out_scale    = 0.04 if op_kind == "maxpool_req" else 0.045
        op_node      = "AveragePool" if op_kind == "avgpool" else "MaxPool"
        nodes: list[onnx.NodeProto] = []
        inits: list[onnx.TensorProto] = []
        x_dq = _append_qdq(nodes, inits, "X", "xin", in_scale, in_zp)
        nodes.append(helper.make_node(
            op_node, [x_dq], ["pool_raw"], kernel_shape=[2, 2], strides=[2, 2]
        ))
        y_dq = _append_qdq(nodes, inits, "pool_raw", "yout", out_scale, out_zp)
        nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))
        desc_str = f"{op_kind.upper()} {in_h}x{in_w}x{channels}->{out_h}x{out_w}x{channels}"
    elif op_kind == "gap":
        out_h, out_w = 1, 1
        out_bytes    = channels
        in_zp        = -15
        out_zp       = -5
        nodes = []
        inits = []
        x_dq = _append_qdq(nodes, inits, "X", "xin", 0.045, in_zp)
        nodes.append(helper.make_node("GlobalAveragePool", [x_dq], ["gap_raw"]))
        y_dq = _append_qdq(nodes, inits, "gap_raw", "yout", 0.04, out_zp)
        nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))
        desc_str = f"GlobalAvgPool {in_h}x{in_w}x{channels}->1x1x{channels}"
    elif op_kind == "add":
        out_h, out_w = in_h, in_w
        out_bytes    = in_bytes
        in_zp        = -10
        out_zp       = -6
        nodes = []
        inits = []
        x_dq = _append_qdq(nodes, inits, "X", "xin", 0.045, in_zp)
        nodes.append(helper.make_node("Add", [x_dq, x_dq], ["add_raw"]))
        nodes.append(helper.make_node("Relu", ["add_raw"], ["add_relu"]))
        y_dq = _append_qdq(nodes, inits, "add_relu", "yout", 0.05, out_zp)
        nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))
        desc_str = f"ElemwiseAdd {in_h}x{in_w}x{channels}"
    else:
        raise ValueError(f"Unsupported CPU op_kind={op_kind!r}.")

    proto = helper.make_model(
        helper.make_graph(
            nodes, name,
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, channels, in_h, in_w])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, channels, out_h, out_w])],
            inits,
        ),
        opset_imports=[helper.make_opsetid("", 21)], ir_version=10,
    )
    # Force CPU fallback lowering for standalone CPU-op microbenchmarks while keeping target geometry.
    cfg_cpu = replace(hw_cfg, features=HWFeature.CORE_BASE)
    compiled = compile_onnx_to_package(proto, hw_config=cfg_cpu)
    x_i8 = rng.integers(-128, 128, size=(in_bytes,), dtype=np.int8)
    return BenchWorkload(
        name        = name,
        category    = category,
        description = desc_str,
        pkg_bytes   = compiled.pkg_bytes,
        input_i8    = x_i8,
        extra_meta  = {
            "op_kind":             op_kind,
            "in_elements":         in_bytes,
            "out_elements":        out_bytes,
            "logical_ops_per_inf": 0,
            "padded_ops_per_inf":  0,
        },
    )


# Self-Contained Direct QDQ ONNX Construction Helpers --------------------------------------------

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
