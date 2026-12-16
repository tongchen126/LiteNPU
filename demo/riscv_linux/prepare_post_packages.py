#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Prepare compact model-level Hardware Power-On Self-Test (POST) packages,
# `"LNSM"` v1 golden `samples.bin` vectors, and `manifest.txt` matching the
# target `HardwareConfig` tile geometry (`csr.csv` / `soc.json`).
#

from __future__ import annotations

import argparse
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import struct
import sys

import numpy as np

_SCRIPT_DIR   = Path(__file__).resolve().parent
_LITENPU_ROOT = _SCRIPT_DIR.parents[1]
_LITEX_PARENT = _LITENPU_ROOT.parent

if str(_LITEX_PARENT) not in sys.path:
    sys.path.insert(0, str(_LITEX_PARENT))
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu",
        str(_LITENPU_ROOT / "__init__.py"),
        submodule_search_locations=[str(_LITENPU_ROOT)],
    )
    if _spec is not None and _spec.loader is not None:
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules["litenpu"] = _mod
        _spec.loader.exec_module(_mod)

from litenpu.common import (
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    LITENPU_ALIGN_BYTES,
    DType,
    HWFeature,
    HardwareConfig,
    align_up,
    load_hw_config_from_dir,
    pack_int4_nibbles,
)
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.onnx_frontend.evaluator import evaluate_graph_ir, evaluate_graph_ir_multi
from litenpu.compiler.packer import compile_onnx_to_package

LNSM_MAGIC   = 0x4D534E4C  # "LNSM" little-endian
LNSM_VERSION = 1


# Target HardwareConfig Resolution -----------------------------------------------------------------

def resolve_target_hw_config(csr_csv: Path | None, soc_json: Path | None) -> HardwareConfig:
    """Resolve `HardwareConfig` from `--csr-csv`, `--soc-json`, or defaults."""
    if csr_csv is not None:
        return load_hw_config_from_dir(csr_csv)
    if soc_json is not None:
        p = soc_json.resolve()
        sib_csr = p.parent / "csr.csv"
        if sib_csr.is_file():
            return load_hw_config_from_dir(p.parent)
        raw = json.loads(p.read_text(encoding="utf-8"))
        if "hw_config" in raw or "tile_m" in raw:
            return load_hw_config_from_dir(p)
        consts = {str(k).lower(): v for k, v in raw.get("constants", {}).items()}
        d_cfg = HardwareConfig()

        def _cint(key: str, default: int) -> int:
            val = consts.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                return int(val)
            if isinstance(val, str):
                try:
                    return int(val, 0)
                except ValueError:
                    return default
            return default

        feats = HWFeature.parse(_cint("litenpu_feature_mask", int(d_cfg.features)))
        onchip_b = _cint("litenpu_onchip_arena_bytes", -1)
        if onchip_b < 0:
            kb = _cint("litenpu_onchip_arena_kb", -1)
            onchip_b = (kb * 1024) if kb >= 0 else d_cfg.onchip_arena_bytes
        off_lo = _cint("litenpu_dma_phys_offset_lo", d_cfg.dma_phys_offset & 0xFFFFFFFF)
        off_hi = _cint("litenpu_dma_phys_offset_hi", (d_cfg.dma_phys_offset >> 32) & 0xFFFFFFFF)
        phys_bits = _cint(
            "litenpu_phys_addr_bits",
            _cint("litenpu_phys_addr_width", d_cfg.phys_addr_width),
        )
        return replace(
            d_cfg,
            abi_version            = _cint("litenpu_hw_abi_version", d_cfg.abi_version),
            tile_m                 = _cint("litenpu_tile_m", d_cfg.tile_m),
            tile_n                 = _cint("litenpu_tile_n", d_cfg.tile_n),
            tile_k                 = _cint("litenpu_tile_k", d_cfg.tile_k),
            simd_k                 = _cint("litenpu_simd_k", d_cfg.simd_k),
            lanes_n                = _cint("litenpu_lanes_n", d_cfg.lanes_n),
            dma_bus_width          = _cint("litenpu_dma_bus_width", d_cfg.dma_bus_width),
            num_engines            = _cint("litenpu_num_engines", d_cfg.num_engines),
            features               = feats,
            supported_dtypes       = None,
            sp_linebuf_bytes       = _cint("litenpu_sp_linebuf_bytes", d_cfg.sp_linebuf_bytes),
            pw_chunk_bytes         = _cint("litenpu_pw_chunk_bytes", d_cfg.pw_chunk_bytes),
            onchip_arena_bytes     = onchip_b,
            phys_addr_width        = phys_bits,
            mem_is_device_local    = bool(_cint("litenpu_mem_is_device_local", int(d_cfg.mem_is_device_local))),
            vram_bytes             = (
                ((_cint("litenpu_vram_bytes_hi", (d_cfg.vram_bytes >> 32) & 0xFFFFFFFF) & 0xFFFFFFFF) << 32)
                | (_cint("litenpu_vram_bytes_lo", d_cfg.vram_bytes & 0xFFFFFFFF) & 0xFFFFFFFF)
            ),
            dma_phys_offset        = ((off_hi & 0xFFFFFFFF) << 32) | (off_lo & 0xFFFFFFFF),
            cmdq_fifo_depth        = _cint("litenpu_cmdq_depth", d_cfg.cmdq_fifo_depth),
            max_ring_order         = _cint("litenpu_max_ring_order", d_cfg.max_ring_order),
            norm_max_row_bytes     = _cint("litenpu_norm_max_row_bytes", d_cfg.norm_max_row_bytes),
            resize_max_pixel_bytes = _cint("litenpu_resize_max_pixel_bytes", d_cfg.resize_max_pixel_bytes),
        )
    return HardwareConfig()


# ONNX QDQ / MatMulNBits Workload Builders ---------------------------------------------------------

def _add_qdq_act(
    nodes: list,
    inits: list,
    tag: str,
    src: str,
    scale: float,
    zp: int,
    dtype: DType = DType.INT8,
) -> str:
    from onnx import helper, numpy_helper

    sc_n = f"{tag}_sc"
    zp_n = f"{tag}_zp"
    q_n  = f"{tag}_q"
    dq_n = f"{tag}_dq"
    zp_arr = np.uint8(zp) if dtype == DType.UINT8 else np.int8(zp)
    inits.extend([
        numpy_helper.from_array(np.float32(scale), sc_n),
        numpy_helper.from_array(zp_arr, zp_n),
    ])
    nodes.append(helper.make_node("QuantizeLinear", [src, sc_n, zp_n], [q_n]))
    nodes.append(helper.make_node("DequantizeLinear", [q_n, sc_n, zp_n], [dq_n]))
    return dq_n


def _add_qdq_gemm_params(
    nodes: list,
    inits: list,
    rng: np.random.Generator,
    tag: str,
    in_k: int,
    out_n: int,
    in_scale: float,
) -> tuple[str, str]:
    from onnx import helper, numpy_helper

    w_q  = rng.integers(-32, 33, size=(out_n, in_k), dtype=np.int8)
    w_sc = np.full((out_n,), 0.015, dtype=np.float32)
    w_zp = np.zeros((out_n,), dtype=np.int8)
    b_q  = rng.integers(-64, 65, size=(out_n,), dtype=np.int32)
    b_sc = (w_sc * np.float32(in_scale)).astype(np.float32)
    b_zp = np.zeros((out_n,), dtype=np.int32)

    inits.extend([
        numpy_helper.from_array(w_q,  f"{tag}_wq"),
        numpy_helper.from_array(w_sc, f"{tag}_wsc"),
        numpy_helper.from_array(w_zp, f"{tag}_wzp"),
        numpy_helper.from_array(b_q,  f"{tag}_bq"),
        numpy_helper.from_array(b_sc, f"{tag}_bsc"),
        numpy_helper.from_array(b_zp, f"{tag}_bzp"),
    ])
    nodes.append(helper.make_node(
        "DequantizeLinear", [f"{tag}_wq", f"{tag}_wsc", f"{tag}_wzp"], [f"{tag}_wdq"], axis=0
    ))
    nodes.append(helper.make_node(
        "DequantizeLinear", [f"{tag}_bq", f"{tag}_bsc", f"{tag}_bzp"], [f"{tag}_bdq"], axis=0
    ))
    return f"{tag}_wdq", f"{tag}_bdq"


def _add_qdq_conv_params(
    nodes: list,
    inits: list,
    rng: np.random.Generator,
    tag: str,
    out_c: int,
    in_c: int,
    kh: int,
    kw: int,
    in_scale: float,
) -> tuple[str, str]:
    from onnx import helper, numpy_helper

    w_q  = rng.integers(-32, 33, size=(out_c, in_c, kh, kw), dtype=np.int8)
    w_sc = np.full((out_c,), 0.015, dtype=np.float32)
    w_zp = np.zeros((out_c,), dtype=np.int8)
    b_q  = rng.integers(-64, 65, size=(out_c,), dtype=np.int32)
    b_sc = (w_sc * np.float32(in_scale)).astype(np.float32)
    b_zp = np.zeros((out_c,), dtype=np.int32)

    inits.extend([
        numpy_helper.from_array(w_q,  f"{tag}_wq"),
        numpy_helper.from_array(w_sc, f"{tag}_wsc"),
        numpy_helper.from_array(w_zp, f"{tag}_wzp"),
        numpy_helper.from_array(b_q,  f"{tag}_bq"),
        numpy_helper.from_array(b_sc, f"{tag}_bsc"),
        numpy_helper.from_array(b_zp, f"{tag}_bzp"),
    ])
    nodes.append(helper.make_node(
        "DequantizeLinear", [f"{tag}_wq", f"{tag}_wsc", f"{tag}_wzp"], [f"{tag}_wdq"], axis=0
    ))
    nodes.append(helper.make_node(
        "DequantizeLinear", [f"{tag}_bq", f"{tag}_bsc", f"{tag}_bzp"], [f"{tag}_bdq"], axis=0
    ))
    return f"{tag}_wdq", f"{tag}_bdq"


def _save_model(nodes: list, inits: list, name: str, in_vi, out_vi, out_path: Path, *, check: bool = True) -> None:
    import onnx
    from onnx import helper

    in_vis = list(in_vi) if isinstance(in_vi, (list, tuple)) else [in_vi]
    out_vis = list(out_vi) if isinstance(out_vi, (list, tuple)) else [out_vi]
    opsets = [helper.make_opsetid("", 17)]
    if not check:
        opsets.append(helper.make_opsetid("com.microsoft", 1))
    model = helper.make_model(
        helper.make_graph(nodes, name, in_vis, out_vis, inits),
        opset_imports=opsets,
        ir_version=8,
    )
    if check:
        onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))


def _build_core_base_gemm(out_path: Path, hw_cfg: HardwareConfig, m: int, n: int, k: int, seed: int) -> None:
    from onnx import TensorProto, helper

    rng = np.random.default_rng(seed)
    in_vi  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [m, k])
    out_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [m, n])
    nodes: list = []
    inits: list = []

    s_in = 0.02
    x_dq = _add_qdq_act(nodes, inits, "x_in", "x", s_in, 0)
    w_dq, b_dq = _add_qdq_gemm_params(nodes, inits, rng, "fc", k, n, s_in)
    nodes.append(helper.make_node("Gemm", [x_dq, w_dq, b_dq], ["fc_raw"], transB=1))
    _ = _add_qdq_act(nodes, inits, "y_out", "fc_raw", 0.035, 0)
    nodes[-1].output[0] = "y"
    _save_model(nodes, inits, out_path.stem, in_vi, out_vi, out_path)


def _build_pointwise_add(out_path: Path, hw_cfg: HardwareConfig) -> None:
    from onnx import TensorProto, helper

    rng = np.random.default_rng(303)
    m = max(16, hw_cfg.tile_m)
    k = max(16, hw_cfg.tile_k)
    n = max(16, hw_cfg.tile_n)
    # Match m x n for residual Add when k == n (use square dim = max(k, n)).
    dim = max(k, n)
    in_vi  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [m, dim])
    out_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [m, dim])
    nodes: list = []
    inits: list = []

    s_in = 0.02
    x_dq = _add_qdq_act(nodes, inits, "x_in", "x", s_in, -4)
    w_dq, b_dq = _add_qdq_gemm_params(nodes, inits, rng, "fc", dim, dim, s_in)
    nodes.append(helper.make_node("Gemm", [x_dq, w_dq, b_dq], ["fc_raw"], transB=1))
    h_dq = _add_qdq_act(nodes, inits, "h_act", "fc_raw", 0.03, -2)
    nodes.append(helper.make_node("Add", [x_dq, h_dq], ["add_raw"]))
    nodes.append(helper.make_node("Relu", ["add_raw"], ["add_relu"]))
    _ = _add_qdq_act(nodes, inits, "y_out", "add_relu", 0.035, -128)
    nodes[-1].output[0] = "y"
    _save_model(nodes, inits, "post_pointwise_add", in_vi, out_vi, out_path)


def _build_spatial2d_conv(out_path: Path, hw_cfg: HardwareConfig) -> None:
    from onnx import TensorProto, helper

    rng = np.random.default_rng(404)
    in_c  = max(16, hw_cfg.tile_k)
    out_c = max(16, hw_cfg.tile_n)
    in_vi  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, in_c, 8, 8])
    out_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, out_c, 8, 8])
    nodes: list = []
    inits: list = []

    s_in = 0.02
    x_dq = _add_qdq_act(nodes, inits, "x_in", "x", s_in, -4)
    w_dq, b_dq = _add_qdq_conv_params(nodes, inits, rng, "c1", out_c, in_c, 3, 3, s_in)
    nodes.append(helper.make_node(
        "Conv", [x_dq, w_dq, b_dq], ["c1_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]
    ))
    nodes.append(helper.make_node("Relu", ["c1_raw"], ["c1_relu"]))
    _ = _add_qdq_act(nodes, inits, "y_out", "c1_relu", 0.035, -128)
    nodes[-1].output[0] = "y"
    _save_model(nodes, inits, "post_spatial2d_conv", in_vi, out_vi, out_path)


def _build_transformer_norm(out_path: Path, hw_cfg: HardwareConfig) -> None:
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(505)
    rows = max(16, hw_cfg.tile_m)
    dim  = max(32, hw_cfg.tile_n)
    in_vi  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, rows, dim])
    out_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, rows, dim])
    nodes: list = []
    inits: list = []

    x_dq = _add_qdq_act(nodes, inits, "x_in", "x", 0.03, -3)
    g_n = "ln_gamma"
    b_n = "ln_beta"
    inits.extend([
        numpy_helper.from_array(rng.uniform(0.85, 1.15, size=(dim,)).astype(np.float32), g_n),
        numpy_helper.from_array(rng.uniform(-0.1, 0.1, size=(dim,)).astype(np.float32), b_n),
    ])
    nodes.append(helper.make_node("LayerNormalization", [x_dq, g_n, b_n], ["ln_raw"], axis=-1, epsilon=1e-5))
    ln_dq = _add_qdq_act(nodes, inits, "ln_act", "ln_raw", 0.035, 0)
    nodes.append(helper.make_node("Softmax", [ln_dq], ["sm_raw"], axis=-1))
    _ = _add_qdq_act(nodes, inits, "y_out", "sm_raw", 1.0 / 256.0, -128)
    nodes[-1].output[0] = "y"
    _save_model(nodes, inits, "post_transformer_norm", in_vi, out_vi, out_path)


def _build_lowbit_w4a8(out_path: Path, hw_cfg: HardwareConfig) -> None:
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(606)
    m_rows     = max(16, hw_cfg.tile_m)
    k_cols     = max(32, align_up(32, hw_cfg.tile_k))
    n_cols     = max(16, hw_cfg.tile_n)
    block_size = max(16, hw_cfg.tile_k)
    n_blocks   = (k_cols + block_size - 1) // block_size
    w_pad_k    = n_blocks * block_size

    in_vi  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, m_rows, k_cols])
    out_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, m_rows, n_cols])
    nodes: list = []
    inits: list = []

    x_dq = _add_qdq_act(nodes, inits, "x_in", "x", 0.035, -3)

    w_u4 = rng.integers(1, 15, size=(n_cols, w_pad_k), dtype=np.uint8)
    scales = rng.uniform(0.01, 0.04, size=(n_cols, n_blocks)).astype(np.float32)
    zp_u4 = rng.integers(4, 12, size=(n_cols, n_blocks), dtype=np.uint8)
    b_pack = pack_int4_nibbles(w_u4.reshape(n_cols, n_blocks, block_size), is_uint4=True)
    z_pack = pack_int4_nibbles(zp_u4, is_uint4=True)
    bias   = rng.uniform(-0.15, 0.15, size=(n_cols,)).astype(np.float32)

    inits.extend([
        numpy_helper.from_array(b_pack, "nb_B"),
        numpy_helper.from_array(scales, "nb_sc"),
        numpy_helper.from_array(z_pack, "nb_zp"),
        numpy_helper.from_array(bias,   "nb_bias"),
    ])
    nodes.append(helper.make_node(
        "MatMulNBits",
        ["x_in_dq", "nb_B", "nb_sc", "nb_zp", "", "nb_bias"],
        ["nb_raw"],
        domain="com.microsoft",
        K=k_cols,
        N=n_cols,
        bits=4,
        block_size=block_size,
    ))
    _ = _add_qdq_act(nodes, inits, "y_out", "nb_raw", 0.055, 0)
    nodes[-1].output[0] = "y"
    _save_model(nodes, inits, "post_lowbit_w4a8", in_vi, out_vi, out_path, check=False)


def _build_multi_head_2out(out_path: Path, hw_cfg: HardwareConfig) -> None:
    from onnx import TensorProto, helper

    rng = np.random.default_rng(707)
    m  = max(16, hw_cfg.tile_m)
    k  = max(16, hw_cfg.tile_k)
    n0 = max(16, hw_cfg.tile_n)
    n1 = max(16, hw_cfg.tile_n)
    in_vi   = helper.make_tensor_value_info("x", TensorProto.FLOAT, [m, k])
    out0_vi = helper.make_tensor_value_info("y0", TensorProto.FLOAT, [m, n0])
    out1_vi = helper.make_tensor_value_info("y1", TensorProto.FLOAT, [m, n1])
    nodes: list = []
    inits: list = []

    s_in = 0.02
    x_dq = _add_qdq_act(nodes, inits, "x_in", "x", s_in, -3)

    w0_dq, b0_dq = _add_qdq_gemm_params(nodes, inits, rng, "h0", k, n0, s_in)
    nodes.append(helper.make_node("Gemm", [x_dq, w0_dq, b0_dq], ["h0_raw"], transB=1))
    nodes.append(helper.make_node("Relu", ["h0_raw"], ["h0_relu"]))
    _ = _add_qdq_act(nodes, inits, "y0_out", "h0_relu", 0.035, -128)
    nodes[-1].output[0] = "y0"

    w1_dq, b1_dq = _add_qdq_gemm_params(nodes, inits, rng, "h1", k, n1, s_in)
    nodes.append(helper.make_node("Gemm", [x_dq, w1_dq, b1_dq], ["h1_raw"], transB=1))
    _ = _add_qdq_act(nodes, inits, "y1_out", "h1_raw", 0.04, 2)
    nodes[-1].output[0] = "y1"

    _save_model(nodes, inits, "post_multi_head_2out", in_vi, [out0_vi, out1_vi], out_path)


# Golden Sample Generation & 0-ULP Self-Verification -----------------------------------------------

def _gen_deterministic_tensor(rng: np.random.Generator, byte_size: int, dtype: int) -> np.ndarray:
    dt = DType(int(dtype))
    if dt == DType.INT8:
        return rng.integers(-128, 128, size=(byte_size,), dtype=np.int8)
    if dt == DType.UINT8:
        return rng.integers(0, 256, size=(byte_size,), dtype=np.uint8)
    if dt == DType.INT16:
        return rng.integers(-256, 256, size=(byte_size // 2,), dtype=np.int16)
    if dt == DType.INT32:
        return rng.integers(0, 16, size=(byte_size // 4,), dtype=np.int32)
    if dt == DType.FP32:
        return rng.uniform(-1.0, 1.0, size=(byte_size // 4,)).astype(np.float32)
    if dt in (DType.INT4, DType.UINT4):
        return rng.integers(0, 256, size=(byte_size,), dtype=np.uint8)
    return rng.integers(0, 256, size=(byte_size,), dtype=np.uint8)


def _pad64(raw: bytes) -> bytes:
    aligned = align_up(len(raw), LITENPU_ALIGN_BYTES)
    if aligned == len(raw):
        return raw
    return raw + (b"\x00" * (aligned - len(raw)))


def _resolve_io_descs(emu: GoldenTileEmulator) -> tuple[list[tuple[int, int, int, str]], list[tuple[int, int, int, str]]]:
    if emu.io_bindings:
        in_b  = [b for b in emu.io_bindings if b.direction in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)]
        out_b = [b for b in emu.io_bindings if b.direction in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)]
        ins   = [(int(b.byte_size), int(b.dtype), int(b.zp), b.name) for b in in_b]
        outs  = [(int(b.byte_size), int(b.dtype), int(b.zp), b.name) for b in out_b]
        return ins, outs
    hdr = emu.header
    return (
        [(int(hdr.input_bytes), int(hdr.input_dtype), int(hdr.input_zp), "input")],
        [(int(hdr.output_bytes), int(hdr.output_dtype), int(hdr.output_zp), "output")],
    )


def _ir_fp_input_for(graph_ir, in_name_ir: str, q_arr: np.ndarray, idx: int) -> np.ndarray:
    t_in = graph_ir.tensors[in_name_ir]
    q_nhwc = q_arr.reshape(t_in.shape_nhwc).astype(np.float32)
    sc_in = float(t_in.scale.reshape(-1)[0])
    zp_in = float(t_in.zero_point)
    fp_nhwc = (q_nhwc - zp_in) * sc_in
    if isinstance(graph_ir.input_onnx_shapes, dict):
        in_shape = graph_ir.input_onnx_shapes.get(in_name_ir, t_in.logical_shape or t_in.shape_nhwc)
    elif idx < len(graph_ir.input_onnx_shapes):
        in_shape = graph_ir.input_onnx_shapes[idx]
    else:
        in_shape = graph_ir.input_nchw_shape
    if t_in.orig_nchw_shape is not None and len(in_shape) == 4:
        return np.ascontiguousarray(fp_nhwc.transpose(2, 0, 1)[None, ...])
    if t_in.orig_nchw_shape is not None and len(in_shape) == 3:
        return np.ascontiguousarray(fp_nhwc.transpose(0, 2, 1))
    return np.ascontiguousarray(fp_nhwc.reshape(in_shape))


def _write_lnsm_samples(
    emu: GoldenTileEmulator,
    compiled,
    samples_path: Path,
    num_samples: int,
    seed_base: int,
) -> None:
    in_descs, out_descs = _resolve_io_descs(emu)
    num_in  = len(in_descs)
    num_out = len(out_descs)
    graph_ir = compiled.graph_ir

    buf = bytearray()
    buf += struct.pack("<16I", LNSM_MAGIC, LNSM_VERSION, int(num_samples), num_in, num_out, *([0] * 11))
    for bsz, dt, zp, _name in in_descs + out_descs:
        buf += struct.pack("<IIiI", int(bsz), int(dt), int(zp), 0)

    for s_idx in range(num_samples):
        rng = np.random.default_rng(seed_base + s_idx)
        in_arrays = [
            _gen_deterministic_tensor(rng, bsz, dt)
            for bsz, dt, _zp, _name in in_descs
        ]
        if emu.io_bindings:
            in_map = {name: arr for (_, _, _, name), arr in zip(in_descs, in_arrays)}
            out_map = emu.run_multi(in_map)
            out_arrays = [out_map[name] for _, _, _, name in out_descs]
        else:
            out_arr = emu.run(in_arrays[0])
            out_arrays = [out_arr]

        # Independent GraphIR-vs-GoldenTileEmulator 0-ULP consistency check.
        in_names_ir = list(graph_ir.input_names) if graph_ir.input_names else [graph_ir.input_name]
        if len(in_names_ir) > 1:
            x_fp_map = {
                in_n: _ir_fp_input_for(graph_ir, in_n, in_arrays[i], i)
                for i, in_n in enumerate(in_names_ir)
            }
            _fp_outs, ir_env = evaluate_graph_ir_multi(graph_ir, x_fp_map, return_intermediates=True)
        else:
            x_fp = _ir_fp_input_for(graph_ir, in_names_ir[0], in_arrays[0], 0)
            _fp_out, ir_env = evaluate_graph_ir(graph_ir, x_fp, return_intermediates=True)
        for idx, (_bsz, _dt, _zp, _name) in enumerate(out_descs):
            ir_name = graph_ir.output_names[idx] if idx < len(graph_ir.output_names) else graph_ir.output_name
            ref_flat = np.asarray(ir_env[ir_name]).reshape(-1).astype(np.int64)
            got_flat = np.asarray(out_arrays[idx]).reshape(-1).astype(np.int64)
            max_ulp = int(np.max(np.abs(ref_flat - got_flat))) if ref_flat.size > 0 else 0
            if max_ulp != 0:
                raise RuntimeError(
                    f"0-ULP verification failed for {graph_ir.name} sample {s_idx} output '{ir_name}': "
                    f"max_ulp={max_ulp}"
                )

        for arr in in_arrays:
            buf += _pad64(np.ascontiguousarray(arr).view(np.uint8).tobytes())
        for arr in out_arrays:
            buf += _pad64(np.ascontiguousarray(arr).view(np.uint8).tobytes())

    samples_path.write_bytes(bytes(buf))


def prepare_post_packages(
    out_dir: Path,
    *,
    csr_csv: Path | None = None,
    soc_json: Path | None = None,
    num_samples: int = 4,
) -> list[dict]:
    """Compile POST packages + `"LNSM"` golden samples + `manifest.txt` into `out_dir`."""
    if num_samples <= 0:
        raise ValueError(f"--num-samples must be > 0, got {num_samples}.")

    hw_cfg = resolve_target_hw_config(csr_csv, soc_json)
    out_dir.mkdir(parents=True, exist_ok=True)

    tm = max(1, hw_cfg.tile_m)
    tn = max(1, hw_cfg.tile_n)
    tk = max(1, hw_cfg.tile_k)
    m_perf = align_up(64, tm)
    n_perf = align_up(64, tn)
    k_perf = align_up(64, tk)

    specs = [
        (
            "core_base_gemm",
            "func",
            HWFeature.CORE_BASE,
            lambda p: _build_core_base_gemm(p, hw_cfg, tm, tn, tk, 101),
            1000,
        ),
        (
            "core_base_perf",
            "perf",
            HWFeature.CORE_BASE,
            lambda p: _build_core_base_gemm(p, hw_cfg, m_perf, n_perf, k_perf, 202),
            2000,
        ),
        (
            "pointwise_add",
            "func",
            HWFeature.POINTWISE,
            lambda p: _build_pointwise_add(p, hw_cfg),
            3000,
        ),
        (
            "spatial2d_conv",
            "func",
            HWFeature.POINTWISE | HWFeature.SPATIAL2D,
            lambda p: _build_spatial2d_conv(p, hw_cfg),
            4000,
        ),
        (
            "transformer_norm",
            "func",
            HWFeature.POINTWISE | HWFeature.TRANSFORMER,
            lambda p: _build_transformer_norm(p, hw_cfg),
            5000,
        ),
        (
            "multi_head_2out",
            "func",
            HWFeature.CORE_BASE,
            lambda p: _build_multi_head_2out(p, hw_cfg),
            7000,
        ),
    ]
    lowbit_block = max(16, tk)
    if lowbit_block in (16, 32, 64, 128) and (lowbit_block % tk) == 0:
        specs.append((
            "lowbit_w4a8",
            "func",
            HWFeature.POINTWISE | HWFeature.LOWBIT,
            lambda p: _build_lowbit_w4a8(p, hw_cfg),
            6000,
        ))
    else:
        print(
            f"[prepare_post_packages] Skipping lowbit_w4a8: tile_k={tk} incompatible with "
            f"LOWBIT group_size={lowbit_block}."
        )

    manifest_lines = [
        "# LiteNPU POST manifest: <name> <role> <req_feat_hex> <pkg_file> <samples_file>"
    ]
    results: list[dict] = []

    for name, role, synth_feats, builder_fn, seed_base in specs:
        onnx_tmp     = out_dir / f".{name}.tmp.onnx"
        pkg_file     = f"{name}.pkg.bin"
        samples_file = f"{name}.samples.bin"
        pkg_path     = out_dir / pkg_file
        samples_path = out_dir / samples_file

        work_hw = replace(hw_cfg, features=synth_feats, supported_dtypes=None)
        try:
            builder_fn(onnx_tmp)
            compiled = compile_onnx_to_package(
                str(onnx_tmp),
                hw_config=work_hw,
                output_pkg_path=str(pkg_path),
            )
            emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=work_hw)
            _write_lnsm_samples(emu, compiled, samples_path, num_samples, seed_base)
        finally:
            if onnx_tmp.exists():
                onnx_tmp.unlink()

        req_feat = int(compiled.header.required_feature_mask) & 0xFF
        manifest_lines.append(f"{name} {role} 0x{req_feat:02x} {pkg_file} {samples_file}")
        results.append({
            "name": name,
            "role": role,
            "required_features": req_feat,
            "pkg_file": pkg_file,
            "samples_file": samples_file,
            "pkg_bytes": len(compiled.pkg_bytes),
            "num_layers": int(compiled.header.num_layers),
        })

    (out_dir / "manifest.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate LiteNPU Linux POST packages, LNSM samples, and manifest.txt."
    )
    parser.add_argument("--csr-csv", type=Path, default=None, help="Path to LiteX csr.csv")
    parser.add_argument("--soc-json", type=Path, default=None, help="Path to LiteX soc.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for POST bundle")
    parser.add_argument("--num-samples", type=int, default=4, help="Golden samples per workload (default: 4)")
    args = parser.parse_args(argv)

    entries = prepare_post_packages(
        args.out_dir,
        csr_csv=args.csr_csv,
        soc_json=args.soc_json,
        num_samples=args.num_samples,
    )
    for ent in entries:
        print(
            f"[prepare_post_packages] {ent['name']} role={ent['role']} "
            f"req_feat=0x{ent['required_features']:02x} pkg_bytes={ent['pkg_bytes']} "
            f"layers={ent['num_layers']}"
        )
    print(f"[prepare_post_packages] wrote {len(entries)} workloads + manifest.txt to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
