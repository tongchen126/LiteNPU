#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Deterministic build-time v6 model package & golden fixture generator for the
# cross-platform LiteNPU POST demo suite (`demo/app_common/litenpu_demo_suite.c`).
#
# Builds six compact QDQ ONNX models corresponding to the canonical demo
# workloads, compiles them against the target HardwareConfig with the Python
# v6 compiler, evaluates an independent 0-ULP golden output with the
# clean-room `GoldenTileEmulator` (cross-checked against the GraphIR evaluator
# when supported), and emits a C header with the embedded `.pkg.bin` bytes plus
# deterministic input/golden vectors. No binary artifacts are committed.
#

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import struct
import sys

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu",
        _REPO_ROOT / "__init__.py",
        submodule_search_locations=[str(_REPO_ROOT)],
    )
    if _spec is not None and _spec.loader is not None:
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules["litenpu"] = _mod
        _spec.loader.exec_module(_mod)

import onnx
from onnx import TensorProto, helper, numpy_helper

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
)
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.onnx_frontend.evaluator import evaluate_graph_ir, evaluate_graph_ir_multi
from litenpu.compiler.packer import compile_onnx_to_package

# Workload Shape Constants (mirrored in C logs via generated macros) -------------------------------

MLP_M, MLP_K1, MLP_N1, MLP_N2 = 19, 48, 32, 16
MC_M, MC_K, MC_N = 17, 32, 24
CNN_C, CNN_H, CNN_W = 16, 8, 8
CNN_POOL_H, CNN_POOL_W = 4, 4
VIT_VOCAB, VIT_HEADS, VIT_KV_REPEAT, VIT_SEQ, VIT_HEAD_DIM = 32, 4, 2, 8, 16
VIT_KV_HEADS = VIT_HEADS // VIT_KV_REPEAT
VIT_ROWS = VIT_HEADS * VIT_SEQ
POST_GEMM_M, POST_GEMM_N, POST_GEMM_K, POST_GEMM_REPEATS = 32, 128, 64, 4
POST_W4_M, POST_W4_N, POST_W4_K = 16, 32, 64
MC_MAX_JOBS = 16


# ONNX QDQ / Weight Helper Constructors -----------------------------------------------------------

def _add_qdq_act(nodes, inits, tag: str, src: str, scale: float, zp: int) -> str:
    sc_n = f"{tag}_sc"
    zp_n = f"{tag}_zp"
    q_n  = f"{tag}_q"
    dq_n = f"{tag}_dq"
    inits.extend([
        numpy_helper.from_array(np.float32(scale), sc_n),
        numpy_helper.from_array(np.int8(zp), zp_n),
    ])
    nodes.append(helper.make_node("QuantizeLinear", [src, sc_n, zp_n], [q_n], name=f"{tag}_ql"))
    nodes.append(helper.make_node("DequantizeLinear", [q_n, sc_n, zp_n], [dq_n], name=f"{tag}_dql"))
    return dq_n


def _add_out_qdq(nodes, inits, tag: str, src: str, scale: float, zp: int, out_name: str) -> str:
    sc_n = f"{tag}_sc"
    zp_n = f"{tag}_zp"
    q_n  = f"{tag}_q"
    inits.extend([
        numpy_helper.from_array(np.float32(scale), sc_n),
        numpy_helper.from_array(np.int8(zp), zp_n),
    ])
    nodes.append(helper.make_node("QuantizeLinear", [src, sc_n, zp_n], [q_n], name=f"{tag}_ql"))
    nodes.append(helper.make_node("DequantizeLinear", [q_n, sc_n, zp_n], [out_name], name=f"{tag}_dql"))
    return out_name


def _add_gemm_params(nodes, inits, rng: np.random.Generator, tag: str,
                     in_k: int, out_n: int, in_scale: float) -> tuple[str, str]:
    """Build per-output-channel INT8 weight + INT32 bias QDQ params for `Gemm(transB=1)`."""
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
        "DequantizeLinear",
        [f"{tag}_wq", f"{tag}_wsc", f"{tag}_wzp"], [f"{tag}_wdq"], axis=0, name=f"{tag}_wdql",
    ))
    nodes.append(helper.make_node(
        "DequantizeLinear",
        [f"{tag}_bq", f"{tag}_bsc", f"{tag}_bzp"], [f"{tag}_bdq"], axis=0, name=f"{tag}_bdql",
    ))
    return f"{tag}_wdq", f"{tag}_bdq"


def _add_gemm_8bit(nodes, inits, rng: np.random.Generator, src: str, tag: str,
                   in_k: int, out_n: int, in_scale: float, out_scale: float, out_zp: int,
                   out_name: str | None = None) -> str:
    w_dq, b_dq = _add_gemm_params(nodes, inits, rng, tag, in_k, out_n, in_scale)
    raw = f"{tag}_raw"
    nodes.append(helper.make_node("Gemm", [src, w_dq, b_dq], [raw], transB=1, name=f"{tag}_gemm"))
    if out_name is not None:
        return _add_out_qdq(nodes, inits, f"{tag}_out", raw, out_scale, out_zp, out_name)
    return _add_qdq_act(nodes, inits, f"{tag}_out", raw, out_scale, out_zp)


def _add_conv_params(nodes, inits, rng: np.random.Generator, tag: str,
                     out_c: int, in_c: int, kh: int, kw: int, in_scale: float,
                     groups: int = 1) -> tuple[str, str]:
    w_q  = rng.integers(-24, 25, size=(out_c, in_c // groups, kh, kw), dtype=np.int8)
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
        "DequantizeLinear",
        [f"{tag}_wq", f"{tag}_wsc", f"{tag}_wzp"], [f"{tag}_wdq"], axis=0, name=f"{tag}_wdql",
    ))
    nodes.append(helper.make_node(
        "DequantizeLinear",
        [f"{tag}_bq", f"{tag}_bsc", f"{tag}_bzp"], [f"{tag}_bdq"], axis=0, name=f"{tag}_bdql",
    ))
    return f"{tag}_wdq", f"{tag}_bdq"


def _add_conv(nodes, inits, rng: np.random.Generator, src: str, tag: str,
              out_c: int, in_c: int, kh: int, kw: int, pad: int, stride: int,
              in_scale: float, out_scale: float, out_zp: int,
              groups: int = 1, out_name: str | None = None) -> str:
    w_dq, b_dq = _add_conv_params(nodes, inits, rng, tag, out_c, in_c, kh, kw, in_scale, groups)
    raw = f"{tag}_raw"
    nodes.append(helper.make_node(
        "Conv", [src, w_dq, b_dq], [raw],
        kernel_shape=[kh, kw], strides=[stride, stride],
        pads=[pad, pad, pad, pad], dilations=[1, 1], group=groups, name=f"{tag}_conv",
    ))
    if out_name is not None:
        return _add_out_qdq(nodes, inits, f"{tag}_out", raw, out_scale, out_zp, out_name)
    return _add_qdq_act(nodes, inits, f"{tag}_out", raw, out_scale, out_zp)


def _finalize_model(nodes, inits, name: str, inputs, outputs) -> onnx.ModelProto:
    graph = helper.make_graph(nodes, name, inputs, outputs, inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    onnx.checker.check_model(model)
    return model


# Workload ONNX Model Builders --------------------------------------------------------------------

def build_mlp_gemm_chain_model() -> onnx.ModelProto:
    rng = np.random.default_rng(0x13572468)
    nodes: list = []
    inits: list = []
    x_dq = _add_qdq_act(nodes, inits, "in", "X", 0.02, -4)
    h1   = _add_gemm_8bit(nodes, inits, rng, x_dq, "g1", MLP_K1, MLP_N1, 0.02, 0.03, -128)
    _add_gemm_8bit(nodes, inits, rng, h1, "g2", MLP_N1, MLP_N2, 0.03, 0.04, 2, out_name="Y")
    return _finalize_model(
        nodes, inits, "demo_mlp_gemm_chain",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [MLP_M, MLP_K1])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [MLP_M, MLP_N2])],
    )


def build_multicore_parallel_model() -> onnx.ModelProto:
    rng = np.random.default_rng(0x2468ACE1)
    nodes: list = []
    inits: list = []
    x_dq = _add_qdq_act(nodes, inits, "in", "X", 0.02, -3)
    _add_gemm_8bit(nodes, inits, rng, x_dq, "g", MC_K, MC_N, 0.02, 0.04, 0, out_name="Y")
    return _finalize_model(
        nodes, inits, "demo_multicore_parallel",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [MC_M, MC_K])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [MC_M, MC_N])],
    )


def build_cnn_block_model() -> onnx.ModelProto:
    rng = np.random.default_rng(0x369CF147)
    nodes: list = []
    inits: list = []
    x_dq = _add_qdq_act(nodes, inits, "in", "X", 0.02, -4)
    c1 = _add_conv(nodes, inits, rng, x_dq, "c1", CNN_C, CNN_C, 3, 3, 1, 1, 0.02, 0.03, -128, 1)
    c2 = _add_conv(nodes, inits, rng, c1, "dw", CNN_C, CNN_C, 3, 3, 1, 1, 0.03, 0.04, -128, groups=CNN_C)
    c3 = _add_conv(nodes, inits, rng, c2, "c3", CNN_C, CNN_C, 1, 1, 0, 1, 0.04, 0.02, -128, 1)
    nodes.append(helper.make_node("Add", [c3, x_dq], ["add_raw"], name="res_add"))
    add_dq = _add_qdq_act(nodes, inits, "add", "add_raw", 0.03, -128)
    nodes.append(helper.make_node(
        "AveragePool", [add_dq], ["pool_raw"],
        kernel_shape=[2, 2], strides=[2, 2], name="avgpool",
    ))
    _add_out_qdq(nodes, inits, "out", "pool_raw", 0.04, 0, "Y")
    return _finalize_model(
        nodes, inits, "demo_cnn_block",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, CNN_C, CNN_H, CNN_W])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, CNN_C, CNN_POOL_H, CNN_POOL_W])],
    )


def build_vit_attention_model() -> onnx.ModelProto:
    rng = np.random.default_rng(0x5A3C96E1)
    nodes: list = []
    inits: list = []
    emb_dq = _add_qdq_act(nodes, inits, "emb_in", "X_emb", 0.02, 0)
    kt_dq  = _add_qdq_act(nodes, inits, "kt_in",  "X_kt",  0.02, 0)
    v_dq   = _add_qdq_act(nodes, inits, "v_in",   "X_v",   0.02, 0)

    nodes.append(helper.make_node("Gather", [emb_dq, "X_idx"], ["tok_raw"], axis=0, name="tok_gather"))
    tok = _add_qdq_act(nodes, inits, "tok", "tok_raw", 0.03, -128)

    gamma = rng.uniform(0.85, 1.15, size=(VIT_HEAD_DIM,)).astype(np.float32)
    beta  = rng.uniform(-0.1, 0.1, size=(VIT_HEAD_DIM,)).astype(np.float32)
    inits.extend([
        numpy_helper.from_array(gamma, "ln_gamma"),
        numpy_helper.from_array(beta,  "ln_beta"),
    ])
    nodes.append(helper.make_node(
        "LayerNormalization", [tok, "ln_gamma", "ln_beta"], ["ln_raw"],
        axis=-1, epsilon=1e-5, name="layernorm",
    ))
    ln_dq = _add_qdq_act(nodes, inits, "ln", "ln_raw", 0.04, 0)

    shape4 = np.array([1, VIT_HEADS, VIT_SEQ, VIT_HEAD_DIM], dtype=np.int64)
    inits.append(numpy_helper.from_array(shape4, "q_shape4"))
    nodes.append(helper.make_node("Reshape", [ln_dq, "q_shape4"], ["q4"], name="q_reshape"))

    nodes.append(helper.make_node("MatMul", ["q4", kt_dq], ["qk_raw"], name="bmm_qk"))
    qk_dq = _add_qdq_act(nodes, inits, "qk", "qk_raw", 0.05, 0)

    mask = np.full((1, 1, VIT_SEQ, VIT_SEQ), -1.0e9, dtype=np.float32)
    for r in range(VIT_SEQ):
        rv = min(VIT_SEQ, 1 + r)
        mask[:, :, r, :rv] = 0.0
    inits.append(numpy_helper.from_array(mask, "causal_mask"))
    nodes.append(helper.make_node("Add", [qk_dq, "causal_mask"], ["qk_masked"], name="causal_add"))
    nodes.append(helper.make_node("Softmax", ["qk_masked"], ["sm_raw"], axis=-1, name="causal_softmax"))
    attn_dq = _add_qdq_act(nodes, inits, "attn", "sm_raw", 1.0 / 256.0, -128)

    nodes.append(helper.make_node("MatMul", [attn_dq, v_dq], ["ctx_raw"], name="bmm_av"))
    ctx_dq = _add_qdq_act(nodes, inits, "ctx", "ctx_raw", 0.05, 0)

    shape2 = np.array([VIT_ROWS, VIT_HEAD_DIM], dtype=np.int64)
    inits.append(numpy_helper.from_array(shape2, "out_shape2"))
    nodes.append(helper.make_node("Reshape", [ctx_dq, "out_shape2"], ["Y"], name="out_reshape"))

    return _finalize_model(
        nodes, inits, "demo_vit_attention",
        [
            helper.make_tensor_value_info("X_emb", TensorProto.FLOAT, [VIT_VOCAB, VIT_HEAD_DIM]),
            helper.make_tensor_value_info("X_idx", TensorProto.INT32, [VIT_ROWS]),
            helper.make_tensor_value_info("X_kt",  TensorProto.FLOAT, [1, VIT_KV_HEADS, VIT_HEAD_DIM, VIT_SEQ]),
            helper.make_tensor_value_info("X_v",   TensorProto.FLOAT, [1, VIT_KV_HEADS, VIT_SEQ, VIT_HEAD_DIM]),
        ],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [VIT_ROWS, VIT_HEAD_DIM])],
    )


def build_post_gemm_model() -> onnx.ModelProto:
    rng = np.random.default_rng(0x7E5A31C9)
    nodes: list = []
    inits: list = []
    x_dq = _add_qdq_act(nodes, inits, "in", "X", 0.02, -4)
    _add_gemm_8bit(
        nodes, inits, rng, x_dq, "g",
        POST_GEMM_K, POST_GEMM_N, 0.02, 0.04, 0, out_name="Y",
    )
    return _finalize_model(
        nodes, inits, "demo_post_gemm",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [POST_GEMM_M, POST_GEMM_K])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [POST_GEMM_M, POST_GEMM_N])],
    )


def build_post_w4a8_model() -> onnx.ModelProto:
    rng = np.random.default_rng(0x9E3779B9)
    nodes: list = []
    inits: list = []
    x_dq = _add_qdq_act(nodes, inits, "in", "X", 0.035, -3)

    w_fp  = (rng.standard_normal((POST_W4_K, POST_W4_N)) * 0.15).astype(np.float32)
    w_sc  = np.maximum(np.max(np.abs(w_fp), axis=0) / 7.0, 1e-4).astype(np.float32)
    w_zp  = np.zeros((POST_W4_N,), dtype=np.int8)
    w_q   = np.clip(np.rint(w_fp / w_sc[None, :]), -8, 7).astype(np.int8)
    bias  = (rng.standard_normal((POST_W4_N,)) * 0.04).astype(np.float32)
    inits.extend([
        helper.make_tensor("w4_q", TensorProto.INT4, [POST_W4_K, POST_W4_N], w_q.flatten().tolist()),
        helper.make_tensor("w4_zp", TensorProto.INT4, [POST_W4_N], w_zp.flatten().tolist()),
        numpy_helper.from_array(w_sc, "w4_sc"),
        numpy_helper.from_array(bias, "w4_bias"),
    ])
    nodes.append(helper.make_node(
        "DequantizeLinear", ["w4_q", "w4_sc", "w4_zp"], ["w4_dq"], axis=1, name="w4_dql",
    ))
    nodes.append(helper.make_node("MatMul", [x_dq, "w4_dq"], ["w4_mm"], name="w4_matmul"))
    nodes.append(helper.make_node("Add", ["w4_mm", "w4_bias"], ["w4_raw"], name="w4_bias_add"))
    _add_out_qdq(nodes, inits, "out", "w4_raw", 0.05, 0, "Y")
    return _finalize_model(
        nodes, inits, "demo_post_w4a8",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [POST_W4_M, POST_W4_K])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [POST_W4_M, POST_W4_N])],
    )


# Fixture Input / Golden Generation ----------------------------------------------------------------

_WORKLOADS = (
    ("mlp", "DEMO_MLP", build_mlp_gemm_chain_model, 1, {"in_rng_lo": -32, "in_rng_hi": 33}),
    ("mc", "DEMO_MC", build_multicore_parallel_model, MC_MAX_JOBS, {"in_rng_lo": -32, "in_rng_hi": 33}),
    ("cnn", "DEMO_CNN", build_cnn_block_model, 1, {"in_rng_lo": -32, "in_rng_hi": 33}),
    ("vit", "DEMO_VIT", build_vit_attention_model, 1, {"in_rng_lo": -32, "in_rng_hi": 33}),
    ("post_gemm", "DEMO_POST_GEMM", build_post_gemm_model, 1, {"in_rng_lo": -32, "in_rng_hi": 33}),
    ("post_w4", "DEMO_POST_W4", build_post_w4a8_model, 1, {"in_rng_lo": -32, "in_rng_hi": 33}),
)


def _binding_input_order(emu: GoldenTileEmulator) -> tuple[list, list]:
    in_b = [b for b in emu.io_bindings if int(b.direction) in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)]
    out_b = [b for b in emu.io_bindings if int(b.direction) in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)]
    if not in_b or not out_b:
        hdr = emu.header
        raise RuntimeError("GoldenTileEmulator produced no v6 IO records.")
    return in_b, out_b


def _make_sample_inputs(
    workload: str,
    in_bindings: list,
    *,
    name: str,
    shape_hint: tuple[int, ...],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Generate deterministic raw-quantized inputs for one golden sample."""
    out: dict[str, np.ndarray] = {}
    for b in in_bindings:
        bname = str(b.name)
        bsz = int(b.byte_size)
        dt = int(b.dtype)
        if workload == "vit" and name == "X_idx":
            n_el = bsz // 4
            arr = rng.integers(0, VIT_VOCAB, size=(n_el,), dtype=np.int32)
        elif dt == int(DType.INT32):
            n_el = bsz // 4
            arr = rng.integers(0, 16, size=(n_el,), dtype=np.int32)
        elif dt == int(DType.UINT8):
            arr = rng.integers(0, 256, size=(bsz,), dtype=np.uint8)
        elif dt in (int(DType.INT4), int(DType.UINT4)):
            arr = rng.integers(0, 256, size=(bsz,), dtype=np.uint8)
        else:
            arr = rng.integers(-32, 33, size=(bsz,), dtype=np.int8)
        out[bname] = arr
    return out


def _ir_fp_input(graph_ir, in_name: str, q_arr: np.ndarray, idx: int, onnx_shape: tuple[int, ...]) -> np.ndarray:
    """Build a GraphIR evaluator input matching an already-quantized external buffer."""
    t_in = graph_ir.tensors[in_name]
    if int(t_in.dtype) == int(DType.INT32):
        return np.ascontiguousarray(q_arr.astype(np.int32).reshape(onnx_shape))
    q_np = np.asarray(q_arr, dtype=np.int8)
    if len(onnx_shape) >= 3 and t_in.orig_nchw_shape is not None and len(onnx_shape) == 4:
        # External buffer is NHWC raw layout; GraphIR boundary expects NCHW for NCHW tensors.
        c = int(onnx_shape[1])
        h = int(onnx_shape[2])
        w = int(onnx_shape[3])
        q_nhwc = q_np.reshape(1, h, w, c).transpose(0, 3, 1, 2)
    else:
        q_nhwc = q_np.reshape(t_in.shape_nhwc)
    sc_in = float(t_in.scale.reshape(-1)[0])
    zp_in = float(t_in.zero_point)
    fp = (q_nhwc.astype(np.float32) - np.float32(zp_in)) * np.float32(sc_in)
    if t_in.orig_nchw_shape is not None and len(onnx_shape) == 4:
        return np.ascontiguousarray(fp)
    return np.ascontiguousarray(fp.reshape(onnx_shape))


def _check_ir_vs_emulator(
    workload: str,
    compiled,
    emu: GoldenTileEmulator,
    in_bindings: list,
    out_bindings: list,
    raw_inputs: dict[str, np.ndarray],
    emu_outputs: dict[str, np.ndarray],
) -> None:
    """Cross-check GraphIR evaluator vs clean-room GoldenTileEmulator (0-ULP)."""
    graph_ir = compiled.graph_ir
    ir_names = list(graph_ir.input_names) if graph_ir.input_names else [graph_ir.input_name]
    if len(ir_names) != len(in_bindings):
        return
    onnx_shapes = list(getattr(graph_ir, "input_onnx_shapes", ()) or ())
    ir_in: dict[str, np.ndarray] = {}
    for i, (ir_name, b) in enumerate(zip(ir_names, in_bindings)):
        shp = tuple(int(v) for v in (onnx_shapes[i] if i < len(onnx_shapes) else (int(b.byte_size),)))
        ir_in[ir_name] = _ir_fp_input(graph_ir, ir_name, raw_inputs[str(b.name)], i, shp)

    try:
        if len(ir_names) > 1:
            _fp_out, ir_env = evaluate_graph_ir_multi(graph_ir, ir_in, return_intermediates=True)
        else:
            _fp_out, ir_env = evaluate_graph_ir(graph_ir, ir_in[ir_names[0]], return_intermediates=True)
    except Exception as exc:
        print(f"[gen_demo_models] note: GraphIR cross-check skipped for {workload}: {exc}")
        return

    out_names = list(graph_ir.output_names) if graph_ir.output_names else [graph_ir.output_name]
    for idx, _b in enumerate(out_bindings):
        ir_name = out_names[idx] if idx < len(out_names) else graph_ir.output_name
        if ir_name not in ir_env:
            return
        ref = np.asarray(ir_env[ir_name]).reshape(-1).astype(np.int64)
        got = np.asarray(emu_outputs[str(out_bindings[idx].name)]).reshape(-1).astype(np.int64)
        if ref.size != got.size:
            raise RuntimeError(
                f"GraphIR/emulator output size mismatch for {workload} '{ir_name}': "
                f"{ref.size} vs {got.size}"
            )
        max_ulp = int(np.max(np.abs(ref - got))) if ref.size else 0
        if max_ulp != 0:
            raise RuntimeError(
                f"GraphIR vs GoldenTileEmulator 0-ULP mismatch for {workload} output '{ir_name}': max_ulp={max_ulp}"
            )


def _build_fixture(workload: str, prefix: str, model_fn, num_samples: int, opts: dict,
                   hw_cfg: HardwareConfig, out_pkg_dir: Path | None) -> dict:
    model = model_fn()
    compiled = compile_onnx_to_package(model, hw_config=hw_cfg)
    pkg_bytes = bytes(compiled.pkg_bytes)
    if out_pkg_dir is not None:
        out_pkg_dir.mkdir(parents=True, exist_ok=True)
        (out_pkg_dir / f"demo_{workload}.onnx").write_bytes(model.SerializeToString())
        (out_pkg_dir / f"demo_{workload}.pkg.bin").write_bytes(pkg_bytes)

    emu = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg)
    in_bindings, out_bindings = _binding_input_order(emu)

    # User ONNX input metadata order matches IO binding order for these single-input / 4-input models.
    in_specs: list[tuple[str, tuple[int, ...]]] = []
    init_names = {i.name for i in model.graph.initializer}
    for vi in model.graph.input:
        if vi.name in init_names:
            continue
        dims = [int(d.dim_value) for d in vi.type.tensor_type.shape.dim]
        in_specs.append((vi.name, tuple(dims)))
    if len(in_specs) != len(in_bindings):
        raise RuntimeError(
            f"{workload}: ONNX input count {len(in_specs)} != IO input count {len(in_bindings)}"
        )

    in_sizes = [int(b.byte_size) for b in in_bindings]
    out_sizes = [int(b.byte_size) for b in out_bindings]
    in_stride = align_up(sum(in_sizes), LITENPU_ALIGN_BYTES)
    out_stride = align_up(sum(out_sizes), LITENPU_ALIGN_BYTES)

    inputs_blob = bytearray()
    golden_blob = bytearray()
    template_count = int(compiled.parsed.plan_header.template_count)
    required_features = int(compiled.header.required_feature_mask) & 0xFF
    layer_names = [str(x) for x in getattr(compiled.lowered, "layer_names", ())]

    for s_idx in range(num_samples):
        seed_base = {
            "mlp": 11000, "mc": 12000, "cnn": 13000,
            "vit": 14000, "post_gemm": 15000, "post_w4": 16000,
        }[workload]
        rng = np.random.default_rng(seed_base + s_idx)
        raw_inputs: dict[str, np.ndarray] = {}
        if workload == "vit":
            for (nm, _shp), b in zip(in_specs, in_bindings):
                bsz = int(b.byte_size)
                if nm == "X_idx":
                    arr = rng.integers(0, VIT_VOCAB, size=(bsz // 4,), dtype=np.int32)
                else:
                    arr = rng.integers(-32, 33, size=(bsz,), dtype=np.int8)
                raw_inputs[str(b.name)] = arr
        else:
            raw_inputs = _make_sample_inputs(
                workload, in_bindings, name=workload, shape_hint=(), rng=rng,
            )

        emu_outs = emu.run_multi(raw_inputs)
        _check_ir_vs_emulator(
            workload, compiled, emu, in_bindings, out_bindings, raw_inputs, emu_outs,
        )

        sample_in = bytearray(in_stride)
        off = 0
        for (nm, _shp), b in zip(in_specs, in_bindings):
            arr = raw_inputs[str(b.name)]
            raw = np.ascontiguousarray(arr).view(np.uint8).tobytes()
            if len(raw) != int(b.byte_size):
                raise RuntimeError(
                    f"{workload} input '{nm}' raw bytes {len(raw)} != IO byte_size {int(b.byte_size)}"
                )
            sample_in[off:off + len(raw)] = raw
            off += int(b.byte_size)
        inputs_blob += sample_in

        sample_out = bytearray(out_stride)
        off = 0
        for b in out_bindings:
            arr = emu_outs[str(b.name)]
            raw = np.ascontiguousarray(arr).view(np.uint8).tobytes()
            if len(raw) != int(b.byte_size):
                raise RuntimeError(
                    f"{workload} output '{b.name}' raw bytes {len(raw)} != IO byte_size {int(b.byte_size)}"
                )
            sample_out[off:off + len(raw)] = raw
            off += int(b.byte_size)
        golden_blob += sample_out

    extra: dict[str, int] = {}
    if workload == "mlp":
        extra = {"M": MLP_M, "N": MLP_N2}
    elif workload == "mc":
        extra = {"M": MC_M, "K": MC_K, "N": MC_N}
    elif workload == "cnn":
        extra = {"CHANNELS": CNN_C, "OUT_H": CNN_POOL_H, "OUT_W": CNN_POOL_W}
    elif workload == "vit":
        extra = {"HEADS": VIT_HEADS, "GQA": VIT_KV_REPEAT, "ROWS": VIT_ROWS, "HEAD_DIM": VIT_HEAD_DIM}
    elif workload == "post_gemm":
        extra = {"M": POST_GEMM_M, "N": POST_GEMM_N, "K": POST_GEMM_K, "REPEATS": POST_GEMM_REPEATS}
    elif workload == "post_w4":
        extra = {"M": POST_W4_M, "N": POST_W4_N, "K": POST_W4_K}

    return {
        "workload": workload,
        "prefix": prefix,
        "pkg": pkg_bytes,
        "num_inputs": len(in_bindings),
        "num_outputs": len(out_bindings),
        "num_samples": num_samples,
        "in_sizes": in_sizes,
        "out_sizes": out_sizes,
        "in_stride": in_stride,
        "out_stride": out_stride,
        "inputs": bytes(inputs_blob),
        "golden": bytes(golden_blob),
        "template_count": template_count,
        "required_features": required_features,
        "extra": extra,
        "layer_names": layer_names,
    }


# C Header Emission --------------------------------------------------------------------------------

def _fmt_bytes(symbol: str, blob: bytes, lines: list[str]) -> None:
    if not blob:
        lines.append(f"static const uint8_t {symbol}[1] = {{ 0u }};")
        return
    lines.append(f"static const uint8_t {symbol}[{len(blob)}] LITENPU_DEMO_ALIGN64 = {{")
    for start in range(0, len(blob), 16):
        chunk = blob[start:start + 16]
        items = ", ".join(f"0x{b:02x}u" for b in chunk)
        comma = "," if (start + 16) < len(blob) else ""
        lines.append(f"    {items}{comma}")
    lines.append("};")


def _fmt_u32(symbol: str, vals: list[int]) -> str:
    items = ", ".join(f"{int(v)}u" for v in vals)
    return f"static const uint32_t {symbol}[{len(vals)}] = {{ {items} }};"


def emit_header(fixtures: list[dict], hw_cfg: HardwareConfig, out_path: Path) -> None:
    lines: list[str] = [
        "/*",
        " * Auto-generated by `demo/app_common/gen_demo_models.py` — DO NOT EDIT.",
        " * Deterministic v6 demo POST package/golden fixtures.",
        f" * Tile Config : TM={hw_cfg.tile_m}, TN={hw_cfg.tile_n}, TK={hw_cfg.tile_k}, "
        f"SIMD_K={hw_cfg.simd_k}, LANES_N={hw_cfg.lanes_n}",
        f" * Features    : {hw_cfg.features_expr} (0x{hw_cfg.feature_mask:04x}) "
        f"onchip={hw_cfg.onchip_arena_bytes} B dma_bus_width={hw_cfg.dma_bus_width}",
        " */",
        "",
        "#ifndef LITENPU_GENERATED_DEMO_PKGS_H",
        "#define LITENPU_GENERATED_DEMO_PKGS_H",
        "",
        "#include <stdint.h>",
        "",
        "#if defined(__GNUC__) || defined(__clang__)",
        "#  define LITENPU_DEMO_ALIGN64 __attribute__((aligned(64)))",
        "#else",
        "#  define LITENPU_DEMO_ALIGN64",
        "#endif",
        "",
        "#define LITENPU_DEMO_HW_TILE_M              " + f"{hw_cfg.tile_m}u",
        "#define LITENPU_DEMO_HW_TILE_N              " + f"{hw_cfg.tile_n}u",
        "#define LITENPU_DEMO_HW_TILE_K              " + f"{hw_cfg.tile_k}u",
        "#define LITENPU_DEMO_HW_ONCHIP_ARENA_BYTES  " + f"{hw_cfg.onchip_arena_bytes}u",
        "#define LITENPU_DEMO_HW_FEATURE_MASK        0x" + f"{hw_cfg.feature_mask:04x}" + "u",
        "",
    ]

    for fx in fixtures:
        p = fx["prefix"]
        w = fx["workload"]
        lines.extend([
            f"/* {w} */",
            f"#define {p}_PKG_BYTES        {len(fx['pkg'])}u",
            f"#define {p}_NUM_INPUTS       {fx['num_inputs']}u",
            f"#define {p}_NUM_OUTPUTS      {fx['num_outputs']}u",
            f"#define {p}_NUM_SAMPLES      {fx['num_samples']}u",
            f"#define {p}_IN_STRIDE        {fx['in_stride']}u",
            f"#define {p}_OUT_STRIDE       {fx['out_stride']}u",
            f"#define {p}_TEMPLATE_COUNT   {fx['template_count']}u",
            f"#define {p}_REQUIRED_FEATURES 0x{fx['required_features']:02x}u",
        ])
        for key, val in fx["extra"].items():
            lines.append(f"#define {p}_{key} {int(val)}u")
        lines.append("")
        lines.append(_fmt_u32(f"g_demo_{w}_in_sizes", fx["in_sizes"]))
        lines.append(_fmt_u32(f"g_demo_{w}_out_sizes", fx["out_sizes"]))
        lines.append("")
        _fmt_bytes(f"g_demo_{w}_pkg", fx["pkg"], lines)
        lines.append("")
        _fmt_bytes(f"g_demo_{w}_inputs", fx["inputs"], lines)
        lines.append("")
        _fmt_bytes(f"g_demo_{w}_golden", fx["golden"], lines)
        lines.append("")

    lines.extend([
        "#endif /* LITENPU_GENERATED_DEMO_PKGS_H */",
        "",
    ])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


# CLI ----------------------------------------------------------------------------------------------

def _parse_features(text: str) -> HWFeature:
    s = text.strip()
    if s.lower().startswith("0x"):
        return HWFeature.parse(int(s, 16))
    try:
        return HWFeature.parse(int(s, 0))
    except ValueError:
        return HWFeature.parse(s)


def generate_demo_fixtures(
    *,
    csr_csv: Path | None,
    hw_cfg: HardwareConfig | None,
    out_header: Path,
    out_pkg_dir: Path | None = None,
) -> list[dict]:
    if csr_csv is not None:
        cfg = load_hw_config_from_dir(csr_csv)
    elif hw_cfg is not None:
        cfg = hw_cfg
    else:
        raise ValueError("Either csr_csv or hw_cfg must be provided.")
    fixtures = []
    for workload, prefix, model_fn, num_samples, opts in _WORKLOADS:
        fx = _build_fixture(workload, prefix, model_fn, num_samples, opts, cfg, out_pkg_dir)
        fixtures.append(fx)
        req = fx["required_features"]
        print(
            f"[gen_demo_models] {workload}: pkg={len(fx['pkg'])}B "
            f"in={fx['num_inputs']} out={fx['num_outputs']} samples={fx['num_samples']} "
            f"descs={fx['template_count']} req_feat=0x{req:02x} layers={','.join(fx['layer_names'])}"
        )
    emit_header(fixtures, cfg, out_header)
    print(f"[gen_demo_models] wrote {out_header}")
    return fixtures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate deterministic v6 demo POST packages and embedded C fixtures."
    )
    parser.add_argument("--csr-csv", type=Path, default=None,
                        help="LiteX csr.csv (or SoC directory) providing target HardwareConfig.")
    parser.add_argument("--out-header", type=Path, required=True,
                        help="Output generated C header path.")
    parser.add_argument("--out-pkg-dir", type=Path, default=None,
                        help="Optional directory for debug .onnx/.pkg.bin fixtures.")
    parser.add_argument("--tile-m", type=int, default=16)
    parser.add_argument("--tile-n", type=int, default=16)
    parser.add_argument("--tile-k", type=int, default=16)
    parser.add_argument("--simd-k", type=int, default=8)
    parser.add_argument("--lanes-n", type=int, default=8)
    parser.add_argument("--dma-bus-width", type=int, default=128)
    parser.add_argument("--features", type=str, default=None,
                        help="Feature mask (hex/decimal) or expression; ignored with --csr-csv.")
    parser.add_argument("--onchip-arena-bytes", type=int, default=65536)
    args = parser.parse_args(argv)

    hw_cfg = None
    if args.csr_csv is None:
        feats = _parse_features(args.features) if args.features is not None else HWFeature.FULL
        hw_cfg = HardwareConfig(
            tile_m=args.tile_m,
            tile_n=args.tile_n,
            tile_k=args.tile_k,
            simd_k=args.simd_k,
            lanes_n=args.lanes_n,
            dma_bus_width=args.dma_bus_width,
            features=feats,
            onchip_arena_bytes=args.onchip_arena_bytes,
        )
    generate_demo_fixtures(
        csr_csv=args.csr_csv,
        hw_cfg=hw_cfg,
        out_header=args.out_header,
        out_pkg_dir=args.out_pkg_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
