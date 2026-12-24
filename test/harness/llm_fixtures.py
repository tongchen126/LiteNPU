#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Shared test fixtures for ORT / GenAI / LLM / multi-core suites (`test.harness.llm_fixtures`).

Consolidates:
  * Standalone public-API `liblitenpu.so` device telemetry query (decouples
    non-LLM adapter tests from `demo/app_common/llm/`).
  * Race-safe shared mock driver + ORT CustomOp plugin build helper.
  * Synthetic off-the-shelf ONNX LLM builder (`q4_opset14` & `fp16_opset18`).
  * Minimal self-contained HuggingFace BPE tokenizer writer for offline tests.
  * Minimal ONNX LLM signal stub for `resolve_parallel_profile()` `auto_rules`.
"""

from __future__ import annotations

import ctypes
import fcntl
import json
import os
from pathlib import Path
import subprocess
from typing import Any
import unittest

import numpy as np

from litenpu.common import get_build_dir, get_tool_env


_REPO_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- #
# Public `liblitenpu.so` Device Telemetry Oracle (ABI Structs from litenpu.h) #
# --------------------------------------------------------------------------- #

class _LitenpuDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("drv_version", ctypes.c_uint32),
        ("num_cores", ctypes.c_uint32),
        ("tile_m", ctypes.c_uint32),
        ("tile_n", ctypes.c_uint32),
        ("tile_k", ctypes.c_uint32),
        ("simd_k", ctypes.c_uint32),
        ("lanes_n", ctypes.c_uint32),
        ("dma_bytes", ctypes.c_uint32),
        ("feature_mask", ctypes.c_uint32),
        ("feature_mask_any", ctypes.c_uint32),
        ("dtype_mask", ctypes.c_uint32),
        ("mem_is_device_local", ctypes.c_uint8),
        ("address_bits", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 6),
        ("mem_total_bytes", ctypes.c_uint64),
        ("mem_free_bytes", ctypes.c_uint64),
        ("onchip_total_bytes", ctypes.c_uint64),
        ("name", ctypes.c_char * 32),
    ]


class _LitenpuDeviceStats(ctypes.Structure):
    _fields_ = [
        ("num_cores", ctypes.c_uint32),
        ("watchdog_resets", ctypes.c_uint32),
        ("submitted_jobs", ctypes.c_uint64),
        ("completed_jobs", ctypes.c_uint64),
        ("failed_jobs", ctypes.c_uint64),
        ("active_jobs", ctypes.c_uint32),
        ("peak_qdepth", ctypes.c_uint32),
        ("total_hw_cycles", ctypes.c_uint64),
        ("total_stall_cycles", ctypes.c_uint64),
        ("per_core_completed", ctypes.c_uint64 * 8),
    ]


def query_device_telemetry(lib_so: Path, uri: str) -> dict[str, Any] | None:
    """Query live VRAM and per-core job telemetry through public `liblitenpu.so`."""
    if not lib_so.is_file() or uri.startswith("mock://"):
        return None
    try:
        lib = ctypes.CDLL(str(lib_so))
        lib.litenpu_open_uri.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.litenpu_open_uri.restype = ctypes.c_int
        lib.litenpu_close.argtypes = [ctypes.c_void_p]
        lib.litenpu_get_device_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_LitenpuDeviceInfo),
        ]
        lib.litenpu_get_device_info.restype = ctypes.c_int
        lib.litenpu_get_device_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_LitenpuDeviceStats),
        ]
        lib.litenpu_get_device_stats.restype = ctypes.c_int

        dev = ctypes.c_void_p()
        if lib.litenpu_open_uri(uri.encode("utf-8"), None, ctypes.byref(dev)) != 0 or not dev:
            return None
        try:
            info = _LitenpuDeviceInfo()
            stats = _LitenpuDeviceStats()
            lib.litenpu_get_device_info(dev, ctypes.byref(info))
            lib.litenpu_get_device_stats(dev, ctypes.byref(stats))
            return {
                "name": info.name.decode("utf-8", errors="replace"),
                "num_cores": int(info.num_cores),
                "mem_total_bytes": int(info.mem_total_bytes),
                "mem_free_bytes": int(info.mem_free_bytes),
                "mem_used_bytes": int(info.mem_total_bytes - info.mem_free_bytes),
                "completed_jobs": int(stats.completed_jobs),
                "failed_jobs": int(stats.failed_jobs),
                "total_hw_cycles": int(stats.total_hw_cycles),
                "per_core_completed": [
                    int(stats.per_core_completed[c]) for c in range(int(info.num_cores))
                ],
            }
        finally:
            lib.litenpu_close(dev)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Shared Mock Driver + ORT CustomOp Plugin Builder                            #
# --------------------------------------------------------------------------- #

def ensure_mock_ort_plugin_build(out_dir: Path | None = None) -> Path:
    """Build `liblitenpu.so` + `liblitenpu_ort.so` with `LITENPU_ENABLE_MOCK_BACKEND=1`.

    Uses a per-directory file lock so concurrent test runners share the build
    output safely without racing `make`.
    """
    dst = Path(out_dir) if out_dir is not None else (Path(get_build_dir()) / "shared_driver_mock")
    dst.mkdir(parents=True, exist_ok=True)
    lock_path = dst / ".make.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            proc = subprocess.run(
                [
                    "make",
                    "-C",
                    str(_REPO_ROOT / "driver"),
                    f"OUT_DIR={dst}",
                    "LITENPU_ENABLE_MOCK_BACKEND=1",
                    "all",
                    "ort_plugin",
                ],
                capture_output=True,
                text=True,
                env=get_tool_env(),
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"mock ort_plugin build failed:\n{proc.stdout}\n{proc.stderr}"
                )
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
    return dst


def write_tp2_test_policy(
    dst_path: Path,
    *,
    profile: str = "llm_decoder",
    min_out_channels: int = 64,
    min_macs: int = 8192,
) -> Path:
    """Write a test copy of `spec/parallel_policy.json` with lowered TP2 sharding thresholds."""
    pol = json.loads((_REPO_ROOT / "spec" / "parallel_policy.json").read_text(encoding="utf-8"))
    pol["profiles"][profile]["tensor_shard"]["min_out_channels"] = int(min_out_channels)
    pol["profiles"][profile]["tensor_shard"]["min_macs"] = int(min_macs)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(pol, indent=2), encoding="utf-8")
    return dst


def make_llm_policy_signal_model() -> Any:
    """Build a minimal in-memory ONNX LLM signal stub for `resolve_parallel_profile()` `auto_rules`."""
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("MatMulNBits", ["x", "w", "s"], ["y"], domain="com.microsoft")],
        "llm_policy_signal",
        [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 1]),
            helper.make_tensor_value_info("past_key_values.0.key", TensorProto.FLOAT, [1, 1, 0, 1]),
        ],
        [
            helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, 1]),
            helper.make_tensor_value_info("present.0.key", TensorProto.FLOAT, [1, 1, 1, 1]),
        ],
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
    )


def resolve_live_hw_ort_env(
    testcase: unittest.TestCase, *, need_ort_plugin: bool = True
) -> tuple[str, Path, Path]:
    """Resolve `LITENPU_HW_URI` / `LITENPU_HW_BUILD_DIR` or skip cleanly via `testcase.skipTest`."""
    hw_uri = os.environ.get("LITENPU_HW_URI", "").strip()
    hw_dir = os.environ.get("LITENPU_HW_BUILD_DIR", "").strip()
    if not hw_uri or not hw_dir:
        testcase.skipTest("set LITENPU_HW_URI and LITENPU_HW_BUILD_DIR for live FPGA check")
    hw_path = Path(hw_dir)
    lib_name = "liblitenpu_ort.so" if need_ort_plugin else "liblitenpu.so"
    target_so = hw_path / lib_name
    if not target_so.is_file():
        testcase.skipTest(f"missing {target_so}")
    return hw_uri, hw_path, target_so


# --------------------------------------------------------------------------- #
# Synthetic ONNX LLM & Offline HF Tokenizer Builders                          #
# --------------------------------------------------------------------------- #

def quantize_w4_sym_zp8(
    w_nk: np.ndarray, block_size: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric 4-bit quantization (`zp = 8`, 3-input `MatMulNBits` style) including negative scales.

    Mirrors Microsoft ORT `MatMulNBitsQuantizer`, which uses negative scales on blocks where
    `|min(w)| > |max(w)|` to utilize the extra `-8` quantized bin.
    """
    n_dim, k_dim = w_nk.shape
    n_blocks = k_dim // block_size
    w_grp = w_nk.reshape(n_dim, n_blocks, block_size).astype(np.float32)
    w_min = np.min(w_grp, axis=2)
    w_max = np.max(w_grp, axis=2)
    amax = np.maximum(np.maximum(np.abs(w_min), np.abs(w_max)), 1e-6)
    sign = np.where(np.abs(w_min) > np.abs(w_max), -1.0, 1.0).astype(np.float32)
    scales = (sign * (amax / 7.0)).astype(np.float32)
    q = np.clip(np.round(w_grp / scales[:, :, None]) + 8.0, 0.0, 15.0).astype(np.uint8)
    pairs = q.reshape(n_dim, k_dim // 2, 2)
    packed = (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).astype(np.uint8)
    return packed.reshape(n_dim, n_blocks, block_size // 2), scales.reshape(n_dim * n_blocks)


def _add_rmsnorm(
    nodes: list[Any],
    inits: list[Any],
    inp: str,
    w: np.ndarray,
    eps: float,
    pfx: str,
    *,
    fp16: bool = False,
    opset: int = 14,
) -> str:
    from onnx import helper, numpy_helper

    np_dt = np.float16 if fp16 else np.float32
    inits.append(numpy_helper.from_array(w.astype(np_dt), f"{pfx}_w"))
    inits.append(numpy_helper.from_array(np.array(eps, dtype=np_dt), f"{pfx}_eps"))
    nodes.append(helper.make_node("Mul", [inp, inp], [f"{pfx}_sq"]))
    if opset >= 18:
        nodes.append(
            helper.make_node("ReduceMean", [f"{pfx}_sq", "const_last_axis"], [f"{pfx}_mean"], keepdims=1)
        )
    else:
        nodes.append(helper.make_node("ReduceMean", [f"{pfx}_sq"], [f"{pfx}_mean"], axes=[-1], keepdims=1))
    nodes.append(helper.make_node("Add", [f"{pfx}_mean", f"{pfx}_eps"], [f"{pfx}_var"]))
    nodes.append(helper.make_node("Sqrt", [f"{pfx}_var"], [f"{pfx}_std"]))
    nodes.append(helper.make_node("Div", [inp, f"{pfx}_std"], [f"{pfx}_norm"]))
    nodes.append(helper.make_node("Mul", [f"{pfx}_norm", f"{pfx}_w"], [f"{pfx}_out"]))
    return f"{pfx}_out"


def build_synthetic_onnx_llm(
    dst_dir: Path,
    *,
    mode: str,
) -> Path:
    """Build a synthetic off-the-shelf ONNX LLM (`mode='q4_opset14'` or `'fp16_opset18'`)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    from litenpu.demo.app_common.llm.llm_common import (
        pack_ort_u4_zero_points,
        quantize_w4_group_asym,
    )

    dst_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026 if mode == "q4_opset14" else 2027)
    d_model, d_ffn, n_layers = 128, 256, 2
    n_heads, n_kv, head_dim, vocab = 4, 2, 32, 256
    q_dim, kv_dim = n_heads * head_dim, n_kv * head_dim
    qkv_dim = q_dim + 2 * kv_dim
    fp16 = (mode == "fp16_opset18")
    opset = 18 if fp16 else 14
    tp_et = TensorProto.FLOAT16 if fp16 else TensorProto.FLOAT
    np_dt = np.float16 if fp16 else np.float32

    cfg = {
        "model_type": "qwen2",
        "hidden_size": d_model,
        "intermediate_size": d_ffn,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 512,
        "tie_word_embeddings": True,
        "bos_token_id": 1,
        "eos_token_id": [2],
    }
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = [
        numpy_helper.from_array(np.array([0, 0, n_heads, head_dim], dtype=np.int64), "shape_q4"),
        numpy_helper.from_array(np.array([0, 0, n_kv, head_dim], dtype=np.int64), "shape_kv4"),
        numpy_helper.from_array(np.array([0, 0, q_dim], dtype=np.int64), "shape_attn3"),
        numpy_helper.from_array(np.array([q_dim, kv_dim, kv_dim], dtype=np.int64), "split_qkv"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), "const_axis2"),
        numpy_helper.from_array(np.array([1, 1, n_heads // n_kv, 1, 1], dtype=np.int64), "const_kv_tile"),
        numpy_helper.from_array(np.array([0, n_heads, -1, head_dim], dtype=np.int64), "shape_kv_rep"),
        numpy_helper.from_array(np.array(1.0 / np.sqrt(float(head_dim)), dtype=np_dt), "const_inv_d"),
        numpy_helper.from_array(np.array(1.0, dtype=np_dt), "const_one"),
        numpy_helper.from_array(np.array(-1e4 if fp16 else -1e9, dtype=np_dt), "const_neg_inf"),
        numpy_helper.from_array(np.array([1, 2], dtype=np.int64), "const_axes_12"),
    ]
    if opset >= 18:
        inits.append(numpy_helper.from_array(np.array([-1], dtype=np.int64), "const_last_axis"))

    inputs: list[onnx.ValueInfoProto] = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch_size", "sequence_length"]),
        helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch_size", "total_sequence_length"]),
    ]
    outputs: list[onnx.ValueInfoProto] = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch_size", "sequence_length", vocab]),
    ]

    embed = rng.normal(0.0, 0.25, size=(vocab, d_model)).astype(np_dt)
    inits.append(numpy_helper.from_array(embed, "embed_w"))
    nodes.append(helper.make_node("Gather", ["embed_w", "input_ids"], ["h_0"], axis=0))

    nodes.append(helper.make_node("Cast", ["attention_mask"], ["am_flt"], to=tp_et))
    nodes.append(helper.make_node("Sub", ["const_one", "am_flt"], ["am_inv"]))
    nodes.append(helper.make_node("Mul", ["am_inv", "const_neg_inf"], ["am_bias_2d"]))
    nodes.append(helper.make_node("Unsqueeze", ["am_bias_2d", "const_axes_12"], ["am_bias_4d"]))

    def _emit_linear(x_name: str, y_name: str, w_nk: np.ndarray, tag: str, bias: np.ndarray | None = None) -> None:
        n_d, k_d = w_nk.shape
        if not fp16:
            bp, sc = quantize_w4_sym_zp8(w_nk, block_size=32)
            inits.append(numpy_helper.from_array(bp, f"{tag}_B"))
            inits.append(numpy_helper.from_array(sc, f"{tag}_S"))
            mm_in = [x_name, f"{tag}_B", f"{tag}_S"]
            if bias is not None:
                inits.append(numpy_helper.from_array(bias.astype(np.float32), f"{tag}_bias"))
                mm_in.extend(["", "", f"{tag}_bias"])
            nodes.append(
                helper.make_node(
                    "MatMulNBits",
                    mm_in,
                    [y_name],
                    name=f"{tag}_nbits",
                    domain="com.microsoft",
                    K=k_d,
                    N=n_d,
                    bits=4,
                    block_size=32,
                )
            )
        else:
            inits.append(numpy_helper.from_array(w_nk.astype(np.float16), f"{tag}_W_nk"))
            nodes.append(helper.make_node("Transpose", [f"{tag}_W_nk"], [f"{tag}_W_kn"], perm=[1, 0]))
            mm_out = f"{tag}_mm" if bias is not None else y_name
            nodes.append(helper.make_node("MatMul", [x_name, f"{tag}_W_kn"], [mm_out], name=f"{tag}_mm"))
            if bias is not None:
                inits.append(numpy_helper.from_array(bias.astype(np.float16), f"{tag}_bias"))
                nodes.append(helper.make_node("Add", [mm_out, f"{tag}_bias"], [y_name]))

    h_cur = "h_0"
    for i in range(n_layers):
        pk_in, pv_in = f"past_key_values.{i}.key", f"past_key_values.{i}.value"
        pk_out, pv_out = f"present.{i}.key", f"present.{i}.value"
        inputs.append(helper.make_tensor_value_info(pk_in, tp_et, ["batch_size", n_kv, "past_sequence_length", head_dim]))
        inputs.append(helper.make_tensor_value_info(pv_in, tp_et, ["batch_size", n_kv, "past_sequence_length", head_dim]))
        outputs.append(helper.make_tensor_value_info(pk_out, tp_et, ["batch_size", n_kv, "total_sequence_length", head_dim]))
        outputs.append(helper.make_tensor_value_info(pv_out, tp_et, ["batch_size", n_kv, "total_sequence_length", head_dim]))

        r1 = _add_rmsnorm(nodes, inits, h_cur, rng.uniform(0.8, 1.2, size=(d_model,)), 1e-6, f"l{i}_r1", fp16=fp16, opset=opset)
        w_qkv = rng.normal(0.0, 0.1, size=(qkv_dim, d_model)).astype(np.float32)
        b_qkv = rng.normal(0.0, 0.05, size=(qkv_dim,)).astype(np.float32)
        _emit_linear(r1, f"l{i}_qkv", w_qkv, f"l{i}_qkv", bias=b_qkv)

        nodes.append(helper.make_node("Split", [f"l{i}_qkv", "split_qkv"], [f"l{i}_q", f"l{i}_k", f"l{i}_v"], axis=-1))
        nodes.append(helper.make_node("Reshape", [f"l{i}_q", "shape_q4"], [f"l{i}_q4"]))
        nodes.append(helper.make_node("Reshape", [f"l{i}_k", "shape_kv4"], [f"l{i}_k4"]))
        nodes.append(helper.make_node("Reshape", [f"l{i}_v", "shape_kv4"], [f"l{i}_v4"]))
        nodes.append(helper.make_node("Transpose", [f"l{i}_q4"], [f"l{i}_qh"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Transpose", [f"l{i}_k4"], [f"l{i}_kh"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Transpose", [f"l{i}_v4"], [f"l{i}_vh"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Concat", [pk_in, f"l{i}_kh"], [pk_out], axis=2))
        nodes.append(helper.make_node("Concat", [pv_in, f"l{i}_vh"], [pv_out], axis=2))

        nodes.append(helper.make_node("Unsqueeze", [pk_out, "const_axis2"], [f"l{i}_ku"]))
        nodes.append(helper.make_node("Tile", [f"l{i}_ku", "const_kv_tile"], [f"l{i}_ktil"]))
        nodes.append(helper.make_node("Reshape", [f"l{i}_ktil", "shape_kv_rep"], [f"l{i}_krep"]))
        nodes.append(helper.make_node("Unsqueeze", [pv_out, "const_axis2"], [f"l{i}_vu"]))
        nodes.append(helper.make_node("Tile", [f"l{i}_vu", "const_kv_tile"], [f"l{i}_vtil"]))
        nodes.append(helper.make_node("Reshape", [f"l{i}_vtil", "shape_kv_rep"], [f"l{i}_vrep"]))

        nodes.append(helper.make_node("Transpose", [f"l{i}_krep"], [f"l{i}_kt"], perm=[0, 1, 3, 2]))
        nodes.append(helper.make_node("MatMul", [f"l{i}_qh", f"l{i}_kt"], [f"l{i}_qk"]))
        nodes.append(helper.make_node("Mul", [f"l{i}_qk", "const_inv_d"], [f"l{i}_qks"]))
        nodes.append(helper.make_node("Add", [f"l{i}_qks", "am_bias_4d"], [f"l{i}_qkm"]))
        nodes.append(helper.make_node("Softmax", [f"l{i}_qkm"], [f"l{i}_pr"], axis=-1))
        nodes.append(helper.make_node("MatMul", [f"l{i}_pr", f"l{i}_vrep"], [f"l{i}_ctx4"]))
        nodes.append(helper.make_node("Transpose", [f"l{i}_ctx4"], [f"l{i}_ctxt"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Reshape", [f"l{i}_ctxt", "shape_attn3"], [f"l{i}_attn"]))

        _emit_linear(f"l{i}_attn", f"l{i}_o", rng.normal(0.0, 0.1, size=(d_model, q_dim)).astype(np.float32), f"l{i}_o")
        nodes.append(helper.make_node("Add", [h_cur, f"l{i}_o"], [f"l{i}_h1"]))

        r2 = _add_rmsnorm(nodes, inits, f"l{i}_h1", rng.uniform(0.8, 1.2, size=(d_model,)), 1e-6, f"l{i}_r2", fp16=fp16, opset=opset)
        _emit_linear(r2, f"l{i}_gate", rng.normal(0.0, 0.1, size=(d_ffn, d_model)).astype(np.float32), f"l{i}_gate")
        _emit_linear(r2, f"l{i}_up", rng.normal(0.0, 0.1, size=(d_ffn, d_model)).astype(np.float32), f"l{i}_up")
        nodes.append(helper.make_node("Sigmoid", [f"l{i}_gate"], [f"l{i}_gsig"]))
        nodes.append(helper.make_node("Mul", [f"l{i}_gate", f"l{i}_gsig"], [f"l{i}_gsilu"]))
        nodes.append(helper.make_node("Mul", [f"l{i}_gsilu", f"l{i}_up"], [f"l{i}_sw"]))
        _emit_linear(f"l{i}_sw", f"l{i}_dn", rng.normal(0.0, 0.1, size=(d_model, d_ffn)).astype(np.float32), f"l{i}_dn")
        h_next = f"h_{i + 1}"
        nodes.append(helper.make_node("Add", [f"l{i}_h1", f"l{i}_dn"], [h_next]))
        h_cur = h_next

    h_fin = _add_rmsnorm(nodes, inits, h_cur, rng.uniform(0.8, 1.2, size=(d_model,)), 1e-6, "fin_rms", fp16=fp16, opset=opset)
    w_lm = rng.normal(0.0, 0.1, size=(vocab, d_model)).astype(np.float32)
    if not fp16:
        bp, sc, zp = quantize_w4_group_asym(w_lm, block_size=32)
        zp_ort = pack_ort_u4_zero_points(zp, vocab, d_model // 32)
        inits.extend([
            numpy_helper.from_array(bp, "lm_B"),
            numpy_helper.from_array(sc, "lm_S"),
            numpy_helper.from_array(zp_ort, "lm_Z"),
        ])
        nodes.append(
            helper.make_node(
                "MatMulNBits",
                [h_fin, "lm_B", "lm_S", "lm_Z"],
                ["logits"],
                name="lm_head_nbits",
                domain="com.microsoft",
                K=d_model,
                N=vocab,
                bits=4,
                block_size=32,
            )
        )
        opsets = [helper.make_opsetid("", opset), helper.make_opsetid("com.microsoft", 1)]
    else:
        inits.append(numpy_helper.from_array(w_lm.T.astype(np.float16), "lm_W_kn"))
        nodes.append(helper.make_node("MatMul", [h_fin, "lm_W_kn"], ["logits_f16"], name="lm_head_fp16"))
        nodes.append(helper.make_node("Cast", ["logits_f16"], ["logits"], to=TensorProto.FLOAT))
        opsets = [helper.make_opsetid("", opset)]

    graph = helper.make_graph(nodes, f"synth_onnx_llm_{mode}", inputs, outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=opsets, ir_version=7 if opset < 18 else 9)
    onnx_file = dst_dir / f"model_{mode}.onnx"
    onnx.save_model(
        model,
        str(onnx_file),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=f"model_{mode}.onnx_data",
        size_threshold=4096,
    )
    return onnx_file


def write_minimal_hf_tokenizer(dst_dir: Path, vocab_size: int = 256) -> None:
    """Write a self-contained HuggingFace BPE `tokenizer.json` compatible with `onnxruntime-genai`."""
    vocab: dict[str, int] = {"<unk>": 0, "<s>": 1, "</s>": 2}
    idx = 3
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _.,!?:;/<>|-'\"()[]":
        if ch not in vocab:
            vocab[ch] = idx
            idx += 1
    for bl_ch in ("\u0120", "\u010a"):
        if bl_ch not in vocab:
            vocab[bl_ch] = idx
            idx += 1
    while idx < vocab_size:
        vocab[f"t{idx}"] = idx
        idx += 1

    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 0, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "<s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 2, "content": "</s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": False,
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    (dst_dir / "tokenizer.json").write_text(json.dumps(tok_json, indent=2), encoding="utf-8")
    (dst_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "GPT2TokenizerFast",
                "bos_token": "<s>",
                "eos_token": "</s>",
                "unk_token": "<unk>",
                "pad_token": "</s>",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
