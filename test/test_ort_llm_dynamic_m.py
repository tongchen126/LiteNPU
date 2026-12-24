#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 2 tests for ORT CustomOp LLM dynamic-M strip-mining, external .pkg.bin,
shared device handles, and sibling prefill weight-BO sharing.

Covers:
  * External ``litenpu_pkg_path`` + ``litenpu_pkg_prefill_path`` resolved via
    ``LITENPU_ORT_PKG_DIR`` (keeping ``model.onnx`` lightweight).
  * Process-wide refcounted device sharing across multiple ``LiteNPUSubgraph``
    nodes inside a single ``onnxruntime.InferenceSession``.
  * Dynamic-M row-strip execution across ``M in {1, 7, 32, 33, 64, 99}`` on
    both 2D ``[M, D]`` and 3D ``[1, S, D]`` FP32 tensors with multi-input and
    multi-output ``W4A8 MatMulNBits + RMSNormalization + SwiGLU`` islands.
  * 0-ULP bit-exact parity against ``GoldenTileEmulator`` on both ``mock://``
    and live XCKU5P PCIe ``npu://`` hardware, plus single-package dynamic-M
    fallback and inline ``litenpu_pkg_tensor`` backward compatibility.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import (
    HardwareConfig,
    HWFeature,
    get_build_dir,
    get_tool_env,
    load_hw_config_from_dir,
)
from litenpu.compiler import plan_builder as pb
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.emulator import GoldenTileEmulator


_REPO_ROOT = Path(__file__).resolve().parent.parent


def _pack_u4_nibbles(w_u4: np.ndarray) -> np.ndarray:
    """Pack [N, K] uint8 values in [0, 15] into [N, K//2] uint8 low-nibble-first."""
    n, k = w_u4.shape
    assert k % 2 == 0
    pairs = w_u4.reshape(n, k // 2, 2)
    return (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).astype(np.uint8)


def _quantize_w4_group_sym(
    w_nk: np.ndarray, block_size: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric group-wise UINT4 (zp=8, q in [1..15]) quantization for MatMulNBits."""
    n, k = w_nk.shape
    assert k % block_size == 0
    n_blocks = k // block_size
    w_grp = w_nk.reshape(n, n_blocks, block_size).astype(np.float32)
    max_abs = np.max(np.abs(w_grp), axis=2)
    scales = np.maximum(max_abs / 7.0, 1e-6).astype(np.float32)
    q = np.clip(np.round(w_grp / scales[:, :, None]) + 8.0, 1.0, 15.0).astype(np.uint8)
    packed = _pack_u4_nibbles(q.reshape(n, k))
    return packed.reshape(n, n_blocks, block_size // 2), scales.reshape(n * n_blocks)


def _add_qdq(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    src: str,
    prefix: str,
    scale: float,
    zp: int = 0,
) -> str:
    sc_name = f"{prefix}_sc"
    zp_name = f"{prefix}_zp"
    q_name = f"{prefix}_q"
    dq_name = f"{prefix}_dq"
    inits.append(numpy_helper.from_array(np.array(scale, dtype=np.float32), sc_name))
    inits.append(numpy_helper.from_array(np.array(zp, dtype=np.int8), zp_name))
    nodes.append(helper.make_node("QuantizeLinear", [src, sc_name, zp_name], [q_name]))
    nodes.append(helper.make_node("DequantizeLinear", [q_name, sc_name, zp_name], [dq_name]))
    return dq_name


def _add_matmul_nbits(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    inp: str,
    name: str,
    w_nk: np.ndarray,
    block_size: int = 32,
) -> str:
    n_dim, k_dim = w_nk.shape
    b_pack, scales = _quantize_w4_group_sym(w_nk, block_size=block_size)
    b_name = f"{name}_B"
    s_name = f"{name}_S"
    out_name = f"{name}_out"
    inits.append(numpy_helper.from_array(b_pack, b_name))
    inits.append(numpy_helper.from_array(scales, s_name))
    nodes.append(
        helper.make_node(
            "MatMulNBits",
            [inp, b_name, s_name],
            [out_name],
            name=name,
            domain="com.microsoft",
            K=int(k_dim),
            N=int(n_dim),
            bits=4,
            block_size=int(block_size),
        )
    )
    return out_name


def _build_pre_attn_island_onnx(
    m_rows: int,
    d_model: int,
    d_kv: int,
    params: dict[str, np.ndarray],
    *,
    x_in_scale: float = 0.04,
) -> onnx.ModelProto:
    """Build PreAttn_QKV island: RMSNorm -> unfused Q/K/V W4A8 MatMulNBits (1 in -> 3 out)."""
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []

    x_dq = _add_qdq(nodes, inits, "x", "x_in", scale=x_in_scale)
    inits.append(numpy_helper.from_array(params["rms_w"].astype(np.float32), "rms_w"))
    nodes.append(
        helper.make_node(
            "SimplifiedLayerNormalization",
            [x_dq, "rms_w"],
            ["rms_out"],
            name="pre_rmsnorm",
            axis=-1,
            epsilon=1e-5,
        )
    )
    rms_dq = _add_qdq(nodes, inits, "rms_out", "rms", scale=0.04)

    q_raw = _add_matmul_nbits(nodes, inits, rms_dq, "q_proj", params["wq"])
    k_raw = _add_matmul_nbits(nodes, inits, rms_dq, "k_proj", params["wk"])
    v_raw = _add_matmul_nbits(nodes, inits, rms_dq, "v_proj", params["wv"])

    q_dq = _add_qdq(nodes, inits, q_raw, "q_out", scale=0.05)
    k_dq = _add_qdq(nodes, inits, k_raw, "k_out", scale=0.05)
    v_dq = _add_qdq(nodes, inits, v_raw, "v_out", scale=0.05)
    # Alias final QDQ outputs to clean graph output names via Identity-free naming:
    nodes[-5].output[0] = "q"
    nodes[-3].output[0] = "k"
    nodes[-1].output[0] = "v"

    graph = helper.make_graph(
        nodes,
        f"pre_attn_m{m_rows}",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [m_rows, d_model])],
        [
            helper.make_tensor_value_info("q", TensorProto.FLOAT, [m_rows, d_model]),
            helper.make_tensor_value_info("k", TensorProto.FLOAT, [m_rows, d_kv]),
            helper.make_tensor_value_info("v", TensorProto.FLOAT, [m_rows, d_kv]),
        ],
        initializer=inits,
    )
    return helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("com.microsoft", 1),
        ],
        ir_version=8,
    )


def _build_post_attn_island_onnx(
    m_rows: int,
    d_model: int,
    d_ffn: int,
    params: dict[str, np.ndarray],
) -> onnx.ModelProto:
    """Build PostAttn_FFN island (2 in -> 1 out):
    O_proj + Add(residual) -> RMSNorm -> Gate(W4A8 + SiLU) * Up(W4A8) -> Down(W4A8) + Add.
    """
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []

    attn_dq = _add_qdq(nodes, inits, "attn_out", "attn_in", scale=0.05)
    res_dq = _add_qdq(nodes, inits, "residual", "res_in", scale=0.04)

    o_raw = _add_matmul_nbits(nodes, inits, attn_dq, "o_proj", params["wo"])
    o_dq = _add_qdq(nodes, inits, o_raw, "o_proj", scale=0.05)

    nodes.append(helper.make_node("Add", [o_dq, res_dq], ["h1_raw"], name="res_add1"))
    h1_dq = _add_qdq(nodes, inits, "h1_raw", "h1", scale=0.06)

    inits.append(numpy_helper.from_array(params["ffn_rms_w"].astype(np.float32), "ffn_rms_w"))
    nodes.append(
        helper.make_node(
            "SimplifiedLayerNormalization",
            [h1_dq, "ffn_rms_w"],
            ["h1_norm_raw"],
            name="post_rmsnorm",
            axis=-1,
            epsilon=1e-5,
        )
    )
    h1_norm_dq = _add_qdq(nodes, inits, "h1_norm_raw", "h1_norm", scale=0.04)

    gate_raw = _add_matmul_nbits(nodes, inits, h1_norm_dq, "gate_proj", params["wgate"])
    gate_pre_dq = _add_qdq(nodes, inits, gate_raw, "gate_pre", scale=0.05)
    nodes.append(helper.make_node("Sigmoid", [gate_pre_dq], ["gate_sig"], name="gate_sigmoid"))
    nodes.append(helper.make_node("Mul", [gate_pre_dq, "gate_sig"], ["gate_silu"], name="gate_silu"))
    gate_dq = _add_qdq(nodes, inits, "gate_silu", "gate", scale=0.05)

    up_raw = _add_matmul_nbits(nodes, inits, h1_norm_dq, "up_proj", params["wup"])
    up_dq = _add_qdq(nodes, inits, up_raw, "up", scale=0.05)

    nodes.append(helper.make_node("Mul", [gate_dq, up_dq], ["swiglu_raw"], name="swiglu_mul"))
    swiglu_dq = _add_qdq(nodes, inits, "swiglu_raw", "swiglu", scale=0.05)

    down_raw = _add_matmul_nbits(nodes, inits, swiglu_dq, "down_proj", params["wdown"])
    down_dq = _add_qdq(nodes, inits, down_raw, "down", scale=0.06)

    nodes.append(helper.make_node("Add", [down_dq, h1_dq], ["y_raw"], name="res_add2"))
    _add_qdq(nodes, inits, "y_raw", "y_out", scale=0.08)
    nodes[-1].output[0] = "y"

    graph = helper.make_graph(
        nodes,
        f"post_attn_m{m_rows}",
        [
            helper.make_tensor_value_info("attn_out", TensorProto.FLOAT, [m_rows, d_model]),
            helper.make_tensor_value_info("residual", TensorProto.FLOAT, [m_rows, d_model]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [m_rows, d_model])],
        initializer=inits,
    )
    return helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("com.microsoft", 1),
        ],
        ir_version=8,
    )


def _quant_i8(x: np.ndarray, scale: float, zp: int = 0) -> np.ndarray:
    q = np.floor(x.astype(np.float64) / float(scale) + 0.5) + float(zp)
    return np.clip(q, -128, 127).astype(np.int8)


def _dequant_i8(q: np.ndarray, scale: float, zp: int = 0) -> np.ndarray:
    return (q.astype(np.float32) - float(zp)) * np.float32(scale)


def _run_golden_multi_row(
    pkg_m1: bytes,
    hw_cfg: HardwareConfig,
    inputs_f32: list[np.ndarray],
    in_scales: list[float],
    out_scales: list[float],
) -> list[np.ndarray]:
    """Run GoldenTileEmulator row-by-row on M=1 package to produce exact reference."""
    emu = GoldenTileEmulator(pkg_m1, hw_config=hw_cfg)
    lead_shape = inputs_f32[0].shape[:-1]
    m_rows = int(np.prod(lead_shape))
    flat_ins = [x.reshape(m_rows, x.shape[-1]) for x in inputs_f32]
    outs_per_row: list[list[np.ndarray]] = []
    for r in range(m_rows):
        row_qs = [_quant_i8(flat_ins[i][r : r + 1], in_scales[i]) for i in range(len(flat_ins))]
        res = emu.run_multi(row_qs)
        out_vals = list(res.values())
        row_outs = [
            _dequant_i8(out_vals[j].reshape(1, -1), out_scales[j])
            for j in range(len(out_scales))
        ]
        outs_per_row.append(row_outs)
    stacked = []
    for j in range(len(out_scales)):
        arr = np.concatenate([row[j] for row in outs_per_row], axis=0)
        stacked.append(arr.reshape(*lead_shape, arr.shape[-1]))
    return stacked


def _make_ort_wrapper_model(
    d_model: int,
    d_kv: int,
    pre_m1_rel: str,
    pre_m32_rel: str | None,
    post_m1_rel: str,
    post_m32_rel: str | None,
    rank: int = 3,
    inline_pkg_bytes: bytes | None = None,
) -> onnx.ModelProto:
    """Wrap PreAttn_QKV + PostAttn_FFN as two LiteNPUSubgraph nodes in one ONNX graph."""
    shape_in = ["B", "S", d_model] if rank == 3 else ["M", d_model]
    shape_kv = ["B", "S", d_kv] if rank == 3 else ["M", d_kv]

    pre_attrs: dict[str, object] = {"fallback_policy": "disabled"}
    if inline_pkg_bytes is not None:
        pre_attrs["litenpu_pkg_tensor"] = numpy_helper.from_array(
            np.frombuffer(inline_pkg_bytes, dtype=np.uint8).copy(), "inline_pkg"
        )
    else:
        pre_attrs["litenpu_pkg_path"] = pre_m1_rel
        if pre_m32_rel is not None:
            pre_attrs["litenpu_pkg_prefill_path"] = pre_m32_rel

    post_attrs: dict[str, object] = {
        "fallback_policy": "disabled",
        "litenpu_pkg_path": post_m1_rel,
    }
    if post_m32_rel is not None:
        post_attrs["litenpu_pkg_prefill_path"] = post_m32_rel

    nodes = [
        helper.make_node(
            "LiteNPUSubgraph",
            ["x"],
            ["q", "k", "v"],
            name="layer0_pre_attn",
            domain="com.litenpu",
            **pre_attrs,
        ),
        helper.make_node(
            "LiteNPUSubgraph",
            ["q", "x"],
            ["y"],
            name="layer0_post_attn",
            domain="com.litenpu",
            **post_attrs,
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "llm_two_island_test",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape_in)],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, shape_in),
            helper.make_tensor_value_info("k", TensorProto.FLOAT, shape_kv),
            helper.make_tensor_value_info("v", TensorProto.FLOAT, shape_kv),
        ],
        value_info=[helper.make_tensor_value_info("q", TensorProto.FLOAT, shape_in)],
    )
    return helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("com.litenpu", 1),
        ],
        ir_version=8,
    )


class TestOrtLlmDynamicM(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("gcc") is None or shutil.which("make") is None:
            raise unittest.SkipTest("gcc/make unavailable")
        cls.work = Path(get_build_dir()) / "test_ort_llm_dynamic_m"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.mock_dir = cls.work / "driver_mock"
        cls.mock_dir.mkdir(parents=True, exist_ok=True)

        proc = subprocess.run(
            [
                "make",
                "-C",
                str(_REPO_ROOT / "driver"),
                f"OUT_DIR={cls.mock_dir}",
                "LITENPU_ENABLE_MOCK_BACKEND=1",
                "all",
                "ort_plugin",
            ],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        if proc.returncode != 0:
            raise RuntimeError(f"mock ort_plugin build failed:\n{proc.stdout}\n{proc.stderr}")

        rng = np.random.default_rng(2026)
        cls.d_model = 128
        cls.d_kv = 64
        cls.d_ffn = 256
        cls.params = {
            "rms_w": rng.uniform(0.7, 1.3, size=(cls.d_model,)).astype(np.float32),
            "wq": rng.normal(0.0, 0.12, size=(cls.d_model, cls.d_model)).astype(np.float32),
            "wk": rng.normal(0.0, 0.12, size=(cls.d_kv, cls.d_model)).astype(np.float32),
            "wv": rng.normal(0.0, 0.12, size=(cls.d_kv, cls.d_model)).astype(np.float32),
            "wo": rng.normal(0.0, 0.12, size=(cls.d_model, cls.d_model)).astype(np.float32),
            "ffn_rms_w": rng.uniform(0.7, 1.3, size=(cls.d_model,)).astype(np.float32),
            "wgate": rng.normal(0.0, 0.12, size=(cls.d_ffn, cls.d_model)).astype(np.float32),
            "wup": rng.normal(0.0, 0.12, size=(cls.d_ffn, cls.d_model)).astype(np.float32),
            "wdown": rng.normal(0.0, 0.12, size=(cls.d_model, cls.d_ffn)).astype(np.float32),
        }

    def _compile_islands(self, hw_cfg: HardwareConfig, out_dir: Path) -> dict[str, bytes]:
        out_dir.mkdir(parents=True, exist_ok=True)
        pre_m1 = pb.compile_onnx_to_v6_package(
            _build_pre_attn_island_onnx(1, self.d_model, self.d_kv, self.params),
            hw_config=hw_cfg,
            output_pkg_path=str(out_dir / "pre_m1.pkg.bin"),
        )
        pre_m32 = pb.compile_onnx_to_v6_package(
            _build_pre_attn_island_onnx(32, self.d_model, self.d_kv, self.params),
            hw_config=hw_cfg,
            output_pkg_path=str(out_dir / "pre_m32.pkg.bin"),
        )
        post_m1 = pb.compile_onnx_to_v6_package(
            _build_post_attn_island_onnx(1, self.d_model, self.d_ffn, self.params),
            hw_config=hw_cfg,
            output_pkg_path=str(out_dir / "post_m1.pkg.bin"),
        )
        post_m32 = pb.compile_onnx_to_v6_package(
            _build_post_attn_island_onnx(32, self.d_model, self.d_ffn, self.params),
            hw_config=hw_cfg,
            output_pkg_path=str(out_dir / "post_m32.pkg.bin"),
        )
        for name, res in (
            ("pre_m1", pre_m1),
            ("pre_m32", pre_m32),
            ("post_m1", post_m1),
            ("post_m32", post_m32),
        ):
            non_hw = [
                s for s in res.plan.steps if int(s.kind) != int(ps.StepKind.COMPUTE_HW)
            ]
            self.assertEqual(
                len(non_hw),
                0,
                f"{name} unexpectedly required non-HW steps: {non_hw}",
            )
            self.assertGreater(len(res.plan.steps), 0, f"{name} has 0 HW steps")
        return {
            "pre_m1": pre_m1.pkg_bytes,
            "pre_m32": pre_m32.pkg_bytes,
            "post_m1": post_m1.pkg_bytes,
            "post_m32": post_m32.pkg_bytes,
        }

    def _run_ort_dynamic_suite(
        self, hw_cfg: HardwareConfig, plugin_so: Path, uri: str, tag: str
    ) -> None:
        sub = self.work / tag
        pkgs = self._compile_islands(hw_cfg, sub / "pkgs")

        # 1. Dual-package {M=1, M=32} 3D [B, S, D] dynamic strip-mining
        wrapper_3d = _make_ort_wrapper_model(
            self.d_model,
            self.d_kv,
            "pre_m1.pkg.bin",
            "pre_m32.pkg.bin",
            "post_m1.pkg.bin",
            "post_m32.pkg.bin",
            rank=3,
        )
        model_3d_path = sub / "wrapper_3d.onnx"
        onnx.save(wrapper_3d, str(model_3d_path))

        # 2. 2D [M, D] single-package fallback + inline tensor backward compatibility
        wrapper_2d = _make_ort_wrapper_model(
            self.d_model,
            self.d_kv,
            "pre_m1.pkg.bin",
            None,
            "post_m1.pkg.bin",
            None,
            rank=2,
            inline_pkg_bytes=pkgs["pre_m1"],
        )
        model_2d_path = sub / "wrapper_2d_single.onnx"
        onnx.save(wrapper_2d, str(model_2d_path))

        rng = np.random.default_rng(77)
        cases_dir = sub / "cases"
        cases_dir.mkdir(parents=True, exist_ok=True)
        manifest = []
        for seq_len in (1, 7, 32, 33, 64, 99):
            x = rng.uniform(-1.8, 1.8, size=(1, seq_len, self.d_model)).astype(np.float32)
            q_ref, k_ref, v_ref = _run_golden_multi_row(
                pkgs["pre_m1"], hw_cfg, [x], [0.04], [0.05, 0.05, 0.05]
            )
            (y_ref,) = _run_golden_multi_row(
                pkgs["post_m1"], hw_cfg, [q_ref, x], [0.05, 0.04], [0.08]
            )
            npz_path = cases_dir / f"case_3d_{seq_len}.npz"
            np.savez(npz_path, x=x, y=y_ref, k=k_ref, v=v_ref)
            manifest.append({"model": str(model_3d_path), "npz": str(npz_path), "label": f"3d_S{seq_len}"})

        x2d = rng.uniform(-1.5, 1.5, size=(5, self.d_model)).astype(np.float32)
        q2_ref, k2_ref, v2_ref = _run_golden_multi_row(
            pkgs["pre_m1"], hw_cfg, [x2d], [0.04], [0.05, 0.05, 0.05]
        )
        (y2_ref,) = _run_golden_multi_row(
            pkgs["post_m1"], hw_cfg, [q2_ref, x2d], [0.05, 0.04], [0.08]
        )
        npz_2d = cases_dir / "case_2d_5.npz"
        np.savez(npz_2d, x=x2d, y=y2_ref, k=k2_ref, v=v2_ref)
        manifest.append({"model": str(model_2d_path), "npz": str(npz_2d), "label": "2d_single_M5"})

        manifest_path = sub / "cases_manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        # Run ORT in an isolated subprocess so prod vs mock liblitenpu.so never collide
        # in the dynamic linker namespace (`-Wl,-z,nodelete`).
        worker = (
            "import json, sys, numpy as np, onnxruntime as ort\n"
            "plugin_so, manifest_path = sys.argv[1], sys.argv[2]\n"
            "cases = json.loads(open(manifest_path, encoding='utf-8').read())\n"
            "sessions = {}\n"
            "for c in cases:\n"
            "    mp = c['model']\n"
            "    if mp not in sessions:\n"
            "        so = ort.SessionOptions()\n"
            "        so.register_custom_ops_library(plugin_so)\n"
            "        sessions[mp] = ort.InferenceSession(mp, sess_options=so, providers=['CPUExecutionProvider'])\n"
            "    d = np.load(c['npz'])\n"
            "    y_got, k_got, v_got = sessions[mp].run(None, {'x': d['x']})\n"
            "    np.testing.assert_array_equal(k_got, d['k'], err_msg=c['label'] + ' K mismatch')\n"
            "    np.testing.assert_array_equal(v_got, d['v'], err_msg=c['label'] + ' V mismatch')\n"
            "    np.testing.assert_array_equal(y_got, d['y'], err_msg=c['label'] + ' Y mismatch')\n"
            "sessions.clear()\n"
            "print('PASS_ALL', len(cases))\n"
        )
        env = get_tool_env()
        env["LITENPU_DEVICE_URI"] = uri
        env["LITENPU_ORT_PKG_DIR"] = str(sub / "pkgs")
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(plugin_so), str(manifest_path)],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"ORT dynamic-M worker ({tag}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS_ALL", proc.stdout)

    def test_dynamic_m_strip_mining_mock(self) -> None:
        hw_cfg = HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            onchip_arena_bytes=65536,
            features=HWFeature.FULL,
        )
        self._run_ort_dynamic_suite(
            hw_cfg,
            self.mock_dir / "liblitenpu_ort.so",
            "mock://2?features=15&onchip_kb=64",
            "mock_full",
        )

    def test_mismatched_prefill_quant_rejected_mock(self) -> None:
        hw_cfg = HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            onchip_arena_bytes=65536,
            features=HWFeature.FULL,
        )
        sub = self.work / "mock_bad_prefill_scale"
        pkgs_dir = sub / "pkgs"
        pkgs_dir.mkdir(parents=True, exist_ok=True)
        pb.compile_onnx_to_v6_package(
            _build_pre_attn_island_onnx(1, self.d_model, self.d_kv, self.params, x_in_scale=0.04),
            hw_config=hw_cfg,
            output_pkg_path=str(pkgs_dir / "pre_m1.pkg.bin"),
        )
        pb.compile_onnx_to_v6_package(
            _build_pre_attn_island_onnx(32, self.d_model, self.d_kv, self.params, x_in_scale=0.08),
            hw_config=hw_cfg,
            output_pkg_path=str(pkgs_dir / "pre_m32_bad.pkg.bin"),
        )
        wrapper = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        "LiteNPUSubgraph",
                        ["x"],
                        ["q", "k", "v"],
                        name="bad_scale_pair",
                        domain="com.litenpu",
                        fallback_policy="disabled",
                        litenpu_pkg_path="pre_m1.pkg.bin",
                        litenpu_pkg_prefill_path="pre_m32_bad.pkg.bin",
                    )
                ],
                "bad_prefill_scale_test",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", "S", self.d_model])],
                [
                    helper.make_tensor_value_info("q", TensorProto.FLOAT, ["B", "S", self.d_model]),
                    helper.make_tensor_value_info("k", TensorProto.FLOAT, ["B", "S", self.d_kv]),
                    helper.make_tensor_value_info("v", TensorProto.FLOAT, ["B", "S", self.d_kv]),
                ],
            ),
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.litenpu", 1)],
            ir_version=8,
        )
        mp = sub / "bad_scale.onnx"
        onnx.save(wrapper, str(mp))

        worker = (
            "import sys, onnxruntime as ort\n"
            "so = ort.SessionOptions()\n"
            "so.register_custom_ops_library(sys.argv[1])\n"
            "try:\n"
            "    ort.InferenceSession(sys.argv[2], sess_options=so, providers=['CPUExecutionProvider'])\n"
            "except Exception as exc:\n"
            "    print('REJECTED_OK', type(exc).__name__, str(exc))\n"
            "    sys.exit(0)\n"
            "print('UNEXPECTED_ACCEPT')\n"
            "sys.exit(1)\n"
        )
        env = get_tool_env()
        env["LITENPU_DEVICE_URI"] = "mock://2?features=15&onchip_kb=64"
        env["LITENPU_ORT_PKG_DIR"] = str(pkgs_dir)
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(self.mock_dir / "liblitenpu_ort.so"), str(mp)],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Expected mismatched prefill quant scale to be rejected:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("REJECTED_OK", proc.stdout)

    def test_dynamic_m_strip_mining_live_hw(self) -> None:
        hw_uri = os.environ.get("LITENPU_HW_URI", "").strip()
        hw_dir = os.environ.get("LITENPU_HW_BUILD_DIR", "").strip()
        if not hw_uri or not hw_dir:
            self.skipTest("set LITENPU_HW_URI and LITENPU_HW_BUILD_DIR for live FPGA check")
        hw_path = Path(hw_dir)
        plugin_so = hw_path / "liblitenpu_ort.so"
        if not plugin_so.is_file():
            self.skipTest(f"missing {plugin_so}")
        hw_cfg = load_hw_config_from_dir(hw_path)
        self._run_ort_dynamic_suite(hw_cfg, plugin_so, hw_uri, "live_xcku5p")


if __name__ == "__main__":
    unittest.main()
