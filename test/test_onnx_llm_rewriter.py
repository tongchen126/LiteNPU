#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Tests for off-the-shelf ONNX LLM rewrite & compile (`export/onnx_exporter.py`).

Covers:
  * Opset-14 `com.microsoft::MatMulNBits` LLM (`bits=4, block_size=32`, 3-input
    symmetric `zp=8`, 6-input inline bias on fused `qkv_proj`, shared-input
    `gate_proj` + `up_proj`, `attention_mask` without `position_ids`) rewritten
    into a LiteNPU W4A8 bundle with automatic sibling fusion, unused initializer
    pruning, 0-ULP silicon parity (`mock://` and live `npu://`), high logit
    cosine similarity (`> 0.97`), and stateful KV-cache prefill + decode.
  * Opset-18 `FLOAT16` dense `MatMul` LLM (`FLOAT16` activations + `FLOAT16`
    KV-cache + `Transpose` weight helpers + `lm_head_dtype="w4"` pure-HW NPU
    LM-head island offload), verifying `FLOAT16 <-> FLOAT` casts, opset-18
    `ReduceMax`, `0-ULP` parity, and `FLOAT16` KV-cache execution in
    `LitenpuLlmRunner`.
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
from onnx import TensorProto, helper, numpy_helper, shape_inference
import onnxruntime as ort

from litenpu.adapters import LITENPU_CUSTOM_OP_DOMAIN, LITENPU_CUSTOM_OP_NAME
from litenpu.software.llm.backend.genai import build_genai_config_dict
from litenpu.software.llm.export.cli import _parse_args
from litenpu.software.llm.export.onnx_exporter import (
    _fold_redundant_casts,
    _slice_lm_head_last_token,
    rewrite_onnx_llm_bundle,
)
from litenpu.common import (
    HardwareConfig,
    HWFeature,
    get_build_dir,
    get_tool_env,
    load_hw_config_from_dir,
)
from test.harness.llm_fixtures import (
    build_synthetic_onnx_llm as _build_synthetic_onnx_llm,
    ensure_mock_ort_plugin_build,
    quantize_w4_sym_zp8 as _quantize_w4_sym_zp8,
    resolve_live_hw_ort_env,
    write_tp2_test_policy,
)


_REPO_ROOT = Path(__file__).resolve().parent.parent


class TestOnnxLlmRewriter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("gcc") is None or shutil.which("make") is None:
            raise unittest.SkipTest("gcc/make unavailable")
        cls.work = Path(get_build_dir()) / "test_onnx_llm_rewriter"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.q4_onnx = _build_synthetic_onnx_llm(cls.work / "src_q4", mode="q4_opset14")
        cls.fp16_onnx = _build_synthetic_onnx_llm(cls.work / "src_fp16", mode="fp16_opset18")
        cls.mock_dir = ensure_mock_ort_plugin_build()

    def _verify_rewritten_bundle_in_subproc(
        self,
        orig_onnx: Path,
        bundle_dir: Path,
        plugin_so: Path,
        uri: str,
        *,
        expect_kv_fp16: bool,
        min_cos_sim: float = 0.96,
    ) -> None:
        worker = (
            "import json, os, sys, numpy as np, onnxruntime as ort\n"
            "from pathlib import Path\n"
            "from litenpu.software.llm.common.quant_compile import verify_bundle_hw_parity\n"
            "orig_p, bdir, plug, uri = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]\n"
            "expect_f16 = (sys.argv[5] == '1')\n"
            "min_cos = float(sys.argv[6])\n"
            "parity = verify_bundle_hw_parity(bdir, plug, None, uri, max_layers_check=2, seq_lens=(1, 35))\n"
            "assert parity['verdict'] == 'PASS (0-ULP)', parity\n"
            "kv_dt = np.float16 if expect_f16 else np.float32\n"
            "orig_sess = ort.InferenceSession(str(orig_p), providers=['CPUExecutionProvider'])\n"
            "os.environ['LITENPU_DEVICE_URI'] = uri\n"
            "os.environ['LITENPU_ORT_PKG_DIR'] = str(bdir / 'pkgs')\n"
            "so = ort.SessionOptions()\n"
            "so.register_custom_ops_library(str(plug))\n"
            "npu_sess = ort.InferenceSession(str(bdir / 'model.onnx'), sess_options=so, providers=['CPUExecutionProvider'])\n"
            "prompt = np.arange(5, 40, dtype=np.int64).reshape(1, 35)\n"
            "def mk_feeds(s, ids, past_kv, total_s):\n"
            "    f = {'input_ids': ids, 'attention_mask': np.ones((1, total_s), dtype=np.int64), **past_kv}\n"
            "    return f\n"
            "past0 = {inp.name: np.zeros((1, 2, 0, 32), dtype=kv_dt) for inp in orig_sess.get_inputs() if 'past' in inp.name}\n"
            "o_orig = orig_sess.run(None, mk_feeds(orig_sess, prompt, past0, 35))\n"
            "o_npu = npu_sess.run(None, mk_feeds(npu_sess, prompt, past0, 35))\n"
            "l0, l1 = o_orig[0][0, -1].astype(np.float32), o_npu[0][0, -1].astype(np.float32)\n"
            "cos = float(np.dot(l0, l1) / (np.linalg.norm(l0) * np.linalg.norm(l1) + 1e-12))\n"
            "assert np.isfinite(l1).all() and cos >= min_cos, f'cosine={cos}'\n"
            "assert o_npu[1].dtype == kv_dt and o_npu[1].shape == (1, 2, 35, 32)\n"
            "# Run 3 autoregressive decode steps (S=1) with growing attention_mask & KV cache\n"
            "kv_names = [inp.name for inp in npu_sess.get_inputs() if 'past' in inp.name]\n"
            "past = {kv_names[i]: o_npu[1 + i] for i in range(len(kv_names))}\n"
            "nxt = int(np.argmax(l1))\n"
            "for step in range(3):\n"
            "    o_dec = npu_sess.run(None, mk_feeds(npu_sess, np.array([[nxt]], dtype=np.int64), past, 36 + step))\n"
            "    assert o_dec[0].shape == (1, 1, 256) and np.isfinite(o_dec[0]).all()\n"
            "    assert o_dec[1].dtype == kv_dt and o_dec[1].shape == (1, 2, 36 + step, 32)\n"
            "    past = {kv_names[i]: o_dec[1 + i] for i in range(len(kv_names))}\n"
            "    nxt = int(np.argmax(o_dec[0][0, -1]))\n"
            "print(f'REWRITE_E2E_OK cos={cos:.4f} parity={parity[\"verdict\"]}')\n"
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                worker,
                str(orig_onnx),
                str(bundle_dir),
                str(plugin_so),
                uri,
                "1" if expect_kv_fp16 else "0",
                str(min_cos_sim),
            ],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"ONNX rewrite E2E failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("REWRITE_E2E_OK", proc.stdout)

    def test_q4_opset14_rewrite_mock(self) -> None:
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
        out_dir = self.work / "bundle_q4_mock"
        man = rewrite_onnx_llm_bundle(
            self.q4_onnx, hw_cfg, out_dir, prefill_m=32, lm_head_dtype="keep", workers=2
        )
        # 2 layers x 5 projections -> gate+up fused => 8 islands (10 projections)
        self.assertEqual(man["total_offloaded_projections"], 10)
        self.assertEqual(man["total_fused_islands"], 8)
        self.assertEqual(man["total_cpu_fallback_steps"], 0)
        self.assertGreaterEqual(man["pruned_initializers"], 20)
        self.assertTrue(man["wrapper_fusion_enabled"])
        self.assertEqual(man["onchip_io_staging"], "force_m1")
        self.assertEqual(man["internal_tile_blocked"], "auto")
        self.assertGreater(man["onchip_staged_m1_pkg_count"], 0)
        self.assertGreater(man["max_onchip_arena_used_bytes"], 0)
        self.assertTrue(man["lm_head_last_token_sliced"])
        self._verify_rewritten_bundle_in_subproc(
            self.q4_onnx,
            out_dir,
            self.mock_dir / "liblitenpu_ort.so",
            "mock://2?features=15&onchip_kb=64",
            expect_kv_fp16=False,
            min_cos_sim=0.97,
        )

    def test_rewrite_drops_stale_imported_value_info(self) -> None:
        """Rewritten graphs must not retain stale imported intermediate shape metadata.

        Exported KV-cache repeat views can carry `value_info` annotated with a
        fixed `sequence_length` symbol that is wrong on S=1 decode; ORT then
        fails with a buffer-shape mismatch. The rewrite emits fresh metadata
        only for LiteNPU custom-op outputs.
        """
        src_dir = self.work / "src_stale_vi"
        src_onnx = _build_synthetic_onnx_llm(src_dir, mode="q4_opset14")
        m = onnx.load(str(src_onnx), load_external_data=False)
        stale_name = next(
            n.output[0]
            for n in m.graph.node
            if n.output and n.output[0] and n.op_type in ("MatMulNBits", "Add", "Mul")
        )
        m.graph.value_info.append(
            helper.make_tensor_value_info(
                stale_name, TensorProto.FLOAT, ["batch_size", "sequence_length", 128]
            )
        )
        onnx.save_model(m, str(src_onnx))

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
        out_dir = self.work / "bundle_stale_vi_mock"
        rewrite_onnx_llm_bundle(
            src_onnx,
            hw_cfg,
            out_dir,
            prefill_m=32,
            lm_head_dtype="keep",
            enable_wrapper_fusion=False,
            workers=1,
        )
        m_out = onnx.load(str(out_dir / "model.onnx"), load_external_data=False)
        vi_names = [vi.name for vi in m_out.graph.value_info]
        self.assertNotIn(stale_name, vi_names)
        self.assertTrue(vi_names)
        self.assertTrue(all(name.startswith("__lnpu_") for name in vi_names))

    def test_fp16_opset18_dense_rewrite_mock(self) -> None:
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
        out_dir = self.work / "bundle_fp16_mock"
        man = rewrite_onnx_llm_bundle(
            self.fp16_onnx,
            hw_cfg,
            out_dir,
            prefill_m=32,
            lm_head_dtype="w4",
            enable_wrapper_fusion=False,
            workers=2,
        )
        self.assertEqual(man["total_offloaded_projections"], 11)
        self.assertEqual(man["total_fused_islands"], 9)
        self.assertEqual(man["total_cpu_fallback_steps"], 0)
        self.assertTrue(man["lm_head_offloaded"])
        self.assertGreaterEqual(man["pruned_helper_nodes"], 10)
        lm_rec = next(r for r in man["islands"] if r["name"] == "lm_head")
        self.assertEqual(lm_rec["num_shards"], 1)
        self.assertEqual(lm_rec["outputs"][0]["orig_output"], "logits_f16")
        self.assertEqual(lm_rec["outputs"][0]["out_dim"], 256)
        self.assertGreater(lm_rec["outputs"][0]["out_scale"], 0.0)

        m_out = onnx.load(str(out_dir / "model.onnx"), load_external_data=False)
        op_types = [n.op_type for n in m_out.graph.node]
        self.assertEqual(op_types.count("LiteNPUSubgraph"), 9)
        self.assertNotIn("MatMulNBits", op_types)  # LM head is now a pure-HW NPU island
        self.assertEqual([o.name for o in m_out.graph.output if o.name == "logits"], ["logits"])
        rmax_nodes = [n for n in m_out.graph.node if n.op_type == "ReduceMax"]
        init_names = {t.name for t in m_out.graph.initializer}
        self.assertTrue(rmax_nodes)
        self.assertTrue(all(len(n.input) == 2 and n.input[1] in init_names for n in rmax_nodes))
        npu_lm = [n for n in m_out.graph.node if n.op_type == "LiteNPUSubgraph" and n.name == "lm_head"]
        self.assertEqual(len(npu_lm), 1)
        self.assertEqual(list(npu_lm[0].output), ["__lnpu_lm_head_yu_0"])

        self._verify_rewritten_bundle_in_subproc(
            self.fp16_onnx,
            out_dir,
            self.mock_dir / "liblitenpu_ort.so",
            "mock://2?features=15&onchip_kb=64",
            expect_kv_fp16=True,
            min_cos_sim=0.95,
        )

        # Also verify FP16 + lm_head="w4" under default wrapper_fusion=True + onchip_io_staging="force_m1".
        out_def_dir = self.work / "bundle_fp16_default_mock"
        man_def = rewrite_onnx_llm_bundle(
            self.fp16_onnx, hw_cfg, out_def_dir, prefill_m=32, lm_head_dtype="w4", workers=2
        )
        self.assertTrue(man_def["wrapper_fusion_enabled"])
        self.assertEqual(man_def["onchip_io_staging"], "force_m1")
        self.assertGreater(man_def["onchip_staged_m1_pkg_count"], 0)
        self._verify_rewritten_bundle_in_subproc(
            self.fp16_onnx,
            out_def_dir,
            self.mock_dir / "liblitenpu_ort.so",
            "mock://2?features=15&onchip_kb=64",
            expect_kv_fp16=True,
            min_cos_sim=0.95,
        )

    def test_cast_bias_sibling_cast_lm_head_and_genai_cfg_preserve_mock(self) -> None:
        """Regression test for Defects #4 (Cast LM head), #5 (Cast-wrapped sibling bias), #6 (genai_config IO)."""
        src_dir = self.work / "src_cast_edge"
        src_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(2028)
        d_model, d_ffn, vocab = 128, 256, 256
        n_heads, n_kv, head_dim = 4, 2, 32

        cfg = {
            "model_type": "qwen2",
            "hidden_size": d_model,
            "intermediate_size": d_ffn,
            "num_hidden_layers": 1,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv,
            "head_dim": head_dim,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": 1024,
            "tie_word_embeddings": False,
            "bos_token_id": 1,
            "eos_token_id": [2],
        }
        (src_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        nodes: list[onnx.NodeProto] = []
        inits: list[onnx.TensorProto] = []
        inputs = [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch_size", "sequence_length"]),
            helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch_size", "total_sequence_length"]),
            helper.make_tensor_value_info("past_key_values.0.key", TensorProto.FLOAT, ["batch_size", n_kv, "past_sequence_length", head_dim]),
            helper.make_tensor_value_info("past_key_values.0.value", TensorProto.FLOAT, ["batch_size", n_kv, "past_sequence_length", head_dim]),
        ]
        outputs = [
            helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch_size", "sequence_length", vocab]),
            helper.make_tensor_value_info("present.0.key", TensorProto.FLOAT, ["batch_size", n_kv, "total_sequence_length", head_dim]),
            helper.make_tensor_value_info("present.0.value", TensorProto.FLOAT, ["batch_size", n_kv, "total_sequence_length", head_dim]),
        ]

        inits.append(numpy_helper.from_array(rng.normal(0.0, 0.25, size=(vocab, d_model)).astype(np.float32), "embed_w"))
        inits.append(numpy_helper.from_array(np.array([0, 0, n_kv, head_dim], dtype=np.int64), "shape_kv4"))
        nodes.append(helper.make_node("Gather", ["embed_w", "input_ids"], ["h0"], axis=0))

        # Dummy KV pass-through so KV outputs exist with valid shapes
        bp_k, sc_k = _quantize_w4_sym_zp8(rng.normal(0.0, 0.1, size=(n_kv * head_dim, d_model)).astype(np.float32), 32)
        inits.extend([numpy_helper.from_array(bp_k, "wk_B"), numpy_helper.from_array(sc_k, "wk_S")])
        nodes.append(
            helper.make_node("MatMulNBits", ["h0", "wk_B", "wk_S"], ["k_lin"], domain="com.microsoft", K=d_model, N=n_kv * head_dim, bits=4, block_size=32)
        )
        nodes.append(helper.make_node("Reshape", ["k_lin", "shape_kv4"], ["k4"]))
        nodes.append(helper.make_node("Transpose", ["k4"], ["kh"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Concat", ["past_key_values.0.key", "kh"], ["present.0.key"], axis=2))
        nodes.append(helper.make_node("Concat", ["past_key_values.0.value", "kh"], ["present.0.value"], axis=2))

        # Fused sibling pair sharing `h0`:
        #   1) `gate_nbits` emitted first (no bias)
        #   2) Cast(FP16 bias -> FLOAT) emitted BETWEEN siblings (after `grp[0].node_idx`)!
        #   3) `up_nbits` emitted second consuming the Cast-produced bias!
        bp_g, sc_g = _quantize_w4_sym_zp8(rng.normal(0.0, 0.1, size=(d_ffn, d_model)).astype(np.float32), 32)
        bp_u, sc_u = _quantize_w4_sym_zp8(rng.normal(0.0, 0.1, size=(d_ffn, d_model)).astype(np.float32), 32)
        b_up_f16 = rng.normal(0.0, 0.2, size=(d_ffn,)).astype(np.float16)
        inits.extend([
            numpy_helper.from_array(bp_g, "wg_B"),
            numpy_helper.from_array(sc_g, "wg_S"),
            numpy_helper.from_array(bp_u, "wu_B"),
            numpy_helper.from_array(sc_u, "wu_S"),
            numpy_helper.from_array(b_up_f16, "bu_f16"),
        ])
        nodes.append(
            helper.make_node("MatMulNBits", ["h0", "wg_B", "wg_S"], ["g_out"], name="gate_nbits", domain="com.microsoft", K=d_model, N=d_ffn, bits=4, block_size=32)
        )
        nodes.append(helper.make_node("Cast", ["bu_f16"], ["bu_f32"], to=TensorProto.FLOAT))
        nodes.append(
            helper.make_node("MatMulNBits", ["h0", "wu_B", "wu_S", "", "", "bu_f32"], ["u_out"], name="up_nbits", domain="com.microsoft", K=d_model, N=d_ffn, bits=4, block_size=32)
        )
        nodes.append(helper.make_node("Mul", ["g_out", "u_out"], ["sw_out"]))

        bp_d, sc_d = _quantize_w4_sym_zp8(rng.normal(0.0, 0.1, size=(d_model, d_ffn)).astype(np.float32), 32)
        inits.extend([numpy_helper.from_array(bp_d, "wd_B"), numpy_helper.from_array(sc_d, "wd_S")])
        nodes.append(
            helper.make_node("MatMulNBits", ["sw_out", "wd_B", "wd_S"], ["h1"], name="dn_nbits", domain="com.microsoft", K=d_ffn, N=d_model, bits=4, block_size=32)
        )

        # Defect #4: Dense LM head with FP16 weight -> Cast(to=FLOAT) -> MatMul(FP32 hidden, w_f32).
        inits.append(numpy_helper.from_array(rng.normal(0.0, 0.1, size=(d_model, vocab)).astype(np.float16), "lm_w_f16"))
        nodes.append(helper.make_node("Cast", ["lm_w_f16"], ["lm_w_f32"], to=TensorProto.FLOAT))
        nodes.append(helper.make_node("MatMul", ["h1", "lm_w_f32"], ["logits"], name="lm_head_cast"))

        # Keep attention_mask referenced in graph.
        inits.append(numpy_helper.from_array(np.array(0.0, dtype=np.float32), "zero_f32"))
        nodes.append(helper.make_node("Cast", ["attention_mask"], ["am_f"], to=TensorProto.FLOAT))
        nodes.append(helper.make_node("Mul", ["am_f", "zero_f32"], ["am_z"]))

        edge_onnx = src_dir / "model_edge.onnx"
        onnx.save_model(
            helper.make_model(
                helper.make_graph(nodes, "edge_cases", inputs, outputs, initializer=inits),
                opset_imports=[helper.make_opsetid("", 14), helper.make_opsetid("com.microsoft", 1)],
                ir_version=7,
            ),
            str(edge_onnx),
        )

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
        out_dir = self.work / "bundle_cast_edge_mock"
        man = rewrite_onnx_llm_bundle(
            edge_onnx, hw_cfg, out_dir, prefill_m=32, lm_head_dtype="w4", workers=1
        )
        # k_lin + gate + up share `h0` -> fused into 1 island; dn is 2nd island; dense LM head is 3rd.
        self.assertEqual(man["total_offloaded_projections"], 5)
        self.assertEqual(man["total_fused_islands"], 3)
        self.assertEqual(man["total_cpu_fallback_steps"], 0)
        self.assertTrue(man["lm_head_offloaded"])
        lm_rec = next(r for r in man["islands"] if r["name"] == "lm_head")
        self.assertEqual(lm_rec["outputs"][0]["orig_output"], "logits")
        self.assertEqual(lm_rec["outputs"][0]["out_dim"], vocab)
        self.assertGreater(lm_rec["outputs"][0]["out_scale"], 0.0)

        # Verify the Cast-wrapped dense LM head weight was offloaded to a pure-HW NPU island
        # and the Cast-wrapped sibling bias was materialized as FP32 and fused into island_000.
        m_out = onnx.load(str(out_dir / "model.onnx"), load_external_data=False)
        self.assertNotIn("MatMulNBits", [n.op_type for n in m_out.graph.node])
        self.assertEqual([n.op_type for n in m_out.graph.node].count("LiteNPUSubgraph"), 3)
        npu_lm = [n for n in m_out.graph.node if n.op_type == "LiteNPUSubgraph" and n.name == "lm_head"]
        self.assertEqual(len(npu_lm), 1)
        self.assertTrue(man["wrapper_fusion_enabled"])
        isl0 = next(n for n in m_out.graph.node if n.op_type == "LiteNPUSubgraph" and n.name == "island_000")
        isl0_attrs = {a.name: a for a in isl0.attribute}
        self.assertIn("wrapper_out_bias_2_tensor", isl0_attrs)
        self.assertEqual(isl0_attrs["wrapper_out_bias_2_tensor"].t.data_type, TensorProto.FLOAT)

        # End-to-end ORT load + 0-ULP parity + cosine check proves topological & dtype validity.
        self._verify_rewritten_bundle_in_subproc(
            edge_onnx,
            out_dir,
            self.mock_dir / "liblitenpu_ort.so",
            "mock://2?features=15&onchip_kb=64",
            expect_kv_fp16=False,
            min_cos_sim=0.95,
        )

        # Defect #6: Verify build_genai_config_dict preserves existing custom inputs/outputs & clamps context_length.
        existing = {
            "model": {
                "context_length": 4096,
                "decoder": {
                    "inputs": {
                        "input_ids": "input_ids",
                        "attention_mask": "attention_mask",
                        "position_ids": "position_ids",
                        "custom_extra": "extra_in",
                    },
                    "outputs": {
                        "logits": "logits",
                        "custom_hidden": "hidden_out",
                    },
                },
            }
        }
        merged = build_genai_config_dict(
            out_dir / "model.onnx",
            man["llm_config"],
            existing_genai_cfg=existing,
            max_seq_len=512,
        )
        self.assertEqual(merged["model"]["context_length"], 512)
        self.assertEqual(merged["model"]["decoder"]["inputs"]["custom_extra"], "extra_in")
        self.assertEqual(merged["model"]["decoder"]["inputs"]["position_ids"], "position_ids")
        self.assertEqual(merged["model"]["decoder"]["outputs"]["custom_hidden"], "hidden_out")

    def test_q4_opset14_rewrite_live_hw(self) -> None:
        hw_uri, hw_path, plugin_so = resolve_live_hw_ort_env(self)
        hw_cfg = load_hw_config_from_dir(hw_path)
        out_dir = self.work / "bundle_q4_live"
        man = rewrite_onnx_llm_bundle(
            self.q4_onnx, hw_cfg, out_dir, prefill_m=32, lm_head_dtype="keep", workers=2
        )
        self.assertEqual(man["total_cpu_fallback_steps"], 0)
        self._verify_rewritten_bundle_in_subproc(
            self.q4_onnx,
            out_dir,
            plugin_so,
            hw_uri,
            expect_kv_fp16=False,
            min_cos_sim=0.97,
        )

    def _make_tiny_tp2_policy(self) -> Path:
        return write_tp2_test_policy(self.work / "test_tp2_policy.json")

    def _run_sharded_tp2_parity_check(
        self, hw_cfg: HardwareConfig, plugin_so: Path, uri: str, tag: str, *, is_live_hw: bool
    ) -> None:
        pol_file = self._make_tiny_tp2_policy()
        ser_dir = self.work / f"bundle_q4_ser_{tag}"
        tp2_dir = self.work / f"bundle_q4_tp2_{tag}"
        man_ser = rewrite_onnx_llm_bundle(
            self.q4_onnx,
            hw_cfg,
            ser_dir,
            prefill_m=32,
            lm_head_dtype="keep",
            workers=2,
            parallel_profile="serial",
            num_cores=1,
            policy_path=pol_file,
        )
        man_tp2 = rewrite_onnx_llm_bundle(
            self.q4_onnx,
            hw_cfg,
            tp2_dir,
            prefill_m=32,
            lm_head_dtype="keep",
            workers=2,
            parallel_profile="llm_decoder",
            num_cores=2,
            policy_path=pol_file,
        )
        self.assertEqual(man_ser["sharded_islands"], 0)
        self.assertEqual(man_tp2["sharded_islands"], 8)
        self.assertEqual(man_tp2["total_cpu_fallback_steps"], 0)
        # Verify 1.0x VRAM residency across shards (within tile-alignment overhead <= 5%).
        self.assertLessEqual(
            man_tp2["estimated_vram_1x_bytes"],
            int(man_ser["estimated_vram_1x_bytes"] * 1.05),
        )
        # Verify sibling gate_up islands use 100% zero-copy OUT_MAP_WHOLE (map_mode == 0).
        sibling_islands = [r for r in man_tp2["islands"] if len(r["outputs"]) == 2]
        self.assertEqual(len(sibling_islands), 2)
        for rec in sibling_islands:
            self.assertEqual(rec["num_shards"], 2)
            for s_rec in rec["shards"]:
                self.assertEqual(len(s_rec["out_bindings"]), 1)
                self.assertEqual(s_rec["out_bindings"][0]["map_mode"], 0)

        worker = (
            "import os, sys, numpy as np, onnxruntime as ort\n"
            "from pathlib import Path\n"
            "from litenpu.software.llm.common.quant_compile import verify_bundle_hw_parity\n"
            "from test.harness.llm_fixtures import query_device_telemetry\n"
            "ser_d, tp2_d, plug, uri, is_live = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], (sys.argv[5] == '1')\n"
            "lib_so = plug.parent / 'liblitenpu.so'\n"
            "parity = verify_bundle_hw_parity(tp2_d, plug, None, uri, max_layers_check=2, seq_lens=(1, 35))\n"
            "assert parity['verdict'] == 'PASS (0-ULP)', parity\n"
            "def mk_sess(bdir):\n"
            "    os.environ['LITENPU_DEVICE_URI'] = uri\n"
            "    os.environ['LITENPU_ORT_PKG_DIR'] = str(bdir / 'pkgs')\n"
            "    so = ort.SessionOptions()\n"
            "    so.register_custom_ops_library(str(plug))\n"
            "    return ort.InferenceSession(str(bdir / 'model.onnx'), sess_options=so, providers=['CPUExecutionProvider'])\n"
            "s_ser = mk_sess(ser_d)\n"
            "prompt = np.arange(5, 40, dtype=np.int64).reshape(1, 35)\n"
            "past0 = {inp.name: np.zeros((1, 2, 0, 32), dtype=np.float32) for inp in s_ser.get_inputs() if 'past' in inp.name}\n"
            "kv_names = list(past0.keys())\n"
            "o_ser = s_ser.run(None, {'input_ids': prompt, 'attention_mask': np.ones((1, 35), dtype=np.int64), **past0})\n"
            "ser_dec_logits = []\n"
            "past_s = {kv_names[i]: o_ser[1 + i] for i in range(len(kv_names))}\n"
            "nxt = int(np.argmax(o_ser[0][0, -1]))\n"
            "for step in range(3):\n"
            "    od = s_ser.run(None, {'input_ids': np.array([[nxt]], dtype=np.int64), 'attention_mask': np.ones((1, 36 + step), dtype=np.int64), **past_s})\n"
            "    ser_dec_logits.append(od[0])\n"
            "    past_s = {kv_names[i]: od[1 + i] for i in range(len(kv_names))}\n"
            "    nxt = int(np.argmax(od[0][0, -1]))\n"
            "del s_ser\n"
            "s_tp2 = mk_sess(tp2_d)\n"
            "o_tp2 = s_tp2.run(None, {'input_ids': prompt, 'attention_mask': np.ones((1, 35), dtype=np.int64), **past0})\n"
            "for a, b in zip(o_ser, o_tp2):\n"
            "    np.testing.assert_array_equal(a, b)\n"
            "past_t = {kv_names[i]: o_tp2[1 + i] for i in range(len(kv_names))}\n"
            "nxt = int(np.argmax(o_tp2[0][0, -1]))\n"
            "t0 = query_device_telemetry(lib_so, uri) if is_live else None\n"
            "for step in range(3):\n"
            "    od = s_tp2.run(None, {'input_ids': np.array([[nxt]], dtype=np.int64), 'attention_mask': np.ones((1, 36 + step), dtype=np.int64), **past_t})\n"
            "    np.testing.assert_array_equal(od[0], ser_dec_logits[step])\n"
            "    past_t = {kv_names[i]: od[1 + i] for i in range(len(kv_names))}\n"
            "    nxt = int(np.argmax(od[0][0, -1]))\n"
            "t1 = query_device_telemetry(lib_so, uri) if is_live else None\n"
            "if t0 and t1:\n"
            "    d = [t1['per_core_completed'][c] - t0['per_core_completed'][c] for c in range(t1['num_cores'])]\n"
            "    assert t1['failed_jobs'] == t0['failed_jobs'], (t0, t1)\n"
            "    assert t1['num_cores'] >= 2 and all(v > 0 for v in d), f'expected balanced dual-core decode: {d}'\n"
            "print('SHARDED_TP2_PARITY_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(ser_dir), str(tp2_dir), str(plugin_so), uri, "1" if is_live_hw else "0"],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"sharded TP2 parity ({tag}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("SHARDED_TP2_PARITY_OK", proc.stdout)

    def test_sharded_tp2_bit_exact_parity_mock(self) -> None:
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
        self._run_sharded_tp2_parity_check(
            hw_cfg,
            self.mock_dir / "liblitenpu_ort.so",
            "mock://2?features=15&onchip_kb=64",
            "mock",
            is_live_hw=False,
        )

    def test_sharded_tp2_bit_exact_parity_live_hw(self) -> None:
        hw_uri, hw_path, plugin_so = resolve_live_hw_ort_env(self)
        hw_cfg = load_hw_config_from_dir(hw_path)
        self._run_sharded_tp2_parity_check(hw_cfg, plugin_so, hw_uri, "live", is_live_hw=True)


class TestPostRewriteCastFolding(unittest.TestCase):
    """WP SW1.3: Post-rewrite deterministic safe redundant `Cast` elimination."""

    def test_fold_identity_cast_and_type_propagation(self) -> None:
        rng = np.random.default_rng(1301)
        b_f32 = rng.normal(0.0, 0.2, size=(16,)).astype(np.float32)
        rms_w = rng.uniform(0.8, 1.2, size=(16,)).astype(np.float16)

        # Standard-op graph verifiable in onnx.checker + ORT:
        #   FP32 Add -> Cast(FLOAT->FLOAT) -> Relu
        #   FP16 LayerNormalization -> Cast(FLOAT16->FLOAT16) -> Mul
        nodes = [
            helper.make_node("Add", ["x_f32", "b_f32"], ["a0"]),
            helper.make_node("Cast", ["a0"], ["a0_id"], to=TensorProto.FLOAT),
            helper.make_node("Relu", ["a0_id"], ["y_f32"]),
            helper.make_node(
                "LayerNormalization",
                ["x_f16", "rms_w"],
                ["n0"],
                axis=-1,
                epsilon=1e-5,
            ),
            helper.make_node("Cast", ["n0"], ["n0_id"], to=TensorProto.FLOAT16),
            helper.make_node("Mul", ["n0_id", "rms_w"], ["y_f16"]),
        ]
        g = helper.make_graph(
            nodes,
            "sw13_identity_cast",
            [
                helper.make_tensor_value_info("x_f32", TensorProto.FLOAT, [1, 4, 16]),
                helper.make_tensor_value_info("x_f16", TensorProto.FLOAT16, [1, 4, 16]),
            ],
            [
                helper.make_tensor_value_info("y_f32", TensorProto.FLOAT, [1, 4, 16]),
                helper.make_tensor_value_info("y_f16", TensorProto.FLOAT16, [1, 4, 16]),
            ],
            initializer=[
                numpy_helper.from_array(b_f32, "b_f32"),
                numpy_helper.from_array(rms_w, "rms_w"),
            ],
        )
        m_before = helper.make_model(
            g,
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=8,
        )
        m_after = onnx.ModelProto()
        m_after.CopyFrom(m_before)

        stats = _fold_redundant_casts(m_after.graph)
        self.assertEqual(stats, {"total": 2, "identity": 2, "roundtrip": 0, "dedup": 0})
        self.assertEqual(sum(1 for n in m_after.graph.node if n.op_type == "Cast"), 0)
        onnx.checker.check_model(m_after)

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        s_ref = ort.InferenceSession(m_before.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
        s_opt = ort.InferenceSession(m_after.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
        feeds = {
            "x_f32": rng.normal(0.0, 1.0, size=(1, 4, 16)).astype(np.float32),
            "x_f16": rng.normal(0.0, 1.0, size=(1, 4, 16)).astype(np.float16),
        }
        for ref_o, opt_o in zip(s_ref.run(None, feeds), s_opt.run(None, feeds)):
            np.testing.assert_array_equal(ref_o, opt_o)

        # Also verify ORT SimplifiedLayerNormalization propagates FP16 through identity Cast.
        m_sln = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("SimplifiedLayerNormalization", ["x_f16", "rms_w"], ["n0"], axis=-1, epsilon=1e-5),
                    helper.make_node("Cast", ["n0"], ["n0_id"], to=TensorProto.FLOAT16),
                    helper.make_node("Mul", ["n0_id", "rms_w"], ["y_f16"]),
                ],
                "sw13_sln_identity",
                [helper.make_tensor_value_info("x_f16", TensorProto.FLOAT16, [1, 4, 16])],
                [helper.make_tensor_value_info("y_f16", TensorProto.FLOAT16, [1, 4, 16])],
                initializer=[numpy_helper.from_array(rms_w, "rms_w")],
            ),
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
            ir_version=8,
        )
        stats_sln = _fold_redundant_casts(m_sln.graph)
        self.assertEqual(stats_sln, {"total": 1, "identity": 1, "roundtrip": 0, "dedup": 0})
        self.assertEqual([n.op_type for n in m_sln.graph.node], ["SimplifiedLayerNormalization", "Mul"])

    def test_fold_lossless_roundtrip_fp16_and_bf16(self) -> None:
        # 1. FP16 -> FP32 -> FP16 (sole intermediate consumer): folds both Casts & preserves bit-exact values.
        nodes_f16 = [
            helper.make_node("Cast", ["x"], ["x_f32"], to=TensorProto.FLOAT),
            helper.make_node("Cast", ["x_f32"], ["x_back"], to=TensorProto.FLOAT16),
            helper.make_node("Relu", ["x_back"], ["y"]),
        ]
        m_before = helper.make_model(
            helper.make_graph(
                nodes_f16,
                "sw13_rt_fp16",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 8])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 8])],
            ),
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=8,
        )
        m_after = onnx.ModelProto()
        m_after.CopyFrom(m_before)
        stats = _fold_redundant_casts(m_after.graph)
        self.assertEqual(stats, {"total": 2, "identity": 0, "roundtrip": 2, "dedup": 0})
        self.assertEqual([n.op_type for n in m_after.graph.node], ["Relu"])
        self.assertEqual(list(m_after.graph.node[0].input), ["x"])
        onnx.checker.check_model(m_after)

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        s_ref = ort.InferenceSession(m_before.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
        s_opt = ort.InferenceSession(m_after.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
        x_val = np.array([[-0.0, 0.0, 6e-8, -1.5, 0.25, 3.14, 65504.0, -65504.0]], dtype=np.float16)
        r_ref = s_ref.run(None, {"x": x_val})[0]
        r_opt = s_opt.run(None, {"x": x_val})[0]
        np.testing.assert_array_equal(r_ref.view(np.uint16), r_opt.view(np.uint16))

        # 2. BF16 -> FP32 -> BF16: lossless widening round-trip also folds both Casts.
        m_bf16 = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("Cast", ["x"], ["x_f32"], to=TensorProto.FLOAT),
                    helper.make_node("Cast", ["x_f32"], ["x_back"], to=TensorProto.BFLOAT16),
                    helper.make_node("Relu", ["x_back"], ["y"]),
                ],
                "sw13_rt_bf16",
                [helper.make_tensor_value_info("x", TensorProto.BFLOAT16, [1, 8])],
                [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [1, 8])],
            ),
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=8,
        )
        stats_bf16 = _fold_redundant_casts(m_bf16.graph)
        self.assertEqual(stats_bf16, {"total": 2, "identity": 0, "roundtrip": 2, "dedup": 0})
        self.assertEqual([n.op_type for n in m_bf16.graph.node], ["Relu"])
        self.assertEqual(list(m_bf16.graph.node[0].input), ["x"])

        # 3. Multi-consumer intermediate MUST NOT fold round-trip because intermediate is still needed.
        m_multi = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("Cast", ["x"], ["x_f32"], to=TensorProto.FLOAT),
                    helper.make_node("Abs", ["x_f32"], ["y_aux"]),
                    helper.make_node("Cast", ["x_f32"], ["x_back"], to=TensorProto.FLOAT16),
                    helper.make_node("Relu", ["x_back"], ["y"]),
                ],
                "sw13_rt_multi_consumer",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 8])],
                [
                    helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 8]),
                    helper.make_tensor_value_info("y_aux", TensorProto.FLOAT, [1, 8]),
                ],
            ),
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=8,
        )
        stats_multi = _fold_redundant_casts(m_multi.graph)
        self.assertEqual(stats_multi, {"total": 0, "identity": 0, "roundtrip": 0, "dedup": 0})
        self.assertEqual(sum(1 for n in m_multi.graph.node if n.op_type == "Cast"), 2)

    def test_dedup_fanout_duplicate_casts_and_chained_roundtrip(self) -> None:
        # 1. Three sibling Cast(x, to=FLOAT) nodes -> deduplicated to the earliest 1 Cast.
        nodes = [
            helper.make_node("Cast", ["x"], ["c0"], to=TensorProto.FLOAT),
            helper.make_node("Relu", ["c0"], ["r0"]),
            helper.make_node("Cast", ["x"], ["c1"], to=TensorProto.FLOAT),
            helper.make_node("Abs", ["c1"], ["r1"]),
            helper.make_node("Cast", ["x"], ["c2"], to=TensorProto.FLOAT),
            helper.make_node("Sigmoid", ["c2"], ["r2"]),
            helper.make_node("Add", ["r0", "r1"], ["s01"]),
            helper.make_node("Add", ["s01", "r2"], ["y"]),
        ]
        m_before = helper.make_model(
            helper.make_graph(
                nodes,
                "sw13_fanout_dedup",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 16])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16])],
            ),
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=8,
        )
        m_after = onnx.ModelProto()
        m_after.CopyFrom(m_before)
        stats = _fold_redundant_casts(m_after.graph)
        self.assertEqual(stats, {"total": 2, "identity": 0, "roundtrip": 0, "dedup": 2})
        cast_nodes = [n for n in m_after.graph.node if n.op_type == "Cast"]
        self.assertEqual(len(cast_nodes), 1)
        self.assertEqual(list(cast_nodes[0].output), ["c0"])
        for op in ("Relu", "Abs", "Sigmoid"):
            nd = next(n for n in m_after.graph.node if n.op_type == op)
            self.assertEqual(list(nd.input), ["c0"])
        onnx.checker.check_model(m_after)

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        s_ref = ort.InferenceSession(m_before.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
        s_opt = ort.InferenceSession(m_after.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
        x_val = np.random.default_rng(1302).normal(size=(1, 16)).astype(np.float16)
        np.testing.assert_array_equal(s_ref.run(None, {"x": x_val})[0], s_opt.run(None, {"x": x_val})[0])

        # 2. Chained dedup + lossless round-trip: c1(FP16->FP32) feeds two identical c2/c3(FP32->FP16).
        #    Dedup merges c3 into c2 (dedup=1), exposing sole-consumer c1->c2 which folds (roundtrip=2).
        m_chain = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("Cast", ["x"], ["mid"], to=TensorProto.FLOAT),
                    helper.make_node("Cast", ["mid"], ["b0"], to=TensorProto.FLOAT16),
                    helper.make_node("Cast", ["mid"], ["b1"], to=TensorProto.FLOAT16),
                    helper.make_node("Add", ["b0", "b1"], ["y"]),
                ],
                "sw13_dedup_then_rt",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 8])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 8])],
            ),
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=8,
        )
        stats_c = _fold_redundant_casts(m_chain.graph)
        self.assertEqual(stats_c, {"total": 3, "identity": 0, "roundtrip": 2, "dedup": 1})
        self.assertEqual([n.op_type for n in m_chain.graph.node], ["Add"])
        self.assertEqual(list(m_chain.graph.node[0].input), ["x", "x"])

    def test_negative_lossy_fp32_fp16_fp32_not_folded(self) -> None:
        m_lossy = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("Cast", ["x"], ["x_f16"], to=TensorProto.FLOAT16),
                    helper.make_node("Cast", ["x_f16"], ["x_q32"], to=TensorProto.FLOAT),
                    helper.make_node("Relu", ["x_q32"], ["y_f16_rt"]),
                    helper.make_node("Cast", ["x"], ["x_bf16"], to=TensorProto.BFLOAT16),
                    helper.make_node("Cast", ["x_bf16"], ["x_qb32"], to=TensorProto.FLOAT),
                    helper.make_node("Relu", ["x_qb32"], ["y_bf16_rt"]),
                ],
                "sw13_lossy_negative",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
                [
                    helper.make_tensor_value_info("y_f16_rt", TensorProto.FLOAT, [1, 4]),
                    helper.make_tensor_value_info("y_bf16_rt", TensorProto.FLOAT, [1, 4]),
                ],
            ),
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=8,
        )
        before_bytes = m_lossy.SerializeToString()
        stats = _fold_redundant_casts(m_lossy.graph)
        self.assertEqual(stats, {"total": 0, "identity": 0, "roundtrip": 0, "dedup": 0})
        self.assertEqual(sum(1 for n in m_lossy.graph.node if n.op_type == "Cast"), 4)
        self.assertEqual(m_lossy.SerializeToString(), before_bytes)

        # Verify FP16 quantization rounding is preserved in ORT.
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(m_lossy.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
        x_prec = np.array([[1.0001234, 0.1234567, 1e-7, 2.7182818]], dtype=np.float32)
        y_f16_rt = sess.run(["y_f16_rt"], {"x": x_prec})[0]
        np.testing.assert_array_equal(y_f16_rt, x_prec.astype(np.float16).astype(np.float32))
        self.assertFalse(np.array_equal(y_f16_rt, x_prec))

    def test_graph_output_casts_and_wrapper_fused_litenpu_dtypes_preserved(self) -> None:
        # 1. Identity & round-trip Casts whose output is a graph output MUST NOT be removed.
        m_out_pin = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("Cast", ["x_f32"], ["out_id"], to=TensorProto.FLOAT),
                    helper.make_node("Cast", ["x_f16"], ["rt_mid"], to=TensorProto.FLOAT),
                    helper.make_node("Cast", ["rt_mid"], ["out_rt"], to=TensorProto.FLOAT16),
                    # Fan-out where first is graph output and second is non-output: 2nd dedups onto 1st.
                    helper.make_node("Cast", ["x_f16"], ["out_fan0"], to=TensorProto.FLOAT),
                    helper.make_node("Cast", ["x_f16"], ["fan1_dup"], to=TensorProto.FLOAT),
                    helper.make_node("Relu", ["fan1_dup"], ["out_fan_use"]),
                ],
                "sw13_graph_out_preserve",
                [
                    helper.make_tensor_value_info("x_f32", TensorProto.FLOAT, [1, 4]),
                    helper.make_tensor_value_info("x_f16", TensorProto.FLOAT16, [1, 4]),
                ],
                [
                    helper.make_tensor_value_info("out_id", TensorProto.FLOAT, [1, 4]),
                    helper.make_tensor_value_info("out_rt", TensorProto.FLOAT16, [1, 4]),
                    helper.make_tensor_value_info("out_fan0", TensorProto.FLOAT, [1, 4]),
                    helper.make_tensor_value_info("out_fan_use", TensorProto.FLOAT, [1, 4]),
                ],
            ),
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=8,
        )
        # Note: `rt_mid` and `out_fan0` are both `Cast(x_f16, to=FLOAT)` so `out_fan0` is kept
        # (pinned graph output) and `fan1_dup` deduplicates onto `rt_mid` (earliest topological Cast).
        stats = _fold_redundant_casts(m_out_pin.graph)
        self.assertEqual(stats["identity"], 0)
        self.assertEqual(stats["roundtrip"], 0)
        self.assertEqual(stats["dedup"], 1)
        out_producers = {o: n.op_type for n in m_out_pin.graph.node for o in n.output if o}
        self.assertEqual(out_producers["out_id"], "Cast")
        self.assertEqual(out_producers["out_rt"], "Cast")
        self.assertEqual(out_producers["out_fan0"], "Cast")
        self.assertEqual(out_producers["out_fan_use"], "Relu")
        onnx.checker.check_model(m_out_pin)

        # 2. Wrapper-fused LiteNPUSubgraph outputting FP16 vs unfused outputting FP32.
        m_npu = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        LITENPU_CUSTOM_OP_NAME,
                        ["x_f16"],
                        ["npu_f16"],
                        name="fused_isl",
                        domain=LITENPU_CUSTOM_OP_DOMAIN,
                        wrapper_fusion_version=1,
                        wrapper_out_cast=int(TensorProto.FLOAT16),
                    ),
                    # Identity FP16 -> FP16 MUST fold; FP16 -> FP32 MUST NOT fold.
                    helper.make_node("Cast", ["npu_f16"], ["npu_f16_id"], to=TensorProto.FLOAT16),
                    helper.make_node("Relu", ["npu_f16_id"], ["y_f16"]),
                    helper.make_node("Cast", ["npu_f16"], ["npu_to_f32"], to=TensorProto.FLOAT),
                    helper.make_node("Relu", ["npu_to_f32"], ["y_f32"]),
                    helper.make_node(
                        LITENPU_CUSTOM_OP_NAME,
                        ["y_f32"],
                        ["npu_raw_f32"],
                        name="unfused_isl",
                        domain=LITENPU_CUSTOM_OP_DOMAIN,
                    ),
                    # Unfused LiteNPUSubgraph outputs FP32 -> identity Cast(FLOAT) folds!
                    helper.make_node("Cast", ["npu_raw_f32"], ["npu_raw_id"], to=TensorProto.FLOAT),
                    helper.make_node("Abs", ["npu_raw_id"], ["y_abs"]),
                ],
                "sw13_litenpu_dtypes",
                [helper.make_tensor_value_info("x_f16", TensorProto.FLOAT16, [1, 4, 16])],
                [
                    helper.make_tensor_value_info("y_f16", TensorProto.FLOAT16, [1, 4, 16]),
                    helper.make_tensor_value_info("y_abs", TensorProto.FLOAT, [1, 4, 16]),
                ],
            ),
            opset_imports=[
                helper.make_opsetid("", 17),
                helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1),
            ],
            ir_version=8,
        )
        stats_npu = _fold_redundant_casts(m_npu.graph)
        self.assertEqual(stats_npu, {"total": 2, "identity": 2, "roundtrip": 0, "dedup": 0})
        rem_casts = [n for n in m_npu.graph.node if n.op_type == "Cast"]
        self.assertEqual(len(rem_casts), 1)
        self.assertEqual(list(rem_casts[0].output), ["npu_to_f32"])


class TestLmHeadLastTokenSlice(unittest.TestCase):
    """WP SW2.1: Prefill last-token hidden-state `Slice` before retained host `lm_head`."""

    @staticmethod
    def _build_lm_head_model(
        *,
        with_final_norm: bool,
        norm_op: str = "SimplifiedLayerNormalization",
        multi_consumer_norm: bool = False,
        cast_before_lm: bool = False,
        with_num_logits_to_keep: bool = False,
        internal_logits_consumer: bool = False,
        hidden: int = 32,
        vocab: int = 64,
    ) -> onnx.ModelProto:
        rng = np.random.default_rng(2101)
        w_lm = rng.normal(0.0, 0.15, size=(hidden, vocab)).astype(np.float16 if cast_before_lm else np.float32)
        rms_w = rng.uniform(0.8, 1.2, size=(hidden,)).astype(np.float32)

        nodes: list[onnx.NodeProto] = []
        inits: list[onnx.TensorProto] = [numpy_helper.from_array(w_lm, "lm_w")]
        inputs = [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch_size", "sequence_length", hidden]),
        ]
        outputs: list[onnx.ValueInfoProto] = []

        cur = "x"
        if with_final_norm:
            inits.append(numpy_helper.from_array(rms_w, "final_rms_w"))
            nodes.append(
                helper.make_node(
                    norm_op,
                    [cur, "final_rms_w"],
                    ["h_norm"],
                    name="final_norm",
                    axis=-1,
                    epsilon=1e-6,
                )
            )
            cur = "h_norm"
            if multi_consumer_norm:
                nodes.append(helper.make_node("Abs", ["h_norm"], ["aux_norm_abs"]))
                outputs.append(
                    helper.make_tensor_value_info(
                        "aux_norm_abs", TensorProto.FLOAT, ["batch_size", "sequence_length", hidden]
                    )
                )

        if with_num_logits_to_keep:
            inputs.append(helper.make_tensor_value_info("num_logits_to_keep", TensorProto.INT64, []))
            inits.extend([
                numpy_helper.from_array(np.array([0], dtype=np.int64), "unsq_ax0"),
                numpy_helper.from_array(np.array([9223372036854775807], dtype=np.int64), "slice_end"),
                numpy_helper.from_array(np.array([1], dtype=np.int64), "slice_ax1"),
            ])
            nodes.append(helper.make_node("Neg", ["num_logits_to_keep"], ["nkeep_neg"]))
            nodes.append(helper.make_node("Unsqueeze", ["nkeep_neg", "unsq_ax0"], ["nkeep_starts"]))
            nodes.append(helper.make_node("Slice", [cur, "nkeep_starts", "slice_end", "slice_ax1"], ["h_nkeep"]))
            cur = "h_nkeep"

        if cast_before_lm:
            nodes.append(helper.make_node("Cast", [cur], ["h_f16"], name="pre_lm_cast", to=TensorProto.FLOAT16))
            nodes.append(helper.make_node("MatMul", ["h_f16", "lm_w"], ["logits_f16"], name="lm_head_mm"))
            nodes.append(helper.make_node("Cast", ["logits_f16"], ["logits"], name="post_lm_cast", to=TensorProto.FLOAT))
        else:
            nodes.append(helper.make_node("MatMul", [cur, "lm_w"], ["logits"], name="lm_head_mm"))

        seq_dim: str | int = "num_logits_to_keep" if with_num_logits_to_keep else "sequence_length"
        outputs.insert(
            0,
            helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch_size", seq_dim, vocab]),
        )
        if internal_logits_consumer:
            nodes.append(helper.make_node("ArgMax", ["logits"], ["top_tok"], axis=-1, keepdims=0))
            outputs.append(
                helper.make_tensor_value_info("top_tok", TensorProto.INT64, ["batch_size", seq_dim])
            )

        graph = helper.make_graph(nodes, "sw21_lm_head_test", inputs, outputs, initializer=inits)
        return helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
            ir_version=8,
        )

    def _assert_ort_exact_parity(
        self,
        m_unsliced: onnx.ModelProto,
        m_sliced: onnx.ModelProto,
        *,
        hidden: int = 32,
        vocab: int = 64,
        has_aux: bool = False,
        check_standard_onnx: bool = True,
    ) -> None:
        logits_vi = next(o for o in m_sliced.graph.output if o.name == "logits")
        self.assertEqual(logits_vi.type.tensor_type.shape.dim[1].dim_value, 1)
        if check_standard_onnx:
            onnx.checker.check_model(m_sliced)
            m_inf = shape_inference.infer_shapes(m_sliced, strict_mode=True)
            inf_vi = next(o for o in m_inf.graph.output if o.name == "logits")
            self.assertEqual(inf_vi.type.tensor_type.shape.dim[1].dim_value, 1)

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        s_ref = ort.InferenceSession(m_unsliced.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
        s_sl = ort.InferenceSession(m_sliced.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])

        for seq_len in (1, 16, 32):
            x = np.random.default_rng(2100 + seq_len).normal(0.0, 0.5, size=(1, seq_len, hidden)).astype(np.float32)
            o_ref = s_ref.run(None, {"x": x})
            o_sl = s_sl.run(None, {"x": x})
            self.assertEqual(o_ref[0].shape, (1, seq_len, vocab))
            self.assertEqual(o_sl[0].shape, (1, 1, vocab))
            max_abs_diff = float(np.max(np.abs(o_sl[0][0, -1, :] - o_ref[0][0, -1, :])))
            self.assertEqual(max_abs_diff, 0.0, f"S={seq_len} max_abs_diff={max_abs_diff}")
            if has_aux:
                self.assertEqual(o_sl[1].shape, (1, seq_len, hidden))
                np.testing.assert_array_equal(o_sl[1], o_ref[1])

    def test_slice_without_final_norm_ort_exact_parity(self) -> None:
        m_ref = self._build_lm_head_model(with_final_norm=False)
        m_sl = onnx.ModelProto()
        m_sl.CopyFrom(m_ref)

        sliced, note = _slice_lm_head_last_token(m_sl)
        self.assertTrue(sliced, note)
        self.assertIn("lm_head", note)
        init_map = {t.name: numpy_helper.to_array(t) for t in m_sl.graph.initializer}
        np.testing.assert_array_equal(init_map["__lnpu_lm_slice_starts"], np.array([-1], dtype=np.int64))
        np.testing.assert_array_equal(
            init_map["__lnpu_lm_slice_ends"], np.array([9223372036854775807], dtype=np.int64)
        )
        np.testing.assert_array_equal(init_map["__lnpu_lm_slice_axes"], np.array([1], dtype=np.int64))
        self.assertEqual([n.op_type for n in m_sl.graph.node], ["Slice", "MatMul"])
        self._assert_ort_exact_parity(m_ref, m_sl)

        # Idempotence: second invocation skips cleanly without mutating the graph.
        after_first = m_sl.SerializeToString()
        sliced2, note2 = _slice_lm_head_last_token(m_sl)
        self.assertFalse(sliced2)
        self.assertIn("existing sequence-axis Slice", note2)
        self.assertEqual(m_sl.SerializeToString(), after_first)

    def test_slice_hoisted_before_sole_consumer_final_rmsnorm_and_multi_consumer_guard(self) -> None:
        # 1. Sole-consumer final SimplifiedLayerNormalization + Cast -> Slice hoists BEFORE final norm!
        m_ref = self._build_lm_head_model(
            with_final_norm=True, norm_op="SimplifiedLayerNormalization", cast_before_lm=True
        )
        m_sl = onnx.ModelProto()
        m_sl.CopyFrom(m_ref)
        sliced, note = _slice_lm_head_last_token(m_sl)
        self.assertTrue(sliced, note)
        self.assertIn("SimplifiedLayerNormalization", note)
        self.assertEqual(
            [n.op_type for n in m_sl.graph.node],
            ["Slice", "SimplifiedLayerNormalization", "Cast", "MatMul", "Cast"],
        )
        self.assertEqual(list(m_sl.graph.node[1].input)[0], "__lnpu_lm_slice_out")
        self._assert_ort_exact_parity(m_ref, m_sl, check_standard_onnx=False)

        # 1b. Standard opset-17 LayerNormalization -> passes strict onnx.checker + infer_shapes + ORT 0.0 diff.
        m_ln_ref = self._build_lm_head_model(
            with_final_norm=True, norm_op="LayerNormalization", cast_before_lm=True
        )
        m_ln_sl = onnx.ModelProto()
        m_ln_sl.CopyFrom(m_ln_ref)
        sliced_ln, note_ln = _slice_lm_head_last_token(m_ln_sl)
        self.assertTrue(sliced_ln, note_ln)
        self.assertIn("LayerNormalization", note_ln)
        self.assertEqual(
            [n.op_type for n in m_ln_sl.graph.node],
            ["Slice", "LayerNormalization", "Cast", "MatMul", "Cast"],
        )
        self._assert_ort_exact_parity(m_ln_ref, m_ln_sl, check_standard_onnx=True)

        # 2. Multi-consumer final RMSNorm -> Slice MUST stay AFTER final norm (directly before lm_head).
        m_mc_ref = self._build_lm_head_model(
            with_final_norm=True, norm_op="SimplifiedLayerNormalization", multi_consumer_norm=True
        )
        m_mc_sl = onnx.ModelProto()
        m_mc_sl.CopyFrom(m_mc_ref)
        sliced_mc, note_mc = _slice_lm_head_last_token(m_mc_sl)
        self.assertTrue(sliced_mc, note_mc)
        self.assertIn("directly before lm_head", note_mc)
        self.assertEqual(
            [n.op_type for n in m_mc_sl.graph.node],
            ["SimplifiedLayerNormalization", "Abs", "Slice", "MatMul"],
        )
        self.assertEqual(list(m_mc_sl.graph.node[0].input)[0], "x")
        self.assertEqual(list(m_mc_sl.graph.node[2].input)[0], "h_norm")
        self.assertEqual(list(m_mc_sl.graph.node[3].input)[0], "__lnpu_lm_slice_out")
        self._assert_ort_exact_parity(m_mc_ref, m_mc_sl, has_aux=True, check_standard_onnx=False)

    def test_slice_skips_num_logits_to_keep_and_internal_logits_consumer_and_handles_embed_gather(self) -> None:
        # 1. Existing num_logits_to_keep -> skip cleanly (no mutation, no error).
        m_nkeep = self._build_lm_head_model(with_final_norm=True, with_num_logits_to_keep=True)
        before_nkeep = m_nkeep.SerializeToString()
        sliced, note = _slice_lm_head_last_token(m_nkeep)
        self.assertFalse(sliced)
        self.assertIn("num_logits_to_keep", note)
        self.assertEqual(m_nkeep.SerializeToString(), before_nkeep)

        # 2. `logits` consumed by an internal node -> skip cleanly.
        m_int = self._build_lm_head_model(with_final_norm=False, internal_logits_consumer=True)
        before_int = m_int.SerializeToString()
        sliced_i, note_i = _slice_lm_head_last_token(m_int)
        self.assertFalse(sliced_i)
        self.assertIn("consumed by internal", note_i)
        self.assertEqual(m_int.SerializeToString(), before_int)

        # 3. Token embedding Gather(axis=0) before lm_head is NOT a sequence-axis slice -> slices cleanly!
        rng = np.random.default_rng(2102)
        m_emb = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("Gather", ["embed_w", "input_ids"], ["h0"], axis=0),
                    helper.make_node("MatMul", ["h0", "lm_w"], ["logits"]),
                ],
                "sw21_embed_gather",
                [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["B", "S"])],
                [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", "S", 64])],
                initializer=[
                    numpy_helper.from_array(rng.normal(0.0, 0.2, size=(64, 32)).astype(np.float32), "embed_w"),
                    numpy_helper.from_array(rng.normal(0.0, 0.2, size=(32, 64)).astype(np.float32), "lm_w"),
                ],
            ),
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=8,
        )
        sliced_e, note_e = _slice_lm_head_last_token(m_emb)
        self.assertTrue(sliced_e, note_e)
        self.assertEqual([n.op_type for n in m_emb.graph.node], ["Gather", "Slice", "MatMul"])

        # 4. Sequence-axis Gather(axis=1) before lm_head IS an existing sequence slice -> skip cleanly!
        m_seq_g = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("Gather", ["x", "last_idx"], ["h_last"], axis=1),
                    helper.make_node("MatMul", ["h_last", "lm_w"], ["logits"]),
                ],
                "sw21_seq_gather",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", "S", 32])],
                [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", 1, 64])],
                initializer=[
                    numpy_helper.from_array(np.array([-1], dtype=np.int64), "last_idx"),
                    numpy_helper.from_array(rng.normal(0.0, 0.2, size=(32, 64)).astype(np.float32), "lm_w"),
                ],
            ),
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=8,
        )
        sliced_g, note_g = _slice_lm_head_last_token(m_seq_g)
        self.assertFalse(sliced_g)
        self.assertIn("Gather", note_g)

    def test_rewrite_bundle_cli_manifest_and_e2e_sw13_sw21_mock(self) -> None:
        if shutil.which("gcc") is None or shutil.which("make") is None:
            self.skipTest("gcc/make unavailable")

        # 1. CLI flag defaults, compatibility aliases & opt-out flags.
        args_def = _parse_args(["--from-onnx", "m.onnx", "--hw-dir", "hw"])
        self.assertTrue(args_def.slice_lm_head_last_token)
        self.assertTrue(args_def.enable_wrapper_fusion)
        self.assertEqual(args_def.onchip_io_staging, "force_m1")
        self.assertEqual(args_def.internal_tile_blocked, "auto")
        args_a = _parse_args(["--from-onnx", "m.onnx", "--hw-dir", "hw", "--slice-lm-head-last-token"])
        self.assertTrue(args_a.slice_lm_head_last_token)
        args_b = _parse_args(["--from-onnx", "m.onnx", "--hw-dir", "hw", "--lm-head-last-token"])
        self.assertTrue(args_b.slice_lm_head_last_token)
        args_off = _parse_args([
            "--from-onnx", "m.onnx",
            "--hw-dir", "hw",
            "--no-slice-lm-head-last-token",
            "--no-wrapper-fusion",
            "--onchip-io-staging", "off",
            "--internal-tile-blocked", "off",
        ])
        self.assertFalse(args_off.slice_lm_head_last_token)
        self.assertFalse(args_off.enable_wrapper_fusion)
        self.assertEqual(args_off.onchip_io_staging, "off")
        self.assertEqual(args_off.internal_tile_blocked, "off")

        work = Path(get_build_dir()) / "test_onnx_llm_rewriter" / "sw13_sw21"
        work.mkdir(parents=True, exist_ok=True)
        fp16_onnx = _build_synthetic_onnx_llm(work / "src_fp16", mode="fp16_opset18")
        mock_dir = ensure_mock_ort_plugin_build()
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

        # 2. Rewrite FP16 dense LLM with lm_head_dtype="keep": unsliced vs sliced.
        out_unsliced = work / "bundle_fp16_unsliced"
        out_sliced = work / "bundle_fp16_sliced"
        shutil.rmtree(out_unsliced, ignore_errors=True)
        shutil.rmtree(out_sliced, ignore_errors=True)
        man_un = rewrite_onnx_llm_bundle(
            fp16_onnx,
            hw_cfg,
            out_unsliced,
            prefill_m=32,
            lm_head_dtype="keep",
            slice_lm_head_last_token=False,
            workers=1,
            max_calib_prompts=1,
            max_calib_tokens=4,
            parallel_profile="serial",
        )
        man_sl = rewrite_onnx_llm_bundle(
            fp16_onnx,
            hw_cfg,
            out_sliced,
            prefill_m=32,
            lm_head_dtype="keep",
            slice_lm_head_last_token=True,
            workers=1,
            max_calib_prompts=1,
            max_calib_tokens=4,
            parallel_profile="serial",
        )
        self.assertFalse(man_un["lm_head_last_token_sliced"])
        self.assertNotIn("lm_head_last_token_slice_note", man_un)
        self.assertTrue(man_sl["lm_head_last_token_sliced"])
        self.assertIn("lm_head", man_sl["lm_head_last_token_slice_note"])
        self.assertIsInstance(man_sl["folded_cast_nodes"], int)
        self.assertEqual(
            set(man_sl["folded_cast_breakdown"].keys()),
            {"identity", "roundtrip", "dedup"},
        )

        # 3. Verify ORT E2E exact 0.0 max abs diff on S=1, S=16, S=32 between unsliced and sliced bundles!
        worker = (
            "import os, sys, numpy as np, onnxruntime as ort\n"
            "from pathlib import Path\n"
            "b_un, b_sl, plug = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])\n"
            "def mk_sess(bdir):\n"
            "    os.environ['LITENPU_DEVICE_URI'] = 'mock://1?features=15&onchip_kb=64'\n"
            "    os.environ['LITENPU_ORT_PKG_DIR'] = str(bdir / 'pkgs')\n"
            "    so = ort.SessionOptions()\n"
            "    so.register_custom_ops_library(str(plug))\n"
            "    return ort.InferenceSession(str(bdir / 'model.onnx'), sess_options=so, providers=['CPUExecutionProvider'])\n"
            "s_un = mk_sess(b_un)\n"
            "s_sl = mk_sess(b_sl)\n"
            "past0 = {inp.name: np.zeros((1, 2, 0, 32), dtype=np.float16) for inp in s_un.get_inputs() if 'past' in inp.name}\n"
            "for seq_len in (1, 16, 32):\n"
            "    ids = np.arange(3, 3 + seq_len, dtype=np.int64).reshape(1, seq_len)\n"
            "    feeds = {'input_ids': ids, 'attention_mask': np.ones((1, seq_len), dtype=np.int64), **past0}\n"
            "    o_un = s_un.run(None, feeds)\n"
            "    o_sl = s_sl.run(None, feeds)\n"
            "    assert o_un[0].shape == (1, seq_len, 256), o_un[0].shape\n"
            "    assert o_sl[0].shape == (1, 1, 256), o_sl[0].shape\n"
            "    diff = float(np.max(np.abs(o_sl[0][0, -1, :] - o_un[0][0, -1, :])))\n"
            "    assert diff == 0.0, f'S={seq_len} diff={diff}'\n"
            "    for k_un, k_sl in zip(o_un[1:], o_sl[1:]):\n"
            "        np.testing.assert_array_equal(k_un, k_sl)\n"
            "print('SW21_E2E_EXACT_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(out_unsliced), str(out_sliced), str(mock_dir / "liblitenpu_ort.so")],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"SW2.1 E2E parity failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("SW21_E2E_EXACT_OK", proc.stdout)

        # 4. Inject redundant identity + lossless roundtrip + fanout Casts into source ONNX and verify manifest counts.
        src_red_dir = work / "src_fp16_redundant_casts"
        src_red_onnx = _build_synthetic_onnx_llm(src_red_dir, mode="fp16_opset18")
        m_red = onnx.load(str(src_red_onnx), load_external_data=False)
        # Insert redundant Casts right after `h_0` (FP16 embedding output):
        #   - Identity Cast(FP16 -> FP16)
        #   - Lossless roundtrip Cast(FP16 -> FP32) -> Cast(FP32 -> FP16)
        #   - Duplicate fan-out Cast(h_0, to=FLOAT) x 2 (feeding dummy dead-free consumers or fused chain)
        h0_idx = next(i for i, n in enumerate(m_red.graph.node) if n.output and n.output[0] == "h_0")
        extra_nodes = [
            helper.make_node("Cast", ["h_0"], ["h_0_id"], to=TensorProto.FLOAT16),
            helper.make_node("Cast", ["h_0_id"], ["h_0_w32"], to=TensorProto.FLOAT),
            helper.make_node("Cast", ["h_0_w32"], ["h_0_rt16"], to=TensorProto.FLOAT16),
        ]
        # Rewire all original consumers of `h_0` to consume `h_0_rt16`.
        for nd in m_red.graph.node[h0_idx + 1 :]:
            for i_idx, inp in enumerate(nd.input):
                if inp == "h_0":
                    nd.input[i_idx] = "h_0_rt16"
        all_nodes = list(m_red.graph.node[: h0_idx + 1]) + extra_nodes + list(m_red.graph.node[h0_idx + 1 :])
        m_red.graph.ClearField("node")
        m_red.graph.node.extend(all_nodes)
        onnx.save_model(m_red, str(src_red_onnx), save_as_external_data=False)

        out_red = work / "bundle_fp16_redundant_casts"
        shutil.rmtree(out_red, ignore_errors=True)
        man_red = rewrite_onnx_llm_bundle(
            src_red_onnx,
            hw_cfg,
            out_red,
            prefill_m=16,
            lm_head_dtype="keep",
            workers=1,
            max_calib_prompts=1,
            max_calib_tokens=4,
            parallel_profile="serial",
        )
        self.assertGreaterEqual(man_red["folded_cast_nodes"], 3)
        self.assertGreaterEqual(man_red["folded_cast_breakdown"]["identity"], 1)
        self.assertGreaterEqual(man_red["folded_cast_breakdown"]["roundtrip"], 2)


if __name__ == "__main__":
    unittest.main()
