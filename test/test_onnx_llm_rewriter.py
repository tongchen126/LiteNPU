#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Tests for off-the-shelf ONNX LLM rewrite & compile (`rewrite_onnx_llm_litenpu.py`).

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
from onnx import TensorProto, helper, numpy_helper

from litenpu.demo.app_common.llm.llm_common import build_genai_config_dict
from litenpu.demo.app_common.llm.rewrite_onnx_llm_litenpu import (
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
            "from litenpu.demo.app_common.llm.llm_common import verify_bundle_hw_parity\n"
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
            src_onnx, hw_cfg, out_dir, prefill_m=32, lm_head_dtype="keep", workers=1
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
            self.fp16_onnx, hw_cfg, out_dir, prefill_m=32, lm_head_dtype="w4", workers=2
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
        # and the Cast-wrapped sibling bias was materialized as an FP32 initializer.
        m_out = onnx.load(str(out_dir / "model.onnx"), load_external_data=False)
        init_by_name = {t.name: t for t in m_out.graph.initializer}
        self.assertNotIn("MatMulNBits", [n.op_type for n in m_out.graph.node])
        self.assertEqual([n.op_type for n in m_out.graph.node].count("LiteNPUSubgraph"), 3)
        npu_lm = [n for n in m_out.graph.node if n.op_type == "LiteNPUSubgraph" and n.name == "lm_head"]
        self.assertEqual(len(npu_lm), 1)
        add_bias_inits = [
            init_by_name[inp]
            for n in m_out.graph.node
            if n.op_type == "Add"
            for inp in n.input
            if inp in init_by_name
        ]
        self.assertGreaterEqual(len(add_bias_inits), 1)
        self.assertTrue(all(t.data_type == TensorProto.FLOAT for t in add_bias_inits))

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
            "from litenpu.demo.app_common.llm.llm_common import verify_bundle_hw_parity\n"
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


if __name__ == "__main__":
    unittest.main()
