#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 4A tests for pure-HW NPU LM-head offload (`lm_head_dtype="w4"`).

Covers:
  * Existing `com.microsoft::MatMulNBits` LM head: `keep` leaves the host node
    untouched; `w4` offloads it into a dedicated `lm_head` W4A8 NPU island
    reusing its prepacked weights (zero requantization), calibration tap
    output scale, graph rewrite + initializer pruning, host execution, and
    0-ULP `GoldenTileEmulator` parity.
  * Dense FP16 LM head (`MatMul` + weight `Cast`/`Transpose` helpers):
    `w4` quantizes and compiles it to a pure-HW NPU island (no host
    `MatMulNBits` left behind).
  * Qwen3.5-style FP16 `inputs_embeds` + host `Slice(num_logits_to_keep)`
    topology: `lm_head` island after the Slice preserves `logits` FP16 shape
    `[batch_size, num_logits_to_keep, vocab]`.
  * Sharded single-projection LM head (tile-N aligned `OUT_MAP_SLICE_AXIS`
    output bindings + `{M=1, M=prefill_m}` packages, 0-ULP parity).
  * v6 plan-limit math for Qwen3.5 `N=248320` at `tile_n=32`: per-step
    `LP_MAX_TEMPLATE_BYTES` (64 KiB) and uint16 `out_c` require 8 shards
    (`31040` channels / `970` templates / `3880` relocs per shard); auto-min
    sharding is enforced at compile time, and `tile_n=16` (needs 16 shards >
    `LITENPU_ORT_MAX_SHARDS=8`) fails deterministically.
  * SafeTensors exporter `lm_head_dtype="w4"` compiles the same NPU LM-head
    island and records `lm_head_island` in the manifest for parity checks.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.adapters.parallel_policy import (
    MAX_PARALLEL_SHARDS_HARD_LIMIT,
    OUT_MAP_SLICE_AXIS,
    resolve_parallel_profile,
)
from litenpu.common import HardwareConfig, HWFeature, get_build_dir, get_tool_env
from litenpu.demo.app_common.llm.export_llm_litenpu import export_llm_bundle
from litenpu.demo.app_common.llm.llm_common import (
    compile_planned_w4_islands_batch,
    make_llm_policy_signal_model,
    verify_bundle_hw_parity,
    _w4_island_min_shards,
)
from litenpu.demo.app_common.llm.rewrite_onnx_llm_litenpu import (
    _scan_linear_candidates,
    rewrite_onnx_llm_bundle,
)
from test.harness.llm_fixtures import (
    build_synthetic_onnx_llm,
    ensure_mock_ort_plugin_build,
    write_tp2_test_policy,
)


_HOST_SESSION_WORKER = r"""
import os, sys, numpy as np, onnxruntime as ort
from pathlib import Path
orig_p, bdir, plug, uri, is_fp16 = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], (sys.argv[5] == '1')
orig = ort.InferenceSession(str(orig_p), providers=['CPUExecutionProvider'])
os.environ['LITENPU_DEVICE_URI'] = uri
os.environ['LITENPU_ORT_PKG_DIR'] = str(bdir / 'pkgs')
so = ort.SessionOptions()
so.register_custom_ops_library(str(plug))
npu = ort.InferenceSession(str(bdir / 'model.onnx'), sess_options=so, providers=['CPUExecutionProvider'])
prompt = np.arange(5, 13, dtype=np.int64).reshape(1, 8)
kv_dt = np.float16 if is_fp16 else np.float32
def mk_feeds(sess):
    feeds = {}
    for inp in sess.get_inputs():
        if inp.name == 'input_ids':
            feeds[inp.name] = prompt
        elif inp.name == 'attention_mask':
            feeds[inp.name] = np.ones((1, 8), dtype=np.int64)
        elif 'past' in inp.name:
            feeds[inp.name] = np.zeros((1, 2, 0, 32), dtype=kv_dt)
        else:
            raise RuntimeError(f'unexpected input {inp.name}')
    return feeds
o_orig = orig.run(None, mk_feeds(orig))
o_npu = npu.run(None, mk_feeds(npu))
a = o_orig[0][0, -1].astype(np.float32)
b = o_npu[0][0, -1].astype(np.float32)
assert b.shape == (256,) and np.isfinite(b).all(), b.shape
cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
assert cos >= 0.90, f'cosine={cos}'
print(f'LM_HEAD_HOST_OK cos={cos:.4f}')
"""


_QWEN35_SESSION_WORKER = r"""
import os, sys, numpy as np, onnxruntime as ort
from pathlib import Path
bdir, plug, uri = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
os.environ['LITENPU_DEVICE_URI'] = uri
os.environ['LITENPU_ORT_PKG_DIR'] = str(bdir / 'pkgs')
so = ort.SessionOptions()
so.register_custom_ops_library(str(plug))
sess = ort.InferenceSession(str(bdir / 'model.onnx'), sess_options=so, providers=['CPUExecutionProvider'])
rng = np.random.default_rng(11)
feeds = {
    'inputs_embeds': rng.normal(0.0, 0.1, size=(1, 4, 32)).astype(np.float32),
    'attention_mask': np.ones((1, 4), dtype=np.int64),
    'position_ids': np.repeat(np.arange(4, dtype=np.int64).reshape(1, 1, 4), 3, axis=0),
    'num_logits_to_keep': np.asarray(1, dtype=np.int64),
    'past_conv.0': np.zeros((1, 8, 3), dtype=np.float16),
    'past_recurrent.0': np.zeros((1, 1, 4, 4), dtype=np.float16),
    'past_key_values.0.key': np.zeros((1, 1, 0, 16), dtype=np.float16),
    'past_key_values.0.value': np.zeros((1, 1, 0, 16), dtype=np.float16),
}
outs = sess.run(None, feeds)
names = [o.name for o in sess.get_outputs()]
logits = outs[names.index('logits')]
assert logits.shape == (1, 1, 256), logits.shape
assert logits.dtype == np.float16
assert np.isfinite(logits.astype(np.float32)).all()
print('QWEN35_W4_HOST_OK')
"""


class TestLlmLmHeadOffload(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("gcc") is None or shutil.which("make") is None:
            raise unittest.SkipTest("gcc/make unavailable")
        cls.work = Path(get_build_dir()) / "test_llm_lm_head_offload"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.q4_onnx = build_synthetic_onnx_llm(cls.work / "src_q4", mode="q4_opset14")
        cls.fp16_onnx = build_synthetic_onnx_llm(cls.work / "src_fp16", mode="fp16_opset18")
        cls.mock_dir = ensure_mock_ort_plugin_build()
        cls.plugin_so = cls.mock_dir / "liblitenpu_ort.so"
        cls.uri = "mock://2?features=15&onchip_kb=64"
        cls.hw_cfg = HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            onchip_arena_bytes=65536,
            features=HWFeature.FULL,
        )

    def _rewrite(
        self,
        src: Path,
        out_name: str,
        *,
        lm_head_dtype: str,
        **kwargs,
    ):
        out_dir = self.work / out_name
        shutil.rmtree(out_dir, ignore_errors=True)
        return out_dir, rewrite_onnx_llm_bundle(
            src,
            self.hw_cfg,
            out_dir,
            prefill_m=kwargs.pop("prefill_m", 32),
            lm_head_dtype=lm_head_dtype,
            workers=kwargs.pop("workers", 1),
            max_calib_prompts=kwargs.pop("max_calib_prompts", 2),
            max_calib_tokens=kwargs.pop("max_calib_tokens", 4),
            **kwargs,
        )

    def _run_worker(self, code: str, *args: str) -> str:
        proc = subprocess.run(
            [sys.executable, "-c", code, *args],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"worker failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        return proc.stdout

    def test_parity_island_selection_includes_lm_head_not_duplicated(self) -> None:
        from litenpu.demo.app_common.llm.llm_common import _select_manifest_island_records

        decoder = [
            {"name": f"island_{i:03d}", "outputs": [{"orig_output": f"o{i}"}]}
            for i in range(12)
        ]
        lm_head = {"name": "lm_head", "outputs": [{"orig_output": "logits"}]}
        manifest = {"islands": decoder + [lm_head]}
        selected = _select_manifest_island_records(manifest, max_layers_check=2)
        self.assertEqual(
            [r["name"] for r in selected],
            [f"island_{i:03d}" for i in range(8)] + ["lm_head"],
        )
        selected_no_head = _select_manifest_island_records(
            manifest, max_layers_check=2, include_lm_head=False
        )
        self.assertEqual(
            [r["name"] for r in selected_no_head],
            [f"island_{i:03d}" for i in range(8)],
        )
        # Already inside the decoder-prefix window -> never duplicated.
        small = {"islands": decoder[:4] + [lm_head]}
        selected_small = _select_manifest_island_records(small, max_layers_check=2)
        self.assertEqual(
            [r["name"] for r in selected_small],
            [f"island_{i:03d}" for i in range(4)] + ["lm_head"],
        )
        # Fallback recognition by LM-head output name when the island name differs.
        alt_head = {"name": "logits_head", "outputs": [{"orig_output": "logits"}]}
        selected_alt = _select_manifest_island_records(
            {"islands": decoder[:5] + [alt_head]}, max_layers_check=1
        )
        self.assertEqual(
            [r["name"] for r in selected_alt],
            [f"island_{i:03d}" for i in range(4)] + ["logits_head"],
        )

    def test_q4_existing_matmulnbits_lm_head_keep_and_w4_offload(self) -> None:
        # Discovery sees the existing MatMulNBits LM head separately from decoder candidates.
        model = onnx.load(str(self.q4_onnx), load_external_data=False)
        dec_cands, lm_head_cands = _scan_linear_candidates(
            model.graph,
            {t.name: t for t in model.graph.initializer},
            self.q4_onnx.parent,
        )
        self.assertEqual(len(dec_cands), 10)
        self.assertEqual(len(lm_head_cands), 1)
        self.assertTrue(lm_head_cands[0].is_nbits)
        self.assertEqual(lm_head_cands[0].n_dim, 256)
        self.assertEqual(lm_head_cands[0].y_out, "logits")

        # `keep` preserves the original host MatMulNBits node/weights untouched.
        keep_dir, man_keep = self._rewrite(self.q4_onnx, "bundle_q4_keep", lm_head_dtype="keep")
        self.assertFalse(man_keep["lm_head_offloaded"])
        self.assertEqual(man_keep["total_offloaded_projections"], 10)
        self.assertEqual(man_keep["total_fused_islands"], 8)
        self.assertNotIn("lm_head", [r["name"] for r in man_keep["islands"]])
        m_keep = onnx.load(str(keep_dir / "model.onnx"), load_external_data=False)
        host_mm = [n for n in m_keep.graph.node if n.op_type == "MatMulNBits"]
        self.assertEqual(len(host_mm), 1)
        self.assertEqual(list(host_mm[0].output), ["logits"])
        keep_inits = {t.name for t in m_keep.graph.initializer}
        self.assertTrue({"lm_B", "lm_S", "lm_Z"}.issubset(keep_inits))

        # `w4` offloads the existing packed LM head into a dedicated pure-HW island.
        # Unfused / unstaged structural inspection (explicit opt-out).
        w4_dir, man_w4 = self._rewrite(
            self.q4_onnx,
            "bundle_q4_w4",
            lm_head_dtype="w4",
            enable_wrapper_fusion=False,
            onchip_io_staging="off",
        )
        self.assertTrue(man_w4["lm_head_offloaded"])
        self.assertEqual(man_w4["onchip_io_staging"], "off")
        self.assertEqual(man_w4["onchip_staged_pkg_count"], 0)
        self.assertEqual(man_w4["max_onchip_arena_used_bytes"], 0)
        self.assertEqual(man_w4["total_offloaded_projections"], 11)
        self.assertEqual(man_w4["total_fused_islands"], 9)
        self.assertEqual(man_w4["total_cpu_fallback_steps"], 0)
        lm_rec = next(r for r in man_w4["islands"] if r["name"] == "lm_head")
        self.assertEqual(lm_rec["num_shards"], 1)
        self.assertEqual(lm_rec["in_dim"], 128)
        self.assertEqual(lm_rec["outputs"][0]["orig_output"], "logits")
        self.assertEqual(lm_rec["outputs"][0]["out_dim"], 256)
        self.assertEqual(lm_rec["outputs"][0]["block_size"], 32)
        self.assertGreater(lm_rec["outputs"][0]["out_scale"], 0.0)
        self.assertEqual(lm_rec["m1_stats"]["steps"], 1)
        self.assertEqual(lm_rec["m1_stats"]["templates"], 16)
        self.assertEqual(lm_rec["m1_stats"]["relocs"], 64)

        m_w4 = onnx.load(str(w4_dir / "model.onnx"), load_external_data=False)
        ops = [n.op_type for n in m_w4.graph.node]
        self.assertEqual(ops.count("LiteNPUSubgraph"), 9)
        self.assertNotIn("MatMulNBits", ops)
        w4_inits = {t.name for t in m_w4.graph.initializer}
        for dead in ("lm_B", "lm_S", "lm_Z"):
            self.assertNotIn(dead, w4_inits)
        npu_lm = [n for n in m_w4.graph.node if n.op_type == "LiteNPUSubgraph" and n.name == "lm_head"]
        self.assertEqual(len(npu_lm), 1)
        self.assertEqual(list(npu_lm[0].input), ["__lnpu_lm_head_u"])
        self.assertEqual(list(npu_lm[0].output), ["__lnpu_lm_head_yu_0"])
        self.assertTrue(any(n.op_type == "Div" and list(n.output) == ["__lnpu_lm_head_u"] for n in m_w4.graph.node))
        logits_vi = next(o for o in m_w4.graph.output if o.name == "logits")
        self.assertEqual(logits_vi.type.tensor_type.elem_type, TensorProto.FLOAT)

        parity = verify_bundle_hw_parity(
            w4_dir, self.plugin_so, None, self.uri, max_layers_check=2, seq_lens=(1, 8)
        )
        self.assertEqual(parity["verdict"], "PASS (0-ULP)", parity)
        self.assertEqual(parity["max_abs_diff"], 0.0)
        # max_layers_check=2 covers all 9 islands (8 decoder + lm_head) at 2 seq lengths.
        self.assertEqual(parity["cases_checked"], 18)

        out = self._run_worker(
            _HOST_SESSION_WORKER,
            str(self.q4_onnx),
            str(w4_dir),
            str(self.plugin_so),
            self.uri,
            "0",
        )
        self.assertIn("LM_HEAD_HOST_OK", out)

        # Default best-performance mode (enable_wrapper_fusion=True, onchip_io_staging="force_m1"):
        # COPY_2D + GEMM staging steps when onchip_arena_bytes > 0 + 0-ULP parity on mock://.
        w4_def_dir, man_w4_def = self._rewrite(
            self.q4_onnx, "bundle_q4_w4_default", lm_head_dtype="w4"
        )
        self.assertTrue(man_w4_def["wrapper_fusion_enabled"])
        self.assertEqual(man_w4_def["onchip_io_staging"], "force_m1")
        self.assertEqual(man_w4_def["internal_tile_blocked"], "auto")
        self.assertGreater(man_w4_def["onchip_staged_m1_pkg_count"], 0)
        self.assertGreater(man_w4_def["onchip_staged_mgt1_pkg_count"], 0)
        self.assertEqual(
            man_w4_def["onchip_staged_pkg_count"],
            man_w4_def["onchip_staged_m1_pkg_count"] + man_w4_def["onchip_staged_mgt1_pkg_count"],
        )
        self.assertGreater(man_w4_def["max_onchip_arena_used_bytes"], 0)
        lm_def = next(r for r in man_w4_def["islands"] if r["name"] == "lm_head")
        self.assertEqual(lm_def["m1_stats"]["steps"], 2)  # COPY_2D + GEMM
        self.assertEqual(lm_def["m1_stats"]["onchip_staging_steps"], 1)
        self.assertEqual(lm_def["m1_stats"]["onchip_staged_tensors"], 1)
        self.assertGreater(lm_def["m1_stats"]["onchip_arena_used_bytes"], 0)

        m_def = onnx.load(str(w4_def_dir / "model.onnx"), load_external_data=False)
        npu_lm_def = next(
            n for n in m_def.graph.node if n.op_type == "LiteNPUSubgraph" and n.name == "lm_head"
        )
        self.assertEqual(list(npu_lm_def.output), ["logits"])
        parity_def = verify_bundle_hw_parity(
            w4_def_dir, self.plugin_so, None, self.uri, max_layers_check=2, seq_lens=(1, 8)
        )
        self.assertEqual(parity_def["verdict"], "PASS (0-ULP)", parity_def)
        self.assertEqual(parity_def["max_abs_diff"], 0.0)
        out_def = self._run_worker(
            _HOST_SESSION_WORKER,
            str(self.q4_onnx),
            str(w4_def_dir),
            str(self.plugin_so),
            self.uri,
            "0",
        )
        self.assertIn("LM_HEAD_HOST_OK", out_def)

        # Graceful 0-staging (no error) when onchip_arena_bytes == 0 with default force_m1.
        hw_no_onchip = HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            onchip_arena_bytes=0,
            features=HWFeature.FULL,
        )
        no_oc_dir = self.work / "bundle_q4_w4_no_onchip"
        shutil.rmtree(no_oc_dir, ignore_errors=True)
        man_no_oc = rewrite_onnx_llm_bundle(
            self.q4_onnx,
            hw_no_onchip,
            no_oc_dir,
            prefill_m=32,
            lm_head_dtype="w4",
            workers=1,
            max_calib_prompts=1,
            max_calib_tokens=4,
        )
        self.assertEqual(man_no_oc["onchip_io_staging"], "force_m1")
        self.assertEqual(man_no_oc["onchip_staged_pkg_count"], 0)
        self.assertEqual(man_no_oc["onchip_staged_m1_pkg_count"], 0)
        self.assertEqual(man_no_oc["onchip_staged_mgt1_pkg_count"], 0)
        self.assertEqual(man_no_oc["max_onchip_arena_used_bytes"], 0)
        lm_no_oc = next(r for r in man_no_oc["islands"] if r["name"] == "lm_head")
        self.assertEqual(lm_no_oc["m1_stats"]["steps"], 1)
        self.assertEqual(lm_no_oc["m1_stats"]["onchip_staging_steps"], 0)

    def test_fp16_dense_lm_head_w4_offloads_to_npu(self) -> None:
        out_dir, man = self._rewrite(self.fp16_onnx, "bundle_fp16_w4", lm_head_dtype="w4")
        self.assertTrue(man["lm_head_offloaded"])
        self.assertEqual(man["total_offloaded_projections"], 11)
        self.assertEqual(man["total_fused_islands"], 9)
        lm_rec = next(r for r in man["islands"] if r["name"] == "lm_head")
        self.assertEqual(lm_rec["outputs"][0]["orig_output"], "logits_f16")
        self.assertEqual(lm_rec["outputs"][0]["out_dim"], 256)
        self.assertGreater(lm_rec["outputs"][0]["out_scale"], 0.0)

        m_out = onnx.load(str(out_dir / "model.onnx"), load_external_data=False)
        op_types = [n.op_type for n in m_out.graph.node]
        self.assertEqual(op_types.count("LiteNPUSubgraph"), 9)
        self.assertNotIn("MatMulNBits", op_types)
        # Dense LM head -> NPU FP32 `__lnpu_lm_head_yu_0` -> Mul alpha -> Cast FP16
        # -> existing host Cast FLOAT -> graph output `logits`.
        self.assertTrue(any(n.op_type == "Cast" for n in m_out.graph.node))

        parity = verify_bundle_hw_parity(
            out_dir, self.plugin_so, None, self.uri, max_layers_check=2, seq_lens=(1, 4)
        )
        self.assertEqual(parity["verdict"], "PASS (0-ULP)", parity)
        self.assertEqual(parity["cases_checked"], 18)

        out = self._run_worker(
            _HOST_SESSION_WORKER,
            str(self.fp16_onnx),
            str(out_dir),
            str(self.plugin_so),
            self.uri,
            "1",
        )
        self.assertIn("LM_HEAD_HOST_OK", out)

    def test_qwen35_slice_lm_head_w4_offloads_after_slice(self) -> None:
        from test.test_llm_qwen35_rewrite import _write_tiny_qwen35_source

        src = _write_tiny_qwen35_source(self.work / "src_qwen35", with_embed=False)
        out_dir, man = self._rewrite(
            src,
            "bundle_qwen35_w4",
            lm_head_dtype="w4",
            prefill_m=16,
            max_calib_prompts=1,
            max_calib_tokens=4,
            enable_wrapper_fusion=False,
            onchip_io_staging="off",
        )
        self.assertTrue(man["lm_head_offloaded"])
        self.assertEqual(man["total_offloaded_projections"], 9)
        self.assertEqual(man["total_fused_islands"], 4)
        self.assertEqual(
            [[o["out_dim"] for o in r["outputs"]] for r in man["islands"]],
            [[64, 32, 16, 16], [32], [64, 16, 16], [256]],
        )
        lm_rec = next(r for r in man["islands"] if r["name"] == "lm_head")
        self.assertEqual(lm_rec["in_dim"], 96)
        self.assertEqual(lm_rec["outputs"][0]["orig_output"], "logits")
        self.assertEqual(lm_rec["outputs"][0]["out_dim"], 256)

        m_out = onnx.load(str(out_dir / "model.onnx"), load_external_data=False)
        op_types = [n.op_type for n in m_out.graph.node]
        self.assertEqual(op_types.count("LiteNPUSubgraph"), 4)
        self.assertNotIn("MatMulNBits", op_types)
        npu_lm = [n for n in m_out.graph.node if n.op_type == "LiteNPUSubgraph" and n.name == "lm_head"]
        self.assertEqual(len(npu_lm), 1)
        # Slice -> per-token unit norm -> LiteNPUSubgraph -> Mul alpha -> Cast FP16 -> logits.
        slice_node = next(n for n in m_out.graph.node if n.op_type == "Slice")
        self.assertEqual(list(slice_node.output), ["x3_last"])
        self.assertEqual(list(npu_lm[0].input), ["__lnpu_lm_head_u"])
        alpha_users = [n for n in m_out.graph.node if n.op_type == "Mul" and "__lnpu_lm_head_yu_0" in n.input]
        self.assertEqual(len(alpha_users), 1)
        logits_vi = next(o for o in m_out.graph.output if o.name == "logits")
        dims = [d.dim_param or d.dim_value for d in logits_vi.type.tensor_type.shape.dim]
        self.assertEqual(dims, ["batch_size", "num_logits_to_keep", 256])
        self.assertEqual(logits_vi.type.tensor_type.elem_type, TensorProto.FLOAT16)
        yu_vi = next(
            (v for v in m_out.graph.value_info if v.name == "__lnpu_lm_head_yu_0"), None
        )
        self.assertIsNotNone(yu_vi)
        yu_dims = [d.dim_param or d.dim_value for d in yu_vi.type.tensor_type.shape.dim]
        self.assertEqual(yu_dims, ["batch_size", "num_logits_to_keep", 256])

        parity = verify_bundle_hw_parity(
            out_dir, self.plugin_so, None, self.uri, max_layers_check=2, seq_lens=(1, 4)
        )
        self.assertEqual(parity["verdict"], "PASS (0-ULP)", parity)
        out = self._run_worker(
            _QWEN35_SESSION_WORKER,
            str(out_dir),
            str(self.plugin_so),
            self.uri,
        )
        self.assertIn("QWEN35_W4_HOST_OK", out)

        # Also verify Qwen3.5 LM head under default wrapper_fusion=True + onchip_io_staging="force_m1".
        out_def_dir, man_def = self._rewrite(
            src,
            "bundle_qwen35_w4_default",
            lm_head_dtype="w4",
            prefill_m=16,
            max_calib_prompts=1,
            max_calib_tokens=4,
        )
        self.assertTrue(man_def["wrapper_fusion_enabled"])
        self.assertEqual(man_def["onchip_io_staging"], "force_m1")
        self.assertGreater(man_def["onchip_staged_m1_pkg_count"], 0)
        m_def = onnx.load(str(out_def_dir / "model.onnx"), load_external_data=False)
        npu_lm_def = next(
            n for n in m_def.graph.node if n.op_type == "LiteNPUSubgraph" and n.name == "lm_head"
        )
        self.assertEqual(list(npu_lm_def.input), ["x3_last"])
        self.assertEqual(list(npu_lm_def.output), ["logits"])
        parity_def = verify_bundle_hw_parity(
            out_def_dir, self.plugin_so, None, self.uri, max_layers_check=2, seq_lens=(1, 4)
        )
        self.assertEqual(parity_def["verdict"], "PASS (0-ULP)", parity_def)
        out_def = self._run_worker(
            _QWEN35_SESSION_WORKER,
            str(out_def_dir),
            str(self.plugin_so),
            self.uri,
        )
        self.assertIn("QWEN35_W4_HOST_OK", out_def)

    def test_sharded_lm_head_slice_output_bindings_and_parity(self) -> None:
        pol_file = write_tp2_test_policy(
            self.work / "tp2_policy.json", min_out_channels=64, min_macs=8192
        )
        out_dir, man = self._rewrite(
            self.q4_onnx,
            "bundle_q4_sharded_w4",
            lm_head_dtype="w4",
            prefill_m=16,
            parallel_profile="llm_decoder",
            num_cores=2,
            policy_path=pol_file,
        )
        self.assertGreaterEqual(man["sharded_islands"], 1)
        lm_rec = next(r for r in man["islands"] if r["name"] == "lm_head")
        self.assertEqual(lm_rec["num_shards"], 2)
        self.assertEqual(lm_rec["m1_pkg"], "")
        self.assertEqual(lm_rec["prefill_pkg"], "")
        shards = lm_rec["shards"]
        self.assertEqual(len(shards), 2)
        self.assertEqual(
            [s["out_bindings"] for s in shards],
            [
                [{
                    "node_out_idx": 0,
                    "map_mode": OUT_MAP_SLICE_AXIS,
                    "axis": -1,
                    "slice_offset": 0,
                    "slice_extent": 128,
                }],
                [{
                    "node_out_idx": 0,
                    "map_mode": OUT_MAP_SLICE_AXIS,
                    "axis": -1,
                    "slice_offset": 128,
                    "slice_extent": 128,
                }],
            ],
        )
        for s_info in shards:
            self.assertTrue((out_dir / "pkgs" / s_info["m1_pkg"]).is_file())
            self.assertTrue((out_dir / "pkgs" / s_info["prefill_pkg"]).is_file())
            self.assertLessEqual(s_info["m1_stats"]["templates"], 1024)

        m_out = onnx.load(str(out_dir / "model.onnx"), load_external_data=False)
        npu_lm = [n for n in m_out.graph.node if n.op_type == "LiteNPUSubgraph" and n.name == "lm_head"]
        self.assertEqual(len(npu_lm), 1)
        attrs = {a.name: helper.get_attribute_value(a) for a in npu_lm[0].attribute}
        self.assertEqual(attrs["num_shards"], 2)
        self.assertEqual(attrs["shard_out_map"], [0, 1, -1, 0, 128, 0, 1, -1, 128, 128])

        parity = verify_bundle_hw_parity(
            out_dir, self.plugin_so, None, self.uri, max_layers_check=2, seq_lens=(1, 4)
        )
        self.assertEqual(parity["verdict"], "PASS (0-ULP)", parity)
        out = self._run_worker(
            _HOST_SESSION_WORKER,
            str(self.q4_onnx),
            str(out_dir),
            str(self.plugin_so),
            self.uri,
            "0",
        )
        self.assertIn("LM_HEAD_HOST_OK", out)

    def test_lm_head_max_shard_wave_fallback_parity(self) -> None:
        # Force 8 shards (plugin hard cap) on a tiny LM head to exercise wave
        # fallback (4 waves of 2 shards on 2-core mock) and 8-slice concat parity.
        pol_file = write_tp2_test_policy(
            self.work / "tp8_policy.json", min_out_channels=64, min_macs=8192
        )
        out_dir, man = self._rewrite(
            self.q4_onnx,
            "bundle_q4_shard8_w4",
            lm_head_dtype="w4",
            prefill_m=16,
            parallel_profile="llm_decoder",
            num_cores=8,
            policy_path=pol_file,
        )
        lm_rec = next(r for r in man["islands"] if r["name"] == "lm_head")
        self.assertEqual(lm_rec["num_shards"], 8)
        self.assertEqual(len(lm_rec["shards"]), 8)
        for s_i, s_info in enumerate(lm_rec["shards"]):
            self.assertEqual(
                s_info["out_bindings"],
                [{
                    "node_out_idx": 0,
                    "map_mode": OUT_MAP_SLICE_AXIS,
                    "axis": -1,
                    "slice_offset": 32 * s_i,
                    "slice_extent": 32,
                }],
            )
        m_out = onnx.load(str(out_dir / "model.onnx"), load_external_data=False)
        npu_lm = [n for n in m_out.graph.node if n.op_type == "LiteNPUSubgraph" and n.name == "lm_head"]
        attrs = {a.name: helper.get_attribute_value(a) for a in npu_lm[0].attribute}
        self.assertEqual(attrs["num_shards"], 8)
        self.assertEqual(len(attrs["shard_out_map"]), 8 * 5)
        parity = verify_bundle_hw_parity(
            out_dir, self.plugin_so, None, self.uri, max_layers_check=2, seq_lens=(1, 4)
        )
        self.assertEqual(parity["verdict"], "PASS (0-ULP)", parity)
        out = self._run_worker(
            _HOST_SESSION_WORKER,
            str(self.q4_onnx),
            str(out_dir),
            str(self.plugin_so),
            self.uri,
            "0",
        )
        self.assertIn("LM_HEAD_HOST_OK", out)

    def test_lm_head_v6_limits_auto_sharding_and_oversize_error(self) -> None:
        # Qwen3.5-like N=248320 at target tile_n=32: per-step template byte cap
        # (64 KiB / 64 B = 1024 tiles) and uint16 out_c require 8 shards.
        qwen_stub = [("o0", np.zeros((8,), dtype=np.uint8), np.zeros((8,), dtype=np.float32), None, 248320, 1024, 32, 0.01)]
        self.assertEqual(_w4_island_min_shards(qwen_stub, tile_n=32), 8)
        self.assertLessEqual(_w4_island_min_shards(qwen_stub, tile_n=32), MAX_PARALLEL_SHARDS_HARD_LIMIT)
        per_shard_n = 248320 // 8
        self.assertEqual(per_shard_n, 31040)
        self.assertLessEqual(per_shard_n, 0xFFFF)
        self.assertEqual(per_shard_n // 32, 970)
        self.assertLessEqual(970, 65536 // 64)
        self.assertLessEqual(970 * 4, 32768)
        # tile_n=16 would need 16 shards (> plugin hard cap 8) -> deterministic error.
        self.assertEqual(_w4_island_min_shards(qwen_stub, tile_n=16), 16)

        hw32 = HardwareConfig(
            tile_m=32,
            tile_n=32,
            tile_k=32,
            simd_k=16,
            lanes_n=16,
            dma_bus_width=256,
            onchip_arena_bytes=131072,
            features=HWFeature.FULL,
        )
        serial_par = resolve_parallel_profile(
            "serial",
            model=make_llm_policy_signal_model(),
            hw_config=hw32,
            num_cores=1,
        )
        hw16 = HardwareConfig(
            tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8,
            dma_bus_width=128, onchip_arena_bytes=65536, features=HWFeature.FULL,
        )
        serial16 = resolve_parallel_profile(
            "serial",
            model=make_llm_policy_signal_model(),
            hw_config=hw16,
            num_cores=1,
        )
        pkgs_bad = self.work / "pkgs_oversize"
        shutil.rmtree(pkgs_bad, ignore_errors=True)
        pkgs_bad.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, r"requires at least 16 tensor shards"):
            compile_planned_w4_islands_batch(
                [("lm_head", "lm_head", 32, qwen_stub)],
                pkgs_dir=pkgs_bad,
                hw_cfg=hw16,
                par_prof=serial16,
                prefill_m=1,
            )

        # Auto-min sharding overrides serial shard_target=1 and splits N=65536
        # (unsharded would exceed uint16 out_c=65536 and per-step 1024-tile cap).
        n_dim = 65536
        projs = [(
            "o0",
            np.zeros((n_dim, 1, 16), dtype=np.uint8),
            np.ones((n_dim,), dtype=np.float32),
            None,
            n_dim,
            32,
            32,
            0.02,
        )]
        self.assertEqual(_w4_island_min_shards(projs, tile_n=32), 2)
        pkgs_dir = self.work / "pkgs_auto_shard"
        shutil.rmtree(pkgs_dir, ignore_errors=True)
        pkgs_dir.mkdir(parents=True)
        compiled = compile_planned_w4_islands_batch(
            [("lm_head", "lm_head", 32, projs)],
            pkgs_dir=pkgs_dir,
            hw_cfg=hw32,
            par_prof=serial_par,
            prefill_m=1,
            onchip_io_staging="off",
        )
        rec = compiled[0]
        self.assertEqual(rec["num_shards"], 2)
        self.assertEqual(rec["m1_stats"]["steps"], 2)
        self.assertEqual(
            [s["out_bindings"][0]["slice_offset"] for s in rec["shards_manifest"]],
            [0, 32768],
        )
        self.assertEqual(
            [s["out_bindings"][0]["slice_extent"] for s in rec["shards_manifest"]],
            [32768, 32768],
        )
        for s_info in rec["shards_manifest"]:
            self.assertEqual(s_info["out_bindings"][0]["map_mode"], OUT_MAP_SLICE_AXIS)
            self.assertEqual(s_info["out_bindings"][0]["axis"], -1)
            stats = s_info["m1_stats"]
            self.assertEqual(stats["templates"], 1024)
            self.assertEqual(stats["relocs"], 4096)
            self.assertTrue((pkgs_dir / s_info["m1_pkg"]).is_file())

    def test_export_dense_lm_head_w4_compiles_npu_island(self) -> None:
        from test.test_llm_export_and_7b_scale import _create_tiny_hf_checkpoint

        hf_dir = self.work / "tiny_hf"
        if not (hf_dir / "model.safetensors").is_file():
            _create_tiny_hf_checkpoint(hf_dir)
        out_dir = self.work / "bundle_export_w4"
        shutil.rmtree(out_dir, ignore_errors=True)
        man = export_llm_bundle(
            hf_dir,
            self.hw_cfg,
            out_dir,
            prefill_m=32,
            lm_head_dtype="w4",
            workers=1,
            repo_id="tiny_export_w4",
        )
        self.assertTrue(man["lm_head_offloaded"])
        self.assertTrue(man["wrapper_fusion_enabled"])
        self.assertEqual(man["onchip_io_staging"], "force_m1")
        self.assertEqual(man["internal_tile_blocked"], "auto")
        self.assertGreater(man["onchip_staged_m1_pkg_count"], 0)
        self.assertEqual(man["total_cpu_fallback_steps"], 0)
        lm_rec = man["lm_head_island"]
        self.assertEqual(lm_rec["name"], "lm_head")
        self.assertEqual(lm_rec["num_shards"], 1)
        self.assertEqual(lm_rec["in_dim"], 128)
        self.assertEqual(lm_rec["outputs"][0]["out_dim"], 256)
        self.assertGreater(lm_rec["outputs"][0]["out_scale"], 0.0)
        self.assertTrue((out_dir / "pkgs" / lm_rec["m1_pkg"]).is_file())
        self.assertTrue((out_dir / "pkgs" / lm_rec["prefill_pkg"]).is_file())

        m_out = onnx.load(str(out_dir / "model.onnx"), load_external_data=False)
        ops = [n.op_type for n in m_out.graph.node]
        self.assertEqual(ops.count("LiteNPUSubgraph"), 9)
        self.assertNotIn("MatMulNBits", ops)
        self.assertTrue(any(n.op_type == "LiteNPUSubgraph" and n.name == "lm_head" for n in m_out.graph.node))

        parity = verify_bundle_hw_parity(
            out_dir, self.plugin_so, None, self.uri, max_layers_check=2, seq_lens=(1, 4)
        )
        self.assertEqual(parity["verdict"], "PASS (0-ULP)", parity)
        self.assertEqual(parity["max_abs_diff"], 0.0)
        # 2 layers x 4 decoder islands + lm_head = 9 islands x 2 seq lengths.
        self.assertEqual(parity["cases_checked"], 18)


if __name__ == "__main__":
    unittest.main()
