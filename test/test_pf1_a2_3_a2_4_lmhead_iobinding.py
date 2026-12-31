#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage PF1 WP A2.3 & A2.4 unit tests.

Covers:
  * A2.3: CLI default preservation (`--lm-head-dtype keep` on `--from-onnx`,
    `fp16` on `--from-hf`) in unified `export_llm.py` (`software/llm/export/`).
  * A2.3: `${LITENPU_BUILD_DIR:-build}/verify/pf1/lm_head_ab_matrix.json`
    Plan §5.4/§7.6 schema validity, zero hardcoded absolute paths, exact
    Qwen3.5-0.8B `-139 MiB` VRAM savings accounting, explicit non-claim of
    cross-backend 0-ULP, platform-segmented recommendations (`x86_64 host PCIe`
    vs `RV32 soft-core Linux`), honest live XCKU5P `BLOCKED` status, and
    DeepSeek 5->6 shard balance marked as optional non-default candidate.
  * A2.4: `OrtModel(..., use_host_iobinding=False)` default preservation,
    0-ULP bit-identical outputs when `use_host_iobinding=True` on real
    `onnxruntime.InferenceSession` (with pre-bound contiguous host input buffer
    reuse + CPU output binding + dynamic shape rebind), 100% preservation of
    `2122e0f` async pipeline and `PF0.3` `CACHE_SCHEMA_VERSION=2` cache keys.
  * A2.4: `chat_llm.py --host-iobinding` default `False`, exact
    default stdout/JSON preservation when OFF, and 0-ULP bit-identical logits
    and KV/fixed states when ON across prefill + multi-step decode on real
    and mocked ORT sessions.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from litenpu.bench import perf_evidence
from litenpu.common import HardwareConfig, get_build_dir
from litenpu.software.inference.onnx import session as ort_session
from litenpu.software.llm.export import (
    cli as export_cli,
    hf_exporter,
    onnx_exporter,
)
from litenpu.software.llm.backend import ort as ort_backend
from litenpu.software.llm.frontend import cli as llm_cli
from test.harness.llm_fixtures import write_minimal_hf_tokenizer


_VOCAB = 256
_HIDDEN = 8


def _write_synthetic_two_input_onnx(path: Path) -> Path:
    """Create a real multi-input, multi-output ONNX model with dynamic batch dim."""
    rng = np.random.default_rng(2026)
    w = rng.normal(0.0, 0.5, size=(8, 6)).astype(np.float32)
    scale = np.array([0.5], dtype=np.float32)

    inputs = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 8]),
        helper.make_tensor_value_info("bias", TensorProto.FLOAT, [1, 6]),
    ]
    outputs = [
        helper.make_tensor_value_info("y_relu", TensorProto.FLOAT, ["B", 6]),
        helper.make_tensor_value_info("y_lin", TensorProto.FLOAT, ["B", 6]),
    ]
    nodes = [
        helper.make_node("MatMul", ["x", "w"], ["mm"], name="mm"),
        helper.make_node("Add", ["mm", "bias"], ["pre"], name="add_bias"),
        helper.make_node("Relu", ["pre"], ["y_relu"], name="relu"),
        helper.make_node("Mul", ["pre", "scale"], ["y_lin"], name="mul_scale"),
    ]
    inits = [
        numpy_helper.from_array(w, "w"),
        numpy_helper.from_array(scale, "scale"),
    ]
    graph = helper.make_graph(nodes, "pf1_a2_4_two_in", inputs, outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.save(model, str(path))
    return path


def _write_synthetic_single_input_onnx(path: Path) -> Path:
    """Create a single-input ONNX model to test OrtModel.run()."""
    w = np.linspace(-1.0, 1.0, 16, dtype=np.float32).reshape(4, 4)
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 4])]
    outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["B", 4])]
    nodes = [
        helper.make_node("MatMul", ["x", "w"], ["z"]),
        helper.make_node("Relu", ["z"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "pf1_a2_4_single_in",
        inputs,
        outputs,
        initializer=[numpy_helper.from_array(w, "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.save(model, str(path))
    return path


def _write_synthetic_hybrid_llm_bundle(bundle_dir: Path) -> Path:
    """Write a minimal pure-CPU stateful KV + fixed-conv hybrid ONNX LLM bundle."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "pkgs").mkdir(parents=True, exist_ok=True)
    write_minimal_hf_tokenizer(bundle_dir, vocab_size=_VOCAB)

    rng = np.random.default_rng(77)
    embed_w = rng.normal(0.0, 0.25, size=(_VOCAB, _HIDDEN)).astype(np.float32)
    lm_w = rng.normal(0.0, 0.2, size=(_HIDDEN, _VOCAB)).astype(np.float32)
    # Bias token 7 slightly higher so decoding stays deterministic and avoids EOS (2).
    lm_w[:, 7] += 1.5
    unsq_axes = np.array([1], dtype=np.int64)
    conv_decay = np.array(0.5, dtype=np.float32)

    nodes = [
        helper.make_node("Gather", ["embed_w", "input_ids"], ["h"], name="embed_gather", axis=0),
        helper.make_node("Unsqueeze", ["h", "unsq_axes"], ["k_new"], name="kv_unsq"),
        helper.make_node(
            "Concat",
            ["past_key_values.0.key", "k_new"],
            ["present.0.key"],
            name="kv_concat_k",
            axis=2,
        ),
        helper.make_node(
            "Concat",
            ["past_key_values.0.value", "k_new"],
            ["present.0.value"],
            name="kv_concat_v",
            axis=2,
        ),
        helper.make_node("Mul", ["past_conv.0", "conv_decay"], ["conv_scaled"], name="conv_mul"),
        helper.make_node(
            "ReduceMean",
            ["h"],
            ["h_mean"],
            name="h_reduce",
            axes=[1],
            keepdims=1,
        ),
        helper.make_node("Add", ["conv_scaled", "h_mean"], ["present_conv.0"], name="conv_add"),
        helper.make_node("Add", ["h", "present_conv.0"], ["h_mixed"], name="mix_state"),
        helper.make_node("MatMul", ["h_mixed", "lm_w"], ["logits"], name="lm_matmul"),
    ]
    inits = [
        numpy_helper.from_array(embed_w, "embed_w"),
        numpy_helper.from_array(lm_w, "lm_w"),
        numpy_helper.from_array(unsq_axes, "unsq_axes"),
        numpy_helper.from_array(conv_decay, "conv_decay"),
    ]
    inputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["B", "S"]),
        helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["B", "T"]),
        helper.make_tensor_value_info("position_ids", TensorProto.INT64, ["B", "S"]),
        helper.make_tensor_value_info("past_key_values.0.key", TensorProto.FLOAT, ["B", 1, "P", _HIDDEN]),
        helper.make_tensor_value_info("past_key_values.0.value", TensorProto.FLOAT, ["B", 1, "P", _HIDDEN]),
        helper.make_tensor_value_info("past_conv.0", TensorProto.FLOAT, [1, 1, _HIDDEN]),
    ]
    outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", "S", _VOCAB]),
        helper.make_tensor_value_info("present.0.key", TensorProto.FLOAT, ["B", 1, "T", _HIDDEN]),
        helper.make_tensor_value_info("present.0.value", TensorProto.FLOAT, ["B", 1, "T", _HIDDEN]),
        helper.make_tensor_value_info("present_conv.0", TensorProto.FLOAT, [1, 1, _HIDDEN]),
    ]
    graph = helper.make_graph(nodes, "tiny_pf1_hybrid_llm", inputs, outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.save(model, str(bundle_dir / "model.onnx"))

    manifest = {
        "architecture": "onnx_llm_rewrite_w4a8",
        "repo_id": "synthetic-pf1-a2-4-llm",
        "parallel_profile": "llm_decoder",
        "target_cores": 2,
        "prefill_m": 32,
        "estimated_vram_1x_bytes": 4 * 1024 * 1024,
        "hw_geometry": {
            "tile_m": 32,
            "tile_n": 32,
            "tile_k": 32,
            "simd_k": 16,
            "lanes_n": 16,
            "dma_bus_width": 256,
            "onchip_arena_bytes": 131072,
            "feature_mask": 15,
        },
        "llm_config": {
            "model_type": "qwen2",
            "hidden_size": _HIDDEN,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": _HIDDEN,
            "vocab_size": _VOCAB,
            "max_position_embeddings": 128,
            "bos_token_id": 1,
            "eos_token_ids": [2],
        },
    }
    (bundle_dir / "llm_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return bundle_dir


class _NoPluginSessionOptions(ort.SessionOptions):
    def register_custom_ops_library(self, _path: str) -> None:
        pass


class TestPf1A23LmHeadMatrixAndDefaults(unittest.TestCase):
    """WP A2.3: CLI default preservation and platform-segmented lm_head A/B matrix."""

    def test_rewrite_and_export_cli_default_lm_head_dtype_is_keep(self) -> None:
        # 1. Unified export_llm CLI raw default is None, resolving to "keep" on
        #    --from-onnx and "fp16" on --from-hf (CPU host, NOT "w4").
        rw_args = export_cli._parse_args(
            ["--from-onnx", "model.onnx", "--hw-dir", "hw_dir"]
        )
        self.assertIsNone(rw_args.lm_head_dtype)
        self.assertEqual(
            onnx_exporter.OnnxRewriteExporter.resolve_lm_head_dtype(rw_args.lm_head_dtype),
            "keep",
        )
        rw_sig = inspect.signature(onnx_exporter.rewrite_onnx_llm_bundle)
        self.assertEqual(rw_sig.parameters["lm_head_dtype"].default, "keep")

        exp_hf_args = export_cli._parse_args(
            ["--from-hf", "hf_dir", "--hw-dir", "hw_dir"]
        )
        self.assertIsNone(exp_hf_args.lm_head_dtype)
        self.assertEqual(
            hf_exporter.HfSafetensorsExporter.resolve_lm_head_dtype(exp_hf_args.lm_head_dtype),
            "fp16",
        )
        exp_sig = inspect.signature(hf_exporter.export_llm_bundle)
        self.assertEqual(exp_sig.parameters["lm_head_dtype"].default, "fp16")

        captured_rw: dict[str, object] = {}

        def _fake_rewrite(**kwargs):
            captured_rw.update(kwargs)
            return {}

        with (
            mock.patch.object(
                export_cli, "load_hw_config_from_dir", return_value=HardwareConfig()
            ),
            mock.patch.object(
                onnx_exporter, "rewrite_onnx_llm_bundle", side_effect=_fake_rewrite
            ),
        ):
            rc = export_cli.main(["--from-onnx", "model.onnx", "--hw-dir", "hw_dir"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured_rw["lm_head_dtype"], "keep")

        captured_exp: dict[str, object] = {}

        def _fake_export(**kwargs):
            captured_exp.update(kwargs)
            return {}

        with (
            mock.patch.object(
                export_cli, "load_hw_config_from_dir", return_value=HardwareConfig()
            ),
            mock.patch.object(
                hf_exporter, "export_llm_bundle", side_effect=_fake_export
            ),
        ):
            rc2 = export_cli.main(["--from-hf", "hf_dir", "--hw-dir", "hw_dir"])
        self.assertEqual(rc2, 0)
        self.assertEqual(captured_exp["lm_head_dtype"], "fp16")

    def test_lm_head_ab_matrix_json_schema_and_honesty(self) -> None:
        matrix_path = Path(get_build_dir()) / "verify" / "pf1" / "lm_head_ab_matrix.json"
        self.assertTrue(
            matrix_path.is_file(),
            f"Missing A2.3 matrix artifact: {matrix_path.name}",
        )
        data = json.loads(matrix_path.read_text(encoding="utf-8"))

        # Plan §5.4 / §7.6 schema + zero hardcoded absolute paths validation.
        issues = perf_evidence.validate_evidence_record(
            data, require_7_6=True, check_paths=True
        )
        self.assertEqual(issues, [], f"Evidence validation issues: {issues}")
        self.assertEqual(perf_evidence.find_absolute_paths_in_obj(data), [])

        self.assertEqual(data["stage"], "pf1")
        self.assertEqual(data["wp"], "A2.3")
        self.assertFalse(data["claims_board_pass"])

        # CLI defaults preserved.
        cli_pol = data["cli_default_policy"]
        self.assertTrue(cli_pol["cli_default_preserved"])
        self.assertEqual(cli_pol["export_llm"]["script"], "software/llm/export_llm.py")
        self.assertIsNone(cli_pol["export_llm"]["cli_raw_default"])
        self.assertEqual(cli_pol["export_llm"]["from_onnx_default"], "keep")
        self.assertEqual(cli_pol["export_llm"]["from_hf_default"], "fp16")

        # Qwen3.5-0.8B exact VRAM savings arithmetic (~ -139 MiB).
        vram = data["anchor_model_vram_analysis"]
        self.assertEqual(vram["vocab_size"], 248320)
        self.assertEqual(vram["hidden_size"], 1024)
        self.assertEqual(vram["block_size"], 32)
        self.assertEqual(vram["w4_num_shards"], 8)
        expected_w = (248320 * 1024) // 2
        expected_hdr = (248320 // 32) * (1024 // 32) * 64
        expected_epi = 248320 * 12
        self.assertEqual(vram["w4_packed_weight_bytes"], expected_w)
        self.assertEqual(vram["w4_group_header_bytes"], expected_hdr)
        self.assertEqual(vram["w4_weight_plus_header_bytes"], expected_w + expected_hdr)
        self.assertEqual(vram["w4_epilogue_table_bytes"], expected_epi)
        self.assertEqual(vram["w4_total_npu_vram_bytes"], expected_w + expected_hdr + expected_epi)
        self.assertEqual(vram["vram_savings_keep_vs_w4_bytes"], -(expected_w + expected_hdr + expected_epi))
        self.assertLessEqual(vram["vram_savings_keep_vs_w4_mib"], -139.0)
        self.assertAlmostEqual(vram["vram_savings_keep_vs_w4_mib"], -139.25, places=2)

        # Explicit non-claim of cross-backend 0-ULP.
        corr = data["correctness_policy"]
        self.assertIs(corr["cross_backend_0_ulp_claimed"], False)
        self.assertIn("perplexity", corr["evaluation_gate"].lower())

        # Platform-segmented recommendations (x86_64 host PCIe vs RV32 soft-core Linux).
        recs = data["platform_recommendations"]
        self.assertIn("x86_64_host_pcie", recs)
        self.assertIn("rv32_softcore_linux", recs)
        self.assertEqual(recs["x86_64_host_pcie"]["recommended_lm_head_dtype"], "keep")
        self.assertEqual(recs["x86_64_host_pcie"]["cli_default"], "keep")
        self.assertEqual(recs["rv32_softcore_linux"]["recommended_lm_head_dtype"], "w4")
        self.assertEqual(recs["rv32_softcore_linux"]["cli_default"], "keep")

        # Honest live XCKU5P board status (BLOCKED pending insmod).
        board = data["live_board_status"]
        self.assertEqual(board["scope"], "board")
        self.assertEqual(board["evidence_status"], "blocked")
        self.assertEqual(board["result"], "BLOCKED")
        self.assertIn("insmod", board["blocked_reason"].lower())

        # Optional DeepSeek lm_head 5->6 shard balance candidate (NOT default).
        ds = data["optional_candidates"]["deepseek_lm_head_shard_balance_5_to_6"]
        self.assertIs(ds["default_enabled"], False)
        self.assertEqual(ds["current_min_shards"], 5)
        self.assertEqual(ds["candidate_balanced_shards"], 6)
        self.assertIn("optional", ds["status"].lower())


class TestPf1A24HostIoBindingSession(unittest.TestCase):
    """WP A2.4: OrtModel default-off HOST CPU IoBinding + async/cache preservation."""

    def setUp(self) -> None:
        base_tmp = Path(get_build_dir()) / "test_tmp"
        base_tmp.mkdir(parents=True, exist_ok=True)
        self._tmpdir_obj = tempfile.TemporaryDirectory(
            prefix="pf1_a2_4_session_", dir=str(base_tmp)
        )
        self.tmpdir = Path(self._tmpdir_obj.name)
        self.two_in_onnx = _write_synthetic_two_input_onnx(self.tmpdir / "two_in.onnx")
        self.single_in_onnx = _write_synthetic_single_input_onnx(self.tmpdir / "single_in.onnx")

    def tearDown(self) -> None:
        self._tmpdir_obj.cleanup()

    def test_ort_model_defaults_and_preserves_async_and_pf03_cache_keys(self) -> None:
        # Default flag is False on both __init__ and from_onnx.
        init_sig = inspect.signature(ort_session.OrtModel.__init__)
        self.assertIs(init_sig.parameters["use_host_iobinding"].default, False)
        from_onnx_sig = inspect.signature(ort_session.OrtModel.from_onnx)
        self.assertIs(from_onnx_sig.parameters["use_host_iobinding"].default, False)

        # Preserve 100% of PF0.3 CACHE_SCHEMA_VERSION=2 cache key fields.
        self.assertEqual(ort_session.CACHE_SCHEMA_VERSION, 2)
        payload = ort_session._cache_key_payload(
            self.single_in_onnx,
            HardwareConfig(),
            "auto_cpu",
            "npu://0",
            parallel_profile="auto",
            num_cores=2,
            hw_dir=self.tmpdir,
        )
        self.assertEqual(
            set(payload.keys()),
            {
                "cache_schema",
                "model_path",
                "model_mtime_ns",
                "model_size",
                "hw_config",
                "fallback_policy",
                "device_uri",
                "parallel_profile",
                "num_cores",
                "hw_dir",
                "output_format",
            },
        )
        self.assertEqual(payload["cache_schema"], 2)

        # Preserve 100% of 2122e0f async classes/methods.
        self.assertIn("OrtAsyncResult", ort_session.__all__)
        for attr in ("wait", "cancel", "_complete", "_native_callback", "_bind_fallback_future"):
            self.assertTrue(hasattr(ort_session.OrtAsyncResult, attr), attr)
        for attr in ("wait", "cancel"):
            self.assertTrue(hasattr(ort_session._FirstOutputOrtAsyncResult, attr), attr)
        for attr in (
            "_prepare_feed",
            "_session_for_run",
            "run_feed",
            "_fallback_run_feed",
            "_ensure_fallback_executor",
            "_is_native_async_unsupported_error",
            "run_feed_async",
            "run_async",
            "close",
        ):
            self.assertTrue(hasattr(ort_session.OrtModel, attr), attr)

        # Explicitly documents HOST CPU IoBinding only (NOT device zero-copy).
        doc = ort_session.OrtModel._run_feed_host_iobinding.__doc__ or ""
        self.assertIn("HOST CPU", doc)
        self.assertIn("Stage 3B", doc)

    def test_ort_model_host_iobinding_zero_ulp_and_buffer_reuse(self) -> None:
        m_legacy = ort_session.OrtModel(self.two_in_onnx, require_custom_ops=False)
        m_iob = ort_session.OrtModel(
            self.two_in_onnx, require_custom_ops=False, use_host_iobinding=True
        )
        try:
            self.assertFalse(m_legacy.use_host_iobinding)
            self.assertTrue(m_iob.use_host_iobinding)

            rng = np.random.default_rng(101)
            x1 = rng.normal(0.0, 1.0, size=(2, 8)).astype(np.float32)
            b1 = rng.normal(0.0, 0.25, size=(1, 6)).astype(np.float32)

            # Call 1 (shape [2, 8]): exact 0-ULP bit-identical outputs.
            ref1 = m_legacy.run_feed({"x": x1, "bias": b1})
            out1 = m_iob.run_feed({"x": x1, "bias": b1})
            self.assertEqual(len(ref1), len(out1))
            for r, o in zip(ref1, out1):
                self.assertEqual(r.dtype, o.dtype)
                self.assertEqual(r.shape, o.shape)
                np.testing.assert_array_equal(r.view(np.uint32), o.view(np.uint32))
            self.assertIsNone(m_legacy._host_iobinding)
            self.assertIsNotNone(m_iob._host_iobinding)
            ptr_x_call1 = m_iob._host_iobinding_inputs["x"].ctypes.data
            ptr_b_call1 = m_iob._host_iobinding_inputs["bias"].ctypes.data

            # Call 2 (same shape [2, 8], non-contiguous slice): reuses exact pre-bound
            # host buffers without re-binding AND produces 0-ULP bit-identical results.
            x2_full = rng.normal(0.0, 1.0, size=(2, 16)).astype(np.float32)
            x2 = x2_full[:, ::2]  # non-contiguous view
            self.assertFalse(x2.flags["C_CONTIGUOUS"])
            b2 = rng.normal(0.0, 0.25, size=(1, 6)).astype(np.float32)

            orig_bind = m_iob._host_iobinding.bind_cpu_input
            with mock.patch.object(
                m_iob._host_iobinding, "bind_cpu_input", wraps=orig_bind
            ) as spy_bind:
                ref2 = m_legacy.run_feed({"x": x2, "bias": b2})
                out2 = m_iob.run_feed({"x": x2, "bias": b2})
                self.assertEqual(spy_bind.call_count, 0)
            self.assertEqual(m_iob._host_iobinding_inputs["x"].ctypes.data, ptr_x_call1)
            self.assertEqual(m_iob._host_iobinding_inputs["bias"].ctypes.data, ptr_b_call1)
            for r, o in zip(ref2, out2):
                np.testing.assert_array_equal(r.view(np.uint32), o.view(np.uint32))
            # Earlier returned output array must not have been overwritten.
            for r, o in zip(ref1, out1):
                np.testing.assert_array_equal(r.view(np.uint32), o.view(np.uint32))

            # Call 3 (dynamic batch shape change [4, 8]): cleanly re-binds and stays 0-ULP.
            x3 = rng.normal(0.0, 1.0, size=(4, 8)).astype(np.float32)
            ref3 = m_legacy.run_feed({"x": x3, "bias": b2})
            out3 = m_iob.run_feed({"x": x3, "bias": b2})
            for r, o in zip(ref3, out3):
                np.testing.assert_array_equal(r.view(np.uint32), o.view(np.uint32))

            # Async path from 2122e0f remains fully functional on real ORT session.
            async_out = m_legacy.run_feed_async({"x": x3, "bias": b2}).wait(timeout=10.0)
            for r, a in zip(ref3, async_out):
                np.testing.assert_array_equal(r.view(np.uint32), a.view(np.uint32))
        finally:
            m_legacy.close()
            m_iob.close()
        self.assertIsNone(m_iob._host_iobinding)
        self.assertEqual(m_iob._host_iobinding_inputs, {})

        # Single-input convenience OrtModel.run() also matches 0-ULP.
        s_legacy = ort_session.OrtModel(self.single_in_onnx, require_custom_ops=False)
        s_iob = ort_session.OrtModel(
            self.single_in_onnx, require_custom_ops=False, use_host_iobinding=True
        )
        try:
            inp = np.array([[1.0, -2.0, 3.0, -4.0], [0.25, 0.5, -0.75, 1.5]], dtype=np.float32)
            r_s = s_legacy.run(inp)
            o_s = s_iob.run(inp)
            np.testing.assert_array_equal(r_s.view(np.uint32), o_s.view(np.uint32))
        finally:
            s_legacy.close()
            s_iob.close()


class TestPf1A24LlmRunnerHostIoBinding(unittest.TestCase):
    """WP A2.4: unified LLM CLI --host-iobinding flag (default OFF)."""

    def setUp(self) -> None:
        base_tmp = Path(get_build_dir()) / "test_tmp"
        base_tmp.mkdir(parents=True, exist_ok=True)
        self._tmpdir_obj = tempfile.TemporaryDirectory(
            prefix="pf1_a2_4_llm_", dir=str(base_tmp)
        )
        self.tmpdir = Path(self._tmpdir_obj.name)
        self.bundle_dir = _write_synthetic_hybrid_llm_bundle(self.tmpdir / "bundle")
        self.fake_plugin = self.tmpdir / "liblitenpu_ort.so"
        self.fake_plugin.write_bytes(b"")

    def tearDown(self) -> None:
        self._tmpdir_obj.cleanup()

    def test_cli_flag_defaults_to_false_and_enables_explicitly(self) -> None:
        parser = llm_cli.build_unified_arg_parser()
        args_default = parser.parse_args(
            ["--bundle-dir", str(self.bundle_dir), "--plugin", str(self.fake_plugin)]
        )
        self.assertFalse(args_default.use_host_iobinding)

        args_on = parser.parse_args(
            [
                "--bundle-dir",
                str(self.bundle_dir),
                "--plugin",
                str(self.fake_plugin),
                "--host-iobinding",
            ]
        )
        self.assertTrue(args_on.use_host_iobinding)

        runner_sig = inspect.signature(ort_backend.LitenpuOrtRunner.__init__)
        self.assertIs(runner_sig.parameters["use_host_iobinding"].default, False)
        gen_sig = inspect.signature(ort_backend.generate_text)
        self.assertIs(gen_sig.parameters["use_host_iobinding"].default, False)

    def test_llm_runner_step_parity_and_cli_default_output_preserved(self) -> None:
        # 1. Step-level 0-ULP parity (prefill + 3 decode steps with growing KV + fixed conv state).
        with (
            mock.patch.object(ort_backend.ort, "SessionOptions", _NoPluginSessionOptions),
            mock.patch.object(ort_backend, "query_device_telemetry", return_value=None),
        ):
            with (
                ort_backend.LitenpuOrtRunner(
                    self.bundle_dir, self.fake_plugin, "mock://2"
                ) as r_leg,
                ort_backend.LitenpuOrtRunner(
                    self.bundle_dir, self.fake_plugin, "mock://2", use_host_iobinding=True
                ) as r_iob,
            ):
                self.assertFalse(r_leg.use_host_iobinding)
                self.assertTrue(r_iob.use_host_iobinding)

                st_leg = r_leg.init_states()
                st_iob = r_iob.init_states()

                # Prefill (S=4)
                l_leg, st_leg = r_leg.run_step([1, 5, 6, 7], 0, st_leg)
                l_iob, st_iob = r_iob.run_step([1, 5, 6, 7], 0, st_iob)
                np.testing.assert_array_equal(l_leg.view(np.uint32), l_iob.view(np.uint32))
                for k in st_leg:
                    np.testing.assert_array_equal(
                        st_leg[k].view(np.uint32), st_iob[k].view(np.uint32)
                    )

                # Decode steps (S=1 x 3); fixed-shape inputs reuse pre-bound host buffers.
                fixed_ptrs: tuple[int, int] | None = None
                past_len = 4
                for tok in (7, 8, 9):
                    l_leg, st_leg = r_leg.run_step([tok], past_len, st_leg)
                    l_iob, st_iob = r_iob.run_step([tok], past_len, st_iob)
                    np.testing.assert_array_equal(l_leg.view(np.uint32), l_iob.view(np.uint32))
                    for k in st_leg:
                        np.testing.assert_array_equal(
                            st_leg[k].view(np.uint32), st_iob[k].view(np.uint32)
                        )
                    cur_ptrs = (
                        r_iob._host_iobinding_inputs["input_ids"].ctypes.data,
                        r_iob._host_iobinding_inputs["past_conv.0"].ctypes.data,
                    )
                    if fixed_ptrs is None:
                        fixed_ptrs = cur_ptrs
                    else:
                        self.assertEqual(cur_ptrs, fixed_ptrs)
                    past_len += 1

        # 2. Full CLI main() run: default OFF preserves stdout/JSON; --host-iobinding ON
        #    produces identical generated_ids/response and sets report["host_iobinding"]=True.
        json_off = self.tmpdir / "out_off.json"
        json_on = self.tmpdir / "out_on.json"
        stdout_off = io.StringIO()
        stdout_on = io.StringIO()
        base_argv = [
            "--bundle-dir",
            str(self.bundle_dir),
            "--plugin",
            str(self.fake_plugin),
            "--uri",
            "mock://2",
            "--prompt",
            "hello fpga",
            "--raw-prompt",
            "--max-new-tokens",
            "4",
        ]
        with (
            mock.patch.object(ort_backend.ort, "SessionOptions", _NoPluginSessionOptions),
            mock.patch.object(ort_backend, "query_device_telemetry", return_value=None),
        ):
            with contextlib.redirect_stdout(stdout_off):
                rc_off = llm_cli.main(["--backend", "ort", "--mode", "run", *base_argv, "--json-out", str(json_off)])
            with contextlib.redirect_stdout(stdout_on):
                rc_on = llm_cli.main(
                    ["--backend", "ort", "--mode", "run", *base_argv, "--host-iobinding", "--json-out", str(json_on)]
                )

        self.assertEqual(rc_off, 0)
        self.assertEqual(rc_on, 0)
        rep_off = json.loads(json_off.read_text(encoding="utf-8"))
        rep_on = json.loads(json_on.read_text(encoding="utf-8"))
        self.assertNotIn("host_iobinding", rep_off)
        self.assertTrue(rep_on.get("host_iobinding"))
        self.assertEqual(rep_off["runs"][0]["generated_ids"], rep_on["runs"][0]["generated_ids"])
        self.assertEqual(rep_off["runs"][0]["response"], rep_on["runs"][0]["response"])
        self.assertEqual(perf_evidence.find_absolute_paths_in_obj(rep_off), [])
        self.assertEqual(perf_evidence.find_absolute_paths_in_obj(rep_on), [])

    def test_mock_session_verifies_iobinding_vs_legacy_call_dispatch(self) -> None:
        # Pure mock session verifying exact API calls for OFF vs ON without ambiguity.
        class _FakeIOBinding:
            def __init__(self) -> None:
                self.bound_inputs: dict[str, np.ndarray] = {}
                self.bound_outputs: list[tuple[str, str]] = []
                self.clear_outputs_calls = 0

            def bind_cpu_input(self, name: str, arr: np.ndarray) -> None:
                self.bound_inputs[name] = arr

            def clear_binding_outputs(self) -> None:
                self.clear_outputs_calls += 1
                self.bound_outputs.clear()

            def bind_output(self, name: str, device_type: str = "cpu") -> None:
                self.bound_outputs.append((name, device_type))

            def copy_outputs_to_cpu(self) -> list[np.ndarray]:
                ids = self.bound_inputs["input_ids"]
                s_len = ids.shape[1]
                logits = np.zeros((1, s_len, _VOCAB), dtype=np.float32)
                logits[0, -1, 11] = 4.25
                return [logits]

        class _FakeSession:
            def __init__(self) -> None:
                self.run_calls = 0
                self.iob_calls = 0
                self.last_iob: _FakeIOBinding | None = None

            def run(self, out_names, feeds):
                self.run_calls += 1
                s_len = feeds["input_ids"].shape[1]
                logits = np.zeros((1, s_len, _VOCAB), dtype=np.float32)
                logits[0, -1, 11] = 4.25
                return [logits]

            def io_binding(self) -> _FakeIOBinding:
                self.last_iob = _FakeIOBinding()
                return self.last_iob

            def run_with_iobinding(self, iob: _FakeIOBinding) -> None:
                self.iob_calls += 1
                assert iob is self.last_iob

        fake_sess = _FakeSession()
        runner = object.__new__(ort_backend.LitenpuOrtRunner)
        runner.sess = fake_sess
        runner.out_names = ["logits"]
        runner.logits_out_idx = 0
        runner.state_specs = []
        runner.embed_mode = "input_ids"
        runner.in_meta = {
            "input_ids": types.SimpleNamespace(name="input_ids", type="tensor(int64)", shape=[1, "S"])
        }
        runner.use_host_iobinding = False
        runner._host_iobinding = None
        runner._host_iobinding_inputs = {}

        logits_off, _ = runner.run_step([3, 4], 0, {})
        self.assertEqual(fake_sess.run_calls, 1)
        self.assertEqual(fake_sess.iob_calls, 0)

        runner.use_host_iobinding = True
        logits_on, _ = runner.run_step([3, 4], 0, {})
        self.assertEqual(fake_sess.run_calls, 1)
        self.assertEqual(fake_sess.iob_calls, 1)
        self.assertIsNotNone(fake_sess.last_iob)
        assert fake_sess.last_iob is not None
        self.assertEqual(fake_sess.last_iob.bound_outputs, [("logits", "cpu")])
        np.testing.assert_array_equal(logits_off.view(np.uint32), logits_on.view(np.uint32))


if __name__ == "__main__":
    unittest.main()
