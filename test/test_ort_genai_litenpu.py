#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Tests for `onnxruntime-genai` integration (`demo/app_common/llm/run_genai_litenpu.py`).

Covers:
  * Automatic portable `genai_config.json` generation (zero hardcoded
    `custom_ops_library` paths on disk, exact IO signature matching `model.onnx`).
  * In-memory `og.Config.overlay(...)` registration of `liblitenpu_ort.so` and
    end-to-end `LitenpuGenaiRunner` (`og.Model` + `og.Tokenizer` + `og.Generator`
    prefill `S > 32` + C++ KV-cache autoregressive decode) on both `mock://`
    and live RK-XCKU5P `npu://`.
  * Exact prefill logit parity (`max_abs_diff == 0.0`) between `onnxruntime-genai`
    and the original pure-`onnxruntime` runner.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import onnx


_REPO_ROOT = Path(__file__).resolve().parent.parent


def _tiny_llm_onnx(path: Path, inputs: list[str], outputs: list[str]) -> Path:
    """Save a tiny zero-node ONNX stub with the requested graph IO names."""
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [],
        "genai_stub",
        [helper.make_tensor_value_info(n, TensorProto.INT64, [1, "seq"]) for n in inputs],
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, "seq", 8]) for n in outputs],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def _llm_cfg(model_type: str, text_model_type: str | None = None, **extra: object) -> dict:
    cfg: dict = {
        "model_type": model_type,
        "text_model_type": text_model_type or model_type,
        "architectures": [f"{model_type}ForCausalLM"],
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 256,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 1024,
        "tie_word_embeddings": True,
        "bos_token_id": 1,
        "eos_token_ids": [2],
        "rope_scaling": None,
        "layer_types": [],
        "full_attention_interval": 0,
        "linear_num_key_heads": 0,
        "linear_num_value_heads": 0,
        "linear_key_head_dim": 0,
        "linear_value_head_dim": 0,
        "linear_conv_kernel_dim": 0,
        "vision_config": None,
        "image_token_id": None,
    }
    cfg.update(extra)
    return cfg


def _write_fake_bundle(
    root: Path,
    *,
    model_type: str,
    text_model_type: str | None = None,
    inputs: list[str],
    outputs: list[str],
    llm_cfg_extra: dict | None = None,
    manifest_extra: dict | None = None,
    config_json: dict | None = None,
    genai_cfg: dict | None = None,
    max_seq_len: int | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _tiny_llm_onnx(root / "model.onnx", inputs, outputs)
    manifest: dict = {
        "schema_version": 2,
        "repo_id": f"fake-{model_type}",
        "llm_config": _llm_cfg(model_type, text_model_type, **(llm_cfg_extra or {})),
    }
    if max_seq_len is not None:
        manifest["max_seq_len"] = int(max_seq_len)
    if manifest_extra:
        manifest.update(manifest_extra)
    (root / "llm_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if config_json is not None:
        (root / "config.json").write_text(json.dumps(config_json, indent=2), encoding="utf-8")
    if genai_cfg is not None:
        (root / "genai_config.json").write_text(json.dumps(genai_cfg, indent=2), encoding="utf-8")
    return root


_STD_KV_INPUTS = ["input_ids", "attention_mask", "past_key_values.0.key", "past_key_values.0.value"]
_STD_KV_OUTPUTS = ["logits", "present.0.key", "present.0.value"]
_QWEN35_HYBRID_INPUTS = [
    "inputs_embeds",
    "attention_mask",
    "position_ids",
    "num_logits_to_keep",
    "past_conv.0",
    "past_recurrent.0",
    "past_key_values.3.key",
    "past_key_values.3.value",
]
_QWEN35_HYBRID_OUTPUTS = [
    "logits",
    "present_conv.0",
    "present_recurrent.0",
    "present.3.key",
    "present.3.value",
]


class TestGenaiConfigAndPreflight(unittest.TestCase):
    """Pure config-mapping, stale-config repair, and bundle compatibility preflight tests."""

    def setUp(self) -> None:
        from litenpu.common import get_build_dir

        build_root = Path(get_build_dir())
        build_root.mkdir(parents=True, exist_ok=True)
        self._td = tempfile.TemporaryDirectory(dir=str(build_root))
        self.tmp = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_genai_model_type_mapping_and_graph_aware_io(self) -> None:
        from litenpu.demo.app_common.llm.llm_common import (
            build_genai_config_dict,
            genai_model_type_for_config,
        )

        self.assertEqual(genai_model_type_for_config({"model_type": "qwen2"}), "qwen2")
        self.assertEqual(genai_model_type_for_config({"model_type": "qwen3"}), "qwen3")
        self.assertEqual(genai_model_type_for_config({"model_type": "gemma3"}), "gemma3_text")
        self.assertEqual(genai_model_type_for_config({"model_type": "gemma3_text"}), "gemma3_text")
        self.assertEqual(genai_model_type_for_config({"model_type": "gemma3_vl_text"}), "gemma3_text")
        self.assertEqual(genai_model_type_for_config({"model_type": "qwen3_5"}), "qwen3_5_text")
        self.assertEqual(genai_model_type_for_config({"model_type": "qwen3_5_text"}), "qwen3_5_text")

        onnx_path = _tiny_llm_onnx(self.tmp / "std.onnx", _STD_KV_INPUTS, _STD_KV_OUTPUTS)
        gemma = _llm_cfg("gemma3", "gemma3_text")
        gc = build_genai_config_dict(onnx_path, gemma)
        self.assertEqual(gc["model"]["type"], "gemma3_text")
        self.assertEqual(gc["model"]["decoder"]["inputs"]["input_ids"], "input_ids")
        self.assertEqual(gc["model"]["decoder"]["inputs"]["past_key_names"], "past_key_values.%d.key")
        self.assertEqual(gc["model"]["decoder"]["outputs"]["logits"], "logits")
        json.dumps(gc)

        deepseek = _llm_cfg("qwen2", "qwen2")
        dc = build_genai_config_dict(onnx_path, deepseek)
        self.assertEqual(dc["model"]["type"], "qwen2")
        self.assertEqual(dc["model"]["decoder"]["inputs"]["attention_mask"], "attention_mask")

        q35_onnx = _tiny_llm_onnx(
            self.tmp / "q35.onnx", _QWEN35_HYBRID_INPUTS, _QWEN35_HYBRID_OUTPUTS
        )
        q35 = _llm_cfg(
            "qwen3_5",
            "qwen3_5_text",
            layer_types=["linear_attention", "full_attention"],
            full_attention_interval=2,
        )
        qc = build_genai_config_dict(q35_onnx, q35)
        self.assertEqual(qc["model"]["type"], "qwen3_5_text")
        qi = qc["model"]["decoder"]["inputs"]
        self.assertEqual(qi["inputs_embeds"], "inputs_embeds")
        self.assertNotIn("input_ids", qi)
        self.assertEqual(qi["attention_mask"], "attention_mask")
        self.assertEqual(qi["position_ids"], "position_ids")
        self.assertEqual(qi["past_conv_names"], "past_conv.%d")
        self.assertEqual(qi["past_recurrent_names"], "past_recurrent.%d")
        self.assertEqual(qi["past_key_names"], "past_key_values.%d.key")
        self.assertEqual(qi["past_value_names"], "past_key_values.%d.value")
        qo = qc["model"]["decoder"]["outputs"]
        self.assertEqual(qo["logits"], "logits")
        self.assertEqual(qo["present_conv_names"], "present_conv.%d")
        self.assertEqual(qo["present_recurrent_names"], "present_recurrent.%d")
        self.assertEqual(qo["present_key_names"], "present.%d.key")
        self.assertEqual(qo["present_value_names"], "present.%d.value")
        json.dumps(qc)

    def test_ensure_genai_config_repairs_stale_gemma3_preserving_valid_fields(self) -> None:
        from litenpu.demo.app_common.llm.run_genai_litenpu import ensure_genai_config

        stale = {
            "model": {
                "type": "gemma3",
                "context_length": 4096,
                "bos_token_id": 2,
                "pad_token_id": 1,
                "eos_token_id": [1, 106],
                "vocab_size": 256,
                "decoder": {
                    "filename": "old_model.onnx",
                    "session_options": {
                        "log_id": "onnxruntime-genai",
                        "provider_options": [],
                        "custom_ops_library": "machine_local/liblitenpu_ort.so",
                    },
                    # Legitimate upstream/extra fields must be preserved.
                    "sliding_window": {"window_size": 512, "slide_key_value_cache": False},
                    "inputs": {
                        "input_ids": "input_ids",
                        "attention_mask": "missing_attention_tensor",
                        "custom_extra": "seqlens_k",
                    },
                    "outputs": {},
                },
            },
            "search": {
                "max_length": 4096,
                "past_present_share_buffer": True,
                "custom_search": 7,
            },
        }
        bundle = _write_fake_bundle(
            self.tmp / "gemma_stale",
            model_type="gemma3_text",
            inputs=["input_ids", "attention_mask", "seqlens_k", "past_key_values.0.key", "past_key_values.0.value"],
            outputs=_STD_KV_OUTPUTS,
            genai_cfg=stale,
            max_seq_len=512,
        )
        dst = ensure_genai_config(bundle, overwrite=False)
        self.assertEqual(dst, bundle / "genai_config.json")
        gcfg = json.loads(dst.read_text(encoding="utf-8"))
        self.assertEqual(gcfg["model"]["type"], "gemma3_text")
        self.assertEqual(gcfg["model"]["context_length"], 512)
        dec = gcfg["model"]["decoder"]
        self.assertEqual(dec["filename"], "model.onnx")
        self.assertNotIn("custom_ops_library", dec["session_options"])
        self.assertEqual(dec["sliding_window"]["window_size"], 512)
        self.assertTrue(gcfg["search"]["past_present_share_buffer"])
        self.assertEqual(gcfg["search"]["custom_search"], 7)
        self.assertEqual(gcfg["search"]["max_length"], 512)
        self.assertEqual(dec["inputs"]["input_ids"], "input_ids")
        self.assertEqual(dec["inputs"]["attention_mask"], "attention_mask")
        self.assertEqual(dec["inputs"]["past_key_names"], "past_key_values.%d.key")
        self.assertEqual(dec["inputs"]["past_value_names"], "past_key_values.%d.value")
        # Unknown/custom mappings remain untouched while stale standard ones are repaired.
        self.assertEqual(dec["inputs"]["custom_extra"], "seqlens_k")
        self.assertEqual(dec["outputs"]["logits"], "logits")
        self.assertEqual(dec["outputs"]["present_key_names"], "present.%d.key")
        self.assertEqual(dec["outputs"]["present_value_names"], "present.%d.value")

        # Idempotent: a second call produces byte-identical portable JSON.
        before = dst.read_text(encoding="utf-8")
        ensure_genai_config(bundle, overwrite=False)
        self.assertEqual(dst.read_text(encoding="utf-8"), before)

    def test_ensure_genai_config_repairs_qwen35_stale_input_ids_to_inputs_embeds(self) -> None:
        from litenpu.demo.app_common.llm.run_genai_litenpu import ensure_genai_config

        stale = {
            "model": {
                "type": "qwen3_5",
                "context_length": 262144,
                "bos_token_id": 248044,
                "pad_token_id": 248044,
                "eos_token_id": [248044, 248046],
                "vocab_size": 256,
                "decoder": {
                    "filename": "wrong.onnx",
                    "inputs": {
                        "input_ids": "input_ids",
                        "past_key_names": "past_key_values.%d.key",
                        "past_value_names": "past_key_values.%d.value",
                        "attention_mask": "attention_mask",
                        "position_ids": "position_ids",
                    },
                    "outputs": {
                        "logits": "logits",
                        "present_key_names": "present.%d.key",
                        "present_value_names": "present.%d.value",
                    },
                },
            },
            "search": {"max_length": 4096, "past_present_share_buffer": False},
        }
        bundle = _write_fake_bundle(
            self.tmp / "q35_stale",
            model_type="qwen3_5",
            text_model_type="qwen3_5_text",
            inputs=_QWEN35_HYBRID_INPUTS,
            outputs=_QWEN35_HYBRID_OUTPUTS,
            llm_cfg_extra={
                "layer_types": ["linear_attention", "linear_attention", "full_attention"],
                "full_attention_interval": 3,
            },
            genai_cfg=stale,
        )
        gcfg = json.loads(ensure_genai_config(bundle).read_text(encoding="utf-8"))
        self.assertEqual(gcfg["model"]["type"], "qwen3_5_text")
        dec = gcfg["model"]["decoder"]
        self.assertEqual(dec["filename"], "model.onnx")
        self.assertNotIn("input_ids", dec["inputs"])
        self.assertEqual(dec["inputs"]["inputs_embeds"], "inputs_embeds")
        self.assertEqual(dec["inputs"]["past_conv_names"], "past_conv.%d")
        self.assertEqual(dec["inputs"]["past_recurrent_names"], "past_recurrent.%d")
        # Non-sequential KV layer id 3 still validates the standard template.
        self.assertEqual(dec["inputs"]["past_key_names"], "past_key_values.%d.key")
        self.assertEqual(dec["outputs"]["present_conv_names"], "present_conv.%d")
        self.assertEqual(dec["outputs"]["present_recurrent_names"], "present_recurrent.%d")

    def test_preflight_accepts_deepseek_gemma3_qwen2_qwen3(self) -> None:
        from litenpu.demo.app_common.llm.llm_common import inspect_genai_bundle

        bundles = [
            _write_fake_bundle(
                self.tmp / "deepseek",
                model_type="qwen2",
                inputs=_STD_KV_INPUTS,
                outputs=_STD_KV_OUTPUTS,
            ),
            _write_fake_bundle(
                self.tmp / "gemma3_text",
                model_type="gemma3_text",
                inputs=_STD_KV_INPUTS,
                outputs=_STD_KV_OUTPUTS,
            ),
            _write_fake_bundle(
                self.tmp / "gemma3_wrapper",
                model_type="gemma3",
                text_model_type="gemma3_text",
                inputs=_STD_KV_INPUTS,
                outputs=_STD_KV_OUTPUTS,
                config_json={"model_type": "gemma3", "text_config": {"model_type": "gemma3_text"}},
            ),
            _write_fake_bundle(
                self.tmp / "qwen3",
                model_type="qwen3",
                inputs=_STD_KV_INPUTS,
                outputs=_STD_KV_OUTPUTS,
            ),
        ]
        expected = ["qwen2", "gemma3_text", "gemma3_text", "qwen3"]
        for bdir, exp_type in zip(bundles, expected):
            compat = inspect_genai_bundle(bdir)
            self.assertTrue(compat.supported, compat)
            self.assertEqual(compat.model_type, exp_type)
            self.assertEqual(compat.reasons, ())

    def test_preflight_rejects_unsupported_conditions_with_clear_reason(self) -> None:
        from litenpu.demo.app_common.llm.llm_common import (
            GenaiUnsupportedBundleError,
            inspect_genai_bundle,
            require_genai_bundle_supported,
        )

        cases: list[tuple[Path, tuple[str, ...]]] = []

        # 1. Full Qwen3.5 vision bundle (hybrid GDN + vision sidecar + inputs_embeds/embed + num_logits_to_keep).
        q35 = _write_fake_bundle(
            self.tmp / "q35_vision",
            model_type="qwen3_5",
            text_model_type="qwen3_5_text",
            inputs=_QWEN35_HYBRID_INPUTS,
            outputs=_QWEN35_HYBRID_OUTPUTS,
            llm_cfg_extra={
                "layer_types": ["linear_attention", "full_attention"],
                "full_attention_interval": 2,
                "vision_config": {"hidden_size": 32},
                "image_token_id": 99,
            },
            manifest_extra={
                "embed_tokens_model": "embed_tokens_q4f16.onnx",
                "vision_encoder_model": "vision_encoder_q4f16.onnx",
            },
        )
        cases.append((q35, ("hybrid", "linear_attention", "vision", "inputs_embeds", "embed_tokens_model", "num_logits_to_keep")))

        # 2. Manifest-only hybrid state layout marker.
        state_layout_bundle = _write_fake_bundle(
            self.tmp / "state_layout",
            model_type="qwen2",
            inputs=_STD_KV_INPUTS,
            outputs=_STD_KV_OUTPUTS,
            manifest_extra={"state_layout": "hybrid_gdn"},
        )
        cases.append((state_layout_bundle, ("hybrid", "state_layout=hybrid_gdn")))

        # 3. Vision-only sidecar on an otherwise standard text decoder.
        vision_only = _write_fake_bundle(
            self.tmp / "vision_only",
            model_type="qwen2",
            inputs=_STD_KV_INPUTS,
            outputs=_STD_KV_OUTPUTS,
            manifest_extra={"vision_encoder_model": "vision_encoder_q4f16.onnx"},
        )
        cases.append((vision_only, ("vision", "vision_encoder_model")))

        # 4. inputs_embeds-only decoder without manifest hybrid metadata.
        embeds_only = _write_fake_bundle(
            self.tmp / "embeds_only",
            model_type="qwen3_5_text",
            inputs=["inputs_embeds", "attention_mask", "past_key_values.0.key", "past_key_values.0.value"],
            outputs=_STD_KV_OUTPUTS,
            manifest_extra={"embed_tokens_model": "embed_tokens_q4f16.onnx"},
        )
        cases.append((embeds_only, ("inputs_embeds", "embed_tokens_model")))

        # 5. num_logits_to_keep scalar input on an otherwise standard graph.
        num_logits = _write_fake_bundle(
            self.tmp / "num_logits",
            model_type="qwen2",
            inputs=[*_STD_KV_INPUTS, "num_logits_to_keep"],
            outputs=_STD_KV_OUTPUTS,
        )
        cases.append((num_logits, ("num_logits_to_keep",)))

        # 6. Unknown/unsupported model_type.
        unknown = _write_fake_bundle(
            self.tmp / "unknown_type",
            model_type="deepseek_v3",
            inputs=_STD_KV_INPUTS,
            outputs=_STD_KV_OUTPUTS,
        )
        cases.append((unknown, ("unsupported model_type", "deepseek_v3")))

        for bdir, expected_tokens in cases:
            compat = inspect_genai_bundle(bdir)
            self.assertFalse(compat.supported, f"{bdir.name} unexpectedly supported")
            joined = " | ".join(compat.reasons)
            for tok in expected_tokens:
                self.assertIn(tok, joined, f"{bdir.name}: missing {tok!r} in {compat.reasons}")
            with self.assertRaises(GenaiUnsupportedBundleError) as ctx:
                require_genai_bundle_supported(bdir)
            msg = str(ctx.exception)
            self.assertIn("run_ort_llm_litenpu.py", msg)
            self.assertIn("chat_ort_litenpu.py", msg)
            self.assertNotIn("Traceback", msg)
        # Vision bundle hint explicitly mentions --image / pure-ORT fallback.
        self.assertIn("--image", str(inspect_genai_bundle(q35).reasons))

    def test_chat_genai_missing_or_corrupt_model_fails_fast_cleanly(self) -> None:
        from litenpu.common import get_tool_env

        missing = _write_fake_bundle(
            self.tmp / "chat_genai_missing_model",
            model_type="qwen2",
            inputs=_STD_KV_INPUTS,
            outputs=_STD_KV_OUTPUTS,
        )
        (missing / "model.onnx").unlink()
        corrupt = _write_fake_bundle(
            self.tmp / "chat_genai_corrupt_model",
            model_type="qwen2",
            inputs=_STD_KV_INPUTS,
            outputs=_STD_KV_OUTPUTS,
        )
        (corrupt / "model.onnx").write_bytes(b"not-a-valid-onnx-model")
        fake_plugin = self.tmp / "fake_liblitenpu_ort.so"
        fake_plugin.write_bytes(b"not-a-real-so")
        env = get_tool_env()
        for bdir, expected in (
            (missing, "model.onnx not found"),
            (corrupt, "failed to load model.onnx"),
        ):
            proc = subprocess.run(
                [
                    sys.executable,
                    "demo/app_common/llm/chat_genai_litenpu.py",
                    "--bundle-dir",
                    str(bdir),
                    "--plugin",
                    str(fake_plugin),
                    "--uri",
                    "npu://",
                    "--turn",
                    "hi",
                ],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(proc.returncode, 2, f"{bdir.name}: {proc.stdout}\n{proc.stderr}")
            combined = proc.stdout + proc.stderr
            self.assertNotIn("Traceback", combined)
            self.assertIn(expected, combined)
            self.assertIn("run_ort_llm_litenpu.py", combined)

    def test_runner_and_clis_fail_fast_before_genai_model_construction(self) -> None:
        from litenpu.common import get_tool_env
        from litenpu.demo.app_common.llm import run_genai_litenpu
        from litenpu.demo.app_common.llm.llm_common import GenaiUnsupportedBundleError
        from litenpu.demo.app_common.llm.run_genai_litenpu import LitenpuGenaiRunner

        q35 = _write_fake_bundle(
            self.tmp / "q35_cli",
            model_type="qwen3_5",
            text_model_type="qwen3_5_text",
            inputs=_QWEN35_HYBRID_INPUTS,
            outputs=_QWEN35_HYBRID_OUTPUTS,
            llm_cfg_extra={
                "layer_types": ["linear_attention", "full_attention"],
                "full_attention_interval": 2,
                "vision_config": {"hidden_size": 32},
                "image_token_id": 99,
            },
            manifest_extra={
                "embed_tokens_model": "embed_tokens_q4f16.onnx",
                "vision_encoder_model": "vision_encoder_q4f16.onnx",
            },
        )
        fake_plugin = self.tmp / "fake_liblitenpu_ort.so"
        fake_plugin.write_bytes(b"not-a-real-so")

        # Direct API: preflight rejects before importing onnxruntime_genai or og.Config/Model.
        runner = LitenpuGenaiRunner(q35, fake_plugin, "npu://")
        with mock.patch.object(
            run_genai_litenpu,
            "_import_og",
            side_effect=AssertionError("og must not be imported for unsupported bundles"),
        ) as import_mock:
            with self.assertRaises(GenaiUnsupportedBundleError) as ctx:
                runner.__enter__()
            import_mock.assert_not_called()
        msg = str(ctx.exception)
        self.assertIn("run_ort_llm_litenpu.py", msg)
        self.assertIn("--image", msg)
        self.assertIn("inputs_embeds", msg)

        # Single-turn CLI: clean non-zero exit + truthful ORT hint, zero traceback.
        env = get_tool_env()
        proc = subprocess.run(
            [
                sys.executable,
                "demo/app_common/llm/run_genai_litenpu.py",
                "--bundle-dir",
                str(q35),
                "--plugin",
                str(fake_plugin),
                "--uri",
                "npu://",
                "--prompt",
                "hi",
                "--max-new-tokens",
                "2",
            ],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertNotEqual(proc.returncode, 0)
        combined = proc.stdout + proc.stderr
        self.assertNotIn("Traceback", combined)
        self.assertIn("run_ort_llm_litenpu.py", combined)
        self.assertIn("chat_ort_litenpu.py", combined)
        self.assertIn("hybrid", combined)

        # Multi-turn chat CLI: same clean fail-fast behavior.
        proc_chat = subprocess.run(
            [
                sys.executable,
                "demo/app_common/llm/chat_genai_litenpu.py",
                "--bundle-dir",
                str(q35),
                "--plugin",
                str(fake_plugin),
                "--uri",
                "npu://",
                "--turn",
                "hi",
            ],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertNotEqual(proc_chat.returncode, 0)
        chat_combined = proc_chat.stdout + proc_chat.stderr
        self.assertNotIn("Traceback", chat_combined)
        self.assertIn("run_ort_llm_litenpu.py", chat_combined)
        self.assertIn("inputs_embeds", chat_combined)


class TestLlmDemoImportIsolationAst(unittest.TestCase):
    """Pure AST import-boundary & acyclic-DAG guard (never skips on missing optional deps)."""

    def test_llm_demo_ort_genai_import_isolation_and_acyclic_dag(self) -> None:
        """Verify strict zero-cross-import isolation between ORT and GenAI files + acyclic DAG."""
        llm_dir = _REPO_ROOT / "demo" / "app_common" / "llm"
        # Old combined scripts must be deleted.
        self.assertFalse((llm_dir / "run_llm_litenpu.py").exists())
        self.assertFalse((llm_dir / "chat_llm_litenpu.py").exists())

        py_files = sorted(p for p in llm_dir.glob("*.py") if p.name != "__init__.py")
        names = {p.stem for p in py_files}
        for required in (
            "llm_common",
            "chat_common",
            "export_llm_litenpu",
            "rewrite_onnx_llm_litenpu",
            "run_ort_llm_litenpu",
            "run_genai_litenpu",
            "chat_ort_litenpu",
            "chat_genai_litenpu",
        ):
            self.assertIn(required, names, f"missing expected module {required}.py")

        imports_by_mod: dict[str, set[str]] = {}
        sibling_edges: dict[str, set[str]] = {}
        pkg_parts = ["litenpu", "demo", "app_common", "llm"]
        for p in py_files:
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            mods: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        mods.add(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.level and node.level > 0:
                        base = pkg_parts[: max(0, len(pkg_parts) - (node.level - 1))]
                        if node.module:
                            mods.add(".".join([*base, node.module]))
                        else:
                            for alias in node.names:
                                mods.add(".".join([*base, alias.name]))
                    elif node.module:
                        mods.add(node.module)
                        if node.module == "litenpu.demo.app_common.llm":
                            for alias in node.names:
                                mods.add(f"litenpu.demo.app_common.llm.{alias.name}")
            imports_by_mod[p.stem] = mods
            sibs = set()
            for m in mods:
                if m.startswith("litenpu.demo.app_common.llm."):
                    sib = m.split(".")[4]
                    if sib in names:
                        sibs.add(sib)
            sibling_edges[p.stem] = sibs

        # 1. ORT scripts must never import onnxruntime_genai or genai modules.
        for ort_mod in ("run_ort_llm_litenpu", "chat_ort_litenpu"):
            for imp in imports_by_mod[ort_mod]:
                self.assertNotIn("onnxruntime_genai", imp, f"{ort_mod} imported {imp}")
                self.assertNotIn("genai", imp, f"{ort_mod} cross-imported {imp}")

        # 2. GenAI scripts must never import onnxruntime or ort runner/chat modules.
        for genai_mod in ("run_genai_litenpu", "chat_genai_litenpu"):
            for imp in imports_by_mod[genai_mod]:
                self.assertNotEqual(imp, "onnxruntime", f"{genai_mod} imported onnxruntime")
                self.assertNotIn("run_ort_llm_litenpu", imp, f"{genai_mod} cross-imported {imp}")
                self.assertNotIn("chat_ort_litenpu", imp, f"{genai_mod} cross-imported {imp}")

        # 3. Leaf modules must remain engine-neutral and import zero runner/chat modules.
        self.assertEqual(sibling_edges["chat_common"], set())
        self.assertTrue(
            sibling_edges["llm_common"].issubset({"chat_common"}),
            f"unexpected sibling imports from llm_common: {sibling_edges['llm_common']}",
        )
        for imp in imports_by_mod["chat_common"]:
            self.assertNotIn("onnxruntime", imp, f"chat_common imported {imp}")
        for imp in imports_by_mod["llm_common"]:
            self.assertNotIn("onnxruntime_genai", imp, f"llm_common imported {imp}")

        # 4. Strictly acyclic DAG across all demo/app_common/llm/*.py files.
        state: dict[str, int] = {m: 0 for m in sibling_edges}

        def _dfs(u: str) -> None:
            state[u] = 1
            for v in sibling_edges[u]:
                self.assertNotEqual(state[v], 1, f"import cycle detected: {u} -> {v}")
                if state[v] == 0:
                    _dfs(v)
            state[u] = 2

        for mod in sorted(sibling_edges):
            if state[mod] == 0:
                _dfs(mod)

        # 5. Demo files must import LITENPU_CUSTOM_OP_* from top-level `litenpu.adapters` (never ep_partitioner)
        #    and importing top-level constants must stay lazy (zero eager partitioner imports).
        for mod_name, mods in imports_by_mod.items():
            for imp in mods:
                self.assertNotIn(
                    "adapters.onnxruntime.ep_partitioner",
                    imp,
                    f"{mod_name} should import op constants from top-level litenpu.adapters, not {imp}",
                )
        lazy_probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; sys.path.insert(0, sys.argv[1]); "
                    "from adapters import LITENPU_CUSTOM_OP_DOMAIN, LITENPU_CUSTOM_OP_NAME; "
                    "assert LITENPU_CUSTOM_OP_DOMAIN == 'com.litenpu'; "
                    "assert LITENPU_CUSTOM_OP_NAME == 'LiteNPUSubgraph'; "
                    "loaded = [k for k in sys.modules if 'ep_partitioner' in k or 'aot_partitioner' in k]; "
                    "assert not loaded, f'eager partitioner import: {loaded}'"
                ),
                str(_REPO_ROOT),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            lazy_probe.returncode,
            0,
            f"adapters lazy constant import probe failed:\n{lazy_probe.stdout}\n{lazy_probe.stderr}",
        )


class TestOrtGenaiLitenpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if importlib.util.find_spec("onnxruntime_genai") is None:
            raise unittest.SkipTest("onnxruntime-genai not installed")
        if shutil.which("gcc") is None or shutil.which("make") is None:
            raise unittest.SkipTest("gcc/make unavailable")

        from litenpu.common import get_build_dir
        from test.harness.llm_fixtures import (
            build_synthetic_onnx_llm,
            ensure_mock_ort_plugin_build,
            write_minimal_hf_tokenizer,
        )

        cls.work = Path(get_build_dir()) / "test_ort_genai_litenpu"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.src_dir = cls.work / "src_q4"
        cls.q4_onnx = build_synthetic_onnx_llm(cls.src_dir, mode="q4_opset14")
        write_minimal_hf_tokenizer(cls.src_dir, vocab_size=256)
        cls.mock_dir = ensure_mock_ort_plugin_build()

    def _run_genai_e2e_subproc(
        self,
        bundle_dir: Path,
        plugin_so: Path,
        uri: str,
    ) -> None:
        # Verify on-disk genai_config.json exists and has zero hardcoded plugin paths.
        gcfg_path = bundle_dir / "genai_config.json"
        self.assertTrue(gcfg_path.is_file(), "missing auto-generated genai_config.json")
        gcfg = json.loads(gcfg_path.read_text(encoding="utf-8"))
        sess_opts = gcfg["model"]["decoder"]["session_options"]
        self.assertNotIn("custom_ops_library", sess_opts)
        self.assertEqual(gcfg["model"]["decoder"]["inputs"]["attention_mask"], "attention_mask")
        self.assertFalse(gcfg["search"]["past_present_share_buffer"])

        worker = (
            "import json, sys, numpy as np\n"
            "from pathlib import Path\n"
            "from litenpu.demo.app_common.llm.run_genai_litenpu import LitenpuGenaiRunner\n"
            "from litenpu.demo.app_common.llm.run_ort_llm_litenpu import LitenpuOrtRunner\n"
            "bdir, plug, uri = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]\n"
            "# Prompt with >32 tokens (> prefill_m=32) to exercise strip-mining + tail + M=1 decode\n"
            "prompt = 'hello world fpga npu litenpu onnx genai fast tile'\n"
            "with LitenpuGenaiRunner(bdir, plug, uri) as gr:\n"
            "    res_g = gr.generate(prompt, max_new_tokens=6, temperature=0.0, repetition_penalty=1.0, raw_prompt=True, stream=False)\n"
            "assert res_g['engine'] == 'onnxruntime-genai', res_g\n"
            "assert res_g['prompt_tokens'] > 32, res_g\n"
            "assert res_g['generated_tokens'] >= 1, res_g\n"
            "if 'hw_telemetry' in res_g:\n"
            "    assert res_g['hw_telemetry']['failed_jobs'] == 0, res_g['hw_telemetry']\n"
            "with LitenpuOrtRunner(bdir, plug, uri) as lr:\n"
            "    res_o = lr.generate(prompt, max_new_tokens=6, temperature=0.0, repetition_penalty=1.0, raw_prompt=True, stream=False)\n"
            "# Greedy first generated token (and full sequence) must match 100% between ort and onnxruntime-genai!\n"
            "assert res_g['generated_ids'] == res_o['generated_ids'], (res_g['generated_ids'], res_o['generated_ids'])\n"
            "print('GENAI_E2E_OK', res_g['generated_ids'])\n"
        )
        from litenpu.common import get_tool_env

        proc = subprocess.run(
            [sys.executable, "-c", worker, str(bundle_dir), str(plugin_so), uri],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"onnxruntime-genai E2E failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("GENAI_E2E_OK", proc.stdout)

    def test_genai_runner_mock(self) -> None:
        from litenpu.common import HardwareConfig, HWFeature
        from litenpu.demo.app_common.llm.rewrite_onnx_llm_litenpu import rewrite_onnx_llm_bundle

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
        out_dir = self.work / "bundle_genai_mock"
        man = rewrite_onnx_llm_bundle(
            self.q4_onnx, hw_cfg, out_dir, prefill_m=32, lm_head_dtype="keep", workers=2
        )
        self.assertEqual(man["total_cpu_fallback_steps"], 0)
        self._run_genai_e2e_subproc(
            out_dir,
            self.mock_dir / "liblitenpu_ort.so",
            "mock://2?features=15&onchip_kb=64",
        )

    def test_genai_runner_live_hw(self) -> None:
        from litenpu.common import load_hw_config_from_dir
        from litenpu.demo.app_common.llm.rewrite_onnx_llm_litenpu import rewrite_onnx_llm_bundle
        from test.harness.llm_fixtures import resolve_live_hw_ort_env

        hw_uri, hw_path, plugin_so = resolve_live_hw_ort_env(self)
        hw_cfg = load_hw_config_from_dir(hw_path)
        out_dir = self.work / "bundle_genai_live"
        man = rewrite_onnx_llm_bundle(
            self.q4_onnx, hw_cfg, out_dir, prefill_m=32, lm_head_dtype="keep", workers=2
        )
        self.assertEqual(man["total_cpu_fallback_steps"], 0)
        self._run_genai_e2e_subproc(out_dir, plugin_so, hw_uri)


if __name__ == "__main__":
    unittest.main()
