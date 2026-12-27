#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 3B tests for generic ORT LLM hybrid state / text-embedding inputs.

Covers:
  * Generic state metadata (`state_specs`) for mixed sliceable KV caches and
    fixed recurrent/conv states (Qwen3.5-like ORT metadata shapes).
  * `inputs_embeds` graphs with embedding sidecar ONNX (including external
    `.onnx_data` loading), rank-3 M-RoPE `position_ids`, scalar
    `num_logits_to_keep`, prefill/decode state updates, and logits extraction.
  * Fixed-state snapshot/rollback, `rebuild_from_ids`, reset and `kv_stats` in
    `OrtMultiTurnBackend`, plus chat `/undo`/`/retry`/context eviction paths.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import shutil
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import get_build_dir
from litenpu.demo.app_common.llm.chat_common import ChatConfig, handle_chat_command
from litenpu.demo.app_common.llm.chat_ort_litenpu import (
    LitenpuOrtChatSession,
    OrtMultiTurnBackend,
    OrtStateSnapshot,
)
from litenpu.demo.app_common.llm.run_ort_llm_litenpu import (
    LitenpuOrtRunner,
    build_state_specs,
    build_text_position_ids,
    is_fixed_state_name,
    prepare_position_ids,
    resolve_present_output_name,
)
from test.harness.llm_fixtures import (
    ensure_mock_ort_plugin_build,
    write_minimal_hf_tokenizer,
)


_DIM = 8
_VOCAB = 256
_N_KV = 2
_HEAD_DIM = 4
_CONV_C = 4
_CONV_K = 3
_REC_H = 2
_REC_D = 4
_REC_W = 4
_NEXT_TOKEN = 5


def _embedding_table(vocab: int = _VOCAB, dim: int = _DIM) -> np.ndarray:
    t = np.arange(vocab, dtype=np.float32).reshape(vocab, 1)
    d = np.arange(dim, dtype=np.float32).reshape(1, dim)
    return (1.0 + (t % 7) * 0.1 + d * 0.01).astype(np.float32)


def _build_embed_onnx(
    table: np.ndarray,
    *,
    input_name: str = "input_ids",
    output_name: str = "inputs_embeds",
) -> onnx.ModelProto:
    vocab, dim = table.shape
    graph = helper.make_graph(
        [helper.make_node("Gather", ["embed_table", input_name], [output_name], axis=0)],
        "tiny_embed_tokens",
        [helper.make_tensor_value_info(input_name, TensorProto.INT64, ["batch_size", "sequence_length"])],
        [helper.make_tensor_value_info(output_name, TensorProto.FLOAT, ["batch_size", "sequence_length", dim])],
        initializer=[numpy_helper.from_array(table.astype(np.float32), "embed_table")],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    onnx.checker.check_model(model)
    return model


def _build_hybrid_decoder_onnx() -> onnx.ModelProto:
    rng = np.random.default_rng(20260325)
    w_lm = np.full((_DIM, _VOCAB), -0.01, dtype=np.float32)
    w_lm[:, _NEXT_TOKEN] = 1.0
    w_conv = rng.normal(0.0, 0.05, size=(_DIM, _CONV_C * _CONV_K)).astype(np.float16)
    w_rec = rng.normal(0.0, 0.05, size=(_DIM, _REC_H * _REC_D * _REC_W)).astype(np.float16)
    w_k = rng.normal(0.0, 0.05, size=(_DIM, _N_KV * _HEAD_DIM)).astype(np.float16)
    w_v = rng.normal(0.0, 0.05, size=(_DIM, _N_KV * _HEAD_DIM)).astype(np.float16)
    inits = [
        numpy_helper.from_array(w_lm, "W_lm"),
        numpy_helper.from_array(w_conv, "W_conv"),
        numpy_helper.from_array(w_rec, "W_rec"),
        numpy_helper.from_array(w_k, "W_k"),
        numpy_helper.from_array(w_v, "W_v"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "axes_0"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axes_1"),
        numpy_helper.from_array(np.array([2147483647], dtype=np.int64), "int_max"),
        numpy_helper.from_array(np.array([_N_KV, _HEAD_DIM], dtype=np.int64), "kv_tail"),
        numpy_helper.from_array(
            np.array([1, _CONV_C, _CONV_K], dtype=np.int64), "conv_shape"
        ),
        numpy_helper.from_array(
            np.array([1, _REC_H, _REC_D, _REC_W], dtype=np.int64), "rec_shape"
        ),
        numpy_helper.from_array(np.array(0, dtype=np.int64), "idx0"),
        numpy_helper.from_array(np.array(1, dtype=np.int64), "idx1"),
    ]
    nodes = [
        helper.make_node("Neg", ["num_logits_to_keep"], ["neg_k"]),
        helper.make_node("Unsqueeze", ["neg_k", "axes_0"], ["starts"]),
        helper.make_node("MatMul", ["inputs_embeds", "W_lm"], ["logits_full"]),
        helper.make_node("Slice", ["logits_full", "starts", "int_max", "axes_1"], ["logits"]),
        helper.make_node("ReduceSum", ["inputs_embeds", "axes_1"], ["tok_sum"], keepdims=0),
        helper.make_node("Cast", ["tok_sum"], ["tok_sum_f16"], to=TensorProto.FLOAT16),
        helper.make_node("MatMul", ["tok_sum_f16", "W_conv"], ["conv_delta_flat"]),
        helper.make_node("Reshape", ["conv_delta_flat", "conv_shape"], ["conv_delta"]),
        helper.make_node("Add", ["past_conv.0", "conv_delta"], ["present_conv.0"]),
        helper.make_node("MatMul", ["tok_sum_f16", "W_rec"], ["rec_delta_flat"]),
        helper.make_node("Reshape", ["rec_delta_flat", "rec_shape"], ["rec_delta"]),
        helper.make_node("Add", ["past_recurrent.0", "rec_delta"], ["present_recurrent.0"]),
        helper.make_node("Cast", ["inputs_embeds"], ["emb_f16"], to=TensorProto.FLOAT16),
        helper.make_node("MatMul", ["emb_f16", "W_k"], ["k_flat"]),
        helper.make_node("MatMul", ["emb_f16", "W_v"], ["v_flat"]),
        helper.make_node("Shape", ["inputs_embeds"], ["emb_shape"]),
        helper.make_node("Gather", ["emb_shape", "idx0"], ["b_dim"], axis=0),
        helper.make_node("Unsqueeze", ["b_dim", "axes_0"], ["b_vec"]),
        helper.make_node("Gather", ["emb_shape", "idx1"], ["s_dim"], axis=0),
        helper.make_node("Unsqueeze", ["s_dim", "axes_0"], ["s_vec"]),
        helper.make_node("Concat", ["b_vec", "s_vec", "kv_tail"], ["kv_new_shape"], axis=0),
        helper.make_node("Reshape", ["k_flat", "kv_new_shape"], ["k_new4"]),
        helper.make_node("Transpose", ["k_new4"], ["k_new"], perm=[0, 2, 1, 3]),
        helper.make_node("Reshape", ["v_flat", "kv_new_shape"], ["v_new4"]),
        helper.make_node("Transpose", ["v_new4"], ["v_new"], perm=[0, 2, 1, 3]),
        helper.make_node("Concat", ["past_key_values.0.key", "k_new"], ["present.0.key"], axis=2),
        helper.make_node(
            "Concat", ["past_key_values.0.value", "v_new"], ["present.0.value"], axis=2
        ),
    ]
    inputs = [
        helper.make_tensor_value_info(
            "inputs_embeds", TensorProto.FLOAT, ["batch_size", "sequence_length", _DIM]
        ),
        helper.make_tensor_value_info(
            "attention_mask", TensorProto.INT64, ["batch_size", "total_sequence_length"]
        ),
        helper.make_tensor_value_info(
            "position_ids", TensorProto.INT64, [3, "batch_size", "sequence_length"]
        ),
        helper.make_tensor_value_info("num_logits_to_keep", TensorProto.INT64, []),
        helper.make_tensor_value_info(
            "past_conv.0", TensorProto.FLOAT16, ["batch_size", _CONV_C, _CONV_K]
        ),
        helper.make_tensor_value_info(
            "past_recurrent.0",
            TensorProto.FLOAT16,
            ["batch_size", _REC_H, _REC_D, _REC_W],
        ),
        helper.make_tensor_value_info(
            "past_key_values.0.key",
            TensorProto.FLOAT16,
            ["batch_size", _N_KV, "past_sequence_length", _HEAD_DIM],
        ),
        helper.make_tensor_value_info(
            "past_key_values.0.value",
            TensorProto.FLOAT16,
            ["batch_size", _N_KV, "past_sequence_length", _HEAD_DIM],
        ),
    ]
    outputs = [
        helper.make_tensor_value_info(
            "logits", TensorProto.FLOAT, ["batch_size", "num_logits_to_keep", _VOCAB]
        ),
        helper.make_tensor_value_info(
            "present_conv.0", TensorProto.FLOAT16, ["batch_size", _CONV_C, _CONV_K]
        ),
        helper.make_tensor_value_info(
            "present_recurrent.0",
            TensorProto.FLOAT16,
            ["batch_size", _REC_H, _REC_D, _REC_W],
        ),
        helper.make_tensor_value_info(
            "present.0.key",
            TensorProto.FLOAT16,
            ["batch_size", _N_KV, "total_sequence_length", _HEAD_DIM],
        ),
        helper.make_tensor_value_info(
            "present.0.value",
            TensorProto.FLOAT16,
            ["batch_size", _N_KV, "total_sequence_length", _HEAD_DIM],
        ),
    ]
    graph = helper.make_graph(nodes, "tiny_hybrid_decoder", inputs, outputs, initializer=inits)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    onnx.checker.check_model(model)
    return model


def _base_manifest() -> dict:
    return {
        "schema_version": 2,
        "architecture": "onnx_llm_rewrite_w4a8",
        "repo_id": "tiny-hybrid-stage3b",
        "estimated_vram_1x_bytes": 0,
        "llm_config": {
            "num_hidden_layers": 1,
            "num_key_value_heads": _N_KV,
            "head_dim": _HEAD_DIM,
            "hidden_size": _DIM,
            "intermediate_size": 16,
            "eos_token_ids": [2],
            "bos_token_id": 1,
            "max_position_embeddings": 4096,
        },
        "islands": [],
    }


def _write_tiny_bundle(
    bundle_dir: Path,
    *,
    manifest_embed: bool = True,
    include_embed_file: bool = True,
    embed_filename: str = "embed_tokens_q4f16.onnx",
    external_embed_data: bool = False,
    table: np.ndarray | None = None,
    embed_input_name: str = "input_ids",
    embed_output_name: str = "inputs_embeds",
) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    table = _embedding_table() if table is None else table
    onnx.save(_build_hybrid_decoder_onnx(), str(bundle_dir / "model.onnx"))
    if include_embed_file:
        embed_model = _build_embed_onnx(
            table, input_name=embed_input_name, output_name=embed_output_name
        )
        embed_path = bundle_dir / embed_filename
        if external_embed_data:
            # ORT expects `<model>.onnx_data` beside `<model>.onnx` for this fixture.
            data_path = bundle_dir / f"{embed_filename}_data"
            if data_path.exists():
                data_path.unlink()
            onnx.save_model(
                embed_model,
                str(embed_path),
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location=data_path.name,
                size_threshold=0,
            )
        else:
            onnx.save(embed_model, str(embed_path))
    write_minimal_hf_tokenizer(bundle_dir, vocab_size=_VOCAB)
    manifest = _base_manifest()
    if manifest_embed:
        manifest["embed_tokens_model"] = embed_filename
    (bundle_dir / "llm_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return bundle_dir


class _FakeInput:
    def __init__(self, name: str, type_str: str, shape: list) -> None:
        self.name = name
        self.type = type_str
        self.shape = shape


class TestHybridStateHelpers(unittest.TestCase):
    def test_qwen35_like_metadata_state_specs(self) -> None:
        inputs = [
            _FakeInput("inputs_embeds", "tensor(float)", ["batch_size", "sequence_length", 1024]),
            _FakeInput("attention_mask", "tensor(int64)", ["batch_size", "total_sequence_length"]),
            _FakeInput("position_ids", "tensor(int64)", [3, "batch_size", "sequence_length"]),
            _FakeInput("num_logits_to_keep", "tensor(int64)", []),
        ]
        outputs = ["logits"]
        for layer in range(24):
            if layer % 4 == 3:
                for kv in ("key", "value"):
                    inputs.append(
                        _FakeInput(
                            f"past_key_values.{layer}.{kv}",
                            "tensor(float16)",
                            ["batch_size", 2, "past_sequence_length", 256],
                        )
                    )
                    outputs.append(f"present.{layer}.{kv}")
            else:
                inputs.append(
                    _FakeInput(
                        f"past_conv.{layer}", "tensor(float16)", ["batch_size", 6144, 3]
                    )
                )
                outputs.append(f"present_conv.{layer}")
                inputs.append(
                    _FakeInput(
                        f"past_recurrent.{layer}",
                        "tensor(float16)",
                        ["batch_size", 16, 128, 128],
                    )
                )
                outputs.append(f"present_recurrent.{layer}")
        specs = build_state_specs(inputs, outputs, logits_out_idx=0)
        self.assertEqual(len(specs), 48)
        by_name = {s.input_name: s for s in specs}
        self.assertIn("past_conv.0", by_name)
        self.assertIn("past_recurrent.0", by_name)
        self.assertIn("past_key_values.3.key", by_name)
        self.assertIn("past_key_values.23.value", by_name)

        conv = by_name["past_conv.0"]
        self.assertEqual(conv.output_name, "present_conv.0")
        self.assertEqual(conv.init_shape, (1, 6144, 3))
        self.assertEqual(conv.dtype, np.dtype(np.float16))
        self.assertIsNone(conv.dynamic_len_axis)
        self.assertTrue(conv.is_fixed)
        self.assertFalse(conv.is_sliceable)

        rec = by_name["past_recurrent.0"]
        self.assertEqual(rec.output_name, "present_recurrent.0")
        self.assertEqual(rec.init_shape, (1, 16, 128, 128))
        self.assertEqual(rec.dtype, np.dtype(np.float16))
        self.assertIsNone(rec.dynamic_len_axis)

        kv = by_name["past_key_values.3.key"]
        self.assertEqual(kv.output_name, "present.3.key")
        self.assertEqual(kv.init_shape, (1, 2, 0, 256))
        self.assertEqual(kv.dtype, np.dtype(np.float16))
        self.assertEqual(kv.dynamic_len_axis, 2)
        self.assertTrue(kv.is_sliceable)
        self.assertEqual(outputs[kv.output_idx], "present.3.key")
        self.assertEqual(kv.past_name, "past_key_values.3.key")
        self.assertEqual(kv.present_name, "present.3.key")

        kv23 = by_name["past_key_values.23.value"]
        self.assertEqual(kv23.output_name, "present.23.value")
        self.assertEqual(kv23.init_shape, (1, 2, 0, 256))
        self.assertEqual(kv23.dynamic_len_axis, 2)

    def test_state_shape_and_name_rules(self) -> None:
        self.assertTrue(is_fixed_state_name("past_conv.0"))
        self.assertTrue(is_fixed_state_name("past_recurrent.17"))
        self.assertFalse(is_fixed_state_name("past_key_values.0.key"))
        self.assertFalse(is_fixed_state_name("past.0.value"))

        self.assertEqual(
            resolve_present_output_name(
                "past_key_values.3.key", ["logits", "present.3.key", "present.3.value"]
            ),
            "present.3.key",
        )
        self.assertEqual(
            resolve_present_output_name("past_conv.2", ["logits", "present_conv.2"]),
            "present_conv.2",
        )
        self.assertEqual(
            resolve_present_output_name("past_recurrent.5", ["logits", "present_recurrent.5"]),
            "present_recurrent.5",
        )
        self.assertEqual(
            resolve_present_output_name("past.0.key", ["logits", "present.0.key"]),
            "present.0.key",
        )
        self.assertIsNone(
            resolve_present_output_name("past_conv.9", ["logits", "present_conv.8"])
        )

        # Symbolic dims -> 1 except sequence/past dim -> 0 (fixed states ignore seq names).
        fake = [
            _FakeInput(
                "past_key_values.3.key",
                "tensor(float16)",
                ["batch_size", "num_key_value_heads", "past_sequence_length", "head_dim"],
            ),
            _FakeInput("past_conv.1", "tensor(float16)", ["batch_size", "channels", "kernel"]),
            _FakeInput(
                "past_recurrent.1",
                "tensor(float16)",
                ["batch_size", "heads", "head_dim", "head_dim"],
            ),
            _FakeInput(
                "past_key_values.7.value",
                "tensor(float16)",
                ["batch_size", 2, "total_sequence_length", 256],
            ),
            _FakeInput("past_key_values.11.key", "tensor(float16)", [1, 2, None, 4]),
        ]
        outs = [
            "logits",
            "present.3.key",
            "present_conv.1",
            "present_recurrent.1",
            "present.7.value",
            "present.11.key",
        ]
        specs = build_state_specs(fake, outs, logits_out_idx=0)
        self.assertEqual(specs[0].init_shape, (1, 1, 0, 1))
        self.assertEqual(specs[0].dynamic_len_axis, 2)
        self.assertEqual(specs[1].init_shape, (1, 1, 1))
        self.assertIsNone(specs[1].dynamic_len_axis)
        self.assertEqual(specs[2].init_shape, (1, 1, 1, 1))
        self.assertIsNone(specs[2].dynamic_len_axis)
        self.assertEqual(specs[3].init_shape, (1, 2, 0, 256))
        self.assertEqual(specs[3].dynamic_len_axis, 2)
        self.assertEqual(specs[4].init_shape, (1, 2, 0, 4))
        self.assertEqual(specs[4].dynamic_len_axis, 2)

    def test_output_fallback_and_mapping_preference(self) -> None:
        fake = [
            _FakeInput("past_conv.0", "tensor(float16)", [1, 4, 3]),
            _FakeInput("past_key_values.0.key", "tensor(float16)", [1, 2, None, 4]),
        ]
        # Name matches should win over output order.
        specs = build_state_specs(
            fake,
            ["logits", "present_key_values.0.key", "present_conv.0"],
            logits_out_idx=0,
        )
        self.assertEqual(specs[0].output_name, "present_conv.0")
        self.assertEqual(specs[0].output_idx, 2)
        self.assertEqual(specs[1].output_name, "present_key_values.0.key")
        self.assertEqual(specs[1].output_idx, 1)

        # Order fallback when output names don't follow present* naming.
        fallback = build_state_specs(
            fake,
            ["logits", "out_a", "out_b"],
            logits_out_idx=0,
        )
        self.assertEqual(fallback[0].output_name, "out_a")
        self.assertEqual(fallback[0].output_idx, 1)
        self.assertEqual(fallback[1].output_name, "out_b")
        self.assertEqual(fallback[1].output_idx, 2)

    def test_position_id_helpers(self) -> None:
        pos2 = build_text_position_ids(4, 3, rank=2, dtype=np.int64)
        self.assertEqual(pos2.shape, (1, 3))
        self.assertEqual(pos2.dtype, np.int64)
        np.testing.assert_array_equal(pos2, np.array([[4, 5, 6]], dtype=np.int64))

        pos3 = build_text_position_ids(4, 3, rank=3, dtype=np.int64)
        self.assertEqual(pos3.shape, (3, 1, 3))
        for axis in range(3):
            np.testing.assert_array_equal(pos3[axis, 0], np.array([4, 5, 6], dtype=np.int64))

        explicit3 = np.array(
            [[[1, 2]], [[3, 4]], [[5, 6]]],
            dtype=np.int64,
        )
        got = prepare_position_ids(
            explicit3, rank=3, past_len=0, seq_len=2, dtype=np.int64
        )
        np.testing.assert_array_equal(got, explicit3)

        expanded = prepare_position_ids(
            np.array([[7, 8]], dtype=np.int64), rank=3, past_len=0, seq_len=2, dtype=np.int64
        )
        self.assertEqual(expanded.shape, (3, 1, 2))
        for axis in range(3):
            np.testing.assert_array_equal(expanded[axis, 0], np.array([7, 8], dtype=np.int64))

        got2 = prepare_position_ids(
            explicit3, rank=2, past_len=0, seq_len=2, dtype=np.int64
        )
        np.testing.assert_array_equal(got2, explicit3[0])


class TestOrtLlmHybridState(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("gcc") is None or shutil.which("make") is None:
            raise unittest.SkipTest("gcc/make unavailable")
        cls.work = Path(get_build_dir()) / "test_ort_llm_hybrid_state"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.mock_dir = ensure_mock_ort_plugin_build()
        cls.plugin_so = cls.mock_dir / "liblitenpu_ort.so"
        cls.uri = "mock://2?features=15&onchip_kb=64"
        cls.bundle = _write_tiny_bundle(
            cls.work / "bundle_hybrid",
            manifest_embed=True,
            external_embed_data=True,
        )
        cls.table = _embedding_table()
        cls.embed_data_name = "embed_tokens_q4f16.onnx_data"
        assert (cls.bundle / cls.embed_data_name).is_file()

    def test_runner_metadata_feeds_prefill_decode_and_generate(self) -> None:
        with LitenpuOrtRunner(
            self.bundle, self.plugin_so, self.uri, intra_op_num_threads=1
        ) as runner:
            self.assertEqual(runner.embed_mode, "inputs_embeds")
            self.assertEqual(runner.embed_model_path, self.bundle / "embed_tokens_q4f16.onnx")
            self.assertTrue(runner.has_fixed_states)
            specs = {s.input_name: s for s in runner.state_specs}
            self.assertEqual(
                set(specs),
                {
                    "past_conv.0",
                    "past_recurrent.0",
                    "past_key_values.0.key",
                    "past_key_values.0.value",
                },
            )
            self.assertEqual(specs["past_conv.0"].init_shape, (1, _CONV_C, _CONV_K))
            self.assertEqual(specs["past_conv.0"].dtype, np.dtype(np.float16))
            self.assertIsNone(specs["past_conv.0"].dynamic_len_axis)
            self.assertEqual(specs["past_recurrent.0"].init_shape, (1, _REC_H, _REC_D, _REC_W))
            self.assertIsNone(specs["past_recurrent.0"].dynamic_len_axis)
            self.assertEqual(
                specs["past_key_values.0.key"].init_shape, (1, _N_KV, 0, _HEAD_DIM)
            )
            self.assertEqual(specs["past_key_values.0.key"].dynamic_len_axis, 2)
            self.assertEqual(specs["past_key_values.0.key"].output_name, "present.0.key")
            self.assertEqual(specs["past_key_values.0.value"].output_name, "present.0.value")

            states = runner.init_states()
            for name, spec in specs.items():
                self.assertEqual(states[name].shape, spec.init_shape)
                self.assertEqual(states[name].dtype, spec.dtype)
                self.assertFalse(np.any(states[name]))

            ids = [3, 7, 9]
            feeds = runner.build_step_feeds(ids, 0, states)
            self.assertEqual(set(feeds), set(specs) | {
                "inputs_embeds",
                "attention_mask",
                "position_ids",
                "num_logits_to_keep",
            })
            expected_emb = self.table[np.asarray(ids, dtype=np.int64)].reshape(1, len(ids), _DIM)
            self.assertEqual(feeds["inputs_embeds"].shape, (1, len(ids), _DIM))
            self.assertEqual(feeds["inputs_embeds"].dtype, np.float32)
            np.testing.assert_array_equal(feeds["inputs_embeds"], expected_emb)
            self.assertEqual(feeds["attention_mask"].shape, (1, len(ids)))
            self.assertEqual(feeds["attention_mask"].dtype, np.int64)
            np.testing.assert_array_equal(feeds["attention_mask"], np.ones((1, len(ids)), dtype=np.int64))
            pos = feeds["position_ids"]
            self.assertEqual(pos.shape, (3, 1, len(ids)))
            self.assertEqual(pos.dtype, np.int64)
            for axis in range(3):
                np.testing.assert_array_equal(pos[axis, 0], np.array([0, 1, 2], dtype=np.int64))
            k_feed = feeds["num_logits_to_keep"]
            self.assertEqual(k_feed.ndim, 0)
            self.assertEqual(k_feed.dtype, np.int64)
            self.assertEqual(int(k_feed), 1)
            for name in specs:
                self.assertIs(feeds[name], states[name])

            # Explicit 3D positions and precomputed inputs_embeds for future image support.
            custom_pos = np.array(
                [[[10, 11, 12]], [[20, 21, 22]], [[30, 31, 32]]], dtype=np.int64
            )
            feeds_custom = runner.build_step_feeds(
                ids, 0, states, position_ids=custom_pos
            )
            np.testing.assert_array_equal(feeds_custom["position_ids"], custom_pos)
            feeds_emb = runner.build_step_feeds(None, 0, states, inputs_embeds=expected_emb)
            np.testing.assert_array_equal(feeds_emb["inputs_embeds"], expected_emb)

            logits, states1 = runner.run_step(ids, 0, states)
            self.assertEqual(logits.shape, (_VOCAB,))
            self.assertEqual(logits.dtype, np.float32)
            self.assertEqual(int(np.argmax(logits)), _NEXT_TOKEN)
            self.assertEqual(states1["past_conv.0"].shape, (1, _CONV_C, _CONV_K))
            self.assertEqual(states1["past_recurrent.0"].shape, (1, _REC_H, _REC_D, _REC_W))
            self.assertEqual(
                states1["past_key_values.0.key"].shape, (1, _N_KV, len(ids), _HEAD_DIM)
            )
            self.assertFalse(np.array_equal(states1["past_conv.0"], states["past_conv.0"]))
            self.assertFalse(
                np.array_equal(states1["past_recurrent.0"], states["past_recurrent.0"])
            )
            # Override with precomputed embeddings produces identical result.
            logits_ov, states1_ov = runner.run_step(None, 0, states, inputs_embeds=expected_emb)
            np.testing.assert_array_equal(logits_ov, logits)
            for name in specs:
                np.testing.assert_array_equal(states1_ov[name], states1[name])

            # Prefill with scalar 0 (all-token logits) still extracts the last token logits.
            logits_all, _ = runner.run_step(ids, 0, states, num_logits_to_keep=0)
            np.testing.assert_array_equal(logits_all, logits)

            # Decode step updates fixed + KV states.
            feeds_dec = runner.build_step_feeds([_NEXT_TOKEN], len(ids), states1)
            self.assertEqual(feeds_dec["attention_mask"].shape, (1, len(ids) + 1))
            np.testing.assert_array_equal(feeds_dec["attention_mask"], np.ones((1, len(ids) + 1), dtype=np.int64))
            dec_pos = feeds_dec["position_ids"]
            self.assertEqual(dec_pos.shape, (3, 1, 1))
            for axis in range(3):
                self.assertEqual(int(dec_pos[axis, 0, 0]), len(ids))
            np.testing.assert_array_equal(
                feeds_dec["inputs_embeds"],
                self.table[np.asarray([_NEXT_TOKEN], dtype=np.int64)].reshape(1, 1, _DIM),
            )
            logits_dec, states2 = runner.run_step([_NEXT_TOKEN], len(ids), states1)
            self.assertEqual(logits_dec.shape, (_VOCAB,))
            self.assertEqual(
                states2["past_key_values.0.key"].shape, (1, _N_KV, len(ids) + 1, _HEAD_DIM)
            )
            self.assertEqual(
                states2["past_key_values.0.value"].shape, (1, _N_KV, len(ids) + 1, _HEAD_DIM)
            )
            self.assertFalse(
                np.array_equal(states2["past_conv.0"], states1["past_conv.0"])
            )

            res = runner.generate(
                "hi",
                max_new_tokens=2,
                temperature=0.0,
                repetition_penalty=1.0,
                raw_prompt=True,
                stream=False,
            )
            self.assertEqual(res["engine"], "onnxruntime")
            self.assertGreaterEqual(res["prompt_tokens"], 1)
            self.assertEqual(res["generated_ids"], [_NEXT_TOKEN, _NEXT_TOKEN])
            self.assertEqual(res["decode_steps"], 1)
            self.assertTrue(isinstance(res["response"], str))

    def test_runner_missing_embed_sidecar_error_and_discovery(self) -> None:
        missing_dir = _write_tiny_bundle(
            self.work / "bundle_missing_embed",
            manifest_embed=False,
            include_embed_file=False,
        )
        with self.assertRaises(FileNotFoundError) as ctx:
            with LitenpuOrtRunner(missing_dir, self.plugin_so, self.uri, intra_op_num_threads=1):
                pass
        self.assertIn("embed", str(ctx.exception).lower())

        # Auto-discovery of embed_tokens*.onnx in the bundle directory.
        auto_dir = _write_tiny_bundle(
            self.work / "bundle_auto_discover",
            manifest_embed=False,
            include_embed_file=True,
            embed_filename="embed_tokens_auto.onnx",
        )
        with LitenpuOrtRunner(auto_dir, self.plugin_so, self.uri, intra_op_num_threads=1) as runner:
            self.assertEqual(runner.embed_mode, "inputs_embeds")
            self.assertEqual(runner.embed_model_path, auto_dir / "embed_tokens_auto.onnx")
            out = runner.embed_token_ids([1, 2])
            self.assertEqual(out.shape, (1, 2, _DIM))
            self.assertEqual(out.dtype, np.float32)
            np.testing.assert_array_equal(out, self.table[np.asarray([1, 2])].reshape(1, 2, _DIM))

        # Robustly pick first input/output even if sidecar names differ.
        alt_dir = _write_tiny_bundle(
            self.work / "bundle_alt_embed_names",
            manifest_embed=True,
            embed_filename="embed_tokens_alt.onnx",
            embed_input_name="token_ids",
            embed_output_name="token_vectors",
        )
        with LitenpuOrtRunner(alt_dir, self.plugin_so, self.uri, intra_op_num_threads=1) as runner:
            emb = runner.embed_token_ids([4, 5, 6])
            self.assertEqual(emb.shape, (1, 3, _DIM))
            np.testing.assert_array_equal(
                emb, self.table[np.asarray([4, 5, 6])].reshape(1, 3, _DIM)
            )

    def test_backend_state_snapshot_rollback_rebuild_and_stats(self) -> None:
        cfg = ChatConfig(
            system_prompt="sys",
            max_new_tokens=2,
            max_context_len=4096,
            temperature=0.0,
            repetition_penalty=1.0,
        )
        with OrtMultiTurnBackend(
            self.bundle, self.plugin_so, self.uri, cfg, intra_op_num_threads=1
        ) as backend:
            snap0 = backend.snapshot()
            self.assertEqual(snap0.keep_len, 0)
            self.assertEqual(snap0.pending_ids, [])
            self.assertEqual(set(snap0.fixed_states), {"past_conv.0", "past_recurrent.0"})
            unpacked_len, unpacked_pending = snap0
            self.assertEqual((unpacked_len, unpacked_pending), (0, []))
            self.assertFalse(backend.can_rollback(snap0))

            t1 = backend.prefill_and_decode([3, 4, 5], stop_strings=(), stream=False)
            self.assertEqual(t1["prefill_new_tokens"], 3)
            self.assertGreater(backend.kv_token_count(), 0)
            cached1 = list(backend.cached_ids)
            pending1 = list(backend.pending_ids)
            kvlen1 = backend.kv_token_count()

            fixed_names = ["past_conv.0", "past_recurrent.0"]
            kv_names = ["past_key_values.0.key", "past_key_values.0.value"]
            fixed1 = {n: backend.past_kv[n].copy() for n in fixed_names}
            kv1 = {n: backend.past_kv[n].copy() for n in kv_names}
            self.assertEqual(kv1["past_key_values.0.key"].shape[2], len(cached1))
            for arr in fixed1.values():
                self.assertTrue(np.any(arr))

            stats = backend.kv_stats()
            expected_bytes = sum(a.nbytes for a in backend.past_kv.values())
            self.assertEqual(stats["kv_tokens"], kvlen1)
            self.assertEqual(stats["kv_cached_tokens"], len(cached1))
            self.assertEqual(
                stats["kv_ram_mib"], round(expected_bytes / (1024 * 1024), 2)
            )
            self.assertEqual(stats["kv_dtype"], "float16")

            snap1 = backend.snapshot()
            self.assertEqual(snap1.keep_len, len(cached1))
            self.assertEqual(snap1.pending_ids, pending1)
            for n in fixed_names:
                np.testing.assert_array_equal(snap1.fixed_states[n], fixed1[n])

            t2 = backend.prefill_and_decode([6, 7], stop_strings=(), stream=False)
            gen2 = list(t2["generated_ids"])
            kvlen2 = backend.kv_token_count()
            fixed2 = {n: backend.past_kv[n].copy() for n in fixed_names}
            kv2 = {n: backend.past_kv[n].copy() for n in kv_names}
            self.assertGreater(kvlen2, kvlen1)
            self.assertTrue(
                any(not np.array_equal(fixed2[n], fixed1[n]) for n in fixed_names)
            )
            self.assertEqual(kv2["past_key_values.0.key"].shape[2], len(backend.cached_ids))

            backend.rollback(snap1)
            self.assertEqual(backend.cached_ids, cached1)
            self.assertEqual(backend.pending_ids, pending1)
            self.assertEqual(backend.kv_token_count(), kvlen1)
            for n in fixed_names:
                np.testing.assert_array_equal(backend.past_kv[n], fixed1[n])
            for n in kv_names:
                np.testing.assert_array_equal(backend.past_kv[n], kv1[n])

            # Replaying turn 2 from restored fixed + KV states is deterministic.
            t2r = backend.prefill_and_decode([6, 7], stop_strings=(), stream=False)
            self.assertEqual(list(t2r["generated_ids"]), gen2)
            self.assertEqual(backend.kv_token_count(), kvlen2)
            for n in fixed_names:
                np.testing.assert_array_equal(backend.past_kv[n], fixed2[n])
            for n in kv_names:
                np.testing.assert_array_equal(backend.past_kv[n], kv2[n])

            # rebuild_from_ids resets states before replaying the full prefix.
            backend.rebuild_from_ids([9, 10, 11, 12])
            self.assertEqual(backend.kv_token_count(), 4)
            self.assertEqual(backend.cached_ids, [9, 10, 11, 12])
            self.assertEqual(backend.pending_ids, [])
            self.assertEqual(
                backend.past_kv["past_key_values.0.key"].shape, (1, _N_KV, 4, _HEAD_DIM)
            )
            fixed_rb = {n: backend.past_kv[n].copy() for n in fixed_names}
            kv_rb = {n: backend.past_kv[n].copy() for n in kv_names}
            # Second call must reset rather than append to the prior state.
            backend.rebuild_from_ids([9, 10, 11, 12])
            self.assertEqual(
                backend.past_kv["past_key_values.0.key"].shape, (1, _N_KV, 4, _HEAD_DIM)
            )
            for n in fixed_names:
                np.testing.assert_array_equal(backend.past_kv[n], fixed_rb[n])
            for n in kv_names:
                np.testing.assert_array_equal(backend.past_kv[n], kv_rb[n])

            backend.reset()
            self.assertEqual(backend.kv_token_count(), 0)
            self.assertEqual(backend.cached_ids, [])
            self.assertEqual(backend.pending_ids, [])
            init_states = backend.runner.init_states()
            for name, init_arr in init_states.items():
                self.assertEqual(backend.past_kv[name].shape, init_arr.shape)
                self.assertEqual(backend.past_kv[name].dtype, init_arr.dtype)
                self.assertFalse(np.any(backend.past_kv[name]))
            self.assertEqual(backend.kv_stats()["kv_tokens"], 0)

    def test_rollback_validation_is_atomic_on_invalid_snapshot(self) -> None:
        cfg = ChatConfig(
            system_prompt="sys",
            max_new_tokens=2,
            max_context_len=4096,
            temperature=0.0,
            repetition_penalty=1.0,
        )
        with OrtMultiTurnBackend(
            self.bundle, self.plugin_so, self.uri, cfg, intra_op_num_threads=1
        ) as backend:
            backend.prefill_and_decode([3, 4, 5], stop_strings=(), stream=False)
            cached_before = list(backend.cached_ids)
            pending_before = list(backend.pending_ids)
            mm_before = list(backend.mm_token_type_ids)
            states_before = {k: v.copy() for k, v in backend.past_kv.items()}

            bad_len = OrtStateSnapshot(
                keep_len=len(cached_before) + 5,
                pending_ids=[],
                fixed_states={k: v.copy() for k, v in states_before.items() if k.startswith("past_conv") or k.startswith("past_recurrent")},
            )
            with self.assertRaises(ValueError):
                backend.rollback(bad_len)
            self.assertEqual(backend.cached_ids, cached_before)
            self.assertEqual(backend.pending_ids, pending_before)
            self.assertEqual(backend.mm_token_type_ids, mm_before)
            for name, arr in states_before.items():
                np.testing.assert_array_equal(backend.past_kv[name], arr)

            # Missing fixed-state snapshot must also reject before slicing KV states.
            bad_fixed = OrtStateSnapshot(
                keep_len=1, pending_ids=[], fixed_states={}
            )
            with self.assertRaises(ValueError):
                backend.rollback(bad_fixed)
            self.assertEqual(backend.cached_ids, cached_before)
            self.assertEqual(backend.pending_ids, pending_before)
            self.assertEqual(backend.mm_token_type_ids, mm_before)
            for name, arr in states_before.items():
                np.testing.assert_array_equal(backend.past_kv[name], arr)

    def test_backend_stop_string_rollback_fixed_state(self) -> None:
        cfg = ChatConfig(
            system_prompt="sys",
            max_new_tokens=4,
            max_context_len=4096,
            temperature=0.0,
            repetition_penalty=1.0,
        )
        with OrtMultiTurnBackend(
            self.bundle, self.plugin_so, self.uri, cfg, intra_op_num_threads=1
        ) as backend:
            stop_text = backend.decode([_NEXT_TOKEN, _NEXT_TOKEN])
            self.assertTrue(stop_text)

            # Reference states right after prefill (max_new_tokens=1 stops before feeding decode token).
            backend.cfg.max_new_tokens = 1
            backend.prefill_and_decode([3, 4, 5], stop_strings=(), stream=False)
            prefill_fixed = {
                n: backend.past_kv[n].copy() for n in ("past_conv.0", "past_recurrent.0")
            }
            prefill_kv = {
                n: backend.past_kv[n].copy()
                for n in ("past_key_values.0.key", "past_key_values.0.value")
            }

            backend.reset()
            backend.cfg.max_new_tokens = 4
            res = backend.prefill_and_decode(
                [3, 4, 5], stop_strings=(stop_text,), stream=False
            )
            self.assertEqual(res["generated_ids"], [])
            self.assertEqual(backend.kv_token_count(), 3)
            self.assertEqual(len(backend.cached_ids), 3)
            self.assertEqual(backend.pending_ids, [])
            for n, arr in prefill_fixed.items():
                np.testing.assert_array_equal(backend.past_kv[n], arr)
            for n, arr in prefill_kv.items():
                np.testing.assert_array_equal(backend.past_kv[n], arr)

    def test_chat_session_undo_retry_and_eviction_hybrid(self) -> None:
        cfg = ChatConfig(
            system_prompt="sys",
            max_new_tokens=2,
            max_context_len=4096,
            temperature=0.0,
            repetition_penalty=1.0,
        )
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink):
            with LitenpuOrtChatSession(
                self.bundle, self.plugin_so, self.uri, config=cfg, intra_op_num_threads=1
            ) as session:
                r1 = session.send("hi", stream=False)
                self.assertEqual(r1["kv_reused_tokens"], 0)
                self.assertGreater(r1["prefill_new_tokens"], 0)
                kv1 = session.kv_token_count
                fixed1 = {
                    n: session.backend.past_kv[n].copy()
                    for n in ("past_conv.0", "past_recurrent.0")
                }

                r2 = session.send("yo", stream=False)
                self.assertGreater(r2["kv_reused_tokens"], 0)
                gen2 = list(r2["generated_ids"])

                events: list[dict] = []
                self.assertTrue(
                    handle_chat_command(
                        "/retry", session, stream=False, quiet_metrics=True, events=events
                    )
                )
                retry_events = [e for e in events if "generated_ids" in e]
                self.assertEqual(len(retry_events), 1)
                self.assertEqual(tuple(retry_events[0]["generated_ids"]), tuple(gen2))
                self.assertEqual(len(session.turns), 2)

                events = []
                self.assertTrue(
                    handle_chat_command(
                        "/undo", session, stream=False, quiet_metrics=True, events=events
                    )
                )
                self.assertEqual(len(session.turns), 1)
                self.assertEqual(session.kv_token_count, kv1)
                for n, arr in fixed1.items():
                    np.testing.assert_array_equal(session.backend.past_kv[n], arr)

                # Sliding-window context eviction with mixed fixed states.
                session.clear()
                session.cfg.max_new_tokens = 1
                session.cfg.max_context_len = 24
                evict_sum = 0
                for i in range(6):
                    r = session.send(
                        f"turn {i} hello world fpga npu tile cache", stream=False
                    )
                    self.assertLessEqual(r["kv_total_tokens"], 24)
                    self.assertGreaterEqual(r["generated_tokens"], 1)
                    evict_sum += r["evicted_turns"]
                self.assertGreaterEqual(evict_sum, 1)
                self.assertIn("past_conv.0", session.backend.past_kv)
                self.assertIn("past_recurrent.0", session.backend.past_kv)


if __name__ == "__main__":
    unittest.main()
