#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 3A tests for Qwen3.5 hybrid-GDN ONNX rewrite/calibration support.

Covers:
  * State-input initialization for `past_conv.*`, `past_recurrent.*`, and 4D
    KV-cache inputs (fixed dims preserved, symbolic batch -> 1, symbolic
    sequence/cache axes -> 0, exact per-input dtype).
  * Rank-3 MRoPE `position_ids [3, B, S]` and scalar `num_logits_to_keep`.
  * `embed_tokens*.onnx` discovery/copying and robust ORT embed execution.
  * A tiny synthetic `inputs_embeds` + hybrid-state Qwen3.5-like ONNX fixture:
    4-output unequal-N group (`64/32/16/16`), 3-output unequal-N group
    (`64/16/16`), retained host LM head, FP16 activations, external-data
    rewrite + copied embed sidecar + manifest field, pure-HW island packages
    (`0` CPU fallback), and ORT CPU + mock plugin load/execution.
  * Deterministic random `inputs_embeds` calibration fallback when no
    `embed_tokens*.onnx` sidecar exists.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import types
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import HardwareConfig, HWFeature, get_build_dir, get_tool_env
from litenpu.software.llm.common.quant_compile import plan_llm_w4_island_shards
from litenpu.software.llm.model.config import LlmConfig
from litenpu.software.llm.export.onnx_exporter import (
    _EmbedTokensRunner,
    _calibrate_via_ort_taps,
    _calibration_position_ids_for_input,
    _calibration_scalar_for_input,
    _discover_linear_candidates,
    _find_embed_tokens_model,
    _initial_state_array_for_input,
    _initial_state_shape_for_input,
    _is_state_input_name,
    rewrite_onnx_llm_bundle,
)
from test.harness.llm_fixtures import (
    ensure_mock_ort_plugin_build,
    quantize_w4_sym_zp8,
    write_minimal_hf_tokenizer,
)


_HIDDEN = 32
_VOCAB = 256


def _tiny_qwen35_config() -> dict:
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": _HIDDEN,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "vocab_size": _VOCAB,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 128,
            "tie_word_embeddings": True,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "hidden_act": "silu",
            "layer_types": ["linear_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 8,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 1,
            "linear_value_head_dim": 8,
            "rope_parameters": {
                "rope_theta": 1000000,
                "partial_rotary_factor": 0.25,
                "mrope_section": [1, 1, 1],
                "mrope_interleaved": True,
            },
        },
    }


def _emit_fp16_nbits_proj(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    rng: np.random.Generator,
    *,
    tag: str,
    x_in: str,
    y_out: str,
    n_dim: int,
    k_dim: int,
) -> None:
    w = rng.normal(0.0, 0.08, size=(n_dim, k_dim)).astype(np.float32)
    b_pack, scales = quantize_w4_sym_zp8(w, block_size=32)
    inits.append(numpy_helper.from_array(b_pack, f"{tag}_B"))
    inits.append(numpy_helper.from_array(scales.astype(np.float16), f"{tag}_S"))
    nodes.append(
        helper.make_node(
            "MatMulNBits",
            [x_in, f"{tag}_B", f"{tag}_S"],
            [y_out],
            name=f"{tag}_nbits",
            domain="com.microsoft",
            K=int(k_dim),
            N=int(n_dim),
            bits=4,
            block_size=32,
        )
    )


def _build_tiny_qwen35_decoder(dst_onnx: Path) -> None:
    """Write a tiny FP16-activation `inputs_embeds` + hybrid-state decoder ONNX."""
    rng = np.random.default_rng(3501)
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []

    nodes.append(helper.make_node("Cast", ["inputs_embeds"], ["x0"], name="cast_in", to=TensorProto.FLOAT16))
    # GDN-style 4-output sibling group with unequal N dims (including N=16).
    _emit_fp16_nbits_proj(nodes, inits, rng, tag="qkv", x_in="x0", y_out="qkv", n_dim=64, k_dim=_HIDDEN)
    _emit_fp16_nbits_proj(nodes, inits, rng, tag="z", x_in="x0", y_out="z", n_dim=32, k_dim=_HIDDEN)
    _emit_fp16_nbits_proj(nodes, inits, rng, tag="b", x_in="x0", y_out="b", n_dim=16, k_dim=_HIDDEN)
    _emit_fp16_nbits_proj(nodes, inits, rng, tag="a", x_in="x0", y_out="a", n_dim=16, k_dim=_HIDDEN)
    nodes.append(helper.make_node("Concat", ["qkv", "z", "b", "a"], ["x1"], axis=-1))

    _emit_fp16_nbits_proj(nodes, inits, rng, tag="mid", x_in="x1", y_out="h32", n_dim=32, k_dim=128)
    # Full-attention-style 3-output sibling group with unequal N dims.
    _emit_fp16_nbits_proj(nodes, inits, rng, tag="q2", x_in="h32", y_out="q2", n_dim=64, k_dim=32)
    _emit_fp16_nbits_proj(nodes, inits, rng, tag="k2", x_in="h32", y_out="k2", n_dim=16, k_dim=32)
    _emit_fp16_nbits_proj(nodes, inits, rng, tag="v2", x_in="h32", y_out="v2", n_dim=16, k_dim=32)
    nodes.append(helper.make_node("Concat", ["q2", "k2", "v2"], ["x3"], axis=-1))

    # Mirror Optimum Qwen3.5 LM head: Slice(-num_logits_to_keep) then MatMulNBits.
    inits.extend([
        numpy_helper.from_array(np.array([0], dtype=np.int64), "unsq_axis0"),
        numpy_helper.from_array(np.array([2147483647], dtype=np.int64), "slice_end"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "slice_axis1"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "slice_step1"),
    ])
    nodes.append(helper.make_node("Neg", ["num_logits_to_keep"], ["nkeep_neg"]))
    nodes.append(helper.make_node("Unsqueeze", ["nkeep_neg", "unsq_axis0"], ["nkeep_start"]))
    nodes.append(
        helper.make_node(
            "Slice", ["x3", "nkeep_start", "slice_end", "slice_axis1", "slice_step1"], ["x3_last"]
        )
    )
    # Retained host LM head (N=vocab, skipped by decoder offload discovery).
    _emit_fp16_nbits_proj(nodes, inits, rng, tag="lm_head", x_in="x3_last", y_out="logits", n_dim=_VOCAB, k_dim=96)

    # Hybrid GDN state passthroughs (host ops remain untouched by rewrite).
    nodes.append(helper.make_node("Identity", ["past_conv.0"], ["present_conv.0"]))
    nodes.append(helper.make_node("Identity", ["past_recurrent.0"], ["present_recurrent.0"]))
    nodes.append(helper.make_node("Identity", ["past_key_values.0.key"], ["present.0.key"]))
    nodes.append(helper.make_node("Identity", ["past_key_values.0.value"], ["present.0.value"]))

    inputs = [
        helper.make_tensor_value_info("inputs_embeds", TensorProto.FLOAT, ["batch_size", "sequence_length", _HIDDEN]),
        helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch_size", "total_sequence_length"]),
        helper.make_tensor_value_info("position_ids", TensorProto.INT64, [3, "batch_size", "sequence_length"]),
        helper.make_tensor_value_info("num_logits_to_keep", TensorProto.INT64, []),
        helper.make_tensor_value_info("past_conv.0", TensorProto.FLOAT16, ["batch_size", 8, 3]),
        helper.make_tensor_value_info("past_recurrent.0", TensorProto.FLOAT16, ["batch_size", 1, 4, 4]),
        helper.make_tensor_value_info("past_key_values.0.key", TensorProto.FLOAT16, ["batch_size", 1, "past_sequence_length", 16]),
        helper.make_tensor_value_info("past_key_values.0.value", TensorProto.FLOAT16, ["batch_size", 1, "past_sequence_length", 16]),
    ]
    outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT16, ["batch_size", "num_logits_to_keep", _VOCAB]),
        helper.make_tensor_value_info("present_conv.0", TensorProto.FLOAT16, ["batch_size", 8, 3]),
        helper.make_tensor_value_info("present_recurrent.0", TensorProto.FLOAT16, ["batch_size", 1, 4, 4]),
        helper.make_tensor_value_info("present.0.key", TensorProto.FLOAT16, ["batch_size", 1, "past_sequence_length", 16]),
        helper.make_tensor_value_info("present.0.value", TensorProto.FLOAT16, ["batch_size", 1, "past_sequence_length", 16]),
    ]
    graph = helper.make_graph(nodes, "tiny_qwen35_like", inputs, outputs, initializer=inits)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    )
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    ext = dst_onnx.name + "_data"
    ext_path = dst_onnx.parent / ext
    if ext_path.exists():
        ext_path.unlink()
    onnx.save_model(
        model,
        str(dst_onnx),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=ext,
        size_threshold=64,
    )


def _build_tiny_embed_tokens(dst_onnx: Path) -> None:
    """Write a tiny Qwen3.5-like `embed_tokens_q4f16.onnx` with external data."""
    rng = np.random.default_rng(3502)
    table = rng.normal(0.0, 0.05, size=(_VOCAB, _HIDDEN)).astype(np.float32)
    nodes = [
        helper.make_node("Gather", ["embed_table", "input_ids"], ["emb_raw"], axis=0),
        helper.make_node("Cast", ["emb_raw"], ["inputs_embeds"], to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_embed_tokens",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch_size", "sequence_length"])],
        [helper.make_tensor_value_info("inputs_embeds", TensorProto.FLOAT, ["batch_size", "sequence_length", _HIDDEN])],
        initializer=[numpy_helper.from_array(table, "embed_table")],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    ext = dst_onnx.name + "_data"
    ext_path = dst_onnx.parent / ext
    if ext_path.exists():
        ext_path.unlink()
    onnx.save_model(
        model,
        str(dst_onnx),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=ext,
        size_threshold=64,
    )


def _write_tiny_qwen35_source(src_dir: Path, *, with_embed: bool) -> Path:
    if src_dir.exists():
        shutil.rmtree(src_dir)
    src_dir.mkdir(parents=True)
    (src_dir / "config.json").write_text(json.dumps(_tiny_qwen35_config(), indent=2), encoding="utf-8")
    (src_dir / "generation_config.json").write_text(json.dumps({"eos_token_id": 2}), encoding="utf-8")
    write_minimal_hf_tokenizer(src_dir, vocab_size=_VOCAB)
    decoder = src_dir / "onnx" / "decoder_model_merged_q4f16.onnx"
    _build_tiny_qwen35_decoder(decoder)
    if with_embed:
        _build_tiny_embed_tokens(src_dir / "onnx" / "embed_tokens_q4f16.onnx")
    return decoder


class TestQwen35RewriteHelpers(unittest.TestCase):
    def test_state_input_initialization_shapes_and_dtypes(self) -> None:
        cases = [
            ("past_conv.0", "tensor(float16)", ["batch_size", 6144, 3], (1, 6144, 3), np.float16),
            (
                "past_recurrent.0",
                "tensor(float16)",
                ["batch_size", 16, 128, 128],
                (1, 16, 128, 128),
                np.float16,
            ),
            (
                "past_key_values.3.key",
                "tensor(float16)",
                ["batch_size", 2, "past_sequence_length", 256],
                (1, 2, 0, 256),
                np.float16,
            ),
            (
                "past_key_values.3.value",
                "tensor(float16)",
                ["batch_size", 2, "past_sequence_length", 256],
                (1, 2, 0, 256),
                np.float16,
            ),
            (
                "past_key_values.0.key",
                "tensor(float)",
                ["batch_size", 4, "past_sequence_length", 64],
                (1, 4, 0, 64),
                np.float32,
            ),
            ("conv_state", "tensor(int32)", ["batch_size", 3, "seq_len"], (1, 3, 0), np.int32),
        ]
        for name, ort_type, shape, exp_shape, exp_dtype in cases:
            arr = _initial_state_array_for_input(
                types.SimpleNamespace(name=name, type=ort_type, shape=shape),
                fallback_n_kv=4,
                fallback_head_dim=64,
            )
            self.assertEqual(arr.shape, exp_shape, name)
            self.assertEqual(arr.dtype, exp_dtype, name)
            self.assertTrue(np.all(arr == 0), name)

        # Symbolic dims: batch-like -> 1, dynamic length -> 0, fixed preserved.
        self.assertEqual(
            _initial_state_shape_for_input("past_conv.0", ["batch", 512, 3]),
            [1, 512, 3],
        )
        self.assertEqual(
            _initial_state_shape_for_input("past_key_values.0.key", ["batch", 8, "past_seq_len", 128]),
            [1, 8, 0, 128],
        )
        # Missing metadata falls back to KV geometry for 4D past_key* inputs.
        self.assertEqual(
            _initial_state_shape_for_input(
                "past_key_values.0.key", [None, None, None, None], fallback_n_kv=4, fallback_head_dim=64
            ),
            [1, 4, 0, 64],
        )
        self.assertEqual(
            _initial_state_shape_for_input("past_conv.0", [None, 6144, 3]),
            [1, 6144, 3],
        )
        self.assertTrue(_is_state_input_name("past_conv.0"))
        self.assertTrue(_is_state_input_name("past_recurrent.0"))
        self.assertTrue(_is_state_input_name("past_key_values.3.key"))
        self.assertTrue(_is_state_input_name("conv_state"))
        self.assertFalse(_is_state_input_name("inputs_embeds"))
        self.assertFalse(_is_state_input_name("attention_mask"))
        self.assertFalse(_is_state_input_name("position_ids"))
        self.assertFalse(_is_state_input_name("num_logits_to_keep"))

    def test_position_ids_rank2_and_rank3_mrope(self) -> None:
        p2 = _calibration_position_ids_for_input(
            5, types.SimpleNamespace(type="tensor(int64)", shape=["batch_size", "sequence_length"])
        )
        self.assertEqual(p2.shape, (1, 5))
        self.assertEqual(p2.dtype, np.int64)
        np.testing.assert_array_equal(p2[0], np.arange(5, dtype=np.int64))

        p3 = _calibration_position_ids_for_input(
            5, types.SimpleNamespace(type="tensor(int64)", shape=[3, "batch_size", "sequence_length"])
        )
        self.assertEqual(p3.shape, (3, 1, 5))
        self.assertEqual(p3.dtype, np.int64)
        for axis_i in range(3):
            np.testing.assert_array_equal(p3[axis_i, 0], np.arange(5, dtype=np.int64))

        # Symbolic first axis on a 3D position_ids input defaults to 3 MRoPE axes.
        p3_sym = _calibration_position_ids_for_input(
            4, types.SimpleNamespace(type="tensor(int32)", shape=["axes", "batch_size", "sequence_length"])
        )
        self.assertEqual(p3_sym.shape, (3, 1, 4))
        self.assertEqual(p3_sym.dtype, np.int32)

    def test_scalar_num_logits_feed(self) -> None:
        scalar = _calibration_scalar_for_input(
            1, types.SimpleNamespace(type="tensor(int64)", shape=[])
        )
        self.assertEqual(scalar.shape, ())
        self.assertEqual(scalar.dtype, np.int64)
        self.assertEqual(int(scalar), 1)

        vec = _calibration_scalar_for_input(
            1, types.SimpleNamespace(type="tensor(int32)", shape=[1])
        )
        self.assertEqual(vec.shape, (1,))
        self.assertEqual(vec.dtype, np.int32)
        self.assertEqual(int(vec[0]), 1)

    def test_embed_tokens_discovery_and_runner_robustness(self) -> None:
        work = Path(get_build_dir()) / "test_llm_qwen35_rewrite" / "helper_embed"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        nested = work / "src" / "onnx" / "embed_tokens_q4f16.onnx"
        nested.parent.mkdir(parents=True)
        nested.write_bytes(b"placeholder")
        root_other = work / "src" / "embed_tokens.onnx"
        root_other.write_bytes(b"placeholder")
        found = _find_embed_tokens_model([work / "src" / "onnx", work / "src"], model_stem="decoder_model_merged_q4f16")
        self.assertEqual(found, nested)
        self.assertIsNone(_find_embed_tokens_model([work / "empty_dir"]))

        # Tiny embed model with non-default input/output names and FP16 output.
        rng = np.random.default_rng(7)
        table = rng.normal(0.0, 0.2, size=(32, 4)).astype(np.float16)
        embed_path = work / "odd_embed.onnx"
        graph = helper.make_graph(
            [helper.make_node("Gather", ["table", "tokens"], ["h"], axis=0)],
            "odd_embed",
            [helper.make_tensor_value_info("tokens", TensorProto.INT32, ["batch_size", "sequence_length"])],
            [helper.make_tensor_value_info("h", TensorProto.FLOAT16, ["batch_size", "sequence_length", 4])],
            initializer=[numpy_helper.from_array(table, "table")],
        )
        onnx.save_model(
            helper.make_model(
                graph,
                opset_imports=[helper.make_opsetid("", 21)],
                ir_version=10,
            ),
            str(embed_path),
        )
        runner = _EmbedTokensRunner(embed_path)
        out = runner.embed([1, 4, 9], hidden_size=4, target_dtype=np.float32)
        self.assertEqual(out.shape, (1, 3, 4))
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out[0], table[[1, 4, 9]].astype(np.float32))


class TestQwen35RewriteEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.work = Path(get_build_dir()) / "test_llm_qwen35_rewrite"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.decoder_embed = _write_tiny_qwen35_source(cls.work / "src_with_embed", with_embed=True)
        cls.decoder_noembed = _write_tiny_qwen35_source(cls.work / "src_no_embed", with_embed=False)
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

    def test_synthetic_qwen35_rewrite_with_embed_sidecar_and_ort_load(self) -> None:
        out_dir = self.work / "bundle_tiny_with_embed"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            man = rewrite_onnx_llm_bundle(
                self.decoder_embed,
                self.hw_cfg,
                out_dir,
                prefill_m=32,
                workers=2,
                max_calib_prompts=2,
                max_calib_tokens=4,
            )
        log = buf.getvalue()
        self.assertIn("calibration inputs_embeds via embed model", log)
        self.assertIn("copied embed sidecar", log)
        self.assertEqual(man["total_offloaded_projections"], 8)
        self.assertEqual(man["total_fused_islands"], 3)
        self.assertEqual(man["total_cpu_fallback_steps"], 0)
        self.assertEqual(man["embed_tokens_model"], "embed_tokens_q4f16.onnx")
        self.assertEqual(
            [[o["out_dim"] for o in rec["outputs"]] for rec in man["islands"]],
            [[64, 32, 16, 16], [32], [64, 16, 16]],
        )

        for fname in (
            "model.onnx",
            "model.onnx.data",
            "tokenizer.json",
            "tokenizer_config.json",
            "config.json",
            "genai_config.json",
            "llm_manifest.json",
            "embed_tokens_q4f16.onnx",
            "embed_tokens_q4f16.onnx_data",
        ):
            self.assertTrue((out_dir / fname).is_file(), f"missing bundle file {fname}")

        m_out = onnx.load(str(out_dir / "model.onnx"), load_external_data=False)
        op_types = [n.op_type for n in m_out.graph.node]
        self.assertEqual(op_types.count("LiteNPUSubgraph"), 3)
        # Only the retained host LM head remains as a MatMulNBits node.
        self.assertEqual(op_types.count("MatMulNBits"), 1)
        in_names = [i.name for i in m_out.graph.input]
        for nm in (
            "inputs_embeds",
            "attention_mask",
            "position_ids",
            "num_logits_to_keep",
            "past_conv.0",
            "past_recurrent.0",
            "past_key_values.0.key",
            "past_key_values.0.value",
        ):
            self.assertIn(nm, in_names)
        out_names = [o.name for o in m_out.graph.output]
        for nm in ("logits", "present_conv.0", "present_recurrent.0", "present.0.key", "present.0.value"):
            self.assertIn(nm, out_names)
        genai_cfg = json.loads((out_dir / "genai_config.json").read_text(encoding="utf-8"))
        # Flat text-decoder bundle: GenAI 0.20 expects `qwen3_5_text` (not the
        # multimodal package type `qwen3_5`) and graph-accurate inputs_embeds /
        # hybrid state templates (never a nonexistent `input_ids` mapping).
        self.assertEqual(genai_cfg["model"]["type"], "qwen3_5_text")
        genai_inputs = genai_cfg["model"]["decoder"]["inputs"]
        self.assertEqual(genai_inputs["inputs_embeds"], "inputs_embeds")
        self.assertNotIn("input_ids", genai_inputs)
        self.assertEqual(genai_inputs["past_conv_names"], "past_conv.%d")
        self.assertEqual(genai_inputs["past_recurrent_names"], "past_recurrent.%d")
        genai_outputs = genai_cfg["model"]["decoder"]["outputs"]
        self.assertEqual(genai_outputs["present_conv_names"], "present_conv.%d")
        self.assertEqual(genai_outputs["present_recurrent_names"], "present_recurrent.%d")

        if shutil.which("gcc") is None or shutil.which("make") is None:
            self.skipTest("gcc/make unavailable for ORT mock plugin load check")
        plugin_so = ensure_mock_ort_plugin_build() / "liblitenpu_ort.so"
        worker = (
            "import json, os, sys, numpy as np, onnxruntime as ort\n"
            "from pathlib import Path\n"
            "bdir, plug = Path(sys.argv[1]), Path(sys.argv[2])\n"
            "man = json.loads((bdir / 'llm_manifest.json').read_text())\n"
            "emb_path = bdir / man['embed_tokens_model']\n"
            "assert emb_path.is_file()\n"
            "es = ort.InferenceSession(str(emb_path), providers=['CPUExecutionProvider'])\n"
            "ids = np.array([[5, 9, 17, 3]], dtype=np.int64)\n"
            "emb_out = es.run(None, {es.get_inputs()[0].name: ids})[0]\n"
            "assert emb_out.shape == (1, 4, 32), emb_out.shape\n"
            "os.environ['LITENPU_DEVICE_URI'] = 'mock://1?features=15&onchip_kb=64'\n"
            "os.environ['LITENPU_ORT_PKG_DIR'] = str(bdir / 'pkgs')\n"
            "so = ort.SessionOptions()\n"
            "so.register_custom_ops_library(str(plug))\n"
            "sess = ort.InferenceSession(str(bdir / 'model.onnx'), sess_options=so, providers=['CPUExecutionProvider'])\n"
            "feeds = {\n"
            "    'inputs_embeds': emb_out.astype(np.float32),\n"
            "    'attention_mask': np.ones((1, 4), dtype=np.int64),\n"
            "    'position_ids': np.repeat(np.arange(4, dtype=np.int64).reshape(1, 1, 4), 3, axis=0),\n"
            "    'num_logits_to_keep': np.asarray(1, dtype=np.int64),\n"
            "    'past_conv.0': np.zeros((1, 8, 3), dtype=np.float16),\n"
            "    'past_recurrent.0': np.zeros((1, 1, 4, 4), dtype=np.float16),\n"
            "    'past_key_values.0.key': np.zeros((1, 1, 0, 16), dtype=np.float16),\n"
            "    'past_key_values.0.value': np.zeros((1, 1, 0, 16), dtype=np.float16),\n"
            "}\n"
            "outs = sess.run(None, feeds)\n"
            "names = [o.name for o in sess.get_outputs()]\n"
            "logits = outs[names.index('logits')]\n"
            "assert logits.shape == (1, 1, 256), logits.shape\n"
            "assert np.isfinite(logits.astype(np.float32)).all()\n"
            "assert outs[names.index('present_conv.0')].shape == (1, 8, 3)\n"
            "assert outs[names.index('present_recurrent.0')].shape == (1, 1, 4, 4)\n"
            "print('QWEN35_TINY_ORT_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(out_dir), str(plugin_so)],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"synthetic Qwen3.5 ORT load failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("QWEN35_TINY_ORT_OK", proc.stdout)

    def test_synthetic_qwen35_calibration_random_fallback_without_embed(self) -> None:
        out_dir = self.work / "bundle_tiny_no_embed"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            man = rewrite_onnx_llm_bundle(
                self.decoder_noembed,
                self.hw_cfg,
                out_dir,
                prefill_m=16,
                workers=1,
                max_calib_prompts=1,
                max_calib_tokens=4,
            )
        log = buf.getvalue()
        self.assertIn("no embed_tokens*.onnx found", log)
        self.assertIn("using deterministic random inputs_embeds", log)
        self.assertNotIn("embed_tokens_model", man)
        self.assertEqual(man["total_offloaded_projections"], 8)
        self.assertEqual(man["total_fused_islands"], 3)
        self.assertEqual(man["total_cpu_fallback_steps"], 0)
        self.assertFalse((out_dir / "embed_tokens_q4f16.onnx").exists())

    def test_four_output_shard_plan_preserves_n16_dims(self) -> None:
        nblocks = 1
        specs = []
        for tag, n_dim in (("qkv", 64), ("z", 32), ("b", 16), ("a", 16)):
            specs.append((
                tag,
                np.zeros((n_dim, nblocks, 16), dtype=np.uint8),
                np.ones((n_dim * nblocks,), dtype=np.float32),
                None,
                n_dim,
                32,
                32,
                0.1,
            ))
        shard_specs = plan_llm_w4_island_shards(
            specs,
            tile_n=16,
            num_shards=2,
            min_out_channels=1,
            min_macs=1,
            prefer_sibling_split=False,
        )
        self.assertEqual(len(shard_specs), 2)
        covered: dict[int, int] = {}
        for s_projs, s_binds in shard_specs:
            self.assertTrue(s_projs)
            self.assertEqual(len(s_projs), len(s_binds))
            for proj, binding in zip(s_projs, s_binds):
                width = int(binding.slice_extent) if binding.slice_extent > 0 else int(proj[4])
                covered[binding.node_out_idx] = covered.get(binding.node_out_idx, 0) + width
        self.assertEqual(covered, {0: 64, 1: 32, 2: 16, 3: 16})

    def test_calibration_scales_are_positive_and_float16_tapped(self) -> None:
        onnx_path = self.decoder_noembed
        model = onnx.load(str(onnx_path), load_external_data=False)
        init_map = {t.name: t for t in model.graph.initializer}
        search = [onnx_path.parent, onnx_path.parent.parent]
        cfg = LlmConfig.from_hf_dict(_tiny_qwen35_config())
        cands, dense_head = _discover_linear_candidates(model.graph, init_map, onnx_path.parent)
        self.assertIsNone(dense_head)
        self.assertEqual(len(cands), 8)
        out_dir = self.work / "calib_only_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            scales, elem_types = _calibrate_via_ort_taps(
                model,
                onnx_path,
                out_dir,
                cands,
                init_map,
                cfg,
                search,
                max_calib_prompts=1,
                max_calib_tokens=4,
            )
        self.assertIn("using deterministic random inputs_embeds", buf.getvalue())
        self.assertEqual(set(scales), {c.y_out for c in cands})
        for y_out, sc in scales.items():
            self.assertGreater(sc, 0.0, y_out)
            self.assertTrue(np.isfinite(sc), y_out)
        for c in cands:
            self.assertEqual(elem_types.get(c.y_out), TensorProto.FLOAT16)
            self.assertEqual(elem_types.get(c.x_in), TensorProto.FLOAT16)


if __name__ == "__main__":
    unittest.main()
