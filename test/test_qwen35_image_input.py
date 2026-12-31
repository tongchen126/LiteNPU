#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 6B tests for Qwen3.5 image input (preprocess, MRoPE, runner, sidecar).

Self-contained: tiny synthetic ONNX fixtures (embed, vision encoder, hybrid
decoder) and an offline BPE tokenizer with Qwen3.5 chat/image special tokens.
No large model assets or hardware are required.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
from pathlib import Path
import shutil
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import HardwareConfig, HWFeature, get_build_dir
from litenpu.software.llm.backend.ort import (
    LitenpuOrtRunner,
    build_text_position_ids,
)
from litenpu.software.llm.common.tokenizer import (
    IMAGE_CONTENT_PLACEHOLDER,
    detect_chat_template,
    encode_hf_ids,
    format_chat_prompt,
    load_hf_tokenizer,
)
from litenpu.software.llm.frontend.cli import (
    CliLlmFrontend,
    build_unified_arg_parser,
)
from litenpu.software.llm.model import qwen35_vision as qv
from litenpu.software.llm.export.onnx_exporter import (
    _copy_onnx_sidecar_with_external_data,
    _find_vision_encoder_model,
    rewrite_onnx_llm_bundle,
)
from test.harness.llm_fixtures import (
    build_synthetic_onnx_llm,
    ensure_mock_ort_plugin_build,
    write_minimal_hf_tokenizer,
)


_REPO_ROOT = Path(__file__).resolve().parent.parent

# Tiny test tokenizer special IDs (must match the tiny bundle manifest).
_IM_START_ID = 250
_IM_END_ID = 251
_VISION_START_ID = 252
_IMAGE_PAD_ID = 253
_VISION_END_ID = 254
_END_OF_TEXT_ID = 255
_THINK_ID = 248
_THINK_END_ID = 249
_VOCAB = 256
_HIDDEN = 8
_NEXT_TOKEN_ID = 5

_TINY_CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is true %}"
    "{{- '<think>\\n' }}"
    "{%- else %}"
    "{{- '<think>\\n\\n</think>\\n\\n' }}"
    "{%- endif %}"
    "{%- endif %}"
)


def _work_root() -> Path:
    return Path(get_build_dir()) / "test_qwen35_image_input"


def _write_tiny_tokenizer(dst_dir: Path) -> None:
    """Write a tiny BPE tokenizer with Qwen3.5 vision/chat special tokens."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {"<unk>": 0, "<s>": 1, "</s>": 2}
    idx = 3
    chars = (
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
        "_.,!?:;/<>|-'\"()[]"
    )
    for ch in chars:
        if ch not in vocab:
            vocab[ch] = idx
            idx += 1
    for bl_ch in ("\u0120", "\u010a"):
        if bl_ch not in vocab:
            vocab[bl_ch] = idx
            idx += 1
    for i in range(idx, _THINK_ID):
        if i < _VOCAB:
            vocab[f"t{i}"] = i
    specials = {
        _THINK_ID: "<think>",
        _THINK_END_ID: "</think>",
        _IM_START_ID: "<|im_start|>",
        _IM_END_ID: "<|im_end|>",
        _VISION_START_ID: "<|vision_start|>",
        _IMAGE_PAD_ID: "<|image_pad|>",
        _VISION_END_ID: "<|vision_end|>",
        _END_OF_TEXT_ID: "<|endoftext|>",
    }
    for i, token in specials.items():
        vocab[token] = i
    added_tokens = [
        {
            "id": i,
            "content": token,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for i, token in [(0, "<unk>"), (1, "<s>"), (2, "</s>"), *specials.items()]
    ]
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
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
                "tokenizer_class": "Tokenizer",
                "bos_token": None,
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "image_token": "<|image_pad|>",
                "vision_bos_token": "<|vision_start|>",
                "vision_eos_token": "<|vision_end|>",
                "chat_template": _TINY_CHAT_TEMPLATE,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _write_tiny_processor_configs(dst_dir: Path) -> None:
    size = {"shortest_edge": 1024, "longest_edge": 65536}
    processor = {
        "processor_class": "Qwen3VLProcessor",
        "image_processor": {
            "image_processor_type": "Qwen2VLImageProcessorFast",
            "data_format": "channels_first",
            "do_convert_rgb": True,
            "do_normalize": True,
            "do_rescale": True,
            "do_resize": True,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "merge_size": 2,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "resample": 3,
            "rescale_factor": 1.0 / 255.0,
            "size": size,
        },
    }
    preprocessor = {
        "processor_class": "Qwen3VLProcessor",
        "image_processor_type": "Qwen2VLImageProcessorFast",
        "size": size,
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
    }
    (dst_dir / "processor_config.json").write_text(
        json.dumps(processor, indent=2), encoding="utf-8"
    )
    (dst_dir / "preprocessor_config.json").write_text(
        json.dumps(preprocessor, indent=2), encoding="utf-8"
    )


def _build_tiny_vision_onnx(
    path: Path,
    *,
    in_dim: int = 1536,
    out_dim: int = _HIDDEN,
    external_data: bool = False,
) -> Path:
    """Synthetic vision encoder matching [P,1536]+[N,3] -> [N/4,out_dim] contract."""
    group_dim = 4 * int(in_dim)
    inits = [
        numpy_helper.from_array(
            np.zeros((1, int(out_dim)), dtype=np.float32), "zero_bias"
        ),
    ]
    nodes = [
        helper.make_node(
            "Constant", [], ["idx0"], value=numpy_helper.from_array(np.array(0, dtype=np.int64))
        ),
        helper.make_node(
            "Constant", [], ["axes0"], value=numpy_helper.from_array(np.array([0], dtype=np.int64))
        ),
        helper.make_node(
            "Constant", [], ["four"], value=numpy_helper.from_array(np.array([4], dtype=np.int64))
        ),
        helper.make_node(
            "Constant",
            [],
            ["group_dim"],
            value=numpy_helper.from_array(np.array([group_dim], dtype=np.int64)),
        ),
        helper.make_node(
            "Constant",
            [],
            ["slice_start"],
            value=numpy_helper.from_array(np.array([0], dtype=np.int64)),
        ),
        helper.make_node(
            "Constant",
            [],
            ["slice_end"],
            value=numpy_helper.from_array(np.array([int(out_dim)], dtype=np.int64)),
        ),
        helper.make_node(
            "Constant",
            [],
            ["slice_axis"],
            value=numpy_helper.from_array(np.array([1], dtype=np.int64)),
        ),
        helper.make_node("Shape", ["pixel_values"], ["pv_shape"]),
        helper.make_node("Gather", ["pv_shape", "idx0"], ["pv_rows"], axis=0),
        helper.make_node("Unsqueeze", ["pv_rows", "axes0"], ["pv_rows_vec"]),
        helper.make_node("Div", ["pv_rows_vec", "four"], ["n_vec"]),
        helper.make_node("Concat", ["n_vec", "group_dim"], ["new_shape"], axis=0),
        helper.make_node("Reshape", ["pixel_values", "new_shape"], ["grouped"]),
        helper.make_node(
            "Slice",
            ["grouped", "slice_start", "slice_end", "slice_axis"],
            ["features_sliced"],
        ),
        helper.make_node("Add", ["features_sliced", "zero_bias"], ["image_features"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_vision_encoder",
        [
            helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, ["num_patches", in_dim]),
            helper.make_tensor_value_info("image_grid_thw", TensorProto.INT64, ["num_images", 3]),
        ],
        [
            helper.make_tensor_value_info(
                "image_features", TensorProto.FLOAT, ["num_features", int(out_dim)]
            )
        ],
        initializer=inits,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    if external_data:
        onnx.save_model(
            model,
            str(path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=f"{path.name}_data",
            size_threshold=16,
        )
    else:
        onnx.save(model, str(path))
    return path


def _build_tiny_embed_onnx(path: Path, table: np.ndarray) -> Path:
    graph = helper.make_graph(
        [helper.make_node("Gather", ["embed_table", "input_ids"], ["inputs_embeds"], axis=0)],
        "tiny_embed",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch_size", "sequence_length"])],
        [
            helper.make_tensor_value_info(
                "inputs_embeds",
                TensorProto.FLOAT,
                ["batch_size", "sequence_length", int(table.shape[1])],
            )
        ],
        initializer=[numpy_helper.from_array(table.astype(np.float32), "embed_table")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _build_tiny_decoder_onnx(path: Path) -> Path:
    """Tiny hybrid-state `inputs_embeds` decoder with rank-3 MRoPE positions."""
    n_kv, head_dim = 1, 2
    conv_c, conv_k = 2, 2
    rec_h, rec_d, rec_w = 1, 2, 2
    w_lm = np.zeros((_HIDDEN, _VOCAB), dtype=np.float32)
    logits_bias = np.zeros((_VOCAB,), dtype=np.float32)
    logits_bias[_NEXT_TOKEN_ID] = 1.0
    rng = np.random.default_rng(6)
    w_conv = rng.normal(0.0, 0.05, size=(_HIDDEN, conv_c * conv_k)).astype(np.float16)
    w_rec = rng.normal(0.0, 0.05, size=(_HIDDEN, rec_h * rec_d * rec_w)).astype(np.float16)
    w_k = rng.normal(0.0, 0.05, size=(_HIDDEN, n_kv * head_dim)).astype(np.float16)
    w_v = rng.normal(0.0, 0.05, size=(_HIDDEN, n_kv * head_dim)).astype(np.float16)
    inits = [
        numpy_helper.from_array(w_lm, "W_lm"),
        numpy_helper.from_array(logits_bias, "logits_bias"),
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), "zero_f32"),
        numpy_helper.from_array(w_conv, "W_conv"),
        numpy_helper.from_array(w_rec, "W_rec"),
        numpy_helper.from_array(w_k, "W_k"),
        numpy_helper.from_array(w_v, "W_v"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "axes_0"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axes_1"),
        numpy_helper.from_array(np.array([0, 1, 2], dtype=np.int64), "axes_012"),
        numpy_helper.from_array(np.array([2147483647], dtype=np.int64), "int_max"),
        numpy_helper.from_array(np.array([n_kv, head_dim], dtype=np.int64), "kv_tail"),
        numpy_helper.from_array(
            np.array([1, conv_c, conv_k], dtype=np.int64), "conv_shape"
        ),
        numpy_helper.from_array(
            np.array([1, rec_h, rec_d, rec_w], dtype=np.int64), "rec_shape"
        ),
        numpy_helper.from_array(np.array(0, dtype=np.int64), "idx0"),
        numpy_helper.from_array(np.array(1, dtype=np.int64), "idx1"),
    ]
    nodes = [
        helper.make_node("Neg", ["num_logits_to_keep"], ["neg_k"]),
        helper.make_node("Unsqueeze", ["neg_k", "axes_0"], ["starts"]),
        helper.make_node("MatMul", ["inputs_embeds", "W_lm"], ["logits_emb"]),
        helper.make_node("Add", ["logits_emb", "logits_bias"], ["logits_bias_full"]),
        helper.make_node("Cast", ["position_ids"], ["pos_f32"], to=TensorProto.FLOAT),
        helper.make_node(
            "ReduceSum", ["pos_f32", "axes_012"], ["pos_sum"], keepdims=0
        ),
        helper.make_node("Mul", ["pos_sum", "zero_f32"], ["pos_scaled"]),
        helper.make_node("Add", ["logits_bias_full", "pos_scaled"], ["logits_full"]),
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
        helper.make_node(
            "Concat", ["past_key_values.0.key", "k_new"], ["present.0.key"], axis=2
        ),
        helper.make_node(
            "Concat", ["past_key_values.0.value", "v_new"], ["present.0.value"], axis=2
        ),
    ]
    inputs = [
        helper.make_tensor_value_info(
            "inputs_embeds", TensorProto.FLOAT, ["batch_size", "sequence_length", _HIDDEN]
        ),
        helper.make_tensor_value_info(
            "attention_mask", TensorProto.INT64, ["batch_size", "total_sequence_length"]
        ),
        helper.make_tensor_value_info(
            "position_ids", TensorProto.INT64, [3, "batch_size", "sequence_length"]
        ),
        helper.make_tensor_value_info("num_logits_to_keep", TensorProto.INT64, []),
        helper.make_tensor_value_info(
            "past_conv.0", TensorProto.FLOAT16, ["batch_size", conv_c, conv_k]
        ),
        helper.make_tensor_value_info(
            "past_recurrent.0",
            TensorProto.FLOAT16,
            ["batch_size", rec_h, rec_d, rec_w],
        ),
        helper.make_tensor_value_info(
            "past_key_values.0.key",
            TensorProto.FLOAT16,
            ["batch_size", n_kv, "past_sequence_length", head_dim],
        ),
        helper.make_tensor_value_info(
            "past_key_values.0.value",
            TensorProto.FLOAT16,
            ["batch_size", n_kv, "past_sequence_length", head_dim],
        ),
    ]
    outputs = [
        helper.make_tensor_value_info(
            "logits", TensorProto.FLOAT, ["batch_size", "num_logits_to_keep", _VOCAB]
        ),
        helper.make_tensor_value_info(
            "present_conv.0", TensorProto.FLOAT16, ["batch_size", conv_c, conv_k]
        ),
        helper.make_tensor_value_info(
            "present_recurrent.0",
            TensorProto.FLOAT16,
            ["batch_size", rec_h, rec_d, rec_w],
        ),
        helper.make_tensor_value_info(
            "present.0.key",
            TensorProto.FLOAT16,
            ["batch_size", n_kv, "total_sequence_length", head_dim],
        ),
        helper.make_tensor_value_info(
            "present.0.value",
            TensorProto.FLOAT16,
            ["batch_size", n_kv, "total_sequence_length", head_dim],
        ),
    ]
    graph = helper.make_graph(nodes, "tiny_hybrid_image_decoder", inputs, outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _embedding_table() -> np.ndarray:
    table = np.zeros((_VOCAB, _HIDDEN), dtype=np.float32)
    for tok in range(_VOCAB):
        for d in range(_HIDDEN):
            table[tok, d] = 0.05 * ((tok % 31) + 1) + 0.01 * d
    return table


def _write_tiny_bundle(bundle_dir: Path) -> tuple[Path, Path]:
    """Create tiny bundle + a 64x64 RGB PNG; return (bundle_dir, image_path)."""
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True)
    _write_tiny_tokenizer(bundle_dir)
    _write_tiny_processor_configs(bundle_dir)
    table = _embedding_table()
    _build_tiny_embed_onnx(bundle_dir / "embed_tokens_tiny.onnx", table)
    _build_tiny_vision_onnx(bundle_dir / "vision_encoder_tiny.onnx")
    _build_tiny_decoder_onnx(bundle_dir / "model.onnx")
    manifest = {
        "schema_version": 2,
        "architecture": "onnx_llm_rewrite_w4a8",
        "repo_id": "tiny-qwen35-image",
        "estimated_vram_1x_bytes": 4096,
        "embed_tokens_model": "embed_tokens_tiny.onnx",
        "vision_encoder_model": "vision_encoder_tiny.onnx",
        "processor_config": "processor_config.json",
        "preprocessor_config": "preprocessor_config.json",
        "llm_config": {
            "num_hidden_layers": 1,
            "num_key_value_heads": 1,
            "head_dim": 2,
            "hidden_size": _HIDDEN,
            "intermediate_size": 16,
            "eos_token_ids": [2],
            "bos_token_id": 1,
            "max_position_embeddings": 4096,
            "image_token_id": _IMAGE_PAD_ID,
            "vision_start_token_id": _VISION_START_ID,
            "vision_end_token_id": _VISION_END_ID,
        },
        "islands": [],
    }
    (bundle_dir / "llm_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    cv2 = __import__("cv2")
    rgb = _pattern_rgb(64, 64)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    image_path = bundle_dir.parent / "tiny_pattern_64x64.png"
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode synthetic PNG")
    encoded.tofile(str(image_path))
    return bundle_dir, image_path


def _pattern_rgb(height: int, width: int) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.float32).astype(np.uint8)
    x = np.linspace(0, 255, width, dtype=np.float32).astype(np.uint8)
    img[:, :, 0] = y[:, None]
    img[:, :, 1] = x[None, :]
    img[:, :, 2] = 96
    img[8:32, 8:32, 0] = 255
    return img


class TestQwen35VisionPureHelpers(unittest.TestCase):
    def test_module_is_leaf_and_import_safe(self) -> None:
        path = _REPO_ROOT / "software" / "llm" / "model" / "qwen35_vision.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        top_imports: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.append(node.module)
        self.assertNotIn("cv2", top_imports, "cv2 must remain a lazy optional import")
        self.assertNotIn("onnxruntime", top_imports, "onnxruntime must remain lazy")
        self.assertNotIn("onnxruntime_genai", top_imports, "onnxruntime_genai must never be imported")
        for mod in top_imports:
            if mod.startswith("litenpu.software.llm."):
                self.assertTrue(
                    mod.startswith("litenpu.software.llm.model."),
                    f"model/qwen35_vision.py must only import model.* siblings, got {mod}",
                )

    def test_smart_resize_rules_and_caps(self) -> None:
        self.assertEqual(
            qv.smart_resize(256, 320, min_pixels=65536, max_pixels=262144), (256, 320)
        )
        # Banker's rounding: 400/32 = 12.5 -> 12 -> 384 (matches upstream Python round).
        self.assertEqual(
            qv.smart_resize(400, 400, min_pixels=65536, max_pixels=262144), (384, 384)
        )
        # Small images upscale to min_pixels (10x10 -> 256x256 = 65536).
        self.assertEqual(
            qv.smart_resize(10, 10, min_pixels=65536, max_pixels=262144), (256, 256)
        )
        # 1920x1080 safely downscaled under the default 512x512 pixel cap.
        rh, rw = qv.smart_resize(1080, 1920, min_pixels=65536, max_pixels=262144)
        self.assertEqual((rh, rw), (384, 672))
        self.assertLessEqual(rh * rw, 262144)
        self.assertEqual((rh // 32) * (rw // 32), 252)
        # Explicit max_pixels tighter cap.
        rh2, rw2 = qv.smart_resize(320, 256, min_pixels=65536, max_pixels=65536)
        self.assertLessEqual(rh2 * rw2, 65536)
        with self.assertRaises(ValueError):
            qv.smart_resize(0, 32)
        with self.assertRaises(ValueError):
            qv.smart_resize(1, 201)
        with self.assertRaises(ValueError):
            qv.smart_resize(100, 100, max_pixels=1024, min_pixels=65536)

        cfg = qv.VisionProcessorConfig()
        self.assertEqual(cfg.effective_max_pixels(), 262144)
        self.assertEqual(cfg.effective_max_pixels(1048576), 1048576)
        self.assertEqual(cfg.effective_max_pixels(10**9), cfg.config_max_pixels)
        with self.assertRaises(ValueError):
            cfg.effective_max_pixels(1000)
        with self.assertRaises(ValueError):
            cfg.effective_max_pixels(0)

    def test_patchify_merge_block_order_and_channel_temporal_layout(self) -> None:
        cfg = qv.VisionProcessorConfig()
        h, w = 32, 64
        img = np.zeros((h, w, 3), dtype=np.uint8)
        for y in range(h):
            for x in range(w):
                img[y, x] = (y * 4, x * 2, (x * 3) % 256)
        pv, gh, gw = qv.patchify_image(img, cfg)
        self.assertEqual((gh, gw), (2, 4))
        self.assertEqual(pv.shape, (8, 3 * 2 * 16 * 16))
        self.assertEqual(pv.dtype, np.float32)
        norm = (img.astype(np.float32) / 255.0 - 0.5) / 0.5
        # First 2x2 merge block: (mh, mw) = (0,0), (0,1), (1,0), (1,1).
        for row_idx, (mh, mw) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
            y0, x0 = mh * 16, mw * 16
            for c in range(3):
                expected = norm[y0 : y0 + 16, x0 : x0 + 16, c].reshape(-1)
                base = c * 512
                t0 = pv[row_idx, base : base + 256]
                t1 = pv[row_idx, base + 256 : base + 512]
                np.testing.assert_allclose(t0, expected, rtol=0, atol=1e-6)
                np.testing.assert_array_equal(t0, t1)
        # Second merge block (block_w=1) begins at row 4 (cols 32..48, rows 0..16).
        expected_block1 = norm[0:16, 32:48, 0].reshape(-1)
        np.testing.assert_allclose(pv[4, :256], expected_block1, rtol=0, atol=1e-6)

    def test_preprocess_rgb_caps_grid_and_visual_tokens(self) -> None:
        img = _pattern_rgb(1080, 1920)
        pre = qv.preprocess_rgb_array(img, config=qv.VisionProcessorConfig())
        self.assertEqual((pre.orig_height, pre.orig_width), (1080, 1920))
        self.assertEqual((pre.resized_height, pre.resized_width), (384, 672))
        self.assertEqual((pre.grid_h, pre.grid_w), (24, 42))
        self.assertEqual(pre.image_grid_thw.tolist(), [[1, 24, 42]])
        self.assertEqual(pre.image_grid_thw.dtype, np.int64)
        self.assertEqual(pre.visual_tokens, 252)
        self.assertEqual(pre.pixel_values.shape, (24 * 42, 1536))
        self.assertEqual(pre.pixel_values.dtype, np.float32)
        self.assertEqual(pre.max_pixels_used, 262144)

        small = _pattern_rgb(256, 320)
        pre_small = qv.preprocess_rgb_array(small, config=qv.VisionProcessorConfig())
        self.assertEqual(pre_small.image_grid_thw.tolist(), [[1, 16, 20]])
        self.assertEqual(pre_small.visual_tokens, 80)
        self.assertEqual(pre_small.pixel_values.shape, (320, 1536))

        tiny = _pattern_rgb(10, 10)
        pre_tiny = qv.preprocess_rgb_array(tiny, config=qv.VisionProcessorConfig())
        self.assertEqual((pre_tiny.resized_height, pre_tiny.resized_width), (256, 256))
        self.assertEqual(pre_tiny.image_grid_thw.tolist(), [[1, 16, 16]])
        self.assertEqual(pre_tiny.visual_tokens, 64)

    def test_processor_config_resolution_and_merge(self) -> None:
        work = _work_root() / "proc_cfg"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        _write_tiny_processor_configs(work)
        cfg = qv.load_vision_processor_config(work, {}, required=True)
        self.assertEqual(cfg.patch_size, 16)
        self.assertEqual(cfg.temporal_patch_size, 2)
        self.assertEqual(cfg.merge_size, 2)
        self.assertEqual(cfg.min_pixels, 1024)
        self.assertEqual(cfg.config_max_pixels, 65536)
        self.assertEqual(cfg.effective_max_pixels(), 65536)
        self.assertEqual(cfg.effective_max_pixels(4096), 4096)
        self.assertAlmostEqual(cfg.rescale_factor, 1.0 / 255.0)

        empty = _work_root() / "proc_cfg_empty"
        if empty.exists():
            shutil.rmtree(empty)
        empty.mkdir(parents=True)
        defaults = qv.load_vision_processor_config(empty, {})
        self.assertEqual(defaults.config_max_pixels, qv.QWEN35_CONFIG_MAX_PIXELS)
        with self.assertRaises(FileNotFoundError):
            qv.load_vision_processor_config(empty, {}, required=True)
        with self.assertRaises(FileNotFoundError):
            qv.load_vision_processor_config(empty, {"processor_config": "missing.json"})

    def test_prompt_expansion_and_mrope_rules(self) -> None:
        # Text-only positions must equal existing 3-axis text replication.
        ids_text = [4, 5, 6, 7, 8]
        pos_text, delta_text = qv.build_mrope_position_ids(
            ids_text, [0] * len(ids_text), np.zeros((0, 3), dtype=np.int64)
        )
        self.assertEqual(pos_text.shape, (3, 5))
        self.assertEqual(delta_text, 0)
        np.testing.assert_array_equal(
            pos_text, build_text_position_ids(0, 5, rank=3, dtype=np.int64)[:, 0, :]
        )

        # Single image small grid [1, 4, 6] -> 6 visual tokens.
        ids = [10, 11, qv.QWEN35_IMAGE_TOKEN_ID, 12, 13]
        grid = np.array([[1, 4, 6]], dtype=np.int64)
        expanded = qv.expand_image_placeholders(ids, grid)
        self.assertEqual(expanded.image_token_counts, (6,))
        self.assertEqual(expanded.image_token_spans, ((2, 8),))
        self.assertEqual(expanded.seq_len, 10)
        self.assertEqual(expanded.base_token_count, 5)
        np.testing.assert_array_equal(
            expanded.mm_token_type_ids, [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
        )
        pos, delta = qv.build_mrope_position_ids(
            expanded.input_ids, expanded.mm_token_type_ids, grid
        )
        expected_img = np.array(
            [
                [2, 2, 2, 2, 2, 2],
                [2, 2, 2, 3, 3, 3],
                [2, 3, 4, 2, 3, 4],
            ],
            dtype=np.int64,
        )
        np.testing.assert_array_equal(pos[:, :2], [[0, 1], [0, 1], [0, 1]])
        np.testing.assert_array_equal(pos[:, 2:8], expected_img)
        np.testing.assert_array_equal(pos[:, 8:], [[5, 6], [5, 6], [5, 6]])
        self.assertEqual(delta, 7 - 10)

        # Exact preflight reference: 34-token prompt, grid [1,16,20] -> 113 tokens,
        # rope_delta=-70, first/last image and last prompt positions as reported.
        base_len = 34
        base = list(range(17)) + [qv.QWEN35_IMAGE_TOKEN_ID] + list(range(100, 116))
        self.assertEqual(len(base), base_len)
        grid_ref = np.array([[1, 16, 20]], dtype=np.int64)
        exp_ref = qv.expand_image_placeholders(base, grid_ref)
        self.assertEqual(exp_ref.seq_len, 113)
        self.assertEqual(exp_ref.num_image_tokens, 80)
        self.assertEqual(exp_ref.image_token_spans, ((17, 97),))
        pos_ref, delta_ref = qv.build_mrope_position_ids(
            exp_ref.input_ids, exp_ref.mm_token_type_ids, grid_ref
        )
        self.assertEqual(delta_ref, -70)
        self.assertEqual(pos_ref[:, 16].tolist(), [16, 16, 16])
        self.assertEqual(pos_ref[:, 17].tolist(), [17, 17, 17])
        self.assertEqual(pos_ref[:, 96].tolist(), [17, 24, 26])
        self.assertEqual(pos_ref[:, 97].tolist(), [27, 27, 27])
        self.assertEqual(pos_ref[:, -1].tolist(), [42, 42, 42])
        self.assertEqual(113 + delta_ref, 43)

        # Multi-image with intervening text and sequential grid consumption.
        ids2 = [99, 50, 99]
        img_id = 99
        grids2 = np.array([[1, 4, 4], [1, 2, 4]], dtype=np.int64)
        exp2 = qv.expand_image_placeholders(ids2, grids2, image_token_id=img_id)
        self.assertEqual(exp2.image_token_counts, (4, 2))
        self.assertEqual(exp2.image_token_spans, ((0, 4), (5, 7)))
        pos2, delta2 = qv.build_mrope_position_ids(
            exp2.input_ids, exp2.mm_token_type_ids, grids2, spatial_merge_size=2
        )
        # image1: t=0, h=0..1, w=0..1; text at pos 2; image2: t=3, h=3, w=3..4.
        expected2 = np.array(
            [
                [0, 0, 0, 0, 2, 3, 3],
                [0, 0, 1, 1, 2, 3, 3],
                [0, 1, 0, 1, 2, 3, 4],
            ],
            dtype=np.int64,
        )
        np.testing.assert_array_equal(pos2, expected2)
        self.assertEqual(delta2, 5 - 7)

        # Error paths.
        with self.assertRaises(ValueError):
            qv.expand_image_placeholders([1, 2], grid)
        with self.assertRaises(ValueError):
            qv.expand_image_placeholders(ids, np.array([[1, 3, 4]], dtype=np.int64))
        with self.assertRaises(ValueError):
            qv.build_mrope_position_ids(
                exp_ref.input_ids, exp_ref.mm_token_type_ids, np.zeros((0, 3), dtype=np.int64)
            )
        with self.assertRaises(ValueError):
            qv.build_mrope_position_ids(
                [1, 2], [0, 0], np.array([[1, 2, 2]], dtype=np.int64)
            )

    def test_merge_image_embeddings(self) -> None:
        embeds = np.arange(1 * 6 * 4, dtype=np.float32).reshape(1, 6, 4)
        ids = [1, qv.QWEN35_IMAGE_TOKEN_ID, qv.QWEN35_IMAGE_TOKEN_ID, 2, qv.QWEN35_IMAGE_TOKEN_ID, 3]
        img_id = qv.QWEN35_IMAGE_TOKEN_ID
        f1 = np.array([[10, 11, 12, 13], [20, 21, 22, 23]], dtype=np.float16)
        f2 = np.array([[30, 31, 32, 33]], dtype=np.float16)
        merged = qv.merge_image_embeddings(embeds, [f1, f2], ids, image_token_id=img_id)
        self.assertEqual(merged.shape, (1, 6, 4))
        self.assertEqual(merged.dtype, np.float32)
        np.testing.assert_array_equal(merged[0, 1], [10, 11, 12, 13])
        np.testing.assert_array_equal(merged[0, 2], [20, 21, 22, 23])
        np.testing.assert_array_equal(merged[0, 4], [30, 31, 32, 33])
        np.testing.assert_array_equal(merged[0, 0], embeds[0, 0])
        np.testing.assert_array_equal(embeds[0, 1], [4, 5, 6, 7])  # input not mutated

        # Single concatenated array form + 2D input form.
        merged2 = qv.merge_image_embeddings(
            embeds[0], np.concatenate([f1, f2], axis=0), ids, image_token_id=img_id
        )
        np.testing.assert_array_equal(merged, merged2)
        with self.assertRaises(ValueError):
            qv.merge_image_embeddings(embeds, [f1], ids, image_token_id=img_id)
        with self.assertRaises(ValueError):
            qv.merge_image_embeddings(
                embeds, [np.zeros((3, 5), dtype=np.float32)], ids, image_token_id=img_id
            )
        with self.assertRaises(ValueError):
            qv.merge_image_embeddings(embeds, [f1, f2], ids[:-1], image_token_id=img_id)

    def test_vision_encoder_tiny_onnx_contract_and_errors(self) -> None:
        work = _work_root() / "vision_onnx"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        model_path = _build_tiny_vision_onnx(work / "vision_encoder_tiny.onnx")
        cfg = qv.VisionProcessorConfig(min_pixels=1024, config_max_pixels=65536)
        img1 = qv.preprocess_rgb_array(_pattern_rgb(64, 64), config=cfg)
        img2 = qv.preprocess_rgb_array(_pattern_rgb(32, 64), config=cfg)
        self.assertEqual(img1.image_grid_thw.tolist(), [[1, 4, 4]])
        self.assertEqual(img1.visual_tokens, 4)
        self.assertEqual(img2.image_grid_thw.tolist(), [[1, 2, 4]])
        self.assertEqual(img2.visual_tokens, 2)

        enc = qv.Qwen35VisionEncoder(
            model_path, intra_op_num_threads=1, expected_hidden_size=_HIDDEN
        )
        self.assertIsNone(enc.session)
        feats = qv.encode_preprocessed_images(enc, [img1, img2])
        self.assertIsNotNone(enc.session)
        self.assertEqual(len(feats), 2)
        self.assertEqual(feats[0].shape, (4, _HIDDEN))
        self.assertEqual(feats[1].shape, (2, _HIDDEN))
        self.assertEqual(feats[0].dtype, np.float32)
        # Graph merges 4 consecutive patches and slices first H=8 normalized values.
        grouped = img1.pixel_values.reshape(4, 4 * 1536)
        np.testing.assert_allclose(feats[0], grouped[:, :_HIDDEN], rtol=0, atol=1e-6)
        joined = np.concatenate([img1.pixel_values, img2.pixel_values], axis=0)
        grouped_all = joined.reshape(6, 4 * 1536)
        np.testing.assert_allclose(
            np.concatenate(feats, axis=0), grouped_all[:, :_HIDDEN], rtol=0, atol=1e-6
        )

        with self.assertRaises(ValueError):
            enc.encode(img1.pixel_values[:-1], img1.image_grid_thw)
        with self.assertRaises(ValueError):
            enc.encode(img1.pixel_values, np.array([[1, 3, 4]], dtype=np.int64))
        wrong_hidden = qv.Qwen35VisionEncoder(model_path, expected_hidden_size=_HIDDEN + 1)
        with self.assertRaises(RuntimeError):
            wrong_hidden.encode(img1.pixel_values, img1.image_grid_thw)

        empty_work = work / "empty_bundle"
        empty_work.mkdir(parents=True, exist_ok=True)
        with self.assertRaises(FileNotFoundError):
            qv.resolve_vision_encoder_model_path(empty_work, {})
        missing_manifest = work / "missing_bundle"
        missing_manifest.mkdir(exist_ok=True)
        with self.assertRaises(FileNotFoundError):
            qv.resolve_vision_encoder_model_path(
                missing_manifest, {"vision_encoder_model": "nope.onnx"}
            )
        self.assertEqual(
            qv.resolve_vision_encoder_model_path(work, {}), model_path
        )
        with self.assertRaises(ValueError):
            qv.vision_token_ids_from_llm_config({"vision_start_token_id": 1})


class TestQwen35ImageRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("gcc") is None or shutil.which("make") is None:
            raise unittest.SkipTest("gcc/make unavailable")
        try:
            __import__("cv2")
        except ImportError:
            raise unittest.SkipTest("cv2 unavailable")
        cls.work = _work_root() / "runner"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.bundle, cls.image_path = _write_tiny_bundle(cls.work / "bundle")
        cls.mock_dir = ensure_mock_ort_plugin_build()
        cls.plugin_so = cls.mock_dir / "liblitenpu_ort.so"
        cls.uri = "mock://2?features=15&onchip_kb=64"

    def test_cli_image_args(self) -> None:
        parser = build_unified_arg_parser()
        args = parser.parse_args(
            [
                "--backend",
                "ort",
                "--bundle-dir",
                str(self.bundle),
                "--plugin",
                str(self.plugin_so),
                "--image",
                str(self.image_path),
                "--image",
                "second.png",
                "--image-max-pixels",
                "1048576",
            ]
        )
        self.assertEqual(args.image, [str(self.image_path), "second.png"])
        self.assertEqual(args.image_max_pixels, 1048576)
        defaults = parser.parse_args(
            ["--bundle-dir", str(self.bundle), "--plugin", str(self.plugin_so)]
        )
        self.assertIsNone(defaults.image)
        self.assertIsNone(defaults.image_max_pixels)

        cli = CliLlmFrontend()
        buf = io.StringIO()
        raw_args = parser.parse_args(
            [
                "--backend",
                "ort",
                "--bundle-dir",
                str(self.bundle),
                "--plugin",
                str(self.plugin_so),
                "--image",
                str(self.image_path),
                "--raw-prompt",
            ]
        )
        with contextlib.redirect_stderr(buf):
            rc = cli.run(raw_args)
        self.assertEqual(rc, 2)
        self.assertIn("--image cannot be combined with --raw-prompt", buf.getvalue())

        buf_px = io.StringIO()
        bad_px_args = parser.parse_args(
            [
                "--backend",
                "ort",
                "--bundle-dir",
                str(self.bundle),
                "--plugin",
                str(self.plugin_so),
                "--image-max-pixels",
                "0",
            ]
        )
        with contextlib.redirect_stderr(buf_px):
            rc_px = cli.run(bad_px_args)
        self.assertEqual(rc_px, 2)
        self.assertIn("--image-max-pixels", buf_px.getvalue())

    def test_text_only_generate_unchanged(self) -> None:
        with LitenpuOrtRunner(
            self.bundle, self.plugin_so, self.uri, intra_op_num_threads=1
        ) as runner:
            res = runner.generate(
                "hello",
                max_new_tokens=3,
                temperature=0.0,
                repetition_penalty=1.0,
                raw_prompt=True,
                stream=False,
            )
            self.assertEqual(res["generated_tokens"], 3)
            self.assertEqual(res["generated_ids"], [_NEXT_TOKEN_ID] * 3)
            self.assertEqual(res["decode_steps"], 2)
            for key in (
                "image_count",
                "image_tokens",
                "image_grids",
                "image_meta",
                "rope_delta",
                "max_pixels_used",
                "vision_encode_s",
                "vision_preprocess_s",
            ):
                self.assertNotIn(key, res)
            self.assertIsNone(runner.vision_encoder)
            res2 = runner.generate(
                "hello",
                max_new_tokens=3,
                temperature=0.0,
                repetition_penalty=1.0,
                raw_prompt=True,
                stream=False,
                image_paths=[],
            )
            self.assertEqual(res2["generated_ids"], res["generated_ids"])
            self.assertEqual(res2["prompt_tokens"], res["prompt_tokens"])
            self.assertNotIn("image_tokens", res2)

    def test_single_image_generate_merges_embeddings_and_positions(self) -> None:
        with LitenpuOrtRunner(
            self.bundle, self.plugin_so, self.uri, intra_op_num_threads=1
        ) as runner:
            calls: list[dict] = []
            original_step = runner.run_step

            def spy(
                token_ids,
                past_len,
                states,
                *,
                inputs_embeds=None,
                position_ids=None,
                attention_mask=None,
                num_logits_to_keep=None,
            ):
                calls.append(
                    {
                        "token_ids": None if token_ids is None else list(token_ids),
                        "past_len": int(past_len),
                        "inputs_embeds": None
                        if inputs_embeds is None
                        else np.array(inputs_embeds, copy=True),
                        "position_ids": None
                        if position_ids is None
                        else np.array(position_ids, copy=True),
                        "attention_mask": None
                        if attention_mask is None
                        else np.array(attention_mask, copy=True),
                    }
                )
                return original_step(
                    token_ids,
                    past_len,
                    states,
                    inputs_embeds=inputs_embeds,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    num_logits_to_keep=num_logits_to_keep,
                )

            runner.run_step = spy  # type: ignore[method-assign]
            res = runner.generate(
                "Describe the image.",
                max_new_tokens=3,
                temperature=0.0,
                repetition_penalty=1.0,
                raw_prompt=False,
                stream=False,
                image_paths=[self.image_path],
            )
            self.assertEqual(res["image_count"], 1)
            self.assertEqual(res["image_tokens"], 4)
            self.assertEqual(res["image_grids"], [[1, 4, 4]])
            self.assertEqual(res["max_pixels_used"], 65536)
            self.assertEqual(res["generated_tokens"], 3)
            self.assertEqual(res["generated_ids"], [_NEXT_TOKEN_ID] * 3)
            self.assertEqual(res["response"], "ccc")
            self.assertEqual(res["image_meta"][0]["orig_height"], 64)
            self.assertEqual(res["image_meta"][0]["orig_width"], 64)
            self.assertEqual(res["image_meta"][0]["resized_height"], 64)
            self.assertEqual(res["image_meta"][0]["resized_width"], 64)
            self.assertEqual(res["image_meta"][0]["visual_tokens"], 4)

            cfg = qv.load_vision_processor_config(self.bundle, runner.manifest)
            pre = qv.preprocess_image(self.image_path, config=cfg, max_pixels=65536)
            self.assertEqual(pre.image_grid_thw.tolist(), [[1, 4, 4]])
            spec = detect_chat_template(self.bundle)
            formatted = format_chat_prompt(
                "Describe the image.", self.bundle, num_images=1
            )
            self.assertIn(IMAGE_CONTENT_PLACEHOLDER, formatted)
            base_ids = encode_hf_ids(
                runner.tok,
                formatted,
                add_special_tokens=not spec.template_owns_special_tokens,
            )
            self.assertEqual(base_ids.count(_IMAGE_PAD_ID), 1)
            self.assertEqual(base_ids.count(_VISION_START_ID), 1)
            self.assertEqual(base_ids.count(_VISION_END_ID), 1)
            pad_idx = base_ids.index(_IMAGE_PAD_ID)
            self.assertEqual(base_ids[pad_idx - 1], _VISION_START_ID)
            self.assertEqual(base_ids[pad_idx + 1], _VISION_END_ID)
            expanded = qv.expand_image_placeholders(
                base_ids,
                pre.image_grid_thw,
                image_token_id=_IMAGE_PAD_ID,
                spatial_merge_size=cfg.merge_size,
            )
            self.assertEqual(res["text_prompt_tokens"], len(base_ids))
            self.assertEqual(res["prompt_tokens"], expanded.seq_len)
            expected_pos, expected_delta = qv.build_mrope_position_ids(
                expanded.input_ids,
                expanded.mm_token_type_ids,
                pre.image_grid_thw,
                spatial_merge_size=cfg.merge_size,
            )
            self.assertEqual(res["rope_delta"], expected_delta)
            self.assertEqual(res["image_token_spans"], [list(s) for s in expanded.image_token_spans])

            self.assertEqual(len(calls), 3)  # prefill + 2 decode steps
            prefill = calls[0]
            self.assertIsNone(prefill["token_ids"])
            self.assertEqual(prefill["past_len"], 0)
            self.assertEqual(prefill["position_ids"].shape, (3, 1, expanded.seq_len))
            np.testing.assert_array_equal(prefill["position_ids"][:, 0, :], expected_pos)
            np.testing.assert_array_equal(
                prefill["attention_mask"], np.ones((1, expanded.seq_len), dtype=np.int64)
            )
            self.assertEqual(prefill["inputs_embeds"].shape, (1, expanded.seq_len, _HIDDEN))
            self.assertEqual(prefill["inputs_embeds"].dtype, np.float32)
            self.assertIsNotNone(runner.vision_encoder)
            expected_feats = runner.vision_encoder.encode(pre.pixel_values, pre.image_grid_thw)
            token_embeds = runner.embed_token_ids(expanded.input_ids.tolist())
            expected_embeds = qv.merge_image_embeddings(
                token_embeds, [expected_feats], expanded.input_ids, image_token_id=_IMAGE_PAD_ID
            )
            np.testing.assert_allclose(
                prefill["inputs_embeds"], expected_embeds, rtol=0, atol=1e-6
            )
            for step_idx in range(2):
                dec = calls[1 + step_idx]
                self.assertEqual(dec["token_ids"], [_NEXT_TOKEN_ID])
                self.assertEqual(dec["past_len"], expanded.seq_len + step_idx)
                self.assertEqual(dec["position_ids"].shape, (3, 1, 1))
                expected_pos_val = expanded.seq_len + expected_delta + step_idx
                np.testing.assert_array_equal(
                    dec["position_ids"],
                    np.full((3, 1, 1), expected_pos_val, dtype=np.int64),
                )

            # Second call with same image reuses cached features (no re-encode).
            calls.clear()
            encode_s_before = runner.vision_encoder.last_run_s
            res2 = runner.generate(
                "Describe again.",
                max_new_tokens=2,
                temperature=0.0,
                repetition_penalty=1.0,
                stream=False,
                image_paths=[self.image_path],
            )
            self.assertEqual(res2["vision_encode_s"], 0.0)
            self.assertEqual(runner.vision_encoder.last_run_s, encode_s_before)
            self.assertEqual(res2["image_tokens"], 4)
            self.assertEqual(len(calls), 2)

    def test_cli_unsupported_image_bundle_and_file_errors_are_clean(self) -> None:
        import subprocess
        import sys

        from litenpu.common import get_tool_env

        nonvision = self.work / "bundle_nonvision_cli"
        if nonvision.exists():
            shutil.rmtree(nonvision)
        shutil.copytree(self.bundle, nonvision)
        manifest_path = nonvision / "llm_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("vision_encoder_model", "processor_config", "preprocessor_config"):
            manifest.pop(key, None)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        vision_file = nonvision / "vision_encoder_tiny.onnx"
        if vision_file.exists():
            vision_file.unlink()

        base = [
            sys.executable,
            "software/llm/chat_llm.py",
            "--backend",
            "ort",
            "--plugin",
            str(self.plugin_so),
            "--uri",
            self.uri,
            "--prompt",
            "hi",
            "--max-new-tokens",
            "1",
        ]
        env = get_tool_env()

        proc = subprocess.run(
            base + ["--bundle-dir", str(nonvision), "--image", str(self.image_path)],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            env=env,
        )
        combined = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 2, combined)
        self.assertNotIn("Traceback", combined)
        self.assertIn("unsupported", combined)
        self.assertIn("vision_encoder_model", combined)

        missing_img = self.work / "no_such_image.png"
        proc_missing = subprocess.run(
            base + ["--bundle-dir", str(self.bundle), "--image", str(missing_img)],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            env=env,
        )
        combined_missing = proc_missing.stdout + proc_missing.stderr
        self.assertEqual(proc_missing.returncode, 2, combined_missing)
        self.assertNotIn("Traceback", combined_missing)
        self.assertIn("Image file not found", combined_missing)

        proc_raw = subprocess.run(
            base
            + [
                "--bundle-dir",
                str(self.bundle),
                "--image",
                str(self.image_path),
                "--raw-prompt",
            ],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            env=env,
        )
        combined_raw = proc_raw.stdout + proc_raw.stderr
        self.assertEqual(proc_raw.returncode, 2, combined_raw)
        self.assertNotIn("Traceback", combined_raw)
        self.assertIn("--image cannot be combined with --raw-prompt", combined_raw)

    def test_multi_image_order_and_error_cases(self) -> None:
        import cv2

        second_path = self.work / "tiny_pattern_32x64.png"
        bgr2 = cv2.cvtColor(_pattern_rgb(32, 64), cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".png", bgr2)
        self.assertTrue(ok)
        encoded.tofile(str(second_path))
        with LitenpuOrtRunner(
            self.bundle, self.plugin_so, self.uri, intra_op_num_threads=1
        ) as runner:
            prefill_embeds: dict[str, np.ndarray] = {}
            original_step = runner.run_step

            def spy(token_ids, past_len, states, **kwargs):
                if kwargs.get("inputs_embeds") is not None:
                    prefill_embeds["emb"] = np.array(kwargs["inputs_embeds"], copy=True)
                return original_step(token_ids, past_len, states, **kwargs)

            runner.run_step = spy  # type: ignore[method-assign]
            res = runner.generate(
                "Compare both images.",
                max_new_tokens=2,
                temperature=0.0,
                repetition_penalty=1.0,
                stream=False,
                image_paths=[self.image_path, second_path],
            )
            self.assertEqual(res["image_count"], 2)
            self.assertEqual(res["image_grids"], [[1, 4, 4], [1, 2, 4]])
            self.assertEqual(res["image_tokens"], 6)
            cfg = qv.load_vision_processor_config(self.bundle, runner.manifest)
            pre1 = qv.preprocess_image(self.image_path, config=cfg, max_pixels=65536)
            pre2 = qv.preprocess_image(second_path, config=cfg, max_pixels=65536)
            feats = qv.encode_preprocessed_images(runner.vision_encoder, [pre1, pre2])
            self.assertEqual([f.shape for f in feats], [(4, _HIDDEN), (2, _HIDDEN)])
            spec = detect_chat_template(self.bundle)
            formatted = format_chat_prompt("Compare both images.", self.bundle, num_images=2)
            base_ids = encode_hf_ids(
                runner.tok, formatted, add_special_tokens=not spec.template_owns_special_tokens
            )
            grids = np.concatenate([pre1.image_grid_thw, pre2.image_grid_thw], axis=0)
            expanded = qv.expand_image_placeholders(base_ids, grids, image_token_id=_IMAGE_PAD_ID)
            token_embeds = runner.embed_token_ids(expanded.input_ids.tolist())
            expected = qv.merge_image_embeddings(
                token_embeds, feats, expanded.input_ids, image_token_id=_IMAGE_PAD_ID
            )
            np.testing.assert_allclose(prefill_embeds["emb"], expected, rtol=0, atol=1e-6)
            # Distinct per-image features land in order at the two placeholder spans.
            span1 = expanded.image_token_spans[0]
            span2 = expanded.image_token_spans[1]
            np.testing.assert_allclose(
                prefill_embeds["emb"][0, span1[0] : span1[1]], feats[0], rtol=0, atol=1e-6
            )
            np.testing.assert_allclose(
                prefill_embeds["emb"][0, span2[0] : span2[1]], feats[1], rtol=0, atol=1e-6
            )

            with self.assertRaises(ValueError):
                runner.generate(
                    "raw image", max_new_tokens=1, raw_prompt=True, image_paths=[self.image_path]
                )
            with self.assertRaises(FileNotFoundError):
                runner.generate(
                    "missing", max_new_tokens=1, image_paths=[self.work / "no_such.png"]
                )


class TestQwen35RewriteVisionSidecar(unittest.TestCase):
    def test_find_and_copy_vision_sidecar_with_external_data(self) -> None:
        work = _work_root() / "sidecar_helpers"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        src = work / "src"
        src.mkdir()
        self.assertIsNone(_find_vision_encoder_model([src]))
        nested = src / "onnx" / "vision_encoder_q4f16.onnx"
        _build_tiny_vision_onnx(nested, external_data=True)
        self.assertTrue((src / "onnx" / "vision_encoder_q4f16.onnx_data").is_file())
        other = src / "vision_encoder_fp16.onnx"
        other.write_bytes(b"placeholder")
        self.assertEqual(
            _find_vision_encoder_model([src], model_stem="vision_encoder_q4f16"),
            nested,
        )
        self.assertEqual(
            _find_vision_encoder_model([src / "onnx"]), nested
        )
        out_dir = work / "out"
        name = _copy_onnx_sidecar_with_external_data(nested, out_dir)
        self.assertEqual(name, "vision_encoder_q4f16.onnx")
        self.assertTrue((out_dir / name).is_file())
        data_name = "vision_encoder_q4f16.onnx_data"
        self.assertTrue((out_dir / data_name).is_file())
        self.assertEqual(
            (out_dir / data_name).read_bytes(),
            (src / "onnx" / data_name).read_bytes(),
        )
        import onnxruntime as ort

        sess = ort.InferenceSession(
            str(out_dir / name), providers=["CPUExecutionProvider"]
        )
        self.assertEqual(
            {i.name for i in sess.get_inputs()}, {"pixel_values", "image_grid_thw"}
        )
        self.assertEqual([o.name for o in sess.get_outputs()], ["image_features"])

    def test_rewrite_copies_vision_sidecar_fields_when_present(self) -> None:
        work = _work_root() / "rewrite_sidecar"
        if work.exists():
            shutil.rmtree(work)
        src = work / "src"
        model_path = build_synthetic_onnx_llm(src, mode="q4_opset14")
        write_minimal_hf_tokenizer(src, vocab_size=256)
        _build_tiny_vision_onnx(src / "onnx" / "vision_encoder_q4f16.onnx", out_dim=128)
        _write_tiny_processor_configs(src)
        (src / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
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
        out_dir = work / "bundle_with_vision"
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            manifest = rewrite_onnx_llm_bundle(
                model_path,
                hw_cfg,
                out_dir,
                prefill_m=4,
                workers=1,
                max_calib_prompts=1,
                max_calib_tokens=4,
                lm_head_dtype="keep",
                tokenizer_dir=src,
            )
        self.assertIn("copied vision sidecar", buf.getvalue())
        self.assertEqual(manifest["vision_encoder_model"], "vision_encoder_q4f16.onnx")
        self.assertEqual(manifest["processor_config"], "processor_config.json")
        self.assertEqual(manifest["preprocessor_config"], "preprocessor_config.json")
        self.assertEqual(manifest["chat_template"], "chat_template.jinja")
        for fname in (
            "vision_encoder_q4f16.onnx",
            "processor_config.json",
            "preprocessor_config.json",
            "chat_template.jinja",
            "model.onnx",
            "llm_manifest.json",
        ):
            self.assertTrue((out_dir / fname).is_file(), f"missing {fname}")
        on_disk = json.loads((out_dir / "llm_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["vision_encoder_model"], "vision_encoder_q4f16.onnx")


if __name__ == "__main__":
    unittest.main()
