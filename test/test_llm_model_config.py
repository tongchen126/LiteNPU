#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 1 tests for generalized LLM HF config parsing & model capabilities.

Covers:
  * Backwards-compatible top-level Qwen2/Qwen3/Llama/DeepSeek-Qwen2 configs.
  * Nested `text_config` wrappers (Qwen3.5-0.8B, Gemma3-1B multimodal) and
    top-level Gemma3 text-only configs.
  * `ModelCapabilities` summaries (hybrid GDN state layout, vision metadata,
    sliding-window/softcap fields) and JSON serializability.
  * `export.onnx_exporter._infer_llm_config()` consuming nested
    `config.json` (including the cached Qwen3.5 config when present).
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import onnx
from onnx import TensorProto, helper

from litenpu.common import get_build_dir
from litenpu.software.llm.backend.genai import build_genai_config_dict
from litenpu.software.llm.model.config import (
    LlmConfig,
    ModelCapabilities,
    STATE_LAYOUT_HYBRID_GDN,
    STATE_LAYOUT_KV_ONLY,
    detect_model_capabilities,
    normalize_model_type,
    resolve_model_types,
    resolve_text_config,
)
from litenpu.software.llm.export.onnx_exporter import _infer_llm_config


_CACHED_QWEN35_SRC = Path(get_build_dir("llm_models", "onnx-community__Qwen3.5-0.8B-ONNX-OPT-ONNX", "src"))
_CACHED_QWEN35_CONFIG = _CACHED_QWEN35_SRC / "config.json"


def _qwen2_config() -> dict:
    return {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": 896,
        "intermediate_size": 4864,
        "num_hidden_layers": 24,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "vocab_size": 151936,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 32768,
        "tie_word_embeddings": True,
        "bos_token_id": 151643,
        "eos_token_id": 151645,
        "hidden_act": "silu",
    }


def _qwen3_config() -> dict:
    return {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000,
        "max_position_embeddings": 40960,
        "tie_word_embeddings": True,
        "bos_token_id": 151643,
        "eos_token_id": 151645,
        "hidden_act": "silu",
    }


def _llama_config() -> dict:
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 2048,
        "intermediate_size": 8192,
        "num_hidden_layers": 16,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "vocab_size": 128256,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "rope_scaling": {
            "factor": 32.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3",
        },
        "max_position_embeddings": 131072,
        "tie_word_embeddings": True,
        "bos_token_id": 128000,
        "eos_token_id": [128001, 128008, 128009],
        "hidden_act": "silu",
    }


def _deepseek_r1_distill_qwen15_config() -> dict:
    # DeepSeek-R1-Distill-Qwen-1.5B is a standard top-level Qwen2 config.
    return {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_hidden_layers": 28,
        "num_attention_heads": 12,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 151936,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 131072,
        "tie_word_embeddings": True,
        "bos_token_id": 151643,
        "eos_token_id": 151645,
        "hidden_act": "silu",
    }


def _qwen35_config() -> dict:
    layer_types = ["linear_attention"] * 24
    for i in range(3, 24, 4):
        layer_types[i] = "full_attention"
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "image_token_id": 248056,
        "model_type": "qwen3_5",
        "text_config": {
            "attention_bias": False,
            "attention_dropout": 0.0,
            "attn_output_gate": True,
            "bos_token_id": None,
            "eos_token_id": 248044,
            "full_attention_interval": 4,
            "head_dim": 256,
            "hidden_act": "silu",
            "hidden_size": 1024,
            "intermediate_size": 3584,
            "layer_types": layer_types,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 16,
            "linear_value_head_dim": 128,
            "max_position_embeddings": 262144,
            "model_type": "qwen3_5_text",
            "num_attention_heads": 8,
            "num_hidden_layers": 24,
            "num_key_value_heads": 2,
            "partial_rotary_factor": 0.25,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
            "tie_word_embeddings": True,
            "vocab_size": 248320,
        },
        "tie_word_embeddings": True,
        "video_token_id": 248057,
        "vision_config": {
            "depth": 12,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 768,
            "in_channels": 3,
            "intermediate_size": 3072,
            "model_type": "qwen3_5",
            "num_heads": 12,
            "num_position_embeddings": 2304,
            "out_hidden_size": 1024,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
        "vision_end_token_id": 248054,
        "vision_start_token_id": 248053,
    }


def _gemma3_text_fields() -> dict:
    return {
        "model_type": "gemma3_text",
        "hidden_size": 1152,
        "intermediate_size": 6912,
        "num_hidden_layers": 26,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "vocab_size": 262208,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "rope_local_base_freq": 10000.0,
        "rope_scaling": {
            "rope_type": "linear",
            "factor": 1.0,
            "original_max_position_embeddings": 8192,
        },
        "sliding_window": 512,
        "sliding_window_pattern": 6,
        "attn_logit_softcapping": 50.0,
        "final_logit_softcapping": 30.0,
        "query_pre_attn_scalar": 256.0,
        "hidden_activation": "gelu_pytorch_tanh",
        "max_position_embeddings": 131072,
        "tie_word_embeddings": True,
        "bos_token_id": 2,
        "eos_token_id": [1, 106],
    }


def _gemma3_wrapper_config() -> dict:
    return {
        "architectures": ["Gemma3ForConditionalGeneration"],
        "model_type": "gemma3",
        "text_config": _gemma3_text_fields(),
        "vision_config": {
            "eos_token_id": 1,
            "hidden_size": 1152,
            "depth": 27,
            "patch_size": 14,
            "out_hidden_size": 2560,
            "num_heads": 16,
        },
        "image_token_id": 262144,
        "image_token_index": 262144,
    }


def _gemma3_nested_rope_config() -> dict:
    """Actual HF Gemma3 text config schema with nested per-attention `rope_parameters`."""
    layer_types = [
        "full_attention" if (i + 1) % 6 == 0 else "sliding_attention"
        for i in range(26)
    ]
    return {
        "architectures": ["Gemma3ForCausalLM"],
        "model_type": "gemma3_text",
        "hidden_size": 1152,
        "intermediate_size": 6912,
        "num_hidden_layers": 26,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "vocab_size": 262144,
        "rms_norm_eps": 1e-6,
        "layer_types": layer_types,
        "rope_parameters": {
            "full_attention": {
                "rope_theta": 1000000,
                "rope_type": "default",
            },
            "sliding_attention": {
                "rope_theta": 10000,
                "rope_type": "default",
            },
        },
        "sliding_window": 512,
        "sliding_window_pattern": 6,
        "max_position_embeddings": 32768,
        "tie_word_embeddings": True,
        "bos_token_id": 2,
        "eos_token_id": [1, 106],
        "hidden_activation": "gelu_pytorch_tanh",
    }


def _tiny_graph() -> onnx.GraphProto:
    graph = helper.make_graph(
        [],
        "stub",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, "seq"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, "seq", 8])],
    )
    return graph


class TestLlmModelConfig(unittest.TestCase):
    def _assert_json_dict(self, obj: object) -> None:
        text = json.dumps(obj)
        self.assertIsInstance(json.loads(text), dict)

    def test_top_level_qwen2_qwen3_llama_unchanged(self) -> None:
        qwen2 = LlmConfig.from_hf_dict(_qwen2_config())
        self.assertEqual(qwen2.model_type, "qwen2")
        self.assertEqual(qwen2.text_model_type, "qwen2")
        self.assertEqual(qwen2.hidden_size, 896)
        self.assertEqual(qwen2.intermediate_size, 4864)
        self.assertEqual(qwen2.num_hidden_layers, 24)
        self.assertEqual(qwen2.num_attention_heads, 14)
        self.assertEqual(qwen2.num_key_value_heads, 2)
        self.assertEqual(qwen2.head_dim, 64)  # derived from 896 // 14
        self.assertEqual(qwen2.vocab_size, 151936)
        self.assertEqual(qwen2.rope_theta, 1000000.0)
        self.assertIsNone(qwen2.rope_scaling)
        self.assertEqual(qwen2.eos_token_ids, (151645,))
        self.assertEqual(qwen2.bos_token_id, 151643)
        self.assertTrue(qwen2.tie_word_embeddings)
        self.assertEqual(qwen2.hidden_activation, "silu")
        self.assertEqual(qwen2.layer_types, ())
        self.assertEqual(qwen2.partial_rotary_factor, 1.0)
        self.assertEqual(qwen2.architectures, ("Qwen2ForCausalLM",))
        self._assert_json_dict(asdict(qwen2))

        qwen3 = LlmConfig.from_hf_dict(_qwen3_config())
        self.assertEqual(qwen3.model_type, "qwen3")
        self.assertEqual(qwen3.num_hidden_layers, 28)
        self.assertEqual(qwen3.head_dim, 128)
        self.assertEqual(qwen3.eos_token_ids, (151645,))
        self.assertEqual(qwen3.rope_theta, 1000000.0)

        llama = LlmConfig.from_hf_dict(_llama_config())
        self.assertEqual(llama.model_type, "llama")
        self.assertEqual(llama.num_hidden_layers, 16)
        self.assertEqual(llama.num_attention_heads, 32)
        self.assertEqual(llama.num_key_value_heads, 8)
        self.assertEqual(llama.head_dim, 64)
        self.assertEqual(llama.eos_token_ids, (128001, 128008, 128009))
        self.assertEqual(llama.rope_scaling["rope_type"], "llama3")
        self.assertEqual(llama.rope_theta, 500000.0)

    def test_deepseek_r1_distill_qwen15_config(self) -> None:
        cfg = LlmConfig.from_hf_dict(_deepseek_r1_distill_qwen15_config())
        self.assertEqual(cfg.model_type, "qwen2")
        self.assertEqual(cfg.hidden_size, 1536)
        self.assertEqual(cfg.intermediate_size, 8960)
        self.assertEqual(cfg.num_hidden_layers, 28)
        self.assertEqual(cfg.num_attention_heads, 12)
        self.assertEqual(cfg.num_key_value_heads, 2)
        self.assertEqual(cfg.head_dim, 128)
        self.assertEqual(cfg.vocab_size, 151936)
        self.assertEqual(cfg.rope_theta, 10000.0)
        self.assertEqual(cfg.max_position_embeddings, 131072)
        self.assertEqual(cfg.eos_token_ids, (151645,))
        caps = detect_model_capabilities(cfg)
        self.assertEqual(caps.architecture, "Qwen2ForCausalLM")
        self.assertEqual(caps.text_model_type, "qwen2")
        self.assertFalse(caps.is_hybrid_linear_attention)
        self.assertEqual(caps.state_layout, STATE_LAYOUT_KV_ONLY)
        self.assertFalse(caps.supports_image)
        self.assertEqual(caps.num_full_attention_layers, 28)
        self.assertEqual(caps.num_linear_attention_layers, 0)

    def test_qwen35_nested_text_config(self) -> None:
        raw = _qwen35_config()
        resolved = resolve_text_config(raw)
        self.assertEqual(resolved["hidden_size"], 1024)
        self.assertEqual(resolved["model_type"], "qwen3_5")
        self.assertEqual(raw["text_config"]["hidden_size"], 1024)  # no input mutation
        self.assertEqual(resolve_model_types(raw), ("qwen3_5", "qwen3_5_text"))

        cfg = LlmConfig.from_hf_dict(raw)
        self.assertEqual(cfg.model_type, "qwen3_5")
        self.assertEqual(cfg.text_model_type, "qwen3_5_text")
        self.assertEqual(cfg.hidden_size, 1024)
        self.assertEqual(cfg.intermediate_size, 3584)
        self.assertEqual(cfg.num_hidden_layers, 24)
        self.assertEqual(cfg.num_attention_heads, 8)
        self.assertEqual(cfg.num_key_value_heads, 2)
        self.assertEqual(cfg.head_dim, 256)
        self.assertEqual(cfg.vocab_size, 248320)
        self.assertEqual(cfg.rms_norm_eps, 1e-6)
        self.assertEqual(cfg.rope_theta, 10000000.0)
        self.assertEqual(cfg.max_position_embeddings, 262144)
        self.assertTrue(cfg.tie_word_embeddings)
        self.assertEqual(cfg.eos_token_ids, (248044,))
        self.assertIsNone(cfg.bos_token_id)
        self.assertEqual(cfg.architectures, ("Qwen3_5ForConditionalGeneration",))
        self.assertEqual(len(cfg.layer_types), 24)
        self.assertEqual(cfg.layer_types.count("linear_attention"), 18)
        self.assertEqual(cfg.layer_types.count("full_attention"), 6)
        self.assertEqual(cfg.full_attention_interval, 4)
        self.assertEqual(cfg.linear_num_key_heads, 16)
        self.assertEqual(cfg.linear_num_value_heads, 16)
        self.assertEqual(cfg.linear_key_head_dim, 128)
        self.assertEqual(cfg.linear_value_head_dim, 128)
        self.assertEqual(cfg.linear_conv_kernel_dim, 4)
        self.assertTrue(cfg.attn_output_gate)
        self.assertEqual(cfg.partial_rotary_factor, 0.25)
        self.assertEqual(cfg.mrope_section, (11, 11, 10))
        self.assertTrue(cfg.mrope_interleaved)
        self.assertEqual(cfg.rope_scaling["rope_type"], "default")
        self.assertEqual(cfg.rope_scaling["rope_theta"], 10000000)
        self.assertEqual(cfg.hidden_activation, "silu")
        self.assertIsNotNone(cfg.vision_config)
        self.assertEqual(cfg.image_token_id, 248056)
        self.assertEqual(cfg.video_token_id, 248057)
        self.assertEqual(cfg.vision_start_token_id, 248053)
        self.assertEqual(cfg.vision_end_token_id, 248054)
        self._assert_json_dict(asdict(cfg))

        caps = detect_model_capabilities(raw)
        self.assertIsInstance(caps, ModelCapabilities)
        self.assertEqual(caps.architecture, "Qwen3_5ForConditionalGeneration")
        self.assertEqual(caps.model_type, "qwen3_5")
        self.assertEqual(caps.text_model_type, "qwen3_5_text")
        self.assertTrue(caps.is_hybrid_linear_attention)
        self.assertEqual(caps.state_layout, STATE_LAYOUT_HYBRID_GDN)
        self.assertTrue(caps.supports_image)
        self.assertTrue(caps.supports_video)
        self.assertTrue(caps.has_vision_tower)
        self.assertEqual(caps.num_linear_attention_layers, 18)
        self.assertEqual(caps.num_full_attention_layers, 6)
        self.assertEqual(caps.vision_hidden_size, 768)
        self.assertEqual(caps.vision_depth, 12)
        self.assertEqual(caps.vision_patch_size, 16)
        self.assertEqual(caps.vision_out_hidden_size, 1024)
        self.assertEqual(caps.vision_num_heads, 12)
        self.assertEqual(caps.image_token_id, 248056)
        self.assertEqual(caps.video_token_id, 248057)
        self._assert_json_dict(caps.to_dict())
        self.assertEqual(detect_model_capabilities(cfg), caps)

        clamped = LlmConfig.from_hf_dict(raw, max_layers=4)
        self.assertEqual(clamped.num_hidden_layers, 4)
        self.assertEqual(len(clamped.layer_types), 4)

    def test_gemma3_text_and_wrapper_configs(self) -> None:
        text_raw = _gemma3_text_fields()
        text_cfg = LlmConfig.from_hf_dict(text_raw)
        self.assertEqual(text_cfg.model_type, "gemma3_text")
        self.assertEqual(text_cfg.text_model_type, "gemma3_text")
        self.assertEqual(text_cfg.hidden_size, 1152)
        self.assertEqual(text_cfg.intermediate_size, 6912)
        self.assertEqual(text_cfg.num_hidden_layers, 26)
        self.assertEqual(text_cfg.num_attention_heads, 4)
        self.assertEqual(text_cfg.num_key_value_heads, 1)
        self.assertEqual(text_cfg.head_dim, 256)
        self.assertEqual(text_cfg.vocab_size, 262208)
        self.assertEqual(text_cfg.max_position_embeddings, 131072)
        self.assertEqual(text_cfg.rope_theta, 1000000.0)
        self.assertEqual(text_cfg.rope_local_base_freq, 10000.0)
        self.assertEqual(text_cfg.rope_scaling["rope_type"], "linear")
        self.assertEqual(text_cfg.sliding_window, 512)
        self.assertEqual(text_cfg.sliding_window_pattern, 6)
        self.assertEqual(text_cfg.attn_logit_softcapping, 50.0)
        self.assertEqual(text_cfg.final_logit_softcapping, 30.0)
        self.assertEqual(text_cfg.query_pre_attn_scalar, 256.0)
        self.assertEqual(text_cfg.hidden_activation, "gelu_pytorch_tanh")
        self.assertEqual(text_cfg.eos_token_ids, (1, 106))
        caps_text = detect_model_capabilities(text_raw)
        self.assertEqual(caps_text.architecture, "gemma3_text")
        self.assertFalse(caps_text.supports_image)
        self.assertFalse(caps_text.is_hybrid_linear_attention)
        self.assertEqual(caps_text.state_layout, STATE_LAYOUT_KV_ONLY)
        self.assertEqual(caps_text.sliding_window, 512)
        self.assertEqual(caps_text.sliding_window_pattern, 6)
        self.assertEqual(caps_text.attn_logit_softcapping, 50.0)
        self.assertEqual(caps_text.final_logit_softcapping, 30.0)
        self.assertEqual(caps_text.query_pre_attn_scalar, 256.0)

        wrapper_raw = _gemma3_wrapper_config()
        wrapper = LlmConfig.from_hf_dict(wrapper_raw)
        self.assertEqual(wrapper.model_type, "gemma3")
        self.assertEqual(wrapper.text_model_type, "gemma3_text")
        self.assertEqual(resolve_model_types(wrapper_raw), ("gemma3", "gemma3_text"))
        self.assertEqual(wrapper.hidden_size, 1152)
        self.assertEqual(wrapper.head_dim, 256)
        self.assertEqual(wrapper.sliding_window, 512)
        self.assertEqual(wrapper.attn_logit_softcapping, 50.0)
        self.assertEqual(wrapper.architectures, ("Gemma3ForConditionalGeneration",))
        self.assertEqual(wrapper.image_token_id, 262144)
        self.assertIsNotNone(wrapper.vision_config)
        caps_wrap = detect_model_capabilities(wrapper_raw)
        self.assertEqual(caps_wrap.architecture, "Gemma3ForConditionalGeneration")
        self.assertTrue(caps_wrap.supports_image)
        self.assertTrue(caps_wrap.has_vision_tower)
        self.assertFalse(caps_wrap.is_hybrid_linear_attention)
        self.assertEqual(caps_wrap.state_layout, STATE_LAYOUT_KV_ONLY)
        self.assertEqual(caps_wrap.vision_hidden_size, 1152)
        self.assertEqual(caps_wrap.vision_depth, 27)
        self.assertEqual(caps_wrap.vision_patch_size, 14)
        self.assertEqual(caps_wrap.vision_out_hidden_size, 2560)
        self.assertEqual(caps_wrap.vision_num_heads, 16)
        self._assert_json_dict(asdict(wrapper))
        self._assert_json_dict(caps_wrap.to_dict())

    def test_hf_edge_defaults_and_normalization(self) -> None:
        raw = {
            "model_type": " Qwen2 ",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "vocab_size": 100,
            "eos_token_id": None,
            "bos_token_id": None,
        }
        cfg = LlmConfig.from_hf_dict(raw)
        self.assertEqual(cfg.num_key_value_heads, 4)
        self.assertEqual(cfg.head_dim, 16)
        self.assertEqual(cfg.eos_token_ids, (2,))
        self.assertIsNone(cfg.bos_token_id)
        self.assertEqual(cfg.rms_norm_eps, 1e-5)
        self.assertEqual(cfg.rope_theta, 10000.0)
        self.assertEqual(cfg.max_position_embeddings, 4096)
        self.assertFalse(cfg.tie_word_embeddings)
        self.assertEqual(normalize_model_type(raw["model_type"]), "qwen2")
        self.assertEqual(normalize_model_type(None), "llama")
        self.assertEqual(cfg.model_type, "qwen2")
        self.assertEqual(cfg.text_model_type, "qwen2")
        self.assertEqual(resolve_model_types(raw), ("qwen2", "qwen2"))

        mixed_case_nested = {
            "model_type": "  Qwen3_5\t",
            "text_config": {"model_type": " Qwen3_5_Text "},
        }
        self.assertEqual(resolve_model_types(mixed_case_nested), ("qwen3_5", "qwen3_5_text"))
        self.assertEqual(resolve_text_config(mixed_case_nested)["model_type"], "qwen3_5")

    def test_resolve_text_config_token_id_precedence(self) -> None:
        raw = {
            "model_type": " Gemma3 ",
            "bos_token_id": 1,
            "eos_token_id": [2, 3],
            "image_token_id": 99,
            "text_config": {
                "model_type": " Gemma3_Text ",
                "bos_token_id": 7,
                "eos_token_id": 8,
                "hidden_size": 16,
            },
        }
        resolved = resolve_text_config(raw)
        self.assertEqual(resolved["model_type"], "gemma3")
        self.assertEqual(resolved["bos_token_id"], 7)
        self.assertEqual(resolved["eos_token_id"], 8)
        self.assertEqual(resolved["image_token_id"], 99)
        self.assertEqual(resolve_model_types(raw), ("gemma3", "gemma3_text"))

    def test_gemma3_nested_rope_parameters_config(self) -> None:
        raw = _gemma3_nested_rope_config()
        cfg = LlmConfig.from_hf_dict(raw)
        self.assertEqual(cfg.model_type, "gemma3_text")
        self.assertEqual(cfg.hidden_size, 1152)
        self.assertEqual(cfg.num_hidden_layers, 26)
        self.assertEqual(cfg.layer_types.count("full_attention"), 4)
        self.assertEqual(cfg.layer_types.count("sliding_attention"), 22)
        self.assertEqual(cfg.rope_theta, 1000000.0)
        self.assertEqual(cfg.rope_local_base_freq, 10000.0)
        self.assertIsNone(cfg.rope_scaling)
        self.assertEqual(cfg.partial_rotary_factor, 1.0)
        self.assertEqual(cfg.max_position_embeddings, 32768)
        self.assertEqual(cfg.sliding_window, 512)
        self.assertEqual(cfg.sliding_window_pattern, 6)
        self.assertEqual(cfg.hidden_activation, "gelu_pytorch_tanh")
        self.assertEqual(cfg.eos_token_ids, (1, 106))
        caps = detect_model_capabilities(raw)
        self.assertEqual(caps.architecture, "Gemma3ForCausalLM")
        self.assertFalse(caps.is_hybrid_linear_attention)
        self.assertEqual(caps.state_layout, STATE_LAYOUT_KV_ONLY)
        self.assertEqual(caps.num_full_attention_layers, 4)
        self.assertEqual(caps.num_linear_attention_layers, 0)

        wrapper = {
            "model_type": "gemma3",
            "architectures": ["Gemma3ForConditionalGeneration"],
            "text_config": raw,
            "vision_config": {"hidden_size": 1152, "depth": 27},
        }
        wrapped = LlmConfig.from_hf_dict(wrapper)
        self.assertEqual(wrapped.model_type, "gemma3")
        self.assertEqual(wrapped.text_model_type, "gemma3_text")
        self.assertEqual(wrapped.rope_theta, 1000000.0)
        self.assertEqual(wrapped.rope_local_base_freq, 10000.0)
        self.assertIsNone(wrapped.rope_scaling)

        scaled = json.loads(json.dumps(raw))
        scaled["rope_parameters"]["full_attention"] = {
            "rope_theta": 1000000,
            "rope_type": "linear",
            "factor": 2.0,
        }
        scaled_cfg = LlmConfig.from_hf_dict(scaled)
        self.assertEqual(scaled_cfg.rope_theta, 1000000.0)
        self.assertEqual(scaled_cfg.rope_local_base_freq, 10000.0)
        self.assertEqual(scaled_cfg.rope_scaling["rope_type"], "linear")
        self.assertEqual(scaled_cfg.rope_scaling["factor"], 2.0)

    def test_infer_llm_config_uses_nested_text_config(self) -> None:
        build_root = Path(get_build_dir())
        build_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(build_root)) as td:
            tmp = Path(td)
            (tmp / "config.json").write_text(
                json.dumps(_qwen35_config()), encoding="utf-8"
            )
            cfg = _infer_llm_config(_tiny_graph(), [tmp])
            self.assertEqual(cfg.model_type, "qwen3_5")
            self.assertEqual(cfg.text_model_type, "qwen3_5_text")
            self.assertEqual(cfg.hidden_size, 1024)
            self.assertEqual(cfg.intermediate_size, 3584)
            self.assertEqual(cfg.num_hidden_layers, 24)
            self.assertEqual(cfg.num_attention_heads, 8)
            self.assertEqual(cfg.num_key_value_heads, 2)
            self.assertEqual(cfg.head_dim, 256)
            self.assertEqual(cfg.vocab_size, 248320)
            self.assertEqual(cfg.rope_theta, 10000000.0)
            self.assertEqual(len(cfg.layer_types), 24)
            self.assertEqual(cfg.linear_num_key_heads, 16)
            self.assertEqual(cfg.linear_conv_kernel_dim, 4)
            self.assertTrue(cfg.attn_output_gate)
            self.assertEqual(cfg.mrope_section, (11, 11, 10))
            self.assertTrue(cfg.mrope_interleaved)
            self.assertEqual(cfg.eos_token_ids, (248044,))
            self.assertIsNone(cfg.bos_token_id)
            self.assertEqual(cfg.hidden_activation, "silu")
            self.assertIsNotNone(cfg.vision_config)

        with tempfile.TemporaryDirectory(dir=str(build_root)) as td:
            tmp = Path(td)
            (tmp / "config.json").write_text(
                json.dumps(_deepseek_r1_distill_qwen15_config()), encoding="utf-8"
            )
            cfg = _infer_llm_config(_tiny_graph(), [tmp])
            self.assertEqual(cfg.model_type, "qwen2")
            self.assertEqual(cfg.hidden_size, 1536)
            self.assertEqual(cfg.intermediate_size, 8960)
            self.assertEqual(cfg.num_hidden_layers, 28)
            self.assertEqual(cfg.num_attention_heads, 12)
            self.assertEqual(cfg.num_key_value_heads, 2)
            self.assertEqual(cfg.head_dim, 128)
            self.assertEqual(cfg.vocab_size, 151936)
            self.assertEqual(cfg.rope_theta, 10000.0)

    @unittest.skipUnless(_CACHED_QWEN35_CONFIG.is_file(), "cached Qwen3.5 config.json not present")
    def test_cached_qwen35_config_and_infer(self) -> None:
        raw = json.loads(_CACHED_QWEN35_CONFIG.read_text(encoding="utf-8"))
        cfg = LlmConfig.from_hf_dict(raw)
        self.assertEqual(cfg.model_type, "qwen3_5")
        self.assertEqual(cfg.text_model_type, "qwen3_5_text")
        self.assertEqual(cfg.hidden_size, 1024)
        self.assertEqual(cfg.intermediate_size, 3584)
        self.assertEqual(cfg.num_hidden_layers, 24)
        self.assertEqual(cfg.num_attention_heads, 8)
        self.assertEqual(cfg.num_key_value_heads, 2)
        self.assertEqual(cfg.head_dim, 256)
        self.assertEqual(cfg.vocab_size, 248320)
        self.assertEqual(cfg.rope_theta, 10000000.0)
        self.assertEqual(cfg.partial_rotary_factor, 0.25)
        self.assertEqual(cfg.mrope_section, (11, 11, 10))
        self.assertTrue(cfg.mrope_interleaved)
        self.assertEqual(cfg.layer_types.count("linear_attention"), 18)
        self.assertEqual(cfg.layer_types.count("full_attention"), 6)
        self.assertEqual(cfg.eos_token_ids, (248044,))
        caps = detect_model_capabilities(cfg)
        self.assertTrue(caps.is_hybrid_linear_attention)
        self.assertEqual(caps.state_layout, STATE_LAYOUT_HYBRID_GDN)
        self.assertTrue(caps.supports_image)

        inferred = _infer_llm_config(_tiny_graph(), [_CACHED_QWEN35_SRC])
        self.assertEqual(inferred, cfg)

    def test_genai_model_type_mapping_for_new_configs(self) -> None:
        build_root = Path(get_build_dir())
        build_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(build_root)) as td:
            onnx_path = Path(td) / "model.onnx"
            graph = helper.make_graph(
                [],
                "genai_type_stub",
                [helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 1])],
                [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, 8])],
            )
            model = helper.make_model(
                graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
            )
            onnx.save(model, str(onnx_path))
            qwen35 = build_genai_config_dict(onnx_path, asdict(LlmConfig.from_hf_dict(_qwen35_config())))
            # GenAI 0.20 reserves bare `qwen3_5` for the multimodal model-package API;
            # flat text-decoder bundles must emit `qwen3_5_text`.
            self.assertEqual(qwen35["model"]["type"], "qwen3_5_text")
            deepseek = build_genai_config_dict(
                onnx_path, asdict(LlmConfig.from_hf_dict(_deepseek_r1_distill_qwen15_config()))
            )
            self.assertEqual(deepseek["model"]["type"], "qwen2")
            qwen3 = build_genai_config_dict(
                onnx_path, asdict(LlmConfig.from_hf_dict(_qwen3_config()))
            )
            self.assertEqual(qwen3["model"]["type"], "qwen3")
            gemma3 = build_genai_config_dict(
                onnx_path, asdict(LlmConfig.from_hf_dict(_gemma3_wrapper_config()))
            )
            # Bare `gemma3` is a multimodal package type in GenAI 0.20; text decoders
            # (including Gemma3-1B) must use `gemma3_text`.
            self.assertEqual(gemma3["model"]["type"], "gemma3_text")
            gemma3_text = build_genai_config_dict(
                onnx_path, asdict(LlmConfig.from_hf_dict(_gemma3_text_fields()))
            )
            self.assertEqual(gemma3_text["model"]["type"], "gemma3_text")


if __name__ == "__main__":
    unittest.main()
