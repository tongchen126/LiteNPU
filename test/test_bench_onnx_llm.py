#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unit tests for `litenpu.bench.onnx_llm` (generalized LLM benchmark)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from litenpu.bench.onnx_llm import (
    DEFAULT_SUITES,
    LLMBenchError,
    ServerConfig,
    fit_linear,
    format_llm_benchmark_markdown,
    load_bundle_summary,
    make_prompt,
    parse_targets_csv,
)
from litenpu.bench.onnx_llm.bench import LlmBenchClient


class BenchOnnxLlmUnitTests(unittest.TestCase):
    def test_fit_linear_exact(self) -> None:
        fit = fit_linear([1.0, 2.0, 3.0, 4.0], [3.0, 5.0, 7.0, 9.0])
        self.assertAlmostEqual(fit["slope_s"], 2.0, places=9)
        self.assertAlmostEqual(fit["intercept_s"], 1.0, places=9)
        self.assertAlmostEqual(fit["r2"], 1.0, places=9)

    def test_fit_linear_rejects_degenerate(self) -> None:
        with self.assertRaises(ValueError):
            fit_linear([1.0], [2.0])
        with self.assertRaises(ValueError):
            fit_linear([1.0, 1.0], [2.0, 3.0])

    def test_make_prompt_nonce_breaks_prefix(self) -> None:
        a = make_prompt(64, "alpha")
        b = make_prompt(64, "beta")
        self.assertNotEqual(a, b)
        self.assertFalse(a.startswith(b[:12]))
        self.assertNotIn("/", a.split(":", 1)[0])

    def test_parse_targets_csv(self) -> None:
        self.assertEqual(parse_targets_csv("64,128, 256"), (64, 128, 256))
        with self.assertRaises(LLMBenchError):
            parse_targets_csv("")

    def test_load_bundle_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            manifest = {
                "repo_id": "Org/Model",
                "architecture": "per_token_dynamic_w4a8_4island",
                "prefill_m": 32,
                "lm_head_dtype": "fp16",
                "estimated_vram_1x_bytes": 1024 * 1024,
                "llm_config": {
                    "model_type": "qwen3",
                    "hidden_size": 1024,
                    "num_hidden_layers": 28,
                    "vocab_size": 151936,
                },
            }
            (bdir / "llm_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            summary = load_bundle_summary(bdir)
            self.assertTrue(summary["manifest_present"])
            self.assertEqual(summary["label"], "Org/Model")
            self.assertEqual(summary["llm_config"]["num_hidden_layers"], 28)
            self.assertEqual(summary["estimated_vram_1x_bytes"], 1024 * 1024)

    def test_format_markdown_contains_headline_metrics(self) -> None:
        report = {
            "model": "Org/Model",
            "time": "2026-01-01 00:00:00",
            "endpoint": "http://127.0.0.1:8000/v1",
            "api": "chat",
            "suites": list(DEFAULT_SUITES),
            "total_bench_s": 1.5,
            "bundle": {
                "llm_config": {
                    "model_type": "qwen3",
                    "num_hidden_layers": 28,
                    "hidden_size": 1024,
                    "vocab_size": 151936,
                },
                "estimated_vram_1x_bytes": 256 * 1024 * 1024,
            },
            "health_start": {
                "device_name": "npu-pci",
                "uri": "npu://0",
                "backend": "ort",
                "vram_allocated_mib": 256.0,
                "hw_telemetry": {"failed_jobs": 0, "mem_total_bytes": 2 * 1024**3},
            },
            "prefill": {
                "rows": [{"target": 512, "prompt_tokens": 512, "total_s": 1.0,
                          "effective_tok_per_s": 512.0, "cached_tokens": 0}],
                "fit": {"prefill_tok_per_s": 512.0, "intercept_s": 0.0,
                        "ms_per_token": 1.953, "r2": 1.0},
            },
            "decode": {
                "rows": [{"max_tokens": 64, "completion_tokens": 64, "total_s": 2.0,
                          "effective_e2e_tok_per_s": 32.0, "finish_reason": "length"}],
                "fit": {"decode_tok_per_s": 30.0, "intercept_s": 0.1,
                        "ms_per_token": 33.3, "r2": 0.99},
            },
            "opentpu_reference": {
                "prompt_tokens": 512,
                "prefill_tok_per_s": 512.0,
                "decode_completion_tokens": 64,
                "decode_tok_per_s": 30.0,
                "decode_e2e_tok_per_s": 28.0,
                "finish_reason": "length",
            },
        }
        md = format_llm_benchmark_markdown([report])
        self.assertIn("Org/Model", md)
        self.assertIn("512.0", md)
        self.assertIn("30.00", md)
        self.assertIn("2048.0", md)

    def test_client_url_normalization_and_payload(self) -> None:
        client = LlmBenchClient("http://127.0.0.1:8123/v1")
        self.assertEqual(client._root_url(), "http://127.0.0.1:8123")
        self.assertEqual(
            client._endpoint_url("chat/completions"),
            "http://127.0.0.1:8123/v1/chat/completions",
        )
        client.model_id = "m"
        payload = client._payload("hi", 4, user="u", stream=True)
        self.assertEqual(payload["model"], "m")
        self.assertEqual(payload["max_tokens"], 4)
        self.assertEqual(payload["messages"], [{"role": "user", "content": "hi"}])
        self.assertEqual(payload["stream_options"], {"include_usage": True})

    def test_server_config_defaults_disable_kv_prefix_cache(self) -> None:
        cfg = ServerConfig(bundle_dir=Path("."))
        self.assertEqual(cfg.max_kv_slots, 0)
        self.assertEqual(cfg.backend, "ort")


if __name__ == "__main__":
    unittest.main()
