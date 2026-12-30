#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Tests for independent multi-turn LLM chat & KV-cache sessions (`chat_ort_litenpu.py` & `chat_genai_litenpu.py`).

Covers BOTH standalone engines (`LitenpuOrtChatSession` and `LitenpuGenaiChatSession`)
on `mock://2` and live RK-XCKU5P `npu://` across BOTH 1-shard (`serial`) and
2-shard (`llm_decoder` `tp2`) bundles:
  * Incremental multi-turn KV-cache reuse (zero re-prefill of earlier turns).
  * Exact bit-for-bit greedy token parity across 3 turns between `ort` and `genai`,
    and between 1-shard and 2-shard (`tp2`) bundles.
  * O(1) KV-cache rollback (`undo()`) and deterministic regeneration + `clear()`.
  * Stop-string rollback, REPL validation, Turn-1 prompt truncation, and RoPE-safe
    sliding-window context compaction when exceeding `max_context_len`.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import numpy as np
import onnx
from onnx import helper, numpy_helper

from litenpu.demo.app_common.llm.rewrite_onnx_llm_litenpu import rewrite_onnx_llm_bundle
from litenpu.common import (
    HardwareConfig,
    HWFeature,
    get_build_dir,
    get_tool_env,
    load_hw_config_from_dir,
)
from test.harness.llm_fixtures import (
    build_synthetic_onnx_llm,
    ensure_mock_ort_plugin_build,
    resolve_live_hw_ort_env,
    write_minimal_hf_tokenizer,
    write_tp2_test_policy,
)


_REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_causal_llm_onnx(src_onnx: Path, dst_onnx: Path) -> Path:
    """Attach a standard causal mask (`k_pos > q_pos -> -1e9`) and EOS suppression to the synthetic LLM."""
    model = onnx.load(str(src_onnx))
    g = model.graph
    g.initializer.extend(
        [
            numpy_helper.from_array(np.array(0, dtype=np.int64), "causal_zero"),
            numpy_helper.from_array(np.array(1, dtype=np.int64), "causal_one"),
            numpy_helper.from_array(np.array([0], dtype=np.int64), "causal_axes_0"),
            numpy_helper.from_array(np.array([1], dtype=np.int64), "causal_axes_1"),
            numpy_helper.from_array(np.array([0, 1], dtype=np.int64), "causal_axes_01"),
            numpy_helper.from_array(np.array(0.0, dtype=np.float32), "causal_zero_f"),
            numpy_helper.from_array(np.array(-1e9, dtype=np.float32), "causal_neg_inf"),
        ]
    )
    prefix_nodes = [
        helper.make_node("Shape", ["input_ids"], ["causal_in_shape"]),
        helper.make_node("Gather", ["causal_in_shape", "causal_one"], ["causal_s_len"], axis=0),
        helper.make_node("Shape", ["attention_mask"], ["causal_am_shape"]),
        helper.make_node("Gather", ["causal_am_shape", "causal_one"], ["causal_t_len"], axis=0),
        helper.make_node("Sub", ["causal_t_len", "causal_s_len"], ["causal_p_len"]),
        helper.make_node("Range", ["causal_p_len", "causal_t_len", "causal_one"], ["causal_q_1d"]),
        helper.make_node("Range", ["causal_zero", "causal_t_len", "causal_one"], ["causal_k_1d"]),
        helper.make_node("Unsqueeze", ["causal_q_1d", "causal_axes_1"], ["causal_q_2d"]),
        helper.make_node("Unsqueeze", ["causal_k_1d", "causal_axes_0"], ["causal_k_2d"]),
        helper.make_node("Greater", ["causal_k_2d", "causal_q_2d"], ["causal_future"]),
        helper.make_node(
            "Where", ["causal_future", "causal_neg_inf", "causal_zero_f"], ["causal_bias_2d"]
        ),
        helper.make_node("Unsqueeze", ["causal_bias_2d", "causal_axes_01"], ["causal_bias_4d"]),
    ]
    new_nodes = list(prefix_nodes)
    eos_suppress = np.zeros((1, 1, 256), dtype=np.float32)
    eos_suppress[0, 0, :3] = -10.0
    g.initializer.append(numpy_helper.from_array(eos_suppress, "causal_eos_suppress"))
    for node in g.node:
        if node.op_type == "Softmax":
            masked_name = f"{node.input[0]}_causal"
            new_nodes.append(
                helper.make_node("Add", [node.input[0], "causal_bias_4d"], [masked_name])
            )
            node.input[0] = masked_name
        if "logits" in node.output:
            idx = list(node.output).index("logits")
            node.output[idx] = "logits_pre_eos_bias"
            new_nodes.append(node)
            new_nodes.append(
                helper.make_node(
                    "Add", ["logits_pre_eos_bias", "causal_eos_suppress"], ["logits"]
                )
            )
            continue
        new_nodes.append(node)
    del g.node[:]
    g.node.extend(new_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(dst_onnx))
    return dst_onnx


class TestChatMultiTurn(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("gcc") is None or shutil.which("make") is None:
            raise unittest.SkipTest("gcc/make unavailable")
        cls.has_genai = importlib.util.find_spec("onnxruntime_genai") is not None

        cls.work = Path(get_build_dir()) / "test_chat_multi_turn"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.src_dir = cls.work / "src_q4"
        raw_q4_onnx = build_synthetic_onnx_llm(cls.src_dir, mode="q4_opset14")
        cls.q4_onnx = _make_causal_llm_onnx(raw_q4_onnx, cls.src_dir / "model_q4_causal.onnx")
        write_minimal_hf_tokenizer(cls.src_dir, vocab_size=256)

        cls.tp2_policy = write_tp2_test_policy(cls.work / "chat_tp2_policy.json")

        cls.mock_dir = ensure_mock_ort_plugin_build()

    def _run_chat_lifecycle_subproc(
        self,
        bundle_ser: Path,
        bundle_tp2: Path,
        plugin_so: Path,
        uri: str,
        *,
        test_genai: bool,
    ) -> None:
        worker = (
            "import sys\n"
            "from pathlib import Path\n"
            "from litenpu.demo.app_common.llm.chat_common import ChatConfig, handle_chat_command\n"
            "from litenpu.demo.app_common.llm.chat_ort_litenpu import LitenpuOrtChatSession\n"
            "b_ser, b_tp2, plug, uri = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]\n"
            "check_genai = (sys.argv[5] == '1')\n"
            "session_ctors = [('ort', LitenpuOrtChatSession)]\n"
            "if check_genai:\n"
            "    from litenpu.demo.app_common.llm.chat_genai_litenpu import LitenpuGenaiChatSession\n"
            "    session_ctors.append(('genai', LitenpuGenaiChatSession))\n"
            "turn_ids_by_key = {}\n"
            "stop_followup_by_engine = {}\n"
            "for b_tag, bdir in (('ser', b_ser), ('tp2', b_tp2)):\n"
            "    for eng, ctor in session_ctors:\n"
            "        cfg = ChatConfig(system_prompt='sys', max_new_tokens=6, max_context_len=99999, temperature=0.0, repetition_penalty=1.0)\n"
            "        with ctor(bdir, plug, uri, config=cfg) as s:\n"
            "            assert s.cfg.max_context_len == 512, f'expected pre-clamp to 512, got {s.cfg.max_context_len}'\n"
            "            # 1. 3-turn incremental KV-cache reuse\n"
            "            r1 = s.send('hello fpga npu', stream=False)\n"
            "            assert r1['kv_reused_tokens'] == 0 and r1['prefill_new_tokens'] > 0, r1\n"
            "            kv_after_1 = r1['kv_total_tokens']\n"
            "            r2 = s.send('tile matrix fast', stream=False)\n"
            "            assert r2['kv_reused_tokens'] > 0 and r2['prefill_new_tokens'] < r2['kv_total_tokens'], r2\n"
            "            r3 = s.send('onnx genai cache', stream=False)\n"
            "            assert r3['kv_reused_tokens'] > r2['kv_reused_tokens'], (r2, r3)\n"
            "            turn_ids_by_key[(b_tag, eng)] = [r1['generated_ids'], r2['generated_ids'], r3['generated_ids']]\n"
            "            if b_tag == 'tp2':\n"
            "                # 2. O(1) undo() rollback & deterministic replay of Turn 2\n"
            "                assert s.undo() is not None  # pop Turn 3\n"
            "                assert s.undo() is not None  # pop Turn 2\n"
            "                assert s.kv_token_count == kv_after_1, (s.kv_token_count, kv_after_1)\n"
            "                r2_replay = s.send('tile matrix fast', stream=False)\n"
            "                assert r2_replay['generated_ids'] == r2['generated_ids'], (r2_replay, r2)\n"
            "                # 3. stop_strings must roll stop tokens out of KV-cache in BOTH engines\n"
            "                s.clear()\n"
            "                assert s.kv_token_count == 0 and len(s.turns) == 0\n"
            "                stop_s = ''\n"
            "                for i in range(2, len(r1['generated_ids'])):\n"
            "                    cand_s = s.backend.decode(r1['generated_ids'][i : i + 2])\n"
            "                    if cand_s:\n"
            "                        stop_s = cand_s\n"
            "                        break\n"
            "                assert stop_s, f'expected non-empty stop string from {r1[\"generated_ids\"]}'\n"
            "                s.cfg.stop_strings = (stop_s,)\n"
            "                r_stop = s.send('hello fpga npu', stream=False)\n"
            "                assert stop_s not in r_stop['response'], (stop_s, r_stop)\n"
            "                assert len(r_stop['generated_ids']) < len(r1['generated_ids']), (r_stop, r1)\n"
            "                assert r_stop['kv_total_tokens'] == r_stop['prefill_new_tokens'] + len(r_stop['generated_ids']), r_stop\n"
            "                s.cfg.stop_strings = ()\n"
            "                r_after = s.send('tile matrix fast', stream=False)\n"
            "                assert r_after['kv_reused_tokens'] == r_stop['kv_total_tokens'], (r_after, r_stop)\n"
            "                stop_followup_by_engine[eng] = (r_stop['generated_ids'], r_after['generated_ids'])\n"
            "                # 4. REPL malformed numeric args must not raise ValueError\n"
            "                ev = []\n"
            "                assert handle_chat_command('/temp not_a_num', s, stream=False, quiet_metrics=True, events=ev) is True\n"
            "                assert handle_chat_command('/max_tokens -3', s, stream=False, quiet_metrics=True, events=ev) is True\n"
            "                assert handle_chat_command('/top_p 2.5', s, stream=False, quiet_metrics=True, events=ev) is True\n"
            "                # 5. Turn-1 overlong user prompt truncates cleanly via public send() within budget\n"
            "                s.cfg.max_context_len = 64\n"
            "                s.clear()\n"
            "                r_over = s.send('hello world ' * 200, stream=False)\n"
            "                assert r_over['prefill_new_tokens'] + s.cfg.max_new_tokens <= 64, r_over\n"
            "                assert r_over['kv_total_tokens'] <= 64 and r_over['generated_tokens'] >= 1, r_over\n"
            "                # 6. Tight max_context_len + public REPL /max_tokens triggers RoPE-safe sliding eviction\n"
            "                s.cfg.max_context_len = 110\n"
            "                s.clear()\n"
            "                assert handle_chat_command('/max_tokens 10', s, stream=False, quiet_metrics=True, events=ev) is True\n"
            "                evict_sum = 0\n"
            "                for k in range(5):\n"
            "                    rk = s.send(f'turn {k} hello world fpga npu tile cache', stream=False)\n"
            "                    assert rk['kv_total_tokens'] <= 110, rk\n"
            "                    assert rk['generated_tokens'] >= 1, rk\n"
            "                    if 'hw_telemetry' in rk:\n"
            "                        assert rk['hw_telemetry']['failed_jobs'] == 0, rk\n"
            "                    evict_sum += rk['evicted_turns']\n"
            "                assert evict_sum >= 1, f'expected sliding eviction for {eng}'\n"
            "# Bit-exact greedy 3-turn parity across BOTH 1-shard vs 2-shard AND ort vs genai!\n"
            "ref_ids = turn_ids_by_key[('ser', 'ort')]\n"
            "for key, vals in turn_ids_by_key.items():\n"
            "    assert vals == ref_ids, f'mismatch for {key}: {vals} != {ref_ids}'\n"
            "if check_genai and stop_followup_by_engine:\n"
            "    assert stop_followup_by_engine['ort'] == stop_followup_by_engine['genai'], stop_followup_by_engine\n"
            "print('CHAT_MULTI_TURN_OK', sorted(str(k) for k in turn_ids_by_key.keys()))\n"
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                worker,
                str(bundle_ser),
                str(bundle_tp2),
                str(plugin_so),
                uri,
                "1" if test_genai else "0",
            ],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"multi-turn chat test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("CHAT_MULTI_TURN_OK", proc.stdout)

    def test_multi_turn_chat_mock(self) -> None:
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
        ser_dir = self.work / "bundle_chat_ser_mock"
        tp2_dir = self.work / "bundle_chat_tp2_mock"
        man_ser = rewrite_onnx_llm_bundle(
            self.q4_onnx, hw_cfg, ser_dir, prefill_m=32, lm_head_dtype="keep", workers=2,
            parallel_profile="serial", num_cores=1, policy_path=self.tp2_policy,
        )
        man_tp2 = rewrite_onnx_llm_bundle(
            self.q4_onnx, hw_cfg, tp2_dir, prefill_m=32, lm_head_dtype="keep", workers=2,
            parallel_profile="llm_decoder", num_cores=2, policy_path=self.tp2_policy,
        )
        self.assertEqual(man_ser["total_cpu_fallback_steps"], 0)
        self.assertEqual(man_tp2["sharded_islands"], 8)
        self._run_chat_lifecycle_subproc(
            ser_dir,
            tp2_dir,
            self.mock_dir / "liblitenpu_ort.so",
            "mock://2?features=15&onchip_kb=64",
            test_genai=self.has_genai,
        )

    def test_multi_turn_chat_live_hw(self) -> None:
        hw_uri, hw_path, plugin_so = resolve_live_hw_ort_env(self)
        hw_cfg = load_hw_config_from_dir(hw_path)
        ser_dir = self.work / "bundle_chat_ser_live"
        tp2_dir = self.work / "bundle_chat_tp2_live"
        man_ser = rewrite_onnx_llm_bundle(
            self.q4_onnx, hw_cfg, ser_dir, prefill_m=32, lm_head_dtype="keep", workers=2,
            parallel_profile="serial", num_cores=1, policy_path=self.tp2_policy,
        )
        man_tp2 = rewrite_onnx_llm_bundle(
            self.q4_onnx, hw_cfg, tp2_dir, prefill_m=32, lm_head_dtype="keep", workers=2,
            parallel_profile="llm_decoder", num_cores=2, policy_path=self.tp2_policy,
        )
        self.assertEqual(man_ser["total_cpu_fallback_steps"], 0)
        self.assertEqual(man_tp2["sharded_islands"], 8)
        self._run_chat_lifecycle_subproc(
            ser_dir,
            tp2_dir,
            plugin_so,
            hw_uri,
            test_genai=self.has_genai,
        )


if __name__ == "__main__":
    unittest.main()
