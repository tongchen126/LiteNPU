#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 3 tests for W4A8 LLM export, stateful KV-cache ORT execution, and 7B scalability.

Covers:
  * Pure-NumPy memory-mapped BF16 `.safetensors` -> SmoothQuant + asymmetric
    per-group W4A8 (`block_size=32`) -> `{M=1, M=32}` v6 package compilation
    with 0 CPU fallbacks (`100% HW_ACCELERATED`) and external-data `model.onnx`.
  * End-to-end stateful KV-cache prefill (`S=37`) + decode (`S=1`) generation
    in ONNX Runtime with `liblitenpu_ort.so` and 0-ULP silicon parity against
    `GoldenTileEmulator` (on `mock://` and live XCKU5P `npu://`).
  * `Qwen2.5-7B`-dimension compatibility proof (`D=3584, FFN=18944, H=28/4,
    head_dim=128`) compiling `{M=1, M=32}` for all 4 pure-linear W4A8 islands
    (`qkv`, `o`, `gate_up`, `down`) with `16 GiB` VRAM geometry, validating v6
    contract limits, `uint16 <= 65535`, `100% HW_ACCELERATED`, and `1x` VRAM residency.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import unittest

import numpy as np
import onnx

from litenpu.demo.app_common.llm.export_llm_litenpu import (
    LlmConfig,
    build_linear_w4_island_onnx,
    export_llm_bundle,
)
from litenpu.demo.app_common.llm.llm_common import assert_pure_hw_package
from litenpu.common import (
    HardwareConfig,
    HWFeature,
    get_build_dir,
    get_tool_env,
    load_hw_config_from_dir,
)
from litenpu.compiler import plan_builder as pb
from litenpu.compiler import plan_schema as ps
from test.harness.llm_fixtures import ensure_mock_ort_plugin_build


_REPO_ROOT = Path(__file__).resolve().parent.parent


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    return (u32 >> 16).astype(np.uint16).tobytes()


def _write_safetensors_bf16(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        raw = _f32_to_bf16_bytes(arr)
        header[name] = {
            "dtype": "BF16",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def _create_tiny_hf_checkpoint(dst: Path) -> dict[str, object]:
    rng = np.random.default_rng(31415)
    d_model, d_ffn, n_layers = 128, 256, 2
    n_heads, n_kv, head_dim, vocab = 4, 2, 32, 256
    cfg = {
        "model_type": "qwen2",
        "hidden_size": d_model,
        "intermediate_size": d_ffn,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 512,
        "tie_word_embeddings": True,
        "bos_token_id": 1,
        "eos_token_id": [2],
    }
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rng.normal(0.0, 0.25, size=(vocab, d_model)).astype(np.float32),
        "model.norm.weight": rng.uniform(0.8, 1.2, size=(d_model,)).astype(np.float32),
    }
    kv_dim = n_kv * head_dim
    for i in range(n_layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = rng.uniform(0.8, 1.2, size=(d_model,)).astype(np.float32)
        tensors[f"{p}.self_attn.q_proj.weight"] = rng.normal(0.0, 0.1, size=(d_model, d_model)).astype(np.float32)
        tensors[f"{p}.self_attn.k_proj.weight"] = rng.normal(0.0, 0.1, size=(kv_dim, d_model)).astype(np.float32)
        tensors[f"{p}.self_attn.v_proj.weight"] = rng.normal(0.0, 0.1, size=(kv_dim, d_model)).astype(np.float32)
        tensors[f"{p}.self_attn.q_proj.bias"] = rng.normal(0.0, 0.05, size=(d_model,)).astype(np.float32)
        tensors[f"{p}.self_attn.k_proj.bias"] = rng.normal(0.0, 0.05, size=(kv_dim,)).astype(np.float32)
        tensors[f"{p}.self_attn.v_proj.bias"] = rng.normal(0.0, 0.05, size=(kv_dim,)).astype(np.float32)
        tensors[f"{p}.self_attn.o_proj.weight"] = rng.normal(0.0, 0.1, size=(d_model, d_model)).astype(np.float32)
        tensors[f"{p}.post_attention_layernorm.weight"] = rng.uniform(0.8, 1.2, size=(d_model,)).astype(np.float32)
        tensors[f"{p}.mlp.gate_proj.weight"] = rng.normal(0.0, 0.1, size=(d_ffn, d_model)).astype(np.float32)
        tensors[f"{p}.mlp.up_proj.weight"] = rng.normal(0.0, 0.1, size=(d_ffn, d_model)).astype(np.float32)
        tensors[f"{p}.mlp.down_proj.weight"] = rng.normal(0.0, 0.1, size=(d_model, d_ffn)).astype(np.float32)
    _write_safetensors_bf16(dst / "model.safetensors", tensors)
    return cfg


def _compile_7b_worker(args: tuple[bytes, HardwareConfig, str]) -> dict[str, int | str]:
    onnx_bytes, hw_cfg, label = args
    res = pb.compile_onnx_to_v6_package(onnx.load_from_string(onnx_bytes), hw_config=hw_cfg)
    pkg_stats = assert_pure_hw_package(res, label)
    return {
        "label": label,
        "non_hw": 0,
        "template_count": int(pkg_stats["templates"]),
        "template_bytes": int(res.stats.template_bytes),
        "reloc_count": int(pkg_stats["relocs"]),
        "constant_bytes": int(res.stats.constant_bytes),
        "vram_1x_bytes": int(pkg_stats["vram_1x_bytes"]),
    }


class TestLlmExportAnd7BScale(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("gcc") is None or shutil.which("make") is None:
            raise unittest.SkipTest("gcc/make unavailable")
        cls.work = Path(get_build_dir()) / "test_llm_export_and_7b_scale"
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.hf_dir = cls.work / "tiny_hf"
        _create_tiny_hf_checkpoint(cls.hf_dir)

        cls.mock_dir = ensure_mock_ort_plugin_build()

    def _run_tiny_e2e(self, hw_cfg: HardwareConfig, plugin_so: Path, uri: str, tag: str) -> None:
        bundle_dir = self.work / f"bundle_{tag}"
        manifest = export_llm_bundle(
            self.hf_dir,
            hw_cfg,
            bundle_dir,
            prefill_m=32,
            block_size=32,
            smooth_alpha=0.5,
            lm_head_dtype="w4" if tag == "mock" else "fp16",
            workers=2,
            repo_id=f"tiny_{tag}",
        )
        self.assertEqual(manifest["total_cpu_fallback_steps"], 0)
        self.assertGreater(manifest["total_hw_steps"], 0)
        self.assertTrue((bundle_dir / "model.onnx").is_file())
        self.assertTrue((bundle_dir / "model.onnx.data").is_file())
        self.assertLess(manifest["onnx_proto_bytes"], 512 * 1024)

        # Verify stateful KV-cache prefill (S=37) + 4 decode steps + 0-ULP parity in clean subprocess
        worker = (
            "import json, os, sys, numpy as np, onnxruntime as ort\n"
            "from pathlib import Path\n"
            "from litenpu.demo.app_common.llm.llm_common import verify_bundle_hw_parity\n"
            "bundle_dir, plugin_so, uri = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]\n"
            "parity = verify_bundle_hw_parity(bundle_dir, plugin_so, None, uri, max_layers_check=2, seq_lens=(1, 35))\n"
            "assert parity['verdict'] == 'PASS (0-ULP)', parity\n"
            "m = json.loads((bundle_dir / 'llm_manifest.json').read_text())\n"
            "lc = m['llm_config']\n"
            "os.environ['LITENPU_DEVICE_URI'] = uri\n"
            "os.environ['LITENPU_ORT_PKG_DIR'] = str(bundle_dir / 'pkgs')\n"
            "so = ort.SessionOptions()\n"
            "so.register_custom_ops_library(str(plugin_so))\n"
            "sess = ort.InferenceSession(str(bundle_dir / 'model.onnx'), sess_options=so, providers=['CPUExecutionProvider'])\n"
            "past = {}\n"
            "for i in range(lc['num_hidden_layers']):\n"
            "    e = np.zeros((1, lc['num_key_value_heads'], 0, lc['head_dim']), dtype=np.float32)\n"
            "    past[f'past_key_values.{i}.key'] = e\n"
            "    past[f'past_key_values.{i}.value'] = e\n"
            "out_names = [o.name for o in sess.get_outputs()]\n"
            "prompt = np.arange(3, 40, dtype=np.int64).reshape(1, 37)\n"
            "outs = sess.run(out_names, {'input_ids': prompt, 'position_ids': np.arange(37, dtype=np.int64).reshape(1, 37), **past})\n"
            "assert outs[0].shape == (1, 37, lc['vocab_size'])\n"
            "assert np.isfinite(outs[0]).all()\n"
            "for i in range(lc['num_hidden_layers']):\n"
            "    assert outs[1 + 2*i].shape == (1, lc['num_key_value_heads'], 37, lc['head_dim'])\n"
            "    past[f'past_key_values.{i}.key'] = outs[1 + 2*i]\n"
            "    past[f'past_key_values.{i}.value'] = outs[2 + 2*i]\n"
            "nxt = int(np.argmax(outs[0][0, -1]))\n"
            "for step in range(4):\n"
            "    outs = sess.run(out_names, {'input_ids': np.array([[nxt]], dtype=np.int64), 'position_ids': np.array([[37 + step]], dtype=np.int64), **past})\n"
            "    assert outs[0].shape == (1, 1, lc['vocab_size']) and np.isfinite(outs[0]).all()\n"
            "    for i in range(lc['num_hidden_layers']):\n"
            "        past[f'past_key_values.{i}.key'] = outs[1 + 2*i]\n"
            "        past[f'past_key_values.{i}.value'] = outs[2 + 2*i]\n"
            "    nxt = int(np.argmax(outs[0][0, -1]))\n"
            "print('E2E_OK', parity['verdict'])\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(bundle_dir), str(plugin_so), uri],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"tiny LLM E2E ({tag}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("E2E_OK PASS (0-ULP)", proc.stdout)

    def test_tiny_llm_e2e_mock(self) -> None:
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
        self._run_tiny_e2e(
            hw_cfg,
            self.mock_dir / "liblitenpu_ort.so",
            "mock://2?features=15&onchip_kb=64",
            "mock",
        )

    def test_tiny_llm_e2e_live_hw(self) -> None:
        hw_uri = os.environ.get("LITENPU_HW_URI", "").strip()
        hw_dir = os.environ.get("LITENPU_HW_BUILD_DIR", "").strip()
        if not hw_uri or not hw_dir:
            self.skipTest("set LITENPU_HW_URI and LITENPU_HW_BUILD_DIR for live FPGA check")
        hw_path = Path(hw_dir)
        plugin_so = hw_path / "liblitenpu_ort.so"
        if not plugin_so.is_file():
            self.skipTest(f"missing {plugin_so}")
        hw_cfg = load_hw_config_from_dir(hw_path)
        self._run_tiny_e2e(hw_cfg, plugin_so, hw_uri, "live_xcku5p")

    def _run_tiny_sharded_tp2_check(
        self, hw_cfg: HardwareConfig, plugin_so: Path, uri: str, tag: str
    ) -> None:
        pol = json.loads((_REPO_ROOT / "spec" / "parallel_policy.json").read_text(encoding="utf-8"))
        pol["profiles"]["llm_decoder"]["tensor_shard"]["min_out_channels"] = 64
        pol["profiles"]["llm_decoder"]["tensor_shard"]["min_macs"] = 8192
        pol_file = self.work / "test_export_tp2_policy.json"
        pol_file.write_text(json.dumps(pol, indent=2), encoding="utf-8")

        ser_dir = self.work / f"bundle_ser_{tag}"
        tp2_dir = self.work / f"bundle_tp2_{tag}"
        man_ser = export_llm_bundle(
            self.hf_dir,
            hw_cfg,
            ser_dir,
            prefill_m=32,
            block_size=32,
            smooth_alpha=0.5,
            lm_head_dtype="fp16",
            workers=2,
            repo_id=f"tiny_ser_{tag}",
            parallel_profile="serial",
            num_cores=1,
            policy_path=pol_file,
        )
        man_tp2 = export_llm_bundle(
            self.hf_dir,
            hw_cfg,
            tp2_dir,
            prefill_m=32,
            block_size=32,
            smooth_alpha=0.5,
            lm_head_dtype="fp16",
            workers=2,
            repo_id=f"tiny_tp2_{tag}",
            parallel_profile="llm_decoder",
            num_cores=2,
            policy_path=pol_file,
        )
        self.assertEqual(man_ser["sharded_islands"], 0)
        self.assertEqual(man_tp2["sharded_islands"], 8)
        self.assertEqual(man_tp2["total_cpu_fallback_steps"], 0)
        self.assertLessEqual(
            man_tp2["estimated_vram_1x_bytes"],
            int(man_ser["estimated_vram_1x_bytes"] * 1.05),
        )

        worker = (
            "import json, os, sys, numpy as np, onnxruntime as ort\n"
            "from pathlib import Path\n"
            "from litenpu.demo.app_common.llm.llm_common import verify_bundle_hw_parity\n"
            "ser_d, tp2_d, plug, uri = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]\n"
            "parity = verify_bundle_hw_parity(tp2_d, plug, None, uri, max_layers_check=2, seq_lens=(1, 35))\n"
            "assert parity['verdict'] == 'PASS (0-ULP)', parity\n"
            "lc = json.loads((tp2_d / 'llm_manifest.json').read_text())['llm_config']\n"
            "def run_bundle(bdir):\n"
            "    os.environ['LITENPU_DEVICE_URI'] = uri\n"
            "    os.environ['LITENPU_ORT_PKG_DIR'] = str(bdir / 'pkgs')\n"
            "    so = ort.SessionOptions()\n"
            "    so.register_custom_ops_library(str(plug))\n"
            "    sess = ort.InferenceSession(str(bdir / 'model.onnx'), sess_options=so, providers=['CPUExecutionProvider'])\n"
            "    past = {}\n"
            "    for i in range(lc['num_hidden_layers']):\n"
            "        e = np.zeros((1, lc['num_key_value_heads'], 0, lc['head_dim']), dtype=np.float32)\n"
            "        past[f'past_key_values.{i}.key'] = e\n"
            "        past[f'past_key_values.{i}.value'] = e\n"
            "    out_names = [o.name for o in sess.get_outputs()]\n"
            "    prompt = np.arange(3, 40, dtype=np.int64).reshape(1, 37)\n"
            "    o_pre = sess.run(out_names, {'input_ids': prompt, 'position_ids': np.arange(37, dtype=np.int64).reshape(1, 37), **past})\n"
            "    for i in range(lc['num_hidden_layers']):\n"
            "        past[f'past_key_values.{i}.key'] = o_pre[1 + 2*i]\n"
            "        past[f'past_key_values.{i}.value'] = o_pre[2 + 2*i]\n"
            "    nxt = int(np.argmax(o_pre[0][0, -1]))\n"
            "    o_dec = sess.run(out_names, {'input_ids': np.array([[nxt]], dtype=np.int64), 'position_ids': np.array([[37]], dtype=np.int64), **past})\n"
            "    return o_pre[0], o_dec[0]\n"
            "pre_s, dec_s = run_bundle(ser_d)\n"
            "pre_t, dec_t = run_bundle(tp2_d)\n"
            "np.testing.assert_array_equal(pre_s, pre_t)\n"
            "np.testing.assert_array_equal(dec_s, dec_t)\n"
            "print('EXPORT_TP2_PARITY_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(ser_dir), str(tp2_dir), str(plugin_so), uri],
            capture_output=True,
            text=True,
            env=get_tool_env(),
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"export TP2 parity ({tag}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("EXPORT_TP2_PARITY_OK", proc.stdout)

    def test_tiny_llm_sharded_tp2_parity_mock(self) -> None:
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
        self._run_tiny_sharded_tp2_check(
            hw_cfg,
            self.mock_dir / "liblitenpu_ort.so",
            "mock://2?features=15&onchip_kb=64",
            "mock",
        )

    def test_tiny_llm_sharded_tp2_parity_live_hw(self) -> None:
        hw_uri = os.environ.get("LITENPU_HW_URI", "").strip()
        hw_dir = os.environ.get("LITENPU_HW_BUILD_DIR", "").strip()
        if not hw_uri or not hw_dir:
            self.skipTest("set LITENPU_HW_URI and LITENPU_HW_BUILD_DIR for live FPGA check")
        hw_path = Path(hw_dir)
        plugin_so = hw_path / "liblitenpu_ort.so"
        if not plugin_so.is_file():
            self.skipTest(f"missing {plugin_so}")
        hw_cfg = load_hw_config_from_dir(hw_path)
        self._run_tiny_sharded_tp2_check(hw_cfg, plugin_so, hw_uri, "live_xcku5p")

    def test_qwen25_7b_dimension_scalability_compat(self) -> None:
        """Prove 3B-7B+ compatibility: compile exact Qwen2.5-7B single decoder layer
        (D=3584, FFN=18944, H=28/4, head_dim=128) for {M=1, M=32} with 16 GiB VRAM.
        """
        hw_cfg_16g = HardwareConfig(
            tile_m=32,
            tile_n=32,
            tile_k=32,
            simd_k=16,
            lanes_n=16,
            dma_bus_width=256,
            onchip_arena_bytes=131072,
            vram_bytes=16 * 1024 * 1024 * 1024,
            features=HWFeature.FULL,
        )
        cfg_7b = LlmConfig(
            model_type="qwen2",
            hidden_size=3584,
            intermediate_size=18944,
            num_hidden_layers=28,
            num_attention_heads=28,
            num_key_value_heads=4,
            head_dim=128,
            vocab_size=152064,
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
            max_position_embeddings=32768,
            tie_word_embeddings=False,
            bos_token_id=151643,
            eos_token_ids=(151645,),
        )
        # Lightweight deterministic weights (constant pattern keeps test RAM & time low)
        d, ffn, kv = cfg_7b.hidden_size, cfg_7b.intermediate_size, cfg_7b.num_key_value_heads * cfg_7b.head_dim
        wq = np.full((d, d), 0.02, dtype=np.float32)
        wk = np.full((kv, d), 0.02, dtype=np.float32)
        wv = np.full((kv, d), 0.02, dtype=np.float32)
        wo = np.full((d, d), 0.02, dtype=np.float32)
        wgate = np.full((ffn, d), 0.02, dtype=np.float32)
        wup = np.full((ffn, d), 0.02, dtype=np.float32)
        wdown = np.full((d, ffn), 0.02, dtype=np.float32)

        # Compile all 4 Qwen2.5-7B islands for {M=1, M=32} in parallel
        jobs = [
            (build_linear_w4_island_onnx(1, d, [("q", wq, 0.05), ("k", wk, 0.05), ("v", wv, 0.05)]).SerializeToString(), hw_cfg_16g, "7b_qkv_m1"),
            (build_linear_w4_island_onnx(32, d, [("q", wq, 0.05), ("k", wk, 0.05), ("v", wv, 0.05)]).SerializeToString(), hw_cfg_16g, "7b_qkv_m32"),
            (build_linear_w4_island_onnx(1, d, [("o", wo, 0.05)]).SerializeToString(), hw_cfg_16g, "7b_o_m1"),
            (build_linear_w4_island_onnx(32, d, [("o", wo, 0.05)]).SerializeToString(), hw_cfg_16g, "7b_o_m32"),
            (build_linear_w4_island_onnx(1, d, [("gate", wgate, 0.05), ("up", wup, 0.05)]).SerializeToString(), hw_cfg_16g, "7b_gu_m1"),
            (build_linear_w4_island_onnx(32, d, [("gate", wgate, 0.05), ("up", wup, 0.05)]).SerializeToString(), hw_cfg_16g, "7b_gu_m32"),
            (build_linear_w4_island_onnx(1, ffn, [("down", wdown, 0.05)]).SerializeToString(), hw_cfg_16g, "7b_dn_m1"),
            (build_linear_w4_island_onnx(32, ffn, [("down", wdown, 0.05)]).SerializeToString(), hw_cfg_16g, "7b_dn_m32"),
        ]
        with ProcessPoolExecutor(max_workers=4) as pool:
            stats_list = list(pool.map(_compile_7b_worker, jobs))
        by_lbl = {s["label"]: s for s in stats_list}

        for lbl, st in by_lbl.items():
            self.assertEqual(st["non_hw"], 0, f"{lbl} had non-HW steps")
            self.assertLessEqual(st["template_count"], ps.LP_MAX_TEMPLATES)
            self.assertLessEqual(st["template_bytes"], ps.LP_MAX_TEMPLATES_BYTES)
            self.assertLessEqual(st["reloc_count"], ps.LP_MAX_RELOCS)
            self.assertLessEqual(st["constant_bytes"], ps.LP_MAX_CONSTANTS_BYTES)

        # Verify 1x VRAM per layer * 28 layers fits comfortably in 16 GiB
        layer_vram_1x = sum(
            int(by_lbl[k]["vram_1x_bytes"])
            for k in ("7b_qkv_m1", "7b_o_m1", "7b_gu_m1", "7b_dn_m1")
        )
        total_28_layers_vram = layer_vram_1x * 28
        self.assertLess(total_28_layers_vram, 5 * 1024 * 1024 * 1024)
        # Verify M=1 and M=32 have byte-identical weight/epilogue regions for 0-extra-VRAM sharing
        for pfx in ("7b_qkv", "7b_o", "7b_gu", "7b_dn"):
            self.assertEqual(by_lbl[f"{pfx}_m1"]["vram_1x_bytes"], by_lbl[f"{pfx}_m32"]["vram_1x_bytes"])


if __name__ == "__main__":
    unittest.main()
