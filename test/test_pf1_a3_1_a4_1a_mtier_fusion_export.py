#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""PF1 A3.1+L2.5a (Multi-M Tier Export) & A4.1a (Default-Off Wrapper Fusion) tests.

Covers:
  * Default mode (`--prefill-m-tiers` unset, `--enable-wrapper-fusion` unset)
    is 100% byte-compatible with existing rewrite/export behavior and preserves
    CLI default `--lm-head-dtype keep`.
  * `--prefill-m-tiers 8,16,32` produces valid pure-HW v6 `.pkg.bin` tiers
    sharing byte-identical WEIGHTS (slot 1) and EPILOGUE (slot 2) payloads with
    the base M=1 decode package (eligible for `litenpu_model_load_buffer_shared`
    with 0 extra weight BO / 1x VRAM), emits frozen G-04 attributes + manifest
    fields with relative-only paths (zero absolute paths), preserves legacy
    `litenpu_pkg_path`, `litenpu_pkg_prefill_path`, and `prefill_m`, and
    rejects >4 total tiers by default unless `--allow-more-tiers` is passed.
  * `--enable-wrapper-fusion` (default OFF) detects safe, bit-exact per-island
    Cast/Mul/Add/per-token-norm wrappers surrounding `com.litenpu::LiteNPUSubgraph`,
    emits frozen G-04 wrapper attributes, removes fused wrapper ONNX nodes while
    preserving graph I/O names & types, and skips non-eligible ops (SwiGLU/SiLU,
    residual dynamic Add, non-scalar RMSNorm Mul, fan-out intermediates, BF16).
  * Frozen G-04 contract file (`${LITENPU_BUILD_DIR:-build}/verify/pf1/g04_llm_attrs_contract.json`)
    matches `build_g04_llm_attrs_contract()` and contains zero absolute paths.
  * `common/quant_compile.py` maintains an acyclic DAG (only `common/telemetry.py`
    intra-common import; zero `targets/` imports).
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import shutil
import struct
import unittest

import numpy as np
import onnx
from onnx import AttributeProto, TensorProto, helper, numpy_helper

from litenpu.adapters import LITENPU_CUSTOM_OP_DOMAIN, LITENPU_CUSTOM_OP_NAME
from litenpu.common import HardwareConfig, HWFeature, get_build_dir
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.software.llm.export import cli as export_cli
from litenpu.software.llm.common.quant_compile import (
    DEFAULT_MAX_M_TIERS,
    HARD_MAX_M_TIERS,
    WRAPPER_BIAS_ORDER_AFTER_CAST,
    WRAPPER_BIAS_ORDER_BEFORE_CAST,
    WRAPPER_BIAS_ORDER_NONE,
    WRAPPER_CAST_NONE,
    WRAPPER_DENORM_PER_TOKEN_ALPHA,
    WRAPPER_FUSION_VERSION,
    WRAPPER_NORM_PER_TOKEN_ABSMAX,
    build_g04_llm_attrs_contract,
    build_llm_island_subgraph_attrs,
    fuse_litenpu_island_wrappers,
    parse_prefill_m_tiers,
    validate_relative_pkg_path,
)
from litenpu.software.llm.export.hf_exporter import (
    HfSafetensorsExporter,
    export_llm_bundle,
)
from litenpu.software.llm.export.onnx_exporter import (
    OnnxRewriteExporter,
    rewrite_onnx_llm_bundle,
)
from test.harness.llm_fixtures import (
    build_synthetic_onnx_llm,
    write_minimal_hf_tokenizer,
    write_tp2_test_policy,
)


_REPO_ROOT = Path(__file__).resolve().parent.parent
_ABS_POSIX_RE = re.compile(r"(?:^|[\s\"'=])/(?:root|home|tmp|var|usr|opt|etc)/")


def _attr_map(node: onnx.NodeProto) -> dict[str, onnx.AttributeProto]:
    return {a.name: a for a in node.attribute}


def _assert_no_abs_paths_in_obj(tc: unittest.TestCase, obj: object, label: str) -> None:
    text = json.dumps(obj)
    tc.assertIsNone(_ABS_POSIX_RE.search(text), f"{label} contains absolute path: {text[:400]}")


def _assert_pkg_paths_relative(tc: unittest.TestCase, paths: list[str], label: str) -> None:
    tc.assertTrue(paths, f"{label}: empty path list")
    for p in paths:
        tc.assertEqual(validate_relative_pkg_path(p), p, f"{label}: non-relative path {p!r}")


def _assert_v6_shared_weight_eligible(
    tc: unittest.TestCase,
    base_pkg_path: Path,
    tier_pkg_path: Path,
    expected_rows: int,
) -> None:
    """Verify tier `.pkg.bin` is valid v6 pure-HW and shares byte-identical WEIGHTS+EPILOGUE."""
    base_pkg = ps.parse_v6_package(base_pkg_path.read_bytes())
    tier_pkg = ps.parse_v6_package(tier_pkg_path.read_bytes())

    # 100% pure HW (zero CPU fallback steps).
    for st in tier_pkg.steps:
        tc.assertEqual(int(st.kind), int(ps.StepKind.COMPUTE_HW))

    # Input tensor (slot 0) row count reflects the tier M value.
    tc.assertEqual(int(tier_pkg.plan_header.num_inputs), 1)
    in_tensors = [t for t in tier_pkg.tensors if t.spans and int(t.spans[0].buffer_slot) == 0]
    tc.assertEqual(len(in_tensors), 1)
    tc.assertEqual(int(in_tensors[0].dims[0]), int(expected_rows))

    # Slot 1 (WEIGHTS) and Slot 2 (EPILOGUE) sizes, owner classes, and LCP2
    # weights/epilogue byte payloads MUST be byte-identical for
    # `litenpu_model_load_buffer_shared()` 0-extra-BO sharing.
    tc.assertGreaterEqual(len(base_pkg.buffers), 3)
    tc.assertGreaterEqual(len(tier_pkg.buffers), 3)
    for slot_idx in (1, 2):
        tc.assertEqual(tier_pkg.buffers[slot_idx].size, base_pkg.buffers[slot_idx].size)
        tc.assertEqual(
            tier_pkg.buffers[slot_idx].owner_class, base_pkg.buffers[slot_idx].owner_class
        )
    tc.assertGreater(base_pkg.buffers[1].size, 0)
    base_regions = pp.split_constants_regions(base_pkg.constants)
    tier_regions = pp.split_constants_regions(tier_pkg.constants)
    tc.assertGreater(len(base_regions["weights"]), 0)
    tc.assertEqual(tier_regions["weights"], base_regions["weights"])
    tc.assertEqual(tier_regions["epilogue"], base_regions["epilogue"])


def _write_safetensors_f32(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        header[name] = {
            "dtype": "F32",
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
        for chunk in chunks:
            f.write(chunk)


def _create_tiny_safetensors_checkpoint(dst: Path) -> Path:
    rng = np.random.default_rng(4041)
    d_model, d_ffn, n_layers = 64, 128, 1
    n_heads, n_kv, head_dim, vocab = 2, 2, 32, 128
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
        "max_position_embeddings": 128,
        "tie_word_embeddings": True,
        "bos_token_id": 1,
        "eos_token_id": [2],
    }
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    write_minimal_hf_tokenizer(dst, vocab_size=vocab)

    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim
    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rng.normal(0.0, 0.15, size=(vocab, d_model)).astype(np.float32),
        "model.norm.weight": rng.uniform(0.9, 1.1, size=(d_model,)).astype(np.float32),
    }
    for i in range(n_layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = rng.uniform(0.9, 1.1, size=(d_model,)).astype(np.float32)
        tensors[f"{p}.post_attention_layernorm.weight"] = rng.uniform(0.9, 1.1, size=(d_model,)).astype(np.float32)
        tensors[f"{p}.self_attn.q_proj.weight"] = rng.normal(0.0, 0.08, size=(q_dim, d_model)).astype(np.float32)
        tensors[f"{p}.self_attn.q_proj.bias"] = rng.normal(0.0, 0.02, size=(q_dim,)).astype(np.float32)
        tensors[f"{p}.self_attn.k_proj.weight"] = rng.normal(0.0, 0.08, size=(kv_dim, d_model)).astype(np.float32)
        tensors[f"{p}.self_attn.v_proj.weight"] = rng.normal(0.0, 0.08, size=(kv_dim, d_model)).astype(np.float32)
        tensors[f"{p}.self_attn.o_proj.weight"] = rng.normal(0.0, 0.08, size=(d_model, q_dim)).astype(np.float32)
        tensors[f"{p}.mlp.gate_proj.weight"] = rng.normal(0.0, 0.08, size=(d_ffn, d_model)).astype(np.float32)
        tensors[f"{p}.mlp.up_proj.weight"] = rng.normal(0.0, 0.08, size=(d_ffn, d_model)).astype(np.float32)
        tensors[f"{p}.mlp.down_proj.weight"] = rng.normal(0.0, 0.08, size=(d_model, d_ffn)).astype(np.float32)
    _write_safetensors_f32(dst / "model.safetensors", tensors)
    return dst


class TestPF1A31A41aMTierAndWrapperFusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.work = Path(get_build_dir()) / "test_pf1_a3_1_a4_1a_mtier_fusion_export"
        if cls.work.exists():
            shutil.rmtree(cls.work)
        cls.work.mkdir(parents=True)
        cls.q4_onnx = build_synthetic_onnx_llm(cls.work / "src_q4", mode="q4_opset14")
        cls.fp16_onnx = build_synthetic_onnx_llm(cls.work / "src_fp16", mode="fp16_opset18")
        cls.hf_dir = _create_tiny_safetensors_checkpoint(cls.work / "src_hf")
        cls.tp2_policy = write_tp2_test_policy(cls.work / "tp2_policy.json")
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

    # ------------------------------------------------------------------ #
    # 1. CLI Defaults & Validation Guards                                #
    # ------------------------------------------------------------------ #

    def test_cli_defaults_preserve_lm_head_keep_and_opt_in_off(self) -> None:
        r_args = export_cli._parse_args(
            ["--from-onnx", "dummy.onnx", "--hw-dir", "dummy_hw"]
        )
        self.assertIsNone(r_args.lm_head_dtype)
        self.assertEqual(
            OnnxRewriteExporter.resolve_lm_head_dtype(r_args.lm_head_dtype), "keep"
        )
        self.assertEqual(r_args.prefill_m, 32)
        self.assertIsNone(r_args.prefill_m_tiers)
        self.assertFalse(r_args.allow_more_tiers)
        self.assertTrue(r_args.enable_wrapper_fusion)
        self.assertEqual(r_args.onchip_io_staging, "force_m1")
        self.assertEqual(r_args.internal_tile_blocked, "auto")
        self.assertTrue(r_args.slice_lm_head_last_token)

        r_no_wf = export_cli._parse_args(
            ["--from-onnx", "dummy.onnx", "--hw-dir", "dummy_hw", "--no-wrapper-fusion"]
        )
        self.assertFalse(r_no_wf.enable_wrapper_fusion)

        e_args = export_cli._parse_args(
            ["--from-hf", "dummy_hf", "--hw-dir", "dummy_hw"]
        )
        self.assertIsNone(e_args.lm_head_dtype)
        self.assertEqual(
            HfSafetensorsExporter.resolve_lm_head_dtype(e_args.lm_head_dtype), "fp16"
        )
        self.assertEqual(e_args.prefill_m, 32)
        self.assertIsNone(e_args.prefill_m_tiers)
        self.assertFalse(e_args.allow_more_tiers)
        self.assertTrue(e_args.enable_wrapper_fusion)
        self.assertEqual(e_args.onchip_io_staging, "force_m1")
        self.assertEqual(e_args.internal_tile_blocked, "auto")
        self.assertTrue(e_args.slice_lm_head_last_token)

        e_no_wf = export_cli._parse_args(
            ["--from-hf", "dummy_hf", "--hw-dir", "dummy_hw", "--no-wrapper-fusion"]
        )
        self.assertFalse(e_no_wf.enable_wrapper_fusion)

    def test_parse_prefill_m_tiers_validation_and_default_cap_4(self) -> None:
        self.assertEqual(DEFAULT_MAX_M_TIERS, 4)
        self.assertEqual(HARD_MAX_M_TIERS, 8)
        self.assertIsNone(parse_prefill_m_tiers(None))
        self.assertEqual(parse_prefill_m_tiers("8,16,32"), (8, 16, 32))
        self.assertEqual(parse_prefill_m_tiers("1,8,16,32"), (8, 16, 32))
        self.assertEqual(parse_prefill_m_tiers([8, 16, 32]), (8, 16, 32))
        self.assertEqual(parse_prefill_m_tiers([8, 16]), (8, 16))

        # > 4 total tiers (1 + len(prefill) > 4) rejected by default cap.
        with self.assertRaises(ValueError):
            parse_prefill_m_tiers("4,8,16,32")
        with self.assertRaises(ValueError):
            parse_prefill_m_tiers("2,4,8,16,32")
        # Explicit --allow-more-tiers override accepted up to HARD_MAX_M_TIERS (8).
        self.assertEqual(
            parse_prefill_m_tiers("4,8,16,32", allow_more_tiers=True), (4, 8, 16, 32)
        )
        self.assertEqual(
            parse_prefill_m_tiers("2,4,8,12,16,24,32", allow_more_tiers=True),
            (2, 4, 8, 12, 16, 24, 32),
        )
        # > HARD_MAX_M_TIERS (8) always rejected.
        with self.assertRaises(ValueError):
            parse_prefill_m_tiers("2,4,6,8,12,16,24,32", allow_more_tiers=True)

        # Invalid syntax, non-positive, unsorted, duplicate, bool, decode-only rejected.
        for bad in ("", " ", "1", "0,8", "-4,8", "16,8", "8,8,16", "8,,16", "8,foo", [], [True, 8]):
            with self.assertRaises(ValueError, msg=f"should reject {bad!r}"):
                parse_prefill_m_tiers(bad)

    def test_validate_relative_pkg_path_rejects_absolute_and_traversal(self) -> None:
        self.assertEqual(validate_relative_pkg_path("island_000_m8.pkg.bin"), "island_000_m8.pkg.bin")
        self.assertEqual(validate_relative_pkg_path("sub/island_000_m8.pkg.bin"), "sub/island_000_m8.pkg.bin")
        for bad in ("", "   ", os.sep + "abs/path.pkg.bin", "../escape.pkg.bin", "a/../b.pkg.bin", "C:\\win.pkg.bin", "a\\b.pkg.bin"):
            with self.assertRaises(ValueError, msg=f"should reject {bad!r}"):
                validate_relative_pkg_path(bad)
        with self.assertRaises(ValueError):
            build_llm_island_subgraph_attrs(
                [("m1.pkg.bin", "m32.pkg.bin")],
                [[]],
                prefill_m_tiers=[8, 32],
                shard_tier_files=[[os.sep + "abs/m8.pkg.bin", "m32.pkg.bin"]],
            )

    # ------------------------------------------------------------------ #
    # 2. Default Mode Byte-Compatibility                                 #
    # ------------------------------------------------------------------ #

    def test_default_mode_byte_identical_and_no_optional_attrs(self) -> None:
        out_a = self.work / "default_a"
        out_b = self.work / "default_b"
        man_a = rewrite_onnx_llm_bundle(
            self.q4_onnx,
            self.hw_cfg,
            out_a,
            prefill_m=16,
            workers=1,
            max_calib_prompts=1,
            max_calib_tokens=4,
            parallel_profile="serial",
        )
        man_b = rewrite_onnx_llm_bundle(
            self.q4_onnx,
            self.hw_cfg,
            out_b,
            prefill_m=16,
            workers=1,
            max_calib_prompts=1,
            max_calib_tokens=4,
            parallel_profile="serial",
        )
        # 100% byte-identical ONNX proto, external weights, and all .pkg.bin files.
        self.assertEqual((out_a / "model.onnx").read_bytes(), (out_b / "model.onnx").read_bytes())
        self.assertEqual((out_a / "model.onnx.data").read_bytes(), (out_b / "model.onnx.data").read_bytes())
        pkgs_a = sorted(p.name for p in (out_a / "pkgs").glob("*.pkg.bin"))
        pkgs_b = sorted(p.name for p in (out_b / "pkgs").glob("*.pkg.bin"))
        self.assertEqual(pkgs_a, pkgs_b)
        for name in pkgs_a:
            self.assertEqual((out_a / "pkgs" / name).read_bytes(), (out_b / "pkgs" / name).read_bytes())

        # Default best-performance mode enables wrapper fusion, force_m1 ONCHIP staging,
        # and last-token lm_head slice while keeping opt-in prefill_m_tiers absent.
        self.assertEqual(man_a["schema_version"], 2)
        self.assertEqual(man_a["lm_head_dtype"], "keep")
        self.assertEqual(man_a["prefill_m"], 16)
        self.assertNotIn("prefill_m_tiers", man_a)
        self.assertTrue(man_a["wrapper_fusion_enabled"])
        self.assertEqual(man_a["onchip_io_staging"], "force_m1")
        self.assertEqual(man_a["internal_tile_blocked"], "auto")
        self.assertGreater(man_a["onchip_staged_m1_pkg_count"], 0)
        self.assertGreater(man_a["max_onchip_arena_used_bytes"], 0)
        self.assertTrue(man_a["lm_head_last_token_sliced"])
        for rec in man_a["islands"]:
            self.assertNotIn("tier_pkg_paths", rec)

        # Explicit unfused opt-out preserves zero wrapper_* / tier attributes and keys.
        out_unfused = self.work / "default_unfused"
        man_unfused = rewrite_onnx_llm_bundle(
            self.q4_onnx,
            self.hw_cfg,
            out_unfused,
            prefill_m=16,
            workers=1,
            max_calib_prompts=1,
            max_calib_tokens=4,
            parallel_profile="serial",
            enable_wrapper_fusion=False,
            onchip_io_staging="off",
            slice_lm_head_last_token=False,
        )
        self.assertNotIn("prefill_m_tiers", man_unfused)
        self.assertNotIn("wrapper_fusion_enabled", man_unfused)
        self.assertNotIn("wrapper_fusion_version", man_unfused)
        self.assertNotIn("wrapper_fusion_stats", man_unfused)
        self.assertEqual(man_unfused["onchip_io_staging"], "off")
        self.assertEqual(man_unfused["onchip_staged_pkg_count"], 0)
        self.assertEqual(man_unfused["max_onchip_arena_used_bytes"], 0)

        m = onnx.load(str(out_unfused / "model.onnx"), load_external_data=False)
        npu_nodes = [n for n in m.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME]
        self.assertGreater(len(npu_nodes), 0)
        for nd in npu_nodes:
            amap = _attr_map(nd)
            self.assertIn("litenpu_pkg_path", amap)
            self.assertIn("litenpu_pkg_prefill_path", amap)
            for forbidden in (
                "prefill_m_tiers",
                "litenpu_pkg_tier_paths",
                "litenpu_pkg_tier_0_path",
                "wrapper_fusion_version",
                "wrapper_in_cast",
                "wrapper_out_cast",
            ):
                self.assertNotIn(forbidden, amap)

    # ------------------------------------------------------------------ #
    # 3. A3.1+L2.5a Multi-M Tier Export (1-Shard, 2-Shard, SafeTensors)  #
    # ------------------------------------------------------------------ #

    def test_mtier_rewrite_single_shard_and_sharded_v6_shared_weights(self) -> None:
        # 3a. Single-shard (serial) multi-M export with 8,16,32.
        out_s1 = self.work / "mtier_s1"
        man_s1 = rewrite_onnx_llm_bundle(
            self.q4_onnx,
            self.hw_cfg,
            out_s1,
            prefill_m_tiers="8,16,32",
            workers=1,
            max_calib_prompts=1,
            max_calib_tokens=4,
            parallel_profile="serial",
        )
        self.assertEqual(man_s1["schema_version"], 2)
        self.assertEqual(man_s1["prefill_m"], 32)
        self.assertEqual(man_s1["prefill_m_tiers"], [8, 16, 32])
        self.assertEqual(man_s1["lm_head_dtype"], "keep")
        _assert_no_abs_paths_in_obj(self, man_s1, "mtier_s1 manifest")

        m_s1 = onnx.load(str(out_s1 / "model.onnx"), load_external_data=False)
        npu_nodes_s1 = [n for n in m_s1.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME]
        self.assertEqual(len(npu_nodes_s1), len(man_s1["islands"]))
        for nd, rec in zip(npu_nodes_s1, man_s1["islands"]):
            amap = _attr_map(nd)
            m1_rel = amap["litenpu_pkg_path"].s.decode("utf-8")
            mp_rel = amap["litenpu_pkg_prefill_path"].s.decode("utf-8")
            tiers_attr = amap["prefill_m_tiers"]
            paths_attr = amap["litenpu_pkg_tier_paths"]

            self.assertEqual(tiers_attr.type, AttributeProto.INTS)
            self.assertEqual(list(tiers_attr.ints), [8, 16, 32])
            self.assertEqual(paths_attr.type, AttributeProto.STRINGS)
            tier_rels = [b.decode("utf-8") for b in paths_attr.strings]
            self.assertEqual(len(tier_rels), 3)
            self.assertEqual(mp_rel, tier_rels[-1])
            self.assertEqual(rec["m1_pkg"], m1_rel)
            self.assertEqual(rec["prefill_pkg"], mp_rel)
            self.assertEqual(rec["tier_pkg_paths"], tier_rels)
            _assert_pkg_paths_relative(self, [m1_rel, mp_rel, *tier_rels], nd.name)

            # Indexed companion STRING attributes for ORT C API v17-v21 (`A3.2+L2.5b`).
            for t_i, rel in enumerate(tier_rels):
                a_t = amap[f"litenpu_pkg_tier_{t_i}_path"]
                self.assertEqual(a_t.type, AttributeProto.STRING)
                self.assertEqual(a_t.s.decode("utf-8"), rel)

            # Verify every tier `.pkg.bin` is valid v6 pure-HW and shares byte-identical WEIGHTS+EPILOGUE.
            base_p = out_s1 / "pkgs" / m1_rel
            self.assertTrue(base_p.is_file())
            for m_val, t_rel in zip((8, 16, 32), tier_rels):
                t_p = out_s1 / "pkgs" / t_rel
                self.assertTrue(t_p.is_file())
                _assert_v6_shared_weight_eligible(self, base_p, t_p, expected_rows=m_val)

        # 3b. Default cap rejects >4 total tiers on rewrite_onnx_llm_bundle.
        with self.assertRaises(ValueError):
            rewrite_onnx_llm_bundle(
                self.q4_onnx,
                self.hw_cfg,
                self.work / "mtier_reject",
                prefill_m_tiers="4,8,16,32",
                workers=1,
                max_calib_prompts=1,
                max_calib_tokens=4,
                parallel_profile="serial",
            )

        # 3c. Explicit allow_more_tiers=True permits 5 total tiers {1,4,8,16,32}.
        out_override = self.work / "mtier_override"
        man_ov = rewrite_onnx_llm_bundle(
            self.q4_onnx,
            self.hw_cfg,
            out_override,
            prefill_m_tiers="4,8,16,32",
            allow_more_tiers=True,
            workers=1,
            max_calib_prompts=1,
            max_calib_tokens=4,
            parallel_profile="serial",
        )
        self.assertEqual(man_ov["prefill_m"], 32)
        self.assertEqual(man_ov["prefill_m_tiers"], [4, 8, 16, 32])

        # 3d. Sharded (2-core TP2) multi-M export emits shard_{s}_tier_paths & shard_{s}_tier_{t}_path.
        out_tp2 = self.work / "mtier_tp2"
        man_tp2 = rewrite_onnx_llm_bundle(
            self.q4_onnx,
            self.hw_cfg,
            out_tp2,
            prefill_m_tiers="8,16,32",
            workers=1,
            max_calib_prompts=1,
            max_calib_tokens=4,
            parallel_profile="llm_decoder",
            num_cores=2,
            policy_path=self.tp2_policy,
        )
        self.assertGreater(man_tp2["sharded_islands"], 0)
        self.assertEqual(man_tp2["prefill_m"], 32)
        self.assertEqual(man_tp2["prefill_m_tiers"], [8, 16, 32])
        _assert_no_abs_paths_in_obj(self, man_tp2, "mtier_tp2 manifest")

        m_tp2 = onnx.load(str(out_tp2 / "model.onnx"), load_external_data=False)
        sharded_nodes = [
            n for n in m_tp2.graph.node
            if n.op_type == LITENPU_CUSTOM_OP_NAME and "num_shards" in _attr_map(n)
        ]
        self.assertGreater(len(sharded_nodes), 0)
        for nd in sharded_nodes:
            amap = _attr_map(nd)
            n_sh = int(amap["num_shards"].i)
            self.assertEqual(list(amap["prefill_m_tiers"].ints), [8, 16, 32])
            for s_i in range(n_sh):
                m1_s = amap[f"shard_{s_i}_pkg_path"].s.decode("utf-8")
                mp_s = amap[f"shard_{s_i}_prefill_path"].s.decode("utf-8")
                t_list = [b.decode("utf-8") for b in amap[f"shard_{s_i}_tier_paths"].strings]
                self.assertEqual(len(t_list), 3)
                self.assertEqual(mp_s, t_list[-1])
                _assert_pkg_paths_relative(self, [m1_s, mp_s, *t_list], f"{nd.name}_s{s_i}")
                for t_i, rel in enumerate(t_list):
                    self.assertEqual(amap[f"shard_{s_i}_tier_{t_i}_path"].s.decode("utf-8"), rel)
                    _assert_v6_shared_weight_eligible(
                        self,
                        out_tp2 / "pkgs" / m1_s,
                        out_tp2 / "pkgs" / rel,
                        expected_rows=(8, 16, 32)[t_i],
                    )

    def test_mtier_export_safetensors_shared_weights_and_manifest(self) -> None:
        out_hf = self.work / "mtier_hf"
        man_hf = export_llm_bundle(
            self.hf_dir,
            self.hw_cfg,
            out_hf,
            prefill_m_tiers="8,16,32",
            max_seq_len=64,
            lm_head_dtype="fp16",
            workers=1,
            parallel_profile="serial",
        )
        self.assertEqual(man_hf["schema_version"], 2)
        self.assertEqual(man_hf["prefill_m"], 32)
        self.assertEqual(man_hf["prefill_m_tiers"], [8, 16, 32])
        _assert_no_abs_paths_in_obj(self, man_hf, "mtier_hf manifest")
        self.assertIn("islands_tiers", man_hf["layers"][0])
        for iname, t_rels in man_hf["layers"][0]["islands_tiers"].items():
            self.assertEqual(len(t_rels), 3)
            _assert_pkg_paths_relative(self, t_rels, f"hf_{iname}")
            m1_p = out_hf / "pkgs" / f"layer_00_{iname}_m1.pkg.bin"
            for m_val, rel in zip((8, 16, 32), t_rels):
                _assert_v6_shared_weight_eligible(
                    self, m1_p, out_hf / "pkgs" / rel, expected_rows=m_val
                )

    # ------------------------------------------------------------------ #
    # 4. A4.1a Default-Off Wrapper Fusion (Static, LLM E2E, Negatives)   #
    # ------------------------------------------------------------------ #

    def test_wrapper_fusion_static_cast_scale_bias_before_and_after_cast(self) -> None:
        # Case A: Cast(FP16->FP32) -> Mul(0.25) -> Add(in_b) -> LiteNPUSubgraph -> Mul(4.0) -> Add(out_b_f32) -> Cast(FP32->FP16)
        in_b = np.linspace(-0.1, 0.1, 16, dtype=np.float32)
        out_b = np.linspace(-0.2, 0.2, 16, dtype=np.float32)
        graph_a = helper.make_graph(
            [
                helper.make_node("Cast", ["x"], ["x_f32"], to=TensorProto.FLOAT),
                helper.make_node("Mul", ["x_f32", "in_sc"], ["x_sc"]),
                helper.make_node("Add", ["x_sc", "in_b"], ["x_in"]),
                helper.make_node(
                    LITENPU_CUSTOM_OP_NAME,
                    ["x_in"],
                    ["y_raw"],
                    name="isl_static_a",
                    domain=LITENPU_CUSTOM_OP_DOMAIN,
                    litenpu_pkg_path="isl_a_m1.pkg.bin",
                ),
                helper.make_node("Mul", ["y_raw", "out_sc"], ["y_sc"]),
                helper.make_node("Add", ["y_sc", "out_b"], ["y_b"]),
                helper.make_node("Cast", ["y_b"], ["y"], to=TensorProto.FLOAT16),
            ],
            "static_wrapper_a",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT16, ["B", "S", 16])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT16, ["B", "S", 16])],
            initializer=[
                numpy_helper.from_array(np.array(0.25, dtype=np.float32), "in_sc"),
                numpy_helper.from_array(in_b, "in_b"),
                numpy_helper.from_array(np.array(4.0, dtype=np.float32), "out_sc"),
                numpy_helper.from_array(out_b, "out_b"),
            ],
        )
        model_a = helper.make_model(
            graph_a,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1)],
        )
        stats_a = fuse_litenpu_island_wrappers(model_a)
        self.assertEqual(stats_a["fused_islands"], 1)
        self.assertEqual(stats_a["removed_nodes"], 6)
        self.assertEqual(len(model_a.graph.node), 1)
        self.assertEqual(len(model_a.graph.initializer), 0)

        nd = model_a.graph.node[0]
        self.assertEqual(list(nd.input), ["x"])
        self.assertEqual(list(nd.output), ["y"])
        self.assertEqual(model_a.graph.input[0].type.tensor_type.elem_type, TensorProto.FLOAT16)
        self.assertEqual(model_a.graph.output[0].type.tensor_type.elem_type, TensorProto.FLOAT16)

        amap = _attr_map(nd)
        self.assertEqual(amap["wrapper_fusion_version"].i, WRAPPER_FUSION_VERSION)
        self.assertEqual(amap["wrapper_in_cast"].i, int(TensorProto.FLOAT16))
        self.assertAlmostEqual(amap["wrapper_in_scale"].f, 0.25, places=6)
        self.assertEqual(amap["wrapper_in_bias_init"].s.decode("utf-8"), "in_b")
        np.testing.assert_array_equal(numpy_helper.to_array(amap["wrapper_in_bias_tensor"].t), in_b)
        self.assertAlmostEqual(amap["wrapper_out_scale"].f, 4.0, places=6)
        self.assertEqual(list(amap["wrapper_out_scales"].floats), [4.0])
        self.assertEqual(amap["wrapper_out_cast"].i, int(TensorProto.FLOAT16))
        self.assertEqual(list(amap["wrapper_out_casts"].ints), [int(TensorProto.FLOAT16)])
        self.assertEqual(list(amap["wrapper_out_bias_order"].ints), [WRAPPER_BIAS_ORDER_BEFORE_CAST])
        self.assertEqual(amap["wrapper_out_bias_init"].s.decode("utf-8"), "out_b")
        self.assertEqual(amap["wrapper_out_bias_0_init"].s.decode("utf-8"), "out_b")
        np.testing.assert_array_equal(numpy_helper.to_array(amap["wrapper_out_bias_0_tensor"].t), out_b)

        # Idempotent on second invocation.
        stats_a2 = fuse_litenpu_island_wrappers(model_a)
        self.assertEqual(stats_a2["fused_islands"], 0)
        self.assertEqual(stats_a2["removed_nodes"], 0)

        # Case B: Output Cast(FP32->FP16) BEFORE Add(fp16_bias) -> order=AFTER_CAST.
        out_b16 = np.linspace(-0.2, 0.2, 16, dtype=np.float16)
        graph_b = helper.make_graph(
            [
                helper.make_node(
                    LITENPU_CUSTOM_OP_NAME,
                    ["x"],
                    ["y_raw"],
                    name="isl_static_b",
                    domain=LITENPU_CUSTOM_OP_DOMAIN,
                    litenpu_pkg_path="isl_b_m1.pkg.bin",
                ),
                helper.make_node("Cast", ["y_raw"], ["y_f16"], to=TensorProto.FLOAT16),
                helper.make_node("Add", ["y_f16", "out_b16"], ["y"]),
            ],
            "static_wrapper_b",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", "S", 16])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT16, ["B", "S", 16])],
            initializer=[numpy_helper.from_array(out_b16, "out_b16")],
        )
        model_b = helper.make_model(
            graph_b,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1)],
        )
        stats_b = fuse_litenpu_island_wrappers(model_b)
        self.assertEqual(stats_b["fused_islands"], 1)
        self.assertEqual(len(model_b.graph.node), 1)
        amap_b = _attr_map(model_b.graph.node[0])
        self.assertEqual(amap_b["wrapper_in_cast"].i, WRAPPER_CAST_NONE)
        self.assertEqual(amap_b["wrapper_out_cast"].i, int(TensorProto.FLOAT16))
        self.assertEqual(list(amap_b["wrapper_out_bias_order"].ints), [WRAPPER_BIAS_ORDER_AFTER_CAST])
        self.assertEqual(amap_b["wrapper_out_bias_0_tensor"].t.data_type, TensorProto.FLOAT16)
        np.testing.assert_array_equal(numpy_helper.to_array(amap_b["wrapper_out_bias_0_tensor"].t), out_b16)

    def test_wrapper_fusion_skips_non_eligible_ops_swiglu_residual_nonscalar_bf16_fanout(self) -> None:
        rms_w = np.ones((16,), dtype=np.float32)
        graph = helper.make_graph(
            [
                # Non-scalar per-channel Mul (RMSNorm weight) before island -> MUST NOT fuse.
                helper.make_node("Mul", ["x", "rms_w"], ["x_rms"]),
                # Island 1: SwiGLU (Sigmoid + Mul + Mul) directly after -> MUST NOT fuse (A4.2 deferred).
                helper.make_node(
                    LITENPU_CUSTOM_OP_NAME,
                    ["x_rms"],
                    ["gate", "up"],
                    name="isl_swiglu",
                    domain=LITENPU_CUSTOM_OP_DOMAIN,
                    litenpu_pkg_path="g_m1.pkg.bin",
                ),
                helper.make_node("Sigmoid", ["gate"], ["gate_sig"]),
                helper.make_node("Mul", ["gate", "gate_sig"], ["gate_silu"]),
                helper.make_node("Mul", ["gate_silu", "up"], ["swiglu_out"]),
                # Island 2: Dynamic residual Add + BF16 Cast -> MUST NOT fuse.
                helper.make_node("Cast", ["x_bf16"], ["x_bf16_f32"], to=TensorProto.FLOAT),
                helper.make_node(
                    LITENPU_CUSTOM_OP_NAME,
                    ["x_bf16_f32"],
                    ["down_raw"],
                    name="isl_down",
                    domain=LITENPU_CUSTOM_OP_DOMAIN,
                    litenpu_pkg_path="d_m1.pkg.bin",
                ),
                helper.make_node("Add", ["x", "down_raw"], ["res_out"]),
                helper.make_node("Cast", ["res_out"], ["y_bf16"], to=TensorProto.BFLOAT16),
                # Island 3: Fan-out intermediate (2 consumers on Cast input) -> MUST NOT fuse Cast.
                helper.make_node("Cast", ["x_fp16"], ["shared_f32"], to=TensorProto.FLOAT),
                helper.make_node(
                    LITENPU_CUSTOM_OP_NAME,
                    ["shared_f32"],
                    ["fan_y"],
                    name="isl_fanout",
                    domain=LITENPU_CUSTOM_OP_DOMAIN,
                    litenpu_pkg_path="f_m1.pkg.bin",
                ),
                helper.make_node("Add", ["shared_f32", "fan_y"], ["y_fan"]),
            ],
            "non_eligible_wrappers",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", "S", 16]),
                helper.make_tensor_value_info("x_bf16", TensorProto.BFLOAT16, ["B", "S", 16]),
                helper.make_tensor_value_info("x_fp16", TensorProto.FLOAT16, ["B", "S", 16]),
            ],
            [
                helper.make_tensor_value_info("swiglu_out", TensorProto.FLOAT, ["B", "S", 16]),
                helper.make_tensor_value_info("y_bf16", TensorProto.BFLOAT16, ["B", "S", 16]),
                helper.make_tensor_value_info("y_fan", TensorProto.FLOAT, ["B", "S", 16]),
            ],
            initializer=[numpy_helper.from_array(rms_w, "rms_w")],
        )
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1)],
        )
        before_bytes = model.SerializeToString()
        stats = fuse_litenpu_island_wrappers(model)
        self.assertEqual(stats["fused_islands"], 0)
        self.assertEqual(stats["removed_nodes"], 0)
        self.assertEqual(model.SerializeToString(), before_bytes)
        for nd in model.graph.node:
            if nd.op_type == LITENPU_CUSTOM_OP_NAME:
                self.assertNotIn("wrapper_fusion_version", _attr_map(nd))

    def test_wrapper_fusion_end_to_end_rewrite_fp16_and_safetensors_export(self) -> None:
        # 4a. Rewrite FP16 opset18 LLM: OFF vs ON.
        off_dir = self.work / "wf_fp16_off"
        on_dir = self.work / "wf_fp16_on"
        man_off = rewrite_onnx_llm_bundle(
            self.fp16_onnx,
            self.hw_cfg,
            off_dir,
            prefill_m=16,
            workers=1,
            max_calib_prompts=1,
            max_calib_tokens=4,
            parallel_profile="serial",
            enable_wrapper_fusion=False,
        )
        man_on = rewrite_onnx_llm_bundle(
            self.fp16_onnx,
            self.hw_cfg,
            on_dir,
            prefill_m=16,
            workers=1,
            max_calib_prompts=1,
            max_calib_tokens=4,
            parallel_profile="serial",
            enable_wrapper_fusion=True,
        )
        self.assertNotIn("wrapper_fusion_enabled", man_off)
        self.assertTrue(man_on["wrapper_fusion_enabled"])
        self.assertEqual(man_on["wrapper_fusion_version"], WRAPPER_FUSION_VERSION)
        self.assertEqual(man_on["wrapper_fusion_stats"]["fused_islands"], man_on["total_fused_islands"])
        self.assertGreater(man_on["wrapper_fusion_stats"]["removed_nodes"], 0)
        _assert_no_abs_paths_in_obj(self, man_on, "wf_fp16_on manifest")

        m_off = onnx.load(str(off_dir / "model.onnx"), load_external_data=False)
        m_on = onnx.load(str(on_dir / "model.onnx"), load_external_data=False)

        # Graph I/O names, shapes, and dtypes MUST be preserved identically.
        self.assertEqual(
            [(i.name, i.type.tensor_type.elem_type) for i in m_off.graph.input],
            [(i.name, i.type.tensor_type.elem_type) for i in m_on.graph.input],
        )
        self.assertEqual(
            [(o.name, o.type.tensor_type.elem_type) for o in m_off.graph.output],
            [(o.name, o.type.tensor_type.elem_type) for o in m_on.graph.output],
        )
        self.assertLess(len(m_on.graph.node), len(m_off.graph.node))

        # SwiGLU Sigmoid nodes and host LM head MatMul MUST remain untouched.
        off_sigmoids = sum(1 for n in m_off.graph.node if n.op_type == "Sigmoid")
        on_sigmoids = sum(1 for n in m_on.graph.node if n.op_type == "Sigmoid")
        self.assertEqual(off_sigmoids, on_sigmoids)
        self.assertGreater(on_sigmoids, 0)

        # Verify frozen G-04 attributes on every fused FP16 island.
        npu_on = [n for n in m_on.graph.node if n.op_type == LITENPU_CUSTOM_OP_NAME]
        self.assertEqual(len(npu_on), man_on["total_fused_islands"])
        for nd in npu_on:
            amap = _attr_map(nd)
            self.assertEqual(amap["wrapper_fusion_version"].i, WRAPPER_FUSION_VERSION)
            self.assertEqual(amap["wrapper_in_cast"].i, int(TensorProto.FLOAT16))
            self.assertEqual(amap["wrapper_in_norm_mode"].i, WRAPPER_NORM_PER_TOKEN_ABSMAX)
            self.assertAlmostEqual(amap["wrapper_in_norm_eps"].f, 1e-6, places=9)
            self.assertEqual(amap["wrapper_out_denorm_mode"].i, WRAPPER_DENORM_PER_TOKEN_ALPHA)
            self.assertEqual(amap["wrapper_out_cast"].i, int(TensorProto.FLOAT16))
            self.assertEqual(
                list(amap["wrapper_out_casts"].ints),
                [int(TensorProto.FLOAT16)] * len(nd.output),
            )

        # 4b. SafeTensors exporter with enable_wrapper_fusion=True (includes Q_proj FP32 bias!).
        hf_wf_dir = self.work / "wf_hf_on"
        man_hf = export_llm_bundle(
            self.hf_dir,
            self.hw_cfg,
            hf_wf_dir,
            prefill_m=16,
            max_seq_len=64,
            lm_head_dtype="fp16",
            workers=1,
            parallel_profile="serial",
            enable_wrapper_fusion=True,
        )
        self.assertTrue(man_hf["wrapper_fusion_enabled"])
        self.assertEqual(man_hf["wrapper_fusion_stats"]["fused_islands"], 4)
        self.assertEqual(man_hf["wrapper_fusion_stats"]["fused_out_biases"], 1)  # q_proj bias
        m_hf = onnx.load(str(hf_wf_dir / "model.onnx"), load_external_data=False)
        qkv_nd = next(n for n in m_hf.graph.node if n.name == "layer_00_qkv")
        qkv_amap = _attr_map(qkv_nd)
        self.assertEqual(qkv_amap["wrapper_fusion_version"].i, WRAPPER_FUSION_VERSION)
        self.assertEqual(qkv_amap["wrapper_in_cast"].i, WRAPPER_CAST_NONE)
        self.assertEqual(qkv_amap["wrapper_out_cast"].i, WRAPPER_CAST_NONE)
        self.assertEqual(
            list(qkv_amap["wrapper_out_bias_order"].ints),
            [WRAPPER_BIAS_ORDER_BEFORE_CAST, WRAPPER_BIAS_ORDER_NONE, WRAPPER_BIAS_ORDER_NONE],
        )
        self.assertEqual(qkv_amap["wrapper_out_bias_init"].s.decode("utf-8"), "l0_q_proj_b")
        self.assertEqual(qkv_amap["wrapper_out_bias_0_init"].s.decode("utf-8"), "l0_q_proj_b")
        self.assertEqual(numpy_helper.to_array(qkv_amap["wrapper_out_bias_0_tensor"].t).shape, (64,))
        # SwiGLU Sigmoid and residual Adds remain intact.
        self.assertEqual(sum(1 for n in m_hf.graph.node if n.op_type == "Sigmoid"), 1)

    # ------------------------------------------------------------------ #
    # 5. G-04 Frozen Contract File & Acyclic DAG Checks                  #
    # ------------------------------------------------------------------ #

    def test_g04_contract_json_frozen_complete_and_zero_abs_paths(self) -> None:
        contract_path = Path(get_build_dir()) / "verify" / "pf1" / "g04_llm_attrs_contract.json"
        self.assertTrue(contract_path.is_file(), f"missing frozen contract file: {contract_path}")
        raw_text = contract_path.read_text(encoding="utf-8")
        self.assertIsNone(_ABS_POSIX_RE.search(raw_text), "G-04 contract contains absolute path")
        loaded = json.loads(raw_text)
        expected = build_g04_llm_attrs_contract()
        self.assertEqual(loaded, expected)
        self.assertEqual(loaded["contract_id"], "G-04")
        self.assertEqual(loaded["status"], "FROZEN")
        self.assertEqual(loaded["multi_m_tier_contract"]["default_max_total_tiers"], 4)
        mtier_names = {a["name"] for a in loaded["multi_m_tier_contract"]["custom_op_attributes"]}
        self.assertTrue({"prefill_m_tiers", "litenpu_pkg_tier_paths", "litenpu_pkg_tier_{t}_path"}.issubset(mtier_names))
        wf_names = {a["name"] for a in loaded["wrapper_fusion_contract"]["custom_op_attributes"]}
        self.assertTrue({
            "wrapper_fusion_version",
            "wrapper_in_cast",
            "wrapper_out_cast",
            "wrapper_in_scale",
            "wrapper_out_scale",
            "wrapper_out_bias_init",
        }.issubset(wf_names))

    def test_quant_compile_acyclic_dag_and_zero_targets_imports(self) -> None:
        llm_dir = _REPO_ROOT / "software" / "llm"

        def _collect_imports(py_path: Path) -> set[str]:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            mods: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        mods.add(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.level > 0:
                        mods.add(f".{node.module}")
                    else:
                        mods.add(node.module)
            return mods

        qc_imports = _collect_imports(llm_dir / "common" / "quant_compile.py")
        qc_llm_deps = {
            m
            for m in qc_imports
            if m.startswith("litenpu.software.llm.") or m.startswith(".")
        }
        self.assertTrue(
            qc_llm_deps.issubset({".telemetry", "litenpu.software.llm.common.telemetry"}),
            f"common/quant_compile.py must only import common.telemetry within software/llm, got {qc_llm_deps}",
        )
        for rel in (
            "common/telemetry.py",
            "common/quant_compile.py",
            "export/base.py",
            "export/registry.py",
            "export/cli.py",
            "export/onnx_exporter.py",
            "export/hf_exporter.py",
            "export_llm.py",
        ):
            imps = _collect_imports(llm_dir / rel)
            bad_targets = [m for m in imps if m == "targets" or m.startswith(("targets.", "litenpu.targets"))]
            self.assertEqual(bad_targets, [], f"{rel} must not import targets/: {bad_targets}")
        self.assertFalse(any("onnxruntime_genai" in m for m in qc_imports))


if __name__ == "__main__":
    unittest.main()
