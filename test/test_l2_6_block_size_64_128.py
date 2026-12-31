#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""PF1 L2.6 + RW-3.3 tests: vectorized `--block-size {64, 128}` W4 re-export & calibration.

Covers:
  * Strict preservation of CLI/API default `--block-size 32` (and A2.3/A3.1/A4.1a
    defaults `--lm-head-dtype keep`/`fp16`, `--prefill-m-tiers None`,
    `--enable-wrapper-fusion False`) plus 100% bit-exact parity of default
    `block_size=32` quantization against `quantize_w4_group_asym`.
  * Hardware capability & 0-ULP parity across `block_size in {32, 64, 128}` on
    both XC7K70T (`tile_k=16`) and RK-XCKU5P (`tile_k=32`) geometries with ZERO
    RTL changes: verifies v6 `window_cfg[7:4]` (`grp_kt_sh = log2(gs // tile_k)`),
    pure-HW execution (`0` CPU fallback), 0-ULP `GoldenTileEmulator` parity vs
    compiled `GraphIR`, exact `50.0%` / `75.0%` group-header byte reduction, and
    exact `-5.556%` / `-8.333%` total W4+header reduction.
  * Vectorized pure-NumPy calibration accuracy gate (NOT cross-block-size 0-ULP):
    cosine similarity `>= 0.995` & bounded relative RMSE against FP32 reference,
    MSE / AWQ-MSE clipping beating unclipped minmax on heavy-tailed weights, and
    vectorized speed check on `1024 x 1024` weights.
  * End-to-end SafeTensors export (`export_llm_bundle`) and ONNX rewrite
    (`rewrite_onnx_llm_bundle` for both pre-quantized `MatMulNBits` 32->64/128
    re-blocking and dense FP16 -> 64/128 + A3.1/A4.1a interoperability).
  * Negative validation: invalid `--block-size` (`17`, `0`, `256`, `-32`),
    hardware-incompatible `block_size=16` on `tile_k=32`, and non-divisor `K`
    rejected cleanly with clear errors.
  * Evidence JSON (`${LITENPU_BUILD_DIR:-build}/verify/pf1/l2_6_block_size_evidence.json`)
    §5.4/§7.6 schema, zero-absolute-path, and board-BLOCKED honesty check.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import json
from pathlib import Path
import struct
import time
import unittest
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litenpu.bench import perf_evidence
from litenpu.common import (
    HardwareConfig,
    HWFeature,
    HWOpMode,
    LOWBIT_GROUP_SIZES,
    get_build_dir,
)
from litenpu.compiler import plan_builder as pb
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.onnx_frontend.evaluator import evaluate_graph_ir_multi
from litenpu.software.llm.export import cli as export_cli
from litenpu.software.llm.export import hf_exporter, onnx_exporter
from litenpu.software.llm.export.hf_exporter import (
    build_linear_w4_island_onnx,
    export_llm_bundle,
)
from litenpu.software.llm.common.quant_compile import (
    SUPPORTED_W4_CALIB_MODES,
    SUPPORTED_W4_SCHEMES,
    dequant_w4_group_asym,
    evaluate_w4_quant_accuracy,
    quantize_w4_group_asym,
    quantize_w4_group_calibrated,
    validate_w4_block_size,
)
from litenpu.software.llm.export.onnx_exporter import (
    rewrite_onnx_llm_bundle,
)
from test.harness.llm_fixtures import (
    build_synthetic_onnx_llm,
    quantize_w4_sym_zp8,
    write_minimal_hf_tokenizer,
)


def _hw_xc7k70t() -> HardwareConfig:
    return HardwareConfig(
        tile_m=16,
        tile_n=16,
        tile_k=16,
        simd_k=8,
        lanes_n=8,
        dma_bus_width=128,
        onchip_arena_bytes=65536,
        features=HWFeature.FULL,
    )


def _hw_rk_xcku5p() -> HardwareConfig:
    return HardwareConfig(
        tile_m=32,
        tile_n=32,
        tile_k=32,
        simd_k=16,
        lanes_n=16,
        dma_bus_width=256,
        onchip_arena_bytes=131072,
        features=HWFeature.FULL,
    )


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
        for chunk in chunks:
            f.write(chunk)


def _create_tiny_safetensors_checkpoint(
    dst: Path,
    *,
    d_model: int = 128,
    d_ffn: int = 256,
    n_layers: int = 1,
    n_heads: int = 4,
    n_kv: int = 2,
    vocab: int = 256,
    seed: int = 2601,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    head_dim = d_model // n_heads
    kv_dim = n_kv * head_dim
    cfg = {
        "model_type": "qwen2",
        "hidden_size": d_model,
        "intermediate_size": d_ffn,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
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
    write_minimal_hf_tokenizer(dst, vocab_size=vocab)

    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rng.normal(0.0, 0.2, size=(vocab, d_model)).astype(np.float32),
        "model.norm.weight": rng.uniform(0.9, 1.1, size=(d_model,)).astype(np.float32),
    }
    for i in range(n_layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = rng.uniform(0.9, 1.1, size=(d_model,)).astype(np.float32)
        tensors[f"{p}.post_attention_layernorm.weight"] = rng.uniform(0.9, 1.1, size=(d_model,)).astype(np.float32)
        tensors[f"{p}.self_attn.q_proj.weight"] = rng.normal(0.0, 0.08, size=(d_model, d_model)).astype(np.float32)
        tensors[f"{p}.self_attn.k_proj.weight"] = rng.normal(0.0, 0.08, size=(kv_dim, d_model)).astype(np.float32)
        tensors[f"{p}.self_attn.v_proj.weight"] = rng.normal(0.0, 0.08, size=(kv_dim, d_model)).astype(np.float32)
        tensors[f"{p}.self_attn.o_proj.weight"] = rng.normal(0.0, 0.08, size=(d_model, d_model)).astype(np.float32)
        tensors[f"{p}.mlp.gate_proj.weight"] = rng.normal(0.0, 0.08, size=(d_ffn, d_model)).astype(np.float32)
        tensors[f"{p}.mlp.up_proj.weight"] = rng.normal(0.0, 0.08, size=(d_ffn, d_model)).astype(np.float32)
        tensors[f"{p}.mlp.down_proj.weight"] = rng.normal(0.0, 0.08, size=(d_model, d_ffn)).astype(np.float32)
    _write_safetensors_bf16(dst / "model.safetensors", tensors)
    return cfg


def _extract_grp_kt_shifts(plan: ps.Plan) -> set[int]:
    """Read `window_cfg[7:4]` (`grp_kt_sh`) from every `GEMM` `OP_TILE` descriptor in `plan`."""
    shifts: set[int] = set()
    tblob = plan.templates
    for st in plan.steps:
        for off in range(int(st.template_offset), int(st.template_offset) + int(st.template_size), 64):
            w0 = struct.unpack_from("<I", tblob, off)[0]
            w15 = struct.unpack_from("<I", tblob, off + 15 * 4)[0]
            if (w15 >> 28) == 0 and ((w0 >> 3) & 0x1F) == int(HWOpMode.GEMM):  # OP_TILE GEMM
                w12 = struct.unpack_from("<I", tblob, off + 12 * 4)[0]
                shifts.add((w12 >> 4) & 0x0F)
    return shifts


def _build_k96_onnx(dst_path: Path, *, mode: str) -> Path:
    """Build a minimal 1-projection ONNX model with K=96 (divisible by 32, NOT by 64 or 128)."""
    rng = np.random.default_rng(9601)
    k_dim, n_dim, vocab = 96, 64, 128
    inits: list[onnx.TensorProto] = [
        numpy_helper.from_array(rng.normal(0.0, 0.2, size=(vocab, k_dim)).astype(np.float32), "emb_w"),
        numpy_helper.from_array(rng.normal(0.0, 0.08, size=(n_dim, vocab)).astype(np.float32), "lm_w"),
    ]
    nodes: list[onnx.NodeProto] = [
        helper.make_node("Gather", ["emb_w", "input_ids"], ["h0"], axis=0),
    ]
    w_nk = rng.normal(0.0, 0.08, size=(n_dim, k_dim)).astype(np.float32)
    if mode == "nbits32":
        bp, sc = quantize_w4_sym_zp8(w_nk, block_size=32)
        inits.extend([numpy_helper.from_array(bp, "proj_B"), numpy_helper.from_array(sc, "proj_S")])
        nodes.append(
            helper.make_node(
                "MatMulNBits",
                ["h0", "proj_B", "proj_S"],
                ["h1"],
                name="k96_nbits_proj",
                domain="com.microsoft",
                K=k_dim,
                N=n_dim,
                bits=4,
                block_size=32,
            )
        )
        opsets = [helper.make_opsetid("", 14), helper.make_opsetid("com.microsoft", 1)]
    else:
        inits.append(numpy_helper.from_array(w_nk.T.astype(np.float32), "proj_W"))
        nodes.append(helper.make_node("MatMul", ["h0", "proj_W"], ["h1"], name="k96_dense_proj"))
        opsets = [helper.make_opsetid("", 14)]
    nodes.append(helper.make_node("MatMul", ["h1", "lm_w"], ["logits"], name="lm_head"))
    graph = helper.make_graph(
        nodes,
        f"k96_{mode}",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["B", "S"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", "S", vocab])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=opsets, ir_version=7)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(dst_path))
    return dst_path


def _sum_pkg_weight_buffer_bytes(pkgs_dir: Path, pkg_files: list[str]) -> int:
    total = 0
    for pf in pkg_files:
        plan = ps.parse_v6_package((pkgs_dir / pf).read_bytes())
        total += int(plan.buffers[1].size)
    return total


class TestL26BlockSize64And128(unittest.TestCase):
    """PF1 WP L2.6 + RW-3.3 verification suite."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.work = Path(get_build_dir()) / "verify" / "pf1" / "l2_6_block_size_work"
        cls.work.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1. Default `--block-size 32` & CLI/API Backward Compatibility      #
    # ------------------------------------------------------------------ #

    def test_default_block_size_32_and_existing_cli_defaults_preserved(self) -> None:
        rw_args = export_cli._parse_args(
            ["--from-onnx", "model.onnx", "--hw-dir", "hw_dir"]
        )
        self.assertEqual(rw_args.block_size, 32)
        self.assertEqual(rw_args.w4_calib, "auto")
        self.assertEqual(rw_args.w4_scheme, "asym")
        self.assertFalse(rw_args.reblock_nbits)
        self.assertIsNone(rw_args.lm_head_dtype)
        self.assertEqual(
            onnx_exporter.OnnxRewriteExporter.resolve_lm_head_dtype(rw_args.lm_head_dtype),
            "keep",
        )
        self.assertEqual(rw_args.prefill_m, 32)
        self.assertIsNone(rw_args.prefill_m_tiers)
        self.assertFalse(rw_args.allow_more_tiers)
        self.assertTrue(rw_args.enable_wrapper_fusion)
        self.assertEqual(rw_args.onchip_io_staging, "force_m1")
        self.assertEqual(rw_args.internal_tile_blocked, "auto")
        self.assertTrue(rw_args.slice_lm_head_last_token)
        self.assertEqual(rw_args.ep_embed_mode, 0)

        # Verify opt-out CLI flags on unified export_llm (--from-onnx).
        rw_optout = export_cli._parse_args([
            "--from-onnx", "model.onnx",
            "--hw-dir", "hw_dir",
            "--no-wrapper-fusion",
            "--onchip-io-staging", "off",
            "--internal-tile-blocked", "off",
            "--no-slice-lm-head-last-token",
        ])
        self.assertFalse(rw_optout.enable_wrapper_fusion)
        self.assertEqual(rw_optout.onchip_io_staging, "off")
        self.assertEqual(rw_optout.internal_tile_blocked, "off")
        self.assertFalse(rw_optout.slice_lm_head_last_token)
        rw_disable_alias = export_cli._parse_args([
            "--from-onnx", "model.onnx", "--hw-dir", "hw_dir", "--disable-wrapper-fusion",
        ])
        self.assertFalse(rw_disable_alias.enable_wrapper_fusion)

        exp_args = export_cli._parse_args(
            ["--from-hf", "hf_dir", "--hw-dir", "hw_dir"]
        )
        self.assertEqual(exp_args.block_size, 32)
        self.assertEqual(exp_args.w4_calib, "auto")
        self.assertEqual(exp_args.w4_scheme, "asym")
        self.assertFalse(exp_args.reblock_nbits)
        self.assertIsNone(exp_args.lm_head_dtype)
        self.assertEqual(
            hf_exporter.HfSafetensorsExporter.resolve_lm_head_dtype(exp_args.lm_head_dtype),
            "fp16",
        )
        self.assertEqual(exp_args.prefill_m, 32)
        self.assertIsNone(exp_args.prefill_m_tiers)
        self.assertFalse(exp_args.allow_more_tiers)
        self.assertTrue(exp_args.enable_wrapper_fusion)
        self.assertEqual(exp_args.onchip_io_staging, "force_m1")
        self.assertEqual(exp_args.internal_tile_blocked, "auto")
        self.assertTrue(exp_args.slice_lm_head_last_token)
        self.assertEqual(exp_args.ep_embed_mode, 0)

        # Verify opt-out CLI flags on unified export_llm (--from-hf).
        exp_optout = export_cli._parse_args([
            "--from-hf", "hf_dir",
            "--hw-dir", "hw_dir",
            "--no-wrapper-fusion",
            "--onchip-io-staging", "off",
            "--internal-tile-blocked", "off",
            "--no-slice-lm-head-last-token",
        ])
        self.assertFalse(exp_optout.enable_wrapper_fusion)
        self.assertEqual(exp_optout.onchip_io_staging, "off")
        self.assertEqual(exp_optout.internal_tile_blocked, "off")
        self.assertFalse(exp_optout.slice_lm_head_last_token)

        rw_sig = inspect.signature(rewrite_onnx_llm_bundle)
        self.assertEqual(rw_sig.parameters["block_size"].default, 32)
        self.assertEqual(rw_sig.parameters["lm_head_dtype"].default, "keep")
        self.assertEqual(rw_sig.parameters["w4_calib"].default, "auto")
        self.assertEqual(rw_sig.parameters["w4_scheme"].default, "asym")
        self.assertFalse(rw_sig.parameters["reblock_nbits"].default)
        self.assertTrue(rw_sig.parameters["enable_wrapper_fusion"].default)
        self.assertEqual(rw_sig.parameters["onchip_io_staging"].default, "force_m1")
        self.assertEqual(rw_sig.parameters["internal_tile_blocked"].default, "auto")
        self.assertTrue(rw_sig.parameters["slice_lm_head_last_token"].default)
        self.assertEqual(rw_sig.parameters["ep_embed_mode"].default, 0)

        exp_sig = inspect.signature(export_llm_bundle)
        self.assertEqual(exp_sig.parameters["block_size"].default, 32)
        self.assertEqual(exp_sig.parameters["lm_head_dtype"].default, "fp16")
        self.assertTrue(exp_sig.parameters["slice_lm_head_last_token"].default)
        self.assertEqual(exp_sig.parameters["w4_calib"].default, "auto")
        self.assertEqual(exp_sig.parameters["w4_scheme"].default, "asym")
        self.assertTrue(exp_sig.parameters["enable_wrapper_fusion"].default)
        self.assertEqual(exp_sig.parameters["onchip_io_staging"].default, "force_m1")
        self.assertEqual(exp_sig.parameters["internal_tile_blocked"].default, "auto")
        self.assertEqual(exp_sig.parameters["ep_embed_mode"].default, 0)

        # Default block_size=32 quantization is 100% bit-identical to legacy quantize_w4_group_asym.
        rng = np.random.default_rng(3200)
        w = rng.normal(0.0, 0.1, size=(64, 128)).astype(np.float32)
        b0, s0, z0 = quantize_w4_group_asym(w, block_size=32)
        b1, s1, z1 = quantize_w4_group_calibrated(w, block_size=32, scheme="asym", calib="auto")
        self.assertTrue(np.array_equal(b0, b1))
        self.assertTrue(np.array_equal(s0, s1))
        self.assertTrue(np.array_equal(z0, z1))

        # CLI main() forwarding preserves block_size=64/128 and OPT-SW3 defaults & opt-outs.
        captured_rw: dict[str, object] = {}
        with (
            mock.patch.object(export_cli, "load_hw_config_from_dir", return_value=_hw_rk_xcku5p()),
            mock.patch.object(
                onnx_exporter,
                "rewrite_onnx_llm_bundle",
                side_effect=lambda **kw: captured_rw.update(kw) or {},
            ),
        ):
            rc = export_cli.main(
                ["--from-onnx", "m.onnx", "--hw-dir", "hw", "--block-size", "128", "--w4-calib", "mse"]
            )
        self.assertEqual(rc, 0)
        self.assertEqual(captured_rw["block_size"], 128)
        self.assertEqual(captured_rw["w4_calib"], "mse")
        self.assertEqual(captured_rw["lm_head_dtype"], "keep")
        self.assertTrue(captured_rw["enable_wrapper_fusion"])
        self.assertEqual(captured_rw["onchip_io_staging"], "force_m1")
        self.assertEqual(captured_rw["internal_tile_blocked"], "auto")
        self.assertTrue(captured_rw["slice_lm_head_last_token"])

        captured_rw_off: dict[str, object] = {}
        with (
            mock.patch.object(export_cli, "load_hw_config_from_dir", return_value=_hw_rk_xcku5p()),
            mock.patch.object(
                onnx_exporter,
                "rewrite_onnx_llm_bundle",
                side_effect=lambda **kw: captured_rw_off.update(kw) or {},
            ),
        ):
            rc = export_cli.main([
                "--from-onnx", "m.onnx",
                "--hw-dir", "hw",
                "--no-wrapper-fusion",
                "--onchip-io-staging", "off",
                "--internal-tile-blocked", "off",
                "--no-slice-lm-head-last-token",
            ])
        self.assertEqual(rc, 0)
        self.assertFalse(captured_rw_off["enable_wrapper_fusion"])
        self.assertEqual(captured_rw_off["onchip_io_staging"], "off")
        self.assertEqual(captured_rw_off["internal_tile_blocked"], "off")
        self.assertFalse(captured_rw_off["slice_lm_head_last_token"])

        captured_exp: dict[str, object] = {}
        with (
            mock.patch.object(export_cli, "load_hw_config_from_dir", return_value=_hw_rk_xcku5p()),
            mock.patch.object(
                hf_exporter,
                "export_llm_bundle",
                side_effect=lambda **kw: captured_exp.update(kw) or {},
            ),
        ):
            rc = export_cli.main(
                ["--from-hf", "hf_dir", "--hw-dir", "hw", "--onchip-io-staging", "auto"]
            )
        self.assertEqual(rc, 0)
        self.assertTrue(captured_exp["enable_wrapper_fusion"])
        self.assertEqual(captured_exp["onchip_io_staging"], "auto")
        self.assertEqual(captured_exp["internal_tile_blocked"], "auto")
        self.assertTrue(captured_exp["slice_lm_head_last_token"])
        self.assertEqual(captured_exp["ep_embed_mode"], 0)

        captured_exp_off: dict[str, object] = {}
        with (
            mock.patch.object(export_cli, "load_hw_config_from_dir", return_value=_hw_rk_xcku5p()),
            mock.patch.object(
                hf_exporter,
                "export_llm_bundle",
                side_effect=lambda **kw: captured_exp_off.update(kw) or {},
            ),
        ):
            rc = export_cli.main([
                "--from-hf", "hf_dir",
                "--hw-dir", "hw",
                "--no-slice-lm-head-last-token",
                "--ep-embed-mode", "1",
            ])
        self.assertEqual(rc, 0)
        self.assertFalse(captured_exp_off["slice_lm_head_last_token"])
        self.assertEqual(captured_exp_off["ep_embed_mode"], 1)

    # ------------------------------------------------------------------ #
    # 2. Hardware Capability, 0-ULP Parity & Exact Byte-Reduction Gate   #
    # ------------------------------------------------------------------ #

    def test_compiler_and_emulator_0_ulp_and_exact_byte_reduction_xc7k70t_and_ku5p(self) -> None:
        rng = np.random.default_rng(20261229)
        m_rows, k_dim = 4, 256
        n0, n1 = 128, 256
        w0 = rng.normal(0.0, 0.08, size=(n0, k_dim)).astype(np.float32)
        w1 = rng.normal(0.0, 0.08, size=(n1, k_dim)).astype(np.float32)
        x_q = rng.integers(-120, 121, size=(m_rows, k_dim), dtype=np.int8)
        x_f = x_q.astype(np.float32) * np.float32(1.0 / 127.0)
        raw_w4_bytes = ((n0 + n1) * k_dim) // 2

        for label, cfg, expected_shifts in (
            ("xc7k70t", _hw_xc7k70t(), {32: 1, 64: 2, 128: 3}),
            ("rk_xcku5p", _hw_rk_xcku5p(), {32: 0, 64: 1, 128: 2}),
        ):
            w_buf_by_bs: dict[int, int] = {}
            hdr_by_bs: dict[int, int] = {}
            emu_o0_by_bs: dict[int, np.ndarray] = {}

            for bs in (32, 64, 128):
                # Calibrate outputs against each config's own dequantized weights.
                bp0, sc0, zp0 = quantize_w4_group_calibrated(w0, bs, scheme="asym", calib="mse")
                bp1, sc1, zp1 = quantize_w4_group_calibrated(w1, bs, scheme="asym", calib="mse")
                w0_hat = dequant_w4_group_asym(bp0, sc0, zp0, n0, k_dim, bs)
                w1_hat = dequant_w4_group_asym(bp1, sc1, zp1, n1, k_dim, bs)
                y0_ref_f = x_f @ w0_hat.T
                y1_ref_f = x_f @ w1_hat.T
                out_sc0 = max(float(np.max(np.abs(y0_ref_f))) / 120.0, 1e-5)
                out_sc1 = max(float(np.max(np.abs(y1_ref_f))) / 120.0, 1e-5)

                model = build_linear_w4_island_onnx(
                    m_rows,
                    k_dim,
                    [("o0", w0, out_sc0), ("o1", w1, out_sc1)],
                    graph_name=f"{label}_bs{bs}",
                    block_size=bs,
                    w4_calib="mse",
                )
                res = pb.compile_onnx_to_v6_package(model, hw_config=cfg)

                # 100% pure HW (zero CPU fallback steps) and exact hardware grp_kt_sh encoding.
                non_hw = [s for s in res.plan.steps if int(s.kind) != int(ps.StepKind.COMPUTE_HW)]
                self.assertEqual(non_hw, [], f"{label} bs={bs} unexpectedly used CPU fallback")
                self.assertEqual(_extract_grp_kt_shifts(res.plan), {expected_shifts[bs]})

                # Strict 0-ULP parity between GoldenTileEmulator and compiled GraphIR integer reference.
                emu = GoldenTileEmulator(res.pkg_bytes, hw_config=cfg)
                emu_outs = emu.run_multi([x_q])
                _, ir_env = evaluate_graph_ir_multi(res.graph_ir, [x_q], return_intermediates=True)
                for out_name in res.graph_ir.output_names:
                    diff = np.abs(
                        emu_outs[out_name].reshape(-1).astype(np.int32)
                        - ir_env[out_name].reshape(-1).astype(np.int32)
                    )
                    self.assertEqual(
                        int(np.max(diff)),
                        0,
                        f"{label} bs={bs} output '{out_name}' violated 0-ULP parity",
                    )

                # Dequantized float output of emulator matches each config's own dequantized reference.
                o0_key = res.graph_ir.output_names[0]
                o0_emu_f = emu_outs[o0_key].reshape(m_rows, n0).astype(np.float32) * np.float32(out_sc0)
                cos_self = float(
                    np.dot(o0_emu_f.reshape(-1), y0_ref_f.reshape(-1))
                    / (np.linalg.norm(o0_emu_f) * np.linalg.norm(y0_ref_f) + 1e-12)
                )
                self.assertGreaterEqual(cos_self, 0.998, f"{label} bs={bs} self-ref cosine={cos_self}")

                w_buf = int(res.plan.buffers[1].size)
                hdr_bytes = w_buf - raw_w4_bytes
                w_buf_by_bs[bs] = w_buf
                hdr_by_bs[bs] = hdr_bytes
                emu_o0_by_bs[bs] = emu_outs[o0_key].reshape(-1).copy()

            # Exact header reduction: -50.0% at block_size=64, -75.0% at block_size=128.
            self.assertEqual(hdr_by_bs[32], 6144)
            self.assertEqual(hdr_by_bs[64], 3072)
            self.assertEqual(hdr_by_bs[128], 1536)
            self.assertAlmostEqual(1.0 - (hdr_by_bs[64] / hdr_by_bs[32]), 0.50, places=6)
            self.assertAlmostEqual(1.0 - (hdr_by_bs[128] / hdr_by_bs[32]), 0.75, places=6)

            # Exact total W4+header reduction: -5.556% (-1/18) at bs=64, -8.333% (-1/12) at bs=128.
            self.assertAlmostEqual(
                (w_buf_by_bs[64] - w_buf_by_bs[32]) / w_buf_by_bs[32], -1.0 / 18.0, places=6
            )
            self.assertAlmostEqual(
                (w_buf_by_bs[128] - w_buf_by_bs[32]) / w_buf_by_bs[32], -1.0 / 12.0, places=6
            )

            # Cross-block-size outputs are intentionally NOT 0-ULP identical (governed by accuracy gate).
            self.assertFalse(np.array_equal(emu_o0_by_bs[32], emu_o0_by_bs[64]))
            self.assertFalse(np.array_equal(emu_o0_by_bs[32], emu_o0_by_bs[128]))

    # ------------------------------------------------------------------ #
    # 3. Vectorized Calibration Accuracy Gate & Speed Check              #
    # ------------------------------------------------------------------ #

    def test_vectorized_calibration_accuracy_gate_and_speed(self) -> None:
        rng = np.random.default_rng(7726)
        w_gauss = rng.normal(0.0, 0.05, size=(1024, 1024)).astype(np.float32)
        x_gauss = rng.normal(0.0, 1.0, size=(64, 1024)).astype(np.float32)
        rms_gauss = np.sqrt(np.mean(x_gauss * x_gauss, axis=0) + 1e-12).astype(np.float32)

        # Accuracy & speed gate on 1024x1024 (1,048,576 weights) for block_size in {32, 64, 128}.
        for bs in (32, 64, 128):
            t0 = time.perf_counter()
            bp, sc, zp = quantize_w4_group_calibrated(
                w_gauss, bs, scheme="asym", calib="awq_mse", act_rms=rms_gauss
            )
            elapsed_s = time.perf_counter() - t0
            acc = evaluate_w4_quant_accuracy(w_gauss, bp, sc, zp, bs, x_samples=x_gauss)
            self.assertLess(
                elapsed_s,
                0.5,
                f"Vectorized quantization too slow for 1024x1024 bs={bs}: {elapsed_s:.3f}s",
            )
            self.assertGreaterEqual(
                acc["output_cos_sim"],
                0.995,
                f"bs={bs} output cosine {acc['output_cos_sim']:.5f} < 0.995",
            )
            self.assertGreaterEqual(
                acc["weight_cos_sim"],
                0.995,
                f"bs={bs} weight cosine {acc['weight_cos_sim']:.5f} < 0.995",
            )
            self.assertLessEqual(
                acc["output_rel_rmse"],
                0.10,
                f"bs={bs} output rel_rmse {acc['output_rel_rmse']:.5f} > 0.10",
            )

        # Heavy-tailed weights (1% 6x outliers) + salient activation channels:
        # MSE & AWQ-MSE clipping strictly reduce output RMSE compared to naive minmax.
        w_heavy = rng.normal(0.0, 0.05, size=(512, 512)).astype(np.float32)
        w_heavy[rng.random(w_heavy.shape) < 0.01] *= 6.0
        act_scale = np.ones((512,), dtype=np.float32)
        act_scale[:32] = 8.0
        x_heavy = (rng.normal(0.0, 1.0, size=(64, 512)) * act_scale[None, :]).astype(np.float32)
        rms_heavy = np.sqrt(np.mean(x_heavy * x_heavy, axis=0) + 1e-12).astype(np.float32)

        for bs in (64, 128):
            acc_mm = evaluate_w4_quant_accuracy(
                w_heavy,
                *quantize_w4_group_calibrated(w_heavy, bs, scheme="asym", calib="minmax"),
                bs,
                x_samples=x_heavy,
            )
            acc_mse = evaluate_w4_quant_accuracy(
                w_heavy,
                *quantize_w4_group_calibrated(w_heavy, bs, scheme="asym", calib="mse"),
                bs,
                x_samples=x_heavy,
            )
            acc_awq = evaluate_w4_quant_accuracy(
                w_heavy,
                *quantize_w4_group_calibrated(
                    w_heavy, bs, scheme="asym", calib="awq_mse", act_rms=rms_heavy
                ),
                bs,
                x_samples=x_heavy,
            )
            self.assertLess(acc_mse["output_rel_rmse"], acc_mm["output_rel_rmse"])
            self.assertLess(acc_awq["output_rel_rmse"], acc_mm["output_rel_rmse"])
            self.assertLessEqual(acc_awq["output_rel_rmse"], acc_mse["output_rel_rmse"] + 1e-4)

        # Symmetric scheme (zp == 8) works cleanly across all calibration modes & block sizes.
        w_small = rng.normal(0.0, 0.06, size=(64, 256)).astype(np.float32)
        rms_small = np.ones((256,), dtype=np.float32)
        for bs in (32, 64, 128):
            for cal in ("minmax", "mse", "awq_mse"):
                bp_s, sc_s, zp_s = quantize_w4_group_calibrated(
                    w_small, bs, scheme="sym", calib=cal, act_rms=rms_small
                )
                self.assertTrue(np.all(zp_s == 8))
                self.assertTrue(np.all(sc_s > 0.0))
                self.assertEqual(bp_s.shape, (64, 256 // bs, bs // 2))

    # ------------------------------------------------------------------ #
    # 4. End-to-End SafeTensors Export (`block_size=32, 64, 128`)        #
    # ------------------------------------------------------------------ #

    def test_safetensors_export_block_size_32_64_128_e2e_ku5p(self) -> None:
        ckpt_dir = self.work / "hf_tiny_ckpt"
        _create_tiny_safetensors_checkpoint(ckpt_dir, d_model=128, d_ffn=256, n_layers=1)
        hw_cfg = _hw_rk_xcku5p()

        raw_w4_layer = (
            (128 + 64 + 64) * 128  # qkv
            + 128 * 128            # o
            + (256 + 256) * 128    # gate_up
            + 128 * 256            # down
        ) // 2
        w_bytes_by_bs: dict[int, int] = {}
        hdr_bytes_by_bs: dict[int, int] = {}
        vram_by_bs: dict[int, int] = {}

        for bs in (32, 64, 128):
            out_dir = self.work / f"st_bundle_bs{bs}"
            with contextlib.redirect_stdout(io.StringIO()):
                man = export_llm_bundle(
                    ckpt_dir,
                    hw_cfg,
                    out_dir,
                    prefill_m=1,
                    block_size=bs,
                    workers=1,
                    parallel_profile="serial",
                )
            self.assertEqual(man["block_size"], bs)
            self.assertEqual(man["total_cpu_fallback_steps"], 0)
            self.assertEqual(man["lm_head_dtype"], "fp16")
            if bs == 32:
                self.assertNotIn("w4_quant_calibration", man)
            else:
                qcal = man["w4_quant_calibration"]
                self.assertEqual(qcal["block_size"], bs)
                self.assertEqual(qcal["calib_effective"], "awq_mse")
                self.assertEqual(qcal["quantized_projections"], 7)
                self.assertGreaterEqual(qcal["min_weight_cos_sim"], 0.995)

            pkgs_dir = out_dir / "pkgs"
            pkg_files = [
                f"layer_00_{iname}_m1.pkg.bin" for iname in ("qkv", "o", "gate_up", "down")
            ]
            w_tot = _sum_pkg_weight_buffer_bytes(pkgs_dir, pkg_files)
            w_bytes_by_bs[bs] = w_tot
            hdr_bytes_by_bs[bs] = w_tot - raw_w4_layer
            vram_by_bs[bs] = int(man["estimated_vram_1x_bytes"])

            # Verify every exported package runs cleanly in GoldenTileEmulator with exact grp_kt_sh.
            expected_sh = {32: 0, 64: 1, 128: 2}[bs]
            rng_in = np.random.default_rng(4000 + bs)
            for pf in pkg_files:
                pkg_bytes = (pkgs_dir / pf).read_bytes()
                plan = ps.parse_v6_package(pkg_bytes)
                self.assertEqual(_extract_grp_kt_shifts(plan), {expected_sh})
                in_t = plan.tensors[0]
                in_k = int(in_t.dims[max(0, int(in_t.ndim) - 1)])
                x_q = rng_in.integers(-100, 101, size=(1, in_k), dtype=np.int8)
                outs = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg).run_multi([x_q])
                self.assertTrue(outs)
                for arr in outs.values():
                    self.assertEqual(arr.dtype, np.int8)

        self.assertGreater(vram_by_bs[32], vram_by_bs[64])
        self.assertGreater(vram_by_bs[64], vram_by_bs[128])
        self.assertAlmostEqual(1.0 - (hdr_bytes_by_bs[64] / hdr_bytes_by_bs[32]), 0.50, places=6)
        self.assertAlmostEqual(1.0 - (hdr_bytes_by_bs[128] / hdr_bytes_by_bs[32]), 0.75, places=6)
        self.assertAlmostEqual(
            (w_bytes_by_bs[64] - w_bytes_by_bs[32]) / w_bytes_by_bs[32], -1.0 / 18.0, places=6
        )
        self.assertAlmostEqual(
            (w_bytes_by_bs[128] - w_bytes_by_bs[32]) / w_bytes_by_bs[32], -1.0 / 12.0, places=6
        )

    # ------------------------------------------------------------------ #
    # 5. End-to-End ONNX Rewrite (MatMulNBits Re-Block & Dense FP16)     #
    # ------------------------------------------------------------------ #

    def test_onnx_rewrite_reblock_nbits_and_fp16_block_size_64_128_e2e(self) -> None:
        hw_cfg = _hw_rk_xcku5p()
        q4_onnx = build_synthetic_onnx_llm(self.work / "src_q4_reblock", mode="q4_opset14")
        fp16_onnx = build_synthetic_onnx_llm(self.work / "src_fp16_reblock", mode="fp16_opset18")

        # 2 layers x (qkv[256x128] + o[128x128] + gate[256x128] + up[256x128] + down[128x256])
        raw_w4_total = 2 * ((256 + 128 + 256 + 256) * 128 + 128 * 256) // 2
        w_bytes_by_bs: dict[int, int] = {}
        hdr_bytes_by_bs: dict[int, int] = {}

        for bs in (32, 64, 128):
            out_dir = self.work / f"rw_q4_bs{bs}"
            with contextlib.redirect_stdout(io.StringIO()):
                man = rewrite_onnx_llm_bundle(
                    q4_onnx,
                    hw_cfg,
                    out_dir,
                    prefill_m=1,
                    block_size=bs,
                    lm_head_dtype="keep",
                    max_calib_prompts=1,
                    max_calib_tokens=8,
                    workers=1,
                    parallel_profile="serial",
                )
            self.assertEqual(man["block_size"], bs)
            self.assertEqual(man["lm_head_dtype"], "keep")
            self.assertEqual(man["total_offloaded_projections"], 10)
            self.assertEqual(man["total_cpu_fallback_steps"], 0)
            for isl in man["islands"]:
                for o_meta in isl["outputs"]:
                    self.assertEqual(o_meta["block_size"], bs)

            if bs == 32:
                self.assertNotIn("w4_quant_calibration", man)
            else:
                qcal = man["w4_quant_calibration"]
                self.assertEqual(qcal["block_size"], bs)
                self.assertEqual(qcal["calib_effective"], "awq_mse")
                self.assertEqual(qcal["quantized_projections"], 10)
                self.assertGreaterEqual(qcal["min_weight_cos_sim"], 0.995)

            pkgs_dir = out_dir / "pkgs"
            pkg_files = [str(isl["m1_pkg"]) for isl in man["islands"]]
            w_tot = _sum_pkg_weight_buffer_bytes(pkgs_dir, pkg_files)
            w_bytes_by_bs[bs] = w_tot
            hdr_bytes_by_bs[bs] = w_tot - raw_w4_total

            expected_sh = {32: 0, 64: 1, 128: 2}[bs]
            rng_in = np.random.default_rng(5000 + bs)
            for pf in pkg_files:
                pkg_bytes = (pkgs_dir / pf).read_bytes()
                plan = ps.parse_v6_package(pkg_bytes)
                self.assertEqual(_extract_grp_kt_shifts(plan), {expected_sh})
                in_t = plan.tensors[0]
                in_k = int(in_t.dims[max(0, int(in_t.ndim) - 1)])
                x_q = rng_in.integers(-100, 101, size=(1, in_k), dtype=np.int8)
                outs = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg).run_multi([x_q])
                self.assertTrue(outs)

        self.assertAlmostEqual(1.0 - (hdr_bytes_by_bs[64] / hdr_bytes_by_bs[32]), 0.50, places=6)
        self.assertAlmostEqual(1.0 - (hdr_bytes_by_bs[128] / hdr_bytes_by_bs[32]), 0.75, places=6)
        self.assertAlmostEqual(
            (w_bytes_by_bs[64] - w_bytes_by_bs[32]) / w_bytes_by_bs[32], -1.0 / 18.0, places=6
        )
        self.assertAlmostEqual(
            (w_bytes_by_bs[128] - w_bytes_by_bs[32]) / w_bytes_by_bs[32], -1.0 / 12.0, places=6
        )

        # Interop check: dense FP16 ONNX rewrite with block_size=64 + A3.1 prefill_m_tiers + A4.1a wrapper_fusion.
        fp16_out = self.work / "rw_fp16_bs64_mtier_wf"
        with contextlib.redirect_stdout(io.StringIO()):
            man_f16 = rewrite_onnx_llm_bundle(
                fp16_onnx,
                hw_cfg,
                fp16_out,
                prefill_m_tiers="8,16",
                enable_wrapper_fusion=True,
                block_size=64,
                lm_head_dtype="keep",
                max_calib_prompts=1,
                max_calib_tokens=8,
                workers=1,
                parallel_profile="serial",
            )
        self.assertEqual(man_f16["block_size"], 64)
        self.assertEqual(man_f16["prefill_m_tiers"], [8, 16])
        self.assertTrue(man_f16["wrapper_fusion_enabled"])
        self.assertEqual(man_f16["total_cpu_fallback_steps"], 0)
        self.assertGreaterEqual(man_f16["w4_quant_calibration"]["min_weight_cos_sim"], 0.995)

    # ------------------------------------------------------------------ #
    # 6. Negative Tests: Invalid block_size & Non-Divisor K Rejected     #
    # ------------------------------------------------------------------ #

    def test_negative_invalid_block_size_and_non_divisor_k_rejected(self) -> None:
        # Invalid integer / non-integer values in validator.
        for bad in (0, -32, 17, 24, 48, 96, 256, True, "64"):
            with self.assertRaises(ValueError, msg=f"validate_w4_block_size should reject {bad!r}"):
                validate_w4_block_size(bad)  # type: ignore[arg-type]

        # Hardware capability guard: block_size=16 is valid on XC7K70T (tile_k=16), rejected on KU5P (tile_k=32).
        self.assertEqual(validate_w4_block_size(16, _hw_xc7k70t()), 16)
        with self.assertRaises(ValueError):
            validate_w4_block_size(16, _hw_rk_xcku5p())

        # CLI argument parser rejects unsupported --block-size values immediately.
        for bad_cli in ("17", "0", "256", "-32"):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm_rw:
                    export_cli._parse_args(
                        ["--from-onnx", "m.onnx", "--hw-dir", "hw", "--block-size", bad_cli]
                    )
                self.assertEqual(cm_rw.exception.code, 2)
                with self.assertRaises(SystemExit) as cm_exp:
                    export_cli._parse_args(
                        ["--from-hf", "m", "--hw-dir", "hw", "--block-size", bad_cli]
                    )
                self.assertEqual(cm_exp.exception.code, 2)

        # Non-divisor of K rejected cleanly in quantizer, SafeTensors export, and ONNX rewrite.
        w_k96 = np.zeros((32, 96), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "not divisible by block_size=128"):
            quantize_w4_group_calibrated(w_k96, block_size=128)
        with self.assertRaisesRegex(ValueError, "not divisible by block_size=64"):
            quantize_w4_group_calibrated(w_k96, block_size=64)

        ckpt_k96 = self.work / "hf_k96_ckpt"
        _create_tiny_safetensors_checkpoint(
            ckpt_k96, d_model=96, d_ffn=192, n_layers=1, n_heads=3, n_kv=1
        )
        with self.assertRaisesRegex(ValueError, "not divisible by block_size=128"):
            export_llm_bundle(
                ckpt_k96, _hw_rk_xcku5p(), self.work / "bad_st_k96", prefill_m=1, block_size=128, workers=1
            )

        onnx_k96_nb = _build_k96_onnx(self.work / "k96_nbits.onnx", mode="nbits32")
        with self.assertRaisesRegex(ValueError, "not divisible by block_size=128"):
            rewrite_onnx_llm_bundle(
                onnx_k96_nb, _hw_rk_xcku5p(), self.work / "bad_rw_nb", prefill_m=1, block_size=128, workers=1
            )

        onnx_k96_fp = _build_k96_onnx(self.work / "k96_dense.onnx", mode="dense")
        with self.assertRaisesRegex(ValueError, "not divisible by block_size=128"):
            rewrite_onnx_llm_bundle(
                onnx_k96_fp, _hw_rk_xcku5p(), self.work / "bad_rw_fp", prefill_m=1, block_size=128, workers=1
            )

    # ------------------------------------------------------------------ #
    # 7. Evidence JSON Schema, Honesty & Zero-Absolute-Path Gate         #
    # ------------------------------------------------------------------ #

    def test_l2_6_block_size_evidence_json_schema_and_honesty(self) -> None:
        ev_path = Path(get_build_dir()) / "verify" / "pf1" / "l2_6_block_size_evidence.json"
        self.assertTrue(ev_path.is_file(), f"Missing evidence JSON: {ev_path.name}")
        data = json.loads(ev_path.read_text(encoding="utf-8"))

        issues = perf_evidence.validate_evidence_record(
            data, require_7_6=True, check_paths=True
        )
        self.assertEqual(issues, [], f"Evidence validation issues: {issues}")
        self.assertEqual(perf_evidence.find_absolute_paths_in_obj(data), [])

        self.assertEqual(data["stage"], "pf1")
        self.assertEqual(data["wp"], "L2.6+RW-3.3")
        self.assertFalse(data["claims_board_pass"])
        self.assertEqual(data["rtl_changes_required"], False)
        self.assertEqual(data["default_block_size"], 32)
        self.assertEqual(tuple(data["hardware_capability"]["lowbit_group_sizes"]), LOWBIT_GROUP_SIZES)

        # Qwen3.5-0.8B exact analytical byte-reduction projection (423 -> 400 / 388 MB).
        q35 = data["qwen35_0_8b_projection"]["all_187_projections_incl_lm_head"]
        self.assertEqual(q35["bs32_weight_plus_header_bytes"], 423272448)
        self.assertEqual(q35["bs64_weight_plus_header_bytes"], 399757312)
        self.assertEqual(q35["bs128_weight_plus_header_bytes"], 387999744)
        self.assertAlmostEqual(q35["bs64_header_reduction_pct"], -50.0, places=2)
        self.assertAlmostEqual(q35["bs128_header_reduction_pct"], -75.0, places=2)
        self.assertAlmostEqual(q35["bs64_total_reduction_pct"], -5.56, places=2)
        self.assertAlmostEqual(q35["bs128_total_reduction_pct"], -8.33, places=2)

        # Honest BLOCKED note for live board Qwen3.5 perplexity until board insmod & bundle ready.
        board_eval = data["live_board_qwen35_perplexity"]
        self.assertEqual(board_eval["status"], "blocked")
        self.assertEqual(board_eval["result"], "BLOCKED")
        self.assertTrue(board_eval["reason"])


if __name__ == "__main__":
    unittest.main()
