#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Canonical end-to-end multi-scale, multi-distribution, multi-feature 0-ULP matrix (`test.harness`)."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from litexnn.common import (
    SUBFLAG_DECONV_INTERLEAVE,
    DType,
    HWFeature,
    HardwareConfig,
    LayerFlags,
    OpType,
    get_build_dir,
)
from litexnn.compiler import compile_onnx_to_package
from test.harness import (
    CANONICAL_DISTRIBUTIONS,
    TierMismatchError,
    VerificationPipeline,
    assert_0ulp_byte_exact,
    build_parametric_deconv_onnx,
    build_parametric_pointwise_dma_onnx,
    generate_distribution_sample,
    inject_external_samples,
    is_vivado_xsim_available,
    load_mnist_samples,
    quantize_for_graph,
    select_model_specs,
)
from test.harness.cli import main as harness_cli_main


class TestE2EOperatorMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = get_build_dir("harness")
        base.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(dir=base, prefix="e2e_matrix_")
        cls.work_dir = Path(cls._tmp.name)
        cls.pipeline = VerificationPipeline(work_dir=cls.work_dir)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_01_distributions_external_injection_and_diagnostic_contracts(self):
        """Verify all 6 distributions, `.npy`/`.npz`/raw-quantized sample injection, and `TierMismatchError`."""
        shp = (1, 3, 7, 9)
        for dist in CANONICAL_DISTRIBUTIONS:
            s_i8 = generate_distribution_sample(dist, shp, 0.02, -10, DType.INT8, seed=42)
            s_u8 = generate_distribution_sample(dist, shp, 0.02, 132, DType.UINT8, seed=42)
            self.assertEqual(s_i8.x_fp32.shape, shp)
            self.assertEqual(s_u8.x_fp32.shape, shp)

        # Boundary must hit exact qmin (-128 / 0) and qmax (127 / 255) after quantization.
        bnd_i8 = generate_distribution_sample("boundary", (1, 2, 8, 8), 0.025, -12, DType.INT8, seed=7)
        q_bnd  = np.clip(np.rint(bnd_i8.x_fp32 / 0.025) - 12, -128, 127).astype(np.int8)
        self.assertIn(-128, q_bnd)
        self.assertIn(127,  q_bnd)
        self.assertIn(-12,  q_bnd)

        # Sparse must keep majority of elements at exact zero_point.
        spr_u8 = generate_distribution_sample("sparse", (1, 4, 8, 8), 0.02, 135, DType.UINT8, seed=9)
        q_spr  = np.clip(np.rint(spr_u8.x_fp32 / 0.02) + 135, 0, 255).astype(np.uint8)
        self.assertGreaterEqual(float(np.mean(q_spr == 135)), 0.70)

        # External `.npy`, `.npz`, and raw quantized `int8` array injection round-trip.
        npy_p = self.work_dir / "ext_fp.npy"
        npz_p = self.work_dir / "ext_q.npz"
        np.save(npy_p, np.linspace(-0.5, 0.5, 2 * 3 * 4 * 4, dtype=np.float32).reshape(2, 3, 4, 4))
        raw_q = np.arange(-24, 24, dtype=np.int8).reshape(1, 4, 4, 3)
        np.savez(npz_p, inputs_i8=raw_q, labels_i64=np.array([5], dtype=np.int64))

        ext_fp = inject_external_samples(npy_p, (1, 3, 4, 4), 0.02, -5, DType.INT8, max_samples=2)
        self.assertEqual(len(ext_fp), 2)
        self.assertEqual(ext_fp[0].x_fp32.shape, (1, 3, 4, 4))

        pw_comp = compile_onnx_to_package(
            build_parametric_pointwise_dma_onnx(in_c=3, in_h=4, in_w=4), hw_config=HardwareConfig(features="CNN")
        )
        ext_q = inject_external_samples(
            npz_p, (1, 3, 4, 4), pw_comp.graph_ir.input_scale, pw_comp.graph_ir.input_zp, DType.INT8
        )
        self.assertEqual(len(ext_q), 1)
        self.assertEqual(ext_q[0].label, 5)
        self.assertIsNotNone(ext_q[0].q_override)
        np.testing.assert_array_equal(
            quantize_for_graph(pw_comp.graph_ir, ext_q[0].x_fp32).reshape(-1),
            raw_q.reshape(-1),
        )
        np.testing.assert_array_equal(
            quantize_for_graph(pw_comp.graph_ir, ext_q[0].x_fp32, ext_q[0].q_override).reshape(-1),
            raw_q.reshape(-1),
        )

        # MNIST sample loader adapts cleanly to both native [1, 1, 28, 28] and non-MNIST shapes.
        mn_native  = load_mnist_samples((1, 1, 28, 28), num_samples=2)
        mn_adapted = load_mnist_samples((1, 3, 14, 14), num_samples=2)
        self.assertEqual(mn_native[0].x_fp32.shape, (1, 1, 28, 28))
        self.assertIsNotNone(mn_native[0].label)
        self.assertEqual(mn_adapted[0].x_fp32.shape, (1, 3, 14, 14))

        # Structured `TierMismatchError` diagnostic verification when 1 output byte differs.
        ref = np.array([10, -20, 30, 40], dtype=np.int8)
        bad = np.array([10, -19, 30, 40], dtype=np.int8)
        with self.assertRaises(TierMismatchError) as cm:
            assert_0ulp_byte_exact(
                ref, bad,
                model_name="unit_probe", features_expr="CNN",
                sample_name="uniform", ref_tier="ir", got_tier="c_sw",
            )
        self.assertEqual(cm.exception.details["mismatches"], 1)
        self.assertEqual(cm.exception.details["max_abs_diff"], 1)
        self.assertEqual(cm.exception.details["first_diffs"][0]["flat_idx"], 1)

    def test_02_lowering_invariants_strided_zero_im2col_and_deconv_interleave(self):
        """Verify compiler lowering contracts (`STRIDED_OUT/IN`, zero `im2col_cycles`, `ConvTranspose2D` interleave)."""
        cfg_cnn = HardwareConfig(features="CNN")
        pw_comp = compile_onnx_to_package(
            build_parametric_pointwise_dma_onnx(in_c=3, in_h=4, in_w=4, mid_c=12, out_classes=6),
            hw_config=cfg_cnn,
        )
        conv0_idx = next(i for i, d in enumerate(pw_comp.lowered.layer_descs) if d.op_type == int(OpType.CONV2D))
        d0        = pw_comp.lowered.layer_descs[conv0_idx]
        d1        = pw_comp.lowered.layer_descs[conv0_idx + 1]
        self.assertTrue(bool(d0.flags & int(LayerFlags.FUSED_LUT)))
        self.assertTrue(bool(d0.flags & int(LayerFlags.STRIDED_OUT)))
        self.assertTrue(bool(d0.flags & int(LayerFlags.SPATIAL_IM2COL)))
        self.assertTrue(bool(d1.flags & int(LayerFlags.STRIDED_IN)))
        self.assertFalse(bool(d1.flags & int(LayerFlags.IM2COL_NEEDED)))

        sample = generate_distribution_sample("uniform", (1, 3, 4, 4), pw_comp.graph_ir.input_scale, pw_comp.graph_ir.input_zp)
        q_in   = quantize_for_graph(pw_comp.graph_ir, sample.x_fp32)
        _, meta = self.pipeline.c_sw.run_package(pw_comp.pkg_bytes, q_in, cfg_cnn)
        self.assertEqual(meta["layer_profs"][conv0_idx]["compact_cycles"], 0)
        self.assertEqual(meta["layer_profs"][conv0_idx]["im2col_cycles"],  0)
        self.assertEqual(meta["layer_profs"][conv0_idx + 1]["im2col_cycles"], 0)

        dc_comp = compile_onnx_to_package(build_parametric_deconv_onnx(), hw_config=cfg_cnn)
        descs   = dc_comp.lowered.layer_descs
        self.assertEqual(sum(1 for d in descs if d.op_type == int(OpType.CONV2D) and (d.flags & int(LayerFlags.SPATIAL_IM2COL))), 3)
        self.assertEqual(sum(1 for d in descs if d.op_type == int(OpType.CONV_TRANSPOSE2D) and (d.reserved5 & SUBFLAG_DECONV_INTERLEAVE)), 2)

    def test_03_micro_and_medium_catalog_6_distributions_and_cpu_fallbacks(self):
        """Run all 16 micro & medium catalog models (`M=1,7,29`, `C=3,24,40`, `S=29,50`, MNIST) across all 6 distributions."""
        specs  = select_model_specs(scales=("micro", "medium"))
        self.assertGreaterEqual(len(specs), 16)

        report = self.pipeline.verify_model_specs(
            specs,
            tiers           = ("ir", "emulator", "c_sw"),
            distributions   = CANONICAL_DISTRIBUTIONS,
            check_fallbacks = True,
            seed            = 2026,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.total_models, len(specs))
        self.assertGreater(report.fallbacks_verified, 30)
        self.assertGreater(report.caps_gates_verified, 10)
        self.assertGreater(report.total_checked_bytes, 10_000)

    def test_04_large_scale_multichunk_deep_resnet_and_s197_vit(self):
        """Verify large-scale `K=256` multi-chunk W4A8, deep 4-stage ResNet, `S=197` ViT, `FULL` W8+W4 ViT, and `D=288` W4 Causal Decoder."""
        specs = select_model_specs(scales=("large",))
        self.assertEqual(len(specs), 5)

        report = self.pipeline.verify_model_specs(
            specs,
            tiers           = ("ir", "emulator", "c_sw"),
            distributions   = ("uniform", "boundary", "sparse", "sinusoidal_ramp"),
            check_fallbacks = True,
            seed            = 3030,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.total_models, 5)
        self.assertGreater(report.total_checked_bytes, 1_500)

    def test_05_vivado_xsim_end_to_end_and_cli_smoke(self):
        """Verify end-to-end Vivado `xsim` RTL 0-ULP across Pointwise, Spatial2D, Deconv, Transformer, ViT & W4A8 via CLI."""
        self.assertEqual(harness_cli_main(["--list"]), 0)
        if not is_vivado_xsim_available():
            self.skipTest("Vivado xsim binaries not installed.")

        out_json = self.work_dir / "xsim_cli_report.json"
        rc = harness_cli_main([
            "--tiers", "ir,emulator,c_sw,xsim",
            "--features", "FULL",
            "--models", ",".join([
                "micro_gemm_odd_m1",
                "micro_pointwise_dma_odd",
                "micro_uint8_asym_odd_hw",
                "micro_deconv_upsample",
                "medium_bert_encoder_s29",
                "micro_w4a8_m29_prefill",
                "large_hybrid_w8_w4_vit_llm",
            ]),
            "--distributions", "uniform,boundary",
            "--work-dir", str(self.work_dir / "cli_xsim"),
            "--out-json", str(out_json),
        ])
        self.assertEqual(rc, 0)
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertTrue(payload["passed"])
        self.assertEqual(payload["total_models"], 7)
        self.assertEqual(payload["tiers_requested"], ["ir", "emulator", "c_sw", "xsim"])


if __name__ == "__main__":
    unittest.main()
