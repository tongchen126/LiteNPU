#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unit invariants for the feature-compatibility matrix suite.

The fast tests below are part of the canonical `python3 -m unittest discover -s test` gate.
They check catalog/FPS/feature-probe logic and compile three representative proxies.  The full
0-ULP simulation sweep is the CLI (`test/model_matrix/run_matrix.py`) and is additionally exposed
as `MatrixSimulationTest` behind `LITENPU_MATRIX_SIM=1` so CI can opt in without slowing the
default unit suite.
"""

from __future__ import annotations

import os
from pathlib import Path
import unittest

from litenpu.common import HWFeature
from litenpu.compiler import compile_onnx_to_package
from test.model_matrix import (
    DEFAULT_CLOCK_HZ,
    DEFAULT_LANES_N,
    DEFAULT_SIMD_K,
    estimate_decode_tokens_per_second,
    estimate_throughput,
    get_matrix_catalog,
    select_matrix_models,
)
from test.model_matrix.builders import MODEL_BUILDERS
from test.model_matrix.catalog import MatrixModel
from test.model_matrix.fps import throughput_table
from test.model_matrix.verify import (
    MATRIX_TIERS,
    _lower_masks,
    _partition_layers,
    _model_cfg,
    run_matrix_verification,
)


class MatrixCatalogTest(unittest.TestCase):
    def test_catalog_is_non_empty_and_unique(self):
        catalog = get_matrix_catalog()
        self.assertGreaterEqual(len(catalog), 30)
        self.assertEqual(len(catalog), len(set(catalog)))
        for name, model in catalog.items():
            self.assertIsInstance(model, MatrixModel, name)
            self.assertEqual(name, model.name)
            self.assertTrue(model.reference, name)
            self.assertTrue(model.notes, name)
            self.assertTrue(model.input_shape, name)
            self.assertIsInstance(model.features, HWFeature, name)

    def test_every_supported_feature_combination_is_covered(self):
        masks = {int(m.features) for m in get_matrix_catalog().values()}
        required = {
            int(HWFeature.CORE_BASE),
            int(HWFeature.POINTWISE),
            int(HWFeature.SPATIAL2D),
            int(HWFeature.CNN),
            int(HWFeature.SEQ_TF),
            int(HWFeature.VIT),
            int(HWFeature.CNN | HWFeature.LOWBIT),
            int(HWFeature.SEQ_TF | HWFeature.LOWBIT),
            int(HWFeature.FULL),
        }
        self.assertTrue(required.issubset(masks), sorted(required - masks))

    def test_builders_are_registered_and_callable(self):
        for name, model in get_matrix_catalog().items():
            self.assertIn(model.build_fn, MODEL_BUILDERS.values(), name)
            proto = model.build_fn()
            self.assertEqual(len(proto.graph.input), 1, name)
            self.assertEqual(len(proto.graph.output), 1, name)

    def test_select_filters(self):
        all_models = select_matrix_models()
        self.assertEqual(len(all_models), len(get_matrix_catalog()))
        cnn = select_matrix_models(cnn_only=True)
        self.assertTrue(cnn)
        self.assertTrue(all(m.is_cnn for m in cnn))
        core = select_matrix_models(features=HWFeature.CORE_BASE)
        self.assertTrue(all(int(m.features) == int(HWFeature.CORE_BASE) for m in core))
        one = select_matrix_models(names=["resnet18"])
        self.assertEqual([m.name for m in one], ["resnet18"])
        with self.assertRaises(KeyError):
            select_matrix_models(names=["does_not_exist"])

    def test_models_json_matches_catalog(self):
        """`models.json` is the shareable model collection manifest; keep it in sync."""
        import json
        rows = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf-8"))
        catalog = get_matrix_catalog()
        self.assertEqual(len(rows), len(catalog))
        by_name = {r["name"]: r for r in rows}
        self.assertEqual(set(by_name), set(catalog))
        for name, model in catalog.items():
            row = by_name[name]
            self.assertEqual(row["features"], model.features_expr, name)
            self.assertEqual(row["feature_mask"], int(model.features), name)
            self.assertEqual(tuple(row["input_shape"]), model.input_shape, name)
            self.assertEqual(row["proxy_builder"], "builders." + model.build_fn.__name__, name)
            self.assertAlmostEqual(row["estimated_inf_per_s"],
                                   round(estimate_throughput(model).estimated_fps, 3), places=3)


class FpsModelTest(unittest.TestCase):
    def test_reference_array_geometry(self):
        self.assertEqual(DEFAULT_SIMD_K * DEFAULT_LANES_N, 256)
        self.assertEqual(DEFAULT_CLOCK_HZ, 133e6)

    def test_estimates_are_positive_and_ranked(self):
        models = list(get_matrix_catalog().values())
        estimates = [estimate_throughput(m) for m in models]
        self.assertTrue(all(e.estimated_fps > 0 for e in estimates))
        self.assertTrue(all(e.ideal_fps >= e.estimated_fps for e in estimates))
        # Larger compute at the same efficiency must not be faster.
        le_net = next(m for m in models if m.name == "lenet5_mnist")
        resnet = next(m for m in models if m.name == "resnet18")
        self.assertGreater(estimate_throughput(le_net).estimated_fps,
                           estimate_throughput(resnet).estimated_fps)

    def test_w4_doubles_the_array_peak(self):
        u8 = select_matrix_models(names=["resnet18"])[0]
        w4 = select_matrix_models(names=["resnet18_w4"])[0]
        e8 = estimate_throughput(u8)
        e4 = estimate_throughput(w4)
        self.assertAlmostEqual(e4.peak_macs_s / e8.peak_macs_s, 2.0, places=9)

    def test_llm_decode_estimate(self):
        llm = select_matrix_models(names=["llama_1b"])[0]
        self.assertGreater(estimate_decode_tokens_per_second(llm), 0.0)
        row = throughput_table([llm])[0]
        self.assertIsNotNone(row["decode_tok_s"])

    def test_throughput_table_is_json_serialisable(self):
        import json
        json.dumps(throughput_table(list(get_matrix_catalog().values())))


class FeatureProbeTest(unittest.TestCase):
    def test_lower_masks_are_strict_submasks(self):
        for model in get_matrix_catalog().values():
            for mask in _lower_masks(model.features):
                self.assertEqual(int(mask) & int(model.features), int(mask), model.name)
                self.assertLess(mask.bit_count(), model.features.bit_count(), model.name)

    def test_matrix_tiers_are_canonical_software_tiers(self):
        self.assertEqual(MATRIX_TIERS, ("ir", "emulator", "mockplan"))

    def test_removed_and_unknown_tiers_are_rejected_by_cli_runner(self):
        for tier in ("unknown_tier", "all", "c_sw", "migen_sim", "xsim", "fpga"):
            with self.subTest(tier=tier), self.assertRaises(ValueError):
                run_matrix_verification(
                    select_matrix_models(names=["dlinear_mlp"]),
                    tiers=("ir", tier),
                    verbose=False,
                )


class ProxyCompileTest(unittest.TestCase):
    """Compile a representative proxy per feature class and assert hardware coverage."""

    REPRESENTATIVE = ("dlinear_mlp", "lenet5_mnist", "resnet18", "bert_base", "vit_b16", "vit_w4")

    def test_representative_proxies_compile_without_feature_gated_fallback(self):
        for name in self.REPRESENTATIVE:
            model = get_matrix_catalog()[name]
            compiled = compile_onnx_to_package(model.build_fn(), hw_config=_model_cfg(model))
            _, hw, glue, gated = _partition_layers(compiled)
            self.assertEqual(gated, 0, f"{name} has feature-gated CPU layers")
            self.assertGreater(hw, 0, name)
            req = int(compiled.parsed_package.required_features)
            self.assertEqual(req & ~int(model.features), 0,
                             f"{name} requires 0x{req:02x} but declares {model.features_expr}")


@unittest.skipUnless(os.environ.get("LITENPU_MATRIX_SIM") == "1",
                     "set LITENPU_MATRIX_SIM=1 to run the full simulation matrix")
class MatrixSimulationTest(unittest.TestCase):
    """Full compile + 0-ULP software-tier sweep (slow; opt in via LITENPU_MATRIX_SIM)."""

    def test_full_matrix_software_tiers(self):
        report = run_matrix_verification(
            tiers=("ir", "emulator", "mockplan"),
            distributions=("uniform", "boundary"),
            check_minimal=True,
            check_gating=True,
            verbose=False,
        )
        self.assertTrue(report["passed"],
                        [r["name"] + ": " + str(r["error"]) for r in report["results"]
                         if r["status"] != "pass"])


if __name__ == "__main__":
    unittest.main()
