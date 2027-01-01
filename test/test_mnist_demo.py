#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

import importlib.util
import os
import tempfile
import unittest

import numpy as np
import onnx

from litenpu.bench.fixtures.mnist import build_and_export_mnist_demo
from litenpu.common import (
    DType,
    HWFeature,
    derive_dtypes_for_features,
    get_build_dir,
    pack_flags_word as common_pack_flags_word,
    pack_quant_word as common_pack_quant_word,
)


class TestMnistOnnxDemo(unittest.TestCase):
    def test_canonical_fixture_exports_and_shared_helpers(self):
        from litenpu import model_builders
        from litenpu.bench.fixtures import mnist as fixture_pkg
        from litenpu.bench.fixtures.mnist import (
            build_and_export_mnist_demo as fixture_build,
            generate_mnist28_dataset as fixture_generate,
            load_idx_mnist as fixture_load,
        )
        from litenpu.bench.fixtures.mnist import dataset as fixture_dataset
        from litenpu.bench.fixtures.mnist import train_export as fixture_train_export
        from test.harness import OnnxQDQGraphBuilder, pack_flags_word, pack_quant_word
        from test.harness import models as harness_models

        self.assertIs(fixture_build, fixture_train_export.build_and_export_mnist_demo)
        self.assertIs(fixture_build, build_and_export_mnist_demo)
        self.assertIs(fixture_pkg.build_and_export_mnist_demo, fixture_train_export.build_and_export_mnist_demo)
        self.assertIs(fixture_generate, fixture_dataset.generate_mnist28_dataset)
        self.assertIs(fixture_load, fixture_dataset.load_idx_mnist)
        self.assertIs(fixture_pkg.generate_mnist28_dataset, fixture_dataset.generate_mnist28_dataset)
        self.assertIs(fixture_pkg.load_idx_mnist, fixture_dataset.load_idx_mnist)
        self.assertIs(fixture_train_export.generate_mnist28_dataset, fixture_dataset.generate_mnist28_dataset)
        self.assertIs(fixture_train_export.load_idx_mnist, fixture_dataset.load_idx_mnist)
        self.assertIs(fixture_train_export.get_build_dir, get_build_dir)
        self.assertEqual(
            set(fixture_pkg.__all__),
            {"generate_mnist28_dataset", "load_idx_mnist", "build_and_export_mnist_demo"},
        )
        self.assertNotIn("_train_cnn", fixture_pkg.__all__)
        self.assertFalse(hasattr(fixture_pkg, "_train_cnn"))
        self.assertFalse(hasattr(fixture_pkg, "main"))
        self.assertTrue(callable(fixture_train_export._train_cnn))
        self.assertIsNone(importlib.util.find_spec("litenpu.mnist_demo"))
        self.assertIsNone(importlib.util.find_spec("litenpu.mnist_dataset"))
        self.assertFalse(hasattr(model_builders, "build_and_export_mnist_demo"))
        self.assertFalse(hasattr(model_builders, "_mnist_demo"))
        self.assertIs(OnnxQDQGraphBuilder, model_builders.OnnxQDQGraphBuilder)
        self.assertIs(harness_models.OnnxQDQGraphBuilder, model_builders.OnnxQDQGraphBuilder)
        self.assertFalse(hasattr(harness_models, "build_and_export_mnist_demo"))
        self.assertIs(pack_flags_word, common_pack_flags_word)
        self.assertIs(pack_quant_word, common_pack_quant_word)

        self.assertEqual(derive_dtypes_for_features(HWFeature.CORE_BASE), (DType.INT8, DType.INT32))
        self.assertEqual(derive_dtypes_for_features(HWFeature.CNN), (DType.INT8, DType.UINT8, DType.INT32))
        self.assertEqual(
            derive_dtypes_for_features(HWFeature.FULL),
            (DType.INT8, DType.UINT8, DType.INT32, DType.INT4, DType.UINT4),
        )

    def setUp(self):
        base_tmp = get_build_dir("test_tmp")
        base_tmp.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(dir=str(base_tmp))
        self.out_dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_mlp_train_and_int8_qdq_export(self):
        report = build_and_export_mnist_demo(
            output_dir     = os.path.join(self.out_dir, "mlp"),
            arch           = "mlp",
            n_train        = 1200,
            n_test         = 250,
            epochs         = 7,
            calib_samples  = 80,
            golden_samples = 16,
            seed           = 7,
        )
        self.assertGreaterEqual(report["fp32_accuracy"], 0.94)
        self.assertGreaterEqual(report["int8_qdq_accuracy"], 0.93)
        self.assertLessEqual(abs(report["accuracy_drop"]), 0.03)
        self.assertGreaterEqual(report["top1_agreement"], 0.96)

        qdq_model = onnx.load(report["int8_qdq_onnx_path"])
        op_types = {n.op_type for n in qdq_model.graph.node}
        self.assertIn("QuantizeLinear", op_types)
        self.assertIn("DequantizeLinear", op_types)
        self.assertIn("Gemm", op_types)

        golden = np.load(report["golden_npz_path"])
        self.assertEqual(golden["inputs_fp32"].shape, (16, 1, 28, 28))
        self.assertEqual(golden["logits_qdq"].shape, (16, 10))

    def test_cnn_conv_bn_fusion_and_int8_qdq_export(self):
        report = build_and_export_mnist_demo(
            output_dir           = os.path.join(self.out_dir, "cnn"),
            arch                 = "cnn",
            n_train              = 1200,
            n_test               = 250,
            epochs               = 6,
            calib_samples        = 80,
            activation_symmetric = True,
            golden_samples       = 16,
            seed                 = 11,
        )
        self.assertGreaterEqual(report["fp32_accuracy"], 0.95)
        self.assertGreaterEqual(report["int8_qdq_accuracy"], 0.94)
        self.assertLessEqual(abs(report["accuracy_drop"]), 0.03)

        # Verify quant_pre_process fused BatchNormalization into Conv before quantization.
        prep_model = onnx.load(report["fp32_onnx_path"])
        prep_ops   = [n.op_type for n in prep_model.graph.node]
        self.assertNotIn("BatchNormalization", prep_ops)
        self.assertIn("Conv", prep_ops)
        self.assertIn("MaxPool", prep_ops)

        qdq_model = onnx.load(report["int8_qdq_onnx_path"])
        qdq_ops   = {n.op_type for n in qdq_model.graph.node}
        self.assertIn("Conv", qdq_ops)
        self.assertIn("QuantizeLinear", qdq_ops)
        self.assertIn("DequantizeLinear", qdq_ops)


if __name__ == "__main__":
    unittest.main()
