#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

import os
import tempfile
import unittest

import numpy as np
import onnx

from litenpu.bench.fixtures.mnist.train_export import build_and_export_mnist_demo
from litenpu.common import get_build_dir


class TestMnistOnnxDemo(unittest.TestCase):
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
