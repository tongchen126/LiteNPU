#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Compatibility re-exports for the shared MNIST demo exporter (`litenpu.mnist_demo`)."""

import os
import sys

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)
_PARENT_DIR = os.path.dirname(_ROOT_DIR)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from litenpu.common import get_build_dir
from litenpu.mnist_dataset import generate_mnist28_dataset, load_idx_mnist
from litenpu.mnist_demo import (
    _AdamUpdater,
    _BatchNorm2d,
    _SampleCalibrationReader,
    _col2im_nchw,
    _cross_entropy_grad,
    _evaluate_onnx,
    _im2col_nchw,
    _maxpool2x2_backward,
    _maxpool2x2_forward,
    _train_cnn,
    _train_mlp,
    build_and_export_mnist_demo,
    main,
)

__all__ = [
    "build_and_export_mnist_demo",
    "main",
]

if __name__ == "__main__":
    main()
