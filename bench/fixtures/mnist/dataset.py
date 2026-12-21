#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Compatibility re-exports for the shared MNIST dataset generator (`litenpu.mnist_dataset`)."""

import os
import sys

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)
_PARENT_DIR = os.path.dirname(_ROOT_DIR)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from litenpu.mnist_dataset import (
    _DIGIT_POLYLINES,
    _GRID_X,
    _GRID_Y,
    _read_idx_file,
    _render_digit,
    generate_mnist28_dataset,
    load_idx_mnist,
)

__all__ = [
    "generate_mnist28_dataset",
    "load_idx_mnist",
]
