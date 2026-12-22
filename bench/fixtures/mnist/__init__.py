#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unit U0: Offline 28x28 MNIST-format digit dataset, trainer, and INT8 QDQ ONNX exporter."""

from litenpu.bench.fixtures.mnist.dataset import generate_mnist28_dataset, load_idx_mnist

__all__ = [
    "generate_mnist28_dataset",
    "load_idx_mnist",
    "build_and_export_mnist_demo",
]


def __getattr__(name: str):
    if name == "build_and_export_mnist_demo":
        from litenpu.bench.fixtures.mnist.train_export import build_and_export_mnist_demo

        return build_and_export_mnist_demo
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
