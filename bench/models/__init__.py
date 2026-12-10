#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Multi-level real model & real dataset suite (`litenpu.bench.models`, Levels 1–3)."""

from litenpu.bench.models.datasets import (
    DEFAULT_BENCH_CACHE_DIR,
    VISION16_CLASS_NAMES,
    load_or_build_mnist_dataset,
    load_or_build_sequence_dataset,
    load_or_build_vision16_dataset,
    resolve_cache_dir,
)
from litenpu.bench.models.trainers import compute_accuracy_metrics
from litenpu.bench.models.zoo import (
    MODEL_ZOO_CATALOG,
    RealModelArtifact,
    build_or_load_real_model,
    compile_real_model_for_hw,
    list_zoo_models,
)

__all__ = [
    "DEFAULT_BENCH_CACHE_DIR",
    "VISION16_CLASS_NAMES",
    "MODEL_ZOO_CATALOG",
    "RealModelArtifact",
    "resolve_cache_dir",
    "load_or_build_mnist_dataset",
    "load_or_build_vision16_dataset",
    "load_or_build_sequence_dataset",
    "compute_accuracy_metrics",
    "list_zoo_models",
    "build_or_load_real_model",
    "compile_real_model_for_hw",
]
