#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ONNX Runtime + ``liblitenpu_ort.so`` inference demos for LiteNPU.

This package contains the shared session/partitioning helpers
(:mod:`litenpu.software.inference.onnx.session`), the vision demo
pipeline (:mod:`litenpu.software.inference.onnx.runner`), and the
direct entry-point scripts (``run_classification.py``, ``run_detection.py``
and ``run_segmentation.py``).
"""

__all__ = ["session", "runner"]
