#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Feature-compatibility matrix verification suite (`test.model_matrix`).

Public entry points::

    from test.model_matrix import get_matrix_catalog, select_matrix_models
    from test.model_matrix import estimate_throughput, run_matrix_verification
"""

from test.model_matrix.builders import MODEL_BUILDERS
from test.model_matrix.catalog import (
    MatrixModel,
    get_matrix_catalog,
    select_matrix_models,
)
from test.model_matrix.fps import (
    DEFAULT_CLOCK_HZ,
    DEFAULT_LANES_N,
    DEFAULT_SIMD_K,
    ThroughputEstimate,
    estimate_decode_tokens_per_second,
    estimate_throughput,
    format_throughput,
    throughput_table,
)
from test.model_matrix.verify import (
    MatrixResult,
    run_matrix_verification,
)

__all__ = [
    "DEFAULT_CLOCK_HZ",
    "DEFAULT_LANES_N",
    "DEFAULT_SIMD_K",
    "MODEL_BUILDERS",
    "MatrixModel",
    "MatrixResult",
    "ThroughputEstimate",
    "estimate_decode_tokens_per_second",
    "estimate_throughput",
    "format_throughput",
    "get_matrix_catalog",
    "run_matrix_verification",
    "select_matrix_models",
    "throughput_table",
]
