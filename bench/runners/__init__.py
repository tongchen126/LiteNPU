#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unified cross-backend benchmark runner & JSON/Markdown reporter (`litexnn.bench.runners`)."""

from litexnn.bench.runners.reporter import (
    format_benchmark_markdown,
    write_benchmark_reports,
)
from litexnn.bench.runners.runner import (
    BenchHostCSWRunner,
    run_benchmark_suite,
)

__all__ = [
    "BenchHostCSWRunner",
    "run_benchmark_suite",
    "format_benchmark_markdown",
    "write_benchmark_reports",
]
