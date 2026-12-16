#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Retained emulator benchmark runner & JSON/Markdown reporter (`litenpu.bench.runners`)."""

from litenpu.bench.runners.reporter import (
    format_benchmark_markdown,
    write_benchmark_reports,
)
from litenpu.bench.runners.runner import (
    run_benchmark_suite,
)

__all__ = [
    "run_benchmark_suite",
    "format_benchmark_markdown",
    "write_benchmark_reports",
]
