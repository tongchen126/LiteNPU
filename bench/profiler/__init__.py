#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Cycle-share decomposition, Roofline analytics & XADC telemetry helpers (`litenpu.bench.profiler`)."""

from litenpu.bench.profiler.log_parser import (
    decompose_job_cycle_shares,
)
from litenpu.bench.profiler.roofline import (
    classify_post_opt_roofline,
    compute_analytical_roofline,
    compute_ddr_bandwidth_metrics,
    fit_linear_ktile_model,
    theoretical_tile_fsm_breakdown,
)
from litenpu.deploy.transport import (
    convert_xadc_raw_sample,
)

__all__ = [
    "decompose_job_cycle_shares",
    "theoretical_tile_fsm_breakdown",
    "fit_linear_ktile_model",
    "compute_ddr_bandwidth_metrics",
    "compute_analytical_roofline",
    "classify_post_opt_roofline",
    "convert_xadc_raw_sample",
]
