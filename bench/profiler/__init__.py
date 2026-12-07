#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Modular `[SCHED]` log parser, cycle decomposition & Roofline analyzer subpackage (`litexnn.bench.profiler`)."""

from litexnn.bench.profiler.log_parser import (
    decompose_job_cycle_shares,
    parse_detailed_profile_log,
)
from litexnn.bench.profiler.roofline import (
    classify_post_opt_roofline,
    compute_analytical_roofline,
    compute_ddr_bandwidth_metrics,
    fit_linear_ktile_model,
    theoretical_tile_fsm_breakdown,
)
from litexnn.deploy.transport import (
    convert_xadc_raw_sample,
    read_xadc_telemetry,
)

__all__ = [
    "parse_detailed_profile_log",
    "decompose_job_cycle_shares",
    "theoretical_tile_fsm_breakdown",
    "fit_linear_ktile_model",
    "compute_ddr_bandwidth_metrics",
    "compute_analytical_roofline",
    "classify_post_opt_roofline",
    "convert_xadc_raw_sample",
    "read_xadc_telemetry",
]
