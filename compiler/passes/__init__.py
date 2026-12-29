#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Explicit lowering pass modules and deterministic pipeline runner (Phase 4)."""

from __future__ import annotations

from litenpu.compiler.lowering_context import (
    LoweringContext,
    LoweringIR,
    PassDiagnosticRecord,
    PassDiagnostics,
)
from litenpu.compiler.passes.activation_placement import (
    ActivationPlacementPlan,
    ActivationPlacementPolicy,
    plan_activation_placement,
)
from litenpu.compiler.passes.pipeline import (
    LOWERING_PASS_ORDER,
    PASS_ORDER,
    get_lowering_pipeline,
    get_pipeline,
    run_lowering_pipeline,
    run_pass,
    run_pipeline,
)

__all__ = [
    "ActivationPlacementPlan",
    "ActivationPlacementPolicy",
    "LOWERING_PASS_ORDER",
    "PASS_ORDER",
    "LoweringContext",
    "LoweringIR",
    "PassDiagnosticRecord",
    "PassDiagnostics",
    "get_lowering_pipeline",
    "get_pipeline",
    "plan_activation_placement",
    "run_lowering_pipeline",
    "run_pass",
    "run_pipeline",
]
