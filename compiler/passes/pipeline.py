#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Explicit deterministic lowering pass pipeline runner (no module-level mutable state)."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from litenpu.compiler.lowering_context import (
    LoweringContext,
    PassDiagnosticRecord,
    PassDiagnostics,
    PassOutcome,
    PassStage,
    normalize_pass_outcome,
)
from litenpu.compiler.passes import (
    arena_plan,
    concat_slice,
    entry_binding,
    fallback_diagnostics,
    layout_normalize,
    pad_elimination,
    program_emit,
    transpose,
    weight_plan,
)


# Deterministic pipeline order. `program_emit` transitions `LoweringIR -> LoweredProgram`;
# `fallback_diagnostics` consumes the emitted program to classify fallback/prepass layers.
LOWERING_PASS_ORDER: tuple[str, ...] = (
    "entry_binding",
    "layout_normalize",
    "pad_elimination",
    "concat_slice",
    "transpose",
    "weight_plan",
    "arena_plan",
    "program_emit",
    "fallback_diagnostics",
)
PASS_ORDER = LOWERING_PASS_ORDER


def get_lowering_pipeline() -> tuple[PassStage, ...]:
    """Return the canonical ordered immutable pass-stage tuple."""
    modules = {
        "entry_binding":       entry_binding,
        "layout_normalize":    layout_normalize,
        "pad_elimination":     pad_elimination,
        "concat_slice":        concat_slice,
        "transpose":           transpose,
        "weight_plan":         weight_plan,
        "arena_plan":          arena_plan,
        "program_emit":        program_emit,
        "fallback_diagnostics": fallback_diagnostics,
    }
    return tuple(
        PassStage(name=name, apply=modules[name].apply)
        for name in LOWERING_PASS_ORDER
    )


def run_pass(
    pass_fn: Any,
    ir: Any,
    ctx: LoweringContext,
) -> tuple[Any, PassDiagnosticRecord, LoweringContext]:
    """Run one `(ir, ctx) -> (ir, diag[, ctx])` pass and record its diagnostic immutably."""
    outcome: PassOutcome | Any = pass_fn(ir, ctx)
    new_ir, diag, raw_ctx = normalize_pass_outcome(outcome, ctx)
    new_ctx = raw_ctx.with_diagnostic(diag)
    return new_ir, diag, new_ctx


def run_pipeline(
    stages: Sequence[PassStage] | Iterable[PassStage],
    ir: Any,
    ctx: LoweringContext,
) -> tuple[Any, PassDiagnostics, LoweringContext]:
    """Execute `stages` in order, accumulating immutable `PassDiagnostics` in the context."""
    cur_ir = ir
    cur_ctx = ctx
    if not isinstance(cur_ctx, LoweringContext):
        raise TypeError(f"run_pipeline expects LoweringContext, got {type(cur_ctx).__name__}.")
    for stage in tuple(stages):
        if not isinstance(stage, PassStage):
            raise TypeError(f"Expected PassStage, got {type(stage).__name__}.")
        cur_ir, _diag, cur_ctx = run_pass(stage.apply, cur_ir, cur_ctx)
    return cur_ir, cur_ctx.diagnostics, cur_ctx


def run_lowering_pipeline(
    graph_ir: Any,
    ctx: LoweringContext,
) -> tuple[Any, PassDiagnostics, LoweringContext]:
    """Run the canonical lowering pipeline from `GraphIR` to emitted program."""
    return run_pipeline(get_lowering_pipeline(), graph_ir, ctx)


get_pipeline = get_lowering_pipeline


__all__ = [
    "LOWERING_PASS_ORDER",
    "PASS_ORDER",
    "get_lowering_pipeline",
    "get_pipeline",
    "run_lowering_pipeline",
    "run_pass",
    "run_pipeline",
]
