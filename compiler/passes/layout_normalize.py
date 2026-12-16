#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Layout-normalization prepare/validate pass.

Phase 4 WP2 deliberately does not implement canonical v6 layout math here (WP3 owns
`compiler/layout_normalize.py`). This explicit pipeline stage validates the target geometry /
feature context against the lowering IR and records deterministic preparation diagnostics so the
later passes consume a validated snapshot.
"""

from __future__ import annotations

from litenpu.common import HWFeature, OpType
from litenpu.compiler.lowering_context import (
    LoweringContext,
    LoweringIR,
    PassDiagnosticRecord,
    make_pass_diagnostic,
)
from litenpu.compiler.geometry import geometry_for_hw


def validate_layout_prepare(ir: LoweringIR, ctx: LoweringContext) -> tuple[int, tuple[str, ...]]:
    """Validate geometry/context consistency; return `(missing_tensor_refs, notes)`."""
    if not isinstance(ir, LoweringIR):
        raise TypeError(f"layout_normalize expects LoweringIR, got {type(ir).__name__}.")
    if not isinstance(ctx, LoweringContext):
        raise TypeError(f"layout_normalize expects LoweringContext, got {type(ctx).__name__}.")

    geo = geometry_for_hw(ctx.hw_config)
    if (
        geo.tile_m != ctx.geometry.tile_m or
        geo.tile_n != ctx.geometry.tile_n or
        geo.tile_k != ctx.geometry.tile_k or
        geo.simd_k != ctx.geometry.simd_k or
        geo.lanes_n != ctx.geometry.lanes_n or
        geo.dma_bus_width != ctx.geometry.dma_bus_width
    ):
        raise ValueError("LoweringContext geometry does not match hw_config geometry.")
    if int(HWFeature.parse(ctx.hw_config.feature_mask)) != int(ctx.feature_mask):
        raise ValueError("LoweringContext feature_mask does not match hw_config.features.")

    missing = 0
    for ly in ir.layers:
        try:
            OpType(int(ly.op_type))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Layer '{ly.name}' has invalid op_type={ly.op_type!r}.") from exc
        for tname in ly.inputs:
            if tname not in ir.tensors:
                missing += 1
        if ly.output not in ir.tensors:
            missing += 1

    notes = (
        "layout_prepare=validated",
        f"missing_tensor_refs={missing}",
        "v6_layout_normalize=deferred_to_WP3",
    )
    return missing, notes


def apply(ir: LoweringIR, ctx: LoweringContext) -> tuple[LoweringIR, PassDiagnosticRecord]:
    """Validate/prepare lowering IR layout context without owning v6 layout normalization."""
    _missing, notes = validate_layout_prepare(ir, ctx)
    diag = make_pass_diagnostic(
        "layout_normalize",
        input_layers   = ir.layers,
        output_layers  = ir.layers,
        input_tensors  = ir.tensors,
        output_tensors = ir.tensors,
        notes          = notes,
        metadata       = (
            ("features", ctx.hw_config.features_expr),
            ("tile_m", str(ctx.tile_m)),
            ("tile_n", str(ctx.tile_n)),
            ("tile_k", str(ctx.tile_k)),
        ),
    )
    return ir, diag


run = apply


__all__ = ["apply", "run", "validate_layout_prepare"]
