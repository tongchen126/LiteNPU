#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Fallback diagnostics pass: per-layer HW/CPU classification, prepass and fallback reason counts."""

from __future__ import annotations

from litenpu.common import HWFeature, LayerFlags, OpType
from litenpu.compiler import capabilities as capabilities
from litenpu.compiler.lowering_context import (
    LoweringContext,
    PassDiagnosticRecord,
    count_layer_ops,
    make_pass_diagnostic,
)


_GLUE_CPU_OPS = frozenset({
    OpType.FLATTEN_RESHAPE,
    OpType.NOP,
})


def classify_program_fallbacks(program: object, ctx: LoweringContext) -> PassDiagnosticRecord:
    """Return deterministic fallback/execution diagnostic record for an emitted program."""
    descs = tuple(getattr(program, "layer_descs", ()) or ())
    names = tuple(getattr(program, "layer_names", ()) or ())
    eff_layers = tuple(getattr(program, "effective_layers", ()) or ())

    feature_mask = int(ctx.feature_mask)
    reason_counts: dict[str, int] = {}
    fallback_count = 0
    hw_count = 0
    im2col_layers = 0
    notes: list[str] = []

    def _add(reason: str, count: int = 1) -> None:
        reason_counts[reason] = reason_counts.get(reason, 0) + int(count)

    for idx, desc in enumerate(descs):
        flags = int(getattr(desc, "flags", 0))
        op_code = int(getattr(desc, "op_type", 0))
        try:
            op = OpType(op_code)
        except ValueError:
            op = None
        name = str(names[idx]) if idx < len(names) else f"layer_{idx}"
        is_hw = bool(flags & int(LayerFlags.HW_ACCELERATED))
        has_im2col = bool(flags & int(LayerFlags.IM2COL_NEEDED))

        if is_hw:
            hw_count += 1
            if has_im2col:
                im2col_layers += 1
                _add("hw_with_im2col_prepass")
            else:
                _add("hw_accelerated")
            continue

        if op in _GLUE_CPU_OPS:
            _add("glue_cpu_op")
            continue

        fallback_count += 1
        reason = "unsupported_or_cpu_only_op"
        ly = eff_layers[idx] if idx < len(eff_layers) else None
        if ly is not None:
            try:
                req = capabilities.required_features_for_layer(ly)
            except (TypeError, ValueError):
                req = None
            if req is not None:
                missing = int(req) & ~feature_mask
                if missing:
                    reason = "missing_hw_feature:" + HWFeature.format_expr(HWFeature(missing))
                else:
                    reason = "hw_predicate_fallback"
        _add(reason)
        op_name = op.name if op is not None else str(op_code)
        notes.append(f"fallback:{name}:{op_name}:{reason}")

    return make_pass_diagnostic(
        "fallback_diagnostics",
        input_layers   = descs,
        output_layers  = descs,
        op_counts      = count_layer_ops(descs),
        fallback_count = fallback_count,
        reason_counts  = tuple(reason_counts.items()),
        notes          = tuple(notes) + (
            f"hw_layers={hw_count}",
            f"im2col_prepass_layers={im2col_layers}",
        ),
        metadata       = (
            ("features", ctx.hw_config.features_expr),
            ("hw_layers", str(hw_count)),
            ("im2col_prepass_layers", str(im2col_layers)),
        ),
    )


def apply(program: object, ctx: LoweringContext) -> tuple[object, PassDiagnosticRecord]:
    """Run fallback diagnostics on the emitted program and return it unchanged with diagnostics."""
    return program, classify_program_fallbacks(program, ctx)


run = apply


__all__ = ["apply", "classify_program_fallbacks", "run"]
