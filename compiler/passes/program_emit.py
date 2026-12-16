#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Program emission pass: build `LoweredProgram` descriptors/blobs from planned `LoweringIR`."""

from __future__ import annotations

from litenpu.compiler.lowering_context import (
    LoweringContext,
    LoweringIR,
    PassDiagnosticRecord,
    count_layer_ops,
    make_pass_diagnostic,
)


def apply(ir: LoweringIR, ctx: LoweringContext) -> tuple[object, PassDiagnosticRecord]:
    """Emit packed blobs, `LayerDesc`s, IO bindings, and metadata from the planned lowering IR."""
    # Local import avoids a module-import cycle: `lowering` imports the pipeline runner.
    from litenpu.compiler.lowering import emit_lowered_program

    program = emit_lowered_program(ir, ctx)
    diag = make_pass_diagnostic(
        "program_emit",
        input_layers   = ir.layers,
        output_layers  = program.layer_descs,
        input_tensors  = ir.tensors,
        op_counts      = count_layer_ops(program.layer_descs),
        notes          = (
            f"layer_descs={len(program.layer_descs)}",
            f"weights_bytes={len(program.weights_blob)}",
            f"epilogue_bytes={len(program.epilogue_blob)}",
            f"io_bindings={len(program.io_bindings)}",
        ),
        metadata       = (
            ("required_features", str(int(program.required_features))),
        ),
    )
    return program, diag


run = apply


__all__ = ["apply", "run"]
