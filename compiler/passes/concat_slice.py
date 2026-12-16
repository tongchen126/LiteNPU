#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Concat/slice & zero-copy alias pass: canonical reshape alias mapping and layout prep."""

from __future__ import annotations

from dataclasses import replace
from typing import Mapping

from litenpu.common import OpType
from litenpu.compiler.ir import LayerIR
from litenpu.compiler.lowering_context import (
    LoweringContext,
    LoweringIR,
    PassDiagnosticRecord,
    make_pass_diagnostic,
)


def resolve_alias_root(alias_parent: Mapping[str, str], tname: str) -> str:
    """Resolve a tensor name through zero-copy `FLATTEN_RESHAPE` aliases to its storage root."""
    while tname in alias_parent:
        tname = alias_parent[tname]
    return tname


def build_alias_map(layers: list[LayerIR]) -> tuple[dict[str, str], set[str]]:
    """Build zero-copy `FLATTEN_RESHAPE` parent map and set of roots with shape-changing views."""
    alias_parent: dict[str, str] = {}
    reshaped_roots: set[str]     = set()

    for ly in layers:
        if ly.op_type == OpType.FLATTEN_RESHAPE:
            r                     = resolve_alias_root(alias_parent, ly.inputs[0])
            alias_parent[ly.output] = r
            if (ly.in_h * ly.in_w) != (ly.out_h * ly.out_w) or ly.in_c != ly.out_c:
                reshaped_roots.add(r)

    return alias_parent, reshaped_roots


def apply(ir: LoweringIR, ctx: LoweringContext) -> tuple[LoweringIR, PassDiagnosticRecord]:
    """Resolve reshape/slice aliases and record concat/slice layout diagnostics."""
    if not isinstance(ir, LoweringIR):
        raise TypeError(f"concat_slice expects LoweringIR, got {type(ir).__name__}.")

    alias_parent, reshaped_roots = build_alias_map(list(ir.layers))
    concat_count = sum(1 for ly in ir.layers if ly.op_type == OpType.CONCAT)
    slice_count  = sum(1 for ly in ir.layers if ly.op_type == OpType.SLICE)
    alias_count  = sum(1 for ly in ir.layers if ly.op_type == OpType.FLATTEN_RESHAPE)

    new_ir = replace(
        ir,
        alias_parent   = alias_parent,
        reshaped_roots = frozenset(reshaped_roots),
    )
    diag = make_pass_diagnostic(
        "concat_slice",
        input_layers   = ir.layers,
        output_layers  = ir.layers,
        input_tensors  = ir.tensors,
        output_tensors = ir.tensors,
        notes          = (
            f"alias_links={alias_count}",
            f"reshaped_roots={len(reshaped_roots)}",
            f"concat_layers={concat_count}",
            f"slice_layers={slice_count}",
        ),
    )
    return new_ir, diag


run = apply


__all__ = ["apply", "build_alias_map", "resolve_alias_root", "run"]
