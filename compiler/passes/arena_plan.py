#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Arena planning pass: static liveness arena + on-chip scratchpad allocation (MF-11 / ADR-0026)."""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable, Sequence

from litenpu.common import HardwareConfig
from litenpu.compiler.ir import LayerIR, TensorIR
from litenpu.compiler.lowering_context import (
    ArenaAllocation,
    LoweringContext,
    LoweringIR,
    PassDiagnosticRecord,
    freeze_mapping,
    make_pass_diagnostic,
)
from litenpu.compiler.passes.activation_placement import (
    ActivationPlacementPlan,
    ActivationPlacementPolicy,
    classify_layer_hw_io,
    pack_liveness_pool,
    plan_activation_placement,
    span_bytes,
    tile_blocked_span_bytes,
)


def _legacy_arena_placement_policy(allow_tile_blocked: bool = True) -> ActivationPlacementPolicy:
    """Default backward-compatible arena policy (preserves pre-L2.2a standalone arena callers)."""
    return ActivationPlacementPolicy(
        enable_graph_io_staging=False,
        allow_m1_io_staging=False,
        enable_output_staging=False,
        enable_internal_onchip=True,
        enable_tile_blocked_internal=bool(allow_tile_blocked),
        allow_slot6_ddr_sibling=True,
    )


# Static Liveness Arena Allocator (MF-11: effective rows x true row stride) ------------------------

def plan_static_arena(
    layers: list[LayerIR],
    tensors: dict[str, TensorIR],
    input_name: str | list[str] | tuple[str, ...],
    output_name: str | list[str] | tuple[str, ...],
    hw_config: HardwareConfig,
    alias_parent: dict[str, str],
    strided_roots: set[str],
    pad64_roots: set[str] | None = None,
    tile_blocked_roots: set[str] | None = None,
    reshaped_roots: set[str] | None = None,
    *,
    state_inout_roots: Iterable[str] = (),
    state_inout_pairs: Sequence[tuple[str, str]] = (),
    placement_policy: ActivationPlacementPolicy | None = None,
) -> tuple[dict[str, ArenaAllocation], int, int, int, int]:
    """Compute non-overlapping 64B-aligned static offsets across DDR Arena + On-Chip Scratchpad.

    Delegates placement, capacity accounting, and ADR-0026 invariants to
    :func:`litenpu.compiler.passes.activation_placement.plan_activation_placement`.
    When ``placement_policy`` is ``None``, preserves legacy internal-only ONCHIP behavior
    so existing pre-L2.2a callers remain 100% backward-compatible.
    """
    tb_set = set() if tile_blocked_roots is None else set(tile_blocked_roots)
    pol = (
        _legacy_arena_placement_policy(allow_tile_blocked=bool(tb_set))
        if placement_policy is None
        else placement_policy
    )
    plan = plan_activation_placement(
        layers,
        tensors,
        input_name,
        output_name,
        hw_config,
        alias_parent       = alias_parent,
        strided_roots      = strided_roots,
        pad64_roots        = pad64_roots,
        tile_blocked_roots = tb_set,
        reshaped_roots     = reshaped_roots,
        state_inout_roots  = state_inout_roots,
        state_inout_pairs  = state_inout_pairs,
        policy             = pol,
    )
    return plan.to_arena_tuple()


def plan_activation_placement_from_ir(
    ir: LoweringIR,
    ctx: LoweringContext,
    *,
    policy: ActivationPlacementPolicy | None = None,
    state_inout_roots: Iterable[str] = (),
    state_inout_pairs: Sequence[tuple[str, str]] = (),
) -> ActivationPlacementPlan:
    """Build an :class:`ActivationPlacementPlan` directly from ``LoweringIR`` and ``LoweringContext``."""
    if not isinstance(ir, LoweringIR):
        raise TypeError(f"plan_activation_placement_from_ir expects LoweringIR, got {type(ir).__name__}.")
    if not isinstance(ctx, LoweringContext):
        raise TypeError(
            f"plan_activation_placement_from_ir expects LoweringContext, got {type(ctx).__name__}."
        )
    pol = (
        ActivationPlacementPolicy(enable_tile_blocked_internal=bool(ctx.allow_tile_blocked))
        if policy is None
        else policy
    )
    return plan_activation_placement(
        list(ir.layers),
        ir.tensor_copy(),
        ir.input_names,
        ir.output_names,
        ctx.hw_config,
        alias_parent       = dict(ir.alias_parent),
        strided_roots      = set(ir.strided_roots),
        pad64_roots        = set(ir.pad64_roots),
        tile_blocked_roots = set(ir.tile_blocked_roots),
        reshaped_roots     = set(ir.reshaped_roots),
        state_inout_roots  = state_inout_roots,
        state_inout_pairs  = state_inout_pairs,
        policy             = pol,
    )


def apply(ir: LoweringIR, ctx: LoweringContext) -> tuple[LoweringIR, PassDiagnosticRecord]:
    """Plan DDR arena / on-chip scratchpad layouts with effective-row spacing (MF-11)."""
    if not isinstance(ir, LoweringIR):
        raise TypeError(f"arena_plan expects LoweringIR, got {type(ir).__name__}.")

    # Fold provably zero-work identity reshape views (same dense contiguous arena root,
    # non-IO activation tensors) into adjacent hardware descriptors before arena planning.
    # Real layout compaction/cross-slot reshapes remain explicit layout steps.
    from litenpu.compiler.layout_normalize import foldable_identity_reshape_layers

    layers_in    = list(ir.layers)
    tensors      = ir.tensor_copy()
    alias_parent = dict(ir.alias_parent)
    if getattr(ctx, "fold_identity_layout", True):
        folded_idx = foldable_identity_reshape_layers(
            layers_in,
            tensors,
            input_names        = ir.input_names,
            output_names       = ir.output_names,
            alias_parent       = alias_parent,
            strided_roots      = set(ir.strided_roots),
            pad64_roots        = set(ir.pad64_roots),
            tile_blocked_roots = set(ir.tile_blocked_roots),
            hw_config          = ctx.hw_config,
        )
    else:
        folded_idx = ()
    if folded_idx:
        folded_set = set(folded_idx)
        layers = [ly for i, ly in enumerate(layers_in) if i not in folded_set]
        old_src = tuple(int(x) for x in ir.layer_source_op_indices)
        if len(old_src) == len(layers_in):
            layer_source_op_indices = tuple(
                old_src[i] for i in range(len(layers_in)) if i not in folded_set
            )
        else:
            layer_source_op_indices = tuple(
                int(getattr(ly, "source_op_index", 0xFFFF)) for ly in layers
            )
        ir = replace(
            ir,
            layers                  = tuple(layers),
            layer_source_op_indices = layer_source_op_indices,
        )
        folded_names = tuple(str(layers_in[i].name) for i in folded_idx)
    else:
        layers = layers_in
        folded_names = ()
    arena_plan, arena_bytes, scratch_offset, scratch_bytes, onchip_bytes_used = plan_static_arena(
        layers, tensors, ir.input_names, ir.output_names, ctx.hw_config,
        alias_parent, set(ir.strided_roots),
        pad64_roots        = set(ir.pad64_roots),
        tile_blocked_roots = set(ir.tile_blocked_roots),
        reshaped_roots     = set(ir.reshaped_roots),
    )
    new_ir = replace(
        ir,
        arena_plan        = freeze_mapping(arena_plan),
        arena_bytes       = int(arena_bytes),
        scratch_offset    = int(scratch_offset),
        scratch_bytes     = int(scratch_bytes),
        onchip_bytes_used = int(onchip_bytes_used),
    )
    diag = make_pass_diagnostic(
        "arena_plan",
        input_layers   = layers_in,
        output_layers  = ir.layers,
        input_tensors  = ir.tensors,
        output_tensors = ir.tensors,
        notes          = (
            f"arena_bytes={arena_bytes}",
            f"scratch_bytes={scratch_bytes}",
            f"onchip_bytes_used={onchip_bytes_used}",
            f"arena_roots={len(arena_plan)}",
            f"folded_identity_layout_layers={len(folded_names)}",
        ),
        metadata       = (
            ("arena_bytes", str(arena_bytes)),
            ("scratch_offset", str(scratch_offset)),
            ("scratch_bytes", str(scratch_bytes)),
            ("onchip_bytes_used", str(onchip_bytes_used)),
            ("folded_identity_layers", ",".join(folded_names)),
        ),
    )
    return new_ir, diag


run = apply


__all__ = [
    "ActivationPlacementPlan",
    "ActivationPlacementPolicy",
    "apply",
    "classify_layer_hw_io",
    "pack_liveness_pool",
    "plan_activation_placement",
    "plan_activation_placement_from_ir",
    "plan_static_arena",
    "run",
    "span_bytes",
    "tile_blocked_span_bytes",
]
