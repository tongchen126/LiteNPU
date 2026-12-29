#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Layout-normalization prepare/validate pass (Phase 4 + ADR-0026 L2.2a).

Phase 4 WP2 deliberately keeps canonical v6 layout math in ``compiler/layout_normalize.py``.
This explicit pipeline stage validates the target geometry / feature context against the
lowering IR, records deterministic preparation diagnostics, and provides ADR-0026
:class:`ActivationPlacementPlan` preparation/validation helpers for downstream v6 layout
normalization (``layout_normalize_full``).
"""

from __future__ import annotations

from typing import Iterable, Sequence

from litenpu.common import HWFeature, LayerFlags, OpType
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.geometry import geometry_for_hw
from litenpu.compiler.lowering_context import (
    LoweringContext,
    LoweringIR,
    PassDiagnosticRecord,
    make_pass_diagnostic,
)
from litenpu.compiler.passes.activation_placement import (
    ActivationPlacementError,
    ActivationPlacementPlan,
    ActivationPlacementPolicy,
    ActivationRole,
    plan_activation_placement,
    validate_external_io_view,
    validate_placement_plan,
    validate_staging_copy_spec,
)
from litenpu.compiler.passes.concat_slice import resolve_alias_root


_COPY2D_SINGLE_DESC_MAX_ROWS = 32768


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


def validate_activation_placement_for_ir(
    ir: LoweringIR,
    ctx: LoweringContext,
    placement: ActivationPlacementPlan,
) -> tuple[str, ...]:
    """Validate an :class:`ActivationPlacementPlan` against ``LoweringIR`` and ``LoweringContext``."""
    if not isinstance(ir, LoweringIR):
        raise TypeError(f"validate_activation_placement_for_ir expects LoweringIR, got {type(ir).__name__}.")
    if not isinstance(ctx, LoweringContext):
        raise TypeError(
            f"validate_activation_placement_for_ir expects LoweringContext, got {type(ctx).__name__}."
        )
    if not isinstance(placement, ActivationPlacementPlan):
        raise TypeError(
            f"validate_activation_placement_for_ir expects ActivationPlacementPlan, "
            f"got {type(placement).__name__}."
        )

    validate_placement_plan(placement)
    hw_config = ctx.hw_config
    if int(placement.total_onchip_bytes) > int(hw_config.onchip_arena_bytes):
        raise ActivationPlacementError(
            f"ActivationPlacementPlan total_onchip_bytes={placement.total_onchip_bytes} exceeds "
            f"target onchip_arena_bytes={hw_config.onchip_arena_bytes}.",
            code="ONCHIP_CAPACITY_EXCEEDED",
        )

    alias_dict = dict(ir.alias_parent)
    dma_bytes = max(1, int(hw_config.dma_bus_width) // 8)
    in_roots = {resolve_alias_root(alias_dict, n) for n in ir.input_names}
    out_roots = {resolve_alias_root(alias_dict, n) for n in ir.output_names}

    for rname in sorted(in_roots):
        dec = placement.root_decision(rname)
        if dec is not None:
            validate_external_io_view(
                name=rname,
                role=dec.role if dec.role == ActivationRole.STATE_INOUT else ActivationRole.GRAPH_INPUT,
                buffer_slot=dec.buffer_slot,
                space_id=dec.space_id,
                layout_kind=dec.layout_kind,
                tile_blocked=dec.is_tile_blocked,
                host_visible=dec.host_visible,
            )
    for rname in sorted(out_roots - in_roots):
        dec = placement.root_decision(rname)
        if dec is not None:
            validate_external_io_view(
                name=rname,
                role=dec.role if dec.role == ActivationRole.STATE_INOUT else ActivationRole.GRAPH_OUTPUT,
                buffer_slot=dec.buffer_slot,
                space_id=dec.space_id,
                layout_kind=dec.layout_kind,
                tile_blocked=dec.is_tile_blocked,
                host_visible=dec.host_visible,
            )
    for rname, dec in sorted(placement.roots.items()):
        if int(dec.layout_kind) == int(ps.LayoutKind.TILED_BLOCKED):
            raise ActivationPlacementError(
                f"Root '{rname}' uses forbidden LayoutKind.TILED_BLOCKED (2).",
                code="LAYOUT_KIND_TILED_BLOCKED_FORBIDDEN",
            )
    io_roots = in_roots | out_roots | set(placement.state_inout_roots)
    staged_roots = {str(spec.root_name) for spec in placement.staging_copies}
    for rname in sorted(placement.tile_blocked_roots):
        if rname in io_roots:
            raise ActivationPlacementError(
                f"External graph-IO or STATE_INOUT root '{rname}' cannot be tile-blocked.",
                code="EXTERNAL_IO_TILE_BLOCKED_FORBIDDEN",
            )
        if rname in staged_roots:
            raise ActivationPlacementError(
                f"Internal tile-blocked root '{rname}' must not emit extra COPY_2D staging descriptors.",
                code="SCATTER_COPY2D_FORBIDDEN",
            )
        tb_dec = placement.tile_blocked_decisions.get(rname)
        if (
            tb_dec is None
            or not tb_dec.eligible
            or int(tb_dec.extra_copy_descriptors) != 0
            or int(tb_dec.descriptor_layout_kind) == int(ps.LayoutKind.TILED_BLOCKED)
            or int(tb_dec.producer_layer_flag) != int(LayerFlags.TILE_BLOCKED_OUT)
            or int(tb_dec.consumer_layer_flag) != int(LayerFlags.TILE_BLOCKED_IN)
            or int(tb_dec.m_rows) <= 1
        ):
            raise ActivationPlacementError(
                f"Internal tile-blocked root '{rname}' violates RW-3.1 placement invariants.",
                code="INTERNAL_TILE_BLOCKED_INVALID",
            )
    for spec in placement.staging_copies:
        validate_staging_copy_spec(spec, dma_bytes=dma_bytes)
        if int(spec.num_rows) > _COPY2D_SINGLE_DESC_MAX_ROWS:
            raise ActivationPlacementError(
                f"Staging COPY_2D for '{spec.root_name}' num_rows={spec.num_rows} exceeds single "
                f"descriptor cap {_COPY2D_SINGLE_DESC_MAX_ROWS}.",
                code="SCATTER_COPY2D_FORBIDDEN",
            )
        if HWFeature.POINTWISE not in hw_config.features:
            raise ActivationPlacementError(
                f"Staging COPY_2D for '{spec.root_name}' requires HWFeature.POINTWISE.",
                code="MISSING_POINTWISE_FEATURE",
            )

    return (
        f"placement_onchip_bytes={placement.total_onchip_bytes}",
        f"placement_slot_count={placement.slot_count}",
        f"placement_staging_copies={len(placement.staging_copies)}",
        f"placement_tile_blocked_roots={len(placement.tile_blocked_roots)}",
    )


def prepare_activation_placement(
    ir: LoweringIR,
    ctx: LoweringContext,
    *,
    policy: ActivationPlacementPolicy | None = None,
    state_inout_roots: Iterable[str] = (),
    state_inout_pairs: Sequence[tuple[str, str]] = (),
) -> ActivationPlacementPlan:
    """Build and validate an :class:`ActivationPlacementPlan` from ``LoweringIR`` and ``LoweringContext``."""
    validate_layout_prepare(ir, ctx)
    pol = (
        ActivationPlacementPolicy(enable_tile_blocked_internal=bool(ctx.allow_tile_blocked))
        if policy is None
        else policy
    )
    placement = plan_activation_placement(
        list(ir.layers),
        ir.tensor_copy(),
        ir.input_names,
        ir.output_names,
        ctx.hw_config,
        alias_parent=dict(ir.alias_parent),
        strided_roots=set(ir.strided_roots),
        pad64_roots=set(ir.pad64_roots),
        tile_blocked_roots=set(ir.tile_blocked_roots) if ir.tile_blocked_roots else None,
        reshaped_roots=set(ir.reshaped_roots),
        state_inout_roots=state_inout_roots,
        state_inout_pairs=state_inout_pairs,
        policy=pol,
    )
    validate_activation_placement_for_ir(ir, ctx, placement)
    return placement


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


__all__ = [
    "apply",
    "prepare_activation_placement",
    "run",
    "validate_activation_placement_for_ir",
    "validate_layout_prepare",
]
