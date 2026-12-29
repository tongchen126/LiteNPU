#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 4 full v6 ``ExecutionPlan`` and package builder.

Turns a canonical ``GraphIR`` + ``LoweredProgram`` into an immutable validated
v6 ``ExecutionPlan`` and a deterministic byte-exact single-plan v6 package
(``parse_v6_package`` validated):

* runs ``layout_normalize_full`` (WP3A) to freeze tensors/quant/spans/buffers,
  LCP2 ``CONSTANTS`` (weights/epilogue/params/aux/OpRecord/IO records), one
  ``NormalizedStep`` per lowered layer (closed step kind/engine/payload);
* emits real 64-byte address-free ``HWTileDesc`` templates + width-32
  ``BASE_PLUS_OFFSET`` relocations for every ``COMPUTE_HW`` step through
  ``compiler.plan_emitter`` (whose field/loop formulas mirror
  ``driver/common/litenpu_cmd_builder.c`` / ``litenpu_runner.c``), referencing
  lowering hardware-packed weights/epilogue blobs;
* derives ``waits_on`` from access-interval RAW/WAR/WAW hazard analysis with
  ``STEP_FLAG_EXPLICIT_DEPS`` on every step, plus deterministic dependency /
  conflict / eliminated-false-dependency / access / tile statistics (static
  diagnostics only; ``overlap_potential_ratio`` is never a hard gate);
* freezes active ``COMPUTE_HW`` ``tile_loop`` metadata (``TILE`` lag 0 stage,
  ``pipe_depth=0``, ``tile_count == template_size / 64``), explicit target
  ``hw_geometry`` fingerprint, ``required_features``, IO counts, arena/onchip/
  workspace sizes, and recomputes ``tile_count_total`` from emitted templates;
* validates the in-memory plan via ``plan_schema.validate_plan`` and produces
  deterministic serialization (identical bytes across repeated builds).

Public entry points:
  * ``compile_onnx_to_v6_package(onnx_path_or_model, hw_config=..., ...)``
  * ``build_v6_package_from_onnx(...)``
  * ``build_v6_plan_from_compiled(compiled, ...)``
  * ``build_v6_plan_from_graph_ir(graph_ir, lowered, ...)``
  * ``serialize_v6_plan(built, ...)``
  * ``compute_plan_stats(parsed, ...)`` / ``PlanStats``
  * ``plan_budget_bytes(obj)`` / ``plan_budget_breakdown(obj)``
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import os
from typing import Any, Mapping, Sequence

from litenpu.common import (
    AddrSpaceID,
    HWFeature,
    HardwareConfig,
    LayerFlags,
    OpType,
)
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.frontend_onnx import extract_onnx_qdq_graph
from litenpu.compiler.ir import GraphIR
from litenpu.compiler.layout_normalize import (
    BUFFER_ROLES,
    BUFFER_SLOT_ARENA,
    BUFFER_SLOT_ARENA_DDR,
    BUFFER_SLOT_COUNT,
    BUFFER_SPACE_IDS,
    LayoutNormalizeError,
    NormalizedPlan,
    NormalizedStep,
    buffer_slot_space_id,
    layout_normalize_full,
)
from litenpu.compiler.lowering import LoweredProgram, lower_graph_ir
from litenpu.compiler.passes.activation_placement import (
    ActivationPlacementPlan,
    ActivationPlacementPolicy,
)
from litenpu.compiler.plan_emitter import (
    DEFAULT_MAX_K_CHUNK,
    EmittedStepTemplates,
    PlanEmitterError,
    emit_step_templates,
    validate_normalized_plan_for_emission,
)


# Plan Statistics & Result Containers --------------------------------------------------------------

@dataclass(frozen=True)
class PlanStats:
    """Structural metrics for a serialized v6 plan/package."""

    plan_bytes: int
    exec_plan_bytes: int
    tensor_count: int
    step_count: int
    buffer_count: int
    template_count: int
    reloc_count: int
    name_count: int
    waits_count: int
    access_count: int
    stage_count: int
    tile_count_total: int
    pipe_depth: int
    template_bytes: int
    constant_bytes: int
    reloc_bytes: int
    tensor_section_bytes: int
    step_section_bytes: int
    buffer_section_bytes: int
    names_section_bytes: int
    dependency_edges: int
    total_step_pairs: int
    overlappable_step_pairs: int
    overlap_potential_ratio: float
    explicit_dep_steps: int
    empty_wait_steps: int
    tile_loop_steps: int
    template_step_count: int = 0
    dependency_closure_edges: int = 0
    direct_hazard_pairs: int = 0
    eliminated_false_dependency_pairs: int = 0
    active_step_count: int = 0
    non_hw_step_count: int = 0

    @property
    def package_bytes(self) -> int:
        return int(self.plan_bytes)

    @property
    def tile_count(self) -> int:
        return int(self.tile_count_total)

    @property
    def tile_template_count(self) -> int:
        return int(self.template_bytes // pp.TILE_TEMPLATE_BYTES)

    @property
    def overlap_ratio(self) -> float:
        """Deprecated alias for static diagnostic ``overlap_potential_ratio``."""
        return float(self.overlap_potential_ratio)

    @property
    def eliminated_false_dependencies(self) -> int:
        return int(self.eliminated_false_dependency_pairs)

    @property
    def eliminated_false_deps(self) -> int:
        return int(self.eliminated_false_dependency_pairs)

    @property
    def eliminated_false_dependency_count(self) -> int:
        return int(self.eliminated_false_dependency_pairs)

    @property
    def dependency_edge_count(self) -> int:
        return int(self.dependency_edges)

    @property
    def static_overlappable_pair_count(self) -> int:
        return int(self.overlappable_step_pairs)

    @property
    def static_overlappable_pairs(self) -> int:
        return int(self.overlappable_step_pairs)

    @property
    def wait_derivation_stats(self) -> dict[str, Any]:
        return {
            "dependency_edges": int(self.dependency_edges),
            "dependency_closure_edges": int(self.dependency_closure_edges),
            "total_step_pairs": int(self.total_step_pairs),
            "static_overlappable_pairs": int(self.overlappable_step_pairs),
            "overlappable_step_pairs": int(self.overlappable_step_pairs),
            "overlap_potential_ratio": float(self.overlap_potential_ratio),
            "overlap_ratio": float(self.overlap_potential_ratio),  # backward-compatible alias
            "direct_hazard_pairs": int(self.direct_hazard_pairs),
            "eliminated_false_dependency_pairs": int(self.eliminated_false_dependency_pairs),
            "eliminated_false_deps": int(self.eliminated_false_dependency_pairs),
            "access_count": int(self.access_count),
            "tile_count_total": int(self.tile_count_total),
            "template_count": int(self.template_count),
            "reloc_count": int(self.reloc_count),
            "explicit_dep_steps": int(self.explicit_dep_steps),
            "empty_wait_steps": int(self.empty_wait_steps),
            "note": "static plan-structure diagnostic only; not measured hardware overlap",
        }

    @property
    def overlap_stats(self) -> dict[str, Any]:
        out = {
            "dependency_edges": int(self.dependency_edges),
            "dependency_closure_edges": int(self.dependency_closure_edges),
            "total_step_pairs": int(self.total_step_pairs),
            "overlappable_step_pairs": int(self.overlappable_step_pairs),
            "static_overlappable_pairs": int(self.overlappable_step_pairs),
            "overlap_potential_ratio": float(self.overlap_potential_ratio),
            "overlap_ratio": float(self.overlap_potential_ratio),  # backward-compatible alias
            "direct_hazard_pairs": int(self.direct_hazard_pairs),
            "eliminated_false_dependency_pairs": int(self.eliminated_false_dependency_pairs),
            "eliminated_false_deps": int(self.eliminated_false_dependency_pairs),
            "explicit_dep_steps": int(self.explicit_dep_steps),
            "empty_wait_steps": int(self.empty_wait_steps),
            "access_count": int(self.access_count),
            "tile_count_total": int(self.tile_count_total),
            "template_count": int(self.template_count),
            "reloc_count": int(self.reloc_count),
        }
        return out

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["package_bytes"] = int(self.plan_bytes)
        out["tile_count"] = int(self.tile_count_total)
        out["tile_template_count"] = int(self.tile_template_count)
        out["overlap_ratio"] = float(self.overlap_potential_ratio)  # backward-compatible alias
        out["overlap_stats"] = self.overlap_stats
        out["wait_derivation_stats"] = self.wait_derivation_stats
        return out


@dataclass(frozen=True)
class BuiltV6Plan:
    """In-memory validated v6 plan built from a GraphIR/lowered full program."""

    plan: ps.Plan
    normalized_layout: NormalizedPlan
    graph_ir: GraphIR
    lowered: LoweredProgram
    hw_config: HardwareConfig
    hw_geometry: ps.HwGeometry
    required_features: int
    template_fallback_steps: tuple[int, ...] = ()

    @property
    def normalized_plan(self) -> NormalizedPlan:
        return self.normalized_layout


@dataclass(frozen=True)
class V6CompileResult:
    """End-to-end v6 compile result carrying package bytes, parsed plan, and metadata."""

    pkg_bytes: bytes
    plan: ps.Plan
    parsed: ps.ParsedPackage
    hw_config: HardwareConfig
    hw_geometry: ps.HwGeometry
    stats: PlanStats
    metadata: dict[str, Any]
    graph_ir: GraphIR
    lowered: LoweredProgram
    normalized_layout: NormalizedPlan
    source_path: str | None = None
    pkg_path: str | None = None

    @property
    def normalized_plan(self) -> NormalizedPlan:
        return self.normalized_layout

    @property
    def required_features(self) -> int:
        return int(self.parsed.required_features)

    @property
    def plan_bytes(self) -> int:
        return int(len(self.pkg_bytes))

    @property
    def package_bytes(self) -> int:
        return int(len(self.pkg_bytes))


# Internal Wait-Derivation Statistics Helpers ------------------------------------------------------

def _access_bounds(access: ps.Access) -> tuple[int, int]:
    start = int(access.byte_offset)
    return start, start + int(access.byte_len)


def _access_conflict(a: ps.Access, b: ps.Access) -> tuple[int, int] | None:
    if int(a.buffer_slot) != int(b.buffer_slot):
        return None
    a_write = int(a.mode) in (int(ps.AccessMode.WRITE), int(ps.AccessMode.RW))
    b_write = int(b.mode) in (int(ps.AccessMode.WRITE), int(ps.AccessMode.RW))
    if not (a_write or b_write):
        return None
    a0, a1 = _access_bounds(a)
    b0, b1 = _access_bounds(b)
    lo = max(a0, b0)
    hi = min(a1, b1)
    if lo < hi:
        return lo, hi
    return None


def _coarse_slot_hazard(a: ps.Access, b: ps.Access) -> bool:
    if int(a.buffer_slot) != int(b.buffer_slot):
        return False
    a_write = int(a.mode) in (int(ps.AccessMode.WRITE), int(ps.AccessMode.RW))
    b_write = int(b.mode) in (int(ps.AccessMode.WRITE), int(ps.AccessMode.RW))
    return bool(a_write or b_write)


def compute_wait_derivation_stats(steps: Sequence[Any]) -> dict[str, int]:
    """Deterministic dependency/conflict/overlap statistics for a step sequence.

    Returns counts only (no derived ratios in diagnostics policy); callers may
    compute ``overlap_potential_ratio`` as an explicitly static diagnostic.
    """
    seq = tuple(steps)
    n = len(seq)
    if n == 0:
        return {
            "dependency_edges": 0,
            "dependency_closure_edges": 0,
            "total_step_pairs": 0,
            "static_overlappable_pairs": 0,
            "direct_hazard_pairs": 0,
            "eliminated_false_dependency_pairs": 0,
            "access_count": 0,
        }
    closure = ps.effective_dependency_closure(seq)
    accesses = [tuple(ps._step_access_tuple(s)) for s in seq]
    dependency_edges = sum(len(ps._step_waits_tuple(s)) for s in seq)
    closure_edges = sum(len(c) for c in closure)
    total_pairs = n * (n - 1) // 2
    overlappable = 0
    direct_hazard = 0
    eliminated_false = 0
    for j in range(n):
        for i in range(j):
            is_overlappable = i not in closure[j]
            if is_overlappable:
                overlappable += 1
            hazard = False
            coarse = False
            for a in accesses[i]:
                for b in accesses[j]:
                    if _access_conflict(a, b) is not None:
                        hazard = True
                        break
                    if _coarse_slot_hazard(a, b):
                        coarse = True
                if hazard:
                    break
            if hazard:
                direct_hazard += 1
            elif is_overlappable and coarse:
                eliminated_false += 1
    return {
        "dependency_edges": int(dependency_edges),
        "dependency_closure_edges": int(closure_edges),
        "total_step_pairs": int(total_pairs),
        "static_overlappable_pairs": int(overlappable),
        "direct_hazard_pairs": int(direct_hazard),
        "eliminated_false_dependency_pairs": int(eliminated_false),
        "access_count": int(sum(len(a) for a in accesses)),
    }


# Placement Policy Resolution Helpers --------------------------------------------------------------

def placement_policy_for_staging_mode(
    mode: str | None,
    *,
    enable_tile_blocked_internal: bool = True,
) -> ActivationPlacementPolicy | None:
    """Map an ADR-0026 ``onchip_io_staging`` mode to an ``ActivationPlacementPolicy`` (or None)."""
    norm = pp.parse_onchip_io_staging_mode(mode)
    if norm == "off":
        return None
    if norm == "auto":
        return ActivationPlacementPolicy(
            enable_graph_io_staging=True,
            allow_m1_io_staging=False,
            enable_tile_blocked_internal=bool(enable_tile_blocked_internal),
        )
    if norm == "force_m1":
        return ActivationPlacementPolicy(
            enable_graph_io_staging=True,
            allow_m1_io_staging=True,
            enable_tile_blocked_internal=bool(enable_tile_blocked_internal),
            require_net_cycle_gain_for_m1_opt_in=False,
        )
    raise ValueError(f"Unsupported onchip_io_staging mode {mode!r}.")


def resolve_internal_tile_blocked(
    internal_tile_blocked: str | None = None,
    *,
    activation_placement: ActivationPlacementPlan | None = None,
    placement_policy: ActivationPlacementPolicy | None = None,
) -> bool:
    """Resolve effective ADR-0026 RW-3.1 internal tile-blocked enable flag.

    Defaults to ``True`` (``"auto"``) when omitted so existing callers and tests stay
    100% backward compatible, while explicit ``"off"`` disables internal tile-blocked
    lowering/placement and explicit conflicts with ``placement_policy`` /
    ``activation_placement`` raise ``ValueError``.
    """
    if internal_tile_blocked is not None:
        norm = pp.parse_internal_tile_blocked_mode(internal_tile_blocked)
        want_tb = norm == "auto"
        if (
            placement_policy is not None
            and bool(placement_policy.enable_tile_blocked_internal) != want_tb
        ):
            raise ValueError(
                f"internal_tile_blocked={norm!r} conflicts with "
                f"placement_policy.enable_tile_blocked_internal="
                f"{bool(placement_policy.enable_tile_blocked_internal)}."
            )
        if (
            activation_placement is not None
            and bool(activation_placement.policy.enable_tile_blocked_internal) != want_tb
        ):
            raise ValueError(
                f"internal_tile_blocked={norm!r} conflicts with "
                f"activation_placement.policy.enable_tile_blocked_internal="
                f"{bool(activation_placement.policy.enable_tile_blocked_internal)}."
            )
        return want_tb
    if placement_policy is not None:
        return bool(placement_policy.enable_tile_blocked_internal)
    if activation_placement is not None:
        return bool(activation_placement.policy.enable_tile_blocked_internal)
    return True


def resolve_placement_inputs(
    *,
    activation_placement: ActivationPlacementPlan | None = None,
    placement_policy: ActivationPlacementPolicy | None = None,
    onchip_io_staging: str | None = None,
    internal_tile_blocked: str | None = None,
) -> tuple[ActivationPlacementPlan | None, ActivationPlacementPolicy | None]:
    """Validate and resolve explicit placement / policy / staging / tile-blocked arguments."""
    norm_mode = pp.parse_onchip_io_staging_mode(onchip_io_staging)
    allow_tb = resolve_internal_tile_blocked(
        internal_tile_blocked,
        activation_placement=activation_placement,
        placement_policy=placement_policy,
    )
    if activation_placement is not None and placement_policy is not None:
        raise ValueError(
            "Pass either activation_placement or placement_policy, not both."
        )
    if norm_mode != "off" and (activation_placement is not None or placement_policy is not None):
        raise ValueError(
            f"onchip_io_staging={norm_mode!r} cannot be combined with explicit "
            "activation_placement or placement_policy."
        )
    if norm_mode != "off":
        return None, placement_policy_for_staging_mode(
            norm_mode,
            enable_tile_blocked_internal=allow_tb,
        )
    return activation_placement, placement_policy


# Public Plan Builder ------------------------------------------------------------------------------

def build_v6_plan_from_graph_ir(
    graph_ir: GraphIR,
    lowered: LoweredProgram,
    *,
    padded_row_align_bytes: int | None = None,
    max_k_chunk: int = DEFAULT_MAX_K_CHUNK,
    binding_mode: str = "base_reg",
    activation_placement: ActivationPlacementPlan | None = None,
    placement_policy: ActivationPlacementPolicy | None = None,
    onchip_io_staging: str | None = None,
    internal_tile_blocked: str | None = None,
) -> BuiltV6Plan:
    """Build a deterministic validated full v6 ``Plan`` from ``GraphIR`` + ``LoweredProgram``.

    Runs the full ``layout_normalize_full`` pass, emits real 64-byte hardware
    ``HWTileDesc`` templates + relocations for every ``COMPUTE_HW`` step through
    ``plan_emitter``, derives waits from access hazards, and validates the
    resulting plan with ``plan_schema.validate_plan``.
    """
    if not isinstance(graph_ir, GraphIR):
        raise TypeError(f"graph_ir must be GraphIR, got {type(graph_ir).__name__}.")
    if not isinstance(lowered, LoweredProgram):
        raise TypeError(f"lowered must be LoweredProgram, got {type(lowered).__name__}.")
    hw_config = lowered.hw_config
    if not isinstance(hw_config, HardwareConfig):
        raise TypeError("lowered program must carry an explicit HardwareConfig.")
    hw_config.validate()

    allow_tb = resolve_internal_tile_blocked(
        internal_tile_blocked,
        activation_placement=activation_placement,
        placement_policy=placement_policy,
    )
    if not allow_tb:
        tb_mask = int(LayerFlags.TILE_BLOCKED_IN) | int(LayerFlags.TILE_BLOCKED_OUT)
        tb_layers = [
            str(ly.name)
            for ly, desc in zip(lowered.effective_layers, lowered.layer_descs)
            if (int(desc.flags) & tb_mask) != 0
        ]
        if tb_layers:
            raise LayoutNormalizeError(
                f"internal_tile_blocked='off' conflicts with lowered layers {tb_layers} "
                "carrying TILE_BLOCKED flags; lower with allow_tile_blocked=False or "
                "internal_tile_blocked='off'.",
                code="TILE_BLOCKED_POLICY_MISMATCH",
            )
    resolved_placement, resolved_policy = resolve_placement_inputs(
        activation_placement=activation_placement,
        placement_policy=placement_policy,
        onchip_io_staging=onchip_io_staging,
        internal_tile_blocked=internal_tile_blocked,
    )
    normalized = layout_normalize_full(
        graph_ir,
        lowered,
        padded_row_align_bytes=padded_row_align_bytes,
        activation_placement=resolved_placement,
        placement_policy=resolved_policy,
    )
    validate_normalized_plan_for_emission(normalized)
    n_buffers = len(normalized.buffers)
    if n_buffers not in (BUFFER_SLOT_COUNT, BUFFER_SLOT_COUNT + 1):
        raise ValueError(
            f"normalized plan must have {BUFFER_SLOT_COUNT} buffers "
            f"(or {BUFFER_SLOT_COUNT + 1} with optional DDR arena sibling slot "
            f"{BUFFER_SLOT_ARENA_DDR}), got {n_buffers}."
        )
    if n_buffers == BUFFER_SLOT_COUNT + 1:
        if int(normalized.buffers[BUFFER_SLOT_ARENA_DDR].owner_class) != int(ps.BufferOwner.ARENA):
            raise ValueError(
                f"normalized plan slot {BUFFER_SLOT_ARENA_DDR} must be an ARENA DDR sibling."
            )
    if binding_mode == "op_set_base":
        has_onchip = any(
            int(t.layout_kind) == int(ps.LayoutKind.ONCHIP)
            for t in normalized.tensors
        )
        if has_onchip or n_buffers > BUFFER_SLOT_COUNT or bool(normalized.staging_step_indices):
            raise PlanEmitterError(
                "binding_mode='op_set_base' is unsupported for ONCHIP/mixed-slot plans "
                "(ONCHIP uses raw space 7 and the mixed DDR arena sibling slot shares ARENA "
                "space 2, neither representable by OP_SET_BASE); use binding_mode='base_reg'.",
                code="SET_BASE_ONCHIP_UNSUPPORTED",
                details={
                    "buffer_count": int(n_buffers),
                    "has_onchip": bool(has_onchip),
                    "staging_steps": len(normalized.staging_step_indices),
                },
            )
    buffer_sizes = tuple(int(b.size) for b in normalized.buffers)
    constants = bytearray(normalized.constants)
    emit_onchip_space = getattr(normalized, "activation_placement", None) is not None

    templates = bytearray()
    relocs: list[ps.Reloc] = []
    draft_steps: list[ps.Step] = []
    emissions: list[EmittedStepTemplates] = []
    tile_count_total = 0
    if int(ps.LP_MAX_TEMPLATE_BYTES) % pp.TILE_TEMPLATE_BYTES != 0:
        raise ValueError(
            f"LP_MAX_TEMPLATE_BYTES {int(ps.LP_MAX_TEMPLATE_BYTES)} is not a multiple "
            f"of 64-byte HWTileDesc templates."
        )

    for step_index, nstep in enumerate(normalized.steps):
        emitted = emit_step_templates(
            nstep,
            hw_config,
            max_k_chunk=max_k_chunk,
            binding_mode=binding_mode,
            buffer_sizes=buffer_sizes,
            ddr_arena_slot=int(getattr(normalized, "arena_ddr_slot", BUFFER_SLOT_ARENA)),
            emit_onchip_space=emit_onchip_space,
        )
        if bool(nstep.is_staging_copy) and emitted.template_count != 1:
            raise PlanEmitterError(
                f"Staging COPY_2D step {step_index} ('{nstep.name}') emitted "
                f"{emitted.template_count} templates; strictly 1 required.",
                code="SCATTER_COPY2D_FORBIDDEN",
            )
        is_active_hw = int(nstep.step_kind) == int(ps.StepKind.COMPUTE_HW)
        step_kind = int(nstep.step_kind)
        engine_id = int(nstep.engine_id)
        payload_kind = int(nstep.payload_kind)
        payload_offset = int(nstep.payload_offset)
        payload_size = int(nstep.payload_size)
        step_accesses = tuple(nstep.accesses)
        emissions.append(emitted)
        if is_active_hw and emitted.template_count <= 0:
            raise ValueError(
                f"COMPUTE_HW step {step_index} ('{nstep.name}') emitted no HWTileDesc templates."
            )
        if (not is_active_hw) and (emitted.template_count > 0 or emitted.reloc_count > 0):
            raise ValueError(
                f"Non-COMPUTE_HW step {step_index} ('{nstep.name}') must not emit templates/relocs."
            )
        step_template_offset = 0
        step_template_size = 0
        tile_loop = ps.TileLoop()
        if emitted.template_count > 0:
            step_template_offset = len(templates)
            templates += emitted.templates
            step_template_size = len(emitted.templates)
            if step_template_size > int(ps.LP_MAX_TEMPLATE_BYTES):
                raise ValueError(
                    f"Step {step_index} ('{nstep.name}') template_size {step_template_size} "
                    f"exceeds LP_MAX_TEMPLATE_BYTES {int(ps.LP_MAX_TEMPLATE_BYTES)}."
                )
            for rel in emitted.relocs:
                relocs.append(ps.Reloc(
                    template_byte_offset=int(rel.template_byte_offset) + step_template_offset,
                    bo_slot=int(rel.bo_slot),
                    bo_byte_offset=int(rel.bo_byte_offset),
                    width=int(rel.width),
                    kind=int(rel.kind),
                    flags=int(rel.flags),
                ))
            if step_template_size != emitted.template_count * pp.TILE_TEMPLATE_BYTES:
                raise ValueError(
                    f"Step {step_index} template bytes {step_template_size} != template_count * 64."
                )
            tile_count_total += int(emitted.template_count)
            tile_loop = ps.TileLoop(
                tile_count=int(emitted.template_count),
                pipe_depth=0,
                stages=(
                    ps.TileStage(
                        engine_id=int(ps.EngineId.TILE),
                        lag=0,
                        access=step_accesses,
                    ),
                ),
            )
        draft_steps.append(ps.Step(
            kind=int(step_kind),
            engine_id=int(engine_id),
            flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
            payload_kind=int(payload_kind),
            source_op_index=int(nstep.source_op_index),
            name_ref=int(nstep.name_ref),
            waits_on=(),
            access=step_accesses,
            payload_offset=int(payload_offset),
            payload_size=int(payload_size),
            template_offset=int(step_template_offset),
            template_size=int(step_template_size),
            tile_loop=tile_loop,
            reserved=0,
        ))

    waits = ps.derive_waits_from_access(tuple(draft_steps))
    steps = tuple(
        replace(step, waits_on=tuple(int(w) for w in waits[idx]))
        for idx, step in enumerate(draft_steps)
    )

    if len(relocs) > int(ps.LP_MAX_RELOCS):
        raise ValueError(f"Reloc count {len(relocs)} exceeds limit {ps.LP_MAX_RELOCS}.")
    if len(templates) > int(ps.LP_MAX_TEMPLATES_BYTES):
        raise ValueError(
            f"Templates bytes {len(templates)} exceed limit {ps.LP_MAX_TEMPLATES_BYTES}."
        )

    num_inputs = len(normalized.input_names)
    num_outputs = len(normalized.output_names)
    num_io = len(normalized.io_records)
    plan = ps.Plan(
        tensors=tuple(normalized.tensors),
        steps=steps,
        buffers=tuple(normalized.buffers),
        relocs=tuple(relocs),
        names=tuple(normalized.names),
        templates=bytes(templates),
        constants=bytes(constants),
        num_inputs=int(num_inputs),
        num_outputs=int(num_outputs),
        num_io=int(num_io),
        total_arena_bytes=int(normalized.arena_bytes),
        total_onchip_bytes=int(normalized.total_onchip_bytes),
        workspace_bytes=int(normalized.workspace_bytes),
        max_pipe_depth=0,
        tile_count_total=int(tile_count_total),
        diagnostics_flags=0,
        source_op_count=int(normalized.source_op_count),
        flags=0,
        schema_version=int(ps.PLAN_SCHEMA_VERSION),
        hw_geometry=normalized.hw_geometry,
        required_features=int(normalized.required_features),
        pkg_flags=0,
    )
    ps.validate_plan(plan)
    return BuiltV6Plan(
        plan=plan,
        normalized_layout=normalized,
        graph_ir=graph_ir,
        lowered=lowered,
        hw_config=hw_config,
        hw_geometry=normalized.hw_geometry,
        required_features=int(normalized.required_features),
        template_fallback_steps=(),
    )


def build_v6_plan_from_compiled(
    compiled: Any,
    *,
    padded_row_align_bytes: int | None = None,
    max_k_chunk: int = DEFAULT_MAX_K_CHUNK,
    binding_mode: str = "base_reg",
    activation_placement: ActivationPlacementPlan | None = None,
    placement_policy: ActivationPlacementPolicy | None = None,
    onchip_io_staging: str | None = None,
    internal_tile_blocked: str | None = None,
) -> BuiltV6Plan:
    """Build a v6 ``Plan`` from a ``CompiledPackage``-like object (GraphIR + LoweredProgram)."""
    graph_ir = getattr(compiled, "graph_ir", None)
    lowered = getattr(compiled, "lowered", None)
    if not isinstance(graph_ir, GraphIR) or not isinstance(lowered, LoweredProgram):
        raise TypeError(
            "build_v6_plan_from_compiled expects a CompiledPackage-like object with "
            "`graph_ir` (GraphIR) and `lowered` (LoweredProgram)."
        )
    return build_v6_plan_from_graph_ir(
        graph_ir,
        lowered,
        padded_row_align_bytes=padded_row_align_bytes,
        max_k_chunk=max_k_chunk,
        binding_mode=binding_mode,
        activation_placement=activation_placement,
        placement_policy=placement_policy,
        onchip_io_staging=onchip_io_staging,
        internal_tile_blocked=internal_tile_blocked,
    )


# Stats & Metadata ---------------------------------------------------------------------------------

def compute_plan_stats(
    parsed: ps.ParsedPackage,
    *,
    pkg_bytes: bytes | bytearray | memoryview | None = None,
) -> PlanStats:
    """Compute deterministic structural PlanStats from a parsed v6 package."""
    if not isinstance(parsed, ps.ParsedPackage):
        raise TypeError(f"Expected ParsedPackage, got {type(parsed).__name__}.")
    ph = parsed.plan_header
    pkg_len = int(len(pkg_bytes)) if pkg_bytes is not None else int(parsed.header.total_size)
    sec = parsed.sections
    exec_plan_bytes = len(sec.get(ps.SECTION_ID_EXEC_PLAN, b""))
    tensor_bytes = len(sec.get(ps.SECTION_ID_TENSORS, b""))
    step_bytes = len(sec.get(ps.SECTION_ID_STEPS, b""))
    buffer_bytes = len(sec.get(ps.SECTION_ID_BUFFERS, b""))
    names_bytes = len(sec.get(ps.SECTION_ID_NAMES, b""))
    template_bytes = len(parsed.templates)
    template_count = int(template_bytes // pp.TILE_TEMPLATE_BYTES)
    template_step_count = sum(1 for s in parsed.steps if int(s.template_size) > 0)
    constant_bytes = len(parsed.constants)
    reloc_bytes = len(parsed.relocs) * int(ps.LP_RELOC_BYTES)
    derivation = compute_wait_derivation_stats(parsed.steps)
    total_pairs = int(derivation["total_step_pairs"])
    overlappable = int(derivation["static_overlappable_pairs"])
    overlap_potential_ratio = (
        (float(overlappable) / float(total_pairs)) if total_pairs > 0 else 0.0
    )
    explicit_steps = sum(
        1 for s in parsed.steps if (int(s.flags) & int(ps.STEP_FLAG_EXPLICIT_DEPS)) != 0
    )
    empty_wait_steps = sum(1 for s in parsed.steps if len(s.waits_on) == 0)
    tile_loop_steps = sum(1 for s in parsed.steps if s.tile_loop.active)
    active_step_count = sum(
        1 for s in parsed.steps if int(s.kind) == int(ps.StepKind.COMPUTE_HW)
    )
    non_hw_step_count = len(parsed.steps) - active_step_count
    return PlanStats(
        plan_bytes=int(pkg_len),
        exec_plan_bytes=int(exec_plan_bytes),
        tensor_count=int(ph.tensor_count),
        step_count=int(ph.step_count),
        buffer_count=int(ph.buffer_count),
        template_count=int(template_count),
        reloc_count=int(ph.reloc_count),
        name_count=int(ph.name_count),
        waits_count=int(ph.waits_count),
        access_count=int(ph.access_count),
        stage_count=int(ph.stage_count),
        tile_count_total=int(ph.tile_count_total),
        pipe_depth=int(ph.max_pipe_depth),
        template_bytes=int(template_bytes),
        constant_bytes=int(constant_bytes),
        reloc_bytes=int(reloc_bytes),
        tensor_section_bytes=int(tensor_bytes),
        step_section_bytes=int(step_bytes),
        buffer_section_bytes=int(buffer_bytes),
        names_section_bytes=int(names_bytes),
        dependency_edges=int(derivation["dependency_edges"]),
        total_step_pairs=int(total_pairs),
        overlappable_step_pairs=int(overlappable),
        overlap_potential_ratio=float(overlap_potential_ratio),
        explicit_dep_steps=int(explicit_steps),
        empty_wait_steps=int(empty_wait_steps),
        tile_loop_steps=int(tile_loop_steps),
        template_step_count=int(template_step_count),
        dependency_closure_edges=int(derivation["dependency_closure_edges"]),
        direct_hazard_pairs=int(derivation["direct_hazard_pairs"]),
        eliminated_false_dependency_pairs=int(derivation["eliminated_false_dependency_pairs"]),
        active_step_count=int(active_step_count),
        non_hw_step_count=int(non_hw_step_count),
    )


def _build_metadata(
    built: BuiltV6Plan,
    parsed: ps.ParsedPackage,
    stats: PlanStats,
    *,
    source_path: str | None = None,
) -> dict[str, Any]:
    nl = built.normalized_layout
    hdr = pp.unpack_constants_header(parsed.constants)
    geom = built.hw_geometry
    role_to_constants = {
        "weights": (int(hdr.weights_offset), int(hdr.weights_size)),
        "epilogue": (int(hdr.epilogue_offset), int(hdr.epilogue_size)),
        "params": (int(hdr.params_offset), int(hdr.params_size)),
        "aux": (int(hdr.aux_offset), int(hdr.aux_size)),
        "op_records": (int(hdr.op_records_offset), int(hdr.op_records_size)),
        "io_records": (int(hdr.io_records_offset), int(hdr.io_records_size)),
    }
    slot4_onchip = bool(
        getattr(nl, "activation_placement", None) is not None
        and int(nl.total_onchip_bytes) > 0
        and any(
            int(t.layout_kind) == int(ps.LayoutKind.ONCHIP)
            and t.spans
            and int(t.spans[0].buffer_slot) == int(BUFFER_SLOT_ARENA)
            for t in nl.tensors
        )
    )
    buffers_meta: list[dict[str, Any]] = []
    for role, buf in zip(nl.buffer_roles, nl.buffers):
        c_off, c_size = role_to_constants.get(role, (None, None))
        if role == "params" and c_off is not None:
            c_off = int(hdr.params_offset)
            c_size = int(hdr.params_size)
        elif role in ("input", "output", "arena", "arena_ddr"):
            c_off, c_size = None, None
        space_id = (
            int(AddrSpaceID.ONCHIP)
            if (slot4_onchip and int(buf.slot) == int(BUFFER_SLOT_ARENA))
            else int(buffer_slot_space_id(int(buf.slot)))
        )
        buffers_meta.append({
            "slot": int(buf.slot),
            "role": str(role),
            "owner_class": int(buf.owner_class),
            "size": int(buf.size),
            "alignment": int(buf.alignment),
            "copies": int(buf.copies),
            "space_id": int(space_id),
            "space_name": AddrSpaceID(space_id).name,
            "constants_offset": c_off,
            "constants_size": c_size,
        })
    tensors_meta: list[dict[str, Any]] = []
    for idx, (tname, role, tensor) in enumerate(zip(nl.tensor_names, nl.tensor_roles, nl.tensors)):
        tensors_meta.append({
            "index": int(idx),
            "name": str(tname),
            "role": str(role),
            "dtype": int(tensor.dtype),
            "layout_kind": int(tensor.layout_kind),
            "dims": [int(x) for x in tensor.dims],
            "elem_strides": [int(x) for x in tensor.elem_strides],
            "byte_strides": [int(x) for x in tensor.byte_strides],
            "row_stride_bytes": int(tensor.row_stride_bytes),
            "offset_bytes": int(tensor.offset_bytes),
            "valid_m": int(tensor.valid_m),
            "valid_n": int(tensor.valid_n),
            "valid_k": int(tensor.valid_k),
            "source_op_index": int(tensor.source_op_index),
            "name_ref": int(tensor.name_ref),
            "quant": tensor.quant.to_dict(),
            "spans": [
                {
                    "buffer_slot": int(s.buffer_slot),
                    "flags": int(s.flags),
                    "byte_offset": int(s.byte_offset),
                    "byte_len": int(s.byte_len),
                }
                for s in tensor.spans
            ],
        })
    relocs_by_step: dict[int, int] = {i: 0 for i in range(len(parsed.steps))}
    for rel in parsed.relocs:
        off = int(rel.template_byte_offset)
        for sidx, st in enumerate(parsed.steps):
            lo = int(st.template_offset)
            if lo <= off < lo + int(st.template_size):
                relocs_by_step[sidx] += 1
                break
    steps_meta: list[dict[str, Any]] = []
    for sidx, (nstep, step) in enumerate(zip(nl.steps, parsed.steps)):
        op_name = _op_name(int(nstep.op_type))
        step_kind_name = _enum_name(ps.StepKind, int(step.kind))
        engine_name = _enum_name(ps.EngineId, int(step.engine_id))
        payload_name = _enum_name(ps.PayloadKind, int(step.payload_kind))
        desc = nstep.layer_desc
        gparams = nstep.gemm_params
        steps_meta.append({
            "step_index": int(sidx),
            "layer_index": int(nstep.layer_index),
            "source_op_index": int(step.source_op_index),
            "name": str(nstep.name),
            "name_ref": int(step.name_ref),
            "op_type": int(nstep.op_type),
            "op_type_name": op_name,
            "step_kind": int(step.kind),
            "step_kind_name": step_kind_name,
            "engine_id": int(step.engine_id),
            "engine_name": engine_name,
            "payload_kind": int(step.payload_kind),
            "payload_kind_name": payload_name,
            "payload_offset": int(step.payload_offset),
            "payload_size": int(step.payload_size),
            "template_offset": int(step.template_offset),
            "template_size": int(step.template_size),
            "template_count": int(step.template_size // pp.TILE_TEMPLATE_BYTES),
            "tile_count": int(step.tile_loop.tile_count),
            "reloc_count": int(relocs_by_step.get(sidx, 0)),
            "waits_on": [int(w) for w in step.waits_on],
            "access_count": int(len(step.access)),
            "flags": int(step.flags),
            "is_gemm_payload": bool(nstep.is_gemm_payload),
            "is_staging_copy": bool(nstep.is_staging_copy),
            "staging_direction": str(nstep.staging_direction),
            "staging_root_name": str(nstep.staging_root_name),
            "input_tensor_indices": [int(x) for x in nstep.input_tensor_indices],
            "input2_tensor_index": (
                None if nstep.input2_tensor_index is None else int(nstep.input2_tensor_index)
            ),
            "output_tensor_index": int(nstep.output_tensor_index),
            "weight_tensor_index": int(nstep.weight_tensor_index),
            "epilogue_tensor_index": int(nstep.epilogue_tensor_index),
            "m": int(desc.out_h) * int(desc.out_w),
            "n": int(desc.out_c),
            "k": int(desc.in_c),
            "m_padded": int(desc.m_padded),
            "n_padded": int(desc.n_padded),
            "k_padded": int(desc.k_padded),
            "in_dtype": int(desc.in_dtype),
            "w_dtype": int(desc.w_dtype),
            "out_dtype": int(desc.out_dtype) & 0xFF,
            "layer_flags": int(desc.flags),
            "gemm_params": None if gparams is None else gparams.to_dict(),
            "op_record": nstep.op_record.to_dict(),
            "op_record_offset": int(hdr.op_records_offset) + int(sidx) * int(pp.OP_RECORD_BYTES),
        })
    source_kind = "onnx_path" if source_path is not None else "onnx_model_or_graph_ir"
    slot_bindings = list(buffer_space_bindings(len(parsed.buffers)))
    if slot4_onchip and len(slot_bindings) > int(BUFFER_SLOT_ARENA):
        slot_bindings[int(BUFFER_SLOT_ARENA)] = {
            **slot_bindings[int(BUFFER_SLOT_ARENA)],
            "space_id": int(AddrSpaceID.ONCHIP),
            "space_name": AddrSpaceID.ONCHIP.name,
        }
    staging_specs = tuple(getattr(nl, "staging_copy_specs", ()) or ())
    staging_indices = tuple(getattr(nl, "staging_step_indices", ()) or ())
    onchip_staging_meta = {
        "enabled": bool(getattr(nl, "activation_placement", None) is not None),
        "slot4_onchip": bool(slot4_onchip),
        "staging_step_count": len(staging_indices),
        "staging_step_indices": [int(x) for x in staging_indices],
        "copy_in_count": sum(1 for s in staging_specs if str(s.direction.value) == "copy_in"),
        "copy_out_count": sum(1 for s in staging_specs if str(s.direction.value) == "copy_out"),
        "staged_roots": [str(s.root_name) for s in staging_specs],
        "total_onchip_bytes": int(nl.total_onchip_bytes),
        "arena_ddr_slot": int(getattr(nl, "arena_ddr_slot", BUFFER_SLOT_ARENA)),
    }
    metadata: dict[str, Any] = {
        "schema": "litenpu_v6_plan_metadata_v1",
        "source": {
            "kind": source_kind,
            "path": source_path,
            "graph_name": str(nl.graph_name),
            "num_layers": len(nl.steps),
            "num_steps": len(nl.steps),
            "num_inputs": len(nl.input_names),
            "num_outputs": len(nl.output_names),
            "num_io": len(nl.io_records),
        },
        "graph_name": str(nl.graph_name),
        "num_layers": len(nl.steps),
        "num_steps": len(nl.steps),
        "layer_names": [str(s.name) for s in nl.steps],
        "input_names": list(nl.input_names),
        "output_names": list(nl.output_names),
        "input_tensor_indices": [int(x) for x in nl.input_tensor_indices],
        "output_tensor_indices": [int(x) for x in nl.output_tensor_indices],
        "tensor_names": list(nl.tensor_names),
        "tensor_roles": list(nl.tensor_roles),
        "names": list(parsed.names),
        "tensors": tensors_meta,
        "io_records": [rec.to_dict() for rec in nl.io_records],
        "io_record_count": len(nl.io_records),
        "op_records": [s.op_record.to_dict() for s in nl.steps],
        "op_record_count": len(nl.steps),
        "hw_geometry": {**geom.fields_dict(), "hash": int(geom.hash)},
        "hw_config": {
            "tile_m": int(built.hw_config.tile_m),
            "tile_n": int(built.hw_config.tile_n),
            "tile_k": int(built.hw_config.tile_k),
            "simd_k": int(built.hw_config.simd_k),
            "lanes_n": int(built.hw_config.lanes_n),
            "dma_bus_width": int(built.hw_config.dma_bus_width),
            "onchip_arena_bytes": int(built.hw_config.onchip_arena_bytes),
            "feature_mask": int(built.hw_config.feature_mask),
            "features_expr": str(built.hw_config.features_expr),
        },
        "required_features": int(parsed.required_features),
        "required_features_expr": str(HWFeature.format_expr(int(parsed.required_features))),
        "buffer_space_ids": [int(e["space_id"]) for e in slot_bindings],
        "buffer_role_space_ids": {
            str(e["role"]): int(e["space_id"]) for e in slot_bindings
        },
        "template_format": {
            "kind": "HWTileDesc",
            "bytes": int(pp.HW_TILE_DESC_BYTES),
            "struct_format": str(pp.HW_TILE_DESC_FMT),
            "reloc_width_bits": 32,
            "reloc_kind": "BASE_PLUS_OFFSET",
            "reloc_fields": [name for name, _off in pp.TILE_TEMPLATE_RELOC_FIELDS],
            "reloc32_allowed_fields": [name for name, _off in pp.TILE_TEMPLATE_RELOC32_FIELDS],
            "reloc32_allowed_offsets": [int(off) for _name, off in pp.TILE_TEMPLATE_RELOC32_FIELDS],
            "op_set_base_supported": True,
            "op_set_base_reloc_width_bits": 64,
            "op_set_base_reloc64_offset": int(ps.LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET),
            "tile_order": "per_op_cmd_builder_deterministic",
        },
        "buffers": buffers_meta,
        "constants_header": hdr.to_dict(),
        "constants_regions": {
            name: {
                "offset": int(getattr(hdr, f"{name}_offset")),
                "size": int(getattr(hdr, f"{name}_size")),
            }
            for name in pp.CONSTANTS_REGION_NAMES
        },
        "layers": steps_meta,
        "steps": steps_meta,
        "layout_warnings": list(nl.layout_warnings),
        "tile_blocked_tensor_names": list(nl.tile_blocked_tensor_names),
        "internal_tile_blocked": {
            "enabled": bool(nl.tile_blocked_tensor_names),
            "tile_blocked_tensor_names": list(nl.tile_blocked_tensor_names),
            "producer_step_indices": [
                int(sidx)
                for sidx, nstep in enumerate(nl.steps)
                if (int(nstep.op_record.layer_flags) & int(LayerFlags.TILE_BLOCKED_OUT)) != 0
            ],
            "consumer_step_indices": [
                int(sidx)
                for sidx, nstep in enumerate(nl.steps)
                if (int(nstep.op_record.layer_flags) & int(LayerFlags.TILE_BLOCKED_IN)) != 0
            ],
            "extra_copy_descriptors": 0,
        },
        "onchip_staging": onchip_staging_meta,
        "template_fallback_steps": [int(x) for x in built.template_fallback_steps],
        "wait_derivation": stats.wait_derivation_stats,
        "wait_derivation_stats": stats.wait_derivation_stats,
        "overlap_stats": stats.overlap_stats,
        "overlap_potential_ratio": float(stats.overlap_potential_ratio),
        "overlap_ratio": float(stats.overlap_potential_ratio),
        "stats": stats.to_dict(),
    }
    return metadata


def _op_name(op_code: int) -> str:
    try:
        return OpType(int(op_code)).name
    except Exception:
        return str(int(op_code))


def _enum_name(enum_cls: Any, value: int) -> str:
    try:
        return enum_cls(value).name
    except Exception:
        return str(int(value))


def serialize_v6_plan(
    built: BuiltV6Plan,
    *,
    source_path: str | None = None,
) -> V6CompileResult:
    """Serialize ``BuiltV6Plan`` into a validated deterministic v6 package + result."""
    if not isinstance(built, BuiltV6Plan):
        raise TypeError(f"Expected BuiltV6Plan, got {type(built).__name__}.")
    if not isinstance(built.hw_geometry, ps.HwGeometry):
        raise TypeError("BuiltV6Plan.hw_geometry must be an explicit HwGeometry.")
    if built.plan.hw_geometry != built.hw_geometry:
        raise ValueError("Plan hw_geometry does not match BuiltV6Plan.hw_geometry.")
    pkg_bytes = ps.build_v6_package(built.plan)
    parsed = ps.parse_v6_package(
        pkg_bytes,
        expected_hw_geometry=built.hw_geometry,
        feature_mask=int(built.hw_config.feature_mask),
    )
    stats = compute_plan_stats(parsed, pkg_bytes=pkg_bytes)
    metadata = _build_metadata(built, parsed, stats, source_path=source_path)
    return V6CompileResult(
        pkg_bytes=pkg_bytes,
        plan=parsed.plan,
        parsed=parsed,
        hw_config=built.hw_config,
        hw_geometry=built.hw_geometry,
        stats=stats,
        metadata=metadata,
        graph_ir=built.graph_ir,
        lowered=built.lowered,
        normalized_layout=built.normalized_layout,
        source_path=source_path,
        pkg_path=None,
    )


def compile_onnx_to_v6_package(
    onnx_path_or_model: Any,
    hw_config: HardwareConfig = HardwareConfig(),
    *,
    output_pkg_path: str | None = None,
    padded_row_align_bytes: int | None = None,
    max_k_chunk: int = DEFAULT_MAX_K_CHUNK,
    binding_mode: str = "base_reg",
    activation_placement: ActivationPlacementPlan | None = None,
    placement_policy: ActivationPlacementPolicy | None = None,
    onchip_io_staging: str | None = None,
    internal_tile_blocked: str | None = None,
) -> V6CompileResult:
    """Compile an ONNX QDQ model into a deterministic validated full v6 package.

    Uses the existing frontend/lowering as input; hardware geometry/features are
    taken explicitly from ``hw_config`` / ``lowered.hw_config`` (no implicit
    default geometry fallback inside the builder).
    """
    if not isinstance(hw_config, HardwareConfig):
        raise TypeError(f"hw_config must be HardwareConfig, got {type(hw_config).__name__}.")
    hw_config.validate()
    allow_tb = resolve_internal_tile_blocked(
        internal_tile_blocked,
        activation_placement=activation_placement,
        placement_policy=placement_policy,
    )
    resolved_placement, resolved_policy = resolve_placement_inputs(
        activation_placement=activation_placement,
        placement_policy=placement_policy,
        onchip_io_staging=onchip_io_staging,
        internal_tile_blocked=internal_tile_blocked,
    )
    graph_ir = extract_onnx_qdq_graph(onnx_path_or_model)
    lowered = lower_graph_ir(graph_ir, hw_config=hw_config, allow_tile_blocked=allow_tb)
    built = build_v6_plan_from_graph_ir(
        graph_ir,
        lowered,
        padded_row_align_bytes=padded_row_align_bytes,
        max_k_chunk=max_k_chunk,
        binding_mode=binding_mode,
        activation_placement=resolved_placement,
        placement_policy=resolved_policy,
        internal_tile_blocked=internal_tile_blocked,
    )
    source_path = str(onnx_path_or_model) if isinstance(onnx_path_or_model, (str, os.PathLike)) else None
    result = serialize_v6_plan(built, source_path=source_path)
    if output_pkg_path is not None:
        out_path = os.fspath(output_pkg_path)
        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(result.pkg_bytes)
        result = replace(result, pkg_path=out_path)
    return result


def build_v6_package_from_onnx(
    onnx_path_or_model: Any,
    hw_config: HardwareConfig = HardwareConfig(),
    **kwargs: Any,
) -> V6CompileResult:
    """Alias wrapper around ``compile_onnx_to_v6_package`` for full v6 callers."""
    return compile_onnx_to_v6_package(onnx_path_or_model, hw_config=hw_config, **kwargs)


# Buffer-Slot / AddrSpaceID Binding Helper ---------------------------------------------------------

def buffer_space_bindings(buffer_count: int = BUFFER_SLOT_COUNT) -> tuple[dict[str, Any], ...]:
    """Return the deterministic buffer-slot -> real ``AddrSpaceID`` binding metadata table.

    Each entry maps a plan buffer slot/role to the ``AddrSpaceID`` used in
    ``HWTileDesc`` templates (``addr_space_cfg``). Runtime address binding loads
    ``BASE_REG[space_id]`` with that slot's 64-bit BO base; ``lp_reloc_t`` entries
    then patch 32-bit offsets relative to that bound base window
    (``bo_bases[slot] + bo_byte_offset``).

    ``buffer_count=7`` includes the mixed ONCHIP/DDR arena sibling slot 6
    (`role='arena_ddr'`, logical space ARENA=2; runtime keeps its distinct BO base
    through relocations/BO slots rather than a second 3-bit space id).
    """
    n = int(buffer_count)
    if n not in (BUFFER_SLOT_COUNT, BUFFER_SLOT_COUNT + 1):
        raise ValueError(
            f"buffer_space_bindings supports {BUFFER_SLOT_COUNT} or "
            f"{BUFFER_SLOT_COUNT + 1} slots, got {buffer_count}."
        )
    out: list[dict[str, Any]] = []
    for slot in range(n):
        role = (
            str(BUFFER_ROLES[slot])
            if slot < len(BUFFER_ROLES)
            else "arena_ddr"
        )
        space_id = int(buffer_slot_space_id(slot))
        out.append({
            "slot": int(slot),
            "role": role,
            "space_id": int(space_id),
            "space_name": AddrSpaceID(space_id).name,
        })
    return tuple(out)


# Plan Budget Helpers ------------------------------------------------------------------------------

def plan_budget_breakdown(obj: Any) -> dict[str, Any]:
    """Return section-level byte budget and structural counts for a v6 plan/package."""
    if isinstance(obj, V6CompileResult):
        parsed = obj.parsed
        total_bytes = len(obj.pkg_bytes)
    elif isinstance(obj, ps.ParsedPackage):
        parsed = obj
        total_bytes = int(obj.header.total_size)
    elif isinstance(obj, ps.Plan):
        pkg_bytes = ps.build_v6_package(obj)
        parsed = ps.parse_v6_package(pkg_bytes)
        total_bytes = len(pkg_bytes)
    elif isinstance(obj, (bytes, bytearray, memoryview)):
        pkg_bytes = bytes(obj)
        parsed = ps.parse_v6_package(pkg_bytes)
        total_bytes = len(pkg_bytes)
    else:
        raise TypeError(
            "plan_budget_breakdown expects V6CompileResult, ParsedPackage, Plan, or package bytes; "
            f"got {type(obj).__name__}."
        )
    sections: dict[str, dict[str, int]] = {}
    for entry in parsed.section_entries:
        name = str(ps.SECTION_NAMES.get(int(entry.section_id), int(entry.section_id)))
        sections[name] = {
            "section_id": int(entry.section_id),
            "offset": int(entry.offset),
            "size": int(entry.size),
            "alignment": int(entry.alignment),
            "crc32": int(entry.crc32),
            "hash": int(entry.hash),
        }
    header_bytes = int(ps.PKG_V6_HEADER_BYTES)
    directory_bytes = int(len(parsed.section_entries) * ps.SECTION_ENTRY_BYTES)
    padding_bytes = 0
    if parsed.section_entries:
        dir_end = int(ps.PKG_V6_DIRECTORY_OFFSET) + directory_bytes
        ordered = sorted(parsed.section_entries, key=lambda e: int(e.offset))
        inter_padding = max(0, int(ordered[0].offset) - dir_end)
        for prev, cur in zip(ordered, ordered[1:]):
            inter_padding += max(0, int(cur.offset) - (int(prev.offset) + int(prev.size)))
        tail_padding = max(0, int(total_bytes) - (int(ordered[-1].offset) + int(ordered[-1].size)))
        padding_bytes = int(inter_padding + tail_padding)
    template_bytes = int(len(parsed.templates))
    template_step_count = sum(1 for s in parsed.steps if int(s.template_size) > 0)
    constants_header = None
    constants_regions: dict[str, dict[str, int]] = {}
    if parsed.constants:
        try:
            hdr = pp.unpack_constants_header(parsed.constants)
            constants_header = hdr.to_dict()
            constants_regions = {
                name: {
                    "offset": int(getattr(hdr, f"{name}_offset")),
                    "size": int(getattr(hdr, f"{name}_size")),
                }
                for name in pp.CONSTANTS_REGION_NAMES
            }
        except Exception:
            constants_header = None
            constants_regions = {}
    return {
        "total_bytes": int(total_bytes),
        "plan_bytes": int(total_bytes),
        "header_bytes": int(header_bytes),
        "directory_bytes": int(directory_bytes),
        "padding_bytes": int(padding_bytes),
        "template_count": int(template_bytes // pp.TILE_TEMPLATE_BYTES),
        "template_step_count": int(template_step_count),
        "template_bytes": int(template_bytes),
        "reloc_count": int(len(parsed.relocs)),
        "reloc_bytes": int(len(parsed.relocs) * int(ps.LP_RELOC_BYTES)),
        "constant_bytes": int(len(parsed.constants)),
        "tile_count_total": int(parsed.plan_header.tile_count_total),
        "pipe_depth": int(parsed.plan_header.max_pipe_depth),
        "tensor_count": int(parsed.plan_header.tensor_count),
        "step_count": int(parsed.plan_header.step_count),
        "buffer_count": int(parsed.plan_header.buffer_count),
        "name_count": int(parsed.plan_header.name_count),
        "waits_count": int(parsed.plan_header.waits_count),
        "access_count": int(parsed.plan_header.access_count),
        "stage_count": int(parsed.plan_header.stage_count),
        "tile_loop_steps": sum(1 for s in parsed.steps if s.tile_loop.active),
        "active_compute_hw_steps": sum(
            1 for s in parsed.steps if int(s.kind) == int(ps.StepKind.COMPUTE_HW)
        ),
        "constants_header": constants_header,
        "constants_regions": constants_regions,
        "sections": sections,
    }


def plan_budget_bytes(obj: Any) -> int:
    """Return total serialized v6 package/plan byte budget."""
    return int(plan_budget_breakdown(obj)["total_bytes"])


__all__ = [
    "PlanStats",
    "BuiltV6Plan",
    "V6CompileResult",
    "build_v6_plan_from_graph_ir",
    "build_v6_plan_from_compiled",
    "placement_policy_for_staging_mode",
    "resolve_internal_tile_blocked",
    "resolve_placement_inputs",
    "serialize_v6_plan",
    "compile_onnx_to_v6_package",
    "build_v6_package_from_onnx",
    "compute_plan_stats",
    "compute_wait_derivation_stats",
    "BUFFER_SPACE_IDS",
    "buffer_space_bindings",
    "plan_budget_breakdown",
    "plan_budget_bytes",
]
