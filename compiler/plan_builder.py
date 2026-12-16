#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Deterministic Phase 3A R1 v6 ExecutionPlan and package builder.

This module turns a normalized R1 GEMM layout (see ``compiler.layout_normalize``)
into an immutable v6 ``ExecutionPlan`` and a byte-exact, single-plan v6 package
(``parse_v6_package``-validated), with:

* canonical ``TensorDesc``/``QuantDesc``/spans and sequential ``BufferSlot`` records;
* closed ``COMPUTE_HW`` steps with ``engine_id=TILE``, ``payload_kind=GEMM``,
  32-byte ``ComputePayload`` records in ``CONSTANTS``, ``source_op_index``/NAMES refs,
  byte-range buffer ``access[]`` entries, and ``STEP_FLAG_EXPLICIT_DEPS`` on every step;
* waits derived from access hazards via ``derive_waits_from_access`` (with valid
  conflict closure and overlap statistics);
* frozen tile-level geometry: per-step ``tile_loop`` declarative TILE stage with
  ``pipe_depth=0`` for R1, tile partition frozen from target ``TILE_M/N/K``;
* one address-free real 64-byte hardware ``HWTileDesc`` template (``<16I``,
  ``TileTemplate`` wrapper) per output tile, emitted in deterministic
  ``mt``-major/``nt``-minor order (``tile_index = mt * n_tiles + nt``), plus four
  32-bit ``Reloc`` entries (``width=32``, ``BASE_PLUS_OFFSET``) per tile targeting
  ``in_base`` @4, ``weight_base`` @8, ``epi_base`` @12, ``out_base`` @16; the
  address-field placeholders are zero and ``addr_space_cfg`` uses real
  ``AddrSpaceID`` bindings per buffer slot (see ``plan_payload.BUFFER_ROLE_SPACE_IDS``
  and ``layout_normalize.BUFFER_SPACE_IDS``). No 64-bit pointer relocs/templates are
  emitted; runtime base binding remains deterministic metadata (``OP_SET_BASE``
  emission is an address-binding step, not a descriptor semantic field);
* ``hw_geometry`` fingerprint from ``hw_geometry_from_hw_config(hw_config)`` and
  ``required_features`` copied from the lowered program;
* deterministic serialization (identical bytes across repeated builds).

Public entry points:
  * ``compile_onnx_to_v6_package(onnx_path_or_model, hw_config=..., ...)`` -> ``V6CompileResult``
  * ``build_v6_package_from_onnx(...)`` -> alias wrapper of the above
  * ``build_v6_plan_from_compiled(compiled, ...)`` -> ``BuiltV6Plan``
  * ``build_v6_plan_from_graph_ir(graph_ir, lowered, ...)`` -> ``BuiltV6Plan``
  * ``serialize_v6_plan(built, ...)`` -> ``V6CompileResult``
  * ``compute_plan_stats(parsed, ...)`` / ``PlanStats``
  * ``plan_budget_bytes(obj)`` / ``plan_budget_breakdown(obj)``

Existing v5 packer/emulator behavior is untouched; this module imports only the
frontend/lowering as input plus the v6 schema/payload/layout helpers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import os
from typing import Any

from litenpu.common import (
    AddrSpaceID,
    DescOpcode,
    DType,
    HWFeature,
    HardwareConfig,
    HWOpMode,
    pack_addr_space_cfg,
)
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.frontend_onnx import extract_onnx_qdq_graph
from litenpu.compiler.ir import GraphIR
from litenpu.compiler.layout_normalize import (
    BUFFER_ROLES,
    BUFFER_SLOT_ARENA,
    BUFFER_SLOT_COUNT,
    BUFFER_SLOT_EPILOGUE,
    BUFFER_SLOT_INPUT,
    BUFFER_SLOT_OUTPUT,
    BUFFER_SLOT_PARAMS,
    BUFFER_SLOT_WEIGHTS,
    BUFFER_SPACE_IDS,
    COMPUTE_PAYLOAD_BYTES,
    PARAMS_BLOCK_BYTES,
    NormalizedLayout,
    layout_normalize,
)
from litenpu.compiler.lowering import LoweredProgram, lower_graph_ir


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
    def overlap_stats(self) -> dict[str, Any]:
        return {
            "dependency_edges": int(self.dependency_edges),
            "total_step_pairs": int(self.total_step_pairs),
            "overlappable_step_pairs": int(self.overlappable_step_pairs),
            "overlap_potential_ratio": float(self.overlap_potential_ratio),
            "overlap_ratio": float(self.overlap_potential_ratio),  # backward-compatible alias
            "explicit_dep_steps": int(self.explicit_dep_steps),
            "empty_wait_steps": int(self.empty_wait_steps),
        }

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["package_bytes"] = int(self.plan_bytes)
        out["tile_count"] = int(self.tile_count_total)
        out["tile_template_count"] = int(self.tile_template_count)
        out["overlap_ratio"] = float(self.overlap_potential_ratio)  # backward-compatible alias
        out["overlap_stats"] = self.overlap_stats
        return out


@dataclass(frozen=True)
class BuiltV6Plan:
    """In-memory validated v6 plan built from a GraphIR/lowered R1 GEMM program."""

    plan: ps.Plan
    normalized_layout: NormalizedLayout
    graph_ir: GraphIR
    lowered: LoweredProgram
    hw_config: HardwareConfig
    hw_geometry: ps.HwGeometry
    required_features: int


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
    normalized_layout: NormalizedLayout
    source_path: str | None = None
    pkg_path: str | None = None

    @property
    def required_features(self) -> int:
        return int(self.parsed.required_features)

    @property
    def plan_bytes(self) -> int:
        return int(len(self.pkg_bytes))

    @property
    def package_bytes(self) -> int:
        return int(len(self.pkg_bytes))


# Internal Builder Helpers -------------------------------------------------------------------------

def _span_accesses(tensor_desc: ps.TensorDesc, mode: int) -> tuple[ps.Access, ...]:
    return tuple(
        ps.Access(
            buffer_slot=int(span.buffer_slot),
            mode=int(mode),
            flags=0,
            byte_offset=int(span.byte_offset),
            byte_len=int(span.byte_len),
            reserved=0,
        )
        for span in tensor_desc.spans
    )


def _pack_desc_flags(
    *,
    accum_init: bool,
    accum_out: bool,
    per_channel: bool,
    op_mode: int,
    in_dtype: int,
    w_dtype: int,
    m_valid: int,
    out_dtype: int,
    fused_lut: bool = False,
    asym_w_zp: bool = False,
    modifier_flag: bool = False,
    spatial_im2col: bool = False,
) -> int:
    """Pack `HWTileDesc.flags` matching `litenpu_pack_flags_word` / `common.py` bitfields."""
    return (
        ((1 if accum_init else 0) << 0)
        | ((1 if accum_out else 0) << 1)
        | ((1 if per_channel else 0) << 2)
        | ((int(op_mode) & 0x1F) << 3)
        | ((int(in_dtype) & 0xF) << 8)
        | ((int(w_dtype) & 0xF) << 12)
        | ((int(m_valid) & 0xFF) << 16)
        | ((int(out_dtype) & 0xF) << 24)
        | ((1 if fused_lut else 0) << 28)
        | ((1 if asym_w_zp else 0) << 29)
        | ((1 if modifier_flag else 0) << 30)
        | ((1 if spatial_im2col else 0) << 31)
    )


def _pack_clamp_byte(value: int, out_dtype: int) -> int:
    """Clamp a numeric clamp bound and convert to its 8-bit hardware byte (matches C builder)."""
    val = int(value)
    if int(out_dtype) == int(DType.UINT8):
        return max(0, min(255, val)) & 0xFF
    clamped = max(-128, min(127, val))
    return clamped & 0xFF


def _pack_quant_cfg_word(
    *,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    out_dtype: int,
    reuse_epi: bool = False,
    sp_cache_reset: bool = False,
    tile_blocked_in: bool = False,
    reuse_lut: bool = False,
) -> int:
    """Pack `HWTileDesc.quant_cfg` matching `litenpu_pack_quant_cfg_word`."""
    return (
        (int(out_zp) & 0xFF)
        | ((_pack_clamp_byte(clamp_min, out_dtype) & 0xFF) << 8)
        | ((_pack_clamp_byte(clamp_max, out_dtype) & 0xFF) << 16)
        | ((1 if reuse_epi else 0) << 24)
        | ((1 if sp_cache_reset else 0) << 25)
        | ((1 if tile_blocked_in else 0) << 26)
        | ((1 if reuse_lut else 0) << 27)
    )


def _buffer_space_id(slot: int, *, where: str) -> int:
    idx = int(slot)
    if idx < 0 or idx >= len(BUFFER_SPACE_IDS):
        raise ValueError(f"{where}: buffer_slot {idx} has no R1 AddrSpaceID binding.")
    return int(BUFFER_SPACE_IDS[idx])


def _append_reloc(
    relocs: list[ps.Reloc],
    *,
    template_offset: int,
    field_offset: int,
    buffer_slot: int,
    bo_byte_offset: int,
) -> None:
    relocs.append(
        ps.Reloc(
            template_byte_offset=int(template_offset + field_offset),
            bo_slot=int(buffer_slot),
            bo_byte_offset=int(bo_byte_offset),
            width=int(ps.RelocWidth.W32),
            kind=int(ps.RelocKind.BASE_PLUS_OFFSET),
            flags=0,
        )
    )


# Public Plan Builder ------------------------------------------------------------------------------

def build_v6_plan_from_graph_ir(
    graph_ir: GraphIR,
    lowered: LoweredProgram,
    *,
    padded_row_align_bytes: int | None = None,
) -> BuiltV6Plan:
    """Build a deterministic validated v6 ``Plan`` from ``GraphIR`` + ``LoweredProgram``.

    Runs the explicit ``layout_normalize`` pass, emits canonical tensors/buffers,
    packed 32-byte GEMM ``ComputePayload`` records and 128-byte ``GemmParams`` blobs
    in ``CONSTANTS``, address-free real 64-byte ``HWTileDesc`` per-tile templates +
    32-bit ``BASE_PLUS_OFFSET`` relocations, tile-loop metadata (``pipe_depth=0``),
    explicit access entries, and hazard-derived waits with
    ``STEP_FLAG_EXPLICIT_DEPS`` set on every step.

    R1 template ordering is ``mt``-major/``nt``-minor: tile index
    ``mt * n_tiles + nt`` occupies template bytes ``[tile_index*64, +64)`` within the
    step's template range. The real hardware descriptor ignores ``tile_coord`` for
    plain GEMM (``tile_coord=0`` matching ``litenpu_cmd_builder.c``/``litenpu_runner.c``);
    tile coordinates are implicit in the per-tile address relocations/order.
    """
    if not isinstance(graph_ir, GraphIR):
        raise TypeError(f"graph_ir must be GraphIR, got {type(graph_ir).__name__}.")
    if not isinstance(lowered, LoweredProgram):
        raise TypeError(f"lowered must be LoweredProgram, got {type(lowered).__name__}.")
    normalized = layout_normalize(
        graph_ir,
        lowered,
        padded_row_align_bytes=padded_row_align_bytes,
    )
    hw_config = normalized.hw_config
    constants = bytearray(normalized.constants)
    templates = bytearray()
    relocs: list[ps.Reloc] = []
    draft_steps: list[ps.Step] = []
    n_buffers = len(normalized.buffers)
    assert n_buffers == BUFFER_SLOT_COUNT

    for nl in normalized.layers:
        # 32-byte generic GEMM ComputePayload stored inside CONSTANTS.
        payload = ps.ComputePayload(
            op_kind=int(pp.PAYLOAD_OP_KIND_GEMM),
            flags=int(nl.payload_flags),
            input_tensor=int(nl.input_tensor_index),
            input2_tensor=int(ps.GEMM_TENSOR_REF_NONE),
            weight_tensor=int(nl.weight_tensor_index),
            output_tensor=int(nl.output_tensor_index),
            epilogue_tensor=int(nl.epilogue_tensor_index),
            lut_tensor=int(ps.GEMM_TENSOR_REF_NONE),
            params_offset=int(nl.params_offset),
            params_size=int(pp.GEMM_PARAMS_BYTES),
            reserved0=0,
            reserved1=0,
        )
        payload_bytes = payload.pack()
        if len(payload_bytes) != COMPUTE_PAYLOAD_BYTES:
            raise ValueError("ComputePayload packing produced wrong byte length.")
        p_off = int(nl.payload_offset)
        if p_off + COMPUTE_PAYLOAD_BYTES > len(constants):
            raise ValueError(
                f"ComputePayload offset {p_off} out of CONSTANTS bounds {len(constants)}."
            )
        if any(constants[p_off:p_off + COMPUTE_PAYLOAD_BYTES]):
            raise ValueError(
                f"ComputePayload placeholder at CONSTANTS offset {p_off} is not zero before packing."
            )
        constants[p_off:p_off + COMPUTE_PAYLOAD_BYTES] = payload_bytes

        in_t = normalized.tensors[nl.input_tensor_index]
        w_t = normalized.tensors[nl.weight_tensor_index]
        out_t = normalized.tensors[nl.output_tensor_index]
        epi_t = normalized.tensors[nl.epilogue_tensor_index]
        for role, desc in (
            ("input", in_t), ("weight", w_t), ("output", out_t), ("epilogue", epi_t)
        ):
            if len(desc.spans) != 1:
                raise ValueError(
                    f"R1 layer '{nl.name}' {role} tensor must have exactly one memory span, "
                    f"got {len(desc.spans)}."
                )
        in_span = in_t.spans[0]
        w_span = w_t.spans[0]
        out_span = out_t.spans[0]
        epi_span = epi_t.spans[0]
        for role, span in (
            ("input", in_span), ("weight", w_span), ("output", out_span), ("epilogue", epi_span)
        ):
            if int(span.buffer_slot) >= n_buffers:
                raise ValueError(
                    f"R1 layer '{nl.name}' {role} span buffer_slot {span.buffer_slot} out of range."
                )

        # Per-tile real 64-byte `HWTileDesc` templates + 32-bit offset relocations.
        step_template_offset = len(templates)
        gparams = nl.gemm_params
        asym_w_zp = bool(int(gparams.flags) & int(pp.GEMM_PARAMS_FLAG_ASYM_WEIGHT_ZP))
        in_space = _buffer_space_id(int(in_span.buffer_slot), where=f"layer '{nl.name}' input")
        w_space = _buffer_space_id(int(w_span.buffer_slot), where=f"layer '{nl.name}' weight")
        epi_space = _buffer_space_id(int(epi_span.buffer_slot), where=f"layer '{nl.name}' epilogue")
        out_space = _buffer_space_id(int(out_span.buffer_slot), where=f"layer '{nl.name}' output")
        addr_space_cfg = int(pack_addr_space_cfg(
            in_space=int(in_space),
            weight_space=int(w_space),
            epi_space=int(epi_space),
            out_space=int(out_space),
            in2_space=int(AddrSpaceID.RAW),
            lut_space=int(AddrSpaceID.RAW),
            irq_fence=0,
            op_space_id=0,
            desc_opcode=int(DescOpcode.TILE),
        ))
        quant_cfg = _pack_quant_cfg_word(
            out_zp=int(nl.out_zp),
            clamp_min=int(nl.clamp_min),
            clamp_max=int(nl.clamp_max),
            out_dtype=int(nl.out_dtype),
            reuse_epi=False,
            sp_cache_reset=False,
            tile_blocked_in=False,
            reuse_lut=False,
        )
        for mt in range(int(nl.m_tiles)):
            for nt in range(int(nl.n_tiles)):
                tile_index = mt * int(nl.n_tiles) + nt
                m_eff = min(int(nl.tile_m), int(nl.m) - mt * int(nl.tile_m))
                n_eff = min(int(nl.tile_n), int(nl.n) - nt * int(nl.tile_n))
                if m_eff <= 0 or m_eff > 0xFF:
                    raise ValueError(
                        f"Layer '{nl.name}' tile ({mt},{nt}) effective M={m_eff} does not fit "
                        "8-bit HWTileDesc.flags.m_valid."
                    )
                if n_eff <= 0:
                    raise ValueError(f"Layer '{nl.name}' tile ({mt},{nt}) has invalid effective N={n_eff}.")
                flags = _pack_desc_flags(
                    accum_init=True,
                    accum_out=True,
                    per_channel=True,
                    op_mode=int(HWOpMode.GEMM),
                    in_dtype=int(nl.in_dtype),
                    w_dtype=int(nl.w_dtype),
                    m_valid=int(m_eff),
                    out_dtype=int(nl.out_dtype),
                    fused_lut=False,
                    asym_w_zp=bool(asym_w_zp),
                    modifier_flag=False,
                    spatial_im2col=False,
                )
                tpl = pp.TileTemplate(
                    flags=int(flags),
                    in_base=0,            # patched by 32-bit reloc @4
                    weight_base=0,        # patched by 32-bit reloc @8
                    epi_base=0,           # patched by 32-bit reloc @12
                    out_base=0,           # patched by 32-bit reloc @16
                    in_row_stride=int(in_t.row_stride_bytes),
                    out_row_stride=int(out_t.row_stride_bytes),
                    k_len=int(nl.k_padded),
                    quant_cfg=int(quant_cfg),
                    in2_base=0,
                    in2_stride=0,
                    spatial_cfg=0,
                    window_cfg=0,
                    pad_zp_cfg=0,
                    tile_coord=0,
                    addr_space_cfg=int(addr_space_cfg),
                )
                tile_off = len(templates)
                templates += tpl.pack()
                if len(templates) - tile_off != pp.TILE_TEMPLATE_BYTES:
                    raise ValueError("HWTileDesc template packing produced wrong byte length.")
                in_off = int(in_span.byte_offset) + mt * int(nl.tile_m) * int(in_t.row_stride_bytes)
                w_off = int(w_span.byte_offset) + nt * int(nl.tile_n) * int(w_t.row_stride_bytes)
                out_off = (
                    int(out_span.byte_offset)
                    + mt * int(nl.tile_m) * int(out_t.row_stride_bytes)
                    + nt * int(nl.tile_n)
                )
                epi_off = int(epi_span.byte_offset) + nt * int(nl.tile_n) * int(pp.EPILOGUE_RECORD_BYTES)
                _append_reloc(
                    relocs,
                    template_offset=tile_off,
                    field_offset=pp.HW_TILE_DESC_OFFSET_IN_BASE,
                    buffer_slot=int(in_span.buffer_slot),
                    bo_byte_offset=in_off,
                )
                _append_reloc(
                    relocs,
                    template_offset=tile_off,
                    field_offset=pp.HW_TILE_DESC_OFFSET_WEIGHT_BASE,
                    buffer_slot=int(w_span.buffer_slot),
                    bo_byte_offset=w_off,
                )
                _append_reloc(
                    relocs,
                    template_offset=tile_off,
                    field_offset=pp.HW_TILE_DESC_OFFSET_EPI_BASE,
                    buffer_slot=int(epi_span.buffer_slot),
                    bo_byte_offset=epi_off,
                )
                _append_reloc(
                    relocs,
                    template_offset=tile_off,
                    field_offset=pp.HW_TILE_DESC_OFFSET_OUT_BASE,
                    buffer_slot=int(out_span.buffer_slot),
                    bo_byte_offset=out_off,
                )
        step_template_size = len(templates) - step_template_offset
        if step_template_size != int(nl.tile_count) * pp.TILE_TEMPLATE_BYTES:
            raise ValueError(
                f"Layer '{nl.name}' template bytes {step_template_size} != tile_count * 64 "
                f"({nl.tile_count} * {pp.TILE_TEMPLATE_BYTES})."
            )

        # Byte-range accesses covering every read/write buffer the step touches.
        accesses: list[ps.Access] = []
        accesses.extend(_span_accesses(in_t, int(ps.AccessMode.READ)))
        accesses.extend(_span_accesses(w_t, int(ps.AccessMode.READ)))
        accesses.extend(_span_accesses(epi_t, int(ps.AccessMode.READ)))
        params_access_len = COMPUTE_PAYLOAD_BYTES + int(pp.GEMM_PARAMS_BYTES)
        if params_access_len > PARAMS_BLOCK_BYTES:
            raise ValueError("Params access range exceeds frozen params block size.")
        accesses.append(
            ps.Access(
                buffer_slot=BUFFER_SLOT_PARAMS,
                mode=int(ps.AccessMode.READ),
                flags=0,
                byte_offset=int(nl.payload_buffer_offset),
                byte_len=int(params_access_len),
                reserved=0,
            )
        )
        accesses.extend(_span_accesses(out_t, int(ps.AccessMode.WRITE)))
        if len(accesses) > int(ps.LP_MAX_ACCESS_PER_STEP):
            raise ValueError(
                f"Layer '{nl.name}' has {len(accesses)} accesses; limit is {ps.LP_MAX_ACCESS_PER_STEP}."
            )

        tile_loop = ps.TileLoop(
            tile_count=int(nl.tile_count),
            pipe_depth=0,
            stages=(
                ps.TileStage(
                    engine_id=int(ps.EngineId.TILE),
                    lag=0,
                    access=tuple(accesses),
                ),
            ),
        )
        draft_steps.append(
            ps.Step(
                kind=int(ps.StepKind.COMPUTE_HW),
                engine_id=int(ps.EngineId.TILE),
                flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
                payload_kind=int(ps.PayloadKind.GEMM),
                source_op_index=int(nl.source_op_index),
                name_ref=int(nl.name_ref),
                waits_on=(),
                access=tuple(accesses),
                payload_offset=int(nl.payload_offset),
                payload_size=int(COMPUTE_PAYLOAD_BYTES),
                template_offset=int(step_template_offset),
                template_size=int(step_template_size),
                tile_loop=tile_loop,
                reserved=0,
            )
        )

    # Derive static partial-order waits from access interval hazards.
    waits = ps.derive_waits_from_access(tuple(draft_steps))
    steps = tuple(replace(step, waits_on=tuple(int(w) for w in waits[idx])) for idx, step in enumerate(draft_steps))

    if len(relocs) > int(ps.LP_MAX_RELOCS):
        raise ValueError(f"Reloc count {len(relocs)} exceeds limit {ps.LP_MAX_RELOCS}.")
    if len(templates) > int(ps.LP_MAX_TEMPLATES_BYTES):
        raise ValueError(
            f"Templates bytes {len(templates)} exceed limit {ps.LP_MAX_TEMPLATES_BYTES}."
        )

    arena_bytes = int(normalized.buffers[BUFFER_SLOT_ARENA].size)
    num_inputs = len(normalized.input_names)
    num_outputs = len(normalized.output_names)
    plan = ps.Plan(
        tensors=normalized.tensors,
        steps=steps,
        buffers=normalized.buffers,
        relocs=tuple(relocs),
        names=normalized.names,
        templates=bytes(templates),
        constants=bytes(constants),
        num_inputs=int(num_inputs),
        num_outputs=int(num_outputs),
        num_io=int(num_inputs + num_outputs),
        total_arena_bytes=int(arena_bytes),
        total_onchip_bytes=0,
        workspace_bytes=int(normalized.workspace_bytes),
        max_pipe_depth=0,
        tile_count_total=int(normalized.total_tile_count),
        diagnostics_flags=0,
        source_op_count=len(normalized.layers),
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
    )


def build_v6_plan_from_compiled(
    compiled: Any,
    *,
    padded_row_align_bytes: int | None = None,
) -> BuiltV6Plan:
    """Build a v6 ``Plan`` from a v5 ``CompiledPackage``-like object (GraphIR + LoweredProgram)."""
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
    n = len(parsed.steps)
    closure = ps.effective_dependency_closure(parsed.steps)
    total_pairs = n * (n - 1) // 2
    overlappable = 0
    for j in range(n):
        for i in range(j):
            if i not in closure[j]:
                overlappable += 1
    overlap_potential_ratio = (
        (float(overlappable) / float(total_pairs)) if total_pairs > 0 else 0.0
    )
    dependency_edges = sum(len(s.waits_on) for s in parsed.steps)
    explicit_steps = sum(
        1 for s in parsed.steps if (int(s.flags) & int(ps.STEP_FLAG_EXPLICIT_DEPS)) != 0
    )
    empty_wait_steps = sum(1 for s in parsed.steps if len(s.waits_on) == 0)
    tile_loop_steps = sum(1 for s in parsed.steps if s.tile_loop.active)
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
        dependency_edges=int(dependency_edges),
        total_step_pairs=int(total_pairs),
        overlappable_step_pairs=int(overlappable),
        overlap_potential_ratio=float(overlap_potential_ratio),
        explicit_dep_steps=int(explicit_steps),
        empty_wait_steps=int(empty_wait_steps),
        tile_loop_steps=int(tile_loop_steps),
        template_step_count=int(template_step_count),
    )


def _build_metadata(
    built: BuiltV6Plan,
    parsed: ps.ParsedPackage,
    stats: PlanStats,
    *,
    source_path: str | None = None,
) -> dict[str, Any]:
    nl = built.normalized_layout
    hdr = nl.constants_header
    geom = built.hw_geometry
    role_to_constants = {
        "weights": (int(hdr.weights_offset), int(hdr.weights_size)),
        "epilogue": (int(hdr.epilogue_offset), int(hdr.epilogue_size)),
        "params": (int(hdr.params_offset), int(hdr.params_size)),
    }
    buffers_meta: list[dict[str, Any]] = []
    for role, buf in zip(nl.buffer_roles, nl.buffers):
        c_off, c_size = role_to_constants.get(role, (None, None))
        space_id = int(BUFFER_SPACE_IDS[int(buf.slot)])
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
    layers_meta = [
        {
            "layer_index": int(l.layer_index),
            "source_op_index": int(l.source_op_index),
            "name": str(l.name),
            "tensor_name": str(l.tensor_name),
            "m": int(l.m),
            "n": int(l.n),
            "k": int(l.k),
            "m_padded": int(l.m_padded),
            "n_padded": int(l.n_padded),
            "k_padded": int(l.k_padded),
            "m_tiles": int(l.m_tiles),
            "n_tiles": int(l.n_tiles),
            "k_tiles": int(l.k_tiles),
            "tile_count": int(l.tile_count),
            "tile_m": int(l.tile_m),
            "tile_n": int(l.tile_n),
            "tile_k": int(l.tile_k),
            "simd_k": int(l.simd_k),
            "input_tensor_index": int(l.input_tensor_index),
            "weight_tensor_index": int(l.weight_tensor_index),
            "epilogue_tensor_index": int(l.epilogue_tensor_index),
            "output_tensor_index": int(l.output_tensor_index),
            "payload_offset": int(l.payload_offset),
            "params_offset": int(l.params_offset),
            "payload_buffer_offset": int(l.payload_buffer_offset),
            "params_buffer_offset": int(l.params_buffer_offset),
            "weight_constants_offset": int(l.weight_constants_offset),
            "weight_bytes": int(l.weight_bytes),
            "epilogue_constants_offset": int(l.epilogue_constants_offset),
            "epilogue_count": int(l.epilogue_count),
            "weight_scale_ref": int(l.weight_scale_ref),
            "weight_zp_ref": int(l.weight_zp_ref),
            "in_scale_ref": int(l.in_scale_ref),
            "out_scale_ref": int(l.out_scale_ref),
            "payload_flags": int(l.payload_flags),
            "gemm_params": l.gemm_params.to_dict(),
        }
        for l in nl.layers
    ]
    source_kind = "onnx_path" if source_path is not None else "onnx_model_or_graph_ir"
    metadata: dict[str, Any] = {
        "schema": "litenpu_v6_plan_metadata_v1",
        "source": {
            "kind": source_kind,
            "path": source_path,
            "graph_name": str(nl.graph_name),
            "num_layers": len(nl.layers),
            "num_inputs": len(nl.input_names),
            "num_outputs": len(nl.output_names),
        },
        "graph_name": str(nl.graph_name),
        "num_layers": len(nl.layers),
        "layer_names": [str(l.name) for l in nl.layers],
        "input_names": list(nl.input_names),
        "output_names": list(nl.output_names),
        "input_tensor_indices": list(nl.input_tensor_indices),
        "output_tensor_indices": list(nl.output_tensor_indices),
        "tensor_names": list(nl.tensor_names),
        "tensor_roles": list(nl.tensor_roles),
        "names": list(parsed.names),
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
        "buffer_space_ids": [int(s) for s in BUFFER_SPACE_IDS],
        "buffer_role_space_ids": {str(k): int(v) for k, v in pp.BUFFER_ROLE_SPACE_IDS.items()},
        "template_format": {
            "kind": "HWTileDesc",
            "bytes": int(pp.HW_TILE_DESC_BYTES),
            "struct_format": str(pp.HW_TILE_DESC_FMT),
            "reloc_width_bits": 32,
            "reloc_kind": "BASE_PLUS_OFFSET",
            "reloc_fields": [name for name, _off in pp.TILE_TEMPLATE_RELOC_FIELDS],
            "tile_order": "mt_major_nt_minor",
        },
        "buffers": buffers_meta,
        "constants_header": hdr.to_dict(),
        "layers": layers_meta,
        "overlap_stats": stats.overlap_stats,
        "stats": stats.to_dict(),
    }
    return metadata


def serialize_v6_plan(
    built: BuiltV6Plan,
    *,
    source_path: str | None = None,
) -> V6CompileResult:
    """Serialize ``BuiltV6Plan`` into a validated deterministic v6 package + result."""
    if not isinstance(built, BuiltV6Plan):
        raise TypeError(f"Expected BuiltV6Plan, got {type(built).__name__}.")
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
) -> V6CompileResult:
    """Compile an ONNX QDQ GEMM model into a deterministic validated v6 package.

    Uses the existing frontend/lowering only as input and leaves the v5 packer,
    parser, and emulator outputs untouched. Supported coverage for Phase 3A R1 is
    GEMM-only INT8/UINT8 graphs (e.g. ``micro_gemm_odd_m1`` with
    ``HardwareConfig(features=HWFeature.CORE_BASE)``).
    """
    if not isinstance(hw_config, HardwareConfig):
        raise TypeError(f"hw_config must be HardwareConfig, got {type(hw_config).__name__}.")
    graph_ir = extract_onnx_qdq_graph(onnx_path_or_model)
    lowered = lower_graph_ir(graph_ir, hw_config=hw_config)
    built = build_v6_plan_from_graph_ir(
        graph_ir,
        lowered,
        padded_row_align_bytes=padded_row_align_bytes,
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
    """Alias wrapper around ``compile_onnx_to_v6_package`` for Phase 3A R1 callers."""
    return compile_onnx_to_v6_package(onnx_path_or_model, hw_config=hw_config, **kwargs)


# Buffer-Slot / AddrSpaceID Binding Helper ---------------------------------------------------------

def buffer_space_bindings() -> tuple[dict[str, Any], ...]:
    """Return the deterministic R1 buffer-slot -> real ``AddrSpaceID`` binding metadata table.

    Each entry maps a plan buffer slot/role to the ``AddrSpaceID`` used in R1 ``HWTileDesc``
    templates (``addr_space_cfg``). Runtime address binding loads ``BASE_REG[space_id]`` with
    that slot's 64-bit BO base; ``lp_reloc_t`` entries then patch 32-bit offsets relative to
    that bound base window (``bo_bases[slot] + bo_byte_offset``).
    """
    out: list[dict[str, Any]] = []
    for slot, role in enumerate(BUFFER_ROLES):
        space_id = int(BUFFER_SPACE_IDS[slot])
        out.append({
            "slot": int(slot),
            "role": str(role),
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
    "serialize_v6_plan",
    "compile_onnx_to_v6_package",
    "build_v6_package_from_onnx",
    "compute_plan_stats",
    "BUFFER_SPACE_IDS",
    "buffer_space_bindings",
    "plan_budget_breakdown",
    "plan_budget_bytes",
]
