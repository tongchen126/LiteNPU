#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Canonical normalized v6 plan IR produced by the full ``layout_normalize`` pass.

``NormalizedPlan`` freezes every tensor layout/quant/spans, buffer slot, per-op
step classification/payload reference, IO binding record, and the complete LCP2
``CONSTANTS`` byte image.  ``plan_builder`` / ``plan_emitter`` (WP3B) consume
this IR to emit real ``HWTileDesc`` templates, relocations, waits and the final
``ExecutionPlan`` without re-deriving layout or geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from litenpu.common import HardwareConfig, LayerDesc
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps


@dataclass(frozen=True)
class NormalizedStep:
    """Frozen normalization record for one lowered layer / plan step."""

    layer_index: int
    source_op_index: int
    name: str
    name_ref: int
    op_type: int
    step_kind: int
    engine_id: int
    payload_kind: int
    payload_offset: int
    payload_size: int
    op_record: pp.OpRecord
    layer_desc: LayerDesc

    input_tensor_indices: tuple[int, ...]
    input_spans: tuple[ps.MemorySpan, ...]
    input2_tensor_index: int | None
    output_tensor_index: int
    weight_tensor_index: int
    epilogue_tensor_index: int

    in_row_stride_bytes: int
    out_row_stride_bytes: int
    in2_row_stride_bytes: int
    in_arena_offset: int
    in2_arena_offset: int
    out_arena_offset: int

    input_span: ps.MemorySpan | None
    input2_span: ps.MemorySpan | None
    output_span: ps.MemorySpan
    weight_span: ps.MemorySpan
    epilogue_span: ps.MemorySpan
    payload_span: ps.MemorySpan

    accesses: tuple[ps.Access, ...]
    is_gemm_payload: bool
    gemm_params: pp.GemmParams | None
    gemm_payload_offset: int
    gemm_params_offset: int
    gemm_canonical_weight_offset: int
    gemm_canonical_weight_bytes: int
    gemm_canonical_epilogue_offset: int
    gemm_canonical_epilogue_count: int

    weight_hw_offset: int
    weight_hw_bytes: int
    epilogue_hw_offset: int
    epilogue_hw_bytes: int

    # Additive in-memory metadata for ADR-0026 standalone pure-HW COPY_2D ONCHIP staging
    # steps (zero v6 wire/schema byte changes).
    is_staging_copy: bool = False
    staging_direction: str = ""
    staging_root_name: str = ""
    staging_copy_spec: Any = None

    @property
    def is_hw(self) -> bool:
        return int(self.step_kind) == int(ps.StepKind.COMPUTE_HW)

    @property
    def has_input2(self) -> bool:
        return self.input2_tensor_index is not None

    @property
    def is_staging_copy_in(self) -> bool:
        return bool(self.is_staging_copy and self.staging_direction == "copy_in")

    @property
    def is_staging_copy_out(self) -> bool:
        return bool(self.is_staging_copy and self.staging_direction == "copy_out")


@dataclass(frozen=True)
class NormalizedPlan:
    """Immutable canonical v6 layout/payload normalization result."""

    graph_name: str
    hw_config: HardwareConfig
    hw_geometry: ps.HwGeometry
    required_features: int

    buffers: tuple[ps.BufferSlot, ...]
    buffer_roles: tuple[str, ...]
    tensors: tuple[ps.TensorDesc, ...]
    tensor_names: tuple[str, ...]
    tensor_roles: tuple[str, ...]
    names: tuple[str, ...]

    steps: tuple[NormalizedStep, ...]
    io_records: tuple[pp.V6IoRecord, ...]
    constants: bytes
    constants_header: pp.ConstantsHeader

    arena_bytes: int
    workspace_bytes: int
    total_onchip_bytes: int
    total_tile_count: int

    input_tensor_indices: tuple[int, ...]
    output_tensor_indices: tuple[int, ...]
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    source_op_count: int

    # Additive metadata for diagnostics/tests (not required by the plan wire schema).
    layout_warnings: tuple[str, ...] = ()
    tile_blocked_tensor_names: tuple[str, ...] = ()
    # DDR arena buffer slot (`4` canonical, `6` optional sibling when slot 4 is ONCHIP).
    arena_ddr_slot: int = 4
    # Additive ADR-0026 placement & standalone COPY_2D staging metadata (in-memory only).
    activation_placement: Any = None
    staging_copy_specs: tuple[Any, ...] = ()
    staging_step_indices: tuple[int, ...] = ()

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def record_count(self) -> int:
        return int(self.constants_header.record_count)

    @property
    def constants_bytes(self) -> int:
        return len(self.constants)

    @property
    def io_record_count(self) -> int:
        return len(self.io_records)

    @property
    def gemm_steps(self) -> tuple[NormalizedStep, ...]:
        return tuple(s for s in self.steps if s.is_gemm_payload)

    @property
    def staging_steps(self) -> tuple[NormalizedStep, ...]:
        return tuple(self.steps[idx] for idx in self.staging_step_indices)

    @property
    def staging_copy_in_steps(self) -> tuple[NormalizedStep, ...]:
        return tuple(s for s in self.staging_steps if s.is_staging_copy_in)

    @property
    def staging_copy_out_steps(self) -> tuple[NormalizedStep, ...]:
        return tuple(s for s in self.staging_steps if s.is_staging_copy_out)

    def tensor_by_name(self, name: str) -> tuple[int, ps.TensorDesc]:
        idx = self.tensor_names.index(str(name))
        return idx, self.tensors[idx]

    def step_by_layer_name(self, name: str) -> NormalizedStep:
        for step in self.steps:
            if step.name == str(name):
                return step
        raise KeyError(name)


# Canonical alias used by some Phase 4 design notes.
NormalizedPlanIR = NormalizedPlan


__all__ = [
    "NormalizedStep",
    "NormalizedPlan",
    "NormalizedPlanIR",
]
