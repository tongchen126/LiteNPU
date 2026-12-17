#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Immutable lowering pass context, diagnostics records, and explicit pass protocol (Phase 4).

This module owns the value types shared by the explicit ``compiler/passes/*`` pipeline:

  * :class:`LoweringContext` -- frozen target/geometry/capability/diagnostic/provenance state
    threaded explicitly through every pass (no module-level mutable state).
  * :class:`PassDiagnosticRecord` / :class:`PassDiagnostics` -- deterministic, JSON-serializable
    per-pass and aggregate diagnostics (counts/notes/reason counts only; no derived ratios).
  * :class:`LoweringIR` -- immutable-style lowering graph/planning snapshot passed between passes.
  * ``normalize_pass_outcome`` / :class:`PassStage` -- pass protocol helpers accepting
    ``(ir, ctx) -> (ir, diagnostic[, ctx])``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, TypeVar

from litenpu.common import (
    AddrSpaceID,
    DType,
    HWFeature,
    HardwareConfig,
    OpType,
)
from litenpu.compiler.geometry import GeometryRules, geometry_for_hw
from litenpu.compiler.ir import (
    GraphIR,
    LayerIR,
    SOURCE_OP_INDEX_NONE,
    TensorIR,
)


T = TypeVar("T")

# Provenance policy documented on `LoweredProgram` and passed to WP3:
#   * Original GraphIR layer i maps to `source_op_index = i`.
#   * Post-LUT fused layers keep the base producer's `source_op_index` (the consumed LUT ordinal
#     is represented in folded preprocessing diagnostics).
#   * Decomposed `CONV_TRANSPOSE2D` sub-layers inherit the originating `source_op_index`.
#   * Compiler-inserted layout layers (entry PAD fallback / transformer stride PAD) carry
#     `SOURCE_OP_INDEX_NONE` (`0xFFFF`) because they have no originating ONNX source operator.
SOURCE_OP_PROVENANCE_POLICY = (
    "original_graphir_ordinal; fused_lut_keeps_producer; "
    "conv_transpose_decomposition_inherits_source; "
    "inserted_layout_layers_use_SOURCE_OP_INDEX_NONE(0xFFFF)"
)


def as_name_tuple(names: str | list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Normalize a single tensor name or sequence of tensor names to a tuple."""
    return (names,) if isinstance(names, str) else tuple(names)


# Immutable Mapping Helpers ------------------------------------------------------------------------

def freeze_mapping(mapping: Mapping[str, T]) -> Mapping[str, T]:
    """Return a read-only `MappingProxyType` snapshot of `mapping` (no shared mutable dict)."""
    if isinstance(mapping, MappingProxyType):
        return mapping
    return MappingProxyType(dict(mapping))


def _empty_mapping() -> Mapping[str, Any]:
    return MappingProxyType({})


# Canonical Arena/Prepack Metadata Records ---------------------------------------------------------

@dataclass(frozen=True)
class ArenaAllocation:
    """Static byte interval `[offset, offset + size_bytes)` assigned to a tensor in DDR or On-Chip arena."""
    name:       str
    offset:     int
    size_bytes: int
    first_step: int
    last_step:  int
    onchip:     bool = False
    space_id:   int  = int(AddrSpaceID.ARENA)

    @property
    def end_offset(self) -> int:
        return int(self.offset) + int(self.size_bytes)


@dataclass(frozen=True)
class EntryPrepackSpec:
    """Canonical entry input-prepack metadata for a padded spatial/linear entry tensor."""
    logical_channels:  int
    padded_channels:   int
    pad_value:         int   # Raw byte fill for trailing channels (input zero-point).
    logical_bytes:     int
    row_stride_bytes:  int

    @property
    def rows(self) -> int:
        if self.logical_channels <= 0:
            return 0
        return int(self.logical_bytes) // int(self.logical_channels)

    @property
    def storage_bytes(self) -> int:
        return self.rows * int(self.row_stride_bytes)


# Pass Diagnostics --------------------------------------------------------------------------------

def count_layer_ops(layers: Iterable[Any]) -> tuple[tuple[str, int], ...]:
    """Return deterministic sorted `((OP_NAME, count), ...)` for layers/descriptors."""
    counts: dict[str, int] = {}
    for item in layers:
        raw_op = getattr(item, "op_type", item)
        if isinstance(raw_op, OpType):
            name = raw_op.name
        else:
            try:
                name = OpType(int(raw_op)).name
            except (TypeError, ValueError):
                name = str(raw_op)
        counts[name] = counts.get(name, 0) + 1
    return tuple(sorted(counts.items(), key=lambda kv: kv[0]))


def _sorted_count_tuple(values: Iterable[tuple[str, int]]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted(((str(k), int(v)) for k, v in values), key=lambda kv: kv[0]))


def _sorted_str_tuple(values: Iterable[Any]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(((str(k), str(v)) for k, v in values), key=lambda kv: kv[0]))


@dataclass(frozen=True)
class PassDiagnosticRecord:
    """Deterministic per-pass diagnostic record (counts/notes only, no derived ratios)."""
    pass_name:           str
    input_count:         int = 0
    output_count:        int = 0
    input_tensor_count:  int = 0
    output_tensor_count: int = 0
    op_counts:           tuple[tuple[str, int], ...] = ()
    fallback_count:      int = 0
    reason_counts:       tuple[tuple[str, int], ...] = ()
    notes:               tuple[str, ...] = ()
    metadata:            tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "input_count", "output_count", "input_tensor_count",
            "output_tensor_count", "fallback_count",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
        object.__setattr__(
            self, "op_counts",
            tuple((str(k), int(v)) for k, v in sorted(self.op_counts, key=lambda kv: str(kv[0]))),
        )
        object.__setattr__(
            self, "reason_counts",
            tuple((str(k), int(v)) for k, v in sorted(self.reason_counts, key=lambda kv: str(kv[0]))),
        )
        object.__setattr__(self, "notes", tuple(str(n) for n in self.notes))
        object.__setattr__(self, "metadata", _sorted_str_tuple(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "pass":                str(self.pass_name),
            "input_count":         int(self.input_count),
            "output_count":        int(self.output_count),
            "input_tensor_count":  int(self.input_tensor_count),
            "output_tensor_count": int(self.output_tensor_count),
            "op_counts":           {k: int(v) for k, v in self.op_counts},
            "fallback_count":      int(self.fallback_count),
            "reason_counts":       {k: int(v) for k, v in self.reason_counts},
            "notes":               list(self.notes),
            "metadata":            {k: v for k, v in self.metadata},
        }


@dataclass(frozen=True)
class PassDiagnostics:
    """Immutable aggregate diagnostics for an explicit lowering pipeline run."""
    records: tuple[PassDiagnosticRecord, ...] = ()

    def appended(self, record: PassDiagnosticRecord) -> "PassDiagnostics":
        if not isinstance(record, PassDiagnosticRecord):
            raise TypeError(f"Expected PassDiagnosticRecord, got {type(record).__name__}.")
        return PassDiagnostics(records=self.records + (record,))

    @property
    def pass_names(self) -> tuple[str, ...]:
        return tuple(r.pass_name for r in self.records)

    def by_name(self, pass_name: str) -> PassDiagnosticRecord | None:
        for record in self.records:
            if record.pass_name == pass_name:
                return record
        return None

    @property
    def total_fallback_count(self) -> int:
        return sum(int(r.fallback_count) for r in self.records)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "passes":         [r.to_dict() for r in self.records],
            "pass_count":     len(self.records),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False, separators=(",", ":"))


def make_pass_diagnostic(
    pass_name: str,
    *,
    input_layers: Iterable[Any] = (),
    output_layers: Iterable[Any] = (),
    input_tensors: Mapping[str, Any] | Iterable[str] | None = None,
    output_tensors: Mapping[str, Any] | Iterable[str] | None = None,
    op_counts: Iterable[tuple[str, int]] | None = None,
    fallback_count: int = 0,
    reason_counts: Iterable[tuple[str, int]] = (),
    notes: Iterable[str] = (),
    metadata: Iterable[tuple[str, str]] = (),
) -> PassDiagnosticRecord:
    """Build a `PassDiagnosticRecord` with deterministic sorted counts."""
    in_layers  = tuple(input_layers)
    out_layers = tuple(output_layers)
    in_tensors = () if input_tensors is None else tuple(input_tensors)
    out_tensors = () if output_tensors is None else tuple(output_tensors)
    op_counts_t = count_layer_ops(out_layers) if op_counts is None else _sorted_count_tuple(op_counts)
    return PassDiagnosticRecord(
        pass_name           = str(pass_name),
        input_count         = len(in_layers),
        output_count        = len(out_layers),
        input_tensor_count  = len(in_tensors),
        output_tensor_count = len(out_tensors),
        op_counts           = op_counts_t,
        fallback_count      = int(fallback_count),
        reason_counts       = _sorted_count_tuple(reason_counts),
        notes               = tuple(str(n) for n in notes),
        metadata            = _sorted_str_tuple(metadata),
    )


# Lowering Context ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class LoweringContext:
    """Immutable target/geometry/diagnostics/provenance state threaded explicitly across passes."""
    hw_config:         HardwareConfig
    geometry:          GeometryRules
    feature_mask:      HWFeature
    allow_tile_blocked: bool = True
    allow_pad64:        bool = True
    fold_identity_layout: bool = True
    diagnostics:        PassDiagnostics = field(default_factory=PassDiagnostics)
    reserved_names:     tuple[str, ...] = ()
    layer_provenance:   tuple[tuple[str, int], ...] = ()
    source_op_count:    int = 0

    @classmethod
    def create(
        cls,
        hw_config: HardwareConfig,
        *,
        allow_tile_blocked: bool = True,
        allow_pad64: bool = True,
        fold_identity_layout: bool = True,
    ) -> "LoweringContext":
        if not isinstance(hw_config, HardwareConfig):
            raise TypeError(f"hw_config must be HardwareConfig, got {type(hw_config).__name__}.")
        hw_config.validate()
        geometry = geometry_for_hw(hw_config)
        feature_mask = HWFeature.parse(hw_config.feature_mask)
        return cls(
            hw_config          = hw_config,
            geometry           = geometry,
            feature_mask       = feature_mask,
            allow_tile_blocked = bool(allow_tile_blocked),
            allow_pad64        = bool(allow_pad64),
            fold_identity_layout = bool(fold_identity_layout),
        )

    # Capability / geometry queries ------------------------------------------------------------
    def has_feature(self, feature: HWFeature | int) -> bool:
        mask = int(self.feature_mask)
        bit = int(feature)
        return (mask & bit) == bit

    @property
    def tile_m(self) -> int:
        return int(self.geometry.tile_m)

    @property
    def tile_n(self) -> int:
        return int(self.geometry.tile_n)

    @property
    def tile_k(self) -> int:
        return int(self.geometry.tile_k)

    @property
    def simd_k(self) -> int:
        return int(self.geometry.simd_k)

    @property
    def lanes_n(self) -> int:
        return int(self.geometry.lanes_n)

    @property
    def dma_bus_width(self) -> int:
        return int(self.geometry.dma_bus_width)

    @property
    def dma_bytes(self) -> int:
        return int(self.geometry.dma_bytes)

    @property
    def align_bytes(self) -> int:
        return int(self.geometry.align_bytes)

    def align(self, value: int, alignment: int | None = None) -> int:
        return self.geometry.align(value, alignment=alignment)

    # Immutable state updates ------------------------------------------------------------------
    def with_diagnostic(self, record: PassDiagnosticRecord) -> "LoweringContext":
        return replace(self, diagnostics=self.diagnostics.appended(record))

    def with_provenance(
        self,
        entries: Iterable[tuple[str, int]],
        *,
        source_op_count: int | None = None,
    ) -> "LoweringContext":
        prov = tuple(sorted(((str(k), int(v)) for k, v in entries), key=lambda kv: kv[0]))
        count = self.source_op_count if source_op_count is None else int(source_op_count)
        return replace(self, layer_provenance=prov, source_op_count=count)

    def allocate_name(self, base: str) -> tuple[str, "LoweringContext"]:
        """Deterministically reserve a unique layer/tensor name and return the updated context."""
        raw = str(base)
        used = set(self.reserved_names)
        if raw not in used:
            new_ctx = replace(self, reserved_names=self.reserved_names + (raw,))
            return raw, new_ctx
        idx = 1
        while True:
            cand = f"{raw}_{idx}"
            if cand not in used:
                new_ctx = replace(self, reserved_names=self.reserved_names + (cand,))
                return cand, new_ctx
            idx += 1

    def lookup_provenance(self, layer_name: str) -> int:
        for name, idx in self.layer_provenance:
            if name == layer_name:
                return int(idx)
        return SOURCE_OP_INDEX_NONE


# Immutable-Style Lowering IR ----------------------------------------------------------------------

@dataclass(frozen=True)
class LoweringIR:
    """Immutable-style graph/planning snapshot passed between lowering passes.

    Tensor/layer objects are replaced (never mutated in place) by passes; mappings are
    read-only `MappingProxyType` views and root sets are frozen.
    """
    graph_name:            str
    layers:                tuple[LayerIR, ...]
    tensors:               Mapping[str, TensorIR]
    input_names:           tuple[str, ...]
    output_names:          tuple[str, ...]
    entry_prepack_specs:   Mapping[str, EntryPrepackSpec] = field(default_factory=_empty_mapping)
    prepacked_input_roots: frozenset[str] = frozenset()
    alias_parent:          Mapping[str, str] = field(default_factory=_empty_mapping)
    reshaped_roots:        frozenset[str] = frozenset()
    strided_roots:         frozenset[str] = frozenset()
    tile_blocked_roots:    frozenset[str] = frozenset()
    pad64_roots:           frozenset[str] = frozenset()
    arena_plan:            Mapping[str, ArenaAllocation] = field(default_factory=_empty_mapping)
    arena_bytes:           int = 0
    scratch_offset:        int = 0
    scratch_bytes:         int = 0
    onchip_bytes_used:     int = 0
    layer_source_op_indices: tuple[int, ...] = ()
    source_op_count:       int = 0
    # Graph/IO metadata carried into the final program emitter.
    input_name:            str = ""
    output_name:           str = ""
    input_binding_names:   tuple[str, ...] = ()
    output_binding_names:  tuple[str, ...] = ()
    input_nchw_shape:      tuple[int, ...] = ()
    output_shape:          tuple[int, ...] = ()
    input_scale:           float = 1.0
    input_zp:              int = 0
    output_scale:          float = 1.0
    output_zp:             int = 0
    input_dtype:           DType = DType.INT8
    output_dtype:          DType = DType.INT8
    input_bytes:           int = 0
    output_bytes:          int = 0

    def tensor_copy(self) -> dict[str, TensorIR]:
        return dict(self.tensors)

    def layer_list(self) -> list[LayerIR]:
        return list(self.layers)


def make_lowering_ir(
    *,
    graph_name: str,
    layers: Iterable[LayerIR],
    tensors: Mapping[str, TensorIR],
    input_names: Iterable[str],
    output_names: Iterable[str],
    **kwargs: Any,
) -> LoweringIR:
    """Construct a `LoweringIR` freezing all mapping/set fields into immutable snapshots."""
    layer_tuple = tuple(layers)
    frozen_kwargs = dict(kwargs)
    for key in (
        "entry_prepack_specs", "alias_parent", "arena_plan",
    ):
        if key in frozen_kwargs and frozen_kwargs[key] is not None:
            frozen_kwargs[key] = freeze_mapping(frozen_kwargs[key])
    for key in (
        "prepacked_input_roots", "reshaped_roots", "strided_roots",
        "tile_blocked_roots", "pad64_roots",
    ):
        if key in frozen_kwargs and frozen_kwargs[key] is not None:
            frozen_kwargs[key] = frozenset(frozen_kwargs[key])
    for key in ("input_names", "output_names", "input_binding_names", "output_binding_names"):
        if key in frozen_kwargs and frozen_kwargs[key] is not None:
            frozen_kwargs[key] = tuple(frozen_kwargs[key])
    if "layer_source_op_indices" not in frozen_kwargs:
        frozen_kwargs["layer_source_op_indices"] = tuple(
            int(getattr(ly, "source_op_index", SOURCE_OP_INDEX_NONE)) for ly in layer_tuple
        )
    return LoweringIR(
        graph_name   = str(graph_name),
        layers       = layer_tuple,
        tensors      = freeze_mapping(tensors),
        input_names  = tuple(input_names),
        output_names = tuple(output_names),
        **frozen_kwargs,
    )


# Pass Protocol ------------------------------------------------------------------------------------

PassOutcome = (
    tuple[Any, PassDiagnosticRecord] |
    tuple[Any, PassDiagnosticRecord, LoweringContext]
)


@dataclass(frozen=True)
class PassStage:
    """Named pass stage exposing the canonical `(ir, ctx)` protocol."""
    name:  str
    apply: Callable[[Any, LoweringContext], PassOutcome]

    def __post_init__(self) -> None:
        if not callable(self.apply):
            raise TypeError(f"Pass stage {self.name!r} apply must be callable.")


def normalize_pass_outcome(
    result: Any,
    ctx: LoweringContext,
) -> tuple[Any, PassDiagnosticRecord, LoweringContext]:
    """Validate a pass return value `(ir, diag[, ctx])` and return `(ir, diag, ctx)`."""
    if not isinstance(result, tuple) or len(result) not in (2, 3):
        raise TypeError(
            "Pass result must be a tuple `(ir, PassDiagnosticRecord[, LoweringContext])`, "
            f"got {type(result).__name__}."
        )
    new_ir = result[0]
    diag = result[1]
    if not isinstance(diag, PassDiagnosticRecord):
        raise TypeError(
            f"Pass diagnostic must be PassDiagnosticRecord, got {type(diag).__name__}."
        )
    new_ctx = result[2] if len(result) == 3 else ctx
    if not isinstance(new_ctx, LoweringContext):
        raise TypeError(f"Pass context must be LoweringContext, got {type(new_ctx).__name__}.")
    return new_ir, diag, new_ctx


__all__ = [
    "ArenaAllocation",
    "EntryPrepackSpec",
    "LoweringContext",
    "LoweringIR",
    "PassDiagnosticRecord",
    "PassDiagnostics",
    "PassOutcome",
    "PassStage",
    "SOURCE_OP_PROVENANCE_POLICY",
    "as_name_tuple",
    "count_layer_ops",
    "freeze_mapping",
    "make_lowering_ir",
    "make_pass_diagnostic",
    "normalize_pass_outcome",
]
