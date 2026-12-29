#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""v6-only `litenpu_pkg.bin` packer, parser wrapper, C header exporter, metadata, and compile helper.

The compiler emits only the Phase 4 v6 single-plan package format (``PKG_V6`` header +
section directory, validated by :mod:`litenpu.compiler.plan_schema`, with an LCP2
``CONSTANTS`` directory built by :mod:`litenpu.compiler.layout_normalize` / ``plan_builder``).
Legacy/unknown package ABI versions (v4/v5/other) are rejected deterministically before
payload parsing with ``PackageParseError`` carrying ``code_name == "BAD_ABI"``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
from typing import Any, Mapping, Sequence

import onnx

from litenpu.common import (
    AddrSpaceID,
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    IO_LAYOUT_NCL,
    IO_LAYOUT_NCHW,
    IO_LAYOUT_RAW,
    IO_PREPACK_KIND_NAMES,
    IO_PREPACK_NONE,
    DType,
    HWFeature,
    HardwareConfig,
    LayerDesc,
    LayerFlags,
    OpType,
    align_up,
    dtype_element_bytes,
    io_binding_logical_channels,
    io_binding_logical_rows,
    io_binding_requires_prepack,
    io_binding_storage_bytes,
)
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps
from litenpu.compiler.compiler_diagnostics import (
    build_compile_diagnostics,
    build_constraints_summary,
    compute_padded_op_stats,
)
from litenpu.compiler.frontend_onnx import extract_onnx_qdq_graph
from litenpu.compiler.geometry import validate_geometry
from litenpu.compiler.ir import GraphIR
from litenpu.compiler.layout_normalize import BUFFER_SLOT_ARENA, buffer_slot_space_id
from litenpu.compiler.lowering import LoweredProgram, lower_graph_ir_with_diagnostics
from litenpu.compiler.passes.activation_placement import (
    ActivationPlacementPlan,
    ActivationPlacementPolicy,
)
from litenpu.compiler.plan_builder import (
    DEFAULT_MAX_K_CHUNK,
    BuiltV6Plan,
    PlanStats,
    build_v6_plan_from_graph_ir,
    buffer_space_bindings,
    compute_plan_stats,
    plan_budget_breakdown,
    resolve_internal_tile_blocked,
    resolve_placement_inputs,
)


# Deterministic Package Parse Errors & Helpers -----------------------------------------------------

_PLAN_ERROR_NAMES: dict[int, str] = {
    int(code): str(name) for name, code in ps.ERROR_CODES.items()
}


class PackageParseError(ps.PlanValidationError, ValueError):
    """Deterministic v6 package parse/validation failure with numeric `code` and `code_name`."""

    def __init__(
        self,
        code: int,
        message: str,
        details: Mapping[str, Any] | None = None,
        *,
        code_name: str | None = None,
    ) -> None:
        name = str(code_name or _PLAN_ERROR_NAMES.get(int(code), f"ERR_{int(code)}"))
        text = str(message)
        if not text.startswith(name):
            text = f"{name}: {text}"
        self.code_name = name
        self.error_code = name
        self.reason_code = name
        super().__init__(int(code), text, details)


def parse_package(
    pkg_bytes: bytes | bytearray | memoryview,
    hw_config: HardwareConfig | None = None,
    *,
    expected_hw_geometry: Any = None,
    feature_mask: int | None = None,
    validate: bool = True,
    allow_pipelined: bool = False,
    abi_capabilities: int = 0,
) -> ps.ParsedPackage:
    """Parse and validate a v6-only ``litenpu_pkg.bin`` byte image.

    Returns the validated :class:`litenpu.compiler.plan_schema.ParsedPackage` (single-plan v6
    representation with header, sections, tensors, steps, buffers, relocs, names, templates and
    LCP2 ``CONSTANTS``). Legacy/unknown ABI versions (v4/v5/other) raise :class:`PackageParseError`
    (a ``ValueError`` and ``PlanValidationError`` subclass) with ``code == LITENPU_ERR_BAD_ABI`` and
    ``code_name == "BAD_ABI"`` before payload parsing.
    """
    if hw_config is not None:
        if not isinstance(hw_config, HardwareConfig):
            raise TypeError(
                f"hw_config must be HardwareConfig, got {type(hw_config).__name__}."
            )
        validate_geometry(hw_config)
        if expected_hw_geometry is None:
            expected_hw_geometry = ps.hw_geometry_from_hw_config(hw_config)
        if feature_mask is None:
            feature_mask = int(hw_config.feature_mask)
    try:
        return ps.parse_v6_package(
            pkg_bytes,
            expected_hw_geometry=expected_hw_geometry,
            feature_mask=feature_mask,
            validate=validate,
            allow_pipelined=allow_pipelined,
            abi_capabilities=abi_capabilities,
        )
    except ps.PlanValidationError as exc:
        raise PackageParseError(exc.code, exc.message, exc.details) from exc


def parse_v6_package_bytes(
    pkg_bytes: bytes | bytearray | memoryview,
    **kwargs: Any,
) -> ps.ParsedPackage:
    """Alias helper emphasizing the v6-only parse contract (returns ``ParsedPackage``)."""
    return parse_package(pkg_bytes, **kwargs)


# Internal LCP2/OpRecord/V6IoRecord Decoders -------------------------------------------------------

def _constants_section_offset(parsed: ps.ParsedPackage) -> int:
    for entry in parsed.section_entries:
        if int(entry.section_id) == int(ps.SECTION_ID_CONSTANTS):
            return int(entry.offset)
    raise ValueError("v6 package is missing its CONSTANTS section.")


def _parsed_constants_info(
    parsed: ps.ParsedPackage,
) -> tuple[pp.ConstantsHeader | None, tuple[pp.V6IoRecord, ...], dict[str, tuple[int, int]], tuple[pp.OpRecord, ...]]:
    if not parsed.constants:
        return None, (), {}, ()
    hdr = pp.unpack_constants_header(parsed.constants)
    regions = {
        name: (
            int(getattr(hdr, f"{name}_offset")),
            int(getattr(hdr, f"{name}_size")),
        )
        for name in pp.CONSTANTS_REGION_NAMES
    }
    io_off, io_size = regions["io_records"]
    io_raw = parsed.constants[io_off:io_off + io_size]
    io_records = pp.unpack_v6_io_records(io_raw) if io_size else ()
    if len(io_records) != int(parsed.plan_header.num_io):
        raise ValueError(
            f"CONSTANTS io_records count {len(io_records)} != plan num_io "
            f"{int(parsed.plan_header.num_io)}."
        )
    op_off, op_size = regions["op_records"]
    op_raw = parsed.constants[op_off:op_off + op_size]
    if int(hdr.record_count) != len(parsed.steps):
        raise ValueError(
            f"CONSTANTS record_count {int(hdr.record_count)} != plan step_count "
            f"{len(parsed.steps)}."
        )
    op_records = pp.unpack_op_records(op_raw, len(parsed.steps)) if op_size else ()
    return hdr, io_records, regions, op_records


def _layer_desc_from_op_record(rec: pp.OpRecord) -> LayerDesc:
    return LayerDesc(
        op_type=int(rec.op_type),
        act_type=int(rec.act_type),
        in_dtype=int(rec.in_dtype),
        w_dtype=int(rec.w_dtype),
        out_dtype=int(rec.out_dtype),
        flags=int(rec.layer_flags),
        in_h=int(rec.in_h),
        in_w=int(rec.in_w),
        in_c=int(rec.in_c),
        out_h=int(rec.out_h),
        out_w=int(rec.out_w),
        out_c=int(rec.out_c),
        m_padded=int(rec.m_padded),
        n_padded=int(rec.n_padded),
        k_padded=int(rec.k_padded),
        kernel_packed=int(rec.kernel_packed),
        in_arena_off=int(rec.in_arena_off),
        in2_arena_off=int(rec.in2_arena_off),
        out_arena_off=int(rec.out_arena_off),
        weight_pkg_off=int(rec.weight_pkg_off),
        epilogue_pkg_off=int(rec.epilogue_pkg_off),
        pads_packed=int(rec.pads_packed),
        clamp_min=int(rec.clamp_min),
        clamp_max=int(rec.clamp_max),
        in_zp=int(rec.in_zp),
        out_zp=int(rec.out_zp),
        reserved0=int(rec.param0),
        reserved1=int(rec.param1),
        reserved2=int(rec.param2),
        reserved3=int(rec.param3),
        reserved4=int(rec.param4),
        reserved5=int(rec.param5),
    )


def _layer_descs_from_parsed(parsed: ps.ParsedPackage) -> list[LayerDesc]:
    _hdr, _io, _regions, op_records = _parsed_constants_info(parsed)
    return [_layer_desc_from_op_record(rec) for rec in op_records]


# v6 Package Metadata Compatibility View -----------------------------------------------------------

@dataclass(frozen=True)
class PackageMetadata:
    """Lightweight v6 package metadata view (v6 values; not a legacy binary header)."""

    magic: int
    abi_version: int
    header_size: int
    total_size: int
    section_count: int
    flags: int
    payload_crc32: int
    hw_geometry: ps.HwGeometry
    tile_m: int
    tile_n: int
    tile_k: int
    simd_k: int
    lanes_n: int
    dma_bus_width: int
    onchip_arena_bytes: int
    required_onchip_bytes: int
    required_onchip_kb: int
    num_layers: int
    num_steps: int
    source_op_count: int
    arena_bytes: int
    workspace_bytes: int
    input_offset: int
    input_bytes: int
    output_offset: int
    output_bytes: int
    input_dtype: int
    output_dtype: int
    input_zp: int
    output_zp: int
    input_scale: float
    output_scale: float
    weights_offset: int
    weights_bytes: int
    epilogue_offset: int
    epilogue_bytes: int
    constants_offset: int
    constants_bytes: int
    num_io_bindings: int
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    io_records: tuple[pp.V6IoRecord, ...] = field(default=(), repr=False, compare=False)
    required_features: HWFeature = field(default=HWFeature.CORE_BASE)
    required_feature_mask: int = 0
    parsed_package: ps.ParsedPackage | None = field(default=None, repr=False, compare=False)
    plan: ps.Plan | None = field(default=None, repr=False, compare=False)
    plan_stats: PlanStats | None = field(default=None, repr=False, compare=False)
    diagnostics: Any | None = field(default=None, repr=False, compare=False)
    normalized_layout: Any | None = field(default=None, repr=False, compare=False)
    hw_config: HardwareConfig | None = field(default=None, repr=False, compare=False)
    graph_ir: GraphIR | None = field(default=None, repr=False, compare=False)
    constants_header: pp.ConstantsHeader | None = field(default=None, repr=False, compare=False)
    constants_regions: Mapping[str, dict[str, int]] = field(
        default_factory=dict, repr=False, compare=False
    )

    @property
    def io_bindings(self) -> tuple[pp.V6IoRecord, ...]:
        return self.io_records

    @property
    def required_features_mask(self) -> int:
        return int(self.required_feature_mask)

    @property
    def weights_constants_offset(self) -> int:
        return int(self.constants_header.weights_offset) if self.constants_header is not None else 0

    @property
    def epilogue_constants_offset(self) -> int:
        return int(self.constants_header.epilogue_offset) if self.constants_header is not None else 0


def _resolve_state_inout_metadata(
    parsed: ps.ParsedPackage,
    io_records: Sequence[pp.V6IoRecord],
) -> dict[str, Any] | None:
    state_entries = [
        (idx, rec) for idx, rec in enumerate(io_records)
        if int(rec.direction) == int(IO_DIR_STATE_INOUT)
    ]
    if len(state_entries) != 1:
        return None
    rec_idx, rec = state_entries[0]
    in_idx = sum(
        1 for i in range(rec_idx)
        if int(io_records[i].direction) in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)
    )
    out_idx = sum(
        1 for i in range(rec_idx)
        if int(io_records[i].direction) in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)
    )
    names = tuple(parsed.names)
    in_t_idx: int | None = None
    out_t_idx: int | None = None
    for t_idx, t in enumerate(parsed.tensors):
        if len(t.spans) != 1:
            continue
        sp = t.spans[0]
        if int(sp.byte_offset) != int(rec.arena_offset) or int(sp.byte_len) != int(rec.byte_size):
            continue
        slot = int(sp.buffer_slot)
        if 0 <= slot < len(parsed.buffers):
            owner = int(parsed.buffers[slot].owner_class)
            if owner == int(ps.BufferOwner.INPUT) and in_t_idx is None:
                in_t_idx = int(t_idx)
            elif owner == int(ps.BufferOwner.OUTPUT) and out_t_idx is None:
                out_t_idx = int(t_idx)

    def _tname(t_idx: int | None, fallback: str) -> str:
        if t_idx is not None:
            nr = int(parsed.tensors[t_idx].name_ref)
            if nr != int(ps.NAME_REF_NONE) and 0 <= nr < len(names):
                return str(names[nr])
        return str(fallback)

    return {
        "io_record_index": int(rec_idx),
        "io_record_name": str(rec.name),
        "input_name": _tname(in_t_idx, str(rec.name)),
        "output_name": _tname(out_t_idx, str(rec.name)),
        "input_index": int(in_idx),
        "output_index": int(out_idx),
        "input_tensor_index": in_t_idx,
        "output_tensor_index": out_t_idx,
        "input_slot": int(parsed.tensors[in_t_idx].spans[0].buffer_slot) if in_t_idx is not None else 0,
        "output_slot": int(parsed.tensors[out_t_idx].spans[0].buffer_slot) if out_t_idx is not None else 5,
        "arena_offset": int(rec.arena_offset),
        "byte_size": int(rec.byte_size),
        "dtype": DType(int(rec.dtype)).name,
    }


def _io_records_to_meta(rec: pp.V6IoRecord) -> dict[str, Any]:
    ndim = max(1, min(4, int(rec.ndim)))
    shape = [int(rec.shape0), int(rec.shape1), int(rec.shape2), int(rec.shape3)][:ndim]
    layout_code = int(rec.layout)
    prepack_kind = int(rec.prepack_kind)
    storage_bytes = (
        int(io_binding_storage_bytes(rec))
        if io_binding_requires_prepack(rec)
        else int(rec.byte_size)
    )
    elem = max(1, dtype_element_bytes(int(rec.dtype)))
    return {
        "name": str(rec.name),
        "direction": int(rec.direction),
        "dtype": DType(int(rec.dtype)).name,
        "dtype_code": int(rec.dtype),
        "zp": int(rec.zp),
        "scale": float(rec.scale),
        "ndim": int(ndim),
        "shape": [int(x) for x in shape],
        "layout": _IO_LAYOUT_NAMES.get(layout_code, "RAW"),
        "layout_code": int(layout_code),
        "arena_offset": int(rec.arena_offset),
        "byte_size": int(rec.byte_size),
        "row_stride_bytes": int(rec.row_stride_bytes),
        "prepack_kind": int(prepack_kind),
        "prepack_kind_name": IO_PREPACK_KIND_NAMES.get(prepack_kind, f"PREPACK_{prepack_kind}"),
        "prepack_pad_value": int(rec.prepack_pad_value) & 0xFF,
        "prepack_flags": int(rec.prepack_flags) & 0xFF,
        "storage_bytes": int(storage_bytes),
        "logical_channels": int(io_binding_logical_channels(rec)),
        "logical_rows": int(io_binding_logical_rows(rec)),
        "padded_channels": int(int(rec.row_stride_bytes) // elem),
    }


_IO_LAYOUT_NAMES = {
    IO_LAYOUT_RAW: "RAW",
    IO_LAYOUT_NCHW: "NCHW",
    IO_LAYOUT_NCL: "NCL",
}

_FORBIDDEN_RATIO_KEYS = frozenset({
    "effective_ratio",
    "padded_ratio",
    "padding_ratio",
    "padded_to_effective_ratio",
    "effective_row_ratio",
    "nk_padded_ratio",
    "raw_onnx_ratio",
    "raw_onnx_padded_ratio",
    "ratio",
    "ratios",
    "padding_factor",
    "channel_expansion",
})


def _is_forbidden_ratio_key(key: Any) -> bool:
    if not isinstance(key, str):
        return False
    low = key.strip().lower()
    return low in _FORBIDDEN_RATIO_KEYS or low.endswith("_ratio")


def _json_safe(value: Any, *, path: str = "metadata") -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains non-finite number {value!r}.")
        return float(value)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key in value:
            key_s = str(key)
            if _is_forbidden_ratio_key(key_s):
                raise ValueError(f"Derived ratio key {key_s!r} must not be serialized in {path}.")
            out[key_s] = _json_safe(value[key], path=f"{path}.{key_s}")
        return out
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, path=f"{path}[{idx}]") for idx, item in enumerate(value)]
    item_fn = getattr(value, "item", None)
    if callable(item_fn):
        try:
            return _json_safe(item_fn(), path=path)
        except Exception:
            pass
    raise TypeError(f"{path} contains non-JSON-serializable value of type {type(value).__name__}.")


def _build_package_metadata(
    parsed: ps.ParsedPackage,
    *,
    lowered: LoweredProgram | None = None,
    hw_config: HardwareConfig | None = None,
    normalized_layout: Any | None = None,
    stats: PlanStats | None = None,
    diagnostics: Any | None = None,
    graph_ir: GraphIR | None = None,
    pkg_bytes_len: int | None = None,
) -> PackageMetadata:
    header = parsed.header
    ph = parsed.plan_header
    geom = parsed.hw_geometry
    chdr, io_records, regions_raw, _op_records = _parsed_constants_info(parsed)
    constants_offset = _constants_section_offset(parsed)
    regions = {
        name: {"offset": int(off), "size": int(size)}
        for name, (off, size) in regions_raw.items()
    }
    weights_off = int(chdr.weights_offset) if chdr is not None else 0
    weights_size = int(chdr.weights_size) if chdr is not None else 0
    epi_off = int(chdr.epilogue_offset) if chdr is not None else 0
    epi_size = int(chdr.epilogue_size) if chdr is not None else 0

    in_records = [
        r for r in io_records if int(r.direction) in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)
    ]
    out_records = [
        r for r in io_records if int(r.direction) in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)
    ]
    if in_records:
        primary_in = in_records[0]
        input_offset = int(primary_in.arena_offset)
        input_bytes = int(primary_in.byte_size)
        input_dtype = int(primary_in.dtype)
        input_zp = int(primary_in.zp)
        input_scale = float(primary_in.scale)
    elif lowered is not None:
        input_offset = int(lowered.input_offset)
        input_bytes = int(lowered.input_bytes)
        input_dtype = int(lowered.input_dtype)
        input_zp = int(lowered.input_zp)
        input_scale = float(lowered.input_scale)
    else:
        input_offset = input_bytes = input_zp = 0
        input_dtype = int(DType.INT8)
        input_scale = 1.0
    if out_records:
        primary_out = out_records[0]
        output_offset = int(primary_out.arena_offset)
        output_bytes = int(primary_out.byte_size)
        output_dtype = int(primary_out.dtype)
        output_zp = int(primary_out.zp)
        output_scale = float(primary_out.scale)
    elif lowered is not None:
        output_offset = int(lowered.output_offset)
        output_bytes = int(lowered.output_bytes)
        output_dtype = int(lowered.output_dtype)
        output_zp = int(lowered.output_zp)
        output_scale = float(lowered.output_scale)
    else:
        output_offset = output_bytes = output_zp = 0
        output_dtype = int(DType.INT8)
        output_scale = 1.0

    required_features_mask = int(parsed.required_features)
    onchip_bytes = int(ph.total_onchip_bytes)
    onchip_kb = (align_up(onchip_bytes, 1024) // 1024) if onchip_bytes > 0 else 0
    input_names = tuple(str(r.name) for r in in_records)
    output_names = tuple(str(r.name) for r in out_records)
    if not input_names and lowered is not None:
        input_names = tuple(str(n) for n in lowered.input_names)
    if not output_names and lowered is not None:
        output_names = tuple(str(n) for n in lowered.output_names)

    return PackageMetadata(
        magic=int(header.magic),
        abi_version=int(header.abi_version),
        header_size=int(header.header_size),
        total_size=int(pkg_bytes_len if pkg_bytes_len is not None else header.total_size),
        section_count=int(header.section_count),
        flags=int(header.flags),
        payload_crc32=int(header.payload_crc32),
        hw_geometry=geom,
        tile_m=int(geom.tile_m),
        tile_n=int(geom.tile_n),
        tile_k=int(geom.tile_k),
        simd_k=int(geom.simd_k),
        lanes_n=int(geom.lanes_n),
        dma_bus_width=int(geom.dma_bus_width),
        onchip_arena_bytes=int(geom.onchip_arena_bytes),
        required_onchip_bytes=int(onchip_bytes),
        required_onchip_kb=int(onchip_kb),
        num_layers=len(parsed.steps),
        num_steps=len(parsed.steps),
        source_op_count=int(ph.source_op_count),
        arena_bytes=int(ph.total_arena_bytes),
        workspace_bytes=int(ph.workspace_bytes),
        input_offset=int(input_offset),
        input_bytes=int(input_bytes),
        output_offset=int(output_offset),
        output_bytes=int(output_bytes),
        input_dtype=int(input_dtype),
        output_dtype=int(output_dtype),
        input_zp=int(input_zp),
        output_zp=int(output_zp),
        input_scale=float(input_scale),
        output_scale=float(output_scale),
        weights_offset=int(constants_offset) + int(weights_off),
        weights_bytes=int(weights_size),
        epilogue_offset=int(constants_offset) + int(epi_off),
        epilogue_bytes=int(epi_size),
        constants_offset=int(constants_offset),
        constants_bytes=int(len(parsed.constants)),
        num_io_bindings=len(io_records),
        input_names=input_names,
        output_names=output_names,
        io_records=io_records,
        required_features=HWFeature.parse(required_features_mask),
        required_feature_mask=required_features_mask,
        parsed_package=parsed,
        plan=parsed.plan,
        plan_stats=stats,
        diagnostics=diagnostics,
        normalized_layout=normalized_layout,
        hw_config=hw_config if hw_config is not None else (lowered.hw_config if lowered is not None else None),
        graph_ir=graph_ir,
        constants_header=chdr,
        constants_regions=regions,
    )


# Public Compile Result ---------------------------------------------------------------------------

@dataclass
class CompiledPackage:
    """In-memory v6 bundle returned by `compile_onnx_to_package`."""

    graph_ir: GraphIR
    lowered: LoweredProgram
    header: PackageMetadata
    pkg_bytes: bytes
    pkg_path: str | None = None
    c_header_path: str | None = None
    meta_json_path: str | None = None
    plan: ps.Plan | None = None
    parsed_package: ps.ParsedPackage | None = None
    v6_package: ps.ParsedPackage | None = None
    diagnostics: Any | None = None
    metadata: dict[str, Any] | None = None
    plan_stats: PlanStats | None = None
    normalized_layout: Any | None = None
    hw_geometry: ps.HwGeometry | None = None
    source_path: str | None = None

    @property
    def parsed(self) -> ps.ParsedPackage | None:
        return self.parsed_package if self.parsed_package is not None else self.v6_package

    @property
    def stats(self) -> PlanStats | None:
        return self.plan_stats

    @property
    def io_bindings(self) -> tuple[pp.V6IoRecord, ...]:
        if self.header is not None and self.header.io_records:
            return tuple(self.header.io_records)
        return tuple(self.lowered.io_bindings)

    @property
    def plan_bytes(self) -> int:
        return int(len(self.pkg_bytes))

    @property
    def package_bytes(self) -> int:
        return int(len(self.pkg_bytes))

    @property
    def required_features(self) -> int:
        return int(self.header.required_feature_mask)


# Enum / Metadata Helpers --------------------------------------------------------------------------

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


def _sanitize_plan_stats(stats: PlanStats) -> dict[str, Any]:
    raw = asdict(stats)
    out: dict[str, Any] = {}
    for key, value in raw.items():
        if _is_forbidden_ratio_key(key):
            continue
        out[str(key)] = value
    out["package_bytes"] = int(stats.plan_bytes)
    out["tile_count"] = int(stats.tile_count_total)
    out["tile_template_count"] = int(stats.tile_template_count)
    out["eliminated_false_dependencies"] = int(stats.eliminated_false_dependency_pairs)
    out["eliminated_false_deps"] = int(stats.eliminated_false_dependency_pairs)
    out["eliminated_false_dependency_count"] = int(stats.eliminated_false_dependency_pairs)
    out["dependency_edge_count"] = int(stats.dependency_edges)
    out["static_overlappable_pair_count"] = int(stats.overlappable_step_pairs)
    out["static_overlappable_pairs"] = int(stats.overlappable_step_pairs)
    return out


def _wait_derivation_counts(stats: PlanStats) -> dict[str, Any]:
    return {
        "dependency_edges": int(stats.dependency_edges),
        "dependency_closure_edges": int(stats.dependency_closure_edges),
        "total_step_pairs": int(stats.total_step_pairs),
        "static_overlappable_pairs": int(stats.overlappable_step_pairs),
        "overlappable_step_pairs": int(stats.overlappable_step_pairs),
        "direct_hazard_pairs": int(stats.direct_hazard_pairs),
        "eliminated_false_dependency_pairs": int(stats.eliminated_false_dependency_pairs),
        "eliminated_false_deps": int(stats.eliminated_false_dependency_pairs),
        "access_count": int(stats.access_count),
        "tile_count_total": int(stats.tile_count_total),
        "template_count": int(stats.template_count),
        "reloc_count": int(stats.reloc_count),
        "explicit_dep_steps": int(stats.explicit_dep_steps),
        "empty_wait_steps": int(stats.empty_wait_steps),
        "note": "static plan-structure diagnostic only; not measured hardware overlap",
    }


def _diagnostics_summary_counts(diag: Any) -> dict[str, Any] | None:
    if diag is None:
        return None
    layers = list(getattr(diag, "layers", ()) or ())
    return {
        "schema_version": int(getattr(diag, "schema_version", 1)),
        "graph_name": str(getattr(diag, "graph_name", "")),
        "pure_hw_single_seg": bool(
            getattr(diag, "is_pure_hw_single_segment", False)
        ),
        "num_layers": len(layers),
        "layer_count": len(layers),
        "pure_hw_layers": sum(
            1 for l in layers if getattr(l, "exec_class", None) == "pure_hw"
        ),
        "hybrid_layers": sum(
            1 for l in layers if getattr(l, "exec_class", None) == "hybrid"
        ),
        "cpu_fallback_layers": sum(
            1 for l in layers if getattr(l, "exec_class", None) == "cpu_fallback"
        ),
        "unsupported_layers": sum(
            1 for l in layers if getattr(l, "exec_class", None) == "unsupported"
        ),
        "fallback_layers": sum(
            1 for l in layers if getattr(l, "exec_class", None) != "pure_hw"
        ),
        "fallback_reason_layers": sum(1 for l in layers if getattr(l, "fallback_reason", None)),
        "logical_ops": int(sum(getattr(l, "logical_ops", 0) for l in layers)),
        "effective_ops": int(sum(getattr(l, "effective_ops", 0) for l in layers)),
        "padded_ops": int(sum(getattr(l, "padded_ops", 0) for l in layers)),
        "steps": int(sum(int(getattr(l, "steps", 0)) for l in layers)),
        "total_steps": int(sum(int(getattr(l, "steps", 0)) for l in layers)),
        "hw_submissions": int(sum(int(getattr(l, "hw_submissions", 0)) for l in layers)),
        "total_hw_submissions": int(sum(int(getattr(l, "hw_submissions", 0)) for l in layers)),
    }


def _steps_metadata(
    parsed: ps.ParsedPackage,
    *,
    normalized_layout: Any | None,
    lowered: LoweredProgram | None,
    op_records: Sequence[pp.OpRecord],
    constants_header: pp.ConstantsHeader | None,
    relocs_by_step: Mapping[int, int],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    normalized_steps = tuple(getattr(normalized_layout, "steps", ()) or ())
    names = tuple(parsed.names)
    for sidx, step in enumerate(parsed.steps):
        nstep = normalized_steps[sidx] if sidx < len(normalized_steps) else None
        rec = op_records[sidx] if sidx < len(op_records) else (
            nstep.op_record if nstep is not None else None
        )
        name_ref = int(step.name_ref)
        if 0 <= name_ref < len(names):
            name = str(names[name_ref])
        elif nstep is not None:
            name = str(nstep.name)
        elif lowered is not None and sidx < len(lowered.layer_names):
            name = str(lowered.layer_names[sidx])
        else:
            name = f"layer_{sidx}"
        op_type = (
            int(nstep.op_type)
            if nstep is not None
            else (int(rec.op_type) if rec is not None else int(OpType.NOP))
        )
        desc = nstep.layer_desc if nstep is not None else None
        if desc is not None:
            m_log = int(desc.out_h) * int(desc.out_w)
            n_log = int(desc.out_c)
            k_log = int(desc.in_c)
            m_pad = int(desc.m_padded)
            n_pad = int(desc.n_padded)
            k_pad = int(desc.k_padded)
            in_dtype = int(desc.in_dtype)
            w_dtype = int(desc.w_dtype)
            out_dtype = int(desc.out_dtype) & 0xFF
            layer_flags = int(desc.flags)
        elif rec is not None:
            m_log = int(rec.out_h) * int(rec.out_w)
            n_log = int(rec.out_c)
            k_log = int(rec.in_c)
            m_pad = int(rec.m_padded)
            n_pad = int(rec.n_padded)
            k_pad = int(rec.k_padded)
            in_dtype = int(rec.in_dtype)
            w_dtype = int(rec.w_dtype)
            out_dtype = int(rec.out_dtype) & 0xFF
            layer_flags = int(rec.layer_flags)
        else:
            m_log = n_log = k_log = m_pad = n_pad = k_pad = 0
            in_dtype = w_dtype = out_dtype = layer_flags = 0
        gparams = nstep.gemm_params if nstep is not None else None
        op_rec_off = (
            int(constants_header.op_records_offset) + int(sidx) * int(pp.OP_RECORD_BYTES)
            if constants_header is not None else 0
        )
        entry = {
            "step_index": int(sidx),
            "layer_index": int(
                nstep.layer_index if nstep is not None else sidx
            ),
            "source_op_index": int(step.source_op_index),
            "name": name,
            "name_ref": name_ref,
            "op_type": int(op_type),
            "op_type_name": _op_name(int(op_type)),
            "step_kind": int(step.kind),
            "step_kind_name": _enum_name(ps.StepKind, int(step.kind)),
            "engine_id": int(step.engine_id),
            "engine_name": _enum_name(ps.EngineId, int(step.engine_id)),
            "payload_kind": int(step.payload_kind),
            "payload_kind_name": _enum_name(ps.PayloadKind, int(step.payload_kind)),
            "payload_offset": int(step.payload_offset),
            "payload_size": int(step.payload_size),
            "template_offset": int(step.template_offset),
            "template_size": int(step.template_size),
            "template_count": int(int(step.template_size) // pp.TILE_TEMPLATE_BYTES),
            "tile_count": int(step.tile_loop.tile_count),
            "reloc_count": int(relocs_by_step.get(sidx, 0)),
            "waits_on": [int(w) for w in step.waits_on],
            "access_count": int(len(step.access)),
            "flags": int(step.flags),
            "is_gemm_payload": bool(
                nstep.is_gemm_payload
                if nstep is not None
                else int(step.payload_kind) == int(ps.PayloadKind.GEMM)
            ),
            "m": m_log,
            "n": n_log,
            "k": k_log,
            "m_padded": m_pad,
            "n_padded": n_pad,
            "k_padded": k_pad,
            "in_dtype": in_dtype,
            "w_dtype": w_dtype,
            "out_dtype": out_dtype,
            "layer_flags": layer_flags,
            "gemm_params": None if gparams is None else gparams.to_dict(),
            "op_record": rec.to_dict() if rec is not None else None,
            "op_record_offset": int(op_rec_off),
        }
        if nstep is not None:
            entry.update({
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
            })
        out.append(entry)
    return out


def _tensors_metadata(
    parsed: ps.ParsedPackage,
    *,
    normalized_layout: Any | None,
) -> list[dict[str, Any]]:
    names = tuple(parsed.names)
    roles = tuple(getattr(normalized_layout, "tensor_roles", ()) or ())
    out: list[dict[str, Any]] = []
    for idx, t in enumerate(parsed.tensors):
        name_ref = int(t.name_ref)
        if 0 <= name_ref < len(names):
            tname = str(names[name_ref])
        elif normalized_layout is not None and idx < len(getattr(normalized_layout, "tensor_names", ())):
            tname = str(normalized_layout.tensor_names[idx])
        else:
            tname = f"tensor_{idx}"
        out.append({
            "index": int(idx),
            "name": tname,
            "role": str(roles[idx]) if idx < len(roles) else "",
            "dtype": int(t.dtype),
            "layout_kind": int(t.layout_kind),
            "ndim": int(t.ndim),
            "dims": [int(x) for x in t.dims],
            "elem_strides": [int(x) for x in t.elem_strides],
            "byte_strides": [int(x) for x in t.byte_strides],
            "row_stride_bytes": int(t.row_stride_bytes),
            "offset_bytes": int(t.offset_bytes),
            "valid_m": int(t.valid_m),
            "valid_n": int(t.valid_n),
            "valid_k": int(t.valid_k),
            "source_op_index": int(t.source_op_index),
            "name_ref": name_ref,
            "flags": int(t.flags),
            "quant": t.quant.to_dict(),
            "spans": [
                {
                    "buffer_slot": int(s.buffer_slot),
                    "flags": int(s.flags),
                    "byte_offset": int(s.byte_offset),
                    "byte_len": int(s.byte_len),
                    "reserved": int(s.reserved),
                }
                for s in t.spans
            ],
        })
    return out


def _slot4_uses_onchip_space(
    parsed: ps.ParsedPackage,
    normalized_layout: Any | None,
) -> bool:
    if normalized_layout is None:
        return False
    if getattr(normalized_layout, "activation_placement", None) is None:
        return False
    if int(parsed.plan_header.total_onchip_bytes) <= 0:
        return False
    return any(
        int(t.layout_kind) == int(ps.LayoutKind.ONCHIP)
        and t.spans
        and int(t.spans[0].buffer_slot) == int(BUFFER_SLOT_ARENA)
        for t in parsed.tensors
    )


def _buffers_metadata(parsed: ps.ParsedPackage, *, normalized_layout: Any | None) -> list[dict[str, Any]]:
    space_bindings = {
        int(e["slot"]): e for e in buffer_space_bindings(len(parsed.buffers))
    }
    slot4_onchip = _slot4_uses_onchip_space(parsed, normalized_layout)
    roles = tuple(getattr(normalized_layout, "buffer_roles", ()) or ())
    out: list[dict[str, Any]] = []
    for idx, buf in enumerate(parsed.buffers):
        slot = int(buf.slot)
        binding = space_bindings.get(slot, {})
        role = str(roles[idx]) if idx < len(roles) else str(binding.get("role", ""))
        if slot4_onchip and slot == int(BUFFER_SLOT_ARENA):
            space_id = int(AddrSpaceID.ONCHIP)
            space_name = AddrSpaceID.ONCHIP.name
        elif binding:
            space_id = int(binding.get("space_id", 0))
            space_name = str(binding.get("space_name", "RAW"))
        else:
            space_id = int(buffer_slot_space_id(slot))
            space_name = AddrSpaceID(space_id).name
        out.append({
            "slot": slot,
            "flags": int(buf.flags),
            "role": role,
            "owner_class": int(buf.owner_class),
            "copies": int(buf.copies),
            "size": int(buf.size),
            "alignment": int(buf.alignment),
            "space_id": int(space_id),
            "space_name": space_name,
        })
    return out


def _build_metadata_payload(
    parsed: ps.ParsedPackage,
    *,
    lowered: LoweredProgram | None,
    pkg_len: int | None = None,
    graph_ir: GraphIR | None = None,
    hw_config: HardwareConfig | None = None,
    built: BuiltV6Plan | None = None,
    stats: PlanStats | None = None,
    diagnostics: Any | None = None,
    normalized_layout: Any | None = None,
    source_path: str | None = None,
    pkg_meta: PackageMetadata | None = None,
) -> dict[str, Any]:
    header = parsed.header
    ph = parsed.plan_header
    geom = parsed.hw_geometry
    total_bytes = int(pkg_len if pkg_len is not None else header.total_size)
    chdr, io_records, regions_raw, op_records = _parsed_constants_info(parsed)
    constants_offset = _constants_section_offset(parsed)
    constants_regions = {
        name: {"offset": int(off), "size": int(size)}
        for name, (off, size) in regions_raw.items()
    }
    normalized = normalized_layout if normalized_layout is not None else (
        built.normalized_layout if built is not None else None
    )
    if stats is None and parsed is not None:
        stats = compute_plan_stats(parsed)
    cfg = hw_config if hw_config is not None else (
        lowered.hw_config if lowered is not None else (
            built.hw_config if built is not None else None
        )
    )
    if diagnostics is None and lowered is not None and graph_ir is not None:
        diagnostics = build_compile_diagnostics(
            graph_ir, lowered, cfg if cfg is not None else lowered.hw_config, strict_hw=False
        )

    io_meta = [_io_records_to_meta(rec) for rec in io_records]
    in_meta = [m for m in io_meta if m["direction"] in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)]
    out_meta = [m for m in io_meta if m["direction"] in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)]
    if pkg_meta is None:
        pkg_meta = _build_package_metadata(
            parsed,
            lowered=lowered,
            hw_config=cfg,
            normalized_layout=normalized,
            stats=stats,
            diagnostics=diagnostics,
            graph_ir=graph_ir,
            pkg_bytes_len=total_bytes,
        )

    relocs_by_step: dict[int, int] = {i: 0 for i in range(len(parsed.steps))}
    for rel in parsed.relocs:
        off = int(rel.template_byte_offset)
        for sidx, st in enumerate(parsed.steps):
            lo = int(st.template_offset)
            if lo <= off < lo + int(st.template_size):
                relocs_by_step[sidx] = int(relocs_by_step.get(sidx, 0)) + 1
                break

    steps_meta = _steps_metadata(
        parsed,
        normalized_layout=normalized,
        lowered=lowered,
        op_records=op_records,
        constants_header=chdr,
        relocs_by_step=relocs_by_step,
    )
    tensors_meta = _tensors_metadata(parsed, normalized_layout=normalized)
    buffers_meta = _buffers_metadata(parsed, normalized_layout=normalized)
    budget = plan_budget_breakdown(parsed)
    if stats is not None:
        plan_stats_dict = _sanitize_plan_stats(stats)
        wait_derivation = _wait_derivation_counts(stats)
    else:
        plan_stats_dict = {}
        wait_derivation = {}

    diag_dict = diagnostics.to_dict() if diagnostics is not None else None
    padded_stats = (
        diagnostics.padded_op_stats
        if diagnostics is not None and getattr(diagnostics, "padded_op_stats", None) is not None
        else (
            compute_padded_op_stats(graph_ir, lowered, cfg)
            if lowered is not None and graph_ir is not None
            else None
        )
    )
    constraints = (
        diagnostics.constraints
        if diagnostics is not None and getattr(diagnostics, "constraints", None) is not None
        else (
            build_constraints_summary(graph_ir, lowered, cfg)
            if lowered is not None and graph_ir is not None
            else None
        )
    )
    pass_diagnostics = (
        diagnostics.pass_diagnostics
        if diagnostics is not None and getattr(diagnostics, "pass_diagnostics", None) is not None
        else (lowered.pass_diagnostics_to_dict() if lowered is not None else None)
    )

    layer_names = [entry["name"] for entry in steps_meta]
    graph_name = ""
    if lowered is not None:
        graph_name = str(lowered.graph_name)
    elif diagnostics is not None:
        graph_name = str(getattr(diagnostics, "graph_name", "") or "")
    elif source_path:
        graph_name = ""
    input_nchw_shape = (
        [int(x) for x in lowered.input_nchw_shape]
        if lowered is not None
        else list(in_meta[0]["shape"]) if in_meta else []
    )
    output_shape = (
        [int(x) for x in lowered.output_shape]
        if lowered is not None
        else list(out_meta[0]["shape"]) if out_meta else []
    )
    required_features_mask = int(parsed.required_features)
    required_onchip_bytes = int(ph.total_onchip_bytes)
    required_onchip_kb = (
        align_up(required_onchip_bytes, 1024) // 1024 if required_onchip_bytes > 0 else 0
    )
    chdr_meta = pkg_meta.constants_header
    weights_abs = int(pkg_meta.weights_offset)
    epilogue_abs = int(pkg_meta.epilogue_offset)
    if lowered is not None:
        ops_info = compute_layer_ops(lowered.layer_descs, tile_m=int(geom.tile_m))
    else:
        ops_info = compute_layer_ops(_layer_descs_from_parsed(parsed), tile_m=int(geom.tile_m))

    slot4_onchip = _slot4_uses_onchip_space(parsed, normalized)
    normalized_info: dict[str, Any] = {}
    if normalized is not None:
        staging_specs = tuple(getattr(normalized, "staging_copy_specs", ()) or ())
        staging_indices = tuple(getattr(normalized, "staging_step_indices", ()) or ())
        tb_names = [
            str(x) for x in getattr(normalized, "tile_blocked_tensor_names", ())
        ]
        tb_prod_steps = [
            int(sidx)
            for sidx, nstep in enumerate(getattr(normalized, "steps", ()))
            if (int(nstep.op_record.layer_flags) & int(LayerFlags.TILE_BLOCKED_OUT)) != 0
        ]
        tb_cons_steps = [
            int(sidx)
            for sidx, nstep in enumerate(getattr(normalized, "steps", ()))
            if (int(nstep.op_record.layer_flags) & int(LayerFlags.TILE_BLOCKED_IN)) != 0
        ]
        normalized_info = {
            "layout_warnings": [str(x) for x in getattr(normalized, "layout_warnings", ())],
            "tile_blocked_tensor_names": tb_names,
            "internal_tile_blocked": {
                "enabled": bool(tb_names or tb_prod_steps or tb_cons_steps),
                "tile_blocked_tensor_names": tb_names,
                "producer_step_indices": tb_prod_steps,
                "consumer_step_indices": tb_cons_steps,
                "extra_copy_descriptors": 0,
            },
            "input_tensor_indices": [
                int(x) for x in getattr(normalized, "input_tensor_indices", ())
            ],
            "output_tensor_indices": [
                int(x) for x in getattr(normalized, "output_tensor_indices", ())
            ],
            "onchip_staging": {
                "enabled": bool(getattr(normalized, "activation_placement", None) is not None),
                "slot4_onchip": bool(slot4_onchip),
                "staging_step_count": len(staging_indices),
                "staging_step_indices": [int(x) for x in staging_indices],
                "copy_in_count": sum(
                    1 for s in staging_specs if str(s.direction.value) == "copy_in"
                ),
                "copy_out_count": sum(
                    1 for s in staging_specs if str(s.direction.value) == "copy_out"
                ),
                "staged_roots": [str(s.root_name) for s in staging_specs],
                "total_onchip_bytes": int(getattr(normalized, "total_onchip_bytes", 0)),
                "arena_ddr_slot": int(getattr(normalized, "arena_ddr_slot", BUFFER_SLOT_ARENA)),
            },
        }
    else:
        normalized_info = {
            "layout_warnings": [],
            "tile_blocked_tensor_names": [],
            "internal_tile_blocked": {
                "enabled": False,
                "tile_blocked_tensor_names": [],
                "producer_step_indices": [],
                "consumer_step_indices": [],
                "extra_copy_descriptors": 0,
            },
            "input_tensor_indices": [],
            "output_tensor_indices": [],
            "onchip_staging": {
                "enabled": False,
                "slot4_onchip": False,
                "staging_step_count": 0,
                "staging_step_indices": [],
                "copy_in_count": 0,
                "copy_out_count": 0,
                "staged_roots": [],
                "total_onchip_bytes": int(required_onchip_bytes),
                "arena_ddr_slot": int(BUFFER_SLOT_ARENA),
            },
        }
    slot_bindings_meta = list(buffer_space_bindings(len(parsed.buffers)))
    if slot4_onchip and len(slot_bindings_meta) > int(BUFFER_SLOT_ARENA):
        slot_bindings_meta[int(BUFFER_SLOT_ARENA)] = {
            **slot_bindings_meta[int(BUFFER_SLOT_ARENA)],
            "space_id": int(AddrSpaceID.ONCHIP),
            "space_name": AddrSpaceID.ONCHIP.name,
        }
    template_fallback_steps = (
        [int(x) for x in getattr(built, "template_fallback_steps", ())]
        if built is not None else []
    )
    source_kind = "onnx_path" if source_path is not None else "onnx_model_or_graph_ir"

    metadata: dict[str, Any] = {
        "schema": "litenpu_v6_package_metadata_v1",
        "format": {
            "package_abi_version": int(ps.PKG_V6_ABI_VERSION),
            "magic": int(ps.PKG_V6_MAGIC),
            "header_bytes": int(ps.PKG_V6_HEADER_BYTES),
            "directory_offset": int(ps.PKG_V6_DIRECTORY_OFFSET),
            "section_entry_bytes": int(ps.SECTION_ENTRY_BYTES),
            "alignment": int(ps.PKG_ALIGNMENT),
            "plan_schema_version": int(ph.schema_version),
            "constants_format": "LCP2",
            "constants_version": int(pp.CONSTANTS_VERSION),
            "template_bytes": int(pp.TILE_TEMPLATE_BYTES),
            "op_record_bytes": int(pp.OP_RECORD_BYTES),
            "io_record_bytes": int(pp.V6_IO_RECORD_BYTES),
        },
        "abi_version": int(header.abi_version),
        "pkg_abi_version": int(header.abi_version),
        "package_abi_version": int(header.abi_version),
        "magic": int(header.magic),
        "pkg_bytes": int(total_bytes),
        "total_size": int(header.total_size),
        "header_size": int(header.header_size),
        "section_count": int(header.section_count),
        "flags": int(header.flags),
        "payload_crc32": f"0x{int(header.payload_crc32):08x}",
        "payload_crc32_int": int(header.payload_crc32),
        "graph_name": graph_name,
        "source": {
            "kind": source_kind,
            "path": source_path,
            "graph_name": graph_name,
            "num_layers": len(parsed.steps),
            "num_steps": len(parsed.steps),
            "num_inputs": len(in_meta),
            "num_outputs": len(out_meta),
            "num_io": len(io_meta),
        },
        "num_layers": len(parsed.steps),
        "num_steps": len(parsed.steps),
        "source_op_count": int(ph.source_op_count),
        "layer_names": layer_names,
        "arena_bytes": int(ph.total_arena_bytes),
        "workspace_bytes": int(ph.workspace_bytes),
        "required_onchip_bytes": int(required_onchip_bytes),
        "required_onchip_kb": int(required_onchip_kb),
        "onchip_arena_bytes": int(geom.onchip_arena_bytes),
        "scratch_offset": int(lowered.scratch_offset) if lowered is not None else 0,
        "scratch_bytes": (
            int(lowered.scratch_bytes) if lowered is not None else int(ph.workspace_bytes)
        ),
        "tile_m": int(geom.tile_m),
        "tile_n": int(geom.tile_n),
        "tile_k": int(geom.tile_k),
        "simd_k": int(geom.simd_k),
        "lanes_n": int(geom.lanes_n),
        "dma_bus_width": int(geom.dma_bus_width),
        "features": str(cfg.features_expr) if cfg is not None else "",
        "feature_mask": int(cfg.feature_mask) if cfg is not None else 0,
        "required_features": HWFeature.format_expr(required_features_mask),
        "required_feature_mask": required_features_mask,
        "hw_geometry": {**geom.fields_dict(), "hash": int(geom.hash)},
        "hw_config": {
            "tile_m": int(geom.tile_m),
            "tile_n": int(geom.tile_n),
            "tile_k": int(geom.tile_k),
            "simd_k": int(geom.simd_k),
            "lanes_n": int(geom.lanes_n),
            "dma_bus_width": int(geom.dma_bus_width),
            "onchip_arena_bytes": int(geom.onchip_arena_bytes),
            "feature_mask": int(cfg.feature_mask) if cfg is not None else 0,
            "features_expr": str(cfg.features_expr) if cfg is not None else "",
            "num_engines": int(cfg.num_engines) if cfg is not None else 1,
        },
        "input_dtype": DType(int(pkg_meta.input_dtype)).name,
        "input_dtype_code": int(pkg_meta.input_dtype),
        "output_dtype": DType(int(pkg_meta.output_dtype)).name,
        "output_dtype_code": int(pkg_meta.output_dtype),
        "input_nchw_shape": input_nchw_shape,
        "output_shape": output_shape,
        "input_offset": int(pkg_meta.input_offset),
        "input_bytes": int(pkg_meta.input_bytes),
        "input_scale": float(pkg_meta.input_scale),
        "input_zp": int(pkg_meta.input_zp),
        "output_offset": int(pkg_meta.output_offset),
        "output_bytes": int(pkg_meta.output_bytes),
        "output_scale": float(pkg_meta.output_scale),
        "output_zp": int(pkg_meta.output_zp),
        "weights_offset": int(weights_abs),
        "weights_bytes": int(pkg_meta.weights_bytes),
        "weights_constants_offset": (
            int(chdr_meta.weights_offset) if chdr_meta is not None else 0
        ),
        "epilogue_offset": int(epilogue_abs),
        "epilogue_bytes": int(pkg_meta.epilogue_bytes),
        "epilogue_constants_offset": (
            int(chdr_meta.epilogue_offset) if chdr_meta is not None else 0
        ),
        "constants_offset": int(constants_offset),
        "constants_bytes": int(len(parsed.constants)),
        "constants_header": chdr.to_dict() if chdr is not None else None,
        "constants_regions": constants_regions,
        "num_io_bindings": len(io_records),
        "io_record_count": len(io_records),
        "num_inputs": len(in_meta),
        "num_outputs": len(out_meta),
        "input_names": [m["name"] for m in in_meta],
        "output_names": [m["name"] for m in out_meta],
        "inputs": in_meta,
        "outputs": out_meta,
        "io_records": [rec.to_dict() for rec in io_records],
        "state_inout": _resolve_state_inout_metadata(parsed, io_records),
        "tensor_names": [t["name"] for t in tensors_meta],
        "tensor_roles": [t["role"] for t in tensors_meta],
        "names": [str(n) for n in parsed.names],
        "tensors": tensors_meta,
        "buffers": buffers_meta,
        "steps": steps_meta,
        "layers": steps_meta,
        "op_records": [rec.to_dict() for rec in op_records],
        "op_record_count": len(op_records),
        "buffer_space_ids": [
            int(e["space_id"]) for e in slot_bindings_meta
        ],
        "buffer_role_space_ids": {
            str(e["role"]): int(e["space_id"])
            for e in slot_bindings_meta
        },
        "template_format": {
            "kind": "HWTileDesc",
            "bytes": int(pp.HW_TILE_DESC_BYTES),
            "struct_format": str(pp.HW_TILE_DESC_FMT),
            "reloc_width_bits": 32,
            "reloc_kind": "BASE_PLUS_OFFSET",
            "reloc_fields": [name for name, _off in pp.TILE_TEMPLATE_RELOC_FIELDS],
            "reloc32_allowed_fields": [name for name, _off in pp.TILE_TEMPLATE_RELOC32_FIELDS],
            "op_set_base_supported": True,
            "op_set_base_reloc_width_bits": 64,
            "tile_order": "per_op_cmd_builder_deterministic",
        },
        "plan_stats": plan_stats_dict,
        "stats": plan_stats_dict,
        "template_count": int(plan_stats_dict.get("template_count", budget.get("template_count", 0))),
        "template_bytes": int(plan_stats_dict.get("template_bytes", budget.get("template_bytes", 0))),
        "template_step_count": int(plan_stats_dict.get("template_step_count", budget.get("template_step_count", 0))),
        "reloc_count": int(plan_stats_dict.get("reloc_count", budget.get("reloc_count", 0))),
        "reloc_bytes": int(plan_stats_dict.get("reloc_bytes", budget.get("reloc_bytes", 0))),
        "step_count": int(plan_stats_dict.get("step_count", len(parsed.steps))),
        "tensor_count": int(plan_stats_dict.get("tensor_count", len(parsed.tensors))),
        "buffer_count": int(plan_stats_dict.get("buffer_count", len(parsed.buffers))),
        "name_count": int(plan_stats_dict.get("name_count", len(parsed.names))),
        "waits_count": int(plan_stats_dict.get("waits_count", int(ph.waits_count))),
        "access_count": int(plan_stats_dict.get("access_count", int(ph.access_count))),
        "stage_count": int(plan_stats_dict.get("stage_count", int(ph.stage_count))),
        "tile_count_total": int(plan_stats_dict.get("tile_count_total", int(ph.tile_count_total))),
        "pipe_depth": int(plan_stats_dict.get("pipe_depth", int(ph.max_pipe_depth))),
        "tile_loop_steps": int(plan_stats_dict.get("tile_loop_steps", 0)),
        "wait_derivation": wait_derivation,
        "wait_derivation_stats": wait_derivation,
        "plan_budget": budget,
        "sections": budget.get("sections", {}),
        "plan_sections": budget.get("sections", {}),
        "templates": {
            "count": int(plan_stats_dict.get("template_count", budget.get("template_count", 0))),
            "step_count": int(plan_stats_dict.get("template_step_count", budget.get("template_step_count", 0))),
            "bytes": int(plan_stats_dict.get("template_bytes", budget.get("template_bytes", 0))),
            "tile_count_total": int(plan_stats_dict.get("tile_count_total", int(ph.tile_count_total))),
            "pipe_depth": int(plan_stats_dict.get("pipe_depth", int(ph.max_pipe_depth))),
        },
        "relocs": {
            "count": int(plan_stats_dict.get("reloc_count", budget.get("reloc_count", 0))),
            "bytes": int(plan_stats_dict.get("reloc_bytes", budget.get("reloc_bytes", 0))),
        },
        "diagnostics": diag_dict,
        "diagnostics_summary": _diagnostics_summary_counts(diagnostics),
        "padded_op_stats": padded_stats,
        "constraints": constraints,
        "pass_diagnostics": pass_diagnostics,
        **normalized_info,
        "template_fallback_steps": template_fallback_steps,
        **ops_info,
    }
    return _json_safe(metadata)


def build_metadata_dict(
    obj: Any,
    lowered: LoweredProgram | None = None,
    pkg_len: int | None = None,
    *,
    parsed: ps.ParsedPackage | None = None,
    graph_ir: GraphIR | None = None,
    hw_config: HardwareConfig | None = None,
    built: BuiltV6Plan | None = None,
    stats: PlanStats | None = None,
    diagnostics: Any | None = None,
    normalized_layout: Any | None = None,
    source_path: str | None = None,
) -> dict[str, Any]:
    """Build deterministic JSON-safe v6 compilation metadata.

    Accepts a :class:`CompiledPackage`, :class:`PackageMetadata` (the compatibility view
    exposed as ``compiled.header``), or a validated :class:`plan_schema.ParsedPackage`.
    For backwards-compatible call shapes ``build_metadata_dict(compiled.header,
    compiled.lowered, len(compiled.pkg_bytes))`` is also supported. Legacy binary headers
    are not accepted. Counts-only diagnostics/padded-op/constraint metadata is included;
    derived ratio fields are never serialized.
    """
    if isinstance(obj, CompiledPackage):
        parsed = parsed or obj.parsed_package or obj.v6_package
        lowered = lowered if lowered is not None else obj.lowered
        pkg_len = pkg_len if pkg_len is not None else len(obj.pkg_bytes)
        graph_ir = graph_ir if graph_ir is not None else obj.graph_ir
        stats = stats if stats is not None else obj.plan_stats
        diagnostics = diagnostics if diagnostics is not None else obj.diagnostics
        normalized_layout = (
            normalized_layout if normalized_layout is not None else obj.normalized_layout
        )
        hw_config = hw_config if hw_config is not None else (
            obj.header.hw_config if obj.header is not None else None
        )
        source_path = source_path if source_path is not None else obj.source_path
        pkg_meta = obj.header
    elif isinstance(obj, PackageMetadata):
        parsed = parsed or obj.parsed_package
        pkg_len = pkg_len if pkg_len is not None else int(obj.total_size)
        graph_ir = graph_ir if graph_ir is not None else obj.graph_ir
        hw_config = hw_config if hw_config is not None else obj.hw_config
        stats = stats if stats is not None else obj.plan_stats
        diagnostics = diagnostics if diagnostics is not None else obj.diagnostics
        normalized_layout = (
            normalized_layout if normalized_layout is not None else obj.normalized_layout
        )
        pkg_meta = obj
    elif isinstance(obj, ps.ParsedPackage):
        parsed = parsed or obj
        pkg_meta = None
    elif isinstance(obj, ps.Plan):
        if parsed is None:
            raw = ps.build_v6_package(obj)
            parsed = parse_package(raw)
            pkg_len = pkg_len if pkg_len is not None else len(raw)
        pkg_meta = None
    else:
        raise TypeError(
            "build_metadata_dict expects CompiledPackage, PackageMetadata, ParsedPackage, or "
            f"Plan; got {type(obj).__name__}."
        )
    if parsed is None:
        raise TypeError("build_metadata_dict requires a validated v6 ParsedPackage/CompiledPackage.")
    if stats is None:
        stats = compute_plan_stats(parsed)
    if diagnostics is None and lowered is not None and graph_ir is not None:
        cfg = hw_config if hw_config is not None else lowered.hw_config
        diagnostics = build_compile_diagnostics(graph_ir, lowered, cfg, strict_hw=False)
    if pkg_meta is None:
        pkg_meta = _build_package_metadata(
            parsed,
            lowered=lowered,
            hw_config=hw_config,
            normalized_layout=normalized_layout,
            stats=stats,
            diagnostics=diagnostics,
            graph_ir=graph_ir,
            pkg_bytes_len=pkg_len,
        )
    return _build_metadata_payload(
        parsed,
        lowered=lowered,
        pkg_len=pkg_len,
        graph_ir=graph_ir,
        hw_config=hw_config,
        built=built,
        stats=stats,
        diagnostics=diagnostics,
        normalized_layout=normalized_layout,
        source_path=source_path,
        pkg_meta=pkg_meta,
    )


# C Header Exporter --------------------------------------------------------------------------------

def format_c_header(
    pkg_bytes: bytes | bytearray | memoryview,
    compiled_or_lowered: Any = None,
    symbol_name: str = "litenpu_model_pkg",
    *,
    parsed: ps.ParsedPackage | None = None,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Format a deterministic C99 header with a raw v6 package byte array and v6 macros.

    Emits ``static const uint8_t <symbol_name>[]`` plus v6 package size/magic/ABI-version
    macros (``LITENPU_MODEL_PKG_MAGIC``, ``LITENPU_MODEL_PKG_ABI_VERSION == 6u``,
    ``LITENPU_MODEL_PKG_LEN``, etc.). No legacy binary structure layout assumptions are used.
    """
    del metadata  # Header content is deterministic from package bytes + symbol name.
    raw = bytes(pkg_bytes)
    lowered: LoweredProgram | None = None
    header_meta: PackageMetadata | None = None
    if isinstance(compiled_or_lowered, CompiledPackage):
        lowered = compiled_or_lowered.lowered
        header_meta = compiled_or_lowered.header
        parsed = parsed if parsed is not None else compiled_or_lowered.parsed_package
    elif isinstance(compiled_or_lowered, PackageMetadata):
        header_meta = compiled_or_lowered
        lowered = None
        parsed = parsed if parsed is not None else header_meta.parsed_package
    elif isinstance(compiled_or_lowered, LoweredProgram):
        lowered = compiled_or_lowered
    elif (
        compiled_or_lowered is not None
        and hasattr(compiled_or_lowered, "pkg_bytes")
        and hasattr(compiled_or_lowered, "header")
    ):
        lowered = getattr(compiled_or_lowered, "lowered", None)
        header_meta = compiled_or_lowered.header
        parsed = parsed if parsed is not None else getattr(compiled_or_lowered, "parsed_package", None)
    if parsed is None:
        parsed = parse_package(raw)
    if header_meta is None:
        header_meta = _build_package_metadata(parsed, lowered=lowered, pkg_bytes_len=len(raw))

    guard = f"{symbol_name.upper()}_H"
    req_mask = int(header_meta.required_feature_mask)
    lines = [
        "/*",
        " * Auto-generated by LiteNPU compiler (`litenpu.compiler.packer`).",
        " * Package ABI : 6 (v6 PKG_V6 header + section directory; LCP2 CONSTANTS)",
        f" * Layers      : {int(header_meta.num_layers)}",
        f" * Tile Config : TM={int(header_meta.tile_m)}, TN={int(header_meta.tile_n)}, "
        f"TK={int(header_meta.tile_k)}, SIMD_K={int(header_meta.simd_k)}, "
        f"LANES_N={int(header_meta.lanes_n)}, DMA_BUS={int(header_meta.dma_bus_width)}",
        f" * Features    : {HWFeature.format_expr(req_mask)} (0x{req_mask:04x})",
        f" * Package Len : {len(raw)} bytes",
        f" * Arena Bytes : {int(header_meta.arena_bytes)} bytes",
        " */",
        "",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stdint.h>",
        "",
        f"#define LITENPU_MODEL_PKG_MAGIC        0x{int(header_meta.magic):08x}u",
        f"#define LITENPU_MODEL_PKG_ABI_VERSION  {int(header_meta.abi_version)}u",
        f"#define LITENPU_MODEL_PKG_ABI          {int(header_meta.abi_version)}u",
        f"#define LITENPU_MODEL_PKG_LEN          {len(raw)}u",
        f"#define LITENPU_MODEL_PKG_TOTAL_SIZE   {int(header_meta.total_size)}u",
        f"#define LITENPU_MODEL_PKG_HEADER_SIZE  {int(header_meta.header_size)}u",
        f"#define LITENPU_MODEL_PKG_SECTION_COUNT {int(header_meta.section_count)}u",
        f"#define LITENPU_MODEL_PKG_CRC32        0x{int(header_meta.payload_crc32):08x}u",
        f"#define LITENPU_MODEL_NUM_LAYERS       {int(header_meta.num_layers)}u",
        f"#define LITENPU_MODEL_ARENA_BYTES      {int(header_meta.arena_bytes)}u",
        f"#define LITENPU_MODEL_INPUT_BYTES      {int(header_meta.input_bytes)}u",
        f"#define LITENPU_MODEL_OUTPUT_BYTES     {int(header_meta.output_bytes)}u",
        f"#define LITENPU_INPUT_DTYPE            {int(header_meta.input_dtype)}u",
        f"#define LITENPU_OUTPUT_DTYPE           {int(header_meta.output_dtype)}u",
        f"#define LITENPU_INPUT_SCALE            {float(header_meta.input_scale):.10e}f",
        f"#define LITENPU_INPUT_ZP               ({int(header_meta.input_zp)})",
        f"#define LITENPU_OUTPUT_SCALE           {float(header_meta.output_scale):.10e}f",
        f"#define LITENPU_OUTPUT_ZP              ({int(header_meta.output_zp)})",
    ]
    in_b = [
        rec for rec in header_meta.io_records
        if int(rec.direction) in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)
    ]
    out_b = [
        rec for rec in header_meta.io_records
        if int(rec.direction) in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)
    ]
    if not in_b:
        in_b = [r for r in header_meta.input_names]
    if not out_b:
        out_b = [r for r in header_meta.output_names]
    n_in = len(in_b) if in_b else 1
    n_out = len(out_b) if out_b else 1
    lines.extend([
        f"#define LITENPU_MODEL_NUM_INPUTS       {n_in}u",
        f"#define LITENPU_MODEL_NUM_OUTPUTS      {n_out}u",
    ])
    if any(not isinstance(b, str) for b in in_b) or any(not isinstance(b, str) for b in out_b):
        for i, b in enumerate(in_b):
            if isinstance(b, str):
                continue
            lines.extend([
                f"#define LITENPU_MODEL_IN{i}_BYTES   {int(b.byte_size)}u",
                f"#define LITENPU_MODEL_IN{i}_DTYPE   {int(b.dtype)}u",
                f"#define LITENPU_MODEL_IN{i}_SCALE   {float(b.scale):.10e}f",
                f"#define LITENPU_MODEL_IN{i}_ZP      ({int(b.zp)})",
            ])
        for i, b in enumerate(out_b):
            if isinstance(b, str):
                continue
            lines.extend([
                f"#define LITENPU_MODEL_OUT{i}_BYTES  {int(b.byte_size)}u",
                f"#define LITENPU_MODEL_OUT{i}_DTYPE  {int(b.dtype)}u",
                f"#define LITENPU_MODEL_OUT{i}_SCALE  {float(b.scale):.10e}f",
                f"#define LITENPU_MODEL_OUT{i}_ZP     ({int(b.zp)})",
            ])
    lines.extend([
        "",
        f"static const uint8_t {symbol_name}[{len(raw)}] __attribute__((aligned(64))) = {{",
    ])
    row_size = 16
    for start in range(0, len(raw), row_size):
        chunk = raw[start:start + row_size]
        hex_items = ", ".join(f"0x{b:02x}" for b in chunk)
        comma = "," if (start + row_size) < len(raw) else ""
        lines.append(f"    {hex_items}{comma}")
    lines.extend([
        "};",
        "",
        f"#endif /* {guard} */",
        "",
    ])
    return "\n".join(lines)


# Layer OP Counts ----------------------------------------------------------------------------------

def _resolve_layer_descs_for_ops(obj: Any) -> list[LayerDesc]:
    if obj is None:
        return []
    if isinstance(obj, ps.ParsedPackage):
        return _layer_descs_from_parsed(obj)
    if isinstance(obj, ps.Plan):
        raw = ps.build_v6_package(obj)
        return _layer_descs_from_parsed(parse_package(raw))
    if hasattr(obj, "lowered") and getattr(obj, "lowered") is not None:
        return list(getattr(obj.lowered, "layer_descs", ()) or ())
    if hasattr(obj, "layer_descs"):
        return list(getattr(obj, "layer_descs", ()) or ())
    if hasattr(obj, "steps") and hasattr(obj, "io_records"):
        return [
            s.layer_desc for s in getattr(obj, "steps", ()) if hasattr(s, "layer_desc")
        ]
    return list(obj)


def compute_layer_ops(layer_descs: Any, tile_m: int | None = 16) -> dict:
    """Compute per-inference logical and tile-padded MAC / OP counts across HW-accelerated layers.

    Accepts a sequence of ``LayerDesc`` records (legacy/lowered descriptor form), a
    ``NormalizedPlan``, a ``CompiledPackage``, or a validated v6 ``ParsedPackage``/``Plan``.
    No legacy binary package object is required.
    """
    descs = _resolve_layer_descs_for_ops(layer_descs)
    logical_macs = 0
    padded_macs = 0
    logical_w4_macs = 0
    padded_w4_macs = 0
    logical_pw_ops = 0
    tm = max(1, int(16 if tile_m is None else tile_m))
    for d in descs:
        if not (int(d.flags) & int(LayerFlags.HW_ACCELERATED)):
            continue
        m_logical = int(d.out_h) * int(d.out_w)
        n_logical = int(d.out_c)
        if int(d.op_type) in (int(OpType.GEMM), int(OpType.CONV2D)):
            if int(d.op_type) == int(OpType.CONV2D):
                kh_u, kw_u, _, _ = d.unpack_kernel()
                kh = max(kh_u, 1)
                kw = max(kw_u, 1)
                groups = max(1, int(d.aux_u16))
                k_logical = kh * kw * (int(d.in_c) // groups)
            else:
                k_logical = int(d.in_c)
            l_mac = m_logical * n_logical * k_logical
            p_mac = int(d.m_padded) * int(d.n_padded) * int(d.k_padded)
            logical_macs += l_mac
            padded_macs += p_mac
            if int(d.w_dtype) in (int(DType.INT4), int(DType.UINT4)):
                logical_w4_macs += l_mac
                padded_w4_macs += p_mac
        elif int(d.op_type) == int(OpType.BATCHED_MATMUL):
            batch = max(1, int(d.aux_u16))
            m_per = (
                int(d.in_w)
                if (batch > 1 and d.in_h == batch and d.out_h == batch)
                else (int(d.out_h) * int(d.out_w))
            )
            k_logical = int(d.in_c)
            logical_macs += batch * m_per * n_logical * k_logical
            m_pad_tot = batch * align_up(m_per, tm)
            padded_macs += m_pad_tot * int(d.n_padded) * int(d.k_padded)
        elif int(d.op_type) == int(OpType.DEPTHWISE_CONV2D):
            kh_u, kw_u, _, _ = d.unpack_kernel()
            kh = max(kh_u, 1)
            kw = max(kw_u, 1)
            logical_macs += m_logical * n_logical * (kh * kw)
            padded_macs += int(d.m_padded) * int(d.n_padded) * (kh * kw)
        elif int(d.op_type) in (
            int(OpType.LAYERNORM),
            int(OpType.RMSNORM),
            int(OpType.SOFTMAX),
        ):
            base_m = int(d.out_h) * int(d.out_w)
            is_causal = (int(d.op_type) == int(OpType.SOFTMAX)) and bool(int(d.reserved0) & 1)
            batch = int(d.aux_u16) if ((not is_causal) and int(d.aux_u16) > 1 and int(d.m_padded) != base_m) else 1
            mult_ops = 4 if int(d.op_type) == int(OpType.LAYERNORM) else 3
            logical_pw_ops += mult_ops * base_m * batch * n_logical
        elif int(d.op_type) == int(OpType.TRANSPOSE_2D):
            if int(d.reserved0) == 0:  # MAT2D
                m_rows = int(d.out_c)
                n_cols = int(d.in_c)
                in_tot = int(d.in_h) * int(d.in_w)
                batch = int(d.aux_u16) if int(d.aux_u16) > 1 else (in_tot // max(1, m_rows))
                logical_pw_ops += max(1, batch) * m_rows * n_cols
            else:
                logical_pw_ops += m_logical * n_logical
        elif int(d.op_type) in (
            int(OpType.MAXPOOL2D),
            int(OpType.AVGPOOL2D),
            int(OpType.GLOBAL_AVGPOOL2D),
            int(OpType.GLOBAL_MAXPOOL2D),
            int(OpType.ELEMWISE_ADD),
            int(OpType.ELEMWISE_MUL),
            int(OpType.LUT_ACT),
        ):
            logical_pw_ops += m_logical * n_logical

    return {
        "logical_macs_per_inf": int(logical_macs),
        "logical_ops_per_inf": int(2 * logical_macs + logical_pw_ops),
        "padded_macs_per_inf": int(padded_macs),
        "padded_ops_per_inf": int(2 * padded_macs + logical_pw_ops),
        "logical_w4_macs_per_inf": int(logical_w4_macs),
        "padded_w4_macs_per_inf": int(padded_w4_macs),
    }


# End-to-End v6 Compile Helper ---------------------------------------------------------------------

def compile_onnx_to_package(
    onnx_path: str | onnx.ModelProto,
    hw_config: HardwareConfig = HardwareConfig(),
    output_pkg_path: str | os.PathLike[str] | None = None,
    output_c_header_path: str | os.PathLike[str] | None = None,
    output_meta_json_path: str | os.PathLike[str] | None = None,
    c_symbol_name: str = "litenpu_model_pkg",
    include_io_bindings: bool = True,
    *,
    padded_row_align_bytes: int | None = None,
    max_k_chunk: int = DEFAULT_MAX_K_CHUNK,
    binding_mode: str = "base_reg",
    strict_hw: bool = False,
    source_path: str | None = None,
    state_inout: str | tuple[str, str] | Sequence[str | tuple[str, str]] | None = None,
    activation_placement: ActivationPlacementPlan | None = None,
    placement_policy: ActivationPlacementPolicy | None = None,
    onchip_io_staging: str | None = None,
    internal_tile_blocked: str | None = None,
) -> CompiledPackage:
    """End-to-end v6 compiler entry: ONNX QDQ -> GraphIR -> lower -> v6 plan -> v6 package.

    Uses the explicit lowering pass pipeline (``lower_graph_ir_with_diagnostics``), the WP3
    full layout normalizer/plan builder (``build_v6_plan_from_graph_ir``), and
    ``plan_schema.build_v6_package`` to emit a deterministic v6 package with LCP2 CONSTANTS.
    Target geometry/features are taken explicitly from ``hw_config`` (validated before
    lowering; no silent geometry fallback). ``include_io_bindings`` is accepted for call
    compatibility only: v6 packages always carry their IO records in the LCP2 CONSTANTS
    io_records region. Optional ``state_inout`` enables v0 single-pair ``STATE_INOUT``
    emission (``"IN=OUT"`` or ``(in_name, out_name)``; ADR-0018). Optional
    ``activation_placement``, ``placement_policy``, or ``onchip_io_staging``
    (``"off"``, ``"auto"``, ``"force_m1"``) enables ADR-0026 ONCHIP activation placement
    and standalone pure-HW ``COPY_2D`` graph-IO staging. Optional ``internal_tile_blocked``
    (``"auto"`` default or ``"off"``) controls ADR-0026 RW-3.1 internal pure-HW
    producer->consumer ``TILE_BLOCKED_OUT -> TILE_BLOCKED_IN`` lowering/emission.
    """
    if not isinstance(hw_config, HardwareConfig):
        raise TypeError(f"hw_config must be HardwareConfig, got {type(hw_config).__name__}.")
    validate_geometry(hw_config)
    state_pair = pp.parse_state_inout_spec(state_inout)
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
    graph_ir = extract_onnx_qdq_graph(onnx_path)
    lowered, _pass_diagnostics = lower_graph_ir_with_diagnostics(
        graph_ir,
        hw_config=hw_config,
        allow_tile_blocked=allow_tb,
        fold_identity_layout=(padded_row_align_bytes is None),
    )
    if state_pair is not None:
        setattr(lowered, "_state_inout", state_pair)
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
    if built.hw_geometry != ps.hw_geometry_from_hw_config(hw_config):
        raise ValueError(
            "Compiled v6 plan hw_geometry does not match the explicit target hw_config."
        )
    pkg_bytes = ps.build_v6_package(built.plan)
    parsed = parse_package(
        pkg_bytes,
        hw_config=hw_config,
        expected_hw_geometry=built.hw_geometry,
    )
    stats = compute_plan_stats(parsed, pkg_bytes=pkg_bytes)
    diagnostics = build_compile_diagnostics(
        graph_ir,
        lowered,
        hw_config,
        strict_hw=bool(strict_hw),
    )
    metadata = build_metadata_dict(
        parsed,
        lowered,
        len(pkg_bytes),
        graph_ir=graph_ir,
        hw_config=hw_config,
        built=built,
        stats=stats,
        diagnostics=diagnostics,
        normalized_layout=built.normalized_layout,
        source_path=source_path,
    )
    header_meta = _build_package_metadata(
        parsed,
        lowered=lowered,
        hw_config=hw_config,
        normalized_layout=built.normalized_layout,
        stats=stats,
        diagnostics=diagnostics,
        graph_ir=graph_ir,
        pkg_bytes_len=len(pkg_bytes),
    )

    pkg_path_s: str | None = None
    c_header_path_s: str | None = None
    meta_json_path_s: str | None = None
    if output_pkg_path is not None:
        pkg_path_s = os.fspath(output_pkg_path)
        parent = os.path.dirname(os.path.abspath(pkg_path_s))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(pkg_path_s, "wb") as f:
            f.write(pkg_bytes)
    if output_c_header_path is not None:
        c_header_path_s = os.fspath(output_c_header_path)
        parent = os.path.dirname(os.path.abspath(c_header_path_s))
        if parent:
            os.makedirs(parent, exist_ok=True)
        c_text = format_c_header(
            pkg_bytes,
            lowered,
            symbol_name=c_symbol_name,
            parsed=parsed,
            metadata=metadata,
        )
        with open(c_header_path_s, "w", encoding="utf-8") as f:
            f.write(c_text)
    if output_meta_json_path is not None:
        meta_json_path_s = os.fspath(output_meta_json_path)
        parent = os.path.dirname(os.path.abspath(meta_json_path_s))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(meta_json_path_s, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, allow_nan=False)

    return CompiledPackage(
        graph_ir=graph_ir,
        lowered=lowered,
        header=header_meta,
        pkg_bytes=pkg_bytes,
        pkg_path=pkg_path_s,
        c_header_path=c_header_path_s,
        meta_json_path=meta_json_path_s,
        plan=built.plan,
        parsed_package=parsed,
        v6_package=parsed,
        diagnostics=diagnostics,
        metadata=metadata,
        plan_stats=stats,
        normalized_layout=built.normalized_layout,
        hw_geometry=built.hw_geometry,
        source_path=source_path,
    )


__all__ = [
    "CompiledPackage",
    "PackageMetadata",
    "PackageParseError",
    "build_metadata_dict",
    "compile_onnx_to_package",
    "compute_layer_ops",
    "format_c_header",
    "parse_package",
    "parse_v6_package_bytes",
]
