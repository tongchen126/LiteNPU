#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 3A canonical tensor/layout/quant and ExecutionPlan schema/validator module.

This module is the Python counterpart of the internal C contract headers
`litenpu_plan.h`, `litenpu_reloc.h`, and `litenpu_layout.h`, and uses the generated
constants from `compiler/_plan_contract_gen.py` (sole source: `spec/plan_contract.json`).

Scope (contract/schema/primitives only; no compiler lowering or runtime executor):
  - fixed-width little-endian wire dataclasses and deterministic pack/unpack helpers;
  - deterministic v6 package builder (`build_v6_package` / `serialize_v6_package`)
    with section directory/TLV, alignment/padding, CRC32 and FNV-1a 64 hashes;
  - `parse_v6_package` with strict magic/ABI-before-payload validation and
    single-EXEC_PLAN cardinality (`LITENPU_ERR_PLAN_COUNT`);
  - semantic validation of tensors/buffers/steps/waits/access conflicts/tile_loop,
    names/source_op refs, relocations, and hardware-geometry fingerprint;
  - pure address-independent relocation application (`apply_relocations`);
  - compiler-side waits derivation helper (`derive_waits_from_access`).

v6 package layout (all integers little-endian):
  Header `lp_pkg_v6_header_t` (128B) at offset 0, followed by section directory at
  `LP_PKG_V6_DIRECTORY_OFFSET` (128): `section_count` x `lp_section_entry_t` (32B).
  Section payloads start at/after the directory end, aligned to entry.alignment (64B).
  Payload sections in canonical order are:
    EXEC_PLAN (1): one `lp_plan_header_t` (128B)
    TENSORS   (2): `tensor_count` x `lp_tensor_desc_t` (208B)
    STEPS     (3): `step_count` x `lp_step_t` (56B), then `waits_count` x u32 step
                   indices, then `access_count` x `lp_access_t` (16B), then
                   `stage_count` x `lp_tile_stage_t` (16B). Step/stage offsets are
                   element indices into these pools.
    BUFFERS   (4): `buffer_count` x `lp_buffer_slot_t` (24B; slot == index)
    TEMPLATES (5): raw address-free descriptor template bytes
    RELOCS    (6): `reloc_count` x `lp_reloc_t` (16B)
    NAMES     (7): `name_count` entries of [u32 LE byte length][UTF-8 bytes]
    CONSTANTS (8): raw weights/quant/step-payload bytes
  NAMES and CONSTANTS may be absent/empty; the other required sections must be
  present. Exactly one EXEC_PLAN section is required in v6.

Generic COMPUTE_HW step payload convention (R1 GEMM / mock plan):
  A step carries `payload_kind` (closed: NONE=0, GEMM=1), `payload_offset` and
  `payload_size` referring into the CONSTANTS section. For `payload_kind == GEMM`,
  payload_size must equal 32 and the bytes decode to `lp_compute_payload_t`:
  op_kind/flags, tensor references (input, input2, weight, output, epilogue, lut;
  index into TENSORS, `LP_GEMM_TENSOR_REF_NONE`=65535 for absent) and optional
  `params_offset/params_size` range inside CONSTANTS. `payload_kind == NONE` allows
  zero-length payload or opaque bytes inside CONSTANTS.

Waits/access semantics (`lp_step_t.flags` uses `LP_STEP_FLAG_*`; reserved flag bits
except `LP_STEP_FLAG_EXPLICIT_DEPS` must be zero):
  `steps[]` order is submission order. Explicit `waits_on` entries must reference
  strictly prior step indices. A step with `flags & LP_STEP_FLAG_EXPLICIT_DEPS != 0`
  has an authoritative `waits_on` list: an empty list means NO dependencies (the step
  may overlap later steps subject to access conflict closure). Without the flag,
  empty `waits_on` defaults to depending on the previous step (conservative serial),
  while non-empty `waits_on` uses the listed prior indices. Compiler-emitted plans
  should set `LP_STEP_FLAG_EXPLICIT_DEPS` on every step and emit derived waits
  (including empty for true independence). Effective dependency closure is checked
  against `access[]` intervals: any pair without a transitive wait dependency that
  overlaps on the same buffer_slot with at least one WRITE/RW access is rejected with
  `LITENPU_ERR_BAD_PLAN` reporting buffer_slot and byte intervals. Compiler derives
  explicit waits from hazards via `derive_waits_from_access`; runtime only
  validates/executes.

Tile loop (`tile_loop {tile_count, pipe_depth, stages[]}`):
  COMPUTE_HW steps may carry a declarative `tile_loop`. Stages are ordered with
  non-decreasing `lag <= pipe_depth` (lag == 0 when pipe_depth == 0). Stage access
  entries use `lp_access_t.flags` as the workspace copy index
  (`LP_ACCESS_FLAG_COPY_INDEX_SHIFT/MASK`); non-stage step access entries must have
  `flags == 0`. Stage copy indices must be `< buffer.copies` when buffers are
  supplied, and when pipe_depth > 0 every buffer slot written by a stage (WRITE/RW)
  needs `copies >= pipe_depth`. Conservative deterministic conflict rules are
  enforced across distinct stages: stages sharing an `engine_id` whose active tile
  schedule windows overlap (active cycles `[lag, lag + tile_count - 1]`) are rejected
  as `BAD_PLAN` (resource conflict), and so are overlapping accesses to the same
  `buffer_slot`, same copy index, at least one WRITE/RW, and overlapping stage
  schedule windows. An active `tile_loop` on COMPUTE_HW requires `tile_count >= 1`,
  at least one stage, and at least one stage with `engine_id == EngineId.TILE` at
  `lag == 0` binding tile `i` to template/descriptor `i` (`LP_ERR_BAD_PLAN` with
  `reason="stage_template_binding"` and expected engine/lag/stage_count details
  otherwise). Non-TILE stages are future/simulator-only schema constructs, not
  hardware execution semantics. An active tile_loop on COMPUTE_HW also requires
  `template_size == tile_count * 64`.

ABI v3 capability gate:
  Frozen hardware ABI v3 has no cross-tile double buffering, so active
  `pipe_depth > 0` is well-formed schema but deterministically rejected with
  `LITENPU_ERR_UNSUPPORTED_OP` by default. Schema shape/range violations always
  remain `LITENPU_ERR_BAD_PLAN`. Schema-only future tests may pass
  `allow_pipelined=True` (or set bit 0 in `abi_capabilities`, see
  `PLAN_CAP_PIPELINED_TILE_LOOP`) to `validate_tile_loop`, `validate_plan`, or
  `parse_v6_package`.

Templates & relocations:
  `PlanHeader.template_count` is the total number of 64-byte descriptor templates in
  the TEMPLATES section (`len(templates) // 64`); template-bearing step ranges must
  be 64-byte aligned/multiples of 64. When template bytes are supplied to
  `validate_relocations`/`apply_relocations` (always done by `validate_plan` /
  `parse_v6_package`), relocations must target real 64-byte hardware templates:
  width 32 targets only the allowed 4-byte-aligned HWTileDesc offset operand fields
  of a `TILE` template, and width 64 is only allowed on the contiguous `{w1,w2}`
  (`template_start + 4`) payload of an `OP_SET_BASE` pseudo-descriptor template with
  `space_id` in 0..6. Buffer slots have no frozen space-id field, so validator checks
  are limited to template opcode/field/alignment/space_id (slot binding space
  consistency is a runtime binding-time check).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import IntEnum
from types import MappingProxyType
from typing import Any, Mapping, Sequence
import struct

from litenpu.common import DType, HardwareConfig, LOWBIT_GROUP_SIZES, compute_crc32
from litenpu.compiler._plan_contract_gen import *  # noqa: F401,F403

# Re-exported Contract Aliases ---------------------------------------------------------------------

PKG_V6_MAGIC = LP_PKG_V6_MAGIC
PKG_V6_ABI_VERSION = LP_PKG_V6_ABI_VERSION
PKG_V6_HEADER_BYTES = LP_PKG_V6_HEADER_BYTES
PKG_V6_DIRECTORY_OFFSET = LP_PKG_V6_DIRECTORY_OFFSET
SECTION_ENTRY_BYTES = LP_SECTION_ENTRY_BYTES
PKG_ALIGNMENT = LP_PKG_ALIGNMENT
PLAN_SCHEMA_VERSION = LP_PLAN_SCHEMA_VERSION
LITENPU_PKG_V6_MAGIC = LP_PKG_V6_MAGIC
LITENPU_PKG_V6_ABI_VERSION = LP_PKG_V6_ABI_VERSION

SECTION_ID_EXEC_PLAN = LP_SECTION_ID_EXEC_PLAN
SECTION_ID_TENSORS = LP_SECTION_ID_TENSORS
SECTION_ID_STEPS = LP_SECTION_ID_STEPS
SECTION_ID_BUFFERS = LP_SECTION_ID_BUFFERS
SECTION_ID_TEMPLATES = LP_SECTION_ID_TEMPLATES
SECTION_ID_RELOCS = LP_SECTION_ID_RELOCS
SECTION_ID_NAMES = LP_SECTION_ID_NAMES
SECTION_ID_CONSTANTS = LP_SECTION_ID_CONSTANTS

SECTION_EXEC_PLAN = SECTION_ID_EXEC_PLAN
SECTION_TENSORS = SECTION_ID_TENSORS
SECTION_STEPS = SECTION_ID_STEPS
SECTION_BUFFERS = SECTION_ID_BUFFERS
SECTION_TEMPLATES = SECTION_ID_TEMPLATES
SECTION_RELOCS = SECTION_ID_RELOCS
SECTION_NAMES = SECTION_ID_NAMES
SECTION_CONSTANTS = SECTION_ID_CONSTANTS

SECTION_IDS = MappingProxyType({
    "EXEC_PLAN": SECTION_ID_EXEC_PLAN,
    "TENSORS": SECTION_ID_TENSORS,
    "STEPS": SECTION_ID_STEPS,
    "BUFFERS": SECTION_ID_BUFFERS,
    "TEMPLATES": SECTION_ID_TEMPLATES,
    "RELOCS": SECTION_ID_RELOCS,
    "NAMES": SECTION_ID_NAMES,
    "CONSTANTS": SECTION_ID_CONSTANTS,
})
SECTION_NAMES = MappingProxyType({v: k for k, v in SECTION_IDS.items()})
ERROR_CODES = MappingProxyType({
    k: int(v) for k, v in LP_ERRORS.items()
})

LP_ERR_OK = LITENPU_OK
LP_ERR_NULL_PTR = LITENPU_ERR_NULL_PTR
LP_ERR_ALIGNMENT = LITENPU_ERR_ALIGNMENT
LP_ERR_BAD_MAGIC = LITENPU_ERR_BAD_MAGIC
LP_ERR_BAD_ABI = LITENPU_ERR_BAD_ABI
LP_ERR_PKG_TRUNCATED = LITENPU_ERR_PKG_TRUNCATED
LP_ERR_CRC_MISMATCH = LITENPU_ERR_CRC_MISMATCH
LP_ERR_ARENA_TOO_SMALL = LITENPU_ERR_ARENA_TOO_SMALL
LP_ERR_HW_CAPS_MISMATCH = LITENPU_ERR_HW_CAPS_MISMATCH
LP_ERR_UNSUPPORTED_OP = LITENPU_ERR_UNSUPPORTED_OP
LP_ERR_UNSUPPORTED_DTYPE = LITENPU_ERR_UNSUPPORTED_DTYPE
LP_ERR_BOUNDS = LITENPU_ERR_BOUNDS
LP_ERR_INVALID_ARG = LITENPU_ERR_INVALID_ARG
LP_ERR_BAD_PACKAGE = LITENPU_ERR_BAD_PACKAGE
LP_ERR_BAD_PLAN = LITENPU_ERR_BAD_PLAN
LP_ERR_PLAN_COUNT = LITENPU_ERR_PLAN_COUNT

TENSOR_REF_NONE = LP_TENSOR_REF_NONE
GEMM_TENSOR_REF_NONE = LP_GEMM_TENSOR_REF_NONE
NAME_REF_NONE = LP_NAME_REF_NONE
SOURCE_OP_INDEX_NONE = LP_SOURCE_OP_INDEX_NONE
STEP_FLAG_EXPLICIT_DEPS = LP_STEP_FLAG_EXPLICIT_DEPS
STEP_FLAGS_MASK = LP_STEP_FLAGS_MASK
STEP_FLAGS_RESERVED_MASK = LP_STEP_FLAGS_RESERVED_MASK
ACCESS_FLAG_COPY_INDEX_SHIFT = LP_ACCESS_FLAG_COPY_INDEX_SHIFT
ACCESS_FLAG_COPY_INDEX_MASK = LP_ACCESS_FLAG_COPY_INDEX_MASK
ACCESS_FLAGS_MASK = LP_ACCESS_FLAGS_MASK
ACCESS_FLAGS_RESERVED_MASK = LP_ACCESS_FLAGS_RESERVED_MASK

# Future capability bit (not advertised by frozen HW ABI v3): schema-only tests may
# pass `allow_pipelined=True` or set this bit in `abi_capabilities`.
PLAN_CAP_PIPELINED_TILE_LOOP = 1 << 0

PLAN_HEADER_RESERVED_WORDS = 12
NAME_REF_NONE = LP_NAME_REF_NONE

# Closed Python Enums ------------------------------------------------------------------------------

class LayoutKind(IntEnum):
    RAW = LP_LAYOUT_KIND_RAW
    PADDED_ROW = LP_LAYOUT_KIND_PADDED_ROW
    TILED_BLOCKED = LP_LAYOUT_KIND_TILED_BLOCKED
    ONCHIP = LP_LAYOUT_KIND_ONCHIP


class StepKind(IntEnum):
    COMPUTE_HW = LP_STEP_KIND_COMPUTE_HW
    COMPUTE_CPU = LP_STEP_KIND_COMPUTE_CPU
    COPY_STRIDED = LP_STEP_KIND_COPY_STRIDED
    PAD_TAIL = LP_STEP_KIND_PAD_TAIL
    TRANSPOSE = LP_STEP_KIND_TRANSPOSE
    COMPACT_ROWS = LP_STEP_KIND_COMPACT_ROWS
    QUANTIZE = LP_STEP_KIND_QUANTIZE
    DEQUANTIZE = LP_STEP_KIND_DEQUANTIZE
    SYNC_RANGE = LP_STEP_KIND_SYNC_RANGE


class EngineId(IntEnum):
    TILE = LP_ENGINE_ID_TILE
    DMA2D = LP_ENGINE_ID_DMA2D
    NORM_REDUCE = LP_ENGINE_ID_NORM_REDUCE
    POINTWISE = LP_ENGINE_ID_POINTWISE
    TRANSPOSE = LP_ENGINE_ID_TRANSPOSE
    CPU = LP_ENGINE_ID_CPU
    SYNC = LP_ENGINE_ID_SYNC


class AccessMode(IntEnum):
    READ = LP_ACCESS_MODE_READ
    WRITE = LP_ACCESS_MODE_WRITE
    RW = LP_ACCESS_MODE_RW


class QuantMode(IntEnum):
    NONE = LP_QUANT_MODE_NONE
    PER_TENSOR_AFFINE = LP_QUANT_MODE_PER_TENSOR_AFFINE
    PER_TENSOR_SYM = LP_QUANT_MODE_PER_TENSOR_SYM
    PER_CHANNEL_SYM = LP_QUANT_MODE_PER_CHANNEL_SYM
    GROUP_SYM = LP_QUANT_MODE_GROUP_SYM


class RelocWidth(IntEnum):
    W32 = LP_RELOC_WIDTH_32
    W64 = LP_RELOC_WIDTH_64
    BITS_32 = LP_RELOC_WIDTH_32
    BITS_64 = LP_RELOC_WIDTH_64


class RelocKind(IntEnum):
    ABS_BASE = LP_RELOC_KIND_ABS_BASE
    BASE_PLUS_OFFSET = LP_RELOC_KIND_BASE_PLUS_OFFSET


class PayloadKind(IntEnum):
    NONE = LP_PAYLOAD_KIND_NONE
    GEMM = LP_PAYLOAD_KIND_GEMM


class BufferOwner(IntEnum):
    UNSPECIFIED = LP_BUFFER_OWNER_UNSPECIFIED
    WEIGHTS = LP_BUFFER_OWNER_WEIGHTS
    ARENA = LP_BUFFER_OWNER_ARENA
    INPUT = LP_BUFFER_OWNER_INPUT
    OUTPUT = LP_BUFFER_OWNER_OUTPUT
    CONSTANT = LP_BUFFER_OWNER_CONSTANT
    SCRATCH = LP_BUFFER_OWNER_SCRATCH


_LAYOUT_KINDS = frozenset(int(v) for v in LayoutKind)
_STEP_KINDS = frozenset(int(v) for v in StepKind)
_ENGINE_IDS = frozenset(int(v) for v in EngineId)
_ACCESS_MODES = frozenset(int(v) for v in AccessMode)
_QUANT_MODES = frozenset(int(v) for v in QuantMode)
_PAYLOAD_KINDS = frozenset(int(v) for v in PayloadKind)
_BUFFER_OWNERS = frozenset(int(v) for v in BufferOwner)
_DTYPE_VALUES = frozenset(int(v) for v in DType)


# Deterministic Error Type & Helpers ---------------------------------------------------------------

class PlanValidationError(Exception):
    """Deterministic plan/package validation failure carrying numeric `code` + `details`."""

    def __init__(self, code: int, message: str, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = int(code)
        self.message = str(message)
        self.details = dict(details) if details is not None else {}

    def __str__(self) -> str:
        return self.message


def _fail(code: int, message: str, **details: Any) -> None:
    raise PlanValidationError(code, message, details)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_int(value: Any, name: str, *, minimum: int | None = None, maximum: int | None = None) -> int:
    if not _is_int(value):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    val = int(value)
    if minimum is not None and val < minimum:
        raise ValueError(f"{name} ({val}) must be >= {minimum}.")
    if maximum is not None and val > maximum:
        raise ValueError(f"{name} ({val}) must be <= {maximum}.")
    return val


def _check_len(data: bytes | bytearray | memoryview, expected: int, name: str) -> bytes:
    raw = bytes(data)
    if len(raw) != expected:
        raise ValueError(f"{name} must be exactly {expected} bytes, got {len(raw)}.")
    return raw


def _crc32(data: bytes) -> int:
    return int(compute_crc32(data))


def _fnv1a64(data: bytes) -> int:
    h = LP_HW_GEOMETRY_HASH_FNV1A64_OFFSET_BASIS
    prime = LP_HW_GEOMETRY_HASH_FNV1A64_PRIME
    for byte in data:
        h ^= byte
        h = (h * prime) & 0xFFFFFFFFFFFFFFFF
    return h


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _hw_fields_to_bytes(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    simd_k: int,
    lanes_n: int,
    dma_bus_width: int,
    onchip_arena_bytes: int,
) -> bytes:
    return struct.pack(
        "<7I",
        _require_int(tile_m, "tile_m", minimum=0, maximum=0xFFFFFFFF),
        _require_int(tile_n, "tile_n", minimum=0, maximum=0xFFFFFFFF),
        _require_int(tile_k, "tile_k", minimum=0, maximum=0xFFFFFFFF),
        _require_int(simd_k, "simd_k", minimum=0, maximum=0xFFFFFFFF),
        _require_int(lanes_n, "lanes_n", minimum=0, maximum=0xFFFFFFFF),
        _require_int(dma_bus_width, "dma_bus_width", minimum=0, maximum=0xFFFFFFFF),
        _require_int(onchip_arena_bytes, "onchip_arena_bytes", minimum=0, maximum=0xFFFFFFFF),
    )


# Wire Dataclasses: Quant/Memory/Tensor ------------------------------------------------------------

@dataclass(frozen=True)
class QuantDesc:
    mode: int = LP_QUANT_MODE_NONE
    flags: int = 0
    reserved0: int = 0
    zero_point: int = 0
    scale_ref: int = 0
    scale_count: int = 0
    channel_offset: int = 0
    group_size: int = 0
    group_scale_ref: int = 0
    zp_ref: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            "<BBHiIIIIII",
            _require_int(self.mode, "mode", minimum=0, maximum=0xFF),
            _require_int(self.flags, "flags", minimum=0, maximum=0xFF),
            _require_int(self.reserved0, "reserved0", minimum=0, maximum=0xFFFF),
            _require_int(self.zero_point, "zero_point", minimum=-0x80000000, maximum=0x7FFFFFFF),
            _require_int(self.scale_ref, "scale_ref", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.scale_count, "scale_count", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.channel_offset, "channel_offset", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.group_size, "group_size", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.group_scale_ref, "group_scale_ref", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.zp_ref, "zp_ref", minimum=0, maximum=0xFFFFFFFF),
        )

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "QuantDesc":
        raw = _check_len(data, LP_QUANT_DESC_BYTES, "QuantDesc")
        vals = struct.unpack("<BBHiIIIIII", raw)
        return cls(*vals)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "flags": self.flags,
            "reserved0": self.reserved0,
            "zero_point": self.zero_point,
            "scale_ref": self.scale_ref,
            "scale_count": self.scale_count,
            "channel_offset": self.channel_offset,
            "group_size": self.group_size,
            "group_scale_ref": self.group_scale_ref,
            "zp_ref": self.zp_ref,
        }


@dataclass(frozen=True)
class MemorySpan:
    buffer_slot: int = 0
    flags: int = 0
    byte_offset: int = 0
    byte_len: int = 0
    reserved: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            "<HHIII",
            _require_int(self.buffer_slot, "buffer_slot", minimum=0, maximum=0xFFFF),
            _require_int(self.flags, "flags", minimum=0, maximum=0xFFFF),
            _require_int(self.byte_offset, "byte_offset", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.byte_len, "byte_len", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.reserved, "reserved", minimum=0, maximum=0xFFFFFFFF),
        )

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "MemorySpan":
        raw = _check_len(data, LP_MEMORY_SPAN_BYTES, "MemorySpan")
        return cls(*struct.unpack("<HHIII", raw))


def _coerce_quant_desc(value: Any) -> QuantDesc:
    if isinstance(value, QuantDesc):
        return value
    if value is None:
        return QuantDesc()
    if isinstance(value, Mapping):
        return QuantDesc(**dict(value))
    _fail(LP_ERR_BAD_PLAN, "quant must be QuantDesc or mapping", value=repr(value))


def _coerce_memory_span(value: Any) -> MemorySpan:
    if isinstance(value, MemorySpan):
        return value
    if isinstance(value, Mapping):
        return MemorySpan(**dict(value))
    _fail(LP_ERR_BAD_PLAN, "span must be MemorySpan or mapping", value=repr(value))


def _pad_tuple(values: Sequence[int] | None, length: int, name: str) -> tuple[int, ...]:
    if values is None:
        values = ()
    seq_checked: list[int] = []
    for v in values:
        seq_checked.append(_require_int(v, name, minimum=0, maximum=0xFFFFFFFF))
    seq = tuple(seq_checked)
    if len(seq) > length:
        raise ValueError(f"{name} has {len(seq)} entries; max is {length}.")
    return seq + (0,) * (length - len(seq))


@dataclass(frozen=True)
class TensorDesc:
    addr: int = 0
    offset_bytes: int = 0
    row_stride_bytes: int = 0
    valid_m: int = 0
    valid_n: int = 0
    valid_k: int = 0
    dtype: int = int(DType.INT8)
    layout_kind: int = LP_LAYOUT_KIND_RAW
    ndim: int = 0
    span_count: int = -1
    quant: QuantDesc = field(default_factory=QuantDesc)
    flags: int = 0
    source_op_index: int = 0
    name_ref: int = LP_NAME_REF_NONE
    dims: tuple[int, ...] = ()
    elem_strides: tuple[int, ...] = ()
    byte_strides: tuple[int, ...] = ()
    spans: tuple[MemorySpan, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "dims", _pad_tuple(self.dims, LP_MAX_DIMS, "dims"))
        object.__setattr__(self, "elem_strides", _pad_tuple(self.elem_strides, LP_MAX_DIMS, "elem_strides"))
        object.__setattr__(self, "byte_strides", _pad_tuple(self.byte_strides, LP_MAX_DIMS, "byte_strides"))
        object.__setattr__(self, "quant", _coerce_quant_desc(self.quant))
        spans_fn = tuple(_coerce_memory_span(s) for s in self.spans)
        if len(spans_fn) > LP_MAX_SPANS:
            raise ValueError(f"spans has {len(spans_fn)} entries; max is {LP_MAX_SPANS}.")
        object.__setattr__(self, "spans", spans_fn)
        if self.span_count < 0:
            object.__setattr__(self, "span_count", len(spans_fn))
        elif int(self.span_count) != len(spans_fn):
            raise ValueError(
                f"span_count ({self.span_count}) must equal len(spans) ({len(spans_fn)})."
            )

    def pack(self) -> bytes:
        spans_bytes = b"".join(s.pack() for s in self.spans)
        spans_bytes += b"\x00" * ((LP_MAX_SPANS - len(self.spans)) * LP_MEMORY_SPAN_BYTES)
        return (
            struct.pack(
                "<QIIIIIBBBB",
                _require_int(self.addr, "addr", minimum=0, maximum=0xFFFFFFFFFFFFFFFF),
                _require_int(self.offset_bytes, "offset_bytes", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.row_stride_bytes, "row_stride_bytes", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.valid_m, "valid_m", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.valid_n, "valid_n", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.valid_k, "valid_k", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.dtype, "dtype", minimum=0, maximum=0xFF),
                _require_int(self.layout_kind, "layout_kind", minimum=0, maximum=0xFF),
                _require_int(self.ndim, "ndim", minimum=0, maximum=0xFF),
                _require_int(self.span_count, "span_count", minimum=0, maximum=0xFF),
            )
            + self.quant.pack()
            + struct.pack(
                "<IHH",
                _require_int(self.flags, "flags", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.source_op_index, "source_op_index", minimum=0, maximum=0xFFFF),
                _require_int(self.name_ref, "name_ref", minimum=0, maximum=0xFFFF),
            )
            + struct.pack("<6I", *self.dims)
            + struct.pack("<6I", *self.elem_strides)
            + struct.pack("<6I", *self.byte_strides)
            + spans_bytes
        )

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "TensorDesc":
        raw = _check_len(data, LP_TENSOR_DESC_BYTES, "TensorDesc")
        addr, off, rstride, vm, vn, vk, dtype, layout, ndim, span_count = struct.unpack_from(
            "<QIIIIIBBBB", raw, 0
        )
        quant = QuantDesc.unpack(raw[LP_TENSOR_DESC_OFFSET_QUANT:LP_TENSOR_DESC_OFFSET_QUANT + LP_QUANT_DESC_BYTES])
        flags, src, nref = struct.unpack_from("<IHH", raw, LP_TENSOR_DESC_OFFSET_FLAGS)
        dims = struct.unpack_from("<6I", raw, LP_TENSOR_DESC_OFFSET_DIMS)
        elem = struct.unpack_from("<6I", raw, LP_TENSOR_DESC_OFFSET_ELEM_STRIDES)
        byte = struct.unpack_from("<6I", raw, LP_TENSOR_DESC_OFFSET_BYTE_STRIDES)
        if span_count > LP_MAX_SPANS:
            raise ValueError(f"span_count ({span_count}) exceeds LP_MAX_SPANS ({LP_MAX_SPANS}).")
        spans = []
        base = LP_TENSOR_DESC_OFFSET_SPANS
        for idx in range(span_count):
            off_s = base + idx * LP_MEMORY_SPAN_BYTES
            spans.append(MemorySpan.unpack(raw[off_s:off_s + LP_MEMORY_SPAN_BYTES]))
        return cls(
            addr=addr,
            offset_bytes=off,
            row_stride_bytes=rstride,
            valid_m=vm,
            valid_n=vn,
            valid_k=vk,
            dtype=dtype,
            layout_kind=layout,
            ndim=ndim,
            span_count=span_count,
            quant=quant,
            flags=flags,
            source_op_index=src,
            name_ref=nref,
            dims=dims,
            elem_strides=elem,
            byte_strides=byte,
            spans=tuple(spans),
        )


def _coerce_tensor(value: Any) -> TensorDesc:
    if isinstance(value, TensorDesc):
        return value
    if isinstance(value, Mapping):
        return TensorDesc(**dict(value))
    _fail(LP_ERR_BAD_PLAN, "tensor must be TensorDesc or mapping", value=repr(value))


# Wire Dataclasses: Access/TileLoop/Stage/Step -----------------------------------------------------

@dataclass(frozen=True)
class Access:
    buffer_slot: int = 0
    mode: int = LP_ACCESS_MODE_READ
    flags: int = 0
    byte_offset: int = 0
    byte_len: int = 0
    reserved: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            "<HBBIII",
            _require_int(self.buffer_slot, "buffer_slot", minimum=0, maximum=0xFFFF),
            _require_int(self.mode, "mode", minimum=0, maximum=0xFF),
            _require_int(self.flags, "flags", minimum=0, maximum=0xFF),
            _require_int(self.byte_offset, "byte_offset", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.byte_len, "byte_len", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.reserved, "reserved", minimum=0, maximum=0xFFFFFFFF),
        )

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "Access":
        raw = _check_len(data, LP_ACCESS_BYTES, "Access")
        return cls(*struct.unpack("<HBBIII", raw))


def _coerce_access(value: Any) -> Access:
    if isinstance(value, Access):
        return value
    if isinstance(value, Mapping):
        return Access(**dict(value))
    _fail(LP_ERR_BAD_PLAN, "access entry must be Access or mapping", value=repr(value))


@dataclass(frozen=True)
class TileStage:
    engine_id: int = LP_ENGINE_ID_TILE
    lag: int = 0
    access: tuple[Access, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "access", tuple(_coerce_access(a) for a in (self.access or ())))
        if len(self.access) > LP_MAX_STAGE_ACCESS:
            raise ValueError(f"stage access count {len(self.access)} exceeds LP_MAX_STAGE_ACCESS.")

    @property
    def accesses(self) -> tuple[Access, ...]:
        return self.access

    def pack_wire(self, access_offset: int = 0, access_count: int | None = None) -> bytes:
        count = len(self.access) if access_count is None else int(access_count)
        return struct.pack(
            "<BBHIII",
            _require_int(self.engine_id, "engine_id", minimum=0, maximum=0xFF),
            _require_int(self.lag, "lag", minimum=0, maximum=0xFF),
            0,
            _require_int(access_offset, "access_offset", minimum=0, maximum=0xFFFFFFFF),
            _require_int(count, "access_count", minimum=0, maximum=0xFFFFFFFF),
            0,
        )


def _coerce_tile_stage(value: Any) -> TileStage:
    if isinstance(value, TileStage):
        return value
    if isinstance(value, Mapping):
        data = dict(value)
        if "accesses" in data and "access" not in data:
            data["access"] = data.pop("accesses")
        return TileStage(**data)
    _fail(LP_ERR_BAD_PLAN, "tile stage must be TileStage or mapping", value=repr(value))


@dataclass(frozen=True)
class TileLoop:
    tile_count: int = 0
    pipe_depth: int = 0
    stages: tuple[TileStage, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "stages", tuple(_coerce_tile_stage(s) for s in (self.stages or ())))
        if len(self.stages) > LP_MAX_TILE_STAGES:
            raise ValueError(f"tile stages {len(self.stages)} exceeds LP_MAX_TILE_STAGES.")

    @property
    def stage_count(self) -> int:
        return len(self.stages)

    @property
    def active(self) -> bool:
        return int(self.tile_count) != 0 or int(self.pipe_depth) != 0 or len(self.stages) != 0

    def pack_wire(self, stage_offset: int = 0, stage_count: int | None = None) -> bytes:
        count = len(self.stages) if stage_count is None else int(stage_count)
        return struct.pack(
            "<IBBHHH",
            _require_int(self.tile_count, "tile_count", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.pipe_depth, "pipe_depth", minimum=0, maximum=0xFF),
            0,
            _require_int(stage_offset, "stage_offset", minimum=0, maximum=0xFFFF),
            _require_int(count, "stage_count", minimum=0, maximum=0xFFFF),
            0,
        )


def _coerce_tile_loop(value: Any) -> TileLoop:
    if isinstance(value, TileLoop):
        return value
    if value is None:
        return TileLoop()
    if isinstance(value, Mapping):
        return TileLoop(**dict(value))
    _fail(LP_ERR_BAD_PLAN, "tile_loop must be TileLoop, None, or mapping", value=repr(value))


@dataclass(frozen=True)
class Step:
    kind: int = LP_STEP_KIND_COMPUTE_HW
    engine_id: int = LP_ENGINE_ID_TILE
    flags: int = 0
    payload_kind: int = LP_PAYLOAD_KIND_NONE
    source_op_index: int = 0
    name_ref: int = LP_NAME_REF_NONE
    waits_on: tuple[int, ...] = ()
    access: tuple[Access, ...] = ()
    payload_offset: int = 0
    payload_size: int = 0
    template_offset: int = 0
    template_size: int = 0
    tile_loop: TileLoop = field(default_factory=TileLoop)
    reserved: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "waits_on", tuple(self.waits_on or ()))
        object.__setattr__(self, "access", tuple(_coerce_access(a) for a in (self.access or ())))
        object.__setattr__(self, "tile_loop", _coerce_tile_loop(self.tile_loop))

    @property
    def accesses(self) -> tuple[Access, ...]:
        return self.access

    def pack(
        self,
        waits_offset: int = 0,
        waits_count: int | None = None,
        access_offset: int = 0,
        access_count: int | None = None,
        stage_offset: int = 0,
        stage_count: int | None = None,
    ) -> bytes:
        wcount = len(self.waits_on) if waits_count is None else int(waits_count)
        acount = len(self.access) if access_count is None else int(access_count)
        scount = len(self.tile_loop.stages) if stage_count is None else int(stage_count)
        return (
            struct.pack(
                "<BBBBHH",
                _require_int(self.kind, "kind", minimum=0, maximum=0xFF),
                _require_int(self.engine_id, "engine_id", minimum=0, maximum=0xFF),
                _require_int(self.flags, "flags", minimum=0, maximum=0xFF),
                _require_int(self.payload_kind, "payload_kind", minimum=0, maximum=0xFF),
                _require_int(self.source_op_index, "source_op_index", minimum=0, maximum=0xFFFF),
                _require_int(self.name_ref, "name_ref", minimum=0, maximum=0xFFFF),
            )
            + struct.pack(
                "<8I",
                _require_int(waits_offset, "waits_offset", minimum=0, maximum=0xFFFFFFFF),
                _require_int(wcount, "waits_count", minimum=0, maximum=0xFFFFFFFF),
                _require_int(access_offset, "access_offset", minimum=0, maximum=0xFFFFFFFF),
                _require_int(acount, "access_count", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.payload_offset, "payload_offset", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.payload_size, "payload_size", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.template_offset, "template_offset", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.template_size, "template_size", minimum=0, maximum=0xFFFFFFFF),
            )
            + self.tile_loop.pack_wire(stage_offset=stage_offset, stage_count=scount)
            + struct.pack(
                "<I",
                _require_int(self.reserved, "reserved", minimum=0, maximum=0xFFFFFFFF),
            )
        )


def _coerce_step(value: Any) -> Step:
    if isinstance(value, Step):
        return value
    if isinstance(value, Mapping):
        data = dict(value)
        if "waits" in data and "waits_on" not in data:
            data["waits_on"] = data.pop("waits")
        if "accesses" in data and "access" not in data:
            data["access"] = data.pop("accesses")
        return Step(**data)
    _fail(LP_ERR_BAD_PLAN, "step must be Step or mapping", value=repr(value))


# Wire Dataclasses: BufferSlot/Reloc/HwGeometry/Headers --------------------------------------------

@dataclass(frozen=True)
class BufferSlot:
    slot: int = 0
    flags: int = 0
    owner_class: int = LP_BUFFER_OWNER_UNSPECIFIED
    copies: int = 1
    size: int = 0
    alignment: int = LP_PKG_ALIGNMENT
    reserved0: int = 0
    reserved1: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            "<HHBBHQII",
            _require_int(self.slot, "slot", minimum=0, maximum=0xFFFF),
            _require_int(self.flags, "flags", minimum=0, maximum=0xFFFF),
            _require_int(self.owner_class, "owner_class", minimum=0, maximum=0xFF),
            _require_int(self.copies, "copies", minimum=0, maximum=0xFF),
            _require_int(self.reserved0, "reserved0", minimum=0, maximum=0xFFFF),
            _require_int(self.size, "size", minimum=0, maximum=0xFFFFFFFFFFFFFFFF),
            _require_int(self.alignment, "alignment", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.reserved1, "reserved1", minimum=0, maximum=0xFFFFFFFF),
        )

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "BufferSlot":
        raw = _check_len(data, LP_BUFFER_SLOT_BYTES, "BufferSlot")
        slot, flags, owner_class, copies, reserved0, size, alignment, reserved1 = struct.unpack(
            "<HHBBHQII", raw
        )
        return cls(
            slot=slot,
            flags=flags,
            owner_class=owner_class,
            copies=copies,
            size=size,
            alignment=alignment,
            reserved0=reserved0,
            reserved1=reserved1,
        )


def _coerce_buffer(value: Any) -> BufferSlot:
    if isinstance(value, BufferSlot):
        return value
    if isinstance(value, Mapping):
        return BufferSlot(**dict(value))
    _fail(LP_ERR_BAD_PLAN, "buffer must be BufferSlot or mapping", value=repr(value))


@dataclass(frozen=True)
class Reloc:
    template_byte_offset: int = 0
    bo_slot: int = 0
    bo_byte_offset: int = 0
    width: int = LP_RELOC_WIDTH_32
    kind: int = LP_RELOC_KIND_ABS_BASE
    flags: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            "<IH2xIBBH",
            _require_int(self.template_byte_offset, "template_byte_offset", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.bo_slot, "bo_slot", minimum=0, maximum=0xFFFF),
            _require_int(self.bo_byte_offset, "bo_byte_offset", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.width, "width", minimum=0, maximum=0xFF),
            _require_int(self.kind, "kind", minimum=0, maximum=0xFF),
            _require_int(self.flags, "flags", minimum=0, maximum=0xFFFF),
        )

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "Reloc":
        raw = _check_len(data, LP_RELOC_BYTES, "Reloc")
        if raw[6:8] != b"\x00\x00":
            _fail(LP_ERR_BAD_PACKAGE, "lp_reloc_t alignment padding bytes must be zero")
        t_off, bo_slot, bo_off, width, kind, flags = struct.unpack("<IH2xIBBH", raw)
        return cls(
            template_byte_offset=t_off,
            bo_slot=bo_slot,
            bo_byte_offset=bo_off,
            width=width,
            kind=kind,
            flags=flags,
        )


def _coerce_reloc(value: Any) -> Reloc:
    if isinstance(value, Reloc):
        return value
    if isinstance(value, Mapping):
        return Reloc(**dict(value))
    _fail(LP_ERR_BAD_PACKAGE, "reloc must be Reloc or mapping", value=repr(value))


@dataclass(frozen=True)
class HwGeometry:
    tile_m: int = 16
    tile_n: int = 16
    tile_k: int = 16
    simd_k: int = 8
    lanes_n: int = 8
    dma_bus_width: int = 128
    onchip_arena_bytes: int = 0
    reserved: int = 0
    hash: int = 0

    def compute_hash(self) -> int:
        return _fnv1a64(
            _hw_fields_to_bytes(
                self.tile_m,
                self.tile_n,
                self.tile_k,
                self.simd_k,
                self.lanes_n,
                self.dma_bus_width,
                self.onchip_arena_bytes,
            )
        )

    def with_hash(self) -> "HwGeometry":
        return replace(self, hash=self.compute_hash())

    def pack(self) -> bytes:
        return struct.pack(
            "<8IQ",
            _require_int(self.tile_m, "tile_m", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.tile_n, "tile_n", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.tile_k, "tile_k", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.simd_k, "simd_k", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.lanes_n, "lanes_n", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.dma_bus_width, "dma_bus_width", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.onchip_arena_bytes, "onchip_arena_bytes", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.reserved, "reserved", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.hash, "hash", minimum=0, maximum=0xFFFFFFFFFFFFFFFF),
        )

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "HwGeometry":
        raw = _check_len(data, LP_HW_GEOMETRY_BYTES, "HwGeometry")
        return cls(*struct.unpack("<8IQ", raw))

    def fields_dict(self) -> dict[str, int]:
        return {
            "tile_m": int(self.tile_m),
            "tile_n": int(self.tile_n),
            "tile_k": int(self.tile_k),
            "simd_k": int(self.simd_k),
            "lanes_n": int(self.lanes_n),
            "dma_bus_width": int(self.dma_bus_width),
            "onchip_arena_bytes": int(self.onchip_arena_bytes),
        }


def make_hw_geometry(
    tile_m: int = 16,
    tile_n: int = 16,
    tile_k: int = 16,
    simd_k: int = 8,
    lanes_n: int = 8,
    dma_bus_width: int = 128,
    onchip_arena_bytes: int = 0,
) -> HwGeometry:
    geom = HwGeometry(
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        simd_k=simd_k,
        lanes_n=lanes_n,
        dma_bus_width=dma_bus_width,
        onchip_arena_bytes=onchip_arena_bytes,
        reserved=0,
        hash=0,
    )
    return geom.with_hash()


def hw_geometry_from_hw_config(cfg: HardwareConfig) -> HwGeometry:
    return make_hw_geometry(
        tile_m=cfg.tile_m,
        tile_n=cfg.tile_n,
        tile_k=cfg.tile_k,
        simd_k=cfg.simd_k,
        lanes_n=cfg.lanes_n,
        dma_bus_width=cfg.dma_bus_width,
        onchip_arena_bytes=cfg.onchip_arena_bytes,
    )


def _coerce_hw_geometry(value: Any, *, fill_hash: bool = True) -> HwGeometry:
    if value is None:
        return hw_geometry_from_hw_config(HardwareConfig())
    if isinstance(value, HwGeometry):
        geom = value
    elif isinstance(value, HardwareConfig):
        return hw_geometry_from_hw_config(value)
    elif isinstance(value, Mapping):
        allowed = {
            "tile_m", "tile_n", "tile_k", "simd_k", "lanes_n",
            "dma_bus_width", "onchip_arena_bytes", "reserved", "hash",
        }
        data = {str(k).lower(): v for k, v in value.items()}
        unknown = set(data) - allowed
        if unknown:
            _fail(LP_ERR_BAD_PACKAGE, "unknown hw_geometry fields", fields=sorted(unknown))
        geom = HwGeometry(**data)
    else:
        _fail(LP_ERR_BAD_PACKAGE, "hw_geometry must be HwGeometry, HardwareConfig, or mapping")
    if fill_hash and int(geom.hash) == 0:
        geom = geom.with_hash()
    return geom


@dataclass(frozen=True)
class PlanHeader:
    schema_version: int = LP_PLAN_SCHEMA_VERSION
    flags: int = 0
    tensor_count: int = 0
    step_count: int = 0
    buffer_count: int = 0
    template_count: int = 0
    reloc_count: int = 0
    name_count: int = 0
    waits_count: int = 0
    access_count: int = 0
    stage_count: int = 0
    num_io: int = 0
    tensor_section_id: int = LP_SECTION_ID_TENSORS
    step_section_id: int = LP_SECTION_ID_STEPS
    buffer_section_id: int = LP_SECTION_ID_BUFFERS
    template_section_id: int = LP_SECTION_ID_TEMPLATES
    reloc_section_id: int = LP_SECTION_ID_RELOCS
    name_section_id: int = LP_SECTION_ID_NAMES
    constant_section_id: int = LP_SECTION_ID_CONSTANTS
    exec_plan_section_id: int = LP_SECTION_ID_EXEC_PLAN
    num_inputs: int = 0
    num_outputs: int = 0
    total_arena_bytes: int = 0
    total_onchip_bytes: int = 0
    constant_bytes: int = 0
    workspace_bytes: int = 0
    max_pipe_depth: int = 0
    tile_count_total: int = 0
    diagnostics_flags: int = 0
    source_op_count: int = 0
    reserved: int = 0

    def pack(self) -> bytes:
        return (
            struct.pack(
                "<12I",
                _require_int(self.schema_version, "schema_version", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.flags, "flags", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.tensor_count, "tensor_count", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.step_count, "step_count", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.buffer_count, "buffer_count", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.template_count, "template_count", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.reloc_count, "reloc_count", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.name_count, "name_count", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.waits_count, "waits_count", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.access_count, "access_count", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.stage_count, "stage_count", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.num_io, "num_io", minimum=0, maximum=0xFFFFFFFF),
            )
            + struct.pack(
                "<8H",
                _require_int(self.tensor_section_id, "tensor_section_id", minimum=0, maximum=0xFFFF),
                _require_int(self.step_section_id, "step_section_id", minimum=0, maximum=0xFFFF),
                _require_int(self.buffer_section_id, "buffer_section_id", minimum=0, maximum=0xFFFF),
                _require_int(self.template_section_id, "template_section_id", minimum=0, maximum=0xFFFF),
                _require_int(self.reloc_section_id, "reloc_section_id", minimum=0, maximum=0xFFFF),
                _require_int(self.name_section_id, "name_section_id", minimum=0, maximum=0xFFFF),
                _require_int(self.constant_section_id, "constant_section_id", minimum=0, maximum=0xFFFF),
                _require_int(self.exec_plan_section_id, "exec_plan_section_id", minimum=0, maximum=0xFFFF),
            )
            + struct.pack(
                "<2I",
                _require_int(self.num_inputs, "num_inputs", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.num_outputs, "num_outputs", minimum=0, maximum=0xFFFFFFFF),
            )
            + struct.pack(
                "<4Q",
                _require_int(self.total_arena_bytes, "total_arena_bytes", minimum=0, maximum=0xFFFFFFFFFFFFFFFF),
                _require_int(self.total_onchip_bytes, "total_onchip_bytes", minimum=0, maximum=0xFFFFFFFFFFFFFFFF),
                _require_int(self.constant_bytes, "constant_bytes", minimum=0, maximum=0xFFFFFFFFFFFFFFFF),
                _require_int(self.workspace_bytes, "workspace_bytes", minimum=0, maximum=0xFFFFFFFFFFFFFFFF),
            )
            + struct.pack(
                "<4I",
                _require_int(self.max_pipe_depth, "max_pipe_depth", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.tile_count_total, "tile_count_total", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.diagnostics_flags, "diagnostics_flags", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.source_op_count, "source_op_count", minimum=0, maximum=0xFFFFFFFF),
            )
            + struct.pack(
                "<Q",
                _require_int(self.reserved, "reserved", minimum=0, maximum=0xFFFFFFFFFFFFFFFF),
            )
        )

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "PlanHeader":
        raw = _check_len(data, LP_PLAN_HEADER_BYTES, "PlanHeader")
        vals = struct.unpack("<12I8H2I4Q4IQ", raw)
        names = (
            "schema_version", "flags", "tensor_count", "step_count", "buffer_count",
            "template_count", "reloc_count", "name_count", "waits_count", "access_count",
            "stage_count", "num_io", "tensor_section_id", "step_section_id",
            "buffer_section_id", "template_section_id", "reloc_section_id",
            "name_section_id", "constant_section_id", "exec_plan_section_id",
            "num_inputs", "num_outputs", "total_arena_bytes", "total_onchip_bytes",
            "constant_bytes", "workspace_bytes", "max_pipe_depth", "tile_count_total",
            "diagnostics_flags", "source_op_count", "reserved",
        )
        return cls(**dict(zip(names, vals)))


@dataclass(frozen=True)
class SectionEntry:
    section_id: int = 0
    flags: int = 0
    offset: int = 0
    size: int = 0
    alignment: int = LP_PKG_ALIGNMENT
    crc32: int = 0
    reserved: int = 0
    hash: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            "<HHIIIIIQ",
            _require_int(self.section_id, "section_id", minimum=0, maximum=0xFFFF),
            _require_int(self.flags, "flags", minimum=0, maximum=0xFFFF),
            _require_int(self.offset, "offset", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.size, "size", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.alignment, "alignment", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.crc32, "crc32", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.reserved, "reserved", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.hash, "hash", minimum=0, maximum=0xFFFFFFFFFFFFFFFF),
        )

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "SectionEntry":
        raw = _check_len(data, LP_SECTION_ENTRY_BYTES, "SectionEntry")
        return cls(*struct.unpack("<HHIIIIIQ", raw))


@dataclass(frozen=True)
class PkgV6Header:
    magic: int = LP_PKG_V6_MAGIC
    abi_version: int = LP_PKG_V6_ABI_VERSION
    header_size: int = LP_PKG_V6_HEADER_BYTES
    total_size: int = 0
    section_count: int = 0
    flags: int = 0
    required_features: int = 0
    payload_crc32: int = 0
    hw_geometry: HwGeometry = field(default_factory=HwGeometry)
    directory_offset: int = LP_PKG_V6_DIRECTORY_OFFSET
    directory_entry_size: int = LP_SECTION_ENTRY_BYTES
    reserved: tuple[int, ...] = (0,) * 12

    @property
    def crc32(self) -> int:
        return int(self.payload_crc32)

    def __post_init__(self) -> None:
        object.__setattr__(self, "hw_geometry", _coerce_hw_geometry(self.hw_geometry, fill_hash=False))
        res = tuple(int(v) for v in self.reserved)
        if len(res) != 12:
            raise ValueError("PkgV6Header.reserved must have 12 u32 entries.")
        for v in res:
            _require_int(v, "reserved", minimum=0, maximum=0xFFFFFFFF)
        object.__setattr__(self, "reserved", res)

    def pack(self) -> bytes:
        return (
            struct.pack(
                "<8I",
                _require_int(self.magic, "magic", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.abi_version, "abi_version", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.header_size, "header_size", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.total_size, "total_size", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.section_count, "section_count", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.flags, "flags", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.required_features, "required_features", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.payload_crc32, "payload_crc32", minimum=0, maximum=0xFFFFFFFF),
            )
            + self.hw_geometry.pack()
            + struct.pack(
                "<2I",
                _require_int(self.directory_offset, "directory_offset", minimum=0, maximum=0xFFFFFFFF),
                _require_int(self.directory_entry_size, "directory_entry_size", minimum=0, maximum=0xFFFFFFFF),
            )
            + struct.pack("<12I", *self.reserved)
        )

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "PkgV6Header":
        raw = _check_len(data, LP_PKG_V6_HEADER_BYTES, "PkgV6Header")
        vals = struct.unpack_from("<8I", raw, 0)
        geom = HwGeometry.unpack(raw[LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY:LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY + LP_HW_GEOMETRY_BYTES])
        dir_off, dir_entry = struct.unpack_from("<2I", raw, LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET)
        reserved = struct.unpack_from("<12I", raw, LP_PKG_V6_HEADER_OFFSET_RESERVED)
        return cls(
            magic=vals[0],
            abi_version=vals[1],
            header_size=vals[2],
            total_size=vals[3],
            section_count=vals[4],
            flags=vals[5],
            required_features=vals[6],
            payload_crc32=vals[7],
            hw_geometry=geom,
            directory_offset=dir_off,
            directory_entry_size=dir_entry,
            reserved=reserved,
        )


@dataclass(frozen=True)
class ComputePayload:
    op_kind: int = 0
    flags: int = 0
    input_tensor: int = LP_GEMM_TENSOR_REF_NONE
    input2_tensor: int = LP_GEMM_TENSOR_REF_NONE
    weight_tensor: int = LP_GEMM_TENSOR_REF_NONE
    output_tensor: int = LP_GEMM_TENSOR_REF_NONE
    epilogue_tensor: int = LP_GEMM_TENSOR_REF_NONE
    lut_tensor: int = LP_GEMM_TENSOR_REF_NONE
    params_offset: int = 0
    params_size: int = 0
    reserved0: int = 0
    reserved1: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            "<8H",
            _require_int(self.op_kind, "op_kind", minimum=0, maximum=0xFFFF),
            _require_int(self.flags, "flags", minimum=0, maximum=0xFFFF),
            _require_int(self.input_tensor, "input_tensor", minimum=0, maximum=0xFFFF),
            _require_int(self.input2_tensor, "input2_tensor", minimum=0, maximum=0xFFFF),
            _require_int(self.weight_tensor, "weight_tensor", minimum=0, maximum=0xFFFF),
            _require_int(self.output_tensor, "output_tensor", minimum=0, maximum=0xFFFF),
            _require_int(self.epilogue_tensor, "epilogue_tensor", minimum=0, maximum=0xFFFF),
            _require_int(self.lut_tensor, "lut_tensor", minimum=0, maximum=0xFFFF),
        ) + struct.pack(
            "<4I",
            _require_int(self.params_offset, "params_offset", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.params_size, "params_size", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.reserved0, "reserved0", minimum=0, maximum=0xFFFFFFFF),
            _require_int(self.reserved1, "reserved1", minimum=0, maximum=0xFFFFFFFF),
        )

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "ComputePayload":
        raw = _check_len(data, LP_COMPUTE_PAYLOAD_BYTES, "ComputePayload")
        return cls(*struct.unpack("<8H4I", raw))


# Pack/Unpack Helper Aliases -----------------------------------------------------------------------

def pack_quant_desc(value: QuantDesc) -> bytes:
    return _coerce_quant_desc(value).pack()


def unpack_quant_desc(data: bytes) -> QuantDesc:
    return QuantDesc.unpack(data)


def pack_memory_span(value: MemorySpan) -> bytes:
    return _coerce_memory_span(value).pack()


def unpack_memory_span(data: bytes) -> MemorySpan:
    return MemorySpan.unpack(data)


def pack_tensor_desc(value: TensorDesc) -> bytes:
    return _coerce_tensor(value).pack()


def unpack_tensor_desc(data: bytes) -> TensorDesc:
    return TensorDesc.unpack(data)


def pack_access(value: Access) -> bytes:
    return _coerce_access(value).pack()


def unpack_access(data: bytes) -> Access:
    return Access.unpack(data)


def pack_hw_geometry(value: HwGeometry) -> bytes:
    return value.pack()


def unpack_hw_geometry(data: bytes) -> HwGeometry:
    return HwGeometry.unpack(data)


def pack_buffer_slot(value: BufferSlot) -> bytes:
    return _coerce_buffer(value).pack()


def unpack_buffer_slot(data: bytes) -> BufferSlot:
    return BufferSlot.unpack(data)


def pack_reloc(value: Reloc) -> bytes:
    return _coerce_reloc(value).pack()


def unpack_reloc(data: bytes) -> Reloc:
    return Reloc.unpack(data)


def pack_plan_header(value: PlanHeader) -> bytes:
    return value.pack()


def unpack_plan_header(data: bytes) -> PlanHeader:
    return PlanHeader.unpack(data)


def pack_section_entry(value: SectionEntry) -> bytes:
    return value.pack()


def unpack_section_entry(data: bytes) -> SectionEntry:
    return SectionEntry.unpack(data)


def pack_pkg_v6_header(value: PkgV6Header) -> bytes:
    return value.pack()


def unpack_pkg_v6_header(data: bytes) -> PkgV6Header:
    return PkgV6Header.unpack(data)


def pack_compute_payload(value: ComputePayload) -> bytes:
    return value.pack()


def unpack_compute_payload(data: bytes) -> ComputePayload:
    return ComputePayload.unpack(data)


def pack_tile_loop(
    value: TileLoop | Mapping[str, Any],
    stage_offset: int = 0,
    stage_count: int | None = None,
) -> bytes:
    return _coerce_tile_loop(value).pack_wire(stage_offset=stage_offset, stage_count=stage_count)


def unpack_tile_loop_wire(data: bytes | bytearray | memoryview) -> dict[str, int]:
    raw = _check_len(data, LP_TILE_LOOP_BYTES, "TileLoop")
    tile_count, pipe_depth, reserved0, stage_offset, stage_count, reserved1 = struct.unpack(
        "<IBBHHH", raw
    )
    return {
        "tile_count": tile_count,
        "pipe_depth": pipe_depth,
        "reserved0": reserved0,
        "stage_offset": stage_offset,
        "stage_count": stage_count,
        "reserved1": reserved1,
    }


def pack_tile_stage(
    value: TileStage | Mapping[str, Any],
    access_offset: int = 0,
    access_count: int | None = None,
) -> bytes:
    return _coerce_tile_stage(value).pack_wire(access_offset=access_offset, access_count=access_count)


def unpack_tile_stage_wire(data: bytes | bytearray | memoryview) -> dict[str, int]:
    raw = _check_len(data, LP_TILE_STAGE_BYTES, "TileStage")
    engine_id, lag, reserved0, access_offset, access_count, reserved1 = struct.unpack(
        "<BBHIII", raw
    )
    return {
        "engine_id": engine_id,
        "lag": lag,
        "reserved0": reserved0,
        "access_offset": access_offset,
        "access_count": access_count,
        "reserved1": reserved1,
    }


def pack_step(
    value: Step | Mapping[str, Any],
    waits_offset: int = 0,
    waits_count: int | None = None,
    access_offset: int = 0,
    access_count: int | None = None,
    stage_offset: int = 0,
    stage_count: int | None = None,
) -> bytes:
    return _coerce_step(value).pack(
        waits_offset=waits_offset,
        waits_count=waits_count,
        access_offset=access_offset,
        access_count=access_count,
        stage_offset=stage_offset,
        stage_count=stage_count,
    )


pack_step_wire = pack_step
pack_tile_loop_wire = pack_tile_loop
pack_tile_stage_wire = pack_tile_stage


def unpack_step_wire(data: bytes | bytearray | memoryview) -> dict[str, Any]:
    raw = _check_len(data, LP_STEP_BYTES, "Step")
    (
        kind, engine_id, flags, payload_kind, source_op_index, name_ref,
        waits_offset, waits_count, access_offset, access_count,
        payload_offset, payload_size, template_offset, template_size,
    ) = struct.unpack_from("<BBBBHH8I", raw, 0)
    tile_loop = unpack_tile_loop_wire(raw[LP_STEP_OFFSET_TILE_LOOP:LP_STEP_OFFSET_TILE_LOOP + LP_TILE_LOOP_BYTES])
    (reserved,) = struct.unpack_from("<I", raw, LP_STEP_OFFSET_RESERVED)
    return {
        "kind": kind,
        "engine_id": engine_id,
        "flags": flags,
        "payload_kind": payload_kind,
        "source_op_index": source_op_index,
        "name_ref": name_ref,
        "waits_offset": waits_offset,
        "waits_count": waits_count,
        "access_offset": access_offset,
        "access_count": access_count,
        "payload_offset": payload_offset,
        "payload_size": payload_size,
        "template_offset": template_offset,
        "template_size": template_size,
        "tile_loop": tile_loop,
        "reserved": reserved,
    }


unpack_step = unpack_step_wire


# Wire struct layout self-asserts (must match generated C static asserts) --------------------------

assert LP_QUANT_DESC_BYTES == 32
assert LP_MEMORY_SPAN_BYTES == 16
assert LP_TENSOR_DESC_BYTES == 208
assert LP_ACCESS_BYTES == 16
assert LP_TILE_LOOP_BYTES == 12
assert LP_TILE_STAGE_BYTES == 16
assert LP_STEP_BYTES == 56
assert LP_BUFFER_SLOT_BYTES == 24
assert LP_RELOC_BYTES == 16
assert LP_PLAN_HEADER_BYTES == 128
assert LP_SECTION_ENTRY_BYTES == 32
assert LP_PKG_V6_HEADER_BYTES == 128
assert LP_HW_GEOMETRY_BYTES == 40
assert LP_COMPUTE_PAYLOAD_BYTES == 32


# Section Pack/Unpack Helpers ----------------------------------------------------------------------

def pack_names(names: Sequence[str]) -> bytes:
    out = bytearray()
    for name in names:
        if not isinstance(name, str):
            raise ValueError(f"name must be str, got {type(name).__name__}.")
        if "\x00" in name:
            raise ValueError("name must not contain NUL bytes.")
        raw = name.encode("utf-8")
        if len(raw) > LP_MAX_NAME_BYTES:
            raise ValueError(
                f"name length {len(raw)} exceeds LP_MAX_NAME_BYTES ({LP_MAX_NAME_BYTES})."
            )
        out += struct.pack("<I", len(raw)) + raw
    return bytes(out)


def unpack_names(data: bytes | bytearray | memoryview, count: int) -> tuple[str, ...]:
    raw = bytes(data)
    names: list[str] = []
    offset = 0
    for idx in range(int(count)):
        if offset + 4 > len(raw):
            _fail(LP_ERR_BAD_PACKAGE, "NAMES section truncated in length prefix", index=idx, offset=offset)
        (length,) = struct.unpack_from("<I", raw, offset)
        offset += 4
        if length > LP_MAX_NAME_BYTES:
            _fail(
                LP_ERR_BAD_PACKAGE,
                "NAMES entry exceeds LP_MAX_NAME_BYTES",
                index=idx,
                length=int(length),
                max=LP_MAX_NAME_BYTES,
            )
        if offset + length > len(raw):
            _fail(LP_ERR_BAD_PACKAGE, "NAMES section truncated in string bytes", index=idx, offset=offset)
        try:
            name = raw[offset:offset + length].decode("utf-8")
        except UnicodeDecodeError as exc:
            _fail(LP_ERR_BAD_PACKAGE, "NAMES entry is not valid UTF-8", index=idx, error=str(exc))
        if "\x00" in name:
            _fail(LP_ERR_BAD_PACKAGE, "NAMES entry contains NUL", index=idx)
        names.append(name)
        offset += length
    if offset != len(raw):
        _fail(
            LP_ERR_BAD_PACKAGE,
            "NAMES section has trailing bytes",
            consumed=offset,
            size=len(raw),
        )
    return tuple(names)


def pack_tensors_section(tensors: Sequence[Any]) -> bytes:
    return b"".join(_coerce_tensor(t).pack() for t in tensors)


def unpack_tensors_section(data: bytes | bytearray | memoryview, count: int) -> tuple[TensorDesc, ...]:
    raw = bytes(data)
    if len(raw) != int(count) * LP_TENSOR_DESC_BYTES:
        _fail(
            LP_ERR_BAD_PACKAGE,
            "TENSORS section size does not match tensor_count",
            count=int(count),
            size=len(raw),
            expected=int(count) * LP_TENSOR_DESC_BYTES,
        )
    return tuple(
        TensorDesc.unpack(raw[i * LP_TENSOR_DESC_BYTES:(i + 1) * LP_TENSOR_DESC_BYTES])
        for i in range(int(count))
    )


def pack_buffers_section(buffers: Sequence[Any]) -> bytes:
    return b"".join(_coerce_buffer(b).pack() for b in buffers)


def unpack_buffers_section(data: bytes | bytearray | memoryview, count: int) -> tuple[BufferSlot, ...]:
    raw = bytes(data)
    if len(raw) != int(count) * LP_BUFFER_SLOT_BYTES:
        _fail(
            LP_ERR_BAD_PACKAGE,
            "BUFFERS section size does not match buffer_count",
            count=int(count),
            size=len(raw),
            expected=int(count) * LP_BUFFER_SLOT_BYTES,
        )
    return tuple(
        BufferSlot.unpack(raw[i * LP_BUFFER_SLOT_BYTES:(i + 1) * LP_BUFFER_SLOT_BYTES])
        for i in range(int(count))
    )


def pack_relocs_section(relocs: Sequence[Any]) -> bytes:
    return b"".join(_coerce_reloc(r).pack() for r in relocs)


def unpack_relocs_section(data: bytes | bytearray | memoryview, count: int) -> tuple[Reloc, ...]:
    raw = bytes(data)
    if len(raw) != int(count) * LP_RELOC_BYTES:
        _fail(
            LP_ERR_BAD_PACKAGE,
            "RELOCS section size does not match reloc_count",
            count=int(count),
            size=len(raw),
            expected=int(count) * LP_RELOC_BYTES,
        )
    return tuple(
        Reloc.unpack(raw[i * LP_RELOC_BYTES:(i + 1) * LP_RELOC_BYTES])
        for i in range(int(count))
    )


def _encode_steps_section(steps: Sequence[Any]) -> tuple[bytes, tuple[int, int, int, int]]:
    coerced = tuple(_coerce_step(s) for s in steps)
    waits_pool: list[int] = []
    access_pool: list[Access] = []
    stage_wire: list[bytes] = []
    steps_wire: list[bytes] = []
    for step in coerced:
        waits_offset = len(waits_pool)
        for w in step.waits_on:
            waits_pool.append(_require_int(w, "waits_on entry", minimum=0, maximum=0xFFFFFFFF))
        waits_count = len(waits_pool) - waits_offset

        access_offset = len(access_pool)
        access_pool.extend(step.access)
        access_count = len(access_pool) - access_offset

        stage_offset = len(stage_wire)
        stage_count = len(step.tile_loop.stages)
        for stage in step.tile_loop.stages:
            stage_access_offset = len(access_pool)
            access_pool.extend(stage.access)
            stage_wire.append(
                stage.pack_wire(
                    access_offset=stage_access_offset,
                    access_count=len(stage.access),
                )
            )
        steps_wire.append(
            step.pack(
                waits_offset=waits_offset,
                waits_count=waits_count,
                access_offset=access_offset,
                access_count=access_count,
                stage_offset=stage_offset,
                stage_count=stage_count,
            )
        )
    waits_bytes = b"".join(struct.pack("<I", int(w)) for w in waits_pool)
    access_bytes = b"".join(a.pack() for a in access_pool)
    stage_bytes = b"".join(stage_wire)
    payload = b"".join(steps_wire) + waits_bytes + access_bytes + stage_bytes
    counts = (len(coerced), len(waits_pool), len(access_pool), len(stage_wire))
    return payload, counts


def pack_steps_section(steps: Sequence[Any]) -> bytes:
    payload, _ = _encode_steps_section(steps)
    return payload


def unpack_steps_section(
    data: bytes | bytearray | memoryview,
    step_count: int | PlanHeader | ParsedPackage,
    waits_count: int = 0,
    access_count: int = 0,
    stage_count: int = 0,
) -> tuple[Step, ...]:
    raw = bytes(data)
    if isinstance(step_count, PlanHeader):
        waits_count = step_count.waits_count
        access_count = step_count.access_count
        stage_count = step_count.stage_count
        step_count = step_count.step_count
    elif isinstance(step_count, ParsedPackage):
        ph = step_count.plan_header
        waits_count = ph.waits_count
        access_count = ph.access_count
        stage_count = ph.stage_count
        step_count = ph.step_count
    step_count_i = int(step_count)
    waits_count_i = int(waits_count)
    access_count_i = int(access_count)
    stage_count_i = int(stage_count)
    expected = (
        step_count_i * LP_STEP_BYTES
        + waits_count_i * 4
        + access_count_i * LP_ACCESS_BYTES
        + stage_count_i * LP_TILE_STAGE_BYTES
    )
    if len(raw) != expected:
        _fail(
            LP_ERR_BAD_PACKAGE,
            "STEPS section size does not match counts",
            size=len(raw),
            expected=expected,
        )
    steps_off = 0
    waits_off = steps_off + step_count_i * LP_STEP_BYTES
    access_off = waits_off + waits_count_i * 4
    stage_off = access_off + access_count_i * LP_ACCESS_BYTES

    waits_pool = tuple(
        struct.unpack_from("<I", raw, waits_off + 4 * i)[0] for i in range(waits_count_i)
    )
    access_pool = tuple(
        Access.unpack(raw[access_off + i * LP_ACCESS_BYTES:access_off + (i + 1) * LP_ACCESS_BYTES])
        for i in range(access_count_i)
    )
    stage_wires = []
    for i in range(stage_count_i):
        off = stage_off + i * LP_TILE_STAGE_BYTES
        engine_id, lag, res0, a_off, a_cnt, res1 = struct.unpack_from("<BBHIII", raw, off)
        if res0 != 0 or res1 != 0:
            _fail(LP_ERR_BAD_PLAN, "tile stage reserved fields must be zero", stage=i)
        if a_off > access_count_i or a_cnt > access_count_i - a_off:
            _fail(LP_ERR_BAD_PLAN, "tile stage access range out of pool bounds", stage=i, offset=a_off, count=a_cnt)
        if a_cnt > LP_MAX_STAGE_ACCESS:
            _fail(LP_ERR_BAD_PLAN, "tile stage access count exceeds limit", stage=i, count=a_cnt)
        stage_wires.append((engine_id, lag, a_off, a_cnt))

    result: list[Step] = []
    for i in range(step_count_i):
        off = steps_off + i * LP_STEP_BYTES
        (
            kind, engine_id, flags, payload_kind, src, name_ref,
            waits_offset, waits_count_s, access_offset, access_count_s,
            payload_offset, payload_size, template_offset, template_size,
        ) = struct.unpack_from("<BBBBHH8I", raw, off)
        (tile_count, pipe_depth, tl_res0, stage_offset, stage_count_s, tl_res1) = struct.unpack_from(
            "<IBBHHH", raw, off + LP_STEP_OFFSET_TILE_LOOP
        )
        (reserved,) = struct.unpack_from("<I", raw, off + LP_STEP_OFFSET_RESERVED)
        if tl_res0 != 0 or tl_res1 != 0:
            _fail(LP_ERR_BAD_PLAN, "tile_loop reserved fields must be zero", step=i)
        if stage_count_s > LP_MAX_TILE_STAGES:
            _fail(LP_ERR_BAD_PLAN, "step tile stage count exceeds limit", step=i, count=stage_count_s)
        if waits_offset > waits_count_i or waits_count_s > waits_count_i - waits_offset:
            _fail(
                LP_ERR_BAD_PLAN,
                "step waits range out of pool bounds",
                step=i,
                offset=waits_offset,
                count=waits_count_s,
            )
        if access_offset > access_count_i or access_count_s > access_count_i - access_offset:
            _fail(
                LP_ERR_BAD_PLAN,
                "step access range out of pool bounds",
                step=i,
                offset=access_offset,
                count=access_count_s,
            )
        if stage_offset > stage_count_i or stage_count_s > stage_count_i - stage_offset:
            _fail(
                LP_ERR_BAD_PLAN,
                "step tile stage range out of pool bounds",
                step=i,
                offset=stage_offset,
                count=stage_count_s,
            )
        waits_on = tuple(int(w) for w in waits_pool[waits_offset:waits_offset + waits_count_s])
        step_access = tuple(access_pool[access_offset:access_offset + access_count_s])
        stages = []
        for s_idx in range(stage_offset, stage_offset + stage_count_s):
            s_engine, s_lag, s_a_off, s_a_cnt = stage_wires[s_idx]
            stages.append(TileStage(
                engine_id=s_engine,
                lag=s_lag,
                access=tuple(access_pool[s_a_off:s_a_off + s_a_cnt]),
            ))
        result.append(Step(
            kind=kind,
            engine_id=engine_id,
            flags=flags,
            payload_kind=payload_kind,
            source_op_index=src,
            name_ref=name_ref,
            waits_on=waits_on,
            access=step_access,
            payload_offset=payload_offset,
            payload_size=payload_size,
            template_offset=template_offset,
            template_size=template_size,
            tile_loop=TileLoop(tile_count=tile_count, pipe_depth=pipe_depth, stages=tuple(stages)),
            reserved=reserved,
        ))
    return tuple(result)


# High-Level Plan / Package Objects ----------------------------------------------------------------

@dataclass(frozen=True)
class Plan:
    tensors: tuple[TensorDesc, ...] = ()
    steps: tuple[Step, ...] = ()
    buffers: tuple[BufferSlot, ...] = ()
    relocs: tuple[Reloc, ...] = ()
    names: tuple[str, ...] = ()
    templates: bytes = b""
    constants: bytes = b""
    num_inputs: int = 0
    num_outputs: int = 0
    num_io: int = 0
    total_arena_bytes: int = 0
    total_onchip_bytes: int = 0
    workspace_bytes: int = 0
    max_pipe_depth: int = 0
    tile_count_total: int = 0
    diagnostics_flags: int = 0
    source_op_count: int = 0
    flags: int = 0
    schema_version: int = LP_PLAN_SCHEMA_VERSION
    hw_geometry: HwGeometry | None = None
    required_features: int = 0
    pkg_flags: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "tensors", tuple(_coerce_tensor(t) for t in self.tensors))
        object.__setattr__(self, "steps", tuple(_coerce_step(s) for s in self.steps))
        object.__setattr__(self, "buffers", tuple(_coerce_buffer(b) for b in self.buffers))
        object.__setattr__(self, "relocs", tuple(_coerce_reloc(r) for r in self.relocs))
        object.__setattr__(self, "names", tuple(str(n) for n in self.names))
        object.__setattr__(self, "templates", bytes(self.templates))
        object.__setattr__(self, "constants", bytes(self.constants))

    def to_bytes(self, **kwargs: Any) -> bytes:
        return build_v6_package(self, **kwargs)

    serialize = to_bytes
    pack = to_bytes


@dataclass(frozen=True)
class ParsedPackage:
    header: PkgV6Header
    section_entries: tuple[SectionEntry, ...]
    sections: Mapping[int, bytes]
    plan_header: PlanHeader
    tensors: tuple[TensorDesc, ...]
    steps: tuple[Step, ...]
    buffers: tuple[BufferSlot, ...]
    relocs: tuple[Reloc, ...]
    names: tuple[str, ...]
    templates: bytes
    constants: bytes

    @property
    def hw_geometry(self) -> HwGeometry:
        return self.header.hw_geometry

    @property
    def required_features(self) -> int:
        return int(self.header.required_features)

    @property
    def crc32(self) -> int:
        return int(self.header.payload_crc32)

    @property
    def section_payloads(self) -> Mapping[int, bytes]:
        return self.sections

    def to_bytes(self, **kwargs: Any) -> bytes:
        return build_v6_package(self.plan, **kwargs)

    serialize = to_bytes
    pack = to_bytes

    @property
    def plan(self) -> Plan:
        ph = self.plan_header
        return Plan(
            tensors=self.tensors,
            steps=self.steps,
            buffers=self.buffers,
            relocs=self.relocs,
            names=self.names,
            templates=self.templates,
            constants=self.constants,
            num_inputs=ph.num_inputs,
            num_outputs=ph.num_outputs,
            num_io=ph.num_io,
            total_arena_bytes=ph.total_arena_bytes,
            total_onchip_bytes=ph.total_onchip_bytes,
            workspace_bytes=ph.workspace_bytes,
            max_pipe_depth=ph.max_pipe_depth,
            tile_count_total=ph.tile_count_total,
            diagnostics_flags=ph.diagnostics_flags,
            source_op_count=ph.source_op_count,
            flags=ph.flags,
            schema_version=ph.schema_version,
            hw_geometry=self.header.hw_geometry,
            required_features=self.header.required_features,
            pkg_flags=self.header.flags,
        )


@dataclass(frozen=True)
class SectionSpec:
    section_id: int
    payload: bytes = b""
    alignment: int = LP_PKG_ALIGNMENT
    flags: int = 0


def _coerce_section_spec(value: Any) -> SectionSpec:
    if isinstance(value, SectionSpec):
        return value
    if isinstance(value, Mapping):
        return SectionSpec(**dict(value))
    if isinstance(value, (tuple, list)):
        if len(value) == 2:
            return SectionSpec(int(value[0]), bytes(value[1]))
        if len(value) == 3:
            return SectionSpec(int(value[0]), bytes(value[1]), int(value[2]))
        if len(value) == 4:
            return SectionSpec(int(value[0]), bytes(value[1]), int(value[2]), int(value[3]))
    raise ValueError(f"Unsupported section spec {value!r}.")


# Deterministic v6 Package Builder -----------------------------------------------------------------

def build_v6_package(
    plan: Plan | None = None,
    *,
    tensors: Sequence[Any] | None = None,
    steps: Sequence[Any] | None = None,
    buffers: Sequence[Any] | None = None,
    relocs: Sequence[Any] | None = None,
    names: Sequence[str] | None = None,
    templates: bytes | None = None,
    constants: bytes | None = None,
    hw_geometry: Any = None,
    required_features: int | None = None,
    flags: int | None = None,
    plan_flags: int | None = None,
    num_inputs: int | None = None,
    num_outputs: int | None = None,
    num_io: int | None = None,
    total_arena_bytes: int | None = None,
    total_onchip_bytes: int | None = None,
    workspace_bytes: int | None = None,
    max_pipe_depth: int | None = None,
    tile_count_total: int | None = None,
    diagnostics_flags: int | None = None,
    source_op_count: int | None = None,
    plan_header: PlanHeader | None = None,
    exec_plan_count: int = 1,
    raw_sections: Sequence[Any] | Mapping[int, bytes] | None = None,
    sections: Sequence[Any] | Mapping[int, bytes] | None = None,
) -> bytes:
    """Build a deterministic v6 package byte image with CRC32 + FNV-1a 64 section hashes."""
    base = plan if plan is not None else Plan()
    tensors_seq = tuple(_coerce_tensor(t) for t in (base.tensors if tensors is None else tensors))
    steps_seq = tuple(_coerce_step(s) for s in (base.steps if steps is None else steps))
    buffers_seq = tuple(_coerce_buffer(b) for b in (base.buffers if buffers is None else buffers))
    relocs_seq = tuple(_coerce_reloc(r) for r in (base.relocs if relocs is None else relocs))
    names_seq = tuple(str(n) for n in (base.names if names is None else names))
    templates_bytes = bytes(base.templates if templates is None else templates)
    constants_bytes = bytes(base.constants if constants is None else constants)

    geom_src = hw_geometry if hw_geometry is not None else base.hw_geometry
    geom = _coerce_hw_geometry(geom_src)
    req_feat = base.required_features if required_features is None else int(required_features)
    pkg_flags = base.pkg_flags if flags is None else int(flags)
    p_flags = base.flags if plan_flags is None else int(plan_flags)
    n_inputs = base.num_inputs if num_inputs is None else int(num_inputs)
    n_outputs = base.num_outputs if num_outputs is None else int(num_outputs)
    n_io = base.num_io if num_io is None else int(num_io)
    if num_io is None and base.num_io == 0:
        n_io = n_inputs + n_outputs
    arena_bytes = base.total_arena_bytes if total_arena_bytes is None else int(total_arena_bytes)
    onchip_bytes = base.total_onchip_bytes if total_onchip_bytes is None else int(total_onchip_bytes)
    ws_bytes = base.workspace_bytes if workspace_bytes is None else int(workspace_bytes)
    diag_flags = base.diagnostics_flags if diagnostics_flags is None else int(diagnostics_flags)
    max_pipe = base.max_pipe_depth if max_pipe_depth is None else int(max_pipe_depth)
    if max_pipe_depth is None and base.max_pipe_depth == 0:
        max_pipe = max(
            (int(s.tile_loop.pipe_depth) for s in steps_seq if s.tile_loop.active),
            default=0,
        )
    tiles_total = base.tile_count_total if tile_count_total is None else int(tile_count_total)
    if tile_count_total is None and base.tile_count_total == 0:
        tiles_total = sum(int(s.tile_loop.tile_count) for s in steps_seq if s.tile_loop.active)
    src_ops = base.source_op_count if source_op_count is None else int(source_op_count)
    if source_op_count is None and base.source_op_count == 0:
        indices = [
            int(x.source_op_index)
            for x in (*tensors_seq, *steps_seq)
            if int(x.source_op_index) != LP_SOURCE_OP_INDEX_NONE
        ]
        src_ops = (max(indices) + 1) if indices else 0

    steps_payload = b""
    waits_count = access_count = stage_count = 0
    if raw_sections is None:
        steps_payload, counts = _encode_steps_section(steps_seq)
        _sc, waits_count, access_count, stage_count = counts

    raw_override = raw_sections if raw_sections is not None else sections
    section_specs: list[SectionSpec] = []
    if raw_override is not None:
        if isinstance(raw_override, Mapping):
            section_specs = [
                SectionSpec(int(k), bytes(v)) for k, v in sorted(raw_override.items(), key=lambda kv: int(kv[0]))
            ]
        else:
            section_specs = [_coerce_section_spec(s) for s in raw_override]
    else:
        if plan_header is None:
            header = PlanHeader(
                schema_version=base.schema_version,
                flags=p_flags,
                tensor_count=len(tensors_seq),
                step_count=len(steps_seq),
                buffer_count=len(buffers_seq),
                template_count=len(templates_bytes) // LP_HW_TILE_DESC_BYTES,
                reloc_count=len(relocs_seq),
                name_count=len(names_seq),
                waits_count=waits_count,
                access_count=access_count,
                stage_count=stage_count,
                num_io=n_io,
                num_inputs=n_inputs,
                num_outputs=n_outputs,
                total_arena_bytes=arena_bytes,
                total_onchip_bytes=onchip_bytes,
                constant_bytes=len(constants_bytes),
                workspace_bytes=ws_bytes,
                max_pipe_depth=max_pipe,
                tile_count_total=tiles_total,
                diagnostics_flags=diag_flags,
                source_op_count=src_ops,
            )
        else:
            header = plan_header
        exec_plan_payload = header.pack()
        base_specs = [
            SectionSpec(LP_SECTION_ID_EXEC_PLAN, exec_plan_payload, LP_PKG_ALIGNMENT, 0),
            SectionSpec(LP_SECTION_ID_TENSORS, pack_tensors_section(tensors_seq), LP_PKG_ALIGNMENT, 0),
            SectionSpec(LP_SECTION_ID_STEPS, steps_payload, LP_PKG_ALIGNMENT, 0),
            SectionSpec(LP_SECTION_ID_BUFFERS, pack_buffers_section(buffers_seq), LP_PKG_ALIGNMENT, 0),
            SectionSpec(LP_SECTION_ID_TEMPLATES, templates_bytes, LP_PKG_ALIGNMENT, 0),
            SectionSpec(LP_SECTION_ID_RELOCS, pack_relocs_section(relocs_seq), LP_PKG_ALIGNMENT, 0),
            SectionSpec(LP_SECTION_ID_NAMES, pack_names(names_seq), LP_PKG_ALIGNMENT, 0),
            SectionSpec(LP_SECTION_ID_CONSTANTS, constants_bytes, LP_PKG_ALIGNMENT, 0),
        ]
        plan_count = int(exec_plan_count)
        if plan_count < 0:
            raise ValueError("exec_plan_count must be >= 0.")
        if plan_count == 1:
            section_specs = base_specs
        else:
            section_specs = [base_specs[0]] * plan_count + base_specs[1:]

    if len(section_specs) > LP_MAX_SECTIONS:
        raise ValueError(f"section count {len(section_specs)} exceeds LP_MAX_SECTIONS ({LP_MAX_SECTIONS}).")
    if len(section_specs) > 0xFFFF:
        raise ValueError("section count exceeds u32 directory limit.")

    header_size = LP_PKG_V6_HEADER_BYTES
    dir_offset = LP_PKG_V6_DIRECTORY_OFFSET
    entry_size = LP_SECTION_ENTRY_BYTES
    dir_end = dir_offset + len(section_specs) * entry_size
    pos = dir_end
    entries: list[SectionEntry] = []
    positions: list[tuple[int, bytes]] = []
    for spec in section_specs:
        align = int(spec.alignment)
        if align <= 0 or (align & (align - 1)) != 0:
            raise ValueError(f"section alignment {align} must be a positive power of two.")
        pos = _align_up(pos, align)
        payload = bytes(spec.payload)
        entry = SectionEntry(
            section_id=int(spec.section_id),
            flags=int(spec.flags),
            offset=pos,
            size=len(payload),
            alignment=align,
            crc32=_crc32(payload),
            reserved=0,
            hash=_fnv1a64(payload),
        )
        entries.append(entry)
        positions.append((pos, payload))
        pos += len(payload)
    total_size = pos
    if total_size > 0xFFFFFFFF:
        raise ValueError("package total_size exceeds u32 range.")

    body = bytearray(total_size - header_size)
    for idx, entry in enumerate(entries):
        rel = dir_offset - header_size + idx * entry_size
        body[rel:rel + entry_size] = entry.pack()
    for pos_s, payload in positions:
        rel = pos_s - header_size
        body[rel:rel + len(payload)] = payload

    payload_crc32 = _crc32(bytes(body))
    pkg_header = PkgV6Header(
        magic=LP_PKG_V6_MAGIC,
        abi_version=LP_PKG_V6_ABI_VERSION,
        header_size=header_size,
        total_size=total_size,
        section_count=len(section_specs),
        flags=pkg_flags,
        required_features=req_feat,
        payload_crc32=payload_crc32,
        hw_geometry=geom,
        directory_offset=dir_offset,
        directory_entry_size=entry_size,
        reserved=(0,) * 12,
    )
    return pkg_header.pack() + bytes(body)


serialize_v6_package = build_v6_package


# Hardware Geometry Validation ---------------------------------------------------------------------

_HW_FIELDS_ORDER = (
    "tile_m",
    "tile_n",
    "tile_k",
    "simd_k",
    "lanes_n",
    "dma_bus_width",
    "onchip_arena_bytes",
)


def _geometry_fields_from_obj(obj: Any, *, allow_package: bool = True) -> dict[str, int]:
    if isinstance(obj, HwGeometry):
        return obj.fields_dict()
    if isinstance(obj, HardwareConfig):
        return {
            "tile_m": int(obj.tile_m),
            "tile_n": int(obj.tile_n),
            "tile_k": int(obj.tile_k),
            "simd_k": int(obj.simd_k),
            "lanes_n": int(obj.lanes_n),
            "dma_bus_width": int(obj.dma_bus_width),
            "onchip_arena_bytes": int(obj.onchip_arena_bytes),
        }
    if isinstance(obj, PkgV6Header):
        return obj.hw_geometry.fields_dict()
    if allow_package and isinstance(obj, ParsedPackage):
        return obj.header.hw_geometry.fields_dict()
    if isinstance(obj, Mapping):
        lower = {str(k).lower(): v for k, v in obj.items()}
        out: dict[str, int] = {}
        for key in _HW_FIELDS_ORDER:
            if key in lower:
                out[key] = _require_int(lower[key], key, minimum=0, maximum=0xFFFFFFFF)
        return out
    out = {}
    for key in _HW_FIELDS_ORDER:
        if hasattr(obj, key):
            out[key] = _require_int(getattr(obj, key), key, minimum=0, maximum=0xFFFFFFFF)
        elif hasattr(obj, key.upper()):
            out[key] = _require_int(getattr(obj, key.upper()), key, minimum=0, maximum=0xFFFFFFFF)
    if not out:
        raise ValueError(f"Cannot extract hardware geometry fields from {obj!r}.")
    return out


def _extract_actual_hw_geometry(pkg_or_geom: Any) -> HwGeometry:
    if isinstance(pkg_or_geom, HwGeometry):
        return pkg_or_geom
    if isinstance(pkg_or_geom, ParsedPackage):
        return pkg_or_geom.header.hw_geometry
    if isinstance(pkg_or_geom, PkgV6Header):
        return pkg_or_geom.hw_geometry
    if isinstance(pkg_or_geom, Plan) and pkg_or_geom.hw_geometry is not None:
        return pkg_or_geom.hw_geometry
    if isinstance(pkg_or_geom, Mapping):
        return _coerce_hw_geometry(pkg_or_geom)
    if isinstance(pkg_or_geom, HardwareConfig):
        return hw_geometry_from_hw_config(pkg_or_geom)
    if hasattr(pkg_or_geom, "hw_geometry"):
        return _coerce_hw_geometry(getattr(pkg_or_geom, "hw_geometry"))
    raise ValueError(f"Cannot resolve hardware geometry from {pkg_or_geom!r}.")


def validate_hw_geometry(
    pkg_or_geom: Any,
    expected: Any = None,
    *,
    hw_geometry: Any = None,
    **field_overrides: Any,
) -> HwGeometry:
    """Validate internal geometry hash and field-by-field match against expected device geometry."""
    if hw_geometry is not None:
        if expected is not None:
            raise TypeError("Pass either expected or hw_geometry to validate_hw_geometry, not both.")
        expected = hw_geometry
    actual = _extract_actual_hw_geometry(pkg_or_geom)
    if int(actual.reserved) != 0:
        _fail(
            LP_ERR_BAD_PACKAGE,
            f"hw_geometry reserved field must be zero (reserved={int(actual.reserved)})",
            reserved=int(actual.reserved),
        )
    computed = actual.compute_hash()
    if int(actual.hash) != computed:
        _fail(
            LP_ERR_BAD_PACKAGE,
            f"hw_geometry hash mismatch: stored 0x{int(actual.hash):016X} computed 0x{computed:016X}",
            stored_hash=int(actual.hash),
            computed_hash=computed,
        )
    expected_fields: dict[str, int] = {}
    if expected is not None:
        expected_fields.update(_geometry_fields_from_obj(expected))
    if field_overrides:
        for raw_key, val in field_overrides.items():
            key = str(raw_key).lower()
            if key not in _HW_FIELDS_ORDER:
                raise TypeError(f"Unknown hw_geometry field {raw_key!r}.")
            expected_fields[key] = _require_int(val, key, minimum=0, maximum=0xFFFFFFFF)
    actual_fields = actual.fields_dict()
    mismatches: dict[str, dict[str, int]] = {}
    for key in _HW_FIELDS_ORDER:
        if key in expected_fields and int(expected_fields[key]) != int(actual_fields[key]):
            mismatches[key] = {
                "expected": int(expected_fields[key]),
                "actual": int(actual_fields[key]),
            }
    if mismatches:
        parts = [
            f"{key.upper()} expected {vals['expected']} actual {vals['actual']}"
            for key, vals in mismatches.items()
        ]
        _fail(
            LP_ERR_HW_CAPS_MISMATCH,
            "hw_geometry mismatch: " + "; ".join(parts),
            expected={k: expected_fields[k] for k in expected_fields if k in actual_fields},
            actual=actual_fields,
            mismatches=mismatches,
        )
    return actual


def validate_required_features(pkg_or_header: Any, available_features: int) -> None:
    if isinstance(pkg_or_header, ParsedPackage):
        req = int(pkg_or_header.header.required_features)
    elif isinstance(pkg_or_header, PkgV6Header):
        req = int(pkg_or_header.required_features)
    else:
        raise ValueError("validate_required_features expects ParsedPackage or PkgV6Header.")
    avail = _require_int(available_features, "available_features", minimum=0, maximum=0xFFFFFFFF)
    missing = req & ~avail
    if missing != 0:
        _fail(
            LP_ERR_HW_CAPS_MISMATCH,
            f"required_features mismatch: required 0x{req:08X} available 0x{avail:08X} missing 0x{missing:08X}",
            expected=req,
            actual=avail,
            missing=missing,
        )


# Waits / Effective Dependencies / Conflict Closure Validation -------------------------------------

def _step_waits_tuple(step: Any) -> tuple[Any, ...]:
    if isinstance(step, Mapping):
        raw = step.get("waits_on", step.get("waits", ()))
    else:
        raw = getattr(step, "waits_on", ())
    return tuple(raw or ())


def _step_flags(step: Any) -> Any:
    if isinstance(step, Mapping):
        return step.get("flags", 0)
    return getattr(step, "flags", 0)


def _validate_step_flags(step: Any, index: int) -> int:
    raw_flags = _step_flags(step)
    if not _is_int(raw_flags):
        _fail(LP_ERR_BAD_PLAN, "step flags must be an integer", step=index, flags=repr(raw_flags))
    flags = int(raw_flags)
    if flags < 0 or flags > 0xFF:
        _fail(LP_ERR_BAD_PLAN, "step flags out of u8 range", step=index, flags=flags)
    if flags & LP_STEP_FLAGS_RESERVED_MASK:
        _fail(
            LP_ERR_BAD_PLAN,
            f"step {index} has reserved step flag bits set (flags=0x{flags:02X})",
            step=index,
            flags=flags,
            reserved_mask=LP_STEP_FLAGS_RESERVED_MASK,
        )
    return flags


def step_has_explicit_deps(step: Any) -> bool:
    """Return whether a step carries the authoritative-waits flag."""
    raw_flags = _step_flags(step)
    if not _is_int(raw_flags):
        return False
    return (int(raw_flags) & LP_STEP_FLAG_EXPLICIT_DEPS) != 0


def _step_access_tuple(step: Any) -> tuple[Access, ...]:
    if isinstance(step, Mapping):
        raw = step.get("access", step.get("accesses", ()))
    else:
        raw = getattr(step, "access", getattr(step, "accesses", ()))
    return tuple(_coerce_access(a) for a in (raw or ()))


def _resolve_steps_buffers(steps: Any, buffers: Any = None) -> tuple[tuple[Any, ...], Any]:
    if isinstance(steps, ParsedPackage):
        return steps.steps, steps.buffers if buffers is None else buffers
    if isinstance(steps, Plan):
        return steps.steps, steps.buffers if buffers is None else buffers
    return tuple(steps), buffers


def validate_waits(steps: Sequence[Any]) -> None:
    """Validate waits_on (prior/in-range/acyclic) and reserved step flag bits.

    Empty waits with `LP_STEP_FLAG_EXPLICIT_DEPS` set is valid (no dependencies);
    empty waits without the flag carries the implicit previous-step serial default.
    """
    seq = tuple(steps)
    for idx, step in enumerate(seq):
        _validate_step_flags(step, idx)
        waits = _step_waits_tuple(step)
        for w in waits:
            if not _is_int(w):
                _fail(LP_ERR_BAD_PLAN, "waits_on entry is not an integer", step=idx, wait=repr(w))
            if w < 0 or w >= len(seq):
                _fail(LP_ERR_BAD_PLAN, "waits_on index out of range", step=idx, wait=int(w))
            if w >= idx:
                _fail(
                    LP_ERR_BAD_PLAN,
                    f"waits_on step {idx} references non-prior step {w}",
                    step=idx,
                    wait=int(w),
                )


def effective_step_dependencies(steps: Sequence[Any]) -> tuple[tuple[int, ...], ...]:
    """Return direct effective dependencies honoring `LP_STEP_FLAG_EXPLICIT_DEPS`.

    - explicit flag set: waits_on is authoritative (empty => no dependencies);
    - explicit flag clear: non-empty waits_on is used, empty => previous step;
    - step 0 with no waits has no dependencies.
    """
    seq = tuple(steps)
    validate_waits(seq)
    out: list[tuple[int, ...]] = []
    for idx, step in enumerate(seq):
        flags = _validate_step_flags(step, idx)
        waits = _step_waits_tuple(step)
        explicit = (flags & LP_STEP_FLAG_EXPLICIT_DEPS) != 0
        if explicit:
            out.append(tuple(int(w) for w in waits))
        elif waits:
            out.append(tuple(int(w) for w in waits))
        elif idx > 0:
            out.append((idx - 1,))
        else:
            out.append(())
    return tuple(out)


compute_effective_dependencies = effective_step_dependencies


def effective_dependency_closure(steps: Sequence[Any]) -> tuple[frozenset[int], ...]:
    """Return transitive ancestor sets honoring flag-dependent effective direct deps."""
    direct = effective_step_dependencies(steps)
    closure: list[frozenset[int]] = []
    for idx, deps in enumerate(direct):
        anc: set[int] = set()
        for d in deps:
            if d < 0 or d >= idx:
                _fail(LP_ERR_BAD_PLAN, "dependency does not reference prior step", step=idx, wait=d)
            anc.add(d)
            anc.update(closure[d])
        closure.append(frozenset(anc))
    return tuple(closure)


def _access_interval(access: Access) -> tuple[int, int]:
    return int(access.byte_offset), int(access.byte_offset) + int(access.byte_len)


def _access_conflict(a: Access, b: Access) -> tuple[int, int] | None:
    if int(a.buffer_slot) != int(b.buffer_slot):
        return None
    a_write = int(a.mode) in (LP_ACCESS_MODE_WRITE, LP_ACCESS_MODE_RW)
    b_write = int(b.mode) in (LP_ACCESS_MODE_WRITE, LP_ACCESS_MODE_RW)
    if not (a_write or b_write):
        return None
    a_start, a_end = _access_interval(a)
    b_start, b_end = _access_interval(b)
    start = max(a_start, b_start)
    end = min(a_end, b_end)
    if start < end:
        return start, end
    return None


def _access_copy_index(access: Access) -> int:
    flags = int(access.flags)
    return (flags >> ACCESS_FLAG_COPY_INDEX_SHIFT) & ACCESS_FLAG_COPY_INDEX_MASK


def _validate_access_entry(
    access: Access,
    buffers: Any,
    *,
    owner: str,
    index: int,
    is_stage: bool = False,
) -> None:
    mode = int(access.mode)
    if mode not in _ACCESS_MODES:
        _fail(LP_ERR_BAD_PLAN, "invalid access mode", owner=owner, index=index, mode=mode)
    if int(access.reserved) != 0:
        _fail(LP_ERR_BAD_PLAN, "access reserved field must be zero", owner=owner, index=index)
    flags = int(access.flags)
    if flags < 0 or flags > 0xFF:
        _fail(
            LP_ERR_BAD_PLAN,
            f"access flags {flags} out of u8 range",
            owner=owner,
            index=index,
            flags=flags,
        )
    if flags & ACCESS_FLAGS_RESERVED_MASK:
        _fail(
            LP_ERR_BAD_PLAN,
            f"access flags=0x{flags:02X} has reserved bits set",
            owner=owner,
            index=index,
            flags=flags,
            reserved_mask=ACCESS_FLAGS_RESERVED_MASK,
        )
    if not is_stage:
        if flags != 0:
            _fail(
                LP_ERR_BAD_PLAN,
                f"step access flags must be zero (got 0x{flags:02X}); copy index flags are stage-only",
                owner=owner,
                index=index,
                flags=flags,
            )
        copy_index = 0
    else:
        copy_index = _access_copy_index(access)
    if buffers is not None:
        buf_list = tuple(buffers)
        slot = int(access.buffer_slot)
        if slot < 0 or slot >= len(buf_list):
            _fail(
                LP_ERR_BAD_PLAN,
                f"access buffer_slot={slot} out of range (buffer_count={len(buf_list)})",
                owner=owner,
                index=index,
                buffer_slot=slot,
            )
        if is_stage:
            copies = int(buf_list[slot].copies)
            if copies < 1:
                _fail(
                    LP_ERR_BAD_PLAN,
                    f"buffer_slot={slot} copies must be >= 1",
                    owner=owner,
                    index=index,
                    buffer_slot=slot,
                    copies=copies,
                )
            if copy_index >= copies:
                _fail(
                    LP_ERR_BAD_PLAN,
                    (
                        f"access copy_index={copy_index} out of range for buffer_slot={slot} "
                        f"(copies={copies})"
                    ),
                    owner=owner,
                    index=index,
                    buffer_slot=slot,
                    copy_index=copy_index,
                    copies=copies,
                    flags=flags,
                )
        start, end = _access_interval(access)
        size = int(buf_list[slot].size)
        if start < 0 or end > size:
            _fail(
                LP_ERR_BAD_PLAN,
                f"access interval [{start},{end}) exceeds buffer_slot={slot} size {size}",
                owner=owner,
                index=index,
                buffer_slot=slot,
                interval=[start, end],
                size=size,
            )


def validate_access_conflicts(steps: Any, buffers: Any = None) -> None:
    """Validate RAW/WAR/WAW conflict closure over access intervals."""
    seq, buf_seq = _resolve_steps_buffers(steps, buffers)
    seq = tuple(seq)
    validate_waits(seq)
    closure = effective_dependency_closure(seq)
    access_per_step: list[tuple[Access, ...]] = []
    for idx, step in enumerate(seq):
        acc = _step_access_tuple(step)
        for a_idx, access in enumerate(acc):
            _validate_access_entry(access, buf_seq, owner=f"step[{idx}]", index=a_idx)
        access_per_step.append(acc)
    n = len(seq)
    for i in range(n):
        for j in range(i + 1, n):
            if i in closure[j]:
                continue
            for a_idx, a in enumerate(access_per_step[i]):
                for b_idx, b in enumerate(access_per_step[j]):
                    overlap = _access_conflict(a, b)
                    if overlap is None:
                        continue
                    slot = int(a.buffer_slot)
                    details = {
                        "reason": "access_conflict",
                        "buffer_slot": slot,
                        "step_a": i,
                        "step_b": j,
                        "access_index_a": a_idx,
                        "access_index_b": b_idx,
                        "interval_a": list(_access_interval(a)),
                        "interval_b": list(_access_interval(b)),
                        "interval": [overlap[0], overlap[1]],
                        "intervals": [list(_access_interval(a)), list(_access_interval(b))],
                        "overlap": [overlap[0], overlap[1]],
                        "mode_a": int(a.mode),
                        "mode_b": int(b.mode),
                    }
                    _fail(
                        LP_ERR_BAD_PLAN,
                        (
                            f"access conflict on buffer_slot={slot}: step {i} "
                            f"mode={int(a.mode)} interval=[{_access_interval(a)[0]},"
                            f"{_access_interval(a)[1]}) vs step {j} mode={int(b.mode)} "
                            f"interval=[{_access_interval(b)[0]},{_access_interval(b)[1]}) "
                            f"overlap=[{overlap[0]},{overlap[1]}) without transitive dependency"
                        ),
                        **details,
                    )


def derive_waits_from_access(steps: Sequence[Any]) -> tuple[tuple[int, ...], ...]:
    """Compiler-side prototype helper: derive waits from access-interval hazards.

    Returns one wait tuple per step, intended to be placed into steps carrying
    `LP_STEP_FLAG_EXPLICIT_DEPS` (empty tuple then means true independence). For a
    step without `LP_STEP_FLAG_EXPLICIT_DEPS` and no hazards, the returned wait tuple
    preserves its implicit previous-step serial default (except step 0).
    """
    seq = tuple(steps)
    access_per_step = [tuple(_step_access_tuple(s)) for s in seq]
    result: list[tuple[int, ...]] = []
    for j, step in enumerate(seq):
        waits: list[int] = []
        for i in range(j):
            hazard = False
            for a in access_per_step[i]:
                for b in access_per_step[j]:
                    if _access_conflict(a, b) is not None:
                        hazard = True
                        break
                if hazard:
                    break
            if hazard:
                waits.append(i)
        if not waits and j > 0 and not step_has_explicit_deps(step):
            waits.append(j - 1)
        result.append(tuple(waits))
    return tuple(result)


# Tile Loop Validation -----------------------------------------------------------------------------

def _coerce_tile_loop_step(step: Any) -> Step:
    try:
        if isinstance(step, TileLoop):
            return Step(kind=LP_STEP_KIND_COMPUTE_HW, engine_id=LP_ENGINE_ID_TILE, tile_loop=step)
        if isinstance(step, Mapping) and "tile_loop" not in step and "kind" not in step:
            return Step(kind=LP_STEP_KIND_COMPUTE_HW, engine_id=LP_ENGINE_ID_TILE, tile_loop=step)
        return _coerce_step(step)
    except PlanValidationError:
        raise
    except (ValueError, TypeError) as exc:
        _fail(LP_ERR_BAD_PLAN, f"invalid tile_loop schema: {exc}", reason="invalid_tile_loop_schema")


def _stage_schedule_overlaps(lag_a: int, lag_b: int, tile_count: int) -> bool:
    """Return True when two lag stages have overlapping active cycle windows.

    Stage with lag L is active at pipeline cycle `t + L` for tiles
    `t in [0, tile_count)`, i.e. cycles `[L, L + tile_count - 1]`.
    """
    return abs(int(lag_a) - int(lag_b)) < int(tile_count)


def _validate_tile_loop_schema(step: Any, buffers: Sequence[Any] | None = None) -> TileLoop:
    """Validate tile_loop schema/ranges/copies/stage conflicts (ABI-independent)."""
    s = _coerce_tile_loop_step(step)
    loop = s.tile_loop
    if not _is_int(loop.tile_count) or int(loop.tile_count) < 0 or int(loop.tile_count) > 0xFFFFFFFF:
        _fail(LP_ERR_BAD_PLAN, "tile_loop tile_count must be a u32 integer", tile_count=repr(loop.tile_count))
    if not _is_int(loop.pipe_depth):
        _fail(LP_ERR_BAD_PLAN, "tile_loop pipe_depth must be an integer", pipe_depth=repr(loop.pipe_depth))
    tile_count = int(loop.tile_count)
    pipe_depth = int(loop.pipe_depth)
    stages = loop.stages
    if tile_count == 0 and pipe_depth == 0 and len(stages) == 0:
        return loop
    kind = int(s.kind)
    if kind != LP_STEP_KIND_COMPUTE_HW:
        _fail(
            LP_ERR_BAD_PLAN,
            f"tile_loop is only allowed on COMPUTE_HW steps (kind={kind})",
            step_kind=kind,
        )
    if tile_count < 1:
        _fail(LP_ERR_BAD_PLAN, "tile_loop requires tile_count >= 1", tile_count=tile_count)
    if pipe_depth < 0 or pipe_depth > LP_MAX_PIPE_DEPTH:
        _fail(
            LP_ERR_BAD_PLAN,
            f"tile_loop pipe_depth {pipe_depth} out of range [0,{LP_MAX_PIPE_DEPTH}]",
            pipe_depth=pipe_depth,
        )
    if len(stages) == 0:
        _fail(
            LP_ERR_BAD_PLAN,
            (
                "active tile_loop requires at least one TILE lag-0 stage for "
                "tile-to-template/descriptor binding (stage_count=0)"
            ),
            reason="stage_template_binding",
            expected_engine_id=int(EngineId.TILE),
            expected_lag=0,
            stage_count=0,
            tile_count=tile_count,
            pipe_depth=pipe_depth,
        )
    if len(stages) > LP_MAX_TILE_STAGES:
        _fail(LP_ERR_BAD_PLAN, "tile_loop stage count exceeds limit", stage_count=len(stages))
    buf_list = tuple(_coerce_buffer(b) for b in buffers) if buffers is not None else None
    prev_lag = -1
    written_slots: dict[int, int] = {}
    stage_lags: list[int] = []
    stage_engines: list[int] = []
    stage_accesses: list[tuple[Access, ...]] = []
    for idx, stage in enumerate(stages):
        if not _is_int(stage.engine_id):
            _fail(LP_ERR_BAD_PLAN, f"tile_loop stage {idx} engine_id must be an integer", stage=idx)
        engine = int(stage.engine_id)
        if engine not in _ENGINE_IDS:
            _fail(
                LP_ERR_BAD_PLAN,
                f"tile_loop stage {idx} has unknown engine_id {engine}",
                stage=idx,
                engine_id=engine,
            )
        if not _is_int(stage.lag):
            _fail(LP_ERR_BAD_PLAN, f"tile_loop stage {idx} lag must be an integer", stage=idx)
        lag = int(stage.lag)
        if lag < 0 or lag > 0xFF:
            _fail(LP_ERR_BAD_PLAN, "tile_loop stage lag must be a u8 non-negative integer", stage=idx, lag=lag)
        if lag < prev_lag:
            _fail(
                LP_ERR_BAD_PLAN,
                "tile_loop stages must be sorted by non-decreasing lag",
                stage=idx,
                lag=lag,
                previous_lag=prev_lag,
            )
        if pipe_depth == 0 and lag != 0:
            _fail(LP_ERR_BAD_PLAN, "pipe_depth 0 requires all stage lags to be 0", stage=idx, lag=lag)
        if lag > pipe_depth:
            _fail(
                LP_ERR_BAD_PLAN,
                f"tile_loop stage lag {lag} exceeds pipe_depth {pipe_depth}",
                stage=idx,
                lag=lag,
                pipe_depth=pipe_depth,
            )
        prev_lag = lag
        if len(stage.access) > LP_MAX_STAGE_ACCESS:
            _fail(LP_ERR_BAD_PLAN, "stage access count exceeds limit", stage=idx, count=len(stage.access))
        for a_idx, access in enumerate(stage.access):
            _validate_access_entry(
                access,
                buf_list,
                owner=f"stage[{idx}]",
                index=a_idx,
                is_stage=True,
            )
            if int(access.mode) in (LP_ACCESS_MODE_WRITE, LP_ACCESS_MODE_RW):
                slot = int(access.buffer_slot)
                written_slots[slot] = written_slots.get(slot, 0) + 1
        stage_lags.append(lag)
        stage_engines.append(engine)
        stage_accesses.append(tuple(stage.access))
    if not any(
        engine == LP_ENGINE_ID_TILE and lag == 0
        for engine, lag in zip(stage_engines, stage_lags)
    ):
        _fail(
            LP_ERR_BAD_PLAN,
            (
                "active tile_loop requires at least one TILE lag-0 stage for "
                "tile-to-template/descriptor binding "
                f"(stage_count={len(stages)}, engine_ids={stage_engines}, lags={stage_lags})"
            ),
            reason="stage_template_binding",
            expected_engine_id=int(EngineId.TILE),
            expected_lag=0,
            stage_count=len(stages),
            tile_count=tile_count,
            pipe_depth=pipe_depth,
            engine_ids=list(stage_engines),
            lags=list(stage_lags),
        )
    if pipe_depth > 0 and buf_list is not None:
        for slot in sorted(written_slots):
            copies = int(buf_list[slot].copies)
            if copies < pipe_depth:
                _fail(
                    LP_ERR_BAD_PLAN,
                    (
                        f"tile_loop pipe_depth={pipe_depth} incompatible with buffer_slot={slot} "
                        f"copies={copies} (need copies >= pipe_depth)"
                    ),
                    buffer_slot=slot,
                    copies=copies,
                    pipe_depth=pipe_depth,
                )
    # Conservative deterministic stage-to-stage resource and access hazard rules.
    for i in range(len(stages)):
        for j in range(i + 1, len(stages)):
            if not _stage_schedule_overlaps(stage_lags[i], stage_lags[j], tile_count):
                continue
            if stage_engines[i] == stage_engines[j]:
                _fail(
                    LP_ERR_BAD_PLAN,
                    (
                        f"tile_loop stages {i} and {j} share engine_id={stage_engines[i]} "
                        f"with overlapping lag schedules lag_a={stage_lags[i]} lag_b={stage_lags[j]} "
                        f"(tile_count={tile_count})"
                    ),
                    reason="stage_engine_conflict",
                    stage_a=i,
                    stage_b=j,
                    engine_id=stage_engines[i],
                    lag_a=stage_lags[i],
                    lag_b=stage_lags[j],
                    lags=[stage_lags[i], stage_lags[j]],
                    tile_count=tile_count,
                )
            for a_idx, a in enumerate(stage_accesses[i]):
                for b_idx, b in enumerate(stage_accesses[j]):
                    copy_a = _access_copy_index(a)
                    copy_b = _access_copy_index(b)
                    if copy_a != copy_b:
                        continue
                    overlap = _access_conflict(a, b)
                    if overlap is None:
                        continue
                    slot = int(a.buffer_slot)
                    _fail(
                        LP_ERR_BAD_PLAN,
                        (
                            f"tile_loop stage access conflict on buffer_slot={slot} copy_index={copy_a}: "
                            f"stage {i} (lag={stage_lags[i]}) mode={int(a.mode)} "
                            f"interval=[{_access_interval(a)[0]},{_access_interval(a)[1]}) vs "
                            f"stage {j} (lag={stage_lags[j]}) mode={int(b.mode)} "
                            f"interval=[{_access_interval(b)[0]},{_access_interval(b)[1]}) "
                            f"overlap=[{overlap[0]},{overlap[1]})"
                        ),
                        reason="stage_access_conflict",
                        buffer_slot=slot,
                        stage_a=i,
                        stage_b=j,
                        lag_a=stage_lags[i],
                        lag_b=stage_lags[j],
                        lags=[stage_lags[i], stage_lags[j]],
                        copy_index=copy_a,
                        copy_index_a=copy_a,
                        copy_index_b=copy_b,
                        copy_indices=[copy_a, copy_b],
                        access_index_a=a_idx,
                        access_index_b=b_idx,
                        interval_a=list(_access_interval(a)),
                        interval_b=list(_access_interval(b)),
                        interval=[overlap[0], overlap[1]],
                        intervals=[list(_access_interval(a)), list(_access_interval(b))],
                        overlap=[overlap[0], overlap[1]],
                        mode_a=int(a.mode),
                        mode_b=int(b.mode),
                        tile_count=tile_count,
                    )
    return loop


def _pipelined_tile_loop_allowed(allow_pipelined: bool, abi_capabilities: int) -> bool:
    if allow_pipelined:
        return True
    if not _is_int(abi_capabilities) or int(abi_capabilities) < 0:
        raise ValueError("abi_capabilities must be a non-negative integer mask.")
    return (int(abi_capabilities) & PLAN_CAP_PIPELINED_TILE_LOOP) != 0


def _enforce_tile_loop_capability(
    loop: TileLoop,
    *,
    allow_pipelined: bool = False,
    abi_capabilities: int = 0,
) -> None:
    pipe_depth = int(loop.pipe_depth)
    if pipe_depth <= 0:
        return
    if _pipelined_tile_loop_allowed(allow_pipelined, abi_capabilities):
        return
    _fail(
        LP_ERR_UNSUPPORTED_OP,
        (
            f"tile_loop.pipe_depth={pipe_depth} > 0 is unsupported on frozen HW ABI v3 "
            f"(no cross-tile pipelining capability); schema is well-formed"
        ),
        reason="pipelined_tile_loop_unsupported_abi_v3",
        pipe_depth=pipe_depth,
        tile_count=int(loop.tile_count),
        unsupported_op=True,
    )


def validate_tile_loop(
    step: Any,
    buffers: Sequence[Any] | None = None,
    *,
    allow_pipelined: bool = False,
    abi_capabilities: int = 0,
) -> None:
    """Validate declarative tile_loop schema, then apply ABI v3 pipe_depth capability gate.

    Schema/range/copy/conflict violations always fail with `LP_ERR_BAD_PLAN`.
    A schema-valid active `pipe_depth > 0` fails with `LP_ERR_UNSUPPORTED_OP` unless
    `allow_pipelined=True` or `abi_capabilities & PLAN_CAP_PIPELINED_TILE_LOOP`.
    """
    loop = _validate_tile_loop_schema(step, buffers)
    if loop.active:
        _enforce_tile_loop_capability(
            loop,
            allow_pipelined=allow_pipelined,
            abi_capabilities=abi_capabilities,
        )


# Reliction Validation / Application ---------------------------------------------------------------

def _validate_reloc_template_target(reloc: Reloc, idx: int, templates: bytes) -> None:
    """Validate a relocation against real 64-byte HWTileDesc template bytes."""
    width = int(reloc.width)
    nbytes = width // 8
    start = int(reloc.template_byte_offset)
    end = start + nbytes
    if start < 0:
        _fail(LP_ERR_BAD_PACKAGE, "reloc template offset is negative", reloc_index=idx)
    if end > len(templates):
        _fail(
            LP_ERR_BAD_PACKAGE,
            f"reloc {idx} target [{start},{end}) out of template bounds {len(templates)}",
            reloc_index=idx,
            interval=[start, end],
            templates_size=len(templates),
        )
    desc_start = (start // LP_HW_TILE_DESC_BYTES) * LP_HW_TILE_DESC_BYTES
    if desc_start + LP_HW_TILE_DESC_BYTES > len(templates):
        _fail(
            LP_ERR_BAD_PACKAGE,
            f"reloc {idx} template at {desc_start} is truncated (templates_size={len(templates)})",
            reloc_index=idx,
            template_offset=desc_start,
            templates_size=len(templates),
        )
    if end > desc_start + LP_HW_TILE_DESC_BYTES:
        _fail(
            LP_ERR_BAD_PACKAGE,
            f"reloc {idx} target [{start},{end}) crosses 64-byte template boundary at {desc_start}",
            reloc_index=idx,
            interval=[start, end],
            template_offset=desc_start,
            reason="crosses_template_boundary",
        )
    intra = start - desc_start
    w15 = int.from_bytes(
        templates[
            desc_start + LP_HW_TILE_DESC_W15_OFFSET:
            desc_start + LP_HW_TILE_DESC_W15_OFFSET + 4
        ],
        "little",
    )
    opcode = (w15 >> LP_HW_TILE_DESC_OPCODE_SHIFT) & LP_HW_TILE_DESC_OPCODE_MASK
    if width == LP_RELOC_WIDTH_32:
        if (intra % 4) != 0 or intra not in LP_HW_TILE_DESC_RELOC32_OFFSETS:
            _fail(
                LP_ERR_BAD_PACKAGE,
                (
                    f"reloc {idx} width=32 target offset {intra} inside template {desc_start} "
                    f"is not an allowed HWTileDesc address/offset field"
                ),
                reloc_index=idx,
                reloc_index_in_template=intra,
                template_offset=desc_start,
                allowed_offsets=list(LP_HW_TILE_DESC_RELOC32_OFFSETS),
                reason="invalid_reloc32_field",
            )
        if opcode != LP_HW_TILE_DESC_OP_TILE:
            _fail(
                LP_ERR_BAD_PACKAGE,
                (
                    f"reloc {idx} width=32 requires a TILE template (opcode={opcode}, "
                    f"expected {LP_HW_TILE_DESC_OP_TILE})"
                ),
                reloc_index=idx,
                template_offset=desc_start,
                opcode=opcode,
                expected_opcode=LP_HW_TILE_DESC_OP_TILE,
                reason="reloc32_template_opcode",
            )
    elif width == LP_RELOC_WIDTH_64:
        if intra != LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET:
            _fail(
                LP_ERR_BAD_PACKAGE,
                (
                    f"reloc {idx} width=64 must target the OP_SET_BASE {{w1,w2}} payload at "
                    f"template offset {LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET} (got {intra})"
                ),
                reloc_index=idx,
                reloc_index_in_template=intra,
                template_offset=desc_start,
                expected_offset=LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET,
                reason="reloc64_set_base_offset",
            )
        if opcode != LP_HW_TILE_DESC_OP_SET_BASE:
            _fail(
                LP_ERR_BAD_PACKAGE,
                (
                    f"reloc {idx} width=64 is only allowed on OP_SET_BASE templates "
                    f"(opcode={opcode}, expected {LP_HW_TILE_DESC_OP_SET_BASE})"
                ),
                reloc_index=idx,
                template_offset=desc_start,
                opcode=opcode,
                expected_opcode=LP_HW_TILE_DESC_OP_SET_BASE,
                reason="reloc64_requires_set_base",
            )
        space_id = (w15 >> LP_HW_TILE_DESC_OP_SPACE_ID_SHIFT) & LP_HW_TILE_DESC_OP_SPACE_ID_MASK
        if space_id > LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID:
            _fail(
                LP_ERR_BAD_PACKAGE,
                (
                    f"reloc {idx} OP_SET_BASE template has invalid space_id={space_id} "
                    f"(ONCHIP/7 and reserved ids are rejected)"
                ),
                reloc_index=idx,
                template_offset=desc_start,
                space_id=space_id,
                max_space_id=LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID,
                reason="reloc64_invalid_space_id",
            )
    else:
        _fail(LP_ERR_BAD_PACKAGE, f"reloc {idx} has invalid width {width}", reloc_index=idx)


def _reloc_intervals(
    relocs: Sequence[Any],
    *,
    buffer_count: int | None,
    templates_size: int | None,
    steps: Sequence[Any] | None,
    templates: bytes | None = None,
) -> list[tuple[Reloc, int]]:
    coerced = tuple(_coerce_reloc(r) for r in relocs)
    templates_bytes = bytes(templates) if templates is not None else None
    if len(coerced) > LP_MAX_RELOCS:
        _fail(LP_ERR_BAD_PACKAGE, "reloc_count exceeds LP_MAX_RELOCS", count=len(coerced))
    template_ranges: list[tuple[int, int]] = []
    if steps is not None:
        for idx, step in enumerate((_coerce_step(s) for s in steps)):
            if int(step.template_size) > 0:
                template_ranges.append(
                    (int(step.template_offset), int(step.template_offset) + int(step.template_size))
                )
        if len(template_ranges) == 0 and len(coerced) > 0:
            _fail(
                LP_ERR_BAD_PACKAGE,
                "dangling relocations: no step owns a template range",
                reloc_count=len(coerced),
            )
    intervals: list[tuple[Reloc, int]] = []
    for idx, reloc in enumerate(coerced):
        width = int(reloc.width)
        if width not in (LP_RELOC_WIDTH_32, LP_RELOC_WIDTH_64):
            _fail(
                LP_ERR_BAD_PACKAGE,
                f"reloc {idx} has invalid width {width}",
                reloc_index=idx,
                width=width,
            )
        kind = int(reloc.kind)
        if kind not in (LP_RELOC_KIND_ABS_BASE, LP_RELOC_KIND_BASE_PLUS_OFFSET):
            _fail(
                LP_ERR_BAD_PACKAGE,
                f"reloc {idx} has invalid kind {kind}",
                reloc_index=idx,
                kind=kind,
            )
        if int(reloc.flags) != 0:
            _fail(LP_ERR_BAD_PACKAGE, "reloc flags must be zero", reloc_index=idx)
        slot = int(reloc.bo_slot)
        if buffer_count is not None and (slot < 0 or slot >= int(buffer_count)):
            _fail(
                LP_ERR_BAD_PACKAGE,
                f"reloc {idx} bo_slot={slot} out of range (buffer_count={buffer_count})",
                reloc_index=idx,
                bo_slot=slot,
                buffer_count=int(buffer_count),
            )
        nbytes = width // 8
        start = int(reloc.template_byte_offset)
        end = start + nbytes
        if start < 0:
            _fail(LP_ERR_BAD_PACKAGE, "reloc template offset is negative", reloc_index=idx)
        if templates_size is not None and end > int(templates_size):
            _fail(
                LP_ERR_BAD_PACKAGE,
                f"reloc {idx} target [{start},{end}) out of template bounds {templates_size}",
                reloc_index=idx,
                interval=[start, end],
                templates_size=int(templates_size),
            )
        if steps is not None:
            owned = any(lo <= start and end <= hi for lo, hi in template_ranges)
            if not owned:
                _fail(
                    LP_ERR_BAD_PACKAGE,
                    f"reloc {idx} target [{start},{end}) crosses template/tile boundary",
                    reloc_index=idx,
                    interval=[start, end],
                )
        if templates_bytes is not None:
            _validate_reloc_template_target(reloc, idx, templates_bytes)
        intervals.append((reloc, nbytes))
    ordered = sorted(
        ((int(r.template_byte_offset), int(r.template_byte_offset) + nbytes, idx, r) for idx, (r, nbytes) in enumerate(intervals)),
        key=lambda item: (item[0], item[1], item[2]),
    )
    for pos in range(1, len(ordered)):
        prev_start, prev_end, prev_idx, _prev_r = ordered[pos - 1]
        cur_start, cur_end, cur_idx, _cur_r = ordered[pos]
        if cur_start < prev_end:
            _fail(
                LP_ERR_BAD_PACKAGE,
                f"duplicate/overlapping relocation targets: reloc {prev_idx} [{prev_start},{prev_end}) "
                f"and reloc {cur_idx} [{cur_start},{cur_end})",
                reason="duplicate_reloc",
                first_reloc=prev_idx,
                second_reloc=cur_idx,
                interval_a=[prev_start, prev_end],
                interval_b=[cur_start, cur_end],
            )
    return intervals


def validate_relocations(
    relocs: Sequence[Any],
    *,
    buffer_count: int,
    templates_size: int,
    steps: Sequence[Any] | None = None,
    templates: bytes | None = None,
) -> None:
    """Validate relocation table bounds/width/kind/duplicates/dangling/tile boundary.

    When `templates` bytes are supplied, additionally enforces real 64-byte
    HWTileDesc/OP_SET_BASE template opcode, field-offset, alignment, and space_id
    rules. `None` keeps the structural checks for callers without template bytes.
    """
    _reloc_intervals(
        relocs,
        buffer_count=_require_int(buffer_count, "buffer_count", minimum=0),
        templates_size=_require_int(templates_size, "templates_size", minimum=0),
        steps=steps,
        templates=templates,
    )


validate_relocs = validate_relocations
validate_reloc_table = validate_relocations


def apply_relocations(
    template_bytes: bytes | bytearray | memoryview,
    relocs: Sequence[Any],
    bo_bases: Sequence[int],
    *,
    steps: Sequence[Any] | None = None,
    buffer_count: int | None = None,
    templates: bytes | None = None,
) -> bytes:
    """Pure address-independent relocation patch: returns a new patched bytes object.

    When `templates` bytes are supplied (normally the same 64B-template image being
    patched), real HWTileDesc/OP_SET_BASE template field/opcode rules are validated
    before patching; `None` keeps structural checks only.
    """
    original = bytes(template_bytes)
    templates_bytes = bytes(templates) if templates is not None else None
    if templates_bytes is not None and len(templates_bytes) != len(original):
        _fail(
            LP_ERR_BAD_PACKAGE,
            "apply_relocations templates bytes length does not match template_bytes length",
            templates_size=len(templates_bytes),
            template_bytes_size=len(original),
        )
    if isinstance(bo_bases, Mapping):
        bases_map = {int(k): v for k, v in bo_bases.items()}
    else:
        bases_map = None
        bases = tuple(bo_bases)
    if buffer_count is None:
        if bases_map is not None:
            buf_count = (max(bases_map) + 1) if bases_map else 0
        else:
            buf_count = len(bases)
    else:
        buf_count = int(buffer_count)
    intervals = _reloc_intervals(
        relocs,
        buffer_count=buf_count,
        templates_size=len(original),
        steps=steps,
        templates=templates_bytes,
    )
    out = bytearray(original)
    for idx, (reloc, nbytes) in enumerate(intervals):
        slot = int(reloc.bo_slot)
        if bases_map is not None:
            if slot not in bases_map:
                _fail(
                    LP_ERR_BAD_PACKAGE,
                    f"reloc {idx} missing bo_base for bo_slot={slot}",
                    reloc_index=idx,
                    bo_slot=slot,
                    bo_base_count=len(bases_map),
                )
            base_val = bases_map[slot]
        else:
            if slot >= len(bases):
                _fail(
                    LP_ERR_BAD_PACKAGE,
                    f"reloc {idx} missing bo_base for bo_slot={slot}",
                    reloc_index=idx,
                    bo_slot=slot,
                    bo_base_count=len(bases),
                )
            base_val = bases[slot]
        if not _is_int(base_val) or base_val < 0:
            _fail(
                LP_ERR_BAD_PACKAGE,
                f"reloc {idx} bo_base[{slot}] is not a non-negative integer",
                reloc_index=idx,
                bo_slot=slot,
            )
        base_val = int(base_val)
        kind = int(reloc.kind)
        offset = int(reloc.bo_byte_offset)
        if kind == LP_RELOC_KIND_ABS_BASE:
            value = base_val
        elif kind == LP_RELOC_KIND_BASE_PLUS_OFFSET:
            value = base_val + offset
        else:
            _fail(LP_ERR_BAD_PACKAGE, f"reloc {idx} has invalid kind {kind}", reloc_index=idx)
        max_value = (1 << (nbytes * 8)) - 1
        if value < 0 or value > max_value:
            _fail(
                LP_ERR_BAD_PACKAGE,
                f"reloc {idx} value 0x{value:X} overflows {nbytes * 8}-bit target",
                reloc_index=idx,
                value=value,
                width=int(reloc.width),
            )
        start = int(reloc.template_byte_offset)
        out[start:start + nbytes] = value.to_bytes(nbytes, "little")
    return bytes(out)


# Plan Semantic Validation Umbrella ----------------------------------------------------------------

def _validate_buffers(buffers: Sequence[BufferSlot]) -> None:
    if len(buffers) > LP_MAX_BUFFERS:
        _fail(LP_ERR_BAD_PACKAGE, "buffer_count exceeds LP_MAX_BUFFERS", count=len(buffers))
    for idx, buf in enumerate(buffers):
        if int(buf.flags) != 0:
            _fail(
                LP_ERR_BAD_PLAN,
                f"buffer slot {idx} flags must be zero",
                slot=idx,
                flags=int(buf.flags),
            )
        if int(buf.slot) != idx:
            _fail(
                LP_ERR_BAD_PLAN,
                f"buffer slot {buf.slot} at index {idx} must use sequential slot == index",
                index=idx,
                slot=int(buf.slot),
            )
        if int(buf.copies) < 1:
            _fail(LP_ERR_BAD_PLAN, f"buffer slot {idx} copies must be >= 1", slot=idx, copies=int(buf.copies))
        if int(buf.owner_class) not in _BUFFER_OWNERS:
            _fail(
                LP_ERR_BAD_PLAN,
                f"buffer slot {idx} has unknown owner_class {int(buf.owner_class)}",
                slot=idx,
                owner_class=int(buf.owner_class),
            )
        align = int(buf.alignment)
        if align != 0 and (align & (align - 1)) != 0:
            _fail(LP_ERR_BAD_PLAN, f"buffer slot {idx} alignment must be power of two", slot=idx, alignment=align)
        if int(buf.reserved0) != 0 or int(buf.reserved1) != 0:
            _fail(LP_ERR_BAD_PLAN, f"buffer slot {idx} reserved fields must be zero", slot=idx)


def _validate_names(names: Sequence[str], header: PlanHeader | None) -> None:
    if len(names) > LP_MAX_NAME_COUNT:
        _fail(LP_ERR_BAD_PACKAGE, "name_count exceeds LP_MAX_NAME_COUNT", count=len(names))
    total = 0
    for idx, name in enumerate(names):
        if not isinstance(name, str):
            _fail(LP_ERR_BAD_PLAN, "name entry must be a string", index=idx)
        raw = name.encode("utf-8")
        if len(raw) > LP_MAX_NAME_BYTES:
            _fail(
                LP_ERR_BAD_PLAN,
                f"name {idx} length {len(raw)} exceeds LP_MAX_NAME_BYTES ({LP_MAX_NAME_BYTES})",
                index=idx,
                length=len(raw),
            )
        if "\x00" in name:
            _fail(LP_ERR_BAD_PLAN, f"name {idx} contains NUL", index=idx)
        total += len(raw) + 4
    if total > LP_MAX_NAMES_BYTES:
        _fail(LP_ERR_BAD_PACKAGE, "NAMES section exceeds LP_MAX_NAMES_BYTES", size=total)


def _validate_source_op(value: int, source_op_count: int, owner: str) -> None:
    v = int(value)
    if v == LP_SOURCE_OP_INDEX_NONE:
        return
    if v < 0 or v > LP_MAX_SOURCE_OPS or v > 0xFFFF:
        _fail(LP_ERR_BAD_PLAN, f"{owner} source_op_index {v} out of range", source_op_index=v)
    if source_op_count > 0 and v >= source_op_count:
        _fail(
            LP_ERR_BAD_PLAN,
            f"{owner} source_op_index {v} exceeds source_op_count {source_op_count}",
            source_op_index=v,
            source_op_count=source_op_count,
        )


def _validate_name_ref(value: int, name_count: int, owner: str) -> None:
    v = int(value)
    if v == LP_NAME_REF_NONE:
        return
    if v < 0 or v >= name_count:
        _fail(
            LP_ERR_BAD_PLAN,
            f"{owner} name_ref {v} out of range (name_count={name_count})",
            name_ref=v,
            name_count=name_count,
        )


_FLOAT_DTYPES = frozenset({
    int(DType.FP16),
    int(DType.BF16),
    int(DType.FP32),
})
_PACKED4_DTYPES = frozenset({
    int(DType.INT4),
    int(DType.UINT4),
})


def _validate_tensor_quant(idx: int, tensor: TensorDesc, constants_len: int) -> None:
    """Mirror RT1 validator tensor quant/dtype hardening (C `lp_ldi_check_tensor_quant`)."""
    quant = tensor.quant
    dtype = int(tensor.dtype)
    ndim = int(tensor.ndim)
    if int(quant.flags) != 0:
        _fail(
            LP_ERR_BAD_PLAN,
            "tensor quant flags must be zero",
            index=idx,
            flags=int(quant.flags),
        )
    if int(quant.reserved0) != 0:
        _fail(LP_ERR_BAD_PLAN, "tensor quant reserved0 must be zero", index=idx)
    mode = int(quant.mode)
    if mode not in _QUANT_MODES:
        _fail(
            LP_ERR_BAD_PLAN,
            f"tensor {idx} has unknown quant mode {mode}",
            index=idx,
            mode=mode,
        )
    for fname, fval in (
        ("scale_ref", quant.scale_ref),
        ("scale_count", quant.scale_count),
        ("channel_offset", quant.channel_offset),
        ("group_size", quant.group_size),
        ("group_scale_ref", quant.group_scale_ref),
        ("zp_ref", quant.zp_ref),
    ):
        if int(fval) < 0:
            _fail(
                LP_ERR_BAD_PLAN,
                f"tensor {idx} quant {fname} must be non-negative",
                index=idx,
                field=fname,
                value=int(fval),
            )
    group = int(quant.group_size)
    if group != 0 and group not in LOWBIT_GROUP_SIZES:
        _fail(
            LP_ERR_BAD_PLAN,
            f"tensor {idx} quant group_size {group} invalid",
            index=idx,
            group_size=group,
        )
    scale_ref = int(quant.scale_ref)
    scale_count = int(quant.scale_count)
    group_ref = int(quant.group_scale_ref)
    zp_ref = int(quant.zp_ref)
    zero_point = int(quant.zero_point)
    if mode == LP_QUANT_MODE_NONE:
        if (
            scale_ref != 0 or scale_count != 0 or group != 0 or
            group_ref != 0 or zp_ref != 0 or zero_point != 0
        ):
            _fail(
                LP_ERR_BAD_PLAN,
                f"tensor {idx} quant mode NONE requires zero quant fields",
                index=idx,
                mode=mode,
            )
        return
    if dtype in _FLOAT_DTYPES:
        _fail(
            LP_ERR_BAD_PLAN,
            f"tensor {idx} quantized mode {mode} invalid for float dtype {dtype}",
            index=idx,
            dtype=dtype,
            mode=mode,
        )
    if scale_count < 1:
        _fail(
            LP_ERR_BAD_PLAN,
            f"tensor {idx} quantized mode requires scale_count >= 1",
            index=idx,
            scale_count=scale_count,
        )
    scale_end = scale_ref + 4 * scale_count
    if scale_end > constants_len:
        _fail(
            LP_ERR_BAD_PLAN,
            f"tensor {idx} quant scale range exceeds CONSTANTS",
            index=idx,
            interval=[scale_ref, scale_end],
            constants_bytes=constants_len,
        )
    if mode == LP_QUANT_MODE_GROUP_SYM:
        if group == 0:
            _fail(LP_ERR_BAD_PLAN, f"tensor {idx} GROUP_SYM requires group_size", index=idx)
        if dtype not in _PACKED4_DTYPES:
            _fail(
                LP_ERR_BAD_PLAN,
                f"tensor {idx} GROUP_SYM requires INT4/UINT4 dtype",
                index=idx,
                dtype=dtype,
            )
        if group_ref + 4 > constants_len:
            _fail(
                LP_ERR_BAD_PLAN,
                f"tensor {idx} quant group_scale_ref range exceeds CONSTANTS",
                index=idx,
                interval=[group_ref, group_ref + 4],
                constants_bytes=constants_len,
            )
    else:
        if group != 0 or group_ref != 0:
            _fail(
                LP_ERR_BAD_PLAN,
                f"tensor {idx} quant mode {mode} requires zero group fields",
                index=idx,
                mode=mode,
            )
        if mode in (LP_QUANT_MODE_PER_TENSOR_AFFINE, LP_QUANT_MODE_PER_TENSOR_SYM):
            if scale_count != 1:
                _fail(
                    LP_ERR_BAD_PLAN,
                    f"tensor {idx} per-tensor quant requires scale_count == 1",
                    index=idx,
                    scale_count=scale_count,
                )
        if mode == LP_QUANT_MODE_PER_CHANNEL_SYM:
            d0 = int(tensor.dims[0]) if ndim >= 1 else 0
            if 1 <= ndim <= LP_MAX_DIMS and d0 > 0:
                if int(quant.channel_offset) > d0 or scale_count > d0 - int(quant.channel_offset):
                    _fail(
                        LP_ERR_BAD_PLAN,
                        f"tensor {idx} PER_CHANNEL_SYM channel range exceeds dims[0]",
                        index=idx,
                        channel_offset=int(quant.channel_offset),
                        scale_count=scale_count,
                        dims0=d0,
                    )
        if mode in (LP_QUANT_MODE_PER_TENSOR_SYM, LP_QUANT_MODE_PER_CHANNEL_SYM):
            if zero_point != 0:
                _fail(
                    LP_ERR_BAD_PLAN,
                    f"tensor {idx} symmetric quant requires zero_point == 0",
                    index=idx,
                    zero_point=zero_point,
                )
    if zp_ref >= constants_len:
        _fail(
            LP_ERR_BAD_PLAN,
            f"tensor {idx} quant zp_ref exceeds CONSTANTS",
            index=idx,
            zp_ref=zp_ref,
            constants_bytes=constants_len,
        )
    if mode != LP_QUANT_MODE_GROUP_SYM and zp_ref + scale_count > constants_len:
        _fail(
            LP_ERR_BAD_PLAN,
            f"tensor {idx} quant zp range exceeds CONSTANTS",
            index=idx,
            interval=[zp_ref, zp_ref + scale_count],
            constants_bytes=constants_len,
        )
    if dtype == int(DType.INT8):
        if not (-128 <= zero_point <= 127):
            _fail(LP_ERR_BAD_PLAN, f"tensor {idx} INT8 zero_point out of range", index=idx, zero_point=zero_point)
    elif dtype == int(DType.UINT8):
        if not (0 <= zero_point <= 255):
            _fail(LP_ERR_BAD_PLAN, f"tensor {idx} UINT8 zero_point out of range", index=idx, zero_point=zero_point)
    elif dtype == int(DType.INT4):
        if not (-8 <= zero_point <= 7):
            _fail(LP_ERR_BAD_PLAN, f"tensor {idx} INT4 zero_point out of range", index=idx, zero_point=zero_point)
    elif dtype == int(DType.UINT4):
        if not (0 <= zero_point <= 15):
            _fail(LP_ERR_BAD_PLAN, f"tensor {idx} UINT4 zero_point out of range", index=idx, zero_point=zero_point)


def _validate_tensors(
    tensors: Sequence[TensorDesc],
    buffers: Sequence[BufferSlot],
    constants: bytes,
    names: Sequence[str],
    source_op_count: int,
) -> None:
    if len(tensors) > LP_MAX_TENSORS:
        _fail(LP_ERR_BAD_PACKAGE, "tensor_count exceeds LP_MAX_TENSORS", count=len(tensors))
    constants_len = len(constants)
    for idx, tensor in enumerate(tensors):
        if int(tensor.ndim) > LP_MAX_DIMS:
            _fail(LP_ERR_BAD_PLAN, f"tensor {idx} ndim {tensor.ndim} exceeds LP_MAX_DIMS", index=idx)
        if int(tensor.flags) != 0:
            _fail(
                LP_ERR_BAD_PLAN,
                f"tensor {idx} flags must be zero",
                index=idx,
                flags=int(tensor.flags),
            )
        if int(tensor.layout_kind) not in _LAYOUT_KINDS:
            _fail(
                LP_ERR_BAD_PLAN,
                f"tensor {idx} has unknown layout_kind {int(tensor.layout_kind)}",
                index=idx,
                layout_kind=int(tensor.layout_kind),
            )
        if int(tensor.dtype) not in _DTYPE_VALUES:
            _fail(
                LP_ERR_BAD_PLAN,
                f"tensor {idx} has unknown dtype {int(tensor.dtype)}",
                index=idx,
                dtype=int(tensor.dtype),
            )
        if int(tensor.span_count) > LP_MAX_SPANS or int(tensor.span_count) != len(tensor.spans):
            _fail(
                LP_ERR_BAD_PLAN,
                f"tensor {idx} span_count invalid",
                index=idx,
                span_count=int(tensor.span_count),
                spans=len(tensor.spans),
            )
        for sidx, span in enumerate(tensor.spans):
            if int(span.flags) != 0:
                _fail(
                    LP_ERR_BAD_PLAN,
                    "memory span flags must be zero",
                    index=idx,
                    span=sidx,
                    flags=int(span.flags),
                )
            if int(span.reserved) != 0:
                _fail(LP_ERR_BAD_PLAN, "memory span reserved must be zero", index=idx, span=sidx)
            slot = int(span.buffer_slot)
            if slot >= len(buffers):
                _fail(
                    LP_ERR_BAD_PLAN,
                    f"tensor {idx} span {sidx} buffer_slot={slot} out of range",
                    index=idx,
                    span=sidx,
                    buffer_slot=slot,
                )
            end = int(span.byte_offset) + int(span.byte_len)
            if end > int(buffers[slot].size):
                _fail(
                    LP_ERR_BAD_PLAN,
                    f"tensor {idx} span {sidx} exceeds buffer_slot={slot} size",
                    index=idx,
                    span=sidx,
                    buffer_slot=slot,
                    interval=[int(span.byte_offset), end],
                )
            if int(tensor.offset_bytes) > int(buffers[slot].size):
                _fail(
                    LP_ERR_BAD_PLAN,
                    f"tensor {idx} offset_bytes exceeds buffer_slot={slot} size",
                    index=idx,
                    span=sidx,
                    buffer_slot=slot,
                    offset_bytes=int(tensor.offset_bytes),
                    buffer_size=int(buffers[slot].size),
                )
        if int(tensor.layout_kind) == LP_LAYOUT_KIND_ONCHIP and int(tensor.span_count) == 0:
            _fail(
                LP_ERR_BAD_PLAN,
                f"tensor {idx} ONCHIP layout requires at least one span",
                index=idx,
                span_count=int(tensor.span_count),
            )
        _validate_tensor_quant(idx, tensor, constants_len)
        _validate_source_op(tensor.source_op_index, source_op_count, f"tensor[{idx}]")
        _validate_name_ref(tensor.name_ref, len(names), f"tensor[{idx}]")


def _validate_steps(
    steps: Sequence[Step],
    buffers: Sequence[BufferSlot],
    tensors: Sequence[TensorDesc],
    constants: bytes,
    templates: bytes,
    names: Sequence[str],
    source_op_count: int,
) -> None:
    if len(steps) > LP_MAX_STEPS:
        _fail(LP_ERR_BAD_PACKAGE, "step_count exceeds LP_MAX_STEPS", count=len(steps))
    constants_len = len(constants)
    templates_len = len(templates)
    template_ranges: list[tuple[int, int, int]] = []
    for idx, step in enumerate(steps):
        kind = int(step.kind)
        if kind not in _STEP_KINDS:
            _fail(LP_ERR_BAD_PLAN, f"step {idx} has unknown kind {kind}", step=idx, kind=kind)
        engine = int(step.engine_id)
        if engine not in _ENGINE_IDS:
            _fail(LP_ERR_BAD_PLAN, f"step {idx} has unknown engine_id {engine}", step=idx, engine_id=engine)
        pk = int(step.payload_kind)
        if pk not in _PAYLOAD_KINDS:
            _fail(LP_ERR_BAD_PLAN, f"step {idx} has unknown payload_kind {pk}", step=idx, payload_kind=pk)
        if kind != LP_STEP_KIND_COMPUTE_HW:
            if int(step.template_size) != 0 or int(step.template_offset) != 0:
                _fail(
                    LP_ERR_BAD_PLAN,
                    f"step {idx} non-COMPUTE_HW step must not own templates",
                    step=idx,
                    kind=kind,
                    template_offset=int(step.template_offset),
                    template_size=int(step.template_size),
                )
            if pk == LP_PAYLOAD_KIND_GEMM:
                _fail(
                    LP_ERR_BAD_PLAN,
                    f"step {idx} non-COMPUTE_HW step must not carry GEMM payload",
                    step=idx,
                    kind=kind,
                    payload_kind=pk,
                )
        _validate_step_flags(step, idx)
        if int(step.reserved) != 0:
            _fail(LP_ERR_BAD_PLAN, f"step {idx} reserved must be zero", step=idx)
        _validate_source_op(step.source_op_index, source_op_count, f"step[{idx}]")
        _validate_name_ref(step.name_ref, len(names), f"step[{idx}]")
        if len(step.waits_on) > LP_MAX_WAITS_PER_STEP:
            _fail(LP_ERR_BAD_PLAN, f"step {idx} waits count exceeds limit", step=idx, count=len(step.waits_on))
        if len(step.access) > LP_MAX_ACCESS_PER_STEP:
            _fail(LP_ERR_BAD_PLAN, f"step {idx} access count exceeds limit", step=idx, count=len(step.access))
        for a_idx, access in enumerate(step.access):
            _validate_access_entry(access, buffers, owner=f"step[{idx}]", index=a_idx)
        p_off = int(step.payload_offset)
        p_size = int(step.payload_size)
        if p_size > 0:
            if p_off + p_size > constants_len:
                _fail(
                    LP_ERR_BAD_PLAN,
                    f"step {idx} payload range exceeds CONSTANTS",
                    step=idx,
                    interval=[p_off, p_off + p_size],
                    constants_bytes=constants_len,
                )
        elif p_off > constants_len:
            _fail(LP_ERR_BAD_PLAN, f"step {idx} payload_offset exceeds CONSTANTS", step=idx)
        if pk == LP_PAYLOAD_KIND_GEMM:
            if p_size != LP_COMPUTE_PAYLOAD_BYTES:
                _fail(
                    LP_ERR_BAD_PLAN,
                    f"step {idx} GEMM payload_size must be {LP_COMPUTE_PAYLOAD_BYTES}",
                    step=idx,
                    payload_size=p_size,
                )
            payload = ComputePayload.unpack(constants[p_off:p_off + p_size])
            for ref_name in (
                "input_tensor", "input2_tensor", "weight_tensor",
                "output_tensor", "epilogue_tensor", "lut_tensor",
            ):
                ref = int(getattr(payload, ref_name))
                if ref != LP_GEMM_TENSOR_REF_NONE and ref >= len(tensors):
                    _fail(
                        LP_ERR_BAD_PLAN,
                        f"step {idx} GEMM payload {ref_name}={ref} out of range",
                        step=idx,
                        field=ref_name,
                        ref=ref,
                        tensor_count=len(tensors),
                    )
            if int(payload.params_size) > 0:
                par_end = int(payload.params_offset) + int(payload.params_size)
                if par_end > constants_len:
                    _fail(
                        LP_ERR_BAD_PLAN,
                        f"step {idx} GEMM payload params range exceeds CONSTANTS",
                        step=idx,
                        interval=[int(payload.params_offset), par_end],
                    )
            if int(payload.reserved0) != 0 or int(payload.reserved1) != 0:
                _fail(LP_ERR_BAD_PLAN, f"step {idx} GEMM payload reserved fields must be zero", step=idx)
        loop = _validate_tile_loop_schema(step, buffers)
        if int(loop.active) and kind != LP_STEP_KIND_COMPUTE_HW:
            _fail(
                LP_ERR_BAD_PLAN,
                f"step {idx} active tile_loop is only allowed on COMPUTE_HW",
                step=idx,
                kind=kind,
            )
        t_off = int(step.template_offset)
        t_size = int(step.template_size)
        if t_size > LP_MAX_TEMPLATE_BYTES:
            _fail(
                LP_ERR_BAD_PLAN,
                f"step {idx} template_size {t_size} exceeds LP_MAX_TEMPLATE_BYTES",
                step=idx,
                template_size=t_size,
            )
        if t_size > 0:
            if t_off < 0 or t_off + t_size > templates_len:
                _fail(
                    LP_ERR_BAD_PLAN,
                    f"step {idx} template range exceeds TEMPLATES",
                    step=idx,
                    template_offset=t_off,
                    template_size=t_size,
                    interval=[t_off, t_off + t_size],
                    templates_bytes=templates_len,
                )
            if (t_off % LP_HW_TILE_DESC_BYTES) != 0 or (t_size % LP_HW_TILE_DESC_BYTES) != 0:
                _fail(
                    LP_ERR_BAD_PLAN,
                    (
                        f"step {idx} template range offset={t_off} size={t_size} must be "
                        f"{LP_HW_TILE_DESC_BYTES}-byte aligned/multiple"
                    ),
                    step=idx,
                    template_offset=t_off,
                    template_size=t_size,
                    template_bytes=LP_HW_TILE_DESC_BYTES,
                )
            prev = next(
                (
                    (prev_idx, prev_lo, prev_hi)
                    for prev_idx, prev_lo, prev_hi in template_ranges
                    if t_off < prev_hi and prev_lo < t_off + t_size
                ),
                None,
            )
            if prev is not None:
                _fail(
                    LP_ERR_BAD_PLAN,
                    f"step {idx} template range overlaps step {prev[0]}",
                    step=idx,
                    other_step=prev[0],
                    template_offset=t_off,
                    template_size=t_size,
                    interval=[t_off, t_off + t_size],
                    other_interval=[prev[1], prev[2]],
                )
            template_ranges.append((idx, t_off, t_off + t_size))
        elif t_off < 0 or t_off > templates_len:
            _fail(LP_ERR_BAD_PLAN, f"step {idx} template_offset exceeds TEMPLATES", step=idx)
        if int(loop.active) and kind == LP_STEP_KIND_COMPUTE_HW:
            expected_template_size = int(loop.tile_count) * LP_HW_TILE_DESC_BYTES
            if t_size != expected_template_size:
                _fail(
                    LP_ERR_BAD_PLAN,
                    (
                        f"step {idx} active tile_loop (tile_count={loop.tile_count}) requires "
                        f"template_size={expected_template_size}, got {t_size}"
                    ),
                    step=idx,
                    tile_count=int(loop.tile_count),
                    template_size=t_size,
                    expected_template_size=expected_template_size,
                )


def validate_plan(
    plan: Any = None,
    *,
    tensors: Sequence[Any] | None = None,
    steps: Sequence[Any] | None = None,
    buffers: Sequence[Any] | None = None,
    relocs: Sequence[Any] | None = None,
    names: Sequence[str] | None = None,
    templates: bytes | None = None,
    constants: bytes | None = None,
    plan_header: PlanHeader | None = None,
    allow_pipelined: bool = False,
    abi_capabilities: int = 0,
) -> None:
    """Validate an in-memory ExecutionPlan or ParsedPackage (raises PlanValidationError)."""
    if plan is not None:
        if isinstance(plan, ParsedPackage):
            base_tensors = plan.tensors
            base_steps = plan.steps
            base_buffers = plan.buffers
            base_relocs = plan.relocs
            base_names = plan.names
            base_templates = plan.templates
            base_constants = plan.constants
            base_header = plan.plan_header
        elif isinstance(plan, Plan):
            base_tensors = plan.tensors
            base_steps = plan.steps
            base_buffers = plan.buffers
            base_relocs = plan.relocs
            base_names = plan.names
            base_templates = plan.templates
            base_constants = plan.constants
            base_header = plan_header
        elif isinstance(plan, Mapping):
            base_tensors = plan.get("tensors", ())
            base_steps = plan.get("steps", ())
            base_buffers = plan.get("buffers", ())
            base_relocs = plan.get("relocs", ())
            base_names = plan.get("names", ())
            base_templates = plan.get("templates", b"")
            base_constants = plan.get("constants", b"")
            base_header = plan.get("plan_header", plan_header)
        else:
            raise TypeError(f"Unsupported plan object {type(plan).__name__}.")
    else:
        base_tensors = ()
        base_steps = ()
        base_buffers = ()
        base_relocs = ()
        base_names = ()
        base_templates = b""
        base_constants = b""
        base_header = plan_header

    tensors_seq = tuple(_coerce_tensor(t) for t in (base_tensors if tensors is None else tensors))
    steps_seq = tuple(_coerce_step(s) for s in (base_steps if steps is None else steps))
    buffers_seq = tuple(_coerce_buffer(b) for b in (base_buffers if buffers is None else buffers))
    relocs_seq = tuple(_coerce_reloc(r) for r in (base_relocs if relocs is None else relocs))
    names_seq = tuple(str(n) for n in (base_names if names is None else names))
    templates_bytes = bytes(base_templates if templates is None else templates)
    constants_bytes = bytes(base_constants if constants is None else constants)

    if len(templates_bytes) > LP_MAX_TEMPLATES_BYTES:
        _fail(LP_ERR_BAD_PACKAGE, "TEMPLATES section exceeds LP_MAX_TEMPLATES_BYTES", size=len(templates_bytes))
    if (len(templates_bytes) % LP_HW_TILE_DESC_BYTES) != 0:
        _fail(
            LP_ERR_BAD_PLAN,
            (
                f"TEMPLATES section size {len(templates_bytes)} is not a multiple of "
                f"{LP_HW_TILE_DESC_BYTES}-byte HWTileDesc templates"
            ),
            templates_bytes=len(templates_bytes),
            template_bytes=LP_HW_TILE_DESC_BYTES,
        )
    if len(constants_bytes) > LP_MAX_CONSTANTS_BYTES:
        _fail(LP_ERR_BAD_PACKAGE, "CONSTANTS section exceeds LP_MAX_CONSTANTS_BYTES", size=len(constants_bytes))

    header = base_header
    if header is not None:
        if int(header.schema_version) != LP_PLAN_SCHEMA_VERSION:
            _fail(
                LP_ERR_BAD_PLAN,
                f"unsupported plan schema_version {header.schema_version}",
                schema_version=int(header.schema_version),
            )
        if int(header.flags) != 0:
            _fail(
                LP_ERR_BAD_PLAN,
                "plan header flags must be zero",
                flags=int(header.flags),
            )
        if (
            int(header.tensor_section_id) != LP_SECTION_ID_TENSORS
            or int(header.step_section_id) != LP_SECTION_ID_STEPS
            or int(header.buffer_section_id) != LP_SECTION_ID_BUFFERS
            or int(header.template_section_id) != LP_SECTION_ID_TEMPLATES
            or int(header.reloc_section_id) != LP_SECTION_ID_RELOCS
            or int(header.name_section_id) != LP_SECTION_ID_NAMES
            or int(header.constant_section_id) != LP_SECTION_ID_CONSTANTS
            or int(header.exec_plan_section_id) != LP_SECTION_ID_EXEC_PLAN
        ):
            _fail(LP_ERR_BAD_PACKAGE, "plan header section id mismatch", header_section_ids={
                "tensor": int(header.tensor_section_id),
                "step": int(header.step_section_id),
                "buffer": int(header.buffer_section_id),
                "template": int(header.template_section_id),
                "reloc": int(header.reloc_section_id),
                "name": int(header.name_section_id),
                "constant": int(header.constant_section_id),
                "exec_plan": int(header.exec_plan_section_id),
            })
        count_checks = (
            ("tensor_count", header.tensor_count, len(tensors_seq)),
            ("step_count", header.step_count, len(steps_seq)),
            ("buffer_count", header.buffer_count, len(buffers_seq)),
            ("reloc_count", header.reloc_count, len(relocs_seq)),
            ("name_count", header.name_count, len(names_seq)),
        )
        for field_name, h_val, actual in count_checks:
            if int(h_val) != actual:
                _fail(
                    LP_ERR_BAD_PACKAGE,
                    f"plan header {field_name} ({h_val}) does not match decoded count ({actual})",
                    field=field_name,
                    header_value=int(h_val),
                    decoded_count=actual,
                )
        expected_template_count = len(templates_bytes) // LP_HW_TILE_DESC_BYTES
        if int(header.template_count) != expected_template_count:
            _fail(
                LP_ERR_BAD_PLAN,
                (
                    "plan header template_count does not match total 64-byte templates in "
                    "TEMPLATES section"
                ),
                header_value=int(header.template_count),
                actual=expected_template_count,
                templates_bytes=len(templates_bytes),
                template_bytes=LP_HW_TILE_DESC_BYTES,
            )
        if int(header.constant_bytes) != len(constants_bytes):
            _fail(
                LP_ERR_BAD_PACKAGE,
                "plan header constant_bytes does not match CONSTANTS section size",
                header_value=int(header.constant_bytes),
                actual=len(constants_bytes),
            )
        if int(header.num_io) > LP_MAX_IO:
            _fail(LP_ERR_BAD_PLAN, f"plan header num_io {header.num_io} exceeds LP_MAX_IO", num_io=int(header.num_io))
        if int(header.num_inputs) + int(header.num_outputs) > LP_MAX_IO:
            _fail(LP_ERR_BAD_PLAN, "plan header num_inputs+num_outputs exceeds LP_MAX_IO")
        if int(header.source_op_count) > LP_MAX_SOURCE_OPS + 1:
            _fail(LP_ERR_BAD_PLAN, "plan header source_op_count exceeds LP_MAX_SOURCE_OPS")
        if int(header.reserved) != 0:
            _fail(LP_ERR_BAD_PLAN, "plan header reserved must be zero")

    source_op_count = int(header.source_op_count) if header is not None else 0
    _validate_buffers(buffers_seq)
    _validate_names(names_seq, header)
    _validate_tensors(tensors_seq, buffers_seq, constants_bytes, names_seq, source_op_count)
    _validate_steps(
        steps_seq,
        buffers_seq,
        tensors_seq,
        constants_bytes,
        templates_bytes,
        names_seq,
        source_op_count,
    )
    for t_idx in range(len(templates_bytes) // LP_HW_TILE_DESC_BYTES):
        desc_off = t_idx * LP_HW_TILE_DESC_BYTES
        w15 = int.from_bytes(
            templates_bytes[
                desc_off + LP_HW_TILE_DESC_W15_OFFSET:
                desc_off + LP_HW_TILE_DESC_W15_OFFSET + 4
            ],
            "little",
        )
        opcode = (w15 >> LP_HW_TILE_DESC_OPCODE_SHIFT) & LP_HW_TILE_DESC_OPCODE_MASK
        if opcode > LP_HW_TILE_DESC_OP_NOP_FENCE:
            _fail(
                LP_ERR_BAD_PACKAGE,
                f"template {t_idx} has invalid opcode {opcode}",
                tile=t_idx,
                opcode=opcode,
                max_opcode=LP_HW_TILE_DESC_OP_NOP_FENCE,
            )
        if opcode == LP_HW_TILE_DESC_OP_SET_BASE:
            space_id = (
                w15 >> LP_HW_TILE_DESC_OP_SPACE_ID_SHIFT
            ) & LP_HW_TILE_DESC_OP_SPACE_ID_MASK
            if space_id > LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID:
                _fail(
                    LP_ERR_BAD_PACKAGE,
                    f"template {t_idx} OP_SET_BASE space_id {space_id} exceeds {LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID}",
                    tile=t_idx,
                    opcode=opcode,
                    space_id=space_id,
                    max_space_id=LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID,
                )
    validate_waits(steps_seq)
    validate_access_conflicts(steps_seq, buffers_seq)
    validate_relocations(
        relocs_seq,
        buffer_count=len(buffers_seq),
        templates_size=len(templates_bytes),
        steps=steps_seq,
        templates=templates_bytes,
    )
    for idx, step in enumerate(steps_seq):
        if step.tile_loop.active:
            _enforce_tile_loop_capability(
                step.tile_loop,
                allow_pipelined=allow_pipelined,
                abi_capabilities=abi_capabilities,
            )


# v6 Package Parser --------------------------------------------------------------------------------

_REQUIRED_SECTIONS = frozenset({
    LP_SECTION_ID_EXEC_PLAN,
    LP_SECTION_ID_TENSORS,
    LP_SECTION_ID_STEPS,
    LP_SECTION_ID_BUFFERS,
    LP_SECTION_ID_TEMPLATES,
    LP_SECTION_ID_RELOCS,
    LP_SECTION_ID_CONSTANTS,
})
_KNOWN_SECTIONS = frozenset(SECTION_IDS.values())


def _is_reserved_section_id(section_id: int) -> bool:
    return LP_SECTION_PLAN_DIRECTORY_MIN <= int(section_id) <= LP_SECTION_PLAN_DIRECTORY_MAX


def parse_v6_package(
    data: bytes | bytearray | memoryview,
    *,
    expected_hw_geometry: Any = None,
    hw_geometry: Any = None,
    feature_mask: int | None = None,
    available_features: int | None = None,
    validate: bool = True,
    allow_pipelined: bool = False,
    abi_capabilities: int = 0,
) -> ParsedPackage:
    """Parse and validate a v6 package; v4/v5/unknown ABI rejected with BAD_ABI.

    `allow_pipelined` / `abi_capabilities` only affect the post-schema ABI v3
    `tile_loop.pipe_depth > 0` capability gate (default rejects with
    `LP_ERR_UNSUPPORTED_OP`; schema violations remain `LP_ERR_BAD_PLAN`).
    """
    raw = bytes(data)
    if len(raw) < 8:
        _fail(
            LP_ERR_PKG_TRUNCATED,
            "package truncated before magic/ABI fields",
            size=len(raw),
        )
    magic, abi_version = struct.unpack_from("<II", raw, 0)
    if magic != LP_PKG_V6_MAGIC:
        _fail(
            LP_ERR_BAD_MAGIC,
            f"bad package magic 0x{magic:08X} (expected 0x{LP_PKG_V6_MAGIC:08X})",
            magic=magic,
            expected_magic=LP_PKG_V6_MAGIC,
        )
    if abi_version != LP_PKG_V6_ABI_VERSION:
        _fail(
            LP_ERR_BAD_ABI,
            f"unsupported package ABI version {abi_version}; v6 required",
            abi_version=abi_version,
            expected_abi_version=LP_PKG_V6_ABI_VERSION,
        )
    if len(raw) < LP_PKG_V6_HEADER_BYTES:
        _fail(LP_ERR_PKG_TRUNCATED, "package truncated before v6 header end", size=len(raw))
    header = PkgV6Header.unpack(raw[:LP_PKG_V6_HEADER_BYTES])
    if int(header.header_size) != LP_PKG_V6_HEADER_BYTES:
        _fail(
            LP_ERR_BAD_PACKAGE,
            f"invalid v6 header_size {header.header_size}",
            header_size=int(header.header_size),
        )
    if int(header.directory_offset) != LP_PKG_V6_DIRECTORY_OFFSET:
        _fail(
            LP_ERR_BAD_PACKAGE,
            f"invalid v6 directory_offset {header.directory_offset}",
            directory_offset=int(header.directory_offset),
        )
    if int(header.directory_entry_size) != LP_SECTION_ENTRY_BYTES:
        _fail(
            LP_ERR_BAD_PACKAGE,
            f"invalid v6 directory_entry_size {header.directory_entry_size}",
            directory_entry_size=int(header.directory_entry_size),
        )
    if int(header.flags) != 0:
        _fail(
            LP_ERR_BAD_PACKAGE,
            "v6 package header flags must be zero",
            flags=int(header.flags),
        )
    if any(int(v) != 0 for v in header.reserved):
        _fail(LP_ERR_BAD_PACKAGE, "v6 package header reserved fields must be zero")
    if int(header.hw_geometry.reserved) != 0:
        _fail(LP_ERR_BAD_PACKAGE, "hw_geometry reserved field must be zero")
    if int(header.section_count) > LP_MAX_SECTIONS:
        _fail(
            LP_ERR_BAD_PACKAGE,
            f"section_count {header.section_count} exceeds LP_MAX_SECTIONS",
            section_count=int(header.section_count),
        )
    if int(header.total_size) < LP_PKG_V6_HEADER_BYTES:
        _fail(LP_ERR_BAD_PACKAGE, "invalid total_size < header_size", total_size=int(header.total_size))
    if len(raw) < int(header.total_size):
        _fail(
            LP_ERR_PKG_TRUNCATED,
            f"package truncated: {len(raw)} bytes < total_size {header.total_size}",
            size=len(raw),
            total_size=int(header.total_size),
        )
    if len(raw) != int(header.total_size):
        _fail(
            LP_ERR_BAD_PACKAGE,
            f"package size {len(raw)} does not match header total_size {header.total_size}",
            size=len(raw),
            total_size=int(header.total_size),
        )

    dir_offset = int(header.directory_offset)
    entry_size = int(header.directory_entry_size)
    section_count = int(header.section_count)
    dir_end = dir_offset + section_count * entry_size
    if dir_end > int(header.total_size):
        _fail(
            LP_ERR_BOUNDS,
            f"section directory end {dir_end} exceeds package total_size {header.total_size}",
            directory_end=dir_end,
            total_size=int(header.total_size),
        )
    entries: list[SectionEntry] = []
    for idx in range(section_count):
        off = dir_offset + idx * entry_size
        entry = SectionEntry.unpack(raw[off:off + entry_size])
        if int(entry.reserved) != 0:
            _fail(LP_ERR_BAD_PACKAGE, "section entry reserved must be zero", index=idx)
        if int(entry.flags) & ~LP_SECTION_FLAGS_MASK:
            _fail(LP_ERR_BAD_PACKAGE, "section entry has unknown flag bits", index=idx, flags=int(entry.flags))
        align = int(entry.alignment)
        if align == 0 or (align & (align - 1)) != 0:
            _fail(
                LP_ERR_BAD_PACKAGE,
                f"section entry alignment {align} is not a positive power of two",
                index=idx,
            )
        if align > LP_PKG_ALIGNMENT:
            _fail(
                LP_ERR_BAD_PACKAGE,
                f"section entry alignment {align} exceeds package alignment {LP_PKG_ALIGNMENT}",
                index=idx,
            )
        sec_off = int(entry.offset)
        sec_size = int(entry.size)
        if sec_off < dir_end:
            _fail(
                LP_ERR_BOUNDS,
                f"section offset {sec_off} overlaps header/directory (< {dir_end})",
                index=idx,
                offset=sec_off,
                directory_end=dir_end,
            )
        if (sec_off % align) != 0:
            _fail(
                LP_ERR_BAD_PACKAGE,
                f"section offset {sec_off} is not aligned to {align}",
                index=idx,
                offset=sec_off,
                alignment=align,
            )
        if sec_off + sec_size > int(header.total_size):
            _fail(
                LP_ERR_BOUNDS,
                f"section [{sec_off},{sec_off + sec_size}) exceeds total_size {header.total_size}",
                index=idx,
                offset=sec_off,
                size=sec_size,
                total_size=int(header.total_size),
            )
        sec_id = int(entry.section_id)
        if sec_id not in _KNOWN_SECTIONS:
            reason = "plan_directory_reserved" if _is_reserved_section_id(sec_id) else "unknown_section"
            _fail(
                LP_ERR_BAD_PACKAGE,
                f"unsupported section_id {sec_id} ({reason})",
                index=idx,
                section_id=sec_id,
                reason=reason,
            )
        entries.append(entry)

    exec_plan_indices = [i for i, e in enumerate(entries) if int(e.section_id) == LP_SECTION_ID_EXEC_PLAN]
    if len(exec_plan_indices) != 1:
        _fail(
            LP_ERR_PLAN_COUNT,
            f"v6 package must contain exactly one EXEC_PLAN section, found {len(exec_plan_indices)}",
            exec_plan_count=len(exec_plan_indices),
        )

    seen_ids: dict[int, int] = {}
    for idx, entry in enumerate(entries):
        sid = int(entry.section_id)
        if sid in seen_ids:
            _fail(
                LP_ERR_BAD_PACKAGE,
                f"duplicate section_id {sid}",
                section_id=sid,
                first_index=seen_ids[sid],
                second_index=idx,
            )
        seen_ids[sid] = idx
    missing = sorted(_REQUIRED_SECTIONS - set(seen_ids))
    if missing:
        _fail(LP_ERR_BAD_PACKAGE, f"missing required v6 sections: {missing}", missing=missing)

    # Section overlap check (ignore zero-size payloads).
    nonempty = sorted(
        (int(e.offset), int(e.offset) + int(e.size), int(e.section_id))
        for e in entries if int(e.size) > 0
    )
    for pos in range(1, len(nonempty)):
        prev_off, prev_end, prev_id = nonempty[pos - 1]
        cur_off, cur_end, cur_id = nonempty[pos]
        if cur_off < prev_end:
            _fail(
                LP_ERR_BAD_PACKAGE,
                f"overlapping sections {prev_id} [{prev_off},{prev_end}) and {cur_id} [{cur_off},{cur_end})",
                section_a=prev_id,
                section_b=cur_id,
                interval_a=[prev_off, prev_end],
                interval_b=[cur_off, cur_end],
            )

    payload_region = raw[int(header.header_size):int(header.total_size)]
    if _crc32(payload_region) != int(header.payload_crc32):
        _fail(
            LP_ERR_CRC_MISMATCH,
            "v6 package payload CRC32 mismatch",
            expected=int(header.payload_crc32),
            actual=_crc32(payload_region),
        )

    section_payloads: dict[int, bytes] = {}
    for entry in entries:
        off = int(entry.offset)
        size = int(entry.size)
        payload = raw[off:off + size]
        if _crc32(payload) != int(entry.crc32):
            _fail(
                LP_ERR_CRC_MISMATCH,
                f"section {int(entry.section_id)} CRC32 mismatch",
                section_id=int(entry.section_id),
                expected=int(entry.crc32),
                actual=_crc32(payload),
            )
        if _fnv1a64(payload) != int(entry.hash):
            _fail(
                LP_ERR_BAD_PACKAGE,
                f"section {int(entry.section_id)} FNV-1a64 hash mismatch",
                section_id=int(entry.section_id),
                expected=int(entry.hash),
                actual=_fnv1a64(payload),
            )
        section_payloads[int(entry.section_id)] = payload

    # Validate internal hardware geometry hash.
    geom = header.hw_geometry
    if int(geom.hash) != geom.compute_hash():
        _fail(
            LP_ERR_BAD_PACKAGE,
            f"hw_geometry hash mismatch: stored 0x{int(geom.hash):016X} computed 0x{geom.compute_hash():016X}",
            stored_hash=int(geom.hash),
            computed_hash=geom.compute_hash(),
        )

    exec_payload = section_payloads[LP_SECTION_ID_EXEC_PLAN]
    if len(exec_payload) != LP_PLAN_HEADER_BYTES:
        _fail(
            LP_ERR_BAD_PACKAGE,
            f"EXEC_PLAN payload must be {LP_PLAN_HEADER_BYTES} bytes, got {len(exec_payload)}",
            size=len(exec_payload),
        )
    plan_header = PlanHeader.unpack(exec_payload)
    if int(plan_header.schema_version) != LP_PLAN_SCHEMA_VERSION:
        _fail(
            LP_ERR_BAD_PLAN,
            f"unsupported plan schema_version {plan_header.schema_version}",
            schema_version=int(plan_header.schema_version),
        )

    counts_to_check = (
        ("tensor_count", plan_header.tensor_count, LP_MAX_TENSORS),
        ("step_count", plan_header.step_count, LP_MAX_STEPS),
        ("buffer_count", plan_header.buffer_count, LP_MAX_BUFFERS),
        ("template_count", plan_header.template_count, LP_MAX_TEMPLATES),
        ("reloc_count", plan_header.reloc_count, LP_MAX_RELOCS),
        ("name_count", plan_header.name_count, LP_MAX_NAME_COUNT),
        ("waits_count", plan_header.waits_count, LP_MAX_STEPS * LP_MAX_WAITS_PER_STEP),
        (
            "access_count",
            plan_header.access_count,
            LP_MAX_STEPS * (LP_MAX_ACCESS_PER_STEP + LP_MAX_TILE_STAGES * LP_MAX_STAGE_ACCESS),
        ),
        ("stage_count", plan_header.stage_count, LP_MAX_STEPS * LP_MAX_TILE_STAGES),
    )
    for field_name, value, maximum in counts_to_check:
        if int(value) > int(maximum):
            _fail(
                LP_ERR_BAD_PACKAGE,
                f"plan header {field_name} {value} exceeds limit {maximum}",
                field=field_name,
                value=int(value),
                limit=int(maximum),
            )

    templates_bytes = section_payloads.get(LP_SECTION_ID_TEMPLATES, b"")
    constants_bytes = section_payloads.get(LP_SECTION_ID_CONSTANTS, b"")
    if len(templates_bytes) > LP_MAX_TEMPLATES_BYTES:
        _fail(LP_ERR_BAD_PACKAGE, "TEMPLATES section exceeds LP_MAX_TEMPLATES_BYTES")
    if len(constants_bytes) > LP_MAX_CONSTANTS_BYTES:
        _fail(LP_ERR_BAD_PACKAGE, "CONSTANTS section exceeds LP_MAX_CONSTANTS_BYTES")

    tensors = unpack_tensors_section(
        section_payloads[LP_SECTION_ID_TENSORS],
        int(plan_header.tensor_count),
    )
    buffers = unpack_buffers_section(
        section_payloads[LP_SECTION_ID_BUFFERS],
        int(plan_header.buffer_count),
    )
    relocs = unpack_relocs_section(
        section_payloads[LP_SECTION_ID_RELOCS],
        int(plan_header.reloc_count),
    )
    steps = unpack_steps_section(
        section_payloads[LP_SECTION_ID_STEPS],
        int(plan_header.step_count),
        int(plan_header.waits_count),
        int(plan_header.access_count),
        int(plan_header.stage_count),
    )
    names_payload = section_payloads.get(LP_SECTION_ID_NAMES, b"")
    if len(names_payload) > LP_MAX_NAMES_BYTES:
        _fail(LP_ERR_BAD_PACKAGE, "NAMES section exceeds LP_MAX_NAMES_BYTES")
    names = unpack_names(names_payload, int(plan_header.name_count))

    parsed = ParsedPackage(
        header=header,
        section_entries=tuple(entries),
        sections=MappingProxyType(dict(section_payloads)),
        plan_header=plan_header,
        tensors=tensors,
        steps=steps,
        buffers=buffers,
        relocs=relocs,
        names=names,
        templates=bytes(templates_bytes),
        constants=bytes(constants_bytes),
    )
    if validate:
        validate_plan(
            parsed,
            allow_pipelined=allow_pipelined,
            abi_capabilities=abi_capabilities,
        )
    expected_geom = expected_hw_geometry if expected_hw_geometry is not None else hw_geometry
    if expected_geom is not None:
        validate_hw_geometry(parsed, expected_geom)
    avail_feat = feature_mask if feature_mask is not None else available_features
    if avail_feat is not None:
        validate_required_features(parsed, avail_feat)
    return parsed


__all__ = [
    "PKG_V6_MAGIC",
    "PKG_V6_ABI_VERSION",
    "PKG_V6_HEADER_BYTES",
    "PKG_V6_DIRECTORY_OFFSET",
    "SECTION_ENTRY_BYTES",
    "PKG_ALIGNMENT",
    "PLAN_SCHEMA_VERSION",
    "SECTION_ID_EXEC_PLAN",
    "SECTION_ID_TENSORS",
    "SECTION_ID_STEPS",
    "SECTION_ID_BUFFERS",
    "SECTION_ID_TEMPLATES",
    "SECTION_ID_RELOCS",
    "SECTION_ID_NAMES",
    "SECTION_ID_CONSTANTS",
    "SECTION_EXEC_PLAN",
    "SECTION_TENSORS",
    "SECTION_STEPS",
    "SECTION_BUFFERS",
    "SECTION_TEMPLATES",
    "SECTION_RELOCS",
    "SECTION_NAMES",
    "SECTION_CONSTANTS",
    "SECTION_IDS",
    "SECTION_NAMES",
    "ERROR_CODES",
    "TENSOR_REF_NONE",
    "GEMM_TENSOR_REF_NONE",
    "NAME_REF_NONE",
    "SOURCE_OP_INDEX_NONE",
    "STEP_FLAG_EXPLICIT_DEPS",
    "STEP_FLAGS_MASK",
    "STEP_FLAGS_RESERVED_MASK",
    "ACCESS_FLAG_COPY_INDEX_SHIFT",
    "ACCESS_FLAG_COPY_INDEX_MASK",
    "ACCESS_FLAGS_MASK",
    "ACCESS_FLAGS_RESERVED_MASK",
    "PLAN_CAP_PIPELINED_TILE_LOOP",
    "LayoutKind",
    "StepKind",
    "EngineId",
    "AccessMode",
    "QuantMode",
    "RelocWidth",
    "RelocKind",
    "PayloadKind",
    "BufferOwner",
    "PlanValidationError",
    "QuantDesc",
    "MemorySpan",
    "TensorDesc",
    "Access",
    "TileStage",
    "TileLoop",
    "Step",
    "BufferSlot",
    "Reloc",
    "HwGeometry",
    "PlanHeader",
    "SectionEntry",
    "PkgV6Header",
    "ComputePayload",
    "Plan",
    "ParsedPackage",
    "SectionSpec",
    "make_hw_geometry",
    "hw_geometry_from_hw_config",
    "pack_quant_desc",
    "unpack_quant_desc",
    "pack_memory_span",
    "unpack_memory_span",
    "pack_tensor_desc",
    "unpack_tensor_desc",
    "pack_access",
    "unpack_access",
    "pack_hw_geometry",
    "unpack_hw_geometry",
    "pack_buffer_slot",
    "unpack_buffer_slot",
    "pack_reloc",
    "unpack_reloc",
    "pack_plan_header",
    "unpack_plan_header",
    "pack_section_entry",
    "unpack_section_entry",
    "pack_pkg_v6_header",
    "unpack_pkg_v6_header",
    "pack_compute_payload",
    "unpack_compute_payload",
    "pack_names",
    "unpack_names",
    "pack_tensors_section",
    "unpack_tensors_section",
    "pack_buffers_section",
    "unpack_buffers_section",
    "pack_relocs_section",
    "unpack_relocs_section",
    "pack_steps_section",
    "unpack_steps_section",
    "pack_step",
    "unpack_step",
    "pack_step_wire",
    "unpack_step_wire",
    "pack_tile_loop",
    "unpack_tile_loop_wire",
    "pack_tile_loop_wire",
    "pack_tile_stage",
    "unpack_tile_stage_wire",
    "pack_tile_stage_wire",
    "build_v6_package",
    "serialize_v6_package",
    "validate_hw_geometry",
    "validate_required_features",
    "validate_waits",
    "step_has_explicit_deps",
    "effective_step_dependencies",
    "compute_effective_dependencies",
    "effective_dependency_closure",
    "validate_access_conflicts",
    "derive_waits_from_access",
    "validate_tile_loop",
    "validate_relocations",
    "validate_relocs",
    "validate_reloc_table",
    "apply_relocations",
    "validate_plan",
    "parse_v6_package",
]

# Include generated LP_* / LITENPU_* contract constants and error codes in star imports.
__all__ += sorted(
    name for name in globals()
    if (name.startswith("LP_") or name.startswith("LITENPU_"))
    and name not in __all__
)
