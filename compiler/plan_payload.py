#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Canonical v6 LCP2 constants, OpRecord, IO record, and tile template helpers.

This module defines the deterministic little-endian binary records stored inside the
v6 ``CONSTANTS`` section and the address-free 64-byte tile descriptor templates stored
inside the ``TEMPLATES`` section:

* ``CONSTANTS`` LCP2 layout (version 2; legacy R1 LCP1/v1 is rejected cleanly)::

      [0, 64)                       ConstantsHeaderLCP2 (64 bytes, magic "LCP2")
      [weights_offset, +size)       hardware-lowered packed layer weight blobs
      [epilogue_offset, +size)      hardware-lowered epilogue/LUT blobs
      [params_offset, +size)        per plain-GEMM step 64B-aligned block =
                                    32B ComputePayload + 128B GemmParams (+32B zero pad)
      [aux_offset, +size)           float32 activation/weight scales, int8 weight zps,
                                    canonical row-major GEMM weights + EpilogueRecords
      [op_records_offset, +size)    record_count (= step count) x 128B OpRecord ("LOP1")
      [io_records_offset, +size)    one 64B V6IoRecord per plan IO binding

  All regions are 64-byte aligned, non-overlapping, and bounded by ``total_size``.

* ``GemmParams`` (128 bytes): frozen per-step GEMM geometry (logical + padded M/N/K,
  tile partition counts, tile dimensions, dtypes, zero points, clamp bounds, activation
  mode, and absolute ``CONSTANTS`` offsets for canonical weights/epilogue/scale/zp data).
  Runtime code executes the frozen parameters mechanically and never derives tile counts,
  tails, or strides from model geometry.

* ``EpilogueRecord`` (12 bytes): per-output-channel requantization record
  ``(effective_bias:int32, mult:int32, rshift:uint8, w_zp:int8, flags:uint8, reserved:uint8)``.

* ``OpRecord`` (128 bytes, magic "LOP1", version 1): clean v6 per-step frozen operator
  semantics for oracle/mockplan/CPU fallback.  Slots are buffer-slot indices
  (``0..6``; slot 6 is the optional DDR arena sibling emitted when slot 4 carries the
  single ONCHIP arena slot); ``input2_slot`` is ``OP_RECORD_SLOT_NONE`` (0xFFFF) when
  absent; weight and epilogue slots refer to the canonical slot 1 / slot 2 copies;
  ``reserved_slot`` is 0.

* ``V6IoRecord`` (64 bytes): clean v6 IO binding record (no v5 package trailer).

* ``TileTemplate`` (64 bytes): address-free wrapper around the real hardware
  ``litenpu_hw_tile_desc_t`` (``litenpu.common.HWTileDesc``, 16 x little-endian
  ``uint32_t`` words). One template is emitted per output tile of a ``COMPUTE_HW``
  step. Address operand fields (``in_base`` @ 4, ``weight_base`` @ 8, ``epi_base`` @ 12,
  ``out_base`` @ 16) are zero placeholders in the package and are patched via 32-bit
  ``lp_reloc_t`` entries (``BASE_PLUS_OFFSET`` kind, width 32) against the selected
  ``AddrSpaceID`` ``BASE_REG`` binding. No custom magic or 64-bit pointer words exist.

All structs are fixed-width little-endian with explicit field order and no implicit
packing. This module depends only on stdlib + ``litenpu.common`` (the shared hardware
descriptor/space/opcode contract); no compiler emulator or runtime code is imported
here, so these helpers are usable by mock plan runtimes and tests.

Buffer-role -> ``AddrSpaceID`` mapping for R1 GEMM plans
-------------------------------------------------------
The R1 plan exposes deterministic per-slot logical space bindings so a runtime can
load ``BASE_REG[space_id]`` (or patch 32-bit offsets relative to a pre-bound space
window) without deriving descriptor semantics:

* slot 0 ``input``    -> ``AddrSpaceID.INPUT``  (3)
* slot 1 ``weights``  -> ``AddrSpaceID.WEIGHTS`` (1)
* slot 2 ``epilogue`` -> ``AddrSpaceID.LUT``    (6) (matches existing runner binding
  ``epilogue_bo -> SPACE_LUT``; epilogue tables are auxiliary parameter tables)
* slot 3 ``params``   -> ``AddrSpaceID.AUX_KV`` (5) (auxiliary frozen constant table;
  not referenced directly by R1 ``TILE`` operand fields, exposed for binding metadata)
* slot 4 ``arena``    -> ``AddrSpaceID.ARENA``  (2)
* slot 5 ``output``   -> ``AddrSpaceID.OUTPUT`` (4)
* slot 6 ``arena_ddr`` -> ``AddrSpaceID.ARENA`` (2, optional DDR sibling when slot 4 is ONCHIP)

Unused ``in2_space``/``lut_space`` fields in R1 ``TILE`` descriptors are
``AddrSpaceID.RAW`` (0), matching the existing v5 GEMM descriptor builders.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence
import struct

from litenpu.common import (
    AddrSpaceID,
    DType,
    DescOpcode,
    HWTileDesc,
    OpType,
    dtype_element_bytes,
)
from litenpu.compiler import _hw_desc_contract_gen as hwd
from litenpu.compiler import _plan_contract_gen as plan_gen

# Constants Section Layout -------------------------------------------------------------------------

# Phase 4 v6 CONSTANTS directory (`LCP2`, version 2, 64 bytes, 16 x u32).  The
# legacy R1 `LCP1`/version-1 header is intentionally no longer accepted.
CONSTANTS_MAGIC = plan_gen.LP_CONSTANTS_MAGIC  # b"LCP2" in little-endian byte order.
CONSTANTS_VERSION = plan_gen.LP_CONSTANTS_VERSION
CONSTANTS_HEADER_BYTES = plan_gen.LP_CONSTANTS_HEADER_BYTES
CONSTANTS_HEADER_FMT = plan_gen.LP_CONSTANTS_HEADER_FMT

CONSTANTS_HEADER_FIELDS: tuple[str, ...] = plan_gen.LP_CONSTANTS_HEADER_FIELDS
CONSTANTS_HEADER_OFFSETS: Mapping[str, int] = plan_gen.LP_CONSTANTS_HEADER_OFFSETS
CONSTANTS_REGION_NAMES: tuple[str, ...] = plan_gen.LP_CONSTANTS_REGION_NAMES
CONSTANTS_ALIGNMENT_BYTES = plan_gen.LP_CONSTANTS_ALIGNMENT

# OpRecord Constants (128 bytes, magic "LOP1", version 1) -----------------------------------------

OP_RECORD_MAGIC = plan_gen.LP_OP_RECORD_MAGIC  # b"LOP1" in little-endian byte order.
OP_RECORD_VERSION = plan_gen.LP_OP_RECORD_VERSION
OP_RECORD_BYTES = plan_gen.LP_OP_RECORD_BYTES
OP_RECORD_USED_BYTES = plan_gen.LP_OP_RECORD_USED_BYTES
OP_RECORD_TAIL_BYTES = plan_gen.LP_OP_RECORD_TAIL_BYTES
OP_RECORD_SLOT_NONE = plan_gen.LP_OP_RECORD_SLOT_NONE
OP_RECORD_SLOT_MAX = plan_gen.LP_OP_RECORD_SLOT_MAX

OP_RECORD_FIELDS: tuple[str, ...] = plan_gen.LP_OP_RECORD_FIELDS
OP_RECORD_OFFSETS: Mapping[str, int] = plan_gen.LP_OP_RECORD_OFFSETS
OP_RECORD_FMT = plan_gen.LP_OP_RECORD_FMT
assert struct.calcsize(OP_RECORD_FMT) == OP_RECORD_BYTES

# V6 IO Binding Record (64 bytes, stored in the LCP2 io_records region) ---------------------------

V6_IO_RECORD_BYTES = plan_gen.LP_V6_IO_RECORD_BYTES
V6_IO_RECORD_FMT = plan_gen.LP_V6_IO_RECORD_FMT
V6_IO_RECORD_NAME_BYTES = plan_gen.LP_V6_IO_RECORD_NAME_BYTES
V6_IO_RECORD_FIELDS: tuple[str, ...] = plan_gen.LP_V6_IO_RECORD_FIELDS
V6_IO_RECORD_OFFSETS: Mapping[str, int] = plan_gen.LP_V6_IO_RECORD_OFFSETS
assert struct.calcsize(V6_IO_RECORD_FMT) == V6_IO_RECORD_BYTES

# Compute Payload Constants ------------------------------------------------------------------------

# `lp_compute_payload_t` is packed by `compiler.plan_schema.ComputePayload` (32 bytes).
PAYLOAD_OP_KIND_GEMM = plan_gen.LP_PAYLOAD_OP_KIND_GEMM  # Matches `OpType.GEMM` numeric code.
PAYLOAD_FLAG_PER_CHANNEL = plan_gen.LP_PAYLOAD_FLAG_PER_CHANNEL
PAYLOAD_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS = plan_gen.LP_PAYLOAD_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS
PAYLOAD_ACT_TYPE_SHIFT = plan_gen.LP_PAYLOAD_ACT_TYPE_SHIFT
PAYLOAD_ACT_TYPE_MASK = plan_gen.LP_PAYLOAD_ACT_TYPE_MASK


def make_gemm_payload_flags(
    *,
    per_channel: bool = True,
    canonical_weights: bool = True,
    act_type: int = 0,
) -> int:
    """Pack the documented 16-bit ``ComputePayload.flags`` word for a GEMM step."""
    act = int(act_type)
    if act < 0 or act > PAYLOAD_ACT_TYPE_MASK:
        raise ValueError(f"act_type {act} does not fit in 8 bits.")
    flags = 0
    if per_channel:
        flags |= PAYLOAD_FLAG_PER_CHANNEL
    if canonical_weights:
        flags |= PAYLOAD_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS
    flags |= (act & PAYLOAD_ACT_TYPE_MASK) << PAYLOAD_ACT_TYPE_SHIFT
    return flags


def decode_gemm_payload_flags(flags: int) -> dict[str, Any]:
    """Decode ``ComputePayload.flags`` into per-channel/weight-layout/act fields."""
    raw = int(flags) & 0xFFFF
    return {
        "per_channel": bool(raw & PAYLOAD_FLAG_PER_CHANNEL),
        "canonical_weights": bool(raw & PAYLOAD_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS),
        "act_type": (raw >> PAYLOAD_ACT_TYPE_SHIFT) & PAYLOAD_ACT_TYPE_MASK,
    }


# GemmParams (128 bytes) ---------------------------------------------------------------------------

GEMM_PARAMS_VERSION = plan_gen.LP_GEMM_PARAMS_VERSION
GEMM_PARAMS_FLAG_PER_CHANNEL = plan_gen.LP_GEMM_PARAMS_FLAG_PER_CHANNEL
GEMM_PARAMS_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS = plan_gen.LP_GEMM_PARAMS_FLAG_CANONICAL_ROW_MAJOR
GEMM_PARAMS_FLAG_ASYM_WEIGHT_ZP = plan_gen.LP_GEMM_PARAMS_FLAG_ASYM_WEIGHT_ZP
GEMM_PARAMS_FLAG_TAIL_FROZEN = plan_gen.LP_GEMM_PARAMS_FLAG_TAIL_FROZEN

_GEMM_PARAMS_FIELDS: tuple[str, ...] = plan_gen.LP_GEMM_PARAMS_FIELDS
GEMM_PARAMS_FMT = plan_gen.LP_GEMM_PARAMS_FMT
GEMM_PARAMS_BYTES = plan_gen.LP_GEMM_PARAMS_BYTES
GEMM_PARAMS_OFFSETS: Mapping[str, int] = plan_gen.LP_GEMM_PARAMS_OFFSETS
assert struct.calcsize(GEMM_PARAMS_FMT) == GEMM_PARAMS_BYTES


@dataclass(frozen=True)
class GemmParams:
    """128-byte frozen per-step GEMM parameters record (little-endian wire layout)."""

    version: int = GEMM_PARAMS_VERSION
    m: int = 0
    n: int = 0
    k: int = 0
    m_padded: int = 0
    n_padded: int = 0
    k_padded: int = 0
    m_tiles: int = 0
    n_tiles: int = 0
    k_tiles: int = 0
    tile_count: int = 0
    tile_m: int = 0
    tile_n: int = 0
    tile_k: int = 0
    simd_k: int = 0
    flags: int = 0
    reserved_u16: int = 0
    in_dtype: int = 0
    w_dtype: int = 0
    out_dtype: int = 0
    act_type: int = 0
    reserved_u8_0: int = 0
    reserved_u8_1: int = 0
    reserved_u8_2: int = 0
    reserved_u8_3: int = 0
    in_zp: int = 0
    out_zp: int = 0
    clamp_min: int = 0
    clamp_max: int = 0
    weight_offset: int = 0
    weight_bytes: int = 0
    weight_row_stride_bytes: int = 0
    epilogue_offset: int = 0
    epilogue_count: int = 0
    epilogue_record_bytes: int = plan_gen.LP_EPILOGUE_RECORD_BYTES
    weight_scale_ref: int = 0
    weight_scale_count: int = 0
    weight_zp_ref: int = 0
    weight_zp_count: int = 0
    in_scale_ref: int = 0
    out_scale_ref: int = 0

    def pack(self) -> bytes:
        values = [getattr(self, name) for name in _GEMM_PARAMS_FIELDS]
        return struct.pack(GEMM_PARAMS_FMT, *values)

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "GemmParams":
        raw = bytes(data)
        if len(raw) != GEMM_PARAMS_BYTES:
            raise ValueError(
                f"GemmParams must be exactly {GEMM_PARAMS_BYTES} bytes, got {len(raw)}."
            )
        vals = struct.unpack(GEMM_PARAMS_FMT, raw)
        return cls(**dict(zip(_GEMM_PARAMS_FIELDS, vals)))

    def to_dict(self) -> dict[str, Any]:
        return {f: getattr(self, f) for f in self._field_names()}

    @staticmethod
    def _field_names() -> tuple[str, ...]:
        return tuple(_GEMM_PARAMS_FIELDS)


def pack_gemm_params(params: GemmParams | Mapping[str, Any]) -> bytes:
    """Pack a ``GemmParams`` record into its deterministic 128-byte representation."""
    rec = params if isinstance(params, GemmParams) else GemmParams(**dict(params))
    return rec.pack()


def unpack_gemm_params(data: bytes | bytearray | memoryview) -> GemmParams:
    """Unpack one 128-byte ``GemmParams`` record."""
    return GemmParams.unpack(data)


# Epilogue Records (12 bytes) ----------------------------------------------------------------------

EPILOGUE_RECORD_BYTES = plan_gen.LP_EPILOGUE_RECORD_BYTES
EPILOGUE_RECORD_FMT = plan_gen.LP_EPILOGUE_RECORD_FMT


@dataclass(frozen=True)
class EpilogueRecord:
    """Per-output-channel requantization record (effective bias/mult/shift/weight zp)."""

    effective_bias: int = 0
    mult: int = 0
    rshift: int = 0
    w_zp: int = 0
    flags: int = 0
    reserved: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            EPILOGUE_RECORD_FMT,
            int(self.effective_bias),
            int(self.mult),
            int(self.rshift) & 0xFF,
            int(self.w_zp),
            int(self.flags) & 0xFF,
            int(self.reserved) & 0xFF,
        )

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "EpilogueRecord":
        raw = bytes(data)
        if len(raw) != EPILOGUE_RECORD_BYTES:
            raise ValueError(
                f"EpilogueRecord must be exactly {EPILOGUE_RECORD_BYTES} bytes, got {len(raw)}."
            )
        eff_bias, mult, rshift, w_zp, flags, reserved = struct.unpack(EPILOGUE_RECORD_FMT, raw)
        return cls(
            effective_bias=int(eff_bias),
            mult=int(mult),
            rshift=int(rshift),
            w_zp=int(w_zp),
            flags=int(flags),
            reserved=int(reserved),
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "effective_bias": int(self.effective_bias),
            "mult": int(self.mult),
            "rshift": int(self.rshift),
            "w_zp": int(self.w_zp),
            "flags": int(self.flags),
            "reserved": int(self.reserved),
        }


def pack_epilogue_records(records: Iterable[EpilogueRecord]) -> bytes:
    """Pack a sequence of ``EpilogueRecord`` entries contiguously (12 bytes each)."""
    out = bytearray()
    for rec in records:
        if not isinstance(rec, EpilogueRecord):
            rec = EpilogueRecord(**dict(rec))
        out += rec.pack()
    return bytes(out)


def unpack_epilogue_records(
    data: bytes | bytearray | memoryview,
    count: int | None = None,
) -> tuple[EpilogueRecord, ...]:
    """Unpack ``count`` epilogue records (or all complete records when ``count`` is None)."""
    raw = bytes(data)
    if count is None:
        if len(raw) % EPILOGUE_RECORD_BYTES != 0:
            raise ValueError(
                f"Epilogue bytes length {len(raw)} is not a multiple of {EPILOGUE_RECORD_BYTES}."
            )
        n = len(raw) // EPILOGUE_RECORD_BYTES
    else:
        n = int(count)
        if len(raw) != n * EPILOGUE_RECORD_BYTES:
            raise ValueError(
                f"Epilogue bytes length {len(raw)} != {n} * {EPILOGUE_RECORD_BYTES}."
            )
    return tuple(
        EpilogueRecord.unpack(raw[i * EPILOGUE_RECORD_BYTES:(i + 1) * EPILOGUE_RECORD_BYTES])
        for i in range(n)
    )


# Small Range / Byte Helpers -----------------------------------------------------------------------

def _require_u(value: Any, name: str, bits: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    maximum = (1 << bits) - 1
    if value < 0 or value > maximum:
        raise ValueError(f"{name}={value} does not fit in u{bits}.")
    return int(value)


def _require_i(value: Any, name: str, bits: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    if value < lo or value > hi:
        raise ValueError(f"{name}={value} does not fit in i{bits}.")
    return int(value)


def _norm_i8(value: Any) -> int:
    v = int(value)
    if -128 <= v <= 127:
        return v
    if 128 <= v <= 255:
        return v - 256
    raise ValueError(f"int8 field value {value!r} out of representable byte range.")


def _align64(value: int) -> int:
    value = int(value)
    if value < 0:
        raise ValueError(f"Alignment value must be non-negative, got {value}.")
    return (value + CONSTANTS_ALIGNMENT_BYTES - 1) // CONSTANTS_ALIGNMENT_BYTES * CONSTANTS_ALIGNMENT_BYTES


def _pad_region_64(data: bytes) -> bytes:
    raw = bytes(data)
    pad = _align64(len(raw)) - len(raw)
    return raw + (b"\x00" * pad)


def _truncate_io_name(name: Any, max_bytes: int = V6_IO_RECORD_NAME_BYTES) -> bytes:
    raw_name = "" if name is None else str(name)
    if "\x00" in raw_name:
        raise ValueError(f"IO binding name contains NUL byte: {raw_name!r}.")
    raw = raw_name.encode("utf-8")
    if len(raw) > max_bytes:
        raw = raw[:max_bytes].decode("utf-8", errors="ignore").encode("utf-8")
    return raw


# OpRecord (128 bytes, magic "LOP1", version 1) ----------------------------------------------------

@dataclass(frozen=True)
class OpRecord:
    """Fixed 128-byte v6 per-step frozen operator semantics record (``LOP1``)."""

    STRUCT_FMT = OP_RECORD_FMT
    SIZE_BYTES = OP_RECORD_BYTES
    FIELDS = OP_RECORD_FIELDS

    magic: int = OP_RECORD_MAGIC
    version: int = OP_RECORD_VERSION
    op_type: int = int(OpType.NOP)
    act_type: int = 0
    in_dtype: int = 0
    w_dtype: int = 0
    out_dtype: int = 0
    layer_flags: int = 0
    reserved_u16: int = 0
    in_h: int = 0
    in_w: int = 0
    in_c: int = 0
    out_h: int = 0
    out_w: int = 0
    out_c: int = 0
    m_padded: int = 0
    n_padded: int = 0
    k_padded: int = 0
    kernel_packed: int = 0
    input_slot: int = 0
    input2_slot: int = OP_RECORD_SLOT_NONE
    output_slot: int = 0
    weight_slot: int = 0
    epilogue_slot: int = 0
    reserved_slot: int = 0
    in_arena_off: int = 0
    in2_arena_off: int = 0
    out_arena_off: int = 0
    weight_pkg_off: int = 0
    epilogue_pkg_off: int = 0
    pads_packed: int = 0
    clamp_min: int = 0
    clamp_max: int = 0
    in_zp: int = 0
    out_zp: int = 0
    param0: int = 0
    param1: int = 0
    param2: int = 0
    param3: int = 0
    param4: int = 0
    param5: int = 0

    def __post_init__(self) -> None:
        # `in_zp`/`out_zp` are wire i8 fields; normalize raw uint8 byte values to their
        # signed two's-complement representation so in-memory and unpacked records agree.
        object.__setattr__(self, "in_zp", _norm_i8(self.in_zp))
        object.__setattr__(self, "out_zp", _norm_i8(self.out_zp))

    def pack(self) -> bytes:
        values = (
            _require_u(self.magic, "magic", 32),
            _require_u(self.version, "version", 16),
            _require_u(self.op_type, "op_type", 8),
            _require_u(self.act_type, "act_type", 8),
            _require_u(self.in_dtype, "in_dtype", 8),
            _require_u(self.w_dtype, "w_dtype", 8),
            _require_u(self.out_dtype, "out_dtype", 16),
            _require_u(self.layer_flags, "layer_flags", 16),
            _require_u(self.reserved_u16, "reserved_u16", 16),
            _require_u(self.in_h, "in_h", 16),
            _require_u(self.in_w, "in_w", 16),
            _require_u(self.in_c, "in_c", 16),
            _require_u(self.out_h, "out_h", 16),
            _require_u(self.out_w, "out_w", 16),
            _require_u(self.out_c, "out_c", 16),
            _require_u(self.m_padded, "m_padded", 16),
            _require_u(self.n_padded, "n_padded", 16),
            _require_u(self.k_padded, "k_padded", 16),
            _require_u(self.kernel_packed, "kernel_packed", 16),
            _require_u(self.input_slot, "input_slot", 16),
            _require_u(self.input2_slot, "input2_slot", 16),
            _require_u(self.output_slot, "output_slot", 16),
            _require_u(self.weight_slot, "weight_slot", 16),
            _require_u(self.epilogue_slot, "epilogue_slot", 16),
            _require_u(self.reserved_slot, "reserved_slot", 16),
            _require_u(self.in_arena_off, "in_arena_off", 32),
            _require_u(self.in2_arena_off, "in2_arena_off", 32),
            _require_u(self.out_arena_off, "out_arena_off", 32),
            _require_u(self.weight_pkg_off, "weight_pkg_off", 32),
            _require_u(self.epilogue_pkg_off, "epilogue_pkg_off", 32),
            _require_u(self.pads_packed, "pads_packed", 32),
            _require_i(self.clamp_min, "clamp_min", 16),
            _require_i(self.clamp_max, "clamp_max", 16),
            _norm_i8(self.in_zp),
            _norm_i8(self.out_zp),
            _require_u(self.param0, "param0", 8),
            _require_u(self.param1, "param1", 8),
            _require_u(self.param2, "param2", 8),
            _require_u(self.param3, "param3", 8),
            _require_u(self.param4, "param4", 8),
            _require_u(self.param5, "param5", 8),
        )
        raw = struct.pack(OP_RECORD_FMT, *values)
        assert len(raw) == OP_RECORD_BYTES
        return raw

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "OpRecord":
        raw = bytes(data)
        if len(raw) != OP_RECORD_BYTES:
            raise ValueError(
                f"OpRecord must be exactly {OP_RECORD_BYTES} bytes, got {len(raw)}."
            )
        vals = struct.unpack(OP_RECORD_FMT, raw)
        magic = int(vals[0])
        version = int(vals[1])
        if magic != OP_RECORD_MAGIC:
            raise ValueError(
                f"Bad OpRecord magic 0x{magic:08X} (expected 0x{OP_RECORD_MAGIC:08X})."
            )
        if version != OP_RECORD_VERSION:
            raise ValueError(
                f"Unsupported OpRecord version {version} (expected {OP_RECORD_VERSION})."
            )
        if raw[OP_RECORD_USED_BYTES:] != b"\x00" * OP_RECORD_TAIL_BYTES:
            raise ValueError("OpRecord reserved tail bytes must be zero.")
        return cls(**dict(zip(OP_RECORD_FIELDS, vals)))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OpRecord":
        unknown = set(data) - set(OP_RECORD_FIELDS)
        if unknown:
            raise ValueError(f"Unknown OpRecord fields: {sorted(unknown)}.")
        return cls(**dict(data))

    @classmethod
    def nop(cls) -> "OpRecord":
        """Return a clean NOP OpRecord (used for optional sync / non-compute steps)."""
        return cls(op_type=int(OpType.NOP), clamp_min=-128, clamp_max=127)

    @classmethod
    def from_layer_desc(
        cls,
        desc: Any,
        *,
        input_slot: int = 0,
        input2_slot: int = OP_RECORD_SLOT_NONE,
        output_slot: int = 0,
        weight_slot: int = 0,
        epilogue_slot: int = 0,
        reserved_slot: int = 0,
    ) -> "OpRecord":
        """Construct an OpRecord from an internal lowering ``LayerDesc`` + operand slots."""
        return cls(
            magic=OP_RECORD_MAGIC,
            version=OP_RECORD_VERSION,
            op_type=int(desc.op_type),
            act_type=int(desc.act_type),
            in_dtype=int(desc.in_dtype),
            w_dtype=int(desc.w_dtype),
            out_dtype=int(desc.out_dtype),
            layer_flags=int(desc.flags),
            reserved_u16=0,
            in_h=int(desc.in_h),
            in_w=int(desc.in_w),
            in_c=int(desc.in_c),
            out_h=int(desc.out_h),
            out_w=int(desc.out_w),
            out_c=int(desc.out_c),
            m_padded=int(desc.m_padded),
            n_padded=int(desc.n_padded),
            k_padded=int(desc.k_padded),
            kernel_packed=int(desc.kernel_packed),
            input_slot=int(input_slot),
            input2_slot=int(input2_slot),
            output_slot=int(output_slot),
            weight_slot=int(weight_slot),
            epilogue_slot=int(epilogue_slot),
            reserved_slot=int(reserved_slot),
            in_arena_off=int(desc.in_arena_off),
            in2_arena_off=int(desc.in2_arena_off),
            out_arena_off=int(desc.out_arena_off),
            weight_pkg_off=int(desc.weight_pkg_off),
            epilogue_pkg_off=int(desc.epilogue_pkg_off),
            pads_packed=int(desc.pads_packed),
            clamp_min=int(desc.clamp_min),
            clamp_max=int(desc.clamp_max),
            in_zp=_norm_i8(desc.in_zp),
            out_zp=_norm_i8(desc.out_zp),
            param0=int(desc.reserved0) & 0xFF,
            param1=int(desc.reserved1) & 0xFF,
            param2=int(desc.reserved2) & 0xFF,
            param3=int(desc.reserved3) & 0xFF,
            param4=int(desc.reserved4) & 0xFF,
            param5=int(desc.reserved5) & 0xFF,
        )

    @classmethod
    def from_desc(cls, desc: Any, **kwargs: Any) -> "OpRecord":
        """Alias for :meth:`from_layer_desc`."""
        return cls.from_layer_desc(desc, **kwargs)

    def validate(self) -> None:
        """Validate magic/version/field ranges/reserved tail via deterministic packing."""
        if int(self.magic) != OP_RECORD_MAGIC:
            raise ValueError(
                f"Bad OpRecord magic 0x{int(self.magic):08X} (expected 0x{OP_RECORD_MAGIC:08X})."
            )
        if int(self.version) != OP_RECORD_VERSION:
            raise ValueError(
                f"Unsupported OpRecord version {int(self.version)} (expected {OP_RECORD_VERSION})."
            )
        self.pack()

    def to_dict(self) -> dict[str, int]:
        return {name: int(getattr(self, name)) for name in OP_RECORD_FIELDS}


def pack_op_record(record: OpRecord | Mapping[str, Any]) -> bytes:
    rec = record if isinstance(record, OpRecord) else OpRecord.from_dict(dict(record))
    return rec.pack()


def unpack_op_record(data: bytes | bytearray | memoryview) -> OpRecord:
    return OpRecord.unpack(data)


def pack_op_records(records: Iterable[OpRecord]) -> bytes:
    out = bytearray()
    for rec in records:
        if not isinstance(rec, OpRecord):
            rec = OpRecord.from_dict(dict(rec))
        out += rec.pack()
    return bytes(out)


def unpack_op_records(
    data: bytes | bytearray | memoryview,
    count: int | None = None,
) -> tuple[OpRecord, ...]:
    raw = bytes(data)
    if len(raw) % OP_RECORD_BYTES != 0:
        raise ValueError(
            f"OpRecord bytes length {len(raw)} is not a multiple of {OP_RECORD_BYTES}."
        )
    n = len(raw) // OP_RECORD_BYTES if count is None else int(count)
    if len(raw) != n * OP_RECORD_BYTES:
        raise ValueError(
            f"OpRecord bytes length {len(raw)} != {n} * {OP_RECORD_BYTES}."
        )
    return tuple(
        OpRecord.unpack(raw[i * OP_RECORD_BYTES:(i + 1) * OP_RECORD_BYTES])
        for i in range(n)
    )


# V6 IoRecord (64 bytes) --------------------------------------------------------------------------

def _io_zp_is_unsigned(dtype: int) -> bool:
    dt = int(dtype)
    return dt in (int(DType.UINT8), int(DType.UINT4))


@dataclass(frozen=True)
class V6IoRecord:
    """Fixed 64-byte v6 IO binding record stored in the LCP2 ``io_records`` region."""

    STRUCT_FMT = V6_IO_RECORD_FMT
    SIZE_BYTES = V6_IO_RECORD_BYTES
    FIELDS = V6_IO_RECORD_FIELDS

    direction: int = plan_gen.LP_IO_DIR_INPUT
    dtype: int = int(DType.INT8)
    zp: int = 0
    ndim: int = 1
    arena_offset: int = 0
    byte_size: int = 0
    row_stride_bytes: int = 0
    scale: float = 1.0
    shape0: int = 1
    shape1: int = 1
    shape2: int = 1
    shape3: int = 1
    name: str = ""
    layout: int = plan_gen.LP_IO_LAYOUT_RAW
    prepack_kind: int = plan_gen.LP_IO_PREPACK_NONE
    prepack_pad_value: int = 0
    prepack_flags: int = 0

    def __post_init__(self) -> None:
        # Wire `scale` is float32 and `name` is <=24 UTF-8 bytes; canonicalize so
        # in-memory records and pack/unpack round-trips are value-identical.
        object.__setattr__(
            self,
            "scale",
            struct.unpack("<f", struct.pack("<f", float(self.scale)))[0],
        )
        object.__setattr__(
            self,
            "name",
            _truncate_io_name(self.name).decode("utf-8"),
        )

    def pack(self) -> bytes:
        dt = _require_u(self.dtype, "dtype", 8)
        zp = int(self.zp)
        if _io_zp_is_unsigned(dt):
            if zp < 0 or zp > 0xFF:
                raise ValueError(f"IO zp={zp} out of range for unsigned dtype {dt}.")
            zp_byte = zp & 0xFF
        else:
            if not (-128 <= zp <= 255):
                raise ValueError(f"IO zp={zp} does not fit in 8-bit signed/raw range.")
            zp_byte = zp & 0xFF
        name_raw = _truncate_io_name(self.name).ljust(V6_IO_RECORD_NAME_BYTES, b"\x00")
        raw = struct.pack(
            V6_IO_RECORD_FMT,
            _require_u(self.direction, "direction", 8),
            dt,
            zp_byte,
            _require_u(self.ndim, "ndim", 8),
            _require_u(self.arena_offset, "arena_offset", 32),
            _require_u(self.byte_size, "byte_size", 32),
            _require_u(self.row_stride_bytes, "row_stride_bytes", 32),
            float(self.scale),
            _require_u(self.shape0, "shape0", 32),
            _require_u(self.shape1, "shape1", 32),
            _require_u(self.shape2, "shape2", 32),
            _require_u(self.shape3, "shape3", 32),
            name_raw,
            _require_u(self.layout, "layout", 8),
            _require_u(self.prepack_kind, "prepack_kind", 8),
            _require_u(self.prepack_pad_value, "prepack_pad_value", 8),
            _require_u(self.prepack_flags, "prepack_flags", 8),
        )
        assert len(raw) == V6_IO_RECORD_BYTES
        return raw

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "V6IoRecord":
        raw = bytes(data)
        if len(raw) != V6_IO_RECORD_BYTES:
            raise ValueError(
                f"V6IoRecord must be exactly {V6_IO_RECORD_BYTES} bytes, got {len(raw)}."
            )
        fields = dict(zip(V6_IO_RECORD_FIELDS, struct.unpack(V6_IO_RECORD_FMT, raw)))
        dtype = int(fields["dtype"]) & 0xFF
        zp_raw = int(fields["zp"]) & 0xFF
        if _io_zp_is_unsigned(dtype):
            zp = zp_raw
        else:
            zp = zp_raw - 256 if zp_raw >= 128 else zp_raw
        name_raw = fields["name"]
        if b"\x00" in name_raw:
            head, tail = name_raw.split(b"\x00", 1)
            if tail != b"\x00" * len(tail):
                raise ValueError("V6IoRecord name padding after NUL must be zero.")
        else:
            head = name_raw
        try:
            name = head.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"V6IoRecord name is not valid UTF-8: {exc}") from exc
        return cls(
            direction=int(fields["direction"]) & 0xFF,
            dtype=dtype,
            zp=zp,
            ndim=int(fields["ndim"]) & 0xFF,
            arena_offset=int(fields["arena_offset"]),
            byte_size=int(fields["byte_size"]),
            row_stride_bytes=int(fields["row_stride_bytes"]),
            scale=float(fields["scale"]),
            shape0=int(fields["shape0"]),
            shape1=int(fields["shape1"]),
            shape2=int(fields["shape2"]),
            shape3=int(fields["shape3"]),
            name=name,
            layout=int(fields["layout"]) & 0xFF,
            prepack_kind=int(fields["prepack_kind"]) & 0xFF,
            prepack_pad_value=int(fields["prepack_pad_value"]) & 0xFF,
            prepack_flags=int(fields["prepack_flags"]) & 0xFF,
        )

    @classmethod
    def from_package_io_binding(cls, binding: Any) -> "V6IoRecord":
        """Convert a ``common.PackageIOBinding``-compatible record to a clean v6 IO record."""
        return cls(
            direction=int(getattr(binding, "direction", plan_gen.LP_IO_DIR_INPUT)),
            dtype=int(getattr(binding, "dtype", int(DType.INT8))),
            zp=int(getattr(binding, "zp", 0)),
            ndim=int(getattr(binding, "ndim", 1)),
            arena_offset=int(getattr(binding, "arena_offset", 0)),
            byte_size=int(getattr(binding, "byte_size", 0)),
            row_stride_bytes=int(getattr(binding, "row_stride_bytes", 0)),
            scale=float(getattr(binding, "scale", 1.0)),
            shape0=int(getattr(binding, "shape0", 1)),
            shape1=int(getattr(binding, "shape1", 1)),
            shape2=int(getattr(binding, "shape2", 1)),
            shape3=int(getattr(binding, "shape3", 1)),
            name=_truncate_io_name(getattr(binding, "name", "")).decode("utf-8"),
            layout=int(getattr(binding, "layout", plan_gen.LP_IO_LAYOUT_RAW)),
            prepack_kind=int(getattr(binding, "prepack_kind", plan_gen.LP_IO_PREPACK_NONE)),
            prepack_pad_value=int(getattr(binding, "prepack_pad_value", 0)),
            prepack_flags=int(getattr(binding, "prepack_flags", 0)),
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "V6IoRecord":
        unknown = set(data) - set(V6_IO_RECORD_FIELDS)
        if unknown:
            raise ValueError(f"Unknown V6IoRecord fields: {sorted(unknown)}.")
        return cls(**dict(data))

    def validate(self) -> None:
        """Validate field ranges/name encoding via deterministic packing."""
        self.pack()

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in V6_IO_RECORD_FIELDS}


def pack_v6_io_record(record: V6IoRecord | Mapping[str, Any]) -> bytes:
    rec = record if isinstance(record, V6IoRecord) else V6IoRecord.from_dict(dict(record))
    return rec.pack()


def unpack_v6_io_record(data: bytes | bytearray | memoryview) -> V6IoRecord:
    return V6IoRecord.unpack(data)


def pack_v6_io_records(records: Iterable[V6IoRecord]) -> bytes:
    out = bytearray()
    for rec in records:
        if not isinstance(rec, V6IoRecord):
            rec = V6IoRecord.from_dict(dict(rec))
        out += rec.pack()
    return bytes(out)


def unpack_v6_io_records(
    data: bytes | bytearray | memoryview,
    count: int | None = None,
) -> tuple[V6IoRecord, ...]:
    raw = bytes(data)
    if len(raw) % V6_IO_RECORD_BYTES != 0:
        raise ValueError(
            f"V6IoRecord bytes length {len(raw)} is not a multiple of {V6_IO_RECORD_BYTES}."
        )
    n = len(raw) // V6_IO_RECORD_BYTES if count is None else int(count)
    if len(raw) != n * V6_IO_RECORD_BYTES:
        raise ValueError(
            f"V6IoRecord bytes length {len(raw)} != {n} * {V6_IO_RECORD_BYTES}."
        )
    return tuple(
        V6IoRecord.unpack(raw[i * V6_IO_RECORD_BYTES:(i + 1) * V6_IO_RECORD_BYTES])
        for i in range(n)
    )


pack_io_records = pack_v6_io_records
unpack_io_records = unpack_v6_io_records
io_record_from_binding = V6IoRecord.from_package_io_binding


def _parse_single_state_inout_item(item: Any) -> tuple[str, str]:
    if isinstance(item, str):
        parts = item.split("=")
        if len(parts) != 2:
            raise ValueError(
                f"STATE_INOUT pair must have 'IN=OUT' format, got {item!r}."
            )
        in_name = parts[0].strip()
        out_name = parts[1].strip()
    elif isinstance(item, tuple) and len(item) == 2 and all(isinstance(x, str) for x in item):
        if "=" in item[0] or "=" in item[1]:
            raise ValueError(
                "STATE_INOUT v0 supports at most one IN=OUT state pair; got 2 pairs."
            )
        in_name = item[0].strip()
        out_name = item[1].strip()
    else:
        raise ValueError(
            "STATE_INOUT pair must be 'IN=OUT' or a (in_name, out_name) string tuple, "
            f"got {item!r}."
        )
    if not in_name or not out_name:
        raise ValueError(
            f"STATE_INOUT pair names must be non-empty, got ({in_name!r}, {out_name!r})."
        )
    if "\x00" in in_name or "\x00" in out_name:
        raise ValueError("STATE_INOUT tensor names must not contain NUL bytes.")
    return (in_name, out_name)


def parse_state_inout_spec(
    spec: str | tuple[str, str] | Sequence[str | tuple[str, str]] | None,
) -> tuple[str, str] | None:
    """Parse and validate a v0 ``STATE_INOUT`` pair specification.

    Accepts ``None``, ``"IN=OUT"``, ``("IN", "OUT")``, or a 0/1-element sequence of
    those forms. Rejects >1 pairs deterministically (ADR-0018 v0 single-pair contract).
    """
    if spec is None:
        return None
    if isinstance(spec, str):
        return _parse_single_state_inout_item(spec)
    if isinstance(spec, tuple) and len(spec) == 2 and all(isinstance(x, str) for x in spec):
        return _parse_single_state_inout_item(spec)
    if isinstance(spec, (list, tuple)):
        if len(spec) == 0:
            return None
        if len(spec) > 1:
            raise ValueError(
                f"STATE_INOUT v0 supports at most one IN=OUT state pair; got {len(spec)} pairs."
            )
        return _parse_single_state_inout_item(spec[0])
    raise ValueError(
        "state_inout must be None, 'IN=OUT', (in_name, out_name), or a 1-element list/tuple; "
        f"got {type(spec).__name__}."
    )


ONCHIP_IO_STAGING_MODES: tuple[str, ...] = ("off", "auto", "force_m1")


def parse_onchip_io_staging_mode(mode: str | None) -> str:
    """Parse and validate an ADR-0026 ``--onchip-io-staging`` mode string.

    Accepts ``None`` (normalized to ``"off"``) or one of ``"off"``, ``"auto"``,
    ``"force_m1"`` (case-insensitive, surrounding whitespace ignored).
    """
    if mode is None:
        return "off"
    if not isinstance(mode, str):
        raise ValueError(
            f"onchip_io_staging must be one of {ONCHIP_IO_STAGING_MODES} or None, "
            f"got {type(mode).__name__}."
        )
    norm = mode.strip().lower()
    if norm not in ONCHIP_IO_STAGING_MODES:
        raise ValueError(
            f"Unsupported onchip_io_staging mode {mode!r}; expected one of "
            f"{ONCHIP_IO_STAGING_MODES}."
        )
    return norm


INTERNAL_TILE_BLOCKED_MODES: tuple[str, ...] = ("off", "auto")


def parse_internal_tile_blocked_mode(mode: str | None) -> str:
    """Parse and validate an ADR-0026 RW-3.1 ``--internal-tile-blocked`` mode string.

    Accepts ``None`` (normalized to ``"auto"``, preserving existing default behavior)
    or one of ``"off"``, ``"auto"`` (case-insensitive, surrounding whitespace ignored).
    """
    if mode is None:
        return "auto"
    if not isinstance(mode, str):
        raise ValueError(
            f"internal_tile_blocked must be one of {INTERNAL_TILE_BLOCKED_MODES} or None, "
            f"got {type(mode).__name__}."
        )
    norm = mode.strip().lower()
    if norm not in INTERNAL_TILE_BLOCKED_MODES:
        raise ValueError(
            f"Unsupported internal_tile_blocked mode {mode!r}; expected one of "
            f"{INTERNAL_TILE_BLOCKED_MODES}."
        )
    return norm


def validate_v6_io_records_state_inout(
    io_records: Sequence[V6IoRecord],
) -> V6IoRecord | None:
    """Validate v0 ``STATE_INOUT`` invariants over decoded ``V6IoRecord`` entries.

    Returns the unique ``V6IoRecord(direction=LP_IO_DIR_STATE_INOUT)`` if present,
    or ``None`` if no state record exists. Raises ``ValueError`` on any v0 violation.
    """
    state_recs = [
        rec for rec in io_records
        if int(rec.direction) == int(plan_gen.LP_IO_DIR_STATE_INOUT)
    ]
    if not state_recs:
        return None
    if len(state_recs) > 1:
        raise ValueError(
            f"STATE_INOUT v0 supports at most one LP_IO_DIR_STATE_INOUT record; "
            f"found {len(state_recs)}."
        )
    rec = state_recs[0]
    if int(rec.layout) != int(plan_gen.LP_IO_LAYOUT_RAW):
        raise ValueError(
            f"STATE_INOUT record '{rec.name}' must use native RAW layout (0), "
            f"got layout={int(rec.layout)}."
        )
    if int(rec.prepack_kind) != int(plan_gen.LP_IO_PREPACK_NONE):
        raise ValueError(
            f"STATE_INOUT record '{rec.name}' must not use prepack "
            f"(prepack_kind={int(rec.prepack_kind)})."
        )
    dt = int(rec.dtype)
    if dt in (int(DType.INT4), int(DType.UINT4)):
        raise ValueError(
            f"STATE_INOUT record '{rec.name}' does not support packed 4-bit dtype {dt}."
        )
    if int(rec.byte_size) <= 0:
        raise ValueError(
            f"STATE_INOUT record '{rec.name}' byte_size must be positive, got {int(rec.byte_size)}."
        )
    if (int(rec.arena_offset) % int(CONSTANTS_ALIGNMENT_BYTES)) != 0:
        raise ValueError(
            f"STATE_INOUT record '{rec.name}' arena_offset {int(rec.arena_offset)} "
            f"is not {int(CONSTANTS_ALIGNMENT_BYTES)}-byte aligned."
        )
    elem_bytes = int(dtype_element_bytes(dt))
    ndim = max(1, min(4, int(rec.ndim)))
    shape = (int(rec.shape0), int(rec.shape1), int(rec.shape2), int(rec.shape3))[:ndim]
    count = 1
    for dim in shape:
        if dim <= 0:
            raise ValueError(
                f"STATE_INOUT record '{rec.name}' has non-positive shape {shape}."
            )
        count *= dim
    expected_bytes = count * elem_bytes
    if int(rec.byte_size) != expected_bytes:
        raise ValueError(
            f"STATE_INOUT record '{rec.name}' byte_size {int(rec.byte_size)} != "
            f"shape {shape} * {elem_bytes} ({expected_bytes})."
        )
    logical_row_bytes = int(shape[-1]) * elem_bytes
    if int(rec.row_stride_bytes) != logical_row_bytes:
        raise ValueError(
            f"STATE_INOUT record '{rec.name}' must be contiguous RAW "
            f"(row_stride_bytes={int(rec.row_stride_bytes)} != logical_row_bytes={logical_row_bytes})."
        )
    return rec


# ConstantsHeader (64 bytes, LCP2) -----------------------------------------------------------------

@dataclass(frozen=True)
class ConstantsHeader:
    """64-byte ``LCP2`` header at the start of the v6 ``CONSTANTS`` section."""

    STRUCT_FMT = CONSTANTS_HEADER_FMT
    SIZE_BYTES = CONSTANTS_HEADER_BYTES
    FIELDS = CONSTANTS_HEADER_FIELDS

    magic: int = CONSTANTS_MAGIC
    version: int = CONSTANTS_VERSION
    record_count: int = 0
    weights_offset: int = 0
    weights_size: int = 0
    epilogue_offset: int = 0
    epilogue_size: int = 0
    params_offset: int = 0
    params_size: int = 0
    aux_offset: int = 0
    aux_size: int = 0
    op_records_offset: int = 0
    op_records_size: int = 0
    io_records_offset: int = 0
    io_records_size: int = 0
    total_size: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            CONSTANTS_HEADER_FMT,
            *(
                _require_u(getattr(self, name), f"ConstantsHeader.{name}", 32)
                for name in CONSTANTS_HEADER_FIELDS
            ),
        )

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "ConstantsHeader":
        raw = bytes(data)
        if len(raw) < CONSTANTS_HEADER_BYTES:
            raise ValueError(
                f"ConstantsHeader requires {CONSTANTS_HEADER_BYTES} bytes, got {len(raw)}."
            )
        vals = struct.unpack_from(
            CONSTANTS_HEADER_FMT, raw, plan_gen.LP_CONSTANTS_HEADER_OFFSET_MAGIC
        )
        return cls(**dict(zip(CONSTANTS_HEADER_FIELDS, vals)))

    def to_dict(self) -> dict[str, int]:
        return {name: int(getattr(self, name)) for name in CONSTANTS_HEADER_FIELDS}


ConstantsHeaderLCP2 = ConstantsHeader


def pack_constants_header(header: ConstantsHeader | Mapping[str, Any]) -> bytes:
    """Pack a deterministic 64-byte ``LCP2`` ``ConstantsHeader``."""
    rec = header if isinstance(header, ConstantsHeader) else ConstantsHeader(**dict(header))
    raw = rec.pack()
    assert len(raw) == CONSTANTS_HEADER_BYTES
    return raw


def validate_constants_header(
    constants: bytes | bytearray | memoryview,
    header: ConstantsHeader | None = None,
) -> ConstantsHeader:
    """Validate LCP2 header magic/version/region alignment/bounds/non-overlap."""
    raw = bytes(constants)
    if len(raw) < CONSTANTS_HEADER_BYTES:
        raise ValueError(
            f"CONSTANTS image requires at least {CONSTANTS_HEADER_BYTES} bytes, got {len(raw)}."
        )
    if header is None:
        header = ConstantsHeader.unpack(raw)
    elif not isinstance(header, ConstantsHeader):
        raise TypeError(f"header must be ConstantsHeader, got {type(header).__name__}.")
    if int(header.magic) != CONSTANTS_MAGIC:
        raise ValueError(
            f"Bad CONSTANTS magic 0x{int(header.magic):08X} (expected LCP2 0x{CONSTANTS_MAGIC:08X})."
        )
    if int(header.version) != CONSTANTS_VERSION:
        raise ValueError(
            f"Unsupported CONSTANTS layout version {int(header.version)} "
            f"(expected LCP2 version {CONSTANTS_VERSION}); LCP1 v1 is no longer accepted."
        )
    total = int(header.total_size)
    if total != len(raw):
        raise ValueError(f"CONSTANTS total_size {total} does not match byte length {len(raw)}.")
    if total < CONSTANTS_HEADER_BYTES or (total % CONSTANTS_ALIGNMENT_BYTES) != 0:
        raise ValueError(
            f"CONSTANTS total_size {total} must be 64-byte aligned and >= {CONSTANTS_HEADER_BYTES}."
        )
    regions = tuple(
        (
            name,
            int(getattr(header, f"{name}_offset")),
            int(getattr(header, f"{name}_size")),
        )
        for name in CONSTANTS_REGION_NAMES
    )
    for name, off, size in regions:
        if off < CONSTANTS_HEADER_BYTES:
            raise ValueError(
                f"CONSTANTS region {name} offset {off} overlaps the {CONSTANTS_HEADER_BYTES}-byte header."
            )
        if (off % CONSTANTS_ALIGNMENT_BYTES) != 0:
            raise ValueError(f"CONSTANTS region {name} offset {off} is not 64-byte aligned.")
        if (size % CONSTANTS_ALIGNMENT_BYTES) != 0:
            raise ValueError(f"CONSTANTS region {name} size {size} is not 64-byte aligned.")
        if off + size > total:
            raise ValueError(
                f"CONSTANTS region {name} [{off},{off + size}) exceeds total {total}."
            )
    # Non-overlap over all positive-length regions.
    ordered = sorted(((off, size, name) for name, off, size in regions if size > 0), key=lambda t: t[0])
    prev_end = CONSTANTS_HEADER_BYTES
    prev_name = "header"
    for off, size, name in ordered:
        if off < prev_end:
            raise ValueError(
                f"CONSTANTS region {name} offset {off} overlaps {prev_name} end {prev_end}."
            )
        prev_end = off + size
        prev_name = name
    rec_count = int(header.record_count)
    op_size = int(header.op_records_size)
    if op_size != rec_count * OP_RECORD_BYTES:
        raise ValueError(
            f"CONSTANTS op_records_size {op_size} != record_count {rec_count} * {OP_RECORD_BYTES}."
        )
    io_size = int(header.io_records_size)
    if (io_size % V6_IO_RECORD_BYTES) != 0:
        raise ValueError(
            f"CONSTANTS io_records_size {io_size} is not a multiple of {V6_IO_RECORD_BYTES}."
        )
    return header


def unpack_constants_header(constants: bytes | bytearray | memoryview) -> ConstantsHeader:
    """Unpack and strictly validate the LCP2 header at the start of ``CONSTANTS``."""
    raw = bytes(constants)
    header = ConstantsHeader.unpack(raw)
    return validate_constants_header(raw, header)


def build_constants_image(
    *,
    weights: bytes | bytearray | memoryview = b"",
    epilogue: bytes | bytearray | memoryview = b"",
    params: bytes | bytearray | memoryview = b"",
    aux: bytes | bytearray | memoryview = b"",
    op_records: bytes | bytearray | memoryview = b"",
    io_records: bytes | bytearray | memoryview = b"",
    record_count: int | None = None,
) -> tuple[bytes, ConstantsHeader]:
    """Build a deterministic 64B-aligned LCP2 ``CONSTANTS`` image and header."""
    w_raw = bytes(weights)
    e_raw = bytes(epilogue)
    p_raw = bytes(params)
    a_raw = bytes(aux)
    o_raw = bytes(op_records)
    i_raw = bytes(io_records)
    if len(o_raw) % OP_RECORD_BYTES != 0:
        raise ValueError(
            f"op_records length {len(o_raw)} is not a multiple of {OP_RECORD_BYTES}."
        )
    if len(i_raw) % V6_IO_RECORD_BYTES != 0:
        raise ValueError(
            f"io_records length {len(i_raw)} is not a multiple of {V6_IO_RECORD_BYTES}."
        )
    n_records = len(o_raw) // OP_RECORD_BYTES
    if record_count is not None and int(record_count) != n_records:
        raise ValueError(
            f"record_count {record_count} != op_records count {n_records}."
        )
    padded = {
        "weights": _pad_region_64(w_raw),
        "epilogue": _pad_region_64(e_raw),
        "params": _pad_region_64(p_raw),
        "aux": _pad_region_64(a_raw),
        "op_records": o_raw,
        "io_records": i_raw,
    }
    offsets: dict[str, int] = {}
    cursor = CONSTANTS_HEADER_BYTES
    for name in CONSTANTS_REGION_NAMES:
        cursor = _align64(cursor)
        offsets[name] = cursor
        cursor += len(padded[name])
    total_size = _align64(cursor)
    image = bytearray(total_size)
    for name in CONSTANTS_REGION_NAMES:
        off = offsets[name]
        data = padded[name]
        image[off:off + len(data)] = data
    header = ConstantsHeader(
        magic=CONSTANTS_MAGIC,
        version=CONSTANTS_VERSION,
        record_count=n_records,
        weights_offset=offsets["weights"],
        weights_size=len(padded["weights"]),
        epilogue_offset=offsets["epilogue"],
        epilogue_size=len(padded["epilogue"]),
        params_offset=offsets["params"],
        params_size=len(padded["params"]),
        aux_offset=offsets["aux"],
        aux_size=len(padded["aux"]),
        op_records_offset=offsets["op_records"],
        op_records_size=len(padded["op_records"]),
        io_records_offset=offsets["io_records"],
        io_records_size=len(padded["io_records"]),
        total_size=total_size,
    )
    image[0:CONSTANTS_HEADER_BYTES] = pack_constants_header(header)
    out = bytes(image)
    validate_constants_header(out, header)
    return out, header


def align_constants_offset(value: int, alignment: int = CONSTANTS_ALIGNMENT_BYTES) -> int:
    """Align a CONSTANTS-relative offset to 64B (or another explicit alignment)."""
    value_i = int(value)
    align_i = int(alignment)
    if value_i < 0 or align_i <= 0:
        raise ValueError(f"Invalid constants alignment value={value!r}, alignment={alignment!r}.")
    return (value_i + align_i - 1) // align_i * align_i


build_constants_lcp2 = build_constants_image
pack_constants_image = build_constants_image
pack_constants_lcp2 = build_constants_image


def split_constants_regions(
    constants: bytes | bytearray | memoryview,
) -> dict[str, bytes]:
    """Return all six LCP2 region byte slices from a ``CONSTANTS`` image."""
    raw = bytes(constants)
    header = unpack_constants_header(raw)
    out: dict[str, bytes] = {}
    for name in CONSTANTS_REGION_NAMES:
        off = int(getattr(header, f"{name}_offset"))
        size = int(getattr(header, f"{name}_size"))
        out[name] = raw[off:off + size]
    return out


# Tile Descriptor Template (64 bytes: real hardware `HWTileDesc` / `<16I`) -------------------------

HW_TILE_DESC_BYTES = int(hwd.HWD_BYTES)
HW_TILE_DESC_FMT = f"<{int(hwd.HWD_WORD_COUNT)}I"
HW_TILE_DESC_FIELD_NAMES: tuple[str, ...] = tuple(hwd.HWD_FIELD_NAMES)
HW_TILE_DESC_OFFSETS: Mapping[str, int] = {
    name: int(hwd.HWD_FIELD_OFFSETS[name]) for name in hwd.HWD_FIELD_NAMES
}
assert HW_TILE_DESC_BYTES == 64
assert HW_TILE_DESC_FMT == "<16I"
assert len(HW_TILE_DESC_FIELD_NAMES) == 16

HW_TILE_DESC_OFFSET_FLAGS = int(hwd.HWD_FIELD_FLAGS_OFFSET)                 # 0
HW_TILE_DESC_OFFSET_IN_BASE = int(hwd.HWD_FIELD_IN_BASE_OFFSET)             # 4
HW_TILE_DESC_OFFSET_WEIGHT_BASE = int(hwd.HWD_FIELD_WEIGHT_BASE_OFFSET)     # 8
HW_TILE_DESC_OFFSET_EPI_BASE = int(hwd.HWD_FIELD_EPI_BASE_OFFSET)           # 12
HW_TILE_DESC_OFFSET_OUT_BASE = int(hwd.HWD_FIELD_OUT_BASE_OFFSET)           # 16
HW_TILE_DESC_OFFSET_IN_ROW_STRIDE = int(hwd.HWD_FIELD_IN_ROW_STRIDE_OFFSET)  # 20
HW_TILE_DESC_OFFSET_OUT_ROW_STRIDE = int(hwd.HWD_FIELD_OUT_ROW_STRIDE_OFFSET)  # 24
HW_TILE_DESC_OFFSET_K_LEN = int(hwd.HWD_FIELD_K_LEN_OFFSET)                 # 28
HW_TILE_DESC_OFFSET_QUANT_CFG = int(hwd.HWD_FIELD_QUANT_CFG_OFFSET)         # 32
HW_TILE_DESC_OFFSET_IN2_BASE = int(hwd.HWD_FIELD_IN2_BASE_OFFSET)           # 36
HW_TILE_DESC_OFFSET_IN2_STRIDE = int(hwd.HWD_FIELD_IN2_STRIDE_OFFSET)       # 40
HW_TILE_DESC_OFFSET_SPATIAL_CFG = int(hwd.HWD_FIELD_SPATIAL_CFG_OFFSET)     # 44
HW_TILE_DESC_OFFSET_WINDOW_CFG = int(hwd.HWD_FIELD_WINDOW_CFG_OFFSET)       # 48
HW_TILE_DESC_OFFSET_PAD_ZP_CFG = int(hwd.HWD_FIELD_PAD_ZP_CFG_OFFSET)       # 52
HW_TILE_DESC_OFFSET_TILE_COORD = int(hwd.HWD_FIELD_TILE_COORD_OFFSET)       # 56
HW_TILE_DESC_OFFSET_ADDR_SPACE_CFG = int(hwd.HWD_FIELD_ADDR_SPACE_CFG_OFFSET)  # 60

# Tile-template naming retained for callers that treat the 64B `HWTileDesc` as a template.
TILE_TEMPLATE_BYTES = HW_TILE_DESC_BYTES
TILE_TEMPLATE_FMT = HW_TILE_DESC_FMT
TILE_TEMPLATE_FIELD_NAMES = HW_TILE_DESC_FIELD_NAMES
TILE_TEMPLATE_OFFSETS = HW_TILE_DESC_OFFSETS
TILE_TEMPLATE_OFFSET_FLAGS = HW_TILE_DESC_OFFSET_FLAGS
TILE_TEMPLATE_OFFSET_IN_BASE = HW_TILE_DESC_OFFSET_IN_BASE
TILE_TEMPLATE_OFFSET_WEIGHT_BASE = HW_TILE_DESC_OFFSET_WEIGHT_BASE
TILE_TEMPLATE_OFFSET_EPI_BASE = HW_TILE_DESC_OFFSET_EPI_BASE
TILE_TEMPLATE_OFFSET_OUT_BASE = HW_TILE_DESC_OFFSET_OUT_BASE
TILE_TEMPLATE_OFFSET_IN_ROW_STRIDE = HW_TILE_DESC_OFFSET_IN_ROW_STRIDE
TILE_TEMPLATE_OFFSET_OUT_ROW_STRIDE = HW_TILE_DESC_OFFSET_OUT_ROW_STRIDE
TILE_TEMPLATE_OFFSET_K_LEN = HW_TILE_DESC_OFFSET_K_LEN
TILE_TEMPLATE_OFFSET_QUANT_CFG = HW_TILE_DESC_OFFSET_QUANT_CFG
TILE_TEMPLATE_OFFSET_IN2_BASE = HW_TILE_DESC_OFFSET_IN2_BASE
TILE_TEMPLATE_OFFSET_IN2_STRIDE = HW_TILE_DESC_OFFSET_IN2_STRIDE
TILE_TEMPLATE_OFFSET_SPATIAL_CFG = HW_TILE_DESC_OFFSET_SPATIAL_CFG
TILE_TEMPLATE_OFFSET_WINDOW_CFG = HW_TILE_DESC_OFFSET_WINDOW_CFG
TILE_TEMPLATE_OFFSET_PAD_ZP_CFG = HW_TILE_DESC_OFFSET_PAD_ZP_CFG
TILE_TEMPLATE_OFFSET_TILE_COORD = HW_TILE_DESC_OFFSET_TILE_COORD
TILE_TEMPLATE_OFFSET_ADDR_SPACE_CFG = HW_TILE_DESC_OFFSET_ADDR_SPACE_CFG

# The 32-bit `HWTileDesc` fields whitelisted for width-32 relocation (generated contract).
TILE_TEMPLATE_RELOC32_FIELDS: tuple[tuple[str, int], ...] = tuple(
    (name, int(hwd.HWD_FIELD_OFFSETS[name]))
    for name in hwd.HWD_FIELD_NAMES
    if int(hwd.HWD_FIELD_OFFSETS[name]) in plan_gen.LP_HW_TILE_DESC_RELOC32_OFFSETS
)
# R1 GEMM template compatibility view (the four base-operand fields; offsets generated).
TILE_TEMPLATE_RELOC_FIELDS: tuple[tuple[str, int], ...] = (
    ("in_base", plan_gen.LP_HW_TILE_DESC_RELOC32_IN_BASE_OFFSET),
    ("weight_base", plan_gen.LP_HW_TILE_DESC_RELOC32_WEIGHT_BASE_OFFSET),
    ("epi_base", plan_gen.LP_HW_TILE_DESC_RELOC32_EPI_BASE_OFFSET),
    ("out_base", plan_gen.LP_HW_TILE_DESC_RELOC32_OUT_BASE_OFFSET),
)

# Deterministic per-buffer-role `AddrSpaceID` mapping for R1 GEMM plans (see module docstring).
BUFFER_ROLE_SPACE_IDS: Mapping[str, int] = {
    "input": int(hwd.HWD_SPACE_INPUT),
    "weights": int(hwd.HWD_SPACE_WEIGHTS),
    "epilogue": int(hwd.HWD_SPACE_LUT),
    "params": int(hwd.HWD_SPACE_AUX_KV),
    "arena": int(hwd.HWD_SPACE_ARENA),
    "output": int(hwd.HWD_SPACE_OUTPUT),
}
UNUSED_SPACE_ID = int(hwd.HWD_SPACE_RAW)


def buffer_role_space_id(role: str) -> int:
    """Return the real ``AddrSpaceID`` integer bound to an R1 buffer role/slot."""
    key = str(role)
    if key not in BUFFER_ROLE_SPACE_IDS:
        raise ValueError(
            f"Unknown R1 buffer role/space {role!r}; expected one of {tuple(BUFFER_ROLE_SPACE_IDS)}."
        )
    return int(BUFFER_ROLE_SPACE_IDS[key])


@dataclass(frozen=True)
class TileTemplate:
    """Address-free 64-byte wrapper over the real hardware ``HWTileDesc`` (16 x u32)."""

    flags: int = 0
    in_base: int = 0
    weight_base: int = 0
    epi_base: int = 0
    out_base: int = 0
    in_row_stride: int = 0
    out_row_stride: int = 0
    k_len: int = 0
    quant_cfg: int = 0
    in2_base: int = 0
    in2_stride: int = 0
    spatial_cfg: int = 0
    window_cfg: int = 0
    pad_zp_cfg: int = 0
    tile_coord: int = 0
    addr_space_cfg: int = 0

    def to_words(self) -> tuple[int, ...]:
        words = []
        for name in HW_TILE_DESC_FIELD_NAMES:
            val = int(getattr(self, name))
            if val < 0 or val > 0xFFFFFFFF:
                raise ValueError(f"TileTemplate.{name}={val} does not fit in u32.")
            words.append(val)
        return tuple(words)

    def to_hw_desc(self) -> HWTileDesc:
        """Return the equivalent ``litenpu.common.HWTileDesc``."""
        return HWTileDesc(**{name: int(getattr(self, name)) for name in HW_TILE_DESC_FIELD_NAMES})

    @classmethod
    def from_hw_desc(cls, desc: HWTileDesc) -> "TileTemplate":
        """Wrap an existing ``litenpu.common.HWTileDesc``."""
        if not isinstance(desc, HWTileDesc):
            raise TypeError(f"Expected HWTileDesc, got {type(desc).__name__}.")
        return cls(**{name: int(getattr(desc, name)) for name in HW_TILE_DESC_FIELD_NAMES})

    def pack(self) -> bytes:
        raw = hwd.pack_hwd_bytes(self.to_words())
        assert len(raw) == HW_TILE_DESC_BYTES
        return raw

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "TileTemplate":
        raw = bytes(data)
        if len(raw) != HW_TILE_DESC_BYTES:
            raise ValueError(
                f"TileTemplate (HWTileDesc) must be exactly {HW_TILE_DESC_BYTES} bytes, got {len(raw)}."
            )
        words = hwd.unpack_hwd_words(raw)
        return cls(**dict(zip(HW_TILE_DESC_FIELD_NAMES, words)))

    def to_dict(self) -> dict[str, int]:
        return {name: int(getattr(self, name)) for name in HW_TILE_DESC_FIELD_NAMES}


def pack_tile_template(template: TileTemplate | HWTileDesc | Mapping[str, Any]) -> bytes:
    """Pack one address-free 64-byte real ``HWTileDesc`` template."""
    if isinstance(template, HWTileDesc):
        template = TileTemplate.from_hw_desc(template)
    rec = template if isinstance(template, TileTemplate) else TileTemplate(**dict(template))
    return rec.pack()


def unpack_tile_template(data: bytes | bytearray | memoryview) -> TileTemplate:
    """Unpack one 64-byte real ``HWTileDesc`` template into a ``TileTemplate`` wrapper."""
    return TileTemplate.unpack(data)


def pack_hw_tile_desc(desc: HWTileDesc | TileTemplate | Mapping[str, Any]) -> bytes:
    """Pack a ``HWTileDesc`` (or ``TileTemplate``/mapping) into 16 x u32 little-endian bytes."""
    if isinstance(desc, TileTemplate):
        desc = desc.to_hw_desc()
    elif not isinstance(desc, HWTileDesc):
        desc = HWTileDesc(**dict(desc))
    raw = desc.pack()
    if len(raw) != HW_TILE_DESC_BYTES:
        raise ValueError(f"HWTileDesc packing produced {len(raw)} bytes, expected {HW_TILE_DESC_BYTES}.")
    return raw


def unpack_hw_tile_desc(data: bytes | bytearray | memoryview) -> HWTileDesc:
    """Unpack exactly one 64-byte real ``litenpu.common.HWTileDesc``."""
    raw = bytes(data)
    if len(raw) != HW_TILE_DESC_BYTES:
        raise ValueError(
            f"HWTileDesc must be exactly {HW_TILE_DESC_BYTES} bytes, got {len(raw)}."
        )
    return HWTileDesc.unpack(raw)


def pack_addr_space_word(
    *,
    in_space: int,
    weight_space: int,
    epi_space: int,
    out_space: int,
    in2_space: int = UNUSED_SPACE_ID,
    lut_space: int = UNUSED_SPACE_ID,
    irq_fence: bool = False,
    op_space_id: int = 0,
    desc_opcode: int = int(DescOpcode.TILE),
) -> int:
    """Pack the real hardware ``HWTileDesc.addr_space_cfg`` word via generated helpers."""
    return int(hwd.pack_addr_space_cfg(
        in_space=int(in_space) & hwd.HWD_ADDR_SPACE_CFG_IN_SPACE_MASK,
        weight_space=int(weight_space) & hwd.HWD_ADDR_SPACE_CFG_WEIGHT_SPACE_MASK,
        epi_space=int(epi_space) & hwd.HWD_ADDR_SPACE_CFG_EPI_SPACE_MASK,
        out_space=int(out_space) & hwd.HWD_ADDR_SPACE_CFG_OUT_SPACE_MASK,
        in2_space=int(in2_space) & hwd.HWD_ADDR_SPACE_CFG_IN2_SPACE_MASK,
        lut_space=int(lut_space) & hwd.HWD_ADDR_SPACE_CFG_LUT_SPACE_MASK,
        irq_fence=irq_fence,
        op_space_id=int(op_space_id) & hwd.HWD_ADDR_SPACE_CFG_OP_SPACE_ID_MASK,
        desc_opcode=int(desc_opcode) & hwd.HWD_ADDR_SPACE_CFG_OPCODE_MASK,
    ))


# Small Scale / Zero-Point Array Helpers ------------------------------------------------------------

def pack_f32_array(values: Iterable[float]) -> bytes:
    """Pack float32 values as little-endian bytes (used for scale arrays in CONSTANTS)."""
    vals = [float(v) for v in values]
    return struct.pack(f"<{len(vals)}f", *vals) if vals else b""


def unpack_f32_array(data: bytes | bytearray | memoryview, count: int | None = None) -> tuple[float, ...]:
    """Unpack little-endian float32 values."""
    raw = bytes(data)
    n = len(raw) // 4 if count is None else int(count)
    if len(raw) < n * 4:
        raise ValueError(f"Need {n * 4} bytes for {n} float32 values, got {len(raw)}.")
    return tuple(struct.unpack_from(f"<{n}f", raw, 0)) if n else ()


def pack_i8_array(values: Iterable[int]) -> bytes:
    """Pack signed int8 values as little-endian bytes."""
    vals = [int(v) for v in values]
    for v in vals:
        if v < -128 or v > 127:
            raise ValueError(f"int8 value {v} out of range.")
    return struct.pack(f"<{len(vals)}b", *vals) if vals else b""


def unpack_i8_array(data: bytes | bytearray | memoryview, count: int | None = None) -> tuple[int, ...]:
    """Unpack signed int8 values."""
    raw = bytes(data)
    n = len(raw) if count is None else int(count)
    if len(raw) < n:
        raise ValueError(f"Need {n} bytes for {n} int8 values, got {len(raw)}.")
    return tuple(struct.unpack_from(f"<{n}b", raw, 0)) if n else ()


__all__ = [
    "CONSTANTS_MAGIC",
    "CONSTANTS_VERSION",
    "CONSTANTS_HEADER_BYTES",
    "CONSTANTS_HEADER_FMT",
    "CONSTANTS_HEADER_FIELDS",
    "CONSTANTS_HEADER_OFFSETS",
    "CONSTANTS_REGION_NAMES",
    "CONSTANTS_ALIGNMENT_BYTES",
    "OP_RECORD_MAGIC",
    "OP_RECORD_VERSION",
    "OP_RECORD_BYTES",
    "OP_RECORD_USED_BYTES",
    "OP_RECORD_TAIL_BYTES",
    "OP_RECORD_SLOT_NONE",
    "OP_RECORD_SLOT_MAX",
    "OP_RECORD_FIELDS",
    "OP_RECORD_OFFSETS",
    "OP_RECORD_FMT",
    "OpRecord",
    "pack_op_record",
    "unpack_op_record",
    "pack_op_records",
    "unpack_op_records",
    "V6_IO_RECORD_BYTES",
    "V6_IO_RECORD_FMT",
    "V6_IO_RECORD_NAME_BYTES",
    "V6_IO_RECORD_FIELDS",
    "V6_IO_RECORD_OFFSETS",
    "V6IoRecord",
    "pack_v6_io_record",
    "unpack_v6_io_record",
    "pack_v6_io_records",
    "unpack_v6_io_records",
    "pack_io_records",
    "unpack_io_records",
    "io_record_from_binding",
    "parse_state_inout_spec",
    "ONCHIP_IO_STAGING_MODES",
    "parse_onchip_io_staging_mode",
    "INTERNAL_TILE_BLOCKED_MODES",
    "parse_internal_tile_blocked_mode",
    "validate_v6_io_records_state_inout",
    "PAYLOAD_OP_KIND_GEMM",
    "PAYLOAD_FLAG_PER_CHANNEL",
    "PAYLOAD_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS",
    "PAYLOAD_ACT_TYPE_SHIFT",
    "PAYLOAD_ACT_TYPE_MASK",
    "make_gemm_payload_flags",
    "decode_gemm_payload_flags",
    "GEMM_PARAMS_VERSION",
    "GEMM_PARAMS_FLAG_PER_CHANNEL",
    "GEMM_PARAMS_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS",
    "GEMM_PARAMS_FLAG_ASYM_WEIGHT_ZP",
    "GEMM_PARAMS_FLAG_TAIL_FROZEN",
    "GEMM_PARAMS_FMT",
    "GEMM_PARAMS_BYTES",
    "GEMM_PARAMS_OFFSETS",
    "GemmParams",
    "pack_gemm_params",
    "unpack_gemm_params",
    "EPILOGUE_RECORD_BYTES",
    "EPILOGUE_RECORD_FMT",
    "EpilogueRecord",
    "pack_epilogue_records",
    "unpack_epilogue_records",
    "ConstantsHeader",
    "ConstantsHeaderLCP2",
    "pack_constants_header",
    "validate_constants_header",
    "unpack_constants_header",
    "align_constants_offset",
    "build_constants_image",
    "build_constants_lcp2",
    "pack_constants_image",
    "pack_constants_lcp2",
    "split_constants_regions",
    "HWTileDesc",
    "HW_TILE_DESC_BYTES",
    "HW_TILE_DESC_FMT",
    "HW_TILE_DESC_FIELD_NAMES",
    "HW_TILE_DESC_OFFSETS",
    "HW_TILE_DESC_OFFSET_FLAGS",
    "HW_TILE_DESC_OFFSET_IN_BASE",
    "HW_TILE_DESC_OFFSET_WEIGHT_BASE",
    "HW_TILE_DESC_OFFSET_EPI_BASE",
    "HW_TILE_DESC_OFFSET_OUT_BASE",
    "HW_TILE_DESC_OFFSET_IN_ROW_STRIDE",
    "HW_TILE_DESC_OFFSET_OUT_ROW_STRIDE",
    "HW_TILE_DESC_OFFSET_K_LEN",
    "HW_TILE_DESC_OFFSET_QUANT_CFG",
    "HW_TILE_DESC_OFFSET_IN2_BASE",
    "HW_TILE_DESC_OFFSET_IN2_STRIDE",
    "HW_TILE_DESC_OFFSET_SPATIAL_CFG",
    "HW_TILE_DESC_OFFSET_WINDOW_CFG",
    "HW_TILE_DESC_OFFSET_PAD_ZP_CFG",
    "HW_TILE_DESC_OFFSET_TILE_COORD",
    "HW_TILE_DESC_OFFSET_ADDR_SPACE_CFG",
    "TILE_TEMPLATE_BYTES",
    "TILE_TEMPLATE_FMT",
    "TILE_TEMPLATE_FIELD_NAMES",
    "TILE_TEMPLATE_OFFSETS",
    "TILE_TEMPLATE_OFFSET_FLAGS",
    "TILE_TEMPLATE_OFFSET_IN_BASE",
    "TILE_TEMPLATE_OFFSET_WEIGHT_BASE",
    "TILE_TEMPLATE_OFFSET_EPI_BASE",
    "TILE_TEMPLATE_OFFSET_OUT_BASE",
    "TILE_TEMPLATE_OFFSET_IN_ROW_STRIDE",
    "TILE_TEMPLATE_OFFSET_OUT_ROW_STRIDE",
    "TILE_TEMPLATE_OFFSET_K_LEN",
    "TILE_TEMPLATE_OFFSET_QUANT_CFG",
    "TILE_TEMPLATE_OFFSET_IN2_BASE",
    "TILE_TEMPLATE_OFFSET_IN2_STRIDE",
    "TILE_TEMPLATE_OFFSET_SPATIAL_CFG",
    "TILE_TEMPLATE_OFFSET_WINDOW_CFG",
    "TILE_TEMPLATE_OFFSET_PAD_ZP_CFG",
    "TILE_TEMPLATE_OFFSET_TILE_COORD",
    "TILE_TEMPLATE_OFFSET_ADDR_SPACE_CFG",
    "TILE_TEMPLATE_RELOC_FIELDS",
    "TILE_TEMPLATE_RELOC32_FIELDS",
    "BUFFER_ROLE_SPACE_IDS",
    "UNUSED_SPACE_ID",
    "buffer_role_space_id",
    "TileTemplate",
    "pack_tile_template",
    "unpack_tile_template",
    "pack_hw_tile_desc",
    "unpack_hw_tile_desc",
    "pack_addr_space_word",
    "pack_f32_array",
    "unpack_f32_array",
    "pack_i8_array",
    "unpack_i8_array",
]
