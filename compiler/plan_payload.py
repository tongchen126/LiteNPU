#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Canonical R1 GEMM binary payload, constants layout, and tile template helpers.

This module defines the deterministic little-endian binary records stored inside the
v6 ``CONSTANTS`` section and the address-free 64-byte tile descriptor templates stored
inside the ``TEMPLATES`` section for Phase 3A R1 GEMM plans:

* ``CONSTANTS`` layout::

      [0, 64)                       ConstantsHeader (64 bytes, magic "LCP1")
      [weights_offset, +size)       canonical row-major INT8/UINT8 weights ``[N, K]``
      [epilogue_offset, +size)      per-channel 12-byte ``EpilogueRecord`` arrays
      [params_offset, +size)        per-step block = 32-byte ``ComputePayload``
                                    followed by 128-byte ``GemmParams`` (blocks 64B aligned)
      [aux_offset, +size)           float32 activation/weight scales and int8 weight zps

  Each of the weights/epilogue/params regions is byte-identical to the payload of the
  matching plan buffer slot (``BUFFER_SLOT_WEIGHTS`` / ``BUFFER_SLOT_EPILOGUE`` /
  ``BUFFER_SLOT_PARAMS``), so a mock/host runtime can populate those buffer slots with
  ``constants[region_offset:region_offset + region_size]``.

* ``GemmParams`` (128 bytes): frozen per-step GEMM geometry (logical + padded M/N/K,
  tile partition counts, tile dimensions, dtypes, zero points, clamp bounds, activation
  mode, and absolute ``CONSTANTS`` offsets for weights/epilogue/scale/zp data). Runtime
  code executes the frozen parameters mechanically and never derives tile counts, tails,
  or strides from model geometry.

* ``EpilogueRecord`` (12 bytes): per-output-channel requantization record
  ``(effective_bias:int32, mult:int32, rshift:uint8, w_zp:int8, flags:uint8, reserved:uint8)``.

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

Unused ``in2_space``/``lut_space`` fields in R1 ``TILE`` descriptors are
``AddrSpaceID.RAW`` (0), matching the existing v5 GEMM descriptor builders.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping
import struct

from litenpu.common import (
    AddrSpaceID,
    DescOpcode,
    HWTileDesc,
    pack_addr_space_cfg,
)

# Constants Section Layout -------------------------------------------------------------------------

CONSTANTS_MAGIC = 0x3150434C  # b"LCP1" in little-endian byte order.
CONSTANTS_VERSION = 1
CONSTANTS_HEADER_BYTES = 64
CONSTANTS_HEADER_FMT = "<16I"

CONSTANTS_HEADER_FIELDS: tuple[str, ...] = (
    "magic",
    "version",
    "layer_count",
    "weights_offset",
    "weights_size",
    "epilogue_offset",
    "epilogue_size",
    "params_offset",
    "params_size",
    "aux_offset",
    "aux_size",
    "total_size",
    "reserved0",
    "reserved1",
    "reserved2",
    "reserved3",
)
CONSTANTS_HEADER_OFFSETS: Mapping[str, int] = {
    name: idx * 4 for idx, name in enumerate(CONSTANTS_HEADER_FIELDS)
}

# Compute Payload Constants ------------------------------------------------------------------------

# `lp_compute_payload_t` is packed by `compiler.plan_schema.ComputePayload` (32 bytes).
PAYLOAD_OP_KIND_GEMM = 1  # Matches `OpType.GEMM` numeric code.
PAYLOAD_FLAG_PER_CHANNEL = 1 << 0
PAYLOAD_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS = 1 << 1
PAYLOAD_ACT_TYPE_SHIFT = 8
PAYLOAD_ACT_TYPE_MASK = 0xFF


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

GEMM_PARAMS_VERSION = 1
GEMM_PARAMS_FLAG_PER_CHANNEL = 1 << 0
GEMM_PARAMS_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS = 1 << 1
GEMM_PARAMS_FLAG_ASYM_WEIGHT_ZP = 1 << 2
GEMM_PARAMS_FLAG_TAIL_FROZEN = 1 << 3

# Ordered (field_name, struct_format, repeat) specification; used to build both the wire
# pack/unpack format and the published field-offset table deterministically.
_GEMM_PARAMS_FIELD_SPECS: tuple[tuple[str, str, int], ...] = (
    ("version", "I", 1),
    ("m", "I", 1),
    ("n", "I", 1),
    ("k", "I", 1),
    ("m_padded", "I", 1),
    ("n_padded", "I", 1),
    ("k_padded", "I", 1),
    ("m_tiles", "I", 1),
    ("n_tiles", "I", 1),
    ("k_tiles", "I", 1),
    ("tile_count", "I", 1),
    ("tile_m", "H", 1),
    ("tile_n", "H", 1),
    ("tile_k", "H", 1),
    ("simd_k", "H", 1),
    ("flags", "H", 1),
    ("reserved_u16", "H", 1),
    ("in_dtype", "B", 1),
    ("w_dtype", "B", 1),
    ("out_dtype", "B", 1),
    ("act_type", "B", 1),
    ("reserved_u8_0", "B", 1),
    ("reserved_u8_1", "B", 1),
    ("reserved_u8_2", "B", 1),
    ("reserved_u8_3", "B", 1),
    ("in_zp", "i", 1),
    ("out_zp", "i", 1),
    ("clamp_min", "i", 1),
    ("clamp_max", "i", 1),
    ("weight_offset", "I", 1),
    ("weight_bytes", "I", 1),
    ("weight_row_stride_bytes", "I", 1),
    ("epilogue_offset", "I", 1),
    ("epilogue_count", "I", 1),
    ("epilogue_record_bytes", "I", 1),
    ("weight_scale_ref", "I", 1),
    ("weight_scale_count", "I", 1),
    ("weight_zp_ref", "I", 1),
    ("weight_zp_count", "I", 1),
    ("in_scale_ref", "I", 1),
    ("out_scale_ref", "I", 1),
)
_GEMM_PARAMS_FORMAT_PARTS: list[str] = []
_GEMM_PARAMS_OFFSETS: dict[str, int] = {}
_GEMM_PARAMS_FIELDS: list[str] = []
_off = 0
for _fname, _ffmt, _frep in _GEMM_PARAMS_FIELD_SPECS:
    _GEMM_PARAMS_OFFSETS[_fname] = _off
    _GEMM_PARAMS_FIELDS.extend([_fname] * _frep)
    _GEMM_PARAMS_FORMAT_PARTS.append(f"{_frep if _frep > 1 else ''}{_ffmt}")
    _off += struct.calcsize("<" + _ffmt) * _frep

GEMM_PARAMS_FMT = "<" + "".join(_GEMM_PARAMS_FORMAT_PARTS)
GEMM_PARAMS_BYTES = struct.calcsize(GEMM_PARAMS_FMT)
GEMM_PARAMS_OFFSETS: Mapping[str, int] = dict(_GEMM_PARAMS_OFFSETS)
assert GEMM_PARAMS_BYTES == 128
assert _off == GEMM_PARAMS_BYTES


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
    epilogue_record_bytes: int = 12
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
        return tuple(name for name, _fmt, _rep in _GEMM_PARAMS_FIELD_SPECS)


def pack_gemm_params(params: GemmParams | Mapping[str, Any]) -> bytes:
    """Pack a ``GemmParams`` record into its deterministic 128-byte representation."""
    rec = params if isinstance(params, GemmParams) else GemmParams(**dict(params))
    return rec.pack()


def unpack_gemm_params(data: bytes | bytearray | memoryview) -> GemmParams:
    """Unpack one 128-byte ``GemmParams`` record."""
    return GemmParams.unpack(data)


# Epilogue Records (12 bytes) ----------------------------------------------------------------------

EPILOGUE_RECORD_BYTES = 12
EPILOGUE_RECORD_FMT = "<iiBbBB"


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


# ConstantsHeader (64 bytes) -----------------------------------------------------------------------

@dataclass(frozen=True)
class ConstantsHeader:
    """64-byte header at the start of the v6 ``CONSTANTS`` section."""

    magic: int = CONSTANTS_MAGIC
    version: int = CONSTANTS_VERSION
    layer_count: int = 0
    weights_offset: int = 0
    weights_size: int = 0
    epilogue_offset: int = 0
    epilogue_size: int = 0
    params_offset: int = 0
    params_size: int = 0
    aux_offset: int = 0
    aux_size: int = 0
    total_size: int = 0
    reserved0: int = 0
    reserved1: int = 0
    reserved2: int = 0
    reserved3: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            CONSTANTS_HEADER_FMT,
            *(int(getattr(self, name)) for name in CONSTANTS_HEADER_FIELDS),
        )

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "ConstantsHeader":
        raw = bytes(data)
        if len(raw) < CONSTANTS_HEADER_BYTES:
            raise ValueError(
                f"ConstantsHeader requires {CONSTANTS_HEADER_BYTES} bytes, got {len(raw)}."
            )
        vals = struct.unpack_from(CONSTANTS_HEADER_FMT, raw, 0)
        return cls(**dict(zip(CONSTANTS_HEADER_FIELDS, vals)))

    def to_dict(self) -> dict[str, int]:
        return {name: int(getattr(self, name)) for name in CONSTANTS_HEADER_FIELDS}


def pack_constants_header(header: ConstantsHeader | Mapping[str, Any]) -> bytes:
    """Pack a deterministic 64-byte ``ConstantsHeader``."""
    rec = header if isinstance(header, ConstantsHeader) else ConstantsHeader(**dict(header))
    raw = rec.pack()
    assert len(raw) == CONSTANTS_HEADER_BYTES
    return raw


def unpack_constants_header(constants: bytes | bytearray | memoryview) -> ConstantsHeader:
    """Unpack and validate the header at the start of a ``CONSTANTS`` byte image."""
    raw = bytes(constants)
    header = ConstantsHeader.unpack(raw)
    if int(header.magic) != CONSTANTS_MAGIC:
        raise ValueError(
            f"Bad CONSTANTS magic 0x{int(header.magic):08X} (expected 0x{CONSTANTS_MAGIC:08X})."
        )
    if int(header.version) != CONSTANTS_VERSION:
        raise ValueError(
            f"Unsupported CONSTANTS layout version {int(header.version)} "
            f"(expected {CONSTANTS_VERSION})."
        )
    total = int(header.total_size)
    if total != len(raw):
        raise ValueError(f"CONSTANTS total_size {total} does not match byte length {len(raw)}.")
    regions = (
        ("weights", int(header.weights_offset), int(header.weights_size)),
        ("epilogue", int(header.epilogue_offset), int(header.epilogue_size)),
        ("params", int(header.params_offset), int(header.params_size)),
        ("aux", int(header.aux_offset), int(header.aux_size)),
    )
    prev_end = CONSTANTS_HEADER_BYTES
    for name, off, size in regions:
        if off < prev_end or off + size > total:
            raise ValueError(
                f"CONSTANTS region {name} [{off},{off + size}) invalid for total {total}."
            )
        prev_end = off + size
    return header


def split_constants_regions(
    constants: bytes | bytearray | memoryview,
) -> dict[str, bytes]:
    """Return ``weights``/``epilogue``/``params``/``aux`` byte slices from CONSTANTS."""
    raw = bytes(constants)
    header = unpack_constants_header(raw)
    return {
        "weights": raw[int(header.weights_offset):int(header.weights_offset) + int(header.weights_size)],
        "epilogue": raw[int(header.epilogue_offset):int(header.epilogue_offset) + int(header.epilogue_size)],
        "params": raw[int(header.params_offset):int(header.params_offset) + int(header.params_size)],
        "aux": raw[int(header.aux_offset):int(header.aux_offset) + int(header.aux_size)],
    }


# Tile Descriptor Template (64 bytes: real hardware `HWTileDesc` / `<16I`) -------------------------

HW_TILE_DESC_BYTES = int(HWTileDesc.SIZE_BYTES)
HW_TILE_DESC_FMT = str(HWTileDesc.STRUCT_FMT)
HW_TILE_DESC_FIELD_NAMES: tuple[str, ...] = (
    "flags",
    "in_base",
    "weight_base",
    "epi_base",
    "out_base",
    "in_row_stride",
    "out_row_stride",
    "k_len",
    "quant_cfg",
    "in2_base",
    "in2_stride",
    "spatial_cfg",
    "window_cfg",
    "pad_zp_cfg",
    "tile_coord",
    "addr_space_cfg",
)
HW_TILE_DESC_OFFSETS: Mapping[str, int] = {
    name: idx * 4 for idx, name in enumerate(HW_TILE_DESC_FIELD_NAMES)
}
assert HW_TILE_DESC_BYTES == 64
assert HW_TILE_DESC_FMT == "<16I"
assert len(HW_TILE_DESC_FIELD_NAMES) == 16

HW_TILE_DESC_OFFSET_FLAGS = HW_TILE_DESC_OFFSETS["flags"]                  # 0
HW_TILE_DESC_OFFSET_IN_BASE = HW_TILE_DESC_OFFSETS["in_base"]              # 4
HW_TILE_DESC_OFFSET_WEIGHT_BASE = HW_TILE_DESC_OFFSETS["weight_base"]      # 8
HW_TILE_DESC_OFFSET_EPI_BASE = HW_TILE_DESC_OFFSETS["epi_base"]            # 12
HW_TILE_DESC_OFFSET_OUT_BASE = HW_TILE_DESC_OFFSETS["out_base"]            # 16
HW_TILE_DESC_OFFSET_IN_ROW_STRIDE = HW_TILE_DESC_OFFSETS["in_row_stride"]  # 20
HW_TILE_DESC_OFFSET_OUT_ROW_STRIDE = HW_TILE_DESC_OFFSETS["out_row_stride"]  # 24
HW_TILE_DESC_OFFSET_K_LEN = HW_TILE_DESC_OFFSETS["k_len"]                  # 28
HW_TILE_DESC_OFFSET_QUANT_CFG = HW_TILE_DESC_OFFSETS["quant_cfg"]          # 32
HW_TILE_DESC_OFFSET_IN2_BASE = HW_TILE_DESC_OFFSETS["in2_base"]            # 36
HW_TILE_DESC_OFFSET_IN2_STRIDE = HW_TILE_DESC_OFFSETS["in2_stride"]        # 40
HW_TILE_DESC_OFFSET_SPATIAL_CFG = HW_TILE_DESC_OFFSETS["spatial_cfg"]      # 44
HW_TILE_DESC_OFFSET_WINDOW_CFG = HW_TILE_DESC_OFFSETS["window_cfg"]        # 48
HW_TILE_DESC_OFFSET_PAD_ZP_CFG = HW_TILE_DESC_OFFSETS["pad_zp_cfg"]        # 52
HW_TILE_DESC_OFFSET_TILE_COORD = HW_TILE_DESC_OFFSETS["tile_coord"]        # 56
HW_TILE_DESC_OFFSET_ADDR_SPACE_CFG = HW_TILE_DESC_OFFSETS["addr_space_cfg"]  # 60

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

# The four 32-bit address operand fields patched by `lp_reloc_t` in R1 GEMM templates.
TILE_TEMPLATE_RELOC_FIELDS: tuple[tuple[str, int], ...] = (
    ("in_base", HW_TILE_DESC_OFFSET_IN_BASE),
    ("weight_base", HW_TILE_DESC_OFFSET_WEIGHT_BASE),
    ("epi_base", HW_TILE_DESC_OFFSET_EPI_BASE),
    ("out_base", HW_TILE_DESC_OFFSET_OUT_BASE),
)

# Deterministic per-buffer-role `AddrSpaceID` mapping for R1 GEMM plans (see module docstring).
BUFFER_ROLE_SPACE_IDS: Mapping[str, int] = {
    "input": int(AddrSpaceID.INPUT),
    "weights": int(AddrSpaceID.WEIGHTS),
    "epilogue": int(AddrSpaceID.LUT),
    "params": int(AddrSpaceID.AUX_KV),
    "arena": int(AddrSpaceID.ARENA),
    "output": int(AddrSpaceID.OUTPUT),
}
UNUSED_SPACE_ID = int(AddrSpaceID.RAW)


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
        raw = struct.pack(HW_TILE_DESC_FMT, *self.to_words())
        assert len(raw) == HW_TILE_DESC_BYTES
        return raw

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "TileTemplate":
        raw = bytes(data)
        if len(raw) != HW_TILE_DESC_BYTES:
            raise ValueError(
                f"TileTemplate (HWTileDesc) must be exactly {HW_TILE_DESC_BYTES} bytes, got {len(raw)}."
            )
        words = struct.unpack(HW_TILE_DESC_FMT, raw)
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
    """Pack the real hardware ``HWTileDesc.addr_space_cfg`` word (``common.pack_addr_space_cfg``)."""
    return int(pack_addr_space_cfg(
        in_space=in_space,
        weight_space=weight_space,
        epi_space=epi_space,
        out_space=out_space,
        in2_space=in2_space,
        lut_space=lut_space,
        irq_fence=irq_fence,
        op_space_id=op_space_id,
        desc_opcode=desc_opcode,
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
    "pack_constants_header",
    "unpack_constants_header",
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
