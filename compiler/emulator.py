#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Bit-exact clean-room Python Golden Tile Emulator for v6 packages (Unit U3 / Phase 4).

The emulator decodes the v6 package wire format itself (PKG_V6 header/section directory,
ExecutionPlan sections, LCP2 CONSTANTS directory, 128-byte OpRecord table, and 64-byte
V6 IO records) using only the Python standard library, numpy, pure shared constants/types
from `litenpu.common`, and its private clean-room math helper module
`litenpu.compiler.emulator_math`.  It never imports compiler plan/layout/pass/emitter/
packer modules, ONNX/GraphIR objects, or shared numerical/packing/geometry helpers.
"""

from dataclasses import dataclass
import struct
import zlib

import numpy as np

from litenpu.common import (
    D2S_FLAG_CRD,
    D2S_FLAG_S2D,
    GATHER_R0_CONST_INDICES,
    GATHER_R0_WEIGHT_TABLE,
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_DIR_STATE_INOUT,
    LITENPU_ALIGN_BYTES,
    LOWBIT_GROUP_SIZES,
    PAD_MODE_EDGE,
    PAD_MODE_REFLECT,
    R0_PAD64_IN2,
    REDUCE_MODE_MAX,
    REDUCE_MODE_MIN,
    SOFTMAX_R0_CAUSAL_MASK,
    SUBFLAG_AXIS_H,
    SUBFLAG_AXIS_W,
    SUBFLAG_DECONV_INTERLEAVE,
    SUBFLAG_IN2_UINT8,
    SUBFLAG_POOL_EXCLUDE_PAD,
    SUBFLAG_PRE_LUT_UINT8,
    SUBFLAG_STRIDED_IN2,
    TRANSPOSE_SUBOP_MAT2D,
    TRANSPOSE_SUBOP_SWAP_MID,
    ChannelEpilogue,
    DType,
    HWFeature,
    HardwareConfig,
    LayerFlags,
    OpType,
)
from litenpu.compiler import _plan_contract_gen as plan_gen
from litenpu.compiler.emulator_math import (
    align_up,
    anti_conflict_row_stride,
    eval_depth_to_space,
    eval_groupnorm_integer,
    eval_layernorm_rows_from_params,
    eval_prelu_integer,
    eval_resize_bilinear_q16,
    eval_rmsnorm_rows_from_params,
    eval_softmax_rows_from_params,
    eval_w4_gemm_from_params,
    eval_where_bytes,
    io_binding_requires_prepack,
    io_binding_storage_bytes,
    is_w4_double_k,
    prepack_io_bytes,
    requantize_int32,
    unpack_int4_nibbles,
    unpack_weights_w4_from_tiles,
    w4_ntile_weight_bytes,
)

# Clean-Room v6 Package Wire Reader ----------------------------------------------------------------
#
# Wire contract constants come only from the generated pure-constants module
# `compiler/_plan_contract_gen.py` (no compiler plan/payload/schema module or shared math import).

LITENPU_OK = plan_gen.LITENPU_OK
LITENPU_ERR_BAD_MAGIC = plan_gen.LITENPU_ERR_BAD_MAGIC
LITENPU_ERR_BAD_ABI = plan_gen.LITENPU_ERR_BAD_ABI
LITENPU_ERR_PKG_TRUNCATED = plan_gen.LITENPU_ERR_PKG_TRUNCATED
LITENPU_ERR_CRC_MISMATCH = plan_gen.LITENPU_ERR_CRC_MISMATCH
LITENPU_ERR_ARENA_TOO_SMALL = plan_gen.LITENPU_ERR_ARENA_TOO_SMALL
LITENPU_ERR_HW_CAPS_MISMATCH = plan_gen.LITENPU_ERR_HW_CAPS_MISMATCH
LITENPU_ERR_UNSUPPORTED_OP = plan_gen.LITENPU_ERR_UNSUPPORTED_OP
LITENPU_ERR_HAL_DMA = plan_gen.LITENPU_ERR_HAL_DMA
LITENPU_ERR_HAL_TIMEOUT = plan_gen.LITENPU_ERR_HAL_TIMEOUT
LITENPU_ERR_BOUNDS = plan_gen.LITENPU_ERR_BOUNDS
LITENPU_ERR_CORE_RESET = plan_gen.LITENPU_ERR_CORE_RESET
LITENPU_ERR_BAD_PACKAGE = plan_gen.LITENPU_ERR_BAD_PACKAGE
LITENPU_ERR_BAD_PLAN = plan_gen.LITENPU_ERR_BAD_PLAN
LITENPU_ERR_PLAN_COUNT = plan_gen.LITENPU_ERR_PLAN_COUNT

_V6_PKG_MAGIC = plan_gen.LP_PKG_V6_MAGIC
_V6_PKG_ABI_VERSION = plan_gen.LP_PKG_V6_ABI_VERSION
_V6_PKG_HEADER_BYTES = plan_gen.LP_PKG_V6_HEADER_BYTES
_V6_PKG_DIRECTORY_OFFSET = plan_gen.LP_PKG_V6_DIRECTORY_OFFSET
_V6_PKG_SECTION_ENTRY_BYTES = plan_gen.LP_SECTION_ENTRY_BYTES
_V6_PKG_ALIGNMENT = plan_gen.LP_PKG_ALIGNMENT
_V6_MAX_SECTIONS = plan_gen.LP_MAX_SECTIONS
_V6_SECTION_EXEC_PLAN = plan_gen.LP_SECTION_ID_EXEC_PLAN
_V6_SECTION_TENSORS = plan_gen.LP_SECTION_ID_TENSORS
_V6_SECTION_STEPS = plan_gen.LP_SECTION_ID_STEPS
_V6_SECTION_BUFFERS = plan_gen.LP_SECTION_ID_BUFFERS
_V6_SECTION_TEMPLATES = plan_gen.LP_SECTION_ID_TEMPLATES
_V6_SECTION_RELOCS = plan_gen.LP_SECTION_ID_RELOCS
_V6_SECTION_NAMES = plan_gen.LP_SECTION_ID_NAMES
_V6_SECTION_CONSTANTS = plan_gen.LP_SECTION_ID_CONSTANTS
_V6_SECTION_IDS = (
    _V6_SECTION_EXEC_PLAN,
    _V6_SECTION_TENSORS,
    _V6_SECTION_STEPS,
    _V6_SECTION_BUFFERS,
    _V6_SECTION_TEMPLATES,
    _V6_SECTION_RELOCS,
    _V6_SECTION_NAMES,
    _V6_SECTION_CONSTANTS,
)
_V6_REQUIRED_SECTIONS = frozenset(
    sid for sid in _V6_SECTION_IDS if sid != _V6_SECTION_NAMES
)
_V6_PLAN_SCHEMA_VERSION = plan_gen.LP_PLAN_SCHEMA_VERSION
_V6_MAX_TENSORS = plan_gen.LP_MAX_TENSORS
_V6_MAX_STEPS = plan_gen.LP_MAX_STEPS
_V6_MAX_BUFFERS = plan_gen.LP_MAX_BUFFERS
_V6_MAX_TEMPLATES = plan_gen.LP_MAX_TEMPLATES
_V6_MAX_RELOCS = plan_gen.LP_MAX_RELOCS
_V6_MAX_NAME_COUNT = plan_gen.LP_MAX_NAME_COUNT
_V6_MAX_NAME_BYTES = plan_gen.LP_MAX_NAME_BYTES
_V6_MAX_NAMES_BYTES = plan_gen.LP_MAX_NAMES_BYTES
_V6_MAX_DIMS = plan_gen.LP_MAX_DIMS
_V6_MAX_SPANS = plan_gen.LP_MAX_SPANS
# Per-step template byte cap matches the updated Phase 4 contract (`max_template_bytes`
# raised from 4096 to 65536 so large ViT projection steps fit in one COMPUTE_HW step).
_V6_MAX_TEMPLATE_BYTES = plan_gen.LP_MAX_TEMPLATE_BYTES
_V6_MAX_TEMPLATES_BYTES = plan_gen.LP_MAX_TEMPLATES_BYTES
_V6_MAX_CONSTANTS_BYTES = plan_gen.LP_MAX_CONSTANTS_BYTES
_V6_MAX_IO = plan_gen.LP_MAX_IO
_V6_MAX_WAITS_PER_STEP = plan_gen.LP_MAX_WAITS_PER_STEP
_V6_MAX_ACCESS_PER_STEP = plan_gen.LP_MAX_ACCESS_PER_STEP
_V6_MAX_TILE_STAGES = plan_gen.LP_MAX_TILE_STAGES
_V6_MAX_STAGE_ACCESS = plan_gen.LP_MAX_STAGE_ACCESS
_V6_MAX_PIPE_DEPTH = plan_gen.LP_MAX_PIPE_DEPTH
_V6_MAX_SOURCE_OPS = plan_gen.LP_MAX_SOURCE_OPS
_V6_HW_TILE_DESC_BYTES = plan_gen.LP_HW_TILE_DESC_BYTES

_V6_HW_GEOMETRY_FMT = "<8IQ"
_V6_HW_GEOMETRY_BYTES = plan_gen.LP_HW_GEOMETRY_BYTES
_V6_PLAN_HEADER_FMT = "<12I8H2I4Q4IQ"
_V6_PLAN_HEADER_BYTES = plan_gen.LP_PLAN_HEADER_BYTES
_V6_SECTION_ENTRY_FMT = "<HHIIIIIQ"
_V6_TENSOR_DESC_BYTES = plan_gen.LP_TENSOR_DESC_BYTES
_V6_TENSOR_TOP_FMT = "<QIIIIIBBBB"
_V6_QUANT_DESC_FMT = "<BBHiIIIIII"
_V6_MEMORY_SPAN_FMT = "<HHIII"
_V6_ACCESS_FMT = "<HBBIII"
_V6_STEP_FMT = "<BBBBHH8I"
_V6_TILE_LOOP_FMT = "<IBBHHH"
_V6_TILE_STAGE_FMT = "<BBHIII"
_V6_BUFFER_SLOT_FMT = "<HHBBHQII"
_V6_RELOC_FMT = "<IH2xIBBH"
_V6_STEP_BYTES = plan_gen.LP_STEP_BYTES
_V6_ACCESS_BYTES = plan_gen.LP_ACCESS_BYTES
_V6_TILE_STAGE_BYTES = plan_gen.LP_TILE_STAGE_BYTES
_V6_BUFFER_SLOT_BYTES = plan_gen.LP_BUFFER_SLOT_BYTES
_V6_RELOC_BYTES = plan_gen.LP_RELOC_BYTES

_V6_LCP2_MAGIC = plan_gen.LP_CONSTANTS_MAGIC
_V6_LCP2_VERSION = plan_gen.LP_CONSTANTS_VERSION
_V6_LCP2_HEADER_BYTES = plan_gen.LP_CONSTANTS_HEADER_BYTES
_V6_LCP2_HEADER_FMT = plan_gen.LP_CONSTANTS_HEADER_FMT
_V6_OP_RECORD_MAGIC = plan_gen.LP_OP_RECORD_MAGIC
_V6_OP_RECORD_VERSION = plan_gen.LP_OP_RECORD_VERSION
_V6_OP_RECORD_BYTES = plan_gen.LP_OP_RECORD_BYTES
_V6_OP_RECORD_USED_BYTES = plan_gen.LP_OP_RECORD_USED_BYTES
_V6_OP_RECORD_FMT = plan_gen.LP_OP_RECORD_FMT
_V6_OP_RECORD_SLOT_NONE = plan_gen.LP_OP_RECORD_SLOT_NONE
_V6_OP_RECORD_SLOT_MAX = plan_gen.LP_OP_RECORD_SLOT_MAX
_V6_IO_RECORD_BYTES = plan_gen.LP_V6_IO_RECORD_BYTES
_V6_IO_RECORD_FMT = plan_gen.LP_V6_IO_RECORD_FMT
_V6_EPILOGUE_RECORD_BYTES = plan_gen.LP_EPILOGUE_RECORD_BYTES

_V6_LAYER_SPACE_IN_ONCHIP = plan_gen.LP_LAYER_SPACE_IN_ONCHIP
_V6_LAYER_SPACE_IN2_ONCHIP = plan_gen.LP_LAYER_SPACE_IN2_ONCHIP
_V6_LAYER_SPACE_OUT_ONCHIP = plan_gen.LP_LAYER_SPACE_OUT_ONCHIP
_V6_VALID_DTYPE_CODES = frozenset(int(dt) for dt in DType)
_V6_VALID_LAYOUT_KINDS = frozenset({
    plan_gen.LP_LAYOUT_KIND_RAW,
    plan_gen.LP_LAYOUT_KIND_PADDED_ROW,
    plan_gen.LP_LAYOUT_KIND_TILED_BLOCKED,
    plan_gen.LP_LAYOUT_KIND_ONCHIP,
})
_V6_VALID_STEP_KINDS = frozenset({
    plan_gen.LP_STEP_KIND_COMPUTE_HW,
    plan_gen.LP_STEP_KIND_COMPUTE_CPU,
    plan_gen.LP_STEP_KIND_COPY_STRIDED,
    plan_gen.LP_STEP_KIND_PAD_TAIL,
    plan_gen.LP_STEP_KIND_TRANSPOSE,
    plan_gen.LP_STEP_KIND_COMPACT_ROWS,
    plan_gen.LP_STEP_KIND_QUANTIZE,
    plan_gen.LP_STEP_KIND_DEQUANTIZE,
    plan_gen.LP_STEP_KIND_SYNC_RANGE,
})
_V6_VALID_ENGINE_IDS = frozenset({
    plan_gen.LP_ENGINE_ID_TILE,
    plan_gen.LP_ENGINE_ID_DMA2D,
    plan_gen.LP_ENGINE_ID_NORM_REDUCE,
    plan_gen.LP_ENGINE_ID_POINTWISE,
    plan_gen.LP_ENGINE_ID_TRANSPOSE,
    plan_gen.LP_ENGINE_ID_CPU,
    plan_gen.LP_ENGINE_ID_SYNC,
})
_V6_VALID_PAYLOAD_KINDS = frozenset({
    plan_gen.LP_PAYLOAD_KIND_NONE,
    plan_gen.LP_PAYLOAD_KIND_GEMM,
})
_V6_VALID_ACCESS_MODES = frozenset({
    plan_gen.LP_ACCESS_MODE_READ,
    plan_gen.LP_ACCESS_MODE_WRITE,
    plan_gen.LP_ACCESS_MODE_RW,
})
_V6_QUANT_MODE_NONE = plan_gen.LP_QUANT_MODE_NONE
_V6_QUANT_MODE_PER_TENSOR_AFFINE = plan_gen.LP_QUANT_MODE_PER_TENSOR_AFFINE
_V6_QUANT_MODE_PER_TENSOR_SYM = plan_gen.LP_QUANT_MODE_PER_TENSOR_SYM
_V6_QUANT_MODE_PER_CHANNEL_SYM = plan_gen.LP_QUANT_MODE_PER_CHANNEL_SYM
_V6_QUANT_MODE_GROUP_SYM = plan_gen.LP_QUANT_MODE_GROUP_SYM
_V6_VALID_QUANT_MODES = frozenset({
    _V6_QUANT_MODE_NONE,
    _V6_QUANT_MODE_PER_TENSOR_AFFINE,
    _V6_QUANT_MODE_PER_TENSOR_SYM,
    _V6_QUANT_MODE_PER_CHANNEL_SYM,
    _V6_QUANT_MODE_GROUP_SYM,
})
_V6_VALID_BUFFER_OWNERS = frozenset({
    plan_gen.LP_BUFFER_OWNER_UNSPECIFIED,
    plan_gen.LP_BUFFER_OWNER_WEIGHTS,
    plan_gen.LP_BUFFER_OWNER_ARENA,
    plan_gen.LP_BUFFER_OWNER_INPUT,
    plan_gen.LP_BUFFER_OWNER_OUTPUT,
    plan_gen.LP_BUFFER_OWNER_CONSTANT,
    plan_gen.LP_BUFFER_OWNER_SCRATCH,
})
_V6_RELOC32_OFFSETS = frozenset(plan_gen.LP_HW_TILE_DESC_RELOC32_OFFSETS)
_V6_RELOC32_FIELD_OFFSETS = _V6_RELOC32_OFFSETS

# Clean-room 64-byte hardware tile descriptor wire bitfield constants (matches RTL / v6 wire spec).
_V6_HWD_WORDS = _V6_HW_TILE_DESC_BYTES // plan_gen.LP_HW_TILE_DESC_WORD_BYTES
_V6_HWD_STRUCT = struct.Struct("<" + "I" * _V6_HWD_WORDS)
_V6_HWD_OP_MODE_SHIFT = 3
_V6_HWD_OP_MODE_MASK = 0x1F
_V6_HWD_OP_MODE_DMA_2D_OP = 7
_V6_HWD_DMA_SUBMODE_SHIFT = 0
_V6_HWD_DMA_SUBMODE_MASK = 0xFF
_V6_HWD_DMA_SUBMODE_COPY_2D = 0
_V6_HWD_SPATIAL_ROWS_MASK = 0xFFFF
_V6_HWD_SPACE_MASK = 0x7
_V6_HWD_SPACE_ARENA = 2
_V6_HWD_SPACE_INPUT = 3
_V6_HWD_SPACE_OUTPUT = 4
_V6_HWD_SPACE_ONCHIP = 7
_V6_HWD_IN_SPACE_SHIFT = 0
_V6_HWD_OUT_SPACE_SHIFT = 9
_V6_HWD_IN2_SPACE_SHIFT = 12
_V6_HWD_LUT_SPACE_SHIFT = 15
_V6_HWD_QUANT_TILE_BLOCKED_IN_BIT = 1 << 26
_V6_HWD_MAX_STREAM_ROWS = 32768
_V6_SLOT_INPUT = 0
_V6_SLOT_ARENA = 4
_V6_SLOT_OUTPUT = 5
_V6_SLOT_ARENA_DDR = 6


def _v6_decode_hwd_desc(raw: bytes) -> dict[str, int]:
    """Decode one 64-byte hardware tile descriptor word-by-word without external helpers."""
    words = _V6_HWD_STRUCT.unpack(raw)
    flags_w = int(words[0])
    quant_w = int(words[8])
    spatial_w = int(words[11])
    window_w = int(words[12])
    addr_w = int(words[15])
    return {
        "flags": flags_w,
        "in_base": int(words[1]),
        "weight_base": int(words[2]),
        "epi_base": int(words[3]),
        "out_base": int(words[4]),
        "in_row_stride": int(words[5]),
        "out_row_stride": int(words[6]),
        "k_len": int(words[7]),
        "quant_cfg": quant_w,
        "in2_base": int(words[9]),
        "in2_stride": int(words[10]),
        "spatial_cfg": spatial_w,
        "window_cfg": window_w,
        "pad_zp_cfg": int(words[13]),
        "tile_coord": int(words[14]),
        "addr_space_cfg": addr_w,
        "opcode": (addr_w >> plan_gen.LP_HW_TILE_DESC_OPCODE_SHIFT) & plan_gen.LP_HW_TILE_DESC_OPCODE_MASK,
        "op_space_id": (
            (addr_w >> plan_gen.LP_HW_TILE_DESC_OP_SPACE_ID_SHIFT)
            & plan_gen.LP_HW_TILE_DESC_OP_SPACE_ID_MASK
        ),
        "op_mode": (flags_w >> _V6_HWD_OP_MODE_SHIFT) & _V6_HWD_OP_MODE_MASK,
        "dma_submode": (window_w >> _V6_HWD_DMA_SUBMODE_SHIFT) & _V6_HWD_DMA_SUBMODE_MASK,
        "stream_rows": spatial_w & _V6_HWD_SPATIAL_ROWS_MASK,
        "in_space": (addr_w >> _V6_HWD_IN_SPACE_SHIFT) & _V6_HWD_SPACE_MASK,
        "out_space": (addr_w >> _V6_HWD_OUT_SPACE_SHIFT) & _V6_HWD_SPACE_MASK,
        "in2_space": (addr_w >> _V6_HWD_IN2_SPACE_SHIFT) & _V6_HWD_SPACE_MASK,
        "lut_space": (addr_w >> _V6_HWD_LUT_SPACE_SHIFT) & _V6_HWD_SPACE_MASK,
        "tile_blocked_in": 1 if (quant_w & _V6_HWD_QUANT_TILE_BLOCKED_IN_BIT) else 0,
    }


class V6PackageError(ValueError):
    """Deterministic v6 package parse/validation failure carrying a numeric contract code."""

    def __init__(self, code: int, message: str, **details):
        super().__init__(str(message))
        self.code = int(code)
        self.message = str(message)
        self.details = dict(details)


def _v6_fail(code: int, message: str, **details):
    raise V6PackageError(code, message, **details)


def _v6_crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _v6_fnv1a64(data: bytes) -> int:
    h = plan_gen.LP_HW_GEOMETRY_HASH_FNV1A64_OFFSET_BASIS
    prime = plan_gen.LP_HW_GEOMETRY_HASH_FNV1A64_PRIME
    for byte in data:
        h ^= int(byte)
        h = (h * prime) & 0xFFFFFFFFFFFFFFFF
    return h


def _v6_hw_geometry_hash(fields: tuple[int, ...]) -> int:
    field_count = len(plan_gen.LP_HW_GEOMETRY_FIELDS)
    return _v6_fnv1a64(struct.pack(
        f"<{field_count}I",
        *[int(v) & 0xFFFFFFFF for v in fields[:field_count]],
    ))


@dataclass(frozen=True)
class _HwGeometryView:
    tile_m: int
    tile_n: int
    tile_k: int
    simd_k: int
    lanes_n: int
    dma_bus_width: int
    onchip_arena_bytes: int
    reserved: int = 0
    hash: int = 0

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


@dataclass(frozen=True)
class _SectionEntryView:
    section_id: int
    flags: int
    offset: int
    size: int
    alignment: int
    crc32: int
    reserved: int
    hash: int


@dataclass(frozen=True)
class _PkgV6HeaderView:
    magic: int
    abi_version: int
    header_size: int
    total_size: int
    section_count: int
    flags: int
    required_features: int
    payload_crc32: int
    hw_geometry: _HwGeometryView
    directory_offset: int
    directory_entry_size: int
    reserved: tuple[int, ...]


@dataclass(frozen=True)
class _PlanHeaderView:
    schema_version: int
    flags: int
    tensor_count: int
    step_count: int
    buffer_count: int
    template_count: int
    reloc_count: int
    name_count: int
    waits_count: int
    access_count: int
    stage_count: int
    num_io: int
    tensor_section_id: int
    step_section_id: int
    buffer_section_id: int
    template_section_id: int
    reloc_section_id: int
    name_section_id: int
    constant_section_id: int
    exec_plan_section_id: int
    num_inputs: int
    num_outputs: int
    total_arena_bytes: int
    total_onchip_bytes: int
    constant_bytes: int
    workspace_bytes: int
    max_pipe_depth: int
    tile_count_total: int
    diagnostics_flags: int
    source_op_count: int
    reserved: int


@dataclass(frozen=True)
class _ConstantsHeaderView:
    magic: int
    version: int
    record_count: int
    weights_offset: int
    weights_size: int
    epilogue_offset: int
    epilogue_size: int
    params_offset: int
    params_size: int
    aux_offset: int
    aux_size: int
    op_records_offset: int
    op_records_size: int
    io_records_offset: int
    io_records_size: int
    total_size: int


@dataclass(frozen=True)
class _TensorView:
    offset_bytes: int
    row_stride_bytes: int
    valid_m: int
    valid_n: int
    valid_k: int
    dtype: int
    layout_kind: int
    ndim: int
    quant_mode: int
    zero_point: int
    flags: int
    source_op_index: int
    name_ref: int
    dims: tuple[int, ...]
    elem_strides: tuple[int, ...]
    byte_strides: tuple[int, ...]
    spans: tuple[tuple[int, int, int, int, int], ...]


@dataclass(frozen=True)
class _BufferView:
    slot: int
    flags: int
    owner_class: int
    copies: int
    size: int
    alignment: int
    reserved0: int
    reserved1: int


@dataclass(frozen=True)
class _StepView:
    kind: int
    engine_id: int
    flags: int
    payload_kind: int
    source_op_index: int
    name_ref: int
    waits_on: tuple[int, ...]
    access: tuple[tuple[int, int, int, int, int, int], ...]
    payload_offset: int
    payload_size: int
    template_offset: int
    template_size: int
    tile_count: int
    pipe_depth: int
    stages: tuple[tuple[int, int, int, int], ...]
    reserved: int

    @property
    def tile_loop_active(self) -> bool:
        return int(self.tile_count) != 0 or int(self.pipe_depth) != 0 or len(self.stages) != 0


@dataclass(frozen=True)
class _RelocView:
    template_byte_offset: int
    bo_slot: int
    bo_byte_offset: int
    width: int
    kind: int
    flags: int


@dataclass(frozen=True)
class _IoView:
    direction: int
    dtype: int
    zp: int
    ndim: int
    arena_offset: int
    byte_size: int
    row_stride_bytes: int
    scale: float
    shape0: int
    shape1: int
    shape2: int
    shape3: int
    name: str
    layout: int
    prepack_kind: int
    prepack_pad_value: int
    prepack_flags: int


class _LayerView:
    """Internal OpRecord-backed layer view with legacy `LayerDesc`-compatible attributes."""

    def __init__(
        self,
        *,
        op_type: int,
        act_type: int,
        in_dtype: int,
        w_dtype: int,
        out_dtype: int,
        flags: int,
        in_h: int,
        in_w: int,
        in_c: int,
        out_h: int,
        out_w: int,
        out_c: int,
        m_padded: int,
        n_padded: int,
        k_padded: int,
        kernel_packed: int,
        in_arena_off: int,
        in2_arena_off: int,
        out_arena_off: int,
        weight_pkg_off: int,
        epilogue_pkg_off: int,
        pads_packed: int,
        clamp_min: int,
        clamp_max: int,
        in_zp: int,
        out_zp: int,
        reserved0: int,
        reserved1: int,
        reserved2: int,
        reserved3: int,
        reserved4: int,
        reserved5: int,
        input_slot: int = 0,
        input2_slot: int = _V6_OP_RECORD_SLOT_NONE,
        output_slot: int = 0,
        weight_slot: int = 0,
        epilogue_slot: int = 0,
        reserved_slot: int = 0,
        reserved_u16: int = 0,
    ) -> None:
        self.op_type = int(op_type)
        self.act_type = int(act_type)
        self.in_dtype = int(in_dtype)
        self.w_dtype = int(w_dtype)
        self.out_dtype = int(out_dtype)
        self.flags = int(flags)
        self.in_h = int(in_h)
        self.in_w = int(in_w)
        self.in_c = int(in_c)
        self.out_h = int(out_h)
        self.out_w = int(out_w)
        self.out_c = int(out_c)
        self.m_padded = int(m_padded)
        self.n_padded = int(n_padded)
        self.k_padded = int(k_padded)
        self.kernel_packed = int(kernel_packed)
        self.in_arena_off = int(in_arena_off)
        self.in2_arena_off = int(in2_arena_off)
        self.out_arena_off = int(out_arena_off)
        self.weight_pkg_off = int(weight_pkg_off)
        self.epilogue_pkg_off = int(epilogue_pkg_off)
        self.pads_packed = int(pads_packed)
        self.clamp_min = int(clamp_min)
        self.clamp_max = int(clamp_max)
        self.in_zp = int(in_zp)
        self.out_zp = int(out_zp)
        self.reserved0 = int(reserved0)
        self.reserved1 = int(reserved1)
        self.reserved2 = int(reserved2)
        self.reserved3 = int(reserved3)
        self.reserved4 = int(reserved4)
        self.reserved5 = int(reserved5)
        self.input_slot = int(input_slot)
        self.input2_slot = int(input2_slot)
        self.output_slot = int(output_slot)
        self.weight_slot = int(weight_slot)
        self.epilogue_slot = int(epilogue_slot)
        self.reserved_slot = int(reserved_slot)
        self.reserved_u16 = int(reserved_u16)

    @property
    def param0(self) -> int:
        return self.reserved0

    @property
    def param1(self) -> int:
        return self.reserved1

    @property
    def param2(self) -> int:
        return self.reserved2

    @property
    def param3(self) -> int:
        return self.reserved3

    @property
    def param4(self) -> int:
        return self.reserved4

    @property
    def param5(self) -> int:
        return self.reserved5

    @property
    def out_dtype_code(self) -> int:
        return self.out_dtype & 0xFF

    @property
    def quant_scheme_code(self) -> int:
        return (self.out_dtype >> 8) & 0x07

    @property
    def in_onchip(self) -> bool:
        return (self.out_dtype & _V6_LAYER_SPACE_IN_ONCHIP) != 0

    @property
    def in2_onchip(self) -> bool:
        return (self.out_dtype & _V6_LAYER_SPACE_IN2_ONCHIP) != 0

    @property
    def out_onchip(self) -> bool:
        return (self.out_dtype & _V6_LAYER_SPACE_OUT_ONCHIP) != 0

    @property
    def in2_dtype_code(self) -> int:
        return int(DType.UINT8) if (self.reserved5 & int(SUBFLAG_IN2_UINT8)) else int(DType.INT8)

    @property
    def in_zp_val(self) -> int:
        return _v6_from_s8_for_dtype(self.in_zp, self.in_dtype)

    @property
    def out_zp_val(self) -> int:
        return _v6_from_s8_for_dtype(self.out_zp, self.out_dtype_code)

    @property
    def in2_zp_val(self) -> int:
        return _v6_from_s8_for_dtype(self.reserved2, self.in2_dtype_code)

    @property
    def aux_u16(self) -> int:
        return (self.reserved3 & 0xFF) | ((self.reserved4 & 0xFF) << 8)

    def unpack_kernel(self) -> tuple[int, int, int, int]:
        kh = (int(self.kernel_packed) >> 12) & 0xF
        kw = (int(self.kernel_packed) >> 8) & 0xF
        sh = (int(self.kernel_packed) >> 4) & 0xF
        sw = int(self.kernel_packed) & 0xF
        if int(self.op_type) in (
            int(OpType.CONV2D),
            int(OpType.DEPTHWISE_CONV2D),
            int(OpType.MAXPOOL2D),
            int(OpType.AVGPOOL2D),
        ):
            hi = int(self.reserved1) & 0xFF
            kh |= ((hi >> 7) & 1) << 4
            kw |= ((hi >> 6) & 1) << 4
            sh |= ((hi >> 5) & 1) << 4
            sw |= ((hi >> 4) & 1) << 4
        return kh, kw, sh, sw

    def __repr__(self) -> str:
        return (
            f"_LayerView(op_type={self.op_type}, flags={self.flags}, "
            f"in=({self.in_h},{self.in_w},{self.in_c}), out=({self.out_h},{self.out_w},{self.out_c}), "
            f"padded=({self.m_padded},{self.n_padded},{self.k_padded}))"
        )


class _HeaderView:
    """Neutral v6 compatibility view synthesized from the v6 plan/constants metadata."""

    def __init__(
        self,
        *,
        flags: int,
        num_layers: int,
        arena_bytes: int,
        input_offset: int,
        input_bytes: int,
        output_offset: int,
        output_bytes: int,
        tile_m: int,
        tile_n: int,
        tile_k: int,
        reserved_u8: int,
        input_dtype: int,
        output_dtype: int,
        input_zp: int,
        output_zp: int,
        weights_offset: int,
        weights_bytes: int,
        epilogue_offset: int,
        epilogue_bytes: int,
        payload_crc32: int,
        required_onchip_bytes: int,
        required_onchip_kb: int,
        onchip_arena_bytes: int,
        required_features_mask: int,
        constants_offset: int,
        constants_bytes: int,
    ) -> None:
        self.magic = _V6_PKG_MAGIC
        self.abi_version = _V6_PKG_ABI_VERSION
        self.flags = int(flags) & 0xFFFFFFFF
        self.num_layers = int(num_layers)
        self.arena_bytes = int(arena_bytes)
        self.input_offset = int(input_offset)
        self.input_bytes = int(input_bytes)
        self.output_offset = int(output_offset)
        self.output_bytes = int(output_bytes)
        self.tile_m = int(tile_m)
        self.tile_n = int(tile_n)
        self.tile_k = int(tile_k)
        self.reserved_u8 = int(reserved_u8) & 0xFF
        self.input_dtype = int(input_dtype)
        self.output_dtype = int(output_dtype)
        self.input_zp = int(input_zp)
        self.output_zp = int(output_zp)
        self.weights_offset = int(weights_offset)
        self.weights_bytes = int(weights_bytes)
        self.epilogue_offset = int(epilogue_offset)
        self.epilogue_bytes = int(epilogue_bytes)
        self.payload_crc32 = int(payload_crc32)
        self.layers_offset = _V6_PKG_HEADER_BYTES
        self.required_onchip_bytes = int(required_onchip_bytes)
        self.required_onchip_kb = int(required_onchip_kb)
        self.onchip_arena_bytes = int(onchip_arena_bytes)
        self.required_features_mask = int(required_features_mask) & 0xFF
        self.constants_offset = int(constants_offset)
        self.constants_bytes = int(constants_bytes)

    @property
    def required_features(self) -> HWFeature:
        return HWFeature.parse(self.required_features_mask)

    @property
    def simd_k(self) -> int:
        return (self.flags >> 8) & 0xFF

    @property
    def num_io_bindings(self) -> int:
        return int(self.reserved_u8) & 0xFF

    def __repr__(self) -> str:
        return (
            f"_HeaderView(abi_version={self.abi_version}, num_layers={self.num_layers}, "
            f"arena_bytes={self.arena_bytes}, tile=({self.tile_m},{self.tile_n},{self.tile_k}), "
            f"weights_offset={self.weights_offset}, epilogue_offset={self.epilogue_offset})"
        )


@dataclass(frozen=True)
class _ParsedV6Package:
    pkg_header: _PkgV6HeaderView
    hw_geometry: _HwGeometryView
    section_entries: tuple[_SectionEntryView, ...]
    sections: dict[int, bytes]
    plan_header: _PlanHeaderView
    tensors: tuple[_TensorView, ...]
    steps: tuple[_StepView, ...]
    buffers: tuple[_BufferView, ...]
    relocs: tuple[_RelocView, ...]
    names: tuple[str, ...]
    templates: bytes
    constants: bytes
    constants_header: _ConstantsHeaderView
    op_record_views: tuple[_LayerView, ...]
    io_bindings: tuple[_IoView, ...]
    weights_mv: memoryview
    epilogue_mv: memoryview


def _v6_from_s8_for_dtype(val: int, dt_code: int) -> int:
    if (int(dt_code) & 0xFF) == int(DType.UINT8):
        return int(val) & 0xFF
    return _s8_from_byte(val)


def _v6_parse_u32_section(data: bytes, fmt: str, size: int, name: str) -> tuple[int, ...]:
    if len(data) % size != 0:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            f"{name} length {len(data)} is not a multiple of {size}",
            section=name,
            size=len(data),
        )
    count = len(data) // size
    if count == 0:
        return ()
    return tuple(int(v) for v in struct.unpack_from(f"<{count}{fmt}", data, 0))


def _unpack_pads(pads_packed: int) -> tuple[int, int, int, int]:
    pad_t = (pads_packed >> 24) & 0xFF
    pad_l = (pads_packed >> 16) & 0xFF
    pad_b = (pads_packed >> 8) & 0xFF
    pad_r = pads_packed & 0xFF
    return pad_t, pad_l, pad_b, pad_r


def _s8_from_byte(val: int) -> int:
    b = int(val) & 0xFF
    return b - 256 if b >= 128 else b


def _np_dt(dt_code: int) -> np.dtype:
    code = int(dt_code) & 0xFF
    if code == int(DType.UINT8):
        return np.dtype(np.uint8)
    if code == int(DType.INT32):
        return np.dtype(np.int32)
    return np.dtype(np.int8)


# Clean-Room v6 Package Parser ---------------------------------------------------------------------

def _v6_parse_hw_geometry(raw: bytes) -> _HwGeometryView:
    vals = struct.unpack_from(_V6_HW_GEOMETRY_FMT, raw, plan_gen.LP_HW_GEOMETRY_OFFSET_TILE_M)
    tile_m, tile_n, tile_k, simd_k, lanes_n, dma_bus_width, onchip_arena_bytes, reserved = vals[:8]
    stored_hash = int(vals[8])
    if int(reserved) != 0:
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, "hw_geometry reserved field must be zero")
    computed_hash = _v6_hw_geometry_hash(
        (tile_m, tile_n, tile_k, simd_k, lanes_n, dma_bus_width, onchip_arena_bytes)
    )
    if stored_hash != computed_hash:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            f"hw_geometry hash mismatch: stored 0x{stored_hash:016X} computed 0x{computed_hash:016X}",
            stored_hash=stored_hash,
            computed_hash=computed_hash,
        )
    return _HwGeometryView(
        tile_m=int(tile_m),
        tile_n=int(tile_n),
        tile_k=int(tile_k),
        simd_k=int(simd_k),
        lanes_n=int(lanes_n),
        dma_bus_width=int(dma_bus_width),
        onchip_arena_bytes=int(onchip_arena_bytes),
        reserved=int(reserved),
        hash=stored_hash,
    )


def _v6_parse_section_entries(raw: bytes, pkg_header: _PkgV6HeaderView) -> tuple[_SectionEntryView, ...]:
    dir_offset = int(pkg_header.directory_offset)
    entry_size = int(pkg_header.directory_entry_size)
    section_count = int(pkg_header.section_count)
    total_size = int(pkg_header.total_size)
    dir_end = dir_offset + section_count * entry_size
    if dir_end > total_size:
        _v6_fail(
            LITENPU_ERR_BOUNDS,
            f"section directory end {dir_end} exceeds package total_size {total_size}",
            directory_end=dir_end,
            total_size=total_size,
        )
    entries: list[_SectionEntryView] = []
    for idx in range(section_count):
        off = dir_offset + idx * entry_size
        vals = struct.unpack_from(_V6_SECTION_ENTRY_FMT, raw, off)
        sid, flags, sec_off, sec_size, alignment, crc, reserved, fnv_hash = vals
        if int(reserved) != 0:
            _v6_fail(LITENPU_ERR_BAD_PACKAGE, "section entry reserved must be zero", index=idx)
        if int(flags) & ~1:
            _v6_fail(
                LITENPU_ERR_BAD_PACKAGE,
                "section entry has unknown flag bits",
                index=idx,
                flags=int(flags),
            )
        align = int(alignment)
        if align == 0 or (align & (align - 1)) != 0:
            _v6_fail(
                LITENPU_ERR_BAD_PACKAGE,
                f"section entry alignment {align} is not a positive power of two",
                index=idx,
            )
        if align > _V6_PKG_ALIGNMENT:
            _v6_fail(
                LITENPU_ERR_BAD_PACKAGE,
                f"section entry alignment {align} exceeds package alignment {_V6_PKG_ALIGNMENT}",
                index=idx,
            )
        if int(sec_off) < dir_end:
            _v6_fail(
                LITENPU_ERR_BOUNDS,
                f"section offset {sec_off} overlaps header/directory (< {dir_end})",
                index=idx,
                offset=int(sec_off),
                directory_end=dir_end,
            )
        if (int(sec_off) % align) != 0:
            _v6_fail(
                LITENPU_ERR_BAD_PACKAGE,
                f"section offset {sec_off} is not aligned to {align}",
                index=idx,
                offset=int(sec_off),
                alignment=align,
            )
        if int(sec_off) + int(sec_size) > total_size:
            _v6_fail(
                LITENPU_ERR_BOUNDS,
                f"section [{sec_off},{int(sec_off) + int(sec_size)}) exceeds total_size {total_size}",
                index=idx,
                offset=int(sec_off),
                size=int(sec_size),
                total_size=total_size,
            )
        if int(sid) not in _V6_SECTION_IDS:
            _v6_fail(
                LITENPU_ERR_BAD_PACKAGE,
                f"unsupported section_id {int(sid)}",
                index=idx,
                section_id=int(sid),
            )
        entries.append(
            _SectionEntryView(
                section_id=int(sid),
                flags=int(flags),
                offset=int(sec_off),
                size=int(sec_size),
                alignment=align,
                crc32=int(crc),
                reserved=int(reserved),
                hash=int(fnv_hash),
            )
        )

    exec_plan_entries = [e for e in entries if e.section_id == _V6_SECTION_EXEC_PLAN]
    if len(exec_plan_entries) != 1:
        _v6_fail(
            LITENPU_ERR_PLAN_COUNT,
            f"v6 package must contain exactly one EXEC_PLAN section, found {len(exec_plan_entries)}",
            exec_plan_count=len(exec_plan_entries),
        )
    seen_ids: dict[int, int] = {}
    for idx, entry in enumerate(entries):
        if entry.section_id in seen_ids:
            _v6_fail(
                LITENPU_ERR_BAD_PACKAGE,
                f"duplicate section_id {entry.section_id}",
                section_id=entry.section_id,
                first_index=seen_ids[entry.section_id],
                second_index=idx,
            )
        seen_ids[entry.section_id] = idx
    missing = sorted(_V6_REQUIRED_SECTIONS - set(seen_ids))
    if missing:
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, f"missing required v6 sections: {missing}", missing=missing)
    nonempty = sorted(
        (e.offset, e.offset + e.size, e.section_id) for e in entries if e.size > 0
    )
    for pos in range(1, len(nonempty)):
        prev_off, prev_end, prev_id = nonempty[pos - 1]
        cur_off, cur_end, cur_id = nonempty[pos]
        if cur_off < prev_end:
            _v6_fail(
                LITENPU_ERR_BAD_PACKAGE,
                f"overlapping sections {prev_id} [{prev_off},{prev_end}) and "
                f"{cur_id} [{cur_off},{cur_end})",
                section_a=prev_id,
                section_b=cur_id,
            )
    return tuple(entries)


def _v6_parse_plan_header(exec_plan_payload: bytes) -> _PlanHeaderView:
    if len(exec_plan_payload) != _V6_PLAN_HEADER_BYTES:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            f"EXEC_PLAN payload must be {_V6_PLAN_HEADER_BYTES} bytes, got {len(exec_plan_payload)}",
            size=len(exec_plan_payload),
        )
    vals = struct.unpack(_V6_PLAN_HEADER_FMT, exec_plan_payload)
    header = _PlanHeaderView(
        schema_version=int(vals[0]),
        flags=int(vals[1]),
        tensor_count=int(vals[2]),
        step_count=int(vals[3]),
        buffer_count=int(vals[4]),
        template_count=int(vals[5]),
        reloc_count=int(vals[6]),
        name_count=int(vals[7]),
        waits_count=int(vals[8]),
        access_count=int(vals[9]),
        stage_count=int(vals[10]),
        num_io=int(vals[11]),
        tensor_section_id=int(vals[12]),
        step_section_id=int(vals[13]),
        buffer_section_id=int(vals[14]),
        template_section_id=int(vals[15]),
        reloc_section_id=int(vals[16]),
        name_section_id=int(vals[17]),
        constant_section_id=int(vals[18]),
        exec_plan_section_id=int(vals[19]),
        num_inputs=int(vals[20]),
        num_outputs=int(vals[21]),
        total_arena_bytes=int(vals[22]),
        total_onchip_bytes=int(vals[23]),
        constant_bytes=int(vals[24]),
        workspace_bytes=int(vals[25]),
        max_pipe_depth=int(vals[26]),
        tile_count_total=int(vals[27]),
        diagnostics_flags=int(vals[28]),
        source_op_count=int(vals[29]),
        reserved=int(vals[30]),
    )
    if header.schema_version != _V6_PLAN_SCHEMA_VERSION:
        _v6_fail(
            LITENPU_ERR_BAD_PLAN,
            f"unsupported plan schema_version {header.schema_version}",
            schema_version=header.schema_version,
        )
    if header.flags != 0:
        _v6_fail(
            LITENPU_ERR_BAD_PLAN,
            "plan header flags must be zero",
            flags=header.flags,
        )
    if (
        header.tensor_section_id != _V6_SECTION_TENSORS
        or header.step_section_id != _V6_SECTION_STEPS
        or header.buffer_section_id != _V6_SECTION_BUFFERS
        or header.template_section_id != _V6_SECTION_TEMPLATES
        or header.reloc_section_id != _V6_SECTION_RELOCS
        or header.name_section_id != _V6_SECTION_NAMES
        or header.constant_section_id != _V6_SECTION_CONSTANTS
        or header.exec_plan_section_id != _V6_SECTION_EXEC_PLAN
    ):
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, "plan header section id mismatch")
    if header.reserved != 0:
        _v6_fail(LITENPU_ERR_BAD_PLAN, "plan header reserved must be zero")
    limit_checks = (
        ("tensor_count", header.tensor_count, _V6_MAX_TENSORS),
        ("step_count", header.step_count, _V6_MAX_STEPS),
        ("buffer_count", header.buffer_count, _V6_MAX_BUFFERS),
        ("template_count", header.template_count, _V6_MAX_TEMPLATES),
        ("reloc_count", header.reloc_count, _V6_MAX_RELOCS),
        ("name_count", header.name_count, _V6_MAX_NAME_COUNT),
        ("waits_count", header.waits_count, _V6_MAX_STEPS * _V6_MAX_WAITS_PER_STEP),
        (
            "access_count",
            header.access_count,
            _V6_MAX_STEPS * (_V6_MAX_ACCESS_PER_STEP + _V6_MAX_TILE_STAGES * _V6_MAX_STAGE_ACCESS),
        ),
        ("stage_count", header.stage_count, _V6_MAX_STEPS * _V6_MAX_TILE_STAGES),
    )
    for field_name, value, maximum in limit_checks:
        if int(value) > int(maximum):
            _v6_fail(
                LITENPU_ERR_BAD_PACKAGE,
                f"plan header {field_name} {value} exceeds limit {maximum}",
                field=field_name,
                value=int(value),
                limit=int(maximum),
            )
    if header.num_io > _V6_MAX_IO:
        _v6_fail(LITENPU_ERR_BAD_PLAN, f"plan header num_io {header.num_io} exceeds LP_MAX_IO")
    if header.num_inputs + header.num_outputs > _V6_MAX_IO:
        _v6_fail(LITENPU_ERR_BAD_PLAN, "plan header num_inputs+num_outputs exceeds LP_MAX_IO")
    if header.source_op_count > _V6_MAX_SOURCE_OPS + 1:
        _v6_fail(LITENPU_ERR_BAD_PLAN, "plan header source_op_count exceeds LP_MAX_SOURCE_OPS")
    return header


def _v6_parse_buffers(data: bytes, count: int) -> tuple[_BufferView, ...]:
    if count > _V6_MAX_BUFFERS:
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, "buffer_count exceeds LP_MAX_BUFFERS", count=count)
    if len(data) != count * _V6_BUFFER_SLOT_BYTES:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            "BUFFERS section size does not match buffer_count",
            count=count,
            size=len(data),
        )
    out: list[_BufferView] = []
    for idx in range(count):
        off = idx * _V6_BUFFER_SLOT_BYTES
        slot, flags, owner_class, copies, reserved0, size, alignment, reserved1 = struct.unpack_from(
            _V6_BUFFER_SLOT_FMT, data, off
        )
        if int(slot) != idx:
            _v6_fail(
                LITENPU_ERR_BAD_PLAN,
                f"buffer slot {slot} at index {idx} must use sequential slot == index",
                index=idx,
                slot=int(slot),
            )
        if int(copies) < 1:
            _v6_fail(LITENPU_ERR_BAD_PLAN, f"buffer slot {idx} copies must be >= 1", slot=idx)
        if int(owner_class) not in _V6_VALID_BUFFER_OWNERS:
            _v6_fail(
                LITENPU_ERR_BAD_PLAN,
                f"buffer slot {idx} has unknown owner_class {int(owner_class)}",
                slot=idx,
            )
        if int(alignment) != 0 and (int(alignment) & (int(alignment) - 1)) != 0:
            _v6_fail(
                LITENPU_ERR_BAD_PLAN,
                f"buffer slot {idx} alignment must be power of two",
                slot=idx,
            )
        if int(flags) != 0:
            _v6_fail(
                LITENPU_ERR_BAD_PLAN,
                f"buffer slot {idx} flags must be zero",
                slot=idx,
                flags=int(flags),
            )
        if int(reserved0) != 0 or int(reserved1) != 0:
            _v6_fail(LITENPU_ERR_BAD_PLAN, f"buffer slot {idx} reserved fields must be zero", slot=idx)
        out.append(
            _BufferView(
                slot=int(slot),
                flags=int(flags),
                owner_class=int(owner_class),
                copies=int(copies),
                size=int(size),
                alignment=int(alignment),
                reserved0=int(reserved0),
                reserved1=int(reserved1),
            )
        )
    return tuple(out)


def _v6_parse_names(data: bytes, count: int) -> tuple[str, ...]:
    if count > _V6_MAX_NAME_COUNT:
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, "name_count exceeds LP_MAX_NAME_COUNT", count=count)
    if len(data) > _V6_MAX_NAMES_BYTES:
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, "NAMES section exceeds LP_MAX_NAMES_BYTES", size=len(data))
    names: list[str] = []
    offset = 0
    for idx in range(count):
        if offset + 4 > len(data):
            _v6_fail(
                LITENPU_ERR_BAD_PACKAGE,
                "NAMES section truncated in length prefix",
                index=idx,
                offset=offset,
            )
        (length,) = struct.unpack_from("<I", data, offset)
        offset += 4
        if length > _V6_MAX_NAME_BYTES:
            _v6_fail(
                LITENPU_ERR_BAD_PACKAGE,
                "NAMES entry exceeds LP_MAX_NAME_BYTES",
                index=idx,
                length=int(length),
            )
        if offset + length > len(data):
            _v6_fail(
                LITENPU_ERR_BAD_PACKAGE,
                "NAMES section truncated in string bytes",
                index=idx,
                offset=offset,
            )
        try:
            name = data[offset:offset + length].decode("utf-8")
        except UnicodeDecodeError as exc:
            _v6_fail(LITENPU_ERR_BAD_PACKAGE, "NAMES entry is not valid UTF-8", index=idx, error=str(exc))
        if "\x00" in name:
            _v6_fail(LITENPU_ERR_BAD_PACKAGE, "NAMES entry contains NUL", index=idx)
        names.append(name)
        offset += length
    if offset != len(data):
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            "NAMES section has trailing bytes",
            consumed=offset,
            size=len(data),
        )
    return tuple(names)


def _v6_validate_tensor_quant(
    idx: int,
    *,
    dtype: int,
    ndim: int,
    dims: tuple[int, ...],
    mode: int,
    flags: int,
    reserved0: int,
    zero_point: int,
    scale_ref: int,
    scale_count: int,
    channel_offset: int,
    group_size: int,
    group_scale_ref: int,
    zp_ref: int,
    constants_len: int,
) -> None:
    """Mirror frozen schema/loader tensor quant hardening."""
    if int(flags) != 0:
        _v6_fail(
            LITENPU_ERR_BAD_PLAN,
            "tensor quant flags must be zero",
            index=idx,
            flags=int(flags),
        )
    if int(reserved0) != 0:
        _v6_fail(LITENPU_ERR_BAD_PLAN, "tensor quant reserved0 must be zero", index=idx)
    mode = int(mode)
    if mode not in _V6_VALID_QUANT_MODES:
        _v6_fail(LITENPU_ERR_BAD_PLAN, f"tensor {idx} has unknown quant mode {mode}", index=idx)
    if int(group_size) != 0 and int(group_size) not in LOWBIT_GROUP_SIZES:
        _v6_fail(
            LITENPU_ERR_BAD_PLAN,
            f"tensor {idx} quant group_size {int(group_size)} invalid",
            index=idx,
        )
    if mode == _V6_QUANT_MODE_NONE:
        if (
            int(scale_ref) != 0 or int(scale_count) != 0 or int(group_size) != 0 or
            int(group_scale_ref) != 0 or int(zp_ref) != 0 or int(zero_point) != 0
        ):
            _v6_fail(
                LITENPU_ERR_BAD_PLAN,
                f"tensor {idx} quant mode NONE requires zero quant fields",
                index=idx,
            )
        return
    if int(dtype) in (int(DType.FP16), int(DType.BF16), int(DType.FP32)):
        _v6_fail(
            LITENPU_ERR_BAD_PLAN,
            f"tensor {idx} quantized mode {mode} invalid for float dtype {int(dtype)}",
            index=idx,
        )
    if int(scale_count) < 1:
        _v6_fail(
            LITENPU_ERR_BAD_PLAN,
            f"tensor {idx} quantized mode requires scale_count >= 1",
            index=idx,
        )
    scale_end = int(scale_ref) + 4 * int(scale_count)
    if scale_end > int(constants_len):
        _v6_fail(
            LITENPU_ERR_BAD_PLAN,
            f"tensor {idx} quant scale range exceeds CONSTANTS",
            index=idx,
        )
    if mode == _V6_QUANT_MODE_GROUP_SYM:
        if int(group_size) == 0:
            _v6_fail(LITENPU_ERR_BAD_PLAN, f"tensor {idx} GROUP_SYM requires group_size", index=idx)
        if int(dtype) not in (int(DType.INT4), int(DType.UINT4)):
            _v6_fail(
                LITENPU_ERR_BAD_PLAN,
                f"tensor {idx} GROUP_SYM requires INT4/UINT4 dtype",
                index=idx,
            )
        if int(group_scale_ref) + 4 > int(constants_len):
            _v6_fail(
                LITENPU_ERR_BAD_PLAN,
                f"tensor {idx} quant group_scale_ref range exceeds CONSTANTS",
                index=idx,
            )
    else:
        if int(group_size) != 0 or int(group_scale_ref) != 0:
            _v6_fail(
                LITENPU_ERR_BAD_PLAN,
                f"tensor {idx} quant mode {mode} requires zero group fields",
                index=idx,
            )
        if mode in (_V6_QUANT_MODE_PER_TENSOR_AFFINE, _V6_QUANT_MODE_PER_TENSOR_SYM):
            if int(scale_count) != 1:
                _v6_fail(
                    LITENPU_ERR_BAD_PLAN,
                    f"tensor {idx} per-tensor quant requires scale_count == 1",
                    index=idx,
                )
        if mode == _V6_QUANT_MODE_PER_CHANNEL_SYM:
            d0 = int(dims[0]) if int(ndim) >= 1 else 0
            if 1 <= int(ndim) <= 6 and d0 > 0:
                if int(channel_offset) > d0 or int(scale_count) > d0 - int(channel_offset):
                    _v6_fail(
                        LITENPU_ERR_BAD_PLAN,
                        f"tensor {idx} PER_CHANNEL_SYM channel range exceeds dims[0]",
                        index=idx,
                    )
        if mode in (_V6_QUANT_MODE_PER_TENSOR_SYM, _V6_QUANT_MODE_PER_CHANNEL_SYM):
            if int(zero_point) != 0:
                _v6_fail(
                    LITENPU_ERR_BAD_PLAN,
                    f"tensor {idx} symmetric quant requires zero_point == 0",
                    index=idx,
                )
    if int(zp_ref) >= int(constants_len):
        _v6_fail(LITENPU_ERR_BAD_PLAN, f"tensor {idx} quant zp_ref exceeds CONSTANTS", index=idx)
    if mode != _V6_QUANT_MODE_GROUP_SYM and int(zp_ref) + int(scale_count) > int(constants_len):
        _v6_fail(LITENPU_ERR_BAD_PLAN, f"tensor {idx} quant zp range exceeds CONSTANTS", index=idx)
    zp = int(zero_point)
    if int(dtype) == int(DType.INT8):
        if not (-128 <= zp <= 127):
            _v6_fail(LITENPU_ERR_BAD_PLAN, f"tensor {idx} INT8 zero_point out of range", index=idx)
    elif int(dtype) == int(DType.UINT8):
        if not (0 <= zp <= 255):
            _v6_fail(LITENPU_ERR_BAD_PLAN, f"tensor {idx} UINT8 zero_point out of range", index=idx)
    elif int(dtype) == int(DType.INT4):
        if not (-8 <= zp <= 7):
            _v6_fail(LITENPU_ERR_BAD_PLAN, f"tensor {idx} INT4 zero_point out of range", index=idx)
    elif int(dtype) == int(DType.UINT4):
        if not (0 <= zp <= 15):
            _v6_fail(LITENPU_ERR_BAD_PLAN, f"tensor {idx} UINT4 zero_point out of range", index=idx)


def _v6_parse_tensors(
    data: bytes,
    count: int,
    *,
    buffers: tuple[_BufferView, ...],
    names: tuple[str, ...],
    constants_len: int,
    source_op_count: int,
) -> tuple[_TensorView, ...]:
    if count > _V6_MAX_TENSORS:
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, "tensor_count exceeds LP_MAX_TENSORS", count=count)
    if len(data) != count * _V6_TENSOR_DESC_BYTES:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            "TENSORS section size does not match tensor_count",
            count=count,
            size=len(data),
        )
    out: list[_TensorView] = []
    for idx in range(count):
        off = idx * _V6_TENSOR_DESC_BYTES
        raw = data[off:off + _V6_TENSOR_DESC_BYTES]
        (
            _addr,
            offset_bytes,
            row_stride_bytes,
            valid_m,
            valid_n,
            valid_k,
            dtype,
            layout_kind,
            ndim,
            span_count,
        ) = struct.unpack_from(_V6_TENSOR_TOP_FMT, raw, plan_gen.LP_TENSOR_DESC_OFFSET_ADDR)
        quant = struct.unpack_from(_V6_QUANT_DESC_FMT, raw, plan_gen.LP_TENSOR_DESC_OFFSET_QUANT)
        (
            q_mode,
            q_flags,
            q_reserved0,
            q_zero_point,
            q_scale_ref,
            q_scale_count,
            q_channel_offset,
            q_group,
            q_gs_ref,
            q_zp_ref,
        ) = quant
        flags, source_op_index, name_ref = struct.unpack_from(
            "<IHH", raw, plan_gen.LP_TENSOR_DESC_OFFSET_FLAGS
        )
        dims = struct.unpack_from("<6I", raw, plan_gen.LP_TENSOR_DESC_OFFSET_DIMS)
        elem_strides = struct.unpack_from("<6I", raw, plan_gen.LP_TENSOR_DESC_OFFSET_ELEM_STRIDES)
        byte_strides = struct.unpack_from("<6I", raw, plan_gen.LP_TENSOR_DESC_OFFSET_BYTE_STRIDES)
        if int(ndim) > _V6_MAX_DIMS:
            _v6_fail(LITENPU_ERR_BAD_PLAN, f"tensor {idx} ndim {ndim} exceeds LP_MAX_DIMS", index=idx)
        if int(flags) != 0:
            _v6_fail(
                LITENPU_ERR_BAD_PLAN,
                f"tensor {idx} flags must be zero",
                index=idx,
                flags=int(flags),
            )
        if int(layout_kind) not in _V6_VALID_LAYOUT_KINDS:
            _v6_fail(
                LITENPU_ERR_BAD_PLAN,
                f"tensor {idx} has unknown layout_kind {int(layout_kind)}",
                index=idx,
            )
        if int(layout_kind) == plan_gen.LP_LAYOUT_KIND_TILED_BLOCKED:
            _v6_fail(
                LITENPU_ERR_UNSUPPORTED_OP,
                f"tensor {idx} uses forbidden LayoutKind.TILED_BLOCKED (2)",
                index=idx,
                layout_kind=int(layout_kind),
            )
        if int(dtype) not in _V6_VALID_DTYPE_CODES:
            _v6_fail(LITENPU_ERR_BAD_PLAN, f"tensor {idx} has unknown dtype {int(dtype)}", index=idx)
        if int(span_count) > _V6_MAX_SPANS:
            _v6_fail(
                LITENPU_ERR_BAD_PLAN,
                f"tensor {idx} span_count {int(span_count)} exceeds LP_MAX_SPANS",
                index=idx,
            )
        spans: list[tuple[int, int, int, int, int]] = []
        for sidx in range(int(span_count)):
            span_start = plan_gen.LP_TENSOR_DESC_OFFSET_SPANS + sidx * plan_gen.LP_MEMORY_SPAN_BYTES
            sp_raw = raw[span_start:span_start + plan_gen.LP_MEMORY_SPAN_BYTES]
            bslot, sflags, soff, slen, sres = struct.unpack(_V6_MEMORY_SPAN_FMT, sp_raw)
            if int(sflags) != 0:
                _v6_fail(
                    LITENPU_ERR_BAD_PLAN,
                    "memory span flags must be zero",
                    index=idx,
                    span=sidx,
                    flags=int(sflags),
                )
            if int(sres) != 0:
                _v6_fail(LITENPU_ERR_BAD_PLAN, "memory span reserved must be zero", index=idx, span=sidx)
            if int(bslot) >= len(buffers):
                _v6_fail(
                    LITENPU_ERR_BAD_PLAN,
                    f"tensor {idx} span {sidx} buffer_slot={int(bslot)} out of range",
                    index=idx,
                    span=sidx,
                )
            slot_size = int(buffers[int(bslot)].size)
            end = int(soff) + int(slen)
            if end > slot_size:
                _v6_fail(
                    LITENPU_ERR_BAD_PLAN,
                    f"tensor {idx} span {sidx} exceeds buffer_slot={int(bslot)} size",
                    index=idx,
                    span=sidx,
                    buffer_slot=int(bslot),
                )
            if int(offset_bytes) > slot_size:
                _v6_fail(
                    LITENPU_ERR_BAD_PLAN,
                    f"tensor {idx} offset_bytes exceeds buffer_slot={int(bslot)} size",
                    index=idx,
                    span=sidx,
                    buffer_slot=int(bslot),
                    offset_bytes=int(offset_bytes),
                    buffer_size=slot_size,
                )
            spans.append((int(bslot), int(sflags), int(soff), int(slen), int(sres)))
        if int(layout_kind) == plan_gen.LP_LAYOUT_KIND_ONCHIP and int(span_count) == 0:
            _v6_fail(
                LITENPU_ERR_BAD_PLAN,
                f"tensor {idx} ONCHIP layout requires at least one span",
                index=idx,
                span_count=0,
            )
        _v6_validate_tensor_quant(
            idx,
            dtype=int(dtype),
            ndim=int(ndim),
            dims=tuple(int(v) for v in dims),
            mode=int(q_mode),
            flags=int(q_flags),
            reserved0=int(q_reserved0),
            zero_point=int(q_zero_point),
            scale_ref=int(q_scale_ref),
            scale_count=int(q_scale_count),
            channel_offset=int(q_channel_offset),
            group_size=int(q_group),
            group_scale_ref=int(q_gs_ref),
            zp_ref=int(q_zp_ref),
            constants_len=constants_len,
        )
        if int(source_op_index) != plan_gen.LP_SOURCE_OP_INDEX_NONE:
            if int(source_op_index) > _V6_MAX_SOURCE_OPS:
                _v6_fail(LITENPU_ERR_BAD_PLAN, f"tensor[{idx}] source_op_index out of range")
            if source_op_count > 0 and int(source_op_index) >= source_op_count:
                _v6_fail(
                    LITENPU_ERR_BAD_PLAN,
                    f"tensor[{idx}] source_op_index {int(source_op_index)} exceeds source_op_count",
                )
        if int(name_ref) != plan_gen.LP_NAME_REF_NONE and int(name_ref) >= len(names):
            _v6_fail(
                LITENPU_ERR_BAD_PLAN,
                f"tensor[{idx}] name_ref {int(name_ref)} out of range",
            )
        out.append(
            _TensorView(
                offset_bytes=int(offset_bytes),
                row_stride_bytes=int(row_stride_bytes),
                valid_m=int(valid_m),
                valid_n=int(valid_n),
                valid_k=int(valid_k),
                dtype=int(dtype),
                layout_kind=int(layout_kind),
                ndim=int(ndim),
                quant_mode=int(q_mode),
                zero_point=int(q_zero_point),
                flags=int(flags),
                source_op_index=int(source_op_index),
                name_ref=int(name_ref),
                dims=tuple(int(v) for v in dims),
                elem_strides=tuple(int(v) for v in elem_strides),
                byte_strides=tuple(int(v) for v in byte_strides),
                spans=tuple(spans),
            )
        )
    return tuple(out)


def _v6_validate_access_entry(
    access: tuple[int, int, int, int, int, int],
    buffers: tuple[_BufferView, ...],
    *,
    owner: str,
    index: int,
    is_stage: bool,
) -> None:
    bslot, mode, flags, byte_offset, byte_len, reserved = (int(v) for v in access)
    if mode not in _V6_VALID_ACCESS_MODES:
        _v6_fail(LITENPU_ERR_BAD_PLAN, f"{owner} index {index} invalid access mode {mode}")
    if reserved != 0:
        _v6_fail(LITENPU_ERR_BAD_PLAN, f"{owner} index {index} access reserved field must be zero")
    if flags < 0 or flags > plan_gen.LP_ACCESS_FLAG_ALL_MASK:
        _v6_fail(LITENPU_ERR_BAD_PLAN, f"{owner} index {index} access flags out of u8 range")
    if not is_stage and flags != 0:
        _v6_fail(LITENPU_ERR_BAD_PLAN, f"{owner} index {index} step access flags must be zero")
    if bslot >= len(buffers):
        _v6_fail(
            LITENPU_ERR_BAD_PLAN,
            f"{owner} index {index} buffer_slot={bslot} out of range",
        )
    if is_stage:
        copy_index = (
            (flags >> plan_gen.LP_ACCESS_FLAG_COPY_INDEX_SHIFT)
            & plan_gen.LP_ACCESS_FLAG_COPY_INDEX_MASK
        )
        if copy_index >= int(buffers[bslot].copies):
            _v6_fail(
                LITENPU_ERR_BAD_PLAN,
                f"{owner} index {index} copy_index={copy_index} out of range for buffer_slot={bslot}",
            )
    if byte_offset < 0 or byte_offset + byte_len > int(buffers[bslot].size):
        _v6_fail(
            LITENPU_ERR_BAD_PLAN,
            f"{owner} index {index} access interval [{byte_offset},{byte_offset + byte_len}) "
            f"exceeds buffer_slot={bslot} size {int(buffers[bslot].size)}",
        )


def _v6_parse_steps(
    data: bytes,
    plan_header: _PlanHeaderView,
    *,
    buffers: tuple[_BufferView, ...],
    names: tuple[str, ...],
    tensor_count: int,
    constants: bytes,
    templates_len: int,
) -> tuple[_StepView, ...]:
    step_count = int(plan_header.step_count)
    waits_count = int(plan_header.waits_count)
    access_count = int(plan_header.access_count)
    stage_count = int(plan_header.stage_count)
    if step_count > _V6_MAX_STEPS:
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, "step_count exceeds LP_MAX_STEPS", count=step_count)
    expected = (
        step_count * _V6_STEP_BYTES
        + waits_count * 4
        + access_count * _V6_ACCESS_BYTES
        + stage_count * _V6_TILE_STAGE_BYTES
    )
    if len(data) != expected:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            "STEPS section size does not match counts",
            size=len(data),
            expected=expected,
        )
    steps_off = 0
    waits_off = steps_off + step_count * _V6_STEP_BYTES
    access_off = waits_off + waits_count * 4
    stage_off = access_off + access_count * _V6_ACCESS_BYTES

    waits_pool = tuple(
        int(struct.unpack_from("<I", data, waits_off + 4 * i)[0]) for i in range(waits_count)
    )
    access_pool: list[tuple[int, int, int, int, int, int]] = []
    for i in range(access_count):
        off = access_off + i * _V6_ACCESS_BYTES
        vals = struct.unpack_from(_V6_ACCESS_FMT, data, off)
        access_pool.append(tuple(int(v) for v in vals))
    stage_pool: list[tuple[int, int, int, int]] = []
    for i in range(stage_count):
        off = stage_off + i * _V6_TILE_STAGE_BYTES
        engine_id, lag, res0, a_off, a_cnt, res1 = struct.unpack_from(_V6_TILE_STAGE_FMT, data, off)
        if int(res0) != 0 or int(res1) != 0:
            _v6_fail(LITENPU_ERR_BAD_PLAN, "tile stage reserved fields must be zero", stage=i)
        if int(a_off) > access_count or int(a_cnt) > access_count - int(a_off):
            _v6_fail(
                LITENPU_ERR_BAD_PLAN,
                "tile stage access range out of pool bounds",
                stage=i,
                offset=int(a_off),
                count=int(a_cnt),
            )
        if int(a_cnt) > _V6_MAX_STAGE_ACCESS:
            _v6_fail(LITENPU_ERR_BAD_PLAN, "tile stage access count exceeds limit", stage=i)
        stage_pool.append((int(engine_id), int(lag), int(a_off), int(a_cnt)))

    out: list[_StepView] = []
    constants_len = len(constants)
    for i in range(step_count):
        off = steps_off + i * _V6_STEP_BYTES
        (
            kind,
            engine_id,
            flags,
            payload_kind,
            source_op_index,
            name_ref,
            waits_offset,
            waits_count_s,
            access_offset,
            access_count_s,
            payload_offset,
            payload_size,
            template_offset,
            template_size,
        ) = struct.unpack_from(_V6_STEP_FMT, data, off)
        (
            tile_count,
            pipe_depth,
            tl_res0,
            stage_offset,
            stage_count_s,
            tl_res1,
        ) = struct.unpack_from(_V6_TILE_LOOP_FMT, data, off + plan_gen.LP_STEP_OFFSET_TILE_LOOP)
        (reserved,) = struct.unpack_from("<I", data, off + plan_gen.LP_STEP_OFFSET_RESERVED)
        if int(tl_res0) != 0 or int(tl_res1) != 0:
            _v6_fail(LITENPU_ERR_BAD_PLAN, "tile_loop reserved fields must be zero", step=i)
        if int(kind) not in _V6_VALID_STEP_KINDS:
            _v6_fail(LITENPU_ERR_BAD_PLAN, f"step {i} has unknown kind {int(kind)}", step=i)
        if int(engine_id) not in _V6_VALID_ENGINE_IDS:
            _v6_fail(LITENPU_ERR_BAD_PLAN, f"step {i} has unknown engine_id {int(engine_id)}", step=i)
        if int(payload_kind) not in _V6_VALID_PAYLOAD_KINDS:
            _v6_fail(
                LITENPU_ERR_BAD_PLAN,
                f"step {i} has unknown payload_kind {int(payload_kind)}",
                step=i,
            )
        if int(flags) & plan_gen.LP_STEP_FLAGS_RESERVED_MASK:
            _v6_fail(LITENPU_ERR_BAD_PLAN, f"step {i} has reserved step flag bits set", step=i)
        if int(reserved) != 0:
            _v6_fail(LITENPU_ERR_BAD_PLAN, f"step {i} reserved must be zero", step=i)
        if int(waits_offset) > waits_count or int(waits_count_s) > waits_count - int(waits_offset):
            _v6_fail(LITENPU_ERR_BAD_PLAN, "step waits range out of pool bounds", step=i)
        if int(access_offset) > access_count or int(access_count_s) > access_count - int(access_offset):
            _v6_fail(LITENPU_ERR_BAD_PLAN, "step access range out of pool bounds", step=i)
        if int(stage_offset) > stage_count or int(stage_count_s) > stage_count - int(stage_offset):
            _v6_fail(LITENPU_ERR_BAD_PLAN, "step tile stage range out of pool bounds", step=i)
        if int(stage_count_s) > _V6_MAX_TILE_STAGES:
            _v6_fail(LITENPU_ERR_BAD_PLAN, "step tile stage count exceeds limit", step=i)
        if int(waits_count_s) > _V6_MAX_WAITS_PER_STEP:
            _v6_fail(LITENPU_ERR_BAD_PLAN, "step waits count exceeds limit", step=i)
        if int(access_count_s) > _V6_MAX_ACCESS_PER_STEP:
            _v6_fail(LITENPU_ERR_BAD_PLAN, "step access count exceeds limit", step=i)
        if int(source_op_index) != plan_gen.LP_SOURCE_OP_INDEX_NONE:
            if int(source_op_index) > _V6_MAX_SOURCE_OPS:
                _v6_fail(LITENPU_ERR_BAD_PLAN, f"step[{i}] source_op_index out of range")
            if int(plan_header.source_op_count) > 0 and int(source_op_index) >= int(plan_header.source_op_count):
                _v6_fail(
                    LITENPU_ERR_BAD_PLAN,
                    f"step[{i}] source_op_index {int(source_op_index)} exceeds source_op_count",
                )
        if int(name_ref) != plan_gen.LP_NAME_REF_NONE and int(name_ref) >= len(names):
            _v6_fail(LITENPU_ERR_BAD_PLAN, f"step[{i}] name_ref {int(name_ref)} out of range")
        waits_on = waits_pool[int(waits_offset):int(waits_offset) + int(waits_count_s)]
        for w in waits_on:
            if w >= i:
                _v6_fail(
                    LITENPU_ERR_BAD_PLAN,
                    f"waits_on step {i} references non-prior step {w}",
                    step=i,
                    wait=int(w),
                )
        step_access = tuple(
            access_pool[int(access_offset):int(access_offset) + int(access_count_s)]
        )
        for a_idx, access in enumerate(step_access):
            _v6_validate_access_entry(
                access, buffers, owner=f"step[{i}]", index=a_idx, is_stage=False
            )
        stages: list[tuple[int, int, int, int]] = []
        if int(stage_count_s) > 0:
            for sidx in range(int(stage_offset), int(stage_offset) + int(stage_count_s)):
                s_engine, s_lag, s_a_off, s_a_cnt = stage_pool[sidx]
                if s_engine not in _V6_VALID_ENGINE_IDS:
                    _v6_fail(LITENPU_ERR_BAD_PLAN, f"step {i} stage has unknown engine_id {s_engine}")
                for a_idx in range(s_a_cnt):
                    _v6_validate_access_entry(
                        access_pool[s_a_off + a_idx],
                        buffers,
                        owner=f"step[{i}].stage[{len(stages)}]",
                        index=a_idx,
                        is_stage=True,
                    )
                stages.append((s_engine, s_lag, s_a_off, s_a_cnt))
        active_loop = int(tile_count) != 0 or int(pipe_depth) != 0 or len(stages) != 0
        if active_loop:
            if int(kind) != plan_gen.LP_STEP_KIND_COMPUTE_HW:
                _v6_fail(
                    LITENPU_ERR_BAD_PLAN,
                    f"step {i} active tile_loop is only allowed on COMPUTE_HW",
                    step=i,
                    kind=int(kind),
                )
            if int(tile_count) < 1:
                _v6_fail(LITENPU_ERR_BAD_PLAN, "tile_loop requires tile_count >= 1", step=i)
            if int(pipe_depth) > _V6_MAX_PIPE_DEPTH:
                _v6_fail(LITENPU_ERR_BAD_PLAN, f"tile_loop pipe_depth {int(pipe_depth)} out of range", step=i)
            if len(stages) == 0:
                _v6_fail(LITENPU_ERR_BAD_PLAN, "active tile_loop requires at least one stage", step=i)
            if int(pipe_depth) > 0:
                _v6_fail(
                    LITENPU_ERR_UNSUPPORTED_OP,
                    f"tile_loop.pipe_depth={int(pipe_depth)} > 0 is unsupported on frozen HW ABI v3",
                    step=i,
                    pipe_depth=int(pipe_depth),
                )
            prev_lag = -1
            has_tile_stage = False
            for s_engine, s_lag, _s_off, _s_cnt in stages:
                if s_lag < prev_lag:
                    _v6_fail(LITENPU_ERR_BAD_PLAN, "tile_loop stages must be sorted by lag", step=i)
                if int(pipe_depth) == 0 and s_lag != 0:
                    _v6_fail(LITENPU_ERR_BAD_PLAN, "pipe_depth 0 requires all stage lags to be 0", step=i)
                if s_lag > int(pipe_depth):
                    _v6_fail(LITENPU_ERR_BAD_PLAN, "tile_loop stage lag exceeds pipe_depth", step=i)
                prev_lag = s_lag
                if s_engine == plan_gen.LP_ENGINE_ID_TILE and s_lag == 0:
                    has_tile_stage = True
            if not has_tile_stage:
                _v6_fail(
                    LITENPU_ERR_BAD_PLAN,
                    "active tile_loop requires at least one TILE lag-0 stage",
                    step=i,
                )
        p_off = int(payload_offset)
        p_size = int(payload_size)
        if p_size > 0:
            if p_off + p_size > constants_len:
                _v6_fail(LITENPU_ERR_BAD_PLAN, f"step {i} payload range exceeds CONSTANTS", step=i)
        elif p_off > constants_len:
            _v6_fail(LITENPU_ERR_BAD_PLAN, f"step {i} payload_offset exceeds CONSTANTS", step=i)
        if int(payload_kind) == plan_gen.LP_PAYLOAD_KIND_GEMM:
            if p_size != plan_gen.LP_COMPUTE_PAYLOAD_BYTES:
                _v6_fail(LITENPU_ERR_BAD_PLAN, f"step {i} GEMM payload_size must be 32", step=i)
            cp = struct.unpack_from("<8H4I", constants, p_off)
            (
                _op_kind,
                _cp_flags,
                cp_in,
                cp_in2,
                cp_w,
                cp_out,
                cp_epi,
                cp_lut,
                cp_params_off,
                cp_params_size,
                cp_res0,
                cp_res1,
            ) = cp
            if int(cp_res0) != 0 or int(cp_res1) != 0:
                _v6_fail(LITENPU_ERR_BAD_PLAN, f"step {i} GEMM payload reserved fields must be zero")
            for ref in (cp_in, cp_in2, cp_w, cp_out, cp_epi, cp_lut):
                if int(ref) != plan_gen.LP_GEMM_TENSOR_REF_NONE and int(ref) >= tensor_count:
                    _v6_fail(LITENPU_ERR_BAD_PLAN, f"step {i} GEMM payload tensor ref out of range")
            if int(cp_params_size) > 0 and int(cp_params_off) + int(cp_params_size) > constants_len:
                _v6_fail(LITENPU_ERR_BAD_PLAN, f"step {i} GEMM payload params range exceeds CONSTANTS")
        t_off = int(template_offset)
        t_size = int(template_size)
        if t_size > _V6_MAX_TEMPLATE_BYTES:
            _v6_fail(LITENPU_ERR_BAD_PLAN, f"step {i} template_size exceeds LP_MAX_TEMPLATE_BYTES", step=i)
        if t_size > 0:
            if t_off + t_size > templates_len:
                _v6_fail(LITENPU_ERR_BAD_PLAN, f"step {i} template range exceeds TEMPLATES", step=i)
            if (t_off % _V6_HW_TILE_DESC_BYTES) != 0 or (t_size % _V6_HW_TILE_DESC_BYTES) != 0:
                _v6_fail(LITENPU_ERR_BAD_PLAN, f"step {i} template range must be 64-byte aligned/multiple", step=i)
        elif t_off > templates_len:
            _v6_fail(LITENPU_ERR_BAD_PLAN, f"step {i} template_offset exceeds TEMPLATES", step=i)
        if active_loop and int(kind) == plan_gen.LP_STEP_KIND_COMPUTE_HW:
            if t_size != int(tile_count) * _V6_HW_TILE_DESC_BYTES:
                _v6_fail(
                    LITENPU_ERR_BAD_PLAN,
                    f"step {i} active tile_loop requires template_size == tile_count * 64",
                    step=i,
                )
        out.append(
            _StepView(
                kind=int(kind),
                engine_id=int(engine_id),
                flags=int(flags),
                payload_kind=int(payload_kind),
                source_op_index=int(source_op_index),
                name_ref=int(name_ref),
                waits_on=tuple(int(v) for v in waits_on),
                access=step_access,
                payload_offset=p_off,
                payload_size=p_size,
                template_offset=t_off,
                template_size=t_size,
                tile_count=int(tile_count),
                pipe_depth=int(pipe_depth),
                stages=tuple(stages),
                reserved=int(reserved),
            )
        )
    return tuple(out)


def _v6_parse_relocs(
    data: bytes,
    count: int,
    *,
    buffers: tuple[_BufferView, ...],
    templates: bytes,
) -> tuple[_RelocView, ...]:
    if count > _V6_MAX_RELOCS:
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, "reloc_count exceeds LP_MAX_RELOCS", count=count)
    if len(data) != count * _V6_RELOC_BYTES:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            "RELOCS section size does not match reloc_count",
            count=count,
            size=len(data),
        )
    out: list[_RelocView] = []
    templates_len = len(templates)
    for idx in range(count):
        off = idx * _V6_RELOC_BYTES
        raw = data[off:off + _V6_RELOC_BYTES]
        reloc_pad_start = plan_gen.LP_RELOC_OFFSET_BO_SLOT + struct.calcsize("<H")
        reloc_pad_end = plan_gen.LP_RELOC_OFFSET_BO_BYTE_OFFSET
        if raw[reloc_pad_start:reloc_pad_end] != b"\x00" * (reloc_pad_end - reloc_pad_start):
            _v6_fail(LITENPU_ERR_BAD_PACKAGE, "lp_reloc_t alignment padding bytes must be zero", reloc_index=idx)
        t_off, bo_slot, bo_off, width, kind, flags = struct.unpack(_V6_RELOC_FMT, raw)
        if int(width) not in (plan_gen.LP_RELOC_WIDTH_32, plan_gen.LP_RELOC_WIDTH_64):
            _v6_fail(LITENPU_ERR_BAD_PACKAGE, f"reloc {idx} has invalid width {int(width)}")
        if int(kind) not in (plan_gen.LP_RELOC_KIND_ABS_BASE, plan_gen.LP_RELOC_KIND_BASE_PLUS_OFFSET):
            _v6_fail(LITENPU_ERR_BAD_PACKAGE, f"reloc {idx} has invalid kind {int(kind)}")
        if int(flags) != 0:
            _v6_fail(LITENPU_ERR_BAD_PACKAGE, "reloc flags must be zero", reloc_index=idx)
        if int(bo_slot) >= len(buffers):
            _v6_fail(
                LITENPU_ERR_BAD_PACKAGE,
                f"reloc {idx} bo_slot={int(bo_slot)} out of range",
                reloc_index=idx,
            )
        nbytes = int(width) // 8
        start = int(t_off)
        end = start + nbytes
        if end > templates_len:
            _v6_fail(
                LITENPU_ERR_BAD_PACKAGE,
                f"reloc {idx} target [{start},{end}) out of template bounds {templates_len}",
                reloc_index=idx,
            )
        desc_start = (start // _V6_HW_TILE_DESC_BYTES) * _V6_HW_TILE_DESC_BYTES
        if desc_start + _V6_HW_TILE_DESC_BYTES > templates_len:
            _v6_fail(LITENPU_ERR_BAD_PACKAGE, f"reloc {idx} template is truncated", reloc_index=idx)
        if end > desc_start + _V6_HW_TILE_DESC_BYTES:
            _v6_fail(LITENPU_ERR_BAD_PACKAGE, f"reloc {idx} crosses 64-byte template boundary", reloc_index=idx)
        intra = start - desc_start
        (w15,) = struct.unpack_from(
            "<I", templates, desc_start + plan_gen.LP_HW_TILE_DESC_W15_OFFSET
        )
        opcode = (
            (int(w15) >> plan_gen.LP_HW_TILE_DESC_OPCODE_SHIFT)
            & plan_gen.LP_HW_TILE_DESC_OPCODE_MASK
        )
        if int(width) == plan_gen.LP_RELOC_WIDTH_32:
            if (intra % plan_gen.LP_HW_TILE_DESC_WORD_BYTES) != 0 or intra not in _V6_RELOC32_FIELD_OFFSETS:
                _v6_fail(
                    LITENPU_ERR_BAD_PACKAGE,
                    f"reloc {idx} width=32 target offset {intra} is not an allowed HWTileDesc field",
                    reloc_index=idx,
                )
            if opcode != plan_gen.LP_HW_TILE_DESC_OP_TILE:
                _v6_fail(
                    LITENPU_ERR_BAD_PACKAGE,
                    f"reloc {idx} width=32 requires a TILE template (opcode={opcode})",
                    reloc_index=idx,
                )
        else:
            if intra != plan_gen.LP_HW_TILE_DESC_RELOC64_SET_BASE_OFFSET:
                _v6_fail(
                    LITENPU_ERR_BAD_PACKAGE,
                    f"reloc {idx} width=64 must target template offset 4 (got {intra})",
                    reloc_index=idx,
                )
            if opcode != plan_gen.LP_HW_TILE_DESC_OP_SET_BASE:
                _v6_fail(
                    LITENPU_ERR_BAD_PACKAGE,
                    f"reloc {idx} width=64 is only allowed on OP_SET_BASE templates (opcode={opcode})",
                    reloc_index=idx,
                )
            space_id = (
                (int(w15) >> plan_gen.LP_HW_TILE_DESC_OP_SPACE_ID_SHIFT)
                & plan_gen.LP_HW_TILE_DESC_OP_SPACE_ID_MASK
            )
            if space_id > plan_gen.LP_HW_TILE_DESC_MAX_SET_BASE_SPACE_ID:
                _v6_fail(
                    LITENPU_ERR_BAD_PACKAGE,
                    f"reloc {idx} OP_SET_BASE template has invalid space_id={space_id}",
                    reloc_index=idx,
                )
        out.append(
            _RelocView(
                template_byte_offset=int(t_off),
                bo_slot=int(bo_slot),
                bo_byte_offset=int(bo_off),
                width=int(width),
                kind=int(kind),
                flags=int(flags),
            )
        )
    return tuple(out)


def _v6_parse_constants_header(constants: bytes) -> _ConstantsHeaderView:
    if len(constants) < _V6_LCP2_HEADER_BYTES:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            f"CONSTANTS image requires at least {_V6_LCP2_HEADER_BYTES} bytes, got {len(constants)}",
        )
    vals = struct.unpack_from(
        _V6_LCP2_HEADER_FMT, constants, plan_gen.LP_CONSTANTS_HEADER_OFFSET_MAGIC
    )
    header = _ConstantsHeaderView(**{
        name: int(value)
        for name, value in zip(plan_gen.LP_CONSTANTS_HEADER_FIELDS, vals)
    })
    if header.magic != _V6_LCP2_MAGIC:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            f"Bad CONSTANTS magic 0x{header.magic:08X} (expected LCP2 0x{_V6_LCP2_MAGIC:08X})",
        )
    if header.version != _V6_LCP2_VERSION:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            f"Unsupported CONSTANTS layout version {header.version} (expected LCP2 version 2)",
        )
    total = header.total_size
    if total != len(constants):
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            f"CONSTANTS total_size {total} does not match byte length {len(constants)}",
        )
    if total < _V6_LCP2_HEADER_BYTES or (total % _V6_PKG_ALIGNMENT) != 0:
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, f"CONSTANTS total_size {total} must be 64-byte aligned")
    regions = tuple(
        (
            name,
            int(getattr(header, f"{name}_offset")),
            int(getattr(header, f"{name}_size")),
        )
        for name in plan_gen.LP_CONSTANTS_REGION_NAMES
    )
    for name, off, size in regions:
        if off < _V6_LCP2_HEADER_BYTES:
            _v6_fail(
                LITENPU_ERR_BAD_PACKAGE,
                f"CONSTANTS region {name} offset {off} overlaps header",
            )
        if (off % _V6_PKG_ALIGNMENT) != 0:
            _v6_fail(LITENPU_ERR_BAD_PACKAGE, f"CONSTANTS region {name} offset {off} is not 64-byte aligned")
        if (size % _V6_PKG_ALIGNMENT) != 0:
            _v6_fail(LITENPU_ERR_BAD_PACKAGE, f"CONSTANTS region {name} size {size} is not 64-byte aligned")
        if off + size > total:
            _v6_fail(
                LITENPU_ERR_BAD_PACKAGE,
                f"CONSTANTS region {name} [{off},{off + size}) exceeds total {total}",
            )
    ordered = sorted(((off, size, name) for name, off, size in regions if size > 0), key=lambda t: t[0])
    prev_end = _V6_LCP2_HEADER_BYTES
    prev_name = "header"
    for off, size, name in ordered:
        if off < prev_end:
            _v6_fail(
                LITENPU_ERR_BAD_PACKAGE,
                f"CONSTANTS region {name} offset {off} overlaps {prev_name} end {prev_end}",
            )
        prev_end = off + size
        prev_name = name
    if header.op_records_size != header.record_count * _V6_OP_RECORD_BYTES:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            f"CONSTANTS op_records_size {header.op_records_size} != record_count {header.record_count} * _V6_EPILOGUE_RECORD_BYTES8",
        )
    if (header.io_records_size % _V6_IO_RECORD_BYTES) != 0:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            f"CONSTANTS io_records_size {header.io_records_size} is not a multiple of 64",
        )
    return header


def _v6_parse_op_record(raw: bytes, index: int) -> _LayerView:
    if len(raw) != _V6_OP_RECORD_BYTES:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            f"OpRecord {index} must be {_V6_OP_RECORD_BYTES} bytes, got {len(raw)}",
        )
    vals = dict(zip(plan_gen.LP_OP_RECORD_FIELDS, struct.unpack(_V6_OP_RECORD_FMT, raw)))
    magic = int(vals["magic"])
    version = int(vals["version"])
    if magic != _V6_OP_RECORD_MAGIC:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            f"Bad OpRecord magic 0x{magic:08X} (expected 0x{_V6_OP_RECORD_MAGIC:08X})",
            index=index,
        )
    if version != _V6_OP_RECORD_VERSION:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            f"Unsupported OpRecord version {version} (expected {_V6_OP_RECORD_VERSION})",
            index=index,
        )
    if raw[_V6_OP_RECORD_USED_BYTES:] != b"\x00" * (_V6_OP_RECORD_BYTES - _V6_OP_RECORD_USED_BYTES):
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, "OpRecord reserved tail bytes must be zero", index=index)
    input_slot = int(vals["input_slot"])
    input2_slot = int(vals["input2_slot"])
    output_slot = int(vals["output_slot"])
    weight_slot = int(vals["weight_slot"])
    epilogue_slot = int(vals["epilogue_slot"])
    reserved_slot = int(vals["reserved_slot"])
    if reserved_slot != 0:
        _v6_fail(LITENPU_ERR_BAD_PLAN, "OpRecord reserved_slot must be zero", index=index)
    if input2_slot != _V6_OP_RECORD_SLOT_NONE and input2_slot > _V6_OP_RECORD_SLOT_MAX:
        _v6_fail(LITENPU_ERR_BAD_PLAN, "OpRecord input2_slot out of range", index=index)
    for slot_name, slot_val in (
        ("input_slot", input_slot),
        ("output_slot", output_slot),
        ("weight_slot", weight_slot),
        ("epilogue_slot", epilogue_slot),
    ):
        if slot_val > _V6_OP_RECORD_SLOT_MAX:
            _v6_fail(LITENPU_ERR_BAD_PLAN, f"OpRecord {slot_name}={slot_val} out of range", index=index)
    return _LayerView(
        op_type=int(vals["op_type"]),
        act_type=int(vals["act_type"]),
        in_dtype=int(vals["in_dtype"]),
        w_dtype=int(vals["w_dtype"]),
        out_dtype=int(vals["out_dtype"]),
        flags=int(vals["layer_flags"]),
        reserved_u16=int(vals["reserved_u16"]),
        in_h=int(vals["in_h"]),
        in_w=int(vals["in_w"]),
        in_c=int(vals["in_c"]),
        out_h=int(vals["out_h"]),
        out_w=int(vals["out_w"]),
        out_c=int(vals["out_c"]),
        m_padded=int(vals["m_padded"]),
        n_padded=int(vals["n_padded"]),
        k_padded=int(vals["k_padded"]),
        kernel_packed=int(vals["kernel_packed"]),
        input_slot=input_slot,
        input2_slot=input2_slot,
        output_slot=output_slot,
        weight_slot=weight_slot,
        epilogue_slot=epilogue_slot,
        reserved_slot=reserved_slot,
        in_arena_off=int(vals["in_arena_off"]),
        in2_arena_off=int(vals["in2_arena_off"]),
        out_arena_off=int(vals["out_arena_off"]),
        weight_pkg_off=int(vals["weight_pkg_off"]),
        epilogue_pkg_off=int(vals["epilogue_pkg_off"]),
        pads_packed=int(vals["pads_packed"]),
        clamp_min=int(vals["clamp_min"]),
        clamp_max=int(vals["clamp_max"]),
        in_zp=int(vals["in_zp"]),
        out_zp=int(vals["out_zp"]),
        reserved0=int(vals["param0"]),
        reserved1=int(vals["param1"]),
        reserved2=int(vals["param2"]),
        reserved3=int(vals["param3"]),
        reserved4=int(vals["param4"]),
        reserved5=int(vals["param5"]),
    )


def _v6_parse_io_record(raw: bytes, index: int) -> _IoView:
    if len(raw) != _V6_IO_RECORD_BYTES:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            f"V6IoRecord {index} must be {_V6_IO_RECORD_BYTES} bytes, got {len(raw)}",
        )
    fields = dict(zip(plan_gen.LP_V6_IO_RECORD_FIELDS, struct.unpack(_V6_IO_RECORD_FMT, raw)))
    direction = int(fields["direction"]) & 0xFF
    dtype = int(fields["dtype"]) & 0xFF
    zp_raw = int(fields["zp"]) & 0xFF
    ndim = int(fields["ndim"]) & 0xFF
    arena_offset = int(fields["arena_offset"])
    byte_size = int(fields["byte_size"])
    row_stride_bytes = int(fields["row_stride_bytes"])
    scale = float(fields["scale"])
    shape0 = int(fields["shape0"])
    shape1 = int(fields["shape1"])
    shape2 = int(fields["shape2"])
    shape3 = int(fields["shape3"])
    name_raw = fields["name"]
    layout = int(fields["layout"]) & 0xFF
    prepack_kind = int(fields["prepack_kind"]) & 0xFF
    prepack_pad_value = int(fields["prepack_pad_value"]) & 0xFF
    prepack_flags = int(fields["prepack_flags"]) & 0xFF
    if direction not in (IO_DIR_INPUT, IO_DIR_OUTPUT, IO_DIR_STATE_INOUT):
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, f"V6IoRecord {index} invalid direction {direction}")
    if dtype not in _V6_VALID_DTYPE_CODES:
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, f"V6IoRecord {index} unknown dtype {dtype}")
    if dtype in (int(DType.UINT8), int(DType.UINT4)):
        zp = zp_raw
    else:
        zp = _s8_from_byte(zp_raw)
    if b"\x00" in name_raw:
        head, tail = name_raw.split(b"\x00", 1)
        if tail != b"\x00" * len(tail):
            _v6_fail(LITENPU_ERR_BAD_PACKAGE, "V6IoRecord name padding after NUL must be zero", index=index)
    else:
        head = name_raw
    try:
        name = head.decode("utf-8")
    except UnicodeDecodeError as exc:
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, f"V6IoRecord {index} name is not valid UTF-8: {exc}")
    return _IoView(
        direction=direction,
        dtype=dtype,
        zp=zp,
        ndim=ndim,
        arena_offset=arena_offset,
        byte_size=byte_size,
        row_stride_bytes=row_stride_bytes,
        scale=scale,
        shape0=shape0,
        shape1=shape1,
        shape2=shape2,
        shape3=shape3,
        name=name,
        layout=layout,
        prepack_kind=prepack_kind,
        prepack_pad_value=prepack_pad_value,
        prepack_flags=prepack_flags,
    )


def _v6_parse_io_records(constants: bytes, header: _ConstantsHeaderView) -> tuple[_IoView, ...]:
    start = header.io_records_offset
    end = start + header.io_records_size
    region = constants[start:end]
    if len(region) != header.io_records_size:
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, "CONSTANTS io_records region truncated")
    count = header.io_records_size // _V6_IO_RECORD_BYTES
    return tuple(
        _v6_parse_io_record(region[i * _V6_IO_RECORD_BYTES:(i + 1) * _V6_IO_RECORD_BYTES], i)
        for i in range(count)
    )


def _v6_parse_op_records(constants: bytes, header: _ConstantsHeaderView) -> tuple[_LayerView, ...]:
    start = header.op_records_offset
    end = start + header.op_records_size
    region = constants[start:end]
    if len(region) != header.record_count * _V6_OP_RECORD_BYTES:
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, "CONSTANTS op_records region truncated")
    return tuple(
        _v6_parse_op_record(
            region[i * _V6_OP_RECORD_BYTES:(i + 1) * _V6_OP_RECORD_BYTES], i
        )
        for i in range(header.record_count)
    )


def _v6_parse_package(raw: bytes) -> _ParsedV6Package:
    raw = bytes(raw)
    if len(raw) < 8:
        _v6_fail(
            LITENPU_ERR_PKG_TRUNCATED,
            "package truncated before magic/ABI fields",
            size=len(raw),
        )
    magic, abi_version = struct.unpack_from(
        "<II", raw, plan_gen.LP_PKG_V6_HEADER_OFFSET_MAGIC
    )
    if magic != _V6_PKG_MAGIC:
        _v6_fail(
            LITENPU_ERR_BAD_MAGIC,
            f"bad package magic 0x{magic:08X} (expected 0x{_V6_PKG_MAGIC:08X})",
            magic=magic,
            expected_magic=_V6_PKG_MAGIC,
        )
    if abi_version != _V6_PKG_ABI_VERSION:
        _v6_fail(
            LITENPU_ERR_BAD_ABI,
            f"unsupported package ABI version {abi_version}; v6 required",
            abi_version=abi_version,
            expected_abi_version=_V6_PKG_ABI_VERSION,
        )
    if len(raw) < _V6_PKG_HEADER_BYTES:
        _v6_fail(
            LITENPU_ERR_PKG_TRUNCATED,
            "package truncated before v6 header end",
            size=len(raw),
        )
    vals = struct.unpack_from("<8I", raw, plan_gen.LP_PKG_V6_HEADER_OFFSET_MAGIC)
    magic_i, abi_i, header_size, total_size, section_count, pkg_flags, req_features, payload_crc32 = vals
    hw_geometry = _v6_parse_hw_geometry(
        raw[
            plan_gen.LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY:
            plan_gen.LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY + plan_gen.LP_HW_GEOMETRY_BYTES
        ]
    )
    dir_offset, dir_entry_size = struct.unpack_from(
        "<2I", raw, plan_gen.LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET
    )
    reserved_count = (
        plan_gen.LP_PKG_V6_HEADER_BYTES - plan_gen.LP_PKG_V6_HEADER_OFFSET_RESERVED
    ) // struct.calcsize("<I")
    reserved = tuple(
        int(v)
        for v in struct.unpack_from(
            f"<{reserved_count}I", raw, plan_gen.LP_PKG_V6_HEADER_OFFSET_RESERVED
        )
    )
    if int(header_size) != _V6_PKG_HEADER_BYTES:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            f"invalid v6 header_size {header_size}",
            header_size=int(header_size),
        )
    if int(dir_offset) != _V6_PKG_DIRECTORY_OFFSET:
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, f"invalid v6 directory_offset {dir_offset}")
    if int(dir_entry_size) != _V6_PKG_SECTION_ENTRY_BYTES:
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, f"invalid v6 directory_entry_size {dir_entry_size}")
    if int(pkg_flags) != 0:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            "v6 package header flags must be zero",
            flags=int(pkg_flags),
        )
    if any(v != 0 for v in reserved):
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, "v6 package header reserved fields must be zero")
    if int(section_count) > _V6_MAX_SECTIONS:
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            f"section_count {section_count} exceeds LP_MAX_SECTIONS",
            section_count=int(section_count),
        )
    if int(total_size) < _V6_PKG_HEADER_BYTES:
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, "invalid total_size < header_size", total_size=int(total_size))
    if len(raw) < int(total_size):
        _v6_fail(
            LITENPU_ERR_PKG_TRUNCATED,
            f"package truncated: {len(raw)} bytes < total_size {total_size}",
            size=len(raw),
            total_size=int(total_size),
        )
    if len(raw) != int(total_size):
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            f"package size {len(raw)} does not match header total_size {total_size}",
            size=len(raw),
            total_size=int(total_size),
        )
    pkg_header = _PkgV6HeaderView(
        magic=int(magic_i),
        abi_version=int(abi_i),
        header_size=int(header_size),
        total_size=int(total_size),
        section_count=int(section_count),
        flags=int(pkg_flags),
        required_features=int(req_features),
        payload_crc32=int(payload_crc32),
        hw_geometry=hw_geometry,
        directory_offset=int(dir_offset),
        directory_entry_size=int(dir_entry_size),
        reserved=reserved,
    )
    entries = _v6_parse_section_entries(raw, pkg_header)
    payload_region = raw[int(pkg_header.header_size):int(pkg_header.total_size)]
    actual_crc = _v6_crc32(payload_region)
    if actual_crc != int(pkg_header.payload_crc32):
        _v6_fail(
            LITENPU_ERR_CRC_MISMATCH,
            "v6 package payload CRC32 mismatch",
            expected=int(pkg_header.payload_crc32),
            actual=actual_crc,
        )
    sections: dict[int, bytes] = {}
    for entry in entries:
        payload = raw[entry.offset:entry.offset + entry.size]
        if _v6_crc32(payload) != int(entry.crc32):
            _v6_fail(
                LITENPU_ERR_CRC_MISMATCH,
                f"section {entry.section_id} CRC32 mismatch",
                section_id=entry.section_id,
                expected=int(entry.crc32),
                actual=_v6_crc32(payload),
            )
        if _v6_fnv1a64(payload) != int(entry.hash):
            _v6_fail(
                LITENPU_ERR_BAD_PACKAGE,
                f"section {entry.section_id} FNV-1a64 hash mismatch",
                section_id=entry.section_id,
            )
        sections[entry.section_id] = payload

    plan_header = _v6_parse_plan_header(sections[_V6_SECTION_EXEC_PLAN])
    templates = sections[_V6_SECTION_TEMPLATES]
    constants = sections[_V6_SECTION_CONSTANTS]
    if len(templates) > _V6_MAX_TEMPLATES_BYTES:
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, "TEMPLATES section exceeds LP_MAX_TEMPLATES_BYTES")
    if (len(templates) % _V6_HW_TILE_DESC_BYTES) != 0:
        _v6_fail(
            LITENPU_ERR_BAD_PLAN,
            f"TEMPLATES section size {len(templates)} is not a multiple of 64",
        )
    if len(constants) > _V6_MAX_CONSTANTS_BYTES:
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, "CONSTANTS section exceeds LP_MAX_CONSTANTS_BYTES")
    if plan_header.template_count != len(templates) // _V6_HW_TILE_DESC_BYTES:
        _v6_fail(LITENPU_ERR_BAD_PLAN, "plan header template_count does not match TEMPLATES section")
    if plan_header.constant_bytes != len(constants):
        _v6_fail(LITENPU_ERR_BAD_PACKAGE, "plan header constant_bytes does not match CONSTANTS section size")

    buffers = _v6_parse_buffers(sections[_V6_SECTION_BUFFERS], plan_header.buffer_count)
    names_payload = sections.get(_V6_SECTION_NAMES, b"")
    names = _v6_parse_names(names_payload, plan_header.name_count)
    tensors = _v6_parse_tensors(
        sections[_V6_SECTION_TENSORS],
        plan_header.tensor_count,
        buffers=buffers,
        names=names,
        constants_len=len(constants),
        source_op_count=plan_header.source_op_count,
    )
    steps = _v6_parse_steps(
        sections[_V6_SECTION_STEPS],
        plan_header,
        buffers=buffers,
        names=names,
        tensor_count=len(tensors),
        constants=constants,
        templates_len=len(templates),
    )
    relocs = _v6_parse_relocs(
        sections[_V6_SECTION_RELOCS],
        plan_header.reloc_count,
        buffers=buffers,
        templates=templates,
    )
    constants_header = _v6_parse_constants_header(constants)
    if constants_header.record_count != len(steps):
        _v6_fail(
            LITENPU_ERR_BAD_PACKAGE,
            f"CONSTANTS record_count {constants_header.record_count} != plan step_count {len(steps)}",
        )
    op_record_views = _v6_parse_op_records(constants, constants_header)
    io_bindings = _v6_parse_io_records(constants, constants_header)
    if plan_header.num_io != len(io_bindings):
        _v6_fail(
            LITENPU_ERR_BAD_PLAN,
            f"plan header num_io {plan_header.num_io} != io_records count {len(io_bindings)}",
        )
    constants_section_offset = next(
        e.offset for e in entries if e.section_id == _V6_SECTION_CONSTANTS
    )
    weights_abs = constants_section_offset + constants_header.weights_offset
    epilogue_abs = constants_section_offset + constants_header.epilogue_offset
    mv = memoryview(raw)
    weights_mv = mv[weights_abs:weights_abs + constants_header.weights_size]
    epilogue_mv = mv[epilogue_abs:epilogue_abs + constants_header.epilogue_size]
    return _ParsedV6Package(
        pkg_header=pkg_header,
        hw_geometry=hw_geometry,
        section_entries=entries,
        sections=sections,
        plan_header=plan_header,
        tensors=tensors,
        steps=steps,
        buffers=buffers,
        relocs=relocs,
        names=names,
        templates=templates,
        constants=constants,
        constants_header=constants_header,
        op_record_views=op_record_views,
        io_bindings=io_bindings,
        weights_mv=weights_mv,
        epilogue_mv=epilogue_mv,
    )


def _unpack_weights_from_tiles(
    w_packed_i8: np.ndarray,
    n_padded: int,
    k_padded: int,
    tile_n: int,
    simd_k: int,
) -> np.ndarray:
    """Clean-room inverse of tiled W8 weight packing, returning `(n_padded, k_padded)` `int8`."""
    reshaped = w_packed_i8.reshape(n_padded // tile_n, k_padded // simd_k, tile_n, simd_k)
    return np.ascontiguousarray(reshaped.transpose(0, 2, 1, 3).reshape(n_padded, k_padded))


class _DualArena:
    """Pairs simulated DDR Arena (`ddr`) with On-Chip Block-RAM Scratchpad (`onchip`)
    and optional isolated slot buffers (`input_ddr`, `output_ddr`, `arena_ddr`)."""

    def __init__(
        self,
        ddr_bytes: int,
        onchip_bytes: int = 0,
        *,
        input_bytes: int | None = None,
        output_bytes: int | None = None,
        arena_ddr_bytes: int | None = None,
    ):
        eff_ddr_bytes = max(
            64,
            int(ddr_bytes),
            int(arena_ddr_bytes) if arena_ddr_bytes is not None else 0,
        )
        self.ddr        = bytearray(eff_ddr_bytes)
        self.onchip     = bytearray(int(onchip_bytes)) if int(onchip_bytes) > 0 else bytearray()
        self.input_ddr  = bytearray(max(64, int(input_bytes))) if input_bytes is not None else self.ddr
        self.output_ddr = bytearray(max(64, int(output_bytes))) if output_bytes is not None else self.ddr
        self.arena_ddr  = self.ddr

    def clear(self) -> None:
        """Zero all DDR and ONCHIP scratchpad buffers in place (clean abort/reset)."""
        seen: set[int] = set()
        for buf in (self.ddr, self.onchip, self.input_ddr, self.output_ddr, self.arena_ddr):
            bid = id(buf)
            if bid in seen:
                continue
            seen.add(bid)
            if len(buf) > 0:
                buf[:] = bytes(len(buf))

    def __bytes__(self) -> bytes:
        return bytes(self.ddr)

    def __len__(self) -> int:
        return len(self.ddr)


def _arena_target(
    arena: bytearray | _DualArena,
    onchip: bool = False,
    slot: int | None = None,
) -> bytearray:
    if isinstance(arena, _DualArena):
        if onchip:
            if len(arena.onchip) == 0:
                _v6_fail(
                    LITENPU_ERR_ARENA_TOO_SMALL,
                    "On-chip arena accessed when onchip_arena_bytes == 0.",
                    available_onchip_bytes=0,
                )
            return arena.onchip
        if slot == _V6_SLOT_INPUT:
            return arena.input_ddr
        if slot == _V6_SLOT_OUTPUT:
            return arena.output_ddr
        if slot == _V6_SLOT_ARENA_DDR:
            return arena.arena_ddr
        return arena.ddr
    return arena


def _oob_fail(is_onchip: bool, message: str, **details) -> None:
    if is_onchip:
        _v6_fail(LITENPU_ERR_ARENA_TOO_SMALL, message, **details)
    raise ValueError(message)


def _resolve_mem(arena: bytearray | _DualArena, offset: int, onchip: bool = False) -> tuple[bytearray, int]:
    off = int(offset)
    if off < 0:
        raise ValueError(f"Negative arena offset {off}.")
    return _arena_target(arena, onchip), off


def _write_blob(
    arena: bytearray | _DualArena,
    offset: int,
    data: bytes,
    *,
    is_onchip: bool = False,
) -> None:
    buf, off = _resolve_mem(arena, offset)
    if off + len(data) > len(buf):
        _oob_fail(
            is_onchip,
            f"Arena write out of bounds: off=0x{off:x}, len={len(data)}, cap={len(buf)}.",
            offset=off,
            length=len(data),
            capacity=len(buf),
        )
    buf[off : off + len(data)] = data


def _read_blob(
    arena: bytearray | _DualArena,
    offset: int,
    nbytes: int,
    *,
    is_onchip: bool = False,
) -> bytes:
    buf, off = _resolve_mem(arena, offset)
    if off + nbytes > len(buf):
        _oob_fail(
            is_onchip,
            f"Arena read out of bounds: off=0x{off:x}, len={nbytes}, cap={len(buf)}.",
            offset=off,
            length=nbytes,
            capacity=len(buf),
        )
    return bytes(buf[off : off + nbytes])


def _src1_stride(layer: _LayerView, tile_n: int) -> int:
    base = align_up(int(layer.in_c), tile_n) if (layer.flags & int(LayerFlags.STRIDED_IN)) else int(layer.in_c)
    if layer.flags & int(LayerFlags.PAD64_IN):
        return anti_conflict_row_stride(base)
    return base


def _src2_stride(layer: _LayerView, tile_n: int) -> int:
    if layer.op_type == int(OpType.BATCHED_MATMUL):
        cols = int(layer.in_c) if (layer.flags & int(LayerFlags.TRANSPOSE_B)) else int(layer.out_c)
    else:
        cols = int(layer.in_c)
    base = align_up(cols, tile_n) if (layer.reserved5 & SUBFLAG_STRIDED_IN2) else cols
    if layer.op_type in (int(OpType.ELEMWISE_ADD), int(OpType.ELEMWISE_MUL), int(OpType.BATCHED_MATMUL)) and (
        layer.reserved0 & R0_PAD64_IN2
    ):
        return anti_conflict_row_stride(base)
    return base


def _dst_stride(layer: _LayerView, tile_n: int) -> int:
    base = align_up(int(layer.out_c), tile_n) if (layer.flags & int(LayerFlags.STRIDED_OUT)) else int(layer.out_c)
    if layer.flags & int(LayerFlags.PAD64_OUT):
        return anti_conflict_row_stride(base)
    return base


def _read_rows_2d(
    arena: bytearray | _DualArena,
    offset: int,
    num_rows: int,
    logical_cols: int,
    row_stride: int,
    np_dt: np.dtype,
) -> np.ndarray:
    dt = np.dtype(np_dt)
    if num_rows == 0 or logical_cols == 0:
        return np.empty((num_rows, logical_cols), dtype=dt)
    buf, base_off = _resolve_mem(arena, offset)
    elem_b = int(dt.itemsize)
    row_bytes = int(logical_cols) * elem_b
    stride_bytes = int(row_stride) * elem_b
    if row_stride == logical_cols:
        end_off = base_off + num_rows * row_bytes
        if end_off > len(buf):
            raise ValueError(
                f"Arena read out of bounds: off=0x{base_off:x}, len={num_rows * row_bytes}, cap={len(buf)}."
            )
        return np.frombuffer(buf, dtype=dt, count=num_rows * logical_cols, offset=base_off).reshape(
            num_rows, logical_cols
        ).copy()
    span_bytes = (num_rows - 1) * stride_bytes + row_bytes
    if base_off + span_bytes > len(buf):
        raise ValueError(
            f"Arena read out of bounds: off=0x{base_off:x}, len={span_bytes}, cap={len(buf)}."
        )
    out = np.empty((num_rows, logical_cols), dtype=dt)
    for r in range(num_rows):
        roff = base_off + r * stride_bytes
        out[r] = np.frombuffer(buf, dtype=dt, count=logical_cols, offset=roff)
    return out


def _write_rows_2d(
    arena: bytearray | _DualArena,
    offset: int,
    mat_2d: np.ndarray,
    row_stride: int,
) -> None:
    num_rows, cols = mat_2d.shape
    if num_rows == 0 or cols == 0:
        return
    elem_b = int(mat_2d.dtype.itemsize)
    row_bytes = int(cols) * elem_b
    stride_bytes = int(row_stride) * elem_b
    raw_bytes = np.ascontiguousarray(mat_2d).view(np.uint8).reshape(num_rows, row_bytes)
    buf, base_off = _resolve_mem(arena, offset)
    if row_stride == cols:
        end_off = base_off + num_rows * row_bytes
        if end_off > len(buf):
            raise ValueError(
                f"Arena write out of bounds: off=0x{base_off:x}, len={num_rows * row_bytes}, cap={len(buf)}."
            )
        buf[base_off:end_off] = raw_bytes.tobytes()
        return
    span_bytes = (num_rows - 1) * stride_bytes + row_bytes
    if base_off + span_bytes > len(buf):
        raise ValueError(
            f"Arena write out of bounds: off=0x{base_off:x}, len={span_bytes}, cap={len(buf)}."
        )
    for r in range(num_rows):
        roff = base_off + r * stride_bytes
        buf[roff:roff + row_bytes] = raw_bytes[r].tobytes()


def _nhwc_shape_from_io_binding(ob: _IoView, elem_bytes: int) -> tuple[int, ...] | None:
    """Derive canonical NHWC `(H, W, C)` shape from a v6 IO record when producer metadata is absent/aliased."""
    if elem_bytes <= 0 or int(ob.byte_size) <= 0 or (int(ob.byte_size) % elem_bytes) != 0:
        return None
    n_elem = int(ob.byte_size) // elem_bytes
    rs_b   = int(ob.row_stride_bytes)
    c      = (rs_b // elem_bytes) if (rs_b >= elem_bytes and (rs_b % elem_bytes) == 0) else 0
    ndim   = max(0, min(4, int(ob.ndim)))
    shp    = (int(ob.shape0), int(ob.shape1), int(ob.shape2), int(ob.shape3))[:ndim]
    if c > 0 and (n_elem % c) == 0:
        m_rows = n_elem // c
        if len(shp) == 4:
            if shp[0] == 1 and shp[1] == c and (shp[2] * shp[3]) == m_rows and shp[3] != c:
                return (shp[2], shp[3], c)
            if shp[3] == c and (shp[0] * shp[1] * shp[2]) == m_rows:
                return (shp[0] * shp[1], shp[2], c)
            if shp[0] == 1 and shp[1] == c and (shp[2] * shp[3]) == m_rows:
                return (shp[2], shp[3], c)
            return (1, m_rows, c)
        if len(shp) == 3:
            if shp[0] == 1 and shp[1] == c and shp[2] == m_rows and shp[2] != c:
                return (1, shp[2], c)
            if shp[2] == c and (shp[0] * shp[1]) == m_rows:
                return (shp[0], shp[1], c)
            if shp[0] == 1 and shp[1] == c and shp[2] == m_rows:
                return (1, shp[2], c)
            return (1, m_rows, c)
        if len(shp) == 2:
            if shp[1] == c and shp[0] == m_rows and shp[0] > 1:
                return (shp[0], 1, c)
            return (1, m_rows, c)
        return (1, m_rows, c)
    if ndim > 0 and int(np.prod(shp)) == n_elem:
        return shp
    return None


def _read_gemm_act_tile(
    arena: bytearray | _DualArena,
    act_base: int,
    act_stride: int,
    mt: int,
    eff_m: int,
    k_padded: int,
    tile_m: int,
    tile_k: int,
    tile_blocked: bool,
    *,
    is_onchip: bool = False,
) -> np.ndarray:
    """Read `[tile_m, k_padded]` activation rows in either row-major or `[M/TM, K/TK, TM, TK]` layout."""
    buf, base_off = _resolve_mem(arena, act_base)
    act_rows = np.zeros((tile_m, k_padded), dtype=np.int8)
    if tile_blocked:
        k_tiles   = k_padded // tile_k
        tile_step = tile_m * tile_k
        mt_base   = base_off + mt * k_tiles * tile_step
        for kt in range(k_tiles):
            k_off = mt_base + kt * tile_step
            need = eff_m * tile_k
            if k_off + need > len(buf):
                _oob_fail(
                    is_onchip,
                    f"Tile-blocked activation read out of bounds: off=0x{k_off:x}, len={need}, cap={len(buf)}.",
                    offset=k_off,
                    length=need,
                    capacity=len(buf),
                )
            blk   = np.frombuffer(buf, dtype=np.int8, count=need, offset=k_off).reshape(eff_m, tile_k)
            act_rows[:eff_m, kt * tile_k : (kt + 1) * tile_k] = blk
    else:
        for r in range(eff_m):
            roff = base_off + (mt * tile_m + r) * act_stride
            if roff + k_padded > len(buf):
                _oob_fail(
                    is_onchip,
                    f"Activation row read out of bounds: off=0x{roff:x}, len={k_padded}, cap={len(buf)}.",
                    offset=roff,
                    length=k_padded,
                    capacity=len(buf),
                )
            act_rows[r] = np.frombuffer(buf, dtype=np.int8, count=k_padded, offset=roff)
    return act_rows


def _read_tile_blocked_2d(
    arena: bytearray | _DualArena,
    offset: int,
    num_rows: int,
    logical_cols: int,
    tile_m: int,
    tile_k: int,
    np_dt: np.dtype,
) -> np.ndarray:
    """Read logical `[num_rows, logical_cols]` from a `[ceil(M/TM), ceil(K/TK), TM, TK]` buffer."""
    if num_rows == 0 or logical_cols == 0:
        return np.empty((num_rows, logical_cols), dtype=np_dt)
    k_padded = align_up(logical_cols, tile_k)
    m_tiles  = align_up(num_rows, tile_m) // tile_m
    out      = np.empty((num_rows, k_padded), dtype=np.int8)
    for mt in range(m_tiles):
        eff_m = min(tile_m, num_rows - mt * tile_m)
        tile  = _read_gemm_act_tile(arena, offset, k_padded, mt, eff_m, k_padded, tile_m, tile_k, tile_blocked=True)
        out[mt * tile_m : mt * tile_m + eff_m] = tile[:eff_m]
    return out[:, :logical_cols].view(np_dt).copy()


def _extract_spatial_im2col_tile(
    arena: bytearray,
    layer: _LayerView,
    act_base: int,
    act_stride: int,
    m_tile: int,
    tile_m: int,
    tile_k: int,
) -> np.ndarray:
    """Assemble the exact `[tile_m, k_padded]` activation sub-tile produced by `Spatial2DUnit`."""
    kh, kw, sh, sw = layer.unpack_kernel()
    sh = sh or 1
    sw = sw or 1
    dh = ((layer.reserved0 >> 4) & 0xF) or 1
    dw = (layer.reserved0 & 0xF) or 1
    pad_t, pad_l, _, _ = _unpack_pads(layer.pads_packed)

    m_logical = layer.out_h * layer.out_w or layer.m_padded
    eff_m = min(tile_m, max(0, m_logical - m_tile * tile_m))
    k_padded = layer.k_padded
    taps = kh * kw
    c_k_pad = k_padded // taps
    c_blks = c_k_pad // tile_k
    out_w = max(1, int(layer.out_w))

    buf, act_base_off = _resolve_mem(arena, act_base)
    act_u8 = np.zeros((tile_m, k_padded), dtype=np.uint8)
    zp_b = np.uint8(layer.in_zp & 0xFF)

    for r in range(eff_m):
        m_idx = m_tile * tile_m + r
        oh = m_idx // out_w
        ow = m_idx % out_w
        for kh_i in range(kh):
            ih = oh * sh + kh_i * dh - pad_t
            for kw_i in range(kw):
                iw = ow * sw + kw_i * dw - pad_l
                tap_idx = kh_i * kw + kw_i
                col0 = tap_idx * c_k_pad
                if ih < 0 or ih >= layer.in_h or iw < 0 or iw >= layer.in_w:
                    act_u8[r, col0:col0 + c_k_pad] = zp_b
                else:
                    pix_off = act_base_off + (ih * layer.in_w + iw) * act_stride
                    for b in range(c_blks):
                        boff = pix_off + b * tile_k
                        act_u8[r, col0 + b * tile_k:col0 + (b + 1) * tile_k] = np.frombuffer(
                            buf, dtype=np.uint8, count=tile_k, offset=boff
                        )
    return act_u8.view(np.int8)


def materialize_hw_input_buffer(
    arena: bytearray,
    layer: _LayerView,
    tile_n: int = 16,
    group_idx: int = 0,
    num_groups: int = 1,
    dst_offset: int | None = None,
    dst_slot: int | None = None,
) -> None:
    """Materialize `[m_padded, k_padded]` activation scratch buffer.

    Writes at `dst_offset` when supplied; the default preserves the legacy
    single-group behavior of writing at `layer.in2_arena_off`.  Grouped HW
    execution materializes group `g` at `layer.in2_arena_off + g*m_padded*k_padded`.
    """
    m_logical = layer.out_h * layer.out_w
    target_off = int(layer.in2_arena_off) if dst_offset is None else int(dst_offset)
    s1_str = _src1_stride(layer, tile_n)
    in_np_dt = _np_dt(layer.in_dtype)

    k_pad_u8 = (
        (layer.in_zp & 0xFF)
        if (
            (layer.flags & (int(LayerFlags.ASYM_WEIGHT_ZP) | int(LayerFlags.GROUP_QUANT))) or
            layer.in_dtype == int(DType.UINT8)
        )
        else 0
    )
    scratch = np.full((layer.m_padded, layer.k_padded), k_pad_u8, dtype=np.uint8)

    in_rows = layer.in_h * layer.in_w
    in_mem  = _arena_target(arena, layer.in_onchip, slot=layer.input_slot)
    ddr_mem = _arena_target(arena, False, slot=dst_slot)
    x_2d = _read_rows_2d(in_mem, layer.in_arena_off, in_rows, layer.in_c, s1_str, in_np_dt)
    x_nhwc = x_2d.reshape(layer.in_h, layer.in_w, layer.in_c)

    if layer.op_type == int(OpType.CONV2D):
        kh, kw, sh, sw = layer.unpack_kernel()
        pad_t, pad_l, pad_b, pad_r = _unpack_pads(layer.pads_packed)
        dh = (layer.reserved0 >> 4) & 0xF or 1
        dw = layer.reserved0 & 0xF or 1
        groups = max(1, int(num_groups))
        c_in_g = layer.in_c // groups
        k_logical = kh * kw * c_in_g
        xg = np.ascontiguousarray(x_nhwc[:, :, group_idx * c_in_g:(group_idx + 1) * c_in_g])

        if pad_t or pad_l or pad_b or pad_r:
            zp_cast = np.uint8(layer.in_zp & 0xFF).view(in_np_dt)
            x_pad = np.pad(
                xg,
                ((pad_t, pad_b), (pad_l, pad_r), (0, 0)),
                mode="constant",
                constant_values=zp_cast,
            )
        else:
            x_pad = xg

        s_h, s_w, s_c = x_pad.strides
        patches = np.lib.stride_tricks.as_strided(
            x_pad,
            shape=(layer.out_h, layer.out_w, kh, kw, c_in_g),
            strides=(s_h * sh, s_w * sw, s_h * dh, s_w * dw, s_c),
        )
        scratch[:m_logical, :k_logical] = np.ascontiguousarray(patches).view(np.uint8).reshape(m_logical, k_logical)
    else:
        scratch[:m_logical, :layer.in_c] = x_2d.view(np.uint8)

    _write_blob(ddr_mem, target_off, scratch.tobytes())


# Single-Tile Hardware Datapath Emulation ----------------------------------------------------------

def emulate_single_tile(
    act_rows_i8: np.ndarray,
    weight_tile_packed_i8: np.ndarray | None,
    epilogue_bytes: bytes | memoryview,
    tile_m: int,
    tile_n: int,
    simd_k: int,
    per_channel: bool,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
    accum_init: bool = True,
    accum_out: bool = True,
    prev_acc_i32: np.ndarray | None = None,
    in_dtype: int = int(DType.INT8),
    w_dtype: int = int(DType.INT8),
    out_dtype: int = int(DType.INT8),
    asym_w_zp: bool = False,
    fused_lut: bool = False,
    lut_bytes: bytes | memoryview | None = None,
    prev_row_sum_i32: np.ndarray | None = None,
    tile_k: int = 16,
    w4_unpacked_nk: np.ndarray | None = None,
    group_size: int = 0,
    g_mult_ng: np.ndarray | None = None,
    g_wzp_ng: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Bit-exact emulation of a single `[tile_m, tile_n]` Hardware Tile Engine GEMM job (`W8A8` & `W4A8`)."""
    k_len = act_rows_i8.shape[1]
    assert act_rows_i8.shape == (tile_m, k_len)

    if accum_init or prev_acc_i32 is None:
        acc = np.zeros((tile_m, tile_n), dtype=np.int32)
        row_sum = np.zeros((tile_m,), dtype=np.int32)
    else:
        acc = prev_acc_i32.astype(np.int32).copy()
        row_sum = (
            prev_row_sum_i32.astype(np.int32).copy()
            if prev_row_sum_i32 is not None else np.zeros((tile_m,), dtype=np.int32)
        )

    act_raw = act_rows_i8.view(np.uint8)
    act_s8 = ((act_raw ^ 0x80).view(np.int8) if int(in_dtype) == int(DType.UINT8) else act_raw.view(np.int8))
    w_is_4b = int(w_dtype) in (int(DType.INT4), int(DType.UINT4))

    if w_is_4b:
        assert w4_unpacked_nk is not None and w4_unpacked_nk.shape == (tile_n, k_len)
        w_s4 = (
            (w4_unpacked_nk.astype(np.int32) - 8)
            if int(w_dtype) == int(DType.UINT4)
            else w4_unpacked_nk.astype(np.int32)
        )
        act_i32 = act_s8.astype(np.int32)
        row_sum = ((row_sum.astype(np.int64) + act_i32.sum(axis=1, dtype=np.int64)) & 0xFFFFFFFF).astype(
            np.uint32
        ).view(np.int32)
        if group_size > 0:
            assert g_mult_ng is not None
            num_kt = k_len // tile_k
            kt_per_grp = group_size // tile_k
            gm_i64 = np.asarray(g_mult_ng, dtype=np.int64)
            gz_i32 = (
                np.zeros_like(gm_i64, dtype=np.int32)
                if g_wzp_ng is None
                else np.asarray(g_wzp_ng, dtype=np.int32)
            )
            for kt in range(num_kt):
                g_idx = kt // kt_per_grp
                k0, k1 = kt * tile_k, (kt + 1) * tile_k
                w_diff_kt = w_s4[:, k0:k1] - gz_i32[:, g_idx : g_idx + 1]
                dot_kt = (act_i32[:, k0:k1] @ w_diff_kt.T).astype(np.int64)
                contrib = (dot_kt * gm_i64[:, g_idx][None, :]) & 0xFFFFFFFF
                acc = ((acc.astype(np.uint32) + contrib.astype(np.uint32)) & 0xFFFFFFFF).astype(
                    np.uint32
                ).view(np.int32)
        else:
            for kt in range(k_len // tile_k):
                k0, k1 = kt * tile_k, (kt + 1) * tile_k
                dot_kt = (act_i32[:, k0:k1] @ w_s4[:, k0:k1].T).astype(np.int64)
                acc = ((acc.astype(np.uint32) + (dot_kt & 0xFFFFFFFF).astype(np.uint32)) & 0xFFFFFFFF).astype(
                    np.uint32
                ).view(np.int32)
    else:
        assert weight_tile_packed_i8 is not None
        assert weight_tile_packed_i8.shape == (k_len // simd_k, tile_n, simd_k)
        w_raw = weight_tile_packed_i8.view(np.uint8)
        w_s8 = ((w_raw ^ 0x80).view(np.int8) if int(w_dtype) == int(DType.UINT8) else w_raw.view(np.int8))
        act_steps = act_s8.reshape(tile_m, k_len // simd_k, simd_k).astype(np.int32)
        w_steps = w_s8.astype(np.int32)
        for ks in range(k_len // simd_k):
            row_sum = (row_sum + act_steps[:, ks, :].sum(axis=1)).astype(np.int32)
            acc = (acc + (act_steps[:, ks, :] @ w_steps[ks, :, :].T)).astype(np.int32)

    if prev_row_sum_i32 is not None:
        prev_row_sum_i32[:] = row_sum

    if not accum_out:
        return acc, None

    if int(out_dtype) == int(DType.INT32):
        if fused_lut:
            raise ValueError("GEMM INT32 direct-out forbids fused_lut.")
        if per_channel:
            raise ValueError("GEMM INT32 direct-out forbids per_channel.")
        if asym_w_zp and group_size == 0:
            raise ValueError("GEMM INT32 direct-out forbids non-group-quant asym_w_zp (EPI bypassed).")
        return acc, acc.astype(np.int32).copy()

    eff_bias = np.zeros((tile_n,), dtype=np.int32)
    mult = np.zeros((tile_n,), dtype=np.int32)
    rshift = np.zeros((tile_n,), dtype=np.uint8)
    w_zp = np.zeros((tile_n,), dtype=np.int32)

    if per_channel:
        for nl in range(tile_n):
            rec = ChannelEpilogue.unpack(epilogue_bytes[nl * _V6_EPILOGUE_RECORD_BYTES:(nl + 1) * _V6_EPILOGUE_RECORD_BYTES])
            eff_bias[nl] = rec.effective_bias
            mult[nl] = rec.mult
            rshift[nl] = rec.rshift
            w_zp[nl] = rec.w_zp
    else:
        rec = ChannelEpilogue.unpack(epilogue_bytes[:_V6_EPILOGUE_RECORD_BYTES])
        eff_bias[:] = rec.effective_bias
        mult[:] = rec.mult
        rshift[:] = rec.rshift
        w_zp[:] = rec.w_zp

    acc_eff = (
        ((acc.astype(np.int64) - row_sum.astype(np.int64)[:, None] * w_zp.astype(np.int64)[None, :]) & 0xFFFFFFFF)
        .astype(np.uint32)
        .view(np.int32)
        if (asym_w_zp and group_size == 0)
        else acc
    )

    out_is_u8 = (int(out_dtype) == int(DType.UINT8))
    zp_s8 = _s8_from_byte((out_zp & 0xFF) ^ 0x80) if out_is_u8 else _s8_from_byte(out_zp)
    if out_is_u8:
        cmin_s = _s8_from_byte(max(0, min(255, int(clamp_min))) ^ 0x80)
        cmax_s = _s8_from_byte(max(0, min(255, int(clamp_max))) ^ 0x80)
    else:
        cmin_s = max(-128, min(127, int(clamp_min)))
        cmax_s = max(-128, min(127, int(clamp_max)))

    q_s8 = requantize_int32(
        acc_i32            = acc_eff,
        effective_bias_i32 = eff_bias[None, :],
        mult_i32           = mult[None, :],
        total_rshift_u8    = rshift[None, :],
        zp_out             = zp_s8,
        clamp_min          = cmin_s,
        clamp_max          = cmax_s,
        out_dtype          = np.int8,
    )
    pre_u8 = (q_s8.view(np.uint8) ^ 0x80) if out_is_u8 else q_s8.view(np.uint8)
    if fused_lut and lut_bytes is not None:
        lut_arr = np.frombuffer(lut_bytes, dtype=np.uint8, count=256)
        final_u8 = lut_arr[pre_u8]
    else:
        final_u8 = pre_u8

    return acc, final_u8.view(np.int8)


# Full-Package Golden Tile Emulator ----------------------------------------------------------------

class GoldenTileEmulator:
    """Bit-exact reference executor operating strictly on `litenpu_pkg.bin` + quantized input."""

    def __init__(
        self,
        pkg_bytes_or_path: bytes | str,
        hw_config: HardwareConfig | None = None,
        max_k_chunk: int = 0,
    ):
        if isinstance(pkg_bytes_or_path, str):
            with open(pkg_bytes_or_path, "rb") as f:
                self.pkg_bytes = f.read()
        else:
            self.pkg_bytes = bytes(pkg_bytes_or_path)

        parsed = _v6_parse_package(self.pkg_bytes)
        self.parsed_v6 = parsed
        self.pkg_header = parsed.pkg_header
        self.hw_geometry = parsed.hw_geometry
        self.section_entries = parsed.section_entries
        self.sections = parsed.sections
        self.plan_header = parsed.plan_header
        self.tensors = parsed.tensors
        self.steps = parsed.steps
        self.buffers = parsed.buffers
        self.relocs = parsed.relocs
        self.names = parsed.names
        self.templates = parsed.templates
        self.constants = parsed.constants
        self.constants_header = parsed.constants_header
        self.weights_mv = parsed.weights_mv
        self.epilogue_mv = parsed.epilogue_mv
        self.io_bindings = list(parsed.io_bindings)
        self._layer_step_indices: list[int] = [
            i for i, ly in enumerate(parsed.op_record_views) if ly.op_type != int(OpType.NOP)
        ]
        self.layers = [
            parsed.op_record_views[i] for i in self._layer_step_indices
        ]
        self._layer_id_to_step_idx: dict[int, int] = {
            id(ly): step_i for step_i, ly in zip(self._layer_step_indices, self.layers)
        }

        geom = parsed.hw_geometry
        ph = parsed.plan_header
        ch = parsed.constants_header
        in_bindings = [
            b for b in self.io_bindings
            if int(b.direction) in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)
        ]
        out_bindings = [
            b for b in self.io_bindings
            if int(b.direction) in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)
        ]
        primary_in = in_bindings[0] if in_bindings else None
        primary_out = out_bindings[0] if out_bindings else None
        if primary_in is not None:
            input_offset = int(primary_in.arena_offset)
            input_bytes = int(primary_in.byte_size)
            input_dtype = int(primary_in.dtype)
            input_zp = int(primary_in.zp)
        else:
            in_tensor = next(
                (
                    t for t in parsed.tensors
                    if any(int(sp[0]) == 0 for sp in t.spans)
                ),
                None,
            )
            if in_tensor is not None:
                sp = next(sp for sp in in_tensor.spans if int(sp[0]) == 0)
                input_offset = int(sp[2])
                input_bytes = int(sp[3])
                input_dtype = int(in_tensor.dtype)
                input_zp = int(in_tensor.zero_point) & 0xFF if int(in_tensor.dtype) == int(DType.UINT8) else _s8_from_byte(in_tensor.zero_point)
            else:
                input_offset = 0
                input_bytes = 0
                input_dtype = int(DType.INT8)
                input_zp = 0
        if primary_out is not None:
            output_offset = int(primary_out.arena_offset)
            output_bytes = int(primary_out.byte_size)
            output_dtype = int(primary_out.dtype)
            output_zp = int(primary_out.zp)
        else:
            out_tensor = next(
                (
                    t for t in parsed.tensors
                    if any(int(sp[0]) == 5 for sp in t.spans)
                ),
                None,
            )
            if out_tensor is not None:
                sp = next(sp for sp in out_tensor.spans if int(sp[0]) == 5)
                output_offset = int(sp[2])
                output_bytes = int(sp[3])
                output_dtype = int(out_tensor.dtype)
                output_zp = _v6_from_s8_for_dtype(int(out_tensor.zero_point), output_dtype)
            else:
                output_offset = 0
                output_bytes = 0
                output_dtype = int(DType.INT8)
                output_zp = 0

        max_arena_end = 0
        for tensor in parsed.tensors:
            if int(tensor.layout_kind) == 3:  # ONCHIP descriptors live in the BRAM arena
                continue
            for sp in tensor.spans:
                slot_idx, _sp_flags, sp_off, sp_len, _sp_res = sp
                if int(slot_idx) in (0, 4, 5, 6):
                    max_arena_end = max(max_arena_end, int(sp_off) + int(sp_len))
        for ob in self.io_bindings:
            storage_bytes = int(ob.byte_size)
            if io_binding_requires_prepack(ob):
                storage_bytes = int(io_binding_storage_bytes(ob))
            max_arena_end = max(max_arena_end, int(ob.arena_offset) + storage_bytes)
        arena_bytes = max(int(ph.total_arena_bytes), int(max_arena_end))
        required_onchip_bytes = int(ph.total_onchip_bytes)
        required_onchip_kb = (
            align_up(required_onchip_bytes, 1024) // 1024
            if required_onchip_bytes > 0 else 0
        )
        required_features_mask = int(parsed.pkg_header.required_features) & 0xFF
        compat_flags = (
            required_features_mask
            | ((int(geom.simd_k) & 0xFF) << 8)
            | ((required_onchip_kb & 0xFFFF) << 16)
        )
        constants_offset = next(
            e.offset for e in parsed.section_entries
            if e.section_id == _V6_SECTION_CONSTANTS
        )
        self.header = _HeaderView(
            flags=compat_flags,
            num_layers=len(self.layers),
            arena_bytes=arena_bytes,
            input_offset=input_offset,
            input_bytes=input_bytes,
            output_offset=output_offset,
            output_bytes=output_bytes,
            tile_m=int(geom.tile_m),
            tile_n=int(geom.tile_n),
            tile_k=int(geom.tile_k),
            reserved_u8=len(self.io_bindings) & 0xFF,
            input_dtype=input_dtype,
            output_dtype=output_dtype,
            input_zp=input_zp,
            output_zp=output_zp,
            weights_offset=int(constants_offset) + int(ch.weights_offset),
            weights_bytes=int(ch.weights_size),
            epilogue_offset=int(constants_offset) + int(ch.epilogue_offset),
            epilogue_bytes=int(ch.epilogue_size),
            payload_crc32=int(parsed.pkg_header.payload_crc32),
            required_onchip_bytes=required_onchip_bytes,
            required_onchip_kb=required_onchip_kb,
            onchip_arena_bytes=int(geom.onchip_arena_bytes),
            required_features_mask=required_features_mask,
            constants_offset=int(constants_offset),
            constants_bytes=int(len(parsed.constants)),
        )
        self.tile_m = int(geom.tile_m)
        self.tile_n = int(geom.tile_n)
        self.tile_k = int(geom.tile_k)
        if hw_config is not None:
            for field_name in (
                "tile_m", "tile_n", "tile_k", "simd_k",
                "lanes_n", "dma_bus_width", "onchip_arena_bytes",
            ):
                pkg_val = int(getattr(geom, field_name))
                cfg_val = int(getattr(hw_config, field_name))
                if pkg_val != cfg_val:
                    if field_name == "simd_k":
                        raise ValueError(
                            f"Package was packed for simd_k={pkg_val}, "
                            f"but target hw_config.simd_k={cfg_val}."
                        )
                    raise ValueError(
                        f"Package hw_geometry.{field_name}={pkg_val} does not match "
                        f"target hw_config.{field_name}={cfg_val}."
                    )
            self.simd_k = int(hw_config.simd_k)
        else:
            hdr_sk = int(geom.simd_k)
            self.simd_k = hdr_sk if hdr_sk != 0 else 8
        self.hw_config = hw_config
        self.max_k_chunk = max(0, int(max_k_chunk))
        self.last_hw_cycles: int = 0
        self.layer_hw_cycles: list[int] = []
        self.last_onchip_arena: bytearray = bytearray()
        self.last_copy2d_count: int = 0
        self.last_copy2d_ops: list[dict[str, object]] = []
        self.aborted: bool = False
        self.last_error_code: int = LITENPU_OK
        self.last_error_message: str = ""
        self._fault_hook: dict[str, object] | None = None
        self._slot4_is_onchip: bool = False
        self._isolate_ddr_slots: bool = False
        self._copy2d_staging_steps: dict[int, dict[str, int | str | bool]] = {}

        if hw_config is not None:
            req = int(self.header.flags) & 0xFF
            if (req & ~hw_config.feature_mask) != 0:
                raise ValueError(
                    f"Package requires HWFeature {HWFeature.format_expr(req)!r} "
                    f"(0x{req:02x}), missing in target {hw_config.features_expr!r} "
                    f"(0x{hw_config.feature_mask:04x})."
                )
            if self.header.required_onchip_bytes > hw_config.onchip_arena_bytes:
                _v6_fail(
                    LITENPU_ERR_ARENA_TOO_SMALL,
                    f"Package requires {self.header.required_onchip_kb} KiB on-chip scratchpad, "
                    f"exceeding target {hw_config.onchip_arena_kb} KiB.",
                    required_onchip_bytes=int(self.header.required_onchip_bytes),
                    available_onchip_bytes=int(hw_config.onchip_arena_bytes),
                )
            for idx_l, ly in enumerate(self.layers):
                if not (ly.flags & int(LayerFlags.HW_ACCELERATED)):
                    continue
                lop = OpType(ly.op_type)
                w_is_4b = ly.w_dtype in (int(DType.INT4), int(DType.UINT4))
                grp_q = bool(ly.flags & int(LayerFlags.GROUP_QUANT))
                if w_is_4b or grp_q:
                    if HWFeature.LOWBIT not in hw_config.features:
                        raise ValueError(
                            f"Layer {idx_l} ({lop.name}) requires HWFeature.LOWBIT, "
                            f"missing in target {hw_config.features_expr!r}."
                        )
                if (ly.flags & int(LayerFlags.SPATIAL_IM2COL)) or lop in (
                    OpType.DEPTHWISE_CONV2D, OpType.MAXPOOL2D, OpType.AVGPOOL2D,
                    OpType.GLOBAL_AVGPOOL2D, OpType.GLOBAL_MAXPOOL2D,
                ):
                    if HWFeature.SPATIAL2D not in hw_config.features:
                        raise ValueError(
                            f"Layer {idx_l} ({lop.name}) requires HWFeature.SPATIAL2D, "
                            f"missing in target {hw_config.features_expr!r}."
                        )
                if lop in (OpType.BATCHED_MATMUL, OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX) or (
                    lop == OpType.TRANSPOSE_2D and ly.reserved0 == TRANSPOSE_SUBOP_MAT2D
                ):
                    if HWFeature.TRANSFORMER not in hw_config.features:
                        raise ValueError(
                            f"Layer {idx_l} ({lop.name}) requires HWFeature.TRANSFORMER, "
                            f"missing in target {hw_config.features_expr!r}."
                        )
                elif (
                    lop == OpType.GATHER or
                    (lop == OpType.TRANSPOSE_2D and ly.reserved0 == TRANSPOSE_SUBOP_SWAP_MID)
                ):
                    if HWFeature.POINTWISE not in hw_config.features:
                        raise ValueError(
                            f"Layer {idx_l} ({lop.name}) requires HWFeature.POINTWISE, "
                            f"missing in target {hw_config.features_expr!r}."
                        )
                pre_dt = (
                    int(DType.UINT8)
                    if ((ly.flags & int(LayerFlags.FUSED_LUT)) and (ly.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                    else (int(DType.INT8) if (ly.flags & int(LayerFlags.FUSED_LUT)) else ly.out_dtype_code)
                )
                if (
                    ly.in_dtype == int(DType.UINT8) or
                    pre_dt == int(DType.UINT8) or
                    bool(ly.flags & int(LayerFlags.FUSED_LUT)) or
                    (lop in (OpType.GEMM, OpType.CONV2D) and (not w_is_4b) and bool(ly.flags & int(LayerFlags.ASYM_WEIGHT_ZP)))
                ):
                    if HWFeature.POINTWISE not in hw_config.features:
                        raise ValueError(
                            f"Layer {idx_l} ({lop.name}) requires HWFeature.POINTWISE, "
                            f"missing in target {hw_config.features_expr!r}."
                        )
                if lop == OpType.GEMM and ly.out_dtype_code == int(DType.INT32):
                    if DType.INT32 not in hw_config.supported_dtypes:
                        _v6_fail(
                            LITENPU_ERR_HW_CAPS_MISMATCH,
                            f"Layer {idx_l} (GEMM) requires DType.INT32 direct-out capability "
                            f"(dtype_mask bit 0x{1 << int(DType.INT32):02x}), missing in target "
                            f"dtype_mask=0x{hw_config.dtype_mask:02x}.",
                            layer=idx_l,
                            expected_dtype_bit=1 << int(DType.INT32),
                            actual_dtype_mask=int(hw_config.dtype_mask),
                        )
                    if (
                        (ly.flags & int(LayerFlags.FUSED_LUT))
                        or (ly.flags & int(LayerFlags.PER_CHANNEL_REQ))
                        or (ly.flags & int(LayerFlags.TILE_BLOCKED_OUT))
                        or (ly.flags & int(LayerFlags.SPATIAL_IM2COL))
                        or ((ly.flags & int(LayerFlags.ASYM_WEIGHT_ZP)) and not grp_q)
                    ):
                        _v6_fail(
                            LITENPU_ERR_BAD_PLAN,
                            f"Layer {idx_l} (GEMM INT32 direct-out) has forbidden flags=0x{ly.flags:x}.",
                            layer=idx_l,
                            flags=int(ly.flags),
                        )

        self._init_state_inout_contract()
        self._validate_onchip_and_copy2d_contracts()

    def _validate_onchip_and_copy2d_contracts(self) -> None:
        """Enforce clean-room ONCHIP capacity, single-space slot, external IO, and COPY_2D staging invariants."""
        onchip_cap = self._effective_onchip_bytes()
        if int(self.header.required_onchip_bytes) > onchip_cap:
            _v6_fail(
                LITENPU_ERR_ARENA_TOO_SMALL,
                f"Package requires {int(self.header.required_onchip_bytes)} B on-chip scratchpad, "
                f"exceeding capacity {onchip_cap} B.",
                required_onchip_bytes=int(self.header.required_onchip_bytes),
                available_onchip_bytes=int(onchip_cap),
            )

        input_slots = {
            int(b.slot) for b in self.buffers
            if int(b.owner_class) == int(plan_gen.LP_BUFFER_OWNER_INPUT)
        }
        output_slots = {
            int(b.slot) for b in self.buffers
            if int(b.owner_class) == int(plan_gen.LP_BUFFER_OWNER_OUTPUT)
        }
        slot_layout_kinds: dict[int, set[int]] = {}
        ddr_slot_ranges: dict[int, list[tuple[int, int]]] = {}

        for t_idx, t in enumerate(self.tensors):
            lk = int(t.layout_kind)
            if lk == int(plan_gen.LP_LAYOUT_KIND_TILED_BLOCKED):
                _v6_fail(
                    LITENPU_ERR_UNSUPPORTED_OP,
                    f"tensor {t_idx} uses forbidden LayoutKind.TILED_BLOCKED (2)",
                    tensor=t_idx,
                )
            for sp_slot, _sp_flags, sp_off, sp_len, _sp_res in t.spans:
                s_i = int(sp_slot)
                off_i = int(sp_off)
                len_i = int(sp_len)
                slot_layout_kinds.setdefault(s_i, set()).add(lk)
                if lk == int(plan_gen.LP_LAYOUT_KIND_ONCHIP):
                    if s_i in input_slots or s_i in output_slots:
                        _v6_fail(
                            LITENPU_ERR_BAD_PLAN,
                            f"External IO tensor {t_idx} cannot bind directly to ONCHIP space (slot {s_i})",
                            tensor=t_idx,
                            slot=s_i,
                        )
                    if s_i != _V6_SLOT_ARENA:
                        _v6_fail(
                            LITENPU_ERR_BAD_PLAN,
                            f"ONCHIP tensor {t_idx} must bind to slot 4, got slot {s_i}",
                            tensor=t_idx,
                            slot=s_i,
                        )
                    if onchip_cap <= 0 or off_i + len_i > onchip_cap:
                        _v6_fail(
                            LITENPU_ERR_ARENA_TOO_SMALL,
                            f"ONCHIP tensor {t_idx} span [{off_i},{off_i + len_i}) exceeds "
                            f"onchip_arena_bytes={onchip_cap}",
                            tensor=t_idx,
                            required_onchip_bytes=off_i + len_i,
                            available_onchip_bytes=onchip_cap,
                        )
                elif s_i in (_V6_SLOT_INPUT, _V6_SLOT_ARENA, _V6_SLOT_OUTPUT, _V6_SLOT_ARENA_DDR) and len_i > 0:
                    ddr_slot_ranges.setdefault(s_i, []).append((off_i, off_i + len_i))

        for s_i, kinds in sorted(slot_layout_kinds.items()):
            if int(plan_gen.LP_LAYOUT_KIND_ONCHIP) in kinds and len(kinds) > 1:
                _v6_fail(
                    LITENPU_ERR_BAD_PLAN,
                    f"Buffer slot {s_i} mixes ONCHIP and non-ONCHIP tensor layouts {sorted(kinds)}",
                    slot=s_i,
                )

        any_op_onchip = any(
            (ly.in_onchip or ly.in2_onchip or ly.out_onchip)
            for ly in self.parsed_v6.op_record_views
            if ly.op_type != int(OpType.NOP)
        )
        self._slot4_is_onchip = bool(
            int(plan_gen.LP_LAYOUT_KIND_ONCHIP) in slot_layout_kinds.get(_V6_SLOT_ARENA, set())
            or any_op_onchip
            or int(self.header.required_onchip_bytes) > 0
        )
        if self._slot4_is_onchip:
            if onchip_cap <= 0:
                _v6_fail(
                    LITENPU_ERR_ARENA_TOO_SMALL,
                    "Package uses ONCHIP scratchpad but target onchip_arena_bytes == 0.",
                    available_onchip_bytes=0,
                )
            if len(self.buffers) > _V6_SLOT_ARENA and int(self.buffers[_V6_SLOT_ARENA].size) > onchip_cap:
                _v6_fail(
                    LITENPU_ERR_ARENA_TOO_SMALL,
                    f"ONCHIP buffer slot 4 size {int(self.buffers[_V6_SLOT_ARENA].size)} exceeds "
                    f"onchip_arena_bytes={onchip_cap}",
                    required_onchip_bytes=int(self.buffers[_V6_SLOT_ARENA].size),
                    available_onchip_bytes=onchip_cap,
                )

        valid_io_layouts = frozenset({
            int(plan_gen.LP_IO_LAYOUT_RAW),
            int(plan_gen.LP_IO_LAYOUT_NCHW),
            int(plan_gen.LP_IO_LAYOUT_NCL),
            int(plan_gen.LP_IO_LAYOUT_NHWC),
            int(plan_gen.LP_IO_LAYOUT_LOGICAL),
        })
        for io_i, io_rec in enumerate(self.io_bindings):
            if int(io_rec.layout) not in valid_io_layouts:
                _v6_fail(
                    LITENPU_ERR_BAD_PLAN,
                    f"External V6IoRecord[{io_i}] has unsupported layout {int(io_rec.layout)}",
                    io_index=io_i,
                    layout=int(io_rec.layout),
                )

        # Index relocs by descriptor start byte offset for O(1) lookup.
        relocs_by_desc: dict[int, list[_RelocView]] = {}
        for rel in self.relocs:
            d_start = (int(rel.template_byte_offset) // _V6_HW_TILE_DESC_BYTES) * _V6_HW_TILE_DESC_BYTES
            relocs_by_desc.setdefault(d_start, []).append(rel)

        state_lo = int(self.state_inout_record.arena_offset) if (self.has_state_inout and self.state_inout_record is not None) else -1
        state_hi = (
            state_lo + int(self.state_inout_record.byte_size)
            if (self.has_state_inout and self.state_inout_record is not None)
            else -1
        )

        self._copy2d_staging_steps = {}
        for step_idx, (step, ly) in enumerate(zip(self.steps, self.parsed_v6.op_record_views)):
            if ly.op_type == int(OpType.NOP):
                continue
            # External host IO cannot be ONCHIP or tile-blocked views.
            if ly.input_slot in input_slots:
                if ly.in_onchip:
                    _v6_fail(
                        LITENPU_ERR_BAD_PLAN,
                        f"Step {step_idx} binds external INPUT slot {ly.input_slot} to ONCHIP space",
                        step=step_idx,
                        slot=ly.input_slot,
                    )
                if (ly.flags & int(LayerFlags.TILE_BLOCKED_IN)) != 0:
                    _v6_fail(
                        LITENPU_ERR_BAD_PLAN,
                        f"Step {step_idx} binds external INPUT slot {ly.input_slot} as tile-blocked view",
                        step=step_idx,
                        slot=ly.input_slot,
                    )
            if ly.input2_slot != _V6_OP_RECORD_SLOT_NONE and ly.input2_slot in input_slots:
                if ly.in2_onchip:
                    _v6_fail(
                        LITENPU_ERR_BAD_PLAN,
                        f"Step {step_idx} binds external INPUT2 slot {ly.input2_slot} to ONCHIP space",
                        step=step_idx,
                        slot=ly.input2_slot,
                    )
                if (
                    ly.op_type in (int(OpType.ELEMWISE_ADD), int(OpType.ELEMWISE_MUL))
                    and (ly.flags & int(LayerFlags.TILE_BLOCKED_IN)) != 0
                    and (ly.flags & int(LayerFlags.BROADCAST_IN2)) == 0
                ):
                    _v6_fail(
                        LITENPU_ERR_BAD_PLAN,
                        f"Step {step_idx} binds external INPUT2 slot {ly.input2_slot} as tile-blocked view",
                        step=step_idx,
                        slot=ly.input2_slot,
                    )
            if ly.output_slot in output_slots:
                if ly.out_onchip:
                    _v6_fail(
                        LITENPU_ERR_BAD_PLAN,
                        f"Step {step_idx} binds external OUTPUT slot {ly.output_slot} to ONCHIP space",
                        step=step_idx,
                        slot=ly.output_slot,
                    )
                if (ly.flags & int(LayerFlags.TILE_BLOCKED_OUT)) != 0:
                    _v6_fail(
                        LITENPU_ERR_BAD_PLAN,
                        f"Step {step_idx} binds external OUTPUT slot {ly.output_slot} as tile-blocked view",
                        step=step_idx,
                        slot=ly.output_slot,
                    )

            # Enforce single-space slot 4 ONCHIP vs slot 6 DDR sibling on OpRecords.
            for slot_val, is_oc, role in (
                (ly.input_slot, ly.in_onchip, "in"),
                (ly.input2_slot, ly.in2_onchip, "in2"),
                (ly.output_slot, ly.out_onchip, "out"),
            ):
                if slot_val == _V6_OP_RECORD_SLOT_NONE:
                    continue
                if is_oc and slot_val != _V6_SLOT_ARENA:
                    _v6_fail(
                        LITENPU_ERR_BAD_PLAN,
                        f"Step {step_idx} {role} marks ONCHIP on non-ONCHIP slot {slot_val}",
                        step=step_idx,
                        slot=slot_val,
                    )
                if self._slot4_is_onchip and slot_val == _V6_SLOT_ARENA and not is_oc:
                    _v6_fail(
                        LITENPU_ERR_BAD_PLAN,
                        f"Step {step_idx} {role} accesses ONCHIP slot 4 without ONCHIP space flag",
                        step=step_idx,
                        slot=slot_val,
                    )

            # Inspect 64-byte hardware tile templates for this step.
            step_descs: list[tuple[int, dict[str, int], dict[int, _RelocView]]] = []
            if int(step.template_size) > 0:
                num_d = int(step.template_size) // _V6_HW_TILE_DESC_BYTES
                for di in range(num_d):
                    d_off = int(step.template_offset) + di * _V6_HW_TILE_DESC_BYTES
                    info = _v6_decode_hwd_desc(self.templates[d_off : d_off + _V6_HW_TILE_DESC_BYTES])
                    d_rels = {
                        int(r.template_byte_offset) - d_off: r
                        for r in relocs_by_desc.get(d_off, ())
                    }
                    opcode = int(info["opcode"])
                    if opcode == int(plan_gen.LP_HW_TILE_DESC_OP_SET_BASE):
                        if int(info["op_space_id"]) == _V6_HWD_SPACE_ONCHIP:
                            _v6_fail(
                                LITENPU_ERR_BAD_PACKAGE,
                                f"Step {step_idx} descriptor {di} uses forbidden OP_SET_BASE on ONCHIP space 7",
                                step=step_idx,
                                desc=di,
                            )
                    elif opcode == int(plan_gen.LP_HW_TILE_DESC_OP_TILE):
                        if int(info["in_space"]) == _V6_HWD_SPACE_INPUT and int(info["tile_blocked_in"]) != 0:
                            _v6_fail(
                                LITENPU_ERR_BAD_PLAN,
                                f"Step {step_idx} descriptor {di} binds external INPUT space as tile-blocked",
                                step=step_idx,
                                desc=di,
                            )
                        for f_off, sp_key in (
                            (int(plan_gen.LP_HW_TILE_DESC_RELOC32_IN_BASE_OFFSET), "in_space"),
                            (int(plan_gen.LP_HW_TILE_DESC_RELOC32_OUT_BASE_OFFSET), "out_space"),
                            (int(plan_gen.LP_HW_TILE_DESC_RELOC32_IN2_BASE_OFFSET), "in2_space"),
                        ):
                            sp_val = int(info[sp_key])
                            rel = d_rels.get(f_off)
                            if sp_val == _V6_HWD_SPACE_ONCHIP:
                                if onchip_cap <= 0:
                                    _v6_fail(
                                        LITENPU_ERR_ARENA_TOO_SMALL,
                                        f"Step {step_idx} descriptor {di} accesses ONCHIP when onchip_arena_bytes == 0",
                                        step=step_idx,
                                        desc=di,
                                    )
                                if rel is not None and int(rel.bo_slot) != _V6_SLOT_ARENA:
                                    _v6_fail(
                                        LITENPU_ERR_BAD_PLAN,
                                        f"Step {step_idx} descriptor {di} binds {sp_key}=ONCHIP to non-ONCHIP slot {int(rel.bo_slot)}",
                                        step=step_idx,
                                        desc=di,
                                        slot=int(rel.bo_slot),
                                    )
                            elif (
                                self._slot4_is_onchip
                                and rel is not None
                                and int(rel.bo_slot) == _V6_SLOT_ARENA
                                and sp_val != _V6_HWD_SPACE_ARENA
                            ):
                                _v6_fail(
                                    LITENPU_ERR_BAD_PLAN,
                                    f"Step {step_idx} descriptor {di} binds ONCHIP slot 4 to non-arena {sp_key}={sp_val}",
                                    step=step_idx,
                                    desc=di,
                                    space=sp_val,
                                )
                        if (
                            int(info["op_mode"]) == _V6_HWD_OP_MODE_DMA_2D_OP
                            and int(info["dma_submode"]) == _V6_HWD_DMA_SUBMODE_COPY_2D
                            and (
                                int(info["in_space"]) == _V6_HWD_SPACE_ONCHIP
                                or int(info["out_space"]) == _V6_HWD_SPACE_ONCHIP
                            )
                        ):
                            rows = int(info["stream_rows"])
                            k_len = int(info["k_len"])
                            if int(info["in_space"]) == _V6_HWD_SPACE_ONCHIP:
                                in_rel = d_rels.get(int(plan_gen.LP_HW_TILE_DESC_RELOC32_IN_BASE_OFFSET))
                                oc_off = int(in_rel.bo_byte_offset) if in_rel is not None else int(info["in_base"])
                                oc_stride = int(info["in_row_stride"]) if rows > 1 else k_len
                                oc_end = oc_off + (max(0, rows - 1) * oc_stride) + k_len
                                if oc_end > onchip_cap:
                                    _v6_fail(
                                        LITENPU_ERR_ARENA_TOO_SMALL,
                                        f"Step {step_idx} COPY_2D ONCHIP read [{oc_off},{oc_end}) exceeds {onchip_cap}",
                                        step=step_idx,
                                        required_onchip_bytes=oc_end,
                                        available_onchip_bytes=onchip_cap,
                                    )
                            if int(info["out_space"]) == _V6_HWD_SPACE_ONCHIP:
                                out_rel = d_rels.get(int(plan_gen.LP_HW_TILE_DESC_RELOC32_OUT_BASE_OFFSET))
                                oc_off = int(out_rel.bo_byte_offset) if out_rel is not None else int(info["out_base"])
                                oc_stride = int(info["out_row_stride"]) if rows > 1 else k_len
                                oc_end = oc_off + (max(0, rows - 1) * oc_stride) + k_len
                                if oc_end > onchip_cap:
                                    _v6_fail(
                                        LITENPU_ERR_ARENA_TOO_SMALL,
                                        f"Step {step_idx} COPY_2D ONCHIP write [{oc_off},{oc_end}) exceeds {onchip_cap}",
                                        step=step_idx,
                                        required_onchip_bytes=oc_end,
                                        available_onchip_bytes=onchip_cap,
                                    )
                    step_descs.append((d_off, info, d_rels))

            # Identify standalone pure-HW COPY_2D ONCHIP staging step (ADR-0026 RW-4.1).
            is_staging_candidate = (
                int(step.kind) == int(plan_gen.LP_STEP_KIND_COMPUTE_HW)
                and int(step.engine_id) == int(plan_gen.LP_ENGINE_ID_DMA2D)
                and ly.op_type in (int(OpType.SLICE), int(OpType.CONCAT))
                and (ly.flags & int(LayerFlags.HW_ACCELERATED)) != 0
                and (ly.flags & int(LayerFlags.FUSED_LUT)) == 0
                and (bool(ly.in_onchip) ^ bool(ly.out_onchip))
                and (
                    (ly.input_slot == _V6_SLOT_INPUT and ly.output_slot == _V6_SLOT_ARENA)
                    or (ly.input_slot == _V6_SLOT_ARENA and ly.output_slot == _V6_SLOT_OUTPUT)
                )
                and (ly.in_h * ly.in_w) == (ly.out_h * ly.out_w)
                and ly.in_c == ly.out_c
                and ly.pads_packed == 0
                and ly.aux_u16 == 0
            )
            if is_staging_candidate:
                if len(step_descs) != 1:
                    _v6_fail(
                        LITENPU_ERR_BAD_PLAN,
                        f"Standalone COPY_2D ONCHIP staging step {step_idx} must contain strictly 1 "
                        f"descriptor, found {len(step_descs)} (scatter COPY_2D forbidden)",
                        step=step_idx,
                        descriptor_count=len(step_descs),
                    )
                _d_off, info, d_rels = step_descs[0]
                if (
                    int(info["opcode"]) != int(plan_gen.LP_HW_TILE_DESC_OP_TILE)
                    or int(info["op_mode"]) != _V6_HWD_OP_MODE_DMA_2D_OP
                    or int(info["dma_submode"]) != _V6_HWD_DMA_SUBMODE_COPY_2D
                ):
                    _v6_fail(
                        LITENPU_ERR_BAD_PLAN,
                        f"Staging step {step_idx} template is not a DMA_2D_OP/COPY_2D TILE descriptor",
                        step=step_idx,
                    )
                is_copy_in = bool(ly.out_onchip and not ly.in_onchip)
                exp_in_sp = _V6_HWD_SPACE_INPUT if is_copy_in else _V6_HWD_SPACE_ONCHIP
                exp_out_sp = _V6_HWD_SPACE_ONCHIP if is_copy_in else _V6_HWD_SPACE_OUTPUT
                if int(info["in_space"]) != exp_in_sp or int(info["out_space"]) != exp_out_sp:
                    _v6_fail(
                        LITENPU_ERR_BAD_PLAN,
                        f"Staging COPY_2D step {step_idx} space mismatch: "
                        f"got ({info['in_space']}->{info['out_space']}), expected ({exp_in_sp}->{exp_out_sp})",
                        step=step_idx,
                    )
                rows = int(info["stream_rows"])
                row_bytes = int(info["k_len"])
                in_stride = int(info["in_row_stride"])
                out_stride = int(info["out_row_stride"])
                if (
                    rows <= 0
                    or rows > _V6_HWD_MAX_STREAM_ROWS
                    or row_bytes <= 0
                    or in_stride != row_bytes
                    or out_stride != row_bytes
                ):
                    _v6_fail(
                        LITENPU_ERR_BAD_PLAN,
                        f"Staging COPY_2D step {step_idx} must be contiguous row-major "
                        f"(rows={rows}, k_len={row_bytes}, strides=({in_stride},{out_stride}))",
                        step=step_idx,
                    )
                if self.hw_config is not None and HWFeature.POINTWISE not in self.hw_config.features:
                    _v6_fail(
                        LITENPU_ERR_HW_CAPS_MISMATCH,
                        f"Staging COPY_2D step {step_idx} requires HWFeature.POINTWISE",
                        step=step_idx,
                    )
                in_rel = d_rels.get(int(plan_gen.LP_HW_TILE_DESC_RELOC32_IN_BASE_OFFSET))
                out_rel = d_rels.get(int(plan_gen.LP_HW_TILE_DESC_RELOC32_OUT_BASE_OFFSET))
                in_slot = int(in_rel.bo_slot) if in_rel is not None else int(ly.input_slot)
                out_slot = int(out_rel.bo_slot) if out_rel is not None else int(ly.output_slot)
                in_off = int(in_rel.bo_byte_offset) if in_rel is not None else int(ly.in_arena_off)
                out_off = int(out_rel.bo_byte_offset) if out_rel is not None else int(ly.out_arena_off)
                if in_slot != int(ly.input_slot) or out_slot != int(ly.output_slot):
                    _v6_fail(
                        LITENPU_ERR_BAD_PLAN,
                        f"Staging COPY_2D step {step_idx} reloc slots ({in_slot}->{out_slot}) "
                        f"disagree with OpRecord ({ly.input_slot}->{ly.output_slot})",
                        step=step_idx,
                    )
                total_bytes = rows * row_bytes
                if self.has_state_inout and state_lo >= 0:
                    ext_off = in_off if is_copy_in else out_off
                    ext_end = ext_off + total_bytes
                    if not (ext_end <= state_lo or ext_off >= state_hi):
                        _v6_fail(
                            LITENPU_ERR_BAD_PLAN,
                            f"Staging COPY_2D step {step_idx} cannot stage STATE_INOUT buffer into ONCHIP",
                            step=step_idx,
                        )
                self._copy2d_staging_steps[step_idx] = {
                    "direction": "copy_in" if is_copy_in else "copy_out",
                    "in_slot": in_slot,
                    "out_slot": out_slot,
                    "in_off": in_off,
                    "out_off": out_off,
                    "in_onchip": not is_copy_in,
                    "out_onchip": is_copy_in,
                    "in_space": int(info["in_space"]),
                    "out_space": int(info["out_space"]),
                    "rows": rows,
                    "row_bytes": row_bytes,
                    "in_stride": in_stride,
                    "out_stride": out_stride,
                    "total_bytes": total_bytes,
                }

        # Isolate DDR slot buffers whenever STATE_INOUT, slot 6 DDR sibling, slot 4 ONCHIP,
        # or overlapping offset ranges across distinct DDR slots exist.
        ddr_overlap = False
        ddr_slots = sorted(ddr_slot_ranges)
        for i_a in range(len(ddr_slots)):
            for i_b in range(i_a + 1, len(ddr_slots)):
                for lo_a, hi_a in ddr_slot_ranges[ddr_slots[i_a]]:
                    for lo_b, hi_b in ddr_slot_ranges[ddr_slots[i_b]]:
                        if lo_a < hi_b and lo_b < hi_a:
                            ddr_overlap = True
                            break
                    if ddr_overlap:
                        break
                if ddr_overlap:
                    break
            if ddr_overlap:
                break
        self._isolate_ddr_slots = bool(
            self.has_state_inout
            or len(self.buffers) > 6
            or self._slot4_is_onchip
            or ddr_overlap
        )

    def reset(self) -> None:
        """Reset all mutable execution state and zero any residual ONCHIP scratchpad bytes."""
        if len(self.last_onchip_arena) > 0:
            self.last_onchip_arena[:] = bytes(len(self.last_onchip_arena))
        self.last_onchip_arena = bytearray()
        self.last_hw_cycles = 0
        self.layer_hw_cycles = []
        self.last_copy2d_count = 0
        self.last_copy2d_ops = []
        self.aborted = False
        self.last_error_code = LITENPU_OK
        self.last_error_message = ""
        self._fault_hook = None

    soft_reset = reset

    def inject_fault(self, kind: str = "abort", *, at_layer: int = 0) -> None:
        """Arm a one-shot abort/error/timeout fault at `at_layer` for recovery testing."""
        norm = str(kind).strip().lower()
        if norm not in ("abort", "error", "timeout"):
            raise ValueError(f"Unsupported fault kind {kind!r}; expected 'abort', 'error', or 'timeout'.")
        self._fault_hook = {"kind": norm, "at_layer": int(at_layer)}

    def _trigger_fault_if_armed(self, layer_idx: int) -> None:
        hook = self._fault_hook
        if hook is None or int(hook["at_layer"]) != int(layer_idx):
            return
        kind = str(hook["kind"])
        self._fault_hook = None
        if kind == "timeout":
            _v6_fail(
                LITENPU_ERR_HAL_TIMEOUT,
                f"Injected execution timeout at layer {layer_idx}",
                layer=int(layer_idx),
                fault_kind=kind,
            )
        if kind == "error":
            _v6_fail(
                LITENPU_ERR_HAL_DMA,
                f"Injected execution DMA error at layer {layer_idx}",
                layer=int(layer_idx),
                fault_kind=kind,
            )
        _v6_fail(
            LITENPU_ERR_CORE_RESET,
            f"Injected execution abort at layer {layer_idx}",
            layer=int(layer_idx),
            fault_kind=kind,
        )

    def _execute_copy2d_staging(
        self,
        arena: bytearray | _DualArena,
        layer: _LayerView,
        step_idx: int,
        spec: dict[str, int | str | bool],
    ) -> None:
        """Execute one standalone pure-HW contiguous row-major `COPY_2D` ONCHIP staging descriptor."""
        in_oc = bool(spec["in_onchip"])
        out_oc = bool(spec["out_onchip"])
        in_slot = int(spec["in_slot"])
        out_slot = int(spec["out_slot"])
        in_off = int(spec["in_off"])
        out_off = int(spec["out_off"])
        rows = int(spec["rows"])
        row_bytes = int(spec["row_bytes"])
        total_bytes = int(spec["total_bytes"])
        src_mem = _arena_target(arena, in_oc, slot=in_slot)
        dst_mem = _arena_target(arena, out_oc, slot=out_slot)
        payload = _read_blob(src_mem, in_off, total_bytes, is_onchip=in_oc)
        _write_blob(dst_mem, out_off, payload, is_onchip=out_oc)
        dma_bytes = max(1, int(self._effective_hw_config().dma_bus_width) // 8)
        self.last_hw_cycles += max(1, (total_bytes + dma_bytes - 1) // dma_bytes)
        self.last_copy2d_count += 1
        self.last_copy2d_ops.append({
            "step_index": int(step_idx),
            "op_type": OpType(int(layer.op_type)).name,
            "direction": str(spec["direction"]),
            "in_space": int(spec["in_space"]),
            "out_space": int(spec["out_space"]),
            "in_slot": in_slot,
            "out_slot": out_slot,
            "in_offset": in_off,
            "out_offset": out_off,
            "rows": rows,
            "row_bytes": row_bytes,
            "bytes": total_bytes,
        })

    def _init_state_inout_contract(self) -> None:
        """Validate v0 STATE_INOUT invariants and resolve shared-offset IN=OUT names."""
        self.has_state_inout: bool = False
        self.state_inout_record: _IoView | None = None
        self.state_in_name: str | None = None
        self.state_out_name: str | None = None
        self.state_in_index: int | None = None
        self.state_out_index: int | None = None
        self.state_in_tensor_index: int | None = None
        self.state_out_tensor_index: int | None = None
        self.state_shape: tuple[int, ...] = ()

        state_entries = [
            (idx, b) for idx, b in enumerate(self.io_bindings)
            if int(b.direction) == int(IO_DIR_STATE_INOUT)
        ]
        if not state_entries:
            return
        if len(state_entries) > 1:
            raise ValueError(
                f"STATE_INOUT v0 supports at most one STATE_INOUT IO record; found {len(state_entries)}."
            )
        rec_idx, s_rec = state_entries[0]
        if int(s_rec.layout) != int(plan_gen.LP_IO_LAYOUT_RAW):
            raise ValueError(
                f"STATE_INOUT record '{s_rec.name}' must use native RAW layout, got layout={int(s_rec.layout)}."
            )
        if int(s_rec.prepack_kind) != int(plan_gen.LP_IO_PREPACK_NONE):
            raise ValueError(
                f"STATE_INOUT record '{s_rec.name}' must not use prepack (prepack_kind={int(s_rec.prepack_kind)})."
            )
        dt = int(s_rec.dtype)
        if dt in (int(DType.INT4), int(DType.UINT4)):
            raise ValueError(
                f"STATE_INOUT record '{s_rec.name}' does not support packed 4-bit dtype {dt}."
            )
        np_dt = _np_dt(dt)
        elem_b = int(np_dt.itemsize)
        ndim = max(1, min(4, int(s_rec.ndim)))
        shape = (int(s_rec.shape0), int(s_rec.shape1), int(s_rec.shape2), int(s_rec.shape3))[:ndim]
        expected_elems = 1
        for dim in shape:
            if dim <= 0:
                raise ValueError(f"STATE_INOUT record '{s_rec.name}' has invalid shape {shape}.")
            expected_elems *= dim
        expected_bytes = expected_elems * elem_b
        if int(s_rec.byte_size) <= 0 or int(s_rec.byte_size) != expected_bytes:
            raise ValueError(
                f"STATE_INOUT record '{s_rec.name}' byte_size {int(s_rec.byte_size)} != {expected_bytes}."
            )
        if (int(s_rec.arena_offset) % int(LITENPU_ALIGN_BYTES)) != 0:
            raise ValueError(
                f"STATE_INOUT record '{s_rec.name}' arena_offset {int(s_rec.arena_offset)} "
                f"is not {int(LITENPU_ALIGN_BYTES)}-byte aligned."
            )
        logical_row_bytes = int(shape[-1]) * elem_b
        if int(s_rec.row_stride_bytes) != logical_row_bytes:
            raise ValueError(
                f"STATE_INOUT record '{s_rec.name}' must be contiguous RAW "
                f"(row_stride_bytes={int(s_rec.row_stride_bytes)} != logical_row_bytes={logical_row_bytes})."
            )

        # Pure-HW plan requirement (zero CPU fallback / hybrid im2col layers).
        for step_i, st in enumerate(self.steps):
            if int(st.kind) != int(plan_gen.LP_STEP_KIND_COMPUTE_HW):
                raise ValueError(
                    f"STATE_INOUT v0 requires pure-HW plan; step {step_i} has kind={int(st.kind)}."
                )
        for ly_i, ly in enumerate(self.layers):
            if (int(ly.flags) & int(LayerFlags.HW_ACCELERATED)) == 0:
                raise ValueError(
                    f"STATE_INOUT v0 requires pure-HW plan; layer {ly_i} is not HW_ACCELERATED."
                )
            if (int(ly.flags) & int(LayerFlags.IM2COL_NEEDED)) != 0:
                raise ValueError(
                    f"STATE_INOUT v0 requires pure-HW plan; layer {ly_i} requires CPU im2col prepass."
                )

        # Shared-offset IN=OUT tensor pair resolution across INPUT (slot 0) and OUTPUT (slot 5).
        in_matches: list[int] = []
        out_matches: list[int] = []
        for t_idx, t in enumerate(self.tensors):
            if len(t.spans) != 1:
                continue
            sp_slot, _sp_flags, sp_off, sp_len, _sp_res = t.spans[0]
            if int(sp_off) != int(s_rec.arena_offset) or int(sp_len) != int(s_rec.byte_size):
                continue
            if 0 <= int(sp_slot) < len(self.buffers):
                owner = int(self.buffers[int(sp_slot)].owner_class)
                if owner == int(plan_gen.LP_BUFFER_OWNER_INPUT):
                    in_matches.append(int(t_idx))
                elif owner == int(plan_gen.LP_BUFFER_OWNER_OUTPUT):
                    out_matches.append(int(t_idx))
        if len(in_matches) != 1 or len(out_matches) != 1:
            raise ValueError(
                f"STATE_INOUT record '{s_rec.name}' at offset {int(s_rec.arena_offset)} must resolve "
                f"uniquely to 1 INPUT tensor and 1 OUTPUT tensor (found in={in_matches}, out={out_matches})."
            )
        t_in_idx = in_matches[0]
        t_out_idx = out_matches[0]
        t_in = self.tensors[t_in_idx]
        t_out = self.tensors[t_out_idx]
        if int(t_in.dtype) != dt or int(t_out.dtype) != dt:
            raise ValueError(
                f"STATE_INOUT tensor dtype mismatch: in={int(t_in.dtype)}, out={int(t_out.dtype)}, rec={dt}."
            )
        if (
            int(t_in.valid_m) != int(t_out.valid_m)
            or int(t_in.valid_n) != int(t_out.valid_n)
            or tuple(t_in.dims) != tuple(t_out.dims)
        ):
            raise ValueError(
                f"STATE_INOUT tensor shape mismatch: in=({t_in.valid_m},{t_in.valid_n}), "
                f"out=({t_out.valid_m},{t_out.valid_n})."
            )
        if (
            int(t_in.layout_kind) != int(plan_gen.LP_LAYOUT_KIND_RAW)
            or int(t_out.layout_kind) != int(plan_gen.LP_LAYOUT_KIND_RAW)
        ):
            raise ValueError(
                f"STATE_INOUT tensors must use RAW layout_kind (0); "
                f"got in={int(t_in.layout_kind)}, out={int(t_out.layout_kind)}."
            )
        if (
            int(t_in.row_stride_bytes) != logical_row_bytes
            or int(t_out.row_stride_bytes) != logical_row_bytes
        ):
            raise ValueError(
                f"STATE_INOUT tensors must be contiguous RAW (stride={logical_row_bytes}); "
                f"got in={int(t_in.row_stride_bytes)}, out={int(t_out.row_stride_bytes)}."
            )

        def _tensor_name(t_obj: _TensorView, fallback: str) -> str:
            nr = int(t_obj.name_ref)
            if nr != int(plan_gen.LP_NAME_REF_NONE) and 0 <= nr < len(self.names):
                return str(self.names[nr])
            return str(fallback)

        self.has_state_inout = True
        self.state_inout_record = s_rec
        self.state_in_name = _tensor_name(t_in, s_rec.name)
        self.state_out_name = _tensor_name(t_out, s_rec.name)
        self.state_in_tensor_index = t_in_idx
        self.state_out_tensor_index = t_out_idx
        self.state_shape = shape
        self.state_in_index = sum(
            1 for i in range(rec_idx)
            if int(self.io_bindings[i].direction) in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)
        )
        self.state_out_index = sum(
            1 for i in range(rec_idx)
            if int(self.io_bindings[i].direction) in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)
        )

    @property
    def state_inout_info(self) -> dict[str, object] | None:
        if not self.has_state_inout or self.state_inout_record is None:
            return None
        s_rec = self.state_inout_record
        return {
            "io_record_name": str(s_rec.name),
            "input_name": str(self.state_in_name),
            "output_name": str(self.state_out_name),
            "input_index": int(self.state_in_index) if self.state_in_index is not None else 0,
            "output_index": int(self.state_out_index) if self.state_out_index is not None else 0,
            "input_tensor_index": self.state_in_tensor_index,
            "output_tensor_index": self.state_out_tensor_index,
            "arena_offset": int(s_rec.arena_offset),
            "byte_size": int(s_rec.byte_size),
            "shape": tuple(self.state_shape),
            "dtype": DType(int(s_rec.dtype)).name,
        }

    def _make_dual_arena(self) -> _DualArena:
        onchip_cap = self._effective_onchip_bytes()
        if not self._isolate_ddr_slots:
            return _DualArena(self.header.arena_bytes, onchip_cap)
        in_io_end = max(
            (
                int(b.arena_offset) + (
                    int(io_binding_storage_bytes(b))
                    if io_binding_requires_prepack(b) else int(b.byte_size)
                )
                for b in self.io_bindings
                if int(b.direction) in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)
            ),
            default=0,
        )
        out_io_end = max(
            (
                int(b.arena_offset) + int(b.byte_size)
                for b in self.io_bindings
                if int(b.direction) in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)
            ),
            default=0,
        )
        in_cap = max(
            int(self.header.arena_bytes),
            int(self.buffers[_V6_SLOT_INPUT].size) if len(self.buffers) > _V6_SLOT_INPUT else 0,
            int(self.header.input_offset) + int(self.header.input_bytes),
            in_io_end,
        )
        out_cap = max(
            int(self.header.arena_bytes),
            int(self.buffers[_V6_SLOT_OUTPUT].size) if len(self.buffers) > _V6_SLOT_OUTPUT else 0,
            int(self.header.output_offset) + int(self.header.output_bytes),
            out_io_end,
        )
        arena_ddr_cap = (
            max(int(self.header.arena_bytes), int(self.buffers[_V6_SLOT_ARENA_DDR].size))
            if len(self.buffers) > _V6_SLOT_ARENA_DDR
            else None
        )
        return _DualArena(
            self.header.arena_bytes,
            onchip_cap,
            input_bytes=in_cap,
            output_bytes=out_cap,
            arena_ddr_bytes=arena_ddr_cap,
        )

    def _validate_state_input_array(self, arr_in: object, binding: _IoView) -> np.ndarray:
        if isinstance(arr_in, (bytes, bytearray, memoryview)):
            raw = bytes(arr_in)
            if len(raw) != int(binding.byte_size):
                raise ValueError(
                    f"STATE_INOUT input '{self.state_in_name}' byte length mismatch: "
                    f"expected {int(binding.byte_size)}, got {len(raw)}."
                )
            return np.frombuffer(raw, dtype=np.uint8)
        arr = np.asarray(arr_in)
        expected_dt = _np_dt(int(binding.dtype))
        if arr.dtype != expected_dt:
            raise ValueError(
                f"STATE_INOUT input '{self.state_in_name}' dtype mismatch: "
                f"expected {expected_dt}, got {arr.dtype}."
            )
        expected_shape = tuple(self.state_shape)
        expected_elems = int(np.prod(expected_shape)) if expected_shape else 0
        t_in = self.tensors[self.state_in_tensor_index] if self.state_in_tensor_index is not None else None
        allowed_shapes = {expected_shape, (expected_elems,)}
        if t_in is not None:
            allowed_shapes.add((int(t_in.valid_m), int(t_in.valid_n)))
            allowed_shapes.add((int(t_in.valid_m), 1, int(t_in.valid_n)))
            allowed_shapes.add((1, int(t_in.valid_m), int(t_in.valid_n)))
        if tuple(arr.shape) not in allowed_shapes:
            raise ValueError(
                f"STATE_INOUT input '{self.state_in_name}' shape mismatch: "
                f"expected {expected_shape}, got {tuple(arr.shape)}."
            )
        if arr.nbytes != int(binding.byte_size):
            raise ValueError(
                f"STATE_INOUT input '{self.state_in_name}' byte length mismatch: "
                f"expected {int(binding.byte_size)}, got {arr.nbytes}."
            )
        return np.ascontiguousarray(arr).view(np.uint8).reshape(-1)

    def _effective_hw_config(self) -> HardwareConfig:
        if self.hw_config is not None:
            return self.hw_config
        geom = self.hw_geometry
        return HardwareConfig(
            tile_m             = self.tile_m,
            tile_n             = self.tile_n,
            tile_k             = self.tile_k,
            simd_k             = self.simd_k,
            lanes_n            = int(geom.lanes_n) if int(geom.lanes_n) > 0 else 8,
            dma_bus_width      = int(geom.dma_bus_width) if int(geom.dma_bus_width) > 0 else _V6_EPILOGUE_RECORD_BYTES8,
            onchip_arena_bytes = max(0, int(geom.onchip_arena_bytes)),
            features           = HWFeature.FULL,
        )

    def _effective_onchip_bytes(self) -> int:
        if self.hw_config is not None:
            return int(self.hw_config.onchip_arena_bytes)
        return max(0, int(self.hw_geometry.onchip_arena_bytes))

    def _primary_input_binding(self) -> _IoView | None:
        return next(
            (b for b in self.io_bindings if int(b.direction) in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)),
            None,
        )

    def _prepack_primary_input(self, input_q: np.ndarray) -> tuple[bytes, int]:
        """Return `(arena_bytes, arena_offset)` applying v6 IO prepack metadata."""
        in_raw = np.ascontiguousarray(input_q).view(np.uint8).reshape(-1)
        b = self._primary_input_binding()
        if b is not None and io_binding_requires_prepack(b):
            if in_raw.nbytes != int(b.byte_size):
                raise ValueError(
                    f"Input byte length mismatch: expected logical {int(b.byte_size)}, got {in_raw.nbytes}."
                )
            return prepack_io_bytes(b, in_raw), int(b.arena_offset)
        if in_raw.nbytes != self.header.input_bytes:
            raise ValueError(
                f"Input byte length mismatch: expected {self.header.input_bytes}, got {in_raw.nbytes}."
            )
        return in_raw.tobytes(), int(self.header.input_offset)

    def run(
        self,
        input_q: np.ndarray,
        return_arena: bool = False,
        max_k_chunk: int | None = None,
    ) -> np.ndarray | tuple[np.ndarray, bytearray]:
        """Execute all layers in topological order inside a simulated physical DDR arena."""
        if self.has_state_inout:
            in_bindings = [
                b for b in self.io_bindings
                if int(b.direction) in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)
            ]
            if len(in_bindings) != 1:
                raise ValueError(
                    f"STATE_INOUT package has {len(in_bindings)} inputs (missing state/input binding); "
                    "use run_multi() to bind all inputs including the state tensor."
                )
            s_raw = self._validate_state_input_array(input_q, in_bindings[0])
            in_arena, in_off = s_raw.tobytes(), int(in_bindings[0].arena_offset)
        else:
            in_arena, in_off = self._prepack_primary_input(input_q)

        dual_arena = self._make_dual_arena()
        _write_blob(_arena_target(dual_arena, False, slot=0), in_off, in_arena)

        prev_k_chunk = self.max_k_chunk
        if max_k_chunk is not None:
            self.max_k_chunk = max(0, int(max_k_chunk))
        try:
            self.aborted = False
            self.last_error_code = LITENPU_OK
            self.last_error_message = ""
            self.last_hw_cycles = 0
            self.layer_hw_cycles = []
            self.last_copy2d_count = 0
            self.last_copy2d_ops = []
            for layer_idx, (step_idx, layer) in enumerate(zip(self._layer_step_indices, self.layers)):
                self._trigger_fault_if_armed(layer_idx)
                cyc_before = self.last_hw_cycles
                self._execute_layer(dual_arena, layer, step_idx=step_idx)
                self.layer_hw_cycles.append(self.last_hw_cycles - cyc_before)
        except Exception as exc:
            dual_arena.clear()
            self.last_onchip_arena = bytearray(len(dual_arena.onchip))
            self.aborted = True
            self.last_error_code = int(exc.code) if isinstance(exc, V6PackageError) else LITENPU_ERR_CORE_RESET
            self.last_error_message = str(exc)
            self._fault_hook = None
            raise
        finally:
            self.max_k_chunk = prev_k_chunk

        self.last_onchip_arena = dual_arena.onchip
        out_np_dt = _np_dt(self.header.output_dtype)
        out_buf = np.frombuffer(
            _arena_target(dual_arena, False, slot=5),
            dtype=out_np_dt,
            count=self.header.output_bytes // out_np_dt.itemsize,
            offset=self.header.output_offset,
        ).copy()
        if self.has_state_inout and self.state_shape:
            out_shaped = out_buf.reshape(self.state_shape)
        else:
            prod_layer = next(
                (
                    ly for ly in reversed(self.layers)
                    if not ly.out_onchip and ly.op_type != int(OpType.NOP) and int(ly.out_arena_off) == int(self.header.output_offset)
                ),
                self.layers[-1] if self.layers else None,
            )
            if prod_layer is not None and (prod_layer.out_h * prod_layer.out_w * prod_layer.out_c * out_np_dt.itemsize) == self.header.output_bytes:
                out_shaped = out_buf.reshape(prod_layer.out_h, prod_layer.out_w, prod_layer.out_c)
            else:
                out_shaped = out_buf

        if return_arena:
            return out_shaped, dual_arena.ddr
        return out_shaped

    def run_multi(
        self,
        inputs: dict[str, np.ndarray] | list[np.ndarray] | tuple[np.ndarray, ...],
        return_arena: bool = False,
        max_k_chunk: int | None = None,
    ) -> dict[str, np.ndarray] | tuple[dict[str, np.ndarray], bytearray]:
        """Execute multi-input / multi-output packages and return named NHWC outputs."""
        if not self.io_bindings:
            if isinstance(inputs, dict):
                if len(inputs) != 1:
                    raise ValueError(f"Single-IO package requires 1 input, got {len(inputs)}.")
                x_in = next(iter(inputs.values()))
            else:
                if len(inputs) != 1:
                    raise ValueError(f"Single-IO package requires 1 input, got {len(inputs)}.")
                x_in = inputs[0]
            res = self.run(x_in, return_arena=return_arena, max_k_chunk=max_k_chunk)
            if return_arena:
                out_arr, ddr_buf = res
                return {"output": out_arr}, ddr_buf
            return {"output": res}

        in_bindings  = [b for b in self.io_bindings if b.direction in (IO_DIR_INPUT, IO_DIR_STATE_INOUT)]
        out_bindings = [b for b in self.io_bindings if b.direction in (IO_DIR_OUTPUT, IO_DIR_STATE_INOUT)]
        if isinstance(inputs, dict):
            in_map = inputs
        else:
            if len(inputs) != len(in_bindings):
                raise ValueError(f"Expected {len(in_bindings)} positional inputs, got {len(inputs)}.")
            in_map = {}
            for b, arr in zip(in_bindings, inputs):
                key_name = (
                    self.state_in_name
                    if (int(b.direction) == int(IO_DIR_STATE_INOUT) and self.state_in_name)
                    else b.name
                )
                in_map[key_name] = arr

        dual_arena = self._make_dual_arena()
        in_slot_mem = _arena_target(dual_arena, False, slot=0)
        consumed_keys: set[str] = set()
        for b in in_bindings:
            is_state_b = int(b.direction) == int(IO_DIR_STATE_INOUT)
            if is_state_b:
                cand_names: list[str] = []
                if self.state_in_name:
                    cand_names.append(self.state_in_name)
                if b.name and b.name not in cand_names:
                    cand_names.append(b.name)
                matched = [k for k in cand_names if k in in_map]
                if len(matched) > 1:
                    raise ValueError(
                        f"Duplicate STATE_INOUT input bindings provided for {matched!r}."
                    )
                if len(matched) == 1:
                    consumed_keys.add(matched[0])
                    arr_in = in_map[matched[0]]
                elif len(in_bindings) == 1 and len(in_map) == 1 and not isinstance(inputs, dict):
                    only_k = next(iter(in_map.keys()))
                    consumed_keys.add(only_k)
                    arr_in = in_map[only_k]
                else:
                    raise KeyError(
                        f"Missing required STATE_INOUT input '{self.state_in_name or b.name}' for package."
                    )
                in_raw = self._validate_state_input_array(arr_in, b)
                in_arena = in_raw.tobytes()
            else:
                if b.name in in_map:
                    consumed_keys.add(b.name)
                    arr_in = in_map[b.name]
                elif len(in_bindings) == 1 and len(in_map) == 1:
                    only_k = next(iter(in_map.keys()))
                    consumed_keys.add(only_k)
                    arr_in = in_map[only_k]
                else:
                    raise KeyError(f"Missing required input '{b.name}' for package.")
                in_raw = np.ascontiguousarray(arr_in).view(np.uint8).reshape(-1)
                if in_raw.nbytes != b.byte_size:
                    raise ValueError(
                        f"Input '{b.name}' byte length mismatch: expected {b.byte_size}, got {in_raw.nbytes}."
                    )
                if io_binding_requires_prepack(b):
                    in_arena = prepack_io_bytes(b, in_raw)
                else:
                    in_arena = in_raw.tobytes()
            _write_blob(in_slot_mem, b.arena_offset, in_arena)

        if self.has_state_inout and isinstance(inputs, dict):
            extra_keys = sorted(set(in_map.keys()) - consumed_keys)
            if extra_keys:
                raise KeyError(f"Unknown input binding(s) for STATE_INOUT package: {extra_keys!r}.")

        prev_k_chunk = self.max_k_chunk
        if max_k_chunk is not None:
            self.max_k_chunk = max(0, int(max_k_chunk))
        try:
            self.aborted = False
            self.last_error_code = LITENPU_OK
            self.last_error_message = ""
            self.last_hw_cycles = 0
            self.layer_hw_cycles = []
            self.last_copy2d_count = 0
            self.last_copy2d_ops = []
            for layer_idx, (step_idx, layer) in enumerate(zip(self._layer_step_indices, self.layers)):
                self._trigger_fault_if_armed(layer_idx)
                cyc_before = self.last_hw_cycles
                self._execute_layer(dual_arena, layer, step_idx=step_idx)
                self.layer_hw_cycles.append(self.last_hw_cycles - cyc_before)
        except Exception as exc:
            dual_arena.clear()
            self.last_onchip_arena = bytearray(len(dual_arena.onchip))
            self.aborted = True
            self.last_error_code = int(exc.code) if isinstance(exc, V6PackageError) else LITENPU_ERR_CORE_RESET
            self.last_error_message = str(exc)
            self._fault_hook = None
            raise
        finally:
            self.max_k_chunk = prev_k_chunk

        self.last_onchip_arena = dual_arena.onchip
        out_slot_mem = _arena_target(dual_arena, False, slot=5)
        alias_counts: dict[int, int] = {}
        for ob in out_bindings:
            off = int(ob.arena_offset)
            alias_counts[off] = alias_counts.get(off, 0) + 1

        outputs: dict[str, np.ndarray] = {}
        for idx, ob in enumerate(out_bindings):
            is_state_out = int(ob.direction) == int(IO_DIR_STATE_INOUT)
            out_np_dt = _np_dt(ob.dtype)
            elem_b    = int(out_np_dt.itemsize)
            out_buf = np.frombuffer(
                out_slot_mem,
                dtype=out_np_dt,
                count=ob.byte_size // elem_b,
                offset=ob.arena_offset,
            ).copy()
            if is_state_out and self.state_shape:
                out_arr = out_buf.reshape(self.state_shape)
                out_key = (
                    self.state_out_name
                    if self.state_out_name
                    else (ob.name if ob.name else (f"output_{idx}" if len(out_bindings) > 1 else "output"))
                )
            else:
                c_hint = (int(ob.row_stride_bytes) // elem_b) if (
                    int(ob.row_stride_bytes) >= elem_b and (int(ob.row_stride_bytes) % elem_b) == 0
                ) else 0
                prod_layer = next(
                    (
                        ly for ly in reversed(self.layers)
                        if (not ly.out_onchip) and
                        ly.op_type != int(OpType.NOP) and
                        int(ly.out_arena_off) == int(ob.arena_offset) and
                        (c_hint == 0 or int(ly.out_c) == c_hint)
                    ),
                    None,
                )
                if (
                    alias_counts.get(int(ob.arena_offset), 0) <= 1 and
                    prod_layer is not None and
                    (prod_layer.out_h * prod_layer.out_w * prod_layer.out_c * elem_b) == ob.byte_size
                ):
                    out_arr = out_buf.reshape(prod_layer.out_h, prod_layer.out_w, prod_layer.out_c)
                else:
                    ob_shp = _nhwc_shape_from_io_binding(ob, elem_b)
                    if ob_shp is not None:
                        out_arr = out_buf.reshape(ob_shp)
                    elif prod_layer is not None and (prod_layer.out_h * prod_layer.out_w * prod_layer.out_c * elem_b) == ob.byte_size:
                        out_arr = out_buf.reshape(prod_layer.out_h, prod_layer.out_w, prod_layer.out_c)
                    else:
                        out_arr = out_buf
                out_key = ob.name if ob.name else (f"output_{idx}" if len(out_bindings) > 1 else "output")
            outputs[out_key] = out_arr

        if return_arena:
            return outputs, dual_arena.ddr
        return outputs

    def _execute_layer(
        self,
        arena: bytearray | _DualArena,
        layer: _LayerView,
        *,
        step_idx: int | None = None,
    ) -> None:
        flags = LayerFlags(layer.flags)
        op = OpType(layer.op_type)
        if op == OpType.NOP:
            return
        eff_step_idx = step_idx if step_idx is not None else self._layer_id_to_step_idx.get(id(layer))
        if eff_step_idx is not None and eff_step_idx in self._copy2d_staging_steps:
            self._execute_copy2d_staging(arena, layer, eff_step_idx, self._copy2d_staging_steps[eff_step_idx])
            return
        tn = self.tile_n
        s1_str = _src1_stride(layer, tn)
        s2_str = _src2_stride(layer, tn)
        dst_str = _dst_stride(layer, tn)
        out_np_dt = _np_dt(layer.out_dtype_code)
        in_mem  = _arena_target(arena, layer.in_onchip, slot=layer.input_slot)
        in2_mem = _arena_target(arena, layer.in2_onchip, slot=layer.input2_slot)
        out_mem = _arena_target(arena, layer.out_onchip, slot=layer.output_slot)
        ddr_slot = _V6_SLOT_ARENA_DDR if len(self.buffers) > _V6_SLOT_ARENA_DDR else None
        ddr_mem = _arena_target(arena, False, slot=ddr_slot)

        if op in (OpType.GEMM, OpType.CONV2D) and (LayerFlags.HW_ACCELERATED in flags):
            tm, tk, sk = self.tile_m, self.tile_k, self.simd_k
            eff_cfg = self._effective_hw_config()
            m_logical = layer.out_h * layer.out_w or layer.m_padded
            m_tiles = align_up(m_logical, tm) // tm
            groups = max(1, int(layer.aux_u16)) if op == OpType.CONV2D else 1
            c_in_g = layer.in_c // groups
            c_out_g = layer.out_c // groups
            n_pad_g = layer.n_padded // groups
            n_tiles_g = n_pad_g // tn
            k_padded = layer.k_padded
            per_ch = (LayerFlags.PER_CHANNEL_REQ in flags)
            fused_lut = (LayerFlags.FUSED_LUT in flags)
            asym_wzp = (LayerFlags.ASYM_WEIGHT_ZP in flags)
            w_is_4b = layer.w_dtype in (int(DType.INT4), int(DType.UINT4))
            w_is_u4 = (layer.w_dtype == int(DType.UINT4))
            grp_quant = (LayerFlags.GROUP_QUANT in flags)
            group_size = (1 << (int(layer.reserved1) & 0x0F)) if grp_quant else 0
            if grp_quant and (not w_is_4b or group_size not in LOWBIT_GROUP_SIZES or (group_size % tk) != 0):
                raise ValueError(f"Invalid GROUP_QUANT configuration: w_dtype={layer.w_dtype}, group_size={group_size}.")

            pre_dt = (
                int(DType.UINT8)
                if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
            )
            out_is_i32 = (pre_dt == int(DType.INT32))
            if out_is_i32 and (
                op != OpType.GEMM or groups != 1 or fused_lut or per_ch
                or (LayerFlags.TILE_BLOCKED_OUT in flags)
                or (LayerFlags.SPATIAL_IM2COL in flags)
                or (asym_wzp and not grp_quant)
            ):
                _v6_fail(
                    LITENPU_ERR_BAD_PLAN,
                    f"GEMM INT32 direct-out layer violates mode/flag invariants (op={op.name}, flags=0x{int(flags):x}).",
                )

            lut_slice = None
            if fused_lut:
                epi_rec_bytes = (layer.n_padded * _V6_EPILOGUE_RECORD_BYTES) if per_ch else _V6_EPILOGUE_RECORD_BYTES
                lut_off = layer.epilogue_pkg_off + align_up(epi_rec_bytes, LITENPU_ALIGN_BYTES)
                lut_slice = self.epilogue_mv[lut_off:lut_off + 256]

            out_mat = np.zeros(
                (layer.m_padded, layer.n_padded),
                dtype=(np.int32 if out_is_i32 else np.int8),
            )
            in_tile_blocked  = (LayerFlags.TILE_BLOCKED_IN in flags) and (LayerFlags.IM2COL_NEEDED not in flags) and (LayerFlags.SPATIAL_IM2COL not in flags)
            out_tile_blocked = (LayerFlags.TILE_BLOCKED_OUT in flags)
            out_pad64        = (LayerFlags.PAD64_OUT in flags)

            n_groups_lanes = (tn + eff_cfg.lanes_n - 1) // max(1, eff_cfg.lanes_n)
            k_steps = k_padded // sk
            double_k = w_is_4b and is_w4_double_k(eff_cfg)
            nt_w_bytes = (
                w4_ntile_weight_bytes(k_padded, eff_cfg, group_size)
                if w_is_4b else (tn * k_padded)
            )
            w_grp_bytes = n_tiles_g * nt_w_bytes

            group_scratch_bytes = int(layer.m_padded) * int(layer.k_padded)
            for g in range(groups):
                if LayerFlags.IM2COL_NEEDED in flags:
                    act_base = layer.in2_arena_off + g * group_scratch_bytes
                    materialize_hw_input_buffer(
                        arena,
                        layer,
                        tile_n=tn,
                        group_idx=g,
                        num_groups=groups,
                        dst_offset=act_base,
                        dst_slot=ddr_slot,
                    )
                    act_mem = ddr_mem
                    act_stride = k_padded
                elif LayerFlags.SPATIAL_IM2COL in flags:
                    act_mem = in_mem
                    act_base = layer.in_arena_off + g * align_up(c_in_g, tk)
                    act_stride = s1_str
                else:
                    act_mem = in_mem
                    act_base = layer.in_arena_off + g * c_in_g
                    act_stride = s1_str

                w_g_off = layer.weight_pkg_off + g * w_grp_bytes
                w_group = None
                w4_unp_g = None
                gm_unp_g = None
                gz_unp_g = None
                if w_is_4b:
                    w4_unp_g, gm_unp_g, gz_unp_g = unpack_weights_w4_from_tiles(
                        self.weights_mv[w_g_off:w_g_off + w_grp_bytes],
                        n_padded   = n_pad_g,
                        k_padded   = k_padded,
                        cfg        = eff_cfg,
                        is_uint4   = w_is_u4,
                        group_size = group_size,
                    )
                else:
                    w_group = np.frombuffer(
                        self.weights_mv,
                        dtype=np.int8,
                        count=n_pad_g * k_padded,
                        offset=w_g_off,
                    ).reshape(n_tiles_g, k_padded // sk, tn, sk)

                epi_g_base = layer.epilogue_pkg_off + (g * n_pad_g * _V6_EPILOGUE_RECORD_BYTES if per_ch else 0)

                for nt in range(n_tiles_g):
                    if out_is_i32:
                        epi_slice = b""
                    else:
                        epi_off = epi_g_base + (nt * tn * _V6_EPILOGUE_RECORD_BYTES if per_ch else 0)
                        epi_len = (tn * _V6_EPILOGUE_RECORD_BYTES) if per_ch else _V6_EPILOGUE_RECORD_BYTES
                        epi_slice = self.epilogue_mv[epi_off:epi_off + epi_len]
                    c0_nt, c1_nt = nt * tn, (nt + 1) * tn

                    for mt in range(m_tiles):
                        eff_m = min(tm, m_logical - mt * tm)
                        if LayerFlags.SPATIAL_IM2COL in flags:
                            act_rows = _extract_spatial_im2col_tile(
                                act_mem, layer, act_base, act_stride, mt, tm, tk
                            )
                        else:
                            act_rows = _read_gemm_act_tile(
                                act_mem, act_base, act_stride, mt, eff_m, k_padded, tm, tk,
                                tile_blocked=in_tile_blocked,
                                is_onchip=(layer.in_onchip and (LayerFlags.IM2COL_NEEDED not in flags)),
                            )

                        if self.max_k_chunk > 0 and (LayerFlags.SPATIAL_IM2COL not in flags):
                            k_unit = max(tk, group_size)
                            k_step_max = max(k_unit, (self.max_k_chunk // k_unit) * k_unit)
                            acc_cur: np.ndarray | None = None
                            rsum_cur = np.zeros((tm,), dtype=np.int32)
                            out_tile = None
                            for k_off in range(0, k_padded, k_step_max):
                                k_chunk = min(k_step_max, k_padded - k_off)
                                is_last = (k_off + k_chunk) >= k_padded
                                ks0, ks1 = k_off // sk, (k_off + k_chunk) // sk
                                g0 = (k_off // group_size) if group_size > 0 else 0
                                g1 = ((k_off + k_chunk + group_size - 1) // group_size) if group_size > 0 else 0
                                acc_cur, out_tile = emulate_single_tile(
                                    act_rows_i8           = act_rows[:, k_off : k_off + k_chunk],
                                    weight_tile_packed_i8 = None if w_is_4b else w_group[nt, ks0:ks1],
                                    epilogue_bytes        = epi_slice,
                                    tile_m                = tm,
                                    tile_n                = tn,
                                    simd_k                = sk,
                                    per_channel           = per_ch,
                                    out_zp                = layer.out_zp,
                                    clamp_min             = layer.clamp_min,
                                    clamp_max             = layer.clamp_max,
                                    accum_init            = (k_off == 0),
                                    accum_out             = is_last,
                                    prev_acc_i32          = acc_cur,
                                    prev_row_sum_i32      = rsum_cur,
                                    in_dtype              = layer.in_dtype,
                                    w_dtype               = layer.w_dtype,
                                    out_dtype             = pre_dt,
                                    asym_w_zp             = asym_wzp,
                                    fused_lut             = fused_lut,
                                    lut_bytes             = lut_slice,
                                    tile_k                = tk,
                                    w4_unpacked_nk        = w4_unp_g[c0_nt:c1_nt, k_off : k_off + k_chunk] if w_is_4b else None,
                                    group_size            = group_size,
                                    g_mult_ng             = gm_unp_g[c0_nt:c1_nt, g0:g1] if (w_is_4b and gm_unp_g is not None) else None,
                                    g_wzp_ng              = gz_unp_g[c0_nt:c1_nt, g0:g1] if (w_is_4b and gz_unp_g is not None) else None,
                                )
                            assert out_tile is not None
                        else:
                            _, out_tile = emulate_single_tile(
                                act_rows_i8           = act_rows,
                                weight_tile_packed_i8 = None if w_is_4b else w_group[nt],
                                epilogue_bytes        = epi_slice,
                                tile_m                = tm,
                                tile_n                = tn,
                                simd_k                = sk,
                                per_channel           = per_ch,
                                out_zp                = layer.out_zp,
                                clamp_min             = layer.clamp_min,
                                clamp_max             = layer.clamp_max,
                                in_dtype              = layer.in_dtype,
                                w_dtype               = layer.w_dtype,
                                out_dtype             = pre_dt,
                                asym_w_zp             = asym_wzp,
                                fused_lut             = fused_lut,
                                lut_bytes             = lut_slice,
                                tile_k                = tk,
                                w4_unpacked_nk        = w4_unp_g[c0_nt:c1_nt] if w_is_4b else None,
                                group_size            = group_size,
                                g_mult_ng             = gm_unp_g[c0_nt:c1_nt] if (w_is_4b and gm_unp_g is not None) else None,
                                g_wzp_ng              = gz_unp_g[c0_nt:c1_nt] if (w_is_4b and gz_unp_g is not None) else None,
                            )
                        col0 = g * n_pad_g + nt * tn
                        out_mat[mt * tm:mt * tm + eff_m, col0:col0 + tn] = out_tile[:eff_m]
                        if out_tile_blocked:
                            tb_off = layer.out_arena_off + (mt * (layer.n_padded // tn) + (g * n_tiles_g + nt)) * (tm * tn)
                            _write_blob(
                                out_mem,
                                tb_off,
                                np.ascontiguousarray(out_tile[:eff_m]).tobytes(),
                                is_onchip=layer.out_onchip,
                            )
                        tile_cyc = (
                            ((k_steps // 2) * eff_m * n_groups_lanes)
                            if double_k
                            else (k_steps * eff_m * n_groups_lanes)
                        )
                        self.last_hw_cycles += max(1, int(tile_cyc))

            if out_tile_blocked:
                pass
            elif groups > 1 and n_pad_g > c_out_g:
                gathered = np.empty((m_logical, layer.out_c), dtype=np.int8)
                for g in range(groups):
                    gathered[:, g * c_out_g:(g + 1) * c_out_g] = (
                        out_mat[:m_logical, g * n_pad_g:g * n_pad_g + c_out_g]
                    )
                _write_rows_2d(out_mem, layer.out_arena_off, gathered, dst_str)
            elif out_pad64:
                _write_rows_2d(out_mem, layer.out_arena_off, out_mat[:m_logical, :layer.n_padded], dst_str)
            elif (LayerFlags.STRIDED_OUT not in flags) and layer.n_padded > layer.out_c and m_logical > 1:
                compacted = np.ascontiguousarray(out_mat[:m_logical, :layer.out_c])
                raw_out = compacted.astype("<i4").tobytes() if out_is_i32 else compacted.tobytes()
                _write_blob(out_mem, layer.out_arena_off, raw_out, is_onchip=layer.out_onchip)
            else:
                mat_out = np.ascontiguousarray(out_mat[:m_logical])
                raw_out = mat_out.astype("<i4").tobytes() if out_is_i32 else mat_out.tobytes()
                _write_blob(
                    out_mem,
                    layer.out_arena_off,
                    raw_out,
                    is_onchip=layer.out_onchip,
                )

        elif op in (OpType.GEMM, OpType.CONV2D):
            # CPU fallback path (`HW_ACCELERATED == 0`), matching `litenpu_gemm_ex` / `litenpu_conv2d_nhwc_ex`.
            tk, sk = self.tile_k, self.simd_k
            eff_cfg = self._effective_hw_config()
            m_rows = layer.out_h * layer.out_w
            groups = max(1, int(layer.aux_u16)) if op == OpType.CONV2D else 1
            c_in_g = layer.in_c // groups
            c_out_g = layer.out_c // groups
            n_pad_g = align_up(c_out_g, tn)
            n_tiles_g = n_pad_g // tn
            per_ch = (LayerFlags.PER_CHANNEL_REQ in flags)
            fused_lut = (LayerFlags.FUSED_LUT in flags)
            asym_wzp = (LayerFlags.ASYM_WEIGHT_ZP in flags)
            sp_im2col = (LayerFlags.SPATIAL_IM2COL in flags)
            w_is_4b = layer.w_dtype in (int(DType.INT4), int(DType.UINT4))
            w_is_u4 = (layer.w_dtype == int(DType.UINT4))
            grp_quant = (LayerFlags.GROUP_QUANT in flags)
            group_size = (1 << (int(layer.reserved1) & 0x0F)) if grp_quant else 0
            pre_dt = (
                int(DType.UINT8)
                if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
            )
            in_np_dt = _np_dt(layer.in_dtype)
            if LayerFlags.TILE_BLOCKED_IN in flags:
                x_in_2d = _read_tile_blocked_2d(
                    in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, self.tile_m, tk, in_np_dt
                )
            else:
                x_in_2d = _read_rows_2d(in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, in_np_dt)

            lut_slice = None
            if fused_lut:
                n_rec_cnt = layer.n_padded if layer.n_padded >= layer.out_c else align_up(layer.out_c, tn)
                epi_rec_b = (n_rec_cnt * _V6_EPILOGUE_RECORD_BYTES) if per_ch else _V6_EPILOGUE_RECORD_BYTES
                lut_off = layer.epilogue_pkg_off + align_up(epi_rec_b, LITENPU_ALIGN_BYTES)
                lut_slice = self.epilogue_mv[lut_off:lut_off + 256]

            if op == OpType.CONV2D:
                kh, kw, sh, sw = layer.unpack_kernel()
                dh = ((layer.reserved0 >> 4) & 0xF) or 1
                dw = (layer.reserved0 & 0xF) or 1
                pad_t, pad_l, pad_b, pad_r = _unpack_pads(layer.pads_packed)
                c_k_step = align_up(c_in_g, tk) if sp_im2col else c_in_g
                k_total = kh * kw * c_k_step
            else:
                kh = kw = sh = sw = dh = dw = 1
                pad_t = pad_l = pad_b = pad_r = 0
                c_k_step = c_in_g
                k_total = c_in_g

            k_padded = layer.k_padded if layer.k_padded >= k_total else align_up(k_total, tk)
            nt_w_bytes = (
                w4_ntile_weight_bytes(k_padded, eff_cfg, group_size)
                if w_is_4b else (tn * k_padded)
            )
            w_grp_bytes = n_tiles_g * nt_w_bytes
            x_nhwc = x_in_2d.reshape(layer.in_h, layer.in_w, layer.in_c)
            zp_cast = np.uint8(layer.in_zp & 0xFF).view(in_np_dt)

            y_groups: list[np.ndarray] = []
            for g in range(groups):
                if op == OpType.CONV2D:
                    xg = np.ascontiguousarray(x_nhwc[:, :, g * c_in_g:(g + 1) * c_in_g])
                    if pad_t or pad_l or pad_b or pad_r:
                        xg_pad = np.pad(xg, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=zp_cast)
                    else:
                        xg_pad = xg
                    s_h, s_w, s_c = xg_pad.strides
                    patches = np.lib.stride_tricks.as_strided(
                        xg_pad,
                        shape=(layer.out_h, layer.out_w, kh, kw, c_in_g),
                        strides=(s_h * sh, s_w * sw, s_h * dh, s_w * dw, s_c),
                    )
                    if sp_im2col and c_k_step > c_in_g:
                        p_pad = np.full((layer.out_h, layer.out_w, kh, kw, c_k_step), zp_cast, dtype=in_np_dt)
                        p_pad[..., :c_in_g] = patches
                        x_mat = p_pad.reshape(m_rows, k_total)
                    else:
                        x_mat = np.ascontiguousarray(patches).reshape(m_rows, k_total)
                else:
                    x_mat = x_in_2d

                w_g_off = layer.weight_pkg_off + g * w_grp_bytes
                out_is_i32_cpu = (pre_dt == int(DType.INT32))
                eff_b_g = np.zeros((c_out_g,), dtype=np.int32)
                mult_g = np.zeros((c_out_g,), dtype=np.int32)
                rsh_g = np.zeros((c_out_g,), dtype=np.uint8)
                wzp_g = np.zeros((c_out_g,), dtype=np.int8)
                if not out_is_i32_cpu:
                    for oc_g in range(c_out_g):
                        epi_idx = (
                            (g * n_pad_g + oc_g)
                            if (groups > 1 and layer.n_padded >= groups * n_pad_g)
                            else (g * c_out_g + oc_g)
                        ) if per_ch else 0
                        rec = ChannelEpilogue.unpack(
                            self.epilogue_mv[layer.epilogue_pkg_off + epi_idx * _V6_EPILOGUE_RECORD_BYTES:layer.epilogue_pkg_off + (epi_idx + 1) * _V6_EPILOGUE_RECORD_BYTES]
                        )
                        eff_b_g[oc_g] = rec.effective_bias
                        mult_g[oc_g] = rec.mult
                        rsh_g[oc_g] = rec.rshift
                        wzp_g[oc_g] = rec.w_zp if asym_wzp else 0

                if w_is_4b:
                    w4_pad, gm_pad, gz_pad = unpack_weights_w4_from_tiles(
                        self.weights_mv[w_g_off:w_g_off + w_grp_bytes],
                        n_padded   = n_pad_g,
                        k_padded   = k_padded,
                        cfg        = eff_cfg,
                        is_uint4   = w_is_u4,
                        group_size = group_size,
                    )
                    yg_res = eval_w4_gemm_from_params(
                        x_mk         = x_mat,
                        w_nk         = w4_pad[:c_out_g, :k_total],
                        eff_bias_i32 = eff_b_g,
                        mult_i32     = mult_g,
                        rshift_u8    = rsh_g,
                        out_zp       = layer.out_zp,
                        clamp_min    = layer.clamp_min,
                        clamp_max    = layer.clamp_max,
                        in_dtype     = DType(layer.in_dtype),
                        w_dtype      = DType(layer.w_dtype),
                        out_dtype    = DType(pre_dt),
                        wzp_s8       = wzp_g,
                        group_size   = group_size,
                        g_mult_u16   = gm_pad[:c_out_g] if gm_pad is not None else None,
                        g_wzp_s8     = gz_pad[:c_out_g] if gz_pad is not None else None,
                        lut_bytes    = lut_slice,
                    )
                    yg_out = yg_res if out_is_i32_cpu else yg_res.view(np.uint8)
                else:
                    w8_pack = np.frombuffer(
                        self.weights_mv, dtype=np.int8, count=n_pad_g * k_padded, offset=w_g_off
                    )
                    w8_pad = _unpack_weights_from_tiles(w8_pack, n_pad_g, k_padded, tn, sk)[:c_out_g, :k_total]
                    x_s8 = ((x_mat.view(np.uint8) ^ 0x80).view(np.int8) if layer.in_dtype == int(DType.UINT8) else x_mat.view(np.int8)).astype(np.int32)
                    w_s8 = ((w8_pad.view(np.uint8) ^ 0x80).view(np.int8) if layer.w_dtype == int(DType.UINT8) else w8_pad).astype(np.int32)
                    acc_g = (x_s8 @ (w_s8 - wzp_g.astype(np.int32)[:, None]).T).astype(np.int32)
                    if out_is_i32_cpu:
                        yg_out = acc_g
                    else:
                        pre_is_u8 = (pre_dt == int(DType.UINT8))
                        zp_s8 = _s8_from_byte((layer.out_zp & 0xFF) ^ 0x80) if pre_is_u8 else _s8_from_byte(layer.out_zp)
                        cmin_s = _s8_from_byte(max(0, min(255, int(layer.clamp_min))) ^ 0x80) if pre_is_u8 else max(-128, min(127, int(layer.clamp_min)))
                        cmax_s = _s8_from_byte(max(0, min(255, int(layer.clamp_max))) ^ 0x80) if pre_is_u8 else max(-128, min(127, int(layer.clamp_max)))
                        q_s8 = requantize_int32(acc_g, eff_b_g[None, :], mult_g[None, :], rsh_g[None, :], zp_out=zp_s8, clamp_min=cmin_s, clamp_max=cmax_s, out_dtype=np.int8)
                        yg_out = (q_s8.view(np.uint8) ^ 0x80) if pre_is_u8 else q_s8.view(np.uint8)
                        if lut_slice is not None:
                            lut_arr = np.frombuffer(lut_slice, dtype=np.uint8, count=256)
                            yg_out = lut_arr[yg_out]
                y_groups.append(yg_out)

            out_2d = np.concatenate(y_groups, axis=1) if groups > 1 else y_groups[0]
            if pre_dt == int(DType.INT32):
                _write_rows_2d(out_mem, layer.out_arena_off, out_2d.astype(np.int32), dst_str)
            elif LayerFlags.TILE_BLOCKED_OUT in flags:
                tm_c       = self.tile_m
                n_pad_tot  = groups * n_pad_g
                n_tiles_c  = n_pad_tot // tn
                m_tiles_c  = align_up(m_rows, tm_c) // tm_c
                lut_arr_t  = np.frombuffer(lut_slice, dtype=np.uint8, count=256) if lut_slice is not None else None
                tail_b     = int(lut_arr_t[layer.out_zp & 0xFF]) if lut_arr_t is not None else (layer.out_zp & 0xFF)
                pad_mat    = np.full((m_tiles_c * tm_c, n_pad_tot), tail_b, dtype=np.uint8)
                pad_mat[:m_rows, :layer.out_c] = out_2d
                for mt_c in range(m_tiles_c):
                    eff_m_c = min(tm_c, m_rows - mt_c * tm_c)
                    for nt_c in range(n_tiles_c):
                        tb_off = layer.out_arena_off + (mt_c * n_tiles_c + nt_c) * (tm_c * tn)
                        blk    = np.ascontiguousarray(pad_mat[mt_c * tm_c : mt_c * tm_c + eff_m_c, nt_c * tn : (nt_c + 1) * tn])
                        _write_blob(out_mem, tb_off, blk.tobytes())
            elif ((LayerFlags.STRIDED_OUT in flags) or (LayerFlags.PAD64_OUT in flags)) and dst_str > layer.out_c:
                lut_arr_t = np.frombuffer(lut_slice, dtype=np.uint8, count=256) if lut_slice is not None else None
                tail_b = int(lut_arr_t[layer.out_zp & 0xFF]) if lut_arr_t is not None else (layer.out_zp & 0xFF)
                padded_out = np.full((m_rows, dst_str), tail_b, dtype=np.uint8)
                padded_out[:, :layer.out_c] = out_2d
                _write_blob(out_mem, layer.out_arena_off, padded_out.tobytes())
            else:
                _write_rows_2d(out_mem, layer.out_arena_off, out_2d.view(out_np_dt), dst_str)

        elif op == OpType.DEPTHWISE_CONV2D:
            kh, kw, sh, sw = layer.unpack_kernel()
            dh = ((layer.reserved0 >> 4) & 0xF) or 1
            dw = (layer.reserved0 & 0xF) or 1
            pad_t, pad_l, pad_b, pad_r = _unpack_pads(layer.pads_packed)
            per_ch = (LayerFlags.PER_CHANNEL_REQ in flags)
            fused_lut = (LayerFlags.FUSED_LUT in flags)
            asym_wzp = (LayerFlags.ASYM_WEIGHT_ZP in flags)
            pre_dt = (
                int(DType.UINT8)
                if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
            )

            in_u8 = _read_rows_2d(
                in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, np.uint8
            ).reshape(layer.in_h, layer.in_w, layer.in_c)
            zp_b = np.uint8(layer.in_zp & 0xFF)
            if pad_t or pad_l or pad_b or pad_r:
                x_pad = np.pad(in_u8, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=zp_b)
            else:
                x_pad = in_u8

            in_is_u8 = (layer.in_dtype == int(DType.UINT8))
            w_is_u8 = (layer.w_dtype == int(DType.UINT8))
            x_s8_pad = ((x_pad ^ 0x80).view(np.int8) if in_is_u8 else x_pad.view(np.int8)).astype(np.int32)

            taps = kh * kw
            tn_pack = layer.aux_u16 or tn
            n_pad_w = max(int(layer.n_padded), align_up(int(layer.out_c), tn_pack))
            w_packed = np.frombuffer(
                self.weights_mv,
                dtype=np.uint8,
                count=n_pad_w * taps,
                offset=layer.weight_pkg_off,
            ).reshape(n_pad_w // tn_pack, taps, tn_pack)
            w_taps_c = w_packed.transpose(1, 0, 2).reshape(taps, n_pad_w)[:, :layer.out_c]
            w_s8 = ((w_taps_c ^ 0x80).view(np.int8) if w_is_u8 else w_taps_c.view(np.int8)).astype(np.int32)

            eff_b = np.zeros((layer.out_c,), dtype=np.int32)
            mult = np.zeros((layer.out_c,), dtype=np.int32)
            rsh = np.zeros((layer.out_c,), dtype=np.uint8)
            wzp = np.zeros((layer.out_c,), dtype=np.int32)
            if per_ch:
                for c in range(layer.out_c):
                    rec = ChannelEpilogue.unpack(
                        self.epilogue_mv[layer.epilogue_pkg_off + c * _V6_EPILOGUE_RECORD_BYTES:layer.epilogue_pkg_off + (c + 1) * _V6_EPILOGUE_RECORD_BYTES]
                    )
                    eff_b[c] = rec.effective_bias
                    mult[c] = rec.mult
                    rsh[c] = rec.rshift
                    wzp[c] = rec.w_zp if asym_wzp else 0
            else:
                rec = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + _V6_EPILOGUE_RECORD_BYTES])
                eff_b[:] = rec.effective_bias
                mult[:] = rec.mult
                rsh[:] = rec.rshift
                wzp[:] = rec.w_zp if asym_wzp else 0

            w_diff = w_s8 - wzp[None, :]  # [taps, out_c]
            acc_2d = np.zeros((layer.out_h * layer.out_w, layer.out_c), dtype=np.int32)
            tap_i = 0
            for r in range(kh):
                for s in range(kw):
                    win = x_s8_pad[
                        r * dh:r * dh + layer.out_h * sh:sh,
                        s * dw:s * dw + layer.out_w * sw:sw,
                        :,
                    ].reshape(-1, layer.out_c)
                    acc_2d = (acc_2d + win * w_diff[tap_i][None, :]).astype(np.int32)
                    tap_i += 1

            pre_is_u8 = (pre_dt == int(DType.UINT8))
            zp_s8 = _s8_from_byte((layer.out_zp & 0xFF) ^ 0x80) if pre_is_u8 else _s8_from_byte(layer.out_zp)
            if pre_is_u8:
                cmin_s = _s8_from_byte(max(0, min(255, int(layer.clamp_min))) ^ 0x80)
                cmax_s = _s8_from_byte(max(0, min(255, int(layer.clamp_max))) ^ 0x80)
            else:
                cmin_s = max(-128, min(127, int(layer.clamp_min)))
                cmax_s = max(-128, min(127, int(layer.clamp_max)))

            q_s8 = requantize_int32(
                acc_2d, eff_b[None, :], mult[None, :], rsh[None, :],
                zp_out=zp_s8, clamp_min=cmin_s, clamp_max=cmax_s, out_dtype=np.int8,
            )
            pre_u8 = (q_s8.view(np.uint8) ^ 0x80) if pre_is_u8 else q_s8.view(np.uint8)
            if fused_lut:
                epi_rec_b = ((layer.n_padded if (LayerFlags.HW_ACCELERATED in flags) else n_pad_w) * _V6_EPILOGUE_RECORD_BYTES) if per_ch else _V6_EPILOGUE_RECORD_BYTES
                lut_off = layer.epilogue_pkg_off + align_up(epi_rec_b, LITENPU_ALIGN_BYTES)
                lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=lut_off)
                out_u8 = lut_arr[pre_u8]
            else:
                out_u8 = pre_u8
            _write_rows_2d(out_mem, layer.out_arena_off, out_u8.view(out_np_dt), dst_str)

        elif op == OpType.CONV_TRANSPOSE2D:
            if layer.reserved5 & SUBFLAG_DECONV_INTERLEAVE:
                sh = (layer.reserved1 >> 4) & 0xF
                sw = layer.reserved1 & 0xF
                crop_t, crop_l, _, _ = _unpack_pads(layer.pads_packed)
                in_u8 = _read_rows_2d(
                    in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, np.uint8
                ).reshape(layer.in_h, layer.in_w, sh, sw, layer.out_c)
                grid = np.ascontiguousarray(in_u8.transpose(0, 2, 1, 3, 4)).reshape(
                    layer.in_h * sh, layer.in_w * sw, layer.out_c
                )
                out_u8 = np.full((layer.out_h, layer.out_w, layer.out_c), np.uint8(layer.out_zp & 0xFF), dtype=np.uint8)
                vh = min(layer.out_h, max(0, grid.shape[0] - crop_t))
                vw = min(layer.out_w, max(0, grid.shape[1] - crop_l))
                if vh > 0 and vw > 0:
                    out_u8[:vh, :vw, :] = grid[crop_t:crop_t + vh, crop_l:crop_l + vw, :]
                _write_rows_2d(out_mem, layer.out_arena_off, out_u8.view(out_np_dt).reshape(-1, layer.out_c), dst_str)
            else:
                kh, kw, sh, sw = layer.unpack_kernel()
                dh = ((layer.reserved0 >> 4) & 0xF) or 1
                dw = (layer.reserved0 & 0xF) or 1
                pad_t, pad_l, _, _ = _unpack_pads(layer.pads_packed)
                groups = max(1, int(layer.aux_u16))
                c_in_g = layer.in_c // groups
                c_out_g = layer.out_c // groups
                per_ch = (LayerFlags.PER_CHANNEL_REQ in flags)
                fused_lut = (LayerFlags.FUSED_LUT in flags)
                asym_wzp = (LayerFlags.ASYM_WEIGHT_ZP in flags)
                pre_dt = (
                    int(DType.UINT8)
                    if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                    else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
                )
                in_is_u8 = (layer.in_dtype == int(DType.UINT8))
                w_is_u8 = (layer.w_dtype == int(DType.UINT8))
                w_is_4b = layer.w_dtype in (int(DType.INT4), int(DType.UINT4))
                w_is_u4 = (layer.w_dtype == int(DType.UINT4))
                grp_quant = (LayerFlags.GROUP_QUANT in flags)
                group_size = (1 << (int(layer.reserved1) & 0x0F)) if grp_quant else 0
                k_per_oc = kh * kw * c_in_g
                in_u8 = _read_rows_2d(
                    in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, np.uint8
                )
                x_s8 = ((in_u8 ^ 0x80).view(np.int8) if in_is_u8 else in_u8.view(np.int8)).astype(np.int32)
                zx_s8 = _s8_from_byte((layer.in_zp & 0xFF) ^ (0x80 if in_is_u8 else 0))

                eff_b = np.zeros((layer.out_c,), dtype=np.int32)
                mult = np.zeros((layer.out_c,), dtype=np.int32)
                rsh = np.zeros((layer.out_c,), dtype=np.uint8)
                wzp = np.zeros((layer.out_c,), dtype=np.int32)
                for c in range(layer.out_c):
                    idx_e = c if per_ch else 0
                    rec = ChannelEpilogue.unpack(
                        self.epilogue_mv[layer.epilogue_pkg_off + idx_e * _V6_EPILOGUE_RECORD_BYTES:layer.epilogue_pkg_off + (idx_e + 1) * _V6_EPILOGUE_RECORD_BYTES]
                    )
                    eff_b[c] = rec.effective_bias
                    mult[c] = rec.mult
                    rsh[c] = rec.rshift
                    wzp[c] = rec.w_zp if (asym_wzp and not grp_quant) else 0

                if w_is_4b:
                    nib_bytes = (k_per_oc + 1) // 2
                    if grp_quant:
                        num_grps = (k_per_oc + group_size - 1) // group_size
                        hdr_b = num_grps * 2
                        oc_stride = hdr_b + nib_bytes
                        w_weighted = np.empty((layer.out_c, k_per_oc), dtype=np.int32)
                        for oc in range(layer.out_c):
                            base_oc = layer.weight_pkg_off + oc * oc_stride
                            words = np.frombuffer(
                                self.weights_mv[base_oc:base_oc + hdr_b], dtype="<u2"
                            )
                            gm_oc = (words & 0x03FF).astype(np.int32)
                            raw6 = ((words >> 10) & 0x3F).astype(np.int32)
                            gz_oc = np.where(raw6 >= 32, raw6 - 64, raw6)
                            nibs = unpack_int4_nibbles(
                                self.weights_mv[base_oc + hdr_b:base_oc + oc_stride],
                                count=k_per_oc,
                                is_uint4=w_is_u4,
                            ).astype(np.int32)
                            w_s4 = (nibs - 8) if w_is_u4 else nibs
                            for k_col in range(k_per_oc):
                                g_col = k_col // group_size
                                w_weighted[oc, k_col] = (w_s4[k_col] - gz_oc[g_col]) * gm_oc[g_col]
                        w_diff = w_weighted.reshape(groups, c_out_g, kh, kw, c_in_g)
                    else:
                        packed_rows = np.frombuffer(
                            self.weights_mv,
                            dtype=np.uint8,
                            count=layer.out_c * nib_bytes,
                            offset=layer.weight_pkg_off,
                        ).reshape(layer.out_c, nib_bytes)
                        nibs = unpack_int4_nibbles(packed_rows, count=k_per_oc, is_uint4=w_is_u4).astype(np.int32)
                        w_s4 = (nibs - 8) if w_is_u4 else nibs
                        w_diff = (w_s4 - wzp[:, None]).reshape(groups, c_out_g, kh, kw, c_in_g)
                else:
                    w_u8 = np.frombuffer(
                        self.weights_mv,
                        dtype=np.uint8,
                        count=layer.out_c * k_per_oc,
                        offset=layer.weight_pkg_off,
                    )
                    w_s8 = ((w_u8 ^ 0x80).view(np.int8) if w_is_u8 else w_u8.view(np.int8)).astype(np.int32).reshape(
                        layer.out_c, k_per_oc
                    )
                    w_diff = (w_s8 - wzp[:, None]).reshape(groups, c_out_g, kh, kw, c_in_g)
                acc_full = np.empty((layer.out_h, layer.out_w, groups, c_out_g), dtype=np.int32)
                acc_full[:] = (zx_s8 * w_diff.sum(axis=(2, 3, 4)))[None, None, :, :]
                x_zc = x_s8.reshape(layer.in_h, layer.in_w, groups, c_in_g) - zx_s8

                for kh_i in range(kh):
                    for kw_i in range(kw):
                        for ih in range(layer.in_h):
                            oh = ih * sh + kh_i * dh - pad_t
                            if oh < 0 or oh >= layer.out_h:
                                continue
                            for iw in range(layer.in_w):
                                ow = iw * sw + kw_i * dw - pad_l
                                if ow < 0 or ow >= layer.out_w:
                                    continue
                                acc_full[oh, ow] = (
                                    acc_full[oh, ow] +
                                    np.einsum("gc,goc->go", x_zc[ih, iw], w_diff[:, :, kh_i, kw_i, :], dtype=np.int32)
                                ).astype(np.int32)

                pre_is_u8 = (pre_dt == int(DType.UINT8))
                zp_s8 = _s8_from_byte((layer.out_zp & 0xFF) ^ 0x80) if pre_is_u8 else _s8_from_byte(layer.out_zp)
                cmin_s = (
                    _s8_from_byte(max(0, min(255, int(layer.clamp_min))) ^ 0x80)
                    if pre_is_u8 else max(-128, min(127, int(layer.clamp_min)))
                )
                cmax_s = (
                    _s8_from_byte(max(0, min(255, int(layer.clamp_max))) ^ 0x80)
                    if pre_is_u8 else max(-128, min(127, int(layer.clamp_max)))
                )
                q_s8 = requantize_int32(
                    acc_full.reshape(-1, layer.out_c), eff_b[None, :], mult[None, :], rsh[None, :],
                    zp_out=zp_s8, clamp_min=cmin_s, clamp_max=cmax_s, out_dtype=np.int8,
                )
                pre_u8 = (q_s8.view(np.uint8) ^ 0x80) if pre_is_u8 else q_s8.view(np.uint8)
                if fused_lut:
                    epi_rec_b = (layer.out_c * _V6_EPILOGUE_RECORD_BYTES) if per_ch else _V6_EPILOGUE_RECORD_BYTES
                    lut_off = layer.epilogue_pkg_off + align_up(epi_rec_b, LITENPU_ALIGN_BYTES)
                    lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=lut_off)
                    out_u8 = lut_arr[pre_u8]
                else:
                    out_u8 = pre_u8
                _write_rows_2d(out_mem, layer.out_arena_off, out_u8.view(out_np_dt), dst_str)

        elif op in (OpType.MAXPOOL2D, OpType.GLOBAL_MAXPOOL2D):
            fused_lut = (LayerFlags.FUSED_LUT in flags)
            pre_dt = (
                int(DType.UINT8)
                if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
            )
            pre_np_dt = _np_dt(pre_dt)
            in_np_dt = _np_dt(layer.in_dtype)
            x = _read_rows_2d(
                in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, in_np_dt
            ).reshape(layer.in_h, layer.in_w, layer.in_c)

            if op == OpType.GLOBAL_MAXPOOL2D:
                out = x.reshape(layer.in_h * layer.in_w, layer.in_c).max(axis=0).reshape(1, 1, layer.out_c)
            else:
                kh, kw, sh, sw = layer.unpack_kernel()
                dh = ((layer.reserved0 >> 4) & 0xF) or 1
                dw = (layer.reserved0 & 0xF) or 1
                pad_t, pad_l, pad_b, pad_r = _unpack_pads(layer.pads_packed)
                qmin_cast = np.uint8(0) if layer.in_dtype == int(DType.UINT8) else np.int8(-128)
                x_pad = (
                    np.pad(x, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=qmin_cast)
                    if (pad_t or pad_l or pad_b or pad_r) else x
                )
                out = np.empty((layer.out_h, layer.out_w, layer.out_c), dtype=in_np_dt)
                for oh in range(layer.out_h):
                    hs = oh * sh
                    for ow in range(layer.out_w):
                        ws = ow * sw
                        out[oh, ow] = x_pad[hs:hs + kh * dh:dh, ws:ws + kw * dw:dw, :].max(axis=(0, 1))

            pre_zp_val = (layer.out_zp & 0xFF) if pre_dt == int(DType.UINT8) else _s8_from_byte(layer.out_zp)
            req_flag = int(layer.reserved1) & 0x0F
            has_epi = (
                req_flag != 0 or
                (layer.reserved0 == 1 and req_flag == 0) or
                layer.in_zp_val != pre_zp_val or
                layer.in_dtype != pre_dt
            )
            if has_epi:
                rec = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + _V6_EPILOGUE_RECORD_BYTES])
                if rec.mult != 0:
                    out_q = requantize_int32(
                        out.astype(np.int32),
                        np.int32(rec.effective_bias),
                        np.int32(rec.mult),
                        np.uint8(rec.rshift),
                        zp_out    = pre_zp_val,
                        clamp_min = layer.clamp_min,
                        clamp_max = layer.clamp_max,
                        out_dtype = pre_np_dt,
                    )
                else:
                    out_q = np.clip(out.astype(np.int32), layer.clamp_min, layer.clamp_max).astype(pre_np_dt)
            else:
                out_q = np.clip(out.astype(np.int32), layer.clamp_min, layer.clamp_max).astype(pre_np_dt)

            if fused_lut:
                epi_rec_b = _V6_EPILOGUE_RECORD_BYTES if (req_flag != 0 or (layer.reserved0 == 1 and req_flag == 0)) else 0
                lut_off = layer.epilogue_pkg_off + align_up(epi_rec_b, LITENPU_ALIGN_BYTES)
                lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=lut_off)
                out_q = lut_arr[out_q.view(np.uint8)].view(out_np_dt)
            _write_rows_2d(out_mem, layer.out_arena_off, out_q.reshape(-1, layer.out_c), dst_str)

        elif op in (OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D):
            if op == OpType.GLOBAL_AVGPOOL2D:
                kh, kw, sh, sw = layer.in_h, layer.in_w, 1, 1
                pad_t, pad_l, pad_b, pad_r = 0, 0, 0, 0
            else:
                kh, kw, sh, sw = layer.unpack_kernel()
                pad_t, pad_l, pad_b, pad_r = _unpack_pads(layer.pads_packed)

            fused_lut = (LayerFlags.FUSED_LUT in flags)
            pre_dt = (
                int(DType.UINT8)
                if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
            )
            pre_np_dt = _np_dt(pre_dt)
            pre_zp_val = (layer.out_zp & 0xFF) if pre_dt == int(DType.UINT8) else _s8_from_byte(layer.out_zp)

            in_np_dt = _np_dt(layer.in_dtype)
            x = _read_rows_2d(
                in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, in_np_dt
            ).reshape(layer.in_h, layer.in_w, layer.in_c)
            rec = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + _V6_EPILOGUE_RECORD_BYTES])
            denom = kh * kw
            excl_pad = bool(layer.reserved5 & SUBFLAG_POOL_EXCLUDE_PAD)

            if not excl_pad or (pad_t, pad_l, pad_b, pad_r) == (0, 0, 0, 0):
                zp_cast = np.uint8(layer.in_zp & 0xFF).view(in_np_dt)
                x_pad = (
                    np.pad(x, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=zp_cast)
                    if (pad_t or pad_l or pad_b or pad_r) else x
                )
                sums = np.empty((layer.out_h, layer.out_w, layer.out_c), dtype=np.int32)
                for oh in range(layer.out_h):
                    hs = oh * sh
                    for ow in range(layer.out_w):
                        ws = ow * sw
                        sums[oh, ow] = x_pad[hs:hs + kh, ws:ws + kw, :].astype(np.int32).sum(axis=(0, 1))
                out_q = requantize_int32(
                    sums,
                    np.int32(rec.effective_bias),
                    np.int32(rec.mult),
                    np.uint8(rec.rshift),
                    zp_out    = pre_zp_val,
                    clamp_min = layer.clamp_min,
                    clamp_max = layer.clamp_max,
                    out_dtype = pre_np_dt,
                )
            else:
                out_q = np.empty((layer.out_h, layer.out_w, layer.out_c), dtype=pre_np_dt)
                for oh in range(layer.out_h):
                    ih0 = max(0, oh * sh - pad_t)
                    ih1 = min(layer.in_h, oh * sh - pad_t + kh)
                    for ow in range(layer.out_w):
                        iw0 = max(0, ow * sw - pad_l)
                        iw1 = min(layer.in_w, ow * sw - pad_l + kw)
                        vcnt = max(1, (ih1 - ih0) * (iw1 - iw0))
                        s_val = x[ih0:ih1, iw0:iw1, :].astype(np.int32).sum(axis=(0, 1))
                        if vcnt == denom:
                            adj = s_val
                        else:
                            diff = s_val - vcnt * layer.in_zp_val
                            num_sc = diff.astype(np.int64) * np.int64(denom)
                            adj_diff = np.where(
                                num_sc >= 0,
                                (num_sc + (vcnt // 2)) // vcnt,
                                -((-num_sc + (vcnt // 2)) // vcnt),
                            ).astype(np.int32)
                            adj = adj_diff - int(rec.effective_bias)
                        out_q[oh, ow] = requantize_int32(
                            adj, np.int32(rec.effective_bias), np.int32(rec.mult), np.uint8(rec.rshift),
                            zp_out=pre_zp_val, clamp_min=layer.clamp_min, clamp_max=layer.clamp_max,
                            out_dtype=pre_np_dt,
                        )
            if fused_lut:
                lut_off = layer.epilogue_pkg_off + LITENPU_ALIGN_BYTES
                lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=lut_off)
                out_q = lut_arr[out_q.view(np.uint8)].view(out_np_dt)
            _write_rows_2d(out_mem, layer.out_arena_off, out_q.reshape(-1, layer.out_c), dst_str)

        elif op == OpType.FLATTEN_RESHAPE:
            in_rows_f = int(layer.in_h) * int(layer.in_w)
            out_rows_f = int(layer.out_h) * int(layer.out_w)
            in_cols_f = int(layer.in_c)
            out_cols_f = int(layer.out_c)
            in_dense_f = int(s1_str) == in_cols_f
            out_dense_f = int(dst_str) == out_cols_f
            identity_view = (
                int(layer.in_dtype) == int(layer.out_dtype_code) and
                in_rows_f * in_cols_f == out_rows_f * out_cols_f and
                (
                    (in_rows_f == 1 and out_rows_f == 1) or
                    (in_rows_f == 1 and out_dense_f) or
                    (out_rows_f == 1 and in_dense_f) or
                    (
                        in_rows_f == out_rows_f and
                        in_cols_f == out_cols_f and
                        int(s1_str) == int(dst_str)
                    ) or
                    (in_dense_f and out_dense_f)
                )
            )
            if (
                LayerFlags.IN_PLACE_ALIAS in flags and
                layer.in_arena_off == layer.out_arena_off and
                layer.in_onchip == layer.out_onchip and
                identity_view
            ):
                return
            elem_b = 4 if int(layer.in_dtype) == int(DType.INT32) else 1
            nbytes = layer.out_h * layer.out_w * layer.out_c * elem_b
            _write_blob(out_mem, layer.out_arena_off, _read_blob(in_mem, layer.in_arena_off, nbytes))

        elif op == OpType.ELEMWISE_ADD:
            m_rows = layer.out_h * layer.out_w
            bcast = (LayerFlags.BROADCAST_IN2 in flags)
            fused_lut = (LayerFlags.FUSED_LUT in flags)
            tb_mode = (LayerFlags.TILE_BLOCKED_IN in flags) and (LayerFlags.TILE_BLOCKED_OUT in flags) and (not bcast)
            in1_u8 = (layer.in_dtype == int(DType.UINT8))
            in2_u8 = bool(layer.reserved5 & SUBFLAG_IN2_UINT8) or (layer.w_dtype == int(DType.UINT8))
            pre_u8 = (
                bool(layer.reserved5 & SUBFLAG_PRE_LUT_UINT8)
                if fused_lut else (layer.out_dtype_code == int(DType.UINT8))
            )

            if tb_mode:
                tb_bytes = align_up(m_rows, self.tile_m) * align_up(layer.out_c, self.tile_n)
                x1_u8 = _read_rows_2d(in_mem, layer.in_arena_off, 1, tb_bytes, tb_bytes, np.uint8)
                x2_u8 = _read_rows_2d(in2_mem, layer.in2_arena_off, 1, tb_bytes, tb_bytes, np.uint8)
            else:
                x1_u8 = _read_rows_2d(in_mem, layer.in_arena_off, m_rows, layer.out_c, s1_str, np.uint8)
                x2_u8 = _read_rows_2d(in2_mem, layer.in2_arena_off, 1 if bcast else m_rows, layer.out_c, s2_str, np.uint8)
            s1_s8 = ((x1_u8 ^ 0x80).view(np.int8) if in1_u8 else x1_u8.view(np.int8)).astype(np.int64)
            s2_s8 = ((x2_u8 ^ 0x80).view(np.int8) if in2_u8 else x2_u8.view(np.int8)).astype(np.int64)

            rec0 = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + _V6_EPILOGUE_RECORD_BYTES])
            rec1 = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off + _V6_EPILOGUE_RECORD_BYTES:layer.epilogue_pkg_off + 2 * _V6_EPILOGUE_RECORD_BYTES])
            d1 = s1_s8 + np.int64(rec0.effective_bias)
            d2 = s2_s8 + np.int64(rec1.effective_bias)
            r1, r2 = int(rec0.rshift), int(rec1.rshift)
            sh1 = (d1 * np.int64(rec0.mult) + (np.int64(1) << (r1 - 1) if r1 > 0 else 0)) >> r1 if r1 <= 62 else np.zeros_like(d1)
            sh2 = (d2 * np.int64(rec1.mult) + (np.int64(1) << (r2 - 1) if r2 > 0 else 0)) >> r2 if r2 <= 62 else np.zeros_like(d2)

            zp_raw = (layer.out_zp & 0xFF) ^ (0x80 if pre_u8 else 0)
            zp_s = zp_raw - 256 if zp_raw >= 128 else zp_raw
            cmin_s = (int(layer.clamp_min) - 128) if pre_u8 else int(layer.clamp_min)
            cmax_s = (int(layer.clamp_max) - 128) if pre_u8 else int(layer.clamp_max)

            y_s = np.clip(sh1 + sh2 + np.int64(zp_s), cmin_s, cmax_s).astype(np.int8)
            pre_b = (y_s.view(np.uint8) ^ 0x80) if pre_u8 else y_s.view(np.uint8)
            if fused_lut:
                lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=layer.epilogue_pkg_off + 64)
                out_b = lut_arr[pre_b]
            else:
                out_b = pre_b
            _write_rows_2d(out_mem, layer.out_arena_off, out_b, tb_bytes if tb_mode else dst_str)

        elif op == OpType.ELEMWISE_MUL:
            m_rows = layer.out_h * layer.out_w
            bcast = (LayerFlags.BROADCAST_IN2 in flags)
            fused_lut = (LayerFlags.FUSED_LUT in flags)
            tb_mode = (LayerFlags.TILE_BLOCKED_IN in flags) and (LayerFlags.TILE_BLOCKED_OUT in flags) and (not bcast)
            in1_dt = _np_dt(layer.in_dtype)
            in2_u8 = bool(layer.reserved5 & SUBFLAG_IN2_UINT8) or (layer.w_dtype == int(DType.UINT8))
            in2_dt = np.dtype(np.uint8 if in2_u8 else np.int8)
            pre_u8 = (
                bool(layer.reserved5 & SUBFLAG_PRE_LUT_UINT8)
                if fused_lut else (layer.out_dtype_code == int(DType.UINT8))
            )

            if tb_mode:
                tb_bytes = align_up(m_rows, self.tile_m) * align_up(layer.out_c, self.tile_n)
                x1 = _read_rows_2d(in_mem, layer.in_arena_off, 1, tb_bytes, tb_bytes, in1_dt).astype(np.int32)
                x2 = _read_rows_2d(in2_mem, layer.in2_arena_off, 1, tb_bytes, tb_bytes, in2_dt).astype(np.int32)
            else:
                x1 = _read_rows_2d(in_mem, layer.in_arena_off, m_rows, layer.out_c, s1_str, in1_dt).astype(np.int32)
                x2 = _read_rows_2d(in2_mem, layer.in2_arena_off, 1 if bcast else m_rows, layer.out_c, s2_str, in2_dt).astype(np.int32)
            zp1 = layer.in_zp_val
            zp2 = (layer.reserved2 & 0xFF) if in2_u8 else (
                (layer.reserved2 & 0xFF) - 256 if (layer.reserved2 & 0xFF) >= 128 else (layer.reserved2 & 0xFF)
            )
            prod = (x1 - zp1) * (x2 - zp2)

            rec0 = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + _V6_EPILOGUE_RECORD_BYTES])
            zp_raw = (layer.out_zp & 0xFF) ^ (0x80 if pre_u8 else 0)
            zp_s = zp_raw - 256 if zp_raw >= 128 else zp_raw
            cmin_s = (int(layer.clamp_min) - 128) if pre_u8 else int(layer.clamp_min)
            cmax_s = (int(layer.clamp_max) - 128) if pre_u8 else int(layer.clamp_max)

            q_s8 = requantize_int32(
                prod, np.int32(rec0.effective_bias), np.int32(rec0.mult), np.uint8(rec0.rshift),
                zp_out=zp_s, clamp_min=cmin_s, clamp_max=cmax_s, out_dtype=np.int8,
            )
            pre_b = (q_s8.view(np.uint8) ^ 0x80) if pre_u8 else q_s8.view(np.uint8)
            if fused_lut:
                lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=layer.epilogue_pkg_off + 64)
                out_b = lut_arr[pre_b]
            else:
                out_b = pre_b
            _write_rows_2d(out_mem, layer.out_arena_off, out_b, tb_bytes if tb_mode else dst_str)

        elif op == OpType.LUT_ACT:
            m_rows = layer.out_h * layer.out_w
            tb_mode = (LayerFlags.TILE_BLOCKED_IN in flags) and (LayerFlags.TILE_BLOCKED_OUT in flags)
            lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=layer.epilogue_pkg_off)
            if tb_mode:
                tb_bytes = align_up(m_rows, self.tile_m) * align_up(layer.out_c, self.tile_n)
                x_u8 = _read_rows_2d(in_mem, layer.in_arena_off, 1, tb_bytes, tb_bytes, np.uint8)
                _write_rows_2d(out_mem, layer.out_arena_off, lut_arr[x_u8], tb_bytes)
            else:
                x_u8 = _read_rows_2d(in_mem, layer.in_arena_off, m_rows, layer.out_c, s1_str, np.uint8)
                _write_rows_2d(out_mem, layer.out_arena_off, lut_arr[x_u8], dst_str)

        elif op == OpType.CONCAT:
            in_rows = layer.in_h * layer.in_w
            x_u8 = _read_rows_2d(in_mem, layer.in_arena_off, in_rows, layer.in_c, s1_str, np.uint8)
            if LayerFlags.FUSED_LUT in flags:
                lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=layer.epilogue_pkg_off)
                x_u8 = lut_arr[x_u8]
            offset = layer.aux_u16

            if layer.reserved5 & SUBFLAG_AXIS_H:
                row_off = offset * layer.out_w
                _write_rows_2d(out_mem, layer.out_arena_off + row_off * dst_str, x_u8, dst_str)
            elif layer.reserved5 & SUBFLAG_AXIS_W:
                x_3d = x_u8.reshape(layer.in_h, layer.in_w, layer.in_c)
                for h in range(layer.in_h):
                    for w in range(layer.in_w):
                        doff = layer.out_arena_off + (h * layer.out_w + offset + w) * dst_str
                        _write_blob(out_mem, doff, x_3d[h, w].tobytes())
            else:
                m_rows = layer.out_h * layer.out_w
                for m in range(m_rows):
                    doff = layer.out_arena_off + m * dst_str + offset
                    _write_blob(out_mem, doff, x_u8[m].tobytes())

        elif op == OpType.SLICE:
            in_rows = layer.in_h * layer.in_w
            x_3d = _read_rows_2d(in_mem, layer.in_arena_off, in_rows, layer.in_c, s1_str, np.uint8).reshape(
                layer.in_h, layer.in_w, layer.in_c
            )
            h0 = ((layer.pads_packed >> 24) & 0xFF) | (((layer.pads_packed >> 8) & 0xFF) << 8)
            w0 = ((layer.pads_packed >> 16) & 0xFF) | ((layer.pads_packed & 0xFF) << 8)
            c0 = layer.aux_u16
            hs = ((layer.kernel_packed >> 12) & 0xF) or 1
            ws = ((layer.kernel_packed >> 8) & 0xF) or 1
            cs = ((layer.kernel_packed >> 4) & 0xF) or 1
            sliced = np.ascontiguousarray(
                x_3d[h0:h0 + layer.out_h * hs:hs, w0:w0 + layer.out_w * ws:ws, c0:c0 + layer.out_c * cs:cs]
            )
            _write_rows_2d(out_mem, layer.out_arena_off, sliced.reshape(-1, layer.out_c), dst_str)

        elif op == OpType.PAD:
            pt, pl, pb, pr = _unpack_pads(layer.pads_packed)
            pc0 = layer.aux_u16
            pc1 = layer.out_c - pc0 - layer.in_c
            in_rows = layer.in_h * layer.in_w
            x_3d = _read_rows_2d(in_mem, layer.in_arena_off, in_rows, layer.in_c, s1_str, np.uint8).reshape(
                layer.in_h, layer.in_w, layer.in_c
            )
            pad_mode = int(layer.reserved0) & 0xFF
            if pad_mode == PAD_MODE_EDGE:
                padded = np.pad(x_3d, ((pt, pb), (pl, pr), (0, 0)), mode="edge")
                if pc0 or pc1:
                    padded = np.pad(padded, ((0, 0), (0, 0), (pc0, pc1)), mode="constant", constant_values=np.uint8(layer.reserved2 & 0xFF))
            elif pad_mode == PAD_MODE_REFLECT:
                padded = np.pad(x_3d, ((pt, pb), (pl, pr), (0, 0)), mode="reflect")
                if pc0 or pc1:
                    padded = np.pad(padded, ((0, 0), (0, 0), (pc0, pc1)), mode="constant", constant_values=np.uint8(layer.reserved2 & 0xFF))
            else:
                padded = np.pad(
                    x_3d,
                    ((pt, pb), (pl, pr), (pc0, pc1)),
                    mode="constant",
                    constant_values=np.uint8(layer.reserved2 & 0xFF),
                )
            _write_rows_2d(out_mem, layer.out_arena_off, padded.reshape(-1, layer.out_c), dst_str)

        elif op == OpType.RESIZE_NEAREST:
            sh = ((layer.reserved1 >> 4) & 0xF) or (layer.out_h // layer.in_h)
            sw = (layer.reserved1 & 0xF) or (layer.out_w // layer.in_w)
            in_rows = layer.in_h * layer.in_w
            x_3d = _read_rows_2d(in_mem, layer.in_arena_off, in_rows, layer.in_c, s1_str, np.uint8).reshape(
                layer.in_h, layer.in_w, layer.in_c
            )
            resized = np.ascontiguousarray(np.repeat(np.repeat(x_3d, sh, axis=0), sw, axis=1))
            _write_rows_2d(out_mem, layer.out_arena_off, resized.reshape(-1, layer.out_c), dst_str)

        elif op == OpType.RESIZE_BILINEAR:
            in_np_dt = _np_dt(layer.in_dtype)
            x_3d = _read_rows_2d(in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, in_np_dt).reshape(
                layer.in_h, layer.in_w, layer.in_c
            )
            needs_req = (int(layer.reserved1) & 0x0F) != 0
            if needs_req:
                rec = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + _V6_EPILOGUE_RECORD_BYTES])
                mult_i32, rsh_u8, eff_in_zp = int(rec.mult), int(rec.rshift), -int(rec.effective_bias)
            else:
                mult_i32, rsh_u8, eff_in_zp = 0, 0, int(layer.in_zp_val)
            out_q = eval_resize_bilinear_q16(
                x_3d,
                out_h       = layer.out_h,
                out_w       = layer.out_w,
                resize_mode = int(layer.reserved0) & 0xFF,
                in_zp       = eff_in_zp,
                out_zp      = layer.out_zp_val,
                clamp_min   = layer.clamp_min,
                clamp_max   = layer.clamp_max,
                out_dtype   = out_np_dt,
                requant     = needs_req,
                mult_i32    = mult_i32,
                rshift_u8   = rsh_u8,
            )
            _write_rows_2d(out_mem, layer.out_arena_off, out_q.reshape(-1, layer.out_c), dst_str)

        elif op == OpType.DEPTH_TO_SPACE:
            x_3d = _read_rows_2d(
                in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, out_np_dt
            ).reshape(layer.in_h, layer.in_w, layer.in_c)
            bs = int(layer.aux_u16) if int(layer.aux_u16) > 0 else int(layer.reserved1)
            d2s_flags = int(layer.reserved0) & 0xFF
            out_q = eval_depth_to_space(
                x_3d,
                blocksize = bs,
                is_crd    = bool(d2s_flags & D2S_FLAG_CRD),
                is_s2d    = bool(d2s_flags & D2S_FLAG_S2D),
            )
            _write_rows_2d(out_mem, layer.out_arena_off, out_q.reshape(-1, layer.out_c), dst_str)

        elif op == OpType.GATHER:
            m_rows     = int(layer.out_h) * int(layer.out_w)
            out_c      = int(layer.out_c)
            vocab_rows = int(layer.pads_packed)
            eff_cfg    = self._effective_hw_config()
            dma_bytes  = eff_cfg.dma_bus_width // 8

            if layer.reserved0 & GATHER_R0_WEIGHT_TABLE:
                t_str   = int(layer.k_padded) if int(layer.k_padded) > 0 else out_c
                idx_raw = _read_blob(in_mem, layer.in_arena_off, m_rows * 4)
                idx_vec = np.frombuffer(idx_raw, dtype="<i4", count=m_rows).astype(np.int64)
                if np.any(idx_vec < 0) or (vocab_rows > 0 and np.any(idx_vec >= vocab_rows)):
                    raise ValueError(f"GATHER index out of bounds [0, {vocab_rows}).")
                gathered = np.empty((m_rows, out_c), dtype=np.uint8)
                for r, ix in enumerate(idx_vec):
                    woff = layer.weight_pkg_off + int(ix) * t_str
                    gathered[r] = np.frombuffer(self.weights_mv, dtype=np.uint8, count=out_c, offset=woff)
            elif layer.reserved0 & GATHER_R0_CONST_INDICES:
                v_lim   = vocab_rows if vocab_rows > 0 else (int(layer.in_h) * int(layer.in_w))
                tbl_2d  = _read_rows_2d(in_mem, layer.in_arena_off, v_lim, out_c, s1_str, np.uint8)
                idx_vec = np.frombuffer(
                    self.weights_mv, dtype="<i4", count=m_rows, offset=layer.weight_pkg_off
                ).astype(np.int64)
                if np.any(idx_vec < 0) or (vocab_rows > 0 and np.any(idx_vec >= vocab_rows)):
                    raise ValueError(f"GATHER index out of bounds [0, {vocab_rows}).")
                gathered = np.ascontiguousarray(tbl_2d[idx_vec])
            else:
                v_lim   = vocab_rows if vocab_rows > 0 else (int(layer.in_h) * int(layer.in_w))
                tbl_2d  = _read_rows_2d(in_mem, layer.in_arena_off, v_lim, out_c, s1_str, np.uint8)
                idx_raw = _read_blob(in2_mem, layer.in2_arena_off, m_rows * 4)
                idx_vec = np.frombuffer(idx_raw, dtype="<i4", count=m_rows).astype(np.int64)
                if np.any(idx_vec < 0) or (vocab_rows > 0 and np.any(idx_vec >= vocab_rows)):
                    raise ValueError(f"GATHER index out of bounds [0, {vocab_rows}).")
                gathered = np.ascontiguousarray(tbl_2d[idx_vec])

            if ((LayerFlags.STRIDED_OUT in flags) or (LayerFlags.PAD64_OUT in flags)) and dst_str > out_c:
                padded_out = np.full((m_rows, dst_str), layer.out_zp & 0xFF, dtype=np.uint8)
                padded_out[:, :out_c] = gathered
                _write_blob(out_mem, layer.out_arena_off, padded_out.tobytes())
            else:
                _write_rows_2d(out_mem, layer.out_arena_off, gathered, dst_str)

            if LayerFlags.HW_ACCELERATED in flags:
                row_b = align_up(out_c, dma_bytes)
                self.last_hw_cycles += (m_rows * row_b) // dma_bytes + align_up(m_rows * 4, dma_bytes) // dma_bytes

        elif op == OpType.BATCHED_MATMUL:
            aux_b = int(layer.aux_u16)
            batch = aux_b if aux_b > 0 else 1
            m_per = (
                int(layer.in_w)
                if (batch > 1 and layer.in_h == batch and layer.out_h == batch)
                else (int(layer.out_h) * int(layer.out_w))
            )
            tot_m = batch * m_per
            k_cols = int(layer.in_c)
            n_cols = int(layer.out_c)
            k_padded = int(layer.k_padded)
            n_padded = int(layer.n_padded)
            trans_b = (LayerFlags.TRANSPOSE_B in flags)
            bcast_b = (LayerFlags.BROADCAST_IN2 in flags)
            per_ch = (LayerFlags.PER_CHANNEL_REQ in flags)
            fused_lut = (LayerFlags.FUSED_LUT in flags)
            hw_accel = (LayerFlags.HW_ACCELERATED in flags)

            in1_is_u8 = (layer.in_dtype == int(DType.UINT8))
            in2_is_u8 = bool(layer.reserved5 & SUBFLAG_IN2_UINT8) or (layer.w_dtype == int(DType.UINT8))
            pre_dt = (
                int(DType.UINT8)
                if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
            )
            pre_is_u8 = (pre_dt == int(DType.UINT8))

            b_cols = k_cols if trans_b else n_cols
            b_rows = n_cols if trans_b else k_cols
            kv_rep = max(1, int(layer.kernel_packed))
            b_batches = 1 if bcast_b else max(1, batch // kv_rep)

            a_u8 = _read_rows_2d(in_mem, layer.in_arena_off, tot_m, k_cols, s1_str, np.uint8).reshape(batch, m_per, k_cols)
            b_u8 = _read_rows_2d(in2_mem, layer.in2_arena_off, b_batches * b_rows, b_cols, s2_str, np.uint8).reshape(
                b_batches, b_rows, b_cols
            )

            zpa_raw = layer.in_zp & 0xFF
            zpb_raw = layer.reserved2 & 0xFF
            za_s8 = _s8_from_byte(zpa_raw ^ (0x80 if in1_is_u8 else 0))
            zb_s8 = _s8_from_byte(zpb_raw ^ (0x80 if in2_is_u8 else 0))

            zp_s8 = _s8_from_byte((layer.out_zp & 0xFF) ^ 0x80) if pre_is_u8 else _s8_from_byte(layer.out_zp)
            if pre_is_u8:
                cmin_s = _s8_from_byte(max(0, min(255, int(layer.clamp_min))) ^ 0x80)
                cmax_s = _s8_from_byte(max(0, min(255, int(layer.clamp_max))) ^ 0x80)
            else:
                cmin_s = max(-128, min(127, int(layer.clamp_min)))
                cmax_s = max(-128, min(127, int(layer.clamp_max)))

            n_epi = (n_padded if hw_accel else n_cols) if per_ch else 1
            eff_b = np.zeros((n_epi,), dtype=np.int32)
            mult = np.zeros((n_epi,), dtype=np.int32)
            rsh = np.zeros((n_epi,), dtype=np.uint8)
            for c in range(n_epi):
                rec = ChannelEpilogue.unpack(
                    self.epilogue_mv[layer.epilogue_pkg_off + c * _V6_EPILOGUE_RECORD_BYTES:layer.epilogue_pkg_off + (c + 1) * _V6_EPILOGUE_RECORD_BYTES]
                )
                eff_b[c] = rec.effective_bias
                mult[c] = rec.mult
                rsh[c] = rec.rshift

            lut_arr = None
            if fused_lut:
                epi_rec_b = ((n_padded if hw_accel else n_cols) * _V6_EPILOGUE_RECORD_BYTES) if per_ch else _V6_EPILOGUE_RECORD_BYTES
                lut_off = layer.epilogue_pkg_off + align_up(epi_rec_b, LITENPU_ALIGN_BYTES)
                lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=lut_off)

            if hw_accel:
                # Pad A to `[batch, m_per, k_padded]` with `za_s8` and B to `[b_batches, k_padded, n_padded]` with `zb_s8`,
                # matching `TileEngine` `BMM_DYN` (`acc_val = a_s8 @ b_s8 - zb_s8 * row_sum_x - za_s8 * col_sum_b`).
                a_pad_s8 = np.full((batch, m_per, k_padded), za_s8, dtype=np.int8)
                a_pad_s8[:, :, :k_cols] = (a_u8 ^ 0x80).view(np.int8) if in1_is_u8 else a_u8.view(np.int8)

                b_pad_s8 = np.full((b_batches, k_padded, n_padded), zb_s8, dtype=np.int8)
                b_in_s8 = (b_u8 ^ 0x80).view(np.int8) if in2_is_u8 else b_u8.view(np.int8)
                b_kn_s8 = np.swapaxes(b_in_s8, -1, -2) if trans_b else b_in_s8
                b_pad_s8[:, :k_cols, :n_cols] = b_kn_s8
                if not bcast_b and kv_rep > 1:
                    b_pad_s8 = np.repeat(b_pad_s8, kv_rep, axis=0)

                a_i64 = a_pad_s8.astype(np.int64)
                b_i64 = b_pad_s8.astype(np.int64)
                raw_mac = np.matmul(a_i64, b_i64)
                rsum_a = a_i64.sum(axis=-1, keepdims=True)
                csum_b = b_i64.sum(axis=-2, keepdims=True)
                acc_hw = ((raw_mac - np.int64(zb_s8) * rsum_a - np.int64(za_s8) * csum_b) & 0xFFFFFFFF).astype(
                    np.uint32
                ).view(np.int32).reshape(tot_m, n_padded)

                q_s8 = requantize_int32(
                    acc_hw,
                    eff_b[None, :],
                    mult[None, :],
                    rsh[None, :],
                    zp_out    = zp_s8,
                    clamp_min = cmin_s,
                    clamp_max = cmax_s,
                    out_dtype = np.int8,
                )
                pre_b = (q_s8.view(np.uint8) ^ 0x80) if pre_is_u8 else q_s8.view(np.uint8)
                out_hw_u8 = lut_arr[pre_b] if lut_arr is not None else pre_b

                if LayerFlags.PAD64_OUT in flags:
                    _write_rows_2d(out_mem, layer.out_arena_off, out_hw_u8, dst_str)
                else:
                    _write_blob(out_mem, layer.out_arena_off, out_hw_u8.tobytes())
                    if (LayerFlags.STRIDED_OUT not in flags) and n_padded > n_cols and tot_m > 1:
                        compacted = np.ascontiguousarray(out_hw_u8[:, :n_cols])
                        _write_blob(out_mem, layer.out_arena_off, compacted.tobytes())
            else:
                zp1_v = int(zpa_raw) if in1_is_u8 else _s8_from_byte(zpa_raw)
                zp2_v = int(zpb_raw) if in2_is_u8 else _s8_from_byte(zpb_raw)
                a_i32 = (a_u8.astype(np.int32) if in1_is_u8 else a_u8.view(np.int8).astype(np.int32)) - zp1_v
                b_raw_i32 = (b_u8.astype(np.int32) if in2_is_u8 else b_u8.view(np.int8).astype(np.int32)) - zp2_v
                b_i32 = np.swapaxes(b_raw_i32, -1, -2) if trans_b else b_raw_i32
                if not bcast_b and kv_rep > 1:
                    b_i32 = np.repeat(b_i32, kv_rep, axis=0)
                dots = np.matmul(a_i32, b_i32).astype(np.int32).reshape(tot_m, n_cols)

                zp_u32 = (int(k_padded) * za_s8 * zb_s8) & 0xFFFFFFFF
                zp_bias = zp_u32 - (1 << 32) if zp_u32 >= (1 << 31) else zp_u32
                acc_cpu = ((dots.astype(np.int64) - np.int64(zp_bias)) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
                q_s8 = requantize_int32(
                    acc_cpu,
                    eff_b[None, :],
                    mult[None, :],
                    rsh[None, :],
                    zp_out    = zp_s8,
                    clamp_min = cmin_s,
                    clamp_max = cmax_s,
                    out_dtype = np.int8,
                )
                pre_b = (q_s8.view(np.uint8) ^ 0x80) if pre_is_u8 else q_s8.view(np.uint8)
                out_u8 = lut_arr[pre_b] if lut_arr is not None else pre_b
                if ((LayerFlags.STRIDED_OUT in flags) or (LayerFlags.PAD64_OUT in flags)) and dst_str > n_cols:
                    tail_b = int(lut_arr[layer.out_zp & 0xFF]) if lut_arr is not None else (layer.out_zp & 0xFF)
                    padded_out = np.full((tot_m, dst_str), tail_b, dtype=np.uint8)
                    padded_out[:, :n_cols] = out_u8
                    _write_blob(out_mem, layer.out_arena_off, padded_out.tobytes())
                else:
                    _write_rows_2d(out_mem, layer.out_arena_off, out_u8, dst_str)

        elif op == OpType.TRANSPOSE_2D:
            subop = int(layer.reserved0)
            fill_b = layer.in_zp & 0xFF
            if subop == TRANSPOSE_SUBOP_MAT2D:
                m_rows = int(layer.out_c)
                n_cols = int(layer.in_c)
                aux_b = int(layer.aux_u16)
                in_tot = int(layer.in_h) * int(layer.in_w)
                batch = aux_b if aux_b > 1 else (in_tot // m_rows if m_rows > 0 and in_tot >= m_rows else 1)

                x_3d = _read_rows_2d(in_mem, layer.in_arena_off, batch * m_rows, n_cols, s1_str, np.uint8).reshape(
                    batch, m_rows, n_cols
                )
                y_2d = np.ascontiguousarray(x_3d.transpose(0, 2, 1)).reshape(batch * n_cols, m_rows)
                tot_out_rows = batch * n_cols

                out_any_str = (LayerFlags.STRIDED_OUT in flags) or (LayerFlags.PAD64_OUT in flags)
                if LayerFlags.HW_ACCELERATED in flags:
                    tm = self.tile_m
                    dma_bytes = (self.hw_config.dma_bus_width // 8) if self.hw_config is not None else 16
                    m_pad_tm = align_up(m_rows, tm)
                    hw_out_str = (
                        dst_str
                        if (out_any_str and dst_str >= m_pad_tm and (dst_str % dma_bytes) == 0)
                        else m_pad_tm
                    )
                    hw_mat = np.full((tot_out_rows, m_pad_tm), fill_b, dtype=np.uint8)
                    hw_mat[:, :m_rows] = y_2d
                    _write_rows_2d(out_mem, layer.out_arena_off, hw_mat, hw_out_str)
                    if (not out_any_str) and hw_out_str > m_rows and tot_out_rows > 1:
                        _write_blob(out_mem, layer.out_arena_off, y_2d.tobytes())
                elif out_any_str and dst_str > m_rows:
                    padded_out = np.full((tot_out_rows, dst_str), fill_b, dtype=np.uint8)
                    padded_out[:, :m_rows] = y_2d
                    _write_blob(out_mem, layer.out_arena_off, padded_out.tobytes())
                else:
                    _write_rows_2d(out_mem, layer.out_arena_off, y_2d, dst_str)

            elif subop == TRANSPOSE_SUBOP_SWAP_MID:
                ch = int(layer.in_c)
                d1 = int(layer.out_w)
                d2 = int(layer.in_w)
                aux_b = int(layer.aux_u16)
                batch = (aux_b if aux_b > 0 else 1) if (layer.in_h == d1 and layer.out_h == d2) else (layer.in_h // d1)

                if LayerFlags.HW_ACCELERATED in flags:
                    dma_bytes = (self.hw_config.dma_bus_width // 8) if self.hw_config is not None else 16
                    row_bytes = align_up(ch, dma_bytes)
                    x_4d = _read_rows_2d(in_mem, layer.in_arena_off, batch * d1 * d2, row_bytes, s1_str, np.uint8).reshape(
                        batch, d1, d2, row_bytes
                    )
                    y_2d = np.ascontiguousarray(x_4d.transpose(0, 2, 1, 3)).reshape(batch * d2 * d1, row_bytes)
                    _write_rows_2d(out_mem, layer.out_arena_off, y_2d, dst_str)
                else:
                    x_4d = _read_rows_2d(in_mem, layer.in_arena_off, batch * d1 * d2, ch, s1_str, np.uint8).reshape(
                        batch, d1, d2, ch
                    )
                    y_2d = np.ascontiguousarray(x_4d.transpose(0, 2, 1, 3)).reshape(batch * d2 * d1, ch)
                    if ((LayerFlags.STRIDED_OUT in flags) or (LayerFlags.PAD64_OUT in flags)) and dst_str > ch:
                        padded_out = np.full((batch * d2 * d1, dst_str), fill_b, dtype=np.uint8)
                        padded_out[:, :ch] = y_2d
                        _write_blob(out_mem, layer.out_arena_off, padded_out.tobytes())
                    else:
                        _write_rows_2d(out_mem, layer.out_arena_off, y_2d, dst_str)
            else:
                raise ValueError(f"Unsupported TRANSPOSE_2D subop={subop}.")

        elif op in (OpType.LAYERNORM, OpType.RMSNORM):
            is_rms = (op == OpType.RMSNORM)
            base_m = int(layer.out_h) * int(layer.out_w)
            batch = int(layer.aux_u16) if (int(layer.aux_u16) > 1 and int(layer.m_padded) != base_m) else 1
            m_rows = base_m * batch
            ch = int(layer.in_c)
            per_ch = (LayerFlags.PER_CHANNEL_REQ in flags)
            fused_lut = (LayerFlags.FUSED_LUT in flags)
            pre_dt = (
                int(DType.UINT8)
                if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
            )
            pre_np_dt = _np_dt(pre_dt)
            pre_zp_val = (layer.out_zp & 0xFF) if pre_dt == int(DType.UINT8) else _s8_from_byte(layer.out_zp)

            in_np_dt = _np_dt(layer.in_dtype)
            x_2d = _read_rows_2d(in_mem, layer.in_arena_off, m_rows, ch, s1_str, in_np_dt)

            hdr_rec = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + _V6_EPILOGUE_RECORD_BYTES])
            raw_eps = int(hdr_rec.effective_bias) & 0xFFFFFFFF
            eps_q16 = 1 if raw_eps == 0 else raw_eps

            n_aff = ch if per_ch else 1
            gamma_q16 = np.zeros((n_aff,), dtype=np.int32)
            beta_q16 = np.zeros((n_aff,), dtype=np.int32)
            for c in range(n_aff):
                aff = ChannelEpilogue.unpack(
                    self.epilogue_mv[layer.epilogue_pkg_off + (c + 1) * _V6_EPILOGUE_RECORD_BYTES:layer.epilogue_pkg_off + (c + 2) * _V6_EPILOGUE_RECORD_BYTES]
                )
                gamma_q16[c] = aff.mult
                beta_q16[c] = aff.effective_bias

            if is_rms:
                out_q = eval_rmsnorm_rows_from_params(
                    x         = x_2d,
                    in_zp     = layer.in_zp_val,
                    eps_q16   = eps_q16,
                    gamma_q16 = gamma_q16,
                    out_zp    = pre_zp_val,
                    clamp_min = layer.clamp_min,
                    clamp_max = layer.clamp_max,
                    out_dtype = pre_np_dt,
                )
            else:
                out_q = eval_layernorm_rows_from_params(
                    x         = x_2d,
                    in_zp     = layer.in_zp_val,
                    eps_q16   = eps_q16,
                    gamma_q16 = gamma_q16,
                    beta_q16  = beta_q16,
                    out_zp    = pre_zp_val,
                    clamp_min = layer.clamp_min,
                    clamp_max = layer.clamp_max,
                    out_dtype = pre_np_dt,
                )

            out_u8 = out_q.view(np.uint8)
            lut_arr = None
            if fused_lut:
                epi_rec_b = (1 + n_aff) * _V6_EPILOGUE_RECORD_BYTES
                lut_off = layer.epilogue_pkg_off + align_up(epi_rec_b, LITENPU_ALIGN_BYTES)
                lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=lut_off)
                out_u8 = lut_arr[out_u8]

            if ((LayerFlags.STRIDED_OUT in flags) or (LayerFlags.PAD64_OUT in flags)) and dst_str > ch:
                tail_b = int(lut_arr[layer.out_zp & 0xFF]) if lut_arr is not None else (layer.out_zp & 0xFF)
                padded_out = np.full((m_rows, dst_str), tail_b, dtype=np.uint8)
                padded_out[:, :ch] = out_u8
                _write_blob(out_mem, layer.out_arena_off, padded_out.tobytes())
            else:
                _write_rows_2d(out_mem, layer.out_arena_off, out_u8.view(out_np_dt), dst_str)

        elif op == OpType.SOFTMAX:
            is_causal = bool(layer.reserved0 & SOFTMAX_R0_CAUSAL_MASK)
            base_m = int(layer.out_h) * int(layer.out_w)
            batch = int(layer.aux_u16) if ((not is_causal) and int(layer.aux_u16) > 1 and int(layer.m_padded) != base_m) else 1
            m_rows = base_m * batch
            ch = int(layer.in_c)
            c_base = max(1, int(layer.aux_u16)) if is_causal else 1
            s_q = max(1, int(layer.out_w))
            fused_lut = (LayerFlags.FUSED_LUT in flags)
            pre_dt = (
                int(DType.UINT8)
                if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
                else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
            )
            pre_np_dt = _np_dt(pre_dt)
            pre_zp_val = (layer.out_zp & 0xFF) if pre_dt == int(DType.UINT8) else _s8_from_byte(layer.out_zp)

            in_np_dt = _np_dt(layer.in_dtype)
            x_2d = _read_rows_2d(in_mem, layer.in_arena_off, m_rows, ch, s1_str, in_np_dt)
            rec = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + _V6_EPILOGUE_RECORD_BYTES])
            inv_out_q16 = int(rec.effective_bias) & 0xFFFFFFFF
            out_q = eval_softmax_rows_from_params(
                x                 = x_2d,
                exp_mult          = int(rec.mult),
                exp_rshift        = int(rec.rshift),
                inv_out_q16       = inv_out_q16,
                out_zp            = pre_zp_val,
                clamp_min         = layer.clamp_min,
                clamp_max         = layer.clamp_max,
                out_dtype         = pre_np_dt,
                causal_mask       = is_causal,
                causal_base       = c_base,
                seq_rows_per_head = s_q,
            )
            out_u8 = out_q.view(np.uint8)
            lut_arr = None
            if fused_lut:
                lut_off = layer.epilogue_pkg_off + LITENPU_ALIGN_BYTES
                lut_arr = np.frombuffer(self.epilogue_mv, dtype=np.uint8, count=256, offset=lut_off)
                out_u8 = lut_arr[out_u8]

            if ((LayerFlags.STRIDED_OUT in flags) or (LayerFlags.PAD64_OUT in flags)) and dst_str > ch:
                mz_b = int(np.clip(int(pre_zp_val), int(layer.clamp_min), int(layer.clamp_max))) & 0xFF
                raw_tail = mz_b if is_causal else (layer.out_zp & 0xFF)
                tail_b = int(lut_arr[raw_tail]) if lut_arr is not None else raw_tail
                padded_out = np.full((m_rows, dst_str), tail_b, dtype=np.uint8)
                padded_out[:, :ch] = out_u8
                _write_blob(out_mem, layer.out_arena_off, padded_out.tobytes())
            else:
                _write_rows_2d(out_mem, layer.out_arena_off, out_u8.view(out_np_dt), dst_str)

        elif op == OpType.GROUPNORM:
            in_np_dt = _np_dt(layer.in_dtype)
            x_3d = _read_rows_2d(
                in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, in_np_dt
            ).reshape(layer.in_h, layer.in_w, layer.in_c)
            hdr = np.frombuffer(self.weights_mv, dtype="<i4", count=4, offset=layer.weight_pkg_off)
            gb  = np.frombuffer(
                self.weights_mv, dtype="<i4", count=layer.out_c * 2, offset=layer.weight_pkg_off + 16
            ).reshape(layer.out_c, 2)
            out_q = eval_groupnorm_integer(
                x_3d,
                num_groups = max(1, int(layer.aux_u16)),
                in_zp      = layer.in_zp_val,
                eps_q16    = int(hdr[0]),
                gamma_q16  = gb[:, 0],
                beta_q16   = gb[:, 1],
                out_zp     = layer.out_zp_val,
                clamp_min  = layer.clamp_min,
                clamp_max  = layer.clamp_max,
                out_dtype  = out_np_dt,
            )
            _write_rows_2d(out_mem, layer.out_arena_off, out_q.reshape(-1, layer.out_c), dst_str)

        elif op == OpType.REDUCE_OP:
            in_np_dt = _np_dt(layer.in_dtype)
            x_3d = _read_rows_2d(
                in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, in_np_dt
            ).reshape(layer.in_h, layer.in_w, layer.in_c)
            rmode = int(layer.reserved0) & 0xFF
            amask = int(layer.reserved1) & 0xFF
            axes  = tuple(ax for ax in (0, 1, 2) if (amask & (1 << ax)) != 0)
            x_i64 = x_3d.astype(np.int64)
            if not axes:
                val = x_i64
            elif rmode == REDUCE_MODE_MAX:
                val = x_i64.max(axis=axes, keepdims=True)
            elif rmode == REDUCE_MODE_MIN:
                val = x_i64.min(axis=axes, keepdims=True)
            else:
                val = x_i64.sum(axis=axes, keepdims=True)
            rec = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + _V6_EPILOGUE_RECORD_BYTES])
            out_q = requantize_int32(
                val,
                np.int64(rec.effective_bias),
                np.int32(rec.mult),
                np.uint8(rec.rshift),
                zp_out    = layer.out_zp_val,
                clamp_min = layer.clamp_min,
                clamp_max = layer.clamp_max,
                out_dtype = out_np_dt,
            )
            _write_rows_2d(out_mem, layer.out_arena_off, out_q.reshape(-1, layer.out_c), dst_str)

        elif op == OpType.WHERE_SELECT:
            out_shape  = (layer.out_h, layer.out_w, layer.out_c)
            sflags     = int(layer.reserved0) & 0xFF
            bmask      = int(layer.aux_u16)
            cond_bcast = bmask & 0x3
            x_bcast    = (bmask >> 2) & 0x3
            y_bcast    = (bmask >> 4) & 0x3

            def _bshape(code: int) -> tuple[int, int, int]:
                if code == 1:
                    return (1, 1, layer.out_c)
                if code == 2:
                    return (layer.out_h, layer.out_w, 1)
                if code == 3:
                    return (1, 1, 1)
                return out_shape

            c_sh = _bshape(cond_bcast)
            if sflags & 4:
                c_bytes = _read_rows_2d(
                    in_mem, layer.in_arena_off, c_sh[0] * c_sh[1], c_sh[2] * 4, max(s1_str, c_sh[2] * 4), np.uint8
                )
                cond_arr = c_bytes.view(np.int32).reshape(c_sh)
            else:
                cond_arr = _read_rows_2d(
                    in_mem, layer.in_arena_off, c_sh[0] * c_sh[1], c_sh[2], s1_str, np.uint8
                ).reshape(c_sh)

            if sflags & 1:
                x_val: np.ndarray | int = int(layer.reserved1) & 0xFF
            else:
                x_sh = _bshape(x_bcast)
                x_val = _read_rows_2d(
                    in2_mem, layer.in2_arena_off, x_sh[0] * x_sh[1], x_sh[2], int(layer.kernel_packed), np.uint8
                ).reshape(x_sh)

            if sflags & 2:
                y_val: np.ndarray | int = int(layer.reserved2) & 0xFF
            else:
                y_sh = _bshape(y_bcast)
                y_val = _read_rows_2d(
                    ddr_mem, layer.pads_packed, y_sh[0] * y_sh[1], y_sh[2], int(layer.weight_pkg_off), np.uint8
                ).reshape(y_sh)

            w_sub = int(layer.reserved5)
            epi_c = layer.epilogue_pkg_off
            x_lut = None
            y_lut = None
            if w_sub & 1:
                x_lut = bytes(self.epilogue_mv[epi_c:epi_c + 256])
                epi_c += 256
            if w_sub & 2:
                y_lut = bytes(self.epilogue_mv[epi_c:epi_c + 256])

            out_u8 = eval_where_bytes(cond_arr, x_val, y_val, out_shape, x_lut=x_lut, y_lut=y_lut)
            _write_rows_2d(out_mem, layer.out_arena_off, out_u8.view(out_np_dt).reshape(-1, layer.out_c), dst_str)

        elif op == OpType.PRELU:
            in_np_dt = _np_dt(layer.in_dtype)
            x_3d = _read_rows_2d(
                in_mem, layer.in_arena_off, layer.in_h * layer.in_w, layer.in_c, s1_str, in_np_dt
            ).reshape(layer.in_h, layer.in_w, layer.in_c)
            slopes_q16 = np.frombuffer(
                self.weights_mv, dtype="<i4", count=layer.out_c, offset=layer.weight_pkg_off
            )
            rec = ChannelEpilogue.unpack(self.epilogue_mv[layer.epilogue_pkg_off:layer.epilogue_pkg_off + _V6_EPILOGUE_RECORD_BYTES])
            out_q = eval_prelu_integer(
                x_3d,
                in_zp      = -int(rec.effective_bias),
                slopes_q16 = slopes_q16,
                pos_mult   = int(rec.mult),
                pos_rshift = int(rec.rshift),
                out_zp     = layer.out_zp_val,
                clamp_min  = layer.clamp_min,
                clamp_max  = layer.clamp_max,
                out_dtype  = out_np_dt,
            )
            _write_rows_2d(out_mem, layer.out_arena_off, out_q.reshape(-1, layer.out_c), dst_str)

        elif op == OpType.ARGMAX:
            m_rows   = layer.in_h * layer.in_w
            in_np_dt = _np_dt(layer.in_dtype)
            x_2d     = _read_rows_2d(in_mem, layer.in_arena_off, m_rows, layer.in_c, s1_str, in_np_dt)
            am_idx   = x_2d.argmax(axis=1)
            if layer.out_dtype_code == int(DType.INT32):
                out = am_idx.astype("<i4")
            elif layer.out_dtype_code == int(DType.UINT8):
                out = np.minimum(am_idx, 255).astype(np.uint8)
            else:
                out = np.minimum(am_idx, 127).astype(np.int8)
            _write_blob(out_mem, layer.out_arena_off, out.tobytes())

        elif op == OpType.NOP:
            return

        else:
            raise ValueError(f"Unsupported layer op_type={layer.op_type}.")


# Hardware / RTL Test Vector Exporter (Feeds Units U4 & U5) ----------------------------------------

def export_golden_tile_vectors(
    pkg_bytes_or_path: bytes | str,
    input_i8: np.ndarray,
    layer_idx: int = 0,
    m_tile: int = 0,
    n_tile: int = 0,
    hw_config: HardwareConfig | None = None,
) -> dict:
    """Export exact bit-true stimulus & golden outputs for a single `[TM, TN]` tile of `layer_idx`."""
    emu = GoldenTileEmulator(pkg_bytes_or_path, hw_config=hw_config)
    if not (0 <= layer_idx < len(emu.layers)):
        raise ValueError(f"layer_idx {layer_idx} out of range [0, {len(emu.layers) - 1}].")

    in_arena, in_off = emu._prepack_primary_input(input_i8)
    arena = emu._make_dual_arena()
    _write_blob(_arena_target(arena, False, slot=_V6_SLOT_INPUT), in_off, in_arena)

    for idx in range(layer_idx):
        emu._execute_layer(arena, emu.layers[idx], step_idx=emu._layer_step_indices[idx])

    layer = emu.layers[layer_idx]
    flags = LayerFlags(layer.flags)
    if LayerFlags.HW_ACCELERATED not in flags:
        raise ValueError(f"Layer {layer_idx} (op={OpType(layer.op_type).name}) is not HW_ACCELERATED.")

    tm, tn, sk = emu.tile_m, emu.tile_n, emu.simd_k
    k_padded = layer.k_padded
    op = OpType(layer.op_type)
    groups = max(1, int(layer.aux_u16)) if op == OpType.CONV2D else 1
    if (int(layer.in_c) % groups) != 0 or (int(layer.out_c) % groups) != 0:
        raise ValueError(
            f"Layer {layer_idx} channels in_c={layer.in_c}, out_c={layer.out_c} not divisible by groups={groups}."
        )
    c_in_g = int(layer.in_c) // groups
    c_out_g = int(layer.out_c) // groups
    if (int(layer.n_padded) % groups) != 0:
        raise ValueError(f"Layer {layer_idx} n_padded={layer.n_padded} not divisible by groups={groups}.")
    n_pad_g = int(layer.n_padded) // groups
    if tn <= 0 or (n_pad_g % tn) != 0:
        raise ValueError(f"Layer {layer_idx} n_pad_group={n_pad_g} not divisible by tile_n={tn}.")
    n_tiles_g = n_pad_g // tn
    m_tiles = layer.m_padded // tm
    n_tiles = layer.n_padded // tn
    if n_tiles != groups * n_tiles_g:
        raise ValueError(
            f"Layer {layer_idx} n_tiles={n_tiles} != groups*n_tiles_g={groups * n_tiles_g}."
        )
    if not (0 <= m_tile < m_tiles) or not (0 <= n_tile < n_tiles):
        raise ValueError(f"(m_tile={m_tile}, n_tile={n_tile}) out of bounds ({m_tiles}, {n_tiles}).")
    g = n_tile // n_tiles_g
    nt_in_g = n_tile % n_tiles_g

    in_mem = _arena_target(arena, layer.in_onchip, slot=layer.input_slot)
    ddr_slot = _V6_SLOT_ARENA_DDR if len(emu.buffers) > _V6_SLOT_ARENA_DDR else None
    if LayerFlags.IM2COL_NEEDED in flags:
        group_scratch_bytes = int(layer.m_padded) * int(layer.k_padded)
        for gi in range(groups):
            materialize_hw_input_buffer(
                arena,
                layer,
                tile_n=tn,
                group_idx=gi,
                num_groups=groups,
                dst_offset=layer.in2_arena_off + gi * group_scratch_bytes,
                dst_slot=ddr_slot,
            )
        act_mem = _arena_target(arena, False, slot=ddr_slot)
        act_base = layer.in2_arena_off + g * group_scratch_bytes
        act_stride = k_padded
    else:
        act_mem = in_mem
        if LayerFlags.SPATIAL_IM2COL in flags:
            act_base = layer.in_arena_off + (g * align_up(c_in_g, emu.tile_k) if groups > 1 else 0)
        else:
            act_base = layer.in_arena_off + (g * c_in_g if groups > 1 else 0)
        act_stride = _src1_stride(layer, tn)

    per_ch = (LayerFlags.PER_CHANNEL_REQ in flags)
    fused_lut = (LayerFlags.FUSED_LUT in flags)
    asym_wzp = (LayerFlags.ASYM_WEIGHT_ZP in flags)
    pre_dt = (
        int(DType.UINT8)
        if (fused_lut and (layer.reserved5 & SUBFLAG_PRE_LUT_UINT8))
        else (int(DType.INT8) if fused_lut else layer.out_dtype_code)
    )

    m_logical = layer.out_h * layer.out_w or layer.m_padded
    eff_m = min(tm, max(0, m_logical - m_tile * tm))
    if LayerFlags.SPATIAL_IM2COL in flags:
        act_tile_i8 = _extract_spatial_im2col_tile(
            act_mem, layer, act_base, act_stride, m_tile, tm, emu.tile_k
        )
    else:
        in_tb = (LayerFlags.TILE_BLOCKED_IN in flags) and (LayerFlags.IM2COL_NEEDED not in flags)
        act_tile_i8 = _read_gemm_act_tile(
            act_mem, act_base, act_stride, m_tile, eff_m, k_padded, tm, emu.tile_k, tile_blocked=in_tb
        )

    w_is_4b = layer.w_dtype in (int(DType.INT4), int(DType.UINT4))
    w_is_u4 = (layer.w_dtype == int(DType.UINT4))
    grp_quant = (LayerFlags.GROUP_QUANT in flags)
    group_size = (1 << (int(layer.reserved1) & 0x0F)) if grp_quant else 0
    eff_cfg = emu._effective_hw_config()
    nt_w_bytes = (
        w4_ntile_weight_bytes(k_padded, eff_cfg, group_size)
        if w_is_4b else (tn * k_padded)
    )
    if w_is_4b:
        w_off_nt = layer.weight_pkg_off + n_tile * nt_w_bytes
        weight_tile_raw = bytes(emu.weights_mv[w_off_nt:w_off_nt + nt_w_bytes])
        w4_unp_nt, gm_unp_nt, gz_unp_nt = unpack_weights_w4_from_tiles(
            weight_tile_raw, n_padded=tn, k_padded=k_padded, cfg=eff_cfg, is_uint4=w_is_u4, group_size=group_size
        )
        weight_tile_packed_i8 = np.frombuffer(weight_tile_raw, dtype=np.int8).copy()
    else:
        w_layer = np.frombuffer(
            emu.weights_mv,
            dtype=np.int8,
            count=layer.n_padded * k_padded,
            offset=layer.weight_pkg_off,
        ).reshape(n_tiles, k_padded // sk, tn, sk)
        weight_tile_packed_i8 = np.ascontiguousarray(w_layer[n_tile].copy())
        w4_unp_nt = gm_unp_nt = gz_unp_nt = None

    epi_off = layer.epilogue_pkg_off + (n_tile * tn * _V6_EPILOGUE_RECORD_BYTES if per_ch else 0)
    epi_bytes = bytes(emu.epilogue_mv[epi_off:epi_off + (tn * _V6_EPILOGUE_RECORD_BYTES if per_ch else _V6_EPILOGUE_RECORD_BYTES)])
    if not per_ch:
        epi_bytes = epi_bytes * tn

    lut_bytes = None
    if fused_lut:
        epi_rec_bytes = (layer.n_padded * _V6_EPILOGUE_RECORD_BYTES) if per_ch else _V6_EPILOGUE_RECORD_BYTES
        lut_off = layer.epilogue_pkg_off + align_up(epi_rec_bytes, LITENPU_ALIGN_BYTES)
        lut_bytes = bytes(emu.epilogue_mv[lut_off:lut_off + 256])

    acc_i32, out_tile_i8 = emulate_single_tile(
        act_rows_i8           = act_tile_i8,
        weight_tile_packed_i8 = None if w_is_4b else weight_tile_packed_i8,
        epilogue_bytes        = epi_bytes,
        tile_m                = tm,
        tile_n                = tn,
        simd_k                = sk,
        per_channel           = per_ch,
        out_zp                = layer.out_zp,
        clamp_min             = layer.clamp_min,
        clamp_max             = layer.clamp_max,
        in_dtype              = layer.in_dtype,
        w_dtype               = layer.w_dtype,
        out_dtype             = pre_dt,
        asym_w_zp             = asym_wzp,
        fused_lut             = fused_lut,
        lut_bytes             = lut_bytes,
        tile_k                = emu.tile_k,
        w4_unpacked_nk        = w4_unp_nt,
        group_size            = group_size,
        g_mult_ng             = gm_unp_nt,
        g_wzp_ng              = gz_unp_nt,
    )

    arena_before_layer = bytes(arena)
    emu._execute_layer(arena, layer)
    arena_after_layer = bytes(arena)

    out_tb = (LayerFlags.TILE_BLOCKED_OUT in flags)
    if out_tb:
        out_base_off = int(layer.out_arena_off) + (m_tile * n_tiles + n_tile) * (tm * tn)
    else:
        out_col_start = (g * c_out_g + nt_in_g * tn) if groups > 1 else (n_tile * tn)
        out_base_off = int(layer.out_arena_off) + m_tile * tm * int(layer.n_padded) + out_col_start

    return {
        "layer_idx":             layer_idx,
        "layer_desc":            layer,
        "m_tile":                m_tile,
        "n_tile":                n_tile,
        "tile_m":                tm,
        "tile_n":                tn,
        "tile_k":                emu.tile_k,
        "simd_k":                sk,
        "k_padded":              k_padded,
        "in_row_stride":         act_stride,
        "out_row_stride":        layer.n_padded,
        "per_channel":           per_ch,
        "out_zp":                int(layer.out_zp),
        "clamp_min":             int(layer.clamp_min),
        "clamp_max":             int(layer.clamp_max),
        "act_base_off":          int(act_base + m_tile * tm * act_stride),
        "weight_base_off":       int(emu.header.weights_offset + layer.weight_pkg_off + n_tile * nt_w_bytes),
        "epilogue_base_off":     int(emu.header.epilogue_offset + epi_off),
        "out_base_off":          out_base_off,
        "act_tile_i8":           act_tile_i8,
        "weight_tile_packed_i8": weight_tile_packed_i8,
        "epilogue_bytes":        epi_bytes,
        "lut_bytes":             lut_bytes,
        "acc_i32":               acc_i32,
        "out_tile_i8":           out_tile_i8,
        "arena_before_layer":    arena_before_layer,
        "arena_after_layer":     arena_after_layer,
    }
