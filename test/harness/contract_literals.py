#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Independent P8.S2 op/wire contract literal tables (test-only pure data).

Single independent literal copy audited against the pre-P8.S2 tree; shared by
`test_common_abi`, `test_capability_matrix`, and `test_operator_registry` so the
interface/parity tests remain non-tautological without duplicating the tables.
Tuples are immutable and mappings are read-only `MappingProxyType` views; this
module contains no functions, callbacks, hooks, or production imports and is
intentionally not re-exported from `test.harness.__init__`.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

P8S2_OP_TYPE_CANONICAL: tuple[tuple[str, int], ...] = (
    ("NOP", 0x00),
    ("GEMM", 0x01),
    ("CONV2D", 0x02),
    ("DEPTHWISE_CONV2D", 0x03),
    ("CONV_TRANSPOSE2D", 0x04),
    ("BATCHED_MATMUL", 0x05),
    ("QUANTIZE_INPUT", 0x10),
    ("DEQUANTIZE_OUTPUT", 0x11),
    ("MAXPOOL2D", 0x12),
    ("AVGPOOL2D", 0x13),
    ("GLOBAL_AVGPOOL2D", 0x14),
    ("FLATTEN_RESHAPE", 0x15),
    ("ELEMWISE_ADD", 0x16),
    ("ARGMAX", 0x17),
    ("SOFTMAX_FP32", 0x18),
    ("ELEMWISE_MUL", 0x19),
    ("LUT_ACT", 0x1A),
    ("CONCAT", 0x1B),
    ("SLICE", 0x1C),
    ("RESIZE_NEAREST", 0x1D),
    ("PAD", 0x1E),
    ("TRANSPOSE_2D", 0x1F),
    ("LAYERNORM", 0x20),
    ("RMSNORM", 0x21),
    ("GATHER", 0x22),
    ("GLOBAL_MAXPOOL2D", 0x23),
    ("RESIZE_BILINEAR", 0x24),
    ("DEPTH_TO_SPACE", 0x25),
    ("GROUPNORM", 0x26),
    ("REDUCE_OP", 0x27),
    ("WHERE_SELECT", 0x28),
    ("PRELU", 0x29),
)
P8S2_OP_TYPE_ALIASES: Mapping[str, str] = MappingProxyType({"SOFTMAX": "SOFTMAX_FP32"})
P8S2_OP_TYPE_MEMBERS: tuple[tuple[str, int], ...] = (
    ("NOP", 0x00),
    ("GEMM", 0x01),
    ("CONV2D", 0x02),
    ("DEPTHWISE_CONV2D", 0x03),
    ("CONV_TRANSPOSE2D", 0x04),
    ("BATCHED_MATMUL", 0x05),
    ("QUANTIZE_INPUT", 0x10),
    ("DEQUANTIZE_OUTPUT", 0x11),
    ("MAXPOOL2D", 0x12),
    ("AVGPOOL2D", 0x13),
    ("GLOBAL_AVGPOOL2D", 0x14),
    ("FLATTEN_RESHAPE", 0x15),
    ("ELEMWISE_ADD", 0x16),
    ("ARGMAX", 0x17),
    ("SOFTMAX_FP32", 0x18),
    ("SOFTMAX", 0x18),
    ("ELEMWISE_MUL", 0x19),
    ("LUT_ACT", 0x1A),
    ("CONCAT", 0x1B),
    ("SLICE", 0x1C),
    ("RESIZE_NEAREST", 0x1D),
    ("PAD", 0x1E),
    ("TRANSPOSE_2D", 0x1F),
    ("LAYERNORM", 0x20),
    ("RMSNORM", 0x21),
    ("GATHER", 0x22),
    ("GLOBAL_MAXPOOL2D", 0x23),
    ("RESIZE_BILINEAR", 0x24),
    ("DEPTH_TO_SPACE", 0x25),
    ("GROUPNORM", 0x26),
    ("REDUCE_OP", 0x27),
    ("WHERE_SELECT", 0x28),
    ("PRELU", 0x29),
)
P8S2_ACT_TYPES: Mapping[str, int] = MappingProxyType({"NONE": 0, "RELU": 1, "RELU6": 2, "CLAMP": 3})
P8S2_LAYER_FLAGS: Mapping[str, int] = MappingProxyType({
    "NONE": 0,
    "HW_ACCELERATED": 1,
    "PER_CHANNEL_REQ": 2,
    "IM2COL_NEEDED": 4,
    "IN_PLACE_ALIAS": 8,
    "FUSED_LUT": 16,
    "STRIDED_IN": 32,
    "STRIDED_OUT": 64,
    "BROADCAST_IN2": 128,
    "ASYM_WEIGHT_ZP": 256,
    "GROUP_QUANT": 512,
    "TRANSPOSE_B": 1024,
    "SPATIAL_IM2COL": 2048,
    "PAD64_IN": 4096,
    "PAD64_OUT": 8192,
    "TILE_BLOCKED_IN": 16384,
    "TILE_BLOCKED_OUT": 32768,
})
P8S2_SUBFLAGS: Mapping[str, int] = MappingProxyType({
    "IN2_UINT8": 1,
    "STRIDED_IN2": 2,
    "PRE_LUT_UINT8": 4,
    "POOL_EXCLUDE_PAD": 8,
    "AXIS_H": 16,
    "AXIS_W": 32,
    "FLAT_STREAM": 64,
    "DECONV_INTERLEAVE": 128,
})
P8S2_SPATIAL_AUX: Mapping[str, int] = MappingProxyType({
    "GLOBAL_POOL": 1,
    "EXCLUDE_PAD": 2,
    "POOL_BYPASS": 4,
    "CACHE_RESET": 8,
})
P8S2_LAYER_SPACE: Mapping[str, int] = MappingProxyType({
    "IN_ONCHIP": 8192,
    "IN2_ONCHIP": 16384,
    "OUT_ONCHIP": 32768,
})
P8S2_TRANSPOSE_SUBOP: Mapping[str, int] = MappingProxyType({"MAT2D": 0, "SWAP_MID": 1})
P8S2_REDUCE_MODES: Mapping[str, int] = MappingProxyType({"MEAN": 0, "MAX": 1, "MIN": 2, "SUM": 3})
P8S2_RESIZE_COORDS: Mapping[str, int] = MappingProxyType({
    "HALF_PIXEL": 0,
    "ALIGN_CORNERS": 2,
    "ASYMMETRIC": 4,
})
P8S2_PAD_MODES: Mapping[str, int] = MappingProxyType({"CONSTANT": 0, "EDGE": 1, "REFLECT": 2})
P8S2_D2S_FLAGS: Mapping[str, int] = MappingProxyType({"CRD": 1, "S2D": 2})
P8S2_GATHER_R0: Mapping[str, int] = MappingProxyType({"WEIGHT_TABLE": 1, "CONST_INDICES": 2})
P8S2_IO_DIR: Mapping[str, int] = MappingProxyType({"INPUT": 0, "OUTPUT": 1, "STATE_INOUT": 2})
P8S2_IO_LAYOUT: Mapping[str, int] = MappingProxyType({
    "RAW": 0, "NCHW": 1, "NCL": 2, "NHWC": 3, "LOGICAL": 4,
})
P8S2_IO_PREPACK: Mapping[str, int] = MappingProxyType({"NONE": 0, "CH_PAD_NHWC": 1})
P8S2_WIRE_SCALARS: Mapping[str, int] = MappingProxyType({
    "LP_CONSTANTS_MAGIC": 844120908,
    "LP_CONSTANTS_VERSION": 2,
    "LP_CONSTANTS_HEADER_BYTES": 64,
    "LP_CONSTANTS_ALIGNMENT": 64,
    "LP_OP_RECORD_MAGIC": 827346764,
    "LP_OP_RECORD_VERSION": 1,
    "LP_OP_RECORD_BYTES": 128,
    "LP_OP_RECORD_USED_BYTES": 84,
    "LP_OP_RECORD_TAIL_BYTES": 44,
    "LP_OP_RECORD_SLOT_NONE": 65535,
    "LP_OP_RECORD_SLOT_MAX": 6,
    "LP_V6_IO_RECORD_BYTES": 64,
    "LP_V6_IO_RECORD_NAME_BYTES": 24,
    "LP_GEMM_PARAMS_VERSION": 1,
    "LP_GEMM_PARAMS_BYTES": 128,
    "LP_GEMM_PARAMS_FLAG_PER_CHANNEL": 1,
    "LP_GEMM_PARAMS_FLAG_CANONICAL_ROW_MAJOR": 2,
    "LP_GEMM_PARAMS_FLAG_ASYM_WEIGHT_ZP": 4,
    "LP_GEMM_PARAMS_FLAG_TAIL_FROZEN": 8,
    "LP_GEMM_PARAMS_FLAG_ALL_MASK": 15,
    "LP_EPILOGUE_RECORD_BYTES": 12,
    "LP_PAYLOAD_OP_KIND_GEMM": 1,
    "LP_PAYLOAD_FLAG_PER_CHANNEL": 1,
    "LP_PAYLOAD_FLAG_CANONICAL_ROW_MAJOR_WEIGHTS": 2,
    "LP_PAYLOAD_ACT_TYPE_SHIFT": 8,
    "LP_PAYLOAD_ACT_TYPE_MASK": 255,
    "LP_PAYLOAD_FLAG_ALL_MASK": 65283,
})
P8S2_WIRE_FORMATS: Mapping[str, str] = MappingProxyType({
    "LP_CONSTANTS_HEADER_FMT": "<16I",
    "LP_OP_RECORD_FMT": "<IHBBBBHHH6H4H6H6I2h2b6B44x",
    "LP_V6_IO_RECORD_FMT": "<BBBBIIIfIIII24sBBBB",
    "LP_GEMM_PARAMS_FMT": "<IIIIIIIIIIIHHHHHHBBBBBBBBiiiiIIIIIIIIIIII",
    "LP_EPILOGUE_RECORD_FMT": "<iiBbBB",
})
P8S2_CONSTANTS_HEADER_FIELDS: tuple[str, ...] = (
    "magic", "version", "record_count", "weights_offset", "weights_size",
    "epilogue_offset", "epilogue_size", "params_offset", "params_size",
    "aux_offset", "aux_size", "op_records_offset", "op_records_size",
    "io_records_offset", "io_records_size", "total_size",
)
P8S2_CONSTANTS_HEADER_OFFSETS: Mapping[str, int] = MappingProxyType({
    "magic": 0, "version": 4, "record_count": 8, "weights_offset": 12,
    "weights_size": 16, "epilogue_offset": 20, "epilogue_size": 24,
    "params_offset": 28, "params_size": 32, "aux_offset": 36, "aux_size": 40,
    "op_records_offset": 44, "op_records_size": 48, "io_records_offset": 52,
    "io_records_size": 56, "total_size": 60,
})
P8S2_OP_RECORD_FIELDS: tuple[str, ...] = (
    "magic", "version", "op_type", "act_type", "in_dtype", "w_dtype",
    "out_dtype", "layer_flags", "reserved_u16", "in_h", "in_w", "in_c",
    "out_h", "out_w", "out_c", "m_padded", "n_padded", "k_padded",
    "kernel_packed", "input_slot", "input2_slot", "output_slot", "weight_slot",
    "epilogue_slot", "reserved_slot", "in_arena_off", "in2_arena_off",
    "out_arena_off", "weight_pkg_off", "epilogue_pkg_off", "pads_packed",
    "clamp_min", "clamp_max", "in_zp", "out_zp", "param0", "param1", "param2",
    "param3", "param4", "param5",
)
P8S2_OP_RECORD_OFFSETS: Mapping[str, int] = MappingProxyType({
    "magic": 0, "version": 4, "op_type": 6, "act_type": 7, "in_dtype": 8,
    "w_dtype": 9, "out_dtype": 10, "layer_flags": 12, "reserved_u16": 14,
    "in_h": 16, "in_w": 18, "in_c": 20, "out_h": 22, "out_w": 24, "out_c": 26,
    "m_padded": 28, "n_padded": 30, "k_padded": 32, "kernel_packed": 34,
    "input_slot": 36, "input2_slot": 38, "output_slot": 40, "weight_slot": 42,
    "epilogue_slot": 44, "reserved_slot": 46, "in_arena_off": 48,
    "in2_arena_off": 52, "out_arena_off": 56, "weight_pkg_off": 60,
    "epilogue_pkg_off": 64, "pads_packed": 68, "clamp_min": 72, "clamp_max": 74,
    "in_zp": 76, "out_zp": 77, "param0": 78, "param1": 79, "param2": 80,
    "param3": 81, "param4": 82, "param5": 83,
})
P8S2_V6_IO_RECORD_FIELDS: tuple[str, ...] = (
    "direction", "dtype", "zp", "ndim", "arena_offset", "byte_size",
    "row_stride_bytes", "scale", "shape0", "shape1", "shape2", "shape3",
    "name", "layout", "prepack_kind", "prepack_pad_value", "prepack_flags",
)
P8S2_V6_IO_RECORD_OFFSETS: Mapping[str, int] = MappingProxyType({
    "direction": 0, "dtype": 1, "zp": 2, "ndim": 3, "arena_offset": 4,
    "byte_size": 8, "row_stride_bytes": 12, "scale": 16, "shape0": 20,
    "shape1": 24, "shape2": 28, "shape3": 32, "name": 36, "layout": 60,
    "prepack_kind": 61, "prepack_pad_value": 62, "prepack_flags": 63,
})
P8S2_GEMM_PARAMS_FIELDS: tuple[str, ...] = (
    "version", "m", "n", "k", "m_padded", "n_padded", "k_padded", "m_tiles",
    "n_tiles", "k_tiles", "tile_count", "tile_m", "tile_n", "tile_k", "simd_k",
    "flags", "reserved_u16", "in_dtype", "w_dtype", "out_dtype", "act_type",
    "reserved_u8_0", "reserved_u8_1", "reserved_u8_2", "reserved_u8_3", "in_zp",
    "out_zp", "clamp_min", "clamp_max", "weight_offset", "weight_bytes",
    "weight_row_stride_bytes", "epilogue_offset", "epilogue_count",
    "epilogue_record_bytes", "weight_scale_ref", "weight_scale_count",
    "weight_zp_ref", "weight_zp_count", "in_scale_ref", "out_scale_ref",
)
P8S2_GEMM_PARAMS_OFFSETS: Mapping[str, int] = MappingProxyType({
    "version": 0, "m": 4, "n": 8, "k": 12, "m_padded": 16, "n_padded": 20,
    "k_padded": 24, "m_tiles": 28, "n_tiles": 32, "k_tiles": 36,
    "tile_count": 40, "tile_m": 44, "tile_n": 46, "tile_k": 48, "simd_k": 50,
    "flags": 52, "reserved_u16": 54, "in_dtype": 56, "w_dtype": 57,
    "out_dtype": 58, "act_type": 59, "reserved_u8_0": 60, "reserved_u8_1": 61,
    "reserved_u8_2": 62, "reserved_u8_3": 63, "in_zp": 64, "out_zp": 68,
    "clamp_min": 72, "clamp_max": 76, "weight_offset": 80, "weight_bytes": 84,
    "weight_row_stride_bytes": 88, "epilogue_offset": 92, "epilogue_count": 96,
    "epilogue_record_bytes": 100, "weight_scale_ref": 104,
    "weight_scale_count": 108, "weight_zp_ref": 112, "weight_zp_count": 116,
    "in_scale_ref": 120, "out_scale_ref": 124,
})
P8S2_EPILOGUE_FIELDS: tuple[str, ...] = (
    "effective_bias", "mult", "rshift", "w_zp", "flags", "reserved",
)
P8S2_EPILOGUE_OFFSETS: Mapping[str, int] = MappingProxyType({
    "effective_bias": 0, "mult": 4, "rshift": 8, "w_zp": 9,
    "flags": 10, "reserved": 11,
})
