#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

import json
import os
import shutil
import struct
import tempfile
import unittest
import subprocess

import numpy as np

import litenpu.common as common
from litenpu.common import (
    IO_LAYOUT_NCL,
    IO_LAYOUT_NCHW,
    IO_LAYOUT_RAW,
    IO_PREPACK_CH_PAD_NHWC,
    IO_PREPACK_NONE,
    LITENPU_ABI_VERSION,
    LITENPU_HW_ABI_VERSION,
    LITENPU_PKG_ABI_VERSION,
    LITENPU_PKG_MAGIC,
    ActType,
    AddrSpaceID,
    ChannelEpilogue,
    DescOpcode,
    DType,
    HWTileDesc,
    HardwareConfig,
    HWFeature,
    LayerDesc,
    LayerFlags,
    ModelSource,
    OpType,
    PackageIOBinding,
    io_binding_logical_channels,
    io_binding_logical_rows,
    io_binding_requires_prepack,
    io_binding_storage_bytes,
    pack_addr_space_cfg,
    prepack_io_bytes,
    quantize_multiplier,
    requantize_int32,
)


# P8.S2 op/wire contract expected values (independent literals audited against the pre-P8.S2 tree).

_P8S2_OP_TYPE_CANONICAL: tuple[tuple[str, int], ...] = (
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
_P8S2_OP_TYPE_ALIASES: dict[str, str] = {"SOFTMAX": "SOFTMAX_FP32"}
_P8S2_OP_TYPE_MEMBERS: tuple[tuple[str, int], ...] = (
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

_P8S2_ACT_TYPES: dict[str, int] = {"NONE": 0, "RELU": 1, "RELU6": 2, "CLAMP": 3}
_P8S2_LAYER_FLAGS: dict[str, int] = {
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
}
_P8S2_SUBFLAGS: dict[str, int] = {
    "IN2_UINT8": 1,
    "STRIDED_IN2": 2,
    "PRE_LUT_UINT8": 4,
    "POOL_EXCLUDE_PAD": 8,
    "AXIS_H": 16,
    "AXIS_W": 32,
    "FLAT_STREAM": 64,
    "DECONV_INTERLEAVE": 128,
}
_P8S2_SPATIAL_AUX: dict[str, int] = {
    "GLOBAL_POOL": 1,
    "EXCLUDE_PAD": 2,
    "POOL_BYPASS": 4,
    "CACHE_RESET": 8,
}
_P8S2_LAYER_SPACE: dict[str, int] = {
    "IN_ONCHIP": 8192,
    "IN2_ONCHIP": 16384,
    "OUT_ONCHIP": 32768,
}
_P8S2_TRANSPOSE_SUBOP: dict[str, int] = {"MAT2D": 0, "SWAP_MID": 1}
_P8S2_REDUCE_MODES: dict[str, int] = {"MEAN": 0, "MAX": 1, "MIN": 2, "SUM": 3}
_P8S2_RESIZE_COORDS: dict[str, int] = {
    "HALF_PIXEL": 0,
    "ALIGN_CORNERS": 2,
    "ASYMMETRIC": 4,
}
_P8S2_PAD_MODES: dict[str, int] = {"CONSTANT": 0, "EDGE": 1, "REFLECT": 2}
_P8S2_D2S_FLAGS: dict[str, int] = {"CRD": 1, "S2D": 2}
_P8S2_GATHER_R0: dict[str, int] = {"WEIGHT_TABLE": 1, "CONST_INDICES": 2}
_P8S2_IO_DIR: dict[str, int] = {"INPUT": 0, "OUTPUT": 1, "STATE_INOUT": 2}
_P8S2_IO_LAYOUT: dict[str, int] = {
    "RAW": 0, "NCHW": 1, "NCL": 2, "NHWC": 3, "LOGICAL": 4,
}
_P8S2_IO_PREPACK: dict[str, int] = {"NONE": 0, "CH_PAD_NHWC": 1}

# Wire scalar/flag/offset expected values (frozen v6 wire layout; no byte changes in P8.S2).
_P8S2_WIRE_SCALARS: dict[str, int] = {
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
}
_P8S2_WIRE_FORMATS: dict[str, str] = {
    "LP_CONSTANTS_HEADER_FMT": "<16I",
    "LP_OP_RECORD_FMT": "<IHBBBBHHH6H4H6H6I2h2b6B44x",
    "LP_V6_IO_RECORD_FMT": "<BBBBIIIfIIII24sBBBB",
    "LP_GEMM_PARAMS_FMT": "<IIIIIIIIIIIHHHHHHBBBBBBBBiiiiIIIIIIIIIIII",
    "LP_EPILOGUE_RECORD_FMT": "<iiBbBB",
}
_P8S2_CONSTANTS_HEADER_FIELDS: tuple[str, ...] = (
    "magic", "version", "record_count", "weights_offset", "weights_size",
    "epilogue_offset", "epilogue_size", "params_offset", "params_size",
    "aux_offset", "aux_size", "op_records_offset", "op_records_size",
    "io_records_offset", "io_records_size", "total_size",
)
_P8S2_CONSTANTS_HEADER_OFFSETS: dict[str, int] = {
    "magic": 0, "version": 4, "record_count": 8, "weights_offset": 12,
    "weights_size": 16, "epilogue_offset": 20, "epilogue_size": 24,
    "params_offset": 28, "params_size": 32, "aux_offset": 36, "aux_size": 40,
    "op_records_offset": 44, "op_records_size": 48, "io_records_offset": 52,
    "io_records_size": 56, "total_size": 60,
}
_P8S2_OP_RECORD_FIELDS: tuple[str, ...] = (
    "magic", "version", "op_type", "act_type", "in_dtype", "w_dtype",
    "out_dtype", "layer_flags", "reserved_u16", "in_h", "in_w", "in_c",
    "out_h", "out_w", "out_c", "m_padded", "n_padded", "k_padded",
    "kernel_packed", "input_slot", "input2_slot", "output_slot", "weight_slot",
    "epilogue_slot", "reserved_slot", "in_arena_off", "in2_arena_off",
    "out_arena_off", "weight_pkg_off", "epilogue_pkg_off", "pads_packed",
    "clamp_min", "clamp_max", "in_zp", "out_zp", "param0", "param1", "param2",
    "param3", "param4", "param5",
)
_P8S2_OP_RECORD_OFFSETS: dict[str, int] = {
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
}
_P8S2_V6_IO_RECORD_FIELDS: tuple[str, ...] = (
    "direction", "dtype", "zp", "ndim", "arena_offset", "byte_size",
    "row_stride_bytes", "scale", "shape0", "shape1", "shape2", "shape3",
    "name", "layout", "prepack_kind", "prepack_pad_value", "prepack_flags",
)
_P8S2_V6_IO_RECORD_OFFSETS: dict[str, int] = {
    "direction": 0, "dtype": 1, "zp": 2, "ndim": 3, "arena_offset": 4,
    "byte_size": 8, "row_stride_bytes": 12, "scale": 16, "shape0": 20,
    "shape1": 24, "shape2": 28, "shape3": 32, "name": 36, "layout": 60,
    "prepack_kind": 61, "prepack_pad_value": 62, "prepack_flags": 63,
}
_P8S2_GEMM_PARAMS_FIELDS: tuple[str, ...] = (
    "version", "m", "n", "k", "m_padded", "n_padded", "k_padded", "m_tiles",
    "n_tiles", "k_tiles", "tile_count", "tile_m", "tile_n", "tile_k", "simd_k",
    "flags", "reserved_u16", "in_dtype", "w_dtype", "out_dtype", "act_type",
    "reserved_u8_0", "reserved_u8_1", "reserved_u8_2", "reserved_u8_3", "in_zp",
    "out_zp", "clamp_min", "clamp_max", "weight_offset", "weight_bytes",
    "weight_row_stride_bytes", "epilogue_offset", "epilogue_count",
    "epilogue_record_bytes", "weight_scale_ref", "weight_scale_count",
    "weight_zp_ref", "weight_zp_count", "in_scale_ref", "out_scale_ref",
)
_P8S2_GEMM_PARAMS_OFFSETS: dict[str, int] = {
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
}
_P8S2_EPILOGUE_FIELDS: tuple[str, ...] = (
    "effective_bias", "mult", "rshift", "w_zp", "flags", "reserved",
)
_P8S2_EPILOGUE_OFFSETS: dict[str, int] = {
    "effective_bias": 0, "mult": 4, "rshift": 8, "w_zp": 9,
    "flags": 10, "reserved": 11,
}


class TestCommonABI(unittest.TestCase):
    def test_dtype_extensibility(self):
        self.assertEqual(DType.INT8.bitwidth, 8)
        self.assertEqual(DType.INT8.qmin_qmax, (-128, 127))
        self.assertEqual(DType.UINT8.qmin_qmax, (0, 255))
        self.assertEqual(DType.INT4.bitwidth, 4)
        self.assertEqual(DType.FP16.bitwidth, 16)

        cfg = HardwareConfig(supported_dtypes=(DType.INT8, DType.INT4))
        cfg.validate()
        self.assertTrue(cfg.dtype_mask & (1 << int(DType.INT8)))
        self.assertTrue(cfg.dtype_mask & (1 << int(DType.INT4)))
        self.assertFalse(cfg.dtype_mask & (1 << int(DType.FP16)))

    def test_layer_desc_internal_ir_and_channel_epilogue_roundtrip(self):
        layer = LayerDesc(
            op_type          = int(OpType.CONV2D),
            act_type         = int(ActType.RELU),
            in_dtype         = int(DType.INT8),
            w_dtype          = int(DType.INT8),
            out_dtype        = int(DType.INT8),
            flags            = int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ | LayerFlags.IM2COL_NEEDED),
            in_h             = 28,
            in_w             = 28,
            in_c             = 1,
            out_h            = 28,
            out_w            = 28,
            out_c            = 8,
            m_padded         = 784,
            n_padded         = 16,
            k_padded         = 16,
            kernel_packed    = LayerDesc.pack_kernel(3, 3, 1, 1),
            pads_packed      = LayerDesc.pack_pads(1, 1, 1, 1),
            clamp_min        = -128,
            clamp_max        = 127,
            in_zp            = -128,
            out_zp           = -128,
        )
        self.assertEqual(LayerDesc.SIZE_BYTES, 64)
        self.assertEqual(layer.out_dtype_code, int(DType.INT8))
        self.assertEqual(layer.quant_scheme_code, 0)
        self.assertEqual(layer.unpack_kernel(), (3, 3, 1, 1))
        kp, hi = LayerDesc.pack_kernel_ext(17, 5, 3, 2)
        layer.kernel_packed = kp
        layer.reserved1 = hi
        self.assertEqual(layer.unpack_kernel(), (17, 5, 3, 2))
        self.assertEqual(LayerDesc.pack_aux_u16(0x1234), (0x34, 0x12))
        layer.reserved3, layer.reserved4 = LayerDesc.pack_aux_u16(0xBEEF)
        self.assertEqual(layer.aux_u16, 0xBEEF)
        self.assertEqual(layer.in_zp_val, -128)
        self.assertEqual(layer.out_zp_val, -128)
        self.assertEqual(layer.in2_zp_val, 0)

        epi = ChannelEpilogue(effective_bias=-123, mult=0x12345678, rshift=7, w_zp=-5)
        epi_bytes = epi.pack()
        self.assertEqual(len(epi_bytes), 12)
        self.assertEqual(ChannelEpilogue.unpack(epi_bytes), epi)

    def test_pkg_abi_is_v6_only_and_decoupled_from_hw_abi(self):
        self.assertEqual(LITENPU_HW_ABI_VERSION, 3)
        self.assertEqual(LITENPU_ABI_VERSION, LITENPU_HW_ABI_VERSION)  # legacy alias for CSR / hw-caps checks
        self.assertEqual(LITENPU_PKG_ABI_VERSION, 6)
        self.assertEqual(LITENPU_PKG_MAGIC, 0x4E4E584C)
        self.assertFalse(hasattr(common, "LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED"))
        self.assertFalse(hasattr(common, "PackageHeader"))
        for legacy in (
            "PKG_FLAGS_FEATURES_MASK",
            "PKG_FLAGS_SIMD_K_SHIFT",
            "PKG_FLAGS_ONCHIP_KB_SHIFT",
            "PKG_MAX_IO_BINDINGS",
            "pack_package_flags",
            "pack_package_io_bindings",
            "unpack_package_io_bindings",
            "package_trailer_layout",
            "package_trailer_offset",
            "package_expected_bytes",
        ):
            self.assertFalse(hasattr(common, legacy), legacy)
        self.assertEqual(HardwareConfig().abi_version, LITENPU_HW_ABI_VERSION)
        self.assertEqual(
            {member.name: int(member) for member in ModelSource},
            {
                "EMBEDDED_C_ARRAY": 0,
                "HOST_UPLOAD": 1,
                "SPI_FLASH_MMAP": 2,
                "SDCARD_FAT32": 3,
            },
        )

    def test_v6_plan_schema_header_and_clean_abi_reject(self):
        from litenpu.compiler import plan_schema as ps

        self.assertEqual(ps.PKG_V6_MAGIC, LITENPU_PKG_MAGIC)
        self.assertEqual(ps.PKG_V6_ABI_VERSION, LITENPU_PKG_ABI_VERSION)
        self.assertEqual(ps.PKG_V6_ABI_VERSION, 6)
        self.assertEqual(ps.PKG_V6_HEADER_BYTES, 128)
        self.assertEqual(ps.PKG_V6_DIRECTORY_OFFSET, 128)

        hdr = ps.PkgV6Header(total_size=128, section_count=0)
        raw = hdr.pack()
        self.assertEqual(len(raw), 128)
        self.assertEqual(int.from_bytes(raw[0:4], "little"), LITENPU_PKG_MAGIC)
        self.assertEqual(int.from_bytes(raw[4:8], "little"), LITENPU_PKG_ABI_VERSION)
        unpacked = ps.PkgV6Header.unpack(raw)
        self.assertEqual(unpacked.magic, LITENPU_PKG_MAGIC)
        self.assertEqual(unpacked.abi_version, LITENPU_PKG_ABI_VERSION)
        self.assertEqual(unpacked.header_size, 128)
        self.assertEqual(unpacked.directory_offset, 128)
        self.assertEqual(unpacked.directory_entry_size, 32)

        # v4/v5/unknown ABI and bad magic cleanly reject before payload parsing.
        for abi in (0, 4, 5, 7, 99):
            with self.subTest(abi=abi):
                with self.assertRaises(ps.PlanValidationError) as cm:
                    ps.parse_v6_package(struct.pack("<II", int(LITENPU_PKG_MAGIC), abi))
                self.assertEqual(int(cm.exception.code), int(ps.LP_ERR_BAD_ABI))
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.parse_v6_package(struct.pack("<II", 0x12345678, 6))
        self.assertEqual(int(cm.exception.code), int(ps.LP_ERR_BAD_MAGIC))
        with self.assertRaises(ps.PlanValidationError) as cm:
            ps.parse_v6_package(raw[:64])
        self.assertEqual(int(cm.exception.code), int(ps.LP_ERR_PKG_TRUNCATED))

    def test_io_binding_prepack_contract_and_metadata_only(self):
        b = PackageIOBinding(
            direction=0, dtype=int(DType.INT8), zp=-4, ndim=4,
            arena_offset=0, byte_size=12, row_stride_bytes=4, scale=0.25,
            shape0=1, shape1=3, shape2=2, shape3=2, name="x", layout=IO_LAYOUT_NCHW,
            prepack_kind=IO_PREPACK_CH_PAD_NHWC, prepack_pad_value=252, prepack_flags=0,
        )
        # PackageIOBinding is an internal metadata dataclass, not a v5 trailer wire record.
        self.assertFalse(hasattr(b, "pack"))
        self.assertFalse(hasattr(PackageIOBinding, "unpack"))
        self.assertFalse(hasattr(PackageIOBinding, "SIZE_BYTES"))
        self.assertTrue(io_binding_requires_prepack(b))
        self.assertEqual(io_binding_logical_channels(b), 3)
        self.assertEqual(io_binding_logical_rows(b), 4)
        self.assertEqual(io_binding_storage_bytes(b), 16)
        logical = bytes([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        prepped = prepack_io_bytes(b, logical)
        self.assertEqual(prepped, bytes([
            1, 2, 3, 252,
            4, 5, 6, 252,
            7, 8, 9, 252,
            10, 11, 12, 252,
        ]))
        plain = PackageIOBinding(
            direction=0, dtype=int(DType.INT8), zp=0, ndim=2,
            byte_size=12, row_stride_bytes=4, shape0=3, shape1=4,
            layout=IO_LAYOUT_RAW, prepack_kind=IO_PREPACK_NONE,
        )
        self.assertFalse(io_binding_requires_prepack(plain))
        self.assertEqual(io_binding_storage_bytes(plain), 12)
        self.assertEqual(prepack_io_bytes(plain, logical), logical)
        self.assertEqual(io_binding_logical_channels(plain), 4)
        self.assertEqual(io_binding_logical_rows(plain), 3)

        # The v6 IO record conversion keeps all metadata fields intact.
        from litenpu.compiler import plan_payload as pp

        rec = pp.V6IoRecord.from_package_io_binding(b)
        raw = rec.pack()
        self.assertEqual(len(raw), 64)
        self.assertEqual(pp.V6IoRecord.unpack(raw), rec)
        self.assertEqual(rec.name, "x")
        self.assertEqual(rec.layout, IO_LAYOUT_NCHW)
        self.assertEqual(rec.prepack_kind, IO_PREPACK_CH_PAD_NHWC)
        self.assertEqual(rec.prepack_pad_value, 252)

    def test_c_header_abi_matches_python_structs(self):
        gcc = os.environ.get("CC") or shutil.which("riscv64-unknown-elf-gcc") or shutil.which("gcc")
        if gcc is None:
            self.skipTest("No C compiler available.")

        test_dir = os.path.dirname(os.path.abspath(__file__))
        sw_inc   = os.path.abspath(os.path.join(test_dir, "..", "software", "include"))
        drv_inc  = os.path.abspath(os.path.join(test_dir, "..", "driver", "include"))
        src      = os.path.join(test_dir, "c_fixtures", "abi_check.c")
        base_tmp = common.get_build_dir("refactor", "P4", "CLEANUP", "test_common_abi")
        base_tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(base_tmp)) as tmp:
            obj = os.path.join(tmp, "abi_check.o")
            subprocess.run(
                [
                    gcc, "-std=c11", "-Wall", "-Wextra", "-Werror",
                    f"-I{sw_inc}", f"-I{drv_inc}", "-c", src, "-o", obj,
                ],
                check=True,
            )
            self.assertTrue(os.path.exists(obj))

    def test_header_include_order_io_layout_macros(self):
        """Verify LITENPU_IO_LAYOUT_* macros compile and match across include orders (M-M1)."""
        from litenpu.driver import get_driver_include_dir, get_driver_internal_include_dir

        gcc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("riscv64-unknown-elf-gcc")
        if gcc is None:
            self.skipTest("No C compiler available.")

        test_dir = os.path.dirname(os.path.abspath(__file__))
        sw_inc   = os.path.abspath(os.path.join(test_dir, "..", "software", "include"))
        drv_inc  = get_driver_include_dir()
        int_inc  = get_driver_internal_include_dir()
        base_tmp = common.get_build_dir("refactor", "P4", "CLEANUP", "test_common_abi")
        base_tmp.mkdir(parents=True, exist_ok=True)

        assert_block = (
            f'_Static_assert(LITENPU_IO_LAYOUT_RAW     == {IO_LAYOUT_RAW}u, "io layout raw");\n'
            f'_Static_assert(LITENPU_IO_LAYOUT_NCHW    == {IO_LAYOUT_NCHW}u, "io layout nchw");\n'
            f'_Static_assert(LITENPU_IO_LAYOUT_NCL     == {IO_LAYOUT_NCL}u, "io layout ncl");\n'
            '_Static_assert(LITENPU_IO_LAYOUT_NHWC    == 3u, "io layout nhwc");\n'
            '_Static_assert(LITENPU_IO_LAYOUT_LOGICAL == 4u, "io layout logical");\n'
        )
        pairs = [
            ("abi_then_pub", ("litenpu_abi.h", "litenpu.h"), [f"-I{sw_inc}", f"-I{drv_inc}"]),
            ("pub_then_abi", ("litenpu.h", "litenpu_abi.h"), [f"-I{sw_inc}", f"-I{drv_inc}"]),
            ("abi_then_hwregs", ("litenpu_abi.h", "litenpu_hw_regs.h"), [f"-I{sw_inc}", f"-I{int_inc}"]),
        ]
        with tempfile.TemporaryDirectory(dir=str(base_tmp)) as tmp:
            for tag, (hdr_a, hdr_b), inc_flags in pairs:
                src = os.path.join(tmp, f"{tag}.c")
                obj = os.path.join(tmp, f"{tag}.o")
                with open(src, "w", encoding="utf-8") as f:
                    f.write(
                        "#include <stddef.h>\n"
                        f'#include "{hdr_a}"\n'
                        f'#include "{hdr_b}"\n'
                        f"{assert_block}"
                    )
                subprocess.run(
                    [gcc, "-std=c11", "-Wall", "-Wextra", "-Werror", *inc_flags, "-c", src, "-o", obj],
                    check=True,
                )
                self.assertTrue(os.path.exists(obj))

    def test_fixed_point_requantization_matches_float_reference(self):
        rng = np.random.default_rng(123)
        n_ch = 16
        k_len = 64

        x_i8 = rng.integers(-128, 128, size=(8, k_len), dtype=np.int8)
        w_i8 = rng.integers(-127, 128, size=(n_ch, k_len), dtype=np.int8)
        b_i32 = rng.integers(-500, 500, size=(n_ch,), dtype=np.int32)

        s_x  = np.float32(0.015)
        zp_x = -40
        s_w  = rng.uniform(0.002, 0.025, size=(n_ch,)).astype(np.float32)
        s_y  = np.float32(0.045)
        zp_y = -128

        # Float QDQ reference
        x_fp = s_x * (x_i8.astype(np.float32) - zp_x)
        w_fp = s_w[:, None] * w_i8.astype(np.float32)
        b_fp = (s_x * s_w) * b_i32.astype(np.float32)
        y_fp = x_fp @ w_fp.T + b_fp
        y_ref = np.clip(np.rint(y_fp / s_y) + zp_y, -128, 127).astype(np.int8)

        # LiteNPU pure-integer hardware math (with zero-point folded into effective_bias_i32)
        acc_i32 = x_i8.astype(np.int32) @ w_i8.astype(np.int32).T
        eff_bias = b_i32 - zp_x * w_i8.astype(np.int32).sum(axis=1)
        mult_i32, rshift_u8 = quantize_multiplier((s_x * s_w) / s_y)
        y_hw = requantize_int32(acc_i32, eff_bias, mult_i32, rshift_u8, zp_out=zp_y)

        max_ulp_diff = int(np.max(np.abs(y_hw.astype(np.int32) - y_ref.astype(np.int32))))
        self.assertLessEqual(max_ulp_diff, 1)

    def test_hw_tile_desc_dataclass_replace_and_desc_meta_compat(self):
        from dataclasses import fields, is_dataclass, replace

        self.assertTrue(is_dataclass(HWTileDesc))
        self.assertEqual(len(fields(HWTileDesc)), 16)
        self.assertEqual(HWTileDesc.SIZE_BYTES, 64)
        d0 = HWTileDesc(
            flags=0x11, in_base=0x400, weight_base=0x800, epi_base=0x1000, out_base=0x2000,
            in_row_stride=16, out_row_stride=16, k_len=16, quant_cfg=0x100,
            addr_space_cfg=pack_addr_space_cfg(in_space=3, weight_space=1, epi_space=5, out_space=7),
        )
        raw0 = d0.pack()
        self.assertEqual(len(raw0), 64)
        self.assertEqual(int.from_bytes(raw0[0:4], "little"), d0.flags)
        self.assertEqual(int.from_bytes(raw0[12:16], "little"), d0.epi_base)
        self.assertEqual(int.from_bytes(raw0[60:64], "little"), d0.addr_space_cfg)
        with self.assertRaises(ValueError):
            HWTileDesc.unpack(raw0[:63])
        d1 = replace(d0, quant_cfg=0x200, out_base=0x2400)
        self.assertEqual(d1.quant_cfg, 0x200)
        self.assertEqual(d1.out_base, 0x2400)
        self.assertEqual(d1.addr_space_cfg, d0.addr_space_cfg)
        self.assertEqual(d1.desc_meta, d0.addr_space_cfg)
        self.assertEqual(HWTileDesc.unpack(d1.pack()), d1)
        d2 = HWTileDesc(flags=0x22, desc_meta=0xABCD)
        self.assertEqual(d2.addr_space_cfg, 0xABCD)

        set_base = HWTileDesc.make_set_base(AddrSpaceID.INPUT, 0x00000001_00002000, irq_fence=True)
        self.assertEqual((set_base.in_base, set_base.weight_base), (0x00002000, 0x1))
        self.assertEqual(
            set_base.addr_space_cfg,
            pack_addr_space_cfg(
                irq_fence=True,
                op_space_id=int(AddrSpaceID.INPUT),
                desc_opcode=int(DescOpcode.OP_SET_BASE),
            ),
        )
        nop_fence = HWTileDesc.make_nop_fence(irq_fence=False)
        self.assertEqual(
            nop_fence.addr_space_cfg,
            pack_addr_space_cfg(
                irq_fence=False,
                desc_opcode=int(DescOpcode.OP_NOP_FENCE),
            ),
        )
        self.assertEqual(HWTileDesc.unpack(set_base.pack()), set_base)

    # P8.S2 generated interface tests -----------------------------------------------------------------

    def test_p8s2_op_type_contract_interface_matches_generated_exports(self):
        from litenpu.compiler import _plan_contract_gen as plan_gen

        test_dir = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(test_dir, "..", "spec", "plan_contract.json"),
                  encoding="utf-8") as fh:
            spec = json.load(fh)
        spec_op_type = list(spec["enums"]["op_type"].items())
        self.assertEqual(spec_op_type, list(_P8S2_OP_TYPE_CANONICAL))
        self.assertEqual(len(spec_op_type), 32)
        self.assertEqual(len({code for _, code in spec_op_type}), 32)
        self.assertEqual(spec["enum_aliases"], {"op_type": dict(_P8S2_OP_TYPE_ALIASES)})

        # 33 OpType.__members__ / 32 unique codes, canonical order, alias identity.
        members = list(OpType.__members__.items())
        self.assertEqual(len(members), 33)
        self.assertEqual(members, list(_P8S2_OP_TYPE_MEMBERS))
        self.assertEqual(len(list(OpType)), 32)
        self.assertEqual(len({int(m.value) for m in OpType}), 32)
        self.assertIs(OpType.SOFTMAX, OpType.SOFTMAX_FP32)
        self.assertIs(OpType["SOFTMAX"], OpType["SOFTMAX_FP32"])
        self.assertEqual(int(OpType.SOFTMAX), 0x18)
        self.assertEqual([m.name for m in OpType],
                         [name for name, _ in _P8S2_OP_TYPE_CANONICAL])

        # Generated Python exports: 32 canonical constants + SOFTMAX alias + tables.
        self.assertEqual(list(plan_gen.LP_OP_TYPE_CODES.items()), list(_P8S2_OP_TYPE_CANONICAL))
        self.assertEqual(plan_gen.LP_OP_TYPE_ALIASES, dict(_P8S2_OP_TYPE_ALIASES))
        self.assertEqual(list(plan_gen.LP_OP_TYPE_MEMBERS.items()), list(_P8S2_OP_TYPE_MEMBERS))
        for name, code in _P8S2_OP_TYPE_CANONICAL:
            self.assertEqual(getattr(plan_gen, f"LP_OP_TYPE_{name}"), code, name)
        self.assertEqual(plan_gen.LP_OP_TYPE_SOFTMAX, plan_gen.LP_OP_TYPE_SOFTMAX_FP32)
        self.assertEqual(plan_gen.LP_OP_TYPE_SOFTMAX, 0x18)
        op_attrs = {
            name for name in dir(plan_gen)
            if name.startswith("LP_OP_TYPE_")
            and name not in {"LP_OP_TYPE_CODES", "LP_OP_TYPE_ALIASES", "LP_OP_TYPE_MEMBERS"}
        }
        self.assertEqual(
            op_attrs,
            {f"LP_OP_TYPE_{name}" for name, _ in _P8S2_OP_TYPE_CANONICAL}
            | {"LP_OP_TYPE_SOFTMAX"},
        )

        # C header exact numeric macro set/values (no extra/missing OpType macros).
        with open(
            os.path.join(test_dir, "..", "driver", "include", "internal",
                         "litenpu_plan_contract_gen.h"),
            encoding="utf-8",
        ) as fh:
            gen_header = fh.read()
        c_ops: dict[str, str] = {}
        for line in gen_header.splitlines():
            parts = line.strip().split()
            if len(parts) == 3 and parts[0] == "#define" and parts[1].startswith("LP_OP_TYPE_"):
                self.assertNotIn(parts[1], c_ops, f"duplicate {parts[1]}")
                c_ops[parts[1]] = parts[2]
        expected_c_ops = {
            f"LP_OP_TYPE_{name}": str(code) + "u"
            for name, code in _P8S2_OP_TYPE_CANONICAL
        }
        expected_c_ops["LP_OP_TYPE_SOFTMAX"] = "LP_OP_TYPE_SOFTMAX_FP32"
        self.assertEqual(c_ops, expected_c_ops)

    def test_p8s2_generated_plan_contract_c99_static_assert_probe(self):
        """Strict freestanding C99 probe for generated macros + consumer header parity."""
        from litenpu.compiler import _plan_contract_gen as plan_gen

        gcc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("riscv64-unknown-elf-gcc")
        if gcc is None:
            self.skipTest("No C compiler available.")
        test_dir = os.path.dirname(os.path.abspath(__file__))
        repo_root = os.path.abspath(os.path.join(test_dir, ".."))
        int_inc = os.path.join(repo_root, "driver", "include", "internal")
        base_tmp = common.get_build_dir("refactor", "P8", "S2", "partC", "test_common_abi")
        base_tmp.mkdir(parents=True, exist_ok=True)
        lines = [
            "#include <stddef.h>",
            '#include "litenpu_plan_contract_gen.h"',
            '#include "litenpu_hw_regs.h"',
            '#include "litenpu_cpu_step.h"',
            '#include "litenpu_plan_decode.h"',
            "#define LP_P8S2_SA(cond, name) typedef char lp_p8s2_sa_##name[(cond) ? 1 : -1]",
        ]

        def sa(expr: str, name: str) -> None:
            lines.append(f"LP_P8S2_SA({expr}, {name});")

        for idx, (name, code) in enumerate(_P8S2_OP_TYPE_CANONICAL):
            sa(f"LP_OP_TYPE_{name} == {code}u", f"op_{idx}")
            sa(f"LITENPU_OP_{name} == {code}u", f"c_op_{idx}")
            self.assertEqual(getattr(plan_gen, f"LP_OP_TYPE_{name}"), code)
        sa("LP_OP_TYPE_SOFTMAX == LP_OP_TYPE_SOFTMAX_FP32", "op_alias_same")
        sa("LP_OP_TYPE_SOFTMAX == 0x18u", "op_alias_val")
        sa("LITENPU_OP_SOFTMAX == LITENPU_OP_SOFTMAX_FP32", "c_op_alias_same")
        sa("LITENPU_OP_SOFTMAX == 0x18u", "c_op_alias_val")
        # Descriptor-opcode aliases remain available and distinct from topological OpTypes.
        sa("LITENPU_OP_SET_BASE == (uint8_t)LITENPU_DESC_OP_SET_BASE", "desc_set_base")
        sa("LITENPU_OP_NOP_FENCE == (uint8_t)LITENPU_DESC_OP_NOP_FENCE", "desc_nop_fence")

        for idx, (name, val) in enumerate(_P8S2_ACT_TYPES.items()):
            sa(f"LP_ACT_TYPE_{name} == {val}u", f"act_{idx}")
            sa(f"LITENPU_ACT_{name} == {val}u", f"c_act_{idx}")
        for idx, (name, val) in enumerate(_P8S2_LAYER_FLAGS.items()):
            sa(f"LP_LAYER_FLAG_{name} == {val}u", f"lf_{idx}")
        # Consumer layer-flag tokens preserved by cpu_step.h (legacy HW_ACCEL token + existing set).
        for name in (
            "PER_CHANNEL_REQ", "IM2COL_NEEDED", "IN_PLACE_ALIAS", "FUSED_LUT",
            "BROADCAST_IN2", "ASYM_WEIGHT_ZP", "GROUP_QUANT", "TRANSPOSE_B",
            "SPATIAL_IM2COL", "TILE_BLOCKED_IN", "TILE_BLOCKED_OUT",
        ):
            sa(f"LITENPU_LAYER_FLAG_{name} == {_P8S2_LAYER_FLAGS[name]}u", f"c_lf_{name}")
        sa("LITENPU_LAYER_FLAG_HW_ACCEL == 1u", "c_lf_hw_accel")
        for idx, (name, val) in enumerate(_P8S2_SUBFLAGS.items()):
            sa(f"LP_SUBFLAG_{name} == {val}u", f"sub_{idx}")
        for idx, (name, val) in enumerate(_P8S2_SUBFLAGS.items()):
            if name == "STRIDED_IN2":
                lines.append(
                    f"#ifdef LITENPU_SUBFLAG_{name}\n"
                    f"LP_P8S2_SA(LITENPU_SUBFLAG_{name} == {val}u, c_sub_strided_in2);\n"
                    "#endif"
                )
            else:
                sa(f"LITENPU_SUBFLAG_{name} == {val}u", f"c_sub_{idx}")
        for idx, (name, val) in enumerate(_P8S2_SPATIAL_AUX.items()):
            sa(f"LP_SPATIAL_AUX_{name} == {val}u", f"saux_{idx}")
            sa(f"LITENPU_SPATIAL_AUX_{name} == {val}u", f"c_saux_{idx}")
        sa("LP_NORM_AUX_CAUSAL_ROW_INC == 1u", "norm_aux")
        sa("LITENPU_NORM_AUX_CAUSAL_ROW_INC == 1u", "c_norm_aux")
        for idx, (name, val) in enumerate(_P8S2_LAYER_SPACE.items()):
            sa(f"LP_LAYER_SPACE_{name} == {val}u", f"lsp_{idx}")
            sa(f"LITENPU_LAYER_SPACE_{name} == {val}u", f"c_lsp_{idx}")
        for idx, (name, val) in enumerate(_P8S2_TRANSPOSE_SUBOP.items()):
            sa(f"LP_TRANSPOSE_SUBOP_{name} == {val}u", f"tsp_{idx}")
            sa(f"LITENPU_TRANSPOSE_SUBOP_{name} == {val}u", f"c_tsp_{idx}")
        for idx, (name, val) in enumerate(_P8S2_REDUCE_MODES.items()):
            sa(f"LP_REDUCE_MODE_{name} == {val}u", f"red_{idx}")
            sa(f"LITENPU_REDUCE_MODE_{name} == {val}u", f"c_red_{idx}")
        sa("LP_RESIZE_MODE_BILINEAR == 1u", "rs_mode")
        sa("LITENPU_RESIZE_MODE_BILINEAR == 1u", "c_rs_mode")
        for idx, (name, val) in enumerate(_P8S2_RESIZE_COORDS.items()):
            sa(f"LP_RESIZE_COORD_{name} == {val}u", f"rs_c_{idx}")
            sa(f"LITENPU_RESIZE_COORD_{name} == {val}u", f"c_rs_c_{idx}")
        for idx, (name, val) in enumerate(_P8S2_PAD_MODES.items()):
            sa(f"LP_PAD_MODE_{name} == {val}u", f"pad_{idx}")
            sa(f"LITENPU_PAD_MODE_{name} == {val}u", f"c_pad_{idx}")
        for idx, (name, val) in enumerate(_P8S2_D2S_FLAGS.items()):
            sa(f"LP_D2S_FLAG_{name} == {val}u", f"d2s_{idx}")
            sa(f"LITENPU_D2S_FLAG_{name} == {val}u", f"c_d2s_{idx}")
        sa("LP_R0_PAD64_IN2 == 1u", "r0_pad64")
        sa("LP_SOFTMAX_R0_CAUSAL_MASK == 1u", "sm_r0")
        sa("LITENPU_SOFTMAX_R0_CAUSAL_MASK == 1u", "c_sm_r0")
        for idx, (name, val) in enumerate(_P8S2_GATHER_R0.items()):
            sa(f"LP_GATHER_R0_{name} == {val}u", f"g_r0_{idx}")
            sa(f"LITENPU_GATHER_R0_{name} == {val}u", f"c_g_r0_{idx}")
        for idx, (name, val) in enumerate(_P8S2_IO_DIR.items()):
            sa(f"LP_IO_DIR_{name} == {val}u", f"iod_{idx}")
            sa(f"LITENPU_IO_DIR_{name} == {val}u", f"c_iod_{idx}")
        for idx, (name, val) in enumerate(_P8S2_IO_LAYOUT.items()):
            sa(f"LP_IO_LAYOUT_{name} == {val}u", f"iol_{idx}")
            sa(f"LITENPU_IO_LAYOUT_{name} == {val}u", f"c_iol_{idx}")
        for idx, (name, val) in enumerate(_P8S2_IO_PREPACK.items()):
            sa(f"LP_IO_PREPACK_{name} == {val}u", f"iop_{idx}")

        # Generated wire scalar/flag macros + consumer C aliases.
        for idx, (name, val) in enumerate(_P8S2_WIRE_SCALARS.items()):
            sa(f"{name} == {val}u", f"wire_{idx}")
        for idx, (name, val) in enumerate((
            ("LP_DEC_CONSTANTS_MAGIC", _P8S2_WIRE_SCALARS["LP_CONSTANTS_MAGIC"]),
            ("LP_DEC_CONSTANTS_VERSION", 2),
            ("LP_DEC_CONSTANTS_HEADER_BYTES", 64),
            ("LP_DEC_CONSTANTS_ALIGNMENT", 64),
            ("LP_DEC_OP_RECORD_MAGIC", _P8S2_WIRE_SCALARS["LP_OP_RECORD_MAGIC"]),
            ("LP_DEC_OP_RECORD_VERSION", 1),
            ("LP_DEC_OP_RECORD_BYTES", 128),
            ("LP_DEC_OP_RECORD_USED_BYTES", 84),
            ("LP_DEC_OP_RECORD_TAIL_BYTES", 44),
            ("LP_DEC_OP_RECORD_SLOT_NONE", 65535),
            ("LP_DEC_OP_RECORD_SLOT_MAX", 6),
            ("LP_DEC_GEMM_PARAMS_VERSION", 1),
            ("LP_DEC_GEMM_PARAMS_BYTES", 128),
            ("LP_DEC_EPILOGUE_RECORD_BYTES", 12),
            ("LP_DEC_GEMM_FLAG_PER_CHANNEL", 1),
            ("LP_DEC_GEMM_FLAG_CANONICAL_ROW_MAJOR", 2),
            ("LP_DEC_GEMM_FLAG_ASYM_WEIGHT_ZP", 4),
            ("LP_DEC_GEMM_FLAG_TAIL_FROZEN", 8),
            ("LP_DEC_GEMM_FLAG_ALL_MASK", 15),
            ("LP_DEC_PAYLOAD_OP_KIND_GEMM", 1),
            ("LP_DEC_PAYLOAD_FLAG_PER_CHANNEL", 1),
            ("LP_DEC_PAYLOAD_FLAG_CANONICAL_WEIGHTS", 2),
            ("LP_DEC_PAYLOAD_ACT_TYPE_SHIFT", 8),
            ("LP_DEC_PAYLOAD_ACT_TYPE_MASK", 255),
            ("LP_DEC_PAYLOAD_FLAG_ALL_MASK", 65283),
        )):
            sa(f"{name} == {val}u", f"cdec_{idx}")
        # All generated per-record offset macros and Python-visible field tables.
        for idx, (field, val) in enumerate(_P8S2_CONSTANTS_HEADER_OFFSETS.items()):
            sa(f"LP_CONSTANTS_HEADER_OFFSET_{field.upper()} == {val}u", f"coff_{idx}")
        for idx, (field, val) in enumerate(_P8S2_OP_RECORD_OFFSETS.items()):
            sa(f"LP_OP_RECORD_OFFSET_{field.upper()} == {val}u", f"ooff_{idx}")
        for idx, (field, val) in enumerate(_P8S2_V6_IO_RECORD_OFFSETS.items()):
            sa(f"LP_V6_IO_RECORD_OFFSET_{field.upper()} == {val}u", f"iooff_{idx}")
        for idx, (field, val) in enumerate(_P8S2_GEMM_PARAMS_OFFSETS.items()):
            sa(f"LP_GEMM_PARAMS_OFFSET_{field.upper()} == {val}u", f"goff_{idx}")
        for idx, (field, val) in enumerate(_P8S2_EPILOGUE_OFFSETS.items()):
            sa(f"LP_EPILOGUE_RECORD_OFFSET_{field.upper()} == {val}u", f"eoff_{idx}")

        # Python generated tuple/format parity (so C macro tables match Python metadata).
        self.assertEqual(getattr(plan_gen, "LP_CONSTANTS_HEADER_FIELDS"), _P8S2_CONSTANTS_HEADER_FIELDS)
        self.assertEqual(getattr(plan_gen, "LP_CONSTANTS_HEADER_OFFSETS"), _P8S2_CONSTANTS_HEADER_OFFSETS)
        self.assertEqual(getattr(plan_gen, "LP_OP_RECORD_FIELDS"), _P8S2_OP_RECORD_FIELDS)
        self.assertEqual(getattr(plan_gen, "LP_OP_RECORD_OFFSETS"), _P8S2_OP_RECORD_OFFSETS)
        self.assertEqual(getattr(plan_gen, "LP_V6_IO_RECORD_FIELDS"), _P8S2_V6_IO_RECORD_FIELDS)
        self.assertEqual(getattr(plan_gen, "LP_V6_IO_RECORD_OFFSETS"), _P8S2_V6_IO_RECORD_OFFSETS)
        self.assertEqual(getattr(plan_gen, "LP_GEMM_PARAMS_FIELDS"), _P8S2_GEMM_PARAMS_FIELDS)
        self.assertEqual(getattr(plan_gen, "LP_GEMM_PARAMS_OFFSETS"), _P8S2_GEMM_PARAMS_OFFSETS)
        self.assertEqual(getattr(plan_gen, "LP_EPILOGUE_RECORD_FIELDS"), _P8S2_EPILOGUE_FIELDS)
        self.assertEqual(getattr(plan_gen, "LP_EPILOGUE_RECORD_OFFSETS"), _P8S2_EPILOGUE_OFFSETS)
        for name, fmt in _P8S2_WIRE_FORMATS.items():
            self.assertEqual(getattr(plan_gen, name), fmt, name)

        lines.append("int litenpu_p8s2_c99_probe(void) { return 0; }")
        src_text = "\n".join(lines) + "\n"
        with tempfile.TemporaryDirectory(dir=str(base_tmp)) as tmp:
            src = os.path.join(tmp, "p8s2_c99_probe.c")
            obj = os.path.join(tmp, "p8s2_c99_probe.o")
            with open(src, "w", encoding="utf-8") as fh:
                fh.write(src_text)
            proc = subprocess.run(
                [
                    gcc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
                    "-ffreestanding", f"-I{int_inc}", "-c", src, "-o", obj,
                ],
                capture_output=True, text=True, timeout=60, check=False,
            )
            self.assertEqual(proc.returncode, 0,
                             f"strict C99 plan-contract probe failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertTrue(os.path.exists(obj))


if __name__ == "__main__":
    unittest.main()
