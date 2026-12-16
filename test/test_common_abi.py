#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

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


if __name__ == "__main__":
    unittest.main()
