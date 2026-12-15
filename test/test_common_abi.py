#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

import os
import shutil
import tempfile
import unittest
import subprocess

import numpy as np

from litenpu.common import (
    IO_LAYOUT_NCL,
    IO_LAYOUT_NCHW,
    IO_LAYOUT_RAW,
    IO_PREPACK_CH_PAD_NHWC,
    IO_PREPACK_NONE,
    LITENPU_ABI_VERSION,
    LITENPU_HW_ABI_VERSION,
    LITENPU_JOB_ABI_VERSION,
    LITENPU_JOB_MAGIC,
    LITENPU_PKG_ABI_VERSION,
    LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED,
    LITENPU_PKG_MAGIC,
    PKG_FLAGS_SIMD_K_SHIFT,
    ActType,
    DType,
    HardwareConfig,
    HWFeature,
    JobDesc,
    JobFlags,
    JobState,
    JobTableHeader,
    LayerDesc,
    LayerFlags,
    OpType,
    PackageHeader,
    PackageIOBinding,
    compute_crc32,
    get_build_dir,
    pack_job_table,
    pack_package_flags,
    pack_package_io_bindings,
    prepack_io_bytes,
    io_binding_logical_channels,
    io_binding_logical_rows,
    io_binding_requires_prepack,
    io_binding_storage_bytes,
    package_expected_bytes,
    package_trailer_layout,
    package_trailer_offset,
    quantize_multiplier,
    requantize_int32,
    unpack_job_table,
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

    def test_package_and_layer_binary_roundtrip(self):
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
        layer_bytes = layer.pack()
        self.assertEqual(len(layer_bytes), 64)
        self.assertEqual(LayerDesc.unpack(layer_bytes), layer)

        hdr = PackageHeader(
            num_layers      = 1,
            arena_bytes     = 16384,
            input_zp        = -128,
            output_zp       = -128,
            weights_offset  = 128,
            weights_bytes   = 256,
            epilogue_offset = 384,
            epilogue_bytes  = 192,
            payload_crc32   = compute_crc32(layer_bytes),
        )
        hdr_bytes = hdr.pack()
        self.assertEqual(len(hdr_bytes), 64)
        self.assertEqual(hdr.layers_offset, 64)
        unpacked = PackageHeader.unpack(hdr_bytes)
        self.assertEqual(unpacked.magic, LITENPU_PKG_MAGIC)
        self.assertEqual(unpacked.abi_version, LITENPU_PKG_ABI_VERSION)
        self.assertEqual(unpacked, hdr)

    def test_pkg_abi_is_decoupled_from_hw_abi(self):
        self.assertEqual(LITENPU_HW_ABI_VERSION, 3)
        self.assertEqual(LITENPU_ABI_VERSION, LITENPU_HW_ABI_VERSION)  # legacy alias for CSR / hw-caps checks
        self.assertEqual(LITENPU_PKG_ABI_VERSION, 5)
        self.assertEqual(LITENPU_PKG_ABI_VERSION_MIN_SUPPORTED, 4)
        self.assertEqual(PackageHeader().abi_version, LITENPU_PKG_ABI_VERSION)
        self.assertEqual(HardwareConfig().abi_version, LITENPU_HW_ABI_VERSION)
        # Previous package ABI v4 remains accepted for old-package fallback.
        legacy_v4 = bytearray(PackageHeader().pack())
        legacy_v4[4:8] = (4).to_bytes(4, "little")
        self.assertEqual(PackageHeader.unpack(bytes(legacy_v4)).abi_version, 4)
        legacy_v3 = bytearray(PackageHeader().pack())
        legacy_v3[4:8] = (3).to_bytes(4, "little")
        with self.assertRaises(ValueError):
            PackageHeader.unpack(bytes(legacy_v3))

    def test_package_header_field_offsets_and_flags_helpers(self):
        raw = PackageHeader(tile_m=16, tile_n=32, tile_k=64, reserved_u8=5).pack()
        self.assertEqual(len(raw), 64)
        self.assertEqual((raw[36], raw[37], raw[38], raw[39]), (16, 32, 64, 5))  # reserved_u8 @ offset 39
        # reserved_u8 is unsigned (>=128 must round-trip so the loader can reject it).
        raw128 = PackageHeader(reserved_u8=128).pack()
        self.assertEqual(raw128[39], 128)
        self.assertEqual(PackageHeader.unpack(raw128).reserved_u8, 128)

        flags = pack_package_flags(int(HWFeature.FULL), 8, 96)
        self.assertEqual(flags, 0x0F | (8 << 8) | (96 << 16))
        hdr = PackageHeader(flags=flags)
        self.assertEqual(hdr.required_features, HWFeature.FULL)
        self.assertEqual(hdr.simd_k, 8)
        self.assertEqual(hdr.required_onchip_kb, 96)
        self.assertEqual(PKG_FLAGS_SIMD_K_SHIFT, 8)
        self.assertEqual(PackageHeader(flags=int(HWFeature.CNN)).simd_k, 0)  # wildcard
        with self.assertRaises(ValueError):
            pack_package_flags(0x100, 8, 0)
        with self.assertRaises(ValueError):
            pack_package_flags(0, 128, 0)

    def test_canonical_trailer_helper(self):
        # 2 layers -> layers_end=192; weights end 448, epilogue end 640 -> aligned 640; 3 io bindings.
        hdr = PackageHeader(
            num_layers=2, weights_offset=192, weights_bytes=256,
            epilogue_offset=448, epilogue_bytes=192, reserved_u8=3,
        )
        self.assertEqual(package_trailer_layout(hdr), (640, 3, 640 + 3 * 64))
        self.assertEqual(package_trailer_offset(hdr), 640)
        self.assertEqual(package_expected_bytes(hdr), 832)
        # Empty blobs: trailer follows the layer table.
        h0 = PackageHeader(num_layers=3)
        self.assertEqual(package_trailer_layout(h0), (256, 0, 256))
        # Unaligned epilogue end is rounded up to 64B.
        h1 = PackageHeader(num_layers=1, weights_offset=128, weights_bytes=10,
                           epilogue_offset=192, epilogue_bytes=12, reserved_u8=1)
        self.assertEqual(package_trailer_layout(h1), (256, 1, 320))
        # Blob placed before the layer table end is rejected; >127 bindings rejected.
        with self.assertRaises(ValueError):
            package_trailer_layout(PackageHeader(num_layers=2, weights_offset=64, weights_bytes=64))
        with self.assertRaises(ValueError):
            package_trailer_layout(PackageHeader(num_layers=1, epilogue_offset=0, epilogue_bytes=64))
        with self.assertRaises(ValueError):
            package_trailer_layout(PackageHeader(reserved_u8=128))
        # unpack_package_io_bindings follows the same rule and detects truncation.
        bindings = [
            PackageIOBinding(direction=0, name="a", byte_size=16),
            PackageIOBinding(direction=1, name="b", byte_size=16),
        ]
        h2 = PackageHeader(num_layers=1, weights_offset=128, weights_bytes=0,
                           epilogue_offset=128, epilogue_bytes=64, reserved_u8=2)
        blob = bytes(64) + bytes(64) + bytes(64) + bytes(64) + pack_package_io_bindings(bindings)
        # layers_end=128, epilogue end=192 -> trailer_off=192
        self.assertEqual(package_trailer_offset(h2), 192)
        from litenpu.common import unpack_package_io_bindings
        got = unpack_package_io_bindings(blob[:192] + pack_package_io_bindings(bindings), h2)
        self.assertEqual([b.name for b in got], ["a", "b"])
        with self.assertRaises(ValueError):
            unpack_package_io_bindings(blob[:192 + 64], h2)

    def test_io_binding_prepack_contract_roundtrip_and_legacy_decode(self):
        b = PackageIOBinding(
            direction=0, dtype=int(DType.INT8), zp=-4, ndim=4,
            arena_offset=0, byte_size=12, row_stride_bytes=4, scale=0.25,
            shape0=1, shape1=3, shape2=2, shape3=2, name="x", layout=IO_LAYOUT_NCHW,
            prepack_kind=IO_PREPACK_CH_PAD_NHWC, prepack_pad_value=252, prepack_flags=0,
        )
        raw = b.pack()
        self.assertEqual(len(raw), 64)
        self.assertEqual((raw[60], raw[61], raw[62], raw[63]), (IO_LAYOUT_NCHW, IO_PREPACK_CH_PAD_NHWC, 252, 0))
        got = PackageIOBinding.unpack(raw)
        self.assertEqual(got, b)
        self.assertTrue(io_binding_requires_prepack(got))
        self.assertEqual(io_binding_logical_channels(got), 3)
        self.assertEqual(io_binding_logical_rows(got), 4)
        self.assertEqual(io_binding_storage_bytes(got), 16)
        logical = bytes([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        prepped = prepack_io_bytes(got, logical)
        self.assertEqual(prepped, bytes([
            1, 2, 3, 252,
            4, 5, 6, 252,
            7, 8, 9, 252,
            10, 11, 12, 252,
        ]))
        # Legacy ABI v4 binding record (reserved[1..3] zero) decodes as no-prepack.
        legacy_raw = bytearray(raw)
        legacy_raw[61:64] = b"\x00\x00\x00"
        legacy = PackageIOBinding.unpack(bytes(legacy_raw))
        self.assertEqual(legacy.layout, IO_LAYOUT_NCHW)
        self.assertEqual(legacy.prepack_kind, IO_PREPACK_NONE)
        self.assertFalse(io_binding_requires_prepack(legacy))
        self.assertEqual(io_binding_storage_bytes(legacy), 12)
        self.assertEqual(prepack_io_bytes(legacy, logical), logical)

    def test_trailer_rule_agrees_between_common_packer_and_emulator(self):
        from types import SimpleNamespace

        from litenpu.common import unpack_package_io_bindings
        from litenpu.compiler.emulator import GoldenTileEmulator
        from litenpu.compiler.packer import parse_package, serialize_package

        hw = HardwareConfig()
        bindings = [
            PackageIOBinding(direction=0, name="a", byte_size=16, arena_offset=0),
            PackageIOBinding(direction=0, name="b", byte_size=16, arena_offset=64),
            PackageIOBinding(direction=1, name="c", byte_size=16, arena_offset=128),
        ]
        lowered = SimpleNamespace(
            hw_config=hw,
            layer_descs=[LayerDesc(op_type=int(OpType.NOP), flags=0)],
            weights_blob=b"\x01" * 70, epilogue_blob=b"\x02" * 30,        # unaligned on purpose
            input_names=["a", "b"], output_names=["c"], io_bindings=bindings,
            required_features=HWFeature.CNN, required_onchip_kb=0, arena_bytes=256,
            input_offset=0, input_bytes=16, output_offset=128, output_bytes=16,
            input_dtype=DType.INT8, output_dtype=DType.INT8, input_zp=0, output_zp=0,
        )
        hdr, pkg = serialize_package(lowered)
        self.assertEqual(hdr.abi_version, LITENPU_PKG_ABI_VERSION)
        self.assertEqual(hdr.simd_k, hw.simd_k)
        self.assertEqual(hdr.required_features, HWFeature.CNN)
        trailer_off, io_cnt, expected = package_trailer_layout(hdr)
        self.assertEqual(io_cnt, 3)
        self.assertEqual(expected, len(pkg))                       # packer output == canonical rule
        self.assertEqual(trailer_off, len(pkg) - 3 * 64)
        self.assertEqual(compute_crc32(pkg[64:expected]), hdr.payload_crc32)
        _hdr2, _layers, _w, _e = parse_package(pkg)                # packer parser accepts it
        self.assertEqual(
            [b.name for b in unpack_package_io_bindings(pkg, hdr)], ["a", "b", "c"]
        )
        emu = GoldenTileEmulator(pkg)
        self.assertEqual([b.name for b in emu.io_bindings], ["a", "b", "c"])  # emulator agrees
        self.assertEqual(emu.simd_k, hw.simd_k)                    # taken from the header, not guessed
        # Trailing garbage beyond the canonical length is not covered by the CRC and does not break parsing.
        GoldenTileEmulator(pkg + b"\x00" * 64)
        # Truncated trailer is rejected by the packer-side parser.
        with self.assertRaises(ValueError):
            parse_package(pkg[:-64])
        # simd_k handling in the emulator: mismatch raises, wildcard falls back to hw_config.
        with self.assertRaises(ValueError):
            GoldenTileEmulator(pkg, hw_config=HardwareConfig(simd_k=4))
        self.assertEqual(GoldenTileEmulator(pkg, hw_config=hw).simd_k, hw.simd_k)
        wild_hdr = PackageHeader.unpack(pkg[:64])
        wild_hdr.flags &= ~(0xFF << PKG_FLAGS_SIMD_K_SHIFT)
        wild_pkg = wild_hdr.pack() + pkg[64:]
        self.assertEqual(GoldenTileEmulator(wild_pkg).simd_k, 8)
        self.assertEqual(GoldenTileEmulator(wild_pkg, hw_config=HardwareConfig(simd_k=4)).simd_k, 4)

    def test_job_flag_multi_io(self):
        self.assertEqual(int(JobFlags.MULTI_IO), 4)

    def test_job_table_and_desc_binary_roundtrip(self):
        j0 = JobDesc(
            job_id          = 101,
            state           = int(JobState.PENDING),
            priority        = 7,
            flags           = int(JobFlags.AUTO_FREE),
            submit_seq      = 0,
            pkg_addr        = 0x40100000,
            pkg_bytes       = 8192,
            input_addr      = 0x40200000,
            output_addr     = 0x40201000,
            arena_addr      = 0x40080000,
            arena_bytes     = 65536,
            max_k_chunk     = 32,
            result_rc       = 0,
            cpu_cycles      = 12345,
            hw_cycles       = 9876543210,
            hw_stall_cycles = 4321,
        )
        raw_j0 = j0.pack()
        self.assertEqual(len(raw_j0), 64)
        self.assertEqual(JobDesc.unpack(raw_j0), j0)

        thdr = JobTableHeader(
            capacity            = 8,
            boot_pending        = 1,
            default_arena_addr  = 0x40080000,
            default_arena_bytes = 0x00080000,
            active_slot         = -1,
            active_job_id       = -1,
            next_seq            = 1,
            completed_jobs      = 3,
            failed_jobs         = 0,
            cancelled_jobs      = 1,
        )
        raw_hdr = thdr.pack()
        self.assertEqual(len(raw_hdr), 64)
        unpacked_hdr = JobTableHeader.unpack(raw_hdr)
        self.assertEqual(unpacked_hdr.magic, LITENPU_JOB_MAGIC)
        self.assertEqual(unpacked_hdr.abi_version, LITENPU_JOB_ABI_VERSION)
        self.assertEqual(unpacked_hdr, thdr)

        tbl_blob = pack_job_table(thdr, [j0], capacity=8)
        self.assertEqual(len(tbl_blob), (1 + 8) * 64)
        got_hdr, got_slots = unpack_job_table(tbl_blob)
        self.assertEqual(got_hdr, thdr)
        self.assertEqual(len(got_slots), 8)
        self.assertEqual(got_slots[0], j0)
        self.assertEqual(got_slots[1].state, int(JobState.FREE))

    def test_c_header_abi_matches_python_structs(self):
        gcc = os.environ.get("CC") or shutil.which("riscv64-unknown-elf-gcc") or shutil.which("gcc")
        if gcc is None:
            self.skipTest("No C compiler available.")

        test_dir = os.path.dirname(os.path.abspath(__file__))
        inc_dir  = os.path.abspath(os.path.join(test_dir, "..", "software", "include"))
        src      = os.path.join(test_dir, "c_fixtures", "abi_check.c")
        base_tmp = get_build_dir("test_tmp")
        base_tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(base_tmp)) as tmp:
            obj = os.path.join(tmp, "abi_check.o")
            subprocess.run([gcc, "-std=c11", "-Wall", "-Werror", f"-I{inc_dir}", "-c", src, "-o", obj], check=True)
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
        base_tmp = get_build_dir("test_tmp")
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
        from litenpu.common import HWTileDesc, pack_addr_space_cfg

        self.assertTrue(is_dataclass(HWTileDesc))
        self.assertEqual(len(fields(HWTileDesc)), 16)
        d0 = HWTileDesc(
            flags=0x11, in_base=0x400, weight_base=0x800, epi_base=0x1000, out_base=0x2000,
            in_row_stride=16, out_row_stride=16, k_len=16, quant_cfg=0x100,
            addr_space_cfg=pack_addr_space_cfg(in_space=3, weight_space=1, epi_space=5, out_space=7),
        )
        d1 = replace(d0, quant_cfg=0x200, out_base=0x2400)
        self.assertEqual(d1.quant_cfg, 0x200)
        self.assertEqual(d1.out_base, 0x2400)
        self.assertEqual(d1.addr_space_cfg, d0.addr_space_cfg)
        self.assertEqual(d1.desc_meta, d0.addr_space_cfg)
        self.assertEqual(HWTileDesc.unpack(d1.pack()), d1)
        d2 = HWTileDesc(flags=0x22, desc_meta=0xABCD)
        self.assertEqual(d2.addr_space_cfg, 0xABCD)


if __name__ == "__main__":
    unittest.main()
