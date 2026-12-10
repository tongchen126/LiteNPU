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
    LITENPU_ABI_VERSION,
    LITENPU_JOB_ABI_VERSION,
    LITENPU_JOB_MAGIC,
    LITENPU_PKG_MAGIC,
    ActType,
    DType,
    HardwareConfig,
    JobDesc,
    JobFlags,
    JobState,
    JobTableHeader,
    LayerDesc,
    LayerFlags,
    OpType,
    PackageHeader,
    compute_crc32,
    get_build_dir,
    pack_job_table,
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
        self.assertEqual(unpacked.abi_version, LITENPU_ABI_VERSION)
        self.assertEqual(unpacked, hdr)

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
