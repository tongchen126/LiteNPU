#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

import os
import shutil
import tempfile
import unittest
import subprocess

import numpy as np

from litexnn.common import (
    LITEXNN_ABI_VERSION,
    LITEXNN_PKG_MAGIC,
    ActType,
    DType,
    HardwareConfig,
    LayerDesc,
    LayerFlags,
    OpType,
    PackageHeader,
    compute_crc32,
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
        self.assertEqual(unpacked.magic, LITEXNN_PKG_MAGIC)
        self.assertEqual(unpacked.abi_version, LITEXNN_ABI_VERSION)
        self.assertEqual(unpacked, hdr)

    def test_c_header_abi_matches_python_structs(self):
        gcc = shutil.which("riscv64-unknown-elf-gcc") or shutil.which("gcc")
        if gcc is None:
            self.skipTest("No C compiler available.")

        inc_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "software", "include")
        )
        os.makedirs("/tmp/opencode", exist_ok=True)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            src = os.path.join(tmp, "abi_check.c")
            obj = os.path.join(tmp, "abi_check.o")
            with open(src, "w", encoding="utf-8") as f:
                f.write(
                    '#include <stddef.h>\n'
                    '#include "litexnn_abi.h"\n'
                    '_Static_assert(sizeof(litexnn_pkg_header_t) == 64, "hdr size");\n'
                    '_Static_assert(sizeof(litexnn_layer_desc_t) == 64, "layer size");\n'
                    '_Static_assert(offsetof(litexnn_pkg_header_t, payload_crc32) == 60, "crc off");\n'
                    '_Static_assert(offsetof(litexnn_layer_desc_t, in_arena_off) == 28, "in_off");\n'
                    '_Static_assert(offsetof(litexnn_layer_desc_t, clamp_min) == 52, "clamp_min");\n'
                    'int litexnn_abi_ok(void) { return (int)LITEXNN_ABI_VERSION; }\n'
                )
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

        # LiteXNN pure-integer hardware math (with zero-point folded into effective_bias_i32)
        acc_i32 = x_i8.astype(np.int32) @ w_i8.astype(np.int32).T
        eff_bias = b_i32 - zp_x * w_i8.astype(np.int32).sum(axis=1)
        mult_i32, rshift_u8 = quantize_multiplier((s_x * s_w) / s_y)
        y_hw = requantize_int32(acc_i32, eff_bias, mult_i32, rshift_u8, zp_out=zp_y)

        max_ulp_diff = int(np.max(np.abs(y_hw.astype(np.int32) - y_ref.astype(np.int32))))
        self.assertLessEqual(max_ulp_diff, 1)


if __name__ == "__main__":
    unittest.main()
