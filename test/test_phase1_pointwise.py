#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 1 Verification Suite: HWFeature, A4/B3 Strided & Grouped Lowering, and FEAT_POINTWISE."""

import ctypes
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from migen import *
from litedram.common import LiteDRAMNativePort

from litexnn.common import (
    ChannelEpilogue,
    DMAOpSubMode,
    DType,
    HWFeature,
    HWOpMode,
    HardwareConfig,
    LayerFlags,
    OpType,
    PackageHeader,
    compute_softmax_lut_quantized,
    load_hw_config_from_dir,
    quantize_multiplier,
)
from litexnn.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
    evaluate_graph_ir,
    extract_onnx_qdq_graph,
    quantize_input_nchw_to_nhwc,
)
from litexnn.compiler.cli import main as cli_main
from litexnn.software import get_host_sources, get_include_dir
from litexnn.core import DMA2DOpEngine, DMAStreamMux, TileEngine
from test.test_core_u4 import make_stream_dma_responder, pack_tile_weights
from test.test_dma_u5 import _EngineWithDMA, make_litedram_native_model
from test.test_runtime_u6 import (
    LITEXNN_ERR_HW_CAPS_MISMATCH,
    LITEXNN_OK,
    AlignedBuffer,
    CContext,
    CHwCaps,
    CLayerProf,
    CRunStats,
)

LITEXNN_ERR_HAL_CFG = -12


class CTileDesc(ctypes.Structure):
    _fields_ = [
        ("in_base",        ctypes.c_void_p),
        ("weight_base",    ctypes.c_void_p),
        ("epi_base",       ctypes.c_void_p),
        ("out_base",       ctypes.c_void_p),
        ("in2_base",       ctypes.c_void_p),
        ("lut_base",       ctypes.c_void_p),
        ("in_row_stride",  ctypes.c_uint32),
        ("out_row_stride", ctypes.c_uint32),
        ("in2_stride",     ctypes.c_uint32),
        ("k_len",          ctypes.c_uint32),
        ("spatial_cfg",    ctypes.c_uint32),
        ("window_cfg",     ctypes.c_uint32),
        ("pad_zp_cfg",     ctypes.c_uint32),
        ("op_mode",        ctypes.c_uint8),
        ("accum_init",     ctypes.c_uint8),
        ("accum_out",      ctypes.c_uint8),
        ("per_channel",    ctypes.c_uint8),
        ("in_dtype",       ctypes.c_uint8),
        ("w_dtype",        ctypes.c_uint8),
        ("out_dtype",      ctypes.c_uint8),
        ("fused_lut",      ctypes.c_uint8),
        ("asym_w_zp",      ctypes.c_uint8),
        ("modifier_flag",  ctypes.c_uint8),
        ("out_zp",         ctypes.c_int8),
        ("clamp_min",      ctypes.c_int8),
        ("clamp_max",      ctypes.c_int8),
        ("m_valid",        ctypes.c_uint8),
        ("spatial_im2col", ctypes.c_uint8),
        ("reserved_pad",   ctypes.c_uint8 * 3),
        ("tile_coord",     ctypes.c_uint32),
        ("in2_raw_u32",    ctypes.c_uint32),
    ]


class TestPhase1Pointwise(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work_dir = Path("/tmp/opencode/litexnn/phase1_refactor/unit_tests")
        cls.work_dir.mkdir(parents=True, exist_ok=True)
        cls.so_path = cls.work_dir / "liblitexnn_p1.so"

        subprocess.run(
            [
                "/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                "-shared", "-fPIC", f"-I{get_include_dir()}",
                *get_host_sources(), "-o", str(cls.so_path),
            ],
            check=True,
        )
        cls.lib = ctypes.CDLL(str(cls.so_path))
        cls.lib.litexnn_init.argtypes = [
            ctypes.POINTER(CContext), ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t
        ]
        cls.lib.litexnn_init.restype = ctypes.c_int
        cls.lib.litexnn_run.argtypes = [ctypes.POINTER(CContext), ctypes.c_void_p, ctypes.c_void_p]
        cls.lib.litexnn_run.restype = ctypes.c_int
        cls.lib.litexnn_get_last_stats.argtypes = [ctypes.POINTER(CContext), ctypes.POINTER(CRunStats)]
        cls.lib.litexnn_get_last_stats.restype = None
        cls.lib.litexnn_set_layer_prof_buffer.argtypes = [
            ctypes.POINTER(CContext), ctypes.POINTER(CLayerProf), ctypes.c_uint32
        ]
        cls.lib.litexnn_set_layer_prof_buffer.restype = None
        cls.lib.litexnn_hal_sw_set_caps.argtypes = [ctypes.POINTER(CHwCaps)]
        cls.lib.litexnn_hal_sw_set_caps.restype = None
        cls.lib.litexnn_hal_sw_reset_default_caps.argtypes = []
        cls.lib.litexnn_hal_sw_reset_default_caps.restype = None
        cls.lib.litexnn_hal_run_tile.argtypes = [
            ctypes.c_uint8, ctypes.POINTER(CTileDesc),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ]
        cls.lib.litexnn_hal_run_tile.restype = ctypes.c_int

    def setUp(self):
        self.lib.litexnn_hal_sw_reset_default_caps()

    def test_01_hw_feature_expressions_and_load_hw_config_from_dir(self):
        self.assertEqual(HWFeature.parse("CNN"), HWFeature.CNN)
        self.assertEqual(HWFeature.parse("pointwise + spatial2d"), HWFeature.CNN)
        self.assertEqual(HWFeature.parse("FULL - LOWBIT"), HWFeature.VIT)
        self.assertEqual(HWFeature.parse("CORE_BASE+TRANSFORMER"), HWFeature.TRANSFORMER)
        self.assertEqual(HWFeature.parse("0x05"), HWFeature.SEQ_TF)
        self.assertEqual(HWFeature.format_expr(HWFeature.CNN), "CNN")
        self.assertEqual(HWFeature.format_expr(HWFeature.CORE_BASE), "CORE_BASE")
        self.assertEqual(HWFeature.format_expr(HWFeature.POINTWISE), "POINTWISE")
        self.assertEqual(HWFeature.format_expr(HWFeature.FULL), "FULL")

        with self.assertRaises(ValueError):
            HWFeature.parse("UNKNOWN_FEAT")
        with self.assertRaises(ValueError):
            HWFeature.parse(0x100)

        default_cfg = HardwareConfig()
        self.assertEqual(default_cfg.features, HWFeature.CNN)
        self.assertEqual(default_cfg.supported_dtypes, (DType.INT8, DType.UINT8))
        self.assertEqual(HardwareConfig(features="CORE_BASE").supported_dtypes, (DType.INT8,))

        with tempfile.TemporaryDirectory(dir=self.work_dir) as tmp:
            tpath = Path(tmp)
            # 1. Load from raw LiteX `csr.csv`.
            csr_dir = tpath / "soc_csr"
            csr_dir.mkdir()
            (csr_dir / "csr.csv").write_text(
                "constant,litexnn_tile_m,8,,\n"
                "constant,litexnn_tile_n,16,,\n"
                "constant,litexnn_tile_k,16,,\n"
                "constant,litexnn_simd_k,8,,\n"
                "constant,litexnn_lanes_n,8,,\n"
                "constant,litexnn_dma_bus_width,64,,\n"
                "constant,litexnn_feature_mask,5,,\n"
                "constant,litexnn_features_expr,SEQ_TF,,\n",
                encoding="utf-8",
            )
            cfg_csr = load_hw_config_from_dir(csr_dir)
            self.assertEqual((cfg_csr.tile_m, cfg_csr.dma_bus_width, cfg_csr.features), (8, 64, HWFeature.SEQ_TF))

            # 2. Load from `hw_manifest.json` & `bundle_manifest.json`.
            hw_dir = tpath / "hw_man"
            hw_dir.mkdir()
            (hw_dir / "hw_manifest.json").write_text(
                json.dumps({"hw_config": {"tile_m": 16, "tile_n": 16, "tile_k": 16, "features": "VIT"}}),
                encoding="utf-8",
            )
            self.assertEqual(load_hw_config_from_dir(hw_dir).features, HWFeature.VIT)

            # 3. Round-trip UINT8 PackageHeader ZP (0..255) & required_features.
            hdr = PackageHeader(
                flags=int(HWFeature.POINTWISE),
                num_layers=2,
                arena_bytes=4096,
                input_dtype=int(DType.UINT8),
                output_dtype=int(DType.UINT8),
                input_zp=200,
                output_zp=245,
            )
            unpacked = PackageHeader.unpack(hdr.pack())
            self.assertEqual((unpacked.input_zp, unpacked.output_zp), (200, 245))
            self.assertEqual(unpacked.required_features, HWFeature.POINTWISE)

    def test_02_rtl_tile_engine_pointwise_modes_and_core_base_gating(self):
        """Verify Migen RTL `TileEngine` + `TensorDMA` == C SW HAL across all Phase 1 `POINTWISE` modes."""
        rng = np.random.default_rng(20261204)
        cfg = HardwareConfig(
            tile_m=4, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features=HWFeature.CNN
        )
        sw_caps = CHwCaps(
            abi_version=cfg.abi_version, simd_k=cfg.simd_k, lanes_n=cfg.lanes_n,
            dma_bytes=cfg.dma_bus_width // 8, tile_m=cfg.tile_m, tile_n=cfg.tile_n,
            tile_k=cfg.tile_k, num_engines=1, dtype_mask=cfg.dtype_mask, feature_mask=cfg.feature_mask,
        )
        self.lib.litexnn_hal_sw_set_caps(ctypes.byref(sw_caps))

        mem_rtl = bytearray(65536)
        mem_sw = AlignedBuffer(65536)

        # Prepare test data in shared layout:
        #   0x0400: UINT8 GEMM activations [4, 32]
        #   0x0800: UINT8 GEMM packed weights [16, 32] with per-channel asym w_zp
        #   0x1000: GEMM ChannelEpilogue [16 * 12B = 192B -> 256B]
        #   0x1200: 256B nonlinear LUT
        #   0x2000: ELEMWISE_ADD / MUL src1 [6, 32] (UINT8)
        #   0x2200: ELEMWISE_ADD src2 [6, 32] (UINT8)
        #   0x2400: ELEMWISE_MUL broadcast src2 [1, 32] (INT8)
        #   0x2600: ADD epilogue (64B) + fused 256B LUT (at +64)
        #   0x2800: MUL epilogue (64B)
        #   0x3000: RESIZE_NN input [in_h=2, in_w=3, c=16] (UINT8 with high bit >= 128!)
        x_u8 = rng.integers(0, 256, size=(4, 32), dtype=np.uint8)
        w_u8 = rng.integers(0, 256, size=(16, 32), dtype=np.uint8)
        zp_x = 135
        zp_w_u8 = rng.integers(90, 170, size=(16,), dtype=np.int32)
        zp_w_s8 = (zp_w_u8 - 128).astype(np.int8)
        raw_b = rng.integers(-2000, 2000, size=(16,), dtype=np.int32)
        w_s8 = w_u8.astype(np.int32) - 128
        eff_b = raw_b - (zp_x - 128) * (w_s8 - zp_w_s8.astype(np.int32)[:, None]).sum(axis=1)
        mult_g, rsh_g = quantize_multiplier(rng.uniform(0.002, 0.02, size=(16,)))
        epi_gemm = b"".join(
            ChannelEpilogue(int(eff_b[c]), int(mult_g[c]), int(rsh_g[c]), int(zp_w_s8[c])).pack()
            for c in range(16)
        )
        lut_256 = bytes(((i * 5 + 17) ^ 0x3C) & 0xFF for i in range(256))

        add_s1 = rng.integers(0, 256, size=(6, 32), dtype=np.uint8)
        add_s2 = rng.integers(0, 256, size=(6, 32), dtype=np.uint8)
        m_add, r_add = quantize_multiplier(np.array([0.65, 0.85]))
        epi_add = (
            ChannelEpilogue(-(120 - 128), int(m_add[0]), int(r_add[0])).pack() +
            ChannelEpilogue(-(140 - 128), int(m_add[1]), int(r_add[1])).pack()
        )
        epi_add_with_lut = epi_add + (b"\x00" * (64 - len(epi_add))) + lut_256

        mul_bcast_s2 = rng.integers(-128, 128, size=(1, 32), dtype=np.int8)
        m_mul, r_mul = quantize_multiplier(np.array([0.012]))
        epi_mul = ChannelEpilogue(0, int(m_mul[0]), int(r_mul[0])).pack() + b"\x00" * 52

        rsz_in = rng.integers(128, 256, size=(2, 3, 16), dtype=np.uint8)

        mem_rtl[0x0400:0x0400 + x_u8.nbytes] = x_u8.tobytes()
        w_packed = pack_tile_weights(w_u8.view(np.int8), cfg.simd_k)
        mem_rtl[0x0800:0x0800 + len(w_packed)] = w_packed
        mem_rtl[0x1000:0x1000 + len(epi_gemm)] = epi_gemm
        mem_rtl[0x1200:0x1300] = lut_256
        mem_rtl[0x2000:0x2000 + add_s1.nbytes] = add_s1.tobytes()
        mem_rtl[0x2200:0x2200 + add_s2.nbytes] = add_s2.tobytes()
        mem_rtl[0x2400:0x2400 + mul_bcast_s2.nbytes] = mul_bcast_s2.tobytes()
        mem_rtl[0x2600:0x2600 + len(epi_add_with_lut)] = epi_add_with_lut
        mem_rtl[0x2800:0x2800 + len(epi_mul)] = epi_mul
        mem_rtl[0x3000:0x3000 + rsz_in.nbytes] = rsz_in.tobytes()
        ctypes.memmove(mem_sw.addr, bytes(mem_rtl), len(mem_rtl))

        rd_port = LiteDRAMNativePort("read", address_width=16, data_width=128)
        wr_port = LiteDRAMNativePort("write", address_width=16, data_width=128)
        dut = _EngineWithDMA(cfg, rd_port=rd_port, wr_port=wr_port, fifo_depth=32)
        eng = dut.engine

        def run_rtl_op(
            *, op_mode, in_b=0, w_b=0, epi_b=0, out_b=0, in2_b=0, in2_str=0,
            in_str=32, out_str=32, k_len=32, in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
            out_zp=0, cmin=-128, cmax=127, fused_lut=0, asym_wzp=0, mod_flag=0,
            sp_cfg=0, win_cfg=0, pad_zp=0,
        ):
            yield eng.flags.fields.accum_init.eq(1)
            yield eng.flags.fields.accum_out.eq(1)
            yield eng.flags.fields.per_channel.eq(1)
            yield eng.flags.fields.op_mode.eq(int(op_mode))
            yield eng.flags.fields.in_dtype.eq(int(in_dt))
            yield eng.flags.fields.w_dtype.eq(int(w_dt))
            yield eng.flags.fields.out_dtype.eq(int(out_dt))
            yield eng.flags.fields.m_valid.eq(0)
            yield eng.flags.fields.fused_lut.eq(fused_lut)
            yield eng.flags.fields.asym_w_zp.eq(asym_wzp)
            yield eng.flags.fields.modifier_flag.eq(mod_flag)
            yield eng.in_base.storage.eq(in_b)
            yield eng.weight_base.storage.eq(w_b)
            yield eng.epi_base.storage.eq(epi_b)
            yield eng.out_base.storage.eq(out_b)
            yield eng.in_row_stride.storage.eq(in_str)
            yield eng.out_row_stride.storage.eq(out_str)
            yield eng.k_len.storage.eq(k_len)
            yield eng.quant_cfg.fields.out_zp.eq(out_zp & 0xFF)
            yield eng.quant_cfg.fields.clamp_min.eq(cmin & 0xFF)
            yield eng.quant_cfg.fields.clamp_max.eq(cmax & 0xFF)
            yield eng.in2_base.storage.eq(in2_b)
            yield eng.in2_stride.storage.eq(in2_str)
            yield eng.spatial_cfg.storage.eq(sp_cfg)
            yield eng.window_cfg.storage.eq(win_cfg)
            yield eng.pad_zp_cfg.storage.eq(pad_zp)
            yield
            yield eng.ctrl.fields.start.eq(1)
            yield
            yield eng.ctrl.fields.start.eq(0)
            yield
            for _ in range(30000):
                if (yield eng.status.fields.done) and not (yield eng.status.fields.busy):
                    break
                yield
            self.assertEqual((yield eng.status.fields.done), 1)
            self.assertEqual((yield eng.status.fields.dma_err), 0)
            self.assertEqual((yield eng.status.fields.cfg_err), 0)

        def tb():
            self.assertEqual((yield eng.feature_mask.status), int(HWFeature.CNN))
            # 1) UINT8 + asym_w_zp + FUSED_LUT GEMM -> 0x8000
            yield from run_rtl_op(
                op_mode=HWOpMode.GEMM, in_b=0x0400, w_b=0x0800, epi_b=0x1000, out_b=0x8000,
                in2_str=0x1200, in_str=32, out_str=16, k_len=32,
                in_dt=DType.UINT8, w_dt=DType.UINT8, out_dt=DType.UINT8,
                out_zp=128, cmin=10, cmax=250, fused_lut=1, asym_wzp=1,
            )
            # 2) Standalone LUT_ACT -> 0x8200
            yield from run_rtl_op(
                op_mode=HWOpMode.LUT_ACT, in_b=0x2000, out_b=0x8200, in2_str=0x1200,
                in_str=32, out_str=32, k_len=32, sp_cfg=6,
            )
            # 3) ELEMWISE_ADD (UINT8 + FUSED_LUT) -> 0x8400
            yield from run_rtl_op(
                op_mode=HWOpMode.ELEMWISE_ADD, in_b=0x2000, in2_b=0x2200, epi_b=0x2600, out_b=0x8400,
                in_str=32, in2_str=32, out_str=32, k_len=32, sp_cfg=6,
                in_dt=DType.UINT8, w_dt=DType.UINT8, out_dt=DType.UINT8,
                out_zp=128, cmin=0, cmax=255, fused_lut=1,
            )
            # 4) ELEMWISE_MUL + BROADCAST_IN2 (UINT8 * INT8 -> INT8) -> 0x8600
            yield from run_rtl_op(
                op_mode=HWOpMode.ELEMWISE_MUL, in_b=0x2000, in2_b=0x2400, epi_b=0x2800, out_b=0x8600,
                in_str=32, in2_str=32, out_str=32, k_len=32, sp_cfg=6,
                in_dt=DType.UINT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=-5, cmin=-120, cmax=120, mod_flag=1,
                pad_zp=(120 & 0xFF) | (((-7) & 0xFF) << 8),
            )
            # 5) DMA_2D_OP: FILL_CONST + strided COPY_2D -> 0x8800
            yield from run_rtl_op(
                op_mode=HWOpMode.DMA_2D_OP, out_b=0x8800, out_str=64, k_len=64, sp_cfg=4,
                win_cfg=int(DMAOpSubMode.FILL_CONST), pad_zp=0xA5,
            )
            yield from run_rtl_op(
                op_mode=HWOpMode.DMA_2D_OP, in_b=0x2000, out_b=0x8800 + 16,
                in_str=32, out_str=64, k_len=32, sp_cfg=4,
                win_cfg=int(DMAOpSubMode.COPY_2D),
            )
            # 6) DMA_2D_OP: RESIZE_NN (2x3x16 -> 4x9x16, sh=2, sw=3, UINT8 high-bit preserved!) -> 0x9000
            yield from run_rtl_op(
                op_mode=HWOpMode.DMA_2D_OP, in_b=0x3000, out_b=0x9000,
                in_str=3 * 16, out_str=9 * 16, k_len=16, in_dt=DType.UINT8,
                sp_cfg=(2 << 16) | 3, win_cfg=(2 << 20) | (3 << 16) | int(DMAOpSubMode.RESIZE_NN),
            )

        run_simulation(dut, [tb(), make_litedram_native_model(rd_port, wr_port, mem_rtl, rd_latency=6, seed=71)])

        # Run identical 7 tile dispatches through C `litexnn_hal_run_tile` (`litexnn_hal_sw.c`) and assert 0-ULP!
        def run_sw_op(**kw):
            td = CTileDesc(**kw)
            self.assertEqual(self.lib.litexnn_hal_run_tile(0, ctypes.byref(td), None, None), LITEXNN_OK)

        b = mem_sw.addr
        run_sw_op(
            op_mode=int(HWOpMode.GEMM), in_base=b + 0x0400, weight_base=b + 0x0800, epi_base=b + 0x1000,
            out_base=b + 0x8000, lut_base=b + 0x1200, in_row_stride=32, out_row_stride=16, k_len=32,
            accum_init=1, accum_out=1, per_channel=1,
            in_dtype=int(DType.UINT8), w_dtype=int(DType.UINT8), out_dtype=int(DType.UINT8),
            fused_lut=1, asym_w_zp=1, out_zp=ctypes.c_int8(128).value,
            clamp_min=ctypes.c_int8(10).value, clamp_max=ctypes.c_int8(250).value,
        )
        run_sw_op(
            op_mode=int(HWOpMode.LUT_ACT), in_base=b + 0x2000, out_base=b + 0x8200, lut_base=b + 0x1200,
            in_row_stride=32, out_row_stride=32, k_len=32, spatial_cfg=6,
        )
        run_sw_op(
            op_mode=int(HWOpMode.ELEMWISE_ADD), in_base=b + 0x2000, in2_base=b + 0x2200, epi_base=b + 0x2600,
            out_base=b + 0x8400, in_row_stride=32, in2_stride=32, out_row_stride=32, k_len=32, spatial_cfg=6,
            in_dtype=int(DType.UINT8), w_dtype=int(DType.UINT8), out_dtype=int(DType.UINT8),
            fused_lut=1, out_zp=ctypes.c_int8(128).value, clamp_min=0, clamp_max=ctypes.c_int8(255).value,
        )
        run_sw_op(
            op_mode=int(HWOpMode.ELEMWISE_MUL), in_base=b + 0x2000, in2_base=b + 0x2400, epi_base=b + 0x2800,
            out_base=b + 0x8600, in_row_stride=32, in2_stride=32, out_row_stride=32, k_len=32, spatial_cfg=6,
            in_dtype=int(DType.UINT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
            modifier_flag=1, out_zp=-5, clamp_min=-120, clamp_max=120,
            pad_zp_cfg=(120 & 0xFF) | (((-7) & 0xFF) << 8),
        )
        run_sw_op(
            op_mode=int(HWOpMode.DMA_2D_OP), out_base=b + 0x8800, out_row_stride=64, k_len=64,
            spatial_cfg=4, window_cfg=int(DMAOpSubMode.FILL_CONST), pad_zp_cfg=0xA5,
        )
        run_sw_op(
            op_mode=int(HWOpMode.DMA_2D_OP), in_base=b + 0x2000, out_base=b + 0x8800 + 16,
            in_row_stride=32, out_row_stride=64, k_len=32, spatial_cfg=4,
            window_cfg=int(DMAOpSubMode.COPY_2D),
        )
        run_sw_op(
            op_mode=int(HWOpMode.DMA_2D_OP), in_base=b + 0x3000, out_base=b + 0x9000,
            in_row_stride=3 * 16, out_row_stride=9 * 16, k_len=16, in_dtype=int(DType.UINT8),
            spatial_cfg=(2 << 16) | 3, window_cfg=(2 << 20) | (3 << 16) | int(DMAOpSubMode.RESIZE_NN),
        )

        for label, off, length in [
            ("UINT8+asym_w_zp+FUSED_LUT GEMM", 0x8000, 4 * 16),
            ("LUT_ACT",                        0x8200, 6 * 32),
            ("ELEMWISE_ADD+FUSED_LUT",         0x8400, 6 * 32),
            ("ELEMWISE_MUL+BROADCAST",         0x8600, 6 * 32),
            ("DMA_2D FILL+COPY",               0x8800, 4 * 64),
            ("DMA_2D RESIZE_NN",               0x9000, 4 * 9 * 16),
        ]:
            self.assertEqual(
                bytes(mem_rtl[off:off + length]),
                mem_sw.read_bytes(length, off),
                f"RTL != C SW HAL on {label}",
            )

        # Also check RESIZE_NN exact numpy reference.
        exp_rsz = np.repeat(np.repeat(rsz_in, 2, axis=0), 3, axis=1)
        np.testing.assert_array_equal(
            np.frombuffer(bytes(mem_rtl[0x9000:0x9000 + exp_rsz.nbytes]), dtype=np.uint8).reshape(4, 9, 16),
            exp_rsz,
        )

        # Verify `CORE_BASE` RTL & C SW HAL reject `POINTWISE` modes/flags with `cfg_err == 1` / `ERR_HAL_CFG`.
        base_cfg = HardwareConfig(tile_m=4, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="CORE_BASE")
        from litexnn.core import TileEngine
        dut_base = TileEngine(base_cfg)

        def tb_base():
            self.assertEqual((yield dut_base.feature_mask.status), 0)
            for bad_mode, bad_u8, bad_lut in [
                (HWOpMode.ELEMWISE_ADD, 0, 0),
                (HWOpMode.LUT_ACT,      0, 0),
                (HWOpMode.DMA_2D_OP,    0, 0),
                (HWOpMode.GEMM,         1, 0),
                (HWOpMode.GEMM,         0, 1),
            ]:
                yield dut_base.ctrl.fields.soft_reset.eq(1)
                yield
                yield dut_base.ctrl.fields.soft_reset.eq(0)
                yield
                yield dut_base.k_len.storage.eq(16)
                yield dut_base.flags.fields.op_mode.eq(int(bad_mode))
                yield dut_base.flags.fields.in_dtype.eq(int(DType.UINT8 if bad_u8 else DType.INT8))
                yield dut_base.flags.fields.w_dtype.eq(int(DType.INT8))
                yield dut_base.flags.fields.fused_lut.eq(bad_lut)
                yield
                yield dut_base.ctrl.fields.start.eq(1)
                yield
                yield dut_base.ctrl.fields.start.eq(0)
                yield
                self.assertEqual((yield dut_base.status.fields.cfg_err), 1)
                self.assertEqual((yield dut_base.status.fields.done), 1)

        run_simulation(dut_base, tb_base())

        base_c_caps = CHwCaps(
            abi_version=base_cfg.abi_version, simd_k=8, lanes_n=8, dma_bytes=16,
            tile_m=4, tile_n=16, tile_k=16, num_engines=1,
            dtype_mask=base_cfg.dtype_mask, feature_mask=0,
        )
        self.lib.litexnn_hal_sw_set_caps(ctypes.byref(base_c_caps))
        bad_td = CTileDesc(op_mode=int(HWOpMode.LUT_ACT), in_base=b, out_base=b + 256, lut_base=b + 512, k_len=16, spatial_cfg=1)
        self.assertEqual(self.lib.litexnn_hal_run_tile(0, ctypes.byref(bad_td), None, None), LITEXNN_ERR_HAL_CFG)

    def test_03_e2e_onnx_multibranch_strided_grouped_and_core_base_fallback(self):
        """Build multi-branch Phase 1 ONNX QDQ model and verify ORT / IR / U3 / C Runtime 0-ULP."""
        rng = np.random.default_rng(909)
        # Graph exercises:
        #   - Conv0 (4x4x3 -> 4x4x12, out_c=12 < 16 -> A4 STRIDED_OUT!) + SiLU (`x * Sigmoid(x)` QDQ -> FUSED_LUT!)
        #   - Conv1_1x1 (4x4x12 -> 4x4x16, STRIDED_IN direct without im2col/pad_2d!)
        #   - Grouped Conv (4x4x16 -> 4x4x16, 3x3, pad=1, group=2) + HardSwish (`FUSED_LUT`)
        #   - SE-Block: GlobalAveragePool -> Conv1x1 -> Relu -> Conv1x1 -> Sigmoid -> Mul (`BROADCAST_IN2`)
        #   - Residual Add -> ResizeNearest (2x2 -> 8x8x16)
        #   - Slice (channels 0..8 and 8..16) -> Concat (with branch scale rescale!) -> Pad -> Dilated Conv -> GAP -> Gemm -> Softmax
        in_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 4, 4])
        out_vi = helper.make_tensor_value_info("prob", TensorProto.FLOAT, [1, 6])

        inits = []
        nodes = []

        def q_const(name, val):
            inits.append(numpy_helper.from_array(np.asarray(val), name))
            return name

        def add_qdq(src_name, prefix, scale, zp=0, dtype=np.int8):
            s_n = q_const(f"{prefix}_s", np.asarray(scale, dtype=np.float32))
            z_n = q_const(f"{prefix}_z", np.asarray(zp, dtype=dtype))
            q_n = f"{prefix}_q"
            dq_n = f"{prefix}_dq"
            nodes.append(helper.make_node("QuantizeLinear", [src_name, s_n, z_n], [q_n]))
            nodes.append(helper.make_node("DequantizeLinear", [q_n, s_n, z_n], [dq_n]))
            return dq_n

        def add_weight_dq(prefix, w_arr, scale, zp=0):
            wq = q_const(f"{prefix}_wq", w_arr)
            ws_arr = np.asarray(scale, dtype=np.float32)
            ws = q_const(f"{prefix}_ws", ws_arr)
            wz = q_const(f"{prefix}_wz", np.asarray(zp, dtype=w_arr.dtype))
            wdq = f"{prefix}_wdq"
            kw = {"axis": 0} if ws_arr.ndim == 1 else {}
            nodes.append(helper.make_node("DequantizeLinear", [wq, ws, wz], [wdq], **kw))
            return wdq

        x_dq = add_qdq("x", "in", 0.02, -5)

        # 1) Conv0 (3->12, 3x3, p=1) + SiLU QDQ (`x * Sigmoid(x)`)
        w0 = add_weight_dq("c0", rng.integers(-25, 26, size=(12, 3, 3, 3), dtype=np.int8), np.full(12, 0.012, np.float32), np.zeros(12, np.int8))
        nodes.append(helper.make_node("Conv", [x_dq, w0], ["c0_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        c0_dq = add_qdq("c0_raw", "c0", 0.03, 0)
        nodes.append(helper.make_node("Sigmoid", [c0_dq], ["c0_sig_raw"]))
        c0_sig_dq = add_qdq("c0_sig_raw", "c0_sig", 1.0 / 256.0, -128)
        nodes.append(helper.make_node("Mul", [c0_dq, c0_sig_dq], ["c0_silu_raw"]))
        c0_silu_dq = add_qdq("c0_silu_raw", "c0_silu", 0.025, -10)

        # 2) Conv1 1x1 (12->16): consumes STRIDED_OUT `c0_silu` directly without im2col!
        w1 = add_weight_dq("c1", rng.integers(-25, 26, size=(16, 12, 1, 1), dtype=np.int8), 0.015, 0)
        nodes.append(helper.make_node("Conv", [c0_silu_dq, w1], ["c1_raw"], kernel_shape=[1, 1]))
        c1_dq = add_qdq("c1_raw", "c1", 0.03, 2)

        # 3) Grouped Conv (16->16, 3x3, p=1, group=2) + HardSwish
        wg = add_weight_dq("cg", rng.integers(-20, 21, size=(16, 8, 3, 3), dtype=np.int8), 0.012, 0)
        nodes.append(helper.make_node("Conv", [c1_dq, wg], ["cg_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=2))
        cg_dq = add_qdq("cg_raw", "cg", 0.03, 0)
        nodes.append(helper.make_node("HardSwish", [cg_dq], ["cg_hs_raw"]))
        cg_hs_dq = add_qdq("cg_hs_raw", "cg_hs", 0.025, -20)

        # 4) SE-Block: GAP -> Conv1x1(16->8) -> Relu -> Conv1x1(8->16) -> Sigmoid -> Broadcast Mul
        nodes.append(helper.make_node("GlobalAveragePool", [cg_hs_dq], ["se_gap_raw"]))
        se_gap_dq = add_qdq("se_gap_raw", "se_gap", 0.025, -20)
        w_se1 = add_weight_dq("se1", rng.integers(-30, 31, size=(8, 16, 1, 1), dtype=np.int8), 0.015, 0)
        nodes.append(helper.make_node("Conv", [se_gap_dq, w_se1], ["se1_raw"], kernel_shape=[1, 1]))
        nodes.append(helper.make_node("Relu", ["se1_raw"], ["se1_relu"]))
        se1_dq = add_qdq("se1_relu", "se1", 0.02, -128)
        w_se2 = add_weight_dq("se2", rng.integers(-30, 31, size=(16, 8, 1, 1), dtype=np.int8), 0.02, 0)
        nodes.append(helper.make_node("Conv", [se1_dq, w_se2], ["se2_raw"], kernel_shape=[1, 1]))
        se2_dq = add_qdq("se2_raw", "se2", 0.03, 0)
        nodes.append(helper.make_node("Sigmoid", [se2_dq], ["se_gate_raw"]))
        se_gate_dq = add_qdq("se_gate_raw", "se_gate", 1.0 / 256.0, -128)
        nodes.append(helper.make_node("Mul", [cg_hs_dq, se_gate_dq], ["se_mul_raw"]))
        se_mul_dq = add_qdq("se_mul_raw", "se_mul", 0.025, -10)

        # 5) Residual Add + ResizeNearest (2x2 -> 8x8x16)
        nodes.append(helper.make_node("Add", [c1_dq, se_mul_dq], ["res_raw"]))
        res_dq = add_qdq("res_raw", "res", 0.035, 0)
        roi_n = q_const("rsz_roi", np.array([], dtype=np.float32))
        sc_n = q_const("rsz_scales", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
        nodes.append(helper.make_node("Resize", [res_dq, roi_n, sc_n], ["rsz_out"], mode="nearest"))

        # 6) Slice [0:8] and [8:16] -> Tanh on branch 0 -> Concat (rescaled!) -> Pad -> Dilated Conv -> GAP -> Gemm -> Softmax
        nodes.append(helper.make_node("Slice", ["rsz_out", q_const("s0_st", [0]), q_const("s0_en", [8]), q_const("s0_ax", [1])], ["sl0"]))
        nodes.append(helper.make_node("Slice", ["rsz_out", q_const("s1_st", [8]), q_const("s1_en", [16]), q_const("s1_ax", [1])], ["sl1"]))
        nodes.append(helper.make_node("Tanh", ["sl0"], ["sl0_tanh"]))
        sl0_dq = add_qdq("sl0_tanh", "sl0_t", 1.0 / 128.0, 0)
        nodes.append(helper.make_node("Concat", [sl0_dq, "sl1"], ["cat_raw"], axis=1))
        cat_dq = add_qdq("cat_raw", "cat", 0.03, 0)

        nodes.append(helper.make_node("Pad", [cat_dq, q_const("pad_spec", [0, 0, 1, 1, 0, 0, 1, 1])], ["pad_out"], mode="constant"))
        wdil = add_weight_dq("cdil", rng.integers(-20, 21, size=(16, 16, 3, 3), dtype=np.int8), 0.012, 0)
        nodes.append(helper.make_node("Conv", ["pad_out", wdil], ["cdil_raw"], kernel_shape=[3, 3], dilations=[2, 2]))
        cdil_dq = add_qdq("cdil_raw", "cdil", 0.04, 0)

        nodes.append(helper.make_node("GlobalAveragePool", [cdil_dq], ["fgap_raw"]))
        fgap_dq = add_qdq("fgap_raw", "fgap", 0.04, 0)
        nodes.append(helper.make_node("Flatten", [fgap_dq], ["fflat"], axis=1))
        w_fc = add_weight_dq("fc", rng.integers(-30, 31, size=(6, 16), dtype=np.int8), 0.02, 0)
        b_fc = add_weight_dq("fc_b", rng.integers(-50, 51, size=(6,), dtype=np.int32), 0.04 * 0.02, np.int32(0))
        nodes.append(helper.make_node("Gemm", ["fflat", w_fc, b_fc], ["logits_raw"], transB=1))
        logits_dq = add_qdq("logits_raw", "logits", 0.05, 0)
        nodes.append(helper.make_node("Softmax", [logits_dq], ["prob_raw"], axis=1))
        prob_dq = add_qdq("prob_raw", "prob_q", 1.0 / 256.0, -128)
        nodes.append(helper.make_node("Identity", [prob_dq], ["prob"]))

        model = helper.make_model(
            helper.make_graph(nodes, "phase1_multibranch", [in_vi], [out_vi], inits),
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=8,
        )
        onnx_path = str(self.work_dir / "phase1_multibranch.onnx")
        onnx.save(model, onnx_path)
        onnx.checker.check_model(onnx_path)

        # A. Compile with default `CNN` (`POINTWISE | SPATIAL2D` active): verify FUSED_LUT + STRIDED_OUT/IN + spatial_im2col + 0-ULP!
        compiled_cnn = compile_onnx_to_package(onnx_path, hw_config=HardwareConfig(features="CNN"))
        self.assertEqual(compiled_cnn.header.required_features, HWFeature.CNN)

        # Conv0 (`out_c=12`) is preceded by entry 16B channel-align PAD (`d_pad`), has `FUSED_LUT`, `STRIDED_OUT`, and `SPATIAL_IM2COL`,
        # and Conv1 (`1x1`) has `STRIDED_IN` and NOT `IM2COL_NEEDED`!
        conv0_idx = next(i for i, d in enumerate(compiled_cnn.lowered.layer_descs) if d.op_type == int(OpType.CONV2D))
        d0 = compiled_cnn.lowered.layer_descs[conv0_idx]
        d1 = compiled_cnn.lowered.layer_descs[conv0_idx + 1]
        self.assertTrue(bool(d0.flags & int(LayerFlags.FUSED_LUT)))
        self.assertTrue(bool(d0.flags & int(LayerFlags.STRIDED_OUT)))
        self.assertTrue(bool(d0.flags & int(LayerFlags.SPATIAL_IM2COL)))
        self.assertTrue(bool(d1.flags & int(LayerFlags.STRIDED_IN)))
        self.assertFalse(bool(d1.flags & int(LayerFlags.IM2COL_NEEDED)))

        emu_cnn = GoldenTileEmulator(compiled_cnn.pkg_bytes, hw_config=HardwareConfig(features="CNN"))
        pkg_buf = AlignedBuffer(len(compiled_cnn.pkg_bytes), compiled_cnn.pkg_bytes)
        arn_buf = AlignedBuffer(compiled_cnn.header.arena_bytes)
        ctx = CContext()
        prof_arr = (CLayerProf * 32)()
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), pkg_buf.addr, len(compiled_cnn.pkg_bytes), arn_buf.addr, compiled_cnn.header.arena_bytes),
            LITEXNN_OK,
        )
        self.lib.litexnn_set_layer_prof_buffer(ctypes.byref(ctx), prof_arr, 32)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])

        for s in range(6):
            x_fp = rng.uniform(-0.8, 0.8, size=(1, 3, 4, 4)).astype(np.float32)
            ir_out = evaluate_graph_ir(compiled_cnn.graph_ir, x_fp).reshape(-1)
            q_in = quantize_input_nchw_to_nhwc(x_fp, compiled_cnn.lowered.input_scale, compiled_cnn.lowered.input_zp)
            u3_out = emu_cnn.run(q_in).reshape(-1)

            in_c = ctypes.create_string_buffer(q_in.tobytes(), q_in.nbytes)
            out_c = (ctypes.c_int8 * compiled_cnn.header.output_bytes)()
            self.assertEqual(self.lib.litexnn_run(ctypes.byref(ctx), in_c, out_c), LITEXNN_OK)
            c_out = np.frombuffer(out_c, dtype=np.int8).copy()

            # 0-ULP across GraphIR, GoldenTileEmulator (U3), and C Runtime (U6)!
            np.testing.assert_array_equal(c_out, u3_out, err_msg=f"CNN C != U3 on sample {s}")
            ir_q = np.rint(ir_out / compiled_cnn.lowered.output_scale + compiled_cnn.lowered.output_zp).astype(np.int8)
            np.testing.assert_array_equal(u3_out, ir_q, err_msg=f"U3 != IR on sample {s}")

            # Verify close agreement with ORT float Softmax probabilities!
            ort_prob = sess.run(["prob"], {"x": x_fp})[0].reshape(-1)
            self.assertLessEqual(float(np.max(np.abs(ir_out - ort_prob))), 0.03)

        stats = CRunStats()
        self.lib.litexnn_get_last_stats(ctypes.byref(ctx), ctypes.byref(stats))
        self.assertEqual(prof_arr[conv0_idx].compact_cycles, 0, "A4 STRIDED_OUT must eliminate Conv0 (out_c=12) row compaction!")
        self.assertEqual(prof_arr[conv0_idx + 1].im2col_cycles, 0, "A4 STRIDED_IN must eliminate Conv1 (1x1, in_c=12) pad_2d!")

        # B. Compile the SAME INT8 graph for `CORE_BASE`: must fall back Pointwise/LUT/DMA to CPU (`required_features == CORE_BASE`)!
        pkg_base_path = str(self.work_dir / "phase1_core_base.pkg.bin")
        self.assertEqual(
            cli_main(["--model", onnx_path, "--output", pkg_base_path, "--features", "CORE_BASE", "--quiet"]),
            0,
        )
        pkg_base_bytes = Path(pkg_base_path).read_bytes()
        emu_base = GoldenTileEmulator(pkg_base_bytes, hw_config=HardwareConfig(features="CORE_BASE"))
        self.assertEqual(emu_base.header.required_features, HWFeature.CORE_BASE)

        base_caps = CHwCaps(
            abi_version=2, simd_k=8, lanes_n=8, dma_bytes=16,
            tile_m=16, tile_n=16, tile_k=16, num_engines=1,
            dtype_mask=(1 << int(DType.INT8)), feature_mask=0,
        )
        self.lib.litexnn_hal_sw_set_caps(ctypes.byref(base_caps))

        # `CNN` package (`required_features = POINTWISE`) MUST be rejected on `CORE_BASE` silicon!
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), pkg_buf.addr, len(compiled_cnn.pkg_bytes), arn_buf.addr, arn_buf.size),
            LITEXNN_ERR_HW_CAPS_MISMATCH,
        )

        # `CORE_BASE` package MUST succeed and match `CNN` package!
        pkg_base_buf = AlignedBuffer(len(pkg_base_bytes), pkg_base_bytes)
        arn_base_buf = AlignedBuffer(emu_base.header.arena_bytes)
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), pkg_base_buf.addr, len(pkg_base_bytes), arn_base_buf.addr, emu_base.header.arena_bytes),
            LITEXNN_OK,
        )
        x_fp = rng.uniform(-0.8, 0.8, size=(1, 3, 4, 4)).astype(np.float32)
        q_in = quantize_input_nchw_to_nhwc(x_fp, compiled_cnn.lowered.input_scale, compiled_cnn.lowered.input_zp)
        out_c = (ctypes.c_int8 * emu_base.header.output_bytes)()
        self.assertEqual(
            self.lib.litexnn_run(ctypes.byref(ctx), ctypes.create_string_buffer(q_in.tobytes(), q_in.nbytes), out_c),
            LITEXNN_OK,
        )
        np.testing.assert_array_equal(np.frombuffer(out_c, dtype=np.int8), emu_base.run(q_in).reshape(-1))
        np.testing.assert_array_equal(np.frombuffer(out_c, dtype=np.int8), emu_cnn.run(q_in).reshape(-1))

    def test_04_e2e_uint8_asym_weights_and_gelu_0ulp(self):
        """Verify UINT8 activations + asymmetric UINT8/INT8 weights + GELU QDQ end-to-end 0-ULP."""
        rng = np.random.default_rng(404)
        in_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 5, 3, 3])
        out_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 7])

        w_conv_u8 = rng.integers(40, 220, size=(9, 5, 3, 3), dtype=np.uint8)
        zp_wc_u8 = rng.integers(100, 150, size=(9,), dtype=np.uint8)
        w_fc_i8 = rng.integers(-50, 60, size=(7, 9), dtype=np.int8)
        zp_wfc_i8 = np.array([-7, -3, 0, 4, 9, -11, 6], dtype=np.int8)

        inits = [
            numpy_helper.from_array(np.float32(0.015), "s_in"),
            numpy_helper.from_array(np.uint8(120),     "z_in"),
            numpy_helper.from_array(w_conv_u8,         "wc_q"),
            numpy_helper.from_array(np.full(9, 0.01, dtype=np.float32), "wc_s"),
            numpy_helper.from_array(zp_wc_u8,          "wc_z"),
            numpy_helper.from_array(np.float32(0.03),  "s_c"),
            numpy_helper.from_array(np.uint8(128),     "z_c"),
            numpy_helper.from_array(np.float32(0.025), "s_g"),
            numpy_helper.from_array(np.uint8(110),     "z_g"),
            numpy_helper.from_array(w_fc_i8,           "wf_q"),
            numpy_helper.from_array(np.full(7, 0.015, dtype=np.float32), "wf_s"),
            numpy_helper.from_array(zp_wfc_i8,         "wf_z"),
            numpy_helper.from_array(np.float32(0.04),  "s_y"),
            numpy_helper.from_array(np.uint8(132),     "z_y"),
        ]
        nodes = [
            helper.make_node("QuantizeLinear",   ["x", "s_in", "z_in"],   ["x_q"]),
            helper.make_node("DequantizeLinear", ["x_q", "s_in", "z_in"], ["x_dq"]),
            helper.make_node("DequantizeLinear", ["wc_q", "wc_s", "wc_z"], ["wc_dq"], axis=0),
            helper.make_node("Conv",             ["x_dq", "wc_dq"], ["c_raw"], kernel_shape=[3, 3]),
            helper.make_node("QuantizeLinear",   ["c_raw", "s_c", "z_c"], ["c_q"]),
            helper.make_node("DequantizeLinear", ["c_q", "s_c", "z_c"],   ["c_dq"]),
            helper.make_node("Gelu",             ["c_dq"], ["g_raw"]),
            helper.make_node("QuantizeLinear",   ["g_raw", "s_g", "z_g"], ["g_q"]),
            helper.make_node("DequantizeLinear", ["g_q", "s_g", "z_g"],   ["g_dq"]),
            helper.make_node("Flatten",          ["g_dq"], ["flat"], axis=1),
            helper.make_node("DequantizeLinear", ["wf_q", "wf_s", "wf_z"], ["wf_dq"], axis=0),
            helper.make_node("Gemm",             ["flat", "wf_dq"], ["y_raw"], transB=1),
            helper.make_node("QuantizeLinear",   ["y_raw", "s_y", "z_y"], ["y_q"]),
            helper.make_node("DequantizeLinear", ["y_q", "s_y", "z_y"],   ["y"]),
        ]
        model = helper.make_model(
            helper.make_graph(nodes, "uint8_asym_gelu", [in_vi], [out_vi], inits),
            opset_imports=[helper.make_opsetid("", 20)],
            ir_version=9,
        )
        onnx_path = str(self.work_dir / "uint8_asym_gelu.onnx")
        onnx.save(model, onnx_path)

        # Compiling UINT8/asym model for `CORE_BASE` must fail cleanly at compile time.
        with self.assertRaises(ValueError):
            compile_onnx_to_package(onnx_path, hw_config=HardwareConfig(features="CORE_BASE"))

        compiled = compile_onnx_to_package(onnx_path, hw_config=HardwareConfig(features="CNN"))
        self.assertEqual(compiled.header.input_dtype, int(DType.UINT8))
        self.assertEqual(compiled.header.output_dtype, int(DType.UINT8))
        self.assertEqual(compiled.header.required_features, HWFeature.CNN)

        emu = GoldenTileEmulator(compiled.pkg_bytes)
        pkg_buf = AlignedBuffer(len(compiled.pkg_bytes), compiled.pkg_bytes)
        arn_buf = AlignedBuffer(compiled.header.arena_bytes)
        ctx = CContext()
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), pkg_buf.addr, len(compiled.pkg_bytes), arn_buf.addr, compiled.header.arena_bytes),
            LITEXNN_OK,
        )

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        m_q = onnx.load(onnx_path)
        m_q.graph.output.append(helper.make_tensor_value_info("y_q", TensorProto.UINT8, None))
        sess = ort.InferenceSession(m_q.SerializeToString(), sess_options=sess_opts, providers=["CPUExecutionProvider"])

        for i in range(8):
            x_fp = rng.uniform(-1.0, 1.0, size=(1, 5, 3, 3)).astype(np.float32)
            q_in = quantize_input_nchw_to_nhwc(x_fp, compiled.lowered.input_scale, compiled.lowered.input_zp, DType.UINT8)
            self.assertEqual(q_in.dtype, np.uint8)

            u3_out = emu.run(q_in).reshape(-1)
            self.assertEqual(u3_out.dtype, np.uint8)

            out_c = (ctypes.c_uint8 * compiled.header.output_bytes)()
            self.assertEqual(
                self.lib.litexnn_run(ctypes.byref(ctx), ctypes.create_string_buffer(q_in.tobytes(), q_in.nbytes), out_c),
                LITEXNN_OK,
            )
            c_out = np.frombuffer(out_c, dtype=np.uint8).copy()
            np.testing.assert_array_equal(c_out, u3_out, err_msg=f"UINT8 C != U3 on sample {i}")

            ort_yq = sess.run(["y_q"], {"x": x_fp})[0].reshape(-1)
            max_ulp = int(np.max(np.abs(c_out.astype(np.int32) - ort_yq.astype(np.int32))))
            self.assertLessEqual(max_ulp, 1, f"UINT8 C vs ORT max_ulp={max_ulp} on sample {i}")

    def test_05_standalone_dma2d_subengine_and_mux_interleaved_switching(self):
        """Verify standalone `DMA2DOpEngine` + `DMAStreamMux` and `TileEngine` back-and-forth switching without `soft_reset`."""
        rng = np.random.default_rng(20261205)

        # A. Standalone 2-client `DMAStreamMux` + `DMA2DOpEngine` (port 1) + idle client 0 under 45% backpressure.
        class _StandaloneMuxSubengineHarness(Module):
            def __init__(self):
                self.cfg     = HardwareConfig(tile_m=4, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128)
                self.submodules.mux     = DMAStreamMux(dma_bus_width=128, n_clients=2)
                self.submodules.dma_ops = DMA2DOpEngine(dma_bus_width=128, tile_m=4, tile_k=16, max_pixel_bytes=64)
                self.rd_cmd  = self.mux.rd_cmd
                self.rd_data = self.mux.rd_data
                self.wr_cmd  = self.mux.wr_cmd
                self.wr_data = self.mux.wr_data
                self.wr_done = Signal(reset=1)
                self.dma_err = Signal()
                self.comb += [
                    self.mux.connect_subengine(1, self.dma_ops),
                    self.dma_ops.wr_done.eq(self.wr_done),
                    self.dma_ops.dma_err.eq(self.dma_err),
                ]

        sa_dut = _StandaloneMuxSubengineHarness()
        sa_mem = bytearray(16384)
        src_blk = rng.integers(0, 256, size=(3, 32), dtype=np.uint8)
        rsz_src = rng.integers(0, 256, size=(2, 2, 32), dtype=np.uint8)
        sa_mem[0x0200:0x0200 + src_blk.nbytes] = src_blk.tobytes()
        sa_mem[0x0400:0x0400 + rsz_src.nbytes] = rsz_src.tobytes()
        sa_resp = make_stream_dma_responder(sa_dut, sa_mem, seed=313, stall_prob=0.45)

        def _kick_sa(in_b, out_b, in_s, out_s, rbytes, sp, win, fill=0):
            d = sa_dut.dma_ops
            yield sa_dut.mux.sel_next.eq(1)
            yield sa_dut.mux.sel_we.eq(1)
            yield d.in_base.eq(in_b)
            yield d.out_base.eq(out_b)
            yield d.in_row_stride.eq(in_s)
            yield d.out_row_stride.eq(out_s)
            yield d.row_bytes.eq(rbytes)
            yield d.spatial_cfg.eq(sp)
            yield d.window_cfg.eq(win)
            yield d.fill_byte.eq(fill)
            yield
            self.assertEqual((yield d.cfg_ok), 1)
            yield sa_dut.mux.sel_we.eq(0)
            yield d.start.eq(1)
            yield
            yield d.start.eq(0)
            saw_done = False
            for _ in range(15000):
                if (yield d.done_pulse):
                    saw_done = True
                if saw_done and not (yield d.busy):
                    break
                yield
            self.assertTrue(saw_done)
            self.assertEqual((yield d.busy), 0)

        def tb_sa():
            yield from _kick_sa(0, 0x1000, 0, 48, 48, 3, int(DMAOpSubMode.FILL_CONST), fill=0x7E)
            yield from _kick_sa(0x0200, 0x1000 + 16, 32, 48, 32, 3, int(DMAOpSubMode.COPY_2D))
            yield from _kick_sa(
                0x0400, 0x2000, 2 * 32, 6 * 32, 32,
                (2 << 16) | 2, (3 << 20) | (3 << 16) | int(DMAOpSubMode.RESIZE_NN),
            )
            # Invalid C=80 > max_pixel_bytes=64 must report `cfg_ok == 0`!
            yield sa_dut.dma_ops.row_bytes.eq(80)
            yield sa_dut.dma_ops.spatial_cfg.eq((2 << 16) | 2)
            yield sa_dut.dma_ops.window_cfg.eq((2 << 20) | (2 << 16) | int(DMAOpSubMode.RESIZE_NN))
            yield
            self.assertEqual((yield sa_dut.dma_ops.cfg_ok), 0)

        run_simulation(sa_dut, [tb_sa(), sa_resp()])

        exp_fill_copy = np.full((3, 48), 0x7E, dtype=np.uint8)
        exp_fill_copy[:, 16:48] = src_blk
        np.testing.assert_array_equal(
            np.frombuffer(bytes(sa_mem[0x1000:0x1000 + 3 * 48]), dtype=np.uint8).reshape(3, 48),
            exp_fill_copy,
        )
        np.testing.assert_array_equal(
            np.frombuffer(bytes(sa_mem[0x2000:0x2000 + 6 * 6 * 32]), dtype=np.uint8).reshape(6, 6, 32),
            np.repeat(np.repeat(rsz_src, 3, axis=0), 3, axis=1),
        )

        # B. Rapid `TileEngine` mux switching: GEMM -> DMA_2D_OP (COPY_2D) -> ELEMWISE_ADD -> LUT_ACT -> DMA_2D_OP (RESIZE_NN) -> GEMM
        #    with ZERO `soft_reset` pulses in between and 40% random DMA backpressure!
        cfg = HardwareConfig(tile_m=4, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="CNN")
        sw_caps = CHwCaps(
            abi_version=cfg.abi_version, simd_k=cfg.simd_k, lanes_n=cfg.lanes_n,
            dma_bytes=16, tile_m=cfg.tile_m, tile_n=cfg.tile_n, tile_k=cfg.tile_k,
            num_engines=1, dtype_mask=cfg.dtype_mask, feature_mask=cfg.feature_mask,
        )
        self.lib.litexnn_hal_sw_set_caps(ctypes.byref(sw_caps))

        mem_rtl = bytearray(65536)
        x_g0    = rng.integers(-128, 128, size=(4, 32), dtype=np.int8)
        w_g0    = rng.integers(-64, 64,   size=(16, 32), dtype=np.int8)
        w_g1    = rng.integers(-64, 64,   size=(16, 16), dtype=np.int8)
        mult_g, rsh_g = quantize_multiplier(rng.uniform(0.005, 0.02, size=(16,)))
        epi_g   = b"".join(ChannelEpilogue(int(c * 13 - 50), int(mult_g[c]), int(rsh_g[c])).pack() for c in range(16))
        lut_b   = bytes(((i * 9 + 41) ^ 0x6D) & 0xFF for i in range(256))
        add_rhs = rng.integers(-128, 128, size=(4, 16), dtype=np.int8)
        m_a, r_a = quantize_multiplier(np.array([0.75, 0.55]))
        epi_add = (
            ChannelEpilogue(0, int(m_a[0]), int(r_a[0])).pack() +
            ChannelEpilogue(0, int(m_a[1]), int(r_a[1])).pack() +
            b"\x00" * 40
        )

        mem_rtl[0x0200:0x0200 + x_g0.nbytes]            = x_g0.tobytes()
        mem_rtl[0x0400:0x0400 + 512]                    = pack_tile_weights(w_g0, 8)
        mem_rtl[0x0800:0x0800 + 256]                    = pack_tile_weights(w_g1, 8)
        mem_rtl[0x0C00:0x0C00 + len(epi_g)]             = epi_g
        mem_rtl[0x0E00:0x0F00]                          = lut_b
        mem_rtl[0x1000:0x1000 + add_rhs.nbytes]         = add_rhs.tobytes()
        mem_rtl[0x1200:0x1200 + len(epi_add)]           = epi_add
        mem_sw = AlignedBuffer(65536, bytes(mem_rtl))

        dut  = TileEngine(cfg)
        resp = make_stream_dma_responder(dut, mem_rtl, seed=707, stall_prob=0.40)

        def _run_op(op_mode, *, in_b=0, w_b=0, epi_b=0, out_b=0, in2_b=0, in2_s=0,
                    in_s=16, out_s=16, k_l=16, sp=0, win=0, pad=0):
            yield dut.flags.fields.accum_init.eq(1)
            yield dut.flags.fields.accum_out.eq(1)
            yield dut.flags.fields.per_channel.eq(1)
            yield dut.flags.fields.op_mode.eq(int(op_mode))
            yield dut.flags.fields.in_dtype.eq(int(DType.INT8))
            yield dut.flags.fields.w_dtype.eq(int(DType.INT8))
            yield dut.flags.fields.out_dtype.eq(int(DType.INT8))
            yield dut.flags.fields.m_valid.eq(0)
            yield dut.flags.fields.fused_lut.eq(0)
            yield dut.flags.fields.asym_w_zp.eq(0)
            yield dut.flags.fields.modifier_flag.eq(0)
            yield dut.in_base.storage.eq(in_b)
            yield dut.weight_base.storage.eq(w_b)
            yield dut.epi_base.storage.eq(epi_b)
            yield dut.out_base.storage.eq(out_b)
            yield dut.in2_base.storage.eq(in2_b)
            yield dut.in2_stride.storage.eq(in2_s)
            yield dut.in_row_stride.storage.eq(in_s)
            yield dut.out_row_stride.storage.eq(out_s)
            yield dut.k_len.storage.eq(k_l)
            yield dut.quant_cfg.fields.out_zp.eq(0)
            yield dut.quant_cfg.fields.clamp_min.eq((-128) & 0xFF)
            yield dut.quant_cfg.fields.clamp_max.eq(127)
            yield dut.spatial_cfg.storage.eq(sp)
            yield dut.window_cfg.storage.eq(win)
            yield dut.pad_zp_cfg.storage.eq(pad)
            yield
            yield dut.ctrl.fields.start.eq(1)
            yield
            yield dut.ctrl.fields.start.eq(0)
            yield
            for _ in range(30000):
                if (yield dut.status.fields.done) and not (yield dut.status.fields.busy):
                    break
                yield
            self.assertEqual((yield dut.status.fields.done), 1)
            self.assertEqual((yield dut.status.fields.cfg_err), 0)
            self.assertEqual((yield dut.status.fields.dma_err), 0)
            expected_sel = 1 if op_mode == HWOpMode.DMA_2D_OP else 0
            self.assertEqual((yield dut.dma_mux.sel), expected_sel)

        def tb_chain():
            # 1) GEMM (4x32 @ 32x16 -> 0x4000 [4x16])
            yield from _run_op(HWOpMode.GEMM, in_b=0x0200, w_b=0x0400, epi_b=0x0C00, out_b=0x4000, in_s=32, out_s=16, k_l=32)
            # 2) DMA_2D_OP COPY_2D (0x4000 -> 0x4200, strided 16 -> 32)
            yield from _run_op(HWOpMode.DMA_2D_OP, in_b=0x4000, out_b=0x4200, in_s=16, out_s=32, k_l=16, sp=4, win=int(DMAOpSubMode.COPY_2D))
            # 3) ELEMWISE_ADD (0x4200 [stride 32] + 0x1000 [stride 16] -> 0x4400 [4x16])
            yield from _run_op(HWOpMode.ELEMWISE_ADD, in_b=0x4200, in2_b=0x1000, epi_b=0x1200, out_b=0x4400, in_s=32, in2_s=16, out_s=16, k_l=16, sp=4)
            # 4) LUT_ACT (0x4400 -> 0x4600 [4x16])
            yield from _run_op(HWOpMode.LUT_ACT, in_b=0x4400, out_b=0x4600, in2_s=0x0E00, in_s=16, out_s=16, k_l=16, sp=4)
            # 5) DMA_2D_OP RESIZE_NN ([2,2,16] at 0x4600 -> [4,4,16] at 0x4800)
            yield from _run_op(
                HWOpMode.DMA_2D_OP, in_b=0x4600, out_b=0x4800, in_s=2 * 16, out_s=4 * 16, k_l=16,
                sp=(2 << 16) | 2, win=(2 << 20) | (2 << 16) | int(DMAOpSubMode.RESIZE_NN),
            )
            # 6) Back to GEMM without soft_reset! (first 4 rows of 0x4800 [4x16] @ w_g1 -> 0x4C00 [4x16])
            yield from _run_op(HWOpMode.GEMM, in_b=0x4800, w_b=0x0800, epi_b=0x0C00, out_b=0x4C00, in_s=16, out_s=16, k_l=16)

        run_simulation(dut, [tb_chain(), resp()])

        b = mem_sw.addr
        for td in [
            CTileDesc(
                op_mode=int(HWOpMode.GEMM), in_base=b + 0x0200, weight_base=b + 0x0400, epi_base=b + 0x0C00,
                out_base=b + 0x4000, in_row_stride=32, out_row_stride=16, k_len=32,
                accum_init=1, accum_out=1, per_channel=1, in_dtype=int(DType.INT8), w_dtype=int(DType.INT8),
                clamp_min=-128, clamp_max=127,
            ),
            CTileDesc(
                op_mode=int(HWOpMode.DMA_2D_OP), in_base=b + 0x4000, out_base=b + 0x4200,
                in_row_stride=16, out_row_stride=32, k_len=16, spatial_cfg=4, window_cfg=int(DMAOpSubMode.COPY_2D),
            ),
            CTileDesc(
                op_mode=int(HWOpMode.ELEMWISE_ADD), in_base=b + 0x4200, in2_base=b + 0x1000, epi_base=b + 0x1200,
                out_base=b + 0x4400, in_row_stride=32, in2_stride=16, out_row_stride=16, k_len=16, spatial_cfg=4,
                in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), clamp_min=-128, clamp_max=127,
            ),
            CTileDesc(
                op_mode=int(HWOpMode.LUT_ACT), in_base=b + 0x4400, out_base=b + 0x4600, lut_base=b + 0x0E00,
                in_row_stride=16, out_row_stride=16, k_len=16, spatial_cfg=4,
            ),
            CTileDesc(
                op_mode=int(HWOpMode.DMA_2D_OP), in_base=b + 0x4600, out_base=b + 0x4800,
                in_row_stride=2 * 16, out_row_stride=4 * 16, k_len=16,
                spatial_cfg=(2 << 16) | 2, window_cfg=(2 << 20) | (2 << 16) | int(DMAOpSubMode.RESIZE_NN),
            ),
            CTileDesc(
                op_mode=int(HWOpMode.GEMM), in_base=b + 0x4800, weight_base=b + 0x0800, epi_base=b + 0x0C00,
                out_base=b + 0x4C00, in_row_stride=16, out_row_stride=16, k_len=16,
                accum_init=1, accum_out=1, per_channel=1, in_dtype=int(DType.INT8), w_dtype=int(DType.INT8),
                clamp_min=-128, clamp_max=127,
            ),
        ]:
            self.assertEqual(self.lib.litexnn_hal_run_tile(0, ctypes.byref(td), None, None), LITEXNN_OK)

        for label, off, nbytes in [
            ("Step 1 GEMM",             0x4000, 64),
            ("Step 2 DMA COPY_2D",      0x4200, 4 * 32),
            ("Step 3 ELEMWISE_ADD",     0x4400, 64),
            ("Step 4 LUT_ACT",          0x4600, 64),
            ("Step 5 DMA RESIZE_NN",    0x4800, 4 * 4 * 16),
            ("Step 6 Back-to-GEMM",     0x4C00, 64),
        ]:
            self.assertEqual(bytes(mem_rtl[off:off + nbytes]), mem_sw.read_bytes(nbytes, off), label)


if __name__ == "__main__":
    unittest.main()
