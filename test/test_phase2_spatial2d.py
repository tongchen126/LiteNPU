#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 2 Verification Suite: FEAT_SPATIAL2D (`Spatial2DUnit`: on-the-fly im2col, DWConv, Pool) & ConvTranspose2D."""

import ctypes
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
from migen.fhdl import verilog
from litedram.common import LiteDRAMNativePort

from litexnn.common import (
    SPATIAL_AUX_EXCLUDE_PAD,
    SPATIAL_AUX_GLOBAL_POOL,
    SPATIAL_AUX_POOL_BYPASS,
    SUBFLAG_DECONV_INTERLEAVE,
    ChannelEpilogue,
    DType,
    HWFeature,
    HWOpMode,
    HardwareConfig,
    LayerFlags,
    OpType,
    align_up,
    quantize_multiplier,
)
from litexnn.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
    emulate_single_tile,
    evaluate_graph_ir,
    export_golden_tile_vectors,
    pack_depthwise_weights_to_tiles,
    pack_spatial_im2col_weights_to_tiles,
    quantize_input_nchw_to_nhwc,
)
from litexnn.core import Spatial2DUnit, TileEngine
from litexnn.software import get_host_sources, get_include_dir
from test.test_dma_u5 import _EngineWithDMA, make_litedram_native_model
from test.test_phase1_pointwise import CTileDesc, LITEXNN_ERR_HAL_CFG
from test.test_phase1_verify import (
    _VIVADO_BIN,
    _OnnxQDQBuilder,
    _XSimEngineDMAHarness,
    execute_compiled_hw_layers_on_rtl,
    generate_5_input_distributions,
    make_axi_stream_protocol_monitor,
    pack_flags_word,
    pack_quant_word,
)
from test.test_runtime_u6 import (
    LITEXNN_ERR_HW_CAPS_MISMATCH,
    LITEXNN_OK,
    AlignedBuffer,
    CContext,
    CHwCaps,
    CLayerProf,
    CRunStats,
)


def _pack_win_cfg(
    kh: int,
    kw: int,
    sh: int = 1,
    sw: int = 1,
    dh: int = 1,
    dw: int = 1,
    aux: int = 0,
) -> int:
    return (
        ((kh & 0xF) << 28) |
        ((kw & 0xF) << 24) |
        ((sh & 0xF) << 20) |
        ((sw & 0xF) << 16) |
        ((dh & 0xF) << 12) |
        ((dw & 0xF) << 8)  |
        (aux & 0xFF)
    )


def _pack_pad_zp(pad_t: int, pad_l: int, in_zp: int, in2_zp: int = 0) -> int:
    return (
        ((pad_t & 0xFF) << 24) |
        ((pad_l & 0xFF) << 16) |
        ((in2_zp & 0xFF) << 8) |
        (in_zp & 0xFF)
    )


class TestPhase2Spatial2D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work_root = Path("/tmp/opencode/litexnn/phase2_impl")
        cls.work_root.mkdir(parents=True, exist_ok=True)
        cls._tmpdir = tempfile.TemporaryDirectory(dir=cls.work_root, prefix="unit_")
        cls.work_dir = Path(cls._tmpdir.name)

        cls.so_path = cls.work_dir / "liblitexnn_p2.so"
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

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def setUp(self):
        self.lib.litexnn_hal_sw_reset_default_caps()

    # ----------------------------------------------------------------------------------------------
    # 1. Migen RTL (`TileEngine` + `TensorDMA`) vs C SW HAL vs `GoldenTileEmulator` + Gating
    # ----------------------------------------------------------------------------------------------
    def test_01_rtl_spatial2d_im2col_dwconv_pool_and_feature_gating(self):
        """Verify Migen RTL `Spatial2DUnit` inside `TileEngine + TensorDMA` == C SW HAL == Emulator."""
        rng = np.random.default_rng(20261204)
        cfg = HardwareConfig(
            tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="CNN"
        )
        sw_caps = CHwCaps(
            abi_version=cfg.abi_version, simd_k=cfg.simd_k, lanes_n=cfg.lanes_n,
            dma_bytes=16, tile_m=cfg.tile_m, tile_n=cfg.tile_n, tile_k=cfg.tile_k,
            num_engines=1, dtype_mask=cfg.dtype_mask, feature_mask=cfg.feature_mask,
        )
        self.lib.litexnn_hal_sw_set_caps(ctypes.byref(sw_caps))

        # Verify `Spatial2DUnit` is instantiated ONLY when `HWFeature.SPATIAL2D` is active:
        self.assertIsInstance(TileEngine(cfg).spatial2d, Spatial2DUnit)
        self.assertFalse(hasattr(TileEngine(HardwareConfig(features="POINTWISE")), "spatial2d"))
        self.assertFalse(hasattr(TileEngine(HardwareConfig(features="CORE_BASE")), "spatial2d"))
        self.assertFalse(hasattr(TileEngine(HardwareConfig(features="SEQ_TF")),    "spatial2d"))

        mem_rtl = bytearray(131072)
        mem_sw  = AlignedBuffer(131072)

        lut_a = bytes(((i * 11 + 43) ^ 0x69) & 0xFF for i in range(256))
        mem_rtl[0x0100:0x0200] = lut_a

        # Case 1: `spatial_im2col` 3x3, stride=2, dilation=2, pad=2, C=32 (`c_blocks=2`), UINT8 + asym_w_zp + FUSED_LUT, partial `m_valid=9` (`out_h=3, out_w=3` from `in=6x6`)
        im3_in = rng.integers(0, 256, size=(6, 6, 32), dtype=np.uint8)
        im3_w  = rng.integers(0, 256, size=(16, 3 * 3 * 32), dtype=np.uint8)
        im3_wzp_u8 = rng.integers(90, 165, size=(16,), dtype=np.uint8)
        im3_wzp_s8 = (im3_wzp_u8.astype(np.int32) - 128).astype(np.int8)
        im3_pack, _, im3_kpad = pack_spatial_im2col_weights_to_tiles(
            im3_w.view(np.int8), kh=3, kw=3, c_in_g=32, tile_n=16, tile_k=16, simd_k=8, w_zp_raw=im3_wzp_u8
        )
        self.assertEqual(im3_kpad, 288)
        im3_eb = rng.integers(-6000, 6000, size=(16,), dtype=np.int32)
        im3_m, im3_r = quantize_multiplier(rng.uniform(0.002, 0.015, size=(16,)))
        im3_epi = b"".join(
            ChannelEpilogue(int(im3_eb[c]), int(im3_m[c]), int(im3_r[c]), int(im3_wzp_s8[c])).pack()
            for c in range(16)
        )
        mem_rtl[0x0400:0x0400 + im3_in.nbytes]   = im3_in.tobytes()
        mem_rtl[0x1000:0x1000 + im3_pack.nbytes] = im3_pack.tobytes()
        mem_rtl[0x2400:0x2400 + len(im3_epi)]    = im3_epi

        # Case 2: `spatial_im2col` 5x5, stride=1, dilation=1, pad=1, C=16 (`c_blocks=1`), INT8, `out=3x4` (`m_valid=12` from `in=5x6`)
        im5_in = rng.integers(-128, 128, size=(5, 6, 16), dtype=np.int8)
        im5_w  = rng.integers(-60, 61, size=(16, 5 * 5 * 16), dtype=np.int8)
        im5_pack, _, im5_kpad = pack_spatial_im2col_weights_to_tiles(
            im5_w, kh=5, kw=5, c_in_g=16, tile_n=16, tile_k=16, simd_k=8
        )
        self.assertEqual(im5_kpad, 400)
        im5_eb = rng.integers(-3000, 3000, size=(16,), dtype=np.int32)
        im5_m, im5_r = quantize_multiplier(rng.uniform(0.003, 0.02, size=(16,)))
        im5_epi = b"".join(
            ChannelEpilogue(int(im5_eb[c]), int(im5_m[c]), int(im5_r[c]), 0).pack()
            for c in range(16)
        )
        mem_rtl[0x2800:0x2800 + im5_in.nbytes]   = im5_in.tobytes()
        mem_rtl[0x3000:0x3000 + im5_pack.nbytes] = im5_pack.tobytes()
        mem_rtl[0x4A00:0x4A00 + len(im5_epi)]    = im5_epi

        # Case 3: `DW_CONV` 3x3 (stride=2, pad=1, UINT8 + asym_w_zp + FUSED_LUT) & 5x5 (stride=1, pad=2, INT8)
        dw3_in = rng.integers(0, 256, size=(5, 5, 16), dtype=np.uint8)
        dw3_w  = rng.integers(0, 256, size=(16, 9), dtype=np.uint8)
        dw3_wzp_u8 = rng.integers(95, 160, size=(16,), dtype=np.uint8)
        dw3_wzp_s8 = (dw3_wzp_u8.astype(np.int32) - 128).astype(np.int8)
        dw3_pack, _ = pack_depthwise_weights_to_tiles(dw3_w.view(np.int8), 3, 3, 16, w_zp_raw=dw3_wzp_u8)
        dw3_eb = rng.integers(-1500, 1500, size=(16,), dtype=np.int32)
        dw3_m, dw3_r = quantize_multiplier(rng.uniform(0.008, 0.03, size=(16,)))
        dw3_epi = b"".join(
            ChannelEpilogue(int(dw3_eb[c]), int(dw3_m[c]), int(dw3_r[c]), int(dw3_wzp_s8[c])).pack()
            for c in range(16)
        )

        dw5_in = rng.integers(-128, 128, size=(4, 4, 16), dtype=np.int8)
        dw5_w  = rng.integers(-50, 51, size=(16, 25), dtype=np.int8)
        dw5_pack, _ = pack_depthwise_weights_to_tiles(dw5_w, 5, 5, 16)
        dw5_eb = rng.integers(-1500, 1500, size=(16,), dtype=np.int32)
        dw5_m, dw5_r = quantize_multiplier(rng.uniform(0.006, 0.025, size=(16,)))
        dw5_epi = b"".join(
            ChannelEpilogue(int(dw5_eb[c]), int(dw5_m[c]), int(dw5_r[c]), 0).pack()
            for c in range(16)
        )
        mem_rtl[0x5000:0x5000 + dw3_in.nbytes]   = dw3_in.tobytes()
        mem_rtl[0x5400:0x5400 + dw3_pack.nbytes] = dw3_pack.tobytes()
        mem_rtl[0x5600:0x5600 + len(dw3_epi)]    = dw3_epi
        mem_rtl[0x5800:0x5800 + dw5_in.nbytes]   = dw5_in.tobytes()
        mem_rtl[0x5C00:0x5C00 + dw5_pack.nbytes] = dw5_pack.tobytes()
        mem_rtl[0x6000:0x6000 + len(dw5_epi)]    = dw5_epi

        # Case 4: `MAXPOOL` (2x2 s=2 bypass INT8, and 3x3 s=2 pad=1 rescaled UINT8 + FUSED_LUT)
        # & `AVGPOOL` (2x2 s=2, 3x3 s=2 pad=1 with `count_include_pad=1` and `count_include_pad=0` on INT8 & UINT8)
        mp_res_m, mp_res_r = quantize_multiplier(np.array([0.85]))
        mp_epi = ChannelEpilogue(-120, int(mp_res_m[0]), int(mp_res_r[0])).pack() + b"\x00" * 52

        ap2_m, ap2_r = quantize_multiplier(np.array([1.0 / 4.0]))
        ap2_epi = ChannelEpilogue(-4 * (-10), int(ap2_m[0]), int(ap2_r[0])).pack() + b"\x00" * 52

        ap3_i8_m, ap3_i8_r = quantize_multiplier(np.array([0.92 / 9.0]))
        ap3_i8_epi = ChannelEpilogue(-9 * (-15), int(ap3_i8_m[0]), int(ap3_i8_r[0])).pack() + b"\x00" * 52

        ap3_u8_m, ap3_u8_r = quantize_multiplier(np.array([1.05 / 9.0]))
        ap3_u8_epi = ChannelEpilogue(-9 * 132, int(ap3_u8_m[0]), int(ap3_u8_r[0])).pack() + b"\x00" * 52

        # Case 5: `GLOBAL_AVGPOOL` `7x7` (INT8) and `14x14` (UINT8) and `17x19` (`> 15` arbitrary `in_h x in_w`!)
        gap7_in  = rng.integers(-128, 128, size=(7, 7, 16), dtype=np.int8)
        gap14_in = rng.integers(0, 256, size=(14, 14, 16), dtype=np.uint8)
        gap17_in = rng.integers(-128, 128, size=(17, 19, 16), dtype=np.int8)

        g7_m, g7_r   = quantize_multiplier(np.array([1.0 / 49.0]))
        g14_m, g14_r = quantize_multiplier(np.array([1.0 / 196.0]))
        g17_m, g17_r = quantize_multiplier(np.array([1.0 / (17.0 * 19.0)]))
        gap7_epi  = ChannelEpilogue(-49 * (-5),  int(g7_m[0]),  int(g7_r[0])).pack()  + b"\x00" * 52
        gap14_epi = ChannelEpilogue(-196 * 128,  int(g14_m[0]), int(g14_r[0])).pack() + b"\x00" * 52
        gap17_epi = ChannelEpilogue(-323 * 4,    int(g17_m[0]), int(g17_r[0])).pack() + b"\x00" * 52

        mem_rtl[0x6200:0x6200 + len(mp_epi)]     = mp_epi
        mem_rtl[0x6300:0x6300 + len(ap2_epi)]    = ap2_epi
        mem_rtl[0x6400:0x6400 + len(ap3_i8_epi)] = ap3_i8_epi
        mem_rtl[0x6500:0x6500 + len(ap3_u8_epi)] = ap3_u8_epi
        mem_rtl[0x6600:0x6600 + len(gap7_epi)]   = gap7_epi
        mem_rtl[0x6700:0x6700 + len(gap14_epi)]  = gap14_epi
        mem_rtl[0x6800:0x6800 + len(gap17_epi)]  = gap17_epi
        mem_rtl[0x7000:0x7000 + gap7_in.nbytes]  = gap7_in.tobytes()
        mem_rtl[0x7400:0x7400 + gap14_in.nbytes] = gap14_in.tobytes()
        mem_rtl[0x8200:0x8200 + gap17_in.nbytes] = gap17_in.tobytes()

        ctypes.memmove(mem_sw.addr, bytes(mem_rtl), len(mem_rtl))

        # Job table: (label, out_off, out_bytes, kwargs)
        jobs = [
            ("im2col_3x3_s2_d2_u8_lut", 0x10000, 9 * 16, dict(
                op_mode=HWOpMode.GEMM, spatial_im2col=1, per_channel=1,
                in_b=0x0400, w_b=0x1000, epi_b=0x2400, out_b=0x10000, lut_b=0x0100,
                in_s=32, out_s=16, k_len=288, m_valid=9,
                in_dt=DType.UINT8, w_dt=DType.UINT8, out_dt=DType.UINT8,
                out_zp=128, cmin=5, cmax=250, fused_lut=1, asym_wzp=1,
                sp_cfg=(6 << 16) | 6, win_cfg=_pack_win_cfg(3, 3, 2, 2, 2, 2),
                pad_zp=_pack_pad_zp(2, 2, 124), tcoord=(3 << 16) | 0, in2_raw=2,
            )),
            ("im2col_5x5_s1_p1_i8", 0x10200, 12 * 16, dict(
                op_mode=HWOpMode.GEMM, spatial_im2col=1, per_channel=1,
                in_b=0x2800, w_b=0x3000, epi_b=0x4A00, out_b=0x10200,
                in_s=16, out_s=16, k_len=400, m_valid=12,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=-4, cmin=-120, cmax=120,
                sp_cfg=(5 << 16) | 6, win_cfg=_pack_win_cfg(5, 5, 1, 1, 1, 1),
                pad_zp=_pack_pad_zp(1, 1, -8), tcoord=(4 << 16) | 0, in2_raw=1,
            )),
            ("dwconv_3x3_s2_u8_lut", 0x10400, 9 * 16, dict(
                op_mode=HWOpMode.DW_CONV, per_channel=1,
                in_b=0x5000, w_b=0x5400, epi_b=0x5600, out_b=0x10400, lut_b=0x0100,
                in_s=16, out_s=16, k_len=16, m_valid=9,
                in_dt=DType.UINT8, w_dt=DType.UINT8, out_dt=DType.UINT8,
                out_zp=128, cmin=0, cmax=255, fused_lut=1, asym_wzp=1,
                sp_cfg=(5 << 16) | 5, win_cfg=_pack_win_cfg(3, 3, 2, 2, 1, 1),
                pad_zp=_pack_pad_zp(1, 1, 130), tcoord=(3 << 16) | 0, in2_raw=0,
            )),
            ("dwconv_5x5_s1_p2_i8", 0x10600, 16 * 16, dict(
                op_mode=HWOpMode.DW_CONV, per_channel=1,
                in_b=0x5800, w_b=0x5C00, epi_b=0x6000, out_b=0x10600,
                in_s=16, out_s=16, k_len=16, m_valid=16,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=2, cmin=-128, cmax=127,
                sp_cfg=(4 << 16) | 4, win_cfg=_pack_win_cfg(5, 5, 1, 1, 1, 1),
                pad_zp=_pack_pad_zp(2, 2, -5), tcoord=(4 << 16) | 0, in2_raw=0,
            )),
            ("maxpool_2x2_bypass_i8", 0x10800, 4 * 16, dict(
                op_mode=HWOpMode.MAXPOOL, per_channel=0,
                in_b=0x5800, out_b=0x10800,
                in_s=16, out_s=16, k_len=16, m_valid=4,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=0, cmin=-100, cmax=110,
                sp_cfg=(4 << 16) | 4, win_cfg=_pack_win_cfg(2, 2, 2, 2, 1, 1, SPATIAL_AUX_POOL_BYPASS),
                pad_zp=_pack_pad_zp(0, 0, -128), tcoord=(2 << 16) | 0, in2_raw=0,
            )),
            ("maxpool_3x3_s2_p1_u8_lut", 0x10A00, 9 * 16, dict(
                op_mode=HWOpMode.MAXPOOL, per_channel=0,
                in_b=0x5000, epi_b=0x6200, out_b=0x10A00, lut_b=0x0100,
                in_s=16, out_s=16, k_len=16, m_valid=9,
                in_dt=DType.UINT8, w_dt=DType.INT8, out_dt=DType.UINT8,
                out_zp=125, cmin=0, cmax=255, fused_lut=1,
                sp_cfg=(5 << 16) | 5, win_cfg=_pack_win_cfg(3, 3, 2, 2, 1, 1),
                pad_zp=_pack_pad_zp(1, 1, 120), tcoord=(3 << 16) | 0, in2_raw=0,
            )),
            ("avgpool_2x2_s2_i8", 0x10C00, 4 * 16, dict(
                op_mode=HWOpMode.AVGPOOL, per_channel=0,
                in_b=0x5800, epi_b=0x6300, out_b=0x10C00,
                in_s=16, out_s=16, k_len=16, m_valid=4,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=-10, cmin=-128, cmax=127,
                sp_cfg=(4 << 16) | 4, win_cfg=_pack_win_cfg(2, 2, 2, 2),
                pad_zp=_pack_pad_zp(0, 0, -10), tcoord=(2 << 16) | 0, in2_raw=0,
            )),
            ("avgpool_3x3_incl_pad_i8", 0x10E00, 6 * 16, dict(
                op_mode=HWOpMode.AVGPOOL, per_channel=0,
                in_b=0x2800, epi_b=0x6400, out_b=0x10E00,
                in_s=16, out_s=16, k_len=16, m_valid=6,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=-12, cmin=-128, cmax=127,
                sp_cfg=(5 << 16) | 6, win_cfg=_pack_win_cfg(3, 3, 2, 2, 1, 1, 0),
                pad_zp=_pack_pad_zp(1, 1, -15), tcoord=(3 << 16) | 0, in2_raw=(1 << 16),  # ow_start=1!
            )),
            ("avgpool_3x3_excl_pad_i8", 0x11000, 9 * 16, dict(
                op_mode=HWOpMode.AVGPOOL, per_channel=0,
                in_b=0x2800, epi_b=0x6400, out_b=0x11000,
                in_s=16, out_s=16, k_len=16, m_valid=9,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=-12, cmin=-128, cmax=127,
                sp_cfg=(5 << 16) | 6, win_cfg=_pack_win_cfg(3, 3, 2, 2, 1, 1, SPATIAL_AUX_EXCLUDE_PAD),
                pad_zp=_pack_pad_zp(1, 1, -15), tcoord=(3 << 16) | 0, in2_raw=0,
            )),
            ("avgpool_3x3_excl_pad_u8", 0x11200, 9 * 16, dict(
                op_mode=HWOpMode.AVGPOOL, per_channel=0,
                in_b=0x5000, epi_b=0x6500, out_b=0x11200,
                in_s=16, out_s=16, k_len=16, m_valid=9,
                in_dt=DType.UINT8, w_dt=DType.INT8, out_dt=DType.UINT8,
                out_zp=130, cmin=0, cmax=255,
                sp_cfg=(5 << 16) | 5, win_cfg=_pack_win_cfg(3, 3, 2, 2, 1, 1, SPATIAL_AUX_EXCLUDE_PAD),
                pad_zp=_pack_pad_zp(1, 1, 132), tcoord=(3 << 16) | 0, in2_raw=0,
            )),
            ("global_avgpool_7x7_i8", 0x11400, 1 * 16, dict(
                op_mode=HWOpMode.AVGPOOL, per_channel=0,
                in_b=0x7000, epi_b=0x6600, out_b=0x11400,
                in_s=16, out_s=16, k_len=16, m_valid=1,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=-5, cmin=-128, cmax=127,
                sp_cfg=(7 << 16) | 7, win_cfg=SPATIAL_AUX_GLOBAL_POOL,
                pad_zp=_pack_pad_zp(0, 0, -5), tcoord=(1 << 16) | 0, in2_raw=0,
            )),
            ("global_avgpool_14x14_u8", 0x11600, 1 * 16, dict(
                op_mode=HWOpMode.AVGPOOL, per_channel=0,
                in_b=0x7400, epi_b=0x6700, out_b=0x11600,
                in_s=16, out_s=16, k_len=16, m_valid=1,
                in_dt=DType.UINT8, w_dt=DType.INT8, out_dt=DType.UINT8,
                out_zp=128, cmin=0, cmax=255,
                sp_cfg=(14 << 16) | 14, win_cfg=SPATIAL_AUX_GLOBAL_POOL,
                pad_zp=_pack_pad_zp(0, 0, 128), tcoord=(1 << 16) | 0, in2_raw=0,
            )),
            ("global_avgpool_17x19_i8", 0x11800, 1 * 16, dict(
                op_mode=HWOpMode.AVGPOOL, per_channel=0,
                in_b=0x8200, epi_b=0x6800, out_b=0x11800,
                in_s=16, out_s=16, k_len=16, m_valid=1,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=4, cmin=-128, cmax=127,
                sp_cfg=(17 << 16) | 19, win_cfg=SPATIAL_AUX_GLOBAL_POOL,
                pad_zp=_pack_pad_zp(0, 0, 4), tcoord=(1 << 16) | 0, in2_raw=0,
            )),
        ]

        rd_port = LiteDRAMNativePort("read",  address_width=18, data_width=128)
        wr_port = LiteDRAMNativePort("write", address_width=18, data_width=128)
        dut     = _EngineWithDMA(cfg, rd_port=rd_port, wr_port=wr_port, fifo_depth=16)
        eng     = dut.engine

        def run_rtl_job(kw):
            yield eng.flags.fields.accum_init.eq(1)
            yield eng.flags.fields.accum_out.eq(1)
            yield eng.flags.fields.per_channel.eq(kw.get("per_channel", 1))
            yield eng.flags.fields.op_mode.eq(int(kw["op_mode"]))
            yield eng.flags.fields.in_dtype.eq(int(kw["in_dt"]))
            yield eng.flags.fields.w_dtype.eq(int(kw["w_dt"]))
            yield eng.flags.fields.out_dtype.eq(int(kw["out_dt"]))
            yield eng.flags.fields.m_valid.eq(kw.get("m_valid", 0))
            yield eng.flags.fields.fused_lut.eq(kw.get("fused_lut", 0))
            yield eng.flags.fields.asym_w_zp.eq(kw.get("asym_wzp", 0))
            yield eng.flags.fields.modifier_flag.eq(0)
            yield eng.flags.fields.spatial_im2col.eq(kw.get("spatial_im2col", 0))
            yield eng.in_base.storage.eq(kw.get("in_b", 0))
            yield eng.weight_base.storage.eq(kw.get("w_b", 0))
            yield eng.epi_base.storage.eq(kw.get("epi_b", 0))
            yield eng.out_base.storage.eq(kw["out_b"])
            yield eng.in_row_stride.storage.eq(kw["in_s"])
            yield eng.out_row_stride.storage.eq(kw["out_s"])
            yield eng.k_len.storage.eq(kw["k_len"])
            yield eng.quant_cfg.fields.out_zp.eq(kw["out_zp"] & 0xFF)
            yield eng.quant_cfg.fields.clamp_min.eq(kw["cmin"] & 0xFF)
            yield eng.quant_cfg.fields.clamp_max.eq(kw["cmax"] & 0xFF)
            yield eng.in2_base.storage.eq(kw.get("in2_raw", 0))
            yield eng.in2_stride.storage.eq(kw.get("lut_b", 0))
            yield eng.spatial_cfg.storage.eq(kw["sp_cfg"])
            yield eng.window_cfg.storage.eq(kw["win_cfg"])
            yield eng.pad_zp_cfg.storage.eq(kw["pad_zp"])
            yield eng.tile_coord.storage.eq(kw["tcoord"])
            yield
            yield eng.ctrl.fields.start.eq(1)
            yield
            yield eng.ctrl.fields.start.eq(0)
            yield
            for _ in range(150000):
                if (yield eng.status.fields.done) and not (yield eng.status.fields.busy):
                    break
                yield
            self.assertEqual((yield eng.status.fields.done), 1)
            self.assertEqual((yield eng.status.fields.dma_err), 0)
            self.assertEqual((yield eng.status.fields.cfg_err), 0)

        def tb():
            for _lbl, _off, _len, kw in jobs:
                yield from run_rtl_job(kw)

        run_simulation(
            dut,
            [
                tb(),
                make_litedram_native_model(rd_port, wr_port, mem_rtl, rd_latency=5, seed=2026),
                make_axi_stream_protocol_monitor(eng),
            ],
        )

        # Execute identical jobs through C SW HAL and compare 0-ULP!
        b = mem_sw.addr
        for lbl, out_off, out_len, kw in jobs:
            td = CTileDesc(
                in_base        = b + kw.get("in_b", 0),
                weight_base    = (b + kw["w_b"]) if "w_b" in kw else None,
                epi_base       = (b + kw["epi_b"]) if "epi_b" in kw else None,
                out_base       = b + kw["out_b"],
                lut_base       = (b + kw["lut_b"]) if "lut_b" in kw else None,
                in_row_stride  = kw["in_s"],
                out_row_stride = kw["out_s"],
                k_len          = kw["k_len"],
                spatial_cfg    = kw["sp_cfg"],
                window_cfg     = kw["win_cfg"],
                pad_zp_cfg     = kw["pad_zp"],
                op_mode        = int(kw["op_mode"]),
                accum_init     = 1,
                accum_out      = 1,
                per_channel    = kw.get("per_channel", 1),
                in_dtype       = int(kw["in_dt"]),
                w_dtype        = int(kw["w_dt"]),
                out_dtype      = int(kw["out_dt"]),
                fused_lut      = kw.get("fused_lut", 0),
                asym_w_zp      = kw.get("asym_wzp", 0),
                out_zp         = ctypes.c_int8(kw["out_zp"] & 0xFF).value,
                clamp_min      = ctypes.c_int8(kw["cmin"] & 0xFF).value,
                clamp_max      = ctypes.c_int8(kw["cmax"] & 0xFF).value,
                m_valid        = kw.get("m_valid", 0),
                spatial_im2col = kw.get("spatial_im2col", 0),
                tile_coord     = kw["tcoord"],
                in2_raw_u32    = kw.get("in2_raw", 0),
            )
            self.assertEqual(self.lib.litexnn_hal_run_tile(0, ctypes.byref(td), None, None), LITEXNN_OK, lbl)
            self.assertEqual(
                bytes(mem_rtl[out_off:out_off + out_len]),
                mem_sw.read_bytes(out_len, out_off),
                f"Migen RTL != C SW HAL on {lbl}",
            )

        # Also cross-check `spatial_im2col` against Python `emulate_single_tile`!
        act_im3 = np.zeros((16, 288), dtype=np.uint8)
        for r in range(9):
            oh, ow = r // 3, r % 3
            for kh_i in range(3):
                ih = oh * 2 + kh_i * 2 - 2
                for kw_i in range(3):
                    iw = ow * 2 + kw_i * 2 - 2
                    t_i = kh_i * 3 + kw_i
                    act_im3[r, t_i * 32:(t_i + 1) * 32] = (
                        124 if (ih < 0 or ih >= 6 or iw < 0 or iw >= 6) else im3_in[ih, iw]
                    )
        _, ref_im3 = emulate_single_tile(
            act_im3.view(np.int8), im3_pack[0], im3_epi, 16, 16, 8, True,
            out_zp=128, clamp_min=5, clamp_max=250,
            in_dtype=int(DType.UINT8), w_dtype=int(DType.UINT8), out_dtype=int(DType.UINT8),
            asym_w_zp=True, fused_lut=True, lut_bytes=lut_a,
        )
        self.assertEqual(bytes(mem_rtl[0x10000:0x10000 + 9 * 16]), ref_im3[:9].tobytes())

        # Verify `POINTWISE` and `CORE_BASE` reject all `SPATIAL2D` modes/flags with `cfg_err == 1` & `ERR_HAL_CFG`!
        for feat_name in ("POINTWISE", "CORE_BASE"):
            g_cfg = HardwareConfig(features=feat_name)
            dut_g = TileEngine(g_cfg)

            def tb_gate(d=dut_g):
                for mode, sp_im in [
                    (HWOpMode.GEMM,    1),
                    (HWOpMode.DW_CONV, 0),
                    (HWOpMode.MAXPOOL, 0),
                    (HWOpMode.AVGPOOL, 0),
                ]:
                    yield d.ctrl.fields.soft_reset.eq(1)
                    yield
                    yield d.ctrl.fields.soft_reset.eq(0)
                    yield
                    yield d.k_len.storage.eq(16)
                    yield d.in_row_stride.storage.eq(16)
                    yield d.spatial_cfg.storage.eq((4 << 16) | 4)
                    yield d.window_cfg.storage.eq(_pack_win_cfg(3, 3, 1, 1))
                    yield d.tile_coord.storage.eq((4 << 16) | 0)
                    yield d.in2_base.storage.eq(1)
                    yield d.flags.fields.op_mode.eq(int(mode))
                    yield d.flags.fields.spatial_im2col.eq(sp_im)
                    yield
                    yield d.ctrl.fields.start.eq(1)
                    yield
                    yield d.ctrl.fields.start.eq(0)
                    yield
                    self.assertEqual((yield d.status.fields.cfg_err), 1, f"{feat_name} mode={mode} sp_im={sp_im}")
                    self.assertEqual((yield d.status.fields.done), 1)
                    self.assertEqual((yield d.status.fields.busy), 0)

            run_simulation(dut_g, tb_gate())

            c_caps_g = CHwCaps(
                abi_version=g_cfg.abi_version, simd_k=8, lanes_n=8, dma_bytes=16,
                tile_m=16, tile_n=16, tile_k=16, num_engines=1,
                dtype_mask=g_cfg.dtype_mask, feature_mask=g_cfg.feature_mask,
            )
            self.lib.litexnn_hal_sw_set_caps(ctypes.byref(c_caps_g))
            for mode, sp_im in [(HWOpMode.GEMM, 1), (HWOpMode.DW_CONV, 0), (HWOpMode.MAXPOOL, 0), (HWOpMode.AVGPOOL, 0)]:
                bad_td = CTileDesc(
                    in_base=b, weight_base=b, epi_base=b, out_base=b + 512,
                    in_row_stride=16, out_row_stride=16, k_len=144 if sp_im else 16,
                    spatial_cfg=(4 << 16) | 4, window_cfg=_pack_win_cfg(3, 3, 1, 1),
                    tile_coord=(4 << 16) | 0, in2_raw_u32=1,
                    op_mode=int(mode), spatial_im2col=sp_im,
                    in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                )
                self.assertEqual(
                    self.lib.litexnn_hal_run_tile(0, ctypes.byref(bad_td), None, None),
                    LITEXNN_ERR_HAL_CFG,
                )

    # ----------------------------------------------------------------------------------------------
    # 2. Vivado `xsim` Verilog Co-Simulation Smoke Check (`CNN` Spatial2D + `POINTWISE` Gate)
    # ----------------------------------------------------------------------------------------------
    def test_02_vivado_xsim_spatial2d_smoke(self):
        """Synthesize `TileEngine(CNN)` + `TensorDMA` to Verilog and verify in Vivado `xsim`."""
        xvlog = _VIVADO_BIN / "xvlog"
        xelab = _VIVADO_BIN / "xelab"
        xsim  = _VIVADO_BIN / "xsim"
        if not (xvlog.is_file() and xelab.is_file() and xsim.is_file()):
            self.skipTest("Vivado xsim binaries not installed.")

        xsim_dir = self.work_dir / "xsim_p2"
        xsim_dir.mkdir(parents=True, exist_ok=True)

        cfg_cnn = HardwareConfig(tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="CNN")
        cfg_pw  = HardwareConfig(tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="POINTWISE")

        dut_cnn = _XSimEngineDMAHarness(cfg_cnn, addr_width=16, fifo_depth=16)
        dut_pw  = _XSimEngineDMAHarness(cfg_pw,  addr_width=16, fifo_depth=16)
        v_cnn   = xsim_dir / "xsim_p2_cnn.v"
        v_pw    = xsim_dir / "xsim_p2_pw.v"
        verilog.convert(dut_cnn, ios=dut_cnn.ios(), name="xsim_p2_cnn").write(str(v_cnn))
        verilog.convert(dut_pw,  ios=dut_pw.ios(),  name="xsim_p2_pw").write(str(v_pw))

        rng = np.random.default_rng(7788)
        mem_init = bytearray(65536)

        lut_256 = bytes(((i * 9 + 19) ^ 0xA5) & 0xFF for i in range(256))
        x_u8    = rng.integers(0, 256, size=(6, 6, 16), dtype=np.uint8)
        x_14x14 = rng.integers(-128, 128, size=(14, 14, 16), dtype=np.int8)

        w_im    = rng.integers(0, 256, size=(16, 9 * 16), dtype=np.uint8)
        wzp_u8  = rng.integers(95, 160, size=(16,), dtype=np.uint8)
        wzp_s8  = (wzp_u8.astype(np.int32) - 128).astype(np.int8)
        w_im_p, _, _ = pack_spatial_im2col_weights_to_tiles(
            w_im.view(np.int8), 3, 3, 16, 16, 16, 8, w_zp_raw=wzp_u8
        )
        eb_im   = rng.integers(-4000, 4000, size=(16,), dtype=np.int32)
        m_im, r_im = quantize_multiplier(rng.uniform(0.003, 0.02, size=(16,)))
        epi_im  = b"".join(
            ChannelEpilogue(int(eb_im[c]), int(m_im[c]), int(r_im[c]), int(wzp_s8[c])).pack()
            for c in range(16)
        )

        w_dw    = rng.integers(0, 256, size=(16, 9), dtype=np.uint8)
        w_dw_p, _ = pack_depthwise_weights_to_tiles(w_dw.view(np.int8), 3, 3, 16, w_zp_raw=wzp_u8)

        m_ap, r_ap   = quantize_multiplier(np.array([1.0 / 9.0]))
        epi_ap       = ChannelEpilogue(-9 * 124, int(m_ap[0]), int(r_ap[0])).pack() + b"\x00" * 52
        m_gap, r_gap = quantize_multiplier(np.array([1.0 / 196.0]))
        epi_gap      = ChannelEpilogue(-196 * (-6), int(m_gap[0]), int(r_gap[0])).pack() + b"\x00" * 52

        mem_init[0x0100:0x0200]                    = lut_256
        mem_init[0x0400:0x0400 + x_u8.nbytes]      = x_u8.tobytes()
        mem_init[0x0800:0x0800 + w_im_p.nbytes]    = w_im_p.tobytes()
        mem_init[0x1200:0x1200 + len(epi_im)]      = epi_im
        mem_init[0x1400:0x1400 + w_dw_p.nbytes]    = w_dw_p.tobytes()
        mem_init[0x1600:0x1600 + len(epi_ap)]      = epi_ap
        mem_init[0x1700:0x1700 + len(epi_gap)]     = epi_gap
        mem_init[0x2000:0x2000 + x_14x14.nbytes]   = x_14x14.tobytes()
        mem_init[0x8000:0x10000] = b"\x5A" * (0x10000 - 0x8000)

        init_hex = xsim_dir / "mem_init.hex"
        out_hex  = xsim_dir / "mem_out.hex"
        with open(init_hex, "w", encoding="utf-8") as f:
            for w_idx in range(4096):
                f.write(f"{int.from_bytes(mem_init[w_idx * 16:(w_idx + 1) * 16], 'little'):032x}\n")

        # 5 Spatial2D jobs: (flags, in_b, w_b, epi_b, out_b, in_s, out_s, k_l, quant, in2_b, in2_s, sp, win, pad, tcoord)
        xsim_jobs = [
            # 0: spatial_im2col 3x3 s=2 d=2 pad=2 UINT8 + asym_w_zp + FUSED_LUT, m_valid=9
            (pack_flags_word(op_mode=HWOpMode.GEMM, in_dtype=DType.UINT8, w_dtype=DType.UINT8, out_dtype=DType.UINT8, m_valid=9, fused_lut=1, asym_w_zp=1, spatial_im2col=1),
             0x0400, 0x0800, 0x1200, 0x8000, 16, 16, 144, pack_quant_word(128, 0, 255), 1, 0x0100, (6 << 16) | 6, _pack_win_cfg(3, 3, 2, 2, 2, 2), _pack_pad_zp(2, 2, 124), (3 << 16) | 0),
            # 1: DW_CONV 3x3 s=2 pad=1 UINT8 + asym_w_zp + FUSED_LUT, m_valid=9
            (pack_flags_word(op_mode=HWOpMode.DW_CONV, in_dtype=DType.UINT8, w_dtype=DType.UINT8, out_dtype=DType.UINT8, m_valid=9, fused_lut=1, asym_w_zp=1),
             0x0400, 0x1400, 0x1200, 0x8400, 16, 16, 16, pack_quant_word(128, 0, 255), 0, 0x0100, (6 << 16) | 6, _pack_win_cfg(3, 3, 2, 2, 1, 1), _pack_pad_zp(1, 1, 124), (3 << 16) | 0),
            # 2: MAXPOOL 3x3 s=2 pad=1 bypass UINT8, m_valid=9
            (pack_flags_word(op_mode=HWOpMode.MAXPOOL, per_channel=0, in_dtype=DType.UINT8, w_dtype=DType.INT8, out_dtype=DType.UINT8, m_valid=9),
             0x0400, 0, 0, 0x8800, 16, 16, 16, pack_quant_word(124, 10, 245), 0, 0, (6 << 16) | 6, _pack_win_cfg(3, 3, 2, 2, 1, 1, SPATIAL_AUX_POOL_BYPASS), _pack_pad_zp(1, 1, 124), (3 << 16) | 0),
            # 3: AVGPOOL 3x3 s=2 pad=1 `count_include_pad=0` (`SPATIAL_AUX_EXCLUDE_PAD`), UINT8, m_valid=9
            (pack_flags_word(op_mode=HWOpMode.AVGPOOL, per_channel=0, in_dtype=DType.UINT8, w_dtype=DType.INT8, out_dtype=DType.UINT8, m_valid=9),
             0x0400, 0, 0x1600, 0x8C00, 16, 16, 16, pack_quant_word(124, 0, 255), 0, 0, (6 << 16) | 6, _pack_win_cfg(3, 3, 2, 2, 1, 1, SPATIAL_AUX_EXCLUDE_PAD), _pack_pad_zp(1, 1, 124), (3 << 16) | 0),
            # 4: GLOBAL_AVGPOOL 14x14 INT8, m_valid=1
            (pack_flags_word(op_mode=HWOpMode.AVGPOOL, per_channel=0, in_dtype=DType.INT8, w_dtype=DType.INT8, out_dtype=DType.INT8, m_valid=1),
             0x2000, 0, 0x1700, 0x9000, 16, 16, 16, pack_quant_word(-6, -128, 127), 0, 0, (14 << 16) | 14, SPATIAL_AUX_GLOBAL_POOL, _pack_pad_zp(0, 0, -6), (1 << 16) | 0),
        ]

        job_lines = []
        for idx, jb in enumerate(xsim_jobs):
            for fi, fv in enumerate(jb):
                job_lines.append(f"        jobs[{idx}][{fi}] = 32'h{int(fv) & 0xFFFFFFFF:08x};")
        jobs_sv = "\n".join(job_lines)

        tb_sv_path = xsim_dir / "tb_phase2_xsim.sv"
        tb_sv_path.write_text(f"""`timescale 1ns/1ps
module dram_sim_p2 #(parameter INIT_HEX = "") (
    input  wire         clk, rst,
    input  wire         rd_cmd_valid, output wire rd_cmd_ready, input wire [15:0] rd_cmd_addr,
    output reg          rd_rdata_valid, output reg [127:0] rd_rdata_data,
    input  wire         wr_cmd_valid, output wire wr_cmd_ready, input wire [15:0] wr_cmd_addr,
    input  wire         wr_wdata_valid, output wire wr_wdata_ready, input wire [15:0] wr_wdata_we, input wire [127:0] wr_wdata_data
);
    reg [127:0] mem [0:4095];
    reg [31:0]  lfsr = 32'hFACE_2026;
    reg [15:0]  rd_q [0:63];
    reg [3:0]   rd_l [0:63];
    integer     rh = 0, rt = 0, rc = 0;
    reg [15:0]  wr_q [0:63];
    integer     wh = 0, wt = 0, wc = 0, k;
    initial if (INIT_HEX != "") $readmemh(INIT_HEX, mem);
    assign rd_cmd_ready   = (!rst) && (rc < 60) && (lfsr[0] | lfsr[2]);
    assign wr_cmd_ready   = (!rst) && (wc < 60) && (lfsr[1] | lfsr[4]);
    assign wr_wdata_ready = (!rst) && (wc > 0)  && (lfsr[3] | lfsr[5]);
    always @(posedge clk) begin
        if (rst) begin
            rd_rdata_valid <= 0; rd_rdata_data <= 0;
            rh <= 0; rt <= 0; rc <= 0; wh <= 0; wt <= 0; wc <= 0;
        end else begin
            lfsr <= {{lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]}};
            rd_rdata_valid <= 0;
            for (k = 0; k < rc; k = k + 1)
                if (rd_l[(rh + k) % 64] > 0) rd_l[(rh + k) % 64] <= rd_l[(rh + k) % 64] - 1'b1;
            if (rc > 0 && rd_l[rh] == 0 && (lfsr[6] | lfsr[7])) begin
                rd_rdata_valid <= 1'b1;
                rd_rdata_data  <= mem[rd_q[rh][11:0]];
                rh <= (rh + 1) % 64;
                rc <= rc - 1 + ((rd_cmd_valid && rd_cmd_ready) ? 1 : 0);
            end else if (rd_cmd_valid && rd_cmd_ready) rc <= rc + 1;
            if (rd_cmd_valid && rd_cmd_ready) begin
                rd_q[rt] <= rd_cmd_addr; rd_l[rt] <= 4'd2 + lfsr[9:8]; rt <= (rt + 1) % 64;
            end
            if (wr_cmd_valid && wr_cmd_ready) begin
                wr_q[wt] <= wr_cmd_addr; wt <= (wt + 1) % 64;
            end
            if (wr_wdata_valid && wr_wdata_ready) begin
                for (k = 0; k < 16; k = k + 1)
                    if (wr_wdata_we[k]) mem[wr_q[wh][11:0]][k*8 +: 8] <= wr_wdata_data[k*8 +: 8];
                wh <= (wh + 1) % 64;
            end
            case ({{wr_cmd_valid && wr_cmd_ready, wr_wdata_valid && wr_wdata_ready}})
                2'b10: wc <= wc + 1;
                2'b01: wc <= wc - 1;
                default: ;
            endcase
        end
    end
endmodule

module tb_phase2_xsim;
    reg sys_clk = 0, sys_rst = 1;
    always #5 sys_clk = ~sys_clk;

    reg        c_start = 0, c_srst = 0;
    reg [31:0] c_fl = 0, c_ib = 0, c_wb = 0, c_eb = 0, c_ob = 0, c_is = 0, c_os = 0, c_kl = 0, c_qt = 0;
    reg [31:0] c_i2b = 0, c_i2s = 0, c_sp = 0, c_wn = 0, c_pd = 0, c_tc = 0;
    wire       c_busy, c_done, c_derr, c_cerr;
    wire [31:0] c_fm, c_cy, c_st;
    wire       rc_v, rc_r, rd_v, wc_v, wc_r, wd_v, wd_r;
    wire [15:0] rc_a, wc_a, wd_we;
    wire [127:0] rd_d, wd_d;

    xsim_p2_cnn u_cnn (
        .sys_clk(sys_clk), .sys_rst(sys_rst),
        .cmd_start(c_start), .cmd_soft_reset(c_srst),
        .cfg_flags(c_fl), .cfg_in_base(c_ib), .cfg_w_base(c_wb), .cfg_epi_base(c_eb), .cfg_out_base(c_ob),
        .cfg_in_stride(c_is), .cfg_out_stride(c_os), .cfg_k_len(c_kl), .cfg_quant(c_qt),
        .cfg_in2_base(c_i2b), .cfg_in2_stride(c_i2s), .cfg_spatial(c_sp), .cfg_window(c_wn), .cfg_pad_zp(c_pd), .cfg_tile_coord(c_tc),
        .sts_busy(c_busy), .sts_done(c_done), .sts_dma_err(c_derr), .sts_cfg_err(c_cerr),
        .sts_feat_mask(c_fm), .sts_cycles(c_cy), .sts_stalls(c_st),
        .rd_cmd_valid(rc_v), .rd_cmd_ready(rc_r), .rd_cmd_addr(rc_a), .rd_rdata_valid(rd_v), .rd_rdata_data(rd_d),
        .wr_cmd_valid(wc_v), .wr_cmd_ready(wc_r), .wr_cmd_addr(wc_a), .wr_wdata_valid(wd_v), .wr_wdata_ready(wd_r), .wr_wdata_we(wd_we), .wr_wdata_data(wd_d)
    );
    dram_sim_p2 #(.INIT_HEX("mem_init.hex")) u_dram (
        .clk(sys_clk), .rst(sys_rst),
        .rd_cmd_valid(rc_v), .rd_cmd_ready(rc_r), .rd_cmd_addr(rc_a), .rd_rdata_valid(rd_v), .rd_rdata_data(rd_d),
        .wr_cmd_valid(wc_v), .wr_cmd_ready(wc_r), .wr_cmd_addr(wc_a), .wr_wdata_valid(wd_v), .wr_wdata_ready(wd_r), .wr_wdata_we(wd_we), .wr_wdata_data(wd_d)
    );

    reg        p_start = 0, p_srst = 0;
    reg [31:0] p_fl = 0;
    wire       p_busy, p_done, p_derr, p_cerr;
    wire [31:0] p_fm, p_cy, p_st;
    xsim_p2_pw u_pw (
        .sys_clk(sys_clk), .sys_rst(sys_rst),
        .cmd_start(p_start), .cmd_soft_reset(p_srst), .cfg_flags(p_fl),
        .cfg_in_base(0), .cfg_w_base(0), .cfg_epi_base(0), .cfg_out_base(0),
        .cfg_in_stride(16), .cfg_out_stride(16), .cfg_k_len(16), .cfg_quant(0),
        .cfg_in2_base(1), .cfg_in2_stride(0), .cfg_spatial(32'h00040004), .cfg_window(32'h33110000), .cfg_pad_zp(0), .cfg_tile_coord(32'h00040000),
        .sts_busy(p_busy), .sts_done(p_done), .sts_dma_err(p_derr), .sts_cfg_err(p_cerr),
        .sts_feat_mask(p_fm), .sts_cycles(p_cy), .sts_stalls(p_st),
        .rd_cmd_valid(), .rd_cmd_ready(1'b1), .rd_cmd_addr(), .rd_rdata_valid(1'b0), .rd_rdata_data(128'd0),
        .wr_cmd_valid(), .wr_cmd_ready(1'b1), .wr_cmd_addr(), .wr_wdata_valid(), .wr_wdata_ready(1'b1), .wr_wdata_we(), .wr_wdata_data()
    );

    reg [31:0] jobs [0:{len(xsim_jobs) - 1}][0:14];
    integer j, t;
    initial begin
{jobs_sv}
        repeat (6) @(posedge sys_clk);
        sys_rst <= 0;
        repeat (2) @(posedge sys_clk);
        if (c_fm !== 32'h3 || p_fm !== 32'h1) $fatal(1, "feature_mask mismatch");

        for (j = 0; j < {len(xsim_jobs)}; j = j + 1) begin
            @(posedge sys_clk);
            c_fl <= jobs[j][0]; c_ib <= jobs[j][1]; c_wb <= jobs[j][2]; c_eb <= jobs[j][3]; c_ob <= jobs[j][4];
            c_is <= jobs[j][5]; c_os <= jobs[j][6]; c_kl <= jobs[j][7]; c_qt <= jobs[j][8];
            c_i2b <= jobs[j][9]; c_i2s <= jobs[j][10]; c_sp <= jobs[j][11]; c_wn <= jobs[j][12]; c_pd <= jobs[j][13]; c_tc <= jobs[j][14];
            @(posedge sys_clk); c_start <= 1;
            @(posedge sys_clk); c_start <= 0;
            @(posedge sys_clk);
            t = 0;
            while (!(c_done && !c_busy) && t < 150000) begin @(posedge sys_clk); t = t + 1; end
            if (!c_done || c_busy || c_derr || c_cerr) begin
                $display("FAIL job[%0d] done=%b busy=%b derr=%b cerr=%b t=%0d", j, c_done, c_busy, c_derr, c_cerr, t);
                $fatal(1);
            end
        end

        // Check POINTWISE-only DUT flags cfg_err=1 on DW_CONV and spatial_im2col!
        @(posedge sys_clk);
        p_fl <= 32'h{pack_flags_word(op_mode=HWOpMode.DW_CONV):08x};
        @(posedge sys_clk); p_start <= 1;
        @(posedge sys_clk); p_start <= 0;
        repeat (3) @(posedge sys_clk);
        if (p_cerr !== 1'b1 || p_done !== 1'b1 || p_busy !== 1'b0) $fatal(1, "pw gate dw_conv failed");
        p_srst <= 1; @(posedge sys_clk); p_srst <= 0; @(posedge sys_clk);

        p_fl <= 32'h{pack_flags_word(op_mode=HWOpMode.GEMM, spatial_im2col=1):08x};
        @(posedge sys_clk); p_start <= 1;
        @(posedge sys_clk); p_start <= 0;
        repeat (3) @(posedge sys_clk);
        if (p_cerr !== 1'b1 || p_done !== 1'b1 || p_busy !== 1'b0) $fatal(1, "pw gate spatial_im2col failed");

        $writememh("mem_out.hex", u_dram.mem);
        $display("XSIM_PHASE2_PASS");
        $finish;
    end
endmodule
""", encoding="utf-8")

        env = os.environ.copy()
        env["PATH"] = f"{_VIVADO_BIN}:/root/conda_envs/litexR1/bin:{env.get('PATH', '')}"
        if os.path.isdir("/usr/lib/x86_64-linux-gnu"):
            env["LIBRARY_PATH"] = f"/usr/lib/x86_64-linux-gnu:{env.get('LIBRARY_PATH', '')}".rstrip(":")

        for cmd in [
            [str(xvlog), "-sv", str(v_cnn), str(v_pw), str(tb_sv_path)],
            [str(xelab), "tb_phase2_xsim", "-s", "tb_p2_sim", "-debug", "off"],
            [str(xsim), "tb_p2_sim", "-R"],
        ]:
            proc = subprocess.run(cmd, cwd=str(xsim_dir), env=env, capture_output=True, text=True)
            if proc.returncode != 0:
                self.fail(f"xsim command failed ({cmd[0]}):\n{proc.stdout}\n{proc.stderr}")
            if cmd[0].endswith("xsim"):
                self.assertIn("XSIM_PHASE2_PASS", proc.stdout)

        xsim_mem = bytearray(65536)
        lines = [ln.strip() for ln in out_hex.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("/")]
        for w_idx, hex_w in enumerate(lines[:4096]):
            xsim_mem[w_idx * 16:(w_idx + 1) * 16] = int(hex_w, 16).to_bytes(16, "little")

        # Run the same 5 jobs on C SW HAL and assert 0-ULP vs Vivado `xsim`!
        sw_buf = AlignedBuffer(65536, bytes(mem_init))
        b = sw_buf.addr
        for j_idx, jb in enumerate(xsim_jobs):
            fl, ib, wb, eb, ob, ins, outs, kl, qt, i2b, i2s, sp, wn, pd, tc = jb
            td = CTileDesc(
                in_base=b + ib, weight_base=(b + wb) if wb else None, epi_base=(b + eb) if eb else None,
                out_base=b + ob, lut_base=(b + i2s) if i2s else None,
                in_row_stride=ins, out_row_stride=outs, k_len=kl,
                spatial_cfg=sp, window_cfg=wn, pad_zp_cfg=pd,
                op_mode=(fl >> 3) & 0x1F, accum_init=1, accum_out=1, per_channel=(fl >> 2) & 1,
                in_dtype=(fl >> 8) & 0xF, w_dtype=(fl >> 12) & 0xF, out_dtype=(fl >> 24) & 0xF,
                fused_lut=(fl >> 28) & 1, asym_w_zp=(fl >> 29) & 1,
                out_zp=ctypes.c_int8(qt & 0xFF).value,
                clamp_min=ctypes.c_int8((qt >> 8) & 0xFF).value,
                clamp_max=ctypes.c_int8((qt >> 16) & 0xFF).value,
                m_valid=(fl >> 16) & 0xFF, spatial_im2col=(fl >> 31) & 1,
                tile_coord=tc, in2_raw_u32=i2b,
            )
            self.assertEqual(self.lib.litexnn_hal_run_tile(0, ctypes.byref(td), None, None), LITEXNN_OK)
            m_eff = (fl >> 16) & 0xFF
            nbytes = m_eff * 16
            self.assertEqual(
                bytes(xsim_mem[ob:ob + nbytes]),
                sw_buf.read_bytes(nbytes, ob),
                f"Vivado xsim != C SW HAL on job[{j_idx}]",
            )

    # ----------------------------------------------------------------------------------------------
    # 3. E2E ONNX MobileNetV2 Inverted Residual + C=3 Stem + Dilated + Pool (`CNN` vs `POINTWISE`)
    # ----------------------------------------------------------------------------------------------
    def test_03_e2e_onnx_mobilenetv2_dilated_pool_zero_im2col_and_fallback(self):
        """Verify 0-ULP parity across IR == Emulator == C(CNN) == C(POINTWISE) == RTL with `im2col_cycles == 0`."""
        rng = np.random.default_rng(4242)
        b = _OnnxQDQBuilder("mbv2_spatial2d_e2e")

        in_vi  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 16, 16])
        out_vi = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 8])

        x_dq = b.qdq("x", "in", 0.02, -5)

        # 1. C=3 First-Layer 3x3 Conv (16x16x3 -> 8x8x16, s=2, p=1) + HardSwish (`FUSED_LUT`):
        #    Under `CNN`, compiler inserts 16B channel-align entry PAD and runs Conv with `SPATIAL_IM2COL`!
        w_st = b.weight_dq("stem", rng.integers(-28, 29, size=(16, 3, 3, 3), dtype=np.int8), np.full(16, 0.014, np.float32))
        b_st = b.bias_dq("stem", rng.integers(-50, 51, size=(16,)), 0.02, np.full(16, 0.014, np.float32))
        b.nodes.append(helper.make_node("Conv", [x_dq, w_st, b_st], ["stem_raw"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]))
        stem_dq = b.qdq("stem_raw", "stem", 0.03, 0)
        b.nodes.append(helper.make_node("HardSwish", [stem_dq], ["stem_hs_raw"]))
        stem_hs_dq = b.qdq("stem_hs_raw", "stem_hs", 0.025, -14)

        # 2. MobileNetV2 Inverted Residual Block (`14x14x16 -> 1x1 expand 32 -> 3x3 DWConv 32 + SiLU -> 1x1 project 16 + Add`)
        w_ex = b.weight_dq("exp", rng.integers(-25, 26, size=(32, 16, 1, 1), dtype=np.int8), np.full(32, 0.012, np.float32))
        b.nodes.append(helper.make_node("Conv", [stem_hs_dq, w_ex], ["exp_raw"], kernel_shape=[1, 1]))
        b.nodes.append(helper.make_node("Relu", ["exp_raw"], ["exp_relu"]))
        exp_dq = b.qdq("exp_relu", "exp", 0.024, -128)

        w_dw = b.weight_dq(
            "dw", rng.integers(-30, 31, size=(32, 1, 3, 3), dtype=np.int8),
            rng.uniform(0.010, 0.018, size=(32,)).astype(np.float32),
            rng.integers(-10, 11, size=(32,), dtype=np.int8),  # Asymmetric per-channel `w_zp` on DWConv!
        )
        b.nodes.append(helper.make_node("Conv", [exp_dq, w_dw], ["dw_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=32))
        dw_dq = b.qdq("dw_raw", "dw", 0.03, 0)
        b.nodes.append(helper.make_node("Sigmoid", [dw_dq], ["dw_sig_raw"]))
        dw_sig_dq = b.qdq("dw_sig_raw", "dw_sig", 1.0 / 256.0, -128)
        b.nodes.append(helper.make_node("Mul", [dw_dq, dw_sig_dq], ["dw_silu_raw"]))
        dw_silu_dq = b.qdq("dw_silu_raw", "dw_silu", 0.026, -12)

        w_pr = b.weight_dq("prj", rng.integers(-25, 26, size=(16, 32, 1, 1), dtype=np.int8), np.full(16, 0.013, np.float32))
        b.nodes.append(helper.make_node("Conv", [dw_silu_dq, w_pr], ["prj_raw"], kernel_shape=[1, 1]))
        prj_dq = b.qdq("prj_raw", "prj", 0.03, 0)

        b.nodes.append(helper.make_node("Add", [stem_hs_dq, prj_dq], ["ir_out_raw"]))
        ir_out_dq = b.qdq("ir_out_raw", "ir_out", 0.032, 0)

        # 3. Dilated 3x3 Conv (`dilation=2, pad=2`, 14x14x16 -> 14x14x24, A4 `STRIDED_OUT=32` + `SPATIAL_IM2COL`)
        w_dl = b.weight_dq("dil", rng.integers(-20, 21, size=(24, 16, 3, 3), dtype=np.int8), np.full(24, 0.011, np.float32))
        b.nodes.append(helper.make_node("Conv", [ir_out_dq, w_dl], ["dil_raw"], kernel_shape=[3, 3], dilations=[2, 2], pads=[2, 2, 2, 2]))
        dil_dq = b.qdq("dil_raw", "dil", 0.032, 0)

        # 4. MaxPool (3x3 s=2 p=1: 14x14x24 -> 7x7x24) -> AvgPool (3x3 s=1 p=1 `count_include_pad=0`: 7x7x24 -> 7x7x24)
        #    -> AvgPool (3x3 s=1 p=1 `count_include_pad=1`: 7x7x24 -> 7x7x24) -> GlobalAveragePool (7x7 -> 1x1x24) -> Gemm (24->8)
        b.nodes.append(helper.make_node("MaxPool", [dil_dq], ["mp_raw"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]))
        mp_dq = b.qdq("mp_raw", "mp", 0.032, 0)

        b.nodes.append(helper.make_node("AveragePool", [mp_dq], ["ap0_raw"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], count_include_pad=0))
        ap0_dq = b.qdq("ap0_raw", "ap0", 0.030, -2)

        b.nodes.append(helper.make_node("AveragePool", [ap0_dq], ["ap1_raw"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], count_include_pad=1))
        ap1_dq = b.qdq("ap1_raw", "ap1", 0.030, 0)

        b.nodes.append(helper.make_node("GlobalAveragePool", [ap1_dq], ["gap_raw"]))
        gap_dq = b.qdq("gap_raw", "gap", 0.028, 0)

        b.nodes.append(helper.make_node("Flatten", [gap_dq], ["flat"], axis=1))
        w_fc = b.weight_dq("fc", rng.integers(-30, 31, size=(8, 24), dtype=np.int8), np.full(8, 0.015, np.float32))
        b_fc = b.bias_dq("fc", rng.integers(-40, 41, size=(8,)), 0.028, np.full(8, 0.015, np.float32))
        b.nodes.append(helper.make_node("Gemm", ["flat", w_fc, b_fc], ["logits_raw"], transB=1))
        logits_dq = b.qdq("logits_raw", "logits_q", 0.045, 0)
        b.nodes.append(helper.make_node("Identity", [logits_dq], ["logits"]))

        onnx_path = self.work_dir / "mbv2_spatial2d.onnx"
        model = helper.make_model(
            helper.make_graph(b.nodes, b.graph_name, [in_vi], [out_vi], b.inits),
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=8,
        )
        onnx.save(model, str(onnx_path))
        onnx.checker.check_model(str(onnx_path))

        cfg_cnn = HardwareConfig(features="CNN")
        cfg_pw  = HardwareConfig(features="POINTWISE")

        comp_cnn = compile_onnx_to_package(str(onnx_path), hw_config=cfg_cnn)
        comp_pw  = compile_onnx_to_package(str(onnx_path), hw_config=cfg_pw)

        self.assertEqual(comp_cnn.header.required_features, HWFeature.CNN)
        self.assertEqual(comp_pw.header.required_features,  HWFeature.POINTWISE)

        # Verify zero `IM2COL_NEEDED` on ALL Conv2D layers under `CNN` (including C=3 first-layer stem and dilated Conv)!
        conv_descs_cnn = [d for d in comp_cnn.lowered.layer_descs if d.op_type == int(OpType.CONV2D)]
        self.assertGreaterEqual(len(conv_descs_cnn), 4)
        for d in conv_descs_cnn:
            self.assertFalse(bool(d.flags & int(LayerFlags.IM2COL_NEEDED)))

        # Verify `DW_CONV`, `MAXPOOL2D`, `AVGPOOL2D`, `GLOBAL_AVGPOOL2D` are ALL `HW_ACCELERATED` under `CNN`
        # and CPU fallback (`HW_ACCELERATED == 0`) under `POINTWISE`!
        for sp_op in (OpType.DEPTHWISE_CONV2D, OpType.MAXPOOL2D, OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D):
            cnn_matches = [d for d in comp_cnn.lowered.layer_descs if d.op_type == int(sp_op)]
            pw_matches  = [d for d in comp_pw.lowered.layer_descs  if d.op_type == int(sp_op)]
            self.assertGreaterEqual(len(cnn_matches), 1)
            self.assertTrue(all(bool(d.flags & int(LayerFlags.HW_ACCELERATED)) for d in cnn_matches))
            self.assertTrue(all(not bool(d.flags & int(LayerFlags.HW_ACCELERATED)) for d in pw_matches))

        # Verify `export_golden_tile_vectors` works cleanly on `SPATIAL_IM2COL` Conv layers!
        sp_conv_idx = next(
            i for i, d in enumerate(comp_cnn.lowered.layer_descs)
            if d.op_type == int(OpType.CONV2D) and (d.flags & int(LayerFlags.SPATIAL_IM2COL))
        )
        dummy_q = np.zeros((16, 16, 3), dtype=np.int8)
        vec = export_golden_tile_vectors(comp_cnn.pkg_bytes, dummy_q, layer_idx=sp_conv_idx, m_tile=0, n_tile=0)
        self.assertEqual(vec["act_tile_i8"].shape, (16, comp_cnn.lowered.layer_descs[sp_conv_idx].k_padded))

        # Check `POINTWISE` target rejects `CNN` package with `LITEXNN_ERR_HW_CAPS_MISMATCH`:
        pw_caps = CHwCaps(
            abi_version=2, simd_k=8, lanes_n=8, dma_bytes=16, tile_m=16, tile_n=16, tile_k=16,
            num_engines=1, dtype_mask=cfg_pw.dtype_mask, feature_mask=cfg_pw.feature_mask,
        )
        cnn_buf = AlignedBuffer(len(comp_cnn.pkg_bytes), comp_cnn.pkg_bytes)
        pw_buf  = AlignedBuffer(len(comp_pw.pkg_bytes),  comp_pw.pkg_bytes)
        arn_buf = AlignedBuffer(max(comp_cnn.header.arena_bytes, comp_pw.header.arena_bytes))

        self.lib.litexnn_hal_sw_set_caps(ctypes.byref(pw_caps))
        ctx_pw = CContext()
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx_pw), cnn_buf.addr, len(comp_cnn.pkg_bytes), arn_buf.addr, arn_buf.size),
            LITEXNN_ERR_HW_CAPS_MISMATCH,
        )
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx_pw), pw_buf.addr, len(comp_pw.pkg_bytes), arn_buf.addr, arn_buf.size),
            LITEXNN_OK,
        )

        self.lib.litexnn_hal_sw_reset_default_caps()
        ctx_cnn  = CContext()
        arn_cnn  = AlignedBuffer(comp_cnn.header.arena_bytes)
        prof_cnn = (CLayerProf * 64)()
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx_cnn), cnn_buf.addr, len(comp_cnn.pkg_bytes), arn_cnn.addr, arn_cnn.size),
            LITEXNN_OK,
        )
        self.lib.litexnn_set_layer_prof_buffer(ctypes.byref(ctx_cnn), prof_cnn, 64)

        emu_cnn = GoldenTileEmulator(comp_cnn.pkg_bytes, hw_config=cfg_cnn)
        emu_pw  = GoldenTileEmulator(comp_pw.pkg_bytes,  hw_config=cfg_pw)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

        dists = generate_5_input_distributions((1, 3, 16, 16), 0.02, -5, DType.INT8, seed=808)
        for d_idx, (d_name, x_fp) in enumerate(dists):
            fp_ir, ir_env = evaluate_graph_ir(comp_cnn.graph_ir, x_fp, return_intermediates=True)
            ir_q = ir_env[comp_cnn.graph_ir.output_name].reshape(-1)
            q_in = quantize_input_nchw_to_nhwc(x_fp, 0.02, -5, DType.INT8)

            u3_cnn = emu_cnn.run(q_in).reshape(-1)
            u3_pw  = emu_pw.run(q_in).reshape(-1)

            in_c    = ctypes.create_string_buffer(q_in.tobytes(), q_in.nbytes)
            out_cnn = (ctypes.c_int8 * 8)()
            out_pw  = (ctypes.c_int8 * 8)()

            self.lib.litexnn_hal_sw_reset_default_caps()
            self.assertEqual(self.lib.litexnn_run(ctypes.byref(ctx_cnn), in_c, out_cnn), LITEXNN_OK)
            stats_cnn = CRunStats()
            self.lib.litexnn_get_last_stats(ctypes.byref(ctx_cnn), ctypes.byref(stats_cnn))
            # Every spatial Conv2D ran on `SPATIAL_IM2COL`; only the final 1x24->8 Gemm (`in_c=24`) pads 1 row!
            for li, d in enumerate(comp_cnn.lowered.layer_descs):
                if d.op_type == int(OpType.CONV2D):
                    self.assertEqual(prof_cnn[li].im2col_cycles, 0, f"Conv layer {li} must have im2col_cycles == 0!")

            self.lib.litexnn_hal_sw_set_caps(ctypes.byref(pw_caps))
            self.assertEqual(self.lib.litexnn_run(ctypes.byref(ctx_pw), in_c, out_pw), LITEXNN_OK)

            c_cnn_arr = np.frombuffer(out_cnn, dtype=np.int8).copy()
            c_pw_arr  = np.frombuffer(out_pw,  dtype=np.int8).copy()

            np.testing.assert_array_equal(u3_cnn,    ir_q, f"U3_CNN != IR [{d_name}]")
            np.testing.assert_array_equal(u3_pw,     ir_q, f"U3_PW != IR [{d_name}]")
            np.testing.assert_array_equal(c_cnn_arr, ir_q, f"C_CNN != IR [{d_name}]")
            np.testing.assert_array_equal(c_pw_arr,  ir_q, f"C_PW != IR [{d_name}]")

            ort_fp = sess.run(["logits"], {"x": x_fp})[0].reshape(-1)
            self.assertLessEqual(float(np.max(np.abs(fp_ir.reshape(-1) - ort_fp))), 0.15, f"ORT diff [{d_name}]")

            # On `uniform_rand`, execute ALL `HW_ACCELERATED` layers end-to-end on Migen RTL (`TileEngine + TensorDMA`)!
            if d_idx == 2:
                arn_rtl = bytearray(emu_cnn.header.arena_bytes)
                arn_rtl[emu_cnn.header.input_offset:emu_cnn.header.input_offset + emu_cnn.header.input_bytes] = q_in.reshape(-1).tobytes()
                hw_span: list[int] = []
                for li, ly in enumerate(emu_cnn.layers):
                    if ly.flags & int(LayerFlags.HW_ACCELERATED):
                        hw_span.append(li)
                    else:
                        if hw_span:
                            arn_rtl = execute_compiled_hw_layers_on_rtl(comp_cnn.pkg_bytes, arn_rtl, hw_span, cfg_cnn, seed=300)
                            hw_span = []
                        emu_cnn._execute_layer(arn_rtl, ly)
                if hw_span:
                    arn_rtl = execute_compiled_hw_layers_on_rtl(comp_cnn.pkg_bytes, arn_rtl, hw_span, cfg_cnn, seed=301)
                rtl_out = np.frombuffer(
                    arn_rtl, dtype=np.int8, count=emu_cnn.header.output_bytes, offset=emu_cnn.header.output_offset
                ).copy()
                np.testing.assert_array_equal(rtl_out, ir_q, "End-to-end Migen RTL != GraphIR on MobileNetV2!")

    # ----------------------------------------------------------------------------------------------
    # 4. E2E ONNX `ConvTranspose2D` Upsampling Block (Stride-2 Sub-Pixel, Stride-1, Grouped, UINT8)
    # ----------------------------------------------------------------------------------------------
    def test_04_e2e_onnx_conv_transpose2d_upsampling_and_rtl(self):
        """Verify `ConvTranspose2D` lowering (`subconv + interleave`, `stride=1`, `output_padding`, `group=2`)."""
        rng = np.random.default_rng(5150)
        b = _OnnxQDQBuilder("deconv_upsample_net")

        in_vi  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16, 4, 4])
        out_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16, 16, 16])

        x_dq = b.qdq("x", "in", 0.025, 128, dtype=np.uint8)

        # 1. Stride-2 `ConvTranspose` 4x4, s=2, pad=1 (`4x4x16 -> 8x8x16`, UINT8 + asym `w_zp` + `FUSED_LUT` SiLU):
        #    Must decompose into `HW_ACCELERATED` 2x2 `CONV2D` (`SPATIAL_IM2COL`) + `SUBFLAG_DECONV_INTERLEAVE`!
        w_dc1_s = rng.uniform(0.010, 0.018, size=(16,)).astype(np.float32)
        w_dc1_q = rng.integers(80, 180, size=(16, 16, 4, 4), dtype=np.uint8)
        w_dc1_z = rng.integers(110, 145, size=(16,), dtype=np.uint8)
        wq1 = b.const("dc1_wq", w_dc1_q)
        ws1 = b.const("dc1_ws", w_dc1_s)
        wz1 = b.const("dc1_wz", w_dc1_z)
        b.nodes.append(helper.make_node("DequantizeLinear", [wq1, ws1, wz1], ["dc1_wdq"], axis=1))
        b_dc1 = b.bias_dq("dc1", rng.integers(-60, 61, size=(16,)), 0.025, w_dc1_s)
        b.nodes.append(
            helper.make_node("ConvTranspose", [x_dq, "dc1_wdq", b_dc1], ["dc1_raw"], kernel_shape=[4, 4], strides=[2, 2], pads=[1, 1, 1, 1])
        )
        dc1_dq = b.qdq("dc1_raw", "dc1", 0.032, 128, dtype=np.uint8)
        b.nodes.append(helper.make_node("Sigmoid", [dc1_dq], ["dc1_sig_raw"]))
        dc1_sig_dq = b.qdq("dc1_sig_raw", "dc1_sig", 1.0 / 256.0, 0, dtype=np.uint8)
        b.nodes.append(helper.make_node("Mul", [dc1_dq, dc1_sig_dq], ["dc1_silu_raw"]))
        dc1_silu_dq = b.qdq("dc1_silu_raw", "dc1_silu", 0.028, 120, dtype=np.uint8)

        # 2. Stride-2 `ConvTranspose` 3x3, s=2, pad=1, `output_padding=[1, 1]` (`8x8x16 -> 16x16x16`, zero bias):
        w_dc2_s = np.full(16, 0.014, dtype=np.float32)
        w_dc2_q = rng.integers(-28, 29, size=(16, 16, 3, 3), dtype=np.int8)
        wq2 = b.const("dc2_wq", w_dc2_q)
        ws2 = b.const("dc2_ws", w_dc2_s)
        wz2 = b.const("dc2_wz", np.zeros(16, dtype=np.int8))
        b.nodes.append(helper.make_node("DequantizeLinear", [wq2, ws2, wz2], ["dc2_wdq"], axis=1))
        b.nodes.append(
            helper.make_node(
                "ConvTranspose", [dc1_silu_dq, "dc2_wdq"], ["dc2_raw"],
                kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], output_padding=[1, 1],
            )
        )
        dc2_dq = b.qdq("dc2_raw", "dc2", 0.030, 0, dtype=np.int8)

        # 3. Stride-1 `ConvTranspose` 3x3, s=1, pad=1 (`16x16x16 -> 16x16x16`):
        #    Must lower directly into flipped-kernel `CONV2D` (`HW_ACCELERATED` + `SPATIAL_IM2COL`)!
        w_dc3_s = np.full(16, 0.013, dtype=np.float32)
        w_dc3_q = rng.integers(-25, 26, size=(16, 16, 3, 3), dtype=np.int8)
        wq3 = b.const("dc3_wq", w_dc3_q)
        ws3 = b.const("dc3_ws", w_dc3_s)
        wz3 = b.const("dc3_wz", np.zeros(16, dtype=np.int8))
        b.nodes.append(helper.make_node("DequantizeLinear", [wq3, ws3, wz3], ["dc3_wdq"], axis=1))
        b.nodes.append(
            helper.make_node("ConvTranspose", [dc2_dq, "dc3_wdq"], ["dc3_raw"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1])
        )
        dc3_dq = b.qdq("dc3_raw", "dc3", 0.032, 0, dtype=np.int8)

        # 4. Grouped `ConvTranspose` (`group=2`, 3x3, s=1, pad=1, `16x16x16 -> 16x16x16`):
        #    Exercises direct `OpType.CONV_TRANSPOSE2D` path!
        w_dc4_s = np.full(8, 0.015, dtype=np.float32)
        w_dc4_q = rng.integers(-25, 26, size=(16, 8, 3, 3), dtype=np.int8)
        wq4 = b.const("dc4_wq", w_dc4_q)
        ws4 = b.const("dc4_ws", w_dc4_s)
        wz4 = b.const("dc4_wz", np.zeros(8, dtype=np.int8))
        b.nodes.append(helper.make_node("DequantizeLinear", [wq4, ws4, wz4], ["dc4_wdq"], axis=1))
        b.nodes.append(
            helper.make_node("ConvTranspose", [dc3_dq, "dc4_wdq"], ["dc4_raw"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], group=2)
        )
        y_dq = b.qdq("dc4_raw", "y_q", 0.035, 0, dtype=np.int8)
        b.nodes.append(helper.make_node("Identity", [y_dq], ["y"]))

        onnx_path = self.work_dir / "deconv_upsample.onnx"
        model = helper.make_model(
            helper.make_graph(b.nodes, b.graph_name, [in_vi], [out_vi], b.inits),
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=8,
        )
        onnx.save(model, str(onnx_path))
        onnx.checker.check_model(str(onnx_path))

        cfg_cnn = HardwareConfig(features="CNN")
        comp = compile_onnx_to_package(str(onnx_path), hw_config=cfg_cnn)
        descs = comp.lowered.layer_descs

        # Confirm dc1 & dc2 lowered into `HW_ACCELERATED CONV2D (SPATIAL_IM2COL)` + `SUBFLAG_DECONV_INTERLEAVE`,
        # dc3 lowered into single `HW_ACCELERATED CONV2D (SPATIAL_IM2COL)`, and dc4 kept `CONV_TRANSPOSE2D`!
        hw_sp_convs = [d for d in descs if d.op_type == int(OpType.CONV2D) and (d.flags & int(LayerFlags.SPATIAL_IM2COL))]
        interleaves = [d for d in descs if d.op_type == int(OpType.CONV_TRANSPOSE2D) and (d.reserved5 & SUBFLAG_DECONV_INTERLEAVE)]
        direct_deconvs = [d for d in descs if d.op_type == int(OpType.CONV_TRANSPOSE2D) and not (d.reserved5 & SUBFLAG_DECONV_INTERLEAVE)]
        self.assertEqual(len(hw_sp_convs), 3)
        self.assertEqual(len(interleaves), 2)
        self.assertEqual(len(direct_deconvs), 1)

        emu = GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg_cnn)
        pkg_buf = AlignedBuffer(len(comp.pkg_bytes), comp.pkg_bytes)
        arn_buf = AlignedBuffer(comp.header.arena_bytes)
        ctx = CContext()
        self.lib.litexnn_hal_sw_reset_default_caps()
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), pkg_buf.addr, len(comp.pkg_bytes), arn_buf.addr, arn_buf.size),
            LITEXNN_OK,
        )

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

        dists = generate_5_input_distributions((1, 16, 4, 4), 0.025, 128, DType.UINT8, seed=909)
        for d_idx, (d_name, x_fp) in enumerate(dists):
            fp_ir, ir_env = evaluate_graph_ir(comp.graph_ir, x_fp, return_intermediates=True)
            ir_q = ir_env[comp.graph_ir.output_name].reshape(-1)
            q_in = quantize_input_nchw_to_nhwc(x_fp, 0.025, 128, DType.UINT8)

            u3_q = emu.run(q_in).reshape(-1)
            out_c = (ctypes.c_int8 * comp.header.output_bytes)()
            self.assertEqual(
                self.lib.litexnn_run(ctypes.byref(ctx), ctypes.create_string_buffer(q_in.tobytes(), q_in.nbytes), out_c),
                LITEXNN_OK,
            )
            c_q = np.frombuffer(out_c, dtype=np.int8).copy()

            np.testing.assert_array_equal(u3_q, ir_q, f"Deconv U3 != IR [{d_name}]")
            np.testing.assert_array_equal(c_q,  ir_q, f"Deconv C != IR [{d_name}]")

            ort_fp = sess.run(["y"], {"x": x_fp.astype(np.float32)})[0]
            self.assertLessEqual(float(np.max(np.abs(fp_ir - ort_fp))), 0.16, f"Deconv ORT diff [{d_name}]")

            # Also run all HW sub-conv layers on Migen RTL for `uniform_rand`!
            if d_idx == 2:
                arn_rtl = bytearray(emu.header.arena_bytes)
                arn_rtl[emu.header.input_offset:emu.header.input_offset + emu.header.input_bytes] = q_in.reshape(-1).tobytes()
                for li, ly in enumerate(emu.layers):
                    if ly.flags & int(LayerFlags.HW_ACCELERATED):
                        arn_rtl = execute_compiled_hw_layers_on_rtl(comp.pkg_bytes, arn_rtl, [li], cfg_cnn, seed=500 + li)
                    else:
                        emu._execute_layer(arn_rtl, ly)
                rtl_q = np.frombuffer(
                    arn_rtl, dtype=np.int8, count=emu.header.output_bytes, offset=emu.header.output_offset
                ).copy()
                np.testing.assert_array_equal(rtl_q, ir_q, "Deconv Migen RTL != IR!")


if __name__ == "__main__":
    unittest.main()
