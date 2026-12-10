#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Canonical Migen RTL + AXI-Stream backpressure tests for Pointwise, DMA2D, Spatial2D, Transformer & LowBit units."""

import ctypes
from pathlib import Path
import tempfile
import unittest

import numpy as np
from migen import Module, Signal, run_simulation

from litenpu.common import (
    ChannelEpilogue,
    DMAOpSubMode,
    DType,
    HWFeature,
    HWOpMode,
    HardwareConfig,
    compute_norm_epilogue_params,
    get_build_dir,
    pack_norm_epilogue_records,
    quantize_multiplier,
)
from litenpu.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
    export_golden_tile_vectors,
    quantize_input_sequence,
)
from litenpu.core import DMA2DOpEngine, DMAStreamMux
from test.harness import (
    LITENPU_OK,
    AlignedBuffer,
    CTileDesc,
    EngineDMAHarness,
    HostCSWRuntime,
    MigenRTLRunner,
    assert_0ulp_byte_exact,
    build_parametric_gemm_onnx,
    build_parametric_pointwise_dma_onnx,
    build_parametric_spatial2d_onnx,
    generate_distribution_sample,
    make_native_dram_sim_model,
    pack_flags_word,
    pack_quant_word,
    quantize_for_graph,
    run_ir_reference,
)
from test.test_core_u4 import make_stream_dma_responder


class TestCoreSubenginesRTL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = get_build_dir("harness")
        base.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(dir=base, prefix="subengines_rtl_")
        cls.work_dir = Path(cls._tmp.name)
        cls.c_sw  = HostCSWRuntime(cls.work_dir)
        cls.migen = MigenRTLRunner(cls.work_dir, stall_prob=0.25)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_01_standalone_dma2d_subengine_and_mux_bounds(self):
        """Verify standalone `DMAStreamMux` + `DMA2DOpEngine` (`FILL_CONST`, `COPY_2D`, `RESIZE_NN`, `cfg_ok`) under 45% stalls."""
        rng = np.random.default_rng(20261206)

        class _MuxSubengineDUT(Module):
            def __init__(self):
                self.cfg                = HardwareConfig(tile_m=4, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128)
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

        dut     = _MuxSubengineDUT()
        mem     = bytearray(16384)
        src_blk = rng.integers(0, 256, size=(3, 32), dtype=np.uint8)
        rsz_src = rng.integers(0, 256, size=(2, 2, 32), dtype=np.uint8)
        mem[0x0200 : 0x0200 + src_blk.nbytes] = src_blk.tobytes()
        mem[0x0400 : 0x0400 + rsz_src.nbytes] = rsz_src.tobytes()
        resp = make_stream_dma_responder(dut, mem, seed=313, stall_prob=0.45)

        def _kick(in_b, out_b, in_s, out_s, rbytes, sp, win, fill=0):
            d = dut.dma_ops
            yield dut.mux.sel_next.eq(1)
            yield dut.mux.sel_we.eq(1)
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
            yield dut.mux.sel_we.eq(0)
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

        def tb():
            yield from _kick(0, 0x1000, 0, 48, 48, 3, int(DMAOpSubMode.FILL_CONST), fill=0x7E)
            yield from _kick(0x0200, 0x1000 + 16, 32, 48, 32, 3, int(DMAOpSubMode.COPY_2D))
            yield from _kick(
                0x0400, 0x2000, 2 * 32, 6 * 32, 32,
                (2 << 16) | 2, (3 << 20) | (3 << 16) | int(DMAOpSubMode.RESIZE_NN),
            )
            # C=80 > max_pixel_bytes=64 must report cfg_ok == 0.
            yield dut.dma_ops.row_bytes.eq(80)
            yield dut.dma_ops.spatial_cfg.eq((2 << 16) | 2)
            yield dut.dma_ops.window_cfg.eq((2 << 20) | (2 << 16) | int(DMAOpSubMode.RESIZE_NN))
            yield
            self.assertEqual((yield dut.dma_ops.cfg_ok), 0)

        run_simulation(dut, [tb(), resp()])

        exp_fc = np.full((3, 48), 0x7E, dtype=np.uint8)
        exp_fc[:, 16:48] = src_blk
        np.testing.assert_array_equal(
            np.frombuffer(bytes(mem[0x1000 : 0x1000 + 3 * 48]), dtype=np.uint8).reshape(3, 48), exp_fc
        )
        np.testing.assert_array_equal(
            np.frombuffer(bytes(mem[0x2000 : 0x2000 + 6 * 6 * 32]), dtype=np.uint8).reshape(6, 6, 32),
            np.repeat(np.repeat(rsz_src, 3, axis=0), 3, axis=1),
        )

    def test_02_pointwise_and_spatial2d_end_to_end_migen_rtl_with_protocol_monitor(self):
        """Verify Migen RTL `CNN` (`Pointwise` + `DMA2DOp` + `Spatial2D`) matches IR/C-SW 0-ULP with AXI-Stream monitor."""
        cfg   = HardwareConfig(tile_m=4, tile_n=8, tile_k=8, simd_k=4, lanes_n=4, dma_bus_width=64, features=HWFeature.CNN)
        model = build_parametric_spatial2d_onnx(
            in_c=3, in_h=4, in_w=4, dw_c=8, dil_c=8, out_classes=4, act_dtype=DType.UINT8, seed=52
        )
        compiled = compile_onnx_to_package(model, hw_config=cfg)
        sample   = generate_distribution_sample(
            "checkerboard",
            tuple(compiled.graph_ir.input_nchw_shape),
            compiled.graph_ir.input_scale,
            compiled.graph_ir.input_zp,
            compiled.graph_ir.input_dtype,
            seed=601,
        )
        ir_q, _        = run_ir_reference(compiled, sample.x_fp32)
        q_in           = quantize_for_graph(compiled.graph_ir, sample.x_fp32)
        rtl_q, rtl_met = self.migen.run_package(compiled.pkg_bytes, q_in, cfg, seed=0x4411)
        self.assertGreater(rtl_met["dispatched_tiles"], 4)
        assert_0ulp_byte_exact(
            ir_q, rtl_q,
            model_name="sp2d_u8", features_expr=cfg.features_expr,
            sample_name="checkerboard", ref_tier="ir", got_tier="migen_sim", telemetry=rtl_met,
        )

        # Also exercise standalone `LUT_ACT` and `ELEMWISE_MUL + BROADCAST_IN2` directly on the same `CNN` engine:
        rng     = np.random.default_rng(707)
        mem_rtl = bytearray(0x4000)
        lut_256 = bytes(((i * 5 + 17) ^ 0x3C) & 0xFF for i in range(256))
        src_u8  = rng.integers(0, 256, size=(3, 16), dtype=np.uint8)
        mul_s2  = rng.integers(-128, 128, size=(1, 16), dtype=np.int8)
        m_mul, r_mul = quantize_multiplier(np.array([0.015]))
        epi_mul = ChannelEpilogue(0, int(m_mul[0]), int(r_mul[0])).pack().ljust(64, b"\x00")

        mem_rtl[0x0100:0x0200]                 = lut_256
        mem_rtl[0x0400:0x0400 + src_u8.nbytes] = src_u8.tobytes()
        mem_rtl[0x0600:0x0600 + mul_s2.nbytes] = mul_s2.tobytes()
        mem_rtl[0x0800:0x0840]                 = epi_mul
        mem_sw = AlignedBuffer(len(mem_rtl), bytes(mem_rtl))
        b_addr = mem_sw.addr

        pw_jobs = [
            ("lut_act", 0x1000, 48,
             (pack_flags_word(op_mode=HWOpMode.LUT_ACT, per_channel=1),
              0x0400, 0, 0, 0x1000, 16, 16, 16, 0, 0, 0x0100, 3, 0, 0, 0),
             dict(op_mode=int(HWOpMode.LUT_ACT), in_base=b_addr + 0x0400, out_base=b_addr + 0x1000, lut_base=b_addr + 0x0100,
                  in_row_stride=16, out_row_stride=16, k_len=16, spatial_cfg=3)),
            ("elemwise_mul_bcast", 0x1200, 48,
             (pack_flags_word(op_mode=HWOpMode.ELEMWISE_MUL, per_channel=1, modifier_flag=1, in_dtype=DType.UINT8, w_dtype=DType.INT8, out_dtype=DType.INT8),
              0x0400, 0, 0x0800, 0x1200, 16, 16, 16, pack_quant_word(-5, -120, 120), 0x0600, 16, 3, 0, (120 & 0xFF) | (((-7) & 0xFF) << 8), 0),
             dict(op_mode=int(HWOpMode.ELEMWISE_MUL), in_base=b_addr + 0x0400, in2_base=b_addr + 0x0600, epi_base=b_addr + 0x0800,
                  out_base=b_addr + 0x1200, in_row_stride=16, in2_stride=16, out_row_stride=16, k_len=16, spatial_cfg=3,
                  in_dtype=int(DType.UINT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                  modifier_flag=1, out_zp=-5, clamp_min=-120, clamp_max=120, pad_zp_cfg=(120 & 0xFF) | (((-7) & 0xFF) << 8))),
        ]
        out_rtl, _, _ = self.migen.run_jobs_direct(cfg, mem_rtl, [j[3] for j in pw_jobs], seed=0x1234, stall_prob=0.25)
        for lbl, off, length, _jb, sw_kw in pw_jobs:
            rc, _, _ = self.c_sw.run_tile(CTileDesc(**sw_kw), cfg=cfg)
            self.assertEqual(rc, LITENPU_OK, lbl)
            self.assertEqual(bytes(out_rtl[off : off + length]), mem_sw.read_bytes(length, off), lbl)

    def test_03_transformer_transpose_bmm_and_norm_reduce_migen_rtl(self):
        """Verify `SEQ_TF` `BMM_DYN` (transB=0/1 + FUSED_LUT), `TRANSPOSE_2D`, `ROW_SOFTMAX`, `LAYERNORM` & `RMSNORM` in Migen RTL."""
        rng = np.random.default_rng(20261205)
        cfg = HardwareConfig(tile_m=4, tile_n=4, tile_k=4, simd_k=4, lanes_n=4, dma_bus_width=32, features=HWFeature.SEQ_TF)

        mem_rtl = bytearray(0x8000)
        lut_u8  = bytes(((255 - i) ^ 0x3C) & 0xFF for i in range(256))
        mem_rtl[0x0100:0x0200] = lut_u8

        a_i8 = rng.integers(-120, 120, size=(3, 4), dtype=np.int8)
        b_i8 = rng.integers(-120, 120, size=(3, 4), dtype=np.int8)
        m0, r0 = quantize_multiplier(0.025)
        epi_bmm0 = ChannelEpilogue(4 * (-9) * 14 + 45, int(m0), int(r0), 0).pack().ljust(64, b"\x00")
        mem_rtl[0x0400 : 0x0400 + a_i8.nbytes]   = a_i8.tobytes()
        mem_rtl[0x0800 : 0x0800 + b_i8.nbytes]   = b_i8.tobytes()
        mem_rtl[0x0C00 : 0x0C00 + len(epi_bmm0)] = epi_bmm0

        a_u8  = rng.integers(0, 256, size=(3, 4), dtype=np.uint8)
        b_u8  = rng.integers(0, 256, size=(3, 4), dtype=np.uint8)
        zpa_s = int(np.uint8(121 ^ 0x80).view(np.int8))
        zpb_s = int(np.uint8(136 ^ 0x80).view(np.int8))
        mu, ru = quantize_multiplier(rng.uniform(0.01, 0.03, size=(4,)))
        epi_bmm1 = b"".join(ChannelEpilogue(4 * zpa_s * zpb_s + c * 11, int(mu[c]), int(ru[c]), 0).pack() for c in range(4))
        mem_rtl[0x1000 : 0x1000 + a_u8.nbytes]   = a_u8.tobytes()
        mem_rtl[0x1400 : 0x1400 + b_u8.nbytes]   = b_u8.tobytes()
        mem_rtl[0x1800 : 0x1800 + len(epi_bmm1)] = epi_bmm1

        tr_in = rng.integers(-128, 128, size=(3, 4), dtype=np.int8)
        mem_rtl[0x2000 : 0x2000 + tr_in.nbytes] = tr_in.tobytes()

        seq_row = rng.integers(-128, 128, size=(1, 4), dtype=np.int8)
        mem_rtl[0x2400 : 0x2400 + seq_row.nbytes] = seq_row.tobytes()

        sm_m, sm_r = quantize_multiplier(0.075 * 32.0)
        epi_sm = ChannelEpilogue(int(round(256.0 * 65536.0)), int(sm_m), int(sm_r), 0).pack().ljust(64, b"\x00")
        mem_rtl[0x2800 : 0x2800 + len(epi_sm)] = epi_sm

        ln_eps, ln_g, ln_b = compute_norm_epilogue_params(0.045, 0.038, 1e-5, rng.uniform(0.5, 1.8, 3), rng.uniform(-0.4, 0.4, 3), num_channels=3)
        epi_ln  = pack_norm_epilogue_records(ln_eps, ln_g, ln_b, per_channel=True, align=64)
        epi_rms = pack_norm_epilogue_records(ln_eps, ln_g, None, per_channel=True, align=64)
        mem_rtl[0x3000 : 0x3000 + len(epi_ln)]  = epi_ln
        mem_rtl[0x3400 : 0x3400 + len(epi_rms)] = epi_rms

        mem_sw = AlignedBuffer(len(mem_rtl), bytes(mem_rtl))
        b_addr = mem_sw.addr

        specs = [
            ("bmm_i8_tb0", 0x4000, 12,
             (pack_flags_word(op_mode=HWOpMode.BMM_DYN, per_channel=0, m_valid=3),
              0x0400, 0, 0x0C00, 0x4000, 4, 4, 4, pack_quant_word(-3, -128, 127), 0x0800, 4, 3, 0, ((14 & 0xFF) << 8) | ((-9) & 0xFF), 3),
             dict(op_mode=int(HWOpMode.BMM_DYN), in_base=b_addr + 0x0400, in2_base=b_addr + 0x0800, epi_base=b_addr + 0x0C00, out_base=b_addr + 0x4000,
                  in_row_stride=4, in2_stride=4, out_row_stride=4, k_len=4, accum_init=1, accum_out=1, in_dtype=int(DType.INT8), w_dtype=int(DType.INT8),
                  out_dtype=int(DType.INT8), m_valid=3, out_zp=-3, clamp_min=-128, clamp_max=127, spatial_cfg=3, pad_zp_cfg=((14 & 0xFF) << 8) | ((-9) & 0xFF), tile_coord=3)),
            ("bmm_u8_tb1_lut", 0x4200, 12,
             (pack_flags_word(op_mode=HWOpMode.BMM_DYN, per_channel=1, modifier_flag=1, fused_lut=1, m_valid=3, in_dtype=DType.UINT8, w_dtype=DType.UINT8, out_dtype=DType.UINT8),
              0x1000, 0x0100, 0x1800, 0x4200, 4, 4, 4, pack_quant_word(128, 5, 250), 0x1400, 4, 3, 0, (136 << 8) | 121, 3),
             dict(op_mode=int(HWOpMode.BMM_DYN), in_base=b_addr + 0x1000, in2_base=b_addr + 0x1400, weight_base=b_addr + 0x0100, lut_base=b_addr + 0x0100,
                  epi_base=b_addr + 0x1800, out_base=b_addr + 0x4200, in_row_stride=4, in2_stride=4, out_row_stride=4, k_len=4, accum_init=1, accum_out=1,
                  per_channel=1, modifier_flag=1, fused_lut=1, in_dtype=int(DType.UINT8), w_dtype=int(DType.UINT8), out_dtype=int(DType.UINT8),
                  m_valid=3, out_zp=ctypes.c_int8(128).value, clamp_min=5, clamp_max=ctypes.c_int8(250).value, spatial_cfg=3, pad_zp_cfg=(136 << 8) | 121, tile_coord=3)),
            ("transpose_mat2d", 0x4400, 12,
             (pack_flags_word(op_mode=HWOpMode.TRANSPOSE_2D, per_channel=0, m_valid=3),
              0x2000, 0, 0, 0x4400, 4, 4, 4, pack_quant_word(0, -128, 127), 0, 0, 0, 0, (-7) & 0xFF, 3),
             dict(op_mode=int(HWOpMode.TRANSPOSE_2D), in_base=b_addr + 0x2000, out_base=b_addr + 0x4400, in_row_stride=4, out_row_stride=4, k_len=4,
                  accum_init=1, accum_out=1, in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8), m_valid=3,
                  clamp_min=-128, clamp_max=127, pad_zp_cfg=(-7) & 0xFF, tile_coord=3)),
            ("row_softmax_c3", 0x4600, 4,
             (pack_flags_word(op_mode=HWOpMode.ROW_SOFTMAX, per_channel=0),
              0x2400, 0, 0x2800, 0x4600, 4, 4, 4, pack_quant_word(-128, -128, 127), 0, 0, (3 << 16) | 1, 0, 0, 0),
             dict(op_mode=int(HWOpMode.ROW_SOFTMAX), in_base=b_addr + 0x2400, epi_base=b_addr + 0x2800, out_base=b_addr + 0x4600,
                  in_row_stride=4, out_row_stride=4, k_len=4, accum_init=1, accum_out=1, in_dtype=int(DType.INT8), w_dtype=int(DType.INT8),
                  out_dtype=int(DType.INT8), out_zp=-128, clamp_min=-128, clamp_max=127, spatial_cfg=(3 << 16) | 1)),
            ("layernorm_c3", 0x4800, 4,
             (pack_flags_word(op_mode=HWOpMode.LAYERNORM, per_channel=1),
              0x2400, 0, 0x3000, 0x4800, 4, 4, 4, pack_quant_word(3, -120, 120), 0, 0, (3 << 16) | 1, 0, (-4) & 0xFF, 0),
             dict(op_mode=int(HWOpMode.LAYERNORM), in_base=b_addr + 0x2400, epi_base=b_addr + 0x3000, out_base=b_addr + 0x4800,
                  in_row_stride=4, out_row_stride=4, k_len=4, accum_init=1, accum_out=1, per_channel=1, in_dtype=int(DType.INT8),
                  w_dtype=int(DType.INT8), out_dtype=int(DType.INT8), out_zp=3, clamp_min=-120, clamp_max=120, spatial_cfg=(3 << 16) | 1, pad_zp_cfg=(-4) & 0xFF)),
            ("rmsnorm_c3", 0x4A00, 4,
             (pack_flags_word(op_mode=HWOpMode.RMSNORM, per_channel=1),
              0x2400, 0, 0x3400, 0x4A00, 4, 4, 4, pack_quant_word(-2, -128, 127), 0, 0, (3 << 16) | 1, 0, (-4) & 0xFF, 0),
             dict(op_mode=int(HWOpMode.RMSNORM), in_base=b_addr + 0x2400, epi_base=b_addr + 0x3400, out_base=b_addr + 0x4A00,
                  in_row_stride=4, out_row_stride=4, k_len=4, accum_init=1, accum_out=1, per_channel=1, in_dtype=int(DType.INT8),
                  w_dtype=int(DType.INT8), out_dtype=int(DType.INT8), out_zp=-2, clamp_min=-128, clamp_max=127, spatial_cfg=(3 << 16) | 1, pad_zp_cfg=(-4) & 0xFF)),
        ]

        out_rtl, _, _ = self.migen.run_jobs_direct(cfg, mem_rtl, [s[3] for s in specs], seed=0x55AA, stall_prob=0.20)
        for lbl, off, length, _jb, sw_kw in specs:
            rc, _, _ = self.c_sw.run_tile(CTileDesc(**sw_kw), cfg=cfg)
            self.assertEqual(rc, LITENPU_OK, lbl)
            self.assertEqual(bytes(out_rtl[off : off + length]), mem_sw.read_bytes(length, off), f"RTL != C SW HAL on {lbl}")

    def test_04_lowbit_weight_unpacker_2x_throughput_and_50pct_footprint_migen_rtl(self):
        """Verify `W4A8` 50% weight bytes and >=1.70x Migen RTL tile speedup (`128 MAC/cycle`) + 0-ULP."""
        cfg_lb  = HardwareConfig(features="CORE_BASE+LOWBIT")
        m_w8    = build_parametric_gemm_onnx(m_rows=16, k_cols=128, n_cols=16, w_bits=8, act=None, seed=402)
        m_w4_pc = build_parametric_gemm_onnx(m_rows=16, k_cols=128, n_cols=16, w_bits=4, group_size=0, act=None, seed=402)
        m_w4    = build_parametric_gemm_onnx(m_rows=16, k_cols=128, n_cols=16, w_bits=4, group_size=32, is_uint_w=True, asym_w_zp=True, act=None, seed=402)

        pkg_w8    = compile_onnx_to_package(m_w8,    hw_config=cfg_lb)
        pkg_w4_pc = compile_onnx_to_package(m_w4_pc, hw_config=cfg_lb)
        pkg_w4    = compile_onnx_to_package(m_w4,    hw_config=cfg_lb)
        self.assertEqual(pkg_w8.header.weights_bytes,    2048)
        self.assertEqual(pkg_w4_pc.header.weights_bytes, 1024)  # Exact 50.0% of W8A8
        self.assertEqual(pkg_w4.header.weights_bytes,    1152)  # 1024B packed W4 + 128B group table (4*16*2B)

        rng  = np.random.default_rng(402)
        x_fp = rng.uniform(-1.0, 1.0, size=(1, 16, 128)).astype(np.float32)
        q_w8 = quantize_input_sequence(x_fp, pkg_w8.graph_ir.input_scale, pkg_w8.graph_ir.input_zp, DType.INT8)
        q_w4 = quantize_input_sequence(x_fp, pkg_w4.graph_ir.input_scale, pkg_w4.graph_ir.input_zp, DType.INT8)

        emu_w8 = GoldenTileEmulator(pkg_w8.pkg_bytes, hw_config=cfg_lb)
        emu_w4 = GoldenTileEmulator(pkg_w4.pkg_bytes, hw_config=cfg_lb)
        exp_w8 = emu_w8.run(q_w8).reshape(-1)
        exp_w4 = emu_w4.run(q_w4).reshape(-1)
        self.assertEqual(emu_w8.last_hw_cycles, 8 * 64)
        self.assertEqual(emu_w4.last_hw_cycles, 8 * 32)

        # Measure single-tile zero-stall Migen RTL cycle count on W8 vs W4 (`GROUP_QUANT=32` UINT4):
        ideal_runner = MigenRTLRunner(self.work_dir, stall_prob=0.0)
        got_w8, met_w8 = ideal_runner.run_package(pkg_w8.pkg_bytes, q_w8, cfg_lb, seed=1)
        got_w4, met_w4 = ideal_runner.run_package(pkg_w4.pkg_bytes, q_w4, cfg_lb, seed=1)

        np.testing.assert_array_equal(got_w8, exp_w8)
        np.testing.assert_array_equal(got_w4, exp_w4)
        speedup = met_w8["rtl_cycles"] / max(1, met_w4["rtl_cycles"])
        self.assertGreaterEqual(speedup, 1.70, f"Expected >=1.70x Migen RTL W4 speedup, got {speedup:.3f}x")


if __name__ == "__main__":
    unittest.main()
