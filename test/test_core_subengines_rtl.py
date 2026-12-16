#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Migen RTL tests for the standalone DMA2D sub-engine/mux plus low-bit compiler/emulator invariants."""

import unittest

import numpy as np
from migen import Module, Signal, run_simulation

from litenpu.common import (
    DMAOpSubMode,
    DType,
    HWFeature,
    HardwareConfig,
)
from litenpu.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
    quantize_input_sequence,
)
from litenpu.core import DMA2DOpEngine, DMAStreamMux
from test.harness import build_parametric_gemm_onnx
from test.test_core_u4 import make_stream_dma_responder


class TestCoreSubenginesRTL(unittest.TestCase):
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

    def test_02_lowbit_weight_unpacker_50pct_footprint_and_emulator_cycles(self):
        """Verify `W4A8` weight byte footprint and emulated per-tile cycle counts."""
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
        out_w8 = emu_w8.run(q_w8).reshape(-1)
        out_w4 = emu_w4.run(q_w4).reshape(-1)
        self.assertEqual(emu_w8.last_hw_cycles, 8 * 64)
        self.assertEqual(emu_w4.last_hw_cycles, 8 * 32)
        self.assertEqual(out_w8.size, out_w4.size)


if __name__ == "__main__":
    unittest.main()
