#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Hardware Tile Descriptor Ring (`CommandRing`) 64-byte ABI and Migen RTL verification suite."""

from __future__ import annotations

import ctypes
from pathlib import Path
import tempfile
import unittest

import numpy as np
from migen import passive, run_simulation

from litenpu.common import (
    ChannelEpilogue,
    DMAOpSubMode,
    HWOpMode,
    HWTileDesc,
    HardwareConfig,
    align_up,
    get_build_dir,
    quantize_multiplier,
    requantize_int32,
)
from litenpu.compiler.lowering import pack_weights_nhwc_to_tiles
from test.harness import (
    CHwTileDesc,
    EngineDMAHarness,
    make_axi_stream_protocol_monitor,
    make_native_dram_sim_model,
    pack_flags_word,
    pack_quant_word,
)


class TestCommandRingP03(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base_dir = get_build_dir("refactor", "P3B", "test_t1b", "cmd_ring")
        base_dir.mkdir(parents=True, exist_ok=True)
        cls._tmp_dir   = tempfile.TemporaryDirectory(dir=str(base_dir), prefix="cmd_ring_")
        cls._work_root = Path(cls._tmp_dir.name)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "_tmp_dir"):
            cls._tmp_dir.cleanup()

    def test_00_hw_tile_desc_64b_abi_layout(self):
        """Verify 64-byte `HWTileDesc` Python <-> ctypes `CHwTileDesc` layout."""
        self.assertEqual(HWTileDesc.SIZE_BYTES, 64)
        self.assertEqual(ctypes.sizeof(CHwTileDesc), 64)

        sample = HWTileDesc(
            flags          = 0x90101107,
            in_base        = 0x00010000,
            weight_base    = 0x00020000,
            epi_base       = 0x00030000,
            out_base       = 0x00040000,
            in_row_stride  = 64,
            out_row_stride = 128,
            k_len          = 256,
            quant_cfg      = 0x007F8004,
            in2_base       = 0x00050000,
            in2_stride     = 0x00060000,
            spatial_cfg    = 0x00100010,
            window_cfg     = 0x33111100,
            pad_zp_cfg     = 0x010100FC,
            tile_coord     = 0x00100002,
            desc_meta      = 0x00000000,
        )
        raw = sample.pack()
        self.assertEqual(len(raw), 64)
        self.assertEqual(HWTileDesc.unpack(raw), sample)

        c_desc = CHwTileDesc.from_buffer_copy(raw)
        self.assertEqual(c_desc.flags, 0x90101107)
        self.assertEqual(c_desc.k_len, 256)
        self.assertEqual(c_desc.tile_coord, 0x00100002)

    def test_01_migen_rtl_intertile_gap_ring_wrap_and_csr_mode(self):
        """Verify `<= 4` cycle inter-tile auto-dispatch gap, FIFO chunking/wrap (`depth=2`, `N=6`), and CSR mode."""
        cfg = HardwareConfig(tile_m=2, tile_n=16, tile_k=16, simd_k=8, lanes_n=2, dma_bus_width=128, features="CORE_BASE")
        rng = np.random.default_rng(303)

        # Build 6 GEMM tiles into a 2-entry hardware CommandRing (`2 + 2 + 2` burst chunks with 3x FIFO wrap!).
        n_tiles = 6
        tm, tn, tk, sk = cfg.tile_m, cfg.tile_n, cfg.tile_k, cfg.simd_k
        mem = bytearray(0x20000)

        act_off  = 0x1000
        w_off    = 0x3000
        epi_off  = 0x6000
        out_off  = 0x8000
        ring_off = 0xC000
        csr_out_off = 0xE000

        x_all = rng.integers(-64, 64, size=(n_tiles, tm, tk), dtype=np.int8)
        w_i8  = rng.integers(-32, 32, size=(tn, tk), dtype=np.int8)
        b_i32 = rng.integers(-256, 256, size=(tn,), dtype=np.int32)
        w_packed, _, _ = pack_weights_nhwc_to_tiles(w_i8, tn, tk, sk)
        mult_arr, rsh_arr = quantize_multiplier(np.full((tn,), 0.0125, dtype=np.float64))

        w_bytes   = w_packed.tobytes()
        epi_bytes = b"".join(ChannelEpilogue(int(b_i32[c]), int(mult_arr[c]), int(rsh_arr[c])).pack() for c in range(tn))
        epi_bytes += b"\x00" * (align_up(len(epi_bytes), 16) - len(epi_bytes))

        mem[act_off : act_off + x_all.nbytes] = x_all.tobytes()
        mem[w_off   : w_off   + len(w_bytes)] = w_bytes
        mem[epi_off : epi_off + len(epi_bytes)] = epi_bytes

        flags_w = pack_flags_word(accum_init=1, accum_out=1, per_channel=1, op_mode=HWOpMode.GEMM)
        quant_w = pack_quant_word(0, -128, 127)

        exp_tiles = []
        for t in range(n_tiles):
            acc = x_all[t].astype(np.int32) @ w_i8.astype(np.int32).T
            exp_tiles.append(requantize_int32(acc, b_i32, mult_arr, rsh_arr, zp_out=0))
            hd = HWTileDesc(
                flags          = flags_w,
                in_base        = act_off + t * (tm * tk),
                weight_base    = w_off,
                epi_base       = epi_off,
                out_base       = out_off + t * (tm * tn),
                in_row_stride  = tk,
                out_row_stride = tn,
                k_len          = tk,
                quant_cfg      = quant_w,
            )
            mem[ring_off + t * 64 : ring_off + (t + 1) * 64] = hd.pack()

        dut      = EngineDMAHarness(cfg, addr_width=18, fifo_depth=32, cmdq_depth=2)
        dram_gen = make_native_dram_sim_model(dut.rd_port, dut.wr_port, mem, rd_latency=1, stall_prob=0.0, seed=1)
        mon_gen  = make_axi_stream_protocol_monitor(dut.engine)
        gaps: list[int] = []

        @passive
        def gap_tracker():
            prev_busy = 0
            idle_cnt  = 0
            seen_first_done = False
            while True:
                b = int((yield dut.sts_busy))
                qb = int((yield dut.sts_cmdq_busy))
                qf = int((yield dut.engine.cmd_ring.fetching))
                if qb:
                    if prev_busy == 1 and b == 0:
                        seen_first_done = True
                        idle_cnt = 1
                    elif seen_first_done and b == 0:
                        # Only record pure within-chunk gaps (when not issuing the next 2-desc burst fetch)
                        if qf:
                            seen_first_done = False
                            idle_cnt = 0
                        else:
                            idle_cnt += 1
                    elif seen_first_done and prev_busy == 0 and b == 1:
                        gaps.append(idle_cnt)
                        seen_first_done = False
                        idle_cnt = 0
                prev_busy = b
                yield

        def tb():
            self.assertEqual((yield dut.sts_cmdq_depth), 2)
            # 1. Run 6-tile batch via `CommandRing v2` (`cmdq_depth = 2`).
            yield dut.cmdq_base.eq(ring_off)
            yield dut.cmdq_ring_order.eq(10)
            yield dut.cmdq_wptr.eq(n_tiles)
            yield
            yield

            while not ((yield dut.sts_cmdq_done) and not (yield dut.sts_cmdq_busy)):
                yield

            self.assertEqual((yield dut.sts_cmdq_err), 0)
            self.assertEqual((yield dut.sts_cmdq_completed), n_tiles)
            batch_cyc = int((yield dut.sts_cycles))
            self.assertGreater(batch_cyc, n_tiles * 16)

            # 2. Immediately run a single-tile CSR op to verify CSR-mode dispatch.
            yield dut.cfg_flags.eq(flags_w)
            yield dut.cfg_in_base.eq(act_off)
            yield dut.cfg_w_base.eq(w_off)
            yield dut.cfg_epi_base.eq(epi_off)
            yield dut.cfg_out_base.eq(csr_out_off)
            yield dut.cfg_in_stride.eq(tk)
            yield dut.cfg_out_stride.eq(tn)
            yield dut.cfg_k_len.eq(tk)
            yield dut.cfg_quant.eq(quant_w)
            yield
            yield dut.cmd_start.eq(1)
            yield
            yield dut.cmd_start.eq(0)
            yield
            while not ((yield dut.sts_done) and not (yield dut.sts_busy)):
                yield
            self.assertEqual((yield dut.sts_cfg_err), 0)
            self.assertEqual((yield dut.sts_dma_err), 0)
            single_cyc = int((yield dut.sts_cycles))
            self.assertLess(single_cyc, batch_cyc)

        run_simulation(dut, [tb(), dram_gen, mon_gen, gap_tracker()])

        # Verify 0-ULP output on all 11 CommandRing tiles AND the single-tile CSR op.
        for t in range(n_tiles):
            got_t = np.frombuffer(mem[out_off + t * (tm * tn) : out_off + (t + 1) * (tm * tn)], dtype=np.int8).reshape(tm, tn)
            np.testing.assert_array_equal(got_t, exp_tiles[t])
        got_csr = np.frombuffer(mem[csr_out_off : csr_out_off + (tm * tn)], dtype=np.int8).reshape(tm, tn)
        np.testing.assert_array_equal(got_csr, exp_tiles[0])

        # Verify back-to-back inter-tile gap inside prefetched chunks is <= 4 cycles (exact 2 cycles!).
        self.assertGreaterEqual(len(gaps), 3)
        for g in gaps:
            self.assertLessEqual(g, 4, f"Expected <= 4 cycle inter-tile gap, got {g} cycles ({gaps})")

    def test_02_cmd_ring_cfg_err_immediate_halt_and_fault_index(self):
        """Verify immediate CommandRing halt + exact `err_idx` on Migen RTL."""
        cfg = HardwareConfig(tile_m=4, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="CNN")
        mem = bytearray(0x8000)
        ring_off = 0x1000
        out_off  = 0x2000

        # Descriptors 0, 1: valid `DMA_2D_OP` `FILL_CONST` (fills `0x5A` and `0x3C`).
        # Descriptor 2: INVALID (`op_mode = GEMM`, `k_len = 3` unaligned -> `cfg_err`!).
        # Descriptor 3: valid `FILL_CONST` (`0x77` — MUST NOT execute after Descriptor 2 faults!).
        fill_flags = pack_flags_word(accum_init=0, accum_out=0, per_channel=0, op_mode=HWOpMode.DMA_2D_OP)
        bad_flags  = pack_flags_word(accum_init=1, accum_out=1, per_channel=1, op_mode=HWOpMode.GEMM)

        descs = [
            HWTileDesc(
                flags=fill_flags, out_base=out_off + 0, out_row_stride=16, k_len=16,
                spatial_cfg=1, window_cfg=int(DMAOpSubMode.FILL_CONST), pad_zp_cfg=0x5A,
            ),
            HWTileDesc(
                flags=fill_flags, out_base=out_off + 64, out_row_stride=16, k_len=16,
                spatial_cfg=1, window_cfg=int(DMAOpSubMode.FILL_CONST), pad_zp_cfg=0x3C,
            ),
            HWTileDesc(
                flags=bad_flags, in_base=0x400, weight_base=0x800, epi_base=0xC00, out_base=out_off + 128,
                in_row_stride=16, out_row_stride=16, k_len=3,  # Invalid `k_len=3`!
            ),
            HWTileDesc(
                flags=fill_flags, out_base=out_off + 192, out_row_stride=16, k_len=16,
                spatial_cfg=1, window_cfg=int(DMAOpSubMode.FILL_CONST), pad_zp_cfg=0x77,
            ),
        ]
        for idx, d in enumerate(descs):
            mem[ring_off + idx * 64 : ring_off + (idx + 1) * 64] = d.pack()

        dut      = EngineDMAHarness(cfg, addr_width=16, fifo_depth=32, cmdq_depth=2)
        dram_gen = make_native_dram_sim_model(dut.rd_port, dut.wr_port, mem, rd_latency=1, stall_prob=0.0, seed=1)
        mon_gen  = make_axi_stream_protocol_monitor(dut.engine)
        result: dict[str, int] = {}

        def tb():
            yield dut.cmdq_base.eq(ring_off)
            yield dut.cmdq_ring_order.eq(10)
            yield dut.cmdq_wptr.eq(len(descs))
            yield
            yield
            while not ((yield dut.sts_cmdq_done) and not (yield dut.sts_cmdq_busy)):
                yield
            result["err"]      = int((yield dut.sts_cmdq_err))
            result["cfg_err"]  = int((yield dut.sts_cmdq_cfg_err))
            result["completed"] = int((yield dut.sts_cmdq_completed))
            result["err_idx"]  = int((yield dut.sts_cmdq_err_idx))

        run_simulation(dut, [tb(), dram_gen, mon_gen])
        self.assertEqual(result["err"], 1)
        self.assertEqual(result["cfg_err"], 1)
        self.assertEqual(result["completed"], 2)
        self.assertEqual(result["err_idx"], 2)
        self.assertEqual(bytes(mem[out_off : out_off + 16]), b"\x5a" * 16)
        self.assertEqual(bytes(mem[out_off + 64 : out_off + 80]), b"\x3c" * 16)
        self.assertEqual(bytes(mem[out_off + 192 : out_off + 208]), b"\x00" * 16)


if __name__ == "__main__":
    unittest.main()
