#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase P1-2 RTL regression: hardware `REUSE_EPI` residency & `epi_base` mismatch safety."""

from __future__ import annotations

from dataclasses import replace
import unittest

import numpy as np
from migen import run_simulation

from litenpu.common import (
    ChannelEpilogue,
    HWFeature,
    HWOpMode,
    HWTileDesc,
    HardwareConfig,
    TileFlags,
    align_up,
    quantize_multiplier,
)
from litenpu.compiler import pack_weights_nhwc_to_tiles
from test.harness import (
    EngineDMAHarness,
    make_axi_stream_protocol_monitor,
    make_native_dram_sim_model,
    pack_flags_word,
    pack_quant_word,
)


def _run_cmdq_batch(
    cfg: HardwareConfig,
    mem_init: bytes | bytearray,
    cmdq_base: int,
    cmdq_count: int,
    *,
    seed: int = 0x2026,
    stall_prob: float = 0.0,
) -> tuple[bytearray, int, int, int, int]:
    """Run a `CommandRing` batch on Migen `EngineDMAHarness`."""
    dut       = EngineDMAHarness(cfg, addr_width=20, fifo_depth=32, expose_port_ios=False)
    dma_bytes = cfg.dma_bus_width // 8
    mem_bytes = bytearray(align_up(max(64, len(mem_init)), max(64, dma_bytes)))
    mem_bytes[: len(mem_init)] = mem_init

    dram_gen = make_native_dram_sim_model(
        dut.rd_port, dut.wr_port, mem_bytes, rd_latency=2, stall_prob=stall_prob, seed=seed,
    )
    mon_gen = make_axi_stream_protocol_monitor(dut.engine)
    res_out = [0, 0, 0, 0]

    def tb():
        yield dut.cmdq_base.eq(cmdq_base & 0xFFFFFFFF)
        yield dut.cmdq_ring_order.eq(16)
        yield dut.cmdq_wptr.eq(cmdq_count & 0xFFFFFFFF)
        yield
        yield

        timeout = 0
        while not ((yield dut.sts_cmdq_done) and not (yield dut.sts_cmdq_busy)):
            yield
            timeout += 1
            if timeout > 1_000_000:
                raise TimeoutError(
                    f"CommandRing batch timed out (base=0x{cmdq_base:x}, count={cmdq_count})!"
                )

        err_b  = int((yield dut.sts_cmdq_err))
        derr_b = int((yield dut.sts_cmdq_dma_err))
        cerr_b = int((yield dut.sts_cmdq_cfg_err))
        comp_v = int((yield dut.sts_cmdq_completed))
        eidx_v = int((yield dut.sts_cmdq_err_idx))
        if err_b:
            raise AssertionError(
                f"CommandRing batch error: dma_err={derr_b} cfg_err={cerr_b} "
                f"completed={comp_v}/{cmdq_count} err_idx={eidx_v}"
            )
        res_out[:] = [int((yield dut.sts_cycles)), int((yield dut.sts_stalls)), comp_v, eidx_v]

    run_simulation(dut, [tb(), dram_gen, mon_gen])
    return mem_bytes, res_out[0], res_out[1], res_out[2], res_out[3]


class TestPhaseP12Pipeline(unittest.TestCase):
    def test_03_reuse_epi_residency_and_hw_epi_addr_mismatch_safety(self):
        """Verify `TileFlags.REUSE_EPI` skips `LOAD_EPI` when `epi_base` matches and safely reloads on mismatch."""
        cfg = HardwareConfig(
            tile_m=4, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features=HWFeature.FULL,
        )
        rng = np.random.default_rng(512)

        # Hardware `cached_epi_addr` safety guard test via raw `CommandRing` descriptors:
        # - Tile 0 loads `epi_0` (`0x1000`);
        # - Tile 1 sets `REUSE_EPI` with SAME `epi_base = 0x1000` -> must skip `LOAD_EPI` (fewer cycles);
        # - Tile 2 sets `REUSE_EPI` while changing `epi_base = 0x1200` (`epi_1` != `epi_0`) ->
        #   hardware `epi_base == cached_epi_addr` guard must reject reuse and load `epi_1` cleanly.
        mem = bytearray(0x4000)
        x0 = rng.integers(-64, 64, size=(4, 16), dtype=np.int8)
        x1 = rng.integers(-64, 64, size=(4, 16), dtype=np.int8)
        w_nhwc = rng.integers(-32, 32, size=(16, 16), dtype=np.int8)
        w_packed, _, _ = pack_weights_nhwc_to_tiles(w_nhwc, tile_n=16, tile_k=16, simd_k=8)

        m0, r0 = quantize_multiplier(np.full((16,), 0.025))
        m1, r1 = quantize_multiplier(np.full((16,), 0.060))
        epi0 = b"".join(ChannelEpilogue(100 + c * 7, int(m0[c]), int(r0[c]), 0).pack() for c in range(16))
        epi1 = b"".join(ChannelEpilogue(-300 + c * 13, int(m1[c]), int(r1[c]), 0).pack() for c in range(16))

        mem[0x0400 : 0x0400 + x0.nbytes] = x0.tobytes()
        mem[0x0500 : 0x0500 + x1.nbytes] = x1.tobytes()
        mem[0x0800 : 0x0800 + w_packed.nbytes] = w_packed.tobytes()
        mem[0x1000 : 0x1000 + len(epi0)] = epi0
        mem[0x1200 : 0x1200 + len(epi1)] = epi1

        fl = pack_flags_word(op_mode=HWOpMode.GEMM, per_channel=1, m_valid=4)
        q_noreuse = pack_quant_word(0, -128, 127, reuse_epi=False)
        q_reuse = pack_quant_word(0, -128, 127, reuse_epi=True)
        self.assertTrue(bool(q_reuse & int(TileFlags.REUSE_EPI)))

        descs_reuse = [
            HWTileDesc(flags=fl, in_base=0x0400, weight_base=0x0800, epi_base=0x1000, out_base=0x2000,
                       in_row_stride=16, out_row_stride=16, k_len=16, quant_cfg=q_noreuse),
            HWTileDesc(flags=fl, in_base=0x0500, weight_base=0x0800, epi_base=0x1000, out_base=0x2100,
                       in_row_stride=16, out_row_stride=16, k_len=16, quant_cfg=q_reuse),
            # Intentionally pass `REUSE_EPI=1` with a DIFFERENT `epi_base=0x1200`.
            HWTileDesc(flags=fl, in_base=0x0500, weight_base=0x0800, epi_base=0x1200, out_base=0x2200,
                       in_row_stride=16, out_row_stride=16, k_len=16, quant_cfg=q_reuse),
        ]
        descs_plain = [replace(d, quant_cfg=q_noreuse) for d in descs_reuse]

        mem_r = bytearray(mem)
        mem_p = bytearray(mem)
        for i, d in enumerate(descs_reuse):
            mem_r[0x3000 + i * 64 : 0x3000 + (i + 1) * 64] = d.pack()
        for i, d in enumerate(descs_plain):
            mem_p[0x3000 + i * 64 : 0x3000 + (i + 1) * 64] = d.pack()

        out_r, cyc_r, _, comp_r, _ = _run_cmdq_batch(cfg, mem_r, 0x3000, 3, seed=0x2026, stall_prob=0.0)
        out_p, cyc_p, _, comp_p, _ = _run_cmdq_batch(cfg, mem_p, 0x3000, 3, seed=0x2026, stall_prob=0.0)
        self.assertEqual(comp_r, 3)
        self.assertEqual(comp_p, 3)
        # Tile 1 skipped `ISSUE_EPI_CMD -> LOAD_EPI`, so `cyc_r < cyc_p`:
        self.assertLess(cyc_r, cyc_p)
        # All 3 output tiles (including Tile 2 where `epi_base` changed from `0x1000 -> 0x1200`) match 0-ULP.
        self.assertEqual(bytes(out_r[0x2000:0x2040]), bytes(out_p[0x2000:0x2040]))
        self.assertEqual(bytes(out_r[0x2100:0x2140]), bytes(out_p[0x2100:0x2140]))
        self.assertEqual(bytes(out_r[0x2200:0x2240]), bytes(out_p[0x2200:0x2240]))
        self.assertNotEqual(bytes(out_r[0x2100:0x2140]), bytes(out_r[0x2200:0x2240]))


if __name__ == "__main__":
    unittest.main()
