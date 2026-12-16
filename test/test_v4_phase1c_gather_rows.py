#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 1C-B1a 48-bit sparse-DRAM Migen RTL verification for `DMAOpSubMode.GATHER_ROWS`."""

from __future__ import annotations

import struct
import unittest

from migen import passive, run_simulation

from litenpu.common import (
    AddrSpaceID, DMAOpSubMode, HWOpMode, HWTileDesc, HardwareConfig, pack_addr_space_cfg,
)
from test.harness import EngineDMAHarness, pack_flags_word

_DMA_FL = pack_flags_word(accum_init=0, accum_out=0, per_channel=0, op_mode=HWOpMode.DMA_2D_OP)


def _gather_desc(
    in_base: int, idx_base: int, out_base: int, row_bytes: int, num_rows: int, vocab_rows: int,
    *, in_stride: int | None = None, out_stride: int | None = None,
    in_space: int = 0, idx_space: int = 0, out_space: int = 0,
) -> HWTileDesc:
    return HWTileDesc(
        flags=_DMA_FL, in_base=in_base, out_base=out_base,
        in_row_stride=row_bytes if in_stride is None else in_stride,
        out_row_stride=row_bytes if out_stride is None else out_stride,
        k_len=row_bytes, in2_base=idx_base, spatial_cfg=num_rows & 0xFFFF,
        window_cfg=int(DMAOpSubMode.GATHER_ROWS), tile_coord=vocab_rows & 0xFFFFFFFF,
        addr_space_cfg=pack_addr_space_cfg(in_space=in_space, out_space=out_space, in2_space=idx_space),
    )


class TestV4Phase1CGatherRows(unittest.TestCase):
    """Focused Migen RTL verification of `DMAOpSubMode.GATHER_ROWS = 3` (`0`-BRAM streaming gather)."""

    def test_02_set_base_onchip_cross_space_and_48b_high_addr_migen(self) -> None:
        """Verify `>4GB` / 48-bit gather-row overflow and live reset recovery in sparse `migen.sim`."""
        cfg_pw = HardwareConfig(
            tile_m=4, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="POINTWISE",
        )
        dut, s_mem = EngineDMAHarness(cfg_pw, addr_width=44, fifo_depth=16), {}
        t_hi, x_hi, y_hi, stride_hi, hi_idxs = (
            0x0002_FFF0_0000, 0x0003_2000_0040, 0x0005_4000_0080, 0x10000, [0, 0x12, 0x20003],
        )
        for ix in hi_idxs:
            for w in range(2):
                s_mem[(t_hi + ix * stride_hi) // 16 + w] = ((ix + 1) << 64) | (0xABCD0000 + w)
        s_mem[x_hi // 16]          = int.from_bytes(struct.pack("<4i", *hi_idxs, 0), "little")
        s_mem[(x_hi + 0x40) // 16] = int.from_bytes(struct.pack("<4i", 3, 0, 0, 0), "little")
        ring_hi = [
            HWTileDesc.make_set_base(AddrSpaceID.WEIGHTS, t_hi),
            HWTileDesc.make_set_base(AddrSpaceID.INPUT, x_hi),
            HWTileDesc.make_set_base(AddrSpaceID.OUTPUT,  y_hi),
            _gather_desc(0, 0, 0, 32, 3, 0x30000, in_stride=stride_hi, in_space=1, idx_space=3, out_space=4),
            HWTileDesc.make_set_base(AddrSpaceID.WEIGHTS, 0x0000_FFFF_FFFF_F000),
            _gather_desc(0, 0x40, 0x200, 32, 1, 16, in_stride=0x800, in_space=1, idx_space=3, out_space=4),
        ]
        rec_hi = [
            HWTileDesc.make_set_base(AddrSpaceID.WEIGHTS, t_hi),
            _gather_desc(0, 0, 0x300, 32, 2, 0x30000, in_stride=stride_hi, in_space=1, idx_space=3, out_space=4),
        ]
        for base_off, batch in ((0x1000, ring_hi), (0x2000, rec_hi)):
            for i, d in enumerate(batch):
                raw = d.pack()
                for b in range(4):
                    s_mem[(base_off // 16) + i * 4 + b] = int.from_bytes(raw[b * 16 : (b + 1) * 16], "little")

        @passive
        def _sparse_dram():
            yield dut.rd_port.cmd.ready.eq(1)
            yield dut.wr_port.cmd.ready.eq(1)
            yield dut.wr_port.wdata.ready.eq(1)
            pend_wr: list[int] = []
            while True:
                rc_v, rc_a = (yield dut.rd_port.cmd.valid), (yield dut.rd_port.cmd.addr)
                if (yield dut.wr_port.cmd.valid):
                    pend_wr.append(int((yield dut.wr_port.cmd.addr)))
                if (yield dut.wr_port.wdata.valid) and pend_wr:
                    s_mem[pend_wr.pop(0)] = int((yield dut.wr_port.wdata.data))
                yield dut.rd_port.rdata.valid.eq(rc_v)
                yield dut.rd_port.rdata.data.eq(s_mem.get(int(rc_a), 0))
                yield

        got_res: list[int] = []

        def _tb_hi():
            yield dut.cmdq_base.eq(0x1000)
            yield dut.cmdq_ring_order.eq(10)
            yield dut.cmdq_wptr.eq(len(ring_hi))
            for _ in range(300):
                yield
                if (yield dut.sts_cmdq_done) and not (yield dut.sts_cmdq_busy):
                    break
            got_res.extend([int((yield dut.sts_cmdq_dma_err)), int((yield dut.sts_cmdq_err_idx))])
            yield dut.cmdq_wptr.eq(0)
            yield dut.cmdq_abort.eq(1)
            yield dut.cmd_soft_reset.eq(1)
            yield
            yield
            yield dut.cmdq_abort.eq(0)
            yield dut.cmd_soft_reset.eq(0)
            yield
            yield dut.cmdq_base.eq(0x2000)
            yield dut.cmdq_wptr.eq(len(rec_hi))
            for _ in range(150):
                yield
                if (yield dut.sts_cmdq_done) and not (yield dut.sts_cmdq_busy):
                    break
            got_res.extend([int((yield dut.sts_cmdq_err)), int((yield dut.sts_cmdq_completed))])

        run_simulation(dut, [_tb_hi(), _sparse_dram()])
        self.assertEqual(got_res, [1, 5, 0, 2])
        for r, ix in enumerate(hi_idxs):
            self.assertEqual(s_mem.get((y_hi + r * 32) // 16), ((ix + 1) << 64) | 0xABCD0000)
        self.assertNotIn((y_hi + 0x200) // 16, s_mem)
        self.assertEqual(s_mem.get((y_hi + 0x300 + 32) // 16), ((0x12 + 1) << 64) | 0xABCD0000)


if __name__ == "__main__":
    unittest.main()
