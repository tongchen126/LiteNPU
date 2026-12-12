#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 1C-B1a Vivado `xsim` & 48-bit Sparse-DRAM Verification for `DMAOpSubMode.GATHER_ROWS`."""

from __future__ import annotations

from pathlib import Path
import re
import struct
import tempfile
import unittest

import numpy as np
from migen import passive, run_simulation

from litenpu.common import (
    AddrSpaceID, DMAOpSubMode, HWOpMode, HWTileDesc, HardwareConfig, align_up, get_build_dir,
    pack_addr_space_cfg,
)
from test.harness import (
    EngineDMAHarness, MigenRTLRunner, XSimSnapshotRunner, is_vivado_xsim_available, pack_flags_word,
)

_DMA_FL   = pack_flags_word(accum_init=0, accum_out=0, per_channel=0, op_mode=HWOpMode.DMA_2D_OP)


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


@unittest.skipUnless(is_vivado_xsim_available(), "Vivado xsim is required for Phase 1C-B1a verification.")
class TestV4Phase1CGatherRows(unittest.TestCase):
    """Focused Vivado `xsim` verification of `DMAOpSubMode.GATHER_ROWS = 3` (`0`-BRAM streaming gather)."""

    @classmethod
    def setUpClass(cls) -> None:
        base_dir = get_build_dir("phase1c_verify")
        base_dir.mkdir(parents=True, exist_ok=True)
        cls._tmp_dir  = tempfile.TemporaryDirectory(dir=str(base_dir), prefix="b1a_gather_")
        cls._work_dir = Path(cls._tmp_dir.name)
        cls.cfg    = HardwareConfig(tile_m=4, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="CNN", onchip_arena_bytes=16384)
        cls.cfg_pw = HardwareConfig(tile_m=4, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="POINTWISE")
        cls.snap   = XSimSnapshotRunner.get_or_build(cls._work_dir, cls.cfg)
        cls.migen  = MigenRTLRunner(cls._work_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp_dir"):
            cls._tmp_dir.cleanup()

    def _run_xsim(self, mem: bytes | bytearray, ring_off: int, count: int, *, allow_error: bool = False):
        out_mem, _cy, _st, _stw, comp, _ = self.snap.run_cmdq_batch(mem, ring_off, count, dram_mode=0)
        log = (self.snap.sim_dir / "xsim.log").read_text(encoding="utf-8")
        m   = re.search(r"XSIM_CMDQ_FAIL done=(\d+) busy=(\d+) err=(\d+) derr=(\d+) cerr=(\d+) comp=(\d+) eidx=(\d+)", log)
        if not allow_error:
            self.assertIsNone(m, f"Unexpected xsim cmdq error:\n{log}")
            self.assertEqual(comp, count)
        return out_mem, comp, (tuple(int(g) for g in m.groups()) if m else None)

    def test_01_xsim_0bram_wide_rows_and_odd_tail_truncation(self) -> None:
        """Verify `row_bytes = 16, 384, 1024, 2048` x `num_rows = 1, 3, 5, 19` (0-ULP & odd tail truncation)."""
        rng, vocab, ring_off, cur_off = np.random.default_rng(0x1CB1A01), 24, 0x1000, 0x4000
        mem, descs, checks = bytearray(0x80000), [], []

        for rb_i, rb in enumerate((16, 384, 1024, 2048)):
            in_str, tbl_off = rb + (16 if (rb_i & 1) else 0), align_up(cur_off, 64)
            tbl = rng.integers(0, 256, size=(vocab, in_str), dtype=np.uint8)
            mem[tbl_off : tbl_off + tbl.nbytes] = tbl.tobytes()
            cur_off = tbl_off + tbl.nbytes

            for nr_i, nr in enumerate((1, 3, 5, 19)):
                out_str = rb + (32 if (nr_i & 1) and nr > 1 else 0)
                mid     = rng.integers(0, vocab, size=(max(1, nr - 4),), dtype=np.int32).tolist()
                idxs    = ([vocab - 1 if (rb_i & 1) else 0] if nr == 1 else
                           [vocab - 1, 0, vocab - 1] if nr == 3 else
                           [vocab - 1, 0, mid[0], vocab - 1] + mid)
                idx_pad = idxs + [-1, vocab + 99, -2147483648][: align_up(nr, 4) - nr]
                idx_off = align_up(cur_off, 64)
                mem[idx_off : idx_off + len(idx_pad) * 4] = struct.pack(f"<{len(idx_pad)}i", *idx_pad)
                out_off, span = align_up(idx_off + len(idx_pad) * 4 + 32, 64), (nr - 1) * out_str + rb
                mem[out_off - 32 : out_off + span + 32] = b"\xA5" * (span + 64)
                cur_off = out_off + span + 64

                exp = bytearray(b"\xA5" * span)
                for r, ix in enumerate(idxs):
                    exp[r * out_str : r * out_str + rb] = tbl[ix, :rb].tobytes()
                descs.append(_gather_desc(tbl_off, idx_off, out_off, rb, nr, vocab, in_stride=in_str, out_stride=out_str))
                checks.append((rb, nr, out_off, span, bytes(exp)))

        for i, d in enumerate(descs):
            mem[ring_off + i * 64 : ring_off + (i + 1) * 64] = d.pack()
        self.snap.reset_onchip_state()
        out_mem, _, _ = self._run_xsim(mem[:align_up(cur_off, 64)], ring_off, len(descs))
        for rb, nr, out_off, span, exp_b in checks:
            self.assertEqual(bytes(out_mem[out_off - 32 : out_off]), b"\xA5" * 32)
            self.assertEqual(bytes(out_mem[out_off : out_off + span]), exp_b, f"rb={rb} nr={nr}")
            self.assertEqual(bytes(out_mem[out_off + span : out_off + span + 32]), b"\xA5" * 32)

    def test_02_set_base_onchip_cross_space_and_48b_high_addr(self) -> None:
        """Verify `OP_SET_BASE` + `AddrSpaceID.ONCHIP (7)` in `xsim` & `>4GB` / 48-bit overflow in sparse `migen.sim`."""
        rng, rb, vocab = np.random.default_rng(0x1CB1A02), 384, 8
        tbl, idxs_a, idxs_b = rng.integers(0, 256, size=(vocab, rb), dtype=np.uint8), [7, 0, 3, 7, 2], [4, 1, 6]
        mem, w_base, i_base, o_base = bytearray(0x14000), 0x4000, 0x7000, 0x9000
        mem[w_base + 0x100 : w_base + 0x100 + tbl.nbytes] = tbl.tobytes()
        mem[i_base + 0x040 : i_base + 0x060] = struct.pack("<8i", *(idxs_a + [-1, 99, -5]))
        mem[i_base + 0x080 : i_base + 0x090] = struct.pack("<4i", *(idxs_b + [88]))
        cp = lambda s, d, n, ss, ds: HWTileDesc(
            flags=_DMA_FL, in_base=s, out_base=d, in_row_stride=n, out_row_stride=n, k_len=n,
            spatial_cfg=1, window_cfg=int(DMAOpSubMode.COPY_2D), addr_space_cfg=pack_addr_space_cfg(in_space=ss, out_space=ds),
        )
        descs = [
            HWTileDesc.make_set_base(AddrSpaceID.WEIGHTS, w_base),
            HWTileDesc.make_set_base(AddrSpaceID.INPUT,   i_base),
            HWTileDesc.make_set_base(AddrSpaceID.OUTPUT,  o_base),
            cp(0x100,  0x0000, tbl.nbytes, 1, 7), cp(0x040, 0x1000, 32, 3, 7),
            _gather_desc(0x100,  0x1000, 0x1200, rb, 5, vocab, in_space=1, idx_space=7, out_space=7),
            cp(0x1200, 0x0000, 5 * rb, 7, 4),
            _gather_desc(0x0000, 0x040,  0x0800, rb, 5, vocab, in_space=7, idx_space=3, out_space=4),
            cp(0x080,  0x1100, 16, 3, 7),
            _gather_desc(0x0000, 0x1100, 0x1000, rb, 3, vocab, in_space=7, idx_space=7, out_space=4),
        ]
        for i, d in enumerate(descs):
            mem[0x1000 + i * 64 : 0x1000 + (i + 1) * 64] = d.pack()
        self.snap.reset_onchip_state()
        out_mem, _, _ = self._run_xsim(mem, 0x1000, len(descs))
        exp_a, exp_b  = tbl[idxs_a].tobytes(), tbl[idxs_b].tobytes()
        self.assertEqual(bytes(out_mem[o_base + 0x0000 : o_base + 0x0000 + len(exp_a)]), exp_a)
        self.assertEqual(bytes(out_mem[o_base + 0x0800 : o_base + 0x0800 + len(exp_a)]), exp_a)
        self.assertEqual(bytes(out_mem[o_base + 0x1000 : o_base + 0x1000 + len(exp_b)]), exp_b)

        # Micro (<400-cycle) 48-bit sparse-DRAM check: >4GB split-mul crossing + 48b overflow + live reset recovery:
        dut, s_mem = EngineDMAHarness(self.cfg_pw, addr_width=44, fifo_depth=16), {}
        t_hi, x_hi, y_hi, stride_hi, hi_idxs = 0x0002_FFF0_0000, 0x0003_2000_0040, 0x0005_4000_0080, 0x10000, [0, 0x12, 0x20003]
        for ix in hi_idxs:
            for w in range(2):
                s_mem[(t_hi + ix * stride_hi) // 16 + w] = ((ix + 1) << 64) | (0xABCD0000 + w)
        s_mem[x_hi // 16]          = int.from_bytes(struct.pack("<4i", *hi_idxs, 0), "little")
        s_mem[(x_hi + 0x40) // 16] = int.from_bytes(struct.pack("<4i", 3, 0, 0, 0), "little")
        ring_hi = [
            HWTileDesc.make_set_base(AddrSpaceID.WEIGHTS, t_hi), HWTileDesc.make_set_base(AddrSpaceID.INPUT, x_hi),
            HWTileDesc.make_set_base(AddrSpaceID.OUTPUT,  y_hi),
            _gather_desc(0, 0, 0, 32, 3, 0x30000, in_stride=stride_hi, in_space=1, idx_space=3, out_space=4),
            HWTileDesc.make_set_base(AddrSpaceID.WEIGHTS, 0x0000_FFFF_FFFF_F000),
            _gather_desc(0, 0x40, 0x200, 32, 1, 16, in_stride=0x800, in_space=1, idx_space=3, out_space=4),
        ]
        rec_hi = [HWTileDesc.make_set_base(AddrSpaceID.WEIGHTS, t_hi), _gather_desc(0, 0, 0x300, 32, 2, 0x30000, in_stride=stride_hi, in_space=1, idx_space=3, out_space=4)]
        for base_off, batch in ((0x1000, ring_hi), (0x2000, rec_hi)):
            for i, d in enumerate(batch):
                raw = d.pack()
                for b in range(4):
                    s_mem[(base_off // 16) + i * 4 + b] = int.from_bytes(raw[b * 16 : (b + 1) * 16], "little")

        @passive
        def _sparse_dram():
            yield dut.rd_port.cmd.ready.eq(1); yield dut.wr_port.cmd.ready.eq(1); yield dut.wr_port.wdata.ready.eq(1)
            pend_wr: list[int] = []
            while True:
                rc_v, rc_a = (yield dut.rd_port.cmd.valid), (yield dut.rd_port.cmd.addr)
                if (yield dut.wr_port.cmd.valid):
                    pend_wr.append(int((yield dut.wr_port.cmd.addr)))
                if (yield dut.wr_port.wdata.valid) and pend_wr:
                    s_mem[pend_wr.pop(0)] = int((yield dut.wr_port.wdata.data))
                yield dut.rd_port.rdata.valid.eq(rc_v); yield dut.rd_port.rdata.data.eq(s_mem.get(int(rc_a), 0))
                yield

        got_res: list[int] = []

        def _tb_hi():
            yield dut.cmdq_base.eq(0x1000); yield dut.cmdq_ring_order.eq(10); yield dut.cmdq_wptr.eq(len(ring_hi))
            for _ in range(300):
                yield
                if (yield dut.sts_cmdq_done) and not (yield dut.sts_cmdq_busy):
                    break
            got_res.extend([int((yield dut.sts_cmdq_dma_err)), int((yield dut.sts_cmdq_err_idx))])
            yield dut.cmdq_wptr.eq(0); yield dut.cmdq_abort.eq(1); yield dut.cmd_soft_reset.eq(1); yield; yield
            yield dut.cmdq_abort.eq(0); yield dut.cmd_soft_reset.eq(0); yield
            yield dut.cmdq_base.eq(0x2000); yield dut.cmdq_wptr.eq(len(rec_hi))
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

    def test_03_oob_and_negative_index_halt_untouched_mem_and_recovery(self) -> None:
        """Verify `idx = -1, -2147483648, vocab_rows` (`allow_error=True`) `dma_err` halt, untouched mem & recovery."""
        rng, vocab, rb = np.random.default_rng(0x1CB1A03), 12, 64
        tbl = rng.integers(0, 256, size=(vocab, rb), dtype=np.uint8)

        for k, bad_idx in enumerate((-1, -2147483648, vocab)):
            mem = bytearray(0x6000)
            mem[0x2000 : 0x2000 + tbl.nbytes] = tbl.tobytes()
            mem[0x3000 : 0x3010] = struct.pack("<4i", 11, 0, 5, 2)
            mem[0x3040 : 0x3050] = struct.pack("<4i", bad_idx, 1, 2, 3)
            mem[0x4000 : 0x4600] = b"\xA5" * 0x600
            descs = [
                _gather_desc(0x2000, 0x3000, 0x4000, rb, 2, vocab),
                _gather_desc(0x2000, 0x3040, 0x4200, rb, 2, vocab),
                _gather_desc(0x2000, 0x3000, 0x4400, rb, 2, vocab),
            ]
            for i, d in enumerate(descs):
                mem[0x1000 + i * 64 : 0x1000 + (i + 1) * 64] = d.pack()
            out_x, comp_x, err_x = self._run_xsim(mem, 0x1000, len(descs), allow_error=True)
            self.assertEqual((err_x, comp_x), ((1, 0, 1, 1, 0, 1, 1), 1))
            self.assertEqual(bytes(out_x[0x4000 : 0x4000 + 2 * rb]), tbl[[11, 0]].tobytes())
            self.assertEqual(bytes(out_x[0x4200 : 0x4600]), b"\xA5" * 0x400)
            if k == 0:
                out_m, _, _, st_w, comp_m, eidx_m = self.migen.run_cmdq_batch(
                    self.cfg_pw, mem, 0x1000, len(descs), stall_prob=0.1, allow_error=True,
                )
                self.assertEqual(((st_w >> 2) & 0x7, comp_m, eidx_m), (0b011, 1, 1))
                self.assertEqual(bytes(out_m[0x4200 : 0x4600]), b"\xA5" * 0x400)

        rec_mem, rec_idx = bytearray(0x6000), [vocab - 1, 3, 0, 7, vocab - 1]
        rec_mem[0x2000 : 0x2000 + tbl.nbytes] = tbl.tobytes()
        rec_mem[0x3000 : 0x3020] = struct.pack("<8i", *(rec_idx + [-1, 99, -2]))
        rec_mem[0x1000 : 0x1040] = _gather_desc(0x2000, 0x3000, 0x4000, rb, 5, vocab).pack()
        out_rec, _, _ = self._run_xsim(rec_mem, 0x1000, 1)
        self.assertEqual(bytes(out_rec[0x4000 : 0x4000 + 5 * rb]), tbl[rec_idx].tobytes())


if __name__ == "__main__":
    unittest.main()
