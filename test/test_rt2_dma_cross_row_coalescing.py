#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage RT2 RW-3.2a + RW-3.2b tests: TensorDMAAXI physical contiguous cross-row burst coalescing,
4 KiB & >256-beat split safety, non-contiguous / sub-beat / OOB fallback, abort/error/backpressure
recovery, and elaborated Verilog sync-read BRAM + comb-loop + xvlog audit."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from migen import *
from migen.fhdl import verilog as migen_verilog
from migen.genlib import fifo as migen_fifo

from litenpu.frontend.dma import TensorDMA, TensorDMAAXI
from test.harness.axi4_mig_responder import (
    AXI4ResponderConfig,
    AXI_RESP_DECERR,
    AXI_RESP_SLVERR,
    ChannelBackpressure,
    ErrorInjectionRule,
    MigenAXI4MIGResponder,
    SparseByteMemory,
)
from test.test_rt2_dma_issue_pipeline import (
    _ar_issue_metrics,
    _audit_verilog_sync_read_rams,
    _build_comb_dep_graph,
    _collect_axi_dma_ios,
    _collect_rd_words,
    _find_comb_cycles,
    _find_reachable,
    _find_xvlog,
    _pattern_word,
    _send_rd_cmd,
    _send_wr_cmd,
    _send_wr_words,
    _set_responder_holds,
)


# 1. 32x32B (TILE_BLOCKED 256-bit) Read & Write Coalescing A/B & Multi-Width Parity ---------------

class TestTensorDMAAXICrossRowCoalescingAB(unittest.TestCase):
    def _run_32x32b_rw_case(
        self,
        *,
        coalesce_contiguous_rows: bool,
        pipelined_issue: bool = True,
        read_latency: int = 8,
        write_b_latency: int = 4,
    ) -> dict[str, int]:
        num_rows = 32
        row_bytes = 32
        row_stride = 32
        total_bytes = num_rows * row_bytes  # 1024 B = 32 beats on 256-bit bus
        rd_base = 0x1000
        wr_base = 0x2000

        src_bytes = bytes(((i * 37 + 13) & 0xFF) for i in range(total_bytes))
        wr_words = [_pattern_word(41, i, 32) for i in range(num_rows)]
        wr_expected = b"".join(w.to_bytes(32, "little") for w in wr_words)

        mem = SparseByteMemory(default_byte=0xA5)
        mem.write_bytes(rd_base, src_bytes)

        dut = TensorDMAAXI(
            data_width               = 256,
            phys_addr_width          = 48,
            rdata_fifo_depth         = 64,
            wdata_fifo_depth         = 64,
            cmd_fifo_depth           = 32,
            fifo_ram_style           = "block",
            pipelined_issue          = pipelined_issue,
            coalesce_contiguous_rows = coalesce_contiguous_rows,
        )
        self.assertEqual(dut.coalesce_contiguous_rows, coalesce_contiguous_rows)
        self.assertEqual(dut.pipelined_issue, pipelined_issue)

        cfg = AXI4ResponderConfig(
            addr_width         = 48,
            mem_addr_bits      = 31,
            data_width         = 256,
            id_width           = 1,
            max_rd_outstanding = 32,
            max_wr_outstanding = 32,
            read_latency       = read_latency,
            write_b_latency    = write_b_latency,
            max_cycles         = 1200,
        )
        resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem, monitor_ref_mem=True)
        timing: dict[str, int] = {}

        def tb():
            rd_start = resp.cycles
            yield from _send_rd_cmd(dut, rd_base, row_bytes, num_rows=num_rows, row_stride=row_stride)
            beats = yield from _collect_rd_words(dut, num_rows, max_cycles=500)
            for _ in range(50):
                if (yield dut.rd_idle):
                    break
                yield
            else:
                raise AssertionError("rd_idle timeout")
            timing["rd_cycles"] = resp.cycles - rd_start

            got_rd = b"".join(w.to_bytes(32, "little") for w, _, _ in beats)
            self.assertEqual(got_rd, src_bytes)
            self.assertEqual(beats[0][1], 1)
            self.assertEqual(beats[-1][2], 1)
            self.assertTrue(all(f == 0 for _, f, _ in beats[1:]))
            self.assertTrue(all(l == 0 for _, _, l in beats[:-1]))

            wr_start = resp.cycles
            yield from _send_wr_cmd(dut, wr_base, row_bytes, num_rows=num_rows, row_stride=row_stride)
            yield from _send_wr_words(dut, wr_words)
            for _ in range(400):
                yield
                if (yield dut.wr_done) and (yield dut.b_pending) == 0:
                    break
            else:
                raise AssertionError("wr_done timeout")
            timing["wr_cycles"] = resp.cycles - wr_start

            self.assertEqual((yield dut.dma_err), 0)
            self.assertEqual((yield dut.rd_inflight_beats), 0)
            self.assertEqual((yield dut.wr_drained), 1)

        run_simulation(dut, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertLessEqual(resp.cycles, 1200)
        self.assertEqual(resp.mem.read_bytes(wr_base, total_bytes), wr_expected)
        self.assertEqual(resp.mem.read_bytes(wr_base - 32, 32), b"\xA5" * 32)
        self.assertEqual(resp.mem.read_bytes(wr_base + total_bytes, 32), b"\xA5" * 32)

        timing["ar_count"] = len(resp.responder.ar_log)
        timing["aw_count"] = len(resp.responder.aw_log)
        timing["ar_lens"] = [int(tx["len"]) for tx in resp.responder.ar_log]
        timing["aw_lens"] = [int(tx["len"]) for tx in resp.responder.aw_log]
        timing["total_cycles"] = resp.cycles
        return timing

    def test_32x32b_tile_blocked_ab_32x_ar_aw_reduction_and_latency_win(self):
        for pipelined_issue in (True, False):
            with self.subTest(pipelined_issue=pipelined_issue):
                coal_on = self._run_32x32b_rw_case(
                    coalesce_contiguous_rows=True,
                    pipelined_issue=pipelined_issue,
                )
                coal_off = self._run_32x32b_rw_case(
                    coalesce_contiguous_rows=False,
                    pipelined_issue=pipelined_issue,
                )
                # coalesce=False: 32 separate 1-beat ARs (ARLEN=0) and 32 separate 1-beat AWs (AWLEN=0).
                self.assertEqual(coal_off["ar_count"], 32)
                self.assertEqual(coal_off["aw_count"], 32)
                self.assertEqual(coal_off["ar_lens"], [0] * 32)
                self.assertEqual(coal_off["aw_lens"], [0] * 32)

                # coalesce=True: 1 single 32-beat AR (ARLEN=31) and 1 single 32-beat AW (AWLEN=31) -> 32x drop!
                self.assertEqual(coal_on["ar_count"], 1)
                self.assertEqual(coal_on["aw_count"], 1)
                self.assertEqual(coal_on["ar_lens"], [31])
                self.assertEqual(coal_on["aw_lens"], [31])

                # Exact cycle reduction: write path eliminates 31 AW handshakes/bubbles; total cycles drop sharply.
                self.assertLess(coal_on["wr_cycles"], coal_off["wr_cycles"])
                self.assertLess(coal_on["total_cycles"], coal_off["total_cycles"])
                if not pipelined_issue:
                    self.assertLess(coal_on["rd_cycles"], coal_off["rd_cycles"])

    def test_non_power_of_two_row_bytes_and_tensor_dma_facade_forwarding(self):
        # 10 contiguous rows x 96 B (3 beats/row on 256-bit bus) = 30 beats -> 1 AR (ARLEN=29), 1 AW (AWLEN=29).
        num_rows = 10
        row_bytes = 96
        total_beats = 30
        total_bytes = num_rows * row_bytes
        rd_base = 0x1000
        wr_base = 0x2000

        src_bytes = bytes(((i * 53 + 19) & 0xFF) for i in range(total_bytes))
        wr_words = [_pattern_word(73, i, 32) for i in range(total_beats)]

        for coalesce in (True, False):
            with self.subTest(coalesce_contiguous_rows=coalesce):
                mem = SparseByteMemory(default_byte=0xC7)
                mem.write_bytes(rd_base, src_bytes)
                dma = TensorDMA(
                    mode                     = "axi",
                    data_width               = 256,
                    phys_addr_width          = 48,
                    rdata_fifo_depth         = 64,
                    wdata_fifo_depth         = 64,
                    cmd_fifo_depth           = 32,
                    fifo_ram_style           = "block",
                    pipelined_issue          = True,
                    coalesce_contiguous_rows = coalesce,
                )
                self.assertIsInstance(dma.backend, TensorDMAAXI)
                self.assertEqual(dma.backend.coalesce_contiguous_rows, coalesce)

                cfg = AXI4ResponderConfig(
                    addr_width         = 48,
                    mem_addr_bits      = 31,
                    data_width         = 256,
                    id_width           = 1,
                    max_rd_outstanding = 16,
                    max_wr_outstanding = 16,
                    read_latency       = 4,
                    write_b_latency    = 2,
                    max_cycles         = 800,
                )
                resp = MigenAXI4MIGResponder(dma.m_axi, cfg, mem=mem, monitor_ref_mem=True)

                def tb():
                    yield from _send_rd_cmd(dma, rd_base, row_bytes, num_rows=num_rows, row_stride=row_bytes)
                    beats = yield from _collect_rd_words(dma, total_beats, max_cycles=300)
                    got = b"".join(w.to_bytes(32, "little") for w, _, _ in beats)
                    self.assertEqual(got, src_bytes)
                    self.assertEqual(beats[0][1], 1)
                    self.assertEqual(beats[-1][2], 1)

                    yield from _send_wr_cmd(dma, wr_base, row_bytes, num_rows=num_rows, row_stride=row_bytes)
                    yield from _send_wr_words(dma, wr_words)
                    for _ in range(300):
                        yield
                        if (yield dma.wr_done) and (yield dma.b_pending) == 0:
                            break
                    else:
                        raise AssertionError("wr_done timeout")
                    self.assertEqual((yield dma.dma_err), 0)

                run_simulation(dma, [tb(), resp.generator()])
                resp.responder.assert_clean_and_drained()
                self.assertEqual(
                    resp.mem.read_bytes(wr_base, total_bytes),
                    b"".join(w.to_bytes(32, "little") for w in wr_words),
                )
                if coalesce:
                    self.assertEqual([(tx["addr"], tx["len"]) for tx in resp.responder.ar_log], [(rd_base, 29)])
                    self.assertEqual([(tx["addr"], tx["len"]) for tx in resp.responder.aw_log], [(wr_base, 29)])
                else:
                    self.assertEqual(len(resp.responder.ar_log), num_rows)
                    self.assertEqual(len(resp.responder.aw_log), num_rows)
                    self.assertTrue(all(tx["len"] == 2 for tx in resp.responder.ar_log))
                    self.assertTrue(all(tx["len"] == 2 for tx in resp.responder.aw_log))

    def test_back_to_back_coalesced_descriptors_preserve_framing_and_1_ar_per_cycle(self):
        # 4 back-to-back contiguous multi-row descriptors -> 4 coalesced ARs issued on 4 consecutive cycles!
        cmds = [
            (0x1000, 32, 8, 32),   # 8 beats -> ARLEN=7
            (0x2000, 64, 4, 64),   # 8 beats -> ARLEN=7
            (0x3000, 32, 16, 32),  # 16 beats -> ARLEN=15
            (0x4000, 96, 3, 96),   # 9 beats -> ARLEN=8
        ]
        mem = SparseByteMemory(default_byte=0x00)
        expected_segs = []
        total_beats = 0
        for idx, (base, rbytes, nrows, rstride) in enumerate(cmds):
            nbytes = rbytes * nrows
            buf = bytes(((idx * 41 + j * 13 + 7) & 0xFF) for j in range(nbytes))
            mem.write_bytes(base, buf)
            expected_segs.append(buf)
            total_beats += nbytes // 32

        dut = TensorDMAAXI(
            data_width               = 256,
            phys_addr_width          = 48,
            rdata_fifo_depth         = 64,
            cmd_fifo_depth           = 32,
            fifo_ram_style           = "block",
            pipelined_issue          = True,
            coalesce_contiguous_rows = True,
        )
        cfg = AXI4ResponderConfig(
            addr_width         = 48,
            mem_addr_bits      = 31,
            data_width         = 256,
            id_width           = 1,
            max_rd_outstanding = 16,
            read_latency       = 6,
            max_cycles         = 600,
        )
        resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem, monitor_ref_mem=True)
        collected: list[tuple[int, int, int]] = []

        def cmd_feeder():
            for base, rbytes, nrows, rstride in cmds:
                yield dut.rd_cmd.base.eq(base)
                yield dut.rd_cmd.row_bytes.eq(rbytes)
                yield dut.rd_cmd.num_rows.eq(nrows)
                yield dut.rd_cmd.row_stride.eq(rstride)
                yield dut.rd_cmd.onchip.eq(0)
                yield dut.rd_cmd.valid.eq(1)
                while True:
                    yield
                    if (yield dut.rd_cmd.ready):
                        break
            yield dut.rd_cmd.valid.eq(0)

        def data_sink():
            yield dut.rd_data.ready.eq(1)
            for _ in range(400):
                yield
                if (yield dut.rd_data.valid):
                    collected.append((
                        int((yield dut.rd_data.data)),
                        int((yield dut.rd_data.first)),
                        int((yield dut.rd_data.last)),
                    ))
                    if len(collected) == total_beats:
                        break
            else:
                raise AssertionError(f"rd_data timeout ({len(collected)}/{total_beats})")
            yield dut.rd_data.ready.eq(0)
            for _ in range(50):
                yield
                if (yield dut.rd_idle):
                    break
            else:
                raise AssertionError("rd_idle timeout")

        run_simulation(dut, [cmd_feeder(), data_sink(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertEqual(
            [(tx["addr"], tx["beats"]) for tx in resp.responder.ar_log],
            [(0x1000, 8), (0x2000, 8), (0x3000, 16), (0x4000, 9)],
        )
        m = _ar_issue_metrics(resp.responder.ar_log)
        self.assertEqual(m["span_cycles"], 4)
        self.assertAlmostEqual(m["ar_per_cycle"], 1.0, places=6)

        pos = 0
        for exp in expected_segs:
            nb = len(exp) // 32
            seg = collected[pos : pos + nb]
            got = b"".join(w.to_bytes(32, "little") for w, _, _ in seg)
            self.assertEqual(got, exp)
            self.assertEqual(seg[0][1], 1)
            self.assertEqual(seg[-1][2], 1)
            self.assertTrue(all(f == 0 for _, f, _ in seg[1:]))
            self.assertTrue(all(l == 0 for _, _, l in seg[:-1]))
            pos += nb


# 2. 4 KiB Boundary & >256-Beat Coalesced Splits Across {32, 64, 128, 256}-bit --------------------

class TestTensorDMAAXICoalesced4KAnd256BeatSplits(unittest.TestCase):
    def test_4k_straddling_32x32b_coalesces_into_2_bursts_at_0x1000(self):
        # base=0x0E00, 32 rows x 32 B = 1024 B -> splits strictly at 0x1000 into [16, 16] beats!
        rd_base = 0x0E00
        wr_base = 0x4E00
        num_rows = 32
        row_bytes = 32
        total_bytes = num_rows * row_bytes
        src_bytes = bytes(((i * 29 + 5) & 0xFF) for i in range(total_bytes))
        wr_words = [_pattern_word(19, i, 32) for i in range(num_rows)]

        mem = SparseByteMemory(default_byte=0xEE)
        mem.write_bytes(rd_base, src_bytes)

        dut = TensorDMAAXI(
            data_width               = 256,
            phys_addr_width          = 48,
            rdata_fifo_depth         = 64,
            wdata_fifo_depth         = 64,
            cmd_fifo_depth           = 32,
            fifo_ram_style           = "block",
            pipelined_issue          = True,
            coalesce_contiguous_rows = True,
        )
        cfg = AXI4ResponderConfig(
            addr_width         = 48,
            mem_addr_bits      = 31,
            data_width         = 256,
            id_width           = 1,
            max_rd_outstanding = 8,
            max_wr_outstanding = 4,
            read_latency       = 4,
            write_b_latency    = 2,
            max_cycles         = 800,
        )
        resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem, monitor_ref_mem=True)

        def tb():
            yield from _send_rd_cmd(dut, rd_base, row_bytes, num_rows=num_rows, row_stride=row_bytes)
            beats = yield from _collect_rd_words(dut, num_rows, max_cycles=300)
            got = b"".join(w.to_bytes(32, "little") for w, _, _ in beats)
            self.assertEqual(got, src_bytes)
            self.assertEqual(beats[0][1], 1)
            self.assertEqual(beats[-1][2], 1)
            self.assertTrue(all(f == 0 for _, f, _ in beats[1:]))
            self.assertTrue(all(l == 0 for _, _, l in beats[:-1]))

            yield from _send_wr_cmd(dut, wr_base, row_bytes, num_rows=num_rows, row_stride=row_bytes)
            yield from _send_wr_words(dut, wr_words)
            for _ in range(300):
                yield
                if (yield dut.wr_done) and (yield dut.b_pending) == 0:
                    break
            else:
                raise AssertionError("wr_done timeout")
            self.assertEqual((yield dut.dma_err), 0)

        run_simulation(dut, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertLessEqual(resp.cycles, 800)

        # 2 coalesced bursts (16 + 16 beats) instead of 32 separate 1-beat bursts!
        self.assertEqual([(tx["addr"], tx["beats"]) for tx in resp.responder.ar_log], [(0x0E00, 16), (0x1000, 16)])
        self.assertEqual([(tx["addr"], tx["beats"]) for tx in resp.responder.aw_log], [(0x4E00, 16), (0x5000, 16)])
        # Both split ARs issue back-to-back at 1.000 AR/cycle.
        self.assertEqual(_ar_issue_metrics(resp.responder.ar_log)["span_cycles"], 2)
        self.assertEqual(
            resp.mem.read_bytes(wr_base, total_bytes),
            b"".join(w.to_bytes(32, "little") for w in wr_words),
        )
        self.assertEqual(resp.mem.read_bytes(wr_base - 32, 32), b"\xEE" * 32)
        self.assertEqual(resp.mem.read_bytes(wr_base + total_bytes, 32), b"\xEE" * 32)

    def test_gt_256_beats_and_multipage_4k_splits_across_all_bus_widths(self):
        # Exercises BOTH the 256-beat AXI4 cap (AxLEN <= 255) AND 4 KiB page splitting on coalesced 2D transfers:
        #   - 256-bit (32 B/beat): 50 rows x 96 B (150 beats) @ 0x0FC0 -> [2, 128, 20] @ [0x0FC0, 0x1000, 0x2000]
        #   - 128-bit (16 B/beat): 300 rows x 16 B (300 beats) @ 0x1000 -> [256, 44] @ [0x1000, 0x2000]
        #   -  64-bit ( 8 B/beat): 300 rows x  8 B (300 beats) @ 0x1000 -> [256, 44] @ [0x1000, 0x1800] (intra-4KiB 256-beat cap!)
        #   -  32-bit ( 4 B/beat): 65 rows x 16 B (260 beats) @ 0x0BFC -> [256, 1, 3] @ [0x0BFC, 0x0FFC, 0x1000]
        cases = [
            (256, 0x0FC0, 96, 50,  [2, 128, 20], [0x0FC0, 0x1000, 0x2000]),
            (128, 0x1000, 16, 300, [256, 44],    [0x1000, 0x2000]),
            (64,  0x1000, 8,  300, [256, 44],    [0x1000, 0x1800]),
            (32,  0x0BFC, 16, 65,  [256, 1, 3],  [0x0BFC, 0x0FFC, 0x1000]),
        ]
        for dw, base, row_bytes, num_rows, exp_beats, exp_addrs in cases:
            with self.subTest(data_width=dw, num_rows=num_rows, row_bytes=row_bytes):
                bpb = dw // 8
                total_bytes = row_bytes * num_rows
                total_beats = total_bytes // bpb
                dst_base = base + 0x4000
                exp_wr_addrs = [a + 0x4000 for a in exp_addrs]

                src_bytes = bytes(((i * 31 + dw + 7) & 0xFF) for i in range(total_bytes))
                mem = SparseByteMemory(default_byte=0xDD)
                mem.write_bytes(base, src_bytes)

                dut = TensorDMAAXI(
                    data_width               = dw,
                    phys_addr_width          = 48,
                    rdata_fifo_depth         = 64,
                    wdata_fifo_depth         = 64,
                    cmd_fifo_depth           = 32,
                    fifo_ram_style           = "block" if dw >= 128 else "auto",
                    pipelined_issue          = True,
                    coalesce_contiguous_rows = True,
                )
                cfg = AXI4ResponderConfig(
                    addr_width         = 48,
                    mem_addr_bits      = 31,
                    data_width         = dw,
                    id_width           = 1,
                    max_rd_outstanding = 8,
                    max_wr_outstanding = 4,
                    read_latency       = 2,
                    write_b_latency    = 2,
                    max_cycles         = 1400,
                )
                resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem, monitor_ref_mem=True)

                def tb():
                    yield from _send_rd_cmd(dut, base, row_bytes, num_rows=num_rows, row_stride=row_bytes)
                    beats = yield from _collect_rd_words(dut, total_beats, max_cycles=700)
                    got = b"".join(w.to_bytes(bpb, "little") for w, _, _ in beats)
                    self.assertEqual(got, src_bytes)
                    self.assertEqual(beats[0][1], 1)
                    self.assertEqual(beats[-1][2], 1)

                    wr_words = [w for w, _, _ in beats]
                    yield from _send_wr_cmd(dut, dst_base, row_bytes, num_rows=num_rows, row_stride=row_bytes)
                    yield from _send_wr_words(dut, wr_words)
                    for _ in range(500):
                        yield
                        if (yield dut.wr_done) and (yield dut.b_pending) == 0:
                            break
                    else:
                        raise AssertionError(f"wr_done timeout (dw={dw})")
                    self.assertEqual((yield dut.dma_err), 0)

                run_simulation(dut, [tb(), resp.generator()])
                resp.responder.assert_clean_and_drained()
                self.assertLessEqual(resp.cycles, 1400)
                self.assertEqual([tx["beats"] for tx in resp.responder.ar_log], exp_beats)
                self.assertEqual([tx["addr"] for tx in resp.responder.ar_log], exp_addrs)
                self.assertTrue(all(tx["len"] <= 255 for tx in resp.responder.ar_log))
                self.assertEqual([tx["beats"] for tx in resp.responder.aw_log], exp_beats)
                self.assertEqual([tx["addr"] for tx in resp.responder.aw_log], exp_wr_addrs)
                self.assertTrue(all(tx["len"] <= 255 for tx in resp.responder.aw_log))
                self.assertEqual(resp.mem.read_bytes(dst_base, total_bytes), src_bytes)
                self.assertEqual(resp.mem.read_bytes(dst_base - bpb, bpb), b"\xDD" * bpb)
                self.assertEqual(resp.mem.read_bytes(dst_base + total_bytes, bpb), b"\xDD" * bpb)


# 3. Strict Non-Contiguous, Sub-Beat Alignment & OOB Safety Fallbacks ------------------------------

class TestTensorDMAAXICoalescingSafetyFallbacks(unittest.TestCase):
    def test_strided_2d_matrix_does_not_coalesce_and_preserves_gaps(self):
        # row_bytes=32, row_stride=64, num_rows=8 -> exact 8 per-row ARs & 8 per-row AWs, gaps untouched!
        num_rows = 8
        row_bytes = 32
        row_stride = 64
        rd_base = 0x1000
        wr_base = 0x3000

        mem = SparseByteMemory(default_byte=0x5A)
        exp_rd = []
        for r in range(num_rows):
            row = bytes(((r * 43 + j * 9 + 1) & 0xFF) for j in range(row_bytes))
            mem.write_bytes(rd_base + r * row_stride, row)
            # Fill inter-row gap with sentinel bytes that MUST NEVER appear in rd_data.
            mem.write_bytes(rd_base + r * row_stride + row_bytes, b"\xFF" * (row_stride - row_bytes))
            exp_rd.append(row)
        wr_words = [_pattern_word(83, r, 32) for r in range(num_rows)]

        dut = TensorDMAAXI(
            data_width               = 256,
            phys_addr_width          = 48,
            rdata_fifo_depth         = 64,
            wdata_fifo_depth         = 64,
            cmd_fifo_depth           = 32,
            fifo_ram_style           = "block",
            pipelined_issue          = True,
            coalesce_contiguous_rows = True,
        )
        cfg = AXI4ResponderConfig(
            addr_width         = 48,
            mem_addr_bits      = 31,
            data_width         = 256,
            id_width           = 1,
            max_rd_outstanding = 16,
            max_wr_outstanding = 8,
            read_latency       = 4,
            write_b_latency    = 2,
            max_cycles         = 800,
        )
        resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem, monitor_ref_mem=True)

        def tb():
            yield from _send_rd_cmd(dut, rd_base, row_bytes, num_rows=num_rows, row_stride=row_stride)
            beats = yield from _collect_rd_words(dut, num_rows, max_cycles=300)
            got = b"".join(w.to_bytes(32, "little") for w, _, _ in beats)
            self.assertEqual(got, b"".join(exp_rd))
            self.assertEqual(beats[0][1], 1)
            self.assertEqual(beats[-1][2], 1)

            yield from _send_wr_cmd(dut, wr_base, row_bytes, num_rows=num_rows, row_stride=row_stride)
            yield from _send_wr_words(dut, wr_words)
            for _ in range(300):
                yield
                if (yield dut.wr_done) and (yield dut.b_pending) == 0:
                    break
            else:
                raise AssertionError("wr_done timeout")
            self.assertEqual((yield dut.dma_err), 0)

        run_simulation(dut, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertEqual(
            [(tx["addr"], tx["len"]) for tx in resp.responder.ar_log],
            [(rd_base + r * row_stride, 0) for r in range(num_rows)],
        )
        self.assertEqual(
            [(tx["addr"], tx["len"]) for tx in resp.responder.aw_log],
            [(wr_base + r * row_stride, 0) for r in range(num_rows)],
        )
        for r in range(num_rows):
            self.assertEqual(resp.mem.read_bytes(wr_base + r * row_stride, row_bytes), wr_words[r].to_bytes(32, "little"))
            # Inter-row 32-byte gap MUST remain 0x5A untouched!
            self.assertEqual(resp.mem.read_bytes(wr_base + r * row_stride + row_bytes, 32), b"\x5A" * 32)

    def test_zero_stride_and_overlapping_stride_do_not_coalesce(self):
        mem = SparseByteMemory(default_byte=0x00)
        row0 = bytes(((j * 7 + 3) & 0xFF) for j in range(32))
        row1 = bytes(((j * 11 + 5) & 0xFF) for j in range(32))
        row2 = bytes(((j * 13 + 9) & 0xFF) for j in range(32))
        row3 = bytes(((j * 17 + 1) & 0xFF) for j in range(32))
        mem.write_bytes(0x1000, row0 + row1 + row2 + row3)

        dut = TensorDMAAXI(
            data_width               = 256,
            phys_addr_width          = 48,
            rdata_fifo_depth         = 64,
            cmd_fifo_depth           = 32,
            fifo_ram_style           = "block",
            pipelined_issue          = True,
            coalesce_contiguous_rows = True,
        )
        cfg = AXI4ResponderConfig(
            addr_width         = 48,
            mem_addr_bits      = 31,
            data_width         = 256,
            id_width           = 1,
            max_rd_outstanding = 16,
            read_latency       = 2,
            max_cycles         = 600,
        )
        resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem, monitor_ref_mem=True)

        def tb():
            # A. Broadcast read: row_stride=0, num_rows=4 -> 4 separate reads of 0x1000.
            yield from _send_rd_cmd(dut, 0x1000, 32, num_rows=4, row_stride=0)
            beats_bc = yield from _collect_rd_words(dut, 4, max_cycles=150)
            self.assertEqual(b"".join(w.to_bytes(32, "little") for w, _, _ in beats_bc), row0 * 4)

            # B. Overlapping rows: row_bytes=64, row_stride=32, num_rows=3 -> 3 x 2-beat bursts.
            yield from _send_rd_cmd(dut, 0x1000, 64, num_rows=3, row_stride=32)
            beats_ov = yield from _collect_rd_words(dut, 6, max_cycles=150)
            self.assertEqual(
                b"".join(w.to_bytes(32, "little") for w, _, _ in beats_ov),
                (row0 + row1) + (row1 + row2) + (row2 + row3),
            )
            for _ in range(30):
                yield
                if (yield dut.rd_idle):
                    break

        run_simulation(dut, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertEqual(
            [(tx["addr"], tx["beats"]) for tx in resp.responder.ar_log],
            [(0x1000, 1), (0x1000, 1), (0x1000, 1), (0x1000, 1), (0x1000, 2), (0x1020, 2), (0x1040, 2)],
        )

    def test_sub_beat_row_bytes_never_coalesces_and_matches_alignment_contract(self):
        # On 256-bit (32 B/beat) bus:
        #   - row_bytes=16, num_rows=2, row_stride=16 (total=32 B IS 32B-aligned!)
        #   - row_bytes=16, num_rows=4, row_stride=16 (total=64 B IS 32B-aligned!)
        #   - row_bytes=48, num_rows=2, row_stride=48 (total=96 B IS 32B-aligned!)
        # MUST NEVER coalesce across sub-beat rows; MUST enforce identical per-row beat alignment
        # rejection (`dma_err=1`, 0 AR/AW, untouched memory, clean soft_reset recovery) as
        # `coalesce_contiguous_rows=False`.
        sub_beat_cases = [
            (False, 0x1000, 16, 2, 16),
            (True,  0x1000, 16, 2, 16),
            (False, 0x1000, 16, 4, 16),
            (True,  0x1000, 16, 4, 16),
            (False, 0x1000, 48, 2, 48),
            (True,  0x1000, 48, 2, 48),
        ]
        for is_write, base, rbytes, nrows, rstride in sub_beat_cases:
            for coalesce in (True, False):
                with self.subTest(is_write=is_write, rbytes=rbytes, nrows=nrows, coalesce=coalesce):
                    mem = SparseByteMemory(default_byte=0x6B)
                    dut = TensorDMAAXI(
                        data_width               = 256,
                        phys_addr_width          = 48,
                        rdata_fifo_depth         = 32,
                        wdata_fifo_depth         = 32,
                        cmd_fifo_depth           = 16,
                        fifo_ram_style           = "block",
                        pipelined_issue          = True,
                        coalesce_contiguous_rows = coalesce,
                    )
                    cfg = AXI4ResponderConfig(
                        addr_width    = 48,
                        mem_addr_bits = 31,
                        data_width    = 256,
                        id_width      = 1,
                        max_cycles    = 200,
                    )
                    resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem)

                    def tb():
                        if is_write:
                            yield from _send_wr_cmd(dut, base, rbytes, num_rows=nrows, row_stride=rstride)
                        else:
                            yield from _send_rd_cmd(dut, base, rbytes, num_rows=nrows, row_stride=rstride)
                        for _ in range(15):
                            yield
                        self.assertEqual((yield dut.dma_err), 1)
                        yield dut.soft_reset.eq(1)
                        yield
                        yield dut.soft_reset.eq(0)
                        yield
                        self.assertEqual((yield dut.dma_err), 0)

                    run_simulation(dut, [tb(), resp.generator()])
                    resp.responder.assert_clean_and_drained()
                    self.assertEqual(resp.responder.ar_log, [])
                    self.assertEqual(resp.responder.aw_log, [])
                    self.assertEqual(resp.mem.read_bytes(base, 128), b"\x6B" * 128)

        # Contrast: on 128-bit (16 B/beat) bus, row_bytes=16, num_rows=4, row_stride=16 IS beat-aligned
        # and coalesces cleanly into 1 single 4-beat burst with exact full WSTRB (0xFFFF)!
        mem128 = SparseByteMemory(default_byte=0x44)
        wr_words_128 = [_pattern_word(23, i, 16) for i in range(4)]
        dut128 = TensorDMAAXI(
            data_width               = 128,
            phys_addr_width          = 48,
            wdata_fifo_depth         = 32,
            cmd_fifo_depth           = 16,
            fifo_ram_style           = "block",
            pipelined_issue          = True,
            coalesce_contiguous_rows = True,
        )
        cfg128 = AXI4ResponderConfig(
            addr_width    = 48,
            mem_addr_bits = 31,
            data_width    = 128,
            id_width      = 1,
            max_cycles    = 300,
        )
        resp128 = MigenAXI4MIGResponder(dut128.m_axi, cfg128, mem=mem128, monitor_ref_mem=True)

        def tb128():
            yield from _send_wr_cmd(dut128, 0x1000, 16, num_rows=4, row_stride=16)
            yield from _send_wr_words(dut128, wr_words_128)
            for _ in range(100):
                yield
                if (yield dut128.wr_done) and (yield dut128.b_pending) == 0:
                    break
            else:
                raise AssertionError("128-bit coalesced write timeout")
            self.assertEqual((yield dut128.dma_err), 0)

        run_simulation(dut128, [tb128(), resp128.generator()])
        resp128.responder.assert_clean_and_drained()
        self.assertEqual([(tx["addr"], tx["len"]) for tx in resp128.responder.aw_log], [(0x1000, 3)])
        self.assertEqual([w["strb"] for w in resp128.responder.w_log], [0xFFFF] * 4)
        self.assertEqual(
            resp128.mem.read_bytes(0x1000, 64),
            b"".join(w.to_bytes(16, "little") for w in wr_words_128),
        )

    def test_contiguous_partial_oob_never_emits_oob_beat_and_latches_dma_err(self):
        # Non-4KiB vram_bytes=0x1020: row 0 [0x1000..0x1020) is in-bounds, row 1 [0x1020..0x1040) is OOB!
        # Coalescing MUST decline and fall back to per-row OOB detection: only row 0 issues, row 1
        # is blocked (ZERO OOB beats on AXI!), and dma_err latches cleanly (for both read and write).
        for pipelined_issue in (True, False):
            with self.subTest(pipelined_issue=pipelined_issue):
                mem = SparseByteMemory(default_byte=0x77)
                row0_bytes = bytes(((j * 9 + 1) & 0xFF) for j in range(32))
                mem.write_bytes(0x1000, row0_bytes)

                dut = TensorDMAAXI(
                    data_width               = 256,
                    phys_addr_width          = 48,
                    vram_bytes               = 0x1020,
                    rdata_fifo_depth         = 32,
                    wdata_fifo_depth         = 32,
                    cmd_fifo_depth           = 16,
                    fifo_ram_style           = "block",
                    pipelined_issue          = pipelined_issue,
                    coalesce_contiguous_rows = True,
                )
                cfg = AXI4ResponderConfig(
                    addr_width    = 48,
                    mem_addr_bits = 31,
                    data_width    = 256,
                    id_width      = 1,
                    max_cycles    = 500,
                )
                resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem)
                wr0 = _pattern_word(55, 0, 32)

                def tb():
                    # 1) Read OOB on row 1.
                    yield from _send_rd_cmd(dut, 0x1000, 32, num_rows=2, row_stride=32)
                    beats = yield from _collect_rd_words(dut, 1, max_cycles=100)
                    self.assertEqual(beats[0][0].to_bytes(32, "little"), row0_bytes)
                    for _ in range(30):
                        yield
                        if (yield dut.dma_err) and (yield dut.rd_inflight_beats) == 0:
                            break
                    else:
                        raise AssertionError("contiguous row-1 read OOB did not latch dma_err")
                    yield dut.soft_reset.eq(1)
                    yield
                    yield dut.soft_reset.eq(0)
                    yield
                    self.assertEqual((yield dut.dma_err), 0)

                    # 2) Write OOB on row 1.
                    yield from _send_wr_cmd(dut, 0x1000, 32, num_rows=2, row_stride=32)
                    yield from _send_wr_words(dut, [wr0])
                    for _ in range(100):
                        yield
                        if (yield dut.dma_err) and (yield dut.wr_done):
                            break
                    else:
                        raise AssertionError("contiguous row-1 write OOB did not latch dma_err")
                    yield dut.soft_reset.eq(1)
                    yield
                    yield dut.soft_reset.eq(0)
                    yield
                    self.assertEqual((yield dut.dma_err), 0)

                run_simulation(dut, [tb(), resp.generator()])
                resp.responder.assert_clean_and_drained()
                # ONLY the single in-bounds 1-beat burst at 0x1000 may ever appear on AR/AW!
                self.assertEqual([(tx["addr"], tx["beats"]) for tx in resp.responder.ar_log], [(0x1000, 1)])
                self.assertEqual([(tx["addr"], tx["beats"]) for tx in resp.responder.aw_log], [(0x1000, 1)])
                self.assertEqual(resp.mem.read_bytes(0x1000, 32), wr0.to_bytes(32, "little"))
                self.assertEqual(resp.mem.read_bytes(0x1020, 32), b"\x77" * 32)


# 4. Mid-Coalesced-Burst Abort, Error Latching & Multi-Width Heavy Random Backpressure -------------

class TestTensorDMAAXICoalescingAbortErrorBackpressure(unittest.TestCase):
    def test_mid_coalesced_burst_write_abort_zero_strobe_and_recovery(self):
        # Coalesced 4 KiB-crossing write: base=0x0E00, 32 rows x 32 B -> Burst 0 (16 beats @ 0x0E00)
        # + Burst 1 (16 beats @ 0x1000). Abort after 2 W beats of Burst 0:
        #   - Remaining 14 W beats of Burst 0 finish with WSTRB=0 up to WLAST=1!
        #   - Burst 1 (@ 0x1000) is NEVER issued!
        #   - BVALID drains cleanly, memory [0x0E40..0x1200) stays untouched (0x5A)!
        #   - Follow-up coalesced write succeeds bit-exactly!
        mem = SparseByteMemory(default_byte=0x5A)
        dut = TensorDMAAXI(
            data_width               = 256,
            phys_addr_width          = 48,
            wdata_fifo_depth         = 64,
            cmd_fifo_depth           = 32,
            fifo_ram_style           = "block",
            pipelined_issue          = True,
            coalesce_contiguous_rows = True,
        )
        cfg = AXI4ResponderConfig(
            addr_width         = 48,
            mem_addr_bits      = 31,
            data_width         = 256,
            id_width           = 1,
            max_wr_outstanding = 4,
            write_b_latency    = 3,
            max_cycles         = 1000,
        )
        resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem, abort_sig=dut.draining)
        _set_responder_holds(resp, hold_w=True, hold_b=True)
        init_words = [_pattern_word(11, i, 32) for i in range(2)]
        follow_words = [_pattern_word(91, i, 32) for i in range(16)]

        def tb():
            yield from _send_wr_cmd(dut, 0x0E00, 32, num_rows=32, row_stride=32)
            yield from _send_wr_words(dut, init_words)

            # Allow exactly 1 beat to stall on W after AW0 commits, then release 2 beats & re-hold.
            for _ in range(80):
                yield
                if len(resp.responder.aw_log) == 1 and (yield dut.m_axi.w.valid):
                    break
            else:
                raise AssertionError("AW0/W0 did not become active")

            resp.responder.hold_w = False
            for _ in range(40):
                yield
                if len(resp.responder.w_log) == 2:
                    break
            else:
                raise AssertionError("first 2 W beats did not commit")
            resp.responder.hold_w = True

            yield dut.abort.eq(1)
            yield
            yield dut.abort.eq(0)
            for _ in range(10):
                yield
                if (yield dut.draining):
                    break
            else:
                raise AssertionError("abort did not enter draining")

            resp.responder.hold_w = False
            for _ in range(120):
                yield
                if len(resp.responder.w_log) == 16:
                    break
            else:
                raise AssertionError("zero-strobe W drain did not reach 16 beats")
            self.assertEqual((yield dut.draining), 1)
            self.assertEqual((yield dut.wr_done), 0)
            self.assertEqual((yield dut.b_pending), 1)

            resp.responder.hold_b = False
            for _ in range(100):
                yield
                if not (yield dut.draining) and (yield dut.wr_done):
                    break
            else:
                raise AssertionError("B drain timeout after coalesced write abort")
            self.assertEqual(len(resp.responder.aw_log), 1)
            self.assertEqual((yield dut.b_pending), 0)
            self.assertEqual((yield dut.dma_err), 0)

            # Follow-up 16x32B coalesced write succeeds cleanly as a single 16-beat AW!
            yield from _send_wr_cmd(dut, 0x3000, 32, num_rows=16, row_stride=32)
            yield from _send_wr_words(dut, follow_words)
            for _ in range(200):
                yield
                if (yield dut.wr_done) and (yield dut.b_pending) == 0:
                    break
            else:
                raise AssertionError("follow-up coalesced write timeout")
            self.assertEqual((yield dut.dma_err), 0)

        run_simulation(dut, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertEqual([(tx["addr"], tx["beats"]) for tx in resp.responder.aw_log], [(0x0E00, 16), (0x3000, 16)])
        # First 2 beats had full WSTRB, beats 2..15 had WSTRB=0 with WLAST on beat 15.
        w_burst0 = resp.responder.w_log[:16]
        self.assertEqual([w["strb"] for w in w_burst0[:2]], [0xFFFFFFFF, 0xFFFFFFFF])
        self.assertTrue(all(w["strb"] == 0 for w in w_burst0[2:]))
        self.assertEqual(w_burst0[-1]["last"], 1)
        self.assertEqual(
            resp.mem.read_bytes(0x0E00, 64),
            b"".join(w.to_bytes(32, "little") for w in init_words),
        )
        self.assertEqual(resp.mem.read_bytes(0x0E40, 1024 - 64), b"\x5A" * (1024 - 64))
        self.assertEqual(
            resp.mem.read_bytes(0x3000, 512),
            b"".join(w.to_bytes(32, "little") for w in follow_words),
        )

        # Subcase B: abort while coalesced AWVALID=1, AWREADY=0 with beat 0 preloaded in w_buf.
        # Must preserve AWVALID stability until AWREADY=1 and emit all 8 W beats with WSTRB=0.
        mem_b = SparseByteMemory(default_byte=0x7E)
        dut_b = TensorDMAAXI(
            data_width               = 256,
            phys_addr_width          = 48,
            wdata_fifo_depth         = 64,
            cmd_fifo_depth           = 32,
            fifo_ram_style           = "block",
            pipelined_issue          = True,
            coalesce_contiguous_rows = True,
        )
        cfg_b = AXI4ResponderConfig(
            addr_width         = 48,
            mem_addr_bits      = 31,
            data_width         = 256,
            id_width           = 1,
            max_wr_outstanding = 4,
            write_b_latency    = 2,
            max_cycles         = 600,
        )
        resp_b = MigenAXI4MIGResponder(dut_b.m_axi, cfg_b, mem=mem_b)
        _set_responder_holds(resp_b, hold_aw=True)

        def tb_b():
            yield from _send_wr_cmd(dut_b, 0x3000, 32, num_rows=8, row_stride=32)
            yield from _send_wr_words(dut_b, [_pattern_word(99, i, 32) for i in range(4)])
            for _ in range(20):
                yield
            self.assertEqual((yield dut_b.m_axi.aw.valid), 1)
            self.assertEqual((yield dut_b.m_axi.aw.len), 7)
            self.assertEqual((yield dut_b.m_axi.w.valid), 0)

            yield dut_b.abort.eq(1)
            yield
            yield dut_b.abort.eq(0)
            for _ in range(5):
                yield
            self.assertEqual((yield dut_b.draining), 1)
            self.assertEqual((yield dut_b.m_axi.aw.valid), 1)

            resp_b.responder.hold_aw = False
            for _ in range(150):
                yield
                if not (yield dut_b.draining) and (yield dut_b.wr_done):
                    break
            else:
                raise AssertionError("stalled-AW coalesced abort drain timeout")
            self.assertEqual((yield dut_b.b_pending), 0)

        run_simulation(dut_b, [tb_b(), resp_b.generator()])
        resp_b.responder.assert_clean_and_drained()
        self.assertEqual([(tx["addr"], tx["beats"]) for tx in resp_b.responder.aw_log], [(0x3000, 8)])
        self.assertEqual(len(resp_b.responder.w_log), 8)
        self.assertTrue(all(w["strb"] == 0 for w in resp_b.responder.w_log))
        self.assertEqual(resp_b.mem.read_bytes(0x3000, 256), b"\x7E" * 256)

    def test_mid_coalesced_burst_read_abort_and_slverr_decerr_recovery(self):
        # 1) Read abort mid-coalesced-burst (160 rows x 32 B @ 0x0E00 -> [16, 128, 16] beats) + recovery.
        # 2) Sticky RRESP SLVERR & BRESP DECERR during coalesced transfers + clean soft_reset recovery.
        mem = SparseByteMemory(default_byte=0x22)
        mem.write_bytes(0x0E00, bytes(((i * 3 + 5) & 0xFF) for i in range(160 * 32)))
        clean_rd_exp = bytes(((i * 19 + 7) & 0xFF) for i in range(8 * 32))
        mem.write_bytes(0x6000, clean_rd_exp)

        dut = TensorDMAAXI(
            data_width               = 256,
            phys_addr_width          = 48,
            rdata_fifo_depth         = 64,
            wdata_fifo_depth         = 64,
            cmd_fifo_depth           = 32,
            fifo_ram_style           = "block",
            pipelined_issue          = True,
            coalesce_contiguous_rows = True,
        )
        cfg = AXI4ResponderConfig(
            addr_width         = 48,
            mem_addr_bits      = 31,
            data_width         = 256,
            id_width           = 1,
            max_rd_outstanding = 8,
            max_wr_outstanding = 4,
            read_latency       = 6,
            write_b_latency    = 2,
            max_cycles         = 1400,
            # Inject SLVERR on the post-abort coalesced read (injected via tx_index after checking).
            r_error_rules      = (ErrorInjectionRule(resp=AXI_RESP_SLVERR, addr_min=0x7000, addr_max=0x7100, beat_idx=3),),
            b_error_rules      = (ErrorInjectionRule(resp=AXI_RESP_DECERR, addr_min=0x8000, addr_max=0x8100),),
        )
        mem.write_bytes(0x7000, bytes(((i * 5 + 11) & 0xFF) for i in range(8 * 32)))
        resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem)
        _set_responder_holds(resp, hold_r=True)

        def tb():
            yield dut.rd_data.ready.eq(0)
            yield from _send_rd_cmd(dut, 0x0E00, 32, num_rows=160, row_stride=32)
            for _ in range(40):
                yield
                if len(resp.responder.ar_log) >= 1:
                    break
            else:
                raise AssertionError("first coalesced AR did not issue")

            yield dut.abort.eq(1)
            yield
            yield dut.abort.eq(0)
            for _ in range(10):
                yield
                if (yield dut.draining):
                    break
            else:
                raise AssertionError("read abort did not enter draining")
            self.assertEqual((yield dut.rd_cmd.ready), 0)
            self.assertEqual((yield dut.rd_data.valid), 0)

            resp.responder.hold_r = False
            for _ in range(400):
                yield
                if not (yield dut.draining):
                    break
            else:
                raise AssertionError("coalesced read abort drain timeout")
            self.assertEqual((yield dut.rd_inflight_beats), 0)
            self.assertEqual((yield dut.rd_idle), 1)
            self.assertEqual((yield dut.dma_err), 0)

            # SLVERR on coalesced 8x32B read @ 0x7000 -> sticky dma_err -> soft_reset clears.
            yield from _send_rd_cmd(dut, 0x7000, 32, num_rows=8, row_stride=32)
            yield from _collect_rd_words(dut, 8, max_cycles=200)
            for _ in range(20):
                yield
                if (yield dut.dma_err):
                    break
            else:
                raise AssertionError("coalesced RRESP SLVERR did not latch dma_err")
            yield dut.soft_reset.eq(1)
            yield
            yield dut.soft_reset.eq(0)
            yield
            self.assertEqual((yield dut.dma_err), 0)

            # DECERR on coalesced 4x32B write @ 0x8000 -> sticky dma_err -> soft_reset clears.
            yield from _send_wr_cmd(dut, 0x8000, 32, num_rows=4, row_stride=32)
            yield from _send_wr_words(dut, [_pattern_word(6, i, 32) for i in range(4)])
            for _ in range(120):
                yield
                if (yield dut.dma_err) and (yield dut.wr_done):
                    break
            else:
                raise AssertionError("coalesced BRESP DECERR did not latch dma_err")
            yield dut.soft_reset.eq(1)
            yield
            yield dut.soft_reset.eq(0)
            yield
            self.assertEqual((yield dut.dma_err), 0)

            # Clean recovery: coalesced 8x32B read @ 0x6000 returns exact data with dma_err=0.
            yield from _send_rd_cmd(dut, 0x6000, 32, num_rows=8, row_stride=32)
            beats = yield from _collect_rd_words(dut, 8, max_cycles=150)
            got = b"".join(w.to_bytes(32, "little") for w, _, _ in beats)
            self.assertEqual(got, clean_rd_exp)
            self.assertEqual(beats[0][1], 1)
            self.assertEqual(beats[-1][2], 1)
            self.assertEqual((yield dut.dma_err), 0)

        run_simulation(dut, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertLessEqual(resp.cycles, 1400)

    def test_heavy_random_backpressure_across_64_128_256_bit_coalesced_rw(self):
        # Coalesced 4 KiB-crossing reads & writes under heavy random AXI + stream backpressure.
        for seed, dw in ((401, 64), (502, 128), (603, 256)):
            with self.subTest(data_width=dw, seed=seed):
                bpb = dw // 8
                num_rows = 32
                row_bytes = 2 * bpb  # 64 total beats per transfer
                total_beats = num_rows * 2
                total_bytes = num_rows * row_bytes
                rd_base = 0x1000 - 11 * bpb  # crosses 0x1000 -> [11, 53] beats
                wr_base = 0x5000 - 7 * bpb   # crosses 0x5000 -> [7, 57] beats

                src_bytes = bytes(((i * 47 + seed) & 0xFF) for i in range(total_bytes))
                wr_words = [_pattern_word(seed + 17, i, bpb) for i in range(total_beats)]
                mem = SparseByteMemory(default_byte=0xB4)
                mem.write_bytes(rd_base, src_bytes)

                dut = TensorDMAAXI(
                    data_width               = dw,
                    phys_addr_width          = 48,
                    rdata_fifo_depth         = 64,
                    wdata_fifo_depth         = 64,
                    cmd_fifo_depth           = 32,
                    fifo_ram_style           = "block" if dw >= 128 else "auto",
                    pipelined_issue          = True,
                    coalesce_contiguous_rows = True,
                )
                cfg = AXI4ResponderConfig(
                    addr_width         = 48,
                    mem_addr_bits      = 31,
                    data_width         = dw,
                    id_width           = 1,
                    max_rd_outstanding = 8,
                    max_wr_outstanding = 4,
                    read_latency       = 4,
                    write_b_latency    = 3,
                    max_cycles         = 1800,
                    backpressure       = ChannelBackpressure.random(seed=seed, ready_prob=0.55),
                )
                resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem, monitor_ref_mem=True)

                def tb():
                    yield from _send_rd_cmd(dut, rd_base, row_bytes, num_rows=num_rows, row_stride=row_bytes)
                    beats = yield from _collect_rd_words(
                        dut, total_beats, ready_pattern=(1, 0, 1, 0, 0), max_cycles=900,
                    )
                    got = b"".join(w.to_bytes(bpb, "little") for w, _, _ in beats)
                    self.assertEqual(got, src_bytes)
                    self.assertEqual(beats[0][1], 1)
                    self.assertEqual(beats[-1][2], 1)

                    yield from _send_wr_cmd(dut, wr_base, row_bytes, num_rows=num_rows, row_stride=row_bytes)
                    yield from _send_wr_words(dut, wr_words, gap_period=3)
                    for _ in range(600):
                        yield
                        if (yield dut.wr_done) and (yield dut.rd_idle) and (yield dut.b_pending) == 0:
                            break
                    else:
                        raise AssertionError(f"drain timeout (dw={dw})")
                    self.assertEqual((yield dut.dma_err), 0)
                    self.assertEqual((yield dut.rd_inflight_beats), 0)

                run_simulation(dut, [tb(), resp.generator()])
                resp.responder.assert_clean_and_drained()
                self.assertLessEqual(resp.cycles, 1800)
                self.assertEqual([tx["beats"] for tx in resp.responder.ar_log], [11, 53])
                self.assertEqual([tx["addr"] for tx in resp.responder.ar_log], [rd_base, 0x1000])
                self.assertEqual([tx["beats"] for tx in resp.responder.aw_log], [7, 57])
                self.assertEqual([tx["addr"] for tx in resp.responder.aw_log], [wr_base, 0x5000])
                self.assertEqual(
                    resp.mem.read_bytes(wr_base, total_bytes),
                    b"".join(w.to_bytes(bpb, "little") for w in wr_words),
                )
                self.assertEqual(resp.mem.read_bytes(wr_base - bpb, bpb), b"\xB4" * bpb)
                self.assertEqual(resp.mem.read_bytes(wr_base + total_bytes, bpb), b"\xB4" * bpb)


# 5. Elaborated Verilog Sync-Read BRAM + Zero Comb Loops + xvlog Audit -----------------------------

class TestTensorDMAAXICoalescingVerilogAudit(unittest.TestCase):
    def test_256bit_coalesced_verilog_sync_read_bram_and_zero_comb_loops(self):
        for coalesce in (True, False):
            with self.subTest(coalesce_contiguous_rows=coalesce):
                dut = TensorDMAAXI(
                    data_width               = 256,
                    phys_addr_width          = 48,
                    rdata_fifo_depth         = 64,
                    wdata_fifo_depth         = 64,
                    cmd_fifo_depth           = 32,
                    fifo_ram_style           = "block",
                    pipelined_issue          = True,
                    coalesce_contiguous_rows = coalesce,
                )
                self.assertIsInstance(dut.rd_fifo.fifo, migen_fifo.SyncFIFOBuffered)
                self.assertIsInstance(dut.wr_fifo.fifo, migen_fifo.SyncFIFOBuffered)

                ios = _collect_axi_dma_ios(dut)
                mod_name = f"tensor_dma_axi_256b_coal_{'on' if coalesce else 'off'}"
                conv = migen_verilog.convert(dut, ios=ios, name=mod_name)
                v_src = str(conv)

                # A. Sync-read BRAM audit: exact 2 block RAMs (rd_fifo + wr_fifo), zero async reads.
                rams = _audit_verilog_sync_read_rams(v_src)
                block_rams = [r for r in rams if r["style"] == "block"]
                self.assertEqual(len(block_rams), 2, f"Expected 2 BRAM FIFOs (rd+wr), got {rams}")
                for r in block_rams:
                    self.assertGreaterEqual(r["width"], 256)
                    self.assertEqual(r["depth"], 64)
                    self.assertEqual(r["async_assign_reads"], [])
                    self.assertEqual(r["comb_reads"], 0)
                    self.assertGreater(r["sync_reads"], 0)

                # B. Zero combinational cycles and ZERO AXI4 VALID<->READY combinational paths.
                graph = _build_comb_dep_graph(v_src)
                cycles = _find_comb_cycles(graph)
                self.assertEqual(cycles, [], f"Combinational cycles detected in {mod_name}: {cycles}")

                port_names = set(
                    re.findall(r"\b(?:input|output)\s+(?:wire\s+|reg\s+)?(?:\[\d+:0\]\s+)?(\w+)\b", v_src)
                )

                def _net(sig: Signal) -> str:
                    name = conv.ns.get_name(sig)
                    self.assertIn(name, port_names, f"Signal {name!r} missing from Verilog ports")
                    return name

                ar_ready     = _net(dut.m_axi.ar.ready)
                ar_valid     = _net(dut.m_axi.ar.valid)
                ar_addr      = _net(dut.m_axi.ar.addr)
                ar_len       = _net(dut.m_axi.ar.len)
                aw_ready     = _net(dut.m_axi.aw.ready)
                aw_valid     = _net(dut.m_axi.aw.valid)
                aw_addr      = _net(dut.m_axi.aw.addr)
                aw_len       = _net(dut.m_axi.aw.len)
                w_ready      = _net(dut.m_axi.w.ready)
                w_valid      = _net(dut.m_axi.w.valid)
                w_data       = _net(dut.m_axi.w.data)
                w_strb       = _net(dut.m_axi.w.strb)
                w_last       = _net(dut.m_axi.w.last)
                r_valid      = _net(dut.m_axi.r.valid)
                r_ready      = _net(dut.m_axi.r.ready)
                b_valid      = _net(dut.m_axi.b.valid)
                b_ready      = _net(dut.m_axi.b.ready)
                rd_cmd_ready = _net(dut.rd_cmd.ready)
                wr_cmd_ready = _net(dut.wr_cmd.ready)

                ar_reach = _find_reachable(graph, ar_ready)
                for forbidden in (ar_valid, ar_addr, ar_len, rd_cmd_ready):
                    self.assertNotIn(forbidden, ar_reach, f"Comb path: {ar_ready} -> {forbidden}")

                aw_reach = _find_reachable(graph, aw_ready)
                for forbidden in (aw_valid, aw_addr, aw_len, w_valid, wr_cmd_ready):
                    self.assertNotIn(forbidden, aw_reach, f"Comb path: {aw_ready} -> {forbidden}")

                w_reach = _find_reachable(graph, w_ready)
                for forbidden in (w_valid, w_data, w_strb, w_last, aw_valid, wr_cmd_ready):
                    self.assertNotIn(forbidden, w_reach, f"Comb path: {w_ready} -> {forbidden}")

                self.assertNotIn(r_ready, _find_reachable(graph, r_valid))
                self.assertNotIn(b_ready, _find_reachable(graph, b_valid))

    def test_xvlog_syntax_check_coalesced_and_fallback_variants(self):
        xvlog = _find_xvlog()
        if xvlog is None:
            self.skipTest("xvlog not available on PATH or LITEX_ENV_VIVADO")

        cases = [
            (
                "tensor_dma_axi_256b_pipe_coal_on.v",
                TensorDMAAXI(
                    data_width               = 256,
                    phys_addr_width          = 48,
                    rdata_fifo_depth         = 64,
                    wdata_fifo_depth         = 64,
                    cmd_fifo_depth           = 32,
                    fifo_ram_style           = "block",
                    pipelined_issue          = True,
                    coalesce_contiguous_rows = True,
                ),
            ),
            (
                "tensor_dma_axi_256b_pipe_coal_off.v",
                TensorDMAAXI(
                    data_width               = 256,
                    phys_addr_width          = 48,
                    rdata_fifo_depth         = 64,
                    wdata_fifo_depth         = 64,
                    cmd_fifo_depth           = 32,
                    fifo_ram_style           = "block",
                    pipelined_issue          = True,
                    coalesce_contiguous_rows = False,
                ),
            ),
            (
                "tensor_dma_axi_256b_legacy_coal_on.v",
                TensorDMAAXI(
                    data_width               = 256,
                    phys_addr_width          = 48,
                    rdata_fifo_depth         = 64,
                    wdata_fifo_depth         = 64,
                    cmd_fifo_depth           = 32,
                    fifo_ram_style           = "block",
                    pipelined_issue          = False,
                    coalesce_contiguous_rows = True,
                ),
            ),
            (
                "tensor_dma_axi_32b_pipe_coal_on.v",
                TensorDMAAXI(
                    data_width               = 32,
                    phys_addr_width          = 48,
                    rdata_fifo_depth         = 32,
                    wdata_fifo_depth         = 32,
                    cmd_fifo_depth           = 16,
                    pipelined_issue          = True,
                    coalesce_contiguous_rows = True,
                ),
            ),
            (
                "tensor_dma_facade_256b_coal_on_ultra.v",
                TensorDMA(
                    mode                     = "axi",
                    data_width               = 256,
                    phys_addr_width          = 48,
                    onchip_arena_bytes       = 128 * 1024,
                    rdata_fifo_depth         = 64,
                    wdata_fifo_depth         = 64,
                    cmd_fifo_depth           = 32,
                    fifo_ram_style           = "block",
                    scratchpad_fifo_depth    = 32,
                    scratchpad_ram_style     = "ultra",
                    pipelined_issue          = True,
                    coalesce_contiguous_rows = True,
                ),
            ),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            for fname, mod in cases:
                with self.subTest(verilog=fname):
                    v_file = tmp_path / fname
                    ios = _collect_axi_dma_ios(mod) if isinstance(mod, TensorDMAAXI) else set()
                    v_file.write_text(str(migen_verilog.convert(mod, ios=ios, name=v_file.stem)))
                    proc = subprocess.run(
                        [xvlog, str(v_file)],
                        cwd=tmpdir,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(
                        proc.returncode,
                        0,
                        f"xvlog failed on {fname} (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}",
                    )


if __name__ == "__main__":
    unittest.main()
