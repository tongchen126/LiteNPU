#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage RT1 RW-1.2a & OPT-RT4a tests: sync-read BRAM FIFOs, deepened DMA FIFOs, Scratchpad depth 8/32 & URAM, and decoupled mixed ONCHIP+DDR read routing."""

from __future__ import annotations

from collections import deque
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from migen import *
from migen.fhdl import verilog as migen_verilog
from migen.genlib import fifo as migen_fifo

from litex.gen import LiteXModule
from litex.soc.interconnect import stream
from litedram.common import LiteDRAMNativePort

from litenpu.common import get_build_dir
from litenpu.frontend.dma import (
    OnChipArenaScratchpad,
    TensorDMA,
    TensorDMAAXI,
    TensorDMANative,
    apply_fifo_ram_style,
    make_bram_async_fifo,
    make_bram_sync_fifo,
    resolve_fifo_ram_style,
)
from test.harness.axi4_mig_responder import (
    AXI4ResponderConfig,
    AXI_RESP_DECERR,
    AXI_RESP_SLVERR,
    BackpressureSchedule,
    ChannelBackpressure,
    ErrorInjectionRule,
    MigenAXI4MIGResponder,
    SparseByteMemory,
)
from test.test_dma_u5 import make_litedram_native_model


# Verilog Sync-Read Audit Helpers ------------------------------------------------------------------

_RAM_DECL_RE = re.compile(
    r'\(\*\s*ram_style\s*=\s*"(?P<style>block|ultra)"\s*\*\)\s*'
    r'reg\s*\[(?P<msb>\d+):0\]\s*(?P<name>\w+)\s*\[0:(?P<max_idx>\d+)\]\s*;',
    re.MULTILINE,
)


def _audit_verilog_sync_read_rams(verilog_src: str) -> list[dict[str, object]]:
    """Parse every `ram_style="block"|"ultra"` array and verify 100% clocked sync reads."""
    results: list[dict[str, object]] = []
    # Strip combinational `always @(*)` blocks to assert none read a BRAM/URAM array.
    comb_blocks = re.findall(r'always\s*@\s*\(\s*\*\s*\)\s*begin(.*?)end', verilog_src, re.DOTALL)

    for m in _RAM_DECL_RE.finditer(verilog_src):
        style = m.group("style")
        name = m.group("name")
        width = int(m.group("msb")) + 1
        depth = int(m.group("max_idx")) + 1

        # 1. Zero combinational `assign ... = ... <mem>[...]` async reads.
        async_assign_reads = re.findall(
            rf'^\s*assign\s+[^;]*\b{re.escape(name)}\s*\[',
            verilog_src,
            re.MULTILINE,
        )
        # 2. Zero combinational `always @(*)` reads.
        comb_reads = [
            blk for blk in comb_blocks
            if re.search(rf'\b{re.escape(name)}\s*\[', blk)
        ]
        # 3. Positive clocked non-blocking reads `<reg> <= <mem>[...]` inside `always @(posedge ...)`.
        sync_reads = re.findall(
            rf'<=\s*[^;]*\b{re.escape(name)}\s*\[',
            verilog_src,
        )
        # 4. Verify every clocked `always @(posedge ...)` block contains those reads.
        results.append({
            "style": style,
            "name": name,
            "width": width,
            "depth": depth,
            "sync_reads": len(sync_reads),
            "async_assign_reads": async_assign_reads,
            "comb_reads": len(comb_reads),
        })
    return results


# Stream Driver Helpers (Bounded Micro-Sims) -------------------------------------------------------

def _send_rd_cmd(dut, base: int, row_bytes: int, num_rows: int = 1, row_stride: int | None = None,
                 onchip: int = 0, max_cycles: int = 200):
    if row_stride is None:
        row_stride = row_bytes
    yield dut.rd_cmd.base.eq(base)
    yield dut.rd_cmd.row_bytes.eq(row_bytes)
    yield dut.rd_cmd.num_rows.eq(num_rows)
    yield dut.rd_cmd.row_stride.eq(row_stride)
    yield dut.rd_cmd.onchip.eq(onchip)
    yield dut.rd_cmd.valid.eq(1)
    for _ in range(max_cycles):
        yield
        if (yield dut.rd_cmd.ready):
            break
    else:
        raise AssertionError("rd_cmd handshake timeout")
    yield dut.rd_cmd.valid.eq(0)


def _send_wr_cmd(dut, base: int, row_bytes: int, num_rows: int = 1, row_stride: int | None = None,
                 onchip: int = 0, max_cycles: int = 200):
    if row_stride is None:
        row_stride = row_bytes
    yield dut.wr_cmd.base.eq(base)
    yield dut.wr_cmd.row_bytes.eq(row_bytes)
    yield dut.wr_cmd.num_rows.eq(num_rows)
    yield dut.wr_cmd.row_stride.eq(row_stride)
    yield dut.wr_cmd.onchip.eq(onchip)
    yield dut.wr_cmd.valid.eq(1)
    for _ in range(max_cycles):
        yield
        if (yield dut.wr_cmd.ready):
            break
    else:
        raise AssertionError("wr_cmd handshake timeout")
    yield dut.wr_cmd.valid.eq(0)


def _send_wr_words(dut, words: list[int], *, gap_period: int = 0, max_wait: int = 400):
    n = len(words)
    for idx, word in enumerate(words):
        if gap_period > 0 and idx > 0 and (idx % gap_period == 0):
            yield dut.wr_data.valid.eq(0)
            yield
        yield dut.wr_data.data.eq(word)
        yield dut.wr_data.first.eq(1 if idx == 0 else 0)
        yield dut.wr_data.last.eq(1 if idx == n - 1 else 0)
        yield dut.wr_data.valid.eq(1)
        for _ in range(max_wait):
            yield
            if (yield dut.wr_data.ready):
                break
        else:
            raise AssertionError(f"wr_data beat {idx}/{n} handshake timeout")
    yield dut.wr_data.valid.eq(0)


def _collect_rd_words(dut, count: int, *, ready_pattern: tuple[int, ...] = (1,), max_cycles: int = 1500):
    beats: list[tuple[int, int, int]] = []
    pat_len = len(ready_pattern)
    for cyc in range(max_cycles):
        rdy = ready_pattern[cyc % pat_len]
        yield dut.rd_data.ready.eq(rdy)
        yield
        if rdy and (yield dut.rd_data.valid):
            beats.append((
                int((yield dut.rd_data.data)),
                int((yield dut.rd_data.first)),
                int((yield dut.rd_data.last)),
            ))
            if len(beats) == count:
                break
    else:
        raise AssertionError(f"rd_data collect timeout ({len(beats)}/{count} beats)")
    yield dut.rd_data.ready.eq(0)
    return beats


def _pattern_word(seed: int, index: int, nbytes: int) -> int:
    return int.from_bytes(
        bytes(((index * 41 + j * 13 + seed) & 0xFF) for j in range(nbytes)),
        "little",
    )


# 1. Sync-Read BRAM FIFO Guard Unit Tests ----------------------------------------------------------

class TestSyncReadBRAMFIFOGuard(unittest.TestCase):
    def test_resolve_and_make_bram_sync_fifo(self):
        # Auto promotes wide & deep (>=128b, >=32) to 'block', leaves narrow/shallow as 'auto'.
        self.assertEqual(resolve_fifo_ram_style(256, 64, "auto"), "block")
        self.assertEqual(resolve_fifo_ram_style(128, 32, "auto"), "block")
        self.assertEqual(resolve_fifo_ram_style(256, 32, "auto"), "block")
        self.assertEqual(resolve_fifo_ram_style(256, 8, "auto"), "auto")
        self.assertEqual(resolve_fifo_ram_style(64, 64, "auto"), "auto")
        self.assertEqual(resolve_fifo_ram_style(64, 16, "block"), "block")
        self.assertEqual(resolve_fifo_ram_style(256, 64, "distributed"), "distributed")
        with self.assertRaises(ValueError):
            resolve_fifo_ram_style(256, 64, "invalid_style")

        fifo = make_bram_sync_fifo([("data", 256)], depth=64, ram_style="block", reset_inserter=True)
        self.assertIsInstance(fifo.fifo, migen_fifo.SyncFIFOBuffered)
        mems = [sp for sp in fifo.fifo.fifo._fragment.specials if isinstance(sp, Memory)]
        self.assertEqual(len(mems), 1)
        self.assertIn(("ram_style", "block"), mems[0].attr)
        self.assertTrue(all(not p.async_read for p in mems[0].ports))

    def test_negative_async_read_fifo_rejected_for_block_ram_style(self):
        # Unbuffered SyncFIFO (async_read=True) MUST be rejected with ValueError.
        unbuf_sync = stream.SyncFIFO([("data", 256)], depth=64, buffered=False)
        with self.assertRaisesRegex(ValueError, r"unbuffered SyncFIFO|async_read=True"):
            apply_fifo_ram_style(unbuf_sync, "block")

        raw_sync = migen_fifo.SyncFIFO(width=256, depth=64, fwft=True)
        with self.assertRaisesRegex(ValueError, r"async_read=True"):
            apply_fifo_ram_style(raw_sync, "block")

        # Unbuffered AsyncFIFO MUST be rejected with ValueError.
        unbuf_async = stream.AsyncFIFO([("data", 256)], depth=64, buffered=False)
        with self.assertRaisesRegex(ValueError, r"unbuffered AsyncFIFO|AsyncFIFOBuffered"):
            apply_fifo_ram_style(unbuf_async, "block")

        raw_async = migen_fifo.AsyncFIFO(width=256, depth=64)
        with self.assertRaisesRegex(ValueError, r"unbuffered AsyncFIFO|AsyncFIFOBuffered"):
            apply_fifo_ram_style(raw_async, "block")

        # Explicit buffered=False + ram_style="block" on constructors rejected immediately.
        with self.assertRaisesRegex(ValueError, r"buffered=True"):
            make_bram_sync_fifo([("data", 256)], depth=64, ram_style="block", buffered=False)
        with self.assertRaisesRegex(ValueError, r"buffered=True"):
            make_bram_async_fifo([("data", 256)], depth=64, ram_style="block", buffered=False)

        # Raw Memory with async_read=True port rejected.
        mem_async = Memory(256, 64, name="bad_async_mem")
        mem_async.get_port(write_capable=True)
        mem_async.get_port(async_read=True)
        with self.assertRaisesRegex(ValueError, r"async_read=True"):
            apply_fifo_ram_style(mem_async, "block")

        # Depth-1 SyncFIFO has no backing Memory -> rejected cleanly instead of silent no-op.
        depth1_fifo = stream.SyncFIFO([("data", 256)], depth=1)
        with self.assertRaisesRegex(ValueError, r"No backing Migen Memory"):
            apply_fifo_ram_style(depth1_fifo, "block")

    def test_make_bram_async_fifo_dual_clock_transfer_and_verilog(self):
        class _DualClockWrapper(LiteXModule):
            def __init__(self):
                self.cd_write = ClockDomain("write")
                self.cd_read  = ClockDomain("read")
                self.af       = make_bram_async_fifo([("data", 256)], depth=32, ram_style="block")

        dut = _DualClockWrapper()
        sent = [_pattern_word(19, i, 32) for i in range(48)]
        got: list[int] = []

        def wr_tb():
            for idx, val in enumerate(sent):
                if idx % 7 == 3:
                    yield dut.af.sink.valid.eq(0)
                    yield
                yield dut.af.sink.data.eq(val)
                yield dut.af.sink.valid.eq(1)
                for _ in range(100):
                    yield
                    if (yield dut.af.sink.ready):
                        break
                else:
                    raise AssertionError(f"async wr beat {idx} timeout")
            yield dut.af.sink.valid.eq(0)

        def rd_tb():
            pat = (1, 1, 0, 1, 0)
            for cyc in range(400):
                rdy = pat[cyc % len(pat)]
                yield dut.af.source.ready.eq(rdy)
                yield
                if rdy and (yield dut.af.source.valid):
                    got.append(int((yield dut.af.source.data)))
                    if len(got) == len(sent):
                        break
            yield dut.af.source.ready.eq(0)

        run_simulation(dut, {"write": wr_tb(), "read": rd_tb()}, clocks={"write": 5, "read": 7})
        self.assertEqual(got, sent)

        # Elaborate fresh instance and verify sync-read BRAM emission.
        dut_v = _DualClockWrapper()
        v_src = str(migen_verilog.convert(dut_v))
        rams = _audit_verilog_sync_read_rams(v_src)
        self.assertEqual(len(rams), 1)
        self.assertEqual(rams[0]["style"], "block")
        self.assertGreaterEqual(rams[0]["width"], 256)
        self.assertEqual(rams[0]["depth"], 32)
        self.assertEqual(rams[0]["async_assign_reads"], [])
        self.assertEqual(rams[0]["comb_reads"], 0)
        self.assertGreater(rams[0]["sync_reads"], 0)


# 2. Bounded TensorDMAAXI & TensorDMANative Deepened BRAM FIFO Micro-Sims --------------------------

class TestTensorDMADeepenedBRAMFIFOs(unittest.TestCase):
    def test_256bit_axi_read_write_4k_split_heavy_backpressure(self):
        dut = TensorDMAAXI(
            data_width       = 256,
            phys_addr_width  = 48,
            rdata_fifo_depth = 64,
            wdata_fifo_depth = 64,
            cmd_fifo_depth   = 32,
            fifo_ram_style   = "block",
        )
        self.assertEqual(dut.rdata_fifo_depth, 64)
        self.assertEqual(dut.wdata_fifo_depth, 64)
        self.assertEqual(dut.cmd_fifo_depth, 32)
        self.assertEqual(dut.rd_fifo_ram_style, "block")
        self.assertEqual(dut.wr_fifo_ram_style, "block")
        self.assertIsInstance(dut.rd_fifo.fifo, migen_fifo.SyncFIFOBuffered)
        self.assertIsInstance(dut.wr_fifo.fifo, migen_fifo.SyncFIFOBuffered)

        # Preload region crossing 0x1000 and 0x2000 boundaries:
        # base=0x0FC0 (2 beats before 0x1000), row_bytes=0x1080 (132 beats -> 2 + 128 + 2 bursts).
        rd_base = 0x0FC0
        rd_beats = 132
        rd_bytes = rd_beats * 32
        rd_expected = bytes(((i * 29 + 7) & 0xFF) for i in range(rd_bytes))
        mem = SparseByteMemory(default_byte=0xA5)
        mem.write_bytes(rd_base, rd_expected)

        # Write test: 2 rows x 192B (6 beats/row) starting at 0x4FC0 with stride 0x200
        # Row 0 crosses 0x5000 (2 + 4 beats), Row 1 at 0x51C0 (6 beats).
        wr_base = 0x4FC0
        wr_row_bytes = 6 * 32
        wr_stride = 0x200
        wr_rows = 2
        wr_words = [_pattern_word(77, i, 32) for i in range(wr_rows * 6)]

        cfg = AXI4ResponderConfig(
            addr_width          = 48,
            mem_addr_bits       = 31,
            data_width          = 256,
            id_width            = 1,
            max_rd_outstanding  = 8,
            max_wr_outstanding  = 4,
            read_latency        = 4,
            write_b_latency     = 2,
            max_cycles          = 1800,
            backpressure        = ChannelBackpressure.periodic(on_cycles=2, off_cycles=1),
        )
        resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem, monitor_ref_mem=True)

        def tb():
            # 1) 4 KiB-crossing 256-bit read with heavy consumer backpressure (fills BRAM rd_fifo).
            yield from _send_rd_cmd(dut, rd_base, rd_bytes, num_rows=1, row_stride=rd_bytes)
            beats = yield from _collect_rd_words(dut, rd_beats, ready_pattern=(1, 0, 1, 0, 0), max_cycles=1200)
            got_bytes = b"".join(w.to_bytes(32, "little") for w, _, _ in beats)
            self.assertEqual(got_bytes, rd_expected)
            self.assertEqual(beats[0][1], 1)
            self.assertEqual(beats[-1][2], 1)
            self.assertTrue(all(last == 0 for _, _, last in beats[:-1]))
            for _ in range(100):
                yield
                if (yield dut.rd_idle):
                    break
            else:
                raise AssertionError("rd_idle did not assert after 256-bit BRAM read")

            # 2) 2D strided 4 KiB-crossing 256-bit write with input stream gaps & AXI backpressure.
            yield from _send_wr_cmd(dut, wr_base, wr_row_bytes, num_rows=wr_rows, row_stride=wr_stride)
            yield from _send_wr_words(dut, wr_words, gap_period=3)
            for _ in range(300):
                yield
                if (yield dut.wr_done) and (yield dut.b_pending) == 0:
                    break
            else:
                raise AssertionError("wr_done timeout after 256-bit BRAM write")
            self.assertEqual((yield dut.dma_err), 0)
            self.assertEqual((yield dut.wr_drained), 1)

        run_simulation(dut, [tb(), resp.generator()])

        resp.responder.assert_clean_and_drained()
        self.assertLessEqual(resp.cycles, 1800)
        # Verify 4 KiB split on read (2 + 128 + 2 beats) and write (2 + 4 + 6 beats).
        self.assertEqual([tx["beats"] for tx in resp.responder.ar_log], [2, 128, 2])
        self.assertEqual([tx["addr"] for tx in resp.responder.ar_log], [0x0FC0, 0x1000, 0x2000])
        self.assertEqual([tx["beats"] for tx in resp.responder.aw_log], [2, 4, 6])
        self.assertEqual([tx["addr"] for tx in resp.responder.aw_log], [0x4FC0, 0x5000, 0x51C0])

        # Verify exact written rows and untouched guard bytes.
        row0_exp = b"".join(w.to_bytes(32, "little") for w in wr_words[:6])
        row1_exp = b"".join(w.to_bytes(32, "little") for w in wr_words[6:])
        self.assertEqual(resp.mem.read_bytes(wr_base, wr_row_bytes), row0_exp)
        self.assertEqual(resp.mem.read_bytes(wr_base + wr_stride, wr_row_bytes), row1_exp)
        self.assertEqual(resp.mem.read_bytes(wr_base - 32, 32), b"\xA5" * 32)
        self.assertEqual(resp.mem.read_bytes(wr_base + wr_row_bytes, 32), b"\xA5" * 32)

    def test_128bit_axi_256beat_cap_and_4k_split_bram_fifos(self):
        dut = TensorDMAAXI(
            data_width       = 128,
            phys_addr_width  = 48,
            rdata_fifo_depth = 64,
            wdata_fifo_depth = 64,
            cmd_fifo_depth   = 32,
            fifo_ram_style   = "block",
        )
        # 260 x 16B beats starting at 0x1000 -> hits 256-beat AXI4 cap & 4 KiB boundary (256 + 4).
        n_beats = 260
        n_bytes = n_beats * 16
        src_base = 0x1000
        dst_base = 0x4000
        src_bytes = bytes(((i * 17 + 3) & 0xFF) for i in range(n_bytes))
        mem = SparseByteMemory(default_byte=0x5C)
        mem.write_bytes(src_base, src_bytes)

        cfg = AXI4ResponderConfig(
            addr_width          = 48,
            mem_addr_bits       = 31,
            data_width          = 128,
            id_width            = 1,
            max_rd_outstanding  = 4,
            max_wr_outstanding  = 4,
            read_latency        = 2,
            write_b_latency     = 1,
            max_cycles          = 1800,
            backpressure        = ChannelBackpressure.periodic(on_cycles=3, off_cycles=1),
        )
        resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem, monitor_ref_mem=True)

        def tb():
            yield from _send_rd_cmd(dut, src_base, n_bytes, num_rows=1, row_stride=n_bytes)
            beats = yield from _collect_rd_words(dut, n_beats, ready_pattern=(1, 1, 0), max_cycles=1000)
            got = b"".join(w.to_bytes(16, "little") for w, _, _ in beats)
            self.assertEqual(got, src_bytes)
            self.assertEqual(beats[0][1], 1)
            self.assertEqual(beats[-1][2], 1)

            wr_words = [w for w, _, _ in beats]
            yield from _send_wr_cmd(dut, dst_base, n_bytes, num_rows=1, row_stride=n_bytes)
            yield from _send_wr_words(dut, wr_words)
            for _ in range(400):
                yield
                if (yield dut.wr_done) and (yield dut.b_pending) == 0:
                    break
            else:
                raise AssertionError("128-bit 260-beat write drain timeout")
            self.assertEqual((yield dut.dma_err), 0)

        run_simulation(dut, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertLessEqual(resp.cycles, 1800)
        self.assertEqual([tx["beats"] for tx in resp.responder.ar_log], [256, 4])
        self.assertEqual([tx["beats"] for tx in resp.responder.aw_log], [256, 4])
        self.assertEqual(resp.mem.read_bytes(dst_base, n_bytes), src_bytes)

    def test_256bit_axi_bram_fifo_abort_drain_and_error_recovery(self):
        # A. Read abort while BRAM rd_fifo is backpressured -> clean drain -> follow-up read succeeds.
        dut_r = TensorDMAAXI(
            data_width       = 256,
            phys_addr_width  = 48,
            rdata_fifo_depth = 64,
            wdata_fifo_depth = 64,
            cmd_fifo_depth   = 32,
            fifo_ram_style   = "block",
        )
        mem_r = SparseByteMemory(default_byte=0x00)
        mem_r.write_bytes(0x1000, bytes(((i * 3 + 5) & 0xFF) for i in range(0x1080)))
        follow_expected = bytes(((i * 7 + 9) & 0xFF) for i in range(128))
        mem_r.write_bytes(0x3000, follow_expected)

        cfg_r = AXI4ResponderConfig(
            addr_width          = 48,
            mem_addr_bits       = 31,
            data_width          = 256,
            id_width            = 1,
            max_rd_outstanding  = 8,
            read_latency        = 6,
            max_cycles          = 1200,
        )
        resp_r = MigenAXI4MIGResponder(dut_r.m_axi, cfg_r, mem=mem_r, abort_sig=dut_r.draining)

        def tb_read_abort():
            yield dut_r.rd_data.ready.eq(0)
            yield from _send_rd_cmd(dut_r, 0x1000, 0x1080, num_rows=1, row_stride=0x1080)
            for _ in range(120):
                yield
                if len(resp_r.responder.ar_log) >= 2 and (yield dut_r.rd_fifo.level) >= 4:
                    break
            else:
                raise AssertionError("read bursts did not accumulate in BRAM rd_fifo before abort")

            yield dut_r.abort.eq(1)
            yield
            yield dut_r.abort.eq(0)
            for _ in range(10):
                yield
                if (yield dut_r.draining):
                    break
            else:
                raise AssertionError("abort did not enter draining")

            # While draining, rd_cmd must be blocked and rd_data masked.
            self.assertEqual((yield dut_r.rd_cmd.ready), 0)
            self.assertEqual((yield dut_r.rd_data.valid), 0)

            for _ in range(400):
                yield
                if not (yield dut_r.draining):
                    break
            else:
                raise AssertionError("read abort drain timeout")
            self.assertEqual((yield dut_r.rd_inflight_beats), 0)
            self.assertEqual((yield dut_r.rd_fifo.level), 0)
            self.assertEqual((yield dut_r.rd_idle), 1)
            self.assertEqual((yield dut_r.dma_err), 0)

            # Follow-up read after abort drain must be 100% clean and exact.
            yield from _send_rd_cmd(dut_r, 0x3000, 128, num_rows=1, row_stride=128)
            beats = yield from _collect_rd_words(dut_r, 4, max_cycles=200)
            got = b"".join(w.to_bytes(32, "little") for w, _, _ in beats)
            self.assertEqual(got, follow_expected)
            self.assertEqual((yield dut_r.dma_err), 0)

        run_simulation(dut_r, [tb_read_abort(), resp_r.generator()])
        resp_r.responder.assert_clean_and_drained()
        self.assertLessEqual(resp_r.cycles, 1200)

        # B. Write soft_reset mid-burst zero-strobe drain + RRESP SLVERR latch & clear.
        dut_w = TensorDMAAXI(
            data_width       = 256,
            phys_addr_width  = 48,
            rdata_fifo_depth = 64,
            wdata_fifo_depth = 64,
            cmd_fifo_depth   = 32,
            fifo_ram_style   = "block",
        )
        mem_w = SparseByteMemory(default_byte=0x5A)
        mem_w.write_bytes(0x2000, b"\x5A" * 256)
        cfg_w = AXI4ResponderConfig(
            addr_width          = 48,
            mem_addr_bits       = 31,
            data_width          = 256,
            id_width            = 1,
            max_wr_outstanding  = 4,
            read_latency        = 2,
            write_b_latency     = 3,
            max_cycles          = 1200,
            backpressure        = ChannelBackpressure(
                w=BackpressureSchedule("periodic", on_cycles=1, off_cycles=3),
            ),
            r_error_rules       = (ErrorInjectionRule(resp=AXI_RESP_SLVERR, tx_index=0, beat_idx=1),),
        )
        resp_w = MigenAXI4MIGResponder(dut_w.m_axi, cfg_w, mem=mem_w, abort_sig=dut_w.draining)
        first_word = _pattern_word(33, 0, 32)

        def tb_write_abort_and_err():
            # Issue 8-beat write (256B) but supply only beat 0, then pulse soft_reset once AW accepted.
            yield from _send_wr_cmd(dut_w, 0x2000, 256, num_rows=1, row_stride=256)
            yield from _send_wr_words(dut_w, [first_word])
            for _ in range(100):
                yield
                if len(resp_w.responder.aw_log) == 1 and (yield dut_w.m_axi.w.valid):
                    break
            else:
                raise AssertionError("AW/W did not become active before soft_reset")

            yield dut_w.soft_reset.eq(1)
            yield
            yield dut_w.soft_reset.eq(0)
            for _ in range(200):
                yield
                if not (yield dut_w.draining) and (yield dut_w.wr_done):
                    break
            else:
                raise AssertionError("write soft_reset drain timeout")
            self.assertEqual((yield dut_w.b_pending), 0)
            self.assertEqual((yield dut_w.wr_fifo.level), 0)
            self.assertEqual((yield dut_w.dma_err), 0)

            # Verify RRESP SLVERR latches sticky dma_err and clears on soft_reset.
            yield from _send_rd_cmd(dut_w, 0x2000, 64, num_rows=1, row_stride=64)
            yield from _collect_rd_words(dut_w, 2, max_cycles=150)
            for _ in range(20):
                yield
                if (yield dut_w.dma_err):
                    break
            else:
                raise AssertionError("RRESP SLVERR did not latch dma_err")
            self.assertEqual((yield dut_w.dma_err), 1)
            yield dut_w.soft_reset.eq(1)
            yield
            yield dut_w.soft_reset.eq(0)
            yield
            self.assertEqual((yield dut_w.dma_err), 0)

        run_simulation(dut_w, [tb_write_abort_and_err(), resp_w.generator()])
        resp_w.responder.assert_clean_and_drained()
        self.assertLessEqual(resp_w.cycles, 1200)
        # Bytes after beat 0 MUST remain untouched (0x5A) because drained W beats used WSTRB=0.
        self.assertEqual(resp_w.mem.read_bytes(0x2020, 256 - 32), b"\x5A" * (256 - 32))

    def test_256bit_native_dma_deepened_bram_fifos(self):
        rd_p = LiteDRAMNativePort("read", address_width=16, data_width=256)
        wr_p = LiteDRAMNativePort("write", address_width=16, data_width=256)
        dut = TensorDMANative(
            rd_p,
            wr_p,
            rdata_fifo_depth = 64,
            wdata_fifo_depth = 64,
            fifo_ram_style   = "block",
        )
        self.assertEqual(dut.rdata_fifo_depth, 64)
        self.assertEqual(dut.wdata_fifo_depth, 64)
        self.assertEqual(dut.writer_fifo_depth, 64)
        self.assertTrue(dut.writer_fifo_buffered)
        self.assertIsInstance(dut.wr_fifo.fifo, migen_fifo.SyncFIFOBuffered)
        self.assertIsInstance(dut.writer.fifo.fifo, migen_fifo.SyncFIFOBuffered)

        mem = bytearray(0x4000)
        src_words = [_pattern_word(91, i, 32) for i in range(40)]
        src_bytes = b"".join(w.to_bytes(32, "little") for w in src_words)
        mem[0x0400 : 0x0400 + len(src_bytes)] = src_bytes

        def tb():
            yield from _send_rd_cmd(dut, 0x0400, 10 * 32, num_rows=4, row_stride=10 * 32)
            beats = yield from _collect_rd_words(dut, 40, ready_pattern=(1, 1, 0), max_cycles=600)
            got_words = [w for w, _, _ in beats]
            self.assertEqual(got_words, src_words)

            yield from _send_wr_cmd(dut, 0x1800, 10 * 32, num_rows=4, row_stride=10 * 32)
            yield from _send_wr_words(dut, got_words, gap_period=4)
            for _ in range(400):
                yield
                if (yield dut.wr_done):
                    break
            else:
                raise AssertionError("TensorDMANative 256-bit buffered wr_done timeout")
            self.assertEqual((yield dut.dma_err), 0)

        run_simulation(dut, [tb(), make_litedram_native_model(rd_p, wr_p, mem, rd_latency=8, seed=42)])
        self.assertEqual(bytes(mem[0x1800 : 0x1800 + len(src_bytes)]), src_bytes)


# 3. OnChipArenaScratchpad Depth 8 & 32 + URAM288 Tests --------------------------------------------

class TestOnChipArenaScratchpadDepthAndURAM(unittest.TestCase):
    def _run_simultaneous_rw_case(self, fifo_depth: int, ram_style: str | None):
        dut = OnChipArenaScratchpad(
            data_width = 256,
            size_bytes = 128 * 1024,
            fifo_depth = fifo_depth,
            ram_style  = ram_style,
        )
        self.assertEqual(dut.size_bytes, 128 * 1024)
        self.assertEqual(dut.num_words, 4096)
        self.assertEqual(dut.fifo_depth, fifo_depth)
        self.assertEqual(dut.ram_style, ram_style)

        # 48 beats (1536 bytes > depth 32!) across 3 rows x 16 beats.
        n_rows = 3
        row_beats = 16
        total_beats = n_rows * row_beats
        row_bytes = row_beats * 32
        row_stride = 0x400
        region_a = 0x0000
        region_b = 0x4000
        words_a = [_pattern_word(11 + fifo_depth, i, 32) for i in range(total_beats)]
        words_b = [_pattern_word(55 + fifo_depth, i, 32) for i in range(total_beats)]
        rd_a_got: list[int] = []
        rd_b_got: list[int] = []

        def tb():
            # Phase 1: preload region A.
            yield from _send_wr_cmd(dut, region_a, row_bytes, num_rows=n_rows, row_stride=row_stride, onchip=1)
            yield from _send_wr_words(dut, words_a)
            for _ in range(150):
                yield
                if (yield dut.wr_done):
                    break
            else:
                raise AssertionError(f"preload wr_done timeout (depth={fifo_depth})")
            self.assertEqual((yield dut.dma_err), 0)

            # Phase 2: simultaneous read from region A + write to region B with heavy backpressure.
            yield dut.rd_cmd.base.eq(region_a)
            yield dut.rd_cmd.row_bytes.eq(row_bytes)
            yield dut.rd_cmd.num_rows.eq(n_rows)
            yield dut.rd_cmd.row_stride.eq(row_stride)
            yield dut.rd_cmd.onchip.eq(1)
            yield dut.rd_cmd.valid.eq(1)

            yield dut.wr_cmd.base.eq(region_b)
            yield dut.wr_cmd.row_bytes.eq(row_bytes)
            yield dut.wr_cmd.num_rows.eq(n_rows)
            yield dut.wr_cmd.row_stride.eq(row_stride)
            yield dut.wr_cmd.onchip.eq(1)
            yield dut.wr_cmd.valid.eq(1)

            rd_cmd_done = False
            wr_cmd_done = False
            wr_idx = 0
            rd_ready_pat = (1, 0, 0, 1, 0)
            wr_valid_pat = (1, 1, 0, 1)

            for cyc in range(600):
                rdy = rd_ready_pat[cyc % len(rd_ready_pat)]
                yield dut.rd_data.ready.eq(rdy)

                if wr_idx < total_beats and wr_valid_pat[cyc % len(wr_valid_pat)]:
                    yield dut.wr_data.data.eq(words_b[wr_idx])
                    yield dut.wr_data.first.eq(1 if wr_idx == 0 else 0)
                    yield dut.wr_data.last.eq(1 if wr_idx == total_beats - 1 else 0)
                    yield dut.wr_data.valid.eq(1)
                    wr_driving = True
                else:
                    yield dut.wr_data.valid.eq(0)
                    wr_driving = False

                yield

                if not rd_cmd_done and (yield dut.rd_cmd.ready):
                    rd_cmd_done = True
                    yield dut.rd_cmd.valid.eq(0)
                if not wr_cmd_done and (yield dut.wr_cmd.ready):
                    wr_cmd_done = True
                    yield dut.wr_cmd.valid.eq(0)
                if rdy and (yield dut.rd_data.valid):
                    rd_a_got.append(int((yield dut.rd_data.data)))
                if wr_driving and (yield dut.wr_data.ready):
                    wr_idx += 1

                if rd_cmd_done and wr_cmd_done and wr_idx == total_beats and len(rd_a_got) == total_beats:
                    break
            else:
                raise AssertionError(
                    f"simultaneous R/W timeout (depth={fifo_depth}, rd={len(rd_a_got)}, wr={wr_idx})"
                )

            yield dut.rd_data.ready.eq(0)
            yield dut.wr_data.valid.eq(0)
            for _ in range(150):
                yield
                if (yield dut.wr_done):
                    break
            else:
                raise AssertionError(f"phase-2 wr_done timeout (depth={fifo_depth})")
            self.assertEqual((yield dut.dma_err), 0)

            # Phase 3: read back region B and verify 0 corruption.
            yield from _send_rd_cmd(dut, region_b, row_bytes, num_rows=n_rows, row_stride=row_stride, onchip=1)
            beats_b = yield from _collect_rd_words(dut, total_beats, ready_pattern=(1, 0, 1), max_cycles=300)
            rd_b_got.extend(w for w, _, _ in beats_b)

            # Phase 4: OOB guard at 128 KiB boundary sets dma_err and clears on soft_reset.
            yield from _send_rd_cmd(dut, 128 * 1024, 32, num_rows=1, row_stride=32, onchip=1)
            yield
            yield
            self.assertEqual((yield dut.dma_err), 1)
            yield dut.soft_reset.eq(1)
            yield
            yield dut.soft_reset.eq(0)
            yield
            self.assertEqual((yield dut.dma_err), 0)

        run_simulation(dut, tb())
        self.assertEqual(rd_a_got, words_a)
        self.assertEqual(rd_b_got, words_b)

    def test_scratchpad_depth8_fallback_and_depth32_ultra_parity(self):
        for fifo_depth, ram_style in ((8, None), (32, "ultra"), (32, "block")):
            with self.subTest(fifo_depth=fifo_depth, ram_style=ram_style):
                self._run_simultaneous_rw_case(fifo_depth=fifo_depth, ram_style=ram_style)

        with self.assertRaises(ValueError):
            OnChipArenaScratchpad(data_width=256, size_bytes=4096, fifo_depth=3)
        with self.assertRaises(ValueError):
            OnChipArenaScratchpad(data_width=256, size_bytes=4096, fifo_depth=8, ram_style="hbm")

    def test_tensordma_facade_propagates_fifo_and_scratchpad_options(self):
        dma = TensorDMA(
            mode                  = "axi",
            data_width            = 256,
            phys_addr_width       = 48,
            onchip_arena_bytes    = 128 * 1024,
            rdata_fifo_depth      = 64,
            wdata_fifo_depth      = 64,
            cmd_fifo_depth        = 32,
            fifo_ram_style        = "block",
            scratchpad_fifo_depth = 32,
            scratchpad_ram_style  = "ultra",
        )
        self.assertIsInstance(dma.backend, TensorDMAAXI)
        self.assertEqual(dma.backend.rdata_fifo_depth, 64)
        self.assertEqual(dma.backend.wdata_fifo_depth, 64)
        self.assertEqual(dma.backend.cmd_fifo_depth, 32)
        self.assertEqual(dma.backend.rd_fifo_ram_style, "block")
        self.assertEqual(dma.backend.wr_fifo_ram_style, "block")
        self.assertEqual(dma.scratchpad.fifo_depth, 32)
        self.assertEqual(dma.scratchpad.ram_style, "ultra")
        self.assertIn(("ram_style", "ultra"), dma.scratchpad.mem.attr)


# 4. Mandatory Elaborated Verilog Sync-Read BRAM & URAM Audit (+ xvlog) ----------------------------

class TestElaboratedVerilogBRAMURAMAudit(unittest.TestCase):
    def test_tensor_dma_axi_256bit_verilog_sync_read_bram_audit(self):
        for style_label, fifo_ram_style in (("explicit_block", "block"), ("auto_wide_deep", "auto")):
            with self.subTest(mode=style_label):
                dut = TensorDMAAXI(
                    data_width       = 256,
                    phys_addr_width  = 48,
                    rdata_fifo_depth = 64,
                    wdata_fifo_depth = 64,
                    cmd_fifo_depth   = 32,
                    fifo_ram_style   = fifo_ram_style,
                )
                v_src = str(migen_verilog.convert(dut))
                rams = _audit_verilog_sync_read_rams(v_src)
                block_rams = [r for r in rams if r["style"] == "block"]
                self.assertEqual(len(block_rams), 2, f"Expected 2 BRAM FIFOs (rd+wr), got {rams}")
                for r in block_rams:
                    self.assertGreaterEqual(r["width"], 256)
                    self.assertEqual(r["depth"], 64)
                    self.assertEqual(
                        r["async_assign_reads"],
                        [],
                        f"Combinational async read found on BRAM array {r['name']}: {r['async_assign_reads']}",
                    )
                    self.assertEqual(r["comb_reads"], 0)
                    self.assertGreater(r["sync_reads"], 0)

    def test_onchip_scratchpad_depth32_ultra_verilog_audit(self):
        dut = OnChipArenaScratchpad(
            data_width = 256,
            size_bytes = 128 * 1024,
            fifo_depth = 32,
            ram_style  = "ultra",
        )
        v_src = str(migen_verilog.convert(dut))
        rams = _audit_verilog_sync_read_rams(v_src)

        ultra_rams = [r for r in rams if r["style"] == "ultra"]
        block_rams = [r for r in rams if r["style"] == "block"]

        self.assertEqual(len(ultra_rams), 1, f"Expected 1 URAM288 backing memory, got {rams}")
        self.assertEqual(ultra_rams[0]["name"], "onchip_scratchpad_mem")
        self.assertEqual(ultra_rams[0]["width"], 256)
        self.assertEqual(ultra_rams[0]["depth"], 4096)
        self.assertEqual(ultra_rams[0]["async_assign_reads"], [])
        self.assertEqual(ultra_rams[0]["comb_reads"], 0)
        self.assertGreater(ultra_rams[0]["sync_reads"], 0)

        self.assertEqual(len(block_rams), 2, f"Expected 2 BRAM FIFOs (rd+wr) at depth=32, got {rams}")
        for r in block_rams:
            self.assertGreaterEqual(r["width"], 256)
            self.assertEqual(r["depth"], 32)
            self.assertEqual(r["async_assign_reads"], [])
            self.assertEqual(r["comb_reads"], 0)
            self.assertGreater(r["sync_reads"], 0)

    def test_tensor_dma_native_256bit_verilog_sync_read_bram_audit(self):
        rd_p = LiteDRAMNativePort("read", address_width=20, data_width=256)
        wr_p = LiteDRAMNativePort("write", address_width=20, data_width=256)
        dut = TensorDMANative(
            rd_p,
            wr_p,
            rdata_fifo_depth = 64,
            wdata_fifo_depth = 64,
            fifo_ram_style   = "block",
        )
        v_src = str(migen_verilog.convert(dut))
        rams = _audit_verilog_sync_read_rams(v_src)
        block_rams = [r for r in rams if r["style"] == "block"]
        self.assertEqual(len(block_rams), 3, f"Expected 3 BRAM FIFOs (reader+writer+wr_fifo), got {rams}")
        for r in block_rams:
            self.assertGreaterEqual(r["width"], 256)
            self.assertEqual(r["depth"], 64)
            self.assertEqual(r["async_assign_reads"], [])
            self.assertEqual(r["comb_reads"], 0)
            self.assertGreater(r["sync_reads"], 0)

    def test_xvlog_syntax_check_emitted_verilog(self):
        xvlog = shutil.which("xvlog")
        if xvlog is None:
            self.skipTest("xvlog not available on PATH")

        cases = [
            (
                "tensor_dma_axi_256b_bram.v",
                TensorDMAAXI(
                    data_width       = 256,
                    phys_addr_width  = 48,
                    rdata_fifo_depth = 64,
                    wdata_fifo_depth = 64,
                    cmd_fifo_depth   = 32,
                    fifo_ram_style   = "block",
                ),
            ),
            (
                "onchip_scratchpad_256b_d32_ultra.v",
                OnChipArenaScratchpad(
                    data_width = 256,
                    size_bytes = 128 * 1024,
                    fifo_depth = 32,
                    ram_style  = "ultra",
                ),
            ),
            (
                "tensor_dma_axi_with_scratchpad_ultra.v",
                TensorDMA(
                    mode                  = "axi",
                    data_width            = 256,
                    phys_addr_width       = 48,
                    onchip_arena_bytes    = 128 * 1024,
                    rdata_fifo_depth      = 64,
                    wdata_fifo_depth      = 64,
                    cmd_fifo_depth        = 32,
                    fifo_ram_style        = "block",
                    scratchpad_fifo_depth = 32,
                    scratchpad_ram_style  = "ultra",
                ),
            ),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            for fname, mod in cases:
                with self.subTest(verilog=fname):
                    v_file = tmp_path / fname
                    v_file.write_text(str(migen_verilog.convert(mod, name=v_file.stem)))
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


# 5. Stage 3 OPT-RT4a: Decoupled Mixed ONCHIP+DDR Read Router Verification -------------------------

_VERILOG_KEYWORDS = frozenset({
    "always", "and", "assign", "begin", "case", "casex", "casez", "default",
    "else", "end", "endcase", "endfunction", "endmodule", "for", "function",
    "generate", "endgenerate", "if", "initial", "inout", "input", "integer",
    "localparam", "module", "negedge", "or", "output", "parameter", "posedge",
    "reg", "signed", "unsigned", "wire",
})
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_NUM_LIT_RE = re.compile(r"\b\d+'[sS]?[bBdDhHoO][0-9a-fA-F_xXzZ?]+\b")
_ANY_MEM_DECL_RE = re.compile(
    r"reg\s*\[(?P<msb>\d+):0\]\s*(?P<name>\w+)\s*\[0:(?P<max_idx>\d+)\]\s*;",
    re.MULTILINE,
)


def _strip_verilog_comments_and_translate_off(src: str) -> str:
    src = re.sub(
        r"//\s*synthesis\s+translate_off[\s\S]*?//\s*synthesis\s+translate_on",
        " ",
        src,
    )
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.DOTALL)
    src = re.sub(r"//[^\n]*", " ", src)
    return src


def _extract_balanced_always_blocks(clean_src: str) -> list[tuple[str, str]]:
    """Extract `(sensitivity, body)` for every `always @(...) begin ... end` with nested begins."""
    blocks: list[tuple[str, str]] = []
    header_re = re.compile(r"\balways\s*@\s*\(([^)]*)\)\s*begin\b")
    tok_re = re.compile(r"\b(begin|end)\b")
    pos = 0
    while True:
        m = header_re.search(clean_src, pos)
        if not m:
            break
        sens = m.group(1).strip()
        body_start = m.end()
        depth = 1
        cur = body_start
        end_pos = len(clean_src)
        for tm in tok_re.finditer(clean_src, body_start):
            if tm.group(1) == "begin":
                depth += 1
            else:
                depth -= 1
                if depth == 0:
                    end_pos = tm.start()
                    cur = tm.end()
                    break
        blocks.append((sens, clean_src[body_start:end_pos]))
        pos = cur
    return blocks


def _extract_verilog_idents(expr: str) -> set[str]:
    stripped = _NUM_LIT_RE.sub(" ", expr)
    return {tok for tok in _IDENT_RE.findall(stripped) if tok not in _VERILOG_KEYWORDS}


def _audit_verilog_sync_read_rams_balanced(verilog_src: str) -> list[dict[str, object]]:
    """Balanced-block sync-read check for all `ram_style="block"|"ultra"` arrays."""
    clean = _strip_verilog_comments_and_translate_off(verilog_src)
    comb_bodies = [
        body for sens, body in _extract_balanced_always_blocks(clean)
        if "posedge" not in sens and "negedge" not in sens
    ]
    results: list[dict[str, object]] = []
    for m in _RAM_DECL_RE.finditer(clean):
        style = m.group("style")
        name = m.group("name")
        width = int(m.group("msb")) + 1
        depth = int(m.group("max_idx")) + 1
        async_assign_reads = re.findall(
            rf"^\s*assign\s+[^;]*\b{re.escape(name)}\s*\[",
            clean,
            re.MULTILINE,
        )
        comb_reads = [blk for blk in comb_bodies if re.search(rf"\b{re.escape(name)}\s*\[", blk)]
        sync_reads = re.findall(rf"<=\s*[^;]*\b{re.escape(name)}\s*\[", clean)
        results.append({
            "style": style,
            "name": name,
            "width": width,
            "depth": depth,
            "sync_reads": len(sync_reads),
            "async_assign_reads": async_assign_reads,
            "comb_reads": len(comb_reads),
        })
    return results


def _collect_all_verilog_mem_arrays(verilog_src: str) -> list[tuple[str, int, int]]:
    clean = _strip_verilog_comments_and_translate_off(verilog_src)
    return [
        (m.group("name"), int(m.group("msb")) + 1, int(m.group("max_idx")) + 1)
        for m in _ANY_MEM_DECL_RE.finditer(clean)
    ]


def _build_comb_dep_graph(verilog_src: str) -> dict[str, set[str]]:
    """Statement-precise combinational dependency graph `src_net -> {dst_nets}`.

    Parses both `assign lhs = rhs;` and combinational `always @(*)` blocks (supporting both
    `=` and Migen's `<=` inside `always @(*)` plus nested `if/else/case` condition stacks),
    while excluding clocked `always @(posedge ...)` blocks.
    """
    clean = _strip_verilog_comments_and_translate_off(verilog_src)
    edges: dict[str, set[str]] = {}

    def _add_edge(src_sig: str, dst_sig: str) -> None:
        if src_sig != dst_sig:
            edges.setdefault(src_sig, set()).add(dst_sig)

    for m in re.finditer(
        r"\bassign\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[[^\]]*\])?\s*=\s*([^;]+);",
        clean,
    ):
        lhs = m.group(1)
        for src_sig in _extract_verilog_idents(m.group(2)):
            _add_edge(src_sig, lhs)

    for sens, body in _extract_balanced_always_blocks(clean):
        if "posedge" in sens or "negedge" in sens:
            continue
        cond_stack: list[tuple[str, set[str]]] = []
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            m_else_if = re.match(r"^end\s+else\s+if\s*\((.+)\)\s*begin$", line)
            if m_else_if:
                prev_ids = cond_stack.pop()[1] if (cond_stack and cond_stack[-1][0] == "if") else set()
                cond_stack.append(("if", prev_ids | _extract_verilog_idents(m_else_if.group(1))))
                continue
            if re.match(r"^end\s+else\s+begin$", line):
                # Keep enclosing `if` condition ids active for the `else` branch.
                continue
            m_if = re.match(r"^if\s*\((.+)\)\s*begin$", line)
            if m_if:
                cond_stack.append(("if", _extract_verilog_idents(m_if.group(1))))
                continue
            m_case = re.match(r"^case\s*\((.+)\)$", line)
            if m_case:
                cond_stack.append(("case", _extract_verilog_idents(m_case.group(1))))
                continue
            if line == "endcase":
                while cond_stack and cond_stack[-1][0] != "case":
                    cond_stack.pop()
                if cond_stack:
                    cond_stack.pop()
                continue
            m_case_lbl = re.match(r"^(?:[0-9]+'d[0-9]+|default)\s*:\s*begin$", line)
            if m_case_lbl:
                cond_stack.append(("branch", set()))
                continue
            if line == "end":
                if cond_stack and cond_stack[-1][0] in ("if", "branch"):
                    cond_stack.pop()
                continue
            m_asg = re.match(
                r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[[^\]]*\])?\s*<=?\s*([^;]+);$",
                line,
            )
            if m_asg:
                lhs = m_asg.group(1)
                rhs_ids = _extract_verilog_idents(m_asg.group(2))
                for _kind, c_ids in cond_stack:
                    rhs_ids |= c_ids
                for src_sig in rhs_ids:
                    _add_edge(src_sig, lhs)

    return edges


def _find_reachable(graph: dict[str, set[str]], start: str) -> set[str]:
    visited: set[str] = set()
    q = deque([start])
    while q:
        cur = q.popleft()
        for nxt in graph.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    return visited


def _find_comb_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    color: dict[str, int] = {}
    parent: dict[str, str] = {}
    cycles: list[list[str]] = []
    for node in sorted(graph.keys()):
        if color.get(node, 0) != 0:
            continue
        stack = [(node, iter(sorted(graph.get(node, ()))))]
        color[node] = 1
        while stack:
            u, it = stack[-1]
            try:
                v = next(it)
            except StopIteration:
                color[u] = 2
                stack.pop()
                continue
            st = color.get(v, 0)
            if st == 1:
                cyc = [v, u]
                cur = u
                while cur != v and cur in parent:
                    cur = parent[cur]
                    cyc.append(cur)
                cycles.append(list(reversed(cyc)))
                if len(cycles) >= 5:
                    return cycles
            elif st == 0:
                parent[v] = u
                color[v] = 1
                stack.append((v, iter(sorted(graph.get(v, ())))))
    return cycles


def _find_xvlog() -> str | None:
    found = shutil.which("xvlog")
    if found:
        return found
    vivado_root = os.environ.get("LITEX_ENV_VIVADO", "").strip()
    if vivado_root:
        cand = Path(vivado_root) / "bin" / "xvlog"
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _collect_tensor_dma_axi_ios(dut: TensorDMA) -> set[Signal]:
    ios: set[Signal] = set()
    for ch in (
        dut.m_axi.ar, dut.m_axi.r, dut.m_axi.aw, dut.m_axi.w, dut.m_axi.b,
        dut.rd_cmd, dut.rd_data, dut.wr_cmd, dut.wr_data,
    ):
        for sig in ch.flatten():
            if isinstance(sig, Signal):
                ios.add(sig)
    for attr in (
        "wr_done", "wr_drained", "busy", "ext_wr_drained", "dma_err",
        "dma_timeout_err", "timeout_limit", "soft_reset", "abort", "draining",
        "rd_inflight_beats", "b_pending", "rd_flight_cnt",
    ):
        sig = getattr(dut, attr, None)
        if isinstance(sig, Signal):
            ios.add(sig)
    return ios


def _make_mixed_axi_dma(
    *,
    decoupled_onchip_rd: bool,
    onchip_arena_bytes: int = 128 * 1024,
    rdata_fifo_depth: int = 64,
    wdata_fifo_depth: int = 64,
    cmd_fifo_depth: int = 32,
    scratchpad_fifo_depth: int = 32,
    scratchpad_ram_style: str = "ultra",
) -> TensorDMA:
    return TensorDMA(
        mode                  = "axi",
        data_width            = 256,
        phys_addr_width       = 48,
        onchip_arena_bytes    = onchip_arena_bytes,
        rdata_fifo_depth      = rdata_fifo_depth,
        wdata_fifo_depth      = wdata_fifo_depth,
        cmd_fifo_depth        = cmd_fifo_depth,
        fifo_ram_style        = "block",
        scratchpad_fifo_depth = scratchpad_fifo_depth,
        scratchpad_ram_style  = scratchpad_ram_style,
        decoupled_onchip_rd   = decoupled_onchip_rd,
    )


def _drive_mixed_rd_stream(
    dut: TensorDMA,
    cmds: list[dict[str, object]],
    *,
    ready_fn,
    max_cycles: int = 1600,
):
    """Concurrently issue `cmds` on `dut.rd_cmd` (up to 1 cmd/cyc) and collect all `dut.rd_data` beats."""
    total_beats = sum(len(c["words"]) for c in cmds)
    beats: list[tuple[int, int]] = []
    cmd_idx = 0
    cmd_active = False
    max_flight = 0
    flight_saturated_stalls = 0
    elapsed_cycles = 0

    def _queue_cmd(cmd: dict[str, object]):
        yield dut.rd_cmd.base.eq(int(cmd["base"]))
        yield dut.rd_cmd.row_bytes.eq(int(cmd["row_bytes"]))
        yield dut.rd_cmd.num_rows.eq(1)
        yield dut.rd_cmd.row_stride.eq(int(cmd["row_bytes"]))
        yield dut.rd_cmd.onchip.eq(int(cmd["onchip"]))
        yield dut.rd_cmd.valid.eq(1)

    for cyc in range(max_cycles):
        rdy = 1 if ready_fn(cyc) else 0
        yield dut.rd_data.ready.eq(rdy)
        if not cmd_active and cmd_idx < len(cmds):
            yield from _queue_cmd(cmds[cmd_idx])
            cmd_active = True
        elif not cmd_active:
            yield dut.rd_cmd.valid.eq(0)

        yield

        flight = int((yield dut.rd_flight_cnt))
        if flight > max_flight:
            max_flight = flight

        if cmd_active:
            if int((yield dut.rd_cmd.ready)):
                cmd_idx += 1
                if cmd_idx < len(cmds):
                    yield from _queue_cmd(cmds[cmd_idx])
                    cmd_active = True
                else:
                    yield dut.rd_cmd.valid.eq(0)
                    cmd_active = False
            elif flight == 8:
                flight_saturated_stalls += 1

        if rdy and int((yield dut.rd_data.valid)):
            beats.append((int((yield dut.rd_data.data)), int((yield dut.rd_data.last))))
            if len(beats) == total_beats:
                elapsed_cycles = cyc + 1
                break
    else:
        raise AssertionError(
            f"mixed rd_data collect timeout ({len(beats)}/{total_beats} beats, "
            f"cmd_idx={cmd_idx}/{len(cmds)}, max_flight={max_flight})"
        )

    yield dut.rd_cmd.valid.eq(0)
    yield dut.rd_data.ready.eq(0)
    for _ in range(30):
        yield
        if int((yield dut.rd_flight_cnt)) == 0 and int((yield dut.busy)) == 0:
            break
    else:
        raise AssertionError("TensorDMA did not return to idle after mixed read stream")

    return {
        "beats": beats,
        "cycles": elapsed_cycles,
        "max_flight": max_flight,
        "flight_saturated_stalls": flight_saturated_stalls,
    }


class TestDecoupledOnChipReadRouter(unittest.TestCase):
    def _run_k_tile_ab_case(self, *, decoupled_onchip_rd: bool) -> dict[str, object]:
        # 10 K-tiles alternating ONCHIP ACT (32..256 B) and DDR W (576 B = 18 beats)
        # under 14-cycle AXI DDR read latency (strictly <= 2000 cycles total).
        act_sizes_bytes = [32, 64, 128, 192, 256, 32, 64, 128, 192, 256]
        ddr_w_bytes = 576  # 18 x 32 B beats
        ddr_w_beats = ddr_w_bytes // 32
        axi_read_latency = 14

        dut = _make_mixed_axi_dma(decoupled_onchip_rd=decoupled_onchip_rd)
        self.assertEqual(dut.decoupled_onchip_rd, decoupled_onchip_rd)

        mem = SparseByteMemory(default_byte=0x00)
        onchip_preload_words: list[int] = []
        cmds: list[dict[str, object]] = []
        expected_beats: list[tuple[int, int]] = []

        onchip_offset = 0x0000
        for k, act_bytes in enumerate(act_sizes_bytes):
            act_beats = act_bytes // 32
            act_words = [_pattern_word(100 + k, i, 32) for i in range(act_beats)]
            onchip_preload_words.extend(act_words)
            cmds.append({
                "onchip": 1,
                "base": onchip_offset,
                "row_bytes": act_bytes,
                "words": act_words,
            })
            for i, w in enumerate(act_words):
                expected_beats.append((w, 1 if i == act_beats - 1 else 0))
            onchip_offset += act_bytes

            w_base = 0x10000 + k * 0x400
            w_words = [_pattern_word(200 + k, i, 32) for i in range(ddr_w_beats)]
            mem.write_bytes(w_base, b"".join(w.to_bytes(32, "little") for w in w_words))
            cmds.append({
                "onchip": 0,
                "base": w_base,
                "row_bytes": ddr_w_bytes,
                "words": w_words,
            })
            for i, w in enumerate(w_words):
                expected_beats.append((w, 1 if i == ddr_w_beats - 1 else 0))

        cfg = AXI4ResponderConfig(
            addr_width         = 48,
            mem_addr_bits      = 31,
            data_width         = 256,
            id_width           = 1,
            max_rd_outstanding = 8,
            max_wr_outstanding = 4,
            read_latency       = axi_read_latency,
            write_b_latency    = 2,
            max_cycles         = 1800,
        )
        resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem, monitor_ref_mem=True)
        run_res: dict[str, object] = {}

        def tb():
            # Preload all ONCHIP ACT K-tiles in one burst before timing the read loop.
            preload_bytes = len(onchip_preload_words) * 32
            yield from _send_wr_cmd(dut, 0x0000, preload_bytes, num_rows=1, row_stride=preload_bytes, onchip=1)
            yield from _send_wr_words(dut, onchip_preload_words)
            for _ in range(120):
                yield
                if int((yield dut.wr_done)):
                    break
            else:
                raise AssertionError("ONCHIP ACT preload wr_done timeout")
            self.assertEqual(int((yield dut.dma_err)), 0)

            res = yield from _drive_mixed_rd_stream(
                dut,
                cmds,
                ready_fn=lambda _cyc: True,
                max_cycles=1400,
            )
            self.assertEqual(int((yield dut.dma_err)), 0)
            self.assertEqual(int((yield dut.rd_flight_cnt)), 0)
            run_res.update(res)

        run_simulation(dut, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertLessEqual(resp.cycles, 1800)
        self.assertEqual(len(resp.responder.violations), 0)
        self.assertEqual(len(resp.responder.ar_log), len(act_sizes_bytes))
        # Exact 0-ULP beat-for-beat data + per-command `last` framing in exact command order.
        self.assertEqual(run_res["beats"], expected_beats)

        return {
            "cycles": int(run_res["cycles"]),
            "total_sim_cycles": int(resp.cycles),
            "max_flight": int(run_res["max_flight"]),
            "max_axi_rd_outstanding": int(resp.responder.max_rd_outstanding_observed),
            "axi_protocol_violations": len(resp.responder.violations),
            "k_tiles": len(act_sizes_bytes),
            "act_sizes_bytes": act_sizes_bytes,
            "ddr_w_bytes": ddr_w_bytes,
            "ddr_w_beats": ddr_w_beats,
            "axi_read_latency": axi_read_latency,
        }

    def test_alternating_onchip_act_and_ddr_w_prefetch_ab_throughput(self):
        legacy = self._run_k_tile_ab_case(decoupled_onchip_rd=False)
        decoupled = self._run_k_tile_ab_case(decoupled_onchip_rd=True)

        self.assertEqual(legacy["axi_protocol_violations"], 0)
        self.assertEqual(decoupled["axi_protocol_violations"], 0)
        self.assertEqual(legacy["max_flight"], 1)
        self.assertGreaterEqual(
            decoupled["max_flight"],
            2,
            f"Expected decoupled rd_flight_cnt >= 2 across alternating ONCHIP/DDR, got {decoupled}",
        )
        self.assertGreaterEqual(
            decoupled["max_axi_rd_outstanding"],
            2,
            f"Expected decoupled DDR AR overlap across ONCHIP ACT (max_axi_rd_outstanding >= 2), got {decoupled}",
        )

        legacy_cycles = legacy["cycles"]
        decoupled_cycles = decoupled["cycles"]
        cycle_reduction_pct = (legacy_cycles - decoupled_cycles) / float(legacy_cycles) * 100.0
        speedup = legacy_cycles / float(decoupled_cycles)

        self.assertGreaterEqual(
            cycle_reduction_pct,
            15.0,
            f"Expected >= 15% cycle reduction (legacy={legacy_cycles}, decoupled={decoupled_cycles}, "
            f"reduction={cycle_reduction_pct:.2f}%)",
        )
        self.assertGreaterEqual(
            speedup,
            1.18,
            f"Expected >= 1.18x speedup (legacy={legacy_cycles}, decoupled={decoupled_cycles}, "
            f"speedup={speedup:.3f}x)",
        )

        metrics = {
            "schema_version": 1,
            "workload": {
                "k_tiles": decoupled["k_tiles"],
                "data_width_bits": 256,
                "onchip_act_sizes_bytes": decoupled["act_sizes_bytes"],
                "ddr_weight_bytes": decoupled["ddr_w_bytes"],
                "ddr_weight_beats": decoupled["ddr_w_beats"],
                "axi_read_latency_cycles": decoupled["axi_read_latency"],
                "rdata_fifo_depth": 64,
                "scratchpad_fifo_depth": 32,
                "onchip_arena_bytes": 128 * 1024,
            },
            "legacy_cycles": legacy_cycles,
            "decoupled_cycles": decoupled_cycles,
            "cycle_reduction_pct": round(cycle_reduction_pct, 4),
            "speedup": round(speedup, 4),
            "legacy_max_flight": legacy["max_flight"],
            "decoupled_max_flight": decoupled["max_flight"],
            "legacy_max_axi_rd_outstanding": legacy["max_axi_rd_outstanding"],
            "decoupled_max_axi_rd_outstanding": decoupled["max_axi_rd_outstanding"],
            "axi_protocol_violations": 0,
        }
        metrics_dir = get_build_dir("verify", "opt_rt4")
        metrics_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = metrics_dir / "rt4a_onchip_router_sim_metrics.json"
        metrics_text = json.dumps(metrics, indent=2, sort_keys=False) + "\n"
        path_like = re.compile(r"(?<![\w:])/(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+")
        self.assertIsNone(path_like.search(metrics_text), "Metrics JSON must not contain absolute paths")
        metrics_path.write_text(metrics_text, encoding="utf-8")

        loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
        for key in (
            "legacy_cycles",
            "decoupled_cycles",
            "cycle_reduction_pct",
            "speedup",
            "legacy_max_flight",
            "decoupled_max_flight",
            "axi_protocol_violations",
        ):
            self.assertIn(key, loaded)
        self.assertEqual(loaded["axi_protocol_violations"], 0)
        self.assertGreaterEqual(loaded["decoupled_max_flight"], 2)
        self.assertGreaterEqual(loaded["cycle_reduction_pct"], 15.0)
        self.assertGreaterEqual(loaded["speedup"], 1.18)

    def test_mixed_onchip_ddr_flight_saturation_and_random_backpressure(self):
        # 12 back-to-back mixed ONCHIP/DDR commands saturating rd_flight_cnt == 8 backpressure
        # (and wrapping the 3-bit tag pointers past 8) under heavy random rd_data.ready stalls.
        dut = _make_mixed_axi_dma(decoupled_onchip_rd=True)
        mem = SparseByteMemory(default_byte=0x00)

        # Pattern mixes alternating and consecutive ONCHIP/DDR commands (1..3 beats each so
        # all 8 initial commands comfortably fit in FIFOs while rd_data.ready is stalled).
        cmd_specs = [
            (1, 2), (0, 2), (1, 1), (0, 3),
            (0, 2), (1, 2), (1, 1), (0, 2),
            (1, 3), (0, 2), (0, 1), (1, 2),
        ]
        onchip_preload_words: list[int] = []
        cmds: list[dict[str, object]] = []
        expected_beats: list[tuple[int, int]] = []
        onchip_off = 0x0000
        ddr_off = 0x20000

        for idx, (is_onchip, n_beats) in enumerate(cmd_specs):
            words = [_pattern_word(30 + idx * 7, b, 32) for b in range(n_beats)]
            row_bytes = n_beats * 32
            if is_onchip:
                onchip_preload_words.extend(words)
                base = onchip_off
                onchip_off += row_bytes
            else:
                base = ddr_off
                mem.write_bytes(base, b"".join(w.to_bytes(32, "little") for w in words))
                ddr_off += 0x200
            cmds.append({"onchip": is_onchip, "base": base, "row_bytes": row_bytes, "words": words})
            for b, w in enumerate(words):
                expected_beats.append((w, 1 if b == n_beats - 1 else 0))

        cfg = AXI4ResponderConfig(
            addr_width         = 48,
            mem_addr_bits      = 31,
            data_width         = 256,
            id_width           = 1,
            max_rd_outstanding = 8,
            read_latency       = 6,
            max_cycles         = 1600,
            backpressure       = ChannelBackpressure.periodic(on_cycles=2, off_cycles=1),
        )
        resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem, monitor_ref_mem=True)

        # Deterministic heavy random stall after initial 32-cycle consumer hold so rd_flight_cnt hits 8.
        rng = random.Random(20260401)
        rand_rdy_seq = [0] * 32 + [1 if rng.random() < 0.40 else 0 for _ in range(1400)]
        run_res: dict[str, object] = {}

        def tb():
            preload_bytes = len(onchip_preload_words) * 32
            yield from _send_wr_cmd(dut, 0x0000, preload_bytes, num_rows=1, row_stride=preload_bytes, onchip=1)
            yield from _send_wr_words(dut, onchip_preload_words)
            for _ in range(100):
                yield
                if int((yield dut.wr_done)):
                    break
            else:
                raise AssertionError("preload wr_done timeout")

            res = yield from _drive_mixed_rd_stream(
                dut,
                cmds,
                ready_fn=lambda cyc: rand_rdy_seq[cyc % len(rand_rdy_seq)],
                max_cycles=1300,
            )
            self.assertEqual(int((yield dut.dma_err)), 0)
            run_res.update(res)

        run_simulation(dut, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertLessEqual(resp.cycles, 1600)
        self.assertEqual(run_res["beats"], expected_beats)
        self.assertEqual(
            run_res["max_flight"],
            8,
            f"Expected rd_flight_cnt saturation at 8, got max_flight={run_res['max_flight']}",
        )
        self.assertGreater(
            run_res["flight_saturated_stalls"],
            0,
            "Expected backpressure stall cycles while rd_flight_cnt == 8",
        )

    def _run_midstream_reset_recovery_case(self, *, use_soft_reset: bool) -> None:
        dut = _make_mixed_axi_dma(decoupled_onchip_rd=True)
        mem = SparseByteMemory(default_byte=0x00)

        onchip_abort_words = [_pattern_word(11, i, 32) for i in range(6)]
        onchip_rec_words = [_pattern_word(77, i, 32) for i in range(5)]
        ddr_abort_words = [_pattern_word(22, i, 32) for i in range(12)]
        ddr_rec_words_0 = [_pattern_word(88, i, 32) for i in range(4)]
        ddr_rec_words_1 = [_pattern_word(99, i, 32) for i in range(6)]

        mem.write_bytes(0x30000, b"".join(w.to_bytes(32, "little") for w in ddr_abort_words))
        mem.write_bytes(0x31000, b"".join(w.to_bytes(32, "little") for w in ddr_rec_words_0))
        mem.write_bytes(0x32000, b"".join(w.to_bytes(32, "little") for w in ddr_rec_words_1))

        cfg = AXI4ResponderConfig(
            addr_width         = 48,
            mem_addr_bits      = 31,
            data_width         = 256,
            id_width           = 1,
            max_rd_outstanding = 8,
            read_latency       = 10,
            max_cycles         = 1400,
        )
        resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem, abort_sig=dut.draining)

        recovery_cmds = [
            {"onchip": 1, "base": 0x0100, "row_bytes": 3 * 32, "words": onchip_rec_words[:3]},
            {"onchip": 0, "base": 0x31000, "row_bytes": 4 * 32, "words": ddr_rec_words_0},
            {"onchip": 1, "base": 0x0160, "row_bytes": 2 * 32, "words": onchip_rec_words[3:]},
            {"onchip": 0, "base": 0x32000, "row_bytes": 6 * 32, "words": ddr_rec_words_1},
        ]
        recovery_expected: list[tuple[int, int]] = []
        for c in recovery_cmds:
            ws = c["words"]
            for i, w in enumerate(ws):
                recovery_expected.append((w, 1 if i == len(ws) - 1 else 0))

        rec_res: dict[str, object] = {}

        def tb():
            # Preload ONCHIP regions for both aborted and post-reset recovery reads.
            yield from _send_wr_cmd(dut, 0x0000, len(onchip_abort_words) * 32, onchip=1)
            yield from _send_wr_words(dut, onchip_abort_words)
            for _ in range(80):
                yield
                if int((yield dut.wr_done)):
                    break
            else:
                raise AssertionError("abort region preload timeout")

            yield from _send_wr_cmd(dut, 0x0100, len(onchip_rec_words) * 32, onchip=1)
            yield from _send_wr_words(dut, onchip_rec_words)
            for _ in range(80):
                yield
                if int((yield dut.wr_done)):
                    break
            else:
                raise AssertionError("recovery region preload timeout")

            # Hold consumer backpressured and queue mixed ONCHIP + DDR + ONCHIP + DDR commands.
            yield dut.rd_data.ready.eq(0)
            yield from _send_rd_cmd(dut, 0x0000, 3 * 32, onchip=1)
            yield from _send_rd_cmd(dut, 0x30000, 6 * 32, onchip=0)
            yield from _send_rd_cmd(dut, 0x0060, 3 * 32, onchip=1)
            yield from _send_rd_cmd(dut, 0x300C0, 6 * 32, onchip=0)

            for _ in range(120):
                yield
                if (
                    int((yield dut.rd_flight_cnt)) >= 3
                    and len(resp.responder.ar_log) >= 1
                    and int((yield dut.rd_inflight_beats)) > 0
                    and int((yield dut.scratchpad.rd_fifo.level)) > 0
                ):
                    break
            else:
                raise AssertionError(
                    "Mixed ONCHIP+DDR commands did not become simultaneously in-flight before reset"
                )

            # Assert abort or soft_reset mid-stream while BOTH ONCHIP and DDR are in flight.
            rst_sig = dut.soft_reset if use_soft_reset else dut.abort
            yield rst_sig.eq(1)
            yield
            yield rst_sig.eq(0)

            for _ in range(10):
                yield
                if int((yield dut.draining)):
                    break
            else:
                raise AssertionError("Mixed abort/soft_reset did not enter AXI draining")

            # While draining: rd_cmd blocked, rd_data masked, router tag queue cleared.
            self.assertEqual(int((yield dut.rd_cmd.ready)), 0)
            self.assertEqual(int((yield dut.rd_data.valid)), 0)
            self.assertEqual(int((yield dut.rd_flight_cnt)), 0)

            for _ in range(300):
                yield
                if not int((yield dut.draining)):
                    break
            else:
                raise AssertionError("Mixed abort/soft_reset drain timeout")

            self.assertEqual(int((yield dut.rd_inflight_beats)), 0)
            self.assertEqual(int((yield dut.rd_flight_cnt)), 0)
            self.assertEqual(int((yield dut.scratchpad.rd_fifo.level)), 0)
            self.assertEqual(int((yield dut.backend.rd_fifo.level)), 0)
            self.assertEqual(int((yield dut.dma_err)), 0)
            self.assertEqual(int((yield dut.busy)), 0)

            # Post-reset clean mixed ONCHIP+DDR recovery.
            res = yield from _drive_mixed_rd_stream(
                dut,
                recovery_cmds,
                ready_fn=lambda cyc: (cyc % 3) != 2,
                max_cycles=500,
            )
            self.assertEqual(int((yield dut.dma_err)), 0)
            self.assertEqual(int((yield dut.rd_flight_cnt)), 0)
            rec_res.update(res)

        run_simulation(dut, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertLessEqual(resp.cycles, 1400)
        self.assertEqual(rec_res["beats"], recovery_expected)

    def test_mixed_onchip_ddr_midstream_abort_and_soft_reset_recovery(self):
        for label, use_soft_reset in (("abort", False), ("soft_reset", True)):
            with self.subTest(reset_kind=label):
                self._run_midstream_reset_recovery_case(use_soft_reset=use_soft_reset)

    def test_mixed_onchip_ddr_sticky_oob_and_axi_decerr_propagation(self):
        # Part A: Sticky OOB scratchpad.dma_err remains latched across idle cycles & attempted
        # valid commands until cleared by `abort` (or `soft_reset`), then recovers cleanly.
        arena_bytes = 4096
        dut_oob = _make_mixed_axi_dma(
            decoupled_onchip_rd=True,
            onchip_arena_bytes=arena_bytes,
            scratchpad_fifo_depth=8,
            scratchpad_ram_style="block",
        )
        mem_oob = SparseByteMemory(default_byte=0x00)
        onchip_ok_words = [_pattern_word(41, i, 32) for i in range(2)]
        ddr_ok_words = [_pattern_word(42, i, 32) for i in range(3)]
        mem_oob.write_bytes(0x40000, b"".join(w.to_bytes(32, "little") for w in ddr_ok_words))

        cfg_oob = AXI4ResponderConfig(
            addr_width         = 48,
            mem_addr_bits      = 31,
            data_width         = 256,
            id_width           = 1,
            max_rd_outstanding = 8,
            read_latency       = 4,
            max_cycles         = 1000,
        )
        resp_oob = MigenAXI4MIGResponder(dut_oob.m_axi, cfg_oob, mem=mem_oob, abort_sig=dut_oob.draining)
        rec_oob_beats: list[tuple[int, int]] = []

        def tb_oob():
            yield from _send_wr_cmd(dut_oob, 0x0000, 64, onchip=1)
            yield from _send_wr_words(dut_oob, onchip_ok_words)
            for _ in range(60):
                yield
                if int((yield dut_oob.wr_done)):
                    break
            else:
                raise AssertionError("OOB test preload timeout")

            # Issue OOB scratchpad read at exact arena_bytes limit.
            yield from _send_rd_cmd(dut_oob, arena_bytes, 32, onchip=1)
            for _ in range(10):
                yield
                if int((yield dut_oob.dma_err)):
                    break
            else:
                raise AssertionError("OOB scratchpad read did not assert dut.dma_err")
            self.assertEqual(int((yield dut_oob.scratchpad.dma_err)), 1)
            self.assertEqual(int((yield dut_oob.dma_err)), 1)

            # Confirm error remains sticky across idle cycles AND an attempted valid ONCHIP cmd.
            for _ in range(5):
                yield
                self.assertEqual(int((yield dut_oob.scratchpad.dma_err)), 1)
                self.assertEqual(int((yield dut_oob.dma_err)), 1)
            yield from _send_rd_cmd(dut_oob, 0x0000, 64, onchip=1)
            for _ in range(6):
                yield
                self.assertEqual(int((yield dut_oob.scratchpad.dma_err)), 1)
                self.assertEqual(int((yield dut_oob.dma_err)), 1)
                self.assertEqual(int((yield dut_oob.rd_data.valid)), 0)

            # Clear via `abort` pulse and verify clean mixed ONCHIP+DDR recovery.
            yield dut_oob.abort.eq(1)
            yield
            yield dut_oob.abort.eq(0)
            yield
            self.assertEqual(int((yield dut_oob.scratchpad.dma_err)), 0)
            self.assertEqual(int((yield dut_oob.dma_err)), 0)
            self.assertEqual(int((yield dut_oob.rd_flight_cnt)), 0)

            rec_cmds = [
                {"onchip": 1, "base": 0x0000, "row_bytes": 64, "words": onchip_ok_words},
                {"onchip": 0, "base": 0x40000, "row_bytes": 96, "words": ddr_ok_words},
            ]
            res = yield from _drive_mixed_rd_stream(dut_oob, rec_cmds, ready_fn=lambda _c: True, max_cycles=300)
            rec_oob_beats.extend(res["beats"])
            self.assertEqual(int((yield dut_oob.dma_err)), 0)

        run_simulation(dut_oob, [tb_oob(), resp_oob.generator()])
        resp_oob.responder.assert_clean_and_drained()
        self.assertLessEqual(resp_oob.cycles, 1000)
        self.assertEqual(
            rec_oob_beats,
            [(onchip_ok_words[0], 0), (onchip_ok_words[1], 1),
             (ddr_ok_words[0], 0), (ddr_ok_words[1], 0), (ddr_ok_words[2], 1)],
        )

        # Part B: Sticky AXI RRESP DECERR propagation across mixed ONCHIP+DDR stream,
        # remaining sticky until `soft_reset`, draining cleanly, and recovering with 0-ULP.
        dut_dec = _make_mixed_axi_dma(
            decoupled_onchip_rd=True,
            onchip_arena_bytes=arena_bytes,
            scratchpad_fifo_depth=8,
            scratchpad_ram_style="block",
        )
        mem_dec = SparseByteMemory(default_byte=0x00)
        ddr_bad_words = [_pattern_word(51, i, 32) for i in range(4)]
        ddr_good_words = [_pattern_word(52, i, 32) for i in range(4)]
        mem_dec.write_bytes(0x50000, b"".join(w.to_bytes(32, "little") for w in ddr_bad_words))
        mem_dec.write_bytes(0x51000, b"".join(w.to_bytes(32, "little") for w in ddr_good_words))

        cfg_dec = AXI4ResponderConfig(
            addr_width         = 48,
            mem_addr_bits      = 31,
            data_width         = 256,
            id_width           = 1,
            max_rd_outstanding = 8,
            read_latency       = 4,
            max_cycles         = 1000,
            r_error_rules      = (ErrorInjectionRule(resp=AXI_RESP_DECERR, tx_index=0, beat_idx=1),),
        )
        resp_dec = MigenAXI4MIGResponder(dut_dec.m_axi, cfg_dec, mem=mem_dec, abort_sig=dut_dec.draining)
        rec_dec_beats: list[tuple[int, int]] = []

        def tb_decerr():
            yield from _send_wr_cmd(dut_dec, 0x0000, 64, onchip=1)
            yield from _send_wr_words(dut_dec, onchip_ok_words)
            for _ in range(60):
                yield
                if int((yield dut_dec.wr_done)):
                    break
            else:
                raise AssertionError("DECERR test preload timeout")

            # Issue ONCHIP read followed immediately by DDR read whose beat 1 returns DECERR.
            yield dut_dec.rd_data.ready.eq(1)
            yield from _send_rd_cmd(dut_dec, 0x0000, 64, onchip=1)
            yield from _send_rd_cmd(dut_dec, 0x50000, 128, onchip=0)

            for _ in range(120):
                yield
                if int((yield dut_dec.dma_err)):
                    break
            else:
                raise AssertionError("AXI RRESP DECERR did not propagate to dut.dma_err")
            yield dut_dec.rd_data.ready.eq(0)

            self.assertEqual(int((yield dut_dec.backend.dma_err)), 1)
            self.assertEqual(int((yield dut_dec.dma_err)), 1)

            # Confirm error remains sticky across idle cycles & attempted read command.
            for _ in range(8):
                yield
                self.assertEqual(int((yield dut_dec.backend.dma_err)), 1)
                self.assertEqual(int((yield dut_dec.dma_err)), 1)
            yield from _send_rd_cmd(dut_dec, 0x0000, 64, onchip=1)
            for _ in range(5):
                yield
                self.assertEqual(int((yield dut_dec.dma_err)), 1)

            # Clear via `soft_reset`, wait for AXI drain, verify clean error-free recovery.
            yield dut_dec.soft_reset.eq(1)
            yield
            yield dut_dec.soft_reset.eq(0)
            for _ in range(120):
                yield
                if not int((yield dut_dec.draining)):
                    break
            else:
                raise AssertionError("DECERR soft_reset drain timeout")

            self.assertEqual(int((yield dut_dec.backend.dma_err)), 0)
            self.assertEqual(int((yield dut_dec.dma_err)), 0)
            self.assertEqual(int((yield dut_dec.rd_inflight_beats)), 0)
            self.assertEqual(int((yield dut_dec.rd_flight_cnt)), 0)

            rec_cmds = [
                {"onchip": 1, "base": 0x0000, "row_bytes": 64, "words": onchip_ok_words},
                {"onchip": 0, "base": 0x51000, "row_bytes": 128, "words": ddr_good_words},
            ]
            res = yield from _drive_mixed_rd_stream(dut_dec, rec_cmds, ready_fn=lambda _c: True, max_cycles=300)
            rec_dec_beats.extend(res["beats"])
            self.assertEqual(int((yield dut_dec.dma_err)), 0)

        run_simulation(dut_dec, [tb_decerr(), resp_dec.generator()])
        resp_dec.responder.assert_clean_and_drained()
        self.assertLessEqual(resp_dec.cycles, 1000)
        self.assertEqual(
            rec_dec_beats,
            [(onchip_ok_words[0], 0), (onchip_ok_words[1], 1),
             (ddr_good_words[0], 0), (ddr_good_words[1], 0),
             (ddr_good_words[2], 0), (ddr_good_words[3], 1)],
        )

    def test_decoupled_onchip_rd_invalid_non_bool_rejected(self):
        default_dma = _make_mixed_axi_dma(decoupled_onchip_rd=True)
        self.assertTrue(default_dma.decoupled_onchip_rd)
        implicit_default = TensorDMA(mode="axi", data_width=256, onchip_arena_bytes=4096)
        self.assertTrue(implicit_default.decoupled_onchip_rd)

        for bad_val in (1, 0, "true", "false", None, [True]):
            with self.subTest(decoupled_onchip_rd=bad_val):
                with self.assertRaisesRegex(ValueError, r"decoupled_onchip_rd must be a bool"):
                    TensorDMA(
                        mode                = "axi",
                        data_width          = 256,
                        onchip_arena_bytes  = 4096,
                        decoupled_onchip_rd = bad_val,
                    )

    def test_decoupled_vs_legacy_elaborated_verilog_audit_and_xvlog(self):
        dut_dec = _make_mixed_axi_dma(decoupled_onchip_rd=True)
        dut_leg = _make_mixed_axi_dma(decoupled_onchip_rd=False)

        conv_dec = migen_verilog.convert(
            dut_dec,
            ios=_collect_tensor_dma_axi_ios(dut_dec),
            name="tensor_dma_decoupled_onchip_rd",
        )
        conv_leg = migen_verilog.convert(
            dut_leg,
            ios=_collect_tensor_dma_axi_ios(dut_leg),
            name="tensor_dma_legacy_onchip_rd",
        )
        v_dec = str(conv_dec)
        v_leg = str(conv_leg)

        # 1. Pure FF tag queue signals `rd_tag_onchip_0..7` present in decoupled, absent in legacy.
        for i in range(8):
            self.assertRegex(
                v_dec,
                rf"\brd_tag_onchip_{i}\b",
                f"Expected rd_tag_onchip_{i} in decoupled TensorDMA Verilog",
            )
            self.assertNotRegex(
                v_leg,
                rf"\brd_tag_onchip_{i}\b",
                f"Unexpected rd_tag_onchip_{i} in legacy TensorDMA Verilog",
            )

        # 2. Zero extra `Memory` arrays and zero extra `ram_style` arrays (decoupled vs legacy).
        all_mems_dec = _collect_all_verilog_mem_arrays(v_dec)
        all_mems_leg = _collect_all_verilog_mem_arrays(v_leg)
        self.assertEqual(
            sorted((w, d) for _, w, d in all_mems_dec),
            sorted((w, d) for _, w, d in all_mems_leg),
            f"Decoupled router added extra Memory arrays: dec={all_mems_dec} vs leg={all_mems_leg}",
        )

        # 3. Zero async-read `ram_style="block"|"ultra"` arrays in both modes.
        rams_dec = _audit_verilog_sync_read_rams_balanced(v_dec)
        rams_leg = _audit_verilog_sync_read_rams_balanced(v_leg)
        self.assertEqual(
            sorted((r["style"], r["width"], r["depth"]) for r in rams_dec),
            sorted((r["style"], r["width"], r["depth"]) for r in rams_leg),
            f"ram_style array inventory mismatch: dec={rams_dec} vs leg={rams_leg}",
        )
        for label, rams in (("decoupled", rams_dec), ("legacy", rams_leg)):
            self.assertEqual(len(rams), 5, f"Expected 1 URAM + 4 BRAM arrays in {label}, got {rams}")
            for r in rams:
                self.assertEqual(
                    r["async_assign_reads"],
                    [],
                    f"{label} {r['name']} has async assign reads: {r['async_assign_reads']}",
                )
                self.assertEqual(r["comb_reads"], 0, f"{label} {r['name']} has combinational reads")
                self.assertGreater(r["sync_reads"], 0, f"{label} {r['name']} missing clocked reads")

        # 4. Zero combinational cycles and zero `VALID <-> READY` loops on AXI4 & stream ports.
        for label, dut, conv, v_src in (
            ("decoupled", dut_dec, conv_dec, v_dec),
            ("legacy", dut_leg, conv_leg, v_leg),
        ):
            with self.subTest(comb_audit=label):
                graph = _build_comb_dep_graph(v_src)
                cycles = _find_comb_cycles(graph)
                self.assertEqual(cycles, [], f"{label} Verilog has combinational cycles: {cycles}")

                port_names = set(
                    re.findall(r"\b(?:input|output)\s+(?:wire\s+|reg\s+)?(?:\[\d+:0\]\s+)?(\w+)\b", v_src)
                )

                def _net(sig: Signal) -> str:
                    name = conv.ns.get_name(sig)
                    self.assertIn(name, port_names, f"{label}: port {name!r} missing")
                    return name

                rd_cmd_valid = _net(dut.rd_cmd.valid)
                rd_cmd_ready = _net(dut.rd_cmd.ready)
                rd_data_valid = _net(dut.rd_data.valid)
                rd_data_ready = _net(dut.rd_data.ready)
                rd_data_data = _net(dut.rd_data.data)
                rd_data_last = _net(dut.rd_data.last)
                wr_cmd_valid = _net(dut.wr_cmd.valid)
                wr_cmd_ready = _net(dut.wr_cmd.ready)
                wr_data_valid = _net(dut.wr_data.valid)
                wr_data_ready = _net(dut.wr_data.ready)
                ar_ready = _net(dut.m_axi.ar.ready)
                ar_valid = _net(dut.m_axi.ar.valid)
                aw_ready = _net(dut.m_axi.aw.ready)
                aw_valid = _net(dut.m_axi.aw.valid)
                w_ready = _net(dut.m_axi.w.ready)
                w_valid = _net(dut.m_axi.w.valid)
                r_valid = _net(dut.m_axi.r.valid)
                r_ready = _net(dut.m_axi.r.ready)
                b_valid = _net(dut.m_axi.b.valid)
                b_ready = _net(dut.m_axi.b.ready)

                self.assertNotIn(rd_cmd_ready, _find_reachable(graph, rd_cmd_valid))
                self.assertNotIn(wr_cmd_ready, _find_reachable(graph, wr_cmd_valid))
                self.assertNotIn(wr_data_ready, _find_reachable(graph, wr_data_valid))
                rd_data_rdy_reach = _find_reachable(graph, rd_data_ready)
                for forbidden in (rd_data_valid, rd_data_data, rd_data_last, rd_cmd_ready):
                    self.assertNotIn(
                        forbidden,
                        rd_data_rdy_reach,
                        f"{label}: comb path {rd_data_ready} -> {forbidden}",
                    )
                self.assertNotIn(ar_valid, _find_reachable(graph, ar_ready))
                self.assertNotIn(rd_cmd_ready, _find_reachable(graph, ar_ready))
                self.assertNotIn(aw_valid, _find_reachable(graph, aw_ready))
                self.assertNotIn(w_valid, _find_reachable(graph, w_ready))
                self.assertNotIn(r_ready, _find_reachable(graph, r_valid))
                self.assertNotIn(b_ready, _find_reachable(graph, b_valid))

        # Negative self-check: confirm static analyzer catches synthetic VALID<->READY comb loop.
        bad_v = (
            "module bad_loop(input rd_data_ready, output reg rd_data_valid);\n"
            "  reg tmp;\n"
            "  always @(*) begin\n"
            "    tmp <= rd_data_ready;\n"
            "    rd_data_valid <= tmp;\n"
            "  end\n"
            "endmodule\n"
        )
        bad_g = _build_comb_dep_graph(bad_v)
        self.assertIn("rd_data_valid", _find_reachable(bad_g, "rd_data_ready"))

        # 5. Vivado `xvlog` syntax verification when `xvlog` is available.
        xvlog = _find_xvlog()
        if xvlog is not None:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                for fname, v_src in (
                    ("tensor_dma_decoupled_onchip_rd.v", v_dec),
                    ("tensor_dma_legacy_onchip_rd.v", v_leg),
                ):
                    with self.subTest(xvlog=fname):
                        v_file = tmp_path / fname
                        v_file.write_text(v_src, encoding="utf-8")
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
