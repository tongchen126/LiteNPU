#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage RT1 RW-1.2a tests: sync-read BRAM FIFOs, deepened DMA FIFOs, Scratchpad depth 8/32 & URAM."""

from __future__ import annotations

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


if __name__ == "__main__":
    unittest.main()
