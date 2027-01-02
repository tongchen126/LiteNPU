#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 2A Directed RTL Verification: TensorDMA Pending-Write Hazard Interlock & CommandRing Low-Watermark Refill.

Covers ADR-0027 §2 & §4 with fast directed `migen.sim` probes (< 3s per test):
  1. `TensorDMA` hardware pending-write hazard interlock (`onchip_arena_bytes=0` and `4096`):
     - Disjoint write + read overlap with delayed `BVALID` (zero read stall while `b_pending > 0`).
     - Overlapping 1D & 2D strided RAW write -> read stalls until `BVALID` and returns new data.
     - Overlapping WAW write -> write, 4-entry table saturation, and >1 MiB stride `pw_overflow` drain.
     - ONCHIP scratchpad RAW write -> read interlock + concurrent external write independence.
     - `soft_reset` / `abort` / `BRESP != 0` cleanly clear pending-write table and recover.
  2. `CommandRing` low-watermark background refill & write-drain barriers:
     - 64-descriptor stream (`ring_depth=32`) with `engine_rd_idle` pulsed during compute tail:
       background refill triggers at `desc_level <= 16`, overlaps compute, eliminates boundary stall,
       preserves strict `fetching` vs read mutual exclusion, and does not inflate `batch_stall_cycles`.
     - Circular ring wrap-around during background refill (`ring_order=5`, starting at slot 24).
     - `DISPATCH` waits cleanly if a background fetch is still in flight when a short tile completes.
     - Unconditional write-drain barriers on `OP_NOP_FENCE` (`irq_fence=0` & `1`), `OP_SET_BASE`
       (before `op_set_base_we`), and stream-end (`WAIT_STREAM_DRAIN`, plus new `wptr` wakeup).
     - Error and abort handling (`dma_err_in`, `ring_overflow`, `base_misaligned`, `cmd_abort`)
       during background refill.
"""

from __future__ import annotations

import struct
import unittest

from migen import passive, run_simulation

from litenpu.common import AddrSpaceID, DescOpcode, HWOpMode, HWTileDesc
from litenpu.core.cmd_ring import CommandRing
from litenpu.frontend.dma import TensorDMA


# --------------------------------------------------------------------------------------------------
# Controlled AXI4-Full Slave Model (Commits Writes on BVALID to Catch Any RAW Hazard Violation)
# --------------------------------------------------------------------------------------------------

def make_controlled_axi_slave(
    m_axi,
    mem: bytearray,
    *,
    rd_delay: int = 2,
    b_delay: int = 20,
    bresp_queue: list[int] | None = None,
    events: dict | None = None,
):
    """Deterministic AXI4-Full slave model that commits write data to `mem` strictly on `BVALID`.

    Committing write bytes on `BVALID` (rather than `WLAST`) guarantees that any read prematurely
    bypassing an uncommitted write observes stale memory bytes and immediately fails data checks.
    """
    dw = len(m_axi.r.data)
    beat_bytes = dw // 8
    bresp_list = bresp_queue if bresp_queue is not None else []
    ev = events if events is not None else {}
    ev.setdefault("ar_cycles", [])
    ev.setdefault("aw_cycles", [])
    ev.setdefault("b_cycles", [])
    ev.setdefault("r_last_cycles", [])

    @passive
    def axi_slave():
        cyc = 0
        # Read queue: list of (ready_cycle, addr, len_beats, rid)
        ar_queue: list[tuple[int, int, int, int]] = []
        r_active = None  # [addr, beats_left, rid]

        # Write tracking:
        # aw_queue holds (addr, len_beats, wid) waiting for W beats
        aw_queue: list[tuple[int, int, int]] = []
        w_cur = None  # [addr, beats_left, wid, staged_writes: list[(byte_addr, byte_val)]]
        # b_queue holds (ready_cycle, wid, bresp, staged_writes)
        b_queue: list[tuple[int, int, int, list[tuple[int, int]]]] = []
        b_driving = None  # (wid, bresp, staged_writes)

        yield m_axi.ar.ready.eq(1)
        yield m_axi.aw.ready.eq(1)
        yield m_axi.w.ready.eq(1)
        yield m_axi.r.valid.eq(0)
        yield m_axi.r.last.eq(0)
        yield m_axi.r.resp.eq(0)
        yield m_axi.b.valid.eq(0)
        yield m_axi.b.resp.eq(0)

        while True:
            # Drive R channel from active burst or ready AR entry.
            if r_active is None and ar_queue and ar_queue[0][0] <= cyc:
                _, addr, nbeats, rid = ar_queue.pop(0)
                r_active = [addr, nbeats, rid]

            if r_active is not None:
                addr, beats_left, rid = r_active
                word = int.from_bytes(mem[addr : addr + beat_bytes], "little")
                yield m_axi.r.valid.eq(1)
                yield m_axi.r.data.eq(word)
                yield m_axi.r.last.eq(1 if beats_left == 1 else 0)
                yield m_axi.r.id.eq(rid)
                yield m_axi.r.resp.eq(0)
            else:
                yield m_axi.r.valid.eq(0)
                yield m_axi.r.last.eq(0)

            # Drive B channel once b_delay elapses.
            if b_driving is None and b_queue and b_queue[0][0] <= cyc:
                _, wid, bresp, staged = b_queue.pop(0)
                b_driving = (wid, bresp, staged)

            if b_driving is not None:
                wid, bresp, _ = b_driving
                yield m_axi.b.valid.eq(1)
                yield m_axi.b.id.eq(wid)
                yield m_axi.b.resp.eq(bresp)
            else:
                yield m_axi.b.valid.eq(0)
                yield m_axi.b.resp.eq(0)

            yield

            # Sample handshakes at rising edge.
            if (yield m_axi.ar.valid) and (yield m_axi.ar.ready):
                ar_addr = int((yield m_axi.ar.addr))
                ar_len = int((yield m_axi.ar.len)) + 1
                ar_id = int((yield m_axi.ar.id))
                ar_queue.append((cyc + rd_delay, ar_addr, ar_len, ar_id))
                ev["ar_cycles"].append((cyc, ar_addr, ar_len))

            if r_active is not None and (yield m_axi.r.valid) and (yield m_axi.r.ready):
                r_active[0] += beat_bytes
                r_active[1] -= 1
                if r_active[1] == 0:
                    ev["r_last_cycles"].append(cyc)
                    r_active = None

            if (yield m_axi.aw.valid) and (yield m_axi.aw.ready):
                aw_addr = int((yield m_axi.aw.addr))
                aw_len = int((yield m_axi.aw.len)) + 1
                aw_id = int((yield m_axi.aw.id))
                aw_queue.append((aw_addr, aw_len, aw_id))
                ev["aw_cycles"].append((cyc, aw_addr, aw_len))

            if (yield m_axi.w.valid) and (yield m_axi.w.ready):
                if w_cur is None:
                    if not aw_queue:
                        raise AssertionError("AXI W beat received without preceding AW")
                    aw_addr, aw_len, aw_id = aw_queue.pop(0)
                    w_cur = [aw_addr, aw_len, aw_id, []]
                wdata = int((yield m_axi.w.data))
                wstrb = int((yield m_axi.w.strb))
                wlast = int((yield m_axi.w.last))
                for b in range(beat_bytes):
                    if (wstrb >> b) & 1:
                        w_cur[3].append((w_cur[0] + b, (wdata >> (8 * b)) & 0xFF))
                w_cur[0] += beat_bytes
                w_cur[1] -= 1
                if w_cur[1] == 0:
                    if not wlast:
                        raise AssertionError("AXI WLAST missing on final write beat")
                    resp = bresp_list.pop(0) if bresp_list else 0
                    b_queue.append((cyc + b_delay, w_cur[2], resp, w_cur[3]))
                    w_cur = None
                elif wlast:
                    raise AssertionError("AXI WLAST asserted prematurely")

            if b_driving is not None and (yield m_axi.b.valid) and (yield m_axi.b.ready):
                _, bresp, staged = b_driving
                if bresp == 0:
                    for byte_addr, byte_val in staged:
                        if 0 <= byte_addr < len(mem):
                            mem[byte_addr] = byte_val
                ev["b_cycles"].append((cyc, bresp))
                b_driving = None

            cyc += 1

    return axi_slave()


def _send_cmd(ep, base: int, row_bytes: int, num_rows: int = 1, row_stride: int | None = None, onchip: int = 0, timeout: int = 400):
    if row_stride is None:
        row_stride = row_bytes
    yield ep.base.eq(base)
    yield ep.row_bytes.eq(row_bytes)
    yield ep.num_rows.eq(num_rows)
    yield ep.row_stride.eq(row_stride)
    yield ep.onchip.eq(onchip)
    yield ep.first.eq(1)
    yield ep.last.eq(1)
    yield ep.valid.eq(1)
    for _ in range(timeout):
        yield
        if (yield ep.ready):
            yield ep.valid.eq(0)
            return
    raise AssertionError(f"DMA cmd handshake timeout (base=0x{base:x}, onchip={onchip})")


def _send_wr_beats(ep, data_bytes: bytes, beat_bytes: int, timeout: int = 400):
    assert len(data_bytes) % beat_bytes == 0
    n_beats = len(data_bytes) // beat_bytes
    for i in range(n_beats):
        word = int.from_bytes(data_bytes[i * beat_bytes : (i + 1) * beat_bytes], "little")
        yield ep.data.eq(word)
        yield ep.first.eq(1 if i == 0 else 0)
        yield ep.last.eq(1 if i == n_beats - 1 else 0)
        yield ep.valid.eq(1)
        for _ in range(timeout):
            yield
            if (yield ep.ready):
                break
        else:
            raise AssertionError(f"wr_data beat {i}/{n_beats} timeout")
    yield ep.valid.eq(0)


def _recv_rd_beats(ep, n_beats: int, beat_bytes: int, timeout: int = 400):
    out = bytearray()
    yield ep.ready.eq(1)
    got = 0
    for _ in range(timeout):
        yield
        if (yield ep.valid):
            word = int((yield ep.data))
            out.extend(word.to_bytes(beat_bytes, "little"))
            got += 1
            if got == n_beats:
                yield ep.ready.eq(0)
                return bytes(out)
    raise AssertionError(f"rd_data timeout after {got}/{n_beats} beats")


# --------------------------------------------------------------------------------------------------
# Suite 1: TensorDMA Pending-Write Hazard Interlock (onchip_arena_bytes=0 and 4096)
# --------------------------------------------------------------------------------------------------

class TestPhase2TensorDMAHazard(unittest.TestCase):
    def _make_dut(self, onchip_arena_bytes: int, data_width: int = 256, vram_bytes: int = 0x20000):
        return TensorDMA(
            mode="axi",
            data_width=data_width,
            phys_addr_width=32,
            onchip_arena_bytes=onchip_arena_bytes,
            vram_bytes=vram_bytes,
            fifo_depth=16,
            rdata_fifo_depth=16,
            wdata_fifo_depth=16,
        )

    def test_01_disjoint_write_read_overlap_zero_stall(self):
        """Disjoint external read proceeds with zero stall while slow BVALID holds write b_pending > 0."""
        for onchip_kb in (0, 4096):
            with self.subTest(onchip_arena_bytes=onchip_kb):
                dut = self._make_dut(onchip_kb, data_width=256)
                mem = bytearray(0x8000)
                pat_rd = bytes((0x30 + i) & 0xFF for i in range(64))
                pat_wr = bytes((0xA0 + i) & 0xFF for i in range(64))
                mem[0x2000 : 0x2040] = pat_rd
                ev: dict = {}
                obs: dict = {}

                def tb():
                    # Issue slow external write to [0x1000, 0x1040).
                    yield from _send_cmd(dut.wr_cmd, 0x1000, 64, 1, 64, onchip=0)
                    yield from _send_wr_beats(dut.wr_data, pat_wr, 32)
                    # Wait a couple cycles until AW is accepted and b_pending > 0.
                    for _ in range(20):
                        if (yield dut.b_pending) > 0:
                            break
                        yield
                    self.assertGreater(int((yield dut.b_pending)), 0)
                    self.assertEqual(int((yield dut.wr_done)), 0)
                    self.assertEqual(int((yield dut.pw_cnt)), 1)

                    # Immediately issue DISJOINT read to [0x2000, 0x2040) while b_pending > 0!
                    yield from _send_cmd(dut.rd_cmd, 0x2000, 64, 1, 64, onchip=0)
                    got = yield from _recv_rd_beats(dut.rd_data, 2, 32)
                    obs["got"] = got
                    obs["b_pending_at_rd_done"] = int((yield dut.b_pending))
                    obs["wr_done_at_rd_done"] = int((yield dut.wr_done))

                    # Wait for write BVALID drain.
                    for _ in range(100):
                        if (yield dut.wr_done):
                            break
                        yield
                    self.assertEqual(int((yield dut.wr_done)), 1)
                    self.assertEqual(int((yield dut.rd_idle)), 1)
                    yield
                    self.assertEqual(int((yield dut.pw_cnt)), 0)

                run_simulation(dut, [tb(), make_controlled_axi_slave(dut.m_axi, mem, rd_delay=1, b_delay=30, events=ev)])
                self.assertEqual(obs["got"], pat_rd)
                # Disjoint read MUST complete BEFORE slow BVALID arrives!
                self.assertGreater(obs["b_pending_at_rd_done"], 0)
                self.assertEqual(obs["wr_done_at_rd_done"], 0)
                self.assertEqual(bytes(mem[0x1000 : 0x1040]), pat_wr)

    def test_02_overlapping_raw_1d_and_2d_stalls_until_bvalid(self):
        """Overlapping 1D and 2D strided RAW write->read stalls until BVALID and returns newly written data."""
        for onchip_kb in (0, 4096):
            with self.subTest(onchip_arena_bytes=onchip_kb):
                dut = self._make_dut(onchip_kb, data_width=256)
                mem = bytearray(0x8000)
                # Fill with stale 0xEE pattern.
                mem[0x1000 : 0x1400] = b"\xee" * 0x400
                pat_1d = bytes((0x40 + i) & 0xFF for i in range(64))
                pat_2d = bytes((0x80 + i) & 0xFF for i in range(128))  # 4 rows x 32 B
                ev: dict = {}
                obs: dict = {}

                def tb():
                    # --- Part A: 1D partial overlap ([0x1000, 0x1040) written, [0x1020, 0x1060) read) ---
                    yield from _send_cmd(dut.wr_cmd, 0x1000, 64, 1, 64, onchip=0)
                    yield from _send_wr_beats(dut.wr_data, pat_1d, 32)
                    # Immediately issue overlapping read without waiting for wr_done!
                    yield from _send_cmd(dut.rd_cmd, 0x1020, 64, 1, 64, onchip=0)
                    obs["got_1d"] = yield from _recv_rd_beats(dut.rd_data, 2, 32)

                    for _ in range(50):
                        if (yield dut.wr_done) and (yield dut.rd_idle):
                            break
                        yield
                    self.assertEqual(int((yield dut.wr_done)), 1)

                    # --- Part B: 2D strided write (base=0x1100, row_bytes=32, num_rows=4, stride=128) ---
                    # Touches [0x1100..0x1120), [0x1180..0x11A0), [0x1200..0x1220), [0x1280..0x12A0)
                    yield from _send_cmd(dut.wr_cmd, 0x1100, 32, 4, 128, onchip=0)
                    yield from _send_wr_beats(dut.wr_data, pat_2d, 32)
                    # Immediately read last row [0x1280, 0x12A0)!
                    yield from _send_cmd(dut.rd_cmd, 0x1280, 32, 1, 32, onchip=0)
                    obs["got_2d_last_row"] = yield from _recv_rd_beats(dut.rd_data, 1, 32)

                    for _ in range(50):
                        if (yield dut.wr_done) and (yield dut.rd_idle):
                            break
                        yield

                run_simulation(dut, [tb(), make_controlled_axi_slave(dut.m_axi, mem, rd_delay=1, b_delay=20, events=ev)])
                # Must see newly written bytes in overlapping half [0x1020..0x1040) and untouched 0xEE in [0x1040..0x1060).
                self.assertEqual(obs["got_1d"][:32], pat_1d[32:64])
                self.assertEqual(obs["got_1d"][32:64], b"\xee" * 32)
                # Must see newly written 4th row of 2D strided write!
                self.assertEqual(obs["got_2d_last_row"], pat_2d[96:128])
                # Verify the 1D read AR was issued strictly AFTER the 1D write's BVALID!
                self.assertGreaterEqual(ev["ar_cycles"][0][0], ev["b_cycles"][0][0])

    def test_03_waw_overlap_4entry_saturation_and_stride_overflow(self):
        """4 disjoint writes pipeline freely; 5th write, overlapping WAW, and >1 MiB stride drain cleanly."""
        for onchip_kb in (0, 4096):
            with self.subTest(onchip_arena_bytes=onchip_kb):
                dut = self._make_dut(onchip_kb, data_width=256, vram_bytes=0)
                mem = bytearray(0x8000)
                ev: dict = {}
                obs: dict = {"max_pw_cnt": 0, "saw_overflow": 0}

                def tb():
                    # 1. Pipeline 4 disjoint writes while slow BVALID keeps all 4 uncommitted.
                    for i in range(4):
                        addr = 0x1000 + i * 0x100
                        pat = bytes([0x10 + i] * 32)
                        yield from _send_cmd(dut.wr_cmd, addr, 32, 1, 32, onchip=0)
                        yield from _send_wr_beats(dut.wr_data, pat, 32)
                        pw = int((yield dut.pw_cnt))
                        if pw > obs["max_pw_cnt"]:
                            obs["max_pw_cnt"] = pw
                    # Also capture pw_cnt on next cycle after 4th write cmd.
                    yield
                    pw = int((yield dut.pw_cnt))
                    if pw > obs["max_pw_cnt"]:
                        obs["max_pw_cnt"] = pw
                    self.assertEqual(obs["max_pw_cnt"], 4)

                    # 2. 5th disjoint write (saturation) must drain the 4 pending writes cleanly without deadlock.
                    yield from _send_cmd(dut.wr_cmd, 0x1400, 32, 1, 32, onchip=0)
                    yield from _send_wr_beats(dut.wr_data, bytes([0x55] * 32), 32)

                    for _ in range(120):
                        if (yield dut.wr_done):
                            break
                        yield
                    self.assertEqual(int((yield dut.wr_done)), 1)

                    # 3. Overlapping WAW: Write A (0xAA) followed immediately by Write B (0xBB) to same address.
                    yield from _send_cmd(dut.wr_cmd, 0x2000, 32, 1, 32, onchip=0)
                    yield from _send_wr_beats(dut.wr_data, bytes([0xAA] * 32), 32)
                    yield from _send_cmd(dut.wr_cmd, 0x2000, 32, 1, 32, onchip=0)
                    yield from _send_wr_beats(dut.wr_data, bytes([0xBB] * 32), 32)

                    for _ in range(120):
                        if (yield dut.wr_done):
                            break
                        yield
                    self.assertEqual(int((yield dut.wr_done)), 1)

                    # 4. Large stride (>= 1 MiB) sets pw_overflow conservative flag and drains cleanly.
                    yield from _send_cmd(dut.wr_cmd, 0x3000, 32, 2, 0x100000, onchip=0)
                    yield from _send_wr_beats(dut.wr_data, bytes([0xCC] * 64), 32)
                    for _ in range(10):
                        if (yield dut.pw_overflow):
                            obs["saw_overflow"] = 1
                            break
                        yield
                    for _ in range(120):
                        if (yield dut.wr_done):
                            break
                        yield
                    yield
                    self.assertEqual(int((yield dut.pw_overflow)), 0)
                    self.assertEqual(int((yield dut.pw_cnt)), 0)

                run_simulation(dut, [tb(), make_controlled_axi_slave(dut.m_axi, mem, rd_delay=1, b_delay=25, events=ev)])
                for i in range(4):
                    self.assertEqual(bytes(mem[0x1000 + i * 0x100 : 0x1000 + i * 0x100 + 32]), bytes([0x10 + i] * 32))
                self.assertEqual(bytes(mem[0x1400 : 0x1420]), bytes([0x55] * 32))
                self.assertEqual(bytes(mem[0x2000 : 0x2020]), bytes([0xBB] * 32))
                self.assertEqual(obs["saw_overflow"], 1)

    def test_04_onchip_scratchpad_raw_interlock(self):
        """ONCHIP write->read interlocks until scratchpad commits and is never stalled by external writes."""
        dut = self._make_dut(onchip_arena_bytes=4096, data_width=256)
        mem = bytearray(0x4000)
        pat_oc = bytes((0x60 + i) & 0xFF for i in range(64))
        pat_ext = bytes((0x90 + i) & 0xFF for i in range(32))
        obs: dict = {}

        def tb():
            # 1. Write to ONCHIP [0x0100, 0x0140) and immediately issue ONCHIP read to same address.
            yield from _send_cmd(dut.wr_cmd, 0x0100, 64, 1, 64, onchip=1)
            yield from _send_wr_beats(dut.wr_data, pat_oc, 32)
            yield from _send_cmd(dut.rd_cmd, 0x0100, 64, 1, 64, onchip=1)
            obs["got_oc1"] = yield from _recv_rd_beats(dut.rd_data, 2, 32)

            # 2. Start slow external write (b_delay=30), then read ONCHIP while external b_pending > 0.
            yield from _send_cmd(dut.wr_cmd, 0x0800, 32, 1, 32, onchip=0)
            yield from _send_wr_beats(dut.wr_data, pat_ext, 32)
            for _ in range(20):
                if (yield dut.b_pending) > 0:
                    break
                yield
            self.assertGreater(int((yield dut.b_pending)), 0)
            yield from _send_cmd(dut.rd_cmd, 0x0100, 64, 1, 64, onchip=1)
            obs["got_oc2"] = yield from _recv_rd_beats(dut.rd_data, 2, 32)
            obs["b_pending_after_oc_rd"] = int((yield dut.b_pending))

            for _ in range(80):
                if (yield dut.wr_done) and (yield dut.rd_idle):
                    break
                yield
            self.assertEqual(int((yield dut.rd_idle)), 1)
            self.assertEqual(int((yield dut.wr_done)), 1)

        run_simulation(dut, [tb(), make_controlled_axi_slave(dut.m_axi, mem, rd_delay=1, b_delay=30)])
        self.assertEqual(obs["got_oc1"], pat_oc)
        self.assertEqual(obs["got_oc2"], pat_oc)
        # ONCHIP read completed while external write was still waiting for BVALID!
        self.assertGreater(obs["b_pending_after_oc_rd"], 0)
        self.assertEqual(bytes(mem[0x0800 : 0x0820]), pat_ext)

    def test_05_reset_abort_and_bresp_err_clear_pending_table(self):
        """soft_reset, abort, and BRESP != 0 cleanly clear pending-write table and recover."""
        for onchip_kb in (0, 4096):
            with self.subTest(onchip_arena_bytes=onchip_kb):
                dut = self._make_dut(onchip_kb, data_width=256)
                mem = bytearray(0x4000)
                # Case C dynamically appends SLVERR (2) right before submitting the faulting write.
                bresp_q: list[int] = []

                def tb():
                    # Case A: soft_reset while write is pending.
                    yield from _send_cmd(dut.wr_cmd, 0x1000, 32, 1, 32, onchip=0)
                    yield from _send_wr_beats(dut.wr_data, bytes([0x11] * 32), 32)
                    for _ in range(15):
                        if (yield dut.pw_cnt) == 1:
                            break
                        yield
                    self.assertEqual(int((yield dut.pw_cnt)), 1)
                    yield dut.soft_reset.eq(1)
                    yield
                    yield dut.soft_reset.eq(0)
                    yield
                    self.assertEqual(int((yield dut.pw_cnt)), 0)
                    for _ in range(80):
                        if not (yield dut.draining) and (yield dut.wr_done):
                            break
                        yield
                    self.assertEqual(int((yield dut.draining)), 0)
                    self.assertEqual(int((yield dut.pw_cnt)), 0)

                    # Case B: abort while write is pending.
                    yield from _send_cmd(dut.wr_cmd, 0x1100, 32, 1, 32, onchip=0)
                    yield from _send_wr_beats(dut.wr_data, bytes([0x22] * 32), 32)
                    for _ in range(15):
                        if (yield dut.pw_cnt) == 1:
                            break
                        yield
                    yield dut.abort.eq(1)
                    yield
                    yield dut.abort.eq(0)
                    yield
                    self.assertEqual(int((yield dut.pw_cnt)), 0)
                    for _ in range(80):
                        if not (yield dut.draining) and (yield dut.wr_done):
                            break
                        yield
                    self.assertEqual(int((yield dut.draining)), 0)

                    # Case C: BRESP = SLVERR (2) raises dma_err and clears pw_cnt!
                    bresp_q.append(2)
                    yield from _send_cmd(dut.wr_cmd, 0x1200, 32, 1, 32, onchip=0)
                    yield from _send_wr_beats(dut.wr_data, bytes([0x33] * 32), 32)
                    for _ in range(80):
                        if (yield dut.dma_err):
                            break
                        yield
                    self.assertEqual(int((yield dut.dma_err)), 1)
                    yield
                    self.assertEqual(int((yield dut.pw_cnt)), 0)

                    # Recover via soft_reset and verify clean write + read works!
                    yield dut.soft_reset.eq(1)
                    yield
                    yield dut.soft_reset.eq(0)
                    for _ in range(50):
                        if not (yield dut.draining) and not (yield dut.dma_err):
                            break
                        yield
                    pat_ok = bytes((0x70 + i) & 0xFF for i in range(32))
                    yield from _send_cmd(dut.wr_cmd, 0x1400, 32, 1, 32, onchip=0)
                    yield from _send_wr_beats(dut.wr_data, pat_ok, 32)
                    yield from _send_cmd(dut.rd_cmd, 0x1400, 32, 1, 32, onchip=0)
                    got = yield from _recv_rd_beats(dut.rd_data, 1, 32)
                    self.assertEqual(got, pat_ok)

                run_simulation(
                    dut,
                    [tb(), make_controlled_axi_slave(dut.m_axi, mem, rd_delay=1, b_delay=15, bresp_queue=bresp_q)],
                )


# --------------------------------------------------------------------------------------------------
# Suite 2: CommandRing Low-Watermark Background Refill & Write-Drain Barriers
# --------------------------------------------------------------------------------------------------

def _pack_desc_with_meta(
    *,
    opcode: int = int(DescOpcode.TILE),
    op_space: int = 0,
    irq_fence: int = 0,
    in_base: int = 0,
    w1: int = 0,
    w2: int = 0,
) -> bytes:
    words = [0] * 16
    words[1] = (w1 if opcode == int(DescOpcode.OP_SET_BASE) else in_base) & 0xFFFFFFFF
    words[2] = w2 & 0xFFFFFFFF
    words[15] = ((opcode & 0xF) << 28) | ((op_space & 0x7) << 25) | ((irq_fence & 1) << 24)
    return struct.pack("<16I", *words)


def make_cmdring_dma_model(
    ring: CommandRing,
    mem: bytearray,
    *,
    rd_latency: int = 4,
    events: dict | None = None,
):
    """Simple streaming DMA responder attached directly to `CommandRing.rd_cmd` / `rd_data`."""
    beat_bytes = ring.dma_bus_width // 8
    ev = events if events is not None else {}
    ev.setdefault("fetches", [])

    @passive
    def dma_gen():
        cyc = 0
        pending = None  # [start_cyc, addr, beats_left]
        yield ring.rd_cmd.ready.eq(1)
        yield ring.rd_data.valid.eq(0)
        yield ring.rd_data.last.eq(0)
        while True:
            yield ring.rd_cmd.ready.eq(1 if pending is None else 0)
            if pending is not None and cyc >= pending[0]:
                addr = pending[1]
                word = int.from_bytes(mem[addr : addr + beat_bytes], "little")
                yield ring.rd_data.valid.eq(1)
                yield ring.rd_data.data.eq(word)
                yield ring.rd_data.last.eq(1 if pending[2] == 1 else 0)
            else:
                yield ring.rd_data.valid.eq(0)
                yield ring.rd_data.last.eq(0)

            yield

            if (yield ring.cmd_abort) or (yield ring.soft_reset):
                pending = None
            elif pending is None and (yield ring.rd_cmd.valid) and (yield ring.rd_cmd.ready):
                base = int((yield ring.rd_cmd.base))
                rbytes = int((yield ring.rd_cmd.row_bytes))
                nbeats = rbytes // beat_bytes
                pending = [cyc + rd_latency, base, nbeats]
                ev["fetches"].append((cyc, base, rbytes))
            elif pending is not None and cyc >= pending[0] and (yield ring.rd_data.valid) and (yield ring.rd_data.ready):
                pending[1] += beat_bytes
                pending[2] -= 1
                if pending[2] == 0:
                    pending = None
            cyc += 1

    return dma_gen()


class TestPhase2CommandRingRefillAndBarriers(unittest.TestCase):
    def _run_64_desc_stream(self, enable_bg_rd_idle: bool):
        ring_base = 0x1000
        ring_order = 6  # 64 descriptors
        n_descs = 64
        mem = bytearray(0x4000)
        for i in range(n_descs):
            mem[ring_base + i * 64 : ring_base + (i + 1) * 64] = _pack_desc_with_meta(
                opcode=int(DescOpcode.TILE),
                in_base=0x10000 + i * 64,
            )

        dut = CommandRing(dma_bus_width=256, ring_depth=32, phys_addr_width=32)
        ev: dict = {}
        obs = {
            "dispatched": [],
            "dispatch_cycles": [],
            "bg_fetch_overlap_cycles": 0,
            "total_cycles": 0,
            "batch_stall_cycles": 0,
        }

        def tb():
            yield dut.ring_base.eq(ring_base)
            yield dut.ring_order.eq(ring_order)
            yield dut.wr_done.eq(1)
            yield dut.wptr.eq(n_descs)

            tile_rem = 0
            cyc = 0
            started = False
            while cyc < 4000:
                if tile_rem > 0:
                    yield dut.engine_busy.eq(1)
                    # First 6 cycles simulate DMA reading (`engine_rd_idle=0`),
                    # remaining 22 cycles simulate compute tail (`engine_rd_idle=1`).
                    rd_idle_now = 1 if (enable_bg_rd_idle and tile_rem <= 22) else 0
                    yield dut.engine_rd_idle.eq(rd_idle_now)
                else:
                    yield dut.engine_busy.eq(0)
                    yield dut.engine_rd_idle.eq(0)
                yield dut.engine_stall.eq(0)

                yield

                fetching = int((yield dut.fetching))
                ebusy = int((yield dut.engine_busy))
                erd_idle = int((yield dut.engine_rd_idle))
                tstart = int((yield dut.tile_start))

                # Strict mutual exclusion invariant:
                # 1. `tile_start` MUST NEVER assert while `fetching == 1`.
                self.assertFalse(tstart and fetching, f"tile_start overlapped fetching at cyc={cyc}")
                # 2. `fetching` MUST NEVER overlap an engine read phase (`ebusy=1, erd_idle=0`).
                if fetching and ebusy:
                    self.assertEqual(erd_idle, 1, f"fetching overlapped engine read phase at cyc={cyc}")
                    obs["bg_fetch_overlap_cycles"] += 1

                if tile_rem > 0:
                    tile_rem -= 1
                if tstart:
                    started = True
                    obs["dispatched"].append(int((yield dut.active_words[1])))
                    obs["dispatch_cycles"].append(cyc)
                    tile_rem = 28

                if started and (yield dut.idle) and not (yield dut.busy):
                    obs["total_cycles"] = cyc
                    obs["batch_stall_cycles"] = int((yield dut.batch_stall_cycles))
                    self.assertEqual(int((yield dut.err)), 0)
                    self.assertEqual(int((yield dut.rptr)), n_descs)
                    return
                cyc += 1
            raise AssertionError("64-descriptor stream did not finish within timeout")

        run_simulation(dut, [tb(), make_cmdring_dma_model(dut, mem, rd_latency=8, events=ev)])
        return obs, ev

    def test_01_low_watermark_bg_refill_64_descs_eliminates_boundary_stall(self):
        """64-desc stream with ring_depth=32 overlaps background refill at desc_level<=16 with zero boundary stall."""
        obs_bg, ev_bg = self._run_64_desc_stream(enable_bg_rd_idle=True)
        obs_fg, ev_fg = self._run_64_desc_stream(enable_bg_rd_idle=False)

        expected = [0x10000 + i * 64 for i in range(64)]
        self.assertEqual(obs_bg["dispatched"], expected)
        self.assertEqual(obs_fg["dispatched"], expected)

        # Background refill MUST overlap compute and eliminate the 32-descriptor boundary fetch stall!
        self.assertGreater(obs_bg["bg_fetch_overlap_cycles"], 20)
        self.assertEqual(obs_fg["bg_fetch_overlap_cycles"], 0)
        # Check boundary gap between tile 31 and tile 32:
        # Each tile is 28 cycles + 2-cycle inter-tile gap = 30 cycles; foreground refill adds ~72+ cycles!
        gap_bg_32 = obs_bg["dispatch_cycles"][32] - obs_bg["dispatch_cycles"][31]
        gap_fg_32 = obs_fg["dispatch_cycles"][32] - obs_fg["dispatch_cycles"][31]
        self.assertLessEqual(gap_bg_32, 32, f"Expected zero boundary stall at desc 32, got gap={gap_bg_32}")
        self.assertGreater(gap_fg_32, gap_bg_32 + 40)
        # Background refill MUST NOT inflate batch_stall_cycles when engine_stall=0!
        self.assertEqual(obs_bg["batch_stall_cycles"], 0)
        self.assertLess(obs_bg["total_cycles"], obs_fg["total_cycles"])
        # Verify more than 1 fetch occurred in background mode (initial 32 + bg refills).
        self.assertGreaterEqual(len(ev_bg["fetches"]), 2)

    def test_02_bg_refill_circular_ring_wraparound(self):
        """Background refill wraps cleanly across circular ring tail (ring_order=5, starting at slot 24)."""
        ring_base = 0x1000
        ring_order = 5  # ring_size = 32
        ring_size = 32
        mem = bytearray(0x4000)

        # Pre-fill first 24 descriptors (slots 0..23).
        for i in range(24):
            slot = i % ring_size
            mem[ring_base + slot * 64 : ring_base + (slot + 1) * 64] = _pack_desc_with_meta(
                opcode=int(DescOpcode.TILE), in_base=0x20000 + i * 64
            )

        dut = CommandRing(dma_bus_width=256, ring_depth=16, phys_addr_width=32)
        ev: dict = {}
        dispatched: list[int] = []
        bg_overlaps = [0]

        def tb():
            yield dut.ring_base.eq(ring_base)
            yield dut.ring_order.eq(ring_order)
            yield dut.wr_done.eq(1)
            yield dut.wptr.eq(24)

            # Phase 1: Drain 24 descriptors so rptr=24, fptr=24.
            tile_rem = 0
            for _ in range(1500):
                yield dut.engine_busy.eq(1 if tile_rem > 0 else 0)
                yield dut.engine_rd_idle.eq(1 if (0 < tile_rem <= 12) else 0)
                yield
                if tile_rem > 0:
                    tile_rem -= 1
                if (yield dut.tile_start):
                    dispatched.append(int((yield dut.active_words[1])))
                    tile_rem = 16
                if len(dispatched) == 24 and (yield dut.idle):
                    break
            self.assertEqual(int((yield dut.rptr)), 24)

            # Phase 2: Write 32 more descriptors into circular slots 24..31 then 0..23 (wptr=56).
            for seq in range(24, 56):
                slot = seq % ring_size
                mem[ring_base + slot * 64 : ring_base + (slot + 1) * 64] = _pack_desc_with_meta(
                    opcode=int(DescOpcode.TILE), in_base=0x20000 + seq * 64
                )
            yield dut.wptr.eq(56)

            for _ in range(2500):
                yield dut.engine_busy.eq(1 if tile_rem > 0 else 0)
                yield dut.engine_rd_idle.eq(1 if (0 < tile_rem <= 20) else 0)
                yield
                if (yield dut.fetching) and (yield dut.engine_busy):
                    bg_overlaps[0] += 1
                self.assertFalse((yield dut.tile_start) and (yield dut.fetching))
                if tile_rem > 0:
                    tile_rem -= 1
                if (yield dut.tile_start):
                    dispatched.append(int((yield dut.active_words[1])))
                    tile_rem = 24
                if len(dispatched) == 56 and (yield dut.idle):
                    break
            self.assertEqual(int((yield dut.rptr)), 56)
            self.assertEqual(int((yield dut.err)), 0)

        run_simulation(dut, [tb(), make_cmdring_dma_model(dut, mem, rd_latency=4, events=ev)])
        self.assertEqual(dispatched, [0x20000 + i * 64 for i in range(56)])
        self.assertGreater(bg_overlaps[0], 0)
        # Confirm wrapped fetch from ring_base + 0 occurred in Phase 2!
        wrapped_bases = [b for _, b, _ in ev["fetches"] if b == ring_base]
        self.assertGreaterEqual(len(wrapped_bases), 2)

    def test_03_dispatch_waits_cleanly_when_short_tile_ends_during_bg_fetch(self):
        """When a short tile finishes while a slow background refill is in flight, DISPATCH waits for ~fetching."""
        ring_base = 0x1000
        n_descs = 32
        mem = bytearray(0x4000)
        for i in range(n_descs):
            mem[ring_base + i * 64 : ring_base + (i + 1) * 64] = _pack_desc_with_meta(
                opcode=int(DescOpcode.TILE), in_base=0x30000 + i * 64
            )

        dut = CommandRing(dma_bus_width=256, ring_depth=16, phys_addr_width=32)
        dispatched: list[int] = []
        saw_dispatch_wait = [0]

        def tb():
            yield dut.ring_base.eq(ring_base)
            yield dut.ring_order.eq(5)
            yield dut.wr_done.eq(1)
            yield dut.wptr.eq(n_descs)

            tile_rem = 0
            for _ in range(3000):
                yield dut.engine_busy.eq(1 if tile_rem > 0 else 0)
                # Very short tile (6 cycles) with immediate engine_rd_idle=1 while rd_latency=18!
                yield dut.engine_rd_idle.eq(1 if (0 < tile_rem <= 5) else 0)
                yield
                fetching = int((yield dut.fetching))
                ebusy = int((yield dut.engine_busy))
                tstart = int((yield dut.tile_start))
                self.assertFalse(tstart and fetching, "tile_start asserted while fetching == 1")
                if fetching and not ebusy and len(dispatched) > 0:
                    saw_dispatch_wait[0] += 1
                if tile_rem > 0:
                    tile_rem -= 1
                if tstart:
                    dispatched.append(int((yield dut.active_words[1])))
                    tile_rem = 6
                if len(dispatched) == n_descs and (yield dut.idle):
                    break
            self.assertEqual(int((yield dut.err)), 0)
            self.assertEqual(int((yield dut.rptr)), n_descs)

        run_simulation(dut, [tb(), make_cmdring_dma_model(dut, mem, rd_latency=18)])
        self.assertEqual(dispatched, [0x30000 + i * 64 for i in range(n_descs)])
        self.assertGreater(saw_dispatch_wait[0], 0)

    def test_04_write_drain_barriers_nop_fence_set_base_and_stream_end(self):
        """OP_NOP_FENCE (irq=0 & 1), OP_SET_BASE, and stream-end all wait for wr_done==1 (+ stream-end wakeup)."""
        ring_base = 0x1000
        mem = bytearray(0x4000)

        # Descriptor stream:
        # 0: OP_NOP_FENCE (irq_fence=0) -> MUST wait for wr_done=1 without incrementing completed_seq
        # 1: OP_NOP_FENCE (irq_fence=1) -> MUST wait for wr_done=1 AND increment completed_seq + fence_done_pulse
        # 2: OP_SET_BASE  (space=1, lo=0xAAAA0000, hi=0x1, irq_fence=0) -> MUST wait for wr_done=1 BEFORE op_set_base_we
        # 3: TILE         (irq_fence=0) -> stream end MUST hold busy=1/idle=0 until wr_done=1 (then test wakeup with desc 4!)
        descs = [
            _pack_desc_with_meta(opcode=int(DescOpcode.OP_NOP_FENCE), irq_fence=0),
            _pack_desc_with_meta(opcode=int(DescOpcode.OP_NOP_FENCE), irq_fence=1),
            _pack_desc_with_meta(opcode=int(DescOpcode.OP_SET_BASE), op_space=1, w1=0xAAAA0000, w2=0x1, irq_fence=0),
            _pack_desc_with_meta(opcode=int(DescOpcode.TILE), in_base=0x50000, irq_fence=0),
            _pack_desc_with_meta(opcode=int(DescOpcode.TILE), in_base=0x60000, irq_fence=0),
        ]
        for i, d in enumerate(descs):
            mem[ring_base + i * 64 : ring_base + (i + 1) * 64] = d

        dut = CommandRing(dma_bus_width=256, ring_depth=16, phys_addr_width=32)
        obs = {
            "set_base_we_when_wr_undone": 0,
            "set_base_we_seen": 0,
            "fence_pulses": 0,
            "dispatched_tiles": [],
        }

        def tb():
            yield dut.ring_base.eq(ring_base)
            yield dut.ring_order.eq(5)
            yield dut.wr_done.eq(0)
            yield dut.wptr.eq(4)

            # Wait until desc 0 (OP_NOP_FENCE, irq=0) reaches barrier and holds with wr_done=0.
            for _ in range(40):
                yield
                if (yield dut.op_set_base_we):
                    obs["set_base_we_when_wr_undone"] += 1
            self.assertEqual(int((yield dut.rptr)), 0, "OP_NOP_FENCE(irq=0) retired while wr_done=0!")
            self.assertEqual(int((yield dut.completed_seq)), 0)

            # Release wr_done for 1 cycle -> desc 0 retires, desc 1 (OP_NOP_FENCE, irq=1) blocks on wr_done=0!
            yield dut.wr_done.eq(1)
            yield
            yield dut.wr_done.eq(0)
            for _ in range(15):
                yield
                if (yield dut.fence_done_pulse):
                    obs["fence_pulses"] += 1
            self.assertEqual(int((yield dut.rptr)), 1, "Expected desc 0 retired and desc 1 held on wr_done=0")
            self.assertEqual(int((yield dut.completed_seq)), 0)

            # Release wr_done for 1 cycle -> desc 1 retires with fence_done_pulse & completed_seq=1,
            # then desc 2 (OP_SET_BASE) MUST hold without pulsing op_set_base_we while wr_done=0!
            yield dut.wr_done.eq(1)
            yield
            if (yield dut.fence_done_pulse):
                obs["fence_pulses"] += 1
            yield dut.wr_done.eq(0)
            for _ in range(15):
                yield
                if (yield dut.fence_done_pulse):
                    obs["fence_pulses"] += 1
                if (yield dut.op_set_base_we):
                    obs["set_base_we_when_wr_undone"] += 1
            self.assertEqual(int((yield dut.rptr)), 2)
            self.assertEqual(int((yield dut.completed_seq)), 1)
            self.assertEqual(obs["set_base_we_when_wr_undone"], 0, "OP_SET_BASE mutated BASE_REG while wr_done=0!")

            # Release wr_done -> desc 2 asserts op_set_base_we and retires, then desc 3 (TILE) launches!
            yield dut.wr_done.eq(1)
            for _ in range(20):
                yield
                if (yield dut.op_set_base_we):
                    obs["set_base_we_seen"] += 1
                    self.assertEqual(int((yield dut.op_set_base_space)), 1)
                    self.assertEqual(int((yield dut.op_set_base_lo)), 0xAAAA0000)
                    self.assertEqual(int((yield dut.op_set_base_hi)), 0x1)
                if (yield dut.tile_start):
                    obs["dispatched_tiles"].append(int((yield dut.active_words[1])))
                    # Simulate tile running and retiring with wr_done=0 (decoupled writeback in flight!).
                    yield dut.engine_busy.eq(1)
                    yield dut.wr_done.eq(0)
                    for _ in range(4):
                        yield
                    yield dut.engine_busy.eq(0)
                    break

            # Now desc 3 retires into WAIT_STREAM_DRAIN while wr_done=0 -> MUST hold busy=1, idle=0!
            for _ in range(15):
                yield
            self.assertEqual(int((yield dut.rptr)), 4)
            self.assertEqual(int((yield dut.busy)), 1, "CommandRing dropped busy before stream-end wr_done=1!")
            self.assertEqual(int((yield dut.idle)), 0, "CommandRing went idle before stream-end wr_done=1!")

            # Stream-end wakeup: push desc 4 via wptr=5 WHILE still in WAIT_STREAM_DRAIN (wr_done=0)!
            yield dut.wptr.eq(5)
            for _ in range(60):
                yield
                if (yield dut.tile_start):
                    obs["dispatched_tiles"].append(int((yield dut.active_words[1])))
                    yield dut.engine_busy.eq(1)
                    for _ in range(4):
                        yield
                    yield dut.engine_busy.eq(0)
                    break
            self.assertEqual(obs["dispatched_tiles"], [0x50000, 0x60000])

            # Still wr_done=0 -> must hold busy=1, idle=0 in WAIT_STREAM_DRAIN!
            for _ in range(10):
                yield
            self.assertEqual(int((yield dut.rptr)), 5)
            self.assertEqual(int((yield dut.busy)), 1)
            self.assertEqual(int((yield dut.idle)), 0)

            # Finally assert wr_done=1 -> stream finishes cleanly!
            yield dut.wr_done.eq(1)
            for _ in range(10):
                yield
                if (yield dut.idle) and not (yield dut.busy):
                    break
            self.assertEqual(int((yield dut.idle)), 1)
            self.assertEqual(int((yield dut.busy)), 0)
            self.assertEqual(int((yield dut.err)), 0)

        run_simulation(dut, [tb(), make_cmdring_dma_model(dut, mem, rd_latency=2)])
        self.assertEqual(obs["set_base_we_when_wr_undone"], 0)
        self.assertEqual(obs["set_base_we_seen"], 1)
        self.assertEqual(obs["fence_pulses"], 1)

    def test_05_bg_fetch_error_and_abort_handling(self):
        """dma_err_in, ring_overflow, base_misaligned, and cmd_abort during background refill halt/recover cleanly."""
        ring_base = 0x1000
        mem = bytearray(0x4000)
        for i in range(32):
            mem[ring_base + i * 64 : ring_base + (i + 1) * 64] = _pack_desc_with_meta(
                opcode=int(DescOpcode.TILE), in_base=0x70000 + i * 64
            )

        def _drive_until_bg_fetch(dut, inject_fn):
            tile_rem = 0
            dispatched = 0
            injected = False
            for _ in range(1000):
                yield dut.engine_busy.eq(1 if tile_rem > 0 else 0)
                yield dut.engine_rd_idle.eq(1 if (0 < tile_rem <= 18) else 0)
                yield
                if tile_rem > 0:
                    tile_rem -= 1
                if (yield dut.tile_start):
                    dispatched += 1
                    tile_rem = 22
                # Once we've consumed > half of ring_depth=8 (e.g., 5 tiles), trigger inject_fn.
                if not injected and (yield dut.fetching) and dispatched >= 4:
                    yield from inject_fn(dut)
                    injected = True
                    return
            raise AssertionError("Background fetch never triggered for fault injection")

        # Case A: dma_err_in during active background fetch.
        dut_a = CommandRing(dma_bus_width=256, ring_depth=8, phys_addr_width=32)

        def tb_a():
            yield dut_a.ring_base.eq(ring_base)
            yield dut_a.ring_order.eq(5)
            yield dut_a.wr_done.eq(1)
            yield dut_a.wptr.eq(24)

            def inj(d):
                yield d.dma_err_in.eq(1)
                yield
                yield d.dma_err_in.eq(0)

            yield from _drive_until_bg_fetch(dut_a, inj)
            yield
            yield dut_a.engine_busy.eq(0)
            yield
            self.assertEqual(int((yield dut_a.err)), 1)
            self.assertEqual(int((yield dut_a.err_dma)), 1)
            self.assertEqual(int((yield dut_a.fetching)), 0)
            self.assertEqual(int((yield dut_a.busy)), 0)

        run_simulation(dut_a, [tb_a(), make_cmdring_dma_model(dut_a, mem, rd_latency=10)])

        # Case B: ring_overflow mid-stream before/during background fetch.
        dut_b = CommandRing(dma_bus_width=256, ring_depth=8, phys_addr_width=32)

        def tb_b():
            yield dut_b.ring_base.eq(ring_base)
            yield dut_b.ring_order.eq(5)  # ring_size = 32
            yield dut_b.wr_done.eq(1)
            yield dut_b.wptr.eq(24)

            def inj(d):
                # Overflow ring: wptr - rptr > 32.
                yield d.wptr.eq(100)

            yield from _drive_until_bg_fetch(dut_b, inj)
            for _ in range(80):
                yield dut_b.engine_busy.eq(0)
                yield
                if (yield dut_b.err):
                    break
            self.assertEqual(int((yield dut_b.err)), 1)
            self.assertEqual(int((yield dut_b.err_cfg)), 1)
            self.assertEqual(int((yield dut_b.fetching)), 0)
            self.assertEqual(int((yield dut_b.busy)), 0)

        run_simulation(dut_b, [tb_b(), make_cmdring_dma_model(dut_b, mem, rd_latency=4)])

        # Case C: base_misaligned before background refill triggers.
        dut_c = CommandRing(dma_bus_width=256, ring_depth=8, phys_addr_width=32)

        def tb_c():
            yield dut_c.ring_base.eq(ring_base)
            yield dut_c.ring_order.eq(5)
            yield dut_c.wr_done.eq(1)
            yield dut_c.wptr.eq(24)

            tile_rem = 0
            dispatched = 0
            corrupted = False
            for _ in range(600):
                yield dut_c.engine_busy.eq(1 if tile_rem > 0 else 0)
                yield dut_c.engine_rd_idle.eq(1 if (0 < tile_rem <= 18) else 0)
                yield
                if tile_rem > 0:
                    tile_rem -= 1
                if (yield dut_c.tile_start):
                    dispatched += 1
                    tile_rem = 22
                    if dispatched == 4 and not corrupted:
                        # Corrupt alignment right before low-watermark background refill triggers!
                        yield dut_c.ring_base.eq(ring_base + 4)
                        corrupted = True
                if (yield dut_c.err):
                    break
            self.assertEqual(int((yield dut_c.err)), 1)
            self.assertEqual(int((yield dut_c.err_dma)), 1)
            self.assertEqual(int((yield dut_c.fetching)), 0)

        run_simulation(dut_c, [tb_c(), make_cmdring_dma_model(dut_c, mem, rd_latency=4)])

        # Case D: cmd_abort during active background fetch -> clean reset & post-abort execution.
        dut_d = CommandRing(dma_bus_width=256, ring_depth=8, phys_addr_width=32)

        def tb_d():
            yield dut_d.ring_base.eq(ring_base)
            yield dut_d.ring_order.eq(5)
            yield dut_d.wr_done.eq(1)
            yield dut_d.wptr.eq(24)

            def inj(d):
                yield d.cmd_abort.eq(1)
                yield d.wptr.eq(0)
                yield d.engine_busy.eq(0)
                yield d.engine_rd_idle.eq(0)
                yield
                yield d.cmd_abort.eq(0)

            yield from _drive_until_bg_fetch(dut_d, inj)
            yield
            self.assertEqual(int((yield dut_d.fetching)), 0)
            self.assertEqual(int((yield dut_d.busy)), 0)
            self.assertEqual(int((yield dut_d.err)), 0)
            self.assertEqual(int((yield dut_d.rptr)), 0)

            # Submit 2 fresh descriptors after abort and verify clean completion.
            yield dut_d.wptr.eq(2)
            done_tiles = 0
            for _ in range(200):
                yield
                if (yield dut_d.tile_start):
                    done_tiles += 1
                    yield dut_d.engine_busy.eq(1)
                    yield
                    yield
                    yield dut_d.engine_busy.eq(0)
                if done_tiles == 2 and (yield dut_d.idle):
                    break
            self.assertEqual(done_tiles, 2)
            self.assertEqual(int((yield dut_d.rptr)), 2)
            self.assertEqual(int((yield dut_d.err)), 0)

        run_simulation(dut_d, [tb_d(), make_cmdring_dma_model(dut_d, mem, rd_latency=10)])


if __name__ == "__main__":
    unittest.main()
