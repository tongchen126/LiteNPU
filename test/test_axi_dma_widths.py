#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Focused AXI4 TensorDMA width (including 256-bit) and `add_litenpu` address-width tests."""

import unittest

from migen import *

from litex.build.generic_platform import GenericPlatform
from litex.soc.integration.soc_core import SoCMini
from litex.soc.interconnect.axi.axi_full import AXIInterface

from litenpu.frontend import TensorDMAAXI
from litenpu.soc import add_litenpu


# Small AXI4 Memory Model --------------------------------------------------------------------------

class _AXI4MemoryModel:
    """Minimal AXI4 slave memory model with protocol logging, latencies, and stall hooks.

    Drives `ar.ready`/`aw.ready`/`w.ready` and `r.*`/`b.*`; supports multiple outstanding ARs
    (served in order, all ID=0), AW/W serialization checking, byte-strobe writes, optional read/B
    holding for drain tests, and RRESP/BRESP injection.
    """
    def __init__(
        self,
        axi,
        data_width=None,
        mem=None,
        mem_size=0x4000,
        read_latency=0,
        b_latency=0,
        wrap_mask=None,
        r_resp_fn=None,
        b_resp_fn=None,
        hold_r=False,
        hold_b=False,
        w_ready_enable=True,
    ):
        self.axi = axi
        self.data_width = int(axi.data_width if data_width is None else data_width)
        self.bytes_per_beat = self.data_width // 8
        self.beat_shift = self.bytes_per_beat.bit_length() - 1
        self.mem = mem if mem is not None else bytearray(mem_size)
        self.wrap_mask = wrap_mask
        self.read_latency = int(read_latency)
        self.b_latency = int(b_latency)
        self.r_resp_fn = r_resp_fn
        self.b_resp_fn = b_resp_fn
        self.hold_r = bool(hold_r)
        self.hold_b = bool(hold_b)
        self.w_ready_enable = bool(w_ready_enable)

        self.ar_log = []
        self.aw_log = []
        self.w_beats = []
        self.r_beats = []
        self.b_log = []
        self.errors = []
        self.max_ar_outstanding = 0
        self.cycle = 0

    def _resp(self, fn, *args):
        if fn is None:
            return 0
        return int(fn(*args)) if callable(fn) else int(fn)

    def _mem_off(self, addr):
        return (addr & self.wrap_mask) if self.wrap_mask is not None else addr

    def _read_word(self, addr):
        off = self._mem_off(addr)
        val = 0
        for i in range(self.bytes_per_beat):
            o = self._mem_off(off + i) if self.wrap_mask is not None else off + i
            b = self.mem[o] if (self.mem is not None and 0 <= o < len(self.mem)) else 0
            val |= int(b) << (8 * i)
        return val

    def _write_word(self, addr, data, strb):
        off = self._mem_off(addr)
        if self.mem is None:
            return
        for i in range(self.bytes_per_beat):
            if (strb >> i) & 1:
                o = self._mem_off(off + i) if self.wrap_mask is not None else off + i
                if 0 <= o < len(self.mem):
                    self.mem[o] = (data >> (8 * i)) & 0xFF

    def _check_ax(self, kind, tx):
        if tx["size"] != self.beat_shift:
            self.errors.append(f"{kind} size {tx['size']} != {self.beat_shift}")
        if tx["burst"] != 1:
            self.errors.append(f"{kind} burst {tx['burst']} != INCR (1)")
        if tx["id"] != 0:
            self.errors.append(f"{kind} id {tx['id']} != 0")
        if (tx["addr"] % self.bytes_per_beat) != 0:
            self.errors.append(f"{kind} addr 0x{tx['addr']:x} not beat-aligned")
        burst_bytes = tx["beats"] * self.bytes_per_beat
        if (tx["addr"] & 0xFFF) + burst_bytes > 0x1000:
            self.errors.append(
                f"{kind} addr 0x{tx['addr']:x} len {tx['len']} crosses 4 KiB boundary"
            )
        if tx["beats"] > 256:
            self.errors.append(f"{kind} beats {tx['beats']} > 256")
        if tx["addr"] >= (1 << self.axi.address_width):
            self.errors.append(f"{kind} addr 0x{tx['addr']:x} exceeds AXI address width")

    def _run(self):
        axi = self.axi
        bpb = self.bytes_per_beat
        arq = []
        awq = []
        bq = []
        cycle = 0
        while True:
            ar_ready = 1 if len(arq) < 16 else 0
            aw_ready = 1 if len(awq) < 16 else 0
            w_ready = 1 if self.w_ready_enable else 0

            r_valid = 0
            r_data = 0
            r_resp = 0
            r_last = 0
            if (not self.hold_r) and arq:
                tx = arq[0]
                if cycle >= tx["release_cycle"] and tx["beat_idx"] < tx["beats"]:
                    r_valid = 1
                    r_data = self._read_word(tx["addr"] + tx["beat_idx"] * bpb)
                    r_resp = self._resp(self.r_resp_fn, tx, tx["beat_idx"])
                    r_last = 1 if (tx["beat_idx"] == tx["beats"] - 1) else 0

            b_valid = 0
            b_resp = 0
            if (not self.hold_b) and bq:
                btx = bq[0]
                if cycle >= btx["release_cycle"]:
                    b_valid = 1
                    b_resp = btx["resp"]

            # Drive this cycle's slave outputs.
            yield axi.ar.ready.eq(ar_ready)
            yield axi.aw.ready.eq(aw_ready)
            yield axi.w.ready.eq(w_ready)
            yield axi.r.valid.eq(r_valid)
            yield axi.r.data.eq(r_data)
            yield axi.r.resp.eq(r_resp)
            yield axi.r.last.eq(r_last)
            yield axi.r.id.eq(0)
            yield axi.b.valid.eq(b_valid)
            yield axi.b.resp.eq(b_resp)
            yield axi.b.id.eq(0)
            yield axi.b.last.eq(0)

            yield  # advance one clock cycle

            # Sample handshakes that used the outputs driven above.
            r_ready = (yield axi.r.ready)
            b_ready = (yield axi.b.ready)
            ar_valid = (yield axi.ar.valid)
            aw_valid = (yield axi.aw.valid)
            w_valid = (yield axi.w.valid)

            # Read response beat handshake.
            if r_valid and r_ready:
                tx = arq[0]
                self.r_beats.append({
                    "cycle":     cycle,
                    "tx":        tx["index"],
                    "addr":      tx["addr"] + tx["beat_idx"] * bpb,
                    "resp":      r_resp,
                    "last":      r_last,
                })
                tx["beat_idx"] += 1
                if tx["beat_idx"] == tx["beats"]:
                    arq.pop(0)

            # Write response handshake.
            if b_valid and b_ready:
                btx = bq.pop(0)
                self.b_log.append({"cycle": cycle, "resp": b_resp, "id": 0})

            # Write data beat handshake.
            if w_valid and w_ready:
                if not awq:
                    self.errors.append("W beat received without a pending AW transaction")
                else:
                    tx = awq[0]
                    beat_idx = tx["beat_idx"]
                    expected_addr = tx["addr"] + beat_idx * bpb
                    data = (yield axi.w.data)
                    strb = (yield axi.w.strb)
                    last = (yield axi.w.last)
                    is_last = (beat_idx == tx["beats"] - 1)
                    if bool(last) != is_last:
                        self.errors.append(
                            f"W last={last} mismatch at beat {beat_idx}/{tx['beats']}"
                        )
                    self._write_word(expected_addr, data, strb)
                    self.w_beats.append({
                        "cycle": cycle,
                        "tx":    tx["index"],
                        "beat":  beat_idx,
                        "addr":  expected_addr,
                        "data":  data,
                        "strb":  strb,
                        "last":  last,
                    })
                    tx["beat_idx"] += 1
                    if is_last:
                        awq.pop(0)
                        bq.append({
                            "resp":          self._resp(self.b_resp_fn, tx),
                            "release_cycle": cycle + self.b_latency,
                            "id":            tx["id"],
                            "tx":            tx["index"],
                        })

            # Read address handshake.
            if ar_valid and ar_ready:
                beats = int((yield axi.ar.len)) + 1
                tx = {
                    "index":         len(self.ar_log),
                    "cycle":         cycle,
                    "addr":          int((yield axi.ar.addr)),
                    "len":           int((yield axi.ar.len)),
                    "beats":         beats,
                    "size":          int((yield axi.ar.size)),
                    "burst":         int((yield axi.ar.burst)),
                    "id":            int((yield axi.ar.id)),
                    "beat_idx":      0,
                    "release_cycle": cycle + self.read_latency,
                }
                self._check_ax("AR", tx)
                self.ar_log.append(tx)
                arq.append(tx)
                self.max_ar_outstanding = max(self.max_ar_outstanding, len(arq))

            # Write address handshake.
            if aw_valid and aw_ready:
                if awq:
                    self.errors.append("AW accepted while previous W burst is still pending")
                beats = int((yield axi.aw.len)) + 1
                tx = {
                    "index":    len(self.aw_log),
                    "cycle":    cycle,
                    "addr":     int((yield axi.aw.addr)),
                    "len":      int((yield axi.aw.len)),
                    "beats":    beats,
                    "size":     int((yield axi.aw.size)),
                    "burst":    int((yield axi.aw.burst)),
                    "id":       int((yield axi.aw.id)),
                    "beat_idx": 0,
                }
                self._check_ax("AW", tx)
                self.aw_log.append(tx)
                awq.append(tx)

            cycle += 1
            self.cycle = cycle

    def generator(self):
        @passive
        def gen():
            yield from self._run()
        return gen()


# Stream Helpers -----------------------------------------------------------------------------------

def _send_rd_cmd(dut, base, row_bytes, num_rows=1, row_stride=None, max_cycles=400):
    if row_stride is None:
        row_stride = row_bytes
    yield dut.rd_cmd.base.eq(base)
    yield dut.rd_cmd.row_bytes.eq(row_bytes)
    yield dut.rd_cmd.num_rows.eq(num_rows)
    yield dut.rd_cmd.row_stride.eq(row_stride)
    yield dut.rd_cmd.onchip.eq(0)
    yield dut.rd_cmd.valid.eq(1)
    for _ in range(max_cycles):
        yield
        if (yield dut.rd_cmd.ready):
            break
    else:
        raise AssertionError("rd_cmd handshake timeout")
    yield dut.rd_cmd.valid.eq(0)


def _send_wr_cmd(dut, base, row_bytes, num_rows=1, row_stride=None, max_cycles=400):
    if row_stride is None:
        row_stride = row_bytes
    yield dut.wr_cmd.base.eq(base)
    yield dut.wr_cmd.row_bytes.eq(row_bytes)
    yield dut.wr_cmd.num_rows.eq(num_rows)
    yield dut.wr_cmd.row_stride.eq(row_stride)
    yield dut.wr_cmd.onchip.eq(0)
    yield dut.wr_cmd.valid.eq(1)
    for _ in range(max_cycles):
        yield
        if (yield dut.wr_cmd.ready):
            break
    else:
        raise AssertionError("wr_cmd handshake timeout")
    yield dut.wr_cmd.valid.eq(0)


def _send_wr_words(dut, words, max_wait=600):
    n = len(words)
    for idx, word in enumerate(words):
        yield dut.wr_data.data.eq(word)
        yield dut.wr_data.first.eq(1 if idx == 0 else 0)
        yield dut.wr_data.last.eq(1 if idx == n - 1 else 0)
        yield dut.wr_data.valid.eq(1)
        for _ in range(max_wait):
            yield
            if (yield dut.wr_data.ready):
                break
        else:
            raise AssertionError(f"wr_data beat {idx} handshake timeout")
    yield dut.wr_data.valid.eq(0)


def _collect_rd_words(dut, count, max_cycles=4000):
    beats = []
    yield dut.rd_data.ready.eq(1)
    for _ in range(max_cycles):
        yield
        if (yield dut.rd_data.valid):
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


def _word_from_pattern(seed, index, nbytes):
    return int.from_bytes(
        bytes(((index * 37 + j * 11 + seed) & 0xFF) for j in range(nbytes)), "little"
    )


# Tests --------------------------------------------------------------------------------------------

class _SimPlatform(GenericPlatform):
    def __init__(self):
        GenericPlatform.__init__(self, "sim", [], [])


class TestAXIDMAWidths(unittest.TestCase):
    def test_width_validation_and_construction(self):
        for dw in (32, 64, 128, 256):
            dut = TensorDMAAXI(data_width=dw, phys_addr_width=48)
            self.assertEqual(dut.data_width, dw)
            self.assertEqual(dut.phys_addr_width, 48)
            self.assertEqual(dut.m_axi.data_width, dw)
            self.assertEqual(dut.m_axi.address_width, 48)

        for bad_dw in (8, 16, 512):
            with self.subTest(bad_dw=bad_dw):
                with self.assertRaisesRegex(ValueError, r"must be 32, 64, 128, or 256"):
                    TensorDMAAXI(data_width=bad_dw)

        axi512 = AXIInterface(data_width=512, address_width=48, addressing="byte", version="axi4")
        with self.assertRaisesRegex(ValueError, r"m_axi\.data_width .*32, 64, 128, or 256"):
            TensorDMAAXI(m_axi=axi512)

        axi3 = AXIInterface(data_width=256, address_width=48, addressing="byte", version="axi3")
        with self.assertRaisesRegex(ValueError, r"requires AXI4"):
            TensorDMAAXI(m_axi=axi3)

    def test_256bit_read_4k_split_multi_outstanding_and_data(self):
        mem = bytearray(0x4000)
        for i in range(len(mem)):
            mem[i] = (i * 37 + 11) & 0xFF
        dut = TensorDMAAXI(data_width=256, phys_addr_width=48, fifo_depth=32)
        model = _AXI4MemoryModel(dut.m_axi, data_width=256, mem=mem, read_latency=12)

        base = 0x1000
        row_bytes = 0x1000 + 64  # 130 beats: 128-beat burst at 0x1000 + 2-beat burst at 0x2000.
        expected = bytes(mem[base : base + row_bytes])

        def tb():
            yield from _send_rd_cmd(dut, base, row_bytes, num_rows=1, row_stride=row_bytes)
            beats = yield from _collect_rd_words(dut, 130)
            got = b"".join(w.to_bytes(32, "little") for w, _, _ in beats)
            self.assertEqual(got, expected)
            self.assertEqual(beats[0][1], 1)
            self.assertEqual(beats[0][2], 0)
            self.assertEqual(beats[-1][2], 1)
            self.assertTrue(all(last == 0 for _, _, last in beats[:-1]))
            for _ in range(200):
                yield
                if (yield dut.rd_idle):
                    break
            else:
                raise AssertionError("rd_idle timeout")
            self.assertEqual((yield dut.dma_err), 0)
            self.assertEqual((yield dut.rd_inflight_beats), 0)

        run_simulation(dut, [tb(), model.generator()])

        self.assertEqual(model.errors, [])
        self.assertEqual(len(model.ar_log), 2)
        ar0, ar1 = model.ar_log
        self.assertEqual((ar0["addr"], ar0["len"], ar0["beats"]), (0x1000, 127, 128))
        self.assertEqual((ar1["addr"], ar1["len"], ar1["beats"]), (0x2000, 1, 2))
        for tx in model.ar_log:
            self.assertEqual(tx["size"], 5)
            self.assertEqual(tx["burst"], 1)
            self.assertEqual(tx["id"], 0)
            self.assertLessEqual(tx["beats"], 128)  # 4 KiB cap at 32-byte beats.
        self.assertGreaterEqual(model.max_ar_outstanding, 2)
        self.assertEqual(len(model.r_beats), 130)

    def test_256bit_32byte_alignment_and_bounds_errors(self):
        def run_case(is_write, base, row_bytes, num_rows, row_stride):
            mem = bytearray(0x4000)
            for i in range(len(mem)):
                mem[i] = (i * 5 + 3) & 0xFF
            dut = TensorDMAAXI(data_width=256, phys_addr_width=48, fifo_depth=32)
            model = _AXI4MemoryModel(dut.m_axi, data_width=256, mem=mem)
            observed = {}

            def tb():
                if is_write:
                    yield from _send_wr_cmd(dut, base, row_bytes, num_rows, row_stride)
                else:
                    yield from _send_rd_cmd(dut, base, row_bytes, num_rows, row_stride)
                for _ in range(20):
                    yield
                observed["dma_err"] = int((yield dut.dma_err))
                observed["ar"] = len(model.ar_log)
                observed["aw"] = len(model.aw_log)
                yield dut.soft_reset.eq(1)
                yield
                yield
                yield dut.soft_reset.eq(0)
                yield
                yield
                observed["dma_err_after"] = int((yield dut.dma_err))

            run_simulation(dut, [tb(), model.generator()])
            self.assertEqual(model.errors, [])
            return observed

        # 16-byte-aligned (but not 32-byte) base, row_bytes, and row_stride are rejected.
        obs = run_case(False, 0x1010, 32, 1, 32)
        self.assertEqual(obs["dma_err"], 1)
        self.assertEqual(obs["ar"], 0)
        self.assertEqual(obs["dma_err_after"], 0)

        obs = run_case(False, 0x1000, 16, 1, 16)
        self.assertEqual(obs["dma_err"], 1)
        self.assertEqual(obs["ar"], 0)
        self.assertEqual(obs["dma_err_after"], 0)

        obs = run_case(False, 0x1000, 64, 2, 16)
        self.assertEqual(obs["dma_err"], 1)
        self.assertEqual(obs["ar"], 0)
        self.assertEqual(obs["dma_err_after"], 0)

        obs = run_case(True, 0x1010, 32, 1, 32)
        self.assertEqual(obs["dma_err"], 1)
        self.assertEqual(obs["aw"], 0)
        self.assertEqual(obs["dma_err_after"], 0)

        # 32-byte alignment (not requiring 64B) is accepted and issues a normal 256-bit read.
        mem = bytearray(0x4000)
        for i in range(len(mem)):
            mem[i] = (i * 7 + 1) & 0xFF
        dut = TensorDMAAXI(data_width=256, phys_addr_width=48, fifo_depth=32)
        model = _AXI4MemoryModel(dut.m_axi, data_width=256, mem=mem)
        base = 0x1020
        row_bytes = 64
        expected = bytes(mem[base : base + row_bytes])

        def tb_ok():
            yield from _send_rd_cmd(dut, base, row_bytes, num_rows=1, row_stride=row_bytes)
            beats = yield from _collect_rd_words(dut, 2)
            got = b"".join(w.to_bytes(32, "little") for w, _, _ in beats)
            self.assertEqual(got, expected)
            self.assertEqual((yield dut.dma_err), 0)

        run_simulation(dut, [tb_ok(), model.generator()])
        self.assertEqual(model.errors, [])
        self.assertEqual(len(model.ar_log), 1)
        self.assertEqual((model.ar_log[0]["addr"], model.ar_log[0]["len"]), (base, 1))

    def test_256bit_write_serialization_bvalid_drain_and_strobes(self):
        mem = bytearray(0x4000)
        mem[:] = b"\xA5" * len(mem)
        dut = TensorDMAAXI(data_width=256, phys_addr_width=48, fifo_depth=32)
        model = _AXI4MemoryModel(dut.m_axi, data_width=256, mem=mem, hold_b=True)

        base = 0x1000
        n_beats = 130
        row_bytes = n_beats * 32
        words = [_word_from_pattern(5, i, 32) for i in range(n_beats)]
        expected = b"".join(w.to_bytes(32, "little") for w in words)

        def tb():
            yield from _send_wr_cmd(dut, base, row_bytes, num_rows=1, row_stride=row_bytes)
            yield from _send_wr_words(dut, words)
            for _ in range(1000):
                if len(model.w_beats) >= n_beats and len(model.aw_log) == 2:
                    break
                yield
            else:
                raise AssertionError("write burst timeout")
            for _ in range(10):
                yield
            self.assertEqual((yield dut.dma_err), 0)
            self.assertEqual((yield dut.b_pending), 2)
            self.assertEqual((yield dut.wr_done), 0)
            self.assertEqual((yield dut.wr_drained), 0)

            model.hold_b = False
            for _ in range(300):
                yield
                if (yield dut.wr_done) and not (yield dut.b_pending):
                    break
            else:
                raise AssertionError("BVALID drain timeout")
            self.assertEqual((yield dut.wr_done), 1)
            self.assertEqual((yield dut.wr_drained), 1)
            self.assertEqual((yield dut.b_pending), 0)

        run_simulation(dut, [tb(), model.generator()])

        self.assertEqual(model.errors, [])
        self.assertEqual(len(model.aw_log), 2)
        self.assertEqual((model.aw_log[0]["addr"], model.aw_log[0]["len"]), (base, 127))
        self.assertEqual((model.aw_log[1]["addr"], model.aw_log[1]["len"]), (base + 0x1000, 1))
        for tx in model.aw_log:
            self.assertEqual(tx["size"], 5)
            self.assertEqual(tx["burst"], 1)
            self.assertEqual(tx["id"], 0)
            self.assertLessEqual(tx["beats"], 128)
        self.assertEqual(len(model.w_beats), n_beats)
        self.assertEqual([w["strb"] for w in model.w_beats], [0xFFFFFFFF] * n_beats)
        self.assertEqual([i for i, w in enumerate(model.w_beats) if w["last"]], [127, 129])
        self.assertEqual(bytes(mem[base : base + row_bytes]), expected)
        self.assertEqual(bytes(mem[base - 32 : base]), b"\xA5" * 32)
        self.assertEqual(bytes(mem[base + row_bytes : base + row_bytes + 32]), b"\xA5" * 32)
        self.assertEqual(len(model.b_log), 2)
        self.assertTrue(all(b["resp"] == 0 and b["id"] == 0 for b in model.b_log))

    def test_256bit_abort_read_drain(self):
        mem = bytearray(0x4000)
        for i in range(len(mem)):
            mem[i] = (i * 3 + 17) & 0xFF
        dut = TensorDMAAXI(data_width=256, phys_addr_width=48, fifo_depth=32)
        model = _AXI4MemoryModel(dut.m_axi, data_width=256, mem=mem, hold_r=True)

        base = 0x1000
        row_bytes = 0x1040  # 130 beats -> two outstanding ARs.

        def tb():
            yield from _send_rd_cmd(dut, base, row_bytes, num_rows=1, row_stride=row_bytes)
            for _ in range(300):
                if len(model.ar_log) == 2 and (yield dut.rd_inflight_beats) == 130:
                    break
                yield
            else:
                raise AssertionError("read ARs did not become outstanding")
            self.assertEqual((yield dut.draining), 0)

            yield dut.abort.eq(1)
            yield
            yield dut.abort.eq(0)
            for _ in range(20):
                yield
                if (yield dut.draining):
                    break
            else:
                raise AssertionError("abort did not enter draining")

            # Draining blocks new commands and masks read data.
            yield dut.rd_cmd.base.eq(0x2000)
            yield dut.rd_cmd.row_bytes.eq(32)
            yield dut.rd_cmd.num_rows.eq(1)
            yield dut.rd_cmd.row_stride.eq(32)
            yield dut.rd_cmd.valid.eq(1)
            yield
            self.assertEqual((yield dut.rd_cmd.ready), 0)
            yield dut.rd_cmd.valid.eq(0)
            for _ in range(5):
                yield
                self.assertEqual((yield dut.draining), 1)
                self.assertEqual((yield dut.rd_data.valid), 0)

            model.hold_r = False
            for _ in range(1000):
                yield
                if not (yield dut.draining):
                    break
            else:
                raise AssertionError("abort drain timeout")
            for _ in range(10):
                yield
            self.assertEqual((yield dut.rd_inflight_beats), 0)
            self.assertEqual((yield dut.dma_err), 0)
            self.assertEqual((yield dut.rd_idle), 1)
            self.assertEqual((yield dut.rd_data.valid), 0)

        run_simulation(dut, [tb(), model.generator()])

        self.assertEqual(model.errors, [])
        self.assertEqual(len(model.ar_log), 2)
        self.assertEqual(len(model.r_beats), 130)
        self.assertEqual(model.aw_log, [])

    def test_256bit_soft_reset_write_drain_zero_strobe(self):
        mem = bytearray(0x4000)
        mem[:] = b"\x5A" * len(mem)
        dut = TensorDMAAXI(data_width=256, phys_addr_width=48, fifo_depth=32)
        model = _AXI4MemoryModel(
            dut.m_axi, data_width=256, mem=mem, hold_b=True, w_ready_enable=False,
        )

        base = 0x1000
        row_bytes = 0x100  # 8 beats -> AW len 7.
        first_word = int.from_bytes(bytes(range(32)), "little")

        def tb():
            yield from _send_wr_cmd(dut, base, row_bytes, num_rows=1, row_stride=row_bytes)
            yield from _send_wr_words(dut, [first_word])
            for _ in range(300):
                if len(model.aw_log) == 1 and (yield dut.m_axi.w.valid):
                    break
                yield
            else:
                raise AssertionError("write did not stall on W channel")
            self.assertEqual(len(model.w_beats), 0)

            yield dut.soft_reset.eq(1)
            yield
            yield dut.soft_reset.eq(0)
            for _ in range(20):
                yield
                if (yield dut.draining):
                    break
            else:
                raise AssertionError("soft_reset did not enter draining")
            self.assertEqual((yield dut.dma_err), 0)

            model.w_ready_enable = True
            for _ in range(400):
                yield
                if len(model.w_beats) >= 8:
                    break
            else:
                raise AssertionError("write drain W timeout")
            for _ in range(10):
                yield
            self.assertEqual(len(model.w_beats), 8)
            self.assertEqual((yield dut.b_pending), 1)
            self.assertEqual((yield dut.draining), 1)
            self.assertEqual((yield dut.wr_done), 0)
            self.assertEqual((yield dut.wr_cmd.ready), 0)

            model.hold_b = False
            for _ in range(300):
                yield
                if (yield dut.wr_done) and not (yield dut.draining):
                    break
            else:
                raise AssertionError("write drain B timeout")
            self.assertEqual((yield dut.wr_done), 1)
            self.assertEqual((yield dut.draining), 0)

        run_simulation(dut, [tb(), model.generator()])

        self.assertEqual(model.errors, [])
        self.assertEqual(len(model.aw_log), 1)
        aw = model.aw_log[0]
        self.assertEqual((aw["addr"], aw["len"]), (base, 7))
        self.assertEqual((aw["size"], aw["burst"], aw["id"]), (5, 1, 0))
        self.assertEqual(len(model.w_beats), 8)
        self.assertEqual([i for i, w in enumerate(model.w_beats) if w["last"]], [7])
        strbs = [w["strb"] for w in model.w_beats]
        self.assertEqual(strbs[-1], 0)
        self.assertTrue(all(s == 0 for s in strbs[1:]))
        self.assertEqual(bytes(mem[base : base + 32]), bytes(range(32)))
        self.assertEqual(bytes(mem[base + 32 : base + row_bytes]), b"\x5A" * (row_bytes - 32))
        self.assertEqual(len(model.b_log), 1)

    def test_256bit_resp_error_latching(self):
        # RRESP error latches `dma_err` and clears on soft_reset.
        mem = bytearray(0x1000)
        dut = TensorDMAAXI(data_width=256, phys_addr_width=48, fifo_depth=32)
        model = _AXI4MemoryModel(
            dut.m_axi, data_width=256, mem=mem,
            r_resp_fn=lambda tx, beat: 2 if beat == 1 else 0,
        )
        observed = {}

        def tb_r():
            yield from _send_rd_cmd(dut, 0x100, 64, num_rows=1, row_stride=64)
            yield from _collect_rd_words(dut, 2)
            for _ in range(100):
                yield
                if (yield dut.dma_err):
                    break
            else:
                raise AssertionError("RRESP error not latched")
            observed["dma_err"] = int((yield dut.dma_err))
            observed["timeout"] = int((yield dut.dma_timeout_err))
            yield dut.soft_reset.eq(1)
            yield
            yield
            yield dut.soft_reset.eq(0)
            yield
            yield
            observed["dma_err_after"] = int((yield dut.dma_err))

        run_simulation(dut, [tb_r(), model.generator()])
        self.assertEqual(model.errors, [])
        self.assertEqual(observed, {"dma_err": 1, "timeout": 0, "dma_err_after": 0})

        # BRESP error latches `dma_err` and clears on soft_reset.
        mem_w = bytearray(0x1000)
        dut_w = TensorDMAAXI(data_width=256, phys_addr_width=48, fifo_depth=32)
        model_w = _AXI4MemoryModel(
            dut_w.m_axi, data_width=256, mem=mem_w, b_resp_fn=lambda tx: 2,
        )
        observed_w = {}

        def tb_w():
            yield from _send_wr_cmd(dut_w, 0x100, 32, num_rows=1, row_stride=32)
            yield from _send_wr_words(dut_w, [0x1234])
            for _ in range(200):
                yield
                if (yield dut_w.dma_err):
                    break
            else:
                raise AssertionError("BRESP error not latched")
            observed_w["dma_err"] = int((yield dut_w.dma_err))
            observed_w["wr_done"] = int((yield dut_w.wr_done))
            yield dut_w.soft_reset.eq(1)
            yield
            yield
            yield dut_w.soft_reset.eq(0)
            yield
            yield
            observed_w["dma_err_after"] = int((yield dut_w.dma_err))

        run_simulation(dut_w, [tb_w(), model_w.generator()])
        self.assertEqual(model_w.errors, [])
        self.assertEqual(observed_w, {"dma_err": 1, "wr_done": 1, "dma_err_after": 0})

    def test_48bit_8gib_bounds_and_validation(self):
        eight_gib = 8 * 1024**3
        mem = bytearray(0x2000)
        for i in range(len(mem)):
            mem[i] = (i * 9 + 7) & 0xFF

        # Construction validation.
        with self.assertRaisesRegex(ValueError, r"phys_addr_width \(11\) must be in \[12\.\.64\]"):
            TensorDMAAXI(data_width=256, phys_addr_width=11)
        with self.assertRaisesRegex(ValueError, r"phys_addr_width \(65\) must be in \[12\.\.64\]"):
            TensorDMAAXI(data_width=256, phys_addr_width=65)
        with self.assertRaisesRegex(ValueError, r"vram_bytes \(-1\) must be >= 0"):
            TensorDMAAXI(data_width=256, vram_bytes=-1)
        with self.assertRaisesRegex(ValueError, r"dma_phys_offset \(-1\) must be in \[0\.\.2\^64-1\]"):
            TensorDMAAXI(data_width=256, dma_phys_offset=-1)
        with self.assertRaisesRegex(ValueError, r"dma_phys_offset .*must be in \[0\.\.2\^64-1\]"):
            TensorDMAAXI(data_width=256, dma_phys_offset=1 << 64)

        # 48-bit address width + 8 GiB VRAM: last aligned beat inside the bound is accepted.
        dut = TensorDMAAXI(
            data_width=256, phys_addr_width=48, vram_bytes=eight_gib,
        )
        self.assertEqual(dut.m_axi.address_width, 48)
        self.assertEqual(dut.rd_cmd.base.nbits, 48)
        self.assertEqual(dut.wr_cmd.base.nbits, 48)
        model = _AXI4MemoryModel(dut.m_axi, data_width=256, mem=mem, wrap_mask=0x1FFF)
        base = eight_gib - 32
        expected = bytes(mem[0x1FE0:0x2000])

        def tb_valid():
            yield from _send_rd_cmd(dut, base, 32, num_rows=1, row_stride=32)
            beats = yield from _collect_rd_words(dut, 1)
            self.assertEqual(beats[0][0], int.from_bytes(expected, "little"))
            self.assertEqual((yield dut.dma_err), 0)

        run_simulation(dut, [tb_valid(), model.generator()])
        self.assertEqual(model.errors, [])
        self.assertEqual(len(model.ar_log), 1)
        self.assertEqual((model.ar_log[0]["addr"], model.ar_log[0]["len"]), (base, 0))

        # Exact base == max_bound (8 GiB) is rejected, as is a row crossing the bound.
        def check_error_case(offset, base, row_bytes, num_rows, row_stride):
            mem_e = bytearray(0x1000)
            dut_e = TensorDMAAXI(
                data_width=256, phys_addr_width=48,
                vram_bytes=eight_gib, dma_phys_offset=offset,
            )
            model_e = _AXI4MemoryModel(dut_e.m_axi, data_width=256, mem=mem_e, wrap_mask=0xFFF)
            senv = {}

            def tb_e():
                yield from _send_rd_cmd(dut_e, base, row_bytes, num_rows, row_stride)
                for _ in range(100):
                    yield
                    if (yield dut_e.dma_err):
                        break
                else:
                    raise AssertionError("expected dma_err")
                senv["dma_err"] = int((yield dut_e.dma_err))
                for _ in range(100):
                    yield
                    if (yield dut_e.rd_inflight_beats) == 0:
                        break

            run_simulation(dut_e, [tb_e(), model_e.generator()])
            self.assertEqual(model_e.errors, [])
            self.assertEqual(senv["dma_err"], 1)
            return model_e

        model_oob = check_error_case(0, eight_gib, 32, 1, 32)
        self.assertEqual(model_oob.ar_log, [])
        model_end = check_error_case(0, eight_gib - 32, 64, 1, 64)
        self.assertEqual(model_end.ar_log, [])
        model_row = check_error_case(0, eight_gib - 64, 32, 2, 64)
        self.assertEqual(len(model_row.ar_log), 1)
        self.assertEqual(model_row.ar_log[0]["addr"], eight_gib - 64)

        # Nonzero `dma_phys_offset` shifts the accepted `[offset, min(2^48, offset+vram))` range.
        model_low = check_error_case(0x1_0000_0000, 0x1_0000_0000 - 32, 32, 1, 32)
        self.assertEqual(model_low.ar_log, [])

        mem_off = bytearray(0x1000)
        dut_off = TensorDMAAXI(
            data_width=256, phys_addr_width=48,
            vram_bytes=eight_gib, dma_phys_offset=0x1_0000_0000,
        )
        model_off = _AXI4MemoryModel(dut_off.m_axi, data_width=256, mem=mem_off, wrap_mask=0xFFF)

        def tb_off():
            yield from _send_rd_cmd(dut_off, 0x1_0000_0000, 32, num_rows=1, row_stride=32)
            yield from _collect_rd_words(dut_off, 1)
            self.assertEqual((yield dut_off.dma_err), 0)

        run_simulation(dut_off, [tb_off(), model_off.generator()])
        self.assertEqual(model_off.errors, [])
        self.assertEqual(len(model_off.ar_log), 1)
        self.assertEqual(model_off.ar_log[0]["addr"], 0x1_0000_0000)

    def test_add_litenpu_phys_addr_width_inference_and_override(self):
        def make_soc():
            soc = SoCMini(_SimPlatform(), clk_freq=int(100e6), bus_data_width=32, csr_data_width=32)
            soc.cd_sys = ClockDomain("sys")
            return soc

        # 33-bit supplied m_axi: default `phys_addr_width=None` infers 33.
        soc33 = make_soc()
        m_axi33 = AXIInterface(
            data_width=128, address_width=33, addressing="byte", id_width=1, version="axi4",
        )
        core33 = add_litenpu(soc33, mode="axi", m_axi=m_axi33)
        self.assertIs(core33.m_axi, m_axi33)
        self.assertEqual(core33.cfg.phys_addr_width, 33)
        self.assertEqual(core33.dma.phys_addr_bits, 33)
        self.assertEqual(core33.dma.backend.phys_addr_width, 33)
        self.assertEqual(soc33.constants["LITENPU_PHYS_ADDR_BITS"], 33)

        # Explicit override is honored when valid (m_axi address width is wide enough).
        soc_ovr = make_soc()
        m_axi48 = AXIInterface(
            data_width=128, address_width=48, addressing="byte", id_width=1, version="axi4",
        )
        core_ovr = add_litenpu(soc_ovr, mode="axi", m_axi=m_axi48, phys_addr_width=40)
        self.assertEqual(core_ovr.cfg.phys_addr_width, 40)
        self.assertEqual(core_ovr.dma.backend.phys_addr_width, 40)
        self.assertEqual(soc_ovr.constants["LITENPU_PHYS_ADDR_BITS"], 40)

        # Explicit override wider than a supplied m_axi is rejected.
        with self.assertRaisesRegex(ValueError, r"m_axi\.address_width \(33\) < phys_addr_width \(40\)"):
            add_litenpu(
                make_soc(), mode="axi",
                m_axi=AXIInterface(
                    data_width=128, address_width=33, addressing="byte", id_width=1, version="axi4",
                ),
                phys_addr_width=40,
            )

        # No m_axi: internal AXI interface uses default 48-bit width.
        soc_def = make_soc()
        core_def = add_litenpu(soc_def, mode="axi")
        self.assertEqual(core_def.cfg.phys_addr_width, 48)
        self.assertEqual(core_def.m_axi.address_width, 48)
        self.assertEqual(soc_def.constants["LITENPU_PHYS_ADDR_BITS"], 48)

        # HardwareConfig >=32 constraint is preserved for narrow supplied m_axi.
        with self.assertRaisesRegex(ValueError, r"phys_addr_width \(31\) must be in \[32\.\.64\]"):
            add_litenpu(
                make_soc(), mode="axi",
                m_axi=AXIInterface(
                    data_width=128, address_width=31, addressing="byte", id_width=1, version="axi4",
                ),
            )

        # Non-AXI mode keeps the 48-bit default.
        soc_wb = make_soc()
        core_wb = add_litenpu(
            soc_wb, mode="wishbone",
            tile_m=8, tile_n=8, tile_k=8, simd_k=8, lanes_n=4,
        )
        self.assertEqual(core_wb.cfg.phys_addr_width, 48)
        self.assertEqual(soc_wb.constants["LITENPU_PHYS_ADDR_BITS"], 48)


if __name__ == "__main__":
    unittest.main()
