#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Focused Migen simulation tests for `litenpu.soc.VRAMDMAAXIBridge` (standard AXI4 VRAM DMA)."""

from __future__ import annotations

import random
import unittest

from migen import *

from litex.soc.interconnect import stream
from litex.soc.interconnect.axi.axi_full import AXIInterface
from litex.soc.integration.export import MockCSRRegion, get_csr_csv
from litedram.common import LiteDRAMNativePort

from litenpu.soc import VRAMDMAAXIBridge, VRAMDMABridge


# CSR Helpers --------------------------------------------------------------------------------------

_VDMA_REGS = (
    "h2c_base_lo",
    "h2c_base_hi",
    "h2c_length",
    "h2c_ctrl",
    "h2c_status",
    "c2h_base_lo",
    "c2h_base_hi",
    "c2h_length",
    "c2h_ctrl",
    "c2h_status",
)


def _csr_csv_registers(bridge):
    text = get_csr_csv(
        csr_regions={"vram_dma": MockCSRRegion(0x5800, bridge.get_csrs(sort=True), 32)},
        constants={},
        mem_regions={},
    )
    regs = {}
    for line in text.splitlines():
        if line.startswith("csr_register,"):
            _, name, addr, size, access = line.split(",")
            regs[name] = (int(addr, 16), int(size, 0), access)
    return regs


def _write_xfer_cfg(bridge, direction: str, base: int, length: int):
    lo = getattr(bridge, f"{direction}_base_lo")
    hi = getattr(bridge, f"{direction}_base_hi")
    ln = getattr(bridge, f"{direction}_length")
    yield lo.storage.eq(base & 0xFFFFFFFF)
    yield hi.storage.eq((base >> 32) & 0xFFFFFFFF)
    yield ln.storage.eq(length & 0xFFFFFFFF)


def _poll_idle(status_csr, max_cycles: int = 20000):
    # Let the edge that accepted the CSR control write commit its FSM/status updates.
    yield
    for _ in range(max_cycles):
        busy = yield status_csr.fields.busy
        done = yield status_csr.fields.done
        err = yield status_csr.fields.err
        if not busy:
            return int(done), int(err)
        yield
    raise AssertionError("Timed out waiting for VRAM DMA bridge to become idle.")


# AXI4 Memory Model --------------------------------------------------------------------------------

class _AXI4MemModel:
    """Small standard AXI4 slave memory model with protocol checks, stalls and error injection."""

    def __init__(
        self,
        axi,
        *,
        data_width: int = 128,
        seed: int = 1,
        aw_ready_prob: float = 1.0,
        w_ready_prob: float = 1.0,
        ar_ready_prob: float = 1.0,
        b_latency: int = 0,
        r_valid_prob: float = 1.0,
        b_resp_fn=None,
        r_resp_fn=None,
    ):
        self.axi = axi
        self.data_width = int(data_width)
        self.beat_bytes = self.data_width // 8
        self.beat_shift = log2_int(self.beat_bytes)
        self.mem = {}
        self.seed = int(seed)
        self.config = {
            "aw_ready_prob": float(aw_ready_prob),
            "w_ready_prob": float(w_ready_prob),
            "ar_ready_prob": float(ar_ready_prob),
            "r_valid_prob": float(r_valid_prob),
            "b_latency": int(b_latency),
            "b_allow": True,
            "r_allow": True,
        }
        self.b_resp_fn = b_resp_fn or (lambda burst_idx, desc: 0)
        self.r_resp_fn = r_resp_fn or (lambda burst_idx, beat_idx, addr: 0)
        self.aw_log = []
        self.ar_log = []
        self.b_log = []
        self.r_log = []
        self.errors = []
        self.w_beats_accepted = 0
        self.r_beats_handshaked = 0
        self.b_handshakes = 0
        self.aw_completed = 0
        self.w_strb_zero_seen = False
        self.stalls = {"aw": 0, "w": 0, "ar": 0, "r": 0}
        self.saw_aw_valid = False
        self.saw_w_valid = False
        self.saw_ar_valid = False
        self.cycles = 0

    def set_bytes(self, addr: int, data: bytes) -> None:
        for i, byte in enumerate(data):
            self.mem[addr + i] = int(byte) & 0xFF

    def get_bytes(self, addr: int, length: int) -> bytes:
        return bytes(self.mem.get(addr + i, 0) for i in range(length))

    def _check_ax(self, kind: str, addr: int, length: int, burst: int, size: int, idx: int) -> None:
        beats = length + 1
        if burst != 0b01:
            self.errors.append(f"{kind} burst {idx}: non-INCR burst {burst}")
        if size != self.beat_shift:
            self.errors.append(f"{kind} burst {idx}: size {size} != {self.beat_shift}")
        if addr % self.beat_bytes != 0:
            self.errors.append(f"{kind} burst {idx}: unaligned addr 0x{addr:x}")
        if beats > 256:
            self.errors.append(f"{kind} burst {idx}: beats {beats} > 256")
        if beats * self.beat_bytes > (1 << 32):
            self.errors.append(f"{kind} burst {idx}: burst too large")
        end = addr + beats * self.beat_bytes - 1
        if (addr >> 12) != (end >> 12):
            self.errors.append(
                f"{kind} burst {idx}: 4KiB crossing addr=0x{addr:x} beats={beats}"
            )
        addr_bits = int(self.axi.address_width)
        if addr >= (1 << addr_bits) or end >= (1 << addr_bits):
            self.errors.append(
                f"{kind} burst {idx}: address 0x{addr:x}..0x{end:x} exceeds {addr_bits} bits"
            )

    def _write_beat(self, addr: int, data: int, strb: int) -> None:
        for b in range(self.beat_bytes):
            if (strb >> b) & 1:
                self.mem[addr + b] = (data >> (8 * b)) & 0xFF

    def _read_beat(self, addr: int) -> int:
        value = 0
        for b in range(self.beat_bytes):
            value |= self.mem.get(addr + b, 0) << (8 * b)
        return value

    @passive
    def proc(self):
        axi = self.axi
        rng = random.Random(self.seed)
        aw_ready = 0
        w_ready = 0
        ar_ready = 0
        b_valid = 0
        b_resp = 0
        r_valid = 0
        r_data = 0
        r_resp = 0
        r_last = 0

        aw_queue = []
        w_queue = []
        b_pending = []
        b_active = None
        ar_queue = []
        r_active = None
        r_out = None
        prev_aw_stall = None
        prev_w_stall = None
        prev_ar_stall = None
        cycle = 0

        # Tie unused slave-side response params.
        yield axi.b.id.eq(0)
        yield axi.b.dest.eq(0)
        yield axi.b.user.eq(0)
        yield axi.r.id.eq(0)
        yield axi.r.dest.eq(0)
        yield axi.r.user.eq(0)

        while True:
            yield axi.aw.ready.eq(aw_ready)
            yield axi.w.ready.eq(w_ready)
            yield axi.b.valid.eq(b_valid)
            yield axi.b.resp.eq(b_resp)
            yield axi.ar.ready.eq(ar_ready)
            yield axi.r.valid.eq(r_valid)
            yield axi.r.data.eq(r_data)
            yield axi.r.resp.eq(r_resp)
            yield axi.r.last.eq(r_last)
            yield
            cycle += 1
            self.cycles = cycle

            aw_valid = yield axi.aw.valid
            w_valid = yield axi.w.valid
            ar_valid = yield axi.ar.valid
            b_ready = yield axi.b.ready
            r_ready = yield axi.r.ready

            if aw_valid:
                self.saw_aw_valid = True
            if w_valid:
                self.saw_w_valid = True
            if ar_valid:
                self.saw_ar_valid = True

            # AW channel handshake + VALID/payload stability while stalled.
            aw_payload = None
            if aw_valid:
                aw_payload = (
                    (yield axi.aw.addr),
                    (yield axi.aw.burst),
                    (yield axi.aw.len),
                    (yield axi.aw.size),
                )
            if prev_aw_stall is not None:
                if not aw_valid or aw_payload != prev_aw_stall:
                    self.errors.append(f"cycle {cycle}: AWVALID/AW payload changed while stalled")
            if aw_valid and aw_ready:
                addr, burst, length, size = aw_payload
                idx = len(self.aw_log)
                self._check_ax("AW", addr, length, burst, size, idx)
                self.aw_log.append({
                    "addr": addr, "len": length, "beats": length + 1,
                    "burst": burst, "size": size, "idx": idx,
                })
                aw_queue.append({
                    "addr": addr, "beats": length + 1, "beats_seen": 0, "idx": idx,
                })
                prev_aw_stall = None
            elif aw_valid:
                prev_aw_stall = aw_payload
                self.stalls["aw"] += 1
            else:
                prev_aw_stall = None

            # W channel handshake + VALID/payload stability while stalled.
            w_payload = None
            if w_valid:
                w_payload = (
                    (yield axi.w.data),
                    (yield axi.w.strb),
                    (yield axi.w.last),
                )
            if prev_w_stall is not None:
                if not w_valid or w_payload != prev_w_stall:
                    self.errors.append(f"cycle {cycle}: WVALID/W payload changed while stalled")
            if w_valid and w_ready:
                data, strb, last = w_payload
                if strb == 0:
                    self.w_strb_zero_seen = True
                w_queue.append((data, strb, last))
                self.w_beats_accepted += 1
                prev_w_stall = None
            elif w_valid:
                prev_w_stall = w_payload
                self.stalls["w"] += 1
            else:
                prev_w_stall = None

            # Match W bursts to accepted AW descriptors in order and apply strobed writes.
            while aw_queue and w_queue:
                desc = aw_queue[0]
                data, strb, last = w_queue.pop(0)
                desc["beats_seen"] += 1
                expected_last = desc["beats_seen"] == desc["beats"]
                if bool(last) != expected_last:
                    self.errors.append(
                        f"cycle {cycle}: WLAST mismatch AW#{desc['idx']} "
                        f"beat {desc['beats_seen']}/{desc['beats']} last={int(last)}"
                    )
                beat_addr = desc["addr"] + (desc["beats_seen"] - 1) * self.beat_bytes
                self._write_beat(beat_addr, data, strb)
                if expected_last:
                    aw_queue.pop(0)
                    self.aw_completed += 1
                    resp = int(self.b_resp_fn(desc["idx"], desc))
                    b_pending.append({
                        "resp": resp,
                        "ready_cycle": cycle + int(self.config["b_latency"]),
                    })

            # B channel.
            if b_valid and b_ready:
                self.b_handshakes += 1
                self.b_log.append({"resp": b_resp, "cycle": cycle})
                b_active = None
            if b_active is None and b_pending and self.config["b_allow"]:
                if cycle >= b_pending[0]["ready_cycle"]:
                    b_active = b_pending.pop(0)
            if b_active is not None:
                b_valid = 1
                b_resp = int(b_active["resp"])
            else:
                b_valid = 0
                b_resp = 0

            # AR channel handshake + VALID/payload stability while stalled.
            ar_payload = None
            if ar_valid:
                ar_payload = (
                    (yield axi.ar.addr),
                    (yield axi.ar.burst),
                    (yield axi.ar.len),
                    (yield axi.ar.size),
                )
            if prev_ar_stall is not None:
                if not ar_valid or ar_payload != prev_ar_stall:
                    self.errors.append(f"cycle {cycle}: ARVALID/AR payload changed while stalled")
            if ar_valid and ar_ready:
                addr, burst, length, size = ar_payload
                idx = len(self.ar_log)
                self._check_ax("AR", addr, length, burst, size, idx)
                self.ar_log.append({
                    "addr": addr, "len": length, "beats": length + 1,
                    "burst": burst, "size": size, "idx": idx,
                })
                ar_queue.append({
                    "addr": addr, "beats": length + 1, "beats_sent": 0, "idx": idx,
                })
                prev_ar_stall = None
            elif ar_valid:
                prev_ar_stall = ar_payload
                self.stalls["ar"] += 1
            else:
                prev_ar_stall = None

            # R channel.
            if r_valid and not r_ready:
                self.stalls["r"] += 1
            if r_valid and r_ready:
                self.r_beats_handshaked += 1
                self.r_log.append({
                    "resp": r_resp, "last": int(r_last), "cycle": cycle,
                })
                r_active["beats_sent"] += 1
                if r_active["beats_sent"] == r_active["beats"]:
                    r_active = None
                r_out = None
                r_valid = 0
            if r_active is None and ar_queue:
                r_active = ar_queue.pop(0)
            if (
                r_out is None
                and r_active is not None
                and self.config["r_allow"]
                and rng.random() < self.config["r_valid_prob"]
            ):
                idx = r_active["beats_sent"]
                beat_addr = r_active["addr"] + idx * self.beat_bytes
                data = self._read_beat(beat_addr)
                resp = int(self.r_resp_fn(r_active["idx"], idx, beat_addr))
                last = idx == (r_active["beats"] - 1)
                r_out = {"data": data, "resp": resp, "last": last}
                r_valid = 1
                r_data = data
                r_resp = resp
                r_last = int(last)

            # Choose next-cycle ready values (deterministic RNG).
            aw_ready = 1 if rng.random() < self.config["aw_ready_prob"] else 0
            w_ready = 1 if rng.random() < self.config["w_ready_prob"] else 0
            ar_ready = 1 if rng.random() < self.config["ar_ready_prob"] else 0


# PCIe Stream Helpers ------------------------------------------------------------------------------

class _StreamSource:
    """Stream source holding each beat stable until accepted (with optional idle gaps)."""

    def __init__(self, endpoint, beats, *, stall_prob: float = 0.0, seed: int = 1):
        self.ep = endpoint
        self.beats = [int(b) for b in beats]
        self.stall_prob = float(stall_prob)
        self.rng = random.Random(seed)
        self.sent = 0
        self.stalls = 0

    @passive
    def proc(self):
        ep = self.ep
        idx = 0
        driving = False
        while True:
            if idx >= len(self.beats):
                yield ep.valid.eq(0)
                yield
                continue
            if not driving:
                if self.rng.random() < self.stall_prob:
                    yield ep.valid.eq(0)
                    yield
                    continue
                driving = True
                yield ep.valid.eq(1)
                yield ep.data.eq(self.beats[idx])
            yield
            ready = yield ep.ready
            if driving and ready:
                idx += 1
                self.sent += 1
                driving = False
            elif driving:
                self.stalls += 1


class _StreamSink:
    """Stream sink capturing `(data, first, last)` handshakes (with optional ready stalls)."""

    def __init__(self, endpoint, *, stall_prob: float = 0.0, seed: int = 2, ready_enabled=None):
        self.ep = endpoint
        self.stall_prob = float(stall_prob)
        self.rng = random.Random(seed)
        self.ready_enabled = ready_enabled if ready_enabled is not None else [True]
        self.captured = []
        self.stalls = 0

    @passive
    def proc(self):
        ep = self.ep
        while True:
            enable = bool(self.ready_enabled[0])
            ready = 1 if (enable and self.rng.random() >= self.stall_prob) else 0
            yield ep.ready.eq(ready)
            yield
            valid = yield ep.valid
            if valid and ready:
                self.captured.append(((yield ep.data), (yield ep.first), (yield ep.last)))
            elif valid and not ready:
                self.stalls += 1


def _beats_from_bytes(data: bytes, beat_bytes: int = 16):
    assert len(data) % beat_bytes == 0
    return [
        int.from_bytes(data[i:i + beat_bytes], "little")
        for i in range(0, len(data), beat_bytes)
    ]


# Tests --------------------------------------------------------------------------------------------

class TestPcieAXIBridge(unittest.TestCase):
    def test_csr_layout_parity_and_export(self):
        self.assertIn("VRAMDMAAXIBridge", __import__("litenpu.soc", fromlist=["__all__"]).__all__)

        native = VRAMDMABridge(dram_port=LiteDRAMNativePort("both", 16, 128))
        axi_bridge = VRAMDMAAXIBridge()
        self.assertEqual(axi_bridge.m_axi.version, "axi4")
        self.assertEqual(axi_bridge.m_axi.data_width, 128)
        self.assertEqual(axi_bridge.m_axi.address_width, 48)

        regs_native = _csr_csv_registers(native)
        regs_axi = _csr_csv_registers(axi_bridge)
        self.assertEqual(regs_axi, regs_native)
        expected = {
            f"vram_dma_{name}": (0x5800 + 4 * idx, 1, "ro" if name.endswith("status") else "rw")
            for idx, name in enumerate(_VDMA_REGS)
        }
        self.assertEqual(regs_axi, expected)

        csrs_native = native.get_csrs(sort=True)
        csrs_axi = axi_bridge.get_csrs(sort=True)
        self.assertEqual([c.name for c in csrs_axi], list(_VDMA_REGS))
        self.assertEqual(
            [(c.name, c.size, type(c).__name__) for c in csrs_axi],
            [(c.name, c.size, type(c).__name__) for c in csrs_native],
        )
        for c_nat, c_axi in zip(csrs_native, csrs_axi):
            if hasattr(c_nat, "fields"):
                self.assertEqual(
                    [(f.name, f.offset, f.size, f.pulse, f.access, f.description) for f in c_axi.fields.fields],
                    [(f.name, f.offset, f.size, f.pulse, f.access, f.description) for f in c_nat.fields.fields],
                )

        ctrl_fields = {
            f.name: (f.offset, f.size, f.pulse)
            for f in axi_bridge.h2c_ctrl.fields.fields
        }
        self.assertEqual(ctrl_fields, {"start": (0, 1, True), "abort": (1, 1, True)})
        status_fields = {
            f.name: (f.offset, f.size, f.pulse)
            for f in axi_bridge.h2c_status.fields.fields
        }
        self.assertEqual(status_fields, {"busy": (0, 1, False), "done": (1, 1, False), "err": (2, 1, False)})

        # Explicit external AXI interface address width is honored.
        axi32 = AXIInterface(data_width=128, address_width=32, addressing="byte", version="axi4")
        bridge32 = VRAMDMAAXIBridge(m_axi=axi32)
        self.assertEqual(bridge32.addr_limit_bits, 32)

    def test_invalid_parameters_reject_without_axi_transactions(self):
        axi48 = AXIInterface(data_width=128, address_width=48, addressing="byte", version="axi4")
        model48 = _AXI4MemModel(axi48, data_width=128, seed=10)
        dut = VRAMDMAAXIBridge(m_axi=axi48, vram_bytes=0x2000)

        cases = [
            (0x1004, 0x10),                 # unaligned base
            (0x1000, 0x14),                 # unaligned length
            (0x1000, 0x0),                  # zero length
            (0x1FF0, 0x20),                 # end > vram_bytes
            (0x2000, 0x10),                 # base == vram_bytes
            (1 << 48, 0x10),                # above 48-bit AXI address space
            (0xFFFF_FFFF_FFF0, 0x20),       # end crosses 48-bit boundary
        ]

        def tb48():
            for direction in ("h2c", "c2h"):
                ctrl = getattr(dut, f"{direction}_ctrl")
                status = getattr(dut, f"{direction}_status")
                for base, length in cases:
                    yield from _write_xfer_cfg(dut, direction, base, length)
                    yield from ctrl.write(1)
                    yield
                    done, err = yield from _poll_idle(status, max_cycles=200)
                    self.assertEqual((done, err), (0, 1), f"{direction} base=0x{base:x} len=0x{length:x}")
                # Abort in IDLE clears status.
                yield from ctrl.write(2)
                yield
                self.assertEqual((yield status.fields.err), 0)

        run_simulation(dut, [tb48(), model48.proc()])
        self.assertEqual(model48.aw_log, [])
        self.assertEqual(model48.ar_log, [])
        self.assertFalse(model48.saw_aw_valid)
        self.assertFalse(model48.saw_w_valid)
        self.assertFalse(model48.saw_ar_valid)
        self.assertEqual(model48.errors, [])

        # 64-bit address width: 64-bit base + 32-bit length wrap must be rejected, not truncated.
        axi64 = AXIInterface(data_width=128, address_width=64, addressing="byte", version="axi4")
        model64 = _AXI4MemModel(axi64, data_width=128, seed=11)
        dut64 = VRAMDMAAXIBridge(m_axi=axi64, vram_bytes=0)

        def tb64():
            for direction in ("h2c", "c2h"):
                ctrl = getattr(dut64, f"{direction}_ctrl")
                status = getattr(dut64, f"{direction}_status")
                yield from _write_xfer_cfg(dut64, direction, (1 << 64) - 0x10, 0x20)
                yield from ctrl.write(1)
                yield
                done, err = yield from _poll_idle(status, max_cycles=200)
                self.assertEqual((done, err), (0, 1), f"{direction} 64-bit wrap")

        run_simulation(dut64, [tb64(), model64.proc()])
        self.assertEqual(model64.aw_log, [])
        self.assertEqual(model64.ar_log, [])
        self.assertFalse(model64.saw_aw_valid)
        self.assertFalse(model64.saw_w_valid)
        self.assertFalse(model64.saw_ar_valid)

    def test_h2c_basic_and_done_waits_for_bvalid(self):
        axi = AXIInterface(data_width=128, address_width=48, addressing="byte", version="axi4")
        model = _AXI4MemModel(axi, data_width=128, seed=21)
        model.config["b_allow"] = False
        pcie_source = stream.Endpoint([("data", 128)])
        pcie_sink = stream.Endpoint([("data", 128)])
        dut = VRAMDMAAXIBridge(m_axi=axi, pcie_source=pcie_source, pcie_sink=pcie_sink, fifo_depth=8)

        base = 0x1000
        length = 0x80
        payload = bytes((i * 13 + 7) & 0xFF for i in range(length))
        beats = _beats_from_bytes(payload)
        source = _StreamSource(pcie_source, beats, seed=22)
        model.set_bytes(base - 0x10, b"\xA5" * 0x10)
        model.set_bytes(base + length, b"\xA5" * 0x10)

        def tb():
            yield from _write_xfer_cfg(dut, "h2c", base, length)
            yield from dut.h2c_ctrl.write(1)
            # Wait until all W beats were accepted, but B is intentionally held blocked.
            for _ in range(2000):
                if model.w_beats_accepted == len(beats):
                    break
                yield
            self.assertEqual(model.w_beats_accepted, len(beats))
            for _ in range(8):
                self.assertEqual((yield dut.h2c_status.fields.done), 0)
                self.assertEqual((yield dut.h2c_status.fields.busy), 1)
                yield
            self.assertEqual(model.b_handshakes, 0)
            model.config["b_allow"] = True
            done, err = yield from _poll_idle(dut.h2c_status, max_cycles=2000)
            self.assertEqual((done, err), (1, 0))

        run_simulation(dut, [tb(), model.proc(), source.proc()])
        self.assertEqual(model.errors, [])
        self.assertEqual(model.get_bytes(base, length), payload)
        self.assertEqual(model.get_bytes(base - 0x10, 0x10), b"\xA5" * 0x10)
        self.assertEqual(model.get_bytes(base + length, 0x10), b"\xA5" * 0x10)
        self.assertEqual(len(model.aw_log), 1)
        aw = model.aw_log[0]
        self.assertEqual((aw["addr"], aw["len"], aw["burst"], aw["size"]), (base, len(beats) - 1, 1, 4))
        self.assertEqual(model.b_handshakes, 1)
        self.assertEqual(source.sent, len(beats))

    def test_c2h_basic_framing_and_backpressure(self):
        axi = AXIInterface(data_width=128, address_width=48, addressing="byte", version="axi4")
        model = _AXI4MemModel(axi, data_width=128, seed=31)
        pcie_source = stream.Endpoint([("data", 128)])
        pcie_sink = stream.Endpoint([("data", 128)])
        dut = VRAMDMAAXIBridge(m_axi=axi, pcie_source=pcie_source, pcie_sink=pcie_sink, fifo_depth=4)
        source = _StreamSource(pcie_source, [], seed=32)
        sink = _StreamSink(pcie_sink, seed=33, ready_enabled=[False])

        base = 0x2000
        length = 0xA0
        payload = bytes((i * 7 + 3) & 0xFF for i in range(length))
        model.set_bytes(base, payload)
        beats = _beats_from_bytes(payload)

        def tb():
            yield from _write_xfer_cfg(dut, "c2h", base, length)
            yield from dut.c2h_ctrl.write(1)
            # Sink is stalled: reads may fill the small FIFO, but done must stay 0 while busy.
            for _ in range(30):
                self.assertEqual((yield dut.c2h_status.fields.done), 0)
                yield
            self.assertEqual((yield dut.c2h_status.fields.busy), 1)
            sink.ready_enabled[0] = True
            done, err = yield from _poll_idle(dut.c2h_status, max_cycles=4000)
            self.assertEqual((done, err), (1, 0))

        run_simulation(dut, [tb(), model.proc(), source.proc(), sink.proc()])
        self.assertEqual(model.errors, [])
        self.assertEqual(len(model.ar_log), 1)
        ar = model.ar_log[0]
        self.assertEqual((ar["addr"], ar["len"], ar["burst"], ar["size"]), (base, len(beats) - 1, 1, 4))
        self.assertEqual(len(sink.captured), len(beats))
        for idx, (data, first, last) in enumerate(sink.captured):
            self.assertEqual(data, int.from_bytes(payload[idx * 16:(idx + 1) * 16], "little"))
            self.assertEqual(first, 1 if idx == 0 else 0)
            self.assertEqual(last, 1 if idx == len(beats) - 1 else 0)
        self.assertGreater(sink.stalls, 0)

    def test_high_64bit_base_not_truncated(self):
        axi = AXIInterface(data_width=128, address_width=48, addressing="byte", version="axi4")
        model = _AXI4MemModel(axi, data_width=128, seed=41)
        pcie_source = stream.Endpoint([("data", 128)])
        pcie_sink = stream.Endpoint([("data", 128)])
        dut = VRAMDMAAXIBridge(m_axi=axi, pcie_source=pcie_source, pcie_sink=pcie_sink, vram_bytes=0)

        base = 0x0001_0000_0000  # 4 GiB: requires 64-bit base register bits.
        length = 0x20
        payload = bytes((i * 5 + 1) & 0xFF for i in range(length))
        beats = _beats_from_bytes(payload)
        source = _StreamSource(pcie_source, beats, seed=42)
        sink = _StreamSink(pcie_sink, seed=43)

        h2c_done = [False]

        def tb():
            yield from _write_xfer_cfg(dut, "h2c", base, length)
            yield from dut.h2c_ctrl.write(1)
            done, err = yield from _poll_idle(dut.h2c_status, max_cycles=2000)
            self.assertEqual((done, err), (1, 0))
            h2c_done[0] = True
            yield from _write_xfer_cfg(dut, "c2h", base, length)
            yield from dut.c2h_ctrl.write(1)
            done, err = yield from _poll_idle(dut.c2h_status, max_cycles=2000)
            self.assertEqual((done, err), (1, 0))

        run_simulation(dut, [tb(), model.proc(), source.proc(), sink.proc()])
        self.assertEqual(model.errors, [])
        self.assertEqual(model.aw_log[0]["addr"], base)
        self.assertEqual(model.ar_log[0]["addr"], base)
        self.assertEqual(model.get_bytes(base, length), payload)
        self.assertEqual(len(sink.captured), len(beats))
        self.assertEqual(
            b"".join(int(d).to_bytes(16, "little") for d, _, _ in sink.captured),
            payload,
        )
        self.assertTrue(h2c_done[0])

    def test_multi_4k_boundary_split_h2c_and_c2h(self):
        axi = AXIInterface(data_width=128, address_width=48, addressing="byte", version="axi4")
        model = _AXI4MemModel(axi, data_width=128, seed=51)
        pcie_source = stream.Endpoint([("data", 128)])
        pcie_sink = stream.Endpoint([("data", 128)])
        dut = VRAMDMAAXIBridge(m_axi=axi, pcie_source=pcie_source, pcie_sink=pcie_sink, fifo_depth=16)

        base = 0x0E00  # 16B aligned, 32 beats before the 0x1000 4KiB boundary.
        length = 0x1400  # 320 beats: crosses 0x1000 and 0x2000.
        payload = bytes((i * 29 + 11) & 0xFF for i in range(length))
        beats = _beats_from_bytes(payload)
        source = _StreamSource(pcie_source, beats, seed=52)
        sink = _StreamSink(pcie_sink, seed=53)

        def tb():
            yield from _write_xfer_cfg(dut, "h2c", base, length)
            yield from dut.h2c_ctrl.write(1)
            done, err = yield from _poll_idle(dut.h2c_status, max_cycles=10000)
            self.assertEqual((done, err), (1, 0))
            yield from _write_xfer_cfg(dut, "c2h", base, length)
            yield from dut.c2h_ctrl.write(1)
            done, err = yield from _poll_idle(dut.c2h_status, max_cycles=10000)
            self.assertEqual((done, err), (1, 0))

        run_simulation(dut, [tb(), model.proc(), source.proc(), sink.proc()])
        self.assertEqual(model.errors, [])

        expected_bursts = [
            (0x0E00, 0x1F),
            (0x1000, 0xFF),
            (0x2000, 0x1F),
        ]
        for logs, label in ((model.aw_log, "AW"), (model.ar_log, "AR")):
            self.assertEqual([(e["addr"], e["len"]) for e in logs], expected_bursts, label)
            self.assertEqual(sum(e["beats"] for e in logs), len(beats), label)
            for e in logs:
                self.assertEqual(e["burst"], 1)
                self.assertEqual(e["size"], 4)
                self.assertLessEqual(e["len"], 255)
                start = e["addr"]
                end = start + e["beats"] * 16 - 1
                self.assertEqual(start >> 12, end >> 12, f"{label} burst crosses 4KiB: {e}")
        self.assertEqual(model.get_bytes(base, length), payload)
        self.assertEqual(len(sink.captured), len(beats))
        self.assertEqual(
            b"".join(int(d).to_bytes(16, "little") for d, _, _ in sink.captured),
            payload,
        )

    def test_backpressure_all_channels_and_streams(self):
        axi = AXIInterface(data_width=128, address_width=48, addressing="byte", version="axi4")
        model = _AXI4MemModel(
            axi, data_width=128, seed=61,
            aw_ready_prob=0.5, w_ready_prob=0.5, ar_ready_prob=0.5,
            b_latency=2, r_valid_prob=0.5,
        )
        pcie_source = stream.Endpoint([("data", 128)])
        pcie_sink = stream.Endpoint([("data", 128)])
        dut = VRAMDMAAXIBridge(m_axi=axi, pcie_source=pcie_source, pcie_sink=pcie_sink, fifo_depth=4)

        base = 0x0F80  # 8 beats before 0x1000.
        length = 0x280  # 40 beats: two bursts (8 + 32 beats).
        payload = bytes((i * 17 + 5) & 0xFF for i in range(length))
        beats = _beats_from_bytes(payload)
        source = _StreamSource(pcie_source, beats, stall_prob=0.3, seed=62)
        sink = _StreamSink(pcie_sink, stall_prob=0.4, seed=63)

        def tb():
            yield from _write_xfer_cfg(dut, "h2c", base, length)
            yield from dut.h2c_ctrl.write(1)
            done, err = yield from _poll_idle(dut.h2c_status, max_cycles=20000)
            self.assertEqual((done, err), (1, 0))
            yield from _write_xfer_cfg(dut, "c2h", base, length)
            yield from dut.c2h_ctrl.write(1)
            done, err = yield from _poll_idle(dut.c2h_status, max_cycles=20000)
            self.assertEqual((done, err), (1, 0))

        run_simulation(dut, [tb(), model.proc(), source.proc(), sink.proc()])
        self.assertEqual(model.errors, [])
        self.assertEqual(model.get_bytes(base, length), payload)
        self.assertEqual(
            b"".join(int(d).to_bytes(16, "little") for d, _, _ in sink.captured),
            payload,
        )
        self.assertEqual([(e["addr"], e["len"]) for e in model.aw_log], [(0x0F80, 7), (0x1000, 31)])
        self.assertEqual([(e["addr"], e["len"]) for e in model.ar_log], [(0x0F80, 7), (0x1000, 31)])
        # Every AXI channel and both stream directions experienced at least one stall.
        for chan in ("aw", "w", "ar", "r"):
            self.assertGreater(model.stalls[chan], 0, f"no AXI {chan} stall observed")
        self.assertGreater(source.stalls, 0)
        self.assertGreater(sink.stalls, 0)

    def test_abort_h2c_drains_and_stops_new_bursts(self):
        axi = AXIInterface(data_width=128, address_width=48, addressing="byte", version="axi4")
        model = _AXI4MemModel(axi, data_width=128, seed=71)
        pcie_source = stream.Endpoint([("data", 128)])
        pcie_sink = stream.Endpoint([("data", 128)])
        dut = VRAMDMAAXIBridge(m_axi=axi, pcie_source=pcie_source, pcie_sink=pcie_sink, fifo_depth=8)

        base = 0x0F00  # 16 beats before 0x1000.
        length = 0x3000  # Multiple bursts; abort during the first burst.
        beats = [(i * 37 + 9) & ((1 << 128) - 1) for i in range(length // 16)]
        source = _StreamSource(pcie_source, beats, seed=72)
        model.set_bytes(0x1000, b"\x5A" * 0x100)

        def tb():
            yield from _write_xfer_cfg(dut, "h2c", base, length)
            yield from dut.h2c_ctrl.write(1)
            # Let a few W beats pass, then stall W and pulse abort mid-burst.
            for _ in range(1000):
                if model.w_beats_accepted >= 4:
                    break
                yield
            self.assertGreaterEqual(model.w_beats_accepted, 4)
            model.config["w_ready_prob"] = 0.0
            for _ in range(20):
                yield
            yield from dut.h2c_ctrl.write(2)
            yield
            self.assertEqual((yield dut.h2c_status.fields.done), 0)
            # Release AXI W/B and ensure drain completes without hanging.
            model.config["w_ready_prob"] = 1.0
            model.config["b_allow"] = True
            done, err = yield from _poll_idle(dut.h2c_status, max_cycles=5000)
            self.assertEqual((done, err), (0, 0))
            # Give the model a cycle to settle.
            for _ in range(4):
                yield

        run_simulation(dut, [tb(), model.proc(), source.proc()])
        self.assertEqual(model.errors, [])
        self.assertEqual(len(model.aw_log), 1, "abort must not issue new bursts")
        self.assertEqual(model.aw_completed, 1)
        self.assertEqual(model.b_handshakes, 1)
        self.assertEqual(model.w_beats_accepted, model.aw_log[0]["beats"])
        self.assertTrue(model.w_strb_zero_seen, "aborted burst must terminate with zero-strobe beats")
        self.assertEqual(model.get_bytes(0x1000, 0x100), b"\x5A" * 0x100)
        self.assertLess(model.w_beats_accepted, len(beats))

    def test_abort_c2h_drains_inflight_reads(self):
        axi = AXIInterface(data_width=128, address_width=48, addressing="byte", version="axi4")
        model = _AXI4MemModel(axi, data_width=128, seed=81)
        pcie_source = stream.Endpoint([("data", 128)])
        pcie_sink = stream.Endpoint([("data", 128)])
        dut = VRAMDMAAXIBridge(m_axi=axi, pcie_source=pcie_source, pcie_sink=pcie_sink, fifo_depth=8)

        base = 0x0F00
        length = 0x3000
        payload = bytes((i * 19 + 13) & 0xFF for i in range(length))
        model.set_bytes(base, payload)
        source = _StreamSource(pcie_source, [], seed=82)
        sink = _StreamSink(pcie_sink, seed=83)

        def tb():
            yield from _write_xfer_cfg(dut, "c2h", base, length)
            yield from dut.c2h_ctrl.write(1)
            # Wait for the first AR and at least one returned beat, then freeze R generation briefly.
            for _ in range(2000):
                if model.r_beats_handshaked >= 1 and len(model.ar_log) >= 1:
                    break
                yield
            self.assertGreaterEqual(model.r_beats_handshaked, 1)
            self.assertGreaterEqual(len(model.ar_log), 1)
            model.config["r_allow"] = False
            for _ in range(10):
                yield
            ar_before_abort = len(model.ar_log)
            collected_before_abort = len(sink.captured)
            yield from dut.c2h_ctrl.write(2)
            yield
            self.assertEqual((yield dut.c2h_status.fields.done), 0)
            model.config["r_allow"] = True
            done, err = yield from _poll_idle(dut.c2h_status, max_cycles=5000)
            self.assertEqual((done, err), (0, 0))
            for _ in range(4):
                yield
            self.assertEqual(len(model.ar_log), ar_before_abort)
            self.assertEqual(len(sink.captured), collected_before_abort)

        run_simulation(dut, [tb(), model.proc(), source.proc(), sink.proc()])
        self.assertEqual(model.errors, [])
        self.assertGreaterEqual(len(model.ar_log), 1)
        self.assertLess(len(model.ar_log), 3, "abort must stop issuing new AR bursts")
        total_requested = sum(e["beats"] for e in model.ar_log)
        self.assertEqual(model.r_beats_handshaked, total_requested)
        self.assertLess(sink.captured.__len__(), length // 16)

    def test_h2c_aw_w_ordering_no_deadlock(self):
        # Slave accepts W beats before AW (AXI4 allows W data ahead of AW).
        axi1 = AXIInterface(data_width=128, address_width=48, addressing="byte", version="axi4")
        model1 = _AXI4MemModel(
            axi1, data_width=128, seed=101,
            aw_ready_prob=0.0, w_ready_prob=1.0,
        )
        src1 = stream.Endpoint([("data", 128)])
        snk1 = stream.Endpoint([("data", 128)])
        dut1 = VRAMDMAAXIBridge(m_axi=axi1, pcie_source=src1, pcie_sink=snk1, fifo_depth=4)
        base = 0x1000
        payload = bytes((i * 23 + 17) & 0xFF for i in range(64))
        beats = _beats_from_bytes(payload)
        source1 = _StreamSource(src1, beats, seed=102)

        def tb_w_first():
            yield from _write_xfer_cfg(dut1, "h2c", base, len(payload))
            yield from dut1.h2c_ctrl.write(1)
            for _ in range(200):
                if model1.w_beats_accepted >= 2:
                    break
                yield
            self.assertGreaterEqual(model1.w_beats_accepted, 2)
            self.assertEqual(len(model1.aw_log), 0)
            self.assertEqual((yield dut1.h2c_status.fields.busy), 1)
            self.assertEqual((yield dut1.h2c_status.fields.done), 0)
            model1.config["aw_ready_prob"] = 1.0
            done, err = yield from _poll_idle(dut1.h2c_status, max_cycles=2000)
            self.assertEqual((done, err), (1, 0))

        run_simulation(dut1, [tb_w_first(), model1.proc(), source1.proc()])
        self.assertEqual(model1.errors, [])
        self.assertEqual(model1.get_bytes(base, len(payload)), payload)
        self.assertEqual(len(model1.aw_log), 1)

        # Slave accepts AW before any W beat (W channel intentionally stalled).
        axi2 = AXIInterface(data_width=128, address_width=48, addressing="byte", version="axi4")
        model2 = _AXI4MemModel(
            axi2, data_width=128, seed=103,
            aw_ready_prob=1.0, w_ready_prob=0.0,
        )
        src2 = stream.Endpoint([("data", 128)])
        snk2 = stream.Endpoint([("data", 128)])
        dut2 = VRAMDMAAXIBridge(m_axi=axi2, pcie_source=src2, pcie_sink=snk2, fifo_depth=4)
        source2 = _StreamSource(src2, beats, seed=104)

        def tb_aw_first():
            yield from _write_xfer_cfg(dut2, "h2c", base, len(payload))
            yield from dut2.h2c_ctrl.write(1)
            for _ in range(200):
                if len(model2.aw_log) == 1:
                    break
                yield
            self.assertEqual(len(model2.aw_log), 1)
            self.assertEqual(model2.w_beats_accepted, 0)
            self.assertEqual((yield dut2.h2c_status.fields.busy), 1)
            self.assertEqual((yield dut2.h2c_status.fields.done), 0)
            model2.config["w_ready_prob"] = 1.0
            done, err = yield from _poll_idle(dut2.h2c_status, max_cycles=2000)
            self.assertEqual((done, err), (1, 0))

        run_simulation(dut2, [tb_aw_first(), model2.proc(), source2.proc()])
        self.assertEqual(model2.errors, [])
        self.assertEqual(model2.get_bytes(base, len(payload)), payload)
        self.assertEqual(len(model2.aw_log), 1)

    def test_nonzero_bresp_and_rresp_latch_err(self):
        # H2C BRESP error (SLVERR = 2).
        axi = AXIInterface(data_width=128, address_width=48, addressing="byte", version="axi4")
        model = _AXI4MemModel(
            axi, data_width=128, seed=91,
            b_resp_fn=lambda burst_idx, desc: 2,
        )
        pcie_source = stream.Endpoint([("data", 128)])
        pcie_sink = stream.Endpoint([("data", 128)])
        dut = VRAMDMAAXIBridge(m_axi=axi, pcie_source=pcie_source, pcie_sink=pcie_sink)
        payload = b"\x11\x22\x33\x44" * 8  # 32 bytes = 2 beats
        source = _StreamSource(pcie_source, _beats_from_bytes(payload), seed=92)

        def tb_h2c_err():
            yield from _write_xfer_cfg(dut, "h2c", 0x1000, len(payload))
            yield from dut.h2c_ctrl.write(1)
            done, err = yield from _poll_idle(dut.h2c_status, max_cycles=2000)
            self.assertEqual((done, err), (1, 1))
            for _ in range(4):
                self.assertEqual((yield dut.h2c_status.fields.err), 1)
                yield
            # Abort in IDLE clears the latched status (parity with `VRAMDMABridge`).
            yield from dut.h2c_ctrl.write(2)
            yield
            self.assertEqual((yield dut.h2c_status.fields.err), 0)

        run_simulation(dut, [tb_h2c_err(), model.proc(), source.proc()])
        self.assertEqual(model.errors, [])
        self.assertEqual(len(model.b_log), 1)
        self.assertEqual(model.b_log[0]["resp"], 2)

        # C2H RRESP error (DECERR = 3).
        axi2 = AXIInterface(data_width=128, address_width=48, addressing="byte", version="axi4")
        model2 = _AXI4MemModel(
            axi2, data_width=128, seed=93,
            r_resp_fn=lambda burst_idx, beat_idx, addr: 3,
        )
        pcie_source2 = stream.Endpoint([("data", 128)])
        pcie_sink2 = stream.Endpoint([("data", 128)])
        dut2 = VRAMDMAAXIBridge(m_axi=axi2, pcie_source=pcie_source2, pcie_sink=pcie_sink2)
        source2 = _StreamSource(pcie_source2, [], seed=94)
        sink2 = _StreamSink(pcie_sink2, seed=95)
        model2.set_bytes(0x2000, payload)

        def tb_c2h_err():
            yield from _write_xfer_cfg(dut2, "c2h", 0x2000, len(payload))
            yield from dut2.c2h_ctrl.write(1)
            done, err = yield from _poll_idle(dut2.c2h_status, max_cycles=2000)
            self.assertEqual((done, err), (1, 1))
            for _ in range(4):
                self.assertEqual((yield dut2.c2h_status.fields.err), 1)
                yield

        run_simulation(dut2, [tb_c2h_err(), model2.proc(), source2.proc(), sink2.proc()])
        self.assertEqual(model2.errors, [])
        self.assertEqual([entry["resp"] for entry in model2.r_log], [3, 3])


if __name__ == "__main__":
    unittest.main()
