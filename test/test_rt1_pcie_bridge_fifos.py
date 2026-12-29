#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""RT1 / RW-1.2c tests for `VRAMDMAAXIBridge` parameterized synchronous-read BRAM FIFOs.

Covers:
  - Fixed 128-bit `data_width` contract and parameterized `address_width`, `id_width`,
    `vram_bytes`, `fifo_depth`, `h2c_fifo_depth`, `c2h_fifo_depth`, and `fifo_ram_style`.
  - Synchronous-read BRAM FIFO enforcement (`SyncFIFO(..., buffered=True)` / `AsyncFIFOBuffered`,
    programmatic `async_read == False` assertion, negative guards rejecting async-read FIFOs
    or unbuffered AsyncFIFO tagged with `ram_style="block"`).
  - Exact CSR name/order/offset/bit-field parity (`BAR0 0x5800..0x5824`) vs native `VRAMDMABridge`.
  - Bounded (`<= 2000` cycles) Migen simulations reusing `test/harness/axi4_mig_responder.py`:
    16 B alignment, 4 KiB splitting, `<= 256` beat cap, 1-beat & multi-burst buffered-FIFO
    drain, heavy backpressure, out-of-range rejection, sticky `BRESP`/`RRESP` errors, `BVALID`
    ordering, and H2C/C2H abort/drain with clean post-abort recovery.
  - Mandatory elaborated Verilog audit (`migen.fhdl.verilog.convert`) proving `(* ram_style = "block" *)`
    is emitted on the 128-bit FIFO storage arrays with 0 combinational async reads, plus `xvlog`
    syntax verification when Vivado is available on `PATH`/`LITEX_ENV_VIVADO`.
"""

from __future__ import annotations

import os
import random
import re
import shutil
import subprocess
import unittest

from migen import *
from migen.fhdl import verilog
from migen.genlib import fifo as migen_fifo

from litex.soc.interconnect import stream
from litex.soc.interconnect.axi.axi_full import AXIInterface
from litex.soc.integration.export import MockCSRRegion, get_csr_csv
from litedram.common import LiteDRAMNativePort

from litenpu.common import get_build_dir, get_tool_env
from litenpu.soc import VRAMDMAAXIBridge, VRAMDMABridge
from litenpu.soc.pcie_bridge import (
    _apply_fifo_ram_style,
    _assert_sync_read_bram_fifo,
    _collect_module_memories,
)
from test.harness.axi4_mig_responder import (
    AXI_RESP_DECERR,
    AXI_RESP_SLVERR,
    AXI4ResponderConfig,
    ChannelBackpressure,
    ErrorInjectionRule,
    MigenAXI4MIGResponder,
)


# Helpers ------------------------------------------------------------------------------------------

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

_MAX_BOUNDED_CYCLES = 2000


def _csr_csv_registers(bridge) -> dict[str, tuple[int, int, str]]:
    text = get_csr_csv(
        csr_regions={"vram_dma": MockCSRRegion(0x5800, bridge.get_csrs(sort=True), 32)},
        constants={},
        mem_regions={},
    )
    regs: dict[str, tuple[int, int, str]] = {}
    for line in text.splitlines():
        if line.startswith("csr_register,"):
            _, name, addr, size, access = line.split(",")
            regs[name] = (int(addr, 16), int(size, 0), access)
    return regs


def _beats_from_bytes(data: bytes, beat_bytes: int = 16) -> list[int]:
    assert len(data) % beat_bytes == 0
    return [
        int.from_bytes(data[i:i + beat_bytes], "little")
        for i in range(0, len(data), beat_bytes)
    ]


def _write_xfer_cfg(bridge, direction: str, base: int, length: int):
    lo = getattr(bridge, f"{direction}_base_lo")
    hi = getattr(bridge, f"{direction}_base_hi")
    ln = getattr(bridge, f"{direction}_length")
    yield lo.storage.eq(base & 0xFFFFFFFF)
    yield hi.storage.eq((base >> 32) & 0xFFFFFFFF)
    yield ln.storage.eq(length & 0xFFFFFFFF)


def _poll_idle(status_csr, max_cycles: int = 1500):
    yield
    for _ in range(max_cycles):
        busy = yield status_csr.fields.busy
        done = yield status_csr.fields.done
        err = yield status_csr.fields.err
        if not busy:
            return int(done), int(err)
        yield
    raise AssertionError(f"Timed out waiting for VRAMDMAAXIBridge idle within {max_cycles} cycles.")


class _BoundedStreamSource:
    """PCIe H2C stream source holding beats stable until handshake (supports dynamic re-arm)."""

    def __init__(self, endpoint, beats=(), *, stall_prob: float = 0.0, seed: int = 1):
        self.ep = endpoint
        self.beats = [int(b) for b in beats]
        self.idx = 0
        self.stall_prob = float(stall_prob)
        self.rng = random.Random(seed)
        self.sent = 0
        self.stalls = 0
        self.enabled = True
        self._driving = False

    def reset_beats(self, beats) -> None:
        self.beats = [int(b) for b in beats]
        self.idx = 0
        self._driving = False

    @passive
    def proc(self):
        ep = self.ep
        while True:
            if (not self.enabled) or self.idx >= len(self.beats):
                self._driving = False
                yield ep.valid.eq(0)
                yield
                continue
            if not self._driving:
                if self.stall_prob > 0.0 and self.rng.random() < self.stall_prob:
                    yield ep.valid.eq(0)
                    yield
                    continue
                self._driving = True
                yield ep.valid.eq(1)
                yield ep.data.eq(self.beats[self.idx])
            yield
            ready = yield ep.ready
            if self._driving and ready:
                self.idx += 1
                self.sent += 1
                self._driving = False
            elif self._driving:
                self.stalls += 1


class _BoundedStreamSink:
    """PCIe C2H stream sink capturing `(data, first, last)` handshakes with optional stalls."""

    def __init__(self, endpoint, *, stall_prob: float = 0.0, seed: int = 2, ready_enabled: bool = True):
        self.ep = endpoint
        self.stall_prob = float(stall_prob)
        self.rng = random.Random(seed)
        self.ready_enabled = bool(ready_enabled)
        self.captured: list[tuple[int, int, int]] = []
        self.stalls = 0

    @passive
    def proc(self):
        ep = self.ep
        while True:
            ready = 1 if (self.ready_enabled and self.rng.random() >= self.stall_prob) else 0
            yield ep.ready.eq(ready)
            yield
            valid = yield ep.valid
            if valid and ready:
                self.captured.append((int((yield ep.data)), int((yield ep.first)), int((yield ep.last))))
            elif valid and not ready:
                self.stalls += 1


def _bridge_ios(dut: VRAMDMAAXIBridge) -> set[Signal]:
    ios: set[Signal] = set()
    for ep in (
        dut.m_axi.aw,
        dut.m_axi.w,
        dut.m_axi.b,
        dut.m_axi.ar,
        dut.m_axi.r,
        dut.h2c_sink,
        dut.c2h_source,
    ):
        ios.update(ep.flatten())
    for csr in dut.get_csrs(sort=True):
        for attr in ("storage", "status", "re", "we", "r", "w"):
            sig = getattr(csr, attr, None)
            if isinstance(sig, Signal):
                ios.add(sig)
    return ios


def _audit_verilog_sync_bram_reads(verilog_text: str) -> dict[str, dict[str, int]]:
    """Audit elaborated Verilog for `(* ram_style = "block" *)` arrays and synchronous-only reads.

    Returns `{mem_name: {"width": int, "depth": int, "sync_writes": int, "sync_reads": int}}`.
    Raises `AssertionError` if any `(* ram_style = "block" *)` array has a combinational
    (`assign ... = <mem>[...]` or `always @(*)`) read or any access outside `always @(posedge ...)`.
    """
    lines = verilog_text.splitlines()
    decl_re = re.compile(
        r'\(\*\s*ram_style\s*=\s*"block"\s*\*\)\s*reg\s*\[(\d+):(\d+)\]\s*([A-Za-z_][A-Za-z0-9_]*)\s*\[(\d+):(\d+)\]\s*;'
    )

    bram_arrays: dict[str, dict[str, int]] = {}
    decl_lines: dict[int, str] = {}
    for lineno, raw in enumerate(lines, 1):
        m = decl_re.search(raw)
        if m:
            hi, lo, name, d0, d1 = int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4)), int(m.group(5))
            width = abs(hi - lo) + 1
            depth = abs(d1 - d0) + 1
            bram_arrays[name] = {
                "width": width,
                "depth": depth,
                "decl_line": lineno,
                "sync_writes": 0,
                "sync_reads": 0,
            }
            decl_lines[lineno] = name

    if not bram_arrays:
        raise AssertionError('No `(* ram_style = "block" *) reg [...] <name>[...];` arrays found in Verilog.')

    # Walk Verilog lines tracking whether we are inside a clocked `always @(posedge ...)` block.
    in_clocked_always = False
    in_comb_always = False
    block_depth = 0
    awaiting_single_stmt = False

    posedge_re = re.compile(r"\balways\s*@\s*\(\s*posedge\b")
    comb_always_re = re.compile(r"\balways\s*@\s*\(\s*\*\s*\)")
    begin_re = re.compile(r"\bbegin\b")
    end_re = re.compile(r"\bend\b")

    mem_patterns = {
        name: re.compile(rf"\b{re.escape(name)}\s*\[")
        for name in bram_arrays
    }
    assign_re = re.compile(r"^\s*assign\b")

    for lineno, raw in enumerate(lines, 1):
        # Strip // line comments before lexical inspection.
        code = raw.split("//", 1)[0]
        stripped = code.strip()
        if not stripped:
            continue

        if posedge_re.search(code):
            in_clocked_always = True
            in_comb_always = False
            n_begin = len(begin_re.findall(code))
            n_end = len(end_re.findall(code))
            block_depth = n_begin - n_end
            awaiting_single_stmt = (n_begin == 0)
        elif comb_always_re.search(code):
            in_clocked_always = False
            in_comb_always = True
            n_begin = len(begin_re.findall(code))
            n_end = len(end_re.findall(code))
            block_depth = n_begin - n_end
            awaiting_single_stmt = (n_begin == 0)
        else:
            if in_clocked_always or in_comb_always:
                n_begin = len(begin_re.findall(code))
                n_end = len(end_re.findall(code))
                if awaiting_single_stmt and n_begin > 0:
                    awaiting_single_stmt = False
                block_depth += n_begin - n_end

        if lineno not in decl_lines:
            for name, pat in mem_patterns.items():
                if not pat.search(code):
                    continue
                if assign_re.search(code) or in_comb_always or (not in_clocked_always):
                    raise AssertionError(
                        f"Combinational/async access to BRAM array `{name}` at line {lineno}: {raw.strip()}"
                    )
                # Classify synchronous write (`<name>[...] <= ...`) vs synchronous read (`... <= ... <name>[...]`).
                if "<=" in code:
                    lhs, rhs = code.split("<=", 1)
                    if pat.search(lhs):
                        bram_arrays[name]["sync_writes"] += 1
                    if pat.search(rhs):
                        bram_arrays[name]["sync_reads"] += 1
                else:
                    raise AssertionError(
                        f"Non-registered access to BRAM array `{name}` at line {lineno}: {raw.strip()}"
                    )

        if (in_clocked_always or in_comb_always) and (not awaiting_single_stmt) and block_depth <= 0:
            in_clocked_always = False
            in_comb_always = False
            block_depth = 0
        elif awaiting_single_stmt and stripped.endswith(";") and not (posedge_re.search(code) or comb_always_re.search(code)):
            in_clocked_always = False
            in_comb_always = False
            awaiting_single_stmt = False

    return bram_arrays


# Test Suite ---------------------------------------------------------------------------------------

class TestRT1PcieBridgeFifos(unittest.TestCase):
    def test_parameter_validation_and_sync_bram_guards(self) -> None:
        # 1. Fixed 128-bit data_width contract (must reject anything != 128).
        for bad_dw in (32, 64, 96, 256, 512, 0, -128, True, False):
            with self.assertRaises(ValueError, msg=f"data_width={bad_dw} must be rejected"):
                VRAMDMAAXIBridge(data_width=bad_dw)

        axi256 = AXIInterface(data_width=256, address_width=48, addressing="byte", version="axi4")
        with self.assertRaises(ValueError):
            VRAMDMAAXIBridge(m_axi=axi256)

        # 2. Invalid address_width / id_width / fifo_depth / fifo_ram_style / vram_bytes.
        for bad_aw in (11, 65):
            with self.assertRaises(ValueError):
                VRAMDMAAXIBridge(address_width=bad_aw)
        for bad_id in (0, -1, True):
            with self.assertRaises(ValueError):
                VRAMDMAAXIBridge(id_width=bad_id)
        for bad_depth in (0, -4, True, False):
            with self.assertRaises(ValueError):
                VRAMDMAAXIBridge(fifo_depth=bad_depth)
        with self.assertRaises(ValueError):
            VRAMDMAAXIBridge(fifo_depth=32, h2c_fifo_depth=0)
        with self.assertRaises(ValueError):
            VRAMDMAAXIBridge(fifo_depth=32, c2h_fifo_depth=-2)
        with self.assertRaises(ValueError):
            VRAMDMAAXIBridge(fifo_depth=1, fifo_ram_style="block")
        for bad_style in ("ultra", "lutram", "", None, 123):
            with self.assertRaises(ValueError, msg=f"fifo_ram_style={bad_style!r} must be rejected"):
                VRAMDMAAXIBridge(fifo_depth=32, fifo_ram_style=bad_style)
        with self.assertRaises(ValueError):
            VRAMDMAAXIBridge(vram_bytes=-1)

        # 3. Clean parameterization of address_width (12..64), id_width, vram_bytes, asymmetric FIFO depths.
        for aw in (12, 32, 48, 64):
            b = VRAMDMAAXIBridge(
                address_width=aw,
                id_width=4,
                vram_bytes=0x1000,
                h2c_fifo_depth=64,
                c2h_fifo_depth=32,
                fifo_ram_style="auto",
            )
            self.assertEqual(b.data_width, 128)
            self.assertEqual(b.address_width, aw)
            self.assertEqual(b.id_width, 4)
            self.assertEqual(b.h2c_fifo_depth, 64)
            self.assertEqual(b.c2h_fifo_depth, 32)
            self.assertTrue(b.h2c_fifo_buffered)
            self.assertTrue(b.c2h_fifo_buffered)
            self.assertEqual(b.h2c_fifo_ram_style, "block")
            self.assertEqual(b.c2h_fifo_ram_style, "block")

        # 4. Auto threshold vs explicit "block" / "distributed" policy.
        b_small_auto = VRAMDMAAXIBridge(fifo_depth=16, fifo_ram_style="auto")
        self.assertFalse(b_small_auto.h2c_fifo_buffered)
        self.assertFalse(b_small_auto.c2h_fifo_buffered)
        self.assertEqual(b_small_auto.h2c_fifo_ram_style, "auto")
        for mem in _collect_module_memories(b_small_auto.h2c_fifo) + _collect_module_memories(b_small_auto.c2h_fifo):
            self.assertNotIn(("ram_style", "block"), getattr(mem, "attr", set()))

        b_small_block = VRAMDMAAXIBridge(fifo_depth=8, fifo_ram_style="block")
        self.assertTrue(b_small_block.h2c_fifo_buffered)
        self.assertTrue(b_small_block.c2h_fifo_buffered)
        self.assertEqual(b_small_block.h2c_fifo_ram_style, "block")
        self.assertEqual(b_small_block.c2h_fifo_ram_style, "block")
        for fifo_mod in (b_small_block.h2c_fifo, b_small_block.c2h_fifo):
            mems = _assert_sync_read_bram_fifo(fifo_mod)
            self.assertEqual(len(mems), 1)
            self.assertIn(("ram_style", "block"), mems[0].attr)
            for p in mems[0].ports:
                if p.dat_r is not None:
                    self.assertFalse(p.async_read)

        b_dist = VRAMDMAAXIBridge(fifo_depth=32, fifo_ram_style="distributed")
        self.assertFalse(b_dist.h2c_fifo_buffered)
        self.assertEqual(b_dist.h2c_fifo_ram_style, "distributed")
        for mem in _collect_module_memories(b_dist.h2c_fifo):
            self.assertIn(("ram_style", "distributed"), mem.attr)

        # 5. Negative guard tests: MUST reject async_read=True or unbuffered SyncFIFO/AsyncFIFO with "block".
        with self.assertRaises(ValueError):
            _apply_fifo_ram_style(stream.SyncFIFO([("data", 128)], depth=32, buffered=False), "block")
        with self.assertRaises(ValueError):
            _apply_fifo_ram_style(
                ResetInserter()(stream.SyncFIFO([("data", 128)], depth=64, buffered=False)),
                "block",
            )
        with self.assertRaises(ValueError):
            _apply_fifo_ram_style(migen_fifo.SyncFIFO(128, 32, fwft=True), "block")
        with self.assertRaises(ValueError):
            _apply_fifo_ram_style(stream.AsyncFIFO([("data", 128)], depth=32, buffered=False), "block")
        with self.assertRaises(ValueError):
            _apply_fifo_ram_style(migen_fifo.AsyncFIFO(128, 32), "block")

        async_mem = Memory(128, 32)
        async_mem.get_port(write_capable=True)
        async_mem.get_port(async_read=True)
        with self.assertRaises(ValueError):
            _apply_fifo_ram_style(async_mem, "block")

        with self.assertRaises(ValueError):
            _apply_fifo_ram_style(Module(), "block")

        # 6. Positive guard checks for both buffered SyncFIFO and AsyncFIFOBuffered.
        sync_buf = ResetInserter()(stream.SyncFIFO([("data", 128)], depth=32, buffered=True))
        tagged_sync = _apply_fifo_ram_style(sync_buf, "block")
        self.assertEqual(len(tagged_sync), 1)
        self.assertIn(("ram_style", "block"), tagged_sync[0].attr)

        async_buf = stream.AsyncFIFO([("data", 128)], depth=32, buffered=True)
        tagged_async = _apply_fifo_ram_style(async_buf, "block")
        self.assertEqual(len(tagged_async), 1)
        self.assertIn(("ram_style", "block"), tagged_async[0].attr)

    def test_csr_layout_offset_parity_with_bram_fifos(self) -> None:
        native = VRAMDMABridge(dram_port=LiteDRAMNativePort("both", 16, 128))
        regs_native = _csr_csv_registers(native)
        csrs_native = native.get_csrs(sort=True)

        configs = [
            dict(fifo_depth=32, fifo_ram_style="auto"),
            dict(fifo_depth=64, fifo_ram_style="block"),
            dict(fifo_depth=16, fifo_ram_style="block"),
            dict(h2c_fifo_depth=64, c2h_fifo_depth=32, fifo_ram_style="block"),
        ]
        expected_regs = {
            f"vram_dma_{name}": (0x5800 + 4 * idx, 1, "ro" if name.endswith("status") else "rw")
            for idx, name in enumerate(_VDMA_REGS)
        }
        self.assertEqual(regs_native, expected_regs)

        for cfg in configs:
            bridge = VRAMDMAAXIBridge(**cfg)
            self.assertEqual(_csr_csv_registers(bridge), regs_native, f"CSR offset mismatch for {cfg}")
            csrs_axi = bridge.get_csrs(sort=True)
            self.assertEqual(
                [(c.name, c.size, type(c).__name__) for c in csrs_axi],
                [(c.name, c.size, type(c).__name__) for c in csrs_native],
            )
            for c_nat, c_axi in zip(csrs_native, csrs_axi):
                if hasattr(c_nat, "fields"):
                    self.assertEqual(
                        [(f.name, f.offset, f.size, f.pulse, f.access) for f in c_axi.fields.fields],
                        [(f.name, f.offset, f.size, f.pulse, f.access) for f in c_nat.fields.fields],
                    )

    def test_h2c_c2h_16b_4k_split_256beat_cap_bram_32_and_64(self) -> None:
        for fifo_depth, style in ((32, "auto"), (64, "block")):
            with self.subTest(fifo_depth=fifo_depth, fifo_ram_style=style):
                axi = AXIInterface(data_width=128, address_width=48, addressing="byte", id_width=1, version="axi4")
                pcie_source = stream.Endpoint([("data", 128)])
                pcie_sink = stream.Endpoint([("data", 128)])
                dut = VRAMDMAAXIBridge(
                    m_axi=axi,
                    pcie_source=pcie_source,
                    pcie_sink=pcie_sink,
                    fifo_depth=fifo_depth,
                    fifo_ram_style=style,
                    vram_bytes=0x1_0000,
                )
                self.assertTrue(dut.h2c_fifo_buffered)
                self.assertTrue(dut.c2h_fifo_buffered)
                self.assertEqual(dut.h2c_fifo_ram_style, "block")
                self.assertEqual(dut.c2h_fifo_ram_style, "block")

                cfg = AXI4ResponderConfig(
                    addr_width=48,
                    mem_addr_bits=31,
                    data_width=128,
                    id_width=1,
                    vram_bytes=0x1_0000,
                    max_rd_outstanding=4,
                    max_wr_outstanding=4,
                    read_latency=1,
                    write_b_latency=1,
                    allow_narrow_bursts=False,
                    require_full_beat_alignment=True,
                    max_cycles=_MAX_BOUNDED_CYCLES,
                    enforce_cycle_cap=True,
                )
                resp = MigenAXI4MIGResponder(axi, cfg)

                # Base 0x0FE0 (2 beats before 0x1000), length 0x1040 (260 beats = 2 + 256 + 2):
                # exercises 16B alignment, dual 4KiB page splits, and exact 256-beat (AxLEN=255) cap.
                base = 0x0FE0
                length = 0x1040
                payload = bytes(((i * 31 + 17) ^ (i >> 3)) & 0xFF for i in range(length))
                beats = _beats_from_bytes(payload)

                # Also test a 1-beat (16 B) transfer immediately after to verify buffered output register drain.
                base1 = 0x3000
                payload1 = bytes((0xA0 + i) & 0xFF for i in range(16))
                beats1 = _beats_from_bytes(payload1)

                resp.mem.write_bytes(base - 16, b"\xEE" * 16)
                resp.mem.write_bytes(base + length, b"\xDD" * 16)

                src = _BoundedStreamSource(pcie_source, beats + beats1, seed=101 + fifo_depth)
                snk = _BoundedStreamSink(pcie_sink, seed=201 + fifo_depth)

                def tb():
                    # 1. Multi-4KiB 260-beat H2C + C2H.
                    yield from _write_xfer_cfg(dut, "h2c", base, length)
                    yield from dut.h2c_ctrl.write(1)
                    done, err = yield from _poll_idle(dut.h2c_status, max_cycles=1000)
                    self.assertEqual((done, err), (1, 0))

                    yield from _write_xfer_cfg(dut, "c2h", base, length)
                    yield from dut.c2h_ctrl.write(1)
                    done, err = yield from _poll_idle(dut.c2h_status, max_cycles=1000)
                    self.assertEqual((done, err), (1, 0))

                    # 2. Immediate back-to-back 1-beat H2C + C2H.
                    yield from _write_xfer_cfg(dut, "h2c", base1, 16)
                    yield from dut.h2c_ctrl.write(1)
                    done, err = yield from _poll_idle(dut.h2c_status, max_cycles=200)
                    self.assertEqual((done, err), (1, 0))

                    yield from _write_xfer_cfg(dut, "c2h", base1, 16)
                    yield from dut.c2h_ctrl.write(1)
                    done, err = yield from _poll_idle(dut.c2h_status, max_cycles=200)
                    self.assertEqual((done, err), (1, 0))

                run_simulation(dut, [tb(), resp.generator(), src.proc(), snk.proc()])
                resp.responder.assert_clean_and_drained()
                self.assertLessEqual(resp.cycles, _MAX_BOUNDED_CYCLES)

                expected_bursts = [(0x0FE0, 1), (0x1000, 255), (0x2000, 1), (0x3000, 0)]
                self.assertEqual(
                    [(e["addr"], e["len"]) for e in resp.responder.aw_log],
                    expected_bursts,
                )
                self.assertEqual(
                    [(e["addr"], e["len"]) for e in resp.responder.ar_log],
                    expected_bursts,
                )
                self.assertEqual(resp.mem.read_bytes(base, length), payload)
                self.assertEqual(resp.mem.read_bytes(base - 16, 16), b"\xEE" * 16)
                self.assertEqual(resp.mem.read_bytes(base + length, 16), b"\xDD" * 16)
                self.assertEqual(resp.mem.read_bytes(base1, 16), payload1)

                self.assertEqual(len(snk.captured), len(beats) + 1)
                c2h_main = snk.captured[:len(beats)]
                self.assertEqual(
                    b"".join(d.to_bytes(16, "little") for d, _, _ in c2h_main),
                    payload,
                )
                self.assertEqual([f for _, f, _ in c2h_main], [1] + [0] * (len(beats) - 1))
                self.assertEqual([l for _, _, l in c2h_main], [0] * (len(beats) - 1) + [1])
                d1, f1, l1 = snk.captured[-1]
                self.assertEqual(d1.to_bytes(16, "little"), payload1)
                self.assertEqual((f1, l1), (1, 1))

    def test_heavy_backpressure_bvalid_ordering_and_c2h_buffered_drain_bram_64(self) -> None:
        # Subcase A: Heavy randomized backpressure on all 5 AXI channels + both PCIe streams.
        axi = AXIInterface(data_width=128, address_width=48, addressing="byte", id_width=1, version="axi4")
        pcie_source = stream.Endpoint([("data", 128)])
        pcie_sink = stream.Endpoint([("data", 128)])
        dut = VRAMDMAAXIBridge(
            m_axi=axi,
            pcie_source=pcie_source,
            pcie_sink=pcie_sink,
            fifo_depth=64,
            fifo_ram_style="block",
            vram_bytes=0x1_0000,
        )
        cfg = AXI4ResponderConfig(
            addr_width=48,
            mem_addr_bits=31,
            data_width=128,
            id_width=1,
            vram_bytes=0x1_0000,
            max_rd_outstanding=4,
            max_wr_outstanding=4,
            read_latency=2,
            write_b_latency=3,
            allow_narrow_bursts=False,
            require_full_beat_alignment=True,
            backpressure=ChannelBackpressure.random(seed=42, ready_prob=0.55),
            max_cycles=_MAX_BOUNDED_CYCLES,
            enforce_cycle_cap=True,
        )
        resp = MigenAXI4MIGResponder(axi, cfg)

        base = 0x0F60  # 10 beats before 0x1000.
        length = 0x2A0  # 42 beats = 10 + 32 beats across 4 KiB boundary.
        payload = bytes((i * 19 + 5) & 0xFF for i in range(length))
        beats = _beats_from_bytes(payload)
        src = _BoundedStreamSource(pcie_source, beats, stall_prob=0.35, seed=301)
        snk = _BoundedStreamSink(pcie_sink, stall_prob=0.45, seed=302)

        def tb_bp():
            yield from _write_xfer_cfg(dut, "h2c", base, length)
            yield from dut.h2c_ctrl.write(1)
            done, err = yield from _poll_idle(dut.h2c_status, max_cycles=900)
            self.assertEqual((done, err), (1, 0))

            yield from _write_xfer_cfg(dut, "c2h", base, length)
            yield from dut.c2h_ctrl.write(1)
            done, err = yield from _poll_idle(dut.c2h_status, max_cycles=900)
            self.assertEqual((done, err), (1, 0))

        run_simulation(dut, [tb_bp(), resp.generator(), src.proc(), snk.proc()])
        resp.responder.assert_clean_and_drained()
        self.assertLessEqual(resp.cycles, _MAX_BOUNDED_CYCLES)
        self.assertEqual(resp.mem.read_bytes(base, length), payload)
        self.assertEqual(
            b"".join(d.to_bytes(16, "little") for d, _, _ in snk.captured),
            payload,
        )
        self.assertEqual([(e["addr"], e["len"]) for e in resp.responder.aw_log], [(0x0F60, 9), (0x1000, 31)])
        self.assertEqual([(e["addr"], e["len"]) for e in resp.responder.ar_log], [(0x0F60, 9), (0x1000, 31)])
        self.assertGreater(src.stalls, 0)
        self.assertGreater(snk.stalls, 0)

        # Subcase B: H2C done waits strictly for BVALID (long write_b_latency) AND C2H done waits
        # strictly until buffered output register beats are consumed by stalled PCIe sink.
        axi2 = AXIInterface(data_width=128, address_width=48, addressing="byte", id_width=1, version="axi4")
        src_ep2 = stream.Endpoint([("data", 128)])
        snk_ep2 = stream.Endpoint([("data", 128)])
        dut2 = VRAMDMAAXIBridge(
            m_axi=axi2,
            pcie_source=src_ep2,
            pcie_sink=snk_ep2,
            fifo_depth=64,
            fifo_ram_style="block",
            vram_bytes=0x1_0000,
        )
        cfg2 = AXI4ResponderConfig(
            addr_width=48,
            mem_addr_bits=31,
            data_width=128,
            id_width=1,
            vram_bytes=0x1_0000,
            read_latency=1,
            write_b_latency=30,
            allow_narrow_bursts=False,
            require_full_beat_alignment=True,
            max_cycles=_MAX_BOUNDED_CYCLES,
            enforce_cycle_cap=True,
        )
        resp2 = MigenAXI4MIGResponder(axi2, cfg2)
        payload2 = bytes((i * 11 + 3) & 0xFF for i in range(0x80))  # 8 beats
        beats2 = _beats_from_bytes(payload2)
        src2 = _BoundedStreamSource(src_ep2, beats2, seed=310)
        snk2 = _BoundedStreamSink(snk_ep2, ready_enabled=False, seed=311)

        def tb_drain():
            # H2C: all 8 W beats finish long before delayed BVALID arrives.
            yield from _write_xfer_cfg(dut2, "h2c", 0x2000, len(payload2))
            yield from dut2.h2c_ctrl.write(1)
            for _ in range(200):
                if len(resp2.responder.w_log) == len(beats2):
                    break
                yield
            self.assertEqual(len(resp2.responder.w_log), len(beats2))
            self.assertEqual(len(resp2.responder.b_log), 0)
            for _ in range(10):
                self.assertEqual((yield dut2.h2c_status.fields.busy), 1)
                self.assertEqual((yield dut2.h2c_status.fields.done), 0)
                yield
            done, err = yield from _poll_idle(dut2.h2c_status, max_cycles=300)
            self.assertEqual((done, err), (1, 0))
            self.assertEqual(len(resp2.responder.b_log), 1)

            # C2H: sink is stalled until ALL 8 R beats have landed in c2h_fifo (incl. buffered output reg).
            yield from _write_xfer_cfg(dut2, "c2h", 0x2000, len(payload2))
            yield from dut2.c2h_ctrl.write(1)
            for _ in range(200):
                if len(resp2.responder.r_log) == len(beats2) and resp2.in_flight == 0:
                    break
                yield
            self.assertEqual(len(resp2.responder.r_log), len(beats2))
            self.assertEqual(resp2.in_flight, 0)
            # Beats are now buffered solely inside SyncFIFOBuffered (SRAM + output reg): done MUST be 0!
            for _ in range(10):
                self.assertEqual((yield dut2.c2h_status.fields.busy), 1)
                self.assertEqual((yield dut2.c2h_status.fields.done), 0)
                self.assertEqual((yield dut2.c2h_source.valid), 1)
                yield
            self.assertEqual(len(snk2.captured), 0)
            snk2.ready_enabled = True
            done, err = yield from _poll_idle(dut2.c2h_status, max_cycles=300)
            self.assertEqual((done, err), (1, 0))

        run_simulation(dut2, [tb_drain(), resp2.generator(), src2.proc(), snk2.proc()])
        resp2.responder.assert_clean_and_drained()
        self.assertLessEqual(resp2.cycles, _MAX_BOUNDED_CYCLES)
        self.assertEqual(
            b"".join(d.to_bytes(16, "little") for d, _, _ in snk2.captured),
            payload2,
        )

    def test_oob_rejection_and_sticky_bresp_rresp_errors_bram_64(self) -> None:
        # 1. Out-of-range, unaligned, zero-length rejection without issuing AXI transactions.
        axi = AXIInterface(data_width=128, address_width=48, addressing="byte", id_width=1, version="axi4")
        dut = VRAMDMAAXIBridge(m_axi=axi, fifo_depth=64, fifo_ram_style="block", vram_bytes=0x4000)
        cfg = AXI4ResponderConfig(
            addr_width=48,
            mem_addr_bits=31,
            data_width=128,
            vram_bytes=0x4000,
            max_cycles=_MAX_BOUNDED_CYCLES,
            enforce_cycle_cap=True,
        )
        resp = MigenAXI4MIGResponder(axi, cfg)

        invalid_cases = [
            (0x1008, 0x10),           # unaligned base
            (0x1000, 0x18),           # unaligned length
            (0x1000, 0x0),            # zero length
            (0x3FF0, 0x20),           # end > vram_bytes
            (0x4000, 0x10),           # base == vram_bytes
            (1 << 48, 0x10),          # above 48-bit AXI space
        ]

        def tb_oob():
            for direction in ("h2c", "c2h"):
                ctrl = getattr(dut, f"{direction}_ctrl")
                status = getattr(dut, f"{direction}_status")
                for base, length in invalid_cases:
                    yield from _write_xfer_cfg(dut, direction, base, length)
                    yield from ctrl.write(1)
                    yield
                    done, err = yield from _poll_idle(status, max_cycles=50)
                    self.assertEqual((done, err), (0, 1))
                yield from ctrl.write(2)
                yield
                self.assertEqual((yield status.fields.err), 0)

        run_simulation(dut, [tb_oob(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertEqual(resp.responder.aw_log, [])
        self.assertEqual(resp.responder.ar_log, [])
        self.assertLessEqual(resp.cycles, _MAX_BOUNDED_CYCLES)

        # 2. Sticky BRESP (SLVERR on burst 0, OKAY on burst 1) and sticky RRESP (DECERR on burst 0 beat 1).
        axi_e = AXIInterface(data_width=128, address_width=48, addressing="byte", id_width=1, version="axi4")
        src_ep = stream.Endpoint([("data", 128)])
        snk_ep = stream.Endpoint([("data", 128)])
        dut_e = VRAMDMAAXIBridge(
            m_axi=axi_e,
            pcie_source=src_ep,
            pcie_sink=snk_ep,
            fifo_depth=64,
            fifo_ram_style="block",
            vram_bytes=0x1_0000,
        )
        cfg_e = AXI4ResponderConfig(
            addr_width=48,
            mem_addr_bits=31,
            data_width=128,
            vram_bytes=0x1_0000,
            allow_narrow_bursts=False,
            require_full_beat_alignment=True,
            b_error_rules=(ErrorInjectionRule(resp=AXI_RESP_SLVERR, tx_index=0),),
            r_error_rules=(ErrorInjectionRule(resp=AXI_RESP_DECERR, tx_index=0, beat_idx=1),),
            max_cycles=_MAX_BOUNDED_CYCLES,
            enforce_cycle_cap=True,
        )
        resp_e = MigenAXI4MIGResponder(axi_e, cfg_e)

        # 2 bursts across 0x1000: burst 0 (2 beats @ 0x0FE0) errors, burst 1 (2 beats @ 0x1000) is OKAY.
        payload_e = bytes((i * 7 + 1) & 0xFF for i in range(0x40))
        src_e = _BoundedStreamSource(src_ep, _beats_from_bytes(payload_e), seed=401)
        snk_e = _BoundedStreamSink(snk_ep, seed=402)

        def tb_sticky():
            yield from _write_xfer_cfg(dut_e, "h2c", 0x0FE0, len(payload_e))
            yield from dut_e.h2c_ctrl.write(1)
            done, err = yield from _poll_idle(dut_e.h2c_status, max_cycles=400)
            self.assertEqual((done, err), (1, 1))
            for _ in range(4):
                self.assertEqual((yield dut_e.h2c_status.fields.err), 1)
                yield
            yield from dut_e.h2c_ctrl.write(2)
            yield
            self.assertEqual((yield dut_e.h2c_status.fields.err), 0)

            yield from _write_xfer_cfg(dut_e, "c2h", 0x0FE0, len(payload_e))
            yield from dut_e.c2h_ctrl.write(1)
            done, err = yield from _poll_idle(dut_e.c2h_status, max_cycles=400)
            self.assertEqual((done, err), (1, 1))
            for _ in range(4):
                self.assertEqual((yield dut_e.c2h_status.fields.err), 1)
                yield
            yield from dut_e.c2h_ctrl.write(2)
            yield
            self.assertEqual((yield dut_e.c2h_status.fields.err), 0)

        run_simulation(dut_e, [tb_sticky(), resp_e.generator(), src_e.proc(), snk_e.proc()])
        resp_e.responder.assert_clean_and_drained()
        self.assertLessEqual(resp_e.cycles, _MAX_BOUNDED_CYCLES)
        self.assertEqual([b["resp"] for b in resp_e.responder.b_log], [AXI_RESP_SLVERR, 0])
        self.assertEqual([r["resp"] for r in resp_e.responder.r_log], [0, AXI_RESP_DECERR, 0, 0])

    def test_abort_drain_and_post_abort_recovery_bram_64(self) -> None:
        # 1. H2C abort mid-burst with buffered beats in BRAM FIFO -> zero-strobe drain + clean recovery.
        axi_h = AXIInterface(data_width=128, address_width=48, addressing="byte", id_width=1, version="axi4")
        src_ep_h = stream.Endpoint([("data", 128)])
        snk_ep_h = stream.Endpoint([("data", 128)])
        dut_h = VRAMDMAAXIBridge(
            m_axi=axi_h,
            pcie_source=src_ep_h,
            pcie_sink=snk_ep_h,
            fifo_depth=64,
            fifo_ram_style="block",
            vram_bytes=0x1_0000,
        )
        cfg_h = AXI4ResponderConfig(
            addr_width=48,
            mem_addr_bits=31,
            data_width=128,
            vram_bytes=0x1_0000,
            write_b_latency=4,
            allow_narrow_bursts=False,
            require_full_beat_alignment=True,
            backpressure=ChannelBackpressure.periodic(on_cycles=1, off_cycles=2),
            max_cycles=_MAX_BOUNDED_CYCLES,
            enforce_cycle_cap=True,
        )
        resp_h = MigenAXI4MIGResponder(axi_h, cfg_h)
        resp_h.mem.write_bytes(0x1000, b"\x5A" * 0x40)

        abort_beats = [0xBAD0_0000_0000_0000 | i for i in range(64)]
        fresh_payload = bytes((0x40 + i) & 0xFF for i in range(0x40))  # 4 beats
        fresh_beats = _beats_from_bytes(fresh_payload)
        src_h = _BoundedStreamSource(src_ep_h, abort_beats, seed=501)

        def tb_h2c_abort():
            # First burst is 16 beats @ 0x0F00..0x0FFF; total length 0x400 (64 beats -> 2 bursts).
            yield from _write_xfer_cfg(dut_h, "h2c", 0x0F00, 0x400)
            yield from dut_h.h2c_ctrl.write(1)
            for _ in range(300):
                if len(resp_h.responder.w_log) >= 4:
                    break
                yield
            self.assertGreaterEqual(len(resp_h.responder.w_log), 4)
            # Trigger abort while h2c_fifo holds buffered beats.
            yield from dut_h.h2c_ctrl.write(2)
            yield
            done, err = yield from _poll_idle(dut_h.h2c_status, max_cycles=400)
            self.assertEqual((done, err), (0, 0))
            self.assertEqual((yield dut_h.h2c_fifo.level), 0)
            self.assertEqual((yield dut_h.h2c_fifo.source.valid), 0)

            # Reset PCIe host source ring and immediately launch a fresh H2C transfer to 0x2000:
            # zero stale buffered beats from the aborted BRAM FIFO may leak into the fresh transfer.
            src_h.reset_beats(fresh_beats)
            yield from _write_xfer_cfg(dut_h, "h2c", 0x2000, len(fresh_payload))
            yield from dut_h.h2c_ctrl.write(1)
            done, err = yield from _poll_idle(dut_h.h2c_status, max_cycles=400)
            self.assertEqual((done, err), (1, 0))

        run_simulation(dut_h, [tb_h2c_abort(), resp_h.generator(), src_h.proc()])
        resp_h.responder.assert_clean_and_drained()
        self.assertLessEqual(resp_h.cycles, _MAX_BOUNDED_CYCLES)
        self.assertEqual(len(resp_h.responder.aw_log), 2)
        self.assertEqual(resp_h.responder.aw_log[0]["addr"], 0x0F00)
        self.assertEqual(resp_h.responder.aw_log[1]["addr"], 0x2000)
        self.assertTrue(any(w["strb"] == 0 for w in resp_h.responder.w_log[:16]))
        self.assertEqual(resp_h.mem.read_bytes(0x1000, 0x40), b"\x5A" * 0x40)
        self.assertEqual(resp_h.mem.read_bytes(0x2000, len(fresh_payload)), fresh_payload)

        # 2. C2H abort mid-burst while c2h_fifo output register is occupied -> full R drain + clean recovery.
        axi_c = AXIInterface(data_width=128, address_width=48, addressing="byte", id_width=1, version="axi4")
        src_ep_c = stream.Endpoint([("data", 128)])
        snk_ep_c = stream.Endpoint([("data", 128)])
        dut_c = VRAMDMAAXIBridge(
            m_axi=axi_c,
            pcie_source=src_ep_c,
            pcie_sink=snk_ep_c,
            fifo_depth=64,
            fifo_ram_style="block",
            vram_bytes=0x1_0000,
        )
        cfg_c = AXI4ResponderConfig(
            addr_width=48,
            mem_addr_bits=31,
            data_width=128,
            vram_bytes=0x1_0000,
            read_latency=2,
            allow_narrow_bursts=False,
            require_full_beat_alignment=True,
            backpressure=ChannelBackpressure.periodic(on_cycles=1, off_cycles=1),
            max_cycles=_MAX_BOUNDED_CYCLES,
            enforce_cycle_cap=True,
        )
        resp_c = MigenAXI4MIGResponder(axi_c, cfg_c)
        resp_c.mem.write_bytes(0x0F00, bytes((0xC0 + (i & 0x3F)) for i in range(0x400)))
        fresh_c2h = bytes((0x10 + i * 3) & 0xFF for i in range(0x40))  # 4 beats
        resp_c.mem.write_bytes(0x3000, fresh_c2h)
        snk_c = _BoundedStreamSink(snk_ep_c, ready_enabled=False, seed=502)

        def tb_c2h_abort():
            yield from _write_xfer_cfg(dut_c, "c2h", 0x0F00, 0x400)
            yield from dut_c.c2h_ctrl.write(1)
            # Keep sink stalled until at least 4 R beats arrive and c2h_source.valid == 1 (output reg occupied).
            for _ in range(300):
                if len(resp_c.responder.r_log) >= 4 and (yield dut_c.c2h_source.valid):
                    break
                yield
            self.assertGreaterEqual(len(resp_c.responder.r_log), 4)
            self.assertEqual((yield dut_c.c2h_source.valid), 1)
            self.assertEqual(len(snk_c.captured), 0)

            # Abort while beats are buffered in SyncFIFOBuffered AND in flight on AXI R.
            yield from dut_c.c2h_ctrl.write(2)
            yield
            done, err = yield from _poll_idle(dut_c.c2h_status, max_cycles=400)
            self.assertEqual((done, err), (0, 0))
            self.assertEqual(len(snk_c.captured), 0)
            self.assertEqual((yield dut_c.c2h_fifo.level), 0)
            self.assertEqual((yield dut_c.c2h_fifo.source.valid), 0)

            # Enable sink and run a fresh C2H transfer from 0x3000: zero stale beats allowed!
            snk_c.ready_enabled = True
            yield from _write_xfer_cfg(dut_c, "c2h", 0x3000, len(fresh_c2h))
            yield from dut_c.c2h_ctrl.write(1)
            done, err = yield from _poll_idle(dut_c.c2h_status, max_cycles=400)
            self.assertEqual((done, err), (1, 0))

        run_simulation(dut_c, [tb_c2h_abort(), resp_c.generator(), snk_c.proc()])
        resp_c.responder.assert_clean_and_drained()
        self.assertLessEqual(resp_c.cycles, _MAX_BOUNDED_CYCLES)
        self.assertEqual(len(resp_c.responder.ar_log), 2)
        self.assertEqual(resp_c.responder.ar_log[0]["addr"], 0x0F00)
        self.assertEqual(resp_c.responder.ar_log[1]["addr"], 0x3000)
        self.assertEqual(len(snk_c.captured), 4)
        self.assertEqual(
            b"".join(d.to_bytes(16, "little") for d, _, _ in snk_c.captured),
            fresh_c2h,
        )
        self.assertEqual([f for _, f, _ in snk_c.captured], [1, 0, 0, 0])
        self.assertEqual([l for _, _, l in snk_c.captured], [0, 0, 0, 1])

    def test_elaborated_verilog_sync_read_bram_audit_and_xvlog(self) -> None:
        # 1. Negative self-test: audit helper MUST reject an async read on a ram_style="block" array.
        bad_verilog = (
            '(* ram_style = "block" *) reg [129:0] bad_mem[0:63];\n'
            "assign rdport_dat_r = bad_mem[rdport_adr];\n"
        )
        with self.assertRaises(AssertionError):
            _audit_verilog_sync_bram_reads(bad_verilog)

        # 2. Audit elaborated Verilog for both (fifo_depth=64, "block") and default (fifo_depth=32, "auto").
        out_dir = get_build_dir("verify", "rt1", "verilog_audit")
        out_dir.mkdir(parents=True, exist_ok=True)
        written_files: list[str] = []

        for fifo_depth, style, mod_name in (
            (64, "block", "vram_dma_axi_bridge_bram64"),
            (32, "auto", "vram_dma_axi_bridge_auto32"),
        ):
            with self.subTest(fifo_depth=fifo_depth, fifo_ram_style=style):
                dut = VRAMDMAAXIBridge(fifo_depth=fifo_depth, fifo_ram_style=style)
                v_text = str(verilog.convert(dut, ios=_bridge_ios(dut), name=mod_name))
                bram_info = _audit_verilog_sync_bram_reads(v_text)

                # Exactly 2 128-bit (+2 framing bits = 130-bit) BRAM storage arrays: H2C and C2H.
                self.assertEqual(len(bram_info), 2, f"Expected 2 BRAM FIFO arrays, got {bram_info}")
                for mem_name, info in bram_info.items():
                    self.assertGreaterEqual(info["width"], 128, f"{mem_name} width < 128")
                    self.assertEqual(info["depth"], fifo_depth, f"{mem_name} depth != {fifo_depth}")
                    self.assertGreaterEqual(info["sync_writes"], 1, f"{mem_name} missing sync write")
                    self.assertGreaterEqual(info["sync_reads"], 1, f"{mem_name} missing sync read")

                v_path = out_dir / f"{mod_name}.v"
                v_path.write_text(v_text, encoding="utf-8")
                written_files.append(str(v_path))

        # 3. Optional `xvlog` syntax verification when Vivado is available via environment.
        env = get_tool_env(include_vivado=True)
        xvlog = shutil.which("xvlog", path=env.get("PATH"))
        if xvlog is not None:
            for idx, v_file in enumerate(written_files):
                work_dir = out_dir / f"xsim_work_{idx}"
                work_dir.mkdir(parents=True, exist_ok=True)
                res = subprocess.run(
                    [xvlog, "--nolog", "-work", f"rt1_audit_{idx}", v_file],
                    cwd=str(work_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    res.returncode,
                    0,
                    f"xvlog failed on {os.path.basename(v_file)}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
                )


if __name__ == "__main__":
    unittest.main()
