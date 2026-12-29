#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage RT1 (RW-1.1a + RW-1.1b) bounded verification for `targets/_rk_xcku5p_mig.py`.

Covers ADR-0025A frozen contracts for `MIGAXIAdapter` and `MIGFairAXIInterconnect`:
  1. Depth 1 (single-outstanding fallback), depth 4 (default), and depth 8 (RW-1.1b)
     same-ID multi-outstanding reads and writes with strict in-order R/B completion,
     heavy random backpressure, narrow bursts (`AxiNarrowBurst=true`), and latency hiding.
  2. Mixed valid + out-of-range 48->31-bit `RESP_DECERR` transactions interleaved in
     flight without overtaking, truncation, or leaking OOB requests to MIG.
  3. Clean `abort` / `drain` / synchronous `soft_reset` recovery with zero hung counters.
  4. Mandatory 2-core (`core0`, `core1`) + PCIe `vram_dma` + `cpu_mem_bridge`
     anti-starvation burst-quantum fairness (`burst_quantum=8`) vs unthrottled (`0`)
     contention using `BurstQuantumFairnessMonitor`.
  5. Elaborated Verilog checks (`migen.fhdl.verilog.convert`): zero combinational
     `VALID <-> READY` loops, zero async-read `(* ram_style = "block" *)` arrays, and
     `xvlog` syntax verification when Vivado `xvlog` is on `PATH`.

All Migen simulations stay strictly bounded (`<= 2000` cycles via `AXI4ResponderConfig`).
Target helpers are loaded via `runpy` (never `import litenpu.targets`).
"""

from __future__ import annotations

import ast
import importlib.util
import re
import runpy
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from test.harness.axi4_mig_responder import (
    AXI4ProtocolMonitor,
    AXI4ResponderConfig,
    AXICycleSignals,
    ARSignals,
    AWSignals,
    AXI_BURST_INCR,
    AXI_RESP_DECERR,
    AXI_RESP_OKAY,
    BSignals,
    BackpressureSchedule,
    BurstQuantumFairnessMonitor,
    ChannelBackpressure,
    MigenAXI4MIGResponder,
    RSignals,
    SparseByteMemory,
    WSignals,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_MIG_HELPER_PATH = _REPO_ROOT / "targets" / "_rk_xcku5p_mig.py"

_HELPER_CACHE = None


def _has_migen_and_litex() -> bool:
    try:
        return (
            importlib.util.find_spec("migen") is not None
            and importlib.util.find_spec("litex") is not None
        )
    except (ModuleNotFoundError, ImportError, ValueError):
        return False


def _helper() -> dict:
    global _HELPER_CACHE
    if _HELPER_CACHE is None:
        _HELPER_CACHE = runpy.run_path(str(_MIG_HELPER_PATH))
    return _HELPER_CACHE


def _word_pattern(tag: int, beat: int) -> int:
    """Deterministic unique 256-bit word per `(tag, beat)` for exact in-order verification."""
    w = 0
    for lane in range(8):
        val = ((tag * 0x10001 + beat * 0x101 + lane * 0x11 + 0xA5) & 0xFFFFFFFF)
        w |= val << (32 * lane)
    return w


def _attach_s_axi_monitor(s_axi, monitor: AXI4ProtocolMonitor, abort_sig=None):
    """Return a `@passive` Migen generator observing all 5 channels of `s_axi`."""
    from migen import passive

    @passive
    def _mon_gen():
        while True:
            yield
            sig = AXICycleSignals(
                ar=ARSignals(
                    valid=int((yield s_axi.ar.valid)),
                    ready=int((yield s_axi.ar.ready)),
                    addr=int((yield s_axi.ar.addr)),
                    len=int((yield s_axi.ar.len)),
                    size=int((yield s_axi.ar.size)),
                    burst=int((yield s_axi.ar.burst)),
                    id=int((yield s_axi.ar.id)),
                ),
                r=RSignals(
                    valid=int((yield s_axi.r.valid)),
                    ready=int((yield s_axi.r.ready)),
                    data=int((yield s_axi.r.data)),
                    resp=int((yield s_axi.r.resp)),
                    last=int((yield s_axi.r.last)),
                    id=int((yield s_axi.r.id)),
                ),
                aw=AWSignals(
                    valid=int((yield s_axi.aw.valid)),
                    ready=int((yield s_axi.aw.ready)),
                    addr=int((yield s_axi.aw.addr)),
                    len=int((yield s_axi.aw.len)),
                    size=int((yield s_axi.aw.size)),
                    burst=int((yield s_axi.aw.burst)),
                    id=int((yield s_axi.aw.id)),
                ),
                w=WSignals(
                    valid=int((yield s_axi.w.valid)),
                    ready=int((yield s_axi.w.ready)),
                    data=int((yield s_axi.w.data)),
                    strb=int((yield s_axi.w.strb)),
                    last=int((yield s_axi.w.last)),
                ),
                b=BSignals(
                    valid=int((yield s_axi.b.valid)),
                    ready=int((yield s_axi.b.ready)),
                    resp=int((yield s_axi.b.resp)),
                    id=int((yield s_axi.b.id)),
                ),
                abort=bool((yield abort_sig)) if abort_sig is not None else False,
            )
            monitor.observe_cycle(sig)

    return _mon_gen()


def _drive_pipelined_axi_master(
    axi,
    *,
    ar_cmds: list[tuple[int, int, int, int]] = (),
    aw_cmds: list[tuple[int, int, int, int]] = (),
    w_beats: list[tuple[int, int, int]] = (),
    r_ready_sched: BackpressureSchedule | None = None,
    b_ready_sched: BackpressureSchedule | None = None,
    w_valid_sched: BackpressureSchedule | None = None,
    ar_start_cycle: int = 0,
    aw_start_cycle: int = 0,
    w_start_cycle: int = 0,
    expected_r_beats: int = 0,
    expected_b_count: int = 0,
    max_cycles: int = 1800,
    results: dict | None = None,
):
    """Pipelined multi-outstanding AXI4 master generator preserving strict VALID stability.

    `ar_cmds` / `aw_cmds` entries: `(addr, beats, size, axid)`.
    `w_beats` entries: `(data, strb, last)`.
    """
    ar_q = list(ar_cmds)
    aw_q = list(aw_cmds)
    w_q = list(w_beats)

    r_sched = r_ready_sched.clone() if r_ready_sched is not None else BackpressureSchedule("always_ready")
    b_sched = b_ready_sched.clone() if b_ready_sched is not None else BackpressureSchedule("always_ready")
    w_sched = w_valid_sched.clone() if w_valid_sched is not None else BackpressureSchedule("always_ready")

    r_rx: list[tuple[int, int, int, int]] = []
    b_rx: list[tuple[int, int]] = []
    ar_cycles: list[int] = []
    aw_cycles: list[int] = []

    w_presenting = False
    w_cur = None

    # Initialize outputs to idle.
    yield axi.ar.valid.eq(0)
    yield axi.aw.valid.eq(0)
    yield axi.w.valid.eq(0)
    yield axi.r.ready.eq(0)
    yield axi.b.ready.eq(0)

    cycle = 0
    while cycle < max_cycles:
        ar_valid_now = 1 if (ar_q and cycle >= ar_start_cycle) else 0
        if ar_valid_now:
            addr, beats, size, arid = ar_q[0]
            yield axi.ar.valid.eq(1)
            yield axi.ar.addr.eq(addr)
            yield axi.ar.len.eq(beats - 1)
            yield axi.ar.size.eq(size)
            yield axi.ar.burst.eq(AXI_BURST_INCR)
            yield axi.ar.id.eq(arid)
        else:
            yield axi.ar.valid.eq(0)

        aw_valid_now = 1 if (aw_q and cycle >= aw_start_cycle) else 0
        if aw_valid_now:
            addr, beats, size, awid = aw_q[0]
            yield axi.aw.valid.eq(1)
            yield axi.aw.addr.eq(addr)
            yield axi.aw.len.eq(beats - 1)
            yield axi.aw.size.eq(size)
            yield axi.aw.burst.eq(AXI_BURST_INCR)
            yield axi.aw.id.eq(awid)
        else:
            yield axi.aw.valid.eq(0)

        # W channel holds VALID/payload strictly stable once asserted.
        if (not w_presenting) and w_q and cycle >= w_start_cycle and w_sched.next_allow(cycle):
            w_cur = w_q[0]
            w_presenting = True
        if w_presenting:
            wdata, wstrb, wlast = w_cur
            yield axi.w.valid.eq(1)
            yield axi.w.data.eq(wdata)
            yield axi.w.strb.eq(wstrb)
            yield axi.w.last.eq(wlast)
        else:
            yield axi.w.valid.eq(0)

        r_rdy_now = 1 if r_sched.next_allow(cycle) else 0
        b_rdy_now = 1 if b_sched.next_allow(cycle) else 0
        yield axi.r.ready.eq(r_rdy_now)
        yield axi.b.ready.eq(b_rdy_now)

        yield

        if ar_valid_now and int((yield axi.ar.ready)):
            ar_q.pop(0)
            ar_cycles.append(cycle)

        if aw_valid_now and int((yield axi.aw.ready)):
            aw_q.pop(0)
            aw_cycles.append(cycle)

        if w_presenting and int((yield axi.w.ready)):
            w_q.pop(0)
            w_presenting = False
            w_cur = None

        if r_rdy_now and int((yield axi.r.valid)):
            r_rx.append((
                int((yield axi.r.data)),
                int((yield axi.r.resp)),
                int((yield axi.r.last)),
                int((yield axi.r.id)),
            ))

        if b_rdy_now and int((yield axi.b.valid)):
            b_rx.append((
                int((yield axi.b.resp)),
                int((yield axi.b.id)),
            ))

        cycle += 1
        if (
            not ar_q
            and not aw_q
            and not w_q
            and not w_presenting
            and len(r_rx) >= expected_r_beats
            and len(b_rx) >= expected_b_count
        ):
            break

    yield axi.ar.valid.eq(0)
    yield axi.aw.valid.eq(0)
    yield axi.w.valid.eq(0)
    yield axi.r.ready.eq(0)
    yield axi.b.ready.eq(0)

    if results is not None:
        results["cycles"] = cycle
        results["r_rx"] = r_rx
        results["b_rx"] = b_rx
        results["ar_cycles"] = ar_cycles
        results["aw_cycles"] = aw_cycles
        results["remaining"] = (len(ar_q), len(aw_q), len(w_q))


def _analyze_verilog_for_comb_loops_and_bram(verilog: str) -> dict:
    """Static verification of elaborated Verilog for RW-1.1 / ADR-0025A RTL invariants.

    Checks:
      1. Zero async-read `(* ram_style = "block" *)` memory arrays.
      2. Zero combinational `VALID <-> READY` cycles across continuous `assign` and
         combinational `always @(*)` blocks.
    """
    # 1. Check for `(* ram_style = "block" *)` arrays and verify none have async reads.
    block_ram_arrays = re.findall(
        r'\(\*\s*ram_style\s*=\s*"block"\s*\*\)\s*reg\s+\[[^\]]+\]\s+(\w+)\s*\[[^\]]+\]',
        verilog,
    )
    async_block_reads = []
    if block_ram_arrays:
        # Remove clocked always @(posedge ...) blocks so only comb context remains.
        comb_only = re.sub(r"always\s*@\s*\(\s*posedge\b[\s\S]*?(?=\n(?:always|assign|endmodule))", "", verilog)
        for arr in block_ram_arrays:
            if re.search(rf"\b{re.escape(arr)}\s*\[", comb_only):
                async_block_reads.append(arr)

    # 2. Build combinational dependency graph from `assign lhs = rhs;` and `always @(*)`.
    deps: dict[str, set[str]] = {}
    ident_re = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
    kw = {
        "if", "else", "case", "endcase", "begin", "end", "default", "assign",
        "wire", "reg", "input", "output", "inout", "always", "posedge", "negedge",
        "module", "endmodule", "localparam", "parameter", "integer", "for",
    }

    for m in re.finditer(r"^\s*assign\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[[^\]]+\])?\s*=\s*([^;]+);", verilog, re.M):
        lhs, rhs = m.group(1), m.group(2)
        rhs_ids = {t for t in ident_re.findall(rhs) if t not in kw and not t[0].isdigit()}
        deps.setdefault(lhs, set()).update(rhs_ids)

    # Parse `always @(*)` blocks emitted by Migen.
    always_comb_blocks = re.finditer(
        r"always\s*@\s*\(\*\)\s*begin([\s\S]*?)^\s*end\b", verilog, re.M
    )
    for blk in always_comb_blocks:
        body = blk.group(1)
        # Track active condition identifiers on simple nested if/else stack.
        cond_stack: list[set[str]] = []
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("//"):
                continue
            m_if = re.match(r"(?:else\s+)?if\s*\((.+)\)\s*(?:begin)?$", line)
            if m_if:
                c_ids = {t for t in ident_re.findall(m_if.group(1)) if t not in kw}
                cond_stack.append(c_ids)
                continue
            if line == "end":
                if cond_stack:
                    cond_stack.pop()
                continue
            m_asg = re.match(r"([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[[^\]]+\])?\s*=\s*([^;]+);", line)
            if m_asg:
                lhs, rhs = m_asg.group(1), m_asg.group(2)
                rhs_ids = {t for t in ident_re.findall(rhs) if t not in kw}
                for c_ids in cond_stack:
                    rhs_ids |= c_ids
                rhs_ids.discard(lhs)
                deps.setdefault(lhs, set()).update(rhs_ids)

    # Detect any directed cycle in the combinational dependency graph (Tarjan / DFS).
    color: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    cycles_found: list[list[str]] = []
    stack: list[str] = []

    for node in sorted(deps.keys()):
        if color.get(node, 0) != 0:
            continue
        # Iterative DFS to avoid recursion limits on larger modules.
        dfs_stack: list[tuple[str, list[str], int]] = [(node, sorted(deps.get(node, ())), 0)]
        color[node] = 1
        stack.append(node)
        while dfs_stack:
            cur, nbrs, idx = dfs_stack[-1]
            if idx < len(nbrs):
                dfs_stack[-1] = (cur, nbrs, idx + 1)
                nxt = nbrs[idx]
                if nxt not in deps:
                    continue
                st = color.get(nxt, 0)
                if st == 1:
                    pos = stack.index(nxt)
                    cycles_found.append(stack[pos:] + [nxt])
                elif st == 0:
                    color[nxt] = 1
                    stack.append(nxt)
                    dfs_stack.append((nxt, sorted(deps.get(nxt, ())), 0))
            else:
                dfs_stack.pop()
                stack.pop()
                color[cur] = 2

    # Also specifically check direct/transitive VALID <-> READY coupling across handshake ports.
    handshake_cycles = [
        cyc for cyc in cycles_found
        if any(("valid" in s or "ready" in s) for s in cyc)
    ]

    return {
        "block_ram_arrays": block_ram_arrays,
        "async_block_reads": async_block_reads,
        "comb_cycles": cycles_found,
        "handshake_cycles": handshake_cycles,
        "comb_nodes": len(deps),
    }


@unittest.skipUnless(_has_migen_and_litex(), "migen / litex not available in current Python environment")
class TestRT1MIGMultiOutstandingAndFairness(unittest.TestCase):
    def _build_adapter_dut(self, *, max_rd: int = 4, max_wr: int = 4):
        from migen import Module, Signal
        from litex.soc.interconnect.axi import AXIInterface

        MIGAXIAdapter = _helper()["MIGAXIAdapter"]

        class AdapterDut(Module):
            def __init__(self):
                self.s_axi = AXIInterface(
                    data_width=256, address_width=48, id_width=1, addressing="byte", version="axi4"
                )
                self.m_axi = AXIInterface(
                    data_width=256, address_width=31, id_width=1, addressing="byte", version="axi4"
                )
                self.abort = Signal()
                self.submodules.adapter = MIGAXIAdapter(
                    self.s_axi,
                    self.m_axi,
                    max_outstanding_reads=max_rd,
                    max_outstanding_writes=max_wr,
                    abort=self.abort,
                )

        return AdapterDut()

    def test_01_parameter_validation_and_defaults(self):
        from litex.soc.interconnect.axi import AXIInterface

        h = _helper()
        MIGAXIAdapter = h["MIGAXIAdapter"]
        MIGFairAXIInterconnect = h["MIGFairAXIInterconnect"]

        s = AXIInterface(data_width=256, address_width=48, id_width=1, version="axi4")
        m = AXIInterface(data_width=256, address_width=31, id_width=1, version="axi4")
        default_adapter = MIGAXIAdapter(s, m)
        self.assertEqual(default_adapter.max_outstanding_reads, 4)
        self.assertEqual(default_adapter.max_outstanding_writes, 4)

        for bad in (0, -1, 17, True, False, "4"):
            with self.assertRaises(ValueError):
                MIGAXIAdapter(s, m, max_outstanding_reads=bad)
            with self.assertRaises(ValueError):
                MIGAXIAdapter(s, m, max_outstanding_writes=bad)

        m0 = AXIInterface(data_width=256, address_width=48, id_width=1, version="axi4")
        sl = AXIInterface(data_width=256, address_width=48, id_width=1, version="axi4")
        fair = MIGFairAXIInterconnect([m0], [(lambda _a: 1, sl)], clock_domain="sys")
        self.assertEqual(fair.burst_quantum, 8)

        for bad_q in (-1, 17, True, "8"):
            with self.assertRaises(ValueError):
                MIGFairAXIInterconnect([m0], [(lambda _a: 1, sl)], burst_quantum=bad_q, clock_domain="sys")

        with self.assertRaises(ValueError):
            MIGFairAXIInterconnect([], [(lambda _a: 1, sl)], clock_domain="sys")

    def test_02_multi_outstanding_reads_depth_1_4_8_and_throughput(self):
        from migen import run_simulation

        # Prepare deterministic backing memory for 16 two-beat (64B) bursts.
        num_bursts = 16
        beats_per_burst = 2
        read_latency = 12
        init_mem = SparseByteMemory()
        ar_cmds = []
        expected_words = []
        for idx in range(num_bursts):
            addr = 0x10000 + idx * 0x80
            arid = 0  # Same-ID stress (AxiIDWidth=1)
            ar_cmds.append((addr, beats_per_burst, 5, arid))
            for b in range(beats_per_burst):
                w = _word_pattern(idx + 1, b)
                init_mem.write_word(addr + b * 32, w, (1 << 32) - 1, 32)
                expected_words.append((w, AXI_RESP_OKAY, 1 if b == beats_per_burst - 1 else 0, arid))

        cycle_by_depth: dict[int, int] = {}
        max_obs_by_depth: dict[int, int] = {}

        for depth in (1, 4, 8):
            dut = self._build_adapter_dut(max_rd=depth, max_wr=depth)
            m_cfg = AXI4ResponderConfig(
                addr_width=31,
                mem_addr_bits=31,
                data_width=256,
                id_width=1,
                max_rd_outstanding=depth,
                max_wr_outstanding=depth,
                read_latency=read_latency,
                write_b_latency=2,
                max_cycles=1200,
            )
            s_cfg = AXI4ResponderConfig(
                addr_width=48,
                mem_addr_bits=31,
                data_width=256,
                id_width=1,
                max_rd_outstanding=depth,
                max_wr_outstanding=depth,
                max_cycles=1200,
            )
            m_resp = MigenAXI4MIGResponder(dut.m_axi, m_cfg, mem=init_mem.clone(), monitor_ref_mem=True)
            s_mon = AXI4ProtocolMonitor(s_cfg, ref_mem=init_mem.clone())

            res: dict = {}

            def tb():
                yield from _drive_pipelined_axi_master(
                    dut.s_axi,
                    ar_cmds=ar_cmds,
                    expected_r_beats=len(expected_words),
                    max_cycles=1100,
                    results=res,
                )
                yield
                self.assertEqual(int((yield dut.adapter.rd_inflight)), 0)
                self.assertEqual(int((yield dut.adapter.drained)), 1)

            run_simulation(
                dut,
                [tb(), m_resp.generator(), _attach_s_axi_monitor(dut.s_axi, s_mon)],
                clocks={"sys": 10},
            )

            m_resp.responder.assert_clean_and_drained()
            s_mon.assert_clean(check_drained=True)
            self.assertEqual(res["remaining"], (0, 0, 0))
            self.assertEqual(res["r_rx"], expected_words)
            self.assertEqual(len(m_resp.responder.in_range_ar_log), num_bursts)
            self.assertEqual(m_resp.responder.max_rd_outstanding_observed, depth)
            cycle_by_depth[depth] = res["cycles"]
            max_obs_by_depth[depth] = m_resp.responder.max_rd_outstanding_observed

        # Verify strict latency-hiding speedup: depth 8 <= depth 4 < depth 1.
        self.assertLess(
            cycle_by_depth[4],
            cycle_by_depth[1],
            f"depth=4 ({cycle_by_depth[4]} cyc) must beat depth=1 ({cycle_by_depth[1]} cyc)",
        )
        self.assertLessEqual(
            cycle_by_depth[8],
            cycle_by_depth[4],
            f"depth=8 ({cycle_by_depth[8]} cyc) should match or beat depth=4 ({cycle_by_depth[4]} cyc)",
        )
        self.assertGreater(
            cycle_by_depth[1] / cycle_by_depth[4],
            1.8,
            f"Expected >=1.8x latency-hiding speedup at depth=4 (cycles={cycle_by_depth})",
        )

    def test_03_multi_outstanding_writes_depth_1_4_8_narrow_and_backpressure(self):
        from migen import run_simulation

        # Mix of 256-bit full bursts (size=5) and narrow bursts (size=4 16B, size=2 4B)
        # to verify AxiNarrowBurst=true + multi-outstanding AW/W/B with heavy random backpressure.
        num_writes = 12
        aw_cmds = []
        w_beats = []
        expected_mem = SparseByteMemory()
        expected_b = []
        for idx in range(num_writes):
            if idx % 3 == 0:
                # 2-beat full 256-bit burst
                addr = 0x20000 + idx * 0x100
                beats, size, awid = 2, 5, idx & 1
                aw_cmds.append((addr, beats, size, awid))
                for b in range(beats):
                    w = _word_pattern(100 + idx, b)
                    strb = (1 << 32) - 1
                    w_beats.append((w, strb, 1 if b == beats - 1 else 0))
                    expected_mem.write_word(addr + b * 32, w, strb, 32)
            elif idx % 3 == 1:
                # 2-beat narrow 128-bit burst (size=4, 16B/beat; PCIe host DMA profile)
                addr = 0x20000 + idx * 0x100
                beats, size, awid = 2, 4, idx & 1
                aw_cmds.append((addr, beats, size, awid))
                for b in range(beats):
                    w = _word_pattern(200 + idx, b)
                    strb = 0x0000FFFF if (b % 2 == 0) else 0xFFFF0000
                    w_beats.append((w, strb, 1 if b == beats - 1 else 0))
                    expected_mem.write_word(addr + b * 16, w, strb, 32)
            else:
                # 1-beat narrow 32-bit write (size=2, 4B; CPU Wishbone bridge profile)
                addr = 0x20000 + idx * 0x100 + 4
                beats, size, awid = 1, 2, idx & 1
                aw_cmds.append((addr, beats, size, awid))
                w = _word_pattern(300 + idx, 0)
                strb = 0x000000F0
                w_beats.append((w, strb, 1))
                expected_mem.write_word(addr, w, strb, 32)
            expected_b.append((AXI_RESP_OKAY, awid))

        for depth in (1, 4, 8):
            dut = self._build_adapter_dut(max_rd=depth, max_wr=depth)
            m_cfg = AXI4ResponderConfig(
                addr_width=31,
                mem_addr_bits=31,
                data_width=256,
                id_width=1,
                max_rd_outstanding=depth,
                max_wr_outstanding=depth,
                read_latency=4,
                write_b_latency=5,
                allow_narrow_bursts=True,
                backpressure=ChannelBackpressure.random(seed=40 + depth, ready_prob=0.6),
                max_cycles=1500,
            )
            s_cfg = AXI4ResponderConfig(
                addr_width=48,
                mem_addr_bits=31,
                data_width=256,
                id_width=1,
                max_rd_outstanding=depth,
                max_wr_outstanding=depth,
                allow_narrow_bursts=True,
                max_cycles=1500,
            )
            m_resp = MigenAXI4MIGResponder(dut.m_axi, m_cfg, monitor_ref_mem=True)
            s_mon = AXI4ProtocolMonitor(s_cfg)
            res: dict = {}

            def tb():
                yield from _drive_pipelined_axi_master(
                    dut.s_axi,
                    aw_cmds=aw_cmds,
                    w_beats=w_beats,
                    b_ready_sched=BackpressureSchedule("random", ready_prob=0.55, seed=90 + depth),
                    w_valid_sched=BackpressureSchedule("random", ready_prob=0.70, seed=120 + depth),
                    expected_b_count=num_writes,
                    max_cycles=1400,
                    results=res,
                )
                yield
                self.assertEqual(int((yield dut.adapter.wr_inflight)), 0)
                self.assertEqual(int((yield dut.adapter.drained)), 1)

            run_simulation(
                dut,
                [tb(), m_resp.generator(), _attach_s_axi_monitor(dut.s_axi, s_mon)],
                clocks={"sys": 10},
            )

            m_resp.responder.assert_clean_and_drained()
            s_mon.assert_clean(check_drained=True)
            self.assertEqual(res["b_rx"], expected_b)
            self.assertEqual(len(m_resp.responder.in_range_aw_log), num_writes)
            if depth == 1:
                self.assertEqual(m_resp.responder.max_wr_outstanding_observed, 1)
            elif depth == 4:
                self.assertGreaterEqual(m_resp.responder.max_wr_outstanding_observed, 3)
            else:
                self.assertGreaterEqual(m_resp.responder.max_wr_outstanding_observed, 5)

            # Verify exact written bytes in backing memory.
            for idx in range(num_writes):
                base = 0x20000 + idx * 0x100
                self.assertEqual(m_resp.mem.read_bytes(base, 64), expected_mem.read_bytes(base, 64))

    def test_04_heavy_random_backpressure_concurrent_rw_depth_4_and_8(self):
        from migen import run_simulation

        init_mem = SparseByteMemory()
        ar_cmds = []
        expected_r = []
        for idx in range(10):
            addr = 0x30000 + idx * 0x80
            beats = 2
            ar_cmds.append((addr, beats, 5, 0))
            for b in range(beats):
                w = _word_pattern(500 + idx, b)
                init_mem.write_word(addr + b * 32, w, (1 << 32) - 1, 32)
                expected_r.append((w, AXI_RESP_OKAY, 1 if b == beats - 1 else 0, 0))

        aw_cmds = []
        w_beats = []
        expected_b = []
        for idx in range(10):
            addr = 0x40000 + idx * 0x80
            beats = 2
            aw_cmds.append((addr, beats, 5, 0))
            for b in range(beats):
                w_beats.append((_word_pattern(600 + idx, b), (1 << 32) - 1, 1 if b == beats - 1 else 0))
            expected_b.append((AXI_RESP_OKAY, 0))

        for depth in (4, 8):
            dut = self._build_adapter_dut(max_rd=depth, max_wr=depth)
            m_cfg = AXI4ResponderConfig(
                addr_width=31,
                mem_addr_bits=31,
                data_width=256,
                id_width=1,
                max_rd_outstanding=depth,
                max_wr_outstanding=depth,
                read_latency=6,
                write_b_latency=4,
                backpressure=ChannelBackpressure.random(seed=200 + depth, ready_prob=0.45),
                max_cycles=1600,
            )
            s_cfg = AXI4ResponderConfig(
                addr_width=48,
                mem_addr_bits=31,
                data_width=256,
                id_width=1,
                max_rd_outstanding=depth,
                max_wr_outstanding=depth,
                max_cycles=1600,
            )
            m_resp = MigenAXI4MIGResponder(dut.m_axi, m_cfg, mem=init_mem.clone(), monitor_ref_mem=True)
            s_mon = AXI4ProtocolMonitor(s_cfg, ref_mem=init_mem.clone())
            res: dict = {}

            def tb():
                yield from _drive_pipelined_axi_master(
                    dut.s_axi,
                    ar_cmds=ar_cmds,
                    aw_cmds=aw_cmds,
                    w_beats=w_beats,
                    r_ready_sched=BackpressureSchedule("random", ready_prob=0.5, seed=300 + depth),
                    b_ready_sched=BackpressureSchedule("random", ready_prob=0.5, seed=350 + depth),
                    w_valid_sched=BackpressureSchedule("random", ready_prob=0.6, seed=400 + depth),
                    expected_r_beats=len(expected_r),
                    expected_b_count=len(expected_b),
                    max_cycles=1500,
                    results=res,
                )
                yield
                self.assertEqual(int((yield dut.adapter.drained)), 1)

            run_simulation(
                dut,
                [tb(), m_resp.generator(), _attach_s_axi_monitor(dut.s_axi, s_mon)],
                clocks={"sys": 10},
            )
            m_resp.responder.assert_clean_and_drained()
            s_mon.assert_clean(check_drained=True)
            self.assertEqual(res["r_rx"], expected_r)
            self.assertEqual(res["b_rx"], expected_b)

    def test_05_mixed_valid_and_oob_interleaved_in_flight(self):
        from migen import run_simulation

        # Exact boundary: 0x7FFF_FFC0 and 0x7FFF_FFE0 are the highest valid 32B beats of 31-bit
        # (2 GiB) MIG (disjoint addresses for concurrent read/write); 0x8000_0000 (bit 31 set)
        # and (1 << 47) are out-of-range -> RESP_DECERR.
        init_mem = SparseByteMemory()
        valid_rd_addrs = [
            (0x0000_1000, 2, 0),       # VALID_RD #0 (len=1)
            (0x0000_2000, 3, 0),       # VALID_RD #2 (len=2)
            (0x7FFF_FFC0, 1, 1),       # VALID_RD #4 (top 2GiB boundary, len=0, id=1)
        ]
        for tag, (addr, beats, _arid) in enumerate(valid_rd_addrs):
            for b in range(beats):
                init_mem.write_word(addr + b * 32, _word_pattern(700 + tag, b), (1 << 32) - 1, 32)

        # Interleaved read stream: [OOB_LEAD, VALID_0, OOB_MID(len=3), VALID_2, OOB_HI(len=0), VALID_TOP]
        ar_cmds = [
            ((1 << 31) | 0x20, 2, 5, 1),    # OOB leading (2 beats, id=1)
            (0x0000_1000,      2, 5, 0),    # VALID #0 (2 beats, id=0)
            ((1 << 31) | 0x80, 4, 5, 0),    # OOB middle (len=3 -> 4 beats, id=0)
            (0x0000_2000,      3, 5, 0),    # VALID #2 (3 beats, id=0)
            ((1 << 47) | 0x40, 1, 5, 1),    # OOB bit-47 (len=0 -> 1 beat, id=1)
            (0x7FFF_FFC0,      1, 5, 1),    # VALID top-of-2GiB (1 beat, id=1)
        ]
        expected_r = [
            # OOB leading (2 beats DECERR, id=1)
            (0, AXI_RESP_DECERR, 0, 1),
            (0, AXI_RESP_DECERR, 1, 1),
            # VALID #0 (2 beats OKAY, id=0)
            (_word_pattern(700, 0), AXI_RESP_OKAY, 0, 0),
            (_word_pattern(700, 1), AXI_RESP_OKAY, 1, 0),
            # OOB middle (4 beats DECERR + RLAST, id=0)
            (0, AXI_RESP_DECERR, 0, 0),
            (0, AXI_RESP_DECERR, 0, 0),
            (0, AXI_RESP_DECERR, 0, 0),
            (0, AXI_RESP_DECERR, 1, 0),
            # VALID #2 (3 beats OKAY, id=0)
            (_word_pattern(701, 0), AXI_RESP_OKAY, 0, 0),
            (_word_pattern(701, 1), AXI_RESP_OKAY, 0, 0),
            (_word_pattern(701, 2), AXI_RESP_OKAY, 1, 0),
            # OOB bit-47 (1 beat DECERR + RLAST, id=1)
            (0, AXI_RESP_DECERR, 1, 1),
            # VALID top-of-2GiB (1 beat OKAY + RLAST, id=1)
            (_word_pattern(702, 0), AXI_RESP_OKAY, 1, 1),
        ]

        # Interleaved write stream: [VALID_WR, OOB_WR(len=2 -> 3 beats), VALID_WR, OOB_WR(len=0), VALID_WR]
        aw_cmds = [
            (0x0005_0000,      2, 5, 1),    # VALID #0
            ((1 << 31) | 0x40, 3, 5, 1),    # OOB #1 (len=2 -> 3 beats)
            (0x0005_0100,      1, 5, 1),    # VALID #2
            ((1 << 47) | 0x80, 1, 5, 0),    # OOB #3 (bit 47)
            (0x7FFF_FFE0,      1, 5, 0),    # VALID #4 (top 32B of 2 GiB)
        ]
        full_strb = (1 << 32) - 1
        w_beats = [
            # VALID #0 (2 beats)
            (_word_pattern(800, 0), full_strb, 0),
            (_word_pattern(800, 1), full_strb, 1),
            # OOB #1 (3 beats — must be drained without touching MIG!)
            (_word_pattern(801, 0), full_strb, 0),
            (_word_pattern(801, 1), full_strb, 0),
            (_word_pattern(801, 2), full_strb, 1),
            # VALID #2 (1 beat)
            (_word_pattern(802, 0), full_strb, 1),
            # OOB #3 (1 beat — must not touch MIG!)
            (_word_pattern(803, 0), full_strb, 1),
            # VALID #4 (1 beat)
            (_word_pattern(804, 0), full_strb, 1),
        ]
        expected_b = [
            (AXI_RESP_OKAY,   1),
            (AXI_RESP_DECERR, 1),
            (AXI_RESP_OKAY,   1),
            (AXI_RESP_DECERR, 0),
            (AXI_RESP_OKAY,   0),
        ]

        for depth in (4, 8):
            dut = self._build_adapter_dut(max_rd=depth, max_wr=depth)
            m_cfg = AXI4ResponderConfig(
                addr_width=31,
                mem_addr_bits=31,
                data_width=256,
                id_width=1,
                max_rd_outstanding=depth,
                max_wr_outstanding=depth,
                read_latency=6,
                write_b_latency=3,
                backpressure=ChannelBackpressure.periodic(on_cycles=2, off_cycles=1),
                max_cycles=1200,
            )
            s_cfg = AXI4ResponderConfig(
                addr_width=48,
                mem_addr_bits=31,
                data_width=256,
                id_width=1,
                max_rd_outstanding=depth,
                max_wr_outstanding=depth,
                enforce_oob_resp_check=True,
                max_cycles=1200,
            )
            m_resp = MigenAXI4MIGResponder(dut.m_axi, m_cfg, mem=init_mem.clone(), monitor_ref_mem=True)
            s_mon = AXI4ProtocolMonitor(s_cfg, ref_mem=init_mem.clone())
            res: dict = {}

            def tb():
                yield from _drive_pipelined_axi_master(
                    dut.s_axi,
                    ar_cmds=ar_cmds,
                    aw_cmds=aw_cmds,
                    w_beats=w_beats,
                    r_ready_sched=BackpressureSchedule("periodic", on_cycles=3, off_cycles=1, phase=1),
                    b_ready_sched=BackpressureSchedule("periodic", on_cycles=2, off_cycles=1, phase=0),
                    expected_r_beats=len(expected_r),
                    expected_b_count=len(expected_b),
                    max_cycles=1100,
                    results=res,
                )
                yield
                self.assertEqual(int((yield dut.adapter.rd_inflight)), 0)
                self.assertEqual(int((yield dut.adapter.wr_inflight)), 0)
                self.assertEqual(int((yield dut.adapter.drained)), 1)

            run_simulation(
                dut,
                [tb(), m_resp.generator(), _attach_s_axi_monitor(dut.s_axi, s_mon)],
                clocks={"sys": 10},
            )

            m_resp.responder.assert_clean_and_drained()
            s_mon.assert_clean(check_drained=True)
            self.assertEqual(res["r_rx"], expected_r)
            self.assertEqual(res["b_rx"], expected_b)

            # OOB transactions must NEVER leak to MIG (`m_axi`).
            self.assertEqual(len(m_resp.responder.oob_ar_log), 0)
            self.assertEqual(len(m_resp.responder.oob_aw_log), 0)
            self.assertEqual([t["addr"] for t in m_resp.responder.in_range_ar_log], [0x1000, 0x2000, 0x7FFF_FFC0])
            self.assertEqual([t["addr"] for t in m_resp.responder.in_range_aw_log], [0x50000, 0x50100, 0x7FFF_FFE0])
            # OOB writes must not alias onto truncated low addresses 0x40 or 0x80!
            self.assertEqual(m_resp.mem.read_word(0x40, 32), 0)
            self.assertEqual(m_resp.mem.read_word(0x80, 32), 0)
            # Valid writes landed cleanly.
            self.assertEqual(m_resp.mem.read_word(0x50000, 32), _word_pattern(800, 0))
            self.assertEqual(m_resp.mem.read_word(0x50020, 32), _word_pattern(800, 1))
            self.assertEqual(m_resp.mem.read_word(0x50100, 32), _word_pattern(802, 0))
            self.assertEqual(m_resp.mem.read_word(0x7FFF_FFE0, 32), _word_pattern(804, 0))

    def test_06_abort_drain_and_recovery(self):
        from migen import run_simulation

        init_mem = SparseByteMemory()
        for idx in range(4):
            addr = 0x60000 + idx * 0x40
            init_mem.write_word(addr, _word_pattern(900 + idx, 0), (1 << 32) - 1, 32)
            init_mem.write_word(addr + 32, _word_pattern(900 + idx, 1), (1 << 32) - 1, 32)

        dut = self._build_adapter_dut(max_rd=4, max_wr=4)
        m_cfg = AXI4ResponderConfig(
            addr_width=31,
            mem_addr_bits=31,
            data_width=256,
            id_width=1,
            max_rd_outstanding=4,
            max_wr_outstanding=4,
            read_latency=8,
            write_b_latency=3,
            max_cycles=800,
        )
        s_cfg = AXI4ResponderConfig(
            addr_width=48,
            mem_addr_bits=31,
            data_width=256,
            id_width=1,
            max_rd_outstanding=4,
            max_wr_outstanding=4,
            enforce_oob_resp_check=True,
            max_cycles=800,
        )
        m_resp = MigenAXI4MIGResponder(dut.m_axi, m_cfg, mem=init_mem.clone(), abort_sig=None)
        s_mon = AXI4ProtocolMonitor(s_cfg)

        def tb():
            s = dut.s_axi
            yield s.r.ready.eq(1)
            yield s.b.ready.eq(1)

            # Issue 3 reads (2 valid + 1 OOB) and 2 writes (1 valid + 1 OOB) into flight.
            r_issue = [(0x60000, 2, 0), ((1 << 31) | 0x20, 2, 0), (0x60040, 2, 0)]
            w_issue = [(0x61000, 2, 0), ((1 << 31) | 0x60, 2, 0)]
            for addr, beats, arid in r_issue:
                yield s.ar.valid.eq(1)
                yield s.ar.addr.eq(addr)
                yield s.ar.len.eq(beats - 1)
                yield s.ar.size.eq(5)
                yield s.ar.burst.eq(AXI_BURST_INCR)
                yield s.ar.id.eq(arid)
                yield
                self.assertEqual(int((yield s.ar.ready)), 1)
            yield s.ar.valid.eq(0)

            for addr, beats, awid in w_issue:
                yield s.aw.valid.eq(1)
                yield s.aw.addr.eq(addr)
                yield s.aw.len.eq(beats - 1)
                yield s.aw.size.eq(5)
                yield s.aw.burst.eq(AXI_BURST_INCR)
                yield s.aw.id.eq(awid)
                yield
                self.assertEqual(int((yield s.aw.ready)), 1)
            yield s.aw.valid.eq(0)

            # Assert abort while reads & writes are still in flight!
            yield dut.abort.eq(1)
            yield
            self.assertEqual(int((yield dut.adapter.busy)), 1)
            self.assertEqual(int((yield s.ar.ready)), 0)
            self.assertEqual(int((yield s.aw.ready)), 0)

            # Attempt to present new AR/AW during abort -> must stay blocked (ready==0).
            # Note: hold no unaccepted AR/AW valid across abort exit; just verify ready==0.
            for _ in range(3):
                self.assertEqual(int((yield s.ar.ready)), 0)
                self.assertEqual(int((yield s.aw.ready)), 0)
                yield

            # Complete all 4 remaining W beats with WSTRB=0 (abort zero-strobe drain rule).
            abort_w_beats = [(0, 0, 0), (0, 0, 1), (0, 0, 0), (0, 0, 1)]
            w_idx = 0
            r_seen = 0
            b_seen = 0
            for _ in range(120):
                if w_idx < len(abort_w_beats):
                    wd, ws, wl = abort_w_beats[w_idx]
                    yield s.w.valid.eq(1)
                    yield s.w.data.eq(wd)
                    yield s.w.strb.eq(ws)
                    yield s.w.last.eq(wl)
                else:
                    yield s.w.valid.eq(0)
                yield
                if w_idx < len(abort_w_beats) and int((yield s.w.ready)):
                    w_idx += 1
                if int((yield s.r.valid)) and int((yield s.r.ready)):
                    r_seen += 1
                if int((yield s.b.valid)) and int((yield s.b.ready)):
                    b_seen += 1
                if w_idx == len(abort_w_beats) and int((yield dut.adapter.drained)) == 1:
                    break
            else:
                raise AssertionError("Adapter failed to drain under abort")

            yield s.w.valid.eq(0)
            self.assertEqual(r_seen, 6)
            self.assertEqual(b_seen, 2)
            self.assertEqual(int((yield dut.adapter.rd_inflight)), 0)
            self.assertEqual(int((yield dut.adapter.wr_inflight)), 0)
            self.assertEqual(int((yield dut.adapter.drained)), 1)

            # Release abort and verify clean post-abort operation!
            yield dut.abort.eq(0)
            yield
            self.assertEqual(int((yield s.ar.ready)), 1)
            self.assertEqual(int((yield s.aw.ready)), 1)

            res_post: dict = {}
            yield from _drive_pipelined_axi_master(
                s,
                ar_cmds=[(0x60080, 2, 5, 0)],
                aw_cmds=[(0x62000, 1, 5, 1)],
                w_beats=[(_word_pattern(950, 0), (1 << 32) - 1, 1)],
                expected_r_beats=2,
                expected_b_count=1,
                max_cycles=100,
                results=res_post,
            )
            self.assertEqual(
                res_post["r_rx"],
                [
                    (_word_pattern(902, 0), AXI_RESP_OKAY, 0, 0),
                    (_word_pattern(902, 1), AXI_RESP_OKAY, 1, 0),
                ],
            )
            self.assertEqual(res_post["b_rx"], [(AXI_RESP_OKAY, 1)])
            yield
            self.assertEqual(int((yield dut.adapter.drained)), 1)

        run_simulation(
            dut,
            [tb(), m_resp.generator(), _attach_s_axi_monitor(dut.s_axi, s_mon, abort_sig=dut.abort)],
            clocks={"sys": 10},
        )
        m_resp.responder.assert_clean_and_drained()
        s_mon.assert_clean(check_drained=True)
        # Aborted valid write with WSTRB=0 must NOT have overwritten memory at 0x61000.
        self.assertEqual(m_resp.mem.read_word(0x61000, 32), 0)
        # Post-abort recovery write landed cleanly.
        self.assertEqual(m_resp.mem.read_word(0x62000, 32), _word_pattern(950, 0))

        # Part B: Synchronous soft_reset cleanly clears in-flight counters/queues & recovers.
        from migen import Module, ResetInserter, Signal
        from litex.soc.interconnect.axi import AXIInterface

        MIGAXIAdapter = _helper()["MIGAXIAdapter"]

        class SoftResetDut(Module):
            def __init__(self):
                self.s_axi = AXIInterface(
                    data_width=256, address_width=48, id_width=1, addressing="byte", version="axi4"
                )
                self.m_axi = AXIInterface(
                    data_width=256, address_width=31, id_width=1, addressing="byte", version="axi4"
                )
                self.soft_rst = Signal()
                adapter = ResetInserter()(MIGAXIAdapter(
                    self.s_axi, self.m_axi, max_outstanding_reads=4, max_outstanding_writes=4,
                ))
                self.comb += adapter.reset.eq(self.soft_rst)
                self.submodules.adapter = adapter

        sr_dut = SoftResetDut()
        sr_resp = MigenAXI4MIGResponder(
            sr_dut.m_axi,
            AXI4ResponderConfig(
                addr_width=31, mem_addr_bits=31, data_width=256, id_width=1,
                max_rd_outstanding=4, max_wr_outstanding=4,
                read_latency=4, write_b_latency=2, max_cycles=300,
            ),
            mem=init_mem.clone(),
        )

        def tb_soft_reset():
            s = sr_dut.s_axi
            # Load OOB reads + OOB writes into internal queues (no MIG side-effects), then soft-reset.
            yield s.r.ready.eq(0)
            yield s.b.ready.eq(0)
            for k in range(3):
                yield s.ar.valid.eq(1)
                yield s.ar.addr.eq((1 << 31) | (k * 0x40))
                yield s.ar.len.eq(3)
                yield s.ar.size.eq(5)
                yield s.ar.burst.eq(AXI_BURST_INCR)
                yield s.ar.id.eq(0)
                yield
            yield s.ar.valid.eq(0)
            for k in range(2):
                yield s.aw.valid.eq(1)
                yield s.aw.addr.eq((1 << 31) | (k * 0x40))
                yield s.aw.len.eq(1)
                yield s.aw.size.eq(5)
                yield s.aw.burst.eq(AXI_BURST_INCR)
                yield s.aw.id.eq(0)
                yield
            yield s.aw.valid.eq(0)
            yield
            self.assertEqual(int((yield sr_dut.adapter.rd_inflight)), 3)
            self.assertEqual(int((yield sr_dut.adapter.wr_inflight)), 2)
            self.assertEqual(int((yield sr_dut.adapter.busy)), 1)

            # Assert synchronous soft_reset for 2 cycles -> all queues & counters clear to 0.
            yield sr_dut.soft_rst.eq(1)
            yield
            yield
            yield sr_dut.soft_rst.eq(0)
            yield
            self.assertEqual(int((yield sr_dut.adapter.rd_inflight)), 0)
            self.assertEqual(int((yield sr_dut.adapter.wr_inflight)), 0)
            self.assertEqual(int((yield sr_dut.adapter.drained)), 1)

            # Fresh in-range read + write after soft_reset succeed cleanly.
            res_sr: dict = {}
            yield from _drive_pipelined_axi_master(
                s,
                ar_cmds=[(0x60000, 2, 5, 0)],
                aw_cmds=[(0x63000, 1, 5, 1)],
                w_beats=[(_word_pattern(960, 0), (1 << 32) - 1, 1)],
                expected_r_beats=2,
                expected_b_count=1,
                max_cycles=80,
                results=res_sr,
            )
            self.assertEqual(
                res_sr["r_rx"],
                [
                    (_word_pattern(900, 0), AXI_RESP_OKAY, 0, 0),
                    (_word_pattern(900, 1), AXI_RESP_OKAY, 1, 0),
                ],
            )
            self.assertEqual(res_sr["b_rx"], [(AXI_RESP_OKAY, 1)])

        run_simulation(sr_dut, [tb_soft_reset(), sr_resp.generator()], clocks={"sys": 10})
        sr_resp.responder.assert_clean_and_drained()
        self.assertEqual(sr_resp.mem.read_word(0x63000, 32), _word_pattern(960, 0))

    def test_07_2core_plus_vram_dma_anti_starvation_fairness(self):
        from migen import Module, run_simulation
        from litex.soc.interconnect.axi import AXIInterface

        h = _helper()
        MIGAXIAdapter = h["MIGAXIAdapter"]
        MIGFairAXIInterconnect = h["MIGFairAXIInterconnect"]

        master_names = ("core0", "core1", "vram_dma", "cpu_mem_bridge")

        def build_system(burst_quantum: int, max_outstanding: int):
            class FairSysDut(Module):
                def __init__(self):
                    self.masters = [
                        AXIInterface(
                            data_width=256, address_width=48, id_width=1,
                            addressing="byte", version="axi4", name=n,
                        )
                        for n in master_names
                    ]
                    self.mig_s_axi = AXIInterface(
                        data_width=256, address_width=48, id_width=1,
                        addressing="byte", version="axi4",
                    )
                    self.mig_m_axi = AXIInterface(
                        data_width=256, address_width=31, id_width=1,
                        addressing="byte", version="axi4",
                    )
                    self.submodules.fabric = MIGFairAXIInterconnect(
                        masters=self.masters,
                        slaves=[(lambda _a: 1, self.mig_s_axi)],
                        burst_quantum=burst_quantum,
                        clock_domain="sys",
                    )
                    self.submodules.adapter = MIGAXIAdapter(
                        self.mig_s_axi,
                        self.mig_m_axi,
                        max_outstanding_reads=max_outstanding,
                        max_outstanding_writes=max_outstanding,
                    )

            return FairSysDut()

        # Pre-populate distinct memory regions per master.
        init_mem = SparseByteMemory()
        for m_idx in range(len(master_names)):
            for b_idx in range(80):
                addr = 0x100000 * (m_idx + 1) + b_idx * 0x40
                for beat in range(2):
                    init_mem.write_word(
                        addr + beat * 32,
                        _word_pattern(1000 * (m_idx + 1) + b_idx, beat),
                        (1 << 32) - 1,
                        32,
                    )

        # ------------------------------------------------------------------
        # Part A: Contrast — unthrottled (`burst_quantum=0`) causes starvation!
        # ------------------------------------------------------------------
        dut_unfair = build_system(burst_quantum=0, max_outstanding=4)
        fair_unfair = BurstQuantumFairnessMonitor(
            master_names=master_names,
            max_wait_cycles=120,
            max_burst_quantum=8,
        )
        m_resp_unfair = MigenAXI4MIGResponder(
            dut_unfair.mig_m_axi,
            AXI4ResponderConfig(
                addr_width=31, mem_addr_bits=31, data_width=256, id_width=1,
                max_rd_outstanding=4, max_wr_outstanding=4,
                read_latency=6, write_b_latency=2, max_cycles=500,
            ),
            mem=init_mem.clone(),
            fairness=fair_unfair,
            master_fairness_signals={
                name: (dut_unfair.masters[i].ar.valid, dut_unfair.fabric.rd_ar_fire[i])
                for i, name in enumerate(master_names)
            },
        )
        unfair_res = [dict() for _ in master_names]
        # core0 continuously hammers 80 AR bursts (~200+ cycles); core1/vram_dma/cpu request from cycle 2.
        unfair_gens = [
            _drive_pipelined_axi_master(
                dut_unfair.masters[0],
                ar_cmds=[(0x100000 + k * 0x40, 2, 5, 0) for k in range(80)],
                expected_r_beats=160,
                max_cycles=360,
                results=unfair_res[0],
            ),
            _drive_pipelined_axi_master(
                dut_unfair.masters[1],
                ar_cmds=[(0x200000 + k * 0x40, 2, 5, 0) for k in range(4)],
                ar_start_cycle=2,
                expected_r_beats=8,
                max_cycles=360,
                results=unfair_res[1],
            ),
            _drive_pipelined_axi_master(
                dut_unfair.masters[2],
                ar_cmds=[(0x300000 + k * 0x40, 2, 5, 0) for k in range(4)],
                ar_start_cycle=2,
                expected_r_beats=8,
                max_cycles=360,
                results=unfair_res[2],
            ),
            _drive_pipelined_axi_master(
                dut_unfair.masters[3],
                ar_cmds=[(0x400000 + k * 0x40, 2, 5, 0) for k in range(2)],
                ar_start_cycle=4,
                expected_r_beats=4,
                max_cycles=360,
                results=unfair_res[3],
            ),
            m_resp_unfair.generator(),
        ]
        run_simulation(dut_unfair, unfair_gens, clocks={"sys": 10})
        unfair_codes = {v.code for v in fair_unfair.violations}
        self.assertIn("FAIRNESS_QUANTUM_EXCEEDED", unfair_codes)
        self.assertIn("FAIRNESS_STARVATION", unfair_codes)
        self.assertGreater(fair_unfair.max_wait_observed["core1"], 120)
        self.assertGreater(fair_unfair.max_wait_observed["vram_dma"], 120)
        self.assertGreater(fair_unfair.max_wait_observed["cpu_mem_bridge"], 120)

        # ------------------------------------------------------------------
        # Part B: Fair `burst_quantum=8` (both depth=4 and depth=8) — 0 starvation!
        # ------------------------------------------------------------------
        for depth in (4, 8):
            dut_fair = build_system(burst_quantum=8, max_outstanding=depth)
            fair_mon = BurstQuantumFairnessMonitor(
                master_names=master_names,
                max_wait_cycles=180,
                max_burst_quantum=8,
            )
            m_resp = MigenAXI4MIGResponder(
                dut_fair.mig_m_axi,
                AXI4ResponderConfig(
                    addr_width=31, mem_addr_bits=31, data_width=256, id_width=1,
                    max_rd_outstanding=depth, max_wr_outstanding=depth,
                    read_latency=6, write_b_latency=2, max_cycles=1600,
                ),
                mem=init_mem.clone(),
                monitor_ref_mem=True,
                fairness=fair_mon,
                master_fairness_signals={
                    name: (dut_fair.masters[i].ar.valid, dut_fair.fabric.rd_ar_fire[i])
                    for i, name in enumerate(master_names)
                },
            )
            burst_counts = (24, 16, 8, 4)  # core0, core1, vram_dma, cpu_mem_bridge
            start_cycles = (0, 2, 2, 4)
            fair_res = [dict() for _ in master_names]
            expected_per_master = []
            gens = []
            for m_idx, (n_bursts, start_c) in enumerate(zip(burst_counts, start_cycles)):
                cmds = [(0x100000 * (m_idx + 1) + k * 0x40, 2, 5, 0) for k in range(n_bursts)]
                exp_r = []
                for k in range(n_bursts):
                    for beat in range(2):
                        exp_r.append((
                            _word_pattern(1000 * (m_idx + 1) + k, beat),
                            AXI_RESP_OKAY,
                            1 if beat == 1 else 0,
                            0,
                        ))
                expected_per_master.append(exp_r)
                gens.append(_drive_pipelined_axi_master(
                    dut_fair.masters[m_idx],
                    ar_cmds=cmds,
                    ar_start_cycle=start_c,
                    expected_r_beats=len(exp_r),
                    max_cycles=1400,
                    results=fair_res[m_idx],
                ))
            gens.append(m_resp.generator())
            run_simulation(dut_fair, gens, clocks={"sys": 10})

            m_resp.responder.assert_clean_and_drained()
            fair_mon.assert_fair()
            summary = fair_mon.summary()
            for m_idx, name in enumerate(master_names):
                self.assertEqual(fair_res[m_idx]["remaining"], (0, 0, 0), f"{name} did not finish")
                self.assertEqual(fair_res[m_idx]["r_rx"], expected_per_master[m_idx], f"{name} R data mismatch")
                self.assertEqual(summary["grants"][name], burst_counts[m_idx])
                self.assertLessEqual(summary["max_contended_consecutive_grants"][name], 8)
                self.assertLessEqual(summary["max_wait_observed"][name], 180)
            self.assertEqual(summary["violation_count"], 0)
            self.assertGreaterEqual(m_resp.responder.max_rd_outstanding_observed, min(depth, 4))

        # ------------------------------------------------------------------
        # Part C: Uncontended single-master zero yield bubbles
        # ------------------------------------------------------------------
        dut_solo = build_system(burst_quantum=8, max_outstanding=4)
        m_resp_solo = MigenAXI4MIGResponder(
            dut_solo.mig_m_axi,
            AXI4ResponderConfig(
                addr_width=31, mem_addr_bits=31, data_width=256, id_width=1,
                max_rd_outstanding=4, max_wr_outstanding=4,
                read_latency=6, write_b_latency=2, max_cycles=600,
            ),
            mem=init_mem.clone(),
            monitor_ref_mem=True,
        )
        yield_hits = {"cnt": 0}

        from migen import passive

        @passive
        def watch_yield():
            while True:
                yield
                if int((yield dut_solo.fabric.rd_yield[0])):
                    yield_hits["cnt"] += 1

        solo_res: dict = {}
        run_simulation(
            dut_solo,
            [
                _drive_pipelined_axi_master(
                    dut_solo.masters[0],
                    ar_cmds=[(0x100000 + k * 0x40, 2, 5, 0) for k in range(16)],
                    expected_r_beats=32,
                    max_cycles=500,
                    results=solo_res,
                ),
                m_resp_solo.generator(),
                watch_yield(),
            ],
            clocks={"sys": 10},
        )
        m_resp_solo.responder.assert_clean_and_drained()
        self.assertEqual(yield_hits["cnt"], 0, "Uncontended master must suffer zero yield bubbles")

        # ------------------------------------------------------------------
        # Part D: Contended multi-master WRITE burst-quantum fairness
        # ------------------------------------------------------------------
        dut_wr = build_system(burst_quantum=8, max_outstanding=4)
        wr_fair = BurstQuantumFairnessMonitor(
            master_names=master_names,
            max_wait_cycles=180,
            max_burst_quantum=8,
        )
        m_resp_wr = MigenAXI4MIGResponder(
            dut_wr.mig_m_axi,
            AXI4ResponderConfig(
                addr_width=31, mem_addr_bits=31, data_width=256, id_width=1,
                max_rd_outstanding=4, max_wr_outstanding=4,
                read_latency=4, write_b_latency=3, max_cycles=1600,
            ),
            monitor_ref_mem=True,
            fairness=wr_fair,
            master_fairness_signals={
                name: (dut_wr.masters[i].aw.valid, dut_wr.fabric.wr_aw_fire[i])
                for i, name in enumerate(master_names)
            },
        )
        wr_counts = (16, 12, 6, 2)
        wr_starts = (0, 2, 2, 4)
        wr_res = [dict() for _ in master_names]
        wr_gens = []
        full_strb = (1 << 32) - 1
        for m_idx, (n_wr, start_c) in enumerate(zip(wr_counts, wr_starts)):
            aw_c = [(0x500000 * (m_idx + 1) + k * 0x40, 2, 5, 0) for k in range(n_wr)]
            w_b = []
            for k in range(n_wr):
                w_b.append((_word_pattern(2000 * (m_idx + 1) + k, 0), full_strb, 0))
                w_b.append((_word_pattern(2000 * (m_idx + 1) + k, 1), full_strb, 1))
            wr_gens.append(_drive_pipelined_axi_master(
                dut_wr.masters[m_idx],
                aw_cmds=aw_c,
                w_beats=w_b,
                aw_start_cycle=start_c,
                w_start_cycle=start_c,
                expected_b_count=n_wr,
                max_cycles=1400,
                results=wr_res[m_idx],
            ))
        wr_gens.append(m_resp_wr.generator())
        run_simulation(dut_wr, wr_gens, clocks={"sys": 10})

        m_resp_wr.responder.assert_clean_and_drained()
        wr_fair.assert_fair()
        wr_summary = wr_fair.summary()
        self.assertEqual(wr_summary["violation_count"], 0)
        for m_idx, name in enumerate(master_names):
            self.assertEqual(wr_summary["grants"][name], wr_counts[m_idx])
            self.assertLessEqual(wr_summary["max_contended_consecutive_grants"][name], 8)
            for k in range(wr_counts[m_idx]):
                base = 0x500000 * (m_idx + 1) + k * 0x40
                self.assertEqual(m_resp_wr.mem.read_word(base, 32), _word_pattern(2000 * (m_idx + 1) + k, 0))
                self.assertEqual(m_resp_wr.mem.read_word(base + 32, 32), _word_pattern(2000 * (m_idx + 1) + k, 1))

    def test_08_elaborated_verilog_bram_comb_loop_and_xvlog(self):
        from migen import Module
        from migen.fhdl import verilog as migen_verilog
        from litex.soc.interconnect.axi import AXIInterface

        h = _helper()
        MIGAXIAdapter = h["MIGAXIAdapter"]
        MIGFairAXIInterconnect = h["MIGFairAXIInterconnect"]

        def collect_axi_ios(axi):
            ios = set()
            for ch_name in ("aw", "w", "b", "ar", "r"):
                ep = getattr(axi, ch_name)
                ios.add(ep.valid)
                ios.add(ep.ready)
                for sig in ep.payload.flatten():
                    ios.add(sig)
                for sig in ep.param.flatten():
                    ios.add(sig)
                for attr in ("first", "last"):
                    if hasattr(ep, attr):
                        ios.add(getattr(ep, attr))
            return ios

        xvlog = shutil.which("xvlog")
        verilog_blobs: list[tuple[str, str]] = []

        # 0. Self-test the static Verilog analyzer against synthetic negative violations.
        bad_verilog = (
            'module bad_chk(input wire clk, output wire ar_valid, output wire ar_ready);\n'
            '(* ram_style = "block" *) reg [31:0] bad_mem[0:15];\n'
            'wire [31:0] bad_dout = bad_mem[3];\n'
            'assign ar_valid = ar_ready;\n'
            'assign ar_ready = ar_valid;\n'
            'endmodule\n'
        )
        bad_res = _analyze_verilog_for_comb_loops_and_bram(bad_verilog)
        self.assertIn("bad_mem", bad_res["async_block_reads"])
        self.assertTrue(bad_res["handshake_cycles"], "Analyzer must detect synthetic VALID<->READY loop")

        # 1. Elaborate standalone MIGAXIAdapter for depths 1, 4, 8.
        for depth in (1, 4, 8):
            dut = self._build_adapter_dut(max_rd=depth, max_wr=depth)
            ios = collect_axi_ios(dut.s_axi) | collect_axi_ios(dut.m_axi) | {
                dut.abort,
                dut.adapter.busy,
                dut.adapter.drained,
                dut.adapter.rd_inflight,
                dut.adapter.wr_inflight,
            }
            conv = migen_verilog.convert(dut, ios=ios, name=f"mig_axi_adapter_d{depth}")
            vsrc = str(conv)
            analysis = _analyze_verilog_for_comb_loops_and_bram(vsrc)
            self.assertGreater(analysis["comb_nodes"], 20)
            self.assertEqual(
                analysis["async_block_reads"], [],
                f"Depth {depth} has forbidden async-read block RAM: {analysis['async_block_reads']}",
            )
            self.assertEqual(
                analysis["comb_cycles"], [],
                f"Depth {depth} has combinational loops: {analysis['comb_cycles']}",
            )
            self.assertEqual(
                analysis["handshake_cycles"], [],
                f"Depth {depth} has VALID<->READY combinational loop: {analysis['handshake_cycles']}",
            )
            verilog_blobs.append((f"mig_axi_adapter_d{depth}.v", vsrc))

        # 2. Elaborate full 4-master MIGFairAXIInterconnect(burst_quantum=8) + MIGAXIAdapter(depth=8).
        class FullFabricTop(Module):
            def __init__(self):
                self.masters = [
                    AXIInterface(
                        data_width=256, address_width=48, id_width=1,
                        addressing="byte", version="axi4", name=f"m{i}",
                    )
                    for i in range(4)
                ]
                self.mig_s = AXIInterface(
                    data_width=256, address_width=48, id_width=1, addressing="byte", version="axi4"
                )
                self.mig_m = AXIInterface(
                    data_width=256, address_width=31, id_width=1, addressing="byte", version="axi4"
                )
                self.submodules.fabric = MIGFairAXIInterconnect(
                    masters=self.masters,
                    slaves=[(lambda _a: 1, self.mig_s)],
                    burst_quantum=8,
                    clock_domain="sys",
                )
                self.submodules.adapter = MIGAXIAdapter(
                    self.mig_s,
                    self.mig_m,
                    max_outstanding_reads=8,
                    max_outstanding_writes=8,
                )

        top = FullFabricTop()
        top_ios = collect_axi_ios(top.mig_m) | {top.adapter.drained}
        for m in top.masters:
            top_ios |= collect_axi_ios(m)
        conv_top = migen_verilog.convert(top, ios=top_ios, name="mig_fair_fabric_4m_d8")
        vsrc_top = str(conv_top)
        top_analysis = _analyze_verilog_for_comb_loops_and_bram(vsrc_top)
        self.assertEqual(top_analysis["async_block_reads"], [])
        self.assertEqual(top_analysis["comb_cycles"], [])
        self.assertEqual(top_analysis["handshake_cycles"], [])
        verilog_blobs.append(("mig_fair_fabric_4m_d8.v", vsrc_top))

        # 3. Validate elaborated Verilog syntax with Vivado `xvlog` when available on PATH.
        if xvlog is not None:
            with tempfile.TemporaryDirectory(prefix="litenpu_rt1_xvlog_") as tmpdir:
                tmp_path = Path(tmpdir)
                for fname, vsrc in verilog_blobs:
                    vfile = tmp_path / fname
                    vfile.write_text(vsrc, encoding="utf-8")
                    proc = subprocess.run(
                        [xvlog, "--nolog", str(vfile)],
                        cwd=tmpdir,
                        capture_output=True,
                        text=True,
                        timeout=120,
                        check=False,
                    )
                    self.assertEqual(
                        proc.returncode,
                        0,
                        f"xvlog failed on {fname}:\n{proc.stdout}\n{proc.stderr}",
                    )

    def test_09_zero_hardcoded_absolute_paths(self):
        path_like = re.compile(r"(?<![\w:])/(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+")
        for path in (_MIG_HELPER_PATH, Path(__file__).resolve()):
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                if line.startswith("#!"):
                    continue
                found = path_like.search(line)
                if found is not None:
                    self.fail(f"{path.name}:{lineno} contains absolute path-like token {found.group(0)!r}")
            tree = ast.parse(text, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    val = node.value
                    if val.startswith("/") and len(val) > 1 and not val.startswith("//"):
                        self.fail(
                            f"{path.name}:{getattr(node, 'lineno', '?')} "
                            f"contains absolute path string literal {val!r}"
                        )


if __name__ == "__main__":
    unittest.main()
