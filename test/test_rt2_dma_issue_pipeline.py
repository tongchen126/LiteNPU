#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage RT2 RW-2.3 tests: TensorDMAAXI 1 AR/cycle pipelined command issue, 4 KiB/256-beat splits,
multi-width backpressure, abort/error/drain recovery, comb-loop & sync-read BRAM Verilog audit."""

from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import re
import shutil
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
    BackpressureSchedule,
    ChannelBackpressure,
    ErrorInjectionRule,
    MigenAXI4MIGResponder,
    SparseByteMemory,
)


# Verilog Audit Helpers (Sync-Read BRAM + Static Comb Dependency Graph) ----------------------------

_RAM_DECL_RE = re.compile(
    r'\(\*\s*ram_style\s*=\s*"(?P<style>block|ultra)"\s*\*\)\s*'
    r'reg\s*\[(?P<msb>\d+):0\]\s*(?P<name>\w+)\s*\[0:(?P<max_idx>\d+)\]\s*;',
    re.MULTILINE,
)

_VERILOG_KEYWORDS = frozenset({
    "always", "and", "assign", "begin", "case", "casex", "casez", "default",
    "else", "end", "endcase", "endfunction", "endmodule", "for", "function",
    "generate", "endgenerate", "if", "initial", "inout", "input", "integer",
    "localparam", "module", "negedge", "or", "output", "parameter", "posedge",
    "reg", "signed", "unsigned", "wire",
})

_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_NUM_LIT_RE = re.compile(r"\b\d+'[sS]?[bBdDhHoO][0-9a-fA-F_xXzZ?]+\b")


def _strip_verilog_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.DOTALL)
    src = re.sub(r"//[^\n]*", " ", src)
    return src


def _extract_always_blocks(src: str) -> list[tuple[str, str]]:
    """Return list of `(sensitivity, body)` for every `always @(...) begin ... end` block."""
    blocks: list[tuple[str, str]] = []
    header_re = re.compile(r"\balways\s*@\s*\(([^)]*)\)\s*begin\b")
    tok_re = re.compile(r"\b(begin|end)\b")
    pos = 0
    while True:
        m = header_re.search(src, pos)
        if not m:
            break
        sens = m.group(1).strip()
        body_start = m.end()
        depth = 1
        cur = body_start
        end_pos = len(src)
        for tm in tok_re.finditer(src, body_start):
            if tm.group(1) == "begin":
                depth += 1
            else:
                depth -= 1
                if depth == 0:
                    end_pos = tm.start()
                    cur = tm.end()
                    break
        blocks.append((sens, src[body_start:end_pos]))
        pos = cur
    return blocks


def _audit_verilog_sync_read_rams(verilog_src: str) -> list[dict[str, object]]:
    """Verify every `ram_style="block"|"ultra"` memory uses 100% clocked synchronous reads."""
    clean = _strip_verilog_comments(verilog_src)
    always_blocks = _extract_always_blocks(clean)
    comb_bodies = [body for sens, body in always_blocks if "posedge" not in sens and "negedge" not in sens]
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
        comb_reads = [
            blk for blk in comb_bodies
            if re.search(rf"\b{re.escape(name)}\s*\[", blk)
        ]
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


def _extract_idents(expr: str) -> set[str]:
    stripped = _NUM_LIT_RE.sub(" ", expr)
    return {
        tok for tok in _IDENT_RE.findall(stripped)
        if tok not in _VERILOG_KEYWORDS
    }


def _build_comb_dep_graph(verilog_src: str) -> dict[str, set[str]]:
    """Build directed combinational graph `src_net -> {dst_nets}` from elaborated Migen Verilog.

    Includes all `assign lhs = rhs;` statements and all combinational `always @(*)` blocks
    (tracking both RHS expression dependencies and enclosing `if`/`case` control conditions),
    while excluding clocked `always @(posedge ...)` blocks which break combinational paths.
    """
    clean = _strip_verilog_comments(verilog_src)
    edges: dict[str, set[str]] = {}

    def _add_edge(src_sig: str, dst_sig: str) -> None:
        if src_sig == dst_sig:
            # Self-assignment default/mux patterns in Migen comb blocks can reference slice/reset;
            # exclude true self-identity only if not a genuine cycle (handled explicitly below).
            return
        edges.setdefault(src_sig, set()).add(dst_sig)

    # 1. Continuous assignments: `assign <lhs> = <rhs>;`
    for m in re.finditer(r"\bassign\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[[^\]]*\])?\s*=\s*([^;]+);", clean):
        lhs = m.group(1)
        for rhs_sig in _extract_idents(m.group(2)):
            _add_edge(rhs_sig, lhs)

    # 2. Combinational `always @(*)` blocks (Migen emits one `always @(*)` per comb group).
    for sens, body in _extract_always_blocks(clean):
        if "posedge" in sens or "negedge" in sens:
            continue
        # Conservatively connect every signal read in a combinational `always @(*)` block
        # (conditions + RHS) to every signal assigned in that block, excluding LHS-only targets
        # that are only written (never read in expressions/conditions of the block).
        lhs_targets: set[str] = set()
        rhs_sources: set[str] = set()
        for line in body.splitlines():
            s = line.strip()
            if not s or s in ("begin", "end", "endcase", "else", "else begin"):
                continue
            am = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[[^\]]*\])?\s*=\s*(.+);$", s)
            if am:
                lhs_targets.add(am.group(1))
                rhs_sources.update(_extract_idents(am.group(2)))
            else:
                rhs_sources.update(_extract_idents(s))
        for dst in lhs_targets:
            for src_sig in rhs_sources:
                _add_edge(src_sig, dst)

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
    """Return any directed cycle in the combinational dependency graph (empty iff DAG)."""
    color: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    parent: dict[str, str] = {}
    cycles: list[list[str]] = []

    for node in list(graph.keys()):
        if color.get(node, 0) != 0:
            continue
        stack: list[tuple[str, iter]] = [(node, iter(graph.get(node, ())))]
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
                stack.append((v, iter(graph.get(v, ()))))
    return cycles


def _set_responder_holds(resp: MigenAXI4MIGResponder, **holds: bool) -> None:
    """Configure dynamic hold gates on `MigenAXI4MIGResponder` prior to cycle 0."""
    for name, val in holds.items():
        setattr(resp.responder, name, bool(val))
    resp.responder._outputs = resp.responder._compute_next_outputs()


def _collect_endpoint_signals(ep) -> set[Signal]:
    sigs: set[Signal] = set()
    for s in ep.flatten():
        if isinstance(s, Signal):
            sigs.add(s)
    return sigs


def _collect_axi_dma_ios(dut: TensorDMAAXI) -> set[Signal]:
    """Collect every top-level AXI4, stream, and status/control signal for full Verilog elaboration."""
    ios: set[Signal] = set()
    for ch in (dut.m_axi.ar, dut.m_axi.r, dut.m_axi.aw, dut.m_axi.w, dut.m_axi.b):
        ios.update(_collect_endpoint_signals(ch))
    for ep in (dut.rd_cmd, dut.rd_data, dut.wr_cmd, dut.wr_data):
        ios.update(_collect_endpoint_signals(ep))
    for sig in (
        dut.wr_done,
        dut.wr_drained,
        dut.busy,
        dut.dma_err,
        dut.dma_timeout_err,
        dut.timeout_limit,
        dut.soft_reset,
        dut.abort,
        dut.draining,
        dut.rd_inflight_beats,
        dut.b_pending,
        dut.rd_idle,
        dut.port_progress,
    ):
        ios.add(sig)
    return ios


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


# Stream Driver Helpers (Strictly Cycle-Bounded <= 2000 Cycles) ------------------------------------

def _pattern_word(seed: int, index: int, nbytes: int) -> int:
    return int.from_bytes(
        bytes(((index * 43 + j * 17 + seed) & 0xFF) for j in range(nbytes)),
        "little",
    )


def _send_rd_cmd(
    dut,
    base: int,
    row_bytes: int,
    num_rows: int = 1,
    row_stride: int | None = None,
    max_cycles: int = 200,
):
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


def _send_wr_cmd(
    dut,
    base: int,
    row_bytes: int,
    num_rows: int = 1,
    row_stride: int | None = None,
    max_cycles: int = 200,
):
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


def _collect_rd_words(
    dut,
    count: int,
    *,
    ready_pattern: tuple[int, ...] = (1,),
    max_cycles: int = 1400,
):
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


def _ar_issue_metrics(ar_log: list[dict[str, object]]) -> dict[str, float | int]:
    cycles = [int(tx["cycle"]) for tx in ar_log]
    assert len(cycles) >= 2
    deltas = [cycles[i + 1] - cycles[i] for i in range(len(cycles) - 1)]
    span = cycles[-1] - cycles[0] + 1
    max_run = 1
    cur_run = 1
    for d in deltas:
        if d == 1:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 1
    return {
        "count": len(cycles),
        "span_cycles": span,
        "ar_per_cycle": len(cycles) / float(span),
        "max_consecutive_1ar_per_cyc": max_run,
        "min_delta": min(deltas),
        "max_delta": max(deltas),
    }


# 1. Sustained 1 AR/Cycle & Pipelined AW Benchmarks (A/B: pipelined_issue=True vs False) -----------

class TestTensorDMAAXIPipelinedIssueRate(unittest.TestCase):
    def _run_multirow_read_benchmark(
        self,
        *,
        pipelined_issue: bool,
        num_rows: int = 16,
        beats_per_row: int = 1,
        data_width: int = 256,
    ) -> dict[str, object]:
        bpb = data_width // 8
        row_bytes = beats_per_row * bpb
        row_stride = 0x200
        base = 0x1000
        mem = SparseByteMemory(default_byte=0x00)
        expected_rows = []
        for r in range(num_rows):
            row_data = bytes(((r * 53 + j * 11 + 7) & 0xFF) for j in range(row_bytes))
            mem.write_bytes(base + r * row_stride, row_data)
            expected_rows.append(row_data)
        expected = b"".join(expected_rows)

        dut = TensorDMAAXI(
            data_width       = data_width,
            phys_addr_width  = 48,
            rdata_fifo_depth = 64,
            wdata_fifo_depth = 64,
            cmd_fifo_depth   = 32,
            fifo_ram_style   = "block",
            pipelined_issue  = pipelined_issue,
        )
        self.assertEqual(dut.pipelined_issue, pipelined_issue)

        cfg = AXI4ResponderConfig(
            addr_width         = 48,
            mem_addr_bits      = 31,
            data_width         = data_width,
            id_width           = 1,
            max_rd_outstanding = 32,
            read_latency       = 8,
            max_cycles         = 800,
        )
        resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem, monitor_ref_mem=True)

        def tb():
            yield from _send_rd_cmd(dut, base, row_bytes, num_rows=num_rows, row_stride=row_stride)
            beats = yield from _collect_rd_words(dut, num_rows * beats_per_row, max_cycles=500)
            got = b"".join(w.to_bytes(bpb, "little") for w, _, _ in beats)
            self.assertEqual(got, expected)
            self.assertEqual(beats[0][1], 1)
            self.assertEqual(beats[-1][2], 1)
            self.assertTrue(all(last == 0 for _, _, last in beats[:-1]))
            for _ in range(50):
                yield
                if (yield dut.rd_idle):
                    break
            else:
                raise AssertionError("rd_idle timeout")
            self.assertEqual((yield dut.dma_err), 0)
            self.assertEqual((yield dut.rd_inflight_beats), 0)

        run_simulation(dut, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertLessEqual(resp.cycles, 800)
        self.assertEqual(len(resp.responder.ar_log), num_rows)
        self.assertEqual(
            [tx["addr"] for tx in resp.responder.ar_log],
            [base + r * row_stride for r in range(num_rows)],
        )
        metrics = _ar_issue_metrics(resp.responder.ar_log)
        metrics["total_cycles"] = resp.cycles
        metrics["max_rd_outstanding"] = resp.responder.max_rd_outstanding_observed
        return metrics

    def test_sustained_1_ar_per_cycle_multirow_ab_speedup(self):
        for beats_per_row in (1, 2):
            with self.subTest(beats_per_row=beats_per_row):
                pipe = self._run_multirow_read_benchmark(
                    pipelined_issue=True, num_rows=16, beats_per_row=beats_per_row,
                )
                legacy = self._run_multirow_read_benchmark(
                    pipelined_issue=False, num_rows=16, beats_per_row=beats_per_row,
                )
                # Pipelined mode MUST sustain exact 1.000 AR/cycle across all 16 rows (0 bubbles!).
                self.assertEqual(pipe["span_cycles"], 16)
                self.assertAlmostEqual(pipe["ar_per_cycle"], 1.0, places=6)
                self.assertEqual(pipe["max_consecutive_1ar_per_cyc"], 16)
                self.assertEqual(pipe["max_delta"], 1)
                # Legacy mode takes 2 cycles per AR (31 cycles span for 16 ARs).
                self.assertEqual(legacy["min_delta"], 2)
                self.assertGreater(legacy["span_cycles"], pipe["span_cycles"])
                self.assertGreaterEqual(legacy["span_cycles"] / pipe["span_cycles"], 1.9)

    def test_back_to_back_read_descriptors_sustained_1_ar_per_cycle(self):
        """8 back-to-back `rd_cmd` descriptors (mix of 1-row and 2-row) issue at 1.000 AR/cycle."""
        bpb = 32
        mem = SparseByteMemory(default_byte=0x00)
        # 8 descriptors totaling 12 AR bursts and 14 beats.
        cmds = [
            (0x1000, 32, 1, 32),   # 1 AR, 1 beat
            (0x1200, 32, 2, 64),   # 2 ARs, 2 beats
            (0x1400, 64, 1, 64),   # 1 AR, 2 beats
            (0x1600, 32, 1, 32),   # 1 AR, 1 beat
            (0x1800, 32, 3, 128),  # 3 ARs, 3 beats
            (0x1C00, 64, 1, 64),   # 1 AR, 2 beats
            (0x1E00, 32, 2, 64),   # 2 ARs, 2 beats
            (0x2000, 32, 1, 32),   # 1 AR, 1 beat
        ]
        expected_per_cmd = []
        total_beats = 0
        for idx, (base, rbytes, nrows, rstride) in enumerate(cmds):
            buf = bytearray()
            for r in range(nrows):
                chunk = bytes(((idx * 31 + r * 19 + j * 7 + 5) & 0xFF) for j in range(rbytes))
                mem.write_bytes(base + r * rstride, chunk)
                buf.extend(chunk)
            expected_per_cmd.append(bytes(buf))
            total_beats += (rbytes // bpb) * nrows

        def run_mode(pipelined_issue: bool):
            dut = TensorDMAAXI(
                data_width       = 256,
                phys_addr_width  = 48,
                rdata_fifo_depth = 64,
                cmd_fifo_depth   = 32,
                fifo_ram_style   = "block",
                pipelined_issue  = pipelined_issue,
            )
            cfg = AXI4ResponderConfig(
                addr_width         = 48,
                mem_addr_bits      = 31,
                data_width         = 256,
                id_width           = 1,
                max_rd_outstanding = 32,
                read_latency       = 6,
                max_cycles         = 800,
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
                for _ in range(500):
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
            # Verify per-descriptor exact data and `first` / `last` packet framing.
            pos = 0
            for exp in expected_per_cmd:
                nbeats = len(exp) // bpb
                seg = collected[pos : pos + nbeats]
                got = b"".join(w.to_bytes(bpb, "little") for w, _, _ in seg)
                self.assertEqual(got, exp)
                self.assertEqual(seg[0][1], 1, "missing first beat flag on descriptor")
                self.assertEqual(seg[-1][2], 1, "missing last beat flag on descriptor")
                self.assertTrue(all(f == 0 for _, f, _ in seg[1:]))
                self.assertTrue(all(l == 0 for _, _, l in seg[:-1]))
                pos += nbeats
            return _ar_issue_metrics(resp.responder.ar_log)

        pipe_m = run_mode(True)
        legacy_m = run_mode(False)
        self.assertEqual(pipe_m["count"], 12)
        self.assertEqual(pipe_m["span_cycles"], 12)
        self.assertAlmostEqual(pipe_m["ar_per_cycle"], 1.0, places=6)
        self.assertEqual(pipe_m["max_consecutive_1ar_per_cyc"], 12)
        self.assertGreater(legacy_m["span_cycles"], pipe_m["span_cycles"] * 2)

    def test_pipelined_multirow_write_eliminates_prep_and_w0_bubbles(self):
        """Compare 16-row 2D writes under `pipelined_issue=True` vs `False`."""
        num_rows = 16
        bpb = 32
        row_bytes = 32
        row_stride = 0x100
        base = 0x2000
        words = [_pattern_word(61, i, bpb) for i in range(num_rows)]

        def run_wr(pipelined_issue: bool):
            mem = SparseByteMemory(default_byte=0xA5)
            dut = TensorDMAAXI(
                data_width       = 256,
                phys_addr_width  = 48,
                wdata_fifo_depth = 64,
                cmd_fifo_depth   = 32,
                fifo_ram_style   = "block",
                pipelined_issue  = pipelined_issue,
            )
            cfg = AXI4ResponderConfig(
                addr_width         = 48,
                mem_addr_bits      = 31,
                data_width         = 256,
                id_width           = 1,
                max_wr_outstanding = 16,
                write_b_latency    = 4,
                max_cycles         = 600,
            )
            resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem, monitor_ref_mem=True)

            def cmd_gen():
                yield from _send_wr_cmd(dut, base, row_bytes, num_rows=num_rows, row_stride=row_stride)

            def data_gen():
                yield from _send_wr_words(dut, words)
                for _ in range(200):
                    yield
                    if (yield dut.wr_done) and (yield dut.b_pending) == 0:
                        break
                else:
                    raise AssertionError("wr_done timeout")
                self.assertEqual((yield dut.dma_err), 0)

            run_simulation(dut, [cmd_gen(), data_gen(), resp.generator()])
            resp.responder.assert_clean_and_drained()
            for r in range(num_rows):
                exp = words[r].to_bytes(bpb, "little")
                self.assertEqual(resp.mem.read_bytes(base + r * row_stride, bpb), exp)
            aw_cycles = [int(tx["cycle"]) for tx in resp.responder.aw_log]
            self.assertEqual(len(aw_cycles), num_rows)
            return aw_cycles[-1] - aw_cycles[0] + 1, resp.cycles

        pipe_aw_span, pipe_total = run_wr(True)
        legacy_aw_span, legacy_total = run_wr(False)
        # Pipelined 1-beat rows execute AW->W->AW->W with 0 PREP_BURST / W0 bubbles (2 cyc/row
        # once wr_fifo is primed) vs 4 cyc/row in legacy FSM -> ~2x AW span reduction.
        self.assertLess(pipe_aw_span, legacy_aw_span)
        self.assertLess(pipe_total, legacy_total)
        self.assertLessEqual(pipe_aw_span, 2 * num_rows + 2)

    def test_cmd_fifo_depth_credit_saturation_and_clean_resume(self):
        """Small `cmd_fifo_depth=4` bounds in-flight ARs without overflow when R is held."""
        mem = SparseByteMemory(default_byte=0x00)
        num_rows = 12
        for r in range(num_rows):
            mem.write_bytes(0x1000 + r * 0x80, bytes(((r * 17 + j) & 0xFF) for j in range(32)))

        dut = TensorDMAAXI(
            data_width       = 256,
            phys_addr_width  = 48,
            rdata_fifo_depth = 32,
            wdata_fifo_depth = 32,
            cmd_fifo_depth   = 4,
            fifo_ram_style   = "block",
            pipelined_issue  = True,
        )
        cfg = AXI4ResponderConfig(
            addr_width         = 48,
            mem_addr_bits      = 31,
            data_width         = 256,
            id_width           = 1,
            max_rd_outstanding = 16,
            read_latency       = 1,
            max_cycles         = 600,
        )
        resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem, monitor_ref_mem=True)
        _set_responder_holds(resp, hold_r=True)

        def tb():
            yield from _send_rd_cmd(dut, 0x1000, 32, num_rows=num_rows, row_stride=0x80)
            for _ in range(30):
                yield
            # Exactly cmd_fifo_depth=4 ARs accepted while R is held; 5th AR blocked cleanly.
            self.assertEqual(len(resp.responder.ar_log), 4)
            self.assertEqual((yield dut.rd_meta_fifo.level), 4)
            self.assertEqual((yield dut.m_axi.ar.valid), 0)
            # First 4 ARs must still have issued at 1.000 AR/cycle!
            m4 = _ar_issue_metrics(resp.responder.ar_log)
            self.assertEqual(m4["span_cycles"], 4)

            # Release R and collect all 12 rows bit-exactly.
            resp.responder.hold_r = False
            beats = yield from _collect_rd_words(dut, num_rows, max_cycles=300)
            for r in range(num_rows):
                exp = bytes(((r * 17 + j) & 0xFF) for j in range(32))
                self.assertEqual(beats[r][0].to_bytes(32, "little"), exp)
            self.assertEqual(beats[0][1], 1)
            self.assertEqual(beats[-1][2], 1)
            for _ in range(30):
                yield
                if (yield dut.rd_idle):
                    break
            else:
                raise AssertionError("rd_idle timeout after credit resume")

        run_simulation(dut, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertEqual(len(resp.responder.ar_log), num_rows)


# 2. 4 KiB Boundary & 256-Beat Split Under Pipelined Issue -----------------------------------------

class TestTensorDMAAXIPipelined4KSplits(unittest.TestCase):
    def test_4k_and_256beat_splits_across_all_widths_at_1_ar_per_cycle(self):
        # Each case exercises BOTH 4 KiB crossing AND (for 32/64/128-bit) 256-beat AXI4 cap:
        #   - 256-bit: base=0x0FC0, 132 beats (4224 B) -> [2, 128, 2] beats @ [0x0FC0, 0x1000, 0x2000]
        #   - 128-bit: base=0x0FE0, 260 beats (4160 B) -> [2, 256, 2] beats @ [0x0FE0, 0x1000, 0x2000]
        #   -  64-bit: base=0x07F8, 260 beats (2080 B) -> [256, 1, 3] beats @ [0x07F8, 0x0FF8, 0x1000]
        #   -  32-bit: base=0x0BFC, 260 beats (1040 B) -> [256, 1, 3] beats @ [0x0BFC, 0x0FFC, 0x1000]
        cases = [
            (256, 0x0FC0, 132, [2, 128, 2],  [0x0FC0, 0x1000, 0x2000]),
            (128, 0x0FE0, 260, [2, 256, 2],  [0x0FE0, 0x1000, 0x2000]),
            (64,  0x07F8, 260, [256, 1, 3],  [0x07F8, 0x0FF8, 0x1000]),
            (32,  0x0BFC, 260, [256, 1, 3],  [0x0BFC, 0x0FFC, 0x1000]),
        ]
        for dw, base, nbeats, exp_beats, exp_addrs in cases:
            with self.subTest(data_width=dw):
                bpb = dw // 8
                nbytes = nbeats * bpb
                src_bytes = bytes(((i * 29 + dw + 3) & 0xFF) for i in range(nbytes))
                mem = SparseByteMemory(default_byte=0xEE)
                mem.write_bytes(base, src_bytes)
                dst_base = base + 0x4000
                exp_wr_addrs = [a + 0x4000 for a in exp_addrs]

                dut = TensorDMAAXI(
                    data_width       = dw,
                    phys_addr_width  = 48,
                    rdata_fifo_depth = 64,
                    wdata_fifo_depth = 64,
                    cmd_fifo_depth   = 32,
                    fifo_ram_style   = "block" if dw >= 128 else "auto",
                    pipelined_issue  = True,
                )
                cfg = AXI4ResponderConfig(
                    addr_width         = 48,
                    mem_addr_bits      = 31,
                    data_width         = dw,
                    id_width           = 1,
                    max_rd_outstanding = 8,
                    max_wr_outstanding = 4,
                    read_latency       = 3,
                    write_b_latency    = 2,
                    max_cycles         = 1400,
                )
                resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem, monitor_ref_mem=True)

                def tb():
                    yield from _send_rd_cmd(dut, base, nbytes, num_rows=1, row_stride=nbytes)
                    beats = yield from _collect_rd_words(dut, nbeats, max_cycles=700)
                    got = b"".join(w.to_bytes(bpb, "little") for w, _, _ in beats)
                    self.assertEqual(got, src_bytes)
                    self.assertEqual(beats[0][1], 1)
                    self.assertEqual(beats[-1][2], 1)

                    wr_words = [w for w, _, _ in beats]
                    yield from _send_wr_cmd(dut, dst_base, nbytes, num_rows=1, row_stride=nbytes)
                    yield from _send_wr_words(dut, wr_words)
                    for _ in range(400):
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
                # All 3 split AR segments must issue consecutively at 1.000 AR/cycle!
                m_ar = _ar_issue_metrics(resp.responder.ar_log)
                self.assertEqual(m_ar["span_cycles"], 3)
                self.assertAlmostEqual(m_ar["ar_per_cycle"], 1.0, places=6)

                self.assertEqual([tx["beats"] for tx in resp.responder.aw_log], exp_beats)
                self.assertEqual([tx["addr"] for tx in resp.responder.aw_log], exp_wr_addrs)
                self.assertEqual(resp.mem.read_bytes(dst_base, nbytes), src_bytes)
                # Guard bytes before/after destination remain untouched.
                self.assertEqual(resp.mem.read_bytes(dst_base - bpb, bpb), b"\xEE" * bpb)
                self.assertEqual(resp.mem.read_bytes(dst_base + nbytes, bpb), b"\xEE" * bpb)


# 3. Multi-Width Heavy Random Backpressure Regression (64/128/256-bit) -----------------------------

class TestTensorDMAAXIPipelinedMultiWidthBackpressure(unittest.TestCase):
    def test_multiwidth_reads_and_writes_under_heavy_random_backpressure(self):
        for seed, dw in ((101, 64), (202, 128), (303, 256)):
            with self.subTest(data_width=dw, seed=seed):
                bpb = dw // 8
                # 4 rows x 10 beats/row = 40 beats crossing a 4 KiB boundary on row 0.
                n_rows = 4
                row_beats = 10
                row_bytes = row_beats * bpb
                row_stride = 0x200
                rd_base = 0x1000 - 3 * bpb  # row 0 crosses 0x1000 (3 + 7 beats)
                wr_base = 0x5000 - 2 * bpb  # row 0 crosses 0x5000 (2 + 8 beats)

                mem = SparseByteMemory(default_byte=0xC3)
                expected_rd = []
                for r in range(n_rows):
                    chunk = bytes(((r * 47 + j * 13 + seed) & 0xFF) for j in range(row_bytes))
                    mem.write_bytes(rd_base + r * row_stride, chunk)
                    expected_rd.append(chunk)
                wr_words = [_pattern_word(seed + 9, i, bpb) for i in range(n_rows * row_beats)]

                dut = TensorDMAAXI(
                    data_width       = dw,
                    phys_addr_width  = 48,
                    rdata_fifo_depth = 64,
                    wdata_fifo_depth = 64,
                    cmd_fifo_depth   = 32,
                    fifo_ram_style   = "block" if dw >= 128 else "auto",
                    pipelined_issue  = True,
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
                    # Issue read and write concurrently with heavy consumer/producer stalls!
                    yield from _send_rd_cmd(dut, rd_base, row_bytes, num_rows=n_rows, row_stride=row_stride)
                    beats = yield from _collect_rd_words(
                        dut, n_rows * row_beats, ready_pattern=(1, 0, 1, 0, 0), max_cycles=900,
                    )
                    got_rd = b"".join(w.to_bytes(bpb, "little") for w, _, _ in beats)
                    self.assertEqual(got_rd, b"".join(expected_rd))
                    self.assertEqual(beats[0][1], 1)
                    self.assertEqual(beats[-1][2], 1)

                    yield from _send_wr_cmd(dut, wr_base, row_bytes, num_rows=n_rows, row_stride=row_stride)
                    yield from _send_wr_words(dut, wr_words, gap_period=3)
                    for _ in range(500):
                        yield
                        if (yield dut.wr_done) and (yield dut.rd_idle) and (yield dut.b_pending) == 0:
                            break
                    else:
                        raise AssertionError(f"drain timeout (dw={dw})")
                    self.assertEqual((yield dut.dma_err), 0)
                    self.assertEqual((yield dut.rd_inflight_beats), 0)
                    self.assertEqual((yield dut.wr_drained), 1)

                run_simulation(dut, [tb(), resp.generator()])
                resp.responder.assert_clean_and_drained()
                self.assertLessEqual(resp.cycles, 1800)
                for r in range(n_rows):
                    row_exp = b"".join(
                        w.to_bytes(bpb, "little")
                        for w in wr_words[r * row_beats : (r + 1) * row_beats]
                    )
                    self.assertEqual(resp.mem.read_bytes(wr_base + r * row_stride, row_bytes), row_exp)
                self.assertEqual(resp.mem.read_bytes(wr_base - bpb, bpb), b"\xC3" * bpb)


# 4. Abort / Error / Drain & Recovery Under Pipelined Issue ----------------------------------------

class TestTensorDMAAXIPipelinedAbortErrorDrain(unittest.TestCase):
    def test_mid_pipeline_read_abort_stops_new_ar_drains_and_recovers(self):
        dut = TensorDMAAXI(
            data_width       = 256,
            phys_addr_width  = 48,
            rdata_fifo_depth = 64,
            wdata_fifo_depth = 64,
            cmd_fifo_depth   = 32,
            fifo_ram_style   = "block",
            pipelined_issue  = True,
        )
        mem = SparseByteMemory(default_byte=0x00)
        for r in range(16):
            mem.write_bytes(0x1000 + r * 0x100, bytes(((r * 13 + j) & 0xFF) for j in range(64)))
        follow_exp = bytes(((j * 19 + 41) & 0xFF) for j in range(128))
        mem.write_bytes(0x6000, follow_exp)

        cfg = AXI4ResponderConfig(
            addr_width         = 48,
            mem_addr_bits      = 31,
            data_width         = 256,
            id_width           = 1,
            max_rd_outstanding = 16,
            read_latency       = 10,
            max_cycles         = 1200,
        )
        resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem)
        _set_responder_holds(resp, hold_r=True)
        ar_count_at_abort = {}

        def tb():
            yield dut.rd_data.ready.eq(0)
            # Queue first 16-row command AND immediately push a second command into rd_hold.
            yield from _send_rd_cmd(dut, 0x1000, 64, num_rows=16, row_stride=0x100)
            yield from _send_rd_cmd(dut, 0x4000, 32, num_rows=4, row_stride=64)

            # Wait until 4 ARs have fired, then pulse abort mid-pipeline!
            for _ in range(40):
                yield
                if len(resp.responder.ar_log) >= 4:
                    break
            else:
                raise AssertionError("pipelined ARs did not launch before abort")

            yield dut.abort.eq(1)
            yield
            ar_count_at_abort["n"] = len(resp.responder.ar_log)
            yield dut.abort.eq(0)
            for _ in range(10):
                yield
                if (yield dut.draining):
                    break
            else:
                raise AssertionError("abort did not enter draining")
            # At most the single AR already registered on m_axi.ar when abort pulsed may complete;
            # NO further rows or held descriptor may ever issue!
            self.assertEqual((yield dut.rd_cmd.ready), 0)
            self.assertEqual((yield dut.rd_data.valid), 0)

            resp.responder.hold_r = False
            for _ in range(300):
                yield
                if not (yield dut.draining):
                    break
            else:
                raise AssertionError("read abort drain timeout")

            self.assertLessEqual(len(resp.responder.ar_log), ar_count_at_abort["n"] + 1)
            self.assertLess(len(resp.responder.ar_log), 16)
            self.assertEqual((yield dut.rd_inflight_beats), 0)
            self.assertEqual((yield dut.rd_meta_fifo.level), 0)
            self.assertEqual((yield dut.rd_fifo.level), 0)
            self.assertEqual((yield dut.rd_idle), 1)
            self.assertEqual((yield dut.dma_err), 0)

            # Follow-up read after abort must return 100% clean, exact data with exact framing.
            yield from _send_rd_cmd(dut, 0x6000, 128, num_rows=1, row_stride=128)
            beats = yield from _collect_rd_words(dut, 4, max_cycles=200)
            got = b"".join(w.to_bytes(32, "little") for w, _, _ in beats)
            self.assertEqual(got, follow_exp)
            self.assertEqual(beats[0][1], 1)
            self.assertEqual(beats[-1][2], 1)

        run_simulation(dut, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()
        self.assertLessEqual(resp.cycles, 1200)

    def test_mid_pipeline_write_abort_zero_strobe_both_aw_stalled_and_w_active(self):
        # Subcase A: abort while W burst 0 is active and rows 1..3 + queued wr_cmd are pending.
        dut_a = TensorDMAAXI(
            data_width       = 256,
            phys_addr_width  = 48,
            wdata_fifo_depth = 64,
            cmd_fifo_depth   = 32,
            fifo_ram_style   = "block",
            pipelined_issue  = True,
        )
        mem_a = SparseByteMemory(default_byte=0x5A)
        cfg_a = AXI4ResponderConfig(
            addr_width         = 48,
            mem_addr_bits      = 31,
            data_width         = 256,
            id_width           = 1,
            max_wr_outstanding = 4,
            write_b_latency    = 3,
            max_cycles         = 1000,
        )
        resp_a = MigenAXI4MIGResponder(
            dut_a.m_axi, cfg_a, mem=mem_a, abort_sig=dut_a.draining,
        )
        _set_responder_holds(resp_a, hold_w=True, hold_b=True)
        word0 = _pattern_word(15, 0, 32)
        follow_words = [_pattern_word(88, i, 32) for i in range(4)]

        def tb_a():
            # 4 rows x 8 beats + a second command queued in wr_hold.
            yield from _send_wr_cmd(dut_a, 0x2000, 256, num_rows=4, row_stride=0x200)
            yield from _send_wr_cmd(dut_a, 0x4000, 64, num_rows=1, row_stride=64)
            yield from _send_wr_words(dut_a, [word0])

            for _ in range(100):
                yield
                if len(resp_a.responder.aw_log) == 1 and (yield dut_a.m_axi.w.valid):
                    break
            else:
                raise AssertionError("AW0/W0 did not stall as expected")

            yield dut_a.abort.eq(1)
            yield
            yield dut_a.abort.eq(0)
            for _ in range(10):
                yield
                if (yield dut_a.draining):
                    break
            else:
                raise AssertionError("write abort did not enter draining")

            resp_a.responder.hold_w = False
            for _ in range(100):
                yield
                if len(resp_a.responder.w_log) == 8:
                    break
            else:
                raise AssertionError("zero-strobe W drain did not reach 8 beats")
            # Must still be draining while B is held!
            self.assertEqual((yield dut_a.draining), 1)
            self.assertEqual((yield dut_a.wr_done), 0)
            self.assertEqual((yield dut_a.b_pending), 1)

            resp_a.responder.hold_b = False
            for _ in range(100):
                yield
                if not (yield dut_a.draining) and (yield dut_a.wr_done):
                    break
            else:
                raise AssertionError("write abort B drain timeout")

            # Only AW0 was ever issued; rows 1..3 and queued 0x4000 cmd were cancelled.
            self.assertEqual(len(resp_a.responder.aw_log), 1)
            self.assertEqual((yield dut_a.b_pending), 0)
            self.assertEqual((yield dut_a.wr_fifo.level), 0)

            # Follow-up write succeeds cleanly.
            yield from _send_wr_cmd(dut_a, 0x5000, 128, num_rows=1, row_stride=128)
            yield from _send_wr_words(dut_a, follow_words)
            for _ in range(150):
                yield
                if (yield dut_a.wr_done) and (yield dut_a.b_pending) == 0:
                    break
            else:
                raise AssertionError("follow-up write after abort timeout")
            self.assertEqual((yield dut_a.dma_err), 0)

        run_simulation(dut_a, [tb_a(), resp_a.generator()])
        resp_a.responder.assert_clean_and_drained()
        self.assertEqual(resp_a.mem.read_bytes(0x2000, 32), word0.to_bytes(32, "little"))
        self.assertEqual(resp_a.mem.read_bytes(0x2020, 224), b"\x5A" * 224)
        self.assertEqual(resp_a.mem.read_bytes(0x2200, 64), b"\x5A" * 64)
        self.assertEqual(resp_a.mem.read_bytes(0x4000, 64), b"\x5A" * 64)
        self.assertEqual(
            resp_a.mem.read_bytes(0x5000, 128),
            b"".join(w.to_bytes(32, "little") for w in follow_words),
        )

        # Subcase B: abort while AWVALID=1, AWREADY=0 with beat 0 preloaded in w_buf!
        # Must preserve AWVALID stability until AWREADY=1, discard preloaded beat 0, and
        # emit ALL 4 W beats with WSTRB=0 so memory at 0x3000 remains 100% untouched (0x7E).
        dut_b = TensorDMAAXI(
            data_width       = 256,
            phys_addr_width  = 48,
            wdata_fifo_depth = 64,
            cmd_fifo_depth   = 32,
            fifo_ram_style   = "block",
            pipelined_issue  = True,
        )
        mem_b = SparseByteMemory(default_byte=0x7E)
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
            yield from _send_wr_cmd(dut_b, 0x3000, 128, num_rows=2, row_stride=0x200)
            yield from _send_wr_words(dut_b, [_pattern_word(99, i, 32) for i in range(4)])
            # Wait a few cycles so AWVALID=1 is stalled and beat 0 preloads into w_buf.
            for _ in range(20):
                yield
            self.assertEqual((yield dut_b.m_axi.aw.valid), 1)
            self.assertEqual((yield dut_b.m_axi.w.valid), 0)

            yield dut_b.abort.eq(1)
            yield
            yield dut_b.abort.eq(0)
            for _ in range(5):
                yield
            self.assertEqual((yield dut_b.draining), 1)
            # AWVALID MUST remain asserted (AXI4 stability) while AWREADY=0.
            self.assertEqual((yield dut_b.m_axi.aw.valid), 1)

            resp_b.responder.hold_aw = False
            for _ in range(150):
                yield
                if not (yield dut_b.draining) and (yield dut_b.wr_done):
                    break
            else:
                raise AssertionError("stalled-AW abort drain timeout")
            self.assertEqual((yield dut_b.b_pending), 0)

        run_simulation(dut_b, [tb_b(), resp_b.generator()])
        resp_b.responder.assert_clean_and_drained()
        self.assertEqual(len(resp_b.responder.aw_log), 1)
        self.assertEqual(len(resp_b.responder.w_log), 4)
        self.assertTrue(all(w["strb"] == 0 for w in resp_b.responder.w_log))
        self.assertEqual(resp_b.mem.read_bytes(0x3000, 128), b"\x7E" * 128)
        self.assertEqual(resp_b.mem.read_bytes(0x3200, 128), b"\x7E" * 128)

    def test_slverr_decerr_and_oob_row_error_latch_and_recovery(self):
        dut = TensorDMAAXI(
            data_width       = 256,
            phys_addr_width  = 48,
            vram_bytes       = 0x10000,
            rdata_fifo_depth = 64,
            wdata_fifo_depth = 64,
            cmd_fifo_depth   = 32,
            fifo_ram_style   = "block",
            pipelined_issue  = True,
        )
        mem = SparseByteMemory(default_byte=0x33)
        ok_rd_exp = bytes(((j * 5 + 1) & 0xFF) for j in range(64))
        mem.write_bytes(0x1000, ok_rd_exp)

        cfg = AXI4ResponderConfig(
            addr_width         = 48,
            mem_addr_bits      = 31,
            data_width         = 256,
            id_width           = 1,
            max_rd_outstanding = 8,
            max_wr_outstanding = 4,
            read_latency       = 2,
            write_b_latency    = 2,
            max_cycles         = 1200,
            r_error_rules      = (ErrorInjectionRule(resp=AXI_RESP_SLVERR, tx_index=0, beat_idx=1),),
            b_error_rules      = (ErrorInjectionRule(resp=AXI_RESP_DECERR, tx_index=0),),
        )
        resp = MigenAXI4MIGResponder(dut.m_axi, cfg, mem=mem)

        def tb():
            # 1) RRESP SLVERR latches sticky dma_err and clears on soft_reset.
            yield from _send_rd_cmd(dut, 0x1000, 64, num_rows=1, row_stride=64)
            yield from _collect_rd_words(dut, 2, max_cycles=150)
            for _ in range(20):
                yield
                if (yield dut.dma_err):
                    break
            else:
                raise AssertionError("RRESP SLVERR did not latch dma_err")
            yield dut.soft_reset.eq(1)
            yield
            yield dut.soft_reset.eq(0)
            yield
            self.assertEqual((yield dut.dma_err), 0)

            # 2) BRESP DECERR latches sticky dma_err and clears on soft_reset.
            yield from _send_wr_cmd(dut, 0x2000, 32, num_rows=1, row_stride=32)
            yield from _send_wr_words(dut, [_pattern_word(4, 0, 32)])
            for _ in range(100):
                yield
                if (yield dut.dma_err) and (yield dut.wr_done):
                    break
            else:
                raise AssertionError("BRESP DECERR did not latch dma_err")
            yield dut.soft_reset.eq(1)
            yield
            yield dut.soft_reset.eq(0)
            yield
            self.assertEqual((yield dut.dma_err), 0)

            # 3) Multi-row read where row 0 is in-bounds (0xFFC0) and row 1 is OOB (0x10000):
            #    row 0 issues, row 1 is blocked and latches dma_err.
            ar_before = len(resp.responder.ar_log)
            yield from _send_rd_cmd(dut, 0xFFC0, 32, num_rows=2, row_stride=64)
            yield from _collect_rd_words(dut, 1, max_cycles=100)
            for _ in range(30):
                yield
                if (yield dut.dma_err) and (yield dut.rd_inflight_beats) == 0:
                    break
            else:
                raise AssertionError("row-1 OOB did not latch dma_err")
            self.assertEqual(len(resp.responder.ar_log), ar_before + 1)
            yield dut.soft_reset.eq(1)
            yield
            yield dut.soft_reset.eq(0)
            yield
            self.assertEqual((yield dut.dma_err), 0)

            # 4) Recovery: clean subsequent read returns exact data with dma_err=0.
            yield from _send_rd_cmd(dut, 0x1000, 64, num_rows=1, row_stride=64)
            beats = yield from _collect_rd_words(dut, 2, max_cycles=100)
            got = b"".join(w.to_bytes(32, "little") for w, _, _ in beats)
            self.assertEqual(got, ok_rd_exp)
            self.assertEqual((yield dut.dma_err), 0)

        run_simulation(dut, [tb(), resp.generator()])
        resp.responder.assert_clean_and_drained()


# 5. Elaborated Verilog Sync-Read BRAM + Comb Loop Audit + xvlog -----------------------------------

class TestTensorDMAAXIPipelinedVerilogAudit(unittest.TestCase):
    def test_256bit_pipelined_verilog_sync_read_bram_and_zero_comb_loops(self):
        dut = TensorDMAAXI(
            data_width       = 256,
            phys_addr_width  = 48,
            rdata_fifo_depth = 64,
            wdata_fifo_depth = 64,
            cmd_fifo_depth   = 32,
            fifo_ram_style   = "block",
            pipelined_issue  = True,
        )
        self.assertIsInstance(dut.rd_fifo.fifo, migen_fifo.SyncFIFOBuffered)
        self.assertIsInstance(dut.wr_fifo.fifo, migen_fifo.SyncFIFOBuffered)

        ios = _collect_axi_dma_ios(dut)
        conv = migen_verilog.convert(dut, ios=ios, name="tensor_dma_axi_256b_pipelined")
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

        # B. Static combinational dependency graph audit: ZERO cycles and ZERO VALID<->READY paths.
        graph = _build_comb_dep_graph(v_src)
        cycles = _find_comb_cycles(graph)
        self.assertEqual(cycles, [], f"Combinational cycles detected in elaborated Verilog: {cycles}")

        # Resolve exact emitted Verilog port names directly from Migen's Namespace.
        port_names = set(re.findall(r"\b(?:input|output)\s+(?:wire\s+|reg\s+)?(?:\[\d+:0\]\s+)?(\w+)\b", v_src))

        def _net(sig: Signal) -> str:
            name = conv.ns.get_name(sig)
            self.assertIn(name, port_names, f"Signal {name!r} missing from elaborated Verilog ports")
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
            self.assertNotIn(
                forbidden,
                ar_reach,
                f"Combinational path detected: {ar_ready} -> {forbidden}",
            )

        aw_reach = _find_reachable(graph, aw_ready)
        for forbidden in (aw_valid, aw_addr, aw_len, w_valid, wr_cmd_ready):
            self.assertNotIn(
                forbidden,
                aw_reach,
                f"Combinational path detected: {aw_ready} -> {forbidden}",
            )

        w_reach = _find_reachable(graph, w_ready)
        for forbidden in (w_valid, w_data, w_strb, w_last, aw_valid, wr_cmd_ready):
            self.assertNotIn(
                forbidden,
                w_reach,
                f"Combinational path detected: {w_ready} -> {forbidden}",
            )

        self.assertNotIn(r_ready, _find_reachable(graph, r_valid))
        self.assertNotIn(b_ready, _find_reachable(graph, b_valid))

        # C. Negative self-check: confirm static analyzer detects synthetic comb loops & ready->valid.
        bad_v = (
            "module bad(input ar_ready, output ar_valid);\n"
            "  wire a, b;\n"
            "  assign a = b;\n"
            "  assign b = a;\n"
            "  assign ar_valid = ar_ready & a;\n"
            "endmodule\n"
        )
        bad_g = _build_comb_dep_graph(bad_v)
        self.assertTrue(_find_comb_cycles(bad_g))
        self.assertIn("ar_valid", _find_reachable(bad_g, "ar_ready"))

    def test_xvlog_syntax_check_pipelined_and_fallback_verilog(self):
        xvlog = _find_xvlog()
        if xvlog is None:
            self.skipTest("xvlog not available on PATH or LITEX_ENV_VIVADO")

        cases = [
            (
                "tensor_dma_axi_256b_pipelined.v",
                TensorDMAAXI(
                    data_width       = 256,
                    phys_addr_width  = 48,
                    rdata_fifo_depth = 64,
                    wdata_fifo_depth = 64,
                    cmd_fifo_depth   = 32,
                    fifo_ram_style   = "block",
                    pipelined_issue  = True,
                ),
            ),
            (
                "tensor_dma_axi_64b_pipelined.v",
                TensorDMAAXI(
                    data_width       = 64,
                    phys_addr_width  = 48,
                    rdata_fifo_depth = 32,
                    wdata_fifo_depth = 32,
                    cmd_fifo_depth   = 16,
                    pipelined_issue  = True,
                ),
            ),
            (
                "tensor_dma_axi_256b_fallback.v",
                TensorDMAAXI(
                    data_width       = 256,
                    phys_addr_width  = 48,
                    rdata_fifo_depth = 64,
                    wdata_fifo_depth = 64,
                    cmd_fifo_depth   = 32,
                    fifo_ram_style   = "block",
                    pipelined_issue  = False,
                ),
            ),
            (
                "tensor_dma_facade_256b_pipelined_ultra.v",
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
                    pipelined_issue       = True,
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
