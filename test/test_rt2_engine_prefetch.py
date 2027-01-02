#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage RT2 RW-2.1 & RW-2.2a verification: multi-slot buffers & dense-GEMM cross-K-tile prefetch."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from migen import *
from migen.fhdl import verilog as migen_verilog

from litenpu.common import (
    DMAOpSubMode,
    DType,
    HWFeature,
    HWOpMode,
    HardwareConfig,
    LOWBIT_GROUP_ENTRY_BYTES,
    SPATIAL_AUX_POOL_BYPASS,
    ChannelEpilogue,
    align_up,
    is_w4_double_k,
    quantize_multiplier,
    requantize_int32,
)
from litenpu.compiler import (
    pack_depthwise_weights_to_tiles,
    pack_spatial_im2col_weights_to_tiles,
)
from litenpu.compiler.emulator_math import unpack_weights_w4_from_tiles
from litenpu.core.buffers import (
    ActivationMultiSlotBuffer,
    ActivationPingPongBuffer,
    TileSlotTracker,
    WeightMultiSlotBuffer,
    WeightPingPongBuffer,
)
from litenpu.core.csr_defs import compute_hw_config_id
from litenpu.core.engine import TileEngine, resolve_prefetch_config
from test.test_core_u4 import (
    pack_epilogue_table,
    pack_tile_weights,
    read_mem_bytes,
    write_mem_bytes,
)


# Strict per-case simulation cycle cap (<= 2000 cycles per bounded micro-sim).
MAX_SIM_CYCLES = 2000


# Packing & Stream Helper Utilities ----------------------------------------------------------------

def _pack_win_cfg(
    kh: int,
    kw: int,
    sh: int = 1,
    sw: int = 1,
    dh: int = 1,
    dw: int = 1,
    aux: int = 0,
) -> int:
    return (
        ((kh & 0xF) << 28)
        | ((kw & 0xF) << 24)
        | ((sh & 0xF) << 20)
        | ((sw & 0xF) << 16)
        | ((dh & 0xF) << 12)
        | ((dw & 0xF) << 8)
        | (aux & 0xFF)
    )


def _pack_pad_zp(pad_t: int, pad_l: int, in_zp: int, in2_zp: int = 0) -> int:
    return (
        ((pad_t & 0xFF) << 24)
        | ((pad_l & 0xFF) << 16)
        | ((in2_zp & 0xFF) << 8)
        | (in_zp & 0xFF)
    )


def _pack_w4_ktile_bytes(w_nt_tk: np.ndarray, cfg: HardwareConfig, is_uint4: bool = False) -> bytes:
    """Pack `[TN, TK]` 4-bit weights into exact hardware `WeightUnpacker` burst order."""
    tn = int(cfg.tile_n)
    tk = int(cfg.tile_k)
    sk = int(cfg.simd_k)
    ln = int(cfg.lanes_n)
    assert w_nt_tk.shape == (tn, tk)
    k_steps = tk // sk
    n_groups = tn // ln
    if is_uint4:
        u4 = np.asarray(w_nt_tk, dtype=np.uint8) & 0x0F
    else:
        u4 = (np.asarray(w_nt_tk, dtype=np.int16) & 0x0F).astype(np.uint8)

    if is_w4_double_k(cfg):
        ks_pairs = k_steps // 2
        nibs = (
            u4.reshape(n_groups, ln, ks_pairs, 2, sk)
            .transpose(2, 0, 1, 3, 4)
            .reshape(-1)
        )
    else:
        nibs = (
            u4.reshape(n_groups, ln, k_steps, sk)
            .transpose(2, 0, 1, 3)
            .reshape(-1)
        )
    packed = (nibs[0::2] | (nibs[1::2] << 4)).astype(np.uint8)
    return packed.tobytes()


def _pack_group_quant_header(
    g_mult: np.ndarray, g_wzp: np.ndarray, dma_bytes: int
) -> bytes:
    """Pack `TN` 16-bit `{wzp_s6[15:10], mult_u10[9:0]}` entries aligned to `dma_bytes`."""
    tn = len(g_mult)
    raw = bytearray()
    for m, z in zip(g_mult, g_wzp):
        w16 = (int(m) & 0x3FF) | ((int(z) & 0x3F) << 10)
        raw += w16.to_bytes(LOWBIT_GROUP_ENTRY_BYTES, "little")
    aligned = align_up(len(raw), dma_bytes)
    if len(raw) < aligned:
        raw += b"\x00" * (aligned - len(raw))
    return bytes(raw)


def _pack_w4_ntile_weights(
    w_nt_k: np.ndarray,
    cfg: HardwareConfig,
    *,
    is_uint4: bool = False,
    group_size: int = 0,
    g_mult: np.ndarray | None = None,
    g_wzp: np.ndarray | None = None,
) -> bytes:
    """Pack `[TN, K]` 4-bit weights across all K-tiles (with optional group headers)."""
    tn, k_len = w_nt_k.shape
    tk = int(cfg.tile_k)
    dma_bytes = int(cfg.dma_bus_width) // 8
    assert tn == cfg.tile_n and (k_len % tk) == 0
    num_kt = k_len // tk
    chunks = []
    if group_size > 0:
        assert g_mult is not None and g_wzp is not None
        kt_per_grp = group_size // tk
        for kt in range(num_kt):
            if (kt % kt_per_grp) == 0:
                g_idx = kt // kt_per_grp
                chunks.append(
                    _pack_group_quant_header(g_mult[:, g_idx], g_wzp[:, g_idx], dma_bytes)
                )
            chunks.append(
                _pack_w4_ktile_bytes(
                    w_nt_k[:, kt * tk : (kt + 1) * tk], cfg, is_uint4=is_uint4
                )
            )
    else:
        for kt in range(num_kt):
            chunks.append(
                _pack_w4_ktile_bytes(
                    w_nt_k[:, kt * tk : (kt + 1) * tk], cfg, is_uint4=is_uint4
                )
            )
    return b"".join(chunks)


def make_pipelined_stream_dma_responder(
    dut: TileEngine,
    mem_bytes: bytearray,
    *,
    rd_latency: int = 0,
    cmd_queue_depth: int = 8,
    stall_prob: float = 0.0,
    seed: int = 0,
    inject_dma_err_after_cmds: int | None = None,
    trace: dict | None = None,
):
    """Pipelined latency-aware stream DMA responder modeling multi-outstanding `TensorDMA`.

    - Accepts up to `cmd_queue_depth` concurrent in-flight read commands while earlier commands
      are in their `rd_latency` pipeline or actively streaming beats on `rd_data`.
    - Enforces strict in-order beat return across queued commands.
    - Tracks exact `(accept_cycle, done_cycle)` per `rd_cmd`, checks `rd_cmd.valid` stability
      under backpressure, and supports deterministic `dma_err` injection.
    """
    rng = np.random.default_rng(seed)
    dma_bytes = dut.cfg.dma_bus_width // 8

    if trace is not None:
        trace.setdefault("rd_cmds", [])
        trace.setdefault("rd_cmd_done_cycles", {})
        trace.setdefault("wr_cmds", [])
        trace.setdefault("valid_drop_violations", 0)
        trace.setdefault("max_outstanding_cmds", 0)
        trace.setdefault("dma_err_cycle", None)

    @passive
    def responder():
        cyc = 0
        # Active FIFO of pending read commands: list of [cmd_idx, ready_cyc, beats_list]
        pending_rd_cmds: list[list] = []
        wr_addrs: list[int] = []
        wr_drain_cnt = 0
        next_cmd_idx = 0
        err_injected = False
        prev_rd_valid = 0
        prev_rd_ready = 0
        prev_rd_payload = None

        while True:
            stalled_rd_cmd = (stall_prob > 0.0) and (rng.random() < stall_prob)
            stalled_rd_data = (stall_prob > 0.0) and (rng.random() < stall_prob)
            stalled_wr_cmd = (stall_prob > 0.0) and (rng.random() < stall_prob)
            stalled_wr_data = (stall_prob > 0.0) and (rng.random() < stall_prob)

            cur_abort = int((yield dut.dma_abort))
            cur_srst = int((yield dut.soft_reset))
            pulse_err = (
                inject_dma_err_after_cmds is not None
                and (not err_injected)
                and (next_cmd_idx >= inject_dma_err_after_cmds)
            )
            if pulse_err:
                err_injected = True
                if trace is not None:
                    trace["dma_err_cycle"] = cyc
            if pulse_err or cur_abort or cur_srst:
                # Model real TensorDMA abort/reset draining any in-flight reads.
                pending_rd_cmds.clear()

            can_accept_rd_cmd = (
                (len(pending_rd_cmds) < cmd_queue_depth)
                and (not stalled_rd_cmd)
                and (not pulse_err)
                and (not cur_abort)
                and (not cur_srst)
            )
            head_ready = (
                len(pending_rd_cmds) > 0
                and len(pending_rd_cmds[0][2]) > 0
                and cyc >= pending_rd_cmds[0][1]
            )
            can_send_rd_data = head_ready and (not stalled_rd_data)
            can_accept_wr_cmd = (len(wr_addrs) == 0) and (wr_drain_cnt == 0) and (not stalled_wr_cmd)
            can_accept_wr_dat = (len(wr_addrs) > 0) and (not stalled_wr_data)

            yield dut.rd_cmd.ready.eq(1 if can_accept_rd_cmd else 0)
            yield dut.wr_cmd.ready.eq(1 if can_accept_wr_cmd else 0)
            yield dut.wr_data.ready.eq(1 if can_accept_wr_dat else 0)
            yield dut.wr_done.eq(1 if (len(wr_addrs) == 0 and wr_drain_cnt == 0) else 0)
            yield dut.dma_err.eq(1 if pulse_err else 0)

            if can_send_rd_data and (not pulse_err):
                addr, is_last = pending_rd_cmds[0][2][0]
                yield dut.rd_data.valid.eq(1)
                yield dut.rd_data.data.eq(read_mem_bytes(mem_bytes, addr, dma_bytes))
                yield dut.rd_data.last.eq(1 if is_last else 0)
            else:
                yield dut.rd_data.valid.eq(0)
                yield dut.rd_data.last.eq(0)

            yield

            cur_rd_valid = int((yield dut.rd_cmd.valid))
            cur_rd_ready = int((yield dut.rd_cmd.ready))
            cur_rd_payload = (
                int((yield dut.rd_cmd.base)),
                int((yield dut.rd_cmd.row_bytes)),
                int((yield dut.rd_cmd.num_rows)),
                int((yield dut.rd_cmd.row_stride)),
                int((yield dut.rd_cmd.onchip)),
            )
            if (
                prev_rd_valid == 1
                and prev_rd_ready == 0
                and (not err_injected)
                and int((yield dut.soft_reset)) == 0
                and int((yield dut.dma_abort)) == 0
            ):
                if cur_rd_valid == 0 or cur_rd_payload != prev_rd_payload:
                    if trace is not None:
                        trace["valid_drop_violations"] += 1

            prev_rd_valid = cur_rd_valid
            prev_rd_ready = cur_rd_ready
            prev_rd_payload = cur_rd_payload

            if cur_rd_valid and cur_rd_ready:
                base, rbytes, nrows, stride, onchip = cur_rd_payload
                wprow = rbytes // dma_bytes
                beats = []
                for r in range(nrows):
                    for c in range(wprow):
                        is_last = (r == nrows - 1) and (c == wprow - 1)
                        beats.append((base + r * stride + c * dma_bytes, is_last))
                cmd_id = next_cmd_idx
                next_cmd_idx += 1
                pending_rd_cmds.append([cmd_id, cyc + rd_latency, beats])
                if trace is not None:
                    trace["rd_cmds"].append(
                        {
                            "cmd_idx": cmd_id,
                            "accept_cycle": cyc,
                            "base": base,
                            "row_bytes": rbytes,
                            "num_rows": nrows,
                            "row_stride": stride,
                            "onchip": onchip,
                            "n_beats": len(beats),
                        }
                    )
                    trace["max_outstanding_cmds"] = max(
                        trace["max_outstanding_cmds"], len(pending_rd_cmds)
                    )

            if int((yield dut.rd_data.valid)) and int((yield dut.rd_data.ready)):
                if pending_rd_cmds and pending_rd_cmds[0][2]:
                    pending_rd_cmds[0][2].pop(0)
                    if not pending_rd_cmds[0][2]:
                        done_id = pending_rd_cmds.pop(0)[0]
                        if trace is not None:
                            trace["rd_cmd_done_cycles"][done_id] = cyc

            if int((yield dut.wr_cmd.valid)) and int((yield dut.wr_cmd.ready)):
                base = int((yield dut.wr_cmd.base))
                rbytes = int((yield dut.wr_cmd.row_bytes))
                nrows = int((yield dut.wr_cmd.num_rows))
                stride = int((yield dut.wr_cmd.row_stride))
                wprow = rbytes // dma_bytes
                for r in range(nrows):
                    for c in range(wprow):
                        wr_addrs.append(base + r * stride + c * dma_bytes)
                if trace is not None:
                    trace["wr_cmds"].append(
                        {
                            "accept_cycle": cyc,
                            "base": base,
                            "row_bytes": rbytes,
                            "num_rows": nrows,
                            "row_stride": stride,
                        }
                    )

            if int((yield dut.wr_data.valid)) and int((yield dut.wr_data.ready)):
                waddr = wr_addrs.pop(0)
                wval = int((yield dut.wr_data.data))
                write_mem_bytes(mem_bytes, waddr, wval, dma_bytes)
                if len(wr_addrs) == 0:
                    wr_drain_cnt = 2 if stall_prob > 0.0 else 0
            elif wr_drain_cnt > 0:
                wr_drain_cnt -= 1

            cyc += 1

    return responder


def _kick_and_wait_bounded(dut: TileEngine, *, max_cycles: int = MAX_SIM_CYCLES, expect_err: bool = False):
    """Pulse `ctrl.start` and wait strictly <= `max_cycles` for `done=1, busy=0`."""
    yield dut.ctrl.fields.start.eq(1)
    yield
    yield dut.ctrl.fields.start.eq(0)
    yield

    max_inflight = 0
    max_tags = 0
    pf_ever_ran = False
    for cyc in range(max_cycles):
        if dut.enable_k_prefetch:
            if int((yield dut.k_prefetch.running)):
                pf_ever_ran = True
            max_inflight = max(max_inflight, int((yield dut.k_prefetch.inflight_kt)))
            max_tags = max(max_tags, int((yield dut.k_prefetch.tag_cnt)))
        if int((yield dut.status.fields.done)) and not int((yield dut.status.fields.busy)):
            return {
                "wait_cycles": cyc,
                "perf_cycles": int((yield dut.perf_cycles.status)),
                "perf_stall_cycles": int((yield dut.perf_stall_cycles.status)),
                "dma_err": int((yield dut.status.fields.dma_err)),
                "cfg_err": int((yield dut.status.fields.cfg_err)),
                "max_inflight_kt": max_inflight,
                "max_tag_cnt": max_tags,
                "pf_ever_ran": pf_ever_ran,
                "total_busy_lo": int((yield dut.total_busy_cycles_lo)),
                "total_stall_lo": int((yield dut.total_stall_cycles_lo)),
            }
        yield
    raise AssertionError(
        f"TileEngine did not complete within {max_cycles} cycles "
        f"(busy={int((yield dut.status.fields.busy))}, done={int((yield dut.status.fields.done))}, "
        f"expect_err={expect_err})"
    )


# Verilog Sync-Read BRAM & Combinational Loop Audit Helpers ----------------------------------------

_RAM_DECL_RE = re.compile(
    r'\(\*\s*ram_style\s*=\s*"(?P<style>block|ultra)"\s*\*\)\s*'
    r'reg\s*\[(?P<msb>\d+):0\]\s*(?P<name>\w+)\s*\[0:(?P<max_idx>\d+)\]\s*;',
    re.MULTILINE,
)


def _audit_verilog_sync_read_rams(verilog_src: str) -> list[dict[str, object]]:
    """Parse every `ram_style="block"|"ultra"` array and verify 100% clocked sync reads.

    Recognizes both Migen synchronous Block RAM read templates:
      1. `READ_FIRST`: clocked data read `dat_r <= mem[adr];` inside `always @(posedge ...)`.
      2. `WRITE_FIRST`: clocked address register `memadr <= adr;` inside `always @(posedge ...)`
         paired with `assign dat_r = mem[memadr];`.
    Any `assign ... = mem[idx]` with a non-clocked index or any combinational `always @(*)` read
    is flagged as an illegal async read.
    """
    results: list[dict[str, object]] = []
    comb_blocks = re.findall(r'always\s*@\s*\(\s*\*\s*\)\s*begin(.*?)end', verilog_src, re.DOTALL)
    # Collect all registers driven by non-blocking assignments inside clocked `always @(posedge ...)`.
    clocked_regs: set[str] = set()
    for clk_blk in re.findall(r'always\s*@\s*\(\s*posedge\b[^)]*\)\s*begin(.*?)end', verilog_src, re.DOTALL):
        clocked_regs.update(re.findall(r'\b([A-Za-z_][A-Za-z0-9_]*)\s*<=', clk_blk))

    for m in _RAM_DECL_RE.finditer(verilog_src):
        style = m.group("style")
        name = m.group("name")
        width = int(m.group("msb")) + 1
        depth = int(m.group("max_idx")) + 1

        # Classify every `assign ... = ... <name>[<idx>];` as either WRITE_FIRST sync (clocked idx)
        # or illegal async read (unregistered/combinational idx).
        async_assign_reads: list[str] = []
        sync_addr_reads = 0
        for assign_m in re.finditer(
            rf'^\s*assign\s+[^;]*\b{re.escape(name)}\s*\[\s*([^\]]+)\s*\][^;]*;',
            verilog_src,
            re.MULTILINE,
        ):
            idx_expr = assign_m.group(1).strip()
            if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', idx_expr) and idx_expr in clocked_regs:
                sync_addr_reads += 1
            else:
                async_assign_reads.append(assign_m.group(0).strip())

        comb_reads = [
            blk for blk in comb_blocks if re.search(rf'\b{re.escape(name)}\s*\[', blk)
        ]
        sync_data_reads = len(re.findall(rf'<=\s*[^;]*\b{re.escape(name)}\s*\[', verilog_src))
        results.append(
            {
                "style": style,
                "name": name,
                "width": width,
                "depth": depth,
                "sync_reads": sync_data_reads + sync_addr_reads,
                "sync_data_reads": sync_data_reads,
                "sync_addr_reads": sync_addr_reads,
                "async_assign_reads": async_assign_reads,
                "comb_reads": len(comb_reads),
            }
        )
    return results


def _find_comb_dependency_cycle(verilog_src: str, target_lhs: str, forbidden_rhs: str) -> list[str]:
    """Static combinational cone trace: return path from `target_lhs` to `forbidden_rhs` if any."""
    # Collect combinational `assign lhs = rhs;` and `always @(*) lhs = rhs;` edges.
    adj: dict[str, set[str]] = {}
    ident_re = re.compile(r'\b[A-Za-z_][A-Za-z0-9_]*\b')

    for lhs, rhs in re.findall(r'^\s*assign\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]+);', verilog_src, re.MULTILINE):
        adj.setdefault(lhs, set()).update(ident_re.findall(rhs))

    for blk in re.findall(r'always\s*@\s*\(\s*\*\s*\)\s*begin(.*?)end', verilog_src, re.DOTALL):
        # Track all identifiers mentioned inside the always @(*) block as conservative deps
        # of blocking-assigned LHS signals inside the same block.
        lhs_set = set(re.findall(r'\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]+\])?\s*=(?!=)', blk))
        all_ids = set(ident_re.findall(blk))
        # Exclude simple Verilog keywords.
        all_ids -= {"if", "else", "case", "endcase", "default", "begin", "end", "always"}
        for lhs in lhs_set:
            # Fine-grained check: only collect RHS deps from statements assigning this lhs or
            # enclosing conditions if the block is dedicated; otherwise conservative check
            # excluding purely sequential/non-self branches.
            pass
        # More accurate per-statement condition + RHS parser for Migen's structured `always @(*)`:
        cond_stack: list[set[str]] = []
        for raw_line in blk.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(("if", "else if")):
                cond_ids = set(ident_re.findall(line)) - {"if", "else", "begin"}
                cond_stack.append(cond_ids)
                continue
            if line.startswith("case"):
                cond_ids = set(ident_re.findall(line)) - {"case"}
                cond_stack.append(cond_ids)
                continue
            if line.startswith("end") or line.startswith("endcase"):
                if cond_stack:
                    cond_stack.pop()
                continue
            m_asgn = re.match(r'^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]+\])?\s*=\s*([^;]+);', line)
            if m_asgn:
                lhs = m_asgn.group(1)
                rhs_ids = set(ident_re.findall(m_asgn.group(2)))
                for cset in cond_stack:
                    rhs_ids |= cset
                adj.setdefault(lhs, set()).update(rhs_ids)

    # BFS from `target_lhs` looking for `forbidden_rhs`.
    queue: list[tuple[str, list[str]]] = [(target_lhs, [target_lhs])]
    visited: set[str] = {target_lhs}
    while queue:
        node, path = queue.pop(0)
        for nxt in adj.get(node, ()):
            if nxt == forbidden_rhs:
                return path + [nxt]
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, path + [nxt]))
    return []


# 1. RW-2.1: Multi-Slot Buffer Abstraction & 2-Slot Equivalence Tests ------------------------------

class TestRW21MultiSlotBufferAbstraction(unittest.TestCase):
    def test_resolve_prefetch_config_and_validation(self):
        # Default preserves exact 2-slot non-prefetch baseline.
        self.assertEqual(resolve_prefetch_config(), (2, 1, False))
        self.assertEqual(resolve_prefetch_config(num_slots=2, prefetch_depth=1), (2, 1, False))
        self.assertEqual(resolve_prefetch_config(num_slots=3, prefetch_depth=1), (3, 1, False))
        self.assertEqual(resolve_prefetch_config(num_slots=2, prefetch_depth=2), (2, 2, True))
        self.assertEqual(resolve_prefetch_config(num_slots=3, prefetch_depth=2), (3, 2, True))
        self.assertEqual(resolve_prefetch_config(num_slots=4, prefetch_depth=2), (4, 2, True))
        self.assertEqual(resolve_prefetch_config(num_slots=2, enable_k_prefetch=True), (2, 2, True))
        self.assertEqual(
            resolve_prefetch_config(num_slots=3, prefetch_depth=2, enable_k_prefetch=False),
            (3, 1, False),
        )
        self.assertEqual(
            resolve_prefetch_config(num_slots=2, prefetch_depth=1, enable_k_prefetch=True),
            (2, 1, True),
        )

        # Invalid parameters fail closed.
        for bad_kwargs in (
            dict(num_slots=1),
            dict(num_slots=9),
            dict(num_slots=True),
            dict(num_slots=2, prefetch_depth=0),
            dict(num_slots=2, prefetch_depth=3),
            dict(num_slots=3, prefetch_depth=5),
            dict(num_slots=3, prefetch_depth=True),
            dict(num_slots=3, enable_k_prefetch=1),
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises((TypeError, ValueError)):
                    resolve_prefetch_config(**bad_kwargs)

    def test_tile_slot_tracker_3slot_and_4slot_lifecycle(self):
        for n_slots in (2, 3, 4):
            with self.subTest(num_slots=n_slots):
                dut = TileSlotTracker(num_slots=n_slots)

                def tb():
                    # Initially all slots free & unready.
                    for s in range(n_slots):
                        self.assertEqual(int((yield dut.slot_allocated[s])), 0)
                        self.assertEqual(int((yield dut.slot_ready[s])), 0)

                    # Reserve slot 0, then slot 1.
                    yield dut.alloc_en.eq(1)
                    yield dut.alloc_slot.eq(0)
                    yield
                    yield dut.alloc_slot.eq(1)
                    yield
                    yield dut.alloc_en.eq(0)
                    yield

                    self.assertEqual(int((yield dut.slot_allocated[0])), 1)
                    self.assertEqual(int((yield dut.slot_ready[0])), 0)
                    self.assertEqual(int((yield dut.slot_allocated[1])), 1)
                    self.assertEqual(int((yield dut.slot_ready[1])), 0)

                    # Mark slot 0 ready.
                    yield dut.ready_en.eq(1)
                    yield dut.ready_slot.eq(0)
                    yield
                    yield dut.ready_en.eq(0)
                    yield
                    self.assertEqual(int((yield dut.slot_ready[0])), 1)

                    if n_slots >= 3:
                        # Simultaneous alloc(slot 2) + ready(slot 1) + free(slot 0) in 1 cycle!
                        yield dut.alloc_en.eq(1)
                        yield dut.alloc_slot.eq(2)
                        yield dut.ready_en.eq(1)
                        yield dut.ready_slot.eq(1)
                        yield dut.free_en.eq(1)
                        yield dut.free_slot.eq(0)
                        yield
                        yield dut.alloc_en.eq(0)
                        yield dut.ready_en.eq(0)
                        yield dut.free_en.eq(0)
                        yield
                        self.assertEqual(int((yield dut.slot_allocated[0])), 0)
                        self.assertEqual(int((yield dut.slot_ready[0])), 0)
                        self.assertEqual(int((yield dut.slot_allocated[1])), 1)
                        self.assertEqual(int((yield dut.slot_ready[1])), 1)
                        self.assertEqual(int((yield dut.slot_allocated[2])), 1)
                        self.assertEqual(int((yield dut.slot_ready[2])), 0)

                    # Clear resets all slots immediately.
                    yield dut.clear.eq(1)
                    yield
                    yield dut.clear.eq(0)
                    yield
                    for s in range(n_slots):
                        self.assertEqual(int((yield dut.slot_allocated[s])), 0)
                        self.assertEqual(int((yield dut.slot_ready[s])), 0)

                run_simulation(dut, tb())

    def test_multi_slot_buffer_bram_depth_and_sync_ports(self):
        self.assertIs(ActivationMultiSlotBuffer, ActivationPingPongBuffer)
        self.assertIs(WeightMultiSlotBuffer, WeightPingPongBuffer)

        # Canonical 32x32x32 @ 256-bit geometry (0 extra RAMB36 blocks up to num_slots=4!).
        cfg_32 = HardwareConfig(
            tile_m=32,
            tile_n=32,
            tile_k=32,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=256,
            features=HWFeature.FULL,
            small_ram_style="block",
        )
        for n_slots in (2, 3, 4):
            with self.subTest(num_slots=n_slots):
                act = ActivationPingPongBuffer(
                    cfg=cfg_32,
                    has_pointwise=True,
                    has_spatial2d=True,
                    has_transformer=True,
                    has_lowbit=True,
                    double_k_4b=True,
                    num_slots=n_slots,
                )
                wgt = WeightPingPongBuffer(
                    cfg=cfg_32,
                    has_transformer=True,
                    has_lowbit=True,
                    double_k_4b=True,
                    lowbit_geom_ok=True,
                    num_slots=n_slots,
                )
                self.assertEqual(act.num_slots, n_slots)
                self.assertEqual(wgt.num_slots, n_slots)
                for mod in (act, wgt):
                    mems = [s for s in mod.get_fragment().specials if isinstance(s, Memory)]
                    self.assertGreaterEqual(len(mems), 1)
                    for mem in mems:
                        self.assertIn(("ram_style", "block"), mem.attr)
                        self.assertLessEqual(len(mem.ports), 2)
                        self.assertLessEqual(mem.depth, 512)
                        for p in mem.ports:
                            self.assertFalse(p.async_read)

    def test_2slot_equivalence_0ulp_and_exact_cycle_parity(self):
        cfg = HardwareConfig(
            tile_m=8,
            tile_n=8,
            tile_k=8,
            simd_k=4,
            lanes_n=4,
            dma_bus_width=64,
            features=HWFeature.CORE_BASE,
        )
        rng = np.random.default_rng(20261229)
        tm, tn, tk = cfg.tile_m, cfg.tile_n, cfg.tile_k
        k_len = 4 * tk
        m_valid = 5
        in_stride = k_len + 16
        out_stride = tn + 16

        x_full = rng.integers(-128, 128, size=(tm + 1, in_stride), dtype=np.int8)
        w_mat = rng.integers(-127, 128, size=(tn, k_len), dtype=np.int8)
        bias = rng.integers(-5000, 5000, size=(tn,), dtype=np.int32)
        mult, shift = quantize_multiplier(rng.uniform(0.001, 0.02, size=(tn,)))
        y_ref = requantize_int32(
            x_full[:m_valid, :k_len].astype(np.int32) @ w_mat.astype(np.int32).T,
            bias[None, :],
            mult[None, :],
            shift[None, :],
            zp_out=-12,
            clamp_min=-120,
            clamp_max=120,
        )

        def _run(kwargs):
            mem = bytearray(32768)
            mem[0x0400 : 0x0400 + x_full.nbytes] = x_full.tobytes()
            w_bytes = pack_tile_weights(w_mat, cfg.simd_k)
            mem[0x1000 : 0x1000 + len(w_bytes)] = w_bytes
            epi_bytes = pack_epilogue_table(bias, mult, shift)
            mem[0x3000 : 0x3000 + len(epi_bytes)] = epi_bytes
            sentinel = np.full((tm + 1, out_stride), 0x5A, dtype=np.int8)
            mem[0x4000 : 0x4000 + sentinel.nbytes] = sentinel.tobytes()

            dut = TileEngine(cfg, **kwargs)
            resp = make_pipelined_stream_dma_responder(
                dut, mem, rd_latency=8, cmd_queue_depth=8, stall_prob=0.0, seed=11
            )
            stats = {}

            def tb():
                yield dut.in_base.storage.eq(0x0400)
                yield dut.weight_base.storage.eq(0x1000)
                yield dut.epi_base.storage.eq(0x3000)
                yield dut.out_base.storage.eq(0x4000)
                yield dut.in_row_stride.storage.eq(in_stride)
                yield dut.out_row_stride.storage.eq(out_stride)
                yield dut.k_len.storage.eq(k_len)
                yield dut.flags.fields.op_mode.eq(int(HWOpMode.GEMM))
                yield dut.flags.fields.accum_init.eq(1)
                yield dut.flags.fields.accum_out.eq(1)
                yield dut.flags.fields.per_channel.eq(1)
                yield dut.flags.fields.in_dtype.eq(int(DType.INT8))
                yield dut.flags.fields.w_dtype.eq(int(DType.INT8))
                yield dut.flags.fields.out_dtype.eq(int(DType.INT8))
                yield dut.flags.fields.m_valid.eq(m_valid)
                yield dut.quant_cfg.fields.out_zp.eq((-12) & 0xFF)
                yield dut.quant_cfg.fields.clamp_min.eq((-120) & 0xFF)
                yield dut.quant_cfg.fields.clamp_max.eq(120)
                yield
                stats.update((yield from _kick_and_wait_bounded(dut)))

            run_simulation(dut, [tb(), resp()])
            out_arr = np.frombuffer(
                bytes(mem[0x4000 : 0x4000 + sentinel.nbytes]), dtype=np.int8
            ).reshape(tm + 1, out_stride)
            np.testing.assert_array_equal(out_arr[:m_valid, :tn], y_ref)
            self.assertTrue(np.all(out_arr[m_valid:, :] == 0x5A))
            self.assertTrue(np.all(out_arr[:m_valid, tn:] == 0x5A))
            return stats

        s_default = _run({})
        s_explicit_2 = _run({"num_slots": 2, "prefetch_depth": 1})
        s_disabled_3 = _run({"num_slots": 3, "prefetch_depth": 2, "enable_k_prefetch": False})

        self.assertEqual(s_explicit_2["perf_cycles"], s_default["perf_cycles"])
        self.assertEqual(s_explicit_2["perf_stall_cycles"], s_default["perf_stall_cycles"])
        self.assertEqual(s_explicit_2["total_busy_lo"], s_default["total_busy_lo"])
        self.assertEqual(s_explicit_2["total_stall_lo"], s_default["total_stall_lo"])
        self.assertEqual(s_disabled_3["perf_cycles"], s_default["perf_cycles"])
        self.assertEqual(s_disabled_3["perf_stall_cycles"], s_default["perf_stall_cycles"])


# 2. RW-2.2a: Dense GEMM Cross-K-Tile Prefetch Tests -----------------------------------------------

class TestRW22aCrossKTilePrefetch(unittest.TestCase):
    def _run_dense_gemm_int8(
        self,
        *,
        num_slots: int,
        prefetch_depth: int,
        m_valid: int,
        k_tiles: int = 4,
        rd_latency: int = 12,
        stall_prob: float = 0.0,
        tile_blocked_in: bool = False,
        coalesce_multi_k: bool = True,
        seed: int = 202601,
    ) -> tuple[dict, dict]:
        cfg = HardwareConfig(
            tile_m=8,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            features=HWFeature.CORE_BASE,
        )
        rng = np.random.default_rng(seed)
        tm, tn, tk = cfg.tile_m, cfg.tile_n, cfg.tile_k
        k_len = k_tiles * tk
        in_stride = tk if tile_blocked_in else (k_len + 16)
        out_stride = tn + 16

        if tile_blocked_in:
            x_blocks = rng.integers(-128, 128, size=(k_tiles, tm, tk), dtype=np.int8)
            x_logical = np.concatenate([x_blocks[kt] for kt in range(k_tiles)], axis=1)
            x_bytes = x_blocks.tobytes()
        else:
            x_full = rng.integers(-128, 128, size=(tm + 1, in_stride), dtype=np.int8)
            x_logical = x_full[:tm, :k_len]
            x_bytes = x_full.tobytes()

        w_mat = rng.integers(-127, 128, size=(tn, k_len), dtype=np.int8)
        bias = rng.integers(-6000, 6000, size=(tn,), dtype=np.int32)
        mult, shift = quantize_multiplier(rng.uniform(0.001, 0.02, size=(tn,)))
        y_ref = requantize_int32(
            x_logical[:m_valid, :k_len].astype(np.int32) @ w_mat.astype(np.int32).T,
            bias[None, :],
            mult[None, :],
            shift[None, :],
            zp_out=-8,
            clamp_min=-128,
            clamp_max=127,
        )

        mem = bytearray(32768)
        mem[0x0400 : 0x0400 + len(x_bytes)] = x_bytes
        w_bytes = pack_tile_weights(w_mat, cfg.simd_k)
        mem[0x1800 : 0x1800 + len(w_bytes)] = w_bytes
        epi_bytes = pack_epilogue_table(bias, mult, shift)
        mem[0x3400 : 0x3400 + len(epi_bytes)] = epi_bytes
        sentinel = np.full((tm + 1, out_stride), 0x5A, dtype=np.int8)
        mem[0x4000 : 0x4000 + sentinel.nbytes] = sentinel.tobytes()

        dut = TileEngine(
            cfg,
            num_slots=num_slots,
            prefetch_depth=prefetch_depth,
            coalesce_multi_k=coalesce_multi_k,
        )
        trace: dict = {}
        resp = make_pipelined_stream_dma_responder(
            dut,
            mem,
            rd_latency=rd_latency,
            cmd_queue_depth=8,
            stall_prob=stall_prob,
            seed=seed + 3,
            trace=trace,
        )
        stats: dict = {}

        def tb():
            yield dut.in_base.storage.eq(0x0400)
            yield dut.weight_base.storage.eq(0x1800)
            yield dut.epi_base.storage.eq(0x3400)
            yield dut.out_base.storage.eq(0x4000)
            yield dut.in_row_stride.storage.eq(in_stride)
            yield dut.out_row_stride.storage.eq(out_stride)
            yield dut.k_len.storage.eq(k_len)
            yield dut.flags.fields.op_mode.eq(int(HWOpMode.GEMM))
            yield dut.flags.fields.accum_init.eq(1)
            yield dut.flags.fields.accum_out.eq(1)
            yield dut.flags.fields.per_channel.eq(1)
            yield dut.flags.fields.in_dtype.eq(int(DType.INT8))
            yield dut.flags.fields.w_dtype.eq(int(DType.INT8))
            yield dut.flags.fields.out_dtype.eq(int(DType.INT8))
            yield dut.flags.fields.m_valid.eq(m_valid)
            yield dut.quant_cfg.fields.out_zp.eq((-8) & 0xFF)
            yield dut.quant_cfg.fields.clamp_min.eq((-128) & 0xFF)
            yield dut.quant_cfg.fields.clamp_max.eq(127)
            yield dut.quant_cfg.fields.tile_blocked_in.eq(1 if tile_blocked_in else 0)
            yield
            stats.update((yield from _kick_and_wait_bounded(dut)))
            if dut.enable_k_prefetch:
                self.assertEqual(int((yield dut.k_prefetch.inflight_kt)), 0)
                self.assertEqual(int((yield dut.k_prefetch.tag_cnt)), 0)
                self.assertEqual(int((yield dut.k_prefetch.running)), 0)
                self.assertEqual(int((yield dut.k_prefetch.tag_err)), 0)

        run_simulation(dut, [tb(), resp()])

        self.assertEqual(stats["dma_err"], 0)
        self.assertEqual(stats["cfg_err"], 0)
        self.assertEqual(trace["valid_drop_violations"], 0)

        out_arr = np.frombuffer(
            bytes(mem[0x4000 : 0x4000 + sentinel.nbytes]), dtype=np.int8
        ).reshape(tm + 1, out_stride)
        np.testing.assert_array_equal(out_arr[:m_valid, :tn], y_ref)
        self.assertTrue(np.all(out_arr[m_valid:, :] == 0x5A))
        self.assertTrue(np.all(out_arr[:m_valid, tn:] == 0x5A))
        return stats, trace

    def test_dense_gemm_int8_cross_k_prefetch_overlap_and_speedup(self):
        # Decode-like (`m_valid=2`) and prefill-like (`m_valid=6`) with K = 4 * tile_k and 12-cycle DMA latency.
        for m_val in (2, 6):
            with self.subTest(m_valid=m_val):
                s_p1, t_p1 = self._run_dense_gemm_int8(
                    num_slots=2, prefetch_depth=1, m_valid=m_val, k_tiles=4, rd_latency=12
                )
                s_p2_s2, t_p2_s2 = self._run_dense_gemm_int8(
                    num_slots=2,
                    prefetch_depth=2,
                    m_valid=m_val,
                    k_tiles=4,
                    rd_latency=12,
                    coalesce_multi_k=False,
                )
                s_p2_s3, t_p2_s3 = self._run_dense_gemm_int8(
                    num_slots=3,
                    prefetch_depth=2,
                    m_valid=m_val,
                    k_tiles=4,
                    rd_latency=12,
                    coalesce_multi_k=False,
                )
                s_p2_s4, _ = self._run_dense_gemm_int8(
                    num_slots=4,
                    prefetch_depth=2,
                    m_valid=m_val,
                    k_tiles=4,
                    rd_latency=12,
                    coalesce_multi_k=False,
                )
                # Also verify default Phase 2 multi-K coalescing reduces rd_cmd count with 0-ULP parity.
                s_p2_s3_coal, t_p2_s3_coal = self._run_dense_gemm_int8(
                    num_slots=3,
                    prefetch_depth=2,
                    m_valid=m_val,
                    k_tiles=4,
                    rd_latency=12,
                    coalesce_multi_k=True,
                )

                # Confirm legacy uncoalesced RW-2.2a issues 1 EPI cmd + 4 * 2 (ACT + W) = 9 read commands,
                # while Phase 2 coalescing strictly reduces command count (< 9).
                self.assertEqual(len(t_p1["rd_cmds"]), 9)
                self.assertEqual(len(t_p2_s2["rd_cmds"]), 9)
                self.assertEqual(len(t_p2_s3["rd_cmds"]), 9)
                self.assertLess(len(t_p2_s3_coal["rd_cmds"]), 9)
                self.assertLess(s_p2_s3_coal["perf_cycles"], s_p1["perf_cycles"])

                # Prove cross-K-tile overlap: ACT(k+1) command is issued BEFORE W(k) finishes receiving beats!
                # Command indices: 0=EPI, 1=ACT(0), 2=W(0), 3=ACT(1), 4=W(1), 5=ACT(2), 6=W(2), 7=ACT(3), 8=W(3).
                for label, st, tr in (("P=2,S=2", s_p2_s2, t_p2_s2), ("P=2,S=3", s_p2_s3, t_p2_s3)):
                    self.assertTrue(st["pf_ever_ran"], label)
                    self.assertGreaterEqual(st["max_inflight_kt"], 2, label)
                    self.assertGreaterEqual(st["max_tag_cnt"], 3, label)
                    act1_accept = tr["rd_cmds"][3]["accept_cycle"]
                    act0_done = tr["rd_cmd_done_cycles"][1]
                    w0_done = tr["rd_cmd_done_cycles"][2]
                    self.assertLess(
                        act1_accept,
                        act0_done,
                        f"{label}: ACT(1) accepted at {act1_accept} was not before ACT(0) done {act0_done}",
                    )
                    self.assertLess(
                        act1_accept,
                        w0_done,
                        f"{label}: ACT(1) accepted at {act1_accept} was not before W(0) done {w0_done}",
                    )

                # In P=2,S=3, every subsequent K-tile overlaps with the previous K-tile's reception!
                for k in range(3):
                    w_k_done = t_p2_s3["rd_cmd_done_cycles"][2 + 2 * k]
                    act_next_accept = t_p2_s3["rd_cmds"][3 + 2 * k]["accept_cycle"]
                    self.assertLess(
                        act_next_accept,
                        w_k_done,
                        f"P=2,S=3 k={k}: ACT({k+1}) at {act_next_accept} not overlapped with W({k}) done {w_k_done}",
                    )

                # Strict cycle reduction over P=1 baseline.
                self.assertLess(s_p2_s2["perf_cycles"], s_p1["perf_cycles"])
                self.assertLess(s_p2_s3["perf_cycles"], s_p1["perf_cycles"])
                self.assertLessEqual(s_p2_s3["perf_cycles"], s_p2_s2["perf_cycles"])
                self.assertLess(s_p2_s4["perf_cycles"], s_p1["perf_cycles"])
                red_s2 = 100.0 * (1.0 - s_p2_s2["perf_cycles"] / s_p1["perf_cycles"])
                red_s3 = 100.0 * (1.0 - s_p2_s3["perf_cycles"] / s_p1["perf_cycles"])
                print(
                    f"[RW-2.2a INT8 m={m_val} K=64 lat=12] "
                    f"P=1,S=2: {s_p1['perf_cycles']} cyc | "
                    f"P=2,S=2: {s_p2_s2['perf_cycles']} cyc (-{red_s2:.1f}%) | "
                    f"P=2,S=3: {s_p2_s3['perf_cycles']} cyc (-{red_s3:.1f}%) | "
                    f"P=2,S=4: {s_p2_s4['perf_cycles']} cyc"
                )

        # Stress under 25% random DMA cmd/data backpressure with zero protocol violations.
        self._run_dense_gemm_int8(
            num_slots=3, prefetch_depth=2, m_valid=4, k_tiles=4, rd_latency=10, stall_prob=0.25, seed=999
        )

    def test_dense_gemm_w4a8_per_channel_and_group_quant_prefetch(self):
        cfg = HardwareConfig(
            tile_m=4,
            tile_n=8,
            tile_k=8,
            simd_k=4,
            lanes_n=4,
            dma_bus_width=64,
            features=HWFeature.CORE_BASE | HWFeature.LOWBIT,
        )
        self.assertTrue(is_w4_double_k(cfg))
        tm, tn, tk = cfg.tile_m, cfg.tile_n, cfg.tile_k
        k_tiles = 4
        k_len = k_tiles * tk
        m_valid = 2
        in_stride = k_len + 8
        out_stride = tn + 8

        for mode_name, is_uint4, group_size in (
            ("w4a8_int4_per_channel", False, 0),
            ("w4a8_uint4_group16", True, 16),
        ):
            with self.subTest(mode=mode_name):
                rng = np.random.default_rng(7700 + group_size)
                x_full = rng.integers(-128, 128, size=(tm + 1, in_stride), dtype=np.int8)
                x_tile = x_full[:m_valid, :k_len]

                if is_uint4:
                    w_raw = rng.integers(0, 16, size=(tn, k_len), dtype=np.uint8)
                else:
                    w_raw = rng.integers(-8, 8, size=(tn, k_len), dtype=np.int8)

                if group_size > 0:
                    n_grps = k_len // group_size
                    g_mult = rng.integers(1, 300, size=(tn, n_grps), dtype=np.uint16)
                    g_wzp = rng.integers(-8, 8, size=(tn, n_grps), dtype=np.int8)
                    w_bytes = _pack_w4_ntile_weights(
                        w_raw, cfg, is_uint4=is_uint4, group_size=group_size, g_mult=g_mult, g_wzp=g_wzp
                    )
                    # Cross-check our packer against `compiler.emulator_math.unpack_weights_w4_from_tiles`.
                    w_chk, gm_chk, gz_chk = unpack_weights_w4_from_tiles(
                        w_bytes, tn, k_len, cfg, is_uint4=is_uint4, group_size=group_size
                    )
                    np.testing.assert_array_equal(w_chk, w_raw)
                    np.testing.assert_array_equal(gm_chk, g_mult)
                    np.testing.assert_array_equal(gz_chk, g_wzp)

                    acc_ref = np.zeros((m_valid, tn), dtype=np.int32)
                    for g in range(n_grps):
                        k0, k1 = g * group_size, (g + 1) * group_size
                        w_s = (w_raw[:, k0:k1].astype(np.int32) - 8) if is_uint4 else w_raw[:, k0:k1].astype(np.int32)
                        w_eff = w_s - g_wzp[:, g : g + 1].astype(np.int32)
                        dot_g = x_tile[:, k0:k1].astype(np.int32) @ w_eff.T
                        acc_ref += dot_g * g_mult[:, g][None, :].astype(np.int32)
                    grp_shift = int(group_size // tk).bit_length() - 1
                else:
                    g_mult = None
                    g_wzp = None
                    w_bytes = _pack_w4_ntile_weights(w_raw, cfg, is_uint4=is_uint4, group_size=0)
                    w_chk, _, _ = unpack_weights_w4_from_tiles(w_bytes, tn, k_len, cfg, is_uint4=is_uint4, group_size=0)
                    np.testing.assert_array_equal(w_chk, w_raw)
                    w_s = (w_raw.astype(np.int32) - 8) if is_uint4 else w_raw.astype(np.int32)
                    acc_ref = x_tile.astype(np.int32) @ w_s.T
                    grp_shift = 0

                bias = rng.integers(-4000, 4000, size=(tn,), dtype=np.int32)
                scale_hi = 0.0002 if group_size > 0 else 0.05
                mult, shift = quantize_multiplier(rng.uniform(scale_hi * 0.2, scale_hi, size=(tn,)))
                y_ref = requantize_int32(
                    acc_ref,
                    bias[None, :],
                    mult[None, :],
                    shift[None, :],
                    zp_out=5,
                    clamp_min=-128,
                    clamp_max=127,
                )

                def _run_w4(num_slots: int, prefetch_depth: int):
                    mem = bytearray(32768)
                    mem[0x0400 : 0x0400 + x_full.nbytes] = x_full.tobytes()
                    mem[0x1800 : 0x1800 + len(w_bytes)] = w_bytes
                    epi_bytes = pack_epilogue_table(bias, mult, shift)
                    mem[0x3400 : 0x3400 + len(epi_bytes)] = epi_bytes
                    sentinel = np.full((tm + 1, out_stride), 0x5A, dtype=np.int8)
                    mem[0x4000 : 0x4000 + sentinel.nbytes] = sentinel.tobytes()

                    dut = TileEngine(cfg, num_slots=num_slots, prefetch_depth=prefetch_depth)
                    trace: dict = {}
                    resp = make_pipelined_stream_dma_responder(
                        dut, mem, rd_latency=12, cmd_queue_depth=8, stall_prob=0.0, seed=55, trace=trace
                    )
                    stats: dict = {}

                    def tb():
                        yield dut.in_base.storage.eq(0x0400)
                        yield dut.weight_base.storage.eq(0x1800)
                        yield dut.epi_base.storage.eq(0x3400)
                        yield dut.out_base.storage.eq(0x4000)
                        yield dut.in_row_stride.storage.eq(in_stride)
                        yield dut.out_row_stride.storage.eq(out_stride)
                        yield dut.k_len.storage.eq(k_len)
                        yield dut.flags.fields.op_mode.eq(int(HWOpMode.GEMM))
                        yield dut.flags.fields.accum_init.eq(1)
                        yield dut.flags.fields.accum_out.eq(1)
                        yield dut.flags.fields.per_channel.eq(1)
                        yield dut.flags.fields.in_dtype.eq(int(DType.INT8))
                        yield dut.flags.fields.w_dtype.eq(int(DType.UINT4 if is_uint4 else DType.INT4))
                        yield dut.flags.fields.out_dtype.eq(int(DType.INT8))
                        yield dut.flags.fields.modifier_flag.eq(1 if group_size > 0 else 0)
                        yield dut.flags.fields.m_valid.eq(m_valid)
                        yield dut.window_cfg.storage.eq((grp_shift & 0xF) << 4)
                        yield dut.quant_cfg.fields.out_zp.eq(5)
                        yield dut.quant_cfg.fields.clamp_min.eq((-128) & 0xFF)
                        yield dut.quant_cfg.fields.clamp_max.eq(127)
                        yield
                        stats.update((yield from _kick_and_wait_bounded(dut)))

                    run_simulation(dut, [tb(), resp()])
                    self.assertEqual(stats["dma_err"], 0)
                    self.assertEqual(stats["cfg_err"], 0)
                    self.assertEqual(trace["valid_drop_violations"], 0)
                    out_arr = np.frombuffer(
                        bytes(mem[0x4000 : 0x4000 + sentinel.nbytes]), dtype=np.int8
                    ).reshape(tm + 1, out_stride)
                    np.testing.assert_array_equal(out_arr[:m_valid, :tn], y_ref)
                    return stats, trace

                s_p1, _ = _run_w4(num_slots=2, prefetch_depth=1)
                s_p2, t_p2 = _run_w4(num_slots=3, prefetch_depth=2)
                self.assertTrue(s_p2["pf_ever_ran"])
                self.assertGreaterEqual(s_p2["max_inflight_kt"], 2)
                # Prove cross-K-tile overlap on W4A8 too.
                self.assertLess(
                    t_p2["rd_cmds"][3]["accept_cycle"],
                    t_p2["rd_cmd_done_cycles"][2],
                )
                self.assertLess(s_p2["perf_cycles"], s_p1["perf_cycles"])
                red_w4 = 100.0 * (1.0 - s_p2["perf_cycles"] / s_p1["perf_cycles"])
                print(
                    f"[RW-2.2a {mode_name} m={m_valid} K={k_len} lat=12] "
                    f"P=1,S=2: {s_p1['perf_cycles']} cyc | "
                    f"P=2,S=3: {s_p2['perf_cycles']} cyc (-{red_w4:.1f}%)"
                )

    def test_dense_gemm_tile_blocked_in_and_reuse_epi_lut_prefetch(self):
        # Exercises tile_blocked_in=1, single K-tile, odd 3 K-tiles, and FUSED_LUT + reuse_epi/lut.
        self._run_dense_gemm_int8(
            num_slots=3, prefetch_depth=2, m_valid=4, k_tiles=1, rd_latency=10, tile_blocked_in=True, seed=310
        )
        self._run_dense_gemm_int8(
            num_slots=3, prefetch_depth=2, m_valid=3, k_tiles=3, rd_latency=10, tile_blocked_in=True, seed=311
        )

        # Back-to-back tiles with FUSED_LUT + reuse_epi + reuse_lut.
        cfg = HardwareConfig(
            tile_m=8, tile_n=8, tile_k=8, simd_k=4, lanes_n=4, dma_bus_width=64, features=HWFeature.POINTWISE
        )
        rng = np.random.default_rng(312)
        tm, tn, tk = cfg.tile_m, cfg.tile_n, cfg.tile_k
        k_len = 3 * tk
        x = rng.integers(-64, 64, size=(tm, k_len), dtype=np.int8)
        w = rng.integers(-64, 64, size=(tn, k_len), dtype=np.int8)
        bias = rng.integers(-1000, 1000, size=(tn,), dtype=np.int32)
        mult, shift = quantize_multiplier(rng.uniform(0.002, 0.015, size=(tn,)))
        lut = np.array([((i * 37 + 11) ^ 0x5A) & 0xFF for i in range(256)], dtype=np.uint8)
        q_pre = requantize_int32(
            x.astype(np.int32) @ w.astype(np.int32).T,
            bias[None, :],
            mult[None, :],
            shift[None, :],
            zp_out=0,
            clamp_min=-128,
            clamp_max=127,
        ).view(np.uint8)
        y_ref = lut[q_pre]

        mem = bytearray(16384)
        mem[0x0400 : 0x0400 + x.nbytes] = x.tobytes()
        w_b = pack_tile_weights(w, cfg.simd_k)
        mem[0x1000 : 0x1000 + len(w_b)] = w_b
        epi_b = pack_epilogue_table(bias, mult, shift)
        mem[0x1800 : 0x1800 + len(epi_b)] = epi_b
        mem[0x1C00 : 0x1C00 + 256] = lut.tobytes()

        dut = TileEngine(cfg, num_slots=3, prefetch_depth=2)
        resp = make_pipelined_stream_dma_responder(dut, mem, rd_latency=8, cmd_queue_depth=8)

        def tb():
            yield dut.in_base.storage.eq(0x0400)
            yield dut.weight_base.storage.eq(0x1000)
            yield dut.epi_base.storage.eq(0x1800)
            yield dut.in2_stride.storage.eq(0x1C00)
            yield dut.in_row_stride.storage.eq(k_len)
            yield dut.out_row_stride.storage.eq(tn)
            yield dut.k_len.storage.eq(k_len)
            yield dut.flags.fields.op_mode.eq(int(HWOpMode.GEMM))
            yield dut.flags.fields.accum_init.eq(1)
            yield dut.flags.fields.accum_out.eq(1)
            yield dut.flags.fields.per_channel.eq(1)
            yield dut.flags.fields.fused_lut.eq(1)
            yield dut.flags.fields.m_valid.eq(4)
            yield dut.quant_cfg.fields.out_zp.eq(0)
            yield dut.quant_cfg.fields.clamp_min.eq((-128) & 0xFF)
            yield dut.quant_cfg.fields.clamp_max.eq(127)

            # Tile 1: loads EPI + LUT, then runs prefetch K-tiles.
            yield dut.out_base.storage.eq(0x2000)
            yield dut.quant_cfg.fields.reuse_epi.eq(0)
            yield dut.quant_cfg.fields.reuse_lut.eq(0)
            yield
            st1 = yield from _kick_and_wait_bounded(dut)
            self.assertTrue(st1["pf_ever_ran"])

            # Tile 2: reuses both EPI and LUT, starts prefetch directly from IDLE.
            yield dut.out_base.storage.eq(0x2400)
            yield dut.quant_cfg.fields.reuse_epi.eq(1)
            yield dut.quant_cfg.fields.reuse_lut.eq(1)
            yield
            st2 = yield from _kick_and_wait_bounded(dut)
            self.assertTrue(st2["pf_ever_ran"])
            self.assertLess(st2["perf_cycles"], st1["perf_cycles"])

        run_simulation(dut, [tb(), resp()])
        out1 = np.frombuffer(bytes(mem[0x2000 : 0x2000 + 4 * tn]), dtype=np.uint8).reshape(4, tn)
        out2 = np.frombuffer(bytes(mem[0x2400 : 0x2400 + 4 * tn]), dtype=np.uint8).reshape(4, tn)
        np.testing.assert_array_equal(out1, y_ref[:4, :])
        np.testing.assert_array_equal(out2, y_ref[:4, :])


# 3. RW-2.2a: Non-GEMM Fallback Equivalence, Error Trapping & Contract Invariance ------------------

class TestRW22aNonGemmFallbackAndErrorTrapping(unittest.TestCase):
    def test_non_gemm_fallback_equivalence_spatial2d_pointwise_dma2d(self):
        cfg = HardwareConfig(
            tile_m=8,
            tile_n=8,
            tile_k=8,
            simd_k=4,
            lanes_n=4,
            dma_bus_width=64,
            features=HWFeature.CNN,
        )
        rng = np.random.default_rng(202605)
        tn, tk, sk = cfg.tile_n, cfg.tile_k, cfg.simd_k

        # Prepare inputs for 4 non-GEMM ops:
        # 1) Spatial2D Conv2D (`GEMM` + `spatial_im2col=1`): 3x3 input, 2x2 kernel, C=8 -> 2x2=4 outputs
        conv_in = rng.integers(-64, 64, size=(3, 3, 8), dtype=np.int8)
        conv_w = rng.integers(-32, 32, size=(8, 2 * 2 * 8), dtype=np.int8)
        conv_w_pack, _, conv_kpad = pack_spatial_im2col_weights_to_tiles(
            conv_w, kh=2, kw=2, c_in_g=8, tile_n=tn, tile_k=tk, simd_k=sk
        )
        conv_b = rng.integers(-1000, 1000, size=(8,), dtype=np.int32)
        conv_m, conv_r = quantize_multiplier(rng.uniform(0.004, 0.02, size=(8,)))
        conv_epi = pack_epilogue_table(conv_b, conv_m, conv_r)

        # 2) Spatial2D DW_CONV: 3x3 input, 2x2 kernel, C=8 -> 2x2=4 outputs
        dw_w = rng.integers(-32, 32, size=(8, 4), dtype=np.int8)
        dw_pack, _ = pack_depthwise_weights_to_tiles(dw_w, 2, 2, 8)

        # 3) Spatial2D MAXPOOL bypass: 3x3 input, 2x2 s=1 -> 2x2=4 outputs
        # 4) Pointwise LUT_ACT: 4x16 bytes through 256B LUT
        lut = np.array([((i * 53 + 7) ^ 0xA5) & 0xFF for i in range(256)], dtype=np.uint8)
        lut_in = rng.integers(0, 256, size=(4, 16), dtype=np.uint8)
        # 5) DMA_2D_OP COPY_2D: 3x16 bytes
        copy_in = rng.integers(0, 256, size=(3, 16), dtype=np.uint8)

        def _run_suite(num_slots: int, prefetch_depth: int):
            mem = bytearray(16384)
            mem[0x0200 : 0x0200 + conv_in.nbytes] = conv_in.tobytes()
            mem[0x0400 : 0x0400 + conv_w_pack.nbytes] = conv_w_pack.tobytes()
            mem[0x0800 : 0x0800 + len(conv_epi)] = conv_epi
            mem[0x0A00 : 0x0A00 + dw_pack.nbytes] = dw_pack.tobytes()
            mem[0x0C00 : 0x0C00 + 256] = lut.tobytes()
            mem[0x0E00 : 0x0E00 + lut_in.nbytes] = lut_in.tobytes()
            mem[0x1000 : 0x1000 + copy_in.nbytes] = copy_in.tobytes()

            dut = TileEngine(cfg, num_slots=num_slots, prefetch_depth=prefetch_depth)
            resp = make_pipelined_stream_dma_responder(dut, mem, rd_latency=6, cmd_queue_depth=8)
            results = {}

            def tb():
                # 1) Conv2D (`spatial_im2col=1`)
                yield dut.in_base.storage.eq(0x0200)
                yield dut.weight_base.storage.eq(0x0400)
                yield dut.epi_base.storage.eq(0x0800)
                yield dut.out_base.storage.eq(0x2000)
                yield dut.in_row_stride.storage.eq(8)
                yield dut.out_row_stride.storage.eq(8)
                yield dut.k_len.storage.eq(conv_kpad)
                yield dut.in2_base.storage.eq(1)  # c_blocks = 1
                yield dut.spatial_cfg.storage.eq((3 << 16) | 3)
                yield dut.window_cfg.storage.eq(_pack_win_cfg(2, 2, 1, 1, 1, 1))
                yield dut.pad_zp_cfg.storage.eq(_pack_pad_zp(0, 0, 0))
                yield dut.tile_coord.storage.eq((2 << 16) | 0)
                yield dut.flags.fields.op_mode.eq(int(HWOpMode.GEMM))
                yield dut.flags.fields.spatial_im2col.eq(1)
                yield dut.flags.fields.accum_init.eq(1)
                yield dut.flags.fields.accum_out.eq(1)
                yield dut.flags.fields.per_channel.eq(1)
                yield dut.flags.fields.in_dtype.eq(int(DType.INT8))
                yield dut.flags.fields.w_dtype.eq(int(DType.INT8))
                yield dut.flags.fields.out_dtype.eq(int(DType.INT8))
                yield dut.flags.fields.m_valid.eq(4)
                yield dut.quant_cfg.fields.out_zp.eq(0)
                yield dut.quant_cfg.fields.clamp_min.eq((-128) & 0xFF)
                yield dut.quant_cfg.fields.clamp_max.eq(127)
                yield dut.quant_cfg.fields.sp_cache_reset.eq(1)
                yield
                results["im2col"] = yield from _kick_and_wait_bounded(dut)

                # 2) DW_CONV
                yield dut.weight_base.storage.eq(0x0A00)
                yield dut.out_base.storage.eq(0x2200)
                yield dut.k_len.storage.eq(8)
                yield dut.in2_base.storage.eq(0)
                yield dut.flags.fields.op_mode.eq(int(HWOpMode.DW_CONV))
                yield dut.flags.fields.spatial_im2col.eq(0)
                yield dut.quant_cfg.fields.reuse_epi.eq(1)
                yield
                results["dw_conv"] = yield from _kick_and_wait_bounded(dut)

                # 3) MAXPOOL bypass
                yield dut.out_base.storage.eq(0x2400)
                yield dut.window_cfg.storage.eq(_pack_win_cfg(2, 2, 1, 1, 1, 1, aux=SPATIAL_AUX_POOL_BYPASS))
                yield dut.flags.fields.op_mode.eq(int(HWOpMode.MAXPOOL))
                yield dut.flags.fields.per_channel.eq(0)
                yield
                results["maxpool"] = yield from _kick_and_wait_bounded(dut)

                # 4) Pointwise LUT_ACT
                yield dut.in_base.storage.eq(0x0E00)
                yield dut.in2_stride.storage.eq(0x0C00)
                yield dut.out_base.storage.eq(0x2600)
                yield dut.in_row_stride.storage.eq(16)
                yield dut.out_row_stride.storage.eq(16)
                yield dut.k_len.storage.eq(16)
                yield dut.spatial_cfg.storage.eq(0)
                yield dut.window_cfg.storage.eq(0)
                yield dut.flags.fields.op_mode.eq(int(HWOpMode.LUT_ACT))
                yield dut.flags.fields.in_dtype.eq(int(DType.UINT8))
                yield dut.flags.fields.w_dtype.eq(int(DType.UINT8))
                yield dut.flags.fields.out_dtype.eq(int(DType.UINT8))
                yield dut.flags.fields.m_valid.eq(4)
                yield dut.quant_cfg.fields.reuse_lut.eq(0)
                yield
                results["lut_act"] = yield from _kick_and_wait_bounded(dut)

                # 5) DMA_2D_OP COPY_2D
                yield dut.in_base.storage.eq(0x1000)
                yield dut.out_base.storage.eq(0x2800)
                yield dut.in_row_stride.storage.eq(16)
                yield dut.out_row_stride.storage.eq(16)
                yield dut.k_len.storage.eq(16)
                yield dut.spatial_cfg.storage.eq(3)
                yield dut.window_cfg.storage.eq(int(DMAOpSubMode.COPY_2D))
                yield dut.flags.fields.op_mode.eq(int(HWOpMode.DMA_2D_OP))
                yield dut.flags.fields.m_valid.eq(3)
                yield
                results["copy_2d"] = yield from _kick_and_wait_bounded(dut)

            run_simulation(dut, [tb(), resp()])
            outputs = {
                "im2col": bytes(mem[0x2000 : 0x2000 + 32]),
                "dw_conv": bytes(mem[0x2200 : 0x2200 + 32]),
                "maxpool": bytes(mem[0x2400 : 0x2400 + 32]),
                "lut_act": bytes(mem[0x2600 : 0x2600 + 64]),
                "copy_2d": bytes(mem[0x2800 : 0x2800 + 48]),
            }
            return results, outputs

        res_legacy, out_legacy = _run_suite(num_slots=2, prefetch_depth=1)
        res_pf, out_pf = _run_suite(num_slots=3, prefetch_depth=2)

        # Verify 0-ULP bit-exact outputs, zero prefetch activation, and exact cycle parity on ALL non-GEMM ops!
        for op_name in ("im2col", "dw_conv", "maxpool", "lut_act", "copy_2d"):
            with self.subTest(op=op_name):
                self.assertEqual(res_pf[op_name]["dma_err"], 0)
                self.assertEqual(res_pf[op_name]["cfg_err"], 0)
                self.assertFalse(res_pf[op_name]["pf_ever_ran"])
                self.assertEqual(out_pf[op_name], out_legacy[op_name])
                self.assertEqual(res_pf[op_name]["perf_cycles"], res_legacy[op_name]["perf_cycles"])

        # Double-check standalone golden outputs for LUT_ACT and COPY_2D.
        self.assertEqual(out_pf["lut_act"], lut[lut_in].tobytes())
        self.assertEqual(out_pf["copy_2d"], copy_in.tobytes())

    def test_dma_error_stops_prefetch_issue_and_recovers(self):
        cfg = HardwareConfig(
            tile_m=8, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features=HWFeature.CORE_BASE
        )
        rng = np.random.default_rng(404)
        tm, tn, tk = cfg.tile_m, cfg.tile_n, cfg.tile_k
        k_len = 4 * tk
        x = rng.integers(-64, 64, size=(tm, k_len), dtype=np.int8)
        w = rng.integers(-64, 64, size=(tn, k_len), dtype=np.int8)
        bias = rng.integers(-2000, 2000, size=(tn,), dtype=np.int32)
        mult, shift = quantize_multiplier(rng.uniform(0.002, 0.015, size=(tn,)))
        y_ref = requantize_int32(
            x[:2].astype(np.int32) @ w.astype(np.int32).T,
            bias[None, :],
            mult[None, :],
            shift[None, :],
            zp_out=0,
            clamp_min=-128,
            clamp_max=127,
        )

        mem = bytearray(32768)
        mem[0x0400 : 0x0400 + x.nbytes] = x.tobytes()
        w_b = pack_tile_weights(w, cfg.simd_k)
        mem[0x1800 : 0x1800 + len(w_b)] = w_b
        epi_b = pack_epilogue_table(bias, mult, shift)
        mem[0x3400 : 0x3400 + len(epi_b)] = epi_b

        # Phase 1: Inject `dma_err` after 3 rd_cmds (EPI + ACT(0) + W(0)), mid-prefetch!
        dut = TileEngine(cfg, num_slots=3, prefetch_depth=2)
        trace_err: dict = {}
        resp = make_pipelined_stream_dma_responder(
            dut,
            mem,
            rd_latency=12,
            cmd_queue_depth=8,
            inject_dma_err_after_cmds=3,
            trace=trace_err,
        )

        def tb_err():
            yield dut.in_base.storage.eq(0x0400)
            yield dut.weight_base.storage.eq(0x1800)
            yield dut.epi_base.storage.eq(0x3400)
            yield dut.out_base.storage.eq(0x4000)
            yield dut.in_row_stride.storage.eq(k_len)
            yield dut.out_row_stride.storage.eq(tn)
            yield dut.k_len.storage.eq(k_len)
            yield dut.flags.fields.op_mode.eq(int(HWOpMode.GEMM))
            yield dut.flags.fields.accum_init.eq(1)
            yield dut.flags.fields.accum_out.eq(1)
            yield dut.flags.fields.per_channel.eq(1)
            yield dut.flags.fields.m_valid.eq(2)
            yield dut.quant_cfg.fields.out_zp.eq(0)
            yield dut.quant_cfg.fields.clamp_min.eq((-128) & 0xFF)
            yield dut.quant_cfg.fields.clamp_max.eq(127)
            yield

            st = yield from _kick_and_wait_bounded(dut, max_cycles=500, expect_err=True)
            self.assertEqual(st["dma_err"], 1)
            self.assertEqual(int((yield dut.status.fields.busy)), 0)
            self.assertEqual(int((yield dut.k_prefetch.running)), 0)
            self.assertEqual(int((yield dut.k_prefetch.inflight_kt)), 0)
            self.assertEqual(int((yield dut.k_prefetch.tag_cnt)), 0)

            # Confirm zero spurious rd_cmd.valid after error settles.
            for _ in range(10):
                self.assertEqual(int((yield dut.rd_cmd.valid)), 0)
                yield

            # Soft-reset clears status flags and keeps engine clean for subsequent run.
            yield dut.ctrl.fields.soft_reset.eq(1)
            yield
            yield dut.ctrl.fields.soft_reset.eq(0)
            yield
            self.assertEqual(int((yield dut.status.fields.dma_err)), 0)
            self.assertEqual(int((yield dut.status.fields.done)), 0)

            # Subsequent clean tile must execute 0-ULP exact!
            st_ok = yield from _kick_and_wait_bounded(dut, max_cycles=1000)
            self.assertEqual(st_ok["dma_err"], 0)
            self.assertEqual(st_ok["cfg_err"], 0)
            self.assertTrue(st_ok["pf_ever_ran"])

        run_simulation(dut, [tb_err(), resp()])
        # Error fired right after cmd #3; verify no extra commands beyond at most 1 already-in-cycle
        # handshake were issued before error halted the first tile.
        err_cyc = trace_err["dma_err_cycle"]
        self.assertIsNotNone(err_cyc)
        cmds_before_recovery = [c for c in trace_err["rd_cmds"] if c["accept_cycle"] <= err_cyc + 8]
        self.assertLessEqual(len(cmds_before_recovery), 4)

        # Verify clean recovery tile produced exact 0-ULP output.
        out_arr = np.frombuffer(bytes(mem[0x4000 : 0x4000 + 2 * tn]), dtype=np.int8).reshape(2, tn)
        np.testing.assert_array_equal(out_arr, y_ref)

    def test_csr_interface_telemetry_and_hw_config_id_unchanged(self):
        cfg = HardwareConfig(
            tile_m=32,
            tile_n=32,
            tile_k=32,
            simd_k=16,
            lanes_n=16,
            dma_bus_width=256,
            num_engines=1,
            onchip_arena_bytes=128 * 1024,
            phys_addr_width=48,
            mem_is_device_local=True,
            vram_bytes=2 * 1024 * 1024 * 1024,
            dma_phys_offset=0,
            w4_dsp_lanes=16,
            norm_max_row_bytes=4096,
            resize_max_pixel_bytes=1024,
            features=HWFeature.FULL,
            small_ram_style="block",
        )
        # Preserve Build-A / Build-0 hw_config_id fingerprint (`0xff650475`) and CSR order.
        self.assertEqual(
            compute_hw_config_id(cfg, sys_clk_hz=100_000_000, npu_clk_hz=200_000_000, async_cdc=True),
            0xFF650475,
        )

        eng_base = TileEngine(cfg)
        eng_pf = TileEngine(cfg, num_slots=3, prefetch_depth=2)
        self.assertEqual([c.name for c in eng_pf.get_csrs()], [c.name for c in eng_base.get_csrs()])
        self.assertTrue(hasattr(eng_pf, "total_busy_cycles_lo"))
        self.assertTrue(hasattr(eng_pf, "total_busy_cycles_hi"))
        self.assertTrue(hasattr(eng_pf, "total_stall_cycles_lo"))
        self.assertTrue(hasattr(eng_pf, "total_stall_cycles_hi"))


# 4. Elaborated Verilog Sync-Read BRAM Audit, Comb-Loop Check & xvlog Compile ----------------------

class TestRW22aElaboratedVerilogSyncBRAMAudit(unittest.TestCase):
    def _make_audit_cfg(self) -> HardwareConfig:
        return HardwareConfig(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            simd_k=8,
            lanes_n=8,
            dma_bus_width=128,
            features=HWFeature.FULL,
            small_ram_style="block",
        )

    def test_elaborated_verilog_sync_read_bram_and_no_comb_loop(self):
        cfg = self._make_audit_cfg()
        dut = TileEngine(cfg, num_slots=3, prefetch_depth=2)
        v_src = str(migen_verilog.convert(dut, name="tile_engine_pf3_audit"))

        # 1) Sync-read BRAM audit: ZERO async-read `(* ram_style = "block" *)` arrays!
        rams = _audit_verilog_sync_read_rams(v_src)
        block_rams = [r for r in rams if r["style"] == "block"]
        self.assertGreater(len(block_rams), 0, "Expected ram_style='block' arrays in TileEngine")

        ram_by_name = {r["name"]: r for r in block_rams}
        for r in block_rams:
            self.assertEqual(
                r["async_assign_reads"],
                [],
                f"Async assign read detected on BRAM array {r['name']}: {r['async_assign_reads']}",
            )
            self.assertEqual(
                r["comb_reads"],
                0,
                f"Combinational always@(*) read detected on BRAM array {r['name']}",
            )
            self.assertGreater(
                r["sync_reads"],
                0,
                f"Expected positive clocked sync reads on BRAM array {r['name']}",
            )
            # Tag queue must stay pure flip-flops (never a BRAM array).
            self.assertFalse(
                str(r["name"]).startswith("pf_tag"),
                f"Tag queue should be pure FFs, not BRAM: {r['name']}",
            )

        # Verify 3-slot merged activation & weight BRAM arrays exist with exact 3-slot depths.
        self.assertIn("act_tile_mem_merged", ram_by_name)
        self.assertEqual(ram_by_name["act_tile_mem_merged"]["depth"], 3 * 16)
        self.assertIn("w_tile_bank0", ram_by_name)
        self.assertEqual(ram_by_name["w_tile_bank0"]["depth"], 3 * 8)

        # 2) Zero combinational `VALID <-> READY` loops on external `rd_cmd` and `rd_data` streams!
        rd_cmd_loop = _find_comb_dependency_cycle(v_src, "rd_cmd_valid", "rd_cmd_ready")
        self.assertEqual(
            rd_cmd_loop,
            [],
            f"Combinational rd_cmd_valid <- rd_cmd_ready dependency found: {rd_cmd_loop}",
        )
        rd_data_loop = _find_comb_dependency_cycle(v_src, "rd_data_ready", "rd_data_valid")
        self.assertEqual(
            rd_data_loop,
            [],
            f"Combinational rd_data_ready <- rd_data_valid dependency found: {rd_data_loop}",
        )

    def test_xvlog_syntax_check_tile_engine_prefetch(self):
        xvlog = shutil.which("xvlog")
        if xvlog is None:
            self.skipTest("xvlog not available on PATH")

        cfg = self._make_audit_cfg()
        cases = [
            ("tile_engine_2slot_legacy.v", TileEngine(cfg, num_slots=2, prefetch_depth=1)),
            ("tile_engine_3slot_prefetch2.v", TileEngine(cfg, num_slots=3, prefetch_depth=2)),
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
