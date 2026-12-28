#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Fast self-tests for the shared AXI4 / MIG multi-outstanding responder & compliance monitor.

All tests are strictly cycle-bounded (<= 2000 cycles, Migen micro-check < 200 cycles) and
complete in well under 5 seconds. Never imports `targets/`.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import unittest

from test.harness.axi4_mig_responder import (
    AXI_BURST_FIXED,
    AXI_BURST_INCR,
    AXI_BURST_WRAP,
    AXI_RESP_DECERR,
    AXI_RESP_EXOKAY,
    AXI_RESP_OKAY,
    AXI_RESP_SLVERR,
    ARSignals,
    AWSignals,
    AXI4BehavioralMaster,
    AXI4MIGResponder,
    AXI4ProtocolMonitor,
    AXI4ResponderConfig,
    AXICycleSignals,
    BSignals,
    BackpressureSchedule,
    BurstQuantumFairnessMonitor,
    ChannelBackpressure,
    CycleCapExceededError,
    DEFAULT_MAX_CYCLES,
    ErrorInjectionRule,
    MigenAXI4MIGResponder,
    RSignals,
    SparseByteMemory,
    WSignals,
    parse_sv_trace_csv,
    parse_sv_trace_jsonl,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_HARNESS_PATH = _REPO_ROOT / "test" / "harness" / "axi4_mig_responder.py"


def _has_migen_and_litex() -> bool:
    try:
        return (
            importlib.util.find_spec("migen") is not None
            and importlib.util.find_spec("litex.soc.interconnect.axi") is not None
        )
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _pattern_word(seed: int, index: int, nbytes: int) -> int:
    return int.from_bytes(
        bytes(((seed * 19 + index * 37 + j * 13 + 5) & 0xFF) for j in range(nbytes)),
        "little",
    )


def _violation_codes(violations) -> list[str]:
    return [v.code for v in violations]


# Positive Tests -----------------------------------------------------------------------------------

class TestAXI4ResponderPositive(unittest.TestCase):
    def test_layer_purity_no_targets_import(self):
        """`test/harness/axi4_mig_responder.py` must never import `targets/`."""
        tree = ast.parse(_HARNESS_PATH.read_text(encoding="utf-8"), filename=str(_HARNESS_PATH))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(
                        alias.name == "targets"
                        or alias.name.startswith("targets.")
                        or alias.name.startswith("litenpu.targets"),
                        f"Forbidden targets import: {alias.name}",
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertFalse(
                    mod == "targets"
                    or mod.startswith("targets.")
                    or mod.startswith("litenpu.targets"),
                    f"Forbidden targets from-import: {mod}",
                )

    def test_multi_outstanding_depths_1_4_8_read_write_integrity(self):
        """Same-ID depth 1/4/8 writes (incl. W-before-AW) & reads preserve data, order, and drain."""
        for depth in (1, 4, 8):
            with self.subTest(depth=depth):
                cfg = AXI4ResponderConfig(
                    addr_width=48,
                    mem_addr_bits=31,
                    data_width=256,
                    id_width=1,
                    vram_bytes=1 << 31,
                    max_rd_outstanding=depth,
                    max_wr_outstanding=depth,
                    read_latency=depth + 4,
                    write_b_latency=depth + 2,
                    backpressure=ChannelBackpressure.periodic(on_cycles=3, off_cycles=1, stagger=True),
                    max_cycles=1500,
                )
                resp = AXI4MIGResponder(cfg, monitor_ref_mem=True)
                master = AXI4BehavioralMaster(
                    resp,
                    r_ready_schedule=BackpressureSchedule("periodic", on_cycles=3, off_cycles=1, phase=1),
                    b_ready_schedule=BackpressureSchedule("periodic", on_cycles=2, off_cycles=1, phase=0),
                )

                n_tx = depth + 3
                bpb = cfg.bytes_per_beat
                expected_by_tx: list[tuple[int, list[int]]] = []
                for idx in range(n_tx):
                    base = 0x10000 + idx * 0x100
                    beats = 2 + (idx % 3)
                    words = [_pattern_word(depth * 10 + idx, b, bpb) for b in range(beats)]
                    expected_by_tx.append((base, words))
                    # Alternate W-before-AW and AW-before-W to verify independent channels.
                    master.queue_write(base, words, awid=0, w_before_aw=(idx % 2 == 1))

                master.run_until_idle(max_steps=800)
                self.assertEqual(len(master.b_received), n_tx)
                self.assertTrue(all(b.resp == AXI_RESP_OKAY and b.id == 0 for b in master.b_received))
                self.assertEqual([b.tx_tag for b in master.b_received], list(range(n_tx)))
                self.assertGreaterEqual(resp.max_wr_outstanding_observed, depth)

                # Now issue n_tx pipelined same-ID reads so outstanding hits `depth`.
                for base, words in expected_by_tx:
                    master.queue_read(base, len(words), arid=0)

                master.run_until_idle(max_steps=800)
                resp.assert_clean_and_drained()
                self.assertEqual(resp.max_rd_outstanding_observed, depth)
                self.assertLessEqual(resp.cycles, DEFAULT_MAX_CYCLES)

                # Verify strict in-order same-ID R beats and exact word integrity.
                expected_flat = []
                for tx_idx, (_base, words) in enumerate(expected_by_tx):
                    for b_idx, w in enumerate(words):
                        expected_flat.append((tx_idx, w, 1 if b_idx == len(words) - 1 else 0))
                self.assertEqual(len(master.r_received), len(expected_flat))
                for got, (exp_tx, exp_word, exp_last) in zip(master.r_received, expected_flat):
                    self.assertEqual(got.tx_tag, exp_tx)
                    self.assertEqual(got.data, exp_word)
                    self.assertEqual(got.last, exp_last)
                    self.assertEqual(got.resp, AXI_RESP_OKAY)
                    self.assertEqual(got.id, 0)

    def test_configurable_widths_and_narrow_bursts(self):
        """Test data widths 32/64/128/256, addr widths 31/32/48, and narrow 32-bit/128-bit bursts."""
        for data_w, addr_w in ((32, 31), (64, 32), (128, 48), (256, 48)):
            with self.subTest(data_w=data_w, addr_w=addr_w):
                mem_bits = min(31, addr_w)
                cfg = AXI4ResponderConfig(
                    addr_width=addr_w,
                    mem_addr_bits=mem_bits,
                    data_width=data_w,
                    id_width=1,
                    max_rd_outstanding=4,
                    max_wr_outstanding=4,
                )
                resp = AXI4MIGResponder(cfg, monitor_ref_mem=True)
                master = AXI4BehavioralMaster(resp)
                bpb = cfg.bytes_per_beat
                words = [_pattern_word(data_w, i, bpb) for i in range(4)]
                master.queue_write(0x2000, words, awid=0)
                master.run_until_idle(max_steps=200)
                master.queue_read(0x2000, 4, arid=0)
                master.run_until_idle(max_steps=200)
                resp.assert_clean_and_drained()
                self.assertEqual([r.data for r in master.r_received], words)

        # Narrow 32-bit (size=2) write & read into a 256-bit (32 B/beat) MIG slave (`AxiNarrowBurst=true`).
        cfg256 = AXI4ResponderConfig(
            addr_width=48, mem_addr_bits=31, data_width=256, id_width=1, allow_narrow_bursts=True
        )
        resp = AXI4MIGResponder(cfg256, monitor_ref_mem=True)
        resp.mem.write_bytes(0x4000, b"\xAA" * 32)
        resp.monitor.ref_mem.write_bytes(0x4000, b"\xAA" * 32)
        master = AXI4BehavioralMaster(resp)
        # Write 4 bytes at offset 0x4004 (lanes 4..7) with size=2 (4 B beat).
        val32 = 0xDEADBEEF
        master.queue_write(0x4004, [val32 << (8 * 4)], strbs=[0xF << 4], size=2, awid=0)
        master.run_until_idle(max_steps=100)
        self.assertEqual(resp.mem.read_bytes(0x4000, 4), b"\xAA" * 4)
        self.assertEqual(resp.mem.read_bytes(0x4004, 4), val32.to_bytes(4, "little"))
        self.assertEqual(resp.mem.read_bytes(0x4008, 4), b"\xAA" * 4)
        master.queue_read(0x4004, 1, size=2, arid=0)
        master.run_until_idle(max_steps=100)
        resp.assert_clean_and_drained()
        got_lane = (master.r_received[0].data >> (8 * 4)) & 0xFFFFFFFF
        self.assertEqual(got_lane, val32)

    def test_4kib_aligned_boundary_bursts_legal(self):
        """Exact 4 KiB-aligned boundary bursts (128x32B, 256x16B, tail-beat 0x0FE0, split) pass."""
        # 256-bit bus: 128 beats at 0x0000 ends at 0x0FFF; 1 beat at 0x0FE0 ends at 0x0FFF;
        # split burst: 2 beats at 0x0FC0 + 4 beats at 0x1000.
        cfg256 = AXI4ResponderConfig(
            addr_width=48, mem_addr_bits=31, data_width=256, max_rd_outstanding=4, read_latency=1
        )
        resp256 = AXI4MIGResponder(cfg256)
        master256 = AXI4BehavioralMaster(resp256)
        master256.queue_read(0x0000, 128, arid=0)  # len=127, 4096B exact
        master256.queue_read(0x0FE0, 1, arid=0)    # len=0, 0x0FE0..0x0FFF exact
        master256.queue_read(0x0FC0, 2, arid=0)    # len=1, 0x0FC0..0x0FFF exact
        master256.queue_read(0x1000, 4, arid=0)    # next 4 KiB page
        master256.run_until_idle(max_steps=400)
        resp256.assert_clean_and_drained()
        self.assertEqual(len(master256.r_received), 128 + 1 + 2 + 4)

        # 128-bit bus: 256 beats (AxLEN=255) at 0x2000 ends at 0x2FFF exact.
        cfg128 = AXI4ResponderConfig(
            addr_width=48, mem_addr_bits=31, data_width=128, max_rd_outstanding=2, read_latency=1
        )
        resp128 = AXI4MIGResponder(cfg128)
        master128 = AXI4BehavioralMaster(resp128)
        master128.queue_read(0x2000, 256, arid=0)  # len=255, 4096B exact
        master128.run_until_idle(max_steps=400)
        resp128.assert_clean_and_drained()
        self.assertEqual(len(master128.r_received), 256)
        self.assertEqual(master128.r_received[-1].last, 1)

    def test_backpressure_determinism_and_error_injection(self):
        """Deterministic PRNG/pattern backpressure reproduces identically; SLVERR/DECERR inject cleanly."""
        def run_random_seed(seed: int) -> tuple[int, list[int], list[int]]:
            cfg = AXI4ResponderConfig(
                addr_width=48,
                mem_addr_bits=31,
                data_width=128,
                max_rd_outstanding=4,
                max_wr_outstanding=4,
                backpressure=ChannelBackpressure.random(seed=seed, ready_prob=0.55),
                r_error_rules=(ErrorInjectionRule(resp=AXI_RESP_SLVERR, tx_index=1, beat_idx=1),),
                b_error_rules=(ErrorInjectionRule(resp=AXI_RESP_SLVERR, tx_index=2),),
            )
            resp = AXI4MIGResponder(cfg)
            master = AXI4BehavioralMaster(
                resp,
                r_ready_schedule=BackpressureSchedule("pattern", pattern=(1, 0, 1, 1, 0)),
                b_ready_schedule=BackpressureSchedule("random", ready_prob=0.6, seed=seed + 99),
            )
            for i in range(4):
                words = [_pattern_word(i, b, 16) for b in range(2)]
                master.queue_write(0x8000 + i * 0x40, words)
            master.run_until_idle(max_steps=400)
            for i in range(3):
                master.queue_read(0x8000 + i * 0x40, 2)
            master.run_until_idle(max_steps=400)
            resp.assert_clean_and_drained()
            return (
                resp.cycles,
                [b.resp for b in master.b_received],
                [r.resp for r in master.r_received],
            )

        run_a = run_random_seed(42)
        run_b = run_random_seed(42)
        self.assertEqual(run_a, run_b)
        self.assertEqual(run_a[1], [AXI_RESP_OKAY, AXI_RESP_OKAY, AXI_RESP_SLVERR, AXI_RESP_OKAY])
        self.assertEqual(
            run_a[2],
            [
                AXI_RESP_OKAY, AXI_RESP_OKAY,      # tx 0
                AXI_RESP_OKAY, AXI_RESP_SLVERR,    # tx 1 beat 1 SLVERR
                AXI_RESP_OKAY, AXI_RESP_OKAY,      # tx 2
            ],
        )

    def test_oob_read_and_write_decerr_interleaved_in_order(self):
        """Out-of-range reads (ARLEN+1 DECERR + RLAST) and writes (W drain + single DECERR B)."""
        vram_bytes = 0x10400  # Explicit capacity inside 48->31-bit space (allows same-4KiB straddle).
        cfg = AXI4ResponderConfig(
            addr_width=48,
            mem_addr_bits=31,
            data_width=256,
            id_width=1,
            vram_bytes=vram_bytes,
            max_rd_outstanding=4,
            max_wr_outstanding=4,
            read_latency=3,
            write_b_latency=2,
        )
        resp = AXI4MIGResponder(cfg, monitor_ref_mem=True)
        master = AXI4BehavioralMaster(resp)

        # Queue interleaved in-range, high-bit OOB (bit 31 set), vram_bytes-straddling OOB
        # (within same 4 KiB page 0x103E0..0x1041F), and in-range writes with the SAME ID=0.
        w0 = [_pattern_word(1, b, 32) for b in range(2)]
        w_oob_31 = [_pattern_word(2, b, 32) for b in range(3)]
        w_oob_cap = [_pattern_word(3, b, 32) for b in range(2)]
        w1 = [_pattern_word(4, b, 32) for b in range(2)]

        master.queue_write(0x1000, w0, awid=0)
        master.queue_write((1 << 31) | 0x1000, w_oob_31, awid=0)  # upper bit 31 set
        master.queue_write(vram_bytes - 32, w_oob_cap, awid=0)     # beat 1 crosses vram_bytes (no 4KiB cross)
        master.queue_write(0x2000, w1, awid=0)
        master.run_until_idle(max_steps=300)

        self.assertEqual([b.resp for b in master.b_received], [
            AXI_RESP_OKAY, AXI_RESP_DECERR, AXI_RESP_DECERR, AXI_RESP_OKAY,
        ])
        self.assertEqual(len(resp.in_range_aw_log), 2)
        self.assertEqual(len(resp.oob_aw_log), 2)
        # Verify OOB writes drained all W beats without modifying backing memory at aliased offsets.
        self.assertEqual(len(resp.oob_aw_log[0]["beats_captured"]), 3)
        self.assertEqual(len(resp.oob_aw_log[1]["beats_captured"]), 2)
        self.assertEqual(resp.mem.read_word(0x1000, 32), w0[0])
        self.assertEqual(resp.mem.read_word(vram_bytes - 32, 32), 0)

        # Interleaved reads: in-range (2 beats) -> OOB bit47 (4 beats) -> in-range (2 beats).
        master.queue_read(0x1000, 2, arid=0)
        master.queue_read((1 << 47) | 0x40, 4, arid=0)
        master.queue_read(0x2000, 2, arid=0)
        master.run_until_idle(max_steps=300)
        resp.assert_clean_and_drained()

        self.assertEqual(len(resp.in_range_ar_log), 2)
        self.assertEqual(len(resp.oob_ar_log), 1)
        self.assertEqual(len(master.r_received), 2 + 4 + 2)
        # First 2 beats: w0, OKAY.
        self.assertEqual([r.data for r in master.r_received[:2]], w0)
        self.assertEqual([r.resp for r in master.r_received[:2]], [AXI_RESP_OKAY, AXI_RESP_OKAY])
        self.assertEqual([r.last for r in master.r_received[:2]], [0, 1])
        # Middle 4 beats: OOB DECERR, data=0, RLAST on final beat only.
        oob_beats = master.r_received[2:6]
        self.assertEqual([r.data for r in oob_beats], [0, 0, 0, 0])
        self.assertEqual([r.resp for r in oob_beats], [AXI_RESP_DECERR] * 4)
        self.assertEqual([r.last for r in oob_beats], [0, 0, 0, 1])
        # Final 2 beats: w1, OKAY.
        self.assertEqual([r.data for r in master.r_received[6:]], w1)
        self.assertEqual([r.resp for r in master.r_received[6:]], [AXI_RESP_OKAY, AXI_RESP_OKAY])
        self.assertEqual([r.last for r in master.r_received[6:]], [0, 1])

    def test_independent_aw_w_channels_w_before_aw(self):
        """W beats arriving strictly before AW handshake pair cleanly with zero violations."""
        cfg = AXI4ResponderConfig(
            addr_width=48,
            mem_addr_bits=31,
            data_width=256,
            id_width=1,
            max_wr_outstanding=4,
            allow_w_before_aw=True,
            write_b_latency=1,
        )
        resp = AXI4MIGResponder(cfg, monitor_ref_mem=True)
        master = AXI4BehavioralMaster(resp)
        words = [_pattern_word(77, b, 32) for b in range(3)]
        master.queue_write_beats(words)
        master.queue_write_aw(0x5000, 3, awid=0)

        # Drive W beats for 3 cycles while holding AW idle (`W` strictly precedes `AW`).
        for _ in range(3):
            master.step_once(drive_aw=False, drive_w=True, drive_ar=False)
        self.assertEqual(len(resp.w_log), 3)
        self.assertEqual(len(resp.aw_log), 0)

        # Now send AW and drain B, then read back to confirm data integrity.
        master.run_until_idle(max_steps=100)
        self.assertEqual(len(master.b_received), 1)
        self.assertEqual(master.b_received[0].resp, AXI_RESP_OKAY)

        master.queue_read(0x5000, 3, arid=0)
        master.run_until_idle(max_steps=100)
        resp.assert_clean_and_drained()
        self.assertEqual([r.data for r in master.r_received], words)

    def test_abort_zero_strobe_drain_legal(self):
        """Aborting mid-write completes remaining beats with WSTRB=0 and drains B cleanly."""
        cfg = AXI4ResponderConfig(
            addr_width=48, mem_addr_bits=31, data_width=256, max_wr_outstanding=4, write_b_latency=1
        )
        resp = AXI4MIGResponder(cfg, hold_w=True)
        resp.mem.write_bytes(0x3000, b"\x5A" * 128)

        # Cycle 0: AW accepted, W beat 0 stalled (`w_ready=0`) with full strobe.
        w0 = _pattern_word(9, 0, 32)
        resp.step(
            aw=AWSignals(valid=1, addr=0x3000, len=3, size=5, burst=AXI_BURST_INCR, id=0),
            w=WSignals(valid=1, data=w0, strb=cfg.full_strb_mask, last=0),
            abort=False,
        )
        # Cycle 1: assert abort while beat 0 is already stalled -> must keep beat 0 stable!
        # Release hold_w so cycle 2's registered w_ready becomes 1.
        resp.hold_w = False
        resp.step(
            w=WSignals(valid=1, data=w0, strb=cfg.full_strb_mask, last=0),
            abort=True,
        )
        # Cycle 2: beat 0 (already stalled before abort) handshakes with original full strobe.
        resp.step(
            w=WSignals(valid=1, data=w0, strb=cfg.full_strb_mask, last=0),
            abort=True,
        )
        # Cycles 3..5: remaining 3 newly-presented drain beats MUST use WSTRB=0 through WLAST=1.
        resp.step(w=WSignals(valid=1, data=0, strb=0, last=0), abort=True)
        resp.step(w=WSignals(valid=1, data=0, strb=0, last=0), abort=True)
        resp.step(w=WSignals(valid=1, data=0, strb=0, last=1), abort=True)
        # Drain B while abort stays asserted.
        for _ in range(10):
            if resp.in_flight == 0:
                break
            resp.step(b_ready=1, abort=True)
        # Release abort only after full drain.
        resp.step(abort=False)

        resp.assert_clean_and_drained()
        self.assertEqual(resp.mem.read_word(0x3000, 32), w0)
        self.assertEqual(resp.mem.read_bytes(0x3020, 96), b"\x5A" * 96)

    def test_fair_burst_quantum_sharing_passes_starvation_bound(self):
        """2-core + PCIe vram_dma + cpu_mem_bridge fair burst-quantum sharing passes bounds."""
        masters = ("core0", "core1", "vram_dma", "cpu_mem_bridge")
        fair = BurstQuantumFairnessMonitor(
            master_names=masters,
            max_wait_cycles=32,
            max_burst_quantum=8,
            per_master_max_wait={"vram_dma": 28},
        )
        # Round-robin burst-quantum arbiter: each master gets at most 8 consecutive ARs while others wait.
        quantum = 8
        owner_idx = 0
        streak = 0
        for cycle in range(320):
            # core0 & core1 continuously active; vram_dma requests bursts every 10 cycles; cpu every 17.
            req = {"core0", "core1"}
            if (cycle % 10) < 6:
                req.add("vram_dma")
            if (cycle % 17) < 3:
                req.add("cpu_mem_bridge")

            # Rotate if current owner not requesting or quantum exhausted under contention.
            owner = masters[owner_idx]
            other_waiting = any(m != owner for m in req)
            if (owner not in req) or (other_waiting and streak >= quantum):
                for step_i in range(1, len(masters) + 1):
                    cand = masters[(owner_idx + step_i) % len(masters)]
                    if cand in req:
                        owner_idx = (owner_idx + step_i) % len(masters)
                        owner = cand
                        streak = 0
                        break
            streak += 1
            fair.observe(cycle, req, granted_master=owner)

        fair.assert_fair()
        summary = fair.summary()
        for m in masters:
            self.assertGreater(summary["grants"][m], 0)
            self.assertLessEqual(summary["max_contended_consecutive_grants"][m], quantum)
        self.assertLessEqual(summary["max_wait_observed"]["vram_dma"], 28)

    def test_sv_trace_csv_and_jsonl_replay(self):
        """Monitor accepts SystemVerilog / xsim CSV and JSONL traces directly."""
        csv_trace = "\n".join([
            "cycle,ar_valid,ar_ready,ar_addr,ar_len,ar_size,ar_burst,ar_id,r_valid,r_ready,r_data,r_resp,r_last,r_id",
            "0,1,1,0x1000,1,5,1,0,0,1,0,0,0,0",
            "1,0,1,0,0,0,1,0,1,1,0x11223344,0,0,0",
            "2,0,1,0,0,0,1,0,1,1,0x55667788,0,1,0",
        ])
        cfg = AXI4ResponderConfig(addr_width=48, mem_addr_bits=31, data_width=256, id_width=1)
        mon_csv = AXI4ProtocolMonitor(cfg)
        self.assertEqual(mon_csv.verify_trace(parse_sv_trace_csv(csv_trace)), [])
        self.assertEqual(mon_csv.rd_completed, 1)

        jsonl_trace = "\n".join([
            '{"cycle": 0, "aw_valid": 1, "aw_ready": 1, "aw_addr": 4096, "aw_len": 0, "aw_size": 5, "aw_burst": 1, "aw_id": 0, "w_valid": 1, "w_ready": 1, "w_data": 99, "w_strb": 4294967295, "w_last": 1}',
            '{"cycle": 1, "b_valid": 1, "b_ready": 1, "b_resp": 0, "b_id": 0}',
        ])
        mon_jsonl = AXI4ProtocolMonitor(cfg)
        self.assertEqual(mon_jsonl.verify_trace(parse_sv_trace_jsonl(jsonl_trace)), [])
        self.assertEqual(mon_jsonl.wr_completed, 1)


# Negative Injection Tests -------------------------------------------------------------------------

class TestAXI4MonitorNegativeInjections(unittest.TestCase):
    def _make_monitor(self, **kwargs) -> AXI4ProtocolMonitor:
        cfg = AXI4ResponderConfig(
            addr_width=48,
            mem_addr_bits=31,
            data_width=256,
            id_width=1,
            max_rd_outstanding=4,
            max_wr_outstanding=4,
            **kwargs,
        )
        return AXI4ProtocolMonitor(cfg)

    def test_catch_4kib_boundary_crossing(self):
        mon = self._make_monitor()
        # AR at 0x0FE0, 2 beats x 32B -> ends at 0x101F (crosses 0x1000).
        mon.observe_cycle(AXICycleSignals(
            ar=ARSignals(valid=1, ready=1, addr=0x0FE0, len=1, size=5, burst=AXI_BURST_INCR, id=0),
        ))
        # AW at 0x1FC0, 3 beats x 32B -> ends at 0x201F (crosses 0x2000).
        mon.observe_cycle(AXICycleSignals(
            aw=AWSignals(valid=1, ready=1, addr=0x1FC0, len=2, size=5, burst=AXI_BURST_INCR, id=0),
        ))
        codes = _violation_codes(mon.violations)
        self.assertEqual(codes.count("FOUR_KIB_BOUNDARY_CROSS"), 2)
        self.assertEqual([v.channel for v in mon.violations], ["AR", "AW"])

    def test_catch_axlen_gt_255_wrong_burst_alignment_and_size(self):
        mon = self._make_monitor()
        # AxLEN = 256 (257 beats) on 32-bit narrow beat (size=2, 1028B < 4KiB) -> AXLEN_EXCEEDS_255.
        mon.observe_cycle(AXICycleSignals(
            ar=ARSignals(valid=1, ready=1, addr=0x0000, len=256, size=2, burst=AXI_BURST_INCR, id=0),
        ))
        # Wrong burst types: FIXED (0) on AR, WRAP (2) on AW.
        mon.observe_cycle(AXICycleSignals(
            ar=ARSignals(valid=1, ready=1, addr=0x0100, len=0, size=5, burst=AXI_BURST_FIXED, id=0),
            aw=AWSignals(valid=1, ready=1, addr=0x0200, len=0, size=5, burst=AXI_BURST_WRAP, id=0),
        ))
        # Unaligned address (0x1010 for size=5 / 32B) and AxSIZE > bus beat shift (size=6).
        mon.observe_cycle(AXICycleSignals(
            ar=ARSignals(valid=1, ready=1, addr=0x1010, len=0, size=5, burst=AXI_BURST_INCR, id=0),
            aw=AWSignals(valid=1, ready=1, addr=0x1000, len=0, size=6, burst=AXI_BURST_INCR, id=0),
        ))
        codes = _violation_codes(mon.violations)
        self.assertIn("AXLEN_EXCEEDS_255", codes)
        self.assertEqual(codes.count("BURST_TYPE_NOT_INCR"), 2)
        self.assertIn("UNALIGNED_ADDR", codes)
        self.assertIn("AXSIZE_EXCEEDS_BUS_WIDTH", codes)

    def test_catch_premature_and_missing_rlast(self):
        # Premature RLAST on beat 1 of a 3-beat read.
        mon_pre = self._make_monitor()
        mon_pre.observe_cycle(AXICycleSignals(
            ar=ARSignals(valid=1, ready=1, addr=0x1000, len=2, size=5, burst=AXI_BURST_INCR, id=0),
        ))
        mon_pre.observe_cycle(AXICycleSignals(
            r=RSignals(valid=1, ready=1, data=1, resp=AXI_RESP_OKAY, last=0, id=0),
        ))
        mon_pre.observe_cycle(AXICycleSignals(
            r=RSignals(valid=1, ready=1, data=2, resp=AXI_RESP_OKAY, last=1, id=0),
        ))
        self.assertIn("RLAST_PREMATURE", _violation_codes(mon_pre.violations))

        # Missing RLAST on beat 2 (final beat) of a 2-beat read.
        mon_miss = self._make_monitor()
        mon_miss.observe_cycle(AXICycleSignals(
            ar=ARSignals(valid=1, ready=1, addr=0x1000, len=1, size=5, burst=AXI_BURST_INCR, id=0),
        ))
        mon_miss.observe_cycle(AXICycleSignals(
            r=RSignals(valid=1, ready=1, data=1, resp=AXI_RESP_OKAY, last=0, id=0),
        ))
        mon_miss.observe_cycle(AXICycleSignals(
            r=RSignals(valid=1, ready=1, data=2, resp=AXI_RESP_OKAY, last=0, id=0),
        ))
        self.assertIn("RLAST_MISSING", _violation_codes(mon_miss.violations))

    def test_catch_premature_and_missing_wlast(self):
        # Premature WLAST on beat 0 of a 3-beat write.
        mon_pre = self._make_monitor()
        mon_pre.observe_cycle(AXICycleSignals(
            aw=AWSignals(valid=1, ready=1, addr=0x1000, len=2, size=5, burst=AXI_BURST_INCR, id=0),
            w=WSignals(valid=1, ready=1, data=1, strb=0xFFFFFFFF, last=1),
        ))
        self.assertIn("WLAST_PREMATURE", _violation_codes(mon_pre.violations))

        # Missing WLAST on beat 1 (final beat) of a 2-beat write.
        mon_miss = self._make_monitor()
        mon_miss.observe_cycle(AXICycleSignals(
            aw=AWSignals(valid=1, ready=1, addr=0x1000, len=1, size=5, burst=AXI_BURST_INCR, id=0),
            w=WSignals(valid=1, ready=1, data=1, strb=0xFFFFFFFF, last=0),
        ))
        mon_miss.observe_cycle(AXICycleSignals(
            w=WSignals(valid=1, ready=1, data=2, strb=0xFFFFFFFF, last=0),
        ))
        self.assertIn("WLAST_MISSING", _violation_codes(mon_miss.violations))

    def test_catch_valid_drop_and_payload_mutation_before_ready(self):
        # Drop VALID before READY on all 5 channels.
        mon = self._make_monitor()
        mon.observe_cycle(AXICycleSignals(
            ar=ARSignals(valid=1, ready=0, addr=0x1000, len=0, size=5, burst=AXI_BURST_INCR, id=0),
            r=RSignals(valid=1, ready=0, data=0xAA, resp=AXI_RESP_OKAY, last=1, id=0),
            aw=AWSignals(valid=1, ready=0, addr=0x2000, len=0, size=5, burst=AXI_BURST_INCR, id=0),
            w=WSignals(valid=1, ready=0, data=0xBB, strb=0xFFFFFFFF, last=1),
            b=BSignals(valid=1, ready=0, resp=AXI_RESP_OKAY, id=0),
        ))
        # Next cycle: all 5 channels illegally drop VALID while never handshaked!
        mon.observe_cycle(AXICycleSignals())
        dropped = [v.channel for v in mon.violations if v.code == "VALID_DROPPED_BEFORE_READY"]
        self.assertEqual(set(dropped), {"AR", "R", "AW", "W", "B"})

        # Mutate payload while ARVALID=1, ARREADY=0.
        mon_mut = self._make_monitor()
        mon_mut.observe_cycle(AXICycleSignals(
            ar=ARSignals(valid=1, ready=0, addr=0x1000, len=1, size=5, burst=AXI_BURST_INCR, id=0),
        ))
        mon_mut.observe_cycle(AXICycleSignals(
            ar=ARSignals(valid=1, ready=1, addr=0x1020, len=1, size=5, burst=AXI_BURST_INCR, id=0),
        ))
        self.assertIn("PAYLOAD_CHANGED_WHILE_STALLED", _violation_codes(mon_mut.violations))

    def test_catch_same_id_out_of_order_and_illegal_beat_interleave(self):
        # 1) Explicit tx_tag: out-of-order R (tx 1 returns before tx 0 on same ID=0).
        mon_ooo = self._make_monitor()
        mon_ooo.observe_cycle(AXICycleSignals(
            ar=ARSignals(valid=1, ready=1, addr=0x1000, len=1, size=5, burst=AXI_BURST_INCR, id=0),
        ))
        mon_ooo.observe_cycle(AXICycleSignals(
            ar=ARSignals(valid=1, ready=1, addr=0x2000, len=1, size=5, burst=AXI_BURST_INCR, id=0),
        ))
        mon_ooo.observe_cycle(AXICycleSignals(
            r=RSignals(valid=1, ready=1, data=0x2222, resp=AXI_RESP_OKAY, last=0, id=0, tx_tag=1),
        ))
        self.assertIn("SAME_ID_OUT_OF_ORDER_R", _violation_codes(mon_ooo.violations))

        # 2) Wire-only (NO tx_tag!) via ref_mem: illegal same-ID beat interleave (tx0 beat0, then tx1 beat0).
        ref_mem = SparseByteMemory()
        ref_mem.write_word(0x1000, 0xAAAA_0000, 0xFFFFFFFF, 32)
        ref_mem.write_word(0x1020, 0xAAAA_0001, 0xFFFFFFFF, 32)
        ref_mem.write_word(0x2000, 0xBBBB_0000, 0xFFFFFFFF, 32)
        ref_mem.write_word(0x2020, 0xBBBB_0001, 0xFFFFFFFF, 32)
        cfg = AXI4ResponderConfig(addr_width=48, mem_addr_bits=31, data_width=256, id_width=1)
        mon_int = AXI4ProtocolMonitor(cfg, ref_mem=ref_mem)
        mon_int.observe_cycle(AXICycleSignals(
            ar=ARSignals(valid=1, ready=1, addr=0x1000, len=1, size=5, burst=AXI_BURST_INCR, id=0),
        ))
        mon_int.observe_cycle(AXICycleSignals(
            ar=ARSignals(valid=1, ready=1, addr=0x2000, len=1, size=5, burst=AXI_BURST_INCR, id=0),
        ))
        # Beat 0 of tx 0 (legal), then beat 0 of tx 1 interleaved before tx 0 RLAST (ILLEGAL!).
        mon_int.observe_cycle(AXICycleSignals(
            r=RSignals(valid=1, ready=1, data=0xAAAA_0000, resp=AXI_RESP_OKAY, last=0, id=0),
        ))
        mon_int.observe_cycle(AXICycleSignals(
            r=RSignals(valid=1, ready=1, data=0xBBBB_0000, resp=AXI_RESP_OKAY, last=0, id=0),
        ))
        self.assertIn("SAME_ID_ILLEGAL_BEAT_INTERLEAVE", _violation_codes(mon_int.violations))

        # 3) Same-ID out-of-order B & B before WLAST.
        mon_b = self._make_monitor()
        mon_b.observe_cycle(AXICycleSignals(
            aw=AWSignals(valid=1, ready=1, addr=0x1000, len=0, size=5, burst=AXI_BURST_INCR, id=0),
            w=WSignals(valid=1, ready=1, data=1, strb=0xFFFFFFFF, last=1),
        ))
        mon_b.observe_cycle(AXICycleSignals(
            aw=AWSignals(valid=1, ready=1, addr=0x2000, len=1, size=5, burst=AXI_BURST_INCR, id=0),
        ))
        # B returns tx_tag=1 before tx_tag=0 (out-of-order same-ID B).
        mon_b.observe_cycle(AXICycleSignals(
            b=BSignals(valid=1, ready=1, resp=AXI_RESP_OKAY, id=0, tx_tag=1),
        ))
        # Second B arrives before AW#1 even got its W beats (B_BEFORE_WLAST).
        mon_b.observe_cycle(AXICycleSignals(
            b=BSignals(valid=1, ready=1, resp=AXI_RESP_OKAY, id=0, tx_tag=1),
        ))
        b_codes = _violation_codes(mon_b.violations)
        self.assertIn("SAME_ID_OUT_OF_ORDER_B", b_codes)
        self.assertIn("B_BEFORE_WLAST", b_codes)

    def test_catch_oob_response_mismatches(self):
        """Monitor catches a buggy slave returning OKAY instead of DECERR for OOB transactions."""
        mon = self._make_monitor()
        # OOB read (bit 31 set) illegally answered with OKAY instead of DECERR.
        mon.observe_cycle(AXICycleSignals(
            ar=ARSignals(valid=1, ready=1, addr=(1 << 31) | 0x40, len=0, size=5, burst=AXI_BURST_INCR, id=0),
        ))
        mon.observe_cycle(AXICycleSignals(
            r=RSignals(valid=1, ready=1, data=0, resp=AXI_RESP_OKAY, last=1, id=0),
        ))
        # OOB write (bit 47 set) illegally answered with OKAY instead of DECERR.
        mon.observe_cycle(AXICycleSignals(
            aw=AWSignals(valid=1, ready=1, addr=(1 << 47) | 0x20, len=0, size=5, burst=AXI_BURST_INCR, id=0),
            w=WSignals(valid=1, ready=1, data=0, strb=0xFFFFFFFF, last=1),
        ))
        mon.observe_cycle(AXICycleSignals(
            b=BSignals(valid=1, ready=1, resp=AXI_RESP_OKAY, id=0),
        ))
        codes = _violation_codes(mon.violations)
        self.assertIn("OOB_READ_RESP_MISMATCH", codes)
        self.assertIn("OOB_WRITE_RESP_MISMATCH", codes)

    def test_catch_starvation_and_quantum_exceeded(self):
        """Starvation injector (core0 hogs bus while core1 & vram_dma wait) is caught."""
        fair = BurstQuantumFairnessMonitor(
            master_names=("core0", "core1", "vram_dma", "cpu_mem_bridge"),
            max_wait_cycles=20,
            max_burst_quantum=8,
        )
        for cycle in range(30):
            fair.observe(cycle, requesting_masters=("core0", "core1", "vram_dma"), granted_master="core0")

        codes = _violation_codes(fair.violations)
        self.assertIn("FAIRNESS_QUANTUM_EXCEEDED", codes)
        self.assertIn("FAIRNESS_STARVATION", codes)
        starved = {v.details["master"] for v in fair.violations if v.code == "FAIRNESS_STARVATION"}
        self.assertEqual(starved, {"core1", "vram_dma"})
        with self.assertRaises(AssertionError):
            fair.assert_fair()

    def test_catch_abort_nonzero_wstrb_new_cmd_and_undrained(self):
        mon = self._make_monitor()
        mon.observe_cycle(AXICycleSignals(
            aw=AWSignals(valid=1, ready=1, addr=0x1000, len=1, size=5, burst=AXI_BURST_INCR, id=0),
            w=WSignals(valid=1, ready=1, data=0x11, strb=0xFFFFFFFF, last=0),
            abort=False,
        ))
        # Enter abort; issue a fresh W beat with non-zero WSTRB AND an illegal new AR!
        mon.observe_cycle(AXICycleSignals(
            ar=ARSignals(valid=1, ready=1, addr=0x2000, len=0, size=5, burst=AXI_BURST_INCR, id=0),
            w=WSignals(valid=1, ready=1, data=0x22, strb=0x000000FF, last=1),
            abort=True,
        ))
        # Exit abort prematurely while B and R are still in flight!
        mon.observe_cycle(AXICycleSignals(abort=False))
        codes = _violation_codes(mon.violations)
        self.assertIn("ABORT_NONZERO_WSTRB", codes)
        self.assertIn("ABORT_NEW_CMD_ISSUED", codes)
        self.assertIn("INFLIGHT_NOT_DRAINED", codes)

    def test_cycle_cap_enforced(self):
        with self.assertRaisesRegex(ValueError, r"exceeds bounded cap"):
            AXI4ResponderConfig(max_cycles=DEFAULT_MAX_CYCLES + 1, enforce_cycle_cap=True)

        cfg = AXI4ResponderConfig(max_cycles=5, enforce_cycle_cap=True)
        resp = AXI4MIGResponder(cfg)
        for _ in range(5):
            resp.step()
        with self.assertRaises(CycleCapExceededError):
            resp.step()


# Bounded Migen AXIInterface Micro-Check (< 200 cycles) --------------------------------------------

@unittest.skipUnless(_has_migen_and_litex(), "migen / litex not available in current Python environment")
class TestMigenAXIInterfaceMicroCheck(unittest.TestCase):
    def test_litex_axi4_constant_parity(self):
        from litex.soc.interconnect.axi import (
            BURST_FIXED,
            BURST_INCR,
            BURST_WRAP,
            RESP_DECERR,
            RESP_EXOKAY,
            RESP_OKAY,
            RESP_SLVERR,
        )

        self.assertEqual(AXI_BURST_FIXED, BURST_FIXED)
        self.assertEqual(AXI_BURST_INCR, BURST_INCR)
        self.assertEqual(AXI_BURST_WRAP, BURST_WRAP)
        self.assertEqual(AXI_RESP_OKAY, RESP_OKAY)
        self.assertEqual(AXI_RESP_EXOKAY, RESP_EXOKAY)
        self.assertEqual(AXI_RESP_SLVERR, RESP_SLVERR)
        self.assertEqual(AXI_RESP_DECERR, RESP_DECERR)

    def test_migen_axi_interface_multi_outstanding_and_oob_under_200_cycles(self):
        from migen import Module, run_simulation
        from litex.soc.interconnect.axi.axi_full import AXIInterface

        class TinyMockAXIMaster(Module):
            def __init__(self):
                self.m_axi = AXIInterface(
                    data_width=256,
                    address_width=48,
                    id_width=1,
                    addressing="byte",
                    version="axi4",
                )

        dut = TinyMockAXIMaster()
        cfg = AXI4ResponderConfig(
            addr_width=48,
            mem_addr_bits=31,
            data_width=256,
            id_width=1,
            max_rd_outstanding=4,
            max_wr_outstanding=4,
            read_latency=4,
            write_b_latency=2,
            backpressure=ChannelBackpressure.periodic(on_cycles=3, off_cycles=1, stagger=True),
            max_cycles=200,
        )
        slave = MigenAXI4MIGResponder(dut.m_axi, cfg, monitor_ref_mem=True)

        w0 = [_pattern_word(101, 0, 32), _pattern_word(101, 1, 32)]
        w1 = [_pattern_word(102, 0, 32), _pattern_word(102, 1, 32)]
        w_oob = [_pattern_word(103, 0, 32), _pattern_word(103, 1, 32)]
        observed = {"b": [], "r": []}

        def send_aw(addr, length):
            axi = dut.m_axi
            yield axi.aw.addr.eq(addr)
            yield axi.aw.len.eq(length)
            yield axi.aw.size.eq(5)
            yield axi.aw.burst.eq(AXI_BURST_INCR)
            yield axi.aw.id.eq(0)
            yield axi.aw.valid.eq(1)
            for _ in range(32):
                yield
                if (yield axi.aw.ready):
                    break
            else:
                raise AssertionError("AW handshake timeout")
            yield axi.aw.valid.eq(0)

        def send_w(words):
            axi = dut.m_axi
            for idx, word in enumerate(words):
                yield axi.w.data.eq(word)
                yield axi.w.strb.eq(cfg.full_strb_mask)
                yield axi.w.last.eq(1 if idx == len(words) - 1 else 0)
                yield axi.w.valid.eq(1)
                for _ in range(32):
                    yield
                    if (yield axi.w.ready):
                        break
                else:
                    raise AssertionError("W handshake timeout")
            yield axi.w.valid.eq(0)

        def recv_b(count):
            axi = dut.m_axi
            got = []
            yield axi.b.ready.eq(1)
            for _ in range(64):
                yield
                if (yield axi.b.valid):
                    got.append((int((yield axi.b.resp)), int((yield axi.b.id))))
                    if len(got) == count:
                        break
            else:
                raise AssertionError(f"B timeout ({len(got)}/{count})")
            yield axi.b.ready.eq(0)
            return got

        def send_ar(addr, length):
            axi = dut.m_axi
            yield axi.ar.addr.eq(addr)
            yield axi.ar.len.eq(length)
            yield axi.ar.size.eq(5)
            yield axi.ar.burst.eq(AXI_BURST_INCR)
            yield axi.ar.id.eq(0)
            yield axi.ar.valid.eq(1)
            for _ in range(32):
                yield
                if (yield axi.ar.ready):
                    break
            else:
                raise AssertionError("AR handshake timeout")
            yield axi.ar.valid.eq(0)

        def recv_r(nbeats):
            axi = dut.m_axi
            got = []
            yield axi.r.ready.eq(1)
            for _ in range(96):
                yield
                if (yield axi.r.valid):
                    got.append((
                        int((yield axi.r.data)),
                        int((yield axi.r.resp)),
                        int((yield axi.r.last)),
                        int((yield axi.r.id)),
                    ))
                    if len(got) == nbeats:
                        break
            else:
                raise AssertionError(f"R timeout ({len(got)}/{nbeats})")
            yield axi.r.ready.eq(0)
            return got

        def tb():
            # 1) Two in-range writes + one OOB write (48->31 bit upper bit 31 set).
            yield from send_aw(0x1000, 1)
            yield from send_w(w0)
            yield from send_aw(0x2000, 1)
            yield from send_w(w1)
            yield from send_aw((1 << 31) | 0x1000, 1)
            yield from send_w(w_oob)
            observed["b"] = yield from recv_b(3)

            # 2) Three pipelined multi-outstanding same-ID reads (2 in-range + 1 OOB bit 47 set).
            yield from send_ar(0x1000, 1)
            yield from send_ar(0x2000, 1)
            yield from send_ar((1 << 47) | 0x40, 1)
            observed["r"] = yield from recv_r(6)
            yield

        run_simulation(dut, [tb(), slave.generator()])

        slave.responder.assert_clean_and_drained()
        self.assertLess(slave.cycles, 200)
        self.assertGreaterEqual(slave.responder.max_rd_outstanding_observed, 2)
        self.assertEqual(len(slave.responder.oob_aw_log), 1)
        self.assertEqual(len(slave.responder.oob_ar_log), 1)
        self.assertEqual(observed["b"], [
            (AXI_RESP_OKAY, 0),
            (AXI_RESP_OKAY, 0),
            (AXI_RESP_DECERR, 0),
        ])
        self.assertEqual(observed["r"], [
            (w0[0], AXI_RESP_OKAY, 0, 0),
            (w0[1], AXI_RESP_OKAY, 1, 0),
            (w1[0], AXI_RESP_OKAY, 0, 0),
            (w1[1], AXI_RESP_OKAY, 1, 0),
            (0, AXI_RESP_DECERR, 0, 0),
            (0, AXI_RESP_DECERR, 1, 0),
        ])


if __name__ == "__main__":
    unittest.main()
