#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""RT1-1 / RW-1.2b bounded CDC micro-sims, elaborated Verilog sync-read BRAM audit, and SoC contracts.

Covers:
  - Synchronous-read BRAM FIFO guard (`apply_sync_read_fifo_ram_style`, `make_sync_bram_fifo`,
    `make_async_bram_cdc_fifo`) rejecting `async_read=True` and unbuffered FIFOs with `ValueError`.
  - `_NativeWriteCDCDrainTracker` parameterized depths (`16`, `32`, `64`), back-to-back writes,
    heavy backpressure, output-stage drain integrity (zero premature drain), overflow/underflow
    detection, and zero deadlock (all sims strictly bounded `<= 2000` cycles).
  - `LiteNPUAXIClockDomainCrossing` (`256-bit` and `128-bit`, `depth=32` and `depth=64`) using
    `AsyncFIFOBuffered` + `("ram_style", "block")` under asymmetric clock ratios and heavy `READY`
    backpressure: 100% beat integrity, strict order, clean drain without premature completion.
  - Mandatory elaborated Verilog audit (`migen.fhdl.verilog.convert` + LiteX emitter + `xvlog`
    syntax check when available via `PATH`): every `(* ram_style = "block" *)` array is read ONLY
    inside clocked `always @(posedge ...)` blocks with ZERO combinational async reads.
  - `add_litenpu()` backward compatibility, explicit AXI/Native CDC depth parameterization, and
    `dma_fifo_depth` / `scratchpad_fifo_depth` / `scratchpad_ram_style` passthrough contracts.
"""

from __future__ import annotations

import importlib
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from migen import *
from migen.fhdl import verilog as migen_verilog

from litex.build.generic_platform import GenericPlatform
from litex.soc.integration.soc_core import SoCMini
from litex.soc.interconnect import stream
from litex.soc.interconnect.axi.axi_full import AXIInterface
from litedram.common import LiteDRAMNativePort
from litedram.frontend.adapter import LiteDRAMNativePortCDC

from litenpu.common import HWFeature, get_build_dir
from litenpu.soc import integration as soc_integration
from litenpu.soc.integration import (
    AXI_CDC_ROLE_DEFAULTS,
    LiteNPUAXIClockDomainCrossing,
    LiteNPUCore,
    _NativeWriteCDCDrainTracker,
    _get_native_port_cdc_cls,
    add_litenpu,
    apply_sync_read_fifo_ram_style,
    make_async_bram_cdc_fifo,
    make_sync_bram_fifo,
    resolve_axi_cdc_depths,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent


# Helpers ------------------------------------------------------------------------------------------

def _pattern_word(seed: int, index: int, width_bits: int) -> int:
    nbytes = width_bits // 8
    return int.from_bytes(
        bytes(((seed * 29 + index * 43 + j * 17 + 7) & 0xFF) for j in range(nbytes)),
        "little",
    )


def _audit_verilog_bram_sync_reads(verilog_text: str) -> list[dict[str, int | str]]:
    """Audit elaborated Verilog for `(* ram_style = "block" *)` arrays and verify 0 async reads.

    Returns a list of `{"name", "width", "depth", "clocked_reads", "clocked_writes"}` for every
    `(* ram_style = "block" *)` array declared in `verilog_text`. Raises `AssertionError` if any
    block-RAM-tagged array has a combinational `assign ... = <mem>[...]` or combinational
    `always @(*)` reference.
    """
    lines = verilog_text.splitlines()
    block_arrays: dict[str, dict[str, int | str]] = {}

    decl_re = re.compile(
        r"reg\s*\[\s*(\d+)\s*:\s*(\d+)\s*\]\s*([A-Za-z_][A-Za-z0-9_$]*)\s*\[\s*0\s*:\s*(\d+)\s*\]\s*;"
    )
    for idx, line in enumerate(lines):
        # Migen emits `(* ram_style = "block" *) reg [...] mem[0:D];` on one line;
        # LiteX emits `(* ram_style = "block" *)` on the preceding line.
        m = decl_re.search(line)
        if m is None:
            continue
        has_block_attr = ('ram_style = "block"' in line) or (
            idx > 0 and 'ram_style = "block"' in lines[idx - 1]
        )
        if not has_block_attr:
            continue
        hi, lo, name, max_idx = int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4))
        block_arrays[name] = {
            "name": name,
            "width": abs(hi - lo) + 1,
            "depth": max_idx + 1,
            "clocked_reads": 0,
            "clocked_writes": 0,
        }

    # Walk every line tracking whether we are inside a clocked `always @(posedge ...)` block
    # or a combinational `always @(*)` block or top-level `assign`.
    in_always_kind: str | None = None  # "clocked" | "comb" | None
    block_depth = 0

    for lineno, raw_line in enumerate(lines, 1):
        code = re.sub(r"//.*$", "", raw_line).strip()
        if not code:
            continue
        if in_always_kind is None:
            if re.match(r"^always\s*@\s*\(\s*(?:posedge|negedge)\b", code):
                in_always_kind = "clocked"
                block_depth = len(re.findall(r"\bbegin\b", code)) - len(re.findall(r"\bend\b", code))
                if block_depth <= 0:
                    block_depth = 0
                continue
            if re.match(r"^always\s*@\s*\(\s*\*\s*\)", code):
                in_always_kind = "comb"
                block_depth = len(re.findall(r"\bbegin\b", code)) - len(re.findall(r"\bend\b", code))
                if block_depth <= 0:
                    block_depth = 0
                continue
        else:
            block_depth += len(re.findall(r"\bbegin\b", code))
            block_depth -= len(re.findall(r"\bend\b", code))

        for name, info in block_arrays.items():
            # Skip the declaration line itself.
            if decl_re.search(code) is not None and f" {name}[" in code:
                continue
            ref_pat = rf"\b{re.escape(name)}\s*\["
            if re.search(ref_pat, code) is None:
                continue
            if code.startswith("assign "):
                raise AssertionError(
                    f"Async combinational assign read on ram_style='block' array {name!r} at L{lineno}: {code}"
                )
            if in_always_kind != "clocked":
                raise AssertionError(
                    f"Non-clocked access (context={in_always_kind!r}) on ram_style='block' array "
                    f"{name!r} at L{lineno}: {code}"
                )
            if re.match(rf"^{re.escape(name)}\s*\[[^\]]*\]\s*<=", code):
                info["clocked_writes"] = int(info["clocked_writes"]) + 1
            else:
                info["clocked_reads"] = int(info["clocked_reads"]) + 1

        if in_always_kind is not None and block_depth <= 0:
            in_always_kind = None
            block_depth = 0

    for name, info in block_arrays.items():
        if int(info["clocked_reads"]) < 1 or int(info["clocked_writes"]) < 1:
            raise AssertionError(
                f"Expected both clocked writes and clocked reads on ram_style='block' array {name!r}, got {info}"
            )

    return list(block_arrays.values())


def _run_xvlog_if_available(verilog_text: str, module_name: str) -> bool:
    """Syntax-check `verilog_text` with `xvlog` when available on `PATH`. Returns True if executed."""
    xvlog = shutil.which("xvlog")
    if xvlog is None:
        return False
    tmp_root = get_build_dir("test_tmp")
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(tmp_root), prefix="rt1_xvlog_") as tmp:
        v_path = Path(tmp) / f"{module_name}.v"
        v_path.write_text(verilog_text, encoding="utf-8")
        proc = subprocess.run(
            [xvlog, "--nolog", str(v_path)],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"xvlog failed (rc={proc.returncode}) on {module_name}.v:\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
    return True


def _collect_mem_attrs(mod) -> list[tuple[Memory, set]]:
    mems = []
    for mem, _ in soc_integration._collect_fifo_memories(mod):
        mems.append((mem, set(getattr(mem, "attr", set()))))
    return mems


# 1. Sync-Read BRAM FIFO Guard Tests ---------------------------------------------------------------

class TestSyncReadBRAMFIFOGuard(unittest.TestCase):
    """Hard RTL guard: forbid `ram_style='block'` on `async_read=True` or unbuffered FIFOs."""

    def test_01_rejects_async_read_memory_and_unbuffered_fifos_for_block_ram_style(self) -> None:
        # (a) Raw Memory with async_read=True read port must fail for both "block" and "ultra".
        bad_mem = Memory(256, 32, name="bad_async_mem")
        bad_mem.get_port(write_capable=True)
        bad_mem.get_port(async_read=True)
        with self.assertRaisesRegex(ValueError, r"async_read=True"):
            apply_sync_read_fifo_ram_style(bad_mem, "block")
        with self.assertRaisesRegex(ValueError, r"async_read=True"):
            apply_sync_read_fifo_ram_style(bad_mem, "ultra", allow_ultra=True)

        # (b) Unbuffered SyncFIFO (fwft=True -> async_read=True) must be rejected.
        unbuf_sync = stream.SyncFIFO([("data", 256)], depth=32, buffered=False)
        with self.assertRaises(ValueError):
            apply_sync_read_fifo_ram_style(unbuf_sync, "block")
        with self.assertRaisesRegex(ValueError, r"SyncFIFOBuffered|buffered=True"):
            make_sync_bram_fifo([("data", 256)], depth=32, ram_style="block", buffered=False)

        # (c) Unbuffered AsyncFIFO / ClockDomainCrossing must be rejected for ram_style="block".
        unbuf_async = stream.AsyncFIFO([("data", 256)], depth=32, buffered=False)
        with self.assertRaisesRegex(ValueError, r"AsyncFIFOBuffered|buffered=True"):
            apply_sync_read_fifo_ram_style(unbuf_async, "block")
        unbuf_cdc = stream.ClockDomainCrossing(
            [("data", 256)], cd_from="npu", cd_to="sys", depth=32, buffered=False,
        )
        with self.assertRaisesRegex(ValueError, r"AsyncFIFOBuffered|buffered=True"):
            apply_sync_read_fifo_ram_style(unbuf_cdc, "block")
        with self.assertRaisesRegex(ValueError, r"AsyncFIFOBuffered|buffered=True"):
            make_async_bram_cdc_fifo(
                [("data", 256)], cd_from="npu", cd_to="sys", depth=32, ram_style="block", buffered=False,
            )

        # (d) LiteNPUAXIClockDomainCrossing must reject unbuffered + ram_style="block".
        m = AXIInterface(data_width=256, address_width=48, addressing="byte", id_width=1, version="axi4", clock_domain="npu")
        s = AXIInterface(data_width=256, address_width=48, addressing="byte", id_width=1, version="axi4", clock_domain="sys")
        with self.assertRaisesRegex(ValueError, r"AsyncFIFOBuffered|data_buffered=True"):
            LiteNPUAXIClockDomainCrossing(m, s, cd_from="npu", cd_to="sys", data_ram_style="block", data_buffered=False)
        with self.assertRaisesRegex(ValueError, r"AsyncFIFOBuffered|cmd_buffered=True"):
            LiteNPUAXIClockDomainCrossing(m, s, cd_from="npu", cd_to="sys", cmd_ram_style="block", cmd_buffered=False)

    def test_02_accepts_buffered_sync_and_async_fifos_and_tags_block_ram_style(self) -> None:
        sync_fifo = make_sync_bram_fifo([("data", 256)], depth=32, ram_style="block", buffered=True)
        sync_mems = _collect_mem_attrs(sync_fifo)
        self.assertEqual(len(sync_mems), 1)
        mem, attrs = sync_mems[0]
        self.assertIn(("ram_style", "block"), attrs)
        self.assertTrue(all(not p.async_read for p in mem.ports))

        async_cdc = make_async_bram_cdc_fifo(
            [("data", 256)], cd_from="npu", cd_to="sys", depth=64, ram_style="block", buffered=True,
        )
        async_mems = _collect_mem_attrs(async_cdc)
        self.assertEqual(len(async_mems), 1)
        amem, aattrs = async_mems[0]
        self.assertIn(("ram_style", "block"), aattrs)
        self.assertTrue(all(not p.async_read for p in amem.ports))
        self.assertTrue(all(p.mode == READ_FIRST for p in amem.ports))


# 2. `_NativeWriteCDCDrainTracker` Bounded Micro-Sims (<= 2000 cycles) -----------------------------

class TestNativeWriteCDCDrainTracker(unittest.TestCase):
    """Bounded micro-sims for `_NativeWriteCDCDrainTracker` depths (16/32/64), credits, and drain."""

    def test_03_parameterized_depths_16_32_64_back_to_back_backpressure_and_drain(self) -> None:
        native_cdc_cls = _get_native_port_cdc_cls()

        cases = [
            (16, 5, 11),  # fast producer -> slow consumer
            (32, 7, 10),  # fast producer -> slow consumer
            (64, 11, 5),  # slow producer -> fast consumer
        ]
        for depth, npu_period, sys_period in cases:
            with self.subTest(depth=depth, npu_period=npu_period, sys_period=sys_period):
                total_writes = depth + 20
                data_width   = 256
                strb_mask    = (1 << (data_width // 8)) - 1

                class _Harness(Module):
                    def __init__(self):
                        self.npu_wr = LiteDRAMNativePort("write", address_width=16, data_width=data_width, clock_domain="npu")
                        self.sys_wr = LiteDRAMNativePort("write", address_width=16, data_width=data_width, clock_domain="sys")
                        self.want_cmd  = Signal()
                        self.want_data = Signal()
                        self.submodules.wr_cdc = native_cdc_cls(
                            self.npu_wr,
                            self.sys_wr,
                            cmd_depth      = depth,
                            wdata_depth    = depth,
                            rdata_depth    = depth,
                            data_buffered  = True,
                            data_ram_style = "block",
                        )
                        self.submodules.tracker = _NativeWriteCDCDrainTracker(
                            self.npu_wr,
                            self.sys_wr,
                            npu_cd       = "npu",
                            max_inflight = depth,
                        )
                        # Real-hardware credit gating: zero combinational loop since
                        # `cmd_credit_ok`/`dat_credit_ok` depend purely on registered counts.
                        self.comb += [
                            self.npu_wr.cmd.valid.eq(self.want_cmd & self.tracker.cmd_credit_ok),
                            self.npu_wr.cmd.we.eq(self.want_cmd & self.tracker.cmd_credit_ok),
                            self.npu_wr.wdata.valid.eq(self.want_data & self.tracker.dat_credit_ok),
                        ]

                dut = _Harness()
                self.assertEqual(dut.tracker.max_inflight, depth)
                self.assertEqual(dut.tracker.credit_depth, depth)
                self.assertEqual(dut.tracker.cmd_credit_depth, depth)
                self.assertEqual(dut.tracker.wdata_credit_depth, depth)
                self.assertEqual(dut.tracker.counter_width, 16)

                expected_cmds  = [0x100 + i for i in range(total_writes)]
                expected_wdata = [_pattern_word(depth, i, data_width) for i in range(total_writes)]
                got_cmds: list[int]  = []
                got_wdata: list[int] = []
                state = {
                    "sent_cmds": 0,
                    "sent_wdata": 0,
                    "max_cmd_inflight": 0,
                    "max_dat_inflight": 0,
                    "premature_drain": 0,
                    "final_output_stage_hold_checked": False,
                    "npu_cycles": 0,
                    "sys_cycles": 0,
                    "done": False,
                }

                def npu_tb():
                    cmd_idx = 0
                    dat_idx = 0
                    # Prime first write beat before entering clock loop.
                    yield dut.want_cmd.eq(1)
                    yield dut.npu_wr.cmd.addr.eq(expected_cmds[0])
                    yield dut.want_data.eq(1)
                    yield dut.npu_wr.wdata.data.eq(expected_wdata[0])
                    yield dut.npu_wr.wdata.we.eq(strb_mask)
                    yield

                    for cyc in range(1800):
                        state["npu_cycles"] = cyc + 1
                        cmd_inf = yield dut.tracker.cmd_inflight
                        dat_inf = yield dut.tracker.dat_inflight
                        drained = yield dut.tracker.drained_npu
                        ovf     = yield dut.tracker.overflow_err
                        udf     = yield dut.tracker.underflow_err
                        self.assertEqual(ovf, 0, f"Unexpected overflow_err at npu cyc={cyc}")
                        self.assertEqual(udf, 0, f"Unexpected underflow_err at npu cyc={cyc}")
                        self.assertLessEqual(cmd_inf, depth)
                        self.assertLessEqual(dat_inf, depth)
                        state["max_cmd_inflight"] = max(state["max_cmd_inflight"], cmd_inf)
                        state["max_dat_inflight"] = max(state["max_dat_inflight"], dat_inf)

                        # Premature drain check: whenever any already-clocked beat has not yet
                        # been accepted on sys side, `drained_npu` MUST be 0!
                        if (state["sent_cmds"] > len(got_cmds)) or (state["sent_wdata"] > len(got_wdata)):
                            if drained:
                                state["premature_drain"] += 1

                        # Sample handshakes that WILL fire on this rising edge!
                        cmd_fire = bool((yield dut.npu_wr.cmd.valid) and (yield dut.npu_wr.cmd.ready))
                        dat_fire = bool((yield dut.npu_wr.wdata.valid) and (yield dut.npu_wr.wdata.ready))
                        if cmd_fire:
                            cmd_idx += 1
                            if cmd_idx < total_writes:
                                yield dut.want_cmd.eq(1)
                                yield dut.npu_wr.cmd.addr.eq(expected_cmds[cmd_idx])
                            else:
                                yield dut.want_cmd.eq(0)
                        if dat_fire:
                            dat_idx += 1
                            if dat_idx < total_writes:
                                yield dut.want_data.eq(1)
                                yield dut.npu_wr.wdata.data.eq(expected_wdata[dat_idx])
                                yield dut.npu_wr.wdata.we.eq(strb_mask)
                            else:
                                yield dut.want_data.eq(0)

                        yield
                        if cmd_fire:
                            state["sent_cmds"] = cmd_idx
                        if dat_fire:
                            state["sent_wdata"] = dat_idx

                        if (
                            cmd_idx == total_writes
                            and dat_idx == total_writes
                            and len(got_cmds) == total_writes
                            and len(got_wdata) == total_writes
                            and (yield dut.tracker.drained_npu)
                        ):
                            state["done"] = True
                            break

                    self.assertTrue(state["done"], f"Deadlock/timeout waiting for drain at depth={depth}")
                    self.assertEqual((yield dut.tracker.cmd_inflight), 0)
                    self.assertEqual((yield dut.tracker.dat_inflight), 0)
                    self.assertEqual((yield dut.tracker.cmd_credits_avail), depth)
                    self.assertEqual((yield dut.tracker.dat_credits_avail), depth)

                def sys_tb():
                    final_hold = 0
                    yield dut.sys_wr.cmd.ready.eq(1)
                    yield dut.sys_wr.wdata.ready.eq(1)
                    yield
                    for cyc in range(1800):
                        if state["done"]:
                            break
                        state["sys_cycles"] = cyc + 1

                        # Sample handshakes that WILL fire on this rising edge!
                        if (yield dut.sys_wr.cmd.valid) and (yield dut.sys_wr.cmd.ready):
                            self.assertEqual((yield dut.sys_wr.cmd.we), 1)
                            got_cmds.append((yield dut.sys_wr.cmd.addr))
                        if (yield dut.sys_wr.wdata.valid) and (yield dut.sys_wr.wdata.ready):
                            self.assertEqual((yield dut.sys_wr.wdata.we), strb_mask)
                            got_wdata.append((yield dut.sys_wr.wdata.data))

                        # Schedule next-cycle heavy asymmetric backpressure on cmd and wdata channels.
                        cmd_rdy = 1 if (cyc % 3 != 0) else 0
                        dat_rdy = 1 if (cyc % 4 in (1, 2)) else 0

                        # Explicitly stall the final wdata beat while it sits in AsyncFIFOBuffered's
                        # 1-cycle read-domain output stage (`sys_wr.wdata.valid == 1`) to verify
                        # `drained_npu` NEVER asserts prematurely!
                        if len(got_wdata) == total_writes - 1 and (yield dut.sys_wr.wdata.valid):
                            if final_hold < 8:
                                dat_rdy = 0
                                final_hold += 1
                                state["final_output_stage_hold_checked"] = True
                            else:
                                dat_rdy = 1

                        yield dut.sys_wr.cmd.ready.eq(cmd_rdy)
                        yield dut.sys_wr.wdata.ready.eq(dat_rdy)
                        yield

                run_simulation(
                    dut,
                    {"npu": npu_tb(), "sys": sys_tb()},
                    clocks={"npu": npu_period, "sys": sys_period},
                )
                self.assertEqual(got_cmds, expected_cmds)
                self.assertEqual(got_wdata, expected_wdata)
                self.assertEqual(state["premature_drain"], 0)
                self.assertTrue(state["final_output_stage_hold_checked"])
                self.assertLessEqual(state["npu_cycles"], 2000)
                self.assertLessEqual(state["sys_cycles"], 2000)

    def test_04_tracker_overflow_underflow_detection_and_arg_validation(self) -> None:
        p_npu = LiteDRAMNativePort("write", address_width=16, data_width=128, clock_domain="npu")
        p_sys = LiteDRAMNativePort("write", address_width=16, data_width=128, clock_domain="sys")

        with self.assertRaises(ValueError):
            _NativeWriteCDCDrainTracker(p_npu, p_sys, "npu", max_inflight=0)
        with self.assertRaises(ValueError):
            _NativeWriteCDCDrainTracker(p_npu, p_sys, "npu", max_inflight=True)
        with self.assertRaises(ValueError):
            _NativeWriteCDCDrainTracker(p_npu, p_sys, "npu", max_inflight=16, credit_depth=32)
        with self.assertRaises(ValueError):
            _NativeWriteCDCDrainTracker(p_npu, p_sys, "npu", max_inflight=16, counter_width=5)

        # (a) Overflow detection: push 17 beats into tracker configured for credit_depth=16 while sys stalls.
        class _OvfHarness(Module):
            def __init__(self):
                self.npu_wr = LiteDRAMNativePort("write", address_width=12, data_width=128, clock_domain="npu")
                self.sys_wr = LiteDRAMNativePort("write", address_width=12, data_width=128, clock_domain="sys")
                self.submodules.trk = _NativeWriteCDCDrainTracker(
                    self.npu_wr, self.sys_wr, "npu", credit_depth=16,
                )

        ovf_dut = _OvfHarness()
        def ovf_npu():
            yield ovf_dut.npu_wr.cmd.valid.eq(1)
            yield ovf_dut.npu_wr.cmd.we.eq(1)
            yield ovf_dut.npu_wr.cmd.ready.eq(1)
            yield ovf_dut.npu_wr.wdata.valid.eq(1)
            yield ovf_dut.npu_wr.wdata.ready.eq(1)
            yield  # Setup cycle so valid/ready=1 are active at the next 16 rising edges.
            for _ in range(16):
                yield
            self.assertEqual((yield ovf_dut.trk.cmd_inflight), 16)
            self.assertEqual((yield ovf_dut.trk.cmd_credit_ok), 0)
            self.assertEqual((yield ovf_dut.trk.overflow_err), 0)
            # 17th write exceeds credit_depth=16 -> latches overflow!
            yield
            yield ovf_dut.npu_wr.cmd.valid.eq(0)
            yield ovf_dut.npu_wr.wdata.valid.eq(0)
            yield
            self.assertEqual((yield ovf_dut.trk.cmd_overflow), 1)
            self.assertEqual((yield ovf_dut.trk.dat_overflow), 1)
            self.assertEqual((yield ovf_dut.trk.overflow_err), 1)
            self.assertEqual((yield ovf_dut.trk.underflow_err), 0)

        def ovf_sys():
            for _ in range(25):
                yield

        run_simulation(ovf_dut, {"npu": ovf_npu(), "sys": ovf_sys()}, clocks={"npu": 10, "sys": 10})

        # (b) Underflow detection: spurious sys handshake without matching npu write.
        udf_dut = _OvfHarness()
        def udf_npu():
            for _ in range(12):
                yield
            self.assertEqual((yield udf_dut.trk.cmd_underflow), 1)
            self.assertEqual((yield udf_dut.trk.dat_underflow), 1)
            self.assertEqual((yield udf_dut.trk.underflow_err), 1)
            self.assertEqual((yield udf_dut.trk.overflow_err), 0)
            # Clear sticky error flag pulse.
            yield udf_dut.trk.clear_errors.eq(1)
            yield
            yield udf_dut.trk.clear_errors.eq(0)

        def udf_sys():
            yield udf_dut.sys_wr.cmd.valid.eq(1)
            yield udf_dut.sys_wr.cmd.we.eq(1)
            yield udf_dut.sys_wr.cmd.ready.eq(1)
            yield udf_dut.sys_wr.wdata.valid.eq(1)
            yield udf_dut.sys_wr.wdata.ready.eq(1)
            yield
            yield udf_dut.sys_wr.cmd.valid.eq(0)
            yield udf_dut.sys_wr.wdata.valid.eq(0)
            for _ in range(12):
                yield

        run_simulation(udf_dut, {"npu": udf_npu(), "sys": udf_sys()}, clocks={"npu": 10, "sys": 10})


# 3. AXI4 CDC Bridge Bounded Micro-Sims (256-bit & 128-bit, depth=32 & depth=64) -------------------

class TestAXICDCBridgeAndDrain(unittest.TestCase):
    """Bounded micro-sims for `LiteNPUAXIClockDomainCrossing` with `AsyncFIFOBuffered` BRAM FIFOs."""

    def test_05_axi_cdc_256b_and_128b_depth_32_64_asymmetric_clocks_and_backpressure(self) -> None:
        configs = [
            # (data_width, data_depth, master_period, slave_period)
            (256, 32, 5, 3),  # 200 MHz npu -> 333 MHz fabric
            (256, 64, 3, 7),  # faster master -> slower fabric
            (128, 32, 10, 7), # sys -> fast fabric
            (128, 64, 7, 10), # fast master -> sys
        ]
        for dw, depth, m_period, s_period in configs:
            with self.subTest(data_width=dw, depth=depth, m_period=m_period, s_period=s_period):
                bpb = dw // 8
                full_strb = (1 << bpb) - 1

                class _AXICDCHarness(Module):
                    def __init__(self):
                        self.m = AXIInterface(
                            data_width=dw, address_width=48, addressing="byte",
                            id_width=1, version="axi4", clock_domain="npu",
                        )
                        self.s = AXIInterface(
                            data_width=dw, address_width=48, addressing="byte",
                            id_width=1, version="axi4", clock_domain="sys",
                        )
                        self.submodules.cdc = LiteNPUAXIClockDomainCrossing(
                            self.m,
                            self.s,
                            cd_from        = "npu",
                            cd_to          = "sys",
                            role           = "core",
                            cmd_depth      = 16,
                            data_depth     = depth,
                            bram_fifo      = True,
                            data_ram_style = "block",
                        )

                dut = _AXICDCHarness()
                self.assertEqual(dut.cdc.w_depth, depth)
                self.assertEqual(dut.cdc.r_depth, depth)
                self.assertTrue(dut.cdc.data_buffered)
                self.assertEqual(dut.cdc.data_ram_style, "block")

                # Build 6 multi-beat write transactions (alternating AW-before-W and W-before-AW)
                # followed by 6 matching multi-beat read transactions.
                tx_specs = [
                    (0x0000_0001_0000_0000 + i * 0x1000, 3 + (i % 5), (i % 2 == 1))
                    for i in range(6)
                ]
                wr_expected_by_addr: dict[int, int] = {}
                tx_words: list[list[int]] = []
                for tx_i, (base_addr, nbeats, _w_first) in enumerate(tx_specs):
                    words = [_pattern_word(dw + depth + tx_i, b, dw) for b in range(nbeats)]
                    tx_words.append(words)
                    for b, w in enumerate(words):
                        wr_expected_by_addr[base_addr + b * bpb] = w

                slave_mem: dict[int, int] = {}
                status = {
                    "b_got": 0,
                    "r_beats": [],
                    "w_output_stage_checked": False,
                    "r_output_stage_checked": False,
                    "m_cycles": 0,
                    "s_cycles": 0,
                    "done": False,
                }
                total_r_beats = sum(nbeats for _, nbeats, _ in tx_specs)

                def master_tb():
                    # Prepare flat AW queue and W beat queue (including W-before-AW ordering!).
                    aw_queue = [(base, nbeats - 1, w_first) for base, nbeats, w_first in tx_specs]
                    w_queue: list[tuple[int, int, int, int]] = []
                    for tx_i, (base, nbeats, _wf) in enumerate(tx_specs):
                        for b in range(nbeats):
                            w_queue.append((tx_i, tx_words[tx_i][b], full_strb, 1 if b == nbeats - 1 else 0))

                    aw_idx = 0
                    w_idx  = 0
                    ar_idx = 0
                    b_hold = 0
                    r_hold = 0
                    phase  = "write"

                    for cyc in range(1800):
                        status["m_cycles"] = cyc + 1
                        self.assertEqual((yield dut.cdc.rd_drain_err), 0)
                        self.assertEqual((yield dut.cdc.wr_drain_err), 0)

                        # Drive AW & W during write phase (with alternating W-before-AW!).
                        if phase == "write":
                            allow_aw = aw_idx < len(aw_queue)
                            if allow_aw and aw_queue[aw_idx][2]:
                                # For W-before-AW transactions, wait until at least 1 W beat of this tx fired.
                                tx_w_start = sum(tx_specs[k][1] for k in range(aw_idx))
                                allow_aw = (w_idx > tx_w_start)

                            if allow_aw:
                                base, alen, _ = aw_queue[aw_idx]
                                yield dut.m.aw.valid.eq(1)
                                yield dut.m.aw.addr.eq(base)
                                yield dut.m.aw.len.eq(alen)
                                yield dut.m.aw.size.eq(log2_int(bpb))
                                yield dut.m.aw.burst.eq(1)
                                yield dut.m.aw.id.eq(0)
                            else:
                                yield dut.m.aw.valid.eq(0)

                            if w_idx < len(w_queue):
                                _, wdata, wstrb, wlast = w_queue[w_idx]
                                yield dut.m.w.valid.eq(1)
                                yield dut.m.w.data.eq(wdata)
                                yield dut.m.w.strb.eq(wstrb)
                                yield dut.m.w.last.eq(wlast)
                            else:
                                yield dut.m.w.valid.eq(0)

                            # Heavy BREADY backpressure + hold final B for 4 cycles to verify wr_drained == 0!
                            b_rdy = 1 if (cyc % 3 != 0) else 0
                            if status["b_got"] == len(tx_specs) - 1 and (yield dut.m.b.valid) and b_hold < 4:
                                b_rdy = 0
                                b_hold += 1
                                self.assertEqual((yield dut.cdc.wr_drained), 0)
                                self.assertEqual((yield dut.cdc.drained), 0)
                            yield dut.m.b.ready.eq(b_rdy)
                            yield dut.m.ar.valid.eq(0)
                            yield dut.m.r.ready.eq(0)
                        else:
                            yield dut.m.aw.valid.eq(0)
                            yield dut.m.w.valid.eq(0)
                            yield dut.m.b.ready.eq(1)

                            if ar_idx < len(tx_specs):
                                base, nbeats, _ = tx_specs[ar_idx]
                                yield dut.m.ar.valid.eq(1)
                                yield dut.m.ar.addr.eq(base)
                                yield dut.m.ar.len.eq(nbeats - 1)
                                yield dut.m.ar.size.eq(log2_int(bpb))
                                yield dut.m.ar.burst.eq(1)
                                yield dut.m.ar.id.eq(0)
                            else:
                                yield dut.m.ar.valid.eq(0)

                            # Heavy RREADY backpressure + explicitly hold final RLAST beat in
                            # AsyncFIFOBuffered's 1-cycle output register to verify rd_drained == 0!
                            r_rdy = 1 if (cyc % 4 in (1, 3)) else 0
                            if len(status["r_beats"]) == total_r_beats - 1 and (yield dut.m.r.valid):
                                if r_hold < 6:
                                    r_rdy = 0
                                    r_hold += 1
                                    status["r_output_stage_checked"] = True
                                    self.assertEqual((yield dut.cdc.rd_drained), 0)
                                    self.assertEqual((yield dut.cdc.drained), 0)
                                else:
                                    r_rdy = 1
                            yield dut.m.r.ready.eq(r_rdy)

                        yield

                        if phase == "write":
                            if (yield dut.m.aw.valid) and (yield dut.m.aw.ready):
                                aw_idx += 1
                            if (yield dut.m.w.valid) and (yield dut.m.w.ready):
                                w_idx += 1
                            if (yield dut.m.b.valid) and (yield dut.m.b.ready):
                                self.assertEqual((yield dut.m.b.resp), 0)
                                self.assertEqual((yield dut.m.b.id), 0)
                                status["b_got"] += 1
                            if aw_idx == len(tx_specs) and w_idx == len(w_queue) and status["b_got"] == len(tx_specs):
                                # Wait 1 cycle for registered drain flag update.
                                yield dut.m.aw.valid.eq(0)
                                yield dut.m.w.valid.eq(0)
                                yield
                                self.assertEqual((yield dut.cdc.wr_drained), 1)
                                self.assertEqual((yield dut.cdc.drained), 1)
                                phase = "read"
                        else:
                            if (yield dut.m.ar.valid) and (yield dut.m.ar.ready):
                                ar_idx += 1
                            if (yield dut.m.r.valid) and (yield dut.m.r.ready):
                                self.assertEqual((yield dut.m.r.resp), 0)
                                self.assertEqual((yield dut.m.r.id), 0)
                                status["r_beats"].append(((yield dut.m.r.data), (yield dut.m.r.last)))
                            if ar_idx == len(tx_specs) and len(status["r_beats"]) == total_r_beats:
                                yield dut.m.ar.valid.eq(0)
                                yield
                                self.assertEqual((yield dut.cdc.rd_drained), 1)
                                self.assertEqual((yield dut.cdc.drained), 1)
                                self.assertEqual((yield dut.cdc.rd_beats_inflight), 0)
                                self.assertEqual((yield dut.cdc.aw_tx_inflight), 0)
                                self.assertEqual((yield dut.cdc.w_last_inflight), 0)
                                status["done"] = True
                                break

                    self.assertTrue(status["done"], f"AXI CDC timeout/deadlock dw={dw} depth={depth}")

                def slave_tb():
                    aw_fifo: list[tuple[int, int, int]] = []
                    w_bursts: list[list[tuple[int, int]]] = []
                    cur_w_burst: list[tuple[int, int]] = []
                    b_pending: list[int] = []
                    r_pending: list[tuple[int, int, int]] = []
                    w_hold = 0

                    for cyc in range(1800):
                        if status["done"]:
                            break
                        status["s_cycles"] = cyc + 1

                        aw_rdy = 1 if (cyc % 3 != 1) else 0
                        w_rdy  = 1 if (cyc % 5 in (0, 2, 3)) else 0
                        ar_rdy = 1 if (cyc % 3 != 2) else 0

                        # Hold a WLAST beat inside w_cdc's AsyncFIFOBuffered 1-cycle output stage!
                        if (yield dut.s.w.valid) and (yield dut.s.w.last) and w_hold < 5:
                            w_rdy = 0
                            w_hold += 1
                            status["w_output_stage_checked"] = True

                        yield dut.s.aw.ready.eq(aw_rdy)
                        yield dut.s.w.ready.eq(w_rdy)
                        yield dut.s.ar.ready.eq(ar_rdy)

                        if b_pending:
                            yield dut.s.b.valid.eq(1)
                            yield dut.s.b.id.eq(b_pending[0])
                            yield dut.s.b.resp.eq(0)
                        else:
                            yield dut.s.b.valid.eq(0)

                        if r_pending:
                            rdata, rlast, rid = r_pending[0]
                            yield dut.s.r.valid.eq(1)
                            yield dut.s.r.data.eq(rdata)
                            yield dut.s.r.last.eq(rlast)
                            yield dut.s.r.id.eq(rid)
                            yield dut.s.r.resp.eq(0)
                        else:
                            yield dut.s.r.valid.eq(0)

                        yield

                        if (yield dut.s.aw.valid) and (yield dut.s.aw.ready):
                            aw_fifo.append(((yield dut.s.aw.addr), (yield dut.s.aw.len), (yield dut.s.aw.id)))
                        if (yield dut.s.w.valid) and (yield dut.s.w.ready):
                            cur_w_burst.append(((yield dut.s.w.data), (yield dut.s.w.strb)))
                            if (yield dut.s.w.last):
                                w_bursts.append(cur_w_burst)
                                cur_w_burst = []
                        while aw_fifo and w_bursts:
                            base_a, alen, aid = aw_fifo.pop(0)
                            beats = w_bursts.pop(0)
                            self.assertEqual(len(beats), alen + 1)
                            for b_i, (wdata, wstrb) in enumerate(beats):
                                self.assertEqual(wstrb, full_strb)
                                slave_mem[base_a + b_i * bpb] = wdata
                            b_pending.append(aid)

                        if (yield dut.s.b.valid) and (yield dut.s.b.ready):
                            b_pending.pop(0)

                        if (yield dut.s.ar.valid) and (yield dut.s.ar.ready):
                            ar_addr = (yield dut.s.ar.addr)
                            ar_len  = (yield dut.s.ar.len)
                            ar_id   = (yield dut.s.ar.id)
                            for b_i in range(ar_len + 1):
                                r_pending.append((slave_mem[ar_addr + b_i * bpb], 1 if b_i == ar_len else 0, ar_id))

                        if (yield dut.s.r.valid) and (yield dut.s.r.ready):
                            r_pending.pop(0)

                run_simulation(
                    dut,
                    {"npu": master_tb(), "sys": slave_tb()},
                    clocks={"npu": m_period, "sys": s_period},
                )
                self.assertEqual(slave_mem, wr_expected_by_addr)
                expected_r_flat = [
                    (tx_words[tx_i][b], 1 if b == len(tx_words[tx_i]) - 1 else 0)
                    for tx_i in range(len(tx_specs))
                    for b in range(len(tx_words[tx_i]))
                ]
                self.assertEqual(status["r_beats"], expected_r_flat)
                self.assertTrue(status["w_output_stage_checked"])
                self.assertTrue(status["r_output_stage_checked"])
                self.assertLessEqual(status["m_cycles"], 2000)
                self.assertLessEqual(status["s_cycles"], 2000)


# 4. Mandatory Elaborated Verilog Sync-Read BRAM Audit + `xvlog` Check -----------------------------

class TestElaboratedVerilogSyncReadAudit(unittest.TestCase):
    """Verify elaborated Verilog emits `(* ram_style = "block" *)` with 0 async combinational reads."""

    def test_06_axi_cdc_256b_elaborated_verilog_bram_sync_read_audit_and_xvlog(self) -> None:
        class _AXICDC256Top(Module):
            def __init__(self):
                self.clock_domains.cd_npu = ClockDomain("npu")
                self.clock_domains.cd_ui  = ClockDomain("ui")
                self.m = AXIInterface(
                    data_width=256, address_width=48, addressing="byte",
                    id_width=1, version="axi4", clock_domain="npu",
                )
                self.s = AXIInterface(
                    data_width=256, address_width=48, addressing="byte",
                    id_width=1, version="axi4", clock_domain="ui",
                )
                self.submodules.core_axi_cdc = LiteNPUAXIClockDomainCrossing(
                    self.m,
                    self.s,
                    cd_from        = "npu",
                    cd_to          = "ui",
                    role           = "core",
                    cmd_depth      = 16,
                    data_depth     = 64,
                    bram_fifo      = True,
                    data_ram_style = "auto",
                )

        # (a) Migen Verilog conversion audit (mandatory contract check).
        top_migen = _AXICDC256Top()
        migen_ios = {
            top_migen.cd_npu.clk, top_migen.cd_npu.rst,
            top_migen.cd_ui.clk, top_migen.cd_ui.rst,
            top_migen.m.aw.valid, top_migen.m.aw.ready, top_migen.m.aw.addr,
            top_migen.m.w.valid, top_migen.m.w.ready, top_migen.m.w.data, top_migen.m.w.strb, top_migen.m.w.last,
            top_migen.m.b.valid, top_migen.m.b.ready, top_migen.m.b.resp,
            top_migen.m.ar.valid, top_migen.m.ar.ready, top_migen.m.ar.addr,
            top_migen.m.r.valid, top_migen.m.r.ready, top_migen.m.r.data, top_migen.m.r.resp, top_migen.m.r.last,
            top_migen.s.aw.valid, top_migen.s.aw.ready, top_migen.s.aw.addr,
            top_migen.s.w.valid, top_migen.s.w.ready, top_migen.s.w.data, top_migen.s.w.strb, top_migen.s.w.last,
            top_migen.s.b.valid, top_migen.s.b.ready, top_migen.s.b.resp,
            top_migen.s.ar.valid, top_migen.s.ar.ready, top_migen.s.ar.addr,
            top_migen.s.r.valid, top_migen.s.r.ready, top_migen.s.r.data, top_migen.s.r.resp, top_migen.s.r.last,
            top_migen.core_axi_cdc.drained,
        }
        v_migen = str(migen_verilog.convert(top_migen, ios=migen_ios, name="axi_cdc_256b_bram"))
        migen_arrays = _audit_verilog_bram_sync_reads(v_migen)
        self.assertEqual(len(migen_arrays), 2, f"Expected W and R 256-bit BRAM arrays, got {migen_arrays}")
        for arr in migen_arrays:
            self.assertGreaterEqual(int(arr["width"]), 256)
            self.assertEqual(int(arr["depth"]), 64)

        # Syntax-check emitted Migen Verilog with xvlog if available via PATH / env.sh.
        _run_xvlog_if_available(v_migen, "axi_cdc_256b_bram")

        # (b) LiteX Verilog conversion audit (actual Vivado synthesis emitter).
        litex_verilog = importlib.import_module("litex.gen.fhdl.verilog")
        top_litex = _AXICDC256Top()
        litex_ios = {
            top_litex.cd_npu.clk, top_litex.cd_npu.rst,
            top_litex.cd_ui.clk, top_litex.cd_ui.rst,
            top_litex.m.aw.valid, top_litex.m.aw.ready, top_litex.m.aw.addr,
            top_litex.m.w.valid, top_litex.m.w.ready, top_litex.m.w.data, top_litex.m.w.strb, top_litex.m.w.last,
            top_litex.m.b.valid, top_litex.m.b.ready, top_litex.m.b.resp,
            top_litex.m.ar.valid, top_litex.m.ar.ready, top_litex.m.ar.addr,
            top_litex.m.r.valid, top_litex.m.r.ready, top_litex.m.r.data, top_litex.m.r.resp, top_litex.m.r.last,
            top_litex.s.aw.valid, top_litex.s.aw.ready, top_litex.s.aw.addr,
            top_litex.s.w.valid, top_litex.s.w.ready, top_litex.s.w.data, top_litex.s.w.strb, top_litex.s.w.last,
            top_litex.s.b.valid, top_litex.s.b.ready, top_litex.s.b.resp,
            top_litex.s.ar.valid, top_litex.s.ar.ready, top_litex.s.ar.addr,
            top_litex.s.r.valid, top_litex.s.r.ready, top_litex.s.r.data, top_litex.s.r.resp, top_litex.s.r.last,
            top_litex.core_axi_cdc.drained,
        }
        v_litex = str(litex_verilog.convert(top_litex, ios=litex_ios, name="axi_cdc_256b_litex"))
        litex_arrays = _audit_verilog_bram_sync_reads(v_litex)
        self.assertEqual(len(litex_arrays), 2)
        for arr in litex_arrays:
            self.assertGreaterEqual(int(arr["width"]), 256)
            self.assertEqual(int(arr["depth"]), 64)
        _run_xvlog_if_available(v_litex, "axi_cdc_256b_litex")

        # (c) Single-clock 256-bit SyncFIFOBuffered BRAM Verilog audit + 256-bit NativePort CDC audit.
        sync_mod = make_sync_bram_fifo([("data", 256)], depth=32, ram_style="block", buffered=True)
        v_sync = str(migen_verilog.convert(sync_mod, name="sync_fifo_256b_bram"))
        sync_arrays = _audit_verilog_bram_sync_reads(v_sync)
        self.assertEqual(len(sync_arrays), 1)
        self.assertGreaterEqual(int(sync_arrays[0]["width"]), 256)
        self.assertEqual(int(sync_arrays[0]["depth"]), 32)
        _run_xvlog_if_available(v_sync, "sync_fifo_256b_bram")

        native_cdc_cls = _get_native_port_cdc_cls()
        class _NativeCDC256Top(Module):
            def __init__(self):
                self.npu_rd = LiteDRAMNativePort("read",  address_width=24, data_width=256, clock_domain="npu")
                self.sys_rd = LiteDRAMNativePort("read",  address_width=24, data_width=256, clock_domain="sys")
                self.npu_wr = LiteDRAMNativePort("write", address_width=24, data_width=256, clock_domain="npu")
                self.sys_wr = LiteDRAMNativePort("write", address_width=24, data_width=256, clock_domain="sys")
                self.submodules.rd_cdc = native_cdc_cls(
                    self.npu_rd, self.sys_rd, cmd_depth=32, wdata_depth=64, rdata_depth=64,
                    data_buffered=True, data_ram_style="block",
                )
                self.submodules.wr_cdc = native_cdc_cls(
                    self.npu_wr, self.sys_wr, cmd_depth=32, wdata_depth=64, rdata_depth=64,
                    data_buffered=True, data_ram_style="block",
                )

        v_native = str(migen_verilog.convert(_NativeCDC256Top(), name="native_cdc_256b_bram"))
        native_arrays = _audit_verilog_bram_sync_reads(v_native)
        self.assertEqual(len(native_arrays), 2)
        for arr in native_arrays:
            self.assertGreaterEqual(int(arr["width"]), 256)
            self.assertEqual(int(arr["depth"]), 64)
        _run_xvlog_if_available(v_native, "native_cdc_256b_bram")

        # (d) Negative audit self-test: synthetic async-read array with ram_style="block" MUST fail!
        bad_verilog = (
            'module bad_async;\n'
            '(* ram_style = "block" *) reg [255:0] storage[0:31];\n'
            'always @(posedge clk) begin\n'
            '    if (we) storage[wadr] <= wdat;\n'
            'end\n'
            'assign rdat = storage[radr];\n'
            'endmodule\n'
        )
        with self.assertRaisesRegex(AssertionError, r"Async combinational assign read"):
            _audit_verilog_bram_sync_reads(bad_verilog)


# 5. `add_litenpu()` Passthrough, Role Profiles & Generic-Layer Purity Contracts -------------------

class TestAddLiteNPUPassthroughAndBackwardCompat(unittest.TestCase):
    """Verify `add_litenpu()` RW-1.2b parameterization, passthroughs, and backward compatibility."""

    def test_07_add_litenpu_explicit_axi_cdc_native_cdc_and_scratchpad_passthrough(self) -> None:
        # (a) Explicit CPU / core / PCIe AXI CDC profile resolution.
        resolved = resolve_axi_cdc_depths(
            cmd_depth       = 16,
            data_depth      = 32,
            cpu_cmd_depth   = 16,
            cpu_data_depth  = 16,
            core_cmd_depth  = 32,
            core_data_depth = 64,
            pcie_cmd_depth  = 16,
            pcie_data_depth = 64,
            bram_fifo       = True,
            ram_style       = "auto",
        )
        self.assertEqual(set(resolved.keys()), set(AXI_CDC_ROLE_DEFAULTS.keys()))
        self.assertEqual(resolved["cpu"]["data_depth"], 16)
        self.assertEqual(resolved["core"]["cmd_depth"], 32)
        self.assertEqual(resolved["core"]["data_depth"], 64)
        self.assertEqual(resolved["pcie"]["data_depth"], 64)
        self.assertTrue(resolved["core"]["bram_fifo"])

        # (b) AXI mode with explicit `axi_cdc_clock_domain`, `dma_fifo_depth`, and scratchpad args.
        plat = GenericPlatform("sim", [], [])
        soc_axi = SoCMini(plat, clk_freq=int(100e6), bus_data_width=32, csr_data_width=32)
        soc_axi.cd_sys = ClockDomain("sys")
        soc_axi.clock_domains.cd_npu = ClockDomain("npu")
        soc_axi.clock_domains.cd_ui  = ClockDomain("ui")

        fabric_axi = AXIInterface(
            data_width=256, address_width=48, addressing="byte",
            id_width=1, version="axi4", clock_domain="ui",
        )
        core_axi = add_litenpu(
            soc_axi,
            mode                  = "axi",
            m_axi                 = fabric_axi,
            features              = HWFeature.CNN,
            tile_m=32, tile_n=32, tile_k=32, simd_k=16, lanes_n=16,
            dma_fifo_depth        = 128,
            onchip_arena_kb       = 16,
            scratchpad_fifo_depth = 32,
            scratchpad_ram_style  = "ultra",
            clock_domain          = "npu",
            npu_clk_freq          = 200_000_000,
            axi_cdc_clock_domain  = "ui",
            axi_cdc_role          = "core",
            axi_cdc_core_cmd_depth  = 32,
            axi_cdc_core_data_depth = 64,
            axi_cdc_bram_fifo       = True,
            axi_cdc_ram_style       = "auto",
        )
        soc_axi.finalize()

        self.assertTrue(hasattr(soc_axi, "litenpu_axi_cdc"))
        axi_cdc = soc_axi.litenpu_axi_cdc
        self.assertIsInstance(axi_cdc, LiteNPUAXIClockDomainCrossing)
        self.assertEqual(axi_cdc.aw_depth, 32)
        self.assertEqual(axi_cdc.ar_depth, 32)
        self.assertEqual(axi_cdc.w_depth, 64)
        self.assertEqual(axi_cdc.r_depth, 64)
        self.assertTrue(axi_cdc.data_buffered)
        self.assertEqual(axi_cdc.data_ram_style, "block")
        self.assertIs(core_axi.m_axi_fabric, fabric_axi)
        self.assertEqual(core_axi.dma_fifo_depth, 128)
        self.assertEqual(core_axi.scratchpad_fifo_depth, 32)
        self.assertEqual(core_axi.scratchpad_ram_style, "ultra")
        self.assertIn(("ram_style", "ultra"), getattr(core_axi.dma.scratchpad.mem, "attr", set()))
        self.assertEqual(core_axi.axi_cdc_config["core"]["data_depth"], 64)

        # (c) Verify automatic forwarding of `scratchpad_fifo_depth` / `scratchpad_ram_style`
        #     whenever `TensorDMA.__init__` accepts them (RW-1.2a interop contract).
        captured_kwargs: dict[str, object] = {}
        real_tensor_dma = soc_integration.TensorDMA

        class _ForwardProbeTensorDMA(real_tensor_dma):
            def __init__(
                self,
                *args,
                scratchpad_fifo_depth=None,
                scratchpad_ram_style=None,
                **kwargs,
            ):
                captured_kwargs["fifo_depth"] = kwargs.get("fifo_depth")
                captured_kwargs["scratchpad_fifo_depth"] = scratchpad_fifo_depth
                captured_kwargs["scratchpad_ram_style"] = scratchpad_ram_style
                super().__init__(*args, **kwargs)

        with mock.patch.object(soc_integration, "TensorDMA", _ForwardProbeTensorDMA):
            soc_fwd = SoCMini(GenericPlatform("sim", [], []), clk_freq=int(100e6), bus_data_width=32, csr_data_width=32)
            soc_fwd.cd_sys = ClockDomain("sys")
            add_litenpu(
                soc_fwd,
                mode                  = "axi",
                dma_bus_width         = 256,
                tile_m=32, tile_n=32, tile_k=32, simd_k=16, lanes_n=16,
                dma_fifo_depth        = 128,
                onchip_arena_kb       = 16,
                scratchpad_fifo_depth = 32,
                scratchpad_ram_style  = "ultra",
            )
        self.assertEqual(captured_kwargs["fifo_depth"], 128)
        self.assertEqual(captured_kwargs["scratchpad_fifo_depth"], 32)
        self.assertEqual(captured_kwargs["scratchpad_ram_style"], "ultra")

        # (d) Native mode with parameterized CDC depths, BRAM FIFO, and drain tracker credits.
        class _MockCrossbar:
            def get_port(self, mode="read", data_width=256, clock_domain="sys"):
                return LiteDRAMNativePort(
                    mode=mode, address_width=24, data_width=data_width, clock_domain=clock_domain,
                )

        class _MockSDRAM:
            def __init__(self):
                self.crossbar = _MockCrossbar()

        soc_nat = SoCMini(GenericPlatform("sim", [], []), clk_freq=int(100e6), bus_data_width=32, csr_data_width=32)
        soc_nat.cd_sys = ClockDomain("sys")
        soc_nat.clock_domains.cd_npu = ClockDomain("npu")
        soc_nat.sdram = _MockSDRAM()

        core_nat = add_litenpu(
            soc_nat,
            mode                   = "native",
            features               = HWFeature.CNN,
            tile_m=32, tile_n=32, tile_k=32, simd_k=16, lanes_n=16,
            clock_domain           = "npu",
            npu_clk_freq           = 150_000_000,
            native_cdc_cmd_depth   = 32,
            native_cdc_wdata_depth = 64,
            native_cdc_rdata_depth = 64,
            native_cdc_bram_fifo   = True,
            wr_cdc_max_inflight    = 64,
        )
        soc_nat.finalize()

        self.assertIsInstance(soc_nat.litenpu_rd_cdc, LiteDRAMNativePortCDC)
        self.assertIsInstance(soc_nat.litenpu_wr_cdc, LiteDRAMNativePortCDC)
        self.assertEqual(soc_nat.litenpu_wr_cdc.cmd_depth, 32)
        self.assertEqual(soc_nat.litenpu_wr_cdc.wdata_depth, 64)
        self.assertEqual(soc_nat.litenpu_rd_cdc.rdata_depth, 64)
        self.assertTrue(soc_nat.litenpu_wr_cdc.data_buffered)
        self.assertEqual(soc_nat.litenpu_wr_cdc.data_ram_style, "block")
        self.assertEqual(core_nat.wr_cdc_drain.max_inflight, 64)
        self.assertEqual(core_nat.wr_cdc_drain.counter_width, 16)

        # (e) Negative argument validation.
        def _new_soc():
            s = SoCMini(GenericPlatform("sim", [], []), clk_freq=int(100e6), bus_data_width=32, csr_data_width=32)
            s.cd_sys = ClockDomain("sys")
            return s

        with self.assertRaises(ValueError):
            add_litenpu(_new_soc(), mode="axi", axi_cdc_core_data_depth=24)  # non-pow2
        with self.assertRaises(ValueError):
            add_litenpu(_new_soc(), mode="axi", fifo_depth=64, dma_fifo_depth=128)  # conflicting
        with self.assertRaises(ValueError):
            add_litenpu(_new_soc(), mode="wishbone", axi_cdc_clock_domain="ui")
        with self.assertRaises(ValueError):
            add_litenpu(_new_soc(), mode="axi", scratchpad_ram_style="invalid")
        with self.assertRaises(ValueError):
            add_litenpu(_new_soc(), mode="axi", native_cdc_bram_fifo=False, native_cdc_ram_style="block")

    def test_08_generic_layer_purity_of_soc_integration(self) -> None:
        """`soc/integration.py` must remain pure generic with zero board/MIG/HBM/AXI3 strings."""
        src = (_REPO_ROOT / "soc" / "integration.py").read_text(encoding="utf-8")
        forbidden = re.compile(
            r"\b(?:xc7k\w*|xcku\w*|hyvision|i9plus|zynq|mig|hbm|axi3)\b",
            re.IGNORECASE,
        )
        matches = forbidden.findall(src)
        self.assertEqual(matches, [], f"Forbidden board/vendor/protocol tokens in soc/integration.py: {matches}")


if __name__ == "__main__":
    unittest.main()
