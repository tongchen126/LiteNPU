#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# RK-XCKU5P Vivado MIG DDR4 board helper (shared by the MIG PCIe target).
#
# Board facts (XCKU5P-FFVB676-2-I, 2x MT40A512M16LY-075 32-bit DDR4, 200 MHz differential
# oscillator on T24/U24, MIG `c0_ddr4_*` logical pin order) live only here and in
# `_rk_xcku5p_ddr4_mig.tcl`. This module provides:
#   - `add_rk_xcku5p_mig_pins(platform)`: MIG-named `c0_ddr4` platform extension (idempotent).
#   - `add_rk_xcku5p_mig_ip_tcl(platform)`: deterministic MIG IP generation Tcl.
#   - `MIGCRG`: board 200 MHz -> `USPMMCM` (`cd_sys`, optional async `cd_npu`) plus an
#     independent MIG reset; no MIG-output clock feeds back into the LiteX MMCM.
#   - `RKXCKU5PMIG`: MIG instance, UI clock/reset, AXI slave interface and checked 48->31-bit
#     multi-outstanding address adapter (`MIGAXIAdapter`).
#   - `MIGFairAXIInterconnect`: target-local burst-quantum fair wrapper around LiteX
#     `AXIInterconnectShared` preventing drain-all multi-master starvation.
#   - `MIGMemStatus`: synchronized readiness CSR (`ready`, top-level `mem_status`).
#   - `CPUAXIMemoryBridge`: readiness-gated Wishbone -> 32-bit AXI -> 256-bit AXI main-memory path.
#

import importlib.util
import inspect
import os
import sys

_LITENPU_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu", os.path.join(_LITENPU_ROOT, "__init__.py"), submodule_search_locations=[_LITENPU_ROOT]
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["litenpu"] = _mod
    _spec.loader.exec_module(_mod)

from migen import *
from migen.genlib.cdc import MultiReg

from litex.build.generic_platform import *
from litex.gen import LiteXModule
from litex.soc.cores.clock import USPMMCM
from litex.soc.interconnect import wishbone as wishbone_bus
from litex.soc.interconnect.axi import (
    AXIInterface,
    AXIInterconnectShared,
    AXIUpConverter,
    RESP_DECERR,
    Wishbone2AXI,
)
from litex.soc.interconnect.csr import CSRStatus

from litenpu.targets._cdc_xdc import _install_npu_cdc_xdc

# Constants ----------------------------------------------------------------------------------------

RK_XCKU5P_MIG_IP_MODULE = "rk_xcku5p_ddr4"
RK_XCKU5P_MIG_PINS_ATTR = "_rk_xcku5p_mig_pins_added"
RK_XCKU5P_MIG_TCL_ATTR  = "_rk_xcku5p_mig_ip_tcl_added"

# 32-bit DDR4-2666 (TimePeriod=750 ps) PHY clock ratio 4:1 -> UI clock 333.25 MHz.
RK_XCKU5P_MIG_UI_CLK_FREQ = 333.25e6

# CPU main-memory window (`main_ram` at 0x4000_0000, 1 GiB; VexRiscv IO starts at 0x8000_0000).
RK_XCKU5P_MAIN_RAM_BASE   = 0x4000_0000
RK_XCKU5P_MAIN_RAM_SIZE   = 0x4000_0000

# RW-1.1 MIGAXIAdapter multi-outstanding & burst-quantum fairness defaults/limits (ADR-0025A).
RK_XCKU5P_MIG_DEFAULT_MAX_OUTSTANDING_READS  = 4
RK_XCKU5P_MIG_DEFAULT_MAX_OUTSTANDING_WRITES = 4
RK_XCKU5P_MIG_MAX_OUTSTANDING_LIMIT          = 16
RK_XCKU5P_MIG_DEFAULT_BURST_QUANTUM          = 8
RK_XCKU5P_MIG_MAX_BURST_QUANTUM              = 16

# DDR4 MIG logical pin order (vendor `pcie_test.xdc` `ddr4_rtl_0_*` bit order, which differs from
# the LiteX-Boards `ddram` platform ordering). `adr[14..16]` are WE_B/CAS_B/RAS_B on this board.
RK_XCKU5P_MIG_IO = [
    ("c0_ddr4", 0,
        Subsignal("act_n", Pins("P24"), IOStandard("SSTL12_DCI"), Misc("SLEW=FAST")),
        Subsignal("adr", Pins(
                "Y22 Y25 W23 V26 R26 U26 R21 W25",
                "R20 Y26 R25 V23 AA24 W26 P23 AA25",
                "T25"), IOStandard("SSTL12_DCI"), Misc("SLEW=FAST")),
        Subsignal("ba", Pins("P21 P26"), IOStandard("SSTL12_DCI"), Misc("SLEW=FAST")),
        Subsignal("bg", Pins("R22"), IOStandard("SSTL12_DCI"), Misc("SLEW=FAST")),
        Subsignal("cke", Pins("P20"), IOStandard("SSTL12_DCI"), Misc("SLEW=FAST")),
        Subsignal("cs_n", Pins("P25"), IOStandard("SSTL12_DCI"), Misc("SLEW=FAST")),
        Subsignal("odt", Pins("R23"), IOStandard("SSTL12_DCI"), Misc("SLEW=FAST")),
        Subsignal("ck_t", Pins("V24"), IOStandard("DIFF_SSTL12_DCI"), Misc("SLEW=FAST")),
        Subsignal("ck_c", Pins("W24"), IOStandard("DIFF_SSTL12_DCI"), Misc("SLEW=FAST")),
        Subsignal("reset_n", Pins("P19"), IOStandard("LVCMOS12"), Drive(8)),
        Subsignal("dm_dbi_n", Pins("AE25 AE22 AD20 Y20"),
            IOStandard("POD12_DCI"), Misc("SLEW=FAST")),
        Subsignal("dq", Pins(
                "AB26 AB25 AF25 AF24 AD25 AD24 AC24 AB24",
                "AE23 AD23 AC23 AC22 AE21 AD21 AC21 AB21",
                "AD19 AC19 AF19 AF18 AF17 AE17 AE16 AD16",
                "AB19 AA19 AB20 AA20 AA17 Y17 AA18 Y18"),
            IOStandard("POD12_DCI"), Misc("SLEW=FAST")),
        Subsignal("dqs_t", Pins("AC26 AA22 AC18 AB17"),
            IOStandard("DIFF_POD12_DCI"), Misc("SLEW=FAST")),
        Subsignal("dqs_c", Pins("AD26 AB22 AD18 AC17"),
            IOStandard("DIFF_POD12_DCI"), Misc("SLEW=FAST")),
    ),
]

# Platform Extension / IP Tcl ----------------------------------------------------------------------

def add_rk_xcku5p_mig_pins(platform):
    """Add the MIG-named `c0_ddr4` platform extension (idempotent).

    `clk200` (T24/U24) is intentionally not redefined: `MIGCRG` reuses the upstream LiteX-Boards
    `clk200` resource so only one IBUFDS/top-level differential clock port exists.
    """
    if getattr(platform, RK_XCKU5P_MIG_PINS_ATTR, False):
        return
    available = getattr(getattr(platform, "constraint_manager", None), "available", [])
    if any(resource[0] == "c0_ddr4" for resource in available):
        setattr(platform, RK_XCKU5P_MIG_PINS_ATTR, True)
        return
    platform.add_extension(RK_XCKU5P_MIG_IO)
    setattr(platform, RK_XCKU5P_MIG_PINS_ATTR, True)

def _mig_tcl_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "_rk_xcku5p_ddr4_mig.tcl")

def get_rk_xcku5p_mig_ip_tcl_lines():
    """Return the local deterministic MIG IP Tcl lines."""
    with open(_mig_tcl_path(), "r", encoding="utf-8") as f:
        return f.read().splitlines()

def add_rk_xcku5p_mig_ip_tcl(platform):
    """Append the deterministic MIG IP Tcl to `platform.toolchain.pre_synthesis_commands`."""
    toolchain = getattr(platform, "toolchain", None)
    if toolchain is None or not hasattr(toolchain, "pre_synthesis_commands"):
        raise ValueError("RK-XCKU5P MIG IP Tcl requires a Vivado toolchain (pre_synthesis_commands).")
    if getattr(toolchain, RK_XCKU5P_MIG_TCL_ATTR, False):
        return
    # LiteX's Vivado `build_project()` runs `.format(build_name=...)` over every pre-synthesis
    # command string. Double the braces here so the final generated Tcl keeps valid Tcl lists.
    escaped = [line.replace("{", "{{").replace("}", "}}") for line in get_rk_xcku5p_mig_ip_tcl_lines()]
    toolchain.pre_synthesis_commands += escaped
    setattr(toolchain, RK_XCKU5P_MIG_TCL_ATTR, True)

# CRG ----------------------------------------------------------------------------------------------

class MIGCRG(LiteXModule):
    """RK-XCKU5P clock/reset generator for the MIG PCIe target.

    The LiteX `USPMMCM(speedgrade=-2)` is clocked directly from the board's 200 MHz differential
    oscillator (`clk200`), completely independent of MIG outputs. Its buffered 200 MHz clock
    (`mig_clk200_i`) feeds both the MIG IP `c0_sys_clk_i` (`System_Clock=No_Buffer`) and the
    LiteX MMCM from the single platform IBUFDS. `mig_sys_rst` is derived from the independent
    LiteX PLL lock / SoC soft reset, never from MIG clocks or resets.
    """
    def __init__(self, platform, sys_clk_freq=100e6, npu_clk_freq=125e6, with_cdc_xdc=True,
                 ui_clk_freq=RK_XCKU5P_MIG_UI_CLK_FREQ,
                 cdc_extra_clk_domains=None,
                 cdc_quiet_clock_groups=None):
        self.rst        = Signal()
        self.cd_sys     = ClockDomain()
        self.platform   = platform
        self.sys_clk_freq = float(sys_clk_freq)

        has_npu_cd = (
            npu_clk_freq is not None and
            float(npu_clk_freq) > 0.0 and
            int(round(float(npu_clk_freq))) != int(round(float(sys_clk_freq)))
        )
        self.has_npu_cd = has_npu_cd
        self.npu_clk_freq = float(npu_clk_freq) if has_npu_cd else None
        self.with_cdc_xdc = bool(with_cdc_xdc)
        self.ui_clk_freq = ui_clk_freq
        self.cdc_extra_clk_domains = cdc_extra_clk_domains
        self.cdc_quiet_clock_groups = cdc_quiet_clock_groups

        vivado_toolchain = hasattr(getattr(platform, "toolchain", None), "additional_xdc_commands")
        self.vivado_toolchain = bool(vivado_toolchain)
        self.cdc_xdc_installed = False
        if has_npu_cd:
            self.cd_npu     = ClockDomain()
            self.cd_npu_raw = ClockDomain()

        # # #

        clk200 = platform.request("clk200")
        if clk200 is None:
            raise ValueError("RK-XCKU5P platform has no `clk200` resource for MIGCRG.")

        self.pll = pll = USPMMCM(speedgrade=-2)
        self.comb += pll.reset.eq(self.rst)
        pll.register_clkin(clk200, 200e6)
        # Buffered 200 MHz output of the single platform IBUFDS (created by register_clkin).
        self.mig_clk200_i = pll.clkin

        pll.create_clkout(self.cd_sys, sys_clk_freq)
        platform.add_false_path_constraints(self.cd_sys.clk, pll.clkin)

        # Independent MIG system reset: LiteX PLL not locked at power-up or SoC soft reset.
        self.mig_sys_rst = Signal()
        self.comb += self.mig_sys_rst.eq(~pll.locked | self.rst)

        if has_npu_cd:
            pll.create_clkout(self.cd_npu_raw, float(npu_clk_freq), margin=1e-2)
            # Two-stage replicable fabric reset pipeline (`max_fanout = 32`) isolating
            # `AsyncResetSynchronizer` `FDPE` (`fo = 1`) with full placement travel across `cd_npu`.
            npu_rst_s1  = Signal(reset=1)
            npu_rst_buf = Signal(reset=1)
            npu_rst_buf.attr.add(("max_fanout", "32"))
            self.sync.npu_raw += [
                npu_rst_s1.eq(0),
                npu_rst_buf.eq(npu_rst_s1),
            ]
            self.comb += [
                self.cd_npu.clk.eq(self.cd_npu_raw.clk),
                self.cd_npu.rst.eq(npu_rst_buf),
            ]
            if with_cdc_xdc and vivado_toolchain:
                platform.add_false_path_constraints(self.cd_npu_raw.clk, pll.clkin)
            else:
                platform.add_false_path_constraints(self.cd_sys.clk, self.cd_npu_raw.clk)
                platform.add_false_path_constraints(self.cd_npu_raw.clk, pll.clkin)

        # CDC XDC hook: uses the extended multi-domain `_cdc_xdc` API when available (legacy
        # `_install_npu_cdc_xdc(platform, sys, npu)` remains the fallback). The target can also
        # call the extended API itself with `crg.cd_sys`/`crg.cd_npu_raw`, `crg.sys_clk_freq`,
        # `crg.npu_clk_freq`, `mig.cd_ui` and `mig.ui_clk_freq`.
        if with_cdc_xdc and vivado_toolchain:
            cdc_params = inspect.signature(_install_npu_cdc_xdc).parameters
            extended_api = "ui_clk_freq" in cdc_params
            if extended_api:
                cdc_kwargs = dict(
                    ui_clk_freq            = ui_clk_freq,
                    extra_clk_domains      = cdc_extra_clk_domains,
                    quiet_clock_groups     = cdc_quiet_clock_groups,
                )
                npu_freq = float(npu_clk_freq) if has_npu_cd else 0.0
                if has_npu_cd or ui_clk_freq is not None or cdc_extra_clk_domains is not None:
                    _install_npu_cdc_xdc(platform, sys_clk_freq, npu_freq, **cdc_kwargs)
            elif has_npu_cd:
                _install_npu_cdc_xdc(platform, sys_clk_freq, float(npu_clk_freq))
            self.cdc_xdc_installed = bool(getattr(platform.toolchain, "_litenpu_npu_cdc_xdc_installed", False))

# MIG AXI Address Adapter & Burst-Quantum Fair Interconnect ----------------------------------------

def _validate_int_range(name, value, *, min_val, max_val=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    if value < min_val or (max_val is not None and value > max_val):
        bound = f"[{min_val}..{max_val}]" if max_val is not None else f">= {min_val}"
        raise ValueError(f"{name} ({value}) out of range; expected {bound}.")
    return int(value)


def _pack_fields(signals):
    return Cat(*signals)


def _unpack_fields(bus, widths):
    fields = []
    offset = 0
    for w in widths:
        fields.append(bus[offset:offset + w])
        offset += w
    if offset != len(bus):
        raise ValueError(f"Field width sum ({offset}) != bus width ({len(bus)}).")
    return fields


class _SmallRegQueue(LiteXModule):
    """Pure flip-flop synchronous FIFO for small tracking/metadata queues (1..16 entries).

    Uses explicit flip-flop slots (never `Memory(..., async_read=True)` and never
    `ram_style="block"`), guaranteeing zero Distributed LUTRAM array inference, zero
    async-read BRAM mismatches, 1-cycle push-to-head latency, and strictly registered
    `writable` / `readable` flags (zero combinational `we -> readable` or `re -> writable`).
    """
    def __init__(self, width, depth, clock_domain="sys"):
        self.width = _validate_int_range("width", width, min_val=1)
        self.depth = _validate_int_range("depth", depth, min_val=1)
        self.clock_domain = clock_domain

        self.we       = Signal()
        self.re       = Signal()
        self.din      = Signal(self.width)
        self.dout     = Signal(self.width)
        self.writable = Signal()
        self.readable = Signal()
        self.count    = Signal(max=self.depth + 1)

        do_push = Signal()
        do_pop  = Signal()
        self.comb += [
            self.writable.eq(self.count != self.depth),
            self.readable.eq(self.count != 0),
            do_push.eq(self.we & self.writable),
            do_pop.eq(self.re & self.readable),
        ]

        sync = getattr(self.sync, clock_domain)
        if self.depth == 1:
            slot = Signal(self.width)
            self.comb += self.dout.eq(slot)
            sync += [
                If(do_push,
                    slot.eq(self.din),
                ),
                If(do_push & ~do_pop,
                    self.count.eq(1),
                ).Elif(~do_push & do_pop,
                    self.count.eq(0),
                ),
            ]
        else:
            slots  = Array(Signal(self.width) for _ in range(self.depth))
            wr_ptr = Signal(max=self.depth)
            rd_ptr = Signal(max=self.depth)
            self.comb += self.dout.eq(slots[rd_ptr])
            sync += [
                If(do_push,
                    slots[wr_ptr].eq(self.din),
                    If(wr_ptr == (self.depth - 1),
                        wr_ptr.eq(0),
                    ).Else(
                        wr_ptr.eq(wr_ptr + 1),
                    ),
                ),
                If(do_pop,
                    If(rd_ptr == (self.depth - 1),
                        rd_ptr.eq(0),
                    ).Else(
                        rd_ptr.eq(rd_ptr + 1),
                    ),
                ),
                If(do_push & ~do_pop,
                    self.count.eq(self.count + 1),
                ).Elif(~do_push & do_pop,
                    self.count.eq(self.count - 1),
                ),
            ]


class MIGAXIAdapter(LiteXModule):
    """Checked 48-bit fabric AXI4 -> 31-bit MIG AXI4 multi-outstanding slave adapter (ADR-0025A).

    Supports up to `max_outstanding_reads` in-flight AR/R transactions and
    `max_outstanding_writes` in-flight AW/W/B transactions (default 4; configurable 1..16,
    preserving `1` as single-outstanding fallback and `4`/`8` for pipelined multi-outstanding)
    with `AxiIDWidth=1` and strictly in-order R and B completion (zero illegal same-ID beat
    interleaving).

    Addresses with any upper bit `[fabric_addr_width-1:mig_address_width]` set are never issued
    to `m_axi` and preserve frozen `RESP_DECERR` semantics strictly in-order relative to prior
    and subsequent in-flight in-range bursts:
      - Out-of-range reads emit exactly `ARLEN + 1` error R beats (`RRESP = error_resp`,
        `RDATA = 0`, `RLAST = 1` on final beat).
      - Out-of-range writes consume all W beats through `WLAST` and emit one B response
        (`BRESP = error_resp`).

    Asserting `abort` stops accepting new `AR`/`AW` requests while cleanly draining all
    already-committed in-flight reads and writes until `drained == 1` (`busy == 0`).
    All control handshake outputs avoid combinational `VALID <-> READY` loops.
    """
    def __init__(self, s_axi, m_axi,
                 error_resp             = RESP_DECERR,
                 clock_domain           = "sys",
                 max_outstanding_reads  = RK_XCKU5P_MIG_DEFAULT_MAX_OUTSTANDING_READS,
                 max_outstanding_writes = RK_XCKU5P_MIG_DEFAULT_MAX_OUTSTANDING_WRITES,
                 abort                  = None):
        mig_address_width = len(m_axi.aw.addr)
        fabric_address_width = len(s_axi.aw.addr)
        if fabric_address_width <= mig_address_width:
            raise ValueError("MIGAXIAdapter requires fabric address width > MIG address width.")
        if len(s_axi.aw.addr) != len(s_axi.ar.addr) or len(m_axi.aw.addr) != len(m_axi.ar.addr):
            raise ValueError("MIGAXIAdapter read/write address widths must match.")
        if len(s_axi.w.data) != len(m_axi.w.data) or len(s_axi.r.data) != len(m_axi.r.data):
            raise ValueError("MIGAXIAdapter data widths must match.")
        if len(s_axi.aw.id) != len(m_axi.aw.id) or len(s_axi.ar.id) != len(m_axi.ar.id):
            raise ValueError("MIGAXIAdapter ID widths must match.")
        if s_axi.version != "axi4" or m_axi.version != "axi4":
            raise ValueError("MIGAXIAdapter expects AXI4 interfaces.")

        max_rd = _validate_int_range(
            "max_outstanding_reads", max_outstanding_reads,
            min_val=1, max_val=RK_XCKU5P_MIG_MAX_OUTSTANDING_LIMIT,
        )
        max_wr = _validate_int_range(
            "max_outstanding_writes", max_outstanding_writes,
            min_val=1, max_val=RK_XCKU5P_MIG_MAX_OUTSTANDING_LIMIT,
        )

        self.s_axi = s_axi
        self.m_axi = m_axi
        self.error_resp = error_resp
        self.clock_domain = clock_domain
        self.mig_address_width = mig_address_width
        self.fabric_address_width = fabric_address_width
        self.max_outstanding_reads = max_rd
        self.max_outstanding_writes = max_wr

        # Abort / drain observability interface.
        self.abort       = Signal()
        self.rd_inflight = Signal(max=max_rd + 1)
        self.wr_inflight = Signal(max=max_wr + 1)
        self.busy        = Signal()
        self.drained     = Signal()
        if abort is not None:
            self.comb += self.abort.eq(abort)
        self.comb += [
            self.busy.eq((self.rd_inflight != 0) | (self.wr_inflight != 0)),
            self.drained.eq(~self.busy),
        ]

        # Unused sideband fields are explicitly tied off (MIG has no region/dest/user ports).
        self.comb += [
            s_axi.b.dest.eq(0),
            s_axi.b.user.eq(0),
            s_axi.r.dest.eq(0),
            s_axi.r.user.eq(0),
            m_axi.aw.region.eq(0),
            m_axi.aw.dest.eq(0),
            m_axi.aw.user.eq(0),
            m_axi.w.id.eq(0),
            m_axi.w.dest.eq(0),
            m_axi.w.user.eq(0),
            m_axi.b.dest.eq(0),
            m_axi.b.user.eq(0),
            m_axi.ar.region.eq(0),
            m_axi.ar.dest.eq(0),
            m_axi.ar.user.eq(0),
            m_axi.r.dest.eq(0),
            m_axi.r.user.eq(0),
        ]

        sync = getattr(self.sync, clock_domain)

        # ------------------------------------------------------------------
        # Read Channel (AR -> strict in-order R, depth = max_rd)
        # ------------------------------------------------------------------
        ar_len_w = len(s_axi.ar.len)
        ar_id_w  = len(s_axi.ar.id)

        ar_issue_widths = [
            mig_address_width,
            ar_len_w,
            len(s_axi.ar.size),
            len(s_axi.ar.burst),
            len(s_axi.ar.lock),
            len(s_axi.ar.cache),
            len(s_axi.ar.prot),
            len(s_axi.ar.qos),
            ar_id_w,
        ]
        r_order_widths = [1, ar_len_w, ar_id_w]

        self.submodules.r_order_q  = r_order_q  = _SmallRegQueue(sum(r_order_widths),  max_rd, clock_domain=clock_domain)
        self.submodules.ar_issue_q = ar_issue_q = _SmallRegQueue(sum(ar_issue_widths), max_rd, clock_domain=clock_domain)

        ar_is_oob = Signal()
        ar_accept = Signal()
        self.comb += [
            self.rd_inflight.eq(r_order_q.count),
            ar_is_oob.eq(s_axi.ar.addr[mig_address_width:] != 0),
            # Registered capacity check only: zero comb path from s_axi.ar.valid/addr or m_axi.ar.ready.
            s_axi.ar.ready.eq(~self.abort & r_order_q.writable),
            ar_accept.eq(s_axi.ar.valid & s_axi.ar.ready),
            r_order_q.we.eq(ar_accept),
            r_order_q.din.eq(_pack_fields([ar_is_oob, s_axi.ar.len, s_axi.ar.id])),
            ar_issue_q.we.eq(ar_accept & ~ar_is_oob),
            ar_issue_q.din.eq(_pack_fields([
                s_axi.ar.addr[:mig_address_width],
                s_axi.ar.len,
                s_axi.ar.size,
                s_axi.ar.burst,
                s_axi.ar.lock,
                s_axi.ar.cache,
                s_axi.ar.prot,
                s_axi.ar.qos,
                s_axi.ar.id,
            ])),
        ]

        (
            m_ar_addr, m_ar_len, m_ar_size, m_ar_burst,
            m_ar_lock, m_ar_cache, m_ar_prot, m_ar_qos, m_ar_id,
        ) = _unpack_fields(ar_issue_q.dout, ar_issue_widths)
        self.comb += [
            # Registered VALID output from ar_issue_q count register.
            m_axi.ar.valid.eq(ar_issue_q.readable),
            m_axi.ar.addr.eq(m_ar_addr),
            m_axi.ar.len.eq(m_ar_len),
            m_axi.ar.size.eq(m_ar_size),
            m_axi.ar.burst.eq(m_ar_burst),
            m_axi.ar.lock.eq(m_ar_lock),
            m_axi.ar.cache.eq(m_ar_cache),
            m_axi.ar.prot.eq(m_ar_prot),
            m_axi.ar.qos.eq(m_ar_qos),
            m_axi.ar.id.eq(m_ar_id),
            ar_issue_q.re.eq(m_axi.ar.valid & m_axi.ar.ready),
        ]

        r_head_oob, r_head_len, r_head_id = _unpack_fields(r_order_q.dout, r_order_widths)
        r_err_beat = Signal(ar_len_w)
        r_err_last = Signal()
        self.comb += r_err_last.eq(r_err_beat == r_head_len)

        # Strictly in-order R mux: OOB reads stall m_axi.r.ready until all ARLEN+1 DECERR beats complete.
        self.comb += [
            If(r_order_q.readable,
                If(r_head_oob,
                    s_axi.r.valid.eq(1),
                    s_axi.r.data.eq(0),
                    s_axi.r.resp.eq(error_resp),
                    s_axi.r.last.eq(r_err_last),
                    s_axi.r.id.eq(r_head_id),
                    m_axi.r.ready.eq(0),
                    r_order_q.re.eq(s_axi.r.ready & r_err_last),
                ).Else(
                    s_axi.r.valid.eq(m_axi.r.valid),
                    s_axi.r.data.eq(m_axi.r.data),
                    s_axi.r.resp.eq(m_axi.r.resp),
                    s_axi.r.last.eq(m_axi.r.last),
                    s_axi.r.id.eq(m_axi.r.id),
                    m_axi.r.ready.eq(s_axi.r.ready),
                    r_order_q.re.eq(m_axi.r.valid & s_axi.r.ready & m_axi.r.last),
                )
            ).Else(
                s_axi.r.valid.eq(0),
                m_axi.r.ready.eq(0),
                r_order_q.re.eq(0),
            )
        ]

        sync += [
            If(r_order_q.readable & r_head_oob & s_axi.r.ready,
                If(r_err_last,
                    r_err_beat.eq(0),
                ).Else(
                    r_err_beat.eq(r_err_beat + 1),
                )
            )
        ]

        # ------------------------------------------------------------------
        # Write Channel (AW -> W -> strict in-order B, depth = max_wr)
        # Conservation invariant: aw_q.count + w_q.count + b_q.count == wr_inflight <= max_wr.
        # ------------------------------------------------------------------
        aw_id_w = len(s_axi.aw.id)
        aw_q_widths = [
            1,
            mig_address_width,
            len(s_axi.aw.len),
            len(s_axi.aw.size),
            len(s_axi.aw.burst),
            len(s_axi.aw.lock),
            len(s_axi.aw.cache),
            len(s_axi.aw.prot),
            len(s_axi.aw.qos),
            aw_id_w,
        ]
        wb_meta_widths = [1, aw_id_w]

        self.submodules.aw_q = aw_q = _SmallRegQueue(sum(aw_q_widths),    max_wr, clock_domain=clock_domain)
        self.submodules.w_q  = w_q  = _SmallRegQueue(sum(wb_meta_widths), max_wr, clock_domain=clock_domain)
        self.submodules.b_q  = b_q  = _SmallRegQueue(sum(wb_meta_widths), max_wr, clock_domain=clock_domain)

        aw_is_oob = Signal()
        aw_accept = Signal()
        self.comb += [
            aw_is_oob.eq(s_axi.aw.addr[mig_address_width:] != 0),
            # Registered capacity check only: zero comb path from s_axi.aw.valid/addr or m_axi.aw.ready.
            s_axi.aw.ready.eq(~self.abort & (self.wr_inflight != max_wr)),
            aw_accept.eq(s_axi.aw.valid & s_axi.aw.ready),
            aw_q.we.eq(aw_accept),
            aw_q.din.eq(_pack_fields([
                aw_is_oob,
                s_axi.aw.addr[:mig_address_width],
                s_axi.aw.len,
                s_axi.aw.size,
                s_axi.aw.burst,
                s_axi.aw.lock,
                s_axi.aw.cache,
                s_axi.aw.prot,
                s_axi.aw.qos,
                s_axi.aw.id,
            ])),
        ]

        (
            aw_head_oob, m_aw_addr, m_aw_len, m_aw_size, m_aw_burst,
            m_aw_lock, m_aw_cache, m_aw_prot, m_aw_qos, aw_head_id,
        ) = _unpack_fields(aw_q.dout, aw_q_widths)

        aw_to_w = Signal()
        self.comb += [
            # Registered VALID output from aw_q count & registered head oob bit.
            m_axi.aw.valid.eq(aw_q.readable & ~aw_head_oob),
            m_axi.aw.addr.eq(m_aw_addr),
            m_axi.aw.len.eq(m_aw_len),
            m_axi.aw.size.eq(m_aw_size),
            m_axi.aw.burst.eq(m_aw_burst),
            m_axi.aw.lock.eq(m_aw_lock),
            m_axi.aw.cache.eq(m_aw_cache),
            m_axi.aw.prot.eq(m_aw_prot),
            m_axi.aw.qos.eq(m_aw_qos),
            m_axi.aw.id.eq(aw_head_id),
            aw_to_w.eq(aw_q.readable & Mux(aw_head_oob, 1, m_axi.aw.ready)),
            aw_q.re.eq(aw_to_w),
            w_q.we.eq(aw_to_w),
            w_q.din.eq(_pack_fields([aw_head_oob, aw_head_id])),
        ]

        w_head_oob, w_head_id = _unpack_fields(w_q.dout, wb_meta_widths)
        w_to_b = Signal()
        self.comb += [
            m_axi.w.data.eq(s_axi.w.data),
            m_axi.w.strb.eq(s_axi.w.strb),
            m_axi.w.last.eq(s_axi.w.last),
            m_axi.w.valid.eq(w_q.readable & ~w_head_oob & s_axi.w.valid),
            s_axi.w.ready.eq(w_q.readable & Mux(w_head_oob, 1, m_axi.w.ready)),
            w_to_b.eq(s_axi.w.valid & s_axi.w.ready & s_axi.w.last),
            w_q.re.eq(w_to_b),
            b_q.we.eq(w_to_b),
            b_q.din.eq(_pack_fields([w_head_oob, w_head_id])),
        ]

        b_head_oob, b_head_id = _unpack_fields(b_q.dout, wb_meta_widths)
        b_done = Signal()
        self.comb += [
            If(b_q.readable,
                If(b_head_oob,
                    s_axi.b.valid.eq(1),
                    s_axi.b.resp.eq(error_resp),
                    s_axi.b.id.eq(b_head_id),
                    m_axi.b.ready.eq(0),
                ).Else(
                    s_axi.b.valid.eq(m_axi.b.valid),
                    s_axi.b.resp.eq(m_axi.b.resp),
                    s_axi.b.id.eq(m_axi.b.id),
                    m_axi.b.ready.eq(s_axi.b.ready),
                )
            ).Else(
                s_axi.b.valid.eq(0),
                m_axi.b.ready.eq(0),
            ),
            b_done.eq(s_axi.b.valid & s_axi.b.ready),
            b_q.re.eq(b_done),
        ]

        sync += [
            If(aw_accept & ~b_done,
                self.wr_inflight.eq(self.wr_inflight + 1),
            ).Elif(~aw_accept & b_done,
                self.wr_inflight.eq(self.wr_inflight - 1),
            )
        ]


class MIGFairAXIInterconnect(LiteXModule):
    """Target-local burst-quantum fair wrapper around LiteX `AXIInterconnectShared` (ADR-0025A).

    Upstream LiteX `AXIInterconnectShared(..., interleave=False)` switches masters only when
    the active master drains completely (`rr_read.ce = ~(ar_valid | r_valid) & rd_lock.empty`,
    `rr_write.ce = ~(aw_valid | w_valid | b_valid) & wr_lock.empty`). With multi-outstanding
    reads/writes enabled on `MIGAXIAdapter`, a continuously pipelining master (`core0`) would
    otherwise hold the bus indefinitely and starve competing masters (`core1`, `vram_dma`,
    `cpu_mem_bridge`).

    This wrapper gates each master's `AR`/`AW` (and uncommitted `W`) without modifying upstream
    LiteX:
      - `burst_quantum` in `1..16` (default `8`): after `burst_quantum` consecutive AR/AW
        handshakes while another master is requesting, the granted master enters a yield phase
        (strictly after an accepted handshake so `VALID` stability is never violated), drains
        its already-committed in-flight bursts, and lets `AXIInterconnectShared` rotate fairly.
      - When no other master is requesting, zero yield bubbles are inserted.
      - `burst_quantum = 0`: disabled passthrough (raw `AXIInterconnectShared` for A/B testing).
    """
    def __init__(self, masters, slaves, *,
                 burst_quantum              = RK_XCKU5P_MIG_DEFAULT_BURST_QUANTUM,
                 register                   = False,
                 timeout_cycles             = 1_000_000,
                 clock_domain               = "ui",
                 max_outstanding_per_master = 32):
        if not masters:
            raise ValueError("MIGFairAXIInterconnect requires at least one master.")
        if not slaves:
            raise ValueError("MIGFairAXIInterconnect requires at least one slave.")
        self.burst_quantum = _validate_int_range(
            "burst_quantum", burst_quantum,
            min_val=0, max_val=RK_XCKU5P_MIG_MAX_BURST_QUANTUM,
        )
        max_inflight = _validate_int_range(
            "max_outstanding_per_master", max_outstanding_per_master,
            min_val=1, max_val=255,
        )
        self.clock_domain = clock_domain
        self.masters = list(masters)

        gated_masters = []
        for idx, m in enumerate(self.masters):
            gated = AXIInterface(
                data_width    = m.data_width,
                address_width = m.address_width,
                addressing    = m.addressing,
                id_width      = m.id_width,
                version       = m.version,
                clock_domain  = clock_domain,
                mode          = m.mode,
                name          = f"fair_m{idx}",
            )
            gated_masters.append(gated)
        self.gated_masters = gated_masters

        interconnect = AXIInterconnectShared(
            masters        = gated_masters,
            slaves         = slaves,
            register       = register,
            timeout_cycles = timeout_cycles,
            interleave     = False,
        )
        if clock_domain != "sys":
            interconnect = ClockDomainsRenamer(clock_domain)(interconnect)
        self.submodules.interconnect = interconnect

        read_pairs  = [(m_in, m_out) for m_in, m_out in zip(self.masters, gated_masters) if "r" in m_in.mode]
        write_pairs = [(m_in, m_out) for m_in, m_out in zip(self.masters, gated_masters) if "w" in m_in.mode]

        self.rd_ar_fire = [Signal(name=f"rd_ar_fire_{i}") for i in range(len(read_pairs))]
        self.wr_aw_fire = [Signal(name=f"wr_aw_fire_{i}") for i in range(len(write_pairs))]
        self.rd_yield   = [Signal(name=f"rd_yield_{i}")   for i in range(len(read_pairs))]
        self.wr_yield   = [Signal(name=f"wr_yield_{i}")   for i in range(len(write_pairs))]
        self.rd_grant   = interconnect.arbiter.rr_read.grant  if read_pairs  else None
        self.wr_grant   = interconnect.arbiter.rr_write.grant if write_pairs else None

        if self.burst_quantum == 0:
            for m_in, m_out in zip(self.masters, gated_masters):
                self.comb += m_in.connect(m_out)
            for ri, (m_in, _m_out) in enumerate(read_pairs):
                self.comb += self.rd_ar_fire[ri].eq(m_in.ar.valid & m_in.ar.ready)
            for wi, (m_in, _m_out) in enumerate(write_pairs):
                self.comb += self.wr_aw_fire[wi].eq(m_in.aw.valid & m_in.aw.ready)
            return

        sync = getattr(self.sync, clock_domain)
        quantum = self.burst_quantum

        # Per-master Read channel burst-quantum fairness throttler.
        for ri, (m_in, m_out) in enumerate(read_pairs):
            rd_yield     = self.rd_yield[ri]
            rd_burst_cnt = Signal(max=quantum + 1, name=f"rd_burst_cnt_{ri}")
            rd_inflight  = Signal(max=max_inflight + 1, name=f"rd_inflight_{ri}")
            other_rd_req = Signal(name=f"other_rd_req_{ri}")
            is_granted   = Signal(name=f"rd_is_granted_{ri}")
            rd_mask      = Signal(name=f"rd_mask_{ri}")
            ar_fire      = self.rd_ar_fire[ri]
            r_last_fire  = Signal(name=f"r_last_fire_{ri}")

            if len(read_pairs) > 1:
                others = [read_pairs[j][0].ar.valid for j in range(len(read_pairs)) if j != ri]
                self.comb += [
                    other_rd_req.eq(Cat(*others) != 0),
                    is_granted.eq(self.rd_grant == ri),
                ]
            else:
                self.comb += [
                    other_rd_req.eq(0),
                    is_granted.eq(1),
                ]

            # Both rd_yield and rr_read.grant are registered -> zero comb VALID<->READY path.
            self.comb += [
                rd_mask.eq(rd_yield & is_granted),
                m_in.ar.connect(m_out.ar, omit={"valid", "ready"}),
                m_out.ar.valid.eq(m_in.ar.valid & ~rd_mask),
                m_in.ar.ready.eq(m_out.ar.ready & ~rd_mask),
                m_out.r.connect(m_in.r),
                ar_fire.eq(m_out.ar.valid & m_out.ar.ready),
                r_last_fire.eq(m_out.r.valid & m_out.r.ready & m_out.r.last),
            ]

            sync += [
                If(ar_fire & ~r_last_fire,
                    rd_inflight.eq(rd_inflight + 1),
                ).Elif(~ar_fire & r_last_fire,
                    rd_inflight.eq(rd_inflight - 1),
                ),
                If(~is_granted,
                    rd_yield.eq(0),
                    rd_burst_cnt.eq(0),
                ).Elif(rd_yield,
                    If((rd_inflight == 0) & ~other_rd_req,
                        rd_yield.eq(0),
                        rd_burst_cnt.eq(0),
                    )
                ).Elif(ar_fire,
                    If(rd_burst_cnt >= (quantum - 1),
                        If(other_rd_req,
                            rd_yield.eq(1),
                            rd_burst_cnt.eq(0),
                        ).Else(
                            rd_burst_cnt.eq(quantum - 1),
                        )
                    ).Else(
                        rd_burst_cnt.eq(rd_burst_cnt + 1),
                    )
                ),
            ]

        # Per-master Write channel burst-quantum fairness throttler.
        for wi, (m_in, m_out) in enumerate(write_pairs):
            wr_yield     = self.wr_yield[wi]
            wr_burst_cnt = Signal(max=quantum + 1, name=f"wr_burst_cnt_{wi}")
            wr_inflight  = Signal(max=max_inflight + 1, name=f"wr_inflight_{wi}")
            wr_w_pending = Signal(max=max_inflight + 1, name=f"wr_w_pending_{wi}")
            other_wr_req = Signal(name=f"other_wr_req_{wi}")
            is_granted   = Signal(name=f"wr_is_granted_{wi}")
            wr_mask      = Signal(name=f"wr_mask_{wi}")
            w_allow      = Signal(name=f"wr_w_allow_{wi}")
            aw_fire      = self.wr_aw_fire[wi]
            w_last_fire  = Signal(name=f"w_last_fire_{wi}")
            b_fire       = Signal(name=f"b_fire_{wi}")

            if len(write_pairs) > 1:
                others = [write_pairs[j][0].aw.valid for j in range(len(write_pairs)) if j != wi]
                self.comb += [
                    other_wr_req.eq(Cat(*others) != 0),
                    is_granted.eq(self.wr_grant == wi),
                ]
            else:
                self.comb += [
                    other_wr_req.eq(0),
                    is_granted.eq(1),
                ]

            # Registered masks: AW stops on wr_mask; W drains only for accepted AWs (wr_w_pending > 0).
            self.comb += [
                wr_mask.eq(wr_yield & is_granted),
                w_allow.eq(wr_w_pending != 0),
                m_in.aw.connect(m_out.aw, omit={"valid", "ready"}),
                m_out.aw.valid.eq(m_in.aw.valid & ~wr_mask),
                m_in.aw.ready.eq(m_out.aw.ready & ~wr_mask),
                m_in.w.connect(m_out.w, omit={"valid", "ready"}),
                m_out.w.valid.eq(m_in.w.valid & w_allow),
                m_in.w.ready.eq(m_out.w.ready & w_allow),
                m_out.b.connect(m_in.b),
                aw_fire.eq(m_out.aw.valid & m_out.aw.ready),
                w_last_fire.eq(m_out.w.valid & m_out.w.ready & m_out.w.last),
                b_fire.eq(m_out.b.valid & m_out.b.ready),
            ]

            sync += [
                If(aw_fire & ~w_last_fire,
                    wr_w_pending.eq(wr_w_pending + 1),
                ).Elif(~aw_fire & w_last_fire,
                    wr_w_pending.eq(wr_w_pending - 1),
                ),
                If(aw_fire & ~b_fire,
                    wr_inflight.eq(wr_inflight + 1),
                ).Elif(~aw_fire & b_fire,
                    wr_inflight.eq(wr_inflight - 1),
                ),
                If(~is_granted,
                    wr_yield.eq(0),
                    wr_burst_cnt.eq(0),
                ).Elif(wr_yield,
                    If((wr_inflight == 0) & ~other_wr_req,
                        wr_yield.eq(0),
                        wr_burst_cnt.eq(0),
                    )
                ).Elif(aw_fire,
                    If(wr_burst_cnt >= (quantum - 1),
                        If(other_wr_req,
                            wr_yield.eq(1),
                            wr_burst_cnt.eq(0),
                        ).Else(
                            wr_burst_cnt.eq(quantum - 1),
                        )
                    ).Else(
                        wr_burst_cnt.eq(wr_burst_cnt + 1),
                    )
                ),
            ]

# MIG Wrapper --------------------------------------------------------------------------------------

class RKXCKU5PMIG(LiteXModule):
    """RK-XCKU5P Vivado DDR4 MIG IP wrapper.

    Exposes `axi` (256-bit, 48-bit address, ID 1, AXI4 in the `ui` clock domain; address bounds
    checked by `MIGAXIAdapter`) and `mig_axi` (raw 256-bit/31-bit MIG slave interface). The MIG
    `c0_ddr4_aresetn` is released synchronously after `ui_clk_sync_rst`; `sys_rst` must come from
    an independent reset (`MIGCRG.mig_sys_rst`). Target assigns `mem_status = mig.make_mem_status()`
    at SoC top level to obtain `CSR_MEM_STATUS_BASE` / `mem_status_ready_read()`.
    """
    UI_CLK_FREQ = RK_XCKU5P_MIG_UI_CLK_FREQ

    def __init__(self, platform, *, clk200_i, sys_rst,
                 fabric_address_width   = 48,
                 mig_address_width      = 31,
                 error_resp             = RESP_DECERR,
                 max_outstanding_reads  = RK_XCKU5P_MIG_DEFAULT_MAX_OUTSTANDING_READS,
                 max_outstanding_writes = RK_XCKU5P_MIG_DEFAULT_MAX_OUTSTANDING_WRITES,
                 with_pins              = True,
                 with_ip_tcl            = True):
        if mig_address_width != 31:
            raise ValueError("RKXCKU5PMIG expects the 31-bit MIG AXI address width.")
        if with_pins:
            add_rk_xcku5p_mig_pins(platform)
        if with_ip_tcl:
            add_rk_xcku5p_mig_ip_tcl(platform)

        self.platform = platform
        self.pads = pads = platform.request("c0_ddr4")
        if pads is None:
            raise ValueError("RKXCKU5PMIG requires the `c0_ddr4` platform extension.")

        self.clk200_i = clk200_i
        self.sys_rst  = sys_rst
        self.ui_clk_freq = self.UI_CLK_FREQ
        self.fabric_address_width = int(fabric_address_width)
        self.mig_address_width = int(mig_address_width)
        self.max_outstanding_reads = _validate_int_range(
            "max_outstanding_reads", max_outstanding_reads,
            min_val=1, max_val=RK_XCKU5P_MIG_MAX_OUTSTANDING_LIMIT,
        )
        self.max_outstanding_writes = _validate_int_range(
            "max_outstanding_writes", max_outstanding_writes,
            min_val=1, max_val=RK_XCKU5P_MIG_MAX_OUTSTANDING_LIMIT,
        )

        self.cd_ui = ClockDomain()
        self.axi = AXIInterface(
            data_width    = 256,
            address_width = fabric_address_width,
            id_width      = 1,
            version       = "axi4",
            clock_domain  = "ui",
        )
        mig_axi = AXIInterface(
            data_width    = 256,
            address_width = mig_address_width,
            id_width      = 1,
            version       = "axi4",
            clock_domain  = "ui",
        )
        self.mig_axi = mig_axi

        self.ui_clk            = Signal()
        self.ui_clk_sync_rst   = Signal()
        self.init_calib_complete = Signal()
        self.aresetn           = Signal()

        dbg_clk = Signal()
        dbg_bus = Signal(512)

        self.comb += [
            self.cd_ui.clk.eq(self.ui_clk),
            self.cd_ui.rst.eq(self.ui_clk_sync_rst),
        ]

        # Synchronized AXI reset release after MIG UI reset deasserts.
        areset_s1 = Signal(reset=0)
        areset_s2 = Signal(reset=0)
        self.comb += self.aresetn.eq(areset_s2)
        self.sync.ui += [
            areset_s1.eq(1),
            areset_s2.eq(areset_s1),
        ]

        self.ready_source = Signal()
        self.comb += self.ready_source.eq(
            self.init_calib_complete & ~self.ui_clk_sync_rst & self.aresetn
        )

        adapter = MIGAXIAdapter(
            self.axi,
            mig_axi,
            error_resp             = error_resp,
            clock_domain           = "ui",
            max_outstanding_reads  = self.max_outstanding_reads,
            max_outstanding_writes = self.max_outstanding_writes,
        )
        self.submodules.axi_adapter = adapter

        self.specials += Instance(RK_XCKU5P_MIG_IP_MODULE,
            # Clock / reset.
            i_sys_rst                        = sys_rst,
            i_c0_sys_clk_i                   = clk200_i,
            i_c0_ddr4_aresetn                = self.aresetn,
            o_c0_init_calib_complete         = self.init_calib_complete,
            o_c0_ddr4_ui_clk                 = self.ui_clk,
            o_c0_ddr4_ui_clk_sync_rst        = self.ui_clk_sync_rst,
            o_dbg_clk                        = dbg_clk,
            o_dbg_bus                        = dbg_bus,

            # DDR4 pads (MIG logical order).
            o_c0_ddr4_act_n                  = pads.act_n,
            o_c0_ddr4_adr                    = pads.adr,
            o_c0_ddr4_ba                     = pads.ba,
            o_c0_ddr4_bg                     = pads.bg,
            o_c0_ddr4_cke                    = pads.cke,
            o_c0_ddr4_odt                    = pads.odt,
            o_c0_ddr4_cs_n                   = pads.cs_n,
            o_c0_ddr4_ck_t                   = pads.ck_t,
            o_c0_ddr4_ck_c                   = pads.ck_c,
            o_c0_ddr4_reset_n                = pads.reset_n,
            io_c0_ddr4_dm_dbi_n              = pads.dm_dbi_n,
            io_c0_ddr4_dq                    = pads.dq,
            io_c0_ddr4_dqs_c                 = pads.dqs_c,
            io_c0_ddr4_dqs_t                 = pads.dqs_t,

            # AXI4 slave (MIG has no region ports).
            i_c0_ddr4_s_axi_awid             = mig_axi.aw.id,
            i_c0_ddr4_s_axi_awaddr           = mig_axi.aw.addr,
            i_c0_ddr4_s_axi_awlen            = mig_axi.aw.len,
            i_c0_ddr4_s_axi_awsize           = mig_axi.aw.size,
            i_c0_ddr4_s_axi_awburst          = mig_axi.aw.burst,
            i_c0_ddr4_s_axi_awlock           = mig_axi.aw.lock,
            i_c0_ddr4_s_axi_awcache          = mig_axi.aw.cache,
            i_c0_ddr4_s_axi_awprot           = mig_axi.aw.prot,
            i_c0_ddr4_s_axi_awqos            = mig_axi.aw.qos,
            i_c0_ddr4_s_axi_awvalid          = mig_axi.aw.valid,
            o_c0_ddr4_s_axi_awready          = mig_axi.aw.ready,
            i_c0_ddr4_s_axi_wdata            = mig_axi.w.data,
            i_c0_ddr4_s_axi_wstrb            = mig_axi.w.strb,
            i_c0_ddr4_s_axi_wlast            = mig_axi.w.last,
            i_c0_ddr4_s_axi_wvalid           = mig_axi.w.valid,
            o_c0_ddr4_s_axi_wready           = mig_axi.w.ready,
            i_c0_ddr4_s_axi_bready           = mig_axi.b.ready,
            o_c0_ddr4_s_axi_bid              = mig_axi.b.id,
            o_c0_ddr4_s_axi_bresp            = mig_axi.b.resp,
            o_c0_ddr4_s_axi_bvalid           = mig_axi.b.valid,
            i_c0_ddr4_s_axi_arid             = mig_axi.ar.id,
            i_c0_ddr4_s_axi_araddr           = mig_axi.ar.addr,
            i_c0_ddr4_s_axi_arlen            = mig_axi.ar.len,
            i_c0_ddr4_s_axi_arsize           = mig_axi.ar.size,
            i_c0_ddr4_s_axi_arburst          = mig_axi.ar.burst,
            i_c0_ddr4_s_axi_arlock           = mig_axi.ar.lock,
            i_c0_ddr4_s_axi_arcache          = mig_axi.ar.cache,
            i_c0_ddr4_s_axi_arprot           = mig_axi.ar.prot,
            i_c0_ddr4_s_axi_arqos            = mig_axi.ar.qos,
            i_c0_ddr4_s_axi_arvalid          = mig_axi.ar.valid,
            o_c0_ddr4_s_axi_arready          = mig_axi.ar.ready,
            i_c0_ddr4_s_axi_rready           = mig_axi.r.ready,
            o_c0_ddr4_s_axi_rid              = mig_axi.r.id,
            o_c0_ddr4_s_axi_rdata            = mig_axi.r.data,
            o_c0_ddr4_s_axi_rresp            = mig_axi.r.resp,
            o_c0_ddr4_s_axi_rlast            = mig_axi.r.last,
            o_c0_ddr4_s_axi_rvalid           = mig_axi.r.valid,
        )

    def make_mem_status(self, clock_domain="sys"):
        return MIGMemStatus(
            init_calib_complete = self.init_calib_complete,
            ui_clk_sync_rst     = self.ui_clk_sync_rst,
            aresetn             = self.aresetn,
            clock_domain        = clock_domain,
        )

# Memory Status CSR --------------------------------------------------------------------------------

class MIGMemStatus(LiteXModule):
    """AutoCSR module exposing a single `ready` CSRStatus (assign as `self.mem_status`)."""
    def __init__(self, init_calib_complete, ui_clk_sync_rst, aresetn, clock_domain="sys"):
        self._ready = CSRStatus(size=1,
            description="External MIG DDR4 ready: init_calib_complete & ~ui_clk_sync_rst & aresetn (sys synchronized).",
        )
        ready_src = Signal()
        self.comb += ready_src.eq(init_calib_complete & ~ui_clk_sync_rst & aresetn)
        self.ready = self._ready.status
        self.specials += MultiReg(ready_src, self.ready, clock_domain)

# CPU Main-Memory Bridge ---------------------------------------------------------------------------

class CPUAXIMemoryBridge(LiteXModule):
    """Readiness-gated 32-bit Wishbone -> AXI4 main-memory bridge for the SoC CPU.

    Maps CPU byte address `0x4000_0000 + offset` to flat AXI offset `offset` (1 GiB window,
    bounds-checked before forwarding), converts 32-bit AXI to the 256-bit/48-bit fabric AXI via
    `AXIUpConverter(merge_bursts=True)` (zero-extending the address), and stalls/blocks Wishbone
    accesses until `mem_ready` is asserted. If `mem_ready` stays low for `timeout_cycles`, the
    Wishbone cycle terminates with `ack=1, err=1` instead of hanging the CPU.
    """
    def __init__(self, wishbone, axi, mem_ready,
                 base_address   = RK_XCKU5P_MAIN_RAM_BASE,
                 window_size    = RK_XCKU5P_MAIN_RAM_SIZE,
                 timeout_cycles = 1_000_000,
                 clock_domain   = "sys"):
        if not isinstance(timeout_cycles, int) or isinstance(timeout_cycles, bool) or timeout_cycles <= 0:
            raise ValueError("timeout_cycles must be a positive integer.")
        if base_address < 0 or window_size <= 0:
            raise ValueError("Invalid CPU AXI memory window.")
        if base_address + window_size > (1 << 32):
            raise ValueError("CPU AXI memory window exceeds 32-bit byte address space.")
        if len(axi.r.data) % len(wishbone.dat_w) != 0:
            raise ValueError("Target AXI data width must be a multiple of the Wishbone data width.")

        self.wishbone = wishbone
        self.axi = axi
        self.mem_ready = mem_ready
        self.base_address = int(base_address)
        self.window_size = int(window_size)
        self.timeout_cycles = int(timeout_cycles)
        self.clock_domain = clock_domain

        data_width     = len(wishbone.dat_w)
        word_shift     = log2_int(data_width // 8)
        wb_adr_shift   = word_shift if wishbone.addressing == "word" else 0
        wb_down_adr_w  = len(wishbone.adr) - (word_shift if wishbone.addressing == "byte" else 0)
        wb_down = wishbone_bus.Interface(
            data_width = data_width,
            adr_width  = wb_down_adr_w,
            addressing = wishbone.addressing,
            mode       = "rw",
        )
        if len(wb_down.adr) != len(wishbone.adr):
            raise ValueError("Failed to construct matching internal Wishbone interface.")
        axi_low_adr_w = len(wb_down.adr) + wb_adr_shift
        if axi_low_adr_w > len(axi.aw.addr):
            raise ValueError("Target AXI address width too narrow for converted Wishbone address.")

        self.wb_down = wb_down
        id_width = len(axi.aw.id)
        if len(axi.ar.id) != id_width or len(axi.b.id) != id_width or len(axi.r.id) != id_width:
            raise ValueError("Target AXI ID widths must match.")
        if len(axi.aw.addr) <= axi_low_adr_w:
            raise ValueError("Target AXI address width too narrow for converted Wishbone address.")

        axi_low = AXIInterface(
            data_width    = data_width,
            address_width = axi_low_adr_w,
            id_width      = id_width,
            version       = "axi4",
            clock_domain  = clock_domain,
        )
        axi_up = AXIInterface(
            data_width    = len(axi.r.data),
            address_width = axi_low_adr_w,
            id_width      = id_width,
            version       = "axi4",
            clock_domain  = clock_domain,
        )
        self.axi_low = axi_low
        self.axi_up = axi_up

        self.submodules.wishbone2axi = ClockDomainsRenamer(clock_domain)(
            Wishbone2AXI(wb_down, axi_low, base_address=base_address)
        )
        self.submodules.upconverter = ClockDomainsRenamer(clock_domain)(
            AXIUpConverter(axi_low, axi_up, merge_bursts=True)
        )

        # Pass every converted channel through, but drive the 48-bit flat address explicitly:
        # zero-extend the 32-bit offset and keep the 256-bit beat-aligned low bits zero (the merge
        # up-converter encodes the lane in WSTRB/WDATA/RDATA; Wishbone2AXI always emits full-width
        # INCR single beats, which use the merge path).
        wide_shift = log2_int(len(axi.r.data) // 8)
        target_addr_w = len(axi.aw.addr)
        self.comb += axi_up.connect(axi, omit={"addr"})
        for ax, src in ((axi.aw, axi_up.aw), (axi.ar, axi_up.ar)):
            self.comb += ax.addr.eq(Cat(
                Constant(0, wide_shift),
                src.addr[wide_shift:axi_low_adr_w],
                Constant(0, target_addr_w - axi_low_adr_w),
            ))

        # Byte-address decode on the upstream Wishbone side (before Wishbone2AXI base subtract).
        raw_byte_addr_w = len(wishbone.adr) + (wb_adr_shift if wishbone.addressing == "word" else 0)
        raw_byte_addr = Signal(raw_byte_addr_w)
        if wishbone.addressing == "word":
            self.comb += raw_byte_addr.eq(Cat(Constant(0, wb_adr_shift), wishbone.adr))
        else:
            self.comb += raw_byte_addr.eq(wishbone.adr)
        byte_addr = Signal(64)
        self.comb += byte_addr.eq(raw_byte_addr)
        in_range = Signal()
        self.comb += in_range.eq(
            (byte_addr >= base_address) &
            (byte_addr <  (base_address + window_size))
        )

        self.comb += [
            wb_down.cti.eq(0),
            wb_down.bte.eq(0),
        ]

        wait_count = Signal(max=max(timeout_cycles, 2))
        req_adr    = Signal(len(wishbone.adr))
        req_we     = Signal()
        req_dat_w  = Signal(data_width)
        req_sel    = Signal(len(wishbone.sel))

        fsm = ClockDomainsRenamer(clock_domain)(FSM(reset_state="IDLE"))
        fsm.act("IDLE",
            wishbone.ack.eq(0),
            wishbone.err.eq(0),
            wb_down.cyc.eq(0),
            wb_down.stb.eq(0),
            If(wishbone.cyc & wishbone.stb,
                If(~in_range,
                    wishbone.ack.eq(1),
                    wishbone.err.eq(1),
                ).Elif(~mem_ready,
                    NextValue(wait_count, 0),
                    NextValue(req_adr,   wishbone.adr),
                    NextValue(req_we,    wishbone.we),
                    NextValue(req_dat_w, wishbone.dat_w),
                    NextValue(req_sel,   wishbone.sel),
                    NextState("WAIT_READY"),
                ).Else(
                    NextValue(req_adr,   wishbone.adr),
                    NextValue(req_we,    wishbone.we),
                    NextValue(req_dat_w, wishbone.dat_w),
                    NextValue(req_sel,   wishbone.sel),
                    NextState("ACTIVE"),
                )
            )
        )
        fsm.act("WAIT_READY",
            wishbone.ack.eq(0),
            wishbone.err.eq(0),
            wb_down.cyc.eq(0),
            wb_down.stb.eq(0),
            If(~(wishbone.cyc & wishbone.stb),
                NextState("IDLE"),
            ).Elif(mem_ready,
                NextState("ACTIVE"),
            ).Elif(wait_count == (timeout_cycles - 1),
                wishbone.ack.eq(1),
                wishbone.err.eq(1),
                NextState("IDLE"),
            ).Else(
                NextValue(wait_count, wait_count + 1),
            )
        )
        fsm.act("ACTIVE",
            wb_down.cyc.eq(1),
            wb_down.stb.eq(1),
            wb_down.adr.eq(req_adr),
            wb_down.we.eq(req_we),
            wb_down.dat_w.eq(req_dat_w),
            wb_down.sel.eq(req_sel),
            If(wb_down.ack | wb_down.err,
                wishbone.ack.eq(1),
                wishbone.err.eq(wb_down.err),
                wishbone.dat_r.eq(wb_down.dat_r),
                NextState("IDLE"),
            )
        )
        self.submodules.fsm = fsm
