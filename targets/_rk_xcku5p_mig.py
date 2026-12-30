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
#   - `add_rk_xcku5p_mig_ip_tcl(platform, axi_id_width=4)`: deterministic MIG IP generation Tcl.
#   - `MIGCRG`: board 200 MHz -> `USPMMCM` (`cd_sys`, optional async `cd_npu`) plus an
#     independent MIG reset; no MIG-output clock feeds back into the LiteX MMCM.
#   - `RKXCKU5PMIG`: MIG instance, UI clock/reset, AXI slave interface and checked 48->31-bit
#     multi-ID / multi-outstanding address adapter (`MIGAXIAdapter`).
#   - `MIGMultiIDAXIInterconnect`: zero-drain-bubble work-conserving multi-ID AXI4 interconnect
#     stamping `ID = master_idx` onto `AxiIDWidth=4` MIG while keeping upstream masters/CDCs at
#     `id_width=1` (ADR-0025A RW-1.3).
#   - `MIGFairAXIInterconnect`: legacy `AxiIDWidth=1` burst-quantum fair wrapper around LiteX
#     `AXIInterconnectShared` preserved for `--mig-axi-id-width 1` rollback.
#   - `MIGMemStatus`: synchronized readiness CSR (`ready`, top-level `mem_status`).
#   - `CPUAXIMemoryBridge`: readiness-gated Wishbone -> 32-bit AXI -> 256-bit AXI main-memory path.
#

import importlib.util
import inspect
import os
import re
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

RK_XCKU5P_MIG_IP_MODULE   = "rk_xcku5p_ddr4"
RK_XCKU5P_MIG_PINS_ATTR   = "_rk_xcku5p_mig_pins_added"
RK_XCKU5P_MIG_TCL_ATTR    = "_rk_xcku5p_mig_ip_tcl_added"
RK_XCKU5P_MIG_TCL_ID_ATTR = "_rk_xcku5p_mig_ip_tcl_axi_id_width"

# 32-bit DDR4-2666 (TimePeriod=750 ps) PHY clock ratio 4:1 -> UI clock 333.25 MHz.
RK_XCKU5P_MIG_UI_CLK_FREQ = 333.25e6

# CPU main-memory window (`main_ram` at 0x4000_0000, 1 GiB; VexRiscv IO starts at 0x8000_0000).
RK_XCKU5P_MAIN_RAM_BASE   = 0x4000_0000
RK_XCKU5P_MAIN_RAM_SIZE   = 0x4000_0000

# RW-1.1 / RW-1.3 MIGAXIAdapter multi-ID, multi-outstanding & burst-quantum defaults/limits
# (ADR-0025A / ADR-0025A RW-1.3).
RK_XCKU5P_MIG_DEFAULT_AXI_ID_WIDTH           = 4
RK_XCKU5P_MIG_SUPPORTED_AXI_ID_WIDTHS        = (1, 4)
RK_XCKU5P_MIG_DEFAULT_MAX_OUTSTANDING_READS  = 8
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

def _validate_axi_id_width(axi_id_width):
    if isinstance(axi_id_width, bool) or not isinstance(axi_id_width, int):
        raise ValueError(f"axi_id_width must be an integer, got {axi_id_width!r}.")
    if axi_id_width not in RK_XCKU5P_MIG_SUPPORTED_AXI_ID_WIDTHS:
        raise ValueError(
            f"axi_id_width ({axi_id_width}) unsupported; expected one of "
            f"{RK_XCKU5P_MIG_SUPPORTED_AXI_ID_WIDTHS}."
        )
    return int(axi_id_width)

def get_rk_xcku5p_mig_ip_tcl_lines(axi_id_width=RK_XCKU5P_MIG_DEFAULT_AXI_ID_WIDTH):
    """Return the local deterministic MIG IP Tcl lines for `axi_id_width` (1 or 4)."""
    axi_id_width = _validate_axi_id_width(axi_id_width)
    with open(_mig_tcl_path(), "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    if axi_id_width != RK_XCKU5P_MIG_DEFAULT_AXI_ID_WIDTH:
        replaced = False
        out = []
        for line in lines:
            if "CONFIG.C0.DDR4_AxiIDWidth" in line:
                new_line, count = re.subn(
                    r"(CONFIG\.C0\.DDR4_AxiIDWidth\s*\{)\d+(\})",
                    rf"\g<1>{axi_id_width}\2",
                    line,
                )
                if count != 1:
                    raise ValueError(f"Unexpected DDR4_AxiIDWidth line in MIG Tcl: {line!r}")
                out.append(new_line)
                replaced = True
            else:
                out.append(line)
        if not replaced:
            raise ValueError("Missing CONFIG.C0.DDR4_AxiIDWidth property in MIG Tcl.")
        lines = out
    return lines

def add_rk_xcku5p_mig_ip_tcl(platform, axi_id_width=RK_XCKU5P_MIG_DEFAULT_AXI_ID_WIDTH):
    """Append the deterministic MIG IP Tcl to `platform.toolchain.pre_synthesis_commands`."""
    axi_id_width = _validate_axi_id_width(axi_id_width)
    toolchain = getattr(platform, "toolchain", None)
    if toolchain is None or not hasattr(toolchain, "pre_synthesis_commands"):
        raise ValueError("RK-XCKU5P MIG IP Tcl requires a Vivado toolchain (pre_synthesis_commands).")
    if getattr(toolchain, RK_XCKU5P_MIG_TCL_ATTR, False):
        prev_id_w = getattr(toolchain, RK_XCKU5P_MIG_TCL_ID_ATTR, None)
        if prev_id_w is not None and prev_id_w != axi_id_width:
            raise ValueError(
                f"RK-XCKU5P MIG IP Tcl already added with axi_id_width={prev_id_w}, "
                f"cannot re-add with axi_id_width={axi_id_width}."
            )
        return
    # LiteX's Vivado `build_project()` runs `.format(build_name=...)` over every pre-synthesis
    # command string. Double the braces here so the final generated Tcl keeps valid Tcl lists.
    escaped = [
        line.replace("{", "{{").replace("}", "}}")
        for line in get_rk_xcku5p_mig_ip_tcl_lines(axi_id_width=axi_id_width)
    ]
    toolchain.pre_synthesis_commands += escaped
    setattr(toolchain, RK_XCKU5P_MIG_TCL_ATTR, True)
    setattr(toolchain, RK_XCKU5P_MIG_TCL_ID_ATTR, axi_id_width)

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
    """Checked 48-bit fabric AXI4 -> 31-bit MIG AXI4 multi-ID / multi-outstanding slave adapter.

    Supports both:
      - `id_width == 1` (legacy Build-A/B single-ID rollback): up to `max_outstanding_reads`
        in-flight AR/R and `max_outstanding_writes` in-flight AW/W/B transactions with strictly
        in-order R and B completion.
      - `id_width > 1` (ADR-0025A RW-1.3 multi-ID, e.g. `AxiIDWidth=4`): tracks `num_tracked_ids`
        independent IDs (`0..num_tracked_ids-1`), each with up to `max_outstanding_reads` reads
        and `max_outstanding_writes` writes, full-throughput `1.0 AR/cycle` and `1.0 AW/cycle`
        registered input stages (zero combinational `VALID/ID/ADDR -> READY` paths), zero-latency
        `1.0 beat/cycle` cross-ID out-of-order `R` beat interleaving and `B` completions, and
        strict per-ID ordering for 48->31-bit `RESP_DECERR` responses.

    Addresses with any upper bit `[fabric_addr_width-1:mig_address_width]` set are never issued
    to `m_axi` and preserve frozen `RESP_DECERR` semantics strictly in-order per ID relative to
    prior and subsequent in-flight in-range bursts:
      - Out-of-range reads emit exactly `ARLEN + 1` error R beats (`RRESP = error_resp`,
        `RDATA = 0`, `RLAST = 1` on final beat).
      - Out-of-range writes consume all W beats through `WLAST` and emit one B response
        (`BRESP = error_resp`).

    Asserting `abort` stops accepting new `AR`/`AW` requests while cleanly draining all
    already-committed in-flight reads and writes across all tracked IDs until `drained == 1`
    (`busy == 0`). All control handshake outputs avoid combinational `VALID <-> READY` loops.
    """
    def __init__(self, s_axi, m_axi,
                 error_resp             = RESP_DECERR,
                 clock_domain           = "sys",
                 max_outstanding_reads  = RK_XCKU5P_MIG_DEFAULT_MAX_OUTSTANDING_READS,
                 max_outstanding_writes = RK_XCKU5P_MIG_DEFAULT_MAX_OUTSTANDING_WRITES,
                 num_tracked_ids        = None,
                 abort                  = None):
        mig_address_width = len(m_axi.aw.addr)
        fabric_address_width = len(s_axi.aw.addr)
        if fabric_address_width <= mig_address_width:
            raise ValueError("MIGAXIAdapter requires fabric address width > MIG address width.")
        if len(s_axi.aw.addr) != len(s_axi.ar.addr) or len(m_axi.aw.addr) != len(m_axi.ar.addr):
            raise ValueError("MIGAXIAdapter read/write address widths must match.")
        if len(s_axi.w.data) != len(m_axi.w.data) or len(s_axi.r.data) != len(m_axi.r.data):
            raise ValueError("MIGAXIAdapter data widths must match.")
        id_width = len(s_axi.ar.id)
        if (
            len(s_axi.aw.id) != id_width
            or len(m_axi.aw.id) != id_width
            or len(m_axi.ar.id) != id_width
            or len(s_axi.r.id) != id_width
            or len(m_axi.r.id) != id_width
            or len(s_axi.b.id) != id_width
            or len(m_axi.b.id) != id_width
        ):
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
        if id_width == 1:
            if num_tracked_ids is not None:
                _validate_int_range("num_tracked_ids", num_tracked_ids, min_val=1)
            tracked_ids = 1
        else:
            max_ids = 1 << id_width
            if num_tracked_ids is None:
                tracked_ids = min(max_ids, 8)
            else:
                tracked_ids = _validate_int_range(
                    "num_tracked_ids", num_tracked_ids, min_val=1, max_val=max_ids,
                )

        self.s_axi = s_axi
        self.m_axi = m_axi
        self.error_resp = error_resp
        self.clock_domain = clock_domain
        self.mig_address_width = mig_address_width
        self.fabric_address_width = fabric_address_width
        self.axi_id_width = id_width
        self.num_tracked_ids = tracked_ids
        self.max_outstanding_reads = max_rd
        self.max_outstanding_writes = max_wr

        # Abort / drain observability interface.
        self.abort = Signal()
        if id_width == 1:
            self.rd_inflight = Signal(max=max_rd + 1)
            self.wr_inflight = Signal(max=max_wr + 1)
        else:
            self.rd_inflight = Signal(max=tracked_ids * max_rd + 2)
            self.wr_inflight = Signal(max=tracked_ids * max_wr + 2)
        self.busy    = Signal()
        self.drained = Signal()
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

        if id_width == 1:
            self._build_single_id(s_axi, m_axi, error_resp, clock_domain, max_rd, max_wr)
        else:
            self._build_multi_id(s_axi, m_axi, error_resp, clock_domain, max_rd, max_wr, tracked_ids)

    def _build_single_id(self, s_axi, m_axi, error_resp, clock_domain, max_rd, max_wr):
        mig_address_width = self.mig_address_width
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

    def _build_multi_id(self, s_axi, m_axi, error_resp, clock_domain, max_rd, max_wr, tracked_ids):
        mig_address_width = self.mig_address_width
        sync = getattr(self.sync, clock_domain)

        # ------------------------------------------------------------------
        # Read Channel (full-throughput registered AR input -> per-ID order
        # queues -> zero-latency cross-ID OOO R with strict per-ID DECERR)
        # ------------------------------------------------------------------
        ar_len_w = len(s_axi.ar.len)
        ar_id_w  = len(s_axi.ar.id)
        id_idx_max = max(tracked_ids, 2)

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
        r_order_widths = [1, ar_len_w]

        r_order_qs = []
        for k in range(tracked_ids):
            q = _SmallRegQueue(sum(r_order_widths), max_rd, clock_domain=clock_domain)
            setattr(self.submodules, f"r_order_q_id_{k}", q)
            r_order_qs.append(q)
        self.r_order_qs = r_order_qs

        ar_issue_depth = max(max_rd, 8)
        self.submodules.ar_issue_q = ar_issue_q = _SmallRegQueue(
            sum(ar_issue_widths), ar_issue_depth, clock_domain=clock_domain,
        )

        # 1-entry registered AR input stage: s_axi.ar.ready depends ONLY on registers
        # (zero comb path from s_axi.ar.valid/id/addr or m_axi.ar.ready) at 1.0 AR/cycle.
        ar_in_valid = Signal()
        ar_in_oob   = Signal()
        ar_in_addr  = Signal(mig_address_width)
        ar_in_len   = Signal(ar_len_w)
        ar_in_size  = Signal(len(s_axi.ar.size))
        ar_in_burst = Signal(len(s_axi.ar.burst))
        ar_in_lock  = Signal(len(s_axi.ar.lock))
        ar_in_cache = Signal(len(s_axi.ar.cache))
        ar_in_prot  = Signal(len(s_axi.ar.prot))
        ar_in_qos   = Signal(len(s_axi.ar.qos))
        ar_in_id    = Signal(ar_id_w)

        ar_in_id_idx = Signal(max=id_idx_max)
        if tracked_ids < (1 << ar_id_w):
            self.comb += ar_in_id_idx.eq(Mux(ar_in_id < tracked_ids, ar_in_id, 0))
        else:
            self.comb += ar_in_id_idx.eq(ar_in_id)

        r_q_writables      = Array([q.writable for q in r_order_qs])
        ar_in_can_dispatch = Signal()
        ar_in_dispatch     = Signal()
        ar_accept          = Signal()

        rd_count_sum = ar_in_valid
        for q in r_order_qs:
            rd_count_sum = rd_count_sum + q.count

        self.comb += [
            self.rd_inflight.eq(rd_count_sum),
            ar_in_can_dispatch.eq(r_q_writables[ar_in_id_idx] & (ar_in_oob | ar_issue_q.writable)),
            ar_in_dispatch.eq(ar_in_valid & ar_in_can_dispatch),
            s_axi.ar.ready.eq(~self.abort & (~ar_in_valid | ar_in_can_dispatch)),
            ar_accept.eq(s_axi.ar.valid & s_axi.ar.ready),
            ar_issue_q.we.eq(ar_in_dispatch & ~ar_in_oob),
            ar_issue_q.din.eq(_pack_fields([
                ar_in_addr, ar_in_len, ar_in_size, ar_in_burst,
                ar_in_lock, ar_in_cache, ar_in_prot, ar_in_qos, ar_in_id,
            ])),
        ]
        for k, q in enumerate(r_order_qs):
            self.comb += [
                q.we.eq(ar_in_dispatch & (ar_in_id_idx == k)),
                q.din.eq(_pack_fields([ar_in_oob, ar_in_len])),
            ]

        sync += [
            If(ar_accept,
                ar_in_valid.eq(1),
                ar_in_oob.eq(s_axi.ar.addr[mig_address_width:] != 0),
                ar_in_addr.eq(s_axi.ar.addr[:mig_address_width]),
                ar_in_len.eq(s_axi.ar.len),
                ar_in_size.eq(s_axi.ar.size),
                ar_in_burst.eq(s_axi.ar.burst),
                ar_in_lock.eq(s_axi.ar.lock),
                ar_in_cache.eq(s_axi.ar.cache),
                ar_in_prot.eq(s_axi.ar.prot),
                ar_in_qos.eq(s_axi.ar.qos),
                ar_in_id.eq(s_axi.ar.id),
            ).Elif(ar_in_dispatch,
                ar_in_valid.eq(0),
            )
        ]

        (
            m_ar_addr, m_ar_len, m_ar_size, m_ar_burst,
            m_ar_lock, m_ar_cache, m_ar_prot, m_ar_qos, m_ar_id,
        ) = _unpack_fields(ar_issue_q.dout, ar_issue_widths)
        self.comb += [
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

        # Per-ID head decode for R channel.
        r_id_oob_ready     = []
        r_id_inrange_ready = []
        r_head_lens        = []
        for k, q in enumerate(r_order_qs):
            h_oob, h_len = _unpack_fields(q.dout, r_order_widths)
            oob_rdy = Signal(name=f"r_id_oob_ready_{k}")
            inr_rdy = Signal(name=f"r_id_inrange_ready_{k}")
            len_sig = Signal(ar_len_w, name=f"r_head_len_{k}")
            self.comb += [
                oob_rdy.eq(q.readable & h_oob),
                inr_rdy.eq(q.readable & ~h_oob),
                len_sig.eq(h_len),
            ]
            r_id_oob_ready.append(oob_rdy)
            r_id_inrange_ready.append(inr_rdy)
            r_head_lens.append(len_sig)

        m_r_id_idx = Signal(max=id_idx_max)
        if tracked_ids < (1 << ar_id_w):
            self.comb += m_r_id_idx.eq(Mux(m_axi.r.id < tracked_ids, m_axi.r.id, 0))
        else:
            self.comb += m_r_id_idx.eq(m_axi.r.id)

        r_id_oob_ready_arr     = Array(r_id_oob_ready)
        r_id_inrange_ready_arr = Array(r_id_inrange_ready)
        r_head_lens_arr        = Array(r_head_lens)

        m_r_id_head_oob     = Signal()
        m_r_id_head_inrange = Signal()
        any_r_id_head_oob   = Signal()
        chosen_oob_r_id     = Signal(max=id_idx_max)

        oob_r_sel = Constant(0, len(chosen_oob_r_id))
        for k in reversed(range(tracked_ids)):
            oob_r_sel = Mux(r_id_oob_ready[k], Constant(k, len(chosen_oob_r_id)), oob_r_sel)

        self.comb += [
            m_r_id_head_oob.eq(r_id_oob_ready_arr[m_r_id_idx]),
            m_r_id_head_inrange.eq(r_id_inrange_ready_arr[m_r_id_idx]),
            any_r_id_head_oob.eq(Cat(*r_id_oob_ready) != 0),
            # Prefer unblocking m_axi.r immediately if its returning ID is waiting on an OOB head.
            chosen_oob_r_id.eq(Mux(m_axi.r.valid & m_r_id_head_oob, m_r_id_idx, oob_r_sel)),
        ]

        # Registered OOB R burst emitter: guarantees 100% AXI4 RVALID stability under arbitrary
        # backpressure while normal in-range m_axi.r streams straight through at 1.0 beat/cycle.
        oob_r_active    = Signal()
        oob_r_id        = Signal(max=id_idx_max)
        oob_r_beat      = Signal(ar_len_w)
        oob_r_last      = Signal()
        r_can_enter_oob = Signal()
        normal_r_last   = Signal()
        oob_r_last_fire = Signal()

        self.comb += [
            oob_r_last.eq(oob_r_beat == r_head_lens_arr[oob_r_id]),
            r_can_enter_oob.eq(
                ~oob_r_active
                & any_r_id_head_oob
                & (~m_axi.r.valid | ~m_r_id_head_inrange | (s_axi.r.ready & m_axi.r.last))
            ),
            If(oob_r_active,
                s_axi.r.valid.eq(1),
                s_axi.r.data.eq(0),
                s_axi.r.resp.eq(error_resp),
                s_axi.r.last.eq(oob_r_last),
                s_axi.r.id.eq(oob_r_id),
                m_axi.r.ready.eq(0),
            ).Else(
                s_axi.r.valid.eq(m_axi.r.valid & m_r_id_head_inrange),
                s_axi.r.data.eq(m_axi.r.data),
                s_axi.r.resp.eq(m_axi.r.resp),
                s_axi.r.last.eq(m_axi.r.last),
                s_axi.r.id.eq(m_axi.r.id),
                m_axi.r.ready.eq(s_axi.r.ready & m_r_id_head_inrange),
            ),
            normal_r_last.eq(~oob_r_active & m_axi.r.valid & m_r_id_head_inrange & s_axi.r.ready & m_axi.r.last),
            oob_r_last_fire.eq(oob_r_active & s_axi.r.ready & oob_r_last),
        ]
        for k, q in enumerate(r_order_qs):
            self.comb += q.re.eq(
                (normal_r_last & (m_r_id_idx == k)) | (oob_r_last_fire & (oob_r_id == k))
            )

        sync += [
            If(oob_r_active,
                If(s_axi.r.ready,
                    If(oob_r_last,
                        oob_r_active.eq(0),
                        oob_r_beat.eq(0),
                    ).Else(
                        oob_r_beat.eq(oob_r_beat + 1),
                    )
                )
            ).Elif(r_can_enter_oob,
                oob_r_active.eq(1),
                oob_r_id.eq(chosen_oob_r_id),
                oob_r_beat.eq(0),
            )
        ]

        # ------------------------------------------------------------------
        # Write Channel (full-throughput registered AW input -> aw_q -> w_q
        # -> per-ID b_order_q -> zero-latency cross-ID OOO B + per-ID DECERR)
        # Conservation invariant per ID k:
        #   entries_for_k(aw_q) + entries_for_k(w_q) + b_order_q_id_k.count
        #   == wr_inflight_ids[k] <= max_wr (guarantees b_order_q_id_k never overflows).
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
        w_meta_widths = [1, aw_id_w]
        aw_w_depth = min(max(max_wr * 2, 8), RK_XCKU5P_MIG_MAX_OUTSTANDING_LIMIT)

        self.submodules.aw_q = aw_q = _SmallRegQueue(sum(aw_q_widths),   aw_w_depth, clock_domain=clock_domain)
        self.submodules.w_q  = w_q  = _SmallRegQueue(sum(w_meta_widths), aw_w_depth, clock_domain=clock_domain)

        b_order_qs = []
        wr_inflight_ids = []
        wr_id_has_space = []
        for k in range(tracked_ids):
            bq = _SmallRegQueue(1, max_wr, clock_domain=clock_domain)
            setattr(self.submodules, f"b_order_q_id_{k}", bq)
            b_order_qs.append(bq)
            cnt = Signal(max=max_wr + 1, name=f"wr_inflight_id_{k}")
            wr_inflight_ids.append(cnt)
            sp = Signal(name=f"wr_id_has_space_{k}")
            self.comb += sp.eq(cnt != max_wr)
            wr_id_has_space.append(sp)
        self.b_order_qs = b_order_qs

        # 1-entry registered AW input stage (zero comb path from s_axi.aw.* or m_axi.aw.ready).
        aw_in_valid = Signal()
        aw_in_oob   = Signal()
        aw_in_addr  = Signal(mig_address_width)
        aw_in_len   = Signal(len(s_axi.aw.len))
        aw_in_size  = Signal(len(s_axi.aw.size))
        aw_in_burst = Signal(len(s_axi.aw.burst))
        aw_in_lock  = Signal(len(s_axi.aw.lock))
        aw_in_cache = Signal(len(s_axi.aw.cache))
        aw_in_prot  = Signal(len(s_axi.aw.prot))
        aw_in_qos   = Signal(len(s_axi.aw.qos))
        aw_in_id    = Signal(aw_id_w)

        aw_in_id_idx = Signal(max=id_idx_max)
        if tracked_ids < (1 << aw_id_w):
            self.comb += aw_in_id_idx.eq(Mux(aw_in_id < tracked_ids, aw_in_id, 0))
        else:
            self.comb += aw_in_id_idx.eq(aw_in_id)

        wr_id_has_space_arr = Array(wr_id_has_space)
        aw_in_can_dispatch  = Signal()
        aw_in_dispatch      = Signal()
        aw_accept           = Signal()

        wr_count_sum = aw_in_valid
        for cnt in wr_inflight_ids:
            wr_count_sum = wr_count_sum + cnt

        self.comb += [
            self.wr_inflight.eq(wr_count_sum),
            aw_in_can_dispatch.eq(wr_id_has_space_arr[aw_in_id_idx] & aw_q.writable),
            aw_in_dispatch.eq(aw_in_valid & aw_in_can_dispatch),
            s_axi.aw.ready.eq(~self.abort & (~aw_in_valid | aw_in_can_dispatch)),
            aw_accept.eq(s_axi.aw.valid & s_axi.aw.ready),
            aw_q.we.eq(aw_in_dispatch),
            aw_q.din.eq(_pack_fields([
                aw_in_oob, aw_in_addr, aw_in_len, aw_in_size, aw_in_burst,
                aw_in_lock, aw_in_cache, aw_in_prot, aw_in_qos, aw_in_id,
            ])),
        ]

        sync += [
            If(aw_accept,
                aw_in_valid.eq(1),
                aw_in_oob.eq(s_axi.aw.addr[mig_address_width:] != 0),
                aw_in_addr.eq(s_axi.aw.addr[:mig_address_width]),
                aw_in_len.eq(s_axi.aw.len),
                aw_in_size.eq(s_axi.aw.size),
                aw_in_burst.eq(s_axi.aw.burst),
                aw_in_lock.eq(s_axi.aw.lock),
                aw_in_cache.eq(s_axi.aw.cache),
                aw_in_prot.eq(s_axi.aw.prot),
                aw_in_qos.eq(s_axi.aw.qos),
                aw_in_id.eq(s_axi.aw.id),
            ).Elif(aw_in_dispatch,
                aw_in_valid.eq(0),
            )
        ]

        (
            aw_head_oob, m_aw_addr, m_aw_len, m_aw_size, m_aw_burst,
            m_aw_lock, m_aw_cache, m_aw_prot, m_aw_qos, aw_head_id,
        ) = _unpack_fields(aw_q.dout, aw_q_widths)

        aw_to_w = Signal()
        self.comb += [
            # Registered VALID output from aw_q count, aw_head_oob, and w_q count.
            # w_q.we is driven solely by aw_to_w, so w_q.writable stays stable while m_axi.aw stalls.
            m_axi.aw.valid.eq(aw_q.readable & ~aw_head_oob & w_q.writable),
            m_axi.aw.addr.eq(m_aw_addr),
            m_axi.aw.len.eq(m_aw_len),
            m_axi.aw.size.eq(m_aw_size),
            m_axi.aw.burst.eq(m_aw_burst),
            m_axi.aw.lock.eq(m_aw_lock),
            m_axi.aw.cache.eq(m_aw_cache),
            m_axi.aw.prot.eq(m_aw_prot),
            m_axi.aw.qos.eq(m_aw_qos),
            m_axi.aw.id.eq(aw_head_id),
            aw_to_w.eq(aw_q.readable & w_q.writable & Mux(aw_head_oob, 1, m_axi.aw.ready)),
            aw_q.re.eq(aw_to_w),
            w_q.we.eq(aw_to_w),
            w_q.din.eq(_pack_fields([aw_head_oob, aw_head_id])),
        ]

        w_head_oob, w_head_id = _unpack_fields(w_q.dout, w_meta_widths)
        w_head_id_idx = Signal(max=id_idx_max)
        if tracked_ids < (1 << aw_id_w):
            self.comb += w_head_id_idx.eq(Mux(w_head_id < tracked_ids, w_head_id, 0))
        else:
            self.comb += w_head_id_idx.eq(w_head_id)

        w_to_b = Signal()
        self.comb += [
            m_axi.w.data.eq(s_axi.w.data),
            m_axi.w.strb.eq(s_axi.w.strb),
            m_axi.w.last.eq(s_axi.w.last),
            m_axi.w.valid.eq(w_q.readable & ~w_head_oob & s_axi.w.valid),
            s_axi.w.ready.eq(w_q.readable & Mux(w_head_oob, 1, m_axi.w.ready)),
            w_to_b.eq(s_axi.w.valid & s_axi.w.ready & s_axi.w.last),
            w_q.re.eq(w_to_b),
        ]
        for k, bq in enumerate(b_order_qs):
            self.comb += [
                bq.we.eq(w_to_b & (w_head_id_idx == k)),
                bq.din.eq(w_head_oob),
            ]

        # Per-ID head decode for B channel.
        b_id_oob_ready     = []
        b_id_inrange_ready = []
        for k, bq in enumerate(b_order_qs):
            oob_rdy = Signal(name=f"b_id_oob_ready_{k}")
            inr_rdy = Signal(name=f"b_id_inrange_ready_{k}")
            self.comb += [
                oob_rdy.eq(bq.readable & bq.dout[0]),
                inr_rdy.eq(bq.readable & ~bq.dout[0]),
            ]
            b_id_oob_ready.append(oob_rdy)
            b_id_inrange_ready.append(inr_rdy)

        m_b_id_idx = Signal(max=id_idx_max)
        if tracked_ids < (1 << aw_id_w):
            self.comb += m_b_id_idx.eq(Mux(m_axi.b.id < tracked_ids, m_axi.b.id, 0))
        else:
            self.comb += m_b_id_idx.eq(m_axi.b.id)

        b_id_oob_ready_arr     = Array(b_id_oob_ready)
        b_id_inrange_ready_arr = Array(b_id_inrange_ready)

        m_b_id_head_oob     = Signal()
        m_b_id_head_inrange = Signal()
        any_b_id_head_oob   = Signal()
        chosen_oob_b_id     = Signal(max=id_idx_max)

        oob_b_sel = Constant(0, len(chosen_oob_b_id))
        for k in reversed(range(tracked_ids)):
            oob_b_sel = Mux(b_id_oob_ready[k], Constant(k, len(chosen_oob_b_id)), oob_b_sel)

        self.comb += [
            m_b_id_head_oob.eq(b_id_oob_ready_arr[m_b_id_idx]),
            m_b_id_head_inrange.eq(b_id_inrange_ready_arr[m_b_id_idx]),
            any_b_id_head_oob.eq(Cat(*b_id_oob_ready) != 0),
            chosen_oob_b_id.eq(Mux(m_axi.b.valid & m_b_id_head_oob, m_b_id_idx, oob_b_sel)),
        ]

        # Registered OOB B emitter: guarantees 100% AXI4 BVALID stability while normal in-range
        # m_axi.b flows straight through at 1.0 B/cycle across out-of-order IDs.
        oob_b_active    = Signal()
        oob_b_id        = Signal(max=id_idx_max)
        b_can_enter_oob = Signal()
        normal_b_fire   = Signal()
        oob_b_fire      = Signal()

        self.comb += [
            b_can_enter_oob.eq(
                ~oob_b_active
                & any_b_id_head_oob
                & (~m_axi.b.valid | ~m_b_id_head_inrange | s_axi.b.ready)
            ),
            If(oob_b_active,
                s_axi.b.valid.eq(1),
                s_axi.b.resp.eq(error_resp),
                s_axi.b.id.eq(oob_b_id),
                m_axi.b.ready.eq(0),
            ).Else(
                s_axi.b.valid.eq(m_axi.b.valid & m_b_id_head_inrange),
                s_axi.b.resp.eq(m_axi.b.resp),
                s_axi.b.id.eq(m_axi.b.id),
                m_axi.b.ready.eq(s_axi.b.ready & m_b_id_head_inrange),
            ),
            normal_b_fire.eq(~oob_b_active & m_axi.b.valid & m_b_id_head_inrange & s_axi.b.ready),
            oob_b_fire.eq(oob_b_active & s_axi.b.ready),
        ]

        sync += [
            If(oob_b_active,
                If(s_axi.b.ready,
                    oob_b_active.eq(0),
                )
            ).Elif(b_can_enter_oob,
                oob_b_active.eq(1),
                oob_b_id.eq(chosen_oob_b_id),
            )
        ]

        for k, bq in enumerate(b_order_qs):
            aw_push_k = Signal(name=f"aw_push_id_{k}")
            b_pop_k   = Signal(name=f"b_pop_id_{k}")
            self.comb += [
                aw_push_k.eq(aw_in_dispatch & (aw_in_id_idx == k)),
                b_pop_k.eq((normal_b_fire & (m_b_id_idx == k)) | (oob_b_fire & (oob_b_id == k))),
                bq.re.eq(b_pop_k),
            ]
            sync += [
                If(aw_push_k & ~b_pop_k,
                    wr_inflight_ids[k].eq(wr_inflight_ids[k] + 1),
                ).Elif(~aw_push_k & b_pop_k,
                    wr_inflight_ids[k].eq(wr_inflight_ids[k] - 1),
                )
            ]


class MIGMultiIDAXIInterconnect(LiteXModule):
    """Zero-drain-bubble work-conserving multi-ID AXI4 interconnect (ADR-0025A RW-1.3).

    Connects `N` upstream `id_width=1` AXI4 masters to a single multi-ID AXI4 slave
    (`1 <= N <= (1 << len(slave.ar.id))`), stamping `ID = master_idx`:
      - `AR`: registered AXI4-stable round-robin with optional `burst_quantum` and zero
        drain bubbles (rotates immediately upon `AR` handshake or idle master while prior
        masters' reads remain in flight in MIG).
      - `R`: zero-FIFO non-blocking direct `RID` demux (`masters[i].r.id = 0`) supporting
        `1.0 beat/cycle` cross-ID interleaving.
      - `AW + W`: packet-atomic `AW -> WLAST` master lock (supporting `AW`-before-`W`,
        simultaneous `AW + W`, and `W`-before-`AW`) with zero `B`-drain bubble.
      - `B`: zero-FIFO non-blocking direct `BID` demux (`masters[i].b.id = 0`) supporting
        `1.0 B/cycle` cross-ID out-of-order write completions.
    """
    def __init__(self, masters, slave, *,
                 burst_quantum = RK_XCKU5P_MIG_DEFAULT_BURST_QUANTUM,
                 clock_domain  = "ui"):
        if not masters:
            raise ValueError("MIGMultiIDAXIInterconnect requires at least one master.")
        self.masters = list(masters)
        self.slave = slave
        self.clock_domain = clock_domain
        self.burst_quantum = _validate_int_range(
            "burst_quantum", burst_quantum,
            min_val=0, max_val=RK_XCKU5P_MIG_MAX_BURST_QUANTUM,
        )

        n = len(self.masters)
        slave_id_w = len(slave.ar.id)
        if (
            len(slave.aw.id) != slave_id_w
            or len(slave.r.id) != slave_id_w
            or len(slave.b.id) != slave_id_w
        ):
            raise ValueError("MIGMultiIDAXIInterconnect slave ID widths must match across all channels.")
        if n > (1 << slave_id_w):
            raise ValueError(
                f"MIGMultiIDAXIInterconnect received {n} masters, exceeding slave ID capacity "
                f"{1 << slave_id_w} (id_width={slave_id_w})."
            )
        if slave.version != "axi4" or slave.mode != "rw":
            raise ValueError("MIGMultiIDAXIInterconnect expects a read/write AXI4 slave.")
        for idx, m in enumerate(self.masters):
            if m.version != "axi4" or m.mode != "rw":
                raise ValueError(f"Master {idx} must be a read/write AXI4 interface.")
            if m.data_width != slave.data_width or m.address_width != slave.address_width:
                raise ValueError(
                    f"Master {idx} geometry ({m.data_width}b/{m.address_width}b) does not match "
                    f"slave ({slave.data_width}b/{slave.address_width}b)."
                )

        sync = getattr(self.sync, clock_domain)
        eff_quantum = 1 if self.burst_quantum == 0 else self.burst_quantum
        grant_max = max(n, 2)

        def _make_rr_next(grant_sig, req_sigs):
            other_req  = Signal()
            next_grant = Signal(len(grant_sig))
            if n <= 1:
                self.comb += [
                    other_req.eq(0),
                    next_grant.eq(0),
                ]
                return other_req, next_grant
            cases_other = {}
            cases_next  = {}
            for g in range(n):
                others = [req_sigs[(g + off) % n] for off in range(1, n)]
                cases_other[g] = other_req.eq(Cat(*others) != 0)
                sel = Constant(g, len(grant_sig))
                for off in reversed(range(1, n)):
                    cand = (g + off) % n
                    sel = Mux(req_sigs[cand], Constant(cand, len(grant_sig)), sel)
                cases_next[g] = next_grant.eq(sel)
            self.comb += [
                Case(grant_sig, cases_other),
                Case(grant_sig, cases_next),
            ]
            return other_req, next_grant

        # ------------------------------------------------------------------
        # AR Channel: Registered AXI4-Stable Zero-Drain-Bubble Round-Robin
        # ------------------------------------------------------------------
        self.ar_grant   = ar_grant = Signal(max=grant_max, name="ar_grant")
        self.rd_grant   = ar_grant
        self.ar_qcnt    = ar_qcnt  = Signal(max=max(eff_quantum, 2), name="ar_qcnt")
        self.rd_ar_fire = [Signal(name=f"rd_ar_fire_{i}") for i in range(n)]

        ar_valids = [m.ar.valid for m in self.masters]
        ar_valids_arr = Array(ar_valids)
        cur_ar_valid = Signal()
        other_ar_req, next_ar_grant = _make_rr_next(ar_grant, ar_valids)

        ar_cases = {}
        for i, m in enumerate(self.masters):
            ar_cases[i] = [
                slave.ar.addr.eq(m.ar.addr),
                slave.ar.len.eq(m.ar.len),
                slave.ar.size.eq(m.ar.size),
                slave.ar.burst.eq(m.ar.burst),
                slave.ar.lock.eq(m.ar.lock),
                slave.ar.cache.eq(m.ar.cache),
                slave.ar.prot.eq(m.ar.prot),
                slave.ar.qos.eq(m.ar.qos),
            ]
            self.comb += [
                m.ar.ready.eq(slave.ar.ready & (ar_grant == i)),
                self.rd_ar_fire[i].eq(m.ar.valid & m.ar.ready),
            ]

        self.comb += [
            cur_ar_valid.eq(ar_valids_arr[ar_grant]),
            Case(ar_grant, ar_cases),
            slave.ar.id.eq(ar_grant),
            slave.ar.region.eq(0),
            slave.ar.dest.eq(0),
            slave.ar.user.eq(0),
            slave.ar.valid.eq(cur_ar_valid),
        ]

        if eff_quantum <= 1:
            ar_rotate_on_fire = [
                If(other_ar_req,
                    ar_grant.eq(next_ar_grant),
                ),
                ar_qcnt.eq(0),
            ]
        else:
            ar_rotate_on_fire = [
                If(ar_qcnt >= (eff_quantum - 1),
                    If(other_ar_req,
                        ar_grant.eq(next_ar_grant),
                        ar_qcnt.eq(0),
                    ).Else(
                        ar_qcnt.eq(eff_quantum - 1),
                    )
                ).Else(
                    ar_qcnt.eq(ar_qcnt + 1),
                )
            ]

        # ar_grant NEVER changes when cur_ar_valid & ~slave.ar.ready -> 100% AXI4 ARVALID stability.
        sync += [
            If(~cur_ar_valid,
                If(other_ar_req,
                    ar_grant.eq(next_ar_grant),
                ),
                ar_qcnt.eq(0),
            ).Elif(slave.ar.ready,
                *ar_rotate_on_fire,
            )
        ]

        # ------------------------------------------------------------------
        # R Channel: Zero-FIFO Non-Blocking Direct RID Demux
        # ------------------------------------------------------------------
        r_readys   = Array([m.r.ready for m in self.masters])
        r_id_valid = Signal()
        r_id_idx   = Signal(max=grant_max)
        if n < (1 << slave_id_w):
            self.comb += [
                r_id_valid.eq(slave.r.id < n),
                r_id_idx.eq(Mux(r_id_valid, slave.r.id, 0)),
            ]
        else:
            self.comb += [
                r_id_valid.eq(1),
                r_id_idx.eq(slave.r.id),
            ]
        for i, m in enumerate(self.masters):
            self.comb += [
                m.r.valid.eq(slave.r.valid & (slave.r.id == i)),
                m.r.data.eq(slave.r.data),
                m.r.resp.eq(slave.r.resp),
                m.r.last.eq(slave.r.last),
                m.r.id.eq(0),
                m.r.dest.eq(0),
                m.r.user.eq(0),
            ]
        self.comb += slave.r.ready.eq(r_id_valid & r_readys[r_id_idx])

        # ------------------------------------------------------------------
        # AW + W Channel: Packet-Atomic AW -> WLAST Lock, Zero B-Drain Bubble
        # ------------------------------------------------------------------
        self.aw_grant   = aw_grant = Signal(max=grant_max, name="aw_grant")
        self.wr_grant   = aw_grant
        self.aw_qcnt    = aw_qcnt  = Signal(max=max(eff_quantum, 2), name="aw_qcnt")
        self.wr_aw_fire = [Signal(name=f"wr_aw_fire_{i}") for i in range(n)]

        wr_aw_done    = Signal(name="wr_aw_done")
        wr_w_done     = Signal(name="wr_w_done")
        wr_w_in_burst = Signal(name="wr_w_in_burst")
        wr_locked     = Signal()
        aw_allow      = Signal()
        w_allow       = Signal()

        aw_valids = [m.aw.valid for m in self.masters]
        w_valids  = [m.w.valid  for m in self.masters]
        wr_reqs   = []
        for i in range(n):
            req = Signal(name=f"wr_req_{i}")
            self.comb += req.eq(aw_valids[i] | w_valids[i])
            wr_reqs.append(req)

        aw_valids_arr = Array(aw_valids)
        w_valids_arr  = Array(w_valids)
        cur_aw_valid  = Signal()
        cur_w_valid   = Signal()
        other_wr_req, next_wr_grant = _make_rr_next(aw_grant, wr_reqs)

        aw_cases = {}
        w_cases  = {}
        for i, m in enumerate(self.masters):
            aw_cases[i] = [
                slave.aw.addr.eq(m.aw.addr),
                slave.aw.len.eq(m.aw.len),
                slave.aw.size.eq(m.aw.size),
                slave.aw.burst.eq(m.aw.burst),
                slave.aw.lock.eq(m.aw.lock),
                slave.aw.cache.eq(m.aw.cache),
                slave.aw.prot.eq(m.aw.prot),
                slave.aw.qos.eq(m.aw.qos),
            ]
            w_cases[i] = [
                slave.w.data.eq(m.w.data),
                slave.w.strb.eq(m.w.strb),
                slave.w.last.eq(m.w.last),
            ]
            self.comb += [
                m.aw.ready.eq(slave.aw.ready & aw_allow & (aw_grant == i)),
                m.w.ready.eq(slave.w.ready & w_allow & (aw_grant == i)),
                self.wr_aw_fire[i].eq(m.aw.valid & m.aw.ready),
            ]

        wr_aw_fire  = Signal()
        wr_w_fire   = Signal()
        wr_w_last   = Signal()
        wr_aw_fin   = Signal()
        wr_w_fin    = Signal()
        wr_pkt_done = Signal()

        self.comb += [
            wr_locked.eq(wr_aw_done | wr_w_done | wr_w_in_burst),
            aw_allow.eq(~wr_aw_done),
            w_allow.eq(~wr_w_done),
            cur_aw_valid.eq(aw_valids_arr[aw_grant]),
            cur_w_valid.eq(w_valids_arr[aw_grant]),
            Case(aw_grant, aw_cases),
            slave.aw.id.eq(aw_grant),
            slave.aw.region.eq(0),
            slave.aw.dest.eq(0),
            slave.aw.user.eq(0),
            slave.aw.valid.eq(cur_aw_valid & aw_allow),
            Case(aw_grant, w_cases),
            slave.w.id.eq(0),
            slave.w.dest.eq(0),
            slave.w.user.eq(0),
            slave.w.valid.eq(cur_w_valid & w_allow),
            wr_aw_fire.eq(slave.aw.valid & slave.aw.ready),
            wr_w_fire.eq(slave.w.valid & slave.w.ready),
            wr_w_last.eq(wr_w_fire & slave.w.last),
            wr_aw_fin.eq(wr_aw_done | wr_aw_fire),
            wr_w_fin.eq(wr_w_done | wr_w_last),
            wr_pkt_done.eq(wr_aw_fin & wr_w_fin),
        ]

        if eff_quantum <= 1:
            wr_rotate_on_done = [
                If(other_wr_req,
                    aw_grant.eq(next_wr_grant),
                ),
                aw_qcnt.eq(0),
            ]
        else:
            wr_rotate_on_done = [
                If(aw_qcnt >= (eff_quantum - 1),
                    If(other_wr_req,
                        aw_grant.eq(next_wr_grant),
                        aw_qcnt.eq(0),
                    ).Else(
                        aw_qcnt.eq(eff_quantum - 1),
                    )
                ).Else(
                    aw_qcnt.eq(aw_qcnt + 1),
                )
            ]

        sync += [
            If(wr_pkt_done,
                wr_aw_done.eq(0),
                wr_w_done.eq(0),
                wr_w_in_burst.eq(0),
                *wr_rotate_on_done,
            ).Elif(wr_locked | wr_aw_fire | wr_w_fire,
                If(wr_aw_fire,
                    wr_aw_done.eq(1),
                ),
                If(wr_w_last,
                    wr_w_done.eq(1),
                ),
                If(wr_w_fire & ~slave.w.last,
                    wr_w_in_burst.eq(1),
                ),
            ).Elif(~cur_aw_valid & ~cur_w_valid,
                If(other_wr_req,
                    aw_grant.eq(next_wr_grant),
                ),
                aw_qcnt.eq(0),
            )
        ]

        # ------------------------------------------------------------------
        # B Channel: Zero-FIFO Non-Blocking Direct BID Demux
        # ------------------------------------------------------------------
        b_readys   = Array([m.b.ready for m in self.masters])
        b_id_valid = Signal()
        b_id_idx   = Signal(max=grant_max)
        if n < (1 << slave_id_w):
            self.comb += [
                b_id_valid.eq(slave.b.id < n),
                b_id_idx.eq(Mux(b_id_valid, slave.b.id, 0)),
            ]
        else:
            self.comb += [
                b_id_valid.eq(1),
                b_id_idx.eq(slave.b.id),
            ]
        for i, m in enumerate(self.masters):
            self.comb += [
                m.b.valid.eq(slave.b.valid & (slave.b.id == i)),
                m.b.resp.eq(slave.b.resp),
                m.b.id.eq(0),
                m.b.dest.eq(0),
                m.b.user.eq(0),
            ]
        self.comb += slave.b.ready.eq(b_id_valid & b_readys[b_id_idx])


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

    Exposes `axi` (256-bit, 48-bit address, configurable `axi_id_width` 4 default / 1 rollback,
    AXI4 in the `ui` clock domain; address bounds checked by `MIGAXIAdapter`) and `mig_axi`
    (raw 256-bit/31-bit MIG slave interface). The MIG `c0_ddr4_aresetn` is released synchronously
    after `ui_clk_sync_rst`; `sys_rst` must come from an independent reset (`MIGCRG.mig_sys_rst`).
    Target assigns `mem_status = mig.make_mem_status()` at SoC top level to obtain
    `CSR_MEM_STATUS_BASE` / `mem_status_ready_read()`.
    """
    UI_CLK_FREQ = RK_XCKU5P_MIG_UI_CLK_FREQ

    def __init__(self, platform, *, clk200_i, sys_rst,
                 fabric_address_width   = 48,
                 mig_address_width      = 31,
                 axi_id_width           = RK_XCKU5P_MIG_DEFAULT_AXI_ID_WIDTH,
                 num_tracked_ids        = None,
                 error_resp             = RESP_DECERR,
                 max_outstanding_reads  = RK_XCKU5P_MIG_DEFAULT_MAX_OUTSTANDING_READS,
                 max_outstanding_writes = RK_XCKU5P_MIG_DEFAULT_MAX_OUTSTANDING_WRITES,
                 with_pins              = True,
                 with_ip_tcl            = True):
        if mig_address_width != 31:
            raise ValueError("RKXCKU5PMIG expects the 31-bit MIG AXI address width.")
        axi_id_width = _validate_axi_id_width(axi_id_width)
        if with_pins:
            add_rk_xcku5p_mig_pins(platform)
        if with_ip_tcl:
            add_rk_xcku5p_mig_ip_tcl(platform, axi_id_width=axi_id_width)

        self.platform = platform
        self.pads = pads = platform.request("c0_ddr4")
        if pads is None:
            raise ValueError("RKXCKU5PMIG requires the `c0_ddr4` platform extension.")

        self.clk200_i = clk200_i
        self.sys_rst  = sys_rst
        self.ui_clk_freq = self.UI_CLK_FREQ
        self.fabric_address_width = int(fabric_address_width)
        self.mig_address_width = int(mig_address_width)
        self.axi_id_width = axi_id_width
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
            id_width      = axi_id_width,
            version       = "axi4",
            clock_domain  = "ui",
        )
        mig_axi = AXIInterface(
            data_width    = 256,
            address_width = mig_address_width,
            id_width      = axi_id_width,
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
            num_tracked_ids        = 1 if axi_id_width == 1 else num_tracked_ids,
        )
        self.submodules.axi_adapter = adapter
        self.num_tracked_ids = adapter.num_tracked_ids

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
