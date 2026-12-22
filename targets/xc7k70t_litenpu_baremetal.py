#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# LiteNPU Bare-Metal FPGA SoC Target for HyVision System HVS PCIe-OPT01 REV.F (XC7K70T-FBG676-1).
#
# Pairs a 100 MHz VexRiscv + 32-bit DDR2-800 (128-bit LiteDRAMNativePort) SoC with the
# parameterizable LiteNPU Output-Stationary Tile Engine, Strided Burst TensorDMA, On-Chip
# Synchronous Block-RAM Scratchpad, and optional asynchronous high-frequency `cd_npu` (Unit U7).
#

import importlib.util
import os
import sys

_LITENPU_ROOT   = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_LITEX_TEST_DIR = os.path.abspath(os.path.join(_LITENPU_ROOT, ".."))
if _LITEX_TEST_DIR not in sys.path:
    sys.path.insert(0, _LITEX_TEST_DIR)
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu", os.path.join(_LITENPU_ROOT, "__init__.py"), submodule_search_locations=[_LITENPU_ROOT]
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["litenpu"] = _mod
    _spec.loader.exec_module(_mod)

from migen import *

from litex.gen import *

from litex.build.generic_platform import Pins, IOStandard, Subsignal, Misc

from litex_boards.platforms import hyvision_pcie_opt01_revf

from litex.soc.integration.soc import *
from litex.soc.integration.builder import *

from litex.soc.cores.clock import *
from litex.soc.cores.dna import S7DNA
from litex.soc.cores.gpio import GPIOIn
from litex.soc.cores.led import LedChaser
from litex.soc.cores.xadc import S7SystemMonitor

from litedram.common import PHYPadsReducer
from litedram.core.controller import ControllerSettings
from litedram.modules import K4T1G164QGBCE7
from litedram.phy import s7ddrphy

from litenpu.soc import add_litenpu, add_litenpu_jtag_cable, add_litenpu_sysmon_constants
from litenpu.targets._cdc_xdc import _install_npu_cdc_xdc

# Constants ----------------------------------------------------------------------------------------

# `openFPGALoader` cable of the external Digilent-compatible JTAG probe (exported as `LITENPU_JTAG_CABLE`).
_JTAG_CABLE = "digilent_hs2"

# CRG ----------------------------------------------------------------------------------------------

class _CRG(LiteXModule):
    def __init__(self, platform, sys_clk_freq, npu_clk_freq=None, with_cdc_xdc=True):
        self.rst          = Signal()
        self.cd_sys       = ClockDomain()
        self.cd_sys2x     = ClockDomain()
        self.cd_sys2x_dqs = ClockDomain()
        self.cd_idelay    = ClockDomain()

        has_npu_cd = (
            npu_clk_freq is not None and
            int(round(float(npu_clk_freq))) != int(round(float(sys_clk_freq)))
        )
        self.has_npu_cd = has_npu_cd
        vivado_toolchain = hasattr(getattr(platform, "toolchain", None), "additional_xdc_commands")
        if has_npu_cd:
            self.cd_npu     = ClockDomain()
            self.cd_npu_raw = ClockDomain()

        # # #

        clk200 = platform.request("clk200")

        self.pll = pll = S7MMCM(speedgrade=-1)
        self.comb += pll.reset.eq(self.rst)
        pll.register_clkin(clk200, 200e6)
        pll.create_clkout(self.cd_sys,       sys_clk_freq, margin=1e-3)
        pll.create_clkout(self.cd_sys2x,     2 * sys_clk_freq, margin=1e-3)
        pll.create_clkout(self.cd_sys2x_dqs, 2 * sys_clk_freq, phase=90, margin=1e-3)
        pll.create_clkout(self.cd_idelay,    200e6, margin=1e-3)
        platform.add_false_path_constraints(self.cd_sys.clk, pll.clkin)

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
                # Phase 1 CDC surface: Gray counters and hold buses are constrained explicitly
                # (see ``_install_npu_cdc_xdc`` in `_cdc_xdc.py`) instead of a coarse sys<->npu clock group.
                platform.add_false_path_constraints(self.cd_npu_raw.clk, pll.clkin)
                _install_npu_cdc_xdc(platform, sys_clk_freq, float(npu_clk_freq))
            else:
                platform.add_false_path_constraints(self.cd_sys.clk, self.cd_npu_raw.clk)
                platform.add_false_path_constraints(self.cd_npu_raw.clk, pll.clkin)

        self.idelayctrl = S7IDELAYCTRL(self.cd_idelay)

# LiteNPUSoC ---------------------------------------------------------------------------------------

class LiteNPUSoC(SoCCore):
    def __init__(
        self,
        toolchain        = "vivado",
        sys_clk_freq     = 100e6,
        npu_clk_freq     = None,
        with_cdc_xdc     = True,
        ddram_width      = 32,
        num_cores        = 1,
        litenpu_mode     = "auto",
        features         = "CNN",
        tile_m           = 16,
        tile_n           = 16,
        tile_k           = 16,
        simd_k           = 8,
        lanes_n          = 8,
        dma_fifo_depth   = 32,
        onchip_arena_kb  = 64,
        phys_addr_width  = 48,
        w4_dsp_lanes           = 8,
        small_ram_style        = "block",
        norm_max_row_bytes     = 4096,
        resize_max_pixel_bytes = 1024,
        with_litenpu_irq       = False,
        with_dna         = False,
        with_xadc        = True,
        with_led_chaser  = True,
        with_switches    = False,
        with_spi_flash   = False,
        **kwargs,
    ):
        if ddram_width not in (16, 32):
            raise ValueError(f"Unsupported ddram_width={ddram_width}; expected 16 or 32.")
        if isinstance(num_cores, bool) or not (1 <= int(num_cores) <= 8):
            raise ValueError(f"Unsupported num_cores={num_cores}; expected 1..8.")
        num_cores = int(num_cores)

        platform     = hyvision_pcie_opt01_revf.Platform(toolchain=toolchain)
        # Board resources not present in upstream `litex-boards` platform:
        # - J7 pins 37/38 (DTX/DRX) double as a 3.3 V, 115200 8N1 console.
        # - Second DDR2 chip CS#/ODT (AB12/AA12) for 256 MiB 32-bit mode (upstream only wires chip 0).
        # - Single-bit SPI flash for `--with-spi-flash` (upstream only exposes `spiflash2x`).
        platform.add_extension([
            ("serial", 0,
                Subsignal("tx", Pins("T19"), IOStandard("LVCMOS33")),
                Subsignal("rx", Pins("U19"), IOStandard("LVCMOS33")),
            ),
            ("ddram_chip1", 0,
                Subsignal("cs_n", Pins("AB12"), IOStandard("SSTL18_II")),
                Subsignal("odt",  Pins("AA12"), IOStandard("SSTL18_II")),
                Misc("SLEW=FAST"),
            ),
            ("spiflash", 0,
                Subsignal("cs_n", Pins("C23")),
                Subsignal("mosi", Pins("B24")),
                Subsignal("miso", Pins("A25")),
                IOStandard("LVCMOS33"),
            ),
        ])
        eff_npu_freq = float(npu_clk_freq) if npu_clk_freq is not None else float(sys_clk_freq)

        # CRG --------------------------------------------------------------------------------------
        self.crg = _CRG(platform, sys_clk_freq, npu_clk_freq=npu_clk_freq, with_cdc_xdc=with_cdc_xdc)
        npu_cd   = "npu" if self.crg.has_npu_cd else "sys"

        # SoCCore ----------------------------------------------------------------------------------
        kwargs.setdefault("uart_name", "serial")
        npu_tag = f" NPU-{eff_npu_freq/1e6:.1f}MHz" if self.crg.has_npu_cd else ""
        kwargs.setdefault(
            "ident",
            f"LiteNPU SoC on XC7K70T ({sys_clk_freq/1e6:.1f}MHz DDR2-{ddram_width}b{npu_tag})",
        )
        SoCCore.__init__(
            self,
            platform,
            sys_clk_freq,
            **kwargs,
        )
        add_litenpu_jtag_cable(self, _JTAG_CABLE)

        # XADC (Enabled by default for live die temperature & VCCINT telemetry) -------------------
        if with_xadc:
            self.xadc = S7SystemMonitor()
            add_litenpu_sysmon_constants(self)

        # DNA --------------------------------------------------------------------------------------
        if with_dna:
            self.dna = S7DNA()
            self.dna.add_timing_constraints(platform, sys_clk_freq, self.crg.cd_sys.clk)

        # DDR2 SDRAM (High-Bandwidth Tuned Controller) ---------------------------------------------
        if not self.integrated_main_ram_size:
            ddram_pads = platform.request("ddram")
            chip1_pads = platform.request("ddram_chip1")
            if ddram_width == 16:
                phy_pads = PHYPadsReducer(ddram_pads, [0, 1])
            else:
                phy_pads = ddram_pads

            self.ddrphy = s7ddrphy.K7DDRPHY(
                pads         = phy_pads,
                memtype      = "DDR2",
                nphases      = 2,
                sys_clk_freq = sys_clk_freq,
            )

            controller_settings = ControllerSettings(
                cmd_buffer_depth    = 16,
                cmd_buffer_buffered = False,
                read_time           = 128,
                write_time          = 64,
                refresh_postponing  = 4,
                with_auto_precharge = True,
            )

            # Disable Wishbone L2 cache by default (`l2_size=0`, overridable via `--l2-size`):
            # TileEngine accesses DDR2 through dedicated 128-bit LiteDRAMNativePorts (bypassing
            # Wishbone L2), while VexRiscv already includes 4 KiB L1 I$/D$; disabling Wishbone L2
            # eliminates L2 cache-flush overhead, avoids write-allocate thrashing on large im2col
            # buffers, saves 9 BRAM36 tiles, and improves 100 MHz timing slack.
            self.add_sdram(
                "sdram",
                phy                    = self.ddrphy,
                module                 = K4T1G164QGBCE7(sys_clk_freq, "1:2", speedgrade="800"),
                l2_cache_size          = kwargs.get("l2_size", 0),
                l2_cache_bursting      = True,
                l2_cache_refill_bypass = True,
                controller_settings    = controller_settings,
            )

            if ddram_width == 16:
                self.comb += [
                    chip1_pads.cs_n.eq(1),
                    chip1_pads.odt.eq(0),
                ]
            else:
                ck_rst   = ResetSignal("sys") | self.ddrphy._rst.storage
                cdly_rst = self.ddrphy._cdly_rst.wr_stb | self.ddrphy._rst.storage
                cdly_inc = self.ddrphy._cdly_inc.wr_stb
                for sig_name in ("cs_n", "odt"):
                    pad = getattr(chip1_pads, sig_name)
                    p0  = getattr(self.ddrphy.dfi.phases[0], sig_name)[0]
                    p1  = getattr(self.ddrphy.dfi.phases[1], sig_name)[0]
                    oq  = Signal()
                    self.specials += Instance(
                        "OSERDESE2",
                        p_SERDES_MODE    = "MASTER",
                        p_DATA_WIDTH     = 4,
                        p_TRISTATE_WIDTH = 1,
                        p_DATA_RATE_OQ   = "DDR",
                        p_DATA_RATE_TQ   = "BUF",
                        i_RST            = ck_rst,
                        i_CLK            = ClockSignal("sys2x"),
                        i_CLKDIV         = ClockSignal("sys"),
                        i_D1             = p0,
                        i_D2             = p0,
                        i_D3             = p1,
                        i_D4             = p1,
                        i_D5             = 0,
                        i_D6             = 0,
                        i_D7             = 0,
                        i_D8             = 0,
                        i_OCE            = 1,
                        o_OQ             = oq,
                    )
                    self.specials += Instance(
                        "ODELAYE2",
                        p_SIGNAL_PATTERN        = "DATA",
                        p_DELAY_SRC             = "ODATAIN",
                        p_CINVCTRL_SEL          = "FALSE",
                        p_HIGH_PERFORMANCE_MODE = "TRUE",
                        p_PIPE_SEL              = "FALSE",
                        p_REFCLK_FREQUENCY      = 200.0,
                        p_ODELAY_TYPE           = "VARIABLE",
                        p_ODELAY_VALUE          = 0,
                        i_C                     = ClockSignal("sys"),
                        i_LD                    = cdly_rst,
                        i_LDPIPEEN              = 0,
                        i_CE                    = cdly_inc,
                        i_INC                   = 1,
                        o_ODATAIN               = oq,
                        o_DATAOUT               = pad,
                    )

        # LiteNPU Hardware Tile Engine(s) + Strided TensorDMA + On-Chip Scratchpad -----------------
        self.litenpu_cores = []
        for core_idx in range(num_cores):
            core_name = "litenpu" if core_idx == 0 else f"litenpu{core_idx}"
            core = add_litenpu(
                self,
                name            = core_name,
                mode            = litenpu_mode,
                features        = features,
                tile_m          = tile_m,
                tile_n          = tile_n,
                tile_k          = tile_k,
                simd_k          = simd_k,
                lanes_n         = lanes_n,
                fifo_depth      = dma_fifo_depth,
                onchip_arena_kb = onchip_arena_kb,
                phys_addr_width = phys_addr_width,
                clock_domain    = npu_cd,
                npu_clk_freq    = eff_npu_freq,
                with_irq        = with_litenpu_irq,
                w4_dsp_lanes           = w4_dsp_lanes,
                small_ram_style        = small_ram_style,
                norm_max_row_bytes     = norm_max_row_bytes,
                resize_max_pixel_bytes = resize_max_pixel_bytes,
            )
            self.litenpu_cores.append(core)
        self.litenpu = self.litenpu_cores[0]
        self.add_constant("LITENPU_NUM_CORES", num_cores)

        # SPI Flash --------------------------------------------------------------------------------
        if with_spi_flash:
            from litespi.modules import N25Q064A
            from litespi.opcodes import SpiNorFlashOpCodes as Codes
            self.add_spi_flash(mode="1x", module=N25Q064A(Codes.READ_1_1_1))

        # Leds -------------------------------------------------------------------------------------
        if with_led_chaser:
            self.leds = LedChaser(
                pads         = platform.request_all("user_led"),
                sys_clk_freq = sys_clk_freq,
            )

        # Switches ---------------------------------------------------------------------------------
        if with_switches:
            self.switches = GPIOIn(pads=platform.request_all("user_sw"))

# Build --------------------------------------------------------------------------------------------

def main():
    from litex.build.parser import LiteXArgumentParser
    parser = LiteXArgumentParser(platform=hyvision_pcie_opt01_revf.Platform, description="LiteNPU Bare-Metal SoC on XC7K70T (HyVision PCIe-OPT01 REV.F).")
    parser.add_target_argument("--sys-clk-freq",           default=100e6, type=float,                                   help="System clock frequency.")
    parser.add_target_argument("--npu-clk-freq",           default=None, type=float,                                    help="Optional independent TileEngine clock frequency in Hz.")
    parser.add_target_argument("--no-cdc-xdc",             action="store_false", dest="with_cdc_xdc",                   help="Disable Phase 1 CDC XDC constraints (Vivado, async NPU clock; enabled by default).")
    parser.add_target_argument("--ddram-width",            default=32, type=int, choices=[16, 32],                      help="DDR2 data width in bits (16=128MB, 32=256MB).")
    parser.add_target_argument("--num-cores",              default=1, type=int,                                         help="Number of independent LiteNPUCore instances (1..8).")
    parser.add_target_argument("--litenpu-mode",           default="auto", choices=["auto", "native", "wishbone"],      help="LiteNPU TensorDMA backend mode.")
    parser.add_target_argument("--features",               default="CNN", type=str,                                     help="LiteNPU HWFeature expression (e.g. CNN, CORE_BASE, FULL).")
    parser.add_target_argument("--tile-m",                 default=16, type=int,                                        help="TileEngine output-stationary M tile height.")
    parser.add_target_argument("--tile-n",                 default=16, type=int,                                        help="TileEngine output-stationary N tile width.")
    parser.add_target_argument("--tile-k",                 default=16, type=int,                                        help="TileEngine reduction K sub-tile depth.")
    parser.add_target_argument("--simd-k",                 default=8, type=int,                                         help="SIMD INT8 dot-product width per PE lane.")
    parser.add_target_argument("--lanes-n",                default=8, type=int,                                         help="Number of parallel output-channel PE lanes.")
    parser.add_target_argument("--dma-fifo-depth",         default=32, type=int,                                        help="TensorDMA read/write stream FIFO depth.")
    parser.add_target_argument("--onchip-arena-kb",        default=64, type=int,                                        help="LiteNPU on-chip Block-RAM activation scratchpad in KiB.")
    parser.add_target_argument("--phys-addr-width",        default=48, type=int,                                        help="Physical DMA byte address width in bits (32..64).")
    parser.add_target_argument("--w4-dsp-lanes",           default="8", type=str,                                       help="High-half W4A8 DSP lane count ('auto' or 0..lanes_n).")
    parser.add_target_argument("--small-ram-style",        default="block", choices=["auto", "block", "distributed"],   help="Synthesis ram_style for small <=2-port synchronous RAMs.")
    parser.add_target_argument("--norm-max-row-bytes",     default=4096, type=int,                                      help="NormReduceEngine maximum row buffer size in bytes.")
    parser.add_target_argument("--resize-max-pixel-bytes", default=1024, type=int,                                      help="DMA2DOpEngine RESIZE_NN maximum pixel buffer size in bytes.")
    parser.add_target_argument("--with-litenpu-irq",       action="store_true",                                         help="Attach LiteNPU completion IRQ.")
    parser.add_target_argument("--with-dna",               action="store_true",                                         help="Enable 7-Series DNA.")
    parser.add_target_argument("--with-xadc",              action="store_true",                                         help="Enable 7-Series XADC (enabled by default).")
    parser.add_target_argument("--without-xadc",           action="store_true",                                         help="Disable 7-Series XADC.")
    parser.add_target_argument("--with-switches",          action="store_true",                                         help="Enable DIP switches (SW1/SW2).")
    parser.add_target_argument("--with-spi-flash",         action="store_true",                                         help="Enable memory-mapped SPI Flash (N25Q064A).")

    parser.set_defaults(
        with_cdc_xdc                         = True,
        uart_name                            = "serial",
        l2_size                              = 0,
        vivado_opt_directive                 = "Explore",
        vivado_place_directive               = "Explore",
        vivado_post_place_phys_opt_directive = "Explore",
        vivado_route_directive               = "Explore",
        vivado_post_route_phys_opt_directive = "Explore",
    )
    args = parser.parse_args()

    soc = LiteNPUSoC(
        toolchain              = args.toolchain,
        sys_clk_freq           = args.sys_clk_freq,
        npu_clk_freq           = args.npu_clk_freq,
        with_cdc_xdc           = args.with_cdc_xdc,
        ddram_width            = args.ddram_width,
        num_cores              = args.num_cores,
        litenpu_mode           = args.litenpu_mode,
        features               = args.features,
        tile_m                 = args.tile_m,
        tile_n                 = args.tile_n,
        tile_k                 = args.tile_k,
        simd_k                 = args.simd_k,
        lanes_n                = args.lanes_n,
        dma_fifo_depth         = args.dma_fifo_depth,
        onchip_arena_kb        = args.onchip_arena_kb,
        phys_addr_width        = args.phys_addr_width,
        w4_dsp_lanes           = args.w4_dsp_lanes,
        small_ram_style        = args.small_ram_style,
        norm_max_row_bytes     = args.norm_max_row_bytes,
        resize_max_pixel_bytes = args.resize_max_pixel_bytes,
        with_litenpu_irq       = args.with_litenpu_irq,
        with_dna               = args.with_dna,
        with_xadc              = (not args.without_xadc),
        with_switches          = args.with_switches,
        with_spi_flash         = args.with_spi_flash,
        **parser.soc_argdict,
    )
    builder = Builder(soc, **parser.builder_argdict)
    if args.build:
        builder.build(**parser.toolchain_argdict)

    if args.load:
        prog = soc.platform.create_programmer()
        prog.load_bitstream(builder.get_bitstream_filename(mode="sram"))


if __name__ == "__main__":
    main()
