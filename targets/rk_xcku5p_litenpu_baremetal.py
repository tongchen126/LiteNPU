#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# LiteNPU Bare-Metal FPGA SoC Target for the AliExpress RK-XCKU5P board (XCKU5P-FFVB676-2-I).
#
# Ported from LiteX-Boards `aliexpress_rk_xcku5p` (board platform reused unchanged).
#
# Pairs a 100 MHz VexRiscv + 32-bit DDR4 (2x MT40A512M16, 256-bit LiteDRAMNativePort) SoC with the
# parameterizable LiteNPU Output-Stationary Tile Engine, Strided Burst TensorDMA, On-Chip
# Synchronous Block-RAM Scratchpad, and optional asynchronous high-frequency `cd_npu`.
#
# Helpers prefixed with `_` are shared with `rk_xcku5p_litenpu_riscv_linux.py` and
# `rk_xcku5p_litenpu_pcie.py`.
#

import importlib.util
import math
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

from litex.gen import *

from litex_boards.platforms import aliexpress_rk_xcku5p

from litex.soc.integration.soc_core import *
from litex.soc.integration.builder import *

from litex.soc.cores.clock import *
from litex.soc.cores.dna import USDNA
from litex.soc.cores.gpio import GPIOIn
from litex.soc.cores.led import LedChaser
from litex.soc.cores.xadc import USPSystemMonitor

from litedram.core.controller import ControllerSettings
from litedram.modules import MT40A512M16
from litedram.phy import usddrphy

from litenpu.soc import add_litenpu, add_litenpu_jtag_cable, add_litenpu_sysmon_constants
from litenpu.targets._cdc_xdc import _install_npu_cdc_xdc

# Constants ----------------------------------------------------------------------------------------

# 1 GiB CPU-visible window at 0x40000000 (VexRiscv IO region starts at 0x80000000); the board has
# 2 GiB of DDR4 which the PCIe target exposes completely as device-local VRAM.
_MAIN_RAM_SIZE = 0x4000_0000

# `openFPGALoader` cable of the onboard FT2232 JTAG (exported as `LITENPU_JTAG_CABLE`).
_JTAG_CABLE = "ft2232"

# CRG ----------------------------------------------------------------------------------------------

class _CRG(LiteXModule):
    def __init__(self, platform, sys_clk_freq, npu_clk_freq=None, with_cdc_xdc=True):
        self.rst       = Signal()
        self.cd_sys    = ClockDomain()
        self.cd_sys4x  = ClockDomain()
        self.cd_pll4x  = ClockDomain()
        self.cd_idelay = ClockDomain()

        has_npu_cd = (
            npu_clk_freq is not None and
            float(npu_clk_freq) > 0.0 and
            int(round(float(npu_clk_freq))) != int(round(float(sys_clk_freq)))
        )
        self.has_npu_cd = has_npu_cd
        vivado_toolchain = hasattr(getattr(platform, "toolchain", None), "additional_xdc_commands")
        if has_npu_cd:
            self.cd_npu     = ClockDomain()
            self.cd_npu_raw = ClockDomain()

        # # #

        clk200 = platform.request("clk200")

        self.pll = pll = USPMMCM(speedgrade=-2)
        self.comb += pll.reset.eq(self.rst)
        pll.register_clkin(clk200, 200e6)
        # Ignore sys_clk to pll.clkin path created by SoC's rst.
        platform.add_false_path_constraints(self.cd_sys.clk, pll.clkin)

        # DDR4 clocks: `sys4x` and `sys` (divide-by-4) derived from a single PLL output.
        pll.create_clkout(self.cd_pll4x, sys_clk_freq*4, buf=None, with_reset=False)
        pll.create_clkout(self.cd_idelay, 500e6)
        self.specials += [
            Instance("BUFGCE_DIV",
                p_BUFGCE_DIVIDE = 4,
                i_CE = 1,
                i_I  = self.cd_pll4x.clk,
                o_O  = self.cd_sys.clk,
            ),
            Instance("BUFGCE",
                i_CE = 1,
                i_I  = self.cd_pll4x.clk,
                o_O  = self.cd_sys4x.clk,
            ),
        ]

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

        # Also releases `cd_sys` reset once IDELAYCTRL is ready.
        self.idelayctrl = USPIDELAYCTRL(cd_ref=self.cd_idelay, cd_sys=self.cd_sys)

# Board Helpers (shared with the RISC-V Linux and PCIe targets) ------------------------------------

def _add_ddr4(soc, platform, sys_clk_freq, l2_size=0):
    """Add the 32-bit DDR4 SDRAM and return its physical capacity in bytes (2 GiB)."""
    pads   = platform.request("ddram")
    module = MT40A512M16(sys_clk_freq, "1:4")
    soc.ddrphy = usddrphy.USPDDRPHY(
        pads             = pads,
        memtype          = "DDR4",
        sys_clk_freq     = sys_clk_freq,
        iodelay_clk_freq = 500e6,
    )
    # Tuned controller settings matching the XC7K70T targets: deeper unbuffered command queue,
    # longer read/write turnaround windows for mixed tensor DMA traffic, and refresh postponing.
    controller_settings = ControllerSettings(
        cmd_buffer_depth    = 16,
        cmd_buffer_buffered = False,
        read_time           = 128,
        write_time          = 64,
        refresh_postponing  = 4,
        with_auto_precharge = True,
    )
    # Wishbone L2 is disabled by default: TileEngine accesses DDR4 through dedicated 256-bit
    # LiteDRAMNativePorts, bypassing Wishbone L2 entirely.
    soc.add_sdram("sdram",
        phy                 = soc.ddrphy,
        module              = module,
        size                = _MAIN_RAM_SIZE,
        l2_cache_size       = l2_size,
        controller_settings = controller_settings,
    )
    return module.nbanks * module.nrows * module.ncols * (len(pads.dq) // 8)

def _add_sysmon(soc):
    """Add UltraScale+ SYSMONE4 as `xadc` (die temperature + VCCINT/VCCAUX/VCCBRAM telemetry)."""
    soc.xadc = USPSystemMonitor()
    add_litenpu_sysmon_constants(soc)

def _add_spi_flash(soc, sys_clk_freq):
    """Add the memory-mapped configuration SPI flash (MX25U51245G, clock/data via STARTUPE3)."""
    from litespi.modules     import MX25U51245G
    from litespi.opcodes     import SpiNorFlashOpCodes as Codes
    from litespi.phy.generic import LiteSPIXilinxUSPHY

    module  = MX25U51245G(Codes.READ_1_1_4_4B, program_cmd=Codes.PP_1_1_1_4B)  # No 1-1-4 page program.
    divisor = math.ceil(sys_clk_freq/20e6)
    divisor += divisor % 2
    soc.add_spi_flash(mode="4x",
        module      = module,
        phy         = LiteSPIXilinxUSPHY(module, default_divisor=divisor),
        with_master = True,
    )

def _add_board_io(soc, platform, sys_clk_freq, with_led_chaser=True, with_buttons=False):
    # Fan (on when high or floating): keep it always on.
    soc.comb += platform.request("fan").eq(1)

    if with_led_chaser:
        soc.leds = LedChaser(
            pads         = platform.request_all("user_led"),
            sys_clk_freq = sys_clk_freq,
        )

    if with_buttons:
        soc.buttons = GPIOIn(pads=platform.request_all("user_btn"))

# LiteNPUSoC ---------------------------------------------------------------------------------------

class LiteNPUSoC(SoCCore):
    def __init__(
        self,
        toolchain        = "vivado",
        sys_clk_freq     = 100e6,
        npu_clk_freq     = None,
        with_cdc_xdc     = True,
        num_cores        = 1,
        litenpu_mode     = "auto",
        features         = "CNN",
        tile_m           = 32,
        tile_n           = 32,
        tile_k           = 32,
        simd_k           = 16,
        lanes_n          = 16,
        dma_fifo_depth   = 64,
        onchip_arena_kb  = 128,
        phys_addr_width  = 48,
        w4_dsp_lanes           = 16,
        small_ram_style        = "block",
        norm_max_row_bytes     = 4096,
        resize_max_pixel_bytes = 1024,
        with_litenpu_irq       = False,
        with_dna         = False,
        with_xadc        = True,
        with_led_chaser  = True,
        with_buttons     = False,
        with_spi_flash   = False,
        with_sdcard      = False,
        with_spi_sdcard  = False,
        **kwargs,
    ):
        if isinstance(num_cores, bool) or not (1 <= int(num_cores) <= 8):
            raise ValueError(f"Unsupported num_cores={num_cores}; expected 1..8.")
        num_cores = int(num_cores)
        if with_sdcard and with_spi_sdcard:
            raise ValueError("`with_sdcard` and `with_spi_sdcard` are mutually exclusive.")

        platform     = aliexpress_rk_xcku5p.Platform(toolchain=toolchain)
        eff_npu_freq = float(npu_clk_freq) if npu_clk_freq else float(sys_clk_freq)

        # CRG --------------------------------------------------------------------------------------
        self.crg = _CRG(platform, sys_clk_freq, npu_clk_freq=npu_clk_freq, with_cdc_xdc=with_cdc_xdc)
        npu_cd   = "npu" if self.crg.has_npu_cd else "sys"

        # SoCCore ----------------------------------------------------------------------------------
        kwargs.setdefault("uart_name", "serial")
        npu_tag = f" NPU-{eff_npu_freq/1e6:.1f}MHz" if self.crg.has_npu_cd else ""
        kwargs.setdefault(
            "ident",
            f"LiteNPU SoC on RK-XCKU5P ({sys_clk_freq/1e6:.1f}MHz DDR4-32b{npu_tag})",
        )
        SoCCore.__init__(
            self,
            platform,
            sys_clk_freq,
            **kwargs,
        )
        add_litenpu_jtag_cable(self, _JTAG_CABLE)

        # SYSMONE4 (Enabled by default for live die temperature & VCCINT telemetry) ----------------
        if with_xadc:
            _add_sysmon(self)

        # DNA --------------------------------------------------------------------------------------
        if with_dna:
            self.dna = USDNA()
            self.dna.add_timing_constraints(platform, sys_clk_freq, self.crg.cd_sys.clk)

        # DDR4 SDRAM -------------------------------------------------------------------------------
        if not self.integrated_main_ram_size:
            _add_ddr4(self, platform, sys_clk_freq, l2_size=kwargs.get("l2_size", 0))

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
            _add_spi_flash(self, sys_clk_freq)

        # SDCard -----------------------------------------------------------------------------------
        if with_sdcard:
            self.add_sdcard()
        if with_spi_sdcard:
            self.add_spi_sdcard()

        # Fan, LEDs & Buttons ----------------------------------------------------------------------
        _add_board_io(self, platform, sys_clk_freq,
            with_led_chaser = with_led_chaser,
            with_buttons    = with_buttons,
        )

# Build --------------------------------------------------------------------------------------------

def main():
    from litex.build.parser import LiteXArgumentParser
    parser = LiteXArgumentParser(platform=aliexpress_rk_xcku5p.Platform, description="LiteNPU Bare-Metal SoC on RK-XCKU5P.")
    parser.add_target_argument("--sys-clk-freq",           default=100e6, type=float,                                   help="System clock frequency.")
    parser.add_target_argument("--npu-clk-freq",           default=None, type=float,                                    help="Optional independent TileEngine clock frequency in Hz (0 or sys-clk-freq = synchronous).")
    parser.add_target_argument("--no-cdc-xdc",             action="store_false", dest="with_cdc_xdc",                   help="Disable Phase 1 CDC XDC constraints (Vivado, async NPU clock; enabled by default).")
    parser.add_target_argument("--num-cores",              default=1, type=int,                                         help="Number of independent LiteNPUCore instances (1..8).")
    parser.add_target_argument("--litenpu-mode",           default="auto", choices=["auto", "native", "wishbone"],      help="LiteNPU TensorDMA backend mode.")
    parser.add_target_argument("--features",               default="CNN", type=str,                                     help="LiteNPU HWFeature expression (e.g. CNN, CORE_BASE, FULL).")
    parser.add_target_argument("--tile-m",                 default=32, type=int,                                        help="TileEngine output-stationary M tile height.")
    parser.add_target_argument("--tile-n",                 default=32, type=int,                                        help="TileEngine output-stationary N tile width (multiple of 32 in native mode).")
    parser.add_target_argument("--tile-k",                 default=32, type=int,                                        help="TileEngine reduction K sub-tile depth (multiple of 32 in native mode).")
    parser.add_target_argument("--simd-k",                 default=16, type=int,                                        help="SIMD INT8 dot-product width per PE lane.")
    parser.add_target_argument("--lanes-n",                default=16, type=int,                                        help="Number of parallel output-channel PE lanes.")
    parser.add_target_argument("--dma-fifo-depth",         default=64, type=int,                                        help="TensorDMA read/write stream FIFO depth.")
    parser.add_target_argument("--onchip-arena-kb",        default=128, type=int,                                       help="LiteNPU on-chip Block-RAM activation scratchpad in KiB.")
    parser.add_target_argument("--phys-addr-width",        default=48, type=int,                                        help="Physical DMA byte address width in bits (32..64).")
    parser.add_target_argument("--w4-dsp-lanes",           default="16", type=str,                                      help="High-half W4A8 DSP lane count ('auto' or 0..lanes_n).")
    parser.add_target_argument("--small-ram-style",        default="block", choices=["auto", "block", "distributed"],   help="Synthesis ram_style for small <=2-port synchronous RAMs.")
    parser.add_target_argument("--norm-max-row-bytes",     default=4096, type=int,                                      help="NormReduceEngine maximum row buffer size in bytes.")
    parser.add_target_argument("--resize-max-pixel-bytes", default=1024, type=int,                                      help="DMA2DOpEngine RESIZE_NN maximum pixel buffer size in bytes.")
    parser.add_target_argument("--with-litenpu-irq",       action="store_true",                                         help="Attach LiteNPU completion IRQ.")
    parser.add_target_argument("--with-dna",               action="store_true",                                         help="Enable UltraScale+ DNA.")
    parser.add_target_argument("--with-xadc",              action="store_true",                                         help="Enable UltraScale+ SYSMONE4 (enabled by default).")
    parser.add_target_argument("--without-xadc",           action="store_true",                                         help="Disable UltraScale+ SYSMONE4.")
    parser.add_target_argument("--with-buttons",           action="store_true",                                         help="Enable user buttons as GPIO inputs.")
    parser.add_target_argument("--with-spi-flash",         action="store_true",                                         help="Enable memory-mapped SPI Flash (MX25U51245G).")
    sdopts = parser.target_group.add_mutually_exclusive_group()
    sdopts.add_argument("--with-sdcard",                   action="store_true",                                         help="Enable SDCard support.")
    sdopts.add_argument("--with-spi-sdcard",               action="store_true",                                         help="Enable SPI-mode SDCard support.")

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
        with_buttons           = args.with_buttons,
        with_spi_flash         = args.with_spi_flash,
        with_sdcard            = args.with_sdcard,
        with_spi_sdcard        = args.with_spi_sdcard,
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
