#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# LiteNPU PCIe Gen3/Gen2 x4 FPGA Accelerator SoC Target for the AliExpress RK-XCKU5P board
# (XCKU5P-FFVB676-2-I).
#
# Architecture:
#   - Offline-Safe Clocking (`_CRG`): Drives `cd_sys` (100 MHz), DDR4 (`cd_sys4x`, `cd_idelay`
#     500 MHz), and asynchronous `cd_npu` (default 125.0 MHz) from onboard `clk200`
#     (`USPMMCM(speedgrade=-2)`), so the board boots, calibrates 32-bit DDR4 (2 GiB), and passes its
#     onboard 0-ULP `CommandRing v2` self-test even before PCIe slot enumeration.
#   - Minimal Cacheless Boot Micro-Core (`VexRiscv_Min`, `l2_size=0`, serial UART 115200): Executes
#     auto-compiled `software/pcie_boot_rom/` directly from BRAM `integrated_rom` at power-up /
#     JTAG `--load` (calibrates DDR4, runs 0-ULP `CommandRing v2` self-test, clears all CSR/MSI
#     state, logs SYSMON die temp/VCCINT, and idles passively for Host PCIe takeover).
#   - Host PCIe Subsystem (`USPPCIEPHY`, 128-bit, 1 MiB BAR0 32-bit CSR MMIO + 128-bit
#     `LitePCIeDMA` bridged to dedicated `LiteDRAMNativePort`s via 64-bit `VRAMDMABridge`, plus
#     `MSIPulseRearmAdapter` wiring `LiteNPUCore.irq` into `LitePCIeMSI`). The BAR0 CSR map is
#     identical to `xc7k70t_litenpu_pcie.py` so the same kernel driver / userspace backend is used.
#

import importlib.util
import os
import subprocess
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

from litex.soc.integration.soc import *
from litex.soc.integration.builder import *
from litex.soc.integration.common import get_mem_data
from litex.soc.integration.soc_core import SoCCore

from litepcie.phy.usppciephy import USPPCIEPHY
from litepcie.software import generate_litepcie_software

from litenpu.soc import MSIPulseRearmAdapter, VRAMDMABridge, add_litenpu
from litenpu.targets.rk_xcku5p_litenpu_baremetal import (
    _CRG,
    _add_board_io,
    _add_ddr4,
    _add_spi_flash,
    _add_sysmon,
)

from litex.soc.cores.dna import USDNA

# LiteNPUPCIeSoC -----------------------------------------------------------------------------------

class LiteNPUPCIeSoC(SoCCore):
    # BAR0 CSR map pinned by `driver/kernel/bus/npu_pci.c` (identical to `xc7k70t_litenpu_pcie.py`).
    csr_map = {
        "ctrl":           0,   # 0x0000
        "ddrphy":         1,   # 0x0800
        "identifier_mem": 2,   # 0x1000
        "leds":           3,   # 0x1800
        "litenpu":        4,   # 0x2000
        "pcie_dma0":      5,   # 0x2800
        "pcie_msi":       6,   # 0x3000
        "pcie_phy":       7,   # 0x3800
        "sdram":          8,   # 0x4000
        "timer0":         9,   # 0x4800
        "uart":           10,  # 0x5000
        "vram_dma":       11,  # 0x5800
        "xadc":           12,  # 0x6000
        "dna":            13,  # 0x6800
        "buttons":        14,  # 0x7000
        "spiflash":       15,  # 0x7800
        "litenpu1":       16,  # 0x8000
        "litenpu2":       17,  # 0x8800
        "litenpu3":       18,  # 0x9000
        "litenpu4":       19,  # 0x9800
        "litenpu5":       20,  # 0xA000
        "litenpu6":       21,  # 0xA800
        "litenpu7":       22,  # 0xB000
    }

    def __init__(
        self,
        toolchain            = "vivado",
        sys_clk_freq         = 100e6,
        npu_clk_freq         = 125e6,
        pcie_speed           = "gen3",
        pcie_dma_addr_width  = 64,
        dma_buffering_depth  = 1024,
        max_pending_requests = 8,
        msi_rearm_cycles     = 100000,
        num_cores            = 1,
        features             = "CNN",
        tile_m               = 16,
        tile_n               = 32,
        tile_k               = 32,
        simd_k               = 8,
        lanes_n              = 8,
        dma_fifo_depth       = 32,
        onchip_arena_kb      = 64,
        phys_addr_width      = 48,
        w4_dsp_lanes           = 8,
        small_ram_style        = "block",
        norm_max_row_bytes     = 4096,
        resize_max_pixel_bytes = 1024,
        with_standard_bios     = False,
        with_dna             = False,
        with_xadc            = True,
        with_led_chaser      = True,
        with_buttons         = False,
        with_spi_flash       = False,
        **kwargs,
    ):
        if pcie_speed not in ("gen2", "gen3"):
            raise ValueError(f"Unsupported pcie_speed={pcie_speed!r}; expected 'gen2' or 'gen3'.")
        if pcie_dma_addr_width not in (32, 64):
            raise ValueError(f"Unsupported pcie_dma_addr_width={pcie_dma_addr_width}; expected 32 or 64.")
        if isinstance(num_cores, bool) or not (1 <= int(num_cores) <= 8):
            raise ValueError(f"Unsupported num_cores={num_cores}; expected integer in 1..8.")
        num_cores = int(num_cores)

        platform = aliexpress_rk_xcku5p.Platform(toolchain=toolchain)
        self.with_std_bios = bool(with_standard_bios)

        # CRG (Offline-Safe Onboard `clk200` MMCM) -------------------------------------------------
        self.crg     = _CRG(platform, sys_clk_freq, npu_clk_freq=npu_clk_freq)
        eff_npu_freq = float(npu_clk_freq) if self.crg.has_npu_cd else float(sys_clk_freq)
        npu_cd       = "npu" if self.crg.has_npu_cd else "sys"

        # Minimal Cacheless Boot Micro-Core --------------------------------------------------------
        kwargs.setdefault("cpu_type",             "vexriscv")
        kwargs.setdefault("cpu_variant",          "minimal")
        kwargs.setdefault("uart_name",            "serial")
        kwargs.setdefault("uart_baudrate",        115200)
        kwargs.setdefault("csr_data_width",       32)
        kwargs.setdefault("l2_size",              0)
        kwargs.setdefault("integrated_rom_size",  0x10000)
        kwargs.setdefault("integrated_sram_size", 0x2000)
        kwargs.setdefault("bus_arbiter",          "transaction")
        npu_tag = f" NPU-{eff_npu_freq/1e6:.1f}MHz" if self.crg.has_npu_cd else ""
        kwargs.setdefault(
            "ident",
            f"LiteNPU PCIe {pcie_speed.capitalize()}x4 SoC on RK-XCKU5P ({sys_clk_freq/1e6:.1f}MHz DDR4-32b{npu_tag})",
        )
        SoCCore.__init__(
            self,
            platform,
            sys_clk_freq,
            **kwargs,
        )

        # SYSMONE4 (Enabled by default for live die temperature & VCCINT telemetry) ---------------
        if with_xadc:
            _add_sysmon(self)

        # DNA --------------------------------------------------------------------------------------
        if with_dna:
            self.dna = USDNA()
            self.dna.add_timing_constraints(platform, sys_clk_freq, self.crg.cd_sys.clk)

        # 32-bit DDR4 SDRAM (2 GiB Device-Local VRAM) ----------------------------------------------
        if self.integrated_main_ram_size:
            raise ValueError("LiteNPUPCIeSoC requires external DDR4 SDRAM (`integrated_main_ram_size == 0`).")
        vram_bytes = _add_ddr4(self, platform, sys_clk_freq, l2_size=kwargs.get("l2_size", 0))

        # LiteNPU Hardware Tile Engine(s) + Strided TensorDMA + On-Chip Scratchpad -----------------
        msis = {}
        for core_idx in range(num_cores):
            core_name = "litenpu" if core_idx == 0 else f"litenpu{core_idx}"
            msi_name  = "litenpu_msi" if core_idx == 0 else f"litenpu_msi{core_idx}"
            core = add_litenpu(
                self,
                name                = core_name,
                mode                = "native",
                mem_is_device_local = True,
                vram_bytes          = vram_bytes,
                features            = features,
                tile_m              = tile_m,
                tile_n              = tile_n,
                tile_k              = tile_k,
                simd_k              = simd_k,
                lanes_n             = lanes_n,
                fifo_depth          = dma_fifo_depth,
                onchip_arena_kb     = onchip_arena_kb,
                phys_addr_width     = phys_addr_width,
                clock_domain        = npu_cd,
                npu_clk_freq        = eff_npu_freq,
                with_irq            = False,
                w4_dsp_lanes           = w4_dsp_lanes,
                small_ram_style        = small_ram_style,
                norm_max_row_bytes     = norm_max_row_bytes,
                resize_max_pixel_bytes = resize_max_pixel_bytes,
            )

            # Level-to-MSI Pulse Re-Arm Adapter (`LiteNPUCore.irq -> LitePCIeMSI`) -----------------
            adapter = MSIPulseRearmAdapter(
                level_irq            = core.irq,
                w1c_ack_stb          = core.engine.irq_status,
                rearm_timeout_cycles = msi_rearm_cycles,
            )
            setattr(self, msi_name, adapter)
            msis[core_name.upper()] = adapter.msi_pulse

        # PCIe Endpoint (`USPPCIEPHY` 128-bit, 1 MiB BAR0 CSR MMIO + 128-bit `LitePCIeDMA`) --------
        self.pcie_phy = USPPCIEPHY(
            platform,
            platform.request("pcie_x4"),
            speed      = pcie_speed,
            data_width = 128,
            bar0_size  = 0x10_0000,
            cd         = "sys",
        )
        self.pcie_phy.update_config({
            "mode_selection"  : "Advanced",
            "en_gt_selection" : "true",
            "select_quad"     : "GTY_Quad_224",
            "pcie_blk_locn"   : "X0Y0",
            "gen_x0y0"        : "true",
        })
        self.add_pcie(
            phy                  = self.pcie_phy,
            ndmas                = 1,
            max_pending_requests = max_pending_requests,
            address_width        = pcie_dma_addr_width,
            with_dma_buffering   = True,
            dma_buffering_depth  = dma_buffering_depth,
            with_dma_loopback    = False,
            with_msi             = True,
            msis                 = msis,
        )
        # Note: `SoCCore.add_pcie()` adds false-path constraints between `cd_sys` and `cd_pcie`;
        # also isolate `cd_npu` from `cd_pcie` when asynchronous `cd_npu` is synthesized.
        if self.crg.has_npu_cd:
            platform.add_false_path_constraints(self.crg.cd_npu_raw.clk, self.pcie_phy.cd_pcie.clk)

        # 64-Bit Direct PCIe <-> LiteDRAMNativePort Bridge (`VRAMDMABridge`) -----------------------
        # The host DMA path stays 128-bit (16-byte aligned, as required by the kernel driver); the
        # crossbar inserts a 128 -> 256-bit port UpConverter in front of the DDR4 controller.
        dma_dw       = int(self.pcie_phy.data_width)
        vram_wr_port = self.sdram.crossbar.get_port(mode="write", data_width=dma_dw, clock_domain="sys")
        vram_rd_port = self.sdram.crossbar.get_port(mode="read",  data_width=dma_dw, clock_domain="sys")
        self.vram_dma = VRAMDMABridge(
            pcie_dma   = self.pcie_dma0,
            wr_port    = vram_wr_port,
            rd_port    = vram_rd_port,
            fifo_depth = dma_fifo_depth,
            vram_bytes = vram_bytes,
        )
        self.add_constant("LITENPU_PCIE_LANES",      4)
        self.add_constant("LITENPU_PCIE_BAR0_BYTES", 0x10_0000)
        self.add_constant("LITENPU_NUM_CORES",       num_cores)

        # SPI Flash --------------------------------------------------------------------------------
        if with_spi_flash:
            _add_spi_flash(self, sys_clk_freq)

        # Fan, LEDs & Buttons ----------------------------------------------------------------------
        _add_board_io(self, platform, sys_clk_freq,
            with_led_chaser = with_led_chaser,
            with_buttons    = with_buttons,
        )

    # Auto-Compile & Embed Onboard DDR4 + CommandRing v2 0-ULP Self-Test ROM -----------------------

    def init_mems(self, **kwargs):
        del kwargs
        if self.with_std_bios or not getattr(self, "builder", None):
            return
        if not self.builder.compile_software or not self.integrated_rom_size:
            return

        rom_src_dir = os.path.join(_LITENPU_ROOT, "software", "pcie_boot_rom")
        rom_out_dir = os.path.join(self.builder.software_dir, "pcie_boot_rom")
        os.makedirs(rom_out_dir, exist_ok=True)
        cpu_count = os.cpu_count() or 1
        subprocess.check_call([
            "make",
            f"-j{cpu_count}",
            "-C", rom_src_dir,
            f"BUILD_DIR={self.builder.output_dir}",
            f"OUT_DIR={rom_out_dir}",
        ])

        rom_bin  = os.path.join(rom_out_dir, "pcie_boot_rom.bin")
        rom_data = get_mem_data(
            rom_bin,
            data_width = self.bus.data_width,
            endianness = self.cpu.endianness,
        )
        if not self.builder.integrated_rom_auto_size:
            rom_region = self.bus.regions["rom"]
            word_bytes = self.bus.data_width // 8
            rom_depth  = rom_region.size // word_bytes
            if len(rom_data) < rom_depth:
                rom_data = rom_data + [0] * (rom_depth - len(rom_data))
        self.init_rom(
            name      = "rom",
            contents  = rom_data,
            auto_size = self.builder.integrated_rom_auto_size,
        )

# Build --------------------------------------------------------------------------------------------

def main():
    from litex.build.parser import LiteXArgumentParser
    parser = LiteXArgumentParser(platform=aliexpress_rk_xcku5p.Platform, description="LiteNPU PCIe Accelerator SoC on RK-XCKU5P.")
    parser.add_target_argument("--sys-clk-freq",           default=100e6, type=float,                                   help="System clock frequency in Hz.")
    parser.add_target_argument("--npu-clk-freq",           default=125e6, type=float,                                   help="TileEngine NPU clock frequency in Hz (0 or sys-clk-freq = synchronous).")
    parser.add_target_argument("--pcie-speed",             default="gen3", choices=["gen2", "gen3"],                    help="PCIe link speed (x4 lanes).")
    parser.add_target_argument("--pcie-dma-addr-width",    default=64, type=int, choices=[32, 64],                      help="PCIe Host DMA physical address width in bits (32 or 64; 32 requires loading litenpu_npu.ko with dma_addr_bits=32).")
    parser.add_target_argument("--dma-buffering-depth",    default=1024, type=int,                                      help="LitePCIeDMA stream buffering FIFO size in bytes.")
    parser.add_target_argument("--max-pending-requests",   default=8, type=int,                                         help="Maximum in-flight PCIe non-posted read requests.")
    parser.add_target_argument("--msi-rearm-cycles",       default=100000, type=int,                                    help="MSIPulseRearmAdapter fallback re-arm timeout in sys_clk cycles.")
    parser.add_target_argument("--num-cores",              default=1, type=int,                                         help="Number of independent LiteNPU cores (1..8).")
    parser.add_target_argument("--features",               default="CNN", type=str,                                     help="LiteNPU HWFeature expression (e.g. CNN, CORE_BASE, FULL).")
    parser.add_target_argument("--tile-m",                 default=16, type=int,                                        help="TileEngine output-stationary M tile height.")
    parser.add_target_argument("--tile-n",                 default=32, type=int,                                        help="TileEngine output-stationary N tile width (multiple of 32 in native mode).")
    parser.add_target_argument("--tile-k",                 default=32, type=int,                                        help="TileEngine reduction K sub-tile depth (multiple of 32 in native mode).")
    parser.add_target_argument("--simd-k",                 default=8, type=int,                                         help="SIMD INT8 dot-product width per PE lane.")
    parser.add_target_argument("--lanes-n",                default=8, type=int,                                         help="Number of parallel output-channel PE lanes.")
    parser.add_target_argument("--dma-fifo-depth",         default=32, type=int,                                        help="TensorDMA and VRAMDMABridge stream FIFO depth.")
    parser.add_target_argument("--onchip-arena-kb",        default=64, type=int,                                        help="LiteNPU on-chip Block-RAM activation scratchpad in KiB.")
    parser.add_target_argument("--phys-addr-width",        default=48, type=int,                                        help="Physical DMA byte address width in bits (32..64).")
    parser.add_target_argument("--w4-dsp-lanes",           default="8", type=str,                                       help="High-half W4A8 DSP lane count ('auto' or 0..lanes_n).")
    parser.add_target_argument("--small-ram-style",        default="block", choices=["auto", "block", "distributed"],   help="Synthesis ram_style for small <=2-port synchronous RAMs.")
    parser.add_target_argument("--norm-max-row-bytes",     default=4096, type=int,                                      help="NormReduceEngine maximum row buffer size in bytes.")
    parser.add_target_argument("--resize-max-pixel-bytes", default=1024, type=int,                                      help="DMA2DOpEngine RESIZE_NN maximum pixel buffer size in bytes.")
    parser.add_target_argument("--with-standard-bios",     action="store_true",                                         help="Embed standard LiteX interactive BIOS instead of pcie_boot_rom.")
    parser.add_target_argument("--driver",                 action="store_true",                                         help="Generate LitePCIe kernel/user software headers in <output-dir>/driver.")
    parser.add_target_argument("--with-dna",               action="store_true",                                         help="Enable UltraScale+ DNA.")
    parser.add_target_argument("--with-xadc",              action="store_true",                                         help="Enable UltraScale+ SYSMONE4 (enabled by default).")
    parser.add_target_argument("--without-xadc",           action="store_true",                                         help="Disable UltraScale+ SYSMONE4.")
    parser.add_target_argument("--with-buttons",           action="store_true",                                         help="Enable user buttons as GPIO inputs.")
    parser.add_target_argument("--with-spi-flash",         action="store_true",                                         help="Enable memory-mapped SPI Flash (MX25U51245G).")

    parser.set_defaults(
        cpu_type                             = "vexriscv",
        cpu_variant                          = "minimal",
        uart_name                            = "serial",
        uart_baudrate                        = 115200,
        csr_data_width                       = 32,
        l2_size                              = 0,
        integrated_rom_size                  = 0x10000,
        integrated_sram_size                 = 0x2000,
        bus_arbiter                          = "transaction",
        vivado_opt_directive                 = "Explore",
        vivado_place_directive               = "Explore",
        vivado_post_place_phys_opt_directive = "Explore",
        vivado_route_directive               = "Explore",
        vivado_post_route_phys_opt_directive = "Explore",
    )
    args = parser.parse_args()

    soc = LiteNPUPCIeSoC(
        toolchain              = args.toolchain,
        sys_clk_freq           = args.sys_clk_freq,
        npu_clk_freq           = args.npu_clk_freq,
        pcie_speed             = args.pcie_speed,
        pcie_dma_addr_width    = args.pcie_dma_addr_width,
        dma_buffering_depth    = args.dma_buffering_depth,
        max_pending_requests   = args.max_pending_requests,
        msi_rearm_cycles       = args.msi_rearm_cycles,
        num_cores              = args.num_cores,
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
        with_standard_bios     = args.with_standard_bios,
        with_dna               = args.with_dna,
        with_xadc              = (not args.without_xadc),
        with_buttons           = args.with_buttons,
        with_spi_flash         = args.with_spi_flash,
        **parser.soc_argdict,
    )
    builder = Builder(soc, **parser.builder_argdict)
    if args.build:
        builder.build(**parser.toolchain_argdict)

    if args.driver:
        generate_litepcie_software(soc, os.path.join(builder.output_dir, "driver"))

    if args.load:
        prog = soc.platform.create_programmer()
        prog.load_bitstream(builder.get_bitstream_filename(mode="sram"))


if __name__ == "__main__":
    main()
