#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# LiteNPU RISC-V Soft-Core Linux SoC Target for the AliExpress RK-XCKU5P board (XCKU5P-FFVB676-2-I).
#
# Pairs a zero-`sbt` pre-generated single-core Linux-capable `VexRiscvSMP` (`sv32` MMU, PLIC, CLINT,
# Wishbone main-memory: `VexRiscvLitexSmpCluster_Cc1_Iw32Is4096Iy1_Dw32Ds4096Dy1_ITs4DTs4_Ood_Wm`)
# and 32-bit DDR4 with `LiteNPUCore` (`with_irq=True` wired to PLIC + `soc.json` export for
# Device-Tree `generic-uio` generation). LiteNPU still accesses DDR4 directly through its own
# 256-bit LiteDRAMNativePort(s).
#

import importlib.util
import os
import shutil
import sys

_TARGETS_DIR  = os.path.abspath(os.path.dirname(__file__))
_LITENPU_ROOT = os.path.abspath(os.path.join(_TARGETS_DIR, ".."))
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu", os.path.join(_LITENPU_ROOT, "__init__.py"), submodule_search_locations=[_LITENPU_ROOT]
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["litenpu"] = _mod
    _spec.loader.exec_module(_mod)

from litex_boards.platforms import aliexpress_rk_xcku5p

from litex.soc.cores.cpu.vexriscv_smp import VexRiscvSMP
from litex.soc.integration.builder import Builder

from litenpu.targets.rk_xcku5p_litenpu_baremetal import LiteNPUSoC as _BaremetalLiteNPUSoC

# LiteNPURISCVLinuxSoC -----------------------------------------------------------------------------

class LiteNPURISCVLinuxSoC(_BaremetalLiteNPUSoC):
    def __init__(
        self,
        sys_clk_freq     = 100e6,
        npu_clk_freq     = None,
        with_litenpu_irq = True,
        **kwargs,
    ):
        eff_npu_freq = float(npu_clk_freq) if npu_clk_freq else float(sys_clk_freq)
        has_npu_cd   = (
            npu_clk_freq is not None and
            float(npu_clk_freq) > 0.0 and
            int(round(float(npu_clk_freq))) != int(round(float(sys_clk_freq)))
        )
        npu_tag = f" NPU-{eff_npu_freq/1e6:.1f}MHz" if has_npu_cd else ""

        kwargs.setdefault("cpu_type",    "vexriscv_smp")
        kwargs.setdefault("cpu_variant", "linux")
        kwargs.setdefault("uart_name",   "serial")
        kwargs.setdefault(
            "ident",
            f"LiteNPU RISC-V Linux SoC on RK-XCKU5P ({sys_clk_freq/1e6:.1f}MHz DDR4-32b{npu_tag})",
        )

        # The 256-bit DDR4 NativePort would select the non-pre-generated `Ldw256` cluster (requires
        # `sbt`); route CPU main memory through Wishbone (`_Wm`) instead.
        if kwargs["cpu_type"] == "vexriscv_smp":
            VexRiscvSMP.wishbone_memory = True

        super().__init__(
            sys_clk_freq     = sys_clk_freq,
            npu_clk_freq     = npu_clk_freq,
            with_litenpu_irq = with_litenpu_irq,
            **kwargs,
        )


LiteNPUSoC = LiteNPURISCVLinuxSoC

# Build --------------------------------------------------------------------------------------------

def main():
    from litex.build.parser import LiteXArgumentParser
    parser = LiteXArgumentParser(platform=aliexpress_rk_xcku5p.Platform, description="LiteNPU RISC-V Linux (VexRiscvSMP) SoC on RK-XCKU5P.")
    parser.add_target_argument("--sys-clk-freq",           default=100e6, type=float,                                   help="System clock frequency.")
    parser.add_target_argument("--npu-clk-freq",           default=None, type=float,                                    help="Optional independent TileEngine clock frequency in Hz (0 or sys-clk-freq = synchronous).")
    parser.add_target_argument("--num-cores",              default=1, type=int,                                         help="Number of independent LiteNPUCore instances (1..8).")
    parser.add_target_argument("--litenpu-mode",           default="auto", choices=["auto", "native", "wishbone"],      help="LiteNPU TensorDMA backend mode.")
    parser.add_target_argument("--features",               default="CNN", type=str,                                     help="LiteNPU HWFeature expression (e.g. CNN, CORE_BASE, FULL).")
    parser.add_target_argument("--tile-m",                 default=16, type=int,                                        help="TileEngine output-stationary M tile height.")
    parser.add_target_argument("--tile-n",                 default=32, type=int,                                        help="TileEngine output-stationary N tile width (multiple of 32 in native mode).")
    parser.add_target_argument("--tile-k",                 default=32, type=int,                                        help="TileEngine reduction K sub-tile depth (multiple of 32 in native mode).")
    parser.add_target_argument("--simd-k",                 default=8, type=int,                                         help="SIMD INT8 dot-product width per PE lane.")
    parser.add_target_argument("--lanes-n",                default=8, type=int,                                         help="Number of parallel output-channel PE lanes.")
    parser.add_target_argument("--dma-fifo-depth",         default=32, type=int,                                        help="TensorDMA read/write stream FIFO depth.")
    parser.add_target_argument("--onchip-arena-kb",        default=64, type=int,                                        help="LiteNPU on-chip Block-RAM activation scratchpad in KiB.")
    parser.add_target_argument("--phys-addr-width",        default=48, type=int,                                        help="Physical DMA byte address width in bits (32..64).")
    parser.add_target_argument("--w4-dsp-lanes",           default="8", type=str,                                       help="High-half W4A8 DSP lane count ('auto' or 0..lanes_n).")
    parser.add_target_argument("--small-ram-style",        default="block", choices=["auto", "block", "distributed"],   help="Synthesis ram_style for small <=2-port synchronous RAMs.")
    parser.add_target_argument("--norm-max-row-bytes",     default=4096, type=int,                                      help="NormReduceEngine maximum row buffer size in bytes.")
    parser.add_target_argument("--resize-max-pixel-bytes", default=1024, type=int,                                      help="DMA2DOpEngine RESIZE_NN maximum pixel buffer size in bytes.")
    parser.add_target_argument("--with-litenpu-irq",       action="store_true",                                         help="Attach LiteNPU completion IRQ to PLIC (enabled by default).")
    parser.add_target_argument("--without-litenpu-irq",    action="store_true",                                         help="Disable LiteNPU PLIC interrupt wiring.")
    parser.add_target_argument("--with-dna",               action="store_true",                                         help="Enable UltraScale+ DNA.")
    parser.add_target_argument("--with-xadc",              action="store_true",                                         help="Enable UltraScale+ SYSMONE4 (enabled by default).")
    parser.add_target_argument("--without-xadc",           action="store_true",                                         help="Disable UltraScale+ SYSMONE4.")
    parser.add_target_argument("--with-buttons",           action="store_true",                                         help="Enable user buttons as GPIO inputs.")
    parser.add_target_argument("--with-spi-flash",         action="store_true",                                         help="Enable memory-mapped SPI Flash (MX25U51245G).")
    sdopts = parser.target_group.add_mutually_exclusive_group()
    sdopts.add_argument("--with-sdcard",                   action="store_true",                                         help="Enable SDCard support.")
    sdopts.add_argument("--with-spi-sdcard",               action="store_true",                                         help="Enable SPI-mode SDCard support.")

    # Note: `LiteXArgumentParser.parse_args()` automatically calls `VexRiscvSMP.args_fill(parser)`
    # and `VexRiscvSMP.args_read(args)` when `cpu_type="vexriscv_smp"` is set in `set_defaults()`.
    # Setting `hardware_breakpoints=0` selects the pre-generated netlist in
    # `pythondata_cpu_vexriscv_smp/verilog/` with zero `sbt` dependency.
    parser.set_defaults(
        cpu_type                             = "vexriscv_smp",
        cpu_variant                          = "linux",
        hardware_breakpoints                 = 0,
        with_wishbone_memory                 = True,
        uart_name                            = "serial",
        l2_size                              = 0,
        vivado_opt_directive                 = "Explore",
        vivado_place_directive               = "Explore",
        vivado_post_place_phys_opt_directive = "Explore",
        vivado_route_directive               = "Explore",
        vivado_post_route_phys_opt_directive = "Explore",
    )
    args = parser.parse_args()
    if args.cpu_type == "vexriscv_smp":
        if int(getattr(args, "hardware_breakpoints", 0)) == 0:
            VexRiscvSMP.hardware_breakpoints = 0
        VexRiscvSMP.wishbone_memory = True

    soc = LiteNPURISCVLinuxSoC(
        toolchain              = args.toolchain,
        sys_clk_freq           = args.sys_clk_freq,
        npu_clk_freq           = args.npu_clk_freq,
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
        with_litenpu_irq       = (not args.without_litenpu_irq),
        with_dna               = args.with_dna,
        with_xadc              = (not args.without_xadc),
        with_buttons           = args.with_buttons,
        with_spi_flash         = args.with_spi_flash,
        with_sdcard            = args.with_sdcard,
        with_spi_sdcard        = args.with_spi_sdcard,
        **parser.soc_argdict,
    )
    builder = Builder(soc, **parser.builder_argdict)
    soc_json_path = os.path.join(builder.output_dir, "soc.json")
    if not builder.csr_json:
        builder.csr_json = soc_json_path

    if args.build:
        builder.build(**parser.toolchain_argdict)
        if (
            builder.csr_json
            and os.path.isfile(builder.csr_json)
            and os.path.abspath(builder.csr_json) != os.path.abspath(soc_json_path)
        ):
            shutil.copyfile(builder.csr_json, soc_json_path)

    if args.load:
        prog = soc.platform.create_programmer()
        prog.load_bitstream(builder.get_bitstream_filename(mode="sram"))


if __name__ == "__main__":
    main()
