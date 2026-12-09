#!/usr/bin/env python3

#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# LiteXNN RISC-V Soft-Core Linux SoC Target (Mode 4) for HyVision HVS PCIe-OPT01 REV.F (XC7K70T).
#
# Pairs a zero-`sbt` pre-generated single-core Linux-capable `VexRiscvSMP` (`sv32` MMU, PLIC, CLINT,
# 128-bit native LiteDRAM I$/D$ ports: `VexRiscvLitexSmpCluster_Cc1_Iw32Is4096Iy1_Dw32Ds4096Dy1_ITs4DTs4_Ldw128_Ood`)
# and 32-bit DDR2-800 (256 MiB) with `LiteXNNCore` (`with_irq=True` wired to PLIC + `soc.json` export
# for Device-Tree `generic-uio` generation).
#

import importlib.util
import os
import shutil
import sys

_TARGETS_DIR    = os.path.abspath(os.path.dirname(__file__))
_LITEXNN_ROOT   = os.path.abspath(os.path.join(_TARGETS_DIR, ".."))
_LITEX_TEST_DIR = os.path.abspath(os.path.join(_LITEXNN_ROOT, ".."))
if _LITEX_TEST_DIR not in sys.path:
    sys.path.insert(0, _LITEX_TEST_DIR)
if importlib.util.find_spec("litexnn") is None:
    _spec = importlib.util.spec_from_file_location(
        "litexnn", os.path.join(_LITEXNN_ROOT, "__init__.py"), submodule_search_locations=[_LITEXNN_ROOT]
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["litexnn"] = _mod
    _spec.loader.exec_module(_mod)

from boards.platforms import xc7k70t_hyvision_pcie_opt01

from litex.soc.cores.cpu.vexriscv_smp import VexRiscvSMP
from litex.soc.integration.builder import Builder

from litexnn.targets.xc7k70t_litexnn_baremetal import LiteXNNSoC as _BaremetalLiteXNNSoC, _CRG

# LiteXNNRISCVLinuxSoC -----------------------------------------------------------------------------

class LiteXNNRISCVLinuxSoC(_BaremetalLiteXNNSoC):
    def __init__(
        self,
        sys_clk_freq     = 100e6,
        npu_clk_freq     = None,
        ddram_width      = 32,
        with_litexnn_irq = True,
        **kwargs,
    ):
        eff_npu_freq = float(npu_clk_freq) if npu_clk_freq is not None else float(sys_clk_freq)
        has_npu_cd   = (
            npu_clk_freq is not None and
            int(round(float(npu_clk_freq))) != int(round(float(sys_clk_freq)))
        )
        npu_tag = f" NPU-{eff_npu_freq/1e6:.1f}MHz" if has_npu_cd else ""

        kwargs.setdefault("cpu_type",    "vexriscv_smp")
        kwargs.setdefault("cpu_variant", "linux")
        kwargs.setdefault("uart_name",   "serial")
        kwargs.setdefault(
            "ident",
            f"LiteXNN RISC-V Linux SoC on XC7K70T ({sys_clk_freq/1e6:.1f}MHz DDR2-{ddram_width}b{npu_tag})",
        )

        super().__init__(
            sys_clk_freq     = sys_clk_freq,
            npu_clk_freq     = npu_clk_freq,
            ddram_width      = ddram_width,
            with_litexnn_irq = with_litexnn_irq,
            **kwargs,
        )


LiteXNNSoC = LiteXNNRISCVLinuxSoC

# Build --------------------------------------------------------------------------------------------

def main():
    from litex.build.parser import LiteXArgumentParser
    parser = LiteXArgumentParser(platform=xc7k70t_hyvision_pcie_opt01.Platform, description="LiteXNN RISC-V Linux (VexRiscvSMP) SoC on XC7K70T (HyVision PCIe-OPT01 REV.F).")
    parser.add_target_argument("--sys-clk-freq",        default=100e6, type=float,                                   help="System clock frequency.")
    parser.add_target_argument("--npu-clk-freq",        default=None, type=float,                                    help="Optional independent TileEngine clock frequency in Hz.")
    parser.add_target_argument("--ddram-width",         default=32, type=int, choices=[16, 32],                      help="DDR2 data width in bits (16=128MB, 32=256MB).")
    parser.add_target_argument("--litexnn-mode",        default="auto", choices=["auto", "native", "wishbone"],      help="LiteXNN TensorDMA backend mode.")
    parser.add_target_argument("--features",            default="CNN", type=str,                                     help="LiteXNN HWFeature expression (e.g. CNN, CORE_BASE, FULL).")
    parser.add_target_argument("--tile-m",              default=16, type=int,                                        help="TileEngine output-stationary M tile height.")
    parser.add_target_argument("--tile-n",              default=16, type=int,                                        help="TileEngine output-stationary N tile width.")
    parser.add_target_argument("--tile-k",              default=16, type=int,                                        help="TileEngine reduction K sub-tile depth.")
    parser.add_target_argument("--simd-k",              default=8, type=int,                                         help="SIMD INT8 dot-product width per PE lane.")
    parser.add_target_argument("--lanes-n",             default=8, type=int,                                         help="Number of parallel output-channel PE lanes.")
    parser.add_target_argument("--dma-fifo-depth",      default=32, type=int,                                        help="TensorDMA read/write stream FIFO depth.")
    parser.add_target_argument("--onchip-arena-kb",     default=64, type=int,                                        help="LiteXNN on-chip Block-RAM activation scratchpad in KiB.")
    parser.add_target_argument("--phys-addr-width",     default=48, type=int,                                        help="Physical DMA byte address width in bits (32..64).")
    parser.add_target_argument("--w4-dsp-lanes",        default="8", type=str,                                       help="High-half W4A8 DSP lane count ('auto' or 0..lanes_n).")
    parser.add_target_argument("--small-ram-style",     default="block", choices=["auto", "block", "distributed"],   help="Synthesis ram_style for small <=2-port synchronous RAMs.")
    parser.add_target_argument("--with-litexnn-irq",    action="store_true",                                         help="Attach LiteXNN completion IRQ to PLIC (enabled by default).")
    parser.add_target_argument("--without-litexnn-irq", action="store_true",                                         help="Disable LiteXNN PLIC interrupt wiring.")
    parser.add_target_argument("--with-dna",            action="store_true",                                         help="Enable 7-Series DNA.")
    parser.add_target_argument("--with-xadc",           action="store_true",                                         help="Enable 7-Series XADC (enabled by default).")
    parser.add_target_argument("--without-xadc",        action="store_true",                                         help="Disable 7-Series XADC.")
    parser.add_target_argument("--with-switches",       action="store_true",                                         help="Enable DIP switches (SW1/SW2).")
    parser.add_target_argument("--with-spi-flash",      action="store_true",                                         help="Enable memory-mapped SPI Flash (N25Q064A).")

    # Note: `LiteXArgumentParser.parse_args()` automatically calls `VexRiscvSMP.args_fill(parser)`
    # and `VexRiscvSMP.args_read(args)` when `cpu_type="vexriscv_smp"` is set in `set_defaults()`.
    # Setting `hardware_breakpoints=0` selects the pre-generated netlist in
    # `pythondata_cpu_vexriscv_smp/verilog/` (`..._Ldw128_Ood.v`) with zero `sbt` dependency.
    parser.set_defaults(
        cpu_type                             = "vexriscv_smp",
        cpu_variant                          = "linux",
        hardware_breakpoints                 = 0,
        uart_name                            = "serial",
        l2_size                              = 0,
        vivado_opt_directive                 = "Explore",
        vivado_place_directive               = "Explore",
        vivado_post_place_phys_opt_directive = "Explore",
        vivado_route_directive               = "Explore",
        vivado_post_route_phys_opt_directive = "Explore",
    )
    args = parser.parse_args()
    if args.cpu_type == "vexriscv_smp" and int(getattr(args, "hardware_breakpoints", 0)) == 0:
        VexRiscvSMP.hardware_breakpoints = 0

    soc = LiteXNNRISCVLinuxSoC(
        toolchain        = args.toolchain,
        sys_clk_freq     = args.sys_clk_freq,
        npu_clk_freq     = args.npu_clk_freq,
        ddram_width      = args.ddram_width,
        litexnn_mode     = args.litexnn_mode,
        features         = args.features,
        tile_m           = args.tile_m,
        tile_n           = args.tile_n,
        tile_k           = args.tile_k,
        simd_k           = args.simd_k,
        lanes_n          = args.lanes_n,
        dma_fifo_depth   = args.dma_fifo_depth,
        onchip_arena_kb  = args.onchip_arena_kb,
        phys_addr_width  = args.phys_addr_width,
        w4_dsp_lanes     = args.w4_dsp_lanes,
        small_ram_style  = args.small_ram_style,
        with_litexnn_irq = (not args.without_litexnn_irq),
        with_dna         = args.with_dna,
        with_xadc        = (not args.without_xadc),
        with_switches    = args.with_switches,
        with_spi_flash   = args.with_spi_flash,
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
