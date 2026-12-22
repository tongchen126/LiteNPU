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
# 128-bit native LiteDRAM I$/D$ ports: `VexRiscvLitexSmpCluster_Cc1_Iw32Is4096Iy1_Dw32Ds4096Dy1_ITs4DTs4_Ldw128_Ood`)
# and 32-bit DDR4 (256-bit LiteDRAM controller) with `LiteNPUCore` (`with_irq=True` wired to PLIC +
# `soc.json` export for Device-Tree `generic-uio` generation). The pre-generated `Ldw128` CPU
# native ports are adapted to the 256-bit DDR4 controller by target-local LiteDRAM-native
# up-converters; LiteNPU still accesses DDR4 directly through its own 256-bit LiteDRAMNativePort(s).
# `--with-wishbone-memory` remains available as an explicit fallback (`..._Ood_Wm`).
#

import importlib.util
import os
import shutil
import sys
import types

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

# RK-XCKU5P Native CPU Memory Bus Adapter -----------------------------------------------------------

def _rk_vexriscv_smp_add_memory_buses(cpu, address_width, data_width):
    """Connect the VexRiscv SMP I$/D$ native ports to LiteDRAM.

    The pre-generated `Ldw128` cluster exposes 128-bit native memory ports while the RK-XCKU5P
    DDR4 controller is 256-bit. Adapt each 128-bit CPU port to a 256-bit LiteDRAMNativePort with
    a LiteDRAM-native up-converter. The VexRiscv bridge emits independent single-word requests
    (no burst-last signal), so terminate every command at the converter.
    """
    from litedram.common import LiteDRAMNativePort
    from litedram.frontend.adapter import LiteDRAMNativePortUpConverter

    if VexRiscvSMP.wishbone_memory:
        return

    # Only the pre-generated <=128-bit clusters are available without `sbt`.
    VexRiscvSMP.litedram_width = 128
    cpu_width = 128
    bus_width = int(data_width)

    cpu_ibus = LiteDRAMNativePort(mode="both", address_width=32, data_width=cpu_width)
    cpu_dbus = LiteDRAMNativePort(mode="both", address_width=32, data_width=cpu_width)

    if bus_width == cpu_width:
        ibus = cpu_ibus
        dbus = cpu_dbus
    elif bus_width == 2*cpu_width:
        ibus = LiteDRAMNativePort(mode="both", address_width=address_width, data_width=bus_width)
        dbus = LiteDRAMNativePort(mode="both", address_width=address_width, data_width=bus_width)
        for port in (cpu_ibus, cpu_dbus):
            cpu.comb += [
                port.cmd.last.eq(1),
                port.flush.eq(0),
            ]
        cpu.submodules.rk_ibus_upconverter = LiteDRAMNativePortUpConverter(cpu_ibus, ibus)
        cpu.submodules.rk_dbus_upconverter = LiteDRAMNativePortUpConverter(cpu_dbus, dbus)
    else:
        raise ValueError(
            f"Unsupported RK-XCKU5P VexRiscvSMP memory bus width {bus_width}; expected 128 or 256."
        )

    cpu.memory_buses.append(ibus)
    cpu.memory_buses.append(dbus)
    cpu.cpu_params.update(
        # Instruction Memory Bus (Master).
        o_iBridge_dram_cmd_valid          = cpu_ibus.cmd.valid,
        i_iBridge_dram_cmd_ready          = cpu_ibus.cmd.ready,
        o_iBridge_dram_cmd_payload_we     = cpu_ibus.cmd.we,
        o_iBridge_dram_cmd_payload_addr   = cpu_ibus.cmd.addr,
        o_iBridge_dram_wdata_valid        = cpu_ibus.wdata.valid,
        i_iBridge_dram_wdata_ready        = cpu_ibus.wdata.ready,
        o_iBridge_dram_wdata_payload_data = cpu_ibus.wdata.data,
        o_iBridge_dram_wdata_payload_we   = cpu_ibus.wdata.we,
        i_iBridge_dram_rdata_valid        = cpu_ibus.rdata.valid,
        o_iBridge_dram_rdata_ready        = cpu_ibus.rdata.ready,
        i_iBridge_dram_rdata_payload_data = cpu_ibus.rdata.data,

        # Data Memory Bus (Master).
        o_dBridge_dram_cmd_valid          = cpu_dbus.cmd.valid,
        i_dBridge_dram_cmd_ready          = cpu_dbus.cmd.ready,
        o_dBridge_dram_cmd_payload_we     = cpu_dbus.cmd.we,
        o_dBridge_dram_cmd_payload_addr   = cpu_dbus.cmd.addr,
        o_dBridge_dram_wdata_valid        = cpu_dbus.wdata.valid,
        i_dBridge_dram_wdata_ready        = cpu_dbus.wdata.ready,
        o_dBridge_dram_wdata_payload_data = cpu_dbus.wdata.data,
        o_dBridge_dram_wdata_payload_we   = cpu_dbus.wdata.we,
        i_dBridge_dram_rdata_valid        = cpu_dbus.rdata.valid,
        o_dBridge_dram_rdata_ready        = cpu_dbus.rdata.ready,
        i_dBridge_dram_rdata_payload_data = cpu_dbus.rdata.data,
    )

# LiteNPURISCVLinuxSoC -----------------------------------------------------------------------------

class LiteNPURISCVLinuxSoC(_BaremetalLiteNPUSoC):
    def __init__(
        self,
        sys_clk_freq         = 100e6,
        npu_clk_freq         = None,
        with_litenpu_irq     = True,
        with_wishbone_memory = False,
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

        # Default to the pre-generated `Ldw128` native-memory cluster (zero `sbt`), adapting its
        # 128-bit I$/D$ ports to the 256-bit DDR4 controller. `--with-wishbone-memory` remains an
        # explicit fallback using the pre-generated Wishbone-memory cluster (`_Ood_Wm`).
        self._use_rk_native_cpu_ports = (
            kwargs["cpu_type"] == "vexriscv_smp" and
            not bool(with_wishbone_memory)
        )
        if kwargs["cpu_type"] == "vexriscv_smp":
            VexRiscvSMP.wishbone_memory = bool(with_wishbone_memory)
            if not with_wishbone_memory:
                VexRiscvSMP.litedram_width = 128

        super().__init__(
            sys_clk_freq     = sys_clk_freq,
            npu_clk_freq     = npu_clk_freq,
            with_litenpu_irq = with_litenpu_irq,
            **kwargs,
        )

    def add_cpu(self, name="vexriscv", variant="standard", reset_address=None, cfu=None):
        super().add_cpu(name=name, variant=variant, reset_address=reset_address, cfu=cfu)
        if self._use_rk_native_cpu_ports and hasattr(self.cpu, "add_memory_buses"):
            self.cpu.add_memory_buses = types.MethodType(
                _rk_vexriscv_smp_add_memory_buses, self.cpu
            )


LiteNPUSoC = LiteNPURISCVLinuxSoC

# Build --------------------------------------------------------------------------------------------

def main():
    from litex.build.parser import LiteXArgumentParser
    parser = LiteXArgumentParser(platform=aliexpress_rk_xcku5p.Platform, description="LiteNPU RISC-V Linux (VexRiscvSMP) SoC on RK-XCKU5P.")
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
    # Setting `hardware_breakpoints=0` selects the pre-generated native-memory `Ldw128` netlist in
    # `pythondata_cpu_vexriscv_smp/verilog/` with zero `sbt` dependency; `--with-wishbone-memory`
    # selects the pre-generated Wishbone-memory `_Ood_Wm` fallback.
    parser.set_defaults(
        with_cdc_xdc                         = True,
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
    if args.cpu_type == "vexriscv_smp":
        if int(getattr(args, "hardware_breakpoints", 0)) == 0:
            VexRiscvSMP.hardware_breakpoints = 0
        VexRiscvSMP.wishbone_memory = bool(getattr(args, "with_wishbone_memory", False))

    soc = LiteNPURISCVLinuxSoC(
        toolchain              = args.toolchain,
        sys_clk_freq           = args.sys_clk_freq,
        npu_clk_freq           = args.npu_clk_freq,
        with_cdc_xdc           = args.with_cdc_xdc,
        with_wishbone_memory   = bool(getattr(args, "with_wishbone_memory", False)),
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
