#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Board-Agnostic Standalone Zynq-7000 / Zynq UltraScale+ Verilog AXI IP Exporter (`zynq_litenpu_axi`).
#
# Exports a vendor-XDC-free standalone Verilog IP (`zynq_litenpu_axi.v`) plus `csr.csv` and
# `soc.json` ready for Vivado Block Design `Add Module` or RTL integration:
#   - `clk` / `rst`     : Single synchronous clock & active-high synchronous reset (`cd_sys`).
#   - `s_axi_ctrl_*`    : 32-bit byte-addressed AXI4-Lite Slave bridged via `AXILite2CSR` to
#                         32-bit atomic `LiteNPUCore` CSRs (`0x00..0xD8` at `CSR_LITENPU_BASE`).
#   - `m_axi_dma_*`     : 48-bit (configurable) AXI4 Master (`128`/`64`/`32`-bit) driven by
#                         `TensorDMAAXI` (256-beat & 4 KiB boundary burst splitting + BVALID drain).
#   - `irq`             : Active-high level interrupt (`(irq_status & irq_enable) != 0`) for Zynq
#                         `IRQ_F2P` / `pl_ps_irq0` (`generic-uio`).
#
# Dual-Mode Memory Topology (`--mem-is-device-local {0,1}`):
#   - `0` (Mode 2, Default) : Shared PS DDR (`S_AXI_HP` / `S_AXI_HPC`, zero-copy, including ZynqMP
#                             high DDR at `0x8_0000_0000+`).
#   - `1` (Mode 1)          : Dedicated PL DDR (MIG AXI4 Slave at `0x0+`).
#

import importlib.util
import os
import shutil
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

from litex.build.generic_platform import GenericPlatform, Pins
from litex.build.generic_toolchain import GenericToolchain
from litex.soc.integration.builder import Builder
from litex.soc.integration.soc import SoCCore
from litex.soc.interconnect.axi import AXILiteInterface

from litenpu.soc import add_litenpu

# Standalone Generic Platform & Pure-Verilog Exporter Toolchain ------------------------------------

_io = [
    ("clk", 0, Pins(1)),
    ("rst", 0, Pins(1)),
    ("irq", 0, Pins(1)),
]


class _VerilogExportToolchain(GenericToolchain):
    """Vendor-neutral toolchain that elaborates and writes `<build_name>.v` without synthesis."""

    def build_io_constraints(self):
        return ("", "")

    def build_script(self):
        return ""

    def run_script(self, script):
        del script

    def build(self, platform, fragment, **kwargs):
        GenericToolchain.build(self, platform, fragment, **kwargs)
        return self._vns


class ZynqAXIPlatform(GenericPlatform):
    """Board-agnostic GenericPlatform for Zynq-7000 and Zynq UltraScale+ Vivado BD integration."""

    _supported_toolchains = ["verilog"]

    def __init__(self, toolchain="verilog"):
        del toolchain
        GenericPlatform.__init__(self, device="", io=_io, connectors=[], name="zynq_litenpu_axi")
        self.toolchain = _VerilogExportToolchain()

    def build(self, fragment, **kwargs):
        return self.toolchain.build(self, fragment, **kwargs)


# CRG ----------------------------------------------------------------------------------------------

class _CRG(LiteXModule):
    """Clean synchronous clock/reset wiring (`clk -> cd_sys.clk`, `rst -> cd_sys.rst`)."""

    def __init__(self, platform):
        self.cd_sys = ClockDomain()

        # # #

        self.comb += [
            self.cd_sys.clk.eq(platform.request("clk")),
            self.cd_sys.rst.eq(platform.request("rst")),
        ]


# ZynqLiteNPUAXISoC --------------------------------------------------------------------------------

class ZynqLiteNPUAXISoC(SoCCore):
    csr_map = {
        "litenpu" : 0,
        "ctrl"    : 1,
    }
    mem_map = {
        "csr" : 0x00000000,
    }

    def __init__(
        self,
        toolchain           = "verilog",
        sys_clk_freq        = 100e6,
        mem_is_device_local = 0,
        vram_bytes          = 0,
        dma_bus_width       = 128,
        phys_addr_width     = 48,
        features            = "FULL",
        tile_m              = 16,
        tile_n              = 16,
        tile_k              = 16,
        simd_k              = 8,
        lanes_n             = 8,
        dma_fifo_depth      = 32,
        onchip_arena_kb        = 64,
        w4_dsp_lanes           = "auto",
        small_ram_style        = "auto",
        num_cores              = 1,
        norm_max_row_bytes     = 4096,
        resize_max_pixel_bytes = 1024,
        **kwargs,
    ):
        if isinstance(num_cores, bool) or not (1 <= int(num_cores) <= 8):
            raise ValueError(f"Unsupported num_cores={num_cores}; expected 1..8.")
        num_cores = int(num_cores)
        if int(mem_is_device_local) not in (0, 1):
            raise ValueError(f"Unsupported mem_is_device_local={mem_is_device_local}; expected 0 or 1.")
        if int(dma_bus_width) not in (32, 64, 128):
            raise ValueError(f"Unsupported dma_bus_width={dma_bus_width}; expected 32, 64, or 128.")
        if int(phys_addr_width) < 32 or int(phys_addr_width) > 64:
            raise ValueError(f"Unsupported phys_addr_width={phys_addr_width}; expected 32..64.")

        eff_vram_bytes = int(str(vram_bytes), 0) if isinstance(vram_bytes, str) else int(vram_bytes)
        if eff_vram_bytes < 0:
            raise ValueError(f"vram_bytes ({eff_vram_bytes}) must be >= 0.")

        if isinstance(w4_dsp_lanes, str) and w4_dsp_lanes.strip().lower() != "auto":
            eff_w4_dsp_lanes = int(w4_dsp_lanes, 0)
        else:
            eff_w4_dsp_lanes = w4_dsp_lanes

        platform       = ZynqAXIPlatform(toolchain=toolchain)
        csr_addr_width = int(kwargs.get("csr_address_width", 14))
        csr_byte_bits  = csr_addr_width + 2  # 4-byte stride per 32-bit CSR word (`AXILite2CSR` shifts by 2).

        # CRG --------------------------------------------------------------------------------------
        self.crg = _CRG(platform)

        # Softcore-less AXI-Lite -> 32-bit CSR SoCCore Container -----------------------------------
        kwargs["cpu_type"]                 = None
        kwargs["bus_standard"]             = "axi-lite"
        kwargs["bus_data_width"]           = 32
        kwargs["bus_address_width"]        = 32
        kwargs["bus_timeout"]              = None
        kwargs["csr_data_width"]           = 32
        kwargs["csr_address_width"]        = csr_addr_width
        kwargs.setdefault("csr_paging", 0x800)
        kwargs["integrated_rom_size"]      = 0
        kwargs["integrated_sram_size"]     = 0
        kwargs["integrated_main_ram_size"] = 0
        kwargs["with_uart"]                = False
        kwargs["with_timer"]               = False
        kwargs.setdefault(
            "ident",
            f"LiteNPU Zynq AXI IP ({'PL-DDR' if int(mem_is_device_local) else 'PS-DDR'} "
            f"AXI{int(dma_bus_width)}b/{int(phys_addr_width)}b)",
        )

        SoCCore.__init__(
            self,
            platform,
            sys_clk_freq,
            **kwargs,
        )
        self.cpu.csr_decode = False

        # `s_axi_ctrl_*`: 32-bit Byte-Addressed AXI4-Lite Slave -> `AXILite2CSR` -------------------
        # Masks `awaddr/araddr` to the 64 KiB (`csr_byte_bits`) CSR aperture so both 0-based byte
        # offsets from `csr.csv` and Vivado SmartConnect base-prefixed addresses (`0x43C0_xxxx`,
        # `0xA000_xxxx`, etc.) hit the exact byte offsets in `csr.csv` without off-by-4 shifts.
        s_axi_ctrl = AXILiteInterface(data_width=32, address_width=32, addressing="byte")
        s_axi_bus  = AXILiteInterface(data_width=32, address_width=32, addressing="byte")
        self.platform.add_extension(s_axi_ctrl.get_ios("s_axi_ctrl"))
        self.comb += [
            s_axi_ctrl.connect_to_pads(self.platform.request("s_axi_ctrl"), mode="slave"),
            s_axi_ctrl.connect(s_axi_bus, omit={"addr"}),
            s_axi_bus.aw.addr.eq(s_axi_ctrl.aw.addr[:csr_byte_bits]),
            s_axi_bus.ar.addr.eq(s_axi_ctrl.ar.addr[:csr_byte_bits]),
        ]
        self.bus.add_master(name="s_axi_ctrl", master=s_axi_bus)

        # LiteNPU Hardware Tile Engine + 48-bit `TensorDMAAXI` + On-Chip Scratchpad ----------------
        self.litenpu_cores = []
        for core_idx in range(num_cores):
            core_name = "litenpu" if core_idx == 0 else f"litenpu{core_idx}"
            core = add_litenpu(
                self,
                name                   = core_name,
                mode                   = "axi",
                features               = features,
                tile_m                 = tile_m,
                tile_n                 = tile_n,
                tile_k                 = tile_k,
                simd_k                 = simd_k,
                lanes_n                = lanes_n,
                fifo_depth             = dma_fifo_depth,
                onchip_arena_kb        = onchip_arena_kb,
                vram_bytes             = eff_vram_bytes,
                mem_is_device_local    = bool(int(mem_is_device_local)),
                phys_addr_width        = int(phys_addr_width),
                dma_bus_width          = int(dma_bus_width),
                w4_dsp_lanes           = eff_w4_dsp_lanes,
                small_ram_style        = small_ram_style,
                norm_max_row_bytes     = norm_max_row_bytes,
                resize_max_pixel_bytes = resize_max_pixel_bytes,
                with_irq               = False,
            )
            self.litenpu_cores.append(core)
            dma_io_name = "m_axi_dma" if core_idx == 0 else f"m_axi_dma{core_idx}"
            self.platform.add_extension(core.m_axi.get_ios(dma_io_name))
            self.comb += core.m_axi.connect_to_pads(self.platform.request(dma_io_name), mode="master")
            if core_idx == 0:
                self.comb += self.platform.request("irq").eq(core.irq)
            else:
                irq_io_name = f"irq{core_idx}"
                self.platform.add_extension([(irq_io_name, 0, Pins(1))])
                self.comb += self.platform.request(irq_io_name).eq(core.irq)
        self.litenpu = self.litenpu_cores[0]
        self.add_constant("LITENPU_NUM_CORES", num_cores)


# Build --------------------------------------------------------------------------------------------

def main():
    from litex.build.parser import LiteXArgumentParser
    parser = LiteXArgumentParser(platform=ZynqAXIPlatform, description="LiteNPU Standalone Zynq/ZynqMP AXI4 Verilog IP Exporter.")
    parser.add_target_argument("--sys-clk-freq",           default=100e6, type=float,                                 help="System/AXI clock frequency in Hz.")
    parser.add_target_argument("--mem-is-device-local",    default=0, type=int, choices=[0, 1],                       help="0=Mode 2 Shared PS DDR (S_AXI_HP), 1=Mode 1 Dedicated PL DDR (MIG).")
    parser.add_target_argument("--vram-bytes",             default="0", type=str,                                     help="Optional physical DDR capacity in bytes (0=unbounded 48-bit space).")
    parser.add_target_argument("--dma-bus-width",          default=128, type=int, choices=[32, 64, 128],              help="AXI4 Master m_axi_dma data width in bits.")
    parser.add_target_argument("--phys-addr-width",        default=48, type=int,                                      help="AXI4 Master m_axi_dma byte address width in bits.")
    parser.add_target_argument("--features",               default="FULL", type=str,                                  help="LiteNPU HWFeature expression (e.g. FULL, CNN, VIT, CORE_BASE).")
    parser.add_target_argument("--tile-m",                 default=16, type=int,                                      help="TileEngine output-stationary M tile height.")
    parser.add_target_argument("--tile-n",                 default=16, type=int,                                      help="TileEngine output-stationary N tile width.")
    parser.add_target_argument("--tile-k",                 default=16, type=int,                                      help="TileEngine reduction K sub-tile depth.")
    parser.add_target_argument("--simd-k",                 default=8, type=int,                                       help="SIMD INT8 dot-product width per PE lane.")
    parser.add_target_argument("--lanes-n",                default=8, type=int,                                       help="Number of parallel output-channel PE lanes.")
    parser.add_target_argument("--dma-fifo-depth",         default=32, type=int,                                      help="TensorDMAAXI read/write stream FIFO depth.")
    parser.add_target_argument("--onchip-arena-kb",        default=64, type=int,                                      help="LiteNPU on-chip Block-RAM activation scratchpad in KiB.")
    parser.add_target_argument("--w4-dsp-lanes",           default="auto", type=str,                                  help="High-half W4A8 DSP lane count ('auto' or 0..lanes_n).")
    parser.add_target_argument("--small-ram-style",        default="auto", choices=["auto", "block", "distributed"],  help="Synthesis ram_style for small <=2-port synchronous RAMs.")
    parser.add_target_argument("--num-cores",              default=1, type=int,                                       help="Number of independent LiteNPUCore instances (1..8).")
    parser.add_target_argument("--norm-max-row-bytes",     default=4096, type=int,                                    help="NormReduceEngine maximum row buffer size in bytes.")
    parser.add_target_argument("--resize-max-pixel-bytes", default=1024, type=int,                                    help="DMA2DOpEngine RESIZE_NN maximum pixel buffer size in bytes.")
    parser.add_target_argument("--compile-gateware",       action="store_true",                                       help="Run toolchain gateware synthesis after Verilog IP export.")

    parser.set_defaults(
        cpu_type = "None",
    )
    args = parser.parse_args()

    soc = ZynqLiteNPUAXISoC(
        toolchain              = args.toolchain,
        sys_clk_freq           = args.sys_clk_freq,
        mem_is_device_local    = args.mem_is_device_local,
        vram_bytes             = args.vram_bytes,
        dma_bus_width          = args.dma_bus_width,
        phys_addr_width        = args.phys_addr_width,
        features               = args.features,
        tile_m                 = args.tile_m,
        tile_n                 = args.tile_n,
        tile_k                 = args.tile_k,
        simd_k                 = args.simd_k,
        lanes_n                = args.lanes_n,
        dma_fifo_depth         = args.dma_fifo_depth,
        onchip_arena_kb        = args.onchip_arena_kb,
        w4_dsp_lanes           = args.w4_dsp_lanes,
        small_ram_style        = args.small_ram_style,
        num_cores              = args.num_cores,
        norm_max_row_bytes     = args.norm_max_row_bytes,
        resize_max_pixel_bytes = args.resize_max_pixel_bytes,
        **parser.soc_argdict,
    )
    builder_kwargs = dict(parser.builder_argdict)
    builder_kwargs["compile_software"] = False
    builder_kwargs["compile_gateware"] = (
        bool(args.compile_gateware)
        and (not args.no_compile)
        and (not args.no_compile_gateware)
    )
    builder = Builder(soc, **builder_kwargs)
    if args.build:
        builder.build(build_name="zynq_litenpu_axi", **parser.toolchain_argdict)
        soc_json_path = os.path.join(builder.output_dir, "soc.json")
        if (
            builder.csr_json
            and os.path.isfile(builder.csr_json)
            and os.path.abspath(builder.csr_json) != os.path.abspath(soc_json_path)
        ):
            shutil.copyfile(builder.csr_json, soc_json_path)


if __name__ == "__main__":
    main()
