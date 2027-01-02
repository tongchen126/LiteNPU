#!/usr/bin/env python3

#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# LiteNPU Vivado MIG DDR4 PCIe Gen3/Gen2 x4 FPGA Accelerator SoC Target for the AliExpress
# RK-XCKU5P board (XCKU5P-FFVB676-2-I).
#
# Architecture:
#   - Board clocking (`MIGCRG`): Drives `cd_sys` (100 MHz) and optional asynchronous `cd_npu`
#     (default 125.0 MHz) from onboard `clk200` (`USPMMCM(speedgrade=-2)`) while exposing the same
#     buffered 200 MHz clock to the MIG DDR4 IP (`System_Clock=No_Buffer`). The MIG reset is
#     independent of MIG outputs, so the SoC boots and calibrates DDR4-2666 before host PCIe
#     enumeration.
#   - Vivado MIG DDR4-2666 (`RKXCKU5PMIG`): 32-bit DDR4 (`2x MT40A512M16LY-075`, 2 GiB) exposed as a
#     256-bit AXI4 slave in the 333.25 MHz `ui` clock domain. A checked 48->31-bit `MIGAXIAdapter`
#     rejects upper-bit/out-of-range requests with DECERR and never truncates addresses. MIG
#     `AxiNarrowBurst=true` supports the 32-bit CPU and 128-bit PCIe DMA narrow transactions.
#   - Flat AXI4 fabric (`ui` domain): CPU main memory (`CPUAXIMemoryBridge`: readiness-gated 32-bit
#     Wishbone -> 32-bit AXI -> 256-bit AXI up-converter), PCIe host DMA (`VRAMDMAAXIBridge`: 128-bit
#     AXI4 -> 256-bit AXI up-converter) and every LiteNPU core (256-bit AXI4 in `npu`/`sys`) all stay
#     at 256-bit AXI4 / 48-bit byte addresses / ID width 1 across `LiteNPUAXIClockDomainCrossing`
#     (synchronous-read BRAM `AsyncFIFOBuffered` data channels) and registered AXI4 slices. By default
#     (`--mig-axi-id-width 4`), `MIGMultiIDAXIInterconnect` stamps `ID = master_idx` with zero drain
#     bubbles onto the multi-ID `MIGAXIAdapter`/MIG AXI slave; `--mig-axi-id-width 1` restores the
#     legacy `MIGFairAXIInterconnect` single-ID rollback path. No LiteDRAM `add_sdram`/`USPDDRPHY` is
#     used.
#   - Minimal Cacheless Boot Micro-Core (`VexRiscv_Min`, `l2_size=0`, serial UART 115200): Executes
#     auto-compiled `software/pcie_boot_rom/` from BRAM `integrated_rom`. The ROM polls the generic
#     `mem_status.ready` CSR (slot 23 / BAR0 offset 0xB800) until MIG calibration completes and the UI
#     reset releases; CPU `main_ram` accesses are also stalled/errored by `CPUAXIMemoryBridge` until
#     `mem_status.ready` is asserted.
#   - Host PCIe Subsystem (`USPPCIEPHY`, 128-bit, 1 MiB BAR0 32-bit CSR MMIO + 128-bit
#     `LitePCIeDMA` bridged via `VRAMDMAAXIBridge`, plus `MSIPulseRearmAdapter` wiring
#     `LiteNPUCore.irq` into `LitePCIeMSI`). The BAR0 CSR map is identical to the other PCIe targets so
#     the same kernel driver / userspace backend is used.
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

from litex.soc.cores.dna import USDNA

from litex.soc.interconnect import stream, wishbone
from litex.soc.interconnect.axi import (
    AXIInterface,
    AXIUpConverter,
)

from litepcie.phy.usppciephy import USPPCIEPHY
from litepcie.software import generate_litepcie_software

from litenpu.soc import (
    MSIPulseRearmAdapter,
    VRAMDMAAXIBridge,
    add_litenpu,
    add_litenpu_jtag_cable,
    litenpu_pcie_csr_map,
)
from litenpu.soc.integration import LiteNPUAXIClockDomainCrossing
from litenpu.targets.rk_xcku5p_litenpu_baremetal import (
    _JTAG_CABLE,
    _add_board_io,
    _add_spi_flash,
    _add_sysmon,
)
from litenpu.targets._rk_xcku5p_mig import (
    CPUAXIMemoryBridge,
    MIGCRG,
    MIGFairAXIInterconnect,
    MIGMultiIDAXIInterconnect,
    RKXCKU5PMIG,
    RK_XCKU5P_MAIN_RAM_BASE,
    RK_XCKU5P_MAIN_RAM_SIZE,
    RK_XCKU5P_MIG_DEFAULT_AXI_ID_WIDTH,
    RK_XCKU5P_MIG_DEFAULT_BURST_QUANTUM,
    RK_XCKU5P_MIG_DEFAULT_MAX_OUTSTANDING_READS,
    RK_XCKU5P_MIG_DEFAULT_MAX_OUTSTANDING_WRITES,
    RK_XCKU5P_MIG_SUPPORTED_AXI_ID_WIDTHS,
)

# Constants ----------------------------------------------------------------------------------------

# 2 GiB device-local DDR4 (2x MT40A512M16LY-075, 32-bit).
_VRAM_BYTES = 2 * 1024**3

# Registered AXI4 Slice ---------------------------------------------------------------------------

class _AXIStreamRegisterSlice(LiteXModule):
    """Single-entry registered AXI stream slice (valid/payload registered, ready combinational)."""
    def __init__(self, src, dst, clock_domain="sys"):
        self.buf = buf = stream.Endpoint(src.description)
        valid = Signal()

        self.comb += [
            dst.valid.eq(valid),
            src.ready.eq(~valid | dst.ready),
            *buf.connect(dst, omit={"valid", "ready"}),
        ]

        sync = getattr(self.sync, clock_domain)
        sync += [
            If(src.valid & src.ready,
                valid.eq(1),
                *src.connect(buf, omit={"valid", "ready"}),
            ).Elif(valid & dst.ready,
                valid.eq(0),
            )
        ]

class _AXIRegisterSlice(LiteXModule):
    """One-stage AXI4 register slice (AW/W/AR forward, B/R backward)."""
    def __init__(self, master, slave, clock_domain="ui"):
        for channel, master_to_slave in (
            ("aw", True), ("w", True), ("b", False), ("ar", True), ("r", False),
        ):
            master_ep = getattr(master, channel)
            slave_ep  = getattr(slave, channel)
            src, dst = (master_ep, slave_ep) if master_to_slave else (slave_ep, master_ep)
            setattr(self, f"{channel}_slice", _AXIStreamRegisterSlice(
                src, dst, clock_domain=clock_domain,
            ))

# LiteNPUPCIeSoC -----------------------------------------------------------------------------------

class LiteNPUPCIeSoC(SoCCore):
    # BAR0 CSR map pinned by `driver/kernel/bus/npu_pci.c` (one map shared by all PCIe targets; only
    # slot 14, the board GPIO bank, is board specific).
    csr_map = litenpu_pcie_csr_map(board_gpio="buttons")

    def __init__(
        self,
        toolchain            = "vivado",
        sys_clk_freq         = 100e6,
        npu_clk_freq         = 125e6,
        with_cdc_xdc         = True,
        pcie_speed           = "gen3",
        pcie_dma_addr_width  = 64,
        dma_buffering_depth  = 4096,
        max_pending_requests = 8,
        msi_rearm_cycles     = 100000,
        num_cores            = 1,
        features             = "CNN",
        tile_m               = 32,
        tile_n               = 32,
        tile_k               = 32,
        simd_k               = 16,
        lanes_n              = 16,
        dma_fifo_depth             = 64,
        scratchpad_fifo_depth      = 32,
        scratchpad_ram_style       = "ultra",
        pcie_bridge_fifo_depth     = 64,
        axi_cdc_data_depth         = 64,
        axi_cdc_cmd_depth          = 16,
        mig_axi_id_width           = RK_XCKU5P_MIG_DEFAULT_AXI_ID_WIDTH,
        mig_burst_quantum          = RK_XCKU5P_MIG_DEFAULT_BURST_QUANTUM,
        mig_max_outstanding_reads  = RK_XCKU5P_MIG_DEFAULT_MAX_OUTSTANDING_READS,
        mig_max_outstanding_writes = RK_XCKU5P_MIG_DEFAULT_MAX_OUTSTANDING_WRITES,
        engine_num_slots           = 3,
        engine_prefetch_depth      = 2,
        dma_pipelined_issue        = True,
        dma_coalesce_rows          = True,
        onchip_arena_kb            = 128,
        phys_addr_width            = 48,
        w4_dsp_lanes               = 16,
        small_ram_style            = "block",
        norm_max_row_bytes         = 4096,
        resize_max_pixel_bytes     = 1024,
        with_standard_bios         = False,
        with_dna                   = False,
        with_xadc                  = True,
        with_led_chaser            = True,
        with_buttons               = False,
        with_spi_flash             = False,
        **kwargs,
    ):
        if pcie_speed not in ("gen2", "gen3"):
            raise ValueError(f"Unsupported pcie_speed={pcie_speed!r}; expected 'gen2' or 'gen3'.")
        if pcie_dma_addr_width not in (32, 64):
            raise ValueError(f"Unsupported pcie_dma_addr_width={pcie_dma_addr_width}; expected 32 or 64.")
        if isinstance(num_cores, bool) or not (1 <= int(num_cores) <= 8):
            raise ValueError(f"Unsupported num_cores={num_cores}; expected integer in 1..8.")
        if scratchpad_ram_style not in ("auto", "block", "ultra"):
            raise ValueError(
                f"Unsupported scratchpad_ram_style={scratchpad_ram_style!r}; expected 'auto', 'block', or 'ultra'."
            )
        if isinstance(pcie_bridge_fifo_depth, bool) or int(pcie_bridge_fifo_depth) < 2:
            raise ValueError(
                f"Unsupported pcie_bridge_fifo_depth={pcie_bridge_fifo_depth}; expected integer >= 2."
            )
        if isinstance(engine_num_slots, bool) or int(engine_num_slots) not in (2, 3, 4):
            raise ValueError(
                f"Unsupported engine_num_slots={engine_num_slots}; expected integer in (2, 3, 4)."
            )
        if isinstance(engine_prefetch_depth, bool) or int(engine_prefetch_depth) not in (1, 2, 3, 4):
            raise ValueError(
                f"Unsupported engine_prefetch_depth={engine_prefetch_depth}; expected integer in (1, 2, 3, 4)."
            )
        if int(engine_prefetch_depth) > int(engine_num_slots):
            raise ValueError(
                f"Unsupported engine_prefetch_depth={engine_prefetch_depth} > engine_num_slots={engine_num_slots}; "
                "expected 1 <= engine_prefetch_depth <= engine_num_slots."
            )
        if not isinstance(dma_pipelined_issue, bool):
            raise ValueError(
                f"Unsupported dma_pipelined_issue={dma_pipelined_issue!r}; expected bool."
            )
        if not isinstance(dma_coalesce_rows, bool):
            raise ValueError(
                f"Unsupported dma_coalesce_rows={dma_coalesce_rows!r}; expected bool."
            )
        if (
            isinstance(mig_axi_id_width, bool)
            or not isinstance(mig_axi_id_width, int)
            or mig_axi_id_width not in RK_XCKU5P_MIG_SUPPORTED_AXI_ID_WIDTHS
        ):
            raise ValueError(
                f"Unsupported mig_axi_id_width={mig_axi_id_width!r}; expected one of "
                f"{RK_XCKU5P_MIG_SUPPORTED_AXI_ID_WIDTHS}."
            )
        num_cores              = int(num_cores)
        pcie_bridge_fifo_depth = int(pcie_bridge_fifo_depth)
        engine_num_slots       = int(engine_num_slots)
        engine_prefetch_depth  = int(engine_prefetch_depth)
        mig_axi_id_width       = int(mig_axi_id_width)

        platform = aliexpress_rk_xcku5p.Platform(toolchain=toolchain)
        self.with_std_bios = bool(with_standard_bios)

        # PCIe user clock frequency (USPPCIEPHY 128-bit AXIS datapath): Gen3 x4 = 250 MHz,
        # Gen2 x4 = 125 MHz. Used by the extended CDC XDC constraints for the `pcie` domain.
        pcie_clk_freq = {"gen2": 125e6, "gen3": 250e6}[pcie_speed]

        # CRG (Offline-Safe Onboard `clk200` MMCM + independent MIG reset) -------------------------
        self.crg = MIGCRG(
            platform,
            sys_clk_freq,
            npu_clk_freq          = npu_clk_freq,
            with_cdc_xdc          = with_cdc_xdc,
            ui_clk_freq           = 333.25e6,
            cdc_extra_clk_domains = {"pcie": pcie_clk_freq},
        )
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
            f"LiteNPU MIG PCIe {pcie_speed.capitalize()}x4 SoC on RK-XCKU5P ({sys_clk_freq/1e6:.1f}MHz DDR4-32b{npu_tag})",
        )
        SoCCore.__init__(
            self,
            platform,
            sys_clk_freq,
            **kwargs,
        )
        add_litenpu_jtag_cable(self, _JTAG_CABLE)

        # SYSMONE4 (Enabled by default for live die temperature & VCCINT telemetry) ---------------
        if with_xadc:
            _add_sysmon(self)

        # DNA --------------------------------------------------------------------------------------
        if with_dna:
            self.dna = USDNA()
            self.dna.add_timing_constraints(platform, sys_clk_freq, self.crg.cd_sys.clk)

        if self.integrated_main_ram_size:
            raise ValueError("LiteNPUPCIeSoC requires external MIG DDR4 SDRAM (`integrated_main_ram_size == 0`).")

        # Vivado MIG DDR4-2666 (2 GiB Device-Local VRAM, 256-bit AXI4 slave in `ui` domain) --------
        # Master count on the UI AXI fabric: cpu_mem_bridge + num_cores LiteNPU cores + vram_dma.
        num_axi_masters = num_cores + 2
        self.mig = RKXCKU5PMIG(
            platform,
            clk200_i               = self.crg.mig_clk200_i,
            sys_rst                = self.crg.mig_sys_rst,
            fabric_address_width   = 48,
            mig_address_width      = 31,
            axi_id_width           = mig_axi_id_width,
            num_tracked_ids        = num_axi_masters if mig_axi_id_width > 1 else 1,
            max_outstanding_reads  = mig_max_outstanding_reads,
            max_outstanding_writes = mig_max_outstanding_writes,
        )
        # Top-level attribute name defines the CSR bank `mem_status` (slot 23 / BAR0 0xB800).
        self.mem_status = self.mig.make_mem_status(clock_domain="sys")

        # CPU Main-Memory Window (`main_ram` at 0x4000_0000, 1 GiB) --------------------------------
        main_ram_region = SoCRegion(
            origin = RK_XCKU5P_MAIN_RAM_BASE,
            size   = RK_XCKU5P_MAIN_RAM_SIZE,
            mode   = "rwx",
        )
        self.bus.add_region("main_ram", main_ram_region)
        wb_main_ram = wishbone.Interface(
            data_width    = self.bus.data_width,
            address_width = 32,
            addressing    = "word",
        )
        self.bus.add_slave(name="main_ram", slave=wb_main_ram)

        cpu_axi_sys = AXIInterface(
            data_width    = 256,
            address_width = 48,
            addressing    = "byte",
            id_width      = 1,
            version       = "axi4",
            clock_domain  = "sys",
        )
        self.cpu_mem_bridge = CPUAXIMemoryBridge(
            wishbone     = wb_main_ram,
            axi          = cpu_axi_sys,
            mem_ready    = self.mem_status.ready,
            base_address = RK_XCKU5P_MAIN_RAM_BASE,
            window_size  = RK_XCKU5P_MAIN_RAM_SIZE,
            clock_domain = "sys",
        )
        cpu_axi_ui_fifo = AXIInterface(
            data_width    = 256,
            address_width = 48,
            addressing    = "byte",
            id_width      = 1,
            version       = "axi4",
            clock_domain  = "ui",
        )
        cpu_axi_ui = AXIInterface(
            data_width    = 256,
            address_width = 48,
            addressing    = "byte",
            id_width      = 1,
            version       = "axi4",
            clock_domain  = "ui",
        )
        self.cpu_mem_axi_cdc = LiteNPUAXIClockDomainCrossing(
            master     = cpu_axi_sys,
            slave      = cpu_axi_ui_fifo,
            cd_from    = "sys",
            cd_to      = "ui",
            role       = "cpu",
            cmd_depth  = axi_cdc_cmd_depth,
            data_depth = axi_cdc_data_depth,
            bram_fifo  = True,
        )
        self.cpu_mem_axi_slice = _AXIRegisterSlice(
            master       = cpu_axi_ui_fifo,
            slave        = cpu_axi_ui,
            clock_domain = "ui",
        )

        # LiteNPU Hardware Tile Engine(s) + AXI TensorDMA + On-Chip Scratchpad ---------------------
        axi_masters = [cpu_axi_ui]
        msis        = {}
        for core_idx in range(num_cores):
            core_name = "litenpu" if core_idx == 0 else f"litenpu{core_idx}"
            msi_name  = "litenpu_msi" if core_idx == 0 else f"litenpu_msi{core_idx}"
            core_axi = AXIInterface(
                data_width    = 256,
                address_width = 48,
                addressing    = "byte",
                id_width      = 1,
                version       = "axi4",
                clock_domain  = npu_cd,
            )
            core = add_litenpu(
                self,
                name                = core_name,
                mode                = "axi",
                m_axi               = core_axi,
                mem_is_device_local = True,
                vram_bytes          = _VRAM_BYTES,
                phys_addr_width     = phys_addr_width,
                dma_phys_offset     = 0,
                features            = features,
                tile_m              = tile_m,
                tile_n              = tile_n,
                tile_k              = tile_k,
                simd_k              = simd_k,
                lanes_n             = lanes_n,
                fifo_depth             = dma_fifo_depth,
                scratchpad_fifo_depth  = scratchpad_fifo_depth,
                scratchpad_ram_style   = scratchpad_ram_style,
                engine_num_slots       = engine_num_slots,
                engine_prefetch_depth  = engine_prefetch_depth,
                dma_pipelined_issue    = dma_pipelined_issue,
                dma_coalesce_rows      = dma_coalesce_rows,
                onchip_arena_kb        = onchip_arena_kb,
                clock_domain        = npu_cd,
                npu_clk_freq        = eff_npu_freq,
                with_irq            = False,
                w4_dsp_lanes           = w4_dsp_lanes,
                small_ram_style        = small_ram_style,
                norm_max_row_bytes     = norm_max_row_bytes,
                resize_max_pixel_bytes = resize_max_pixel_bytes,
            )

            core_axi_cdc_in = AXIInterface(
                data_width    = 256,
                address_width = 48,
                addressing    = "byte",
                id_width      = 1,
                version       = "axi4",
                clock_domain  = npu_cd,
            )
            setattr(self, f"{core_name}_axi_core_slice", _AXIRegisterSlice(
                master       = core_axi,
                slave        = core_axi_cdc_in,
                clock_domain = npu_cd,
            ))

            core_axi_ui_fifo = AXIInterface(
                data_width    = 256,
                address_width = 48,
                addressing    = "byte",
                id_width      = 1,
                version       = "axi4",
                clock_domain  = "ui",
            )
            setattr(self, f"{core_name}_axi_cdc", LiteNPUAXIClockDomainCrossing(
                master     = core_axi_cdc_in,
                slave      = core_axi_ui_fifo,
                cd_from    = npu_cd,
                cd_to      = "ui",
                role       = "core",
                cmd_depth  = axi_cdc_cmd_depth,
                data_depth = axi_cdc_data_depth,
                bram_fifo  = True,
            ))
            core_axi_ui = AXIInterface(
                data_width    = 256,
                address_width = 48,
                addressing    = "byte",
                id_width      = 1,
                version       = "axi4",
                clock_domain  = "ui",
            )
            setattr(self, f"{core_name}_axi_ui_slice", _AXIRegisterSlice(
                master       = core_axi_ui_fifo,
                slave        = core_axi_ui,
                clock_domain = "ui",
            ))
            axi_masters.append(core_axi_ui)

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

        # 64-Bit Direct PCIe <-> AXI4 VRAM DMA Bridge (`VRAMDMAAXIBridge`, 128-bit sys domain) ------
        # The host DMA path stays 128-bit (16-byte aligned, as required by the kernel driver); an
        # AXIUpConverter merges bursts to the 256-bit/48-bit fabric before the sys->ui AXI CDC.
        vram_axi_sys = AXIInterface(
            data_width    = 128,
            address_width = 48,
            addressing    = "byte",
            id_width      = 1,
            version       = "axi4",
            clock_domain  = "sys",
        )
        self.vram_dma = VRAMDMAAXIBridge(
            m_axi          = vram_axi_sys,
            pcie_dma       = self.pcie_dma0,
            fifo_depth     = pcie_bridge_fifo_depth,
            fifo_ram_style = small_ram_style,
            vram_bytes     = _VRAM_BYTES,
        )
        vram_axi_up_sys = AXIInterface(
            data_width    = 256,
            address_width = 48,
            addressing    = "byte",
            id_width      = 1,
            version       = "axi4",
            clock_domain  = "sys",
        )
        self.vram_dma_axi_up = AXIUpConverter(
            vram_axi_sys,
            vram_axi_up_sys,
            merge_bursts = True,
        )
        vram_axi_ui_fifo = AXIInterface(
            data_width    = 256,
            address_width = 48,
            addressing    = "byte",
            id_width      = 1,
            version       = "axi4",
            clock_domain  = "ui",
        )
        vram_axi_ui = AXIInterface(
            data_width    = 256,
            address_width = 48,
            addressing    = "byte",
            id_width      = 1,
            version       = "axi4",
            clock_domain  = "ui",
        )
        self.vram_dma_axi_cdc = LiteNPUAXIClockDomainCrossing(
            master     = vram_axi_up_sys,
            slave      = vram_axi_ui_fifo,
            cd_from    = "sys",
            cd_to      = "ui",
            role       = "pcie",
            cmd_depth  = axi_cdc_cmd_depth,
            data_depth = axi_cdc_data_depth,
            bram_fifo  = True,
        )
        self.vram_dma_axi_slice = _AXIRegisterSlice(
            master       = vram_axi_ui_fifo,
            slave        = vram_axi_ui,
            clock_domain = "ui",
        )
        axi_masters.append(vram_axi_ui)

        # Flat AXI4 Fabric (`ui` domain, 256-bit, 48-bit byte address; upstream masters stay ID=1) --
        assert len(axi_masters) == num_axi_masters
        if mig_axi_id_width > 1:
            # Zero-drain-bubble work-conserving multi-ID interconnect (`ID = master_idx` onto
            # `AxiIDWidth=4` MIG; ADR-0025A RW-1.3).
            self.axi_fabric = MIGMultiIDAXIInterconnect(
                masters       = axi_masters,
                slave         = self.mig.axi,
                burst_quantum = mig_burst_quantum,
                clock_domain  = "ui",
            )
        else:
            # Legacy Build-A/B single-ID (`AxiIDWidth=1`) burst-quantum fair rollback interconnect.
            self.axi_fabric = MIGFairAXIInterconnect(
                masters        = axi_masters,
                slaves         = [(lambda _addr: 1, self.mig.axi)],
                burst_quantum  = mig_burst_quantum,
                timeout_cycles = 1_000_000,
                clock_domain   = "ui",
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

    # Auto-Compile & Embed Onboard MIG DDR4 + CommandRing v2 0-ULP Self-Test ROM ---------------------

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
    parser = LiteXArgumentParser(platform=aliexpress_rk_xcku5p.Platform, description="LiteNPU MIG DDR4 PCIe Accelerator SoC on RK-XCKU5P.")
    parser.add_target_argument("--sys-clk-freq",               default=100e6, type=float,                                   help="System clock frequency in Hz.")
    parser.add_target_argument("--npu-clk-freq",               default=125e6, type=float,                                   help="TileEngine NPU clock frequency in Hz (0 or sys-clk-freq = synchronous).")
    parser.add_target_argument("--no-cdc-xdc",                 action="store_false", dest="with_cdc_xdc",                   help="Disable Phase 1 CDC XDC constraints (Vivado, async NPU clock; enabled by default).")
    parser.add_target_argument("--pcie-speed",                 default="gen3", choices=["gen2", "gen3"],                    help="PCIe link speed (x4 lanes).")
    parser.add_target_argument("--pcie-dma-addr-width",        default=64, type=int, choices=[32, 64],                      help="PCIe Host DMA physical address width in bits (32 or 64; 32 requires loading litenpu_npu.ko with dma_addr_bits=32).")
    parser.add_target_argument("--dma-buffering-depth",        default=4096, type=int,                                      help="LitePCIeDMA stream buffering FIFO size in bytes.")
    parser.add_target_argument("--max-pending-requests",       default=8, type=int,                                         help="Maximum in-flight PCIe non-posted read requests.")
    parser.add_target_argument("--msi-rearm-cycles",           default=100000, type=int,                                    help="MSIPulseRearmAdapter fallback re-arm timeout in sys_clk cycles.")
    parser.add_target_argument("--num-cores",                  default=1, type=int,                                         help="Number of independent LiteNPU cores (1..8).")
    parser.add_target_argument("--features",                   default="CNN", type=str,                                     help="LiteNPU HWFeature expression (e.g. CNN, CORE_BASE, FULL).")
    parser.add_target_argument("--tile-m",                     default=32, type=int,                                        help="TileEngine output-stationary M tile height.")
    parser.add_target_argument("--tile-n",                     default=32, type=int,                                        help="TileEngine output-stationary N tile width (multiple of 32 in AXI mode).")
    parser.add_target_argument("--tile-k",                     default=32, type=int,                                        help="TileEngine reduction K sub-tile depth (multiple of 32 in AXI mode).")
    parser.add_target_argument("--simd-k",                     default=16, type=int,                                        help="SIMD INT8 dot-product width per PE lane.")
    parser.add_target_argument("--lanes-n",                    default=16, type=int,                                        help="Number of parallel output-channel PE lanes.")
    parser.add_target_argument("--dma-fifo-depth",             default=64, type=int,                                        help="TensorDMA stream FIFO depth.")
    parser.add_target_argument("--scratchpad-fifo-depth",      default=32, type=int,                                        help="OnChipArenaScratchpad read/write FIFO depth (default 32, fallback 8).")
    parser.add_target_argument("--scratchpad-ram-style",       default="ultra", choices=["auto", "block", "ultra"],         help="Synthesis ram_style for OnChipArenaScratchpad backing RAM.")
    parser.add_target_argument("--pcie-bridge-fifo-depth",     default=64, type=int,                                        help="VRAMDMAAXIBridge H2C/C2H stream FIFO depth.")
    parser.add_target_argument("--axi-cdc-data-depth",         default=64, type=int,                                        help="AXI4 CDC W/R data-channel AsyncFIFOBuffered depth (power of 2 >= 4).")
    parser.add_target_argument("--axi-cdc-cmd-depth",          default=16, type=int,                                        help="AXI4 CDC AW/B/AR command/response-channel FIFO depth (power of 2 >= 4).")
    parser.add_target_argument("--mig-axi-id-width",           default=4, type=int, choices=[1, 4],                         help="MIG DDR4 AXI ID width in bits (4=multi-ID interleaving default, 1=legacy Build-A/B single-ID rollback).")
    parser.add_target_argument("--mig-burst-quantum",          default=8, type=int,                                         help="MIG AXI fabric per-master burst quantum (0=1-burst RR / disabled, 1..16).")
    parser.add_target_argument("--mig-max-outstanding-reads",  default=8, type=int,                                         help="MIGAXIAdapter max in-flight reads per tracked ID (1..16; default 8).")
    parser.add_target_argument("--mig-max-outstanding-writes", default=4, type=int,                                         help="MIGAXIAdapter max in-flight writes per tracked ID (1..16; default 4).")
    parser.add_target_argument("--engine-num-slots",           default=3, type=int, choices=[2, 3, 4],                      help="TileEngine K-tile buffer slots (2=legacy, 3=Build-B default, 4=quad; 0 extra RAMB36 on 32x32x32@256b).")
    parser.add_target_argument("--engine-prefetch-depth",      default=2, type=int, choices=[1, 2, 3, 4],                   help="TileEngine dense-GEMM cross-K prefetch depth (1=legacy fallback, 2=default, 3..4=multi-K; <= engine-num-slots).")
    parser.add_target_argument("--dma-pipelined-issue",        action="store_true",  dest="dma_pipelined_issue",            help="Enable TensorDMAAXI pipelined AR/AW/W command issue (Build-B default).")
    parser.add_target_argument("--no-dma-pipelined-issue",     action="store_false", dest="dma_pipelined_issue",            help="Disable TensorDMAAXI pipelined command issue (Build-A single-issue FSM rollback).")
    parser.add_target_argument("--dma-coalesce-rows",          action="store_true",  dest="dma_coalesce_rows",              help="Enable TensorDMAAXI contiguous cross-row burst coalescing (Build-B default).")
    parser.add_target_argument("--no-dma-coalesce-rows",       action="store_false", dest="dma_coalesce_rows",              help="Disable TensorDMAAXI contiguous cross-row coalescing (Build-A per-row rollback).")
    parser.add_target_argument("--onchip-arena-kb",            default=128, type=int,                                       help="LiteNPU on-chip activation scratchpad in KiB.")
    parser.add_target_argument("--phys-addr-width",            default=48, type=int,                                        help="Physical DMA byte address width in bits (32..48 for MIG AXI fabric).")
    parser.add_target_argument("--w4-dsp-lanes",               default="16", type=str,                                      help="High-half W4A8 DSP lane count ('auto' or 0..lanes_n).")
    parser.add_target_argument("--small-ram-style",            default="block", choices=["auto", "block", "distributed"],   help="Synthesis ram_style for small <=2-port synchronous RAMs.")
    parser.add_target_argument("--norm-max-row-bytes",         default=4096, type=int,                                      help="NormReduceEngine maximum row buffer size in bytes.")
    parser.add_target_argument("--resize-max-pixel-bytes",     default=1024, type=int,                                      help="DMA2DOpEngine RESIZE_NN maximum pixel buffer size in bytes.")
    parser.add_target_argument("--with-standard-bios",         action="store_true",                                         help="Embed standard LiteX interactive BIOS instead of pcie_boot_rom.")
    parser.add_target_argument("--driver",                     action="store_true",                                         help="Generate LitePCIe kernel/user software headers in <output-dir>/driver.")
    parser.add_target_argument("--with-dna",                   action="store_true",                                         help="Enable UltraScale+ DNA.")
    parser.add_target_argument("--with-xadc",                  action="store_true",                                         help="Enable UltraScale+ SYSMONE4 (enabled by default).")
    parser.add_target_argument("--without-xadc",               action="store_true",                                         help="Disable UltraScale+ SYSMONE4.")
    parser.add_target_argument("--with-buttons",               action="store_true",                                         help="Enable user buttons as GPIO inputs.")
    parser.add_target_argument("--with-spi-flash",             action="store_true",                                         help="Enable memory-mapped SPI Flash (MX25U51245G).")

    parser.set_defaults(
        with_cdc_xdc                         = True,
        dma_pipelined_issue                  = True,
        dma_coalesce_rows                    = True,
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
        with_cdc_xdc           = args.with_cdc_xdc,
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
        dma_fifo_depth             = args.dma_fifo_depth,
        scratchpad_fifo_depth      = args.scratchpad_fifo_depth,
        scratchpad_ram_style       = args.scratchpad_ram_style,
        pcie_bridge_fifo_depth     = args.pcie_bridge_fifo_depth,
        axi_cdc_data_depth         = args.axi_cdc_data_depth,
        axi_cdc_cmd_depth          = args.axi_cdc_cmd_depth,
        mig_axi_id_width           = args.mig_axi_id_width,
        mig_burst_quantum          = args.mig_burst_quantum,
        mig_max_outstanding_reads  = args.mig_max_outstanding_reads,
        mig_max_outstanding_writes = args.mig_max_outstanding_writes,
        engine_num_slots           = args.engine_num_slots,
        engine_prefetch_depth      = args.engine_prefetch_depth,
        dma_pipelined_issue        = args.dma_pipelined_issue,
        dma_coalesce_rows          = args.dma_coalesce_rows,
        onchip_arena_kb            = args.onchip_arena_kb,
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
