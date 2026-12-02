#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteX SoC integration wrapper (`LiteXNNCore` and `add_litexnn`) for LiteXNN (Unit U7)."""

from migen import *

from litex.gen import *
from litex.soc.interconnect import wishbone
from litex.soc.interconnect.csr_eventmanager import EventManager, EventSourceProcess

from litexnn.common import DType, HardwareConfig
from litexnn.core.engine import TileEngine
from litexnn.frontend.dma import TensorDMA


# LiteXNN SoC Core Wrapper -------------------------------------------------------------------------

class LiteXNNCore(LiteXModule):
    """Unified LiteXNN hardware accelerator core pairing `TileEngine` (U4) with `TensorDMA` (U5).

    Exposes `self.engine` as its primary CSR submodule so LiteX `AutoCSR` generates
    `CSR_LITEXNN_ENGINE_*` accessors automatically detected by `software/src/litexnn_hal_litex.c`.
    """
    def __init__(
        self,
        cfg: HardwareConfig | None = None,
        rd_port     = None,
        wr_port     = None,
        wb_rd       = None,
        wb_wr       = None,
        fifo_depth  = None,
        with_irq: bool = False,
    ):
        if cfg is None:
            cfg = HardwareConfig()
        self.cfg = cfg

        # Keep `self.engine` declared first so its CSRs start at offset 0x00 of `CSR_<NAME>_BASE`.
        self.engine = TileEngine(cfg)
        self.dma    = TensorDMA(
            rd_port    = rd_port,
            wr_port    = wr_port,
            wb_rd      = wb_rd,
            wb_wr      = wb_wr,
            fifo_depth = fifo_depth,
        )
        self.irq = Signal()

        if with_irq:
            self.ev      = EventManager()
            self.ev.done = EventSourceProcess(
                edge        = "rising",
                description = "Tile Engine tile completion rising-edge interrupt.",
            )
            self.ev.finalize()

        # # #

        self.comb += self.dma.connect_engine(self.engine)
        if with_irq:
            self.comb += [
                self.ev.done.trigger.eq(self.engine.status.fields.done),
                self.irq.eq(self.ev.irq | self.engine.irq),
            ]
        else:
            self.comb += self.irq.eq(self.engine.irq)


# SoC Integration Helper ---------------------------------------------------------------------------

def add_litexnn(
    soc,
    name: str = "litexnn",
    mode: str = "auto",
    tile_m: int = 16,
    tile_n: int = 16,
    tile_k: int = 16,
    simd_k: int = 8,
    lanes_n: int = 8,
    fifo_depth: int = 32,
    supported_dtypes: tuple[DType, ...] = (DType.INT8,),
    with_irq: bool = False,
) -> LiteXNNCore:
    """Attach a `LiteXNNCore` accelerator to a LiteX `SoCCore` / `SoCMini` instance.

    Parameters
    ----------
    soc : SoCCore
        Target LiteX SoC instance.
    name : str
        Submodule and CSR region name (default `"litexnn"` -> `CSR_LITEXNN_BASE`).
    mode : {"auto", "native", "wishbone"}
        DMA backend selection. `"auto"` selects `"native"` (`LiteDRAMNativePort`) when `soc.sdram`
        is present and falls back to `"wishbone"` otherwise.
    """
    if mode == "auto":
        resolved_mode = "native" if hasattr(soc, "sdram") else "wishbone"
    elif mode in ("native", "wishbone"):
        resolved_mode = mode
    else:
        raise ValueError(
            f"Unsupported LiteXNN DMA mode={mode!r}; expected 'auto', 'native', or 'wishbone'."
        )

    soc.check_if_exists(name)

    if resolved_mode == "native":
        if not hasattr(soc, "sdram"):
            raise ValueError("LiteXNN mode='native' requires `soc.sdram` (LiteDRAM crossbar).")
        rd_port       = soc.sdram.crossbar.get_port(mode="read")
        wr_port       = soc.sdram.crossbar.get_port(mode="write")
        dma_bus_width = rd_port.data_width
        eff_simd_k    = min(simd_k, dma_bus_width // 8)
        cfg = HardwareConfig(
            tile_m           = tile_m,
            tile_n           = tile_n,
            tile_k           = tile_k,
            simd_k           = eff_simd_k,
            lanes_n          = lanes_n,
            dma_bus_width    = dma_bus_width,
            supported_dtypes = supported_dtypes,
        )
        core = LiteXNNCore(
            cfg        = cfg,
            rd_port    = rd_port,
            wr_port    = wr_port,
            fifo_depth = fifo_depth,
            with_irq   = with_irq,
        )
        soc.add_module(name=name, module=core)
        soc.add_constant(f"{name.upper()}_DMA_NATIVE")
    else:
        dma_bus_width = soc.bus.data_width
        eff_simd_k    = min(simd_k, dma_bus_width // 8)
        wb_rd = wishbone.Interface(
            data_width    = soc.bus.data_width,
            address_width = soc.bus.address_width,
            addressing    = soc.bus.addressing,
        )
        wb_wr = wishbone.Interface(
            data_width    = soc.bus.data_width,
            address_width = soc.bus.address_width,
            addressing    = soc.bus.addressing,
        )
        cfg = HardwareConfig(
            tile_m           = tile_m,
            tile_n           = tile_n,
            tile_k           = tile_k,
            simd_k           = eff_simd_k,
            lanes_n          = lanes_n,
            dma_bus_width    = dma_bus_width,
            supported_dtypes = supported_dtypes,
        )
        core = LiteXNNCore(
            cfg        = cfg,
            wb_rd      = wb_rd,
            wb_wr      = wb_wr,
            fifo_depth = fifo_depth,
            with_irq   = with_irq,
        )
        soc.bus.add_master(name=f"{name}_rd", master=wb_rd)
        soc.bus.add_master(name=f"{name}_wr", master=wb_wr)
        soc.add_module(name=name, module=core)
        soc.add_constant(f"{name.upper()}_DMA_WISHBONE")

    if with_irq and soc.irq.enabled:
        soc.irq.add(name, use_loc_if_exists=True)

    return core
