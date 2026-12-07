#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteX SoC integration wrapper (`LiteXNNCore` and `add_litexnn`) for LiteXNN (Unit U7)."""

from migen import *

from litex.gen import *
from litex.soc.interconnect import wishbone
from litex.soc.interconnect.csr import *
from litex.soc.interconnect.csr_eventmanager import EventManager, EventSourceProcess

from litexnn.common import DType, HWFeature, HardwareConfig
from litexnn.core.engine import TileEngine
from litexnn.frontend.dma import TensorDMA


# Job Scheduler CSR Bank ---------------------------------------------------------------------------

class SchedulerCSR(LiteXModule):
    """Hardware-backed atomic pending job counter & table pointer CSR bank for the soft-core scheduler."""
    def __init__(self):
        self.pending = CSRStatus(
            32,
            description="Signed 32-bit pending job count polled by the soft-core scheduler.",
        )
        self.pending_set = CSRStorage(
            32,
            description="Write non-negative count to initialize/reset pending job count.",
        )
        self.pending_delta = CSRStorage(
            32,
            description="Write signed 32-bit delta (+k on add, -1 on complete/cancel) atomically.",
        )
        self.table_base = CSRStorage(
            32,
            reset=0,
            description="Physical DDR base address of the 64B-aligned litexnn_job_table_t.",
        )
        self.status = CSRStorage(
            32,
            reset=0,
            description="Scheduler telemetry status word updated by soft-core.",
        )

        # # #

        pending_cnt = Signal((32, True), reset=0)
        set_val     = Signal((32, True))
        delta_val   = Signal((32, True))
        next_sum    = Signal((33, True))

        self.comb += [
            set_val.eq(self.pending_set.storage),
            delta_val.eq(self.pending_delta.storage),
            next_sum.eq(pending_cnt + delta_val),
            self.pending.status.eq(pending_cnt),
        ]

        self.sync += [
            If(self.pending_set.re,
                If(set_val < 0,
                    pending_cnt.eq(0),
                ).Else(
                    pending_cnt.eq(set_val),
                )
            ).Elif(self.pending_delta.re,
                If(next_sum <= 0,
                    pending_cnt.eq(0),
                ).Elif(next_sum > 0x7FFFFFFF,
                    pending_cnt.eq(0x7FFFFFFF),
                ).Else(
                    pending_cnt.eq(next_sum[:32]),
                )
            )
        ]


# Hardware Tile Descriptor Ring CSR Bank -----------------------------------------------------------

class CommandRingCSR(LiteXModule):
    """CSR bank for `TileEngine.cmd_ring`, placed after `SchedulerCSR` to preserve legacy offsets."""
    def __init__(self, engine: TileEngine):
        self.ctrl = CSRStorage(fields=[
            CSRField("start", offset=0, size=1, pulse=True, description="Pulse 1 to start executing `count` 64B descriptors from `base`."),
            CSRField("abort", offset=1, size=1, pulse=True, description="Pulse 1 to reset/clear CommandRing state and error latches."),
        ])
        self.status = CSRStatus(fields=[
            CSRField("busy",       offset=0, size=1, description="1 while CommandRing is fetching or executing descriptors."),
            CSRField("done",       offset=1, size=1, description="1 when the submitted descriptor batch completed or halted."),
            CSRField("err",        offset=2, size=1, description="1 if batch halted on `dma_err` or `cfg_err`."),
            CSRField("dma_err",    offset=3, size=1, description="1 if halted on descriptor or tile DMA error."),
            CSRField("cfg_err",    offset=4, size=1, description="1 if halted on invalid descriptor configuration."),
            CSRField("fifo_depth", offset=8, size=8, reset=engine.cmdq_depth, description="On-chip synchronous Block-RAM descriptor FIFO capacity."),
        ])
        self.base      = CSRStorage(32, description="DMA byte base offset of 64B-aligned `litexnn_hw_tile_desc_t` array.")
        self.count     = CSRStorage(32, description="Number of 64-byte descriptors to execute in the batch.")
        self.completed = CSRStatus(32,  description="Number of descriptors completed in the most recent batch.")
        self.err_idx   = CSRStatus(32,  description="0-based batch index of the faulting descriptor when `status.err == 1`.")

        # # #

        self.comb += [
            engine.cmdq_start_i.eq(self.ctrl.fields.start),
            engine.cmdq_abort_i.eq(self.ctrl.fields.abort),
            engine.cmdq_base_i.eq(self.base.storage),
            engine.cmdq_count_i.eq(self.count.storage),
            self.status.fields.busy.eq(engine.cmdq_busy_o),
            self.status.fields.done.eq(engine.cmdq_done_o),
            self.status.fields.err.eq(engine.cmdq_err_o),
            self.status.fields.dma_err.eq(engine.cmdq_dma_err_o),
            self.status.fields.cfg_err.eq(engine.cmdq_cfg_err_o),
            self.status.fields.fifo_depth.eq(engine.cmdq_depth),
            self.completed.status.eq(engine.cmdq_completed_o),
            self.err_idx.status.eq(engine.cmdq_err_idx_o),
        ]


# LiteXNN SoC Core Wrapper -------------------------------------------------------------------------

class LiteXNNCore(LiteXModule):
    """Unified LiteXNN hardware accelerator core pairing `TileEngine` (U4) with `TensorDMA` (U5).

    Exposes `self.engine` as its primary CSR submodule so LiteX `AutoCSR` generates
    `CSR_LITEXNN_ENGINE_*` accessors automatically detected by `software/src/litexnn_hal_litex.c`.
    """
    def __init__(
        self,
        cfg: HardwareConfig | None = None,
        features: HWFeature | str | int | None = None,
        rd_port     = None,
        wr_port     = None,
        wb_rd       = None,
        wb_wr       = None,
        fifo_depth  = None,
        with_irq: bool = False,
    ):
        if cfg is None:
            cfg = HardwareConfig(features=HWFeature.CNN if features is None else features)
        elif features is not None:
            cfg = HardwareConfig(
                abi_version      = cfg.abi_version,
                tile_m           = cfg.tile_m,
                tile_n           = cfg.tile_n,
                tile_k           = cfg.tile_k,
                simd_k           = cfg.simd_k,
                lanes_n          = cfg.lanes_n,
                dma_bus_width    = cfg.dma_bus_width,
                num_engines      = cfg.num_engines,
                features         = features,
                supported_dtypes = cfg.supported_dtypes,
            )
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

        self.sched = SchedulerCSR()
        self.cmdq  = CommandRingCSR(self.engine)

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
    features: HWFeature | str | int = HWFeature.CNN,
    supported_dtypes: tuple[DType, ...] | None = None,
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
    features : HWFeature | str | int
        Hardware capability bitmask or preset expression (default `HWFeature.CNN`).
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
    parsed_features = HWFeature.parse(features)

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
            features         = parsed_features,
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
            features         = parsed_features,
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

    prefix = name.upper()
    soc.add_constant(f"{prefix}_HW_ABI_VERSION",   cfg.abi_version)
    soc.add_constant(f"{prefix}_TILE_M",           cfg.tile_m)
    soc.add_constant(f"{prefix}_TILE_N",           cfg.tile_n)
    soc.add_constant(f"{prefix}_TILE_K",           cfg.tile_k)
    soc.add_constant(f"{prefix}_SIMD_K",           cfg.simd_k)
    soc.add_constant(f"{prefix}_LANES_N",          cfg.lanes_n)
    soc.add_constant(f"{prefix}_DMA_BUS_WIDTH",    cfg.dma_bus_width)
    soc.add_constant(f"{prefix}_NUM_ENGINES",      cfg.num_engines)
    soc.add_constant(f"{prefix}_DTYPE_MASK",       cfg.dtype_mask)
    soc.add_constant(f"{prefix}_FEATURE_MASK",     cfg.feature_mask)
    soc.add_constant(f"{prefix}_FEATURES_EXPR",    cfg.features_expr)
    soc.add_constant(f"{prefix}_CMDQ_DEPTH",       core.engine.cmdq_depth)
    soc.add_constant(f"{prefix}_SP_LINEBUF_BYTES", cfg.sp_linebuf_bytes)
    soc.add_constant(f"{prefix}_PW_CHUNK_BYTES",   cfg.pw_chunk_bytes)

    return core
