#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteX SoC integration wrapper (`LiteXNNCore` and `add_litexnn`) for LiteXNN (Unit U7)."""

from dataclasses import replace

from migen import *
from migen.genlib.cdc import GrayCounter, MultiReg, PulseSynchronizer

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
    def __init__(self, engine, onchip_kb: int = 0):
        self.ctrl = CSRStorage(fields=[
            CSRField("start", offset=0, size=1, pulse=True, description="Pulse 1 to start executing `count` 64B descriptors from `base`."),
            CSRField("abort", offset=1, size=1, pulse=True, description="Pulse 1 to reset/clear CommandRing state and error latches."),
        ])
        self.status = CSRStatus(fields=[
            CSRField("busy",       offset=0,  size=1,  description="1 while CommandRing is fetching or executing descriptors."),
            CSRField("done",       offset=1,  size=1,  description="1 when the submitted descriptor batch completed or halted."),
            CSRField("err",        offset=2,  size=1,  description="1 if batch halted on `dma_err` or `cfg_err`."),
            CSRField("dma_err",    offset=3,  size=1,  description="1 if halted on descriptor or tile DMA error."),
            CSRField("cfg_err",    offset=4,  size=1,  description="1 if halted on invalid descriptor configuration."),
            CSRField("fifo_depth", offset=8,  size=8,  reset=engine.cmdq_depth, description="On-chip synchronous Block-RAM descriptor FIFO capacity."),
            CSRField("onchip_kb",  offset=16, size=16, reset=int(onchip_kb) & 0xFFFF, description="Synthesized On-Chip Block-RAM activation scratchpad size in KiB."),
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
            self.status.fields.onchip_kb.eq(int(onchip_kb) & 0xFFFF),
            self.completed.status.eq(engine.cmdq_completed_o),
            self.err_idx.status.eq(engine.cmdq_err_idx_o),
        ]


# Vendor-Agnostic `cd_sys <-> cd_npu` CSR & CommandRing CDC Bridge ---------------------------------

class _EngineCDCBridge(LiteXModule):
    """`cd_sys` CSR mirror & toggle-ack CDC bridge driving a `ClockDomainsRenamer(npu_cd)(TileEngine)`.

    Preserves the exact CSR names, bitfields, and byte offsets (`0x00..0x58`) of `TileEngine` while
    guaranteeing:
      1. Config CSRs are frozen in `cd_sys` (`no_retiming`) on `start`, captured into `cd_npu`
         shadow registers on synchronized pulse arrival, and launched 1 `cd_npu` cycle later.
      2. `busy` asserts immediately on the first `cd_sys` cycle after `start` (0-cycle stale `done`
         window) and clears only after `cd_npu` finishes, freezes all 32-bit telemetry counters for
         1+ `cd_npu` cycle, and returns an `MultiReg`-synchronized toggle ack to `cd_sys`.
    """
    def __init__(self, cfg: HardwareConfig, npu_engine: TileEngine, clock_domain: str):
        self.cfg        = cfg
        self.cmdq_depth = npu_engine.cmdq_depth
        self.irq        = Signal()

        # Exact `TileEngine` CSR bank layout (`0x00..0x58`).
        self.caps0      = CSRStatus(32, reset=cfg.hw_caps_word0, description="Hardware capabilities word 0.")
        self.caps1      = CSRStatus(32, reset=cfg.hw_caps_word1, description="Hardware capabilities word 1.")
        self.dtype_mask = CSRStatus(32, reset=cfg.dtype_mask,    description="Bitmask of supported DType encodings.")

        self.ctrl = CSRStorage(fields=[
            CSRField("start",      offset=0, size=1, pulse=True, description="Pulse 1 to start tile or streaming op execution."),
            CSRField("soft_reset", offset=1, size=1, pulse=True, description="Pulse 1 to reset tile FSM, flags, caches, and performance counters."),
            CSRField("irq_enable", offset=2, size=1, reset=0,    description="Enable level interrupt output `irq` while `done == 1`."),
        ])
        self.status = CSRStatus(fields=[
            CSRField("busy",    offset=0, size=1, description="1 while Tile Engine is executing an operation."),
            CSRField("done",    offset=1, size=1, description="1 when the last started operation has completed."),
            CSRField("dma_err", offset=2, size=1, description="1 if TensorDMA reported an alignment, bounds, or bus error."),
            CSRField("cfg_err", offset=3, size=1, description="1 if tile configuration was invalid."),
        ])
        self.flags = CSRStorage(fields=[
            CSRField("accum_init",     offset=0,  size=1, reset=1,               description="1 to overwrite accumulator on first K-step."),
            CSRField("accum_out",      offset=1,  size=1, reset=1,               description="1 to run epilogue and write output tile."),
            CSRField("per_channel",    offset=2,  size=1, reset=1,               description="1 to index per-channel epilogue record `n`."),
            CSRField("op_mode",        offset=3,  size=5, reset=0,               description="Hardware execution mode (`HWOpMode`)."),
            CSRField("in_dtype",       offset=8,  size=4, reset=int(DType.INT8), description="Input 1 element DType code."),
            CSRField("w_dtype",        offset=12, size=4, reset=int(DType.INT8), description="Weight / Input 2 element DType code."),
            CSRField("m_valid",        offset=16, size=8, reset=0,               description="Active row count in [1..TILE_M]; 0 selects full TILE_M."),
            CSRField("out_dtype",      offset=24, size=4, reset=0,               description="Output element DType code."),
            CSRField("fused_lut",      offset=28, size=1, reset=0,               description="1 to pass epilogue output bytes through 256B LUT."),
            CSRField("asym_w_zp",      offset=29, size=1, reset=0,               description="1 to apply `- w_zp * row_sum_x` compensation."),
            CSRField("modifier_flag",  offset=30, size=1, reset=0,               description="1 for `BROADCAST_IN2`, `TRANSPOSE_B`, or `GROUP_QUANT`."),
            CSRField("spatial_im2col", offset=31, size=1, reset=0,               description="1 for on-the-fly 2D spatial sliding window."),
        ])

        self.in_base        = CSRStorage(32, description="Primary input sub-matrix byte base offset in DMA memory.")
        self.weight_base    = CSRStorage(32, description="Packed weight tile byte base offset in DMA memory.")
        self.epi_base       = CSRStorage(32, description="Channel epilogue table base offset in DMA memory.")
        self.out_base       = CSRStorage(32, description="Output sub-matrix byte base offset in DMA memory.")
        self.in_row_stride  = CSRStorage(32, description="Input 1 matrix row byte stride.")
        self.out_row_stride = CSRStorage(32, description="Output matrix row byte stride.")
        self.k_len          = CSRStorage(32, description="Reduction depth `K` or streaming `row_bytes`.")
        self.quant_cfg      = CSRStorage(fields=[
            CSRField("out_zp",          offset=0,  size=8, reset=0,    description="Output zero-point byte."),
            CSRField("clamp_min",       offset=8,  size=8, reset=0x80, description="Output minimum clamp byte."),
            CSRField("clamp_max",       offset=16, size=8, reset=0x7F, description="Output maximum clamp byte."),
            CSRField("reuse_epi",       offset=24, size=1, reset=0,    description="1 to reuse resident `EpilogueParamBuffer`."),
            CSRField("sp_cache_reset",  offset=25, size=1, reset=0,    description="1 to invalidate `Spatial2DUnit` line buffer."),
            CSRField("tile_blocked_in", offset=26, size=1, reset=0,    description="1 when GEMM/BMM input uses tile-blocked `[M/TM, K/TK, TM, TK]` layout."),
        ])

        self.perf_cycles       = CSRStatus(32, description="Total NPU clock cycles elapsed during the most recent execution.")
        self.perf_stall_cycles = CSRStatus(32, description="DMA stall NPU clock cycles elapsed during the most recent execution.")

        self.feature_mask = CSRStatus(32, reset=cfg.feature_mask, description="Synthesized `HWFeature` capability bitmask.")
        self.in2_base     = CSRStorage(32, description="Secondary input byte base offset.")
        self.in2_stride   = CSRStorage(32, description="Secondary input row byte stride or 256B `lut_base`.")
        self.spatial_cfg  = CSRStorage(32, description="[31:16]=in_h, [15:0]=in_w or streaming `num_rows`.")
        self.window_cfg   = CSRStorage(32, description="Kernel/stride/dilation/aux configuration word.")
        self.pad_zp_cfg   = CSRStorage(32, description="Padding & input zero-point configuration word.")
        self.tile_coord   = CSRStorage(32, description="Spatial output coordinate word.")

        # `CommandRingCSR`-facing signals in `cd_sys`.
        self.cmdq_start_i     = Signal()
        self.cmdq_abort_i     = Signal()
        self.cmdq_base_i      = Signal(32)
        self.cmdq_count_i     = Signal(32)
        self.cmdq_busy_o      = Signal()
        self.cmdq_done_o      = Signal()
        self.cmdq_err_o       = Signal()
        self.cmdq_dma_err_o   = Signal()
        self.cmdq_cfg_err_o   = Signal()
        self.cmdq_completed_o = Signal(32)
        self.cmdq_err_idx_o   = Signal(32)

        # Synchronizers (`sys -> npu` pulses).
        self.ps_soft_reset = PulseSynchronizer("sys", clock_domain)
        self.ps_tile_start = PulseSynchronizer("sys", clock_domain)
        self.ps_cmdq_start = PulseSynchronizer("sys", clock_domain)
        self.ps_cmdq_abort = PulseSynchronizer("sys", clock_domain)

        # # #

        sync_npu = getattr(self.sync, clock_domain)

        self.comb += [
            self.caps0.status.eq(cfg.hw_caps_word0),
            self.caps1.status.eq(cfg.hw_caps_word1),
            self.dtype_mask.status.eq(cfg.dtype_mask),
            self.feature_mask.status.eq(cfg.feature_mask),
        ]

        # CSR raw 32-bit packing for single-tile mode (`flags` & `quant_cfg` reconstructed from fields
        # so both SoC CSR bus writes and simulation `.fields` / `.storage` pokes work identically).
        flags_word_sys = Signal(32)
        quant_word_sys = Signal(32)
        self.comb += [
            flags_word_sys.eq(
                self.flags.fields.accum_init |
                (self.flags.fields.accum_out << 1) |
                (self.flags.fields.per_channel << 2) |
                (self.flags.fields.op_mode << 3) |
                (self.flags.fields.in_dtype << 8) |
                (self.flags.fields.w_dtype << 12) |
                (self.flags.fields.m_valid << 16) |
                (self.flags.fields.out_dtype << 24) |
                (self.flags.fields.fused_lut << 28) |
                (self.flags.fields.asym_w_zp << 29) |
                (self.flags.fields.modifier_flag << 30) |
                (self.flags.fields.spatial_im2col << 31)
            ),
            quant_word_sys.eq(
                self.quant_cfg.fields.out_zp |
                (self.quant_cfg.fields.clamp_min << 8) |
                (self.quant_cfg.fields.clamp_max << 16) |
                (self.quant_cfg.fields.reuse_epi << 24) |
                (self.quant_cfg.fields.sp_cache_reset << 25) |
                (self.quant_cfg.fields.tile_blocked_in << 26)
            ),
        ]

        sys_cfg_srcs = [
            flags_word_sys,
            self.in_base.storage,
            self.weight_base.storage,
            self.epi_base.storage,
            self.out_base.storage,
            self.in_row_stride.storage,
            self.out_row_stride.storage,
            self.k_len.storage,
            quant_word_sys,
            self.in2_base.storage,
            self.in2_stride.storage,
            self.spatial_cfg.storage,
            self.window_cfg.storage,
            self.pad_zp_cfg.storage,
            self.tile_coord.storage,
        ]
        sys_cfg_hold = [Signal(32, name=f"cdc_sys_cfg{i}", reset_less=True) for i in range(15)]
        npu_cfg_reg  = [Signal(32, name=f"cdc_npu_cfg{i}", reset_less=True) for i in range(15)]
        for s in (*sys_cfg_hold, *npu_cfg_reg):
            s.attr.add("no_retiming")

        sys_qbase_hold = Signal(32, reset_less=True)
        sys_qcnt_hold  = Signal(32, reset_less=True)
        npu_qbase_reg  = Signal(32, reset_less=True)
        npu_qcnt_reg   = Signal(32, reset_less=True)
        for s in (sys_qbase_hold, sys_qcnt_hold, npu_qbase_reg, npu_qcnt_reg):
            s.attr.add("no_retiming")

        # `cd_sys` in-flight & status state.
        tile_inflight_sys = Signal()
        tile_req_tog_sys  = Signal()
        tile_ack_tog_sys  = Signal()
        tile_done_sys     = Signal()
        tile_derr_sys     = Signal()
        tile_cerr_sys     = Signal()

        cmdq_inflight_sys = Signal()
        cmdq_req_tog_sys  = Signal()
        cmdq_ack_tog_sys  = Signal()
        cmdq_done_sys     = Signal()
        cmdq_err_sys      = Signal()
        cmdq_derr_sys     = Signal()
        cmdq_cerr_sys     = Signal()
        cmdq_comp_sys     = Signal(32)
        cmdq_eidx_sys     = Signal(32)

        perf_cyc_sys      = Signal(32)
        perf_stl_sys      = Signal(32)
        use_cmdq_perf_sys = Signal()

        tile_launch_sys = Signal()
        cmdq_launch_sys = Signal()
        self.comb += [
            tile_launch_sys.eq(self.ctrl.fields.start & ~tile_inflight_sys & ~cmdq_inflight_sys),
            cmdq_launch_sys.eq(self.cmdq_start_i & ~cmdq_inflight_sys & ~tile_inflight_sys),
            self.ps_soft_reset.i.eq(self.ctrl.fields.soft_reset),
            self.ps_tile_start.i.eq(tile_launch_sys),
            self.ps_cmdq_start.i.eq(cmdq_launch_sys),
            self.ps_cmdq_abort.i.eq(self.cmdq_abort_i),

            self.status.fields.busy.eq(tile_inflight_sys),
            self.status.fields.done.eq(tile_done_sys),
            self.status.fields.dma_err.eq(tile_derr_sys),
            self.status.fields.cfg_err.eq(tile_cerr_sys),
            self.perf_cycles.status.eq(perf_cyc_sys),
            self.perf_stall_cycles.status.eq(perf_stl_sys),

            self.cmdq_busy_o.eq(cmdq_inflight_sys),
            self.cmdq_done_o.eq(cmdq_done_sys),
            self.cmdq_err_o.eq(cmdq_err_sys),
            self.cmdq_dma_err_o.eq(cmdq_derr_sys),
            self.cmdq_cfg_err_o.eq(cmdq_cerr_sys),
            self.cmdq_completed_o.eq(cmdq_comp_sys),
            self.cmdq_err_idx_o.eq(cmdq_eidx_sys),

            self.irq.eq(
                self.ctrl.fields.irq_enable &
                Mux(use_cmdq_perf_sys, cmdq_done_sys, tile_done_sys)
            ),
        ]

        # `cd_npu` execution & frozen result capture registers (+ fanout-replicated `soft_reset`).
        soft_rst_npu_buf = Signal()
        soft_rst_npu_buf.attr.add(("max_fanout", "32"))

        tile_start_npu_d1 = Signal()
        tile_running_npu  = Signal()
        tile_ack_arm_npu  = Signal()
        tile_ack_tog_npu  = Signal()
        npu_tile_derr     = Signal(reset_less=True)
        npu_tile_cerr     = Signal(reset_less=True)
        npu_tile_cyc      = Signal(32, reset_less=True)
        npu_tile_stl      = Signal(32, reset_less=True)

        cmdq_start_npu_d1 = Signal()
        cmdq_running_npu  = Signal()
        cmdq_ack_arm_npu  = Signal()
        cmdq_ack_tog_npu  = Signal()
        npu_cmdq_err      = Signal(reset_less=True)
        npu_cmdq_derr     = Signal(reset_less=True)
        npu_cmdq_cerr     = Signal(reset_less=True)
        npu_cmdq_comp     = Signal(32, reset_less=True)
        npu_cmdq_eidx     = Signal(32, reset_less=True)
        npu_cmdq_cyc      = Signal(32, reset_less=True)
        npu_cmdq_stl      = Signal(32, reset_less=True)

        for s in (
            npu_tile_derr, npu_tile_cerr, npu_tile_cyc, npu_tile_stl,
            npu_cmdq_err, npu_cmdq_derr, npu_cmdq_cerr, npu_cmdq_comp, npu_cmdq_eidx, npu_cmdq_cyc, npu_cmdq_stl,
        ):
            s.attr.add("no_retiming")

        self.specials += [
            MultiReg(tile_ack_tog_npu, tile_ack_tog_sys, odomain="sys"),
            MultiReg(cmdq_ack_tog_npu, cmdq_ack_tog_sys, odomain="sys"),
        ]

        # Wire `npu_cfg_reg` & synchronized pulses into `npu_engine` inside `cd_npu`.
        fl_npu = npu_cfg_reg[0]
        qt_npu = npu_cfg_reg[8]
        self.comb += [
            npu_engine.ctrl.fields.start.eq(tile_start_npu_d1),
            npu_engine.ctrl.fields.soft_reset.eq(soft_rst_npu_buf),
            npu_engine.ctrl.fields.irq_enable.eq(0),

            npu_engine.cmdq_start_i.eq(cmdq_start_npu_d1),
            npu_engine.cmdq_abort_i.eq(self.ps_cmdq_abort.o),
            npu_engine.cmdq_base_i.eq(npu_qbase_reg),
            npu_engine.cmdq_count_i.eq(npu_qcnt_reg),

            npu_engine.flags.storage.eq(fl_npu),
            npu_engine.flags.fields.accum_init.eq(fl_npu[0]),
            npu_engine.flags.fields.accum_out.eq(fl_npu[1]),
            npu_engine.flags.fields.per_channel.eq(fl_npu[2]),
            npu_engine.flags.fields.op_mode.eq(fl_npu[3:8]),
            npu_engine.flags.fields.in_dtype.eq(fl_npu[8:12]),
            npu_engine.flags.fields.w_dtype.eq(fl_npu[12:16]),
            npu_engine.flags.fields.m_valid.eq(fl_npu[16:24]),
            npu_engine.flags.fields.out_dtype.eq(fl_npu[24:28]),
            npu_engine.flags.fields.fused_lut.eq(fl_npu[28]),
            npu_engine.flags.fields.asym_w_zp.eq(fl_npu[29]),
            npu_engine.flags.fields.modifier_flag.eq(fl_npu[30]),
            npu_engine.flags.fields.spatial_im2col.eq(fl_npu[31]),

            npu_engine.in_base.storage.eq(npu_cfg_reg[1]),
            npu_engine.weight_base.storage.eq(npu_cfg_reg[2]),
            npu_engine.epi_base.storage.eq(npu_cfg_reg[3]),
            npu_engine.out_base.storage.eq(npu_cfg_reg[4]),
            npu_engine.in_row_stride.storage.eq(npu_cfg_reg[5]),
            npu_engine.out_row_stride.storage.eq(npu_cfg_reg[6]),
            npu_engine.k_len.storage.eq(npu_cfg_reg[7]),

            npu_engine.quant_cfg.storage.eq(qt_npu),
            npu_engine.quant_cfg.fields.out_zp.eq(qt_npu[0:8]),
            npu_engine.quant_cfg.fields.clamp_min.eq(qt_npu[8:16]),
            npu_engine.quant_cfg.fields.clamp_max.eq(qt_npu[16:24]),
            npu_engine.quant_cfg.fields.reuse_epi.eq(qt_npu[24]),
            npu_engine.quant_cfg.fields.sp_cache_reset.eq(qt_npu[25]),
            npu_engine.quant_cfg.fields.tile_blocked_in.eq(qt_npu[26]),

            npu_engine.in2_base.storage.eq(npu_cfg_reg[9]),
            npu_engine.in2_stride.storage.eq(npu_cfg_reg[10]),
            npu_engine.spatial_cfg.storage.eq(npu_cfg_reg[11]),
            npu_engine.window_cfg.storage.eq(npu_cfg_reg[12]),
            npu_engine.pad_zp_cfg.storage.eq(npu_cfg_reg[13]),
            npu_engine.tile_coord.storage.eq(npu_cfg_reg[14]),
        ]

        # `cd_npu` state machine: 1-cycle config setup before start, 1-cycle result freeze before ack toggle.
        sync_npu += [
            soft_rst_npu_buf.eq(self.ps_soft_reset.o),
            tile_start_npu_d1.eq(0),
            cmdq_start_npu_d1.eq(0),
            If(self.ps_soft_reset.o | soft_rst_npu_buf,
                tile_running_npu.eq(0),
                tile_ack_arm_npu.eq(0),
                cmdq_running_npu.eq(0),
                cmdq_ack_arm_npu.eq(0),
            ).Else(
                If(self.ps_cmdq_abort.o,
                    cmdq_running_npu.eq(0),
                    cmdq_ack_arm_npu.eq(0),
                ),
                If(self.ps_tile_start.o,
                    *[npu_cfg_reg[i].eq(sys_cfg_hold[i]) for i in range(15)],
                    tile_start_npu_d1.eq(1),
                ),
                If(tile_start_npu_d1,
                    tile_running_npu.eq(1),
                ).Elif(tile_running_npu & ~npu_engine.status.fields.busy & npu_engine.status.fields.done,
                    tile_running_npu.eq(0),
                    npu_tile_derr.eq(npu_engine.status.fields.dma_err),
                    npu_tile_cerr.eq(npu_engine.status.fields.cfg_err),
                    npu_tile_cyc.eq(npu_engine.perf_cycles.status),
                    npu_tile_stl.eq(npu_engine.perf_stall_cycles.status),
                    tile_ack_arm_npu.eq(1),
                ),
                If(tile_ack_arm_npu,
                    tile_ack_arm_npu.eq(0),
                    tile_ack_tog_npu.eq(~tile_ack_tog_npu),
                ),

                If(self.ps_cmdq_start.o,
                    npu_qbase_reg.eq(sys_qbase_hold),
                    npu_qcnt_reg.eq(sys_qcnt_hold),
                    cmdq_start_npu_d1.eq(1),
                ),
                If(cmdq_start_npu_d1,
                    cmdq_running_npu.eq(1),
                ).Elif(cmdq_running_npu & ~npu_engine.cmdq_busy_o & npu_engine.cmdq_done_o,
                    cmdq_running_npu.eq(0),
                    npu_cmdq_err.eq(npu_engine.cmdq_err_o),
                    npu_cmdq_derr.eq(npu_engine.cmdq_dma_err_o),
                    npu_cmdq_cerr.eq(npu_engine.cmdq_cfg_err_o),
                    npu_cmdq_comp.eq(npu_engine.cmdq_completed_o),
                    npu_cmdq_eidx.eq(npu_engine.cmdq_err_idx_o),
                    npu_cmdq_cyc.eq(npu_engine.perf_cycles.status),
                    npu_cmdq_stl.eq(npu_engine.perf_stall_cycles.status),
                    cmdq_ack_arm_npu.eq(1),
                ),
                If(cmdq_ack_arm_npu,
                    cmdq_ack_arm_npu.eq(0),
                    cmdq_ack_tog_npu.eq(~cmdq_ack_tog_npu),
                ),
            ),
        ]

        # `cd_sys` state machine: immediate launch busy/done update & tear-free ack capture.
        self.sync += [
            If(self.ctrl.fields.soft_reset,
                tile_inflight_sys.eq(0),
                tile_req_tog_sys.eq(tile_ack_tog_sys),
                tile_done_sys.eq(0),
                tile_derr_sys.eq(0),
                tile_cerr_sys.eq(0),
                cmdq_inflight_sys.eq(0),
                cmdq_req_tog_sys.eq(cmdq_ack_tog_sys),
                cmdq_done_sys.eq(0),
                cmdq_err_sys.eq(0),
                cmdq_derr_sys.eq(0),
                cmdq_cerr_sys.eq(0),
                cmdq_comp_sys.eq(0),
                cmdq_eidx_sys.eq(0),
                perf_cyc_sys.eq(0),
                perf_stl_sys.eq(0),
                use_cmdq_perf_sys.eq(0),
            ).Else(
                If(self.cmdq_abort_i,
                    cmdq_inflight_sys.eq(0),
                    cmdq_req_tog_sys.eq(cmdq_ack_tog_sys),
                    cmdq_done_sys.eq(0),
                    cmdq_err_sys.eq(0),
                    cmdq_derr_sys.eq(0),
                    cmdq_cerr_sys.eq(0),
                    use_cmdq_perf_sys.eq(0),
                ),
                If(tile_launch_sys,
                    *[sys_cfg_hold[i].eq(sys_cfg_srcs[i]) for i in range(15)],
                    tile_inflight_sys.eq(1),
                    tile_req_tog_sys.eq(~tile_ack_tog_sys),
                    tile_done_sys.eq(0),
                    tile_derr_sys.eq(0),
                    tile_cerr_sys.eq(0),
                    use_cmdq_perf_sys.eq(0),
                ).Elif(tile_inflight_sys & (tile_ack_tog_sys == tile_req_tog_sys),
                    tile_inflight_sys.eq(0),
                    tile_done_sys.eq(1),
                    tile_derr_sys.eq(npu_tile_derr),
                    tile_cerr_sys.eq(npu_tile_cerr),
                    perf_cyc_sys.eq(npu_tile_cyc),
                    perf_stl_sys.eq(npu_tile_stl),
                ),

                If(cmdq_launch_sys,
                    sys_qbase_hold.eq(self.cmdq_base_i),
                    sys_qcnt_hold.eq(self.cmdq_count_i),
                    cmdq_inflight_sys.eq(1),
                    cmdq_req_tog_sys.eq(~cmdq_ack_tog_sys),
                    cmdq_done_sys.eq(0),
                    cmdq_err_sys.eq(0),
                    cmdq_derr_sys.eq(0),
                    cmdq_cerr_sys.eq(0),
                    use_cmdq_perf_sys.eq(1),
                ).Elif(cmdq_inflight_sys & (cmdq_ack_tog_sys == cmdq_req_tog_sys),
                    cmdq_inflight_sys.eq(0),
                    cmdq_done_sys.eq(1),
                    cmdq_err_sys.eq(npu_cmdq_err),
                    cmdq_derr_sys.eq(npu_cmdq_derr),
                    cmdq_cerr_sys.eq(npu_cmdq_cerr),
                    cmdq_comp_sys.eq(npu_cmdq_comp),
                    cmdq_eidx_sys.eq(npu_cmdq_eidx),
                    perf_cyc_sys.eq(npu_cmdq_cyc),
                    perf_stl_sys.eq(npu_cmdq_stl),
                ),
            ),
        ]


class _NativeWriteCDCDrainTracker(LiteXModule):
    """Gray-coded write-commit tracker ensuring `cd_npu` `wr_done` waits for `wr_cdc -> sys` drain."""
    def __init__(self, npu_wr_port, sys_wr_port, npu_cd: str):
        self.drained_npu = Signal()

        self.npu_cmd_cnt = ClockDomainsRenamer(npu_cd)(GrayCounter(16))
        self.sys_cmd_cnt = ClockDomainsRenamer("sys")(GrayCounter(16))
        self.npu_dat_cnt = ClockDomainsRenamer(npu_cd)(GrayCounter(16))
        self.sys_dat_cnt = ClockDomainsRenamer("sys")(GrayCounter(16))

        # # #

        sys_cmd_q_npu = Signal(16)
        sys_dat_q_npu = Signal(16)
        self.sys_cmd_cnt.q.attr.add("no_retiming")
        self.sys_dat_cnt.q.attr.add("no_retiming")
        self.specials += [
            MultiReg(self.sys_cmd_cnt.q, sys_cmd_q_npu, odomain=npu_cd),
            MultiReg(self.sys_dat_cnt.q, sys_dat_q_npu, odomain=npu_cd),
        ]

        self.comb += [
            self.npu_cmd_cnt.ce.eq(npu_wr_port.cmd.valid & npu_wr_port.cmd.ready & npu_wr_port.cmd.we),
            self.sys_cmd_cnt.ce.eq(sys_wr_port.cmd.valid & sys_wr_port.cmd.ready & sys_wr_port.cmd.we),
            self.npu_dat_cnt.ce.eq(npu_wr_port.wdata.valid & npu_wr_port.wdata.ready),
            self.sys_dat_cnt.ce.eq(sys_wr_port.wdata.valid & sys_wr_port.wdata.ready),
            self.drained_npu.eq(
                (self.npu_cmd_cnt.q == sys_cmd_q_npu) &
                (self.npu_dat_cnt.q == sys_dat_q_npu)
            ),
        ]


# LiteXNN SoC Core Wrapper -------------------------------------------------------------------------

class LiteXNNCore(LiteXModule):
    """Unified LiteXNN hardware accelerator core pairing `TileEngine` (U4) with `TensorDMA` (U5).

    Exposes `self.engine` as its primary CSR submodule so LiteX `AutoCSR` generates
    `CSR_LITEXNN_ENGINE_*` accessors automatically detected by `software/src/litexnn_hal_litex.c`.
    When `clock_domain != "sys"`, runs `TileEngine`, `CommandRing`, `TensorDMA`, and
    `OnChipArenaScratchpad` inside `ClockDomainsRenamer(clock_domain)` behind `_EngineCDCBridge`.
    """
    def __init__(
        self,
        cfg: HardwareConfig | None = None,
        features: HWFeature | str | int | None = None,
        rd_port            = None,
        wr_port            = None,
        sys_wr_port        = None,
        wb_rd              = None,
        wb_wr              = None,
        fifo_depth         = None,
        with_irq: bool     = False,
        clock_domain: str  = "sys",
    ):
        if cfg is None:
            cfg = HardwareConfig(features=HWFeature.CNN if features is None else features)
        elif features is not None:
            cfg = replace(cfg, features=features, supported_dtypes=cfg.supported_dtypes)
        self.cfg             = cfg
        self.clock_domain    = clock_domain
        self.autocsr_exclude = {"npu_engine", "dma", "wr_cdc_drain"}

        if clock_domain == "sys":
            # Keep `self.engine` declared first so its CSRs start at offset 0x00 of `CSR_<NAME>_BASE`.
            self.engine     = TileEngine(cfg)
            self.npu_engine = self.engine
            self.dma        = TensorDMA(
                rd_port            = rd_port,
                wr_port            = wr_port,
                wb_rd              = wb_rd,
                wb_wr              = wb_wr,
                fifo_depth         = fifo_depth,
                onchip_arena_bytes = cfg.onchip_arena_bytes,
            )
        else:
            if wb_rd is not None or wb_wr is not None:
                raise ValueError(
                    f"LiteXNNCore clock_domain={clock_domain!r} requires LiteDRAMNativePort DMA, not Wishbone."
                )
            self.npu_engine = ClockDomainsRenamer(clock_domain)(TileEngine(cfg))
            self.dma             = ClockDomainsRenamer(clock_domain)(
                TensorDMA(
                    rd_port            = rd_port,
                    wr_port            = wr_port,
                    fifo_depth         = fifo_depth,
                    onchip_arena_bytes = cfg.onchip_arena_bytes,
                )
            )
            if sys_wr_port is not None and wr_port is not None:
                self.wr_cdc_drain = _NativeWriteCDCDrainTracker(wr_port, sys_wr_port, npu_cd=clock_domain)
                self.comb += self.dma.ext_wr_drained.eq(self.wr_cdc_drain.drained_npu)
            # Declare `self.engine` first among AutoCSR children so `0x00..0x84` CSR offsets match 1:1.
            self.engine = _EngineCDCBridge(cfg, self.npu_engine, clock_domain=clock_domain)

        self.irq = Signal()

        if with_irq:
            self.ev      = EventManager()
            self.ev.done = EventSourceProcess(
                edge        = "rising",
                description = "Tile Engine tile completion rising-edge interrupt.",
            )
            self.ev.finalize()

        self.sched = SchedulerCSR()
        self.cmdq  = CommandRingCSR(self.engine, onchip_kb=cfg.onchip_arena_kb)

        # # #

        self.comb += self.dma.connect_engine(self.npu_engine)
        if with_irq:
            self.comb += [
                self.ev.done.trigger.eq(self.engine.status.fields.done),
                self.irq.eq(self.ev.irq | self.engine.irq),
            ]
        else:
            self.comb += self.irq.eq(self.engine.irq)


# SoC Integration Helper ---------------------------------------------------------------------------

def _next_pow2(n: int) -> int:
    """Return the smallest power of two `>= max(2, n)`."""
    v = max(2, int(n))
    return 1 << (v - 1).bit_length()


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
    onchip_arena_kb: int = 0,
    clock_domain: str = "sys",
    npu_clk_freq: int | float | None = None,
    with_irq: bool = False,
) -> LiteXNNCore:
    """Attach a `LiteXNNCore` accelerator to a LiteX `SoCCore` / `SoCMini` instance."""
    if mode == "auto":
        resolved_mode = "native" if hasattr(soc, "sdram") else "wishbone"
    elif mode in ("native", "wishbone"):
        resolved_mode = mode
    else:
        raise ValueError(
            f"Unsupported LiteXNN DMA mode={mode!r}; expected 'auto', 'native', or 'wishbone'."
        )

    if onchip_arena_kb < 0:
        raise ValueError(f"onchip_arena_kb ({onchip_arena_kb}) must be >= 0.")
    onchip_arena_bytes = int(onchip_arena_kb) * 1024

    soc.check_if_exists(name)
    parsed_features = HWFeature.parse(features)

    if resolved_mode == "native":
        if not hasattr(soc, "sdram"):
            raise ValueError("LiteXNN mode='native' requires `soc.sdram` (LiteDRAM crossbar).")
        if clock_domain == "sys":
            rd_port     = soc.sdram.crossbar.get_port(mode="read",  clock_domain="sys")
            wr_port     = soc.sdram.crossbar.get_port(mode="write", clock_domain="sys")
            sys_wr_port = None
            rd_cdc      = None
            wr_cdc      = None
        else:
            from litedram.common import LiteDRAMNativePort
            from litedram.frontend.adapter import LiteDRAMNativePortCDC

            sys_rd_port     = soc.sdram.crossbar.get_port(mode="read",  clock_domain="sys")
            sys_wr_port     = soc.sdram.crossbar.get_port(mode="write", clock_domain="sys")
            cdc_cmd_depth   = _next_pow2(max(32, int(fifo_depth)))
            cdc_wdata_depth = _next_pow2(max(32, int(fifo_depth)))
            cdc_rdata_depth = _next_pow2(max(64, 2 * int(fifo_depth)))
            rd_port = LiteDRAMNativePort(
                mode          = "read",
                address_width = sys_rd_port.address_width,
                data_width    = sys_rd_port.data_width,
                clock_domain  = clock_domain,
                id            = sys_rd_port.id,
            )
            wr_port = LiteDRAMNativePort(
                mode          = "write",
                address_width = sys_wr_port.address_width,
                data_width    = sys_wr_port.data_width,
                clock_domain  = clock_domain,
                id            = sys_wr_port.id,
            )
            rd_cdc = LiteDRAMNativePortCDC(
                rd_port,
                sys_rd_port,
                cmd_depth   = cdc_cmd_depth,
                wdata_depth = cdc_wdata_depth,
                rdata_depth = cdc_rdata_depth,
            )
            wr_cdc = LiteDRAMNativePortCDC(
                wr_port,
                sys_wr_port,
                cmd_depth   = cdc_cmd_depth,
                wdata_depth = cdc_wdata_depth,
                rdata_depth = cdc_rdata_depth,
            )
        dma_bus_width = rd_port.data_width
        eff_simd_k    = min(simd_k, dma_bus_width // 8)
        cfg = HardwareConfig(
            tile_m             = tile_m,
            tile_n             = tile_n,
            tile_k             = tile_k,
            simd_k             = eff_simd_k,
            lanes_n            = lanes_n,
            dma_bus_width      = dma_bus_width,
            features           = parsed_features,
            supported_dtypes   = supported_dtypes,
            onchip_arena_bytes = onchip_arena_bytes,
        )
        core = LiteXNNCore(
            cfg          = cfg,
            rd_port      = rd_port,
            wr_port      = wr_port,
            sys_wr_port  = sys_wr_port,
            fifo_depth   = fifo_depth,
            with_irq     = with_irq,
            clock_domain = clock_domain,
        )
        soc.add_module(name=name, module=core)
        if rd_cdc is not None and wr_cdc is not None:
            setattr(soc.submodules, f"{name}_rd_cdc", rd_cdc)
            setattr(soc.submodules, f"{name}_wr_cdc", wr_cdc)
        soc.add_constant(f"{name.upper()}_DMA_NATIVE")
    else:
        if clock_domain != "sys":
            raise ValueError(
                f"LiteXNN mode='wishbone' does not support asynchronous clock_domain={clock_domain!r}."
            )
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
            tile_m             = tile_m,
            tile_n             = tile_n,
            tile_k             = tile_k,
            simd_k             = eff_simd_k,
            lanes_n            = lanes_n,
            dma_bus_width      = dma_bus_width,
            features           = parsed_features,
            supported_dtypes   = supported_dtypes,
            onchip_arena_bytes = onchip_arena_bytes,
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

    sys_hz     = int(round(float(getattr(soc, "sys_clk_freq", 100_000_000))))
    eff_npu_hz = int(round(float(npu_clk_freq))) if npu_clk_freq is not None else sys_hz

    prefix = name.upper()
    soc.add_constant(f"{prefix}_HW_ABI_VERSION",     cfg.abi_version)
    soc.add_constant(f"{prefix}_TILE_M",             cfg.tile_m)
    soc.add_constant(f"{prefix}_TILE_N",             cfg.tile_n)
    soc.add_constant(f"{prefix}_TILE_K",             cfg.tile_k)
    soc.add_constant(f"{prefix}_SIMD_K",             cfg.simd_k)
    soc.add_constant(f"{prefix}_LANES_N",            cfg.lanes_n)
    soc.add_constant(f"{prefix}_DMA_BUS_WIDTH",      cfg.dma_bus_width)
    soc.add_constant(f"{prefix}_NUM_ENGINES",        cfg.num_engines)
    soc.add_constant(f"{prefix}_DTYPE_MASK",         cfg.dtype_mask)
    soc.add_constant(f"{prefix}_FEATURE_MASK",       cfg.feature_mask)
    soc.add_constant(f"{prefix}_FEATURES_EXPR",      cfg.features_expr)
    soc.add_constant(f"{prefix}_CMDQ_DEPTH",         core.engine.cmdq_depth)
    soc.add_constant(f"{prefix}_SP_LINEBUF_BYTES",   cfg.sp_linebuf_bytes)
    soc.add_constant(f"{prefix}_PW_CHUNK_BYTES",     cfg.pw_chunk_bytes)
    soc.add_constant(f"{prefix}_ONCHIP_ARENA_BYTES", cfg.onchip_arena_bytes)
    soc.add_constant(f"{prefix}_ONCHIP_ARENA_KB",    cfg.onchip_arena_kb)
    soc.add_constant(f"{prefix}_CLOCK_DOMAIN",       clock_domain)
    soc.add_constant(f"{prefix}_NPU_CLK_FREQ",       eff_npu_hz)

    return core
