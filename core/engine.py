#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Bus-independent Output-Stationary GEMM/Conv & Modular Sub-Engine Tile Engine (Unit U4)."""

import math

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream
from litex.soc.interconnect.csr import *

from litexnn.common import (
    DType,
    HWFeature,
    HWOpMode,
    HardwareConfig,
    is_w4_double_k,
)
from litexnn.core.pe import SIMDPEArray
from litexnn.core.accum import TileAccumulator
from litexnn.core.epilogue import RequantEpilogue
from litexnn.core.buffers import (
    ActivationPingPongBuffer,
    EpilogueParamBuffer,
    LutTableBuffer,
    OutputWordPacker,
    WeightPingPongBuffer,
)
from litexnn.core.zp_comp import ZeroPointCompensator
from litexnn.core.subengine import (
    DMA_CMD_LAYOUT,
    DMAStreamMux,
    act_issue_dma_cmd,
    drive_dma_cmd_1d,
    drive_dma_cmd_2d,
    mux_dma_cmd_2to1,
    mux_dma_cmd_3to1,
    mux_dma_wr_data_2to1,
)
from litexnn.core.pointwise import PointwiseEngine
from litexnn.core.dma_ops import DMA2DOpEngine
from litexnn.core.spatial2d import Spatial2DUnit
from litexnn.core.transpose import TileTransposeUnit
from litexnn.core.norm_reduce import NormReduceEngine
from litexnn.core.unpack import WeightUnpacker
from litexnn.core.cmd_ring import CommandRing


# Tile Engine --------------------------------------------------------------------------------------

class TileEngine(LiteXModule):
    """Output-Stationary `[TM, TN]` GEMM/Conv, Spatial2D & Modular Sub-Engine Tile Engine.

    Communicates with external memory exclusively through bus-agnostic 2D strided DMA command
    and data streams (`rd_cmd`, `rd_data`, `wr_cmd`, `wr_data`, `wr_done`, `dma_err`) so the
    identical compute datapath runs unchanged over `LiteDRAMNativePort`, `Wishbone`, or standalone
    simulation stream drivers.

    Hardware capability blocks are statically gated by `cfg.features` (`HWFeature`):
      - `CORE_BASE`: Resident INT8 GEMM/Conv engine + Ping-Pong + parallel `RequantEpilogue` + `m_valid`.
      - `POINTWISE`: Adds `UINT8` + asymmetric `w_zp` row-sum compensation, shared `256B`
                     programmable LUT (`FUSED_LUT` at `RequantEpilogue` exit + standalone `LUT_ACT`),
                     decoupled `PointwiseEngine` (`ELEMWISE_ADD`, `ELEMWISE_MUL`, `LUT_ACT`), and
                     peer `DMA2DOpEngine` (`COPY_2D`, `FILL_CONST`, `RESIZE_NN`) behind `DMAStreamMux`.
      - `SPATIAL2D`: Adds `Spatial2DUnit` for on-the-fly 2D `3D im2col + Dilated Conv` (`GEMM` +
                     `spatial_im2col`), `DW_CONV`, `MAXPOOL`, and `AVGPOOL` / `GLOBAL_AVGPOOL`.
      - `TRANSFORMER`: Adds `TileTransposeUnit` (`BMM_DYN`, `TRANSPOSE_2D`) and peer
                       `NormReduceEngine` (`LAYERNORM`, `RMSNORM`, `ROW_SOFTMAX`).
      - `LOWBIT`: Adds `WeightUnpacker` (`W4A8` `INT4`/`UINT4` 2x-K MAC & `GROUP_QUANT`).
    """
    def __init__(self, cfg: HardwareConfig | None = None, cmdq_depth: int = 32):
        if cfg is None:
            cfg = HardwareConfig()
        cfg.validate()

        dma_bytes = cfg.dma_bus_width // 8
        simd_bits = cfg.simd_k * 8
        if cfg.dma_bus_width % simd_bits != 0:
            raise ValueError(
                f"dma_bus_width ({cfg.dma_bus_width}) must be a multiple of simd_k*8 ({simd_bits})."
            )
        if (cfg.tile_k % dma_bytes) != 0:
            raise ValueError(
                f"tile_k ({cfg.tile_k}) must be a multiple of dma_bytes ({dma_bytes})."
            )
        if (cfg.tile_n % dma_bytes) != 0:
            raise ValueError(
                f"tile_n ({cfg.tile_n}) must be a multiple of dma_bytes ({dma_bytes})."
            )

        w_step_bits = cfg.lanes_n * simd_bits
        if (w_step_bits >= cfg.dma_bus_width and (w_step_bits % cfg.dma_bus_width) != 0) or (
            w_step_bits < cfg.dma_bus_width and (cfg.dma_bus_width % w_step_bits) != 0
        ):
            raise ValueError(
                f"Weight step width ({w_step_bits}b) and dma_bus_width ({cfg.dma_bus_width}b) "
                "must be integer multiples of one another."
            )

        self.cfg             = cfg
        has_pointwise        = HWFeature.POINTWISE in cfg.features
        has_spatial2d        = HWFeature.SPATIAL2D in cfg.features
        has_transformer      = HWFeature.TRANSFORMER in cfg.features
        has_lowbit           = HWFeature.LOWBIT in cfg.features
        double_k_4b          = has_lowbit and is_w4_double_k(cfg)
        lowbit_geom_ok       = double_k_4b or ((w_step_bits // 2) >= cfg.dma_bus_width and (cfg.tile_k % 2) == 0)
        has_wzp              = has_pointwise or has_lowbit
        self.has_pointwise   = has_pointwise
        self.has_spatial2d   = has_spatial2d
        self.has_transformer = has_transformer
        self.has_lowbit      = has_lowbit
        self.double_k_4b     = double_k_4b

        # Bus-agnostic DMA stream & handshake ports.
        self.rd_cmd     = stream.Endpoint(DMA_CMD_LAYOUT)
        self.rd_data    = stream.Endpoint([("data", cfg.dma_bus_width)])
        self.wr_cmd     = stream.Endpoint(DMA_CMD_LAYOUT)
        self.wr_data    = stream.Endpoint([("data", cfg.dma_bus_width)])
        self.wr_done    = Signal(reset=1)
        self.dma_err    = Signal()
        self.soft_reset = Signal()
        self.irq        = Signal()

        # Capability CSRs (Read-Only, offsets 0x00..0x08 preserved).
        self.caps0      = CSRStatus(32, reset=cfg.hw_caps_word0, description="Hardware capabilities word 0: [31:24]=abi, [23:16]=simd_k, [15:8]=lanes_n, [7:0]=dma_bytes.")
        self.caps1      = CSRStatus(32, reset=cfg.hw_caps_word1, description="Hardware capabilities word 1: [31:24]=tile_m, [23:16]=tile_n, [15:8]=tile_k, [7:0]=num_engines.")
        self.dtype_mask = CSRStatus(32, reset=cfg.dtype_mask,    description="Bitmask of supported DType encodings (bit `d` = 1 when DType `d` is supported).")

        # Control & Status CSRs (offsets 0x0C..0x14 preserved).
        self.ctrl = CSRStorage(fields=[
            CSRField("start",      offset=0, size=1, pulse=True, description="Pulse 1 to start tile or streaming op execution."),
            CSRField("soft_reset", offset=1, size=1, pulse=True, description="Pulse 1 to reset tile FSM, flags, LUT cache, and performance counters."),
            CSRField("irq_enable", offset=2, size=1, reset=0,    description="Enable level interrupt output `irq` while `status.done == 1`."),
        ])
        self.status = CSRStatus(fields=[
            CSRField("busy",    offset=0, size=1, description="1 while Tile Engine is executing an operation."),
            CSRField("done",    offset=1, size=1, description="1 when the last started operation has completed (and writes drained)."),
            CSRField("dma_err", offset=2, size=1, description="1 if TensorDMA reported an alignment or bus error."),
            CSRField("cfg_err", offset=3, size=1, description="1 if configuration (`op_mode`, `k_len`, `m_valid`, or `dtype`) was invalid."),
        ])
        self.flags = CSRStorage(fields=[
            CSRField("accum_init",     offset=0,  size=1, reset=1,               description="1 to overwrite accumulator on first K-step; 0 to accumulate onto existing partial sum."),
            CSRField("accum_out",      offset=1,  size=1, reset=1,               description="1 to run epilogue requantization and write output tile to `out_base`."),
            CSRField("per_channel",    offset=2,  size=1, reset=1,               description="1 to index per-channel epilogue record `n`; 0 to broadcast record `0`."),
            CSRField("op_mode",        offset=3,  size=5, reset=0,               description="Hardware execution mode (`HWOpMode`: 0=GEMM, 4=ADD, 5=MUL, 6=LUT_ACT, 7=DMA_2D_OP)."),
            CSRField("in_dtype",       offset=8,  size=4, reset=int(DType.INT8), description="Input 1 element DType code."),
            CSRField("w_dtype",        offset=12, size=4, reset=int(DType.INT8), description="Weight / Input 2 element DType code."),
            CSRField("m_valid",        offset=16, size=8, reset=0,               description="Active row count in [1..TILE_M]; 0 selects full TILE_M."),
            CSRField("out_dtype",      offset=24, size=4, reset=0,               description="Output element DType code (0 or INT8 -> INT8; UINT8 -> UINT8)."),
            CSRField("fused_lut",      offset=28, size=1, reset=0,               description="1 to pass epilogue output bytes through 256B LUT before packing."),
            CSRField("asym_w_zp",      offset=29, size=1, reset=0,               description="1 to apply `- w_zp * row_sum_x` asymmetric weight zero-point compensation."),
            CSRField("modifier_flag",  offset=30, size=1, reset=0,               description="1 for `BROADCAST_IN2` (`[1,1,C]` on `in2`) or `TRANSPOSE_B`."),
            CSRField("spatial_im2col", offset=31, size=1, reset=0,               description="1 for on-the-fly 2D spatial sliding window (`SPATIAL2D`)."),
        ])

        # Tile Address & Dimension CSRs (offsets 0x18..0x3C preserved).
        self.in_base        = CSRStorage(32, description="Primary input sub-matrix byte base offset in DMA memory.")
        self.weight_base    = CSRStorage(32, description="Packed weight tile byte base offset in DMA memory.")
        self.epi_base       = CSRStorage(32, description="Channel epilogue table (`12 * TN` bytes) base offset in DMA memory.")
        self.out_base       = CSRStorage(32, description="Output sub-matrix byte base offset in DMA memory.")
        self.in_row_stride  = CSRStorage(32, description="Input 1 matrix row byte stride.")
        self.out_row_stride = CSRStorage(32, description="Output matrix row byte stride.")
        self.k_len          = CSRStorage(32, description="Reduction depth `K` (GEMM) or `row_bytes` / `pixel_bytes` (Pointwise/DMA).")
        self.quant_cfg      = CSRStorage(fields=[
            CSRField("out_zp",          offset=0,  size=8, reset=0,    description="Output zero-point byte (`int8` for INT8, `uint8` for UINT8)."),
            CSRField("clamp_min",       offset=8,  size=8, reset=0x80, description="Output minimum clamp byte (`int8` for INT8, `uint8` for UINT8)."),
            CSRField("clamp_max",       offset=16, size=8, reset=0x7F, description="Output maximum clamp byte (`int8` for INT8, `uint8` for UINT8)."),
            CSRField("reuse_epi",       offset=24, size=1, reset=0,    description="1 to reuse resident `EpilogueParamBuffer` when `epi_base` and format match."),
            CSRField("sp_cache_reset",  offset=25, size=1, reset=0,    description="1 to force `Spatial2DUnit` on-chip line-buffer invalidation on tile start."),
            CSRField("tile_blocked_in", offset=26, size=1, reset=0,    description="1 when GEMM/BMM input is tile-blocked `[M/TM, K/TK, TM, TK]` (`+TM*TK` per K-tile)."),
        ])

        # Performance Telemetry CSRs (Read-Only, offsets 0x38..0x3C).
        self.perf_cycles       = CSRStatus(32, description="Total clock cycles elapsed during the most recent execution.")
        self.perf_stall_cycles = CSRStatus(32, description="DMA command/data stall cycles elapsed during the most recent execution.")

        # Extended Capability & Operator Parameter CSRs (appended at offsets 0x40..0x58).
        self.feature_mask = CSRStatus(32, reset=cfg.feature_mask, description="Synthesized `HWFeature` capability bitmask.")
        self.in2_base     = CSRStorage(32, description="Secondary input byte base offset (`ELEMWISE_ADD/MUL`, `BMM`, or `SPATIAL2D` `c_blocks`).")
        self.in2_stride   = CSRStorage(32, description="Secondary input row byte stride, or 256B `lut_base` on GEMM/SPATIAL2D/LUT_ACT.")
        self.spatial_cfg  = CSRStorage(32, description="[31:16]=in_h, [15:0]=in_w or streaming `num_rows`.")
        self.window_cfg   = CSRStorage(32, description="[31:28]=kh, [27:24]=kw, [23:20]=sh, [19:16]=sw, [15:12]=dh, [11:8]=dw, [7:0]=aux_mode.")
        self.pad_zp_cfg   = CSRStorage(32, description="[31:24]=pad_t, [23:16]=pad_l, [15:8]=in2_zp, [7:0]=in_zp.")
        self.tile_coord   = CSRStorage(32, description="[31:16]=out_w, [15:0]=oh_start (`ow_start` in `in2_base[31:16]`) for `SPATIAL2D`.")

        # Hardware Tile Descriptor Ring (`CommandRing`) ports (exposed as `LiteXNNCore.cmdq` CSRs
        # after `ev` & `sched` so legacy `0x00..0x78` CSR byte offsets remain 100% unchanged).
        self.cmdq_depth       = cmdq_depth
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

        # Datapath, Buffer Wrappers & Sub-Engine Submodules.
        tm          = cfg.tile_m
        tn          = cfg.tile_n
        tk          = cfg.tile_k
        sk          = cfg.simd_k
        ln          = cfg.lanes_n
        dw          = cfg.dma_bus_width
        k_steps     = tk // sk
        n_groups    = tn // ln
        drain_lanes = math.gcd(ln, dma_bytes)
        n_vecs      = tn // drain_lanes
        sub_vecs    = ln // drain_lanes

        m_bits    = max(1, bits_for(tm - 1))
        effm_bits = max(1, bits_for(tm))
        nvec_bits = max(1, bits_for(n_vecs - 1))
        ks_bits   = max(1, bits_for(k_steps - 1))
        ng_bits   = max(1, bits_for(n_groups - 1))
        tag_bits  = m_bits + ng_bits + 1

        self.drain_lanes = drain_lanes
        self.pe          = ResetInserter()(SIMDPEArray(simd_k=sk, lanes_n=ln, tag_width=tag_bits))
        self.accum       = TileAccumulator(tile_m=tm, tile_n=tn, lanes_n=ln)
        self.packer      = OutputWordPacker(dma_bus_width=dw, drain_lanes=drain_lanes)

        self.epilogues = []
        for d in range(drain_lanes):
            epi_u = ResetInserter()(RequantEpilogue())
            setattr(self.submodules, f"epilogue_{d}", epi_u)
            self.epilogues.append(epi_u)
        self.epilogue = self.epilogues[0]

        self.epi_buf = EpilogueParamBuffer(
            cfg             = cfg,
            drain_lanes     = drain_lanes,
            has_pointwise   = has_pointwise,
            has_wzp         = has_wzp,
            has_spatial2d   = has_spatial2d,
            has_transformer = has_transformer,
        )
        self.act_buf = ActivationPingPongBuffer(
            cfg             = cfg,
            has_pointwise   = has_pointwise,
            has_spatial2d   = has_spatial2d,
            has_transformer = has_transformer,
            has_lowbit      = has_lowbit,
            double_k_4b     = double_k_4b,
        )
        self.w_buf = WeightPingPongBuffer(
            cfg             = cfg,
            has_transformer = has_transformer,
            has_lowbit      = has_lowbit,
            double_k_4b     = double_k_4b,
            lowbit_geom_ok  = lowbit_geom_ok,
        )
        self.zp_comp = ZeroPointCompensator(
            cfg             = cfg,
            drain_lanes     = drain_lanes,
            has_pointwise   = has_pointwise,
            has_transformer = has_transformer,
            has_lowbit      = has_lowbit,
            double_k_4b     = double_k_4b,
        )

        # Keep `n_dma_clients <= 3` so `DMAStreamMux` maps to LUT5-combinable 3:1 muxes on 7-Series.
        n_dma_clients   = 1 + int(has_pointwise) + int(has_transformer)
        dma_ops_mux_idx = 1
        norm_mux_idx    = 2 if has_pointwise else 1
        self.dma_mux    = ResetInserter()(DMAStreamMux(dma_bus_width=dw, n_clients=n_dma_clients))
        self.cmd_ring   = CommandRing(dma_bus_width=dw, ring_depth=cmdq_depth)

        if has_pointwise:
            self.lut_buf   = LutTableBuffer(dma_bus_width=dw, drain_lanes=drain_lanes)
            self.pointwise = PointwiseEngine(cfg=cfg, drain_lanes=drain_lanes)
            self.dma_ops   = ResetInserter()(
                DMA2DOpEngine(dma_bus_width=dw, tile_m=tm, tile_k=tk, max_pixel_bytes=tm * tk)
            )
        if has_spatial2d:
            self.spatial2d = ResetInserter()(Spatial2DUnit(cfg))
        if has_transformer:
            self.transpose   = ResetInserter()(TileTransposeUnit(cfg))
            self.norm_reduce = ResetInserter()(
                NormReduceEngine(
                    dma_bus_width = dw,
                    tile_m        = tm,
                    max_row_bytes = 2048,
                )
            )
        if has_lowbit:
            self.unpack = ResetInserter()(WeightUnpacker(cfg, tag_width=tag_bits))

        # # #

        # Internal Main Compute + Pointwise DMA Stream Quartet (Client 0 on `DMAStreamMux`).
        main_rd_cmd  = stream.Endpoint(DMA_CMD_LAYOUT, name="main_rd_cmd")
        main_rd_data = stream.Endpoint([("data", dw)], name="main_rd_data")
        main_wr_cmd  = stream.Endpoint(DMA_CMD_LAYOUT, name="main_wr_cmd")
        main_wr_data = stream.Endpoint([("data", dw)], name="main_wr_data")
        ld_rd_cmd    = stream.Endpoint(DMA_CMD_LAYOUT, name="ld_rd_cmd")
        base_rd_cmd  = stream.Endpoint(DMA_CMD_LAYOUT, name="base_rd_cmd")
        gemm_wr_cmd  = stream.Endpoint(DMA_CMD_LAYOUT, name="gemm_wr_cmd")
        cp_wr_cmd    = stream.Endpoint(DMA_CMD_LAYOUT, name="cp_wr_cmd")
        cp_wr_data   = stream.Endpoint([("data", dw)], name="cp_wr_data")

        busy_reg        = Signal()
        launch_go       = Signal()
        launch_go.attr.add(("max_fanout", "32"))
        active_pw_op    = Signal()
        active_dma_ops  = Signal()
        active_norm_op  = Signal()
        run_is_gemm        = Signal(reset_less=True)
        run_is_bmm         = Signal(reset_less=True)
        run_is_mat         = Signal(reset_less=True)
        run_is_trans       = Signal(reset_less=True)
        run_is_sp_reduce   = Signal(reset_less=True)
        run_is_gemm_im2col = Signal(reset_less=True)
        run_is_add         = Signal(reset_less=True)
        run_is_mul         = Signal(reset_less=True)
        run_is_lut         = Signal(reset_less=True)
        run_is_pw          = Signal(reset_less=True)
        run_in_u8          = Signal(reset_less=True)
        run_w_u8           = Signal(reset_less=True)
        run_out_u8         = Signal(reset_less=True)
        run_w_4b           = Signal(reset_less=True)
        run_w_u4           = Signal(reset_less=True)
        run_grp_quant      = Signal(reset_less=True)
        run_grp_shift      = Signal(4, reset_less=True)
        run_accum_init     = Signal(reset_less=True)
        run_accum_out      = Signal(reset_less=True)
        run_per_channel    = Signal(reset_less=True)
        run_fused_lut      = Signal(reset_less=True)
        run_asym_w_zp      = Signal(reset_less=True)
        run_pool_bypass    = Signal(reset_less=True)
        run_can_reuse_epi  = Signal(reset_less=True)
        run_can_reuse_lut  = Signal(reset_less=True)
        run_sp_cache_reset = Signal(reset_less=True)
        run_effm           = Signal(effm_bits, reset_less=True)
        run_in_base        = Signal(32, reset_less=True)
        run_weight_base    = Signal(32, reset_less=True)
        run_epi_base       = Signal(32, reset_less=True)
        run_out_base       = Signal(32, reset_less=True)
        run_in_row_stride  = Signal(32, reset_less=True)
        run_out_row_stride = Signal(32, reset_less=True)
        run_k_len          = Signal(32, reset_less=True)
        run_in2_stride     = Signal(32, reset_less=True)
        run_zp_i16         = Signal((16, True), reset_less=True)
        run_cmin_i16       = Signal((16, True), reset_less=True)
        run_cmax_i16       = Signal((16, True), reset_less=True)
        run_pad_zp_cfg      = Signal(32, reset_less=True)
        run_spatial_cfg     = Signal(32, reset_less=True)
        run_tile_blocked_in = Signal(reset_less=True)
        use_cmdq_perf       = Signal()

        # Active Tile Configuration Signals (muxed between `CommandRing` and direct CSRs).
        cmdq_sel            = Signal()
        eff_accum_init      = Signal()
        eff_accum_out       = Signal()
        eff_per_channel     = Signal()
        eff_op_mode         = Signal(5)
        eff_in_dtype        = Signal(4)
        eff_w_dtype         = Signal(4)
        eff_m_valid         = Signal(8)
        eff_out_dtype       = Signal(4)
        eff_fused_lut       = Signal()
        eff_asym_w_zp       = Signal()
        eff_modifier_flag   = Signal()
        eff_spatial_im2col  = Signal()
        eff_in_base         = Signal(32)
        eff_weight_base     = Signal(32)
        eff_epi_base        = Signal(32)
        eff_out_base        = Signal(32)
        eff_in_row_stride   = Signal(32)
        eff_out_row_stride  = Signal(32)
        eff_k_len           = Signal(32)
        eff_out_zp          = Signal(8)
        eff_clamp_min       = Signal(8)
        eff_clamp_max       = Signal(8)
        eff_reuse_epi       = Signal()
        eff_sp_cache_reset  = Signal()
        eff_tile_blocked_in = Signal()
        eff_in2_base        = Signal(32)
        eff_in2_stride     = Signal(32)
        eff_spatial_cfg    = Signal(32)
        eff_window_cfg     = Signal(32)
        eff_pad_zp_cfg     = Signal(32)
        eff_tile_coord     = Signal(32)

        cw = self.cmd_ring.active_words
        self.comb += [
            cmdq_sel.eq(self.cmd_ring.active),
            eff_accum_init.eq(Mux(cmdq_sel, cw[0][0],     self.flags.fields.accum_init)),
            eff_accum_out.eq(Mux(cmdq_sel, cw[0][1],      self.flags.fields.accum_out)),
            eff_per_channel.eq(Mux(cmdq_sel, cw[0][2],    self.flags.fields.per_channel)),
            eff_op_mode.eq(Mux(cmdq_sel, cw[0][3:8],      self.flags.fields.op_mode)),
            eff_in_dtype.eq(Mux(cmdq_sel, cw[0][8:12],    self.flags.fields.in_dtype)),
            eff_w_dtype.eq(Mux(cmdq_sel, cw[0][12:16],    self.flags.fields.w_dtype)),
            eff_m_valid.eq(Mux(cmdq_sel, cw[0][16:24],    self.flags.fields.m_valid)),
            eff_out_dtype.eq(Mux(cmdq_sel, cw[0][24:28],  self.flags.fields.out_dtype)),
            eff_fused_lut.eq(Mux(cmdq_sel, cw[0][28],     self.flags.fields.fused_lut)),
            eff_asym_w_zp.eq(Mux(cmdq_sel, cw[0][29],     self.flags.fields.asym_w_zp)),
            eff_modifier_flag.eq(Mux(cmdq_sel, cw[0][30], self.flags.fields.modifier_flag)),
            eff_spatial_im2col.eq(Mux(cmdq_sel, cw[0][31], self.flags.fields.spatial_im2col)),
            eff_in_base.eq(Mux(cmdq_sel, cw[1],        self.in_base.storage)),
            eff_weight_base.eq(Mux(cmdq_sel, cw[2],    self.weight_base.storage)),
            eff_epi_base.eq(Mux(cmdq_sel, cw[3],       self.epi_base.storage)),
            eff_out_base.eq(Mux(cmdq_sel, cw[4],       self.out_base.storage)),
            eff_in_row_stride.eq(Mux(cmdq_sel, cw[5],  self.in_row_stride.storage)),
            eff_out_row_stride.eq(Mux(cmdq_sel, cw[6], self.out_row_stride.storage)),
            eff_k_len.eq(Mux(cmdq_sel, cw[7],          self.k_len.storage)),
            eff_out_zp.eq(Mux(cmdq_sel, cw[8][0:8],     self.quant_cfg.fields.out_zp)),
            eff_clamp_min.eq(Mux(cmdq_sel, cw[8][8:16], self.quant_cfg.fields.clamp_min)),
            eff_clamp_max.eq(Mux(cmdq_sel, cw[8][16:24], self.quant_cfg.fields.clamp_max)),
            eff_reuse_epi.eq(Mux(cmdq_sel, cw[8][24],       self.quant_cfg.fields.reuse_epi)),
            eff_sp_cache_reset.eq(Mux(cmdq_sel, cw[8][25],  self.quant_cfg.fields.sp_cache_reset)),
            eff_tile_blocked_in.eq(Mux(cmdq_sel, cw[8][26], self.quant_cfg.fields.tile_blocked_in)),
            eff_in2_base.eq(Mux(cmdq_sel, cw[9],       self.in2_base.storage)),
            eff_in2_stride.eq(Mux(cmdq_sel, cw[10],    self.in2_stride.storage)),
            eff_spatial_cfg.eq(Mux(cmdq_sel, cw[11],   self.spatial_cfg.storage)),
            eff_window_cfg.eq(Mux(cmdq_sel, cw[12],    self.window_cfg.storage)),
            eff_pad_zp_cfg.eq(Mux(cmdq_sel, cw[13],    self.pad_zp_cfg.storage)),
            eff_tile_coord.eq(Mux(cmdq_sel, cw[14],    self.tile_coord.storage)),
        ]

        self.comb += [
            self.dma_mux.reset.eq(self.ctrl.fields.soft_reset),
            self.dma_mux.connect_client(0, main_rd_cmd, main_rd_data, main_wr_cmd, main_wr_data),
            *mux_dma_cmd_2to1(self.rd_cmd, self.cmd_ring.fetching, self.cmd_ring.rd_cmd, self.dma_mux.rd_cmd),
            self.cmd_ring.rd_data.valid.eq(self.cmd_ring.fetching & self.rd_data.valid),
            self.cmd_ring.rd_data.first.eq(self.rd_data.first),
            self.cmd_ring.rd_data.last.eq(self.rd_data.last),
            self.cmd_ring.rd_data.data.eq(self.rd_data.data),
            self.dma_mux.rd_data.valid.eq(~self.cmd_ring.fetching & self.rd_data.valid),
            self.dma_mux.rd_data.first.eq(self.rd_data.first),
            self.dma_mux.rd_data.last.eq(self.rd_data.last),
            self.dma_mux.rd_data.data.eq(self.rd_data.data),
            self.rd_data.ready.eq(Mux(self.cmd_ring.fetching, self.cmd_ring.rd_data.ready, self.dma_mux.rd_data.ready)),
            self.dma_mux.wr_cmd.connect(self.wr_cmd),
            self.dma_mux.wr_data.connect(self.wr_data),
        ]

        if has_pointwise:
            self.comb += [
                *mux_dma_cmd_2to1(base_rd_cmd, self.pointwise.ld_busy, self.pointwise.rd_cmd, ld_rd_cmd),
                *mux_dma_cmd_2to1(cp_wr_cmd, active_pw_op, self.pointwise.wr_cmd, gemm_wr_cmd),
            ]
        else:
            self.comb += [
                ld_rd_cmd.connect(base_rd_cmd),
                gemm_wr_cmd.connect(cp_wr_cmd),
            ]

        sp_rd_cmd_active = Signal()
        tr_rd_cmd_active = Signal()
        if has_spatial2d:
            self.comb += [
                sp_rd_cmd_active.eq(self.spatial2d.busy),
                self.spatial2d.rd_data_valid.eq(main_rd_data.valid),
                self.spatial2d.rd_data_data.eq(main_rd_data.data),
            ]
        else:
            self.comb += sp_rd_cmd_active.eq(0)

        if has_transformer:
            tr_wr_active = Signal()
            self.comb += [
                tr_rd_cmd_active.eq(self.transpose.busy),
                tr_wr_active.eq(busy_reg & run_is_trans),
                self.transpose.rd_data_valid.eq(main_rd_data.valid),
                self.transpose.rd_data_data.eq(main_rd_data.data),
                *mux_dma_cmd_2to1(main_wr_cmd, tr_wr_active, self.transpose.wr_cmd, cp_wr_cmd),
                *mux_dma_wr_data_2to1(main_wr_data, tr_wr_active, self.transpose.wr_data, cp_wr_data),
            ]
        else:
            self.comb += [
                tr_rd_cmd_active.eq(0),
                cp_wr_cmd.connect(main_wr_cmd),
                cp_wr_data.connect(main_wr_data),
            ]

        if has_spatial2d and has_transformer:
            self.comb += mux_dma_cmd_3to1(
                main_rd_cmd,
                sp_rd_cmd_active, self.spatial2d.rd_cmd,
                tr_rd_cmd_active, self.transpose.rd_cmd,
                base_rd_cmd,
            )
        elif has_spatial2d:
            self.comb += mux_dma_cmd_2to1(main_rd_cmd, sp_rd_cmd_active, self.spatial2d.rd_cmd, base_rd_cmd)
        elif has_transformer:
            self.comb += mux_dma_cmd_2to1(main_rd_cmd, tr_rd_cmd_active, self.transpose.rd_cmd, base_rd_cmd)
        else:
            self.comb += base_rd_cmd.connect(main_rd_cmd)

        # Mode Decode & Sub-Engine Wiring ----------------------------------------------------------
        abort_tile     = Signal()
        dma_err_r      = Signal()
        op_mode        = Signal(5)
        is_gemm        = Signal()
        is_bmm_op      = Signal()
        is_mat_op      = Signal()
        is_trans_op    = Signal()
        is_norm_op     = Signal()
        is_dw_op       = Signal()
        is_maxp_op     = Signal()
        is_avgp_op     = Signal()
        is_sp_reduce   = Signal()
        is_gemm_im2col = Signal()
        in_is_u8       = Signal()
        w_is_u8        = Signal()
        out_is_u8      = Signal()
        w_is_i4        = Signal()
        w_is_u4        = Signal()
        w_is_4b        = Signal()
        is_grp_quant   = Signal()
        grp_shift_cfg  = Signal(4)
        is_add_op      = Signal()
        is_mul_op      = Signal()
        is_lut_op      = Signal()
        is_pw_op       = Signal()
        is_dma_op      = Signal()

        dtype_ok      = Signal()
        m_ok          = Signal()
        eff_m         = Signal(effm_bits)
        start_effm    = Signal(effm_bits)
        ld_active_reg = Signal()

        self.comb += [
            op_mode.eq(eff_op_mode),
            is_gemm.eq(op_mode == int(HWOpMode.GEMM)),
            is_mat_op.eq(is_gemm | is_bmm_op),
            self.caps0.status.eq(cfg.hw_caps_word0),
            self.caps1.status.eq(cfg.hw_caps_word1),
            self.dtype_mask.status.eq(cfg.dtype_mask),
            self.feature_mask.status.eq(cfg.feature_mask),
            self.soft_reset.eq(self.ctrl.fields.soft_reset),
            self.pe.reset.eq(self.ctrl.fields.soft_reset | abort_tile),
        ]

        if has_spatial2d:
            self.comb += [
                is_dw_op.eq(op_mode == int(HWOpMode.DW_CONV)),
                is_maxp_op.eq(op_mode == int(HWOpMode.MAXPOOL)),
                is_avgp_op.eq(op_mode == int(HWOpMode.AVGPOOL)),
                is_sp_reduce.eq(is_dw_op | is_maxp_op | is_avgp_op),
                is_gemm_im2col.eq(is_gemm & eff_spatial_im2col),
                self.spatial2d.reset.eq(self.ctrl.fields.soft_reset | abort_tile),
                self.spatial2d.op_mode.eq(op_mode),
                self.spatial2d.spatial_im2col.eq(eff_spatial_im2col),
                self.spatial2d.accum_init.eq(eff_accum_init),
                self.spatial2d.asym_w_zp.eq(eff_asym_w_zp),
                self.spatial2d.in_is_u8.eq(in_is_u8),
                self.spatial2d.w_is_u8.eq(w_is_u8),
                self.spatial2d.out_is_u8.eq(out_is_u8),
                self.spatial2d.in_base.eq(eff_in_base),
                self.spatial2d.weight_base.eq(eff_weight_base),
                self.spatial2d.in_row_stride.eq(eff_in_row_stride),
                self.spatial2d.k_len.eq(eff_k_len),
                self.spatial2d.in2_base.eq(eff_in2_base),
                self.spatial2d.out_w_cfg.eq(eff_tile_coord[16:32]),
                self.spatial2d.oh_start_cfg.eq(eff_tile_coord[0:16]),
                self.spatial2d.ow_start_cfg.eq(eff_in2_base[16:32]),
                self.spatial2d.spatial_cfg.eq(eff_spatial_cfg),
                self.spatial2d.window_cfg.eq(eff_window_cfg),
                self.spatial2d.pad_zp_cfg.eq(eff_pad_zp_cfg),
                self.spatial2d.dma_err.eq(dma_err_r),
                self.spatial2d.eff_m.eq(eff_m),
                self.spatial2d.dw_wzp_vec.eq(self.epi_buf.dw_wzp_vec),
            ]
        else:
            self.comb += [
                is_dw_op.eq(0),
                is_maxp_op.eq(0),
                is_avgp_op.eq(0),
                is_sp_reduce.eq(0),
                is_gemm_im2col.eq(0),
            ]

        if has_pointwise:
            self.comb += [
                in_is_u8.eq(eff_in_dtype == int(DType.UINT8)),
                w_is_u8.eq(eff_w_dtype == int(DType.UINT8)),
                out_is_u8.eq(eff_out_dtype == int(DType.UINT8)),
                is_add_op.eq(op_mode == int(HWOpMode.ELEMWISE_ADD)),
                is_mul_op.eq(op_mode == int(HWOpMode.ELEMWISE_MUL)),
                is_lut_op.eq(op_mode == int(HWOpMode.LUT_ACT)),
                is_pw_op.eq(is_add_op | is_mul_op | is_lut_op),
                is_dma_op.eq(op_mode == int(HWOpMode.DMA_2D_OP)),

                self.pointwise.soft_reset.eq(self.ctrl.fields.soft_reset),
                self.pointwise.abort.eq(abort_tile),
                self.pointwise.main_ld_busy.eq(ld_active_reg),
                self.pointwise.rd_data_valid.eq(main_rd_data.valid),
                self.pointwise.rd_data_bits.eq(main_rd_data.data),
                self.pointwise.wr_data_ready.eq(cp_wr_data.ready),
                self.pointwise.wr_done.eq(self.wr_done),
                self.pointwise.dma_err.eq(dma_err_r),
                self.pointwise.op_mode.eq(op_mode),
                self.pointwise.dtype_ok.eq(dtype_ok),
                self.pointwise.in_is_u8.eq(in_is_u8),
                self.pointwise.w_is_u8.eq(w_is_u8),
                self.pointwise.broadcast_in2.eq(eff_modifier_flag),
                self.pointwise.spatial_im2col.eq(eff_spatial_im2col),
                self.pointwise.m_ok.eq(m_ok),
                self.pointwise.start_effm.eq(start_effm),
                self.pointwise.in_base.eq(eff_in_base),
                self.pointwise.in2_base.eq(eff_in2_base),
                self.pointwise.out_base.eq(eff_out_base),
                self.pointwise.in_row_stride.eq(eff_in_row_stride),
                self.pointwise.in2_stride.eq(eff_in2_stride),
                self.pointwise.out_row_stride.eq(eff_out_row_stride),
                self.pointwise.row_bytes.eq(eff_k_len),
                self.pointwise.spatial_cfg.eq(eff_spatial_cfg),
                self.pointwise.pad_zp_cfg.eq(eff_pad_zp_cfg),
                self.pointwise.ch0_bias.eq(self.epi_buf.ch0_bias),
                self.pointwise.ch0_mult.eq(self.epi_buf.ch0_mult),
                self.pointwise.ch0_shift.eq(self.epi_buf.ch0_shift),
                self.pointwise.ch1_bias.eq(self.epi_buf.ch1_bias),
                self.pointwise.ch1_mult.eq(self.epi_buf.ch1_mult),
                self.pointwise.ch1_shift.eq(self.epi_buf.ch1_shift),

                self.dma_ops.reset.eq(self.ctrl.fields.soft_reset),
                self.dma_mux.connect_subengine(dma_ops_mux_idx, self.dma_ops),
                self.dma_ops.wr_done.eq(self.wr_done),
                self.dma_ops.dma_err.eq(dma_err_r),
                self.dma_ops.in_base.eq(eff_in_base),
                self.dma_ops.out_base.eq(eff_out_base),
                self.dma_ops.in_row_stride.eq(eff_in_row_stride),
                self.dma_ops.out_row_stride.eq(eff_out_row_stride),
                self.dma_ops.row_bytes.eq(eff_k_len),
                self.dma_ops.spatial_cfg.eq(eff_spatial_cfg),
                self.dma_ops.window_cfg.eq(eff_window_cfg),
                self.dma_ops.fill_byte.eq(eff_pad_zp_cfg[0:8]),
                self.dma_ops.m_valid.eq(eff_m_valid),
            ]
        else:
            self.comb += [
                in_is_u8.eq(0),
                w_is_u8.eq(0),
                out_is_u8.eq(0),
                is_add_op.eq(0),
                is_mul_op.eq(0),
                is_lut_op.eq(0),
                is_pw_op.eq(0),
                is_dma_op.eq(0),
            ]

        if has_transformer:
            self.comb += [
                is_trans_op.eq(op_mode == int(HWOpMode.TRANSPOSE_2D)),
                is_bmm_op.eq(op_mode == int(HWOpMode.BMM_DYN)),
                is_norm_op.eq(
                    (op_mode == int(HWOpMode.LAYERNORM)) |
                    (op_mode == int(HWOpMode.RMSNORM)) |
                    (op_mode == int(HWOpMode.ROW_SOFTMAX))
                ),

                self.transpose.reset.eq(self.ctrl.fields.soft_reset | abort_tile),
                self.transpose.modifier_flag.eq(eff_modifier_flag),
                self.transpose.w_is_u8.eq(w_is_u8),
                self.transpose.in_base.eq(eff_in_base),
                self.transpose.out_base.eq(eff_out_base),
                self.transpose.in_row_stride.eq(eff_in_row_stride),
                self.transpose.out_row_stride.eq(eff_out_row_stride),
                self.transpose.in2_base.eq(eff_in2_base),
                self.transpose.in2_stride.eq(eff_in2_stride),
                self.transpose.k_len.eq(eff_k_len),
                self.transpose.spatial_cfg.eq(eff_spatial_cfg),
                self.transpose.pad_zp_cfg.eq(eff_pad_zp_cfg),
                self.transpose.tile_coord.eq(eff_tile_coord),
                self.transpose.dma_err.eq(dma_err_r),
                self.transpose.eff_m.eq(Mux(busy_reg, run_effm, start_effm)),
                self.transpose.m_ok.eq(m_ok),

                self.norm_reduce.reset.eq(self.ctrl.fields.soft_reset),
                self.dma_mux.connect_subengine(norm_mux_idx, self.norm_reduce),
                self.norm_reduce.wr_done.eq(self.wr_done),
                self.norm_reduce.dma_err.eq(dma_err_r),
                self.norm_reduce.op_mode.eq(op_mode),
                self.norm_reduce.per_channel.eq(eff_per_channel),
                self.norm_reduce.in_is_u8.eq(in_is_u8),
                self.norm_reduce.out_is_u8.eq(out_is_u8),
                self.norm_reduce.m_valid.eq(eff_m_valid),
                self.norm_reduce.in_base.eq(eff_in_base),
                self.norm_reduce.epi_base.eq(eff_epi_base),
                self.norm_reduce.out_base.eq(eff_out_base),
                self.norm_reduce.in_row_stride.eq(eff_in_row_stride),
                self.norm_reduce.out_row_stride.eq(eff_out_row_stride),
                self.norm_reduce.row_bytes.eq(eff_k_len),
                self.norm_reduce.spatial_cfg.eq(eff_spatial_cfg),
                self.norm_reduce.in_zp_raw.eq(eff_pad_zp_cfg[0:8]),
                self.norm_reduce.out_zp_raw.eq(eff_out_zp),
                self.norm_reduce.clamp_min_raw.eq(eff_clamp_min),
                self.norm_reduce.clamp_max_raw.eq(eff_clamp_max),
            ]
        else:
            self.comb += [
                is_trans_op.eq(0),
                is_bmm_op.eq(0),
                is_norm_op.eq(0),
            ]

        if has_lowbit:
            self.comb += [
                w_is_i4.eq(eff_w_dtype == int(DType.INT4)),
                w_is_u4.eq(eff_w_dtype == int(DType.UINT4)),
                w_is_4b.eq(is_gemm & (w_is_i4 | w_is_u4)),
                is_grp_quant.eq(w_is_4b & eff_modifier_flag),
                grp_shift_cfg.eq(eff_window_cfg[4:8]),
                self.unpack.reset.eq(self.ctrl.fields.soft_reset | abort_tile),
            ]
        else:
            self.comb += [
                w_is_i4.eq(0),
                w_is_u4.eq(0),
                w_is_4b.eq(0),
                is_grp_quant.eq(0),
                grp_shift_cfg.eq(0),
            ]

        # Sign-extend 8-bit `quant_cfg` fields (XORing with `0x80` when `out_dtype == UINT8`).
        zp_raw   = Signal(8)
        cmin_raw = Signal(8)
        cmax_raw = Signal(8)
        zp_i8    = Signal((8, True))
        cmin_i8  = Signal((8, True))
        cmax_i8  = Signal((8, True))
        zp_i16   = Signal((16, True))
        cmin_i16 = Signal((16, True))
        cmax_i16 = Signal((16, True))
        self.comb += [
            zp_raw.eq(Mux(out_is_u8, eff_out_zp ^ 0x80, eff_out_zp)),
            cmin_raw.eq(Mux(out_is_u8, eff_clamp_min ^ 0x80, eff_clamp_min)),
            cmax_raw.eq(Mux(out_is_u8, eff_clamp_max ^ 0x80, eff_clamp_max)),
            zp_i8.eq(zp_raw),
            cmin_i8.eq(cmin_raw),
            cmax_i8.eq(cmax_raw),
            zp_i16.eq(Cat(zp_i8, Replicate(zp_i8[7], 8))),
            cmin_i16.eq(Cat(cmin_i8, Replicate(cmin_i8[7], 8))),
            cmax_i16.eq(Cat(cmax_i8, Replicate(cmax_i8[7], 8))),
        ]
        for epi_u in self.epilogues:
            self.comb += [
                epi_u.reset.eq(self.ctrl.fields.soft_reset | abort_tile),
                epi_u.zp_out.eq(run_zp_i16),
                epi_u.clamp_min.eq(run_cmin_i16),
                epi_u.clamp_max.eq(run_cmax_i16),
                epi_u.pair_add.eq(run_is_add),
            ]

        # Buffer Wrapper, Stage-0 Pre-PE Register & PE/Accumulator Datapath Wiring -----------------
        act_row_words    = self.act_buf.act_row_words
        act_total_words  = self.act_buf.act_total_words
        act_addr_bits    = self.act_buf.act_addr_bits
        w_total_words    = self.w_buf.w_total_words
        beats_per_wstep  = self.w_buf.beats_per_wstep
        w_bank_addr_bits = self.w_buf.w_bank_addr_bits
        w_bank_sel_bits  = self.w_buf.w_bank_sel_bits
        grp_hdr_bytes    = self.w_buf.grp_hdr_bytes
        grp_hdr_beats    = self.w_buf.grp_hdr_beats

        done_reg       = Signal()
        dma_err_reg    = Signal()
        cfg_err_reg    = Signal()
        perf_cyc_reg   = Signal(32)
        perf_stall_reg = Signal(32)
        act_words_eff  = Signal(max(1, bits_for(act_total_words)))

        buf0_ready     = Signal()
        buf1_ready     = Signal()
        set_buf0       = Signal()
        set_buf1       = Signal()
        clr_buf0       = Signal()
        clr_buf1       = Signal()
        sp_reduce_rdy  = Signal()
        set_sp_reduce  = Signal()
        trans_done_rdy = Signal()
        set_trans_done = Signal()

        ld_k_rem       = Signal(32)
        ld_kt_idx      = Signal(24)
        ld_act_off     = Signal(32)
        ld_act_dma_off = Signal(32)
        ld_act_step    = Signal(32)
        ld_w_off       = Signal(32)
        ld_buf     = Signal()
        act_wr_cnt = Signal(act_addr_bits)
        act_wr_en  = Signal()
        w_wr_idx   = Signal(w_bank_addr_bits)
        w_wr_bank  = Signal(w_bank_sel_bits)
        w_wr_en    = Signal()

        cp_k_rem    = Signal(32)
        cp_buf      = Signal()
        first_ktile = Signal()
        comp_ks     = Signal(ks_bits)
        comp_m      = Signal(m_bits)
        comp_ng     = Signal(ng_bits)

        out_m     = Signal(m_bits)
        out_n_vec = Signal(nvec_bits)
        feed_done = Signal()

        mem_s0_valid = Signal()
        mem_s0_m     = Signal(m_bits,  reset_less=True)
        mem_s0_ng    = Signal(ng_bits, reset_less=True)
        mem_s0_init  = Signal(reset_less=True)

        mem_s1_valid = Signal()
        mem_s1_m     = Signal(m_bits,  reset_less=True)
        mem_s1_ng    = Signal(ng_bits, reset_less=True)
        mem_s1_init  = Signal(reset_less=True)

        pe_s0_valid  = Signal()
        pe_s0_m      = Signal(m_bits, reset_less=True)
        pe_s0_ng     = Signal(ng_bits, reset_less=True)
        pe_s0_init   = Signal(reset_less=True)
        pe_s0_act    = Signal(simd_bits, reset_less=True)
        pe_s0_act_hi = Signal(simd_bits, reset_less=True)
        pe_s0_w_vec  = Signal(w_step_bits, reset_less=True)

        self.comb += [
            self.epi_buf.clear_valid.eq(self.ctrl.fields.soft_reset | abort_tile),
            self.epi_buf.req_addr.eq(run_epi_base),
            self.epi_buf.rd_data_bits.eq(main_rd_data.data),
            self.epi_buf.is_bmm_scalar.eq(run_is_bmm & ~run_per_channel),
            self.epi_buf.is_pw_epi.eq(run_is_add | run_is_mul),
            self.epi_buf.rd_n_vec.eq(out_n_vec),
            self.epi_buf.per_channel.eq(run_per_channel),
            self.epi_buf.zp_i16.eq(run_zp_i16),

            self.act_buf.ld_buf.eq(ld_buf),
            self.act_buf.act_wr_cnt.eq(act_wr_cnt),
            self.act_buf.act_wr_en.eq(act_wr_en),
            self.act_buf.main_rd_data.eq(main_rd_data.data),
            self.act_buf.ld_act_off.eq(ld_act_off),
            self.act_buf.in_is_u8.eq(run_in_u8),
            self.act_buf.w_is_u8.eq(run_w_u8),
            self.act_buf.is_bmm_op.eq(run_is_bmm),
            self.act_buf.spatial_cfg.eq(run_spatial_cfg),
            self.act_buf.pad_zp_byte.eq(run_pad_zp_cfg[0:8]),
            self.act_buf.is_gemm_im2col.eq(run_is_gemm_im2col),
            self.act_buf.cp_buf.eq(cp_buf),
            self.act_buf.comp_m.eq(comp_m),
            self.act_buf.comp_ks.eq(comp_ks),

            self.w_buf.ld_buf.eq(ld_buf),
            self.w_buf.w_wr_idx.eq(w_wr_idx),
            self.w_buf.w_wr_bank.eq(w_wr_bank),
            self.w_buf.w_wr_en.eq(w_wr_en),
            self.w_buf.main_rd_data.eq(main_rd_data.data),
            self.w_buf.w_is_u8.eq(run_w_u8),
            self.w_buf.is_bmm_op.eq(run_is_bmm),
            self.w_buf.cp_buf.eq(cp_buf),
            self.w_buf.comp_ks.eq(comp_ks),
            self.w_buf.comp_ng.eq(comp_ng),
            self.w_buf.w_is_4b.eq(run_w_4b),

            self.pe.act_vec.eq(pe_s0_act),
        ]

        if has_spatial2d:
            self.comb += [
                self.act_buf.sp_wr_adr.eq(self.spatial2d.act_wr_adr),
                self.act_buf.sp_wr_dat.eq(self.spatial2d.act_wr_dat),
                self.act_buf.sp_wr_en.eq(self.spatial2d.act_wr_en),
            ]
        if has_transformer:
            self.comb += [
                self.w_buf.tr_wr_idx.eq(self.transpose.w_wr_idx),
                self.w_buf.tr_wr_bank.eq(self.transpose.w_wr_bank),
                self.w_buf.tr_wr_dat.eq(self.transpose.w_wr_data),
                self.w_buf.tr_wr_en.eq(self.transpose.w_wr_en),
            ]
        if has_pointwise:
            self.comb += [
                self.act_buf.pw_active.eq(0),
                self.act_buf.pw_wr_buf.eq(0),
                self.act_buf.pw_wr_adr.eq(0),
                self.act_buf.pw_wr_en.eq(0),
                self.act_buf.pw_rd_adr.eq(0),
                self.act_buf.pw_rd_en.eq(0),
                self.pointwise.act_rd_dat0.eq(0),
                self.pointwise.act_rd_dat1.eq(0),
            ]

        act_hi_vec = Signal(simd_bits)
        if has_lowbit and double_k_4b:
            self.comb += [
                act_hi_vec.eq(pe_s0_act_hi),
                self.unpack.act_hi_vec.eq(pe_s0_act_hi),
            ]
        elif has_lowbit:
            self.comb += [
                act_hi_vec.eq(0),
                self.unpack.act_hi_vec.eq(0),
            ]
        else:
            self.comb += act_hi_vec.eq(0)

        if has_lowbit:
            self.comb += [
                self.unpack.w_raw_vec.eq(self.w_buf.w_step_r),
                *[self.unpack.grp_mult_lanes[l].eq(self.w_buf.pe_s0_gmult[l]) for l in range(ln)],
                *[self.unpack.grp_wzp_lanes[l].eq(self.w_buf.mem_gwzp[l])     for l in range(ln)],
            ]
            for l in range(ln):
                self.comb += self.pe.w_lanes[l].eq(self.unpack.w_lanes_o[l])
        else:
            for l in range(ln):
                self.comb += self.pe.w_lanes[l].eq(pe_s0_w_vec[l * simd_bits : (l + 1) * simd_bits])

        pe_out_m    = Signal(m_bits)
        pe_out_ng   = Signal(ng_bits)
        pe_out_init = Signal()
        pe_acc_val  = Signal()
        pe_acc_sums = self.unpack.acc_sums_o if has_lowbit else self.pe.sums_o
        if has_lowbit:
            self.comb += [
                self.unpack.ce.eq(1),
                self.unpack.valid_i.eq(self.pe.valid_i),
                self.unpack.w_is_4b.eq(run_w_4b),
                self.unpack.w_is_u4.eq(run_w_u4),
                self.unpack.grp_quant_en.eq(run_grp_quant),
                self.unpack.pe_valid_i.eq(self.pe.valid_o),
                self.unpack.pe_tag_i.eq(self.pe.tag_o),
                pe_acc_val.eq(self.unpack.acc_valid_o),
                Cat(pe_out_m, pe_out_ng, pe_out_init).eq(self.unpack.acc_tag_o),
            ]
            for l in range(ln):
                self.comb += self.unpack.pe_sums_i[l].eq(self.pe.sums_o[l])
        else:
            self.comb += [
                pe_acc_val.eq(self.pe.valid_o),
                Cat(pe_out_m, pe_out_ng, pe_out_init).eq(self.pe.tag_o),
            ]

        if has_spatial2d:
            self.comb += [
                self.accum.acc_valid.eq(Mux(run_is_sp_reduce, self.spatial2d.acc_valid, pe_acc_val)),
                self.accum.acc_m.eq(Mux(run_is_sp_reduce, self.spatial2d.acc_m, pe_out_m)),
                self.accum.acc_ng.eq(Mux(run_is_sp_reduce, self.spatial2d.acc_ng, pe_out_ng)),
                self.accum.acc_init.eq(Mux(run_is_sp_reduce, self.spatial2d.acc_init, pe_out_init)),
            ]
            for l in range(ln):
                self.comb += [
                    self.accum.sums_i[l].eq(Mux(run_is_sp_reduce, self.spatial2d.acc_sums[l], pe_acc_sums[l])),
                    self.spatial2d.accum_old_i[l].eq(self.accum.vec_rd_data[l]),
                ]
        else:
            self.comb += [
                self.accum.acc_valid.eq(pe_acc_val),
                self.accum.acc_m.eq(pe_out_m),
                self.accum.acc_ng.eq(pe_out_ng),
                self.accum.acc_init.eq(pe_out_init),
            ]
            for l in range(ln):
                self.comb += self.accum.sums_i[l].eq(pe_acc_sums[l])

        # Multi-Lane Parallel Epilogue, Zero-Point Compensation & Shared `FUSED_LUT` Wiring --------
        drain_ng      = Signal(ng_bits)
        drain_sub     = Signal(max(1, bits_for(max(1, sub_vecs - 1))))
        in_gemm_drain = Signal()
        pool_bypass_e = Signal()
        if has_spatial2d:
            self.comb += pool_bypass_e.eq(is_maxp_op & self.spatial2d.pool_bypass_o)
        else:
            self.comb += pool_bypass_e.eq(0)

        nvec_cases = {
            nv: [
                drain_ng.eq(nv // sub_vecs),
                drain_sub.eq(nv % sub_vecs),
            ]
            for nv in range(n_vecs)
        }
        nvec_cases["default"] = [drain_ng.eq(0), drain_sub.eq(0)]
        self.comb += [
            Case(out_n_vec, nvec_cases),
            self.accum.vec_rd_en.eq(1),
            self.epi_buf.pool_bypass.eq(run_pool_bypass),
        ]
        if has_spatial2d:
            self.comb += [
                self.accum.vec_rd_m.eq(Mux(run_is_sp_reduce & ~in_gemm_drain, self.spatial2d.acc_m, out_m)),
                self.accum.vec_rd_ng.eq(Mux(run_is_sp_reduce & ~in_gemm_drain, self.spatial2d.acc_ng, drain_ng)),
            ]
        else:
            self.comb += [
                self.accum.vec_rd_m.eq(out_m),
                self.accum.vec_rd_ng.eq(drain_ng),
            ]

        dr0_ce = Signal()
        self.comb += [
            self.epi_buf.rd_en.eq(dr0_ce),
            self.zp_comp.clear.eq(self.ctrl.fields.soft_reset | abort_tile),
            self.zp_comp.dr_ce.eq(dr0_ce),
            self.zp_comp.pe_s0_valid.eq(pe_s0_valid),
            self.zp_comp.pe_s0_init.eq(pe_s0_init),
            self.zp_comp.pe_s0_m.eq(pe_s0_m),
            self.zp_comp.pe_s0_ng.eq(pe_s0_ng),
            self.zp_comp.act_vec.eq(self.pe.act_vec),
            self.zp_comp.act_hi_vec.eq(act_hi_vec),
            *[self.zp_comp.w_lanes[l].eq(self.pe.w_lanes[l]) for l in range(ln)],
            self.zp_comp.w_is_4b.eq(run_w_4b),
            self.zp_comp.is_gemm.eq(run_is_gemm),
            self.zp_comp.is_bmm_op.eq(run_is_bmm),
            self.zp_comp.asym_w_zp.eq(run_asym_w_zp),
            self.zp_comp.is_grp_quant.eq(run_grp_quant),
            self.zp_comp.in_is_u8.eq(run_in_u8),
            self.zp_comp.w_is_u8.eq(run_w_u8),
            self.zp_comp.pad_zp_cfg.eq(run_pad_zp_cfg),
            self.zp_comp.out_m.eq(out_m),
            self.zp_comp.out_n_vec.eq(out_n_vec),
            self.zp_comp.drain_sub.eq(drain_sub),
            *[self.zp_comp.epi_wzp_i[d].eq(self.epi_buf.wzp_o[d]) for d in range(drain_lanes)],
        ]

        lut_invalidate = Signal()
        lut_load_reset = Signal()
        lut_load_step  = Signal()
        s5_ce          = Signal()
        if has_pointwise:
            self.comb += [
                self.lut_buf.clear_valid.eq(self.ctrl.fields.soft_reset | abort_tile | lut_invalidate),
                self.lut_buf.load_reset.eq(lut_load_reset),
                self.lut_buf.load_step.eq(lut_load_step),
                self.lut_buf.rd_data_bits.eq(main_rd_data.data),
                self.lut_buf.rd_en.eq(Mux(run_is_lut, self.pointwise.lut_rd_en_o, s5_ce)),
            ]

        dr_rd_valid  = Signal()
        dr_rd_last   = Signal(reset_less=True)
        dr_rd_acc    = [Signal((32, True), name=f"dr_rd_acc_d{d}",  reset_less=True) for d in range(drain_lanes)]
        gemm_acc_vec = [Signal((32, True), name=f"gemm_acc_d{d}")                    for d in range(drain_lanes)]

        dr0_valid    = Signal()
        dr0_last     = Signal(reset_less=True)
        dr0_acc      = [Signal((32, True), name=f"dr0_acc_d{d}",   reset_less=True) for d in range(drain_lanes)]
        dr0_corr_a   = [Signal((32, True), name=f"dr0_corra_d{d}", reset_less=True) for d in range(drain_lanes)]
        dr0_corr_b   = [Signal((32, True), name=f"dr0_corrb_d{d}", reset_less=True) for d in range(drain_lanes)]
        dr0_bias     = [Signal((32, True), name=f"dr0_bias_d{d}",  reset_less=True) for d in range(drain_lanes)]
        dr0_mult     = [Signal((32, True), name=f"dr0_mult_d{d}",  reset_less=True) for d in range(drain_lanes)]
        dr0_shift    = [Signal(8,          name=f"dr0_shift_d{d}", reset_less=True) for d in range(drain_lanes)]
        dr0_corra_c  = [Signal((32, True), name=f"dr0_corrac_d{d}") for d in range(drain_lanes)]
        dr0_corrb_c  = [Signal((32, True), name=f"dr0_corrbc_d{d}") for d in range(drain_lanes)]
        dr0_acc_c    = [Signal((32, True), name=f"dr0_accc_d{d}")   for d in range(drain_lanes)]
        dr0_bias_c   = [Signal((32, True), name=f"dr0_biasc_d{d}")  for d in range(drain_lanes)]
        dr0_mult_c   = [Signal((32, True), name=f"dr0_multc_d{d}")  for d in range(drain_lanes)]
        dr0_sh_c     = [Signal(8,          name=f"dr0_shc_d{d}")    for d in range(drain_lanes)]

        s5_valid       = Signal()
        s5_last        = Signal(reset_less=True)
        pre_lut_bytes  = [Signal(8, name=f"pre_lut_b{d}")  for d in range(drain_lanes)]
        post_epi_bytes = [Signal(8, name=f"post_epi_b{d}") for d in range(drain_lanes)]

        is_pw_arith = Signal()
        self.comb += is_pw_arith.eq(run_is_add | run_is_mul)

        for d in range(drain_lanes):
            acc_sel_d = Signal((32, True), name=f"acc_drain_d{d}")
            if sub_vecs == 1:
                self.comb += acc_sel_d.eq(self.accum.vec_rd_data[d])
            else:
                sub_cases = {
                    sv: acc_sel_d.eq(self.accum.vec_rd_data[sv * drain_lanes + d])
                    for sv in range(sub_vecs)
                }
                sub_cases["default"] = acc_sel_d.eq(0)
                self.comb += Case(drain_sub, sub_cases)

            acc_pool_d = Signal((32, True), name=f"acc_pool_d{d}")
            dr0_diff_d = Signal((32, True), name=f"dr0_diff_d{d}")
            self.comb += [
                acc_pool_d.eq(Mux(run_pool_bypass & run_out_u8, acc_sel_d - 128, acc_sel_d)),
                gemm_acc_vec[d].eq(
                    Mux(run_is_bmm | (run_is_gemm & run_asym_w_zp & ~run_grp_quant), acc_sel_d, acc_pool_d)
                ),
                dr0_diff_d.eq((dr0_acc[d] - dr0_corr_a[d]) - dr0_corr_b[d]),
                self.epilogues[d].sink.acc_i32.eq(dr0_diff_d),
                self.epilogues[d].sink.bias_i32.eq(dr0_bias[d]),
                self.epilogues[d].sink.mult_i32.eq(dr0_mult[d]),
                self.epilogues[d].sink.rshift_u8.eq(dr0_shift[d]),
            ]

            if has_pointwise:
                self.comb += [
                    dr0_acc_c[d].eq(Mux(is_pw_arith, self.pointwise.dr0_acc_o[d], dr_rd_acc[d])),
                    dr0_corra_c[d].eq(Mux(is_pw_arith, Constant(0, (32, True)), self.zp_comp.corr_a_o[d])),
                    dr0_corrb_c[d].eq(Mux(is_pw_arith, Constant(0, (32, True)), self.zp_comp.corr_b_o[d])),
                    dr0_bias_c[d].eq(Mux(is_pw_arith, self.pointwise.dr0_bias_o, self.epi_buf.bias_o[d])),
                    dr0_mult_c[d].eq(Mux(is_pw_arith, self.pointwise.dr0_mult_o, self.epi_buf.mult_o[d])),
                    dr0_sh_c[d].eq(Mux(is_pw_arith, self.pointwise.dr0_shift_o, self.epi_buf.shift_o[d])),
                    pre_lut_bytes[d].eq(
                        Mux(run_out_u8, self.epilogues[d].source.q_i8 ^ 0x80, self.epilogues[d].source.q_i8)
                    ),
                    self.lut_buf.rd_adrs[d].eq(Mux(run_is_lut, self.pointwise.lut_rd_adrs_o[d], pre_lut_bytes[d])),
                    post_epi_bytes[d].eq(Mux(run_fused_lut, self.lut_buf.rd_dats[d], pre_lut_bytes[d])),
                    self.packer.in_bytes[d].eq(
                        Mux(self.pointwise.pack_use_lut_o, self.lut_buf.rd_dats[d], post_epi_bytes[d])
                    ),
                ]
            else:
                self.comb += [
                    dr0_acc_c[d].eq(dr_rd_acc[d]),
                    dr0_corra_c[d].eq(self.zp_comp.corr_a_o[d]),
                    dr0_corrb_c[d].eq(self.zp_comp.corr_b_o[d]),
                    dr0_bias_c[d].eq(self.epi_buf.bias_o[d]),
                    dr0_mult_c[d].eq(self.epi_buf.mult_o[d]),
                    dr0_sh_c[d].eq(self.epi_buf.shift_o[d]),
                    pre_lut_bytes[d].eq(self.epilogues[d].source.q_i8),
                    post_epi_bytes[d].eq(pre_lut_bytes[d]),
                    self.packer.in_bytes[d].eq(post_epi_bytes[d]),
                ]

        # Configuration Validation (`cfg_ok`) & Sub-Engine Dispatch --------------------------------
        self.ld_fsm = ld_fsm = ResetInserter()(FSM(reset_state="IDLE"))
        self.cp_fsm = cp_fsm = ResetInserter()(FSM(reset_state="IDLE"))
        self.comb += [
            ld_fsm.reset.eq(self.ctrl.fields.soft_reset),
            cp_fsm.reset.eq(self.ctrl.fields.soft_reset),
        ]

        busy_sig       = Signal()
        stall_sig      = Signal()
        norm_dtype_ok  = Signal()
        trans_dtype_ok = Signal()
        k_ok           = Signal()
        cfg_ok         = Signal()
        start_tile     = Signal()
        start_main     = Signal()
        start_dma_ops  = Signal()
        start_norm_ops = Signal()

        req_m      = Signal(8)
        in_dt_mask = Signal(32)
        w_dt_mask  = Signal(32)

        tk_shift  = (tk & -tk).bit_length() - 1
        k_aligned = Signal()
        if (tk & (tk - 1)) == 0:
            if tk_shift == 0:
                self.comb += k_aligned.eq(1)
            else:
                self.comb += k_aligned.eq(eff_k_len[0:tk_shift] == 0)
        else:
            self.comb += k_aligned.eq(eff_k_len >= tk)

        self.comb += [
            req_m.eq(eff_m_valid),
            m_ok.eq(req_m <= tm),
            start_effm.eq(Mux(req_m == 0, Constant(tm, effm_bits), req_m[:effm_bits])),
            in_dt_mask.eq(Constant(1, 32) << eff_in_dtype),
            w_dt_mask.eq(Constant(1, 32) << eff_w_dtype),
            k_ok.eq((eff_k_len != 0) & (eff_k_len >= tk) & k_aligned),
        ]

        gemm_im2col_ok = Signal()
        sp_reduce_ok   = Signal()
        if has_spatial2d:
            self.comb += [
                gemm_im2col_ok.eq(
                    Mux(eff_spatial_im2col, self.spatial2d.im2col_cfg_ok, Constant(1, 1))
                ),
                sp_reduce_ok.eq(
                    m_ok & dtype_ok &
                    ~eff_modifier_flag &
                    ~eff_spatial_im2col &
                    self.spatial2d.dw_pool_cfg_ok
                ),
            ]
        else:
            self.comb += [
                gemm_im2col_ok.eq(~eff_spatial_im2col),
                sp_reduce_ok.eq(0),
            ]

        trans_op_ok = Signal()
        bmm_op_ok   = Signal()
        norm_op_ok  = Signal()
        if has_transformer:
            self.comb += [
                trans_op_ok.eq(
                    self.transpose.tr_cfg_ok &
                    trans_dtype_ok &
                    ~eff_spatial_im2col &
                    ~eff_fused_lut
                ),
                bmm_op_ok.eq(
                    k_ok & m_ok & dtype_ok &
                    self.transpose.bmm_cfg_ok &
                    ~eff_spatial_im2col
                ),
                norm_op_ok.eq(
                    self.norm_reduce.cfg_ok &
                    norm_dtype_ok &
                    ~eff_spatial_im2col &
                    ~eff_fused_lut
                ),
            ]
        else:
            self.comb += [
                trans_op_ok.eq(0),
                bmm_op_ok.eq(0),
                norm_op_ok.eq(0),
            ]

        gemm_mod_ok = Signal()
        if has_lowbit and lowbit_geom_ok:
            self.comb += gemm_mod_ok.eq(
                Mux(
                    eff_modifier_flag,
                    (w_is_i4 | w_is_u4) & (grp_shift_cfg <= 4),
                    Constant(1, 1),
                )
            )
        else:
            self.comb += gemm_mod_ok.eq(~eff_modifier_flag)

        if has_pointwise:
            out_dt_val   = Signal(4)
            out_dt_eff   = Signal(4)
            out_dt_mask  = Signal(32)
            in_dt_8b     = Signal()
            w_dt_8b      = Signal()
            w_dt_gemm_ok = Signal()
            out_dt_8b    = Signal()
            gemm_dt_ok   = Signal()
            gemm_cfg_ok  = Signal()

            self.comb += [
                out_dt_val.eq(eff_out_dtype),
                out_dt_eff.eq(Mux(out_dt_val == 0, Constant(int(DType.INT8), 4), out_dt_val)),
                out_dt_mask.eq(Constant(1, 32) << out_dt_eff),
                in_dt_8b.eq(
                    (eff_in_dtype == int(DType.INT8)) |
                    (eff_in_dtype == int(DType.UINT8))
                ),
                w_dt_8b.eq(
                    (eff_w_dtype == int(DType.INT8)) |
                    (eff_w_dtype == int(DType.UINT8))
                ),
                w_dt_gemm_ok.eq(
                    (w_dt_8b | (w_is_i4 | w_is_u4))
                    if (has_lowbit and lowbit_geom_ok) else
                    w_dt_8b
                ),
                out_dt_8b.eq(
                    (out_dt_eff == int(DType.INT8)) |
                    (out_dt_eff == int(DType.UINT8))
                ),
                dtype_ok.eq(
                    ((in_dt_mask  & cfg.dtype_mask) != 0) &
                    ((w_dt_mask   & cfg.dtype_mask) != 0) &
                    ((out_dt_mask & cfg.dtype_mask) != 0) &
                    in_dt_8b & w_dt_8b & out_dt_8b
                ),
                gemm_dt_ok.eq(
                    ((in_dt_mask  & cfg.dtype_mask) != 0) &
                    ((w_dt_mask   & cfg.dtype_mask) != 0) &
                    ((out_dt_mask & cfg.dtype_mask) != 0) &
                    in_dt_8b & w_dt_gemm_ok & out_dt_8b
                ),
                norm_dtype_ok.eq(
                    ((in_dt_mask  & cfg.dtype_mask) != 0) &
                    ((out_dt_mask & cfg.dtype_mask) != 0) &
                    in_dt_8b & out_dt_8b
                ),
                trans_dtype_ok.eq(norm_dtype_ok),
                gemm_cfg_ok.eq(k_ok & m_ok & gemm_dt_ok & gemm_mod_ok & gemm_im2col_ok),
                If(is_gemm,
                    cfg_ok.eq(gemm_cfg_ok),
                ).Elif(is_sp_reduce,
                    cfg_ok.eq(sp_reduce_ok),
                ).Elif(is_pw_op,
                    cfg_ok.eq(self.pointwise.cfg_ok),
                ).Elif(is_dma_op,
                    cfg_ok.eq(self.dma_ops.cfg_ok & ~eff_spatial_im2col),
                ).Elif(is_trans_op,
                    cfg_ok.eq(trans_op_ok),
                ).Elif(is_bmm_op,
                    cfg_ok.eq(bmm_op_ok),
                ).Elif(is_norm_op,
                    cfg_ok.eq(norm_op_ok),
                ).Else(
                    cfg_ok.eq(0),
                ),
            ]
        else:
            gemm_dt_no_pw = Signal()
            w_gemm_no_pw  = (
                ((eff_w_dtype == int(DType.INT8)) | w_is_i4 | w_is_u4)
                if (has_lowbit and lowbit_geom_ok) else
                (eff_w_dtype == int(DType.INT8))
            )
            asym_no_pw_ok = (
                Mux(eff_asym_w_zp, w_is_i4 | w_is_u4, Constant(1, 1))
                if (has_lowbit and lowbit_geom_ok) else
                ~eff_asym_w_zp
            )
            self.comb += [
                dtype_ok.eq(
                    ((in_dt_mask & cfg.dtype_mask) != 0) &
                    ((w_dt_mask  & cfg.dtype_mask) != 0) &
                    (eff_in_dtype == int(DType.INT8)) &
                    (eff_w_dtype  == int(DType.INT8)) &
                    ((eff_out_dtype == 0) | (eff_out_dtype == int(DType.INT8))) &
                    ~eff_fused_lut &
                    Mux(is_bmm_op, Constant(1, 1), ~eff_asym_w_zp & ~eff_modifier_flag)
                ),
                gemm_dt_no_pw.eq(
                    ((in_dt_mask & cfg.dtype_mask) != 0) &
                    ((w_dt_mask  & cfg.dtype_mask) != 0) &
                    (eff_in_dtype == int(DType.INT8)) &
                    w_gemm_no_pw &
                    ((eff_out_dtype == 0) | (eff_out_dtype == int(DType.INT8))) &
                    ~eff_fused_lut &
                    asym_no_pw_ok &
                    gemm_mod_ok
                ),
                norm_dtype_ok.eq(
                    (eff_in_dtype == int(DType.INT8)) &
                    ((eff_out_dtype == 0) | (eff_out_dtype == int(DType.INT8))) &
                    ~eff_fused_lut
                ),
                trans_dtype_ok.eq(norm_dtype_ok),
                If(is_gemm,
                    cfg_ok.eq(k_ok & m_ok & gemm_dt_no_pw & gemm_im2col_ok),
                ).Elif(is_sp_reduce,
                    cfg_ok.eq(sp_reduce_ok),
                ).Elif(is_trans_op,
                    cfg_ok.eq(trans_op_ok),
                ).Elif(is_bmm_op,
                    cfg_ok.eq(bmm_op_ok),
                ).Elif(is_norm_op,
                    cfg_ok.eq(norm_op_ok),
                ).Else(
                    cfg_ok.eq(0),
                ),
            ]

        start_req      = Signal()
        direct_start   = Signal()
        clr_ld_active  = Signal()
        ld_set_cfg_err = Signal()
        cp_set_done    = Signal()
        op_done        = Signal()

        sel_bits = self.dma_mux.sel_next.nbits
        if has_pointwise and has_transformer:
            mux_sel_expr = Mux(
                is_dma_op,
                Constant(dma_ops_mux_idx, sel_bits),
                Mux(is_norm_op, Constant(norm_mux_idx, sel_bits), Constant(0, sel_bits)),
            )
        elif has_pointwise:
            mux_sel_expr = Mux(is_dma_op, Constant(dma_ops_mux_idx, sel_bits), Constant(0, sel_bits))
        elif has_transformer:
            mux_sel_expr = Mux(is_norm_op, Constant(norm_mux_idx, sel_bits), Constant(0, sel_bits))
        else:
            mux_sel_expr = Constant(0, sel_bits)

        self.sync += [
            If(
                self.ctrl.fields.soft_reset |
                start_req |
                self.cmdq_start_i |
                self.cmdq_abort_i,
                dma_err_r.eq(0),
            ).Elif(self.dma_err,
                dma_err_r.eq(1),
            ),
            If(self.ctrl.fields.soft_reset | self.cmdq_abort_i | direct_start,
                use_cmdq_perf.eq(0),
            ).Elif(self.cmdq_start_i & ~busy_reg,
                use_cmdq_perf.eq(1),
            ),
        ]

        self.comb += [
            busy_sig.eq(busy_reg),
            abort_tile.eq(busy_reg & dma_err_r),
            direct_start.eq(~busy_reg & ~self.cmd_ring.busy & self.ctrl.fields.start),
            start_req.eq(~busy_reg & (direct_start | self.cmd_ring.tile_start)),
            start_tile.eq(launch_go & ~dma_err_r),
            start_main.eq(start_tile & ~active_dma_ops & ~active_norm_op),
            start_dma_ops.eq(start_tile & active_dma_ops),
            start_norm_ops.eq(start_tile & active_norm_op),
            self.dma_mux.sel_we.eq(start_req & cfg_ok),
            self.dma_mux.sel_next.eq(mux_sel_expr),
            self.status.fields.busy.eq(busy_reg),
            self.status.fields.done.eq(done_reg),
            self.status.fields.dma_err.eq(dma_err_reg),
            self.status.fields.cfg_err.eq(cfg_err_reg),
            self.perf_cycles.status.eq(Mux(use_cmdq_perf, self.cmd_ring.batch_cycles, perf_cyc_reg)),
            self.perf_stall_cycles.status.eq(Mux(use_cmdq_perf, self.cmd_ring.batch_stall_cycles, perf_stall_reg)),
            self.irq.eq(
                self.ctrl.fields.irq_enable &
                Mux(use_cmdq_perf, self.cmd_ring.done, done_reg)
            ),

            self.cmd_ring.soft_reset.eq(self.ctrl.fields.soft_reset),
            self.cmd_ring.cmd_start.eq(self.cmdq_start_i),
            self.cmd_ring.cmd_abort.eq(self.cmdq_abort_i),
            self.cmd_ring.cmd_base.eq(self.cmdq_base_i),
            self.cmd_ring.cmd_count.eq(self.cmdq_count_i),
            self.cmd_ring.engine_busy.eq(busy_reg),
            self.cmd_ring.engine_dma_err.eq(dma_err_reg),
            self.cmd_ring.engine_cfg_err.eq(cfg_err_reg),
            self.cmd_ring.engine_stall.eq(stall_sig),
            self.cmd_ring.dma_err_in.eq(self.dma_err | dma_err_r),

            self.cmdq_busy_o.eq(self.cmd_ring.busy),
            self.cmdq_done_o.eq(self.cmd_ring.done),
            self.cmdq_err_o.eq(self.cmd_ring.err),
            self.cmdq_dma_err_o.eq(self.cmd_ring.err_dma),
            self.cmdq_cfg_err_o.eq(self.cmd_ring.err_cfg),
            self.cmdq_completed_o.eq(self.cmd_ring.completed_count),
            self.cmdq_err_idx_o.eq(self.cmd_ring.err_idx),
        ]
        if has_pointwise:
            self.comb += [
                self.pointwise.start_op.eq(start_main & run_is_pw),
                self.dma_ops.start.eq(start_dma_ops),
            ]
        if has_transformer:
            self.comb += self.norm_reduce.start.eq(start_norm_ops)
        if has_spatial2d:
            self.comb += self.spatial2d.cache_clear.eq(
                (start_tile & (~(run_is_gemm_im2col | run_is_sp_reduce) | run_sp_cache_reset)) |
                self.cmdq_start_i |
                self.cmdq_abort_i
            )

        done_expr = cp_set_done
        if has_transformer:
            done_expr = Mux(active_norm_op, self.norm_reduce.done_pulse, done_expr)
        if has_pointwise:
            done_expr = Mux(
                active_dma_ops,
                self.dma_ops.done_pulse,
                Mux(active_pw_op, self.pointwise.done_pulse, done_expr),
            )
        self.comb += op_done.eq(done_expr)

        self.sync += [
            If(self.ctrl.fields.soft_reset | abort_tile | start_main,
                ld_active_reg.eq(start_main & ~clr_ld_active),
            ).Elif(clr_ld_active,
                ld_active_reg.eq(0),
            ),
            If(self.ctrl.fields.soft_reset | abort_tile | start_main,
                buf0_ready.eq(0),
                buf1_ready.eq(0),
            ).Else(
                If(set_buf0,
                    buf0_ready.eq(1),
                ).Elif(clr_buf0,
                    buf0_ready.eq(0),
                ),
                If(set_buf1,
                    buf1_ready.eq(1),
                ).Elif(clr_buf1,
                    buf1_ready.eq(0),
                ),
            ),
        ]

        if has_spatial2d:
            self.sync += [
                If(self.ctrl.fields.soft_reset | abort_tile | start_main,
                    sp_reduce_rdy.eq(0),
                ).Elif(set_sp_reduce,
                    sp_reduce_rdy.eq(1),
                ),
            ]
        if has_transformer:
            self.sync += [
                If(self.ctrl.fields.soft_reset | abort_tile | start_main,
                    trans_done_rdy.eq(0),
                ).Elif(set_trans_done,
                    trans_done_rdy.eq(1),
                ),
            ]

        # ------------------------------------------------------------------------------------------
        # A. Matrix / Spatial2D / Transformer / Table Loader FSM (`ld_fsm`)
        # ------------------------------------------------------------------------------------------
        ld_buf_busy       = Signal()
        other_ld_buf_busy = Signal()
        self.comb += [
            ld_buf_busy.eq(Mux(ld_buf, buf1_ready, buf0_ready)),
            other_ld_buf_busy.eq(Mux(ld_buf, buf0_ready, buf1_ready)),
        ]

        direct_first_act = (
            [
                If(~run_is_gemm_im2col & (run_k_len >= tk),
                    NextState("ISSUE_ACT_CMD"),
                ).Else(
                    NextState("CHECK_KTILE"),
                )
            ]
            if has_spatial2d else [
                If(run_k_len >= tk,
                    NextState("ISSUE_ACT_CMD"),
                ).Else(
                    NextState("CHECK_KTILE"),
                )
            ]
        )

        post_epi_lut_branch = (
            [
                If(run_is_sp_reduce,
                    self.spatial2d.reduce_start.eq(1),
                    NextState("WAIT_SP_REDUCE"),
                ).Elif(~run_is_gemm_im2col & (ld_k_rem >= tk),
                    NextState("ISSUE_ACT_CMD"),
                ).Else(
                    NextState("CHECK_KTILE"),
                )
            ]
            if has_spatial2d else
            [
                If(ld_k_rem >= tk,
                    NextState("ISSUE_ACT_CMD"),
                ).Else(
                    NextState("CHECK_KTILE"),
                )
            ]
        )

        can_reuse_epi = Signal()
        can_reuse_lut = Signal()
        self.comb += can_reuse_epi.eq(
            eff_reuse_epi &
            self.epi_buf.epi_valid &
            (eff_epi_base == self.epi_buf.cached_epi_addr) &
            ((is_bmm_op & ~eff_per_channel) == self.epi_buf.cached_bmm_scalar) &
            ((is_add_op | is_mul_op) == self.epi_buf.cached_pw_epi)
        )
        if has_pointwise:
            lut_req_addr  = Signal(32)
            pw_kick_pulse = Signal()
            self.comb += [
                can_reuse_lut.eq(
                    Mux(is_gemm_im2col | is_sp_reduce, Constant(0, 1), eff_window_cfg[31]) &
                    self.lut_buf.lut_valid
                ),
                lut_req_addr.eq(
                    Mux(
                        run_is_add | run_is_mul,
                        run_epi_base + 64,
                        Mux(run_is_bmm, run_weight_base, run_in2_stride),
                    )
                ),
                self.pointwise.ld_kick.eq(pw_kick_pulse),
            ]
            after_epi_next = [
                If(run_fused_lut & ~run_can_reuse_lut,
                    NextState("ISSUE_LUT_CMD"),
                ).Elif(run_is_add | run_is_mul,
                    pw_kick_pulse.eq(1),
                    clr_ld_active.eq(1),
                    NextState("IDLE"),
                ).Else(
                    *post_epi_lut_branch,
                )
            ]
        else:
            self.comb += can_reuse_lut.eq(0)
            after_epi_next = list(post_epi_lut_branch)

        if has_spatial2d and has_pointwise:
            sp_idle_start = [
                If(run_accum_out & ~run_pool_bypass & ~run_can_reuse_epi,
                    NextState("ISSUE_EPI_CMD"),
                ).Elif(run_accum_out & run_fused_lut & ~run_can_reuse_lut,
                    NextState("ISSUE_LUT_CMD"),
                ).Else(
                    self.spatial2d.reduce_start.eq(1),
                    NextState("WAIT_SP_REDUCE"),
                ),
            ]
        elif has_spatial2d:
            sp_idle_start = [
                If(run_accum_out & ~run_pool_bypass & ~run_can_reuse_epi,
                    NextState("ISSUE_EPI_CMD"),
                ).Else(
                    self.spatial2d.reduce_start.eq(1),
                    NextState("WAIT_SP_REDUCE"),
                ),
            ]
        else:
            sp_idle_start = []

        if has_pointwise:
            mat_idle_start = [
                If(run_accum_out & ~run_can_reuse_epi,
                    NextState("ISSUE_EPI_CMD"),
                ).Elif(run_accum_out & run_fused_lut & ~run_can_reuse_lut,
                    NextState("ISSUE_LUT_CMD"),
                ).Else(
                    *direct_first_act,
                ),
            ]
        else:
            mat_idle_start = [
                If(run_accum_out & ~run_can_reuse_epi,
                    NextState("ISSUE_EPI_CMD"),
                ).Else(
                    *direct_first_act,
                ),
            ]

        trans_idle_start = (
            [
                self.transpose.tr_start.eq(1),
                NextState("WAIT_TRANS_2D"),
            ]
            if has_transformer else []
        )

        ld_idle_chain = If(run_is_mat, *mat_idle_start)
        if has_transformer:
            ld_idle_chain = ld_idle_chain.Elif(run_is_trans, *trans_idle_start)
        if has_spatial2d:
            ld_idle_chain = ld_idle_chain.Elif(run_is_sp_reduce, *sp_idle_start)
        if has_pointwise:
            ld_idle_chain = ld_idle_chain.Elif(run_is_add | run_is_mul,
                If(~run_can_reuse_epi,
                    NextState("ISSUE_EPI_CMD"),
                ).Elif(run_fused_lut & ~run_can_reuse_lut,
                    NextState("ISSUE_LUT_CMD"),
                ).Else(
                    pw_kick_pulse.eq(1),
                    clr_ld_active.eq(1),
                    NextState("IDLE"),
                ),
            ).Elif(run_is_lut,
                If(run_can_reuse_lut,
                    pw_kick_pulse.eq(1),
                    clr_ld_active.eq(1),
                    NextState("IDLE"),
                ).Else(
                    NextState("ISSUE_LUT_CMD"),
                ),
            )

        self.comb += ld_act_step.eq(
            Mux(run_tile_blocked_in, Constant(tm * tk, 32), Constant(tk, 32))
        )

        ld_fsm.act("IDLE",
            If(start_main,
                NextValue(eff_m,          run_effm),
                NextValue(act_words_eff,  run_effm * act_row_words),
                NextValue(ld_k_rem,       run_k_len),
                NextValue(ld_kt_idx,      0),
                NextValue(ld_act_off,     0),
                NextValue(ld_act_dma_off, 0),
                NextValue(ld_w_off,       0),
                NextValue(ld_buf,         0),
                ld_idle_chain,
            )
        )

        # 1. Load Epilogue Table (`12 * TN` bytes; `16B`/`24B` aligned for `BMM`/`ELEMWISE`).
        ld_rd_data_rdy = Signal()
        main_rdy_expr  = ld_rd_data_rdy
        if has_pointwise:
            main_rdy_expr = main_rdy_expr | self.pointwise.ld_rd_data_rdy | self.pointwise.cp_rd_data_rdy
        if has_spatial2d:
            main_rdy_expr = main_rdy_expr | self.spatial2d.rd_data_ready
        if has_transformer:
            main_rdy_expr = main_rdy_expr | self.transpose.rd_data_ready
        self.comb += main_rd_data.ready.eq(main_rdy_expr)

        ld_fsm.act("ISSUE_EPI_CMD",
            *act_issue_dma_cmd(
                ld_rd_cmd,
                base      = run_epi_base,
                row_bytes = self.epi_buf.cmd_bytes,
                dma_err   = dma_err_r,
                on_ready  = [
                    self.epi_buf.load_reset.eq(1),
                    NextState("LOAD_EPI"),
                ],
            ),
        )

        ld_fsm.act("LOAD_EPI",
            ld_rd_data_rdy.eq(self.epi_buf.rd_data_ready_unit),
            If(dma_err_r,
                NextState("IDLE"),
            ).Elif(main_rd_data.valid,
                self.epi_buf.load_step.eq(1),
                If(self.epi_buf.load_done,
                    *after_epi_next,
                ),
            ),
        )

        # 2. Shared 256B LUT Table Load (`FUSED_LUT` & standalone `LUT_ACT`).
        if has_pointwise:
            ld_fsm.act("ISSUE_LUT_CMD",
                *act_issue_dma_cmd(
                    ld_rd_cmd,
                    base        = lut_req_addr,
                    row_bytes   = 256,
                    dma_err     = dma_err_r,
                    extra_stmts = [lut_invalidate.eq(1)],
                    on_ready    = [
                        lut_load_reset.eq(1),
                        NextState("LOAD_LUT"),
                    ],
                ),
            )

            ld_fsm.act("LOAD_LUT",
                ld_rd_data_rdy.eq(self.lut_buf.beat_done),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(main_rd_data.valid,
                    lut_load_step.eq(1),
                    If(self.lut_buf.load_done,
                        If(run_is_pw,
                            pw_kick_pulse.eq(1),
                            clr_ld_active.eq(1),
                            NextState("IDLE"),
                        ).Else(
                            *post_epi_lut_branch,
                        ),
                    ),
                ),
            )

        if has_spatial2d:
            self.comb += self.spatial2d.im2col_kt.eq(ld_kt_idx)

            ld_fsm.act("WAIT_IM2COL_ACT",
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(self.spatial2d.im2col_done,
                    NextState("ISSUE_W_CMD"),
                ),
            )

            ld_fsm.act("WAIT_SP_REDUCE",
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(self.spatial2d.reduce_done,
                    set_sp_reduce.eq(1),
                    clr_ld_active.eq(1),
                    NextState("IDLE"),
                ),
            )

        if has_transformer:
            self.comb += self.transpose.bmm_kt.eq(ld_kt_idx)

            ld_fsm.act("WAIT_BMM_B",
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(self.transpose.bmm_done,
                    If(ld_buf,
                        set_buf1.eq(1),
                    ).Else(
                        set_buf0.eq(1),
                    ),
                    NextValue(ld_buf,         ~ld_buf),
                    NextValue(ld_k_rem,       ld_k_rem - tk),
                    NextValue(ld_kt_idx,      ld_kt_idx + 1),
                    NextValue(ld_act_off,     ld_act_off + tk),
                    NextValue(ld_act_dma_off, ld_act_dma_off + ld_act_step),
                    NextState("CHECK_KTILE"),
                ),
            )

            ld_fsm.act("WAIT_TRANS_2D",
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(self.transpose.tr_done,
                    set_trans_done.eq(1),
                    clr_ld_active.eq(1),
                    NextState("IDLE"),
                ),
            )

        # 3. GEMM / BMM Loader K-Tile Loop & Ping-Pong Slot Wait.
        w_cmd_prefetched = Signal()
        check_issue_act = [
            *drive_dma_cmd_2d(ld_rd_cmd, run_in_base + ld_act_dma_off, tk, eff_m, run_in_row_stride),
            NextValue(act_wr_cnt,       0),
            NextValue(w_cmd_prefetched, 0),
            If(ld_rd_cmd.ready,
                NextState("LOAD_ACT"),
            ).Else(
                NextState("ISSUE_ACT_CMD"),
            ),
        ]

        ld_fsm.act("CHECK_KTILE",
            If(dma_err_r,
                NextState("IDLE"),
            ).Elif(ld_k_rem == 0,
                clr_ld_active.eq(1),
                NextState("IDLE"),
            ).Elif(ld_k_rem < tk,
                ld_set_cfg_err.eq(1),
                clr_ld_active.eq(1),
                NextState("IDLE"),
            ).Elif(~ld_buf_busy,
                *(
                    [
                        If(run_is_gemm_im2col,
                            self.spatial2d.im2col_start.eq(1),
                            NextState("WAIT_IM2COL_ACT"),
                        ).Else(
                            *check_issue_act,
                        )
                    ]
                    if has_spatial2d else
                    check_issue_act
                ),
            ),
        )

        # 4. Load Activation Sub-Tile (`eff_m` rows x `TK` bytes) & Pipeline Weight `rd_cmd`.
        if has_lowbit and lowbit_geom_ok:
            w8_tile_bytes = tn * tk
            w4_tile_bytes = (tn * tk) // 2
            w4_words      = w_total_words // 2
            w4_beats_pw   = beats_per_wstep if double_k_4b else max(1, beats_per_wstep // 2)
            w4_max_w_idx  = (w4_words // w4_beats_pw) - 1

            ld_grp_kt_cnt  = Signal(5)
            grp_kt_period  = Signal(6)
            ld_is_grp_head = Signal()
            grp_beat_cnt   = Signal(max(1, bits_for(max(1, grp_hdr_beats - 1))))
            cur_w_bytes    = Signal(32)
            eff_max_w_bank = Signal(w_bank_sel_bits)
            eff_max_w_idx  = Signal(w_bank_addr_bits)

            self.comb += [
                self.w_buf.grp_beat_cnt.eq(grp_beat_cnt),
                grp_kt_period.eq(Constant(1, 6) << run_grp_shift[0:3]),
                ld_is_grp_head.eq(run_grp_quant & (ld_grp_kt_cnt == 0)),
                cur_w_bytes.eq(
                    Mux(
                        run_w_4b,
                        Mux(
                            ld_is_grp_head,
                            Constant(grp_hdr_bytes + w4_tile_bytes, 32),
                            Constant(w4_tile_bytes, 32),
                        ),
                        Constant(w8_tile_bytes, 32),
                    )
                ),
                eff_max_w_bank.eq(
                    Mux(
                        run_w_4b,
                        Constant(w4_beats_pw - 1, w_bank_sel_bits),
                        Constant(beats_per_wstep - 1, w_bank_sel_bits),
                    )
                ),
                eff_max_w_idx.eq(
                    Mux(
                        run_w_4b,
                        Constant(w4_max_w_idx, w_bank_addr_bits),
                        Constant((w_total_words // beats_per_wstep) - 1, w_bank_addr_bits),
                    )
                ),
            ]

            self.sync += If(start_main, ld_grp_kt_cnt.eq(0))

            req_w_bytes     = cur_w_bytes
            enter_w_data_st = [
                NextValue(w_wr_idx,     0),
                NextValue(w_wr_bank,    0),
                NextValue(grp_beat_cnt, 0),
                If(ld_is_grp_head,
                    NextState("LOAD_GRP_HDR"),
                ).Else(
                    If(run_grp_quant,
                        self.w_buf.grp_copy_en.eq(1),
                    ),
                    NextState("LOAD_W"),
                ),
            ]
        else:
            req_w_bytes     = Constant(tn * tk, 32)
            enter_w_data_st = [
                NextValue(w_wr_idx,  0),
                NextValue(w_wr_bank, 0),
                NextState("LOAD_W"),
            ]

        ld_fsm.act("ISSUE_ACT_CMD",
            *act_issue_dma_cmd(
                ld_rd_cmd,
                base       = run_in_base + ld_act_dma_off,
                row_bytes  = tk,
                num_rows   = eff_m,
                row_stride = run_in_row_stride,
                dma_err    = dma_err_r,
                on_ready   = [
                    NextValue(act_wr_cnt,       0),
                    NextValue(w_cmd_prefetched, 0),
                    NextState("LOAD_ACT"),
                ],
            ),
        )

        gemm_after_act = [
            If(w_cmd_prefetched | ld_rd_cmd.ready,
                *enter_w_data_st,
            ).Else(
                NextState("ISSUE_W_CMD"),
            )
        ]

        ld_fsm.act("LOAD_ACT",
            ld_rd_data_rdy.eq(1),
            If(~dma_err_r & run_is_gemm & ~w_cmd_prefetched,
                *drive_dma_cmd_1d(ld_rd_cmd, run_weight_base + ld_w_off, req_w_bytes),
                If(ld_rd_cmd.ready,
                    NextValue(w_cmd_prefetched, 1),
                ),
            ),
            If(dma_err_r,
                NextState("IDLE"),
            ).Elif(main_rd_data.valid,
                act_wr_en.eq(1),
                If(act_wr_cnt == (act_words_eff - 1),
                    *(
                        [
                            If(run_is_bmm,
                                self.transpose.bmm_start.eq(1),
                                NextState("WAIT_BMM_B"),
                            ).Else(
                                *gemm_after_act,
                            )
                        ]
                        if has_transformer else
                        gemm_after_act
                    ),
                ).Else(
                    NextValue(act_wr_cnt, act_wr_cnt + 1),
                ),
            ),
        )

        after_load_w_next = [
            If(ld_k_rem == tk,
                clr_ld_active.eq(1),
                NextState("IDLE"),
            ).Elif(
                (ld_k_rem >= (2 * tk)) &
                ~other_ld_buf_busy &
                (~run_is_gemm_im2col if has_spatial2d else Constant(1, 1)),
                NextState("ISSUE_ACT_CMD"),
            ).Else(
                NextState("CHECK_KTILE"),
            )
        ]

        # 5. Load Packed Weight Sub-Tile (`TN * TK` bytes for 8b, `(TN * TK) // 2` + GroupHeader for 4b).
        if has_lowbit and lowbit_geom_ok:
            ld_fsm.act("ISSUE_W_CMD",
                *act_issue_dma_cmd(
                    ld_rd_cmd,
                    base      = run_weight_base + ld_w_off,
                    row_bytes = cur_w_bytes,
                    dma_err   = dma_err_r,
                    on_ready  = enter_w_data_st,
                ),
            )

            ld_fsm.act("LOAD_GRP_HDR",
                ld_rd_data_rdy.eq(1),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(main_rd_data.valid,
                    self.w_buf.grp_hdr_we.eq(1),
                    If(grp_beat_cnt == (grp_hdr_beats - 1),
                        NextState("LOAD_W"),
                    ).Else(
                        NextValue(grp_beat_cnt, grp_beat_cnt + 1),
                    ),
                ),
            )

            ld_fsm.act("LOAD_W",
                ld_rd_data_rdy.eq(1),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(main_rd_data.valid,
                    w_wr_en.eq(1),
                    If(w_wr_bank == eff_max_w_bank,
                        NextValue(w_wr_bank, 0),
                        If(w_wr_idx == eff_max_w_idx,
                            If(ld_buf,
                                set_buf1.eq(1),
                            ).Else(
                                set_buf0.eq(1),
                            ),
                            NextValue(ld_buf,         ~ld_buf),
                            NextValue(ld_k_rem,       ld_k_rem - tk),
                            NextValue(ld_kt_idx,      ld_kt_idx + 1),
                            NextValue(ld_act_off,     ld_act_off + tk),
                            NextValue(ld_act_dma_off, ld_act_dma_off + ld_act_step),
                            NextValue(ld_w_off,       ld_w_off + cur_w_bytes),
                            If(run_grp_quant,
                                If((ld_grp_kt_cnt + 1) >= grp_kt_period,
                                    NextValue(ld_grp_kt_cnt, 0),
                                ).Else(
                                    NextValue(ld_grp_kt_cnt, ld_grp_kt_cnt + 1),
                                ),
                            ),
                            *after_load_w_next,
                        ).Else(
                            NextValue(w_wr_idx, w_wr_idx + 1),
                        ),
                    ).Else(
                        NextValue(w_wr_bank, w_wr_bank + 1),
                    ),
                ),
            )
        else:
            ld_fsm.act("ISSUE_W_CMD",
                *act_issue_dma_cmd(
                    ld_rd_cmd,
                    base      = run_weight_base + ld_w_off,
                    row_bytes = tn * tk,
                    dma_err   = dma_err_r,
                    on_ready  = enter_w_data_st,
                ),
            )

            ld_fsm.act("LOAD_W",
                ld_rd_data_rdy.eq(1),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(main_rd_data.valid,
                    w_wr_en.eq(1),
                    If(w_wr_bank == (beats_per_wstep - 1),
                        NextValue(w_wr_bank, 0),
                        If(w_wr_idx == ((w_total_words // beats_per_wstep) - 1),
                            If(ld_buf,
                                set_buf1.eq(1),
                            ).Else(
                                set_buf0.eq(1),
                            ),
                            NextValue(ld_buf,         ~ld_buf),
                            NextValue(ld_k_rem,       ld_k_rem - tk),
                            NextValue(ld_kt_idx,      ld_kt_idx + 1),
                            NextValue(ld_act_off,     ld_act_off + tk),
                            NextValue(ld_act_dma_off, ld_act_dma_off + ld_act_step),
                            NextValue(ld_w_off,       ld_w_off + (tn * tk)),
                            *after_load_w_next,
                        ).Else(
                            NextValue(w_wr_idx, w_wr_idx + 1),
                        ),
                    ).Else(
                        NextValue(w_wr_bank, w_wr_bank + 1),
                    ),
                ),
            )

        # ------------------------------------------------------------------------------------------
        # B. Matrix / Spatial2D Compute & Parallel Epilogue Drain FSM (`cp_fsm`)
        # ------------------------------------------------------------------------------------------
        cp_buf_avail    = Signal()
        comp_overwrite  = Signal()
        pe_issuing      = Signal()
        other_buf_avail = Signal()
        comp_ks_step    = Signal(ks_bits + 1)
        comp_ks_last    = Signal(ks_bits)
        pe_pipe_busy    = Signal()

        self.comb += [
            cp_buf_avail.eq(Mux(cp_buf, buf1_ready, buf0_ready)),
            other_buf_avail.eq(Mux(cp_buf, buf0_ready, buf1_ready)),
            comp_overwrite.eq(run_accum_init & first_ktile & (comp_ks == 0)),
            self.pe.ce.eq(1),
            self.pe.valid_i.eq(pe_s0_valid),
            self.pe.tag_i.eq(Cat(pe_s0_m, pe_s0_ng, pe_s0_init)),
            comp_ks_step.eq(
                Mux(run_w_4b, Constant(2, ks_bits + 1), Constant(1, ks_bits + 1))
                if (has_lowbit and double_k_4b) else
                Constant(1, ks_bits + 1)
            ),
            comp_ks_last.eq(
                Mux(run_w_4b, Constant(k_steps - 2, ks_bits), Constant(k_steps - 1, ks_bits))
                if (has_lowbit and double_k_4b) else
                Constant(k_steps - 1, ks_bits)
            ),
            pe_pipe_busy.eq(
                mem_s0_valid | mem_s1_valid | pe_s0_valid | self.pe.s1_valid | self.pe.valid_o |
                (self.unpack.pipe_busy_o if has_lowbit else 0)
            ),
        ]
        # 3-cycle read-to-PE front-end (`pe_issuing -> mem_s0` BRAM read -> `mem_s1` BRAM-out FF -> `pe_s0`).
        self.sync += [
            If(self.ctrl.fields.soft_reset | abort_tile,
                mem_s0_valid.eq(0),
                mem_s1_valid.eq(0),
                pe_s0_valid.eq(0),
            ).Else(
                mem_s0_valid.eq(pe_issuing),
                mem_s0_m.eq(comp_m),
                mem_s0_ng.eq(comp_ng),
                mem_s0_init.eq(comp_overwrite),
                mem_s1_valid.eq(mem_s0_valid),
                mem_s1_m.eq(mem_s0_m),
                mem_s1_ng.eq(mem_s0_ng),
                mem_s1_init.eq(mem_s0_init),
                pe_s0_valid.eq(mem_s1_valid),
                pe_s0_m.eq(mem_s1_m),
                pe_s0_ng.eq(mem_s1_ng),
                pe_s0_init.eq(mem_s1_init),
                pe_s0_act.eq(self.act_buf.act_slice_r),
                pe_s0_act_hi.eq(Mux(run_w_4b, self.act_buf.act_hi_r, Constant(0, simd_bits))),
                pe_s0_w_vec.eq(self.w_buf.w_step_r),
            )
        ]

        cp_idle_chain = If(run_is_mat, NextState("WAIT_BUF"))
        if has_transformer:
            cp_idle_chain = cp_idle_chain.Elif(run_is_trans, NextState("TRANS_WAIT_DONE"))
        if has_spatial2d:
            cp_idle_chain = cp_idle_chain.Elif(run_is_sp_reduce, NextState("SP_WAIT_REDUCE"))

        cp_fsm.act("IDLE",
            If(start_main & ~run_is_pw,
                NextValue(cp_k_rem,    run_k_len),
                NextValue(cp_buf,      0),
                NextValue(first_ktile, 1),
                cp_idle_chain,
            )
        )

        if has_transformer:
            cp_fsm.act("TRANS_WAIT_DONE",
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(trans_done_rdy,
                    NextState("WAIT_WR_DONE"),
                ),
            )

        if has_spatial2d:
            cp_fsm.act("SP_WAIT_REDUCE",
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(sp_reduce_rdy,
                    If(run_accum_out,
                        NextState("ISSUE_WR_CMD"),
                    ).Elif(~ld_active_reg,
                        cp_set_done.eq(1),
                        NextState("IDLE"),
                    ),
                ),
            )

        cp_fsm.act("WAIT_BUF",
            If(dma_err_r,
                NextState("IDLE"),
            ).Elif(cfg_err_reg,
                cp_set_done.eq(1),
                NextState("IDLE"),
            ).Elif(cp_k_rem == 0,
                NextState("FLUSH_PE"),
            ).Elif(cp_buf_avail,
                NextValue(comp_ks, 0),
                NextValue(comp_m,  0),
                NextValue(comp_ng, 0),
                NextState("COMPUTE"),
            ),
        )

        cp_fsm.act("COMPUTE",
            If(dma_err_r,
                NextState("IDLE"),
            ).Else(
                pe_issuing.eq(1),
                If(comp_ng == (n_groups - 1),
                    NextValue(comp_ng, 0),
                    If(comp_m == (eff_m - 1),
                        NextValue(comp_m, 0),
                        If(comp_ks == comp_ks_last,
                            If(cp_buf,
                                clr_buf1.eq(1),
                            ).Else(
                                clr_buf0.eq(1),
                            ),
                            NextValue(cp_buf,      ~cp_buf),
                            NextValue(first_ktile, 0),
                            NextValue(cp_k_rem,    cp_k_rem - tk),
                            If(cp_k_rem == tk,
                                NextState("FLUSH_PE"),
                            ).Elif(other_buf_avail,
                                NextValue(comp_ks, 0),
                                NextState("COMPUTE"),
                            ).Else(
                                NextState("WAIT_BUF"),
                            ),
                        ).Else(
                            NextValue(comp_ks, comp_ks + comp_ks_step),
                        ),
                    ).Else(
                        NextValue(comp_m, comp_m + 1),
                    ),
                ).Else(
                    NextValue(comp_ng, comp_ng + 1),
                ),
            ),
        )

        cp_fsm.act("FLUSH_PE",
            If(dma_err_r,
                NextState("IDLE"),
            ).Elif(~pe_pipe_busy,
                If(run_accum_out,
                    NextState("ISSUE_WR_CMD"),
                ).Elif(~ld_active_reg,
                    cp_set_done.eq(1),
                    NextState("IDLE"),
                ),
            ),
        )

        # Shared `RequantEpilogue + FUSED_LUT` Drain & `OutputWordPacker` Wiring -------------------
        epi_sink_ready    = Signal()
        epi_source_valid  = Signal()
        epi_source_ready  = Signal()
        epi_source_last   = Signal()
        epi_sink_last     = Signal()
        in_gemm_drain_r   = Signal()
        in_pw_drain       = Signal()
        in_any_epi_drain  = Signal()
        gemm_out_ready    = Signal()
        pack_sink_rdy     = Signal()
        dr0_src_last      = Signal()
        dr0_feed_avail    = Signal()
        dr0_next_last     = Signal()
        gemm_pack_clear   = Signal()
        gemm_pack_push_en = Signal()

        cp_fsm.act("ISSUE_WR_CMD",
            *act_issue_dma_cmd(
                gemm_wr_cmd,
                base       = run_out_base,
                row_bytes  = tn,
                num_rows   = eff_m,
                row_stride = run_out_row_stride,
                dma_err    = dma_err_r,
                on_ready   = [
                    gemm_pack_clear.eq(1),
                    NextValue(out_m,           0),
                    NextValue(out_n_vec,       0),
                    NextValue(feed_done,       0),
                    NextValue(in_gemm_drain_r, 1),
                    NextState("DRAIN_OUT"),
                ],
            ),
        )

        epi_out_valid = Signal()
        epi_out_last  = Signal()
        self.comb += [
            in_gemm_drain.eq(in_gemm_drain_r),
            in_pw_drain.eq(self.pointwise.in_pw_drain_o if has_pointwise else 0),
            in_any_epi_drain.eq(in_gemm_drain | in_pw_drain),
            gemm_out_ready.eq(in_gemm_drain & (~self.packer.wr_valid | cp_wr_data.ready)),
            pack_sink_rdy.eq(in_any_epi_drain & (~self.packer.wr_valid | cp_wr_data.ready)),
            s5_ce.eq(~s5_valid | pack_sink_rdy),
            epi_source_ready.eq(
                Mux(run_fused_lut, in_any_epi_drain & s5_ce, pack_sink_rdy)
                if has_pointwise else
                pack_sink_rdy
            ),
            epi_sink_ready.eq(self.epilogues[0].sink.ready),
            epi_source_valid.eq(self.epilogues[0].source.valid),
            epi_source_last.eq(self.epilogues[0].source.last),
            epi_out_valid.eq(Mux(run_fused_lut, s5_valid, epi_source_valid) if has_pointwise else epi_source_valid),
            epi_out_last.eq(Mux(run_fused_lut, s5_last, epi_source_last)    if has_pointwise else epi_source_last),
            dr0_ce.eq(~dr0_valid | epi_sink_ready),
            dr0_src_last.eq((out_m == (eff_m - 1)) & (out_n_vec == (n_vecs - 1))),
            dr0_feed_avail.eq(
                Mux(in_pw_drain, self.pointwise.epi_feed_avail_o, dr_rd_valid)
                if has_pointwise else
                dr_rd_valid
            ),
            dr0_next_last.eq(
                Mux(in_pw_drain, self.pointwise.epi_sink_last_o, dr_rd_last)
                if has_pointwise else
                dr_rd_last
            ),
            epi_sink_last.eq(dr0_last),
            self.packer.wr_ready.eq(cp_wr_data.ready),
            cp_wr_data.data.eq(self.packer.wr_data),
            cp_wr_data.last.eq(self.packer.wr_last),
        ]

        if has_pointwise:
            self.comb += [
                self.packer.clear.eq(
                    self.ctrl.fields.soft_reset | abort_tile | launch_go |
                    gemm_pack_clear | self.pointwise.pack_clear_o
                ),
                self.packer.push_en.eq(gemm_pack_push_en | self.pointwise.pack_push_en_o),
                self.packer.push_last.eq(
                    Mux(active_pw_op, self.pointwise.pack_push_last_o, epi_out_last)
                ),
                cp_wr_data.valid.eq(
                    (in_gemm_drain | self.pointwise.wr_stream_en_o) & self.packer.wr_valid
                ),
                self.pointwise.dr0_ce_i.eq(dr0_ce),
                self.pointwise.epi_source_valid_i.eq(epi_out_valid),
                self.pointwise.epi_source_last_i.eq(epi_out_last),
                self.pointwise.pack_wr_valid_i.eq(self.packer.wr_valid),
                self.pointwise.pack_chunk_last_i.eq(self.packer.chunk_last),
                self.pointwise.pack_last_done_i.eq(self.packer.last_done),
            ]
        else:
            self.comb += [
                self.packer.clear.eq(
                    self.ctrl.fields.soft_reset | abort_tile | launch_go | gemm_pack_clear
                ),
                self.packer.push_en.eq(gemm_pack_push_en),
                self.packer.push_last.eq(epi_out_last),
                cp_wr_data.valid.eq(in_gemm_drain & self.packer.wr_valid),
            ]

        self.sync += [
            If(self.ctrl.fields.soft_reset | abort_tile | launch_go | ~in_gemm_drain,
                dr_rd_valid.eq(0),
            ).Elif(dr0_ce,
                dr_rd_valid.eq(~feed_done),
                dr_rd_last.eq(dr0_src_last),
                *[dr_rd_acc[d].eq(gemm_acc_vec[d]) for d in range(drain_lanes)],
            ),
            If(self.ctrl.fields.soft_reset | abort_tile | launch_go | ~in_any_epi_drain,
                dr0_valid.eq(0),
            ).Elif(dr0_ce,
                dr0_valid.eq(dr0_feed_avail),
                dr0_last.eq(dr0_next_last),
                *[dr0_acc[d].eq(dr0_acc_c[d]) for d in range(drain_lanes)],
                *[dr0_corr_a[d].eq(dr0_corra_c[d]) for d in range(drain_lanes)],
                *[dr0_corr_b[d].eq(dr0_corrb_c[d]) for d in range(drain_lanes)],
                *[dr0_bias[d].eq(dr0_bias_c[d]) for d in range(drain_lanes)],
                *[dr0_mult[d].eq(dr0_mult_c[d]) for d in range(drain_lanes)],
                *[dr0_shift[d].eq(dr0_sh_c[d]) for d in range(drain_lanes)],
            ),
            If(self.ctrl.fields.soft_reset | abort_tile | launch_go | ~in_any_epi_drain | ~run_fused_lut,
                s5_valid.eq(0),
            ).Elif(s5_ce,
                s5_valid.eq(in_any_epi_drain & epi_source_valid),
                s5_last.eq(epi_source_last),
            ),
        ]

        for d in range(drain_lanes):
            self.comb += [
                self.epilogues[d].sink.valid.eq(in_any_epi_drain & dr0_valid),
                self.epilogues[d].sink.last.eq(epi_sink_last),
                self.epilogues[d].source.ready.eq(epi_source_ready),
            ]

        cp_fsm.act("DRAIN_OUT",
            If(dma_err_r,
                gemm_pack_clear.eq(1),
                NextValue(in_gemm_drain_r, 0),
                NextState("IDLE"),
            ).Else(
                If(~feed_done & dr0_ce,
                    If(out_n_vec == (n_vecs - 1),
                        NextValue(out_n_vec, 0),
                        If(out_m == (eff_m - 1),
                            NextValue(feed_done, 1),
                        ).Else(
                            NextValue(out_m, out_m + 1),
                        ),
                    ).Else(
                        NextValue(out_n_vec, out_n_vec + 1),
                    ),
                ),

                If(self.packer.last_done,
                    NextValue(in_gemm_drain_r, 0),
                    NextState("WAIT_WR_DONE"),
                ),

                If(epi_out_valid & gemm_out_ready,
                    gemm_pack_push_en.eq(1),
                ),
            ),
        )

        cp_fsm.act("WAIT_WR_DONE",
            If(dma_err_r,
                NextState("IDLE"),
            ).Elif(self.wr_done & ~ld_active_reg,
                cp_set_done.eq(1),
                NextState("IDLE"),
            ),
        )

        # Performance & Unhidden Stall Counters ----------------------------------------------------
        main_rd_stall   = Signal()
        main_wr_stall   = Signal()
        main_stall      = Signal()
        rd_grp_hdr_wait = ld_fsm.ongoing("LOAD_GRP_HDR") if (has_lowbit and lowbit_geom_ok) else 0
        rd_lut_wait     = ld_fsm.ongoing("LOAD_LUT")     if has_pointwise                  else 0
        pw_rd_wait      = self.pointwise.rd_wait         if has_pointwise                  else 0
        pw_wr_wait      = self.pointwise.wr_wait         if has_pointwise                  else 0
        rd_wait_states  = (
            ld_fsm.ongoing("LOAD_EPI") |
            rd_lut_wait |
            ld_fsm.ongoing("LOAD_ACT") |
            ld_fsm.ongoing("LOAD_W") |
            rd_grp_hdr_wait |
            pw_rd_wait
        )

        sp_rd_stall = self.spatial2d.rd_stall if has_spatial2d else 0
        tr_rd_stall = self.transpose.rd_stall if has_transformer else 0
        tr_wr_stall = self.transpose.wr_stall if has_transformer else 0
        self.comb += [
            main_rd_stall.eq(
                (base_rd_cmd.valid & ~base_rd_cmd.ready & ~ld_fsm.ongoing("LOAD_ACT")) |
                (rd_wait_states & ~main_rd_data.valid) |
                sp_rd_stall |
                tr_rd_stall
            ),
            main_wr_stall.eq(
                (cp_wr_cmd.valid & ~cp_wr_cmd.ready) |
                (cp_wr_data.valid & ~cp_wr_data.ready) |
                ((cp_fsm.ongoing("WAIT_WR_DONE") | pw_wr_wait) & ~self.wr_done) |
                tr_wr_stall
            ),
            main_stall.eq((main_rd_stall & ~pe_issuing) | main_wr_stall),
        ]

        stall_expr = main_stall
        if has_transformer:
            stall_expr = Mux(active_norm_op, self.norm_reduce.rd_stall | self.norm_reduce.wr_stall, stall_expr)
        if has_pointwise:
            stall_expr = Mux(active_dma_ops, self.dma_ops.rd_stall | self.dma_ops.wr_stall, stall_expr)
        self.comb += stall_sig.eq(stall_expr)

        self.sync += [
            launch_go.eq(0),
            If(self.ctrl.fields.soft_reset,
                busy_reg.eq(0),
                active_pw_op.eq(0),
                active_dma_ops.eq(0),
                active_norm_op.eq(0),
                done_reg.eq(0),
                dma_err_reg.eq(0),
                cfg_err_reg.eq(0),
                perf_cyc_reg.eq(0),
                perf_stall_reg.eq(0),
                in_gemm_drain_r.eq(0),
            ).Elif(abort_tile,
                busy_reg.eq(0),
                dma_err_reg.eq(1),
                done_reg.eq(1),
                in_gemm_drain_r.eq(0),
            ).Elif(start_req,
                dma_err_reg.eq(0),
                perf_cyc_reg.eq(0),
                perf_stall_reg.eq(0),
                in_gemm_drain_r.eq(0),
                If(~cfg_ok,
                    busy_reg.eq(0),
                    cfg_err_reg.eq(1),
                    done_reg.eq(1),
                ).Else(
                    busy_reg.eq(1),
                    launch_go.eq(1),
                    active_pw_op.eq(is_pw_op),
                    active_dma_ops.eq(is_dma_op),
                    active_norm_op.eq(is_norm_op),
                    run_is_gemm.eq(is_gemm),
                    run_is_bmm.eq(is_bmm_op),
                    run_is_mat.eq(is_mat_op),
                    run_is_trans.eq(is_trans_op),
                    run_is_sp_reduce.eq(is_sp_reduce),
                    run_is_gemm_im2col.eq(is_gemm_im2col),
                    run_is_add.eq(is_add_op),
                    run_is_mul.eq(is_mul_op),
                    run_is_lut.eq(is_lut_op),
                    run_is_pw.eq(is_pw_op),
                    run_in_u8.eq(in_is_u8),
                    run_w_u8.eq(w_is_u8),
                    run_out_u8.eq(out_is_u8),
                    run_w_4b.eq(w_is_4b),
                    run_w_u4.eq(w_is_u4),
                    run_grp_quant.eq(is_grp_quant),
                    run_grp_shift.eq(grp_shift_cfg),
                    run_accum_init.eq(eff_accum_init),
                    run_accum_out.eq(eff_accum_out),
                    run_per_channel.eq(eff_per_channel),
                    run_fused_lut.eq(eff_fused_lut),
                    run_asym_w_zp.eq(eff_asym_w_zp),
                    run_pool_bypass.eq(pool_bypass_e),
                    run_can_reuse_epi.eq(can_reuse_epi),
                    run_can_reuse_lut.eq(can_reuse_lut),
                    run_sp_cache_reset.eq(eff_sp_cache_reset),
                    run_effm.eq(start_effm),
                    run_in_base.eq(eff_in_base),
                    run_weight_base.eq(eff_weight_base),
                    run_epi_base.eq(eff_epi_base),
                    run_out_base.eq(eff_out_base),
                    run_in_row_stride.eq(eff_in_row_stride),
                    run_out_row_stride.eq(eff_out_row_stride),
                    run_k_len.eq(eff_k_len),
                    run_in2_stride.eq(eff_in2_stride),
                    run_zp_i16.eq(zp_i16),
                    run_cmin_i16.eq(cmin_i16),
                    run_cmax_i16.eq(cmax_i16),
                    run_pad_zp_cfg.eq(eff_pad_zp_cfg),
                    run_spatial_cfg.eq(eff_spatial_cfg),
                    run_tile_blocked_in.eq(eff_tile_blocked_in & is_mat_op & ~is_gemm_im2col),
                    cfg_err_reg.eq(0),
                    done_reg.eq(0),
                ),
            ).Elif(busy_reg,
                If(~active_pw_op & ~active_dma_ops & ~active_norm_op & ld_set_cfg_err,
                    cfg_err_reg.eq(1),
                ),
                If(op_done,
                    busy_reg.eq(0),
                    done_reg.eq(1),
                ).Else(
                    perf_cyc_reg.eq(perf_cyc_reg + 1),
                    If(stall_sig,
                        perf_stall_reg.eq(perf_stall_reg + 1),
                    ),
                ),
            ),
        ]
