#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Bus-independent Output-Stationary GEMM/Conv & Pointwise Tile Engine for LiteXNN (Unit U4)."""

import math

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream
from litex.soc.interconnect.csr import *

from litexnn.common import (
    LOWBIT_GROUP_ENTRY_BYTES,
    DType,
    HWFeature,
    HWOpMode,
    HardwareConfig,
    align_up,
    is_w4_double_k,
)
from litexnn.core.pe import SIMDPEArray
from litexnn.core.accum import TileAccumulator
from litexnn.core.epilogue import RequantEpilogue
from litexnn.core.subengine import (
    DMA_CMD_LAYOUT,
    DMAStreamMux,
)
from litexnn.core.dma_ops import DMA2DOpEngine
from litexnn.core.spatial2d import Spatial2DUnit
from litexnn.core.transpose import TileTransposeUnit
from litexnn.core.norm_reduce import NormReduceEngine
from litexnn.core.unpack import WeightUnpacker


# Tile Engine --------------------------------------------------------------------------------------

class TileEngine(LiteXModule):
    """Output-Stationary `[TM, TN]` GEMM/Conv, Spatial2D & Modular Pointwise/DMA Tile Engine.

    Communicates with external memory exclusively through bus-agnostic 2D strided DMA command
    and data streams (`rd_cmd`, `rd_data`, `wr_cmd`, `wr_data`, `wr_done`, `dma_err`) so the
    identical compute datapath runs unchanged over `LiteDRAMNativePort`, `Wishbone`, or standalone
    simulation stream drivers.

    Hardware capability blocks are statically gated by `cfg.features` (`HWFeature`):
      - `CORE_BASE`: Resident INT8 GEMM/Conv engine + Ping-Pong + parallel `RequantEpilogue` + `m_valid`.
      - `POINTWISE`: Adds Tier-1/2 `UINT8` + asymmetric `w_zp` row-sum compensation, `256B`
                     programmable LUT (fused & standalone `LUT_ACT`), streaming `ELEMWISE_ADD` /
                     `ELEMWISE_MUL` (sharing the 8-lane `RequantEpilogue`), plus the Tier-3 peer
                     streaming `DMA2DOpEngine` (`COPY_2D`, `FILL_CONST`, `RESIZE_NN`) behind
                     `DMAStreamMux`.
      - `SPATIAL2D`: Adds `Spatial2DUnit` for on-the-fly 2D `3D im2col + Dilated Conv` (`GEMM` +
                     `spatial_im2col`), `DW_CONV`, `MAXPOOL`, and `AVGPOOL` / `GLOBAL_AVGPOOL`.
    """
    def __init__(self, cfg: HardwareConfig | None = None):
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
            CSRField("out_zp",    offset=0,  size=8, reset=0,    description="Output zero-point byte (`int8` for INT8, `uint8` for UINT8)."),
            CSRField("clamp_min", offset=8,  size=8, reset=0x80, description="Output minimum clamp byte (`int8` for INT8, `uint8` for UINT8)."),
            CSRField("clamp_max", offset=16, size=8, reset=0x7F, description="Output maximum clamp byte (`int8` for INT8, `uint8` for UINT8)."),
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

        # Datapath & Peer Sub-Engine Submodules.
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

        self.epilogues = []
        for d in range(drain_lanes):
            epi_u = ResetInserter()(RequantEpilogue())
            setattr(self.submodules, f"epilogue_{d}", epi_u)
            self.epilogues.append(epi_u)
        self.epilogue = self.epilogues[0]

        n_dma_clients    = 1 + int(has_pointwise) + int(has_transformer)
        dma_ops_mux_idx  = 1
        norm_mux_idx     = 2 if has_pointwise else 1
        self.dma_mux     = ResetInserter()(DMAStreamMux(dma_bus_width=dw, n_clients=n_dma_clients))
        if has_pointwise:
            self.dma_ops = ResetInserter()(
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

        # Internal Main Compute Datapath DMA Stream Quartet (Client 0 on `DMAStreamMux`).
        main_rd_cmd  = stream.Endpoint(DMA_CMD_LAYOUT, name="main_rd_cmd")
        main_rd_data = stream.Endpoint([("data", dw)], name="main_rd_data")
        main_wr_cmd  = stream.Endpoint(DMA_CMD_LAYOUT, name="main_wr_cmd")
        main_wr_data = stream.Endpoint([("data", dw)], name="main_wr_data")
        ld_rd_cmd    = stream.Endpoint(DMA_CMD_LAYOUT, name="ld_rd_cmd")
        cp_wr_cmd    = stream.Endpoint(DMA_CMD_LAYOUT, name="cp_wr_cmd")
        cp_wr_data   = stream.Endpoint([("data", dw)], name="cp_wr_data")

        self.comb += [
            self.dma_mux.reset.eq(self.ctrl.fields.soft_reset),
            self.dma_mux.connect_client(0, main_rd_cmd, main_rd_data, main_wr_cmd, main_wr_data),
            self.dma_mux.rd_cmd.connect(self.rd_cmd),
            self.rd_data.connect(self.dma_mux.rd_data),
            self.dma_mux.wr_cmd.connect(self.wr_cmd),
            self.dma_mux.wr_data.connect(self.wr_data),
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
                tr_wr_active.eq(self.flags.fields.op_mode == int(HWOpMode.TRANSPOSE_2D)),
                self.transpose.rd_data_valid.eq(main_rd_data.valid),
                self.transpose.rd_data_data.eq(main_rd_data.data),

                main_wr_cmd.valid.eq(Mux(tr_wr_active, self.transpose.wr_cmd.valid, cp_wr_cmd.valid)),
                main_wr_cmd.first.eq(Mux(tr_wr_active, self.transpose.wr_cmd.first, cp_wr_cmd.first)),
                main_wr_cmd.last.eq(Mux(tr_wr_active, self.transpose.wr_cmd.last, cp_wr_cmd.last)),
                main_wr_cmd.base.eq(Mux(tr_wr_active, self.transpose.wr_cmd.base, cp_wr_cmd.base)),
                main_wr_cmd.row_bytes.eq(Mux(tr_wr_active, self.transpose.wr_cmd.row_bytes, cp_wr_cmd.row_bytes)),
                main_wr_cmd.num_rows.eq(Mux(tr_wr_active, self.transpose.wr_cmd.num_rows, cp_wr_cmd.num_rows)),
                main_wr_cmd.row_stride.eq(Mux(tr_wr_active, self.transpose.wr_cmd.row_stride, cp_wr_cmd.row_stride)),
                self.transpose.wr_cmd.ready.eq(tr_wr_active & main_wr_cmd.ready),
                cp_wr_cmd.ready.eq(~tr_wr_active & main_wr_cmd.ready),

                main_wr_data.valid.eq(Mux(tr_wr_active, self.transpose.wr_data.valid, cp_wr_data.valid)),
                main_wr_data.first.eq(Mux(tr_wr_active, self.transpose.wr_data.first, cp_wr_data.first)),
                main_wr_data.last.eq(Mux(tr_wr_active, self.transpose.wr_data.last, cp_wr_data.last)),
                main_wr_data.data.eq(Mux(tr_wr_active, self.transpose.wr_data.data, cp_wr_data.data)),
                self.transpose.wr_data.ready.eq(tr_wr_active & main_wr_data.ready),
                cp_wr_data.ready.eq(~tr_wr_active & main_wr_data.ready),
            ]
        else:
            self.comb += [
                tr_rd_cmd_active.eq(0),
                cp_wr_cmd.connect(main_wr_cmd),
                cp_wr_data.connect(main_wr_data),
            ]

        if has_spatial2d and has_transformer:
            self.comb += [
                If(sp_rd_cmd_active,
                    main_rd_cmd.valid.eq(self.spatial2d.rd_cmd.valid),
                    main_rd_cmd.first.eq(self.spatial2d.rd_cmd.first),
                    main_rd_cmd.last.eq(self.spatial2d.rd_cmd.last),
                    main_rd_cmd.base.eq(self.spatial2d.rd_cmd.base),
                    main_rd_cmd.row_bytes.eq(self.spatial2d.rd_cmd.row_bytes),
                    main_rd_cmd.num_rows.eq(self.spatial2d.rd_cmd.num_rows),
                    main_rd_cmd.row_stride.eq(self.spatial2d.rd_cmd.row_stride),
                ).Elif(tr_rd_cmd_active,
                    main_rd_cmd.valid.eq(self.transpose.rd_cmd.valid),
                    main_rd_cmd.first.eq(self.transpose.rd_cmd.first),
                    main_rd_cmd.last.eq(self.transpose.rd_cmd.last),
                    main_rd_cmd.base.eq(self.transpose.rd_cmd.base),
                    main_rd_cmd.row_bytes.eq(self.transpose.rd_cmd.row_bytes),
                    main_rd_cmd.num_rows.eq(self.transpose.rd_cmd.num_rows),
                    main_rd_cmd.row_stride.eq(self.transpose.rd_cmd.row_stride),
                ).Else(
                    main_rd_cmd.valid.eq(ld_rd_cmd.valid),
                    main_rd_cmd.first.eq(ld_rd_cmd.first),
                    main_rd_cmd.last.eq(ld_rd_cmd.last),
                    main_rd_cmd.base.eq(ld_rd_cmd.base),
                    main_rd_cmd.row_bytes.eq(ld_rd_cmd.row_bytes),
                    main_rd_cmd.num_rows.eq(ld_rd_cmd.num_rows),
                    main_rd_cmd.row_stride.eq(ld_rd_cmd.row_stride),
                ),
                self.spatial2d.rd_cmd.ready.eq(sp_rd_cmd_active & main_rd_cmd.ready),
                self.transpose.rd_cmd.ready.eq(~sp_rd_cmd_active & tr_rd_cmd_active & main_rd_cmd.ready),
                ld_rd_cmd.ready.eq(~sp_rd_cmd_active & ~tr_rd_cmd_active & main_rd_cmd.ready),
            ]
        elif has_spatial2d:
            self.comb += [
                main_rd_cmd.valid.eq(Mux(sp_rd_cmd_active, self.spatial2d.rd_cmd.valid, ld_rd_cmd.valid)),
                main_rd_cmd.first.eq(Mux(sp_rd_cmd_active, self.spatial2d.rd_cmd.first, ld_rd_cmd.first)),
                main_rd_cmd.last.eq(Mux(sp_rd_cmd_active, self.spatial2d.rd_cmd.last, ld_rd_cmd.last)),
                main_rd_cmd.base.eq(Mux(sp_rd_cmd_active, self.spatial2d.rd_cmd.base, ld_rd_cmd.base)),
                main_rd_cmd.row_bytes.eq(Mux(sp_rd_cmd_active, self.spatial2d.rd_cmd.row_bytes, ld_rd_cmd.row_bytes)),
                main_rd_cmd.num_rows.eq(Mux(sp_rd_cmd_active, self.spatial2d.rd_cmd.num_rows, ld_rd_cmd.num_rows)),
                main_rd_cmd.row_stride.eq(Mux(sp_rd_cmd_active, self.spatial2d.rd_cmd.row_stride, ld_rd_cmd.row_stride)),
                self.spatial2d.rd_cmd.ready.eq(sp_rd_cmd_active & main_rd_cmd.ready),
                ld_rd_cmd.ready.eq(~sp_rd_cmd_active & main_rd_cmd.ready),
            ]
        elif has_transformer:
            self.comb += [
                main_rd_cmd.valid.eq(Mux(tr_rd_cmd_active, self.transpose.rd_cmd.valid, ld_rd_cmd.valid)),
                main_rd_cmd.first.eq(Mux(tr_rd_cmd_active, self.transpose.rd_cmd.first, ld_rd_cmd.first)),
                main_rd_cmd.last.eq(Mux(tr_rd_cmd_active, self.transpose.rd_cmd.last, ld_rd_cmd.last)),
                main_rd_cmd.base.eq(Mux(tr_rd_cmd_active, self.transpose.rd_cmd.base, ld_rd_cmd.base)),
                main_rd_cmd.row_bytes.eq(Mux(tr_rd_cmd_active, self.transpose.rd_cmd.row_bytes, ld_rd_cmd.row_bytes)),
                main_rd_cmd.num_rows.eq(Mux(tr_rd_cmd_active, self.transpose.rd_cmd.num_rows, ld_rd_cmd.num_rows)),
                main_rd_cmd.row_stride.eq(Mux(tr_rd_cmd_active, self.transpose.rd_cmd.row_stride, ld_rd_cmd.row_stride)),
                self.transpose.rd_cmd.ready.eq(tr_rd_cmd_active & main_rd_cmd.ready),
                ld_rd_cmd.ready.eq(~tr_rd_cmd_active & main_rd_cmd.ready),
            ]
        else:
            self.comb += ld_rd_cmd.connect(main_rd_cmd)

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
        is_dma_op      = Signal()
        has_wzp        = has_pointwise or has_lowbit

        self.comb += [
            op_mode.eq(self.flags.fields.op_mode),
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
                is_gemm_im2col.eq(is_gemm & self.flags.fields.spatial_im2col),
                self.spatial2d.reset.eq(self.ctrl.fields.soft_reset | abort_tile),
                self.spatial2d.op_mode.eq(op_mode),
                self.spatial2d.spatial_im2col.eq(self.flags.fields.spatial_im2col),
                self.spatial2d.accum_init.eq(self.flags.fields.accum_init),
                self.spatial2d.asym_w_zp.eq(self.flags.fields.asym_w_zp),
                self.spatial2d.in_is_u8.eq(in_is_u8),
                self.spatial2d.w_is_u8.eq(w_is_u8),
                self.spatial2d.out_is_u8.eq(out_is_u8),
                self.spatial2d.in_base.eq(self.in_base.storage),
                self.spatial2d.weight_base.eq(self.weight_base.storage),
                self.spatial2d.in_row_stride.eq(self.in_row_stride.storage),
                self.spatial2d.k_len.eq(self.k_len.storage),
                self.spatial2d.in2_base.eq(self.in2_base.storage),
                self.spatial2d.out_w_cfg.eq(self.tile_coord.storage[16:32]),
                self.spatial2d.oh_start_cfg.eq(self.tile_coord.storage[0:16]),
                self.spatial2d.ow_start_cfg.eq(self.in2_base.storage[16:32]),
                self.spatial2d.spatial_cfg.eq(self.spatial_cfg.storage),
                self.spatial2d.window_cfg.eq(self.window_cfg.storage),
                self.spatial2d.pad_zp_cfg.eq(self.pad_zp_cfg.storage),
                self.spatial2d.dma_err.eq(dma_err_r),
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
                in_is_u8.eq(self.flags.fields.in_dtype == int(DType.UINT8)),
                w_is_u8.eq(self.flags.fields.w_dtype == int(DType.UINT8)),
                out_is_u8.eq(self.flags.fields.out_dtype == int(DType.UINT8)),
                is_add_op.eq(op_mode == int(HWOpMode.ELEMWISE_ADD)),
                is_mul_op.eq(op_mode == int(HWOpMode.ELEMWISE_MUL)),
                is_lut_op.eq(op_mode == int(HWOpMode.LUT_ACT)),
                is_dma_op.eq(op_mode == int(HWOpMode.DMA_2D_OP)),

                self.dma_ops.reset.eq(self.ctrl.fields.soft_reset),
                self.dma_mux.connect_subengine(dma_ops_mux_idx, self.dma_ops),
                self.dma_ops.wr_done.eq(self.wr_done),
                self.dma_ops.dma_err.eq(dma_err_r),
                self.dma_ops.in_base.eq(self.in_base.storage),
                self.dma_ops.out_base.eq(self.out_base.storage),
                self.dma_ops.in_row_stride.eq(self.in_row_stride.storage),
                self.dma_ops.out_row_stride.eq(self.out_row_stride.storage),
                self.dma_ops.row_bytes.eq(self.k_len.storage),
                self.dma_ops.spatial_cfg.eq(self.spatial_cfg.storage),
                self.dma_ops.window_cfg.eq(self.window_cfg.storage),
                self.dma_ops.fill_byte.eq(self.pad_zp_cfg.storage[0:8]),
                self.dma_ops.m_valid.eq(self.flags.fields.m_valid),
            ]
        else:
            self.comb += [
                in_is_u8.eq(0),
                w_is_u8.eq(0),
                out_is_u8.eq(0),
                is_add_op.eq(0),
                is_mul_op.eq(0),
                is_lut_op.eq(0),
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
                self.transpose.modifier_flag.eq(self.flags.fields.modifier_flag),
                self.transpose.w_is_u8.eq(w_is_u8),
                self.transpose.in_base.eq(self.in_base.storage),
                self.transpose.out_base.eq(self.out_base.storage),
                self.transpose.in_row_stride.eq(self.in_row_stride.storage),
                self.transpose.out_row_stride.eq(self.out_row_stride.storage),
                self.transpose.in2_base.eq(self.in2_base.storage),
                self.transpose.in2_stride.eq(self.in2_stride.storage),
                self.transpose.k_len.eq(self.k_len.storage),
                self.transpose.spatial_cfg.eq(self.spatial_cfg.storage),
                self.transpose.pad_zp_cfg.eq(self.pad_zp_cfg.storage),
                self.transpose.tile_coord.eq(self.tile_coord.storage),
                self.transpose.dma_err.eq(dma_err_r),

                self.norm_reduce.reset.eq(self.ctrl.fields.soft_reset),
                self.dma_mux.connect_subengine(norm_mux_idx, self.norm_reduce),
                self.norm_reduce.wr_done.eq(self.wr_done),
                self.norm_reduce.dma_err.eq(dma_err_r),
                self.norm_reduce.op_mode.eq(op_mode),
                self.norm_reduce.per_channel.eq(self.flags.fields.per_channel),
                self.norm_reduce.in_is_u8.eq(in_is_u8),
                self.norm_reduce.out_is_u8.eq(out_is_u8),
                self.norm_reduce.m_valid.eq(self.flags.fields.m_valid),
                self.norm_reduce.in_base.eq(self.in_base.storage),
                self.norm_reduce.epi_base.eq(self.epi_base.storage),
                self.norm_reduce.out_base.eq(self.out_base.storage),
                self.norm_reduce.in_row_stride.eq(self.in_row_stride.storage),
                self.norm_reduce.out_row_stride.eq(self.out_row_stride.storage),
                self.norm_reduce.row_bytes.eq(self.k_len.storage),
                self.norm_reduce.spatial_cfg.eq(self.spatial_cfg.storage),
                self.norm_reduce.in_zp_raw.eq(self.pad_zp_cfg.storage[0:8]),
                self.norm_reduce.out_zp_raw.eq(self.quant_cfg.fields.out_zp),
                self.norm_reduce.clamp_min_raw.eq(self.quant_cfg.fields.clamp_min),
                self.norm_reduce.clamp_max_raw.eq(self.quant_cfg.fields.clamp_max),
            ]
        else:
            self.comb += [
                is_trans_op.eq(0),
                is_bmm_op.eq(0),
                is_norm_op.eq(0),
            ]

        if has_lowbit:
            self.comb += [
                w_is_i4.eq(self.flags.fields.w_dtype == int(DType.INT4)),
                w_is_u4.eq(self.flags.fields.w_dtype == int(DType.UINT4)),
                w_is_4b.eq(is_gemm & (w_is_i4 | w_is_u4)),
                is_grp_quant.eq(w_is_4b & self.flags.fields.modifier_flag),
                grp_shift_cfg.eq(self.window_cfg.storage[4:8]),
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

        # Sign-extend 8-bit `quant_cfg` fields (XORing with `0x80` when `out_dtype == UINT8` so
        # unsigned `[0..255]` bounds map cleanly to signed `[-128..127]` inside `RequantEpilogue`).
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
            zp_raw.eq(Mux(out_is_u8, self.quant_cfg.fields.out_zp ^ 0x80, self.quant_cfg.fields.out_zp)),
            cmin_raw.eq(Mux(out_is_u8, self.quant_cfg.fields.clamp_min ^ 0x80, self.quant_cfg.fields.clamp_min)),
            cmax_raw.eq(Mux(out_is_u8, self.quant_cfg.fields.clamp_max ^ 0x80, self.quant_cfg.fields.clamp_max)),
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
                epi_u.zp_out.eq(zp_i16),
                epi_u.clamp_min.eq(cmin_i16),
                epi_u.clamp_max.eq(cmax_i16),
                epi_u.pair_add.eq(is_add_op),
            ]

        # On-Chip Memories -------------------------------------------------------------------------

        # 1. Banked Per-Channel Epilogue Parameter Memories (`drain_lanes` banks of `TN // drain_lanes`).
        epi_bank_depth = max(2, n_vecs)
        epi_addr_bits  = max(1, bits_for(epi_bank_depth - 1))
        epi_lane_bits  = max(1, bits_for(max(1, drain_lanes - 1)))

        epi_bias_wrs  = []
        epi_mult_wrs  = []
        epi_shift_wrs = []
        epi_wzp_wrs   = []
        epi_bias_rds  = []
        epi_mult_rds  = []
        epi_shift_rds = []
        epi_wzp_rds   = []

        for d in range(drain_lanes):
            b_mem = Memory(32, epi_bank_depth, name=f"epi_bias_b{d}")
            m_mem = Memory(32, epi_bank_depth, name=f"epi_mult_b{d}")
            s_mem = Memory(8,  epi_bank_depth, name=f"epi_shift_b{d}")

            b_wr = b_mem.get_port(write_capable=True)
            m_wr = m_mem.get_port(write_capable=True)
            s_wr = s_mem.get_port(write_capable=True)

            b_rd = b_mem.get_port(async_read=True)
            m_rd = m_mem.get_port(async_read=True)
            s_rd = s_mem.get_port(async_read=True)

            self.specials += (
                b_mem, b_wr, b_rd,
                m_mem, m_wr, m_rd,
                s_mem, s_wr, s_rd,
            )
            epi_bias_wrs.append(b_wr)
            epi_mult_wrs.append(m_wr)
            epi_shift_wrs.append(s_wr)
            epi_bias_rds.append(b_rd)
            epi_mult_rds.append(m_rd)
            epi_shift_rds.append(s_rd)

            if has_wzp:
                z_mem = Memory(8, epi_bank_depth, name=f"epi_wzp_b{d}")
                z_wr  = z_mem.get_port(write_capable=True)
                z_rd  = z_mem.get_port(async_read=True)
                self.specials += z_mem, z_wr, z_rd
                epi_wzp_wrs.append(z_wr)
                epi_wzp_rds.append(z_rd)

        # Dedicated registers for channel 0 (`per_channel == 0` broadcast) & channel 1 (`ELEMWISE_ADD`).
        ch0_bias   = Signal((32, True), reset_less=True)
        ch0_mult   = Signal((32, True), reset_less=True)
        ch0_shift  = Signal(8,          reset_less=True)
        ch0_wzp    = Signal((8, True),  reset_less=True)
        ch1_bias   = Signal((32, True), reset_less=True)
        ch1_mult   = Signal((32, True), reset_less=True)
        ch1_shift  = Signal(8,          reset_less=True)
        dw_wzp_arr = [Signal(8, name=f"dw_wzp_c{c}", reset_less=True) for c in range(tn)] if has_spatial2d else []
        if has_spatial2d:
            self.comb += self.spatial2d.dw_wzp_vec.eq(
                Mux(self.flags.fields.per_channel, Cat(*dw_wzp_arr), Cat(*[ch0_wzp for _ in range(tn)]))
            )

        # Optional `256 x 8-bit` Programmable Activation LUT Memories (`POINTWISE` only).
        lut_wrs = []
        lut_rds = []
        if has_pointwise:
            for d in range(drain_lanes):
                l_mem = Memory(8, 256, name=f"lut_mem_b{d}")
                l_wr  = l_mem.get_port(write_capable=True)
                l_rd  = l_mem.get_port(async_read=True)
                self.specials += l_mem, l_wr, l_rd
                lut_wrs.append(l_wr)
                lut_rds.append(l_rd)

        # 2. Ping-Pong Activation Sub-Tile Buffers (`2` banks x `TM * TK` bytes at `dma_bus_width`).
        act_row_words    = tk // dma_bytes
        act_total_words  = (tm * tk) // dma_bytes
        act_chunks_pword = dw // simd_bits
        act_mem_depth    = max(2, act_total_words)
        act_addr_bits    = max(1, bits_for(act_mem_depth - 1))

        act_wr_ports = []
        act_rd_ports = []
        for buf in range(2):
            a_mem = Memory(dw, act_mem_depth, name=f"act_tile_mem_p{buf}")
            a_wr  = a_mem.get_port(write_capable=True)
            a_rd  = a_mem.get_port(async_read=True)
            self.specials += a_mem, a_wr, a_rd
            act_wr_ports.append(a_wr)
            act_rd_ports.append(a_rd)

        # 3. Ping-Pong Weight Sub-Tile Buffers (`2` banks x `TN * TK` bytes).
        w_total_words = (tn * tk) // dma_bytes
        num_wsteps    = k_steps * n_groups
        wstep_bits    = max(1, bits_for(num_wsteps - 1))

        if w_step_bits >= dw:
            beats_per_wstep = w_step_bits // dw
            wsteps_per_beat = 1
            w_bank_depth    = max(2, num_wsteps)
        else:
            beats_per_wstep = 1
            wsteps_per_beat = dw // w_step_bits
            w_bank_depth    = max(2, w_total_words)

        w_bank_addr_bits = max(1, bits_for(w_bank_depth - 1))
        w_wr_ports       = [[], []]
        w_rd_ports       = [[], []]
        for buf in range(2):
            for b in range(beats_per_wstep):
                w_mem = Memory(dw, w_bank_depth, name=f"w_tile_p{buf}_bank{b}")
                w_wr  = w_mem.get_port(write_capable=True)
                w_rd  = w_mem.get_port(async_read=True)
                self.specials += w_mem, w_wr, w_rd
                w_wr_ports[buf].append(w_wr)
                w_rd_ports[buf].append(w_rd)

        # PE / WeightUnpacker / Spatial2D <-> Accumulator Connections ------------------------------
        pe_out_m    = Signal(m_bits)
        pe_out_ng   = Signal(ng_bits)
        pe_out_init = Signal()
        pe_acc_val  = Signal()
        pe_acc_sums = self.unpack.acc_sums_o if has_lowbit else self.pe.sums_o
        if has_lowbit:
            self.comb += [
                self.unpack.ce.eq(1),
                self.unpack.valid_i.eq(self.pe.valid_i),
                self.unpack.w_is_4b.eq(w_is_4b),
                self.unpack.w_is_u4.eq(w_is_u4),
                self.unpack.grp_quant_en.eq(is_grp_quant),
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
                self.accum.acc_valid.eq(Mux(is_sp_reduce, self.spatial2d.acc_valid, pe_acc_val)),
                self.accum.acc_m.eq(Mux(is_sp_reduce, self.spatial2d.acc_m, pe_out_m)),
                self.accum.acc_ng.eq(Mux(is_sp_reduce, self.spatial2d.acc_ng, pe_out_ng)),
                self.accum.acc_init.eq(Mux(is_sp_reduce, self.spatial2d.acc_init, pe_out_init)),
            ]
            for l in range(ln):
                self.comb += [
                    self.accum.sums_i[l].eq(Mux(is_sp_reduce, self.spatial2d.acc_sums[l], pe_acc_sums[l])),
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

        # Control & Double-Buffer State Registers --------------------------------------------------
        done_reg       = Signal()
        dma_err_reg    = Signal()
        cfg_err_reg    = Signal()
        perf_cyc_reg   = Signal(32)
        perf_stall_reg = Signal(32)

        eff_m          = Signal(effm_bits)
        act_words_eff  = Signal(max(1, bits_for(act_total_words)))
        if has_spatial2d:
            self.comb += self.spatial2d.eff_m.eq(eff_m)

        # Ping-pong synchronization flags (`buf_ready[b] == 1` when buffer `b` holds a loaded sub-tile).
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

        # Loader path registers.
        ld_k_rem       = Signal(32)
        ld_kt_idx      = Signal(24)
        ld_act_off     = Signal(32)
        ld_w_off       = Signal(32)
        ld_buf         = Signal()

        # Compute path registers.
        cp_k_rem       = Signal(32)
        cp_buf         = Signal()
        first_ktile    = Signal()

        # Epilogue loader counters (`12 * TN` bytes = `3 * TN` 32-bit words).
        u32_per_beat    = dw // 32
        epi_read_bytes  = align_up(12 * tn, dma_bytes)
        epi_total_beats = epi_read_bytes // dma_bytes
        epi_fast_unpack = (u32_per_beat <= (3 * drain_lanes))
        epi_sub_idx     = Signal(max(1, bits_for(max(1, u32_per_beat - 1))))
        epi_ch_idx      = Signal(max(1, bits_for(tn)))
        epi_field_idx   = Signal(2)
        epi_beat_cnt    = Signal(max(1, bits_for(max(1, epi_total_beats - 1))))

        # Activation & Weight load counters.
        act_wr_cnt     = Signal(act_addr_bits)
        w_wr_idx       = Signal(w_bank_addr_bits)
        w_wr_bank      = Signal(max(1, bits_for(max(1, beats_per_wstep - 1))))

        # Compute loop counters (`ks` -> `m` -> `ng`).
        comp_ks        = Signal(ks_bits)
        comp_m         = Signal(m_bits)
        comp_ng        = Signal(ng_bits)

        # Drain loop & vector packer registers.
        chunks_per_dma = dma_bytes // drain_lanes
        out_m          = Signal(m_bits)
        out_n_vec      = Signal(nvec_bits)
        feed_done      = Signal()
        pack_chunk_idx = Signal(max(1, bits_for(max(1, chunks_per_dma - 1))))
        wr_word_bytes  = [Signal(8, name=f"wr_byte{b}", reset_less=True) for b in range(dma_bytes)]
        wr_word_valid  = Signal()
        wr_word_last   = Signal()

        # Epilogue Loader Unpack & Banked Write Wiring ---------------------------------------------
        epi_fast_we        = Signal()
        epi_fast_ch0_cases = {}

        if epi_fast_unpack:
            epi_beat_comb_cases = {}
            for b_idx in range(epi_total_beats):
                comb_stmts = []
                sync_stmts = []
                seen_ports = set()
                for j in range(u32_per_beat):
                    w_idx = b_idx * u32_per_beat + j
                    ch    = w_idx // 3
                    fld   = w_idx % 3
                    if ch >= tn:
                        continue
                    bank  = ch % drain_lanes
                    row   = ch // drain_lanes
                    assert (fld, bank) not in seen_ports
                    seen_ports.add((fld, bank))
                    w32 = main_rd_data.data[32 * j : 32 * (j + 1)]
                    if fld == 0:
                        comb_stmts += [
                            epi_bias_wrs[bank].adr.eq(row),
                            epi_bias_wrs[bank].dat_w.eq(w32),
                            epi_bias_wrs[bank].we.eq(epi_fast_we),
                        ]
                        if ch == 0:
                            sync_stmts.append(NextValue(ch0_bias, w32))
                        elif ch == 1 and has_pointwise:
                            sync_stmts.append(NextValue(ch1_bias, w32))
                    elif fld == 1:
                        comb_stmts += [
                            epi_mult_wrs[bank].adr.eq(row),
                            epi_mult_wrs[bank].dat_w.eq(w32),
                            epi_mult_wrs[bank].we.eq(epi_fast_we),
                        ]
                        if ch == 0:
                            sync_stmts.append(NextValue(ch0_mult, w32))
                        elif ch == 1 and has_pointwise:
                            sync_stmts.append(NextValue(ch1_mult, w32))
                    else:
                        comb_stmts += [
                            epi_shift_wrs[bank].adr.eq(row),
                            epi_shift_wrs[bank].dat_w.eq(w32[0:8]),
                            epi_shift_wrs[bank].we.eq(epi_fast_we),
                        ]
                        if has_wzp:
                            comb_stmts += [
                                epi_wzp_wrs[bank].adr.eq(row),
                                epi_wzp_wrs[bank].dat_w.eq(w32[8:16]),
                                epi_wzp_wrs[bank].we.eq(epi_fast_we),
                            ]
                        if ch == 0:
                            sync_stmts.append(NextValue(ch0_shift, w32[0:8]))
                            if has_wzp or has_spatial2d:
                                sync_stmts.append(NextValue(ch0_wzp, w32[8:16]))
                        elif ch == 1 and has_pointwise:
                            sync_stmts.append(NextValue(ch1_shift, w32[0:8]))
                        if has_spatial2d:
                            sync_stmts.append(NextValue(dw_wzp_arr[ch], w32[8:16]))
                if comb_stmts:
                    epi_beat_comb_cases[b_idx] = comb_stmts
                if sync_stmts:
                    epi_fast_ch0_cases[b_idx] = sync_stmts
            self.comb += Case(epi_beat_cnt, epi_beat_comb_cases)
        else:
            epi_u32_word = Signal(32)
            epi_u32_cases = {
                idx: epi_u32_word.eq(main_rd_data.data[32 * idx : 32 * (idx + 1)])
                for idx in range(u32_per_beat)
            }
            epi_u32_cases["default"] = epi_u32_word.eq(0)
            self.comb += Case(epi_sub_idx, epi_u32_cases)

            epi_wr_lane = Signal(epi_lane_bits)
            epi_wr_row  = Signal(epi_addr_bits)
            epi_ch_cases = {
                ch: [
                    epi_wr_lane.eq(ch % drain_lanes),
                    epi_wr_row.eq(ch // drain_lanes),
                ]
                for ch in range(tn)
            }
            epi_ch_cases["default"] = [epi_wr_lane.eq(0), epi_wr_row.eq(0)]
            self.comb += Case(epi_ch_idx, epi_ch_cases)

            epi_wr_bias_en  = Signal()
            epi_wr_mult_en  = Signal()
            epi_wr_shift_en = Signal()

            for d in range(drain_lanes):
                lane_hit = Signal()
                self.comb += [
                    lane_hit.eq(epi_wr_lane == d),
                    epi_bias_wrs[d].adr.eq(epi_wr_row),
                    epi_bias_wrs[d].dat_w.eq(epi_u32_word),
                    epi_bias_wrs[d].we.eq(epi_wr_bias_en & lane_hit),
                    epi_mult_wrs[d].adr.eq(epi_wr_row),
                    epi_mult_wrs[d].dat_w.eq(epi_u32_word),
                    epi_mult_wrs[d].we.eq(epi_wr_mult_en & lane_hit),
                    epi_shift_wrs[d].adr.eq(epi_wr_row),
                    epi_shift_wrs[d].dat_w.eq(epi_u32_word[0:8]),
                    epi_shift_wrs[d].we.eq(epi_wr_shift_en & lane_hit),
                ]
                if has_wzp:
                    self.comb += [
                        epi_wzp_wrs[d].adr.eq(epi_wr_row),
                        epi_wzp_wrs[d].dat_w.eq(epi_u32_word[8:16]),
                        epi_wzp_wrs[d].we.eq(epi_wr_shift_en & lane_hit),
                    ]

        # Ping-Pong Activation Read/Write Muxing ---------------------------------------------------
        total_act_chunks = tm * k_steps
        act_chunk_idx    = Signal(max(1, bits_for(total_act_chunks - 1)))
        gemm_act_rd_adr  = Signal(act_addr_bits)
        act_rd_adr_0     = Signal(act_addr_bits)
        act_rd_adr_1     = Signal(act_addr_bits)
        act_sub_sel      = Signal(max(1, bits_for(max(1, act_chunks_pword - 1))))
        self.comb += act_chunk_idx.eq(comp_m * k_steps + comp_ks)

        act_idx_cases = {
            c_idx: [
                gemm_act_rd_adr.eq(c_idx // act_chunks_pword),
                act_sub_sel.eq(c_idx % act_chunks_pword),
            ]
            for c_idx in range(total_act_chunks)
        }
        act_idx_cases["default"] = [gemm_act_rd_adr.eq(0), act_sub_sel.eq(0)]
        self.comb += Case(act_chunk_idx, act_idx_cases)

        act_rd_word = Signal(dw)
        self.comb += [
            act_rd_ports[0].adr.eq(act_rd_adr_0),
            act_rd_ports[1].adr.eq(act_rd_adr_1),
            act_rd_word.eq(Mux(cp_buf, act_rd_ports[1].dat_r, act_rd_ports[0].dat_r)),
        ]

        # Stage-0 Pre-PE / Pre-Unpacker Registers (isolating LUTRAM reads from DSP inputs).
        pe_s0_valid  = Signal()
        pe_s0_m      = Signal(m_bits, reset_less=True)
        pe_s0_ng     = Signal(ng_bits, reset_less=True)
        pe_s0_init   = Signal(reset_less=True)
        pe_s0_act    = Signal(simd_bits, reset_less=True)
        pe_s0_act_hi = Signal(simd_bits, reset_less=True)
        pe_s0_w_vec  = Signal(w_step_bits, reset_less=True)

        act_slice_c = Signal(simd_bits)
        act_slice_cases = {
            sub: act_slice_c.eq(act_rd_word[sub * simd_bits : (sub + 1) * simd_bits])
            for sub in range(act_chunks_pword)
        }
        act_slice_cases["default"] = act_slice_c.eq(0)
        self.comb += [
            Case(act_sub_sel, act_slice_cases),
            self.pe.act_vec.eq(pe_s0_act),
        ]

        act_hi_c   = Signal(simd_bits)
        act_hi_vec = Signal(simd_bits)
        if has_lowbit and double_k_4b:
            act_hi_cases = {
                sub: act_hi_c.eq(
                    act_rd_word[
                        ((sub | 1) % act_chunks_pword) * simd_bits :
                        (((sub | 1) % act_chunks_pword) + 1) * simd_bits
                    ]
                )
                for sub in range(act_chunks_pword)
            }
            act_hi_cases["default"] = act_hi_c.eq(0)
            self.comb += [
                Case(act_sub_sel, act_hi_cases),
                act_hi_vec.eq(pe_s0_act_hi),
                self.unpack.act_hi_vec.eq(pe_s0_act_hi),
            ]
        elif has_lowbit:
            self.comb += [
                act_hi_c.eq(0),
                act_hi_vec.eq(0),
                self.unpack.act_hi_vec.eq(0),
            ]
        else:
            self.comb += [
                act_hi_c.eq(0),
                act_hi_vec.eq(0),
            ]

        # Input byte MSB flip (`^ 0x80`) when `UINT8` is loaded into `act_tile_mem_p{0,1}`.
        msb_flip_mask = Constant(int.from_bytes(b"\x80" * dma_bytes, "little"), dw)
        act_wr_en     = Signal()
        act_wr_p0_u8  = Signal()
        act_wr_p1_u8  = Signal()
        raw_act_dat0  = Signal(dw)
        raw_act_dat1  = Signal(dw)
        bmm_act_dat0  = Signal(dw)
        bmm_act_dat1  = Signal(dw)
        eff_act_adr   = Signal(act_addr_bits)
        eff_act_dat0  = Signal(dw)
        eff_act_dat1  = Signal(dw)
        eff_act_we    = Signal()
        self.comb += [
            act_wr_p0_u8.eq(in_is_u8),
            act_wr_p1_u8.eq(Mux(is_add_op | is_mul_op, w_is_u8, in_is_u8)),
            raw_act_dat0.eq(Mux(act_wr_p0_u8, main_rd_data.data ^ msb_flip_mask, main_rd_data.data)),
            raw_act_dat1.eq(Mux(act_wr_p1_u8, main_rd_data.data ^ msb_flip_mask, main_rd_data.data)),
        ]
        if has_transformer:
            bmm_mask_k   = Signal()
            bmm_zpa_s8_b = Signal(8)
            act_col_base = Signal(max(1, bits_for(tk)))
            self.comb += [
                bmm_mask_k.eq(is_bmm_op & (self.spatial_cfg.storage != 0)),
                bmm_zpa_s8_b.eq(Mux(in_is_u8, self.pad_zp_cfg.storage[0:8] ^ 0x80, self.pad_zp_cfg.storage[0:8])),
            ]
            if act_row_words == 1:
                self.comb += act_col_base.eq(0)
            else:
                col_base_cases = {
                    cnt_i: act_col_base.eq((cnt_i % act_row_words) * dma_bytes)
                    for cnt_i in range(act_total_words)
                }
                col_base_cases["default"] = act_col_base.eq(0)
                self.comb += Case(act_wr_cnt, col_base_cases)

            bmm_d0_bytes = []
            bmm_d1_bytes = []
            for j in range(dma_bytes):
                col_j = Signal(32, name=f"bmm_act_col_j{j}")
                b0_j  = Signal(8,  name=f"bmm_act_d0_b{j}")
                b1_j  = Signal(8,  name=f"bmm_act_d1_b{j}")
                self.comb += [
                    col_j.eq(ld_act_off + act_col_base + j),
                    b0_j.eq(Mux(bmm_mask_k & (col_j >= self.spatial_cfg.storage), bmm_zpa_s8_b, raw_act_dat0[8 * j : 8 * (j + 1)])),
                    b1_j.eq(Mux(bmm_mask_k & (col_j >= self.spatial_cfg.storage), bmm_zpa_s8_b, raw_act_dat1[8 * j : 8 * (j + 1)])),
                ]
                bmm_d0_bytes.append(b0_j)
                bmm_d1_bytes.append(b1_j)
            self.comb += [
                bmm_act_dat0.eq(Cat(*bmm_d0_bytes)),
                bmm_act_dat1.eq(Cat(*bmm_d1_bytes)),
            ]
        else:
            self.comb += [
                bmm_act_dat0.eq(raw_act_dat0),
                bmm_act_dat1.eq(raw_act_dat1),
            ]

        if has_spatial2d:
            self.comb += [
                eff_act_adr.eq(Mux(is_gemm_im2col, self.spatial2d.act_wr_adr, act_wr_cnt)),
                eff_act_dat0.eq(Mux(is_gemm_im2col, self.spatial2d.act_wr_dat, bmm_act_dat0)),
                eff_act_dat1.eq(Mux(is_gemm_im2col, self.spatial2d.act_wr_dat, bmm_act_dat1)),
                eff_act_we.eq(act_wr_en | self.spatial2d.act_wr_en),
            ]
        else:
            self.comb += [
                eff_act_adr.eq(act_wr_cnt),
                eff_act_dat0.eq(bmm_act_dat0),
                eff_act_dat1.eq(bmm_act_dat1),
                eff_act_we.eq(act_wr_en),
            ]
        self.comb += [
            act_wr_ports[0].adr.eq(eff_act_adr),
            act_wr_ports[0].dat_w.eq(eff_act_dat0),
            act_wr_ports[0].we.eq(eff_act_we & (ld_buf == 0)),
            act_wr_ports[1].adr.eq(eff_act_adr),
            act_wr_ports[1].dat_w.eq(eff_act_dat1),
            act_wr_ports[1].we.eq(eff_act_we & (ld_buf == 1)),
        ]

        # Ping-Pong Weight Read/Write Muxing -------------------------------------------------------
        w_step_idx  = Signal(wstep_bits)
        eff_comp_ks = Signal(ks_bits)
        if has_lowbit and double_k_4b:
            self.comb += eff_comp_ks.eq(Mux(w_is_4b, comp_ks >> 1, comp_ks))
        else:
            self.comb += eff_comp_ks.eq(comp_ks)
        self.comb += w_step_idx.eq(eff_comp_ks * n_groups + comp_ng)

        w_step_vec = Signal(w_step_bits)
        if w_step_bits >= dw:
            w_rd_words = []
            for b in range(beats_per_wstep):
                w_word_b = Signal(dw)
                self.comb += [
                    w_rd_ports[0][b].adr.eq(w_step_idx),
                    w_rd_ports[1][b].adr.eq(w_step_idx),
                    w_word_b.eq(Mux(cp_buf, w_rd_ports[1][b].dat_r, w_rd_ports[0][b].dat_r)),
                ]
                w_rd_words.append(w_word_b)
            self.comb += w_step_vec.eq(Cat(*w_rd_words))
        else:
            w_rd_adr  = Signal(w_bank_addr_bits)
            w_sub_sel = Signal(max(1, bits_for(wsteps_per_beat - 1)))
            w_idx_cases = {
                ws: [
                    w_rd_adr.eq(ws // wsteps_per_beat),
                    w_sub_sel.eq(ws % wsteps_per_beat),
                ]
                for ws in range(num_wsteps)
            }
            w_idx_cases["default"] = [w_rd_adr.eq(0), w_sub_sel.eq(0)]
            self.comb += Case(w_step_idx, w_idx_cases)

            w_word_0 = Signal(dw)
            self.comb += [
                w_rd_ports[0][0].adr.eq(w_rd_adr),
                w_rd_ports[1][0].adr.eq(w_rd_adr),
                w_word_0.eq(Mux(cp_buf, w_rd_ports[1][0].dat_r, w_rd_ports[0][0].dat_r)),
            ]
            w_sub_cases = {
                sub: w_step_vec.eq(w_word_0[sub * w_step_bits : (sub + 1) * w_step_bits])
                for sub in range(wsteps_per_beat)
            }
            w_sub_cases["default"] = w_step_vec.eq(0)
            self.comb += Case(w_sub_sel, w_sub_cases)

        if has_lowbit:
            self.comb += self.unpack.w_raw_vec.eq(pe_s0_w_vec)
            for l in range(ln):
                self.comb += self.pe.w_lanes[l].eq(self.unpack.w_lanes_o[l])
        else:
            for l in range(ln):
                self.comb += self.pe.w_lanes[l].eq(pe_s0_w_vec[l * simd_bits : (l + 1) * simd_bits])

        w_wr_en    = Signal()
        w_wr_data  = Signal(dw)
        eff_w_idx  = Signal(w_bank_addr_bits)
        eff_w_bank = Signal(max(1, bits_for(max(1, beats_per_wstep - 1))))
        eff_w_dat  = Signal(dw)
        eff_w_we   = Signal()
        self.comb += w_wr_data.eq(Mux(w_is_u8, main_rd_data.data ^ msb_flip_mask, main_rd_data.data))
        if has_transformer:
            self.comb += [
                eff_w_idx.eq(Mux(is_bmm_op, self.transpose.w_wr_idx, w_wr_idx)),
                eff_w_bank.eq(Mux(is_bmm_op, self.transpose.w_wr_bank, w_wr_bank)),
                eff_w_dat.eq(Mux(is_bmm_op, self.transpose.w_wr_data, w_wr_data)),
                eff_w_we.eq(w_wr_en | self.transpose.w_wr_en),
            ]
        else:
            self.comb += [
                eff_w_idx.eq(w_wr_idx),
                eff_w_bank.eq(w_wr_bank),
                eff_w_dat.eq(w_wr_data),
                eff_w_we.eq(w_wr_en),
            ]
        for buf in range(2):
            for b in range(beats_per_wstep):
                self.comb += [
                    w_wr_ports[buf][b].adr.eq(eff_w_idx),
                    w_wr_ports[buf][b].dat_w.eq(eff_w_dat),
                    w_wr_ports[buf][b].we.eq(eff_w_we & (ld_buf == buf) & (eff_w_bank == b)),
                ]

        # Row-Sum & Column-Sum Zero-Point Accumulators (`POINTWISE` / `TRANSFORMER` / `LOWBIT`) ----
        has_row_sum = has_pointwise or has_transformer or has_lowbit
        if has_row_sum:
            act_step_sum_c = Signal((16, True))
            act_step_sum_r = Signal((16, True), reset_less=True)
            step_terms     = []
            for s in range(sk):
                elem_s8 = Signal((8, True), name=f"rsum_e{s}")
                self.comb += elem_s8.eq(self.pe.act_vec[8 * s : 8 * (s + 1)])
                step_terms.append(elem_s8)
            while len(step_terms) > 1:
                nxt = []
                for i in range(0, len(step_terms), 2):
                    if i + 1 < len(step_terms):
                        ow = max(len(step_terms[i]), len(step_terms[i + 1])) + 1
                        ps = Signal((ow, True))
                        self.comb += ps.eq(step_terms[i] + step_terms[i + 1])
                        nxt.append(ps)
                    else:
                        nxt.append(step_terms[i])
                step_terms = nxt

            lo_sum16 = Signal((16, True))
            self.comb += lo_sum16.eq(step_terms[0])

            if has_lowbit and double_k_4b:
                hi_terms = []
                for s in range(sk):
                    he_s8 = Signal((8, True), name=f"rsum_hi_e{s}")
                    self.comb += he_s8.eq(act_hi_vec[8 * s : 8 * (s + 1)])
                    hi_terms.append(he_s8)
                while len(hi_terms) > 1:
                    nxt = []
                    for i in range(0, len(hi_terms), 2):
                        if i + 1 < len(hi_terms):
                            ow = max(len(hi_terms[i]), len(hi_terms[i + 1])) + 1
                            ps = Signal((ow, True))
                            self.comb += ps.eq(hi_terms[i] + hi_terms[i + 1])
                            nxt.append(ps)
                        else:
                            nxt.append(hi_terms[i])
                    hi_terms = nxt
                hi_sum16 = Signal((16, True))
                self.comb += [
                    hi_sum16.eq(hi_terms[0]),
                    act_step_sum_c.eq(
                        lo_sum16 + Mux(w_is_4b, hi_sum16, Constant(0, (16, True)))
                    ),
                ]
            else:
                self.comb += act_step_sum_c.eq(lo_sum16)

            rsum_mem    = Memory(32, max(2, tm), name="row_sum_mem")
            rsum_rmw_rd = rsum_mem.get_port(async_read=True)
            rsum_drn_rd = rsum_mem.get_port(async_read=True)
            rsum_wr_prt = rsum_mem.get_port(write_capable=True)
            self.specials += rsum_mem, rsum_rmw_rd, rsum_drn_rd, rsum_wr_prt

            cur_row_sum = Signal((32, True))
            self.comb += [
                rsum_drn_rd.adr.eq(out_m),
                cur_row_sum.eq(rsum_drn_rd.dat_r),
            ]

        if has_transformer:
            csum_rmw_rds  = []
            csum_drn_vals = []
            csum_wr_prts  = []
            csum_ng_shift = log2_int(sub_vecs)
            for l in range(ln):
                cmem = Memory(32, max(2, n_groups), name=f"col_sum_lane{l}")
                crd0 = cmem.get_port(async_read=True)
                crd1 = cmem.get_port(async_read=True)
                cwr  = cmem.get_port(write_capable=True)
                self.specials += cmem, crd0, crd1, cwr
                csum_rmw_rds.append(crd0)
                csum_wr_prts.append(cwr)
                cval = Signal((32, True), name=f"csum_drn_l{l}")
                self.comb += [
                    crd1.adr.eq(out_n_vec >> csum_ng_shift),
                    cval.eq(crd1.dat_r),
                ]
                csum_drn_vals.append(cval)

            w_lane_step_c    = [Signal((16, True), name=f"csum_c_l{l}") for l in range(ln)]
            w_lane_step_sums = [Signal((16, True), name=f"csum_step_l{l}", reset_less=True) for l in range(ln)]
            for l in range(ln):
                w_terms = []
                for s in range(sk):
                    we_s8 = Signal((8, True), name=f"csum_l{l}_e{s}")
                    self.comb += we_s8.eq(self.pe.w_lanes[l][8 * s : 8 * (s + 1)])
                    w_terms.append(we_s8)
                while len(w_terms) > 1:
                    nxt = []
                    for i in range(0, len(w_terms), 2):
                        if i + 1 < len(w_terms):
                            ow = max(len(w_terms[i]), len(w_terms[i + 1])) + 1
                            ps = Signal((ow, True))
                            self.comb += ps.eq(w_terms[i] + w_terms[i + 1])
                            nxt.append(ps)
                        else:
                            nxt.append(w_terms[i])
                    w_terms = nxt
                self.comb += w_lane_step_c[l].eq(w_terms[0])

            bmm_zpa_raw = Signal(8)
            bmm_zpb_raw = Signal(8)
            bmm_zpa_s8  = Signal((8, True))
            bmm_zpb_s8  = Signal((8, True))
            bmm_zpa_s9  = Signal((9, True))
            bmm_zpb_s9  = Signal((9, True))
            self.comb += [
                bmm_zpa_raw.eq(Mux(in_is_u8, self.pad_zp_cfg.storage[0:8] ^ 0x80, self.pad_zp_cfg.storage[0:8])),
                bmm_zpb_raw.eq(Mux(w_is_u8,  self.pad_zp_cfg.storage[8:16] ^ 0x80, self.pad_zp_cfg.storage[8:16])),
                bmm_zpa_s8.eq(bmm_zpa_raw),
                bmm_zpb_s8.eq(bmm_zpb_raw),
                bmm_zpa_s9.eq(Cat(bmm_zpa_s8, bmm_zpa_s8[7])),
                bmm_zpb_s9.eq(Cat(bmm_zpb_s8, bmm_zpb_s8[7])),
            ]

        # Optional `POINTWISE` Tier-1 / Tier-2 Datapath Signals ------------------------------------
        if has_pointwise:

            # 2. LUT loader & readout wires.
            lut_total_beats = 256 // dma_bytes
            lut_beat_cnt    = Signal(max(1, bits_for(max(1, lut_total_beats - 1))))
            lut_byte_sub    = Signal(max(1, bits_for(max(1, dma_bytes - 1))))
            lut_wr_en       = Signal()
            lut_wr_byte     = Signal(8)
            lut_wr_adr      = Signal(8)
            lut_valid_reg   = Signal()
            lut_byte_cases  = {
                b_i: lut_wr_byte.eq(main_rd_data.data[8 * b_i : 8 * (b_i + 1)])
                for b_i in range(dma_bytes)
            }
            lut_byte_cases["default"] = lut_wr_byte.eq(0)
            self.comb += [
                Case(lut_byte_sub, lut_byte_cases),
                lut_wr_adr.eq(lut_beat_cnt * dma_bytes + lut_byte_sub),
            ]
            for d in range(drain_lanes):
                self.comb += [
                    lut_wrs[d].adr.eq(lut_wr_adr),
                    lut_wrs[d].dat_w.eq(lut_wr_byte),
                    lut_wrs[d].we.eq(lut_wr_en),
                ]

            # 3. Pointwise (`ELEMWISE_ADD` / `ELEMWISE_MUL`) and `LUT_ACT` state.
            pw_chunk_ready  = Signal()
            set_pw_chunk    = Signal()
            clr_pw_chunk    = Signal()
            stream_rd_ready = Signal()
            set_stream_rd   = Signal()
            ld_pw_row       = Signal(16)
            ld_pw_col_off   = Signal(32)
            ld_pw_in1_base  = Signal(32, reset_less=True)
            ld_pw_in2_base  = Signal(32, reset_less=True)
            ld_pw_out_base  = Signal(32, reset_less=True)
            ld_pw_words     = Signal(max(1, bits_for(act_total_words)))
            cp_pw_out_addr  = Signal(32)
            cp_pw_words     = Signal(max(1, bits_for(act_total_words)))
            cp_pw_vecs      = Signal(max(1, bits_for(act_total_words * chunks_per_dma)))
            cp_pw_final     = Signal()
            pw_vec_idx      = Signal(max(1, bits_for(max(1, act_total_words * chunks_per_dma - 1))))
            pw_word_idx     = Signal(act_addr_bits)
            pw_sub_idx      = Signal(max(1, bits_for(max(1, chunks_per_dma - 1))))
            pw_phase        = Signal()
            pw_feed_done    = Signal()

            pw_vec_cases = {
                v_i: [
                    pw_word_idx.eq(v_i // chunks_per_dma),
                    pw_sub_idx.eq(v_i % chunks_per_dma),
                ]
                for v_i in range(act_total_words * chunks_per_dma)
            }
            pw_vec_cases["default"] = [pw_word_idx.eq(0), pw_sub_idx.eq(0)]
            self.comb += Case(pw_vec_idx, pw_vec_cases)

            pw_src1_sub = Signal(drain_lanes * 8)
            pw_src2_sub = Signal(drain_lanes * 8)
            pw_sub_cases = {
                s_i: [
                    pw_src1_sub.eq(act_rd_ports[0].dat_r[s_i * drain_lanes * 8 : (s_i + 1) * drain_lanes * 8]),
                    pw_src2_sub.eq(act_rd_ports[1].dat_r[s_i * drain_lanes * 8 : (s_i + 1) * drain_lanes * 8]),
                ]
                for s_i in range(chunks_per_dma)
            }
            pw_sub_cases["default"] = [pw_src1_sub.eq(0), pw_src2_sub.eq(0)]
            self.comb += Case(pw_sub_idx, pw_sub_cases)

            zp1_raw = Signal(8)
            zp2_raw = Signal(8)
            zp1_s8  = Signal((8, True))
            zp2_s8  = Signal((8, True))
            zp1_s9  = Signal((9, True))
            zp2_s9  = Signal((9, True))
            self.comb += [
                zp1_raw.eq(Mux(in_is_u8, self.pad_zp_cfg.storage[0:8] ^ 0x80, self.pad_zp_cfg.storage[0:8])),
                zp2_raw.eq(Mux(w_is_u8,  self.pad_zp_cfg.storage[8:16] ^ 0x80, self.pad_zp_cfg.storage[8:16])),
                zp1_s8.eq(zp1_raw),
                zp2_s8.eq(zp2_raw),
                zp1_s9.eq(Cat(zp1_s8, zp1_s8[7])),
                zp2_s9.eq(Cat(zp2_s8, zp2_s8[7])),
            ]

            # Streaming `LUT_ACT` registers.
            stream_word_reg   = Signal(dw, reset_less=True)
            stream_word_valid = Signal()
            stream_word_last  = Signal()
            stream_sub_idx    = Signal(max(1, bits_for(max(1, chunks_per_dma - 1))))
            stream_rem_beats  = Signal(32)
            lut_stream_slice  = Signal(drain_lanes * 8)
            lut_sub_cases     = {
                s_i: lut_stream_slice.eq(stream_word_reg[s_i * drain_lanes * 8 : (s_i + 1) * drain_lanes * 8])
                for s_i in range(chunks_per_dma)
            }
            lut_sub_cases["default"] = lut_stream_slice.eq(0)
            self.comb += Case(stream_sub_idx, lut_sub_cases)

        # Multi-Lane Parallel Epilogue Input & Output Drain Wiring ---------------------------------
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
        ]
        if has_spatial2d:
            self.comb += [
                self.accum.vec_rd_m.eq(Mux(is_sp_reduce & ~in_gemm_drain, self.spatial2d.acc_m, out_m)),
                self.accum.vec_rd_ng.eq(Mux(is_sp_reduce & ~in_gemm_drain, self.spatial2d.acc_ng, drain_ng)),
            ]
        else:
            self.comb += [
                self.accum.vec_rd_m.eq(out_m),
                self.accum.vec_rd_ng.eq(drain_ng),
            ]

        if has_pointwise:
            self.comb += [
                act_rd_adr_0.eq(Mux(is_add_op | is_mul_op, pw_word_idx, gemm_act_rd_adr)),
                act_rd_adr_1.eq(Mux(is_add_op | is_mul_op, pw_word_idx, gemm_act_rd_adr)),
            ]
        else:
            self.comb += [
                act_rd_adr_0.eq(gemm_act_rd_adr),
                act_rd_adr_1.eq(gemm_act_rd_adr),
            ]

        dr0_valid = Signal()
        dr0_last  = Signal(reset_less=True)
        dr0_ce    = Signal()
        dr0_acc   = [Signal((32, True), name=f"dr0_acc_d{d}",   reset_less=True) for d in range(drain_lanes)]
        dr0_corr  = [Signal((32, True), name=f"dr0_corr_d{d}",  reset_less=True) for d in range(drain_lanes)]
        dr0_bias  = [Signal((32, True), name=f"dr0_bias_d{d}",  reset_less=True) for d in range(drain_lanes)]
        dr0_mult  = [Signal((32, True), name=f"dr0_mult_d{d}",  reset_less=True) for d in range(drain_lanes)]
        dr0_shift = [Signal(8,          name=f"dr0_shift_d{d}", reset_less=True) for d in range(drain_lanes)]
        dr0_corr_c = [Signal((32, True), name=f"dr0_corrc_d{d}") for d in range(drain_lanes)]
        dr0_acc_c  = [Signal((32, True), name=f"dr0_accc_d{d}")  for d in range(drain_lanes)]
        dr0_bias_c = [Signal((32, True), name=f"dr0_biasc_d{d}") for d in range(drain_lanes)]
        dr0_mult_c = [Signal((32, True), name=f"dr0_multc_d{d}") for d in range(drain_lanes)]
        dr0_sh_c   = [Signal(8,          name=f"dr0_shc_d{d}")   for d in range(drain_lanes)]

        post_epi_bytes = [Signal(8, name=f"post_epi_b{d}") for d in range(drain_lanes)]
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

            epi_bias_d  = Signal((32, True), name=f"epi_bias_d{d}")
            epi_mult_d  = Signal((32, True), name=f"epi_mult_d{d}")
            epi_shift_d = Signal(8,          name=f"epi_shift_d{d}")
            self.comb += [
                epi_bias_rds[d].adr.eq(out_n_vec[:epi_addr_bits]),
                epi_mult_rds[d].adr.eq(out_n_vec[:epi_addr_bits]),
                epi_shift_rds[d].adr.eq(out_n_vec[:epi_addr_bits]),
                epi_bias_d.eq(
                    Mux(pool_bypass_e, -zp_i16, Mux(self.flags.fields.per_channel, epi_bias_rds[d].dat_r, ch0_bias))
                ),
                epi_mult_d.eq(
                    Mux(pool_bypass_e, Constant(1, (32, True)), Mux(self.flags.fields.per_channel, epi_mult_rds[d].dat_r, ch0_mult))
                ),
                epi_shift_d.eq(
                    Mux(pool_bypass_e, Constant(0, 8), Mux(self.flags.fields.per_channel, epi_shift_rds[d].dat_r, ch0_shift))
                ),
            ]

            acc_pool_d = Signal((32, True), name=f"acc_pool_d{d}")
            gemm_acc_d = Signal((32, True), name=f"gemm_acc_d{d}")
            self.comb += [
                acc_pool_d.eq(Mux(pool_bypass_e & out_is_u8, acc_sel_d - 128, acc_sel_d)),
                gemm_acc_d.eq(Mux(is_bmm_op | (is_gemm & self.flags.fields.asym_w_zp & ~is_grp_quant), acc_sel_d, acc_pool_d)),
            ]

            if has_transformer:
                cur_csum_d = Signal((32, True), name=f"cur_csum_d{d}")
                if sub_vecs == 1:
                    self.comb += cur_csum_d.eq(csum_drn_vals[d])
                else:
                    csum_cases = {
                        sv: cur_csum_d.eq(csum_drn_vals[sv * drain_lanes + d])
                        for sv in range(sub_vecs)
                    }
                    csum_cases["default"] = cur_csum_d.eq(0)
                    self.comb += Case(drain_sub, csum_cases)
                bmm_zpb_c  = Signal((32, True), name=f"bmm_zpb_corr_d{d}")
                bmm_zpa_c  = Signal((32, True), name=f"bmm_zpa_corr_d{d}")
                bmm_corr_d = Signal((32, True), name=f"bmm_corr_d{d}")
                self.comb += [
                    bmm_zpb_c.eq(bmm_zpb_s9 * cur_row_sum),
                    bmm_zpa_c.eq(bmm_zpa_s9 * cur_csum_d),
                    bmm_corr_d.eq(bmm_zpb_c + bmm_zpa_c),
                ]

            dr0_diff_d = Signal((32, True), name=f"dr0_diff_d{d}")
            self.comb += dr0_diff_d.eq(dr0_acc[d] - dr0_corr[d])

            if has_pointwise:
                epi_wzp_d   = Signal((8, True),  name=f"epi_wzp_d{d}")
                wzp_s9      = Signal((9, True),  name=f"wzp_s9_d{d}")
                wzp_corr_d  = Signal((32, True), name=f"wzp_corr_d{d}")
                gemm_corr_d = Signal((32, True), name=f"gemm_corr_d{d}")

                pw_s1_s8    = Signal((8, True),  name=f"pw_s1_d{d}")
                pw_s2_s8    = Signal((8, True),  name=f"pw_s2_d{d}")
                pw_s1_s9    = Signal((9, True),  name=f"pw_s1_s9_d{d}")
                pw_s2_s9    = Signal((9, True),  name=f"pw_s2_s9_d{d}")
                pw_d1_s9    = Signal((9, True),  name=f"pw_d1_s9_d{d}")
                pw_d2_s9    = Signal((9, True),  name=f"pw_d2_s9_d{d}")
                pw_prod_s18 = Signal((18, True), name=f"pw_prod_s18_d{d}")
                pw_prod_s32 = Signal((32, True), name=f"pw_prod_s32_d{d}")
                pw_add_in   = Signal((32, True), name=f"pw_add_in_d{d}")

                pre_lut_b   = Signal(8, name=f"pre_lut_b{d}")
                lut_act_in  = Signal(8, name=f"lut_act_in_d{d}")

                self.comb += [
                    epi_wzp_rds[d].adr.eq(out_n_vec[:epi_addr_bits]),
                    epi_wzp_d.eq(Mux(self.flags.fields.per_channel, epi_wzp_rds[d].dat_r, ch0_wzp)),
                    wzp_s9.eq(Cat(epi_wzp_d, epi_wzp_d[7])),
                    wzp_corr_d.eq(wzp_s9 * cur_row_sum),
                    gemm_corr_d.eq(
                        Mux(
                            is_bmm_op,
                            bmm_corr_d if has_transformer else Constant(0, (32, True)),
                            Mux(
                                is_gemm & self.flags.fields.asym_w_zp & ~is_grp_quant,
                                wzp_corr_d,
                                Constant(0, (32, True)),
                            ),
                        )
                    ),

                    pw_s1_s8.eq(pw_src1_sub[8 * d : 8 * (d + 1)]),
                    pw_s2_s8.eq(pw_src2_sub[8 * d : 8 * (d + 1)]),
                    pw_s1_s9.eq(Cat(pw_s1_s8, pw_s1_s8[7])),
                    pw_s2_s9.eq(Cat(pw_s2_s8, pw_s2_s8[7])),
                    pw_d1_s9.eq(pw_s1_s9 - zp1_s9),
                    pw_d2_s9.eq(pw_s2_s9 - zp2_s9),
                    pw_prod_s18.eq(pw_d1_s9 * pw_d2_s9),
                    pw_prod_s32.eq(Cat(pw_prod_s18, Replicate(pw_prod_s18[17], 14))),
                    pw_add_in.eq(
                        Mux(
                            pw_phase,
                            Cat(pw_s2_s8, Replicate(pw_s2_s8[7], 24)),
                            Cat(pw_s1_s8, Replicate(pw_s1_s8[7], 24)),
                        )
                    ),

                    If(is_add_op,
                        dr0_acc_c[d].eq(pw_add_in),
                        dr0_corr_c[d].eq(0),
                        dr0_bias_c[d].eq(Mux(pw_phase, ch1_bias, ch0_bias)),
                        dr0_mult_c[d].eq(Mux(pw_phase, ch1_mult, ch0_mult)),
                        dr0_sh_c[d].eq(Mux(pw_phase, ch1_shift, ch0_shift)),
                    ).Elif(is_mul_op,
                        dr0_acc_c[d].eq(pw_prod_s32),
                        dr0_corr_c[d].eq(0),
                        dr0_bias_c[d].eq(ch0_bias),
                        dr0_mult_c[d].eq(ch0_mult),
                        dr0_sh_c[d].eq(ch0_shift),
                    ).Else(
                        dr0_acc_c[d].eq(gemm_acc_d),
                        dr0_corr_c[d].eq(gemm_corr_d),
                        dr0_bias_c[d].eq(epi_bias_d),
                        dr0_mult_c[d].eq(epi_mult_d),
                        dr0_sh_c[d].eq(epi_shift_d),
                    ),

                    self.epilogues[d].sink.acc_i32.eq(dr0_diff_d),
                    self.epilogues[d].sink.bias_i32.eq(dr0_bias[d]),
                    self.epilogues[d].sink.mult_i32.eq(dr0_mult[d]),
                    self.epilogues[d].sink.rshift_u8.eq(dr0_shift[d]),

                    pre_lut_b.eq(Mux(out_is_u8, self.epilogues[d].source.q_i8 ^ 0x80, self.epilogues[d].source.q_i8)),
                    lut_act_in.eq(lut_stream_slice[8 * d : 8 * (d + 1)]),
                    lut_rds[d].adr.eq(Mux(is_lut_op, lut_act_in, pre_lut_b)),
                    post_epi_bytes[d].eq(Mux(self.flags.fields.fused_lut, lut_rds[d].dat_r, pre_lut_b)),
                ]
            else:
                self.comb += [
                    dr0_acc_c[d].eq(gemm_acc_d),
                    dr0_bias_c[d].eq(epi_bias_d),
                    dr0_mult_c[d].eq(epi_mult_d),
                    dr0_sh_c[d].eq(epi_shift_d),
                ]
                if has_lowbit:
                    epi_wzp_d  = Signal((8, True),  name=f"epi_wzp_d{d}")
                    wzp_s9     = Signal((9, True),  name=f"wzp_s9_d{d}")
                    wzp_corr_d = Signal((32, True), name=f"wzp_corr_d{d}")
                    self.comb += [
                        epi_wzp_rds[d].adr.eq(out_n_vec[:epi_addr_bits]),
                        epi_wzp_d.eq(Mux(self.flags.fields.per_channel, epi_wzp_rds[d].dat_r, ch0_wzp)),
                        wzp_s9.eq(Cat(epi_wzp_d, epi_wzp_d[7])),
                        wzp_corr_d.eq(wzp_s9 * cur_row_sum),
                        dr0_corr_c[d].eq(
                            Mux(
                                is_bmm_op,
                                bmm_corr_d if has_transformer else Constant(0, (32, True)),
                                Mux(
                                    is_gemm & self.flags.fields.asym_w_zp & ~is_grp_quant,
                                    wzp_corr_d,
                                    Constant(0, (32, True)),
                                ),
                            )
                        ),
                    ]
                else:
                    self.comb += dr0_corr_c[d].eq(
                        Mux(is_bmm_op, bmm_corr_d, Constant(0, (32, True)))
                        if has_transformer else Constant(0, (32, True))
                    )
                self.comb += [
                    self.epilogues[d].sink.acc_i32.eq(dr0_diff_d),
                    self.epilogues[d].sink.bias_i32.eq(dr0_bias[d]),
                    self.epilogues[d].sink.mult_i32.eq(dr0_mult[d]),
                    self.epilogues[d].sink.rshift_u8.eq(dr0_shift[d]),
                    post_epi_bytes[d].eq(self.epilogues[d].source.q_i8),
                ]

        self.comb += [
            cp_wr_data.data.eq(Cat(*wr_word_bytes)),
            cp_wr_data.last.eq(wr_word_last),
        ]

        # Cooperating Loader & Compute/Drain FSMs (Main Datapath) ----------------------------------
        self.ld_fsm = ld_fsm = ResetInserter()(FSM(reset_state="IDLE"))
        self.cp_fsm = cp_fsm = ResetInserter()(FSM(reset_state="IDLE"))

        self.comb += [
            ld_fsm.reset.eq(self.ctrl.fields.soft_reset),
            cp_fsm.reset.eq(self.ctrl.fields.soft_reset),
        ]

        busy_sig       = Signal()
        stall_sig      = Signal()
        dtype_ok       = Signal()
        norm_dtype_ok  = Signal()
        trans_dtype_ok = Signal()
        k_ok           = Signal()
        m_ok           = Signal()
        cfg_ok         = Signal()
        start_tile     = Signal()
        start_main     = Signal()
        start_dma_ops  = Signal()
        start_norm_ops = Signal()

        req_m      = Signal(8)
        start_effm = Signal(effm_bits)
        in_dt_mask = Signal(32)
        w_dt_mask  = Signal(32)

        tk_shift  = (tk & -tk).bit_length() - 1
        k_aligned = Signal()
        if (tk & (tk - 1)) == 0:
            if tk_shift == 0:
                self.comb += k_aligned.eq(1)
            else:
                self.comb += k_aligned.eq(self.k_len.storage[0:tk_shift] == 0)
        else:
            self.comb += k_aligned.eq(self.k_len.storage >= tk)

        dma_shift = log2_int(dma_bytes)

        self.comb += [
            req_m.eq(self.flags.fields.m_valid),
            m_ok.eq(req_m <= tm),
            start_effm.eq(Mux(req_m == 0, Constant(tm, effm_bits), req_m[:effm_bits])),
            in_dt_mask.eq(Constant(1, 32) << self.flags.fields.in_dtype),
            w_dt_mask.eq(Constant(1, 32) << self.flags.fields.w_dtype),
            k_ok.eq((self.k_len.storage != 0) & (self.k_len.storage >= tk) & k_aligned),
        ]

        gemm_im2col_ok = Signal()
        sp_reduce_ok   = Signal()
        if has_spatial2d:
            self.comb += [
                gemm_im2col_ok.eq(
                    Mux(self.flags.fields.spatial_im2col, self.spatial2d.im2col_cfg_ok, Constant(1, 1))
                ),
                sp_reduce_ok.eq(
                    m_ok & dtype_ok &
                    ~self.flags.fields.modifier_flag &
                    ~self.flags.fields.spatial_im2col &
                    self.spatial2d.dw_pool_cfg_ok
                ),
            ]
        else:
            self.comb += [
                gemm_im2col_ok.eq(~self.flags.fields.spatial_im2col),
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
                    ~self.flags.fields.spatial_im2col &
                    ~self.flags.fields.fused_lut
                ),
                bmm_op_ok.eq(
                    k_ok & m_ok & dtype_ok &
                    self.transpose.bmm_cfg_ok &
                    ~self.flags.fields.spatial_im2col
                ),
                norm_op_ok.eq(
                    self.norm_reduce.cfg_ok &
                    norm_dtype_ok &
                    ~self.flags.fields.spatial_im2col &
                    ~self.flags.fields.fused_lut
                ),
            ]
        else:
            self.comb += [
                trans_op_ok.eq(0),
                bmm_op_ok.eq(0),
                norm_op_ok.eq(0),
            ]

        lowbit_geom_ok = double_k_4b or ((w_step_bits // 2) >= dw and (tk % 2) == 0)
        gemm_mod_ok    = Signal()
        if has_lowbit and lowbit_geom_ok:
            self.comb += gemm_mod_ok.eq(
                Mux(
                    self.flags.fields.modifier_flag,
                    (w_is_i4 | w_is_u4) & (grp_shift_cfg <= 4),
                    Constant(1, 1),
                )
            )
        else:
            self.comb += gemm_mod_ok.eq(~self.flags.fields.modifier_flag)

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
            pw_k_aligned = Signal()
            pw_k_ok      = Signal()
            pw_rows      = Signal(16)
            pw_rows_ok   = Signal()

            self.comb += [
                out_dt_val.eq(self.flags.fields.out_dtype),
                out_dt_eff.eq(Mux(out_dt_val == 0, Constant(int(DType.INT8), 4), out_dt_val)),
                out_dt_mask.eq(Constant(1, 32) << out_dt_eff),
                in_dt_8b.eq(
                    (self.flags.fields.in_dtype == int(DType.INT8)) |
                    (self.flags.fields.in_dtype == int(DType.UINT8))
                ),
                w_dt_8b.eq(
                    (self.flags.fields.w_dtype == int(DType.INT8)) |
                    (self.flags.fields.w_dtype == int(DType.UINT8))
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
                gemm_cfg_ok.eq(
                    k_ok & m_ok & gemm_dt_ok &
                    gemm_mod_ok &
                    gemm_im2col_ok
                ),
                pw_k_aligned.eq(1 if dma_shift == 0 else (self.k_len.storage[0:dma_shift] == 0)),
                pw_k_ok.eq((self.k_len.storage != 0) & pw_k_aligned),
                pw_rows.eq(
                    Mux(
                        self.spatial_cfg.storage[0:16] == 0,
                        start_effm,
                        self.spatial_cfg.storage[0:16],
                    )
                ),
                pw_rows_ok.eq(
                    (pw_rows != 0) &
                    Mux(self.spatial_cfg.storage[0:16] == 0, m_ok, Constant(1, 1))
                ),
                If(is_gemm,
                    cfg_ok.eq(gemm_cfg_ok),
                ).Elif(is_sp_reduce,
                    cfg_ok.eq(sp_reduce_ok),
                ).Elif(is_add_op | is_mul_op,
                    cfg_ok.eq(pw_k_ok & pw_rows_ok & dtype_ok & ~self.flags.fields.spatial_im2col),
                ).Elif(is_lut_op,
                    cfg_ok.eq(pw_k_ok & pw_rows_ok & ~self.flags.fields.spatial_im2col),
                ).Elif(is_dma_op,
                    cfg_ok.eq(self.dma_ops.cfg_ok & ~self.flags.fields.spatial_im2col),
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
                ((self.flags.fields.w_dtype == int(DType.INT8)) | w_is_i4 | w_is_u4)
                if (has_lowbit and lowbit_geom_ok) else
                (self.flags.fields.w_dtype == int(DType.INT8))
            )
            asym_no_pw_ok = (
                Mux(self.flags.fields.asym_w_zp, w_is_i4 | w_is_u4, Constant(1, 1))
                if (has_lowbit and lowbit_geom_ok) else
                ~self.flags.fields.asym_w_zp
            )
            self.comb += [
                dtype_ok.eq(
                    ((in_dt_mask & cfg.dtype_mask) != 0) &
                    ((w_dt_mask  & cfg.dtype_mask) != 0) &
                    (self.flags.fields.in_dtype == int(DType.INT8)) &
                    (self.flags.fields.w_dtype  == int(DType.INT8)) &
                    ((self.flags.fields.out_dtype == 0) | (self.flags.fields.out_dtype == int(DType.INT8))) &
                    ~self.flags.fields.fused_lut &
                    Mux(is_bmm_op, Constant(1, 1), ~self.flags.fields.asym_w_zp & ~self.flags.fields.modifier_flag)
                ),
                gemm_dt_no_pw.eq(
                    ((in_dt_mask & cfg.dtype_mask) != 0) &
                    ((w_dt_mask  & cfg.dtype_mask) != 0) &
                    (self.flags.fields.in_dtype == int(DType.INT8)) &
                    w_gemm_no_pw &
                    ((self.flags.fields.out_dtype == 0) | (self.flags.fields.out_dtype == int(DType.INT8))) &
                    ~self.flags.fields.fused_lut &
                    asym_no_pw_ok &
                    gemm_mod_ok
                ),
                norm_dtype_ok.eq(
                    (self.flags.fields.in_dtype == int(DType.INT8)) &
                    ((self.flags.fields.out_dtype == 0) | (self.flags.fields.out_dtype == int(DType.INT8))) &
                    ~self.flags.fields.fused_lut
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

        busy_reg       = Signal()
        active_dma_ops = Signal()
        active_norm_op = Signal()
        start_req      = Signal()
        ld_active_reg  = Signal()
        clr_ld_active  = Signal()
        ld_set_cfg_err = Signal()
        cp_set_done    = Signal()
        op_done        = Signal()

        if has_transformer:
            self.comb += [
                self.transpose.eff_m.eq(Mux(busy_reg, eff_m, start_effm)),
                self.transpose.m_ok.eq(m_ok),
            ]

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
            If(self.ctrl.fields.soft_reset | start_req,
                dma_err_r.eq(0),
            ).Elif(self.dma_err,
                dma_err_r.eq(1),
            ),
        ]

        self.comb += [
            busy_sig.eq(busy_reg),
            abort_tile.eq(busy_reg & dma_err_r),
            start_req.eq(~busy_reg & self.ctrl.fields.start),
            start_tile.eq(start_req & cfg_ok),
            start_main.eq(start_tile & ~is_dma_op & ~is_norm_op),
            start_dma_ops.eq(start_tile & is_dma_op),
            start_norm_ops.eq(start_tile & is_norm_op),
            self.dma_mux.sel_we.eq(start_tile),
            self.dma_mux.sel_next.eq(mux_sel_expr),
            self.status.fields.busy.eq(busy_reg),
            self.status.fields.done.eq(done_reg),
            self.status.fields.dma_err.eq(dma_err_reg),
            self.status.fields.cfg_err.eq(cfg_err_reg),
            self.perf_cycles.status.eq(perf_cyc_reg),
            self.perf_stall_cycles.status.eq(perf_stall_reg),
            self.irq.eq(self.ctrl.fields.irq_enable & done_reg),
        ]
        if has_pointwise:
            self.comb += self.dma_ops.start.eq(start_dma_ops)
        if has_transformer:
            self.comb += self.norm_reduce.start.eq(start_norm_ops)

        done_expr = cp_set_done
        if has_transformer:
            done_expr = Mux(active_norm_op, self.norm_reduce.done_pulse, done_expr)
        if has_pointwise:
            done_expr = Mux(active_dma_ops, self.dma_ops.done_pulse, done_expr)
        self.comb += op_done.eq(done_expr)

        self.sync += [
            If(self.ctrl.fields.soft_reset | abort_tile | start_main,
                ld_active_reg.eq(start_main),
            ).Elif(clr_ld_active,
                ld_active_reg.eq(0),
            )
        ]
        self.sync += [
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
            )
        ]

        if has_pointwise:
            self.sync += [
                If(self.ctrl.fields.soft_reset | abort_tile | start_main,
                    pw_chunk_ready.eq(0),
                ).Elif(set_pw_chunk,
                    pw_chunk_ready.eq(1),
                ).Elif(clr_pw_chunk,
                    pw_chunk_ready.eq(0),
                ),
                If(self.ctrl.fields.soft_reset | abort_tile | start_main,
                    stream_rd_ready.eq(0),
                ).Elif(set_stream_rd,
                    stream_rd_ready.eq(1),
                ),
                If(self.ctrl.fields.soft_reset | abort_tile,
                    lut_valid_reg.eq(0),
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
        # A. Loader FSM (Main Compute, Spatial2D, Transformer & Pointwise Datapath)
        # ------------------------------------------------------------------------------------------
        ld_buf_busy = Signal()
        self.comb += ld_buf_busy.eq(Mux(ld_buf, buf1_ready, buf0_ready))

        post_epi_lut_branch = (
            [
                If(is_sp_reduce,
                    self.spatial2d.reduce_start.eq(1),
                    NextState("WAIT_SP_REDUCE"),
                ).Else(
                    NextState("CHECK_KTILE"),
                )
            ]
            if has_spatial2d else
            [NextState("CHECK_KTILE")]
        )

        if has_pointwise:
            can_reuse_lut = Signal()
            lut_req_addr  = Signal(32)
            self.comb += [
                can_reuse_lut.eq(
                    Mux(is_gemm_im2col | is_sp_reduce, Constant(0, 1), self.window_cfg.storage[31]) &
                    lut_valid_reg
                ),
                lut_req_addr.eq(
                    Mux(
                        is_add_op | is_mul_op,
                        self.epi_base.storage + 64,
                        Mux(is_bmm_op, self.weight_base.storage, self.in2_stride.storage),
                    )
                ),
            ]

            after_epi_next = [
                If(self.flags.fields.fused_lut & ~can_reuse_lut,
                    NextState("ISSUE_LUT_CMD"),
                ).Elif(is_add_op | is_mul_op,
                    NextState("PW_CHECK_CHUNK"),
                ).Else(
                    *post_epi_lut_branch,
                )
            ]
        else:
            after_epi_next = list(post_epi_lut_branch)

        if has_spatial2d and has_pointwise:
            sp_idle_start = [
                If(self.flags.fields.accum_out & ~pool_bypass_e,
                    NextState("ISSUE_EPI_CMD"),
                ).Elif(self.flags.fields.accum_out & self.flags.fields.fused_lut & ~can_reuse_lut,
                    NextState("ISSUE_LUT_CMD"),
                ).Else(
                    self.spatial2d.reduce_start.eq(1),
                    NextState("WAIT_SP_REDUCE"),
                ),
            ]
        elif has_spatial2d:
            sp_idle_start = [
                If(self.flags.fields.accum_out & ~pool_bypass_e,
                    NextState("ISSUE_EPI_CMD"),
                ).Else(
                    self.spatial2d.reduce_start.eq(1),
                    NextState("WAIT_SP_REDUCE"),
                ),
            ]
        else:
            sp_idle_start = []

        mat_idle_start = [
            If(self.flags.fields.accum_out,
                NextState("ISSUE_EPI_CMD"),
            ).Else(
                NextState("CHECK_KTILE"),
            ),
        ]
        trans_idle_start = (
            [
                self.transpose.tr_start.eq(1),
                NextState("WAIT_TRANS_2D"),
            ]
            if has_transformer else []
        )

        ld_idle_chain = If(is_mat_op, *mat_idle_start)
        if has_transformer:
            ld_idle_chain = ld_idle_chain.Elif(is_trans_op, *trans_idle_start)
        if has_spatial2d:
            ld_idle_chain = ld_idle_chain.Elif(is_sp_reduce, *sp_idle_start)
        if has_pointwise:
            ld_idle_chain = ld_idle_chain.Elif(is_add_op | is_mul_op,
                NextState("ISSUE_EPI_CMD"),
            ).Elif(is_lut_op,
                If(can_reuse_lut,
                    NextState("STREAM_ISSUE_RD"),
                ).Else(
                    NextState("ISSUE_LUT_CMD"),
                ),
            )

        ld_idle_dispatch = (
            [
                NextValue(ld_pw_row,      0),
                NextValue(ld_pw_col_off,  0),
                NextValue(ld_pw_in1_base, self.in_base.storage),
                NextValue(ld_pw_in2_base, self.in2_base.storage),
                NextValue(ld_pw_out_base, self.out_base.storage),
                ld_idle_chain,
            ]
            if has_pointwise else
            [ld_idle_chain]
        )

        ld_fsm.act("IDLE",
            If(start_main,
                NextValue(eff_m,         start_effm),
                NextValue(act_words_eff, start_effm * act_row_words),
                NextValue(ld_k_rem,      self.k_len.storage),
                NextValue(ld_kt_idx,     0),
                NextValue(ld_act_off,    0),
                NextValue(ld_w_off,      0),
                NextValue(ld_buf,        0),
                *ld_idle_dispatch,
            )
        )

        # 1. Load Epilogue Table (`12 * TN` bytes; `16B`/`24B` aligned for `BMM`/`ELEMWISE`).
        epi_cmd_bytes  = Signal(32)
        epi_cmd_beats  = Signal(max(1, bits_for(max(1, epi_total_beats))))
        bmm_epi1_bytes = align_up(16, dma_bytes)
        bmm_epi1_beats = bmm_epi1_bytes // dma_bytes
        epi_bytes_expr = Constant(epi_read_bytes, 32)
        epi_beats_expr = Constant(epi_total_beats, epi_cmd_beats.nbits)
        if has_transformer:
            epi_bytes_expr = Mux(
                is_bmm_op & ~self.flags.fields.per_channel,
                Constant(bmm_epi1_bytes, 32),
                epi_bytes_expr,
            )
            epi_beats_expr = Mux(
                is_bmm_op & ~self.flags.fields.per_channel,
                Constant(bmm_epi1_beats, epi_cmd_beats.nbits),
                epi_beats_expr,
            )
        if has_pointwise:
            pw_epi_bytes = align_up(24, dma_bytes)
            pw_epi_beats = pw_epi_bytes // dma_bytes
            epi_bytes_expr = Mux(is_add_op | is_mul_op, Constant(pw_epi_bytes, 32), epi_bytes_expr)
            epi_beats_expr = Mux(is_add_op | is_mul_op, Constant(pw_epi_beats, epi_cmd_beats.nbits), epi_beats_expr)
        self.comb += [
            epi_cmd_bytes.eq(epi_bytes_expr),
            epi_cmd_beats.eq(epi_beats_expr),
        ]

        ld_fsm.act("ISSUE_EPI_CMD",
            ld_rd_cmd.valid.eq(1),
            ld_rd_cmd.base.eq(self.epi_base.storage),
            ld_rd_cmd.row_bytes.eq(epi_cmd_bytes),
            ld_rd_cmd.num_rows.eq(1),
            ld_rd_cmd.row_stride.eq(epi_cmd_bytes),
            If(dma_err_r,
                NextState("IDLE"),
            ).Elif(ld_rd_cmd.ready,
                NextValue(epi_sub_idx,   0),
                NextValue(epi_ch_idx,    0),
                NextValue(epi_field_idx, 0),
                NextValue(epi_beat_cnt,  0),
                NextState("LOAD_EPI"),
            ),
        )

        ld_rd_data_rdy = Signal()
        cp_rd_data_rdy = Signal()
        main_rdy_expr  = ld_rd_data_rdy | cp_rd_data_rdy
        if has_spatial2d:
            main_rdy_expr = main_rdy_expr | self.spatial2d.rd_data_ready
        if has_transformer:
            main_rdy_expr = main_rdy_expr | self.transpose.rd_data_ready
        self.comb += main_rd_data.ready.eq(main_rdy_expr)

        if epi_fast_unpack:
            ld_fsm.act("LOAD_EPI",
                ld_rd_data_rdy.eq(1),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(main_rd_data.valid,
                    epi_fast_we.eq(1),
                    Case(epi_beat_cnt, epi_fast_ch0_cases),
                    If(epi_beat_cnt == (epi_cmd_beats - 1),
                        *after_epi_next,
                    ).Else(
                        NextValue(epi_beat_cnt, epi_beat_cnt + 1),
                    ),
                ),
            )
        else:
            epi_beat_done = Signal()
            self.comb += epi_beat_done.eq(epi_sub_idx == (u32_per_beat - 1))

            ld_fsm.act("LOAD_EPI",
                ld_rd_data_rdy.eq(epi_beat_done),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(main_rd_data.valid,
                    If(epi_ch_idx < tn,
                        If(epi_field_idx == 0,
                            epi_wr_bias_en.eq(1),
                            If(epi_ch_idx == 0,
                                NextValue(ch0_bias, epi_u32_word),
                            ).Elif((epi_ch_idx == 1) if has_pointwise else 0,
                                NextValue(ch1_bias, epi_u32_word),
                            ),
                            NextValue(epi_field_idx, 1),
                        ).Elif(epi_field_idx == 1,
                            epi_wr_mult_en.eq(1),
                            If(epi_ch_idx == 0,
                                NextValue(ch0_mult, epi_u32_word),
                            ).Elif((epi_ch_idx == 1) if has_pointwise else 0,
                                NextValue(ch1_mult, epi_u32_word),
                            ),
                            NextValue(epi_field_idx, 2),
                        ).Else(
                            epi_wr_shift_en.eq(1),
                            If(epi_ch_idx == 0,
                                NextValue(ch0_shift, epi_u32_word[0:8]),
                                *([NextValue(ch0_wzp, epi_u32_word[8:16])] if (has_wzp or has_spatial2d) else []),
                            ).Elif((epi_ch_idx == 1) if has_pointwise else 0,
                                NextValue(ch1_shift, epi_u32_word[0:8]),
                            ),
                            *(
                                [
                                    Case(
                                        epi_ch_idx,
                                        {c: NextValue(dw_wzp_arr[c], epi_u32_word[8:16]) for c in range(tn)},
                                    )
                                ]
                                if has_spatial2d else []
                            ),
                            NextValue(epi_field_idx, 0),
                            NextValue(epi_ch_idx, epi_ch_idx + 1),
                        ),
                    ),
                    If(epi_beat_done,
                        NextValue(epi_sub_idx, 0),
                        If(epi_beat_cnt == (epi_cmd_beats - 1),
                            *after_epi_next,
                        ).Else(
                            NextValue(epi_beat_cnt, epi_beat_cnt + 1),
                        ),
                    ).Else(
                        NextValue(epi_sub_idx, epi_sub_idx + 1),
                    ),
                ),
            )

        # 2. Optional `POINTWISE` Loader States (`LUT`, `ELEMWISE`, `LUT_ACT` stream).
        if has_pointwise:
            lut_beat_done = Signal()
            self.comb += lut_beat_done.eq(lut_byte_sub == (dma_bytes - 1))

            ld_fsm.act("ISSUE_LUT_CMD",
                ld_rd_cmd.valid.eq(1),
                ld_rd_cmd.base.eq(lut_req_addr),
                ld_rd_cmd.row_bytes.eq(256),
                ld_rd_cmd.num_rows.eq(1),
                ld_rd_cmd.row_stride.eq(256),
                NextValue(lut_valid_reg, 0),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(ld_rd_cmd.ready,
                    NextValue(lut_beat_cnt, 0),
                    NextValue(lut_byte_sub, 0),
                    NextState("LOAD_LUT"),
                ),
            )

            ld_fsm.act("LOAD_LUT",
                ld_rd_data_rdy.eq(lut_beat_done),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(main_rd_data.valid,
                    lut_wr_en.eq(1),
                    If(lut_beat_done,
                        NextValue(lut_byte_sub, 0),
                        If(lut_beat_cnt == (lut_total_beats - 1),
                            NextValue(lut_valid_reg, 1),
                            If(is_lut_op,
                                NextState("STREAM_ISSUE_RD"),
                            ).Elif(is_add_op | is_mul_op,
                                NextState("PW_CHECK_CHUNK"),
                            ).Else(
                                *post_epi_lut_branch,
                            ),
                        ).Else(
                            NextValue(lut_beat_cnt, lut_beat_cnt + 1),
                        ),
                    ).Else(
                        NextValue(lut_byte_sub, lut_byte_sub + 1),
                    ),
                ),
            )

            # Streaming 2D `rd_cmd` issuer for `LUT_ACT`.
            ld_fsm.act("STREAM_ISSUE_RD",
                ld_rd_cmd.valid.eq(1),
                ld_rd_cmd.base.eq(self.in_base.storage),
                ld_rd_cmd.row_bytes.eq(self.k_len.storage),
                ld_rd_cmd.num_rows.eq(pw_rows),
                ld_rd_cmd.row_stride.eq(self.in_row_stride.storage),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(ld_rd_cmd.ready,
                    set_stream_rd.eq(1),
                    clr_ld_active.eq(1),
                    NextState("IDLE"),
                ),
            )

            # Chunked `ELEMWISE_ADD` / `ELEMWISE_MUL` loader (`src1 -> p0`, `src2 -> p1`).
            pw_rem_col    = Signal(32)
            pw_cur_bytes  = Signal(32)
            pw_cur_words  = Signal(max(1, bits_for(act_total_words)))
            act_buf_bytes = tm * tk
            self.comb += [
                pw_rem_col.eq(self.k_len.storage - ld_pw_col_off),
                pw_cur_bytes.eq(Mux(pw_rem_col > act_buf_bytes, Constant(act_buf_bytes, 32), pw_rem_col)),
                pw_cur_words.eq(pw_cur_bytes >> dma_shift),
            ]

            ld_fsm.act("PW_CHECK_CHUNK",
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(ld_pw_row >= pw_rows,
                    clr_ld_active.eq(1),
                    NextState("IDLE"),
                ).Elif(~pw_chunk_ready,
                    NextValue(ld_pw_words, pw_cur_words),
                    NextValue(ld_buf,      0),
                    NextState("PW_ISSUE_SRC1"),
                ),
            )

            ld_fsm.act("PW_ISSUE_SRC1",
                ld_rd_cmd.valid.eq(1),
                ld_rd_cmd.base.eq(ld_pw_in1_base + ld_pw_col_off),
                ld_rd_cmd.row_bytes.eq(ld_pw_words << dma_shift),
                ld_rd_cmd.num_rows.eq(1),
                ld_rd_cmd.row_stride.eq(ld_pw_words << dma_shift),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(ld_rd_cmd.ready,
                    NextValue(act_wr_cnt, 0),
                    NextState("PW_LOAD_SRC1"),
                ),
            )

            ld_fsm.act("PW_LOAD_SRC1",
                ld_rd_data_rdy.eq(1),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(main_rd_data.valid,
                    act_wr_en.eq(1),
                    If(act_wr_cnt == (ld_pw_words - 1),
                        NextValue(ld_buf, 1),
                        NextState("PW_ISSUE_SRC2"),
                    ).Else(
                        NextValue(act_wr_cnt, act_wr_cnt + 1),
                    ),
                ),
            )

            ld_fsm.act("PW_ISSUE_SRC2",
                ld_rd_cmd.valid.eq(1),
                ld_rd_cmd.base.eq(ld_pw_in2_base + ld_pw_col_off),
                ld_rd_cmd.row_bytes.eq(ld_pw_words << dma_shift),
                ld_rd_cmd.num_rows.eq(1),
                ld_rd_cmd.row_stride.eq(ld_pw_words << dma_shift),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(ld_rd_cmd.ready,
                    NextValue(act_wr_cnt, 0),
                    NextState("PW_LOAD_SRC2"),
                ),
            )

            pw_next_col = Signal(32)
            pw_col_end  = Signal()
            pw_row_end  = Signal()
            self.comb += [
                pw_next_col.eq(ld_pw_col_off + (ld_pw_words << dma_shift)),
                pw_col_end.eq(pw_next_col >= self.k_len.storage),
                pw_row_end.eq(ld_pw_row == (pw_rows - 1)),
            ]

            ld_fsm.act("PW_LOAD_SRC2",
                ld_rd_data_rdy.eq(1),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(main_rd_data.valid,
                    act_wr_en.eq(1),
                    If(act_wr_cnt == (ld_pw_words - 1),
                        set_pw_chunk.eq(1),
                        NextValue(cp_pw_out_addr, ld_pw_out_base + ld_pw_col_off),
                        NextValue(cp_pw_words,    ld_pw_words),
                        NextValue(cp_pw_vecs,     ld_pw_words * chunks_per_dma),
                        NextValue(cp_pw_final,    pw_col_end & pw_row_end),
                        If(pw_col_end,
                            NextValue(ld_pw_col_off,  0),
                            NextValue(ld_pw_row,      ld_pw_row + 1),
                            NextValue(ld_pw_in1_base, ld_pw_in1_base + self.in_row_stride.storage),
                            If(~self.flags.fields.modifier_flag,
                                NextValue(ld_pw_in2_base, ld_pw_in2_base + self.in2_stride.storage),
                            ),
                            NextValue(ld_pw_out_base, ld_pw_out_base + self.out_row_stride.storage),
                        ).Else(
                            NextValue(ld_pw_col_off, pw_next_col),
                        ),
                        NextState("PW_CHECK_CHUNK"),
                    ).Else(
                        NextValue(act_wr_cnt, act_wr_cnt + 1),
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
                    NextValue(ld_buf,     ~ld_buf),
                    NextValue(ld_k_rem,   ld_k_rem - tk),
                    NextValue(ld_kt_idx,  ld_kt_idx + 1),
                    NextValue(ld_act_off, ld_act_off + tk),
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
                        If(is_gemm_im2col,
                            self.spatial2d.im2col_start.eq(1),
                            NextState("WAIT_IM2COL_ACT"),
                        ).Else(
                            NextState("ISSUE_ACT_CMD"),
                        )
                    ]
                    if has_spatial2d else
                    [NextState("ISSUE_ACT_CMD")]
                ),
            ),
        )

        # 4. Load Activation Sub-Tile (`eff_m` rows x `TK` bytes) & Pipeline Weight `rd_cmd`.
        w_cmd_prefetched = Signal()
        if has_lowbit and lowbit_geom_ok:
            u16_per_beat  = dw // 16
            grp_hdr_bytes = align_up(LOWBIT_GROUP_ENTRY_BYTES * tn, dma_bytes)
            grp_hdr_beats = grp_hdr_bytes // dma_bytes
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
            eff_max_w_bank = Signal(max(1, bits_for(max(1, beats_per_wstep - 1))))
            eff_max_w_idx  = Signal(w_bank_addr_bits)

            cur_grp_mult = [Signal(10, name=f"cur_gmult_c{c}", reset_less=True) for c in range(tn)]
            cur_grp_wzp  = [Signal((6, True), name=f"cur_gwzp_c{c}", reset_less=True) for c in range(tn)]
            buf_grp_mult = [
                [Signal(10, name=f"buf{b}_gmult_c{c}", reset_less=True) for c in range(tn)]
                for b in range(2)
            ]
            buf_grp_wzp = [
                [Signal((6, True), name=f"buf{b}_gwzp_c{c}", reset_less=True) for c in range(tn)]
                for b in range(2)
            ]

            self.comb += [
                grp_kt_period.eq(Constant(1, 6) << grp_shift_cfg[0:3]),
                ld_is_grp_head.eq(is_grp_quant & (ld_grp_kt_cnt == 0)),
                cur_w_bytes.eq(
                    Mux(
                        w_is_4b,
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
                        w_is_4b,
                        Constant(w4_beats_pw - 1, eff_max_w_bank.nbits),
                        Constant(beats_per_wstep - 1, eff_max_w_bank.nbits),
                    )
                ),
                eff_max_w_idx.eq(
                    Mux(
                        w_is_4b,
                        Constant(w4_max_w_idx, w_bank_addr_bits),
                        Constant((w_total_words // beats_per_wstep) - 1, w_bank_addr_bits),
                    )
                ),
            ]

            # Mux active compute buffer's `(g_mult, g_wzp)` for `comp_ng` into `pe_s0` -> `WeightUnpacker`.
            grp_mult_c  = [Signal(10,        name=f"gmult_c_l{l}") for l in range(ln)]
            grp_wzp_c   = [Signal((6, True), name=f"gwzp_c_l{l}")  for l in range(ln)]
            pe_s0_gmult = [Signal(10,        name=f"s0_gmult_l{l}", reset_less=True) for l in range(ln)]
            pe_s0_gwzp  = [Signal((6, True), name=f"s0_gwzp_l{l}",  reset_less=True) for l in range(ln)]

            ng_grp_cases = {}
            for ng_i in range(n_groups):
                stmts = []
                for l in range(ln):
                    ch = ng_i * ln + l
                    stmts += [
                        grp_mult_c[l].eq(Mux(cp_buf, buf_grp_mult[1][ch], buf_grp_mult[0][ch])),
                        grp_wzp_c[l].eq(Mux(cp_buf, buf_grp_wzp[1][ch], buf_grp_wzp[0][ch])),
                    ]
                ng_grp_cases[ng_i] = stmts
            ng_grp_cases["default"] = [
                *[grp_mult_c[l].eq(0) for l in range(ln)],
                *[grp_wzp_c[l].eq(0) for l in range(ln)],
            ]
            self.comb += [
                Case(comp_ng, ng_grp_cases),
                *[self.unpack.grp_mult_lanes[l].eq(pe_s0_gmult[l]) for l in range(ln)],
                *[self.unpack.grp_wzp_lanes[l].eq(pe_s0_gwzp[l]) for l in range(ln)],
            ]

            self.sync += [
                *[pe_s0_gmult[l].eq(grp_mult_c[l]) for l in range(ln)],
                *[pe_s0_gwzp[l].eq(grp_wzp_c[l]) for l in range(ln)],
            ]

            self.sync += If(start_main, ld_grp_kt_cnt.eq(0))

            grp_hdr_beat_cases = {}
            for b_i in range(grp_hdr_beats):
                b_stmts0 = []
                b_stmts1 = []
                for j in range(u16_per_beat):
                    ch = b_i * u16_per_beat + j
                    if ch >= tn:
                        continue
                    w16  = main_rd_data.data[16 * j : 16 * (j + 1)]
                    gm10 = w16[0:10]
                    gz6  = w16[10:16]
                    b_stmts0 += [
                        NextValue(cur_grp_mult[ch], gm10),
                        NextValue(cur_grp_wzp[ch],  gz6),
                        NextValue(buf_grp_mult[0][ch], gm10),
                        NextValue(buf_grp_wzp[0][ch],  gz6),
                    ]
                    b_stmts1 += [
                        NextValue(cur_grp_mult[ch], gm10),
                        NextValue(cur_grp_wzp[ch],  gz6),
                        NextValue(buf_grp_mult[1][ch], gm10),
                        NextValue(buf_grp_wzp[1][ch],  gz6),
                    ]
                grp_hdr_beat_cases[b_i] = If(ld_buf, *b_stmts1).Else(*b_stmts0)

            copy_grp_to_buf0 = [
                *[NextValue(buf_grp_mult[0][c], cur_grp_mult[c]) for c in range(tn)],
                *[NextValue(buf_grp_wzp[0][c],  cur_grp_wzp[c])  for c in range(tn)],
            ]
            copy_grp_to_buf1 = [
                *[NextValue(buf_grp_mult[1][c], cur_grp_mult[c]) for c in range(tn)],
                *[NextValue(buf_grp_wzp[1][c],  cur_grp_wzp[c])  for c in range(tn)],
            ]
            req_w_bytes     = cur_w_bytes
            enter_w_data_st = [
                NextValue(w_wr_idx,     0),
                NextValue(w_wr_bank,    0),
                NextValue(grp_beat_cnt, 0),
                If(ld_is_grp_head,
                    NextState("LOAD_GRP_HDR"),
                ).Else(
                    If(is_grp_quant,
                        If(ld_buf, *copy_grp_to_buf1).Else(*copy_grp_to_buf0),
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
            ld_rd_cmd.valid.eq(1),
            ld_rd_cmd.base.eq(self.in_base.storage + ld_act_off),
            ld_rd_cmd.row_bytes.eq(tk),
            ld_rd_cmd.num_rows.eq(eff_m),
            ld_rd_cmd.row_stride.eq(self.in_row_stride.storage),
            If(dma_err_r,
                NextState("IDLE"),
            ).Elif(ld_rd_cmd.ready,
                NextValue(act_wr_cnt,       0),
                NextValue(w_cmd_prefetched, 0),
                NextState("LOAD_ACT"),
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
            If(~dma_err_r & is_gemm & ~w_cmd_prefetched,
                ld_rd_cmd.valid.eq(1),
                ld_rd_cmd.base.eq(self.weight_base.storage + ld_w_off),
                ld_rd_cmd.row_bytes.eq(req_w_bytes),
                ld_rd_cmd.num_rows.eq(1),
                ld_rd_cmd.row_stride.eq(req_w_bytes),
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
                            If(is_bmm_op,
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

        # 5. Load Packed Weight Sub-Tile (`TN * TK` bytes for 8-bit, `(TN * TK) // 2` + optional GroupHeader for 4-bit).
        if has_lowbit and lowbit_geom_ok:
            ld_fsm.act("ISSUE_W_CMD",
                ld_rd_cmd.valid.eq(1),
                ld_rd_cmd.base.eq(self.weight_base.storage + ld_w_off),
                ld_rd_cmd.row_bytes.eq(cur_w_bytes),
                ld_rd_cmd.num_rows.eq(1),
                ld_rd_cmd.row_stride.eq(cur_w_bytes),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(ld_rd_cmd.ready,
                    *enter_w_data_st,
                ),
            )

            ld_fsm.act("LOAD_GRP_HDR",
                ld_rd_data_rdy.eq(1),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(main_rd_data.valid,
                    Case(grp_beat_cnt, grp_hdr_beat_cases),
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
                            NextValue(ld_buf,     ~ld_buf),
                            NextValue(ld_k_rem,   ld_k_rem - tk),
                            NextValue(ld_kt_idx,  ld_kt_idx + 1),
                            NextValue(ld_act_off, ld_act_off + tk),
                            NextValue(ld_w_off,   ld_w_off + cur_w_bytes),
                            If(is_grp_quant,
                                If((ld_grp_kt_cnt + 1) >= grp_kt_period,
                                    NextValue(ld_grp_kt_cnt, 0),
                                ).Else(
                                    NextValue(ld_grp_kt_cnt, ld_grp_kt_cnt + 1),
                                ),
                            ),
                            NextState("CHECK_KTILE"),
                        ).Else(
                            NextValue(w_wr_idx, w_wr_idx + 1),
                        ),
                    ).Else(
                        NextValue(w_wr_bank, w_wr_bank + 1),
                    ),
                ),
            )
        else:
            if has_lowbit:
                for l in range(ln):
                    self.comb += [
                        self.unpack.grp_mult_lanes[l].eq(0),
                        self.unpack.grp_wzp_lanes[l].eq(0),
                    ]

            ld_fsm.act("ISSUE_W_CMD",
                ld_rd_cmd.valid.eq(1),
                ld_rd_cmd.base.eq(self.weight_base.storage + ld_w_off),
                ld_rd_cmd.row_bytes.eq(tn * tk),
                ld_rd_cmd.num_rows.eq(1),
                ld_rd_cmd.row_stride.eq(tn * tk),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(ld_rd_cmd.ready,
                    NextValue(w_wr_idx,  0),
                    NextValue(w_wr_bank, 0),
                    NextState("LOAD_W"),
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
                            NextValue(ld_buf,     ~ld_buf),
                            NextValue(ld_k_rem,   ld_k_rem - tk),
                            NextValue(ld_kt_idx,  ld_kt_idx + 1),
                            NextValue(ld_act_off, ld_act_off + tk),
                            NextValue(ld_w_off,   ld_w_off + (tn * tk)),
                            NextState("CHECK_KTILE"),
                        ).Else(
                            NextValue(w_wr_idx, w_wr_idx + 1),
                        ),
                    ).Else(
                        NextValue(w_wr_bank, w_wr_bank + 1),
                    ),
                ),
            )

        # ------------------------------------------------------------------------------------------
        # B. Compute & Parallel Drain FSM (Main Compute & Pointwise Datapath)
        # ------------------------------------------------------------------------------------------
        cp_buf_avail   = Signal()
        comp_overwrite = Signal()
        pe_issuing     = Signal()
        self.comb += [
            cp_buf_avail.eq(Mux(cp_buf, buf1_ready, buf0_ready)),
            comp_overwrite.eq(self.flags.fields.accum_init & first_ktile & (comp_ks == 0)),
            self.pe.ce.eq(1),
            self.pe.valid_i.eq(pe_s0_valid),
            self.pe.tag_i.eq(Cat(pe_s0_m, pe_s0_ng, pe_s0_init)),
        ]
        self.sync += [
            If(self.ctrl.fields.soft_reset | abort_tile,
                pe_s0_valid.eq(0),
            ).Else(
                pe_s0_valid.eq(pe_issuing),
                pe_s0_m.eq(comp_m),
                pe_s0_ng.eq(comp_ng),
                pe_s0_init.eq(comp_overwrite),
                pe_s0_act.eq(act_slice_c),
                pe_s0_act_hi.eq(act_hi_c),
                pe_s0_w_vec.eq(w_step_vec),
            )
        ]

        cp_idle_chain = If(is_mat_op, NextState("WAIT_BUF"))
        if has_transformer:
            cp_idle_chain = cp_idle_chain.Elif(is_trans_op, NextState("TRANS_WAIT_DONE"))
        if has_spatial2d:
            cp_idle_chain = cp_idle_chain.Elif(is_sp_reduce, NextState("SP_WAIT_REDUCE"))
        if has_pointwise:
            cp_idle_chain = cp_idle_chain.Elif(
                is_add_op | is_mul_op,
                NextState("PW_WAIT_CHUNK"),
            ).Elif(
                is_lut_op,
                NextState("LUT_WAIT_RDY"),
            )

        cp_idle_dispatch = (
            [
                NextValue(stream_word_valid, 0),
                cp_idle_chain,
            ]
            if has_pointwise else
            [cp_idle_chain]
        )

        cp_fsm.act("IDLE",
            If(start_main,
                NextValue(cp_k_rem,      self.k_len.storage),
                NextValue(cp_buf,        0),
                NextValue(first_ktile,   1),
                NextValue(wr_word_valid, 0),
                NextValue(wr_word_last,  0),
                *cp_idle_dispatch,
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
                    If(self.flags.fields.accum_out,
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

        rsum_upd_stmts = []
        if has_row_sum:
            sum_pipe_v    = Signal()
            sum_pipe_init = Signal(reset_less=True)
            sum_pipe_m    = Signal(m_bits, reset_less=True)
            sum_pipe_ng   = Signal(ng_bits, reset_less=True)
            act_step_s32  = Signal((32, True))
            rsum_old_s32  = Signal((32, True))
            self.comb += [
                act_step_s32.eq(act_step_sum_r),
                rsum_rmw_rd.adr.eq(sum_pipe_m),
                rsum_old_s32.eq(rsum_rmw_rd.dat_r),
                rsum_wr_prt.adr.eq(sum_pipe_m),
                rsum_wr_prt.dat_w.eq(Mux(sum_pipe_init, act_step_s32, rsum_old_s32 + act_step_s32)),
                rsum_wr_prt.we.eq(sum_pipe_v & (sum_pipe_ng == 0)),
            ]
            self.sync += [
                If(self.ctrl.fields.soft_reset | abort_tile,
                    sum_pipe_v.eq(0),
                ).Else(
                    sum_pipe_v.eq(pe_s0_valid),
                    sum_pipe_init.eq(pe_s0_init),
                    sum_pipe_m.eq(pe_s0_m),
                    sum_pipe_ng.eq(pe_s0_ng),
                    act_step_sum_r.eq(act_step_sum_c),
                )
            ]
        if has_transformer:
            w_step_s32 = [Signal((32, True), name=f"csum_s32_l{l}") for l in range(ln)]
            for l in range(ln):
                csum_old_l = Signal((32, True), name=f"csum_old_l{l}")
                self.comb += [
                    w_step_s32[l].eq(w_lane_step_sums[l]),
                    csum_rmw_rds[l].adr.eq(sum_pipe_ng),
                    csum_old_l.eq(csum_rmw_rds[l].dat_r),
                    csum_wr_prts[l].adr.eq(sum_pipe_ng),
                    csum_wr_prts[l].dat_w.eq(Mux(sum_pipe_init, w_step_s32[l], csum_old_l + w_step_s32[l])),
                    csum_wr_prts[l].we.eq(sum_pipe_v & (sum_pipe_m == 0)),
                ]
            self.sync += [w_lane_step_sums[l].eq(w_lane_step_c[l]) for l in range(ln)]

        # Stream `[eff_m, TN] x TK` vectors into `SIMDPEArray`; release buffer on final read cycle.
        other_buf_avail = Signal()
        comp_ks_step    = Signal(ks_bits + 1)
        comp_ks_last    = Signal(ks_bits)
        pe_pipe_busy    = Signal()
        self.comb += [
            other_buf_avail.eq(Mux(cp_buf, buf0_ready, buf1_ready)),
            comp_ks_step.eq(
                Mux(w_is_4b, Constant(2, ks_bits + 1), Constant(1, ks_bits + 1))
                if (has_lowbit and double_k_4b) else
                Constant(1, ks_bits + 1)
            ),
            comp_ks_last.eq(
                Mux(w_is_4b, Constant(k_steps - 2, ks_bits), Constant(k_steps - 1, ks_bits))
                if (has_lowbit and double_k_4b) else
                Constant(k_steps - 1, ks_bits)
            ),
            pe_pipe_busy.eq(
                pe_s0_valid | self.pe.s1_valid | self.pe.valid_o | (self.unpack.pipe_busy_o if has_lowbit else 0)
            ),
        ]

        cp_fsm.act("COMPUTE",
            If(dma_err_r,
                NextState("IDLE"),
            ).Else(
                pe_issuing.eq(1),
                *rsum_upd_stmts,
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

        # Drain PE (+ optional Stage-3 group scaler) pipeline once after final K-tile.
        cp_fsm.act("FLUSH_PE",
            If(dma_err_r,
                NextState("IDLE"),
            ).Elif(~pe_pipe_busy,
                If(self.flags.fields.accum_out,
                    NextState("ISSUE_WR_CMD"),
                ).Elif(~ld_active_reg,
                    cp_set_done.eq(1),
                    NextState("IDLE"),
                ),
            ),
        )

        # Lockstep `drain_lanes`-wide `RequantEpilogue` drain & `dma_bytes` packer.
        epi_sink_ready   = Signal()
        epi_source_valid = Signal()
        epi_source_ready = Signal()
        epi_source_last  = Signal()
        epi_sink_last    = Signal()
        in_gemm_drain_r  = Signal()
        in_pw_drain_r    = Signal()
        in_pw_drain      = Signal()
        in_any_epi_drain = Signal()

        # Issue `[eff_m, TN]` output write command.
        cp_fsm.act("ISSUE_WR_CMD",
            cp_wr_cmd.valid.eq(1),
            cp_wr_cmd.base.eq(self.out_base.storage),
            cp_wr_cmd.row_bytes.eq(tn),
            cp_wr_cmd.num_rows.eq(eff_m),
            cp_wr_cmd.row_stride.eq(self.out_row_stride.storage),
            If(dma_err_r,
                NextState("IDLE"),
            ).Elif(cp_wr_cmd.ready,
                NextValue(out_m,           0),
                NextValue(out_n_vec,       0),
                NextValue(feed_done,       0),
                NextValue(pack_chunk_idx,  0),
                NextValue(wr_word_valid,   0),
                NextValue(wr_word_last,    0),
                NextValue(in_gemm_drain_r, 1),
                NextState("DRAIN_OUT"),
            ),
        )

        dr0_src_last   = Signal()
        dr0_feed_avail = Signal()
        dr0_next_last  = Signal()
        self.comb += [
            in_gemm_drain.eq(in_gemm_drain_r),
            in_pw_drain.eq(in_pw_drain_r if has_pointwise else 0),
            in_any_epi_drain.eq(in_gemm_drain | in_pw_drain),
            epi_source_ready.eq(in_any_epi_drain & (~wr_word_valid | cp_wr_data.ready)),
            epi_sink_ready.eq(self.epilogues[0].sink.ready),
            epi_source_valid.eq(self.epilogues[0].source.valid),
            epi_source_last.eq(self.epilogues[0].source.last),
            dr0_ce.eq(~dr0_valid | epi_sink_ready),
            dr0_src_last.eq((out_m == (eff_m - 1)) & (out_n_vec == (n_vecs - 1))),
        ]

        if has_pointwise:
            pw_sink_last = Signal()
            self.comb += [
                pw_sink_last.eq(
                    (pw_vec_idx == (cp_pw_vecs - 1)) &
                    Mux(is_add_op, pw_phase, Constant(1, 1))
                ),
                dr0_feed_avail.eq(Mux(in_pw_drain, ~pw_feed_done, ~feed_done)),
                dr0_next_last.eq(Mux(in_pw_drain, pw_sink_last, dr0_src_last)),
            ]
        else:
            self.comb += [
                dr0_feed_avail.eq(~feed_done),
                dr0_next_last.eq(dr0_src_last),
            ]

        self.comb += epi_sink_last.eq(dr0_last)

        self.sync += [
            If(self.ctrl.fields.soft_reset | abort_tile | start_req | ~in_any_epi_drain,
                dr0_valid.eq(0),
            ).Elif(dr0_ce,
                dr0_valid.eq(dr0_feed_avail),
                dr0_last.eq(dr0_next_last),
                *[dr0_acc[d].eq(dr0_acc_c[d]) for d in range(drain_lanes)],
                *[dr0_corr[d].eq(dr0_corr_c[d]) for d in range(drain_lanes)],
                *[dr0_bias[d].eq(dr0_bias_c[d]) for d in range(drain_lanes)],
                *[dr0_mult[d].eq(dr0_mult_c[d]) for d in range(drain_lanes)],
                *[dr0_shift[d].eq(dr0_sh_c[d]) for d in range(drain_lanes)],
            ),
        ]

        for d in range(drain_lanes):
            self.comb += [
                self.epilogues[d].sink.valid.eq(in_any_epi_drain & dr0_valid),
                self.epilogues[d].sink.last.eq(epi_sink_last),
                self.epilogues[d].source.ready.eq(epi_source_ready),
            ]

        pack_chunk_cases = {
            c: [
                NextValue(wr_word_bytes[c * drain_lanes + d], post_epi_bytes[d])
                for d in range(drain_lanes)
            ]
            for c in range(chunks_per_dma)
        }

        cp_fsm.act("DRAIN_OUT",
            cp_wr_data.valid.eq(wr_word_valid),
            If(dma_err_r,
                NextValue(wr_word_valid,   0),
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

                If(wr_word_valid & cp_wr_data.ready,
                    NextValue(wr_word_valid, 0),
                    If(wr_word_last,
                        NextValue(in_gemm_drain_r, 0),
                        NextState("WAIT_WR_DONE"),
                    ),
                ),

                If(epi_source_valid & epi_source_ready,
                    Case(pack_chunk_idx, pack_chunk_cases),
                    If(pack_chunk_idx == (chunks_per_dma - 1),
                        NextValue(pack_chunk_idx, 0),
                        NextValue(wr_word_valid,  1),
                        NextValue(wr_word_last,   epi_source_last),
                    ).Else(
                        NextValue(pack_chunk_idx, pack_chunk_idx + 1),
                    ),
                ),
            ),
        )

        # Optional `POINTWISE` Tier-2 Compute / Drain States (`ELEMWISE_ADD/MUL`, `LUT_ACT`).
        if has_pointwise:
            cp_fsm.act("PW_WAIT_CHUNK",
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(pw_chunk_ready,
                    NextState("PW_ISSUE_WR"),
                ),
            )

            cp_fsm.act("PW_ISSUE_WR",
                cp_wr_cmd.valid.eq(1),
                cp_wr_cmd.base.eq(cp_pw_out_addr),
                cp_wr_cmd.row_bytes.eq(cp_pw_words << dma_shift),
                cp_wr_cmd.num_rows.eq(1),
                cp_wr_cmd.row_stride.eq(cp_pw_words << dma_shift),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(cp_wr_cmd.ready,
                    NextValue(pw_vec_idx,     0),
                    NextValue(pw_phase,       0),
                    NextValue(pw_feed_done,   0),
                    NextValue(pack_chunk_idx, 0),
                    NextValue(wr_word_valid,  0),
                    NextValue(wr_word_last,   0),
                    NextValue(in_pw_drain_r,  1),
                    NextState("PW_DRAIN"),
                ),
            )

            cp_fsm.act("PW_DRAIN",
                cp_wr_data.valid.eq(wr_word_valid),
                If(dma_err_r,
                    NextValue(wr_word_valid, 0),
                    NextValue(in_pw_drain_r, 0),
                    NextState("IDLE"),
                ).Else(
                    If(~pw_feed_done & dr0_ce,
                        If(is_add_op & ~pw_phase,
                            NextValue(pw_phase, 1),
                        ).Else(
                            NextValue(pw_phase, 0),
                            If(pw_vec_idx == (cp_pw_vecs - 1),
                                NextValue(pw_feed_done, 1),
                            ).Else(
                                NextValue(pw_vec_idx, pw_vec_idx + 1),
                            ),
                        ),
                    ),

                    If(wr_word_valid & cp_wr_data.ready,
                        NextValue(wr_word_valid, 0),
                        If(wr_word_last,
                            clr_pw_chunk.eq(1),
                            NextValue(in_pw_drain_r, 0),
                            If(cp_pw_final,
                                NextState("WAIT_WR_DONE"),
                            ).Else(
                                NextState("PW_WAIT_CHUNK"),
                            ),
                        ),
                    ),

                    If(epi_source_valid & epi_source_ready,
                        Case(pack_chunk_idx, pack_chunk_cases),
                        If(pack_chunk_idx == (chunks_per_dma - 1),
                            NextValue(pack_chunk_idx, 0),
                            NextValue(wr_word_valid,  1),
                            NextValue(wr_word_last,   epi_source_last),
                        ).Else(
                            NextValue(pack_chunk_idx, pack_chunk_idx + 1),
                        ),
                    ),
                ),
            )

            # Standalone `LUT_ACT` streaming states.
            lut_pack_cases = {
                c: [
                    NextValue(wr_word_bytes[c * drain_lanes + d], lut_rds[d].dat_r)
                    for d in range(drain_lanes)
                ]
                for c in range(chunks_per_dma)
            }

            cp_fsm.act("LUT_WAIT_RDY",
                NextValue(stream_rem_beats, (self.k_len.storage >> dma_shift) * pw_rows),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(stream_rd_ready,
                    NextState("LUT_ISSUE_WR"),
                ),
            )

            cp_fsm.act("LUT_ISSUE_WR",
                cp_wr_cmd.valid.eq(1),
                cp_wr_cmd.base.eq(self.out_base.storage),
                cp_wr_cmd.row_bytes.eq(self.k_len.storage),
                cp_wr_cmd.num_rows.eq(pw_rows),
                cp_wr_cmd.row_stride.eq(self.out_row_stride.storage),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(cp_wr_cmd.ready,
                    NextValue(stream_word_valid, 0),
                    NextValue(stream_sub_idx,    0),
                    NextValue(wr_word_valid,     0),
                    NextValue(wr_word_last,      0),
                    NextState("LUT_STREAM_RUN"),
                ),
            )

            cp_fsm.act("LUT_STREAM_RUN",
                cp_rd_data_rdy.eq(~stream_word_valid),
                cp_wr_data.valid.eq(wr_word_valid),
                If(dma_err_r,
                    NextValue(wr_word_valid,     0),
                    NextValue(stream_word_valid, 0),
                    NextState("IDLE"),
                ).Else(
                    If(wr_word_valid & cp_wr_data.ready,
                        NextValue(wr_word_valid, 0),
                        If(wr_word_last,
                            NextState("WAIT_WR_DONE"),
                        ),
                    ),

                    If(~stream_word_valid & main_rd_data.valid & (stream_rem_beats != 0),
                        NextValue(stream_word_reg,   main_rd_data.data),
                        NextValue(stream_word_last,  stream_rem_beats == 1),
                        NextValue(stream_rem_beats,  stream_rem_beats - 1),
                        NextValue(stream_sub_idx,    0),
                        NextValue(stream_word_valid, 1),
                    ).Elif(stream_word_valid & (~wr_word_valid | cp_wr_data.ready),
                        Case(stream_sub_idx, lut_pack_cases),
                        If(stream_sub_idx == (chunks_per_dma - 1),
                            NextValue(stream_sub_idx,    0),
                            NextValue(stream_word_valid, 0),
                            NextValue(wr_word_valid,     1),
                            NextValue(wr_word_last,      stream_word_last),
                        ).Else(
                            NextValue(stream_sub_idx, stream_sub_idx + 1),
                        ),
                    ),
                ),
            )

        # Wait until BOTH TensorDMA write FIFO has physically drained AND `ld_fsm` is inactive.
        cp_fsm.act("WAIT_WR_DONE",
            If(dma_err_r,
                NextState("IDLE"),
            ).Elif(self.wr_done & ~ld_active_reg,
                cp_set_done.eq(1),
                NextState("IDLE"),
            ),
        )

        # Performance & Unhidden Stall Counters ----------------------------------------------------
        main_rd_stall = Signal()
        main_wr_stall = Signal()
        main_stall    = Signal()
        rd_grp_hdr_wait = ld_fsm.ongoing("LOAD_GRP_HDR") if (has_lowbit and lowbit_geom_ok) else 0
        if has_pointwise:
            rd_wait_states = (
                ld_fsm.ongoing("LOAD_EPI") |
                ld_fsm.ongoing("LOAD_LUT") |
                ld_fsm.ongoing("LOAD_ACT") |
                ld_fsm.ongoing("LOAD_W") |
                rd_grp_hdr_wait |
                ld_fsm.ongoing("PW_LOAD_SRC1") |
                ld_fsm.ongoing("PW_LOAD_SRC2") |
                (cp_fsm.ongoing("LUT_STREAM_RUN") & ~stream_word_valid & (stream_rem_beats != 0))
            )
        else:
            rd_wait_states = (
                ld_fsm.ongoing("LOAD_EPI") |
                ld_fsm.ongoing("LOAD_ACT") |
                ld_fsm.ongoing("LOAD_W") |
                rd_grp_hdr_wait
            )

        sp_rd_stall = self.spatial2d.rd_stall if has_spatial2d else 0
        tr_rd_stall = self.transpose.rd_stall if has_transformer else 0
        tr_wr_stall = self.transpose.wr_stall if has_transformer else 0
        self.comb += [
            main_rd_stall.eq(
                (ld_rd_cmd.valid & ~ld_rd_cmd.ready & ~ld_fsm.ongoing("LOAD_ACT")) |
                (rd_wait_states & ~main_rd_data.valid) |
                sp_rd_stall |
                tr_rd_stall
            ),
            main_wr_stall.eq(
                (cp_wr_cmd.valid & ~cp_wr_cmd.ready) |
                (cp_wr_data.valid & ~cp_wr_data.ready) |
                (cp_fsm.ongoing("WAIT_WR_DONE") & ~self.wr_done) |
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
            If(self.ctrl.fields.soft_reset,
                busy_reg.eq(0),
                active_dma_ops.eq(0),
                active_norm_op.eq(0),
                done_reg.eq(0),
                dma_err_reg.eq(0),
                cfg_err_reg.eq(0),
                perf_cyc_reg.eq(0),
                perf_stall_reg.eq(0),
                wr_word_valid.eq(0),
                in_gemm_drain_r.eq(0),
                *([in_pw_drain_r.eq(0)] if has_pointwise else []),
            ).Elif(abort_tile,
                busy_reg.eq(0),
                dma_err_reg.eq(1),
                done_reg.eq(1),
                wr_word_valid.eq(0),
                in_gemm_drain_r.eq(0),
                *([in_pw_drain_r.eq(0)] if has_pointwise else []),
            ).Elif(start_req,
                dma_err_reg.eq(0),
                perf_cyc_reg.eq(0),
                perf_stall_reg.eq(0),
                in_gemm_drain_r.eq(0),
                *([in_pw_drain_r.eq(0)] if has_pointwise else []),
                If(~cfg_ok,
                    busy_reg.eq(0),
                    cfg_err_reg.eq(1),
                    done_reg.eq(1),
                ).Else(
                    busy_reg.eq(1),
                    active_dma_ops.eq(is_dma_op),
                    active_norm_op.eq(is_norm_op),
                    cfg_err_reg.eq(0),
                    done_reg.eq(0),
                ),
            ).Elif(busy_reg,
                If(~active_dma_ops & ~active_norm_op & ld_set_cfg_err,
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
