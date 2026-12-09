#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteXNN v4 Phase 1A Hardware Contract Suite (Vivado `xvlog/xelab/xsim`).

Verifies all six Phase 1A hardware contracts end-to-end in cycle-accurate Vivado `xsim`:
  1. `>4GB` 48-bit physical `BASE_REG[0..6]` relocation (`0x1_0000_0000`, `0x2_8000_0000`),
     cross-4GB carry boundaries (`0x0_FFFF_8000 + 0x10000 -> 0x1_0000_8000`, `CommandRing`
     straddling `0x1_0000_0000`, and multi-row `row_stride` stepping across `4GB` inside
     `GEMM`, `PointwiseEngine`, `DMA2DOpEngine`, `NormReduceEngine`, and `TileTransposeUnit`),
     plus hardware `dma_err` guards on `BASE_REG[63:48] != 0`, 48-bit addition carry overflow,
     and connected `LiteDRAMNativePort.address_width` out-of-bounds accesses.
  2. `AddrSpaceID = 7` (`ONCHIP`) 64 KiB synchronous Block RAM scratchpad routing (`>4GB` DRAM
     -> `SpaceID=7` BRAM -> `>4GB` DRAM), immediate `dma_err` when `onchip_arena_bytes == 0`
     receives `SpaceID=7`, and zero `LITEXNN_ONCHIP_DMA_FLAG` (`0x80000000`) residue in code.
  3. Strict `op_mode` pointer-vs-scalar gating: `SPATIAL2D` `in2_base = (ow_start << 16) | c_blocks`
     and `ELEMWISE_ADD / ELEMWISE_MUL / BMM_DYN` `FUSED_LUT` `in2_stride` are never relocated or
     overflow-faulted when `BASE_REG[in2_space]` / `BASE_REG[lut_space]` hold `>4GB` values.
  4. Decoupled `REUSE_LUT` (`quant_cfg[27]`) vs `SPATIAL2D` `kh = 9` (`window_cfg[31] == 1`):
     `kh = 9` with `FUSED_LUT = 0` never triggers LUT, and `SPATIAL2D` with `FUSED_LUT = 1` +
     `quant_cfg[27] = 1` reuses resident 256B LUT across tiles at 0-ULP.
  5. Asynchronous dual-clock (`133.33 MHz cd_npu` `7.5 ns` <-> `100 MHz cd_sys` `10.0 ns` +
     `LiteDRAMNativePortCDC` + `_EngineCDCBridge`) in-flight read drain recovery on `soft_reset`
     and `cmdq_abort`, followed immediately by multi-tile `>4GB` + `SpaceID=7` inference at 0-ULP.
  6. `TensorDMA` stall-without-progress watchdog (`dma_timeout_cycles` -> `status.dma_timeout &
     status.dma_err`), handshake recovery + `soft_reset`, and immediate 0-ULP post-recovery run.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

import numpy as np
from migen import Cat, ClockDomain, Constant, If, Module, Mux, Signal
from migen.fhdl import verilog
from litex.gen import LiteXModule
from litedram.common import LiteDRAMNativePort
from litedram.frontend.adapter import LiteDRAMNativePortCDC

from litexnn.common import (
    AddrSpaceID,
    ChannelEpilogue,
    DMAOpSubMode,
    DType,
    HWFeature,
    HWOpMode,
    HWTileDesc,
    HardwareConfig,
    LITEXNN_DMA_TIMEOUT_DEFAULT,
    compute_norm_epilogue_params,
    pack_addr_space_cfg,
    pack_norm_epilogue_records,
    quantize_multiplier,
)
from litexnn.compiler.lowering import (
    pack_depthwise_weights_to_tiles,
    pack_spatial_im2col_weights_to_tiles,
    pack_weights_nhwc_to_tiles,
)
from litexnn.core.engine import TileEngine
from litexnn.frontend.dma import TensorDMA
from litexnn.soc.integration import LiteXNNCore
from test.harness import (
    LITEXNN_OK,
    AlignedBuffer,
    CTileDesc,
    HostCSWRuntime,
    VIVADO_BIN,
    is_vivado_xsim_available,
    pack_flags_word,
    pack_pad_zp,
    pack_quant_word,
    pack_win_cfg,
)


_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORK_ROOT = Path("/tmp/opencode/litexnn/phase1a_verify")


# RTL Wrappers for Vivado `xsim`Elaboration --------------------------------------------------------

class _Phase1ASyncAddr64DUT(LiteXModule):
    """48-bit `TileEngine(FULL, 64 KiB OnChip)` + `32-bit` word (`64 GiB`) `TensorDMA` + `0 KiB` guard."""

    def __init__(self) -> None:
        cfg_64k = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=65536)
        cfg_0k  = HardwareConfig(features=HWFeature.CORE_BASE, onchip_arena_bytes=0)
        self.cfg_64k = cfg_64k

        # 32-bit 128b-word NativePort -> 36-bit (64 GiB) physical DRAM capacity (< 48-bit relocator).
        self.rd_port = rd_p = LiteDRAMNativePort("read",  address_width=32, data_width=128)
        self.wr_port = wr_p = LiteDRAMNativePort("write", address_width=32, data_width=128)
        self.eng     = eng  = TileEngine(cfg_64k, cmdq_depth=32)
        self.dma     = dma  = TensorDMA(
            rd_port=rd_p, wr_port=wr_p, fifo_depth=32,
            onchip_arena_bytes=65536, phys_addr_bits=cfg_64k.phys_addr_width,
        )

        # Companion `onchip_arena_bytes == 0` engine verifying Contract 2 `SpaceID=7` rejection.
        self.rd0_port = rd0 = LiteDRAMNativePort("read",  address_width=16, data_width=128)
        self.wr0_port = wr0 = LiteDRAMNativePort("write", address_width=16, data_width=128)
        self.eng0     = eng0 = TileEngine(cfg_0k, cmdq_depth=4)
        self.dma0     = dma0 = TensorDMA(
            rd_port=rd0, wr_port=wr0, fifo_depth=16,
            onchip_arena_bytes=0, phys_addr_bits=cfg_0k.phys_addr_width,
        )

        self.cmd_start        = Signal()
        self.cmd_soft_reset   = Signal()
        self.cfg_words        = [Signal(32, name=f"cfg_w{i}") for i in range(16)]
        self.base_lo          = [Signal(32, name=f"base_lo_{s}") for s in range(8)]
        self.base_hi          = [Signal(32, name=f"base_hi_{s}") for s in range(8)]
        self.cfg_dma_timeout  = Signal(32, reset=LITEXNN_DMA_TIMEOUT_DEFAULT)

        self.cmdq_start       = Signal()
        self.cmdq_abort       = Signal()
        self.cmdq_base_lo     = Signal(32)
        self.cmdq_base_hi     = Signal(32)
        self.cmdq_count       = Signal(32)

        self.sts_busy         = Signal()
        self.sts_done         = Signal()
        self.sts_dma_err      = Signal()
        self.sts_cfg_err      = Signal()
        self.sts_dma_timeout  = Signal()
        self.sts_draining     = Signal()
        self.sts_inflight     = Signal(16)

        self.sts_cmdq_busy    = Signal()
        self.sts_cmdq_done    = Signal()
        self.sts_cmdq_err     = Signal()
        self.sts_cmdq_dma_err = Signal()
        self.sts_cmdq_cfg_err = Signal()
        self.sts_cmdq_timeout = Signal()
        self.sts_cmdq_comp    = Signal(32)
        self.sts_cmdq_eidx    = Signal(32)

        self.rd_cmd_valid     = Signal()
        self.rd_cmd_ready     = Signal()
        self.rd_cmd_addr      = Signal(32)
        self.rd_rdata_valid   = Signal()
        self.rd_rdata_ready   = Signal()
        self.rd_rdata_data    = Signal(128)
        self.wr_cmd_valid     = Signal()
        self.wr_cmd_ready     = Signal()
        self.wr_cmd_addr      = Signal(32)
        self.wr_wdata_valid   = Signal()
        self.wr_wdata_ready   = Signal()
        self.wr_wdata_we      = Signal(16)
        self.wr_wdata_data    = Signal(128)

        # `onchip_arena_bytes == 0` guard IOs.
        self.z_start          = Signal()
        self.z_soft_reset     = Signal()
        self.z_flags          = Signal(32)
        self.z_k_len          = Signal(32)
        self.z_in_stride      = Signal(32)
        self.z_out_stride     = Signal(32)
        self.z_addr_space     = Signal(32)
        self.z_busy           = Signal()
        self.z_done           = Signal()
        self.z_dma_err        = Signal()
        self.z_cfg_err        = Signal()
        self.z_ext_cmd_seen   = Signal()

        # # #

        fl = self.cfg_words[0]
        qt = self.cfg_words[8]
        hi_bits = cfg_64k.phys_addr_width - 32

        q_wptr_tb  = Signal(32)
        q_start_rp = Signal(32)
        q_base64_r = Signal(64)
        q_order_r  = Signal(8, reset=16)
        q_armed_r  = Signal()
        self.sync += [
            If(self.cmd_soft_reset | self.cmdq_abort,
                q_wptr_tb.eq(0),
                q_start_rp.eq(0),
                q_armed_r.eq(0),
                q_order_r.eq(16),
            ).Elif(self.cmdq_start,
                q_armed_r.eq(1),
                q_start_rp.eq(eng.cmdq_rptr_o),
                q_base64_r.eq(
                    Cat(self.cmdq_base_lo, self.cmdq_base_hi) -
                    Cat(Constant(0, 6), eng.cmdq_rptr_o[:16], Constant(0, 42))
                ),
                If(self.cmdq_count == 0,
                    q_order_r.eq(0),
                    q_wptr_tb.eq(eng.cmdq_rptr_o + 1),
                ).Else(
                    q_order_r.eq(16),
                    q_wptr_tb.eq(eng.cmdq_rptr_o + self.cmdq_count),
                ),
            ),
        ]

        self.comb += [
            dma.connect_engine(eng),
            eng.ctrl.fields.start.eq(self.cmd_start),
            eng.ctrl.fields.soft_reset.eq(self.cmd_soft_reset),
            eng.dma_timeout_cycles.storage.eq(self.cfg_dma_timeout),

            eng.flags.storage.eq(fl),
            eng.flags.fields.accum_init.eq(fl[0]),
            eng.flags.fields.accum_out.eq(fl[1]),
            eng.flags.fields.per_channel.eq(fl[2]),
            eng.flags.fields.op_mode.eq(fl[3:8]),
            eng.flags.fields.in_dtype.eq(fl[8:12]),
            eng.flags.fields.w_dtype.eq(fl[12:16]),
            eng.flags.fields.m_valid.eq(fl[16:24]),
            eng.flags.fields.out_dtype.eq(fl[24:28]),
            eng.flags.fields.fused_lut.eq(fl[28]),
            eng.flags.fields.asym_w_zp.eq(fl[29]),
            eng.flags.fields.modifier_flag.eq(fl[30]),
            eng.flags.fields.spatial_im2col.eq(fl[31]),

            eng.in_base.storage.eq(self.cfg_words[1]),
            eng.weight_base.storage.eq(self.cfg_words[2]),
            eng.epi_base.storage.eq(self.cfg_words[3]),
            eng.out_base.storage.eq(self.cfg_words[4]),
            eng.in_row_stride.storage.eq(self.cfg_words[5]),
            eng.out_row_stride.storage.eq(self.cfg_words[6]),
            eng.k_len.storage.eq(self.cfg_words[7]),

            eng.quant_cfg.storage.eq(qt),
            eng.quant_cfg.fields.out_zp.eq(qt[0:8]),
            eng.quant_cfg.fields.clamp_min.eq(qt[8:16]),
            eng.quant_cfg.fields.clamp_max.eq(qt[16:24]),
            eng.quant_cfg.fields.reuse_epi.eq(qt[24]),
            eng.quant_cfg.fields.sp_cache_reset.eq(qt[25]),
            eng.quant_cfg.fields.tile_blocked_in.eq(qt[26]),
            eng.quant_cfg.fields.reuse_lut.eq(qt[27]),

            eng.in2_base.storage.eq(self.cfg_words[9]),
            eng.in2_stride.storage.eq(self.cfg_words[10]),
            eng.spatial_cfg.storage.eq(self.cfg_words[11]),
            eng.window_cfg.storage.eq(self.cfg_words[12]),
            eng.pad_zp_cfg.storage.eq(self.cfg_words[13]),
            eng.tile_coord.storage.eq(self.cfg_words[14]),
            eng.addr_space_cfg.storage.eq(self.cfg_words[15]),
            *[eng.base_reg_pairs[s][0].storage.eq(self.base_lo[s]) for s in range(8)],
            *[eng.base_reg_pairs[s][1].storage.eq(self.base_hi[s]) for s in range(8)],

            eng.cmdq_abort_i.eq(self.cmdq_abort),
            eng.cmdq_ring_base_i.eq(q_base64_r[:32 + hi_bits]),
            eng.cmdq_ring_base_ovf_i.eq(q_base64_r[32 + hi_bits : 64] != 0),
            eng.cmdq_ring_order_i.eq(q_order_r),
            eng.cmdq_wptr_i.eq(q_wptr_tb),

            self.sts_busy.eq(eng.status.fields.busy),
            self.sts_done.eq(eng.status.fields.done),
            self.sts_dma_err.eq(eng.status.fields.dma_err),
            self.sts_cfg_err.eq(eng.status.fields.cfg_err),
            self.sts_dma_timeout.eq(eng.status.fields.dma_timeout),
            self.sts_draining.eq(dma.draining),
            self.sts_inflight.eq(dma.rd_inflight_beats),

            self.sts_cmdq_busy.eq(eng.cmdq_busy_o),
            self.sts_cmdq_done.eq(q_armed_r & ~eng.cmdq_busy_o & (eng.cmdq_idle_o | eng.cmdq_err_o)),
            self.sts_cmdq_err.eq(eng.cmdq_err_o),
            self.sts_cmdq_dma_err.eq(eng.cmdq_dma_err_o),
            self.sts_cmdq_cfg_err.eq(eng.cmdq_cfg_err_o),
            self.sts_cmdq_timeout.eq(eng.cmdq_dma_timeout_o),
            self.sts_cmdq_comp.eq(eng.cmdq_rptr_o - q_start_rp),
            self.sts_cmdq_eidx.eq(eng.cmdq_err_idx_o - q_start_rp),

            self.rd_cmd_valid.eq(rd_p.cmd.valid),
            rd_p.cmd.ready.eq(self.rd_cmd_ready),
            self.rd_cmd_addr.eq(rd_p.cmd.addr),
            rd_p.rdata.valid.eq(self.rd_rdata_valid),
            self.rd_rdata_ready.eq(rd_p.rdata.ready),
            rd_p.rdata.data.eq(self.rd_rdata_data),

            self.wr_cmd_valid.eq(wr_p.cmd.valid),
            wr_p.cmd.ready.eq(self.wr_cmd_ready),
            self.wr_cmd_addr.eq(wr_p.cmd.addr),
            self.wr_wdata_valid.eq(wr_p.wdata.valid),
            wr_p.wdata.ready.eq(self.wr_wdata_ready),
            self.wr_wdata_we.eq(wr_p.wdata.we),
            self.wr_wdata_data.eq(wr_p.wdata.data),
        ]

        # Wire companion `0 KiB` engine (`rd0` returns immediate zero data when non-onchip).
        zfl = self.z_flags
        rd0_pend = Signal()
        self.sync += [
            If(self.z_soft_reset,
                rd0_pend.eq(0),
                self.z_ext_cmd_seen.eq(0),
            ).Else(
                rd0_pend.eq(rd0.cmd.valid & rd0.cmd.ready),
                If((rd0.cmd.valid & rd0.cmd.ready) | (wr0.cmd.valid & wr0.cmd.ready),
                    self.z_ext_cmd_seen.eq(1),
                ),
            ),
        ]
        self.comb += [
            dma0.connect_engine(eng0),
            eng0.ctrl.fields.start.eq(self.z_start),
            eng0.ctrl.fields.soft_reset.eq(self.z_soft_reset),
            eng0.flags.storage.eq(zfl),
            eng0.flags.fields.accum_init.eq(zfl[0]),
            eng0.flags.fields.accum_out.eq(zfl[1]),
            eng0.flags.fields.per_channel.eq(zfl[2]),
            eng0.flags.fields.op_mode.eq(zfl[3:8]),
            eng0.flags.fields.in_dtype.eq(zfl[8:12]),
            eng0.flags.fields.w_dtype.eq(zfl[12:16]),
            eng0.flags.fields.m_valid.eq(zfl[16:24]),
            eng0.flags.fields.out_dtype.eq(zfl[24:28]),
            eng0.in_row_stride.storage.eq(self.z_in_stride),
            eng0.out_row_stride.storage.eq(self.z_out_stride),
            eng0.k_len.storage.eq(self.z_k_len),
            eng0.quant_cfg.fields.clamp_min.eq(0x80),
            eng0.quant_cfg.fields.clamp_max.eq(0x7F),
            eng0.addr_space_cfg.storage.eq(self.z_addr_space),
            self.z_busy.eq(eng0.status.fields.busy),
            self.z_done.eq(eng0.status.fields.done),
            self.z_dma_err.eq(eng0.status.fields.dma_err),
            self.z_cfg_err.eq(eng0.status.fields.cfg_err),
            rd0.cmd.ready.eq(1),
            rd0.rdata.valid.eq(rd0_pend),
            rd0.rdata.data.eq(0),
            wr0.cmd.ready.eq(1),
            wr0.wdata.ready.eq(1),
        ]

    def ios(self) -> set:
        return {
            self.cmd_start, self.cmd_soft_reset, *self.cfg_words,
            *self.base_lo, *self.base_hi, self.cfg_dma_timeout,
            self.cmdq_start, self.cmdq_abort, self.cmdq_base_lo, self.cmdq_base_hi, self.cmdq_count,
            self.sts_busy, self.sts_done, self.sts_dma_err, self.sts_cfg_err,
            self.sts_dma_timeout, self.sts_draining, self.sts_inflight,
            self.sts_cmdq_busy, self.sts_cmdq_done, self.sts_cmdq_err,
            self.sts_cmdq_dma_err, self.sts_cmdq_cfg_err, self.sts_cmdq_timeout,
            self.sts_cmdq_comp, self.sts_cmdq_eidx,
            self.rd_cmd_valid, self.rd_cmd_ready, self.rd_cmd_addr,
            self.rd_rdata_valid, self.rd_rdata_ready, self.rd_rdata_data,
            self.wr_cmd_valid, self.wr_cmd_ready, self.wr_cmd_addr,
            self.wr_wdata_valid, self.wr_wdata_ready, self.wr_wdata_we, self.wr_wdata_data,
            self.z_start, self.z_soft_reset, self.z_flags, self.z_k_len,
            self.z_in_stride, self.z_out_stride, self.z_addr_space,
            self.z_busy, self.z_done, self.z_dma_err, self.z_cfg_err, self.z_ext_cmd_seen,
        }


class _Phase1AAsyncDualClockDUT(Module):
    """Asynchronous `133.33 MHz cd_npu <-> 100 MHz cd_sys` `LiteXNNCore` + `LiteDRAMNativePortCDC`."""

    def __init__(self) -> None:
        self.clock_domains.cd_sys = ClockDomain("sys")
        self.clock_domains.cd_npu = ClockDomain("npu")
        cfg = HardwareConfig(features=HWFeature.CNN, onchip_arena_bytes=65536)
        self.cfg = cfg

        self.npu_rd = LiteDRAMNativePort("read",  address_width=32, data_width=128, clock_domain="npu")
        self.npu_wr = LiteDRAMNativePort("write", address_width=32, data_width=128, clock_domain="npu")
        self.sys_rd = LiteDRAMNativePort("read",  address_width=32, data_width=128, clock_domain="sys")
        self.sys_wr = LiteDRAMNativePort("write", address_width=32, data_width=128, clock_domain="sys")

        self.submodules.rd_cdc = LiteDRAMNativePortCDC(
            self.npu_rd, self.sys_rd, cmd_depth=32, wdata_depth=32, rdata_depth=64,
        )
        self.submodules.wr_cdc = LiteDRAMNativePortCDC(
            self.npu_wr, self.sys_wr, cmd_depth=32, wdata_depth=32, rdata_depth=64,
        )
        self.submodules.core = core = LiteXNNCore(
            cfg=cfg,
            rd_port=self.npu_rd,
            wr_port=self.npu_wr,
            sys_wr_port=self.sys_wr,
            fifo_depth=32,
            clock_domain="npu",
        )

        # `cd_sys` CSR interface signals.
        self.cmd_start        = Signal()
        self.cmd_soft_reset   = Signal()
        self.cfg_words        = [Signal(32, name=f"acfg_w{i}") for i in range(16)]
        self.base_lo          = [Signal(32, name=f"abase_lo_{s}") for s in range(8)]
        self.base_hi          = [Signal(32, name=f"abase_hi_{s}") for s in range(8)]
        self.cfg_dma_timeout  = Signal(32, reset=LITEXNN_DMA_TIMEOUT_DEFAULT)

        self.cmdq_start       = Signal()
        self.cmdq_abort       = Signal()
        self.cmdq_base_lo     = Signal(32)
        self.cmdq_base_hi     = Signal(32)
        self.cmdq_count       = Signal(32)

        self.sts_busy         = Signal()
        self.sts_done         = Signal()
        self.sts_dma_err      = Signal()
        self.sts_cfg_err      = Signal()
        self.sts_dma_timeout  = Signal()
        self.sts_cmdq_busy    = Signal()
        self.sts_cmdq_done    = Signal()
        self.sts_cmdq_err     = Signal()
        self.sts_cmdq_dma_err = Signal()
        self.sts_cmdq_comp    = Signal(32)

        # White-box `cd_npu` drain observability signals for testbench assertions.
        self.npu_draining     = Signal()
        self.npu_inflight     = Signal(16)

        # `cd_sys` DRAM NativePort signals.
        self.rd_cmd_valid     = Signal()
        self.rd_cmd_ready     = Signal()
        self.rd_cmd_addr      = Signal(32)
        self.rd_rdata_valid   = Signal()
        self.rd_rdata_ready   = Signal()
        self.rd_rdata_data    = Signal(128)
        self.wr_cmd_valid     = Signal()
        self.wr_cmd_ready     = Signal()
        self.wr_cmd_addr      = Signal(32)
        self.wr_wdata_valid   = Signal()
        self.wr_wdata_ready   = Signal()
        self.wr_wdata_we      = Signal(16)
        self.wr_wdata_data    = Signal(128)

        eng = core.engine
        fl  = self.cfg_words[0]
        qt  = self.cfg_words[8]

        aq_wptr_tb  = Signal(32)
        aq_start_rp = Signal(32)
        aq_base64_r = Signal(64)
        aq_order_r  = Signal(32, reset=16)
        aq_armed_r  = Signal()
        self.sync += [
            If(self.cmd_soft_reset | self.cmdq_abort,
                aq_wptr_tb.eq(0),
                aq_start_rp.eq(0),
                aq_armed_r.eq(0),
                aq_order_r.eq(16),
            ).Elif(self.cmdq_start,
                aq_armed_r.eq(1),
                aq_start_rp.eq(core.cmdq.rptr.status),
                aq_base64_r.eq(
                    Cat(self.cmdq_base_lo, self.cmdq_base_hi) -
                    Cat(Constant(0, 6), core.cmdq.rptr.status[:16], Constant(0, 42))
                ),
                aq_order_r.eq(Mux(self.cmdq_count == 0, Constant(0, 32), Constant(16, 32))),
                aq_wptr_tb.eq(
                    core.cmdq.rptr.status +
                    Mux(self.cmdq_count == 0, Constant(1, 32), self.cmdq_count)
                ),
            ),
        ]

        self.comb += [
            eng.ctrl.fields.start.eq(self.cmd_start),
            eng.ctrl.fields.soft_reset.eq(self.cmd_soft_reset),
            eng.dma_timeout_cycles.storage.eq(self.cfg_dma_timeout),

            eng.flags.storage.eq(fl),
            eng.flags.fields.accum_init.eq(fl[0]),
            eng.flags.fields.accum_out.eq(fl[1]),
            eng.flags.fields.per_channel.eq(fl[2]),
            eng.flags.fields.op_mode.eq(fl[3:8]),
            eng.flags.fields.in_dtype.eq(fl[8:12]),
            eng.flags.fields.w_dtype.eq(fl[12:16]),
            eng.flags.fields.m_valid.eq(fl[16:24]),
            eng.flags.fields.out_dtype.eq(fl[24:28]),
            eng.flags.fields.fused_lut.eq(fl[28]),
            eng.flags.fields.asym_w_zp.eq(fl[29]),
            eng.flags.fields.modifier_flag.eq(fl[30]),
            eng.flags.fields.spatial_im2col.eq(fl[31]),

            eng.in_base.storage.eq(self.cfg_words[1]),
            eng.weight_base.storage.eq(self.cfg_words[2]),
            eng.epi_base.storage.eq(self.cfg_words[3]),
            eng.out_base.storage.eq(self.cfg_words[4]),
            eng.in_row_stride.storage.eq(self.cfg_words[5]),
            eng.out_row_stride.storage.eq(self.cfg_words[6]),
            eng.k_len.storage.eq(self.cfg_words[7]),

            eng.quant_cfg.storage.eq(qt),
            eng.quant_cfg.fields.out_zp.eq(qt[0:8]),
            eng.quant_cfg.fields.clamp_min.eq(qt[8:16]),
            eng.quant_cfg.fields.clamp_max.eq(qt[16:24]),
            eng.quant_cfg.fields.reuse_epi.eq(qt[24]),
            eng.quant_cfg.fields.sp_cache_reset.eq(qt[25]),
            eng.quant_cfg.fields.tile_blocked_in.eq(qt[26]),
            eng.quant_cfg.fields.reuse_lut.eq(qt[27]),

            eng.in2_base.storage.eq(self.cfg_words[9]),
            eng.in2_stride.storage.eq(self.cfg_words[10]),
            eng.spatial_cfg.storage.eq(self.cfg_words[11]),
            eng.window_cfg.storage.eq(self.cfg_words[12]),
            eng.pad_zp_cfg.storage.eq(self.cfg_words[13]),
            eng.tile_coord.storage.eq(self.cfg_words[14]),
            eng.addr_space_cfg.storage.eq(self.cfg_words[15]),
            *[eng.base_reg_pairs[s][0].storage.eq(self.base_lo[s]) for s in range(8)],
            *[eng.base_reg_pairs[s][1].storage.eq(self.base_hi[s]) for s in range(8)],

            core.cmdq.ctrl.fields.abort.eq(self.cmdq_abort),
            core.cmdq.ring_base_lo.storage.eq(aq_base64_r[:32]),
            core.cmdq.ring_base_hi.storage.eq(aq_base64_r[32:64]),
            core.cmdq.ring_order.storage.eq(aq_order_r),
            core.cmdq.wptr.storage.eq(aq_wptr_tb),

            self.sts_busy.eq(eng.status.fields.busy),
            self.sts_done.eq(eng.status.fields.done),
            self.sts_dma_err.eq(eng.status.fields.dma_err),
            self.sts_cfg_err.eq(eng.status.fields.cfg_err),
            self.sts_dma_timeout.eq(eng.status.fields.dma_timeout),
            self.sts_cmdq_busy.eq(core.cmdq.status.fields.busy),
            self.sts_cmdq_done.eq(aq_armed_r & ~core.cmdq.status.fields.busy & (core.cmdq.status.fields.idle | core.cmdq.status.fields.err)),
            self.sts_cmdq_err.eq(core.cmdq.status.fields.err),
            self.sts_cmdq_dma_err.eq(core.cmdq.status.fields.dma_err),
            self.sts_cmdq_comp.eq(core.cmdq.rptr.status - aq_start_rp),

            self.npu_draining.eq(core.dma.draining),
            self.npu_inflight.eq(core.dma.rd_inflight_beats),

            self.rd_cmd_valid.eq(self.sys_rd.cmd.valid),
            self.sys_rd.cmd.ready.eq(self.rd_cmd_ready),
            self.rd_cmd_addr.eq(self.sys_rd.cmd.addr),
            self.sys_rd.rdata.valid.eq(self.rd_rdata_valid),
            self.rd_rdata_ready.eq(self.sys_rd.rdata.ready),
            self.sys_rd.rdata.data.eq(self.rd_rdata_data),

            self.wr_cmd_valid.eq(self.sys_wr.cmd.valid),
            self.sys_wr.cmd.ready.eq(self.wr_cmd_ready),
            self.wr_cmd_addr.eq(self.sys_wr.cmd.addr),
            self.wr_wdata_valid.eq(self.sys_wr.wdata.valid),
            self.sys_wr.wdata.ready.eq(self.wr_wdata_ready),
            self.wr_wdata_we.eq(self.sys_wr.wdata.we),
            self.wr_wdata_data.eq(self.sys_wr.wdata.data),
        ]

    def ios(self) -> set:
        return {
            self.cd_sys.clk, self.cd_sys.rst, self.cd_npu.clk, self.cd_npu.rst,
            self.cmd_start, self.cmd_soft_reset, *self.cfg_words,
            *self.base_lo, *self.base_hi, self.cfg_dma_timeout,
            self.cmdq_start, self.cmdq_abort, self.cmdq_base_lo, self.cmdq_base_hi, self.cmdq_count,
            self.sts_busy, self.sts_done, self.sts_dma_err, self.sts_cfg_err, self.sts_dma_timeout,
            self.sts_cmdq_busy, self.sts_cmdq_done, self.sts_cmdq_err,
            self.sts_cmdq_dma_err, self.sts_cmdq_comp,
            self.npu_draining, self.npu_inflight,
            self.rd_cmd_valid, self.rd_cmd_ready, self.rd_cmd_addr,
            self.rd_rdata_valid, self.rd_rdata_ready, self.rd_rdata_data,
            self.wr_cmd_valid, self.wr_cmd_ready, self.wr_cmd_addr,
            self.wr_wdata_valid, self.wr_wdata_ready, self.wr_wdata_we, self.wr_wdata_data,
        }


# Sparse 64-Bit Physical Memory Staging Helpers ----------------------------------------------------

class _SparseDRAMImage:
    """Sparse 16-byte-aligned 64-bit physical DRAM image emitted/parsed as `(word_addr, hex128)` lines."""

    def __init__(self) -> None:
        self.words: dict[int, bytearray] = {}

    def write_bytes(self, phys_byte_addr: int, payload: bytes | bytearray) -> None:
        raw = bytes(payload)
        for off, bval in enumerate(raw):
            addr = phys_byte_addr + off
            widx = addr >> 4
            lane = addr & 0xF
            slot = self.words.get(widx)
            if slot is None:
                slot = bytearray(16)
                self.words[widx] = slot
            slot[lane] = bval

    def read_bytes(self, phys_byte_addr: int, length: int) -> bytes:
        out = bytearray(length)
        for off in range(length):
            addr = phys_byte_addr + off
            slot = self.words.get(addr >> 4)
            if slot is not None:
                out[off] = slot[addr & 0xF]
        return bytes(out)

    def dump_init_file(self, path: Path) -> None:
        lines = []
        for widx in sorted(self.words.keys()):
            val128 = int.from_bytes(self.words[widx], "little")
            lines.append(f"{widx:016x} {val128:032x}")
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    @classmethod
    def load_dump_file(cls, path: Path) -> "_SparseDRAMImage":
        img = cls()
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            w_hex, d_hex = line.split()
            widx = int(w_hex, 16)
            val  = int(d_hex, 16)
            img.words[widx] = bytearray(val.to_bytes(16, "little"))
        return img


def _vivado_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = f"{VIVADO_BIN}:/root/conda_envs/litexR1/bin:{env.get('PATH', '')}"
    if os.path.isdir("/usr/lib/x86_64-linux-gnu"):
        env["LIBRARY_PATH"] = f"/usr/lib/x86_64-linux-gnu:{env.get('LIBRARY_PATH', '')}".rstrip(":")
    return env


def _run_vivado_cmd(cmd: list[str], cwd: Path) -> str:
    proc = subprocess.run(cmd, cwd=str(cwd), env=_vivado_env(), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Vivado command failed ({' '.join(cmd)}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout + proc.stderr


# Sparse 64-Bit SystemVerilog DRAM Slave Model -----------------------------------------------------

_SV_SPARSE_DRAM_MODULE = r"""
module sparse_dram_64b (
    input  wire         clk,
    input  wire         rst,
    input  wire         freeze_cmd,
    input  wire         freeze_rdata,
    input  wire         poison_rdata,
    input  wire [31:0]  seed_in,
    input  wire         rd_cmd_valid,
    output wire         rd_cmd_ready,
    input  wire [31:0]  rd_cmd_addr,
    output reg          rd_rdata_valid,
    input  wire         rd_rdata_ready,
    output reg  [127:0] rd_rdata_data,
    input  wire         wr_cmd_valid,
    output wire         wr_cmd_ready,
    input  wire [31:0]  wr_cmd_addr,
    input  wire         wr_wdata_valid,
    output wire         wr_wdata_ready,
    input  wire [15:0]  wr_wdata_we,
    input  wire [127:0] wr_wdata_data,
    output reg  [31:0]  inflight_q_cnt,
    output reg  [31:0]  total_rd_cmds,
    output reg  [31:0]  total_rd_rets
);
    bit [127:0] mem [longint unsigned];

    reg [31:0] rd_q [0:255];
    reg [3:0]  rd_l [0:255];
    reg [31:0] wr_q [0:255];
    integer rh = 0, rt = 0, rc = 0;
    integer wh = 0, wt = 0, wc = 0;
    integer k;
    reg [31:0] lfsr = 32'hA5A5_2026;

    assign rd_cmd_ready   = (!freeze_cmd) && (rc < 240) && (lfsr[2] | lfsr[0]);
    assign wr_cmd_ready   = (!freeze_cmd) && (wc < 240) && (lfsr[3] | lfsr[1]);
    assign wr_wdata_ready = (!freeze_cmd) && (wc > 0)   && (lfsr[4] | lfsr[0]);

    wire rd_ret_fire = rd_rdata_valid && rd_rdata_ready;
    wire can_pop_rd  = (!freeze_rdata) && (rc > 0) && (rd_l[rh] == 0) &&
                       (!rd_rdata_valid || rd_rdata_ready) && (lfsr[5] | lfsr[1]);
    wire rd_cmd_fire = rd_cmd_valid && rd_cmd_ready;

    always @(posedge clk) begin
        if (rst) begin
            rd_rdata_valid <= 1'b0;
            rd_rdata_data  <= 128'd0;
            inflight_q_cnt <= 32'd0;
            total_rd_cmds  <= 32'd0;
            total_rd_rets  <= 32'd0;
            rh <= 0; rt <= 0; rc <= 0;
            wh <= 0; wt <= 0; wc <= 0;
            lfsr <= (seed_in != 32'd0) ? seed_in : 32'hA5A5_2026;
        end else begin
            lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
            if (rd_ret_fire)
                total_rd_rets <= total_rd_rets + 32'd1;

            if (!freeze_rdata) begin
                for (k = 0; k < rc; k = k + 1)
                    if (rd_l[(rh + k) % 256] > 0)
                        rd_l[(rh + k) % 256] <= rd_l[(rh + k) % 256] - 4'd1;
            end

            if (can_pop_rd) begin
                longint unsigned widx;
                widx = longint'(rd_q[rh]);
                rd_rdata_valid <= 1'b1;
                if (poison_rdata)
                    rd_rdata_data <= 128'hDEAD_BEEF_CAFE_F00D_BAD0_C0DE_7777_9999;
                else if (mem.exists(widx))
                    rd_rdata_data <= mem[widx];
                else
                    rd_rdata_data <= 128'd0;
                rh <= (rh + 1) % 256;
            end else if (rd_ret_fire) begin
                rd_rdata_valid <= 1'b0;
            end

            if (rd_cmd_fire) begin
                rd_q[rt] <= rd_cmd_addr;
                rd_l[rt] <= 4'd1 + lfsr[7:6];
                rt <= (rt + 1) % 256;
                total_rd_cmds <= total_rd_cmds + 32'd1;
            end

            case ({rd_cmd_fire, can_pop_rd})
                2'b10: rc <= rc + 1;
                2'b01: rc <= rc - 1;
                default: ;
            endcase
            inflight_q_cnt <= rc + (rd_rdata_valid ? 32'd1 : 32'd0);

            if (wr_cmd_valid && wr_cmd_ready) begin
                wr_q[wt] <= wr_cmd_addr;
                wt <= (wt + 1) % 256;
            end
            if (wr_wdata_valid && wr_wdata_ready) begin
                longint unsigned ww;
                bit [127:0] cur_w;
                ww = longint'(wr_q[wh]);
                cur_w = mem.exists(ww) ? mem[ww] : 128'd0;
                for (k = 0; k < 16; k = k + 1)
                    if (wr_wdata_we[k])
                        cur_w[k*8 +: 8] = wr_wdata_data[k*8 +: 8];
                mem[ww] = cur_w;
                wh <= (wh + 1) % 256;
            end
            case ({wr_cmd_valid && wr_cmd_ready, wr_wdata_valid && wr_wdata_ready})
                2'b10: wc <= wc + 1;
                2'b01: wc <= wc - 1;
                default: ;
            endcase
        end
    end
endmodule
"""


# Test Case Implementation -------------------------------------------------------------------------

class TestV4Phase1AAddr64AndDrain(unittest.TestCase):
    """Vivado `xsim` hardware verification suite for LiteXNN v4 Step 1 Phase 1A."""

    @classmethod
    def setUpClass(cls) -> None:
        _WORK_ROOT.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(dir=_WORK_ROOT, prefix="xsim_phase1a_")
        cls.work_dir = Path(cls._tmp.name)
        cls.c_sw = HostCSWRuntime(cls.work_dir / "c_sw")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_00_zero_legacy_onchip_flag_residue_in_codebase(self) -> None:
        """Verify zero `LITEXNN_ONCHIP_DMA_FLAG` or `0x80000000` OnChip DMA bit residue in code."""
        offenders: list[str] = []
        flag_pat = re.compile(r"\b(LITEXNN_ONCHIP_DMA_FLAG|is_onchip_arena_offset)\b")
        hex_pat  = re.compile(r"0x8000_?0000", re.IGNORECASE)

        for ext in ("*.py", "*.c", "*.h"):
            for path in sorted(_REPO_ROOT.rglob(ext)):
                if path.resolve() == Path(__file__).resolve():
                    continue
                rel = path.relative_to(_REPO_ROOT)
                for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                    stripped = line.strip()
                    if flag_pat.search(line):
                        offenders.append(f"{rel}:{lineno}: {stripped}")
                    elif hex_pat.search(line):
                        if stripped.startswith(("#", "/*", "*", "//")):
                            continue
                        offenders.append(f"{rel}:{lineno}: {stripped}")

        self.assertEqual(offenders, [], f"Legacy OnChip 0x80000000 residue found:\n" + "\n".join(offenders))

    def test_01_vivado_xsim_addr64_cross4gb_onchip_scalar_gating_kh9_lut_and_watchdog(self) -> None:
        """Verify Contracts 1, 2, 3, 4 & 6 in real Vivado `xsim` at 100% 0-ULP."""
        if not is_vivado_xsim_available():
            self.skipTest("Vivado xsim binaries not installed.")

        rng     = np.random.default_rng(20261208)
        cfg_64k = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=65536)
        sim_dir = self.work_dir / "snap_sync_64b"
        sim_dir.mkdir(parents=True, exist_ok=True)

        # Physical 64-bit `BASE_REG` layout (>4GB & cross-4GB carry base):
        # Keep `BASE_S1_WEIGHTS` at `0x1_0010_0000` so `BASE_S2_CROSS4G` (`0x0_FFFF_8000 .. 0x1_0001_8000`)
        # multi-row cross-4GB sweeps never overlap static weight blobs.
        BASE_S1_WEIGHTS = 0x0000_0001_0010_0000  # 4 GiB + 1 MiB
        BASE_S2_CROSS4G = 0x0000_0000_FFFF_8000  # 4 GiB - 32 KiB (`+0x10000 -> 0x1_0000_8000`)
        BASE_S3_INPUT   = 0x0000_0002_8000_0000  # 10 GiB
        BASE_S4_OUTPUT  = 0x0000_0002_8004_0000  # 10 GiB + 256 KiB
        BASE_S5_EPI     = 0x0000_0001_0020_0000  # 4 GiB + 2 MiB (strictly disjoint from cross-4GB window)
        BASE_S6_LUT     = 0x0000_0002_8008_0000  # 10 GiB + 512 KiB

        dram = _SparseDRAMImage()
        checks: list[tuple[str, int, int, int, bytes]] = []  # (label, base_addr, num_rows, stride, exp_row_concat)

        # Mirror local 64B-aligned scratch buffer so `HostCSWRuntime` computes exact 0-ULP references.
        sw_buf  = AlignedBuffer(256 * 1024)
        sw_base = sw_buf.addr
        sw_alloc = 0x0100

        def stage_sw(data: bytes) -> int:
            nonlocal sw_alloc
            off = (sw_alloc + 63) & ~63
            ctypes.memmove(sw_base + off, data, len(data))
            sw_alloc = off + max(len(data), 64)
            return sw_base + off

        def alloc_sw_out(nbytes: int) -> int:
            nonlocal sw_alloc
            off = (sw_alloc + 63) & ~63
            ctypes.memset(sw_base + off, 0, nbytes)
            sw_alloc = off + max(nbytes, 64)
            return sw_base + off

        def make_epi_16ch(scale: float, bias_seed: int) -> bytes:
            m_v, r_v = quantize_multiplier(rng.uniform(scale * 0.6, scale * 1.4, size=16))
            return b"".join(
                ChannelEpilogue(int((c - 8) * bias_seed), int(m_v[c]), int(r_v[c]), 0).pack()
                for c in range(16)
            )

        # --------------------------------------------------------------------------------------
        # 1. Contract 1A: >4GB Input/Weights/Epilogue/LUT/Output + `0x0_FFFF_8000 + 0x10000`
        #    cross-4GB relocation carry + >4GB CommandRing + cross-4GB CommandRing!
        # --------------------------------------------------------------------------------------
        x_c1   = rng.integers(-120, 120, size=(16, 16), dtype=np.int8)
        w_c1   = rng.integers(-60,  60,  size=(16, 16), dtype=np.int8)
        wp_c1, _, _ = pack_weights_nhwc_to_tiles(w_c1, tile_n=16, tile_k=16, simd_k=8)
        epi_c1 = make_epi_16ch(0.018, 19)
        lut_c1 = bytes(((i * 7 + 29) ^ 0x55) & 0xFF for i in range(256))

        dram.write_bytes(BASE_S2_CROSS4G + 0x0001_0000, x_c1.tobytes())  # -> 0x1_0000_8000!
        dram.write_bytes(BASE_S1_WEIGHTS + 0x0000_0400, wp_c1.tobytes())
        dram.write_bytes(BASE_S5_EPI     + 0x0000_0200, epi_c1)
        dram.write_bytes(BASE_S6_LUT     + 0x0000_0100, lut_c1)

        sw_x1   = stage_sw(x_c1.tobytes())
        sw_w1   = stage_sw(wp_c1.tobytes())
        sw_e1   = stage_sw(epi_c1)
        sw_l1   = stage_sw(lut_c1)
        sw_o1   = alloc_sw_out(256)
        rc, _, _ = self.c_sw.run_tile(
            CTileDesc(
                op_mode=int(HWOpMode.GEMM), accum_init=1, accum_out=1, per_channel=1,
                in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                fused_lut=1, out_zp=-5, clamp_min=-120, clamp_max=120,
                in_base=sw_x1, weight_base=sw_w1, epi_base=sw_e1, lut_base=sw_l1, out_base=sw_o1,
                in_row_stride=16, out_row_stride=16, k_len=16,
            ),
            cfg=cfg_64k,
        )
        self.assertEqual(rc, LITEXNN_OK)
        exp_c1 = ctypes.string_at(sw_o1, 256)

        desc_c1_direct = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.GEMM, per_channel=1, fused_lut=1),
            in_base=0x0001_0000, weight_base=0x0400, epi_base=0x0200, out_base=0x0000,
            in_row_stride=16, out_row_stride=16, k_len=16,
            quant_cfg=pack_quant_word(-5, -120, 120),
            in2_stride=0x0100,
            addr_space_cfg=pack_addr_space_cfg(in_space=2, weight_space=1, epi_space=5, out_space=4, lut_space=6),
        )
        checks.append(("c1_direct_carry4g", BASE_S4_OUTPUT + 0x0000, 16, 16, exp_c1))

        # Same tile dispatched from >4GB CommandRing (`0x2_800C_0000`) -> `out_base = +0x0200`:
        desc_c1_ring_hi = HWTileDesc(
            **{
                k: getattr(desc_c1_direct, k)
                for k in (
                    "flags", "in_base", "weight_base", "epi_base", "in_row_stride",
                    "out_row_stride", "k_len", "quant_cfg", "in2_stride", "addr_space_cfg",
                )
            },
            out_base=0x0200,
        )
        CMDQ_HI_ADDR = 0x0000_0002_800C_0000
        dram.write_bytes(CMDQ_HI_ADDR, desc_c1_ring_hi.pack())
        checks.append(("c1_cmdq_gt4g", BASE_S4_OUTPUT + 0x0200, 16, 16, exp_c1))

        # 2-descriptor CommandRing straddling the 4GB boundary (`0x0_FFFF_FFC0` & `0x1_0000_0000`)!
        # Note `0x1_0000_0000 .. +64` is unused by weights (weights start at `+0x0400`).
        CMDQ_CROSS4G_ADDR = 0x0000_0000_FFFF_FFC0
        d_cross0 = HWTileDesc(**{k: getattr(desc_c1_ring_hi, k) for k in ("flags", "in_base", "weight_base", "epi_base", "in_row_stride", "out_row_stride", "k_len", "quant_cfg", "in2_stride", "addr_space_cfg")}, out_base=0x0400)
        d_cross1 = HWTileDesc(**{k: getattr(desc_c1_ring_hi, k) for k in ("flags", "in_base", "weight_base", "epi_base", "in_row_stride", "out_row_stride", "k_len", "quant_cfg", "in2_stride", "addr_space_cfg")}, out_base=0x0600)
        dram.write_bytes(CMDQ_CROSS4G_ADDR, d_cross0.pack() + d_cross1.pack())
        checks.append(("c1_cmdq_straddle4g_d0", BASE_S4_OUTPUT + 0x0400, 16, 16, exp_c1))
        checks.append(("c1_cmdq_straddle4g_d1", BASE_S4_OUTPUT + 0x0600, 16, 16, exp_c1))

        # --------------------------------------------------------------------------------------
        # 2. Contract 1B: Multi-row `row_stride = 0x1000` crossing `0x1_0000_0000` mid-operation
        #    inside `GEMM`, `PointwiseEngine`, `DMA2DOpEngine`, `NormReduceEngine`, `Transpose`!
        #    Note: `BASE_S2_CROSS4G = 0x0_FFFF_8000`, so offset `0x6800` = `0x0_FFFF_E800`;
        #    with `row_stride = 0x1000` across `8..16` rows, rows 0..1 are `< 4GB` (`0x0_FFFF_E800..F800`)
        #    and rows 2+ cross `>= 0x1_0000_0800` (`0x800..0xBC0` inside each 4KB page, strictly disjoint
        #    from `BASE_S5_EPI` offsets `0x1_0000_0200..0x1_0000_1BFF` and `+0x10000` `x_c1`!)!
        # --------------------------------------------------------------------------------------
        STRIDE_4K = 0x1000

        def write_strided_rows(phys_base: int, arr_2d: np.ndarray, row_stride: int) -> None:
            for r in range(arr_2d.shape[0]):
                dram.write_bytes(phys_base + r * row_stride, arr_2d[r].tobytes())

        # (a) Multi-row `GEMM` crossing `4GB` on BOTH read (`+0x6800`) and write (`+0x6840`):
        write_strided_rows(BASE_S2_CROSS4G + 0x6800, x_c1, STRIDE_4K)
        desc_mr_gemm = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.GEMM, per_channel=1, fused_lut=1),
            in_base=0x6800, weight_base=0x0400, epi_base=0x0200, out_base=0x6840,
            in_row_stride=STRIDE_4K, out_row_stride=STRIDE_4K, k_len=16,
            quant_cfg=pack_quant_word(-5, -120, 120),
            in2_stride=0x0100,
            addr_space_cfg=pack_addr_space_cfg(in_space=2, weight_space=1, epi_space=5, out_space=2, lut_space=6),
        )
        checks.append(("c1_mr_gemm_cross4g", BASE_S2_CROSS4G + 0x6840, 16, STRIDE_4K, exp_c1))

        # (b) Multi-row `PointwiseEngine` (`ELEMWISE_ADD`) crossing `4GB` on `in`, `in2`, and `out`:
        pw_a = rng.integers(-100, 100, size=(12, 32), dtype=np.int8)
        pw_b = rng.integers(-100, 100, size=(12, 32), dtype=np.int8)
        m_pa, r_pa = quantize_multiplier(0.45)
        m_pb, r_pb = quantize_multiplier(0.55)
        epi_pw = (ChannelEpilogue(2, int(m_pa), int(r_pa)).pack() + ChannelEpilogue(-3, int(m_pb), int(r_pb)).pack()).ljust(64, b"\x00")
        dram.write_bytes(BASE_S5_EPI + 0x0400, epi_pw + lut_c1)
        write_strided_rows(BASE_S2_CROSS4G + 0x6880, pw_a, STRIDE_4K)
        write_strided_rows(BASE_S2_CROSS4G + 0x68C0, pw_b, STRIDE_4K)

        sw_pa  = stage_sw(pw_a.tobytes())
        sw_pb  = stage_sw(pw_b.tobytes())
        sw_epw = stage_sw(epi_pw + lut_c1)
        sw_opw = alloc_sw_out(pw_a.nbytes)
        rc, _, _ = self.c_sw.run_tile(
            CTileDesc(
                op_mode=int(HWOpMode.ELEMWISE_ADD), per_channel=1,
                in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                in_base=sw_pa, in2_base=sw_pb, epi_base=sw_epw, out_base=sw_opw,
                in_row_stride=32, in2_stride=32, out_row_stride=32, k_len=32, spatial_cfg=12,
                out_zp=1, clamp_min=-128, clamp_max=127,
            ),
            cfg=cfg_64k,
        )
        self.assertEqual(rc, LITEXNN_OK)
        exp_mr_pw = ctypes.string_at(sw_opw, pw_a.nbytes)

        desc_mr_pw = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.ELEMWISE_ADD, per_channel=1),
            in_base=0x6880, epi_base=0x0400, out_base=0x6900,
            in_row_stride=STRIDE_4K, out_row_stride=STRIDE_4K, k_len=32,
            quant_cfg=pack_quant_word(1, -128, 127),
            in2_base=0x68C0, in2_stride=STRIDE_4K, spatial_cfg=12,
            addr_space_cfg=pack_addr_space_cfg(in_space=2, epi_space=5, out_space=2, in2_space=2),
        )
        checks.append(("c1_mr_pw_add_cross4g", BASE_S2_CROSS4G + 0x6900, 12, STRIDE_4K, exp_mr_pw))

        # (c) Multi-row `DMA2DOpEngine` (`COPY_2D` & `RESIZE_NN` 2x2) crossing `4GB`:
        cp_src = rng.integers(0, 256, size=(10, 32), dtype=np.uint8)
        write_strided_rows(BASE_S2_CROSS4G + 0x6940, cp_src, STRIDE_4K)
        desc_mr_copy = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.DMA_2D_OP),
            in_base=0x6940, out_base=0x6980,
            in_row_stride=STRIDE_4K, out_row_stride=STRIDE_4K, k_len=32,
            spatial_cfg=10, window_cfg=int(DMAOpSubMode.COPY_2D),
            addr_space_cfg=pack_addr_space_cfg(in_space=2, out_space=2),
        )
        checks.append(("c1_mr_dma_copy_cross4g", BASE_S2_CROSS4G + 0x6980, 10, STRIDE_4K, cp_src.tobytes()))

        rsz_src = rng.integers(0, 256, size=(4, 2, 16), dtype=np.uint8)
        write_strided_rows(BASE_S2_CROSS4G + 0x69C0, rsz_src.reshape(4, 32), STRIDE_4K)
        exp_rsz = np.repeat(np.repeat(rsz_src, 2, axis=0), 2, axis=1).reshape(8, 64)
        desc_mr_rsz = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.DMA_2D_OP),
            in_base=0x69C0, out_base=0x6A00,
            in_row_stride=STRIDE_4K, out_row_stride=STRIDE_4K, k_len=16,
            spatial_cfg=(4 << 16) | 2,
            window_cfg=(2 << 20) | (2 << 16) | int(DMAOpSubMode.RESIZE_NN),
            addr_space_cfg=pack_addr_space_cfg(in_space=2, out_space=2),
        )
        checks.append(("c1_mr_dma_rsz_cross4g", BASE_S2_CROSS4G + 0x6A00, 8, STRIDE_4K, exp_rsz.tobytes()))

        # (d) Multi-row `NormReduceEngine` (`LAYERNORM`) crossing `4GB`:
        ln_in = rng.integers(-110, 110, size=(10, 32), dtype=np.int8)
        ln_eps, ln_g, ln_b = compute_norm_epilogue_params(
            0.04, 0.035, 1e-5, rng.uniform(0.6, 1.5, 32), rng.uniform(-0.3, 0.3, 32), num_channels=32,
        )
        epi_ln = pack_norm_epilogue_records(ln_eps, ln_g, ln_b, per_channel=True, align=64)
        dram.write_bytes(BASE_S5_EPI + 0x0580, epi_ln)
        write_strided_rows(BASE_S2_CROSS4G + 0x6A80, ln_in, STRIDE_4K)

        sw_lni  = stage_sw(ln_in.tobytes())
        sw_lne  = stage_sw(epi_ln)
        sw_lno  = alloc_sw_out(ln_in.nbytes)
        rc, _, _ = self.c_sw.run_tile(
            CTileDesc(
                op_mode=int(HWOpMode.LAYERNORM), per_channel=1,
                in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                in_base=sw_lni, epi_base=sw_lne, out_base=sw_lno,
                in_row_stride=32, out_row_stride=32, k_len=32,
                spatial_cfg=(32 << 16) | 10,
                out_zp=-2, clamp_min=-125, clamp_max=125, pad_zp_cfg=(-3) & 0xFF,
            ),
            cfg=cfg_64k,
        )
        self.assertEqual(rc, LITEXNN_OK)
        exp_mr_ln = ctypes.string_at(sw_lno, ln_in.nbytes)

        desc_mr_ln = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.LAYERNORM, per_channel=1),
            in_base=0x6A80, epi_base=0x0580, out_base=0x6AC0,
            in_row_stride=STRIDE_4K, out_row_stride=STRIDE_4K, k_len=32,
            quant_cfg=pack_quant_word(-2, -125, 125),
            spatial_cfg=(32 << 16) | 10, pad_zp_cfg=(-3) & 0xFF,
            addr_space_cfg=pack_addr_space_cfg(in_space=2, epi_space=5, out_space=2),
        )
        checks.append(("c1_mr_layernorm_cross4g", BASE_S2_CROSS4G + 0x6AC0, 10, STRIDE_4K, exp_mr_ln))

        # (e) Multi-row `TileTransposeUnit` (`TRANSPOSE_2D` 16x16) crossing `4GB`:
        tr_in = rng.integers(-128, 128, size=(16, 16), dtype=np.int8)
        write_strided_rows(BASE_S2_CROSS4G + 0x6B00, tr_in, STRIDE_4K)
        exp_mr_tr = np.ascontiguousarray(tr_in.T).tobytes()
        desc_mr_tr = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.TRANSPOSE_2D, per_channel=0, m_valid=16),
            in_base=0x6B00, out_base=0x6B40,
            in_row_stride=STRIDE_4K, out_row_stride=STRIDE_4K, k_len=16,
            quant_cfg=pack_quant_word(0, -128, 127), tile_coord=16,
            addr_space_cfg=pack_addr_space_cfg(in_space=2, out_space=2),
        )
        checks.append(("c1_mr_transpose_cross4g", BASE_S2_CROSS4G + 0x6B40, 16, STRIDE_4K, exp_mr_tr))

        # --------------------------------------------------------------------------------------
        # 3. Contract 2: `>4GB` DRAM -> `AddrSpaceID=7` (`ONCHIP` 64 KiB BRAM at `0xF000`)
        #    -> `ELEMWISE_ADD` (`SpaceID=7` + `>4GB` DRAM -> `SpaceID=7` `0xF400`)
        #    -> `GEMM` (`SpaceID=7` `0xF400` -> `>4GB` DRAM `0x2_8004_1000`)!
        # --------------------------------------------------------------------------------------
        x_c2   = rng.integers(-80, 80, size=(16, 16), dtype=np.int8)
        w2_a   = rng.integers(-40, 40, size=(32, 16), dtype=np.int8)
        res_c2 = rng.integers(-70, 70, size=(16, 32), dtype=np.int8)
        w2_b   = rng.integers(-35, 35, size=(16, 32), dtype=np.int8)
        wp2_a, _, _ = pack_weights_nhwc_to_tiles(w2_a, tile_n=16, tile_k=16, simd_k=8)
        wp2_b, _, _ = pack_weights_nhwc_to_tiles(w2_b, tile_n=16, tile_k=16, simd_k=8)
        epi2_a0 = make_epi_16ch(0.015, 7)
        epi2_a1 = make_epi_16ch(0.015, -11)
        epi2_b  = make_epi_16ch(0.012, 13)

        dram.write_bytes(BASE_S3_INPUT   + 0x1000, x_c2.tobytes())
        dram.write_bytes(BASE_S3_INPUT   + 0x1400, res_c2.tobytes())
        dram.write_bytes(BASE_S1_WEIGHTS + 0x2000, wp2_a.tobytes())
        dram.write_bytes(BASE_S1_WEIGHTS + 0x2400, wp2_b.tobytes())
        dram.write_bytes(BASE_S5_EPI     + 0x1000, epi2_a0)
        dram.write_bytes(BASE_S5_EPI     + 0x1100, epi2_a1)
        dram.write_bytes(BASE_S5_EPI     + 0x1200, epi2_b)

        # Compute exact 0-ULP reference via `HostCSWRuntime` across all 3 layers:
        sw_xc2   = stage_sw(x_c2.tobytes())
        sw_resc2 = stage_sw(res_c2.tobytes())
        sw_w2a0  = stage_sw(wp2_a[0].tobytes())
        sw_w2a1  = stage_sw(wp2_a[1].tobytes())
        sw_w2b   = stage_sw(wp2_b.tobytes())
        sw_e2a0  = stage_sw(epi2_a0)
        sw_e2a1  = stage_sw(epi2_a1)
        sw_e2b   = stage_sw(epi2_b)
        sw_mid1  = alloc_sw_out(16 * 32)
        sw_mid2  = alloc_sw_out(16 * 32)
        sw_out2  = alloc_sw_out(16 * 16)

        for nt, (sw_w, sw_e) in enumerate(((sw_w2a0, sw_e2a0), (sw_w2a1, sw_e2a1))):
            rc, _, _ = self.c_sw.run_tile(
                CTileDesc(
                    op_mode=int(HWOpMode.GEMM), accum_init=1, accum_out=1, per_channel=1,
                    in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                    in_base=sw_xc2, weight_base=sw_w, epi_base=sw_e, out_base=sw_mid1 + nt * 16,
                    in_row_stride=16, out_row_stride=32, k_len=16, out_zp=0, clamp_min=-128, clamp_max=127,
                ),
                cfg=cfg_64k,
            )
            self.assertEqual(rc, LITEXNN_OK)

        rc, _, _ = self.c_sw.run_tile(
            CTileDesc(
                op_mode=int(HWOpMode.ELEMWISE_ADD), per_channel=1,
                in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                in_base=sw_mid1, in2_base=sw_resc2, epi_base=sw_epw, out_base=sw_mid2,
                in_row_stride=32, in2_stride=32, out_row_stride=32, k_len=32, spatial_cfg=16,
                out_zp=0, clamp_min=-128, clamp_max=127,
            ),
            cfg=cfg_64k,
        )
        self.assertEqual(rc, LITEXNN_OK)

        rc, _, _ = self.c_sw.run_tile(
            CTileDesc(
                op_mode=int(HWOpMode.GEMM), accum_init=1, accum_out=1, per_channel=1,
                in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                in_base=sw_mid2, weight_base=sw_w2b, epi_base=sw_e2b, out_base=sw_out2,
                in_row_stride=32, out_row_stride=16, k_len=32, out_zp=3, clamp_min=-128, clamp_max=127,
            ),
            cfg=cfg_64k,
        )
        self.assertEqual(rc, LITEXNN_OK)
        exp_c2 = ctypes.string_at(sw_out2, 256)

        descs_c2_onchip = [
            HWTileDesc(
                flags=pack_flags_word(op_mode=HWOpMode.GEMM, per_channel=1),
                in_base=0x1000, weight_base=0x2000 + nt * 256, epi_base=0x1000 + nt * 0x100,
                out_base=0xF000 + nt * 16,  # High 60 KiB region of 64 KiB OnChip BRAM!
                in_row_stride=16, out_row_stride=32, k_len=16,
                quant_cfg=pack_quant_word(0, -128, 127),
                addr_space_cfg=pack_addr_space_cfg(in_space=3, weight_space=1, epi_space=5, out_space=AddrSpaceID.ONCHIP),
            )
            for nt in range(2)
        ] + [
            HWTileDesc(
                flags=pack_flags_word(op_mode=HWOpMode.ELEMWISE_ADD, per_channel=1),
                in_base=0xF000, epi_base=0x0400, out_base=0xF400,
                in_row_stride=32, out_row_stride=32, k_len=32,
                quant_cfg=pack_quant_word(0, -128, 127),
                in2_base=0x1400, in2_stride=32, spatial_cfg=16,
                addr_space_cfg=pack_addr_space_cfg(
                    in_space=AddrSpaceID.ONCHIP, epi_space=5, out_space=AddrSpaceID.ONCHIP, in2_space=3,
                ),
            ),
            HWTileDesc(
                flags=pack_flags_word(op_mode=HWOpMode.GEMM, per_channel=1),
                in_base=0xF400, weight_base=0x2400, epi_base=0x1200, out_base=0x1000,
                in_row_stride=32, out_row_stride=16, k_len=32,
                quant_cfg=pack_quant_word(3, -128, 127),
                addr_space_cfg=pack_addr_space_cfg(in_space=AddrSpaceID.ONCHIP, weight_space=1, epi_space=5, out_space=4),
            ),
        ]
        CMDQ_C2_ADDR = 0x0000_0002_800C_1000
        dram.write_bytes(CMDQ_C2_ADDR, b"".join(d.pack() for d in descs_c2_onchip))
        checks.append(("c2_onchip_64k_pipeline", BASE_S4_OUTPUT + 0x1000, 16, 16, exp_c2))

        # --------------------------------------------------------------------------------------
        # 4. Contract 3: Strict Pointer vs Scalar Gating Decoupling
        #    - `SPATIAL2D` `in2_base = (ow_start << 16) | c_blocks` with `in2_space` pointing to
        #      a >4GB / >48-bit poisoned `BASE_REG[7 -> no, Space 0]`!
        #      We temporarily set `BASE_REG[0] = 0xDEAD_0002_8005_0000` (`>48-bit` + `>4GB`!) in SV
        #      while routing unused pointer spaces (`in2_space=0` on `SPATIAL2D`, `lut_space=0` on
        #      `ELEMWISE_ADD / ELEMWISE_MUL / BMM_DYN + FUSED_LUT`) to `Space 0`!
        #      If hardware ever failed to gate `in2_ptr_used` or `lut_ptr_used`, it would EITHER
        #      corrupt the scalar with `+0x2_8005_0000` OR fault with `addr_ovf_err` (`0xDEAD != 0`)!
        # --------------------------------------------------------------------------------------
        # (a) `SPATIAL2D` (`GEMM + spatial_im2col = 1`, `3x3` Conv over `5x5x16`, `ow_start=2`, `oh_start=1`, `m_valid=9`):
        sp_img = rng.integers(-90, 90, size=(5, 5, 16), dtype=np.int8)
        sp_w   = rng.integers(-35, 35, size=(16, 3, 3, 16), dtype=np.int8)
        sp_wp, _, sp_k_pad = pack_spatial_im2col_weights_to_tiles(
            sp_w.reshape(16, -1), kh=3, kw=3, c_in_g=16, tile_n=16, tile_k=16, simd_k=8,
        )
        epi_sp = make_epi_16ch(0.011, 9)
        dram.write_bytes(BASE_S3_INPUT   + 0x2000, sp_img.tobytes())
        dram.write_bytes(BASE_S1_WEIGHTS + 0x3000, sp_wp.tobytes())
        dram.write_bytes(BASE_S5_EPI     + 0x1400, epi_sp)

        sw_spi = stage_sw(sp_img.tobytes())
        sw_spw = stage_sw(sp_wp.tobytes())
        sw_spe = stage_sw(epi_sp)
        sw_spo = alloc_sw_out(9 * 16)
        sp_in2_scalar = (2 << 16) | 1  # `ow_start = 2`, `c_blocks = 1` (`16 // 16`)
        sp_tile_coord = (5 << 16) | 1  # `out_w = 5`, `oh_start = 1`
        rc, _, _ = self.c_sw.run_tile(
            CTileDesc(
                op_mode=int(HWOpMode.GEMM), accum_init=1, accum_out=1, per_channel=1,
                in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                spatial_im2col=1, m_valid=9,
                in_base=sw_spi, weight_base=sw_spw, epi_base=sw_spe, out_base=sw_spo,
                in_row_stride=16, out_row_stride=16, k_len=sp_k_pad,
                spatial_cfg=(5 << 16) | 5,
                window_cfg=pack_win_cfg(3, 3, 1, 1, 1, 1),
                pad_zp_cfg=pack_pad_zp(1, 1, -4, 0),
                tile_coord=sp_tile_coord,
                in2_raw_u32=sp_in2_scalar,
                out_zp=-4, clamp_min=-128, clamp_max=127,
            ),
            cfg=cfg_64k,
        )
        self.assertEqual(rc, LITEXNN_OK)
        exp_c3_sp = ctypes.string_at(sw_spo, 9 * 16)

        desc_c3_sp = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.GEMM, per_channel=1, m_valid=9, spatial_im2col=1),
            in_base=0x2000, weight_base=0x3000, epi_base=0x1400, out_base=0x2000,
            in_row_stride=16, out_row_stride=16, k_len=sp_k_pad,
            quant_cfg=pack_quant_word(-4, -128, 127),
            in2_base=sp_in2_scalar,
            spatial_cfg=(5 << 16) | 5,
            window_cfg=pack_win_cfg(3, 3, 1, 1, 1, 1),
            pad_zp_cfg=pack_pad_zp(1, 1, -4, 0),
            tile_coord=sp_tile_coord,
            addr_space_cfg=pack_addr_space_cfg(in_space=3, weight_space=1, epi_space=5, out_space=4, in2_space=0),
        )
        checks.append(("c3_spatial2d_in2_scalar", BASE_S4_OUTPUT + 0x2000, 9, 16, exp_c3_sp))

        # (b) `ELEMWISE_ADD + FUSED_LUT` with `lut_space = 0` (`BASE_REG[0] = 0xDEAD_0002_8005_0000`) & `in2_stride = 32`:
        dram.write_bytes(BASE_S3_INPUT + 0x2400, pw_a.tobytes())
        dram.write_bytes(BASE_S3_INPUT + 0x2800, pw_b.tobytes())
        sw_oadd_lut = alloc_sw_out(pw_a.nbytes)
        rc, _, _ = self.c_sw.run_tile(
            CTileDesc(
                op_mode=int(HWOpMode.ELEMWISE_ADD), per_channel=1, fused_lut=1,
                in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                in_base=sw_pa, in2_base=sw_pb, epi_base=sw_epw, out_base=sw_oadd_lut,
                in_row_stride=32, in2_stride=32, out_row_stride=32, k_len=32, spatial_cfg=12,
                out_zp=1, clamp_min=-128, clamp_max=127,
            ),
            cfg=cfg_64k,
        )
        self.assertEqual(rc, LITEXNN_OK)
        exp_c3_add_lut = ctypes.string_at(sw_oadd_lut, pw_a.nbytes)

        desc_c3_add_lut = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.ELEMWISE_ADD, per_channel=1, fused_lut=1),
            in_base=0x2400, epi_base=0x0400, out_base=0x2400,
            in_row_stride=32, out_row_stride=32, k_len=32,
            quant_cfg=pack_quant_word(1, -128, 127),
            in2_base=0x2800, in2_stride=32, spatial_cfg=12,
            addr_space_cfg=pack_addr_space_cfg(in_space=3, epi_space=5, out_space=4, in2_space=3, lut_space=0),
        )
        checks.append(("c3_add_fused_lut_in2_stride", BASE_S4_OUTPUT + 0x2400, 12, 32, exp_c3_add_lut))

        # (c) `ELEMWISE_MUL + FUSED_LUT` with `lut_space = 0` & `in2_stride = 32`:
        m_mul, r_mul = quantize_multiplier(0.014)
        epi_mul_lut = ChannelEpilogue(0, int(m_mul), int(r_mul)).pack().ljust(64, b"\x00") + lut_c1
        dram.write_bytes(BASE_S5_EPI + 0x1600, epi_mul_lut)
        sw_emul = stage_sw(epi_mul_lut)
        sw_omul = alloc_sw_out(pw_a.nbytes)
        rc, _, _ = self.c_sw.run_tile(
            CTileDesc(
                op_mode=int(HWOpMode.ELEMWISE_MUL), per_channel=1, fused_lut=1,
                in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                in_base=sw_pa, in2_base=sw_pb, epi_base=sw_emul, out_base=sw_omul,
                in_row_stride=32, in2_stride=32, out_row_stride=32, k_len=32, spatial_cfg=12,
                out_zp=-3, clamp_min=-120, clamp_max=120, pad_zp_cfg=((5 & 0xFF) << 8) | ((-2) & 0xFF),
            ),
            cfg=cfg_64k,
        )
        self.assertEqual(rc, LITEXNN_OK)
        exp_c3_mul_lut = ctypes.string_at(sw_omul, pw_a.nbytes)

        desc_c3_mul_lut = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.ELEMWISE_MUL, per_channel=1, fused_lut=1),
            in_base=0x2400, epi_base=0x1600, out_base=0x2800,
            in_row_stride=32, out_row_stride=32, k_len=32,
            quant_cfg=pack_quant_word(-3, -120, 120),
            in2_base=0x2800, in2_stride=32, spatial_cfg=12,
            pad_zp_cfg=((5 & 0xFF) << 8) | ((-2) & 0xFF),
            addr_space_cfg=pack_addr_space_cfg(in_space=3, epi_space=5, out_space=4, in2_space=3, lut_space=0),
        )
        checks.append(("c3_mul_fused_lut_in2_stride", BASE_S4_OUTPUT + 0x2800, 12, 32, exp_c3_mul_lut))

        # (d) `BMM_DYN + FUSED_LUT` (`transB=1`, `modifier_flag=1`) with `lut_space = 0` & `in2_stride = 16`:
        bmm_a = rng.integers(-90, 90, size=(8, 16), dtype=np.int8)
        bmm_b = rng.integers(-90, 90, size=(16, 16), dtype=np.int8)
        m_bm, r_bm = quantize_multiplier(0.016)
        epi_bmm = ChannelEpilogue(16 * (-3) * 5 + 12, int(m_bm), int(r_bm), 0).pack().ljust(64, b"\x00")
        dram.write_bytes(BASE_S3_INPUT + 0x3000, bmm_a.tobytes())
        dram.write_bytes(BASE_S3_INPUT + 0x3200, bmm_b.tobytes())
        dram.write_bytes(BASE_S5_EPI   + 0x1800, epi_bmm)

        sw_ba = stage_sw(bmm_a.tobytes())
        sw_bb = stage_sw(bmm_b.tobytes())
        sw_be = stage_sw(epi_bmm)
        sw_bo = alloc_sw_out(8 * 16)
        rc, _, _ = self.c_sw.run_tile(
            CTileDesc(
                op_mode=int(HWOpMode.BMM_DYN), accum_init=1, accum_out=1, per_channel=0,
                modifier_flag=1, fused_lut=1, m_valid=8,
                in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                in_base=sw_ba, in2_base=sw_bb, weight_base=sw_l1, lut_base=sw_l1, epi_base=sw_be, out_base=sw_bo,
                in_row_stride=16, in2_stride=16, out_row_stride=16, k_len=16,
                spatial_cfg=16, pad_zp_cfg=((5 & 0xFF) << 8) | ((-3) & 0xFF), tile_coord=16,
                out_zp=-2, clamp_min=-120, clamp_max=120,
            ),
            cfg=cfg_64k,
        )
        self.assertEqual(rc, LITEXNN_OK)
        exp_c3_bmm_lut = ctypes.string_at(sw_bo, 8 * 16)

        desc_c3_bmm_lut = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.BMM_DYN, per_channel=0, modifier_flag=1, fused_lut=1, m_valid=8),
            in_base=0x3000, weight_base=0x0100, epi_base=0x1800, out_base=0x2C00,
            in_row_stride=16, out_row_stride=16, k_len=16,
            quant_cfg=pack_quant_word(-2, -120, 120),
            in2_base=0x3200, in2_stride=16, spatial_cfg=16,
            pad_zp_cfg=((5 & 0xFF) << 8) | ((-3) & 0xFF), tile_coord=16,
            addr_space_cfg=pack_addr_space_cfg(in_space=3, weight_space=6, epi_space=5, out_space=4, in2_space=3, lut_space=0),
        )
        checks.append(("c3_bmm_fused_lut_in2_stride", BASE_S4_OUTPUT + 0x2C00, 8, 16, exp_c3_bmm_lut))

        # --------------------------------------------------------------------------------------
        # 5. Contract 4: `REUSE_LUT` (`quant_cfg[27]`) vs `SPATIAL2D` `kh = 9` (`window_cfg[31] == 1`)
        #    - Poison LUT (`lut_poison` = all `0x5A`) vs real LUT (`lut_c4`).
        #    - First pre-load `lut_poison` into `LutTableBuffer`, then run `kh = 9, kw = 1`
        #      (`window_cfg = 0x91111100`, bit 31 == 1!) with `FUSED_LUT = 0` on BOTH
        #      `GEMM + spatial_im2col = 1` and `DW_CONV`: must NOT apply LUT (`!= 0x5A`)!
        #    - Next run `SPATIAL2D` (`kh = 9, kw = 1`) Tile 0 with `FUSED_LUT = 1, REUSE_LUT = 0`
        #      loading `lut_c4`, followed by Tile 1 (`kh = 9, kw = 1`, `FUSED_LUT = 1,
        #      quant_cfg[27] = REUSE_LUT = 1`, pointing `in2_stride` at `lut_poison`!) and
        #      Tile 2 (`kh = 3, kw = 1`, `window_cfg[31] == 0`, `FUSED_LUT = 1, REUSE_LUT = 1`,
        #      pointing `in2_stride` at `lut_poison`!): both reuse `lut_c4` at 100% 0-ULP!
        # --------------------------------------------------------------------------------------
        lut_poison = bytes([0x5A] * 256)
        lut_c4     = bytes(((255 - i) ^ 0x2D) & 0xFF for i in range(256))
        dram.write_bytes(BASE_S6_LUT + 0x0200, lut_poison)
        dram.write_bytes(BASE_S6_LUT + 0x0300, lut_c4)
        sw_l4 = stage_sw(lut_c4)

        kh9_img = rng.integers(-85, 85, size=(12, 2, 16), dtype=np.int8)  # H=12, W=2, C=16 -> kh=9,kw=1 => out 4x2=8 rows
        kh9_w   = rng.integers(-30, 30, size=(16, 9, 1, 16), dtype=np.int8)
        kh9_wp, _, kh9_k_pad = pack_spatial_im2col_weights_to_tiles(
            kh9_w.reshape(16, -1), kh=9, kw=1, c_in_g=16, tile_n=16, tile_k=16, simd_k=8,
        )
        kh9_dw  = rng.integers(-40, 40, size=(16, 9), dtype=np.int8)
        kh9_dwp, _ = pack_depthwise_weights_to_tiles(kh9_dw, kh=9, kw=1, tile_n=16)
        epi_kh9 = make_epi_16ch(0.010, 6)

        dram.write_bytes(BASE_S3_INPUT   + 0x4000, kh9_img.tobytes())
        dram.write_bytes(BASE_S1_WEIGHTS + 0x4000, kh9_wp.tobytes())
        dram.write_bytes(BASE_S1_WEIGHTS + 0x5000, kh9_dwp.tobytes())
        dram.write_bytes(BASE_S5_EPI     + 0x1A00, epi_kh9)

        win_kh9 = pack_win_cfg(9, 1, 1, 1, 1, 1)
        self.assertTrue((win_kh9 >> 31) & 1, "kh=9 must set window_cfg[31] == 1")

        sw_k9i  = stage_sw(kh9_img.tobytes())
        sw_k9w  = stage_sw(kh9_wp.tobytes())
        sw_k9dw = stage_sw(kh9_dwp.tobytes())
        sw_k9e  = stage_sw(epi_kh9)
        sw_k9o_nolut   = alloc_sw_out(8 * 16)
        sw_k9dw_nolut  = alloc_sw_out(8 * 16)
        sw_k9o_lut_t0  = alloc_sw_out(4 * 16)
        sw_k9o_lut_t1  = alloc_sw_out(4 * 16)

        # Reference: kh=9 im2col Conv, FUSED_LUT=0 (all 8 output pixels: oh=0..3, ow=0..1)
        rc, _, _ = self.c_sw.run_tile(
            CTileDesc(
                op_mode=int(HWOpMode.GEMM), accum_init=1, accum_out=1, per_channel=1,
                in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                spatial_im2col=1, m_valid=8,
                in_base=sw_k9i, weight_base=sw_k9w, epi_base=sw_k9e, out_base=sw_k9o_nolut,
                in_row_stride=16, out_row_stride=16, k_len=kh9_k_pad,
                spatial_cfg=(12 << 16) | 2, window_cfg=win_kh9,
                pad_zp_cfg=pack_pad_zp(0, 0, 0, 0), tile_coord=(2 << 16) | 0, in2_raw_u32=1,
                out_zp=0, clamp_min=-128, clamp_max=127,
            ),
            cfg=cfg_64k,
        )
        self.assertEqual(rc, LITEXNN_OK)
        exp_kh9_nolut = ctypes.string_at(sw_k9o_nolut, 8 * 16)

        # Reference: kh=9 DW_CONV, FUSED_LUT=0
        rc, _, _ = self.c_sw.run_tile(
            CTileDesc(
                op_mode=int(HWOpMode.DW_CONV), accum_init=1, accum_out=1, per_channel=1,
                in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                m_valid=8,
                in_base=sw_k9i, weight_base=sw_k9dw, epi_base=sw_k9e, out_base=sw_k9dw_nolut,
                in_row_stride=16, out_row_stride=16, k_len=16,
                spatial_cfg=(12 << 16) | 2, window_cfg=win_kh9,
                pad_zp_cfg=pack_pad_zp(0, 0, 0, 0), tile_coord=(2 << 16) | 0, in2_raw_u32=0,
                out_zp=0, clamp_min=-128, clamp_max=127,
            ),
            cfg=cfg_64k,
        )
        self.assertEqual(rc, LITEXNN_OK)
        exp_kh9_dw_nolut = ctypes.string_at(sw_k9dw_nolut, 8 * 16)

        # Reference: kh=9 im2col Conv with FUSED_LUT=1 split into Tile 0 (oh=0..1, 4 rows, load lut_c4)
        # and Tile 1 (oh=2..3, 4 rows, REUSE_LUT=1 while lut_base points at lut_poison!)
        for oh_s, sw_dst in ((0, sw_k9o_lut_t0), (2, sw_k9o_lut_t1)):
            rc, _, _ = self.c_sw.run_tile(
                CTileDesc(
                    op_mode=int(HWOpMode.GEMM), accum_init=1, accum_out=1, per_channel=1,
                    in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                    spatial_im2col=1, fused_lut=1, m_valid=4,
                    in_base=sw_k9i, weight_base=sw_k9w, epi_base=sw_k9e, lut_base=sw_l4, out_base=sw_dst,
                    in_row_stride=16, out_row_stride=16, k_len=kh9_k_pad,
                    spatial_cfg=(12 << 16) | 2, window_cfg=win_kh9,
                    pad_zp_cfg=pack_pad_zp(0, 0, 0, 0), tile_coord=(2 << 16) | oh_s, in2_raw_u32=1,
                    out_zp=0, clamp_min=-128, clamp_max=127,
                ),
                cfg=cfg_64k,
            )
            self.assertEqual(rc, LITEXNN_OK)
        exp_kh9_lut_t0 = ctypes.string_at(sw_k9o_lut_t0, 4 * 16)
        exp_kh9_lut_t1 = ctypes.string_at(sw_k9o_lut_t1, 4 * 16)

        # Descriptor to prime `LutTableBuffer` with `lut_poison` (`LUT_ACT` on 1 row):
        desc_prime_poison = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.LUT_ACT, per_channel=1),
            in_base=0x4000, out_base=0x3000, in_row_stride=16, out_row_stride=16, k_len=16,
            in2_stride=0x0200, spatial_cfg=1,
            addr_space_cfg=pack_addr_space_cfg(in_space=3, out_space=4, lut_space=6),
        )
        desc_c4_kh9_nolut = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.GEMM, per_channel=1, m_valid=8, spatial_im2col=1, fused_lut=0),
            in_base=0x4000, weight_base=0x4000, epi_base=0x1A00, out_base=0x3100,
            in_row_stride=16, out_row_stride=16, k_len=kh9_k_pad,
            quant_cfg=pack_quant_word(0, -128, 127, reuse_lut=False),
            in2_base=1, spatial_cfg=(12 << 16) | 2, window_cfg=win_kh9,
            pad_zp_cfg=pack_pad_zp(0, 0, 0, 0), tile_coord=(2 << 16) | 0,
            addr_space_cfg=pack_addr_space_cfg(in_space=3, weight_space=1, epi_space=5, out_space=4),
        )
        desc_c4_kh9_dw_nolut = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.DW_CONV, per_channel=1, m_valid=8, fused_lut=0),
            in_base=0x4000, weight_base=0x5000, epi_base=0x1A00, out_base=0x3200,
            in_row_stride=16, out_row_stride=16, k_len=16,
            quant_cfg=pack_quant_word(0, -128, 127, reuse_lut=False),
            in2_base=0, spatial_cfg=(12 << 16) | 2, window_cfg=win_kh9,
            pad_zp_cfg=pack_pad_zp(0, 0, 0, 0), tile_coord=(2 << 16) | 0,
            addr_space_cfg=pack_addr_space_cfg(in_space=3, weight_space=1, epi_space=5, out_space=4),
        )
        desc_c4_kh9_lut_t0 = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.GEMM, per_channel=1, m_valid=4, spatial_im2col=1, fused_lut=1),
            in_base=0x4000, weight_base=0x4000, epi_base=0x1A00, out_base=0x3300,
            in_row_stride=16, out_row_stride=16, k_len=kh9_k_pad,
            quant_cfg=pack_quant_word(0, -128, 127, reuse_lut=False),
            in2_base=1, in2_stride=0x0300,  # loads `lut_c4`!
            spatial_cfg=(12 << 16) | 2, window_cfg=win_kh9,
            pad_zp_cfg=pack_pad_zp(0, 0, 0, 0), tile_coord=(2 << 16) | 0,
            addr_space_cfg=pack_addr_space_cfg(in_space=3, weight_space=1, epi_space=5, out_space=4, lut_space=6),
        )
        desc_c4_kh9_lut_t1_reuse = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.GEMM, per_channel=1, m_valid=4, spatial_im2col=1, fused_lut=1),
            in_base=0x4000, weight_base=0x4000, epi_base=0x1A00, out_base=0x3340,
            in_row_stride=16, out_row_stride=16, k_len=kh9_k_pad,
            quant_cfg=pack_quant_word(0, -128, 127, reuse_lut=True),
            in2_base=1, in2_stride=0x0200,  # points at `lut_poison`, MUST reuse `lut_c4`!
            spatial_cfg=(12 << 16) | 2, window_cfg=win_kh9,
            pad_zp_cfg=pack_pad_zp(0, 0, 0, 0), tile_coord=(2 << 16) | 2,
            addr_space_cfg=pack_addr_space_cfg(in_space=3, weight_space=1, epi_space=5, out_space=4, lut_space=6),
        )
        checks.append(("c4_kh9_im2col_nolut", BASE_S4_OUTPUT + 0x3100, 8, 16, exp_kh9_nolut))
        checks.append(("c4_kh9_dwconv_nolut", BASE_S4_OUTPUT + 0x3200, 8, 16, exp_kh9_dw_nolut))
        checks.append(("c4_kh9_lut_t0_load",  BASE_S4_OUTPUT + 0x3300, 4, 16, exp_kh9_lut_t0))
        checks.append(("c4_kh9_lut_t1_reuse", BASE_S4_OUTPUT + 0x3340, 4, 16, exp_kh9_lut_t1))

        # Also check post-watchdog recovery inference output (`BASE_S4_OUTPUT + 0x3800`):
        desc_c6_post_wd = HWTileDesc(
            **{
                k: getattr(desc_c1_direct, k)
                for k in (
                    "flags", "in_base", "weight_base", "epi_base", "in_row_stride",
                    "out_row_stride", "k_len", "quant_cfg", "in2_stride", "addr_space_cfg",
                )
            },
            out_base=0x3800,
        )
        checks.append(("c6_post_watchdog_recovery", BASE_S4_OUTPUT + 0x3800, 16, 16, exp_c1))

        # Assemble sequential direct-CSR job table (`jobs.hex`) for Snapshot 1:
        #   Group A (with `BASE_REG[0] == 0`): c1_direct, multi-row cross-4GB subengines, c4 kh=9/REUSE_LUT
        #   Group B (with `BASE_REG[0] == 0xDEAD_0002_8005_0000` poisoned >48-bit!): c3 scalar gating jobs
        group_a_jobs = [
            desc_c1_direct,
            desc_mr_gemm,
            desc_mr_pw,
            desc_mr_copy,
            desc_mr_rsz,
            desc_mr_ln,
            desc_mr_tr,
            desc_prime_poison,
            desc_c4_kh9_nolut,
            desc_c4_kh9_dw_nolut,
            desc_c4_kh9_lut_t0,
            desc_c4_kh9_lut_t1_reuse,
        ]
        group_b_jobs = [
            desc_c3_sp,
            desc_c3_add_lut,
            desc_c3_mul_lut,
            desc_c3_bmm_lut,
        ]
        all_direct_jobs = group_a_jobs + group_b_jobs + [desc_c6_post_wd]
        jobs_hex_lines = [
            f"{w:08x}"
            for desc in all_direct_jobs
            for w in desc.to_words()
        ]
        (sim_dir / "jobs.hex").write_text("\n".join(jobs_hex_lines) + "\n", encoding="utf-8")
        dram.dump_init_file(sim_dir / "mem_init.txt")

        # Dump output region addresses (`dump_list.txt`) so SV writes back only the exact checked words:
        dump_word_addrs: list[int] = []
        seen_words: set[int] = set()
        for _lbl, base_a, nrows, rstride, exp_b in checks:
            row_len = len(exp_b) // nrows
            for r in range(nrows):
                rstart = base_a + r * rstride
                for off in range(0, row_len, 16):
                    widx = (rstart + off) >> 4
                    if widx not in seen_words:
                        seen_words.add(widx)
                        dump_word_addrs.append(widx)
        (sim_dir / "dump_addrs.txt").write_text(
            "\n".join(f"{w:016x}" for w in dump_word_addrs) + "\n", encoding="utf-8"
        )

        # Convert `_Phase1ASyncAddr64DUT` to Verilog & compile unified SV testbench.
        dut = _Phase1ASyncAddr64DUT()
        v_dut = sim_dir / "phase1a_sync_dut.v"
        verilog.convert(dut, ios=dut.ios(), name="phase1a_sync_dut").write(str(v_dut))

        n_ga = len(group_a_jobs)
        n_gb = len(group_b_jobs)
        idx_wd_rec = n_ga + n_gb

        tb_sv = sim_dir / "tb_phase1a_sync.sv"
        tb_sv.write_text(
            f"""`timescale 1ns/1ps
{_SV_SPARSE_DRAM_MODULE}

module tb_phase1a_sync;
    reg sys_clk = 1'b0;
    reg sys_rst = 1'b1;
    always #5 sys_clk = ~sys_clk;

    reg         c_start = 0, c_srst = 0, freeze_cmd = 0, freeze_rdata = 0, poison_rdata = 0;
    reg  [31:0] cw [0:15];
    reg  [31:0] blo [0:7];
    reg  [31:0] bhi [0:7];
    reg  [31:0] c_wd = 32'h0010_0000;
    reg         q_start = 0, q_abort = 0;
    reg  [31:0] q_blo = 0, q_bhi = 0, q_cnt = 0;

    wire        s_busy, s_done, s_derr, s_cerr, s_dto, s_drain;
    wire [15:0] s_inflight;
    wire        sq_busy, sq_done, sq_err, sq_derr, sq_cerr, sq_dto;
    wire [31:0] sq_comp, sq_eidx;

    wire        rc_v, rc_r, rd_v, rd_r, wc_v, wc_r, wd_v, wd_r;
    wire [31:0] rc_a, wc_a, dram_q_cnt, dram_rcmds, dram_rrets;
    wire [15:0] wd_we;
    wire [127:0] rd_d, wd_d;

    reg         z_start = 0, z_srst = 0;
    reg  [31:0] z_fl = 0, z_kl = 16, z_is = 16, z_os = 16, z_as = 0;
    wire        z_busy, z_done, z_derr, z_cerr, z_ext_seen;

    phase1a_sync_dut u_dut (
        .sys_clk(sys_clk), .sys_rst(sys_rst),
        .cmd_start(c_start), .cmd_soft_reset(c_srst),
        .cfg_w0(cw[0]), .cfg_w1(cw[1]), .cfg_w2(cw[2]), .cfg_w3(cw[3]),
        .cfg_w4(cw[4]), .cfg_w5(cw[5]), .cfg_w6(cw[6]), .cfg_w7(cw[7]),
        .cfg_w8(cw[8]), .cfg_w9(cw[9]), .cfg_w10(cw[10]), .cfg_w11(cw[11]),
        .cfg_w12(cw[12]), .cfg_w13(cw[13]), .cfg_w14(cw[14]), .cfg_w15(cw[15]),
        .base_lo_0(blo[0]), .base_lo_1(blo[1]), .base_lo_2(blo[2]), .base_lo_3(blo[3]),
        .base_lo_4(blo[4]), .base_lo_5(blo[5]), .base_lo_6(blo[6]), .base_lo_7(blo[7]),
        .base_hi_0(bhi[0]), .base_hi_1(bhi[1]), .base_hi_2(bhi[2]), .base_hi_3(bhi[3]),
        .base_hi_4(bhi[4]), .base_hi_5(bhi[5]), .base_hi_6(bhi[6]), .base_hi_7(bhi[7]),
        .cfg_dma_timeout(c_wd),
        .cmdq_start(q_start), .cmdq_abort(q_abort),
        .cmdq_base_lo(q_blo), .cmdq_base_hi(q_bhi), .cmdq_count(q_cnt),
        .sts_busy(s_busy), .sts_done(s_done), .sts_dma_err(s_derr), .sts_cfg_err(s_cerr),
        .sts_dma_timeout(s_dto), .sts_draining(s_drain), .sts_inflight(s_inflight),
        .sts_cmdq_busy(sq_busy), .sts_cmdq_done(sq_done), .sts_cmdq_err(sq_err),
        .sts_cmdq_dma_err(sq_derr), .sts_cmdq_cfg_err(sq_cerr), .sts_cmdq_timeout(sq_dto),
        .sts_cmdq_comp(sq_comp), .sts_cmdq_eidx(sq_eidx),
        .rd_cmd_valid(rc_v), .rd_cmd_ready(rc_r), .rd_cmd_addr(rc_a),
        .rd_rdata_valid(rd_v), .rd_rdata_ready(rd_r), .rd_rdata_data(rd_d),
        .wr_cmd_valid(wc_v), .wr_cmd_ready(wc_r), .wr_cmd_addr(wc_a),
        .wr_wdata_valid(wd_v), .wr_wdata_ready(wd_r), .wr_wdata_we(wd_we), .wr_wdata_data(wd_d),
        .z_start(z_start), .z_soft_reset(z_srst), .z_flags(z_fl), .z_k_len(z_kl),
        .z_in_stride(z_is), .z_out_stride(z_os), .z_addr_space(z_as),
        .z_busy(z_busy), .z_done(z_done), .z_dma_err(z_derr), .z_cfg_err(z_cerr),
        .z_ext_cmd_seen(z_ext_seen)
    );

    sparse_dram_64b u_dram (
        .clk(sys_clk), .rst(sys_rst),
        .freeze_cmd(freeze_cmd), .freeze_rdata(freeze_rdata), .poison_rdata(poison_rdata),
        .seed_in(32'h2026_1A01),
        .rd_cmd_valid(rc_v), .rd_cmd_ready(rc_r), .rd_cmd_addr(rc_a),
        .rd_rdata_valid(rd_v), .rd_rdata_ready(rd_r), .rd_rdata_data(rd_d),
        .wr_cmd_valid(wc_v), .wr_cmd_ready(wc_r), .wr_cmd_addr(wc_a),
        .wr_wdata_valid(wd_v), .wr_wdata_ready(wd_r), .wr_wdata_we(wd_we), .wr_wdata_data(wd_d),
        .inflight_q_cnt(dram_q_cnt), .total_rd_cmds(dram_rcmds), .total_rd_rets(dram_rrets)
    );

    reg [31:0] jobs_flat [0:{len(all_direct_jobs) * 16 - 1}];
    integer fd, rc_io, i, j, t;
    longint unsigned waddr;
    bit [127:0] wdata;

    task automatic pulse_soft_reset();
        begin
            @(posedge sys_clk); c_srst <= 1'b1;
            @(posedge sys_clk); c_srst <= 1'b0;
            @(posedge sys_clk);
            t = 0;
            while (s_busy && t < 50000) begin
                @(posedge sys_clk);
                t = t + 1;
            end
            if (s_busy) $fatal(1, "soft_reset drain timed out!");
        end
    endtask

    task automatic run_direct_job(input integer idx);
        integer bi;
        begin
            bi = idx * 16;
            @(posedge sys_clk);
            for (i = 0; i < 16; i = i + 1)
                cw[i] <= jobs_flat[bi + i];
            @(posedge sys_clk); c_start <= 1'b1;
            @(posedge sys_clk); c_start <= 1'b0;
            @(posedge sys_clk);
            t = 0;
            while (!(s_done && !s_busy) && t < 500000) begin
                @(posedge sys_clk);
                t = t + 1;
            end
            if (!s_done || s_busy || s_derr || s_cerr || s_dto) begin
                $display("DIRECT_JOB_FAIL idx=%0d done=%b busy=%b derr=%b cerr=%b dto=%b",
                         idx, s_done, s_busy, s_derr, s_cerr, s_dto);
                $fatal(1);
            end
        end
    endtask

    task automatic run_cmdq_ok(input [31:0] hi, input [31:0] lo, input [31:0] cnt);
        begin
            @(posedge sys_clk);
            q_bhi <= hi; q_blo <= lo; q_cnt <= cnt;
            @(posedge sys_clk); q_start <= 1'b1;
            @(posedge sys_clk); q_start <= 1'b0;
            @(posedge sys_clk);
            t = 0;
            while (!(sq_done && !sq_busy) && t < 1000000) begin
                @(posedge sys_clk);
                t = t + 1;
            end
            if (!sq_done || sq_busy || sq_err || sq_comp !== cnt) begin
                $display("CMDQ_FAIL hi=0x%08x lo=0x%08x done=%b busy=%b err=%b derr=%b cerr=%b comp=%0d",
                         hi, lo, sq_done, sq_busy, sq_err, sq_derr, sq_cerr, sq_comp);
                $fatal(1);
            end
        end
    endtask

    task automatic expect_direct_dma_err(input integer tag_id);
        begin
            @(posedge sys_clk); c_start <= 1'b1;
            @(posedge sys_clk); c_start <= 1'b0;
            @(posedge sys_clk);
            t = 0;
            while (!(s_done && !s_busy) && t < 50000) begin
                @(posedge sys_clk);
                t = t + 1;
            end
            if (!s_done || !s_derr || s_cerr) begin
                $display("EXPECT_DMA_ERR_FAIL tag=%0d done=%b busy=%b derr=%b cerr=%b",
                         tag_id, s_done, s_busy, s_derr, s_cerr);
                $fatal(1);
            end
            pulse_soft_reset();
        end
    endtask

    initial begin
        for (i = 0; i < 16; i = i + 1) cw[i] = 32'd0;
        for (i = 0; i < 8; i = i + 1) begin blo[i] = 32'd0; bhi[i] = 32'd0; end

        $readmemh("jobs.hex", jobs_flat);
        fd = $fopen("mem_init.txt", "r");
        if (fd == 0) $fatal(1, "Failed to open mem_init.txt");
        while (!$feof(fd)) begin
            rc_io = $fscanf(fd, "%x %x\\n", waddr, wdata);
            if (rc_io == 2)
                u_dram.mem[waddr] = wdata;
        end
        $fclose(fd);

        blo[1] = 32'h0010_0000; bhi[1] = 32'h0000_0001; // 0x1_0010_0000
        blo[2] = 32'hFFFF_8000; bhi[2] = 32'h0000_0000; // 0x0_FFFF_8000
        blo[3] = 32'h8000_0000; bhi[3] = 32'h0000_0002; // 0x2_8000_0000
        blo[4] = 32'h8004_0000; bhi[4] = 32'h0000_0002; // 0x2_8004_0000
        blo[5] = 32'h0020_0000; bhi[5] = 32'h0000_0001; // 0x1_0020_0000
        blo[6] = 32'h8008_0000; bhi[6] = 32'h0000_0002; // 0x2_8008_0000

        repeat (8) @(posedge sys_clk);
        sys_rst <= 1'b0;
        repeat (4) @(posedge sys_clk);

        // 1. Run Group A direct jobs (Contracts 1A, 1B multi-row cross-4GB, Contract 4 kh=9 & REUSE_LUT).
        for (j = 0; j < {n_ga}; j = j + 1)
            run_direct_job(j);

        // 2. Run >4GB CommandRing (`0x2_800C_0000`), cross-4GB CommandRing (`0x0_FFFF_FFC0`),
        //    and Contract 2 >4GB <-> SpaceID=7 OnChip 64 KiB pipeline (`0x2_800C_1000`).
        run_cmdq_ok(32'h0000_0002, 32'h800C_0000, 32'd1);
        run_cmdq_ok(32'h0000_0000, 32'hFFFF_FFC0, 32'd2);
        run_cmdq_ok(32'h0000_0002, 32'h800C_1000, 32'd4);

        // 3. Contract 3: Poison `BASE_REG[0]` with `0xDEAD_0002_8005_0000` (>48b AND >4GB!)
        //    and run `SPATIAL2D` (`in2_space=0`) + `ADD/MUL/BMM + FUSED_LUT` (`lut_space=0`).
        blo[0] <= 32'h8005_0000;
        bhi[0] <= 32'hDEAD_0002;
        @(posedge sys_clk);
        for (j = {n_ga}; j < {n_ga + n_gb}; j = j + 1)
            run_direct_job(j);
        blo[0] <= 32'd0;
        bhi[0] <= 32'd0;
        @(posedge sys_clk);

        // 4. Contract 1C: Hardware Overflow & DRAM `address_width` OOB Guards (`dma_err == 1`).
        //    (a) `BASE_REG[63:48] != 0` on active pointer (`in_space = 0`):
        for (i = 0; i < 16; i = i + 1) cw[i] <= jobs_flat[i];
        cw[15] <= 32'd0; // all active pointers in Space 0
        bhi[0] <= 32'h0001_0000; blo[0] <= 32'h0000_0000; // 0x0001_0000_0000_0000 (>48-bit)
        expect_direct_dma_err(1);

        //    (b) `CommandRing` `cmdq_base_hi[31:16] != 0` (`>48-bit` ring address):
        @(posedge sys_clk);
        q_bhi <= 32'h0001_0000; q_blo <= 32'h0000_0000; q_cnt <= 32'd1;
        @(posedge sys_clk); q_start <= 1'b1;
        @(posedge sys_clk); q_start <= 1'b0;
        repeat (6) @(posedge sys_clk);
        if (!sq_done || !sq_err || !sq_derr || sq_cerr)
            $fatal(1, "Expected CommandRing >48b base to set cmdq_dma_err!");
        @(posedge sys_clk); q_abort <= 1'b1;
        @(posedge sys_clk); q_abort <= 1'b0;

        //    (c) 48-bit addition carry overflow (`0x0000_FFFF_FFFF_8000 + 0x0001_0000`):
        for (i = 0; i < 16; i = i + 1) cw[i] <= jobs_flat[i];
        cw[1]  <= 32'h0001_0000;
        cw[15] <= 32'd0;
        bhi[0] <= 32'h0000_FFFF; blo[0] <= 32'hFFFF_8000;
        expect_direct_dma_err(2);

        //    (d) Valid 48-bit address (`0x0000_0020_0000_0000` = 128 GiB) exceeding connected
        //        32-bit word DRAM port (`64 GiB` = `0x10_0000_0000`) -> `_Strided2DController` `oob_cmd`:
        for (i = 0; i < 16; i = i + 1) cw[i] <= jobs_flat[i];
        cw[1]  <= 32'h0000_0000;
        cw[15] <= 32'd0;
        bhi[0] <= 32'h0000_0020; blo[0] <= 32'h0000_0000;
        expect_direct_dma_err(3);

        //    (e) Multi-row `COPY_2D` starting at `0x0F_FFFF_F000` (< 64 GiB) whose Row 1 crosses
        //        `64 GiB` (`row_stride = 0x1000` -> `0x10_0000_0000`) -> `run_row_oob`:
        cw[0]  <= 32'd{pack_flags_word(op_mode=HWOpMode.DMA_2D_OP)};
        cw[1]  <= 32'hFFFF_F000;
        cw[4]  <= 32'h0000_0000;
        cw[5]  <= 32'h0000_1000;
        cw[6]  <= 32'h0000_1000;
        cw[7]  <= 32'd32;
        cw[11] <= 32'd4;
        cw[12] <= 32'd{int(DMAOpSubMode.COPY_2D)};
        cw[15] <= 32'd{pack_addr_space_cfg(in_space=0, out_space=4)};
        bhi[0] <= 32'h0000_000F; blo[0] <= 32'h0000_0000;
        expect_direct_dma_err(4);
        bhi[0] <= 32'd0; blo[0] <= 32'd0;

        // 5. Contract 2B: `onchip_arena_bytes == 0` engine receiving `AddrSpaceID = 7` on Read & Write!
        //    (a) Read from `SpaceID = 7` (`epi_space=7, in_space=7` so very first read targets OnChip):
        @(posedge sys_clk);
        z_fl <= 32'd{pack_flags_word(op_mode=HWOpMode.GEMM, per_channel=1)};
        z_kl <= 32'd16; z_is <= 32'd16; z_os <= 32'd16;
        z_as <= 32'd{pack_addr_space_cfg(in_space=AddrSpaceID.ONCHIP, epi_space=AddrSpaceID.ONCHIP)};
        @(posedge sys_clk); z_start <= 1'b1;
        @(posedge sys_clk); z_start <= 1'b0;
        t = 0;
        while (!(z_done && !z_busy) && t < 2000) begin @(posedge sys_clk); t = t + 1; end
        if (!z_done || !z_derr || z_cerr || z_ext_seen)
            $fatal(1, "0-KiB engine failed to reject SpaceID=7 read (done=%b derr=%b ext=%b)!", z_done, z_derr, z_ext_seen);
        @(posedge sys_clk); z_srst <= 1'b1;
        @(posedge sys_clk); z_srst <= 1'b0;
        @(posedge sys_clk);

        //    (b) Write to `SpaceID = 7` (`FILL_CONST` would need POINTWISE, so use `GEMM` with `out_space=7`
        //        while `in/w/epi` are in `SpaceID=0` external DRAM):
        z_as <= 32'd{pack_addr_space_cfg(out_space=AddrSpaceID.ONCHIP)};
        @(posedge sys_clk); z_start <= 1'b1;
        @(posedge sys_clk); z_start <= 1'b0;
        t = 0;
        while (!(z_done && !z_busy) && t < 5000) begin @(posedge sys_clk); t = t + 1; end
        if (!z_done || !z_derr || z_cerr)
            $fatal(1, "0-KiB engine failed to reject SpaceID=7 write (done=%b derr=%b)!", z_done, z_derr);
        @(posedge sys_clk); z_srst <= 1'b1;
        @(posedge sys_clk); z_srst <= 1'b0;

        // 6. Contract 6: DMA Stall Watchdog (`dma_timeout_cycles = 64`), Handshake Recovery & 0-ULP Run!
        //    (a) Stall `rd_cmd_ready` (`freeze_cmd = 1`):
        @(posedge sys_clk);
        c_wd       <= 32'd64;
        freeze_cmd <= 1'b1;
        for (i = 0; i < 16; i = i + 1) cw[i] <= jobs_flat[{idx_wd_rec * 16} + i];
        @(posedge sys_clk); c_start <= 1'b1;
        @(posedge sys_clk); c_start <= 1'b0;
        t = 0;
        while (!(s_done && !s_busy) && t < 2000) begin @(posedge sys_clk); t = t + 1; end
        if (!s_done || !s_dto || !s_derr || s_cerr) begin
            $display("WD_CMD_FAIL done=%b dto=%b derr=%b cerr=%b t=%0d", s_done, s_dto, s_derr, s_cerr, t);
            $fatal(1);
        end
        freeze_cmd <= 1'b0;
        pulse_soft_reset();
        if (s_dto || s_derr)
            $fatal(1, "soft_reset failed to clear dma_timeout / dma_err!");

        //    (b) Stall `rd_rdata_valid` (`freeze_rdata = 1`) AFTER `rd_cmd` beats enter DRAM:
        @(posedge sys_clk);
        freeze_rdata <= 1'b1;
        @(posedge sys_clk); c_start <= 1'b1;
        @(posedge sys_clk); c_start <= 1'b0;
        t = 0;
        while (!s_dto && t < 2000) begin @(posedge sys_clk); t = t + 1; end
        if (!s_dto)
            $fatal(1, "Watchdog failed to assert dma_timeout on rdata stall!");
        // Recover DRAM handshake & pulse `soft_reset` to drain in-flight beats cleanly:
        freeze_rdata <= 1'b0;
        repeat (2) @(posedge sys_clk);
        pulse_soft_reset();
        c_wd <= 32'h0010_0000;
        @(posedge sys_clk);

        //    (c) Immediate normal >4GB inference after watchdog recovery -> verified 0-ULP in Python!
        run_direct_job({idx_wd_rec});

        // Dump verified DRAM words back to `mem_out.txt`.
        begin
            integer fd_in, fd_out;
            fd_in  = $fopen("dump_addrs.txt", "r");
            fd_out = $fopen("mem_out.txt", "w");
            while (!$feof(fd_in)) begin
                rc_io = $fscanf(fd_in, "%x\\n", waddr);
                if (rc_io == 1) begin
                    wdata = u_dram.mem.exists(waddr) ? u_dram.mem[waddr] : 128'd0;
                    $fwrite(fd_out, "%016x %032x\\n", waddr, wdata);
                end
            end
            $fclose(fd_in);
            $fclose(fd_out);
        end

        $display("PHASE1A_SYNC_XSIM_ALL_OK");
        $finish;
    end
endmodule
""",
            encoding="utf-8",
        )

        _run_vivado_cmd([str(VIVADO_BIN / "xvlog"), "--sv", str(v_dut), str(tb_sv)], cwd=sim_dir)
        _run_vivado_cmd(
            [str(VIVADO_BIN / "xelab"), "tb_phase1a_sync", "-s", "snap_p1a_sync", "-debug", "off"],
            cwd=sim_dir,
        )
        sim_out = _run_vivado_cmd([str(VIVADO_BIN / "xsim"), "snap_p1a_sync", "-R"], cwd=sim_dir)
        self.assertIn("PHASE1A_SYNC_XSIM_ALL_OK", sim_out)

        out_img = _SparseDRAMImage.load_dump_file(sim_dir / "mem_out.txt")
        for label, base_a, nrows, rstride, exp_bytes in checks:
            row_len = len(exp_bytes) // nrows
            got = b"".join(out_img.read_bytes(base_a + r * rstride, row_len) for r in range(nrows))
            if got != exp_bytes:
                arr_g = np.frombuffer(got, dtype=np.uint8)
                arr_e = np.frombuffer(exp_bytes, dtype=np.uint8)
                bad   = int(np.argmax(arr_g != arr_e))
                self.fail(
                    f"[{label}] 0-ULP mismatch at byte {bad}/{len(exp_bytes)}: "
                    f"got=0x{arr_g[bad]:02x} exp=0x{arr_e[bad]:02x}"
                )

    def test_02_vivado_xsim_async_dual_clock_inflight_read_drain_recovery(self) -> None:
        """Verify Contract 5 (`133.33 MHz cd_npu <-> 100 MHz cd_sys` + `LiteDRAMNativePortCDC` Read Drain)."""
        if not is_vivado_xsim_available():
            self.skipTest("Vivado xsim binaries not installed.")

        rng     = np.random.default_rng(13333100)
        cfg_cnn = HardwareConfig(features=HWFeature.CNN, onchip_arena_bytes=65536)
        sim_dir = self.work_dir / "snap_async_drain"
        sim_dir.mkdir(parents=True, exist_ok=True)

        BASE_S1_W   = 0x0000_0001_0000_0000
        BASE_S3_IN  = 0x0000_0002_8000_0000
        BASE_S4_OUT = 0x0000_0002_8004_0000
        BASE_S5_EPI = 0x0000_0001_0002_0000

        dram = _SparseDRAMImage()

        # Victim heavy-burst workload (`GEMM` `16 x 16`, `k_len = 256` -> `256` activation beats + `256` weight beats):
        victim_x = rng.integers(-60, 60, size=(16, 256), dtype=np.int8)
        victim_w = rng.integers(-40, 40, size=(16, 256), dtype=np.int8)
        v_wp, _, _ = pack_weights_nhwc_to_tiles(victim_w, tile_n=16, tile_k=16, simd_k=8)
        m_v, r_v = quantize_multiplier(0.01)
        v_epi = b"".join(ChannelEpilogue(0, int(m_v), int(r_v)).pack() for _ in range(16))
        dram.write_bytes(BASE_S3_IN  + 0x0000, victim_x.tobytes())
        dram.write_bytes(BASE_S1_W   + 0x0000, v_wp.tobytes())
        dram.write_bytes(BASE_S5_EPI + 0x0000, v_epi)

        desc_victim = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.GEMM, accum_out=0, per_channel=1),
            in_base=0x0000, weight_base=0x0000, epi_base=0x0000, out_base=0x8000,
            in_row_stride=256, out_row_stride=16, k_len=256,
            quant_cfg=pack_quant_word(0, -128, 127),
            addr_space_cfg=pack_addr_space_cfg(in_space=3, weight_space=1, epi_space=5, out_space=4),
        )
        # 24-descriptor (`96` 128b beats!) victim CommandRing at `0x2_800D_0000` for `cmdq_abort` mid-fetch/mid-run:
        CMDQ_VICTIM_ADDR = 0x0000_0002_800D_0000
        dram.write_bytes(CMDQ_VICTIM_ADDR, desc_victim.pack() * 24)

        # Post-drain 2-layer 4-tile verification graph (`>4GB` -> `SpaceID=7` OnChip BRAM -> `>4GB`):
        x_good = rng.integers(-75, 75, size=(16, 16), dtype=np.int8)
        w1_g   = rng.integers(-35, 35, size=(32, 16), dtype=np.int8)
        w2_g   = rng.integers(-30, 30, size=(32, 32), dtype=np.int8)
        w1_gp, _, _ = pack_weights_nhwc_to_tiles(w1_g, tile_n=16, tile_k=16, simd_k=8)
        w2_gp, _, _ = pack_weights_nhwc_to_tiles(w2_g, tile_n=16, tile_k=16, simd_k=8)
        m1, r1 = quantize_multiplier(0.015)
        m2, r2 = quantize_multiplier(0.013)
        epi1_g = b"".join(ChannelEpilogue(int((c - 16) * 11), int(m1), int(r1)).pack() for c in range(32))
        epi2_g = b"".join(ChannelEpilogue(int((15 - c) * 9),  int(m2), int(r2)).pack() for c in range(32))

        dram.write_bytes(BASE_S3_IN  + 0x4000, x_good.tobytes())
        dram.write_bytes(BASE_S1_W   + 0x4000, w1_gp.tobytes())
        dram.write_bytes(BASE_S1_W   + 0x4400, w2_gp.tobytes())
        dram.write_bytes(BASE_S5_EPI + 0x1000, epi1_g)
        dram.write_bytes(BASE_S5_EPI + 0x1400, epi2_g)

        # Exact 0-ULP reference via `HostCSWRuntime`:
        sw_buf  = AlignedBuffer(64 * 1024)
        sb      = sw_buf.addr
        ctypes.memmove(sb + 0x0000, x_good.tobytes(), x_good.nbytes)
        ctypes.memmove(sb + 0x0400, w1_gp.tobytes(),  w1_gp.nbytes)
        ctypes.memmove(sb + 0x0800, w2_gp.tobytes(),  w2_gp.nbytes)
        ctypes.memmove(sb + 0x1000, epi1_g,           len(epi1_g))
        ctypes.memmove(sb + 0x1400, epi2_g,           len(epi2_g))
        for nt in range(2):
            rc, _, _ = self.c_sw.run_tile(
                CTileDesc(
                    op_mode=int(HWOpMode.GEMM), accum_init=1, accum_out=1, per_channel=1,
                    in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                    in_base=sb + 0x0000, weight_base=sb + 0x0400 + nt * 256,
                    epi_base=sb + 0x1000 + nt * 192, out_base=sb + 0x2000 + nt * 16,
                    in_row_stride=16, out_row_stride=32, k_len=16, out_zp=-2, clamp_min=-128, clamp_max=127,
                ),
                cfg=cfg_cnn,
            )
            self.assertEqual(rc, LITEXNN_OK)
        for nt in range(2):
            rc, _, _ = self.c_sw.run_tile(
                CTileDesc(
                    op_mode=int(HWOpMode.GEMM), accum_init=1, accum_out=1, per_channel=1,
                    in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                    in_base=sb + 0x2000, weight_base=sb + 0x0800 + nt * 512,
                    epi_base=sb + 0x1400 + nt * 192, out_base=sb + 0x3000 + nt * 16,
                    in_row_stride=32, out_row_stride=32, k_len=32, out_zp=4, clamp_min=-128, clamp_max=127,
                ),
                cfg=cfg_cnn,
            )
            self.assertEqual(rc, LITEXNN_OK)
        exp_good      = ctypes.string_at(sb + 0x3000, 16 * 32)
        exp_direct_t0 = (
            np.frombuffer(ctypes.string_at(sb + 0x2000, 16 * 32), dtype=np.int8)
            .reshape(16, 32)[:, :16]
            .tobytes()
        )

        def build_good_ring(out_off: int) -> bytes:
            fl = pack_flags_word(op_mode=HWOpMode.GEMM, per_channel=1)
            d_list = [
                HWTileDesc(
                    flags=fl, in_base=0x4000, weight_base=0x4000 + nt * 256,
                    epi_base=0x1000 + nt * 192, out_base=0x8000 + nt * 256,
                    in_row_stride=16, out_row_stride=16, k_len=16,
                    quant_cfg=pack_quant_word(-2, -128, 127),
                    addr_space_cfg=pack_addr_space_cfg(
                        in_space=3, weight_space=1, epi_space=5, out_space=AddrSpaceID.ONCHIP,
                    ),
                )
                for nt in range(2)
            ] + [
                HWTileDesc(
                    flags=fl, in_base=0x8000, weight_base=0x4400 + nt * 512,
                    epi_base=0x1400 + nt * 192, out_base=out_off + nt * 16,
                    in_row_stride=16, out_row_stride=32, k_len=32,
                    quant_cfg=pack_quant_word(4, -128, 127, tile_blocked_in=True),
                    addr_space_cfg=pack_addr_space_cfg(
                        in_space=AddrSpaceID.ONCHIP, weight_space=1, epi_space=5, out_space=4,
                    ),
                )
                for nt in range(2)
            ]
            return b"".join(d.pack() for d in d_list)

        def build_direct_good(out_off: int) -> HWTileDesc:
            return HWTileDesc(
                flags=pack_flags_word(op_mode=HWOpMode.GEMM, per_channel=1),
                in_base=0x4000, weight_base=0x4000, epi_base=0x1000, out_base=out_off,
                in_row_stride=16, out_row_stride=16, k_len=16,
                quant_cfg=pack_quant_word(-2, -128, 127),
                addr_space_cfg=pack_addr_space_cfg(in_space=3, weight_space=1, epi_space=5, out_space=4),
            )

        CMDQ_MIDTILE_VICTIM = 0x0000_0002_800D_2000
        CMDQ_GOOD_A         = 0x0000_0002_800E_0000
        CMDQ_GOOD_B         = 0x0000_0002_800E_1000
        CMDQ_GOOD_C         = 0x0000_0002_800E_2000
        dram.write_bytes(CMDQ_MIDTILE_VICTIM, desc_victim.pack() * 4)
        dram.write_bytes(CMDQ_GOOD_A, build_good_ring(0x1000))
        dram.write_bytes(CMDQ_GOOD_B, build_good_ring(0x2000))
        dram.write_bytes(CMDQ_GOOD_C, build_good_ring(0x3000))
        dram.dump_init_file(sim_dir / "mem_init.txt")

        dump_words = sorted(
            {
                ((BASE_S4_OUT + base_off + off) >> 4)
                for base_off in (0x1000, 0x2000, 0x3000)
                for off in range(0, 512, 16)
            }
            | {
                ((BASE_S4_OUT + base_off + off) >> 4)
                for base_off in (0x4000, 0x4400)
                for off in range(0, 256, 16)
            }
        )
        (sim_dir / "dump_addrs.txt").write_text(
            "\n".join(f"{w:016x}" for w in dump_words) + "\n", encoding="utf-8"
        )
        (sim_dir / "victim.hex").write_text(
            "\n".join(f"{w:08x}" for w in desc_victim.to_words()) + "\n", encoding="utf-8"
        )
        (sim_dir / "direct_good_c.hex").write_text(
            "\n".join(f"{w:08x}" for w in build_direct_good(0x4000).to_words()) + "\n", encoding="utf-8"
        )
        (sim_dir / "direct_good_d.hex").write_text(
            "\n".join(f"{w:08x}" for w in build_direct_good(0x4400).to_words()) + "\n", encoding="utf-8"
        )

        dut   = _Phase1AAsyncDualClockDUT()
        v_dut = sim_dir / "phase1a_async_dut.v"
        ios   = dut.ios()
        verilog.convert(dut, ios=ios, create_clock_domains=False, name="phase1a_async_dut").write(str(v_dut))
        # Verify Migen emitted explicit `sys_clk/sys_rst` and `npu_clk/npu_rst` ports:
        v_src = v_dut.read_text(encoding="utf-8")
        self.assertIn("npu_clk", v_src)
        self.assertIn("sys_clk", v_src)

        tb_sv = sim_dir / "tb_phase1a_async.sv"
        tb_sv.write_text(
            f"""`timescale 1ns/1ps
{_SV_SPARSE_DRAM_MODULE}

module tb_phase1a_async;
    // Exact asynchronous clocks: `cd_sys` = 100.00 MHz (10.0 ns), `cd_npu` = 133.333 MHz (7.5 ns).
    reg sys_clk = 1'b0, sys_rst = 1'b1;
    reg npu_clk = 1'b0, npu_rst = 1'b1;
    always #5.000 sys_clk = ~sys_clk;
    always #3.750 npu_clk = ~npu_clk;

    reg         c_start = 0, c_srst = 0, freeze_cmd = 0, freeze_rdata = 0, poison_rdata = 0;
    reg  [31:0] cw [0:15];
    reg  [31:0] blo [0:7];
    reg  [31:0] bhi [0:7];
    reg  [31:0] c_wd = 32'h0010_0000;
    reg         q_start = 0, q_abort = 0;
    reg  [31:0] q_blo = 0, q_bhi = 0, q_cnt = 0;

    wire        s_busy, s_done, s_derr, s_cerr, s_dto;
    wire        sq_busy, sq_done, sq_err, sq_derr;
    wire [31:0] sq_comp;
    wire        npu_draining;
    wire [15:0] npu_inflight;

    wire        rc_v, rc_r, rd_v, rd_r, wc_v, wc_r, wd_v, wd_r;
    wire [31:0] rc_a, wc_a, dram_q_cnt, dram_rcmds, dram_rrets;
    wire [15:0] wd_we;
    wire [127:0] rd_d, wd_d;

    phase1a_async_dut u_dut (
        .sys_clk(sys_clk), .sys_rst(sys_rst),
        .npu_clk(npu_clk), .npu_rst(npu_rst),
        .cmd_start(c_start), .cmd_soft_reset(c_srst),
        .acfg_w0(cw[0]), .acfg_w1(cw[1]), .acfg_w2(cw[2]), .acfg_w3(cw[3]),
        .acfg_w4(cw[4]), .acfg_w5(cw[5]), .acfg_w6(cw[6]), .acfg_w7(cw[7]),
        .acfg_w8(cw[8]), .acfg_w9(cw[9]), .acfg_w10(cw[10]), .acfg_w11(cw[11]),
        .acfg_w12(cw[12]), .acfg_w13(cw[13]), .acfg_w14(cw[14]), .acfg_w15(cw[15]),
        .abase_lo_0(blo[0]), .abase_lo_1(blo[1]), .abase_lo_2(blo[2]), .abase_lo_3(blo[3]),
        .abase_lo_4(blo[4]), .abase_lo_5(blo[5]), .abase_lo_6(blo[6]), .abase_lo_7(blo[7]),
        .abase_hi_0(bhi[0]), .abase_hi_1(bhi[1]), .abase_hi_2(bhi[2]), .abase_hi_3(bhi[3]),
        .abase_hi_4(bhi[4]), .abase_hi_5(bhi[5]), .abase_hi_6(bhi[6]), .abase_hi_7(bhi[7]),
        .cfg_dma_timeout(c_wd),
        .cmdq_start(q_start), .cmdq_abort(q_abort),
        .cmdq_base_lo(q_blo), .cmdq_base_hi(q_bhi), .cmdq_count(q_cnt),
        .sts_busy(s_busy), .sts_done(s_done), .sts_dma_err(s_derr), .sts_cfg_err(s_cerr),
        .sts_dma_timeout(s_dto),
        .sts_cmdq_busy(sq_busy), .sts_cmdq_done(sq_done), .sts_cmdq_err(sq_err),
        .sts_cmdq_dma_err(sq_derr), .sts_cmdq_comp(sq_comp),
        .npu_draining(npu_draining), .npu_inflight(npu_inflight),
        .rd_cmd_valid(rc_v), .rd_cmd_ready(rc_r), .rd_cmd_addr(rc_a),
        .rd_rdata_valid(rd_v), .rd_rdata_ready(rd_r), .rd_rdata_data(rd_d),
        .wr_cmd_valid(wc_v), .wr_cmd_ready(wc_r), .wr_cmd_addr(wc_a),
        .wr_wdata_valid(wd_v), .wr_wdata_ready(wd_r), .wr_wdata_we(wd_we), .wr_wdata_data(wd_d)
    );

    sparse_dram_64b u_dram (
        .clk(sys_clk), .rst(sys_rst),
        .freeze_cmd(freeze_cmd), .freeze_rdata(freeze_rdata), .poison_rdata(poison_rdata),
        .seed_in(32'h1333_3100),
        .rd_cmd_valid(rc_v), .rd_cmd_ready(rc_r), .rd_cmd_addr(rc_a),
        .rd_rdata_valid(rd_v), .rd_rdata_ready(rd_r), .rd_rdata_data(rd_d),
        .wr_cmd_valid(wc_v), .wr_cmd_ready(wc_r), .wr_cmd_addr(wc_a),
        .wr_wdata_valid(wd_v), .wr_wdata_ready(wd_r), .wr_wdata_we(wd_we), .wr_wdata_data(wd_d),
        .inflight_q_cnt(dram_q_cnt), .total_rd_cmds(dram_rcmds), .total_rd_rets(dram_rrets)
    );

    reg [31:0] victim_words [0:15];
    reg [31:0] direct_c_words [0:15];
    reg [31:0] direct_d_words [0:15];
    integer fd, rc_io, i, t, saw_npu_drain, base_rets;
    longint unsigned waddr;
    bit [127:0] wdata;

    initial begin
        for (i = 0; i < 16; i = i + 1) cw[i] = 32'd0;
        for (i = 0; i < 8; i = i + 1) begin blo[i] = 32'd0; bhi[i] = 32'd0; end

        $readmemh("victim.hex", victim_words);
        $readmemh("direct_good_c.hex", direct_c_words);
        $readmemh("direct_good_d.hex", direct_d_words);
        fd = $fopen("mem_init.txt", "r");
        if (fd == 0) $fatal(1, "Failed to open mem_init.txt");
        while (!$feof(fd)) begin
            rc_io = $fscanf(fd, "%x %x\\n", waddr, wdata);
            if (rc_io == 2)
                u_dram.mem[waddr] = wdata;
        end
        $fclose(fd);

        blo[1] = 32'h0000_0000; bhi[1] = 32'h0000_0001; // 0x1_0000_0000
        blo[3] = 32'h8000_0000; bhi[3] = 32'h0000_0002; // 0x2_8000_0000
        blo[4] = 32'h8004_0000; bhi[4] = 32'h0000_0002; // 0x2_8004_0000
        blo[5] = 32'h0002_0000; bhi[5] = 32'h0000_0001; // 0x1_0002_0000

        repeat (10) @(posedge sys_clk);
        sys_rst <= 1'b0;
        @(posedge npu_clk);
        npu_rst <= 1'b0;
        repeat (6) @(posedge sys_clk);

        // =========================================================================
        // 5A. `soft_reset` during deep multi-beat in-flight burst across `LiteDRAMNativePortCDC`
        // =========================================================================
        @(posedge sys_clk);
        freeze_rdata <= 1'b1;
        poison_rdata <= 1'b1;
        for (i = 0; i < 16; i = i + 1) cw[i] <= victim_words[i];
        @(posedge sys_clk); c_start <= 1'b1;
        @(posedge sys_clk); c_start <= 1'b0;

        // Wait until >= 20 read commands have crossed `npu_rd -> rd_cdc -> sys_rd` into DRAM!
        t = 0;
        while (dram_q_cnt < 32'd20 && t < 10000) begin
            @(posedge sys_clk);
            t = t + 1;
        end
        if (dram_q_cnt < 32'd20)
            $fatal(1, "Expected >=20 queued read cmds across async CDC, got %0d", dram_q_cnt);

        // Trigger `soft_reset` in `cd_sys` while `rdata` has NOT returned yet, then unfreeze `rdata`
        // immediately so poisoned `0xDEADBEEF...` beats flood across `rd_cdc` while CPU polls ONLY `s_busy`!
        @(posedge sys_clk); c_srst <= 1'b1;
        @(posedge sys_clk);
        c_srst       <= 1'b0;
        freeze_rdata <= 1'b0;

        // Cycle 1 after `soft_reset`: zero-blind-window fence MUST already hold `s_busy == 1 && sq_busy == 1`!
        @(posedge sys_clk);
        if (!s_busy || !sq_busy)
            $fatal(1, "5A Bug #2 regression: 0-cycle busy blind window on cycle 1 after soft_reset (s_busy=%b sq_busy=%b)!",
                   s_busy, sq_busy);

        saw_npu_drain = npu_draining ? 1 : 0;
        t = 0;
        while (s_busy && t < 50000) begin
            if (!sq_busy)
                $fatal(1, "5A Bug #2 regression: sq_busy dropped before s_busy during reset drain!");
            if (npu_draining)
                saw_npu_drain = 1;
            @(posedge sys_clk);
            t = t + 1;
        end
        if (s_busy)
            $fatal(1, "5A soft_reset drain timed out!");
        if (!saw_npu_drain || npu_draining || npu_inflight != 16'd0 || sq_busy || dram_rcmds !== dram_rrets)
            $fatal(1, "5A drain incomplete when s_busy dropped to 0: saw=%0d drain=%b inflight=%0d sq_busy=%b rcmds=%0d rrets=%0d",
                   saw_npu_drain, npu_draining, npu_inflight, sq_busy, dram_rcmds, dram_rrets);
        $display("5A_DRAIN_OK absorbed_beats=%0d sys_busy_cdc_gap=0", dram_rrets);

        // Immediately (0 extra idle cycles after `s_busy == 0`!) launch 4-tile CommandRing batch A!
        poison_rdata <= 1'b0;
        q_bhi <= 32'h0000_0002; q_blo <= 32'h800E_0000; q_cnt <= 32'd4;
        q_start <= 1'b1;
        @(posedge sys_clk); q_start <= 1'b0;
        @(posedge sys_clk);
        t = 0;
        while (!(sq_done && !sq_busy) && t < 500000) begin @(posedge sys_clk); t = t + 1; end
        if (!sq_done || sq_busy || sq_err || sq_comp !== 32'd4)
            $fatal(1, "5A post-drain CommandRing batch failed (done=%b err=%b comp=%0d)!", sq_done, sq_err, sq_comp);

        // =========================================================================
        // 5B. `cmdq_abort` during deep 24-descriptor (`96`-beat) `CommandRing` burst read!
        // =========================================================================
        @(posedge sys_clk);
        freeze_rdata <= 1'b1;
        poison_rdata <= 1'b1;
        q_bhi <= 32'h0000_0002; q_blo <= 32'h800D_0000; q_cnt <= 32'd24;
        @(posedge sys_clk); q_start <= 1'b1;
        @(posedge sys_clk); q_start <= 1'b0;

        t = 0;
        while (dram_q_cnt < 32'd24 && t < 10000) begin
            @(posedge sys_clk);
            t = t + 1;
        end
        if (dram_q_cnt < 32'd24)
            $fatal(1, "Expected >=24 queued cmdq read cmds across async CDC, got %0d", dram_q_cnt);

        // Pulse `cmdq_abort` while 24+ descriptor beats are in flight across `LiteDRAMNativePortCDC`!
        @(posedge sys_clk); q_abort <= 1'b1;
        @(posedge sys_clk);
        q_abort      <= 1'b0;
        freeze_rdata <= 1'b0;

        // Cycle 1 after `cmdq_abort`: zero-blind-window fence MUST already hold `sq_busy == 1 && s_busy == 1`!
        @(posedge sys_clk);
        if (!sq_busy || !s_busy)
            $fatal(1, "5B Bug #2 regression: 0-cycle busy blind window on cycle 1 after cmdq_abort (sq_busy=%b s_busy=%b)!",
                   sq_busy, s_busy);

        saw_npu_drain = npu_draining ? 1 : 0;
        t = 0;
        while (sq_busy && t < 50000) begin
            if (!s_busy)
                $fatal(1, "5B Bug #2 regression: s_busy dropped before sq_busy during cmdq_abort drain!");
            if (npu_draining)
                saw_npu_drain = 1;
            @(posedge sys_clk);
            t = t + 1;
        end
        if (sq_busy)
            $fatal(1, "5B cmdq_abort drain timed out!");
        if (!saw_npu_drain || npu_draining || npu_inflight != 16'd0 || s_busy || dram_rcmds !== dram_rrets)
            $fatal(1, "5B drain incomplete when sq_busy dropped to 0: saw=%0d drain=%b inflight=%0d s_busy=%b rcmds=%0d rrets=%0d",
                   saw_npu_drain, npu_draining, npu_inflight, s_busy, dram_rcmds, dram_rrets);
        $display("5B_CMDQ_ABORT_DRAIN_OK total_absorbed_rets=%0d", dram_rrets);

        // Immediately (0 extra idle cycles after `sq_busy == 0`!) launch 4-tile CommandRing batch B!
        poison_rdata <= 1'b0;
        q_bhi <= 32'h0000_0002; q_blo <= 32'h800E_1000; q_cnt <= 32'd4;
        q_start <= 1'b1;
        @(posedge sys_clk); q_start <= 1'b0;
        @(posedge sys_clk);
        t = 0;
        while (!(sq_done && !sq_busy) && t < 500000) begin @(posedge sys_clk); t = t + 1; end
        if (!sq_done || sq_busy || sq_err || sq_comp !== 32'd4)
            $fatal(1, "5B post-cmdq_abort CommandRing batch failed (done=%b err=%b comp=%0d)!", sq_done, sq_err, sq_comp);

        // =========================================================================
        // 5C. `cmdq_abort` (WITHOUT `soft_reset`) mid-Tile execution after `CommandRing`
        //     already fetched all 4 descriptors (`16` beats) & dispatched Tile 0 into `TileEngine`!
        // =========================================================================
        @(posedge sys_clk);
        base_rets = dram_rrets;
        q_bhi <= 32'h0000_0002; q_blo <= 32'h800D_2000; q_cnt <= 32'd4;
        @(posedge sys_clk); q_start <= 1'b1;
        @(posedge sys_clk); q_start <= 1'b0;

        // Wait until all 16 descriptor beats + >=8 Tile 0 tensor beats have returned (`>= 24` beats)!
        t = 0;
        while ((dram_rrets - base_rets) < 32'd24 && t < 20000) begin
            @(posedge sys_clk);
            t = t + 1;
        end
        if ((dram_rrets - base_rets) < 32'd24)
            $fatal(1, "5C failed to reach mid-tile execution before freeze (delta=%0d)", dram_rrets - base_rets);

        freeze_rdata <= 1'b1;
        poison_rdata <= 1'b1;
        t = 0;
        while (dram_q_cnt < 32'd20 && t < 20000) begin
            @(posedge sys_clk);
            t = t + 1;
        end
        if (dram_q_cnt < 32'd20)
            $fatal(1, "5C expected >=20 queued mid-tile read cmds across async CDC, got %0d", dram_q_cnt);

        // Pulse ONLY `cmdq_abort` (`c_srst == 0`) mid-tile and immediately unfreeze `rdata`!
        @(posedge sys_clk); q_abort <= 1'b1;
        @(posedge sys_clk);
        q_abort      <= 1'b0;
        freeze_rdata <= 1'b0;

        @(posedge sys_clk);
        if (!sq_busy || !s_busy)
            $fatal(1, "5C Bug #2/#3 regression: busy=0 blind window on cycle 1 after mid-tile cmdq_abort!");

        saw_npu_drain = npu_draining ? 1 : 0;
        t = 0;
        while (sq_busy && t < 50000) begin
            if (!s_busy)
                $fatal(1, "5C Bug #2/#3 regression: s_busy dropped before sq_busy during mid-tile cmdq_abort!");
            if (npu_draining)
                saw_npu_drain = 1;
            @(posedge sys_clk);
            t = t + 1;
        end
        if (sq_busy)
            $fatal(1, "5C mid-tile cmdq_abort drain timed out!");
        if (!saw_npu_drain || npu_draining || npu_inflight != 16'd0 || s_busy || dram_rcmds !== dram_rrets)
            $fatal(1, "5C mid-tile cmdq_abort incomplete on sq_busy==0: saw=%0d drain=%b inflight=%0d s_busy=%b rcmds=%0d rrets=%0d",
                   saw_npu_drain, npu_draining, npu_inflight, s_busy, dram_rcmds, dram_rrets);
        $display("5C_MIDTILE_CMDQ_ABORT_OK total_absorbed_rets=%0d", dram_rrets);

        // Immediately (0 idle cycles, NO `soft_reset`!) launch a direct single-tile GEMM!
        poison_rdata <= 1'b0;
        for (i = 0; i < 16; i = i + 1) cw[i] <= direct_c_words[i];
        c_start <= 1'b1;
        @(posedge sys_clk); c_start <= 1'b0;
        @(posedge sys_clk);
        t = 0;
        while (!(s_done && !s_busy) && t < 50000) begin @(posedge sys_clk); t = t + 1; end
        if (!s_done || s_busy || s_derr || s_cerr || s_dto)
            $fatal(1, "5C Bug #3 regression: direct tile after mid-tile cmdq_abort failed (done=%b busy=%b derr=%b cerr=%b)!",
                   s_done, s_busy, s_derr, s_cerr);

        // Also run 4-tile CommandRing batch C (`>4GB -> SpaceID=7 -> >4GB`) right after!
        @(posedge sys_clk);
        q_bhi <= 32'h0000_0002; q_blo <= 32'h800E_2000; q_cnt <= 32'd4;
        @(posedge sys_clk); q_start <= 1'b1;
        @(posedge sys_clk); q_start <= 1'b0;
        @(posedge sys_clk);
        t = 0;
        while (!(sq_done && !sq_busy) && t < 500000) begin @(posedge sys_clk); t = t + 1; end
        if (!sq_done || sq_busy || sq_err || sq_comp !== 32'd4)
            $fatal(1, "5C post-midtile-cmdq_abort CommandRing batch C failed (done=%b err=%b comp=%0d)!",
                   sq_done, sq_err, sq_comp);

        // =========================================================================
        // 5D. 0-inflight `soft_reset` -> Cycle-1 `s_busy == 1` -> `while (s_busy)` -> 0-gap `c_start`
        // =========================================================================
        @(posedge sys_clk); c_srst <= 1'b1;
        @(posedge sys_clk); c_srst <= 1'b0;
        @(posedge sys_clk);
        if (!s_busy || !sq_busy)
            $fatal(1, "5D Bug #2 regression: 0-inflight soft_reset missed cycle-1 busy fence!");
        t = 0;
        while (s_busy && t < 5000) begin @(posedge sys_clk); t = t + 1; end
        if (s_busy || sq_busy)
            $fatal(1, "5D 0-inflight soft_reset fence timed out!");
        for (i = 0; i < 16; i = i + 1) cw[i] <= direct_d_words[i];
        c_start <= 1'b1;
        @(posedge sys_clk); c_start <= 1'b0;
        @(posedge sys_clk);
        t = 0;
        while (!(s_done && !s_busy) && t < 50000) begin @(posedge sys_clk); t = t + 1; end
        if (!s_done || s_busy || s_derr || s_cerr || s_dto)
            $fatal(1, "5D Bug #2 regression: 0-gap relaunch after 0-inflight soft_reset deadlocked/failed!");

        begin
            integer fd_in, fd_out;
            fd_in  = $fopen("dump_addrs.txt", "r");
            fd_out = $fopen("mem_out.txt", "w");
            while (!$feof(fd_in)) begin
                rc_io = $fscanf(fd_in, "%x\\n", waddr);
                if (rc_io == 1) begin
                    wdata = u_dram.mem.exists(waddr) ? u_dram.mem[waddr] : 128'd0;
                    $fwrite(fd_out, "%016x %032x\\n", waddr, wdata);
                end
            end
            $fclose(fd_in);
            $fclose(fd_out);
        end

        $display("PHASE1A_ASYNC_DRAIN_XSIM_ALL_OK");
        $finish;
    end
endmodule
""",
            encoding="utf-8",
        )

        _run_vivado_cmd([str(VIVADO_BIN / "xvlog"), "--sv", str(v_dut), str(tb_sv)], cwd=sim_dir)
        _run_vivado_cmd(
            [str(VIVADO_BIN / "xelab"), "tb_phase1a_async", "-s", "snap_p1a_async", "-debug", "off"],
            cwd=sim_dir,
        )
        sim_out = _run_vivado_cmd([str(VIVADO_BIN / "xsim"), "snap_p1a_async", "-R"], cwd=sim_dir)
        self.assertIn("PHASE1A_ASYNC_DRAIN_XSIM_ALL_OK", sim_out)

        out_img = _SparseDRAMImage.load_dump_file(sim_dir / "mem_out.txt")
        for tag, out_off in (
            ("post_soft_reset_batchA", 0x1000),
            ("post_cmdq_abort_batchB", 0x2000),
            ("post_midtile_cmdq_abort_batchC", 0x3000),
        ):
            got = out_img.read_bytes(BASE_S4_OUT + out_off, 512)
            self.assertEqual(got, exp_good, f"0-ULP mismatch after async read drain ({tag})!")
        for tag, out_off in (
            ("post_midtile_cmdq_abort_directC", 0x4000),
            ("post_zero_inflight_srst_directD", 0x4400),
        ):
            got = out_img.read_bytes(BASE_S4_OUT + out_off, 256)
            self.assertEqual(got, exp_direct_t0, f"0-ULP mismatch after async zero-gap relaunch ({tag})!")


if __name__ == "__main__":
    unittest.main()
