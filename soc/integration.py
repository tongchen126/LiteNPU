#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteX SoC integration wrapper (`LiteNPUCore` and `add_litenpu`) for LiteNPU (Unit U7, v4 Phase 1B)."""

from dataclasses import replace
import inspect

from migen import *
from migen.genlib import fifo as _migen_fifo
from migen.genlib.cdc import GrayCounter, MultiReg, PulseSynchronizer

from litex.gen import *
from litex.soc.interconnect import stream, wishbone
from litex.soc.interconnect.axi.axi_full import AXIInterface
from litex.soc.interconnect.csr import *

from litenpu.common import (
    CMDQ_DEFAULT_RING_ORDER,
    CMDQ_MAX_RING_ORDER,
    DType,
    HWFeature,
    HardwareConfig,
    LITENPU_DMA_TIMEOUT_DEFAULT,
    PHYS_ADDR_BITS,
)
from litenpu.core.csr_defs import (
    DevReadbackCSRStorage,
    EngineInfoCSR,
    attach_cmdq_engine_ports,
    attach_engine_csrs,
    build_w1c_irq_logic,
    coerce_clk_hz,
    drive_readonly_cap_csrs,
    pack_engine_flags_expr,
    pack_engine_quant_expr,
)
from litenpu.core.engine import (
    TileEngine,
    precheck_drain_lanes_override,
    resolve_drain_lanes,
    resolve_prefetch_config,
    validate_drain_lanes_override,
)
from litenpu.frontend.dma import TensorDMA


# Streaming Hardware Tile Descriptor Ring CSR Bank (`CommandRing v2`, offsets `0xB8..0xD8`) --------

class CommandRingCSR(LiteXModule):
    """Platform-neutral CSR bank for `CommandRing v2` circular streaming queue (`0xB8..0xD8`)."""

    def __init__(self, engine, onchip_kb: int = 0):
        addr_bits = engine.cfg.phys_addr_width
        hi_bits   = max(0, addr_bits - 32)

        self.ctrl = CSRStorage(fields=[
            CSRField(
                "abort", offset=0, size=1, pulse=True,
                description="Pulse 1 to abort active CommandRing execution, drain in-flight DMA reads, and reset wptr/rptr/completed_seq and errors to 0.",
            ),
        ])
        self.status = CSRStatus(fields=[
            CSRField("busy",        offset=0,  size=1,  description="1 while CommandRing has unretired descriptors (`wptr != rptr`), is fetching/executing, or is draining aborted DMA reads."),
            CSRField("idle",        offset=1,  size=1,  description="1 when CommandRing is idle and caught up (`wptr == rptr`, not busy, and no latched error)."),
            CSRField("err",         offset=2,  size=1,  description="1 if CommandRing halted on `dma_err`, `cfg_err`, or `dma_timeout`."),
            CSRField("dma_err",     offset=3,  size=1,  description="1 if halted on descriptor fetch or tile DMA error."),
            CSRField("cfg_err",     offset=4,  size=1,  description="1 if halted on invalid `ring_order`, ring overflow, invalid `desc_opcode`, or tile `cfg_err`."),
            CSRField("dma_timeout", offset=5,  size=1,  description="1 if halted due to `TensorDMA` watchdog timeout."),
            CSRField("fifo_depth",  offset=8,  size=8,  reset=engine.cmdq_depth, description="On-chip synchronous Block-RAM descriptor prefetch FIFO capacity."),
            CSRField("onchip_kb",   offset=16, size=16, reset=int(onchip_kb) & 0xFFFF, description="Synthesized On-Chip Block-RAM activation scratchpad size in KiB."),
        ])
        self.ring_base_lo = CSRStorage(
            32, reset=0,
            description="Low 32 bits of 64B-aligned circular `litenpu_hw_tile_desc_t` ring physical byte base.",
        )
        self.ring_base_hi = CSRStorage(
            32, reset=0,
            description="High 32 bits of 64B-aligned circular `litenpu_hw_tile_desc_t` ring physical byte base.",
        )
        self.ring_order = CSRStorage(
            32, reset=CMDQ_DEFAULT_RING_ORDER,
            description="Log2 of circular ring capacity (`ring_size = 1 << ring_order`, valid `[5..16]`).",
        )
        self.wptr = DevReadbackCSRStorage(
            32, reset=0,
            description="32-bit monotonic producer write pointer (doorbell); resets to 0 on `cmdq.ctrl.abort` or `engine.ctrl.soft_reset`.",
        )
        self.rptr = CSRStatus(
            32,
            description="32-bit monotonic consumer read/retire pointer (`0` on reset/abort).",
        )
        self.completed_seq = CSRStatus(
            32,
            description="32-bit monotonic `IRQ_FENCE` completion sequence counter (increments after `IRQ_FENCE` descriptor completes and DMA writes drain).",
        )
        self.err_idx = CSRStatus(
            32,
            description="32-bit faulting `rptr` value when `status.err == 1` (`slot = err_idx & ((1 << ring_order) - 1)`).",
        )

        # # #

        if hi_bits == 0:
            base_expr = self.ring_base_lo.storage
            ovf_expr  = (self.ring_base_hi.storage != 0)
        elif hi_bits >= 32:
            base_expr = Cat(self.ring_base_lo.storage, self.ring_base_hi.storage)
            ovf_expr  = Constant(0, 1)
        else:
            base_expr = Cat(self.ring_base_lo.storage, self.ring_base_hi.storage[:hi_bits])
            ovf_expr  = (self.ring_base_hi.storage[hi_bits:32] != 0)

        prev_wptr_st  = Signal(32)
        wptr_ovr_zero = Signal()
        wptr_chg      = Signal()
        eff_wptr      = Signal(32)
        clr_wptr      = Signal()

        self.comb += [
            clr_wptr.eq(self.ctrl.fields.abort | engine.ctrl.fields.soft_reset),
            wptr_chg.eq(self.wptr.re | (self.wptr.storage != prev_wptr_st)),
            eff_wptr.eq(Mux(clr_wptr | (wptr_ovr_zero & ~wptr_chg), Constant(0, 32), self.wptr.storage)),
            self.wptr.dev_rd_data.eq(eff_wptr),

            engine.cmdq_abort_i.eq(self.ctrl.fields.abort),
            engine.cmdq_ring_base_i.eq(base_expr),
            engine.cmdq_ring_base_ovf_i.eq(ovf_expr),
            engine.cmdq_ring_order_i.eq(self.ring_order.storage[0:8]),
            engine.cmdq_ring_order_ovf_i.eq(self.ring_order.storage[8:32] != 0),
            engine.cmdq_wptr_i.eq(eff_wptr),

            self.status.fields.busy.eq(engine.cmdq_busy_o),
            self.status.fields.idle.eq(engine.cmdq_idle_o),
            self.status.fields.err.eq(engine.cmdq_err_o),
            self.status.fields.dma_err.eq(engine.cmdq_dma_err_o),
            self.status.fields.cfg_err.eq(engine.cmdq_cfg_err_o),
            self.status.fields.dma_timeout.eq(engine.cmdq_dma_timeout_o),
            self.status.fields.fifo_depth.eq(engine.cmdq_depth),
            self.status.fields.onchip_kb.eq(int(onchip_kb) & 0xFFFF),
            self.rptr.status.eq(engine.cmdq_rptr_o),
            self.completed_seq.status.eq(engine.cmdq_completed_seq_o),
            self.err_idx.status.eq(engine.cmdq_err_idx_o),
        ]

        self.sync += [
            prev_wptr_st.eq(self.wptr.storage),
            If(clr_wptr,
                wptr_ovr_zero.eq(1),
            ).Elif(wptr_chg,
                wptr_ovr_zero.eq(0),
            ),
        ]


# Vendor-Agnostic `cd_sys <-> cd_npu` Tear-Free Streaming CSR & CommandRing v2 CDC Bridge ----------

class _EngineCDCBridge(LiteXModule):
    """`cd_sys` CSR mirror & non-stop tear-free streaming CDC bridge driving `cd_npu` `TileEngine`.

    Shares 100% of its CSR declarations with `TileEngine` via `attach_engine_csrs()` (zero manual
    CSR duplication) and guarantees:
      1. `cd_sys -> cd_npu` Continuous Tear-Free Forwarder: whenever `wptr` jumps `+N` (even while
         `cd_npu` is actively executing earlier descriptors) or ring/watchdog/`BASE_REG` CSRs change,
         latches a coherent snapshot into `no_retiming` hold FFs for 1 `cd_sys` cycle before toggling
         `fwd_req_tog_sys` across `MultiReg` to `cd_npu` (`0` multi-bit binary metastability tearing).
      2. `cd_npu -> cd_sys` Continuous Tear-Free Snapshot Forwarder: continuously forwards `rptr`,
         `completed_seq`, `err_idx`, queue status, telemetry counters, and `OP_SET_BASE`-updated
         `BASE_REG[0..7]` readbacks back to `cd_sys`, asserting `irq_status.fence_done` / `err_halt`
         on the **exact same `cd_sys` clock edge** that `completed_seq` and `rptr` update (`0` IRQ
         before status-counter CDC reordering).
      3. Zero-blind-window `soft_reset / cmdq_abort` drain fence waiting for `TensorDMA` in-flight
         reads across `LiteDRAMNativePortCDC` to drain completely before releasing `busy`.
    """

    def __init__(self, cfg: HardwareConfig, npu_engine: TileEngine, clock_domain: str):
        addr_bits = cfg.phys_addr_width
        self.cfg  = cfg
        self.irq  = Signal()

        # Single-Source-of-Truth CSRs (`0x00..0xB4`) & `CommandRing v2` interconnect ports.
        attach_engine_csrs(self, cfg, cmdq_depth=npu_engine.cmdq_depth)
        attach_cmdq_engine_ports(self, addr_bits=addr_bits, cmdq_depth=npu_engine.cmdq_depth)

        # Single-tile direct launch pulse synchronizer (`sys -> npu`).
        self.ps_tile_start = PulseSynchronizer("sys", clock_domain)

        # # #

        sync_npu = getattr(self.sync, clock_domain)

        self.comb += [
            *drive_readonly_cap_csrs(self, cfg, cmdq_depth=npu_engine.cmdq_depth),
            npu_engine.cdc_mode_i.eq(1),
        ]

        flags_word_sys = Signal(32)
        quant_word_sys = Signal(32)
        self.comb += [
            flags_word_sys.eq(pack_engine_flags_expr(self.flags)),
            quant_word_sys.eq(pack_engine_quant_expr(self.quant_cfg)),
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
            self.addr_space_cfg.storage,
        ]
        sys_cfg_hold = [Signal(32, name=f"cdc_sys_cfg{i}", reset_less=True) for i in range(16)]
        npu_cfg_reg  = [Signal(32, name=f"cdc_npu_cfg{i}", reset_less=True) for i in range(16)]

        # `cd_sys` `BASE_REG[0..7]` CSR dirty-mask & live readback mirror (`16 x 32-bit` halves).
        # Uses a compact single-word write channel `(bwe, bidx_4b, bdat_32b)` (`cd_sys -> cd_npu`)
        # and a single-space `OP_SET_BASE` readback event channel `(space_3b, lo_32b, hi_32b)`
        # (`cd_npu -> cd_sys`) to avoid triple 512-bit cross-clock hold arrays & wide muxes.
        sys_base_csrs   = [csr for pair in self.base_reg_pairs for csr in pair]
        prev_bcsr_sys   = [Signal(32, name=f"cdc_prev_bcsr_{k}") for k in range(16)]
        sys_eff_base    = [Signal(32, name=f"cdc_sys_ebase_{k}") for k in range(16)]
        bchg_sys        = [Signal(    name=f"cdc_bchg_sys_{k}")  for k in range(16)]
        eff_b_now_sys   = [Signal(32, name=f"cdc_ebnow_sys_{k}") for k in range(16)]
        sys_base_dirty  = Signal(16)

        for k, csr_k in enumerate(sys_base_csrs):
            self.comb += [
                bchg_sys[k].eq(csr_k.re | (csr_k.storage != prev_bcsr_sys[k])),
                eff_b_now_sys[k].eq(Mux(bchg_sys[k], csr_k.storage, sys_eff_base[k])),
                csr_k.dev_rd_data.eq(eff_b_now_sys[k]),
            ]

        # `cd_sys -> cd_npu` tear-free hold registers (`no_retiming`).
        fwd_wptr_hold     = Signal(32,        reset=0)
        fwd_rbase_hold    = Signal(addr_bits, reset=0)
        fwd_rovf_hold     = Signal(           reset=0)
        fwd_rord_hold     = Signal(8,         reset=CMDQ_DEFAULT_RING_ORDER)
        fwd_rord_ovf_hold = Signal(           reset=0)
        fwd_wd_hold       = Signal(32,        reset=LITENPU_DMA_TIMEOUT_DEFAULT)
        fwd_bwe_hold      = Signal(           reset=0)
        fwd_bidx_hold     = Signal(4,         reset_less=True)
        fwd_bval_hold     = Signal(32,        reset_less=True)

        tile_wd_hold      = Signal(32, reset=LITENPU_DMA_TIMEOUT_DEFAULT)

        npu_wptr_reg      = Signal(32,        reset=0)
        npu_rbase_reg     = Signal(addr_bits, reset=0)
        npu_rovf_reg      = Signal(           reset=0)
        npu_rord_reg      = Signal(8,         reset=CMDQ_DEFAULT_RING_ORDER)
        npu_rord_ovf_reg  = Signal(           reset=0)
        npu_wd_reg        = Signal(32,        reset=LITENPU_DMA_TIMEOUT_DEFAULT)
        npu_bwe_pulse     = Signal(           reset=0)
        npu_bidx_reg      = Signal(4,         reset_less=True)
        npu_bdat_reg      = Signal(32,        reset_less=True)

        # `cd_npu -> cd_sys` tear-free snapshot & `OP_SET_BASE` event hold registers (`no_retiming`).
        snap_rptr_hold    = Signal(32, reset=0)
        snap_seq_hold     = Signal(32, reset=0)
        snap_eidx_hold    = Signal(32, reset=0)
        snap_ecnt_hold    = Signal(16, reset=0)
        snap_sts_hold     = Signal(6,  reset=0b000010)  # `idle = 1`
        snap_cyc_hold     = Signal(32, reset=0)
        snap_stl_hold     = Signal(32, reset=0)
        snap_wptr_hold    = Signal(32, reset=0)
        snap_total_busy_lo_hold  = Signal(32, reset=0)
        snap_total_busy_hi_hold  = Signal(32, reset=0)
        snap_total_stall_lo_hold = Signal(32, reset=0)
        snap_total_stall_hi_hold = Signal(32, reset=0)

        opb_dirty_npu     = Signal(7,  reset=0)
        opb_space_hold    = Signal(3,  reset_less=True)
        opb_lo_hold       = Signal(32, reset_less=True)
        opb_hi_hold       = Signal(32, reset_less=True)
        opb_arm_npu       = Signal(    reset=0)
        opb_req_tog_npu   = Signal(    reset=0)
        opb_ack_tog_npu   = Signal(    reset=0)
        opb_req_tog_sys   = Signal(    reset=0)
        opb_ack_tog_sys   = Signal(    reset=0)

        for s in (
            *sys_cfg_hold, *npu_cfg_reg,
            fwd_wptr_hold, fwd_rbase_hold, fwd_rovf_hold, fwd_rord_hold, fwd_rord_ovf_hold,
            fwd_wd_hold, fwd_bwe_hold, fwd_bidx_hold, fwd_bval_hold,
            tile_wd_hold,
            npu_wptr_reg, npu_rbase_reg, npu_rovf_reg, npu_rord_reg, npu_rord_ovf_reg,
            npu_wd_reg, npu_bidx_reg, npu_bdat_reg,
            snap_rptr_hold, snap_seq_hold, snap_eidx_hold, snap_ecnt_hold,
            snap_sts_hold, snap_cyc_hold, snap_stl_hold,
            snap_wptr_hold, snap_total_busy_lo_hold, snap_total_busy_hi_hold,
            snap_total_stall_lo_hold, snap_total_stall_hi_hold,
            opb_space_hold, opb_lo_hold, opb_hi_hold,
        ):
            s.attr.add("no_retiming")

        # Handshake toggles & state registers.
        dma_draining_sys  = Signal()
        rst_trig_sys      = Signal()
        rst_fence_sys     = Signal()
        rst_inflight_sys  = Signal()
        rst_arm_sys       = Signal()
        rst_pend_srst_sys = Signal()
        rst_pend_abrt_sys = Signal()
        rst_req_tog_sys   = Signal()
        rst_ack_tog_sys   = Signal()
        rst_req_srst_sys  = Signal(reset_less=True)
        rst_req_abrt_sys  = Signal(reset_less=True)
        for s in (rst_req_srst_sys, rst_req_abrt_sys):
            s.attr.add("no_retiming")

        fwd_arm_sys           = Signal()
        fwd_req_tog_sys       = Signal()
        fwd_ack_tog_sys       = Signal()
        fwd_sent_wptr         = Signal(32,        reset=0)
        fwd_sent_rbase        = Signal(addr_bits, reset=0)
        fwd_sent_rovf         = Signal(           reset=0)
        fwd_sent_rord         = Signal(8,         reset=CMDQ_DEFAULT_RING_ORDER)
        fwd_sent_rord_ovf     = Signal(           reset=0)
        fwd_sent_wd           = Signal(32,        reset=LITENPU_DMA_TIMEOUT_DEFAULT)

        snap_req_tog_sys      = Signal()
        snap_ack_tog_sys      = Signal()
        sys_rptr              = Signal(32, reset=0)
        sys_completed_seq     = Signal(32, reset=0)
        sys_err_idx           = Signal(32, reset=0)
        sys_err_cnt           = Signal(16, reset=0)
        sys_cmdq_busy_snap    = Signal(    reset=0)
        sys_cmdq_err          = Signal(    reset=0)
        sys_cmdq_derr         = Signal(    reset=0)
        sys_cmdq_cerr         = Signal(    reset=0)
        sys_cmdq_terr         = Signal(    reset=0)
        sys_cmdq_cyc          = Signal(32, reset=0)
        sys_cmdq_stl          = Signal(32, reset=0)
        sys_perf_wptr         = Signal(32, reset=0)
        sys_total_busy_lo     = Signal(32, reset=0)
        sys_total_busy_hi     = Signal(32, reset=0)
        sys_total_stall_lo    = Signal(32, reset=0)
        sys_total_stall_hi    = Signal(32, reset=0)
        self.sys_total_busy_lo  = sys_total_busy_lo
        self.sys_total_busy_hi  = sys_total_busy_hi
        self.sys_total_stall_lo = sys_total_stall_lo
        self.sys_total_stall_hi = sys_total_stall_hi

        tile_inflight_sys     = Signal()
        tile_req_tog_sys      = Signal()
        tile_ack_tog_sys      = Signal()
        tile_done_sys         = Signal()
        tile_derr_sys         = Signal()
        tile_cerr_sys         = Signal()
        tile_terr_sys         = Signal()
        tile_cyc_sys          = Signal(32)
        tile_stl_sys          = Signal(32)
        use_cmdq_perf_sys     = Signal()

        # `cd_npu` toggles & state registers.
        rst_req_tog_npu   = Signal()
        rst_ack_tog_npu   = Signal()
        rst_target_npu    = Signal()
        rst_state_npu     = Signal(2)
        soft_rst_npu_buf  = Signal()
        cmdq_abrt_npu_buf = Signal()
        soft_rst_npu_buf.attr.add(("max_fanout", "32"))
        cmdq_abrt_npu_buf.attr.add(("max_fanout", "32"))

        fwd_req_tog_npu   = Signal()
        fwd_ack_tog_npu   = Signal()

        snap_arm_npu      = Signal()
        snap_req_tog_npu  = Signal()
        snap_ack_tog_npu  = Signal()
        npu_cmdq_err_prev = Signal()
        npu_err_cnt       = Signal(16)

        tile_start_npu_d1 = Signal()
        tile_running_npu  = Signal()
        tile_ack_arm_npu  = Signal()
        tile_ack_tog_npu  = Signal()
        npu_tile_derr     = Signal(reset_less=True)
        npu_tile_cerr     = Signal(reset_less=True)
        npu_tile_terr     = Signal(reset_less=True)
        npu_tile_cyc      = Signal(32, reset_less=True)
        npu_tile_stl      = Signal(32, reset_less=True)
        for s in (npu_tile_derr, npu_tile_cerr, npu_tile_terr, npu_tile_cyc, npu_tile_stl):
            s.attr.add("no_retiming")

        self.specials += [
            MultiReg(rst_req_tog_sys,            rst_req_tog_npu,  odomain=clock_domain),
            MultiReg(rst_ack_tog_npu,            rst_ack_tog_sys,  odomain="sys"),
            MultiReg(fwd_req_tog_sys,            fwd_req_tog_npu,  odomain=clock_domain),
            MultiReg(fwd_ack_tog_npu,            fwd_ack_tog_sys,  odomain="sys"),
            MultiReg(snap_req_tog_npu,           snap_req_tog_sys, odomain="sys"),
            MultiReg(snap_ack_tog_sys,           snap_ack_tog_npu, odomain=clock_domain),
            MultiReg(opb_req_tog_npu,            opb_req_tog_sys,  odomain="sys"),
            MultiReg(opb_ack_tog_sys,            opb_ack_tog_npu,  odomain=clock_domain),
            MultiReg(tile_ack_tog_npu,           tile_ack_tog_sys, odomain="sys"),
            MultiReg(npu_engine.dma_draining,    dma_draining_sys, odomain="sys"),
        ]

        # Wire `cd_npu` shadow registers & pulses into `npu_engine`.
        fl_npu = npu_cfg_reg[0]
        qt_npu = npu_cfg_reg[8]
        self.comb += [
            npu_engine.ctrl.fields.start.eq(tile_start_npu_d1),
            npu_engine.ctrl.fields.soft_reset.eq(soft_rst_npu_buf),

            npu_engine.cmdq_abort_i.eq(cmdq_abrt_npu_buf),
            npu_engine.cmdq_ring_base_i.eq(npu_rbase_reg),
            npu_engine.cmdq_ring_base_ovf_i.eq(npu_rovf_reg),
            npu_engine.cmdq_ring_order_i.eq(npu_rord_reg),
            npu_engine.cmdq_ring_order_ovf_i.eq(npu_rord_ovf_reg),
            npu_engine.cmdq_wptr_i.eq(npu_wptr_reg),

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
            npu_engine.quant_cfg.fields.reuse_lut.eq(qt_npu[27]),

            npu_engine.in2_base.storage.eq(npu_cfg_reg[9]),
            npu_engine.in2_stride.storage.eq(npu_cfg_reg[10]),
            npu_engine.spatial_cfg.storage.eq(npu_cfg_reg[11]),
            npu_engine.window_cfg.storage.eq(npu_cfg_reg[12]),
            npu_engine.pad_zp_cfg.storage.eq(npu_cfg_reg[13]),
            npu_engine.tile_coord.storage.eq(npu_cfg_reg[14]),
            npu_engine.addr_space_cfg.storage.eq(npu_cfg_reg[15]),
            npu_engine.dma_timeout_cycles.storage.eq(npu_wd_reg),

            npu_engine.cdc_csr_base_we_i.eq(npu_bwe_pulse),
            npu_engine.cdc_csr_base_idx_i.eq(npu_bidx_reg),
            npu_engine.cdc_csr_base_dat_i.eq(npu_bdat_reg),
        ]

        # `cd_npu` live snapshot vector, single-space `OP_SET_BASE` arbiter & dirty detection.
        npu_err_settled  = Signal()
        npu_live_sts     = Signal(6)
        snap_dirty_npu   = Signal()
        opb_has_pend_npu = Signal()
        opb_sel_space    = Signal(3)
        opb_sel_lo       = Signal(32)
        opb_sel_hi       = Signal(32)
        opb_pend_mask    = Signal(7)
        npu_perf_snap_tick_cnt = Signal(10, reset=0)
        npu_perf_snap_tick     = Signal()
        npu_slow_dirty_pending = Signal(reset=0)
        npu_fast_dirty         = Signal()
        npu_perf_slow_changed  = Signal()
        npu_snap_chan_idle     = Signal()
        npu_snap_capture       = Signal()
        npu_snap_cyc_src       = Signal(32)
        npu_snap_stl_src       = Signal(32)
        npu_snap_perf_clear    = Signal()

        self.comb += [
            opb_pend_mask.eq(opb_dirty_npu),
            opb_has_pend_npu.eq(opb_pend_mask != 0),
        ]
        opb_idx_chain = opb_sel_space.eq(0)
        for s_i in reversed(range(7)):
            opb_idx_chain = If(opb_pend_mask[s_i], opb_sel_space.eq(s_i)).Else(opb_idx_chain)
        opb_val_cases = {
            s_i: [
                opb_sel_lo.eq(npu_engine.eff_base_lo_o[s_i]),
                opb_sel_hi.eq(npu_engine.eff_base_hi_o[s_i]),
            ]
            for s_i in range(7)
        }
        opb_val_cases["default"] = [
            opb_sel_lo.eq(npu_engine.eff_base_lo_o[0]),
            opb_sel_hi.eq(npu_engine.eff_base_hi_o[0]),
        ]
        self.comb += [
            opb_idx_chain,
            Case(opb_sel_space, opb_val_cases),
            npu_err_settled.eq(
                npu_engine.cmdq_err_o &
                ~npu_engine.dma_draining &
                ~npu_engine.cmdq_busy_o &
                ~npu_engine.status.fields.busy
            ),
            # Hold `busy = 1` in snapshot while `opb` readbacks are still flushing to `cd_sys`
            # so `rptr / completed_seq / idle` never overtake an `OP_SET_BASE` readback update!
            npu_live_sts.eq(
                Cat(
                    npu_engine.cmdq_busy_o | (npu_engine.cmdq_err_o & ~npu_err_settled) |
                    opb_has_pend_npu | opb_arm_npu | (opb_req_tog_npu != opb_ack_tog_npu),
                    npu_engine.cmdq_idle_o & ~opb_has_pend_npu & ~opb_arm_npu & (opb_req_tog_npu == opb_ack_tog_npu),
                    npu_err_settled,
                    npu_err_settled & npu_engine.cmdq_dma_err_o,
                    npu_err_settled & npu_engine.cmdq_cfg_err_o,
                    npu_err_settled & npu_engine.cmdq_dma_timeout_o,
                )
            ),
            snap_dirty_npu.eq(
                ~opb_has_pend_npu & ~opb_arm_npu & (opb_req_tog_npu == opb_ack_tog_npu) &
                (
                    npu_fast_dirty |
                    (npu_snap_chan_idle & npu_slow_dirty_pending)
                )
            ),
            npu_fast_dirty.eq(
                (npu_engine.cmdq_rptr_o != snap_rptr_hold) |
                (npu_engine.cmdq_completed_seq_o != snap_seq_hold) |
                (npu_err_cnt != snap_ecnt_hold) |
                (npu_live_sts != snap_sts_hold) |
                (npu_wptr_reg != snap_wptr_hold)
            ),
            npu_perf_snap_tick.eq(npu_perf_snap_tick_cnt == ((1 << 10) - 1)),
            npu_perf_slow_changed.eq(
                (npu_engine.perf_cycles.status != snap_cyc_hold) |
                (npu_engine.perf_stall_cycles.status != snap_stl_hold) |
                (npu_engine.total_busy_cycles_lo != snap_total_busy_lo_hold) |
                (npu_engine.total_busy_cycles_hi != snap_total_busy_hi_hold) |
                (npu_engine.total_stall_cycles_lo != snap_total_stall_lo_hold) |
                (npu_engine.total_stall_cycles_hi != snap_total_stall_hi_hold)
            ),
            npu_snap_chan_idle.eq(
                (snap_req_tog_npu == snap_ack_tog_npu) & ~snap_arm_npu
            ),
            npu_snap_capture.eq(
                (rst_state_npu == 0) &
                (rst_req_tog_npu == rst_ack_tog_npu) &
                npu_snap_chan_idle & snap_dirty_npu
            ),
            npu_snap_cyc_src.eq(
                Mux(
                    npu_engine.cmd_ring.active,
                    npu_engine.cmd_ring.batch_cycles,
                    npu_engine.perf_cycles.status,
                )
            ),
            npu_snap_stl_src.eq(
                Mux(
                    npu_engine.cmd_ring.active,
                    npu_engine.cmd_ring.batch_stall_cycles,
                    npu_engine.perf_stall_cycles.status,
                )
            ),
            # Clear per-activation perf only for a new activation starting from idle (stale old
            # final must not be published under a new wptr); appends while the same CommandRing
            # batch is busy capture live `batch_cycles` progress immediately.
            npu_snap_perf_clear.eq(
                (npu_wptr_reg != snap_wptr_hold) & ~npu_engine.cmd_ring.active
            ),
        ]

        # `cd_npu` state machine: reset/abort drain fence, continuous `fwd` receiver, `opb` & `snap` senders.
        sync_npu += [
            soft_rst_npu_buf.eq(0),
            cmdq_abrt_npu_buf.eq(0),
            tile_start_npu_d1.eq(0),
            npu_bwe_pulse.eq(0),
            npu_perf_snap_tick_cnt.eq(npu_perf_snap_tick_cnt + 1),
            If(npu_snap_capture,
                npu_slow_dirty_pending.eq(0),
            ).Elif(npu_perf_snap_tick & npu_perf_slow_changed,
                npu_slow_dirty_pending.eq(1),
            ),

            If(rst_state_npu == 1,
                tile_running_npu.eq(0),
                tile_ack_arm_npu.eq(0),
                snap_arm_npu.eq(0),
                opb_arm_npu.eq(0),
                opb_dirty_npu.eq(0),
                npu_wptr_reg.eq(0),
                npu_cmdq_err_prev.eq(0),
                npu_err_cnt.eq(0),
                snap_rptr_hold.eq(0),
                snap_seq_hold.eq(0),
                snap_eidx_hold.eq(0),
                snap_ecnt_hold.eq(0),
                snap_sts_hold.eq(0b000010),
                snap_wptr_hold.eq(0),
                snap_cyc_hold.eq(0),
                snap_stl_hold.eq(0),
                rst_state_npu.eq(2),
            ).Elif(rst_state_npu == 2,
                tile_running_npu.eq(0),
                tile_ack_arm_npu.eq(0),
                snap_arm_npu.eq(0),
                opb_arm_npu.eq(0),
                opb_dirty_npu.eq(0),
                If(fwd_req_tog_npu != fwd_ack_tog_npu,
                    npu_wd_reg.eq(fwd_wd_hold),
                    npu_bwe_pulse.eq(fwd_bwe_hold),
                    npu_bidx_reg.eq(fwd_bidx_hold),
                    npu_bdat_reg.eq(fwd_bval_hold),
                    fwd_ack_tog_npu.eq(fwd_req_tog_npu),
                ),
                If(
                    ~npu_engine.dma_draining &
                    ~npu_engine.status.fields.busy &
                    ~npu_engine.cmdq_busy_o,
                    rst_ack_tog_npu.eq(rst_target_npu),
                    rst_state_npu.eq(0),
                ),
            ).Elif(rst_req_tog_npu != rst_ack_tog_npu,
                rst_target_npu.eq(rst_req_tog_npu),
                soft_rst_npu_buf.eq(rst_req_srst_sys),
                cmdq_abrt_npu_buf.eq(rst_req_abrt_sys),
                tile_running_npu.eq(0),
                tile_ack_arm_npu.eq(0),
                snap_arm_npu.eq(0),
                opb_arm_npu.eq(0),
                opb_dirty_npu.eq(0),
                npu_wptr_reg.eq(0),
                rst_state_npu.eq(1),
            ).Else(
                # Track rising edge of settled `cmdq_err` in `cd_npu`.
                npu_cmdq_err_prev.eq(npu_err_settled),
                If(npu_err_settled & ~npu_cmdq_err_prev,
                    npu_err_cnt.eq(npu_err_cnt + 1),
                ),

                # 1) Receive continuous tear-free `cd_sys -> cd_npu` `wptr` & single-word `BASE_REG` updates.
                If(fwd_req_tog_npu != fwd_ack_tog_npu,
                    npu_wptr_reg.eq(fwd_wptr_hold),
                    npu_rbase_reg.eq(fwd_rbase_hold),
                    npu_rovf_reg.eq(fwd_rovf_hold),
                    npu_rord_reg.eq(fwd_rord_hold),
                    npu_rord_ovf_reg.eq(fwd_rord_ovf_hold),
                    npu_wd_reg.eq(fwd_wd_hold),
                    npu_bwe_pulse.eq(fwd_bwe_hold),
                    npu_bidx_reg.eq(fwd_bidx_hold),
                    npu_bdat_reg.eq(fwd_bval_hold),
                    fwd_ack_tog_npu.eq(fwd_req_tog_npu),
                ).Elif(self.ps_tile_start.o,
                    npu_wd_reg.eq(tile_wd_hold),
                ),

                # 2) Direct single-tile CSR execution path (`npu_cfg_reg` uses dedicated single-CE below).
                If(self.ps_tile_start.o,
                    tile_start_npu_d1.eq(1),
                ),
                If(tile_start_npu_d1,
                    tile_running_npu.eq(1),
                ).Elif(tile_running_npu & ~npu_engine.status.fields.busy & npu_engine.status.fields.done,
                    tile_running_npu.eq(0),
                    npu_tile_derr.eq(npu_engine.status.fields.dma_err),
                    npu_tile_cerr.eq(npu_engine.status.fields.cfg_err),
                    npu_tile_terr.eq(npu_engine.status.fields.dma_timeout),
                    npu_tile_cyc.eq(npu_engine.perf_cycles.status),
                    npu_tile_stl.eq(npu_engine.perf_stall_cycles.status),
                    tile_ack_arm_npu.eq(1),
                ),
                If(tile_ack_arm_npu,
                    tile_ack_arm_npu.eq(0),
                    tile_ack_tog_npu.eq(~tile_ack_tog_npu),
                ),

                # 3) Single-space `OP_SET_BASE` readback event sender (`cd_npu -> cd_sys`).
                *[
                    If(npu_engine.op_base_ev_we_o & (npu_engine.op_base_ev_space_o == s_i),
                        opb_dirty_npu[s_i].eq(1),
                    ).Elif(
                        ~opb_arm_npu & (opb_req_tog_npu == opb_ack_tog_npu) &
                        opb_has_pend_npu & (opb_sel_space == s_i),
                        opb_dirty_npu[s_i].eq(0),
                    )
                    for s_i in range(7)
                ],
                If(opb_arm_npu,
                    opb_arm_npu.eq(0),
                    opb_req_tog_npu.eq(~opb_req_tog_npu),
                ).Elif((opb_req_tog_npu == opb_ack_tog_npu) & opb_has_pend_npu,
                    opb_space_hold.eq(opb_sel_space),
                    opb_lo_hold.eq(opb_sel_lo),
                    opb_hi_hold.eq(opb_sel_hi),
                    opb_arm_npu.eq(1),
                ),

                # 4) Continuous tear-free `cd_npu -> cd_sys` status/pointer/counter snapshot sender.
                If(snap_arm_npu,
                    snap_arm_npu.eq(0),
                    snap_req_tog_npu.eq(~snap_req_tog_npu),
                ).Elif((snap_req_tog_npu == snap_ack_tog_npu) & snap_dirty_npu,
                    snap_rptr_hold.eq(npu_engine.cmdq_rptr_o),
                    snap_seq_hold.eq(npu_engine.cmdq_completed_seq_o),
                    snap_eidx_hold.eq(npu_engine.cmdq_err_idx_o),
                    snap_ecnt_hold.eq(Mux(npu_err_settled & ~npu_cmdq_err_prev, npu_err_cnt + 1, npu_err_cnt)),
                    snap_sts_hold.eq(npu_live_sts),
                    snap_wptr_hold.eq(npu_wptr_reg),
                    # A new `wptr` activation must never publish the previous activation's final
                    # per-activation counts under the new wptr; appends during an active batch
                    # keep live `batch_cycles` progress instead of being zeroed.
                    snap_cyc_hold.eq(
                        Mux(npu_snap_perf_clear, Constant(0, 32), npu_snap_cyc_src)
                    ),
                    snap_stl_hold.eq(
                        Mux(npu_snap_perf_clear, Constant(0, 32), npu_snap_stl_src)
                    ),
                    snap_total_busy_lo_hold.eq(npu_engine.total_busy_cycles_lo),
                    snap_total_busy_hi_hold.eq(npu_engine.total_busy_cycles_hi),
                    snap_total_stall_lo_hold.eq(npu_engine.total_stall_cycles_lo),
                    snap_total_stall_hi_hold.eq(npu_engine.total_stall_cycles_hi),
                    snap_arm_npu.eq(1),
                ),
            ),
        ]

        npu_latch_cfg = Signal()
        self.comb += npu_latch_cfg.eq(
            (rst_state_npu == 0) & (rst_req_tog_npu == rst_ack_tog_npu) & self.ps_tile_start.o
        )
        sync_npu += If(npu_latch_cfg,
            *[npu_cfg_reg[i].eq(sys_cfg_hold[i]) for i in range(16)],
        )

        # `cd_sys` control, single-word `BASE_REG` forwarder, snapshot/`opb` receiver & W1C IRQ logic.
        tile_req_sys        = Signal()
        tile_pend_sys       = Signal()
        tile_fire_sys       = Signal()
        fwd_idle_sys        = Signal()
        sys_has_unretired   = Signal()
        eff_cmdq_busy_sys   = Signal()
        fwd_need_send_sys   = Signal()
        fwd_latch_sys       = Signal()
        snap_arrive_sys     = Signal()
        opb_arrive_sys      = Signal()
        fence_set_pulse_sys = Signal()
        err_set_pulse_sys   = Signal()
        tile_err_pulse_sys  = Signal()
        cur_dirty_mask_sys  = Signal(16)
        has_dirty_base_sys  = Signal()
        rem_dirty_base_sys  = Signal(16)
        sel_bidx_sys        = Signal(4)
        sel_bval_sys        = Signal(32)
        sel_bclr_mask_sys   = Signal(16)
        sys_cmdq_cyc_vis    = Signal(32)
        sys_cmdq_stl_vis    = Signal(32)
        tile_cyc_vis        = Signal(32)
        tile_stl_vis        = Signal(32)

        bidx_chain = sel_bidx_sys.eq(0)
        for k_i in reversed(range(16)):
            bidx_chain = If(cur_dirty_mask_sys[k_i], sel_bidx_sys.eq(k_i)).Else(bidx_chain)
        bval_cases = {
            k_i: [
                sel_bval_sys.eq(eff_b_now_sys[k_i]),
                sel_bclr_mask_sys.eq(Mux(has_dirty_base_sys, Constant(1 << k_i, 16), Constant(0, 16))),
            ]
            for k_i in range(16)
        }

        self.comb += [
            bidx_chain,
            Case(sel_bidx_sys, bval_cases),
            rst_trig_sys.eq(self.ctrl.fields.soft_reset | self.cmdq_abort_i),
            rst_fence_sys.eq(rst_trig_sys | rst_inflight_sys | rst_pend_srst_sys | rst_pend_abrt_sys),
            sys_has_unretired.eq((self.cmdq_wptr_i != sys_rptr) & ~sys_cmdq_err),
            eff_cmdq_busy_sys.eq(sys_cmdq_busy_snap | sys_has_unretired | dma_draining_sys | rst_fence_sys),

            cur_dirty_mask_sys.eq(sys_base_dirty | Cat(*bchg_sys)),
            has_dirty_base_sys.eq(cur_dirty_mask_sys != 0),
            rem_dirty_base_sys.eq(cur_dirty_mask_sys & ~sel_bclr_mask_sys),
            fwd_idle_sys.eq(~has_dirty_base_sys & ~fwd_arm_sys & (fwd_req_tog_sys == fwd_ack_tog_sys)),

            tile_req_sys.eq(
                self.ctrl.fields.start & ~rst_trig_sys & ~rst_fence_sys &
                ~tile_pend_sys & ~tile_inflight_sys & ~eff_cmdq_busy_sys & ~dma_draining_sys
            ),
            tile_fire_sys.eq(
                ~rst_trig_sys & ~rst_fence_sys & fwd_idle_sys & (tile_req_sys | tile_pend_sys)
            ),
            self.ps_tile_start.i.eq(tile_fire_sys),

            fwd_need_send_sys.eq(
                (self.cmdq_wptr_i != fwd_sent_wptr) |
                (self.cmdq_ring_base_i != fwd_sent_rbase) |
                (self.cmdq_ring_base_ovf_i != fwd_sent_rovf) |
                (self.cmdq_ring_order_i != fwd_sent_rord) |
                (self.cmdq_ring_order_ovf_i != fwd_sent_rord_ovf) |
                (self.dma_timeout_cycles.storage != fwd_sent_wd) |
                has_dirty_base_sys
            ),
            fwd_latch_sys.eq(
                ~rst_trig_sys & ~rst_fence_sys & ~tile_fire_sys &
                ~fwd_arm_sys & (fwd_req_tog_sys == fwd_ack_tog_sys) & fwd_need_send_sys
            ),
            snap_arrive_sys.eq(~rst_trig_sys & ~rst_fence_sys & (snap_req_tog_sys != snap_ack_tog_sys)),
            opb_arrive_sys.eq(~rst_trig_sys & ~rst_fence_sys & (opb_req_tog_sys != opb_ack_tog_sys)),

            tile_err_pulse_sys.eq(
                ~rst_trig_sys & ~rst_fence_sys &
                tile_inflight_sys & (tile_ack_tog_sys == tile_req_tog_sys) &
                (npu_tile_derr | npu_tile_cerr | npu_tile_terr)
            ),
            # Strict CDC ordering guarantee: `fence_done` / `err_halt` pulse on the EXACT `cd_sys`
            # edge that updates `sys_completed_seq`, `sys_rptr`, `sys_err_idx`, and `sys_cmdq_*`!
            fence_set_pulse_sys.eq(snap_arrive_sys & (snap_seq_hold != sys_completed_seq)),
            err_set_pulse_sys.eq((snap_arrive_sys & (snap_ecnt_hold != sys_err_cnt)) | tile_err_pulse_sys),

            self.status.fields.busy.eq(tile_pend_sys | tile_inflight_sys | dma_draining_sys | rst_fence_sys),
            self.status.fields.done.eq(tile_done_sys),
            self.status.fields.dma_err.eq(tile_derr_sys),
            self.status.fields.cfg_err.eq(tile_cerr_sys),
            self.status.fields.dma_timeout.eq(tile_terr_sys),
            sys_cmdq_cyc_vis.eq(
                Mux(sys_perf_wptr == self.cmdq_wptr_i, sys_cmdq_cyc, Constant(0, 32))
            ),
            sys_cmdq_stl_vis.eq(
                Mux(sys_perf_wptr == self.cmdq_wptr_i, sys_cmdq_stl, Constant(0, 32))
            ),
            tile_cyc_vis.eq(
                Mux(tile_pend_sys | tile_inflight_sys, Constant(0, 32), tile_cyc_sys)
            ),
            tile_stl_vis.eq(
                Mux(tile_pend_sys | tile_inflight_sys, Constant(0, 32), tile_stl_sys)
            ),
            self.perf_cycles.status.eq(Mux(use_cmdq_perf_sys, sys_cmdq_cyc_vis, tile_cyc_vis)),
            self.perf_stall_cycles.status.eq(Mux(use_cmdq_perf_sys, sys_cmdq_stl_vis, tile_stl_vis)),

            self.cmdq_busy_o.eq(eff_cmdq_busy_sys),
            self.cmdq_idle_o.eq(~eff_cmdq_busy_sys & ~(sys_cmdq_err & ~rst_trig_sys)),
            self.cmdq_err_o.eq(sys_cmdq_err & ~rst_trig_sys),
            self.cmdq_dma_err_o.eq(sys_cmdq_derr & ~rst_trig_sys),
            self.cmdq_cfg_err_o.eq(sys_cmdq_cerr & ~rst_trig_sys),
            self.cmdq_dma_timeout_o.eq(sys_cmdq_terr & ~rst_trig_sys),
            self.cmdq_rptr_o.eq(Mux(rst_trig_sys, Constant(0, 32), sys_rptr)),
            self.cmdq_completed_seq_o.eq(Mux(rst_trig_sys, Constant(0, 32), sys_completed_seq)),
            self.cmdq_err_idx_o.eq(Mux(rst_trig_sys, Constant(0, 32), sys_err_idx)),
        ]
        build_w1c_irq_logic(self, fence_set_pulse_sys, err_set_pulse_sys)

        for k, csr_k in enumerate(sys_base_csrs):
            opb_match_stmts = []
            if (k // 2) < 7:
                opb_val_sig = opb_lo_hold if (k % 2 == 0) else opb_hi_hold
                opb_match_stmts.append(
                    If(opb_arrive_sys & (opb_space_hold == (k // 2)) & ~sys_base_dirty[k],
                        sys_eff_base[k].eq(opb_val_sig),
                    )
                )
            self.sync += [
                prev_bcsr_sys[k].eq(csr_k.storage),
                If(bchg_sys[k],
                    sys_eff_base[k].eq(csr_k.storage),
                    If(fwd_latch_sys & sel_bclr_mask_sys[k],
                        sys_base_dirty[k].eq(0),
                    ).Else(
                        sys_base_dirty[k].eq(1),
                    ),
                ).Else(
                    If(fwd_latch_sys & sel_bclr_mask_sys[k],
                        sys_base_dirty[k].eq(0),
                    ),
                    *opb_match_stmts,
                ),
            ]

        self.sync += If(tile_req_sys,
            *[sys_cfg_hold[i].eq(sys_cfg_srcs[i]) for i in range(16)],
        )

        self.sync += [
            # 1) Zero-blind-window reset/abort drain fence.
            If(~rst_inflight_sys,
                If(rst_trig_sys | rst_pend_srst_sys | rst_pend_abrt_sys,
                    rst_req_srst_sys.eq(self.ctrl.fields.soft_reset | rst_pend_srst_sys),
                    rst_req_abrt_sys.eq(self.cmdq_abort_i | rst_pend_abrt_sys),
                    rst_pend_srst_sys.eq(0),
                    rst_pend_abrt_sys.eq(0),
                    rst_inflight_sys.eq(1),
                    rst_arm_sys.eq(1),
                ),
            ).Elif(rst_arm_sys,
                rst_arm_sys.eq(0),
                rst_req_tog_sys.eq(~rst_ack_tog_sys),
                If(self.ctrl.fields.soft_reset,
                    rst_pend_srst_sys.eq(1),
                ),
                If(self.cmdq_abort_i,
                    rst_pend_abrt_sys.eq(1),
                ),
            ).Else(
                If(rst_ack_tog_sys == rst_req_tog_sys,
                    If(rst_trig_sys | rst_pend_srst_sys | rst_pend_abrt_sys,
                        rst_req_srst_sys.eq(self.ctrl.fields.soft_reset | rst_pend_srst_sys),
                        rst_req_abrt_sys.eq(self.cmdq_abort_i | rst_pend_abrt_sys),
                        rst_pend_srst_sys.eq(0),
                        rst_pend_abrt_sys.eq(0),
                        rst_inflight_sys.eq(1),
                        rst_arm_sys.eq(1),
                    ).Else(
                        rst_inflight_sys.eq(0),
                        tile_req_tog_sys.eq(tile_ack_tog_sys),
                        fwd_req_tog_sys.eq(fwd_ack_tog_sys),
                        snap_ack_tog_sys.eq(snap_req_tog_sys),
                        opb_ack_tog_sys.eq(opb_req_tog_sys),
                    ),
                ).Else(
                    If(self.ctrl.fields.soft_reset,
                        rst_pend_srst_sys.eq(1),
                    ),
                    If(self.cmdq_abort_i,
                        rst_pend_abrt_sys.eq(1),
                    ),
                ),
            ),

            # 2) `cd_sys` execution, forwarder & snapshot/`opb` capture state.
            If(rst_trig_sys,
                tile_pend_sys.eq(0),
                tile_inflight_sys.eq(0),
                tile_req_tog_sys.eq(tile_ack_tog_sys),
                tile_done_sys.eq(0),
                tile_derr_sys.eq(0),
                tile_cerr_sys.eq(0),
                If(self.ctrl.fields.soft_reset,
                    tile_terr_sys.eq(0),
                    tile_cyc_sys.eq(0),
                    tile_stl_sys.eq(0),
                ),
                # Reset/abort clears the sys-side per-activation cmdq perf & wptr generation so
                # reusing the same wptr before a wptr=0 snapshot cannot expose pre-abort cycles.
                sys_cmdq_cyc.eq(0),
                sys_cmdq_stl.eq(0),
                sys_perf_wptr.eq(0),
                fwd_arm_sys.eq(0),
                fwd_sent_wptr.eq(0),
                sys_rptr.eq(0),
                sys_completed_seq.eq(0),
                sys_err_idx.eq(0),
                sys_err_cnt.eq(0),
                sys_cmdq_busy_snap.eq(0),
                sys_cmdq_err.eq(0),
                sys_cmdq_derr.eq(0),
                sys_cmdq_cerr.eq(0),
                sys_cmdq_terr.eq(0),
                use_cmdq_perf_sys.eq(0),
            ).Else(
                If(fwd_arm_sys,
                    fwd_arm_sys.eq(0),
                    fwd_req_tog_sys.eq(~fwd_ack_tog_sys),
                ).Elif(fwd_latch_sys,
                    fwd_rbase_hold.eq(self.cmdq_ring_base_i),
                    fwd_rovf_hold.eq(self.cmdq_ring_base_ovf_i),
                    fwd_rord_hold.eq(self.cmdq_ring_order_i),
                    fwd_rord_ovf_hold.eq(self.cmdq_ring_order_ovf_i),
                    fwd_wd_hold.eq(self.dma_timeout_cycles.storage),
                    fwd_bwe_hold.eq(has_dirty_base_sys),
                    fwd_bidx_hold.eq(sel_bidx_sys),
                    fwd_bval_hold.eq(sel_bval_sys),

                    fwd_sent_rbase.eq(self.cmdq_ring_base_i),
                    fwd_sent_rovf.eq(self.cmdq_ring_base_ovf_i),
                    fwd_sent_rord.eq(self.cmdq_ring_order_i),
                    fwd_sent_rord_ovf.eq(self.cmdq_ring_order_ovf_i),
                    fwd_sent_wd.eq(self.dma_timeout_cycles.storage),
                    If(rem_dirty_base_sys == 0,
                        fwd_wptr_hold.eq(self.cmdq_wptr_i),
                        fwd_sent_wptr.eq(self.cmdq_wptr_i),
                        If(self.cmdq_wptr_i != sys_rptr,
                            use_cmdq_perf_sys.eq(1),
                        ),
                    ).Else(
                        fwd_wptr_hold.eq(fwd_sent_wptr),
                    ),
                    fwd_arm_sys.eq(1),
                ),

                If(tile_req_sys,
                    tile_wd_hold.eq(self.dma_timeout_cycles.storage),
                    tile_done_sys.eq(0),
                    tile_derr_sys.eq(0),
                    tile_cerr_sys.eq(0),
                    tile_terr_sys.eq(0),
                    use_cmdq_perf_sys.eq(0),
                    If(fwd_idle_sys,
                        fwd_sent_wd.eq(self.dma_timeout_cycles.storage),
                        tile_pend_sys.eq(0),
                        tile_inflight_sys.eq(1),
                        tile_req_tog_sys.eq(~tile_ack_tog_sys),
                    ).Else(
                        tile_pend_sys.eq(1),
                    ),
                ).Elif(tile_pend_sys & fwd_idle_sys,
                    fwd_sent_wd.eq(tile_wd_hold),
                    tile_pend_sys.eq(0),
                    tile_inflight_sys.eq(1),
                    tile_req_tog_sys.eq(~tile_ack_tog_sys),
                ).Elif(tile_inflight_sys & (tile_ack_tog_sys == tile_req_tog_sys),
                    tile_inflight_sys.eq(0),
                    tile_done_sys.eq(1),
                    tile_derr_sys.eq(npu_tile_derr),
                    tile_cerr_sys.eq(npu_tile_cerr),
                    tile_terr_sys.eq(npu_tile_terr),
                    tile_cyc_sys.eq(npu_tile_cyc),
                    tile_stl_sys.eq(npu_tile_stl),
                ),

                If(opb_arrive_sys,
                    opb_ack_tog_sys.eq(opb_req_tog_sys),
                ),

                If(snap_arrive_sys,
                    sys_rptr.eq(snap_rptr_hold),
                    sys_completed_seq.eq(snap_seq_hold),
                    sys_err_idx.eq(snap_eidx_hold),
                    sys_err_cnt.eq(snap_ecnt_hold),
                    sys_cmdq_busy_snap.eq(snap_sts_hold[0]),
                    sys_cmdq_err.eq(snap_sts_hold[2]),
                    sys_cmdq_derr.eq(snap_sts_hold[3]),
                    sys_cmdq_cerr.eq(snap_sts_hold[4]),
                    sys_cmdq_terr.eq(snap_sts_hold[5]),
                    sys_cmdq_cyc.eq(snap_cyc_hold),
                    sys_cmdq_stl.eq(snap_stl_hold),
                    sys_perf_wptr.eq(snap_wptr_hold),
                    sys_total_busy_lo.eq(snap_total_busy_lo_hold),
                    sys_total_busy_hi.eq(snap_total_busy_hi_hold),
                    sys_total_stall_lo.eq(snap_total_stall_lo_hold),
                    sys_total_stall_hi.eq(snap_total_stall_hi_hold),
                    snap_ack_tog_sys.eq(snap_req_tog_sys),
                ),
            ),
        ]


# Synchronous-Read BRAM FIFO & AXI/Native CDC Depth Helpers (RW-1.2b) ------------------------------

DEFAULT_NATIVE_WR_CDC_MAX_INFLIGHT = 64
DEFAULT_NATIVE_CDC_CMD_DEPTH       = 16
DEFAULT_NATIVE_CDC_WDATA_DEPTH     = 32
DEFAULT_NATIVE_CDC_RDATA_DEPTH     = 32

# Generic role-indexed default AXI4 CDC depths (`cpu`, `core`, `pcie`).
AXI_CDC_ROLE_DEFAULTS: dict[str, dict[str, int]] = {
    "cpu":  {"cmd_depth": 16, "data_depth": 16, "resp_depth": 16},
    "core": {"cmd_depth": 16, "data_depth": 32, "resp_depth": 16},
    "pcie": {"cmd_depth": 16, "data_depth": 32, "resp_depth": 16},
}

_VALID_RAM_STYLES = frozenset({"auto", "block", "distributed"})
_VALID_SCRATCHPAD_RAM_STYLES = frozenset({"auto", "block", "distributed", "ultra"})
_NATIVE_PORT_CDC_CLS = None


def _validate_positive_int(value, name: str, *, min_value: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer >= {min_value}, got {value!r}.")
    if value < min_value:
        raise ValueError(f"{name} ({value}) must be >= {min_value}.")
    return int(value)


def _validate_async_fifo_depth(value, name: str) -> int:
    depth = _validate_positive_int(value, name, min_value=4)
    if (depth & (depth - 1)) != 0:
        raise ValueError(f"{name} ({depth}) must be a power of 2 >= 4 for AsyncFIFO.")
    return depth


def _normalize_ram_style(value, *, name: str = "ram_style", allow_ultra: bool = False) -> str:
    if value is None:
        return "auto"
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string or None, got {value!r}.")
    norm = value.strip().lower()
    allowed = _VALID_SCRATCHPAD_RAM_STYLES if allow_ultra else _VALID_RAM_STYLES
    if norm not in allowed:
        raise ValueError(f"Unsupported {name}={value!r}; expected one of {sorted(allowed)}.")
    return norm


def _set_memory_ram_style(mem: Memory, style: str) -> Memory:
    if not hasattr(mem, "attr"):
        mem.attr = set()
    mem.attr = {
        a for a in mem.attr
        if not (isinstance(a, tuple) and len(a) == 2 and a[0] == "ram_style")
    }
    mem.attr.add(("ram_style", style))
    return mem


def _collect_fifo_memories(obj) -> list[tuple[Memory, tuple[object, ...]]]:
    """Collect every `Memory` reachable from `obj` along with its ancestor module chain."""
    if isinstance(obj, Memory):
        return [(obj, ())]

    results: list[tuple[Memory, tuple[object, ...]]] = []
    seen_mods: set[int] = set()
    seen_mems: set[int] = set()
    stack: list[tuple[object, tuple[object, ...]]] = [(obj, ())]

    while stack:
        cur, ancestors = stack.pop()
        if cur is None:
            continue
        if isinstance(cur, Memory):
            if id(cur) not in seen_mems:
                seen_mems.add(id(cur))
                results.append((cur, ancestors))
            continue
        if not isinstance(cur, Module) or id(cur) in seen_mods:
            continue
        seen_mods.add(id(cur))
        chain = ancestors + (cur,)

        frag = getattr(cur, "_fragment", None)
        if frag is not None:
            for spec in sorted(getattr(frag, "specials", ()), key=lambda s: getattr(s, "duid", id(s))):
                if isinstance(spec, Memory) and id(spec) not in seen_mems:
                    seen_mems.add(id(spec))
                    results.append((spec, chain))

        children: list[object] = []
        for _, sub in getattr(cur, "_submodules", ()):
            children.append(sub)
        for val in getattr(cur, "__dict__", {}).values():
            if isinstance(val, (Memory, Module)):
                children.append(val)
        for child in reversed(children):
            stack.append((child, chain))

    return results


def apply_sync_read_fifo_ram_style(
    obj,
    ram_style: str = "block",
    *,
    require_buffered_fifo: bool = True,
    allow_ultra: bool = False,
) -> list[Memory]:
    """Verify synchronous-read BRAM safety and attach `ram_style` to every `Memory` in `obj`.

    Hard RTL guard against LUTRAM degradation:
      - When `ram_style` is `'block'` (or `'ultra'` with `allow_ultra=True`), EVERY port of
        EVERY tagged `Memory` MUST have `async_read == False` (raises `ValueError` otherwise).
      - When `require_buffered_fifo=True`, unbuffered `migen.genlib.fifo.AsyncFIFO` (not wrapped
        by `AsyncFIFOBuffered`) and unbuffered `migen.genlib.fifo.SyncFIFO` (not wrapped by
        `SyncFIFOBuffered`) are rejected with `ValueError`.
      - Multi-clock BRAM memories have all ports normalized to `READ_FIRST` so both Migen and
        LiteX Verilog emitters generate purely clocked `always @(posedge ...)` reads with zero
        combinational `assign ... = <mem>[...]` references.
    """
    style = _normalize_ram_style(ram_style, name="ram_style", allow_ultra=allow_ultra)
    if style == "auto":
        return []

    found = _collect_fifo_memories(obj)
    tagged: list[Memory] = []

    for mem, ancestors in found:
        if style in ("block", "ultra"):
            for port_idx, port in enumerate(getattr(mem, "ports", ())):
                if getattr(port, "async_read", False):
                    raise ValueError(
                        f"Refusing to apply ram_style={style!r} to Memory {mem.name_override!r} "
                        f"(width={mem.width}, depth={mem.depth}): port {port_idx} has async_read=True; "
                        "use a synchronous-read buffered FIFO (SyncFIFOBuffered / AsyncFIFOBuffered)."
                    )
            if require_buffered_fifo:
                has_async_fifo = any(isinstance(a, _migen_fifo.AsyncFIFO) for a in ancestors)
                has_async_buf  = any(isinstance(a, _migen_fifo.AsyncFIFOBuffered) for a in ancestors)
                if has_async_fifo and not has_async_buf:
                    raise ValueError(
                        f"Refusing to apply ram_style={style!r} to unbuffered AsyncFIFO; "
                        "use stream.AsyncFIFO(..., buffered=True) / AsyncFIFOBuffered."
                    )
                has_sync_fifo = any(isinstance(a, _migen_fifo.SyncFIFO) for a in ancestors)
                has_sync_buf  = any(isinstance(a, _migen_fifo.SyncFIFOBuffered) for a in ancestors)
                if has_sync_fifo and not has_sync_buf:
                    raise ValueError(
                        f"Refusing to apply ram_style={style!r} to unbuffered SyncFIFO; "
                        "use stream.SyncFIFO(..., buffered=True) / SyncFIFOBuffered."
                    )
            ports = getattr(mem, "ports", ())
            if len(ports) >= 2:
                clock_ids = {getattr(p.clock, "cd", id(p.clock)) for p in ports}
                if len(clock_ids) > 1:
                    for port in ports:
                        port.mode = READ_FIRST
        _set_memory_ram_style(mem, style)
        tagged.append(mem)

    return tagged


def make_sync_bram_fifo(
    layout,
    depth: int,
    *,
    ram_style: str = "block",
    buffered: bool = True,
) -> stream.SyncFIFO:
    """Create a single-clock `stream.SyncFIFO` with verified sync-read BRAM mapping."""
    depth_i = _validate_positive_int(depth, "depth", min_value=2)
    style   = _normalize_ram_style(ram_style, name="ram_style")
    if style == "block" and not buffered:
        raise ValueError(
            "Single-clock BRAM FIFO (ram_style='block') requires buffered=True (SyncFIFOBuffered)."
        )
    fifo_mod = stream.SyncFIFO(layout, depth=depth_i, buffered=bool(buffered))
    if style != "auto":
        tagged = apply_sync_read_fifo_ram_style(fifo_mod, style, require_buffered_fifo=True)
        if style == "block" and not tagged:
            raise ValueError("Expected at least one synchronous-read Memory inside SyncFIFOBuffered.")
    return fifo_mod


def make_async_bram_cdc_fifo(
    layout,
    cd_from: str,
    cd_to: str,
    depth: int,
    *,
    ram_style: str = "block",
    buffered: bool = True,
    with_common_rst: bool = False,
) -> stream.ClockDomainCrossing:
    """Create a cross-clock `stream.ClockDomainCrossing` with verified sync-read BRAM mapping."""
    depth_i = _validate_async_fifo_depth(depth, "depth")
    style   = _normalize_ram_style(ram_style, name="ram_style")
    if style == "block" and not buffered:
        raise ValueError(
            "Cross-clock BRAM CDC FIFO (ram_style='block') requires buffered=True (AsyncFIFOBuffered)."
        )
    cdc_mod = stream.ClockDomainCrossing(
        layout          = layout,
        cd_from         = cd_from,
        cd_to           = cd_to,
        depth           = depth_i,
        buffered        = bool(buffered),
        with_common_rst = bool(with_common_rst),
    )
    if cd_from != cd_to and style != "auto":
        tagged = apply_sync_read_fifo_ram_style(cdc_mod, style, require_buffered_fifo=True)
        if style == "block" and not tagged:
            raise ValueError("Expected at least one synchronous-read Memory inside AsyncFIFOBuffered.")
    return cdc_mod


def resolve_axi_cdc_depths(
    *,
    cmd_depth: int | None = None,
    data_depth: int | None = None,
    resp_depth: int | None = None,
    cpu_cmd_depth: int | None = None,
    cpu_data_depth: int | None = None,
    core_cmd_depth: int | None = None,
    core_data_depth: int | None = None,
    pcie_cmd_depth: int | None = None,
    pcie_data_depth: int | None = None,
    bram_fifo: bool = True,
    ram_style: str = "auto",
) -> dict[str, dict[str, object]]:
    """Resolve and validate explicit AXI4 CDC depth/BRAM profiles for `cpu`, `core`, and `pcie` roles."""
    norm_style = _normalize_ram_style(ram_style, name="axi_cdc_ram_style")
    if not isinstance(bram_fifo, bool):
        raise ValueError(f"axi_cdc_bram_fifo must be a bool, got {bram_fifo!r}.")

    role_overrides = {
        "cpu":  (cpu_cmd_depth,  cpu_data_depth),
        "core": (core_cmd_depth, core_data_depth),
        "pcie": (pcie_cmd_depth, pcie_data_depth),
    }
    resolved: dict[str, dict[str, object]] = {}
    for role_name, defaults in AXI_CDC_ROLE_DEFAULTS.items():
        r_cmd, r_data = role_overrides[role_name]
        eff_cmd = _validate_async_fifo_depth(
            r_cmd if r_cmd is not None else (cmd_depth if cmd_depth is not None else defaults["cmd_depth"]),
            f"axi_cdc_{role_name}_cmd_depth",
        )
        eff_data = _validate_async_fifo_depth(
            r_data if r_data is not None else (data_depth if data_depth is not None else defaults["data_depth"]),
            f"axi_cdc_{role_name}_data_depth",
        )
        eff_resp = _validate_async_fifo_depth(
            resp_depth if resp_depth is not None else (r_cmd if r_cmd is not None else (cmd_depth if cmd_depth is not None else defaults["resp_depth"])),
            f"axi_cdc_{role_name}_resp_depth",
        )
        resolved[role_name] = {
            "cmd_depth":  eff_cmd,
            "data_depth": eff_data,
            "resp_depth": eff_resp,
            "bram_fifo":  bram_fifo,
            "ram_style":  norm_style,
        }
    return resolved


class LiteNPUAXIClockDomainCrossing(LiteXModule):
    """Generic AXI4 CDC bridge with per-channel depths, verified sync-read BRAM data FIFOs, and drain tracking.

    For widened data channels (`data_width >= bram_min_data_width`, default `128`, covering 128-bit
    and 256-bit AXI4 buses) with `bram_fifo=True` (default) or explicit `data_ram_style='block'`,
    both `w_cdc` and `r_cdc` use `stream.AsyncFIFO(..., buffered=True)` (`AsyncFIFOBuffered`,
    `async_read=False`) tagged with `("ram_style", "block")` via `apply_sync_read_fifo_ram_style()`.

    Submodule names (`aw_cdc`, `w_cdc`, `b_cdc`, `ar_cdc`, `r_cdc`) match LiteX
    `AXIClockDomainCrossing` for clean CDC XDC discovery. Master-domain transaction counters track
    in-flight reads (`AR` beats vs `R` beats) and writes (`AW`/`WLAST` vs `B`) so `drained` never
    asserts while a beat sits inside an `AsyncFIFOBuffered` 1-cycle read-domain output stage.
    """

    def __init__(
        self,
        master,
        slave,
        cd_from: str = "sys",
        cd_to:   str = "sys",
        *,
        role:                str | None  = None,
        depth:               int | None  = None,
        cmd_depth:           int | None  = None,
        data_depth:          int | None  = None,
        resp_depth:          int | None  = None,
        aw_depth:            int | None  = None,
        w_depth:             int | None  = None,
        b_depth:             int | None  = None,
        ar_depth:            int | None  = None,
        r_depth:             int | None  = None,
        buffered:            bool | None = None,
        data_buffered:       bool | None = None,
        cmd_buffered:        bool | None = None,
        bram_fifo:           bool        = True,
        data_ram_style:      str         = "auto",
        cmd_ram_style:       str         = "auto",
        bram_min_data_width: int         = 128,
        with_drain_tracker:  bool        = True,
    ):
        if int(master.data_width) != int(slave.data_width):
            raise ValueError(
                f"AXI CDC data_width mismatch: master={master.data_width} != slave={slave.data_width}."
            )
        if int(master.address_width) != int(slave.address_width):
            raise ValueError(
                f"AXI CDC address_width mismatch: master={master.address_width} != slave={slave.address_width}."
            )
        if int(master.id_width) != int(slave.id_width):
            raise ValueError(
                f"AXI CDC id_width mismatch: master={master.id_width} != slave={slave.id_width}."
            )
        if role is not None and role not in AXI_CDC_ROLE_DEFAULTS:
            raise ValueError(
                f"Unsupported AXI CDC role={role!r}; expected one of {sorted(AXI_CDC_ROLE_DEFAULTS)} or None."
            )
        if not isinstance(bram_fifo, bool):
            raise ValueError(f"bram_fifo must be a bool, got {bram_fifo!r}.")
        bram_min_dw = _validate_positive_int(bram_min_data_width, "bram_min_data_width", min_value=8)

        role_defs = AXI_CDC_ROLE_DEFAULTS[role] if role is not None else {"cmd_depth": 16, "data_depth": 32, "resp_depth": 16}
        base_cmd  = cmd_depth  if cmd_depth  is not None else (depth if depth is not None else role_defs["cmd_depth"])
        base_data = data_depth if data_depth is not None else (depth if depth is not None else role_defs["data_depth"])
        base_resp = resp_depth if resp_depth is not None else (
            cmd_depth if cmd_depth is not None else (depth if depth is not None else role_defs["resp_depth"])
        )

        self.data_width    = int(master.data_width)
        self.address_width = int(master.address_width)
        self.id_width      = int(master.id_width)
        self.cd_from       = cd_from
        self.cd_to         = cd_to
        self.role          = role
        self.aw_depth      = _validate_async_fifo_depth(base_cmd  if aw_depth is None else aw_depth, "aw_depth")
        self.w_depth       = _validate_async_fifo_depth(base_data if w_depth  is None else w_depth,  "w_depth")
        self.b_depth       = _validate_async_fifo_depth(base_resp if b_depth  is None else b_depth,  "b_depth")
        self.ar_depth      = _validate_async_fifo_depth(base_cmd  if ar_depth is None else ar_depth, "ar_depth")
        self.r_depth       = _validate_async_fifo_depth(base_data if r_depth  is None else r_depth,  "r_depth")

        norm_data_style = _normalize_ram_style(data_ram_style, name="data_ram_style")
        norm_cmd_style  = _normalize_ram_style(cmd_ram_style,  name="cmd_ram_style")

        if norm_data_style == "auto":
            eff_data_style = "block" if (bram_fifo and self.data_width >= bram_min_dw) else "auto"
        else:
            eff_data_style = norm_data_style
        eff_cmd_style = norm_cmd_style

        if data_buffered is not None:
            eff_data_buffered = bool(data_buffered)
        elif buffered is not None:
            eff_data_buffered = bool(buffered)
        else:
            eff_data_buffered = (eff_data_style == "block") or bram_fifo

        if cmd_buffered is not None:
            eff_cmd_buffered = bool(cmd_buffered)
        elif buffered is not None:
            eff_cmd_buffered = bool(buffered)
        else:
            eff_cmd_buffered = (eff_cmd_style == "block")

        if eff_data_style == "block" and not eff_data_buffered:
            raise ValueError(
                "AXI CDC BRAM data FIFOs (data_ram_style='block') require data_buffered=True "
                "(AsyncFIFOBuffered) to guarantee synchronous-read BRAM inference."
            )
        if eff_cmd_style == "block" and not eff_cmd_buffered:
            raise ValueError(
                "AXI CDC BRAM command/response FIFOs (cmd_ram_style='block') require "
                "cmd_buffered=True (AsyncFIFOBuffered)."
            )

        self.data_ram_style = eff_data_style
        self.cmd_ram_style  = eff_cmd_style
        self.data_buffered  = eff_data_buffered
        self.cmd_buffered   = eff_cmd_buffered

        # # #

        if cd_from == cd_to:
            if buffered:
                for ch_name, master_to_slave in (("aw", True), ("w", True), ("b", False), ("ar", True), ("r", False)):
                    m_ep = getattr(master, ch_name)
                    s_ep = getattr(slave,  ch_name)
                    src, dst = (m_ep, s_ep) if master_to_slave else (s_ep, m_ep)
                    buf = ClockDomainsRenamer(cd_from)(stream.Buffer(src.description))
                    setattr(self, f"{ch_name}_buf", buf)
                    self.comb += [src.connect(buf.sink), buf.source.connect(dst)]
            else:
                self.comb += [
                    master.aw.connect(slave.aw),
                    master.w.connect(slave.w),
                    slave.b.connect(master.b),
                    master.ar.connect(slave.ar),
                    slave.r.connect(master.r),
                ]
        else:
            self.aw_cdc = make_async_bram_cdc_fifo(
                master.aw.description, cd_from, cd_to, self.aw_depth,
                ram_style=eff_cmd_style, buffered=eff_cmd_buffered,
            )
            self.w_cdc = make_async_bram_cdc_fifo(
                master.w.description, cd_from, cd_to, self.w_depth,
                ram_style=eff_data_style, buffered=eff_data_buffered,
            )
            self.b_cdc = make_async_bram_cdc_fifo(
                master.b.description, cd_to, cd_from, self.b_depth,
                ram_style=eff_cmd_style, buffered=eff_cmd_buffered,
            )
            self.ar_cdc = make_async_bram_cdc_fifo(
                master.ar.description, cd_from, cd_to, self.ar_depth,
                ram_style=eff_cmd_style, buffered=eff_cmd_buffered,
            )
            self.r_cdc = make_async_bram_cdc_fifo(
                master.r.description, cd_to, cd_from, self.r_depth,
                ram_style=eff_data_style, buffered=eff_data_buffered,
            )
            self.comb += [
                master.aw.connect(self.aw_cdc.sink),
                self.aw_cdc.source.connect(slave.aw),
                master.w.connect(self.w_cdc.sink),
                self.w_cdc.source.connect(slave.w),
                slave.b.connect(self.b_cdc.sink),
                self.b_cdc.source.connect(master.b),
                master.ar.connect(self.ar_cdc.sink),
                self.ar_cdc.source.connect(slave.ar),
                slave.r.connect(self.r_cdc.sink),
                self.r_cdc.source.connect(master.r),
            ]

        if with_drain_tracker:
            self.rd_beats_inflight = Signal(16)
            self.aw_tx_inflight    = Signal(16)
            self.w_last_inflight   = Signal(16)
            self.rd_drained        = Signal()
            self.wr_drained        = Signal()
            self.drained           = Signal()
            self.rd_drain_err      = Signal()
            self.wr_drain_err      = Signal()

            ar_fire_m    = Signal()
            r_fire_m     = Signal()
            aw_fire_m    = Signal()
            w_fire_m     = Signal()
            wlast_fire_m = Signal()
            b_fire_m     = Signal()
            w_in_burst_m = Signal()
            ar_add_m     = Signal(9)
            r_sub_m      = Signal()
            aw_sub_m     = Signal()
            wl_sub_m     = Signal()
            ar_beats     = (master.ar.len + 1) if hasattr(master.ar, "len") else Constant(1, 1)

            self.comb += [
                ar_fire_m.eq(master.ar.valid & master.ar.ready),
                r_fire_m.eq(master.r.valid & master.r.ready),
                aw_fire_m.eq(master.aw.valid & master.aw.ready),
                w_fire_m.eq(master.w.valid & master.w.ready),
                wlast_fire_m.eq(w_fire_m & master.w.last),
                b_fire_m.eq(master.b.valid & master.b.ready),
                ar_add_m.eq(Mux(ar_fire_m, ar_beats, 0)),
                r_sub_m.eq(r_fire_m & ((self.rd_beats_inflight != 0) | ar_fire_m)),
                aw_sub_m.eq(b_fire_m & ((self.aw_tx_inflight != 0) | aw_fire_m)),
                wl_sub_m.eq(b_fire_m & ((self.w_last_inflight != 0) | wlast_fire_m)),
                self.rd_drained.eq(self.rd_beats_inflight == 0),
                self.wr_drained.eq(
                    (self.aw_tx_inflight == 0) &
                    (self.w_last_inflight == 0) &
                    ~w_in_burst_m
                ),
                self.drained.eq(self.rd_drained & self.wr_drained),
            ]
            sync_from = getattr(self.sync, cd_from)
            sync_from += [
                self.rd_beats_inflight.eq(self.rd_beats_inflight + ar_add_m - r_sub_m),
                self.aw_tx_inflight.eq(self.aw_tx_inflight + aw_fire_m - aw_sub_m),
                self.w_last_inflight.eq(self.w_last_inflight + wlast_fire_m - wl_sub_m),
                If(w_fire_m,
                    w_in_burst_m.eq(~master.w.last),
                ),
                If(r_fire_m & (self.rd_beats_inflight == 0) & ~ar_fire_m,
                    self.rd_drain_err.eq(1),
                ),
                If(b_fire_m & (((self.aw_tx_inflight == 0) & ~aw_fire_m) | ((self.w_last_inflight == 0) & ~wlast_fire_m)),
                    self.wr_drain_err.eq(1),
                ),
            ]


def _get_native_port_cdc_cls():
    """Return a cached `LiteDRAMNativePortCDC` subclass supporting buffered sync-read BRAM FIFOs."""
    global _NATIVE_PORT_CDC_CLS
    if _NATIVE_PORT_CDC_CLS is not None:
        return _NATIVE_PORT_CDC_CLS

    from litedram.frontend.adapter import LiteDRAMNativePortCDC

    class _LiteNPUNativePortCDC(LiteDRAMNativePortCDC):
        """NativePort CDC with explicit depths and verified sync-read BRAM data FIFOs."""

        def __init__(
            self,
            port_from,
            port_to,
            cmd_depth:      int  = DEFAULT_NATIVE_CDC_CMD_DEPTH,
            wdata_depth:    int  = DEFAULT_NATIVE_CDC_WDATA_DEPTH,
            rdata_depth:    int  = DEFAULT_NATIVE_CDC_RDATA_DEPTH,
            data_buffered:  bool = True,
            cmd_buffered:   bool = False,
            data_ram_style: str  = "auto",
            cmd_ram_style:  str  = "auto",
        ):
            Module.__init__(self)
            assert port_from.address_width == port_to.address_width
            assert port_from.data_width    == port_to.data_width
            assert port_from.mode          == port_to.mode

            address_width = int(port_from.address_width)
            data_width    = int(port_from.data_width)
            mode          = port_from.mode

            cmd_d   = _validate_async_fifo_depth(cmd_depth,   "native_cdc_cmd_depth")
            wdata_d = _validate_async_fifo_depth(wdata_depth, "native_cdc_wdata_depth")
            rdata_d = _validate_async_fifo_depth(rdata_depth, "native_cdc_rdata_depth")
            d_style = _normalize_ram_style(data_ram_style, name="native_cdc_ram_style")
            c_style = _normalize_ram_style(cmd_ram_style,  name="native_cdc_cmd_ram_style")
            if d_style == "block" and not data_buffered:
                raise ValueError(
                    "NativePort CDC BRAM data FIFOs (ram_style='block') require data_buffered=True "
                    "(AsyncFIFOBuffered)."
                )
            if c_style == "block" and not cmd_buffered:
                raise ValueError(
                    "NativePort CDC BRAM command FIFOs (ram_style='block') require cmd_buffered=True "
                    "(AsyncFIFOBuffered)."
                )

            self.cmd_depth      = cmd_d
            self.wdata_depth    = wdata_d
            self.rdata_depth    = rdata_d
            self.data_buffered  = bool(data_buffered)
            self.cmd_buffered   = bool(cmd_buffered)
            self.data_ram_style = d_style
            self.cmd_ram_style  = c_style
            # Upper bound on simultaneously tracked in-flight beats across FIFO + buffered output stage
            # + 1-beat asynchronous MultiReg arrival skew between internal consume & external drain tracker.
            self.cmd_capacity   = cmd_d   + (2 if self.cmd_buffered  else 1)
            self.wdata_capacity = wdata_d + (2 if self.data_buffered else 1)

            # # #

            cmd_stall = Signal()
            cmd_cdc = make_async_bram_cdc_fifo(
                layout          = [("we", 1), ("addr", address_width)],
                cd_from         = port_from.clock_domain,
                cd_to           = port_to.clock_domain,
                depth           = cmd_d,
                ram_style       = c_style,
                buffered        = self.cmd_buffered,
                with_common_rst = False,
            )
            self.submodules.cmd_cdc = cmd_cdc
            self.comb += [
                port_from.cmd.connect(cmd_cdc.sink, omit={"valid", "ready"}),
                cmd_cdc.sink.valid.eq(port_from.cmd.valid & ~cmd_stall),
                port_from.cmd.ready.eq(cmd_cdc.sink.ready & ~cmd_stall),
                cmd_cdc.source.connect(port_to.cmd),
            ]

            if mode in ["write", "both"]:
                wdata_cdc = make_async_bram_cdc_fifo(
                    layout          = [("data", data_width), ("we", data_width // 8)],
                    cd_from         = port_from.clock_domain,
                    cd_to           = port_to.clock_domain,
                    depth           = wdata_d,
                    ram_style       = d_style,
                    buffered        = self.data_buffered,
                    with_common_rst = False,
                )
                self.submodules.wdata_cdc = wdata_cdc
                self.submodules += stream.Pipeline(port_from.wdata, wdata_cdc, port_to.wdata)

            if mode in ["read", "both"]:
                rdata_cdc = make_async_bram_cdc_fifo(
                    layout          = [("data", data_width)],
                    cd_from         = port_to.clock_domain,
                    cd_to           = port_from.clock_domain,
                    depth           = rdata_d,
                    ram_style       = d_style,
                    buffered        = self.data_buffered,
                    with_common_rst = False,
                )
                self.submodules.rdata_cdc = rdata_cdc
                self.submodules += stream.Pipeline(port_to.rdata, rdata_cdc, port_from.rdata)

                if port_from.clock_domain != port_to.clock_domain:
                    rdata_inflight = Signal(max=rdata_d + 1)
                    rdata_cmd      = Signal()
                    rdata_ack      = Signal()
                    self.comb += [
                        rdata_cmd.eq(port_from.cmd.valid & port_from.cmd.ready & ~port_from.cmd.we),
                        rdata_ack.eq(port_from.rdata.valid & port_from.rdata.ready),
                        cmd_stall.eq(~port_from.cmd.we & (rdata_inflight == rdata_d)),
                    ]
                    sync_from = getattr(self.sync, port_from.clock_domain)
                    sync_from += [
                        If(rdata_cmd & ~rdata_ack,
                            rdata_inflight.eq(rdata_inflight + 1)
                        ).Elif(~rdata_cmd & rdata_ack,
                            rdata_inflight.eq(rdata_inflight - 1)
                        )
                    ]

    _NATIVE_PORT_CDC_CLS = _LiteNPUNativePortCDC
    return _NATIVE_PORT_CDC_CLS


class _NativeWriteCDCDrainTracker(LiteXModule):
    """Gray-coded write-commit & credit tracker ensuring `cd_npu` `wr_done` waits for `wr_cdc -> sys` drain.

    Tracks command and write-data transfers across `npu_cd -> sys` using synchronized Gray counters
    (default 16-bit width, auto-expanded only when `max_inflight >= 32768`). Because `sys_cmd_cnt`
    and `sys_dat_cnt` increment only after beats exit the read-domain output of `wr_cdc` (including
    any 1-cycle `AsyncFIFOBuffered` output register), `drained_npu` never asserts prematurely while
    a beat remains inside the FIFO array or its output stage.
    """

    def __init__(
        self,
        npu_wr_port,
        sys_wr_port,
        npu_cd: str,
        *,
        max_inflight:       int | None = None,
        credit_depth:       int | None = None,
        cmd_credit_depth:   int | None = None,
        wdata_credit_depth: int | None = None,
        counter_width:      int | None = None,
    ):
        if max_inflight is not None and credit_depth is not None:
            mi = _validate_positive_int(max_inflight, "max_inflight", min_value=1)
            cd = _validate_positive_int(credit_depth, "credit_depth", min_value=1)
            if mi != cd:
                raise ValueError(
                    f"Conflicting max_inflight ({mi}) and credit_depth ({cd}) for _NativeWriteCDCDrainTracker."
                )
            eff_default = mi
        elif max_inflight is not None:
            eff_default = _validate_positive_int(max_inflight, "max_inflight", min_value=1)
        elif credit_depth is not None:
            eff_default = _validate_positive_int(credit_depth, "credit_depth", min_value=1)
        else:
            eff_default = DEFAULT_NATIVE_WR_CDC_MAX_INFLIGHT

        eff_cmd_depth = (
            eff_default if cmd_credit_depth is None
            else _validate_positive_int(cmd_credit_depth, "cmd_credit_depth", min_value=1)
        )
        eff_wdata_depth = (
            eff_default if wdata_credit_depth is None
            else _validate_positive_int(wdata_credit_depth, "wdata_credit_depth", min_value=1)
        )
        max_depth = max(eff_cmd_depth, eff_wdata_depth)
        min_cw    = bits_for(max_depth) + 1
        if counter_width is None:
            cw = max(16, min_cw)
        else:
            cw = _validate_positive_int(counter_width, "counter_width", min_value=2)
            if max_depth >= (1 << (cw - 1)):
                raise ValueError(
                    f"counter_width ({cw}) is too narrow for max credit depth ({max_depth}); "
                    f"requires at least {min_cw} bits so MSB cleanly detects underflow."
                )

        self.max_inflight       = max_depth if (max_inflight is None and credit_depth is None) else eff_default
        self.credit_depth       = self.max_inflight
        self.cmd_credit_depth   = eff_cmd_depth
        self.wdata_credit_depth = eff_wdata_depth
        self.counter_width      = cw

        self.drained_npu       = Signal()
        self.cmd_inflight      = Signal(cw)
        self.dat_inflight      = Signal(cw)
        self.cmd_credits_avail = Signal(cw)
        self.dat_credits_avail = Signal(cw)
        self.cmd_credit_ok     = Signal()
        self.dat_credit_ok     = Signal()
        self.has_credit        = Signal()
        self.clear_errors      = Signal()
        self.cmd_overflow      = Signal()
        self.dat_overflow      = Signal()
        self.overflow_err      = Signal()
        self.cmd_underflow     = Signal()
        self.dat_underflow     = Signal()
        self.underflow_err     = Signal()

        self.npu_cmd_cnt = ClockDomainsRenamer(npu_cd)(GrayCounter(cw))
        self.sys_cmd_cnt = ClockDomainsRenamer("sys")(GrayCounter(cw))
        self.npu_dat_cnt = ClockDomainsRenamer(npu_cd)(GrayCounter(cw))
        self.sys_dat_cnt = ClockDomainsRenamer("sys")(GrayCounter(cw))

        # # #

        sys_cmd_q_npu   = Signal(cw)
        sys_dat_q_npu   = Signal(cw)
        sys_cmd_bin_npu = Signal(cw)
        sys_dat_bin_npu = Signal(cw)
        npu_cmd_fire    = Signal()
        npu_dat_fire    = Signal()
        cmd_ovf_now     = Signal()
        dat_ovf_now     = Signal()
        cmd_udf_now     = Signal()
        dat_udf_now     = Signal()

        self.sys_cmd_cnt.q.attr.add("no_retiming")
        self.sys_dat_cnt.q.attr.add("no_retiming")
        self.specials += [
            MultiReg(self.sys_cmd_cnt.q, sys_cmd_q_npu, odomain=npu_cd),
            MultiReg(self.sys_dat_cnt.q, sys_dat_q_npu, odomain=npu_cd),
        ]

        # Pure combinational Gray-to-binary decode in `npu_cd` (zero extra latency vs `sys_*_q_npu`).
        gray_decode_stmts = [
            sys_cmd_bin_npu[cw - 1].eq(sys_cmd_q_npu[cw - 1]),
            sys_dat_bin_npu[cw - 1].eq(sys_dat_q_npu[cw - 1]),
        ]
        for bit_i in reversed(range(cw - 1)):
            gray_decode_stmts.append(sys_cmd_bin_npu[bit_i].eq(sys_cmd_bin_npu[bit_i + 1] ^ sys_cmd_q_npu[bit_i]))
            gray_decode_stmts.append(sys_dat_bin_npu[bit_i].eq(sys_dat_bin_npu[bit_i + 1] ^ sys_dat_q_npu[bit_i]))

        self.comb += [
            *gray_decode_stmts,
            npu_cmd_fire.eq(npu_wr_port.cmd.valid & npu_wr_port.cmd.ready & npu_wr_port.cmd.we),
            npu_dat_fire.eq(npu_wr_port.wdata.valid & npu_wr_port.wdata.ready),
            self.npu_cmd_cnt.ce.eq(npu_cmd_fire),
            self.sys_cmd_cnt.ce.eq(sys_wr_port.cmd.valid & sys_wr_port.cmd.ready & sys_wr_port.cmd.we),
            self.npu_dat_cnt.ce.eq(npu_dat_fire),
            self.sys_dat_cnt.ce.eq(sys_wr_port.wdata.valid & sys_wr_port.wdata.ready),
            self.cmd_inflight.eq((self.npu_cmd_cnt.q_binary - sys_cmd_bin_npu)[:cw]),
            self.dat_inflight.eq((self.npu_dat_cnt.q_binary - sys_dat_bin_npu)[:cw]),
            self.drained_npu.eq(
                (self.npu_cmd_cnt.q == sys_cmd_q_npu) &
                (self.npu_dat_cnt.q == sys_dat_q_npu)
            ),
            cmd_udf_now.eq(self.cmd_inflight[cw - 1]),
            dat_udf_now.eq(self.dat_inflight[cw - 1]),
            cmd_ovf_now.eq(
                ~cmd_udf_now & (
                    (self.cmd_inflight > eff_cmd_depth) |
                    ((self.cmd_inflight == eff_cmd_depth) & npu_cmd_fire)
                )
            ),
            dat_ovf_now.eq(
                ~dat_udf_now & (
                    (self.dat_inflight > eff_wdata_depth) |
                    ((self.dat_inflight == eff_wdata_depth) & npu_dat_fire)
                )
            ),
            self.cmd_credit_ok.eq(~cmd_udf_now & (self.cmd_inflight < eff_cmd_depth)),
            self.dat_credit_ok.eq(~dat_udf_now & (self.dat_inflight < eff_wdata_depth)),
            self.has_credit.eq(self.cmd_credit_ok & self.dat_credit_ok),
            self.cmd_credits_avail.eq(
                Mux(self.cmd_credit_ok, eff_cmd_depth - self.cmd_inflight, Constant(0, cw))
            ),
            self.dat_credits_avail.eq(
                Mux(self.dat_credit_ok, eff_wdata_depth - self.dat_inflight, Constant(0, cw))
            ),
            self.overflow_err.eq(self.cmd_overflow | self.dat_overflow),
            self.underflow_err.eq(self.cmd_underflow | self.dat_underflow),
        ]

        sync_npu = getattr(self.sync, npu_cd)
        sync_npu += [
            If(self.clear_errors,
                self.cmd_overflow.eq(0),
                self.dat_overflow.eq(0),
                self.cmd_underflow.eq(0),
                self.dat_underflow.eq(0),
            ).Else(
                If(cmd_ovf_now, self.cmd_overflow.eq(1)),
                If(dat_ovf_now, self.dat_overflow.eq(1)),
                If(cmd_udf_now, self.cmd_underflow.eq(1)),
                If(dat_udf_now, self.dat_underflow.eq(1)),
            ),
        ]


def _build_tensor_dma_extra_kwargs(
    scratchpad_fifo_depth: int | None,
    scratchpad_ram_style: str | None,
    *,
    pipelined_issue: bool = True,
    coalesce_contiguous_rows: bool = True,
) -> dict[str, object]:
    """Forward optional DMA and scratchpad tuning kwargs to `TensorDMA` when supported."""
    extra: dict[str, object] = {}
    params = inspect.signature(TensorDMA.__init__).parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if scratchpad_fifo_depth is not None and (has_var_kw or "scratchpad_fifo_depth" in params):
        extra["scratchpad_fifo_depth"] = scratchpad_fifo_depth
    if scratchpad_ram_style is not None and (has_var_kw or "scratchpad_ram_style" in params):
        extra["scratchpad_ram_style"] = scratchpad_ram_style
    if has_var_kw or "pipelined_issue" in params:
        extra["pipelined_issue"] = pipelined_issue
    if has_var_kw or "coalesce_contiguous_rows" in params:
        extra["coalesce_contiguous_rows"] = coalesce_contiguous_rows
    return extra


# LiteNPU SoC Core Wrapper -------------------------------------------------------------------------

class LiteNPUCore(LiteXModule):
    """Unified platform-neutral LiteNPU accelerator IP pairing `TileEngine` (U4) with `TensorDMA` (U5).

    Exposes three CSR sub-banks (`self.engine` at `0x00..0xB4`, `self.cmdq` at `0xB8..0xD8`, and
    `self.info` at `0xDC..0xF8`, bank size `0xFC`) with zero bare-metal `SchedulerCSR` scratchpad
    registers and zero per-tile `EventManager` interrupt storm wiring. Top-level `self.irq` strictly
    equals `((engine.irq_status & engine.irq_enable) != 0)`, directly compatible with PCIe
    `LitePCIeMSI`, VexRiscv CSR IRQs, and Linux `generic-uio`.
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
        w4_dsp_lanes: int | str | None = None,
        small_ram_style: str | None    = None,
        mode: str | None               = None,
        m_axi                          = None,
        phys_addr_width: int | None    = None,
        vram_bytes: int | None         = None,
        dma_bus_width: int | None      = None,
        axi_id_width: int              = 1,
        drain_lanes_override: int | None = None,
        sys_clk_hz: int                = 0,
        npu_clk_hz: int                = 0,
        dma_fifo_depth: int | None     = None,
        scratchpad_fifo_depth: int | None = None,
        scratchpad_ram_style: str | None  = None,
        wr_cdc_max_inflight: int | None       = None,
        wr_cdc_cmd_credit_depth: int | None   = None,
        wr_cdc_wdata_credit_depth: int | None = None,
        engine_num_slots: int                 = 2,
        engine_prefetch_depth: int | None     = None,
        engine_enable_k_prefetch: bool | None = None,
        dma_pipelined_issue: bool             = True,
        dma_coalesce_rows: bool               = True,
    ):
        self.sys_clk_hz = coerce_clk_hz(sys_clk_hz, "sys_clk_hz")
        self.npu_clk_hz = coerce_clk_hz(npu_clk_hz, "npu_clk_hz")
        (void_irq := with_irq)  # Kept for call-site compatibility; W1C `irq_status/irq_enable` is always present.
        del void_irq

        eff_num_slots, eff_prefetch_depth, eff_enable_k_prefetch = resolve_prefetch_config(
            num_slots         = engine_num_slots,
            prefetch_depth    = engine_prefetch_depth,
            enable_k_prefetch = engine_enable_k_prefetch,
        )
        if not isinstance(dma_pipelined_issue, bool):
            raise ValueError(f"dma_pipelined_issue must be bool, got {dma_pipelined_issue!r}.")
        if not isinstance(dma_coalesce_rows, bool):
            raise ValueError(f"dma_coalesce_rows must be bool, got {dma_coalesce_rows!r}.")

        if fifo_depth is not None and dma_fifo_depth is not None:
            fd_a = _validate_positive_int(fifo_depth, "fifo_depth", min_value=2)
            fd_b = _validate_positive_int(dma_fifo_depth, "dma_fifo_depth", min_value=2)
            if fd_a != fd_b:
                raise ValueError(f"Conflicting fifo_depth ({fd_a}) and dma_fifo_depth ({fd_b}).")
            eff_fifo_depth = fd_a
        elif dma_fifo_depth is not None:
            eff_fifo_depth = _validate_positive_int(dma_fifo_depth, "dma_fifo_depth", min_value=2)
        elif fifo_depth is not None:
            eff_fifo_depth = _validate_positive_int(fifo_depth, "fifo_depth", min_value=2)
        else:
            eff_fifo_depth = None

        eff_sp_fifo_depth = (
            None if scratchpad_fifo_depth is None
            else _validate_positive_int(scratchpad_fifo_depth, "scratchpad_fifo_depth", min_value=4)
        )
        eff_sp_ram_style = (
            None if scratchpad_ram_style is None
            else _normalize_ram_style(scratchpad_ram_style, name="scratchpad_ram_style", allow_ultra=True)
        )
        dma_extra_kwargs = _build_tensor_dma_extra_kwargs(
            eff_sp_fifo_depth,
            eff_sp_ram_style,
            pipelined_issue          = dma_pipelined_issue,
            coalesce_contiguous_rows = dma_coalesce_rows,
        )

        norm_mode = None if mode is None else str(mode).strip().lower()
        is_axi    = (norm_mode == "axi") or (m_axi is not None)
        eff_dw    = int(m_axi.data_width) if m_axi is not None else dma_bus_width

        if cfg is None:
            cfg_kwargs = dict(
                features        = HWFeature.CNN if features is None else features,
                w4_dsp_lanes    = "auto" if w4_dsp_lanes is None else w4_dsp_lanes,
                small_ram_style = "auto" if small_ram_style is None else small_ram_style,
            )
            if eff_dw is not None:
                cfg_kwargs["dma_bus_width"] = int(eff_dw)
                cfg_kwargs["simd_k"]        = min(8, int(eff_dw) // 8)
            elif is_axi:
                cfg_kwargs["dma_bus_width"] = 128
            if phys_addr_width is not None:
                cfg_kwargs["phys_addr_width"] = int(phys_addr_width)
            elif m_axi is not None:
                cfg_kwargs["phys_addr_width"] = int(m_axi.address_width)
            if vram_bytes is not None:
                cfg_kwargs["vram_bytes"] = int(vram_bytes)
            cfg = HardwareConfig(**cfg_kwargs)
        else:
            overrides = {}
            if features is not None:
                overrides["features"] = features
                overrides["supported_dtypes"] = cfg.supported_dtypes
            if w4_dsp_lanes is not None:
                overrides["w4_dsp_lanes"] = w4_dsp_lanes
            if small_ram_style is not None:
                overrides["small_ram_style"] = small_ram_style
            if eff_dw is not None and int(eff_dw) != cfg.dma_bus_width:
                overrides["dma_bus_width"] = int(eff_dw)
                if cfg.simd_k > (int(eff_dw) // 8):
                    overrides["simd_k"] = int(eff_dw) // 8
            if phys_addr_width is not None:
                overrides["phys_addr_width"] = int(phys_addr_width)
            if vram_bytes is not None:
                overrides["vram_bytes"] = int(vram_bytes)
            if overrides:
                cfg = replace(cfg, **overrides)
        # Fail closed before any submodule/CSR allocation for the optional build-time drain knob.
        resolve_drain_lanes(cfg, drain_lanes_override)
        self.cfg                      = cfg
        self.clock_domain             = clock_domain
        self.dma_fifo_depth           = eff_fifo_depth
        self.scratchpad_fifo_depth    = eff_sp_fifo_depth
        self.scratchpad_ram_style     = eff_sp_ram_style
        self.engine_num_slots         = eff_num_slots
        self.engine_prefetch_depth    = eff_prefetch_depth
        self.engine_enable_k_prefetch = eff_enable_k_prefetch
        self.dma_pipelined_issue      = dma_pipelined_issue
        self.dma_coalesce_rows        = dma_coalesce_rows
        self.autocsr_exclude          = {"npu_engine", "dma", "wr_cdc_drain"}

        if clock_domain == "sys":
            # Keep `self.engine` declared first so its CSRs start at offset 0x00 of `CSR_<NAME>_BASE`.
            self.engine     = TileEngine(
                cfg,
                cmdq_depth           = cfg.cmdq_fifo_depth,
                drain_lanes_override = drain_lanes_override,
                num_slots            = eff_num_slots,
                prefetch_depth       = eff_prefetch_depth,
                enable_k_prefetch    = eff_enable_k_prefetch,
            )
            self.npu_engine = self.engine
            self.dma        = TensorDMA(
                rd_port            = rd_port,
                wr_port            = wr_port,
                wb_rd              = wb_rd,
                wb_wr              = wb_wr,
                fifo_depth         = eff_fifo_depth,
                onchip_arena_bytes = cfg.onchip_arena_bytes,
                phys_addr_bits     = cfg.phys_addr_width,
                small_ram_style    = cfg.small_ram_style,
                mode               = norm_mode,
                m_axi              = m_axi,
                data_width         = cfg.dma_bus_width,
                axi_id_width       = axi_id_width,
                vram_bytes         = cfg.vram_bytes,
                dma_phys_offset    = cfg.dma_phys_offset,
                **dma_extra_kwargs,
            )
        else:
            if wb_rd is not None or wb_wr is not None or norm_mode == "wishbone":
                raise ValueError(
                    f"LiteNPUCore clock_domain={clock_domain!r} requires AXI or LiteDRAMNativePort DMA, not Wishbone."
                )
            self.npu_engine = ClockDomainsRenamer(clock_domain)(
                TileEngine(
                    cfg,
                    cmdq_depth           = cfg.cmdq_fifo_depth,
                    cdc_mode             = True,
                    drain_lanes_override = drain_lanes_override,
                    num_slots            = eff_num_slots,
                    prefetch_depth       = eff_prefetch_depth,
                    enable_k_prefetch    = eff_enable_k_prefetch,
                )
            )
            self.dma = ClockDomainsRenamer(clock_domain)(
                TensorDMA(
                    rd_port            = rd_port,
                    wr_port            = wr_port,
                    fifo_depth         = eff_fifo_depth,
                    onchip_arena_bytes = cfg.onchip_arena_bytes,
                    phys_addr_bits     = cfg.phys_addr_width,
                    small_ram_style    = cfg.small_ram_style,
                    mode               = norm_mode,
                    m_axi              = m_axi,
                    data_width         = cfg.dma_bus_width,
                    axi_id_width       = axi_id_width,
                    vram_bytes         = cfg.vram_bytes,
                    dma_phys_offset    = cfg.dma_phys_offset,
                    **dma_extra_kwargs,
                )
            )
            if sys_wr_port is not None and wr_port is not None:
                self.wr_cdc_drain = _NativeWriteCDCDrainTracker(
                    wr_port,
                    sys_wr_port,
                    npu_cd             = clock_domain,
                    max_inflight       = wr_cdc_max_inflight,
                    cmd_credit_depth   = wr_cdc_cmd_credit_depth,
                    wdata_credit_depth = wr_cdc_wdata_credit_depth,
                )
                self.comb += self.dma.ext_wr_drained.eq(self.wr_cdc_drain.drained_npu)
            # Declare `self.engine` first among AutoCSR children so `0x00..0xD8` CSR offsets match 1:1.
            self.engine = _EngineCDCBridge(cfg, self.npu_engine, clock_domain=clock_domain)

        if (
            eff_sp_ram_style not in (None, "auto")
            and "scratchpad_ram_style" not in dma_extra_kwargs
            and hasattr(self.dma, "scratchpad")
            and hasattr(self.dma.scratchpad, "mem")
        ):
            apply_sync_read_fifo_ram_style(
                self.dma.scratchpad.mem,
                eff_sp_ram_style,
                require_buffered_fifo=False,
                allow_ultra=True,
            )

        self.m_axi = self.dma.m_axi
        self.irq   = Signal()
        self.cmdq  = CommandRingCSR(self.engine, onchip_kb=cfg.onchip_arena_kb)
        self.info  = EngineInfoCSR(
            cfg          = cfg,
            sys_clk_hz   = self.sys_clk_hz,
            npu_clk_hz   = self.npu_clk_hz,
            async_cdc    = (clock_domain != "sys"),
        )
        if clock_domain == "sys":
            total_busy_lo  = self.engine.total_busy_cycles_lo
            total_busy_hi  = self.engine.total_busy_cycles_hi
            total_stall_lo = self.engine.total_stall_cycles_lo
            total_stall_hi = self.engine.total_stall_cycles_hi
        else:
            total_busy_lo  = self.engine.sys_total_busy_lo
            total_busy_hi  = self.engine.sys_total_busy_hi
            total_stall_lo = self.engine.sys_total_stall_lo
            total_stall_hi = self.engine.sys_total_stall_hi

        # # #

        self.comb += [
            self.dma.connect_engine(self.npu_engine),
            self.irq.eq(self.engine.irq),
            self.info.total_busy_cycles_lo.status.eq(total_busy_lo),
            self.info.total_busy_cycles_hi.status.eq(total_busy_hi),
            self.info.total_stall_cycles_lo.status.eq(total_stall_lo),
            self.info.total_stall_cycles_hi.status.eq(total_stall_hi),
        ]


# SoC Integration Helper ---------------------------------------------------------------------------

def _next_pow2(n: int) -> int:
    """Return the smallest power of two `>= max(2, n)`."""
    v = max(2, int(n))
    return 1 << (v - 1).bit_length()


def _infer_soc_vram_bytes(soc, resolved_mode: str, rd_port=None, explicit_vram_bytes: int | None = None) -> int:
    """Infer 64-bit physical DRAM/VRAM byte capacity from `explicit_vram_bytes`, `rd_port`, or `soc`."""
    if explicit_vram_bytes is not None:
        if int(explicit_vram_bytes) < 0:
            raise ValueError(f"vram_bytes ({explicit_vram_bytes}) must be >= 0.")
        return int(explicit_vram_bytes)
    if resolved_mode == "axi":
        return 0
    if resolved_mode == "native" and rd_port is not None:
        return (1 << int(rd_port.address_width)) * (int(rd_port.data_width) // 8)
    bus = getattr(soc, "bus", None)
    regions = getattr(bus, "regions", {}) if bus is not None else {}
    if "main_ram" in regions and getattr(regions["main_ram"], "size", 0) > 0:
        return int(regions["main_ram"].size)
    return int(getattr(soc, "main_ram_size", 0) or 0)


def _infer_soc_dma_phys_offset(
    soc,
    resolved_mode: str,
    mem_is_device_local: bool = False,
    explicit_dma_phys_offset: int | None = None,
) -> int:
    """Infer 64-bit CPU-to-DMA physical address offset (`cpu_phys_addr = dma_addr + dma_phys_offset`)."""
    if explicit_dma_phys_offset is not None:
        off = int(explicit_dma_phys_offset)
        if off < 0 or off > 0xFFFFFFFF_FFFFFFFF:
            raise ValueError(f"dma_phys_offset ({explicit_dma_phys_offset}) must be in [0..2^64-1].")
        return off
    if resolved_mode == "native" and not bool(mem_is_device_local):
        bus = getattr(soc, "bus", None)
        regions = getattr(bus, "regions", {}) if bus is not None else {}
        if "main_ram" in regions and getattr(regions["main_ram"], "origin", None) is not None:
            return int(regions["main_ram"].origin)
        mem_map = getattr(soc, "mem_map", None) or {}
        if "main_ram" in mem_map and mem_map["main_ram"] is not None:
            return int(mem_map["main_ram"])
    return 0


def _round_clk_hz_arg(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a numeric frequency in Hz, got {value!r}.")
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"{name} must be finite, got {value!r}.")
    return int(round(float(value)))


def _resolve_add_litenpu_clocks(
    soc,
    clock_domain: str,
    npu_clk_freq,
    sys_clk_hz,
    npu_clk_hz,
) -> tuple[int, int, bool]:
    """Resolve/validate `sys_clk_hz`, effective `npu_clk_hz`, and async-domain flag for `add_litenpu`."""
    sys_hz = _round_clk_hz_arg(getattr(soc, "sys_clk_freq", 100_000_000), "soc.sys_clk_freq")
    if sys_clk_hz not in (None, 0):
        explicit_sys = _round_clk_hz_arg(sys_clk_hz, "sys_clk_hz")
        if explicit_sys != sys_hz:
            raise ValueError(
                f"add_litenpu sys_clk_hz ({explicit_sys}) must match soc.sys_clk_freq ({sys_hz})."
            )
    candidates = []
    if npu_clk_freq is not None:
        candidates.append(_round_clk_hz_arg(npu_clk_freq, "npu_clk_freq"))
    if npu_clk_hz not in (None, 0):
        candidates.append(_round_clk_hz_arg(npu_clk_hz, "npu_clk_hz"))
    if candidates:
        if len(set(candidates)) > 1:
            raise ValueError(
                f"Conflicting npu_clk_freq ({candidates[0]}) and npu_clk_hz ({candidates[1]})."
            )
        requested_npu = candidates[0]
    else:
        requested_npu = None
    if sys_hz <= 0 or sys_hz > 0xFFFFFFFF:
        raise ValueError(f"sys_clk_hz ({sys_hz}) must be in [1..0xFFFFFFFF].")
    if clock_domain == "sys":
        if requested_npu is not None and requested_npu != sys_hz:
            raise ValueError(
                f"npu_clk_freq/npu_clk_hz ({requested_npu}) must equal sys_clk_hz ({sys_hz}) "
                "when clock_domain='sys' (omit it or pass the same frequency)."
            )
        eff_npu_hz = sys_hz
    else:
        if requested_npu is None or requested_npu <= 0:
            raise ValueError(
                f"clock_domain={clock_domain!r} requires a positive npu_clk_freq/npu_clk_hz."
            )
        eff_npu_hz = requested_npu
    if eff_npu_hz <= 0 or eff_npu_hz > 0xFFFFFFFF:
        raise ValueError(f"npu_clk_hz ({eff_npu_hz}) must be in [1..0xFFFFFFFF].")
    return sys_hz, eff_npu_hz, (clock_domain != "sys")


def add_litenpu(
    soc,
    name: str = "litenpu",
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
    vram_bytes: int | None = None,
    mem_is_device_local: bool = False,
    dma_phys_offset: int | None = None,
    phys_addr_width: int | None = None,
    w4_dsp_lanes: int | str = "auto",
    small_ram_style: str = "auto",
    m_axi = None,
    dma_bus_width: int | None = None,
    axi_id_width: int = 1,
    norm_max_row_bytes: int = 4096,
    resize_max_pixel_bytes: int = 1024,
    drain_lanes_override: int | None = None,
    sys_clk_hz: int = 0,
    npu_clk_hz: int = 0,
    dma_fifo_depth: int | None = None,
    scratchpad_fifo_depth: int | None = None,
    scratchpad_ram_style: str | None = None,
    native_cdc_cmd_depth: int = DEFAULT_NATIVE_CDC_CMD_DEPTH,
    native_cdc_wdata_depth: int = DEFAULT_NATIVE_CDC_WDATA_DEPTH,
    native_cdc_rdata_depth: int = DEFAULT_NATIVE_CDC_RDATA_DEPTH,
    native_cdc_bram_fifo: bool | None = None,
    native_cdc_ram_style: str = "auto",
    wr_cdc_max_inflight: int | None = None,
    axi_cdc_clock_domain: str | None = None,
    axi_cdc_role: str = "core",
    axi_cdc_cmd_depth: int | None = None,
    axi_cdc_data_depth: int | None = None,
    axi_cdc_resp_depth: int | None = None,
    axi_cdc_cpu_cmd_depth: int | None = None,
    axi_cdc_cpu_data_depth: int | None = None,
    axi_cdc_core_cmd_depth: int | None = None,
    axi_cdc_core_data_depth: int | None = None,
    axi_cdc_pcie_cmd_depth: int | None = None,
    axi_cdc_pcie_data_depth: int | None = None,
    axi_cdc_bram_fifo: bool = True,
    axi_cdc_ram_style: str = "auto",
    engine_num_slots: int = 2,
    engine_prefetch_depth: int | None = None,
    engine_enable_k_prefetch: bool | None = None,
    dma_pipelined_issue: bool = True,
    dma_coalesce_rows: bool = True,
) -> LiteNPUCore:
    """Attach a `LiteNPUCore` accelerator to a LiteX `SoCCore` / `SoCMini` instance.

    `phys_addr_width=None` infers the physical address width from a supplied
    `m_axi.address_width` in AXI mode, or defaults to `PHYS_ADDR_BITS` (48) otherwise.
    `sys_clk_hz`/`npu_clk_hz` report clocks to the info CSRs (derived from `soc.sys_clk_freq` and
    `npu_clk_freq`; an explicit non-zero `sys_clk_hz` must match `soc.sys_clk_freq`).
    Optional RW-1.2b arguments parameterize DMA/scratchpad FIFOs, NativePort CDC depths/credits,
    and verified synchronous-read BRAM AXI4 CDC depths (`cpu`, `core`, `pcie`) while preserving
    100% backward compatibility with existing callers.
    """
    csr_handler = getattr(soc, "csr", None)
    csr_dw = getattr(csr_handler, "data_width", None)
    if csr_dw is None:
        csr_dw = getattr(soc, "csr_data_width", None)
    if csr_dw is None or int(csr_dw) != 32:
        raise ValueError(
            f"LiteNPU requires 32-bit atomic CSR writes (soc.csr.data_width == 32, got {csr_dw!r}) "
            "so `cmdq.wptr` doorbell updates and 32-bit CSR registers are never torn by 8-bit CSR subwords."
        )

    sys_hz, eff_npu_hz, _async_cdc = _resolve_add_litenpu_clocks(
        soc, clock_domain, npu_clk_freq, sys_clk_hz, npu_clk_hz
    )

    if mode == "auto":
        if m_axi is not None:
            resolved_mode = "axi"
        elif hasattr(soc, "sdram"):
            resolved_mode = "native"
        else:
            resolved_mode = "wishbone"
    elif mode in ("native", "wishbone", "axi"):
        resolved_mode = mode
    else:
        raise ValueError(
            f"Unsupported LiteNPU DMA mode={mode!r}; expected 'auto', 'axi', 'native', or 'wishbone'."
        )

    if onchip_arena_kb < 0:
        raise ValueError(f"onchip_arena_kb ({onchip_arena_kb}) must be >= 0.")
    onchip_arena_bytes = int(onchip_arena_kb) * 1024

    eff_fifo_depth = _validate_positive_int(fifo_depth, "fifo_depth", min_value=2)
    if dma_fifo_depth is not None:
        dma_fd = _validate_positive_int(dma_fifo_depth, "dma_fifo_depth", min_value=2)
        if eff_fifo_depth != 32 and dma_fd != eff_fifo_depth:
            raise ValueError(f"Conflicting fifo_depth ({eff_fifo_depth}) and dma_fifo_depth ({dma_fd}).")
        eff_fifo_depth = dma_fd

    eff_sp_fifo_depth = (
        None if scratchpad_fifo_depth is None
        else _validate_positive_int(scratchpad_fifo_depth, "scratchpad_fifo_depth", min_value=4)
    )
    eff_sp_ram_style = (
        None if scratchpad_ram_style is None
        else _normalize_ram_style(scratchpad_ram_style, name="scratchpad_ram_style", allow_ultra=True)
    )

    resolve_prefetch_config(
        num_slots         = engine_num_slots,
        prefetch_depth    = engine_prefetch_depth,
        enable_k_prefetch = engine_enable_k_prefetch,
    )
    if not isinstance(dma_pipelined_issue, bool):
        raise ValueError(f"dma_pipelined_issue must be bool, got {dma_pipelined_issue!r}.")
    if not isinstance(dma_coalesce_rows, bool):
        raise ValueError(f"dma_coalesce_rows must be bool, got {dma_coalesce_rows!r}.")

    cdc_cmd_depth   = _validate_async_fifo_depth(native_cdc_cmd_depth,   "native_cdc_cmd_depth")
    cdc_wdata_depth = _validate_async_fifo_depth(native_cdc_wdata_depth, "native_cdc_wdata_depth")
    cdc_rdata_depth = _validate_async_fifo_depth(native_cdc_rdata_depth, "native_cdc_rdata_depth")
    norm_native_style = _normalize_ram_style(native_cdc_ram_style, name="native_cdc_ram_style")
    if native_cdc_bram_fifo is not None and not isinstance(native_cdc_bram_fifo, bool):
        raise ValueError(f"native_cdc_bram_fifo must be bool or None, got {native_cdc_bram_fifo!r}.")
    if native_cdc_bram_fifo is False and norm_native_style == "block":
        raise ValueError(
            "native_cdc_ram_style='block' requires native_cdc_bram_fifo=True (AsyncFIFOBuffered)."
        )
    if wr_cdc_max_inflight is not None:
        wr_cdc_max_inflight = _validate_positive_int(wr_cdc_max_inflight, "wr_cdc_max_inflight", min_value=1)

    if axi_cdc_role not in AXI_CDC_ROLE_DEFAULTS:
        raise ValueError(
            f"Unsupported axi_cdc_role={axi_cdc_role!r}; expected one of {sorted(AXI_CDC_ROLE_DEFAULTS)}."
        )
    axi_cdc_config = resolve_axi_cdc_depths(
        cmd_depth       = axi_cdc_cmd_depth,
        data_depth      = axi_cdc_data_depth,
        resp_depth      = axi_cdc_resp_depth,
        cpu_cmd_depth   = axi_cdc_cpu_cmd_depth,
        cpu_data_depth  = axi_cdc_cpu_data_depth,
        core_cmd_depth  = axi_cdc_core_cmd_depth,
        core_data_depth = axi_cdc_core_data_depth,
        pcie_cmd_depth  = axi_cdc_pcie_cmd_depth,
        pcie_data_depth = axi_cdc_pcie_data_depth,
        bram_fifo       = axi_cdc_bram_fifo,
        ram_style       = axi_cdc_ram_style,
    )
    if axi_cdc_clock_domain is not None and resolved_mode != "axi":
        raise ValueError("axi_cdc_clock_domain is only supported when mode='axi'.")

    soc.check_if_exists(name)
    parsed_features = HWFeature.parse(features)

    # Early fail-closed drain knob validation before creating interfaces/ports or modules.
    if drain_lanes_override is not None:
        pred_dw = None
        if resolved_mode == "axi":
            if m_axi is not None:
                pred_dw = int(m_axi.data_width) if hasattr(m_axi, "data_width") else None
            else:
                pred_dw = 128 if dma_bus_width is None else int(dma_bus_width)
        elif resolved_mode == "wishbone":
            pred_dw = int(soc.bus.data_width)
        if pred_dw is None:
            precheck_drain_lanes_override(lanes_n, tile_n, drain_lanes_override)
        else:
            validate_drain_lanes_override(
                lanes_n, tile_n, pred_dw, drain_lanes_override
            )

    eff_phys_width = PHYS_ADDR_BITS if phys_addr_width is None else int(phys_addr_width)

    if resolved_mode == "axi":
        axi_cdc = None
        fabric_m_axi = None
        if axi_cdc_clock_domain is not None and axi_cdc_clock_domain != clock_domain:
            if m_axi is None:
                eff_dw = 128 if dma_bus_width is None else int(dma_bus_width)
                fabric_m_axi = AXIInterface(
                    data_width    = eff_dw,
                    address_width = eff_phys_width,
                    addressing    = "byte",
                    id_width      = int(axi_id_width),
                    version       = "axi4",
                    clock_domain  = axi_cdc_clock_domain,
                )
            else:
                if not isinstance(m_axi, AXIInterface):
                    raise TypeError("LiteNPU mode='axi' requires an AXIInterface instance for m_axi.")
                if phys_addr_width is None:
                    eff_phys_width = int(m_axi.address_width)
                eff_dw = int(m_axi.data_width)
                fabric_m_axi = m_axi
            core_m_axi = AXIInterface(
                data_width    = eff_dw,
                address_width = int(fabric_m_axi.address_width),
                addressing    = fabric_m_axi.addressing,
                id_width      = int(fabric_m_axi.id_width),
                version       = fabric_m_axi.version,
                clock_domain  = clock_domain,
            )
            role_cfg = axi_cdc_config[axi_cdc_role]
            axi_cdc = LiteNPUAXIClockDomainCrossing(
                master         = core_m_axi,
                slave          = fabric_m_axi,
                cd_from        = clock_domain,
                cd_to          = axi_cdc_clock_domain,
                role           = axi_cdc_role,
                cmd_depth      = int(role_cfg["cmd_depth"]),
                data_depth     = int(role_cfg["data_depth"]),
                resp_depth     = int(role_cfg["resp_depth"]),
                bram_fifo      = bool(role_cfg["bram_fifo"]),
                data_ram_style = str(role_cfg["ram_style"]),
            )
        else:
            if m_axi is None:
                eff_dw = 128 if dma_bus_width is None else int(dma_bus_width)
                core_m_axi = AXIInterface(
                    data_width    = eff_dw,
                    address_width = eff_phys_width,
                    addressing    = "byte",
                    id_width      = int(axi_id_width),
                    version       = "axi4",
                    clock_domain  = clock_domain,
                )
            else:
                if not isinstance(m_axi, AXIInterface):
                    raise TypeError("LiteNPU mode='axi' requires an AXIInterface instance for m_axi.")
                if phys_addr_width is None:
                    eff_phys_width = int(m_axi.address_width)
                eff_dw = int(m_axi.data_width)
                core_m_axi = m_axi
        eff_simd_k       = min(simd_k, eff_dw // 8)
        eff_vram_bytes   = _infer_soc_vram_bytes(soc, resolved_mode, explicit_vram_bytes=vram_bytes)
        eff_dma_phys_off = _infer_soc_dma_phys_offset(
            soc,
            resolved_mode,
            mem_is_device_local      = bool(mem_is_device_local),
            explicit_dma_phys_offset = dma_phys_offset,
        )
        cfg = HardwareConfig(
            tile_m              = tile_m,
            tile_n              = tile_n,
            tile_k              = tile_k,
            simd_k              = eff_simd_k,
            lanes_n             = lanes_n,
            dma_bus_width       = eff_dw,
            features            = parsed_features,
            supported_dtypes    = supported_dtypes,
            onchip_arena_bytes  = onchip_arena_bytes,
            phys_addr_width     = eff_phys_width,
            mem_is_device_local = bool(mem_is_device_local),
            vram_bytes          = eff_vram_bytes,
            dma_phys_offset     = eff_dma_phys_off,
            w4_dsp_lanes           = w4_dsp_lanes,
            small_ram_style        = small_ram_style,
            norm_max_row_bytes     = norm_max_row_bytes,
            resize_max_pixel_bytes = resize_max_pixel_bytes,
        )
        resolve_drain_lanes(cfg, drain_lanes_override)
        core = LiteNPUCore(
            cfg                      = cfg,
            mode                     = "axi",
            m_axi                    = core_m_axi,
            fifo_depth               = eff_fifo_depth,
            with_irq                 = with_irq,
            clock_domain             = clock_domain,
            axi_id_width             = axi_id_width,
            drain_lanes_override     = drain_lanes_override,
            sys_clk_hz               = sys_hz,
            npu_clk_hz               = eff_npu_hz,
            scratchpad_fifo_depth    = eff_sp_fifo_depth,
            scratchpad_ram_style     = eff_sp_ram_style,
            engine_num_slots         = engine_num_slots,
            engine_prefetch_depth    = engine_prefetch_depth,
            engine_enable_k_prefetch = engine_enable_k_prefetch,
            dma_pipelined_issue      = dma_pipelined_issue,
            dma_coalesce_rows        = dma_coalesce_rows,
        )
        core.axi_cdc_config = axi_cdc_config
        if fabric_m_axi is not None:
            core.m_axi_fabric = fabric_m_axi
        soc.add_module(name=name, module=core)
        if axi_cdc is not None:
            setattr(soc.submodules, f"{name}_axi_cdc", axi_cdc)
        soc.add_constant(f"{name.upper()}_DMA_AXI")
    elif resolved_mode == "native":
        if not hasattr(soc, "sdram"):
            raise ValueError("LiteNPU mode='native' requires `soc.sdram` (LiteDRAM crossbar).")
        wr_cdc_cmd_cap   = None
        wr_cdc_wdata_cap = None
        if clock_domain == "sys":
            rd_port     = soc.sdram.crossbar.get_port(mode="read",  clock_domain="sys")
            wr_port     = soc.sdram.crossbar.get_port(mode="write", clock_domain="sys")
            sys_wr_port = None
            rd_cdc      = None
            wr_cdc      = None
        else:
            from litedram.common import LiteDRAMNativePort

            native_cdc_cls = _get_native_port_cdc_cls()
            sys_rd_port    = soc.sdram.crossbar.get_port(mode="read",  clock_domain="sys")
            sys_wr_port    = soc.sdram.crossbar.get_port(mode="write", clock_domain="sys")

            if norm_native_style == "auto":
                eff_native_style = (
                    "block"
                    if (
                        native_cdc_bram_fifo is True
                        or (
                            native_cdc_bram_fifo is None
                            and (
                                str(small_ram_style).strip().lower() == "block"
                                or int(sys_rd_port.data_width) >= 256
                            )
                        )
                    )
                    else "auto"
                )
            else:
                eff_native_style = norm_native_style
            eff_native_data_buffered = (eff_native_style == "block") or (native_cdc_bram_fifo is not False)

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
            rd_cdc = native_cdc_cls(
                rd_port,
                sys_rd_port,
                cmd_depth      = cdc_cmd_depth,
                wdata_depth    = cdc_wdata_depth,
                rdata_depth    = cdc_rdata_depth,
                data_buffered  = eff_native_data_buffered,
                data_ram_style = eff_native_style,
            )
            wr_cdc = native_cdc_cls(
                wr_port,
                sys_wr_port,
                cmd_depth      = cdc_cmd_depth,
                wdata_depth    = cdc_wdata_depth,
                rdata_depth    = cdc_rdata_depth,
                data_buffered  = eff_native_data_buffered,
                data_ram_style = eff_native_style,
            )
            if wr_cdc_max_inflight is None:
                wr_cdc_cmd_cap   = wr_cdc.cmd_capacity
                wr_cdc_wdata_cap = wr_cdc.wdata_capacity
        dma_bus_width    = rd_port.data_width
        eff_simd_k       = min(simd_k, dma_bus_width // 8)
        eff_vram_bytes   = _infer_soc_vram_bytes(soc, resolved_mode, rd_port=rd_port, explicit_vram_bytes=vram_bytes)
        eff_dma_phys_off = _infer_soc_dma_phys_offset(
            soc,
            resolved_mode,
            mem_is_device_local      = bool(mem_is_device_local),
            explicit_dma_phys_offset = dma_phys_offset,
        )
        cfg = HardwareConfig(
            tile_m              = tile_m,
            tile_n              = tile_n,
            tile_k              = tile_k,
            simd_k              = eff_simd_k,
            lanes_n             = lanes_n,
            dma_bus_width       = dma_bus_width,
            features            = parsed_features,
            supported_dtypes    = supported_dtypes,
            onchip_arena_bytes  = onchip_arena_bytes,
            phys_addr_width     = eff_phys_width,
            mem_is_device_local = bool(mem_is_device_local),
            vram_bytes          = eff_vram_bytes,
            dma_phys_offset     = eff_dma_phys_off,
            w4_dsp_lanes           = w4_dsp_lanes,
            small_ram_style        = small_ram_style,
            norm_max_row_bytes     = norm_max_row_bytes,
            resize_max_pixel_bytes = resize_max_pixel_bytes,
        )
        resolve_drain_lanes(cfg, drain_lanes_override)
        core = LiteNPUCore(
            cfg                       = cfg,
            rd_port                   = rd_port,
            wr_port                   = wr_port,
            sys_wr_port               = sys_wr_port,
            fifo_depth                = eff_fifo_depth,
            with_irq                  = with_irq,
            clock_domain              = clock_domain,
            drain_lanes_override      = drain_lanes_override,
            sys_clk_hz                = sys_hz,
            npu_clk_hz                = eff_npu_hz,
            scratchpad_fifo_depth     = eff_sp_fifo_depth,
            scratchpad_ram_style      = eff_sp_ram_style,
            wr_cdc_max_inflight       = wr_cdc_max_inflight,
            wr_cdc_cmd_credit_depth   = wr_cdc_cmd_cap,
            wr_cdc_wdata_credit_depth = wr_cdc_wdata_cap,
            engine_num_slots          = engine_num_slots,
            engine_prefetch_depth     = engine_prefetch_depth,
            engine_enable_k_prefetch  = engine_enable_k_prefetch,
            dma_pipelined_issue       = dma_pipelined_issue,
            dma_coalesce_rows         = dma_coalesce_rows,
        )
        core.axi_cdc_config = axi_cdc_config
        soc.add_module(name=name, module=core)
        if rd_cdc is not None and wr_cdc is not None:
            setattr(soc.submodules, f"{name}_rd_cdc", rd_cdc)
            setattr(soc.submodules, f"{name}_wr_cdc", wr_cdc)
        soc.add_constant(f"{name.upper()}_DMA_NATIVE")
    else:
        if clock_domain != "sys":
            raise ValueError(
                f"LiteNPU mode='wishbone' does not support asynchronous clock_domain={clock_domain!r}."
            )
        dma_bus_width    = soc.bus.data_width
        eff_simd_k       = min(simd_k, dma_bus_width // 8)
        eff_vram_bytes   = _infer_soc_vram_bytes(soc, resolved_mode, explicit_vram_bytes=vram_bytes)
        eff_dma_phys_off = _infer_soc_dma_phys_offset(
            soc,
            resolved_mode,
            mem_is_device_local      = bool(mem_is_device_local),
            explicit_dma_phys_offset = dma_phys_offset,
        )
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
            tile_m              = tile_m,
            tile_n              = tile_n,
            tile_k              = tile_k,
            simd_k              = eff_simd_k,
            lanes_n             = lanes_n,
            dma_bus_width       = dma_bus_width,
            features            = parsed_features,
            supported_dtypes    = supported_dtypes,
            onchip_arena_bytes  = onchip_arena_bytes,
            phys_addr_width     = eff_phys_width,
            mem_is_device_local = bool(mem_is_device_local),
            vram_bytes          = eff_vram_bytes,
            dma_phys_offset     = eff_dma_phys_off,
            w4_dsp_lanes           = w4_dsp_lanes,
            small_ram_style        = small_ram_style,
            norm_max_row_bytes     = norm_max_row_bytes,
            resize_max_pixel_bytes = resize_max_pixel_bytes,
        )
        resolve_drain_lanes(cfg, drain_lanes_override)
        core = LiteNPUCore(
            cfg                      = cfg,
            wb_rd                    = wb_rd,
            wb_wr                    = wb_wr,
            fifo_depth               = eff_fifo_depth,
            with_irq                 = with_irq,
            drain_lanes_override     = drain_lanes_override,
            sys_clk_hz               = sys_hz,
            npu_clk_hz               = eff_npu_hz,
            scratchpad_fifo_depth    = eff_sp_fifo_depth,
            scratchpad_ram_style     = eff_sp_ram_style,
            engine_num_slots         = engine_num_slots,
            engine_prefetch_depth    = engine_prefetch_depth,
            engine_enable_k_prefetch = engine_enable_k_prefetch,
            dma_pipelined_issue      = dma_pipelined_issue,
            dma_coalesce_rows        = dma_coalesce_rows,
        )
        core.axi_cdc_config = axi_cdc_config
        soc.bus.add_master(name=f"{name}_rd", master=wb_rd)
        soc.bus.add_master(name=f"{name}_wr", master=wb_wr)
        soc.add_module(name=name, module=core)
        soc.add_constant(f"{name.upper()}_DMA_WISHBONE")

    if with_irq and soc.irq.enabled:
        soc.irq.add(name, use_loc_if_exists=True)

    prefix = name.upper()
    soc.add_constant(f"{prefix}_HW_ABI_VERSION",      cfg.abi_version)
    soc.add_constant(f"{prefix}_TILE_M",              cfg.tile_m)
    soc.add_constant(f"{prefix}_TILE_N",              cfg.tile_n)
    soc.add_constant(f"{prefix}_TILE_K",              cfg.tile_k)
    soc.add_constant(f"{prefix}_SIMD_K",              cfg.simd_k)
    soc.add_constant(f"{prefix}_LANES_N",             cfg.lanes_n)
    soc.add_constant(f"{prefix}_DMA_BUS_WIDTH",       cfg.dma_bus_width)
    soc.add_constant(f"{prefix}_NUM_ENGINES",         cfg.num_engines)
    soc.add_constant(f"{prefix}_DTYPE_MASK",          cfg.dtype_mask)
    soc.add_constant(f"{prefix}_FEATURE_MASK",        cfg.feature_mask)
    soc.add_constant(f"{prefix}_FEATURES_EXPR",       cfg.features_expr)
    soc.add_constant(f"{prefix}_CMDQ_DEPTH",          core.engine.cmdq_depth)
    soc.add_constant(f"{prefix}_MAX_RING_ORDER",      CMDQ_MAX_RING_ORDER)
    soc.add_constant(f"{prefix}_SP_LINEBUF_BYTES",       cfg.sp_linebuf_bytes)
    soc.add_constant(f"{prefix}_PW_CHUNK_BYTES",         cfg.pw_chunk_bytes)
    soc.add_constant(f"{prefix}_NORM_MAX_ROW_BYTES",     cfg.norm_max_row_bytes)
    soc.add_constant(f"{prefix}_RESIZE_MAX_PIXEL_BYTES", cfg.resize_max_pixel_bytes)
    soc.add_constant(f"{prefix}_W4_DSP_LANES",           cfg.w4_dsp_lanes)
    soc.add_constant(f"{prefix}_SMALL_RAM_STYLE",        cfg.small_ram_style)
    soc.add_constant(f"{prefix}_ONCHIP_ARENA_BYTES",  cfg.onchip_arena_bytes)
    soc.add_constant(f"{prefix}_ONCHIP_ARENA_KB",     cfg.onchip_arena_kb)
    soc.add_constant(f"{prefix}_PHYS_ADDR_BITS",      cfg.phys_addr_width)
    soc.add_constant(f"{prefix}_MEM_IS_DEVICE_LOCAL", int(bool(cfg.mem_is_device_local)))
    soc.add_constant(f"{prefix}_VRAM_BYTES_LO",       cfg.vram_bytes_lo)
    soc.add_constant(f"{prefix}_VRAM_BYTES_HI",       cfg.vram_bytes_hi)
    soc.add_constant(f"{prefix}_DMA_PHYS_OFFSET_LO",  cfg.dma_phys_offset_lo)
    soc.add_constant(f"{prefix}_DMA_PHYS_OFFSET_HI",  cfg.dma_phys_offset_hi)
    soc.add_constant(f"{prefix}_CLOCK_DOMAIN",        clock_domain)
    soc.add_constant(f"{prefix}_NPU_CLK_FREQ",        eff_npu_hz)

    return core
