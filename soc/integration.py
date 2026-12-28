#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteX SoC integration wrapper (`LiteNPUCore` and `add_litenpu`) for LiteNPU (Unit U7, v4 Phase 1B)."""

from dataclasses import replace

from migen import *
from migen.genlib.cdc import GrayCounter, MultiReg, PulseSynchronizer

from litex.gen import *
from litex.soc.interconnect import wishbone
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
    ):
        self.sys_clk_hz = coerce_clk_hz(sys_clk_hz, "sys_clk_hz")
        self.npu_clk_hz = coerce_clk_hz(npu_clk_hz, "npu_clk_hz")
        (void_irq := with_irq)  # Kept for call-site compatibility; W1C `irq_status/irq_enable` is always present.
        del void_irq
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
        self.cfg             = cfg
        self.clock_domain    = clock_domain
        self.autocsr_exclude = {"npu_engine", "dma", "wr_cdc_drain"}

        if clock_domain == "sys":
            # Keep `self.engine` declared first so its CSRs start at offset 0x00 of `CSR_<NAME>_BASE`.
            self.engine     = TileEngine(
                cfg,
                cmdq_depth=cfg.cmdq_fifo_depth,
                drain_lanes_override=drain_lanes_override,
            )
            self.npu_engine = self.engine
            self.dma        = TensorDMA(
                rd_port            = rd_port,
                wr_port            = wr_port,
                wb_rd              = wb_rd,
                wb_wr              = wb_wr,
                fifo_depth         = fifo_depth,
                onchip_arena_bytes = cfg.onchip_arena_bytes,
                phys_addr_bits     = cfg.phys_addr_width,
                small_ram_style    = cfg.small_ram_style,
                mode               = norm_mode,
                m_axi              = m_axi,
                data_width         = cfg.dma_bus_width,
                axi_id_width       = axi_id_width,
                vram_bytes         = cfg.vram_bytes,
                dma_phys_offset    = cfg.dma_phys_offset,
            )
        else:
            if wb_rd is not None or wb_wr is not None or norm_mode == "wishbone":
                raise ValueError(
                    f"LiteNPUCore clock_domain={clock_domain!r} requires AXI or LiteDRAMNativePort DMA, not Wishbone."
                )
            self.npu_engine = ClockDomainsRenamer(clock_domain)(
                TileEngine(
                    cfg,
                    cmdq_depth=cfg.cmdq_fifo_depth,
                    cdc_mode=True,
                    drain_lanes_override=drain_lanes_override,
                )
            )
            self.dma = ClockDomainsRenamer(clock_domain)(
                TensorDMA(
                    rd_port            = rd_port,
                    wr_port            = wr_port,
                    fifo_depth         = fifo_depth,
                    onchip_arena_bytes = cfg.onchip_arena_bytes,
                    phys_addr_bits     = cfg.phys_addr_width,
                    small_ram_style    = cfg.small_ram_style,
                    mode               = norm_mode,
                    m_axi              = m_axi,
                    data_width         = cfg.dma_bus_width,
                    axi_id_width       = axi_id_width,
                    vram_bytes         = cfg.vram_bytes,
                    dma_phys_offset    = cfg.dma_phys_offset,
                )
            )
            if sys_wr_port is not None and wr_port is not None:
                self.wr_cdc_drain = _NativeWriteCDCDrainTracker(wr_port, sys_wr_port, npu_cd=clock_domain)
                self.comb += self.dma.ext_wr_drained.eq(self.wr_cdc_drain.drained_npu)
            # Declare `self.engine` first among AutoCSR children so `0x00..0xD8` CSR offsets match 1:1.
            self.engine = _EngineCDCBridge(cfg, self.npu_engine, clock_domain=clock_domain)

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
) -> LiteNPUCore:
    """Attach a `LiteNPUCore` accelerator to a LiteX `SoCCore` / `SoCMini` instance.

    `phys_addr_width=None` infers the physical address width from a supplied
    `m_axi.address_width` in AXI mode, or defaults to `PHYS_ADDR_BITS` (48) otherwise.
    `sys_clk_hz`/`npu_clk_hz` report clocks to the info CSRs (derived from `soc.sys_clk_freq` and
    `npu_clk_freq`; an explicit non-zero `sys_clk_hz` must match `soc.sys_clk_freq`).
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
        if m_axi is None:
            eff_dw = 128 if dma_bus_width is None else int(dma_bus_width)
            m_axi = AXIInterface(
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
            cfg                  = cfg,
            mode                 = "axi",
            m_axi                = m_axi,
            fifo_depth           = fifo_depth,
            with_irq             = with_irq,
            clock_domain         = clock_domain,
            axi_id_width         = axi_id_width,
            drain_lanes_override = drain_lanes_override,
            sys_clk_hz           = sys_hz,
            npu_clk_hz           = eff_npu_hz,
        )
        soc.add_module(name=name, module=core)
        soc.add_constant(f"{name.upper()}_DMA_AXI")
    elif resolved_mode == "native":
        if not hasattr(soc, "sdram"):
            raise ValueError("LiteNPU mode='native' requires `soc.sdram` (LiteDRAM crossbar).")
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
            cdc_cmd_depth   = 16
            cdc_wdata_depth = 32
            cdc_rdata_depth = 32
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
            cfg                  = cfg,
            rd_port              = rd_port,
            wr_port              = wr_port,
            sys_wr_port          = sys_wr_port,
            fifo_depth           = fifo_depth,
            with_irq             = with_irq,
            clock_domain         = clock_domain,
            drain_lanes_override = drain_lanes_override,
            sys_clk_hz           = sys_hz,
            npu_clk_hz           = eff_npu_hz,
        )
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
            cfg                  = cfg,
            wb_rd                = wb_rd,
            wb_wr                = wb_wr,
            fifo_depth           = fifo_depth,
            with_irq             = with_irq,
            drain_lanes_override = drain_lanes_override,
            sys_clk_hz           = sys_hz,
            npu_clk_hz           = eff_npu_hz,
        )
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
