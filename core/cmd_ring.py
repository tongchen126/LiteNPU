#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Streaming 64-Byte Circular Hardware Descriptor Ring (`CommandRing v2`) for `TileEngine` (v4 Phase 1B)."""

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream

from litenpu.common import (
    AddrSpaceID,
    CMDQ_DEFAULT_RING_ORDER,
    CMDQ_MAX_RING_ORDER,
    CMDQ_MIN_RING_ORDER,
    DescOpcode,
    PHYS_ADDR_BITS,
)
from litenpu.core.buffers import apply_small_sync_ram_style
from litenpu.core.subengine import DMA_CMD_LAYOUT, drive_dma_cmd_1d, make_dma_cmd_layout


# Constants ----------------------------------------------------------------------------------------

HW_DESC_BYTES = 64
HW_DESC_WORDS = 16


# Streaming Circular Hardware Tile Descriptor Ring (`CommandRing v2`) ------------------------------

class CommandRing(LiteXModule):
    """Non-stop circular burst-prefetching Block-RAM descriptor queue & back-to-back dispatcher.

    Upgrades v3 single-batch `CommandRing` to v4 Phase 1B streaming `CommandRing v2`:
      1. 64-bit circular ring base (`ring_base` `48-bit` physical + `ring_base_ovf` + 64B alignment
         validation) and configurable power-of-two capacity `ring_size = 1 << ring_order`
         (`ring_order in [5..16]` -> `32..65536` 64B descriptors).
      2. Wrap-safe burst prefetching: automatically truncates DMA burst reads at the external ring
         tail `(ring_mask + 1)` and wraps immediately to `ring_base + 0` on the next pass without
         ever reading past the end of the circular buffer.
      3. Non-stop monotonic `wptr / rptr` streaming: software advances 32-bit `wptr` at any time
         (including while tiles are actively computing) and hardware continuously prefetches and
         dispatches back-to-back (`2` cycles inter-tile gap). Immediately halts with `err_cfg = 1`
         if `(wptr - rptr) > ring_size` (ring overflow) or `ring_order` is invalid.
      4. Inline pseudo-descriptors (`w15[31:28]` = `DescOpcode`):
           - `0x0 = TILE`: dispatches standard 64B operator descriptor to `TileEngine`.
           - `0x1 = OP_SET_BASE`: updates `BASE_REG[w15[27:25]] = {w2, w1}` in 1 cycle (`err_cfg` if
             `target_space == 7`) and pulses on-chip cache invalidation without starting `TileEngine`.
           - `0x2 = OP_NOP_FENCE`: no-op barrier advancing `rptr` and optional `IRQ_FENCE`.
           - `0x3..0xF`: halts immediately with `err_cfg = 1`.
      5. Strict write-commit `IRQ_FENCE` (`w15[24]`): waits until the descriptor completes AND
         `wr_done == 1` (including async `cd_npu -> cd_sys` write drain) before incrementing
         monotonic 32-bit `completed_seq` and pulsing `fence_done_pulse`.
    """

    def __init__(
        self,
        dma_bus_width:   int = 128,
        ring_depth:      int = 32,
        phys_addr_width: int = PHYS_ADDR_BITS,
        small_ram_style: str = "auto",
    ):
        if dma_bus_width not in (32, 64, 128, 256):
            raise ValueError(f"dma_bus_width ({dma_bus_width}) must be 32, 64, 128, or 256.")
        if ring_depth < 2 or (ring_depth & (ring_depth - 1)) != 0 or ring_depth > 128:
            raise ValueError(f"ring_depth ({ring_depth}) must be a power of two in [2..128].")

        dma_bytes      = dma_bus_width // 8
        beats_per_desc = HW_DESC_BYTES // dma_bytes
        beats_shift    = log2_int(beats_per_desc)
        u32_per_beat   = dma_bus_width // 32
        total_words    = ring_depth * beats_per_desc
        addr_bits      = int(phys_addr_width)

        self.dma_bus_width   = dma_bus_width
        self.ring_depth      = ring_depth
        self.beats_per_desc  = beats_per_desc
        self.phys_addr_width = addr_bits

        # Control & Circular Ring Parameter Inputs.
        self.soft_reset     = Signal()
        self.cmd_abort      = Signal()
        self.ring_base      = Signal(addr_bits)
        self.ring_base_ovf  = Signal()
        self.ring_order     = Signal(8, reset=CMDQ_DEFAULT_RING_ORDER)
        self.ring_order_ovf = Signal()
        self.wptr           = Signal(32)
        self.dma_draining   = Signal()
        self.wr_done        = Signal(reset=1)

        # `TileEngine` Handshake Inputs.
        self.engine_busy    = Signal()
        self.engine_rd_idle = Signal()
        self.engine_dma_err = Signal()
        self.engine_cfg_err = Signal()
        self.engine_stall   = Signal()
        self.dma_err_in     = Signal()

        # Descriptor Burst-Fetch Read Stream (active strictly when `self.fetching == 1` and
        # mutually exclusive with `TileEngine` reads via `engine_rd_idle` + `~fetch_busy` gate).
        self.fetching = Signal()
        self.rd_cmd   = stream.Endpoint(make_dma_cmd_layout(addr_bits), name="cmdq_rd_cmd")
        self.rd_data  = stream.Endpoint([("data", dma_bus_width)], name="cmdq_rd_data")

        # Active Tile Configuration, Inline `OP_SET_BASE` & Fence Outputs to `TileEngine`.
        self.active       = Signal()
        self.tile_start   = Signal()
        self.active_words = [
            Signal(32, name=f"cmdq_act_w{i}", reset_less=True) for i in range(HW_DESC_WORDS)
        ]
        self.op_set_base_we    = Signal()
        self.op_set_base_space = Signal(3)
        self.op_set_base_lo    = Signal(32)
        self.op_set_base_hi    = Signal(32)
        self.fence_done_pulse  = Signal()

        # Status, Streaming Pointers & Telemetry Outputs.
        self.busy               = Signal()
        self.idle               = Signal()
        self.err                = Signal()
        self.err_dma            = Signal()
        self.err_cfg            = Signal()
        self.rptr               = Signal(32)
        self.completed_seq      = Signal(32)
        self.err_idx            = Signal(32)
        self.batch_cycles       = Signal(32)
        self.batch_stall_cycles = Signal(32)
        self.perf_cycle_inc     = Signal()
        self.perf_stall_inc     = Signal()

        # # #

        ptr_bits   = max(1, bits_for(ring_depth - 1))
        lvl_bits   = max(1, bits_for(ring_depth))
        beat_bits  = max(1, bits_for(beats_per_desc - 1))
        chunk_bits = max(1, bits_for(total_words))

        # Vendor-agnostic Simple Dual-Port synchronous Block RAM (`async_read=False`, no read reset).
        desc_mem = apply_small_sync_ram_style(
            Memory(dma_bus_width, total_words, name="desc_mem"),
            small_ram_style,
        )
        wr_port  = desc_mem.get_port(write_capable=True)
        rd_port  = desc_mem.get_port(async_read=False)
        self.specials += desc_mem, wr_port, rd_port

        clr_all = Signal()
        self.comb += clr_all.eq(self.soft_reset | self.cmd_abort)

        # On-Chip Prefetch FIFO Pointers & Descriptor Occupancy (`desc_level` in `[0..ring_depth]`).
        wr_desc_ptr    = Signal(ptr_bits)
        wr_beat_idx    = Signal(beat_bits)
        rd_desc_ptr    = Signal(ptr_bits)
        rd_beat_idx    = Signal(beat_bits)
        cap_beat_idx   = Signal(beat_bits)
        stg_cap_en      = Signal()
        desc_level      = Signal(lvl_bits)
        self.desc_level = desc_level
        inc_fifo_desc   = Signal()
        pop_fifo_desc  = Signal()
        reset_fifo     = Signal()
        consume_staged = Signal()
        set_staged     = Signal()

        staged_valid = Signal()
        staged_words = [Signal(32, name=f"cmdq_stg_w{i}", reset_less=True) for i in range(HW_DESC_WORDS)]

        self.comb += [
            wr_port.adr.eq(Cat(wr_beat_idx, wr_desc_ptr)),
            wr_port.dat_w.eq(self.rd_data.data),
            rd_port.adr.eq(Cat(rd_beat_idx, rd_desc_ptr)),
        ]

        for b in range(beats_per_desc):
            stg_we_b = Signal(name=f"cmdq_stg_we_b{b}")
            self.comb += stg_we_b.eq(stg_cap_en & (cap_beat_idx == b))
            self.sync += If(stg_we_b,
                *[
                    staged_words[b * u32_per_beat + u].eq(rd_port.dat_r[u * 32 : (u + 1) * 32])
                    for u in range(u32_per_beat)
                    if (b * u32_per_beat + u) < HW_DESC_WORDS
                ],
            )

        self.sync += [
            If(clr_all | reset_fifo,
                desc_level.eq(0),
            ).Elif(inc_fifo_desc & ~pop_fifo_desc,
                desc_level.eq(desc_level + 1),
            ).Elif(~inc_fifo_desc & pop_fifo_desc,
                desc_level.eq(desc_level - 1),
            ),
            If(clr_all | reset_fifo | consume_staged,
                staged_valid.eq(0),
            ).Elif(set_staged,
                staged_valid.eq(1),
            ),
        ]

        # ------------------------------------------------------------------------------------------
        # 1. Background Stage Reader FSM (`stg_fsm`): Pre-stages next 64B descriptor during compute
        # ------------------------------------------------------------------------------------------
        busy_reg = Signal()
        err_reg  = Signal()

        self.stg_fsm = stg_fsm = ResetInserter()(FSM(reset_state="STG_IDLE"))
        self.comb += stg_fsm.reset.eq(clr_all | reset_fifo)

        stg_fsm.act("STG_IDLE",
            NextValue(rd_beat_idx, 0),
            If(busy_reg & ~err_reg & ~staged_valid & (desc_level != 0),
                NextValue(cap_beat_idx, 0),
                NextValue(rd_beat_idx, 1 if beats_per_desc > 1 else 0),
                NextState("STG_READ"),
            ),
        )

        stg_fsm.act("STG_READ",
            stg_cap_en.eq(1),
            If(cap_beat_idx == (beats_per_desc - 1),
                pop_fifo_desc.eq(1),
                set_staged.eq(1),
                NextValue(rd_desc_ptr, rd_desc_ptr + 1),
                NextValue(rd_beat_idx, 0),
                NextState("STG_IDLE"),
            ).Else(
                NextValue(cap_beat_idx, cap_beat_idx + 1),
                If(cap_beat_idx == (beats_per_desc - 2),
                    NextValue(rd_beat_idx, 0),
                ).Else(
                    NextValue(rd_beat_idx, rd_beat_idx + 1),
                ),
            ),
        )
        # Keep `stg_fsm` state >=2 bits so Vivado 2026.1 `xelab` NonSizing Optimizer never miscompiles 1-bit `case`.
        stg_fsm.act("STG_RSVD",
            NextState("STG_IDLE"),
        )

        # ------------------------------------------------------------------------------------------
        # 2. Circular Ring Geometry, Wrap-Safe Burst Prefetch & Streaming Dispatch FSM (`ring_fsm`)
        # ------------------------------------------------------------------------------------------
        err_dma_reg       = Signal()
        err_cfg_reg       = Signal()
        fetching_reg      = Signal()
        perf_active_reg   = Signal()
        rptr_reg          = Signal(32)
        rptr_plus1_reg    = Signal(32, reset=1)
        fptr_reg          = Signal(32)
        completed_seq_reg = Signal(32)
        err_idx_reg       = Signal(32)
        batch_cyc_reg     = Signal(32)
        batch_stall_reg   = Signal(32)

        burst_budget    = Signal(lvl_bits, reset_less=True)
        # Compact prep captures (exact for every validated chunk-selection case).
        prep_unf_low    = Signal(lvl_bits, reset_less=True)
        prep_unf_hi_nz  = Signal(reset_less=True)
        prep_tw_low     = Signal(lvl_bits, reset_less=True)
        prep_tw_hi_nz   = Signal(reset_less=True)
        prep_cfg_bad    = Signal(reset_less=True)
        prep_dma_bad    = Signal(reset_less=True)
        # Split fetch-address sum (`ring_base + slot_idx*64` mod 2^(addr_bits+1)).
        total_bits      = addr_bits + 1
        sum_lo_bits     = min(22, total_bits)
        sum_hi_bits     = total_bits - sum_lo_bits
        prep_sum_lo     = Signal(sum_lo_bits, reset_less=True)
        if sum_hi_bits > 0:
            prep_sum_carry = Signal(reset_less=True)
            prep_sum_hi0   = Signal(sum_hi_bits, reset_less=True)
            prep_sum_hi1   = Signal(sum_hi_bits, reset_less=True)
        fetch_addr      = Signal(addr_bits, reset_less=True)
        fetch_addr_ovf  = Signal(reset_less=True)
        cur_chunk_descs = Signal(lvl_bits, reset_less=True)
        cur_chunk_beats = Signal(chunk_bits, reset_less=True)
        cur_chunk_bytes = Signal(16, reset_less=True)
        cur_chunk_last_beat = Signal(chunk_bits, reset_less=True)
        fptr_after_fetch_r  = Signal(32, reset_less=True)
        fetch_beat_cnt  = Signal(chunk_bits, reset_less=True)

        latch_active    = Signal()
        finish_pulse    = Signal()
        order_valid     = Signal()
        ring_size       = Signal(17)
        ring_mask       = Signal(16)
        base_misaligned = Signal()
        has_pending     = Signal()

        slot_idx        = Signal(16)
        to_wrap         = Signal(17)
        slot_byte_off   = Signal(22)
        unf_gt_budget_c = Signal()
        budget_cap_c    = Signal(lvl_bits)
        tw_lt_budget_c  = Signal()
        chunk_descs_c   = Signal(lvl_bits)
        chunk_zero_c    = Signal()
        chunk_beats_c   = Signal(chunk_bits)
        chunk_bytes_c   = Signal(16)
        chunk_last_beat_c = Signal(chunk_bits)
        ring_overflow_c = Signal()
        unfetched_ok_c  = Signal()
        unf_hi_nz_c     = Signal()

        order_cases = {
            o: ring_size.eq(1 << o)
            for o in range(CMDQ_MIN_RING_ORDER, CMDQ_MAX_RING_ORDER + 1)
        }
        order_cases["default"] = ring_size.eq(1 << CMDQ_DEFAULT_RING_ORDER)

        # Width-exact split 32-bit modular difference helpers (`(a - b) mod 2^32`):
        # parallel 16-bit halves with borrow-select avoid the serial 32-bit subtract + 32-bit
        # compare carry chain while staying bit-exact for all 2^32 inputs.
        def _split_diff(a, b, tag):
            al, ah = a[0:16], a[16:32]
            bl, bh = b[0:16], b[16:32]
            dl  = Signal(16, name=f"cmdq_{tag}_dlo")
            bor = Signal(name=f"cmdq_{tag}_bor")
            dh0 = Signal(16, name=f"cmdq_{tag}_dh0")
            dh1 = Signal(16, name=f"cmdq_{tag}_dh1")
            self.comb += [
                dl.eq(al - bl),
                bor.eq(al < bl),
                dh0.eq(ah - bh),
                dh1.eq(ah - bh - 1),
            ]
            return dl, bor, dh0, dh1

        def _diff_le_ring(dl, bor, dh0, dh1, tag):
            dh_zero = Signal(name=f"cmdq_{tag}_dhz")
            dh_one  = Signal(name=f"cmdq_{tag}_dho")
            dl_le   = Signal(name=f"cmdq_{tag}_dlle")
            le      = Signal(name=f"cmdq_{tag}_le")
            self.comb += [
                dh_zero.eq(Mux(bor, dh1 == 0, dh0 == 0)),
                dh_one.eq(Mux(bor, dh1 == 1, dh0 == 1)),
                dl_le.eq(dl <= ring_size[0:16]),
                le.eq(Mux(
                    ring_size[16],
                    dh_zero | (dh_one & (dl == 0)),
                    dh_zero & dl_le,
                )),
            ]
            return le, dh_zero, dh_one

        pend_dl, pend_bor, pend_dh0, pend_dh1 = _split_diff(self.wptr, rptr_reg, "pend")
        unf_dl,  unf_bor,  unf_dh0,  unf_dh1  = _split_diff(self.wptr, fptr_reg, "unf")
        rem_dl,  rem_bor,  rem_dh0,  rem_dh1  = _split_diff(self.wptr, rptr_plus1_reg, "rem")
        fetch_dl, fetch_bor, fetch_dh0, fetch_dh1 = _split_diff(
            self.wptr, fptr_after_fetch_r, "fetch"
        )
        pending_le_ring, _, _ = _diff_le_ring(
            pend_dl, pend_bor, pend_dh0, pend_dh1, "pend"
        )
        unfetched_le_ring, unf_dh_zero, _ = _diff_le_ring(
            unf_dl, unf_bor, unf_dh0, unf_dh1, "unf"
        )
        rem_le_ring, _, _ = _diff_le_ring(rem_dl, rem_bor, rem_dh0, rem_dh1, "rem")
        fetch_le_ring, _, _ = _diff_le_ring(
            fetch_dl, fetch_bor, fetch_dh0, fetch_dh1, "fetch"
        )

        # Split fetch-address sum: parallel 22-bit low add and high-part +1 increment.
        fetch_addr_c     = Signal(addr_bits)
        fetch_addr_ovf_c = Signal()
        if sum_hi_bits > 0:
            sum_lo_ext        = Signal(sum_lo_bits + 1)
            fetch_sum_hi0_c   = Signal(sum_hi_bits)
            fetch_sum_hi1_c   = Signal(sum_hi_bits)
            fetch_sum_hi_sel_c = Signal(sum_hi_bits)
            fetch_sum_ovf_c   = Signal()
            fetch_sum_lo_c    = sum_lo_ext[0:sum_lo_bits]
            self.comb += [
                sum_lo_ext.eq(
                    Cat(self.ring_base[0:sum_lo_bits], Constant(0, 1)) +
                    Cat(slot_byte_off, Constant(0, 1))
                ),
                fetch_sum_hi0_c.eq(
                    Cat(self.ring_base[22:addr_bits], Constant(0, 1))
                    if addr_bits > 22 else
                    Constant(0, 1)
                ),
                fetch_sum_hi1_c.eq(fetch_sum_hi0_c + Constant(1, sum_hi_bits)),
                fetch_sum_hi_sel_c.eq(Mux(prep_sum_carry, prep_sum_hi1, prep_sum_hi0)),
                fetch_sum_ovf_c.eq(
                    Mux(
                        sum_lo_ext[sum_lo_bits],
                        fetch_sum_hi1_c[sum_hi_bits - 1],
                        fetch_sum_hi0_c[sum_hi_bits - 1],
                    )
                ),
                fetch_addr_ovf_c.eq(fetch_sum_hi_sel_c[sum_hi_bits - 1]),
            ]
            if sum_hi_bits > 1:
                self.comb += fetch_addr_c.eq(
                    Cat(prep_sum_lo, fetch_sum_hi_sel_c[0:sum_hi_bits - 1])
                )
            else:
                self.comb += fetch_addr_c.eq(prep_sum_lo)
        else:
            full_sum_ext     = Signal(total_bits)
            fetch_sum_lo_c   = full_sum_ext
            self.comb += [
                full_sum_ext.eq(
                    Cat(self.ring_base, Constant(0, 1)) +
                    slot_byte_off[0:total_bits]
                ),
                fetch_addr_c.eq(prep_sum_lo[0:addr_bits]),
                fetch_addr_ovf_c.eq(prep_sum_lo[addr_bits]),
            ]
            fetch_sum_ovf_c = full_sum_ext[addr_bits]

        act_w15       = self.active_words[15]
        act_opcode    = Signal(4)
        act_op_space  = Signal(3)
        act_irq_fence = Signal()

        self.comb += [
            Case(self.ring_order, order_cases),
            order_valid.eq(
                ~self.ring_order_ovf &
                (self.ring_order >= CMDQ_MIN_RING_ORDER) &
                (self.ring_order <= CMDQ_MAX_RING_ORDER)
            ),
            ring_mask.eq((ring_size - 1)[:16]),
            base_misaligned.eq((self.ring_base[0:6] != 0) | self.ring_base_ovf),
            has_pending.eq((self.wptr != rptr_reg) & ~err_reg),
            ring_overflow_c.eq(~pending_le_ring),
            unfetched_ok_c.eq(unfetched_le_ring),
            unf_hi_nz_c.eq((~unf_dh_zero) | (unf_dl[lvl_bits:16] != 0)),

            slot_idx.eq(fptr_reg[:16] & ring_mask),
            to_wrap.eq(ring_size - slot_idx),
            slot_byte_off.eq(Cat(Constant(0, 6), slot_idx)),

            # Width-exact chunk selection (all compares lvl_bits wide, no wide multiply).
            unf_gt_budget_c.eq(prep_unf_hi_nz | (prep_unf_low > burst_budget)),
            budget_cap_c.eq(Mux(unf_gt_budget_c, burst_budget, prep_unf_low)),
            tw_lt_budget_c.eq((~prep_tw_hi_nz) & (prep_tw_low < budget_cap_c)),
            chunk_descs_c.eq(Mux(tw_lt_budget_c, prep_tw_low, budget_cap_c)),
            chunk_zero_c.eq(chunk_descs_c == 0),
            chunk_beats_c.eq(Cat(Constant(0, beats_shift), chunk_descs_c)),
            chunk_bytes_c.eq(Cat(Constant(0, 6), chunk_descs_c)),
            chunk_last_beat_c.eq(chunk_beats_c - 1),

            act_opcode.eq(act_w15[28:32]),
            act_op_space.eq(act_w15[25:28]),
            act_irq_fence.eq(act_w15[24]),
            self.op_set_base_space.eq(act_op_space),
            self.op_set_base_lo.eq(self.active_words[1]),
            self.op_set_base_hi.eq(self.active_words[2]),

            self.fetching.eq(fetching_reg),
            self.active.eq(busy_reg),
            self.busy.eq(busy_reg | has_pending | self.dma_draining),
            self.idle.eq(~busy_reg & ~has_pending & ~self.dma_draining & ~err_reg),
            self.err.eq(err_reg),
            self.err_dma.eq(err_dma_reg),
            self.err_cfg.eq(err_cfg_reg),
            self.rptr.eq(rptr_reg),
            self.completed_seq.eq(completed_seq_reg),
            self.err_idx.eq(err_idx_reg),
            self.batch_cycles.eq(batch_cyc_reg),
            self.batch_stall_cycles.eq(batch_stall_reg),
        ]

        # Registered geometry summary flags + freshness snapshot. Every retire/consume decision
        # uses these registered flags when `geo_fresh` proves the snapshot matches the live
        # geometry (a geometry change costs exactly one settle cycle; normal operation is +0).
        geo_order_ok_r = Signal(reset_less=True)
        geo_base_bad_r = Signal(reset_less=True)
        geo_pend_ovf_r = Signal(reset_less=True)
        geo_unf_ok_r   = Signal(reset_less=True)
        geo_rem_ok_r   = Signal(reset_less=True)
        geo_fetch_ok_r = Signal(reset_less=True)
        geo_snap_bits  = 32 * 5 + 8 + 1 + addr_bits + 1
        geo_snap_r     = Signal(geo_snap_bits, reset_less=True)
        geo_snap_valid = Signal()
        geo_fresh      = Signal()
        geo_snap_cat   = Cat(
            self.wptr,
            rptr_reg,
            rptr_plus1_reg,
            fptr_reg,
            fptr_after_fetch_r,
            self.ring_order,
            self.ring_order_ovf,
            self.ring_base,
            self.ring_base_ovf,
        )
        self.comb += geo_fresh.eq(geo_snap_valid & (geo_snap_r == geo_snap_cat))
        self.sync += [
            geo_order_ok_r.eq(order_valid),
            geo_base_bad_r.eq(base_misaligned),
            geo_pend_ovf_r.eq(ring_overflow_c),
            geo_unf_ok_r.eq(unfetched_ok_c),
            geo_rem_ok_r.eq(rem_le_ring),
            geo_fetch_ok_r.eq(fetch_le_ring),
            geo_snap_r.eq(geo_snap_cat),
            geo_snap_valid.eq(1),
        ]

        self.sync += If(latch_active,
            *[self.active_words[i].eq(staged_words[i]) for i in range(HW_DESC_WORDS)],
        )

        self.ring_fsm = ring_fsm = ResetInserter()(FSM(reset_state="IDLE"))
        self.comb += ring_fsm.reset.eq(clr_all)

        self.fetch_fsm = fetch_fsm = ResetInserter()(FSM(reset_state="FETCH_IDLE"))
        self.comb += fetch_fsm.reset.eq(clr_all)

        fetch_busy      = Signal()
        fetch_is_bg     = Signal()
        fg_fetch_req    = Signal()
        free_slots      = Signal(lvl_bits)
        bg_fetch_window = Signal()
        bg_fetch_cond   = Signal()

        halt_err_pulse     = Signal()
        halt_use_next_rptr = Signal()
        halt_dma_err       = Signal()
        halt_cfg_err       = Signal()

        fetch_halt_err     = Signal()
        fetch_halt_dma     = Signal()
        fetch_halt_cfg     = Signal()

        any_err_halt       = Signal()
        any_err_dma        = Signal()
        any_err_cfg        = Signal()

        self.comb += [
            # Purely registered fetch-busy predicate (zero combinational dependency on
            # `engine_rd_idle`, `bg_fetch_cond`, `fg_fetch_req`, or error pulses).
            fetch_busy.eq(~fetch_fsm.ongoing("FETCH_IDLE") | fetching_reg),
            free_slots.eq(ring_depth - desc_level),
            bg_fetch_window.eq(
                (ring_fsm.ongoing("WAIT_TILE") & self.engine_busy) |
                ring_fsm.ongoing("WAIT_FENCE_DRAIN") |
                ring_fsm.ongoing("WAIT_SET_BASE_DRAIN")
            ),
            bg_fetch_cond.eq(
                busy_reg &
                ~err_reg &
                ~fetching_reg &
                ~clr_all &
                ~self.dma_draining &
                ~reset_fifo &
                bg_fetch_window &
                self.engine_rd_idle &
                (desc_level <= (ring_depth // 2)) &
                (free_slots != 0) &
                (self.wptr != fptr_reg)
            ),
            any_err_halt.eq(halt_err_pulse | fetch_halt_err),
            any_err_dma.eq(Mux(fetch_halt_err, fetch_halt_dma, halt_dma_err)),
            any_err_cfg.eq(Mux(fetch_halt_err, fetch_halt_cfg, halt_cfg_err)),
        ]

        def _halt_on_error(use_next_rptr: bool, is_dma_err, is_cfg_err):
            return [
                finish_pulse.eq(1),
                halt_err_pulse.eq(1),
                *([halt_use_next_rptr.eq(1)] if use_next_rptr else []),
                halt_dma_err.eq(is_dma_err),
                halt_cfg_err.eq(is_cfg_err),
                NextValue(busy_reg, 0),
                NextState("IDLE"),
            ]

        def _fetch_halt_on_error(is_dma_err, is_cfg_err):
            return [
                fetch_halt_err.eq(1),
                fetch_halt_dma.eq(is_dma_err),
                fetch_halt_cfg.eq(is_cfg_err),
                NextValue(fetching_reg, 0),
                NextValue(burst_budget, 0),
                NextState("FETCH_IDLE"),
            ]

        def _prep_capture_stmts(preserve_bad: bool = False):
            cfg_bad_c = (~order_valid) | ring_overflow_c | (~unfetched_ok_c)
            dma_bad_c = base_misaligned | fetch_sum_ovf_c
            stmts = [
                NextValue(prep_unf_low,   unf_dl[0:lvl_bits]),
                NextValue(prep_unf_hi_nz, unf_hi_nz_c),
                NextValue(prep_tw_low,    to_wrap[0:lvl_bits]),
                NextValue(prep_tw_hi_nz,  to_wrap[lvl_bits:17] != 0),
                # A recapture after a mid-prep geometry change must retain errors already
                # observed at FETCH_PREP (the baseline latches prep_cfg_bad/prep_dma_bad from
                # FETCH_PREP and ORs them with live FETCH_CHUNK checks).
                NextValue(prep_cfg_bad,   (prep_cfg_bad | cfg_bad_c) if preserve_bad else cfg_bad_c),
                NextValue(prep_dma_bad,   (prep_dma_bad | dma_bad_c) if preserve_bad else dma_bad_c),
                NextValue(prep_sum_lo,    fetch_sum_lo_c),
            ]
            if sum_hi_bits > 0:
                stmts += [
                    NextValue(prep_sum_carry, sum_lo_ext[sum_lo_bits]),
                    NextValue(prep_sum_hi0,   fetch_sum_hi0_c),
                    NextValue(prep_sum_hi1,   fetch_sum_hi1_c),
                ]
            return stmts

        # ------------------------------------------------------------------------------------------
        # 2A. Decoupled Descriptor Fetch FSM (`fetch_fsm`): Foreground Empty & Low-Watermark Refill
        # ------------------------------------------------------------------------------------------
        is_last_beat_c = Signal()
        self.comb += is_last_beat_c.eq(fetch_beat_cnt == cur_chunk_last_beat)

        fetch_fsm.act("FETCH_IDLE",
            NextValue(fetching_reg, 0),
            If(~clr_all & ~err_reg,
                If(fg_fetch_req,
                    NextValue(fetch_is_bg,  0),
                    NextValue(burst_budget, ring_depth),
                    NextState("FETCH_PREP"),
                ).Elif(bg_fetch_cond,
                    NextValue(fetch_is_bg,  1),
                    NextValue(burst_budget, free_slots),
                    NextState("FETCH_PREP"),
                ),
            ),
        )

        fetch_fsm.act("FETCH_PREP",
            If(err_reg | reset_fifo,
                NextValue(fetching_reg, 0),
                NextState("FETCH_IDLE"),
            ).Elif(fetch_is_bg & (~self.engine_rd_idle | self.dma_draining),
                NextValue(fetching_reg, 0),
                NextState("FETCH_IDLE"),
            ).Else(
                *_prep_capture_stmts(),
                NextState("FETCH_CHUNK"),
            ),
        )

        fetch_fsm.act("FETCH_CHUNK",
            # Evaluate freshness and latched errors before background cancel so `fetch_halt_err`
            # never depends combinationally on `self.engine_rd_idle` or `halt_err_pulse`.
            If(err_reg | reset_fifo,
                NextValue(fetching_reg, 0),
                NextState("FETCH_IDLE"),
            ).Elif(~geo_fresh,
                *_prep_capture_stmts(preserve_bad=True),
                NextState("FETCH_CHUNK"),
            ).Elif(prep_cfg_bad,
                *_fetch_halt_on_error(0, 1),
            ).Elif(prep_dma_bad,
                *_fetch_halt_on_error(1, 0),
            ).Elif(chunk_zero_c | (fetch_is_bg & (~self.engine_rd_idle | self.dma_draining)),
                NextValue(fetching_reg, 0),
                NextState("FETCH_IDLE"),
            ).Else(
                NextValue(fetch_addr,          fetch_addr_c),
                NextValue(fetch_addr_ovf,      fetch_addr_ovf_c),
                NextValue(cur_chunk_descs,     chunk_descs_c),
                NextValue(cur_chunk_beats,     chunk_beats_c),
                NextValue(cur_chunk_bytes,     chunk_bytes_c),
                NextValue(cur_chunk_last_beat, chunk_last_beat_c),
                NextValue(fptr_after_fetch_r,  (fptr_reg + chunk_descs_c)[:32]),
                NextValue(wr_beat_idx,         0),
                NextValue(fetch_beat_cnt,      0),
                NextValue(fetching_reg,        1),
                NextState("FETCH_ISSUE"),
            ),
        )

        fetch_fsm.act("FETCH_ISSUE",
            If(err_reg,
                NextValue(fetching_reg, 0),
                NextState("FETCH_IDLE"),
            ).Else(
                *drive_dma_cmd_1d(self.rd_cmd, fetch_addr, cur_chunk_bytes),
                If(self.dma_err_in | fetch_addr_ovf,
                    *_fetch_halt_on_error(1, 0),
                ).Elif(self.rd_cmd.ready,
                    NextState("FETCH_WAIT"),
                ),
            ),
        )

        fetch_fsm.act("FETCH_WAIT",
            # Non-last beats handshake every cycle; the last beat waits for fresh geometry flags
            # (normally fresh already -> +0 cycles) so error/wrap decisions use registered flags.
            self.rd_data.ready.eq(~is_last_beat_c | geo_fresh),
            If(err_reg,
                NextValue(fetching_reg, 0),
                NextState("FETCH_IDLE"),
            ).Elif(self.dma_err_in,
                *_fetch_halt_on_error(1, 0),
            ).Elif(self.rd_data.valid & (~is_last_beat_c | geo_fresh),
                wr_port.we.eq(1),
                If(wr_beat_idx == (beats_per_desc - 1),
                    inc_fifo_desc.eq(1),
                    NextValue(wr_beat_idx, 0),
                    NextValue(wr_desc_ptr, wr_desc_ptr + 1),
                ).Else(
                    NextValue(wr_beat_idx, wr_beat_idx + 1),
                ),
                If(is_last_beat_c,
                    NextValue(fetching_reg, 0),
                    NextValue(fptr_reg,     fptr_after_fetch_r),
                    If((~geo_order_ok_r) | geo_pend_ovf_r | (~geo_fetch_ok_r),
                        *_fetch_halt_on_error(0, 1),
                    ).Elif(
                        (self.wptr != fptr_after_fetch_r) &
                        (burst_budget > cur_chunk_descs) &
                        (~fetch_is_bg | (self.engine_rd_idle & ~ring_fsm.ongoing("DISPATCH") & ~self.dma_draining)),
                        # Ring wrap-around continuation: immediately prefetch wrapped head from `ring_base + 0`!
                        NextValue(burst_budget, burst_budget - cur_chunk_descs),
                        NextState("FETCH_PREP"),
                    ).Else(
                        NextValue(burst_budget, 0),
                        NextState("FETCH_IDLE"),
                    ),
                ).Else(
                    NextValue(fetch_beat_cnt, fetch_beat_cnt + 1),
                ),
            ),
        )

        # ------------------------------------------------------------------------------------------
        # 2B. Streaming Dispatch, Retirement & Write-Drain Barrier FSM (`ring_fsm`)
        # ------------------------------------------------------------------------------------------
        def _retire_and_advance(allow_back_to_back_staged: bool):
            """Retire `rptr_reg -> rptr_plus1_reg`, emit fence if `act_irq_fence`, and pick next state."""
            post_check_branches = []
            if allow_back_to_back_staged:
                post_check_branches.append(
                    If(staged_valid,
                        # Back-to-back fast path: 2-cycle inter-tile gap (`WAIT_TILE -> DISPATCH`).
                        latch_active.eq(1),
                        consume_staged.eq(1),
                        NextState("DISPATCH"),
                    ).Elif((desc_level != 0) | fetch_busy,
                        NextState("WAIT_STAGED"),
                    ).Elif(self.wptr != fptr_reg,
                        If(geo_base_bad_r,
                            *_halt_on_error(True, 1, 0),
                        ).Else(
                            fg_fetch_req.eq(1),
                            NextState("WAIT_STAGED"),
                        ),
                    ).Elif(self.wr_done,
                        finish_pulse.eq(1),
                        NextValue(busy_reg, 0),
                        NextState("IDLE"),
                    ).Else(
                        NextState("WAIT_STREAM_DRAIN"),
                    )
                )
            else:
                post_check_branches.append(
                    If(staged_valid | (desc_level != 0) | fetch_busy,
                        NextState("WAIT_STAGED"),
                    ).Elif(self.wptr != fptr_reg,
                        If(geo_base_bad_r,
                            *_halt_on_error(True, 1, 0),
                        ).Else(
                            fg_fetch_req.eq(1),
                            NextState("WAIT_STAGED"),
                        ),
                    ).Elif(self.wr_done,
                        finish_pulse.eq(1),
                        NextValue(busy_reg, 0),
                        NextState("IDLE"),
                    ).Else(
                        NextState("WAIT_STREAM_DRAIN"),
                    )
                )

            return [
                NextValue(rptr_reg,       rptr_plus1_reg),
                NextValue(rptr_plus1_reg, (rptr_plus1_reg + 1)[:32]),
                If(act_irq_fence,
                    NextValue(completed_seq_reg, completed_seq_reg + 1),
                    self.fence_done_pulse.eq(1),
                ),
                If((~geo_order_ok_r) | (~geo_rem_ok_r) | (~geo_unf_ok_r),
                    *_halt_on_error(True, 0, 1),
                ).Else(
                    *post_check_branches,
                ),
            ]

        ring_fsm.act("IDLE",
            NextValue(perf_active_reg, 0),
            If(~err_reg & (self.wptr != rptr_reg) & ~clr_all & ~self.engine_busy & ~self.dma_draining & ~fetch_busy,
                reset_fifo.eq(1),
                NextValue(wr_desc_ptr,     0),
                NextValue(wr_beat_idx,     0),
                NextValue(rd_desc_ptr,     0),
                NextValue(fptr_reg,        rptr_reg),
                NextValue(batch_cyc_reg,   0),
                NextValue(batch_stall_reg, 0),
                If((~order_valid) | ring_overflow_c,
                    halt_err_pulse.eq(1),
                    halt_cfg_err.eq(1),
                    NextValue(busy_reg, 0),
                ).Elif(base_misaligned,
                    halt_err_pulse.eq(1),
                    halt_dma_err.eq(1),
                    NextValue(busy_reg, 0),
                ).Else(
                    NextValue(busy_reg, 1),
                    fg_fetch_req.eq(1),
                    NextState("WAIT_STAGED"),
                ),
            ),
        )

        ring_fsm.act("WAIT_STAGED",
            If(err_reg,
                finish_pulse.eq(1),
                NextValue(busy_reg, 0),
                NextState("IDLE"),
            ).Elif(self.dma_err_in,
                *_halt_on_error(False, 1, 0),
            ).Elif(staged_valid & ~self.engine_busy & ~fetch_busy,
                latch_active.eq(1),
                consume_staged.eq(1),
                NextState("DISPATCH"),
            ).Elif(~staged_valid & (desc_level == 0) & ~fetch_busy & ~self.engine_busy & ~self.dma_draining,
                If(self.wptr != fptr_reg,
                    fg_fetch_req.eq(1),
                ).Elif(self.wr_done,
                    finish_pulse.eq(1),
                    NextValue(busy_reg, 0),
                    NextState("IDLE"),
                ).Else(
                    NextState("WAIT_STREAM_DRAIN"),
                ),
            ),
        )

        ring_fsm.act("DISPATCH",
            If(err_reg,
                finish_pulse.eq(1),
                NextValue(busy_reg, 0),
                NextState("IDLE"),
            ).Elif(self.dma_err_in,
                *_halt_on_error(False, 1, 0),
            ).Elif(~fetch_busy & ~fetching_reg,
                NextValue(perf_active_reg, 1),
                If(act_opcode == int(DescOpcode.TILE),
                    self.tile_start.eq(1),
                    NextState("WAIT_TILE"),
                ).Elif(act_opcode == int(DescOpcode.OP_SET_BASE),
                    If(act_op_space == int(AddrSpaceID.ONCHIP),
                        *_halt_on_error(False, 0, 1),
                    ).Elif(~self.wr_done,
                        NextState("WAIT_SET_BASE_DRAIN"),
                    ).Elif(geo_fresh,
                        self.op_set_base_we.eq(1),
                        *_retire_and_advance(allow_back_to_back_staged=False),
                    ),
                ).Elif(act_opcode == int(DescOpcode.OP_NOP_FENCE),
                    If(~self.wr_done,
                        NextState("WAIT_FENCE_DRAIN"),
                    ).Elif(geo_fresh,
                        *_retire_and_advance(allow_back_to_back_staged=True),
                    ),
                ).Else(
                    *_halt_on_error(False, 0, 1),
                ),
            ),
        )

        ring_fsm.act("WAIT_TILE",
            NextValue(perf_active_reg, 1),
            If(err_reg,
                finish_pulse.eq(1),
                NextValue(busy_reg, 0),
                NextState("IDLE"),
            ).Elif(~self.engine_busy,
                If(self.engine_dma_err | self.engine_cfg_err | self.dma_err_in,
                    *_halt_on_error(False, self.engine_dma_err | self.dma_err_in, self.engine_cfg_err),
                ).Elif(act_irq_fence & ~self.wr_done,
                    NextState("WAIT_FENCE_DRAIN"),
                ).Elif(geo_fresh,
                    *_retire_and_advance(allow_back_to_back_staged=True),
                ),
            ),
        )

        ring_fsm.act("WAIT_FENCE_DRAIN",
            NextValue(perf_active_reg, 1),
            If(err_reg,
                finish_pulse.eq(1),
                NextValue(busy_reg, 0),
                NextState("IDLE"),
            ).Elif(self.dma_err_in | self.engine_dma_err,
                *_halt_on_error(False, 1, 0),
            ).Elif(self.wr_done & geo_fresh,
                *_retire_and_advance(allow_back_to_back_staged=True),
            ),
        )

        ring_fsm.act("WAIT_SET_BASE_DRAIN",
            NextValue(perf_active_reg, 1),
            If(err_reg,
                finish_pulse.eq(1),
                NextValue(busy_reg, 0),
                NextState("IDLE"),
            ).Elif(self.dma_err_in | self.engine_dma_err,
                *_halt_on_error(False, 1, 0),
            ).Elif(self.wr_done & geo_fresh,
                self.op_set_base_we.eq(1),
                *_retire_and_advance(allow_back_to_back_staged=False),
            ),
        )

        ring_fsm.act("WAIT_STREAM_DRAIN",
            NextValue(perf_active_reg, 1),
            If(err_reg,
                finish_pulse.eq(1),
                NextValue(busy_reg, 0),
                NextState("IDLE"),
            ).Elif(self.dma_err_in | self.engine_dma_err,
                *_halt_on_error(False, 1, 0),
            ).Elif((self.wptr != fptr_reg) | fetch_busy | staged_valid | (desc_level != 0),
                # Software pushed new descriptors while draining stream-end writes -> resume!
                If(~geo_fresh,
                    # Wait 1 cycle for registered geometry snapshot to settle.
                ).Elif((~geo_order_ok_r) | geo_pend_ovf_r | (~geo_unf_ok_r),
                    *_halt_on_error(False, 0, 1),
                ).Elif(geo_base_bad_r,
                    *_halt_on_error(False, 1, 0),
                ).Else(
                    NextState("WAIT_STAGED"),
                ),
            ).Elif(self.wr_done & ~fetch_busy,
                finish_pulse.eq(1),
                NextValue(busy_reg, 0),
                NextState("IDLE"),
            ),
        )

        # Cumulative Active Stream Cycle & Stall Telemetry.
        fetch_stall        = Signal()
        ring_waiting_fetch = Signal()
        ring_waiting_wr    = Signal()
        any_stall          = Signal()
        self.comb += [
            fetch_stall.eq(
                (fetch_fsm.ongoing("FETCH_ISSUE") & ~self.rd_cmd.ready) |
                (fetch_fsm.ongoing("FETCH_WAIT") & ~self.rd_data.valid)
            ),
            # Background refill overlapped with tile compute (`WAIT_TILE`) must not falsely
            # inflate fetch/engine stall counts; only attribute fetch stall when `ring_fsm`
            # is actually waiting on descriptors (`WAIT_STAGED` or `DISPATCH`).
            ring_waiting_fetch.eq(
                fetching_reg & (
                    ring_fsm.ongoing("WAIT_STAGED") |
                    ring_fsm.ongoing("DISPATCH")
                )
            ),
            ring_waiting_wr.eq(
                (
                    ring_fsm.ongoing("WAIT_FENCE_DRAIN") |
                    ring_fsm.ongoing("WAIT_SET_BASE_DRAIN") |
                    ring_fsm.ongoing("WAIT_STREAM_DRAIN")
                ) & ~self.wr_done
            ),
            any_stall.eq(
                Mux(
                    ring_waiting_fetch,
                    fetch_stall,
                    (self.engine_busy & self.engine_stall) | ring_waiting_wr,
                )
            ),
            # Exact combinational increment pulses matching `batch_cyc_reg`/`batch_stall_reg`
            # (exposed to the TileEngine monotonic lifetime telemetry counters).
            self.perf_cycle_inc.eq(~clr_all & ~err_reg & busy_reg & perf_active_reg & ~finish_pulse),
            self.perf_stall_inc.eq(self.perf_cycle_inc & any_stall),
        ]

        self.sync += [
            If(clr_all,
                busy_reg.eq(0),
                fetching_reg.eq(0),
                perf_active_reg.eq(0),
                err_reg.eq(0),
                err_dma_reg.eq(0),
                err_cfg_reg.eq(0),
                rptr_reg.eq(0),
                rptr_plus1_reg.eq(1),
                fptr_reg.eq(0),
                completed_seq_reg.eq(0),
                err_idx_reg.eq(0),
                batch_cyc_reg.eq(0),
                batch_stall_reg.eq(0),
            ).Else(
                If(any_err_halt & ~err_reg,
                    err_reg.eq(1),
                    err_dma_reg.eq(any_err_dma),
                    err_cfg_reg.eq(any_err_cfg),
                    busy_reg.eq(0),
                    fetching_reg.eq(0),
                    err_idx_reg.eq(
                        Mux(halt_use_next_rptr & ~fetch_halt_err, rptr_plus1_reg, rptr_reg)
                    ),
                ),
                If(~err_reg & busy_reg & perf_active_reg & ~finish_pulse,
                    batch_cyc_reg.eq(batch_cyc_reg + 1),
                    If(any_stall,
                        batch_stall_reg.eq(batch_stall_reg + 1),
                    ),
                ),
            ),
        ]
