#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Streaming 64-Byte Circular Hardware Descriptor Ring (`CommandRing v2`) for `TileEngine` (v4 Phase 1B)."""

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream

from litexnn.common import (
    AddrSpaceID,
    CMDQ_DEFAULT_RING_ORDER,
    CMDQ_MAX_RING_ORDER,
    CMDQ_MIN_RING_ORDER,
    DescOpcode,
    PHYS_ADDR_BITS,
)
from litexnn.core.buffers import apply_small_sync_ram_style
from litexnn.core.subengine import DMA_CMD_LAYOUT, drive_dma_cmd_1d, make_dma_cmd_layout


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
        self.engine_dma_err = Signal()
        self.engine_cfg_err = Signal()
        self.engine_stall   = Signal()
        self.dma_err_in     = Signal()

        # Descriptor Burst-Fetch Read Stream (active strictly when `self.fetching == 1` and `~engine_busy`).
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
        stg_cap_en     = Signal()
        desc_level     = Signal(lvl_bits)
        inc_fifo_desc  = Signal()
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
        prep_unfetched  = Signal(32, reset_less=True)
        prep_to_wrap    = Signal(17, reset_less=True)
        prep_sum_ext    = Signal(addr_bits + 1, reset_less=True)
        prep_cfg_bad    = Signal(reset_less=True)
        prep_dma_bad    = Signal(reset_less=True)
        fetch_addr      = Signal(addr_bits, reset_less=True)
        fetch_addr_ovf  = Signal(reset_less=True)
        cur_chunk_descs = Signal(lvl_bits, reset_less=True)
        cur_chunk_beats = Signal(chunk_bits, reset_less=True)
        cur_chunk_bytes = Signal(16, reset_less=True)
        fetch_beat_cnt  = Signal(chunk_bits, reset_less=True)

        latch_active    = Signal()
        finish_pulse    = Signal()
        order_valid     = Signal()
        ring_size       = Signal(17)
        ring_mask       = Signal(16)
        pending_descs   = Signal(32)
        unfetched_descs = Signal(32)
        ring_overflow   = Signal()
        base_misaligned = Signal()
        has_pending     = Signal()

        slot_idx        = Signal(16)
        to_wrap         = Signal(17)
        slot_byte_off   = Signal(22)
        fetch_sum_ext   = Signal(addr_bits + 1)
        budget_cap_c    = Signal(lvl_bits)
        chunk_descs_c   = Signal(lvl_bits)

        order_cases = {
            o: ring_size.eq(1 << o)
            for o in range(CMDQ_MIN_RING_ORDER, CMDQ_MAX_RING_ORDER + 1)
        }
        order_cases["default"] = ring_size.eq(1 << CMDQ_DEFAULT_RING_ORDER)

        pad_off_bits = max(0, (addr_bits + 1) - 22)
        off_ext_expr = (
            Cat(slot_byte_off, Constant(0, pad_off_bits))
            if pad_off_bits > 0 else
            slot_byte_off[:addr_bits + 1]
        )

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
            pending_descs.eq((self.wptr - rptr_reg)[:32]),
            unfetched_descs.eq((self.wptr - fptr_reg)[:32]),
            ring_overflow.eq(pending_descs > ring_size),
            base_misaligned.eq((self.ring_base[0:6] != 0) | self.ring_base_ovf),
            has_pending.eq((self.wptr != rptr_reg) & ~err_reg),

            slot_idx.eq(fptr_reg[:16] & ring_mask),
            to_wrap.eq(ring_size - slot_idx),
            slot_byte_off.eq(Cat(Constant(0, 6), slot_idx)),
            fetch_sum_ext.eq(Cat(self.ring_base, Constant(0, 1)) + off_ext_expr),
            budget_cap_c.eq(
                Mux(
                    prep_unfetched > burst_budget,
                    burst_budget,
                    prep_unfetched[0:lvl_bits],
                )
            ),
            chunk_descs_c.eq(
                Mux(
                    prep_to_wrap < budget_cap_c,
                    prep_to_wrap[0:lvl_bits],
                    budget_cap_c,
                )
            ),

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

        self.sync += If(latch_active,
            *[self.active_words[i].eq(staged_words[i]) for i in range(HW_DESC_WORDS)],
        )

        self.ring_fsm = ring_fsm = ResetInserter()(FSM(reset_state="IDLE"))
        self.comb += ring_fsm.reset.eq(clr_all)

        next_rptr_c        = Signal(32)
        rem_after_c        = Signal(32)
        unfetched_ok_c     = Signal()
        halt_err_pulse     = Signal()
        halt_use_next_rptr = Signal()
        halt_dma_err       = Signal()
        halt_cfg_err       = Signal()
        self.comb += [
            next_rptr_c.eq(rptr_plus1_reg),
            rem_after_c.eq((self.wptr - rptr_plus1_reg)[:32]),
            unfetched_ok_c.eq(((self.wptr - fptr_reg)[:32]) <= ring_size),
        ]

        def _halt_on_error(use_next_rptr: bool, is_dma_err, is_cfg_err):
            return [
                finish_pulse.eq(1),
                halt_err_pulse.eq(1),
                *([halt_use_next_rptr.eq(1)] if use_next_rptr else []),
                halt_dma_err.eq(is_dma_err),
                halt_cfg_err.eq(is_cfg_err),
                NextValue(fetching_reg, 0),
                NextValue(busy_reg,     0),
                NextState("IDLE"),
            ]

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
                    ).Elif(desc_level != 0,
                        NextState("WAIT_STAGED"),
                    ).Elif(self.wptr != fptr_reg,
                        If(base_misaligned,
                            *_halt_on_error(True, 1, 0),
                        ).Else(
                            NextValue(burst_budget, ring_depth),
                            NextState("PREP_FETCH"),
                        ),
                    ).Else(
                        finish_pulse.eq(1),
                        NextValue(busy_reg, 0),
                        NextState("IDLE"),
                    )
                )
            else:
                post_check_branches.append(
                    If(staged_valid | (desc_level != 0),
                        NextState("WAIT_STAGED"),
                    ).Elif(self.wptr != fptr_reg,
                        If(base_misaligned,
                            *_halt_on_error(True, 1, 0),
                        ).Else(
                            NextValue(burst_budget, ring_depth),
                            NextState("PREP_FETCH"),
                        ),
                    ).Else(
                        finish_pulse.eq(1),
                        NextValue(busy_reg, 0),
                        NextState("IDLE"),
                    )
                )

            return [
                NextValue(rptr_reg,       rptr_plus1_reg),
                NextValue(rptr_plus1_reg, (rptr_plus1_reg + 1)[:32]),
                If(act_irq_fence,
                    NextValue(completed_seq_reg, completed_seq_reg + 1),
                    self.fence_done_pulse.eq(1),
                ),
                If((~order_valid) | (rem_after_c > ring_size) | (~unfetched_ok_c),
                    *_halt_on_error(True, 0, 1),
                ).Else(
                    *post_check_branches,
                ),
            ]

        ring_fsm.act("IDLE",
            NextValue(fetching_reg,    0),
            NextValue(perf_active_reg, 0),
            If(~err_reg & (self.wptr != rptr_reg) & ~clr_all & ~self.engine_busy & ~self.dma_draining,
                reset_fifo.eq(1),
                NextValue(wr_desc_ptr,     0),
                NextValue(wr_beat_idx,     0),
                NextValue(rd_desc_ptr,     0),
                NextValue(fptr_reg,        rptr_reg),
                NextValue(batch_cyc_reg,   0),
                NextValue(batch_stall_reg, 0),
                If((~order_valid) | ring_overflow,
                    halt_err_pulse.eq(1),
                    halt_cfg_err.eq(1),
                    NextValue(busy_reg, 0),
                ).Elif(base_misaligned,
                    halt_err_pulse.eq(1),
                    halt_dma_err.eq(1),
                    NextValue(busy_reg, 0),
                ).Else(
                    NextValue(busy_reg,     1),
                    NextValue(burst_budget, ring_depth),
                    NextState("PREP_FETCH"),
                ),
            ),
        )

        ring_fsm.act("PREP_FETCH",
            NextValue(prep_unfetched, unfetched_descs),
            NextValue(prep_to_wrap,   to_wrap),
            NextValue(prep_sum_ext,   fetch_sum_ext),
            NextValue(prep_cfg_bad,   (~order_valid) | ring_overflow | (~unfetched_ok_c)),
            NextValue(prep_dma_bad,   base_misaligned | fetch_sum_ext[addr_bits]),
            NextState("PREP_CHUNK"),
        )

        ring_fsm.act("PREP_CHUNK",
            If(prep_cfg_bad | (~order_valid) | ring_overflow | (~unfetched_ok_c),
                *_halt_on_error(False, 0, 1),
            ).Elif(prep_dma_bad | base_misaligned,
                *_halt_on_error(False, 1, 0),
            ).Elif(chunk_descs_c == 0,
                NextState("WAIT_STAGED"),
            ).Else(
                NextValue(fetch_addr,      prep_sum_ext[:addr_bits]),
                NextValue(fetch_addr_ovf,  prep_sum_ext[addr_bits]),
                NextValue(cur_chunk_descs, chunk_descs_c),
                NextValue(cur_chunk_beats, chunk_descs_c * beats_per_desc),
                NextValue(cur_chunk_bytes, chunk_descs_c * HW_DESC_BYTES),
                NextValue(wr_beat_idx,     0),
                NextValue(fetch_beat_cnt,  0),
                NextValue(fetching_reg,    1),
                NextState("ISSUE_FETCH"),
            ),
        )

        ring_fsm.act("ISSUE_FETCH",
            *drive_dma_cmd_1d(self.rd_cmd, fetch_addr, cur_chunk_bytes),
            If(self.dma_err_in | fetch_addr_ovf,
                *_halt_on_error(False, 1, 0),
            ).Elif(self.rd_cmd.ready,
                NextState("WAIT_FETCH"),
            ),
        )

        fptr_after_fetch   = Signal(32)
        unfetched_after_ok = Signal()
        self.comb += [
            fptr_after_fetch.eq((fptr_reg + cur_chunk_descs)[:32]),
            unfetched_after_ok.eq(((self.wptr - fptr_after_fetch)[:32]) <= ring_size),
        ]

        ring_fsm.act("WAIT_FETCH",
            self.rd_data.ready.eq(1),
            If(self.dma_err_in,
                *_halt_on_error(False, 1, 0),
            ).Elif(self.rd_data.valid,
                wr_port.we.eq(1),
                If(wr_beat_idx == (beats_per_desc - 1),
                    inc_fifo_desc.eq(1),
                    NextValue(wr_beat_idx, 0),
                    NextValue(wr_desc_ptr, wr_desc_ptr + 1),
                ).Else(
                    NextValue(wr_beat_idx, wr_beat_idx + 1),
                ),
                If(fetch_beat_cnt == (cur_chunk_beats - 1),
                    NextValue(fetching_reg, 0),
                    NextValue(fptr_reg,     fptr_after_fetch),
                    If((~order_valid) | ring_overflow | (~unfetched_after_ok),
                        *_halt_on_error(False, 0, 1),
                    ).Elif((self.wptr != fptr_after_fetch) & (burst_budget > cur_chunk_descs),
                        # Ring wrap-around continuation: immediately prefetch wrapped head from `ring_base + 0`!
                        NextValue(burst_budget, burst_budget - cur_chunk_descs),
                        NextState("PREP_FETCH"),
                    ).Else(
                        NextValue(burst_budget, 0),
                        NextState("WAIT_STAGED"),
                    ),
                ).Else(
                    NextValue(fetch_beat_cnt, fetch_beat_cnt + 1),
                ),
            ),
        )

        ring_fsm.act("WAIT_STAGED",
            If(staged_valid & ~self.engine_busy,
                latch_active.eq(1),
                consume_staged.eq(1),
                NextState("DISPATCH"),
            ),
        )

        ring_fsm.act("DISPATCH",
            NextValue(perf_active_reg, 1),
            If(act_opcode == int(DescOpcode.TILE),
                self.tile_start.eq(1),
                NextState("WAIT_TILE"),
            ).Elif(act_opcode == int(DescOpcode.OP_SET_BASE),
                If(act_op_space == int(AddrSpaceID.ONCHIP),
                    *_halt_on_error(False, 0, 1),
                ).Else(
                    self.op_set_base_we.eq(1),
                    If(act_irq_fence & ~self.wr_done,
                        NextState("WAIT_FENCE_DRAIN"),
                    ).Else(
                        *_retire_and_advance(allow_back_to_back_staged=False),
                    ),
                ),
            ).Elif(act_opcode == int(DescOpcode.OP_NOP_FENCE),
                If(act_irq_fence & ~self.wr_done,
                    NextState("WAIT_FENCE_DRAIN"),
                ).Else(
                    *_retire_and_advance(allow_back_to_back_staged=True),
                ),
            ).Else(
                *_halt_on_error(False, 0, 1),
            ),
        )

        ring_fsm.act("WAIT_TILE",
            NextValue(perf_active_reg, 1),
            If(~self.engine_busy,
                If(self.engine_dma_err | self.engine_cfg_err,
                    *_halt_on_error(False, self.engine_dma_err, self.engine_cfg_err),
                ).Elif(act_irq_fence & ~self.wr_done,
                    NextState("WAIT_FENCE_DRAIN"),
                ).Else(
                    *_retire_and_advance(allow_back_to_back_staged=True),
                ),
            ),
        )

        ring_fsm.act("WAIT_FENCE_DRAIN",
            NextValue(perf_active_reg, 1),
            If(self.dma_err_in | self.engine_dma_err,
                *_halt_on_error(False, 1, 0),
            ).Elif(self.wr_done,
                *_retire_and_advance(allow_back_to_back_staged=True),
            ),
        )

        # Cumulative Active Stream Cycle & Stall Telemetry.
        fetch_stall = Signal()
        any_stall   = Signal()
        self.comb += [
            fetch_stall.eq(
                (ring_fsm.ongoing("ISSUE_FETCH") & ~self.rd_cmd.ready) |
                (ring_fsm.ongoing("WAIT_FETCH") & ~self.rd_data.valid)
            ),
            any_stall.eq(
                Mux(
                    fetching_reg,
                    fetch_stall,
                    (self.engine_busy & self.engine_stall) |
                    (ring_fsm.ongoing("WAIT_FENCE_DRAIN") & ~self.wr_done),
                )
            ),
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
                If(halt_err_pulse,
                    err_reg.eq(1),
                    err_dma_reg.eq(halt_dma_err),
                    err_cfg_reg.eq(halt_cfg_err),
                    err_idx_reg.eq(Mux(halt_use_next_rptr, rptr_plus1_reg, rptr_reg)),
                ),
                If(busy_reg & perf_active_reg & ~finish_pulse,
                    batch_cyc_reg.eq(batch_cyc_reg + 1),
                    If(any_stall,
                        batch_stall_reg.eq(batch_stall_reg + 1),
                    ),
                ),
            ),
        ]
