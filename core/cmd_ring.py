#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Vendor-agnostic 64-byte Hardware Tile Descriptor Ring (`CommandRing`) for `TileEngine` (Phase P0-3)."""

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream

from litexnn.core.subengine import DMA_CMD_LAYOUT, drive_dma_cmd_1d


# Constants ----------------------------------------------------------------------------------------

HW_DESC_BYTES = 64
HW_DESC_WORDS = 16


# Hardware Tile Descriptor Ring --------------------------------------------------------------------

class CommandRing(LiteXModule):
    """Burst-prefetching synchronous Block-RAM descriptor queue & back-to-back tile dispatcher.

    Eliminates per-tile soft-core MMIO CSR writes and status polling (`MMIO%`) while keeping all
    graph control flow, dynamic job scheduling, and cache coherency boundaries in C software:
      1. Burst-fetches contiguous chunks of up to `ring_depth` 64-byte (`16 x uint32`) descriptors
         over `TileEngine`'s full-width `TensorDMA` read channel (`128-bit LiteDRAMNativePort`)
         into a vendor-agnostic Simple Dual-Port synchronous Block RAM (`Memory(..., async_read=False)`).
      2. While `TileEngine` computes Tile `i`, pre-stages Descriptor `i + 1` from synchronous Block
         RAM into `staged_words[0..14]` in the background (`4` clock cycles on `128-bit` bus).
      3. On the exact clock cycle `TileEngine` finishes Tile `i`, latches `staged_words` into
         `active_words[0..14]` and pulses `tile_start` on the next cycle (`2` cycles inter-tile gap).
      4. Automatically chunks batches with `cmd_count > ring_depth` in hardware without CPU help,
         halts immediately on `dma_err` or `cfg_err` while latching the 0-based faulting descriptor
         index (`err_idx`), and accumulates `batch_cycles` and `batch_stall_cycles` across the batch.
    """

    def __init__(self, dma_bus_width: int = 128, ring_depth: int = 32):
        if dma_bus_width not in (32, 64, 128, 256):
            raise ValueError(f"dma_bus_width ({dma_bus_width}) must be 32, 64, 128, or 256.")
        if ring_depth < 2 or (ring_depth & (ring_depth - 1)) != 0 or ring_depth > 128:
            raise ValueError(f"ring_depth ({ring_depth}) must be a power of two in [2..128].")

        dma_bytes      = dma_bus_width // 8
        beats_per_desc = HW_DESC_BYTES // dma_bytes
        u32_per_beat   = dma_bus_width // 32
        total_words    = ring_depth * beats_per_desc

        self.dma_bus_width  = dma_bus_width
        self.ring_depth     = ring_depth
        self.beats_per_desc = beats_per_desc

        # Control & Batch Parameter Inputs (from `TileEngine` CSRs).
        self.soft_reset = Signal()
        self.cmd_start  = Signal()
        self.cmd_abort  = Signal()
        self.cmd_base   = Signal(32)
        self.cmd_count  = Signal(32)

        # `TileEngine` Handshake Inputs.
        self.engine_busy    = Signal()
        self.engine_dma_err = Signal()
        self.engine_cfg_err = Signal()
        self.engine_stall   = Signal()
        self.dma_err_in     = Signal()

        # Descriptor Burst-Fetch Read Stream (active strictly when `self.fetching == 1` and `~engine_busy`).
        self.fetching = Signal()
        self.rd_cmd   = stream.Endpoint(DMA_CMD_LAYOUT, name="cmdq_rd_cmd")
        self.rd_data  = stream.Endpoint([("data", dma_bus_width)], name="cmdq_rd_data")

        # Active Tile Configuration & Launch Outputs to `TileEngine`.
        self.active       = Signal()
        self.tile_start   = Signal()
        self.active_words = [
            Signal(32, name=f"cmdq_act_w{i}", reset_less=True) for i in range(15)
        ]

        # Status & Batch Telemetry Outputs.
        self.busy               = Signal()
        self.done               = Signal()
        self.err                = Signal()
        self.err_dma            = Signal()
        self.err_cfg            = Signal()
        self.completed_count    = Signal(32)
        self.err_idx            = Signal(32)
        self.batch_cycles       = Signal(32)
        self.batch_stall_cycles = Signal(32)

        # # #

        ptr_bits   = max(1, bits_for(ring_depth - 1))
        lvl_bits   = max(1, bits_for(ring_depth))
        beat_bits  = max(1, bits_for(beats_per_desc - 1))
        chunk_bits = max(1, bits_for(total_words))

        # Vendor-agnostic Simple Dual-Port synchronous Block RAM (`async_read=False`, no read reset).
        desc_mem = Memory(dma_bus_width, total_words)
        wr_port  = desc_mem.get_port(write_capable=True)
        rd_port  = desc_mem.get_port(async_read=False)
        self.specials += desc_mem, wr_port, rd_port

        clr_all = Signal()
        self.comb += clr_all.eq(self.soft_reset | self.cmd_abort)

        # FIFO Pointers & Descriptor Occupancy (`desc_level` counts whole 64B descriptors in RAM).
        wr_desc_ptr    = Signal(ptr_bits)
        wr_beat_idx    = Signal(beat_bits)
        rd_desc_ptr    = Signal(ptr_bits)
        rd_beat_idx    = Signal(beat_bits)
        cap_beat_idx   = Signal(beat_bits)
        desc_level     = Signal(lvl_bits)
        inc_fifo_desc  = Signal()
        pop_fifo_desc  = Signal()
        reset_fifo     = Signal()
        consume_staged = Signal()
        set_staged     = Signal()

        staged_valid = Signal()
        staged_words = [Signal(32, name=f"cmdq_stg_w{i}", reset_less=True) for i in range(15)]

        self.comb += [
            wr_port.adr.eq(Cat(wr_beat_idx, wr_desc_ptr)),
            wr_port.dat_w.eq(self.rd_data.data),
            rd_port.adr.eq(Cat(rd_beat_idx, rd_desc_ptr)),
        ]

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

        cap_cases = {}
        for b in range(beats_per_desc):
            stmts = []
            for u in range(u32_per_beat):
                w_idx = b * u32_per_beat + u
                if w_idx < 15:
                    stmts.append(NextValue(staged_words[w_idx], rd_port.dat_r[u * 32 : (u + 1) * 32]))
            cap_cases[b] = stmts

        stg_fsm.act("STG_IDLE",
            NextValue(rd_beat_idx, 0),
            If(busy_reg & ~err_reg & ~staged_valid & (desc_level != 0),
                # `rd_port.adr` is `Cat(0, rd_desc_ptr)` on this cycle (`desc_level >= 1` guarantees
                # all beats of `rd_desc_ptr` are already written in `desc_mem`), so `rd_port.dat_r`
                # latches Beat 0 on the rising edge transitioning into `STG_READ`.
                NextValue(cap_beat_idx, 0),
                NextValue(rd_beat_idx, 1 if beats_per_desc > 1 else 0),
                NextState("STG_READ"),
            ),
        )

        stg_fsm.act("STG_READ",
            Case(cap_beat_idx, cap_cases),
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

        # ------------------------------------------------------------------------------------------
        # 2. Burst Prefetch & Auto-Dispatch Ring FSM (`ring_fsm`)
        # ------------------------------------------------------------------------------------------
        done_reg        = Signal()
        err_dma_reg     = Signal()
        err_cfg_reg     = Signal()
        fetching_reg    = Signal()
        perf_active_reg = Signal()
        completed_reg   = Signal(32)
        err_idx_reg     = Signal(32)
        batch_cyc_reg   = Signal(32)
        batch_stall_reg = Signal(32)

        fetch_addr      = Signal(32, reset_less=True)
        rem_fetch       = Signal(32, reset_less=True)
        rem_exec        = Signal(32, reset_less=True)
        cur_idx         = Signal(32, reset_less=True)
        cur_chunk_descs = Signal(lvl_bits, reset_less=True)
        cur_chunk_beats = Signal(chunk_bits, reset_less=True)
        cur_chunk_bytes = Signal(16, reset_less=True)
        fetch_beat_cnt  = Signal(chunk_bits, reset_less=True)

        latch_active    = Signal()
        finish_pulse    = Signal()
        base_misaligned = Signal()
        chunk_descs_c   = Signal(lvl_bits)

        align_bits = max(1, bits_for(dma_bytes - 1))
        self.comb += [
            base_misaligned.eq(self.cmd_base[0:align_bits] != 0),
            chunk_descs_c.eq(
                Mux(
                    rem_fetch > ring_depth,
                    Constant(ring_depth, lvl_bits),
                    rem_fetch[0:lvl_bits],
                )
            ),
            self.fetching.eq(fetching_reg),
            self.active.eq(busy_reg),
            self.busy.eq(busy_reg),
            self.done.eq(done_reg),
            self.err.eq(err_reg),
            self.err_dma.eq(err_dma_reg),
            self.err_cfg.eq(err_cfg_reg),
            self.completed_count.eq(completed_reg),
            self.err_idx.eq(err_idx_reg),
            self.batch_cycles.eq(batch_cyc_reg),
            self.batch_stall_cycles.eq(batch_stall_reg),
        ]

        self.sync += If(latch_active,
            *[self.active_words[i].eq(staged_words[i]) for i in range(15)],
        )

        self.ring_fsm = ring_fsm = ResetInserter()(FSM(reset_state="IDLE"))
        self.comb += ring_fsm.reset.eq(clr_all)

        ring_fsm.act("IDLE",
            NextValue(fetching_reg,    0),
            NextValue(perf_active_reg, 0),
            If(self.cmd_start & ~self.engine_busy,
                reset_fifo.eq(1),
                NextValue(wr_desc_ptr,     0),
                NextValue(wr_beat_idx,     0),
                NextValue(rd_desc_ptr,     0),
                NextValue(completed_reg,   0),
                NextValue(err_idx_reg,     0),
                NextValue(batch_cyc_reg,   0),
                NextValue(batch_stall_reg, 0),
                If(self.cmd_count == 0,
                    NextValue(busy_reg,    0),
                    NextValue(done_reg,    1),
                    NextValue(err_reg,     1),
                    NextValue(err_dma_reg, 0),
                    NextValue(err_cfg_reg, 1),
                ).Elif(base_misaligned,
                    NextValue(busy_reg,    0),
                    NextValue(done_reg,    1),
                    NextValue(err_reg,     1),
                    NextValue(err_dma_reg, 1),
                    NextValue(err_cfg_reg, 0),
                ).Else(
                    NextValue(busy_reg,    1),
                    NextValue(done_reg,    0),
                    NextValue(err_reg,     0),
                    NextValue(err_dma_reg, 0),
                    NextValue(err_cfg_reg, 0),
                    NextValue(fetch_addr,  self.cmd_base),
                    NextValue(rem_fetch,   self.cmd_count),
                    NextValue(rem_exec,    self.cmd_count),
                    NextValue(cur_idx,     0),
                    NextState("PREP_FETCH"),
                ),
            ),
        )

        ring_fsm.act("PREP_FETCH",
            NextValue(cur_chunk_descs, chunk_descs_c),
            NextValue(cur_chunk_beats, chunk_descs_c * beats_per_desc),
            NextValue(cur_chunk_bytes, chunk_descs_c * HW_DESC_BYTES),
            NextValue(wr_beat_idx,     0),
            NextValue(fetch_beat_cnt,  0),
            NextValue(fetching_reg,    1),
            NextState("ISSUE_FETCH"),
        )

        ring_fsm.act("ISSUE_FETCH",
            *drive_dma_cmd_1d(self.rd_cmd, fetch_addr, cur_chunk_bytes),
            If(self.dma_err_in,
                finish_pulse.eq(1),
                NextValue(fetching_reg, 0),
                NextValue(busy_reg,     0),
                NextValue(done_reg,     1),
                NextValue(err_reg,      1),
                NextValue(err_dma_reg,  1),
                NextValue(err_idx_reg,  cur_idx),
                NextState("IDLE"),
            ).Elif(self.rd_cmd.ready,
                NextState("WAIT_FETCH"),
            ),
        )

        ring_fsm.act("WAIT_FETCH",
            self.rd_data.ready.eq(1),
            If(self.dma_err_in,
                finish_pulse.eq(1),
                NextValue(fetching_reg, 0),
                NextValue(busy_reg,     0),
                NextValue(done_reg,     1),
                NextValue(err_reg,      1),
                NextValue(err_dma_reg,  1),
                NextValue(err_idx_reg,  cur_idx),
                NextState("IDLE"),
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
                    NextValue(fetch_addr,   fetch_addr + cur_chunk_bytes),
                    NextValue(rem_fetch,    rem_fetch - cur_chunk_descs),
                    NextState("WAIT_STAGED"),
                ).Else(
                    NextValue(fetch_beat_cnt, fetch_beat_cnt + 1),
                ),
            ),
        )

        ring_fsm.act("WAIT_STAGED",
            If(staged_valid & ~self.engine_busy,
                latch_active.eq(1),
                consume_staged.eq(1),
                NextState("FIRE_TILE"),
            ),
        )

        ring_fsm.act("FIRE_TILE",
            self.tile_start.eq(1),
            NextState("WAIT_TILE"),
        )

        ring_fsm.act("WAIT_TILE",
            NextValue(perf_active_reg, 1),
            If(~self.engine_busy,
                If(self.engine_dma_err | self.engine_cfg_err,
                    finish_pulse.eq(1),
                    NextValue(busy_reg,    0),
                    NextValue(done_reg,    1),
                    NextValue(err_reg,     1),
                    NextValue(err_dma_reg, self.engine_dma_err),
                    NextValue(err_cfg_reg, self.engine_cfg_err),
                    NextValue(err_idx_reg, cur_idx),
                    NextState("IDLE"),
                ).Else(
                    NextValue(completed_reg, completed_reg + 1),
                    NextValue(cur_idx,       cur_idx + 1),
                    NextValue(rem_exec,      rem_exec - 1),
                    If(rem_exec == 1,
                        finish_pulse.eq(1),
                        NextValue(busy_reg, 0),
                        NextValue(done_reg, 1),
                        NextState("IDLE"),
                    ).Elif(staged_valid,
                        # Back-to-back fast path: 2-cycle inter-tile gap (`WAIT_TILE -> FIRE_TILE`).
                        latch_active.eq(1),
                        consume_staged.eq(1),
                        NextState("FIRE_TILE"),
                    ).Elif(desc_level != 0,
                        NextState("WAIT_STAGED"),
                    ).Else(
                        NextState("PREP_FETCH"),
                    ),
                ),
            ),
        )

        # Cumulative Batch Cycle & Stall Telemetry.
        fetch_stall = Signal()
        any_stall   = Signal()
        self.comb += [
            fetch_stall.eq(
                (ring_fsm.ongoing("ISSUE_FETCH") & ~self.rd_cmd.ready) |
                (ring_fsm.ongoing("WAIT_FETCH") & ~self.rd_data.valid)
            ),
            any_stall.eq(Mux(fetching_reg, fetch_stall, self.engine_busy & self.engine_stall)),
        ]

        self.sync += [
            If(clr_all,
                busy_reg.eq(0),
                fetching_reg.eq(0),
                perf_active_reg.eq(0),
                done_reg.eq(0),
                err_reg.eq(0),
                err_dma_reg.eq(0),
                err_cfg_reg.eq(0),
                completed_reg.eq(0),
                err_idx_reg.eq(0),
                batch_cyc_reg.eq(0),
                batch_stall_reg.eq(0),
            ).Elif(busy_reg & perf_active_reg & ~finish_pulse,
                batch_cyc_reg.eq(batch_cyc_reg + 1),
                If(any_stall,
                    batch_stall_reg.eq(batch_stall_reg + 1),
                ),
            ),
        ]
