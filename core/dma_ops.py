#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Tier-3 peer streaming 2D DMA operator sub-engine (`COPY_2D`, `FILL_CONST`, `RESIZE_NN`, `GATHER_ROWS`)."""

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream

from litenpu.common import DMAOpSubMode, PHYS_ADDR_BITS
from litenpu.core.buffers import apply_small_sync_ram_style
from litenpu.core.subengine import (
    DMA_CMD_LAYOUT,
    act_issue_dma_cmd,
    make_dma_cmd_layout,
    mux_dma_cmd_2to1,
)


# 2D Streaming DMA Sub-Engine ----------------------------------------------------------------------

class DMA2DOpEngine(LiteXModule):
    """Self-contained peer streaming sub-engine implementing `HWOpMode.DMA_2D_OP`.

    Instantiated inside `TileEngine` only when `HWFeature.POINTWISE` is enabled and connected
    through `DMAStreamMux`. Isolates all zero-arithmetic-sharing 2D DMA operations (`COPY_2D`,
    `FILL_CONST`, `RESIZE_NN`) from the main matrix/epilogue datapath, including a dedicated
    compact ping-pong pixel buffer (`2` banks of `max_pixel_bytes // dma_bytes` words) so
    `RESIZE_NN` never touches `GEMM`'s `act_tile_mem_p{0,1}` read/write ports.

    RTL & Vivado `xsim` Discipline:
      - Strict single-FSM ownership of every `NextValue` register (`ld_fsm` vs `cp_fsm`).
      - Zero cross-FSM `fsm.ongoing(...)` combinational dependencies: inter-FSM coordination
        uses registered flip-flops (`buf0_ready`, `buf1_ready`, `copy_rd_ready`, `ld_active_reg`),
        and `rd_data.ready` ORs disjoint `ld_rd_data_rdy | cp_rd_data_rdy` wires.
      - Strict AXI-Stream backpressure invariance on `wr_data` (`data` and `last` remain 100%
        stable while `wr_data.valid & ~wr_data.ready`).
    """
    def __init__(
        self,
        dma_bus_width:   int = 128,
        tile_m:          int = 16,
        tile_k:          int = 16,
        max_pixel_bytes: int = 1024,
        phys_addr_width: int = PHYS_ADDR_BITS,
        small_ram_style: str = "auto",
    ):
        if dma_bus_width not in (32, 64, 128, 256):
            raise ValueError(f"dma_bus_width ({dma_bus_width}) must be 32, 64, 128, or 256.")
        if tile_m <= 0 or tile_k <= 0:
            raise ValueError("tile_m and tile_k must be >= 1.")

        dma_bytes = dma_bus_width // 8
        dma_shift = log2_int(dma_bytes)
        if max_pixel_bytes is None:
            max_pixel_bytes = max(tile_m * tile_k, 1024)
        if max_pixel_bytes < dma_bytes or (max_pixel_bytes % dma_bytes) != 0:
            raise ValueError(
                f"max_pixel_bytes ({max_pixel_bytes}) must be a positive multiple of dma_bytes ({dma_bytes})."
            )

        self.dma_bus_width   = dw = dma_bus_width
        self.dma_bytes       = dma_bytes
        self.tile_m          = tile_m
        self.tile_k          = tile_k
        self.max_pixel_bytes = max_pixel_bytes

        cmd_layout = make_dma_cmd_layout(phys_addr_width)

        # External / Mux-facing DMA stream & handshake ports.
        self.rd_cmd  = stream.Endpoint(cmd_layout)
        self.rd_data = stream.Endpoint([("data", dw)])
        self.wr_cmd  = stream.Endpoint(cmd_layout)
        self.wr_data = stream.Endpoint([("data", dw)])
        self.wr_done = Signal(reset=1)
        self.dma_err = Signal()

        # Sub-engine control, validation & telemetry ports.
        self.start      = Signal()
        self.busy       = Signal()
        self.done_pulse = Signal()
        self.err_pulse  = Signal()
        self.rd_stall   = Signal()
        self.wr_stall   = Signal()
        self.cfg_ok     = Signal()

        # Configuration inputs wired from `TileEngine` CSR storage.
        self.in_base        = Signal(phys_addr_width)
        self.idx_base       = Signal(phys_addr_width)
        self.out_base       = Signal(phys_addr_width)
        self.in_onchip      = Signal()
        self.idx_onchip     = Signal()
        self.out_onchip     = Signal()
        self.in_row_stride  = Signal(32)
        self.out_row_stride = Signal(32)
        self.row_bytes      = Signal(32)
        self.spatial_cfg    = Signal(32)
        self.window_cfg     = Signal(32)
        self.vocab_rows     = Signal(32)
        self.fill_byte      = Signal(8)
        self.m_valid        = Signal(8)

        # # #

        # Dedicated Ping-Pong Synchronous Block RAM Pixel Buffer for `RESIZE_NN`.
        pix_max_words  = max_pixel_bytes // dma_bytes
        pix_addr_bits  = max(1, bits_for(max(2, pix_max_words) - 1))
        pix_half_bits  = max(3, pix_addr_bits)
        pix_mem_depth  = 2 * (1 << pix_half_bits)
        c_words_bits   = max(1, bits_for(pix_max_words))

        pix_mem     = apply_small_sync_ram_style(
            Memory(dw, pix_mem_depth, name="dma_rsz_pix_mem"),
            small_ram_style,
        )
        pix_wr_port = pix_mem.get_port(write_capable=True, mode=READ_FIRST)
        pix_rd_port = pix_mem.get_port(async_read=False, has_re=True, mode=READ_FIRST)
        self.specials += pix_mem, pix_wr_port, pix_rd_port

        # Combinational Configuration Validation (`cfg_ok`) ----------------------------------------
        effm_bits       = max(1, bits_for(tile_m))
        m_ok            = Signal()
        eff_m           = Signal(effm_bits)
        row_aligned     = Signal()
        in_str_aligned  = Signal()
        out_str_aligned = Signal()
        row_bytes_ok    = Signal()
        num_rows        = Signal(16)
        rows_ok         = Signal()
        submode         = Signal(8)
        rsz_h           = Signal(16)
        rsz_w           = Signal(16)
        rsz_sh          = Signal(4)
        rsz_sw          = Signal(4)

        self.comb += [
            m_ok.eq(self.m_valid <= tile_m),
            eff_m.eq(Mux(self.m_valid == 0, Constant(tile_m, effm_bits), self.m_valid[:effm_bits])),
            row_aligned.eq(1 if dma_shift == 0 else (self.row_bytes[0:dma_shift] == 0)),
            in_str_aligned.eq(1 if dma_shift == 0 else (self.in_row_stride[0:dma_shift] == 0)),
            out_str_aligned.eq(1 if dma_shift == 0 else (self.out_row_stride[0:dma_shift] == 0)),
            row_bytes_ok.eq((self.row_bytes != 0) & row_aligned),
            num_rows.eq(Mux(self.spatial_cfg[0:16] == 0, eff_m, self.spatial_cfg[0:16])),
            rows_ok.eq((num_rows != 0) & Mux(self.spatial_cfg[0:16] == 0, m_ok, Constant(1, 1))),
            submode.eq(self.window_cfg[0:8]),
            rsz_h.eq(self.spatial_cfg[16:32]),
            rsz_w.eq(self.spatial_cfg[0:16]),
            rsz_sh.eq(self.window_cfg[20:24]),
            rsz_sw.eq(self.window_cfg[16:20]),
            If(submode == int(DMAOpSubMode.COPY_2D),
                self.cfg_ok.eq(row_bytes_ok & rows_ok),
            ).Elif(submode == int(DMAOpSubMode.FILL_CONST),
                self.cfg_ok.eq(row_bytes_ok & rows_ok),
            ).Elif(submode == int(DMAOpSubMode.RESIZE_NN),
                self.cfg_ok.eq(
                    row_bytes_ok & (self.row_bytes <= max_pixel_bytes) &
                    (rsz_h != 0) & (rsz_w != 0) & (rsz_sh != 0) & (rsz_sw != 0)
                ),
            ).Elif(submode == int(DMAOpSubMode.GATHER_ROWS),
                self.cfg_ok.eq(
                    row_bytes_ok & rows_ok & in_str_aligned &
                    ((num_rows == 1) | out_str_aligned)
                ),
            ).Else(
                self.cfg_ok.eq(0),
            ),
        ]

        # Registered Inter-FSM Handshake & State Signals -------------------------------------------
        busy_reg      = Signal()
        start_run     = Signal()
        ld_active_reg = Signal()
        is_gather_reg = Signal()
        clr_ld_active = Signal()
        cp_done_pulse = Signal()
        err_pulse_req = Signal()
        err_pulse_r   = Signal()

        buf0_ready    = Signal()
        buf1_ready    = Signal()
        set_buf0      = Signal()
        set_buf1      = Signal()
        clr_buf0      = Signal()
        clr_buf1      = Signal()

        copy_rd_ready = Signal()
        set_copy_rd   = Signal()

        # Loader-owned registers (`ld_fsm` exclusive `NextValue` ownership).
        ld_buf          = Signal()
        pix_wr_cnt      = Signal(c_words_bits)
        rsz_c_words     = Signal(c_words_bits)
        ld_rsz_ih       = Signal(16)
        ld_rsz_rh       = Signal(4)
        ld_rsz_iw       = Signal(16)
        ld_rsz_in_addr  = Signal(phys_addr_width, reset_less=True)
        ld_in_onchip    = Signal(reset_less=True)
        rsz_in_rbytes_r = Signal(32, reset_less=True)

        # Writer/Emitter-owned registers (`cp_fsm` exclusive `NextValue` ownership).
        cp_buf           = Signal()
        num_rows_lat     = Signal(16, reset_less=True)
        row_words_lat    = Signal(32 - dma_shift, reset_less=True)
        rem_beats        = Signal(32, reset_less=True)
        cp_rsz_ih        = Signal(16)
        cp_rsz_rh        = Signal(4)
        cp_rsz_iw        = Signal(16)
        cp_rsz_rep       = Signal(4)
        cp_rsz_widx      = Signal(c_words_bits)
        cp_rsz_out_addr  = Signal(phys_addr_width, reset_less=True)
        cp_out_onchip    = Signal(reset_less=True)
        rsz_w_sw_r       = Signal(20, reset_less=True)
        rsz_out_rbytes_r = Signal(32, reset_less=True)
        wr_word_reg      = Signal(dw, reset_less=True)
        wr_word_valid    = Signal()
        wr_word_last     = Signal()

        self.comb += [
            start_run.eq(self.start & ~busy_reg),
            self.busy.eq(busy_reg),
            self.done_pulse.eq(cp_done_pulse),
            # Register the gather overflow/error pulse at the sub-engine boundary so the
            # 48-bit gather-address carry chain terminates at a local FF instead of feeding
            # engine/cmd_ring gating combinationally. Normal dataflow adds 0 cycles; error
            # detection/abort shifts by +1 cycle while preserving busy/pulse ordering.
            self.err_pulse.eq(err_pulse_r),
            self.wr_data.data.eq(wr_word_reg),
            self.wr_data.last.eq(wr_word_last),
        ]

        # Pixel Ping-Pong Synchronous Block RAM Read/Write Wiring ----------------------------------
        pix_wr_en     = Signal()
        pix_rd_word   = Signal(dw)
        rsz_prime_rd  = Signal()
        rsz_step_rd   = Signal()
        rsz_next_widx = Signal(pix_addr_bits)
        pix_wr_half   = Signal(pix_half_bits)
        pix_rd_half   = Signal(pix_half_bits)
        self.comb += [
            pix_wr_half.eq(pix_wr_cnt[:pix_addr_bits]),
            pix_wr_port.adr.eq(Cat(pix_wr_half, ld_buf)),
            pix_wr_port.dat_w.eq(self.rd_data.data),
            pix_wr_port.we.eq(pix_wr_en),
            pix_rd_half.eq(rsz_next_widx),
            pix_rd_port.adr.eq(Cat(pix_rd_half, cp_buf)),
            pix_rd_port.re.eq(rsz_prime_rd | rsz_step_rd),
            pix_rd_word.eq(pix_rd_port.dat_r),
        ]

        # Synchronous Handshake Registers ----------------------------------------------------------
        self.sync += [
            err_pulse_r.eq(err_pulse_req),
            If((self.dma_err | self.err_pulse) & busy_reg,
                busy_reg.eq(0),
                ld_active_reg.eq(0),
                is_gather_reg.eq(0),
                copy_rd_ready.eq(0),
                buf0_ready.eq(0),
                buf1_ready.eq(0),
            ).Elif(start_run,
                busy_reg.eq(1),
                ld_active_reg.eq(
                    (submode != int(DMAOpSubMode.FILL_CONST)) &
                    (submode != int(DMAOpSubMode.GATHER_ROWS))
                ),
                is_gather_reg.eq(submode == int(DMAOpSubMode.GATHER_ROWS)),
                copy_rd_ready.eq(0),
                buf0_ready.eq(0),
                buf1_ready.eq(0),
            ).Elif(busy_reg,
                If(clr_ld_active,
                    ld_active_reg.eq(0),
                ),
                If(set_copy_rd,
                    copy_rd_ready.eq(1),
                ),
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
                If(cp_done_pulse,
                    busy_reg.eq(0),
                    is_gather_reg.eq(0),
                ),
            )
        ]

        # Disjoint Read-Command & Read-Data Wiring (zero cross-FSM `ongoing()` dependencies) -------
        ld_rd_cmd      = stream.Endpoint(cmd_layout, name="dma_ops_ld_rd_cmd")
        cp_rd_cmd      = stream.Endpoint(cmd_layout, name="dma_ops_cp_rd_cmd")
        ld_rd_data_rdy = Signal()
        cp_rd_data_rdy = Signal()
        self.comb += [
            *mux_dma_cmd_2to1(self.rd_cmd, is_gather_reg, cp_rd_cmd, ld_rd_cmd),
            self.rd_data.ready.eq(ld_rd_data_rdy | cp_rd_data_rdy),
        ]

        self.ld_fsm = ld_fsm = FSM(reset_state="IDLE")
        self.cp_fsm = cp_fsm = FSM(reset_state="IDLE")

        # ------------------------------------------------------------------------------------------
        # A. Read Command / Pixel Loader FSM (`ld_fsm`)
        # ------------------------------------------------------------------------------------------
        ld_buf_busy = Signal()
        self.comb += ld_buf_busy.eq(Mux(ld_buf, buf1_ready, buf0_ready))

        pix_bytes_bits  = max(1, bits_for(max_pixel_bytes))
        ld_rsz_w_lat    = Signal(16, reset_less=True)
        ld_rsz_pix_lat  = Signal(pix_bytes_bits, reset_less=True)
        cp_rsz_pix_lat  = Signal(pix_bytes_bits, reset_less=True)

        ld_fsm.act("IDLE",
            If(start_run,
                NextValue(ld_buf,         0),
                NextValue(rsz_c_words,    (self.row_bytes >> dma_shift)[:c_words_bits]),
                NextValue(ld_rsz_w_lat,   rsz_w),
                NextValue(ld_rsz_pix_lat, self.row_bytes[:pix_bytes_bits]),
                NextValue(ld_rsz_ih,      0),
                NextValue(ld_rsz_rh,      0),
                NextValue(ld_rsz_iw,      0),
                NextValue(ld_rsz_in_addr, self.in_base),
                NextValue(ld_in_onchip,   self.in_onchip),
                If(submode == int(DMAOpSubMode.COPY_2D),
                    NextState("COPY_ISSUE_RD"),
                ).Elif(submode == int(DMAOpSubMode.RESIZE_NN),
                    NextState("RSZ_PREP_RD"),
                ),
            ),
        )

        ld_fsm.act("RSZ_PREP_RD",
            NextValue(rsz_in_rbytes_r, ld_rsz_w_lat * ld_rsz_pix_lat),
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextState("RSZ_ISSUE_RD"),
            ),
        )

        ld_fsm.act("COPY_ISSUE_RD",
            *act_issue_dma_cmd(
                ld_rd_cmd,
                base       = ld_rsz_in_addr,
                row_bytes  = self.row_bytes,
                num_rows   = num_rows,
                row_stride = self.in_row_stride,
                onchip     = ld_in_onchip,
                dma_err    = self.dma_err,
                on_ready   = [
                    set_copy_rd.eq(1),
                    clr_ld_active.eq(1),
                    NextState("IDLE"),
                ],
            ),
        )

        ld_fsm.act("RSZ_ISSUE_RD",
            *act_issue_dma_cmd(
                ld_rd_cmd,
                base      = ld_rsz_in_addr,
                row_bytes = rsz_in_rbytes_r,
                onchip    = ld_in_onchip,
                dma_err   = self.dma_err,
                on_ready  = [
                    NextValue(ld_rsz_iw, 0),
                    NextState("RSZ_WAIT_SLOT"),
                ],
            ),
        )

        ld_fsm.act("RSZ_WAIT_SLOT",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(~ld_buf_busy,
                NextValue(pix_wr_cnt, 0),
                NextState("RSZ_LOAD_PIX"),
            ),
        )

        ld_fsm.act("RSZ_LOAD_PIX",
            ld_rd_data_rdy.eq(1),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_data.valid,
                pix_wr_en.eq(1),
                If(pix_wr_cnt == (rsz_c_words - 1),
                    If(ld_buf,
                        set_buf1.eq(1),
                    ).Else(
                        set_buf0.eq(1),
                    ),
                    NextValue(ld_buf, ~ld_buf),
                    If(ld_rsz_iw == (rsz_w - 1),
                        If(ld_rsz_rh == (rsz_sh - 1),
                            NextValue(ld_rsz_rh, 0),
                            If(ld_rsz_ih == (rsz_h - 1),
                                clr_ld_active.eq(1),
                                NextState("IDLE"),
                            ).Else(
                                NextValue(ld_rsz_ih,      ld_rsz_ih + 1),
                                NextValue(ld_rsz_in_addr, ld_rsz_in_addr + self.in_row_stride),
                                NextState("RSZ_ISSUE_RD"),
                            ),
                        ).Else(
                            NextValue(ld_rsz_rh, ld_rsz_rh + 1),
                            NextState("RSZ_ISSUE_RD"),
                        ),
                    ).Else(
                        NextValue(ld_rsz_iw, ld_rsz_iw + 1),
                        NextState("RSZ_WAIT_SLOT"),
                    ),
                ).Else(
                    NextValue(pix_wr_cnt, pix_wr_cnt + 1),
                ),
            ),
        )

        # ------------------------------------------------------------------------------------------
        # B. Write Command / Stream Emitter FSM (`cp_fsm`)
        # ------------------------------------------------------------------------------------------
        cp_buf_avail      = Signal()
        fill_word_const   = Signal(dw)
        rsz_pix_word_last = Signal()
        rsz_pix_rep_last  = Signal()
        rsz_row_pix_last  = Signal()

        self.comb += [
            cp_buf_avail.eq(Mux(cp_buf, buf1_ready, buf0_ready)),
            fill_word_const.eq(Cat(*[self.fill_byte for _ in range(dma_bytes)])),
            rsz_pix_word_last.eq(cp_rsz_widx == (rsz_c_words - 1)),
            rsz_pix_rep_last.eq(cp_rsz_rep == (rsz_sw - 1)),
            rsz_row_pix_last.eq(cp_rsz_iw == (rsz_w - 1)),
        ]

        # `GATHER_ROWS` (`cp_fsm`-owned) 0-BRAM streaming indirect row-gather registers & wires.
        u32_per_beat    = dw // 32
        idx_rem_bits    = max(1, bits_for(u32_per_beat))
        submode_lat     = Signal(8, reset_less=True)
        gath_idx_addr   = Signal(phys_addr_width, reset_less=True)
        gath_in_base    = Signal(phys_addr_width, reset_less=True)
        gath_src_addr   = Signal(phys_addr_width, reset_less=True)
        gath_idx_onchip = Signal(reset_less=True)
        gath_in_onchip  = Signal(reset_less=True)
        gath_in_stride  = Signal(32, reset_less=True)
        gath_out_stride = Signal(32, reset_less=True)
        gath_row_bytes  = Signal(32, reset_less=True)
        gath_vocab_rows = Signal(32, reset_less=True)
        gath_rows_rem   = Signal(16, reset_less=True)
        gath_idx_rem    = Signal(idx_rem_bits, reset_less=True)
        gath_idx_ovf    = Signal()
        gath_out_ovf    = Signal()
        idx_beat_reg    = Signal(dw, reset_less=True)
        gath_p_lo       = Signal(48, reset_less=True)
        gath_p_hi       = Signal(48, reset_less=True)
        gath_off64      = Signal(64, reset_less=True)

        cur_idx_u32   = Signal(32)
        idx_neg       = Signal()
        idx_hi_oob    = Signal()
        gath_hi48     = Signal(48)
        gath_sum_ext  = Signal(phys_addr_width + 1)
        gath_addr_ovf = Signal()
        next_idx_ext  = Signal(phys_addr_width + 1)
        next_out_ext  = Signal(phys_addr_width + 1)
        out_str_pad   = (
            Cat(gath_out_stride, Constant(0, phys_addr_width + 1 - 32))
            if (phys_addr_width + 1) > 32 else gath_out_stride[:phys_addr_width + 1]
        )
        hi_off_ovf    = (
            (gath_off64[phys_addr_width:64] != 0)
            if phys_addr_width < 64 else Constant(0, 1)
        )
        self.comb += [
            cur_idx_u32.eq(idx_beat_reg[0:32]),
            idx_neg.eq(cur_idx_u32[31]),
            idx_hi_oob.eq((gath_vocab_rows != 0) & (cur_idx_u32 >= gath_vocab_rows)),
            gath_hi48.eq(gath_p_lo[16:48] + gath_p_hi),
            gath_sum_ext.eq(
                Cat(gath_in_base, Constant(0, 1)) +
                Cat(gath_off64[0:phys_addr_width], Constant(0, 1))
            ),
            gath_addr_ovf.eq(hi_off_ovf | gath_sum_ext[phys_addr_width]),
            next_idx_ext.eq(Cat(gath_idx_addr, Constant(0, 1)) + Constant(dma_bytes, phys_addr_width + 1)),
            next_out_ext.eq(Cat(cp_rsz_out_addr, Constant(0, 1)) + out_str_pad),
        ]

        cp_fsm.act("IDLE",
            If(start_run,
                NextValue(submode_lat,     submode),
                NextValue(cp_buf,          0),
                NextValue(num_rows_lat,    num_rows),
                NextValue(row_words_lat,   self.row_bytes[dma_shift:32]),
                NextValue(cp_rsz_pix_lat,  self.row_bytes[:pix_bytes_bits]),
                NextValue(cp_rsz_ih,       0),
                NextValue(cp_rsz_rh,       0),
                NextValue(cp_rsz_iw,       0),
                NextValue(cp_rsz_out_addr, self.out_base),
                NextValue(cp_out_onchip,   self.out_onchip),
                NextValue(rsz_w_sw_r,      rsz_w * rsz_sw),
                NextValue(gath_idx_addr,   self.idx_base),
                NextValue(gath_in_base,    self.in_base),
                NextValue(gath_idx_onchip, self.idx_onchip),
                NextValue(gath_in_onchip,  self.in_onchip),
                NextValue(gath_in_stride,  self.in_row_stride),
                NextValue(gath_out_stride, self.out_row_stride),
                NextValue(gath_row_bytes,  self.row_bytes),
                NextValue(gath_vocab_rows, self.vocab_rows),
                NextValue(gath_idx_ovf,    0),
                NextValue(gath_out_ovf,    0),
                NextValue(wr_word_valid,   0),
                NextValue(wr_word_last,    0),
                NextState("CP_PREP"),
            ),
        )

        cp_fsm.act("CP_PREP",
            NextValue(rem_beats,        row_words_lat * num_rows_lat),
            NextValue(rsz_out_rbytes_r, rsz_w_sw_r * cp_rsz_pix_lat),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(submode_lat == int(DMAOpSubMode.COPY_2D),
                NextState("COPY_WAIT_RDY"),
            ).Elif(submode_lat == int(DMAOpSubMode.FILL_CONST),
                NextState("FILL_ISSUE_WR"),
            ).Elif(submode_lat == int(DMAOpSubMode.RESIZE_NN),
                NextState("RSZ_ISSUE_WR"),
            ).Elif(submode_lat == int(DMAOpSubMode.GATHER_ROWS),
                NextValue(gath_rows_rem, num_rows_lat),
                NextValue(gath_idx_rem,  0),
                NextState("GATH_NEXT_ROW"),
            ).Else(
                NextState("IDLE"),
            ),
        )

        # Submode 0: 2D Strided Burst Copy (`COPY_2D`).
        cp_fsm.act("COPY_WAIT_RDY",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(copy_rd_ready,
                NextState("COPY_ISSUE_WR"),
            ),
        )

        cp_fsm.act("COPY_ISSUE_WR",
            *act_issue_dma_cmd(
                self.wr_cmd,
                base       = cp_rsz_out_addr,
                row_bytes  = self.row_bytes,
                num_rows   = num_rows,
                row_stride = self.out_row_stride,
                onchip     = cp_out_onchip,
                dma_err    = self.dma_err,
                on_ready   = [
                    NextValue(wr_word_valid, 0),
                    NextValue(wr_word_last,  0),
                    NextState("COPY_RUN"),
                ],
            ),
        )

        cp_fsm.act("COPY_RUN",
            cp_rd_data_rdy.eq((~wr_word_valid | self.wr_data.ready) & (rem_beats != 0)),
            self.wr_data.valid.eq(wr_word_valid),
            If(self.dma_err,
                NextValue(wr_word_valid, 0),
                NextState("IDLE"),
            ).Else(
                If(wr_word_valid & self.wr_data.ready,
                    NextValue(wr_word_valid, 0),
                    If(wr_word_last,
                        NextState("WAIT_WR_DONE"),
                    ),
                ),
                If((rem_beats != 0) & (~wr_word_valid | self.wr_data.ready) & self.rd_data.valid,
                    NextValue(wr_word_reg,   self.rd_data.data),
                    NextValue(wr_word_valid, 1),
                    NextValue(wr_word_last,  rem_beats == 1),
                    NextValue(rem_beats,     rem_beats - 1),
                ),
            ),
        )

        # Submode 1: 2D Strided Constant Fill (`FILL_CONST`).
        cp_fsm.act("FILL_ISSUE_WR",
            *act_issue_dma_cmd(
                self.wr_cmd,
                base       = cp_rsz_out_addr,
                row_bytes  = self.row_bytes,
                num_rows   = num_rows,
                row_stride = self.out_row_stride,
                onchip     = cp_out_onchip,
                dma_err    = self.dma_err,
                on_ready   = [
                    NextValue(wr_word_valid, 0),
                    NextValue(wr_word_last,  0),
                    NextState("FILL_RUN"),
                ],
            ),
        )

        cp_fsm.act("FILL_RUN",
            self.wr_data.valid.eq(wr_word_valid),
            If(self.dma_err,
                NextValue(wr_word_valid, 0),
                NextState("IDLE"),
            ).Else(
                If(wr_word_valid & self.wr_data.ready,
                    NextValue(wr_word_valid, 0),
                    If(wr_word_last,
                        NextState("WAIT_WR_DONE"),
                    ),
                ),
                If((rem_beats != 0) & (~wr_word_valid | self.wr_data.ready),
                    NextValue(wr_word_reg,   fill_word_const),
                    NextValue(wr_word_valid, 1),
                    NextValue(wr_word_last,  rem_beats == 1),
                    NextValue(rem_beats,     rem_beats - 1),
                ),
            ),
        )

        # Submode 2: Nearest-Neighbor Spatial Upsampling (`RESIZE_NN`).
        cp_fsm.act("RSZ_ISSUE_WR",
            *act_issue_dma_cmd(
                self.wr_cmd,
                base      = cp_rsz_out_addr,
                row_bytes = rsz_out_rbytes_r,
                onchip    = cp_out_onchip,
                dma_err   = self.dma_err,
                on_ready  = [
                    NextValue(cp_rsz_iw,     0),
                    NextValue(wr_word_valid, 0),
                    NextValue(wr_word_last,  0),
                    NextState("RSZ_WAIT_PIX"),
                ],
            ),
        )

        self.comb += rsz_next_widx.eq(
            Mux(
                rsz_prime_rd | rsz_pix_word_last,
                Constant(0, pix_addr_bits),
                (cp_rsz_widx + 1)[:pix_addr_bits],
            )
        )

        cp_fsm.act("RSZ_WAIT_PIX",
            self.wr_data.valid.eq(wr_word_valid),
            If(self.dma_err,
                NextValue(wr_word_valid, 0),
                NextState("IDLE"),
            ).Else(
                If(wr_word_valid & self.wr_data.ready,
                    NextValue(wr_word_valid, 0),
                ),
                If(cp_buf_avail,
                    rsz_prime_rd.eq(1),
                    NextValue(cp_rsz_rep,  0),
                    NextValue(cp_rsz_widx, 0),
                    NextState("RSZ_EMIT_PIX"),
                ),
            ),
        )

        cp_fsm.act("RSZ_EMIT_PIX",
            self.wr_data.valid.eq(wr_word_valid),
            If(self.dma_err,
                NextValue(wr_word_valid, 0),
                NextState("IDLE"),
            ).Else(
                If(~wr_word_valid | self.wr_data.ready,
                    rsz_step_rd.eq(~(rsz_pix_word_last & rsz_pix_rep_last)),
                    NextValue(wr_word_reg,   pix_rd_word),
                    NextValue(wr_word_valid, 1),
                    NextValue(wr_word_last,  rsz_pix_word_last & rsz_pix_rep_last & rsz_row_pix_last),
                    If(rsz_pix_word_last,
                        NextValue(cp_rsz_widx, 0),
                        If(rsz_pix_rep_last,
                            If(cp_buf,
                                clr_buf1.eq(1),
                            ).Else(
                                clr_buf0.eq(1),
                            ),
                            NextValue(cp_buf, ~cp_buf),
                            If(rsz_row_pix_last,
                                NextState("RSZ_ROW_DRAIN"),
                            ).Else(
                                NextValue(cp_rsz_iw, cp_rsz_iw + 1),
                                NextState("RSZ_WAIT_PIX"),
                            ),
                        ).Else(
                            NextValue(cp_rsz_rep, cp_rsz_rep + 1),
                        ),
                    ).Else(
                        NextValue(cp_rsz_widx, cp_rsz_widx + 1),
                    ),
                ),
            ),
        )

        cp_fsm.act("RSZ_ROW_DRAIN",
            self.wr_data.valid.eq(wr_word_valid),
            If(self.dma_err,
                NextValue(wr_word_valid, 0),
                NextState("IDLE"),
            ).Elif(wr_word_valid & self.wr_data.ready,
                NextValue(wr_word_valid, 0),
                If((cp_rsz_rh == (rsz_sh - 1)) & (cp_rsz_ih == (rsz_h - 1)),
                    NextState("WAIT_WR_DONE"),
                ).Elif(cp_rsz_rh == (rsz_sh - 1),
                    NextValue(cp_rsz_rh,       0),
                    NextValue(cp_rsz_ih,       cp_rsz_ih + 1),
                    NextValue(cp_rsz_out_addr, cp_rsz_out_addr + self.out_row_stride),
                    NextState("RSZ_ISSUE_WR"),
                ).Else(
                    NextValue(cp_rsz_rh,       cp_rsz_rh + 1),
                    NextValue(cp_rsz_out_addr, cp_rsz_out_addr + self.out_row_stride),
                    NextState("RSZ_ISSUE_WR"),
                ),
            ),
        )

        # Submode 3: Streaming Indirect Row Gather (`GATHER_ROWS`, 0 BRAM, arbitrary `row_bytes`).
        cp_fsm.act("GATH_NEXT_ROW",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(gath_rows_rem == 0,
                NextState("WAIT_WR_DONE"),
            ).Elif(gath_out_ovf,
                err_pulse_req.eq(1),
                NextState("IDLE"),
            ).Elif(gath_idx_rem == 0,
                If(gath_idx_ovf,
                    err_pulse_req.eq(1),
                    NextState("IDLE"),
                ).Else(
                    NextState("GATH_IDX_CMD"),
                ),
            ).Else(
                NextState("GATH_MUL"),
            ),
        )

        cp_fsm.act("GATH_IDX_CMD",
            *act_issue_dma_cmd(
                cp_rd_cmd,
                base      = gath_idx_addr,
                row_bytes = dma_bytes,
                onchip    = gath_idx_onchip,
                dma_err   = self.dma_err,
                on_ready  = [
                    NextValue(gath_idx_addr, next_idx_ext[0:phys_addr_width]),
                    NextValue(gath_idx_ovf,  next_idx_ext[phys_addr_width]),
                    NextState("GATH_IDX_WAIT"),
                ],
            ),
        )

        cp_fsm.act("GATH_IDX_WAIT",
            cp_rd_data_rdy.eq(1),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_data.valid,
                NextValue(idx_beat_reg, self.rd_data.data),
                NextValue(gath_idx_rem, Constant(u32_per_beat, idx_rem_bits)),
                NextState("GATH_MUL"),
            ),
        )

        idx_shift_stmts = (
            [NextValue(idx_beat_reg, Cat(idx_beat_reg[32:dw], Constant(0, 32)))]
            if u32_per_beat > 1 else []
        )
        cp_fsm.act("GATH_MUL",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(idx_neg | idx_hi_oob,
                err_pulse_req.eq(1),
                NextState("IDLE"),
            ).Else(
                NextValue(gath_p_lo,    cur_idx_u32[0:16]  * gath_in_stride),
                NextValue(gath_p_hi,    cur_idx_u32[16:31] * gath_in_stride),
                NextValue(gath_idx_rem, gath_idx_rem - 1),
                *idx_shift_stmts,
                NextState("GATH_ACC"),
            ),
        )

        cp_fsm.act("GATH_ACC",
            NextValue(gath_off64, Cat(gath_p_lo[0:16], gath_hi48)),
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextState("GATH_ADDR"),
            ),
        )

        cp_fsm.act("GATH_ADDR",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(gath_addr_ovf,
                err_pulse_req.eq(1),
                NextState("IDLE"),
            ).Else(
                NextValue(gath_src_addr, gath_sum_ext[0:phys_addr_width]),
                NextState("GATH_ROW_RD_CMD"),
            ),
        )

        cp_fsm.act("GATH_ROW_RD_CMD",
            *act_issue_dma_cmd(
                cp_rd_cmd,
                base      = gath_src_addr,
                row_bytes = gath_row_bytes,
                onchip    = gath_in_onchip,
                dma_err   = self.dma_err,
                on_ready  = [
                    NextState("GATH_ROW_WR_CMD"),
                ],
            ),
        )

        cp_fsm.act("GATH_ROW_WR_CMD",
            *act_issue_dma_cmd(
                self.wr_cmd,
                base      = cp_rsz_out_addr,
                row_bytes = gath_row_bytes,
                onchip    = cp_out_onchip,
                dma_err   = self.dma_err,
                on_ready  = [
                    NextValue(rem_beats,     row_words_lat),
                    NextValue(wr_word_valid, 0),
                    NextValue(wr_word_last,  0),
                    NextState("GATH_ROW_STREAM"),
                ],
            ),
        )

        cp_fsm.act("GATH_ROW_STREAM",
            cp_rd_data_rdy.eq((~wr_word_valid | self.wr_data.ready) & (rem_beats != 0)),
            self.wr_data.valid.eq(wr_word_valid),
            If(self.dma_err,
                NextValue(wr_word_valid, 0),
                NextState("IDLE"),
            ).Else(
                If(wr_word_valid & self.wr_data.ready,
                    NextValue(wr_word_valid, 0),
                    If(wr_word_last,
                        NextValue(gath_rows_rem,   gath_rows_rem - 1),
                        NextValue(cp_rsz_out_addr, next_out_ext[0:phys_addr_width]),
                        NextValue(gath_out_ovf,    (gath_rows_rem > 1) & next_out_ext[phys_addr_width]),
                        NextState("GATH_NEXT_ROW"),
                    ),
                ),
                If((rem_beats != 0) & (~wr_word_valid | self.wr_data.ready) & self.rd_data.valid,
                    NextValue(wr_word_reg,   self.rd_data.data),
                    NextValue(wr_word_valid, 1),
                    NextValue(wr_word_last,  rem_beats == 1),
                    NextValue(rem_beats,     rem_beats - 1),
                ),
            ),
        )

        # Wait until BOTH TensorDMA write FIFO has physically drained AND loader is idle.
        cp_fsm.act("WAIT_WR_DONE",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.wr_done & ~ld_active_reg,
                cp_done_pulse.eq(1),
                NextState("IDLE"),
            ),
        )

        # Stall Telemetry Outputs (feed synchronous `perf_stall_reg` only) -------------------------
        rd_wait_states = (
            ld_fsm.ongoing("RSZ_LOAD_PIX") |
            cp_fsm.ongoing("GATH_IDX_WAIT") |
            ((cp_fsm.ongoing("COPY_RUN") | cp_fsm.ongoing("GATH_ROW_STREAM")) & (rem_beats != 0))
        )
        self.comb += [
            self.rd_stall.eq(
                (self.rd_cmd.valid & ~self.rd_cmd.ready) |
                (rd_wait_states & ~self.rd_data.valid)
            ),
            self.wr_stall.eq(
                (self.wr_cmd.valid & ~self.wr_cmd.ready) |
                (self.wr_data.valid & ~self.wr_data.ready) |
                (cp_fsm.ongoing("WAIT_WR_DONE") & ~self.wr_done)
            ),
        ]
