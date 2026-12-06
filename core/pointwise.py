#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Standalone streaming Pointwise sub-engine (`ELEMWISE_ADD`, `ELEMWISE_MUL`, `LUT_ACT`)."""

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream

from litexnn.common import (
    HWOpMode,
    HardwareConfig,
)
from litexnn.core.subengine import (
    DMA_CMD_LAYOUT,
    act_issue_dma_cmd,
)


# Standalone Pointwise Streaming Sub-Engine --------------------------------------------------------

class PointwiseEngine(LiteXModule):
    """Decoupled streaming sub-engine implementing `ELEMWISE_ADD`, `ELEMWISE_MUL`, and `LUT_ACT`.

    Aligned for synchronous Block RAM (`async_read=False`) on both `ActivationPingPongBuffer`
    (`pw_s0` BRAM read -> `pw_s1` sub-word slice & zero-point subtract -> `dr0` multiply/add) and
    `LutTableBuffer` (`lut_pipe` 1-cycle synchronous read stage in `LUT_STREAM_RUN`).
    """
    def __init__(self, cfg: HardwareConfig, drain_lanes: int):
        tm              = cfg.tile_m
        tk              = cfg.tile_k
        dw              = cfg.dma_bus_width
        dma_bytes       = dw // 8
        dma_shift       = log2_int(dma_bytes)
        chunks_per_dma  = dma_bytes // drain_lanes
        act_buf_bytes   = tm * tk
        act_total_words = act_buf_bytes // dma_bytes
        act_mem_depth   = max(2, act_total_words)
        act_addr_bits   = max(1, bits_for(act_mem_depth - 1))
        effm_bits       = max(1, bits_for(tm))

        # DMA command endpoints & stream handshakes (routed onto Client 0 when `active_pw_op`).
        self.rd_cmd         = stream.Endpoint(DMA_CMD_LAYOUT, name="pw_rd_cmd")
        self.wr_cmd         = stream.Endpoint(DMA_CMD_LAYOUT, name="pw_wr_cmd")
        self.rd_data_valid  = Signal()
        self.rd_data_bits   = Signal(dw)
        self.ld_rd_data_rdy = Signal()
        self.cp_rd_data_rdy = Signal()
        self.wr_data_ready  = Signal()
        self.wr_done        = Signal(reset=1)
        self.dma_err        = Signal()

        # Sub-engine lifecycle, validation & stall telemetry signals.
        self.soft_reset   = Signal()
        self.abort        = Signal()
        self.start_op     = Signal()
        self.ld_kick      = Signal()
        self.main_ld_busy = Signal()
        self.ld_busy      = Signal()
        self.done_pulse   = Signal()
        self.rd_wait      = Signal()
        self.wr_wait      = Signal()
        self.cfg_ok       = Signal()

        # Configuration inputs wired from `TileEngine` CSRs & `EpilogueParamBuffer`.
        self.op_mode        = Signal(5)
        self.dtype_ok       = Signal()
        self.in_is_u8       = Signal()
        self.w_is_u8        = Signal()
        self.broadcast_in2  = Signal()
        self.spatial_im2col = Signal()
        self.m_ok           = Signal()
        self.start_effm     = Signal(effm_bits)
        self.in_base        = Signal(32)
        self.in2_base       = Signal(32)
        self.out_base       = Signal(32)
        self.in_row_stride  = Signal(32)
        self.in2_stride     = Signal(32)
        self.out_row_stride = Signal(32)
        self.row_bytes      = Signal(32)
        self.spatial_cfg    = Signal(32)
        self.pad_zp_cfg     = Signal(32)
        self.ch0_bias       = Signal((32, True))
        self.ch0_mult       = Signal((32, True))
        self.ch0_shift      = Signal(8)
        self.ch1_bias       = Signal((32, True))
        self.ch1_mult       = Signal((32, True))
        self.ch1_shift      = Signal(8)

        # Shared `ActivationPingPongBuffer` ports (`src1 -> p0`, `src2 -> p1`).
        self.act_wr_buf  = Signal()
        self.act_wr_adr  = Signal(act_addr_bits)
        self.act_wr_en   = Signal()
        self.act_rd_adr  = Signal(act_addr_bits)
        self.act_rd_en_o = Signal()
        self.act_rd_dat0 = Signal(dw)
        self.act_rd_dat1 = Signal(dw)

        # Shared `LutTableBuffer` standalone `LUT_ACT` readout addresses & read-enable.
        self.lut_rd_en_o   = Signal()
        self.lut_rd_adrs_o = [Signal(8, name=f"pw_lut_adr_d{d}") for d in range(drain_lanes)]

        # Shared `RequantEpilogue + FUSED_LUT` drain ports.
        self.in_pw_drain_o      = Signal()
        self.epi_feed_avail_o   = Signal()
        self.epi_sink_last_o    = Signal()
        self.epi_out_ready_o    = Signal()
        self.dr0_acc_o          = [Signal((32, True), name=f"pw_dr0_acc_d{d}") for d in range(drain_lanes)]
        self.dr0_bias_o         = Signal((32, True))
        self.dr0_mult_o         = Signal((32, True))
        self.dr0_shift_o        = Signal(8)
        self.dr0_ce_i           = Signal()
        self.epi_source_valid_i = Signal()
        self.epi_source_last_i  = Signal()

        # Shared `OutputWordPacker` control & status ports.
        self.pack_clear_o      = Signal()
        self.pack_push_en_o    = Signal()
        self.pack_push_last_o  = Signal()
        self.pack_use_lut_o    = Signal()
        self.wr_stream_en_o    = Signal()
        self.pack_wr_valid_i   = Signal()
        self.pack_chunk_last_i = Signal()
        self.pack_last_done_i  = Signal()

        # # #

        is_add_op    = Signal()
        is_mul_op    = Signal()
        is_lut_op    = Signal()
        pw_k_aligned = Signal()
        pw_k_ok      = Signal()
        pw_rows      = Signal(16)
        pw_rows_ok   = Signal()

        self.comb += [
            is_add_op.eq(self.op_mode == int(HWOpMode.ELEMWISE_ADD)),
            is_mul_op.eq(self.op_mode == int(HWOpMode.ELEMWISE_MUL)),
            is_lut_op.eq(self.op_mode == int(HWOpMode.LUT_ACT)),
            pw_k_aligned.eq(1 if dma_shift == 0 else (self.row_bytes[0:dma_shift] == 0)),
            pw_k_ok.eq((self.row_bytes != 0) & pw_k_aligned),
            pw_rows.eq(Mux(self.spatial_cfg[0:16] == 0, self.start_effm, self.spatial_cfg[0:16])),
            pw_rows_ok.eq(
                (pw_rows != 0) &
                Mux(self.spatial_cfg[0:16] == 0, self.m_ok, Constant(1, 1))
            ),
            If(is_add_op | is_mul_op,
                self.cfg_ok.eq(pw_k_ok & pw_rows_ok & self.dtype_ok & ~self.spatial_im2col),
            ).Elif(is_lut_op,
                self.cfg_ok.eq(pw_k_ok & pw_rows_ok & ~self.spatial_im2col),
            ).Else(
                self.cfg_ok.eq(0),
            ),
        ]

        # Latched job parameters (captured on `start_op` to cut CSR fanout into arithmetic/DSPs).
        is_add_lat  = Signal(reset_less=True)
        bcast_lat   = Signal(reset_less=True)
        pw_rows_r   = Signal(16,             reset_less=True)
        row_words_r = Signal(32 - dma_shift, reset_less=True)
        zp1_s9_r    = Signal((9, True),      reset_less=True)
        zp2_s9_r    = Signal((9, True),      reset_less=True)

        zp1_raw = Signal(8)
        zp2_raw = Signal(8)
        zp1_s8  = Signal((8, True))
        zp2_s8  = Signal((8, True))
        zp1_s9  = Signal((9, True))
        zp2_s9  = Signal((9, True))
        self.comb += [
            zp1_raw.eq(Mux(self.in_is_u8, self.pad_zp_cfg[0:8] ^ 0x80, self.pad_zp_cfg[0:8])),
            zp2_raw.eq(Mux(self.w_is_u8,  self.pad_zp_cfg[8:16] ^ 0x80, self.pad_zp_cfg[8:16])),
            zp1_s8.eq(zp1_raw),
            zp2_s8.eq(zp2_raw),
            zp1_s9.eq(Cat(zp1_s8, zp1_s8[7])),
            zp2_s9.eq(Cat(zp2_s8, zp2_s8[7])),
        ]
        self.sync += If(self.start_op,
            is_add_lat.eq(is_add_op),
            bcast_lat.eq(self.broadcast_in2),
            pw_rows_r.eq(pw_rows),
            row_words_r.eq(self.row_bytes[dma_shift:32]),
            zp1_s9_r.eq(zp1_s9),
            zp2_s9_r.eq(zp2_s9),
        )

        # Inter-FSM Handshake Registers.
        pw_ld_active_r  = Signal()
        clr_pw_ld       = Signal()
        pw_chunk_ready  = Signal()
        set_pw_chunk    = Signal()
        clr_pw_chunk    = Signal()
        stream_rd_ready = Signal()
        set_stream_rd   = Signal()
        in_pw_drain_r   = Signal()

        # Loader-owned registers (`ld_fsm` exclusive `NextValue` ownership; `reset_less` on wide regs).
        ld_buf         = Signal()
        act_wr_cnt     = Signal(act_addr_bits)
        ld_pw_row      = Signal(16)
        ld_pw_col_off  = Signal(32)
        ld_pw_in1_base = Signal(32, reset_less=True)
        ld_pw_in2_base = Signal(32, reset_less=True)
        ld_pw_out_base = Signal(32, reset_less=True)
        ld_pw_words    = Signal(max(1, bits_for(act_total_words)))
        cp_pw_out_addr = Signal(32, reset_less=True)
        cp_pw_words    = Signal(max(1, bits_for(act_total_words)))
        cp_pw_vecs     = Signal(max(1, bits_for(act_total_words * chunks_per_dma)))
        cp_pw_final    = Signal()

        # Compute/Stream-owned registers (`cp_fsm` exclusive `NextValue` ownership).
        sub_bits          = max(1, bits_for(max(1, chunks_per_dma - 1)))
        pw_vec_idx        = Signal(max(1, bits_for(max(1, act_total_words * chunks_per_dma - 1))))
        pw_word_idx       = Signal(act_addr_bits)
        pw_sub_idx        = Signal(sub_bits)
        pw_phase          = Signal()
        pw_feed_done      = Signal()
        stream_word_reg   = Signal(dw, reset_less=True)
        stream_word_valid = Signal()
        stream_word_last  = Signal()
        stream_sub_idx    = Signal(sub_bits)
        stream_rem_beats  = Signal(32, reset_less=True)
        lut_pipe_valid    = Signal()
        lut_pipe_last     = Signal(reset_less=True)

        # 2-stage lockstep `PW_DRAIN` pipeline (`pw_s0` BRAM read -> `pw_s1` slice/sub -> `dr0` mul).
        pw_s0_valid = Signal()
        pw_s0_sub   = Signal(sub_bits, reset_less=True)
        pw_s0_phase = Signal(reset_less=True)
        pw_s0_last  = Signal(reset_less=True)
        pw_s1_valid = Signal()
        pw_s1_phase = Signal(reset_less=True)
        pw_s1_last  = Signal(reset_less=True)
        pw_s1_d1    = [Signal((9, True), name=f"pw_s1_d1_l{d}", reset_less=True) for d in range(drain_lanes)]
        pw_s1_d2    = [Signal((9, True), name=f"pw_s1_d2_l{d}", reset_less=True) for d in range(drain_lanes)]
        pw_s1_x1    = [Signal((8, True), name=f"pw_s1_x1_l{d}", reset_less=True) for d in range(drain_lanes)]
        pw_s1_x2    = [Signal((8, True), name=f"pw_s1_x2_l{d}", reset_less=True) for d in range(drain_lanes)]

        lut_sink_rdy = Signal()
        lut_pipe_ce  = Signal()
        self.comb += [
            self.ld_busy.eq(pw_ld_active_r),
            self.act_wr_buf.eq(ld_buf),
            self.act_wr_adr.eq(act_wr_cnt),
            self.act_rd_adr.eq(pw_word_idx),
            self.act_rd_en_o.eq(self.dr0_ce_i),
            self.in_pw_drain_o.eq(in_pw_drain_r),
            self.epi_feed_avail_o.eq(pw_s1_valid),
            self.epi_sink_last_o.eq(pw_s1_last),
            self.epi_out_ready_o.eq(in_pw_drain_r & (~self.pack_wr_valid_i | self.wr_data_ready)),
            lut_sink_rdy.eq(~self.pack_wr_valid_i | self.wr_data_ready),
            lut_pipe_ce.eq(~lut_pipe_valid | lut_sink_rdy),
            self.lut_rd_en_o.eq(lut_pipe_ce),
        ]

        self.sync += [
            If(self.soft_reset | self.abort | self.start_op,
                pw_ld_active_r.eq(self.ld_kick & ~(self.soft_reset | self.abort)),
                pw_chunk_ready.eq(0),
                stream_rd_ready.eq(0),
            ).Else(
                If(self.ld_kick,
                    pw_ld_active_r.eq(1),
                ).Elif(clr_pw_ld,
                    pw_ld_active_r.eq(0),
                ),
                If(set_pw_chunk,
                    pw_chunk_ready.eq(1),
                ).Elif(clr_pw_chunk,
                    pw_chunk_ready.eq(0),
                ),
                If(set_stream_rd,
                    stream_rd_ready.eq(1),
                ),
            ),
        ]

        # Pipelined Pointwise Arithmetic (`pw_s0 -> pw_s1 -> dr0`) + `LUT_ACT` Slicing.
        pw_vec_cases = {
            v_i: [
                pw_word_idx.eq(v_i // chunks_per_dma),
                pw_sub_idx.eq(v_i % chunks_per_dma),
            ]
            for v_i in range(act_total_words * chunks_per_dma)
        }
        pw_vec_cases["default"] = [pw_word_idx.eq(0), pw_sub_idx.eq(0)]

        pw_src1_sub = Signal(drain_lanes * 8)
        pw_src2_sub = Signal(drain_lanes * 8)
        pw_sub_cases = {
            s_i: [
                pw_src1_sub.eq(self.act_rd_dat0[s_i * drain_lanes * 8 : (s_i + 1) * drain_lanes * 8]),
                pw_src2_sub.eq(self.act_rd_dat1[s_i * drain_lanes * 8 : (s_i + 1) * drain_lanes * 8]),
            ]
            for s_i in range(chunks_per_dma)
        }
        pw_sub_cases["default"] = [pw_src1_sub.eq(0), pw_src2_sub.eq(0)]

        lut_stream_slice = Signal(drain_lanes * 8)
        lut_sub_cases    = {
            s_i: lut_stream_slice.eq(stream_word_reg[s_i * drain_lanes * 8 : (s_i + 1) * drain_lanes * 8])
            for s_i in range(chunks_per_dma)
        }
        lut_sub_cases["default"] = lut_stream_slice.eq(0)

        pw_src_last = Signal()
        self.comb += [
            Case(pw_vec_idx, pw_vec_cases),
            Case(pw_s0_sub, pw_sub_cases),
            Case(stream_sub_idx, lut_sub_cases),
            pw_src_last.eq(
                (pw_vec_idx == (cp_pw_vecs - 1)) &
                Mux(is_add_lat, pw_phase, Constant(1, 1))
            ),
            self.dr0_bias_o.eq(Mux(is_add_lat & pw_s1_phase, self.ch1_bias, self.ch0_bias)),
            self.dr0_mult_o.eq(Mux(is_add_lat & pw_s1_phase, self.ch1_mult, self.ch0_mult)),
            self.dr0_shift_o.eq(Mux(is_add_lat & pw_s1_phase, self.ch1_shift, self.ch0_shift)),
        ]

        pw_s1_capture_stmts = []
        for d in range(drain_lanes):
            pw_s1_s8    = Signal((8, True),  name=f"pw_s1_d{d}")
            pw_s2_s8    = Signal((8, True),  name=f"pw_s2_d{d}")
            pw_s1_s9    = Signal((9, True),  name=f"pw_s1_s9_d{d}")
            pw_s2_s9    = Signal((9, True),  name=f"pw_s2_s9_d{d}")
            pw_prod_s18 = Signal((18, True), name=f"pw_prod_s18_d{d}")
            pw_prod_s32 = Signal((32, True), name=f"pw_prod_s32_d{d}")
            pw_add_in   = Signal((32, True), name=f"pw_add_in_d{d}")

            self.comb += [
                pw_s1_s8.eq(pw_src1_sub[8 * d : 8 * (d + 1)]),
                pw_s2_s8.eq(pw_src2_sub[8 * d : 8 * (d + 1)]),
                pw_s1_s9.eq(Cat(pw_s1_s8, pw_s1_s8[7])),
                pw_s2_s9.eq(Cat(pw_s2_s8, pw_s2_s8[7])),
                pw_prod_s18.eq(pw_s1_d1[d] * pw_s1_d2[d]),
                pw_prod_s32.eq(Cat(pw_prod_s18, Replicate(pw_prod_s18[17], 14))),
                pw_add_in.eq(
                    Mux(
                        pw_s1_phase,
                        Cat(pw_s1_x2[d], Replicate(pw_s1_x2[d][7], 24)),
                        Cat(pw_s1_x1[d], Replicate(pw_s1_x1[d][7], 24)),
                    )
                ),
                self.dr0_acc_o[d].eq(Mux(is_add_lat, pw_add_in, pw_prod_s32)),
                self.lut_rd_adrs_o[d].eq(lut_stream_slice[8 * d : 8 * (d + 1)]),
            ]
            pw_s1_capture_stmts += [
                pw_s1_d1[d].eq(pw_s1_s9 - zp1_s9_r),
                pw_s1_d2[d].eq(pw_s2_s9 - zp2_s9_r),
                pw_s1_x1[d].eq(pw_s1_s8),
                pw_s1_x2[d].eq(pw_s2_s8),
            ]

        self.sync += [
            If(self.soft_reset | self.abort | self.start_op | ~in_pw_drain_r,
                pw_s0_valid.eq(0),
                pw_s1_valid.eq(0),
            ).Elif(self.dr0_ce_i,
                pw_s0_valid.eq(~pw_feed_done),
                pw_s0_sub.eq(pw_sub_idx),
                pw_s0_phase.eq(pw_phase),
                pw_s0_last.eq(pw_src_last),
                pw_s1_valid.eq(pw_s0_valid),
                pw_s1_phase.eq(pw_s0_phase),
                pw_s1_last.eq(pw_s0_last),
                *pw_s1_capture_stmts,
            ),
        ]

        self.ld_fsm = ld_fsm = ResetInserter()(FSM(reset_state="IDLE"))
        self.cp_fsm = cp_fsm = ResetInserter()(FSM(reset_state="IDLE"))
        self.comb += [
            ld_fsm.reset.eq(self.soft_reset),
            cp_fsm.reset.eq(self.soft_reset),
        ]

        # ------------------------------------------------------------------------------------------
        # A. Pointwise Loader FSM (`ld_fsm`: `STREAM_ISSUE_RD` & `SRC1/SRC2` Chunks)
        # ------------------------------------------------------------------------------------------
        ld_fsm.act("IDLE",
            If(self.start_op,
                NextValue(ld_pw_row,      0),
                NextValue(ld_pw_col_off,  0),
                NextValue(ld_pw_in1_base, self.in_base),
                NextValue(ld_pw_in2_base, self.in2_base),
                NextValue(ld_pw_out_base, self.out_base),
                NextValue(ld_buf,         0),
            ),
            If(self.ld_kick,
                If(is_lut_op,
                    NextState("STREAM_ISSUE_RD"),
                ).Else(
                    NextState("PW_CHECK_CHUNK"),
                ),
            ),
        )

        ld_fsm.act("STREAM_ISSUE_RD",
            *act_issue_dma_cmd(
                self.rd_cmd,
                base       = self.in_base,
                row_bytes  = self.row_bytes,
                num_rows   = pw_rows_r,
                row_stride = self.in_row_stride,
                dma_err    = self.dma_err,
                on_ready   = [
                    set_stream_rd.eq(1),
                    clr_pw_ld.eq(1),
                    NextState("IDLE"),
                ],
            ),
        )

        pw_rem_col   = Signal(32)
        pw_cur_bytes = Signal(32)
        pw_cur_words = Signal(max(1, bits_for(act_total_words)))
        pw_next_col  = Signal(32)
        pw_col_end   = Signal()
        pw_row_end   = Signal()
        self.comb += [
            pw_rem_col.eq(self.row_bytes - ld_pw_col_off),
            pw_cur_bytes.eq(Mux(pw_rem_col > act_buf_bytes, Constant(act_buf_bytes, 32), pw_rem_col)),
            pw_cur_words.eq(pw_cur_bytes >> dma_shift),
            pw_next_col.eq(ld_pw_col_off + (ld_pw_words << dma_shift)),
            pw_col_end.eq(pw_next_col >= self.row_bytes),
            pw_row_end.eq(ld_pw_row == (pw_rows_r - 1)),
        ]

        ld_fsm.act("PW_CHECK_CHUNK",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(ld_pw_row >= pw_rows_r,
                clr_pw_ld.eq(1),
                NextState("IDLE"),
            ).Elif(~pw_chunk_ready,
                NextValue(ld_pw_words, pw_cur_words),
                NextValue(ld_buf,      0),
                NextState("PW_ISSUE_SRC1"),
            ),
        )

        ld_fsm.act("PW_ISSUE_SRC1",
            *act_issue_dma_cmd(
                self.rd_cmd,
                base      = ld_pw_in1_base + ld_pw_col_off,
                row_bytes = ld_pw_words << dma_shift,
                dma_err   = self.dma_err,
                on_ready  = [
                    NextValue(act_wr_cnt, 0),
                    NextState("PW_LOAD_SRC1"),
                ],
            ),
        )

        ld_fsm.act("PW_LOAD_SRC1",
            self.ld_rd_data_rdy.eq(1),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_data_valid,
                self.act_wr_en.eq(1),
                If(act_wr_cnt == (ld_pw_words - 1),
                    NextValue(ld_buf, 1),
                    NextState("PW_ISSUE_SRC2"),
                ).Else(
                    NextValue(act_wr_cnt, act_wr_cnt + 1),
                ),
            ),
        )

        ld_fsm.act("PW_ISSUE_SRC2",
            *act_issue_dma_cmd(
                self.rd_cmd,
                base      = ld_pw_in2_base + ld_pw_col_off,
                row_bytes = ld_pw_words << dma_shift,
                dma_err   = self.dma_err,
                on_ready  = [
                    NextValue(act_wr_cnt, 0),
                    NextState("PW_LOAD_SRC2"),
                ],
            ),
        )

        ld_fsm.act("PW_LOAD_SRC2",
            self.ld_rd_data_rdy.eq(1),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_data_valid,
                self.act_wr_en.eq(1),
                If(act_wr_cnt == (ld_pw_words - 1),
                    set_pw_chunk.eq(1),
                    NextValue(cp_pw_out_addr, ld_pw_out_base + ld_pw_col_off),
                    NextValue(cp_pw_words,    ld_pw_words),
                    NextValue(cp_pw_vecs,     ld_pw_words * chunks_per_dma),
                    NextValue(cp_pw_final,    pw_col_end & pw_row_end),
                    If(pw_col_end,
                        NextValue(ld_pw_col_off,  0),
                        NextValue(ld_pw_row,      ld_pw_row + 1),
                        NextValue(ld_pw_in1_base, ld_pw_in1_base + self.in_row_stride),
                        If(~bcast_lat,
                            NextValue(ld_pw_in2_base, ld_pw_in2_base + self.in2_stride),
                        ),
                        NextValue(ld_pw_out_base, ld_pw_out_base + self.out_row_stride),
                    ).Else(
                        NextValue(ld_pw_col_off, pw_next_col),
                    ),
                    NextState("PW_CHECK_CHUNK"),
                ).Else(
                    NextValue(act_wr_cnt, act_wr_cnt + 1),
                ),
            ),
        )

        # ------------------------------------------------------------------------------------------
        # B. Pointwise Compute / Stream Emitter FSM (`cp_fsm`: `PW_DRAIN` & `LUT_STREAM_RUN`)
        # ------------------------------------------------------------------------------------------
        cp_fsm.act("IDLE",
            If(self.start_op,
                NextValue(stream_word_valid, 0),
                NextValue(lut_pipe_valid,    0),
                NextValue(in_pw_drain_r,     0),
                If(is_add_op | is_mul_op,
                    NextState("PW_WAIT_CHUNK"),
                ).Elif(is_lut_op,
                    NextState("LUT_WAIT_RDY"),
                ),
            ),
        )

        cp_fsm.act("PW_WAIT_CHUNK",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(pw_chunk_ready,
                NextState("PW_ISSUE_WR"),
            ),
        )

        cp_fsm.act("PW_ISSUE_WR",
            *act_issue_dma_cmd(
                self.wr_cmd,
                base      = cp_pw_out_addr,
                row_bytes = cp_pw_words << dma_shift,
                dma_err   = self.dma_err,
                on_ready  = [
                    self.pack_clear_o.eq(1),
                    NextValue(pw_vec_idx,    0),
                    NextValue(pw_phase,      0),
                    NextValue(pw_feed_done,  0),
                    NextValue(in_pw_drain_r, 1),
                    NextState("PW_DRAIN"),
                ],
            ),
        )

        cp_fsm.act("PW_DRAIN",
            self.wr_stream_en_o.eq(1),
            If(self.dma_err,
                self.pack_clear_o.eq(1),
                NextValue(in_pw_drain_r, 0),
                NextState("IDLE"),
            ).Else(
                If(~pw_feed_done & self.dr0_ce_i,
                    If(is_add_lat & ~pw_phase,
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

                If(self.pack_last_done_i,
                    clr_pw_chunk.eq(1),
                    NextValue(in_pw_drain_r, 0),
                    If(cp_pw_final,
                        NextState("WAIT_WR_DONE"),
                    ).Else(
                        NextState("PW_WAIT_CHUNK"),
                    ),
                ),

                If(self.epi_source_valid_i & self.epi_out_ready_o,
                    self.pack_push_en_o.eq(1),
                    self.pack_push_last_o.eq(self.epi_source_last_i),
                ),
            ),
        )

        cp_fsm.act("LUT_WAIT_RDY",
            NextValue(stream_rem_beats, row_words_r * pw_rows_r),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(stream_rd_ready,
                NextState("LUT_ISSUE_WR"),
            ),
        )

        cp_fsm.act("LUT_ISSUE_WR",
            *act_issue_dma_cmd(
                self.wr_cmd,
                base       = self.out_base,
                row_bytes  = self.row_bytes,
                num_rows   = pw_rows_r,
                row_stride = self.out_row_stride,
                dma_err    = self.dma_err,
                on_ready   = [
                    self.pack_clear_o.eq(1),
                    NextValue(stream_word_valid, 0),
                    NextValue(stream_sub_idx,    0),
                    NextValue(lut_pipe_valid,    0),
                    NextState("LUT_STREAM_RUN"),
                ],
            ),
        )

        stream_sub_last = Signal()
        self.comb += stream_sub_last.eq(stream_sub_idx == (chunks_per_dma - 1))

        cp_fsm.act("LUT_STREAM_RUN",
            self.cp_rd_data_rdy.eq(~stream_word_valid),
            self.wr_stream_en_o.eq(1),
            If(self.dma_err,
                self.pack_clear_o.eq(1),
                NextValue(stream_word_valid, 0),
                NextValue(lut_pipe_valid,    0),
                NextState("IDLE"),
            ).Else(
                If(self.pack_last_done_i,
                    NextValue(lut_pipe_valid, 0),
                    NextState("WAIT_WR_DONE"),
                ),

                If(lut_pipe_valid & lut_sink_rdy,
                    self.pack_push_en_o.eq(1),
                    self.pack_push_last_o.eq(lut_pipe_last),
                    self.pack_use_lut_o.eq(1),
                ),

                If(~stream_word_valid,
                    If(lut_pipe_ce,
                        NextValue(lut_pipe_valid, 0),
                    ),
                    If(self.rd_data_valid & (stream_rem_beats != 0),
                        NextValue(stream_word_reg,   self.rd_data_bits),
                        NextValue(stream_word_last,  stream_rem_beats == 1),
                        NextValue(stream_rem_beats,  stream_rem_beats - 1),
                        NextValue(stream_sub_idx,    0),
                        NextValue(stream_word_valid, 1),
                    ),
                ).Elif(lut_pipe_ce,
                    NextValue(lut_pipe_valid, 1),
                    NextValue(lut_pipe_last,  stream_word_last & stream_sub_last),
                    If(stream_sub_last,
                        NextValue(stream_sub_idx,    0),
                        NextValue(stream_word_valid, 0),
                    ).Else(
                        NextValue(stream_sub_idx, stream_sub_idx + 1),
                    ),
                ),
            ),
        )

        cp_fsm.act("WAIT_WR_DONE",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.wr_done & ~pw_ld_active_r & ~self.main_ld_busy,
                self.done_pulse.eq(1),
                NextState("IDLE"),
            ),
        )

        self.comb += [
            self.rd_wait.eq(
                ld_fsm.ongoing("PW_LOAD_SRC1") |
                ld_fsm.ongoing("PW_LOAD_SRC2") |
                (cp_fsm.ongoing("LUT_STREAM_RUN") & ~stream_word_valid & (stream_rem_beats != 0))
            ),
            self.wr_wait.eq(cp_fsm.ongoing("WAIT_WR_DONE")),
        ]
