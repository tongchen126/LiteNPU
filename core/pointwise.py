#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Standalone streaming Pointwise sub-engine (`ELEMWISE_ADD`, `ELEMWISE_MUL`, `LUT_ACT`)."""

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream

from litenpu.common import (
    HWOpMode,
    HardwareConfig,
    align_up,
)
from litenpu.core.buffers import apply_small_sync_ram_style
from litenpu.core.subengine import (
    DMA_CMD_LAYOUT,
    act_issue_dma_cmd,
    drive_dma_cmd_1d,
    make_dma_cmd_layout,
)


# Standalone Pointwise Streaming Sub-Engine --------------------------------------------------------

class PointwiseEngine(LiteXModule):
    """Decoupled double-buffered streaming sub-engine (`ELEMWISE_ADD`, `ELEMWISE_MUL`, `LUT_ACT`).

    Uses true 2-slot ping-pong synchronous Block RAM (`Memory(dw, 2 * chunk_words, async_read=False)`)
    for both Source A (`pw_src1_mem`) and Source B (`pw_src2_mem`), overlapping `TensorDMA` burst
    prefetch of chunk `t + 1` (up to `cfg.pw_chunk_bytes` = `1024B` per slot, or fused multi-row 1D
    bursts when rows are contiguous!) with `RequantEpilogue` compute & `TensorDMA` writeback of
    chunk `t`.
    """
    def __init__(self, cfg: HardwareConfig, drain_lanes: int):
        tm              = cfg.tile_m
        dw              = cfg.dma_bus_width
        dma_bytes       = dw // 8
        dma_shift       = log2_int(dma_bytes)
        chunks_per_dma  = dma_bytes // drain_lanes
        pw_chunk_bytes  = max(dma_bytes, align_up(cfg.pw_chunk_bytes, dma_bytes))
        chunk_words_raw = max(2, pw_chunk_bytes // dma_bytes)
        half_bits       = max(4, bits_for(chunk_words_raw - 1))
        half_words      = 1 << half_bits
        chunk_max_bytes = half_words * dma_bytes
        mem_depth       = 2 * half_words
        effm_bits       = max(1, bits_for(tm))

        self.pw_chunk_bytes  = chunk_max_bytes
        self.pw_chunk_words  = half_words

        # DMA command endpoints & stream handshakes (routed onto Client 0 when `active_pw_op`).
        cmd_layout          = make_dma_cmd_layout(cfg.phys_addr_width)
        self.rd_cmd         = stream.Endpoint(cmd_layout, name="pw_rd_cmd")
        self.wr_cmd         = stream.Endpoint(cmd_layout, name="pw_wr_cmd")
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

        addr_bits = cfg.phys_addr_width

        # Configuration inputs wired from `TileEngine` CSRs & `EpilogueParamBuffer`.
        self.op_mode        = Signal(5)
        self.dtype_ok       = Signal()
        self.in_is_u8       = Signal()
        self.w_is_u8        = Signal()
        self.broadcast_in2  = Signal()
        self.spatial_im2col = Signal()
        self.m_ok           = Signal()
        self.start_effm     = Signal(effm_bits)
        self.in_base        = Signal(addr_bits)
        self.in2_base       = Signal(addr_bits)
        self.out_base       = Signal(addr_bits)
        self.in_onchip      = Signal()
        self.in2_onchip     = Signal()
        self.out_onchip     = Signal()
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

        # Legacy `ActivationPingPongBuffer` tie-off ports (unused; kept idle so `act_buf` mux stays clean).
        act_legacy_words = max(2, (tm * cfg.tile_k) // dma_bytes)
        act_legacy_bits  = max(1, bits_for(act_legacy_words - 1))
        self.act_wr_buf  = Signal()
        self.act_wr_adr  = Signal(act_legacy_bits)
        self.act_wr_en   = Signal()
        self.act_rd_adr  = Signal(act_legacy_bits)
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

        # Dedicated Vendor-Agnostic Ping-Pong Synchronous Block RAMs (`async_read=False`, `<= 2` ports):
        #   - `pw_src1_mem`: `[2 * half_words] x dw` (Ping slot `0`, Pong slot `1`)
        #   - `pw_src2_mem`: `[2 * half_words] x dw` (Ping slot `0`, Pong slot `1`, or cached broadcast row)
        src1_mem = apply_small_sync_ram_style(
            Memory(dw, mem_depth, name="pw_src1_mem"),
            cfg.small_ram_style,
        )
        src1_wr  = src1_mem.get_port(write_capable=True, mode=READ_FIRST)
        src1_rd  = src1_mem.get_port(async_read=False, has_re=True, mode=READ_FIRST)
        src2_mem = apply_small_sync_ram_style(
            Memory(dw, mem_depth, name="pw_src2_mem"),
            cfg.small_ram_style,
        )
        src2_wr  = src2_mem.get_port(write_capable=True, mode=READ_FIRST)
        src2_rd  = src2_mem.get_port(async_read=False, has_re=True, mode=READ_FIRST)
        self.specials += src1_mem, src1_wr, src1_rd, src2_mem, src2_wr, src2_rd

        is_add_op    = Signal()
        is_mul_op    = Signal()
        is_lut_op    = Signal()
        pw_k_aligned = Signal()
        pw_k_ok      = Signal()
        pw_rows      = Signal(16)
        pw_rows_ok   = Signal()
        contig_2d    = Signal()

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
            # Multi-row non-broadcast jobs with unit row strides (`stride == row_bytes`) coalesce
            # cleanly into a single contiguous 1D stream of `pw_rows * row_bytes` bytes!
            contig_2d.eq(
                ~self.broadcast_in2 &
                (pw_rows > 1) &
                (self.in_row_stride  == self.row_bytes) &
                (self.in2_stride     == self.row_bytes) &
                (self.out_row_stride == self.row_bytes)
            ),
            If(is_add_op | is_mul_op,
                self.cfg_ok.eq(pw_k_ok & pw_rows_ok & self.dtype_ok & ~self.spatial_im2col),
            ).Elif(is_lut_op,
                self.cfg_ok.eq(pw_k_ok & pw_rows_ok & ~self.spatial_im2col),
            ).Else(
                self.cfg_ok.eq(0),
            ),
        ]

        # Latched job parameters (captured on `start_op` to cut CSR fanout; `eff_rbytes_r`
        # multiplies registered `pw_rows_r * row_bytes_r` one cycle later on `prep_rbytes_en`).
        is_add_lat     = Signal(reset_less=True)
        is_lut_lat     = Signal(reset_less=True)
        bcast_lat      = Signal(reset_less=True)
        contig_lat     = Signal(reset_less=True)
        in1_u8_lat     = Signal(reset_less=True)
        in2_u8_lat     = Signal(reset_less=True)
        pw_rows_r      = Signal(16,             reset_less=True)
        row_bytes_r    = Signal(32,             reset_less=True)
        eff_rows_r     = Signal(16,             reset_less=True)
        eff_rbytes_r   = Signal(32,             reset_less=True)
        row_words_r    = Signal(32 - dma_shift, reset_less=True)
        bcast_fits_r   = Signal(reset_less=True)
        zp1_s9_r       = Signal((9, True),      reset_less=True)
        zp2_s9_r       = Signal((9, True),      reset_less=True)
        prep_rbytes_en = Signal()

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
        self.sync += [
            If(self.soft_reset | self.abort,
                prep_rbytes_en.eq(0),
            ).Elif(self.start_op,
                is_add_lat.eq(is_add_op),
                is_lut_lat.eq(is_lut_op),
                bcast_lat.eq(self.broadcast_in2),
                contig_lat.eq(contig_2d),
                in1_u8_lat.eq(self.in_is_u8),
                in2_u8_lat.eq(self.w_is_u8),
                pw_rows_r.eq(pw_rows),
                row_bytes_r.eq(self.row_bytes),
                eff_rows_r.eq(Mux(contig_2d, Constant(1, 16), pw_rows)),
                row_words_r.eq(self.row_bytes[dma_shift:32]),
                bcast_fits_r.eq(self.broadcast_in2 & (self.row_bytes <= chunk_max_bytes)),
                zp1_s9_r.eq(zp1_s9),
                zp2_s9_r.eq(zp2_s9),
                prep_rbytes_en.eq(1),
            ).Elif(prep_rbytes_en,
                prep_rbytes_en.eq(0),
                eff_rbytes_r.eq(Mux(contig_lat, pw_rows_r * row_bytes_r, row_bytes_r)),
            ),
        ]

        # Inter-FSM Ping-Pong Slot Handshake (`slot_rdy[0]` / `slot_rdy[1]`).
        pw_ld_active_r  = Signal()
        clr_pw_ld       = Signal()
        slot0_ready     = Signal()
        slot1_ready     = Signal()
        set_slot0       = Signal()
        set_slot1       = Signal()
        clr_slot0       = Signal()
        clr_slot1       = Signal()
        stream_rd_ready = Signal()
        set_stream_rd   = Signal()
        in_pw_drain_r   = Signal()

        word_cnt_bits = max(1, bits_for(half_words))
        vec_cnt_bits  = max(1, bits_for(half_words * chunks_per_dma))

        # Per-slot metadata latched by `ld_fsm` before asserting `set_slot{0,1}`.
        slot_out_addr  = [Signal(addr_bits,     name=f"pw_slot{s}_oadr",  reset_less=True) for s in range(2)]
        slot_words     = [Signal(word_cnt_bits, name=f"pw_slot{s}_words", reset_less=True) for s in range(2)]
        slot_vecs      = [Signal(vec_cnt_bits,  name=f"pw_slot{s}_vecs",  reset_less=True) for s in range(2)]
        slot_final     = [Signal(               name=f"pw_slot{s}_final", reset_less=True) for s in range(2)]
        slot_src2_zero = [Signal(               name=f"pw_slot{s}_s2z",   reset_less=True) for s in range(2)]

        # Loader-owned registers (`ld_fsm` exclusive `NextValue` ownership).
        ld_slot           = Signal()
        ld_src_sel        = Signal()
        wr_word_cnt       = Signal(half_bits)
        ld_pw_row         = Signal(16)
        ld_pw_col_off     = Signal(32)
        ld_pw_in1_base    = Signal(addr_bits, reset_less=True)
        ld_pw_in2_base    = Signal(addr_bits, reset_less=True)
        ld_pw_out_base    = Signal(addr_bits, reset_less=True)
        ld_pw_in1_onchip  = Signal(reset_less=True)
        ld_pw_in2_onchip  = Signal(reset_less=True)
        ld_pw_out_onchip  = Signal(reset_less=True)
        ld_pw_words       = Signal(word_cnt_bits)
        bcast_src2_done   = Signal()
        src2_cmd_pref     = Signal()

        # Compute/Stream-owned registers (`cp_fsm` exclusive `NextValue` ownership).
        cp_slot           = Signal()
        cp_cur_oadr       = Signal(addr_bits, reset_less=True)
        cp_out_base_lat   = Signal(addr_bits, reset_less=True)
        cp_out_onchip_lat = Signal(reset_less=True)
        cp_cur_words      = Signal(word_cnt_bits, reset_less=True)
        cp_cur_vecs       = Signal(vec_cnt_bits,  reset_less=True)
        cp_cur_final      = Signal(reset_less=True)
        cp_cur_s2_zero    = Signal(reset_less=True)
        sub_bits          = max(1, bits_for(max(1, chunks_per_dma - 1)))
        pw_vec_idx        = Signal(max(1, bits_for(max(1, half_words * chunks_per_dma - 1))))
        pw_word_idx       = Signal(half_bits)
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

        msb_flip_mask = Constant(int.from_bytes(b"\x80" * dma_bytes, "little"), dw)
        wr_dat_s1     = Signal(dw)
        wr_dat_s2     = Signal(dw)
        pw_wr_en_s1   = Signal()
        pw_wr_en_s2   = Signal()
        lut_sink_rdy  = Signal()
        lut_pipe_ce   = Signal()

        self.comb += [
            self.ld_busy.eq(pw_ld_active_r),
            wr_dat_s1.eq(Mux(in1_u8_lat, self.rd_data_bits ^ msb_flip_mask, self.rd_data_bits)),
            wr_dat_s2.eq(Mux(in2_u8_lat, self.rd_data_bits ^ msb_flip_mask, self.rd_data_bits)),
            src1_wr.adr.eq(Cat(wr_word_cnt, ld_slot)),
            src1_wr.dat_w.eq(wr_dat_s1),
            src1_wr.we.eq(pw_wr_en_s1),
            src2_wr.adr.eq(Cat(wr_word_cnt, Mux(bcast_fits_r, Constant(0, 1), ld_slot))),
            src2_wr.dat_w.eq(wr_dat_s2),
            src2_wr.we.eq(pw_wr_en_s2),
            src1_rd.adr.eq(Cat(pw_word_idx, cp_slot)),
            src1_rd.re.eq(self.dr0_ce_i),
            src2_rd.adr.eq(Cat(pw_word_idx, Mux(cp_cur_s2_zero, Constant(0, 1), cp_slot))),
            src2_rd.re.eq(self.dr0_ce_i),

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
                slot0_ready.eq(0),
                slot1_ready.eq(0),
                stream_rd_ready.eq(0),
            ).Else(
                If(self.ld_kick,
                    pw_ld_active_r.eq(1),
                ).Elif(clr_pw_ld,
                    pw_ld_active_r.eq(0),
                ),
                If(set_slot0,
                    slot0_ready.eq(1),
                ).Elif(clr_slot0,
                    slot0_ready.eq(0),
                ),
                If(set_slot1,
                    slot1_ready.eq(1),
                ).Elif(clr_slot1,
                    slot1_ready.eq(0),
                ),
                If(set_stream_rd,
                    stream_rd_ready.eq(1),
                ),
            ),
        ]

        # Pipelined Pointwise Arithmetic (`pw_s0 -> pw_s1 -> dr0`) + `LUT_ACT` Slicing.
        sub_sh = log2_int(chunks_per_dma) if chunks_per_dma > 1 else 0
        if chunks_per_dma == 1:
            self.comb += [
                pw_word_idx.eq(pw_vec_idx[:half_bits]),
                pw_sub_idx.eq(0),
            ]
        else:
            self.comb += [
                pw_word_idx.eq((pw_vec_idx >> sub_sh)[:half_bits]),
                pw_sub_idx.eq(pw_vec_idx[:sub_sh]),
            ]

        pw_src1_sub = Signal(drain_lanes * 8)
        pw_src2_sub = Signal(drain_lanes * 8)
        pw_sub_cases = {
            s_i: [
                pw_src1_sub.eq(src1_rd.dat_r[s_i * drain_lanes * 8 : (s_i + 1) * drain_lanes * 8]),
                pw_src2_sub.eq(src2_rd.dat_r[s_i * drain_lanes * 8 : (s_i + 1) * drain_lanes * 8]),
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
            Case(pw_s0_sub, pw_sub_cases),
            Case(stream_sub_idx, lut_sub_cases),
            pw_src_last.eq(
                (pw_vec_idx == (cp_cur_vecs - 1)) &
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
            ld_fsm.reset.eq(self.soft_reset | self.abort),
            cp_fsm.reset.eq(self.soft_reset | self.abort),
        ]

        # ------------------------------------------------------------------------------------------
        # A. Pointwise Loader FSM (`ld_fsm`: `STREAM_ISSUE_RD` & Ping-Pong `SRC1/SRC2` Chunks)
        # ------------------------------------------------------------------------------------------
        ld_slot_busy  = Signal()
        need_src2_dma = Signal()
        pw_rem_col    = Signal(32)
        pw_cur_bytes  = Signal(32)
        pw_cur_words  = Signal(word_cnt_bits)
        pw_next_col   = Signal(32)
        pw_col_end    = Signal()
        pw_row_end    = Signal()

        self.comb += [
            ld_slot_busy.eq(Mux(ld_slot, slot1_ready, slot0_ready)),
            need_src2_dma.eq(~(bcast_fits_r & bcast_src2_done)),
            pw_rem_col.eq(eff_rbytes_r - ld_pw_col_off),
            pw_cur_bytes.eq(Mux(pw_rem_col > chunk_max_bytes, Constant(chunk_max_bytes, 32), pw_rem_col)),
            pw_cur_words.eq((pw_cur_bytes >> dma_shift)[:word_cnt_bits]),
            pw_next_col.eq(ld_pw_col_off + (ld_pw_words << dma_shift)),
            pw_col_end.eq(pw_next_col >= eff_rbytes_r),
            pw_row_end.eq(ld_pw_row == (eff_rows_r - 1)),
        ]

        def _commit_ld_slot_and_advance() -> list:
            # `chunks_per_dma = 2^sub_sh` is elaboration-time power-of-two; use an exact
            # zero-low-bit concatenation shift instead of a hardware multiply.
            slot_vecs_expr = (
                ld_pw_words
                if chunks_per_dma == 1 else
                Cat(Constant(0, sub_sh), ld_pw_words)
            )
            return [
                If(ld_slot,
                    set_slot1.eq(1),
                    NextValue(slot_out_addr[1],  ld_pw_out_base + ld_pw_col_off),
                    NextValue(slot_words[1],     ld_pw_words),
                    NextValue(slot_vecs[1],      slot_vecs_expr),
                    NextValue(slot_final[1],     pw_col_end & pw_row_end),
                    NextValue(slot_src2_zero[1], bcast_fits_r),
                ).Else(
                    set_slot0.eq(1),
                    NextValue(slot_out_addr[0],  ld_pw_out_base + ld_pw_col_off),
                    NextValue(slot_words[0],     ld_pw_words),
                    NextValue(slot_vecs[0],      slot_vecs_expr),
                    NextValue(slot_final[0],     pw_col_end & pw_row_end),
                    NextValue(slot_src2_zero[0], bcast_fits_r),
                ),
                NextValue(ld_slot, ~ld_slot),
                If(bcast_fits_r,
                    NextValue(bcast_src2_done, 1),
                ),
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
            ]

        ld_fsm.act("IDLE",
            If(self.start_op,
                NextValue(ld_pw_row,        0),
                NextValue(ld_pw_col_off,    0),
                NextValue(ld_pw_in1_base,   self.in_base),
                NextValue(ld_pw_in2_base,   self.in2_base),
                NextValue(ld_pw_out_base,   self.out_base),
                NextValue(ld_pw_in1_onchip, self.in_onchip),
                NextValue(ld_pw_in2_onchip, self.in2_onchip),
                NextValue(ld_pw_out_onchip, self.out_onchip),
                NextValue(ld_slot,          0),
                NextValue(bcast_src2_done,  0),
                NextValue(src2_cmd_pref,    0),
            ),
            If(self.ld_kick,
                If(self.start_op | prep_rbytes_en,
                    NextState("PW_PREP"),
                ).Elif(is_lut_lat,
                    NextState("STREAM_ISSUE_RD"),
                ).Else(
                    NextState("PW_CHECK_CHUNK"),
                ),
            ),
        )

        ld_fsm.act("PW_PREP",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(~prep_rbytes_en,
                If(is_lut_lat,
                    NextState("STREAM_ISSUE_RD"),
                ).Else(
                    NextState("PW_CHECK_CHUNK"),
                ),
            ),
        )

        ld_fsm.act("STREAM_ISSUE_RD",
            *act_issue_dma_cmd(
                self.rd_cmd,
                base       = ld_pw_in1_base,
                row_bytes  = row_bytes_r,
                num_rows   = pw_rows_r,
                row_stride = self.in_row_stride,
                onchip     = ld_pw_in1_onchip,
                dma_err    = self.dma_err,
                on_ready   = [
                    set_stream_rd.eq(1),
                    clr_pw_ld.eq(1),
                    NextState("IDLE"),
                ],
            ),
        )

        ld_fsm.act("PW_CHECK_CHUNK",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(ld_pw_row >= eff_rows_r,
                clr_pw_ld.eq(1),
                NextState("IDLE"),
            ).Elif(~ld_slot_busy,
                NextValue(ld_pw_words,   pw_cur_words),
                NextValue(src2_cmd_pref, 0),
                NextState("PW_ISSUE_SRC1"),
            ),
        )

        ld_fsm.act("PW_ISSUE_SRC1",
            *act_issue_dma_cmd(
                self.rd_cmd,
                base      = ld_pw_in1_base + ld_pw_col_off,
                row_bytes = ld_pw_words << dma_shift,
                onchip    = ld_pw_in1_onchip,
                dma_err   = self.dma_err,
                on_ready  = [
                    NextValue(wr_word_cnt,   0),
                    NextValue(src2_cmd_pref, 0),
                    NextState("PW_LOAD_SRC1"),
                ],
            ),
        )

        ld_fsm.act("PW_LOAD_SRC1",
            self.ld_rd_data_rdy.eq(1),
            If(~self.dma_err & need_src2_dma & ~src2_cmd_pref,
                *drive_dma_cmd_1d(
                    self.rd_cmd,
                    ld_pw_in2_base + ld_pw_col_off,
                    ld_pw_words << dma_shift,
                    onchip=ld_pw_in2_onchip,
                ),
                If(self.rd_cmd.ready,
                    NextValue(src2_cmd_pref, 1),
                ),
            ),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_data_valid,
                pw_wr_en_s1.eq(1),
                If(wr_word_cnt == (ld_pw_words - 1),
                    If(~need_src2_dma,
                        *_commit_ld_slot_and_advance(),
                    ).Elif(src2_cmd_pref | self.rd_cmd.ready,
                        NextValue(wr_word_cnt, 0),
                        NextState("PW_LOAD_SRC2"),
                    ).Else(
                        NextState("PW_ISSUE_SRC2"),
                    ),
                ).Else(
                    NextValue(wr_word_cnt, wr_word_cnt + 1),
                ),
            ),
        )

        ld_fsm.act("PW_ISSUE_SRC2",
            *act_issue_dma_cmd(
                self.rd_cmd,
                base      = ld_pw_in2_base + ld_pw_col_off,
                row_bytes = ld_pw_words << dma_shift,
                onchip    = ld_pw_in2_onchip,
                dma_err   = self.dma_err,
                on_ready  = [
                    NextValue(wr_word_cnt, 0),
                    NextState("PW_LOAD_SRC2"),
                ],
            ),
        )

        ld_fsm.act("PW_LOAD_SRC2",
            self.ld_rd_data_rdy.eq(1),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_data_valid,
                pw_wr_en_s2.eq(1),
                If(wr_word_cnt == (ld_pw_words - 1),
                    *_commit_ld_slot_and_advance(),
                ).Else(
                    NextValue(wr_word_cnt, wr_word_cnt + 1),
                ),
            ),
        )

        # ------------------------------------------------------------------------------------------
        # B. Pointwise Compute / Stream Emitter FSM (`cp_fsm`: `PW_DRAIN` & `LUT_STREAM_RUN`)
        # ------------------------------------------------------------------------------------------
        cp_slot_rdy = Signal()
        self.comb += cp_slot_rdy.eq(Mux(cp_slot, slot1_ready, slot0_ready))

        cp_fsm.act("IDLE",
            If(self.start_op,
                NextValue(cp_slot,           0),
                NextValue(cp_out_base_lat,   self.out_base),
                NextValue(cp_out_onchip_lat, self.out_onchip),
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
            ).Elif(cp_slot_rdy,
                NextValue(cp_cur_oadr,    Mux(cp_slot, slot_out_addr[1],  slot_out_addr[0])),
                NextValue(cp_cur_words,   Mux(cp_slot, slot_words[1],     slot_words[0])),
                NextValue(cp_cur_vecs,    Mux(cp_slot, slot_vecs[1],      slot_vecs[0])),
                NextValue(cp_cur_final,   Mux(cp_slot, slot_final[1],     slot_final[0])),
                NextValue(cp_cur_s2_zero, Mux(cp_slot, slot_src2_zero[1], slot_src2_zero[0])),
                NextState("PW_ISSUE_WR"),
            ),
        )

        cp_fsm.act("PW_ISSUE_WR",
            *act_issue_dma_cmd(
                self.wr_cmd,
                base      = cp_cur_oadr,
                row_bytes = cp_cur_words << dma_shift,
                onchip    = cp_out_onchip_lat,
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
                        If(pw_vec_idx == (cp_cur_vecs - 1),
                            NextValue(pw_feed_done, 1),
                        ).Else(
                            NextValue(pw_vec_idx, pw_vec_idx + 1),
                        ),
                    ),
                ),

                If(self.pack_last_done_i,
                    If(cp_slot,
                        clr_slot1.eq(1),
                    ).Else(
                        clr_slot0.eq(1),
                    ),
                    NextValue(cp_slot,       ~cp_slot),
                    NextValue(in_pw_drain_r, 0),
                    If(cp_cur_final,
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
                base       = cp_out_base_lat,
                row_bytes  = row_bytes_r,
                num_rows   = pw_rows_r,
                row_stride = self.out_row_stride,
                onchip     = cp_out_onchip_lat,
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
        lut_can_refill  = Signal()
        self.comb += [
            stream_sub_last.eq(stream_sub_idx == (chunks_per_dma - 1)),
            lut_can_refill.eq(~stream_word_valid | (lut_pipe_ce & stream_sub_last)),
        ]

        cp_fsm.act("LUT_STREAM_RUN",
            self.cp_rd_data_rdy.eq(lut_can_refill & (stream_rem_beats != 0)),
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
                        NextValue(stream_sub_idx, 0),
                        If(self.rd_data_valid & (stream_rem_beats != 0),
                            NextValue(stream_word_reg,   self.rd_data_bits),
                            NextValue(stream_word_last,  stream_rem_beats == 1),
                            NextValue(stream_rem_beats,  stream_rem_beats - 1),
                            NextValue(stream_word_valid, 1),
                        ).Else(
                            NextValue(stream_word_valid, 0),
                        ),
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
                ((ld_fsm.ongoing("PW_LOAD_SRC1") | ld_fsm.ongoing("PW_LOAD_SRC2")) & ~in_pw_drain_r) |
                (cp_fsm.ongoing("LUT_STREAM_RUN") & ~stream_word_valid & (stream_rem_beats != 0))
            ),
            self.wr_wait.eq(cp_fsm.ongoing("WAIT_WR_DONE")),
        ]
