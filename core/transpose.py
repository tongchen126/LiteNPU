#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Modular on-chip `[TM, TN]` byte transpose & dynamic RHS BMM packer (`FEAT_TRANSFORMER`)."""

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream

from litexnn.common import HardwareConfig
from litexnn.core.subengine import (
    DMA_CMD_LAYOUT,
    act_issue_dma_cmd,
    make_dma_cmd_layout,
)


# On-Chip Tile Transpose & Dynamic BMM Packer Unit -------------------------------------------------

class TileTransposeUnit(LiteXModule):
    """Conflict-free diagonal-banked LUTRAM crossbar serving `BMM_DYN` and `TRANSPOSE_2D`.

    Instantiated inside `TileEngine` only when `HWFeature.TRANSFORMER` is enabled (`SEQ_TF`,
    `VIT`, `FULL`, or `CORE_BASE+TRANSFORMER`):
      1. `HWOpMode.BMM_DYN = 9` (`OpType.BATCHED_MATMUL`):
         Loads a dynamic activation sub-matrix `B` from `in2_base` (`in2_stride`), applying `^ 0x80`
         when `w_is_u8` and masking tail K (`>= spatial_cfg` when `spatial_cfg != 0`) and tail N
         (`>= tile_coord[7:0]` when `tile_coord[7:0] != 0`) to `zb_s8`. Supports both `A @ B`
         (`modifier_flag == 0`, `[TK, TN]` transposed on-chip) and `A @ B^T` (`modifier_flag == 1`,
         `[TN, TK]` transposed on write), streaming packed `w_tile` words directly into
         `TileEngine`'s ping-pong weight buffers for full 64-MAC `SIMDPEArray` execution.
      2. `HWOpMode.TRANSPOSE_2D = 8` (`OpType.TRANSPOSE_2D`):
         Executes 16B-aligned `[eff_m, eff_n] -> [eff_n, TM]` 2D block transpose in a single
         on-chip pass with strict AXI-Stream `wr_data` backpressure stability.

    Storage Architecture:
      - Stores `mat[r, c]` in diagonal distributed LUTRAM bank `b = (r + c) & (dim - 1)` at
        address `adr = r`, providing conflict-free single-cycle row writes, column writes, and
        transposed column reads in `< 1,000` LUTs (`0` BRAMs, `0` 2048-FF crossbar muxes).
    """
    def __init__(self, cfg: HardwareConfig):
        cfg.validate()
        dma_bytes = cfg.dma_bus_width // 8
        dma_shift = log2_int(dma_bytes)
        tm        = cfg.tile_m
        tn        = cfg.tile_n
        tk        = cfg.tile_k
        sk        = cfg.simd_k
        ln        = cfg.lanes_n
        dw        = cfg.dma_bus_width

        w_step_bits   = ln * sk * 8
        k_steps       = tk // sk
        n_groups      = tn // ln
        num_wsteps    = k_steps * n_groups
        w_total_words = (tn * tk) // dma_bytes
        if w_step_bits >= dw:
            beats_per_wstep = w_step_bits // dw
            w_bank_depth    = max(2, num_wsteps)
        else:
            beats_per_wstep = 1
            w_bank_depth    = max(2, w_total_words)

        w_bank_addr_bits = max(1, bits_for(w_bank_depth - 1))
        w_bank_sel_bits  = max(1, bits_for(max(1, beats_per_wstep - 1)))

        tn_words     = tn // dma_bytes
        tk_words     = tk // dma_bytes
        tr_supported = (tm >= dma_bytes) and ((tm % dma_bytes) == 0)
        tm_words     = (tm // dma_bytes) if tr_supported else 1
        chunks_pw    = dma_bytes // sk

        max_dim   = max(tm, tn, tk)
        dim_bits  = max(1, bits_for(max(2, max_dim) - 1))
        dim       = 1 << dim_bits
        dim_mask  = dim - 1

        effm_bits = max(1, bits_for(tm))
        effn_bits = max(1, bits_for(tn))
        effk_bits = max(1, bits_for(tk))

        self.cfg          = cfg
        self.tr_supported = tr_supported

        # Configuration & CSR inputs.
        self.modifier_flag  = Signal()
        self.w_is_u8        = Signal()
        addr_bits = cfg.phys_addr_width

        self.in_base        = Signal(addr_bits)
        self.out_base       = Signal(addr_bits)
        self.in_row_stride  = Signal(32)
        self.out_row_stride = Signal(32)
        self.in2_base       = Signal(addr_bits)
        self.in_onchip      = Signal()
        self.out_onchip     = Signal()
        self.in2_onchip     = Signal()
        self.in2_stride     = Signal(32)
        self.k_len          = Signal(32)
        self.spatial_cfg    = Signal(32)   # `BMM_DYN`: `k_valid` (`0` = full `k_len`).
        self.pad_zp_cfg     = Signal(32)   # `[15:8]=zb_raw`, `[7:0]=pad_byte`.
        self.tile_coord     = Signal(32)   # `[7:0]=n_valid` (`0` = full `TN`).
        self.eff_m          = Signal(effm_bits)
        self.m_ok           = Signal()

        # Combinational validation outputs (`cfg_ok` terms wired into `TileEngine`).
        self.bmm_cfg_ok = Signal()
        self.tr_cfg_ok  = Signal()

        # Mode 1 (`BMM_DYN` K-tile RHS loader into `w_tile_p{ld_buf}`).
        self.bmm_start = Signal()
        self.bmm_kt    = Signal(24)
        self.bmm_done  = Signal()
        self.w_wr_en   = Signal()
        self.w_wr_idx  = Signal(w_bank_addr_bits)
        self.w_wr_bank = Signal(w_bank_sel_bits)
        self.w_wr_data = Signal(dw)

        # Mode 2 (`TRANSPOSE_2D` `[eff_m, eff_n] -> [eff_n, TM]`).
        cmd_layout    = make_dma_cmd_layout(addr_bits)
        self.tr_start = Signal()
        self.tr_done  = Signal()
        self.wr_cmd   = stream.Endpoint(cmd_layout)
        self.wr_data  = stream.Endpoint([("data", dw)])

        # Shared DMA read & status ports.
        self.busy          = Signal()
        self.dma_err       = Signal()
        self.rd_stall      = Signal()
        self.wr_stall      = Signal()
        self.rd_cmd        = stream.Endpoint(cmd_layout)
        self.rd_data_valid = Signal()
        self.rd_data_data  = Signal(dw)
        self.rd_data_ready = Signal()

        # # #

        # Configuration Validation (`bmm_cfg_ok` & `tr_cfg_ok`) ------------------------------------
        req_n       = Signal(8)
        n_ok        = Signal()
        start_effn  = Signal(effn_bits)
        in_str_ok   = Signal()
        out_str_ok  = Signal()
        b_str_align = Signal()
        b_min_str   = Signal(32)
        k_val_ok    = Signal()

        self.comb += [
            req_n.eq(self.tile_coord[0:8]),
            n_ok.eq(req_n <= tn),
            start_effn.eq(Mux(req_n == 0, Constant(tn, effn_bits), req_n[:effn_bits])),
            in_str_ok.eq(1 if dma_shift == 0 else (self.in_row_stride[0:dma_shift] == 0)),
            out_str_ok.eq(1 if dma_shift == 0 else (self.out_row_stride[0:dma_shift] == 0)),
            b_str_align.eq(1 if dma_shift == 0 else (self.in2_stride[0:dma_shift] == 0)),
            b_min_str.eq(Mux(self.modifier_flag, Constant(tk, 32), Constant(tn, 32))),
            k_val_ok.eq((self.spatial_cfg == 0) | (self.spatial_cfg <= self.k_len)),
            self.bmm_cfg_ok.eq(
                n_ok & b_str_align & (self.in2_stride >= b_min_str) & k_val_ok
            ),
        ]
        if tr_supported:
            self.comb += self.tr_cfg_ok.eq(
                self.m_ok & n_ok &
                in_str_ok & (self.in_row_stride >= tn) &
                out_str_ok & (self.out_row_stride >= tm)
            )
        else:
            self.comb += self.tr_cfg_ok.eq(0)

        # Zero-point & MSB-flip helpers (latched in `IDLE` to isolate CSR fanout).
        msb_flip_mask = Constant(int.from_bytes(b"\x80" * dma_bytes, "little"), dw)
        zb_raw        = Signal(8)
        zb_s8_b       = Signal(8)
        tr_fill_b     = Signal(8)
        mod_flag_lat  = Signal(reset_less=True)
        w_is_u8_lat   = Signal(reset_less=True)
        zb_s8_lat     = Signal(8, reset_less=True)
        tr_fill_lat   = Signal(8, reset_less=True)
        rd_word_w_s8  = Signal(dw)
        self.comb += [
            zb_raw.eq(self.pad_zp_cfg[8:16]),
            zb_s8_b.eq(Mux(self.w_is_u8, zb_raw ^ 0x80, zb_raw)),
            tr_fill_b.eq(self.pad_zp_cfg[0:8]),
            rd_word_w_s8.eq(Mux(w_is_u8_lat, self.rd_data_data ^ msb_flip_mask, self.rd_data_data)),
        ]

        # Diagonal-Banked Distributed LUTRAM Crossbar (`dim` x `Memory(8, dim)`) -------------------
        bank_wrs = []
        bank_rds = []
        for b in range(dim):
            b_mem = Memory(8, dim, name=f"tr_diag_b{b}")
            b_wr  = b_mem.get_port(write_capable=True)
            b_rd  = b_mem.get_port(async_read=True)
            self.specials += b_mem, b_wr, b_rd
            bank_wrs.append(b_wr)
            bank_rds.append(b_rd)

        # Compute K-tile valid depth `cur_eff_k` (`0 .. TK`) for `BMM_DYN`.
        tk_shift   = log2_int(tk)
        k_base_off = Signal(32)
        cur_eff_k  = Signal(effk_bits)
        self.comb += [
            k_base_off.eq(self.bmm_kt << tk_shift),
            If((self.spatial_cfg == 0) | (self.spatial_cfg >= (k_base_off + tk)),
                cur_eff_k.eq(tk),
            ).Elif(self.spatial_cfg <= k_base_off,
                cur_eff_k.eq(0),
            ).Else(
                cur_eff_k.eq((self.spatial_cfg - k_base_off)[:effk_bits]),
            ),
        ]

        # FSM Registers (exclusively owned by `self.fsm`) ------------------------------------------
        is_bmm_mode   = Signal()
        eff_m_lat     = Signal(effm_bits)
        eff_n_lat     = Signal(effn_bits)
        eff_k_lat     = Signal(effk_bits)
        k_base_lat      = Signal(32)
        in_base_lat     = Signal(addr_bits, reset_less=True)
        out_base_lat    = Signal(addr_bits, reset_less=True)
        in2_base_lat    = Signal(addr_bits, reset_less=True)
        in_onchip_lat   = Signal(reset_less=True)
        out_onchip_lat  = Signal(reset_less=True)
        in2_onchip_lat  = Signal(reset_less=True)
        in2_stride_lat  = Signal(32, reset_less=True)
        bmm_prod_lo     = Signal(32, reset_less=True)
        bmm_prod_hl     = Signal(16, reset_less=True)
        bmm_prod_lh     = Signal(16, reset_less=True)
        bmm_base_prod   = Signal(32, reset_less=True)
        bmm_rd_base_r   = Signal(addr_bits, reset_less=True)
        clr_idx       = Signal(dim_bits)
        rd_row_cnt    = Signal(dim_bits)
        rd_word_cnt   = Signal(max(1, bits_for(max(1, tn_words, tk_words) - 1)))

        pack_ks_cnt   = Signal(max(1, bits_for(max(1, k_steps - 1))))
        pack_n_cnt    = Signal(max(1, bits_for(max(1, tn - 1))))
        pack_sub_cnt  = Signal(max(1, bits_for(max(1, chunks_pw - 1))))
        pack_word_cnt = Signal(max(1, bits_for(max(1, w_total_words - 1))))
        pack_stage    = [
            Signal(sk * 8, name=f"tr_pack_st{i}", reset_less=True)
            for i in range(max(1, chunks_pw - 1))
        ]

        emit_n_cnt    = Signal(max(1, bits_for(max(1, tn - 1))))
        emit_w_cnt    = Signal(max(1, bits_for(max(1, tm_words - 1))))
        wr_valid_reg  = Signal()
        wr_last_reg   = Signal()
        wr_data_reg   = Signal(dw, reset_less=True)

        self.comb += [
            self.wr_data.valid.eq(wr_valid_reg),
            self.wr_data.data.eq(wr_data_reg),
            self.wr_data.last.eq(wr_last_reg),
        ]

        # Diagonal LUTRAM Write Port Muxing (`CLEAR`, `ROW_WR`, `COL_WR`) --------------------------
        mat_clr_en    = Signal()
        mat_row_wr_en = Signal()
        mat_col_wr_en = Signal()
        fill_byte_cur = Signal(8)
        in_beat_cur   = Signal(dw)
        row_col_lim   = Signal(max(effn_bits, effk_bits) + 1)
        beat_bytes    = [in_beat_cur[8 * j : 8 * (j + 1)] for j in range(dma_bytes)]

        self.comb += [
            fill_byte_cur.eq(Mux(is_bmm_mode, zb_s8_lat, tr_fill_lat)),
            in_beat_cur.eq(Mux(is_bmm_mode, rd_word_w_s8, self.rd_data_data)),
            row_col_lim.eq(Mux(mat_col_wr_en, eff_k_lat, eff_n_lat)),
        ]

        for b in range(dim):
            idx_b   = Signal(dim_bits, name=f"tr_widx_b{b}")
            beat_b  = Signal(8,        name=f"tr_wbeat_b{b}")
            dat_b   = Signal(8,        name=f"tr_wdat_b{b}")
            word_ok = Signal(          name=f"tr_wwok_b{b}")
            bound_r = Signal(          name=f"tr_wbnd_r_b{b}")
            bound_c = Signal(          name=f"tr_wbnd_c_b{b}")

            if dma_bytes == 1:
                self.comb += beat_b.eq(beat_bytes[0])
            else:
                low_sel = idx_b[0:dma_shift]
                b_cases = {j: beat_b.eq(beat_bytes[j]) for j in range(dma_bytes)}
                b_cases["default"] = beat_b.eq(0)
                self.comb += Case(low_sel, b_cases)

            if dim <= dma_bytes:
                self.comb += word_ok.eq(rd_word_cnt == 0)
            else:
                self.comb += word_ok.eq(idx_b[dma_shift:dim_bits] == rd_word_cnt)

            self.comb += [
                idx_b.eq((Constant(b, dim_bits) - rd_row_cnt) & Constant(dim_mask, dim_bits)),
                dat_b.eq(Mux(idx_b < row_col_lim, beat_b, fill_byte_cur)),
                bound_r.eq(idx_b < tn),
                bound_c.eq(idx_b < tk),
                If(mat_clr_en,
                    bank_wrs[b].adr.eq(clr_idx),
                    bank_wrs[b].dat_w.eq(fill_byte_cur),
                    bank_wrs[b].we.eq(1),
                ).Elif(mat_col_wr_en,
                    bank_wrs[b].adr.eq(idx_b),
                    bank_wrs[b].dat_w.eq(dat_b),
                    bank_wrs[b].we.eq(word_ok & bound_c),
                ).Else(
                    bank_wrs[b].adr.eq(rd_row_cnt),
                    bank_wrs[b].dat_w.eq(dat_b),
                    bank_wrs[b].we.eq(mat_row_wr_en & word_ok & bound_r),
                ),
            ]

        # Diagonal LUTRAM Column-Read Port Muxing (`mat[0..dim-1, col_sel]`) -----------------------
        col_sel       = Signal(dim_bits)
        col_read_rows = [Signal(8, name=f"tr_crd_r{r}") for r in range(dim)]
        self.comb += col_sel.eq(Mux(is_bmm_mode, pack_n_cnt, emit_n_cnt))

        for b in range(dim):
            self.comb += bank_rds[b].adr.eq(
                (Constant(b, dim_bits) - col_sel) & Constant(dim_mask, dim_bits)
            )
        for r in range(dim):
            r_sel = Signal(dim_bits, name=f"tr_rsel_r{r}")
            r_cases = {b: col_read_rows[r].eq(bank_rds[b].dat_r) for b in range(dim)}
            r_cases["default"] = col_read_rows[r].eq(0)
            self.comb += [
                r_sel.eq((Constant(r, dim_bits) + col_sel) & Constant(dim_mask, dim_bits)),
                Case(r_sel, r_cases),
            ]

        col_read_vec = Signal(dim * 8)
        self.comb += col_read_vec.eq(Cat(*col_read_rows))

        # `BMM_PACK_W` Output Slice & Bank Address Mapping -----------------------------------------
        ks_slice = Signal(sk * 8)
        ks_cases = {
            ks_i: ks_slice.eq(col_read_vec[ks_i * sk * 8 : (ks_i + 1) * sk * 8])
            for ks_i in range(k_steps)
        }
        ks_cases["default"] = ks_slice.eq(0)
        self.comb += Case(pack_ks_cnt, ks_cases)

        w_idx_cases = {
            pw_i: [
                self.w_wr_idx.eq(pw_i // beats_per_wstep),
                self.w_wr_bank.eq(pw_i % beats_per_wstep),
            ]
            for pw_i in range(w_total_words)
        }
        w_idx_cases["default"] = [self.w_wr_idx.eq(0), self.w_wr_bank.eq(0)]
        self.comb += Case(pack_word_cnt, w_idx_cases)
        if chunks_pw == 1:
            self.comb += self.w_wr_data.eq(ks_slice)
        else:
            self.comb += self.w_wr_data.eq(Cat(*pack_stage[:chunks_pw - 1], ks_slice))

        # `TRANSPOSE_2D` Output Word Slice (`mat[0..TM-1, emit_n_cnt]`) ----------------------------
        tr_out_word = Signal(dw)
        if tr_supported:
            if tm_words == 1:
                self.comb += tr_out_word.eq(col_read_vec[0 : tm * 8])
            else:
                tr_w_cases = {
                    w_i: tr_out_word.eq(col_read_vec[w_i * dw : (w_i + 1) * dw])
                    for w_i in range(tm_words)
                }
                tr_w_cases["default"] = tr_out_word.eq(0)
                self.comb += Case(emit_w_cnt, tr_w_cases)
        else:
            self.comb += tr_out_word.eq(0)

        # Single-FSM Control -----------------------------------------------------------------------
        self.fsm = fsm = FSM(reset_state="IDLE")
        self.comb += self.busy.eq(~fsm.ongoing("IDLE"))

        fsm.act("IDLE",
            If(self.bmm_start,
                NextValue(is_bmm_mode,    1),
                NextValue(mod_flag_lat,   self.modifier_flag),
                NextValue(w_is_u8_lat,    self.w_is_u8),
                NextValue(zb_s8_lat,      zb_s8_b),
                NextValue(tr_fill_lat,    tr_fill_b),
                NextValue(eff_n_lat,      start_effn),
                NextValue(eff_k_lat,      cur_eff_k),
                NextValue(k_base_lat,     k_base_off),
                NextValue(in2_base_lat,   self.in2_base),
                NextValue(in2_onchip_lat, self.in2_onchip),
                NextValue(in2_stride_lat, self.in2_stride),
                NextValue(clr_idx,        0),
                NextState("CLEAR_MAT"),
            ).Elif(self.tr_start & (1 if tr_supported else 0),
                NextValue(is_bmm_mode,    0),
                NextValue(mod_flag_lat,   0),
                NextValue(w_is_u8_lat,    self.w_is_u8),
                NextValue(zb_s8_lat,      zb_s8_b),
                NextValue(tr_fill_lat,    tr_fill_b),
                NextValue(eff_m_lat,      self.eff_m),
                NextValue(eff_n_lat,      start_effn),
                NextValue(in_base_lat,    self.in_base),
                NextValue(out_base_lat,   self.out_base),
                NextValue(in_onchip_lat,  self.in_onchip),
                NextValue(out_onchip_lat, self.out_onchip),
                NextValue(wr_valid_reg, 0),
                NextValue(wr_last_reg,  0),
                NextValue(clr_idx,      0),
                NextState("CLEAR_MAT"),
            ),
        )

        fsm.act("CLEAR_MAT",
            mat_clr_en.eq(1),
            NextValue(bmm_prod_lo,   k_base_lat[0:16] * in2_stride_lat[0:16]),
            NextValue(bmm_prod_hl,   (k_base_lat[0:16] * in2_stride_lat[16:32])[0:16]),
            NextValue(bmm_prod_lh,   (k_base_lat[16:32] * in2_stride_lat[0:16])[0:16]),
            NextValue(bmm_base_prod, bmm_prod_lo + Cat(Constant(0, 16), (bmm_prod_hl + bmm_prod_lh)[0:16])),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(clr_idx == (dim - 1),
                If(is_bmm_mode,
                    NextValue(
                        bmm_rd_base_r,
                        Mux(
                            mod_flag_lat,
                            in2_base_lat + k_base_lat,
                            in2_base_lat + bmm_base_prod,
                        ),
                    ),
                    If(eff_k_lat == 0,
                        NextValue(pack_ks_cnt,   0),
                        NextValue(pack_n_cnt,    0),
                        NextValue(pack_sub_cnt,  0),
                        NextValue(pack_word_cnt, 0),
                        NextState("BMM_PACK_W"),
                    ).Else(
                        NextState("BMM_ISSUE_RD"),
                    ),
                ).Else(
                    NextState("TR_ISSUE_RD"),
                ),
            ).Else(
                NextValue(clr_idx, clr_idx + 1),
            ),
        )

        # 1. `BMM_DYN` RHS Tile Read & Pack States -------------------------------------------------
        bmm_rd_bytes = Signal(32)
        bmm_rd_rows  = Signal(16)
        bmm_rd_words = Signal(max(1, bits_for(max(tn_words, tk_words))))
        self.comb += [
            bmm_rd_bytes.eq(Mux(mod_flag_lat, Constant(tk, 32), Constant(tn, 32))),
            bmm_rd_rows.eq(Mux(mod_flag_lat, eff_n_lat, eff_k_lat)),
            bmm_rd_words.eq(
                Mux(
                    mod_flag_lat,
                    Constant(tk_words, bmm_rd_words.nbits),
                    Constant(tn_words, bmm_rd_words.nbits),
                )
            ),
        ]

        fsm.act("BMM_ISSUE_RD",
            *act_issue_dma_cmd(
                self.rd_cmd,
                base       = bmm_rd_base_r,
                row_bytes  = bmm_rd_bytes,
                num_rows   = bmm_rd_rows,
                row_stride = self.in2_stride,
                onchip     = in2_onchip_lat,
                dma_err    = self.dma_err,
                on_ready   = [
                    NextValue(rd_row_cnt,  0),
                    NextValue(rd_word_cnt, 0),
                    NextState("BMM_LOAD_RD"),
                ],
            ),
        )

        fsm.act("BMM_LOAD_RD",
            self.rd_data_ready.eq(1),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_data_valid,
                If(mod_flag_lat,
                    mat_col_wr_en.eq(1),
                ).Else(
                    mat_row_wr_en.eq(1),
                ),
                If(rd_word_cnt == (bmm_rd_words - 1),
                    NextValue(rd_word_cnt, 0),
                    If(rd_row_cnt == (bmm_rd_rows - 1),
                        NextValue(pack_ks_cnt,   0),
                        NextValue(pack_n_cnt,    0),
                        NextValue(pack_sub_cnt,  0),
                        NextValue(pack_word_cnt, 0),
                        NextState("BMM_PACK_W"),
                    ).Else(
                        NextValue(rd_row_cnt, rd_row_cnt + 1),
                    ),
                ).Else(
                    NextValue(rd_word_cnt, rd_word_cnt + 1),
                ),
            ),
        )

        pack_stage_cases = {
            s_i: NextValue(pack_stage[s_i], ks_slice)
            for s_i in range(max(0, chunks_pw - 1))
        }

        fsm.act("BMM_PACK_W",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                If(pack_sub_cnt == (chunks_pw - 1),
                    self.w_wr_en.eq(1),
                    NextValue(pack_sub_cnt, 0),
                    If(pack_word_cnt == (w_total_words - 1),
                        self.bmm_done.eq(1),
                        NextState("IDLE"),
                    ).Else(
                        NextValue(pack_word_cnt, pack_word_cnt + 1),
                    ),
                ).Else(
                    Case(pack_sub_cnt, pack_stage_cases),
                    NextValue(pack_sub_cnt, pack_sub_cnt + 1),
                ),
                If(pack_n_cnt == (tn - 1),
                    NextValue(pack_n_cnt, 0),
                    If(pack_ks_cnt != (k_steps - 1),
                        NextValue(pack_ks_cnt, pack_ks_cnt + 1),
                    ),
                ).Else(
                    NextValue(pack_n_cnt, pack_n_cnt + 1),
                ),
            ),
        )

        # 2. `TRANSPOSE_2D` `[eff_m, eff_n] -> [eff_n, TM]` Read & Write States --------------------
        fsm.act("TR_ISSUE_RD",
            *act_issue_dma_cmd(
                self.rd_cmd,
                base       = in_base_lat,
                row_bytes  = tn,
                num_rows   = eff_m_lat,
                row_stride = self.in_row_stride,
                onchip     = in_onchip_lat,
                dma_err    = self.dma_err,
                on_ready   = [
                    NextValue(rd_row_cnt,  0),
                    NextValue(rd_word_cnt, 0),
                    NextState("TR_LOAD_RD"),
                ],
            ),
        )

        fsm.act("TR_LOAD_RD",
            self.rd_data_ready.eq(1),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_data_valid,
                mat_row_wr_en.eq(1),
                If(rd_word_cnt == (tn_words - 1),
                    NextValue(rd_word_cnt, 0),
                    If(rd_row_cnt == (eff_m_lat - 1),
                        NextState("TR_ISSUE_WR"),
                    ).Else(
                        NextValue(rd_row_cnt, rd_row_cnt + 1),
                    ),
                ).Else(
                    NextValue(rd_word_cnt, rd_word_cnt + 1),
                ),
            ),
        )

        fsm.act("TR_ISSUE_WR",
            *act_issue_dma_cmd(
                self.wr_cmd,
                base       = out_base_lat,
                row_bytes  = tm,
                num_rows   = eff_n_lat,
                row_stride = self.out_row_stride,
                onchip     = out_onchip_lat,
                dma_err    = self.dma_err,
                on_ready   = [
                    NextValue(emit_n_cnt,   0),
                    NextValue(emit_w_cnt,   0),
                    NextValue(wr_valid_reg, 0),
                    NextValue(wr_last_reg,  0),
                    NextState("TR_EMIT"),
                ],
            ),
        )

        is_last_tr_beat = Signal()
        self.comb += is_last_tr_beat.eq(
            (emit_n_cnt == (eff_n_lat - 1)) & (emit_w_cnt == (tm_words - 1))
        )

        fsm.act("TR_EMIT",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Elif(wr_valid_reg,
                If(self.wr_data.ready,
                    NextValue(wr_valid_reg, 0),
                    If(wr_last_reg,
                        self.tr_done.eq(1),
                        NextState("IDLE"),
                    ),
                ),
            ).Else(
                NextValue(wr_data_reg,  tr_out_word),
                NextValue(wr_valid_reg, 1),
                NextValue(wr_last_reg,  is_last_tr_beat),
                If(~is_last_tr_beat,
                    If(emit_w_cnt == (tm_words - 1),
                        NextValue(emit_w_cnt, 0),
                        NextValue(emit_n_cnt, emit_n_cnt + 1),
                    ).Else(
                        NextValue(emit_w_cnt, emit_w_cnt + 1),
                    ),
                ),
            ),
        )

        # Stall Telemetry --------------------------------------------------------------------------
        rd_wait = fsm.ongoing("BMM_LOAD_RD") | fsm.ongoing("TR_LOAD_RD")
        self.comb += [
            self.rd_stall.eq(
                (self.rd_cmd.valid & ~self.rd_cmd.ready) |
                (rd_wait & ~self.rd_data_valid)
            ),
            self.wr_stall.eq(
                (self.wr_cmd.valid & ~self.wr_cmd.ready) |
                (self.wr_data.valid & ~self.wr_data.ready)
            ),
        ]
