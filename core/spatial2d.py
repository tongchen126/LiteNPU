#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Modular 2D spatial sliding-window unit (`FEAT_SPATIAL2D`: on-the-fly im2col, DWConv & Pooling)."""

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream

from litexnn.common import (
    DType,
    HWOpMode,
    SPATIAL_AUX_EXCLUDE_PAD,
    SPATIAL_AUX_GLOBAL_POOL,
    SPATIAL_AUX_POOL_BYPASS,
    HardwareConfig,
)
from litexnn.core.subengine import DMA_CMD_LAYOUT


# 2D Spatial Sliding-Window Building Block ---------------------------------------------------------

class Spatial2DUnit(LiteXModule):
    """Unified 2D sliding-window coordinate generator, zero-pad loader & DWConv/Pool reducer.

    Instantiated inside `TileEngine` only when `HWFeature.SPATIAL2D` is enabled (`CNN`, `VIT`, `FULL`).
    Shares 100% of `TileEngine`'s expensive arithmetic & memory resources:
      1. `GEMM` + `spatial_im2col == 1` (**A3**):
         Generates 2D sliding-window coordinates `(ih, iw)` on-the-fly for output rows `r = 0..eff_m-1`
         using incremental `(oh, ow)` counters (`0` hardware dividers!) and writes `TK`-byte channel
         blocks directly into `act_tile_mem_p{0,1}`. Out-of-bounds pixels synthesize `in_zp` in 1
         clock cycle with zero DDR read traffic, feeding `SIMDPEArray -> TileAccumulator -> Epilogue`.
      2. `DW_CONV` (`HWOpMode.DW_CONV = 1`, **B2**):
         Performs channel-wise 2D convolution over `[eff_m, TN]` output tiles (`8x8 -> 16b` signed
         multiply + `- w_zp * row_sum_x` asymmetric zero-point compensation), writing INT32 sums
         into the shared `TileAccumulator` for lockstep 8-lane `RequantEpilogue (+ FUSED_LUT)` drain.
      3. `MAXPOOL` (`HWOpMode.MAXPOOL = 2`) & `AVGPOOL` (`HWOpMode.AVGPOOL = 3`, incl. `GLOBAL_AVGPOOL`, **A2**):
         Computes channel-wise max or sum over arbitrary 2D windows (including `count_include_pad=0`
         border division via exact signed 64-bit sequential restoring divider) into `TileAccumulator`
         and drains through `8x RequantEpilogue (+ FUSED_LUT)` or direct clamp bypass.

    Vivado `xsim` & Timing Discipline:
      - Strict single-FSM `NextValue` register ownership (`fsm` inside `Spatial2DUnit`).
      - Zero combinational `ready <- valid` paths and zero cross-FSM combinational loops.
    """
    def __init__(self, cfg: HardwareConfig):
        cfg.validate()
        dma_bytes   = cfg.dma_bus_width // 8
        dma_shift   = log2_int(dma_bytes)
        tm          = cfg.tile_m
        tn          = cfg.tile_n
        tk          = cfg.tile_k
        ln          = cfg.lanes_n
        dw          = cfg.dma_bus_width
        n_groups    = tn // ln

        act_row_words   = tk // dma_bytes
        act_total_words = (tm * tk) // dma_bytes
        act_addr_bits   = max(1, bits_for(max(2, act_total_words) - 1))
        tn_words        = tn // dma_bytes
        m_bits          = max(1, bits_for(tm - 1))
        effm_bits       = max(1, bits_for(tm))
        ng_bits         = max(1, bits_for(n_groups - 1))

        self.cfg = cfg

        # Configuration & CSR inputs.
        self.op_mode        = Signal(5)
        self.spatial_im2col = Signal()
        self.accum_init     = Signal()
        self.asym_w_zp      = Signal()
        self.in_is_u8       = Signal()
        self.w_is_u8        = Signal()
        self.out_is_u8      = Signal()

        self.in_base        = Signal(32)
        self.weight_base    = Signal(32)
        self.in_row_stride  = Signal(32)   # Input pixel channel byte stride (`C_stride`, 16B-aligned).
        self.k_len          = Signal(32)   # `Kh * Kw * C_k_pad` (`spatial_im2col`) or `C_k_pad` (`DW`/`Pool`).
        self.in2_base       = Signal(32)   # `[31:16] = ow_start`, `[15:0] = oh_start` (`in2_stride`[31:16] unused? No: see `out_w_cfg`).
        self.out_w_cfg      = Signal(16)   # Logical `out_w` (`>= 1`).
        self.oh_start_cfg   = Signal(16)   # Starting `oh` of row `0` in this tile.
        self.ow_start_cfg   = Signal(16)   # Starting `ow` of row `0` in this tile (`< out_w`).
        self.spatial_cfg    = Signal(32)   # `[31:16] = in_h`, `[15:0] = in_w`.
        self.window_cfg     = Signal(32)   # `[31:28]=kh, [27:24]=kw, [23:20]=sh, [19:16]=sw, [15:12]=dh, [11:8]=dw, [7:0]=aux`.
        self.pad_zp_cfg     = Signal(32)   # `[31:24]=pad_t, [23:16]=pad_l, [15:8]=w_zp, [7:0]=in_zp`.
        self.eff_m          = Signal(effm_bits)

        # Validation outputs (`cfg_ok` terms wired into `TileEngine`).
        self.im2col_cfg_ok  = Signal()
        self.dw_pool_cfg_ok = Signal()
        self.pool_bypass_o  = Signal()

        # Mode 1 (`GEMM + spatial_im2col`): single K-tile (`eff_m x TK`) loader handshake.
        self.im2col_start   = Signal()
        self.im2col_kt      = Signal(24)   # Current K-tile index `0 .. (k_len // TK) - 1`.
        self.im2col_done    = Signal()
        self.act_wr_en      = Signal()
        self.act_wr_adr     = Signal(act_addr_bits)
        self.act_wr_dat     = Signal(dw)   # Already `^ 0x80` if `in_is_u8`!

        # Mode 2 (`DW_CONV` / `MAXPOOL` / `AVGPOOL`): full window reduction into `TileAccumulator`.
        self.reduce_start   = Signal()
        self.reduce_done    = Signal()
        self.busy           = Signal()
        self.dma_err        = Signal()

        # DMA read command / data interface (connects to `main_rd_cmd` / `main_rd_data` when active).
        self.rd_cmd         = stream.Endpoint(DMA_CMD_LAYOUT)
        self.rd_data_valid  = Signal()
        self.rd_data_data   = Signal(dw)
        self.rd_data_ready  = Signal()
        self.rd_stall       = Signal()

        # Shared `TileAccumulator` write port & `row_sum_x` output (for `DW_CONV` + `asym_w_zp`).
        self.acc_valid      = Signal()
        self.acc_init       = Signal()
        self.acc_m          = Signal(m_bits)
        self.acc_ng         = Signal(ng_bits)
        self.acc_sums       = [Signal((32, True), name=f"sp_sum_l{l}") for l in range(ln)]

        self.row_sum_m_sel  = Signal(m_bits)
        self.row_sum_rd_val = Signal((32, True))

        # # #

        # Unpack spatial & window fields.
        in_h_u16    = Signal(16)
        in_w_u16    = Signal(16)
        win_kh4     = Signal(4)
        win_kw4     = Signal(4)
        win_sh4     = Signal(4)
        win_sw4     = Signal(4)
        win_dh4     = Signal(4)
        win_dw4     = Signal(4)
        aux_mode    = Signal(8)
        is_global   = Signal()
        excl_pad    = Signal()
        pool_bypass = Signal()

        eff_kh      = Signal(16)
        eff_kw      = Signal(16)
        eff_sh      = Signal(5)
        eff_sw      = Signal(5)
        eff_dh      = Signal(5)
        eff_dw      = Signal(5)
        pad_t_u8    = Signal(8)
        pad_l_u8    = Signal(8)
        in_zp_raw   = Signal(8)
        in_zp_s8_b  = Signal(8)
        in_zp_s8    = Signal((8, True))

        is_dw_op    = Signal()
        is_maxp_op  = Signal()
        is_avgp_op  = Signal()

        self.comb += [
            in_h_u16.eq(self.spatial_cfg[16:32]),
            in_w_u16.eq(self.spatial_cfg[0:16]),
            win_kh4.eq(self.window_cfg[28:32]),
            win_kw4.eq(self.window_cfg[24:28]),
            win_sh4.eq(self.window_cfg[20:24]),
            win_sw4.eq(self.window_cfg[16:20]),
            win_dh4.eq(self.window_cfg[12:16]),
            win_dw4.eq(self.window_cfg[8:12]),
            aux_mode.eq(self.window_cfg[0:8]),
            is_global.eq((aux_mode & SPATIAL_AUX_GLOBAL_POOL) != 0),
            excl_pad.eq((aux_mode & SPATIAL_AUX_EXCLUDE_PAD) != 0),
            pool_bypass.eq((aux_mode & SPATIAL_AUX_POOL_BYPASS) != 0),
            self.pool_bypass_o.eq(pool_bypass),

            is_dw_op.eq(self.op_mode == int(HWOpMode.DW_CONV)),
            is_maxp_op.eq(self.op_mode == int(HWOpMode.MAXPOOL)),
            is_avgp_op.eq(self.op_mode == int(HWOpMode.AVGPOOL)),

            eff_kh.eq(Mux(is_global, in_h_u16, win_kh4)),
            eff_kw.eq(Mux(is_global, in_w_u16, win_kw4)),
            eff_sh.eq(Mux(is_global, Constant(1, 5), Mux(win_sh4 == 0, Constant(1, 5), win_sh4))),
            eff_sw.eq(Mux(is_global, Constant(1, 5), Mux(win_sw4 == 0, Constant(1, 5), win_sw4))),
            eff_dh.eq(Mux(is_global, Constant(1, 5), Mux(win_dh4 == 0, Constant(1, 5), win_dh4))),
            eff_dw.eq(Mux(is_global, Constant(1, 5), Mux(win_dw4 == 0, Constant(1, 5), win_dw4))),
            pad_t_u8.eq(Mux(is_global, Constant(0, 8), self.pad_zp_cfg[24:32])),
            pad_l_u8.eq(Mux(is_global, Constant(0, 8), self.pad_zp_cfg[16:24])),

            in_zp_raw.eq(self.pad_zp_cfg[0:8]),
            in_zp_s8_b.eq(Mux(self.in_is_u8, in_zp_raw ^ 0x80, in_zp_raw)),
            in_zp_s8.eq(in_zp_s8_b),
        ]

        # Configuration Validation (`im2col_cfg_ok` & `dw_pool_cfg_ok`) ----------------------------
        stride_aligned = Signal()
        if dma_shift == 0:
            self.comb += stride_aligned.eq(1)
        else:
            self.comb += stride_aligned.eq(self.in_row_stride[0:dma_shift] == 0)

        tk_shift      = log2_int(tk)
        k_tk_aligned  = Signal()
        c_blk_cnt_cfg = Signal(24)
        win_valid     = Signal()
        coord_valid   = Signal()

        self.comb += [
            k_tk_aligned.eq((self.k_len != 0) & (self.k_len[0:tk_shift] == 0)),
            win_valid.eq((in_h_u16 != 0) & (in_w_u16 != 0) & (eff_kh != 0) & (eff_kw != 0)),
            coord_valid.eq((self.out_w_cfg != 0) & (self.ow_start_cfg < self.out_w_cfg)),
            # In `spatial_im2col`, `in2_base[15:0]` carries `c_blocks = C_k_pad // TK` (`>= 1`).
            c_blk_cnt_cfg.eq(self.in2_base[0:16]),
            self.im2col_cfg_ok.eq(
                win_valid & coord_valid & stride_aligned & k_tk_aligned &
                (self.in_row_stride >= tk) &
                (c_blk_cnt_cfg != 0) &
                ((c_blk_cnt_cfg << tk_shift) <= self.in_row_stride) &
                ~is_global
            ),
            self.dw_pool_cfg_ok.eq(
                win_valid & coord_valid & stride_aligned &
                (self.in_row_stride >= tn) &
                Mux(is_maxp_op, Constant(1, 1), ~pool_bypass) &
                Mux(is_avgp_op, Constant(1, 1), ~excl_pad)
            ),
        ]

        # Byte-mask helpers (`^ 0x80` for `UINT8`) & Zero-Point Vectors ----------------------------
        msb_flip_mask = Constant(int.from_bytes(b"\x80" * dma_bytes, "little"), dw)
        zp_word_s8    = Signal(dw)
        rd_word_in_s8 = Signal(dw)
        rd_word_w_s8  = Signal(dw)
        self.comb += [
            zp_word_s8.eq(Cat(*[in_zp_s8_b for _ in range(dma_bytes)])),
            rd_word_in_s8.eq(Mux(self.in_is_u8, self.rd_data_data ^ msb_flip_mask, self.rd_data_data)),
            rd_word_w_s8.eq(Mux(self.w_is_u8,   self.rd_data_data ^ msb_flip_mask, self.rd_data_data)),
        ]

        # On-Chip Tap Weight Buffer (`tn_words` words) & Act Pixel Buffer (`max(act_row_words, tn_words)`).
        buf_words    = max(act_row_words, tn_words)
        tap_w_regs   = [Signal(dw, name=f"sp_tap_w{i}", reset_less=True) for i in range(tn_words)]
        pix_act_regs = [Signal(dw, name=f"sp_pix_a{i}", reset_less=True) for i in range(buf_words)]

        # Flatten `pix_act_regs` & `tap_w_regs` to `TN` bytes for `DW_CONV` / `POOL` reduction.
        act_tn_vec = Signal(tn * 8)
        w_tn_vec   = Signal(tn * 8)
        self.comb += [
            act_tn_vec.eq(Cat(*pix_act_regs[:tn_words])),
            w_tn_vec.eq(Cat(*tap_w_regs)),
            self.row_sum_rd_val.eq(0),
        ]

        # State Registers (exclusively owned by `self.fsm`) ----------------------------------------
        sp_valid_cnt  = [Signal(16, name=f"sp_vcnt_m{m_i}") for m_i in range(tm)]
        is_im2col_lat = Signal()
        row_idx       = Signal(effm_bits)
        cur_oh        = Signal(16)
        cur_ow        = Signal(16)
        kh_idx        = Signal(16)
        kw_idx        = Signal(16)
        tap_w_addr_r  = Signal(32, reset_less=True)
        c_blk_off     = Signal(32)
        im_kt_rem     = Signal(24)
        kw_cblks_r    = Signal(24, reset_less=True)
        beat_idx      = Signal(max(1, bits_for(max(1, buf_words - 1))))
        ng_idx        = Signal(ng_bits)
        in_row_bytes  = Signal(32, reset_less=True)
        denom_cnt     = Signal(32, reset_less=True)
        first_tap     = Signal()
        ih_off_r      = Signal(32, reset_less=True)
        iw_off_r      = Signal(32, reset_less=True)
        pix_addr_r    = Signal(32, reset_less=True)

        # Pipelined 64-bit border-exclude divider registers (`AVGPOOL` + `excl_pad`).
        div_lane_idx  = Signal(max(1, bits_for(ln - 1)))
        div_bit_cnt   = Signal(6)
        div_neg       = Signal()
        div_rem       = Signal(64)
        div_num_sh    = Signal(64)
        div_den_u32   = Signal(32)
        div_quot      = Signal(32)
        excl_old_r    = Signal((32, True), reset_less=True)
        excl_vcnt_zp  = Signal((32, True), reset_less=True)
        excl_den_zp   = Signal((32, True), reset_less=True)
        excl_diff_r   = Signal((32, True), reset_less=True)
        excl_num_sc_r = Signal((64, True), reset_less=True)
        div_res_vec   = [Signal((32, True), name=f"sp_div_res_l{l}", reset_less=True) for l in range(ln)]

        # Signed Coordinate & Bounds Logic (`ih, iw` registered in `ih_s24_r` / `iw_s24_r`) --------
        oh_s24    = Signal((24, True))
        ow_s24    = Signal((24, True))
        kh_s24    = Signal((24, True))
        kw_s24    = Signal((24, True))
        sh_s24    = Signal((24, True))
        sw_s24    = Signal((24, True))
        dh_s24    = Signal((24, True))
        dw_s24    = Signal((24, True))
        pad_t_s24 = Signal((24, True))
        pad_l_s24 = Signal((24, True))
        in_h_s24  = Signal((24, True))
        in_w_s24  = Signal((24, True))
        ih_s24_c  = Signal((24, True))
        iw_s24_c  = Signal((24, True))
        ih_s24_r  = Signal((24, True), reset_less=True)
        iw_s24_r  = Signal((24, True), reset_less=True)
        in_bounds = Signal()
        ih_u16    = Signal(16)
        iw_u16    = Signal(16)

        self.comb += [
            oh_s24.eq(cur_oh),
            ow_s24.eq(cur_ow),
            kh_s24.eq(kh_idx),
            kw_s24.eq(kw_idx),
            sh_s24.eq(eff_sh),
            sw_s24.eq(eff_sw),
            dh_s24.eq(eff_dh),
            dw_s24.eq(eff_dw),
            pad_t_s24.eq(pad_t_u8),
            pad_l_s24.eq(pad_l_u8),
            in_h_s24.eq(in_h_u16),
            in_w_s24.eq(in_w_u16),

            ih_s24_c.eq((oh_s24 * sh_s24) + (kh_s24 * dh_s24) - pad_t_s24),
            iw_s24_c.eq((ow_s24 * sw_s24) + (kw_s24 * dw_s24) - pad_l_s24),
            in_bounds.eq(~ih_s24_r[23] & ~iw_s24_r[23] & (ih_s24_r < in_h_s24) & (iw_s24_r < in_w_s24)),

            ih_u16.eq(ih_s24_r[0:16]),
            iw_u16.eq(iw_s24_r[0:16]),
        ]

        # Incremental `(cur_oh, cur_ow)` next-row step (avoids any hardware integer divider!).
        next_oh = Signal(16)
        next_ow = Signal(16)
        self.comb += [
            If((cur_ow + 1) >= self.out_w_cfg,
                next_oh.eq(cur_oh + 1),
                next_ow.eq(0),
            ).Else(
                next_oh.eq(cur_oh),
                next_ow.eq(cur_ow + 1),
            )
        ]

        # `DW_CONV` / `MAXPOOL` / `AVGPOOL` Per-Group (`ng_idx`) Lane Arithmetic -------------------
        # Note: `TileAccumulator` performs `next_i32 = (acc_init ? 0 : old_i32) + sums_i[l]`.
        #   - For `DW_CONV` : `sums_i[l] = x_s8 * w_s8`
        #   - For `AVGPOOL` : `sums_i[l] = x_val` (`0..255` for UINT8, `-128..127` for INT8; `0` on OOB if `excl_pad`)
        #   - For `MAXPOOL` : `TileAccumulator` stores running max! Wait: `TileAccumulator` ADDS `old_i32 + sums_i[l]`!
        # Let's handle `MAXPOOL` cleanly! If we keep a compact `[TM, TN]` 8-bit / 16-bit max register or write
        # final `max` into `TileAccumulator` with `acc_init = 1` once after the window loop (or `sums_i = max(old, x) - old`),
        # let's check: reading `TileAccumulator.vec_rd_data[l]` (`old_i32`) IS ALREADY asynchronous combinational!
        # Wait even better: writing `sums_i[l] = new_max - old_i32` (with `acc_init = 1` on `first_tap` writing `sums_i[l] = x_val`)
        # uses ZERO extra flip-flops AND updates `TileAccumulator` in 1 cycle!
        # Wait: let's verify if `TileEngine` drives `accum.vec_rd_m` / `vec_rd_ng` during `DRAIN_OUT` only!
        # YES! During `REDUCE`, `DRAIN_OUT` is idle, so `TileEngine` can mux `accum.vec_rd_m = sp.acc_m`, `accum.vec_rd_ng = sp.acc_ng`!
        # That gives `Spatial2DUnit` direct combinational readout `accum_old_i[0..ln-1]` of the current `[m, ng]` accumulator row
        # with ZERO extra storage, both for `MAXPOOL` (`max(old, x)`) AND for `AVGPOOL` border adjustment (`s_val` readout)!
        self.accum_old_i = [Signal((32, True), name=f"sp_old_l{l}") for l in range(ln)]

        grp_act_slice = Signal(ln * 8)
        grp_w_slice   = Signal(ln * 8)
        grp_cases = {
            g: [
                grp_act_slice.eq(act_tn_vec[g * ln * 8 : (g + 1) * ln * 8]),
                grp_w_slice.eq(w_tn_vec[g * ln * 8 : (g + 1) * ln * 8]),
            ]
            for g in range(n_groups)
        }
        grp_cases["default"] = [grp_act_slice.eq(0), grp_w_slice.eq(0)]
        self.comb += Case(ng_idx, grp_cases)

        use_div_override = Signal()
        div_cur_old      = Signal((32, True))
        div_old_cases    = {l: div_cur_old.eq(self.accum_old_i[l]) for l in range(ln)}
        div_old_cases["default"] = div_cur_old.eq(0)
        self.comb += Case(div_lane_idx, div_old_cases)

        cur_vcnt = Signal(16)
        vcnt_rd_cases = {m_i: cur_vcnt.eq(sp_valid_cnt[m_i]) for m_i in range(tm)}
        vcnt_rd_cases["default"] = cur_vcnt.eq(1)
        self.comb += Case(row_idx[:m_bits], vcnt_rd_cases)

        # Sum of the first `min(TN, in_row_stride)` signed `x_s8` bytes? Wait: in `DW_CONV`, each channel `c`
        # ONLY multiplies with `w[tap, c]` (1-to-1 channel-wise, NOT summed across channels)!
        # Wait — check `asym_w_zp` math for `DW_CONV`!!
        # Let's check this carefully!
        # In `GEMM`: `y[m, n] = sum_k (x_s8[m, k] - z'_x) * (w_s8[n, k] - z'_w[n])`
        #   `= sum_k x_s8[m, k] * w_s8[n, k] - z'_w[n] * sum_k x_s8[m, k] - z'_x * sum_k (w_s8[n, k] - z'_w[n])`
        # In `DW_CONV`: channel `n` ONLY sums over taps `t = 0 .. Kh*Kw - 1` of **channel `n` itself**:
        #   `y[m, n] = sum_t (x_s8[m, t, n] - z'_x) * (w_s8[n, t] - z'_w[n])`
        # Notice `sum_t x_s8[m, t, n]` is DIFFERENT for every channel `n`! It is NOT a single scalar `row_sum_x[m]`!
        # AND look how tiny `DW_CONV` is per tap: on every tap `t`, we ALREADY have `x_s8[c]` AND `w_s8[c]` AND `w_zp_s8[c]` (or we can compute `x_s8[c] * (w_s8[c] - z'_w[c])` directly in a `8x9 -> 17b` multiplier right here in `Spatial2DUnit`!)
        # WAIT A SECOND! Look at that:
        # In `DW_CONV`, `w_s8[c]` is 8-bit signed (`-128..127`), and `z'_w[c]` is 8-bit signed (`-128..127`, read from `epi_wzp` or passed per channel)!
        # `(w_s8[c] - z'_w[c])` is 9-bit signed (`-255..255`), and `x_s8[c]` is 8-bit signed (`-128..127`)!
        # Even simpler: `w_s8[c] - z'_w[c]` is CONSTANT weights! Wait — in `TileEngine`, `epi_wzp` is ALREADY loaded in `LOAD_EPI` into `epi_wzp_rds` (or `pad_zp_cfg[15:8]` / `ChannelEpilogue.w_zp`)!
        # If `Spatial2DUnit` receives `dw_wzp_vec` (`TN` x 8-bit signed `w_zp` values latched during `LOAD_EPI`), then `Spatial2DUnit` computes:
        #   `w_diff_s9 = w_s8[c] - (asym_w_zp ? w_zp_s8[c] : 0)`
        #   `dw_prod_s17 = x_s8[c] * w_diff_s9`!
        # Look what that achieves:
        # 1. `TileAccumulator` ALREADY receives exact `sum_t x_s8[m, t, c] * (w_s8[c, t] - z'_w[c])` for EVERY channel `c` independently!
        # 2. We don't need `sp_row_sum_x` at all, AND during `DRAIN_OUT` of `DW_CONV`, `TileEngine` doesn't subtract `wzp * row_sum_x` because `z'_w[c]` was ALREADY subtracted per-channel at every tap!
        # Let's double check that algebra!
        # `(x_s8 - z'_x) * (w_s8 - z'_w) = x_s8 * (w_s8 - z'_w) - z'_x * (w_s8 - z'_w)`
        # And in `_compute_linear_epilogue` (`frontend_onnx.py` line 822):
        #   `w_diff_sum_k = (w_s8 - w_zp_s8[:, None]).sum(axis=1)`
        #   `eff_bias_i32 = raw_bias_i32 - z_x_s * w_diff_sum_k`
        # Adding `eff_bias_i32[c]` to `sum_t x_s8[m, t, c] * (w_s8[c, t] - z'_w[c])` gives:
        #   `raw_bias_i32[c] + sum_t (x_s8[m, t, c] - z'_x) * (w_s8[c, t] - z'_w[c])`!
        # That is 100% EXACT for per-channel AND per-tensor asymmetric weight zero-points on `DW_CONV`, uses ZERO extra RAMs, and costs only 8 tiny 9-bit subtractors!

        self.dw_wzp_vec = Signal(tn * 8)
        grp_wzp_slice   = Signal(ln * 8)
        wzp_grp_cases   = {
            g: grp_wzp_slice.eq(self.dw_wzp_vec[g * ln * 8 : (g + 1) * ln * 8])
            for g in range(n_groups)
        }
        wzp_grp_cases["default"] = grp_wzp_slice.eq(0)
        self.comb += Case(ng_idx, wzp_grp_cases)

        oob_excl_zero = Signal()
        self.comb += oob_excl_zero.eq(is_avgp_op & excl_pad & ~in_bounds)
        red_sums_c = [Signal((32, True), name=f"sp_sumc_l{l}") for l in range(ln)]
        red_sums_r = [Signal((32, True), name=f"sp_sumr_l{l}", reset_less=True) for l in range(ln)]

        for l in range(ln):
            x_b      = Signal(8,          name=f"sp_xb_l{l}")
            x_s8     = Signal((8, True),  name=f"sp_xs8_l{l}")
            x_u8_raw = Signal(8,          name=f"sp_xu8_l{l}")
            x_dec32  = Signal((32, True), name=f"sp_xdec_l{l}")

            w_s8     = Signal((8, True),  name=f"sp_ws8_l{l}")
            wz_s8    = Signal((8, True),  name=f"sp_wzs8_l{l}")
            w_s9     = Signal((9, True),  name=f"sp_ws9_l{l}")
            wz_s9    = Signal((9, True),  name=f"sp_wzs9_l{l}")
            wd_s9    = Signal((9, True),  name=f"sp_wd9_l{l}")
            x_s9     = Signal((9, True),  name=f"sp_xs9_l{l}")
            dw_p18   = Signal((18, True), name=f"sp_dwp18_l{l}")
            dw_p32   = Signal((32, True), name=f"sp_dwp32_l{l}")

            old_v    = self.accum_old_i[l]
            max_v    = Signal((32, True), name=f"sp_maxv_l{l}")
            max_del  = Signal((32, True), name=f"sp_maxd_l{l}")
            avg_term = Signal((32, True), name=f"sp_avgt_l{l}")

            self.comb += [
                # `pix_act_regs` stores `in ^ 0x80` when `in_is_u8 == 1`, else raw signed `int8`.
                x_b.eq(grp_act_slice[8 * l : 8 * (l + 1)]),
                x_s8.eq(x_b),
                x_u8_raw.eq(x_b ^ 0x80),
                # Decoded true integer value (`0..255` when `in_is_u8`, `-128..127` when `INT8`) for `POOL`:
                x_dec32.eq(
                    Mux(
                        self.in_is_u8,
                        Cat(x_u8_raw, Constant(0, 24)),
                        Cat(x_s8, Replicate(x_s8[7], 24)),
                    )
                ),

                w_s8.eq(grp_w_slice[8 * l : 8 * (l + 1)]),
                wz_s8.eq(Mux(self.asym_w_zp, grp_wzp_slice[8 * l : 8 * (l + 1)], Constant(0, 8))),
                w_s9.eq(Cat(w_s8, w_s8[7])),
                wz_s9.eq(Cat(wz_s8, wz_s8[7])),
                wd_s9.eq(w_s9 - wz_s9),
                x_s9.eq(Cat(x_s8, x_s8[7])),
                dw_p18.eq(x_s9 * wd_s9),
                dw_p32.eq(Cat(dw_p18, Replicate(dw_p18[17], 14))),

                max_v.eq(Mux(x_dec32 > old_v, x_dec32, old_v)),
                max_del.eq(Mux(first_tap, x_dec32, max_v - old_v)),
                avg_term.eq(Mux(oob_excl_zero, Constant(0, (32, True)), x_dec32)),

                If(is_dw_op,
                    red_sums_c[l].eq(dw_p32),
                ).Elif(is_maxp_op,
                    red_sums_c[l].eq(max_del),
                ).Else(
                    red_sums_c[l].eq(avg_term),
                ),
                self.acc_sums[l].eq(Mux(use_div_override, div_res_vec[l], red_sums_r[l])),
            ]

        # Unified Spatial FSM ----------------------------------------------------------------------
        self.fsm = fsm = FSM(reset_state="IDLE")
        self.comb += self.busy.eq(~fsm.ongoing("IDLE"))

        # Helper Case tables for indexed register arrays.
        im2col_act_adr = Signal(act_addr_bits)
        self.comb += [
            im2col_act_adr.eq((row_idx * act_row_words + beat_idx)[:act_addr_bits]),
            self.act_wr_adr.eq(im2col_act_adr),
        ]

        pix_wr_cases = {
            b_i: NextValue(pix_act_regs[b_i], rd_word_in_s8)
            for b_i in range(buf_words)
        }
        tap_w_wr_cases = {
            b_i: NextValue(tap_w_regs[b_i], rd_word_w_s8)
            for b_i in range(tn_words)
        }
        vcnt_inc_cases = {
            m_i: NextValue(
                sp_valid_cnt[m_i],
                Mux(first_tap, Mux(in_bounds, Constant(1, 16), Constant(0, 16)),
                    sp_valid_cnt[m_i] + Mux(in_bounds, Constant(1, 16), Constant(0, 16))),
            )
            for m_i in range(tm)
        }

        c_blks_u24 = Signal(24)
        self.comb += c_blks_u24.eq(self.in2_base[0:16])

        fsm.act("IDLE",
            If(self.im2col_start,
                NextValue(is_im2col_lat, 1),
                NextValue(row_idx,       0),
                NextValue(cur_oh,        self.oh_start_cfg),
                NextValue(cur_ow,        self.ow_start_cfg),
                NextValue(kh_idx,        0),
                NextValue(kw_idx,        0),
                NextValue(c_blk_off,     0),
                NextValue(im_kt_rem,     self.im2col_kt),
                NextState("SP_INIT"),
            ).Elif(self.reduce_start,
                NextValue(is_im2col_lat, 0),
                NextValue(kh_idx,        0),
                NextValue(kw_idx,        0),
                NextValue(tap_w_addr_r,  self.weight_base),
                NextValue(c_blk_off,     0),
                NextValue(first_tap,     1),
                NextState("SP_INIT"),
            ),
        )

        fsm.act("SP_INIT",
            NextValue(in_row_bytes, in_w_u16 * self.in_row_stride),
            NextValue(denom_cnt,    eff_kh * eff_kw),
            NextValue(kw_cblks_r,   eff_kw[0:8] * c_blks_u24),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(is_im2col_lat,
                NextState("IM2COL_DECODE_KT"),
            ).Elif(is_dw_op,
                NextState("RED_ISSUE_W"),
            ).Else(
                NextValue(row_idx, 0),
                NextValue(cur_oh,  self.oh_start_cfg),
                NextValue(cur_ow,  self.ow_start_cfg),
                NextState("RED_COORD"),
            ),
        )

        # ------------------------------------------------------------------------------------------
        # Mode 1: On-the-Fly `GEMM` K-Tile Spatial Im2Col Loader (`eff_m` rows x `TK` bytes)
        #   Decomposes `im2col_kt` into `(kh_idx, kw_idx, c_blk_off)` via fast subtraction steps
        #   (0 hardware dividers; `c_blocks = in2_base[15:0]`).
        # ------------------------------------------------------------------------------------------
        fsm.act("IM2COL_DECODE_KT",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(im_kt_rem >= kw_cblks_r,
                NextValue(im_kt_rem, im_kt_rem - kw_cblks_r),
                NextValue(kh_idx,    kh_idx + 1),
            ).Elif(im_kt_rem >= c_blks_u24,
                NextValue(im_kt_rem, im_kt_rem - c_blks_u24),
                NextValue(kw_idx,    kw_idx + 1),
            ).Else(
                NextValue(c_blk_off, im_kt_rem << tk_shift),
                NextState("IM2COL_COORD"),
            ),
        )

        fsm.act("IM2COL_COORD",
            NextValue(ih_s24_r, ih_s24_c),
            NextValue(iw_s24_r, iw_s24_c),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(row_idx >= self.eff_m,
                self.im2col_done.eq(1),
                NextState("IDLE"),
            ).Else(
                NextState("IM2COL_CHECK_ROW"),
            ),
        )

        fsm.act("IM2COL_CHECK_ROW",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(~in_bounds,
                NextValue(beat_idx, 0),
                NextState("IM2COL_FILL_ZP"),
            ).Else(
                NextValue(ih_off_r, ih_u16 * in_row_bytes),
                NextValue(iw_off_r, iw_u16 * self.in_row_stride),
                NextState("IM2COL_PREP_ADDR"),
            ),
        )

        fsm.act("IM2COL_PREP_ADDR",
            NextValue(pix_addr_r, self.in_base + ih_off_r + iw_off_r + c_blk_off),
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextState("IM2COL_ISSUE_RD"),
            ),
        )

        fsm.act("IM2COL_FILL_ZP",
            self.act_wr_en.eq(1),
            self.act_wr_dat.eq(zp_word_s8),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(beat_idx == (act_row_words - 1),
                NextValue(beat_idx, 0),
                NextValue(row_idx,  row_idx + 1),
                NextValue(cur_oh,   next_oh),
                NextValue(cur_ow,   next_ow),
                NextState("IM2COL_COORD"),
            ).Else(
                NextValue(beat_idx, beat_idx + 1),
            ),
        )

        fsm.act("IM2COL_ISSUE_RD",
            self.rd_cmd.valid.eq(1),
            self.rd_cmd.base.eq(pix_addr_r),
            self.rd_cmd.row_bytes.eq(tk),
            self.rd_cmd.num_rows.eq(1),
            self.rd_cmd.row_stride.eq(tk),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_cmd.ready,
                NextValue(beat_idx, 0),
                NextState("IM2COL_LOAD_RD"),
            ),
        )

        fsm.act("IM2COL_LOAD_RD",
            self.rd_data_ready.eq(1),
            self.act_wr_dat.eq(rd_word_in_s8),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_data_valid,
                self.act_wr_en.eq(1),
                If(beat_idx == (act_row_words - 1),
                    NextValue(beat_idx, 0),
                    NextValue(row_idx,  row_idx + 1),
                    NextValue(cur_oh,   next_oh),
                    NextValue(cur_ow,   next_ow),
                    NextState("IM2COL_COORD"),
                ).Else(
                    NextValue(beat_idx, beat_idx + 1),
                ),
            ),
        )

        # ------------------------------------------------------------------------------------------
        # Mode 2: Window Reduction (`DW_CONV`, `MAXPOOL`, `AVGPOOL` / `GLOBAL_AVGPOOL`)
        # ------------------------------------------------------------------------------------------
        fsm.act("RED_ISSUE_W",
            self.rd_cmd.valid.eq(1),
            self.rd_cmd.base.eq(tap_w_addr_r),
            self.rd_cmd.row_bytes.eq(tn),
            self.rd_cmd.num_rows.eq(1),
            self.rd_cmd.row_stride.eq(tn),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_cmd.ready,
                NextValue(beat_idx, 0),
                NextState("RED_LOAD_W"),
            ),
        )

        fsm.act("RED_LOAD_W",
            self.rd_data_ready.eq(1),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_data_valid,
                Case(beat_idx, tap_w_wr_cases),
                If(beat_idx == (tn_words - 1),
                    NextValue(row_idx, 0),
                    NextValue(cur_oh,  self.oh_start_cfg),
                    NextValue(cur_ow,  self.ow_start_cfg),
                    NextState("RED_COORD"),
                ).Else(
                    NextValue(beat_idx, beat_idx + 1),
                ),
            ),
        )

        fsm.act("RED_COORD",
            NextValue(ih_s24_r, ih_s24_c),
            NextValue(iw_s24_r, iw_s24_c),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(row_idx >= self.eff_m,
                NextState("RED_NEXT_TAP"),
            ).Else(
                NextState("RED_CHECK_ROW"),
            ),
        )

        fsm.act("RED_CHECK_ROW",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                If(is_avgp_op & excl_pad,
                    Case(row_idx[:m_bits], vcnt_inc_cases),
                ),
                If(~in_bounds,
                    *[
                        NextValue(pix_act_regs[i], Mux(is_maxp_op, msb_flip_mask, zp_word_s8))
                        for i in range(tn_words)
                    ],
                    NextValue(ng_idx, 0),
                    NextState("RED_PIPE"),
                ).Else(
                    NextValue(ih_off_r, ih_u16 * in_row_bytes),
                    NextValue(iw_off_r, iw_u16 * self.in_row_stride),
                    NextState("RED_PREP_ADDR"),
                ),
            ),
        )

        fsm.act("RED_PREP_ADDR",
            NextValue(pix_addr_r, self.in_base + ih_off_r + iw_off_r),
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextState("RED_ISSUE_ACT"),
            ),
        )

        fsm.act("RED_ISSUE_ACT",
            self.rd_cmd.valid.eq(1),
            self.rd_cmd.base.eq(pix_addr_r),
            self.rd_cmd.row_bytes.eq(tn),
            self.rd_cmd.num_rows.eq(1),
            self.rd_cmd.row_stride.eq(tn),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_cmd.ready,
                NextValue(beat_idx, 0),
                NextState("RED_LOAD_ACT"),
            ),
        )

        fsm.act("RED_LOAD_ACT",
            self.rd_data_ready.eq(1),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_data_valid,
                Case(beat_idx, pix_wr_cases),
                If(beat_idx == (tn_words - 1),
                    NextValue(ng_idx, 0),
                    NextState("RED_PIPE"),
                ).Else(
                    NextValue(beat_idx, beat_idx + 1),
                ),
            ),
        )

        fsm.act("RED_PIPE",
            self.acc_m.eq(row_idx[:m_bits]),
            self.acc_ng.eq(ng_idx),
            *[NextValue(red_sums_r[l], red_sums_c[l]) for l in range(ln)],
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextState("RED_ACCUM"),
            ),
        )

        fsm.act("RED_ACCUM",
            self.acc_valid.eq(1),
            self.acc_init.eq(Mux(is_maxp_op, first_tap, self.accum_init & first_tap)),
            self.acc_m.eq(row_idx[:m_bits]),
            self.acc_ng.eq(ng_idx),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(ng_idx == (n_groups - 1),
                NextValue(ng_idx,  0),
                NextValue(row_idx, row_idx + 1),
                NextValue(cur_oh,  next_oh),
                NextValue(cur_ow,  next_ow),
                NextState("RED_COORD"),
            ).Else(
                NextValue(ng_idx, ng_idx + 1),
                NextState("RED_PIPE"),
            ),
        )

        fsm.act("RED_NEXT_TAP",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif((kw_idx + 1) >= eff_kw,
                NextValue(kw_idx, 0),
                If((kh_idx + 1) >= eff_kh,
                    If(is_avgp_op & excl_pad,
                        NextValue(row_idx, 0),
                        NextState("EXCL_CHECK_ROW"),
                    ).Else(
                        self.reduce_done.eq(1),
                        NextState("IDLE"),
                    ),
                ).Else(
                    NextValue(kh_idx,       kh_idx + 1),
                    NextValue(tap_w_addr_r, tap_w_addr_r + tn),
                    NextValue(first_tap,    0),
                    If(is_dw_op,
                        NextState("RED_ISSUE_W"),
                    ).Else(
                        NextValue(row_idx, 0),
                        NextValue(cur_oh,  self.oh_start_cfg),
                        NextValue(cur_ow,  self.ow_start_cfg),
                        NextState("RED_COORD"),
                    ),
                ),
            ).Else(
                NextValue(kw_idx,       kw_idx + 1),
                NextValue(tap_w_addr_r, tap_w_addr_r + tn),
                NextValue(first_tap,    0),
                If(is_dw_op,
                    NextState("RED_ISSUE_W"),
                ).Else(
                    NextValue(row_idx, 0),
                    NextValue(cur_oh,  self.oh_start_cfg),
                    NextValue(cur_ow,  self.ow_start_cfg),
                    NextState("RED_COORD"),
                ),
            ),
        )

        # ------------------------------------------------------------------------------------------
        # Pipelined Border-Exclude Normalization (`AVGPOOL` with `count_include_pad == 0`):
        #   4 registered stages (`EXCL_PREP_0..3`) before 64-bit sequential divider so zero DSPs
        #   or 64-bit adders chain combinationally (`> +3.0 ns` slack at 100 MHz).
        # ------------------------------------------------------------------------------------------
        eff_den_u16   = Signal(16)
        in_zp_val9    = Signal((9, True))
        excl_diff_s64 = Signal((64, True))
        denom_s64     = Signal((64, True))
        excl_abs_u64  = Signal(64)

        self.comb += [
            eff_den_u16.eq(Mux(cur_vcnt == 0, Constant(1, 16), cur_vcnt)),
            in_zp_val9.eq(
                Mux(
                    self.in_is_u8,
                    Cat(in_zp_raw, Constant(0, 1)),
                    Cat(in_zp_s8, in_zp_s8[7]),
                )
            ),
            excl_diff_s64.eq(Cat(excl_diff_r, Replicate(excl_diff_r[31], 32))),
            denom_s64.eq(Cat(denom_cnt, Constant(0, 32))),
            excl_abs_u64.eq(Mux(excl_num_sc_r[63], -excl_num_sc_r, excl_num_sc_r)),
        ]

        rem_shift = Signal(64)
        div_ge    = Signal()
        self.comb += [
            rem_shift.eq(Cat(div_num_sh[63], div_rem[0:63])),
            div_ge.eq(rem_shift >= div_den_u32),
        ]

        adj_diff_s32 = Signal((32, True))
        adj_final_32 = Signal((32, True))
        self.comb += [
            adj_diff_s32.eq(Mux(div_neg, -div_quot, div_quot)),
            adj_final_32.eq(adj_diff_s32 + excl_den_zp),
        ]
        div_wr_cases = {
            l: NextValue(div_res_vec[l], adj_final_32)
            for l in range(ln)
        }

        eff_den_s17 = Signal((17, True))
        denom_s21   = Signal((21, True))
        self.comb += [
            eff_den_s17.eq(Cat(eff_den_u16, Constant(0, 1))),
            denom_s21.eq(Cat(denom_cnt[0:20], Constant(0, 1))),
        ]

        fsm.act("EXCL_CHECK_ROW",
            self.acc_m.eq(row_idx[:m_bits]),
            self.acc_ng.eq(ng_idx),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(row_idx >= self.eff_m,
                self.reduce_done.eq(1),
                NextState("IDLE"),
            ).Elif(eff_den_u16 == denom_cnt,
                NextValue(row_idx, row_idx + 1),
            ).Else(
                NextValue(ng_idx,       0),
                NextValue(div_lane_idx, 0),
                NextState("EXCL_PREP_0"),
            ),
        )

        fsm.act("EXCL_PREP_0",
            self.acc_m.eq(row_idx[:m_bits]),
            self.acc_ng.eq(ng_idx),
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(excl_old_r,   div_cur_old),
                NextValue(excl_vcnt_zp, eff_den_s17 * in_zp_val9),
                NextValue(excl_den_zp,  denom_s21 * in_zp_val9),
                NextValue(div_den_u32,  eff_den_u16),
                NextState("EXCL_PREP_1"),
            ),
        )

        fsm.act("EXCL_PREP_1",
            self.acc_m.eq(row_idx[:m_bits]),
            self.acc_ng.eq(ng_idx),
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(excl_diff_r, excl_old_r - excl_vcnt_zp),
                NextState("EXCL_PREP_2"),
            ),
        )

        fsm.act("EXCL_PREP_2",
            self.acc_m.eq(row_idx[:m_bits]),
            self.acc_ng.eq(ng_idx),
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(excl_num_sc_r, excl_diff_s64 * denom_s64),
                NextState("EXCL_PREP_3"),
            ),
        )

        fsm.act("EXCL_PREP_3",
            self.acc_m.eq(row_idx[:m_bits]),
            self.acc_ng.eq(ng_idx),
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(div_neg,     excl_num_sc_r[63]),
                NextValue(div_num_sh,  excl_abs_u64 + (div_den_u32[0:16] >> 1)),
                NextValue(div_rem,     0),
                NextValue(div_quot,    0),
                NextValue(div_bit_cnt, 0),
                NextState("EXCL_RUN_DIV"),
            ),
        )

        fsm.act("EXCL_RUN_DIV",
            self.acc_m.eq(row_idx[:m_bits]),
            self.acc_ng.eq(ng_idx),
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(div_num_sh, Cat(Constant(0, 1), div_num_sh[0:63])),
                NextValue(div_rem,    Mux(div_ge, rem_shift - div_den_u32, rem_shift)),
                NextValue(div_quot,   Cat(div_ge, div_quot[0:31])),
                If(div_bit_cnt == 63,
                    NextState("EXCL_LATCH_LANE"),
                ).Else(
                    NextValue(div_bit_cnt, div_bit_cnt + 1),
                ),
            ),
        )

        fsm.act("EXCL_LATCH_LANE",
            self.acc_m.eq(row_idx[:m_bits]),
            self.acc_ng.eq(ng_idx),
            Case(div_lane_idx, div_wr_cases),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(div_lane_idx == (ln - 1),
                NextState("EXCL_WRITE_NG"),
            ).Else(
                NextValue(div_lane_idx, div_lane_idx + 1),
                NextState("EXCL_PREP_0"),
            ),
        )

        fsm.act("EXCL_WRITE_NG",
            use_div_override.eq(1),
            self.acc_valid.eq(1),
            self.acc_init.eq(1),
            self.acc_m.eq(row_idx[:m_bits]),
            self.acc_ng.eq(ng_idx),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(ng_idx == (n_groups - 1),
                NextValue(ng_idx,  0),
                NextValue(row_idx, row_idx + 1),
                NextState("EXCL_CHECK_ROW"),
            ).Else(
                NextValue(ng_idx,       ng_idx + 1),
                NextValue(div_lane_idx, 0),
                NextState("EXCL_PREP_0"),
            ),
        )

        # Stall Telemetry --------------------------------------------------------------------------
        rd_wait = (
            fsm.ongoing("IM2COL_LOAD_RD") |
            fsm.ongoing("RED_LOAD_W") |
            fsm.ongoing("RED_LOAD_ACT")
        )
        self.comb += self.rd_stall.eq(
            (self.rd_cmd.valid & ~self.rd_cmd.ready) |
            (rd_wait & ~self.rd_data_valid)
        )
