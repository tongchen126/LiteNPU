#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Modular 2D spatial sliding-window unit (`FEAT_SPATIAL2D`: on-the-fly im2col, DWConv & Pooling)."""

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream

from litenpu.common import (
    DType,
    HWOpMode,
    SPATIAL_AUX_CACHE_RESET,
    SPATIAL_AUX_EXCLUDE_PAD,
    SPATIAL_AUX_GLOBAL_POOL,
    SPATIAL_AUX_POOL_BYPASS,
    HardwareConfig,
)
from litenpu.core.buffers import apply_small_sync_ram_style
from litenpu.core.subengine import (
    DMA_CMD_LAYOUT,
    act_issue_dma_cmd,
    make_dma_cmd_layout,
)


# WP3.3 SP-3H Helpers ------------------------------------------------------------------------------

def _mul_u16_u5_shift_add(owner, x16, y5, name: str):
    """Exact unsigned 16-bit x 5-bit product as a combinational shift-add tree (24-bit result).

    `x16 * y5 = sum_{i=0..4} (y5[i] ? (x16 << i) : 0)`.  For `x16 <= 65535`, `y5 <= 31`, the
    product and every intermediate partial sum are `<= 65535 * 31 = 2,031,585 < 2^21 < 2^24`,
    so all 24-bit assignments are exact with no wrap.  Zero latency / zero FFs / zero DSPs.
    """
    if not isinstance(x16, Signal) or x16.nbits != 16 or not isinstance(y5, Signal) or y5.nbits != 5:
        raise ValueError("_mul_u16_u5_shift_add requires 16-bit unsigned x16 and 5-bit unsigned y5")
    terms = []
    for i in range(5):
        t = Signal(24, name=f"{name}_t{i}")
        shifted = Cat(Constant(0, i), x16) if i else x16
        owner.comb += t.eq(Mux(y5[i], shifted, Constant(0, 24)))
        terms.append(t)
    s01   = Signal(24, name=f"{name}_s01")
    s23   = Signal(24, name=f"{name}_s23")
    s0123 = Signal(24, name=f"{name}_s0123")
    res   = Signal(24, name=name)
    owner.comb += [
        s01.eq(terms[0] + terms[1]),
        s23.eq(terms[2] + terms[3]),
        s0123.eq(s01 + s23),
        res.eq(s0123 + terms[4]),
    ]
    return res


def _const_mul_u(owner, x, c: int, width: int, name: str):
    """Return a `width`-bit unsigned Signal equal to `(x * c) mod 2^width` using shift-add only.

    Explicitly avoids a hardware `*` operator for elaboration-time integer constants while
    preserving exact modulo-`2^width` semantics for arbitrary non-power-of-two `c` as well as
    pure wire/shift paths for `c == 0/1/power-of-two`.
    """
    if not isinstance(c, int) or isinstance(c, bool) or c < 0:
        raise ValueError(f"_const_mul_u requires a non-negative int constant, got {c!r}")
    if not isinstance(width, int) or width <= 0:
        raise ValueError(f"_const_mul_u requires positive width, got {width!r}")
    out = Signal(width, name=name)
    if c == 0:
        owner.comb += out.eq(0)
    elif c == 1:
        owner.comb += out.eq(x)
    elif (c & (c - 1)) == 0:
        k = c.bit_length() - 1
        owner.comb += out.eq(Cat(Constant(0, k), x))
    else:
        bit_positions = [b for b in range(c.bit_length()) if (c >> b) & 1]
        acc = []
        for b in bit_positions:
            term = Signal(width, name=f"{name}_a{b}")
            owner.comb += term.eq(Cat(Constant(0, b), x) if b else x)
            acc.append(term)
        s = acc[0]
        for idx, term in enumerate(acc[1:]):
            nxt = Signal(width, name=f"{name}_s{idx}")
            owner.comb += nxt.eq(s + term)
            s = nxt
        owner.comb += out.eq(s)
    return out


class _ExplicitResetFSM(FSM):
    """FSM with a module-level synchronous reset appended after normal sync updates.

    Replaces the blanket `ResetInserter` wrapper: only the FSM state and explicitly listed
    state/valid/control registers receive the module-level synchronous reset; datapath and
    counter registers marked `reset_less=True` are excluded from both module-level and
    clock-domain reset muxes. Reset assignments are appended last in the FSM sync block so
    that they take priority over `NextValue`/`NextState` updates in the same cycle (identical
    priority to `ResetInserter`).
    """
    def __init__(self, reset_state=None):
        super().__init__(reset_state=reset_state)
        self._explicit_reset = None
        self._explicit_reset_targets = ()

    def set_explicit_reset(self, reset_signal, reset_targets):
        self._explicit_reset = reset_signal
        self._explicit_reset_targets = tuple(reset_targets)

    def _finalize_sync(self, ls):
        super()._finalize_sync(ls)
        if self._explicit_reset is None:
            return
        reset_stmts = [self.state.eq(self.encoding[self.reset_state])]
        reset_stmts += [target.eq(0) for target in self._explicit_reset_targets]
        self.sync += If(self._explicit_reset, *reset_stmts)


def _build_lb_priority_tree(*, lb_slot_valid, lb_slot_ih, lb_slot_cblk, ih_u16, cblk_tag_w,
                            lb_rr_ptr, lb_hit_c, lb_hit_slot, lb_alloc_sl, lb_sbits,
                            prefix="lb_tree"):
    """Balanced 8-way lowest-index priority lookup preserving the legacy serial semantics.

    - hit:  balanced OR of `lb_slot_valid & tag match`; lowest matching slot index wins
            (0 when no match).
    - free: balanced priority over `~lb_slot_valid`; lowest free slot index wins; when all
            8 slots are valid, `lb_rr_ptr` is returned (round-robin eviction, never forced 0).
    """
    lb_slots = len(lb_slot_valid)
    assert lb_slots == 8, "balanced priority tree is specialized for 8 line-buffer slots"

    s_match = [Signal(name=f"{prefix}_match_s{s}") for s in range(lb_slots)]
    hit_p_any = [Signal(name=f"{prefix}_hit_pa{p}") for p in range(4)]
    hit_p_idx = [Signal(lb_sbits, name=f"{prefix}_hit_pi{p}") for p in range(4)]
    free_p_any = [Signal(name=f"{prefix}_free_pa{p}") for p in range(4)]
    free_p_idx = [Signal(lb_sbits, name=f"{prefix}_free_pi{p}") for p in range(4)]
    hit_q_any = [Signal(name=f"{prefix}_hit_qa{q}") for q in range(2)]
    hit_q_idx = [Signal(lb_sbits, name=f"{prefix}_hit_qi{q}") for q in range(2)]
    free_q_any = [Signal(name=f"{prefix}_free_qa{q}") for q in range(2)]
    free_q_idx = [Signal(lb_sbits, name=f"{prefix}_free_qi{q}") for q in range(2)]
    hit_root_any = Signal(name=f"{prefix}_hit_any")
    hit_root_idx = Signal(lb_sbits, name=f"{prefix}_hit_idx")
    free_root_any = Signal(name=f"{prefix}_free_any")
    free_root_idx = Signal(lb_sbits, name=f"{prefix}_free_idx")

    stmts = []
    for s in range(lb_slots):
        stmts.append(s_match[s].eq(
            lb_slot_valid[s] & (lb_slot_ih[s] == ih_u16) & (lb_slot_cblk[s] == cblk_tag_w)
        ))
    # Pair level: (0,1), (2,3), (4,5), (6,7)
    for p in range(4):
        lo, hi = 2 * p, 2 * p + 1
        stmts += [
            hit_p_any[p].eq(s_match[lo] | s_match[hi]),
            hit_p_idx[p].eq(Mux(s_match[lo], Constant(lo, lb_sbits), Constant(hi, lb_sbits))),
            free_p_any[p].eq(~lb_slot_valid[lo] | ~lb_slot_valid[hi]),
            free_p_idx[p].eq(
                Mux(~lb_slot_valid[lo], Constant(lo, lb_sbits), Constant(hi, lb_sbits))
            ),
        ]
    # Quad level: (0..3), (4..7)
    for q in range(2):
        lo, hi = 2 * q, 2 * q + 1
        stmts += [
            hit_q_any[q].eq(hit_p_any[lo] | hit_p_any[hi]),
            hit_q_idx[q].eq(Mux(hit_p_any[lo], hit_p_idx[lo], hit_p_idx[hi])),
            free_q_any[q].eq(free_p_any[lo] | free_p_any[hi]),
            free_q_idx[q].eq(Mux(free_p_any[lo], free_p_idx[lo], free_p_idx[hi])),
        ]
    stmts += [
        hit_root_any.eq(hit_q_any[0] | hit_q_any[1]),
        hit_root_idx.eq(Mux(hit_q_any[0], hit_q_idx[0], hit_q_idx[1])),
        free_root_any.eq(free_q_any[0] | free_q_any[1]),
        free_root_idx.eq(Mux(free_q_any[0], free_q_idx[0], free_q_idx[1])),
        lb_hit_c.eq(hit_root_any),
        lb_hit_slot.eq(Mux(hit_root_any, hit_root_idx, Constant(0, lb_sbits))),
        lb_alloc_sl.eq(Mux(free_root_any, free_root_idx, lb_rr_ptr)),
    ]
    return stmts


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
        # Explicit synchronous tile/abort reset (replaces blanket `ResetInserter` wrapper).
        self.reset          = Signal()

        addr_bits = cfg.phys_addr_width

        self.in_base        = Signal(addr_bits)
        self.weight_base    = Signal(addr_bits)
        self.in_onchip      = Signal()
        self.weight_onchip  = Signal()
        self.in_row_stride  = Signal(32)   # Input pixel channel byte stride (`C_stride`, 16B-aligned).
        self.k_len          = Signal(32)   # `Kh * Kw * C_k_pad` (`spatial_im2col`) or `C_k_pad` (`DW`/`Pool`).
        self.in2_base       = Signal(32)   # `[31:16] = ow_start`, `[15:0] = oh_start` (`in2_stride`[31:16] unused? No: see `out_w_cfg`).
        self.out_w_cfg      = Signal(16)   # Logical `out_w` (`>= 1`).
        self.oh_start_cfg   = Signal(16)   # Starting `oh` of row `0` in this tile.
        self.ow_start_cfg   = Signal(16)   # Starting `ow` of row `0` in this tile (`< out_w`).
        self.spatial_cfg    = Signal(32)   # `[31:16] = in_h`, `[15:0] = in_w`.
        self.window_cfg     = Signal(32)   # `[31:28]=kh, [27:24]=kw, [23:20]=sh, [19:16]=sw, [15:12]=dh, [11:8]=dw, [7:0]=aux`.
        self.win_hi4        = Signal(4)    # `quant_cfg[31:28]`: `[3]=kh[4], [2]=kw[4], [1]=sh[4], [0]=sw[4]`.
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
        self.cache_clear    = Signal()     # Force on-chip Block RAM line-buffer tag invalidation.
        self.busy           = Signal()
        self.dma_err        = Signal()

        # DMA read command / data interface (connects to `main_rd_cmd` / `main_rd_data` when active).
        self.rd_cmd         = stream.Endpoint(make_dma_cmd_layout(addr_bits))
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
        win_kh5     = Signal(5)
        win_kw5     = Signal(5)
        win_sh5     = Signal(5)
        win_sw5     = Signal(5)
        win_dh4     = Signal(4)
        win_dw4     = Signal(4)
        aux_mode    = Signal(8)
        is_global   = Signal()
        excl_pad    = Signal()
        pool_bypass = Signal()
        aux_c_reset = Signal()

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
            win_kh5.eq(Cat(win_kh4, self.win_hi4[3])),
            win_kw5.eq(Cat(win_kw4, self.win_hi4[2])),
            win_sh5.eq(Cat(win_sh4, self.win_hi4[1])),
            win_sw5.eq(Cat(win_sw4, self.win_hi4[0])),
            win_dh4.eq(self.window_cfg[12:16]),
            win_dw4.eq(self.window_cfg[8:12]),
            aux_mode.eq(self.window_cfg[0:8]),
            is_global.eq((aux_mode & SPATIAL_AUX_GLOBAL_POOL) != 0),
            excl_pad.eq((aux_mode & SPATIAL_AUX_EXCLUDE_PAD) != 0),
            pool_bypass.eq((aux_mode & SPATIAL_AUX_POOL_BYPASS) != 0),
            aux_c_reset.eq((aux_mode & SPATIAL_AUX_CACHE_RESET) != 0),
            self.pool_bypass_o.eq(pool_bypass),

            is_dw_op.eq(self.op_mode == int(HWOpMode.DW_CONV)),
            is_maxp_op.eq(self.op_mode == int(HWOpMode.MAXPOOL)),
            is_avgp_op.eq(self.op_mode == int(HWOpMode.AVGPOOL)),

            eff_kh.eq(Mux(is_global, in_h_u16, win_kh5)),
            eff_kw.eq(Mux(is_global, in_w_u16, win_kw5)),
            eff_sh.eq(Mux(is_global, Constant(1, 5), Mux(win_sh5 == 0, Constant(1, 5), win_sh5))),
            eff_sw.eq(Mux(is_global, Constant(1, 5), Mux(win_sw5 == 0, Constant(1, 5), win_sw5))),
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
            win_valid.eq((in_h_u16 != 0) & (in_w_u16 != 0) & (is_global | ((win_kh5 != 0) & (win_kw5 != 0)))),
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

        # Byte-mask helpers (`^ 0x80` for `UINT8`) & Latched Job Config ----------------------------
        eff_kh_r       = Signal(16, reset_less=True)
        eff_kw_r       = Signal(16, reset_less=True)
        eff_sh_r       = Signal(5,  reset_less=True)
        eff_sw_r       = Signal(5,  reset_less=True)
        eff_dh_r       = Signal(5,  reset_less=True)
        eff_dw_r       = Signal(5,  reset_less=True)
        pad_t_r        = Signal(8,  reset_less=True)
        pad_l_r        = Signal(8,  reset_less=True)
        in_h_r         = Signal(16, reset_less=True)
        in_w_r         = Signal(16, reset_less=True)
        in_base_r      = Signal(addr_bits, reset_less=True)
        in_onchip_r    = Signal(reset_less=True)
        w_onchip_r     = Signal(reset_less=True)
        in_stride_r    = Signal(32, reset_less=True)
        spatial_cfg_r  = Signal(32, reset_less=True)
        out_w_r        = Signal(16, reset_less=True)
        oh_start_r     = Signal(16, reset_less=True)
        ow_start_r     = Signal(16, reset_less=True)
        c_blks_r       = Signal(24, reset_less=True)
        accum_init_r   = Signal(reset_less=True)
        in_is_u8_r     = Signal(reset_less=True)
        w_is_u8_r      = Signal(reset_less=True)
        asym_w_zp_r    = Signal(reset_less=True)
        is_dw_r        = Signal(reset_less=True)
        is_maxp_r      = Signal(reset_less=True)
        is_avgp_r      = Signal(reset_less=True)
        excl_pad_r     = Signal(reset_less=True)
        in_zp_raw_r    = Signal(8,  reset_less=True)
        in_zp_s8_b_r   = Signal(8,  reset_less=True)
        in_zp_s8_r     = Signal((8, True))

        msb_flip_mask = Constant(int.from_bytes(b"\x80" * dma_bytes, "little"), dw)
        zp_word_s8    = Signal(dw)
        rd_word_in_s8 = Signal(dw)
        rd_word_w_s8  = Signal(dw)
        self.comb += [
            in_zp_s8_r.eq(in_zp_s8_b_r),
            zp_word_s8.eq(Cat(*[in_zp_s8_b_r for _ in range(dma_bytes)])),
            rd_word_in_s8.eq(Mux(in_is_u8_r, self.rd_data_data ^ msb_flip_mask, self.rd_data_data)),
            rd_word_w_s8.eq(Mux(w_is_u8_r,   self.rd_data_data ^ msb_flip_mask, self.rd_data_data)),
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

        # Parameterized Synchronous Block RAM Line Buffer (`sp_linebuf_mem`, `async_read=False`) ---
        #   - Capacity: `cfg.sp_linebuf_bytes` (default `16 KiB = 1024 x 128-bit = 4 RAMB36E1`).
        #   - Caches up to `LB_SLOTS = 8` full NHWC rows (`in_w * in_row_stride`) or `c_blk_off` / `TN`
        #     channel-slice rows (`in_w * TK` or `in_w * TN` via 2D `TensorDMA` burst) across both
        #     `m_tiles` (`oh` overlap) and `n_tiles` (`nt = 0 .. N_tiles - 1` weight reuse)!
        #   - Automatically falls back to direct per-pixel streaming when `sp_linebuf_bytes == 0`
        #     or ultra-wide `in_w` exceeds `slot_words`, preserving 100% 0-ULP universal support.
        has_linebuf = cfg.sp_linebuf_bytes > 0
        lb_slots    = 8
        if has_linebuf:
            raw_slot_w = max(8, (cfg.sp_linebuf_bytes // dma_bytes) // lb_slots)
            slot_bits  = max(3, (raw_slot_w & -raw_slot_w).bit_length() - 1 if (raw_slot_w & (raw_slot_w - 1)) == 0 else (bits_for(raw_slot_w) - 1))
            slot_words = 1 << slot_bits
            lb_depth   = lb_slots * slot_words
            lb_sbits   = log2_int(lb_slots)
            lb_abits   = lb_sbits + slot_bits

            lb_mem = apply_small_sync_ram_style(
                Memory(dw, lb_depth, name="sp_linebuf_mem"),
                cfg.small_ram_style,
            )
            lb_wr  = lb_mem.get_port(write_capable=True, mode=READ_FIRST)
            lb_rd  = lb_mem.get_port(async_read=False, has_re=True, mode=READ_FIRST)
            self.specials += lb_mem, lb_wr, lb_rd
        else:
            slot_bits  = 1
            slot_words = 0
            lb_sbits   = 1
            lb_abits   = 1
            lb_wr      = None
            lb_rd      = None
        self.linebuf_slot_words = slot_words

        lb_slot_valid = [Signal(name=f"sp_lb_v{s}") for s in range(lb_slots)] if has_linebuf else []
        lb_slot_ih    = [Signal(16, name=f"sp_lb_ih{s}", reset_less=True) for s in range(lb_slots)] if has_linebuf else []
        lb_slot_cblk  = [Signal(20, name=f"sp_lb_cb{s}", reset_less=True) for s in range(lb_slots)] if has_linebuf else []
        lb_rr_ptr     = Signal(lb_sbits)
        lb_ctx_valid  = Signal()
        lb_ctx_base   = Signal(addr_bits, reset_less=True)
        lb_ctx_onchip = Signal(reset_less=True)
        lb_ctx_str    = Signal(32, reset_less=True)
        lb_ctx_sp     = Signal(32, reset_less=True)
        lb_ctx_u8     = Signal(reset_less=True)
        lb_ctx_full   = Signal(reset_less=True)
        lb_ctx_slw    = Signal(8,  reset_less=True)

        lb_en_r       = Signal()
        lb_full_r     = Signal(reset_less=True)
        lb_sl_words_r = Signal(8,  reset_less=True)
        lb_row_w_r    = Signal(slot_bits + 1, reset_less=True)
        lb_fill_w_cnt = Signal(slot_bits, reset_less=True)
        lb_sel_slot   = Signal(lb_sbits, reset_less=True)
        lb_rd_off     = Signal(slot_bits, reset_less=True)
        lb_rd_re      = Signal()
        lb_wr_en      = Signal()

        # State Registers (exclusively owned by `self.fsm`, plus LUTRAM `sp_vcnt_mem`) -------------
        vcnt_mem      = Memory(16, max(2, tm), name="sp_vcnt_mem")
        vcnt_rd_port  = vcnt_mem.get_port(async_read=True)
        vcnt_wr_port  = vcnt_mem.get_port(write_capable=True)
        self.specials += vcnt_mem, vcnt_rd_port, vcnt_wr_port
        vcnt_we       = Signal()

        is_im2col_lat = Signal(reset_less=True)
        row_idx       = Signal(effm_bits, reset_less=True)
        cur_oh        = Signal(16, reset_less=True)
        cur_ow        = Signal(16, reset_less=True)
        kh_idx        = Signal(16, reset_less=True)
        kw_idx        = Signal(16, reset_less=True)
        tap_w_addr_r  = Signal(addr_bits, reset_less=True)
        c_blk_off     = Signal(32, reset_less=True)
        im_kt_rem     = Signal(24, reset_less=True)
        kw_cblks_r    = Signal(24, reset_less=True)
        beat_idx      = Signal(max(1, bits_for(max(1, buf_words - 1))), reset_less=True)
        ng_idx        = Signal(ng_bits, reset_less=True)
        in_rb_lo_r    = Signal(32, reset_less=True)
        in_rb_hi_r    = Signal(16, reset_less=True)
        in_row_bytes  = Signal(32, reset_less=True)
        in_row_bytes.attr.add("no_retiming")
        denom_cnt     = Signal(32, reset_less=True)
        first_tap     = Signal(reset_less=True)
        ih_lo_r       = Signal(32, reset_less=True)
        ih_hi_r       = Signal(16, reset_less=True)
        iw_lo_r       = Signal(32, reset_less=True)
        iw_hi_r       = Signal(16, reset_less=True)
        ih_off_r      = Signal(32, reset_less=True)
        iw_off_r      = Signal(32, reset_less=True)
        pix_addr_r    = Signal(addr_bits, reset_less=True)
        cur_vcnt_r    = Signal(16, reset_less=True)
        in_stride_w_r = Signal(slot_bits, reset_less=True)

        # Pipelined 64-bit border-exclude divider registers (`AVGPOOL` + `excl_pad`).
        div_lane_idx  = Signal(max(1, bits_for(ln - 1)), reset_less=True)
        div_bit_cnt   = Signal(6, reset_less=True)
        div_neg       = Signal(reset_less=True)
        div_rem       = Signal(64, reset_less=True)
        div_num_sh    = Signal(64, reset_less=True)
        div_den_u32   = Signal(32, reset_less=True)
        div_quot      = Signal(32, reset_less=True)
        excl_old_r    = Signal((32, True), reset_less=True)
        excl_vcnt_zp  = Signal((32, True), reset_less=True)
        excl_den_zp   = Signal((32, True), reset_less=True)
        excl_diff_r   = Signal((32, True), reset_less=True)
        excl_num_sc_r = Signal((64, True), reset_less=True)
        div_res_vec   = [Signal((32, True), name=f"sp_div_res_l{l}", reset_less=True) for l in range(ln)]

        # Job-constant zero-point terms shared by the border-exclude pipeline (`SP_INIT_ADD` /
        # `EXCL_CHECK_ROW`), declared ahead of the FSM state actions for early hoisting.
        in_zp_val9 = Signal((9, True))
        denom_s21  = Signal((21, True))
        self.comb += [
            in_zp_val9.eq(
                Mux(
                    in_is_u8_r,
                    Cat(in_zp_raw_r, Constant(0, 1)),
                    Cat(in_zp_s8_r, in_zp_s8_r[7]),
                )
            ),
            denom_s21.eq(Cat(denom_cnt[0:20], Constant(0, 1))),
        ]

        # Incremental Signed Coordinate & Bounds Logic (`0` DSPs in `IM2COL_COORD` / `RED_COORD`) --
        oh_start_sh_r = Signal(24,          reset_less=True)
        ow_start_sw_r = Signal(24,          reset_less=True)
        oh_sh_r       = Signal(24,          reset_less=True)
        ow_sw_r       = Signal(24,          reset_less=True)
        kh_term_r     = Signal((24, True),  reset_less=True)
        kw_term_r     = Signal((24, True),  reset_less=True)
        oh_sh_s24     = Signal((24, True))
        ow_sw_s24     = Signal((24, True))
        dh_r_s24      = Signal((24, True))
        dw_r_s24      = Signal((24, True))
        pad_t_s24     = Signal((24, True))
        pad_l_s24     = Signal((24, True))
        pad_l_r_s24   = Signal((24, True))
        in_h_s24      = Signal((24, True))
        in_w_s24      = Signal((24, True))
        ih_s24_c      = Signal((24, True))
        iw_s24_c      = Signal((24, True))
        ih_s24_r      = Signal((24, True),  reset_less=True)
        iw_s24_r      = Signal((24, True),  reset_less=True)
        in_bounds     = Signal()
        ih_u16        = Signal(16)
        iw_u16        = Signal(16)

        self.comb += [
            oh_sh_s24.eq(oh_sh_r),
            ow_sw_s24.eq(ow_sw_r),
            dh_r_s24.eq(eff_dh_r),
            dw_r_s24.eq(eff_dw_r),
            pad_t_s24.eq(pad_t_u8),
            pad_l_s24.eq(pad_l_u8),
            pad_l_r_s24.eq(pad_l_r),
            in_h_s24.eq(in_h_r),
            in_w_s24.eq(in_w_r),

            ih_s24_c.eq(oh_sh_s24 + kh_term_r),
            iw_s24_c.eq(ow_sw_s24 + kw_term_r),
            in_bounds.eq(~ih_s24_r[23] & ~iw_s24_r[23] & (ih_s24_r < in_h_s24) & (iw_s24_r < in_w_s24)),

            ih_u16.eq(ih_s24_r[0:16]),
            iw_u16.eq(iw_s24_r[0:16]),
        ]

        # Incremental `(cur_oh, cur_ow, oh_sh_r, ow_sw_r)` next-row step (`0` dividers, `0` DSPs).
        next_oh    = Signal(16)
        next_ow    = Signal(16)
        next_oh_sh = Signal(24)
        next_ow_sw = Signal(24)
        self.comb += [
            self.acc_m.eq(row_idx[:m_bits]),
            self.acc_ng.eq(ng_idx),
            If((cur_ow + 1) >= out_w_r,
                next_oh.eq(cur_oh + 1),
                next_ow.eq(0),
                next_oh_sh.eq(oh_sh_r + eff_sh_r),
                next_ow_sw.eq(0),
            ).Else(
                next_oh.eq(cur_oh),
                next_ow.eq(cur_ow + 1),
                next_oh_sh.eq(oh_sh_r),
                next_ow_sw.eq(ow_sw_r + eff_sw_r),
            ),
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

        # Pre-staged `[ln * 8]` activation register (`red_act_stg`) and per-lane signed 9-bit
        # zero-point-adjusted weight registers (`red_wd_s9_stg`) cut the `ng_idx` fanout and
        # isolate the `ng_idx` group mux and zero-point subtraction into `RED_STAGE`, ahead of
        # the `9x9` signed multiplier (`sp_sumr_l*`) evaluated in `RED_PIPE` (registered-only
        # operands, no same-cycle `asym_w_zp_r` or red weight register dependency).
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

        cur_vcnt     = Signal(16)
        vcnt_inc_val = Signal(16)
        self.comb += [
            vcnt_rd_port.adr.eq(row_idx[:m_bits]),
            cur_vcnt.eq(vcnt_rd_port.dat_r),
            vcnt_inc_val.eq(
                Mux(
                    first_tap,
                    Mux(in_bounds, Constant(1, 16), Constant(0, 16)),
                    cur_vcnt + Mux(in_bounds, Constant(1, 16), Constant(0, 16)),
                )
            ),
            vcnt_wr_port.adr.eq(row_idx[:m_bits]),
            vcnt_wr_port.dat_w.eq(vcnt_inc_val),
            vcnt_wr_port.we.eq(vcnt_we),
        ]

        self.dw_wzp_vec = Signal(tn * 8)
        grp_wzp_slice   = Signal(ln * 8)
        wzp_grp_cases   = {
            g: grp_wzp_slice.eq(self.dw_wzp_vec[g * ln * 8 : (g + 1) * ln * 8])
            for g in range(n_groups)
        }
        wzp_grp_cases["default"] = grp_wzp_slice.eq(0)
        self.comb += Case(ng_idx, wzp_grp_cases)

        red_act_stg   = Signal(ln * 8, reset_less=True)
        red_wd_s9_stg = [Signal((9, True), name=f"sp_wd9_stg_l{l}", reset_less=True) for l in range(ln)]
        red_old11_stg = [Signal((11, True), name=f"sp_old11_stg_l{l}", reset_less=True) for l in range(ln)]

        # Combinational pre-stage for `RED_STAGE`: derive the signed 9-bit zero-point-adjusted
        # depthwise weight (`wd_s9 = sign_extend9(w_s8) - sign_extend9(wz_s8)`, range
        # `[-255, +255]`) from the `ng_idx`-selected group slices and latched `asym_w_zp_r`.
        wd_s9_c = []
        for l in range(ln):
            w_c8  = Signal((8, True), name=f"sp_ws8_c_l{l}")
            wz_c8 = Signal((8, True), name=f"sp_wzs8_c_l{l}")
            w_c9  = Signal((9, True), name=f"sp_ws9_c_l{l}")
            wz_c9 = Signal((9, True), name=f"sp_wzs9_c_l{l}")
            wd_c9 = Signal((9, True), name=f"sp_wd9_c_l{l}")
            self.comb += [
                w_c8.eq(grp_w_slice[8 * l : 8 * (l + 1)]),
                wz_c8.eq(Mux(asym_w_zp_r, grp_wzp_slice[8 * l : 8 * (l + 1)], Constant(0, 8))),
                w_c9.eq(Cat(w_c8, w_c8[7])),
                wz_c9.eq(Cat(wz_c8, wz_c8[7])),
                wd_c9.eq(w_c9 - wz_c9),
            ]
            wd_s9_c.append(wd_c9)

        oob_excl_zero = Signal()
        self.comb += oob_excl_zero.eq(is_avgp_r & excl_pad_r & ~in_bounds)
        red_sums_c = [Signal((32, True), name=f"sp_sumc_l{l}") for l in range(ln)]
        red_sums_r = [Signal((32, True), name=f"sp_sumr_l{l}", reset_less=True) for l in range(ln)]

        for l in range(ln):
            x_b       = Signal(8,          name=f"sp_xb_l{l}")
            x_s8      = Signal((8, True),  name=f"sp_xs8_l{l}")
            x_u8_raw  = Signal(8,          name=f"sp_xu8_l{l}")
            x_dec32   = Signal((32, True), name=f"sp_xdec_l{l}")

            x_s9      = Signal((9, True),  name=f"sp_xs9_l{l}")
            dw_p18    = Signal((18, True), name=f"sp_dwp18_l{l}", attr={("use_dsp", "yes")})
            dw_p32    = Signal((32, True), name=f"sp_dwp32_l{l}")

            x_dec11   = Signal((11, True), name=f"sp_xdec11_l{l}")
            old_v11   = Signal((11, True), name=f"sp_old11_l{l}")
            max_dif11 = Signal((11, True), name=f"sp_mdif11_l{l}")
            pos_dif32 = Signal((32, True), name=f"sp_pdif32_l{l}")
            max_del   = Signal((32, True), name=f"sp_maxd_l{l}")
            avg_term  = Signal((32, True), name=f"sp_avgt_l{l}")

            self.comb += [
                # `pix_act_regs` stores `in ^ 0x80` when `in_is_u8 == 1`, else raw signed `int8`.
                x_b.eq(red_act_stg[8 * l : 8 * (l + 1)]),
                x_s8.eq(x_b),
                x_u8_raw.eq(x_b ^ 0x80),
                # Decoded true integer value (`0..255` when `in_is_u8`, `-128..127` when `INT8`) for `POOL`:
                x_dec32.eq(
                    Mux(
                        in_is_u8_r,
                        Cat(x_u8_raw, Constant(0, 24)),
                        Cat(x_s8, Replicate(x_s8[7], 24)),
                    )
                ),

                x_s9.eq(Cat(x_s8, x_s8[7])),
                dw_p18.eq(x_s9 * red_wd_s9_stg[l]),
                dw_p32.eq(Cat(dw_p18, Replicate(dw_p18[17], 14))),

                # Narrow 11-bit signed positive-delta `max(0, x_dec - old_v)` (`[-383, +383]`):
                # uses pre-staged `red_old11_stg` so `TileAccumulator` LUTRAM read is isolated to `RED_STAGE`.
                x_dec11.eq(x_dec32[0:11]),
                old_v11.eq(red_old11_stg[l]),
                max_dif11.eq(x_dec11 - old_v11),
                pos_dif32.eq(Mux(max_dif11[10], Constant(0, (32, True)), Cat(max_dif11, Constant(0, 21)))),
                max_del.eq(Mux(first_tap, x_dec32, pos_dif32)),
                avg_term.eq(Mux(oob_excl_zero, Constant(0, (32, True)), x_dec32)),

                If(is_dw_r,
                    red_sums_c[l].eq(dw_p32),
                ).Elif(is_maxp_r,
                    red_sums_c[l].eq(max_del),
                ).Else(
                    red_sums_c[l].eq(avg_term),
                ),
                self.acc_sums[l].eq(Mux(use_div_override, div_res_vec[l], red_sums_r[l])),
            ]

        # Unified Spatial FSM ----------------------------------------------------------------------
        # Explicit synchronous reset targets: FSM state + line-buffer state/valid/control bits
        # (`lb_slot_valid[0..7]`, `lb_rr_ptr`, `lb_ctx_valid`, `lb_en_r`; 12 targets / 19 FF bits).
        self.fsm = fsm = _ExplicitResetFSM(reset_state="IDLE")
        fsm.set_explicit_reset(
            self.reset,
            [lb_ctx_valid, lb_rr_ptr, lb_en_r, *lb_slot_valid],
        )
        self.comb += self.busy.eq(~fsm.ongoing("IDLE"))

        # Helper Case tables for indexed register arrays.
        im2col_act_adr = Signal(act_addr_bits)
        im2col_row_prod = _const_mul_u(
            self, row_idx, act_row_words, act_addr_bits, "sp_im2col_row_prod"
        )
        self.comb += [
            im2col_act_adr.eq((im2col_row_prod + beat_idx)[:act_addr_bits]),
            self.act_wr_adr.eq(im2col_act_adr),
        ]

        pix_lb_word = lb_rd.dat_r if has_linebuf else Constant(0, dw)
        pix_wr_cases = {
            b_i: NextValue(pix_act_regs[b_i], rd_word_in_s8)
            for b_i in range(buf_words)
        }
        pix_lb_wr_cases = {
            b_i: NextValue(pix_act_regs[b_i], pix_lb_word)
            for b_i in range(buf_words)
        }
        tap_w_wr_cases = {
            b_i: NextValue(tap_w_regs[b_i], rd_word_w_s8)
            for b_i in range(tn_words)
        }

        c_blks_u24 = Signal(24)
        self.comb += c_blks_u24.eq(self.in2_base[0:16])

        # Line-Buffer Geometry, Context Invalidation & Associative Tag Lookup ----------------------
        sl_words_c   = Signal(8)
        full_words_c = Signal(32)
        sl_tot_w_c   = Signal(32)
        can_full_c   = Signal()
        can_slice_c  = Signal()
        ctx_match_c  = Signal()
        lb_hit_c     = Signal()
        lb_hit_slot  = Signal(lb_sbits)
        lb_alloc_sl  = Signal(lb_sbits)
        lb_fill_addr = Signal(addr_bits, reset_less=True)
        lb_pix_off_w = Signal(slot_bits)

        c_im_words = act_row_words & 0xFF
        c_tn_words = tn_words & 0xFF
        if c_im_words == c_tn_words:
            sl_tot_prod = _const_mul_u(self, in_w_r, c_im_words, 32, "sp_sl_tot_w")
        else:
            sl_tot_w_im = _const_mul_u(self, in_w_r, c_im_words, 32, "sp_sl_tot_w_im")
            sl_tot_w_tn = _const_mul_u(self, in_w_r, c_tn_words, 32, "sp_sl_tot_w_tn")
            sl_tot_prod = Signal(32, name="sp_sl_tot_w")
            self.comb += sl_tot_prod.eq(Mux(is_im2col_lat, sl_tot_w_im, sl_tot_w_tn))

        self.comb += [
            sl_words_c.eq(Mux(is_im2col_lat, Constant(act_row_words, 8), Constant(tn_words, 8))),
            full_words_c.eq(in_row_bytes >> dma_shift),
            sl_tot_w_c.eq(sl_tot_prod),
        ]
        if has_linebuf:
            cblk_words_lo = Signal(slot_bits)
            self.comb += [
                cblk_words_lo.eq((c_blk_off >> dma_shift)[:slot_bits]),
                can_full_c.eq(is_im2col_lat & (full_words_c != 0) & (full_words_c <= slot_words)),
                can_slice_c.eq((sl_tot_w_c != 0) & (sl_tot_w_c <= slot_words)),
                ctx_match_c.eq(
                    lb_ctx_valid &
                    ~aux_c_reset &
                    (lb_ctx_base   == in_base_r) &
                    (lb_ctx_onchip == in_onchip_r) &
                    (lb_ctx_str    == in_stride_r) &
                    (lb_ctx_sp     == spatial_cfg_r) &
                    (lb_ctx_u8     == in_is_u8_r) &
                    (lb_ctx_full   == can_full_c) &
                    (lb_ctx_slw    == sl_words_c)
                ),
                lb_wr.adr.eq(Cat(lb_fill_w_cnt, lb_sel_slot)),
                lb_wr.dat_w.eq(rd_word_in_s8),
                lb_wr.we.eq(lb_wr_en),
                lb_rd.adr.eq(Cat(lb_rd_off, lb_sel_slot)),
                lb_rd.re.eq(lb_rd_re),
                lb_pix_off_w.eq(
                    Mux(
                        lb_full_r,
                        (iw_u16[:slot_bits] * in_stride_w_r + cblk_words_lo)[:slot_bits],
                        (iw_u16[:slot_bits] * lb_sl_words_r[:slot_bits])[:slot_bits],
                    )
                ),
            ]

            cblk_tag_w = Signal(20)
            self.comb += cblk_tag_w.eq(Mux(lb_full_r, Constant(0, 20), (c_blk_off >> dma_shift)[:20]))

            # Balanced 8-way hit/free priority tree preserving legacy semantics:
            #   hit  = lowest matching slot (0 if none); free = lowest invalid slot, or
            #   `lb_rr_ptr` when all 8 slots are valid (round-robin eviction).
            self.comb += _build_lb_priority_tree(
                lb_slot_valid = lb_slot_valid,
                lb_slot_ih    = lb_slot_ih,
                lb_slot_cblk  = lb_slot_cblk,
                ih_u16        = ih_u16,
                cblk_tag_w    = cblk_tag_w,
                lb_rr_ptr     = lb_rr_ptr,
                lb_hit_c      = lb_hit_c,
                lb_hit_slot   = lb_hit_slot,
                lb_alloc_sl   = lb_alloc_sl,
                lb_sbits      = lb_sbits,
                prefix        = "sp_lb_tree",
            )
        else:
            self.comb += [
                can_full_c.eq(0),
                can_slice_c.eq(0),
                ctx_match_c.eq(0),
                lb_hit_c.eq(0),
                lb_hit_slot.eq(0),
                lb_alloc_sl.eq(0),
                lb_pix_off_w.eq(0),
            ]

        latch_job_stmts = [
            NextValue(eff_kh_r,      eff_kh),
            NextValue(eff_kw_r,      eff_kw),
            NextValue(eff_sh_r,      eff_sh),
            NextValue(eff_sw_r,      eff_sw),
            NextValue(eff_dh_r,      eff_dh),
            NextValue(eff_dw_r,      eff_dw),
            NextValue(pad_t_r,       pad_t_u8),
            NextValue(pad_l_r,       pad_l_u8),
            NextValue(in_h_r,        in_h_u16),
            NextValue(in_w_r,        in_w_u16),
            NextValue(in_base_r,     self.in_base),
            NextValue(in_onchip_r,   self.in_onchip),
            NextValue(w_onchip_r,    self.weight_onchip),
            NextValue(in_stride_r,   self.in_row_stride),
            NextValue(in_stride_w_r, (self.in_row_stride >> dma_shift)[:slot_bits]),
            NextValue(spatial_cfg_r, self.spatial_cfg),
            NextValue(out_w_r,       self.out_w_cfg),
            NextValue(oh_start_r,    self.oh_start_cfg),
            NextValue(ow_start_r,    self.ow_start_cfg),
            NextValue(c_blks_r,      c_blks_u24),
            NextValue(accum_init_r,  self.accum_init),
            NextValue(in_is_u8_r,    self.in_is_u8),
            NextValue(w_is_u8_r,     self.w_is_u8),
            NextValue(asym_w_zp_r,   self.asym_w_zp),
            NextValue(is_dw_r,       is_dw_op),
            NextValue(is_maxp_r,     is_maxp_op),
            NextValue(is_avgp_r,     is_avgp_op),
            NextValue(excl_pad_r,    excl_pad),
            NextValue(in_zp_raw_r,   in_zp_raw),
            NextValue(in_zp_s8_b_r,  in_zp_s8_b),
            NextValue(kh_term_r,     -pad_t_s24),
            NextValue(kw_term_r,     -pad_l_s24),
        ]

        clr_lb_stmts = (
            [
                NextValue(lb_ctx_valid, 0),
                NextValue(lb_rr_ptr,    0),
                *[NextValue(lb_slot_valid[s], 0) for s in range(lb_slots)],
            ]
            if has_linebuf else []
        )

        fsm.act("IDLE",
            # Job configuration is latched unconditionally every IDLE cycle (depends only on
            # FSM state IDLE, not on `im2col_start`/`reduce_start`). On a start edge the current
            # inputs are captured with the same timing as before, and latched values are unused
            # while IDLE; this breaks the `reduce_start` -> high-fanout latch CE -> job-geometry
            # -> in_rb_lo_r DSP critical path.
            *latch_job_stmts,
            If(self.cache_clear,
                *clr_lb_stmts,
            ),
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

        init_oh_sh = _mul_u16_u5_shift_add(self, oh_start_r, eff_sh_r, "init_oh_sh")
        init_ow_sw = _mul_u16_u5_shift_add(self, ow_start_r, eff_sw_r, "init_ow_sw")

        sp_init_lb_stmts = (
            [
                NextValue(lb_en_r,       can_full_c | can_slice_c),
                NextValue(lb_full_r,     can_full_c),
                NextValue(lb_sl_words_r, sl_words_c),
                NextValue(lb_row_w_r,    Mux(can_full_c, full_words_c[:slot_bits + 1], sl_tot_w_c[:slot_bits + 1])),
                If(~(can_full_c | can_slice_c),
                    *clr_lb_stmts,
                ).Elif(~ctx_match_c,
                    NextValue(lb_ctx_valid,  1),
                    NextValue(lb_ctx_base,   in_base_r),
                    NextValue(lb_ctx_onchip, in_onchip_r),
                    NextValue(lb_ctx_str,    in_stride_r),
                    NextValue(lb_ctx_sp,    spatial_cfg_r),
                    NextValue(lb_ctx_u8,    in_is_u8_r),
                    NextValue(lb_ctx_full,  can_full_c),
                    NextValue(lb_ctx_slw,   sl_words_c),
                    NextValue(lb_rr_ptr,    0),
                    *[NextValue(lb_slot_valid[s], 0) for s in range(lb_slots)],
                ),
            ]
            if has_linebuf else [NextValue(lb_en_r, 0)]
        )

        fsm.act("SP_INIT",
            NextValue(in_rb_lo_r,    in_w_r * in_stride_r[0:16]),
            NextValue(in_rb_hi_r,    (in_w_r * in_stride_r[16:32])[0:16]),
            NextValue(denom_cnt,     eff_kh_r * eff_kw_r),
            NextValue(kw_cblks_r,    eff_kw_r[0:8] * c_blks_r[0:16]),
            NextValue(oh_start_sh_r, init_oh_sh),
            NextValue(ow_start_sw_r, init_ow_sw),
            NextValue(oh_sh_r,       init_oh_sh),
            NextValue(ow_sw_r,       init_ow_sw),
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextState("SP_INIT_ADD"),
            ),
        )

        fsm.act("SP_INIT_ADD",
            NextValue(in_row_bytes, in_rb_lo_r + Cat(Constant(0, 16), in_rb_hi_r)),
            If(~is_im2col_lat,
                NextValue(excl_den_zp, denom_s21 * in_zp_val9),
            ),
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextState("SP_LB_CFG"),
            ),
        )

        fsm.act("SP_LB_CFG",
            *sp_init_lb_stmts,
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(is_im2col_lat,
                NextState("IM2COL_DECODE_KT"),
            ).Elif(is_dw_r,
                NextState("RED_ISSUE_W"),
            ).Else(
                NextValue(row_idx, 0),
                NextValue(cur_oh,  oh_start_r),
                NextValue(cur_ow,  ow_start_r),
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
                NextValue(kh_term_r, kh_term_r + dh_r_s24),
            ).Elif(im_kt_rem >= c_blks_r,
                NextValue(im_kt_rem, im_kt_rem - c_blks_r),
                NextValue(kw_idx,    kw_idx + 1),
                NextValue(kw_term_r, kw_term_r + dw_r_s24),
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

        if has_linebuf:
            lb_inv_alloc_cases = {s: NextValue(lb_slot_valid[s], 0) for s in range(lb_slots)}
            lb_set_alloc_cases = {
                s: [
                    NextValue(lb_slot_valid[s], 1),
                    NextValue(lb_slot_ih[s],    ih_u16),
                    NextValue(lb_slot_cblk[s],  Mux(lb_full_r, Constant(0, 20), (c_blk_off >> dma_shift)[:20])),
                ]
                for s in range(lb_slots)
            }

            fsm.act("LB_FILL_ADD",
                NextValue(ih_off_r, ih_lo_r + Cat(Constant(0, 16), ih_hi_r)),
                If(self.dma_err,
                    NextState("IDLE"),
                ).Else(
                    NextState("LB_FILL_PREP"),
                ),
            )

            fsm.act("LB_FILL_PREP",
                NextValue(lb_fill_addr, in_base_r + ih_off_r + Mux(lb_full_r, Constant(0, 32), c_blk_off)),
                If(self.dma_err,
                    NextState("IDLE"),
                ).Else(
                    NextState("LB_FILL_ISSUE"),
                ),
            )

            fsm.act("LB_FILL_ISSUE",
                *act_issue_dma_cmd(
                    self.rd_cmd,
                    base       = lb_fill_addr,
                    row_bytes  = Mux(lb_full_r, in_row_bytes, lb_sl_words_r << dma_shift),
                    num_rows   = Mux(lb_full_r, Constant(1, 16), in_w_r),
                    row_stride = Mux(lb_full_r, in_row_bytes, in_stride_r),
                    onchip     = in_onchip_r,
                    dma_err    = self.dma_err,
                    on_ready   = [
                        NextValue(lb_fill_w_cnt, 0),
                        NextState("LB_FILL_LOAD"),
                    ],
                ),
            )

            fsm.act("LB_FILL_LOAD",
                self.rd_data_ready.eq(1),
                If(self.dma_err,
                    NextState("IDLE"),
                ).Elif(self.rd_data_valid,
                    lb_wr_en.eq(1),
                    If(lb_fill_w_cnt == (lb_row_w_r - 1),
                        Case(lb_sel_slot, lb_set_alloc_cases),
                        NextValue(lb_rr_ptr, lb_sel_slot + 1),
                        NextValue(lb_rd_off, lb_pix_off_w),
                        NextValue(beat_idx,  0),
                        If(is_im2col_lat,
                            NextState("IM2COL_LB_PRIM"),
                        ).Else(
                            NextState("RED_LB_PRIM"),
                        ),
                    ).Else(
                        NextValue(lb_fill_w_cnt, lb_fill_w_cnt + 1),
                    ),
                ),
            )

            fsm.act("IM2COL_LB_PRIM",
                lb_rd_re.eq(1),
                If(self.dma_err,
                    NextState("IDLE"),
                ).Else(
                    If(act_row_words > 1,
                        NextValue(lb_rd_off, lb_rd_off + 1),
                    ),
                    NextState("IM2COL_LB_READ"),
                ),
            )

            fsm.act("IM2COL_LB_READ",
                lb_rd_re.eq(beat_idx != (act_row_words - 1)),
                self.act_wr_en.eq(1),
                self.act_wr_dat.eq(pix_lb_word),
                If(self.dma_err,
                    NextState("IDLE"),
                ).Elif(beat_idx == (act_row_words - 1),
                    NextValue(beat_idx, 0),
                    NextValue(row_idx,  row_idx + 1),
                    NextValue(cur_oh,   next_oh),
                    NextValue(cur_ow,   next_ow),
                    NextValue(oh_sh_r,  next_oh_sh),
                    NextValue(ow_sw_r,  next_ow_sw),
                    NextState("IM2COL_COORD"),
                ).Else(
                    NextValue(beat_idx,  beat_idx + 1),
                    NextValue(lb_rd_off, lb_rd_off + 1),
                ),
            )

            fsm.act("RED_LB_PRIM",
                lb_rd_re.eq(1),
                If(self.dma_err,
                    NextState("IDLE"),
                ).Else(
                    If(tn_words > 1,
                        NextValue(lb_rd_off, lb_rd_off + 1),
                    ),
                    NextState("RED_LB_READ"),
                ),
            )

            fsm.act("RED_LB_READ",
                lb_rd_re.eq(beat_idx != (tn_words - 1)),
                Case(beat_idx, pix_lb_wr_cases),
                If(self.dma_err,
                    NextState("IDLE"),
                ).Elif(beat_idx == (tn_words - 1),
                    NextValue(ng_idx, 0),
                    NextState("RED_STAGE"),
                ).Else(
                    NextValue(beat_idx,  beat_idx + 1),
                    NextValue(lb_rd_off, lb_rd_off + 1),
                ),
            )

        ih_mul_lo_c = Signal(32)
        ih_mul_hi_c = Signal(16)
        iw_mul_lo_c = Signal(32)
        iw_mul_hi_c = Signal(16)
        self.comb += [
            ih_mul_lo_c.eq(ih_u16 * in_row_bytes[0:16]),
            ih_mul_hi_c.eq((ih_u16 * in_row_bytes[16:32])[0:16]),
            iw_mul_lo_c.eq(iw_u16 * in_stride_r[0:16]),
            iw_mul_hi_c.eq((iw_u16 * in_stride_r[16:32])[0:16]),
        ]

        mul_ih_iw_stmts = [
            NextValue(ih_lo_r, ih_mul_lo_c),
            NextValue(ih_hi_r, ih_mul_hi_c),
            NextValue(iw_lo_r, iw_mul_lo_c),
            NextValue(iw_hi_r, iw_mul_hi_c),
        ]

        im2col_miss_branch = (
            If(lb_en_r,
                If(lb_hit_c,
                    NextValue(lb_sel_slot, lb_hit_slot),
                    NextValue(lb_rd_off,   lb_pix_off_w),
                    NextValue(beat_idx,    0),
                    NextState("IM2COL_LB_PRIM"),
                ).Else(
                    Case(lb_alloc_sl, lb_inv_alloc_cases),
                    NextValue(lb_sel_slot, lb_alloc_sl),
                    NextValue(ih_lo_r,     ih_mul_lo_c),
                    NextValue(ih_hi_r,     ih_mul_hi_c),
                    NextState("LB_FILL_ADD"),
                ),
            ).Else(
                *mul_ih_iw_stmts,
                NextState("IM2COL_ADD_ADDR"),
            )
            if has_linebuf else [
                *mul_ih_iw_stmts,
                NextState("IM2COL_ADD_ADDR"),
            ]
        )

        fsm.act("IM2COL_CHECK_ROW",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(~in_bounds,
                NextValue(beat_idx, 0),
                NextState("IM2COL_FILL_ZP"),
            ).Else(
                im2col_miss_branch,
            ),
        )

        fsm.act("IM2COL_ADD_ADDR",
            NextValue(ih_off_r, ih_lo_r + Cat(Constant(0, 16), ih_hi_r)),
            NextValue(iw_off_r, iw_lo_r + Cat(Constant(0, 16), iw_hi_r)),
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextState("IM2COL_PREP_ADDR"),
            ),
        )

        fsm.act("IM2COL_PREP_ADDR",
            NextValue(pix_addr_r, in_base_r + ih_off_r + iw_off_r + c_blk_off),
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
                NextValue(oh_sh_r,  next_oh_sh),
                NextValue(ow_sw_r,  next_ow_sw),
                NextState("IM2COL_COORD"),
            ).Else(
                NextValue(beat_idx, beat_idx + 1),
            ),
        )

        fsm.act("IM2COL_ISSUE_RD",
            *act_issue_dma_cmd(
                self.rd_cmd,
                base      = pix_addr_r,
                row_bytes = tk,
                onchip    = in_onchip_r,
                dma_err   = self.dma_err,
                on_ready  = [
                    NextValue(beat_idx, 0),
                    NextState("IM2COL_LOAD_RD"),
                ],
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
                    NextValue(oh_sh_r,  next_oh_sh),
                    NextValue(ow_sw_r,  next_ow_sw),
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
            *act_issue_dma_cmd(
                self.rd_cmd,
                base      = tap_w_addr_r,
                row_bytes = tn,
                onchip    = w_onchip_r,
                dma_err   = self.dma_err,
                on_ready  = [
                    NextValue(beat_idx, 0),
                    NextState("RED_LOAD_W"),
                ],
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
                    NextValue(cur_oh,  oh_start_r),
                    NextValue(cur_ow,  ow_start_r),
                    NextValue(oh_sh_r, oh_start_sh_r),
                    NextValue(ow_sw_r, ow_start_sw_r),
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

        red_miss_branch = (
            If(lb_en_r,
                If(lb_hit_c,
                    NextValue(lb_sel_slot, lb_hit_slot),
                    NextValue(lb_rd_off,   lb_pix_off_w),
                    NextValue(beat_idx,    0),
                    NextState("RED_LB_PRIM"),
                ).Else(
                    Case(lb_alloc_sl, lb_inv_alloc_cases),
                    NextValue(lb_sel_slot, lb_alloc_sl),
                    NextValue(ih_lo_r,     ih_mul_lo_c),
                    NextValue(ih_hi_r,     ih_mul_hi_c),
                    NextState("LB_FILL_ADD"),
                ),
            ).Else(
                *mul_ih_iw_stmts,
                NextState("RED_ADD_ADDR"),
            )
            if has_linebuf else [
                *mul_ih_iw_stmts,
                NextState("RED_ADD_ADDR"),
            ]
        )

        fsm.act("RED_CHECK_ROW",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                If(is_avgp_r & excl_pad_r,
                    vcnt_we.eq(1),
                ),
                If(~in_bounds,
                    *[
                        NextValue(pix_act_regs[i], Mux(is_maxp_r, msb_flip_mask, zp_word_s8))
                        for i in range(tn_words)
                    ],
                    NextValue(ng_idx, 0),
                    NextState("RED_STAGE"),
                ).Else(
                    red_miss_branch,
                ),
            ),
        )

        fsm.act("RED_ADD_ADDR",
            NextValue(ih_off_r, ih_lo_r + Cat(Constant(0, 16), ih_hi_r)),
            NextValue(iw_off_r, iw_lo_r + Cat(Constant(0, 16), iw_hi_r)),
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextState("RED_PREP_ADDR"),
            ),
        )

        fsm.act("RED_PREP_ADDR",
            NextValue(pix_addr_r, in_base_r + ih_off_r + iw_off_r),
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextState("RED_ISSUE_ACT"),
            ),
        )

        fsm.act("RED_ISSUE_ACT",
            *act_issue_dma_cmd(
                self.rd_cmd,
                base      = pix_addr_r,
                row_bytes = tn,
                onchip    = in_onchip_r,
                dma_err   = self.dma_err,
                on_ready  = [
                    NextValue(beat_idx, 0),
                    NextState("RED_LOAD_ACT"),
                ],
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
                    NextState("RED_STAGE"),
                ).Else(
                    NextValue(beat_idx, beat_idx + 1),
                ),
            ),
        )

        fsm.act("RED_STAGE",
            NextValue(red_act_stg, grp_act_slice),
            *[NextValue(red_wd_s9_stg[l], wd_s9_c[l]) for l in range(ln)],
            *[NextValue(red_old11_stg[l], self.accum_old_i[l][0:11]) for l in range(ln)],
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextState("RED_PIPE"),
            ),
        )

        fsm.act("RED_PIPE",
            *[NextValue(red_sums_r[l], red_sums_c[l]) for l in range(ln)],
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextState("RED_ACCUM"),
            ),
        )

        fsm.act("RED_ACCUM",
            self.acc_valid.eq(1),
            self.acc_init.eq(Mux(is_maxp_r, first_tap, accum_init_r & first_tap)),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(ng_idx == (n_groups - 1),
                NextValue(ng_idx,  0),
                NextValue(row_idx, row_idx + 1),
                NextValue(cur_oh,  next_oh),
                NextValue(cur_ow,  next_ow),
                NextValue(oh_sh_r, next_oh_sh),
                NextValue(ow_sw_r, next_ow_sw),
                NextState("RED_COORD"),
            ).Else(
                NextValue(ng_idx, ng_idx + 1),
                NextState("RED_STAGE"),
            ),
        )

        fsm.act("RED_NEXT_TAP",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif((kw_idx + 1) >= eff_kw_r,
                NextValue(kw_idx,    0),
                NextValue(kw_term_r, -pad_l_r_s24),
                If((kh_idx + 1) >= eff_kh_r,
                    If(is_avgp_r & excl_pad_r,
                        NextValue(row_idx, 0),
                        NextState("EXCL_LATCH_ROW"),
                    ).Else(
                        self.reduce_done.eq(1),
                        NextState("IDLE"),
                    ),
                ).Else(
                    NextValue(kh_idx,       kh_idx + 1),
                    NextValue(kh_term_r,    kh_term_r + dh_r_s24),
                    NextValue(tap_w_addr_r, tap_w_addr_r + tn),
                    NextValue(first_tap,    0),
                    If(is_dw_r,
                        NextState("RED_ISSUE_W"),
                    ).Else(
                        NextValue(row_idx, 0),
                        NextValue(cur_oh,  oh_start_r),
                        NextValue(cur_ow,  ow_start_r),
                        NextValue(oh_sh_r, oh_start_sh_r),
                        NextValue(ow_sw_r, ow_start_sw_r),
                        NextState("RED_COORD"),
                    ),
                ),
            ).Else(
                NextValue(kw_idx,       kw_idx + 1),
                NextValue(kw_term_r,    kw_term_r + dw_r_s24),
                NextValue(tap_w_addr_r, tap_w_addr_r + tn),
                NextValue(first_tap,    0),
                If(is_dw_r,
                    NextState("RED_ISSUE_W"),
                ).Else(
                    NextValue(row_idx, 0),
                    NextValue(cur_oh,  oh_start_r),
                    NextValue(cur_ow,  ow_start_r),
                    NextValue(oh_sh_r, oh_start_sh_r),
                    NextValue(ow_sw_r, ow_start_sw_r),
                    NextState("RED_COORD"),
                ),
            ),
        )

        # ------------------------------------------------------------------------------------------
        # Pipelined Border-Exclude Normalization (`AVGPOOL` with `count_include_pad == 0`):
        #   5 registered stages (`EXCL_LATCH_ROW -> EXCL_CHECK_ROW -> EXCL_PREP_0..3`) before 64-bit
        #   sequential divider so zero 16:1 muxes, DSPs, or 64-bit adders chain combinationally.
        # ------------------------------------------------------------------------------------------
        eff_den_u16   = Signal(16)
        excl_diff_s64 = Signal((64, True))
        denom_s64     = Signal((64, True))
        excl_abs_u64  = Signal(64)

        self.comb += [
            eff_den_u16.eq(Mux(cur_vcnt_r == 0, Constant(1, 16), cur_vcnt_r)),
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
        self.comb += [
            eff_den_s17.eq(Cat(eff_den_u16, Constant(0, 1))),
        ]

        fsm.act("EXCL_LATCH_ROW",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(row_idx >= self.eff_m,
                self.reduce_done.eq(1),
                NextState("IDLE"),
            ).Else(
                NextValue(cur_vcnt_r, cur_vcnt),
                NextState("EXCL_CHECK_ROW"),
            ),
        )

        fsm.act("EXCL_CHECK_ROW",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(eff_den_u16 == denom_cnt,
                NextValue(row_idx, row_idx + 1),
                NextState("EXCL_LATCH_ROW"),
            ).Else(
                NextValue(excl_vcnt_zp, Cat(eff_den_u16, Constant(0, 1)) * in_zp_val9),
                NextValue(ng_idx,       0),
                NextValue(div_lane_idx, 0),
                NextValue(div_den_u32,  eff_den_u16),
                NextState("EXCL_PREP_0"),
            ),
        )

        fsm.act("EXCL_PREP_0",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(excl_old_r,   div_cur_old),
                NextState("EXCL_PREP_1"),
            ),
        )

        fsm.act("EXCL_PREP_1",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(excl_diff_r, excl_old_r - excl_vcnt_zp),
                NextState("EXCL_PREP_2"),
            ),
        )

        fsm.act("EXCL_PREP_2",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(excl_num_sc_r, excl_diff_r * denom_s21),
                NextState("EXCL_PREP_3"),
            ),
        )

        fsm.act("EXCL_PREP_3",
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
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(ng_idx == (n_groups - 1),
                NextValue(ng_idx,  0),
                NextValue(row_idx, row_idx + 1),
                NextState("EXCL_LATCH_ROW"),
            ).Else(
                NextValue(ng_idx,       ng_idx + 1),
                NextValue(div_lane_idx, 0),
                NextState("EXCL_PREP_0"),
            ),
        )

        # Stall Telemetry --------------------------------------------------------------------------
        lb_rd_wait = fsm.ongoing("LB_FILL_LOAD") if has_linebuf else 0
        rd_wait = (
            lb_rd_wait |
            fsm.ongoing("IM2COL_LOAD_RD") |
            fsm.ongoing("RED_LOAD_W") |
            fsm.ongoing("RED_LOAD_ACT")
        )
        self.comb += self.rd_stall.eq(
            (self.rd_cmd.valid & ~self.rd_cmd.ready) |
            (rd_wait & ~self.rd_data_valid)
        )
