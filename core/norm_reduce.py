#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Tier-3 peer streaming row-reduction engine (`LAYERNORM`, `RMSNORM`, `ROW_SOFTMAX`)."""

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream

from litenpu.common import (
    HWOpMode,
    NORM_AUX_CAUSAL_ROW_INC,
    PHYS_ADDR_BITS,
    SOFTMAX_EXP_LUT_Q16,
)
from litenpu.core.buffers import apply_small_sync_ram_style
from litenpu.core.subengine import (
    DMA_CMD_LAYOUT,
    act_issue_dma_cmd,
    make_dma_cmd_layout,
)


# Row Normalization & Softmax Peer Sub-Engine ------------------------------------------------------

class NormReduceEngine(LiteXModule):
    """Self-contained peer streaming sub-engine for `LAYERNORM`, `RMSNORM`, and `ROW_SOFTMAX`.

    Mounted onto `DMAStreamMux` inside `TileEngine` only when `HWFeature.TRANSFORMER` is active.
    Implements 0-float deterministic integer row reductions up to `max_row_bytes` (`2048` bytes),
    honoring `c_valid <= row_bytes` (`spatial_cfg[31:16] = c_valid`, `spatial_cfg[15:0] = num_rows`,
    `row_bytes = k_len`) so non-16-aligned sequence lengths (e.g. `S = 49, 50, 197`) execute 100%
    in hardware under `STRIDED_IN` / `STRIDED_OUT` with 0-ULP parity across Python, C, and RTL.

    Vivado `xsim` & 100 MHz Synthesis Timing Discipline:
      - Strict single-FSM control (`self.fsm` owns every internal register — zero multi-FSM loops).
      - All `2048`-deep memories (`row_mem`, `beta_mem`, `gamma_mem`) use synchronous BRAM read
        ports (`async_read=False`) so Vivado maps them to dedicated `RAMB36E1`/`RAMB18E1` primitives
        instead of ~2,800 LUT6s of distributed RAM.
      - Every wide multiplier (`diff * exp_mult`, `w_c * inv_out_q16`, `diff_q8^2`,
        `diff_q8 * inv_std_q20`, `norm_q16 * gamma_q16`) and the inline `SOFTMAX_EXP_LUT_Q16`
        table (`0..377`, zero `.init` files) are separated by dedicated flip-flop stages so no two
        DSP multipliers chain combinationally (`> +1.5 ns` WNS margin at `100 MHz` on 7-Series `-1`).
      - Strict AXI-Stream `wr_data` stability (`wr_word_bytes` and `wr_last_reg` are modified
        exclusively while `wr_valid_reg == 0`).
    """
    def __init__(
        self,
        dma_bus_width:   int = 128,
        tile_m:          int = 16,
        max_row_bytes:   int = 4096,
        phys_addr_width: int = PHYS_ADDR_BITS,
        small_ram_style: str = "auto",
    ):
        if dma_bus_width not in (32, 64, 128, 256):
            raise ValueError(f"dma_bus_width ({dma_bus_width}) must be 32, 64, 128, or 256.")
        dma_bytes = dma_bus_width // 8
        dma_shift = log2_int(dma_bytes)
        if max_row_bytes < dma_bytes or (max_row_bytes % dma_bytes) != 0:
            raise ValueError(
                f"max_row_bytes ({max_row_bytes}) must be a positive multiple of dma_bytes ({dma_bytes})."
            )

        self.dma_bus_width = dw = dma_bus_width
        self.dma_bytes     = dma_bytes
        self.tile_m        = tile_m
        self.max_row_bytes = max_row_bytes

        # External / Mux-facing DMA stream & handshake ports.
        cmd_layout   = make_dma_cmd_layout(phys_addr_width)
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
        self.rd_stall   = Signal()
        self.wr_stall   = Signal()
        self.cfg_ok     = Signal()

        # Configuration inputs wired from `TileEngine` CSR storage.
        self.op_mode        = Signal(5)
        self.per_channel    = Signal()
        self.in_is_u8       = Signal()
        self.out_is_u8      = Signal()
        self.m_valid        = Signal(8)
        self.in_base        = Signal(phys_addr_width)
        self.epi_base       = Signal(phys_addr_width)
        self.out_base       = Signal(phys_addr_width)
        self.in_onchip      = Signal()
        self.epi_onchip     = Signal()
        self.out_onchip     = Signal()
        self.in_row_stride  = Signal(32)
        self.out_row_stride = Signal(32)
        self.row_bytes      = Signal(32)   # `k_len` CSR: DMA-aligned bytes per row (`<= max_row_bytes`).
        self.spatial_cfg    = Signal(32)   # `[31:16] = c_valid` (`0 -> row_bytes`), `[15:0] = num_rows` (`0 -> eff_m`).
        self.window_cfg     = Signal(32)   # `[0] = NORM_AUX_CAUSAL_ROW_INC` (`ROW_SOFTMAX` causal length increment).
        self.tile_coord     = Signal(32)   # `[15:0] = max_c_valid` (`0 -> row_bytes` when `CAUSAL_ROW_INC` is set).
        self.in_zp_raw      = Signal(8)
        self.out_zp_raw     = Signal(8)
        self.clamp_min_raw  = Signal(8)
        self.clamp_max_raw  = Signal(8)

        # # #

        # Dedicated Synchronous On-Chip Row Buffer & Channel Affine BRAMs (`async_read=False`).
        col_bits = max(1, bits_for(max_row_bytes))
        adr_bits = max(1, bits_for(max_row_bytes - 1))

        row_mem = apply_small_sync_ram_style(
            Memory(8, max_row_bytes, name="norm_row_mem"),
            small_ram_style,
        )
        row_wr  = row_mem.get_port(write_capable=True)
        row_rd  = row_mem.get_port(async_read=False)

        beta_mem  = apply_small_sync_ram_style(
            Memory(32, max_row_bytes, name="norm_beta_mem"),
            small_ram_style,
        )
        beta_wr   = beta_mem.get_port(write_capable=True)
        beta_rd   = beta_mem.get_port(async_read=False)

        gamma_mem = apply_small_sync_ram_style(
            Memory(32, max_row_bytes, name="norm_gamma_mem"),
            small_ram_style,
        )
        gamma_wr  = gamma_mem.get_port(write_capable=True)
        gamma_rd  = gamma_mem.get_port(async_read=False)

        self.specials += (
            row_mem,   row_wr,   row_rd,
            beta_mem,  beta_wr,  beta_rd,
            gamma_mem, gamma_wr, gamma_rd,
        )

        # Combinational Configuration Validation (`cfg_ok`) ----------------------------------------
        effm_bits    = max(1, bits_for(tile_m))
        m_ok         = Signal()
        eff_m        = Signal(effm_bits)
        is_ln_cfg    = Signal()
        is_rms_cfg   = Signal()
        is_sm_cfg    = Signal()
        mode_ok      = Signal()
        row_aligned  = Signal()
        row_bytes_ok = Signal()
        c_valid_cfg  = Signal(32)
        c_valid_ok   = Signal()
        num_rows_cfg = Signal(16)
        rows_ok      = Signal()
        in_str_al    = Signal()
        out_str_al   = Signal()
        strides_ok   = Signal()

        c_valid_hi16    = Signal(16)
        rows_lo16       = Signal(16)
        tc_lo16         = Signal(16)
        causal_inc_cfg  = Signal()
        aux_hi_zero     = Signal()
        max_c_valid_cfg = Signal(32)
        rows_gt_1       = Signal()

        self.comb += [
            c_valid_hi16.eq(self.spatial_cfg[16:32]),
            rows_lo16.eq(self.spatial_cfg[0:16]),
            tc_lo16.eq(self.tile_coord[0:16]),
            causal_inc_cfg.eq((self.window_cfg & int(NORM_AUX_CAUSAL_ROW_INC)) != 0),
            aux_hi_zero.eq(self.window_cfg[1:8] == 0),
            max_c_valid_cfg.eq(Mux(tc_lo16 == 0, self.row_bytes, tc_lo16)),
            m_ok.eq(self.m_valid <= tile_m),
            eff_m.eq(Mux(self.m_valid == 0, Constant(tile_m, effm_bits), self.m_valid[:effm_bits])),
            is_ln_cfg.eq(self.op_mode == int(HWOpMode.LAYERNORM)),
            is_rms_cfg.eq(self.op_mode == int(HWOpMode.RMSNORM)),
            is_sm_cfg.eq(self.op_mode == int(HWOpMode.ROW_SOFTMAX)),
            mode_ok.eq(is_ln_cfg | is_rms_cfg | is_sm_cfg),
            row_aligned.eq(1 if dma_shift == 0 else (self.row_bytes[0:dma_shift] == 0)),
            row_bytes_ok.eq((self.row_bytes != 0) & (self.row_bytes <= max_row_bytes) & row_aligned),
            c_valid_cfg.eq(Mux(c_valid_hi16 == 0, self.row_bytes, c_valid_hi16)),
            c_valid_ok.eq(
                Mux(
                    causal_inc_cfg,
                    is_sm_cfg &
                    (c_valid_hi16 != 0) &
                    (c_valid_hi16 <= max_c_valid_cfg) &
                    (max_c_valid_cfg <= self.row_bytes),
                    (c_valid_hi16 == 0) |
                    (self.row_bytes[16:32] != 0) |
                    (c_valid_hi16 <= self.row_bytes[0:16]),
                )
            ),
            num_rows_cfg.eq(Mux(rows_lo16 == 0, eff_m, rows_lo16)),
            rows_ok.eq(Mux(rows_lo16 == 0, m_ok, Constant(1, 1))),
            rows_gt_1.eq(Mux(rows_lo16 == 0, eff_m > 1, rows_lo16[1:16] != 0)),
            in_str_al.eq(1 if dma_shift == 0 else (self.in_row_stride[0:dma_shift] == 0)),
            out_str_al.eq(1 if dma_shift == 0 else (self.out_row_stride[0:dma_shift] == 0)),
            strides_ok.eq(
                Mux(
                    rows_gt_1,
                    in_str_al & (self.in_row_stride >= self.row_bytes) &
                    out_str_al & (self.out_row_stride >= self.row_bytes),
                    Constant(1, 1),
                )
            ),
            self.cfg_ok.eq(mode_ok & aux_hi_zero & row_bytes_ok & c_valid_ok & rows_ok & strides_ok),
        ]

        # Decode Input / Output Zero-Points & Clamps (Latched in `IDLE` to cut CSR routing fanout) -
        in_is_u8_lat     = Signal(reset_less=True)
        in_zp_s8_r       = Signal((8, True),  reset_less=True)
        out_zp_raw_r     = Signal(8,          reset_less=True)
        tail_pad_raw_r   = Signal(8,          reset_less=True)
        out_zp_s32_r     = Signal((32, True), reset_less=True)
        cmin_s32_r       = Signal((32, True), reset_less=True)
        cmax_s32_r       = Signal((32, True), reset_less=True)
        scaled_pre_reg   = Signal((32, True), reset_less=True)

        in_zp_s8_b       = Signal(8)
        in_zp_s8_c       = Signal((8, True))
        out_zp_s8        = Signal((8, True))
        cmin_s8          = Signal((8, True))
        cmax_s8          = Signal((8, True))
        out_zp_s32_c     = Signal((32, True))
        cmin_s32_c       = Signal((32, True))
        cmax_s32_c       = Signal((32, True))
        masked_zero_b8_c = Signal(8)

        self.comb += [
            in_zp_s8_b.eq(Mux(self.in_is_u8, self.in_zp_raw ^ 0x80, self.in_zp_raw)),
            in_zp_s8_c.eq(in_zp_s8_b),
            out_zp_s8.eq(self.out_zp_raw),
            cmin_s8.eq(self.clamp_min_raw),
            cmax_s8.eq(self.clamp_max_raw),
            out_zp_s32_c.eq(
                Mux(
                    self.out_is_u8,
                    Cat(self.out_zp_raw, Constant(0, 24)),
                    Cat(out_zp_s8, Replicate(out_zp_s8[7], 24)),
                )
            ),
            cmin_s32_c.eq(
                Mux(
                    self.out_is_u8,
                    Cat(self.clamp_min_raw, Constant(0, 24)),
                    Cat(cmin_s8, Replicate(cmin_s8[7], 24)),
                )
            ),
            cmax_s32_c.eq(
                Mux(
                    self.out_is_u8,
                    Cat(self.clamp_max_raw, Constant(0, 24)),
                    Cat(cmax_s8, Replicate(cmax_s8[7], 24)),
                )
            ),
            If(out_zp_s32_c < cmin_s32_c,
                masked_zero_b8_c.eq(cmin_s32_c[0:8]),
            ).Elif(out_zp_s32_c > cmax_s32_c,
                masked_zero_b8_c.eq(cmax_s32_c[0:8]),
            ).Else(
                masked_zero_b8_c.eq(out_zp_s32_c[0:8]),
            ),
        ]

        # Latched Job Parameters & Single-FSM State Registers --------------------------------------
        u32_per_beat    = dw // 32
        is_ln_lat       = Signal()
        is_sm_lat       = Signal()
        per_ch_lat      = Signal()
        causal_inc_lat  = Signal()
        c_valid_lat     = Signal(col_bits)
        max_c_valid_lat = Signal(col_bits, reset_less=True)
        row_b_lat       = Signal(col_bits)
        num_rows_lat   = Signal(16)
        cur_row        = Signal(16)
        cur_in_addr    = Signal(phys_addr_width, reset_less=True)
        cur_out_addr   = Signal(phys_addr_width, reset_less=True)
        epi_base_lat   = Signal(phys_addr_width, reset_less=True)
        in_onchip_lat  = Signal(reset_less=True)
        epi_onchip_lat = Signal(reset_less=True)
        out_onchip_lat = Signal(reset_less=True)

        # Parameter loader registers (`ChannelEpilogue` 12B records).
        param_recs_tot  = Signal(16)
        param_bytes_tot = Signal(32)
        param_beats_tot = Signal(24)
        param_beat_cnt  = Signal(24)
        param_sub_idx   = Signal(max(1, bits_for(max(1, u32_per_beat - 1))))
        param_rec_idx   = Signal(16)
        param_fld_idx   = Signal(2)

        # Scalar Softmax / Norm parameter registers (`reset_less=True`, loaded by `LOAD_PARAMS`).
        eps_inv_u32  = Signal(32, reset_less=True)
        sm_exp_mult  = Signal(32, reset_less=True)
        sm_exp_rsh   = Signal(8,  reset_less=True)
        sm_rnd_off_r = Signal(48, reset_less=True)

        # Row scan & reduction registers (`reset_less=True`, initialized by FSM per row).
        col_idx      = Signal(col_bits, reset_less=True)
        byte_sub     = Signal(max(1, bits_for(max(1, dma_bytes - 1))), reset_less=True)
        r_max_s16    = Signal((16, True), reset_less=True)
        sum_d_s24    = Signal((24, True), reset_less=True)
        mean_neg     = Signal(reset_less=True)
        mean_q8_s20  = Signal((20, True), reset_less=True)
        sum_sq_u48   = Signal(48, reset_less=True)
        inv_std_u32  = Signal(32, reset_less=True)
        sum_w_u32    = Signal(32, reset_less=True)
        sm_den_u48   = Signal(48, reset_less=True)

        # Dedicated Pipeline Registers Separating BRAM Reads & Wide DSP Multipliers ----------------
        sm_diff_reg   = Signal(8,            reset_less=True)
        sm_mult_lat   = Signal(32,           reset_less=True)
        sm_p_lo_reg   = Signal(24,           reset_less=True)
        sm_p_hi_reg   = Signal(24,           reset_less=True)
        sm_prod_reg   = Signal(48,           reset_less=True)
        sm_nudged_reg = Signal(48,           reset_less=True)
        sm_lut_idx_r  = Signal(10,           reset_less=True)
        sm_w_reg      = Signal(17,           reset_less=True)
        sm_num_reg    = Signal(64,           reset_less=True)
        sm_q_reg      = Signal(16,           reset_less=True)

        norm_abs_reg  = Signal(20,           reset_less=True)
        norm_sq_reg   = Signal(40,           reset_less=True)
        emit_diff_reg = Signal((20, True),   reset_less=True)
        prod_norm_reg = Signal((52, True),   reset_less=True)
        norm_q16_reg  = Signal((32, True),   reset_less=True)
        gamma_lat_reg    = Signal((32, True),   reset_less=True)
        beta_lat_reg     = Signal((32, True),   reset_less=True)
        prod_aff_reg     = Signal((64, True),   reset_less=True)
        norm_clamped_reg = Signal(8,            reset_less=True)

        # Shared 64-bit Unsigned Restoring Divider & 50-bit Binary `isqrt` Registers.
        div_rem      = Signal(64, reset_less=True)
        div_sub      = Signal(64, reset_less=True)
        div_q        = Signal(32, reset_less=True)
        div_cnt      = Signal(6,  reset_less=True)

        isqrt_x      = Signal(50, reset_less=True)
        isqrt_res    = Signal(50, reset_less=True)
        isqrt_bit    = Signal(50, reset_less=True)
        isqrt_cnt    = Signal(5,  reset_less=True)

        # Output Beat Packer Registers (modified strictly when `wr_valid_reg == 0`).
        pack_sub      = Signal(max(1, bits_for(max(1, dma_bytes - 1))))
        wr_word_bytes = [Signal(8, name=f"nr_wr_b{b}", reset_less=True) for b in range(dma_bytes)]
        wr_valid_reg  = Signal()
        wr_last_reg   = Signal()

        self.comb += [
            self.wr_data.valid.eq(wr_valid_reg),
            self.wr_data.data.eq(Cat(*wr_word_bytes)),
            self.wr_data.last.eq(wr_last_reg),
        ]

        # Parameter Unpacker Wiring ----------------------------------------------------------------
        param_u32_word = Signal(32)
        u32_cases = {
            idx: param_u32_word.eq(self.rd_data.data[32 * idx : 32 * (idx + 1)])
            for idx in range(u32_per_beat)
        }
        u32_cases["default"] = param_u32_word.eq(0)
        self.comb += Case(param_sub_idx, u32_cases)

        beta_wr_en  = Signal()
        gamma_wr_en = Signal()
        aff_wr_adr  = Signal(adr_bits)
        aff_rd_adr  = Signal(adr_bits)
        self.comb += [
            aff_wr_adr.eq((param_rec_idx - 1)[:adr_bits]),
            beta_wr.adr.eq(aff_wr_adr),
            beta_wr.dat_w.eq(param_u32_word),
            beta_wr.we.eq(beta_wr_en),
            gamma_wr.adr.eq(aff_wr_adr),
            gamma_wr.dat_w.eq(param_u32_word),
            gamma_wr.we.eq(gamma_wr_en),

            aff_rd_adr.eq(Mux(per_ch_lat, col_idx[:adr_bits], Constant(0, adr_bits))),
            beta_rd.adr.eq(aff_rd_adr),
            gamma_rd.adr.eq(aff_rd_adr),
        ]

        # Row Memory Read/Write & Element Decode Wiring --------------------------------------------
        rd_beat_byte = Signal(8)
        byte_cases = {
            b_i: rd_beat_byte.eq(self.rd_data.data[8 * b_i : 8 * (b_i + 1)])
            for b_i in range(dma_bytes)
        }
        byte_cases["default"] = rd_beat_byte.eq(0)
        row_wr_en = Signal()
        self.comb += [
            Case(byte_sub, byte_cases),
            row_wr.adr.eq(col_idx[:adr_bits]),
            row_wr.dat_w.eq(rd_beat_byte),
            row_wr.we.eq(row_wr_en),
            row_rd.adr.eq(col_idx[:adr_bits]),
        ]

        # Decode incoming `rd_beat_byte` (Pass 1) and synchronous `row_rd.dat_r` (Pass 2 & Pass 3).
        in_s8_b     = Signal(8)
        in_s8       = Signal((8, True))
        in_raw_s8   = Signal((8, True))
        in_dec_s16  = Signal((16, True))
        in_d_s10    = Signal((10, True))
        in_d_s24    = Signal((24, True))

        mem_raw_b   = Signal(8)
        mem_s8_b    = Signal(8)
        mem_s8      = Signal((8, True))
        mem_raw_s8  = Signal((8, True))
        mem_dec_s16 = Signal((16, True))
        mem_d_s10   = Signal((10, True))

        self.comb += [
            in_s8_b.eq(Mux(in_is_u8_lat, rd_beat_byte ^ 0x80, rd_beat_byte)),
            in_s8.eq(in_s8_b),
            in_raw_s8.eq(rd_beat_byte),
            in_dec_s16.eq(
                Mux(
                    in_is_u8_lat,
                    Cat(rd_beat_byte, Constant(0, 8)),
                    Cat(in_raw_s8, Replicate(in_raw_s8[7], 8)),
                )
            ),
            in_d_s10.eq(in_s8 - in_zp_s8_r),
            in_d_s24.eq(in_d_s10),

            mem_raw_b.eq(row_rd.dat_r),
            mem_s8_b.eq(Mux(in_is_u8_lat, mem_raw_b ^ 0x80, mem_raw_b)),
            mem_s8.eq(mem_s8_b),
            mem_raw_s8.eq(mem_raw_b),
            mem_dec_s16.eq(
                Mux(
                    in_is_u8_lat,
                    Cat(mem_raw_b, Constant(0, 8)),
                    Cat(mem_raw_s8, Replicate(mem_raw_s8[7], 8)),
                )
            ),
            mem_d_s10.eq(mem_s8 - in_zp_s8_r),
        ]

        # Pipelined `SOFTMAX_EXP_LUT_Q16` Datapath (`mem_dec_s16 -> sm_prod_reg -> sm_lut_idx_r -> sm_w_reg`)
        sm_diff_s16  = Signal((16, True))
        sm_diff_u8   = Signal(8)
        sm_mult_u32  = Signal(32)
        sm_idx_u48   = Signal(48)
        sm_lut_idx_c = Signal(10)
        sm_w_u17_c   = Signal(17)

        sm_p_lo_c = Signal(24)
        sm_p_hi_c = Signal(24)
        self.comb += [
            sm_diff_s16.eq(r_max_s16 - mem_dec_s16),
            sm_diff_u8.eq(Mux(sm_diff_s16 <= 0, Constant(0, 8), sm_diff_s16[0:8])),
            sm_mult_u32.eq(Mux(sm_exp_mult[31] | (sm_exp_rsh > 62), Constant(0, 32), sm_exp_mult)),
            sm_p_lo_c.eq(sm_diff_reg * sm_mult_lat[0:16]),
            sm_p_hi_c.eq(sm_diff_reg * sm_mult_lat[16:32]),
        ]

        sm_rnd_off_c  = Signal(48)
        sm_nudged_u48 = Signal(48)
        sm_sh_amt6    = Signal(6)
        sm_sh_r4_s0   = Signal(48)
        sm_sh_r4_s1   = Signal(48)
        sm_sh_r4_s2   = Signal(48)

        # Row-static rounding offset one-hot decode from the `rshift` parameter word; registered
        # once per job in `PARAM_LOAD` (`sm_rnd_off_r`) so no decode mux sits in the emit path.
        sm_rnd_decode_cases = {
            rsh_i: sm_rnd_off_c.eq(Constant(1 << (rsh_i - 1), 48))
            for rsh_i in range(1, 48)
        }
        sm_rnd_decode_cases["default"] = sm_rnd_off_c.eq(Constant(0, 48))

        exp_lut_cases = {
            i: sm_w_u17_c.eq(Constant(SOFTMAX_EXP_LUT_Q16[i], 17))
            for i in range(378)
        }
        exp_lut_cases["default"] = sm_w_u17_c.eq(0)

        self.comb += [
            Case(param_u32_word[0:8], sm_rnd_decode_cases),
            sm_nudged_u48.eq(sm_prod_reg + sm_rnd_off_r),
            sm_sh_amt6.eq(sm_exp_rsh[0:6]),
            Case(sm_sh_amt6[0:2], {
                0: sm_sh_r4_s0.eq(sm_nudged_reg),
                1: sm_sh_r4_s0.eq(Cat(sm_nudged_reg[1:48], Constant(0, 1))),
                2: sm_sh_r4_s0.eq(Cat(sm_nudged_reg[2:48], Constant(0, 2))),
                3: sm_sh_r4_s0.eq(Cat(sm_nudged_reg[3:48], Constant(0, 3))),
            }),
            Case(sm_sh_amt6[2:4], {
                0: sm_sh_r4_s1.eq(sm_sh_r4_s0),
                1: sm_sh_r4_s1.eq(Cat(sm_sh_r4_s0[4:48],  Constant(0, 4))),
                2: sm_sh_r4_s1.eq(Cat(sm_sh_r4_s0[8:48],  Constant(0, 8))),
                3: sm_sh_r4_s1.eq(Cat(sm_sh_r4_s0[12:48], Constant(0, 12))),
            }),
            Case(sm_sh_amt6[4:6], {
                0: sm_sh_r4_s2.eq(sm_sh_r4_s1),
                1: sm_sh_r4_s2.eq(Cat(sm_sh_r4_s1[16:48], Constant(0, 16))),
                2: sm_sh_r4_s2.eq(Cat(sm_sh_r4_s1[32:48], Constant(0, 32))),
                3: sm_sh_r4_s2.eq(Constant(0, 48)),
            }),
            sm_idx_u48.eq(Mux(sm_exp_rsh >= 48, Constant(0, 48), sm_sh_r4_s2)),
            sm_lut_idx_c.eq(Mux(sm_idx_u48 > 512, Constant(512, 10), sm_idx_u48[0:10])),
            Case(sm_lut_idx_r, exp_lut_cases),
        ]

        # Pipelined `LAYERNORM` / `RMSNORM` Pass-2 & Pass-3 Datapath (Zero Chained Multipliers) ----
        mem_d_sh8_s20   = Signal((20, True))
        norm_diff_q8    = Signal((20, True))
        norm_abs_diff   = Signal(20)
        inv_std_s32     = Signal((32, True))
        prod_rnd_s52    = Signal((52, True))
        norm_q16_s32    = Signal((32, True))
        beta_sh16_s64   = Signal((64, True))
        acc_q32_s64     = Signal((64, True))
        acc_rnd_s64     = Signal((64, True))
        scaled_pre_s32  = Signal((32, True))
        norm_q_uzp_s32  = Signal((32, True))
        norm_clamped_b8 = Signal(8)

        self.comb += [
            mem_d_sh8_s20.eq(Cat(Constant(0, 8), mem_d_s10, Replicate(mem_d_s10[9], 2))),
            norm_diff_q8.eq(mem_d_sh8_s20 - mean_q8_s20),
            norm_abs_diff.eq(Mux(norm_diff_q8[19], (-norm_diff_q8)[0:20], norm_diff_q8[0:20])),

            inv_std_s32.eq(inv_std_u32[0:31]),
            prod_rnd_s52.eq(prod_norm_reg + Constant(1 << 11, (52, True))),
            norm_q16_s32.eq(prod_rnd_s52[12:44]),

            beta_sh16_s64.eq(Cat(Constant(0, 16), beta_lat_reg, Replicate(beta_lat_reg[31], 16))),
            acc_q32_s64.eq(prod_aff_reg + beta_sh16_s64),
            acc_rnd_s64.eq(acc_q32_s64 + Constant(1 << 31, (64, True))),
            scaled_pre_s32.eq(acc_rnd_s64[32:64]),
            norm_q_uzp_s32.eq(scaled_pre_reg + out_zp_s32_r),
            If(norm_q_uzp_s32 < cmin_s32_r,
                norm_clamped_b8.eq(cmin_s32_r[0:8]),
            ).Elif(norm_q_uzp_s32 > cmax_s32_r,
                norm_clamped_b8.eq(cmax_s32_r[0:8]),
            ).Else(
                norm_clamped_b8.eq(norm_q_uzp_s32[0:8]),
            ),
        ]

        # Softmax Pass-3 Numerator & Clamp Helpers (purely registered inputs — zero FSM loop) -----
        sm_rem0_u64    = Signal(64)
        sm_q_s32       = Signal((32, True))
        sm_clamped_b8  = Signal(8)
        self.comb += [
            sm_rem0_u64.eq(sm_num_reg + (sm_den_u48 >> 1)),
            sm_q_s32.eq(Cat(sm_q_reg, Constant(0, 16)) + out_zp_s32_r),
            If(sm_q_s32 < cmin_s32_r,
                sm_clamped_b8.eq(cmin_s32_r[0:8]),
            ).Elif(sm_q_s32 > cmax_s32_r,
                sm_clamped_b8.eq(cmax_s32_r[0:8]),
            ).Else(
                sm_clamped_b8.eq(sm_q_s32[0:8]),
            ),
        ]

        # Shared Divider & `isqrt` Step Helpers ----------------------------------------------------
        # `isqrt_res`/`isqrt_bit` have disjoint one-bit schedules by construction (bit shifts right
        # by 2 while res bits stay >= p_i+2), so the two additions are exact bitwise ORs.
        isqrt_sum_rb   = Signal(50)
        isqrt_res_sh1  = Signal(50)
        isqrt_res_take = Signal(50)
        # Explicit 51-bit / 65-bit widened subtraction exposes the borrow bit without relying on
        # assignment-context width propagation; bit50/bit64 == 0 iff minuend >= subtrahend.
        isqrt_x_ext    = Signal(51)
        isqrt_sum_ext  = Signal(51)
        isqrt_diff_u51 = Signal(51)
        div_rem_ext    = Signal(65)
        div_sub_ext    = Signal(65)
        div_diff_u65   = Signal(65)
        self.comb += [
            isqrt_sum_rb.eq(isqrt_res | isqrt_bit),
            isqrt_res_sh1.eq(isqrt_res >> 1),
            isqrt_res_take.eq(isqrt_res_sh1 | isqrt_bit),
            isqrt_x_ext.eq(Cat(isqrt_x, Constant(0, 1))),
            isqrt_sum_ext.eq(Cat(isqrt_sum_rb, Constant(0, 1))),
            isqrt_diff_u51.eq(isqrt_x_ext - isqrt_sum_ext),
            div_rem_ext.eq(Cat(div_rem, Constant(0, 1))),
            div_sub_ext.eq(Cat(div_sub, Constant(0, 1))),
            div_diff_u65.eq(div_rem_ext - div_sub_ext),
        ]

        def _divider_step_stmts():
            return [
                If(div_diff_u65[64] == 0,
                    NextValue(div_rem, div_diff_u65[0:64]),
                    NextValue(div_q,   Cat(Constant(1, 1), div_q[0:31])),
                ).Else(
                    NextValue(div_q,   Cat(Constant(0, 1), div_q[0:31])),
                ),
                NextValue(div_sub, div_sub >> 1),
                NextValue(div_cnt, div_cnt - 1),
            ]

        # Single-FSM Control -----------------------------------------------------------------------
        self.fsm = fsm = FSM(reset_state="IDLE")
        self.comb += self.busy.eq(~fsm.ongoing("IDLE"))

        start_recs  = Signal(16)
        start_pbyte = Signal(32)
        raw_pbyte   = Signal(32)
        self.comb += [
            start_recs.eq(
                Mux(
                    is_sm_cfg,
                    Constant(1, 16),
                    Constant(1, 16) + Mux(self.per_channel, c_valid_cfg[0:16], Constant(1, 16)),
                )
            ),
            raw_pbyte.eq(start_recs * 12),
            start_pbyte.eq((raw_pbyte + (dma_bytes - 1)) & ~Constant(dma_bytes - 1, 32)),
        ]

        fsm.act("IDLE",
            If(self.start,
                NextValue(is_ln_lat,       is_ln_cfg),
                NextValue(is_sm_lat,       is_sm_cfg),
                NextValue(per_ch_lat,      self.per_channel),
                NextValue(causal_inc_lat,  causal_inc_cfg),
                NextValue(in_is_u8_lat,    self.in_is_u8),
                NextValue(in_zp_s8_r,      in_zp_s8_c),
                NextValue(out_zp_raw_r,    self.out_zp_raw),
                NextValue(tail_pad_raw_r,  Mux(causal_inc_cfg, masked_zero_b8_c, self.out_zp_raw)),
                NextValue(out_zp_s32_r,    out_zp_s32_c),
                NextValue(cmin_s32_r,      cmin_s32_c),
                NextValue(cmax_s32_r,      cmax_s32_c),
                NextValue(c_valid_lat,     c_valid_cfg[:col_bits]),
                NextValue(max_c_valid_lat, max_c_valid_cfg[:col_bits]),
                NextValue(row_b_lat,       self.row_bytes[:col_bits]),
                NextValue(num_rows_lat,    num_rows_cfg),
                NextValue(cur_row,         0),
                NextValue(cur_in_addr,     self.in_base),
                NextValue(cur_out_addr,    self.out_base),
                NextValue(epi_base_lat,    self.epi_base),
                NextValue(in_onchip_lat,   self.in_onchip),
                NextValue(epi_onchip_lat,  self.epi_onchip),
                NextValue(out_onchip_lat,  self.out_onchip),
                NextValue(param_recs_tot,  start_recs),
                NextValue(param_bytes_tot, start_pbyte),
                NextValue(param_beats_tot, (start_pbyte >> dma_shift)[0:24]),
                NextValue(wr_valid_reg,    0),
                NextValue(wr_last_reg,     0),
                NextState("PARAM_ISSUE_RD"),
            ),
        )

        # 1. Load Parameter Table (`ChannelEpilogue` records from `epi_base`) ----------------------
        fsm.act("PARAM_ISSUE_RD",
            *act_issue_dma_cmd(
                self.rd_cmd,
                base      = epi_base_lat,
                row_bytes = param_bytes_tot,
                onchip    = epi_onchip_lat,
                dma_err   = self.dma_err,
                on_ready  = [
                    NextValue(param_beat_cnt, 0),
                    NextValue(param_sub_idx,  0),
                    NextValue(param_rec_idx,  0),
                    NextValue(param_fld_idx,  0),
                    NextState("PARAM_LOAD"),
                ],
            ),
        )

        param_beat_done = Signal()
        self.comb += param_beat_done.eq(param_sub_idx == (u32_per_beat - 1))

        fsm.act("PARAM_LOAD",
            self.rd_data.ready.eq(param_beat_done),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_data.valid,
                If(param_rec_idx < param_recs_tot,
                    If(param_fld_idx == 0,
                        If(param_rec_idx == 0,
                            NextValue(eps_inv_u32, param_u32_word),
                        ).Else(
                            beta_wr_en.eq(1),
                        ),
                        NextValue(param_fld_idx, 1),
                    ).Elif(param_fld_idx == 1,
                        If(param_rec_idx == 0,
                            NextValue(sm_exp_mult, param_u32_word),
                        ).Else(
                            gamma_wr_en.eq(1),
                        ),
                        NextValue(param_fld_idx, 2),
                    ).Else(
                        If(param_rec_idx == 0,
                            NextValue(sm_exp_rsh, param_u32_word[0:8]),
                            NextValue(sm_rnd_off_r, sm_rnd_off_c),
                        ),
                        NextValue(param_fld_idx, 0),
                        NextValue(param_rec_idx, param_rec_idx + 1),
                    ),
                ),
                If(param_beat_done,
                    NextValue(param_sub_idx, 0),
                    If(param_beat_cnt == (param_beats_tot - 1),
                        NextState("ROW_ISSUE_RD"),
                    ).Else(
                        NextValue(param_beat_cnt, param_beat_cnt + 1),
                    ),
                ).Else(
                    NextValue(param_sub_idx, param_sub_idx + 1),
                ),
            ),
        )

        # 2. Row DMA Read & Pass-1 Reduction (`r_max` / `sum_d` over `0 .. c_valid - 1`) -----------
        fsm.act("ROW_ISSUE_RD",
            *act_issue_dma_cmd(
                self.rd_cmd,
                base      = cur_in_addr,
                row_bytes = row_b_lat,
                onchip    = in_onchip_lat,
                dma_err   = self.dma_err,
                on_ready  = [
                    NextValue(col_idx,   0),
                    NextValue(byte_sub,  0),
                    NextValue(r_max_s16, Mux(in_is_u8_lat, Constant(0, (16, True)), Constant(-128, (16, True)))),
                    NextValue(sum_d_s24, 0),
                    NextState("ROW_LOAD_P1"),
                ],
            ),
        )

        row_beat_done = Signal()
        next_sum_d    = Signal((24, True))
        sum_d_sh8_s32 = Signal((32, True))
        abs_sum_d_u32 = Signal(32)
        self.comb += [
            row_beat_done.eq(byte_sub == (dma_bytes - 1)),
            next_sum_d.eq(Mux(col_idx < c_valid_lat, sum_d_s24 + in_d_s24, sum_d_s24)),
            sum_d_sh8_s32.eq(Cat(Constant(0, 8), sum_d_s24)),
            abs_sum_d_u32.eq(Mux(sum_d_s24[23], (-sum_d_sh8_s32)[0:32], sum_d_sh8_s32[0:32])),
        ]

        fsm.act("ROW_LOAD_P1",
            self.rd_data.ready.eq(row_beat_done),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_data.valid,
                row_wr_en.eq(1),
                If(col_idx < c_valid_lat,
                    NextValue(
                        r_max_s16,
                        Mux(col_idx == 0, in_dec_s16, Mux(in_dec_s16 > r_max_s16, in_dec_s16, r_max_s16)),
                    ),
                    NextValue(sum_d_s24, next_sum_d),
                ),
                If(row_beat_done,
                    NextValue(byte_sub, 0),
                ).Else(
                    NextValue(byte_sub, byte_sub + 1),
                ),
                If(col_idx == (row_b_lat - 1),
                    NextValue(col_idx, 0),
                    If(is_sm_lat,
                        NextValue(sum_w_u32,   0),
                        NextValue(sm_mult_lat, sm_mult_u32),
                        NextState("SM_P2_RD"),
                    ).Elif(is_ln_lat,
                        NextState("LN_MEAN_PREP"),
                    ).Else(
                        NextValue(mean_q8_s20, 0),
                        NextValue(sum_sq_u48,  0),
                        NextState("NORM_P2_RD"),
                    ),
                ).Else(
                    NextValue(col_idx, col_idx + 1),
                ),
            ),
        )

        fsm.act("LN_MEAN_PREP",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(mean_neg, sum_d_s24[23]),
                NextValue(div_rem,  abs_sum_d_u32 + (c_valid_lat >> 1)),
                NextValue(div_sub,  Cat(Constant(0, 16), c_valid_lat)),
                NextValue(div_q,    0),
                NextValue(div_cnt,  17),
                NextState("LN_MEAN_DIV"),
            ),
        )

        # 3. `ROW_SOFTMAX` Registered Pass-2 (`sum_w` over `0 .. c_valid - 1`) ---------------------
        next_sum_w = Signal(32)
        self.comb += next_sum_w.eq(sum_w_u32 + sm_w_reg)

        fsm.act("SM_P2_RD",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextState("SM_P2_DIFF"),
            ),
        )

        fsm.act("SM_P2_DIFF",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(sm_diff_reg, sm_diff_u8),
                NextState("SM_P2_MUL"),
            ),
        )

        fsm.act("SM_P2_MUL",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(sm_p_lo_reg, sm_p_lo_c),
                NextValue(sm_p_hi_reg, sm_p_hi_c),
                NextState("SM_P2_MUL_ADD"),
            ),
        )

        fsm.act("SM_P2_MUL_ADD",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(sm_prod_reg, sm_p_lo_reg + Cat(Constant(0, 16), sm_p_hi_reg)),
                NextState("SM_P2_NUDGE"),
            ),
        )

        fsm.act("SM_P2_NUDGE",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(sm_nudged_reg, sm_nudged_u48),
                NextState("SM_P2_SHIFT"),
            ),
        )

        fsm.act("SM_P2_SHIFT",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(sm_lut_idx_r, sm_lut_idx_c),
                NextState("SM_P2_LUT"),
            ),
        )

        fsm.act("SM_P2_LUT",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(sm_w_reg, sm_w_u17_c),
                NextState("SM_P2_ACC"),
            ),
        )

        fsm.act("SM_P2_ACC",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(sum_w_u32, next_sum_w),
                If(col_idx == (c_valid_lat - 1),
                    NextValue(sm_den_u48, Cat(Constant(0, 16), next_sum_w)),
                    NextState("ROW_ISSUE_WR"),
                ).Else(
                    NextValue(col_idx, col_idx + 1),
                    NextState("SM_P2_RD"),
                ),
            ),
        )

        # 4. `LAYERNORM` / `RMSNORM` Mean, Registered Pass-2 Variance, `isqrt` & Reciprocal --------
        div_q_s20 = Signal((20, True))
        self.comb += div_q_s20.eq(div_q[0:19])

        fsm.act("LN_MEAN_DIV",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(div_cnt == 0,
                NextValue(mean_q8_s20, Mux(mean_neg, -div_q_s20, div_q_s20)),
                NextValue(col_idx,     0),
                NextValue(sum_sq_u48,  0),
                NextState("NORM_P2_RD"),
            ).Else(
                *_divider_step_stmts(),
            ),
        )

        next_sum_sq = Signal(48)
        self.comb += next_sum_sq.eq(sum_sq_u48 + norm_sq_reg)

        fsm.act("NORM_P2_RD",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextState("NORM_P2_DIFF"),
            ),
        )

        fsm.act("NORM_P2_DIFF",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(norm_abs_reg, norm_abs_diff),
                NextState("NORM_P2_SQ"),
            ),
        )

        fsm.act("NORM_P2_SQ",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(norm_sq_reg, norm_abs_reg * norm_abs_reg),
                NextState("NORM_P2_ACC"),
            ),
        )

        fsm.act("NORM_P2_ACC",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                NextValue(sum_sq_u48, next_sum_sq),
                If(col_idx == (c_valid_lat - 1),
                    NextValue(div_rem, next_sum_sq + (c_valid_lat >> 1)),
                    NextValue(div_sub, Cat(Constant(0, 31), c_valid_lat)),
                    NextValue(div_q,   0),
                    NextValue(div_cnt, 32),
                    NextState("NORM_VAR_DIV"),
                ).Else(
                    NextValue(col_idx, col_idx + 1),
                    NextState("NORM_P2_RD"),
                ),
            ),
        )

        eff_eps_u32 = Signal(32)
        var_q16_u34 = Signal(34)
        self.comb += [
            eff_eps_u32.eq(Mux(eps_inv_u32 == 0, Constant(1, 32), eps_inv_u32)),
            var_q16_u34.eq(div_q + eff_eps_u32),
        ]

        fsm.act("NORM_VAR_DIV",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(div_cnt == 0,
                NextValue(isqrt_x,   Cat(Constant(0, 16), var_q16_u34)),
                NextValue(isqrt_res, 0),
                NextValue(isqrt_bit, Constant(1 << 48, 50)),
                NextValue(isqrt_cnt, 25),
                NextState("NORM_ISQRT"),
            ).Else(
                *_divider_step_stmts(),
            ),
        )

        std_nz_u32 = Signal(32)
        self.comb += std_nz_u32.eq(Mux(isqrt_res == 0, Constant(1, 32), isqrt_res[0:32]))

        fsm.act("NORM_ISQRT",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(isqrt_cnt == 0,
                NextValue(div_rem, Constant(1 << 36, 64) + (std_nz_u32 >> 1)),
                NextValue(div_sub, Cat(Constant(0, 28), std_nz_u32)),
                NextValue(div_q,   0),
                NextValue(div_cnt, 29),
                NextState("NORM_INV_DIV"),
            ).Else(
                If(isqrt_diff_u51[50] == 0,
                    NextValue(isqrt_x,   isqrt_diff_u51[0:50]),
                    NextValue(isqrt_res, isqrt_res_take),
                ).Else(
                    NextValue(isqrt_res, isqrt_res_sh1),
                ),
                NextValue(isqrt_bit, isqrt_bit >> 2),
                NextValue(isqrt_cnt, isqrt_cnt - 1),
            ),
        )

        fsm.act("NORM_INV_DIV",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(div_cnt == 0,
                NextValue(inv_std_u32, div_q),
                NextState("ROW_ISSUE_WR"),
            ).Else(
                *_divider_step_stmts(),
            ),
        )

        # 5. Row Write Command & Registered Pass-3 Element Emission --------------------------------
        fsm.act("ROW_ISSUE_WR",
            *act_issue_dma_cmd(
                self.wr_cmd,
                base      = cur_out_addr,
                row_bytes = row_b_lat,
                onchip    = out_onchip_lat,
                dma_err   = self.dma_err,
                on_ready  = [
                    NextValue(col_idx,      0),
                    NextValue(pack_sub,     0),
                    NextValue(wr_valid_reg, 0),
                    NextValue(wr_last_reg,  0),
                    If(is_sm_lat,
                        NextState("SM_EMIT_WAIT"),
                    ).Else(
                        NextState("NORM_EMIT_WAIT"),
                    ),
                ],
            ),
        )

        is_last_col = Signal()
        self.comb += is_last_col.eq(col_idx == (row_b_lat - 1))

        def _advance_pack_stmts(byte_expr, next_state_on_col):
            byte_cases_upd = {
                b_i: NextValue(wr_word_bytes[b_i], byte_expr)
                for b_i in range(dma_bytes)
            }
            return [
                Case(pack_sub, byte_cases_upd),
                If(pack_sub == (dma_bytes - 1),
                    NextValue(pack_sub,     0),
                    NextValue(wr_valid_reg, 1),
                    NextValue(wr_last_reg,  is_last_col),
                ).Else(
                    NextValue(pack_sub, pack_sub + 1),
                ),
                If(~is_last_col,
                    NextValue(col_idx, col_idx + 1),
                ),
                *(
                    [NextState(next_state_on_col)]
                    if next_state_on_col is not None else []
                ),
            ]

        gamma_s32_rd = Signal((32, True))
        beta_s32_rd  = Signal((32, True))
        self.comb += [
            gamma_s32_rd.eq(gamma_rd.dat_r),
            beta_s32_rd.eq(Mux(is_ln_lat, beta_rd.dat_r, Constant(0, (32, True)))),
        ]

        fsm.act("NORM_EMIT_WAIT",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Elif(wr_valid_reg,
                If(self.wr_data.ready,
                    NextValue(wr_valid_reg, 0),
                    If(wr_last_reg,
                        NextState("ROW_NEXT"),
                    ),
                ),
            ).Elif(col_idx >= c_valid_lat,
                *_advance_pack_stmts(out_zp_raw_r, None),
            ).Else(
                # Synchronous `row_rd`, `gamma_rd`, `beta_rd` latch `col_idx` on this edge!
                NextState("NORM_EMIT_DIFF"),
            ),
        )

        fsm.act("NORM_EMIT_DIFF",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Else(
                NextValue(emit_diff_reg, norm_diff_q8),
                NextValue(gamma_lat_reg, gamma_s32_rd),
                NextValue(beta_lat_reg,  beta_s32_rd),
                NextState("NORM_EMIT_MUL1"),
            ),
        )

        fsm.act("NORM_EMIT_MUL1",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Else(
                NextValue(prod_norm_reg, emit_diff_reg * inv_std_s32),
                NextState("NORM_EMIT_RND"),
            ),
        )

        fsm.act("NORM_EMIT_RND",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Else(
                NextValue(norm_q16_reg, norm_q16_s32),
                NextState("NORM_EMIT_MUL2"),
            ),
        )

        fsm.act("NORM_EMIT_MUL2",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Else(
                NextValue(prod_aff_reg, norm_q16_reg * gamma_lat_reg),
                NextState("NORM_EMIT_ADD"),
            ),
        )

        fsm.act("NORM_EMIT_ADD",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Else(
                NextValue(scaled_pre_reg, scaled_pre_s32),
                NextState("NORM_EMIT_CLAMP"),
            ),
        )

        fsm.act("NORM_EMIT_CLAMP",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Else(
                NextValue(norm_clamped_reg, norm_clamped_b8),
                NextState("NORM_EMIT_PACK"),
            ),
        )

        fsm.act("NORM_EMIT_PACK",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Else(
                *_advance_pack_stmts(norm_clamped_reg, "NORM_EMIT_WAIT"),
            ),
        )

        sm_den_sh9 = Signal(64)
        self.comb += sm_den_sh9.eq(Cat(Constant(0, 9), sm_den_u48))

        fsm.act("SM_EMIT_WAIT",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Elif(wr_valid_reg,
                If(self.wr_data.ready,
                    NextValue(wr_valid_reg, 0),
                    If(wr_last_reg,
                        NextState("ROW_NEXT"),
                    ),
                ),
            ).Elif(col_idx >= c_valid_lat,
                *_advance_pack_stmts(tail_pad_raw_r, None),
            ).Else(
                # Synchronous `row_rd` latches `col_idx` on this edge!
                NextState("SM_EMIT_DIFF"),
            ),
        )

        fsm.act("SM_EMIT_DIFF",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Else(
                NextValue(sm_diff_reg, sm_diff_u8),
                NextState("SM_EMIT_MUL"),
            ),
        )

        fsm.act("SM_EMIT_MUL",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Else(
                NextValue(sm_p_lo_reg, sm_p_lo_c),
                NextValue(sm_p_hi_reg, sm_p_hi_c),
                NextState("SM_EMIT_MUL_ADD"),
            ),
        )

        fsm.act("SM_EMIT_MUL_ADD",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Else(
                NextValue(sm_prod_reg, sm_p_lo_reg + Cat(Constant(0, 16), sm_p_hi_reg)),
                NextState("SM_EMIT_NUDGE"),
            ),
        )

        fsm.act("SM_EMIT_NUDGE",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Else(
                NextValue(sm_nudged_reg, sm_nudged_u48),
                NextState("SM_EMIT_SHIFT"),
            ),
        )

        fsm.act("SM_EMIT_SHIFT",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Else(
                NextValue(sm_lut_idx_r, sm_lut_idx_c),
                NextState("SM_EMIT_LUT"),
            ),
        )

        fsm.act("SM_EMIT_LUT",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Else(
                NextValue(sm_w_reg, sm_w_u17_c),
                NextState("SM_EMIT_NUM"),
            ),
        )

        fsm.act("SM_EMIT_NUM",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Else(
                NextValue(sm_num_reg, sm_w_reg * eps_inv_u32),
                NextState("SM_EMIT_PREP"),
            ),
        )

        fsm.act("SM_EMIT_PREP",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Elif(sm_rem0_u64 < sm_den_u48,
                NextValue(sm_q_reg, 0),
                NextState("SM_EMIT_PACK"),
            ).Elif(sm_rem0_u64 >= sm_den_sh9,
                NextValue(sm_q_reg, 512),
                NextState("SM_EMIT_PACK"),
            ).Else(
                NextValue(div_rem, sm_rem0_u64),
                NextValue(div_sub, Cat(Constant(0, 8), sm_den_u48)),
                NextValue(div_q,   0),
                NextValue(div_cnt, 9),
                NextState("SM_EMIT_DIV"),
            ),
        )

        fsm.act("SM_EMIT_DIV",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Elif(div_cnt == 0,
                NextValue(sm_q_reg, div_q[0:16]),
                NextState("SM_EMIT_PACK"),
            ).Else(
                *_divider_step_stmts(),
            ),
        )

        fsm.act("SM_EMIT_PACK",
            If(self.dma_err,
                NextValue(wr_valid_reg, 0),
                NextState("IDLE"),
            ).Else(
                *_advance_pack_stmts(sm_clamped_b8, "SM_EMIT_WAIT"),
            ),
        )

        fsm.act("ROW_NEXT",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(cur_row == (num_rows_lat - 1),
                NextState("WAIT_WR_DRAIN"),
            ).Else(
                NextValue(cur_row,      cur_row + 1),
                NextValue(cur_in_addr,  cur_in_addr + self.in_row_stride),
                NextValue(cur_out_addr, cur_out_addr + self.out_row_stride),
                If(causal_inc_lat & (c_valid_lat < max_c_valid_lat),
                    NextValue(c_valid_lat, c_valid_lat + 1),
                ),
                NextState("ROW_ISSUE_RD"),
            ),
        )

        fsm.act("WAIT_WR_DRAIN",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.wr_done,
                self.done_pulse.eq(1),
                NextState("IDLE"),
            ),
        )

        # Stall Telemetry --------------------------------------------------------------------------
        rd_wait = fsm.ongoing("PARAM_LOAD") | fsm.ongoing("ROW_LOAD_P1")
        self.comb += [
            self.rd_stall.eq(
                (self.rd_cmd.valid & ~self.rd_cmd.ready) |
                (rd_wait & ~self.rd_data.valid)
            ),
            self.wr_stall.eq(
                (self.wr_cmd.valid & ~self.wr_cmd.ready) |
                (self.wr_data.valid & ~self.wr_data.ready) |
                (fsm.ongoing("WAIT_WR_DRAIN") & ~self.wr_done)
            ),
        ]
