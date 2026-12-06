#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""On-chip table, Ping-Pong tile buffer, and output stream word-packer wrappers (Unit U4)."""

from migen import *

from litex.gen import *

from litexnn.common import (
    LOWBIT_GROUP_ENTRY_BYTES,
    HardwareConfig,
    align_up,
)


# 1. Banked Per-Channel Epilogue Parameter Table Buffer --------------------------------------------

class EpilogueParamBuffer(LiteXModule):
    """Banked per-channel `(bias, mult, shift, wzp)` table memories, loader unpacker & drain muxes.

    Encapsulates `drain_lanes` banks of `epi_bias_b*`, `epi_mult_b*`, `epi_shift_b*`, and optional
    `epi_wzp_b*` memories, plus scalar `ch0_*` / `ch1_*` broadcast registers (`GEMM`, `BMM_DYN`,
    `SPATIAL2D`, `ELEMWISE_ADD/MUL`) and optional depthwise `dw_wzp_arr` registers.
    """
    def __init__(
        self,
        cfg:             HardwareConfig,
        drain_lanes:     int,
        has_pointwise:   bool,
        has_wzp:         bool,
        has_spatial2d:   bool,
        has_transformer: bool,
    ):
        tn        = cfg.tile_n
        dw        = cfg.dma_bus_width
        dma_bytes = dw // 8
        n_vecs    = tn // drain_lanes
        nvec_bits = max(1, bits_for(n_vecs - 1))

        epi_bank_depth  = max(2, n_vecs)
        epi_addr_bits   = max(1, bits_for(epi_bank_depth - 1))
        epi_lane_bits   = max(1, bits_for(max(1, drain_lanes - 1)))
        u32_per_beat    = dw // 32
        epi_read_bytes  = align_up(12 * tn, dma_bytes)
        epi_total_beats = epi_read_bytes // dma_bytes
        epi_fast_unpack = (u32_per_beat <= (3 * drain_lanes))
        bmm_epi1_bytes  = align_up(16, dma_bytes)
        bmm_epi1_beats  = bmm_epi1_bytes // dma_bytes
        pw_epi_bytes    = align_up(24, dma_bytes)
        pw_epi_beats    = pw_epi_bytes // dma_bytes

        self.epi_read_bytes  = epi_read_bytes
        self.epi_total_beats = epi_total_beats
        self.epi_fast_unpack = epi_fast_unpack

        # Loader control & DMA data inputs/outputs.
        self.load_reset         = Signal()
        self.load_step          = Signal()
        self.rd_data_bits       = Signal(dw)
        self.is_bmm_scalar      = Signal()
        self.is_pw_epi          = Signal()
        self.cmd_bytes          = Signal(32)
        self.rd_data_ready_unit = Signal()
        self.load_done          = Signal()

        # Shared scalar `ch0` / `ch1` registers (exposed for `PointwiseEngine` `ADD`/`MUL`).
        self.ch0_bias  = Signal((32, True), reset_less=True)
        self.ch0_mult  = Signal((32, True), reset_less=True)
        self.ch0_shift = Signal(8,          reset_less=True)
        self.ch0_wzp   = Signal((8, True),  reset_less=True)
        self.ch1_bias  = Signal((32, True), reset_less=True)
        self.ch1_mult  = Signal((32, True), reset_less=True)
        self.ch1_shift = Signal(8,          reset_less=True)

        # Drain readout inputs & per-lane outputs.
        self.rd_n_vec    = Signal(nvec_bits)
        self.per_channel = Signal()
        self.pool_bypass = Signal()
        self.zp_i16      = Signal((16, True))
        self.bias_o      = [Signal((32, True), name=f"epi_bias_d{d}")  for d in range(drain_lanes)]
        self.mult_o      = [Signal((32, True), name=f"epi_mult_d{d}")  for d in range(drain_lanes)]
        self.shift_o     = [Signal(8,          name=f"epi_shift_d{d}") for d in range(drain_lanes)]
        self.wzp_o       = [Signal((8, True),  name=f"epi_wzp_d{d}")   for d in range(drain_lanes)]
        self.dw_wzp_vec  = Signal(8 * tn if has_spatial2d else 1)

        # # #

        epi_bias_wrs  = []
        epi_mult_wrs  = []
        epi_shift_wrs = []
        epi_wzp_wrs   = []
        epi_bias_rds  = []
        epi_mult_rds  = []
        epi_shift_rds = []
        epi_wzp_rds   = []

        for d in range(drain_lanes):
            b_mem = Memory(32, epi_bank_depth, name=f"epi_bias_b{d}")
            m_mem = Memory(32, epi_bank_depth, name=f"epi_mult_b{d}")
            s_mem = Memory(8,  epi_bank_depth, name=f"epi_shift_b{d}")

            b_wr = b_mem.get_port(write_capable=True)
            m_wr = m_mem.get_port(write_capable=True)
            s_wr = s_mem.get_port(write_capable=True)

            b_rd = b_mem.get_port(async_read=True)
            m_rd = m_mem.get_port(async_read=True)
            s_rd = s_mem.get_port(async_read=True)

            self.specials += (
                b_mem, b_wr, b_rd,
                m_mem, m_wr, m_rd,
                s_mem, s_wr, s_rd,
            )
            epi_bias_wrs.append(b_wr)
            epi_mult_wrs.append(m_wr)
            epi_shift_wrs.append(s_wr)
            epi_bias_rds.append(b_rd)
            epi_mult_rds.append(m_rd)
            epi_shift_rds.append(s_rd)

            if has_wzp:
                z_mem = Memory(8, epi_bank_depth, name=f"epi_wzp_b{d}")
                z_wr  = z_mem.get_port(write_capable=True)
                z_rd  = z_mem.get_port(async_read=True)
                self.specials += z_mem, z_wr, z_rd
                epi_wzp_wrs.append(z_wr)
                epi_wzp_rds.append(z_rd)

        dw_wzp_arr = [Signal(8, name=f"dw_wzp_c{c}", reset_less=True) for c in range(tn)] if has_spatial2d else []
        if has_spatial2d:
            self.comb += self.dw_wzp_vec.eq(
                Mux(self.per_channel, Cat(*dw_wzp_arr), Cat(*[self.ch0_wzp for _ in range(tn)]))
            )
        else:
            self.comb += self.dw_wzp_vec.eq(0)

        max_beats      = max(epi_total_beats, pw_epi_beats if has_pointwise else 1)
        epi_cmd_beats  = Signal(max(1, bits_for(max(1, max_beats))))
        epi_beat_cnt   = Signal(max(1, bits_for(max(1, max_beats - 1))))
        epi_bytes_expr = Constant(epi_read_bytes, 32)
        epi_beats_expr = Constant(epi_total_beats, epi_cmd_beats.nbits)
        if has_transformer:
            epi_bytes_expr = Mux(self.is_bmm_scalar, Constant(bmm_epi1_bytes, 32), epi_bytes_expr)
            epi_beats_expr = Mux(self.is_bmm_scalar, Constant(bmm_epi1_beats, epi_cmd_beats.nbits), epi_beats_expr)
        if has_pointwise:
            epi_bytes_expr = Mux(self.is_pw_epi, Constant(pw_epi_bytes, 32), epi_bytes_expr)
            epi_beats_expr = Mux(self.is_pw_epi, Constant(pw_epi_beats, epi_cmd_beats.nbits), epi_beats_expr)
        self.comb += [
            self.cmd_bytes.eq(epi_bytes_expr),
            epi_cmd_beats.eq(epi_beats_expr),
        ]

        # Write-Side Unpacker (`epi_fast_unpack` vs Multi-Cycle Fallback).
        if epi_fast_unpack:
            epi_beat_comb_cases = {}
            epi_fast_ch0_cases  = {}
            for b_idx in range(epi_total_beats):
                comb_stmts = []
                sync_stmts = []
                seen_ports = set()
                for j in range(u32_per_beat):
                    w_idx = b_idx * u32_per_beat + j
                    ch    = w_idx // 3
                    fld   = w_idx % 3
                    if ch >= tn:
                        continue
                    bank = ch % drain_lanes
                    row  = ch // drain_lanes
                    assert (fld, bank) not in seen_ports
                    seen_ports.add((fld, bank))
                    w32 = self.rd_data_bits[32 * j : 32 * (j + 1)]
                    if fld == 0:
                        comb_stmts += [
                            epi_bias_wrs[bank].adr.eq(row),
                            epi_bias_wrs[bank].dat_w.eq(w32),
                            epi_bias_wrs[bank].we.eq(self.load_step),
                        ]
                        if ch == 0:
                            sync_stmts.append(self.ch0_bias.eq(w32))
                        elif ch == 1 and has_pointwise:
                            sync_stmts.append(self.ch1_bias.eq(w32))
                    elif fld == 1:
                        comb_stmts += [
                            epi_mult_wrs[bank].adr.eq(row),
                            epi_mult_wrs[bank].dat_w.eq(w32),
                            epi_mult_wrs[bank].we.eq(self.load_step),
                        ]
                        if ch == 0:
                            sync_stmts.append(self.ch0_mult.eq(w32))
                        elif ch == 1 and has_pointwise:
                            sync_stmts.append(self.ch1_mult.eq(w32))
                    else:
                        comb_stmts += [
                            epi_shift_wrs[bank].adr.eq(row),
                            epi_shift_wrs[bank].dat_w.eq(w32[0:8]),
                            epi_shift_wrs[bank].we.eq(self.load_step),
                        ]
                        if has_wzp:
                            comb_stmts += [
                                epi_wzp_wrs[bank].adr.eq(row),
                                epi_wzp_wrs[bank].dat_w.eq(w32[8:16]),
                                epi_wzp_wrs[bank].we.eq(self.load_step),
                            ]
                        if ch == 0:
                            sync_stmts.append(self.ch0_shift.eq(w32[0:8]))
                            if has_wzp or has_spatial2d:
                                sync_stmts.append(self.ch0_wzp.eq(w32[8:16]))
                        elif ch == 1 and has_pointwise:
                            sync_stmts.append(self.ch1_shift.eq(w32[0:8]))
                        if has_spatial2d:
                            sync_stmts.append(dw_wzp_arr[ch].eq(w32[8:16]))
                if comb_stmts:
                    epi_beat_comb_cases[b_idx] = comb_stmts
                if sync_stmts:
                    epi_fast_ch0_cases[b_idx] = sync_stmts

            self.comb += [
                Case(epi_beat_cnt, epi_beat_comb_cases),
                self.rd_data_ready_unit.eq(1),
                self.load_done.eq(epi_beat_cnt == (epi_cmd_beats - 1)),
            ]
            self.sync += [
                If(self.load_reset,
                    epi_beat_cnt.eq(0),
                ).Elif(self.load_step,
                    Case(epi_beat_cnt, epi_fast_ch0_cases),
                    If(~self.load_done,
                        epi_beat_cnt.eq(epi_beat_cnt + 1),
                    ),
                ),
            ]
        else:
            epi_sub_idx   = Signal(max(1, bits_for(max(1, u32_per_beat - 1))))
            epi_ch_idx    = Signal(max(1, bits_for(tn)))
            epi_field_idx = Signal(2)
            epi_beat_done = Signal()
            epi_u32_word  = Signal(32)
            epi_wr_lane   = Signal(epi_lane_bits)
            epi_wr_row    = Signal(epi_addr_bits)

            epi_u32_cases = {
                idx: epi_u32_word.eq(self.rd_data_bits[32 * idx : 32 * (idx + 1)])
                for idx in range(u32_per_beat)
            }
            epi_u32_cases["default"] = epi_u32_word.eq(0)

            epi_ch_cases = {
                ch: [
                    epi_wr_lane.eq(ch % drain_lanes),
                    epi_wr_row.eq(ch // drain_lanes),
                ]
                for ch in range(tn)
            }
            epi_ch_cases["default"] = [epi_wr_lane.eq(0), epi_wr_row.eq(0)]

            epi_wr_bias_en  = Signal()
            epi_wr_mult_en  = Signal()
            epi_wr_shift_en = Signal()

            self.comb += [
                Case(epi_sub_idx, epi_u32_cases),
                Case(epi_ch_idx, epi_ch_cases),
                epi_beat_done.eq(epi_sub_idx == (u32_per_beat - 1)),
                self.rd_data_ready_unit.eq(epi_beat_done),
                self.load_done.eq(epi_beat_done & (epi_beat_cnt == (epi_cmd_beats - 1))),
                epi_wr_bias_en.eq(self.load_step & (epi_ch_idx < tn) & (epi_field_idx == 0)),
                epi_wr_mult_en.eq(self.load_step & (epi_ch_idx < tn) & (epi_field_idx == 1)),
                epi_wr_shift_en.eq(self.load_step & (epi_ch_idx < tn) & (epi_field_idx == 2)),
            ]

            for d in range(drain_lanes):
                lane_hit = Signal()
                self.comb += [
                    lane_hit.eq(epi_wr_lane == d),
                    epi_bias_wrs[d].adr.eq(epi_wr_row),
                    epi_bias_wrs[d].dat_w.eq(epi_u32_word),
                    epi_bias_wrs[d].we.eq(epi_wr_bias_en & lane_hit),
                    epi_mult_wrs[d].adr.eq(epi_wr_row),
                    epi_mult_wrs[d].dat_w.eq(epi_u32_word),
                    epi_mult_wrs[d].we.eq(epi_wr_mult_en & lane_hit),
                    epi_shift_wrs[d].adr.eq(epi_wr_row),
                    epi_shift_wrs[d].dat_w.eq(epi_u32_word[0:8]),
                    epi_shift_wrs[d].we.eq(epi_wr_shift_en & lane_hit),
                ]
                if has_wzp:
                    self.comb += [
                        epi_wzp_wrs[d].adr.eq(epi_wr_row),
                        epi_wzp_wrs[d].dat_w.eq(epi_u32_word[8:16]),
                        epi_wzp_wrs[d].we.eq(epi_wr_shift_en & lane_hit),
                    ]

            self.sync += [
                If(self.load_reset,
                    epi_sub_idx.eq(0),
                    epi_ch_idx.eq(0),
                    epi_field_idx.eq(0),
                    epi_beat_cnt.eq(0),
                ).Elif(self.load_step,
                    If(epi_ch_idx < tn,
                        If(epi_field_idx == 0,
                            If(epi_ch_idx == 0,
                                self.ch0_bias.eq(epi_u32_word),
                            ).Elif((epi_ch_idx == 1) if has_pointwise else 0,
                                self.ch1_bias.eq(epi_u32_word),
                            ),
                            epi_field_idx.eq(1),
                        ).Elif(epi_field_idx == 1,
                            If(epi_ch_idx == 0,
                                self.ch0_mult.eq(epi_u32_word),
                            ).Elif((epi_ch_idx == 1) if has_pointwise else 0,
                                self.ch1_mult.eq(epi_u32_word),
                            ),
                            epi_field_idx.eq(2),
                        ).Else(
                            If(epi_ch_idx == 0,
                                self.ch0_shift.eq(epi_u32_word[0:8]),
                                *([self.ch0_wzp.eq(epi_u32_word[8:16])] if (has_wzp or has_spatial2d) else []),
                            ).Elif((epi_ch_idx == 1) if has_pointwise else 0,
                                self.ch1_shift.eq(epi_u32_word[0:8]),
                            ),
                            *(
                                [
                                    Case(
                                        epi_ch_idx,
                                        {c: dw_wzp_arr[c].eq(epi_u32_word[8:16]) for c in range(tn)},
                                    )
                                ]
                                if has_spatial2d else []
                            ),
                            epi_field_idx.eq(0),
                            epi_ch_idx.eq(epi_ch_idx + 1),
                        ),
                    ),
                    If(epi_beat_done,
                        epi_sub_idx.eq(0),
                        If(epi_beat_cnt != (epi_cmd_beats - 1),
                            epi_beat_cnt.eq(epi_beat_cnt + 1),
                        ),
                    ).Else(
                        epi_sub_idx.eq(epi_sub_idx + 1),
                    ),
                ),
            ]

        # Drain-Side Banked Read Wiring.
        for d in range(drain_lanes):
            self.comb += [
                epi_bias_rds[d].adr.eq(self.rd_n_vec[:epi_addr_bits]),
                epi_mult_rds[d].adr.eq(self.rd_n_vec[:epi_addr_bits]),
                epi_shift_rds[d].adr.eq(self.rd_n_vec[:epi_addr_bits]),
                self.bias_o[d].eq(
                    Mux(self.pool_bypass, -self.zp_i16, Mux(self.per_channel, epi_bias_rds[d].dat_r, self.ch0_bias))
                ),
                self.mult_o[d].eq(
                    Mux(self.pool_bypass, Constant(1, (32, True)), Mux(self.per_channel, epi_mult_rds[d].dat_r, self.ch0_mult))
                ),
                self.shift_o[d].eq(
                    Mux(self.pool_bypass, Constant(0, 8), Mux(self.per_channel, epi_shift_rds[d].dat_r, self.ch0_shift))
                ),
            ]
            if has_wzp:
                self.comb += [
                    epi_wzp_rds[d].adr.eq(self.rd_n_vec[:epi_addr_bits]),
                    self.wzp_o[d].eq(Mux(self.per_channel, epi_wzp_rds[d].dat_r, self.ch0_wzp)),
                ]
            else:
                self.comb += self.wzp_o[d].eq(0)


# 2. Shared 256-Byte Programmable Activation LUT Buffer --------------------------------------------

class LutTableBuffer(LiteXModule):
    """Shared `drain_lanes x 256B` LUT memory array serving both `FUSED_LUT` and standalone `LUT_ACT`."""
    def __init__(self, dma_bus_width: int, drain_lanes: int):
        dma_bytes       = dma_bus_width // 8
        lut_total_beats = 256 // dma_bytes

        self.clear_valid  = Signal()
        self.load_reset   = Signal()
        self.load_step    = Signal()
        self.rd_data_bits = Signal(dma_bus_width)

        self.lut_valid = Signal()
        self.beat_done = Signal()
        self.load_done = Signal()
        self.rd_adrs   = [Signal(8, name=f"lut_rd_adr_d{d}") for d in range(drain_lanes)]
        self.rd_dats   = [Signal(8, name=f"lut_rd_dat_d{d}") for d in range(drain_lanes)]

        # # #

        lut_wrs = []
        lut_rds = []
        for d in range(drain_lanes):
            l_mem = Memory(8, 256, name=f"lut_mem_b{d}")
            l_wr  = l_mem.get_port(write_capable=True)
            l_rd  = l_mem.get_port(async_read=True)
            self.specials += l_mem, l_wr, l_rd
            lut_wrs.append(l_wr)
            lut_rds.append(l_rd)

        lut_beat_cnt = Signal(max(1, bits_for(max(1, lut_total_beats - 1))))
        lut_byte_sub = Signal(max(1, bits_for(max(1, dma_bytes - 1))))
        lut_wr_byte  = Signal(8)
        lut_wr_adr   = Signal(8)

        lut_byte_cases = {
            b_i: lut_wr_byte.eq(self.rd_data_bits[8 * b_i : 8 * (b_i + 1)])
            for b_i in range(dma_bytes)
        }
        lut_byte_cases["default"] = lut_wr_byte.eq(0)

        self.comb += [
            Case(lut_byte_sub, lut_byte_cases),
            lut_wr_adr.eq(lut_beat_cnt * dma_bytes + lut_byte_sub),
            self.beat_done.eq(lut_byte_sub == (dma_bytes - 1)),
            self.load_done.eq(self.beat_done & (lut_beat_cnt == (lut_total_beats - 1))),
        ]

        for d in range(drain_lanes):
            self.comb += [
                lut_wrs[d].adr.eq(lut_wr_adr),
                lut_wrs[d].dat_w.eq(lut_wr_byte),
                lut_wrs[d].we.eq(self.load_step),
                lut_rds[d].adr.eq(self.rd_adrs[d]),
                self.rd_dats[d].eq(lut_rds[d].dat_r),
            ]

        self.sync += [
            If(self.clear_valid,
                self.lut_valid.eq(0),
            ).Elif(self.load_step & self.load_done,
                self.lut_valid.eq(1),
            ),
            If(self.load_reset,
                lut_beat_cnt.eq(0),
                lut_byte_sub.eq(0),
            ).Elif(self.load_step,
                If(self.beat_done,
                    lut_byte_sub.eq(0),
                    If(lut_beat_cnt != (lut_total_beats - 1),
                        lut_beat_cnt.eq(lut_beat_cnt + 1),
                    ),
                ).Else(
                    lut_byte_sub.eq(lut_byte_sub + 1),
                ),
            ),
        ]


# 3. Ping-Pong Activation Sub-Tile Buffer ----------------------------------------------------------

class ActivationPingPongBuffer(LiteXModule):
    """Double-buffered `[TM, TK]` activation tile memory (`act_tile_mem_p{0,1}`)."""
    def __init__(
        self,
        cfg:             HardwareConfig,
        has_pointwise:   bool,
        has_spatial2d:   bool,
        has_transformer: bool,
        has_lowbit:      bool,
        double_k_4b:     bool,
    ):
        tm               = cfg.tile_m
        tk               = cfg.tile_k
        sk               = cfg.simd_k
        dw               = cfg.dma_bus_width
        dma_bytes        = dw // 8
        simd_bits        = sk * 8
        k_steps          = tk // sk
        act_row_words    = tk // dma_bytes
        act_total_words  = (tm * tk) // dma_bytes
        act_chunks_pword = dw // simd_bits
        act_mem_depth    = max(2, act_total_words)
        act_addr_bits    = max(1, bits_for(act_mem_depth - 1))
        m_bits           = max(1, bits_for(tm - 1))
        ks_bits          = max(1, bits_for(k_steps - 1))

        self.act_row_words   = act_row_words
        self.act_total_words = act_total_words
        self.act_addr_bits   = act_addr_bits

        # Main / Spatial2D / BMM write-side inputs.
        self.ld_buf         = Signal()
        self.act_wr_cnt     = Signal(act_addr_bits)
        self.act_wr_en      = Signal()
        self.main_rd_data   = Signal(dw)
        self.ld_act_off     = Signal(32)
        self.in_is_u8       = Signal()
        self.w_is_u8        = Signal()
        self.is_bmm_op      = Signal()
        self.spatial_cfg    = Signal(32)
        self.pad_zp_byte    = Signal(8)
        self.is_gemm_im2col = Signal()
        self.sp_wr_adr      = Signal(act_addr_bits)
        self.sp_wr_dat      = Signal(dw)
        self.sp_wr_en       = Signal()

        # Pointwise dual-bank (`src1 -> p0`, `src2 -> p1`) write & read inputs.
        self.pw_active  = Signal()
        self.pw_wr_buf  = Signal()
        self.pw_wr_adr  = Signal(act_addr_bits)
        self.pw_wr_en   = Signal()
        self.pw_rd_adr  = Signal(act_addr_bits)

        # Compute read-side inputs & outputs.
        self.cp_buf      = Signal()
        self.comp_m      = Signal(m_bits)
        self.comp_ks     = Signal(ks_bits)
        self.act_slice_c = Signal(simd_bits)
        self.act_hi_c    = Signal(simd_bits)
        self.rd_dat0     = Signal(dw)
        self.rd_dat1     = Signal(dw)

        # # #

        act_wr_ports = []
        act_rd_ports = []
        for buf in range(2):
            a_mem = Memory(dw, act_mem_depth, name=f"act_tile_mem_p{buf}")
            a_wr  = a_mem.get_port(write_capable=True)
            a_rd  = a_mem.get_port(async_read=True)
            self.specials += a_mem, a_wr, a_rd
            act_wr_ports.append(a_wr)
            act_rd_ports.append(a_rd)

        total_act_chunks = tm * k_steps
        act_chunk_idx    = Signal(max(1, bits_for(total_act_chunks - 1)))
        gemm_act_rd_adr  = Signal(act_addr_bits)
        act_rd_adr_0     = Signal(act_addr_bits)
        act_rd_adr_1     = Signal(act_addr_bits)
        act_sub_sel      = Signal(max(1, bits_for(max(1, act_chunks_pword - 1))))
        act_rd_word      = Signal(dw)

        act_idx_cases = {
            c_idx: [
                gemm_act_rd_adr.eq(c_idx // act_chunks_pword),
                act_sub_sel.eq(c_idx % act_chunks_pword),
            ]
            for c_idx in range(total_act_chunks)
        }
        act_idx_cases["default"] = [gemm_act_rd_adr.eq(0), act_sub_sel.eq(0)]

        act_slice_cases = {
            sub: self.act_slice_c.eq(act_rd_word[sub * simd_bits : (sub + 1) * simd_bits])
            for sub in range(act_chunks_pword)
        }
        act_slice_cases["default"] = self.act_slice_c.eq(0)

        self.comb += [
            act_chunk_idx.eq(self.comp_m * k_steps + self.comp_ks),
            Case(act_chunk_idx, act_idx_cases),
            act_rd_adr_0.eq(Mux(self.pw_active, self.pw_rd_adr, gemm_act_rd_adr) if has_pointwise else gemm_act_rd_adr),
            act_rd_adr_1.eq(Mux(self.pw_active, self.pw_rd_adr, gemm_act_rd_adr) if has_pointwise else gemm_act_rd_adr),
            act_rd_ports[0].adr.eq(act_rd_adr_0),
            act_rd_ports[1].adr.eq(act_rd_adr_1),
            self.rd_dat0.eq(act_rd_ports[0].dat_r),
            self.rd_dat1.eq(act_rd_ports[1].dat_r),
            act_rd_word.eq(Mux(self.cp_buf, self.rd_dat1, self.rd_dat0)),
            Case(act_sub_sel, act_slice_cases),
        ]

        if has_lowbit and double_k_4b:
            act_hi_cases = {
                sub: self.act_hi_c.eq(
                    act_rd_word[
                        ((sub | 1) % act_chunks_pword) * simd_bits :
                        (((sub | 1) % act_chunks_pword) + 1) * simd_bits
                    ]
                )
                for sub in range(act_chunks_pword)
            }
            act_hi_cases["default"] = self.act_hi_c.eq(0)
            self.comb += Case(act_sub_sel, act_hi_cases)
        else:
            self.comb += self.act_hi_c.eq(0)

        msb_flip_mask = Constant(int.from_bytes(b"\x80" * dma_bytes, "little"), dw)
        act_wr_p0_u8  = Signal()
        act_wr_p1_u8  = Signal()
        raw_act_dat0  = Signal(dw)
        raw_act_dat1  = Signal(dw)
        bmm_act_dat0  = Signal(dw)
        bmm_act_dat1  = Signal(dw)
        eff_act_adr   = Signal(act_addr_bits)
        eff_act_dat0  = Signal(dw)
        eff_act_dat1  = Signal(dw)
        eff_act_we    = Signal()
        eff_ld_buf    = Signal()

        self.comb += [
            act_wr_p0_u8.eq(self.in_is_u8),
            act_wr_p1_u8.eq(Mux(self.pw_active, self.w_is_u8, self.in_is_u8) if has_pointwise else self.in_is_u8),
            raw_act_dat0.eq(Mux(act_wr_p0_u8, self.main_rd_data ^ msb_flip_mask, self.main_rd_data)),
            raw_act_dat1.eq(Mux(act_wr_p1_u8, self.main_rd_data ^ msb_flip_mask, self.main_rd_data)),
        ]

        if has_transformer:
            bmm_mask_k   = Signal()
            bmm_zpa_s8_b = Signal(8)
            act_col_base = Signal(max(1, bits_for(tk)))
            self.comb += [
                bmm_mask_k.eq(~self.pw_active & self.is_bmm_op & (self.spatial_cfg != 0)),
                bmm_zpa_s8_b.eq(Mux(self.in_is_u8, self.pad_zp_byte ^ 0x80, self.pad_zp_byte)),
            ]
            if act_row_words == 1:
                self.comb += act_col_base.eq(0)
            else:
                col_base_cases = {
                    cnt_i: act_col_base.eq((cnt_i % act_row_words) * dma_bytes)
                    for cnt_i in range(act_total_words)
                }
                col_base_cases["default"] = act_col_base.eq(0)
                self.comb += Case(self.act_wr_cnt, col_base_cases)

            bmm_d0_bytes = []
            bmm_d1_bytes = []
            for j in range(dma_bytes):
                col_j = Signal(32, name=f"bmm_act_col_j{j}")
                b0_j  = Signal(8,  name=f"bmm_act_d0_b{j}")
                b1_j  = Signal(8,  name=f"bmm_act_d1_b{j}")
                self.comb += [
                    col_j.eq(self.ld_act_off + act_col_base + j),
                    b0_j.eq(Mux(bmm_mask_k & (col_j >= self.spatial_cfg), bmm_zpa_s8_b, raw_act_dat0[8 * j : 8 * (j + 1)])),
                    b1_j.eq(Mux(bmm_mask_k & (col_j >= self.spatial_cfg), bmm_zpa_s8_b, raw_act_dat1[8 * j : 8 * (j + 1)])),
                ]
                bmm_d0_bytes.append(b0_j)
                bmm_d1_bytes.append(b1_j)
            self.comb += [
                bmm_act_dat0.eq(Cat(*bmm_d0_bytes)),
                bmm_act_dat1.eq(Cat(*bmm_d1_bytes)),
            ]
        else:
            self.comb += [
                bmm_act_dat0.eq(raw_act_dat0),
                bmm_act_dat1.eq(raw_act_dat1),
            ]

        main_wr_adr  = Signal(act_addr_bits)
        main_wr_dat0 = Signal(dw)
        main_wr_dat1 = Signal(dw)
        main_wr_we   = Signal()
        if has_spatial2d:
            self.comb += [
                main_wr_adr.eq(Mux(self.is_gemm_im2col, self.sp_wr_adr, self.act_wr_cnt)),
                main_wr_dat0.eq(Mux(self.is_gemm_im2col, self.sp_wr_dat, bmm_act_dat0)),
                main_wr_dat1.eq(Mux(self.is_gemm_im2col, self.sp_wr_dat, bmm_act_dat1)),
                main_wr_we.eq(self.act_wr_en | self.sp_wr_en),
            ]
        else:
            self.comb += [
                main_wr_adr.eq(self.act_wr_cnt),
                main_wr_dat0.eq(bmm_act_dat0),
                main_wr_dat1.eq(bmm_act_dat1),
                main_wr_we.eq(self.act_wr_en),
            ]

        if has_pointwise:
            self.comb += [
                eff_act_adr.eq(Mux(self.pw_active, self.pw_wr_adr, main_wr_adr)),
                eff_act_dat0.eq(Mux(self.pw_active, raw_act_dat0, main_wr_dat0)),
                eff_act_dat1.eq(Mux(self.pw_active, raw_act_dat1, main_wr_dat1)),
                eff_act_we.eq(Mux(self.pw_active, self.pw_wr_en, main_wr_we)),
                eff_ld_buf.eq(Mux(self.pw_active, self.pw_wr_buf, self.ld_buf)),
            ]
        else:
            self.comb += [
                eff_act_adr.eq(main_wr_adr),
                eff_act_dat0.eq(main_wr_dat0),
                eff_act_dat1.eq(main_wr_dat1),
                eff_act_we.eq(main_wr_we),
                eff_ld_buf.eq(self.ld_buf),
            ]

        self.comb += [
            act_wr_ports[0].adr.eq(eff_act_adr),
            act_wr_ports[0].dat_w.eq(eff_act_dat0),
            act_wr_ports[0].we.eq(eff_act_we & (eff_ld_buf == 0)),
            act_wr_ports[1].adr.eq(eff_act_adr),
            act_wr_ports[1].dat_w.eq(eff_act_dat1),
            act_wr_ports[1].we.eq(eff_act_we & (eff_ld_buf == 1)),
        ]


# 4. Ping-Pong Weight Sub-Tile & Low-Bit Group Header Buffer ---------------------------------------

class WeightPingPongBuffer(LiteXModule):
    """Double-buffered `[TN, TK]` weight sub-tile memory (`w_tile_p{0,1}_bank*`) & `W4A8` group headers."""
    def __init__(
        self,
        cfg:             HardwareConfig,
        has_transformer: bool,
        has_lowbit:      bool,
        double_k_4b:     bool,
        lowbit_geom_ok:  bool,
    ):
        tn          = cfg.tile_n
        tk          = cfg.tile_k
        sk          = cfg.simd_k
        ln          = cfg.lanes_n
        dw          = cfg.dma_bus_width
        dma_bytes   = dw // 8
        simd_bits   = sk * 8
        w_step_bits = ln * simd_bits
        k_steps     = tk // sk
        n_groups    = tn // ln
        ks_bits     = max(1, bits_for(k_steps - 1))
        ng_bits     = max(1, bits_for(n_groups - 1))

        w_total_words = (tn * tk) // dma_bytes
        num_wsteps    = k_steps * n_groups
        wstep_bits    = max(1, bits_for(num_wsteps - 1))

        if w_step_bits >= dw:
            beats_per_wstep = w_step_bits // dw
            wsteps_per_beat = 1
            w_bank_depth    = max(2, num_wsteps)
        else:
            beats_per_wstep = 1
            wsteps_per_beat = dw // w_step_bits
            w_bank_depth    = max(2, w_total_words)

        w_bank_addr_bits = max(1, bits_for(w_bank_depth - 1))
        w_bank_sel_bits  = max(1, bits_for(max(1, beats_per_wstep - 1)))
        grp_hdr_bytes    = align_up(LOWBIT_GROUP_ENTRY_BYTES * tn, dma_bytes)
        grp_hdr_beats    = grp_hdr_bytes // dma_bytes

        self.w_total_words    = w_total_words
        self.beats_per_wstep  = beats_per_wstep
        self.w_bank_addr_bits = w_bank_addr_bits
        self.w_bank_sel_bits  = w_bank_sel_bits
        self.grp_hdr_bytes    = grp_hdr_bytes
        self.grp_hdr_beats    = grp_hdr_beats

        # Loader write inputs.
        self.ld_buf       = Signal()
        self.w_wr_idx     = Signal(w_bank_addr_bits)
        self.w_wr_bank    = Signal(w_bank_sel_bits)
        self.w_wr_en      = Signal()
        self.main_rd_data = Signal(dw)
        self.w_is_u8      = Signal()
        self.is_bmm_op    = Signal()
        self.tr_wr_idx    = Signal(w_bank_addr_bits)
        self.tr_wr_bank   = Signal(w_bank_sel_bits)
        self.tr_wr_dat    = Signal(dw)
        self.tr_wr_en     = Signal()
        self.grp_hdr_we   = Signal()
        self.grp_beat_cnt = Signal(max(1, bits_for(max(1, grp_hdr_beats - 1))))
        self.grp_copy_en  = Signal()

        # Compute read inputs & outputs.
        self.cp_buf      = Signal()
        self.comp_ks     = Signal(ks_bits)
        self.comp_ng     = Signal(ng_bits)
        self.w_is_4b     = Signal()
        self.w_step_vec  = Signal(w_step_bits)
        self.pe_s0_gmult = [Signal(10,        name=f"s0_gmult_l{l}", reset_less=True) for l in range(ln)]
        self.pe_s0_gwzp  = [Signal((6, True), name=f"s0_gwzp_l{l}",  reset_less=True) for l in range(ln)]

        # # #

        w_wr_ports = [[], []]
        w_rd_ports = [[], []]
        for buf in range(2):
            for b in range(beats_per_wstep):
                w_mem = Memory(dw, w_bank_depth, name=f"w_tile_p{buf}_bank{b}")
                w_wr  = w_mem.get_port(write_capable=True)
                w_rd  = w_mem.get_port(async_read=True)
                self.specials += w_mem, w_wr, w_rd
                w_wr_ports[buf].append(w_wr)
                w_rd_ports[buf].append(w_rd)

        w_step_idx  = Signal(wstep_bits)
        eff_comp_ks = Signal(ks_bits)
        if has_lowbit and double_k_4b:
            self.comb += eff_comp_ks.eq(Mux(self.w_is_4b, self.comp_ks >> 1, self.comp_ks))
        else:
            self.comb += eff_comp_ks.eq(self.comp_ks)
        self.comb += w_step_idx.eq(eff_comp_ks * n_groups + self.comp_ng)

        if w_step_bits >= dw:
            w_rd_words = []
            for b in range(beats_per_wstep):
                w_word_b = Signal(dw)
                self.comb += [
                    w_rd_ports[0][b].adr.eq(w_step_idx),
                    w_rd_ports[1][b].adr.eq(w_step_idx),
                    w_word_b.eq(Mux(self.cp_buf, w_rd_ports[1][b].dat_r, w_rd_ports[0][b].dat_r)),
                ]
                w_rd_words.append(w_word_b)
            self.comb += self.w_step_vec.eq(Cat(*w_rd_words))
        else:
            w_rd_adr  = Signal(w_bank_addr_bits)
            w_sub_sel = Signal(max(1, bits_for(wsteps_per_beat - 1)))
            w_idx_cases = {
                ws: [
                    w_rd_adr.eq(ws // wsteps_per_beat),
                    w_sub_sel.eq(ws % wsteps_per_beat),
                ]
                for ws in range(num_wsteps)
            }
            w_idx_cases["default"] = [w_rd_adr.eq(0), w_sub_sel.eq(0)]
            self.comb += Case(w_step_idx, w_idx_cases)

            w_word_0 = Signal(dw)
            self.comb += [
                w_rd_ports[0][0].adr.eq(w_rd_adr),
                w_rd_ports[1][0].adr.eq(w_rd_adr),
                w_word_0.eq(Mux(self.cp_buf, w_rd_ports[1][0].dat_r, w_rd_ports[0][0].dat_r)),
            ]
            w_sub_cases = {
                sub: self.w_step_vec.eq(w_word_0[sub * w_step_bits : (sub + 1) * w_step_bits])
                for sub in range(wsteps_per_beat)
            }
            w_sub_cases["default"] = self.w_step_vec.eq(0)
            self.comb += Case(w_sub_sel, w_sub_cases)

        msb_flip_mask = Constant(int.from_bytes(b"\x80" * dma_bytes, "little"), dw)
        w_wr_data     = Signal(dw)
        eff_w_idx     = Signal(w_bank_addr_bits)
        eff_w_bank    = Signal(w_bank_sel_bits)
        eff_w_dat     = Signal(dw)
        eff_w_we      = Signal()
        self.comb += w_wr_data.eq(Mux(self.w_is_u8, self.main_rd_data ^ msb_flip_mask, self.main_rd_data))

        if has_transformer:
            self.comb += [
                eff_w_idx.eq(Mux(self.is_bmm_op, self.tr_wr_idx, self.w_wr_idx)),
                eff_w_bank.eq(Mux(self.is_bmm_op, self.tr_wr_bank, self.w_wr_bank)),
                eff_w_dat.eq(Mux(self.is_bmm_op, self.tr_wr_dat, w_wr_data)),
                eff_w_we.eq(self.w_wr_en | self.tr_wr_en),
            ]
        else:
            self.comb += [
                eff_w_idx.eq(self.w_wr_idx),
                eff_w_bank.eq(self.w_wr_bank),
                eff_w_dat.eq(w_wr_data),
                eff_w_we.eq(self.w_wr_en),
            ]

        for buf in range(2):
            for b in range(beats_per_wstep):
                self.comb += [
                    w_wr_ports[buf][b].adr.eq(eff_w_idx),
                    w_wr_ports[buf][b].dat_w.eq(eff_w_dat),
                    w_wr_ports[buf][b].we.eq(eff_w_we & (self.ld_buf == buf) & (eff_w_bank == b)),
                ]

        if has_lowbit and lowbit_geom_ok:
            u16_per_beat = dw // 16
            cur_grp_mult = [Signal(10, name=f"cur_gmult_c{c}", reset_less=True) for c in range(tn)]
            cur_grp_wzp  = [Signal((6, True), name=f"cur_gwzp_c{c}", reset_less=True) for c in range(tn)]
            buf_grp_mult = [
                [Signal(10, name=f"buf{b}_gmult_c{c}", reset_less=True) for c in range(tn)]
                for b in range(2)
            ]
            buf_grp_wzp = [
                [Signal((6, True), name=f"buf{b}_gwzp_c{c}", reset_less=True) for c in range(tn)]
                for b in range(2)
            ]

            grp_mult_c = [Signal(10,        name=f"gmult_c_l{l}") for l in range(ln)]
            grp_wzp_c  = [Signal((6, True), name=f"gwzp_c_l{l}")  for l in range(ln)]

            ng_grp_cases = {}
            for ng_i in range(n_groups):
                stmts = []
                for l in range(ln):
                    ch = ng_i * ln + l
                    stmts += [
                        grp_mult_c[l].eq(Mux(self.cp_buf, buf_grp_mult[1][ch], buf_grp_mult[0][ch])),
                        grp_wzp_c[l].eq(Mux(self.cp_buf, buf_grp_wzp[1][ch], buf_grp_wzp[0][ch])),
                    ]
                ng_grp_cases[ng_i] = stmts
            ng_grp_cases["default"] = [
                *[grp_mult_c[l].eq(0) for l in range(ln)],
                *[grp_wzp_c[l].eq(0) for l in range(ln)],
            ]
            self.comb += Case(self.comp_ng, ng_grp_cases)

            self.sync += [
                *[self.pe_s0_gmult[l].eq(grp_mult_c[l]) for l in range(ln)],
                *[self.pe_s0_gwzp[l].eq(grp_wzp_c[l]) for l in range(ln)],
            ]

            grp_hdr_beat_cases = {}
            for b_i in range(grp_hdr_beats):
                b_stmts0 = []
                b_stmts1 = []
                for j in range(u16_per_beat):
                    ch = b_i * u16_per_beat + j
                    if ch >= tn:
                        continue
                    w16  = self.main_rd_data[16 * j : 16 * (j + 1)]
                    gm10 = w16[0:10]
                    gz6  = w16[10:16]
                    b_stmts0 += [
                        cur_grp_mult[ch].eq(gm10),
                        cur_grp_wzp[ch].eq(gz6),
                        buf_grp_mult[0][ch].eq(gm10),
                        buf_grp_wzp[0][ch].eq(gz6),
                    ]
                    b_stmts1 += [
                        cur_grp_mult[ch].eq(gm10),
                        cur_grp_wzp[ch].eq(gz6),
                        buf_grp_mult[1][ch].eq(gm10),
                        buf_grp_wzp[1][ch].eq(gz6),
                    ]
                grp_hdr_beat_cases[b_i] = If(self.ld_buf, *b_stmts1).Else(*b_stmts0)

            copy_grp_to_buf0 = [
                *[buf_grp_mult[0][c].eq(cur_grp_mult[c]) for c in range(tn)],
                *[buf_grp_wzp[0][c].eq(cur_grp_wzp[c])   for c in range(tn)],
            ]
            copy_grp_to_buf1 = [
                *[buf_grp_mult[1][c].eq(cur_grp_mult[c]) for c in range(tn)],
                *[buf_grp_wzp[1][c].eq(cur_grp_wzp[c])   for c in range(tn)],
            ]
            self.sync += [
                If(self.grp_hdr_we,
                    Case(self.grp_beat_cnt, grp_hdr_beat_cases),
                ).Elif(self.grp_copy_en,
                    If(self.ld_buf, *copy_grp_to_buf1).Else(*copy_grp_to_buf0),
                ),
            ]
        else:
            for l in range(ln):
                self.comb += [
                    self.pe_s0_gmult[l].eq(0),
                    self.pe_s0_gwzp[l].eq(0),
                ]


# 5. Shared Output DMA Word Packer -----------------------------------------------------------------

class OutputWordPacker(LiteXModule):
    """Packs `drain_lanes`-byte chunks into `dma_bus_width` DMA beats with backpressure hold.

    Shared across `DRAIN_OUT` (`GEMM`/`BMM_DYN`/`SPATIAL2D`), `PW_DRAIN` (`ELEMWISE_ADD/MUL`), and
    `LUT_STREAM_RUN` (`LUT_ACT`), avoiding duplicated `128`-bit output holding registers.
    """
    def __init__(self, dma_bus_width: int, drain_lanes: int):
        dma_bytes      = dma_bus_width // 8
        chunks_per_dma = dma_bytes // drain_lanes

        self.clear      = Signal()
        self.wr_ready   = Signal()
        self.push_en    = Signal()
        self.push_last  = Signal()
        self.in_bytes   = [Signal(8, name=f"pack_in_b{d}") for d in range(drain_lanes)]

        self.wr_valid   = Signal()
        self.wr_last    = Signal()
        self.wr_data    = Signal(dma_bus_width)
        self.chunk_last = Signal()
        self.last_done  = Signal()

        # # #

        pack_idx      = Signal(max(1, bits_for(max(1, chunks_per_dma - 1))))
        wr_word_bytes = [Signal(8, name=f"wr_byte{b}", reset_less=True) for b in range(dma_bytes)]

        pack_chunk_cases = {
            c: [
                wr_word_bytes[c * drain_lanes + d].eq(self.in_bytes[d])
                for d in range(drain_lanes)
            ]
            for c in range(chunks_per_dma)
        }

        self.comb += [
            self.wr_data.eq(Cat(*wr_word_bytes)),
            self.chunk_last.eq(pack_idx == (chunks_per_dma - 1)),
            self.last_done.eq(self.wr_valid & self.wr_ready & self.wr_last),
        ]

        self.sync += [
            If(self.clear,
                self.wr_valid.eq(0),
                self.wr_last.eq(0),
                pack_idx.eq(0),
            ).Else(
                If(self.wr_valid & self.wr_ready,
                    self.wr_valid.eq(0),
                ),
                If(self.push_en,
                    Case(pack_idx, pack_chunk_cases),
                    If(self.chunk_last,
                        pack_idx.eq(0),
                        self.wr_valid.eq(1),
                        self.wr_last.eq(self.push_last),
                    ).Else(
                        pack_idx.eq(pack_idx + 1),
                    ),
                ),
            ),
        ]
