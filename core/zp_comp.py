#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Asymmetric activation row-sum & dynamic weight column-sum zero-point compensation (Unit U4)."""

from migen import *

from litex.gen import *

from litexnn.common import HardwareConfig


# Signed SIMD Reduction Helper ---------------------------------------------------------------------

def _build_signed_byte_sum_tree(mod: LiteXModule, vec: Signal, count: int, prefix: str) -> Signal:
    """Build a balanced combinational signed adder tree summing `count` 8-bit lanes into `int16`."""
    terms = []
    for s in range(count):
        elem_s8 = Signal((8, True), name=f"{prefix}_e{s}")
        mod.comb += elem_s8.eq(vec[8 * s : 8 * (s + 1)])
        terms.append(elem_s8)
    while len(terms) > 1:
        nxt = []
        for i in range(0, len(terms), 2):
            if i + 1 < len(terms):
                ow = max(len(terms[i]), len(terms[i + 1])) + 1
                ps = Signal((ow, True))
                mod.comb += ps.eq(terms[i] + terms[i + 1])
                nxt.append(ps)
            else:
                nxt.append(terms[i])
        terms = nxt
    sum16 = Signal((16, True), name=f"{prefix}_s16")
    mod.comb += sum16.eq(terms[0])
    return sum16


# Zero-Point Compensator ---------------------------------------------------------------------------

class ZeroPointCompensator(LiteXModule):
    """On-the-fly row-sum (`row_sum_x`) and column-sum (`col_sum_b`) zero-point compensator.

    Tracks per-row activation sums across `K`-tiles (`POINTWISE | TRANSFORMER | LOWBIT`) and
    per-column dynamic RHS sums (`TRANSFORMER` `BMM_DYN`) in lockstep with Stage-0 PE issue,
    emitting `drain_lanes`-wide `INT32` accumulator correction terms during output tile drain:
      - `GEMM` (`asym_w_zp & ~is_grp_quant`): `corr[d] = w_zp[d] * row_sum_x[m]`
      - `BMM_DYN` (`TRANSFORMER`): `corr[d] = zp_b * row_sum_x[m] + zp_a * col_sum_b[n]`
        (the constant `K * zp_a * zp_b` cross-term is folded into scalar `epi_bias[0]`).
      - When all three features are disabled (`CORE_BASE`), elaborates to zero logic (`corr_o = 0`).
    """
    def __init__(
        self,
        cfg:             HardwareConfig,
        drain_lanes:     int,
        has_pointwise:   bool,
        has_transformer: bool,
        has_lowbit:      bool,
        double_k_4b:     bool,
    ):
        tm       = cfg.tile_m
        tn       = cfg.tile_n
        sk       = cfg.simd_k
        ln       = cfg.lanes_n
        n_groups = tn // ln
        n_vecs   = tn // drain_lanes
        sub_vecs = ln // drain_lanes

        m_bits    = max(1, bits_for(tm - 1))
        ng_bits   = max(1, bits_for(n_groups - 1))
        nvec_bits = max(1, bits_for(n_vecs - 1))
        sub_bits  = max(1, bits_for(max(1, sub_vecs - 1)))

        has_row_sum = has_pointwise or has_transformer or has_lowbit
        has_wzp     = has_pointwise or has_lowbit

        # Control & Stage-0 PE Tap Inputs.
        self.clear       = Signal()
        self.pe_s0_valid = Signal()
        self.pe_s0_init  = Signal()
        self.pe_s0_m     = Signal(m_bits)
        self.pe_s0_ng    = Signal(ng_bits)
        self.act_vec     = Signal(sk * 8)
        self.act_hi_vec  = Signal(sk * 8)
        self.w_lanes     = [Signal(sk * 8, name=f"zp_w_lane{l}") for l in range(ln)]

        # Mode & Zero-Point Configuration Inputs.
        self.w_is_4b      = Signal()
        self.is_gemm      = Signal()
        self.is_bmm_op    = Signal()
        self.asym_w_zp    = Signal()
        self.is_grp_quant = Signal()
        self.in_is_u8     = Signal()
        self.w_is_u8      = Signal()
        self.pad_zp_cfg   = Signal(32)

        # Drain Readout Inputs & Per-Lane Correction Outputs.
        self.out_m     = Signal(m_bits)
        self.out_n_vec = Signal(nvec_bits)
        self.drain_sub = Signal(sub_bits)
        self.epi_wzp_i = [Signal((8, True), name=f"zp_epi_wzp_d{d}") for d in range(drain_lanes)]
        self.corr_o    = [Signal((32, True), name=f"zp_corr_d{d}") for d in range(drain_lanes)]

        # # #

        if not has_row_sum:
            for d in range(drain_lanes):
                self.comb += self.corr_o[d].eq(0)
            return

        # 1. Activation Row-Sum Tree & RMW Memory (`row_sum_mem`).
        act_step_sum_c = Signal((16, True))
        act_step_sum_r = Signal((16, True), reset_less=True)
        lo_sum16       = _build_signed_byte_sum_tree(self, self.act_vec, sk, "rsum")

        if has_lowbit and double_k_4b:
            hi_sum16 = _build_signed_byte_sum_tree(self, self.act_hi_vec, sk, "rsum_hi")
            self.comb += act_step_sum_c.eq(
                lo_sum16 + Mux(self.w_is_4b, hi_sum16, Constant(0, (16, True)))
            )
        else:
            self.comb += act_step_sum_c.eq(lo_sum16)

        rsum_mem    = Memory(32, max(2, tm), name="row_sum_mem")
        rsum_rmw_rd = rsum_mem.get_port(async_read=True)
        rsum_drn_rd = rsum_mem.get_port(async_read=True)
        rsum_wr_prt = rsum_mem.get_port(write_capable=True)
        self.specials += rsum_mem, rsum_rmw_rd, rsum_drn_rd, rsum_wr_prt

        cur_row_sum   = Signal((32, True))
        sum_pipe_v    = Signal()
        sum_pipe_init = Signal(reset_less=True)
        sum_pipe_m    = Signal(m_bits, reset_less=True)
        sum_pipe_ng   = Signal(ng_bits, reset_less=True)
        act_step_s32  = Signal((32, True))
        rsum_old_s32  = Signal((32, True))

        self.comb += [
            rsum_drn_rd.adr.eq(self.out_m),
            cur_row_sum.eq(rsum_drn_rd.dat_r),
            act_step_s32.eq(act_step_sum_r),
            rsum_rmw_rd.adr.eq(sum_pipe_m),
            rsum_old_s32.eq(rsum_rmw_rd.dat_r),
            rsum_wr_prt.adr.eq(sum_pipe_m),
            rsum_wr_prt.dat_w.eq(Mux(sum_pipe_init, act_step_s32, rsum_old_s32 + act_step_s32)),
            rsum_wr_prt.we.eq(sum_pipe_v & (sum_pipe_ng == 0)),
        ]
        self.sync += [
            If(self.clear,
                sum_pipe_v.eq(0),
            ).Else(
                sum_pipe_v.eq(self.pe_s0_valid),
                sum_pipe_init.eq(self.pe_s0_init),
                sum_pipe_m.eq(self.pe_s0_m),
                sum_pipe_ng.eq(self.pe_s0_ng),
                act_step_sum_r.eq(act_step_sum_c),
            )
        ]

        # 2. Optional Dynamic RHS Column-Sum Trees & RMW Memories (`TRANSFORMER` `BMM_DYN`).
        if has_transformer:
            csum_rmw_rds     = []
            csum_drn_vals    = []
            csum_wr_prts     = []
            csum_ng_shift    = log2_int(sub_vecs)
            w_lane_step_c    = []
            w_lane_step_sums = [Signal((16, True), name=f"csum_step_l{l}", reset_less=True) for l in range(ln)]

            for l in range(ln):
                cmem = Memory(32, max(2, n_groups), name=f"col_sum_lane{l}")
                crd0 = cmem.get_port(async_read=True)
                crd1 = cmem.get_port(async_read=True)
                cwr  = cmem.get_port(write_capable=True)
                self.specials += cmem, crd0, crd1, cwr
                csum_rmw_rds.append(crd0)
                csum_wr_prts.append(cwr)

                cval = Signal((32, True), name=f"csum_drn_l{l}")
                self.comb += [
                    crd1.adr.eq(self.out_n_vec >> csum_ng_shift),
                    cval.eq(crd1.dat_r),
                ]
                csum_drn_vals.append(cval)

                w_lane_step_c.append(
                    _build_signed_byte_sum_tree(self, self.w_lanes[l], sk, f"csum_l{l}")
                )

                w_step_s32_l = Signal((32, True), name=f"csum_s32_l{l}")
                csum_old_l   = Signal((32, True), name=f"csum_old_l{l}")
                self.comb += [
                    w_step_s32_l.eq(w_lane_step_sums[l]),
                    crd0.adr.eq(sum_pipe_ng),
                    csum_old_l.eq(crd0.dat_r),
                    cwr.adr.eq(sum_pipe_ng),
                    cwr.dat_w.eq(Mux(sum_pipe_init, w_step_s32_l, csum_old_l + w_step_s32_l)),
                    cwr.we.eq(sum_pipe_v & (sum_pipe_m == 0)),
                ]

            self.sync += [w_lane_step_sums[l].eq(w_lane_step_c[l]) for l in range(ln)]

            bmm_zpa_raw = Signal(8)
            bmm_zpb_raw = Signal(8)
            bmm_zpa_s8  = Signal((8, True))
            bmm_zpb_s8  = Signal((8, True))
            bmm_zpa_s9  = Signal((9, True))
            bmm_zpb_s9  = Signal((9, True))
            self.comb += [
                bmm_zpa_raw.eq(Mux(self.in_is_u8, self.pad_zp_cfg[0:8] ^ 0x80, self.pad_zp_cfg[0:8])),
                bmm_zpb_raw.eq(Mux(self.w_is_u8,  self.pad_zp_cfg[8:16] ^ 0x80, self.pad_zp_cfg[8:16])),
                bmm_zpa_s8.eq(bmm_zpa_raw),
                bmm_zpb_s8.eq(bmm_zpb_raw),
                bmm_zpa_s9.eq(Cat(bmm_zpa_s8, bmm_zpa_s8[7])),
                bmm_zpb_s9.eq(Cat(bmm_zpb_s8, bmm_zpb_s8[7])),
            ]

        # 3. Drain-Time Per-Lane CorrectionMux (`wzp_corr_d` vs `bmm_corr_d`).
        gemm_wzp_en = Signal()
        self.comb += gemm_wzp_en.eq(self.is_gemm & self.asym_w_zp & ~self.is_grp_quant)

        for d in range(drain_lanes):
            if has_transformer:
                cur_csum_d = Signal((32, True), name=f"cur_csum_d{d}")
                if sub_vecs == 1:
                    self.comb += cur_csum_d.eq(csum_drn_vals[d])
                else:
                    csum_cases = {
                        sv: cur_csum_d.eq(csum_drn_vals[sv * drain_lanes + d])
                        for sv in range(sub_vecs)
                    }
                    csum_cases["default"] = cur_csum_d.eq(0)
                    self.comb += Case(self.drain_sub, csum_cases)

                bmm_zpb_c  = Signal((32, True), name=f"bmm_zpb_corr_d{d}")
                bmm_zpa_c  = Signal((32, True), name=f"bmm_zpa_corr_d{d}")
                bmm_corr_d = Signal((32, True), name=f"bmm_corr_d{d}")
                self.comb += [
                    bmm_zpb_c.eq(bmm_zpb_s9 * cur_row_sum),
                    bmm_zpa_c.eq(bmm_zpa_s9 * cur_csum_d),
                    bmm_corr_d.eq(bmm_zpb_c + bmm_zpa_c),
                ]
            else:
                bmm_corr_d = Constant(0, (32, True))

            if has_wzp:
                wzp_s9     = Signal((9, True),  name=f"wzp_s9_d{d}")
                wzp_corr_d = Signal((32, True), name=f"wzp_corr_d{d}")
                self.comb += [
                    wzp_s9.eq(Cat(self.epi_wzp_i[d], self.epi_wzp_i[d][7])),
                    wzp_corr_d.eq(wzp_s9 * cur_row_sum),
                    self.corr_o[d].eq(
                        Mux(
                            self.is_bmm_op,
                            bmm_corr_d,
                            Mux(gemm_wzp_en, wzp_corr_d, Constant(0, (32, True))),
                        )
                    ),
                ]
            else:
                self.comb += self.corr_o[d].eq(
                    Mux(self.is_bmm_op, bmm_corr_d, Constant(0, (32, True)))
                )
