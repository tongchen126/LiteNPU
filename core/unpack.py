#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Modular W4A8 online nibble unpacker, 2x-K high-half PE tree & group-scale combiner (`FEAT_LOWBIT`)."""

from migen import *

from litex.gen import *

from litenpu.common import (
    HardwareConfig,
    is_w4_double_k,
)


# Low-Bit Weight Unpacker & 2x-K Compute Extension -------------------------------------------------

class WeightUnpacker(LiteXModule):
    """Pipelined `INT4`/`UINT4` weight unpacker, lockstep high-half dot-product tree & group scaler.

    Instantiated inside `TileEngine` only when `HWFeature.LOWBIT` is enabled (`CORE_BASE+LOWBIT`,
    `CNN+LOWBIT`, `FULL`). Preserves 100% zero-invasion of `SIMDPEArray`, `TileAccumulator`, and
    `RequantEpilogue`:

      0. **Registered Pre-PE Unpack Stage (`Cycle T-1 -> T`)**:
         Consumes `w_raw_vec` directly from `WeightPingPongBuffer`'s synchronous Block RAM output
         and `grp_wzp_lanes` (`s_mem_gwzp`), unpacking nibbles (`INT4` or `UINT4 ^ 0x8`),
         subtracting per-group `w_zp` (`7-bit signed`), and registering `s0_w_lo_lanes` +
         `s0_w_hi_elems` into dedicated flip-flops before `SIMDPEArray` / high-half DSP multipliers
         (eliminating un-registered `4.4 ns` DSP pre-adder setup paths with zero added latency).
      1. **8-Bit Bypass (`w_is_4b == 0`)**:
         Registers `w_raw_vec` slices into `w_lanes_o[0..ln-1]` and passes `(pe_valid_i, pe_tag_i,
         pe_sums_i)` directly to `TileAccumulator` with zero added latency.
      2. **4-Bit Double-K Mode (`w_is_4b == 1`, `double_k == True`)**:
         Multiplies registered `s0_w_hi_elems` (`7b`) with registered `act_hi_vec` (`8b`) in a
         2-stage dot-product tree matching `SIMDPEArray`'s exact 2-cycle pipeline latency (`128 MAC/cycle`).
      3. **Group-Wise Scale (`grp_quant_en == 1`)**:
         Adds `pe_sums_i[l] + hi_sums[l]` and multiplies by `grp_mult_lanes[l]` (`10-bit unsigned`
         `[0..1023]`) in pipelined Stage-2b/Stage-3 registers before `TileAccumulator` RMW.
    """
    def __init__(self, cfg: HardwareConfig, tag_width: int = 16):
        cfg.validate()
        if tag_width <= 0:
            raise ValueError(f"tag_width ({tag_width}) must be >= 1.")

        self.cfg       = cfg
        self.simd_k    = sk = cfg.simd_k
        self.lanes_n   = ln = cfg.lanes_n
        self.tag_width = tag_width
        self.double_k  = double_k = is_w4_double_k(cfg)

        simd_bits   = sk * 8
        w_step_bits = ln * simd_bits

        # Control & mode inputs.
        self.ce            = Signal(reset=1)
        self.valid_i       = Signal()
        self.w_is_4b       = Signal()
        self.w_is_u4       = Signal()
        self.grp_quant_en  = Signal()

        # Cycle T-1 BRAM outputs (`w_raw_vec`, `grp_wzp_lanes`) & Cycle T PE inputs (`act_hi_vec`, `grp_mult_lanes`).
        self.w_raw_vec      = Signal(w_step_bits)
        self.act_hi_vec     = Signal(simd_bits)
        self.grp_mult_lanes = [Signal(10, name=f"upk_gmult_l{l}") for l in range(ln)]
        self.grp_wzp_lanes  = [Signal((6, True), name=f"upk_gwzp_l{l}") for l in range(ln)]

        # Registered low-half signed INT8 weight lanes feeding `SIMDPEArray.w_lanes` (Cycle T).
        self.w_lanes_o      = [Signal(simd_bits, name=f"upk_w_lo_l{l}") for l in range(ln)]

        # Lockstep `SIMDPEArray` Stage-2 inputs (Cycle T+2).
        self.pe_valid_i     = Signal()
        self.pe_tag_i       = Signal(tag_width)
        self.pe_sums_i      = [Signal((32, True), name=f"upk_pe_sum_l{l}") for l in range(ln)]

        # Combined outputs feeding `TileAccumulator` (Cycle T+2, or Cycle T+3 when `grp_quant_en`).
        self.acc_valid_o    = Signal()
        self.acc_tag_o      = Signal(tag_width)
        self.acc_sums_o     = [Signal((32, True), name=f"upk_acc_sum_l{l}") for l in range(ln)]
        self.pipe_busy_o    = Signal()

        # # #

        # Per-lane mode replicas to isolate high-fanout control nets inside each lane's region.
        upk_grp_r = Signal(reset_less=True)
        upk_w4_l  = [Signal(name=f"upk_w4_r_l{l}",  reset_less=True) for l in range(ln)]
        upk_u4_l  = [Signal(name=f"upk_u4_r_l{l}",  reset_less=True) for l in range(ln)]
        upk_grp_l = [Signal(name=f"upk_grp_r_l{l}", reset_less=True) for l in range(ln)]

        # Stage 0 (`Cycle T-1 -> T`): Registered Unpacked Low & High Weight Lanes -------------------
        # Unpacks nibbles (`INT4` or `UINT4 ^ 0x8`) and subtracts `eff_wzp_s7` (`7-bit signed`) in
        # Stage 0 for BOTH low and high halves so `s0_w_lo_lanes` and `s0_w_hi_s7` pack directly
        # into `DSP48E1` `BREG = 1` with zero post-FF pre-adder setup penalty.
        s0_w_lo_lanes = [Signal(simd_bits, name=f"s0_w_lo_l{l}", reset_less=True) for l in range(ln)]
        s0_w_hi_s7    = [
            [Signal((7, True), name=f"s0_whi7_l{l}_s{s}", reset_less=True) for s in range(sk)]
            for l in range(ln)
        ]

        s0_sync = [
            upk_grp_r.eq(self.grp_quant_en),
            *[upk_w4_l[l].eq(self.w_is_4b)       for l in range(ln)],
            *[upk_u4_l[l].eq(self.w_is_u4)       for l in range(ln)],
            *[upk_grp_l[l].eq(self.grp_quant_en) for l in range(ln)],
        ]

        lane_nib_bits = (2 * sk * 4) if double_k else (sk * 4)
        for l in range(ln):
            lane_slice = self.w_raw_vec[l * lane_nib_bits : (l + 1) * lane_nib_bits]
            eff_wzp_s7 = Signal((7, True), name=f"eff_wzp_s7_l{l}")
            wzp_l      = self.grp_wzp_lanes[l]
            self.comb += eff_wzp_s7.eq(
                Mux(upk_grp_l[l], Cat(wzp_l, wzp_l[5]), Constant(0, (7, True)))
            )

            lo_bytes = []
            for s in range(sk):
                nib_lo  = lane_slice[4 * s : 4 * (s + 1)]
                x_lo    = Signal(4, name=f"nib_x_lo_l{l}_s{s}")
                s7_lo   = Signal((7, True), name=f"w_s7_lo_l{l}_s{s}")
                diff_lo = Signal((7, True), name=f"w_diff_lo_l{l}_s{s}")
                s8_lo   = Signal((8, True), name=f"w_s8_lo_l{l}_s{s}")
                self.comb += [
                    x_lo.eq(Mux(upk_u4_l[l], nib_lo ^ 0x8, nib_lo)),
                    s7_lo.eq(Cat(x_lo, Replicate(x_lo[3], 3))),
                    diff_lo.eq(s7_lo - eff_wzp_s7),
                    s8_lo.eq(Cat(diff_lo, diff_lo[6])),
                ]
                lo_bytes.append(s8_lo)

                if double_k:
                    nib_hi  = lane_slice[(4 * sk) + 4 * s : (4 * sk) + 4 * (s + 1)]
                    x_hi    = Signal(4, name=f"nib_x_hi_l{l}_s{s}")
                    s7_hi   = Signal((7, True), name=f"w_s7_hi_l{l}_s{s}")
                    diff_hi = Signal((7, True), name=f"w_diff_hi_l{l}_s{s}")
                    self.comb += [
                        x_hi.eq(Mux(upk_u4_l[l], nib_hi ^ 0x8, nib_hi)),
                        s7_hi.eq(Cat(x_hi, Replicate(x_hi[3], 3))),
                        diff_hi.eq(s7_hi - eff_wzp_s7),
                    ]
                    s0_sync.append(
                        s0_w_hi_s7[l][s].eq(Mux(upk_w4_l[l], diff_hi, Constant(0, (7, True))))
                    )
                else:
                    self.comb += s0_w_hi_s7[l][s].eq(0)

            w4_lo_c = Signal(simd_bits, name=f"w4_lo_pack_l{l}")
            w_lo_nx = Signal(simd_bits, name=f"w_lo_nx_l{l}")
            self.comb += [
                w4_lo_c.eq(Cat(*lo_bytes)),
                w_lo_nx.eq(
                    Mux(
                        upk_w4_l[l],
                        w4_lo_c,
                        self.w_raw_vec[l * simd_bits : (l + 1) * simd_bits],
                    )
                ),
                self.w_lanes_o[l].eq(s0_w_lo_lanes[l]),
            ]
            s0_sync.append(s0_w_lo_lanes[l].eq(w_lo_nx))

        # Unpack registered `act_hi_vec` (`0` when `~w_is_4b` at source FF).
        act_hi_elems = [Signal((8, True), name=f"upk_act_hi_s{s}") for s in range(sk)]
        for s in range(sk):
            self.comb += act_hi_elems[s].eq(self.act_hi_vec[8 * s : 8 * (s + 1)])

        # Stage 1, Stage 1b & Stage 2: Lockstep 3-Cycle High-Half Dot-Product Reduction -------------
        s1_grp_en  = Signal()
        s1b_grp_en = Signal()
        s2_grp_en  = Signal()
        s1_w4_l    = [Signal(name=f"s1_w4_l{l}")  for l in range(ln)]
        s1b_w4_l   = [Signal(name=f"s1b_w4_l{l}") for l in range(ln)]
        s2_w4_l    = [Signal(name=f"s2_w4_l{l}")  for l in range(ln)]

        s1_gmult   = [Signal(10, name=f"s1_gmult_l{l}",  reset_less=True)         for l in range(ln)]
        s1b_gmult  = [Signal(10, name=f"s1b_gmult_l{l}", reset_less=True)         for l in range(ln)]
        s2_gmult   = [Signal(10, name=f"s2_gmult_l{l}",  reset_less=True)         for l in range(ln)]
        s2_hi_sums = [Signal((32, True), name=f"s2_hi_sum_l{l}", reset_less=True) for l in range(ln)]

        pipe_sync = [
            *s0_sync,
            s1_grp_en.eq(self.valid_i & upk_grp_r),
            s1b_grp_en.eq(s1_grp_en),
            s2_grp_en.eq(s1b_grp_en),
        ]
        for l in range(ln):
            pipe_sync += [
                s1_w4_l[l].eq(self.valid_i & upk_w4_l[l]),
                s1b_w4_l[l].eq(s1_w4_l[l]),
                s2_w4_l[l].eq(s1b_w4_l[l]),
                s1_gmult[l].eq(self.grp_mult_lanes[l]),
                s1b_gmult[l].eq(s1_gmult[l]),
                s2_gmult[l].eq(s1b_gmult[l]),
            ]

        if double_k:
            w4_dsp = cfg.w4_dsp_lanes
            def _w4_hi_dsp_attr(lane_idx: int) -> set | None:
                if isinstance(w4_dsp, int):
                    return {("use_dsp", "yes")} if (lane_idx < w4_dsp) else {("use_dsp", "no")}
                return None

            s1_hi_prods = [
                [
                    Signal(
                        (15, True),
                        name=f"s1_hip_l{l}_s{s}",
                        reset_less=True,
                        attr=_w4_hi_dsp_attr(l),
                    )
                    for s in range(sk)
                ]
                for l in range(ln)
            ]
            for l in range(ln):
                for s in range(sk):
                    hi_prod_c = Signal((15, True), name=f"hi_prod_c_l{l}_s{s}")
                    self.comb += hi_prod_c.eq(act_hi_elems[s] * s0_w_hi_s7[l][s])
                    pipe_sync.append(s1_hi_prods[l][s].eq(hi_prod_c))

                s1b_nodes = []
                for idx in range(0, len(s1_hi_prods[l]), 2):
                    if idx + 1 < len(s1_hi_prods[l]):
                        a_nd  = s1_hi_prods[l][idx]
                        b_nd  = s1_hi_prods[l][idx + 1]
                        out_w = min(32, max(len(a_nd), len(b_nd)) + 1)
                        p_c   = Signal((out_w, True), name=f"hitree_l{l}_v0_c{idx // 2}", attr={("use_dsp", "no")})
                        p_r   = Signal((out_w, True), name=f"hitree_l{l}_v0_r{idx // 2}", reset_less=True)
                        self.comb += p_c.eq(a_nd + b_nd)
                        pipe_sync.append(p_r.eq(p_c))
                        s1b_nodes.append(p_r)
                    else:
                        a_nd = s1_hi_prods[l][idx]
                        p_r  = Signal((len(a_nd), True), name=f"hitree_l{l}_v0_r{idx // 2}", reset_less=True)
                        pipe_sync.append(p_r.eq(a_nd))
                        s1b_nodes.append(p_r)

                level_nodes = s1b_nodes
                lvl = 1
                while len(level_nodes) > 1:
                    next_nodes = []
                    for idx in range(0, len(level_nodes), 2):
                        if idx + 1 < len(level_nodes):
                            a_nd  = level_nodes[idx]
                            b_nd  = level_nodes[idx + 1]
                            out_w = min(32, max(len(a_nd), len(b_nd)) + 1)
                            psum  = Signal(
                                (out_w, True),
                                name=f"hitree_l{l}_v{lvl}_i{idx // 2}",
                                attr={("use_dsp", "no")},
                            )
                            self.comb += psum.eq(a_nd + b_nd)
                            next_nodes.append(psum)
                        else:
                            next_nodes.append(level_nodes[idx])
                    level_nodes = next_nodes
                    lvl += 1

                pipe_sync.append(s2_hi_sums[l].eq(level_nodes[0]))
        else:
            for l in range(ln):
                self.comb += s2_hi_sums[l].eq(0)

        # Stage 2b & Stage 3: Pipelined Group-Scale Multiplier (`GROUP_QUANT` only; bypassed otherwise)
        s2b_valid = Signal()
        s2b_tag   = Signal(tag_width, reset_less=True)
        s2b_dots  = [Signal((20, True), name=f"s2b_dot_l{l}", reset_less=True) for l in range(ln)]
        s2b_gmult = [Signal(10,         name=f"s2b_gm_l{l}",  reset_less=True) for l in range(ln)]

        s3_valid = Signal()
        s3_tag   = Signal(tag_width, reset_less=True)
        s3_sums  = [Signal((32, True), name=f"s3_grp_sum_l{l}", reset_less=True) for l in range(ln)]

        pipe_sync += [
            s2b_valid.eq(self.pe_valid_i & s2_grp_en),
            s2b_tag.eq(self.pe_tag_i),
            s3_valid.eq(s2b_valid),
            s3_tag.eq(s2b_tag),
        ]

        comb_dots = [Signal((32, True), name=f"comb_dot_l{l}") for l in range(ln)]
        for l in range(ln):
            gm_s11   = Signal((11, True), name=f"grp_gm11_l{l}")
            prod_s31 = Signal((31, True), name=f"grp_prod31_l{l}")
            self.comb += [
                comb_dots[l].eq(
                    self.pe_sums_i[l] + Mux(s2_w4_l[l], s2_hi_sums[l], Constant(0, (32, True)))
                ),
                gm_s11.eq(Cat(s2b_gmult[l], Constant(0, 1))),
                prod_s31.eq(s2b_dots[l] * gm_s11),
                self.acc_sums_o[l].eq(Mux(upk_grp_l[l], s3_sums[l], comb_dots[l])),
            ]
            pipe_sync += [
                s2b_dots[l].eq(comb_dots[l][0:20]),
                s2b_gmult[l].eq(s2_gmult[l]),
                s3_sums[l].eq(Cat(prod_s31, prod_s31[30])),
            ]

        self.sync += If(self.ce, *pipe_sync)

        self.comb += [
            self.acc_valid_o.eq(Mux(upk_grp_r, s3_valid, self.pe_valid_i)),
            self.acc_tag_o.eq(Mux(upk_grp_r, s3_tag, self.pe_tag_i)),
            self.pipe_busy_o.eq(s2b_valid | s3_valid),
        ]
