#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""64-bit fixed-point requantization & clamping epilogue pipeline for LiteNPU (Unit U4)."""

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream


# Stream Layouts -----------------------------------------------------------------------------------

EPILOGUE_SINK_LAYOUT = [
    ("acc_i32",   (32, True)),
    ("bias_i32",  (32, True)),
    ("mult_i32",  (32, True)),
    ("rshift_u8", 8),
]

EPILOGUE_SOURCE_LAYOUT = [
    ("q_i8", (8, True)),
]


# Requantization Epilogue --------------------------------------------------------------------------

class RequantEpilogue(LiteXModule):
    """8-stage pipelined 64-bit fixed-point requantization unit (0-ULP bit-exact with `common.py`).

    Implements per element (zero floating-point operations, zero combinational ready<-valid loops):
      - S0 (GLU):   input capture (engine's 32-bit wrapped `((acc - corr_a) - corr_b)`, bias, mult,
                    rshift, valid/last/second)
      - S1 (bias):  `acc_biased = int33(acc_i32) + int33(bias_i32)` (33-bit signed exact)
      - S2a (EP-2): half-split signed partial products
                    `p_lo = acc_biased * int33({0, mult[0:16]})`
                    `p_hi = acc_biased * int16(mult[16:32])`
      - S2b (EP-2): explicit sign-extension and recombination mod 2^64 into `prod_64`
      - S3a (EP-1): `rshift` round-offset decode + `nudged_64` add + `sh_amt6` register
      - S3b (EP-1): 3-stage radix-4 64-bit arithmetic right shift using `nudged_64[63]`
      - S4a (EP-3): 65-bit pair-add, overflow classification and 19-bit signed sum register
      - S4b (EP-3): output zero-point addition + clamp register (`q_i8`, valid, last)

    Rounding offsets and signed barrel right-shifts are generated via explicit 64-bit `Case` tables
    with explicit sign-bit replication (`Replicate(nudged[63], k)`), making the generated Verilog
    100% immune to implicit width/signedness differences across Migen sim, Vivado `xsim`, and synthesis.
    """
    def __init__(self):
        # Streaming sink / source endpoints.
        self.sink   = sink   = stream.Endpoint(EPILOGUE_SINK_LAYOUT)
        self.source = source = stream.Endpoint(EPILOGUE_SOURCE_LAYOUT)

        # Layer-static quantization configuration (signed 16-bit to cover INT8 and future UINT8/INT16).
        self.zp_out    = Signal((16, True))
        self.clamp_min = Signal((16, True), reset=-128)
        self.clamp_max = Signal((16, True), reset=127)
        # Optional 2-beat pair-addition mode (`ELEMWISE_ADD`: sums two consecutive Stage-3 outputs before Stage-4 clamp).
        self.pair_add  = Signal(reset=0)

        # # #

        # Lockstep 8-stage pipeline clock enable: depends ONLY on output register `s4b_valid`
        # and downstream `source.ready` (never on `sink.valid`).
        pipe_ce = Signal()

        # ---- S0: input capture (engine already supplies 32-bit wrapped diff) ----------------------
        pair_parity = Signal()                                  # expected parity of next accepted beat
        s0_valid    = Signal()
        s0_second   = Signal(reset_less=True)
        s0_last     = Signal(reset_less=True)
        s0_acc      = Signal((32, True), reset_less=True)
        s0_bias     = Signal((32, True), reset_less=True)
        s0_mult     = Signal((32, True), reset_less=True)
        s0_rshift   = Signal(8,          reset_less=True)

        # Parity toggles on each accepted input beat; `~pair_add` forces even parity.
        self.sync += If(~self.pair_add,
            pair_parity.eq(0),
        ).Elif(pipe_ce & sink.valid,
            pair_parity.eq(~pair_parity),
        )

        # ---- S1: legacy 33-bit signed bias addition ---------------------------------------------
        acc_ext33   = Signal((33, True))
        bias_ext33  = Signal((33, True))
        sum_c33     = Signal((33, True))
        self.comb += [
            acc_ext33.eq(Cat(s0_acc, s0_acc[31])),
            bias_ext33.eq(Cat(s0_bias, s0_bias[31])),
            sum_c33.eq(acc_ext33 + bias_ext33),
        ]
        s1_valid      = Signal()
        s1_second     = Signal(reset_less=True)
        s1_last       = Signal(reset_less=True)
        s1_acc_biased = Signal((33, True), reset_less=True)
        s1_mult       = Signal((32, True), reset_less=True)
        s1_rshift     = Signal(8,          reset_less=True)

        # ---- S2a: EP-2 half-split partial products ----------------------------------------------
        # `mult = {signed high16, unsigned low16}`; low half is zero-extended into 17-bit signed.
        m_lo17 = Signal((17, True))
        m_hi16 = Signal((16, True))
        p_lo50 = Signal((50, True))
        p_hi49 = Signal((49, True))
        self.comb += [
            m_lo17.eq(Cat(s1_mult[0:16], Constant(0, 1))),   # 0..65535 as non-negative 17s
            m_hi16.eq(s1_mult[16:32]),                       # signed high half 16s
            p_lo50.eq(s1_acc_biased * m_lo17),               # signed 33s x 17s -> 50s exact
            p_hi49.eq(s1_acc_biased * m_hi16),               # signed 33s x 16s -> 49s exact
        ]
        s2a_valid  = Signal()
        s2a_second = Signal(reset_less=True)
        s2a_last   = Signal(reset_less=True)
        s2a_p_lo   = Signal((50, True), reset_less=True)
        s2a_p_hi   = Signal((49, True), reset_less=True)
        s2a_rshift = Signal(8,          reset_less=True)

        # ---- S2b: explicit sign-extension + shift/combine mod 2^64 ------------------------------
        p_lo_s65  = Signal((65, True))
        p_hi_sh65 = Signal((65, True))
        prod_c65  = Signal((65, True))
        self.comb += [
            p_lo_s65.eq(Cat(s2a_p_lo, Replicate(s2a_p_lo[49], 15))),      # 50s -> 65s
            # Exact 65s value of (p_hi49 << 16): bits[0:16]=0, bits[16:65]=p_hi[0:49].
            p_hi_sh65.eq(Cat(Constant(0, 16), s2a_p_hi)),
            prod_c65.eq(p_lo_s65 + p_hi_sh65),
        ]
        s2_valid  = Signal()
        s2_second = Signal(reset_less=True)
        s2_last   = Signal(reset_less=True)
        s2_prod   = Signal((64, True), reset_less=True)
        s2_rshift = Signal(8,          reset_less=True)

        # ---- S3a: EP-1 nudge decode + add + shift amount (verbatim legacy decode) ---------------
        rsh_in_range = Signal()
        rsh_m1_6     = Signal(6)
        rnd_r4_0     = Signal(4)
        rnd_r4_1     = Signal(16)
        rnd_r4_2     = Signal(64)
        round_offset = Signal((64, True))
        self.comb += [
            rsh_in_range.eq((s2_rshift != 0) & (s2_rshift < 64)),
            rsh_m1_6.eq((s2_rshift - 1)[0:6]),
            Case(rsh_m1_6[0:2], {
                0: rnd_r4_0.eq(Constant(0x1, 4)),
                1: rnd_r4_0.eq(Constant(0x2, 4)),
                2: rnd_r4_0.eq(Constant(0x4, 4)),
                3: rnd_r4_0.eq(Constant(0x8, 4)),
            }),
            Case(rsh_m1_6[2:4], {
                0: rnd_r4_1.eq(rnd_r4_0),
                1: rnd_r4_1.eq(Cat(Constant(0, 4),  rnd_r4_0)),
                2: rnd_r4_1.eq(Cat(Constant(0, 8),  rnd_r4_0)),
                3: rnd_r4_1.eq(Cat(Constant(0, 12), rnd_r4_0)),
            }),
            Case(rsh_m1_6[4:6], {
                0: rnd_r4_2.eq(rnd_r4_1),
                1: rnd_r4_2.eq(Cat(Constant(0, 16), rnd_r4_1)),
                2: rnd_r4_2.eq(Cat(Constant(0, 32), rnd_r4_1)),
                3: rnd_r4_2.eq(Cat(Constant(0, 48), rnd_r4_1)),
            }),
            round_offset.eq(Mux(rsh_in_range, rnd_r4_2, Constant(0, 64))),
        ]
        nudged_c64 = Signal((64, True))
        sh_amt6    = Signal(6)
        self.comb += [
            nudged_c64.eq(s2_prod + round_offset),
            sh_amt6.eq(Mux(s2_rshift >= 64, Constant(63, 6), s2_rshift[0:6])),
        ]
        s3a_valid   = Signal()
        s3a_second  = Signal(reset_less=True)
        s3a_last    = Signal(reset_less=True)
        s3a_nudged  = Signal((64, True), reset_less=True)
        s3a_sh_amt6 = Signal(6,          reset_less=True)

        # ---- S3b: EP-1 3-stage radix-4 64-bit arithmetic right shift ----------------------------
        sign_bit    = Signal()
        ash_r4_0    = Signal(64)
        ash_r4_1    = Signal(64)
        shifted_c64 = Signal((64, True))
        self.comb += [
            sign_bit.eq(s3a_nudged[63]),
            Case(s3a_sh_amt6[4:6], {
                0: ash_r4_0.eq(s3a_nudged),
                1: ash_r4_0.eq(Cat(s3a_nudged[16:64], Replicate(sign_bit, 16))),
                2: ash_r4_0.eq(Cat(s3a_nudged[32:64], Replicate(sign_bit, 32))),
                3: ash_r4_0.eq(Cat(s3a_nudged[48:64], Replicate(sign_bit, 48))),
            }),
            Case(s3a_sh_amt6[2:4], {
                0: ash_r4_1.eq(ash_r4_0),
                1: ash_r4_1.eq(Cat(ash_r4_0[4:64],  Replicate(sign_bit, 4))),
                2: ash_r4_1.eq(Cat(ash_r4_0[8:64],  Replicate(sign_bit, 8))),
                3: ash_r4_1.eq(Cat(ash_r4_0[12:64], Replicate(sign_bit, 12))),
            }),
            Case(s3a_sh_amt6[0:2], {
                0: shifted_c64.eq(ash_r4_1),
                1: shifted_c64.eq(Cat(ash_r4_1[1:64], sign_bit)),
                2: shifted_c64.eq(Cat(ash_r4_1[2:64], Replicate(sign_bit, 2))),
                3: shifted_c64.eq(Cat(ash_r4_1[3:64], Replicate(sign_bit, 3))),
            }),
        ]
        s3b_valid     = Signal()
        s3b_second    = Signal(reset_less=True)
        s3b_last      = Signal(reset_less=True)
        s3b_shifted   = Signal((64, True), reset_less=True)
        s3_pair_first = Signal((64, True), reset_less=True)

        # ---- S4a: EP-3 pair sum / overflow / sum_19 --------------------------------------------
        shifted_65   = Signal((65, True))
        first_65     = Signal((65, True))
        pair_sum_c65 = Signal((65, True))
        ovf_pos_c    = Signal()
        ovf_neg_c    = Signal()
        sum_19_c     = Signal((19, True))
        self.comb += [
            shifted_65.eq(Cat(s3b_shifted, s3b_shifted[63])),
            first_65.eq(
                Mux(
                    self.pair_add,
                    Cat(s3_pair_first, s3_pair_first[63]),
                    Constant(0, (65, True)),
                )
            ),
            pair_sum_c65.eq(shifted_65 + first_65),
            ovf_pos_c.eq(~pair_sum_c65[64] & (pair_sum_c65[17:64] != 0)),
            ovf_neg_c.eq( pair_sum_c65[64] & (pair_sum_c65[17:64] != Replicate(Constant(1, 1), 47))),
            sum_19_c.eq(Cat(pair_sum_c65[0:18], pair_sum_c65[17])),
        ]
        s4a_valid   = Signal()
        s4a_second  = Signal(reset_less=True)
        s4a_last    = Signal(reset_less=True)
        s4a_sum_19  = Signal((19, True), reset_less=True)
        s4a_ovf_pos = Signal(reset_less=True)
        s4a_ovf_neg = Signal(reset_less=True)

        # ---- S4b: EP-3 +zp / clamp / output register --------------------------------------------
        zp_19      = Signal((19, True))
        cmin_19    = Signal((19, True))
        cmax_19    = Signal((19, True))
        scaled_19  = Signal((19, True))
        clamped_i8 = Signal((8, True))
        self.comb += [
            zp_19.eq(Cat(self.zp_out, Replicate(self.zp_out[15], 3))),
            cmin_19.eq(Cat(self.clamp_min, Replicate(self.clamp_min[15], 3))),
            cmax_19.eq(Cat(self.clamp_max, Replicate(self.clamp_max[15], 3))),
            scaled_19.eq(s4a_sum_19 + zp_19),
            If(s4a_ovf_neg | (~s4a_ovf_pos & (scaled_19 < cmin_19)),
                clamped_i8.eq(self.clamp_min[0:8]),
            ).Elif(s4a_ovf_pos | (scaled_19 > cmax_19),
                clamped_i8.eq(self.clamp_max[0:8]),
            ).Else(
                clamped_i8.eq(scaled_19[0:8]),
            ),
        ]
        s4b_valid  = Signal()
        s4b_second = Signal(reset_less=True)
        s4b_last   = Signal(reset_less=True)
        s4b_q_i8   = Signal((8, True), reset_less=True)

        # ---- 8-stage lockstep pipeline ---------------------------------------------------------
        self.sync += If(pipe_ce,
            # S0: GLU input capture.
            s0_valid.eq(sink.valid),
            s0_second.eq(pair_parity),
            s0_last.eq(sink.last),
            s0_acc.eq(sink.acc_i32),
            s0_bias.eq(sink.bias_i32),
            s0_mult.eq(sink.mult_i32),
            s0_rshift.eq(sink.rshift_u8),

            # S1: 33-bit signed bias addition.
            s1_valid.eq(s0_valid),
            s1_second.eq(s0_second),
            s1_last.eq(s0_last),
            s1_acc_biased.eq(sum_c33),
            s1_mult.eq(s0_mult),
            s1_rshift.eq(s0_rshift),

            # S2a: EP-2 partial products.
            s2a_valid.eq(s1_valid),
            s2a_second.eq(s1_second),
            s2a_last.eq(s1_last),
            s2a_p_lo.eq(p_lo50),
            s2a_p_hi.eq(p_hi49),
            s2a_rshift.eq(s1_rshift),

            # S2b: EP-2 combine mod 2^64.
            s2_valid.eq(s2a_valid),
            s2_second.eq(s2a_second),
            s2_last.eq(s2a_last),
            s2_prod.eq(prod_c65[0:64]),
            s2_rshift.eq(s2a_rshift),

            # S3a: EP-1 nudge decode + add.
            s3a_valid.eq(s2_valid),
            s3a_second.eq(s2_second),
            s3a_last.eq(s2_last),
            s3a_nudged.eq(nudged_c64),
            s3a_sh_amt6.eq(sh_amt6),

            # S3b: EP-1 barrel shift.
            s3b_valid.eq(s3a_valid),
            s3b_second.eq(s3a_second),
            s3b_last.eq(s3a_last),
            s3b_shifted.eq(shifted_c64),

            # S4a: EP-3 pair sum / overflow / sum_19.
            s4a_valid.eq(Mux(self.pair_add, s3b_valid & s3b_second, s3b_valid)),
            s4a_second.eq(s3b_second),
            s4a_last.eq(s3b_last),
            s4a_sum_19.eq(sum_19_c),
            s4a_ovf_pos.eq(ovf_pos_c),
            s4a_ovf_neg.eq(ovf_neg_c),

            # S4b: EP-3 +zp / clamp output.
            s4b_valid.eq(s4a_valid),
            s4b_second.eq(s4a_second),
            s4b_last.eq(s4a_last),
            s4b_q_i8.eq(clamped_i8),

            # Pair first-beat capture at S3b output; held across pipe_ce=0 stalls.
            If(self.pair_add & s3b_valid & ~s3b_second,
                s3_pair_first.eq(s3b_shifted),
            ),
        )

        # Output-stage valid drives the lockstep clock enable (last stage is S4b).
        self.comb += [
            pipe_ce.eq(~s4b_valid | source.ready),
            sink.ready.eq(pipe_ce),
            source.valid.eq(s4b_valid),
            source.last.eq(s4b_last),
            source.q_i8.eq(s4b_q_i8),
        ]
