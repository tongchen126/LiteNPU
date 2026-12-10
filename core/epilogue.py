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
    """4-stage pipelined 64-bit fixed-point requantization unit (0-ULP bit-exact with `common.py`).

    Implements per element (zero floating-point operations, zero combinational ready<-valid loops):
      - Stage 1: `acc_biased = int33(acc_i32) + int33(bias_i32)`
      - Stage 2: `prod_64    = int64(acc_biased) * int64(mult_i32)`
      - Stage 3: `nudged_64  = prod_64 + ((1 << (rshift - 1)) if rshift > 0 else 0)`
                 `shifted_64 = nudged_64 >> rshift` (exact two's-complement arithmetic right shift)
      - Stage 4: `scaled_65  = shifted_64 + zp_out`
                 `q_i8       = clamp(scaled_65, clamp_min, clamp_max)`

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

        # Lockstep 4-stage pipeline clock enable: depends ONLY on output register `s4_valid`
        # and downstream `source.ready` (never on `sink.valid`).
        s1_valid = Signal()
        s2_valid = Signal()
        s3_valid = Signal()
        s4_valid = Signal()

        s0_second = Signal()
        s1_second = Signal(reset_less=True)
        s2_second = Signal(reset_less=True)
        s3_second = Signal(reset_less=True)

        s1_last  = Signal(reset_less=True)
        s2_last  = Signal(reset_less=True)
        s3_last  = Signal(reset_less=True)
        s4_last  = Signal(reset_less=True)

        pipe_ce  = Signal()
        self.comb += [
            pipe_ce.eq(~s4_valid | source.ready),
            sink.ready.eq(pipe_ce),
            source.valid.eq(s4_valid),
            source.last.eq(s4_last),
        ]

        # Stage 1: Explicit 33-bit signed bias addition --------------------------------------------
        acc_in_s32  = Signal((32, True))
        bias_in_s32 = Signal((32, True))
        mult_in_s32 = Signal((32, True))
        acc_ext33   = Signal((33, True))
        bias_ext33  = Signal((33, True))
        sum_c33     = Signal((33, True))

        self.comb += [
            acc_in_s32.eq(sink.acc_i32),
            bias_in_s32.eq(sink.bias_i32),
            mult_in_s32.eq(sink.mult_i32),
            acc_ext33.eq(Cat(acc_in_s32, acc_in_s32[31])),
            bias_ext33.eq(Cat(bias_in_s32, bias_in_s32[31])),
            sum_c33.eq(acc_ext33 + bias_ext33),
        ]

        s1_acc_biased = Signal((33, True), reset_less=True)
        s1_mult       = Signal((32, True), reset_less=True)
        s1_rshift     = Signal(8,          reset_less=True)

        # Stage 2: Registered 64-bit signed fixed-point product (maps to 7-Series DSP48E1) ---------
        prod_c65 = Signal((65, True))
        prod_c64 = Signal((64, True))

        self.comb += [
            prod_c65.eq(s1_acc_biased * s1_mult),
            prod_c64.eq(prod_c65[0:64]),
        ]

        s2_prod   = Signal((64, True), reset_less=True)
        s2_rshift = Signal(8,          reset_less=True)

        # Stage 3: 3-stage radix-4 (LUT6-native) round-half-up + 64-bit arithmetic right shift ----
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

        nudged_c64  = Signal((64, True))
        shifted_c64 = Signal((64, True))
        sh_amt6     = Signal(6)
        sign_bit    = Signal()
        ash_r4_0    = Signal(64)
        ash_r4_1    = Signal(64)

        self.comb += [
            nudged_c64.eq(s2_prod + round_offset),
            sh_amt6.eq(Mux(s2_rshift >= 64, Constant(63, 6), s2_rshift[0:6])),
            sign_bit.eq(nudged_c64[63]),
            Case(sh_amt6[4:6], {
                0: ash_r4_0.eq(nudged_c64),
                1: ash_r4_0.eq(Cat(nudged_c64[16:64], Replicate(sign_bit, 16))),
                2: ash_r4_0.eq(Cat(nudged_c64[32:64], Replicate(sign_bit, 32))),
                3: ash_r4_0.eq(Cat(nudged_c64[48:64], Replicate(sign_bit, 48))),
            }),
            Case(sh_amt6[2:4], {
                0: ash_r4_1.eq(ash_r4_0),
                1: ash_r4_1.eq(Cat(ash_r4_0[4:64],  Replicate(sign_bit, 4))),
                2: ash_r4_1.eq(Cat(ash_r4_0[8:64],  Replicate(sign_bit, 8))),
                3: ash_r4_1.eq(Cat(ash_r4_0[12:64], Replicate(sign_bit, 12))),
            }),
            Case(sh_amt6[0:2], {
                0: shifted_c64.eq(ash_r4_1),
                1: shifted_c64.eq(Cat(ash_r4_1[1:64], sign_bit)),
                2: shifted_c64.eq(Cat(ash_r4_1[2:64], Replicate(sign_bit, 2))),
                3: shifted_c64.eq(Cat(ash_r4_1[3:64], Replicate(sign_bit, 3))),
            }),
        ]

        s3_shifted    = Signal((64, True), reset_less=True)
        s3_pair_first = Signal((64, True), reset_less=True)

        # Stage 4: Output zero-point addition + exact 19-bit signed clamping -----------------------
        # `zp_out`, `clamp_min`, and `clamp_max` are 16-bit signed (`[-32768, +32767]`), so any
        # 65-bit `pair_sum_65` outside `[-131072, +131071]` (`[-2^17, 2^17 - 1]`) is guaranteed to
        # saturate to `clamp_min` or `clamp_max`. Checking `pair_sum_65[17:65]` avoids two 66-bit
        # comparators and a 3-input 66-bit adder per lane while staying 100% mathematically exact.
        shifted_65  = Signal((65, True))
        first_65    = Signal((65, True))
        pair_sum_65 = Signal((65, True))
        ovf_pos     = Signal()
        ovf_neg     = Signal()
        sum_19      = Signal((19, True))
        zp_19       = Signal((19, True))
        cmin_19     = Signal((19, True))
        cmax_19     = Signal((19, True))
        scaled_19   = Signal((19, True))
        clamped_i8  = Signal((8, True))

        self.comb += [
            shifted_65.eq(Cat(s3_shifted, s3_shifted[63])),
            first_65.eq(
                Mux(
                    self.pair_add,
                    Cat(s3_pair_first, s3_pair_first[63]),
                    Constant(0, (65, True)),
                )
            ),
            pair_sum_65.eq(shifted_65 + first_65),
            ovf_pos.eq(~pair_sum_65[64] & (pair_sum_65[17:64] != 0)),
            ovf_neg.eq( pair_sum_65[64] & (pair_sum_65[17:64] != Replicate(Constant(1, 1), 47))),
            sum_19.eq(Cat(pair_sum_65[0:18], pair_sum_65[17])),
            zp_19.eq(Cat(self.zp_out, Replicate(self.zp_out[15], 3))),
            cmin_19.eq(Cat(self.clamp_min, Replicate(self.clamp_min[15], 3))),
            cmax_19.eq(Cat(self.clamp_max, Replicate(self.clamp_max[15], 3))),
            scaled_19.eq(sum_19 + zp_19),
            If(ovf_neg | (~ovf_pos & (scaled_19 < cmin_19)),
                clamped_i8.eq(self.clamp_min[0:8]),
            ).Elif(ovf_pos | (scaled_19 > cmax_19),
                clamped_i8.eq(self.clamp_max[0:8]),
            ).Else(
                clamped_i8.eq(scaled_19[0:8]),
            ),
        ]

        s4_q_i8 = Signal((8, True), reset_less=True)
        self.comb += source.q_i8.eq(s4_q_i8)

        # Synchronous 4-stage pipeline registers ---------------------------------------------------
        self.sync += If(~self.pair_add,
            s0_second.eq(0),
        ).Elif(pipe_ce & sink.valid,
            s0_second.eq(~s0_second),
        )

        self.sync += If(pipe_ce,
            # Stage 1.
            s1_valid.eq(sink.valid),
            s1_second.eq(s0_second),
            s1_last.eq(sink.last),
            s1_acc_biased.eq(sum_c33),
            s1_mult.eq(mult_in_s32),
            s1_rshift.eq(sink.rshift_u8),

            # Stage 2.
            s2_valid.eq(s1_valid),
            s2_second.eq(s1_second),
            s2_last.eq(s1_last),
            s2_prod.eq(prod_c64),
            s2_rshift.eq(s1_rshift),

            # Stage 3.
            s3_valid.eq(s2_valid),
            s3_second.eq(s2_second),
            s3_last.eq(s2_last),
            s3_shifted.eq(shifted_c64),

            # Stage 3 -> Stage 4 pair capture & output register.
            If(self.pair_add & s3_valid & ~s3_second,
                s3_pair_first.eq(s3_shifted),
            ),
            s4_valid.eq(Mux(self.pair_add, s3_valid & s3_second, s3_valid)),
            s4_last.eq(s3_last),
            s4_q_i8.eq(clamped_i8),
        )
