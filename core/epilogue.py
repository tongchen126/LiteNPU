#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""64-bit fixed-point requantization & clamping epilogue pipeline for LiteXNN (Unit U4)."""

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

        # # #

        # Lockstep 4-stage pipeline clock enable: depends ONLY on output register `s4_valid`
        # and downstream `source.ready` (never on `sink.valid`).
        s1_valid = Signal()
        s2_valid = Signal()
        s3_valid = Signal()
        s4_valid = Signal()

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
        prod_c64  = Signal((64, True))
        s1_acc64  = Signal((64, True))
        s1_mult64 = Signal((64, True))

        self.comb += [
            s1_acc64.eq(Cat(s1_acc_biased, Replicate(s1_acc_biased[32], 31))),
            s1_mult64.eq(Cat(s1_mult, Replicate(s1_mult[31], 32))),
            prod_c64.eq(s1_acc64 * s1_mult64),
        ]

        s2_prod   = Signal((64, True), reset_less=True)
        s2_rshift = Signal(8,          reset_less=True)

        # Stage 3: Round-half-up offset + exact 64-bit signed arithmetic right shift ---------------
        round_offset = Signal((64, True))
        round_cases  = {0: round_offset.eq(Constant(0, (64, True)))}
        for k in range(1, 64):
            round_cases[k] = round_offset.eq(Constant(1 << (k - 1), (64, True)))
        round_cases["default"] = round_offset.eq(Constant(0, (64, True)))
        self.comb += Case(s2_rshift, round_cases)

        nudged_c64  = Signal((64, True))
        shifted_c64 = Signal((64, True))
        self.comb += nudged_c64.eq(s2_prod + round_offset)

        shift_cases = {0: shifted_c64.eq(nudged_c64)}
        for k in range(1, 64):
            shift_cases[k] = shifted_c64.eq(Cat(nudged_c64[k:64], Replicate(nudged_c64[63], k)))
        shift_cases["default"] = shift_cases[63]
        self.comb += Case(s2_rshift, shift_cases)

        s3_shifted = Signal((64, True), reset_less=True)

        # Stage 4: Output zero-point addition + full-range 65-bit signed clamping ------------------
        shifted_65 = Signal((65, True))
        zp_65      = Signal((65, True))
        cmin_65    = Signal((65, True))
        cmax_65    = Signal((65, True))
        scaled_65  = Signal((65, True))
        clamped_i8 = Signal((8, True))

        self.comb += [
            shifted_65.eq(Cat(s3_shifted, s3_shifted[63])),
            zp_65.eq(Cat(self.zp_out, Replicate(self.zp_out[15], 49))),
            cmin_65.eq(Cat(self.clamp_min, Replicate(self.clamp_min[15], 49))),
            cmax_65.eq(Cat(self.clamp_max, Replicate(self.clamp_max[15], 49))),
            scaled_65.eq(shifted_65 + zp_65),
            If(scaled_65 < cmin_65,
                clamped_i8.eq(self.clamp_min[0:8]),
            ).Elif(scaled_65 > cmax_65,
                clamped_i8.eq(self.clamp_max[0:8]),
            ).Else(
                clamped_i8.eq(scaled_65[0:8]),
            ),
        ]

        s4_q_i8 = Signal((8, True), reset_less=True)
        self.comb += source.q_i8.eq(s4_q_i8)

        # Synchronous 4-stage pipeline registers ---------------------------------------------------
        self.sync += If(pipe_ce,
            # Stage 1.
            s1_valid.eq(sink.valid),
            s1_last.eq(sink.last),
            s1_acc_biased.eq(sum_c33),
            s1_mult.eq(mult_in_s32),
            s1_rshift.eq(sink.rshift_u8),

            # Stage 2.
            s2_valid.eq(s1_valid),
            s2_last.eq(s1_last),
            s2_prod.eq(prod_c64),
            s2_rshift.eq(s1_rshift),

            # Stage 3.
            s3_valid.eq(s2_valid),
            s3_last.eq(s2_last),
            s3_shifted.eq(shifted_c64),

            # Stage 4.
            s4_valid.eq(s3_valid),
            s4_last.eq(s3_last),
            s4_q_i8.eq(clamped_i8),
        )
