#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""On-chip [TM, TN] INT32 output-stationary tile accumulator for LiteXNN (Unit U4)."""

from migen import *

from litex.gen import *


# Tile Accumulator ---------------------------------------------------------------------------------

class TileAccumulator(LiteXModule):
    """Banked `[tile_m, tile_n]` signed INT32 tile accumulator.

    Storage is organized as `lanes_n` parallel `32-bit` memories of depth `tile_m * (tile_n // lanes_n)`.
    On 7-Series FPGAs (`depth <= 64`), this maps directly to compact `RAM32M`/`RAM64M` distributed
    LUTRAMs (~16 LUTs per lane, zero BRAMs, zero large FF muxes).

    Supports:
      - `acc_init == 1`: overwrite `(acc_m, acc_ng)` with `0 + sums_i` on the first K-step.
      - `acc_init == 0`: accumulate `mem[acc_m, acc_ng] + sums_i` across subsequent K-steps and
                         multi-chunk K passes (`accum_out == 0` followed by `accum_init == 0`).
      - Random/sequential `(rd_m, rd_n)` readout for feeding `RequantEpilogue`.
    """
    def __init__(self, tile_m=16, tile_n=16, lanes_n=8):
        if tile_m <= 0 or tile_n <= 0 or lanes_n <= 0:
            raise ValueError("tile_m, tile_n, and lanes_n must be >= 1.")
        if tile_n % lanes_n != 0:
            raise ValueError(f"tile_n ({tile_n}) must be a multiple of lanes_n ({lanes_n}).")

        self.tile_m   = tile_m
        self.tile_n   = tile_n
        self.lanes_n  = lanes_n
        self.n_groups = n_groups = tile_n // lanes_n

        m_bits    = max(1, bits_for(tile_m - 1))
        n_bits    = max(1, bits_for(tile_n - 1))
        ng_bits   = max(1, bits_for(n_groups - 1))
        lane_bits = max(1, bits_for(lanes_n - 1))

        # Write / accumulate port (accepts `lanes_n` INT32 partial sums in parallel).
        self.acc_valid = Signal()
        self.acc_init  = Signal()
        self.acc_m     = Signal(m_bits)
        self.acc_ng    = Signal(ng_bits)
        self.sums_i    = [Signal((32, True), name=f"sum_in_l{l}") for l in range(lanes_n)]

        # Readout port (addresses a single `(rd_m, rd_n)` INT32 element for legacy scalar readout).
        self.rd_m        = Signal(m_bits)
        self.rd_n        = Signal(n_bits)
        self.rd_data     = Signal((32, True))

        # Vector readout port (addresses `lanes_n` parallel INT32 elements for `(vec_rd_m, vec_rd_ng)`).
        self.vec_rd_en   = Signal()
        self.vec_rd_m    = Signal(m_bits)
        self.vec_rd_ng   = Signal(ng_bits)
        self.vec_rd_data = [Signal((32, True), name=f"vec_rd_l{l}") for l in range(lanes_n)]

        # # #

        mem_depth = max(2, tile_m * n_groups)
        addr_bits = max(1, bits_for(mem_depth - 1))

        wr_idx = Signal(addr_bits)
        self.comb += wr_idx.eq(self.acc_m * n_groups + self.acc_ng)

        # Map `rd_n` -> `(rd_ng, rd_lane)` via a static Case table so both power-of-two and
        # non-power-of-two `lanes_n` synthesize cleanly without runtime division/modulo.
        rd_ng   = Signal(ng_bits)
        rd_lane = Signal(lane_bits)
        rd_n_cases = {
            n_val: [
                rd_ng.eq(n_val // lanes_n),
                rd_lane.eq(n_val % lanes_n),
            ]
            for n_val in range(tile_n)
        }
        rd_n_cases["default"] = [rd_ng.eq(0), rd_lane.eq(0)]
        self.comb += Case(self.rd_n, rd_n_cases)

        eff_rd_m  = Signal(m_bits)
        eff_rd_ng = Signal(ng_bits)
        rd_idx    = Signal(addr_bits)
        self.comb += [
            eff_rd_m.eq(Mux(self.vec_rd_en, self.vec_rd_m, self.rd_m)),
            eff_rd_ng.eq(Mux(self.vec_rd_en, self.vec_rd_ng, rd_ng)),
            rd_idx.eq(eff_rd_m * n_groups + eff_rd_ng),
        ]

        # Banked distributed memories (one 32-bit 2-port bank per output lane; RMW and drain are
        # strictly disjoint in time, so sharing a single read port halves LUTRAM primitives).
        lane_drain_vals = []
        eff_mem_rd_adr  = Signal(addr_bits)
        self.comb += eff_mem_rd_adr.eq(Mux(self.acc_valid, wr_idx, rd_idx))

        for l in range(lanes_n):
            mem = Memory(32, mem_depth, name=f"accum_lane{l}")
            rd_port = mem.get_port(async_read=True)
            wr_port = mem.get_port(write_capable=True)
            self.specials += mem, rd_port, wr_port

            old_i32  = Signal((32, True), name=f"old_acc_l{l}")
            base_i32 = Signal((32, True), name=f"base_acc_l{l}")
            next_i32 = Signal((32, True), name=f"next_acc_l{l}")

            self.comb += [
                rd_port.adr.eq(eff_mem_rd_adr),
                old_i32.eq(rd_port.dat_r),
                base_i32.eq(Mux(self.acc_init, Constant(0, (32, True)), old_i32)),
                next_i32.eq(base_i32 + self.sums_i[l]),
                wr_port.adr.eq(wr_idx),
                wr_port.dat_w.eq(next_i32),
                wr_port.we.eq(self.acc_valid),
            ]

            drain_i32 = Signal((32, True), name=f"drain_acc_l{l}")
            self.comb += [
                drain_i32.eq(rd_port.dat_r),
                self.vec_rd_data[l].eq(drain_i32),
            ]
            lane_drain_vals.append(drain_i32)

        lane_mux_cases = {l: self.rd_data.eq(lane_drain_vals[l]) for l in range(lanes_n)}
        lane_mux_cases["default"] = self.rd_data.eq(0)
        self.comb += Case(rd_lane, lane_mux_cases)
