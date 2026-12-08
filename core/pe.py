#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Parameterizable SIMD INT8xINT8 -> INT32 dot-product PE array for LiteXNN (Unit U4)."""

from migen import *

from litex.gen import *


# SIMD Dot-Product PE Array ------------------------------------------------------------------------

class SIMDPEArray(LiteXModule):
    """Pipelined `lanes_n x simd_k` signed INT8xINT8 -> INT32 dot-product array.

    Pipeline latency is 3 clock cycles when `ce == 1`:
      - Stage 1:  Register all `lanes_n * simd_k` signed 16-bit products (`int8 * int8`).
      - Stage 1b: Register the first level of pairwise signed sums to break DSP-to-tree routing.
      - Stage 2:  Sum the remaining signed levels into a registered 32-bit signed output `sums_o[lane]`.

    Parameters
    ----------
    simd_k : int
        Inner reduction parallelism per cycle (number of INT8 elements per dot product).
    lanes_n : int
        Output-channel parallelism per cycle (number of parallel dot-product lanes).
    tag_width : int
        Width of sideband tag (`(m, n_group, accum_init)`) delayed in lockstep with `valid`.
    """
    def __init__(self, simd_k=8, lanes_n=8, tag_width=16):
        if simd_k <= 0 or lanes_n <= 0:
            raise ValueError(f"simd_k ({simd_k}) and lanes_n ({lanes_n}) must be >= 1.")
        if tag_width <= 0:
            raise ValueError(f"tag_width ({tag_width}) must be >= 1.")

        self.simd_k    = simd_k
        self.lanes_n   = lanes_n
        self.tag_width = tag_width

        # Control & sideband ports.
        self.ce       = Signal(reset=1)
        self.valid_i  = Signal()
        self.tag_i    = Signal(tag_width)
        self.s1_valid = Signal()
        self.valid_o  = Signal()
        self.tag_o    = Signal(tag_width)

        # Packed signed INT8 input vectors (little-endian: byte `s` at bits `[8*s + 7 : 8*s]`).
        self.act_vec = Signal(simd_k * 8)
        self.w_lanes = [Signal(simd_k * 8, name=f"w_lane{l}") for l in range(lanes_n)]

        # Registered signed INT32 dot-product results per output lane (`reset_less=True` gated by `valid_o`).
        self.sums_o  = [Signal((32, True), name=f"sum_lane{l}", reset_less=True) for l in range(lanes_n)]

        # # #

        # Unpack activation vector into explicit signed 8-bit wires.
        act_elems = [Signal((8, True), name=f"act_s{s}") for s in range(simd_k)]
        for s in range(simd_k):
            self.comb += act_elems[s].eq(self.act_vec[8 * s : 8 * (s + 1)])

        # Stage 1: Signed 8x8 -> 16-bit registered multiplications ---------------------------------
        s1_valid  = Signal()
        s1_tag    = Signal(tag_width, reset_less=True)
        s1b_valid = Signal()
        s1b_tag   = Signal(tag_width, reset_less=True)
        self.comb += self.s1_valid.eq(s1_valid | s1b_valid)

        s1_prods = [
            [
                Signal(
                    (16, True),
                    name=f"prod_l{l}_s{s}",
                    reset_less=True,
                    attr={("use_dsp", "yes")},
                )
                for s in range(simd_k)
            ]
            for l in range(lanes_n)
        ]

        s1_sync = [
            s1_valid.eq(self.valid_i),
            s1_tag.eq(self.tag_i),
            s1b_valid.eq(s1_valid),
            s1b_tag.eq(s1_tag),
        ]
        for l in range(lanes_n):
            for s in range(simd_k):
                w_elem = Signal((8, True),  name=f"w_l{l}_s{s}")
                prod_c = Signal((16, True), name=f"prod_comb_l{l}_s{s}")
                self.comb += [
                    w_elem.eq(self.w_lanes[l][8 * s : 8 * (s + 1)]),
                    prod_c.eq(act_elems[s] * w_elem),
                ]
                s1_sync.append(s1_prods[l][s].eq(prod_c))

        # Stage 1b & Stage 2: Pipelined signed binary adder tree per lane --------------------------
        s2_valid = Signal()
        s2_tag   = Signal(tag_width, reset_less=True)
        self.comb += [
            self.valid_o.eq(s2_valid),
            self.tag_o.eq(s2_tag),
        ]

        s2_sync = [
            s2_valid.eq(s1b_valid),
            s2_tag.eq(s1b_tag),
        ]

        for l in range(lanes_n):
            s1b_nodes = []
            for idx in range(0, len(s1_prods[l]), 2):
                if idx + 1 < len(s1_prods[l]):
                    a_nd  = s1_prods[l][idx]
                    b_nd  = s1_prods[l][idx + 1]
                    out_w = min(32, max(len(a_nd), len(b_nd)) + 1)
                    p_c   = Signal((out_w, True), name=f"tree_l{l}_v0_c{idx // 2}", attr={("use_dsp", "no")})
                    p_r   = Signal((out_w, True), name=f"tree_l{l}_v0_r{idx // 2}", reset_less=True)
                    self.comb += p_c.eq(a_nd + b_nd)
                    s1_sync.append(p_r.eq(p_c))
                    s1b_nodes.append(p_r)
                else:
                    a_nd = s1_prods[l][idx]
                    p_r  = Signal((len(a_nd), True), name=f"tree_l{l}_v0_r{idx // 2}", reset_less=True)
                    s1_sync.append(p_r.eq(a_nd))
                    s1b_nodes.append(p_r)

            level_nodes = s1b_nodes
            lvl = 1
            while len(level_nodes) > 1:
                next_nodes = []
                for idx in range(0, len(level_nodes), 2):
                    if idx + 1 < len(level_nodes):
                        a_nd = level_nodes[idx]
                        b_nd = level_nodes[idx + 1]
                        out_w = min(32, max(len(a_nd), len(b_nd)) + 1)
                        pair_sum = Signal(
                            (out_w, True),
                            name=f"tree_l{l}_v{lvl}_i{idx // 2}",
                            attr={("use_dsp", "no")},
                        )
                        self.comb += pair_sum.eq(a_nd + b_nd)
                        next_nodes.append(pair_sum)
                    else:
                        next_nodes.append(level_nodes[idx])
                level_nodes = next_nodes
                lvl += 1

            s2_sync.append(self.sums_o[l].eq(level_nodes[0]))

        self.sync += If(self.ce, *s1_sync, *s2_sync)
