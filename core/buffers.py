#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""On-chip synchronous Block RAM table/tile buffers and output stream word-packer (Unit U4)."""

from functools import reduce
from operator import or_

from migen import *

from litex.gen import *

from litenpu.common import (
    LOWBIT_GROUP_ENTRY_BYTES,
    HardwareConfig,
    align_up,
)


def apply_small_sync_ram_style(mem: Memory, small_ram_style: str = "auto") -> Memory:
    """Optionally attach `ram_style` synthesis attribute to a <=2-port synchronous `Memory`."""
    style = str(small_ram_style).strip().lower() if small_ram_style is not None else "auto"
    if style in ("block", "distributed"):
        if not hasattr(mem, "attr"):
            mem.attr = set()
        mem.attr.add(("ram_style", style))
    return mem


def validate_num_slots(num_slots: int) -> int:
    """Validate parameterized tile buffer slot count (`2 <= num_slots <= 8`)."""
    if isinstance(num_slots, bool) or not isinstance(num_slots, int):
        raise TypeError(
            f"num_slots must be a Python int in [2..8], got {type(num_slots).__name__}: {num_slots!r}"
        )
    if num_slots < 2 or num_slots > 8:
        raise ValueError(f"num_slots ({num_slots}) must be in [2..8].")
    return int(num_slots)


def next_slot_expr(slot_sig, num_slots: int):
    """Return circular `(slot_sig + 1) mod num_slots` expression with minimal LUT logic."""
    if num_slots == 2:
        return ~slot_sig
    if (num_slots & (num_slots - 1)) == 0:
        return (slot_sig + 1)[:slot_sig.nbits]
    return Mux(slot_sig == (num_slots - 1), Constant(0, slot_sig.nbits), slot_sig + 1)


def legacy_2slot_toggle_expr(slot_sig):
    """Return exact 2-slot `0 <-> 1` toggle expression regardless of `slot_sig` bit width."""
    if slot_sig.nbits == 1:
        return ~slot_sig
    return Mux(slot_sig == 0, Constant(1, slot_sig.nbits), Constant(0, slot_sig.nbits))


class TileSlotTracker(LiteXModule):
    """Parameterized `num_slots` tile-buffer occupancy (`allocated`) & readiness (`ready`) tracker.

    Implemented purely with `2 * num_slots` flip-flops (zero BRAM/LUTRAM, zero combinational
    `VALID <-> READY` loops). In default 2-slot legacy mode (`alloc_en == 0`), tracks the exact
    ping-pong `buf0_ready`/`buf1_ready` semantics; in cross-K-tile prefetch mode (`RW-2.2a`),
    separates issue-side slot reservation (`alloc_en`) from receive-side slot completion
    (`ready_en`) and compute-side slot release (`free_en`).
    """
    def __init__(self, num_slots: int = 2):
        num_slots = validate_num_slots(num_slots)
        slot_bits = max(1, bits_for(num_slots - 1))

        self.num_slots = num_slots
        self.slot_bits = slot_bits

        # Control inputs (synchronous updates).
        self.clear      = Signal()
        self.alloc_en   = Signal()
        self.alloc_slot = Signal(slot_bits)
        self.ready_en   = Signal()
        self.ready_slot = Signal(slot_bits)
        self.free_en    = Signal()
        self.free_slot  = Signal(slot_bits)

        # Combinational queries over registered per-slot flags.
        self.query_alloc_slot      = Signal(slot_bits)
        self.query_alloc_busy      = Signal()
        self.query_ld_slot         = Signal(slot_bits)
        self.query_ld_busy         = Signal()
        self.query_other_ld_slot   = Signal(slot_bits)
        self.query_other_ld_busy   = Signal()
        self.query_cp_slot         = Signal(slot_bits)
        self.query_cp_avail        = Signal()
        self.query_next_cp_slot    = Signal(slot_bits)
        self.query_next_cp_avail   = Signal()

        self.slot_allocated = [Signal(name=f"tile_slot{s}_alloc") for s in range(num_slots)]
        self.slot_ready     = [Signal(name=f"tile_slot{s}_ready") for s in range(num_slots)]

        # # #

        for s in range(num_slots):
            self.sync += [
                If(self.clear,
                    self.slot_allocated[s].eq(0),
                    self.slot_ready[s].eq(0),
                ).Else(
                    If(self.free_en & (self.free_slot == s),
                        self.slot_allocated[s].eq(0),
                        self.slot_ready[s].eq(0),
                    ).Else(
                        If(self.alloc_en & (self.alloc_slot == s),
                            self.slot_allocated[s].eq(1),
                        ),
                        If(self.ready_en & (self.ready_slot == s),
                            self.slot_allocated[s].eq(1),
                            self.slot_ready[s].eq(1),
                        ),
                    ),
                ),
            ]

        def _drive_slot_query(dst_sig, sel_sig, src_list):
            if num_slots == 2:
                self.comb += dst_sig.eq(Mux(sel_sig, src_list[1], src_list[0]))
            else:
                cases = {s: dst_sig.eq(src_list[s]) for s in range(num_slots)}
                cases["default"] = dst_sig.eq(0)
                self.comb += Case(sel_sig, cases)

        _drive_slot_query(self.query_alloc_busy,    self.query_alloc_slot,    self.slot_allocated)
        _drive_slot_query(self.query_ld_busy,       self.query_ld_slot,       self.slot_ready)
        _drive_slot_query(self.query_other_ld_busy, self.query_other_ld_slot, self.slot_ready)
        _drive_slot_query(self.query_cp_avail,      self.query_cp_slot,       self.slot_ready)
        _drive_slot_query(self.query_next_cp_avail, self.query_next_cp_slot,  self.slot_ready)


# 1. Banked Per-Channel Epilogue Parameter Table Buffer --------------------------------------------

class EpilogueParamBuffer(LiteXModule):
    """Banked per-channel `(bias, mult, shift, wzp)` synchronous Block RAM table & loader unpacker.

    Uses vendor-agnostic synchronous `Memory(..., async_read=False, mode=READ_FIRST)` banks sized
    above the synthesis Block RAM inference threshold (`>= 1024` bits per RAM):
      - `epi_bm_b*`: `drain_lanes` x `Memory(64, max(16, n_vecs))` (`we_granularity=32`) storing
        packed `{mult_i32, bias_i32}` per lane (`1` `RAMB36` / `M20K` per lane, `0` LUTRAM).
      - `epi_sz_p*`: `ceil(drain_lanes / 2)` x `Memory(32, max(32, n_vecs))` (`we_granularity=16`)
        storing packed `{wzp_i8, shift_u8}` pairs (`1` `RAMB18` per 2 lanes, `0` LUTRAM).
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

        bm_bank_depth   = max(16, n_vecs)
        bm_addr_bits    = max(1, bits_for(bm_bank_depth - 1))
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

        addr_bits = cfg.phys_addr_width

        # Loader control & DMA data inputs/outputs.
        self.clear_valid        = Signal()
        self.load_reset         = Signal()
        self.load_step          = Signal()
        self.req_addr           = Signal(addr_bits)
        self.req_onchip         = Signal()
        self.rd_data_bits       = Signal(dw)
        self.is_bmm_scalar      = Signal()
        self.is_pw_epi          = Signal()
        self.cmd_bytes          = Signal(32)
        self.rd_data_ready_unit = Signal()
        self.load_done          = Signal()
        self.epi_valid          = Signal()
        self.cached_epi_addr    = Signal(addr_bits)
        self.cached_epi_onchip  = Signal()
        self.cached_bmm_scalar  = Signal()
        self.cached_pw_epi      = Signal()

        # Shared scalar `ch0` / `ch1` registers (exposed for `PointwiseEngine` `ADD`/`MUL`).
        self.ch0_bias  = Signal((32, True), reset_less=True)
        self.ch0_mult  = Signal((32, True), reset_less=True)
        self.ch0_shift = Signal(8,          reset_less=True)
        self.ch0_wzp   = Signal((8, True),  reset_less=True)
        self.ch1_bias  = Signal((32, True), reset_less=True)
        self.ch1_mult  = Signal((32, True), reset_less=True)
        self.ch1_shift = Signal(8,          reset_less=True)

        # Drain synchronous readout inputs (`Cycle T`) & per-lane outputs (`Cycle T+1`).
        self.rd_en       = Signal(reset=1)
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

        # Check whether paired `(2*p, 2*p+1)` lanes always share the same `row` on `fld == 2` beats.
        pair_sz_ok = (drain_lanes % 2) == 0
        if pair_sz_ok and epi_fast_unpack:
            for b_idx in range(epi_total_beats):
                pair_rows = {}
                for j in range(u32_per_beat):
                    w_idx = b_idx * u32_per_beat + j
                    ch    = w_idx // 3
                    fld   = w_idx % 3
                    if ch >= tn or fld != 2:
                        continue
                    pair_idx = (ch % drain_lanes) // 2
                    row      = ch // drain_lanes
                    if pair_idx in pair_rows and pair_rows[pair_idx] != row:
                        pair_sz_ok = False
                if not pair_sz_ok:
                    break

        bm_wrs = []
        bm_rds = []
        for d in range(drain_lanes):
            bm_mem = apply_small_sync_ram_style(
                Memory(64, bm_bank_depth, name=f"epi_bm_b{d}"),
                cfg.small_ram_style,
            )
            bm_wr  = bm_mem.get_port(write_capable=True, we_granularity=32, mode=READ_FIRST)
            bm_rd  = bm_mem.get_port(async_read=False, has_re=True, mode=READ_FIRST)
            self.specials += bm_mem, bm_wr, bm_rd
            bm_wrs.append(bm_wr)
            bm_rds.append(bm_rd)

        sz_wrs       = []
        sz_rds       = []
        sz_bank_dep  = max(32, n_vecs) if pair_sz_ok else max(64, n_vecs)
        sz_addr_bits = max(1, bits_for(sz_bank_dep - 1))
        if pair_sz_ok:
            for p in range(drain_lanes // 2):
                sz_mem = apply_small_sync_ram_style(
                    Memory(32, sz_bank_dep, name=f"epi_sz_p{p}"),
                    cfg.small_ram_style,
                )
                sz_wr  = sz_mem.get_port(write_capable=True, we_granularity=16, mode=READ_FIRST)
                sz_rd  = sz_mem.get_port(async_read=False, has_re=True, mode=READ_FIRST)
                self.specials += sz_mem, sz_wr, sz_rd
                sz_wrs.append(sz_wr)
                sz_rds.append(sz_rd)
        else:
            for d in range(drain_lanes):
                sz_mem = apply_small_sync_ram_style(
                    Memory(16, sz_bank_dep, name=f"epi_sz_b{d}"),
                    cfg.small_ram_style,
                )
                sz_wr  = sz_mem.get_port(write_capable=True, mode=READ_FIRST)
                sz_rd  = sz_mem.get_port(async_read=False, has_re=True, mode=READ_FIRST)
                self.specials += sz_mem, sz_wr, sz_rd
                sz_wrs.append(sz_wr)
                sz_rds.append(sz_rd)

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

        self.sync += [
            If(self.clear_valid,
                self.epi_valid.eq(0),
            ).Elif(self.load_reset,
                self.epi_valid.eq(0),
                self.cached_epi_addr.eq(self.req_addr),
                self.cached_epi_onchip.eq(self.req_onchip),
                self.cached_bmm_scalar.eq(self.is_bmm_scalar),
                self.cached_pw_epi.eq(self.is_pw_epi),
            ).Elif(self.load_step & self.load_done,
                self.epi_valid.eq(1),
            ),
        ]

        # Write-Side Unpacker (`epi_fast_unpack` with zero-default-free `dat_w` routing).
        if epi_fast_unpack:
            bank_fld_hits     = {(d, fld): [] for d in range(drain_lanes) for fld in range(3)}
            epi_fast_ch0_cases = {}

            for b_idx in range(epi_total_beats):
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
                    bank_fld_hits[(bank, fld)].append((b_idx, row, j))

                    w32 = self.rd_data_bits[32 * j : 32 * (j + 1)]
                    if fld == 0:
                        if ch == 0:
                            sync_stmts.append(self.ch0_bias.eq(w32))
                        elif ch == 1 and has_pointwise:
                            sync_stmts.append(self.ch1_bias.eq(w32))
                    elif fld == 1:
                        if ch == 0:
                            sync_stmts.append(self.ch0_mult.eq(w32))
                        elif ch == 1 and has_pointwise:
                            sync_stmts.append(self.ch1_mult.eq(w32))
                    else:
                        if ch == 0:
                            sync_stmts.append(self.ch0_shift.eq(w32[0:8]))
                            if has_wzp or has_spatial2d:
                                sync_stmts.append(self.ch0_wzp.eq(w32[8:16]))
                        elif ch == 1 and has_pointwise:
                            sync_stmts.append(self.ch1_shift.eq(w32[0:8]))
                        if has_spatial2d:
                            sync_stmts.append(dw_wzp_arr[ch].eq(w32[8:16]))
                if sync_stmts:
                    epi_fast_ch0_cases[b_idx] = sync_stmts

            def _drive_word_from_hits(sig32: Signal, hits: list[tuple[int, int, int]]) -> None:
                if not hits:
                    self.comb += sig32.eq(0)
                    return
                js = sorted({j for _, _, j in hits})
                if len(js) == 1:
                    j0 = js[0]
                    self.comb += sig32.eq(self.rd_data_bits[32 * j0 : 32 * (j0 + 1)])
                else:
                    j_def = hits[0][2]
                    cases = {
                        b: sig32.eq(self.rd_data_bits[32 * j : 32 * (j + 1)])
                        for b, _, j in hits
                    }
                    cases["default"] = sig32.eq(self.rd_data_bits[32 * j_def : 32 * (j_def + 1)])
                    self.comb += Case(epi_beat_cnt, cases)

            def _drive_row_from_hits(adr_sig: Signal, hits: list[tuple[int, int, int]]) -> None:
                if not hits:
                    self.comb += adr_sig.eq(0)
                    return
                rows = sorted({r for _, r, _ in hits})
                if len(rows) == 1:
                    self.comb += adr_sig.eq(rows[0])
                else:
                    r_def = hits[0][1]
                    cases = {b: adr_sig.eq(r) for b, r, _ in hits}
                    cases["default"] = adr_sig.eq(r_def)
                    self.comb += Case(epi_beat_cnt, cases)

            def _beat_match_expr(hits: list[tuple[int, int, int]]):
                if not hits:
                    return Constant(0, 1)
                return reduce(or_, [(epi_beat_cnt == b) for b, _, _ in hits])

            for d in range(drain_lanes):
                hits_b = bank_fld_hits[(d, 0)]
                hits_m = bank_fld_hits[(d, 1)]
                dat_b  = Signal(32, name=f"epi_wdat_b_d{d}")
                dat_m  = Signal(32, name=f"epi_wdat_m_d{d}")
                _drive_word_from_hits(dat_b, hits_b)
                _drive_word_from_hits(dat_m, hits_m)
                _drive_row_from_hits(bm_wrs[d].adr, hits_b + hits_m)
                self.comb += [
                    bm_wrs[d].dat_w.eq(Cat(dat_b, dat_m)),
                    bm_wrs[d].we[0].eq(self.load_step & _beat_match_expr(hits_b)),
                    bm_wrs[d].we[1].eq(self.load_step & _beat_match_expr(hits_m)),
                ]

            if pair_sz_ok:
                for p in range(drain_lanes // 2):
                    hits_0 = bank_fld_hits[(2 * p,     2)]
                    hits_1 = bank_fld_hits[(2 * p + 1, 2)]
                    w32_s0 = Signal(32, name=f"epi_wdat_sz0_p{p}")
                    w32_s1 = Signal(32, name=f"epi_wdat_sz1_p{p}")
                    sz16_0 = Signal(16, name=f"epi_wsz16_0_p{p}")
                    sz16_1 = Signal(16, name=f"epi_wsz16_1_p{p}")
                    _drive_word_from_hits(w32_s0, hits_0)
                    _drive_word_from_hits(w32_s1, hits_1)
                    _drive_row_from_hits(sz_wrs[p].adr, hits_0 + hits_1)
                    self.comb += [
                        sz16_0.eq(w32_s0[0:16] if has_wzp else Cat(w32_s0[0:8], Constant(0, 8))),
                        sz16_1.eq(w32_s1[0:16] if has_wzp else Cat(w32_s1[0:8], Constant(0, 8))),
                        sz_wrs[p].dat_w.eq(Cat(sz16_0, sz16_1)),
                        sz_wrs[p].we[0].eq(self.load_step & _beat_match_expr(hits_0)),
                        sz_wrs[p].we[1].eq(self.load_step & _beat_match_expr(hits_1)),
                    ]
            else:
                for d in range(drain_lanes):
                    hits_s = bank_fld_hits[(d, 2)]
                    w32_s  = Signal(32, name=f"epi_wdat_sz_d{d}")
                    _drive_word_from_hits(w32_s, hits_s)
                    _drive_row_from_hits(sz_wrs[d].adr, hits_s)
                    self.comb += [
                        sz_wrs[d].dat_w.eq(w32_s[0:16] if has_wzp else Cat(w32_s[0:8], Constant(0, 8))),
                        sz_wrs[d].we.eq(self.load_step & _beat_match_expr(hits_s)),
                    ]

            self.comb += [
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
            epi_wr_row    = Signal(bm_addr_bits)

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
            sz16_word       = Signal(16)

            self.comb += [
                Case(epi_sub_idx, epi_u32_cases),
                Case(epi_ch_idx, epi_ch_cases),
                epi_beat_done.eq(epi_sub_idx == (u32_per_beat - 1)),
                self.rd_data_ready_unit.eq(epi_beat_done),
                self.load_done.eq(epi_beat_done & (epi_beat_cnt == (epi_cmd_beats - 1))),
                epi_wr_bias_en.eq(self.load_step & (epi_ch_idx < tn) & (epi_field_idx == 0)),
                epi_wr_mult_en.eq(self.load_step & (epi_ch_idx < tn) & (epi_field_idx == 1)),
                epi_wr_shift_en.eq(self.load_step & (epi_ch_idx < tn) & (epi_field_idx == 2)),
                sz16_word.eq(epi_u32_word[0:16] if has_wzp else Cat(epi_u32_word[0:8], Constant(0, 8))),
            ]

            for d in range(drain_lanes):
                lane_hit = Signal()
                self.comb += [
                    lane_hit.eq(epi_wr_lane == d),
                    bm_wrs[d].adr.eq(epi_wr_row),
                    bm_wrs[d].dat_w.eq(Cat(epi_u32_word, epi_u32_word)),
                    bm_wrs[d].we[0].eq(epi_wr_bias_en & lane_hit),
                    bm_wrs[d].we[1].eq(epi_wr_mult_en & lane_hit),
                ]
            if pair_sz_ok:
                for p in range(drain_lanes // 2):
                    self.comb += [
                        sz_wrs[p].adr.eq(epi_wr_row[:sz_addr_bits]),
                        sz_wrs[p].dat_w.eq(Cat(sz16_word, sz16_word)),
                        sz_wrs[p].we[0].eq(epi_wr_shift_en & (epi_wr_lane == (2 * p))),
                        sz_wrs[p].we[1].eq(epi_wr_shift_en & (epi_wr_lane == (2 * p + 1))),
                    ]
            else:
                for d in range(drain_lanes):
                    self.comb += [
                        sz_wrs[d].adr.eq(epi_wr_row[:sz_addr_bits]),
                        sz_wrs[d].dat_w.eq(sz16_word),
                        sz_wrs[d].we.eq(epi_wr_shift_en & (epi_wr_lane == d)),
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

        # Drain-Side Synchronous Banked Read Wiring (`Cycle T` addr -> `Cycle T+1` outputs).
        if pair_sz_ok:
            for p in range(drain_lanes // 2):
                self.comb += [
                    sz_rds[p].adr.eq(self.rd_n_vec),
                    sz_rds[p].re.eq(self.rd_en),
                ]
        else:
            for d in range(drain_lanes):
                self.comb += [
                    sz_rds[d].adr.eq(self.rd_n_vec),
                    sz_rds[d].re.eq(self.rd_en),
                ]

        for d in range(drain_lanes):
            sz_slice16 = (
                sz_rds[d // 2].dat_r[16 * (d % 2) : 16 * ((d % 2) + 1)]
                if pair_sz_ok else
                sz_rds[d].dat_r
            )
            self.comb += [
                bm_rds[d].adr.eq(self.rd_n_vec),
                bm_rds[d].re.eq(self.rd_en),
                self.bias_o[d].eq(
                    Mux(self.pool_bypass, -self.zp_i16, Mux(self.per_channel, bm_rds[d].dat_r[0:32], self.ch0_bias))
                ),
                self.mult_o[d].eq(
                    Mux(self.pool_bypass, Constant(1, (32, True)), Mux(self.per_channel, bm_rds[d].dat_r[32:64], self.ch0_mult))
                ),
                self.shift_o[d].eq(
                    Mux(self.pool_bypass, Constant(0, 8), Mux(self.per_channel, sz_slice16[0:8], self.ch0_shift))
                ),
            ]
            if has_wzp:
                self.comb += self.wzp_o[d].eq(Mux(self.per_channel, sz_slice16[8:16], self.ch0_wzp))
            else:
                self.comb += self.wzp_o[d].eq(0)


# 2. Shared 256-Byte Programmable Activation LUT Buffer --------------------------------------------

class LutTableBuffer(LiteXModule):
    """Shared `drain_lanes x 256B` synchronous Block RAM LUT serving `FUSED_LUT` and `LUT_ACT`.

    Pairs adjacent read lanes `(2*p, 2*p+1)` onto True-Dual-Port `Memory(8, 256)` instances
    (`async_read=False, has_re=True, mode=READ_FIRST`) so `8` parallel lookup lanes map cleanly to
    `4` `RAMB18` (`2.0` `RAMB36`) blocks with `0` LUTRAMs and stall-safe read-enable gating.
    """
    def __init__(self, dma_bus_width: int, drain_lanes: int, small_ram_style: str = "auto"):
        dma_bytes       = dma_bus_width // 8
        lut_total_beats = 256 // dma_bytes

        self.clear_valid  = Signal()
        self.load_reset   = Signal()
        self.load_step    = Signal()
        self.rd_data_bits = Signal(dma_bus_width)
        self.rd_en        = Signal(reset=1)

        self.lut_valid = Signal()
        self.beat_done = Signal()
        self.load_done = Signal()
        self.rd_adrs   = [Signal(8, name=f"lut_rd_adr_d{d}") for d in range(drain_lanes)]
        self.rd_dats   = [Signal(8, name=f"lut_rd_dat_d{d}") for d in range(drain_lanes)]

        # # #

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

        n_pairs = (drain_lanes + 1) // 2
        for p in range(n_pairs):
            l_mem  = apply_small_sync_ram_style(
                Memory(8, 256, name=f"lut_mem_p{p}"),
                small_ram_style,
            )
            port_a = l_mem.get_port(write_capable=True, async_read=False, has_re=True, mode=READ_FIRST)
            self.specials += l_mem, port_a

            d0 = 2 * p
            self.comb += [
                port_a.adr.eq(Mux(self.load_step, lut_wr_adr, self.rd_adrs[d0])),
                port_a.dat_w.eq(lut_wr_byte),
                port_a.we.eq(self.load_step),
                port_a.re.eq(self.rd_en & ~self.load_step),
                self.rd_dats[d0].eq(port_a.dat_r),
            ]
            d1 = 2 * p + 1
            if d1 < drain_lanes:
                port_b = l_mem.get_port(async_read=False, has_re=True, mode=READ_FIRST)
                self.specials += port_b
                self.comb += [
                    port_b.adr.eq(self.rd_adrs[d1]),
                    port_b.re.eq(self.rd_en & ~self.load_step),
                    self.rd_dats[d1].eq(port_b.dat_r),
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


# 3. Multi-Slot / Ping-Pong Activation Sub-Tile Buffer ---------------------------------------------

class ActivationPingPongBuffer(LiteXModule):
    """Multi-slot (`num_slots >= 2`, default `2`) `[TM, TK]` synchronous Block RAM activation tile.

    All `num_slots` banks are merged into the upper address bits of a single synchronous
    `Memory(dw, num_slots * next_pow2(depth))` (`READ_FIRST` write port + synchronous
    `async_read=False` read port), eliminating per-slot bank output muxes while preserving exact
    2-slot cycle/BRAM behavior when `num_slots == 2` and enabling `num_slots = 3/4` with zero
    extra RAMB36 blocks whenever `num_slots * bank_depth <= 512`.
    """
    def __init__(
        self,
        cfg:             HardwareConfig,
        has_pointwise:   bool,
        has_spatial2d:   bool,
        has_transformer: bool,
        has_lowbit:      bool,
        double_k_4b:     bool,
        num_slots:       int = 2,
    ):
        num_slots        = validate_num_slots(num_slots)
        slot_bits        = max(1, bits_for(num_slots - 1))
        tm               = cfg.tile_m
        tk               = cfg.tile_k
        sk               = cfg.simd_k
        dw               = cfg.dma_bus_width
        dma_bytes        = dw // 8
        dma_shift        = log2_int(dma_bytes)
        simd_bits        = sk * 8
        k_steps          = tk // sk
        act_row_words    = tk // dma_bytes
        act_total_words  = (tm * tk) // dma_bytes
        act_chunks_pword = dw // simd_bits
        act_mem_depth    = max(16, act_total_words)
        act_addr_bits    = max(1, bits_for(max(2, act_total_words) - 1))
        mem_addr_bits    = max(1, bits_for(act_mem_depth - 1))
        m_bits           = max(1, bits_for(tm - 1))
        ks_bits          = max(1, bits_for(k_steps - 1))

        self.num_slots       = num_slots
        self.slot_bits       = slot_bits
        self.act_row_words   = act_row_words
        self.act_total_words = act_total_words
        self.act_addr_bits   = act_addr_bits

        # Main / Spatial2D / BMM write-side inputs.
        self.ld_buf         = Signal(slot_bits)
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

        # Pointwise dual-bank (`src1 -> p0`, `src2 -> p1`) write & synchronous read inputs.
        self.pw_active  = Signal()
        self.pw_wr_buf  = Signal()
        self.pw_wr_adr  = Signal(act_addr_bits)
        self.pw_wr_en   = Signal()
        self.pw_rd_adr  = Signal(act_addr_bits)
        self.pw_rd_en   = Signal(reset=1)

        # Compute read-side inputs (`Cycle T`), synchronous outputs (`Cycle T+1`), & BRAM-output FFs (`Cycle T+2`).
        self.cp_buf      = Signal(slot_bits)
        self.comp_m      = Signal(m_bits)
        self.comp_ks     = Signal(ks_bits)
        self.act_slice_c = Signal(simd_bits)
        self.act_hi_c    = Signal(simd_bits)
        self.act_slice_r = Signal(simd_bits, reset_less=True)
        self.act_hi_r    = Signal(simd_bits, reset_less=True)

        # # #

        # Single merged multi-slot synchronous memory: slot select occupies the upper address bits,
        # so the synchronous read address `Cat(act_rd_adr, cp_buf)` returns the requested slot's
        # word in `Cycle T+1` without an external read-bank mux. Non-power-of-two per-slot depths
        # are padded to `next_pow2(act_mem_depth)` per slot; padded locations are never addressed.
        act_bank_depth      = 1 << mem_addr_bits
        act_mem_total_depth = num_slots * act_bank_depth
        act_mem = apply_small_sync_ram_style(
            Memory(dw, act_mem_total_depth, name="act_tile_mem_merged"),
            cfg.small_ram_style,
        )
        act_wr = act_mem.get_port(write_capable=True, mode=READ_FIRST)
        act_rd = act_mem.get_port(async_read=False, has_re=True, mode=READ_FIRST)
        self.specials += act_mem, act_wr, act_rd

        total_act_chunks = tm * k_steps
        act_chunk_idx    = Signal(max(1, bits_for(total_act_chunks - 1)))
        gemm_act_rd_adr  = Signal(act_addr_bits)
        act_rd_adr       = Signal(mem_addr_bits)
        act_rd_mem_adr   = Signal(mem_addr_bits + slot_bits, name="act_rd_mem_adr")
        act_rd_re        = Signal()
        act_sub_sel      = Signal(max(1, bits_for(max(1, act_chunks_pword - 1))))
        act_sub_sel_d1   = Signal(max(1, bits_for(max(1, act_chunks_pword - 1))), reset_less=True)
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
            act_rd_adr.eq(Mux(self.pw_active, self.pw_rd_adr, gemm_act_rd_adr) if has_pointwise else gemm_act_rd_adr),
            act_rd_re.eq(Mux(self.pw_active, self.pw_rd_en, Constant(1, 1)) if has_pointwise else Constant(1, 1)),
            act_rd_mem_adr.eq(Cat(act_rd_adr, self.cp_buf)),
            act_rd.adr.eq(act_rd_mem_adr),
            act_rd.re.eq(act_rd_re),
            act_rd_word.eq(act_rd.dat_r),
            Case(act_sub_sel_d1, act_slice_cases),
        ]
        self.sync += [
            act_sub_sel_d1.eq(act_sub_sel),
            self.act_slice_r.eq(self.act_slice_c),
            self.act_hi_r.eq(self.act_hi_c),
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
            self.comb += Case(act_sub_sel_d1, act_hi_cases)
        else:
            self.comb += self.act_hi_c.eq(0)

        # Single unified write data path (`eff_ld_buf` gates `we` only; avoids duplicated 128b muxes).
        msb_flip_mask = Constant(int.from_bytes(b"\x80" * dma_bytes, "little"), dw)
        eff_wr_u8     = Signal()
        raw_act_dat   = Signal(dw)
        bmm_act_dat   = Signal(dw)
        eff_act_adr    = Signal(mem_addr_bits)
        eff_act_dat    = Signal(dw)
        eff_act_we     = Signal()
        eff_ld_buf     = Signal(slot_bits)
        act_wr_mem_adr = Signal(mem_addr_bits + slot_bits, name="act_wr_mem_adr")

        self.comb += [
            eff_wr_u8.eq(Mux(self.pw_active & self.pw_wr_buf, self.w_is_u8, self.in_is_u8) if has_pointwise else self.in_is_u8),
            raw_act_dat.eq(Mux(eff_wr_u8, self.main_rd_data ^ msb_flip_mask, self.main_rd_data)),
        ]

        if has_transformer:
            tk_col_bits        = max(1, bits_for(tk - 1))
            bmm_mask_k         = Signal()
            bmm_zpa_s8_b       = Signal(8)
            bmm_zpa_s8_r       = Signal(8, reset_less=True)
            bmm_mask_all_kt_r  = Signal(reset_less=True)
            bmm_mask_part_kt_r = Signal(reset_less=True)
            bmm_rem_kt_lo_r    = Signal(tk_col_bits, reset_less=True)
            act_col_base       = Signal(max(1, bits_for(tk)))

            self.comb += [
                bmm_mask_k.eq(~self.pw_active & self.is_bmm_op & (self.spatial_cfg != 0)),
                bmm_zpa_s8_b.eq(Mux(self.in_is_u8, self.pad_zp_byte ^ 0x80, self.pad_zp_byte)),
            ]
            self.sync += [
                bmm_zpa_s8_r.eq(bmm_zpa_s8_b),
                bmm_mask_all_kt_r.eq(bmm_mask_k & (self.spatial_cfg <= self.ld_act_off)),
                bmm_mask_part_kt_r.eq(
                    bmm_mask_k &
                    (self.spatial_cfg > self.ld_act_off) &
                    (self.spatial_cfg < (self.ld_act_off + tk))
                ),
                bmm_rem_kt_lo_r.eq((self.spatial_cfg - self.ld_act_off)[:tk_col_bits]),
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

            bmm_bytes = []
            for j in range(dma_bytes):
                mask_j = Signal(name=f"bmm_mask_j{j}")
                b_j    = Signal(8, name=f"bmm_act_b{j}")
                col_j  = Signal(tk_col_bits, name=f"bmm_col_j{j}")
                self.comb += [
                    col_j.eq((act_col_base + j)[:tk_col_bits]),
                    mask_j.eq(bmm_mask_all_kt_r | (bmm_mask_part_kt_r & (col_j >= bmm_rem_kt_lo_r))),
                    b_j.eq(Mux(mask_j, bmm_zpa_s8_r, raw_act_dat[8 * j : 8 * (j + 1)])),
                ]
                bmm_bytes.append(b_j)
            self.comb += bmm_act_dat.eq(Cat(*bmm_bytes))
        else:
            self.comb += bmm_act_dat.eq(raw_act_dat)

        main_wr_adr = Signal(act_addr_bits)
        main_wr_dat = Signal(dw)
        main_wr_we  = Signal()
        if has_spatial2d:
            self.comb += [
                main_wr_adr.eq(Mux(self.is_gemm_im2col, self.sp_wr_adr, self.act_wr_cnt)),
                main_wr_dat.eq(Mux(self.is_gemm_im2col, self.sp_wr_dat, bmm_act_dat)),
                main_wr_we.eq(self.act_wr_en | self.sp_wr_en),
            ]
        else:
            self.comb += [
                main_wr_adr.eq(self.act_wr_cnt),
                main_wr_dat.eq(bmm_act_dat),
                main_wr_we.eq(self.act_wr_en),
            ]

        if has_pointwise:
            self.comb += [
                eff_act_adr.eq(Mux(self.pw_active, self.pw_wr_adr, main_wr_adr)),
                eff_act_dat.eq(Mux(self.pw_active, raw_act_dat, main_wr_dat)),
                eff_act_we.eq(Mux(self.pw_active, self.pw_wr_en, main_wr_we)),
                eff_ld_buf.eq(Mux(self.pw_active, self.pw_wr_buf, self.ld_buf)),
            ]
        else:
            self.comb += [
                eff_act_adr.eq(main_wr_adr),
                eff_act_dat.eq(main_wr_dat),
                eff_act_we.eq(main_wr_we),
                eff_ld_buf.eq(self.ld_buf),
            ]

        self.comb += [
            act_wr_mem_adr.eq(Cat(eff_act_adr, eff_ld_buf)),
            act_wr.adr.eq(act_wr_mem_adr),
            act_wr.dat_w.eq(eff_act_dat),
            act_wr.we.eq(eff_act_we),
        ]


# 4. Multi-Slot / Ping-Pong Weight Sub-Tile & Low-Bit Group Header Buffer --------------------------

class WeightPingPongBuffer(LiteXModule):
    """Multi-slot (`num_slots >= 2`, default `2`) `[TN, TK]` synchronous BRAM weight tile & W4A8 headers.

    Merges all `num_slots` slots into the upper address bits of a single synchronous
    `Memory(dw, num_slots * slot_depth)` per beat bank (`async_read=False, mode=READ_FIRST`),
    inferring dedicated Block RAM (`RAMB36` / `M20K`) while eliminating bank read muxes and
    preserving exact 2-slot behavior when `num_slots == 2`.
    """
    def __init__(
        self,
        cfg:             HardwareConfig,
        has_transformer: bool,
        has_lowbit:      bool,
        double_k_4b:     bool,
        lowbit_geom_ok:  bool,
        num_slots:       int = 2,
    ):
        num_slots   = validate_num_slots(num_slots)
        slot_bits   = max(1, bits_for(num_slots - 1))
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
        w_half_bits      = max(3, w_bank_addr_bits)
        w_half_depth     = 1 << w_half_bits
        w_mem_depth      = num_slots * w_half_depth
        w_bank_sel_bits  = max(1, bits_for(max(1, beats_per_wstep - 1)))
        grp_hdr_bytes    = align_up(LOWBIT_GROUP_ENTRY_BYTES * tn, dma_bytes)
        grp_hdr_beats    = grp_hdr_bytes // dma_bytes

        self.num_slots        = num_slots
        self.slot_bits        = slot_bits
        self.w_total_words    = w_total_words
        self.beats_per_wstep  = beats_per_wstep
        self.w_bank_addr_bits = w_bank_addr_bits
        self.w_bank_sel_bits  = w_bank_sel_bits
        self.grp_hdr_bytes    = grp_hdr_bytes
        self.grp_hdr_beats    = grp_hdr_beats

        # Loader write inputs.
        self.ld_buf       = Signal(slot_bits)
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

        # Compute read inputs (`Cycle T`), synchronous `w_step_vec` (`T+1`), BRAM-output FF `w_step_r` (`T+2`), & `pe_s0_*` (`T+3`).
        self.cp_buf      = Signal(slot_bits)
        self.comp_ks     = Signal(ks_bits)
        self.comp_ng     = Signal(ng_bits)
        self.w_is_4b     = Signal()
        self.w_step_vec  = Signal(w_step_bits)
        self.w_step_r    = Signal(w_step_bits, reset_less=True)
        self.mem_gwzp    = [Signal((6, True), name=f"mem_gwzp_l{l}")                 for l in range(ln)]
        self.pe_s0_gmult = [Signal(10,        name=f"s0_gmult_l{l}", reset_less=True) for l in range(ln)]
        self.pe_s0_gwzp  = [Signal((6, True), name=f"s0_gwzp_l{l}",  reset_less=True) for l in range(ln)]

        # # #

        w_wr_ports = []
        w_rd_ports = []
        for b in range(beats_per_wstep):
            w_mem = apply_small_sync_ram_style(
                Memory(dw, max(16, w_mem_depth), name=f"w_tile_bank{b}"),
                cfg.small_ram_style,
            )
            w_wr  = w_mem.get_port(write_capable=True, mode=READ_FIRST)
            w_rd  = w_mem.get_port(async_read=False, has_re=True, mode=READ_FIRST)
            self.specials += w_mem, w_wr, w_rd
            w_wr_ports.append(w_wr)
            w_rd_ports.append(w_rd)

        w_step_idx  = Signal(wstep_bits)
        eff_comp_ks = Signal(ks_bits)
        if has_lowbit and double_k_4b:
            self.comb += eff_comp_ks.eq(Mux(self.w_is_4b, self.comp_ks >> 1, self.comp_ks))
        else:
            self.comb += eff_comp_ks.eq(self.comp_ks)
        self.comb += w_step_idx.eq(eff_comp_ks * n_groups + self.comp_ng)

        rd_half_adr = Signal(w_half_bits)
        rd_mem_adr  = Signal(w_half_bits + slot_bits)
        self.comb += rd_mem_adr.eq(Cat(rd_half_adr, self.cp_buf))

        if w_step_bits >= dw:
            self.comb += rd_half_adr.eq(w_step_idx)
            for b in range(beats_per_wstep):
                self.comb += [
                    w_rd_ports[b].adr.eq(rd_mem_adr),
                    w_rd_ports[b].re.eq(1),
                ]
            self.comb += self.w_step_vec.eq(Cat(*[w_rd_ports[b].dat_r for b in range(beats_per_wstep)]))
        else:
            w_rd_adr     = Signal(w_bank_addr_bits)
            w_sub_sel    = Signal(max(1, bits_for(wsteps_per_beat - 1)))
            w_sub_sel_d1 = Signal(max(1, bits_for(wsteps_per_beat - 1)), reset_less=True)
            w_idx_cases  = {
                ws: [
                    w_rd_adr.eq(ws // wsteps_per_beat),
                    w_sub_sel.eq(ws % wsteps_per_beat),
                ]
                for ws in range(num_wsteps)
            }
            w_idx_cases["default"] = [w_rd_adr.eq(0), w_sub_sel.eq(0)]
            self.comb += [
                Case(w_step_idx, w_idx_cases),
                rd_half_adr.eq(w_rd_adr),
                w_rd_ports[0].adr.eq(rd_mem_adr),
                w_rd_ports[0].re.eq(1),
            ]
            self.sync += w_sub_sel_d1.eq(w_sub_sel)

            w_word_0 = w_rd_ports[0].dat_r
            w_sub_cases = {
                sub: self.w_step_vec.eq(w_word_0[sub * w_step_bits : (sub + 1) * w_step_bits])
                for sub in range(wsteps_per_beat)
            }
            w_sub_cases["default"] = self.w_step_vec.eq(0)
            self.comb += Case(w_sub_sel_d1, w_sub_cases)

        self.sync += self.w_step_r.eq(self.w_step_vec)

        msb_flip_mask = Constant(int.from_bytes(b"\x80" * dma_bytes, "little"), dw)
        w_wr_data     = Signal(dw)
        eff_w_idx     = Signal(w_bank_addr_bits)
        eff_w_bank    = Signal(w_bank_sel_bits)
        eff_w_dat     = Signal(dw)
        eff_w_we      = Signal()
        wr_half_adr   = Signal(w_half_bits)
        wr_mem_adr    = Signal(w_half_bits + slot_bits)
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

        w_buf_ld_r = Signal(slot_bits, reset_less=True)
        self.sync += w_buf_ld_r.eq(self.ld_buf)
        self.comb += [
            wr_half_adr.eq(eff_w_idx),
            wr_mem_adr.eq(Cat(wr_half_adr, w_buf_ld_r)),
        ]
        for b in range(beats_per_wstep):
            self.comb += [
                w_wr_ports[b].adr.eq(wr_mem_adr),
                w_wr_ports[b].dat_w.eq(eff_w_dat),
                w_wr_ports[b].we.eq(eff_w_we & (eff_w_bank == b)),
            ]

        if has_lowbit and lowbit_geom_ok:
            u16_per_beat = dw // 16
            cur_grp_mult = [Signal(10, name=f"cur_gmult_c{c}", reset_less=True) for c in range(tn)]
            cur_grp_wzp  = [Signal((6, True), name=f"cur_gwzp_c{c}", reset_less=True) for c in range(tn)]
            buf_grp_mult = [
                [Signal(10, name=f"buf{b}_gmult_c{c}", reset_less=True) for c in range(tn)]
                for b in range(num_slots)
            ]
            buf_grp_wzp = [
                [Signal((6, True), name=f"buf{b}_gwzp_c{c}", reset_less=True) for c in range(tn)]
                for b in range(num_slots)
            ]

            grp_mult_c   = [Signal(10,        name=f"gmult_c_l{l}") for l in range(ln)]
            grp_wzp_c    = [Signal((6, True), name=f"gwzp_c_l{l}")  for l in range(ln)]
            s_mem_gmult  = [Signal(10,        name=f"smem_gmult_l{l}",  reset_less=True) for l in range(ln)]
            s_mem_gwzp   = [Signal((6, True), name=f"smem_gwzp_l{l}",   reset_less=True) for l in range(ln)]
            s_mem1_gmult = [Signal(10,        name=f"smem1_gmult_l{l}", reset_less=True) for l in range(ln)]
            s_mem1_gwzp  = [Signal((6, True), name=f"smem1_gwzp_l{l}",  reset_less=True) for l in range(ln)]

            if num_slots == 2:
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
            else:
                sel_gmult = [Signal(10,        name=f"sel_gmult_c{c}") for c in range(tn)]
                sel_gwzp  = [Signal((6, True), name=f"sel_gwzp_c{c}")  for c in range(tn)]
                slot_grp_cases = {
                    s: [
                        *[sel_gmult[c].eq(buf_grp_mult[s][c]) for c in range(tn)],
                        *[sel_gwzp[c].eq(buf_grp_wzp[s][c])   for c in range(tn)],
                    ]
                    for s in range(num_slots)
                }
                slot_grp_cases["default"] = [
                    *[sel_gmult[c].eq(0) for c in range(tn)],
                    *[sel_gwzp[c].eq(0)  for c in range(tn)],
                ]
                self.comb += Case(self.cp_buf, slot_grp_cases)

                ng_grp_cases = {}
                for ng_i in range(n_groups):
                    stmts = []
                    for l in range(ln):
                        ch = ng_i * ln + l
                        stmts += [
                            grp_mult_c[l].eq(sel_gmult[ch]),
                            grp_wzp_c[l].eq(sel_gwzp[ch]),
                        ]
                    ng_grp_cases[ng_i] = stmts
                ng_grp_cases["default"] = [
                    *[grp_mult_c[l].eq(0) for l in range(ln)],
                    *[grp_wzp_c[l].eq(0) for l in range(ln)],
                ]
                self.comb += Case(self.comp_ng, ng_grp_cases)

            # Delay `(grp_mult, grp_wzp)` 3 cycles (`Cycle T -> T+1 -> T+2 -> T+3`) to align with
            # `w_tile_bank` synchronous Block RAM read (`T -> T+1`), `w_step_r` (`T+1 -> T+2`), & `pe_s0` (`T+2 -> T+3`).
            self.comb += [self.mem_gwzp[l].eq(s_mem1_gwzp[l]) for l in range(ln)]
            self.sync += [
                *[s_mem_gmult[l].eq(grp_mult_c[l])        for l in range(ln)],
                *[s_mem_gwzp[l].eq(grp_wzp_c[l])          for l in range(ln)],
                *[s_mem1_gmult[l].eq(s_mem_gmult[l])      for l in range(ln)],
                *[s_mem1_gwzp[l].eq(s_mem_gwzp[l])        for l in range(ln)],
                *[self.pe_s0_gmult[l].eq(s_mem1_gmult[l]) for l in range(ln)],
                *[self.pe_s0_gwzp[l].eq(s_mem1_gwzp[l])   for l in range(ln)],
            ]

            grp_hdr_beat_cases = {}
            for b_i in range(grp_hdr_beats):
                cur_stmts  = []
                slot_stmts = {s: [] for s in range(num_slots)}
                for j in range(u16_per_beat):
                    ch = b_i * u16_per_beat + j
                    if ch >= tn:
                        continue
                    w16  = self.main_rd_data[16 * j : 16 * (j + 1)]
                    gm10 = w16[0:10]
                    gz6  = w16[10:16]
                    cur_stmts += [
                        cur_grp_mult[ch].eq(gm10),
                        cur_grp_wzp[ch].eq(gz6),
                    ]
                    for s in range(num_slots):
                        slot_stmts[s] += [
                            buf_grp_mult[s][ch].eq(gm10),
                            buf_grp_wzp[s][ch].eq(gz6),
                        ]
                if num_slots == 2:
                    grp_hdr_beat_cases[b_i] = [
                        *cur_stmts,
                        If(self.ld_buf, *slot_stmts[1]).Else(*slot_stmts[0]),
                    ]
                else:
                    grp_hdr_beat_cases[b_i] = [
                        *cur_stmts,
                        Case(self.ld_buf, slot_stmts),
                    ]

            copy_grp_to_buf = {
                s: [
                    *[buf_grp_mult[s][c].eq(cur_grp_mult[c]) for c in range(tn)],
                    *[buf_grp_wzp[s][c].eq(cur_grp_wzp[c])   for c in range(tn)],
                ]
                for s in range(num_slots)
            }
            self.sync += [
                If(self.grp_hdr_we,
                    Case(self.grp_beat_cnt, grp_hdr_beat_cases),
                ).Elif(self.grp_copy_en,
                    If(self.ld_buf, *copy_grp_to_buf[1]).Else(*copy_grp_to_buf[0])
                    if num_slots == 2 else
                    Case(self.ld_buf, copy_grp_to_buf),
                ),
            ]
        else:
            for l in range(ln):
                self.comb += [
                    self.mem_gwzp[l].eq(0),
                    self.pe_s0_gmult[l].eq(0),
                    self.pe_s0_gwzp[l].eq(0),
                ]


# Canonical multi-slot aliases (`RW-2.1`) preserving legacy `*PingPongBuffer` names.
ActivationMultiSlotBuffer = ActivationPingPongBuffer
WeightMultiSlotBuffer     = WeightPingPongBuffer


# 5. Shared Output DMA Word Packer -----------------------------------------------------------------

class OutputWordPacker(LiteXModule):
    """Packs `drain_lanes` elements (`8-bit` or optional `32-bit` direct-out) into `dma_bus_width` beats.

    Shared across `DRAIN_OUT` (`GEMM`/`BMM_DYN`/`SPATIAL2D`), `PW_DRAIN` (`ELEMWISE_ADD/MUL`), and
    `LUT_STREAM_RUN` (`LUT_ACT`), avoiding duplicated output holding registers.

    When `enable_i32=True` and `mode_i32=1`, packs `drain_lanes` x 32-bit little-endian words
    (`4 * drain_lanes` bytes per push) across any power-of-two `(dma_bytes, drain_lanes)` geometry:
      - `4 * drain_lanes == dma_bytes` (e.g. `256-bit` bus, `drain_lanes=8`): 1 beat per push.
      - `4 * drain_lanes > dma_bytes` (e.g. `128-bit` bus, `drain_lanes=8` -> 2 beats/push): emits
        beat 0 immediately and shifts remaining beats out of registered holding slots while
        deasserting `push_ready` (0 BRAM, 0 DSP, zero combinational `ready <- valid` loops).
      - `4 * drain_lanes < dma_bytes` (e.g. `256-bit` bus, `drain_lanes=4` -> 2 pushes/beat):
        accumulates `dma_bytes // (4 * drain_lanes)` pushes before emitting 1 beat.
    """
    def __init__(self, dma_bus_width: int, drain_lanes: int, enable_i32: bool = False):
        dma_bytes      = dma_bus_width // 8
        chunks_per_dma = dma_bytes // drain_lanes
        i32_bytes      = 4 * drain_lanes

        if enable_i32 and not ((i32_bytes % dma_bytes) == 0 or (dma_bytes % i32_bytes) == 0):
            raise ValueError(
                f"OutputWordPacker i32 mode requires 4*drain_lanes ({i32_bytes}) and "
                f"dma_bytes ({dma_bytes}) to be integer multiples."
            )

        i32_multi_beat     = enable_i32 and (i32_bytes > dma_bytes)
        beats_per_push     = (i32_bytes // dma_bytes) if i32_multi_beat else 1
        i32_chunks_per_dma = (dma_bytes // i32_bytes) if (enable_i32 and not i32_multi_beat) else 1

        self.clear      = Signal()
        self.wr_ready   = Signal()
        self.push_en    = Signal()
        self.push_last  = Signal()
        self.in_bytes   = [Signal(8,  name=f"pack_in_b{d}") for d in range(drain_lanes)]
        self.mode_i32   = Signal()
        self.in_words   = [Signal(32, name=f"pack_in_w{d}") for d in range(drain_lanes)]

        self.wr_valid   = Signal()
        self.wr_last    = Signal()
        self.wr_data    = Signal(dma_bus_width)
        self.chunk_last = Signal()
        self.push_ready = Signal()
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

        if i32_multi_beat:
            i32_rem_beats = Signal(max(1, bits_for(beats_per_push - 1)))
            i32_pend_last = Signal()
            i32_pend      = [
                Signal(dma_bus_width, name=f"i32_pend_b{k}", reset_less=True)
                for k in range(beats_per_push - 1)
            ]
            self.comb += self.push_ready.eq((i32_rem_beats == 0) & (~self.wr_valid | self.wr_ready))
        else:
            self.comb += self.push_ready.eq(~self.wr_valid | self.wr_ready)

        i32_chunk_last = Signal()
        if enable_i32 and not i32_multi_beat and i32_chunks_per_dma > 1:
            self.comb += i32_chunk_last.eq(pack_idx == (i32_chunks_per_dma - 1))
        else:
            self.comb += i32_chunk_last.eq(1)

        self.comb += [
            self.wr_data.eq(Cat(*wr_word_bytes)),
            self.chunk_last.eq(
                Mux(self.mode_i32, i32_chunk_last, pack_idx == (chunks_per_dma - 1))
                if enable_i32 else
                (pack_idx == (chunks_per_dma - 1))
            ),
            self.last_done.eq(self.wr_valid & self.wr_ready & self.wr_last),
        ]

        push_8b_stmts = [
            Case(pack_idx, pack_chunk_cases),
            If(pack_idx == (chunks_per_dma - 1),
                pack_idx.eq(0),
                self.wr_valid.eq(1),
                self.wr_last.eq(self.push_last),
            ).Else(
                pack_idx.eq(pack_idx + 1),
            ),
        ]

        if enable_i32:
            in_i32_flat = Cat(*self.in_words)
            if i32_multi_beat:
                push_i32_stmts = [
                    *[
                        wr_word_bytes[b].eq(in_i32_flat[8 * b : 8 * (b + 1)])
                        for b in range(dma_bytes)
                    ],
                    *[
                        i32_pend[k].eq(in_i32_flat[(k + 1) * dma_bus_width : (k + 2) * dma_bus_width])
                        for k in range(beats_per_push - 1)
                    ],
                    pack_idx.eq(0),
                    self.wr_valid.eq(1),
                    self.wr_last.eq(0),
                    i32_rem_beats.eq(beats_per_push - 1),
                    i32_pend_last.eq(self.push_last),
                ]
            elif i32_chunks_per_dma == 1:
                push_i32_stmts = [
                    *[
                        wr_word_bytes[b].eq(in_i32_flat[8 * b : 8 * (b + 1)])
                        for b in range(dma_bytes)
                    ],
                    pack_idx.eq(0),
                    self.wr_valid.eq(1),
                    self.wr_last.eq(self.push_last),
                ]
            else:
                pack_i32_cases = {
                    c: [
                        wr_word_bytes[c * i32_bytes + b].eq(in_i32_flat[8 * b : 8 * (b + 1)])
                        for b in range(i32_bytes)
                    ]
                    for c in range(i32_chunks_per_dma)
                }
                push_i32_stmts = [
                    Case(pack_idx, pack_i32_cases),
                    If(i32_chunk_last,
                        pack_idx.eq(0),
                        self.wr_valid.eq(1),
                        self.wr_last.eq(self.push_last),
                    ).Else(
                        pack_idx.eq(pack_idx + 1),
                    ),
                ]
            push_body = [
                If(self.mode_i32,
                    *push_i32_stmts,
                ).Else(
                    *push_8b_stmts,
                )
            ]
        else:
            push_body = push_8b_stmts

        self.sync += [
            If(self.clear,
                self.wr_valid.eq(0),
                self.wr_last.eq(0),
                pack_idx.eq(0),
                *([i32_rem_beats.eq(0), i32_pend_last.eq(0)] if i32_multi_beat else []),
            ).Else(
                If(self.wr_valid & self.wr_ready,
                    self.wr_valid.eq(0),
                    *(
                        [
                            If(i32_rem_beats != 0,
                                *[
                                    wr_word_bytes[b].eq(i32_pend[0][8 * b : 8 * (b + 1)])
                                    for b in range(dma_bytes)
                                ],
                                *[
                                    i32_pend[k].eq(i32_pend[k + 1])
                                    for k in range(beats_per_push - 2)
                                ],
                                self.wr_valid.eq(1),
                                self.wr_last.eq(Mux(i32_rem_beats == 1, i32_pend_last, 0)),
                                i32_rem_beats.eq(i32_rem_beats - 1),
                            )
                        ]
                        if i32_multi_beat else []
                    ),
                ),
                If(self.push_en,
                    *push_body,
                ),
            ),
        ]
