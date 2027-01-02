#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Bus-independent Output-Stationary GEMM/Conv & Modular Sub-Engine Tile Engine (Unit U4)."""

import math

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream
from litex.soc.interconnect.csr import *

from litenpu.common import (
    AddrSpaceID,
    DMAOpSubMode,
    DType,
    DescOpcode,
    HWFeature,
    HWOpMode,
    HardwareConfig,
    is_w4_double_k,
)
from litenpu.core.csr_defs import (
    attach_cmdq_engine_ports,
    attach_engine_csrs,
    build_w1c_irq_logic,
    drive_readonly_cap_csrs,
    pack_engine_flags_expr,
    pack_engine_quant_expr,
)
from litenpu.core.pe import SIMDPEArray
from litenpu.core.accum import TileAccumulator
from litenpu.core.epilogue import RequantEpilogue
from litenpu.core.buffers import (
    ActivationPingPongBuffer,
    EpilogueParamBuffer,
    LutTableBuffer,
    OutputWordPacker,
    TileSlotTracker,
    WeightPingPongBuffer,
    legacy_2slot_toggle_expr,
    next_slot_expr,
    validate_num_slots,
)
from litenpu.core.zp_comp import ZeroPointCompensator
from litenpu.core.subengine import (
    DMA_CMD_LAYOUT,
    DMAStreamMux,
    act_issue_dma_cmd,
    drive_dma_cmd_1d,
    drive_dma_cmd_2d,
    make_dma_cmd_layout,
    mux_dma_cmd_2to1,
    mux_dma_cmd_3to1,
    mux_dma_wr_data_2to1,
)
from litenpu.core.pointwise import PointwiseEngine
from litenpu.core.dma_ops import DMA2DOpEngine
from litenpu.core.spatial2d import Spatial2DUnit
from litenpu.core.transpose import TileTransposeUnit
from litenpu.core.norm_reduce import NormReduceEngine
from litenpu.core.unpack import WeightUnpacker
from litenpu.core.cmd_ring import CommandRing


# Tile Engine --------------------------------------------------------------------------------------

def _is_pow2_int(value: int) -> bool:
    return isinstance(value, int) and value > 0 and (value & (value - 1)) == 0


def epilogue_pair_sz_ok(tile_n: int, dma_bus_width: int, drain_lanes: int) -> bool:
    """Return the `EpilogueParamBuffer` `pair_sz_ok` condition without instantiating buffers.

    Mirrors `core/buffers.py::EpilogueParamBuffer`: paired `(2*p, 2*p+1)` lane `{wzp, shift}`
    banks require even `drain_lanes`; on the fast unpack path, all `fld == 2` channels sharing a
    pair bank within one DMA beat must also share the same row (`ch // drain_lanes`).
    """
    dma_bytes       = dma_bus_width // 8
    u32_per_beat    = dma_bus_width // 32
    epi_bytes       = ((12 * tile_n + dma_bytes - 1) // dma_bytes) * dma_bytes
    epi_total_beats = epi_bytes // dma_bytes
    epi_fast_unpack = u32_per_beat <= (3 * drain_lanes)
    ok = (drain_lanes % 2) == 0
    if ok and epi_fast_unpack:
        for b_idx in range(epi_total_beats):
            pair_rows = {}
            for j in range(u32_per_beat):
                w_idx = b_idx * u32_per_beat + j
                ch    = w_idx // 3
                fld   = w_idx % 3
                if ch >= tile_n or fld != 2:
                    continue
                pair_idx = (ch % drain_lanes) // 2
                row      = ch // drain_lanes
                if pair_idx in pair_rows and pair_rows[pair_idx] != row:
                    ok = False
                    break
            if not ok:
                break
    return ok


def _check_drain_override_type_and_geometry(lanes_n: int, tile_n: int, drain_lanes_override):
    """Validate type/power-of-two/lane-dependent rules shared by precheck and full validation."""
    if isinstance(drain_lanes_override, bool) or not isinstance(drain_lanes_override, int):
        raise TypeError(
            "drain_lanes_override must be a Python int or None, "
            f"got {type(drain_lanes_override).__name__}: {drain_lanes_override!r}"
        )
    dl = int(drain_lanes_override)
    ln = int(lanes_n)
    tn = int(tile_n)
    if dl < 1 or not _is_pow2_int(dl):
        raise ValueError(
            f"drain_lanes_override={dl} must be a positive power of two "
            f"(lanes_n={ln}, tile_n={tn})."
        )
    if dl > ln or dl > tn:
        raise ValueError(
            f"drain_lanes_override={dl} exceeds min(lanes_n, tile_n): "
            f"lanes_n={ln}, tile_n={tn}."
        )
    if ln % dl != 0:
        raise ValueError(
            f"drain_lanes_override={dl} must divide lanes_n={ln} "
            f"(sub_vecs={ln}/{dl} non-integer)."
        )
    sub_vecs = ln // dl
    if not _is_pow2_int(sub_vecs):
        raise ValueError(
            f"drain_lanes_override={dl} yields non-power-of-two sub_vecs={sub_vecs} "
            f"(lanes_n={ln}, tile_n={tn}); sub_vecs must be a power of two."
        )
    if tn % dl != 0:
        raise ValueError(
            f"drain_lanes_override={dl} must divide tile_n={tn}."
        )
    if (dl % 2) != 0:
        raise ValueError(
            f"drain_lanes_override={dl} rejected: EpilogueParamBuffer pair_sz_ok requires even "
            f"drain_lanes (explicit dl=1 is not supported; legacy odd lanes_n/gcd=1 fallback is "
            f"available only with default drain_lanes_override=None; lanes_n={ln}, tile_n={tn})."
        )
    return dl, sub_vecs


def precheck_drain_lanes_override(lanes_n: int, tile_n: int, drain_lanes_override) -> None:
    """Fail-fast override checks independent of the final `dma_bus_width` (for `add_litenpu`)."""
    if drain_lanes_override is None:
        return
    _check_drain_override_type_and_geometry(lanes_n, tile_n, drain_lanes_override)


def validate_drain_lanes_override(
    lanes_n: int,
    tile_n: int,
    dma_bus_width: int,
    drain_lanes_override,
) -> int:
    """Full explicit-override validation; default `None` is handled by `resolve_drain_lanes`."""
    dl, sub_vecs = _check_drain_override_type_and_geometry(
        lanes_n, tile_n, drain_lanes_override
    )
    ln = int(lanes_n)
    tn = int(tile_n)
    dw = int(dma_bus_width)
    if dw <= 0 or (dw % 8) != 0:
        raise ValueError(
            f"drain_lanes_override={dl} requires byte-aligned positive dma_bus_width, got {dw}."
        )
    dma_bytes    = dw // 8
    chunks       = dma_bytes // dl if (dma_bytes % dl) == 0 else -1
    pair_sz_ok   = (
        epilogue_pair_sz_ok(tn, dw, dl)
        if (dl <= dma_bytes and dma_bytes % dl == 0 and tn % dl == 0)
        else False
    )
    diag = (
        f"drain_lanes_override={dl}, lanes_n={ln}, tile_n={tn}, "
        f"dma_bus_width={dw}, dma_bytes={dma_bytes}, sub_vecs={sub_vecs}, "
        f"chunks_per_dma={chunks}, pair_sz_ok={pair_sz_ok}"
    )
    if dl > dma_bytes:
        raise ValueError(f"{diag}: drain_lanes_override must be <= dma_bytes.")
    if dma_bytes % dl != 0:
        raise ValueError(f"{diag}: drain_lanes_override must divide dma_bytes.")
    if not _is_pow2_int(chunks):
        raise ValueError(f"{diag}: chunks_per_dma must be a power of two.")
    if not pair_sz_ok:
        raise ValueError(
            f"{diag}: EpilogueParamBuffer pair_sz_ok failed for explicit drain_lanes_override."
        )
    return dl


def resolve_drain_lanes(cfg: HardwareConfig, drain_lanes_override=None) -> int:
    """Resolve effective drain lanes: default `None` preserves `math.gcd(ln, dma_bytes)`."""
    ln        = int(cfg.lanes_n)
    tn        = int(cfg.tile_n)
    dw        = int(cfg.dma_bus_width)
    dma_bytes = dw // 8
    if drain_lanes_override is None:
        return math.gcd(ln, dma_bytes)
    return validate_drain_lanes_override(ln, tn, dw, drain_lanes_override)


def _retain_spatial2d_net_names(unit):
    """Return `unit` unchanged through an extra call frame.

    `Spatial2DUnit` is no longer wrapped by `ResetInserter`; this identity call preserves the
    historical `spatial2dunit` Migen tracer net-name segment so target timing/Tcl patterns and
    Phase 1/3 evidence object names remain stable.
    """
    return unit


# Write-Data Registered-Ready Skid Buffer ----------------------------------------------------------

class _WrDataSkidBuffer(LiteXModule):
    """2-entry registered-ready clearable skid buffer for a DMA write-data stream.

    - `sink.ready = ~b1_valid` depends only on a registered valid bit (no combinational ready
      chain from the downstream DMA sink).
    - `source.valid/first/last/data` are driven directly from the first-entry registers.
    - `clear` synchronously drops both entries with priority over push/pop; `first/last/data` are
      `reset_less` because they are only observable while their entry is valid.
    - `empty` is combinational (`~b0_valid & ~b1_valid`) and gates `wr_done_safe`.
    """
    def __init__(self, data_width: int):
        self.clear  = Signal()
        self.sink   = sink   = stream.Endpoint([("data", data_width)], name="wr_skid_sink")
        self.source = source = stream.Endpoint([("data", data_width)], name="wr_skid_source")
        self.empty  = Signal()

        b0_valid = Signal()
        b0_first = Signal(reset_less=True)
        b0_last  = Signal(reset_less=True)
        b0_data  = Signal(data_width, reset_less=True)
        b1_valid = Signal()
        b1_first = Signal(reset_less=True)
        b1_last  = Signal(reset_less=True)
        b1_data  = Signal(data_width, reset_less=True)

        push = Signal()
        pop  = Signal()
        self.comb += [
            sink.ready.eq(~b1_valid),
            source.valid.eq(b0_valid),
            source.first.eq(b0_first),
            source.last.eq(b0_last),
            source.data.eq(b0_data),
            push.eq(sink.valid & ~b1_valid),
            pop.eq(b0_valid & source.ready),
            self.empty.eq(~b0_valid & ~b1_valid),
        ]
        self.sync += [
            If(self.clear,
                b0_valid.eq(0),
                b1_valid.eq(0),
            ).Elif(~b0_valid,
                If(push,
                    b0_valid.eq(1),
                    b0_first.eq(sink.first),
                    b0_last.eq(sink.last),
                    b0_data.eq(sink.data),
                ),
            ).Elif(~b1_valid,
                If(push & pop,
                    b0_valid.eq(1),
                    b0_first.eq(sink.first),
                    b0_last.eq(sink.last),
                    b0_data.eq(sink.data),
                ).Elif(push & ~pop,
                    b1_valid.eq(1),
                    b1_first.eq(sink.first),
                    b1_last.eq(sink.last),
                    b1_data.eq(sink.data),
                ).Elif(~push & pop,
                    b0_valid.eq(0),
                ),
            ).Else(
                If(pop,
                    b0_first.eq(b1_first),
                    b0_last.eq(b1_last),
                    b0_data.eq(b1_data),
                    b1_valid.eq(0),
                ),
            ),
        ]


def resolve_prefetch_config(
    num_slots: int = 2,
    prefetch_depth: int | None = None,
    enable_k_prefetch: bool | None = None,
) -> tuple[int, int, bool]:
    """Validate and resolve `(num_slots, prefetch_depth, enable_k_prefetch)` for `TileEngine`.

    - Default `(num_slots=2, prefetch_depth=None, enable_k_prefetch=None)` resolves to
      `(2, 1, False)`, preserving 100% cycle-identical 2-slot legacy behavior.
    - Passing `prefetch_depth=2` (with `enable_k_prefetch=None`) or `enable_k_prefetch=True`
      activates the decoupled cross-K-tile dense-GEMM prefetch path (`RW-2.2a`).
    - Passing `enable_k_prefetch=False` or `prefetch_depth=1` (with `enable_k_prefetch=None`)
      forces the exact legacy 2-slot fallback path for A/B attribution and rollback.
    """
    n_slots = validate_num_slots(num_slots)
    if enable_k_prefetch is not None and not isinstance(enable_k_prefetch, bool):
        raise TypeError(
            "enable_k_prefetch must be a Python bool or None, "
            f"got {type(enable_k_prefetch).__name__}: {enable_k_prefetch!r}"
        )
    if prefetch_depth is not None:
        if isinstance(prefetch_depth, bool) or not isinstance(prefetch_depth, int):
            raise TypeError(
                "prefetch_depth must be a Python int in [1..4] or None, "
                f"got {type(prefetch_depth).__name__}: {prefetch_depth!r}"
            )
        if prefetch_depth < 1 or prefetch_depth > 4:
            raise ValueError(f"prefetch_depth ({prefetch_depth}) must be in [1..4].")

    if enable_k_prefetch is False:
        eff_enable = False
        eff_depth  = 1
    elif enable_k_prefetch is True:
        eff_enable = True
        eff_depth  = 2 if prefetch_depth is None else int(prefetch_depth)
    else:
        if prefetch_depth is None:
            eff_enable = False
            eff_depth  = 1
        else:
            eff_depth  = int(prefetch_depth)
            eff_enable = eff_depth > 1

    if eff_depth > n_slots:
        raise ValueError(
            f"prefetch_depth ({eff_depth}) must be <= num_slots ({n_slots})."
        )
    return n_slots, eff_depth, eff_enable


def _slot_add_expr(slot_sig, delta_sig, num_slots: int):
    """Return circular `(slot_sig + delta_sig) mod num_slots` for `0 <= delta_sig <= num_slots`."""
    slot_bits = slot_sig.nbits
    if (num_slots & (num_slots - 1)) == 0:
        return (slot_sig + delta_sig)[:slot_bits]
    sum_w = max(slot_bits, delta_sig.nbits) + 1
    s_sum = (
        Cat(slot_sig, Constant(0, sum_w - slot_bits)) +
        Cat(delta_sig, Constant(0, sum_w - delta_sig.nbits))
    )
    return Mux(s_sum >= num_slots, (s_sum - num_slots)[:slot_bits], s_sum[:slot_bits])


# Decoupled Cross-K-Tile Dense-GEMM Prefetch Loader (`RW-2.2a` + Phase 2 Multi-K Coalescing) -------

class _DenseGemmKPrefetchLoader(LiteXModule):
    """Decoupled K-tile DMA command-issue (`ld_issue_fsm`) and beat-receive (`ld_recv_fsm`) loader.

    Activated exclusively for dense GEMM (`HWOpMode.GEMM` with `spatial_im2col == 0`) when
    `TileEngine(..., prefetch_depth >= 2 / enable_k_prefetch=True)`:
      - Keeps `P = prefetch_depth` (`1..num_slots`) K-tiles in flight across a small pure-FF
        command/beat tag queue (`2 * P` entries, zero BRAM/LUTRAM, zero async-read RAM).
      - When `coalesce_multi_k=True` (Phase 2 default), coalesces `B_k in [1..P]` consecutive
        K-tiles into a single contiguous 1D weight `rd_cmd` (including exact `GROUP_QUANT` header
        byte counts) and, when activations are physically contiguous (`~tile_blocked_in & eff_m==1`
        or `tile_blocked_in & eff_m==TM & in_row_stride==TK`), into a single contiguous 1D ACT
        `rd_cmd` while pulsing `slot_ready_en` per individual K-tile as soon as its weights arrive.
      - Drives `rd_cmd.valid` and `rd_data_ready` purely from registered state (zero combinational
        `VALID <-> READY` loops).
      - Stops issuing immediately on `dma_err` or tag/state mismatch (`tag_err`).
    """
    def __init__(
        self,
        cfg:              HardwareConfig,
        num_slots:        int,
        prefetch_depth:   int,
        has_lowbit:       bool,
        double_k_4b:      bool,
        lowbit_geom_ok:   bool,
        act_addr_bits:    int,
        act_total_words:  int,
        w_total_words:    int,
        beats_per_wstep:  int,
        w_bank_addr_bits: int,
        w_bank_sel_bits:  int,
        grp_hdr_bytes:    int,
        grp_hdr_beats:    int,
        coalesce_multi_k: bool = True,
    ):
        tm        = cfg.tile_m
        tn        = cfg.tile_n
        tk        = cfg.tile_k
        addr_bits = cfg.phys_addr_width
        slot_bits = max(1, bits_for(num_slots - 1))
        effm_bits = max(1, bits_for(tm))
        tag_depth = 2 * prefetch_depth
        ptr_bits  = max(1, bits_for(tag_depth - 1))
        cnt_bits  = max(1, bits_for(tag_depth))
        kt_bits   = max(1, bits_for(prefetch_depth))
        used_bits = max(1, bits_for(num_slots))
        bk_bits   = max(1, bits_for(prefetch_depth))

        cmd_layout = make_dma_cmd_layout(addr_bits)

        self.coalesce_multi_k = bool(coalesce_multi_k)

        # Control & latched dense-GEMM tile parameters.
        self.reset_i         = Signal()
        self.abort           = Signal()
        self.start           = Signal()
        self.dma_err         = Signal()
        self.eff_m           = Signal(effm_bits)
        self.act_words_eff   = Signal(max(1, bits_for(act_total_words)))
        self.k_len           = Signal(32)
        self.in_base         = Signal(addr_bits)
        self.weight_base     = Signal(addr_bits)
        self.in_onchip       = Signal()
        self.weight_onchip   = Signal()
        self.in_row_stride   = Signal(32)
        self.act_step        = Signal(32)
        self.tile_blocked_in = Signal()
        self.w_is_4b         = Signal()
        self.grp_quant       = Signal()
        self.grp_shift       = Signal(4)

        # Slot tracker interface.
        self.iss_slot_busy   = Signal()
        self.slot_free_i     = Signal()
        self.iss_slot_o      = Signal(slot_bits)
        self.slot_alloc_en   = Signal()
        self.slot_ready_en   = Signal()
        self.act_recv_slot_o = Signal(slot_bits)
        self.w_recv_slot_o   = Signal(slot_bits)
        self.recv_slot_o     = Signal(slot_bits)

        # DMA read command / data stream interface.
        self.rd_cmd        = stream.Endpoint(cmd_layout, name="pf_rd_cmd")
        self.rd_data_valid = Signal()
        self.rd_data_ready = Signal()

        # Tile buffer write interface (`ActivationPingPongBuffer` & `WeightPingPongBuffer`).
        self.act_wr_cnt    = Signal(act_addr_bits)
        self.act_wr_en     = Signal()
        self.w_wr_idx      = Signal(w_bank_addr_bits)
        self.w_wr_bank     = Signal(w_bank_sel_bits)
        self.w_wr_en       = Signal()
        self.grp_beat_cnt  = Signal(max(1, bits_for(max(1, grp_hdr_beats - 1))))
        self.grp_hdr_we    = Signal()
        self.grp_copy_en   = Signal()

        # Status & telemetry.
        self.running       = Signal()
        self.idle          = Signal()
        self.done_pulse    = Signal()
        self.cfg_err_pulse = Signal()
        self.tag_err       = Signal()
        self.rd_wait       = Signal()
        self.inflight_kt   = Signal(kt_bits)
        self.tag_cnt       = Signal(cnt_bits)

        # # #

        use_lowbit   = bool(has_lowbit and lowbit_geom_ok)
        use_coalesce = bool(coalesce_multi_k and prefetch_depth >= 2)

        # Pure flip-flop command tag FIFO (`tag_depth = 2 * prefetch_depth <= 8` entries).
        # Tracks `(kind: 0=ACT / 1=W, start_slot, batch_cnt)` for every accepted `rd_cmd`.
        tag_wr_ptr    = Signal(ptr_bits)
        tag_rd_ptr    = Signal(ptr_bits)
        tag_kind_regs = [Signal(name=f"pf_tag_kind_{i}", reset_less=True) for i in range(tag_depth)]
        tag_slot_regs = [Signal(slot_bits, name=f"pf_tag_slot_{i}", reset_less=True) for i in range(tag_depth)]
        tag_cnt_regs  = [Signal(bk_bits, name=f"pf_tag_cnt_{i}", reset_less=True) for i in range(tag_depth)]

        tag_push      = Signal()
        tag_push_kind = Signal()
        tag_push_slot = Signal(slot_bits)
        tag_push_cnt  = Signal(bk_bits)
        tag_pop       = Signal()
        tag_q_valid   = Signal()
        tag_q_full    = Signal()
        tag_head_kind = Signal()
        tag_head_slot = Signal(slot_bits)
        tag_head_cnt  = Signal(bk_bits)

        iss_slot        = Signal(slot_bits)
        iss_k_rem       = Signal(32)
        iss_act_dma_off = Signal(32)
        iss_w_off       = Signal(32)
        act_recv_slot   = Signal(slot_bits)
        w_recv_slot     = Signal(slot_bits)
        recv_k_rem      = Signal(32)

        act_cmd_fire    = Signal()
        alloc_delta     = Signal(bk_bits)
        used_slots      = Signal(used_bits)
        w_recv_done     = Signal()
        err_trap        = Signal()
        tag_mismatch    = Signal()

        self.comb += [
            self.iss_slot_o.eq(iss_slot),
            self.act_recv_slot_o.eq(act_recv_slot),
            self.w_recv_slot_o.eq(w_recv_slot),
            self.recv_slot_o.eq(w_recv_slot),
            tag_q_valid.eq(self.tag_cnt != 0),
            tag_q_full.eq(self.tag_cnt == tag_depth),
            err_trap.eq(self.dma_err | self.abort | self.tag_err),
            self.slot_alloc_en.eq(act_cmd_fire),
            self.slot_ready_en.eq(w_recv_done),
            self.idle.eq(~self.running & (self.inflight_kt == 0) & (self.tag_cnt == 0)),
        ]

        tag_rd_cases = {
            i: [
                tag_head_kind.eq(tag_kind_regs[i]),
                tag_head_slot.eq(tag_slot_regs[i]),
                tag_head_cnt.eq(tag_cnt_regs[i]),
            ]
            for i in range(tag_depth)
        }
        tag_rd_cases["default"] = [
            tag_head_kind.eq(0),
            tag_head_slot.eq(0),
            tag_head_cnt.eq(1),
        ]
        self.comb += Case(tag_rd_ptr, tag_rd_cases)

        tag_wr_cases = {
            i: [
                tag_kind_regs[i].eq(tag_push_kind),
                tag_slot_regs[i].eq(tag_push_slot),
                tag_cnt_regs[i].eq(tag_push_cnt),
            ]
            for i in range(tag_depth)
        }

        self.sync += [
            If(self.reset_i | self.start,
                tag_wr_ptr.eq(0),
                tag_rd_ptr.eq(0),
                self.tag_cnt.eq(0),
                self.inflight_kt.eq(0),
                used_slots.eq(0),
                self.tag_err.eq(0),
            ).Else(
                If(tag_mismatch,
                    self.tag_err.eq(1),
                ),
                If(tag_push,
                    Case(tag_wr_ptr, tag_wr_cases),
                    tag_wr_ptr.eq(next_slot_expr(tag_wr_ptr, tag_depth)),
                ),
                If(tag_pop,
                    tag_rd_ptr.eq(next_slot_expr(tag_rd_ptr, tag_depth)),
                ),
                If(tag_push & ~tag_pop,
                    self.tag_cnt.eq(self.tag_cnt + 1),
                ).Elif(~tag_push & tag_pop & (self.tag_cnt != 0),
                    self.tag_cnt.eq(self.tag_cnt - 1),
                ),
                If(w_recv_done & (self.inflight_kt != 0),
                    self.inflight_kt.eq(self.inflight_kt + alloc_delta - 1),
                ).Else(
                    self.inflight_kt.eq(self.inflight_kt + alloc_delta),
                ),
                If(self.slot_free_i & (used_slots != 0),
                    used_slots.eq(used_slots + alloc_delta - 1),
                ).Else(
                    used_slots.eq(used_slots + alloc_delta),
                ),
            ),
            If(self.reset_i | self.abort | self.done_pulse,
                self.running.eq(0),
            ).Elif(self.start & ~err_trap,
                self.running.eq(1),
            ),
        ]

        # Weight byte count & lowbit group-header cadence (independent issue vs receive counters).
        w8_tile_bytes = tn * tk
        if use_lowbit:
            w4_tile_bytes = (tn * tk) // 2
            w4_words      = w_total_words // 2
            w4_beats_pw   = beats_per_wstep if double_k_4b else max(1, beats_per_wstep // 2)
            w4_max_w_idx  = (w4_words // w4_beats_pw) - 1

            grp_kt_period   = Signal(6)
            iss_grp_kt_cnt  = Signal(5)
            iss_is_grp_head = Signal()
            iss_cur_w_bytes = Signal(32)
            recv_grp_kt_cnt = Signal(5)
            recv_is_grp_hd  = Signal()
            eff_max_w_bank  = Signal(w_bank_sel_bits)
            eff_max_w_idx   = Signal(w_bank_addr_bits)

            self.comb += [
                grp_kt_period.eq(Constant(1, 6) << self.grp_shift[0:3]),
                iss_is_grp_head.eq(self.grp_quant & (iss_grp_kt_cnt == 0)),
                recv_is_grp_hd.eq(self.grp_quant & (recv_grp_kt_cnt == 0)),
                iss_cur_w_bytes.eq(
                    Mux(
                        self.w_is_4b,
                        Mux(
                            iss_is_grp_head,
                            Constant(grp_hdr_bytes + w4_tile_bytes, 32),
                            Constant(w4_tile_bytes, 32),
                        ),
                        Constant(w8_tile_bytes, 32),
                    )
                ),
                eff_max_w_bank.eq(
                    Mux(
                        self.w_is_4b,
                        Constant(w4_beats_pw - 1, w_bank_sel_bits),
                        Constant(beats_per_wstep - 1, w_bank_sel_bits),
                    )
                ),
                eff_max_w_idx.eq(
                    Mux(
                        self.w_is_4b,
                        Constant(w4_max_w_idx, w_bank_addr_bits),
                        Constant((w_total_words // beats_per_wstep) - 1, w_bank_addr_bits),
                    )
                ),
            ]
        else:
            iss_cur_w_bytes = Constant(w8_tile_bytes, 32)
            eff_max_w_bank  = Constant(beats_per_wstep - 1, w_bank_sel_bits)
            eff_max_w_idx   = Constant((w_total_words // beats_per_wstep) - 1, w_bank_addr_bits)

        # 1. Command-Issue FSM (`ld_issue_fsm`) ----------------------------------------------------
        self.ld_issue_fsm = ld_issue_fsm = ResetInserter()(FSM(reset_state="IDLE"))
        self.comb += ld_issue_fsm.reset.eq(self.reset_i)

        # 2. Beat-Receive FSM (`ld_recv_fsm`) ------------------------------------------------------
        self.ld_recv_fsm = ld_recv_fsm = ResetInserter()(FSM(reset_state="IDLE"))
        self.comb += ld_recv_fsm.reset.eq(self.reset_i)

        if not use_coalesce:
            # Exact legacy `RW-2.2a` 1-K-tile issue/receive path (`coalesce_multi_k=False`).
            act_can_issue = Signal()
            w_can_issue   = Signal()
            self.comb += [
                alloc_delta.eq(Mux(act_cmd_fire, Constant(1, bk_bits), Constant(0, bk_bits))),
                tag_push_slot.eq(iss_slot),
                tag_push_cnt.eq(1),
                act_can_issue.eq(
                    ~err_trap &
                    ~self.iss_slot_busy &
                    (self.inflight_kt < prefetch_depth) &
                    ~tag_q_full &
                    (iss_k_rem >= tk)
                ),
                w_can_issue.eq(~err_trap & ~tag_q_full),
            ]

            iss_start_stmts = [
                NextValue(iss_slot,        0),
                NextValue(iss_k_rem,       self.k_len),
                NextValue(iss_act_dma_off, 0),
                NextValue(iss_w_off,       0),
                NextState("ISSUE_ACT"),
            ]
            if use_lowbit:
                iss_start_stmts.append(NextValue(iss_grp_kt_cnt, 0))

            ld_issue_fsm.act("IDLE",
                If(self.start & ~err_trap,
                    *iss_start_stmts,
                ),
            )

            ld_issue_fsm.act("ISSUE_ACT",
                If(err_trap,
                    NextState("IDLE"),
                ).Elif(iss_k_rem == 0,
                    NextState("IDLE"),
                ).Elif(iss_k_rem < tk,
                    self.cfg_err_pulse.eq(1),
                    NextState("IDLE"),
                ).Elif(act_can_issue,
                    *drive_dma_cmd_2d(
                        self.rd_cmd,
                        self.in_base + iss_act_dma_off,
                        tk,
                        self.eff_m,
                        self.in_row_stride,
                        onchip=self.in_onchip,
                    ),
                    If(self.rd_cmd.ready,
                        act_cmd_fire.eq(1),
                        tag_push.eq(1),
                        tag_push_kind.eq(0),
                        NextState("ISSUE_W"),
                    ),
                ),
            )

            iss_w_advance = [
                NextValue(iss_slot,        next_slot_expr(iss_slot, num_slots)),
                NextValue(iss_k_rem,       iss_k_rem - tk),
                NextValue(iss_act_dma_off, iss_act_dma_off + self.act_step),
                NextValue(iss_w_off,       iss_w_off + iss_cur_w_bytes),
            ]
            if use_lowbit:
                iss_w_advance.append(
                    If(self.grp_quant,
                        If((iss_grp_kt_cnt + 1) >= grp_kt_period,
                            NextValue(iss_grp_kt_cnt, 0),
                        ).Else(
                            NextValue(iss_grp_kt_cnt, iss_grp_kt_cnt + 1),
                        ),
                    )
                )

            ld_issue_fsm.act("ISSUE_W",
                If(err_trap,
                    NextState("IDLE"),
                ).Elif(w_can_issue,
                    *drive_dma_cmd_1d(
                        self.rd_cmd,
                        self.weight_base + iss_w_off,
                        iss_cur_w_bytes,
                        onchip=self.weight_onchip,
                    ),
                    If(self.rd_cmd.ready,
                        tag_push.eq(1),
                        tag_push_kind.eq(1),
                        *iss_w_advance,
                        If(iss_k_rem == tk,
                            NextState("IDLE"),
                        ).Else(
                            NextState("ISSUE_ACT"),
                        ),
                    ),
                ),
            )

            act_tag_ok = Signal()
            w_tag_ok   = Signal()
            self.comb += [
                act_tag_ok.eq((tag_head_kind == 0) & (tag_head_slot == act_recv_slot)),
                w_tag_ok.eq((tag_head_kind == 1) & (tag_head_slot == w_recv_slot)),
            ]

            recv_start_stmts = [
                NextValue(act_recv_slot,   0),
                NextValue(w_recv_slot,     0),
                NextValue(recv_k_rem,      self.k_len),
                NextValue(self.act_wr_cnt, 0),
                NextState("RECV_ACT"),
            ]
            if use_lowbit:
                recv_start_stmts.append(NextValue(recv_grp_kt_cnt, 0))

            ld_recv_fsm.act("IDLE",
                If(self.start & ~err_trap,
                    *recv_start_stmts,
                ),
            )

            if use_lowbit:
                after_act_recv = [
                    NextValue(self.w_wr_idx,     0),
                    NextValue(self.w_wr_bank,    0),
                    NextValue(self.grp_beat_cnt, 0),
                    If(recv_is_grp_hd,
                        NextState("RECV_GRP_HDR"),
                    ).Else(
                        If(self.grp_quant,
                            self.grp_copy_en.eq(1),
                        ),
                        NextState("RECV_W"),
                    ),
                ]
            else:
                after_act_recv = [
                    NextValue(self.w_wr_idx,  0),
                    NextValue(self.w_wr_bank, 0),
                    NextState("RECV_W"),
                ]

            ld_recv_fsm.act("RECV_ACT",
                If(err_trap,
                    NextState("IDLE"),
                ).Elif(tag_q_valid & ~act_tag_ok,
                    tag_mismatch.eq(1),
                    self.cfg_err_pulse.eq(1),
                    NextState("IDLE"),
                ).Elif(tag_q_valid,
                    self.rd_data_ready.eq(1),
                    If(self.rd_data_valid,
                        self.act_wr_en.eq(1),
                        If(self.act_wr_cnt == (self.act_words_eff - 1),
                            tag_pop.eq(1),
                            NextValue(act_recv_slot, next_slot_expr(act_recv_slot, num_slots)),
                            *after_act_recv,
                        ).Else(
                            NextValue(self.act_wr_cnt, self.act_wr_cnt + 1),
                        ),
                    ),
                ),
            )

            if use_lowbit:
                ld_recv_fsm.act("RECV_GRP_HDR",
                    If(err_trap,
                        NextState("IDLE"),
                    ).Elif(tag_q_valid & ~w_tag_ok,
                        tag_mismatch.eq(1),
                        self.cfg_err_pulse.eq(1),
                        NextState("IDLE"),
                    ).Elif(tag_q_valid,
                        self.rd_data_ready.eq(1),
                        If(self.rd_data_valid,
                            self.grp_hdr_we.eq(1),
                            If(self.grp_beat_cnt == (grp_hdr_beats - 1),
                                NextState("RECV_W"),
                            ).Else(
                                NextValue(self.grp_beat_cnt, self.grp_beat_cnt + 1),
                            ),
                        ),
                    ),
                )

            recv_w_finish = [
                tag_pop.eq(1),
                w_recv_done.eq(1),
                NextValue(w_recv_slot,     next_slot_expr(w_recv_slot, num_slots)),
                NextValue(recv_k_rem,      recv_k_rem - tk),
                NextValue(self.act_wr_cnt, 0),
            ]
            if use_lowbit:
                recv_w_finish.append(
                    If(self.grp_quant,
                        If((recv_grp_kt_cnt + 1) >= grp_kt_period,
                            NextValue(recv_grp_kt_cnt, 0),
                        ).Else(
                            NextValue(recv_grp_kt_cnt, recv_grp_kt_cnt + 1),
                        ),
                    )
                )
            recv_w_finish.append(
                If(recv_k_rem == tk,
                    self.done_pulse.eq(1),
                    NextState("IDLE"),
                ).Else(
                    NextState("RECV_ACT"),
                )
            )

            ld_recv_fsm.act("RECV_W",
                If(err_trap,
                    NextState("IDLE"),
                ).Elif(tag_q_valid & ~w_tag_ok,
                    tag_mismatch.eq(1),
                    self.cfg_err_pulse.eq(1),
                    NextState("IDLE"),
                ).Elif(tag_q_valid,
                    self.rd_data_ready.eq(1),
                    If(self.rd_data_valid,
                        self.w_wr_en.eq(1),
                        If(self.w_wr_bank == eff_max_w_bank,
                            NextValue(self.w_wr_bank, 0),
                            If(self.w_wr_idx == eff_max_w_idx,
                                *recv_w_finish,
                            ).Else(
                                NextValue(self.w_wr_idx, self.w_wr_idx + 1),
                            ),
                        ).Else(
                            NextValue(self.w_wr_bank, self.w_wr_bank + 1),
                        ),
                    ),
                ),
            )
        else:
            # Phase 2 Multi-K Contiguous Weight & Contiguous ACT Prefetch Coalescing (ADR-0027 §3).
            free_slots        = Signal(used_bits)
            pf_room           = Signal(kt_bits)
            rem_kt_cap        = Signal(bk_bits)
            slot_pf_min       = Signal(bk_bits)
            cand_bk           = Signal(bk_bits)
            hold_for_coalesce = Signal()
            act_is_contig     = Signal()
            act_contig_bytes  = Signal(32)
            batch_k_bytes_c   = Signal(32)
            w_batch_bytes_c   = Signal(32)

            # Registered batch descriptors latched in `PREP_BATCH` so `rd_cmd` payload is 100%
            # stable across backpressure cycles and critical paths stay short at 220 MHz.
            batch_bk_r           = Signal(bk_bits,   reset_less=True)
            batch_act_rem_r      = Signal(bk_bits,   reset_less=True)
            batch_act_contig_r   = Signal(           reset_less=True)
            batch_act_bytes_r    = Signal(32,        reset_less=True)
            batch_act_rows_r     = Signal(effm_bits, reset_less=True)
            batch_act_stride_r   = Signal(32,        reset_less=True)
            batch_w_start_slot_r = Signal(slot_bits, reset_less=True)
            batch_w_bytes_r      = Signal(32,        reset_less=True)
            batch_k_bytes_r      = Signal(32,        reset_less=True)

            rem_kt_expr = Constant(0, bk_bits)
            for b in range(1, prefetch_depth + 1):
                rem_kt_expr = Mux(iss_k_rem >= (b * tk), Constant(b, bk_bits), rem_kt_expr)

            # Shift/add contiguous ACT byte length (`cand_bk * act_step`, zero multipliers).
            act_bytes_cases = {
                1: act_contig_bytes.eq(self.act_step),
                2: act_contig_bytes.eq((self.act_step << 1)[:32]),
                3: act_contig_bytes.eq(((self.act_step << 1) + self.act_step)[:32]),
                4: act_contig_bytes.eq((self.act_step << 2)[:32]),
                "default": act_contig_bytes.eq(self.act_step),
            }
            k_bytes_cases = {
                b: batch_k_bytes_c.eq(Constant(b * tk, 32))
                for b in range(1, prefetch_depth + 1)
            }
            k_bytes_cases["default"] = batch_k_bytes_c.eq(Constant(tk, 32))

            self.comb += [
                free_slots.eq(Constant(num_slots, used_bits) - used_slots),
                pf_room.eq(Constant(prefetch_depth, kt_bits) - self.inflight_kt),
                rem_kt_cap.eq(rem_kt_expr),
                slot_pf_min.eq(Mux(free_slots < pf_room, free_slots[:bk_bits], pf_room[:bk_bits])),
                cand_bk.eq(Mux(slot_pf_min < rem_kt_cap, slot_pf_min, rem_kt_cap)),
                # Wait for a 2nd slot when >=2 K-tiles are already buffered in slots so steady-state
                # batches stay >=2 K-tiles wide without starving compute or risking deadlock.
                hold_for_coalesce.eq((cand_bk == 1) & (rem_kt_cap >= 2) & (used_slots >= 2)),
                act_is_contig.eq(
                    (~self.tile_blocked_in & (self.eff_m == 1)) |
                    (self.tile_blocked_in & (self.eff_m == tm) & (self.in_row_stride == tk))
                ),
                Case(cand_bk, act_bytes_cases),
                Case(cand_bk, k_bytes_cases),
                alloc_delta.eq(
                    Mux(
                        act_cmd_fire,
                        Mux(batch_act_contig_r, batch_bk_r, Constant(1, bk_bits)),
                        Constant(0, bk_bits),
                    )
                ),
            ]

            if use_lowbit:
                w_payload_bytes_c    = Signal(32)
                grp_hdr_cnt_c        = Signal(3)
                w_hdr_bytes_c        = Signal(32)
                next_iss_grp_cnt_c   = Signal(5)
                batch_next_grp_cnt_r = Signal(5, reset_less=True)

                w_pay_cases = {
                    b: w_payload_bytes_c.eq(
                        Mux(
                            self.w_is_4b,
                            Constant(b * w4_tile_bytes, 32),
                            Constant(b * w8_tile_bytes, 32),
                        )
                    )
                    for b in range(1, prefetch_depth + 1)
                }
                w_pay_cases["default"] = w_payload_bytes_c.eq(
                    Mux(self.w_is_4b, Constant(w4_tile_bytes, 32), Constant(w8_tile_bytes, 32))
                )
                w_hdr_cases = {
                    h: w_hdr_bytes_c.eq(Constant(h * grp_hdr_bytes, 32))
                    for h in range(0, prefetch_depth + 1)
                }
                w_hdr_cases["default"] = w_hdr_bytes_c.eq(0)

                cand_bk_ext6  = Cat(cand_bk, Constant(0, 6 - bk_bits))
                iss_gcnt_ext6 = Cat(iss_grp_kt_cnt, Constant(0, 1))
                p2_hdr_cnt    = (
                    (Cat(cand_bk, Constant(0, 4 - bk_bits)) + Mux(iss_grp_kt_cnt == 0, Constant(1, 4), Constant(0, 4))) >> 1
                )[:3]
                pge4_hdr_cnt  = Mux(
                    (iss_grp_kt_cnt == 0) | ((iss_gcnt_ext6 + cand_bk_ext6) > grp_kt_period),
                    Constant(1, 3),
                    Constant(0, 3),
                )
                self.comb += [
                    Case(cand_bk, w_pay_cases),
                    If(~self.w_is_4b | ~self.grp_quant,
                        grp_hdr_cnt_c.eq(0),
                    ).Elif(self.grp_shift[0:3] == 0,
                        grp_hdr_cnt_c.eq(cand_bk),
                    ).Elif(self.grp_shift[0:3] == 1,
                        grp_hdr_cnt_c.eq(p2_hdr_cnt),
                    ).Else(
                        grp_hdr_cnt_c.eq(pge4_hdr_cnt),
                    ),
                    Case(grp_hdr_cnt_c, w_hdr_cases),
                    w_batch_bytes_c.eq(w_payload_bytes_c + w_hdr_bytes_c),
                    next_iss_grp_cnt_c.eq(((iss_gcnt_ext6 + cand_bk_ext6) & (grp_kt_period - 1))[:5]),
                ]
            else:
                w_pay_cases = {
                    b: w_batch_bytes_c.eq(Constant(b * w8_tile_bytes, 32))
                    for b in range(1, prefetch_depth + 1)
                }
                w_pay_cases["default"] = w_batch_bytes_c.eq(Constant(w8_tile_bytes, 32))
                self.comb += Case(cand_bk, w_pay_cases)

            iss_start_stmts = [
                NextValue(iss_slot,        0),
                NextValue(iss_k_rem,       self.k_len),
                NextValue(iss_act_dma_off, 0),
                NextValue(iss_w_off,       0),
                NextState("PREP_BATCH"),
            ]
            if use_lowbit:
                iss_start_stmts.append(NextValue(iss_grp_kt_cnt, 0))

            ld_issue_fsm.act("IDLE",
                If(self.start & ~err_trap,
                    *iss_start_stmts,
                ),
            )

            prep_latch_stmts = [
                NextValue(batch_bk_r,           cand_bk),
                NextValue(batch_act_rem_r,      Mux(act_is_contig, Constant(1, bk_bits), cand_bk)),
                NextValue(batch_act_contig_r,   act_is_contig),
                NextValue(batch_act_bytes_r,    Mux(act_is_contig, act_contig_bytes, Constant(tk, 32))),
                NextValue(batch_act_rows_r,     Mux(act_is_contig, Constant(1, effm_bits), self.eff_m)),
                NextValue(batch_act_stride_r,   Mux(act_is_contig, act_contig_bytes, self.in_row_stride)),
                NextValue(batch_w_start_slot_r, iss_slot),
                NextValue(batch_w_bytes_r,      w_batch_bytes_c),
                NextValue(batch_k_bytes_r,      batch_k_bytes_c),
                NextState("ISSUE_ACT"),
            ]
            if use_lowbit:
                prep_latch_stmts.append(NextValue(batch_next_grp_cnt_r, next_iss_grp_cnt_c))

            ld_issue_fsm.act("PREP_BATCH",
                If(err_trap,
                    NextState("IDLE"),
                ).Elif(iss_k_rem == 0,
                    NextState("IDLE"),
                ).Elif(iss_k_rem < tk,
                    self.cfg_err_pulse.eq(1),
                    NextState("IDLE"),
                ).Elif(~tag_q_full & (cand_bk != 0) & ~hold_for_coalesce,
                    *prep_latch_stmts,
                ),
            )

            ld_issue_fsm.act("ISSUE_ACT",
                If(err_trap,
                    NextState("IDLE"),
                ).Elif(~tag_q_full,
                    *drive_dma_cmd_2d(
                        self.rd_cmd,
                        self.in_base + iss_act_dma_off,
                        batch_act_bytes_r,
                        batch_act_rows_r,
                        batch_act_stride_r,
                        onchip=self.in_onchip,
                    ),
                    If(self.rd_cmd.ready,
                        act_cmd_fire.eq(1),
                        tag_push.eq(1),
                        tag_push_kind.eq(0),
                        tag_push_slot.eq(iss_slot),
                        tag_push_cnt.eq(Mux(batch_act_contig_r, batch_bk_r, Constant(1, bk_bits))),
                        If(batch_act_contig_r,
                            NextValue(iss_slot,        _slot_add_expr(iss_slot, batch_bk_r, num_slots)),
                            NextValue(iss_act_dma_off, iss_act_dma_off + batch_act_bytes_r),
                            NextState("ISSUE_W"),
                        ).Else(
                            NextValue(iss_slot,        next_slot_expr(iss_slot, num_slots)),
                            NextValue(iss_act_dma_off, iss_act_dma_off + self.act_step),
                            If(batch_act_rem_r == 1,
                                NextState("ISSUE_W"),
                            ).Else(
                                NextValue(batch_act_rem_r, batch_act_rem_r - 1),
                            ),
                        ),
                    ),
                ),
            )

            iss_w_advance = [
                NextValue(iss_k_rem, iss_k_rem - batch_k_bytes_r),
                NextValue(iss_w_off, iss_w_off + batch_w_bytes_r),
            ]
            if use_lowbit:
                iss_w_advance.append(
                    If(self.grp_quant,
                        NextValue(iss_grp_kt_cnt, batch_next_grp_cnt_r),
                    )
                )

            ld_issue_fsm.act("ISSUE_W",
                If(err_trap,
                    NextState("IDLE"),
                ).Elif(~tag_q_full,
                    *drive_dma_cmd_1d(
                        self.rd_cmd,
                        self.weight_base + iss_w_off,
                        batch_w_bytes_r,
                        onchip=self.weight_onchip,
                    ),
                    If(self.rd_cmd.ready,
                        tag_push.eq(1),
                        tag_push_kind.eq(1),
                        tag_push_slot.eq(batch_w_start_slot_r),
                        tag_push_cnt.eq(batch_bk_r),
                        *iss_w_advance,
                        If(iss_k_rem == batch_k_bytes_r,
                            NextState("IDLE"),
                        ).Else(
                            NextState("PREP_BATCH"),
                        ),
                    ),
                ),
            )

            # Tag-driven `ld_recv_fsm`: streams coalesced ACT and W bursts across consecutive slots
            # while pulsing `slot_ready_en` immediately upon each individual K-tile's final W beat.
            recv_sub_idx     = Signal(bk_bits)
            recv_sub_is_last = Signal()
            self.comb += recv_sub_is_last.eq((recv_sub_idx + 1) == tag_head_cnt)

            recv_start_stmts = [
                NextValue(act_recv_slot,   0),
                NextValue(w_recv_slot,     0),
                NextValue(recv_k_rem,      self.k_len),
                NextValue(self.act_wr_cnt, 0),
                NextValue(recv_sub_idx,    0),
                NextState("RECV_ACT"),
            ]
            if use_lowbit:
                recv_start_stmts.append(NextValue(recv_grp_kt_cnt, 0))

            ld_recv_fsm.act("IDLE",
                If(self.start & ~err_trap,
                    *recv_start_stmts,
                ),
            )

            if use_lowbit:
                enter_w_tag_stmts = [
                    NextValue(self.w_wr_idx,     0),
                    NextValue(self.w_wr_bank,    0),
                    NextValue(self.grp_beat_cnt, 0),
                    NextValue(recv_sub_idx,      0),
                    If(recv_is_grp_hd,
                        NextState("RECV_GRP_HDR"),
                    ).Else(
                        If(self.grp_quant,
                            self.grp_copy_en.eq(1),
                        ),
                        NextState("RECV_W"),
                    ),
                ]
            else:
                enter_w_tag_stmts = [
                    NextValue(self.w_wr_idx,  0),
                    NextValue(self.w_wr_bank, 0),
                    NextValue(recv_sub_idx,   0),
                    NextState("RECV_W"),
                ]

            ld_recv_fsm.act("RECV_ACT",
                If(err_trap,
                    NextState("IDLE"),
                ).Elif(tag_q_valid,
                    If(tag_head_kind == 0,
                        If((recv_sub_idx == 0) & (self.act_wr_cnt == 0) & (tag_head_slot != act_recv_slot),
                            tag_mismatch.eq(1),
                            self.cfg_err_pulse.eq(1),
                            NextState("IDLE"),
                        ).Else(
                            self.rd_data_ready.eq(1),
                            If(self.rd_data_valid,
                                self.act_wr_en.eq(1),
                                If(self.act_wr_cnt == (self.act_words_eff - 1),
                                    NextValue(self.act_wr_cnt, 0),
                                    NextValue(act_recv_slot, next_slot_expr(act_recv_slot, num_slots)),
                                    If(recv_sub_is_last,
                                        tag_pop.eq(1),
                                        NextValue(recv_sub_idx, 0),
                                    ).Else(
                                        NextValue(recv_sub_idx, recv_sub_idx + 1),
                                    ),
                                ).Else(
                                    NextValue(self.act_wr_cnt, self.act_wr_cnt + 1),
                                ),
                            ),
                        ),
                    ).Else(
                        If(tag_head_slot != w_recv_slot,
                            tag_mismatch.eq(1),
                            self.cfg_err_pulse.eq(1),
                            NextState("IDLE"),
                        ).Else(
                            *enter_w_tag_stmts,
                        ),
                    ),
                ),
            )

            # 1-cycle slot-sync state between consecutive non-group-head K-tiles in a coalesced W
            # burst so `WeightPingPongBuffer.w_buf_ld_r` latches the updated `w_recv_slot` and
            # `grp_copy_en` copies `cur_grp` into the new slot cleanly at 220 MHz.
            sync_stmts = [
                NextValue(self.w_wr_idx,  0),
                NextValue(self.w_wr_bank, 0),
                NextState("RECV_W"),
            ]
            if use_lowbit:
                sync_stmts.insert(0, If(self.grp_quant, self.grp_copy_en.eq(1)))

            ld_recv_fsm.act("RECV_W_SYNC",
                If(err_trap,
                    NextState("IDLE"),
                ).Else(
                    *sync_stmts,
                ),
            )

            if use_lowbit:
                ld_recv_fsm.act("RECV_GRP_HDR",
                    If(err_trap,
                        NextState("IDLE"),
                    ).Elif(tag_q_valid & (tag_head_kind != 1),
                        tag_mismatch.eq(1),
                        self.cfg_err_pulse.eq(1),
                        NextState("IDLE"),
                    ).Elif(tag_q_valid,
                        self.rd_data_ready.eq(1),
                        If(self.rd_data_valid,
                            self.grp_hdr_we.eq(1),
                            If(self.grp_beat_cnt == (grp_hdr_beats - 1),
                                NextValue(self.grp_beat_cnt, 0),
                                NextValue(self.w_wr_idx,     0),
                                NextValue(self.w_wr_bank,    0),
                                NextState("RECV_W"),
                            ).Else(
                                NextValue(self.grp_beat_cnt, self.grp_beat_cnt + 1),
                            ),
                        ),
                    ),
                )

                next_recv_grp_cnt_c = Signal(5)
                self.comb += next_recv_grp_cnt_c.eq(
                    Mux(
                        (recv_grp_kt_cnt + 1) >= grp_kt_period,
                        Constant(0, 5),
                        (recv_grp_kt_cnt + 1)[:5],
                    )
                )
                cont_w_tag_stmts = [
                    NextValue(recv_sub_idx, recv_sub_idx + 1),
                    If(self.grp_quant & (next_recv_grp_cnt_c == 0),
                        NextValue(self.grp_beat_cnt, 0),
                        NextState("RECV_GRP_HDR"),
                    ).Else(
                        NextState("RECV_W_SYNC"),
                    ),
                ]
            else:
                cont_w_tag_stmts = [
                    NextValue(recv_sub_idx, recv_sub_idx + 1),
                    NextState("RECV_W_SYNC"),
                ]

            recv_w_finish = [
                w_recv_done.eq(1),
                NextValue(w_recv_slot,     next_slot_expr(w_recv_slot, num_slots)),
                NextValue(recv_k_rem,      recv_k_rem - tk),
                NextValue(self.w_wr_idx,   0),
                NextValue(self.act_wr_cnt, 0),
            ]
            if use_lowbit:
                recv_w_finish.append(
                    If(self.grp_quant,
                        NextValue(recv_grp_kt_cnt, next_recv_grp_cnt_c),
                    )
                )
            recv_w_finish.append(
                If(recv_k_rem == tk,
                    tag_pop.eq(1),
                    NextValue(recv_sub_idx, 0),
                    self.done_pulse.eq(1),
                    NextState("IDLE"),
                ).Elif(recv_sub_is_last,
                    tag_pop.eq(1),
                    NextValue(recv_sub_idx, 0),
                    NextState("RECV_ACT"),
                ).Else(
                    *cont_w_tag_stmts,
                )
            )

            ld_recv_fsm.act("RECV_W",
                If(err_trap,
                    NextState("IDLE"),
                ).Elif(tag_q_valid & (tag_head_kind != 1),
                    tag_mismatch.eq(1),
                    self.cfg_err_pulse.eq(1),
                    NextState("IDLE"),
                ).Elif(tag_q_valid,
                    self.rd_data_ready.eq(1),
                    If(self.rd_data_valid,
                        self.w_wr_en.eq(1),
                        If(self.w_wr_bank == eff_max_w_bank,
                            NextValue(self.w_wr_bank, 0),
                            If(self.w_wr_idx == eff_max_w_idx,
                                *recv_w_finish,
                            ).Else(
                                NextValue(self.w_wr_idx, self.w_wr_idx + 1),
                            ),
                        ).Else(
                            NextValue(self.w_wr_bank, self.w_wr_bank + 1),
                        ),
                    ),
                ),
            )

        self.comb += self.rd_wait.eq(
            ld_recv_fsm.ongoing("RECV_ACT") |
            ld_recv_fsm.ongoing("RECV_W") |
            (ld_recv_fsm.ongoing("RECV_GRP_HDR") if use_lowbit else 0)
        )


class TileEngine(LiteXModule):
    """Output-Stationary `[TM, TN]` GEMM/Conv, Spatial2D & Modular Sub-Engine Tile Engine.

    Communicates with external memory exclusively through bus-agnostic 2D strided DMA command
    and data streams (`rd_cmd`, `rd_data`, `wr_cmd`, `wr_data`, `wr_done`, `dma_err`) so the
    identical compute datapath runs unchanged over `LiteDRAMNativePort`, `Wishbone`, or standalone
    simulation stream drivers.

    Hardware capability blocks are statically gated by `cfg.features` (`HWFeature`):
      - `CORE_BASE`: Resident INT8 GEMM/Conv engine + Ping-Pong + parallel `RequantEpilogue` + `m_valid`.
      - `POINTWISE`: Adds `UINT8` + asymmetric `w_zp` row-sum compensation, shared `256B`
                     programmable LUT (`FUSED_LUT` at `RequantEpilogue` exit + standalone `LUT_ACT`),
                     decoupled `PointwiseEngine` (`ELEMWISE_ADD`, `ELEMWISE_MUL`, `LUT_ACT`), and
                     peer `DMA2DOpEngine` (`COPY_2D`, `FILL_CONST`, `RESIZE_NN`) behind `DMAStreamMux`.
      - `SPATIAL2D`: Adds `Spatial2DUnit` for on-the-fly 2D `3D im2col + Dilated Conv` (`GEMM` +
                     `spatial_im2col`), `DW_CONV`, `MAXPOOL`, and `AVGPOOL` / `GLOBAL_AVGPOOL`.
      - `TRANSFORMER`: Adds `TileTransposeUnit` (`BMM_DYN`, `TRANSPOSE_2D`) and peer
                       `NormReduceEngine` (`LAYERNORM`, `RMSNORM`, `ROW_SOFTMAX`).
      - `LOWBIT`: Adds `WeightUnpacker` (`W4A8` `INT4`/`UINT4` 2x-K MAC & `GROUP_QUANT`).
    """
    def __init__(
        self,
        cfg: HardwareConfig | None = None,
        cmdq_depth: int = 32,
        cdc_mode: bool = False,
        drain_lanes_override: int | None = None,
        num_slots: int = 2,
        prefetch_depth: int | None = None,
        enable_k_prefetch: bool | None = None,
        coalesce_multi_k: bool = True,
    ):
        if cfg is None:
            cfg = HardwareConfig()
        cfg.validate()
        if not isinstance(coalesce_multi_k, bool):
            raise TypeError(
                "coalesce_multi_k must be a Python bool, "
                f"got {type(coalesce_multi_k).__name__}: {coalesce_multi_k!r}"
            )
        num_slots, prefetch_depth, enable_k_prefetch = resolve_prefetch_config(
            num_slots         = num_slots,
            prefetch_depth    = prefetch_depth,
            enable_k_prefetch = enable_k_prefetch,
        )

        dma_bytes = cfg.dma_bus_width // 8
        simd_bits = cfg.simd_k * 8
        if cfg.dma_bus_width % simd_bits != 0:
            raise ValueError(
                f"dma_bus_width ({cfg.dma_bus_width}) must be a multiple of simd_k*8 ({simd_bits})."
            )
        if (cfg.tile_k % dma_bytes) != 0:
            raise ValueError(
                f"tile_k ({cfg.tile_k}) must be a multiple of dma_bytes ({dma_bytes})."
            )
        if (cfg.tile_n % dma_bytes) != 0:
            raise ValueError(
                f"tile_n ({cfg.tile_n}) must be a multiple of dma_bytes ({dma_bytes})."
            )

        w_step_bits = cfg.lanes_n * simd_bits
        if (w_step_bits >= cfg.dma_bus_width and (w_step_bits % cfg.dma_bus_width) != 0) or (
            w_step_bits < cfg.dma_bus_width and (cfg.dma_bus_width % w_step_bits) != 0
        ):
            raise ValueError(
                f"Weight step width ({w_step_bits}b) and dma_bus_width ({cfg.dma_bus_width}b) "
                "must be integer multiples of one another."
            )

        # Fail closed before any submodule/CSR allocation. Default `None` returns exact
        # `math.gcd(lanes_n, dma_bytes)` and leaves legacy odd/gcd=1 geometry untouched.
        drain_lanes = resolve_drain_lanes(cfg, drain_lanes_override)

        self.cfg               = cfg
        self.num_slots         = num_slots
        self.prefetch_depth    = prefetch_depth
        self.enable_k_prefetch = enable_k_prefetch
        self.coalesce_multi_k  = coalesce_multi_k
        has_pointwise          = HWFeature.POINTWISE in cfg.features
        has_spatial2d        = HWFeature.SPATIAL2D in cfg.features
        has_transformer      = HWFeature.TRANSFORMER in cfg.features
        has_lowbit           = HWFeature.LOWBIT in cfg.features
        has_out_i32          = (int(cfg.dtype_mask) & (1 << int(DType.INT32))) != 0
        double_k_4b          = has_lowbit and is_w4_double_k(cfg)
        lowbit_geom_ok       = double_k_4b or ((w_step_bits // 2) >= cfg.dma_bus_width and (cfg.tile_k % 2) == 0)
        has_wzp              = has_pointwise or has_lowbit
        self.has_pointwise   = has_pointwise
        self.has_spatial2d   = has_spatial2d
        self.has_transformer = has_transformer
        self.has_lowbit      = has_lowbit
        self.has_out_i32     = has_out_i32
        self.double_k_4b     = double_k_4b

        addr_bits  = cfg.phys_addr_width
        cmd_layout = make_dma_cmd_layout(addr_bits)

        # Bus-agnostic DMA stream & handshake ports.
        self.rd_cmd            = stream.Endpoint(cmd_layout)
        self.rd_data           = stream.Endpoint([("data", cfg.dma_bus_width)])
        self.wr_cmd            = stream.Endpoint(cmd_layout)
        self.wr_data           = stream.Endpoint([("data", cfg.dma_bus_width)])
        self.wr_done           = Signal(reset=1)
        self.dma_rd_idle       = Signal(reset=1)
        self.dma_err           = Signal()
        self.dma_timeout_err   = Signal()
        self.dma_draining      = Signal()
        self.dma_timeout_limit = Signal(32)
        self.dma_abort         = Signal()
        self.soft_reset        = Signal()
        self.irq               = Signal()

        # Canonical Single-Source-of-Truth Engine CSRs (`0x00..0xB4`) & `CommandRing v2` Ports.
        attach_engine_csrs(self, cfg, cmdq_depth=cmdq_depth)
        attach_cmdq_engine_ports(self, addr_bits=addr_bits, cmdq_depth=cmdq_depth)

        # Internal `BASE_REG[0..7]` effective readback & async `_EngineCDCBridge` single-event ports.
        self.cdc_mode_i         = Signal()
        self.cdc_csr_base_we_i  = Signal()
        self.cdc_csr_base_idx_i = Signal(4)
        self.cdc_csr_base_dat_i = Signal(32)
        self.op_base_ev_we_o    = Signal()
        self.op_base_ev_space_o = Signal(3)
        self.op_base_ev_lo_o    = Signal(32)
        self.op_base_ev_hi_o    = Signal(32)
        self.eff_base_lo_o      = [Signal(32, name=f"eff_base_lo_s{s}") for s in range(8)]
        self.eff_base_hi_o      = [Signal(32, name=f"eff_base_hi_s{s}") for s in range(8)]
        self.op_base_gen_o      = Signal(16)
        self.fence_done_pulse_o = Signal()
        self.err_halt_pulse_o   = Signal()

        # Datapath, Buffer Wrappers & Sub-Engine Submodules.
        tm          = cfg.tile_m
        tn          = cfg.tile_n
        tk          = cfg.tile_k
        sk          = cfg.simd_k
        ln          = cfg.lanes_n
        dw          = cfg.dma_bus_width
        k_steps     = tk // sk
        n_groups    = tn // ln
        n_vecs      = tn // drain_lanes
        sub_vecs    = ln // drain_lanes

        m_bits    = max(1, bits_for(tm - 1))
        effm_bits = max(1, bits_for(tm))
        nvec_bits = max(1, bits_for(n_vecs - 1))
        ks_bits   = max(1, bits_for(k_steps - 1))
        ng_bits   = max(1, bits_for(n_groups - 1))
        tag_bits  = m_bits + ng_bits + 1

        self.drain_lanes = drain_lanes
        self.pe          = ResetInserter()(SIMDPEArray(simd_k=sk, lanes_n=ln, tag_width=tag_bits))
        self.accum       = TileAccumulator(tile_m=tm, tile_n=tn, lanes_n=ln)
        self.packer      = OutputWordPacker(
            dma_bus_width = dw,
            drain_lanes   = drain_lanes,
            enable_i32    = has_out_i32,
        )

        self.epilogues = []
        for d in range(drain_lanes):
            epi_u = ResetInserter()(RequantEpilogue())
            setattr(self.submodules, f"epilogue_{d}", epi_u)
            self.epilogues.append(epi_u)
        self.epilogue = self.epilogues[0]

        self.epi_buf = EpilogueParamBuffer(
            cfg             = cfg,
            drain_lanes     = drain_lanes,
            has_pointwise   = has_pointwise,
            has_wzp         = has_wzp,
            has_spatial2d   = has_spatial2d,
            has_transformer = has_transformer,
        )
        self.act_buf = ActivationPingPongBuffer(
            cfg             = cfg,
            has_pointwise   = has_pointwise,
            has_spatial2d   = has_spatial2d,
            has_transformer = has_transformer,
            has_lowbit      = has_lowbit,
            double_k_4b     = double_k_4b,
            num_slots       = num_slots,
        )
        self.w_buf = WeightPingPongBuffer(
            cfg             = cfg,
            has_transformer = has_transformer,
            has_lowbit      = has_lowbit,
            double_k_4b     = double_k_4b,
            lowbit_geom_ok  = lowbit_geom_ok,
            num_slots       = num_slots,
        )
        self.slot_tracker = TileSlotTracker(num_slots=num_slots)
        self.zp_comp = ZeroPointCompensator(
            cfg             = cfg,
            drain_lanes     = drain_lanes,
            has_pointwise   = has_pointwise,
            has_transformer = has_transformer,
            has_lowbit      = has_lowbit,
            double_k_4b     = double_k_4b,
        )

        # Keep `n_dma_clients <= 3` so `DMAStreamMux` maps to LUT5-combinable 3:1 muxes on 7-Series.
        n_dma_clients   = 1 + int(has_pointwise) + int(has_transformer)
        dma_ops_mux_idx = 1
        norm_mux_idx    = 2 if has_pointwise else 1
        self.dma_mux    = ResetInserter()(
            DMAStreamMux(dma_bus_width=dw, n_clients=n_dma_clients, phys_addr_bits=addr_bits)
        )
        self.cmd_ring   = CommandRing(
            dma_bus_width   = dw,
            ring_depth      = cmdq_depth,
            phys_addr_width = addr_bits,
            small_ram_style = cfg.small_ram_style,
        )

        if has_pointwise:
            self.lut_buf   = LutTableBuffer(
                dma_bus_width   = dw,
                drain_lanes     = drain_lanes,
                small_ram_style = cfg.small_ram_style,
            )
            self.pointwise = PointwiseEngine(cfg=cfg, drain_lanes=drain_lanes)
            self.dma_ops   = ResetInserter()(
                DMA2DOpEngine(
                    dma_bus_width   = dw,
                    tile_m          = tm,
                    tile_k          = tk,
                    max_pixel_bytes = max(tm * tk, cfg.resize_max_pixel_bytes),
                    phys_addr_width = addr_bits,
                    small_ram_style = cfg.small_ram_style,
                )
            )
        if has_spatial2d:
            # `Spatial2DUnit` implements an explicit synchronous `reset` port (state/valid-only
            # reset; datapath/counter regs are reset_less) instead of a blanket `ResetInserter`
            # wrapper, avoiding high-fanout reset muxes. The identity call retains the stable
            # `spatial2dunit` net-name prefix used by target timing/XDC evidence queries.
            self.spatial2d = _retain_spatial2d_net_names(Spatial2DUnit(cfg))
        if has_transformer:
            self.transpose   = ResetInserter()(TileTransposeUnit(cfg))
            self.norm_reduce = ResetInserter()(
                NormReduceEngine(
                    dma_bus_width   = dw,
                    tile_m          = tm,
                    max_row_bytes   = cfg.norm_max_row_bytes,
                    phys_addr_width = addr_bits,
                    small_ram_style = cfg.small_ram_style,
                )
            )
        if has_lowbit:
            self.unpack = ResetInserter()(WeightUnpacker(cfg, tag_width=tag_bits))

        # # #

        # Internal Main Compute + Pointwise DMA Stream Quartet (Client 0 on `DMAStreamMux`).
        main_rd_cmd  = stream.Endpoint(cmd_layout, name="main_rd_cmd")
        main_rd_data = stream.Endpoint([("data", dw)], name="main_rd_data")
        main_wr_cmd  = stream.Endpoint(cmd_layout, name="main_wr_cmd")
        main_wr_data = stream.Endpoint([("data", dw)], name="main_wr_data")
        wr_data_up   = stream.Endpoint([("data", dw)], name="wr_data_up")
        ld_rd_cmd    = stream.Endpoint(cmd_layout, name="ld_rd_cmd")
        base_rd_cmd  = stream.Endpoint(cmd_layout, name="base_rd_cmd")
        gemm_wr_cmd  = stream.Endpoint(cmd_layout, name="gemm_wr_cmd")
        cp_wr_cmd    = stream.Endpoint(cmd_layout, name="cp_wr_cmd")
        cp_wr_data   = stream.Endpoint([("data", dw)], name="cp_wr_data")

        # CTL-2 Option A: 2-entry registered-ready write-data skid between the internal
        # transpose/pointwise/GEMM mux (`wr_data_up`) and the DMA mux client 0 sink
        # (`main_wr_data`). `wr_done_safe` also requires both skid entries empty so completion
        # and IRQ fences include the final skid beat + external DMA FIFO/CDC drain.
        self.wr_data_skid = wr_data_skid = _WrDataSkidBuffer(data_width=dw)
        wr_done_safe        = Signal()
        wr_local_handed_off = Signal()
        wr_retire_ok        = Signal()
        self.comb += [
            wr_done_safe.eq(self.wr_done & wr_data_skid.empty),
            wr_local_handed_off.eq(
                wr_data_skid.empty &
                ~cp_wr_cmd.valid &
                ~main_wr_cmd.valid &
                ~self.wr_cmd.valid &
                ~self.wr_data.valid
            ),
            wr_retire_ok.eq(Mux(self.cmd_ring.active, wr_local_handed_off, wr_done_safe)),
        ]

        busy_reg        = Signal()
        prep_start_r    = Signal()
        prep_cfg_ok_r   = Signal(reset_less=True)
        prep_addr_ovf_r = Signal(reset_less=True)
        prep_mux_sel_r  = Signal(self.dma_mux.sel_next.nbits, reset_less=True)
        prep_words_r    = [Signal(32, name=f"prep_w{i}", reset_less=True) for i in range(16)]
        launch_go       = Signal()
        launch_go.attr.add(("max_fanout", "32"))
        active_pw_op    = Signal()
        active_dma_ops  = Signal()
        active_norm_op  = Signal()
        run_is_gemm        = Signal(reset_less=True)
        run_is_dense_gemm  = Signal(reset_less=True)
        run_is_bmm         = Signal(reset_less=True)
        run_is_mat         = Signal(reset_less=True)
        run_is_trans       = Signal(reset_less=True)
        run_is_sp_reduce   = Signal(reset_less=True)
        run_is_gemm_im2col = Signal(reset_less=True)
        run_is_add         = Signal(reset_less=True)
        run_is_mul         = Signal(reset_less=True)
        run_is_lut         = Signal(reset_less=True)
        run_is_pw          = Signal(reset_less=True)
        run_in_u8          = Signal(reset_less=True)
        run_w_u8           = Signal(reset_less=True)
        run_out_u8         = Signal(reset_less=True)
        run_out_is_i32     = Signal(reset_less=True)
        run_w_4b           = Signal(reset_less=True)
        run_w_u4           = Signal(reset_less=True)
        run_grp_quant      = Signal(reset_less=True)
        run_grp_shift      = Signal(4, reset_less=True)
        run_accum_init     = Signal(reset_less=True)
        run_accum_out      = Signal(reset_less=True)
        run_per_channel    = Signal(reset_less=True)
        run_fused_lut      = Signal(reset_less=True)
        run_asym_w_zp      = Signal(reset_less=True)
        run_pool_bypass    = Signal(reset_less=True)
        run_can_reuse_epi  = Signal(reset_less=True)
        run_can_reuse_lut  = Signal(reset_less=True)
        run_sp_cache_reset = Signal(reset_less=True)
        run_effm            = Signal(effm_bits, reset_less=True)
        run_in_base         = Signal(addr_bits, reset_less=True)
        run_weight_base     = Signal(addr_bits, reset_less=True)
        run_epi_base        = Signal(addr_bits, reset_less=True)
        run_out_base        = Signal(addr_bits, reset_less=True)
        run_lut_base        = Signal(addr_bits, reset_less=True)
        run_in_onchip       = Signal(reset_less=True)
        run_weight_onchip   = Signal(reset_less=True)
        run_epi_onchip      = Signal(reset_less=True)
        run_out_onchip      = Signal(reset_less=True)
        run_lut_onchip      = Signal(reset_less=True)
        run_in_row_stride   = Signal(32, reset_less=True)
        run_out_row_stride  = Signal(32, reset_less=True)
        run_k_len           = Signal(32, reset_less=True)
        run_in2_stride      = Signal(32, reset_less=True)
        run_zp_i16          = Signal((16, True), reset_less=True)
        run_cmin_i16        = Signal((16, True), reset_less=True)
        run_cmax_i16        = Signal((16, True), reset_less=True)
        run_pad_zp_cfg      = Signal(32, reset_less=True)
        run_spatial_cfg     = Signal(32, reset_less=True)
        run_tile_blocked_in = Signal(reset_less=True)
        use_cmdq_perf       = Signal()

        # Active Tile Configuration Signals (muxed between `CommandRing` and direct CSRs).
        cmdq_sel            = Signal()
        eff_accum_init      = Signal()
        eff_accum_out       = Signal()
        eff_per_channel     = Signal()
        eff_op_mode         = Signal(5)
        eff_in_dtype        = Signal(4)
        eff_w_dtype         = Signal(4)
        eff_m_valid         = Signal(8)
        eff_out_dtype       = Signal(4)
        eff_fused_lut       = Signal()
        eff_asym_w_zp       = Signal()
        eff_modifier_flag   = Signal()
        eff_spatial_im2col  = Signal()
        eff_in_base         = Signal(32)
        eff_weight_base     = Signal(32)
        eff_epi_base        = Signal(32)
        eff_out_base        = Signal(32)
        eff_in_row_stride   = Signal(32)
        eff_out_row_stride  = Signal(32)
        eff_k_len           = Signal(32)
        eff_out_zp          = Signal(8)
        eff_clamp_min       = Signal(8)
        eff_clamp_max       = Signal(8)
        eff_reuse_epi       = Signal()
        eff_sp_cache_reset  = Signal()
        eff_tile_blocked_in = Signal()
        eff_reuse_lut       = Signal()
        eff_win_hi4         = Signal(4)
        eff_in2_base        = Signal(32)
        eff_in2_stride      = Signal(32)
        eff_spatial_cfg     = Signal(32)
        eff_window_cfg      = Signal(32)
        eff_pad_zp_cfg      = Signal(32)
        eff_tile_coord      = Signal(32)
        eff_addr_space_cfg  = Signal(32)

        eff_in_space        = Signal(3)
        eff_weight_space    = Signal(3)
        eff_epi_space       = Signal(3)
        eff_out_space       = Signal(3)
        eff_in2_space       = Signal(3)
        eff_lut_space       = Signal(3)
        eff_desc_opcode     = Signal(4)

        cw         = self.cmd_ring.active_words
        csr_flags  = Signal(32)
        csr_quant  = Signal(32)
        raw_words  = [Signal(32, name=f"raw_cfg_w{i}") for i in range(16)]
        csr_w_srcs = [
            csr_flags,
            self.in_base.storage,
            self.weight_base.storage,
            self.epi_base.storage,
            self.out_base.storage,
            self.in_row_stride.storage,
            self.out_row_stride.storage,
            self.k_len.storage,
            csr_quant,
            self.in2_base.storage,
            self.in2_stride.storage,
            self.spatial_cfg.storage,
            self.window_cfg.storage,
            self.pad_zp_cfg.storage,
            self.tile_coord.storage,
            self.addr_space_cfg.storage,
        ]
        self.comb += [
            cmdq_sel.eq(self.cmd_ring.active),
            csr_flags.eq(pack_engine_flags_expr(self.flags)),
            csr_quant.eq(pack_engine_quant_expr(self.quant_cfg)),
            *[raw_words[i].eq(Mux(cmdq_sel, cw[i], csr_w_srcs[i])) for i in range(16)],
        ]
        ew = [Signal(32, name=f"eff_w{i}") for i in range(16)]
        self.comb += [
            *[ew[i].eq(Mux(busy_reg, prep_words_r[i], raw_words[i])) for i in range(16)],
            eff_accum_init.eq(ew[0][0]),
            eff_accum_out.eq(ew[0][1]),
            eff_per_channel.eq(ew[0][2]),
            eff_op_mode.eq(ew[0][3:8]),
            eff_in_dtype.eq(ew[0][8:12]),
            eff_w_dtype.eq(ew[0][12:16]),
            eff_m_valid.eq(ew[0][16:24]),
            eff_out_dtype.eq(ew[0][24:28]),
            eff_fused_lut.eq(ew[0][28]),
            eff_asym_w_zp.eq(ew[0][29]),
            eff_modifier_flag.eq(ew[0][30]),
            eff_spatial_im2col.eq(ew[0][31]),
            eff_in_base.eq(ew[1]),
            eff_weight_base.eq(ew[2]),
            eff_epi_base.eq(ew[3]),
            eff_out_base.eq(ew[4]),
            eff_in_row_stride.eq(ew[5]),
            eff_out_row_stride.eq(ew[6]),
            eff_k_len.eq(ew[7]),
            eff_out_zp.eq(ew[8][0:8]),
            eff_clamp_min.eq(ew[8][8:16]),
            eff_clamp_max.eq(ew[8][16:24]),
            eff_reuse_epi.eq(ew[8][24]),
            eff_sp_cache_reset.eq(ew[8][25]),
            eff_tile_blocked_in.eq(ew[8][26]),
            eff_reuse_lut.eq(ew[8][27]),
            eff_win_hi4.eq(ew[8][28:32]),
            eff_in2_base.eq(ew[9]),
            eff_in2_stride.eq(ew[10]),
            eff_spatial_cfg.eq(ew[11]),
            eff_window_cfg.eq(ew[12]),
            eff_pad_zp_cfg.eq(ew[13]),
            eff_tile_coord.eq(ew[14]),
            eff_addr_space_cfg.eq(ew[15]),
            eff_in_space.eq(eff_addr_space_cfg[0:3]),
            eff_weight_space.eq(eff_addr_space_cfg[3:6]),
            eff_epi_space.eq(eff_addr_space_cfg[6:9]),
            eff_out_space.eq(eff_addr_space_cfg[9:12]),
            eff_in2_space.eq(eff_addr_space_cfg[12:15]),
            eff_lut_space.eq(eff_addr_space_cfg[15:18]),
            eff_desc_opcode.eq(eff_addr_space_cfg[28:32]),
        ]

        tile_rst         = Signal()
        abort_dma_tile   = Signal()
        abort_cfg_tile   = Signal()
        abort_tile       = Signal()
        abort_cmdq_fetch = Signal()
        self.comb += [
            tile_rst.eq(self.ctrl.fields.soft_reset | self.cmdq_abort_i),
            self.dma_mux.reset.eq(tile_rst | abort_tile),
            self.dma_mux.abort.eq(tile_rst | abort_tile),
            self.dma_mux.connect_client(0, main_rd_cmd, main_rd_data, main_wr_cmd, main_wr_data),
            *mux_dma_cmd_2to1(self.rd_cmd, self.cmd_ring.fetching, self.cmd_ring.rd_cmd, self.dma_mux.rd_cmd),
            self.cmd_ring.rd_data.valid.eq(self.cmd_ring.fetching & self.rd_data.valid),
            self.cmd_ring.rd_data.first.eq(self.rd_data.first),
            self.cmd_ring.rd_data.last.eq(self.rd_data.last),
            self.cmd_ring.rd_data.data.eq(self.rd_data.data),
            self.dma_mux.rd_data.valid.eq(~self.cmd_ring.fetching & self.rd_data.valid),
            self.dma_mux.rd_data.first.eq(self.rd_data.first),
            self.dma_mux.rd_data.last.eq(self.rd_data.last),
            self.dma_mux.rd_data.data.eq(self.rd_data.data),
            self.rd_data.ready.eq(
                Mux(
                    self.dma_draining,
                    Constant(1, 1),
                    Mux(self.cmd_ring.fetching, self.cmd_ring.rd_data.ready, self.dma_mux.rd_data.ready),
                )
            ),
            self.dma_mux.wr_cmd.connect(self.wr_cmd),
            self.dma_mux.wr_data.connect(self.wr_data),
        ]

        self.comb += [
            wr_data_up.connect(wr_data_skid.sink),
            wr_data_skid.source.connect(main_wr_data),
        ]

        if has_pointwise:
            self.comb += [
                *mux_dma_cmd_2to1(base_rd_cmd, self.pointwise.ld_busy, self.pointwise.rd_cmd, ld_rd_cmd),
                *mux_dma_cmd_2to1(cp_wr_cmd, active_pw_op, self.pointwise.wr_cmd, gemm_wr_cmd),
            ]
        else:
            self.comb += [
                ld_rd_cmd.connect(base_rd_cmd),
                gemm_wr_cmd.connect(cp_wr_cmd),
            ]

        sp_rd_cmd_active = Signal()
        tr_rd_cmd_active = Signal()
        if has_spatial2d:
            self.comb += [
                sp_rd_cmd_active.eq(self.spatial2d.busy),
                self.spatial2d.rd_data_valid.eq(main_rd_data.valid),
                self.spatial2d.rd_data_data.eq(main_rd_data.data),
            ]
        else:
            self.comb += sp_rd_cmd_active.eq(0)

        if has_transformer:
            tr_wr_active = Signal()
            self.comb += [
                tr_rd_cmd_active.eq(self.transpose.busy),
                tr_wr_active.eq(busy_reg & run_is_trans),
                self.transpose.rd_data_valid.eq(main_rd_data.valid),
                self.transpose.rd_data_data.eq(main_rd_data.data),
                *mux_dma_cmd_2to1(main_wr_cmd, tr_wr_active, self.transpose.wr_cmd, cp_wr_cmd),
                *mux_dma_wr_data_2to1(wr_data_up, tr_wr_active, self.transpose.wr_data, cp_wr_data),
            ]
        else:
            self.comb += [
                tr_rd_cmd_active.eq(0),
                cp_wr_cmd.connect(main_wr_cmd),
                cp_wr_data.connect(wr_data_up),
            ]

        if has_spatial2d and has_transformer:
            self.comb += mux_dma_cmd_3to1(
                main_rd_cmd,
                sp_rd_cmd_active, self.spatial2d.rd_cmd,
                tr_rd_cmd_active, self.transpose.rd_cmd,
                base_rd_cmd,
            )
        elif has_spatial2d:
            self.comb += mux_dma_cmd_2to1(main_rd_cmd, sp_rd_cmd_active, self.spatial2d.rd_cmd, base_rd_cmd)
        elif has_transformer:
            self.comb += mux_dma_cmd_2to1(main_rd_cmd, tr_rd_cmd_active, self.transpose.rd_cmd, base_rd_cmd)
        else:
            self.comb += base_rd_cmd.connect(main_rd_cmd)

        # Mode Decode & Sub-Engine Wiring ----------------------------------------------------------
        dma_err_r      = Signal()
        cfg_err_r      = Signal()
        op_mode        = Signal(5)
        is_gemm        = Signal()
        is_bmm_op      = Signal()
        is_mat_op      = Signal()
        is_trans_op    = Signal()
        is_norm_op     = Signal()
        is_dw_op       = Signal()
        is_maxp_op     = Signal()
        is_avgp_op     = Signal()
        is_sp_reduce   = Signal()
        is_gemm_im2col = Signal()
        in_is_u8       = Signal()
        w_is_u8        = Signal()
        out_is_u8      = Signal()
        out_is_i32     = Signal()
        w_is_i4        = Signal()
        w_is_u4        = Signal()
        w_is_4b        = Signal()
        is_grp_quant   = Signal()
        grp_shift_cfg  = Signal(4)
        is_add_op      = Signal()
        is_mul_op      = Signal()
        is_lut_op      = Signal()
        is_pw_op       = Signal()
        is_dma_op      = Signal()

        dtype_ok      = Signal()
        m_ok          = Signal()
        eff_m         = Signal(effm_bits)
        start_effm    = Signal(effm_bits)
        ld_active_reg = Signal()

        # 64-Bit `BASE_REG[0..7]` Relocation (CSR + `OP_SET_BASE`), Readback & Cache Invalidation --
        base_regs_phys = [Signal(addr_bits, name=f"base_reg_phys_s{s}") for s in range(7)]
        base_hi_oob    = [Signal(           name=f"base_hi_oob_s{s}")   for s in range(7)]
        any_base_chg   = Signal()
        base_cache_inv = Signal()
        base_chg_terms = []

        for s_idx, (lo_csr, hi_csr) in enumerate(self.base_reg_pairs):
            half_specs = (
                (0, lo_csr, self.cmd_ring.op_set_base_lo, self.eff_base_lo_o[s_idx]),
                (1, hi_csr, self.cmd_ring.op_set_base_hi, self.eff_base_hi_o[s_idx]),
            )
            for half_i, csr_obj, op_val_sig, eff_out_sig in half_specs:
                k            = 2 * s_idx + half_i
                npu_val      = Signal(32, name=f"bnpu_val_k{k}")
                cdc_we_k     = Signal(    name=f"bcdc_we_k{k}")
                half_csr_chg = Signal(    name=f"bcsr_chg_k{k}")
                eff_half     = Signal(32, name=f"beff_half_k{k}")
                base_chg_terms.append(half_csr_chg)

                if cdc_mode:
                    self.comb += [
                        cdc_we_k.eq(self.cdc_csr_base_we_i & (self.cdc_csr_base_idx_i == k)),
                        half_csr_chg.eq(cdc_we_k),
                        eff_half.eq(Mux(cdc_we_k, self.cdc_csr_base_dat_i, npu_val)),
                        eff_out_sig.eq(eff_half),
                        csr_obj.dev_rd_data.eq(eff_half),
                    ]
                    self.sync += [
                        If(self.cmd_ring.op_set_base_we & (self.cmd_ring.op_set_base_space == s_idx),
                            npu_val.eq(op_val_sig),
                        ).Elif(cdc_we_k,
                            npu_val.eq(self.cdc_csr_base_dat_i),
                        ),
                    ]
                else:
                    prev_csr  = Signal(32, name=f"prev_bcsr_k{k}")
                    ovr_en    = Signal(    name=f"bovr_en_k{k}")
                    ovr_val   = Signal(32, name=f"bovr_val_k{k}")
                    local_chg = Signal(    name=f"blocal_chg_k{k}")

                    self.comb += [
                        local_chg.eq(csr_obj.re | (csr_obj.storage != prev_csr)),
                        cdc_we_k.eq(self.cdc_csr_base_we_i & (self.cdc_csr_base_idx_i == k)),
                        half_csr_chg.eq(Mux(self.cdc_mode_i, cdc_we_k, local_chg)),
                        eff_half.eq(
                            Mux(
                                self.cdc_mode_i,
                                Mux(cdc_we_k, self.cdc_csr_base_dat_i, npu_val),
                                Mux(ovr_en & ~local_chg, ovr_val, csr_obj.storage),
                            )
                        ),
                        eff_out_sig.eq(eff_half),
                        csr_obj.dev_rd_data.eq(eff_half),
                    ]
                    self.sync += [
                        prev_csr.eq(csr_obj.storage),
                        If(self.cmd_ring.op_set_base_we & (self.cmd_ring.op_set_base_space == s_idx),
                            ovr_en.eq(1),
                            ovr_val.eq(op_val_sig),
                            npu_val.eq(op_val_sig),
                        ).Elif(self.cdc_mode_i,
                            If(cdc_we_k,
                                npu_val.eq(self.cdc_csr_base_dat_i),
                            ),
                        ).Elif(local_chg,
                            ovr_en.eq(0),
                        ),
                    ]
            if s_idx < 7:
                full_64 = Signal(64, name=f"base_reg64_s{s_idx}")
                self.comb += [
                    full_64.eq(Cat(self.eff_base_lo_o[s_idx], self.eff_base_hi_o[s_idx])),
                    base_regs_phys[s_idx].eq(full_64[:addr_bits]),
                    base_hi_oob[s_idx].eq((full_64[addr_bits:64] != 0) if addr_bits < 64 else Constant(0, 1)),
                ]

        any_chg_expr = Constant(0, 1)
        for term in base_chg_terms:
            any_chg_expr = any_chg_expr | term
        self.comb += [
            any_base_chg.eq(any_chg_expr),
            base_cache_inv.eq(self.cmd_ring.op_set_base_we | any_base_chg | tile_rst),
            self.op_base_ev_we_o.eq(self.cmd_ring.op_set_base_we),
            self.op_base_ev_space_o.eq(self.cmd_ring.op_set_base_space),
            self.op_base_ev_lo_o.eq(self.cmd_ring.op_set_base_lo),
            self.op_base_ev_hi_o.eq(self.cmd_ring.op_set_base_hi),
        ]
        self.sync += If(self.cmd_ring.op_set_base_we,
            self.op_base_gen_o.eq(self.op_base_gen_o + 1),
        )

        def _build_ptr_relocator(tag: str, raw_off32, space3, ptr_used):
            """Relocate 32-bit `raw_off32` into `(addr_bits, onchip, ovf)` using `BASE_REG[0..6]`."""
            rel_addr   = Signal(addr_bits, name=f"rel_{tag}_addr")
            rel_onchip = Signal(           name=f"rel_{tag}_onchip")
            rel_ovf    = Signal(           name=f"rel_{tag}_ovf")
            sel_base   = Signal(addr_bits, name=f"rel_{tag}_base")
            sel_hi_oob = Signal(           name=f"rel_{tag}_hi_oob")
            raw_ext    = Signal(addr_bits + 1, name=f"rel_{tag}_off_ext")
            base_ext   = Signal(addr_bits + 1, name=f"rel_{tag}_base_ext")
            sum_ext    = Signal(addr_bits + 1, name=f"rel_{tag}_sum")
            is_onchip  = Signal(           name=f"rel_{tag}_is_onchip")
            pad_hi_len = addr_bits - 32

            base_cases = {
                s: [
                    sel_base.eq(base_regs_phys[s]),
                    sel_hi_oob.eq(base_hi_oob[s]),
                ]
                for s in range(7)
            }
            base_cases["default"] = [
                sel_base.eq(0),
                sel_hi_oob.eq(0),
            ]

            raw_padded = Cat(raw_off32, Constant(0, pad_hi_len)) if pad_hi_len > 0 else raw_off32

            self.comb += [
                Case(space3, base_cases),
                is_onchip.eq(space3 == int(AddrSpaceID.ONCHIP)),
                raw_ext.eq(Cat(raw_padded, Constant(0, 1))),
                base_ext.eq(Cat(sel_base, Constant(0, 1))),
                sum_ext.eq(base_ext + raw_ext),
                If(~ptr_used,
                    rel_addr.eq(raw_padded),
                    rel_onchip.eq(0),
                    rel_ovf.eq(0),
                ).Elif(is_onchip,
                    rel_addr.eq(raw_padded),
                    rel_onchip.eq(1),
                    rel_ovf.eq(0),
                ).Else(
                    rel_addr.eq(sum_ext[:addr_bits]),
                    rel_onchip.eq(0),
                    rel_ovf.eq(sum_ext[addr_bits] | sel_hi_oob),
                ),
            ]
            return rel_addr, rel_onchip, rel_ovf

        in_ptr_used  = Signal()
        w_ptr_used   = Signal()
        epi_ptr_used = Signal()
        out_ptr_used = Signal()
        in2_ptr_used = Signal()
        lut_ptr_used = Signal()
        pool_byp_pre = Signal()

        rel_in_base,  rel_in_onchip,  in_ovf  = _build_ptr_relocator("in",  eff_in_base,     eff_in_space,     in_ptr_used)
        rel_w_base,   rel_w_onchip,   w_ovf   = _build_ptr_relocator("w",   eff_weight_base, eff_weight_space, w_ptr_used)
        rel_epi_base, rel_epi_onchip, epi_ovf = _build_ptr_relocator("epi", eff_epi_base,    eff_epi_space,    epi_ptr_used)
        rel_out_base, rel_out_onchip, out_ovf = _build_ptr_relocator("out", eff_out_base,    eff_out_space,    out_ptr_used)
        rel_in2_base, rel_in2_onchip, in2_ovf = _build_ptr_relocator("in2", eff_in2_base,    eff_in2_space,    in2_ptr_used)
        rel_lut_base, rel_lut_onchip, lut_ovf = _build_ptr_relocator("lut", eff_in2_stride,  eff_lut_space,    lut_ptr_used)

        addr_ovf_err = Signal()
        self.comb += [
            op_mode.eq(eff_op_mode),
            is_gemm.eq(op_mode == int(HWOpMode.GEMM)),
            is_mat_op.eq(is_gemm | is_bmm_op),
            out_is_i32.eq((eff_out_dtype == int(DType.INT32)) if has_out_i32 else 0),
            in_ptr_used.eq(~(is_dma_op & (eff_window_cfg[0:8] == int(DMAOpSubMode.FILL_CONST)))),
            w_ptr_used.eq(is_gemm | is_dw_op | (is_bmm_op & eff_fused_lut)),
            epi_ptr_used.eq(
                ((is_mat_op | is_sp_reduce) & eff_accum_out & ~pool_byp_pre & ~(is_gemm & out_is_i32)) |
                is_add_op | is_mul_op | is_norm_op
            ),
            out_ptr_used.eq(((is_mat_op | is_sp_reduce) & eff_accum_out) | is_pw_op | is_dma_op | is_trans_op | is_norm_op),
            in2_ptr_used.eq(
                is_add_op | is_mul_op | is_bmm_op |
                (is_dma_op & (eff_window_cfg[0:8] == int(DMAOpSubMode.GATHER_ROWS)))
            ),
            lut_ptr_used.eq(is_lut_op | (eff_fused_lut & ~(is_add_op | is_mul_op | is_bmm_op))),
            addr_ovf_err.eq(in_ovf | w_ovf | epi_ovf | out_ovf | in2_ovf | lut_ovf),
            *drive_readonly_cap_csrs(self, cfg, cmdq_depth=cmdq_depth),
            self.soft_reset.eq(self.ctrl.fields.soft_reset),
            self.dma_timeout_limit.eq(self.dma_timeout_cycles.storage),
            self.dma_abort.eq(self.cmdq_abort_i | abort_tile | abort_cmdq_fetch),
            self.pe.reset.eq(tile_rst | abort_tile),
        ]

        if has_spatial2d:
            self.comb += [
                is_dw_op.eq(op_mode == int(HWOpMode.DW_CONV)),
                is_maxp_op.eq(op_mode == int(HWOpMode.MAXPOOL)),
                is_avgp_op.eq(op_mode == int(HWOpMode.AVGPOOL)),
                is_sp_reduce.eq(is_dw_op | is_maxp_op | is_avgp_op),
                is_gemm_im2col.eq(is_gemm & eff_spatial_im2col),
                self.spatial2d.reset.eq(tile_rst | abort_tile),
                self.spatial2d.op_mode.eq(op_mode),
                self.spatial2d.spatial_im2col.eq(eff_spatial_im2col),
                self.spatial2d.accum_init.eq(eff_accum_init),
                self.spatial2d.asym_w_zp.eq(eff_asym_w_zp),
                self.spatial2d.in_is_u8.eq(in_is_u8),
                self.spatial2d.w_is_u8.eq(w_is_u8),
                self.spatial2d.out_is_u8.eq(out_is_u8),
                self.spatial2d.in_base.eq(rel_in_base),
                self.spatial2d.weight_base.eq(rel_w_base),
                self.spatial2d.in_onchip.eq(rel_in_onchip),
                self.spatial2d.weight_onchip.eq(rel_w_onchip),
                self.spatial2d.in_row_stride.eq(eff_in_row_stride),
                self.spatial2d.k_len.eq(eff_k_len),
                self.spatial2d.in2_base.eq(eff_in2_base),
                self.spatial2d.out_w_cfg.eq(eff_tile_coord[16:32]),
                self.spatial2d.oh_start_cfg.eq(eff_tile_coord[0:16]),
                self.spatial2d.ow_start_cfg.eq(eff_in2_base[16:32]),
                self.spatial2d.spatial_cfg.eq(eff_spatial_cfg),
                self.spatial2d.window_cfg.eq(eff_window_cfg),
                self.spatial2d.win_hi4.eq(eff_win_hi4),
                self.spatial2d.pad_zp_cfg.eq(eff_pad_zp_cfg),
                self.spatial2d.dma_err.eq(dma_err_r),
                self.spatial2d.eff_m.eq(eff_m),
                self.spatial2d.dw_wzp_vec.eq(self.epi_buf.dw_wzp_vec),
            ]
        else:
            self.comb += [
                is_dw_op.eq(0),
                is_maxp_op.eq(0),
                is_avgp_op.eq(0),
                is_sp_reduce.eq(0),
                is_gemm_im2col.eq(0),
            ]

        if has_pointwise:
            self.comb += [
                in_is_u8.eq(eff_in_dtype == int(DType.UINT8)),
                w_is_u8.eq(eff_w_dtype == int(DType.UINT8)),
                out_is_u8.eq(eff_out_dtype == int(DType.UINT8)),
                is_add_op.eq(op_mode == int(HWOpMode.ELEMWISE_ADD)),
                is_mul_op.eq(op_mode == int(HWOpMode.ELEMWISE_MUL)),
                is_lut_op.eq(op_mode == int(HWOpMode.LUT_ACT)),
                is_pw_op.eq(is_add_op | is_mul_op | is_lut_op),
                is_dma_op.eq(op_mode == int(HWOpMode.DMA_2D_OP)),

                self.pointwise.soft_reset.eq(tile_rst),
                self.pointwise.abort.eq(abort_tile),
                self.pointwise.main_ld_busy.eq(ld_active_reg),
                self.pointwise.rd_data_valid.eq(main_rd_data.valid),
                self.pointwise.rd_data_bits.eq(main_rd_data.data),
                self.pointwise.wr_data_ready.eq(cp_wr_data.ready),
                self.pointwise.wr_done.eq(wr_done_safe),
                self.pointwise.dma_err.eq(dma_err_r),
                self.pointwise.op_mode.eq(op_mode),
                self.pointwise.dtype_ok.eq(dtype_ok),
                self.pointwise.in_is_u8.eq(in_is_u8),
                self.pointwise.w_is_u8.eq(w_is_u8),
                self.pointwise.broadcast_in2.eq(eff_modifier_flag),
                self.pointwise.spatial_im2col.eq(eff_spatial_im2col),
                self.pointwise.m_ok.eq(m_ok),
                self.pointwise.start_effm.eq(start_effm),
                self.pointwise.in_base.eq(rel_in_base),
                self.pointwise.in2_base.eq(rel_in2_base),
                self.pointwise.out_base.eq(rel_out_base),
                self.pointwise.in_onchip.eq(rel_in_onchip),
                self.pointwise.in2_onchip.eq(rel_in2_onchip),
                self.pointwise.out_onchip.eq(rel_out_onchip),
                self.pointwise.in_row_stride.eq(eff_in_row_stride),
                self.pointwise.in2_stride.eq(eff_in2_stride),
                self.pointwise.out_row_stride.eq(eff_out_row_stride),
                self.pointwise.row_bytes.eq(eff_k_len),
                self.pointwise.spatial_cfg.eq(eff_spatial_cfg),
                self.pointwise.pad_zp_cfg.eq(eff_pad_zp_cfg),
                self.pointwise.ch0_bias.eq(self.epi_buf.ch0_bias),
                self.pointwise.ch0_mult.eq(self.epi_buf.ch0_mult),
                self.pointwise.ch0_shift.eq(self.epi_buf.ch0_shift),
                self.pointwise.ch1_bias.eq(self.epi_buf.ch1_bias),
                self.pointwise.ch1_mult.eq(self.epi_buf.ch1_mult),
                self.pointwise.ch1_shift.eq(self.epi_buf.ch1_shift),

                self.dma_ops.reset.eq(tile_rst | abort_tile),
                self.dma_mux.connect_subengine(dma_ops_mux_idx, self.dma_ops),
                self.dma_ops.wr_done.eq(wr_done_safe),
                self.dma_ops.dma_err.eq(dma_err_r),
                self.dma_ops.in_base.eq(rel_in_base),
                self.dma_ops.idx_base.eq(rel_in2_base),
                self.dma_ops.out_base.eq(rel_out_base),
                self.dma_ops.in_onchip.eq(rel_in_onchip),
                self.dma_ops.idx_onchip.eq(rel_in2_onchip),
                self.dma_ops.out_onchip.eq(rel_out_onchip),
                self.dma_ops.in_row_stride.eq(eff_in_row_stride),
                self.dma_ops.out_row_stride.eq(eff_out_row_stride),
                self.dma_ops.row_bytes.eq(eff_k_len),
                self.dma_ops.spatial_cfg.eq(eff_spatial_cfg),
                self.dma_ops.window_cfg.eq(eff_window_cfg),
                self.dma_ops.vocab_rows.eq(eff_tile_coord),
                self.dma_ops.fill_byte.eq(eff_pad_zp_cfg[0:8]),
                self.dma_ops.m_valid.eq(eff_m_valid),
            ]
        else:
            self.comb += [
                in_is_u8.eq(0),
                w_is_u8.eq(0),
                out_is_u8.eq(0),
                is_add_op.eq(0),
                is_mul_op.eq(0),
                is_lut_op.eq(0),
                is_pw_op.eq(0),
                is_dma_op.eq(0),
            ]

        if has_transformer:
            self.comb += [
                is_trans_op.eq(op_mode == int(HWOpMode.TRANSPOSE_2D)),
                is_bmm_op.eq(op_mode == int(HWOpMode.BMM_DYN)),
                is_norm_op.eq(
                    (op_mode == int(HWOpMode.LAYERNORM)) |
                    (op_mode == int(HWOpMode.RMSNORM)) |
                    (op_mode == int(HWOpMode.ROW_SOFTMAX))
                ),

                self.transpose.reset.eq(tile_rst | abort_tile),
                self.transpose.modifier_flag.eq(eff_modifier_flag),
                self.transpose.w_is_u8.eq(w_is_u8),
                self.transpose.in_base.eq(rel_in_base),
                self.transpose.out_base.eq(rel_out_base),
                self.transpose.in_row_stride.eq(eff_in_row_stride),
                self.transpose.out_row_stride.eq(eff_out_row_stride),
                self.transpose.in2_base.eq(rel_in2_base),
                self.transpose.in2_stride.eq(eff_in2_stride),
                self.transpose.in_onchip.eq(rel_in_onchip),
                self.transpose.out_onchip.eq(rel_out_onchip),
                self.transpose.in2_onchip.eq(rel_in2_onchip),
                self.transpose.k_len.eq(eff_k_len),
                self.transpose.spatial_cfg.eq(eff_spatial_cfg),
                self.transpose.pad_zp_cfg.eq(eff_pad_zp_cfg),
                self.transpose.tile_coord.eq(eff_tile_coord),
                self.transpose.dma_err.eq(dma_err_r),
                self.transpose.eff_m.eq(Mux(busy_reg, run_effm, start_effm)),
                self.transpose.m_ok.eq(m_ok),

                self.norm_reduce.reset.eq(tile_rst | abort_tile),
                self.dma_mux.connect_subengine(norm_mux_idx, self.norm_reduce),
                self.norm_reduce.wr_done.eq(wr_done_safe),
                self.norm_reduce.dma_err.eq(dma_err_r),
                self.norm_reduce.op_mode.eq(op_mode),
                self.norm_reduce.per_channel.eq(eff_per_channel),
                self.norm_reduce.in_is_u8.eq(in_is_u8),
                self.norm_reduce.out_is_u8.eq(out_is_u8),
                self.norm_reduce.m_valid.eq(eff_m_valid),
                self.norm_reduce.in_base.eq(rel_in_base),
                self.norm_reduce.epi_base.eq(rel_epi_base),
                self.norm_reduce.out_base.eq(rel_out_base),
                self.norm_reduce.in_onchip.eq(rel_in_onchip),
                self.norm_reduce.epi_onchip.eq(rel_epi_onchip),
                self.norm_reduce.out_onchip.eq(rel_out_onchip),
                self.norm_reduce.in_row_stride.eq(eff_in_row_stride),
                self.norm_reduce.out_row_stride.eq(eff_out_row_stride),
                self.norm_reduce.row_bytes.eq(eff_k_len),
                self.norm_reduce.spatial_cfg.eq(eff_spatial_cfg),
                self.norm_reduce.window_cfg.eq(eff_window_cfg),
                self.norm_reduce.tile_coord.eq(eff_tile_coord),
                self.norm_reduce.in_zp_raw.eq(eff_pad_zp_cfg[0:8]),
                self.norm_reduce.out_zp_raw.eq(eff_out_zp),
                self.norm_reduce.clamp_min_raw.eq(eff_clamp_min),
                self.norm_reduce.clamp_max_raw.eq(eff_clamp_max),
            ]
        else:
            self.comb += [
                is_trans_op.eq(0),
                is_bmm_op.eq(0),
                is_norm_op.eq(0),
            ]

        if has_lowbit:
            self.comb += [
                w_is_i4.eq(eff_w_dtype == int(DType.INT4)),
                w_is_u4.eq(eff_w_dtype == int(DType.UINT4)),
                w_is_4b.eq(is_gemm & (w_is_i4 | w_is_u4)),
                is_grp_quant.eq(w_is_4b & eff_modifier_flag),
                grp_shift_cfg.eq(eff_window_cfg[4:8]),
                self.unpack.reset.eq(tile_rst | abort_tile),
            ]
        else:
            self.comb += [
                w_is_i4.eq(0),
                w_is_u4.eq(0),
                w_is_4b.eq(0),
                is_grp_quant.eq(0),
                grp_shift_cfg.eq(0),
            ]

        # Sign-extend 8-bit `quant_cfg` fields (XORing with `0x80` when `out_dtype == UINT8`).
        zp_raw   = Signal(8)
        cmin_raw = Signal(8)
        cmax_raw = Signal(8)
        zp_i8    = Signal((8, True))
        cmin_i8  = Signal((8, True))
        cmax_i8  = Signal((8, True))
        zp_i16   = Signal((16, True))
        cmin_i16 = Signal((16, True))
        cmax_i16 = Signal((16, True))
        self.comb += [
            zp_raw.eq(Mux(out_is_u8, eff_out_zp ^ 0x80, eff_out_zp)),
            cmin_raw.eq(Mux(out_is_u8, eff_clamp_min ^ 0x80, eff_clamp_min)),
            cmax_raw.eq(Mux(out_is_u8, eff_clamp_max ^ 0x80, eff_clamp_max)),
            zp_i8.eq(zp_raw),
            cmin_i8.eq(cmin_raw),
            cmax_i8.eq(cmax_raw),
            zp_i16.eq(Cat(zp_i8, Replicate(zp_i8[7], 8))),
            cmin_i16.eq(Cat(cmin_i8, Replicate(cmin_i8[7], 8))),
            cmax_i16.eq(Cat(cmax_i8, Replicate(cmax_i8[7], 8))),
        ]
        for epi_u in self.epilogues:
            self.comb += [
                epi_u.reset.eq(tile_rst | abort_tile),
                epi_u.zp_out.eq(run_zp_i16),
                epi_u.clamp_min.eq(run_cmin_i16),
                epi_u.clamp_max.eq(run_cmax_i16),
                epi_u.pair_add.eq(run_is_add),
            ]

        # Buffer Wrapper, Stage-0 Pre-PE Register & PE/Accumulator Datapath Wiring -----------------
        act_row_words    = self.act_buf.act_row_words
        act_total_words  = self.act_buf.act_total_words
        act_addr_bits    = self.act_buf.act_addr_bits
        w_total_words    = self.w_buf.w_total_words
        beats_per_wstep  = self.w_buf.beats_per_wstep
        w_bank_addr_bits = self.w_buf.w_bank_addr_bits
        w_bank_sel_bits  = self.w_buf.w_bank_sel_bits
        grp_hdr_bytes    = self.w_buf.grp_hdr_bytes
        grp_hdr_beats    = self.w_buf.grp_hdr_beats

        done_reg        = Signal()
        dma_err_reg     = Signal()
        cfg_err_reg     = Signal()
        dma_timeout_reg = Signal()
        perf_cyc_reg    = Signal(32)
        perf_stall_reg  = Signal(32)
        self.total_busy_cycles_lo = Signal(32, name="total_busy_cycles_lo")
        self.total_busy_cycles_hi = Signal(32, name="total_busy_cycles_hi")
        self.total_stall_cycles_lo = Signal(32, name="total_stall_cycles_lo")
        self.total_stall_cycles_hi = Signal(32, name="total_stall_cycles_hi")
        direct_perf_inc = Signal()
        direct_stall_inc = Signal()
        total_busy_inc = Signal()
        total_stall_inc = Signal()
        act_words_eff  = Signal(max(1, bits_for(act_total_words)))

        slot_bits        = self.slot_tracker.slot_bits
        legacy_set_buf   = Signal()
        clr_buf          = Signal()
        sp_reduce_rdy    = Signal()
        set_sp_reduce    = Signal()
        trans_done_rdy   = Signal()
        set_trans_done   = Signal()

        ld_k_rem       = Signal(32)
        ld_kt_idx      = Signal(24)
        ld_act_off     = Signal(32)
        ld_act_dma_off = Signal(32)
        ld_act_step    = Signal(32)
        ld_w_off       = Signal(32)
        ld_buf     = Signal(slot_bits)
        act_wr_cnt = Signal(act_addr_bits)
        act_wr_en  = Signal()
        w_wr_idx   = Signal(w_bank_addr_bits)
        w_wr_bank  = Signal(w_bank_sel_bits)
        w_wr_en    = Signal()

        cp_k_rem    = Signal(32)
        cp_buf      = Signal(slot_bits)
        first_ktile = Signal()
        comp_ks     = Signal(ks_bits)
        comp_m      = Signal(m_bits)
        comp_ng     = Signal(ng_bits)

        if enable_k_prefetch:
            self.k_prefetch = k_prefetch = _DenseGemmKPrefetchLoader(
                cfg              = cfg,
                num_slots        = num_slots,
                prefetch_depth   = prefetch_depth,
                has_lowbit       = has_lowbit,
                double_k_4b      = double_k_4b,
                lowbit_geom_ok   = lowbit_geom_ok,
                act_addr_bits    = act_addr_bits,
                act_total_words  = act_total_words,
                w_total_words    = w_total_words,
                beats_per_wstep  = beats_per_wstep,
                w_bank_addr_bits = w_bank_addr_bits,
                w_bank_sel_bits  = w_bank_sel_bits,
                grp_hdr_bytes    = grp_hdr_bytes,
                grp_hdr_beats    = grp_hdr_beats,
                coalesce_multi_k = coalesce_multi_k,
            )
            pf_start      = Signal()
            pf_running_r  = k_prefetch.running
            legacy_rd_cmd = stream.Endpoint(cmd_layout, name="legacy_rd_cmd")
            self.comb += [
                k_prefetch.reset_i.eq(tile_rst | abort_tile),
                k_prefetch.abort.eq(tile_rst | abort_tile),
                k_prefetch.start.eq(pf_start),
                k_prefetch.dma_err.eq(dma_err_r),
                k_prefetch.eff_m.eq(eff_m),
                k_prefetch.act_words_eff.eq(act_words_eff),
                k_prefetch.k_len.eq(run_k_len),
                k_prefetch.in_base.eq(run_in_base),
                k_prefetch.weight_base.eq(run_weight_base),
                k_prefetch.in_onchip.eq(run_in_onchip),
                k_prefetch.weight_onchip.eq(run_weight_onchip),
                k_prefetch.in_row_stride.eq(run_in_row_stride),
                k_prefetch.act_step.eq(ld_act_step),
                k_prefetch.tile_blocked_in.eq(run_tile_blocked_in),
                k_prefetch.slot_free_i.eq(clr_buf),
                k_prefetch.w_is_4b.eq(run_w_4b),
                k_prefetch.grp_quant.eq(run_grp_quant),
                k_prefetch.grp_shift.eq(run_grp_shift),
                k_prefetch.rd_data_valid.eq(main_rd_data.valid),
                *mux_dma_cmd_2to1(ld_rd_cmd, pf_running_r, k_prefetch.rd_cmd, legacy_rd_cmd),
            ]
        else:
            k_prefetch    = None
            pf_start      = None
            pf_running_r  = Constant(0, 1)
            legacy_rd_cmd = ld_rd_cmd

        out_m     = Signal(m_bits)
        out_n_vec = Signal(nvec_bits)
        feed_done = Signal()

        mem_s0_valid = Signal()
        mem_s0_m     = Signal(m_bits,  reset_less=True)
        mem_s0_ng    = Signal(ng_bits, reset_less=True)
        mem_s0_init  = Signal(reset_less=True)

        mem_s1_valid = Signal()
        mem_s1_m     = Signal(m_bits,  reset_less=True)
        mem_s1_ng    = Signal(ng_bits, reset_less=True)
        mem_s1_init  = Signal(reset_less=True)

        pe_s0_valid  = Signal()
        pe_s0_m      = Signal(m_bits, reset_less=True)
        pe_s0_ng     = Signal(ng_bits, reset_less=True)
        pe_s0_init   = Signal(reset_less=True)
        pe_s0_act    = Signal(simd_bits, reset_less=True)
        pe_s0_act_hi = Signal(simd_bits, reset_less=True)
        pe_s0_w_vec  = Signal(w_step_bits, reset_less=True)

        self.comb += [
            self.epi_buf.clear_valid.eq(tile_rst | abort_tile | base_cache_inv),
            self.epi_buf.req_addr.eq(run_epi_base),
            self.epi_buf.req_onchip.eq(run_epi_onchip),
            self.epi_buf.rd_data_bits.eq(main_rd_data.data),
            self.epi_buf.is_bmm_scalar.eq(run_is_bmm & ~run_per_channel),
            self.epi_buf.is_pw_epi.eq(run_is_add | run_is_mul),
            self.epi_buf.rd_n_vec.eq(out_n_vec),
            self.epi_buf.per_channel.eq(run_per_channel),
            self.epi_buf.zp_i16.eq(run_zp_i16),

            self.act_buf.ld_buf.eq(Mux(pf_running_r, k_prefetch.act_recv_slot_o, ld_buf) if enable_k_prefetch else ld_buf),
            self.act_buf.act_wr_cnt.eq(Mux(pf_running_r, k_prefetch.act_wr_cnt, act_wr_cnt) if enable_k_prefetch else act_wr_cnt),
            self.act_buf.act_wr_en.eq(Mux(pf_running_r, k_prefetch.act_wr_en, act_wr_en) if enable_k_prefetch else act_wr_en),
            self.act_buf.main_rd_data.eq(main_rd_data.data),
            self.act_buf.ld_act_off.eq(ld_act_off),
            self.act_buf.in_is_u8.eq(run_in_u8),
            self.act_buf.w_is_u8.eq(run_w_u8),
            self.act_buf.is_bmm_op.eq(run_is_bmm),
            self.act_buf.spatial_cfg.eq(run_spatial_cfg),
            self.act_buf.pad_zp_byte.eq(run_pad_zp_cfg[0:8]),
            self.act_buf.is_gemm_im2col.eq(run_is_gemm_im2col),
            self.act_buf.cp_buf.eq(cp_buf),
            self.act_buf.comp_m.eq(comp_m),
            self.act_buf.comp_ks.eq(comp_ks),

            self.w_buf.ld_buf.eq(Mux(pf_running_r, k_prefetch.w_recv_slot_o, ld_buf) if enable_k_prefetch else ld_buf),
            self.w_buf.w_wr_idx.eq(Mux(pf_running_r, k_prefetch.w_wr_idx, w_wr_idx) if enable_k_prefetch else w_wr_idx),
            self.w_buf.w_wr_bank.eq(Mux(pf_running_r, k_prefetch.w_wr_bank, w_wr_bank) if enable_k_prefetch else w_wr_bank),
            self.w_buf.w_wr_en.eq(Mux(pf_running_r, k_prefetch.w_wr_en, w_wr_en) if enable_k_prefetch else w_wr_en),
            self.w_buf.main_rd_data.eq(main_rd_data.data),
            self.w_buf.w_is_u8.eq(run_w_u8),
            self.w_buf.is_bmm_op.eq(run_is_bmm),
            self.w_buf.cp_buf.eq(cp_buf),
            self.w_buf.comp_ks.eq(comp_ks),
            self.w_buf.comp_ng.eq(comp_ng),
            self.w_buf.w_is_4b.eq(run_w_4b),

            self.pe.act_vec.eq(pe_s0_act),
        ]

        if has_spatial2d:
            self.comb += [
                self.act_buf.sp_wr_adr.eq(self.spatial2d.act_wr_adr),
                self.act_buf.sp_wr_dat.eq(self.spatial2d.act_wr_dat),
                self.act_buf.sp_wr_en.eq(self.spatial2d.act_wr_en),
            ]
        if has_transformer:
            self.comb += [
                self.w_buf.tr_wr_idx.eq(self.transpose.w_wr_idx),
                self.w_buf.tr_wr_bank.eq(self.transpose.w_wr_bank),
                self.w_buf.tr_wr_dat.eq(self.transpose.w_wr_data),
                self.w_buf.tr_wr_en.eq(self.transpose.w_wr_en),
            ]
        if has_pointwise:
            self.comb += [
                self.act_buf.pw_active.eq(0),
                self.act_buf.pw_wr_buf.eq(0),
                self.act_buf.pw_wr_adr.eq(0),
                self.act_buf.pw_wr_en.eq(0),
                self.act_buf.pw_rd_adr.eq(0),
                self.act_buf.pw_rd_en.eq(0),
                self.pointwise.act_rd_dat0.eq(0),
                self.pointwise.act_rd_dat1.eq(0),
            ]

        act_hi_vec = Signal(simd_bits)
        if has_lowbit and double_k_4b:
            self.comb += [
                act_hi_vec.eq(pe_s0_act_hi),
                self.unpack.act_hi_vec.eq(pe_s0_act_hi),
            ]
        elif has_lowbit:
            self.comb += [
                act_hi_vec.eq(0),
                self.unpack.act_hi_vec.eq(0),
            ]
        else:
            self.comb += act_hi_vec.eq(0)

        if has_lowbit:
            self.comb += [
                self.unpack.w_raw_vec.eq(self.w_buf.w_step_r),
                *[self.unpack.grp_mult_lanes[l].eq(self.w_buf.pe_s0_gmult[l]) for l in range(ln)],
                *[self.unpack.grp_wzp_lanes[l].eq(self.w_buf.mem_gwzp[l])     for l in range(ln)],
            ]
            for l in range(ln):
                self.comb += self.pe.w_lanes[l].eq(self.unpack.w_lanes_o[l])
        else:
            for l in range(ln):
                self.comb += self.pe.w_lanes[l].eq(pe_s0_w_vec[l * simd_bits : (l + 1) * simd_bits])

        pe_out_m    = Signal(m_bits)
        pe_out_ng   = Signal(ng_bits)
        pe_out_init = Signal()
        pe_acc_val  = Signal()
        pe_acc_sums = self.unpack.acc_sums_o if has_lowbit else self.pe.sums_o
        if has_lowbit:
            self.comb += [
                self.unpack.ce.eq(1),
                self.unpack.valid_i.eq(self.pe.valid_i),
                self.unpack.w_is_4b.eq(run_w_4b),
                self.unpack.w_is_u4.eq(run_w_u4),
                self.unpack.grp_quant_en.eq(run_grp_quant),
                self.unpack.pe_valid_i.eq(self.pe.valid_o),
                self.unpack.pe_tag_i.eq(self.pe.tag_o),
                pe_acc_val.eq(self.unpack.acc_valid_o),
                Cat(pe_out_m, pe_out_ng, pe_out_init).eq(self.unpack.acc_tag_o),
            ]
            for l in range(ln):
                self.comb += self.unpack.pe_sums_i[l].eq(self.pe.sums_o[l])
        else:
            self.comb += [
                pe_acc_val.eq(self.pe.valid_o),
                Cat(pe_out_m, pe_out_ng, pe_out_init).eq(self.pe.tag_o),
            ]

        if has_spatial2d:
            self.comb += [
                self.accum.acc_valid.eq(Mux(run_is_sp_reduce, self.spatial2d.acc_valid, pe_acc_val)),
                self.accum.acc_m.eq(Mux(run_is_sp_reduce, self.spatial2d.acc_m, pe_out_m)),
                self.accum.acc_ng.eq(Mux(run_is_sp_reduce, self.spatial2d.acc_ng, pe_out_ng)),
                self.accum.acc_init.eq(Mux(run_is_sp_reduce, self.spatial2d.acc_init, pe_out_init)),
            ]
            for l in range(ln):
                self.comb += [
                    self.accum.sums_i[l].eq(Mux(run_is_sp_reduce, self.spatial2d.acc_sums[l], pe_acc_sums[l])),
                    self.spatial2d.accum_old_i[l].eq(self.accum.vec_rd_data[l]),
                ]
        else:
            self.comb += [
                self.accum.acc_valid.eq(pe_acc_val),
                self.accum.acc_m.eq(pe_out_m),
                self.accum.acc_ng.eq(pe_out_ng),
                self.accum.acc_init.eq(pe_out_init),
            ]
            for l in range(ln):
                self.comb += self.accum.sums_i[l].eq(pe_acc_sums[l])

        # Multi-Lane Parallel Epilogue, Zero-Point Compensation & Shared `FUSED_LUT` Wiring --------
        drain_ng      = Signal(ng_bits)
        drain_sub     = Signal(max(1, bits_for(max(1, sub_vecs - 1))))
        in_gemm_drain = Signal()
        pool_bypass_e = Signal()
        if has_spatial2d:
            self.comb += pool_bypass_e.eq(is_maxp_op & self.spatial2d.pool_bypass_o)
        else:
            self.comb += pool_bypass_e.eq(0)
        self.comb += pool_byp_pre.eq(pool_bypass_e)

        nvec_cases = {
            nv: [
                drain_ng.eq(nv // sub_vecs),
                drain_sub.eq(nv % sub_vecs),
            ]
            for nv in range(n_vecs)
        }
        nvec_cases["default"] = [drain_ng.eq(0), drain_sub.eq(0)]
        self.comb += [
            Case(out_n_vec, nvec_cases),
            self.accum.vec_rd_en.eq(1),
            self.epi_buf.pool_bypass.eq(run_pool_bypass),
        ]
        if has_spatial2d:
            self.comb += [
                self.accum.vec_rd_m.eq(Mux(run_is_sp_reduce & ~in_gemm_drain, self.spatial2d.acc_m, out_m)),
                self.accum.vec_rd_ng.eq(Mux(run_is_sp_reduce & ~in_gemm_drain, self.spatial2d.acc_ng, drain_ng)),
            ]
        else:
            self.comb += [
                self.accum.vec_rd_m.eq(out_m),
                self.accum.vec_rd_ng.eq(drain_ng),
            ]

        dr0_ce = Signal()
        self.comb += [
            self.epi_buf.rd_en.eq(dr0_ce),
            self.zp_comp.clear.eq(tile_rst | abort_tile),
            self.zp_comp.dr_ce.eq(dr0_ce),
            self.zp_comp.pe_s0_valid.eq(pe_s0_valid),
            self.zp_comp.pe_s0_init.eq(pe_s0_init),
            self.zp_comp.pe_s0_m.eq(pe_s0_m),
            self.zp_comp.pe_s0_ng.eq(pe_s0_ng),
            self.zp_comp.act_vec.eq(self.pe.act_vec),
            self.zp_comp.act_hi_vec.eq(act_hi_vec),
            *[self.zp_comp.w_lanes[l].eq(self.pe.w_lanes[l]) for l in range(ln)],
            self.zp_comp.w_is_4b.eq(run_w_4b),
            self.zp_comp.is_gemm.eq(run_is_gemm),
            self.zp_comp.is_bmm_op.eq(run_is_bmm),
            self.zp_comp.asym_w_zp.eq(run_asym_w_zp),
            self.zp_comp.is_grp_quant.eq(run_grp_quant),
            self.zp_comp.in_is_u8.eq(run_in_u8),
            self.zp_comp.w_is_u8.eq(run_w_u8),
            self.zp_comp.pad_zp_cfg.eq(run_pad_zp_cfg),
            self.zp_comp.out_m.eq(out_m),
            self.zp_comp.out_n_vec.eq(out_n_vec),
            self.zp_comp.drain_sub.eq(drain_sub),
            *[self.zp_comp.epi_wzp_i[d].eq(self.epi_buf.wzp_o[d]) for d in range(drain_lanes)],
        ]

        lut_invalidate = Signal()
        lut_load_reset = Signal()
        lut_load_step  = Signal()
        s5_ce          = Signal()
        if has_pointwise:
            self.comb += [
                self.lut_buf.clear_valid.eq(tile_rst | abort_tile | lut_invalidate | base_cache_inv),
                self.lut_buf.load_reset.eq(lut_load_reset),
                self.lut_buf.load_step.eq(lut_load_step),
                self.lut_buf.rd_data_bits.eq(main_rd_data.data),
                self.lut_buf.rd_en.eq(Mux(run_is_lut, self.pointwise.lut_rd_en_o, s5_ce)),
            ]

        dr_rd_valid  = Signal()
        dr_rd_last   = Signal(reset_less=True)
        dr_rd_acc    = [Signal((32, True), name=f"dr_rd_acc_d{d}",  reset_less=True) for d in range(drain_lanes)]
        gemm_acc_vec = [Signal((32, True), name=f"gemm_acc_d{d}")                    for d in range(drain_lanes)]

        dr_s1_valid  = Signal()
        dr_s1_last   = Signal(reset_less=True)
        dr_s1_acc    = [Signal((32, True), name=f"dr_s1_acc_d{d}",   reset_less=True) for d in range(drain_lanes)]
        dr_s1_bias   = [Signal((32, True), name=f"dr_s1_bias_d{d}",  reset_less=True) for d in range(drain_lanes)]
        dr_s1_mult   = [Signal((32, True), name=f"dr_s1_mult_d{d}",  reset_less=True) for d in range(drain_lanes)]
        dr_s1_shift  = [Signal(8,          name=f"dr_s1_shift_d{d}", reset_less=True) for d in range(drain_lanes)]

        dr0_valid    = Signal()
        dr0_last     = Signal(reset_less=True)
        dr0_acc      = [Signal((32, True), name=f"dr0_acc_d{d}",   reset_less=True) for d in range(drain_lanes)]
        dr0_corr_a   = [Signal((32, True), name=f"dr0_corra_d{d}", reset_less=True) for d in range(drain_lanes)]
        dr0_corr_b   = [Signal((32, True), name=f"dr0_corrb_d{d}", reset_less=True) for d in range(drain_lanes)]
        dr0_bias     = [Signal((32, True), name=f"dr0_bias_d{d}",  reset_less=True) for d in range(drain_lanes)]
        dr0_mult     = [Signal((32, True), name=f"dr0_mult_d{d}",  reset_less=True) for d in range(drain_lanes)]
        dr0_shift    = [Signal(8,          name=f"dr0_shift_d{d}", reset_less=True) for d in range(drain_lanes)]
        dr0_corra_c  = [Signal((32, True), name=f"dr0_corrac_d{d}") for d in range(drain_lanes)]
        dr0_corrb_c  = [Signal((32, True), name=f"dr0_corrbc_d{d}") for d in range(drain_lanes)]
        dr0_acc_c    = [Signal((32, True), name=f"dr0_accc_d{d}")   for d in range(drain_lanes)]
        dr0_bias_c   = [Signal((32, True), name=f"dr0_biasc_d{d}")  for d in range(drain_lanes)]
        dr0_mult_c   = [Signal((32, True), name=f"dr0_multc_d{d}")  for d in range(drain_lanes)]
        dr0_sh_c     = [Signal(8,          name=f"dr0_shc_d{d}")    for d in range(drain_lanes)]

        s5_valid       = Signal()
        s5_last        = Signal(reset_less=True)
        pre_lut_bytes  = [Signal(8, name=f"pre_lut_b{d}")  for d in range(drain_lanes)]
        post_epi_bytes = [Signal(8, name=f"post_epi_b{d}") for d in range(drain_lanes)]

        is_pw_arith = Signal()
        self.comb += is_pw_arith.eq(run_is_add | run_is_mul)

        for d in range(drain_lanes):
            acc_sel_d = Signal((32, True), name=f"acc_drain_d{d}")
            if sub_vecs == 1:
                self.comb += acc_sel_d.eq(self.accum.vec_rd_data[d])
            else:
                sub_cases = {
                    sv: acc_sel_d.eq(self.accum.vec_rd_data[sv * drain_lanes + d])
                    for sv in range(sub_vecs)
                }
                sub_cases["default"] = acc_sel_d.eq(0)
                self.comb += Case(drain_sub, sub_cases)

            acc_pool_d = Signal((32, True), name=f"acc_pool_d{d}")
            dr0_diff_d = Signal((32, True), name=f"dr0_diff_d{d}")
            self.comb += [
                acc_pool_d.eq(Mux(run_pool_bypass & run_out_u8, acc_sel_d - 128, acc_sel_d)),
                gemm_acc_vec[d].eq(
                    Mux(run_is_bmm | (run_is_gemm & run_asym_w_zp & ~run_grp_quant), acc_sel_d, acc_pool_d)
                ),
                dr0_diff_d.eq((dr0_acc[d] - dr0_corr_a[d]) - dr0_corr_b[d]),
                self.epilogues[d].sink.acc_i32.eq(dr0_diff_d),
                self.epilogues[d].sink.bias_i32.eq(dr0_bias[d]),
                self.epilogues[d].sink.mult_i32.eq(dr0_mult[d]),
                self.epilogues[d].sink.rshift_u8.eq(dr0_shift[d]),
            ]

            if has_pointwise:
                self.comb += [
                    dr0_acc_c[d].eq(Mux(is_pw_arith, self.pointwise.dr0_acc_o[d], dr_s1_acc[d])),
                    dr0_corra_c[d].eq(Mux(is_pw_arith, Constant(0, (32, True)), self.zp_comp.corr_a_o[d])),
                    dr0_corrb_c[d].eq(Mux(is_pw_arith, Constant(0, (32, True)), self.zp_comp.corr_b_o[d])),
                    dr0_bias_c[d].eq(Mux(is_pw_arith, self.pointwise.dr0_bias_o, dr_s1_bias[d])),
                    dr0_mult_c[d].eq(Mux(is_pw_arith, self.pointwise.dr0_mult_o, dr_s1_mult[d])),
                    dr0_sh_c[d].eq(Mux(is_pw_arith, self.pointwise.dr0_shift_o, dr_s1_shift[d])),
                    pre_lut_bytes[d].eq(
                        Mux(run_out_u8, self.epilogues[d].source.q_i8 ^ 0x80, self.epilogues[d].source.q_i8)
                    ),
                    self.lut_buf.rd_adrs[d].eq(Mux(run_is_lut, self.pointwise.lut_rd_adrs_o[d], pre_lut_bytes[d])),
                    post_epi_bytes[d].eq(Mux(run_fused_lut, self.lut_buf.rd_dats[d], pre_lut_bytes[d])),
                    self.packer.in_bytes[d].eq(
                        Mux(self.pointwise.pack_use_lut_o, self.lut_buf.rd_dats[d], post_epi_bytes[d])
                    ),
                ]
            else:
                self.comb += [
                    dr0_acc_c[d].eq(dr_s1_acc[d]),
                    dr0_corra_c[d].eq(self.zp_comp.corr_a_o[d]),
                    dr0_corrb_c[d].eq(self.zp_comp.corr_b_o[d]),
                    dr0_bias_c[d].eq(dr_s1_bias[d]),
                    dr0_mult_c[d].eq(dr_s1_mult[d]),
                    dr0_sh_c[d].eq(dr_s1_shift[d]),
                    pre_lut_bytes[d].eq(self.epilogues[d].source.q_i8),
                    post_epi_bytes[d].eq(pre_lut_bytes[d]),
                    self.packer.in_bytes[d].eq(post_epi_bytes[d]),
                ]

        # Configuration Validation (`cfg_ok`) & Sub-Engine Dispatch --------------------------------
        self.ld_fsm = ld_fsm = ResetInserter()(FSM(reset_state="IDLE"))
        self.cp_fsm = cp_fsm = ResetInserter()(FSM(reset_state="IDLE"))
        self.comb += [
            ld_fsm.reset.eq(tile_rst | abort_tile),
            cp_fsm.reset.eq(tile_rst | abort_tile),
        ]

        busy_sig       = Signal()
        stall_sig      = Signal()
        norm_dtype_ok  = Signal()
        trans_dtype_ok = Signal()
        k_ok           = Signal()
        desc_op_ok     = Signal()
        raw_cfg_ok     = Signal()
        cfg_ok         = Signal()
        start_tile     = Signal()
        start_main     = Signal()
        start_dma_ops  = Signal()
        start_norm_ops = Signal()

        req_m      = Signal(8)
        in_dt_mask = Signal(32)
        w_dt_mask  = Signal(32)

        tk_shift  = (tk & -tk).bit_length() - 1
        k_aligned = Signal()
        if (tk & (tk - 1)) == 0:
            if tk_shift == 0:
                self.comb += k_aligned.eq(1)
            else:
                self.comb += k_aligned.eq(eff_k_len[0:tk_shift] == 0)
        else:
            self.comb += k_aligned.eq(eff_k_len >= tk)

        self.comb += [
            req_m.eq(eff_m_valid),
            m_ok.eq(req_m <= tm),
            start_effm.eq(Mux(req_m == 0, Constant(tm, effm_bits), req_m[:effm_bits])),
            in_dt_mask.eq(Constant(1, 32) << eff_in_dtype),
            w_dt_mask.eq(Constant(1, 32) << eff_w_dtype),
            k_ok.eq((eff_k_len != 0) & (eff_k_len >= tk) & k_aligned),
            desc_op_ok.eq(eff_desc_opcode == int(DescOpcode.TILE)),
            cfg_ok.eq(raw_cfg_ok & desc_op_ok),
        ]

        gemm_im2col_ok = Signal()
        sp_reduce_ok   = Signal()
        if has_spatial2d:
            self.comb += [
                gemm_im2col_ok.eq(
                    Mux(eff_spatial_im2col, self.spatial2d.im2col_cfg_ok, Constant(1, 1))
                ),
                sp_reduce_ok.eq(
                    m_ok & dtype_ok &
                    ~eff_modifier_flag &
                    ~eff_spatial_im2col &
                    self.spatial2d.dw_pool_cfg_ok
                ),
            ]
        else:
            self.comb += [
                gemm_im2col_ok.eq(~eff_spatial_im2col),
                sp_reduce_ok.eq(0),
            ]

        trans_op_ok = Signal()
        bmm_op_ok   = Signal()
        norm_op_ok  = Signal()
        if has_transformer:
            self.comb += [
                trans_op_ok.eq(
                    self.transpose.tr_cfg_ok &
                    trans_dtype_ok &
                    ~eff_spatial_im2col &
                    ~eff_fused_lut
                ),
                bmm_op_ok.eq(
                    k_ok & m_ok & dtype_ok &
                    self.transpose.bmm_cfg_ok &
                    ~eff_spatial_im2col
                ),
                norm_op_ok.eq(
                    self.norm_reduce.cfg_ok &
                    norm_dtype_ok &
                    ~eff_spatial_im2col &
                    ~eff_fused_lut
                ),
            ]
        else:
            self.comb += [
                trans_op_ok.eq(0),
                bmm_op_ok.eq(0),
                norm_op_ok.eq(0),
            ]

        gemm_mod_ok = Signal()
        if has_lowbit and lowbit_geom_ok:
            self.comb += gemm_mod_ok.eq(
                Mux(
                    eff_modifier_flag,
                    (w_is_i4 | w_is_u4) & (grp_shift_cfg <= 4),
                    Constant(1, 1),
                )
            )
        else:
            self.comb += gemm_mod_ok.eq(~eff_modifier_flag)

        gemm_i32_ok = Signal()
        if has_out_i32:
            self.comb += gemm_i32_ok.eq(
                (eff_out_dtype == int(DType.INT32)) &
                ~eff_fused_lut &
                ~eff_per_channel &
                ~eff_spatial_im2col &
                ~eff_reuse_epi &
                ~(eff_asym_w_zp & ~eff_modifier_flag) &
                (~eff_accum_out | (start_effm <= 1) | (eff_out_row_stride >= (tn * 4)))
            )
        else:
            self.comb += gemm_i32_ok.eq(0)

        if has_pointwise:
            out_dt_val   = Signal(4)
            out_dt_eff   = Signal(4)
            out_dt_mask  = Signal(32)
            in_dt_8b     = Signal()
            w_dt_8b      = Signal()
            w_dt_gemm_ok = Signal()
            out_dt_8b    = Signal()
            gemm_dt_ok   = Signal()
            gemm_cfg_ok  = Signal()

            self.comb += [
                out_dt_val.eq(eff_out_dtype),
                out_dt_eff.eq(Mux(out_dt_val == 0, Constant(int(DType.INT8), 4), out_dt_val)),
                out_dt_mask.eq(Constant(1, 32) << out_dt_eff),
                in_dt_8b.eq(
                    (eff_in_dtype == int(DType.INT8)) |
                    (eff_in_dtype == int(DType.UINT8))
                ),
                w_dt_8b.eq(
                    (eff_w_dtype == int(DType.INT8)) |
                    (eff_w_dtype == int(DType.UINT8))
                ),
                w_dt_gemm_ok.eq(
                    (w_dt_8b | (w_is_i4 | w_is_u4))
                    if (has_lowbit and lowbit_geom_ok) else
                    w_dt_8b
                ),
                out_dt_8b.eq(
                    (out_dt_eff == int(DType.INT8)) |
                    (out_dt_eff == int(DType.UINT8))
                ),
                dtype_ok.eq(
                    ((in_dt_mask  & cfg.dtype_mask) != 0) &
                    ((w_dt_mask   & cfg.dtype_mask) != 0) &
                    ((out_dt_mask & cfg.dtype_mask) != 0) &
                    in_dt_8b & w_dt_8b & out_dt_8b
                ),
                gemm_dt_ok.eq(
                    ((in_dt_mask  & cfg.dtype_mask) != 0) &
                    ((w_dt_mask   & cfg.dtype_mask) != 0) &
                    ((out_dt_mask & cfg.dtype_mask) != 0) &
                    in_dt_8b & w_dt_gemm_ok & (out_dt_8b | gemm_i32_ok)
                ),
                norm_dtype_ok.eq(
                    ((in_dt_mask  & cfg.dtype_mask) != 0) &
                    ((out_dt_mask & cfg.dtype_mask) != 0) &
                    in_dt_8b & out_dt_8b
                ),
                trans_dtype_ok.eq(norm_dtype_ok),
                gemm_cfg_ok.eq(k_ok & m_ok & gemm_dt_ok & gemm_mod_ok & gemm_im2col_ok),
                If(is_gemm,
                    raw_cfg_ok.eq(gemm_cfg_ok),
                ).Elif(is_sp_reduce,
                    raw_cfg_ok.eq(sp_reduce_ok & ~out_is_i32),
                ).Elif(is_pw_op,
                    raw_cfg_ok.eq(self.pointwise.cfg_ok & ~out_is_i32),
                ).Elif(is_dma_op,
                    raw_cfg_ok.eq(self.dma_ops.cfg_ok & ~eff_spatial_im2col & ~out_is_i32),
                ).Elif(is_trans_op,
                    raw_cfg_ok.eq(trans_op_ok),
                ).Elif(is_bmm_op,
                    raw_cfg_ok.eq(bmm_op_ok),
                ).Elif(is_norm_op,
                    raw_cfg_ok.eq(norm_op_ok),
                ).Else(
                    raw_cfg_ok.eq(0),
                ),
            ]
        else:
            gemm_dt_no_pw = Signal()
            w_gemm_no_pw  = (
                ((eff_w_dtype == int(DType.INT8)) | w_is_i4 | w_is_u4)
                if (has_lowbit and lowbit_geom_ok) else
                (eff_w_dtype == int(DType.INT8))
            )
            asym_no_pw_ok = (
                Mux(eff_asym_w_zp, w_is_i4 | w_is_u4, Constant(1, 1))
                if (has_lowbit and lowbit_geom_ok) else
                ~eff_asym_w_zp
            )
            self.comb += [
                dtype_ok.eq(
                    ((in_dt_mask & cfg.dtype_mask) != 0) &
                    ((w_dt_mask  & cfg.dtype_mask) != 0) &
                    (eff_in_dtype == int(DType.INT8)) &
                    (eff_w_dtype  == int(DType.INT8)) &
                    ((eff_out_dtype == 0) | (eff_out_dtype == int(DType.INT8))) &
                    ~eff_fused_lut &
                    Mux(is_bmm_op, Constant(1, 1), ~eff_asym_w_zp & ~eff_modifier_flag)
                ),
                gemm_dt_no_pw.eq(
                    ((in_dt_mask & cfg.dtype_mask) != 0) &
                    ((w_dt_mask  & cfg.dtype_mask) != 0) &
                    (eff_in_dtype == int(DType.INT8)) &
                    w_gemm_no_pw &
                    ((eff_out_dtype == 0) | (eff_out_dtype == int(DType.INT8)) | gemm_i32_ok) &
                    ~eff_fused_lut &
                    asym_no_pw_ok &
                    gemm_mod_ok
                ),
                norm_dtype_ok.eq(
                    (eff_in_dtype == int(DType.INT8)) &
                    ((eff_out_dtype == 0) | (eff_out_dtype == int(DType.INT8))) &
                    ~eff_fused_lut
                ),
                trans_dtype_ok.eq(norm_dtype_ok),
                If(is_gemm,
                    raw_cfg_ok.eq(k_ok & m_ok & gemm_dt_no_pw & gemm_im2col_ok),
                ).Elif(is_sp_reduce,
                    raw_cfg_ok.eq(sp_reduce_ok & ~out_is_i32),
                ).Elif(is_trans_op,
                    raw_cfg_ok.eq(trans_op_ok),
                ).Elif(is_bmm_op,
                    raw_cfg_ok.eq(bmm_op_ok),
                ).Elif(is_norm_op,
                    raw_cfg_ok.eq(norm_op_ok),
                ).Else(
                    raw_cfg_ok.eq(0),
                ),
            ]

        start_req      = Signal()
        direct_start   = Signal()
        clr_ld_active  = Signal()
        ld_set_cfg_err = Signal()
        cp_set_done    = Signal()
        op_done        = Signal()

        sel_bits = self.dma_mux.sel_next.nbits
        if has_pointwise and has_transformer:
            mux_sel_expr = Mux(
                is_dma_op,
                Constant(dma_ops_mux_idx, sel_bits),
                Mux(is_norm_op, Constant(norm_mux_idx, sel_bits), Constant(0, sel_bits)),
            )
        elif has_pointwise:
            mux_sel_expr = Mux(is_dma_op, Constant(dma_ops_mux_idx, sel_bits), Constant(0, sel_bits))
        elif has_transformer:
            mux_sel_expr = Mux(is_norm_op, Constant(norm_mux_idx, sel_bits), Constant(0, sel_bits))
        else:
            mux_sel_expr = Constant(0, sel_bits)

        any_err_settled  = Signal()
        prev_err_settled = Signal()
        sub_dma_err      = self.dma_ops.err_pulse if has_pointwise else Constant(0, 1)
        dma_err_any      = Signal()
        ld_cfg_err_hit   = Signal()

        self.comb += [
            dma_err_any.eq(self.dma_err | self.dma_timeout_err | sub_dma_err | dma_err_r),
            ld_cfg_err_hit.eq(busy_reg & ~active_pw_op & ~active_dma_ops & ~active_norm_op & ld_set_cfg_err),
        ]

        self.sync += [
            If(
                self.ctrl.fields.soft_reset |
                start_req |
                self.cmdq_abort_i,
                dma_err_r.eq(0),
            ).Elif(self.dma_err | self.dma_timeout_err | sub_dma_err,
                dma_err_r.eq(1),
            ),
            If(
                self.ctrl.fields.soft_reset |
                start_req |
                self.cmdq_abort_i,
                cfg_err_r.eq(0),
            ).Elif(ld_cfg_err_hit,
                cfg_err_r.eq(1),
            ),
            If(self.ctrl.fields.soft_reset | self.cmdq_abort_i,
                dma_timeout_reg.eq(0),
            ).Elif(self.dma_timeout_err,
                dma_timeout_reg.eq(1),
            ).Elif(start_req,
                dma_timeout_reg.eq(0),
            ),
            If(self.ctrl.fields.soft_reset | self.cmdq_abort_i | direct_start,
                use_cmdq_perf.eq(0),
            ).Elif(self.cmd_ring.active,
                use_cmdq_perf.eq(1),
            ),
            If(tile_rst | start_req | (self.cmd_ring.active & ~self.cmd_ring.err),
                prev_err_settled.eq(0),
            ).Else(
                prev_err_settled.eq(any_err_settled),
            ),
        ]

        prep_stream_wr_wait = Signal()
        self.comb += [
            prep_stream_wr_wait.eq(
                prep_start_r & prep_cfg_ok_r & ~prep_addr_ovf_r &
                (is_pw_op | is_dma_op | is_norm_op) & ~wr_done_safe
            ),
            busy_sig.eq(busy_reg | self.dma_draining),
            abort_dma_tile.eq(busy_reg & dma_err_r),
            abort_cfg_tile.eq(busy_reg & cfg_err_r & ~dma_err_r),
            abort_tile.eq(abort_dma_tile | abort_cfg_tile),
            abort_cmdq_fetch.eq(self.cmd_ring.fetching & dma_err_any),
            direct_start.eq(~tile_rst & ~busy_reg & ~self.dma_draining & ~self.cmd_ring.busy & self.ctrl.fields.start),
            start_req.eq(~tile_rst & ~busy_reg & ~self.dma_draining & (direct_start | self.cmd_ring.tile_start)),
            start_tile.eq(launch_go & ~dma_err_r & ~cfg_err_r & ~tile_rst & ~abort_tile),
            start_main.eq(start_tile & ~active_dma_ops & ~active_norm_op),
            start_dma_ops.eq(start_tile & active_dma_ops),
            start_norm_ops.eq(start_tile & active_norm_op),
            self.dma_mux.sel_we.eq(prep_start_r & prep_cfg_ok_r & ~prep_addr_ovf_r & ~prep_stream_wr_wait),
            self.dma_mux.sel_next.eq(prep_mux_sel_r),
            self.status.fields.busy.eq(busy_sig),
            self.status.fields.done.eq(done_reg & ~self.dma_draining),
            self.status.fields.dma_err.eq(dma_err_reg),
            self.status.fields.cfg_err.eq(cfg_err_reg),
            self.status.fields.dma_timeout.eq(dma_timeout_reg),
            self.perf_cycles.status.eq(Mux(use_cmdq_perf, self.cmd_ring.batch_cycles, perf_cyc_reg)),
            self.perf_stall_cycles.status.eq(Mux(use_cmdq_perf, self.cmd_ring.batch_stall_cycles, perf_stall_reg)),

            self.cmd_ring.soft_reset.eq(self.ctrl.fields.soft_reset),
            self.cmd_ring.cmd_abort.eq(self.cmdq_abort_i),
            self.cmd_ring.ring_base.eq(self.cmdq_ring_base_i),
            self.cmd_ring.ring_base_ovf.eq(self.cmdq_ring_base_ovf_i),
            self.cmd_ring.ring_order.eq(self.cmdq_ring_order_i),
            self.cmd_ring.ring_order_ovf.eq(self.cmdq_ring_order_ovf_i),
            self.cmd_ring.wptr.eq(self.cmdq_wptr_i),
            self.cmd_ring.dma_draining.eq(self.dma_draining),
            self.cmd_ring.wr_done.eq(wr_done_safe),
            self.cmd_ring.engine_busy.eq(busy_reg),
            self.cmd_ring.engine_rd_idle.eq(
                (
                    ~busy_reg |
                    (
                        ~prep_start_r &
                        ~launch_go &
                        ~ld_active_reg &
                        ~active_pw_op &
                        ~active_dma_ops &
                        ~active_norm_op &
                        ~sp_rd_cmd_active &
                        ~tr_rd_cmd_active &
                        (~run_is_trans if has_transformer else Constant(1, 1))
                    )
                ) &
                ~dma_err_any &
                ~self.dma_draining &
                self.dma_rd_idle
            ),
            self.cmd_ring.engine_dma_err.eq(dma_err_reg),
            self.cmd_ring.engine_cfg_err.eq(cfg_err_reg),
            self.cmd_ring.engine_stall.eq(stall_sig),
            self.cmd_ring.dma_err_in.eq(dma_err_any),

            # Monotonic lifetime busy/stall increment pulses: direct single-tile increments match
            # the exact old `perf_cyc_reg`/`perf_stall_reg` increment branch; command-ring increments
            # come from `CommandRing` (never both paths on the same cycle across mode transitions).
            direct_perf_inc.eq(
                ~self.ctrl.fields.soft_reset &
                ~self.cmdq_abort_i &
                ~abort_tile &
                ~start_req &
                ~prep_start_r &
                busy_reg &
                ~op_done
            ),
            direct_stall_inc.eq(direct_perf_inc & stall_sig),
            total_busy_inc.eq(self.cmd_ring.perf_cycle_inc | (~use_cmdq_perf & direct_perf_inc)),
            total_stall_inc.eq(self.cmd_ring.perf_stall_inc | (~use_cmdq_perf & direct_stall_inc)),

            self.cmdq_busy_o.eq(self.cmd_ring.busy),
            self.cmdq_idle_o.eq(self.cmd_ring.idle),
            self.cmdq_err_o.eq(self.cmd_ring.err),
            self.cmdq_dma_err_o.eq(self.cmd_ring.err_dma),
            self.cmdq_cfg_err_o.eq(self.cmd_ring.err_cfg),
            self.cmdq_dma_timeout_o.eq(dma_timeout_reg),
            self.cmdq_rptr_o.eq(self.cmd_ring.rptr),
            self.cmdq_completed_seq_o.eq(self.cmd_ring.completed_seq),
            self.cmdq_err_idx_o.eq(self.cmd_ring.err_idx),

            any_err_settled.eq(
                (dma_err_reg | cfg_err_reg | dma_timeout_reg | self.cmd_ring.err) &
                ~self.dma_draining & ~busy_reg & ~self.cmd_ring.active & ~self.cmd_ring.fetching
            ),
            self.fence_done_pulse_o.eq(self.cmd_ring.fence_done_pulse),
            self.err_halt_pulse_o.eq(any_err_settled & ~prev_err_settled),
        ]
        build_w1c_irq_logic(self, self.fence_done_pulse_o, self.err_halt_pulse_o, err_immediate_rise=True)

        if has_pointwise:
            self.comb += [
                self.pointwise.start_op.eq(start_main & run_is_pw),
                self.dma_ops.start.eq(start_dma_ops),
            ]
        if has_transformer:
            self.comb += self.norm_reduce.start.eq(start_norm_ops)
        if has_spatial2d:
            pending_sp_cache_inv = Signal()
            self.sync += [
                If(base_cache_inv,
                    pending_sp_cache_inv.eq(1),
                ).Elif(~self.spatial2d.busy,
                    pending_sp_cache_inv.eq(0),
                ),
            ]
            self.comb += self.spatial2d.cache_clear.eq(
                base_cache_inv |
                pending_sp_cache_inv |
                abort_tile |
                (start_tile & (~(run_is_gemm_im2col | run_is_sp_reduce) | run_sp_cache_reset))
            )

        done_expr = cp_set_done
        if has_transformer:
            done_expr = Mux(active_norm_op, self.norm_reduce.done_pulse, done_expr)
        if has_pointwise:
            done_expr = Mux(
                active_dma_ops,
                self.dma_ops.done_pulse,
                Mux(active_pw_op, self.pointwise.done_pulse, done_expr),
            )
        self.comb += op_done.eq(done_expr & ~dma_err_any & ~cfg_err_r & ~ld_cfg_err_hit)

        self.sync += [
            If(tile_rst | abort_tile | start_main,
                ld_active_reg.eq(start_main & ~clr_ld_active & ~tile_rst & ~abort_tile),
            ).Elif(clr_ld_active,
                ld_active_reg.eq(0),
            ),
        ]

        # Generic Multi-Slot Buffer Occupancy / Readiness Tracker (`RW-2.1` + `RW-2.2a`).
        next_cp_buf = Signal(slot_bits)
        if num_slots == 2:
            self.comb += next_cp_buf.eq(~cp_buf)
        elif enable_k_prefetch:
            self.comb += next_cp_buf.eq(
                Mux(run_is_dense_gemm, next_slot_expr(cp_buf, num_slots), legacy_2slot_toggle_expr(cp_buf))
            )
        else:
            self.comb += next_cp_buf.eq(legacy_2slot_toggle_expr(cp_buf))

        self.comb += [
            self.slot_tracker.clear.eq(tile_rst | abort_tile | start_main),
            self.slot_tracker.free_en.eq(clr_buf),
            self.slot_tracker.free_slot.eq(cp_buf),
            self.slot_tracker.query_ld_slot.eq(ld_buf),
            self.slot_tracker.query_other_ld_slot.eq(legacy_2slot_toggle_expr(ld_buf)),
            self.slot_tracker.query_cp_slot.eq(cp_buf),
            self.slot_tracker.query_next_cp_slot.eq(next_cp_buf),
        ]
        if enable_k_prefetch:
            self.comb += [
                self.slot_tracker.alloc_en.eq(k_prefetch.slot_alloc_en),
                self.slot_tracker.alloc_slot.eq(k_prefetch.iss_slot_o),
                self.slot_tracker.ready_en.eq(Mux(pf_running_r, k_prefetch.slot_ready_en, legacy_set_buf)),
                self.slot_tracker.ready_slot.eq(Mux(pf_running_r, k_prefetch.w_recv_slot_o, ld_buf)),
                self.slot_tracker.query_alloc_slot.eq(k_prefetch.iss_slot_o),
                k_prefetch.iss_slot_busy.eq(self.slot_tracker.query_alloc_busy),
            ]
        else:
            self.comb += [
                self.slot_tracker.alloc_en.eq(0),
                self.slot_tracker.alloc_slot.eq(0),
                self.slot_tracker.ready_en.eq(legacy_set_buf),
                self.slot_tracker.ready_slot.eq(ld_buf),
                self.slot_tracker.query_alloc_slot.eq(0),
            ]

        if has_spatial2d:
            self.sync += [
                If(tile_rst | abort_tile | start_main,
                    sp_reduce_rdy.eq(0),
                ).Elif(set_sp_reduce,
                    sp_reduce_rdy.eq(1),
                ),
            ]
        if has_transformer:
            self.sync += [
                If(tile_rst | abort_tile | start_main,
                    trans_done_rdy.eq(0),
                ).Elif(set_trans_done,
                    trans_done_rdy.eq(1),
                ),
            ]

        # ------------------------------------------------------------------------------------------
        # A. Matrix / Spatial2D / Transformer / Table Loader FSM (`ld_fsm`)
        # ------------------------------------------------------------------------------------------
        ld_buf_busy       = Signal()
        other_ld_buf_busy = Signal()
        self.comb += [
            ld_buf_busy.eq(self.slot_tracker.query_ld_busy),
            other_ld_buf_busy.eq(self.slot_tracker.query_other_ld_busy),
        ]

        if enable_k_prefetch:
            if has_spatial2d:
                direct_first_act = [
                    If(run_is_dense_gemm & (run_k_len >= tk),
                        pf_start.eq(1),
                        NextState("PF_WAIT_DONE"),
                    ).Elif(~run_is_gemm_im2col & (run_k_len >= tk),
                        NextState("ISSUE_ACT_CMD"),
                    ).Else(
                        NextState("CHECK_KTILE"),
                    )
                ]
                post_epi_lut_branch = [
                    If(run_is_sp_reduce,
                        self.spatial2d.reduce_start.eq(1),
                        NextState("WAIT_SP_REDUCE"),
                    ).Elif(run_is_dense_gemm & (ld_k_rem >= tk),
                        pf_start.eq(1),
                        NextState("PF_WAIT_DONE"),
                    ).Elif(~run_is_gemm_im2col & (ld_k_rem >= tk),
                        NextState("ISSUE_ACT_CMD"),
                    ).Else(
                        NextState("CHECK_KTILE"),
                    )
                ]
            else:
                direct_first_act = [
                    If(run_is_dense_gemm & (run_k_len >= tk),
                        pf_start.eq(1),
                        NextState("PF_WAIT_DONE"),
                    ).Elif(run_k_len >= tk,
                        NextState("ISSUE_ACT_CMD"),
                    ).Else(
                        NextState("CHECK_KTILE"),
                    )
                ]
                post_epi_lut_branch = [
                    If(run_is_dense_gemm & (ld_k_rem >= tk),
                        pf_start.eq(1),
                        NextState("PF_WAIT_DONE"),
                    ).Elif(ld_k_rem >= tk,
                        NextState("ISSUE_ACT_CMD"),
                    ).Else(
                        NextState("CHECK_KTILE"),
                    )
                ]
        else:
            direct_first_act = (
                [
                    If(~run_is_gemm_im2col & (run_k_len >= tk),
                        NextState("ISSUE_ACT_CMD"),
                    ).Else(
                        NextState("CHECK_KTILE"),
                    )
                ]
                if has_spatial2d else [
                    If(run_k_len >= tk,
                        NextState("ISSUE_ACT_CMD"),
                    ).Else(
                        NextState("CHECK_KTILE"),
                    )
                ]
            )

            post_epi_lut_branch = (
                [
                    If(run_is_sp_reduce,
                        self.spatial2d.reduce_start.eq(1),
                        NextState("WAIT_SP_REDUCE"),
                    ).Elif(~run_is_gemm_im2col & (ld_k_rem >= tk),
                        NextState("ISSUE_ACT_CMD"),
                    ).Else(
                        NextState("CHECK_KTILE"),
                    )
                ]
                if has_spatial2d else
                [
                    If(ld_k_rem >= tk,
                        NextState("ISSUE_ACT_CMD"),
                    ).Else(
                        NextState("CHECK_KTILE"),
                    )
                ]
            )

        can_reuse_epi = Signal()
        can_reuse_lut = Signal()
        self.comb += can_reuse_epi.eq(
            eff_reuse_epi &
            ~base_cache_inv &
            self.epi_buf.epi_valid &
            (rel_epi_base   == self.epi_buf.cached_epi_addr) &
            (rel_epi_onchip == self.epi_buf.cached_epi_onchip) &
            ((is_bmm_op & ~eff_per_channel) == self.epi_buf.cached_bmm_scalar) &
            ((is_add_op | is_mul_op) == self.epi_buf.cached_pw_epi)
        )
        if has_pointwise:
            lut_req_addr   = Signal(addr_bits)
            lut_req_onchip = Signal()
            pw_kick_pulse  = Signal()
            self.comb += [
                can_reuse_lut.eq(eff_reuse_lut & ~base_cache_inv & self.lut_buf.lut_valid),
                lut_req_addr.eq(
                    Mux(
                        run_is_add | run_is_mul,
                        run_epi_base + 64,
                        Mux(run_is_bmm, run_weight_base, run_lut_base),
                    )
                ),
                lut_req_onchip.eq(
                    Mux(
                        run_is_add | run_is_mul,
                        run_epi_onchip,
                        Mux(run_is_bmm, run_weight_onchip, run_lut_onchip),
                    )
                ),
                self.pointwise.ld_kick.eq(pw_kick_pulse),
            ]
            after_epi_next = [
                If(run_fused_lut & ~run_can_reuse_lut,
                    NextState("ISSUE_LUT_CMD"),
                ).Elif(run_is_add | run_is_mul,
                    pw_kick_pulse.eq(1),
                    clr_ld_active.eq(1),
                    NextState("IDLE"),
                ).Else(
                    *post_epi_lut_branch,
                )
            ]
        else:
            self.comb += can_reuse_lut.eq(0)
            after_epi_next = list(post_epi_lut_branch)

        if has_spatial2d and has_pointwise:
            sp_idle_start = [
                If(run_accum_out & ~run_pool_bypass & ~run_can_reuse_epi,
                    NextState("ISSUE_EPI_CMD"),
                ).Elif(run_accum_out & run_fused_lut & ~run_can_reuse_lut,
                    NextState("ISSUE_LUT_CMD"),
                ).Else(
                    self.spatial2d.reduce_start.eq(1),
                    NextState("WAIT_SP_REDUCE"),
                ),
            ]
        elif has_spatial2d:
            sp_idle_start = [
                If(run_accum_out & ~run_pool_bypass & ~run_can_reuse_epi,
                    NextState("ISSUE_EPI_CMD"),
                ).Else(
                    self.spatial2d.reduce_start.eq(1),
                    NextState("WAIT_SP_REDUCE"),
                ),
            ]
        else:
            sp_idle_start = []

        if has_pointwise:
            mat_idle_start = [
                If(run_accum_out & ~run_can_reuse_epi & (~run_out_is_i32 if has_out_i32 else 1),
                    NextState("ISSUE_EPI_CMD"),
                ).Elif(run_accum_out & run_fused_lut & ~run_can_reuse_lut,
                    NextState("ISSUE_LUT_CMD"),
                ).Else(
                    *direct_first_act,
                ),
            ]
        else:
            mat_idle_start = [
                If(run_accum_out & ~run_can_reuse_epi & (~run_out_is_i32 if has_out_i32 else 1),
                    NextState("ISSUE_EPI_CMD"),
                ).Else(
                    *direct_first_act,
                ),
            ]

        trans_idle_start = (
            [
                self.transpose.tr_start.eq(1),
                NextState("WAIT_TRANS_2D"),
            ]
            if has_transformer else []
        )

        ld_idle_chain = If(run_is_mat, *mat_idle_start)
        if has_transformer:
            ld_idle_chain = ld_idle_chain.Elif(run_is_trans, *trans_idle_start)
        if has_spatial2d:
            ld_idle_chain = ld_idle_chain.Elif(run_is_sp_reduce, *sp_idle_start)
        if has_pointwise:
            ld_idle_chain = ld_idle_chain.Elif(run_is_add | run_is_mul,
                If(~run_can_reuse_epi,
                    NextState("ISSUE_EPI_CMD"),
                ).Elif(run_fused_lut & ~run_can_reuse_lut,
                    NextState("ISSUE_LUT_CMD"),
                ).Else(
                    pw_kick_pulse.eq(1),
                    clr_ld_active.eq(1),
                    NextState("IDLE"),
                ),
            ).Elif(run_is_lut,
                If(run_can_reuse_lut,
                    pw_kick_pulse.eq(1),
                    clr_ld_active.eq(1),
                    NextState("IDLE"),
                ).Else(
                    NextState("ISSUE_LUT_CMD"),
                ),
            )

        self.comb += ld_act_step.eq(
            Mux(run_tile_blocked_in, Constant(tm * tk, 32), Constant(tk, 32))
        )

        ld_fsm.act("IDLE",
            If(start_main,
                NextValue(eff_m,          run_effm),
                NextValue(act_words_eff,  run_effm * act_row_words),
                NextValue(ld_k_rem,       run_k_len),
                NextValue(ld_kt_idx,      0),
                NextValue(ld_act_off,     0),
                NextValue(ld_act_dma_off, 0),
                NextValue(ld_w_off,       0),
                NextValue(ld_buf,         0),
                ld_idle_chain,
            )
        )

        # 1. Load Epilogue Table (`12 * TN` bytes; `16B`/`24B` aligned for `BMM`/`ELEMWISE`).
        ld_rd_data_rdy = Signal()
        main_rdy_expr  = ld_rd_data_rdy
        if enable_k_prefetch:
            main_rdy_expr = main_rdy_expr | k_prefetch.rd_data_ready
        if has_pointwise:
            main_rdy_expr = main_rdy_expr | self.pointwise.ld_rd_data_rdy | self.pointwise.cp_rd_data_rdy
        if has_spatial2d:
            main_rdy_expr = main_rdy_expr | self.spatial2d.rd_data_ready
        if has_transformer:
            main_rdy_expr = main_rdy_expr | self.transpose.rd_data_ready
        self.comb += main_rd_data.ready.eq(main_rdy_expr)

        ld_fsm.act("ISSUE_EPI_CMD",
            *act_issue_dma_cmd(
                legacy_rd_cmd,
                base      = run_epi_base,
                row_bytes = self.epi_buf.cmd_bytes,
                onchip    = run_epi_onchip,
                dma_err   = dma_err_r,
                on_ready  = [
                    self.epi_buf.load_reset.eq(1),
                    NextState("LOAD_EPI"),
                ],
            ),
        )

        ld_fsm.act("LOAD_EPI",
            ld_rd_data_rdy.eq(self.epi_buf.rd_data_ready_unit),
            If(dma_err_r,
                NextState("IDLE"),
            ).Elif(main_rd_data.valid,
                self.epi_buf.load_step.eq(1),
                If(self.epi_buf.load_done,
                    *after_epi_next,
                ),
            ),
        )

        # 2. Shared 256B LUT Table Load (`FUSED_LUT` & standalone `LUT_ACT`).
        if has_pointwise:
            ld_fsm.act("ISSUE_LUT_CMD",
                *act_issue_dma_cmd(
                    legacy_rd_cmd,
                    base        = lut_req_addr,
                    row_bytes   = 256,
                    onchip      = lut_req_onchip,
                    dma_err     = dma_err_r,
                    extra_stmts = [lut_invalidate.eq(1)],
                    on_ready    = [
                        lut_load_reset.eq(1),
                        NextState("LOAD_LUT"),
                    ],
                ),
            )

            ld_fsm.act("LOAD_LUT",
                ld_rd_data_rdy.eq(self.lut_buf.beat_done),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(main_rd_data.valid,
                    lut_load_step.eq(1),
                    If(self.lut_buf.load_done,
                        If(run_is_pw,
                            pw_kick_pulse.eq(1),
                            clr_ld_active.eq(1),
                            NextState("IDLE"),
                        ).Else(
                            *post_epi_lut_branch,
                        ),
                    ),
                ),
            )

        if enable_k_prefetch:
            ld_fsm.act("PF_WAIT_DONE",
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(k_prefetch.cfg_err_pulse | k_prefetch.tag_err,
                    ld_set_cfg_err.eq(1),
                    clr_ld_active.eq(1),
                    NextState("IDLE"),
                ).Elif(k_prefetch.done_pulse,
                    clr_ld_active.eq(1),
                    NextState("IDLE"),
                ),
            )

        if has_spatial2d:
            self.comb += self.spatial2d.im2col_kt.eq(ld_kt_idx)

            ld_fsm.act("WAIT_IM2COL_ACT",
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(self.spatial2d.im2col_done,
                    NextState("ISSUE_W_CMD"),
                ),
            )

            ld_fsm.act("WAIT_SP_REDUCE",
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(self.spatial2d.reduce_done,
                    set_sp_reduce.eq(1),
                    clr_ld_active.eq(1),
                    NextState("IDLE"),
                ),
            )

        if has_transformer:
            self.comb += self.transpose.bmm_kt.eq(ld_kt_idx)

            ld_fsm.act("WAIT_BMM_B",
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(self.transpose.bmm_done,
                    legacy_set_buf.eq(1),
                    NextValue(ld_buf,         legacy_2slot_toggle_expr(ld_buf)),
                    NextValue(ld_k_rem,       ld_k_rem - tk),
                    NextValue(ld_kt_idx,      ld_kt_idx + 1),
                    NextValue(ld_act_off,     ld_act_off + tk),
                    NextValue(ld_act_dma_off, ld_act_dma_off + ld_act_step),
                    NextState("CHECK_KTILE"),
                ),
            )

            ld_fsm.act("WAIT_TRANS_2D",
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(self.transpose.tr_done,
                    set_trans_done.eq(1),
                    clr_ld_active.eq(1),
                    NextState("IDLE"),
                ),
            )

        # 3. GEMM / BMM Loader K-Tile Loop & Ping-Pong Slot Wait.
        w_cmd_prefetched = Signal()
        check_issue_act = [
            *drive_dma_cmd_2d(
                legacy_rd_cmd,
                run_in_base + ld_act_dma_off,
                tk,
                eff_m,
                run_in_row_stride,
                onchip=run_in_onchip,
            ),
            NextValue(act_wr_cnt,       0),
            NextValue(w_cmd_prefetched, 0),
            If(legacy_rd_cmd.ready,
                NextState("LOAD_ACT"),
            ).Else(
                NextState("ISSUE_ACT_CMD"),
            ),
        ]

        ld_fsm.act("CHECK_KTILE",
            If(dma_err_r,
                NextState("IDLE"),
            ).Elif(ld_k_rem == 0,
                clr_ld_active.eq(1),
                NextState("IDLE"),
            ).Elif(ld_k_rem < tk,
                ld_set_cfg_err.eq(1),
                clr_ld_active.eq(1),
                NextState("IDLE"),
            ).Elif(~ld_buf_busy,
                *(
                    [
                        If(run_is_gemm_im2col,
                            self.spatial2d.im2col_start.eq(1),
                            NextState("WAIT_IM2COL_ACT"),
                        ).Else(
                            *check_issue_act,
                        )
                    ]
                    if has_spatial2d else
                    check_issue_act
                ),
            ),
        )

        # 4. Load Activation Sub-Tile (`eff_m` rows x `TK` bytes) & Pipeline Weight `rd_cmd`.
        if has_lowbit and lowbit_geom_ok:
            w8_tile_bytes = tn * tk
            w4_tile_bytes = (tn * tk) // 2
            w4_words      = w_total_words // 2
            w4_beats_pw   = beats_per_wstep if double_k_4b else max(1, beats_per_wstep // 2)
            w4_max_w_idx  = (w4_words // w4_beats_pw) - 1

            ld_grp_kt_cnt      = Signal(5)
            grp_kt_period      = Signal(6)
            ld_is_grp_head     = Signal()
            grp_beat_cnt       = Signal(max(1, bits_for(max(1, grp_hdr_beats - 1))))
            legacy_grp_hdr_we  = Signal()
            legacy_grp_copy_en = Signal()
            cur_w_bytes        = Signal(32)
            eff_max_w_bank     = Signal(w_bank_sel_bits)
            eff_max_w_idx      = Signal(w_bank_addr_bits)

            self.comb += [
                self.w_buf.grp_beat_cnt.eq(
                    Mux(pf_running_r, k_prefetch.grp_beat_cnt, grp_beat_cnt)
                    if enable_k_prefetch else grp_beat_cnt
                ),
                self.w_buf.grp_hdr_we.eq(
                    Mux(pf_running_r, k_prefetch.grp_hdr_we, legacy_grp_hdr_we)
                    if enable_k_prefetch else legacy_grp_hdr_we
                ),
                self.w_buf.grp_copy_en.eq(
                    Mux(pf_running_r, k_prefetch.grp_copy_en, legacy_grp_copy_en)
                    if enable_k_prefetch else legacy_grp_copy_en
                ),
                grp_kt_period.eq(Constant(1, 6) << run_grp_shift[0:3]),
                ld_is_grp_head.eq(run_grp_quant & (ld_grp_kt_cnt == 0)),
                cur_w_bytes.eq(
                    Mux(
                        run_w_4b,
                        Mux(
                            ld_is_grp_head,
                            Constant(grp_hdr_bytes + w4_tile_bytes, 32),
                            Constant(w4_tile_bytes, 32),
                        ),
                        Constant(w8_tile_bytes, 32),
                    )
                ),
                eff_max_w_bank.eq(
                    Mux(
                        run_w_4b,
                        Constant(w4_beats_pw - 1, w_bank_sel_bits),
                        Constant(beats_per_wstep - 1, w_bank_sel_bits),
                    )
                ),
                eff_max_w_idx.eq(
                    Mux(
                        run_w_4b,
                        Constant(w4_max_w_idx, w_bank_addr_bits),
                        Constant((w_total_words // beats_per_wstep) - 1, w_bank_addr_bits),
                    )
                ),
            ]

            self.sync += If(start_main, ld_grp_kt_cnt.eq(0))

            req_w_bytes     = cur_w_bytes
            enter_w_data_st = [
                NextValue(w_wr_idx,     0),
                NextValue(w_wr_bank,    0),
                NextValue(grp_beat_cnt, 0),
                If(ld_is_grp_head,
                    NextState("LOAD_GRP_HDR"),
                ).Else(
                    If(run_grp_quant,
                        legacy_grp_copy_en.eq(1),
                    ),
                    NextState("LOAD_W"),
                ),
            ]
        else:
            req_w_bytes     = Constant(tn * tk, 32)
            enter_w_data_st = [
                NextValue(w_wr_idx,  0),
                NextValue(w_wr_bank, 0),
                NextState("LOAD_W"),
            ]

        ld_fsm.act("ISSUE_ACT_CMD",
            *act_issue_dma_cmd(
                legacy_rd_cmd,
                base       = run_in_base + ld_act_dma_off,
                row_bytes  = tk,
                num_rows   = eff_m,
                row_stride = run_in_row_stride,
                onchip     = run_in_onchip,
                dma_err    = dma_err_r,
                on_ready   = [
                    NextValue(act_wr_cnt,       0),
                    NextValue(w_cmd_prefetched, 0),
                    NextState("LOAD_ACT"),
                ],
            ),
        )

        gemm_after_act = [
            If(w_cmd_prefetched | legacy_rd_cmd.ready,
                *enter_w_data_st,
            ).Else(
                NextState("ISSUE_W_CMD"),
            )
        ]

        ld_fsm.act("LOAD_ACT",
            ld_rd_data_rdy.eq(1),
            If(~dma_err_r & run_is_gemm & ~w_cmd_prefetched,
                *drive_dma_cmd_1d(legacy_rd_cmd, run_weight_base + ld_w_off, req_w_bytes, onchip=run_weight_onchip),
                If(legacy_rd_cmd.ready,
                    NextValue(w_cmd_prefetched, 1),
                ),
            ),
            If(dma_err_r,
                NextState("IDLE"),
            ).Elif(main_rd_data.valid,
                act_wr_en.eq(1),
                If(act_wr_cnt == (act_words_eff - 1),
                    *(
                        [
                            If(run_is_bmm,
                                self.transpose.bmm_start.eq(1),
                                NextState("WAIT_BMM_B"),
                            ).Else(
                                *gemm_after_act,
                            )
                        ]
                        if has_transformer else
                        gemm_after_act
                    ),
                ).Else(
                    NextValue(act_wr_cnt, act_wr_cnt + 1),
                ),
            ),
        )

        after_load_w_next = [
            If(ld_k_rem == tk,
                clr_ld_active.eq(1),
                NextState("IDLE"),
            ).Elif(
                (ld_k_rem >= (2 * tk)) &
                ~other_ld_buf_busy &
                (~run_is_gemm_im2col if has_spatial2d else Constant(1, 1)),
                NextState("ISSUE_ACT_CMD"),
            ).Else(
                NextState("CHECK_KTILE"),
            )
        ]

        # 5. Load Packed Weight Sub-Tile (`TN * TK` bytes for 8b, `(TN * TK) // 2` + GroupHeader for 4b).
        if has_lowbit and lowbit_geom_ok:
            ld_fsm.act("ISSUE_W_CMD",
                *act_issue_dma_cmd(
                    legacy_rd_cmd,
                    base      = run_weight_base + ld_w_off,
                    row_bytes = cur_w_bytes,
                    onchip    = run_weight_onchip,
                    dma_err   = dma_err_r,
                    on_ready  = enter_w_data_st,
                ),
            )

            ld_fsm.act("LOAD_GRP_HDR",
                ld_rd_data_rdy.eq(1),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(main_rd_data.valid,
                    legacy_grp_hdr_we.eq(1),
                    If(grp_beat_cnt == (grp_hdr_beats - 1),
                        NextState("LOAD_W"),
                    ).Else(
                        NextValue(grp_beat_cnt, grp_beat_cnt + 1),
                    ),
                ),
            )

            ld_fsm.act("LOAD_W",
                ld_rd_data_rdy.eq(1),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(main_rd_data.valid,
                    w_wr_en.eq(1),
                    If(w_wr_bank == eff_max_w_bank,
                        NextValue(w_wr_bank, 0),
                        If(w_wr_idx == eff_max_w_idx,
                            legacy_set_buf.eq(1),
                            NextValue(ld_buf,         legacy_2slot_toggle_expr(ld_buf)),
                            NextValue(ld_k_rem,       ld_k_rem - tk),
                            NextValue(ld_kt_idx,      ld_kt_idx + 1),
                            NextValue(ld_act_off,     ld_act_off + tk),
                            NextValue(ld_act_dma_off, ld_act_dma_off + ld_act_step),
                            NextValue(ld_w_off,       ld_w_off + cur_w_bytes),
                            If(run_grp_quant,
                                If((ld_grp_kt_cnt + 1) >= grp_kt_period,
                                    NextValue(ld_grp_kt_cnt, 0),
                                ).Else(
                                    NextValue(ld_grp_kt_cnt, ld_grp_kt_cnt + 1),
                                ),
                            ),
                            *after_load_w_next,
                        ).Else(
                            NextValue(w_wr_idx, w_wr_idx + 1),
                        ),
                    ).Else(
                        NextValue(w_wr_bank, w_wr_bank + 1),
                    ),
                ),
            )
        else:
            ld_fsm.act("ISSUE_W_CMD",
                *act_issue_dma_cmd(
                    legacy_rd_cmd,
                    base      = run_weight_base + ld_w_off,
                    row_bytes = tn * tk,
                    onchip    = run_weight_onchip,
                    dma_err   = dma_err_r,
                    on_ready  = enter_w_data_st,
                ),
            )

            ld_fsm.act("LOAD_W",
                ld_rd_data_rdy.eq(1),
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(main_rd_data.valid,
                    w_wr_en.eq(1),
                    If(w_wr_bank == (beats_per_wstep - 1),
                        NextValue(w_wr_bank, 0),
                        If(w_wr_idx == ((w_total_words // beats_per_wstep) - 1),
                            legacy_set_buf.eq(1),
                            NextValue(ld_buf,         legacy_2slot_toggle_expr(ld_buf)),
                            NextValue(ld_k_rem,       ld_k_rem - tk),
                            NextValue(ld_kt_idx,      ld_kt_idx + 1),
                            NextValue(ld_act_off,     ld_act_off + tk),
                            NextValue(ld_act_dma_off, ld_act_dma_off + ld_act_step),
                            NextValue(ld_w_off,       ld_w_off + (tn * tk)),
                            *after_load_w_next,
                        ).Else(
                            NextValue(w_wr_idx, w_wr_idx + 1),
                        ),
                    ).Else(
                        NextValue(w_wr_bank, w_wr_bank + 1),
                    ),
                ),
            )

        # ------------------------------------------------------------------------------------------
        # B. Matrix / Spatial2D Compute & Parallel Epilogue Drain FSM (`cp_fsm`)
        # ------------------------------------------------------------------------------------------
        cp_buf_avail    = Signal()
        comp_overwrite  = Signal()
        pe_issuing      = Signal()
        other_buf_avail = Signal()
        comp_ks_step    = Signal(ks_bits + 1)
        comp_ks_last    = Signal(ks_bits)
        pe_pipe_busy    = Signal()

        self.comb += [
            cp_buf_avail.eq(self.slot_tracker.query_cp_avail),
            other_buf_avail.eq(self.slot_tracker.query_next_cp_avail),
            comp_overwrite.eq(run_accum_init & first_ktile & (comp_ks == 0)),
            self.pe.ce.eq(1),
            self.pe.valid_i.eq(pe_s0_valid),
            self.pe.tag_i.eq(Cat(pe_s0_m, pe_s0_ng, pe_s0_init)),
            comp_ks_step.eq(
                Mux(run_w_4b, Constant(2, ks_bits + 1), Constant(1, ks_bits + 1))
                if (has_lowbit and double_k_4b) else
                Constant(1, ks_bits + 1)
            ),
            comp_ks_last.eq(
                Mux(run_w_4b, Constant(k_steps - 2, ks_bits), Constant(k_steps - 1, ks_bits))
                if (has_lowbit and double_k_4b) else
                Constant(k_steps - 1, ks_bits)
            ),
            pe_pipe_busy.eq(
                mem_s0_valid | mem_s1_valid | pe_s0_valid | self.pe.s1_valid | self.pe.valid_o |
                (self.unpack.pipe_busy_o if has_lowbit else 0)
            ),
        ]
        # 3-cycle read-to-PE front-end (`pe_issuing -> mem_s0` BRAM read -> `mem_s1` BRAM-out FF -> `pe_s0`).
        self.sync += [
            If(tile_rst | abort_tile,
                mem_s0_valid.eq(0),
                mem_s1_valid.eq(0),
                pe_s0_valid.eq(0),
            ).Else(
                mem_s0_valid.eq(pe_issuing),
                mem_s0_m.eq(comp_m),
                mem_s0_ng.eq(comp_ng),
                mem_s0_init.eq(comp_overwrite),
                mem_s1_valid.eq(mem_s0_valid),
                mem_s1_m.eq(mem_s0_m),
                mem_s1_ng.eq(mem_s0_ng),
                mem_s1_init.eq(mem_s0_init),
                pe_s0_valid.eq(mem_s1_valid),
                pe_s0_m.eq(mem_s1_m),
                pe_s0_ng.eq(mem_s1_ng),
                pe_s0_init.eq(mem_s1_init),
                pe_s0_act.eq(self.act_buf.act_slice_r),
                pe_s0_act_hi.eq(Mux(run_w_4b, self.act_buf.act_hi_r, Constant(0, simd_bits))),
                pe_s0_w_vec.eq(self.w_buf.w_step_r),
            )
        ]

        cp_idle_chain = If(run_is_mat, NextState("WAIT_BUF"))
        if has_transformer:
            cp_idle_chain = cp_idle_chain.Elif(run_is_trans, NextState("TRANS_WAIT_DONE"))
        if has_spatial2d:
            cp_idle_chain = cp_idle_chain.Elif(run_is_sp_reduce, NextState("SP_WAIT_REDUCE"))

        cp_fsm.act("IDLE",
            If(start_main & ~run_is_pw,
                NextValue(cp_k_rem,    run_k_len),
                NextValue(cp_buf,      0),
                NextValue(first_ktile, 1),
                cp_idle_chain,
            )
        )

        if has_transformer:
            cp_fsm.act("TRANS_WAIT_DONE",
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(trans_done_rdy,
                    NextState("WAIT_WR_DONE"),
                ),
            )

        if has_spatial2d:
            cp_fsm.act("SP_WAIT_REDUCE",
                If(dma_err_r,
                    NextState("IDLE"),
                ).Elif(sp_reduce_rdy,
                    If(run_accum_out,
                        NextState("ISSUE_WR_CMD"),
                    ).Elif(~ld_active_reg,
                        cp_set_done.eq(1),
                        NextState("IDLE"),
                    ),
                ),
            )

        cp_fsm.act("WAIT_BUF",
            If(dma_err_r,
                NextState("IDLE"),
            ).Elif(cfg_err_reg,
                cp_set_done.eq(1),
                NextState("IDLE"),
            ).Elif(cp_k_rem == 0,
                NextState("FLUSH_PE"),
            ).Elif(cp_buf_avail,
                NextValue(comp_ks, 0),
                NextValue(comp_m,  0),
                NextValue(comp_ng, 0),
                NextState("COMPUTE"),
            ),
        )

        cp_fsm.act("COMPUTE",
            If(dma_err_r,
                NextState("IDLE"),
            ).Else(
                pe_issuing.eq(1),
                If(comp_ng == (n_groups - 1),
                    NextValue(comp_ng, 0),
                    If(comp_m == (eff_m - 1),
                        NextValue(comp_m, 0),
                        If(comp_ks == comp_ks_last,
                            clr_buf.eq(1),
                            NextValue(cp_buf,      next_cp_buf),
                            NextValue(first_ktile, 0),
                            NextValue(cp_k_rem,    cp_k_rem - tk),
                            If(cp_k_rem == tk,
                                NextState("FLUSH_PE"),
                            ).Elif(other_buf_avail,
                                NextValue(comp_ks, 0),
                                NextState("COMPUTE"),
                            ).Else(
                                NextState("WAIT_BUF"),
                            ),
                        ).Else(
                            NextValue(comp_ks, comp_ks + comp_ks_step),
                        ),
                    ).Else(
                        NextValue(comp_m, comp_m + 1),
                    ),
                ).Else(
                    NextValue(comp_ng, comp_ng + 1),
                ),
            ),
        )

        cp_fsm.act("FLUSH_PE",
            If(dma_err_r,
                NextState("IDLE"),
            ).Elif(~pe_pipe_busy,
                If(run_accum_out,
                    NextState("ISSUE_WR_CMD"),
                ).Elif(~ld_active_reg,
                    cp_set_done.eq(1),
                    NextState("IDLE"),
                ),
            ),
        )

        # Shared `RequantEpilogue + FUSED_LUT` Drain & `OutputWordPacker` Wiring -------------------
        epi_sink_ready    = Signal()
        epi_source_valid  = Signal()
        epi_source_ready  = Signal()
        epi_source_last   = Signal()
        epi_sink_last     = Signal()
        in_gemm_drain_r   = Signal()
        in_pw_drain       = Signal()
        in_any_epi_drain  = Signal()
        gemm_out_ready    = Signal()
        pack_sink_rdy     = Signal()
        dr0_src_last      = Signal()
        dr0_feed_avail    = Signal()
        dr0_next_last     = Signal()
        gemm_pack_clear   = Signal()
        gemm_pack_push_en = Signal()

        cp_fsm.act("ISSUE_WR_CMD",
            *act_issue_dma_cmd(
                gemm_wr_cmd,
                base       = run_out_base,
                row_bytes  = (
                    Mux(run_out_is_i32, Constant(tn * 4, 32), Constant(tn, 32))
                    if has_out_i32 else
                    tn
                ),
                num_rows   = eff_m,
                row_stride = run_out_row_stride,
                onchip     = run_out_onchip,
                dma_err    = dma_err_r,
                on_ready   = [
                    gemm_pack_clear.eq(1),
                    NextValue(out_m,           0),
                    NextValue(out_n_vec,       0),
                    NextValue(feed_done,       0),
                    NextValue(in_gemm_drain_r, 1),
                    NextState("DRAIN_OUT"),
                ],
            ),
        )

        epi_out_valid = Signal()
        epi_out_last  = Signal()
        epi_8b_valid  = Mux(run_fused_lut, s5_valid, epi_source_valid) if has_pointwise else epi_source_valid
        epi_8b_last   = Mux(run_fused_lut, s5_last,  epi_source_last)  if has_pointwise else epi_source_last
        self.comb += [
            in_gemm_drain.eq(in_gemm_drain_r),
            in_pw_drain.eq(self.pointwise.in_pw_drain_o if has_pointwise else 0),
            in_any_epi_drain.eq(in_gemm_drain | in_pw_drain),
            gemm_out_ready.eq(in_gemm_drain & self.packer.push_ready),
            pack_sink_rdy.eq(in_any_epi_drain & self.packer.push_ready),
            s5_ce.eq(~s5_valid | pack_sink_rdy),
            epi_source_ready.eq(
                Mux(run_fused_lut, in_any_epi_drain & s5_ce, pack_sink_rdy)
                if has_pointwise else
                pack_sink_rdy
            ),
            epi_sink_ready.eq(self.epilogues[0].sink.ready),
            epi_source_valid.eq(self.epilogues[0].source.valid),
            epi_source_last.eq(self.epilogues[0].source.last),
            epi_out_valid.eq(Mux(run_out_is_i32, dr_rd_valid, epi_8b_valid) if has_out_i32 else epi_8b_valid),
            epi_out_last.eq(Mux(run_out_is_i32, dr_rd_last, epi_8b_last)    if has_out_i32 else epi_8b_last),
            dr0_ce.eq(
                Mux(run_out_is_i32, ~dr_rd_valid | gemm_out_ready, ~dr0_valid | epi_sink_ready)
                if has_out_i32 else
                (~dr0_valid | epi_sink_ready)
            ),
            dr0_src_last.eq((out_m == (eff_m - 1)) & (out_n_vec == (n_vecs - 1))),
            dr0_feed_avail.eq(
                Mux(in_pw_drain, self.pointwise.epi_feed_avail_o, dr_s1_valid)
                if has_pointwise else
                dr_s1_valid
            ),
            dr0_next_last.eq(
                Mux(in_pw_drain, self.pointwise.epi_sink_last_o, dr_s1_last)
                if has_pointwise else
                dr_s1_last
            ),
            epi_sink_last.eq(dr0_last),
            self.packer.wr_ready.eq(cp_wr_data.ready),
            self.packer.mode_i32.eq((in_gemm_drain & run_out_is_i32) if has_out_i32 else 0),
            *[
                self.packer.in_words[d].eq(dr_rd_acc[d] if has_out_i32 else 0)
                for d in range(drain_lanes)
            ],
            cp_wr_data.data.eq(self.packer.wr_data),
            cp_wr_data.last.eq(self.packer.wr_last),
        ]

        if has_pointwise:
            self.comb += [
                self.packer.clear.eq(
                    tile_rst | abort_tile | launch_go |
                    gemm_pack_clear | self.pointwise.pack_clear_o
                ),
                # Phase 2 writeback decoupling (ADR-0027 §2.2): clear `wr_data_skid` ONLY on
                # fault/abort/reset boundaries; never clear on tile/chunk launch (`launch_go`,
                # `gemm_pack_clear`, or `pointwise.pack_clear_o`).
                wr_data_skid.clear.eq(tile_rst | abort_tile),
                self.packer.push_en.eq(gemm_pack_push_en | self.pointwise.pack_push_en_o),
                self.packer.push_last.eq(
                    Mux(active_pw_op, self.pointwise.pack_push_last_o, epi_out_last)
                ),
                cp_wr_data.valid.eq(
                    (in_gemm_drain | self.pointwise.wr_stream_en_o) & self.packer.wr_valid
                ),
                self.pointwise.dr0_ce_i.eq(dr0_ce),
                self.pointwise.epi_source_valid_i.eq(epi_out_valid),
                self.pointwise.epi_source_last_i.eq(epi_out_last),
                self.pointwise.pack_wr_valid_i.eq(self.packer.wr_valid),
                self.pointwise.pack_chunk_last_i.eq(self.packer.chunk_last),
                self.pointwise.pack_last_done_i.eq(self.packer.last_done),
            ]
        else:
            self.comb += [
                self.packer.clear.eq(
                    tile_rst | abort_tile | launch_go | gemm_pack_clear
                ),
                wr_data_skid.clear.eq(tile_rst | abort_tile),
                self.packer.push_en.eq(gemm_pack_push_en),
                self.packer.push_last.eq(epi_out_last),
                cp_wr_data.valid.eq(in_gemm_drain & self.packer.wr_valid),
            ]

        self.sync += [
            # CTL-1a: keep clear-priority valid updates separate from reset-less data/last
            # loads. Data/last registers load under exactly `dr0_ce` (or `s5_ce` for `s5_last`),
            # removing tile_rst/abort_tile/launch_go/in_drain terms from their clock enables;
            # cleared valid bits still make any simultaneously loaded data unobservable.
            If(tile_rst | abort_tile | launch_go | ~in_gemm_drain,
                dr_rd_valid.eq(0),
                dr_s1_valid.eq(0),
            ).Elif(dr0_ce,
                dr_rd_valid.eq(~feed_done),
                dr_s1_valid.eq(dr_rd_valid),
            ),
            If(tile_rst | abort_tile | launch_go | ~in_any_epi_drain,
                dr0_valid.eq(0),
            ).Elif(dr0_ce,
                dr0_valid.eq(dr0_feed_avail),
            ),
            If(tile_rst | abort_tile | launch_go | ~in_any_epi_drain | ~run_fused_lut,
                s5_valid.eq(0),
            ).Elif(s5_ce,
                s5_valid.eq(in_any_epi_drain & epi_source_valid),
            ),
            If(dr0_ce,
                dr_rd_last.eq(dr0_src_last),
                *[dr_rd_acc[d].eq(gemm_acc_vec[d]) for d in range(drain_lanes)],
                dr_s1_last.eq(dr_rd_last),
                *[dr_s1_acc[d].eq(dr_rd_acc[d]) for d in range(drain_lanes)],
                *[dr_s1_bias[d].eq(self.epi_buf.bias_o[d]) for d in range(drain_lanes)],
                *[dr_s1_mult[d].eq(self.epi_buf.mult_o[d]) for d in range(drain_lanes)],
                *[dr_s1_shift[d].eq(self.epi_buf.shift_o[d]) for d in range(drain_lanes)],
                dr0_last.eq(dr0_next_last),
                *[dr0_acc[d].eq(dr0_acc_c[d]) for d in range(drain_lanes)],
                *[dr0_corr_a[d].eq(dr0_corra_c[d]) for d in range(drain_lanes)],
                *[dr0_corr_b[d].eq(dr0_corrb_c[d]) for d in range(drain_lanes)],
                *[dr0_bias[d].eq(dr0_bias_c[d]) for d in range(drain_lanes)],
                *[dr0_mult[d].eq(dr0_mult_c[d]) for d in range(drain_lanes)],
                *[dr0_shift[d].eq(dr0_sh_c[d]) for d in range(drain_lanes)],
            ),
            If(s5_ce,
                s5_last.eq(epi_source_last),
            ),
        ]

        for d in range(drain_lanes):
            self.comb += [
                self.epilogues[d].sink.valid.eq(
                    in_any_epi_drain & dr0_valid & (~run_out_is_i32 if has_out_i32 else 1)
                ),
                self.epilogues[d].sink.last.eq(epi_sink_last),
                self.epilogues[d].source.ready.eq(epi_source_ready),
            ]

        cp_fsm.act("DRAIN_OUT",
            If(dma_err_r,
                gemm_pack_clear.eq(1),
                NextValue(in_gemm_drain_r, 0),
                NextState("IDLE"),
            ).Else(
                If(~feed_done & dr0_ce,
                    If(out_n_vec == (n_vecs - 1),
                        NextValue(out_n_vec, 0),
                        If(out_m == (eff_m - 1),
                            NextValue(feed_done, 1),
                        ).Else(
                            NextValue(out_m, out_m + 1),
                        ),
                    ).Else(
                        NextValue(out_n_vec, out_n_vec + 1),
                    ),
                ),

                If(self.packer.last_done,
                    NextValue(in_gemm_drain_r, 0),
                    NextState("WAIT_WR_DONE"),
                ),

                If(epi_out_valid & gemm_out_ready,
                    gemm_pack_push_en.eq(1),
                ),
            ),
        )

        cp_fsm.act("WAIT_WR_DONE",
            If(dma_err_r,
                NextState("IDLE"),
            ).Elif(wr_retire_ok & ~ld_active_reg & ~dma_err_any,
                cp_set_done.eq(1),
                NextState("IDLE"),
            ),
        )

        # Performance & Unhidden Stall Counters ----------------------------------------------------
        main_rd_stall   = Signal()
        main_wr_stall   = Signal()
        main_stall      = Signal()
        wr_wait_hs      = Signal()
        rd_grp_hdr_wait = ld_fsm.ongoing("LOAD_GRP_HDR") if (has_lowbit and lowbit_geom_ok) else 0
        rd_lut_wait     = ld_fsm.ongoing("LOAD_LUT")     if has_pointwise                  else 0
        pf_rd_wait      = k_prefetch.rd_wait             if enable_k_prefetch              else 0
        pw_rd_wait      = self.pointwise.rd_wait         if has_pointwise                  else 0
        pw_wr_wait      = self.pointwise.wr_wait         if has_pointwise                  else 0
        rd_wait_states  = (
            ld_fsm.ongoing("LOAD_EPI") |
            rd_lut_wait |
            ld_fsm.ongoing("LOAD_ACT") |
            ld_fsm.ongoing("LOAD_W") |
            rd_grp_hdr_wait |
            pf_rd_wait |
            pw_rd_wait
        )

        sp_rd_stall = self.spatial2d.rd_stall if has_spatial2d else 0
        tr_rd_stall = self.transpose.rd_stall if has_transformer else 0
        tr_wr_stall = self.transpose.wr_stall if has_transformer else 0
        rd_cmd_stall_mask = ld_fsm.ongoing("LOAD_ACT") | (
            (pf_rd_wait & main_rd_data.valid) if enable_k_prefetch else 0
        )
        self.comb += [
            main_rd_stall.eq(
                (base_rd_cmd.valid & ~base_rd_cmd.ready & ~rd_cmd_stall_mask) |
                (rd_wait_states & ~main_rd_data.valid) |
                sp_rd_stall |
                tr_rd_stall
            ),
            main_wr_stall.eq(
                (cp_wr_cmd.valid & ~cp_wr_cmd.ready) |
                (wr_data_up.valid & ~wr_data_up.ready) |
                # In streaming CommandRing mode, `WAIT_WR_DONE` only stalls until local handoff
                # (`wr_local_handed_off`); CommandRing fence/stream-end drain states count any
                # remaining external `~wr_done_safe` wait. Direct-CSR mode waits on `wr_done_safe`.
                (cp_fsm.ongoing("WAIT_WR_DONE") & ~wr_retire_ok) |
                prep_stream_wr_wait |
                (pw_wr_wait & ~wr_done_safe) |
                tr_wr_stall
            ),
            main_stall.eq((main_rd_stall & ~pe_issuing) | main_wr_stall),
            # Actual final-beat handshake progress out of the skid during WAIT_WR_DONE is not a
            # stall; if the downstream sink or external wr_done stalls, wr_wait_hs is 0 and the
            # wait term above counts every cycle from the first.
            wr_wait_hs.eq(cp_fsm.ongoing("WAIT_WR_DONE") & main_wr_data.valid & main_wr_data.ready),
        ]

        stall_expr = main_stall
        if has_transformer:
            stall_expr = Mux(active_norm_op, self.norm_reduce.rd_stall | self.norm_reduce.wr_stall, stall_expr)
        if has_pointwise:
            stall_expr = Mux(active_dma_ops, self.dma_ops.rd_stall | self.dma_ops.wr_stall, stall_expr)
        self.comb += stall_sig.eq(stall_expr & ~wr_wait_hs)

        self.sync += [
            launch_go.eq(0),
            If(self.ctrl.fields.soft_reset,
                busy_reg.eq(0),
                prep_start_r.eq(0),
                active_pw_op.eq(0),
                active_dma_ops.eq(0),
                active_norm_op.eq(0),
                done_reg.eq(0),
                dma_err_reg.eq(0),
                cfg_err_reg.eq(0),
                perf_cyc_reg.eq(0),
                perf_stall_reg.eq(0),
                in_gemm_drain_r.eq(0),
            ).Elif(self.cmdq_abort_i,
                busy_reg.eq(0),
                prep_start_r.eq(0),
                active_pw_op.eq(0),
                active_dma_ops.eq(0),
                active_norm_op.eq(0),
                done_reg.eq(0),
                dma_err_reg.eq(0),
                cfg_err_reg.eq(0),
                in_gemm_drain_r.eq(0),
            ).Elif(abort_dma_tile,
                busy_reg.eq(0),
                prep_start_r.eq(0),
                active_pw_op.eq(0),
                active_dma_ops.eq(0),
                active_norm_op.eq(0),
                dma_err_reg.eq(1),
                done_reg.eq(1),
                in_gemm_drain_r.eq(0),
            ).Elif(abort_cfg_tile,
                busy_reg.eq(0),
                prep_start_r.eq(0),
                active_pw_op.eq(0),
                active_dma_ops.eq(0),
                active_norm_op.eq(0),
                cfg_err_reg.eq(1),
                done_reg.eq(1),
                in_gemm_drain_r.eq(0),
            ).Elif(start_req,
                busy_reg.eq(1),
                prep_start_r.eq(1),
                prep_cfg_ok_r.eq(cfg_ok),
                prep_addr_ovf_r.eq(addr_ovf_err),
                prep_mux_sel_r.eq(mux_sel_expr),
                *[prep_words_r[i].eq(raw_words[i]) for i in range(16)],
                dma_err_reg.eq(0),
                cfg_err_reg.eq(0),
                done_reg.eq(0),
                perf_cyc_reg.eq(0),
                perf_stall_reg.eq(0),
                in_gemm_drain_r.eq(0),
            ).Elif(prep_start_r,
                If(~prep_stream_wr_wait,
                    prep_start_r.eq(0),
                    If(~prep_cfg_ok_r,
                        busy_reg.eq(0),
                        cfg_err_reg.eq(1),
                        done_reg.eq(1),
                    ).Elif(prep_addr_ovf_r,
                        busy_reg.eq(0),
                        dma_err_reg.eq(1),
                        cfg_err_reg.eq(0),
                        done_reg.eq(1),
                    ).Else(
                        busy_reg.eq(1),
                        launch_go.eq(1),
                        active_pw_op.eq(is_pw_op),
                        active_dma_ops.eq(is_dma_op),
                        active_norm_op.eq(is_norm_op),
                        run_is_gemm.eq(is_gemm),
                        run_is_dense_gemm.eq(is_gemm & ~is_gemm_im2col),
                        run_is_bmm.eq(is_bmm_op),
                        run_is_mat.eq(is_mat_op),
                        run_is_trans.eq(is_trans_op),
                        run_is_sp_reduce.eq(is_sp_reduce),
                        run_is_gemm_im2col.eq(is_gemm_im2col),
                        run_is_add.eq(is_add_op),
                        run_is_mul.eq(is_mul_op),
                        run_is_lut.eq(is_lut_op),
                        run_is_pw.eq(is_pw_op),
                        run_in_u8.eq(in_is_u8),
                        run_w_u8.eq(w_is_u8),
                        run_out_u8.eq(out_is_u8),
                        run_out_is_i32.eq(out_is_i32 if has_out_i32 else 0),
                        run_w_4b.eq(w_is_4b),
                        run_w_u4.eq(w_is_u4),
                        run_grp_quant.eq(is_grp_quant),
                        run_grp_shift.eq(grp_shift_cfg),
                        run_accum_init.eq(eff_accum_init),
                        run_accum_out.eq(eff_accum_out),
                        run_per_channel.eq(eff_per_channel),
                        run_fused_lut.eq(eff_fused_lut),
                        run_asym_w_zp.eq(eff_asym_w_zp),
                        run_pool_bypass.eq(pool_bypass_e),
                        run_can_reuse_epi.eq(can_reuse_epi),
                        run_can_reuse_lut.eq(can_reuse_lut),
                        run_sp_cache_reset.eq(eff_sp_cache_reset),
                        run_effm.eq(start_effm),
                        run_in_base.eq(rel_in_base),
                        run_weight_base.eq(rel_w_base),
                        run_epi_base.eq(rel_epi_base),
                        run_out_base.eq(rel_out_base),
                        run_lut_base.eq(rel_lut_base),
                        run_in_onchip.eq(rel_in_onchip),
                        run_weight_onchip.eq(rel_w_onchip),
                        run_epi_onchip.eq(rel_epi_onchip),
                        run_out_onchip.eq(rel_out_onchip),
                        run_lut_onchip.eq(rel_lut_onchip),
                        run_in_row_stride.eq(eff_in_row_stride),
                        run_out_row_stride.eq(eff_out_row_stride),
                        run_k_len.eq(eff_k_len),
                        run_in2_stride.eq(eff_in2_stride),
                        run_zp_i16.eq(zp_i16),
                        run_cmin_i16.eq(cmin_i16),
                        run_cmax_i16.eq(cmax_i16),
                        run_pad_zp_cfg.eq(eff_pad_zp_cfg),
                        run_spatial_cfg.eq(eff_spatial_cfg),
                        run_tile_blocked_in.eq(eff_tile_blocked_in & is_mat_op & ~is_gemm_im2col),
                        cfg_err_reg.eq(0),
                        done_reg.eq(0),
                    ),
                ),
            ).Elif(busy_reg,
                If(~active_pw_op & ~active_dma_ops & ~active_norm_op & ld_set_cfg_err,
                    cfg_err_reg.eq(1),
                ),
                If(op_done,
                    busy_reg.eq(0),
                    done_reg.eq(1),
                ).Else(
                    perf_cyc_reg.eq(perf_cyc_reg + 1),
                    If(stall_sig,
                        perf_stall_reg.eq(perf_stall_reg + 1),
                    ),
                ),
            ),
        ]

        # Monotonic lifetime 64-bit busy/stall counters (split 32-bit low + carry to high for
        # timing; reset ONLY on hardware/clock-domain reset, never on soft_reset/abort/start).
        self.sync += [
            If(total_busy_inc,
                self.total_busy_cycles_lo.eq(self.total_busy_cycles_lo + 1),
                If(self.total_busy_cycles_lo == 0xFFFFFFFF,
                    self.total_busy_cycles_hi.eq(self.total_busy_cycles_hi + 1),
                ),
            ),
            If(total_stall_inc,
                self.total_stall_cycles_lo.eq(self.total_stall_cycles_lo + 1),
                If(self.total_stall_cycles_lo == 0xFFFFFFFF,
                    self.total_stall_cycles_hi.eq(self.total_stall_cycles_hi + 1),
                ),
            ),
        ]
