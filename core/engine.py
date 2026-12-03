#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Bus-independent Output-Stationary GEMM/Conv Tile Engine & CSR bank for LiteXNN (Unit U4)."""

import math

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream
from litex.soc.interconnect.csr import *

from litexnn.common import DType, HardwareConfig, align_up
from litexnn.core.pe import SIMDPEArray
from litexnn.core.accum import TileAccumulator
from litexnn.core.epilogue import RequantEpilogue


# Stream Layouts -----------------------------------------------------------------------------------

DMA_CMD_LAYOUT = [
    ("base",       32),
    ("row_bytes",  32),
    ("num_rows",   16),
    ("row_stride", 32),
]


# Tile Engine --------------------------------------------------------------------------------------

class TileEngine(LiteXModule):
    """Output-Stationary `[TM, TN]` GEMM/Conv Tile Engine with hardware K-reduction loop.

    Communicates with external memory exclusively through bus-agnostic 2D strided DMA command
    and data streams (`rd_cmd`, `rd_data`, `wr_cmd`, `wr_data`, `wr_done`, `dma_err`) so the
    identical compute datapath runs unchanged over `LiteDRAMNativePort`, `Wishbone`, or standalone
    simulation stream drivers.
    """
    def __init__(self, cfg: HardwareConfig | None = None):
        if cfg is None:
            cfg = HardwareConfig()
        cfg.validate()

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

        self.cfg = cfg

        # Bus-agnostic DMA stream & handshake ports.
        self.rd_cmd     = stream.Endpoint(DMA_CMD_LAYOUT)
        self.rd_data    = stream.Endpoint([("data", cfg.dma_bus_width)])
        self.wr_cmd     = stream.Endpoint(DMA_CMD_LAYOUT)
        self.wr_data    = stream.Endpoint([("data", cfg.dma_bus_width)])
        self.wr_done    = Signal(reset=1)
        self.dma_err    = Signal()
        self.soft_reset = Signal()
        self.irq        = Signal()

        # Capability CSRs (Read-Only).
        self.caps0      = CSRStatus(32, reset=cfg.hw_caps_word0, description="Hardware capabilities word 0: [31:24]=abi, [23:16]=simd_k, [15:8]=lanes_n, [7:0]=dma_bytes.")
        self.caps1      = CSRStatus(32, reset=cfg.hw_caps_word1, description="Hardware capabilities word 1: [31:24]=tile_m, [23:16]=tile_n, [15:8]=tile_k, [7:0]=num_engines.")
        self.dtype_mask = CSRStatus(32, reset=cfg.dtype_mask,    description="Bitmask of supported DType encodings (bit `d` = 1 when DType `d` is supported).")

        # Control & Status CSRs.
        self.ctrl = CSRStorage(fields=[
            CSRField("start",      offset=0, size=1, pulse=True, description="Pulse 1 to start `[TM, TN]` tile execution."),
            CSRField("soft_reset", offset=1, size=1, pulse=True, description="Pulse 1 to reset tile FSM, flags, and performance counters."),
            CSRField("irq_enable", offset=2, size=1, reset=0,    description="Enable level interrupt output `irq` while `status.done == 1`."),
        ])
        self.status = CSRStatus(fields=[
            CSRField("busy",    offset=0, size=1, description="1 while Tile Engine is executing a tile."),
            CSRField("done",    offset=1, size=1, description="1 when the last started tile has completed (and writes drained)."),
            CSRField("dma_err", offset=2, size=1, description="1 if TensorDMA reported an alignment or bus error."),
            CSRField("cfg_err", offset=3, size=1, description="1 if tile configuration (`k_len`, `m_valid`, or `dtype`) was invalid."),
        ])
        self.flags = CSRStorage(fields=[
            CSRField("accum_init",  offset=0,  size=1, reset=1,               description="1 to overwrite accumulator on first K-step; 0 to accumulate onto existing partial sum."),
            CSRField("accum_out",   offset=1,  size=1, reset=1,               description="1 to run epilogue requantization and write `[TM, TN]` INT8 tile to `out_base`."),
            CSRField("per_channel", offset=2,  size=1, reset=1,               description="1 to index per-channel epilogue record `n`; 0 to broadcast record `0`."),
            CSRField("in_dtype",    offset=8,  size=4, reset=int(DType.INT8), description="Input activation element DType code."),
            CSRField("w_dtype",     offset=12, size=4, reset=int(DType.INT8), description="Weight element DType code."),
            CSRField("m_valid",     offset=16, size=8, reset=0,               description="Active row count in [1..TILE_M]; 0 selects full TILE_M."),
        ])

        # Tile Address & Dimension CSRs.
        self.in_base        = CSRStorage(32, description="Activation sub-matrix byte base offset in DMA memory.")
        self.weight_base    = CSRStorage(32, description="Packed weight tile byte base offset in DMA memory.")
        self.epi_base       = CSRStorage(32, description="Channel epilogue table (`12 * TN` bytes) base offset in DMA memory.")
        self.out_base       = CSRStorage(32, description="Output sub-matrix byte base offset in DMA memory.")
        self.in_row_stride  = CSRStorage(32, description="Input matrix row byte stride (`K_padded` bytes).")
        self.out_row_stride = CSRStorage(32, description="Output matrix row byte stride (`N_padded` bytes).")
        self.k_len          = CSRStorage(32, description="Total reduction depth `K` for this tile call (multiple of `TILE_K`).")
        self.quant_cfg      = CSRStorage(fields=[
            CSRField("out_zp",    offset=0,  size=8, reset=0,    description="Output zero-point (signed int8)."),
            CSRField("clamp_min", offset=8,  size=8, reset=0x80, description="Output minimum clamp bound (signed int8, default -128)."),
            CSRField("clamp_max", offset=16, size=8, reset=0x7F, description="Output maximum clamp bound (signed int8, default +127)."),
        ])

        # Performance Telemetry CSRs (Read-Only).
        self.perf_cycles       = CSRStatus(32, description="Total clock cycles elapsed during the most recent tile execution.")
        self.perf_stall_cycles = CSRStatus(32, description="DMA command/data stall cycles elapsed during the most recent tile execution.")

        # Datapath Submodules.
        tm          = cfg.tile_m
        tn          = cfg.tile_n
        tk          = cfg.tile_k
        sk          = cfg.simd_k
        ln          = cfg.lanes_n
        dw          = cfg.dma_bus_width
        k_steps     = tk // sk
        n_groups    = tn // ln
        drain_lanes = math.gcd(ln, dma_bytes)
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

        self.epilogues = []
        for d in range(drain_lanes):
            epi_u = ResetInserter()(RequantEpilogue())
            setattr(self.submodules, f"epilogue_{d}", epi_u)
            self.epilogues.append(epi_u)
        self.epilogue = self.epilogues[0]

        # # #

        abort_tile = Signal()

        # Force constant capability readbacks in case software inspects status signals.
        self.comb += [
            self.caps0.status.eq(cfg.hw_caps_word0),
            self.caps1.status.eq(cfg.hw_caps_word1),
            self.dtype_mask.status.eq(cfg.dtype_mask),
            self.soft_reset.eq(self.ctrl.fields.soft_reset),
            self.pe.reset.eq(self.ctrl.fields.soft_reset | abort_tile),
        ]

        # Sign-extend 8-bit `quant_cfg` fields to 16-bit signed signals for all `RequantEpilogue`s.
        zp_i8    = Signal((8, True))
        cmin_i8  = Signal((8, True))
        cmax_i8  = Signal((8, True))
        zp_i16   = Signal((16, True))
        cmin_i16 = Signal((16, True))
        cmax_i16 = Signal((16, True))
        self.comb += [
            zp_i8.eq(self.quant_cfg.fields.out_zp),
            cmin_i8.eq(self.quant_cfg.fields.clamp_min),
            cmax_i8.eq(self.quant_cfg.fields.clamp_max),
            zp_i16.eq(Cat(zp_i8, Replicate(zp_i8[7], 8))),
            cmin_i16.eq(Cat(cmin_i8, Replicate(cmin_i8[7], 8))),
            cmax_i16.eq(Cat(cmax_i8, Replicate(cmax_i8[7], 8))),
        ]
        for epi_u in self.epilogues:
            self.comb += [
                epi_u.reset.eq(self.ctrl.fields.soft_reset | abort_tile),
                epi_u.zp_out.eq(zp_i16),
                epi_u.clamp_min.eq(cmin_i16),
                epi_u.clamp_max.eq(cmax_i16),
            ]

        # On-Chip Memories -------------------------------------------------------------------------

        # 1. Banked Per-Channel Epilogue Parameter Memories (`drain_lanes` banks of `TN // drain_lanes`).
        epi_bank_depth = max(2, n_vecs)
        epi_addr_bits  = max(1, bits_for(epi_bank_depth - 1))
        epi_lane_bits  = max(1, bits_for(max(1, drain_lanes - 1)))

        epi_bias_wrs  = []
        epi_mult_wrs  = []
        epi_shift_wrs = []
        epi_bias_rds  = []
        epi_mult_rds  = []
        epi_shift_rds = []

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

        # Dedicated registers for channel 0 (`per_channel == 0` zero-mux broadcast).
        ch0_bias  = Signal((32, True), reset_less=True)
        ch0_mult  = Signal((32, True), reset_less=True)
        ch0_shift = Signal(8,          reset_less=True)

        # 2. Ping-Pong Activation Sub-Tile Buffers (`2` banks x `TM * TK` bytes at `dma_bus_width`).
        act_row_words    = tk // dma_bytes
        act_total_words  = (tm * tk) // dma_bytes
        act_chunks_pword = dw // simd_bits
        act_mem_depth    = max(2, act_total_words)
        act_addr_bits    = max(1, bits_for(act_mem_depth - 1))

        act_wr_ports = []
        act_rd_ports = []
        for buf in range(2):
            a_mem = Memory(dw, act_mem_depth, name=f"act_tile_mem_p{buf}")
            a_wr  = a_mem.get_port(write_capable=True)
            a_rd  = a_mem.get_port(async_read=True)
            self.specials += a_mem, a_wr, a_rd
            act_wr_ports.append(a_wr)
            act_rd_ports.append(a_rd)

        # 3. Ping-Pong Weight Sub-Tile Buffers (`2` banks x `TN * TK` bytes).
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
        w_wr_ports       = [[], []]
        w_rd_ports       = [[], []]
        for buf in range(2):
            for b in range(beats_per_wstep):
                w_mem = Memory(dw, w_bank_depth, name=f"w_tile_p{buf}_bank{b}")
                w_wr  = w_mem.get_port(write_capable=True)
                w_rd  = w_mem.get_port(async_read=True)
                self.specials += w_mem, w_wr, w_rd
                w_wr_ports[buf].append(w_wr)
                w_rd_ports[buf].append(w_rd)

        # PE <-> Accumulator Connections -----------------------------------------------------------
        pe_out_m    = Signal(m_bits)
        pe_out_ng   = Signal(ng_bits)
        pe_out_init = Signal()
        self.comb += [
            Cat(pe_out_m, pe_out_ng, pe_out_init).eq(self.pe.tag_o),
            self.accum.acc_valid.eq(self.pe.valid_o),
            self.accum.acc_m.eq(pe_out_m),
            self.accum.acc_ng.eq(pe_out_ng),
            self.accum.acc_init.eq(pe_out_init),
        ]
        for l in range(ln):
            self.comb += self.accum.sums_i[l].eq(self.pe.sums_o[l])

        # Control & Double-Buffer State Registers --------------------------------------------------
        done_reg       = Signal()
        dma_err_reg    = Signal()
        cfg_err_reg    = Signal()
        perf_cyc_reg   = Signal(32)
        perf_stall_reg = Signal(32)

        eff_m          = Signal(effm_bits)
        act_words_eff  = Signal(max(1, bits_for(act_total_words)))

        # Ping-pong synchronization flags (`buf_ready[b] == 1` when buffer `b` holds a loaded K-tile).
        buf0_ready     = Signal()
        buf1_ready     = Signal()
        set_buf0       = Signal()
        set_buf1       = Signal()
        clr_buf0       = Signal()
        clr_buf1       = Signal()

        # Loader path registers.
        ld_k_rem       = Signal(32)
        ld_act_off     = Signal(32)
        ld_w_off       = Signal(32)
        ld_buf         = Signal()

        # Compute path registers.
        cp_k_rem       = Signal(32)
        cp_buf         = Signal()
        first_ktile    = Signal()

        # Epilogue loader counters (`12 * TN` bytes = `3 * TN` 32-bit words).
        u32_per_beat    = dw // 32
        epi_read_bytes  = align_up(12 * tn, dma_bytes)
        epi_total_beats = epi_read_bytes // dma_bytes
        epi_fast_unpack = (u32_per_beat <= (3 * drain_lanes))
        epi_sub_idx     = Signal(max(1, bits_for(max(1, u32_per_beat - 1))))
        epi_ch_idx      = Signal(max(1, bits_for(tn)))
        epi_field_idx   = Signal(2)
        epi_beat_cnt    = Signal(max(1, bits_for(max(1, epi_total_beats - 1))))

        # Activation & Weight load counters.
        act_wr_cnt     = Signal(act_addr_bits)
        w_wr_idx       = Signal(w_bank_addr_bits)
        w_wr_bank      = Signal(max(1, bits_for(max(1, beats_per_wstep - 1))))

        # Compute loop counters (`ks` -> `m` -> `ng`).
        comp_ks        = Signal(ks_bits)
        comp_m         = Signal(m_bits)
        comp_ng        = Signal(ng_bits)

        # Drain loop & vector packer registers.
        chunks_per_dma = dma_bytes // drain_lanes
        out_m          = Signal(m_bits)
        out_n_vec      = Signal(nvec_bits)
        feed_done      = Signal()
        pack_chunk_idx = Signal(max(1, bits_for(max(1, chunks_per_dma - 1))))
        wr_word_bytes  = [Signal(8, name=f"wr_byte{b}", reset_less=True) for b in range(dma_bytes)]
        wr_word_valid  = Signal()
        wr_word_last   = Signal()

        # Epilogue Loader Unpack & Banked Write Wiring ---------------------------------------------
        epi_fast_we     = Signal()
        epi_fast_ch0_cases = {}

        if epi_fast_unpack:
            # Since `u32_per_beat <= 3 * drain_lanes`, every 32-bit word within a single DMA beat
            # maps to a unique `(field, bank)` port, allowing full-rate 1-beat-per-cycle unpacking!
            epi_beat_comb_cases = {}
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
                    bank  = ch % drain_lanes
                    row   = ch // drain_lanes
                    assert (fld, bank) not in seen_ports
                    seen_ports.add((fld, bank))
                    w32 = self.rd_data.data[32 * j : 32 * (j + 1)]
                    if fld == 0:
                        comb_stmts += [
                            epi_bias_wrs[bank].adr.eq(row),
                            epi_bias_wrs[bank].dat_w.eq(w32),
                            epi_bias_wrs[bank].we.eq(epi_fast_we),
                        ]
                        if ch == 0:
                            sync_stmts.append(NextValue(ch0_bias, w32))
                    elif fld == 1:
                        comb_stmts += [
                            epi_mult_wrs[bank].adr.eq(row),
                            epi_mult_wrs[bank].dat_w.eq(w32),
                            epi_mult_wrs[bank].we.eq(epi_fast_we),
                        ]
                        if ch == 0:
                            sync_stmts.append(NextValue(ch0_mult, w32))
                    else:
                        comb_stmts += [
                            epi_shift_wrs[bank].adr.eq(row),
                            epi_shift_wrs[bank].dat_w.eq(w32[0:8]),
                            epi_shift_wrs[bank].we.eq(epi_fast_we),
                        ]
                        if ch == 0:
                            sync_stmts.append(NextValue(ch0_shift, w32[0:8]))
                if comb_stmts:
                    epi_beat_comb_cases[b_idx] = comb_stmts
                if sync_stmts:
                    epi_fast_ch0_cases[b_idx] = sync_stmts
            self.comb += Case(epi_beat_cnt, epi_beat_comb_cases)
        else:
            # 1-word-per-cycle fallback when `u32_per_beat > 3 * drain_lanes` (e.g. `drain_lanes == 1` @ 128b).
            epi_u32_word = Signal(32)
            epi_u32_cases = {
                idx: epi_u32_word.eq(self.rd_data.data[32 * idx : 32 * (idx + 1)])
                for idx in range(u32_per_beat)
            }
            epi_u32_cases["default"] = epi_u32_word.eq(0)
            self.comb += Case(epi_sub_idx, epi_u32_cases)

            epi_wr_lane = Signal(epi_lane_bits)
            epi_wr_row  = Signal(epi_addr_bits)
            epi_ch_cases = {
                ch: [
                    epi_wr_lane.eq(ch % drain_lanes),
                    epi_wr_row.eq(ch // drain_lanes),
                ]
                for ch in range(tn)
            }
            epi_ch_cases["default"] = [epi_wr_lane.eq(0), epi_wr_row.eq(0)]
            self.comb += Case(epi_ch_idx, epi_ch_cases)

            epi_wr_bias_en  = Signal()
            epi_wr_mult_en  = Signal()
            epi_wr_shift_en = Signal()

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

        # Ping-Pong Activation Read/Write Muxing ---------------------------------------------------
        total_act_chunks = tm * k_steps
        act_chunk_idx    = Signal(max(1, bits_for(total_act_chunks - 1)))
        act_rd_adr       = Signal(act_addr_bits)
        act_sub_sel      = Signal(max(1, bits_for(max(1, act_chunks_pword - 1))))
        self.comb += act_chunk_idx.eq(comp_m * k_steps + comp_ks)

        act_idx_cases = {
            c_idx: [
                act_rd_adr.eq(c_idx // act_chunks_pword),
                act_sub_sel.eq(c_idx % act_chunks_pword),
            ]
            for c_idx in range(total_act_chunks)
        }
        act_idx_cases["default"] = [act_rd_adr.eq(0), act_sub_sel.eq(0)]
        self.comb += Case(act_chunk_idx, act_idx_cases)

        act_rd_word = Signal(dw)
        self.comb += [
            act_rd_ports[0].adr.eq(act_rd_adr),
            act_rd_ports[1].adr.eq(act_rd_adr),
            act_rd_word.eq(Mux(cp_buf, act_rd_ports[1].dat_r, act_rd_ports[0].dat_r)),
        ]

        act_slice_cases = {
            sub: self.pe.act_vec.eq(act_rd_word[sub * simd_bits : (sub + 1) * simd_bits])
            for sub in range(act_chunks_pword)
        }
        act_slice_cases["default"] = self.pe.act_vec.eq(0)
        self.comb += Case(act_sub_sel, act_slice_cases)

        act_wr_en = Signal()
        for buf in range(2):
            self.comb += [
                act_wr_ports[buf].adr.eq(act_wr_cnt),
                act_wr_ports[buf].dat_w.eq(self.rd_data.data),
                act_wr_ports[buf].we.eq(act_wr_en & (ld_buf == buf)),
            ]

        # Ping-Pong Weight Read/Write Muxing -------------------------------------------------------
        w_step_idx = Signal(wstep_bits)
        self.comb += w_step_idx.eq(comp_ks * n_groups + comp_ng)

        w_step_vec = Signal(w_step_bits)
        if w_step_bits >= dw:
            w_rd_words = []
            for b in range(beats_per_wstep):
                w_word_b = Signal(dw)
                self.comb += [
                    w_rd_ports[0][b].adr.eq(w_step_idx),
                    w_rd_ports[1][b].adr.eq(w_step_idx),
                    w_word_b.eq(Mux(cp_buf, w_rd_ports[1][b].dat_r, w_rd_ports[0][b].dat_r)),
                ]
                w_rd_words.append(w_word_b)
            self.comb += w_step_vec.eq(Cat(*w_rd_words))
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
                w_word_0.eq(Mux(cp_buf, w_rd_ports[1][0].dat_r, w_rd_ports[0][0].dat_r)),
            ]
            w_sub_cases = {
                sub: w_step_vec.eq(w_word_0[sub * w_step_bits : (sub + 1) * w_step_bits])
                for sub in range(wsteps_per_beat)
            }
            w_sub_cases["default"] = w_step_vec.eq(0)
            self.comb += Case(w_sub_sel, w_sub_cases)

        for l in range(ln):
            self.comb += self.pe.w_lanes[l].eq(w_step_vec[l * simd_bits : (l + 1) * simd_bits])

        w_wr_en = Signal()
        for buf in range(2):
            for b in range(beats_per_wstep):
                self.comb += [
                    w_wr_ports[buf][b].adr.eq(w_wr_idx),
                    w_wr_ports[buf][b].dat_w.eq(self.rd_data.data),
                    w_wr_ports[buf][b].we.eq(w_wr_en & (ld_buf == buf) & (w_wr_bank == b)),
                ]

        # Multi-Lane Parallel Epilogue Drain Readout Wiring ----------------------------------------
        drain_ng  = Signal(ng_bits)
        drain_sub = Signal(max(1, bits_for(max(1, sub_vecs - 1))))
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
            self.accum.vec_rd_m.eq(out_m),
            self.accum.vec_rd_ng.eq(drain_ng),
        ]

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

            epi_bias_d  = Signal((32, True), name=f"epi_bias_d{d}")
            epi_mult_d  = Signal((32, True), name=f"epi_mult_d{d}")
            epi_shift_d = Signal(8,          name=f"epi_shift_d{d}")
            self.comb += [
                epi_bias_rds[d].adr.eq(out_n_vec[:epi_addr_bits]),
                epi_mult_rds[d].adr.eq(out_n_vec[:epi_addr_bits]),
                epi_shift_rds[d].adr.eq(out_n_vec[:epi_addr_bits]),
                epi_bias_d.eq(Mux(self.flags.fields.per_channel, epi_bias_rds[d].dat_r, ch0_bias)),
                epi_mult_d.eq(Mux(self.flags.fields.per_channel, epi_mult_rds[d].dat_r, ch0_mult)),
                epi_shift_d.eq(Mux(self.flags.fields.per_channel, epi_shift_rds[d].dat_r, ch0_shift)),
                self.epilogues[d].sink.acc_i32.eq(acc_sel_d),
                self.epilogues[d].sink.bias_i32.eq(epi_bias_d),
                self.epilogues[d].sink.mult_i32.eq(epi_mult_d),
                self.epilogues[d].sink.rshift_u8.eq(epi_shift_d),
            ]

        self.comb += [
            self.wr_data.data.eq(Cat(*wr_word_bytes)),
            self.wr_data.last.eq(wr_word_last),
        ]

        # Cooperating Loader & Compute/Drain FSMs --------------------------------------------------
        self.ld_fsm = ld_fsm = ResetInserter()(FSM(reset_state="IDLE"))
        self.cp_fsm = cp_fsm = ResetInserter()(FSM(reset_state="IDLE"))

        self.comb += [
            ld_fsm.reset.eq(self.ctrl.fields.soft_reset),
            cp_fsm.reset.eq(self.ctrl.fields.soft_reset),
        ]

        busy_sig   = Signal()
        stall_sig  = Signal()
        dtype_ok   = Signal()
        k_ok       = Signal()
        m_ok       = Signal()
        cfg_ok     = Signal()
        start_tile = Signal()

        req_m      = Signal(8)
        start_effm = Signal(effm_bits)
        in_dt_mask = Signal(32)
        w_dt_mask  = Signal(32)

        tk_shift  = (tk & -tk).bit_length() - 1
        k_aligned = Signal()
        if (tk & (tk - 1)) == 0:
            if tk_shift == 0:
                self.comb += k_aligned.eq(1)
            else:
                self.comb += k_aligned.eq(self.k_len.storage[0:tk_shift] == 0)
        else:
            self.comb += k_aligned.eq(self.k_len.storage >= tk)

        self.comb += [
            req_m.eq(self.flags.fields.m_valid),
            m_ok.eq(req_m <= tm),
            start_effm.eq(Mux(req_m == 0, Constant(tm, effm_bits), req_m[:effm_bits])),
            in_dt_mask.eq(Constant(1, 32) << self.flags.fields.in_dtype),
            w_dt_mask.eq(Constant(1, 32) << self.flags.fields.w_dtype),
            dtype_ok.eq(
                ((in_dt_mask & cfg.dtype_mask) != 0) &
                ((w_dt_mask  & cfg.dtype_mask) != 0) &
                (self.flags.fields.in_dtype == int(DType.INT8)) &
                (self.flags.fields.w_dtype  == int(DType.INT8))
            ),
            k_ok.eq((self.k_len.storage != 0) & (self.k_len.storage >= tk) & k_aligned),
            cfg_ok.eq(k_ok & m_ok & dtype_ok),
            busy_sig.eq(~(ld_fsm.ongoing("IDLE") & cp_fsm.ongoing("IDLE"))),
            abort_tile.eq(busy_sig & self.dma_err),
            start_tile.eq(~busy_sig & self.ctrl.fields.start & cfg_ok),
            self.status.fields.busy.eq(busy_sig),
            self.status.fields.done.eq(done_reg),
            self.status.fields.dma_err.eq(dma_err_reg),
            self.status.fields.cfg_err.eq(cfg_err_reg),
            self.perf_cycles.status.eq(perf_cyc_reg),
            self.perf_stall_cycles.status.eq(perf_stall_reg),
            self.irq.eq(self.ctrl.fields.irq_enable & done_reg),
        ]

        # Ping-pong buffer ready flag updates.
        self.sync += [
            If(self.ctrl.fields.soft_reset | abort_tile | start_tile,
                buf0_ready.eq(0),
                buf1_ready.eq(0),
            ).Else(
                If(set_buf0,
                    buf0_ready.eq(1),
                ).Elif(clr_buf0,
                    buf0_ready.eq(0),
                ),
                If(set_buf1,
                    buf1_ready.eq(1),
                ).Elif(clr_buf1,
                    buf1_ready.eq(0),
                ),
            )
        ]

        # ------------------------------------------------------------------------------------------
        # A. Loader FSM (`IDLE -> [EPI] -> CHECK_KTILE -> ISSUE_ACT -> LOAD_ACT -> ISSUE_W -> LOAD_W`)
        # ------------------------------------------------------------------------------------------
        ld_buf_busy = Signal()
        self.comb += ld_buf_busy.eq(Mux(ld_buf, buf1_ready, buf0_ready))

        ld_fsm.act("IDLE",
            If(~busy_sig & self.ctrl.fields.start,
                NextValue(done_reg,       0),
                NextValue(dma_err_reg,    0),
                NextValue(cfg_err_reg,    0),
                NextValue(perf_cyc_reg,   0),
                NextValue(perf_stall_reg, 0),
                If(~cfg_ok,
                    NextValue(cfg_err_reg, 1),
                    NextValue(done_reg,    1),
                ).Else(
                    NextValue(eff_m,         start_effm),
                    NextValue(act_words_eff, start_effm * act_row_words),
                    NextValue(ld_k_rem,      self.k_len.storage),
                    NextValue(ld_act_off,    0),
                    NextValue(ld_w_off,      0),
                    NextValue(ld_buf,        0),
                    If(self.flags.fields.accum_out,
                        NextState("ISSUE_EPI_CMD"),
                    ).Else(
                        NextState("CHECK_KTILE"),
                    ),
                ),
            )
        )

        # 1. Load Epilogue Table (`12 * TN` bytes) when `accum_out == 1`.
        ld_fsm.act("ISSUE_EPI_CMD",
            self.rd_cmd.valid.eq(1),
            self.rd_cmd.base.eq(self.epi_base.storage),
            self.rd_cmd.row_bytes.eq(epi_read_bytes),
            self.rd_cmd.num_rows.eq(1),
            self.rd_cmd.row_stride.eq(epi_read_bytes),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_cmd.ready,
                NextValue(epi_sub_idx,   0),
                NextValue(epi_ch_idx,    0),
                NextValue(epi_field_idx, 0),
                NextValue(epi_beat_cnt,  0),
                NextState("LOAD_EPI"),
            ),
        )

        if epi_fast_unpack:
            ld_fsm.act("LOAD_EPI",
                self.rd_data.ready.eq(1),
                If(self.dma_err,
                    NextState("IDLE"),
                ).Elif(self.rd_data.valid,
                    epi_fast_we.eq(1),
                    Case(epi_beat_cnt, epi_fast_ch0_cases),
                    If(epi_beat_cnt == (epi_total_beats - 1),
                        NextState("CHECK_KTILE"),
                    ).Else(
                        NextValue(epi_beat_cnt, epi_beat_cnt + 1),
                    ),
                ),
            )
        else:
            epi_beat_done = Signal()
            self.comb += epi_beat_done.eq(epi_sub_idx == (u32_per_beat - 1))

            ld_fsm.act("LOAD_EPI",
                # `rd_data.ready` depends solely on FSM state and registered `epi_sub_idx` (never `valid`).
                self.rd_data.ready.eq(epi_beat_done),
                If(self.dma_err,
                    NextState("IDLE"),
                ).Elif(self.rd_data.valid,
                    If(epi_ch_idx < tn,
                        If(epi_field_idx == 0,
                            epi_wr_bias_en.eq(1),
                            If(epi_ch_idx == 0,
                                NextValue(ch0_bias, epi_u32_word),
                            ),
                            NextValue(epi_field_idx, 1),
                        ).Elif(epi_field_idx == 1,
                            epi_wr_mult_en.eq(1),
                            If(epi_ch_idx == 0,
                                NextValue(ch0_mult, epi_u32_word),
                            ),
                            NextValue(epi_field_idx, 2),
                        ).Else(
                            epi_wr_shift_en.eq(1),
                            If(epi_ch_idx == 0,
                                NextValue(ch0_shift, epi_u32_word[0:8]),
                            ),
                            NextValue(epi_field_idx, 0),
                            NextValue(epi_ch_idx, epi_ch_idx + 1),
                        ),
                    ),
                    If(epi_beat_done,
                        NextValue(epi_sub_idx, 0),
                        If(epi_beat_cnt == (epi_total_beats - 1),
                            NextState("CHECK_KTILE"),
                        ).Else(
                            NextValue(epi_beat_cnt, epi_beat_cnt + 1),
                        ),
                    ).Else(
                        NextValue(epi_sub_idx, epi_sub_idx + 1),
                    ),
                ),
            )

        # 2. Loader K-Tile Loop & Ping-Pong Slot Wait.
        ld_fsm.act("CHECK_KTILE",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(ld_k_rem == 0,
                NextState("IDLE"),
            ).Elif(ld_k_rem < tk,
                # Non-power-of-two `tile_k` remainder guard (`cp_fsm` asserts `done_reg` on exit).
                NextValue(cfg_err_reg, 1),
                NextState("IDLE"),
            ).Elif(~ld_buf_busy,
                NextState("ISSUE_ACT_CMD"),
            ),
        )

        # 3. Load Activation Sub-Tile (`eff_m` rows x `TK` bytes, strided by `in_row_stride`).
        ld_fsm.act("ISSUE_ACT_CMD",
            self.rd_cmd.valid.eq(1),
            self.rd_cmd.base.eq(self.in_base.storage + ld_act_off),
            self.rd_cmd.row_bytes.eq(tk),
            self.rd_cmd.num_rows.eq(eff_m),
            self.rd_cmd.row_stride.eq(self.in_row_stride.storage),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_cmd.ready,
                NextValue(act_wr_cnt, 0),
                NextState("LOAD_ACT"),
            ),
        )

        ld_fsm.act("LOAD_ACT",
            self.rd_data.ready.eq(1),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_data.valid,
                act_wr_en.eq(1),
                If(act_wr_cnt == (act_words_eff - 1),
                    NextState("ISSUE_W_CMD"),
                ).Else(
                    NextValue(act_wr_cnt, act_wr_cnt + 1),
                ),
            ),
        )

        # 4. Load Packed Weight Sub-Tile (`TN * TK` contiguous bytes).
        ld_fsm.act("ISSUE_W_CMD",
            self.rd_cmd.valid.eq(1),
            self.rd_cmd.base.eq(self.weight_base.storage + ld_w_off),
            self.rd_cmd.row_bytes.eq(tn * tk),
            self.rd_cmd.num_rows.eq(1),
            self.rd_cmd.row_stride.eq(tn * tk),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_cmd.ready,
                NextValue(w_wr_idx,  0),
                NextValue(w_wr_bank, 0),
                NextState("LOAD_W"),
            ),
        )

        ld_fsm.act("LOAD_W",
            self.rd_data.ready.eq(1),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.rd_data.valid,
                w_wr_en.eq(1),
                If(w_wr_bank == (beats_per_wstep - 1),
                    NextValue(w_wr_bank, 0),
                    If(w_wr_idx == ((w_total_words // beats_per_wstep) - 1),
                        If(ld_buf,
                            set_buf1.eq(1),
                        ).Else(
                            set_buf0.eq(1),
                        ),
                        NextValue(ld_buf,     ~ld_buf),
                        NextValue(ld_k_rem,   ld_k_rem - tk),
                        NextValue(ld_act_off, ld_act_off + tk),
                        NextValue(ld_w_off,   ld_w_off + (tn * tk)),
                        NextState("CHECK_KTILE"),
                    ).Else(
                        NextValue(w_wr_idx, w_wr_idx + 1),
                    ),
                ).Else(
                    NextValue(w_wr_bank, w_wr_bank + 1),
                ),
            ),
        )

        # ------------------------------------------------------------------------------------------
        # B. Compute & Parallel Drain FSM (`IDLE -> WAIT_BUF -> COMPUTE -> FLUSH_PE -> [DRAIN]`)
        # ------------------------------------------------------------------------------------------
        cp_buf_avail   = Signal()
        comp_overwrite = Signal()
        pe_issuing     = Signal()
        self.comb += [
            cp_buf_avail.eq(Mux(cp_buf, buf1_ready, buf0_ready)),
            comp_overwrite.eq(self.flags.fields.accum_init & first_ktile & (comp_ks == 0)),
            self.pe.ce.eq(1),
            self.pe.tag_i.eq(Cat(comp_m, comp_ng, comp_overwrite)),
        ]

        cp_fsm.act("IDLE",
            If(start_tile,
                NextValue(cp_k_rem,    self.k_len.storage),
                NextValue(cp_buf,      0),
                NextValue(first_ktile, 1),
                NextState("WAIT_BUF"),
            )
        )

        cp_fsm.act("WAIT_BUF",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(cfg_err_reg,
                NextValue(done_reg, 1),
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

        # Stream `[eff_m, TN] x TK` vectors into `SIMDPEArray`; release buffer on final read cycle.
        cp_fsm.act("COMPUTE",
            If(self.dma_err,
                NextState("IDLE"),
            ).Else(
                pe_issuing.eq(1),
                self.pe.valid_i.eq(1),
                If(comp_ng == (n_groups - 1),
                    NextValue(comp_ng, 0),
                    If(comp_m == (eff_m - 1),
                        NextValue(comp_m, 0),
                        If(comp_ks == (k_steps - 1),
                            # Last read of `cp_buf` latches into `pe.s1` at this clock edge; free slot immediately!
                            If(cp_buf,
                                clr_buf1.eq(1),
                            ).Else(
                                clr_buf0.eq(1),
                            ),
                            NextValue(cp_buf,      ~cp_buf),
                            NextValue(first_ktile, 0),
                            NextValue(cp_k_rem,    cp_k_rem - tk),
                            If(cp_k_rem == tk,
                                NextState("FLUSH_PE"),
                            ).Else(
                                NextState("WAIT_BUF"),
                            ),
                        ).Else(
                            NextValue(comp_ks, comp_ks + 1),
                        ),
                    ).Else(
                        NextValue(comp_m, comp_m + 1),
                    ),
                ).Else(
                    NextValue(comp_ng, comp_ng + 1),
                ),
            ),
        )

        # Drain 2-stage PE pipeline only once after the final K-tile before reading `TileAccumulator`.
        cp_fsm.act("FLUSH_PE",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(~self.pe.s1_valid & ~self.pe.valid_o,
                If(self.flags.fields.accum_out,
                    NextState("ISSUE_WR_CMD"),
                ).Elif(ld_fsm.ongoing("IDLE"),
                    NextValue(done_reg, 1),
                    NextState("IDLE"),
                ),
            ),
        )

        # Issue `[eff_m, TN]` INT8 output write command.
        cp_fsm.act("ISSUE_WR_CMD",
            self.wr_cmd.valid.eq(1),
            self.wr_cmd.base.eq(self.out_base.storage),
            self.wr_cmd.row_bytes.eq(tn),
            self.wr_cmd.num_rows.eq(eff_m),
            self.wr_cmd.row_stride.eq(self.out_row_stride.storage),
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.wr_cmd.ready,
                NextValue(out_m,          0),
                NextValue(out_n_vec,      0),
                NextValue(feed_done,      0),
                NextValue(pack_chunk_idx, 0),
                NextValue(wr_word_valid,  0),
                NextValue(wr_word_last,   0),
                NextState("DRAIN_OUT"),
            ),
        )

        # Lockstep `drain_lanes`-wide `RequantEpilogue` drain & `dma_bytes` packer.
        epi_sink_ready   = Signal()
        epi_source_valid = Signal()
        epi_source_ready = Signal()
        epi_source_last  = Signal()
        epi_sink_last    = Signal()
        in_drain         = Signal()

        self.comb += [
            in_drain.eq(cp_fsm.ongoing("DRAIN_OUT")),
            epi_sink_last.eq((out_m == (eff_m - 1)) & (out_n_vec == (n_vecs - 1))),
            epi_source_ready.eq(in_drain & (~wr_word_valid | self.wr_data.ready)),
            epi_sink_ready.eq(self.epilogues[0].sink.ready),
            epi_source_valid.eq(self.epilogues[0].source.valid),
            epi_source_last.eq(self.epilogues[0].source.last),
        ]
        for d in range(drain_lanes):
            self.comb += [
                self.epilogues[d].sink.valid.eq(in_drain & ~feed_done),
                self.epilogues[d].sink.last.eq(epi_sink_last),
                self.epilogues[d].source.ready.eq(epi_source_ready),
            ]

        pack_chunk_cases = {
            c: [
                NextValue(wr_word_bytes[c * drain_lanes + d], self.epilogues[d].source.q_i8)
                for d in range(drain_lanes)
            ]
            for c in range(chunks_per_dma)
        }

        cp_fsm.act("DRAIN_OUT",
            self.wr_data.valid.eq(wr_word_valid),
            If(self.dma_err,
                NextValue(wr_word_valid, 0),
                NextState("IDLE"),
            ).Else(
                # Advance `(out_m, out_n_vec)` vector feeder when accepted by lockstep epilogues.
                If(~feed_done & epi_sink_ready,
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

                # Clear `wr_word_valid` when current packed word handshakes onto `wr_data`.
                If(wr_word_valid & self.wr_data.ready,
                    NextValue(wr_word_valid, 0),
                    If(wr_word_last,
                        NextState("WAIT_WR_DONE"),
                    ),
                ),

                # Capture `drain_lanes` parallel quantized INT8 bytes per cycle into `wr_word_bytes`.
                If(epi_source_valid & epi_source_ready,
                    Case(pack_chunk_idx, pack_chunk_cases),
                    If(pack_chunk_idx == (chunks_per_dma - 1),
                        NextValue(pack_chunk_idx, 0),
                        NextValue(wr_word_valid,  1),
                        NextValue(wr_word_last,   epi_source_last),
                    ).Else(
                        NextValue(pack_chunk_idx, pack_chunk_idx + 1),
                    ),
                ),
            ),
        )

        # Wait until BOTH TensorDMA write FIFO has physically drained AND `ld_fsm` is `IDLE`.
        cp_fsm.act("WAIT_WR_DONE",
            If(self.dma_err,
                NextState("IDLE"),
            ).Elif(self.wr_done & ld_fsm.ongoing("IDLE"),
                NextValue(done_reg, 1),
                NextState("IDLE"),
            ),
        )

        # Performance & Unhidden Stall Counters ----------------------------------------------------
        rd_stall = Signal()
        wr_stall = Signal()
        self.comb += [
            rd_stall.eq(
                (self.rd_cmd.valid & ~self.rd_cmd.ready) |
                ((ld_fsm.ongoing("LOAD_EPI") | ld_fsm.ongoing("LOAD_ACT") | ld_fsm.ongoing("LOAD_W")) & ~self.rd_data.valid)
            ),
            wr_stall.eq(
                (self.wr_cmd.valid & ~self.wr_cmd.ready) |
                (self.wr_data.valid & ~self.wr_data.ready) |
                (cp_fsm.ongoing("WAIT_WR_DONE") & ~self.wr_done)
            ),
            # Background DMA read latency overlapped with active PE MAC issue is hidden, not an engine stall.
            stall_sig.eq((rd_stall & ~pe_issuing) | wr_stall),
        ]

        self.sync += [
            If(self.ctrl.fields.soft_reset,
                done_reg.eq(0),
                dma_err_reg.eq(0),
                cfg_err_reg.eq(0),
                perf_cyc_reg.eq(0),
                perf_stall_reg.eq(0),
                wr_word_valid.eq(0),
            ).Elif(abort_tile,
                dma_err_reg.eq(1),
                done_reg.eq(1),
                wr_word_valid.eq(0),
            ).Elif(busy_sig,
                perf_cyc_reg.eq(perf_cyc_reg + 1),
                If(stall_sig,
                    perf_stall_reg.eq(perf_stall_reg + 1),
                ),
            ),
        ]
