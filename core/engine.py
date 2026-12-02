#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Bus-independent Output-Stationary GEMM/Conv Tile Engine & CSR bank for LiteXNN (Unit U4)."""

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
            CSRField("cfg_err", offset=3, size=1, description="1 if tile configuration (`k_len` or `dtype`) was invalid."),
        ])
        self.flags = CSRStorage(fields=[
            CSRField("accum_init",  offset=0,  size=1, reset=1,               description="1 to overwrite accumulator on first K-step; 0 to accumulate onto existing partial sum."),
            CSRField("accum_out",   offset=1,  size=1, reset=1,               description="1 to run epilogue requantization and write `[TM, TN]` INT8 tile to `out_base`."),
            CSRField("per_channel", offset=2,  size=1, reset=1,               description="1 to index per-channel epilogue record `n`; 0 to broadcast record `0`."),
            CSRField("in_dtype",    offset=8,  size=4, reset=int(DType.INT8), description="Input activation element DType code."),
            CSRField("w_dtype",     offset=12, size=4, reset=int(DType.INT8), description="Weight element DType code."),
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
        tm       = cfg.tile_m
        tn       = cfg.tile_n
        tk       = cfg.tile_k
        sk       = cfg.simd_k
        ln       = cfg.lanes_n
        dw       = cfg.dma_bus_width
        k_steps  = tk // sk
        n_groups = tn // ln

        m_bits   = max(1, bits_for(tm - 1))
        n_bits   = max(1, bits_for(tn - 1))
        ks_bits  = max(1, bits_for(k_steps - 1))
        ng_bits  = max(1, bits_for(n_groups - 1))
        tag_bits = m_bits + ng_bits + 1

        self.pe       = ResetInserter()(SIMDPEArray(simd_k=sk, lanes_n=ln, tag_width=tag_bits))
        self.accum    = TileAccumulator(tile_m=tm, tile_n=tn, lanes_n=ln)
        self.epilogue = ResetInserter()(RequantEpilogue())

        # # #

        # Force constant capability readbacks in case software inspects status signals.
        self.comb += [
            self.caps0.status.eq(cfg.hw_caps_word0),
            self.caps1.status.eq(cfg.hw_caps_word1),
            self.dtype_mask.status.eq(cfg.dtype_mask),
            self.soft_reset.eq(self.ctrl.fields.soft_reset),
            self.pe.reset.eq(self.ctrl.fields.soft_reset),
            self.epilogue.reset.eq(self.ctrl.fields.soft_reset),
        ]

        # Sign-extend 8-bit `quant_cfg` fields to 16-bit signed signals for `RequantEpilogue`.
        zp_i8   = Signal((8, True))
        cmin_i8 = Signal((8, True))
        cmax_i8 = Signal((8, True))
        self.comb += [
            zp_i8.eq(self.quant_cfg.fields.out_zp),
            cmin_i8.eq(self.quant_cfg.fields.clamp_min),
            cmax_i8.eq(self.quant_cfg.fields.clamp_max),
            self.epilogue.zp_out.eq(Cat(zp_i8, Replicate(zp_i8[7], 8))),
            self.epilogue.clamp_min.eq(Cat(cmin_i8, Replicate(cmin_i8[7], 8))),
            self.epilogue.clamp_max.eq(Cat(cmax_i8, Replicate(cmax_i8[7], 8))),
        ]

        # On-Chip Memories -------------------------------------------------------------------------

        # 1. Per-channel Epilogue Parameter Memories (`TN` entries of `(bias_i32, mult_i32, rshift_u8)`).
        epi_depth     = max(2, tn)
        epi_addr_bits = max(1, bits_for(epi_depth - 1))

        epi_bias_mem  = Memory(32, epi_depth, name="epi_bias_mem")
        epi_mult_mem  = Memory(32, epi_depth, name="epi_mult_mem")
        epi_shift_mem = Memory(8,  epi_depth, name="epi_shift_mem")

        epi_bias_wr  = epi_bias_mem.get_port(write_capable=True)
        epi_mult_wr  = epi_mult_mem.get_port(write_capable=True)
        epi_shift_wr = epi_shift_mem.get_port(write_capable=True)

        epi_bias_rd  = epi_bias_mem.get_port(async_read=True)
        epi_mult_rd  = epi_mult_mem.get_port(async_read=True)
        epi_shift_rd = epi_shift_mem.get_port(async_read=True)

        self.specials += (
            epi_bias_mem,  epi_bias_wr,  epi_bias_rd,
            epi_mult_mem,  epi_mult_wr,  epi_mult_rd,
            epi_shift_mem, epi_shift_wr, epi_shift_rd,
        )

        # 2. Activation Sub-Tile Buffer (`TM * TK` bytes stored at full `dma_bus_width` width).
        act_total_words  = (tm * tk) // dma_bytes
        act_chunks_pword = dw // simd_bits
        act_mem_depth    = max(2, act_total_words)
        act_addr_bits    = max(1, bits_for(act_mem_depth - 1))

        act_mem     = Memory(dw, act_mem_depth, name="act_tile_mem")
        act_wr_port = act_mem.get_port(write_capable=True)
        act_rd_port = act_mem.get_port(async_read=True)
        self.specials += act_mem, act_wr_port, act_rd_port

        # 3. Weight Sub-Tile Buffer (`TN * TK` bytes, banked for single-cycle `LANES_N * SIMD_K` read).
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
        w_bank_wr_ports  = []
        w_bank_rd_ports  = []
        for b in range(beats_per_wstep):
            w_mem = Memory(dw, w_bank_depth, name=f"w_tile_bank{b}")
            w_wr  = w_mem.get_port(write_capable=True)
            w_rd  = w_mem.get_port(async_read=True)
            self.specials += w_mem, w_wr, w_rd
            w_bank_wr_ports.append(w_wr)
            w_bank_rd_ports.append(w_rd)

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

        # Control FSM & State Registers ------------------------------------------------------------
        done_reg       = Signal()
        dma_err_reg    = Signal()
        cfg_err_reg    = Signal()
        perf_cyc_reg   = Signal(32)
        perf_stall_reg = Signal(32)

        k_rem          = Signal(32)
        k_act_off      = Signal(32)
        k_w_off        = Signal(32)
        first_ktile    = Signal()

        # Epilogue loader counters (`12 * TN` bytes = `3 * TN` 32-bit words).
        u32_per_beat   = dw // 32
        epi_read_bytes = align_up(12 * tn, dma_bytes)
        epi_sub_idx    = Signal(max(1, bits_for(u32_per_beat - 1)))
        epi_ch_idx     = Signal(max(1, bits_for(tn)))
        epi_field_idx  = Signal(2)
        epi_beat_cnt   = Signal(max(1, bits_for(max(1, (epi_read_bytes // dma_bytes) - 1))))

        # Activation & Weight load counters.
        act_wr_cnt     = Signal(act_addr_bits)
        w_wr_idx       = Signal(w_bank_addr_bits)
        w_wr_bank      = Signal(max(1, bits_for(max(1, beats_per_wstep - 1))))

        # Compute loop counters (`ks` -> `m` -> `ng`).
        comp_ks        = Signal(ks_bits)
        comp_m         = Signal(m_bits)
        comp_ng        = Signal(ng_bits)
        comp_issued    = Signal()

        # Drain loop & byte packer registers.
        out_m          = Signal(m_bits)
        out_n          = Signal(n_bits)
        feed_done      = Signal()
        pack_byte_idx  = Signal(max(1, bits_for(dma_bytes - 1)))
        wr_word_bytes  = [Signal(8, name=f"wr_byte{b}", reset_less=True) for b in range(dma_bytes)]
        wr_word_valid  = Signal()
        wr_word_last   = Signal()

        # Unpack current 32-bit word during `LOAD_EPI`.
        epi_u32_word = Signal(32)
        epi_u32_cases = {
            idx: epi_u32_word.eq(self.rd_data.data[32 * idx : 32 * (idx + 1)])
            for idx in range(u32_per_beat)
        }
        epi_u32_cases["default"] = epi_u32_word.eq(0)
        self.comb += Case(epi_sub_idx, epi_u32_cases)

        self.comb += [
            epi_bias_wr.adr.eq(epi_ch_idx[:epi_addr_bits]),
            epi_bias_wr.dat_w.eq(epi_u32_word),
            epi_mult_wr.adr.eq(epi_ch_idx[:epi_addr_bits]),
            epi_mult_wr.dat_w.eq(epi_u32_word),
            epi_shift_wr.adr.eq(epi_ch_idx[:epi_addr_bits]),
            epi_shift_wr.dat_w.eq(epi_u32_word[0:8]),
        ]

        # Activation read mux (`(comp_m, comp_ks)` -> `pe.act_vec`).
        total_act_chunks = tm * k_steps
        act_chunk_idx    = Signal(max(1, bits_for(total_act_chunks - 1)))
        act_sub_sel      = Signal(max(1, bits_for(max(1, act_chunks_pword - 1))))
        self.comb += act_chunk_idx.eq(comp_m * k_steps + comp_ks)

        act_idx_cases = {
            c_idx: [
                act_rd_port.adr.eq(c_idx // act_chunks_pword),
                act_sub_sel.eq(c_idx % act_chunks_pword),
            ]
            for c_idx in range(total_act_chunks)
        }
        act_idx_cases["default"] = [act_rd_port.adr.eq(0), act_sub_sel.eq(0)]
        self.comb += Case(act_chunk_idx, act_idx_cases)

        act_slice_cases = {
            sub: self.pe.act_vec.eq(act_rd_port.dat_r[sub * simd_bits : (sub + 1) * simd_bits])
            for sub in range(act_chunks_pword)
        }
        act_slice_cases["default"] = self.pe.act_vec.eq(0)
        self.comb += Case(act_sub_sel, act_slice_cases)

        # Weight read mux (`(comp_ks, comp_ng)` -> `pe.w_lanes[0..ln-1]`).
        w_step_idx = Signal(wstep_bits)
        self.comb += w_step_idx.eq(comp_ks * n_groups + comp_ng)

        w_step_vec = Signal(w_step_bits)
        if w_step_bits >= dw:
            for b in range(beats_per_wstep):
                self.comb += w_bank_rd_ports[b].adr.eq(w_step_idx)
            self.comb += w_step_vec.eq(Cat(*[w_bank_rd_ports[b].dat_r for b in range(beats_per_wstep)]))
        else:
            w_sub_sel = Signal(max(1, bits_for(wsteps_per_beat - 1)))
            w_idx_cases = {
                ws: [
                    w_bank_rd_ports[0].adr.eq(ws // wsteps_per_beat),
                    w_sub_sel.eq(ws % wsteps_per_beat),
                ]
                for ws in range(num_wsteps)
            }
            w_idx_cases["default"] = [w_bank_rd_ports[0].adr.eq(0), w_sub_sel.eq(0)]
            self.comb += Case(w_step_idx, w_idx_cases)

            w_sub_cases = {
                sub: w_step_vec.eq(w_bank_rd_ports[0].dat_r[sub * w_step_bits : (sub + 1) * w_step_bits])
                for sub in range(wsteps_per_beat)
            }
            w_sub_cases["default"] = w_step_vec.eq(0)
            self.comb += Case(w_sub_sel, w_sub_cases)

        for l in range(ln):
            self.comb += self.pe.w_lanes[l].eq(w_step_vec[l * simd_bits : (l + 1) * simd_bits])

        # Activation & Weight write port data/addr wiring.
        self.comb += [
            act_wr_port.adr.eq(act_wr_cnt),
            act_wr_port.dat_w.eq(self.rd_data.data),
        ]
        for b in range(beats_per_wstep):
            self.comb += [
                w_bank_wr_ports[b].adr.eq(w_wr_idx),
                w_bank_wr_ports[b].dat_w.eq(self.rd_data.data),
            ]

        # Epilogue Drain Readout Wiring.
        epi_rd_idx   = Signal(epi_addr_bits)
        epi_bias_s32 = Signal((32, True))
        epi_mult_s32 = Signal((32, True))
        self.comb += [
            self.accum.rd_m.eq(out_m),
            self.accum.rd_n.eq(out_n),
            epi_rd_idx.eq(Mux(self.flags.fields.per_channel, out_n[:epi_addr_bits], 0)),
            epi_bias_rd.adr.eq(epi_rd_idx),
            epi_mult_rd.adr.eq(epi_rd_idx),
            epi_shift_rd.adr.eq(epi_rd_idx),
            epi_bias_s32.eq(epi_bias_rd.dat_r),
            epi_mult_s32.eq(epi_mult_rd.dat_r),
            self.epilogue.sink.acc_i32.eq(self.accum.rd_data),
            self.epilogue.sink.bias_i32.eq(epi_bias_s32),
            self.epilogue.sink.mult_i32.eq(epi_mult_s32),
            self.epilogue.sink.rshift_u8.eq(epi_shift_rd.dat_r),
            self.wr_data.data.eq(Cat(*wr_word_bytes)),
            self.wr_data.last.eq(wr_word_last),
        ]

        # Main Tile Sequencer FSM ------------------------------------------------------------------
        self.fsm = fsm = ResetInserter()(FSM(reset_state="IDLE"))
        self.comb += fsm.reset.eq(self.ctrl.fields.soft_reset)

        busy_sig   = Signal()
        stall_sig  = Signal()
        dtype_ok   = Signal()

        in_dt_mask = Signal(32)
        w_dt_mask  = Signal(32)
        self.comb += [
            in_dt_mask.eq(Constant(1, 32) << self.flags.fields.in_dtype),
            w_dt_mask.eq(Constant(1, 32) << self.flags.fields.w_dtype),
            dtype_ok.eq(
                ((in_dt_mask & cfg.dtype_mask) != 0) &
                ((w_dt_mask  & cfg.dtype_mask) != 0) &
                (self.flags.fields.in_dtype == int(DType.INT8)) &
                (self.flags.fields.w_dtype  == int(DType.INT8))
            ),
            busy_sig.eq(~fsm.ongoing("IDLE")),
            self.status.fields.busy.eq(busy_sig),
            self.status.fields.done.eq(done_reg),
            self.status.fields.dma_err.eq(dma_err_reg),
            self.status.fields.cfg_err.eq(cfg_err_reg),
            self.perf_cycles.status.eq(perf_cyc_reg),
            self.perf_stall_cycles.status.eq(perf_stall_reg),
            self.irq.eq(self.ctrl.fields.irq_enable & done_reg),
        ]

        fsm.act("IDLE",
            If(self.ctrl.fields.start,
                NextValue(done_reg,       0),
                NextValue(dma_err_reg,    0),
                NextValue(cfg_err_reg,    0),
                NextValue(perf_cyc_reg,   0),
                NextValue(perf_stall_reg, 0),
                NextValue(k_rem,          self.k_len.storage),
                NextValue(k_act_off,      0),
                NextValue(k_w_off,        0),
                NextValue(first_ktile,    1),
                If((self.k_len.storage == 0) | ~dtype_ok,
                    NextValue(cfg_err_reg, 1),
                    NextValue(done_reg,    1),
                ).Elif(self.flags.fields.accum_out,
                    NextState("ISSUE_EPI_CMD"),
                ).Else(
                    NextState("CHECK_KTILE"),
                ),
            )
        )

        # 1. Load Epilogue Table (`12 * TN` bytes) when `accum_out == 1` ---------------------------
        epi_total_beats = epi_read_bytes // dma_bytes
        fsm.act("ISSUE_EPI_CMD",
            self.rd_cmd.valid.eq(1),
            self.rd_cmd.base.eq(self.epi_base.storage),
            self.rd_cmd.row_bytes.eq(epi_read_bytes),
            self.rd_cmd.num_rows.eq(1),
            self.rd_cmd.row_stride.eq(epi_read_bytes),
            If(self.dma_err,
                NextValue(dma_err_reg, 1),
                NextValue(done_reg,    1),
                NextState("IDLE"),
            ).Elif(self.rd_cmd.ready,
                NextValue(epi_sub_idx,   0),
                NextValue(epi_ch_idx,    0),
                NextValue(epi_field_idx, 0),
                NextValue(epi_beat_cnt,  0),
                NextState("LOAD_EPI"),
            ),
        )

        epi_beat_done = Signal()
        self.comb += epi_beat_done.eq(epi_sub_idx == (u32_per_beat - 1))

        fsm.act("LOAD_EPI",
            # `rd_data.ready` depends solely on FSM state and registered `epi_sub_idx` (never `valid`).
            self.rd_data.ready.eq(epi_beat_done),
            If(self.dma_err,
                NextValue(dma_err_reg, 1),
                NextValue(done_reg,    1),
                NextState("IDLE"),
            ).Elif(self.rd_data.valid,
                If(epi_ch_idx < tn,
                    If(epi_field_idx == 0,
                        epi_bias_wr.we.eq(1),
                        NextValue(epi_field_idx, 1),
                    ).Elif(epi_field_idx == 1,
                        epi_mult_wr.we.eq(1),
                        NextValue(epi_field_idx, 2),
                    ).Else(
                        epi_shift_wr.we.eq(1),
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

        # 2. K-Tile Loop Control (`k_rem` must step cleanly in multiples of `TILE_K`) --------------
        fsm.act("CHECK_KTILE",
            If(k_rem == 0,
                If(self.flags.fields.accum_out,
                    NextState("ISSUE_WR_CMD"),
                ).Else(
                    NextValue(done_reg, 1),
                    NextState("IDLE"),
                ),
            ).Elif(k_rem < tk,
                NextValue(cfg_err_reg, 1),
                NextValue(done_reg,    1),
                NextState("IDLE"),
            ).Else(
                NextState("ISSUE_ACT_CMD"),
            ),
        )

        # 3. Load Activation Sub-Tile (`TM` rows x `TK` bytes, strided by `in_row_stride`) ---------
        fsm.act("ISSUE_ACT_CMD",
            self.rd_cmd.valid.eq(1),
            self.rd_cmd.base.eq(self.in_base.storage + k_act_off),
            self.rd_cmd.row_bytes.eq(tk),
            self.rd_cmd.num_rows.eq(tm),
            self.rd_cmd.row_stride.eq(self.in_row_stride.storage),
            If(self.dma_err,
                NextValue(dma_err_reg, 1),
                NextValue(done_reg,    1),
                NextState("IDLE"),
            ).Elif(self.rd_cmd.ready,
                NextValue(act_wr_cnt, 0),
                NextState("LOAD_ACT"),
            ),
        )

        fsm.act("LOAD_ACT",
            self.rd_data.ready.eq(1),
            If(self.dma_err,
                NextValue(dma_err_reg, 1),
                NextValue(done_reg,    1),
                NextState("IDLE"),
            ).Elif(self.rd_data.valid,
                act_wr_port.we.eq(1),
                If(act_wr_cnt == (act_total_words - 1),
                    NextState("ISSUE_W_CMD"),
                ).Else(
                    NextValue(act_wr_cnt, act_wr_cnt + 1),
                ),
            ),
        )

        # 4. Load Packed Weight Sub-Tile (`TN * TK` contiguous bytes) ------------------------------
        fsm.act("ISSUE_W_CMD",
            self.rd_cmd.valid.eq(1),
            self.rd_cmd.base.eq(self.weight_base.storage + k_w_off),
            self.rd_cmd.row_bytes.eq(tn * tk),
            self.rd_cmd.num_rows.eq(1),
            self.rd_cmd.row_stride.eq(tn * tk),
            If(self.dma_err,
                NextValue(dma_err_reg, 1),
                NextValue(done_reg,    1),
                NextState("IDLE"),
            ).Elif(self.rd_cmd.ready,
                NextValue(w_wr_idx,  0),
                NextValue(w_wr_bank, 0),
                NextState("LOAD_W"),
            ),
        )

        w_bank_we_cases = {b: w_bank_wr_ports[b].we.eq(1) for b in range(beats_per_wstep)}
        fsm.act("LOAD_W",
            self.rd_data.ready.eq(1),
            If(self.dma_err,
                NextValue(dma_err_reg, 1),
                NextValue(done_reg,    1),
                NextState("IDLE"),
            ).Elif(self.rd_data.valid,
                Case(w_wr_bank, w_bank_we_cases),
                If(w_wr_bank == (beats_per_wstep - 1),
                    NextValue(w_wr_bank, 0),
                    If(w_wr_idx == ((w_total_words // beats_per_wstep) - 1),
                        NextValue(comp_ks,     0),
                        NextValue(comp_m,      0),
                        NextValue(comp_ng,     0),
                        NextValue(comp_issued, 0),
                        NextState("COMPUTE"),
                    ).Else(
                        NextValue(w_wr_idx, w_wr_idx + 1),
                    ),
                ).Else(
                    NextValue(w_wr_bank, w_wr_bank + 1),
                ),
            ),
        )

        # 5. Compute `[TM, TN] x TK` Sub-Tile on `SIMDPEArray` -> `TileAccumulator` ----------------
        comp_overwrite = Signal()
        self.comb += [
            comp_overwrite.eq(self.flags.fields.accum_init & first_ktile & (comp_ks == 0)),
            self.pe.ce.eq(1),
            self.pe.tag_i.eq(Cat(comp_m, comp_ng, comp_overwrite)),
        ]

        fsm.act("COMPUTE",
            If(~comp_issued,
                self.pe.valid_i.eq(1),
                If(comp_ng == (n_groups - 1),
                    NextValue(comp_ng, 0),
                    If(comp_m == (tm - 1),
                        NextValue(comp_m, 0),
                        If(comp_ks == (k_steps - 1),
                            NextValue(comp_issued, 1),
                        ).Else(
                            NextValue(comp_ks, comp_ks + 1),
                        ),
                    ).Else(
                        NextValue(comp_m, comp_m + 1),
                    ),
                ).Else(
                    NextValue(comp_ng, comp_ng + 1),
                ),
            ).Elif(~self.pe.s1_valid & ~self.pe.valid_o,
                # All PE pipeline stages have committed into `TileAccumulator`.
                NextValue(k_rem,       k_rem - tk),
                NextValue(k_act_off,   k_act_off + tk),
                NextValue(k_w_off,     k_w_off + (tn * tk)),
                NextValue(first_ktile, 0),
                NextState("CHECK_KTILE"),
            ),
        )

        # 6. Requantize & Stream `[TM, TN]` INT8 Output Tile via `wr_cmd` / `wr_data` --------------
        fsm.act("ISSUE_WR_CMD",
            self.wr_cmd.valid.eq(1),
            self.wr_cmd.base.eq(self.out_base.storage),
            self.wr_cmd.row_bytes.eq(tn),
            self.wr_cmd.num_rows.eq(tm),
            self.wr_cmd.row_stride.eq(self.out_row_stride.storage),
            If(self.dma_err,
                NextValue(dma_err_reg, 1),
                NextValue(done_reg,    1),
                NextState("IDLE"),
            ).Elif(self.wr_cmd.ready,
                NextValue(out_m,         0),
                NextValue(out_n,         0),
                NextValue(feed_done,     0),
                NextValue(pack_byte_idx, 0),
                NextValue(wr_word_valid, 0),
                NextValue(wr_word_last,  0),
                NextState("DRAIN_OUT"),
            ),
        )

        pack_byte_cases = {
            b: NextValue(wr_word_bytes[b], self.epilogue.source.q_i8)
            for b in range(dma_bytes)
        }

        fsm.act("DRAIN_OUT",
            # Feeder -> `RequantEpilogue.sink`.
            self.epilogue.sink.valid.eq(~feed_done),
            self.epilogue.sink.last.eq((out_m == (tm - 1)) & (out_n == (tn - 1))),
            # Packer <- `RequantEpilogue.source` (zero combinational `ready <- valid` dependency).
            self.epilogue.source.ready.eq(~wr_word_valid | self.wr_data.ready),
            self.wr_data.valid.eq(wr_word_valid),

            If(self.dma_err,
                NextValue(dma_err_reg,   1),
                NextValue(done_reg,      1),
                NextValue(wr_word_valid, 0),
                NextState("IDLE"),
            ).Else(
                # Advance `(out_m, out_n)` feeder when accepted by `RequantEpilogue`.
                If(~feed_done & self.epilogue.sink.ready,
                    If(out_n == (tn - 1),
                        NextValue(out_n, 0),
                        If(out_m == (tm - 1),
                            NextValue(feed_done, 1),
                        ).Else(
                            NextValue(out_m, out_m + 1),
                        ),
                    ).Else(
                        NextValue(out_n, out_n + 1),
                    ),
                ),

                # Clear `wr_word_valid` when current packed word handshakes onto `wr_data`.
                If(wr_word_valid & self.wr_data.ready,
                    NextValue(wr_word_valid, 0),
                    If(wr_word_last,
                        NextState("WAIT_WR_DONE"),
                    ),
                ),

                # Capture next quantized INT8 byte from `RequantEpilogue.source`.
                If(self.epilogue.source.valid & self.epilogue.source.ready,
                    Case(pack_byte_idx, pack_byte_cases),
                    If(pack_byte_idx == (dma_bytes - 1),
                        NextValue(pack_byte_idx, 0),
                        NextValue(wr_word_valid, 1),
                        NextValue(wr_word_last,  self.epilogue.source.last),
                    ).Else(
                        NextValue(pack_byte_idx, pack_byte_idx + 1),
                    ),
                ),
            ),
        )

        # 7. Wait until TensorDMA write FIFO has physically drained to DRAM/Wishbone ---------------
        fsm.act("WAIT_WR_DONE",
            If(self.dma_err,
                NextValue(dma_err_reg, 1),
                NextValue(done_reg,    1),
                NextState("IDLE"),
            ).Elif(self.wr_done,
                NextValue(done_reg, 1),
                NextState("IDLE"),
            ),
        )

        # Performance Counters ---------------------------------------------------------------------
        self.comb += stall_sig.eq(
            (self.rd_cmd.valid & ~self.rd_cmd.ready) |
            ((fsm.ongoing("LOAD_EPI") | fsm.ongoing("LOAD_ACT") | fsm.ongoing("LOAD_W")) & ~self.rd_data.valid) |
            (self.wr_cmd.valid & ~self.wr_cmd.ready) |
            (self.wr_data.valid & ~self.wr_data.ready) |
            (fsm.ongoing("WAIT_WR_DONE") & ~self.wr_done)
        )

        self.sync += [
            If(self.ctrl.fields.soft_reset,
                done_reg.eq(0),
                dma_err_reg.eq(0),
                cfg_err_reg.eq(0),
                perf_cyc_reg.eq(0),
                perf_stall_reg.eq(0),
                wr_word_valid.eq(0),
            ).Elif(busy_sig,
                perf_cyc_reg.eq(perf_cyc_reg + 1),
                If(stall_sig,
                    perf_stall_reg.eq(perf_stall_reg + 1),
                ),
            ),
        ]
