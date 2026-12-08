#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""2D row-strided burst TensorDMA supporting LiteDRAMNativePort and Wishbone backends (Unit U5)."""

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream
from litex.soc.interconnect import wishbone
from litex.soc.cores.dma import WishboneDMAReader, WishboneDMAWriter

from litedram.common import LiteDRAMNativePort
from litedram.frontend.dma import LiteDRAMDMAReader, LiteDRAMDMAWriter

from litexnn.core.engine import DMA_CMD_LAYOUT


# 2D Strided Address Generator Helper --------------------------------------------------------------

class _Strided2DController(LiteXModule):
    """Shared 2D row-strided `(base, row_bytes, num_rows, row_stride)` word address generator.

    Converts byte-addressed 2D commands on `cmd_sink` into word-addressed beats (`addr`, `last`)
    for either a DMA reader sink (`is_write=False`) or a DMA writer sink paired with `data_sink`
    (`is_write=True`). Optional `max_words` / `reject_high_bit` enforce capacity & region bounds.
    """
    def __init__(
        self,
        data_width,
        addr_width,
        byte_addressed=False,
        is_write=False,
        max_words=None,
        reject_high_bit=False,
        strip_high_bit=False,
    ):
        self.cmd_sink  = cmd_sink  = stream.Endpoint(DMA_CMD_LAYOUT)
        self.addr_src  = addr_src  = stream.Endpoint([("address", addr_width), ("data", data_width)])
        self.data_sink = data_sink = stream.Endpoint([("data", data_width)])
        self.idle      = Signal()
        self.err       = Signal()

        # # #

        shift          = log2_int(data_width // 8)
        word_width     = max(1, addr_width - (shift if byte_addressed else 0))
        row_addr_width = max(word_width, bits_for(max_words) + 2) if max_words is not None else word_width

        row_word_addr  = Signal(row_addr_width)
        words_per_row  = Signal(32 - shift)
        stride_words   = Signal(32 - shift)
        rows_left      = Signal(16)
        col_word       = Signal(32 - shift)
        err_reg        = Signal()

        base_hi_bit = 31 if strip_high_bit else 32
        base_words  = Signal(base_hi_bit - shift)
        self.comb += base_words.eq(cmd_sink.base[shift:base_hi_bit])

        unaligned   = Signal()
        empty_cmd   = Signal()
        oob_cmd     = Signal()
        run_row_oob = Signal()
        if shift > 0:
            self.comb += unaligned.eq(
                (cmd_sink.base[:shift]      != 0) |
                (cmd_sink.row_bytes[:shift] != 0) |
                ((cmd_sink.num_rows > 1) & (cmd_sink.row_stride[:shift] != 0))
            )
        oob_terms = []
        if reject_high_bit:
            oob_terms.append(cmd_sink.base[31])
        if max_words is not None:
            req_wpr   = Signal(32 - shift)
            req_str   = Signal(32 - shift)
            end0_word = Signal(max(len(base_words), 32 - shift) + 1)
            row_end_w = Signal(max(row_addr_width, 32 - shift) + 1)
            self.comb += [
                req_wpr.eq(cmd_sink.row_bytes[shift:]),
                req_str.eq(cmd_sink.row_stride[shift:]),
                end0_word.eq(base_words + req_wpr),
                row_end_w.eq(row_word_addr + words_per_row),
                run_row_oob.eq((row_word_addr >= max_words) | (row_end_w > max_words)),
            ]
            oob_terms.append(
                (base_words >= max_words) |
                (end0_word > max_words) |
                ((cmd_sink.num_rows > 1) & (req_str > max_words))
            )
        if oob_terms:
            self.comb += oob_cmd.eq(Reduce("OR", oob_terms))

        self.comb += [
            empty_cmd.eq((cmd_sink.row_bytes == 0) | (cmd_sink.num_rows == 0)),
            self.err.eq(err_reg),
        ]

        cur_word_addr = Signal(word_width)
        self.comb += cur_word_addr.eq(row_word_addr[:word_width] + col_word)
        if byte_addressed:
            self.comb += addr_src.address.eq(cur_word_addr << shift)
        else:
            self.comb += addr_src.address.eq(cur_word_addr)

        is_last_col = Signal()
        is_last_row = Signal()
        self.comb += [
            is_last_col.eq(col_word == (words_per_row - 1)),
            is_last_row.eq(rows_left == 1),
        ]

        self.fsm = fsm = FSM(reset_state="IDLE")
        self.comb += self.idle.eq(fsm.ongoing("IDLE"))

        fsm.act("IDLE",
            cmd_sink.ready.eq(1),
            If(cmd_sink.valid,
                If(unaligned | empty_cmd | oob_cmd,
                    NextValue(err_reg, 1),
                ).Else(
                    NextValue(err_reg,       0),
                    NextValue(row_word_addr, base_words),
                    NextValue(words_per_row, cmd_sink.row_bytes[shift:]),
                    NextValue(stride_words,  cmd_sink.row_stride[shift:]),
                    NextValue(rows_left,     cmd_sink.num_rows),
                    NextValue(col_word,      0),
                    NextState("RUN"),
                ),
            ),
        )

        beat_fire = Signal()
        if is_write:
            self.comb += [
                addr_src.valid.eq(fsm.ongoing("RUN") & ~run_row_oob & data_sink.valid),
                addr_src.data.eq(data_sink.data),
                addr_src.last.eq(is_last_col & is_last_row),
                data_sink.ready.eq(fsm.ongoing("RUN") & ~run_row_oob & addr_src.ready),
                beat_fire.eq(~run_row_oob & data_sink.valid & addr_src.ready),
            ]
        else:
            self.comb += [
                addr_src.valid.eq(fsm.ongoing("RUN") & ~run_row_oob),
                addr_src.last.eq(is_last_col & is_last_row),
                beat_fire.eq(~run_row_oob & addr_src.ready),
            ]

        fsm.act("RUN",
            If(run_row_oob,
                NextValue(err_reg, 1),
                NextState("IDLE"),
            ).Elif(beat_fire,
                If(is_last_col,
                    NextValue(col_word,      0),
                    NextValue(row_word_addr, row_word_addr + stride_words),
                    If(is_last_row,
                        NextState("IDLE"),
                    ).Else(
                        NextValue(rows_left, rows_left - 1),
                    ),
                ).Else(
                    NextValue(col_word, col_word + 1),
                ),
            ),
        )


# LiteDRAM NativePort Backend ----------------------------------------------------------------------

class TensorDMANative(LiteXModule):
    """High-bandwidth 2D strided TensorDMA over dedicated `LiteDRAMNativePort` read/write ports.

    Follows all high-speed LiteDRAM DMA rules (`example_custom_ip_dma.py`):
      - `fifo_depth >= 32` on `LiteDRAMDMAReader` to pipeline DRAM CAS/PHY latency.
      - `fifo_buffered=False` on `LiteDRAMDMAWriter` for 1-cycle LUTRAM write fallthrough.
      - `wr_done` waits for both 2D command completion AND `~writer.fifo.source.valid` write drain.
    """
    def __init__(self, rd_port, wr_port, fifo_depth=32):
        if not isinstance(rd_port, LiteDRAMNativePort) or not isinstance(wr_port, LiteDRAMNativePort):
            raise TypeError("TensorDMANative requires LiteDRAMNativePort instances for rd_port and wr_port.")
        if rd_port.data_width != wr_port.data_width:
            raise ValueError(
                f"rd_port.data_width ({rd_port.data_width}) != wr_port.data_width ({wr_port.data_width})."
            )

        self.data_width = dw = rd_port.data_width
        self.rd_port    = rd_port
        self.wr_port    = wr_port

        # Engine-facing stream & status interface.
        self.rd_cmd     = stream.Endpoint(DMA_CMD_LAYOUT)
        self.rd_data    = stream.Endpoint([("data", dw)])
        self.wr_cmd     = stream.Endpoint(DMA_CMD_LAYOUT)
        self.wr_data    = stream.Endpoint([("data", dw)])
        self.wr_done    = Signal()
        self.dma_err    = Signal()
        self.soft_reset = Signal()

        # Submodules.
        self.reader  = LiteDRAMDMAReader(rd_port, fifo_depth=fifo_depth, fifo_buffered=False, with_csr=False)
        self.writer  = LiteDRAMDMAWriter(wr_port, fifo_depth=fifo_depth, fifo_buffered=False, with_csr=False)
        self.rd_ctrl = ResetInserter()(
            _Strided2DController(dw, rd_port.address_width, is_write=False, reject_high_bit=True)
        )
        self.wr_ctrl = ResetInserter()(
            _Strided2DController(dw, wr_port.address_width, is_write=True, reject_high_bit=True)
        )
        self.wr_fifo = ResetInserter()(stream.SyncFIFO([("data", dw)], depth=fifo_depth, buffered=False))

        # # #

        self.comb += [
            self.rd_ctrl.reset.eq(self.soft_reset),
            self.wr_ctrl.reset.eq(self.soft_reset),
            self.wr_fifo.reset.eq(self.soft_reset),
            self.reader.enable.eq(~self.soft_reset),

            # Read path: `rd_cmd` -> `rd_ctrl` -> `LiteDRAMDMAReader` -> `rd_data`.
            self.rd_cmd.connect(self.rd_ctrl.cmd_sink),
            self.reader.sink.valid.eq(self.rd_ctrl.addr_src.valid),
            self.reader.sink.last.eq(self.rd_ctrl.addr_src.last),
            self.reader.sink.address.eq(self.rd_ctrl.addr_src.address),
            self.rd_ctrl.addr_src.ready.eq(self.reader.sink.ready),
            self.reader.source.connect(self.rd_data),

            # Write path: `wr_cmd` + (`wr_data` -> `wr_fifo`) -> `wr_ctrl` -> `LiteDRAMDMAWriter`.
            self.wr_cmd.connect(self.wr_ctrl.cmd_sink),
            self.wr_data.connect(self.wr_fifo.sink),
            self.wr_fifo.source.connect(self.wr_ctrl.data_sink),
            self.writer.sink.valid.eq(self.wr_ctrl.addr_src.valid),
            self.writer.sink.last.eq(self.wr_ctrl.addr_src.last),
            self.writer.sink.address.eq(self.wr_ctrl.addr_src.address),
            self.writer.sink.data.eq(self.wr_ctrl.addr_src.data),
            self.wr_ctrl.addr_src.ready.eq(self.writer.sink.ready),

            # Status: wait for both command completion AND write FIFO drain (`~writer.fifo.source.valid`).
            self.wr_done.eq(self.wr_ctrl.idle & ~self.wr_fifo.source.valid & ~self.writer.fifo.source.valid),
            self.dma_err.eq(self.rd_ctrl.err | self.wr_ctrl.err),
        ]

    def connect_engine(self, engine):
        return [
            engine.rd_cmd.connect(self.rd_cmd),
            self.rd_data.connect(engine.rd_data),
            engine.wr_cmd.connect(self.wr_cmd),
            engine.wr_data.connect(self.wr_data),
            engine.wr_done.eq(self.wr_done),
            engine.dma_err.eq(self.dma_err),
            self.soft_reset.eq(engine.soft_reset),
        ]


# Wishbone Backend ---------------------------------------------------------------------------------

class TensorDMAWishbone(LiteXModule):
    """2D strided TensorDMA over Wishbone (`with_byteswap=False` preserving little-endian byte lanes).

    Supports either separate `(wb_rd, wb_wr)` Wishbone master interfaces or a single shared `wb_rd`
    interface (automatically arbitrated internally).
    """
    def __init__(self, wb_rd, wb_wr=None, fifo_depth=16):
        if not isinstance(wb_rd, wishbone.Interface):
            raise TypeError("TensorDMAWishbone requires a wishbone.Interface for wb_rd.")

        if wb_wr is None or wb_wr is wb_rd:
            shared_bus = wb_rd
            wb_rd_int  = wishbone.Interface.like(shared_bus)
            wb_wr_int  = wishbone.Interface.like(shared_bus)
            self.arbiter = wishbone.Arbiter([wb_rd_int, wb_wr_int], shared_bus)
        else:
            if not isinstance(wb_wr, wishbone.Interface):
                raise TypeError("wb_wr must be a wishbone.Interface or None.")
            if wb_rd.data_width != wb_wr.data_width:
                raise ValueError(f"wb_rd.data_width ({wb_rd.data_width}) != wb_wr.data_width ({wb_wr.data_width}).")
            wb_rd_int = wb_rd
            wb_wr_int = wb_wr

        self.data_width = dw = wb_rd_int.data_width
        self.wb_rd      = wb_rd_int
        self.wb_wr      = wb_wr_int

        # Engine-facing stream & status interface.
        self.rd_cmd     = stream.Endpoint(DMA_CMD_LAYOUT)
        self.rd_data    = stream.Endpoint([("data", dw)])
        self.wr_cmd     = stream.Endpoint(DMA_CMD_LAYOUT)
        self.wr_data    = stream.Endpoint([("data", dw)])
        self.wr_done    = Signal()
        self.dma_err    = Signal()
        self.soft_reset = Signal()

        # Submodules (`with_byteswap=False` keeps byte `b` on `data[8*b + 7 : 8*b]`).
        rd_byte_addr = (wb_rd_int.addressing == "byte")
        wr_byte_addr = (wb_wr_int.addressing == "byte")

        self.reader  = ResetInserter()(
            WishboneDMAReader(wb_rd_int, fifo_depth=fifo_depth, with_csr=False, with_byteswap=False)
        )
        self.writer  = ResetInserter()(
            WishboneDMAWriter(wb_wr_int, with_csr=False, with_byteswap=False)
        )
        self.rd_ctrl = ResetInserter()(
            _Strided2DController(dw, wb_rd_int.adr_width, byte_addressed=rd_byte_addr, is_write=False)
        )
        self.wr_ctrl = ResetInserter()(
            _Strided2DController(dw, wb_wr_int.adr_width, byte_addressed=wr_byte_addr, is_write=True)
        )
        self.wr_fifo = ResetInserter()(
            stream.SyncFIFO([("data", dw)], depth=fifo_depth, buffered=False)
        )

        # # #

        self.comb += [
            self.reader.reset.eq(self.soft_reset),
            self.writer.reset.eq(self.soft_reset),
            self.rd_ctrl.reset.eq(self.soft_reset),
            self.wr_ctrl.reset.eq(self.soft_reset),
            self.wr_fifo.reset.eq(self.soft_reset),

            # Read path.
            self.rd_cmd.connect(self.rd_ctrl.cmd_sink),
            self.reader.sink.valid.eq(self.rd_ctrl.addr_src.valid),
            self.reader.sink.last.eq(self.rd_ctrl.addr_src.last),
            self.reader.sink.address.eq(self.rd_ctrl.addr_src.address),
            self.rd_ctrl.addr_src.ready.eq(self.reader.sink.ready),
            self.reader.source.connect(self.rd_data),

            # Write path (decoupled through `wr_fifo` so `wr_data.ready` never depends on `bus.ack`).
            self.wr_cmd.connect(self.wr_ctrl.cmd_sink),
            self.wr_data.connect(self.wr_fifo.sink),
            self.wr_fifo.source.connect(self.wr_ctrl.data_sink),
            self.writer.sink.valid.eq(self.wr_ctrl.addr_src.valid),
            self.writer.sink.last.eq(self.wr_ctrl.addr_src.last),
            self.writer.sink.address.eq(self.wr_ctrl.addr_src.address),
            self.writer.sink.data.eq(self.wr_ctrl.addr_src.data),
            self.wr_ctrl.addr_src.ready.eq(self.writer.sink.ready),

            # Status.
            self.wr_done.eq(self.wr_ctrl.idle & ~self.wr_fifo.source.valid),
            self.dma_err.eq(self.rd_ctrl.err | self.wr_ctrl.err),
        ]

    def connect_engine(self, engine):
        return [
            engine.rd_cmd.connect(self.rd_cmd),
            self.rd_data.connect(engine.rd_data),
            engine.wr_cmd.connect(self.wr_cmd),
            engine.wr_data.connect(self.wr_data),
            engine.wr_done.eq(self.wr_done),
            engine.dma_err.eq(self.dma_err),
            self.soft_reset.eq(engine.soft_reset),
        ]


# Vendor-Agnostic On-Chip Synchronous Block RAM Scratchpad -----------------------------------------

class OnChipArenaScratchpad(LiteXModule):
    """1-beat/cycle vendor-agnostic synchronous Block RAM (`Memory(..., async_read=False)`) DMA target.

    Uses strictly 2 ports (1 write port + 1 synchronous read port feeding a small skid/output FIFO
    so BRAM `DO` outputs register directly without combinational muxing) and enforces alignment and
    `[0 .. size_bytes)` capacity bounds via `dma_err`.
    """
    def __init__(self, data_width: int, size_bytes: int, fifo_depth: int = 8):
        dma_bytes = data_width // 8
        if size_bytes <= 0 or (size_bytes % dma_bytes) != 0:
            raise ValueError(
                f"OnChipArenaScratchpad size_bytes ({size_bytes}) must be a positive multiple of {dma_bytes}."
            )
        if fifo_depth < 4:
            raise ValueError(f"OnChipArenaScratchpad fifo_depth ({fifo_depth}) must be >= 4.")

        num_words = size_bytes // dma_bytes
        addr_bits = max(1, bits_for(max(1, num_words - 1)))

        self.data_width = dw = data_width
        self.size_bytes = size_bytes
        self.num_words  = num_words

        self.rd_cmd     = stream.Endpoint(DMA_CMD_LAYOUT)
        self.rd_data    = stream.Endpoint([("data", dw)])
        self.wr_cmd     = stream.Endpoint(DMA_CMD_LAYOUT)
        self.wr_data    = stream.Endpoint([("data", dw)])
        self.wr_done    = Signal()
        self.dma_err    = Signal()
        self.soft_reset = Signal()

        self.rd_ctrl = ResetInserter()(
            _Strided2DController(
                dw, addr_bits, is_write=False, max_words=num_words, strip_high_bit=True,
            )
        )
        self.wr_ctrl = ResetInserter()(
            _Strided2DController(
                dw, addr_bits, is_write=True, max_words=num_words, strip_high_bit=True,
            )
        )
        self.rd_fifo = ResetInserter()(stream.SyncFIFO([("data", dw)], depth=fifo_depth, buffered=True))
        self.wr_fifo = ResetInserter()(stream.SyncFIFO([("data", dw)], depth=fifo_depth, buffered=False))

        # # #

        mem = Memory(dw, num_words, name="onchip_scratchpad_mem")
        self.mem = mem
        wr_port = mem.get_port(write_capable=True)
        rd_port = mem.get_port(async_read=False)
        self.specials += mem, wr_port, rd_port

        rd_pipe_valid = Signal()
        rd_pipe_last  = Signal(reset_less=True)
        can_issue_rd  = Signal()
        rd_in_flight  = Signal(bits_for(fifo_depth + 2))

        self.comb += [
            self.rd_ctrl.reset.eq(self.soft_reset),
            self.wr_ctrl.reset.eq(self.soft_reset),
            self.rd_fifo.reset.eq(self.soft_reset),
            self.wr_fifo.reset.eq(self.soft_reset),

            # Synchronous 1-cycle BRAM read pipeline with pre-reserved FIFO credit (1.0 beat/cycle).
            self.rd_cmd.connect(self.rd_ctrl.cmd_sink),
            rd_in_flight.eq(self.rd_fifo.level + rd_pipe_valid),
            can_issue_rd.eq(rd_in_flight < (fifo_depth - 1)),
            rd_port.adr.eq(self.rd_ctrl.addr_src.address),
            self.rd_ctrl.addr_src.ready.eq(can_issue_rd),
            self.rd_fifo.sink.valid.eq(rd_pipe_valid),
            self.rd_fifo.sink.last.eq(rd_pipe_last),
            self.rd_fifo.sink.data.eq(rd_port.dat_r),
            self.rd_fifo.source.connect(self.rd_data),

            # Synchronous 1-beat/cycle BRAM write path.
            self.wr_cmd.connect(self.wr_ctrl.cmd_sink),
            self.wr_data.connect(self.wr_fifo.sink),
            self.wr_fifo.source.connect(self.wr_ctrl.data_sink),
            wr_port.adr.eq(self.wr_ctrl.addr_src.address),
            wr_port.dat_w.eq(self.wr_ctrl.addr_src.data),
            wr_port.we.eq(self.wr_ctrl.addr_src.valid),
            self.wr_ctrl.addr_src.ready.eq(1),

            self.wr_done.eq(self.wr_ctrl.idle & ~self.wr_fifo.source.valid),
            self.dma_err.eq(self.rd_ctrl.err | self.wr_ctrl.err),
        ]

        self.sync += [
            If(self.soft_reset,
                rd_pipe_valid.eq(0),
            ).Else(
                rd_pipe_valid.eq(self.rd_ctrl.addr_src.valid & can_issue_rd),
                If(self.rd_ctrl.addr_src.valid & can_issue_rd,
                    rd_pipe_last.eq(self.rd_ctrl.addr_src.last),
                ),
            ),
        ]


# Registered 2-Slot DMA Command Skid Buffer --------------------------------------------------------

class _CmdSkidBuffer(LiteXModule):
    """2-register full skid buffer breaking both forward payload/valid and backward ready paths."""
    def __init__(self):
        self.clear  = Signal()
        self.sink   = sink   = stream.Endpoint(DMA_CMD_LAYOUT)
        self.source = source = stream.Endpoint(DMA_CMD_LAYOUT)

        # # #

        b0_valid = Signal()
        b0_first = Signal(reset_less=True)
        b0_last  = Signal(reset_less=True)
        b0_base  = Signal(32, reset_less=True)
        b0_rbyte = Signal(32, reset_less=True)
        b0_nrows = Signal(16, reset_less=True)
        b0_rstr  = Signal(32, reset_less=True)

        b1_valid = Signal()
        b1_first = Signal(reset_less=True)
        b1_last  = Signal(reset_less=True)
        b1_base  = Signal(32, reset_less=True)
        b1_rbyte = Signal(32, reset_less=True)
        b1_nrows = Signal(16, reset_less=True)
        b1_rstr  = Signal(32, reset_less=True)

        push = Signal()
        pop  = Signal()
        self.comb += [
            sink.ready.eq(~b1_valid),
            source.valid.eq(b0_valid),
            source.first.eq(b0_first),
            source.last.eq(b0_last),
            source.base.eq(b0_base),
            source.row_bytes.eq(b0_rbyte),
            source.num_rows.eq(b0_nrows),
            source.row_stride.eq(b0_rstr),
            push.eq(sink.valid & ~b1_valid),
            pop.eq(b0_valid & source.ready),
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
                    b0_base.eq(sink.base),
                    b0_rbyte.eq(sink.row_bytes),
                    b0_nrows.eq(sink.num_rows),
                    b0_rstr.eq(sink.row_stride),
                ),
            ).Elif(~b1_valid,
                If(push & pop,
                    b0_valid.eq(1),
                    b0_first.eq(sink.first),
                    b0_last.eq(sink.last),
                    b0_base.eq(sink.base),
                    b0_rbyte.eq(sink.row_bytes),
                    b0_nrows.eq(sink.num_rows),
                    b0_rstr.eq(sink.row_stride),
                ).Elif(push & ~pop,
                    b1_valid.eq(1),
                    b1_first.eq(sink.first),
                    b1_last.eq(sink.last),
                    b1_base.eq(sink.base),
                    b1_rbyte.eq(sink.row_bytes),
                    b1_nrows.eq(sink.num_rows),
                    b1_rstr.eq(sink.row_stride),
                ).Elif(~push & pop,
                    b0_valid.eq(0),
                ),
            ).Else(
                If(pop,
                    b0_first.eq(b1_first),
                    b0_last.eq(b1_last),
                    b0_base.eq(b1_base),
                    b0_rbyte.eq(b1_rbyte),
                    b0_nrows.eq(b1_nrows),
                    b0_rstr.eq(b1_rstr),
                    b1_valid.eq(0),
                ),
            ),
        ]


# Unified TensorDMA Facade -------------------------------------------------------------------------

class TensorDMA(LiteXModule):
    """Unified `TensorDMA` selecting `LiteDRAMNativePort` or `Wishbone` (+ optional On-Chip Scratchpad)."""
    def __init__(
        self,
        rd_port=None,
        wr_port=None,
        wb_rd=None,
        wb_wr=None,
        fifo_depth=None,
        onchip_arena_bytes: int = 0,
    ):
        if rd_port is not None or wr_port is not None:
            if rd_port is None or wr_port is None:
                raise ValueError("Both rd_port and wr_port must be provided for LiteDRAMNativePort mode.")
            if wb_rd is not None or wb_wr is not None:
                raise ValueError("Specify either (rd_port, wr_port) OR (wb_rd, wb_wr), not both.")
            depth = 32 if fifo_depth is None else fifo_depth
            self.backend = backend = TensorDMANative(rd_port, wr_port, fifo_depth=depth)
        elif wb_rd is not None:
            depth = 16 if fifo_depth is None else fifo_depth
            self.backend = backend = TensorDMAWishbone(wb_rd, wb_wr=wb_wr, fifo_depth=depth)
        else:
            raise ValueError("TensorDMA requires either (rd_port, wr_port) or wb_rd.")

        self.data_width         = dw = backend.data_width
        self.onchip_arena_bytes = int(onchip_arena_bytes)
        self.rd_cmd             = stream.Endpoint(DMA_CMD_LAYOUT)
        self.rd_data            = stream.Endpoint([("data", dw)])
        self.wr_cmd             = stream.Endpoint(DMA_CMD_LAYOUT)
        self.wr_data            = stream.Endpoint([("data", dw)])
        self.wr_done            = Signal()
        self.ext_wr_drained     = Signal(reset=1)
        self.dma_err            = Signal()
        self.soft_reset         = Signal()

        if self.onchip_arena_bytes > 0:
            self.rd_cmd_skid = rd_skid = _CmdSkidBuffer()
            self.wr_cmd_skid = wr_skid = _CmdSkidBuffer()
            self.scratchpad  = scratchpad = OnChipArenaScratchpad(dw, self.onchip_arena_bytes)

        # # #

        if self.onchip_arena_bytes <= 0:
            self.comb += [
                self.rd_cmd.connect(backend.rd_cmd),
                backend.rd_data.connect(self.rd_data),
                self.wr_cmd.connect(backend.wr_cmd),
                self.wr_data.connect(backend.wr_data),
                self.wr_done.eq(backend.wr_done & self.ext_wr_drained),
                self.dma_err.eq(backend.dma_err),
                backend.soft_reset.eq(self.soft_reset),
            ]
        else:
            self.comb += [
                rd_skid.clear.eq(self.soft_reset | self.dma_err),
                wr_skid.clear.eq(self.soft_reset | self.dma_err),
                self.rd_cmd.connect(rd_skid.sink),
                self.wr_cmd.connect(wr_skid.sink),
            ]
            rd_cmd_in = rd_skid.source
            wr_cmd_in = wr_skid.source

            rd_flight_cnt   = Signal(4)
            rd_cur_onchip   = Signal()
            req_rd_onchip   = Signal()
            rd_target_match = Signal()
            rd_can_accept   = Signal()
            rd_cmd_fire     = Signal()
            rd_last_fire    = Signal()

            wr_active       = Signal()
            wr_cur_onchip   = Signal()
            req_wr_onchip   = Signal()
            wr_can_accept   = Signal()
            wr_cmd_fire     = Signal()
            wr_last_fire    = Signal()

            self.comb += [
                backend.soft_reset.eq(self.soft_reset),
                scratchpad.soft_reset.eq(self.soft_reset),

                # In-order Read Router (`base[31] == 1` -> `scratchpad`, `0` -> `backend`).
                req_rd_onchip.eq(rd_cmd_in.base[31]),
                rd_target_match.eq((rd_flight_cnt == 0) | (req_rd_onchip == rd_cur_onchip)),
                rd_can_accept.eq(rd_target_match & (rd_flight_cnt != 8)),

                scratchpad.rd_cmd.base.eq(rd_cmd_in.base),
                scratchpad.rd_cmd.row_bytes.eq(rd_cmd_in.row_bytes),
                scratchpad.rd_cmd.num_rows.eq(rd_cmd_in.num_rows),
                scratchpad.rd_cmd.row_stride.eq(rd_cmd_in.row_stride),
                scratchpad.rd_cmd.valid.eq(rd_cmd_in.valid & rd_can_accept & req_rd_onchip),

                backend.rd_cmd.base.eq(rd_cmd_in.base),
                backend.rd_cmd.row_bytes.eq(rd_cmd_in.row_bytes),
                backend.rd_cmd.num_rows.eq(rd_cmd_in.num_rows),
                backend.rd_cmd.row_stride.eq(rd_cmd_in.row_stride),
                backend.rd_cmd.valid.eq(rd_cmd_in.valid & rd_can_accept & ~req_rd_onchip),

                rd_cmd_in.ready.eq(
                    rd_can_accept & Mux(req_rd_onchip, scratchpad.rd_cmd.ready, backend.rd_cmd.ready)
                ),
                rd_cmd_fire.eq(rd_cmd_in.valid & rd_cmd_in.ready),

                If(rd_cur_onchip,
                    self.rd_data.valid.eq(scratchpad.rd_data.valid),
                    self.rd_data.first.eq(scratchpad.rd_data.first),
                    self.rd_data.last.eq(scratchpad.rd_data.last),
                    self.rd_data.data.eq(scratchpad.rd_data.data),
                    scratchpad.rd_data.ready.eq(self.rd_data.ready),
                    backend.rd_data.ready.eq(0),
                ).Else(
                    self.rd_data.valid.eq(backend.rd_data.valid),
                    self.rd_data.first.eq(backend.rd_data.first),
                    self.rd_data.last.eq(backend.rd_data.last),
                    self.rd_data.data.eq(backend.rd_data.data),
                    backend.rd_data.ready.eq(self.rd_data.ready),
                    scratchpad.rd_data.ready.eq(0),
                ),
                rd_last_fire.eq(self.rd_data.valid & self.rd_data.ready & self.rd_data.last),

                # In-order Write Router (`base[31] == 1` -> `scratchpad`, `0` -> `backend`).
                req_wr_onchip.eq(wr_cmd_in.base[31]),
                wr_can_accept.eq(
                    ~wr_active &
                    Mux(
                        req_wr_onchip == wr_cur_onchip,
                        Constant(1, 1),
                        Mux(wr_cur_onchip, scratchpad.wr_done, backend.wr_done),
                    )
                ),

                scratchpad.wr_cmd.base.eq(wr_cmd_in.base),
                scratchpad.wr_cmd.row_bytes.eq(wr_cmd_in.row_bytes),
                scratchpad.wr_cmd.num_rows.eq(wr_cmd_in.num_rows),
                scratchpad.wr_cmd.row_stride.eq(wr_cmd_in.row_stride),
                scratchpad.wr_cmd.valid.eq(wr_cmd_in.valid & wr_can_accept & req_wr_onchip),

                backend.wr_cmd.base.eq(wr_cmd_in.base),
                backend.wr_cmd.row_bytes.eq(wr_cmd_in.row_bytes),
                backend.wr_cmd.num_rows.eq(wr_cmd_in.num_rows),
                backend.wr_cmd.row_stride.eq(wr_cmd_in.row_stride),
                backend.wr_cmd.valid.eq(wr_cmd_in.valid & wr_can_accept & ~req_wr_onchip),

                wr_cmd_in.ready.eq(
                    wr_can_accept & Mux(req_wr_onchip, scratchpad.wr_cmd.ready, backend.wr_cmd.ready)
                ),
                wr_cmd_fire.eq(wr_cmd_in.valid & wr_cmd_in.ready),

                If(wr_active & wr_cur_onchip,
                    scratchpad.wr_data.valid.eq(self.wr_data.valid),
                    scratchpad.wr_data.first.eq(self.wr_data.first),
                    scratchpad.wr_data.last.eq(self.wr_data.last),
                    scratchpad.wr_data.data.eq(self.wr_data.data),
                    self.wr_data.ready.eq(scratchpad.wr_data.ready),
                    backend.wr_data.valid.eq(0),
                ).Elif(wr_active,
                    backend.wr_data.valid.eq(self.wr_data.valid),
                    backend.wr_data.first.eq(self.wr_data.first),
                    backend.wr_data.last.eq(self.wr_data.last),
                    backend.wr_data.data.eq(self.wr_data.data),
                    self.wr_data.ready.eq(backend.wr_data.ready),
                    scratchpad.wr_data.valid.eq(0),
                ).Else(
                    backend.wr_data.valid.eq(0),
                    scratchpad.wr_data.valid.eq(0),
                    self.wr_data.ready.eq(0),
                ),
                wr_last_fire.eq(self.wr_data.valid & self.wr_data.ready & self.wr_data.last),

                self.wr_done.eq(
                    ~wr_skid.source.valid & ~wr_active &
                    backend.wr_done & scratchpad.wr_done & self.ext_wr_drained
                ),
                self.dma_err.eq(backend.dma_err | scratchpad.dma_err),
            ]

            self.sync += [
                If(self.soft_reset | self.dma_err,
                    rd_flight_cnt.eq(0),
                    wr_active.eq(0),
                ).Else(
                    If(rd_cmd_fire,
                        rd_cur_onchip.eq(req_rd_onchip),
                    ),
                    If(rd_cmd_fire & ~rd_last_fire,
                        rd_flight_cnt.eq(rd_flight_cnt + 1),
                    ).Elif(~rd_cmd_fire & rd_last_fire & (rd_flight_cnt != 0),
                        rd_flight_cnt.eq(rd_flight_cnt - 1),
                    ),
                    If(wr_cmd_fire,
                        wr_active.eq(1),
                        wr_cur_onchip.eq(req_wr_onchip),
                    ).Elif(wr_last_fire,
                        wr_active.eq(0),
                    ),
                ),
            ]

    def connect_engine(self, engine):
        return [
            engine.rd_cmd.connect(self.rd_cmd),
            self.rd_data.connect(engine.rd_data),
            engine.wr_cmd.connect(self.wr_cmd),
            engine.wr_data.connect(self.wr_data),
            engine.wr_done.eq(self.wr_done),
            engine.dma_err.eq(self.dma_err),
            self.soft_reset.eq(engine.soft_reset),
        ]
