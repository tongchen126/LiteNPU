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
    (`is_write=True`).
    """
    def __init__(self, data_width, addr_width, byte_addressed=False, is_write=False):
        self.cmd_sink  = cmd_sink  = stream.Endpoint(DMA_CMD_LAYOUT)
        self.addr_src  = addr_src  = stream.Endpoint([("address", addr_width), ("data", data_width)])
        self.data_sink = data_sink = stream.Endpoint([("data", data_width)])
        self.idle      = Signal()
        self.err       = Signal()

        # # #

        shift      = log2_int(data_width // 8)
        word_width = max(1, addr_width - (shift if byte_addressed else 0))

        row_word_addr  = Signal(word_width)
        words_per_row  = Signal(32 - shift)
        stride_words   = Signal(32 - shift)
        rows_left      = Signal(16)
        col_word       = Signal(32 - shift)
        err_reg        = Signal()

        unaligned = Signal()
        empty_cmd = Signal()
        if shift > 0:
            self.comb += unaligned.eq(
                (cmd_sink.base[:shift]      != 0) |
                (cmd_sink.row_bytes[:shift] != 0) |
                ((cmd_sink.num_rows > 1) & (cmd_sink.row_stride[:shift] != 0))
            )
        self.comb += [
            empty_cmd.eq((cmd_sink.row_bytes == 0) | (cmd_sink.num_rows == 0)),
            self.err.eq(err_reg),
        ]

        cur_word_addr = Signal(word_width)
        self.comb += cur_word_addr.eq(row_word_addr + col_word)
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
                If(unaligned | empty_cmd,
                    NextValue(err_reg, 1),
                ).Else(
                    NextValue(err_reg,       0),
                    NextValue(row_word_addr, cmd_sink.base[shift:]),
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
                addr_src.valid.eq(fsm.ongoing("RUN") & data_sink.valid),
                addr_src.data.eq(data_sink.data),
                addr_src.last.eq(is_last_col & is_last_row),
                data_sink.ready.eq(fsm.ongoing("RUN") & addr_src.ready),
                beat_fire.eq(data_sink.valid & addr_src.ready),
            ]
        else:
            self.comb += [
                addr_src.valid.eq(fsm.ongoing("RUN")),
                addr_src.last.eq(is_last_col & is_last_row),
                beat_fire.eq(addr_src.ready),
            ]

        fsm.act("RUN",
            If(beat_fire,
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
        self.rd_ctrl = ResetInserter()(_Strided2DController(dw, rd_port.address_width, is_write=False))
        self.wr_ctrl = ResetInserter()(_Strided2DController(dw, wr_port.address_width, is_write=True))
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


# Unified TensorDMA Facade -------------------------------------------------------------------------

class TensorDMA(LiteXModule):
    """Unified `TensorDMA` selecting `LiteDRAMNativePort` or `Wishbone` backend behind one contract."""
    def __init__(self, rd_port=None, wr_port=None, wb_rd=None, wb_wr=None, fifo_depth=None):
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

        self.data_width = dw = backend.data_width
        self.rd_cmd     = stream.Endpoint(DMA_CMD_LAYOUT)
        self.rd_data    = stream.Endpoint([("data", dw)])
        self.wr_cmd     = stream.Endpoint(DMA_CMD_LAYOUT)
        self.wr_data    = stream.Endpoint([("data", dw)])
        self.wr_done    = Signal()
        self.dma_err    = Signal()
        self.soft_reset = Signal()

        # # #

        self.comb += [
            self.rd_cmd.connect(backend.rd_cmd),
            backend.rd_data.connect(self.rd_data),
            self.wr_cmd.connect(backend.wr_cmd),
            self.wr_data.connect(backend.wr_data),
            self.wr_done.eq(backend.wr_done),
            self.dma_err.eq(backend.dma_err),
            backend.soft_reset.eq(self.soft_reset),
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
