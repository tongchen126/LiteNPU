#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""2D row-strided 48-bit burst TensorDMA supporting AXI4, LiteDRAMNativePort, and Wishbone backends (Unit U5)."""

from migen import *
from migen.genlib import fifo as migen_fifo

from litex.gen import *
from litex.soc.interconnect import stream
from litex.soc.interconnect import wishbone
from litex.soc.interconnect.axi.axi_full import AXIInterface
from litex.soc.cores.dma import WishboneDMAReader, WishboneDMAWriter

from litedram.common import LiteDRAMNativePort
from litedram.frontend.dma import LiteDRAMDMAReader, LiteDRAMDMAWriter

from litenpu.common import LITENPU_DMA_TIMEOUT_DEFAULT, PHYS_ADDR_BITS
from litenpu.core.subengine import DMA_CMD_LAYOUT, make_dma_cmd_layout


_VALID_FIFO_RAM_STYLES       = ("auto", "block", "distributed")
_VALID_SCRATCHPAD_RAM_STYLES = ("auto", "block", "distributed", "ultra")
_BRAM_AUTO_MIN_WIDTH         = 128
_BRAM_AUTO_MIN_DEPTH         = 32


def _normalize_fifo_ram_style(ram_style: str | None) -> str:
    if ram_style is None:
        return "auto"
    style = str(ram_style).strip().lower()
    if style not in _VALID_FIFO_RAM_STYLES:
        raise ValueError(
            f"Unsupported fifo_ram_style={ram_style!r}; expected one of {_VALID_FIFO_RAM_STYLES}."
        )
    return style


def _normalize_scratchpad_ram_style(ram_style: str | None) -> str | None:
    if ram_style is None:
        return None
    style = str(ram_style).strip().lower()
    if style not in _VALID_SCRATCHPAD_RAM_STYLES:
        raise ValueError(
            f"Unsupported scratchpad ram_style={ram_style!r}; "
            f"expected None or one of {_VALID_SCRATCHPAD_RAM_STYLES}."
        )
    return None if style == "auto" else style


def resolve_fifo_ram_style(
    width:           int,
    depth:           int,
    fifo_ram_style:  str | None = None,
    *,
    small_ram_style: str | None = None,
) -> str:
    """Resolve effective FIFO RAM style (`'auto'`, `'block'`, or `'distributed'`).

    When effective mode is `'auto'`, wide and deep FIFOs (`width >= 128` and `depth >= 32`)
    automatically resolve to `'block'` so synthesis maps them to synchronous-read BRAM rather
    than distributed LUTRAM.
    """
    raw   = small_ram_style if fifo_ram_style is None else fifo_ram_style
    style = _normalize_fifo_ram_style(raw)
    if style == "auto":
        if int(width) >= _BRAM_AUTO_MIN_WIDTH and int(depth) >= _BRAM_AUTO_MIN_DEPTH:
            return "block"
        return "auto"
    return style


def _collect_module_memories(obj) -> list[Memory]:
    """Collect every Migen `Memory` owned by `obj` (walking `_fragment.specials` and `_submodules`)."""
    seen_mods = set()
    seen_mems = set()
    memories  = []
    stack     = [obj]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen_mods:
            continue
        seen_mods.add(id(cur))
        if isinstance(cur, Memory):
            if id(cur) not in seen_mems:
                seen_mems.add(id(cur))
                memories.append(cur)
            continue
        frag = getattr(cur, "_fragment", None)
        if frag is not None:
            for sp in getattr(frag, "specials", ()):
                if isinstance(sp, Memory) and id(sp) not in seen_mems:
                    seen_mems.add(id(sp))
                    memories.append(sp)
        for _, sub in getattr(cur, "_submodules", ()):
            if isinstance(sub, Module) and id(sub) not in seen_mods:
                stack.append(sub)
        for val in getattr(cur, "__dict__", {}).values():
            if isinstance(val, Memory) and id(val) not in seen_mems:
                seen_mems.add(id(val))
                memories.append(val)
            elif isinstance(val, Module) and id(val) not in seen_mods:
                stack.append(val)
    return memories


def _assert_sync_read_memory(mem: Memory, ram_style: str) -> None:
    """Reject attaching BRAM/URAM `ram_style` to any `Memory` with combinational async reads."""
    if not getattr(mem, "ports", None):
        raise ValueError(
            f"Refusing to apply ram_style={ram_style!r} to Memory {mem.name_override!r} with no ports."
        )
    for idx, port in enumerate(mem.ports):
        if getattr(port, "async_read", False):
            raise ValueError(
                f"Refusing to apply ram_style={ram_style!r} to Memory {mem.name_override!r} "
                f"port {idx} with async_read=True (degrades to LUTRAM in synthesis); "
                "use a synchronous-read buffered FIFO (SyncFIFOBuffered / AsyncFIFOBuffered)."
            )


def _set_memory_ram_style(mem: Memory, ram_style: str) -> Memory:
    """Attach `('ram_style', ram_style)` to `mem.attr`, replacing any prior `ram_style` entry."""
    prev = getattr(mem, "attr", None)
    if prev is None:
        mem.attr = set()
    else:
        mem.attr = {
            a for a in prev
            if not (isinstance(a, tuple) and len(a) == 2 and a[0] == "ram_style")
        }
    mem.attr.add(("ram_style", ram_style))
    return mem


def apply_fifo_ram_style(fifo, ram_style: str = "block") -> list[Memory]:
    """Attach `ram_style` to the underlying `Memory` of a FIFO with strict sync-read enforcement.

    For `ram_style in ('block', 'ultra')`:
      - Rejects unbuffered `SyncFIFO` (`async_read=True`) and unbuffered `AsyncFIFO` (`ValueError`).
      - Verifies at least one backing `Memory` exists and every port has `async_read == False`.
      - Normalizes multi-clock FIFO ports to `READ_FIRST` so both Migen and LiteX Verilog emission
        place every memory read strictly inside clocked `always @(posedge ...)` blocks.
      - Adds `('ram_style', ram_style)` to each backing `Memory.attr`.
    """
    if ram_style is None:
        return []
    style = str(ram_style).strip().lower()
    if style not in _VALID_SCRATCHPAD_RAM_STYLES:
        raise ValueError(
            f"Unsupported ram_style={ram_style!r}; expected one of {_VALID_SCRATCHPAD_RAM_STYLES}."
        )
    if style == "auto":
        return []

    if style in ("block", "ultra"):
        if isinstance(fifo, stream.SyncFIFO):
            if getattr(fifo, "depth", 0) >= 2 and not isinstance(getattr(fifo, "fifo", None), migen_fifo.SyncFIFOBuffered):
                raise ValueError(
                    f"Cannot apply ram_style={style!r} to unbuffered SyncFIFO (async_read=True); "
                    "use stream.SyncFIFO(..., buffered=True)."
                )
        elif isinstance(fifo, stream.AsyncFIFO):
            if not isinstance(getattr(fifo, "fifo", None), migen_fifo.AsyncFIFOBuffered):
                raise ValueError(
                    f"Cannot apply ram_style={style!r} to unbuffered AsyncFIFO; "
                    "use stream.AsyncFIFO(..., buffered=True) / AsyncFIFOBuffered."
                )
        elif isinstance(fifo, migen_fifo.AsyncFIFO):
            raise ValueError(
                f"Cannot apply ram_style={style!r} to unbuffered AsyncFIFO; use AsyncFIFOBuffered."
            )

    memories = _collect_module_memories(fifo)
    if not memories:
        raise ValueError(
            f"No backing Migen Memory found inside {type(fifo).__name__}; cannot apply ram_style={style!r}."
        )

    for mem in memories:
        if style in ("block", "ultra"):
            _assert_sync_read_memory(mem, style)
            clocks = {getattr(port.clock, "cd", None) for port in mem.ports}
            if len(clocks) > 1:
                for port in mem.ports:
                    port.mode = READ_FIRST
        _set_memory_ram_style(mem, style)
    return memories


def make_bram_sync_fifo(
    layout,
    depth:          int,
    ram_style:      str         = "block",
    *,
    buffered:       bool | None = None,
    reset_inserter: bool        = False,
) -> stream.SyncFIFO:
    """Create a single-clock `stream.SyncFIFO` with synchronous-read BRAM guard when `ram_style='block'`."""
    style = _normalize_fifo_ram_style(ram_style)
    depth_i = int(depth)
    if style == "block":
        if buffered is False:
            raise ValueError(
                "ram_style='block' requires buffered=True (synchronous-read SyncFIFOBuffered)."
            )
        if depth_i < 2:
            raise ValueError(f"ram_style='block' SyncFIFO requires depth >= 2 (got {depth_i}).")
        eff_buffered = True
    else:
        eff_buffered = bool(buffered) if buffered is not None else False

    fifo = stream.SyncFIFO(layout, depth_i, buffered=eff_buffered)
    if reset_inserter:
        fifo = ResetInserter()(fifo)
    if style in ("block", "distributed"):
        apply_fifo_ram_style(fifo, style)
    return fifo


def make_bram_async_fifo(
    layout,
    depth:     int,
    ram_style: str         = "block",
    *,
    buffered:  bool | None = None,
) -> stream.AsyncFIFO:
    """Create a cross-clock `stream.AsyncFIFO` using `AsyncFIFOBuffered` when `ram_style='block'`."""
    style = _normalize_fifo_ram_style(ram_style)
    depth_i = int(depth)
    if style == "block":
        if buffered is False:
            raise ValueError(
                "ram_style='block' requires buffered=True (synchronous-read AsyncFIFOBuffered)."
            )
        if depth_i < 4:
            raise ValueError(f"ram_style='block' AsyncFIFO requires depth >= 4 (got {depth_i}).")
        eff_buffered = True
    else:
        eff_buffered = bool(buffered) if buffered is not None else False

    fifo = stream.AsyncFIFO(layout, depth_i, buffered=eff_buffered)
    if style in ("block", "distributed"):
        apply_fifo_ram_style(fifo, style)
    return fifo


def _get_litedram_reader_data_fifo(reader: LiteDRAMDMAReader) -> stream.SyncFIFO:
    """Locate the wide data `stream.SyncFIFO` inside `LiteDRAMDMAReader` (excluding 1-bit `res_fifo`)."""
    for _, sub in getattr(reader, "_submodules", ()):
        if isinstance(sub, stream.SyncFIFO) and hasattr(sub.sink, "data"):
            return sub
    raise RuntimeError("Could not locate data SyncFIFO inside LiteDRAMDMAReader.")


def _apply_fifo_ram_style(obj, small_ram_style: str = "auto") -> list[Memory]:
    """Backward-compatible wrapper around `apply_fifo_ram_style`."""
    return apply_fifo_ram_style(obj, small_ram_style)


# 2D Strided 48-Bit Address Generator Helper -------------------------------------------------------

class _Strided2DController(LiteXModule):
    """Shared 2D row-strided `(base, row_bytes, num_rows, row_stride)` word address generator.

    Converts 48-bit byte-addressed 2D commands on `cmd_sink` into word-addressed beats (`addr`,
    `last`) for either a DMA reader sink (`is_write=False`) or a DMA writer sink paired with
    `data_sink` (`is_write=True`). Enforces alignment, non-empty dimensions, and capacity bounds
    against either explicit `max_words` or the physical port's `1 << word_width` capacity.
    """
    def __init__(
        self,
        data_width:     int,
        addr_width:     int,
        byte_addressed: bool       = False,
        is_write:       bool       = False,
        max_words:      int | None = None,
        phys_addr_bits: int        = PHYS_ADDR_BITS,
    ):
        self.cmd_sink  = cmd_sink  = stream.Endpoint(make_dma_cmd_layout(phys_addr_bits))
        self.addr_src  = addr_src  = stream.Endpoint([("address", addr_width), ("data", data_width)])
        self.data_sink = data_sink = stream.Endpoint([("data", data_width)])
        self.idle      = Signal()
        self.err       = Signal()

        # # #

        shift          = log2_int(data_width // 8)
        word_width     = max(1, addr_width - (shift if byte_addressed else 0))
        full_word_bits = max(1, phys_addr_bits - shift)
        cap_words      = int(max_words) if (max_words is not None) else (1 << word_width)
        calc_width     = max(full_word_bits, word_width, bits_for(cap_words)) + 2

        row_word_addr = Signal(calc_width)
        row_word_next = Signal(calc_width)
        row_limit_r   = Signal(calc_width)
        row_oob_r     = Signal()
        words_per_row = Signal(32 - shift)
        stride_words  = Signal(32 - shift)
        rows_left     = Signal(16)
        col_word      = Signal(32 - shift)
        err_reg       = Signal()

        base_words = Signal(full_word_bits)
        self.comb += base_words.eq(cmd_sink.base[shift:phys_addr_bits])

        unaligned   = Signal()
        empty_cmd   = Signal()
        oob_cmd     = Signal()
        if shift > 0:
            self.comb += unaligned.eq(
                (cmd_sink.base[:shift]      != 0) |
                (cmd_sink.row_bytes[:shift] != 0) |
                ((cmd_sink.num_rows > 1) & (cmd_sink.row_stride[:shift] != 0))
            )

        req_wpr   = Signal(32 - shift)
        req_str   = Signal(32 - shift)
        end0_word = Signal(calc_width)
        cap_const = Constant(cap_words, calc_width)
        self.comb += [
            req_wpr.eq(cmd_sink.row_bytes[shift:]),
            req_str.eq(cmd_sink.row_stride[shift:]),
            end0_word.eq(base_words + req_wpr),
            # Same truncation as legacy `NextValue(row_word_addr, row_word_addr + stride_words)`.
            row_word_next.eq(row_word_addr + stride_words),
            oob_cmd.eq(
                (base_words >= cap_const) |
                (end0_word > cap_const) |
                ((cmd_sink.num_rows > 1) & (req_str > cap_const))
            ),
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
                    # Accepted commands guarantee `base_words + req_wpr <= cap_const` and
                    # `req_wpr >= 1`, so `cap_const - req_wpr` never underflows.
                    NextValue(row_limit_r,   cap_const - req_wpr),
                    NextValue(row_oob_r,     0),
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
                addr_src.valid.eq(fsm.ongoing("RUN") & ~row_oob_r & data_sink.valid),
                addr_src.data.eq(data_sink.data),
                addr_src.last.eq(is_last_col & is_last_row),
                data_sink.ready.eq(fsm.ongoing("RUN") & ~row_oob_r & addr_src.ready),
                beat_fire.eq(~row_oob_r & data_sink.valid & addr_src.ready),
            ]
        else:
            self.comb += [
                addr_src.valid.eq(fsm.ongoing("RUN") & ~row_oob_r),
                addr_src.last.eq(is_last_col & is_last_row),
                beat_fire.eq(~row_oob_r & addr_src.ready),
            ]

        fsm.act("RUN",
            If(row_oob_r,
                NextValue(err_reg, 1),
                NextState("IDLE"),
            ).Elif(beat_fire,
                If(is_last_col,
                    NextValue(col_word,      0),
                    NextValue(row_word_addr, row_word_next),
                    If(is_last_row,
                        NextState("IDLE"),
                    ).Else(
                        NextValue(rows_left, rows_left - 1),
                        NextValue(row_oob_r, row_word_next > row_limit_r),
                    ),
                ).Else(
                    NextValue(col_word, col_word + 1),
                ),
            ),
        )


# LiteDRAM NativePort Backend (With In-Flight Read Drain) ------------------------------------------

class TensorDMANative(LiteXModule):
    """High-bandwidth 2D strided TensorDMA over dedicated `LiteDRAMNativePort` read/write ports.

    Follows all high-speed LiteDRAM DMA & v4 recovery rules:
      - `fifo_depth >= 32` on `LiteDRAMDMAReader` to pipeline DRAM CAS/PHY latency.
      - `fifo_buffered=False` on `LiteDRAMDMAWriter` for 1-cycle LUTRAM write fallthrough.
      - `wr_done` waits for both 2D command completion AND `~writer.fifo.source.valid` write drain.
      - Tracks `rd_inflight_beats` (`rd_port.cmd` vs `rd_port.rdata`) and enters `DRAINING` on
        `soft_reset | abort` whenever `(rd_inflight_beats != 0) | reader.source.valid`, holding
        `reader.enable = 0` (`rd_port.rdata.ready = 1`) to absorb and discard all in-flight beats
        across `LiteDRAMNativePort` / `LiteDRAMNativePortCDC` before releasing `draining`.
    """
    def __init__(
        self,
        rd_port,
        wr_port,
        fifo_depth              = 32,
        phys_addr_bits:  int    = PHYS_ADDR_BITS,
        small_ram_style: str    = "auto",
        *,
        rdata_fifo_depth:     int | None  = None,
        wdata_fifo_depth:     int | None  = None,
        writer_fifo_depth:    int | None  = None,
        writer_fifo_buffered: bool | None = None,
        fifo_ram_style:       str | None  = None,
    ):
        if not isinstance(rd_port, LiteDRAMNativePort) or not isinstance(wr_port, LiteDRAMNativePort):
            raise TypeError("TensorDMANative requires LiteDRAMNativePort instances for rd_port and wr_port.")
        if rd_port.data_width != wr_port.data_width:
            raise ValueError(
                f"rd_port.data_width ({rd_port.data_width}) != wr_port.data_width ({wr_port.data_width})."
            )

        rdata_depth  = int(fifo_depth) if rdata_fifo_depth  is None else int(rdata_fifo_depth)
        wdata_depth  = int(fifo_depth) if wdata_fifo_depth  is None else int(wdata_fifo_depth)
        writer_depth = wdata_depth     if writer_fifo_depth is None else int(writer_fifo_depth)
        if rdata_depth < 2 or wdata_depth < 2 or writer_depth < 2:
            raise ValueError(
                f"TensorDMANative FIFO depths must be >= 2 "
                f"(got rdata={rdata_depth}, wdata={wdata_depth}, writer={writer_depth})."
            )

        self.data_width       = dw = rd_port.data_width
        self.rd_port          = rd_port
        self.wr_port          = wr_port
        self.rdata_fifo_depth = rdata_depth
        self.wdata_fifo_depth = wdata_depth
        self.writer_fifo_depth = writer_depth
        cmd_layout            = make_dma_cmd_layout(phys_addr_bits)

        # Engine-facing stream & status interface.
        self.rd_cmd            = stream.Endpoint(cmd_layout)
        self.rd_data           = stream.Endpoint([("data", dw)])
        self.wr_cmd            = stream.Endpoint(cmd_layout)
        self.wr_data           = stream.Endpoint([("data", dw)])
        self.wr_done           = Signal()
        self.dma_err           = Signal()
        self.soft_reset        = Signal()
        self.abort             = Signal()
        self.draining          = Signal()
        self.rd_inflight_beats = Signal(16)
        self.rd_idle           = Signal()
        self.port_progress     = Signal()

        # Submodules.
        rd_style = resolve_fifo_ram_style(dw, rdata_depth, fifo_ram_style, small_ram_style=small_ram_style)
        wr_style = resolve_fifo_ram_style(dw, wdata_depth, fifo_ram_style, small_ram_style=small_ram_style)
        rd_use_bram = (rd_style == "block")
        if writer_fifo_buffered is not None:
            writer_use_bram = bool(writer_fifo_buffered)
        elif fifo_ram_style is not None and _normalize_fifo_ram_style(fifo_ram_style) == "block":
            writer_use_bram = True
        elif dw >= 256 and wr_style == "block" and writer_depth >= _BRAM_AUTO_MIN_DEPTH:
            writer_use_bram = True
        else:
            # Preserve 1-cycle unbuffered write fallthrough on <=128-bit default builds.
            writer_use_bram = False

        self.rd_fifo_ram_style    = rd_style
        self.wr_fifo_ram_style    = wr_style
        self.writer_fifo_buffered = writer_use_bram

        self.reader   = LiteDRAMDMAReader(
            rd_port, fifo_depth=rdata_depth, fifo_buffered=rd_use_bram, with_csr=False,
        )
        self.writer   = LiteDRAMDMAWriter(
            wr_port, fifo_depth=writer_depth, fifo_buffered=writer_use_bram, with_csr=False,
        )
        self.rd_ctrl  = ResetInserter()(
            _Strided2DController(dw, rd_port.address_width, is_write=False, phys_addr_bits=phys_addr_bits)
        )
        self.wr_ctrl  = ResetInserter()(
            _Strided2DController(dw, wr_port.address_width, is_write=True, phys_addr_bits=phys_addr_bits)
        )
        self.wr_fifo  = make_bram_sync_fifo(
            [("data", dw)], depth=wdata_depth, ram_style=wr_style, reset_inserter=True,
        )
        if rd_use_bram:
            apply_fifo_ram_style(_get_litedram_reader_data_fifo(self.reader), "block")
        if writer_use_bram:
            apply_fifo_ram_style(self.writer.fifo, "block")

        # # #

        port_rd_cmd_fire = Signal()
        port_rd_ret_fire = Signal()
        rd_out_fire      = Signal()
        port_wr_cmd_fire = Signal()
        port_wr_dat_fire = Signal()
        rd_inflight_cnt  = Signal(16)
        rd_pend_cnt      = Signal(16)
        clr_req          = Signal()
        has_rd_pending   = Signal()
        draining_reg     = Signal()
        drain_active     = Signal()

        self.comb += [
            port_rd_cmd_fire.eq(rd_port.cmd.valid & rd_port.cmd.ready & ~rd_port.cmd.we),
            port_rd_ret_fire.eq(rd_port.rdata.valid & rd_port.rdata.ready),
            # Counts accepted read commands through the actual reader output handshake
            # (normal consumer handshake or drain discard). Mirrors the reader reservation
            # FIFO occupancy without depending on private LiteDRAMDMAReader internals or
            # buffered-FIFO `source.valid` timing during refill gap cycles.
            rd_out_fire.eq(self.reader.source.valid & self.reader.source.ready),
            port_wr_cmd_fire.eq(wr_port.cmd.valid & wr_port.cmd.ready & wr_port.cmd.we),
            port_wr_dat_fire.eq(wr_port.wdata.valid & wr_port.wdata.ready),
            self.port_progress.eq(port_rd_cmd_fire | port_rd_ret_fire | port_wr_cmd_fire | port_wr_dat_fire),

            clr_req.eq(self.soft_reset | self.abort),
            has_rd_pending.eq(
                (rd_pend_cnt != 0) | (rd_inflight_cnt != 0) | self.reader.source.valid
            ),
            drain_active.eq(clr_req | draining_reg),
            self.draining.eq(draining_reg),
            self.rd_inflight_beats.eq(rd_inflight_cnt),
            self.rd_idle.eq(self.rd_ctrl.idle & ~has_rd_pending & ~draining_reg),

            self.rd_ctrl.reset.eq(drain_active),
            self.wr_ctrl.reset.eq(clr_req),
            self.wr_fifo.reset.eq(clr_req),
            # While `drain_active == 1`, `reader.enable == 0` blocks `rd_port.cmd.valid` while
            # asserting `reader.fifo.source.ready = 1` (`rd_port.rdata.ready = 1`) to drain both
            # `LiteDRAMNativePort`/`CDC` in-flight beats and `reader.fifo`/`res_fifo`.
            self.reader.enable.eq(~drain_active),

            # Read path (`rd_cmd` & `rd_data` masked during `drain_active`).
            self.rd_ctrl.cmd_sink.valid.eq(self.rd_cmd.valid & ~drain_active),
            self.rd_ctrl.cmd_sink.first.eq(self.rd_cmd.first),
            self.rd_ctrl.cmd_sink.last.eq(self.rd_cmd.last),
            self.rd_ctrl.cmd_sink.base.eq(self.rd_cmd.base),
            self.rd_ctrl.cmd_sink.row_bytes.eq(self.rd_cmd.row_bytes),
            self.rd_ctrl.cmd_sink.num_rows.eq(self.rd_cmd.num_rows),
            self.rd_ctrl.cmd_sink.row_stride.eq(self.rd_cmd.row_stride),
            self.rd_ctrl.cmd_sink.onchip.eq(self.rd_cmd.onchip),
            self.rd_cmd.ready.eq(self.rd_ctrl.cmd_sink.ready & ~drain_active),

            self.reader.sink.valid.eq(self.rd_ctrl.addr_src.valid & ~drain_active),
            self.reader.sink.last.eq(self.rd_ctrl.addr_src.last),
            self.reader.sink.address.eq(self.rd_ctrl.addr_src.address),
            self.rd_ctrl.addr_src.ready.eq(self.reader.sink.ready & ~drain_active),

            self.rd_data.valid.eq(self.reader.source.valid & ~drain_active),
            self.rd_data.first.eq(self.reader.source.first),
            self.rd_data.last.eq(self.reader.source.last),
            self.rd_data.data.eq(self.reader.source.data),
            self.reader.source.ready.eq(Mux(drain_active, Constant(1, 1), self.rd_data.ready)),

            # Write path: `wr_cmd` + (`wr_data` -> `wr_fifo`) -> `wr_ctrl` -> `LiteDRAMDMAWriter`.
            self.wr_ctrl.cmd_sink.valid.eq(self.wr_cmd.valid & ~drain_active),
            self.wr_ctrl.cmd_sink.first.eq(self.wr_cmd.first),
            self.wr_ctrl.cmd_sink.last.eq(self.wr_cmd.last),
            self.wr_ctrl.cmd_sink.base.eq(self.wr_cmd.base),
            self.wr_ctrl.cmd_sink.row_bytes.eq(self.wr_cmd.row_bytes),
            self.wr_ctrl.cmd_sink.num_rows.eq(self.wr_cmd.num_rows),
            self.wr_ctrl.cmd_sink.row_stride.eq(self.wr_cmd.row_stride),
            self.wr_ctrl.cmd_sink.onchip.eq(self.wr_cmd.onchip),
            self.wr_cmd.ready.eq(self.wr_ctrl.cmd_sink.ready & ~drain_active),

            self.wr_fifo.sink.valid.eq(self.wr_data.valid & ~drain_active),
            self.wr_fifo.sink.first.eq(self.wr_data.first),
            self.wr_fifo.sink.last.eq(self.wr_data.last),
            self.wr_fifo.sink.data.eq(self.wr_data.data),
            self.wr_data.ready.eq(self.wr_fifo.sink.ready & ~drain_active),

            self.wr_fifo.source.connect(self.wr_ctrl.data_sink),
            self.writer.sink.valid.eq(self.wr_ctrl.addr_src.valid),
            self.writer.sink.last.eq(self.wr_ctrl.addr_src.last),
            self.writer.sink.address.eq(self.wr_ctrl.addr_src.address),
            self.writer.sink.data.eq(self.wr_ctrl.addr_src.data),
            self.wr_ctrl.addr_src.ready.eq(self.writer.sink.ready),

            # Status: wait for both command completion AND write FIFO drain (`~writer.fifo.source.valid`
            # and `writer.fifo.level == 0`, preventing early completion during buffered refill gaps).
            self.wr_done.eq(
                self.wr_ctrl.idle &
                ~self.wr_fifo.source.valid &
                (self.wr_fifo.level == 0) &
                ~self.writer.fifo.source.valid &
                (
                    (self.writer.fifo.level == 0)
                    if hasattr(self.writer.fifo, "level")
                    else Constant(1, 1)
                )
            ),
            self.dma_err.eq(self.rd_ctrl.err | self.wr_ctrl.err),
        ]

        self.sync += [
            If(port_rd_cmd_fire & ~port_rd_ret_fire,
                rd_inflight_cnt.eq(rd_inflight_cnt + 1),
            ).Elif(~port_rd_cmd_fire & port_rd_ret_fire & (rd_inflight_cnt != 0),
                rd_inflight_cnt.eq(rd_inflight_cnt - 1),
            ),
            # Not cleared by soft_reset/abort: drain consumes it via forced output handshakes.
            If(port_rd_cmd_fire & ~rd_out_fire,
                rd_pend_cnt.eq(rd_pend_cnt + 1),
            ).Elif(~port_rd_cmd_fire & rd_out_fire & (rd_pend_cnt != 0),
                rd_pend_cnt.eq(rd_pend_cnt - 1),
            ),
            If(clr_req,
                draining_reg.eq(has_rd_pending),
            ).Elif(draining_reg & ~has_rd_pending,
                draining_reg.eq(0),
            ),
        ]

    def connect_engine(self, engine):
        stmts = [
            engine.rd_cmd.connect(self.rd_cmd),
            self.rd_data.connect(engine.rd_data),
            engine.wr_cmd.connect(self.wr_cmd),
            engine.wr_data.connect(self.wr_data),
            engine.wr_done.eq(self.wr_done),
            engine.dma_err.eq(self.dma_err),
            self.soft_reset.eq(engine.soft_reset),
        ]
        if hasattr(engine, "dma_draining"):
            stmts.append(engine.dma_draining.eq(self.draining))
        if hasattr(engine, "dma_abort"):
            stmts.append(self.abort.eq(engine.dma_abort))
        return stmts


# Wishbone Backend ---------------------------------------------------------------------------------

class TensorDMAWishbone(LiteXModule):
    """2D strided TensorDMA over Wishbone (`with_byteswap=False` preserving little-endian byte lanes).

    Supports either separate `(wb_rd, wb_wr)` Wishbone master interfaces or a single shared `wb_rd`
    interface (automatically arbitrated internally).
    """
    def __init__(self, wb_rd, wb_wr=None, fifo_depth=16, phys_addr_bits: int = PHYS_ADDR_BITS):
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
        cmd_layout      = make_dma_cmd_layout(phys_addr_bits)

        # Engine-facing stream & status interface.
        self.rd_cmd            = stream.Endpoint(cmd_layout)
        self.rd_data           = stream.Endpoint([("data", dw)])
        self.wr_cmd            = stream.Endpoint(cmd_layout)
        self.wr_data           = stream.Endpoint([("data", dw)])
        self.wr_done           = Signal()
        self.dma_err           = Signal()
        self.soft_reset        = Signal()
        self.abort             = Signal()
        self.draining          = Signal()
        self.rd_inflight_beats = Signal(16)
        self.rd_idle           = Signal()
        self.port_progress     = Signal()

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
            _Strided2DController(
                dw, wb_rd_int.adr_width, byte_addressed=rd_byte_addr, is_write=False, phys_addr_bits=phys_addr_bits,
            )
        )
        self.wr_ctrl = ResetInserter()(
            _Strided2DController(
                dw, wb_wr_int.adr_width, byte_addressed=wr_byte_addr, is_write=True, phys_addr_bits=phys_addr_bits,
            )
        )
        self.wr_fifo = ResetInserter()(
            stream.SyncFIFO([("data", dw)], depth=fifo_depth, buffered=False)
        )

        # # #

        clr_req = Signal()
        self.comb += [
            clr_req.eq(self.soft_reset | self.abort),
            self.draining.eq(0),
            self.rd_inflight_beats.eq(0),
            self.rd_idle.eq(self.rd_ctrl.idle & ~self.reader.source.valid),
            self.port_progress.eq(
                (wb_rd_int.cyc & wb_rd_int.stb & wb_rd_int.ack) |
                (wb_wr_int.cyc & wb_wr_int.stb & wb_wr_int.ack)
            ),

            self.reader.reset.eq(clr_req),
            self.writer.reset.eq(clr_req),
            self.rd_ctrl.reset.eq(clr_req),
            self.wr_ctrl.reset.eq(clr_req),
            self.wr_fifo.reset.eq(clr_req),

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
        stmts = [
            engine.rd_cmd.connect(self.rd_cmd),
            self.rd_data.connect(engine.rd_data),
            engine.wr_cmd.connect(self.wr_cmd),
            engine.wr_data.connect(self.wr_data),
            engine.wr_done.eq(self.wr_done),
            engine.dma_err.eq(self.dma_err),
            self.soft_reset.eq(engine.soft_reset),
        ]
        if hasattr(engine, "dma_draining"):
            stmts.append(engine.dma_draining.eq(self.draining))
        if hasattr(engine, "dma_abort"):
            stmts.append(self.abort.eq(engine.dma_abort))
        return stmts


# AXI4 Full Master Backend (48-Bit, 4 KiB & Burst Split, BVALID Drain) ----------------------------

_TENSOR_DMA_AXI_DATA_WIDTHS = (32, 64, 128, 256)


class TensorDMAAXI(LiteXModule):
    """High-bandwidth 2D strided 48-bit TensorDMA over an AXI4-Full master interface (`m_axi`).

    Guarantees strict AXI4 protocol compliance and `DMA_CMD_LAYOUT` parity with `TensorDMANative`:
      - Supports `data_width` in `{32, 64, 128, 256}` (`beat_shift` = 2/3/4/5, `AxSIZE` =
        `beat_shift`, full `WSTRB` width = `data_width // 8`) and `phys_addr_width` (default `48`-bit).
      - Automatically splits every 2D row into `INCR` bursts satisfying BOTH the AXI4 burst limit
        (`beats <= 256`, `ax.len <= 255`) AND zero `4 KiB` (`0x1000`) physical byte boundary crossings
        (at 256-bit / 32-byte beats the 4 KiB boundary caps a burst at 128 beats, `ax.len <= 127`).
      - Tracks `b_pending` (`AW` handshakes vs `BVALID & BREADY` completions) so `wr_done` /
        `wr_drained` never asserts until all `W` beats AND all `B` responses have completed.
      - Tracks `rd_inflight_beats` (`+(ar.len + 1)` on `AR`, `-1` on `R`); on `soft_reset | abort`,
        blocks new `AR`/`AW`, cleanly finishes any committed `W` burst with `w.strb = 0` up to
        `w.last = 1`, and holds `r.ready = 1` & `b.ready = 1` in `draining` until
        `rd_inflight_beats == 0` and `b_pending == 0`.
      - Latches `dma_err` on `r.resp != 0`, `b.resp != 0`, misalignment, empty dimensions,
        physical address overflow, or `vram_bytes` capacity violation.
    """
    def __init__(
        self,
        m_axi:            AXIInterface | None = None,
        data_width:       int                 = 128,
        phys_addr_width:  int | None          = None,
        phys_addr_bits:   int                 = PHYS_ADDR_BITS,
        id_width:         int                 = 1,
        fifo_depth:       int | None          = None,
        vram_bytes:       int                 = 0,
        dma_phys_offset:  int                 = 0,
        small_ram_style:  str                 = "auto",
        *,
        rdata_fifo_depth: int | None          = None,
        wdata_fifo_depth: int | None          = None,
        cmd_fifo_depth:   int | None          = None,
        fifo_ram_style:   str | None          = None,
    ):
        addr_bits = int(phys_addr_bits if phys_addr_width is None else phys_addr_width)
        if addr_bits < 12 or addr_bits > 64:
            raise ValueError(f"TensorDMAAXI phys_addr_width ({addr_bits}) must be in [12..64].")

        if m_axi is None:
            if int(data_width) not in _TENSOR_DMA_AXI_DATA_WIDTHS:
                raise ValueError(f"TensorDMAAXI data_width ({data_width}) must be 32, 64, 128, or 256.")
            m_axi = AXIInterface(
                data_width    = int(data_width),
                address_width = addr_bits,
                addressing    = "byte",
                id_width      = int(id_width),
                version       = "axi4",
            )
        else:
            if not isinstance(m_axi, AXIInterface):
                raise TypeError("TensorDMAAXI requires an AXIInterface instance for m_axi.")
            if m_axi.version != "axi4":
                raise ValueError(f"TensorDMAAXI requires AXI4 interface (got {m_axi.version!r}).")
            if m_axi.data_width not in _TENSOR_DMA_AXI_DATA_WIDTHS:
                raise ValueError(
                    f"TensorDMAAXI m_axi.data_width ({m_axi.data_width}) must be 32, 64, 128, or 256."
                )
            if phys_addr_width is None:
                addr_bits = int(m_axi.address_width)
            elif m_axi.address_width < addr_bits:
                raise ValueError(
                    f"m_axi.address_width ({m_axi.address_width}) < phys_addr_width ({addr_bits})."
                )

        if int(vram_bytes) < 0:
            raise ValueError(f"TensorDMAAXI vram_bytes ({vram_bytes}) must be >= 0.")
        if int(dma_phys_offset) < 0 or int(dma_phys_offset) > 0xFFFFFFFF_FFFFFFFF:
            raise ValueError(f"TensorDMAAXI dma_phys_offset ({dma_phys_offset}) must be in [0..2^64-1].")

        if fifo_depth is not None:
            if int(fifo_depth) < 2:
                raise ValueError(f"TensorDMAAXI fifo_depth ({fifo_depth}) must be >= 2.")
            base_data_depth = int(fifo_depth)
            base_cmd_depth  = max(16, int(fifo_depth))
        else:
            base_data_depth = 64
            base_cmd_depth  = 32

        rdata_depth = base_data_depth if rdata_fifo_depth is None else int(rdata_fifo_depth)
        wdata_depth = base_data_depth if wdata_fifo_depth is None else int(wdata_fifo_depth)
        cmd_depth   = base_cmd_depth  if cmd_fifo_depth   is None else int(cmd_fifo_depth)
        if rdata_depth < 2 or wdata_depth < 2 or cmd_depth < 2:
            raise ValueError(
                f"TensorDMAAXI FIFO depths must be >= 2 "
                f"(got rdata={rdata_depth}, wdata={wdata_depth}, cmd={cmd_depth})."
            )

        self.m_axi            = m_axi
        self.data_width       = dw = int(m_axi.data_width)
        self.phys_addr_width  = addr_bits
        self.phys_addr_bits   = addr_bits
        self.vram_bytes       = int(vram_bytes)
        self.dma_phys_offset  = int(dma_phys_offset)
        self.rdata_fifo_depth = rdata_depth
        self.wdata_fifo_depth = wdata_depth
        self.cmd_fifo_depth   = cmd_depth
        cmd_layout            = make_dma_cmd_layout(addr_bits)

        # Engine-facing stream & status interface.
        self.rd_cmd             = stream.Endpoint(cmd_layout)
        self.rd_data            = stream.Endpoint([("data", dw)])
        self.wr_cmd             = stream.Endpoint(cmd_layout)
        self.wr_data            = stream.Endpoint([("data", dw)])
        self.wr_done            = Signal()
        self.wr_drained         = Signal()
        self.busy               = Signal()
        self.dma_err            = Signal()
        self.dma_timeout_err    = Signal()
        self.timeout_limit      = Signal(32, reset=LITENPU_DMA_TIMEOUT_DEFAULT)
        self.dma_timeout_cycles = self.timeout_limit
        self.soft_reset         = Signal()
        self.abort              = Signal()
        self.draining           = Signal()
        self.rd_inflight_beats  = Signal(16)
        self.b_pending          = Signal(16)
        self.rd_idle            = Signal()
        self.port_progress      = Signal()

        rd_style = resolve_fifo_ram_style(dw, rdata_depth, fifo_ram_style, small_ram_style=small_ram_style)
        wr_style = resolve_fifo_ram_style(dw, wdata_depth, fifo_ram_style, small_ram_style=small_ram_style)
        self.rd_fifo_ram_style = rd_style
        self.wr_fifo_ram_style = wr_style

        meta_depth   = cmd_depth
        self.rd_fifo = make_bram_sync_fifo(
            [("data", dw)], depth=rdata_depth, ram_style=rd_style, reset_inserter=True,
        )
        self.wr_fifo = make_bram_sync_fifo(
            [("data", dw)], depth=wdata_depth, ram_style=wr_style, reset_inserter=True,
        )
        # 2-bit burst boundary metadata FIFO (keeps tiny LUTRAM footprint; never tagged BRAM).
        self.rd_meta_fifo = ResetInserter()(
            stream.SyncFIFO([("is_cmd_first", 1), ("is_cmd_last", 1)], depth=meta_depth, buffered=False)
        )

        # # #

        bytes_per_beat = dw // 8
        beat_shift     = log2_int(bytes_per_beat)
        full_strb_val  = (1 << bytes_per_beat) - 1
        beats_4k_max   = 1 << (12 - beat_shift)
        phys_limit     = 1 << addr_bits
        if self.vram_bytes > 0:
            min_byte_bound = min(phys_limit, self.dma_phys_offset)
            max_byte_bound = min(phys_limit, self.dma_phys_offset + self.vram_bytes)
        else:
            min_byte_bound = 0
            max_byte_bound = phys_limit
        calc_bits = max(addr_bits, bits_for(max_byte_bound)) + 3

        min_bound_c = Constant(min_byte_bound, calc_bits)
        max_bound_c = Constant(max_byte_bound, calc_bits)

        clr_req         = Signal()
        draining_reg    = Signal()
        drain_active    = Signal()
        has_axi_drain   = Signal()
        rd_inflight_cnt = Signal(16)
        b_pending_cnt   = Signal(16)

        rd_addr_err     = Signal()
        wr_addr_err     = Signal()
        r_resp_err      = Signal()
        b_resp_err      = Signal()
        timeout_err_reg = Signal()

        ar_fire = Signal()
        r_fire  = Signal()
        aw_fire = Signal()
        w_fire  = Signal()
        b_fire  = Signal()

        self.comb += [
            clr_req.eq(self.soft_reset | self.abort),
            drain_active.eq(clr_req | draining_reg),
            self.draining.eq(draining_reg),
            self.rd_inflight_beats.eq(rd_inflight_cnt),
            self.b_pending.eq(b_pending_cnt),

            ar_fire.eq(m_axi.ar.valid & m_axi.ar.ready),
            r_fire.eq(m_axi.r.valid   & m_axi.r.ready),
            aw_fire.eq(m_axi.aw.valid & m_axi.aw.ready),
            w_fire.eq(m_axi.w.valid   & m_axi.w.ready),
            b_fire.eq(m_axi.b.valid   & m_axi.b.ready),
            self.port_progress.eq(ar_fire | r_fire | aw_fire | w_fire | b_fire),

            self.rd_fifo.reset.eq(drain_active),
            self.wr_fifo.reset.eq(drain_active),
            self.rd_meta_fifo.reset.eq(drain_active),

            # Constant AXI4 master channel tie-offs (`INCR = 0b01`, full beat size).
            m_axi.ar.burst.eq(0b01),
            m_axi.ar.size.eq(beat_shift),
            m_axi.ar.lock.eq(0),
            m_axi.ar.prot.eq(0),
            m_axi.ar.cache.eq(0),
            m_axi.ar.qos.eq(0),
            m_axi.ar.region.eq(0),
            m_axi.ar.id.eq(0),

            m_axi.aw.burst.eq(0b01),
            m_axi.aw.size.eq(beat_shift),
            m_axi.aw.lock.eq(0),
            m_axi.aw.prot.eq(0),
            m_axi.aw.cache.eq(0),
            m_axi.aw.qos.eq(0),
            m_axi.aw.region.eq(0),
            m_axi.aw.id.eq(0),

            m_axi.b.ready.eq(1),
        ]

        # Read Path (2D Strided -> <=256-Beat & 4 KiB-Safe `AR` -> `R` -> `rd_fifo` -> `rd_data`) --
        rd_row_addr       = Signal(calc_bits)
        rd_row_next       = Signal(calc_bits)
        rd_row_limit_r    = Signal(calc_bits)
        rd_row_oob_r      = Signal()
        rd_cur_addr       = Signal(calc_bits)
        rd_row_bytes      = Signal(32)
        rd_stride         = Signal(32)
        rd_rows_left      = Signal(16)
        rd_rem_row_beats  = Signal(32 - beat_shift)
        rd_is_first_burst = Signal()

        ar_addr_reg        = Signal(m_axi.address_width)
        ar_len_reg         = Signal(8)
        ar_burst_beats_reg = Signal(9)
        ar_is_first_reg    = Signal()
        ar_is_last_row_reg = Signal()
        ar_is_last_cmd_reg = Signal()

        rd_unaligned   = Signal()
        rd_empty_cmd   = Signal()
        rd_end0_byte   = Signal(calc_bits)
        rd_oob_cmd     = Signal()

        rd_beats_to_4k = Signal(12)
        rd_burst_cap   = Signal(9)
        rd_burst_beats = Signal(9)
        rd_last_in_row = Signal()
        rd_last_in_cmd = Signal()
        rd_can_prep_ar = Signal()

        self.comb += [
            rd_unaligned.eq(
                (self.rd_cmd.base[:beat_shift]      != 0) |
                (self.rd_cmd.row_bytes[:beat_shift] != 0) |
                ((self.rd_cmd.num_rows > 1) & (self.rd_cmd.row_stride[:beat_shift] != 0))
            ),
            rd_empty_cmd.eq((self.rd_cmd.row_bytes == 0) | (self.rd_cmd.num_rows == 0)),
            rd_end0_byte.eq(self.rd_cmd.base + self.rd_cmd.row_bytes),
            rd_oob_cmd.eq(
                (self.rd_cmd.base < min_bound_c) |
                (self.rd_cmd.base >= max_bound_c) |
                (rd_end0_byte > max_bound_c) |
                ((self.rd_cmd.num_rows > 1) & (self.rd_cmd.row_stride > max_bound_c))
            ),
            rd_row_next.eq(rd_row_addr + rd_stride),

            rd_beats_to_4k.eq(Constant(beats_4k_max, 12) - rd_cur_addr[beat_shift:12]),
            rd_burst_cap.eq(Mux(rd_beats_to_4k > 256, Constant(256, 9), rd_beats_to_4k[:9])),
            rd_burst_beats.eq(Mux(rd_rem_row_beats > rd_burst_cap, rd_burst_cap, rd_rem_row_beats[:9])),
            rd_last_in_row.eq(rd_rem_row_beats == rd_burst_beats),
            rd_last_in_cmd.eq(rd_last_in_row & (rd_rows_left == 1)),
            rd_can_prep_ar.eq(
                (self.rd_meta_fifo.level < (meta_depth - 1)) &
                (rd_inflight_cnt <= (0xFFFF - 256))
            ),

            m_axi.ar.addr.eq(ar_addr_reg),
            m_axi.ar.len.eq(ar_len_reg),
        ]

        self.rd_fsm = rd_fsm = FSM(reset_state="IDLE")
        rd_fsm.act("IDLE",
            self.rd_cmd.ready.eq(~drain_active),
            If(self.rd_cmd.valid & ~drain_active,
                If(rd_unaligned | rd_empty_cmd | rd_oob_cmd,
                    NextValue(rd_addr_err, 1),
                ).Else(
                    NextValue(rd_row_addr,       self.rd_cmd.base),
                    NextValue(rd_row_limit_r,    max_bound_c - self.rd_cmd.row_bytes),
                    NextValue(rd_row_oob_r,      0),
                    NextValue(rd_cur_addr,       self.rd_cmd.base),
                    NextValue(rd_row_bytes,      self.rd_cmd.row_bytes),
                    NextValue(rd_stride,         self.rd_cmd.row_stride),
                    NextValue(rd_rows_left,      self.rd_cmd.num_rows),
                    NextValue(rd_rem_row_beats,  self.rd_cmd.row_bytes[beat_shift:]),
                    NextValue(rd_is_first_burst, 1),
                    NextState("PREP_BURST"),
                ),
            ),
        )
        rd_fsm.act("PREP_BURST",
            If(drain_active,
                NextState("IDLE"),
            ).Elif(rd_row_oob_r,
                NextValue(rd_addr_err, 1),
                NextState("IDLE"),
            ).Elif(rd_can_prep_ar,
                NextValue(ar_addr_reg,        rd_cur_addr[:addr_bits]),
                NextValue(ar_len_reg,         (rd_burst_beats - 1)[:8]),
                NextValue(ar_burst_beats_reg, rd_burst_beats),
                NextValue(ar_is_first_reg,    rd_is_first_burst),
                NextValue(ar_is_last_row_reg, rd_last_in_row),
                NextValue(ar_is_last_cmd_reg, rd_last_in_cmd),
                NextState("ISSUE_AR"),
            ),
        )
        rd_fsm.act("ISSUE_AR",
            m_axi.ar.valid.eq(1),
            If(m_axi.ar.ready,
                If(drain_active | ar_is_last_cmd_reg,
                    NextState("IDLE"),
                ).Elif(ar_is_last_row_reg,
                    NextValue(rd_rows_left,      rd_rows_left - 1),
                    NextValue(rd_row_addr,       rd_row_next),
                    NextValue(rd_cur_addr,       rd_row_next),
                    NextValue(rd_row_oob_r,      (rd_row_next < min_bound_c) | (rd_row_next > rd_row_limit_r)),
                    NextValue(rd_rem_row_beats,  rd_row_bytes[beat_shift:]),
                    NextValue(rd_is_first_burst, 0),
                    NextState("PREP_BURST"),
                ).Else(
                    NextValue(rd_cur_addr,       rd_cur_addr + (ar_burst_beats_reg << beat_shift)),
                    NextValue(rd_rem_row_beats,  rd_rem_row_beats - ar_burst_beats_reg),
                    NextValue(rd_is_first_burst, 0),
                    NextState("PREP_BURST"),
                ),
            ),
        )

        r_first_beat = Signal(reset=1)
        r_can_accept = Signal()
        self.comb += [
            self.rd_meta_fifo.sink.valid.eq(ar_fire & ~drain_active),
            self.rd_meta_fifo.sink.is_cmd_first.eq(ar_is_first_reg),
            self.rd_meta_fifo.sink.is_cmd_last.eq(ar_is_last_cmd_reg),

            r_can_accept.eq(self.rd_fifo.sink.ready & self.rd_meta_fifo.source.valid),
            m_axi.r.ready.eq(Mux(drain_active, Constant(1, 1), r_can_accept)),

            self.rd_fifo.sink.valid.eq(~drain_active & m_axi.r.valid & self.rd_meta_fifo.source.valid),
            self.rd_fifo.sink.first.eq(r_first_beat & self.rd_meta_fifo.source.is_cmd_first),
            self.rd_fifo.sink.last.eq(m_axi.r.last & self.rd_meta_fifo.source.is_cmd_last),
            self.rd_fifo.sink.data.eq(m_axi.r.data),
            self.rd_meta_fifo.source.ready.eq(~drain_active & r_fire & m_axi.r.last),

            self.rd_data.valid.eq(self.rd_fifo.source.valid & ~drain_active),
            self.rd_data.first.eq(self.rd_fifo.source.first),
            self.rd_data.last.eq(self.rd_fifo.source.last),
            self.rd_data.data.eq(self.rd_fifo.source.data),
            self.rd_fifo.source.ready.eq(Mux(drain_active, Constant(1, 1), self.rd_data.ready)),
        ]

        # Write Path (2D Strided -> <=256-Beat & 4 KiB-Safe `AW`/`W` -> Strict `BVALID` Drain) ----
        wr_row_addr      = Signal(calc_bits)
        wr_row_next      = Signal(calc_bits)
        wr_row_limit_r   = Signal(calc_bits)
        wr_row_oob_r     = Signal()
        wr_cur_addr      = Signal(calc_bits)
        wr_row_bytes     = Signal(32)
        wr_stride        = Signal(32)
        wr_rows_left     = Signal(16)
        wr_rem_row_beats = Signal(32 - beat_shift)

        aw_addr_reg        = Signal(m_axi.address_width)
        aw_len_reg         = Signal(8)
        aw_burst_beats_reg = Signal(9)
        aw_is_last_row_reg = Signal()
        aw_is_last_cmd_reg = Signal()

        w_to_load   = Signal(9)
        w_buf_valid = Signal()
        w_buf_data  = Signal(dw, reset_less=True)
        w_buf_strb  = Signal(bytes_per_beat, reset_less=True)
        w_buf_last  = Signal(reset_less=True)
        can_load_w  = Signal()

        wr_unaligned   = Signal()
        wr_empty_cmd   = Signal()
        wr_end0_byte   = Signal(calc_bits)
        wr_oob_cmd     = Signal()

        wr_beats_to_4k = Signal(12)
        wr_burst_cap   = Signal(9)
        wr_burst_beats = Signal(9)
        wr_last_in_row = Signal()
        wr_last_in_cmd = Signal()

        self.comb += [
            self.wr_fifo.sink.valid.eq(self.wr_data.valid & ~drain_active),
            self.wr_fifo.sink.first.eq(self.wr_data.first),
            self.wr_fifo.sink.last.eq(self.wr_data.last),
            self.wr_fifo.sink.data.eq(self.wr_data.data),
            self.wr_data.ready.eq(self.wr_fifo.sink.ready & ~drain_active),

            wr_unaligned.eq(
                (self.wr_cmd.base[:beat_shift]      != 0) |
                (self.wr_cmd.row_bytes[:beat_shift] != 0) |
                ((self.wr_cmd.num_rows > 1) & (self.wr_cmd.row_stride[:beat_shift] != 0))
            ),
            wr_empty_cmd.eq((self.wr_cmd.row_bytes == 0) | (self.wr_cmd.num_rows == 0)),
            wr_end0_byte.eq(self.wr_cmd.base + self.wr_cmd.row_bytes),
            wr_oob_cmd.eq(
                (self.wr_cmd.base < min_bound_c) |
                (self.wr_cmd.base >= max_bound_c) |
                (wr_end0_byte > max_bound_c) |
                ((self.wr_cmd.num_rows > 1) & (self.wr_cmd.row_stride > max_bound_c))
            ),
            wr_row_next.eq(wr_row_addr + wr_stride),

            wr_beats_to_4k.eq(Constant(beats_4k_max, 12) - wr_cur_addr[beat_shift:12]),
            wr_burst_cap.eq(Mux(wr_beats_to_4k > 256, Constant(256, 9), wr_beats_to_4k[:9])),
            wr_burst_beats.eq(Mux(wr_rem_row_beats > wr_burst_cap, wr_burst_cap, wr_rem_row_beats[:9])),
            wr_last_in_row.eq(wr_rem_row_beats == wr_burst_beats),
            wr_last_in_cmd.eq(wr_last_in_row & (wr_rows_left == 1)),

            m_axi.aw.addr.eq(aw_addr_reg),
            m_axi.aw.len.eq(aw_len_reg),

            can_load_w.eq(~w_buf_valid | m_axi.w.ready),
            m_axi.w.valid.eq(w_buf_valid),
            m_axi.w.data.eq(w_buf_data),
            m_axi.w.strb.eq(w_buf_strb),
            m_axi.w.last.eq(w_buf_last),
        ]

        self.wr_fsm = wr_fsm = FSM(reset_state="IDLE")
        wr_fsm.act("IDLE",
            self.wr_cmd.ready.eq(~drain_active),
            If(self.wr_cmd.valid & ~drain_active,
                If(wr_unaligned | wr_empty_cmd | wr_oob_cmd,
                    NextValue(wr_addr_err, 1),
                ).Else(
                    NextValue(wr_row_addr,      self.wr_cmd.base),
                    NextValue(wr_row_limit_r,   max_bound_c - self.wr_cmd.row_bytes),
                    NextValue(wr_row_oob_r,     0),
                    NextValue(wr_cur_addr,      self.wr_cmd.base),
                    NextValue(wr_row_bytes,     self.wr_cmd.row_bytes),
                    NextValue(wr_stride,        self.wr_cmd.row_stride),
                    NextValue(wr_rows_left,     self.wr_cmd.num_rows),
                    NextValue(wr_rem_row_beats, self.wr_cmd.row_bytes[beat_shift:]),
                    NextState("PREP_BURST"),
                ),
            ),
        )
        wr_fsm.act("PREP_BURST",
            If(drain_active,
                NextState("IDLE"),
            ).Elif(wr_row_oob_r,
                NextValue(wr_addr_err, 1),
                NextState("IDLE"),
            ).Elif(b_pending_cnt < 0xFFF0,
                NextValue(aw_addr_reg,        wr_cur_addr[:addr_bits]),
                NextValue(aw_len_reg,         (wr_burst_beats - 1)[:8]),
                NextValue(aw_burst_beats_reg, wr_burst_beats),
                NextValue(aw_is_last_row_reg, wr_last_in_row),
                NextValue(aw_is_last_cmd_reg, wr_last_in_cmd),
                NextValue(w_to_load,          wr_burst_beats),
                NextState("ISSUE_AW"),
            ),
        )
        wr_fsm.act("ISSUE_AW",
            m_axi.aw.valid.eq(1),
            If(m_axi.aw.ready,
                NextState("SEND_W"),
            ),
        )
        wr_fsm.act("SEND_W",
            self.wr_fifo.source.ready.eq(~drain_active & (w_to_load != 0) & can_load_w),
            If(w_to_load != 0,
                If(drain_active,
                    If(can_load_w,
                        NextValue(w_buf_valid, 1),
                        NextValue(w_buf_data,  0),
                        NextValue(w_buf_strb,  0),
                        NextValue(w_buf_last,  w_to_load == 1),
                        NextValue(w_to_load,   w_to_load - 1),
                    ),
                ).Else(
                    If(can_load_w & self.wr_fifo.source.valid,
                        NextValue(w_buf_valid, 1),
                        NextValue(w_buf_data,  self.wr_fifo.source.data),
                        NextValue(w_buf_strb,  full_strb_val),
                        NextValue(w_buf_last,  w_to_load == 1),
                        NextValue(w_to_load,   w_to_load - 1),
                    ).Elif(w_fire,
                        NextValue(w_buf_valid, 0),
                    ),
                ),
            ).Else(
                If(w_fire,
                    NextValue(w_buf_valid, 0),
                    If(drain_active | aw_is_last_cmd_reg,
                        NextState("IDLE"),
                    ).Elif(aw_is_last_row_reg,
                        NextValue(wr_rows_left,     wr_rows_left - 1),
                        NextValue(wr_row_addr,      wr_row_next),
                        NextValue(wr_cur_addr,      wr_row_next),
                        NextValue(wr_row_oob_r,     (wr_row_next < min_bound_c) | (wr_row_next > wr_row_limit_r)),
                        NextValue(wr_rem_row_beats, wr_row_bytes[beat_shift:]),
                        NextState("PREP_BURST"),
                    ).Else(
                        NextValue(wr_cur_addr,      wr_cur_addr + (aw_burst_beats_reg << beat_shift)),
                        NextValue(wr_rem_row_beats, wr_rem_row_beats - aw_burst_beats_reg),
                        NextState("PREP_BURST"),
                    ),
                ),
            ),
        )

        # In-Flight Beat Counters, Write-Drain Barrier, Error Latches & Watchdog -------------------
        ar_beats_add = Signal(16)
        r_beats_sub  = Signal(16)
        wd_cnt       = Signal(32)
        wd_enabled   = Signal()
        axi_pending  = Signal()
        axi_progress = Signal()

        self.comb += [
            ar_beats_add.eq(Mux(ar_fire, m_axi.ar.len + Constant(1, 9), Constant(0, 16))),
            r_beats_sub.eq(Mux(r_fire & ((rd_inflight_cnt != 0) | ar_fire), Constant(1, 16), Constant(0, 16))),

            has_axi_drain.eq(
                rd_fsm.ongoing("ISSUE_AR") |
                wr_fsm.ongoing("ISSUE_AW") |
                wr_fsm.ongoing("SEND_W")   |
                w_buf_valid                |
                (rd_inflight_cnt != 0)     |
                (b_pending_cnt   != 0)     |
                (self.rd_fifo.level != 0)  |
                (self.wr_fifo.level != 0)
            ),
            self.rd_idle.eq(
                rd_fsm.ongoing("IDLE")     &
                (rd_inflight_cnt == 0)     &
                (self.rd_fifo.level == 0)  &
                ~self.rd_fifo.source.valid &
                ~draining_reg
            ),
            self.wr_done.eq(
                wr_fsm.ongoing("IDLE")     &
                ~w_buf_valid               &
                ~self.wr_fifo.source.valid &
                (self.wr_fifo.level == 0)  &
                (b_pending_cnt == 0)       &
                ~draining_reg
            ),
            self.wr_drained.eq(self.wr_done),
            self.busy.eq(~self.rd_idle | ~self.wr_done | draining_reg),

            self.dma_timeout_err.eq(timeout_err_reg),
            self.dma_err.eq(rd_addr_err | wr_addr_err | r_resp_err | b_resp_err | timeout_err_reg),

            wd_enabled.eq(self.timeout_limit != 0),
            axi_pending.eq(
                self.rd_cmd.valid | self.wr_cmd.valid | self.wr_data.valid | self.busy
            ),
            axi_progress.eq(
                (self.rd_cmd.valid  & self.rd_cmd.ready)  |
                (self.rd_data.valid & self.rd_data.ready) |
                (self.wr_cmd.valid  & self.wr_cmd.ready)  |
                (self.wr_data.valid & self.wr_data.ready) |
                self.port_progress
            ),
        ]

        self.sync += [
            rd_inflight_cnt.eq(rd_inflight_cnt + ar_beats_add - r_beats_sub),

            If(aw_fire & ~b_fire,
                b_pending_cnt.eq(b_pending_cnt + 1),
            ).Elif(~aw_fire & b_fire & (b_pending_cnt != 0),
                b_pending_cnt.eq(b_pending_cnt - 1),
            ),

            If(drain_active,
                r_first_beat.eq(1),
            ).Elif(r_fire,
                r_first_beat.eq(m_axi.r.last),
            ),

            If(clr_req,
                draining_reg.eq(has_axi_drain),
                rd_addr_err.eq(0),
                wr_addr_err.eq(0),
                r_resp_err.eq(0),
                b_resp_err.eq(0),
            ).Else(
                If(draining_reg & ~has_axi_drain,
                    draining_reg.eq(0),
                ),
                If(r_fire & ~draining_reg & (m_axi.r.resp != 0),
                    r_resp_err.eq(1),
                ),
                If(b_fire & ~draining_reg & (m_axi.b.resp != 0),
                    b_resp_err.eq(1),
                ),
            ),

            If(self.soft_reset,
                wd_cnt.eq(0),
                timeout_err_reg.eq(0),
            ).Elif(~timeout_err_reg,
                If(~wd_enabled | ~axi_pending | axi_progress,
                    wd_cnt.eq(0),
                ).Elif((wd_cnt + 1) >= self.timeout_limit,
                    timeout_err_reg.eq(1),
                    wd_cnt.eq(0),
                ).Else(
                    wd_cnt.eq(wd_cnt + 1),
                ),
            ),
        ]

    def connect_engine(self, engine):
        stmts = [
            engine.rd_cmd.connect(self.rd_cmd),
            self.rd_data.connect(engine.rd_data),
            engine.wr_cmd.connect(self.wr_cmd),
            engine.wr_data.connect(self.wr_data),
            engine.wr_done.eq(self.wr_done),
            engine.dma_err.eq(self.dma_err),
            self.soft_reset.eq(engine.soft_reset),
        ]
        if hasattr(engine, "dma_timeout_err"):
            stmts.append(engine.dma_timeout_err.eq(self.dma_timeout_err))
        if hasattr(engine, "dma_draining"):
            stmts.append(engine.dma_draining.eq(self.draining))
        if hasattr(engine, "dma_timeout_limit"):
            stmts.append(self.timeout_limit.eq(engine.dma_timeout_limit))
        if hasattr(engine, "dma_abort"):
            stmts.append(self.abort.eq(engine.dma_abort))
        return stmts


# Vendor-Agnostic On-Chip Synchronous Block RAM Scratchpad -----------------------------------------

class OnChipArenaScratchpad(LiteXModule):
    """1-beat/cycle vendor-agnostic synchronous Block RAM (`Memory(..., async_read=False)`) DMA target.

    Uses strictly 2 ports (1 write port + 1 synchronous read port feeding a small skid/output FIFO
    so BRAM `DO` outputs register directly without combinational muxing) and enforces alignment and
    `[0 .. size_bytes)` capacity bounds via `dma_err`.
    """
    def __init__(
        self,
        data_width:      int,
        size_bytes:      int,
        fifo_depth:      int        = 8,
        phys_addr_bits:  int        = PHYS_ADDR_BITS,
        small_ram_style: str        = "auto",
        *,
        fifo_ram_style:  str | None = None,
        ram_style:       str | None = None,
    ):
        dma_bytes = data_width // 8
        if size_bytes <= 0 or (size_bytes % dma_bytes) != 0:
            raise ValueError(
                f"OnChipArenaScratchpad size_bytes ({size_bytes}) must be a positive multiple of {dma_bytes}."
            )
        if fifo_depth < 4:
            raise ValueError(f"OnChipArenaScratchpad fifo_depth ({fifo_depth}) must be >= 4.")

        num_words     = size_bytes // dma_bytes
        addr_bits     = max(1, bits_for(max(1, num_words - 1)))
        fifo_style    = resolve_fifo_ram_style(
            data_width, fifo_depth, fifo_ram_style, small_ram_style=small_ram_style,
        )
        mem_ram_style = _normalize_scratchpad_ram_style(ram_style)

        self.data_width     = dw = data_width
        self.size_bytes     = size_bytes
        self.num_words      = num_words
        self.fifo_depth     = int(fifo_depth)
        self.fifo_ram_style = fifo_style
        self.ram_style      = mem_ram_style
        cmd_layout          = make_dma_cmd_layout(phys_addr_bits)

        self.rd_cmd     = stream.Endpoint(cmd_layout)
        self.rd_data    = stream.Endpoint([("data", dw)])
        self.wr_cmd     = stream.Endpoint(cmd_layout)
        self.wr_data    = stream.Endpoint([("data", dw)])
        self.wr_done    = Signal()
        self.dma_err    = Signal()
        self.soft_reset = Signal()

        self.rd_ctrl = ResetInserter()(
            _Strided2DController(
                dw, addr_bits, is_write=False, max_words=num_words, phys_addr_bits=phys_addr_bits,
            )
        )
        self.wr_ctrl = ResetInserter()(
            _Strided2DController(
                dw, addr_bits, is_write=True, max_words=num_words, phys_addr_bits=phys_addr_bits,
            )
        )
        # `rd_fifo` is buffered unconditionally: `level` includes the output register and
        # `rd_in_flight = rd_fifo.level + rd_pipe_valid` reserves credit for both the BRAM
        # read pipeline and buffered output. `wr_done` checks both `wr_fifo.level == 0` and
        # `~wr_fifo.source.valid`, preventing early completion in buffered refill-gap cycles.
        self.rd_fifo = make_bram_sync_fifo(
            [("data", dw)],
            depth          = fifo_depth,
            ram_style      = fifo_style,
            buffered       = True,
            reset_inserter = True,
        )
        self.wr_fifo = make_bram_sync_fifo(
            [("data", dw)],
            depth          = fifo_depth,
            ram_style      = fifo_style,
            reset_inserter = True,
        )

        # # #

        mem = Memory(dw, num_words, name="onchip_scratchpad_mem")
        self.mem = mem
        wr_port = mem.get_port(write_capable=True, mode=READ_FIRST)
        rd_port = mem.get_port(async_read=False, mode=READ_FIRST)
        if mem_ram_style is not None:
            if mem_ram_style in ("block", "ultra"):
                _assert_sync_read_memory(mem, mem_ram_style)
            _set_memory_ram_style(mem, mem_ram_style)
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

            self.wr_done.eq(self.wr_ctrl.idle & ~self.wr_fifo.source.valid & (self.wr_fifo.level == 0)),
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


# Registered 2-Slot 48-Bit DMA Command Skid Buffer -------------------------------------------------

class _CmdSkidBuffer(LiteXModule):
    """2-register full skid buffer breaking both forward payload/valid and backward ready paths."""
    def __init__(self, phys_addr_bits: int = PHYS_ADDR_BITS):
        cmd_layout  = make_dma_cmd_layout(phys_addr_bits)
        self.clear  = Signal()
        self.sink   = sink   = stream.Endpoint(cmd_layout)
        self.source = source = stream.Endpoint(cmd_layout)

        # # #

        b0_valid  = Signal()
        b0_first  = Signal(reset_less=True)
        b0_last   = Signal(reset_less=True)
        b0_base   = Signal(phys_addr_bits, reset_less=True)
        b0_rbyte  = Signal(32, reset_less=True)
        b0_nrows  = Signal(16, reset_less=True)
        b0_rstr   = Signal(32, reset_less=True)
        b0_onchip = Signal(reset_less=True)

        b1_valid  = Signal()
        b1_first  = Signal(reset_less=True)
        b1_last   = Signal(reset_less=True)
        b1_base   = Signal(phys_addr_bits, reset_less=True)
        b1_rbyte  = Signal(32, reset_less=True)
        b1_nrows  = Signal(16, reset_less=True)
        b1_rstr   = Signal(32, reset_less=True)
        b1_onchip = Signal(reset_less=True)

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
            source.onchip.eq(b0_onchip),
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
                    b0_onchip.eq(sink.onchip),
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
                    b0_onchip.eq(sink.onchip),
                ).Elif(push & ~pop,
                    b1_valid.eq(1),
                    b1_first.eq(sink.first),
                    b1_last.eq(sink.last),
                    b1_base.eq(sink.base),
                    b1_rbyte.eq(sink.row_bytes),
                    b1_nrows.eq(sink.num_rows),
                    b1_rstr.eq(sink.row_stride),
                    b1_onchip.eq(sink.onchip),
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
                    b0_onchip.eq(b1_onchip),
                    b1_valid.eq(0),
                ),
            ),
        ]


# Unified 48-Bit TensorDMA Facade (SpaceID=7 Routing, Read Drain & Watchdog) -----------------------

class TensorDMA(LiteXModule):
    """Unified `TensorDMA` selecting `AXI4`, `LiteDRAMNativePort`, or `Wishbone` (+ On-Chip Scratchpad)."""
    def __init__(
        self,
        rd_port                 = None,
        wr_port                 = None,
        wb_rd                   = None,
        wb_wr                   = None,
        fifo_depth              = None,
        onchip_arena_bytes: int = 0,
        phys_addr_bits:     int = PHYS_ADDR_BITS,
        small_ram_style:    str = "auto",
        *,
        mode:                  str | None = None,
        m_axi                             = None,
        data_width:            int        = 128,
        phys_addr_width:       int | None = None,
        axi_id_width:          int        = 1,
        vram_bytes:            int        = 0,
        dma_phys_offset:       int        = 0,
        rdata_fifo_depth:      int | None = None,
        wdata_fifo_depth:      int | None = None,
        cmd_fifo_depth:        int | None = None,
        fifo_ram_style:        str | None = None,
        scratchpad_fifo_depth: int        = 8,
        scratchpad_ram_style:  str | None = None,
    ):
        if phys_addr_width is not None:
            phys_addr_bits = int(phys_addr_width)
        norm_mode = None if mode is None else str(mode).strip().lower()
        if norm_mode not in (None, "auto", "axi", "native", "wishbone"):
            raise ValueError(
                f"Unsupported TensorDMA mode={mode!r}; expected None, 'auto', 'axi', 'native', or 'wishbone'."
            )

        if norm_mode == "axi" or m_axi is not None:
            if rd_port is not None or wr_port is not None or wb_rd is not None or wb_wr is not None:
                raise ValueError("Specify either AXI (`mode='axi'`/`m_axi`), `(rd_port, wr_port)`, OR `(wb_rd, wb_wr)`.")
            self.backend = backend = TensorDMAAXI(
                m_axi            = m_axi,
                data_width       = data_width,
                phys_addr_width  = phys_addr_bits,
                id_width         = axi_id_width,
                fifo_depth       = fifo_depth,
                vram_bytes       = vram_bytes,
                dma_phys_offset  = dma_phys_offset,
                small_ram_style  = small_ram_style,
                rdata_fifo_depth = rdata_fifo_depth,
                wdata_fifo_depth = wdata_fifo_depth,
                cmd_fifo_depth   = cmd_fifo_depth,
                fifo_ram_style   = fifo_ram_style,
            )
        elif rd_port is not None or wr_port is not None or norm_mode == "native":
            if rd_port is None or wr_port is None:
                raise ValueError("Both rd_port and wr_port must be provided for LiteDRAMNativePort mode.")
            if wb_rd is not None or wb_wr is not None:
                raise ValueError("Specify either (rd_port, wr_port) OR (wb_rd, wb_wr), not both.")
            depth = 32 if fifo_depth is None else fifo_depth
            self.backend = backend = TensorDMANative(
                rd_port, wr_port,
                fifo_depth       = depth,
                phys_addr_bits   = phys_addr_bits,
                small_ram_style  = small_ram_style,
                rdata_fifo_depth = rdata_fifo_depth,
                wdata_fifo_depth = wdata_fifo_depth,
                fifo_ram_style   = fifo_ram_style,
            )
        elif wb_rd is not None or norm_mode == "wishbone":
            if wb_rd is None:
                raise ValueError("wb_rd must be provided for Wishbone mode.")
            depth = 16 if fifo_depth is None else fifo_depth
            self.backend = backend = TensorDMAWishbone(
                wb_rd, wb_wr=wb_wr, fifo_depth=depth, phys_addr_bits=phys_addr_bits,
            )
        else:
            raise ValueError("TensorDMA requires `mode='axi'`/`m_axi`, `(rd_port, wr_port)`, or `wb_rd`.")

        self.m_axi              = getattr(backend, "m_axi", None)
        self.data_width         = dw = backend.data_width
        self.onchip_arena_bytes = int(onchip_arena_bytes)
        self.phys_addr_bits     = int(phys_addr_bits)
        self.phys_addr_width    = int(phys_addr_bits)
        cmd_layout              = make_dma_cmd_layout(phys_addr_bits)
        self.rd_cmd             = stream.Endpoint(cmd_layout)
        self.rd_data            = stream.Endpoint([("data", dw)])
        self.wr_cmd             = stream.Endpoint(cmd_layout)
        self.wr_data            = stream.Endpoint([("data", dw)])
        self.wr_done            = Signal()
        self.wr_drained         = Signal()
        self.busy               = Signal()
        self.ext_wr_drained     = Signal(reset=1)
        self.dma_err            = Signal()
        self.dma_timeout_err    = Signal()
        self.timeout_limit      = Signal(32, reset=LITENPU_DMA_TIMEOUT_DEFAULT)
        self.soft_reset         = Signal()
        self.abort              = Signal()
        self.draining           = Signal()
        self.rd_inflight_beats  = Signal(16)
        self.b_pending          = Signal(16)

        if self.onchip_arena_bytes > 0:
            self.rd_cmd_skid = rd_skid = _CmdSkidBuffer(phys_addr_bits=phys_addr_bits)
            self.wr_cmd_skid = wr_skid = _CmdSkidBuffer(phys_addr_bits=phys_addr_bits)
            self.scratchpad  = scratchpad = OnChipArenaScratchpad(
                dw,
                self.onchip_arena_bytes,
                fifo_depth      = scratchpad_fifo_depth,
                phys_addr_bits  = phys_addr_bits,
                small_ram_style = small_ram_style,
                fifo_ram_style  = fifo_ram_style,
                ram_style       = scratchpad_ram_style,
            )

        # # #

        raw_dma_err     = Signal()
        timeout_err_reg = Signal()
        dma_pending     = Signal()
        dma_progress    = Signal()
        clr_req         = Signal()

        self.comb += [
            clr_req.eq(self.soft_reset | self.abort),
            backend.soft_reset.eq(self.soft_reset),
            backend.abort.eq(self.abort),
            self.draining.eq(backend.draining),
            self.rd_inflight_beats.eq(backend.rd_inflight_beats),
            self.wr_drained.eq(self.wr_done),
            self.busy.eq(dma_pending),
            self.dma_timeout_err.eq(timeout_err_reg),
            self.dma_err.eq(raw_dma_err | timeout_err_reg),
        ]
        if hasattr(backend, "b_pending"):
            self.comb += self.b_pending.eq(backend.b_pending)
        if hasattr(backend, "timeout_limit"):
            self.comb += backend.timeout_limit.eq(0)

        if self.onchip_arena_bytes <= 0:
            onchip_unavail_err = Signal()
            bad_rd_onchip      = Signal()
            bad_wr_onchip      = Signal()

            self.comb += [
                bad_rd_onchip.eq(self.rd_cmd.valid & self.rd_cmd.onchip & ~backend.draining),
                bad_wr_onchip.eq(self.wr_cmd.valid & self.wr_cmd.onchip & ~backend.draining),

                backend.rd_cmd.valid.eq(self.rd_cmd.valid & ~self.rd_cmd.onchip),
                backend.rd_cmd.first.eq(self.rd_cmd.first),
                backend.rd_cmd.last.eq(self.rd_cmd.last),
                backend.rd_cmd.base.eq(self.rd_cmd.base),
                backend.rd_cmd.row_bytes.eq(self.rd_cmd.row_bytes),
                backend.rd_cmd.num_rows.eq(self.rd_cmd.num_rows),
                backend.rd_cmd.row_stride.eq(self.rd_cmd.row_stride),
                backend.rd_cmd.onchip.eq(0),
                self.rd_cmd.ready.eq(
                    Mux(self.rd_cmd.onchip, ~backend.draining, backend.rd_cmd.ready)
                ),
                backend.rd_data.connect(self.rd_data),

                backend.wr_cmd.valid.eq(self.wr_cmd.valid & ~self.wr_cmd.onchip),
                backend.wr_cmd.first.eq(self.wr_cmd.first),
                backend.wr_cmd.last.eq(self.wr_cmd.last),
                backend.wr_cmd.base.eq(self.wr_cmd.base),
                backend.wr_cmd.row_bytes.eq(self.wr_cmd.row_bytes),
                backend.wr_cmd.num_rows.eq(self.wr_cmd.num_rows),
                backend.wr_cmd.row_stride.eq(self.wr_cmd.row_stride),
                backend.wr_cmd.onchip.eq(0),
                self.wr_cmd.ready.eq(
                    Mux(self.wr_cmd.onchip, ~backend.draining, backend.wr_cmd.ready)
                ),
                self.wr_data.connect(backend.wr_data),

                self.wr_done.eq(backend.wr_done & self.ext_wr_drained),
                raw_dma_err.eq(backend.dma_err | onchip_unavail_err),
                dma_pending.eq(
                    self.rd_cmd.valid | self.wr_cmd.valid | self.wr_data.valid |
                    ~backend.rd_idle | ~self.wr_done | backend.draining
                ),
            ]
            self.sync += [
                If(clr_req,
                    onchip_unavail_err.eq(0),
                ).Elif(bad_rd_onchip | bad_wr_onchip,
                    onchip_unavail_err.eq(1),
                ),
            ]
        else:
            self.comb += [
                rd_skid.clear.eq(clr_req | self.dma_err),
                wr_skid.clear.eq(clr_req | self.dma_err),
                scratchpad.soft_reset.eq(clr_req),
                rd_skid.sink.valid.eq(self.rd_cmd.valid & ~backend.draining),
                rd_skid.sink.first.eq(self.rd_cmd.first),
                rd_skid.sink.last.eq(self.rd_cmd.last),
                rd_skid.sink.base.eq(self.rd_cmd.base),
                rd_skid.sink.row_bytes.eq(self.rd_cmd.row_bytes),
                rd_skid.sink.num_rows.eq(self.rd_cmd.num_rows),
                rd_skid.sink.row_stride.eq(self.rd_cmd.row_stride),
                rd_skid.sink.onchip.eq(self.rd_cmd.onchip),
                self.rd_cmd.ready.eq(rd_skid.sink.ready & ~backend.draining),

                wr_skid.sink.valid.eq(self.wr_cmd.valid & ~backend.draining),
                wr_skid.sink.first.eq(self.wr_cmd.first),
                wr_skid.sink.last.eq(self.wr_cmd.last),
                wr_skid.sink.base.eq(self.wr_cmd.base),
                wr_skid.sink.row_bytes.eq(self.wr_cmd.row_bytes),
                wr_skid.sink.num_rows.eq(self.wr_cmd.num_rows),
                wr_skid.sink.row_stride.eq(self.wr_cmd.row_stride),
                wr_skid.sink.onchip.eq(self.wr_cmd.onchip),
                self.wr_cmd.ready.eq(wr_skid.sink.ready & ~backend.draining),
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
            # `SyncFIFO` exposes `.level` in the pinned LiteX stack; fall back to
            # `rd_data.valid` only if a ported FIFO wrapper lacks it.
            scratchpad_rd_fifo_pending = (
                (scratchpad.rd_fifo.level != 0)
                if hasattr(scratchpad.rd_fifo, "level")
                else scratchpad.rd_data.valid
            )

            wr_active       = Signal()
            wr_cur_onchip   = Signal()
            req_wr_onchip   = Signal()
            wr_can_accept   = Signal()
            wr_cmd_fire     = Signal()
            wr_last_fire    = Signal()

            self.comb += [
                # In-order Read Router (`cmd.onchip == 1` (`AddrSpaceID=7`) -> `scratchpad`, `0` -> `backend`).
                req_rd_onchip.eq(rd_cmd_in.onchip),
                rd_target_match.eq((rd_flight_cnt == 0) | (req_rd_onchip == rd_cur_onchip)),
                rd_can_accept.eq(~backend.draining & rd_target_match & (rd_flight_cnt != 8)),

                scratchpad.rd_cmd.base.eq(rd_cmd_in.base),
                scratchpad.rd_cmd.row_bytes.eq(rd_cmd_in.row_bytes),
                scratchpad.rd_cmd.num_rows.eq(rd_cmd_in.num_rows),
                scratchpad.rd_cmd.row_stride.eq(rd_cmd_in.row_stride),
                scratchpad.rd_cmd.onchip.eq(1),
                scratchpad.rd_cmd.valid.eq(rd_cmd_in.valid & rd_can_accept & req_rd_onchip),

                backend.rd_cmd.base.eq(rd_cmd_in.base),
                backend.rd_cmd.row_bytes.eq(rd_cmd_in.row_bytes),
                backend.rd_cmd.num_rows.eq(rd_cmd_in.num_rows),
                backend.rd_cmd.row_stride.eq(rd_cmd_in.row_stride),
                backend.rd_cmd.onchip.eq(0),
                backend.rd_cmd.valid.eq(rd_cmd_in.valid & rd_can_accept & ~req_rd_onchip),

                rd_cmd_in.ready.eq(
                    rd_can_accept & Mux(req_rd_onchip, scratchpad.rd_cmd.ready, backend.rd_cmd.ready)
                ),
                rd_cmd_fire.eq(rd_cmd_in.valid & rd_cmd_in.ready),

                If(rd_cur_onchip,
                    self.rd_data.valid.eq(scratchpad.rd_data.valid & ~backend.draining),
                    self.rd_data.first.eq(scratchpad.rd_data.first),
                    self.rd_data.last.eq(scratchpad.rd_data.last),
                    self.rd_data.data.eq(scratchpad.rd_data.data),
                    scratchpad.rd_data.ready.eq(self.rd_data.ready & ~backend.draining),
                    backend.rd_data.ready.eq(0),
                ).Else(
                    self.rd_data.valid.eq(backend.rd_data.valid & ~backend.draining),
                    self.rd_data.first.eq(backend.rd_data.first),
                    self.rd_data.last.eq(backend.rd_data.last),
                    self.rd_data.data.eq(backend.rd_data.data),
                    backend.rd_data.ready.eq(self.rd_data.ready & ~backend.draining),
                    scratchpad.rd_data.ready.eq(0),
                ),
                rd_last_fire.eq(self.rd_data.valid & self.rd_data.ready & self.rd_data.last),

                # In-order Write Router (`cmd.onchip == 1` (`AddrSpaceID=7`) -> `scratchpad`, `0` -> `backend`).
                req_wr_onchip.eq(wr_cmd_in.onchip),
                wr_can_accept.eq(
                    ~backend.draining &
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
                scratchpad.wr_cmd.onchip.eq(1),
                scratchpad.wr_cmd.valid.eq(wr_cmd_in.valid & wr_can_accept & req_wr_onchip),

                backend.wr_cmd.base.eq(wr_cmd_in.base),
                backend.wr_cmd.row_bytes.eq(wr_cmd_in.row_bytes),
                backend.wr_cmd.num_rows.eq(wr_cmd_in.num_rows),
                backend.wr_cmd.row_stride.eq(wr_cmd_in.row_stride),
                backend.wr_cmd.onchip.eq(0),
                backend.wr_cmd.valid.eq(wr_cmd_in.valid & wr_can_accept & ~req_wr_onchip),

                wr_cmd_in.ready.eq(
                    wr_can_accept & Mux(req_wr_onchip, scratchpad.wr_cmd.ready, backend.wr_cmd.ready)
                ),
                wr_cmd_fire.eq(wr_cmd_in.valid & wr_cmd_in.ready),

                If(wr_active & wr_cur_onchip & ~backend.draining,
                    scratchpad.wr_data.valid.eq(self.wr_data.valid),
                    scratchpad.wr_data.first.eq(self.wr_data.first),
                    scratchpad.wr_data.last.eq(self.wr_data.last),
                    scratchpad.wr_data.data.eq(self.wr_data.data),
                    self.wr_data.ready.eq(scratchpad.wr_data.ready),
                    backend.wr_data.valid.eq(0),
                ).Elif(wr_active & ~backend.draining,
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
                raw_dma_err.eq(backend.dma_err | scratchpad.dma_err),
                dma_pending.eq(
                    self.rd_cmd.valid | self.wr_cmd.valid | self.wr_data.valid |
                    rd_skid.source.valid | (rd_flight_cnt != 0) |
                    ~backend.rd_idle | ~scratchpad.rd_ctrl.idle |
                    scratchpad_rd_fifo_pending | scratchpad.rd_data.valid |
                    ~self.wr_done | backend.draining
                ),
            ]

            self.sync += [
                If(clr_req | self.dma_err,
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

        # Stall-Without-Progress Watchdog (`dma_timeout_err`, `0` = disabled) ----------------------
        wd_cnt     = Signal(32)
        wd_enabled = Signal()
        self.comb += [
            wd_enabled.eq(self.timeout_limit != 0),
            dma_progress.eq(
                (self.rd_cmd.valid  & self.rd_cmd.ready)  |
                (self.rd_data.valid & self.rd_data.ready) |
                (self.wr_cmd.valid  & self.wr_cmd.ready)  |
                (self.wr_data.valid & self.wr_data.ready) |
                backend.port_progress
            ),
        ]
        self.sync += [
            If(self.soft_reset,
                wd_cnt.eq(0),
                timeout_err_reg.eq(0),
            ).Elif(~timeout_err_reg,
                If(~wd_enabled | ~dma_pending | dma_progress,
                    wd_cnt.eq(0),
                ).Elif((wd_cnt + 1) >= self.timeout_limit,
                    timeout_err_reg.eq(1),
                    wd_cnt.eq(0),
                ).Else(
                    wd_cnt.eq(wd_cnt + 1),
                ),
            ),
        ]

    def connect_engine(self, engine):
        stmts = [
            engine.rd_cmd.connect(self.rd_cmd),
            self.rd_data.connect(engine.rd_data),
            engine.wr_cmd.connect(self.wr_cmd),
            engine.wr_data.connect(self.wr_data),
            engine.wr_done.eq(self.wr_done),
            engine.dma_err.eq(self.dma_err),
            self.soft_reset.eq(engine.soft_reset),
        ]
        if hasattr(engine, "dma_timeout_err"):
            stmts.append(engine.dma_timeout_err.eq(self.dma_timeout_err))
        if hasattr(engine, "dma_draining"):
            stmts.append(engine.dma_draining.eq(self.draining))
        if hasattr(engine, "dma_timeout_limit"):
            stmts.append(self.timeout_limit.eq(engine.dma_timeout_limit))
        if hasattr(engine, "dma_abort"):
            stmts.append(self.abort.eq(engine.dma_abort))
        return stmts
