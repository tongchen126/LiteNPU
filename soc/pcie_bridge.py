#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""64-bit PCIe <-> LiteDRAM NativePort DMA Bridge and Level-to-MSI Pulse Re-Arm Adapter (Phase 1D-2.1)."""

from migen import *
from migen.genlib import fifo as migen_fifo

from litex.gen import *
from litex.soc.interconnect import stream
from litex.soc.interconnect.csr import *
from litex.soc.interconnect.axi.axi_full import AXIInterface

from litedram.common import LiteDRAMNativePort
from litedram.frontend.dma import LiteDRAMDMAReader, LiteDRAMDMAWriter


# Helpers ------------------------------------------------------------------------------------------

_BRAM_FIFO_AUTO_MIN_DEPTH = 32
_VALID_FIFO_RAM_STYLES = ("auto", "block", "distributed")


def _dma_stream_layout(data_width: int):
    return stream.EndpointDescription([("data", int(data_width))])


def _is_power_of_two(val: int) -> bool:
    return val > 0 and (val & (val - 1)) == 0


def _normalize_fifo_ram_style(fifo_ram_style: str) -> str:
    if not isinstance(fifo_ram_style, str):
        raise ValueError(
            f"fifo_ram_style must be a string in {_VALID_FIFO_RAM_STYLES}, got {fifo_ram_style!r}."
        )
    style = fifo_ram_style.strip().lower()
    if style not in _VALID_FIFO_RAM_STYLES:
        raise ValueError(
            f"Unsupported fifo_ram_style {fifo_ram_style!r}; expected one of {_VALID_FIFO_RAM_STYLES}."
        )
    return style


def _collect_module_memories(obj) -> list[Memory]:
    """Collect all unique Migen `Memory` specials reachable under a module or FIFO hierarchy."""
    seen: set[int] = set()
    memories: list[Memory] = []
    stack = [obj]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, Memory):
            memories.append(cur)
            continue
        if isinstance(cur, Module):
            frag = getattr(cur, "_fragment", None)
            if frag is not None:
                for sp in getattr(frag, "specials", ()):
                    stack.append(sp)
            for item in getattr(cur, "_submodules", ()):
                sm = item[1] if isinstance(item, tuple) else item
                stack.append(sm)
            for val in getattr(cur, "__dict__", {}).values():
                if isinstance(val, (Module, Memory)):
                    stack.append(val)
    return memories


def _assert_sync_read_bram_fifo(obj, memories: list[Memory] | None = None) -> list[Memory]:
    """Verify a FIFO/Memory object satisfies the synchronous-read BRAM rule before tagging.

    Enforces:
      1. Unbuffered `stream.SyncFIFO(..., buffered=False)` (for `depth >= 2`) and unbuffered
         `stream.AsyncFIFO(..., buffered=False)` / `migen.genlib.fifo.AsyncFIFO` (not wrapped in
         `AsyncFIFOBuffered`) are rejected with `ValueError`.
      2. Every read port (`dat_r is not None`) of every reachable `Memory` MUST have
         `async_read == False` (raises `ValueError` otherwise).
      3. At least one `Memory` must be reachable so `ram_style="block"` never silently no-ops.
    """
    seen_mods: set[int] = set()
    stack: list[tuple[object, bool]] = [(obj, False)]
    while stack:
        cur, inside_async_buffered = stack.pop()
        if cur is None or not isinstance(cur, Module) or id(cur) in seen_mods:
            continue
        seen_mods.add(id(cur))

        if isinstance(cur, stream.SyncFIFO):
            inner = getattr(cur, "fifo", None)
            if getattr(cur, "depth", 0) >= 2 and not isinstance(inner, migen_fifo.SyncFIFOBuffered):
                raise ValueError(
                    "Cannot attach ram_style='block' to unbuffered stream.SyncFIFO "
                    f"(inner={type(inner).__name__}); use stream.SyncFIFO(..., buffered=True)."
                )
        elif isinstance(cur, stream.AsyncFIFO):
            inner = getattr(cur, "fifo", None)
            if not isinstance(inner, migen_fifo.AsyncFIFOBuffered):
                raise ValueError(
                    "Cannot attach ram_style='block' to unbuffered stream.AsyncFIFO "
                    f"(inner={type(inner).__name__}); use stream.AsyncFIFO(..., buffered=True)."
                )
        elif isinstance(cur, migen_fifo.AsyncFIFO) and not isinstance(cur, migen_fifo.AsyncFIFOBuffered):
            if not inside_async_buffered:
                raise ValueError(
                    "Cannot attach ram_style='block' to unbuffered migen.genlib.fifo.AsyncFIFO; "
                    "use AsyncFIFOBuffered."
                )

        next_async_buf = inside_async_buffered or isinstance(cur, migen_fifo.AsyncFIFOBuffered)
        for item in getattr(cur, "_submodules", ()):
            sm = item[1] if isinstance(item, tuple) else item
            if isinstance(sm, Module):
                stack.append((sm, next_async_buf))
        for val in getattr(cur, "__dict__", {}).values():
            if isinstance(val, Module):
                stack.append((val, next_async_buf))

    mems = _collect_module_memories(obj) if memories is None else list(memories)
    if not mems:
        raise ValueError(
            f"Cannot attach ram_style='block' to {type(obj).__name__}: no Migen Memory storage found."
        )

    for mem in mems:
        for port_idx, port in enumerate(getattr(mem, "ports", ())):
            if getattr(port, "dat_r", None) is not None and bool(getattr(port, "async_read", False)):
                raise ValueError(
                    f"Refusing to attach ram_style='block' to Memory {mem!r}: "
                    f"read port {port_idx} has async_read=True (would degrade to LUTRAM)."
                )
    return mems


def _apply_fifo_ram_style(obj, ram_style: str) -> list[Memory]:
    """Attach validated `ram_style` synthesis attribute to FIFO/Memory storage arrays.

    When `ram_style == "block"`, programmatically enforces `_assert_sync_read_bram_fifo()` so
    `("ram_style", "block")` can never be attached to an `async_read=True` unbuffered SyncFIFO
    or unbuffered AsyncFIFO.
    """
    style = _normalize_fifo_ram_style(ram_style)
    if style == "auto":
        return []
    if style == "block":
        mems = _assert_sync_read_bram_fifo(obj)
    else:
        mems = _collect_module_memories(obj)

    for mem in mems:
        if not hasattr(mem, "attr"):
            mem.attr = set()
        mem.attr.add(("ram_style", style))
    return mems


def _build_sync_stream_fifo(layout, depth: int, fifo_ram_style: str = "auto"):
    """Build a `ResetInserter()(stream.SyncFIFO(...))` obeying the synchronous-read BRAM rule.

    Returns `(fifo_module, buffered, resolved_style)`:
      - `fifo_ram_style="auto"`: selects synchronous-read `buffered=True` + `(* ram_style = "block" *)`
        when `depth >= 32`, else `buffered=False` with no forced `ram_style`.
      - `fifo_ram_style="block"`: requires `depth >= 2`, forces `buffered=True`, verifies
        `async_read == False` on every read port, and attaches `("ram_style", "block")`.
      - `fifo_ram_style="distributed"`: uses `buffered=False` and attaches
        `("ram_style", "distributed")` when `depth >= 2`.
    """
    if isinstance(depth, bool) or int(depth) <= 0:
        raise ValueError(f"fifo_depth ({depth}) must be a positive integer.")
    depth = int(depth)
    style = _normalize_fifo_ram_style(fifo_ram_style)

    if style == "block":
        if depth < 2:
            raise ValueError(
                f"fifo_ram_style='block' requires fifo_depth >= 2 (got {depth})."
            )
        buffered = True
        resolved_style = "block"
    elif style == "auto":
        if depth >= _BRAM_FIFO_AUTO_MIN_DEPTH:
            buffered = True
            resolved_style = "block"
        else:
            buffered = False
            resolved_style = "auto"
    else:  # "distributed"
        buffered = False
        resolved_style = "distributed"

    fifo_mod = ResetInserter()(stream.SyncFIFO(layout, depth=depth, buffered=buffered))
    if resolved_style in ("block", "distributed"):
        _apply_fifo_ram_style(fifo_mod, resolved_style)
    return fifo_mod, buffered, resolved_style


# 64-Bit PCIe <-> LiteDRAM NativePort Bridge (`VRAMDMABridge`) -------------------------------------

class VRAMDMABridge(LiteXModule, AutoCSR):
    """High-bandwidth 64-bit byte-addressed PCIe <-> `LiteDRAMNativePort` DMA bridge.

    Bridges a PCIe DMA channel (`pcie_source` for H2C Host -> VRAM, `pcie_sink` for C2H VRAM -> Host,
    or a `LitePCIeDMA` instance directly via `pcie_dma`) onto one shared read/write
    `LiteDRAMNativePort` or dedicated `(wr_port, rd_port)` `LiteDRAMNativePort`s without touching
    the 32-bit Wishbone bus or upstream LiteDRAM's 32-bit `.add_csr()`.

    Key hardware guarantees:
      - Full 64-bit byte addressing (`> 4 GiB` VRAM) with beat-alignment, non-zero length, optional
        `vram_bytes` capacity check, and native port `address_width` upper-bit overflow detection
        (`status.err = 1` without issuing bogus DRAM commands).
      - Strict H2C write-drain: `h2c_status.done` waits until all DRAM write commands and payload
        beats are accepted AND `~dram_writer.fifo.source.valid` (and port write channel idle).
      - Clean `abort` support on both H2C and C2H, safely draining any already-issued DRAM write
        data FIFO beats or in-flight DRAM read completions before releasing `busy`.
    """

    def __init__(
        self,
        dram_port       = None,
        pcie_dma        = None,
        *,
        wr_port         = None,
        rd_port         = None,
        pcie_source     = None,
        pcie_sink       = None,
        fifo_depth: int = 32,
        vram_bytes: int = 0,
    ):
        if dram_port is not None:
            if wr_port is not None or rd_port is not None:
                raise ValueError("Pass either a shared `dram_port` or explicit `wr_port`/`rd_port`, not both.")
            wr_port = dram_port
            rd_port = dram_port
        if not isinstance(wr_port, LiteDRAMNativePort) or not isinstance(rd_port, LiteDRAMNativePort):
            raise TypeError("VRAMDMABridge requires LiteDRAMNativePort instance(s) via `dram_port` or `wr_port`/`rd_port`.")
        if wr_port.data_width != rd_port.data_width:
            raise ValueError(
                f"wr_port.data_width ({wr_port.data_width}) != rd_port.data_width ({rd_port.data_width})."
            )
        if wr_port.data_width < 8 or (wr_port.data_width % 8) != 0 or not _is_power_of_two(wr_port.data_width // 8):
            raise ValueError(f"NativePort data_width ({wr_port.data_width}) must be a power-of-two byte multiple >= 8.")
        if getattr(wr_port, "mode", "both") not in ("write", "both"):
            raise ValueError(f"wr_port mode ({wr_port.mode!r}) does not support writes.")
        if getattr(rd_port, "mode", "both") not in ("read", "both"):
            raise ValueError(f"rd_port mode ({rd_port.mode!r}) does not support reads.")
        if int(fifo_depth) <= 0:
            raise ValueError(f"fifo_depth ({fifo_depth}) must be > 0.")
        if int(vram_bytes) < 0:
            raise ValueError(f"vram_bytes ({vram_bytes}) must be >= 0.")

        dw         = int(wr_port.data_width)
        beat_bytes = dw // 8
        shift      = log2_int(beat_bytes)
        fifo_depth = int(fifo_depth)
        vram_bytes = int(vram_bytes)

        if pcie_dma is not None:
            if hasattr(pcie_dma, "data_width") and int(pcie_dma.data_width) != dw:
                raise ValueError(
                    f"pcie_dma.data_width ({pcie_dma.data_width}) != DRAM NativePort data_width ({dw})."
                )
            if pcie_source is None and hasattr(pcie_dma, "source"):
                pcie_source = pcie_dma.source
            if pcie_sink is None and hasattr(pcie_dma, "sink"):
                pcie_sink = pcie_dma.sink

        if pcie_source is not None and len(pcie_source.data) != dw:
            raise ValueError(f"pcie_source data width ({len(pcie_source.data)}) != DRAM data_width ({dw}).")
        if pcie_sink is not None and len(pcie_sink.data) != dw:
            raise ValueError(f"pcie_sink data width ({len(pcie_sink.data)}) != DRAM data_width ({dw}).")

        self.data_width = dw
        self.beat_bytes = beat_bytes
        self.vram_bytes = vram_bytes
        self.wr_port    = wr_port
        self.rd_port    = rd_port

        # Internal stream endpoints (`h2c_sink`: PCIe -> VRAM, `c2h_source`: VRAM -> PCIe).
        self.h2c_sink   = stream.Endpoint(_dma_stream_layout(dw))
        self.c2h_source = stream.Endpoint(_dma_stream_layout(dw))
        self.pcie_source = pcie_source if pcie_source is not None else self.h2c_sink
        self.pcie_sink   = pcie_sink   if pcie_sink   is not None else self.c2h_source

        # H2C Control & Status CSRs (64-bit byte base + 32-bit byte length).
        self.h2c_base_lo = CSRStorage(
            32, reset=0,
            description="Low 32 bits of 64-bit H2C destination VRAM physical byte base address.",
        )
        self.h2c_base_hi = CSRStorage(
            32, reset=0,
            description="High 32 bits of 64-bit H2C destination VRAM physical byte base address.",
        )
        self.h2c_length = CSRStorage(
            32, reset=0,
            description="H2C transfer length in bytes (must be non-zero and beat-aligned).",
        )
        self.h2c_ctrl = CSRStorage(fields=[
            CSRField("start", offset=0, size=1, pulse=True, description="Pulse 1 to validate parameters and start H2C transfer."),
            CSRField("abort", offset=1, size=1, pulse=True, description="Pulse 1 to abort active H2C transfer, drain accepted DRAM writes, and clear status."),
        ])
        self.h2c_status = CSRStatus(fields=[
            CSRField("busy", offset=0, size=1, description="1 while H2C is transferring beats or draining the DRAM write FIFO."),
            CSRField("done", offset=1, size=1, description="1 when the last H2C transfer completed and DRAM write FIFO fully drained."),
            CSRField("err",  offset=2, size=1, description="1 if H2C `start` was rejected due to alignment, zero-length, or VRAM/address overflow."),
        ])

        # C2H Control & Status CSRs (64-bit byte base + 32-bit byte length).
        self.c2h_base_lo = CSRStorage(
            32, reset=0,
            description="Low 32 bits of 64-bit C2H source VRAM physical byte base address.",
        )
        self.c2h_base_hi = CSRStorage(
            32, reset=0,
            description="High 32 bits of 64-bit C2H source VRAM physical byte base address.",
        )
        self.c2h_length = CSRStorage(
            32, reset=0,
            description="C2H transfer length in bytes (must be non-zero and beat-aligned).",
        )
        self.c2h_ctrl = CSRStorage(fields=[
            CSRField("start", offset=0, size=1, pulse=True, description="Pulse 1 to validate parameters and start C2H transfer."),
            CSRField("abort", offset=1, size=1, pulse=True, description="Pulse 1 to abort active C2H transfer, drain in-flight DRAM reads, and clear status."),
        ])
        self.c2h_status = CSRStatus(fields=[
            CSRField("busy", offset=0, size=1, description="1 while C2H is issuing DRAM reads, forwarding payload beats, or draining aborted reads."),
            CSRField("done", offset=1, size=1, description="1 when all C2H DRAM read commands and PCIe sink payload beats have completed."),
            CSRField("err",  offset=2, size=1, description="1 if C2H `start` was rejected due to alignment, zero-length, or VRAM/address overflow."),
        ])

        # Shared vs dedicated NativePort wiring (never call broken 32-bit `.add_csr()`).
        shared_native_port = (wr_port is rd_port)
        if shared_native_port:
            wr_port_ep = LiteDRAMNativePort("write", wr_port.address_width, dw)
            rd_port_ep = LiteDRAMNativePort("read",  rd_port.address_width, dw)
        else:
            wr_port_ep = wr_port
            rd_port_ep = rd_port

        self.dram_writer = LiteDRAMDMAWriter(
            wr_port_ep, fifo_depth=fifo_depth, fifo_buffered=False, with_csr=False,
        )
        self.dram_reader = LiteDRAMDMAReader(
            rd_port_ep, fifo_depth=fifo_depth, fifo_buffered=False, with_csr=False,
        )

        # # #

        # External PCIe stream wiring when `pcie_dma` or explicit endpoints were provided.
        if pcie_source is not None:
            self.comb += pcie_source.connect(self.h2c_sink)
        if pcie_sink is not None:
            self.comb += self.c2h_source.connect(pcie_sink)

        # Fair round-robin command arbitration when sharing a single rw `LiteDRAMNativePort`.
        if shared_native_port:
            rr_prefer_rd = Signal()
            grant_rd     = Signal()
            self.comb += [
                wr_port_ep.wdata.connect(wr_port.wdata),
                rd_port.rdata.connect(rd_port_ep.rdata),
                If(wr_port_ep.cmd.valid & rd_port_ep.cmd.valid,
                    grant_rd.eq(rr_prefer_rd),
                ).Elif(rd_port_ep.cmd.valid,
                    grant_rd.eq(1),
                ).Else(
                    grant_rd.eq(0),
                ),
                If(grant_rd,
                    rd_port_ep.cmd.connect(rd_port.cmd),
                    wr_port_ep.cmd.ready.eq(0),
                ).Else(
                    wr_port_ep.cmd.connect(wr_port.cmd),
                    rd_port_ep.cmd.ready.eq(0),
                ),
            ]
            self.sync += [
                If(wr_port.cmd.valid & wr_port.cmd.ready,
                    rr_prefer_rd.eq(~grant_rd),
                ),
            ]

        # 64-Bit Byte Address Validation & Word Conversion Helpers ---------------------------------
        wr_aw = int(wr_port_ep.address_width)
        rd_aw = int(rd_port_ep.address_width)

        wr_port_cap_bytes = 1 << (wr_aw + shift)
        rd_port_cap_bytes = 1 << (rd_aw + shift)
        wr_limit_bytes    = min(wr_port_cap_bytes, vram_bytes) if vram_bytes > 0 else wr_port_cap_bytes
        rd_limit_bytes    = min(rd_port_cap_bytes, vram_bytes) if vram_bytes > 0 else rd_port_cap_bytes

        wr_calc_bits = max(66, bits_for(wr_port_cap_bytes) + 2)
        rd_calc_bits = max(66, bits_for(rd_port_cap_bytes) + 2)

        # H2C address/length checks.
        h2c_base_bytes = Signal(64)
        h2c_base_ext   = Signal(wr_calc_bits)
        h2c_end_ext    = Signal(wr_calc_bits)
        h2c_base_words = Signal(max(64 - shift, wr_aw))
        h2c_cnt_words  = Signal(32 - shift)
        h2c_empty      = Signal()
        h2c_unaligned  = Signal()
        h2c_oob        = Signal()
        h2c_invalid    = Signal()
        wr_limit_const = Constant(wr_limit_bytes, wr_calc_bits)

        self.comb += [
            h2c_base_bytes.eq(Cat(self.h2c_base_lo.storage, self.h2c_base_hi.storage)),
            h2c_base_ext.eq(h2c_base_bytes),
            h2c_end_ext.eq(h2c_base_ext + self.h2c_length.storage),
            h2c_base_words.eq(h2c_base_bytes[shift:]),
            h2c_cnt_words.eq(self.h2c_length.storage[shift:]),
            h2c_empty.eq(self.h2c_length.storage == 0),
            h2c_oob.eq((h2c_base_ext >= wr_limit_const) | (h2c_end_ext > wr_limit_const)),
            h2c_invalid.eq(h2c_empty | h2c_unaligned | h2c_oob),
        ]
        if shift > 0:
            self.comb += h2c_unaligned.eq(
                (h2c_base_bytes[:shift] != 0) | (self.h2c_length.storage[:shift] != 0)
            )

        # C2H address/length checks.
        c2h_base_bytes = Signal(64)
        c2h_base_ext   = Signal(rd_calc_bits)
        c2h_end_ext    = Signal(rd_calc_bits)
        c2h_base_words = Signal(max(64 - shift, rd_aw))
        c2h_cnt_words  = Signal(32 - shift)
        c2h_empty      = Signal()
        c2h_unaligned  = Signal()
        c2h_oob        = Signal()
        c2h_invalid    = Signal()
        rd_limit_const = Constant(rd_limit_bytes, rd_calc_bits)

        self.comb += [
            c2h_base_bytes.eq(Cat(self.c2h_base_lo.storage, self.c2h_base_hi.storage)),
            c2h_base_ext.eq(c2h_base_bytes),
            c2h_end_ext.eq(c2h_base_ext + self.c2h_length.storage),
            c2h_base_words.eq(c2h_base_bytes[shift:]),
            c2h_cnt_words.eq(self.c2h_length.storage[shift:]),
            c2h_empty.eq(self.c2h_length.storage == 0),
            c2h_oob.eq((c2h_base_ext >= rd_limit_const) | (c2h_end_ext > rd_limit_const)),
            c2h_invalid.eq(c2h_empty | c2h_unaligned | c2h_oob),
        ]
        if shift > 0:
            self.comb += c2h_unaligned.eq(
                (c2h_base_bytes[:shift] != 0) | (self.c2h_length.storage[:shift] != 0)
            )

        # H2C Datapath & Strict Write-Drain FSM ----------------------------------------------------
        h2c_word_addr   = Signal(wr_aw)
        h2c_words_rem   = Signal(32 - shift)
        h2c_done_reg    = Signal()
        h2c_err_reg     = Signal()
        wr_chan_idle    = Signal()
        wr_shared_cmd   = (wr_port.cmd.valid & wr_port.cmd.we) if shared_native_port else Constant(0, 1)

        self.h2c_fsm = h2c_fsm = FSM(reset_state="IDLE")

        self.comb += [
            wr_chan_idle.eq(
                ~self.dram_writer.fifo.source.valid &
                (self.dram_writer.fifo.level == 0) &
                ~wr_port_ep.cmd.valid &
                ~wr_port_ep.wdata.valid &
                ~wr_port.wdata.valid &
                ~wr_shared_cmd
            ),
            self.h2c_status.fields.busy.eq(~h2c_fsm.ongoing("IDLE")),
            self.h2c_status.fields.done.eq(h2c_done_reg),
            self.h2c_status.fields.err.eq(h2c_err_reg),
        ]

        h2c_fsm.act("IDLE",
            If(self.h2c_ctrl.fields.abort,
                NextValue(h2c_done_reg, 0),
                NextValue(h2c_err_reg,  0),
            ).Elif(self.h2c_ctrl.fields.start,
                NextValue(h2c_done_reg, 0),
                If(h2c_invalid,
                    NextValue(h2c_err_reg, 1),
                ).Else(
                    NextValue(h2c_err_reg,   0),
                    NextValue(h2c_word_addr, h2c_base_words[:wr_aw]),
                    NextValue(h2c_words_rem, h2c_cnt_words),
                    NextState("RUN"),
                ),
            ),
        )

        h2c_fsm.act("RUN",
            If(self.h2c_ctrl.fields.abort,
                NextValue(h2c_words_rem, 0),
                NextValue(h2c_done_reg,  0),
                NextValue(h2c_err_reg,   0),
                If(wr_chan_idle,
                    NextState("IDLE"),
                ).Else(
                    NextState("ABORT_DRAIN"),
                ),
            ).Else(
                self.dram_writer.sink.valid.eq(self.h2c_sink.valid),
                self.dram_writer.sink.address.eq(h2c_word_addr),
                self.dram_writer.sink.data.eq(self.h2c_sink.data),
                self.dram_writer.sink.last.eq(h2c_words_rem == 1),
                self.h2c_sink.ready.eq(self.dram_writer.sink.ready),
                If(self.h2c_sink.valid & self.dram_writer.sink.ready,
                    NextValue(h2c_word_addr, h2c_word_addr + 1),
                    NextValue(h2c_words_rem, h2c_words_rem - 1),
                    If(h2c_words_rem == 1,
                        NextState("WAIT_DRAIN"),
                    ),
                ),
            ),
        )

        h2c_fsm.act("WAIT_DRAIN",
            If(self.h2c_ctrl.fields.abort,
                NextValue(h2c_done_reg, 0),
                NextValue(h2c_err_reg,  0),
                If(wr_chan_idle,
                    NextState("IDLE"),
                ).Else(
                    NextState("ABORT_DRAIN"),
                ),
            ).Elif(wr_chan_idle,
                NextValue(h2c_done_reg, 1),
                NextState("IDLE"),
            ),
        )

        h2c_fsm.act("ABORT_DRAIN",
            If(wr_chan_idle,
                NextState("IDLE"),
            ),
        )

        # C2H Datapath & Pipelined Read/Drain FSM --------------------------------------------------
        c2h_cmd_addr    = Signal(rd_aw)
        c2h_cmd_rem     = Signal(32 - shift)
        c2h_dat_rem     = Signal(32 - shift)
        c2h_dat_first   = Signal()
        c2h_done_reg    = Signal()
        c2h_err_reg     = Signal()
        c2h_aborted     = Signal()
        rd_inflight_cnt = Signal(16)
        rd_cmd_fire     = Signal()
        rd_ret_fire     = Signal()
        rd_has_pending  = Signal()
        c2h_drain_mode  = Signal()

        self.c2h_fsm = c2h_fsm = FSM(reset_state="IDLE")

        self.comb += [
            rd_cmd_fire.eq(rd_port_ep.cmd.valid & rd_port_ep.cmd.ready & ~rd_port_ep.cmd.we),
            rd_ret_fire.eq(rd_port_ep.rdata.valid & rd_port_ep.rdata.ready),
            rd_has_pending.eq((rd_inflight_cnt != 0) | self.dram_reader.source.valid),
            c2h_drain_mode.eq(c2h_aborted | self.c2h_ctrl.fields.abort),
            self.dram_reader.enable.eq(~c2h_drain_mode),
            self.c2h_status.fields.busy.eq(~c2h_fsm.ongoing("IDLE")),
            self.c2h_status.fields.done.eq(c2h_done_reg),
            self.c2h_status.fields.err.eq(c2h_err_reg),
        ]

        self.sync += [
            If(rd_cmd_fire & ~rd_ret_fire,
                rd_inflight_cnt.eq(rd_inflight_cnt + 1),
            ).Elif(~rd_cmd_fire & rd_ret_fire & (rd_inflight_cnt != 0),
                rd_inflight_cnt.eq(rd_inflight_cnt - 1),
            ),
        ]

        c2h_fsm.act("IDLE",
            NextValue(c2h_aborted, 0),
            If(self.c2h_ctrl.fields.abort,
                NextValue(c2h_done_reg, 0),
                NextValue(c2h_err_reg,  0),
            ).Elif(self.c2h_ctrl.fields.start,
                NextValue(c2h_done_reg, 0),
                If(c2h_invalid,
                    NextValue(c2h_err_reg, 1),
                ).Else(
                    NextValue(c2h_err_reg,   0),
                    NextValue(c2h_cmd_addr,  c2h_base_words[:rd_aw]),
                    NextValue(c2h_cmd_rem,   c2h_cnt_words),
                    NextValue(c2h_dat_rem,   c2h_cnt_words),
                    NextValue(c2h_dat_first, 1),
                    NextState("RUN"),
                ),
            ),
        )

        c2h_cmd_done_now = Signal()
        self.comb += c2h_cmd_done_now.eq(
            (c2h_cmd_rem == 0) |
            ((c2h_cmd_rem == 1) & self.dram_reader.sink.ready)
        )

        c2h_fsm.act("RUN",
            If(self.c2h_ctrl.fields.abort,
                NextValue(c2h_cmd_rem,  0),
                NextValue(c2h_dat_rem,  0),
                NextValue(c2h_done_reg, 0),
                NextValue(c2h_err_reg,  0),
                If(~rd_has_pending,
                    NextValue(c2h_aborted, 0),
                    NextState("IDLE"),
                ).Else(
                    NextValue(c2h_aborted, 1),
                    NextState("ABORT_DRAIN"),
                ),
            ).Else(
                # Pipelined DRAM read command generator.
                self.dram_reader.sink.valid.eq(c2h_cmd_rem != 0),
                self.dram_reader.sink.address.eq(c2h_cmd_addr),
                self.dram_reader.sink.last.eq(c2h_cmd_rem == 1),
                If((c2h_cmd_rem != 0) & self.dram_reader.sink.ready,
                    NextValue(c2h_cmd_addr, c2h_cmd_addr + 1),
                    NextValue(c2h_cmd_rem,  c2h_cmd_rem - 1),
                ),

                # Pipelined DRAM read response -> PCIe C2H sink stream forwarder.
                self.c2h_source.valid.eq((c2h_dat_rem != 0) & self.dram_reader.source.valid),
                self.c2h_source.data.eq(self.dram_reader.source.data),
                self.c2h_source.first.eq(c2h_dat_first),
                self.c2h_source.last.eq(c2h_dat_rem == 1),
                self.dram_reader.source.ready.eq((c2h_dat_rem != 0) & self.c2h_source.ready),
                If((c2h_dat_rem != 0) & self.dram_reader.source.valid & self.c2h_source.ready,
                    NextValue(c2h_dat_first, 0),
                    NextValue(c2h_dat_rem,   c2h_dat_rem - 1),
                    If((c2h_dat_rem == 1) & c2h_cmd_done_now,
                        NextValue(c2h_done_reg, 1),
                        NextState("IDLE"),
                    ),
                ),
            ),
        )

        c2h_fsm.act("ABORT_DRAIN",
            If(~rd_has_pending,
                NextValue(c2h_aborted, 0),
                NextState("IDLE"),
            ),
        )


# Standard-AXI4 PCIe <-> VRAM DMA Bridge (`VRAMDMAAXIBridge`) -------------------------------------

class VRAMDMAAXIBridge(LiteXModule, AutoCSR):
    """High-bandwidth 128-bit standard AXI4 master VRAM DMA bridge for PCIe host DMA.

    Implements the exact same CSR bank/register/field layout and byte offsets as `VRAMDMABridge`
    (`h2c_base_lo`, `h2c_base_hi`, `h2c_length`, `h2c_ctrl`, `h2c_status`, `c2h_*`) while issuing
    standard AXI4 `INCR` full-width bursts instead of LiteDRAM native commands:

      - 128-bit (`16 B`) master data width by default, matching `LitePCIeDMA` stream width and the
        driver's 16-byte alignment contract. Use an external `AXIUpConverter` for wider memories.
      - 64-bit byte base + 32-bit length validation: beat alignment, non-zero length, `vram_bytes`
        capacity and internal address-space bounds are checked before any AXI transaction; invalid
        starts latch `status.err` while keeping `busy = 0` and no AXI channel activity.
      - Every burst is `INCR`, full-width (`size = 4`), `<= 256` beats, and independently split on
        4 KiB boundaries of the VRAM/AXI byte address (even when the host PCIe batch spans multiple
        VRAM pages).
      - H2C buffers host stream beats in a parameterized `h2c_fifo_depth` (default `fifo_depth`)
        FIFO and issues AW/W concurrently (robust against slaves accepting AW or W first); `done`
        asserts only after every W beat is accepted, the FIFO is empty, and every B response has
        completed.
      - C2H issues AR bursts with bounded outstanding beats, backpressures R through a parameterized
        `c2h_fifo_depth` (default `fifo_depth`) FIFO, streams `first`/`last`-framed data to the
        PCIe sink, and completes only after all R beats are consumed/sent and no reads remain in
        flight.
      - Synchronous-read BRAM FIFO mapping (`fifo_ram_style="auto"` default): when `fifo_ram_style`
        is `"auto"` and depth `>= 32`, or whenever `fifo_ram_style="block"`, each 128-bit stream
        FIFO uses `SyncFIFO(..., buffered=True)` (`SyncFIFOBuffered`, synchronous `async_read=False`
        read port) tagged with `(* ram_style = "block" *)` so synthesis maps to BRAM without
        degrading to distributed LUTRAM.
      - Abort stops new AW/AR/W bursts, safely terminates an already-committed write burst using
        zero-strobe beats, and drains all in-flight B/R responses before clearing `busy`.
      - Non-zero `RRESP`/`BRESP` latches `status.err`.
    """

    def __init__(
        self,
        m_axi                      = None,
        pcie_dma                   = None,
        *,
        data_width: int            = 128,
        address_width: int | None  = None,
        id_width: int              = 1,
        pcie_source                = None,
        pcie_sink                  = None,
        fifo_depth: int            = 32,
        h2c_fifo_depth: int | None = None,
        c2h_fifo_depth: int | None = None,
        fifo_ram_style: str        = "auto",
        vram_bytes: int            = 0,
    ):
        if isinstance(data_width, bool) or int(data_width) != 128:
            raise ValueError(
                f"VRAMDMAAXIBridge data_width ({data_width}) must be 128 (16-byte PCIe alignment contract)."
            )
        if m_axi is None:
            addr_limit_bits = 48 if address_width is None else int(address_width)
            if addr_limit_bits < 12 or addr_limit_bits > 64:
                raise ValueError(f"VRAMDMAAXIBridge address_width ({addr_limit_bits}) must be in [12..64].")
            if isinstance(id_width, bool) or int(id_width) < 1:
                raise ValueError(f"VRAMDMAAXIBridge id_width ({id_width}) must be >= 1.")
            m_axi = AXIInterface(
                data_width    = int(data_width),
                address_width = addr_limit_bits,
                addressing    = "byte",
                id_width      = int(id_width),
                version       = "axi4",
            )
        else:
            if not isinstance(m_axi, AXIInterface):
                raise TypeError("VRAMDMAAXIBridge requires an AXIInterface instance for m_axi.")
            if m_axi.version != "axi4":
                raise ValueError(f"VRAMDMAAXIBridge requires an AXI4 interface (got {m_axi.version!r}).")
            if m_axi.addressing != "byte":
                raise ValueError(f"VRAMDMAAXIBridge requires byte addressing (got {m_axi.addressing!r}).")
            if int(m_axi.data_width) != int(data_width):
                raise ValueError(
                    f"m_axi.data_width ({m_axi.data_width}) != VRAMDMAAXIBridge data_width ({data_width})."
                )
            if address_width is None:
                addr_limit_bits = int(m_axi.address_width)
            else:
                addr_limit_bits = int(address_width)
                if addr_limit_bits < 12 or addr_limit_bits > 64:
                    raise ValueError(f"VRAMDMAAXIBridge address_width ({addr_limit_bits}) must be in [12..64].")
                if int(m_axi.address_width) < addr_limit_bits:
                    raise ValueError(
                        f"m_axi.address_width ({m_axi.address_width}) < address_width ({addr_limit_bits})."
                    )
        if isinstance(fifo_depth, bool) or int(fifo_depth) <= 0:
            raise ValueError(f"fifo_depth ({fifo_depth}) must be > 0.")
        h2c_depth = int(fifo_depth) if h2c_fifo_depth is None else h2c_fifo_depth
        c2h_depth = int(fifo_depth) if c2h_fifo_depth is None else c2h_fifo_depth
        if isinstance(h2c_depth, bool) or int(h2c_depth) <= 0:
            raise ValueError(f"h2c_fifo_depth ({h2c_depth}) must be > 0.")
        if isinstance(c2h_depth, bool) or int(c2h_depth) <= 0:
            raise ValueError(f"c2h_fifo_depth ({c2h_depth}) must be > 0.")
        norm_fifo_ram_style = _normalize_fifo_ram_style(fifo_ram_style)
        if isinstance(vram_bytes, bool) or int(vram_bytes) < 0:
            raise ValueError(f"vram_bytes ({vram_bytes}) must be >= 0.")

        dw            = int(m_axi.data_width)
        phys_aw       = int(m_axi.address_width)
        beat_bytes    = dw // 8
        beat_shift    = log2_int(beat_bytes)
        fifo_depth    = int(fifo_depth)
        h2c_depth     = int(h2c_depth)
        c2h_depth     = int(c2h_depth)
        vram_bytes    = int(vram_bytes)

        if pcie_dma is not None:
            if hasattr(pcie_dma, "data_width") and int(pcie_dma.data_width) != dw:
                raise ValueError(
                    f"pcie_dma.data_width ({pcie_dma.data_width}) != AXI data_width ({dw})."
                )
            if pcie_source is None and hasattr(pcie_dma, "source"):
                pcie_source = pcie_dma.source
            if pcie_sink is None and hasattr(pcie_dma, "sink"):
                pcie_sink = pcie_dma.sink

        if pcie_source is not None and len(pcie_source.data) != dw:
            raise ValueError(f"pcie_source data width ({len(pcie_source.data)}) != AXI data_width ({dw}).")
        if pcie_sink is not None and len(pcie_sink.data) != dw:
            raise ValueError(f"pcie_sink data width ({len(pcie_sink.data)}) != AXI data_width ({dw}).")

        self.m_axi           = m_axi
        self.data_width      = dw
        self.beat_bytes      = beat_bytes
        self.vram_bytes      = vram_bytes
        self.address_width   = phys_aw
        self.addr_limit_bits = addr_limit_bits
        self.id_width        = int(m_axi.id_width)
        self.fifo_depth      = fifo_depth
        self.h2c_fifo_depth  = h2c_depth
        self.c2h_fifo_depth  = c2h_depth
        self.fifo_ram_style  = norm_fifo_ram_style

        # Internal stream endpoints (`h2c_sink`: PCIe -> VRAM, `c2h_source`: VRAM -> PCIe).
        self.h2c_sink   = stream.Endpoint(_dma_stream_layout(dw))
        self.c2h_source = stream.Endpoint(_dma_stream_layout(dw))
        self.pcie_source = pcie_source if pcie_source is not None else self.h2c_sink
        self.pcie_sink   = pcie_sink   if pcie_sink   is not None else self.c2h_source

        # H2C Control & Status CSRs (exact parity with `VRAMDMABridge`; 64-bit byte base + 32-bit length).
        self.h2c_base_lo = CSRStorage(
            32, reset=0,
            description="Low 32 bits of 64-bit H2C destination VRAM physical byte base address.",
        )
        self.h2c_base_hi = CSRStorage(
            32, reset=0,
            description="High 32 bits of 64-bit H2C destination VRAM physical byte base address.",
        )
        self.h2c_length = CSRStorage(
            32, reset=0,
            description="H2C transfer length in bytes (must be non-zero and beat-aligned).",
        )
        self.h2c_ctrl = CSRStorage(fields=[
            CSRField("start", offset=0, size=1, pulse=True, description="Pulse 1 to validate parameters and start H2C transfer."),
            CSRField("abort", offset=1, size=1, pulse=True, description="Pulse 1 to abort active H2C transfer, drain accepted DRAM writes, and clear status."),
        ])
        self.h2c_status = CSRStatus(fields=[
            CSRField("busy", offset=0, size=1, description="1 while H2C is transferring beats or draining the DRAM write FIFO."),
            CSRField("done", offset=1, size=1, description="1 when the last H2C transfer completed and DRAM write FIFO fully drained."),
            CSRField("err",  offset=2, size=1, description="1 if H2C `start` was rejected due to alignment, zero-length, or VRAM/address overflow."),
        ])

        # C2H Control & Status CSRs (exact parity with `VRAMDMABridge`).
        self.c2h_base_lo = CSRStorage(
            32, reset=0,
            description="Low 32 bits of 64-bit C2H source VRAM physical byte base address.",
        )
        self.c2h_base_hi = CSRStorage(
            32, reset=0,
            description="High 32 bits of 64-bit C2H source VRAM physical byte base address.",
        )
        self.c2h_length = CSRStorage(
            32, reset=0,
            description="C2H transfer length in bytes (must be non-zero and beat-aligned).",
        )
        self.c2h_ctrl = CSRStorage(fields=[
            CSRField("start", offset=0, size=1, pulse=True, description="Pulse 1 to validate parameters and start C2H transfer."),
            CSRField("abort", offset=1, size=1, pulse=True, description="Pulse 1 to abort active C2H transfer, drain in-flight DRAM reads, and clear status."),
        ])
        self.c2h_status = CSRStatus(fields=[
            CSRField("busy", offset=0, size=1, description="1 while C2H is issuing DRAM reads, forwarding payload beats, or draining aborted reads."),
            CSRField("done", offset=1, size=1, description="1 when all C2H DRAM read commands and PCIe sink payload beats have completed."),
            CSRField("err",  offset=2, size=1, description="1 if C2H `start` was rejected due to alignment, zero-length, or VRAM/address overflow."),
        ])

        # External PCIe stream wiring when `pcie_dma` or explicit endpoints were provided.
        if pcie_source is not None:
            self.comb += pcie_source.connect(self.h2c_sink)
        if pcie_sink is not None:
            self.comb += self.c2h_source.connect(pcie_sink)

        # Constant AXI4 Master Tie-Offs ------------------------------------------------------------
        self.comb += [
            m_axi.aw.burst.eq(0b01),
            m_axi.aw.size.eq(beat_shift),
            m_axi.aw.lock.eq(0),
            m_axi.aw.prot.eq(0),
            m_axi.aw.cache.eq(0),
            m_axi.aw.qos.eq(0),
            m_axi.aw.region.eq(0),
            m_axi.aw.id.eq(0),
            m_axi.aw.dest.eq(0),
            m_axi.aw.user.eq(0),
            m_axi.aw.first.eq(0),
            m_axi.aw.last.eq(0),

            m_axi.w.id.eq(0),
            m_axi.w.dest.eq(0),
            m_axi.w.user.eq(0),
            m_axi.w.first.eq(0),

            m_axi.ar.burst.eq(0b01),
            m_axi.ar.size.eq(beat_shift),
            m_axi.ar.lock.eq(0),
            m_axi.ar.prot.eq(0),
            m_axi.ar.cache.eq(0),
            m_axi.ar.qos.eq(0),
            m_axi.ar.region.eq(0),
            m_axi.ar.id.eq(0),
            m_axi.ar.dest.eq(0),
            m_axi.ar.user.eq(0),
            m_axi.ar.first.eq(0),
            m_axi.ar.last.eq(0),

            m_axi.b.ready.eq(1),
        ]

        # 64-Bit Byte Address Validation Helpers ---------------------------------------------------
        max_byte_bound = min(1 << addr_limit_bits, vram_bytes) if vram_bytes > 0 else (1 << addr_limit_bits)
        calc_bits      = max(66, phys_aw + 3, bits_for(max_byte_bound) + 2)
        limit_const    = Constant(max_byte_bound, calc_bits)
        full_strb      = Constant((1 << beat_bytes) - 1, beat_bytes)
        beats_4k_max   = 1 << (12 - beat_shift)

        # H2C address/length checks.
        h2c_base_bytes = Signal(64)
        h2c_base_ext   = Signal(calc_bits)
        h2c_end_ext    = Signal(calc_bits)
        h2c_cnt_beats  = Signal(32 - beat_shift)
        h2c_empty      = Signal()
        h2c_unaligned  = Signal()
        h2c_oob        = Signal()
        h2c_invalid    = Signal()

        self.comb += [
            h2c_base_bytes.eq(Cat(self.h2c_base_lo.storage, self.h2c_base_hi.storage)),
            h2c_base_ext.eq(h2c_base_bytes),
            h2c_end_ext.eq(h2c_base_ext + self.h2c_length.storage),
            h2c_cnt_beats.eq(self.h2c_length.storage[beat_shift:]),
            h2c_empty.eq(self.h2c_length.storage == 0),
            h2c_unaligned.eq(
                (h2c_base_bytes[:beat_shift] != 0) | (self.h2c_length.storage[:beat_shift] != 0)
            ),
            h2c_oob.eq((h2c_base_ext >= limit_const) | (h2c_end_ext > limit_const)),
            h2c_invalid.eq(h2c_empty | h2c_unaligned | h2c_oob),
        ]

        # C2H address/length checks.
        c2h_base_bytes = Signal(64)
        c2h_base_ext   = Signal(calc_bits)
        c2h_end_ext    = Signal(calc_bits)
        c2h_cnt_beats  = Signal(32 - beat_shift)
        c2h_empty      = Signal()
        c2h_unaligned  = Signal()
        c2h_oob        = Signal()
        c2h_invalid    = Signal()

        self.comb += [
            c2h_base_bytes.eq(Cat(self.c2h_base_lo.storage, self.c2h_base_hi.storage)),
            c2h_base_ext.eq(c2h_base_bytes),
            c2h_end_ext.eq(c2h_base_ext + self.c2h_length.storage),
            c2h_cnt_beats.eq(self.c2h_length.storage[beat_shift:]),
            c2h_empty.eq(self.c2h_length.storage == 0),
            c2h_unaligned.eq(
                (c2h_base_bytes[:beat_shift] != 0) | (self.c2h_length.storage[:beat_shift] != 0)
            ),
            c2h_oob.eq((c2h_base_ext >= limit_const) | (c2h_end_ext > limit_const)),
            c2h_invalid.eq(c2h_empty | c2h_unaligned | c2h_oob),
        ]

        # H2C Datapath & Strict Write-Drain FSM ----------------------------------------------------
        self.h2c_fifo, self.h2c_fifo_buffered, self.h2c_fifo_ram_style = _build_sync_stream_fifo(
            [("data", dw)], depth=h2c_depth, fifo_ram_style=norm_fifo_ram_style,
        )
        h2c_fifo = self.h2c_fifo

        h2c_done_reg      = Signal()
        h2c_err_reg       = Signal()
        h2c_aborting      = Signal()
        h2c_cur_addr      = Signal(calc_bits)
        h2c_rem_beats     = Signal(32 - beat_shift)
        h2c_in_rem_beats  = Signal(32 - beat_shift)
        h2c_aw_addr_reg   = Signal(phys_aw)
        h2c_aw_len_reg    = Signal(8)
        h2c_aw_pending    = Signal()
        h2c_burst_w_beats = Signal(9)
        h2c_w_buf_valid   = Signal()
        h2c_w_buf_data    = Signal(dw, reset_less=True)
        h2c_w_buf_strb    = Signal(beat_bytes, reset_less=True)
        h2c_w_buf_last    = Signal(reset_less=True)
        h2c_b_pending     = Signal(32)

        h2c_beats_to_4k    = Signal(12)
        h2c_burst_cap      = Signal(9)
        h2c_burst_beats    = Signal(9)
        h2c_abort_req      = Signal()
        h2c_stream_en      = Signal()
        h2c_in_fire        = Signal()
        h2c_aw_fire        = Signal()
        h2c_w_fire         = Signal()
        h2c_b_fire         = Signal()
        h2c_w_can_load     = Signal()
        h2c_w_load_fifo    = Signal()
        h2c_w_load_zero    = Signal()
        h2c_burst_done     = Signal()
        h2c_abort_drained  = Signal()
        h2c_start_valid    = Signal()
        h2c_err_clear      = Signal()
        h2c_err_set        = Signal()

        self.h2c_fsm = h2c_fsm = FSM(reset_state="IDLE")

        self.comb += [
            h2c_beats_to_4k.eq(Constant(beats_4k_max, 12) - h2c_cur_addr[beat_shift:12]),
            h2c_burst_cap.eq(Mux(h2c_beats_to_4k > 256, Constant(256, 9), h2c_beats_to_4k[:9])),
            h2c_burst_beats.eq(Mux(h2c_rem_beats > h2c_burst_cap, h2c_burst_cap, h2c_rem_beats[:9])),

            h2c_abort_req.eq(h2c_aborting | self.h2c_ctrl.fields.abort),
            h2c_start_valid.eq(
                h2c_fsm.ongoing("IDLE") & self.h2c_ctrl.fields.start &
                ~self.h2c_ctrl.fields.abort & ~h2c_invalid
            ),

            # H2C host stream -> input FIFO (only while active and below the transfer beat count).
            h2c_stream_en.eq(
                ~h2c_fsm.ongoing("IDLE") & ~h2c_fsm.ongoing("ABORT_DRAIN") &
                ~h2c_aborting & ~self.h2c_ctrl.fields.abort &
                (h2c_in_rem_beats != 0)
            ),
            h2c_fifo.sink.valid.eq(self.h2c_sink.valid & h2c_stream_en),
            h2c_fifo.sink.data.eq(self.h2c_sink.data),
            h2c_fifo.sink.first.eq(0),
            h2c_fifo.sink.last.eq(0),
            self.h2c_sink.ready.eq(h2c_fifo.sink.ready & h2c_stream_en),
            h2c_in_fire.eq(self.h2c_sink.valid & self.h2c_sink.ready),
            h2c_fifo.reset.eq(
                h2c_fsm.ongoing("IDLE") | h2c_aborting | self.h2c_ctrl.fields.abort
            ),

            # AXI write address channel.
            m_axi.aw.valid.eq(h2c_aw_pending),
            m_axi.aw.addr.eq(h2c_aw_addr_reg),
            m_axi.aw.len.eq(h2c_aw_len_reg),
            h2c_aw_fire.eq(m_axi.aw.valid & m_axi.aw.ready),
            h2c_b_fire.eq(m_axi.b.valid & m_axi.b.ready),

            # AXI write data channel (stable 1-beat output buffer; zero-strobe abort termination).
            h2c_w_fire.eq(m_axi.w.valid & m_axi.w.ready),
            h2c_w_can_load.eq(~h2c_w_buf_valid | h2c_w_fire),
            m_axi.w.valid.eq(h2c_w_buf_valid),
            m_axi.w.data.eq(h2c_w_buf_data),
            m_axi.w.strb.eq(h2c_w_buf_strb),
            m_axi.w.last.eq(h2c_w_buf_last),
            h2c_fifo.source.ready.eq(
                h2c_fsm.ongoing("ISSUE") & h2c_w_can_load &
                (h2c_burst_w_beats != 0) & ~h2c_abort_req
            ),
            h2c_w_load_fifo.eq(h2c_fifo.source.ready & h2c_fifo.source.valid),
            h2c_w_load_zero.eq(
                h2c_fsm.ongoing("ISSUE") & h2c_w_can_load &
                (h2c_burst_w_beats != 0) & h2c_abort_req
            ),

            h2c_burst_done.eq(~h2c_aw_pending & (h2c_burst_w_beats == 0) & ~h2c_w_buf_valid),
            h2c_abort_drained.eq(
                ~h2c_aw_pending & (h2c_burst_w_beats == 0) & ~h2c_w_buf_valid &
                (h2c_b_pending == 0)
            ),

            h2c_err_clear.eq(
                (h2c_fsm.ongoing("IDLE") & (
                    (self.h2c_ctrl.fields.start & ~h2c_invalid) | self.h2c_ctrl.fields.abort
                )) |
                (~h2c_fsm.ongoing("IDLE") & (self.h2c_ctrl.fields.abort | h2c_aborting))
            ),
            h2c_err_set.eq(
                (h2c_fsm.ongoing("IDLE") & self.h2c_ctrl.fields.start &
                 ~self.h2c_ctrl.fields.abort & h2c_invalid) |
                (~h2c_fsm.ongoing("IDLE") & ~self.h2c_ctrl.fields.abort & ~h2c_aborting &
                 h2c_b_fire & (m_axi.b.resp != 0))
            ),

            self.h2c_status.fields.busy.eq(~h2c_fsm.ongoing("IDLE")),
            self.h2c_status.fields.done.eq(h2c_done_reg),
            self.h2c_status.fields.err.eq(h2c_err_reg),
        ]

        self.sync += [
            If(h2c_start_valid,
                h2c_in_rem_beats.eq(h2c_cnt_beats),
            ).Elif(h2c_in_fire,
                h2c_in_rem_beats.eq(h2c_in_rem_beats - 1),
            ),
            If(h2c_aw_fire & (~h2c_b_fire | (h2c_b_pending == 0)),
                h2c_b_pending.eq(h2c_b_pending + 1),
            ).Elif(~h2c_aw_fire & h2c_b_fire & (h2c_b_pending != 0),
                h2c_b_pending.eq(h2c_b_pending - 1),
            ),
            If(h2c_err_clear,
                h2c_err_reg.eq(0),
            ).Elif(h2c_err_set,
                h2c_err_reg.eq(1),
            ),
        ]

        h2c_fsm.act("IDLE",
            NextValue(h2c_aborting, 0),
            If(self.h2c_ctrl.fields.abort,
                NextValue(h2c_done_reg, 0),
                NextValue(h2c_aw_pending, 0),
                NextValue(h2c_burst_w_beats, 0),
                NextValue(h2c_w_buf_valid, 0),
            ).Elif(self.h2c_ctrl.fields.start,
                NextValue(h2c_done_reg, 0),
                If(~h2c_invalid,
                    NextValue(h2c_cur_addr, h2c_base_ext),
                    NextValue(h2c_rem_beats, h2c_cnt_beats),
                    NextValue(h2c_aw_pending, 0),
                    NextValue(h2c_burst_w_beats, 0),
                    NextValue(h2c_w_buf_valid, 0),
                    NextState("PREP"),
                ),
            ),
        )

        h2c_fsm.act("PREP",
            If(h2c_abort_req,
                NextValue(h2c_aborting, 1),
                NextState("ABORT_DRAIN"),
            ).Else(
                NextValue(h2c_aw_addr_reg, h2c_cur_addr[:phys_aw]),
                NextValue(h2c_aw_len_reg, (h2c_burst_beats - 1)[:8]),
                NextValue(h2c_aw_pending, 1),
                NextValue(h2c_burst_w_beats, h2c_burst_beats),
                NextValue(h2c_w_buf_valid, 0),
                NextValue(h2c_cur_addr, h2c_cur_addr + (h2c_burst_beats << beat_shift)),
                NextValue(h2c_rem_beats, h2c_rem_beats - h2c_burst_beats),
                NextState("ISSUE"),
            ),
        )

        h2c_fsm.act("ISSUE",
            If(h2c_abort_req,
                NextValue(h2c_aborting, 1),
            ),
            If(h2c_aw_fire,
                NextValue(h2c_aw_pending, 0),
            ),
            If(h2c_w_load_fifo | h2c_w_load_zero,
                NextValue(h2c_w_buf_valid, 1),
                NextValue(h2c_w_buf_data, Mux(h2c_w_load_zero, 0, h2c_fifo.source.data)),
                NextValue(h2c_w_buf_strb, Mux(h2c_w_load_zero, 0, full_strb)),
                NextValue(h2c_w_buf_last, h2c_burst_w_beats == 1),
                NextValue(h2c_burst_w_beats, h2c_burst_w_beats - 1),
            ).Elif(h2c_w_fire,
                NextValue(h2c_w_buf_valid, 0),
            ),
            If(h2c_burst_done,
                If(h2c_abort_req,
                    NextState("ABORT_DRAIN"),
                ).Elif(h2c_rem_beats == 0,
                    NextState("WAIT_B"),
                ).Else(
                    NextState("PREP"),
                ),
            ),
        )

        h2c_fsm.act("WAIT_B",
            If(h2c_abort_req,
                NextValue(h2c_aborting, 1),
                NextValue(h2c_done_reg, 0),
                NextState("ABORT_DRAIN"),
            ).Elif((h2c_b_pending == 0) & ~h2c_fifo.source.valid & (h2c_fifo.level == 0),
                NextValue(h2c_done_reg, 1),
                NextState("IDLE"),
            ),
        )

        h2c_fsm.act("ABORT_DRAIN",
            If(h2c_abort_drained,
                NextValue(h2c_aborting, 0),
                NextValue(h2c_done_reg, 0),
                NextState("IDLE"),
            ),
        )

        # C2H Datapath & Bounded-Outstanding Read/Drain FSM ---------------------------------------
        self.c2h_fifo, self.c2h_fifo_buffered, self.c2h_fifo_ram_style = _build_sync_stream_fifo(
            [("data", dw)], depth=c2h_depth, fifo_ram_style=norm_fifo_ram_style,
        )
        c2h_fifo = self.c2h_fifo

        c2h_done_reg       = Signal()
        c2h_err_reg        = Signal()
        c2h_aborting       = Signal()
        c2h_cur_addr       = Signal(calc_bits)
        c2h_ar_rem_beats   = Signal(32 - beat_shift)
        c2h_out_rem_beats  = Signal(32 - beat_shift)
        c2h_out_first      = Signal()
        c2h_ar_addr_reg    = Signal(phys_aw)
        c2h_ar_len_reg     = Signal(8)
        c2h_ar_beats_reg   = Signal(9)
        c2h_ar_pending     = Signal()
        c2h_rd_inflight    = Signal(16)

        c2h_beats_to_4k   = Signal(12)
        c2h_burst_cap     = Signal(9)
        c2h_burst_beats   = Signal(9)
        c2h_abort_req     = Signal()
        c2h_drain_now     = Signal()
        c2h_r_normal      = Signal()
        c2h_ar_fire       = Signal()
        c2h_r_fire        = Signal()
        c2h_out_fire      = Signal()
        c2h_out_active    = Signal()
        c2h_complete      = Signal()
        c2h_start_valid   = Signal()
        c2h_ar_add        = Signal(16)
        c2h_r_sub         = Signal(16)
        c2h_err_clear     = Signal()
        c2h_err_set       = Signal()

        self.c2h_fsm = c2h_fsm = FSM(reset_state="IDLE")

        self.comb += [
            c2h_beats_to_4k.eq(Constant(beats_4k_max, 12) - c2h_cur_addr[beat_shift:12]),
            c2h_burst_cap.eq(Mux(c2h_beats_to_4k > 256, Constant(256, 9), c2h_beats_to_4k[:9])),
            c2h_burst_beats.eq(Mux(c2h_ar_rem_beats > c2h_burst_cap, c2h_burst_cap, c2h_ar_rem_beats[:9])),

            c2h_abort_req.eq(c2h_aborting | self.c2h_ctrl.fields.abort),
            c2h_start_valid.eq(
                c2h_fsm.ongoing("IDLE") & self.c2h_ctrl.fields.start &
                ~self.c2h_ctrl.fields.abort & ~c2h_invalid
            ),
            c2h_drain_now.eq(
                ~c2h_fsm.ongoing("IDLE") &
                (c2h_fsm.ongoing("ABORT_DRAIN") | c2h_aborting | self.c2h_ctrl.fields.abort)
            ),

            # AXI read address channel.
            m_axi.ar.valid.eq(c2h_ar_pending),
            m_axi.ar.addr.eq(c2h_ar_addr_reg),
            m_axi.ar.len.eq(c2h_ar_len_reg),
            c2h_ar_fire.eq(m_axi.ar.valid & m_axi.ar.ready),

            # AXI read data channel: FIFO sink normally, forced discard during abort/drain.
            c2h_r_normal.eq(c2h_fsm.ongoing("RUN") & ~c2h_drain_now & (c2h_rd_inflight != 0)),
            c2h_fifo.sink.valid.eq(m_axi.r.valid & c2h_r_normal),
            c2h_fifo.sink.data.eq(m_axi.r.data),
            c2h_fifo.sink.first.eq(0),
            c2h_fifo.sink.last.eq(0),
            m_axi.r.ready.eq(
                Mux(c2h_drain_now, 1, c2h_fifo.sink.ready & (c2h_rd_inflight != 0))
            ),
            c2h_r_fire.eq(m_axi.r.valid & m_axi.r.ready),
            c2h_fifo.reset.eq(c2h_fsm.ongoing("IDLE") | c2h_drain_now),

            # Stream output to PCIe C2H sink with first/last framing.
            c2h_out_active.eq(
                c2h_fsm.ongoing("RUN") & ~c2h_drain_now & (c2h_out_rem_beats != 0)
            ),
            self.c2h_source.valid.eq(c2h_fifo.source.valid & c2h_out_active),
            self.c2h_source.data.eq(c2h_fifo.source.data),
            self.c2h_source.first.eq(c2h_out_first),
            self.c2h_source.last.eq(c2h_out_rem_beats == 1),
            c2h_fifo.source.ready.eq(self.c2h_source.ready & c2h_out_active),
            c2h_out_fire.eq(self.c2h_source.valid & self.c2h_source.ready),

            c2h_ar_add.eq(Mux(c2h_ar_fire, c2h_ar_beats_reg, 0)),
            c2h_r_sub.eq(Mux(
                c2h_r_fire & ((c2h_rd_inflight != 0) | c2h_ar_fire),
                1, 0
            )),

            c2h_complete.eq(
                c2h_fsm.ongoing("RUN") & ~c2h_abort_req &
                ~c2h_ar_pending & (c2h_ar_rem_beats == 0) &
                (c2h_rd_inflight == 0) & (c2h_out_rem_beats == 0) &
                ~c2h_fifo.source.valid & (c2h_fifo.level == 0)
            ),

            c2h_err_clear.eq(
                (c2h_fsm.ongoing("IDLE") & (
                    (self.c2h_ctrl.fields.start & ~c2h_invalid) | self.c2h_ctrl.fields.abort
                )) |
                (~c2h_fsm.ongoing("IDLE") & (self.c2h_ctrl.fields.abort | c2h_aborting))
            ),
            c2h_err_set.eq(
                (c2h_fsm.ongoing("IDLE") & self.c2h_ctrl.fields.start &
                 ~self.c2h_ctrl.fields.abort & c2h_invalid) |
                (c2h_r_normal & c2h_r_fire & (m_axi.r.resp != 0))
            ),

            self.c2h_status.fields.busy.eq(~c2h_fsm.ongoing("IDLE")),
            self.c2h_status.fields.done.eq(c2h_done_reg),
            self.c2h_status.fields.err.eq(c2h_err_reg),
        ]

        self.sync += [
            If(c2h_start_valid,
                c2h_rd_inflight.eq(0),
            ).Else(
                c2h_rd_inflight.eq(c2h_rd_inflight + c2h_ar_add - c2h_r_sub),
            ),
            If(c2h_err_clear,
                c2h_err_reg.eq(0),
            ).Elif(c2h_err_set,
                c2h_err_reg.eq(1),
            ),
        ]

        c2h_fsm.act("IDLE",
            NextValue(c2h_aborting, 0),
            If(self.c2h_ctrl.fields.abort,
                NextValue(c2h_done_reg, 0),
                NextValue(c2h_ar_pending, 0),
                NextValue(c2h_out_first, 0),
                NextValue(c2h_out_rem_beats, 0),
            ).Elif(self.c2h_ctrl.fields.start,
                NextValue(c2h_done_reg, 0),
                If(~c2h_invalid,
                    NextValue(c2h_cur_addr, c2h_base_ext),
                    NextValue(c2h_ar_rem_beats, c2h_cnt_beats),
                    NextValue(c2h_out_rem_beats, c2h_cnt_beats),
                    NextValue(c2h_out_first, 1),
                    NextValue(c2h_ar_pending, 0),
                    NextState("RUN"),
                ),
            ),
        )

        c2h_fsm.act("RUN",
            If(c2h_ar_fire,
                NextValue(c2h_ar_pending, 0),
            ),
            If(c2h_out_fire,
                NextValue(c2h_out_first, 0),
                NextValue(c2h_out_rem_beats, c2h_out_rem_beats - 1),
            ),
            If(c2h_abort_req,
                NextValue(c2h_aborting, 1),
                NextValue(c2h_done_reg, 0),
                NextState("ABORT_DRAIN"),
            ).Elif(c2h_complete,
                NextValue(c2h_done_reg, 1),
                NextState("IDLE"),
            ).Else(
                If(~c2h_ar_pending & ~c2h_ar_fire &
                   (c2h_ar_rem_beats != 0) & (c2h_rd_inflight == 0),
                    NextValue(c2h_ar_addr_reg, c2h_cur_addr[:phys_aw]),
                    NextValue(c2h_ar_len_reg, (c2h_burst_beats - 1)[:8]),
                    NextValue(c2h_ar_beats_reg, c2h_burst_beats),
                    NextValue(c2h_ar_pending, 1),
                    NextValue(c2h_cur_addr, c2h_cur_addr + (c2h_burst_beats << beat_shift)),
                    NextValue(c2h_ar_rem_beats, c2h_ar_rem_beats - c2h_burst_beats),
                ),
            ),
        )

        c2h_fsm.act("ABORT_DRAIN",
            If(c2h_ar_fire,
                NextValue(c2h_ar_pending, 0),
            ),
            If(~c2h_ar_pending & (c2h_rd_inflight == 0),
                NextValue(c2h_aborting, 0),
                NextValue(c2h_done_reg, 0),
                NextState("IDLE"),
            ),
        )


# Level IRQ -> Single-Cycle PCIe MSI Pulse + W1C Re-Arm Adapter (`MSIPulseRearmAdapter`) -----------

class MSIPulseRearmAdapter(LiteXModule):
    """Convert active-high level `LiteNPUCore.irq` into storm-free 1-cycle `LitePCIeMSI` pulses.

    Behavior:
      1. Emits a 1-cycle `msi_pulse` on every `0 -> 1` rising edge of `level_irq`.
      2. Suppresses further pulses while `level_irq` remains continuously `1` without a `W1C`
         acknowledge, preventing PCIe MSI TLP storms on `LitePCIeMSI` (`msi.irqs`).
      3. `1` clock cycle after `w1c_ack_stb` (e.g. `irq_status.re` CSR write strobe), if `level_irq`
         is still `1` (concurrent new interrupt event or un-cleared second status bit), emits one
         fresh 1-cycle re-arm `msi_pulse` so zero interrupts are dropped.
      4. Optional `rearm_timeout_cycles > 0` safety fallback emits a 1-cycle re-arm pulse if
         `level_irq` stays `1` continuously for `rearm_timeout_cycles` without `w1c_ack_stb`.
    """

    def __init__(
        self,
        level_irq                 = None,
        w1c_ack_stb               = None,
        rearm_timeout_cycles: int = 0,
    ):
        if int(rearm_timeout_cycles) < 0:
            raise ValueError(f"rearm_timeout_cycles ({rearm_timeout_cycles}) must be >= 0.")

        self.rearm_timeout_cycles = int(rearm_timeout_cycles)
        self.level_irq            = Signal()
        self.w1c_ack_stb          = Signal()
        self.msi_pulse            = Signal()

        # # #

        if level_irq is not None:
            self.comb += self.level_irq.eq(level_irq)
        if w1c_ack_stb is not None:
            ack_sig = w1c_ack_stb.re if isinstance(w1c_ack_stb, CSRStatus) else w1c_ack_stb
            self.comb += self.w1c_ack_stb.eq(ack_sig)

        prev_level    = Signal()
        w1c_ack_d     = Signal()
        rising_pulse  = Signal()
        rearm_pulse   = Signal()
        timeout_pulse = Signal()

        self.comb += [
            rising_pulse.eq(self.level_irq & ~prev_level),
            rearm_pulse.eq(w1c_ack_d & self.level_irq),
            self.msi_pulse.eq(rising_pulse | rearm_pulse | timeout_pulse),
        ]

        self.sync += [
            prev_level.eq(self.level_irq),
            w1c_ack_d.eq(self.w1c_ack_stb),
        ]

        if self.rearm_timeout_cycles > 0:
            timeout_cnt = Signal(max=max(2, self.rearm_timeout_cycles))
            self.comb += timeout_pulse.eq(
                self.level_irq & ~rising_pulse & ~rearm_pulse & ~self.w1c_ack_stb &
                (timeout_cnt == (self.rearm_timeout_cycles - 1))
            )
            self.sync += [
                If(~self.level_irq | self.msi_pulse | self.w1c_ack_stb,
                    timeout_cnt.eq(0),
                ).Else(
                    timeout_cnt.eq(timeout_cnt + 1),
                ),
            ]
