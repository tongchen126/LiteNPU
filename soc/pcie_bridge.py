#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""64-bit PCIe <-> LiteDRAM NativePort DMA Bridge and Level-to-MSI Pulse Re-Arm Adapter (Phase 1D-2.1)."""

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream
from litex.soc.interconnect.csr import *

from litedram.common import LiteDRAMNativePort
from litedram.frontend.dma import LiteDRAMDMAReader, LiteDRAMDMAWriter


# Helpers ------------------------------------------------------------------------------------------

def _dma_stream_layout(data_width: int):
    return stream.EndpointDescription([("data", int(data_width))])


def _is_power_of_two(val: int) -> bool:
    return val > 0 and (val & (val - 1)) == 0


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


# Level IRQ -> Single-Cycle PCIe MSI Pulse + W1C Re-Arm Adapter (`MSIPulseRearmAdapter`) -----------

class MSIPulseRearmAdapter(LiteXModule):
    """Convert active-high level `LiteXNNCore.irq` into storm-free 1-cycle `LitePCIeMSI` pulses.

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
