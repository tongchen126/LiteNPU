#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Shared 2D DMA command helpers, stream mux primitives, and peer sub-engine multiplexer (Unit U4)."""

from migen import *

from litex.gen import *
from litex.soc.interconnect import stream

from litenpu.common import PHYS_ADDR_BITS


# Stream Layouts -----------------------------------------------------------------------------------

def make_dma_cmd_layout(phys_addr_bits: int = PHYS_ADDR_BITS) -> list[tuple[str, int]]:
    """Return a `TensorDMA` 2D command layout parameterized by `phys_addr_bits`."""
    return [
        ("base",       int(phys_addr_bits)),
        ("row_bytes",  32),
        ("num_rows",   16),
        ("row_stride", 32),
        ("onchip",     1),
    ]


DMA_CMD_LAYOUT = make_dma_cmd_layout(PHYS_ADDR_BITS)


# Reusable 2D DMA Command & Stream Mux Helpers -----------------------------------------------------

def drive_dma_cmd_2d(cmd, base, row_bytes, num_rows, row_stride, onchip=0) -> list:
    """Return Migen statements asserting `cmd.valid` with a 2D strided `TensorDMA` descriptor."""
    return [
        cmd.valid.eq(1),
        cmd.base.eq(base),
        cmd.row_bytes.eq(row_bytes),
        cmd.num_rows.eq(num_rows),
        cmd.row_stride.eq(row_stride),
        cmd.onchip.eq(onchip),
    ]


def drive_dma_cmd_1d(cmd, base, length_bytes, onchip=0) -> list:
    """Return Migen statements asserting `cmd.valid` for a contiguous 1-row `TensorDMA` burst."""
    return drive_dma_cmd_2d(cmd, base, length_bytes, 1, length_bytes, onchip=onchip)


def act_issue_dma_cmd(
    cmd,
    *,
    base,
    row_bytes,
    num_rows       = 1,
    row_stride     = None,
    onchip         = 0,
    dma_err        = None,
    err_state: str = "IDLE",
    on_ready       = (),
    extra_stmts    = (),
) -> list:
    """Build FSM state statements to issue a 1D/2D `TensorDMA` command and advance on `cmd.ready`.

    Preserves zero combinational `ready <- valid` loops: `cmd.valid` is driven unconditionally in
    the active FSM state, while `cmd.ready` only controls synchronous `NextState` / `NextValue`
    and registered flag updates.
    """
    stride = row_bytes if row_stride is None else row_stride
    if dma_err is not None:
        return [
            If(dma_err,
                NextState(err_state),
            ).Else(
                *drive_dma_cmd_2d(cmd, base, row_bytes, num_rows, stride, onchip=onchip),
                *extra_stmts,
                If(cmd.ready,
                    *on_ready,
                ),
            )
        ]
    return [
        *drive_dma_cmd_2d(cmd, base, row_bytes, num_rows, stride, onchip=onchip),
        *extra_stmts,
        If(cmd.ready, *on_ready),
    ]


def mux_dma_cmd_2to1(dst_cmd, sel_a, cmd_a, cmd_b) -> list:
    """Combinational 2-to-1 multiplexer for `DMA_CMD_LAYOUT` endpoints (`sel_a ? cmd_a : cmd_b`)."""
    return [
        dst_cmd.valid.eq(Mux(sel_a, cmd_a.valid, cmd_b.valid)),
        dst_cmd.first.eq(Mux(sel_a, cmd_a.first, cmd_b.first)),
        dst_cmd.last.eq(Mux(sel_a, cmd_a.last, cmd_b.last)),
        dst_cmd.base.eq(Mux(sel_a, cmd_a.base, cmd_b.base)),
        dst_cmd.row_bytes.eq(Mux(sel_a, cmd_a.row_bytes, cmd_b.row_bytes)),
        dst_cmd.num_rows.eq(Mux(sel_a, cmd_a.num_rows, cmd_b.num_rows)),
        dst_cmd.row_stride.eq(Mux(sel_a, cmd_a.row_stride, cmd_b.row_stride)),
        dst_cmd.onchip.eq(Mux(sel_a, cmd_a.onchip, cmd_b.onchip)),
        cmd_a.ready.eq(sel_a & dst_cmd.ready),
        cmd_b.ready.eq(~sel_a & dst_cmd.ready),
    ]


def mux_dma_cmd_3to1(dst_cmd, sel_a, cmd_a, sel_b, cmd_b, cmd_c) -> list:
    """Combinational priority 3-to-1 multiplexer for `DMA_CMD_LAYOUT` endpoints."""
    return [
        If(sel_a,
            dst_cmd.valid.eq(cmd_a.valid),
            dst_cmd.first.eq(cmd_a.first),
            dst_cmd.last.eq(cmd_a.last),
            dst_cmd.base.eq(cmd_a.base),
            dst_cmd.row_bytes.eq(cmd_a.row_bytes),
            dst_cmd.num_rows.eq(cmd_a.num_rows),
            dst_cmd.row_stride.eq(cmd_a.row_stride),
            dst_cmd.onchip.eq(cmd_a.onchip),
        ).Elif(sel_b,
            dst_cmd.valid.eq(cmd_b.valid),
            dst_cmd.first.eq(cmd_b.first),
            dst_cmd.last.eq(cmd_b.last),
            dst_cmd.base.eq(cmd_b.base),
            dst_cmd.row_bytes.eq(cmd_b.row_bytes),
            dst_cmd.num_rows.eq(cmd_b.num_rows),
            dst_cmd.row_stride.eq(cmd_b.row_stride),
            dst_cmd.onchip.eq(cmd_b.onchip),
        ).Else(
            dst_cmd.valid.eq(cmd_c.valid),
            dst_cmd.first.eq(cmd_c.first),
            dst_cmd.last.eq(cmd_c.last),
            dst_cmd.base.eq(cmd_c.base),
            dst_cmd.row_bytes.eq(cmd_c.row_bytes),
            dst_cmd.num_rows.eq(cmd_c.num_rows),
            dst_cmd.row_stride.eq(cmd_c.row_stride),
            dst_cmd.onchip.eq(cmd_c.onchip),
        ),
        cmd_a.ready.eq(sel_a & dst_cmd.ready),
        cmd_b.ready.eq(~sel_a & sel_b & dst_cmd.ready),
        cmd_c.ready.eq(~sel_a & ~sel_b & dst_cmd.ready),
    ]


def mux_dma_wr_data_2to1(dst_data, sel_a, data_a, data_b) -> list:
    """Combinational 2-to-1 multiplexer for `wr_data` stream endpoints (`sel_a ? data_a : data_b`)."""
    return [
        dst_data.valid.eq(Mux(sel_a, data_a.valid, data_b.valid)),
        dst_data.first.eq(Mux(sel_a, data_a.first, data_b.first)),
        dst_data.last.eq(Mux(sel_a, data_a.last, data_b.last)),
        dst_data.data.eq(Mux(sel_a, data_a.data, data_b.data)),
        data_a.ready.eq(sel_a & dst_data.ready),
        data_b.ready.eq(~sel_a & dst_data.ready),
    ]


# Internal Peer Sub-Engine DMA Stream Multiplexer --------------------------------------------------

class DMAStreamMux(LiteXModule):
    """Registered `N`-to-`1` multiplexer for mutually-exclusive internal `TileEngine` DMA clients.

    Routes `n_clients` internal DMA stream quartets (`client 0` = main matrix datapath,
    `client 1..N-1` = optional peer streaming sub-engines such as `PointwiseEngine`,
    `DMA2DOpEngine`, and `NormReduceEngine`) onto `TileEngine`'s single external
    `(rd_cmd, rd_data, wr_cmd, wr_data)` interface.

    Timing & Vivado `xsim` Discipline:
      - Stream selection is driven strictly by a synchronous register `sel_reg` (`self.sel`),
        latched via `(sel_we, sel_next)` on the `IDLE -> BUSY` `start_tile` transition before any
        client asserts `rd_cmd.valid`, `rd_data.ready`, `wr_cmd.valid`, or `wr_data.valid`.
      - Contains zero Migen `FSM` instances and zero combinational `ready <- valid` paths, avoiding
        both combinational loops and merged-FSM `always @(*)` delta-cycle re-triggering in `xsim`.
      - When `n_clients == 1` (e.g. `CORE_BASE`), degenerates to direct wire connections (`0` LUTs).
    """
    def __init__(
        self,
        dma_bus_width:  int = 128,
        n_clients:      int = 2,
        phys_addr_bits: int = PHYS_ADDR_BITS,
    ):
        if dma_bus_width not in (32, 64, 128, 256):
            raise ValueError(f"dma_bus_width ({dma_bus_width}) must be 32, 64, 128, or 256.")
        if n_clients < 1:
            raise ValueError(f"n_clients ({n_clients}) must be >= 1.")

        self.dma_bus_width = dma_bus_width
        self.n_clients     = n_clients
        sel_bits           = max(1, bits_for(max(1, n_clients - 1)))
        cmd_layout         = make_dma_cmd_layout(phys_addr_bits)

        # Registered client selector (`sel` reflects active latched client index in `[0..n_clients-1]`).
        self.sel_we   = Signal()
        self.sel_next = Signal(sel_bits)
        self.sel      = Signal(sel_bits)
        # Immediate abort/reset gate (defaults to 0 when unconnected -> 0 LUT overhead).
        # Halts new command/write issuance and blocks residual read beats on the abort cycle.
        self.abort    = Signal()

        # Client-facing DMA stream endpoints (`0 .. n_clients - 1`).
        self.client_rd_cmds  = [
            stream.Endpoint(cmd_layout, name=f"c{i}_rd_cmd") for i in range(n_clients)
        ]
        self.client_rd_datas = [
            stream.Endpoint([("data", dma_bus_width)], name=f"c{i}_rd_data") for i in range(n_clients)
        ]
        self.client_wr_cmds  = [
            stream.Endpoint(cmd_layout, name=f"c{i}_wr_cmd") for i in range(n_clients)
        ]
        self.client_wr_datas = [
            stream.Endpoint([("data", dma_bus_width)], name=f"c{i}_wr_data") for i in range(n_clients)
        ]

        # External TensorDMA-facing stream endpoints.
        self.rd_cmd  = stream.Endpoint(cmd_layout)
        self.rd_data = stream.Endpoint([("data", dma_bus_width)])
        self.wr_cmd  = stream.Endpoint(cmd_layout)
        self.wr_data = stream.Endpoint([("data", dma_bus_width)])

        # # #

        sel_reg = Signal(sel_bits)
        sel_reg.attr.add(("max_fanout", "32"))
        self.sync += [
            If(self.abort,
                sel_reg.eq(0),
            ).Elif(self.sel_we,
                sel_reg.eq(self.sel_next),
            ),
        ]
        self.comb += self.sel.eq(sel_reg)

        if n_clients == 1:
            c0_rc = self.client_rd_cmds[0]
            c0_rd = self.client_rd_datas[0]
            c0_wc = self.client_wr_cmds[0]
            c0_wd = self.client_wr_datas[0]
            self.comb += [
                self.rd_cmd.valid.eq(c0_rc.valid & ~self.abort),
                self.rd_cmd.first.eq(c0_rc.first),
                self.rd_cmd.last.eq(c0_rc.last),
                self.rd_cmd.base.eq(c0_rc.base),
                self.rd_cmd.row_bytes.eq(c0_rc.row_bytes),
                self.rd_cmd.num_rows.eq(c0_rc.num_rows),
                self.rd_cmd.row_stride.eq(c0_rc.row_stride),
                self.rd_cmd.onchip.eq(c0_rc.onchip),
                c0_rc.ready.eq(self.rd_cmd.ready & ~self.abort),

                c0_rd.valid.eq(self.rd_data.valid & ~self.abort),
                c0_rd.first.eq(self.rd_data.first),
                c0_rd.last.eq(self.rd_data.last),
                c0_rd.data.eq(self.rd_data.data),
                self.rd_data.ready.eq(c0_rd.ready & ~self.abort),

                self.wr_cmd.valid.eq(c0_wc.valid & ~self.abort),
                self.wr_cmd.first.eq(c0_wc.first),
                self.wr_cmd.last.eq(c0_wc.last),
                self.wr_cmd.base.eq(c0_wc.base),
                self.wr_cmd.row_bytes.eq(c0_wc.row_bytes),
                self.wr_cmd.num_rows.eq(c0_wc.num_rows),
                self.wr_cmd.row_stride.eq(c0_wc.row_stride),
                self.wr_cmd.onchip.eq(c0_wc.onchip),
                c0_wc.ready.eq(self.wr_cmd.ready & ~self.abort),

                self.wr_data.valid.eq(c0_wd.valid & ~self.abort),
                self.wr_data.first.eq(c0_wd.first),
                self.wr_data.last.eq(c0_wd.last),
                self.wr_data.data.eq(c0_wd.data),
                c0_wd.ready.eq(self.wr_data.ready & ~self.abort),
            ]
        else:
            rd_cmd_cases  = {}
            rd_rdy_cases  = {}
            wr_cmd_cases  = {}
            wr_data_cases = {}

            for idx in range(n_clients):
                c_rc = self.client_rd_cmds[idx]
                c_rd = self.client_rd_datas[idx]
                c_wc = self.client_wr_cmds[idx]
                c_wd = self.client_wr_datas[idx]
                hit  = Signal(name=f"mux_sel_hit{idx}")

                self.comb += [
                    hit.eq((sel_reg == idx) & ~self.abort),
                    c_rc.ready.eq(hit & self.rd_cmd.ready),
                    c_rd.valid.eq(hit & self.rd_data.valid),
                    c_rd.first.eq(self.rd_data.first),
                    c_rd.last.eq(self.rd_data.last),
                    c_rd.data.eq(self.rd_data.data),
                    c_wc.ready.eq(hit & self.wr_cmd.ready),
                    c_wd.ready.eq(hit & self.wr_data.ready),
                ]

                rd_cmd_cases[idx] = [
                    self.rd_cmd.valid.eq(c_rc.valid & ~self.abort),
                    self.rd_cmd.first.eq(c_rc.first),
                    self.rd_cmd.last.eq(c_rc.last),
                    self.rd_cmd.base.eq(c_rc.base),
                    self.rd_cmd.row_bytes.eq(c_rc.row_bytes),
                    self.rd_cmd.num_rows.eq(c_rc.num_rows),
                    self.rd_cmd.row_stride.eq(c_rc.row_stride),
                    self.rd_cmd.onchip.eq(c_rc.onchip),
                ]
                rd_rdy_cases[idx] = [
                    self.rd_data.ready.eq(c_rd.ready & ~self.abort),
                ]
                wr_cmd_cases[idx] = [
                    self.wr_cmd.valid.eq(c_wc.valid & ~self.abort),
                    self.wr_cmd.first.eq(c_wc.first),
                    self.wr_cmd.last.eq(c_wc.last),
                    self.wr_cmd.base.eq(c_wc.base),
                    self.wr_cmd.row_bytes.eq(c_wc.row_bytes),
                    self.wr_cmd.num_rows.eq(c_wc.num_rows),
                    self.wr_cmd.row_stride.eq(c_wc.row_stride),
                    self.wr_cmd.onchip.eq(c_wc.onchip),
                ]
                wr_data_cases[idx] = [
                    self.wr_data.valid.eq(c_wd.valid & ~self.abort),
                    self.wr_data.first.eq(c_wd.first),
                    self.wr_data.last.eq(c_wd.last),
                    self.wr_data.data.eq(c_wd.data),
                ]

            rd_cmd_cases["default"] = [
                self.rd_cmd.valid.eq(0),
                self.rd_cmd.first.eq(0),
                self.rd_cmd.last.eq(0),
                self.rd_cmd.base.eq(0),
                self.rd_cmd.row_bytes.eq(0),
                self.rd_cmd.num_rows.eq(0),
                self.rd_cmd.row_stride.eq(0),
                self.rd_cmd.onchip.eq(0),
            ]
            rd_rdy_cases["default"] = [
                self.rd_data.ready.eq(0),
            ]
            wr_cmd_cases["default"] = [
                self.wr_cmd.valid.eq(0),
                self.wr_cmd.first.eq(0),
                self.wr_cmd.last.eq(0),
                self.wr_cmd.base.eq(0),
                self.wr_cmd.row_bytes.eq(0),
                self.wr_cmd.num_rows.eq(0),
                self.wr_cmd.row_stride.eq(0),
                self.wr_cmd.onchip.eq(0),
            ]
            wr_data_cases["default"] = [
                self.wr_data.valid.eq(0),
                self.wr_data.first.eq(0),
                self.wr_data.last.eq(0),
                self.wr_data.data.eq(0),
            ]

            self.comb += [
                Case(sel_reg, rd_cmd_cases),
                Case(sel_reg, rd_rdy_cases),
                Case(sel_reg, wr_cmd_cases),
                Case(sel_reg, wr_data_cases),
            ]

    def connect_client(self, idx: int, rd_cmd, rd_data, wr_cmd, wr_data) -> list:
        """Connect client `idx`'s `(rd_cmd, rd_data, wr_cmd, wr_data)` stream quartet to this mux."""
        if idx < 0 or idx >= self.n_clients:
            raise IndexError(f"Client index {idx} out of range for n_clients={self.n_clients}.")
        return [
            rd_cmd.connect(self.client_rd_cmds[idx]),
            self.client_rd_datas[idx].connect(rd_data),
            wr_cmd.connect(self.client_wr_cmds[idx]),
            wr_data.connect(self.client_wr_datas[idx]),
        ]

    def connect_subengine(self, idx: int, subengine) -> list:
        """Connect a peer streaming sub-engine exposing `rd_cmd / rd_data / wr_cmd / wr_data`."""
        return self.connect_client(
            idx,
            subengine.rd_cmd,
            subengine.rd_data,
            subengine.wr_cmd,
            subengine.wr_data,
        )
