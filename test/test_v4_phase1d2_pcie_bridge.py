#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteXNN v4 Phase 1D-2 64-Bit `VRAMDMABridge`, `MSIPulseRearmAdapter` (`xsim`) & PCIe Target Verification."""

from __future__ import annotations

import csv
import os
from pathlib import Path
import subprocess
import sys
import unittest

from migen import ClockDomain, Signal
from migen.fhdl import verilog
from litex.build.generic_platform import GenericPlatform
from litex.soc.integration.export import get_csr_csv
from litex.soc.integration.soc_core import SoCCore
from litex.soc.interconnect import wishbone
from litedram.common import LiteDRAMNativePort

from litexnn.soc.pcie_bridge import MSIPulseRearmAdapter, VRAMDMABridge
from test.harness import VIVADO_BIN, is_vivado_xsim_available

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TARGET_PY = _REPO_ROOT / "targets" / "xc7k70t_litexnn_pcie.py"
_RELOAD_SH = _REPO_ROOT / "deploy" / "pcie_reload.sh"
_WORK_DIR  = Path("/tmp/opencode/litexnn/m9_pcie_bridge_test")


def _parse_csr_csv_text(text: str) -> tuple[dict[str, int], dict[str, str], dict[str, int]]:
    regs: dict[str, int] = {}
    consts: dict[str, str] = {}
    regions: dict[str, int] = {}
    for row in csv.reader(text.splitlines()):
        if not row or row[0].startswith("#"):
            continue
        if row[0] == "csr_register":
            regs[row[1]] = int(row[2], 0)
        elif row[0] == "constant":
            consts[row[1]] = row[2]
        elif row[0] == "csr_base":
            regions[row[1]] = int(row[2], 0)
    return regs, consts, regions


class _PCIeBridgeXSimSoC(SoCCore):
    """Compact 128-bit `VRAMDMABridge` (30-bit word addr = 16 GiB) + `MSIPulseRearmAdapter` wrapper."""

    csr_map = {"vram_dma": 0, "ctrl": 1}

    def __init__(self) -> None:
        self.cd_sys = ClockDomain("sys")
        SoCCore.__init__(
            self,
            GenericPlatform("sim", [], []),
            clk_freq                 = int(100e6),
            cpu_type                 = None,
            csr_data_width           = 32,
            integrated_sram_size     = 0,
            integrated_main_ram_size = 0,
            with_uart                = False,
            with_timer               = False,
        )
        self.wr_port = LiteDRAMNativePort(mode="write", address_width=30, data_width=128)
        self.rd_port = LiteDRAMNativePort(mode="read",  address_width=30, data_width=128)
        self.vram_dma = VRAMDMABridge(
            wr_port    = self.wr_port,
            rd_port    = self.rd_port,
            fifo_depth = 32,
            vram_bytes = 16 * (1024 ** 3),
        )
        self.msi_adapter = MSIPulseRearmAdapter(rearm_timeout_cycles=0)
        self.host_wb = wishbone.Interface(
            data_width    = self.bus.data_width,
            address_width = self.bus.address_width,
            addressing    = self.bus.addressing,
        )
        self.bus.add_master(name="hw_host", master=self.host_wb)

        wb_adr, wb_dat_w, wb_dat_r = (
            Signal(32, name_override="wb_adr"),
            Signal(32, name_override="wb_dat_w"),
            Signal(32, name_override="wb_dat_r"),
        )
        wb_sel = Signal(4, name_override="wb_sel")
        wb_cyc, wb_stb, wb_we, wb_ack = (
            Signal(name_override="wb_cyc"), Signal(name_override="wb_stb"),
            Signal(name_override="wb_we"),  Signal(name_override="wb_ack"),
        )
        h2c_valid, h2c_ready, h2c_data = (
            Signal(name_override="h2c_valid"), Signal(name_override="h2c_ready"),
            Signal(128, name_override="h2c_data"),
        )
        c2h_valid, c2h_ready, c2h_data, c2h_first, c2h_last = (
            Signal(name_override="c2h_valid"), Signal(name_override="c2h_ready"),
            Signal(128, name_override="c2h_data"), Signal(name_override="c2h_first"),
            Signal(name_override="c2h_last"),
        )
        wr_cmd_valid, wr_cmd_ready, wr_cmd_we, wr_cmd_addr = (
            Signal(name_override="wr_cmd_valid"), Signal(name_override="wr_cmd_ready"),
            Signal(name_override="wr_cmd_we"),    Signal(30, name_override="wr_cmd_addr"),
        )
        wr_wdata_valid, wr_wdata_ready, wr_wdata_we, wr_wdata_data = (
            Signal(name_override="wr_wdata_valid"), Signal(name_override="wr_wdata_ready"),
            Signal(16, name_override="wr_wdata_we"), Signal(128, name_override="wr_wdata_data"),
        )
        rd_cmd_valid, rd_cmd_ready, rd_cmd_we, rd_cmd_addr = (
            Signal(name_override="rd_cmd_valid"), Signal(name_override="rd_cmd_ready"),
            Signal(name_override="rd_cmd_we"),    Signal(30, name_override="rd_cmd_addr"),
        )
        rd_rdata_valid, rd_rdata_ready, rd_rdata_data = (
            Signal(name_override="rd_rdata_valid"), Signal(name_override="rd_rdata_ready"),
            Signal(128, name_override="rd_rdata_data"),
        )
        h2c_busy, h2c_done, h2c_err, c2h_busy, c2h_done, c2h_err = (
            Signal(name_override="h2c_busy"), Signal(name_override="h2c_done"), Signal(name_override="h2c_err"),
            Signal(name_override="c2h_busy"), Signal(name_override="c2h_done"), Signal(name_override="c2h_err"),
        )
        msi_level_irq, msi_w1c_ack_stb, msi_pulse = (
            Signal(name_override="msi_level_irq"),
            Signal(name_override="msi_w1c_ack_stb"),
            Signal(name_override="msi_pulse"),
        )

        self.comb += [
            self.host_wb.adr.eq(wb_adr[:len(self.host_wb.adr)]),
            self.host_wb.dat_w.eq(wb_dat_w), wb_dat_r.eq(self.host_wb.dat_r),
            self.host_wb.sel.eq(wb_sel), self.host_wb.cyc.eq(wb_cyc),
            self.host_wb.stb.eq(wb_stb), self.host_wb.we.eq(wb_we), wb_ack.eq(self.host_wb.ack),
            self.vram_dma.h2c_sink.valid.eq(h2c_valid), self.vram_dma.h2c_sink.data.eq(h2c_data),
            h2c_ready.eq(self.vram_dma.h2c_sink.ready),
            c2h_valid.eq(self.vram_dma.c2h_source.valid), c2h_data.eq(self.vram_dma.c2h_source.data),
            c2h_first.eq(self.vram_dma.c2h_source.first), c2h_last.eq(self.vram_dma.c2h_source.last),
            self.vram_dma.c2h_source.ready.eq(c2h_ready),
            wr_cmd_valid.eq(self.wr_port.cmd.valid), self.wr_port.cmd.ready.eq(wr_cmd_ready),
            wr_cmd_we.eq(self.wr_port.cmd.we), wr_cmd_addr.eq(self.wr_port.cmd.addr),
            wr_wdata_valid.eq(self.wr_port.wdata.valid), self.wr_port.wdata.ready.eq(wr_wdata_ready),
            wr_wdata_we.eq(self.wr_port.wdata.we), wr_wdata_data.eq(self.wr_port.wdata.data),
            rd_cmd_valid.eq(self.rd_port.cmd.valid), self.rd_port.cmd.ready.eq(rd_cmd_ready),
            rd_cmd_we.eq(self.rd_port.cmd.we), rd_cmd_addr.eq(self.rd_port.cmd.addr),
            self.rd_port.rdata.valid.eq(rd_rdata_valid), rd_rdata_ready.eq(self.rd_port.rdata.ready),
            self.rd_port.rdata.data.eq(rd_rdata_data),
            h2c_busy.eq(self.vram_dma.h2c_status.fields.busy), h2c_done.eq(self.vram_dma.h2c_status.fields.done),
            h2c_err.eq(self.vram_dma.h2c_status.fields.err), c2h_busy.eq(self.vram_dma.c2h_status.fields.busy),
            c2h_done.eq(self.vram_dma.c2h_status.fields.done), c2h_err.eq(self.vram_dma.c2h_status.fields.err),
            self.msi_adapter.level_irq.eq(msi_level_irq), self.msi_adapter.w1c_ack_stb.eq(msi_w1c_ack_stb),
            msi_pulse.eq(self.msi_adapter.msi_pulse),
        ]
        self.io_ports = {
            self.cd_sys.clk, self.cd_sys.rst,
            wb_adr, wb_dat_w, wb_dat_r, wb_sel, wb_cyc, wb_stb, wb_we, wb_ack,
            h2c_valid, h2c_ready, h2c_data, c2h_valid, c2h_ready, c2h_data, c2h_first, c2h_last,
            wr_cmd_valid, wr_cmd_ready, wr_cmd_we, wr_cmd_addr,
            wr_wdata_valid, wr_wdata_ready, wr_wdata_we, wr_wdata_data,
            rd_cmd_valid, rd_cmd_ready, rd_cmd_we, rd_cmd_addr,
            rd_rdata_valid, rd_rdata_ready, rd_rdata_data,
            h2c_busy, h2c_done, h2c_err, c2h_busy, c2h_done, c2h_err,
            msi_level_irq, msi_w1c_ack_stb, msi_pulse,
        }


_SV_TB_TEMPLATE = r"""
`timescale 1ns / 1ps
module tb_pcie_bridge;
    reg sys_clk = 1'b0;
    always #5 sys_clk = ~sys_clk;
    reg sys_rst = 1'b1;

    reg  [31:0] wb_adr = 32'd0, wb_dat_w = 32'd0;
    wire [31:0] wb_dat_r;
    reg   [3:0] wb_sel = 4'hF;
    reg         wb_cyc = 1'b0, wb_stb = 1'b0, wb_we = 1'b0;
    wire        wb_ack;

    reg          h2c_valid = 1'b0;
    wire         h2c_ready;
    reg  [127:0] h2c_data  = 128'd0;
    wire         c2h_valid, c2h_first, c2h_last;
    reg          c2h_ready = 1'b0;
    wire [127:0] c2h_data;

    wire         wr_cmd_valid, wr_cmd_we, wr_wdata_valid;
    wire  [29:0] wr_cmd_addr;
    wire  [15:0] wr_wdata_we;
    wire [127:0] wr_wdata_data;
    wire         wr_cmd_ready, wr_wdata_ready;

    wire         rd_cmd_valid, rd_cmd_we, rd_rdata_ready;
    wire  [29:0] rd_cmd_addr;
    wire         rd_cmd_ready;
    reg          rd_rdata_valid = 1'b0;
    reg  [127:0] rd_rdata_data  = 128'd0;

    wire h2c_busy, h2c_done, h2c_err, c2h_busy, c2h_done, c2h_err;
    reg  msi_level_irq = 1'b0, msi_w1c_ack_stb = 1'b0;
    wire msi_pulse;

    pcie_bridge_dut dut (.*);

    // 16 GiB Sparse Associative-Array LiteDRAMNativePort Slave BFM (30-bit 128b-word index)
    logic [127:0] vram [int unsigned];
    int unsigned  wr_addr_q[$], rd_addr_q[$];
    int unsigned  wr_cmd_cnt = 0, rd_cmd_cnt = 0;
    reg    [15:0] wr_pending_cnt = 16'd0;
    reg           wr_backpressure = 1'b0;

    assign wr_cmd_ready   = 1'b1;
    assign rd_cmd_ready   = 1'b1;
    assign wr_wdata_ready = (!wr_backpressure) && (wr_pending_cnt != 16'd0);

    always @(posedge sys_clk) begin
        if (sys_rst) begin
            wr_addr_q.delete(); rd_addr_q.delete();
            wr_pending_cnt <= 16'd0;
            rd_rdata_valid <= 1'b0; rd_rdata_data <= 128'd0;
        end else begin
            bit push_wr;
            bit pop_wr;
            push_wr = (wr_cmd_valid && wr_cmd_ready && wr_cmd_we);
            pop_wr  = (wr_wdata_valid && wr_wdata_ready);
            if (push_wr && !pop_wr)
                wr_pending_cnt <= wr_pending_cnt + 16'd1;
            else if (!push_wr && pop_wr)
                wr_pending_cnt <= wr_pending_cnt - 16'd1;

            if (push_wr) begin
                wr_addr_q.push_back(int'(wr_cmd_addr));
                wr_cmd_cnt <= wr_cmd_cnt + 1;
            end
            if (pop_wr) begin
                int unsigned widx = wr_addr_q.pop_front();
                logic [127:0] cur = vram.exists(widx) ? vram[widx] : 128'd0;
                for (int b = 0; b < 16; b++)
                    if (wr_wdata_we[b]) cur[b*8 +: 8] = wr_wdata_data[b*8 +: 8];
                vram[widx] = cur;
            end
            if ((wr_addr_q.size() > 0) || (wr_wdata_valid && !wr_wdata_ready)) begin
                if (h2c_done !== 1'b0)
                    $fatal(1, "Premature h2c_done=1 while %0d DRAM writes still pending!", wr_addr_q.size());
            end
            if (!rd_rdata_valid || rd_rdata_ready) begin
                if (rd_addr_q.size() > 0) begin
                    int unsigned ridx = rd_addr_q.pop_front();
                    rd_rdata_valid <= 1'b1;
                    rd_rdata_data  <= vram.exists(ridx) ? vram[ridx] : 128'hDEAD_BEEF_0000_0000_0000_0000_0000_0000;
                end else begin
                    rd_rdata_valid <= 1'b0;
                end
            end
            if (rd_cmd_valid && rd_cmd_ready && !rd_cmd_we) begin
                rd_addr_q.push_back(int'(rd_cmd_addr));
                rd_cmd_cnt <= rd_cmd_cnt + 1;
            end
        end
    end

    function automatic [127:0] gen_beat(input [31:0] tag, input int idx);
        gen_beat = {tag, 32'(idx), ~tag, 32'(idx * 32'h0101_0101 + 32'hA5A5_5A5A)};
    endfunction

    task automatic wb_write(input [31:0] adr, input [31:0] dat);
        @(posedge sys_clk);
        wb_adr <= adr; wb_dat_w <= dat; wb_we <= 1'b1; wb_cyc <= 1'b1; wb_stb <= 1'b1;
        do @(posedge sys_clk); while (!wb_ack);
        wb_cyc <= 1'b0; wb_stb <= 1'b0; wb_we <= 1'b0;
    endtask

    task automatic wb_read(input [31:0] adr, output [31:0] dat);
        @(posedge sys_clk);
        wb_adr <= adr; wb_we <= 1'b0; wb_cyc <= 1'b1; wb_stb <= 1'b1;
        do @(posedge sys_clk); while (!wb_ack);
        dat = wb_dat_r;
        wb_cyc <= 1'b0; wb_stb <= 1'b0;
    endtask

    task automatic send_h2c_beats(input [31:0] tag, input int nbeats);
        for (int i = 0; i < nbeats; i++) begin
            @(posedge sys_clk);
            h2c_valid <= 1'b1; h2c_data <= gen_beat(tag, i);
            do @(posedge sys_clk); while (!h2c_ready);
            h2c_valid <= 1'b0;
        end
    endtask

    task automatic recv_and_check_c2h(input [31:0] tag, input int nbeats);
        int got = 0, guard = 0;
        c2h_ready <= 1'b1;
        while (got < nbeats) begin
            @(posedge sys_clk);
            guard++;
            if (guard > 4000) $fatal(1, "Timeout in C2H receive at beat %0d/%0d", got, nbeats);
            if (c2h_valid && c2h_ready) begin
                if (c2h_data !== gen_beat(tag, got))
                    $fatal(1, "C2H payload mismatch beat %0d: got %032x exp %032x", got, c2h_data, gen_beat(tag, got));
                if (c2h_first !== (got == 0) || c2h_last !== (got == nbeats - 1))
                    $fatal(1, "C2H framing mismatch beat %0d: first=%0b last=%0b", got, c2h_first, c2h_last);
                got++;
            end
        end
        @(posedge sys_clk);
        c2h_ready <= 1'b0;
    endtask

    localparam [31:0] H2C_LO   = __H2C_LO__,   H2C_HI  = __H2C_HI__,   H2C_LEN = __H2C_LEN__;
    localparam [31:0] H2C_CTRL = __H2C_CTRL__, H2C_STS = __H2C_STS__;
    localparam [31:0] C2H_LO   = __C2H_LO__,   C2H_HI  = __C2H_HI__,   C2H_LEN = __C2H_LEN__;
    localparam [31:0] C2H_CTRL = __C2H_CTRL__, C2H_STS = __C2H_STS__;

    initial begin
        logic [31:0] st;
        int unsigned saved_wr, saved_rd, msi_cnt, guard;

        repeat (8) @(posedge sys_clk);
        sys_rst <= 1'b0;
        repeat (4) @(posedge sys_clk);

        // 1. >4 GiB H2C + 12-cycle post-stream DRAM write backpressure at 10 GiB + 1 KiB (0x2_8000_0400)
        wr_backpressure <= 1'b1;
        wb_write(H2C_LO, 32'h8000_0400); wb_write(H2C_HI, 32'h0000_0002);
        wb_write(H2C_LEN, 32'd128);      wb_write(H2C_CTRL, 32'd1);
        send_h2c_beats(32'h106B_0400, 8);

        for (int c = 0; c < 12; c++) begin
            @(posedge sys_clk);
            if (h2c_done !== 1'b0 || h2c_busy !== 1'b1 || wr_addr_q.size() != 8)
                $fatal(1, "Backpressure violation at cyc %0d: done=%0b busy=%0b q=%0d", c, h2c_done, h2c_busy, wr_addr_q.size());
        end
        wb_read(H2C_STS, st);
        if (st !== 32'h1) $fatal(1, "Expected H2C status busy=1,done=0 during backpressure, got 0x%x", st);

        wr_backpressure <= 1'b0;
        guard = 0;
        while (!h2c_done) begin
            @(posedge sys_clk);
            if (++guard > 500) $fatal(1, "Timeout waiting for H2C write-drain completion");
        end
        if (wr_addr_q.size() != 0) $fatal(1, "h2c_done asserted before wr_addr_q empty!");
        wb_read(H2C_STS, st);
        if (st !== 32'h2) $fatal(1, "Expected H2C status=0x2 after drain, got 0x%x", st);

        wb_write(C2H_LO, 32'h8000_0400); wb_write(C2H_HI, 32'h0000_0002);
        wb_write(C2H_LEN, 32'd128);      wb_write(C2H_CTRL, 32'd1);
        recv_and_check_c2h(32'h106B_0400, 8);
        wb_read(C2H_STS, st);
        if (st !== 32'h2) $fatal(1, "Expected C2H status=0x2, got 0x%x", st);

        // 2. 4 GiB boundary crossing (0x0000_0000_FFFF_FFC0 .. 0x0000_0001_0000_0080, 192 B = 12 beats)
        wb_write(H2C_LO, 32'hFFFF_FFC0); wb_write(H2C_HI, 32'h0000_0000);
        wb_write(H2C_LEN, 32'd192);      wb_write(H2C_CTRL, 32'd1);
        send_h2c_beats(32'h461B_C805, 12);
        while (!h2c_done) @(posedge sys_clk);
        if (!vram.exists(30'h0FFF_FFFF) || !vram.exists(30'h1000_0000))
            $fatal(1, "4 GiB boundary words 0x0FFFFFFF / 0x10000000 not populated!");

        wb_write(C2H_LO, 32'hFFFF_FFC0); wb_write(C2H_HI, 32'h0000_0000);
        wb_write(C2H_LEN, 32'd192);      wb_write(C2H_CTRL, 32'd1);
        recv_and_check_c2h(32'h461B_C805, 12);

        // 3. Unaligned & OOB (>16 GiB) rejection with 0 DRAM commands + Abort clean recovery
        saved_wr = wr_cmd_cnt; saved_rd = rd_cmd_cnt;
        wb_write(H2C_LO, 32'h0000_2004); wb_write(H2C_HI, 32'h0000_0000);
        wb_write(H2C_LEN, 32'd64);       wb_write(H2C_CTRL, 32'd1);
        wb_read(H2C_STS, st);
        if (st !== 32'h4 || wr_cmd_cnt != saved_wr) $fatal(1, "Unaligned H2C failed: st=0x%x cmds=%0d", st, wr_cmd_cnt - saved_wr);

        wb_write(H2C_LO, 32'h0000_0000); wb_write(H2C_HI, 32'h0000_0004); // 16 GiB OOB
        wb_write(H2C_LEN, 32'd64);       wb_write(H2C_CTRL, 32'd1);
        wb_read(H2C_STS, st);
        if (st !== 32'h4 || wr_cmd_cnt != saved_wr) $fatal(1, "OOB H2C failed: st=0x%x cmds=%0d", st, wr_cmd_cnt - saved_wr);

        wb_write(C2H_LO, 32'hFFFF_FFC0); wb_write(C2H_HI, 32'h0000_0003); // 16 GiB - 64B + 128B OOB
        wb_write(C2H_LEN, 32'd128);      wb_write(C2H_CTRL, 32'd1);
        wb_read(C2H_STS, st);
        if (st !== 32'h4 || rd_cmd_cnt != saved_rd) $fatal(1, "OOB C2H failed: st=0x%x cmds=%0d", st, rd_cmd_cnt - saved_rd);

        // Abort active H2C mid-stream while write FIFO holds backpressured beats, then recover
        wr_backpressure <= 1'b1;
        wb_write(H2C_LO, 32'h4000_0000); wb_write(H2C_HI, 32'h0000_0001);
        wb_write(H2C_LEN, 32'd128);      wb_write(H2C_CTRL, 32'd1);
        send_h2c_beats(32'hAB07_7777, 3);
        wb_write(H2C_CTRL, 32'd2); // abort
        wr_backpressure <= 1'b0;
        while (h2c_busy) @(posedge sys_clk);
        wb_read(H2C_STS, st);
        if (st !== 32'h0) $fatal(1, "Expected H2C status=0 after abort drain, got 0x%x", st);

        wb_write(H2C_LO, 32'h4000_0200); wb_write(H2C_HI, 32'h0000_0001);
        wb_write(H2C_LEN, 32'd64);       wb_write(H2C_CTRL, 32'd1);
        send_h2c_beats(32'hBEC0_7E2D, 4);
        while (!h2c_done) @(posedge sys_clk);
        wb_write(C2H_LO, 32'h4000_0200); wb_write(C2H_HI, 32'h0000_0001);
        wb_write(C2H_LEN, 32'd64);       wb_write(C2H_CTRL, 32'd1);
        recv_and_check_c2h(32'hBEC0_7E2D, 4);

        // 4. MSIPulseRearmAdapter: 80-cycle sustained high -> 1 pulse; ack w/ high -> 1 pulse +1 cyc; ack->0 -> 0 pulses
        @(posedge sys_clk);
        msi_level_irq <= 1'b1; msi_w1c_ack_stb <= 1'b0;
        msi_cnt = 0;
        for (int c = 0; c < 80; c++) begin
            @(posedge sys_clk);
            if (msi_pulse === 1'b1) msi_cnt++;
        end
        if (msi_cnt != 1) $fatal(1, "Expected 1 MSI pulse over 80 sustained cycles, got %0d", msi_cnt);

        msi_w1c_ack_stb <= 1'b1;
        @(posedge sys_clk); // ack sampled high here; msi_pulse must still be 0 on this edge
        if (msi_pulse !== 1'b0) $fatal(1, "Expected msi_pulse=0 on ack sample edge!");
        msi_w1c_ack_stb <= 1'b0;
        @(posedge sys_clk); // 1 cycle later: exact 1-cycle re-arm pulse!
        if (msi_pulse !== 1'b1) $fatal(1, "Expected 1-cycle re-arm msi_pulse 1 cycle after w1c_ack_stb!");
        msi_cnt = 0;
        for (int c = 0; c < 20; c++) begin
            @(posedge sys_clk);
            if (msi_pulse === 1'b1) msi_cnt++;
        end
        if (msi_cnt != 0) $fatal(1, "Unexpected extra re-arm MSI pulses: %0d", msi_cnt);

        // W1C ack dropping level_irq -> 0 emits 0 extra pulses
        msi_w1c_ack_stb <= 1'b1;
        @(posedge sys_clk);
        if (msi_pulse !== 1'b0) $fatal(1, "Unexpected MSI pulse on clearing ack sample edge!");
        msi_w1c_ack_stb <= 1'b0;
        msi_level_irq   <= 1'b0;
        msi_cnt = 0;
        for (int c = 0; c < 20; c++) begin
            @(posedge sys_clk);
            if (msi_pulse === 1'b1) msi_cnt++;
        end
        if (msi_cnt != 0) $fatal(1, "Expected 0 MSI pulses when W1C drops level_irq->0, got %0d", msi_cnt);

        $display("PCIE_BRIDGE_XSIM_PASS wr_cmds=%0d rd_cmds=%0d", wr_cmd_cnt, rd_cmd_cnt);
        $finish;
    end
endmodule
"""


class TestV4Phase1D2PCIeBridge(unittest.TestCase):
    """Verifies 64-bit `VRAMDMABridge` + `MSIPulseRearmAdapter` in `xsim` and PCIe target/script sanity."""

    @unittest.skipUnless(is_vivado_xsim_available(), "Vivado xsim is required for VRAMDMABridge verification.")
    def test_01_vram_dma_bridge_64b_backpressure_and_msi_xsim(self) -> None:
        sim_dir = _WORK_DIR / "xsim_run"
        sim_dir.mkdir(parents=True, exist_ok=True)

        soc = _PCIeBridgeXSimSoC()
        v_path = sim_dir / "pcie_bridge_dut.v"
        verilog.convert(soc, ios=soc.io_ports, name="pcie_bridge_dut").write(str(v_path))

        regs, _, _ = _parse_csr_csv_text(get_csr_csv(csr_regions=soc.csr.regions))
        to_wb = lambda name: f"32'h{(regs[name] >> 2 if soc.bus.addressing == 'word' else regs[name]):08x}"
        tb_sv = _SV_TB_TEMPLATE
        for tok, reg_name in (
            ("__H2C_LO__",   "vram_dma_h2c_base_lo"), ("__H2C_HI__",  "vram_dma_h2c_base_hi"),
            ("__H2C_LEN__",  "vram_dma_h2c_length"),  ("__H2C_CTRL__", "vram_dma_h2c_ctrl"),
            ("__H2C_STS__",  "vram_dma_h2c_status"),  ("__C2H_LO__",  "vram_dma_c2h_base_lo"),
            ("__C2H_HI__",   "vram_dma_c2h_base_hi"), ("__C2H_LEN__", "vram_dma_c2h_length"),
            ("__C2H_CTRL__", "vram_dma_c2h_ctrl"),    ("__C2H_STS__", "vram_dma_c2h_status"),
        ):
            tb_sv = tb_sv.replace(tok, to_wb(reg_name))
        (sim_dir / "tb_pcie_bridge.sv").write_text(tb_sv, encoding="utf-8")

        env = os.environ.copy()
        env["PATH"] = f"{VIVADO_BIN}:/root/conda_envs/litexR1/bin:{env.get('PATH', '')}"
        if Path("/usr/lib/x86_64-linux-gnu").is_dir():
            env["LIBRARY_PATH"] = f"/usr/lib/x86_64-linux-gnu:{env.get('LIBRARY_PATH', '')}".rstrip(":")
        for cmd in (
            ["xvlog", "-sv", "pcie_bridge_dut.v", "tb_pcie_bridge.sv"],
            ["xelab", "-debug", "off", "tb_pcie_bridge", "-s", "pcie_bridge_snap"],
            ["xsim", "pcie_bridge_snap", "-runall"],
        ):
            proc = subprocess.run(cmd, cwd=str(sim_dir), env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"{cmd} failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("PCIE_BRIDGE_XSIM_PASS", proc.stdout)

    def test_02_pcie_target_csrs_and_hot_reload_script_safety(self) -> None:
        out_dir = _WORK_DIR / "pcie_target_no_compile"
        out_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["PATH"] = f"/root/conda_envs/litexR1/bin:{env.get('PATH', '')}"

        subprocess.run(
            [sys.executable, str(_TARGET_PY), "--build", "--no-compile", "--output-dir", str(out_dir)],
            env=env, check=True, capture_output=True, text=True,
        )
        regs, consts, regions = _parse_csr_csv_text((out_dir / "csr.csv").read_text(encoding="utf-8"))
        for req_reg in ("vram_dma_h2c_base_lo", "vram_dma_h2c_base_hi", "vram_dma_c2h_base_lo", "vram_dma_c2h_base_hi"):
            self.assertIn(req_reg, regs)
        self.assertIn("pcie_msi", regions)
        self.assertTrue(any(k.startswith("pcie_msi_") for k in regs))
        self.assertEqual(int(consts["litexnn_dma_phys_offset_lo"], 0), 0)
        self.assertEqual(int(consts["litexnn_mem_is_device_local"], 0), 1)

        dry = subprocess.run(["bash", str(_RELOAD_SH), "--dry-run"], capture_output=True, text=True)
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("openFPGALoader", dry.stdout)
        self.assertNotIn("--flash", dry.stdout)

        for forbidden in ("--flash", "-f"):
            bad = subprocess.run(["bash", str(_RELOAD_SH), forbidden], capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0, f"pcie_reload.sh must reject {forbidden}")


if __name__ == "__main__":
    unittest.main()
