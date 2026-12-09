#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteXNN v4 Phase 1D-1 Standalone Zynq/ZynqMP AXI4 IP Verification Suite (Vivado `xsim`)."""

from __future__ import annotations

import csv
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from litexnn.common import (
     LITEXNN_ALIGN_BYTES,
    ActType,
    AddrSpaceID,
    ChannelEpilogue,
    DMAOpSubMode,
    DescOpcode,
    HWFeature,
    HWOpMode,
    HWTileDesc,
    HardwareConfig,
    IRQ_FENCE_DONE,
    LayerDesc,
    LayerFlags,
    OpType,
    TOPOLOGY_MEM_LOCAL_BIT,
    align_up,
    pack_addr_space_cfg,
    pack_topology_info,
    quantize_multiplier,
)
from litexnn.compiler.emulator import GoldenTileEmulator
from litexnn.compiler.lowering import pack_weights_nhwc_to_tiles
from test.harness import VIVADO_BIN, is_vivado_xsim_available, pack_flags_word, pack_quant_word
from test.test_runtime_u6 import _assemble_pkg

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TARGET_PY = _REPO_ROOT / "targets" / "zynq_litexnn_axi.py"
_WORK_DIR  = Path("/tmp/opencode/litexnn/m6_zynq_xsim")


def _parse_csr_csv(csr_csv_path: Path) -> tuple[dict[str, int], dict[str, str]]:
    regs: dict[str, int] = {}
    consts: dict[str, str] = {}
    with csr_csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if not row or row[0].startswith("#"):
                continue
            if row[0] == "csr_register":
                regs[row[1]] = int(row[2], 0)
            elif row[0] == "constant":
                consts[row[1]] = row[2]
    return regs, consts


def _build_16x16_gemm_golden(cfg: HardwareConfig, seed: int = 1401):
    rng = np.random.default_rng(seed)
    in_zp, out_zp = -19, 5
    m = n = k = 16
    w_i8 = rng.integers(-60, 60, size=(n, k), dtype=np.int8)
    b_i32 = rng.integers(-1500, 1500, size=(n,), dtype=np.int32)
    w_packed, n_pad, k_pad = pack_weights_nhwc_to_tiles(w_i8, cfg.tile_n, cfg.tile_k, cfg.simd_k)
    w_blob = w_packed.tobytes()
    eff_b = b_i32 - in_zp * w_i8.astype(np.int32).sum(axis=1)
    mult_arr, rsh_arr = quantize_multiplier(rng.uniform(0.004, 0.025, size=(n,)))
    epi_raw = b"".join(ChannelEpilogue(int(eff_b[i]), int(mult_arr[i]), int(rsh_arr[i])).pack() for i in range(n))
    epi_blob = epi_raw + b"\x00" * (align_up(len(epi_raw), LITEXNN_ALIGN_BYTES) - len(epi_raw))
    out_off = align_up(m * k, LITEXNN_ALIGN_BYTES)
    layer = LayerDesc(
        op_type=int(OpType.GEMM), act_type=int(ActType.RELU),
        flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ),
        in_h=m, in_w=1, in_c=k, out_h=m, out_w=1, out_c=n,
        m_padded=m, n_padded=n_pad, k_padded=k_pad,
        in_arena_off=0, out_arena_off=out_off, weight_pkg_off=0, epilogue_pkg_off=0,
        clamp_min=out_zp, clamp_max=127, in_zp=in_zp, out_zp=out_zp,
    )
    pkg = _assemble_pkg(
        layers=[layer], weights_blob=w_blob, epilogue_blob=epi_blob,
        arena_bytes=align_up(out_off + m * n, LITEXNN_ALIGN_BYTES),
        input_offset=0, input_bytes=m * k, output_offset=out_off, output_bytes=m * n,
        input_zp=in_zp, output_zp=out_zp, hw_cfg=cfg,
    )
    x_i8 = rng.integers(-128, 128, size=(m, k), dtype=np.int8)
    golden = GoldenTileEmulator(pkg).run(x_i8).reshape(m, n)
    return x_i8.tobytes(), w_blob, epi_blob, out_zp, golden.tobytes()


_SV_TB_TEMPLATE = r"""
`timescale 1ns / 1ps
module tb_zynq_litexnn_axi;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg rst = 1'b1;
    wire irq;

    reg  [31:0] s_axi_ctrl_awaddr = 32'd0, s_axi_ctrl_wdata = 32'd0, s_axi_ctrl_araddr = 32'd0;
    reg   [2:0] s_axi_ctrl_awprot = 3'd0,  s_axi_ctrl_arprot = 3'd0;
    reg   [3:0] s_axi_ctrl_wstrb  = 4'hF;
    reg         s_axi_ctrl_awvalid = 1'b0, s_axi_ctrl_wvalid = 1'b0, s_axi_ctrl_bready = 1'b0;
    reg         s_axi_ctrl_arvalid = 1'b0, s_axi_ctrl_rready = 1'b0;
    wire        s_axi_ctrl_awready, s_axi_ctrl_wready, s_axi_ctrl_bvalid;
    wire        s_axi_ctrl_arready, s_axi_ctrl_rvalid;
    wire  [1:0] s_axi_ctrl_bresp, s_axi_ctrl_rresp;
    wire [31:0] s_axi_ctrl_rdata;

    wire [47:0] m_axi_dma_araddr, m_axi_dma_awaddr;
    wire  [1:0] m_axi_dma_arburst, m_axi_dma_awburst;
    wire  [3:0] m_axi_dma_arcache, m_axi_dma_awcache, m_axi_dma_arqos, m_axi_dma_awqos, m_axi_dma_arregion, m_axi_dma_awregion;
    wire        m_axi_dma_arid, m_axi_dma_awid, m_axi_dma_arlock, m_axi_dma_awlock, m_axi_dma_aruser, m_axi_dma_awuser, m_axi_dma_wuser;
    wire  [7:0] m_axi_dma_arlen, m_axi_dma_awlen;
    wire  [2:0] m_axi_dma_arprot, m_axi_dma_awprot, m_axi_dma_arsize, m_axi_dma_awsize;
    wire        m_axi_dma_arvalid, m_axi_dma_awvalid, m_axi_dma_rready, m_axi_dma_bready;
    wire [127:0] m_axi_dma_wdata;
    wire [15:0]  m_axi_dma_wstrb;
    wire         m_axi_dma_wlast, m_axi_dma_wvalid;
    reg          m_axi_dma_arready = 1'b1, m_axi_dma_awready = 1'b1;
    reg          m_axi_dma_rvalid  = 1'b0, m_axi_dma_rlast   = 1'b0, m_axi_dma_rid = 1'b0, m_axi_dma_ruser = 1'b0;
    reg  [127:0] m_axi_dma_rdata   = 128'd0;
    reg    [1:0] m_axi_dma_rresp   = 2'b00, m_axi_dma_bresp  = 2'b00;
    reg          m_axi_dma_bvalid  = 1'b0,  m_axi_dma_bid    = 1'b0, m_axi_dma_buser = 1'b0;
    wire         m_axi_dma_wready;

    zynq_litexnn_axi dut (.*);

    // 48-bit Associative-Array AXI4 Memory Slave BFM + Strict Protocol & BVALID Drain Assertions
    logic [127:0] ddr [longint unsigned];
    longint unsigned ar_addr_q[$], aw_addr_q[$];
    int unsigned     ar_len_q[$],  aw_len_q[$], b_delay_q[$];
    bit              ar_id_q[$],   aw_id_q[$],  b_id_q[$];
    int unsigned     r_beat_idx = 0, w_beat_idx = 0;
    int unsigned     ar_bursts = 0, aw_bursts = 0, aw_q_cnt = 0, b_wait_cycles = 0;

    assign m_axi_dma_wready = (aw_q_cnt > 0);

    always @(posedge clk) begin
        if (rst) begin
            ar_addr_q.delete(); ar_len_q.delete(); ar_id_q.delete();
            aw_addr_q.delete(); aw_len_q.delete(); aw_id_q.delete();
            b_delay_q.delete(); b_id_q.delete();
            m_axi_dma_rvalid <= 1'b0; m_axi_dma_rlast <= 1'b0; m_axi_dma_bvalid <= 1'b0;
            r_beat_idx <= 0; w_beat_idx <= 0; aw_q_cnt <= 0;
        end else begin
            bit aw_push, w_pop;
            aw_push = (m_axi_dma_awvalid && m_axi_dma_awready);
            w_pop   = (m_axi_dma_wvalid && m_axi_dma_wready && m_axi_dma_wlast);
            if (aw_push && !w_pop)      aw_q_cnt <= aw_q_cnt + 1;
            else if (!aw_push && w_pop) aw_q_cnt <= aw_q_cnt - 1;
            if (m_axi_dma_arvalid && m_axi_dma_arready) begin
                if (m_axi_dma_arlen > 8'd255 || m_axi_dma_arburst !== 2'b01)
                    $fatal(1, "AXI4 AR burst violation: len=%0d burst=%0b", m_axi_dma_arlen, m_axi_dma_arburst);
                if (((64'(m_axi_dma_araddr) & 64'hFFF) + ((64'(m_axi_dma_arlen) + 64'd1) << 4)) > 64'd4096)
                    $fatal(1, "AXI4 AR 4KiB crossing: addr=0x%012x len=%0d", m_axi_dma_araddr, m_axi_dma_arlen);
                ar_addr_q.push_back(longint'(m_axi_dma_araddr));
                ar_len_q.push_back(int'(m_axi_dma_arlen));
                ar_id_q.push_back(m_axi_dma_arid);
                ar_bursts <= ar_bursts + 1;
            end
            if (m_axi_dma_awvalid && m_axi_dma_awready) begin
                if (m_axi_dma_awlen > 8'd255 || m_axi_dma_awburst !== 2'b01)
                    $fatal(1, "AXI4 AW burst violation: len=%0d burst=%0b", m_axi_dma_awlen, m_axi_dma_awburst);
                if (((64'(m_axi_dma_awaddr) & 64'hFFF) + ((64'(m_axi_dma_awlen) + 64'd1) << 4)) > 64'd4096)
                    $fatal(1, "AXI4 AW 4KiB crossing: addr=0x%012x len=%0d", m_axi_dma_awaddr, m_axi_dma_awlen);
                aw_addr_q.push_back(longint'(m_axi_dma_awaddr));
                aw_len_q.push_back(int'(m_axi_dma_awlen));
                aw_id_q.push_back(m_axi_dma_awid);
                aw_bursts <= aw_bursts + 1;
            end

            // Read data channel
            if (!m_axi_dma_rvalid || m_axi_dma_rready) begin
                if (m_axi_dma_rvalid && m_axi_dma_rready) begin
                    if (r_beat_idx == ar_len_q[0]) begin
                        void'(ar_addr_q.pop_front()); void'(ar_len_q.pop_front()); void'(ar_id_q.pop_front());
                        r_beat_idx = 0;
                    end else begin
                        r_beat_idx = r_beat_idx + 1;
                    end
                end
                if (ar_addr_q.size() > 0) begin
                    longint unsigned r_idx;
                    r_idx = (ar_addr_q[0] >> 4) + r_beat_idx;
                    m_axi_dma_rvalid <= 1'b1;
                    m_axi_dma_rdata  <= ddr.exists(r_idx) ? ddr[r_idx] : 128'd0;
                    m_axi_dma_rlast  <= (r_beat_idx == ar_len_q[0]);
                    m_axi_dma_rid    <= ar_id_q[0];
                end else begin
                    m_axi_dma_rvalid <= 1'b0;
                    m_axi_dma_rlast  <= 1'b0;
                end
            end

            // Write data channel -> enqueue 16-cycle delayed BVALID on WLAST
            if (m_axi_dma_wvalid && m_axi_dma_wready) begin
                longint unsigned w_idx;
                logic [127:0] cur_w;
                w_idx = (aw_addr_q[0] >> 4) + w_beat_idx;
                cur_w = ddr.exists(w_idx) ? ddr[w_idx] : 128'd0;
                for (int b = 0; b < 16; b++)
                    if (m_axi_dma_wstrb[b]) cur_w[b*8 +: 8] = m_axi_dma_wdata[b*8 +: 8];
                ddr[w_idx] = cur_w;
                if (m_axi_dma_wlast !== (w_beat_idx == aw_len_q[0]))
                    $fatal(1, "AXI4 WLAST mismatch at beat %0d / %0d", w_beat_idx, aw_len_q[0]);
                if (m_axi_dma_wlast) begin
                    b_delay_q.push_back(16);
                    b_id_q.push_back(aw_id_q[0]);
                    void'(aw_addr_q.pop_front()); void'(aw_len_q.pop_front()); void'(aw_id_q.pop_front());
                    w_beat_idx <= 0;
                end else begin
                    w_beat_idx <= w_beat_idx + 1;
                end
            end

            // Strict write-drain invariant: irq MUST stay 0 throughout all pending BVALID wait windows!
            if ((b_delay_q.size() > 0) || m_axi_dma_bvalid) begin
                b_wait_cycles <= b_wait_cycles + 1;
                if (irq !== 1'b0)
                    $fatal(1, "IRQ asserted prematurely before final BVALID & BREADY drain!");
            end

            for (int i = 0; i < b_delay_q.size(); i++)
                if (b_delay_q[i] > 0) b_delay_q[i] = b_delay_q[i] - 1;

            if (m_axi_dma_bvalid && m_axi_dma_bready)
                m_axi_dma_bvalid <= 1'b0;
            if ((!m_axi_dma_bvalid || m_axi_dma_bready) && (b_delay_q.size() > 0) && (b_delay_q[0] == 0)) begin
                void'(b_delay_q.pop_front());
                m_axi_dma_bid    <= b_id_q.pop_front();
                m_axi_dma_bvalid <= 1'b1;
            end
        end
    end

    task automatic axil_write(input [31:0] addr, input [31:0] data);
        bit aw_done = 0, w_done = 0;
        @(posedge clk);
        s_axi_ctrl_awaddr <= addr; s_axi_ctrl_awvalid <= 1'b1;
        s_axi_ctrl_wdata  <= data; s_axi_ctrl_wvalid  <= 1'b1; s_axi_ctrl_bready <= 1'b1;
        while (!aw_done || !w_done) begin
            @(posedge clk);
            if (s_axi_ctrl_awvalid && s_axi_ctrl_awready) begin s_axi_ctrl_awvalid <= 1'b0; aw_done = 1; end
            if (s_axi_ctrl_wvalid  && s_axi_ctrl_wready)  begin s_axi_ctrl_wvalid  <= 1'b0; w_done  = 1; end
        end
        while (!s_axi_ctrl_bvalid) @(posedge clk);
        s_axi_ctrl_bready <= 1'b0;
        @(posedge clk);
    endtask

    task automatic axil_read(input [31:0] addr, output [31:0] data);
        @(posedge clk);
        s_axi_ctrl_araddr <= addr; s_axi_ctrl_arvalid <= 1'b1; s_axi_ctrl_rready <= 1'b1;
        do @(posedge clk); while (!(s_axi_ctrl_arvalid && s_axi_ctrl_arready));
        s_axi_ctrl_arvalid <= 1'b0;
        while (!s_axi_ctrl_rvalid) @(posedge clk);
        data = s_axi_ctrl_rdata;
        s_axi_ctrl_rready <= 1'b0;
        @(posedge clk);
    endtask

    initial begin
        int fd; longint unsigned widx; logic [127:0] wval; logic [31:0] rd; int timeout;
        fd = $fopen("dram_init.hex", "r");
        while ($fscanf(fd, "%x %x\n", widx, wval) == 2) ddr[widx] = wval;
        $fclose(fd);

        repeat (8) @(posedge clk);
        rst <= 1'b0;
        repeat (4) @(posedge clk);

        // Test both SmartConnect base-prefixed (32'hA000_0000 | off) and 0-based CSR accesses
        axil_read(32'hA000_0000 | {OFF_TOPO}, rd);
        if (rd !== {EXP_TOPO}) $fatal(1, "topology_info mismatch: got 0x%08x exp 0x%08x", rd, {EXP_TOPO});

        axil_write(32'hA000_0000 | {OFF_IRQ_EN},  32'd1);
        axil_write(32'h0000_0000 | {OFF_RING_LO}, 32'h0000_0000);
        axil_write(32'hA000_0000 | {OFF_RING_HI}, 32'h0000_0008);
        axil_write(32'h0000_0000 | {OFF_RING_ORD}, 32'd5);
        axil_write(32'hA000_0000 | {OFF_WPTR},    32'd6);

        timeout = 0;
        while (irq !== 1'b1) begin
            @(posedge clk);
            timeout = timeout + 1;
            if (timeout > 25000) $fatal(1, "Timeout waiting for irq == 1");
        end
        if ((b_delay_q.size() != 0) || m_axi_dma_bvalid || (aw_bursts < 2) || (ar_bursts < 6) || (b_wait_cycles < 16))
            $fatal(1, "Expected 4KiB-split AR/AW & drained 16-cyc BVALID: ar=%0d aw=%0d b_wait=%0d", ar_bursts, aw_bursts, b_wait_cycles);

        axil_read(32'hA000_0000 | {OFF_SEQ},  rd);
        if (rd !== 32'd1) $fatal(1, "completed_seq mismatch: %0d", rd);
        axil_read(32'h0000_0000 | {OFF_RPTR}, rd);
        if (rd !== 32'd6) $fatal(1, "rptr mismatch: %0d", rd);
        axil_read(32'hA000_0000 | {OFF_BASE1_HI}, rd);
        if (rd !== 32'h0000_0008) $fatal(1, "base_reg1_hi mismatch: 0x%08x", rd);

        // W1C clear irq_status and assert irq drops cleanly to 0
        axil_write(32'hA000_0000 | {OFF_IRQ_STS}, 32'd1);
        repeat (2) @(posedge clk);
        if (irq !== 1'b0) $fatal(1, "IRQ failed to drop to 0 after W1C clear!");

        fd = $fopen("dram_out.hex", "w");
        if (ddr.first(widx)) do $fwrite(fd, "%016x %032x\n", widx, ddr[widx]); while (ddr.next(widx));
        $fclose(fd);
        $display("ZYNQ_XSIM_PASS ar_bursts=%0d aw_bursts=%0d b_wait_cycles=%0d", ar_bursts, aw_bursts, b_wait_cycles);
        $finish;
    end
endmodule
"""


@unittest.skipUnless(is_vivado_xsim_available(), "Vivado xsim is required for Zynq AXI IP verification.")
class TestV4Phase1D1ZynqAXIXSim(unittest.TestCase):
    """Subprocess-exports `zynq_litexnn_axi.v` and verifies >4 GiB 4 KiB-split AXI4 + BVALID drain in `xsim`."""

    def _export_ip(self, out_dir: Path, mem_local: int) -> tuple[Path, dict[str, int], dict[str, str]]:
        cmd = [
            sys.executable, str(_TARGET_PY), "--build",
            "--mem-is-device-local", str(mem_local),
            "--features", "CNN", "--onchip-arena-kb", "16",
            "--output-dir", str(out_dir),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        v_path = out_dir / "gateware" / "zynq_litexnn_axi.v"
        self.assertTrue(v_path.is_file())
        self.assertTrue((out_dir / "soc.json").is_file())
        regs, consts = _parse_csr_csv(out_dir / "csr.csv")
        return v_path, regs, consts

    def test_zynq_axi_ip_export_and_xsim_48b_4k_bvalid_drain(self) -> None:
        _WORK_DIR.mkdir(parents=True, exist_ok=True)
        v_m0, regs, c_m0 = self._export_ip(_WORK_DIR / "mode0_ps_ddr", mem_local=0)
        v_m1, _r1,  c_m1 = self._export_ip(_WORK_DIR / "mode1_pl_ddr", mem_local=1)

        self.assertEqual(int(c_m0["litexnn_mem_is_device_local"]), 0)
        self.assertEqual(int(c_m1["litexnn_mem_is_device_local"]), 1)
        self.assertEqual(int(c_m0["litexnn_phys_addr_bits"]), 48)
        topo_m0 = pack_topology_info(mem_is_device_local=False, phys_addr_bits=48, cmdq_fifo_depth=32, max_ring_order=16, onchip_kb=16)
        topo_m1 = pack_topology_info(mem_is_device_local=True,  phys_addr_bits=48, cmdq_fifo_depth=32, max_ring_order=16, onchip_kb=16)
        self.assertEqual(topo_m0 ^ topo_m1, TOPOLOGY_MEM_LOCAL_BIT)
        v_m0_txt = v_m0.read_text(encoding="utf-8").lower()
        v_m1_txt = v_m1.read_text(encoding="utf-8").lower()
        self.assertTrue(f"'d{topo_m0}" in v_m0_txt or f"'h{topo_m0:x}" in v_m0_txt)
        self.assertTrue(f"'d{topo_m1}" in v_m1_txt or f"'h{topo_m1:x}" in v_m1_txt)

        cfg = HardwareConfig(features=HWFeature.CNN, onchip_arena_bytes=16384, phys_addr_width=48)
        x_bytes, w_bytes, epi_bytes, out_zp, golden_bytes = _build_16x16_gemm_golden(cfg)

        # Stage CommandRing v2 & tensors at ZynqMP >4 GiB PS-DDR (`0x0000_0008_xxxx_xxxx`) across 4 KiB pages
        ring_phys = 0x0000_0008_0000_0000
        in_base, w_base, epi_base, out_base = (
            0x0000_0008_0001_0000, 0x0000_0008_0002_0000, 0x0000_0008_0003_0000, 0x0000_0008_0004_0000,
        )
        in_off, w_off, epi_off, out_off, onchip_off = 0x0FC0, 0x0F80, 0x0000, 0x0FC0, 0x0200

        mk_sb = lambda sp, b64: HWTileDesc(
            in_base=b64 & 0xFFFF_FFFF, weight_base=(b64 >> 32) & 0xFFFF_FFFF,
            addr_space_cfg=pack_addr_space_cfg(op_space_id=int(sp), desc_opcode=int(DescOpcode.OP_SET_BASE)),
        )
        gemm_desc = HWTileDesc(
            flags=pack_flags_word(accum_init=1, accum_out=1, per_channel=1, op_mode=HWOpMode.GEMM),
            in_base=in_off, weight_base=w_off, epi_base=epi_off, out_base=onchip_off,
            in_row_stride=16, out_row_stride=16, k_len=16,
            quant_cfg=pack_quant_word(out_zp, out_zp, 127),
            addr_space_cfg=pack_addr_space_cfg(
                in_space=int(AddrSpaceID.INPUT), weight_space=int(AddrSpaceID.WEIGHTS),
                epi_space=int(AddrSpaceID.ARENA), out_space=int(AddrSpaceID.ONCHIP), irq_fence=0,
            ),
        )
        copy_desc = HWTileDesc(
            flags=pack_flags_word(accum_init=0, accum_out=0, per_channel=0, op_mode=HWOpMode.DMA_2D_OP),
            in_base=onchip_off, out_base=out_off, in_row_stride=256, out_row_stride=256, k_len=256,
            spatial_cfg=1, window_cfg=int(DMAOpSubMode.COPY_2D),
            addr_space_cfg=pack_addr_space_cfg(
                in_space=int(AddrSpaceID.ONCHIP), out_space=int(AddrSpaceID.OUTPUT), irq_fence=int(IRQ_FENCE_DONE),
            ),
        )
        descs = [
            mk_sb(AddrSpaceID.INPUT, in_base), mk_sb(AddrSpaceID.WEIGHTS, w_base),
            mk_sb(AddrSpaceID.ARENA, epi_base), mk_sb(AddrSpaceID.OUTPUT, out_base),
            gemm_desc, copy_desc,
        ]

        words: dict[int, bytearray] = {}
        def stage(addr: int, data: bytes) -> None:
            for i, b in enumerate(data):
                words.setdefault((addr + i) >> 4, bytearray(16))[(addr + i) & 0xF] = b

        for idx, d in enumerate(descs):
            stage(ring_phys + idx * 64, d.pack())
        stage(in_base + in_off,   x_bytes)
        stage(w_base + w_off,     w_bytes)
        stage(epi_base + epi_off, epi_bytes)
        stage(out_base + out_off - 16, b"\x5A" * (256 + 32))

        sim_dir = _WORK_DIR / "xsim_run"
        if sim_dir.exists():
            import shutil
            shutil.rmtree(sim_dir)
        sim_dir.mkdir(parents=True, exist_ok=True)
        for init_f in v_m0.parent.glob("*.init"):
            (sim_dir / init_f.name).write_bytes(init_f.read_bytes())
        (sim_dir / "dram_init.hex").write_text(
            "\n".join(f"{k:016x} {int.from_bytes(words[k], 'little'):032x}" for k in sorted(words)) + "\n",
            encoding="utf-8",
        )
        tb_sv = _SV_TB_TEMPLATE.format(
            OFF_TOPO=f"32'h{regs['litexnn_engine_topology_info']:08x}",
            EXP_TOPO=f"32'h{topo_m0:08x}",
            OFF_IRQ_STS=f"32'h{regs['litexnn_engine_irq_status']:08x}",
            OFF_IRQ_EN=f"32'h{regs['litexnn_engine_irq_enable']:08x}",
            OFF_RING_LO=f"32'h{regs['litexnn_cmdq_ring_base_lo']:08x}",
            OFF_RING_HI=f"32'h{regs['litexnn_cmdq_ring_base_hi']:08x}",
            OFF_RING_ORD=f"32'h{regs['litexnn_cmdq_ring_order']:08x}",
            OFF_WPTR=f"32'h{regs['litexnn_cmdq_wptr']:08x}",
            OFF_RPTR=f"32'h{regs['litexnn_cmdq_rptr']:08x}",
            OFF_SEQ=f"32'h{regs['litexnn_cmdq_completed_seq']:08x}",
            OFF_BASE1_HI=f"32'h{regs['litexnn_engine_base_reg1_hi']:08x}",
        )
        (sim_dir / "tb_zynq_litexnn_axi.sv").write_text(tb_sv, encoding="utf-8")

        env = os.environ.copy()
        env["PATH"] = f"{VIVADO_BIN}:/root/conda_envs/litexR1/bin:{env.get('PATH', '')}"
        if Path("/usr/lib/x86_64-linux-gnu").is_dir():
            env["LIBRARY_PATH"] = f"/usr/lib/x86_64-linux-gnu:{env.get('LIBRARY_PATH', '')}".rstrip(":")
        for cmd in (
            ["xvlog", str(v_m0)],
            ["xvlog", "--sv", "tb_zynq_litexnn_axi.sv"],
            ["xelab", "-debug", "off", "tb_zynq_litexnn_axi", "-s", "zynq_axi_snap"],
            ["xsim", "zynq_axi_snap", "-runall"],
        ):
            proc = subprocess.run(cmd, cwd=str(sim_dir), env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"{cmd} failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("ZYNQ_XSIM_PASS", proc.stdout)

        out_words: dict[int, bytes] = {}
        for line in (sim_dir / "dram_out.hex").read_text(encoding="utf-8").splitlines():
            if line.strip():
                k_hex, v_hex = line.split()
                out_words[int(k_hex, 16)] = int(v_hex, 16).to_bytes(16, "little")
        read_out = lambda a, n: bytes(out_words.get((a + i) >> 4, b"\x00" * 16)[(a + i) & 0xF] for i in range(n))

        self.assertEqual(read_out(out_base + out_off - 16, 16), b"\x5A" * 16)
        self.assertEqual(read_out(out_base + out_off, 256), golden_bytes)
        self.assertEqual(read_out(out_base + out_off + 256, 16), b"\x5A" * 16)


if __name__ == "__main__":
    unittest.main()
