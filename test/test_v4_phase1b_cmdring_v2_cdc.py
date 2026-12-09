#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteXNN v4 Phase 1B Hardware & CDC Contract Verification Suite (Vivado `xvlog/xelab/xsim`).

Verifies all seven Phase 1B hardware & architectural contracts end-to-end:
  1. Non-stop streaming `CommandRing v2` (`wptr / rptr` dynamic tail-chasing while active,
     `ring_order = 5` `31 -> 0` wrap-truncated burst prefetching at `>4GB` `0x2_4000_0000` with
     adjacent poison sentinel & hardware OOB-read guard across >70 descriptors at 100% 0-ULP, plus
     ring overflow, invalid `ring_order`, and misaligned `ring_base` fault halts & `abort` recovery).
  2. Multi-model `OP_SET_BASE` 2-cycle zero-copy base switching & automatic invalidation of all
     three on-chip caches (`EpilogueParamBuffer`, `LutTableBuffer`, `Spatial2DUnit` line buffer)
     under identical 32-bit offsets AND in-place identical 48-bit physical address ABA eviction
     with `REUSE_EPI=1, REUSE_LUT=1, SP_CACHE_RESET=0` (both via `OP_SET_BASE` and direct CSR
     `BASE_REG` writes), back-to-back `Tile -> OP_SET_BASE` write-address safety, live 64-bit
     `DevReadbackCSRStorage` readback, and `OP_SET_BASE(space=7)` `cfg_err` rejection.
  3. Cycle-by-cycle hardware write-drain fence (`IRQ_FENCE` + `wr_done` across async `100 MHz
     cd_sys <-> 133.33 MHz cd_npu + LiteDRAMNativePortCDC` with 14-cycle delayed DRAM write drain):
     asserts on the exact `cd_sys` clock edge `irq` or `irq_status.fence_done` rises that 100% of
     output bytes are already committed in `cd_sys` DRAM AND `completed_seq` / `rptr` are already
     updated (`0` CDC reordering, `0` un-drained reads).
  4. Standard `W1C` `irq_status / irq_enable` semantics: zero IRQ storm on `IRQ_FENCE=0` tiles,
     independent mask gating, bit-selective `W1C` clearing, `err_halt` assertion, and deterministic
     same-cycle `W1C` clear + hardware `fence_done` collision proving hardware-set priority (`0`
     lost interrupts).
  5. Mid-flight `cmdq_abort` & `dma_timeout -> soft_reset` recovery under async `cd_npu` burst
     reads (including rapid consecutive 1-cycle `cd_sys` `wptr` doorbell bursts across CDC):
     zero-blind-window `busy` hold during poisoned in-flight read drain, clean `0` pointer reset,
     and immediate post-recovery multi-batch `OP_SET_BASE + Tiles + IRQ_FENCE` streaming at 0-ULP.
  6. Self-describing `HW_TOPOLOGY` (`topology_info`) & `>4GB` `vram_bytes_lo/hi` (`8 GiB`) CSRs.
  7. Static Python `ast` & dual-SoC `csr.csv` cleanliness assertions: zero `SchedulerCSR` or
     `EventManager` in `LiteXNNCore`, single-source `attach_engine_csrs` across `TileEngine` and
     `_EngineCDCBridge`, and 100% identical `csr.csv` between `sys` and `cd_npu` SoCs.
"""

from __future__ import annotations

import ast
import csv
import ctypes
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
from migen import ClockDomain, Module, Signal
from migen.fhdl import verilog
from litex.build.generic_platform import GenericPlatform
from litex.soc.integration.export import get_csr_csv
from litex.soc.integration.soc_core import SoCMini
from litex.soc.interconnect import csr_bus
from litedram.common import LiteDRAMNativePort
from litedram.frontend.adapter import LiteDRAMNativePortCDC

from litexnn.common import (
    AddrSpaceID,
    ChannelEpilogue,
    DMAOpSubMode,
    DescOpcode,
    DType,
    HWFeature,
    HWOpMode,
    HWTileDesc,
    HardwareConfig,
    IRQ_ERR_HALT,
    IRQ_FENCE_DONE,
    TileFlags,
    TOPOLOGY_CMDQ_DEPTH_MASK,
    TOPOLOGY_CMDQ_DEPTH_SHIFT,
    TOPOLOGY_MAX_RING_ORDER_MASK,
    TOPOLOGY_MAX_RING_ORDER_SHIFT,
    TOPOLOGY_MEM_LOCAL_BIT,
    TOPOLOGY_ONCHIP_KB_MASK,
    TOPOLOGY_ONCHIP_KB_SHIFT,
    TOPOLOGY_PHYS_ADDR_BITS_MASK,
    TOPOLOGY_PHYS_ADDR_BITS_SHIFT,
    compute_norm_epilogue_params,
    pack_addr_space_cfg,
    pack_norm_epilogue_records,
    pack_topology_info,
    quantize_multiplier,
)
from litexnn.compiler.lowering import (
    pack_spatial_im2col_weights_to_tiles,
    pack_weights_nhwc_to_tiles,
)
from litexnn.soc.integration import LiteXNNCore, add_litexnn
from test.harness import (
    LITEXNN_OK,
    AlignedBuffer,
    CTileDesc,
    HostCSWRuntime,
    VIVADO_BIN,
    is_vivado_xsim_available,
    pack_flags_word,
    pack_pad_zp,
    pack_quant_word,
    pack_win_cfg,
)


_REPO_ROOT = Path(__file__).resolve().parent.parent
_WORK_ROOT = Path("/tmp/opencode/litexnn/phase1b_verify/final2")

# Canonical MMIO Byte Offsets (`0x00 .. 0xD8`) inside `LiteXNNCore` CSR Bank -----------------------

CSR_CTRL_OFF               = 0x0C
CSR_STATUS_OFF             = 0x10
CSR_BASE_REG0_LO_OFF       = 0x60
CSR_BASE_REG0_HI_OFF       = 0x64
CSR_BASE_REG1_LO_OFF       = 0x68
CSR_BASE_REG1_HI_OFF       = 0x6C
CSR_DMA_TIMEOUT_CYCLES_OFF = 0xA0
CSR_IRQ_STATUS_OFF         = 0xA4
CSR_IRQ_ENABLE_OFF         = 0xA8
CSR_TOPOLOGY_INFO_OFF      = 0xAC
CSR_VRAM_BYTES_LO_OFF      = 0xB0
CSR_VRAM_BYTES_HI_OFF      = 0xB4
CSR_CMDQ_CTRL_OFF          = 0xB8
CSR_CMDQ_STATUS_OFF        = 0xBC
CSR_CMDQ_RING_BASE_LO_OFF  = 0xC0
CSR_CMDQ_RING_BASE_HI_OFF  = 0xC4
CSR_CMDQ_RING_ORDER_OFF    = 0xC8
CSR_CMDQ_WPTR_OFF          = 0xCC
CSR_CMDQ_RPTR_OFF          = 0xD0
CSR_CMDQ_COMPLETED_SEQ_OFF = 0xD4
CSR_CMDQ_ERR_IDX_OFF       = 0xD8


# Shared Parameterized `LiteXNNCore + CSRBank` RTL Wrapper (`sys` & Async `cd_npu`) ----------------

class _Phase1BCoreCSRWrapper(Module):
    """Real `LiteXNNCore` + `csr_bus.CSRBank` wrapper for sync `cd_sys` or async `cd_sys <-> cd_npu`."""

    def __init__(self, *, async_npu: bool, features: HWFeature = HWFeature.CNN) -> None:
        self.async_npu = bool(async_npu)
        self.clock_domains.cd_sys = ClockDomain("sys")
        if self.async_npu:
            self.clock_domains.cd_npu = ClockDomain("npu")

        cfg = HardwareConfig(
            features            = features,
            onchip_arena_bytes  = 65536,
            mem_is_device_local = True,
            vram_bytes          = 0x0000_0002_0000_0000,  # 8 GiB
        )
        self.cfg = cfg

        # 32-bit 128b-word NativePort -> 36-bit (64 GiB) physical DRAM capacity (< 48-bit relocator).
        self.sys_rd = LiteDRAMNativePort("read",  address_width=32, data_width=128, clock_domain="sys")
        self.sys_wr = LiteDRAMNativePort("write", address_width=32, data_width=128, clock_domain="sys")

        if self.async_npu:
            self.npu_rd = LiteDRAMNativePort("read",  address_width=32, data_width=128, clock_domain="npu")
            self.npu_wr = LiteDRAMNativePort("write", address_width=32, data_width=128, clock_domain="npu")
            self.submodules.rd_cdc = LiteDRAMNativePortCDC(
                self.npu_rd, self.sys_rd, cmd_depth=32, wdata_depth=32, rdata_depth=64,
            )
            self.submodules.wr_cdc = LiteDRAMNativePortCDC(
                self.npu_wr, self.sys_wr, cmd_depth=32, wdata_depth=32, rdata_depth=64,
            )
            self.submodules.core = core = LiteXNNCore(
                cfg          = cfg,
                rd_port      = self.npu_rd,
                wr_port      = self.npu_wr,
                sys_wr_port  = self.sys_wr,
                fifo_depth   = 32,
                clock_domain = "npu",
            )
        else:
            self.submodules.core = core = LiteXNNCore(
                cfg          = cfg,
                rd_port      = self.sys_rd,
                wr_port      = self.sys_wr,
                fifo_depth   = 32,
                clock_domain = "sys",
            )

        self.csr_if = csr_if = csr_bus.Interface(data_width=32, address_width=14)
        self.submodules.csr_bank = csr_bus.CSRBank(core.get_csrs(), address=0, bus=csr_if)

        # External `cd_sys` CSR bus & top-level interrupt IOs.
        self.csr_adr   = Signal(14)
        self.csr_we    = Signal()
        self.csr_re    = Signal()
        self.csr_dat_w = Signal(32)
        self.csr_dat_r = Signal(32)
        self.irq       = Signal()

        # Cycle-accurate `cd_sys` white-box assertion probes for Contracts 3, 4 & 5.
        self.probe_irq_fence_done     = Signal()
        self.probe_irq_err_halt       = Signal()
        self.probe_cmdq_busy          = Signal()
        self.probe_cmdq_idle          = Signal()
        self.probe_cmdq_err           = Signal()
        self.probe_cmdq_rptr          = Signal(32)
        self.probe_cmdq_seq           = Signal(32)
        self.probe_fence_set_pulse    = Signal()
        self.probe_w1c_set_coincident = Signal()
        self.probe_dma_draining       = Signal()
        self.probe_dma_inflight       = Signal(16)

        # External `cd_sys` 64 GiB DRAM NativePort IOs.
        self.rd_cmd_valid   = Signal()
        self.rd_cmd_ready   = Signal()
        self.rd_cmd_addr    = Signal(32)
        self.rd_rdata_valid = Signal()
        self.rd_rdata_ready = Signal()
        self.rd_rdata_data  = Signal(128)
        self.wr_cmd_valid   = Signal()
        self.wr_cmd_ready   = Signal()
        self.wr_cmd_addr    = Signal(32)
        self.wr_wdata_valid = Signal()
        self.wr_wdata_ready = Signal()
        self.wr_wdata_we    = Signal(16)
        self.wr_wdata_data  = Signal(128)

        eng = core.engine
        w1c_fence_active = Signal()
        if self.async_npu:
            fence_pulse_sys = (
                ~eng.ctrl.fields.soft_reset & ~core.cmdq.ctrl.fields.abort &
                self.probe_irq_fence_done  # Replaced below if direct pulse exists; see comb wiring
            )
            del fence_pulse_sys
            # In `_EngineCDCBridge` (`cd_sys`), `irq_status.fields.fence_done` rises 1 cycle after the
            # internal `fence_set_pulse_sys`; detect rising/pulse via `w1c` coincidence or `sys_completed_seq` delta.
            prev_seq_sys = Signal(32)
            self.sync.sys += prev_seq_sys.eq(core.cmdq.completed_seq.status)
            fence_pulse_probe = (core.cmdq.completed_seq.status != prev_seq_sys)
        else:
            fence_pulse_probe = eng.fence_done_pulse_o

        self.comb += [
            csr_if.adr.eq(self.csr_adr),
            csr_if.we.eq(self.csr_we),
            csr_if.re.eq(self.csr_re),
            csr_if.dat_w.eq(self.csr_dat_w),
            self.csr_dat_r.eq(csr_if.dat_r),
            self.irq.eq(core.irq),

            w1c_fence_active.eq(eng.irq_status.re & eng.irq_status.r[0]),
            self.probe_irq_fence_done.eq(eng.irq_status.fields.fence_done),
            self.probe_irq_err_halt.eq(eng.irq_status.fields.err_halt),
            self.probe_cmdq_busy.eq(core.cmdq.status.fields.busy),
            self.probe_cmdq_idle.eq(core.cmdq.status.fields.idle),
            self.probe_cmdq_err.eq(core.cmdq.status.fields.err),
            self.probe_cmdq_rptr.eq(core.cmdq.rptr.status),
            self.probe_cmdq_seq.eq(core.cmdq.completed_seq.status),
            self.probe_fence_set_pulse.eq(fence_pulse_probe),
            self.probe_w1c_set_coincident.eq(w1c_fence_active & fence_pulse_probe),
            self.probe_dma_draining.eq(core.dma.draining),
            self.probe_dma_inflight.eq(core.dma.rd_inflight_beats),

            self.rd_cmd_valid.eq(self.sys_rd.cmd.valid),
            self.sys_rd.cmd.ready.eq(self.rd_cmd_ready),
            self.rd_cmd_addr.eq(self.sys_rd.cmd.addr),
            self.sys_rd.rdata.valid.eq(self.rd_rdata_valid),
            self.rd_rdata_ready.eq(self.sys_rd.rdata.ready),
            self.sys_rd.rdata.data.eq(self.rd_rdata_data),

            self.wr_cmd_valid.eq(self.sys_wr.cmd.valid),
            self.sys_wr.cmd.ready.eq(self.wr_cmd_ready),
            self.wr_cmd_addr.eq(self.sys_wr.cmd.addr),
            self.wr_wdata_valid.eq(self.sys_wr.wdata.valid),
            self.sys_wr.wdata.ready.eq(self.wr_wdata_ready),
            self.wr_wdata_we.eq(self.sys_wr.wdata.we),
            self.wr_wdata_data.eq(self.sys_wr.wdata.data),
        ]

    def ios(self) -> set:
        ports = {
            self.cd_sys.clk, self.cd_sys.rst,
            self.csr_adr, self.csr_we, self.csr_re, self.csr_dat_w, self.csr_dat_r, self.irq,
            self.probe_irq_fence_done, self.probe_irq_err_halt,
            self.probe_cmdq_busy, self.probe_cmdq_idle, self.probe_cmdq_err,
            self.probe_cmdq_rptr, self.probe_cmdq_seq,
            self.probe_fence_set_pulse, self.probe_w1c_set_coincident,
            self.probe_dma_draining, self.probe_dma_inflight,
            self.rd_cmd_valid, self.rd_cmd_ready, self.rd_cmd_addr,
            self.rd_rdata_valid, self.rd_rdata_ready, self.rd_rdata_data,
            self.wr_cmd_valid, self.wr_cmd_ready, self.wr_cmd_addr,
            self.wr_wdata_valid, self.wr_wdata_ready, self.wr_wdata_we, self.wr_wdata_data,
        }
        if self.async_npu:
            ports.update({self.cd_npu.clk, self.cd_npu.rst})
        return ports


# Sparse 64-Bit Physical DRAM Staging & Vivado `xsim` Helpers --------------------------------------

class _SparseDRAMImage:
    """Sparse 16-byte-aligned 64-bit physical DRAM image emitted/parsed as `(word_addr, hex128)` lines."""

    def __init__(self) -> None:
        self.words: dict[int, bytearray] = {}

    def write_bytes(self, phys_byte_addr: int, payload: bytes | bytearray) -> None:
        raw = bytes(payload)
        for off, bval in enumerate(raw):
            addr = phys_byte_addr + off
            widx = addr >> 4
            slot = self.words.get(widx)
            if slot is None:
                slot = bytearray(16)
                self.words[widx] = slot
            slot[addr & 0xF] = bval

    def read_bytes(self, phys_byte_addr: int, length: int) -> bytes:
        out = bytearray(length)
        for off in range(length):
            addr = phys_byte_addr + off
            slot = self.words.get(addr >> 4)
            if slot is not None:
                out[off] = slot[addr & 0xF]
        return bytes(out)

    def dump_init_file(self, path: Path) -> None:
        lines = [
            f"{widx:016x} {int.from_bytes(self.words[widx], 'little'):032x}"
            for widx in sorted(self.words.keys())
        ]
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    @classmethod
    def load_dump_file(cls, path: Path) -> "_SparseDRAMImage":
        img = cls()
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            w_hex, d_hex = line.split()
            img.words[int(w_hex, 16)] = bytearray(int(d_hex, 16).to_bytes(16, "little"))
        return img


def _vivado_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = f"{VIVADO_BIN}:/root/conda_envs/litexR1/bin:{env.get('PATH', '')}"
    if os.path.isdir("/usr/lib/x86_64-linux-gnu"):
        env["LIBRARY_PATH"] = f"/usr/lib/x86_64-linux-gnu:{env.get('LIBRARY_PATH', '')}".rstrip(":")
    return env


def _run_vivado_cmd(cmd: list[str], cwd: Path) -> str:
    proc = subprocess.run(cmd, cwd=str(cwd), env=_vivado_env(), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Vivado command failed ({' '.join(cmd)}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout + proc.stderr


def _make_op_set_base_desc(space_id: int, base64: int, *, irq_fence: int = 0) -> HWTileDesc:
    return HWTileDesc(
        in_base        = int(base64) & 0xFFFF_FFFF,
        weight_base    = (int(base64) >> 32) & 0xFFFF_FFFF,
        addr_space_cfg = pack_addr_space_cfg(
            op_space_id = int(space_id),
            irq_fence   = int(irq_fence),
            desc_opcode = int(DescOpcode.OP_SET_BASE),
        ),
    )


def _make_op_nop_fence_desc(*, irq_fence: int = 1) -> HWTileDesc:
    return HWTileDesc(
        addr_space_cfg = pack_addr_space_cfg(
            irq_fence   = int(irq_fence),
            desc_opcode = int(DescOpcode.OP_NOP_FENCE),
        ),
    )


# Shared SystemVerilog Sparse 64-Bit DRAM Slave (with Delayed Write-Drain & Ring Guard Monitor) ----

_SV_SPARSE_DRAM_V2 = r"""
module sparse_dram_64b_v2 (
    input  wire         clk,
    input  wire         rst,
    input  wire         freeze_cmd,
    input  wire         freeze_rdata,
    input  wire         poison_rdata,
    input  wire         deterministic_no_stall,
    input  wire [7:0]   wr_drain_delay,
    input  wire [31:0]  seed_in,
    input  wire         seed_load,
    input  wire         guard_en,
    input  wire [31:0]  guard_lo_widx,
    input  wire [31:0]  guard_hi_widx,
    input  wire         rd_cmd_valid,
    output wire         rd_cmd_ready,
    input  wire [31:0]  rd_cmd_addr,
    output reg          rd_rdata_valid,
    input  wire         rd_rdata_ready,
    output reg  [127:0] rd_rdata_data,
    input  wire         wr_cmd_valid,
    output wire         wr_cmd_ready,
    input  wire [31:0]  wr_cmd_addr,
    input  wire         wr_wdata_valid,
    output wire         wr_wdata_ready,
    input  wire [15:0]  wr_wdata_we,
    input  wire [127:0] wr_wdata_data,
    output reg  [31:0]  inflight_q_cnt,
    output reg  [31:0]  pending_wr_cnt,
    output reg  [31:0]  guard_hits
);
    bit [127:0] mem [longint unsigned];

    reg [31:0] rd_q [0:255];
    reg [3:0]  rd_l [0:255];
    reg [31:0] wr_q [0:255];
    reg [7:0]  wr_l [0:255];
    integer rh = 0, rt = 0, rc = 0;
    integer wh = 0, wt = 0, wc = 0;
    integer k;
    reg [31:0] lfsr = 32'hA5A5_2026;

    wire allow_rd_cmd = deterministic_no_stall || (lfsr[2] | lfsr[0]);
    wire allow_wr_cmd = deterministic_no_stall || (lfsr[3] | lfsr[1]);
    wire allow_wr_dat = deterministic_no_stall || (lfsr[4] | lfsr[0]);
    wire allow_rd_pop = deterministic_no_stall || (lfsr[5] | lfsr[1]);

    assign rd_cmd_ready   = (!freeze_cmd) && (rc < 240) && allow_rd_cmd;
    assign wr_cmd_ready   = (!freeze_cmd) && (wc < 240) && allow_wr_cmd;
    assign wr_wdata_ready = (!freeze_cmd) && (wc > 0)   && (wr_l[wh] == 8'd0) && allow_wr_dat;

    wire rd_ret_fire = rd_rdata_valid && rd_rdata_ready;
    wire can_pop_rd  = (!freeze_rdata) && (rc > 0) && (rd_l[rh] == 0) &&
                       (!rd_rdata_valid || rd_rdata_ready) && allow_rd_pop;
    wire rd_cmd_fire = rd_cmd_valid && rd_cmd_ready;

    always @(posedge clk) begin
        if (rst) begin
            rd_rdata_valid <= 1'b0;
            rd_rdata_data  <= 128'd0;
            inflight_q_cnt <= 32'd0;
            pending_wr_cnt <= 32'd0;
            guard_hits     <= 32'd0;
            rh <= 0; rt <= 0; rc <= 0;
            wh <= 0; wt <= 0; wc <= 0;
            lfsr <= (seed_in != 32'd0) ? seed_in : 32'hA5A5_2026;
        end else begin
            if (seed_load)
                lfsr <= seed_in;
            else
                lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};

            if (guard_en && rd_cmd_fire &&
                (rd_cmd_addr >= guard_lo_widx) && (rd_cmd_addr < guard_hi_widx)) begin
                guard_hits <= guard_hits + 32'd1;
                $fatal(1, "RING OOB PREFETCH DETECTED at word_addr=0x%08x in guard [0x%08x, 0x%08x)!",
                       rd_cmd_addr, guard_lo_widx, guard_hi_widx);
            end

            if (!freeze_rdata) begin
                for (k = 0; k < rc; k = k + 1)
                    if (rd_l[(rh + k) % 256] > 0)
                        rd_l[(rh + k) % 256] <= rd_l[(rh + k) % 256] - 4'd1;
            end

            for (k = 0; k < wc; k = k + 1)
                if (wr_l[(wh + k) % 256] > 0)
                    wr_l[(wh + k) % 256] <= wr_l[(wh + k) % 256] - 8'd1;

            if (can_pop_rd) begin
                longint unsigned widx;
                widx = longint'(rd_q[rh]);
                rd_rdata_valid <= 1'b1;
                if (poison_rdata)
                    rd_rdata_data <= 128'hDEAD_BEEF_CAFE_F00D_BAD0_C0DE_7777_9999;
                else if (mem.exists(widx))
                    rd_rdata_data <= mem[widx];
                else
                    rd_rdata_data <= 128'd0;
                rh <= (rh + 1) % 256;
            end else if (rd_ret_fire) begin
                rd_rdata_valid <= 1'b0;
            end

            if (rd_cmd_fire) begin
                rd_q[rt] <= rd_cmd_addr;
                rd_l[rt] <= deterministic_no_stall ? 4'd1 : (4'd1 + lfsr[7:6]);
                rt <= (rt + 1) % 256;
            end

            case ({rd_cmd_fire, can_pop_rd})
                2'b10: rc <= rc + 1;
                2'b01: rc <= rc - 1;
                default: ;
            endcase
            inflight_q_cnt <= rc + (rd_rdata_valid ? 32'd1 : 32'd0);

            if (wr_cmd_valid && wr_cmd_ready) begin
                wr_q[wt] <= wr_cmd_addr;
                wr_l[wt] <= wr_drain_delay;
                wt <= (wt + 1) % 256;
            end
            if (wr_wdata_valid && wr_wdata_ready) begin
                longint unsigned ww;
                bit [127:0] cur_w;
                ww = longint'(wr_q[wh]);
                cur_w = mem.exists(ww) ? mem[ww] : 128'd0;
                for (k = 0; k < 16; k = k + 1)
                    if (wr_wdata_we[k])
                        cur_w[k*8 +: 8] = wr_wdata_data[k*8 +: 8];
                mem[ww] = cur_w;
                wh <= (wh + 1) % 256;
            end
            case ({wr_cmd_valid && wr_cmd_ready, wr_wdata_valid && wr_wdata_ready})
                2'b10: begin wc <= wc + 1; pending_wr_cnt <= wc + 1; end
                2'b01: begin wc <= wc - 1; pending_wr_cnt <= wc - 1; end
                default: pending_wr_cnt <= wc;
            endcase
        end
    end
endmodule
"""


# Multi-Model `SPATIAL2D + FUSED_LUT` Workload Builder (Identical 32-Bit Local Offsets) ------------

def _build_spatial2d_lut_model_variant(
    rng:        np.random.Generator,
    c_sw:       HostCSWRuntime,
    cfg:        HardwareConfig,
    *,
    bias_scale: int,
    lut_xor:    int,
    out_zp:     int,
) -> tuple[bytes, bytes, bytes, bytes, bytes]:
    """Build `(img_bytes, wp_bytes, epi_bytes, lut_bytes, golden_out_bytes)` for `6x8x16` `3x3` Conv+LUT.

    Splits across 3 spatial tiles (`oh_start = 0, 2, 4`, `m_valid = 16` each) so `Spatial2DUnit`'s
    on-chip line buffer actively caches and shares boundary input rows across tiles, while
    `EpilogueParamBuffer` and `LutTableBuffer` stay resident under `REUSE_EPI=1, REUSE_LUT=1`.
    """
    img = rng.integers(-105, 105, size=(6, 8, 16), dtype=np.int8)
    w   = rng.integers(-38,  38,  size=(16, 3, 3, 16), dtype=np.int8)
    wp, _, k_pad = pack_spatial_im2col_weights_to_tiles(
        w.reshape(16, -1), kh=3, kw=3, c_in_g=16, tile_n=16, tile_k=16, simd_k=8,
    )
    m_v, r_v = quantize_multiplier(rng.uniform(0.008, 0.024, size=16))
    epi = b"".join(
        ChannelEpilogue(int((c - 7) * bias_scale), int(m_v[c]), int(r_v[c]), 0).pack()
        for c in range(16)
    )
    lut = bytes(((idx * 13 + 37) ^ lut_xor) & 0xFF for idx in range(256))

    sw_buf  = AlignedBuffer(32 * 1024)
    b_in    = sw_buf.addr + 0x0000
    b_w     = sw_buf.addr + 0x1000
    b_epi   = sw_buf.addr + 0x3000
    b_lut   = sw_buf.addr + 0x3400
    b_out   = sw_buf.addr + 0x4000
    ctypes.memmove(b_in,  img.tobytes(), img.nbytes)
    ctypes.memmove(b_w,   wp.tobytes(),  wp.nbytes)
    ctypes.memmove(b_epi, epi,           len(epi))
    ctypes.memmove(b_lut, lut,           len(lut))
    ctypes.memset(b_out,  0,             6 * 8 * 16)

    for t_idx, oh_s in enumerate((0, 2, 4)):
        rc, _, _ = c_sw.run_tile(
            CTileDesc(
                op_mode        = int(HWOpMode.GEMM),
                accum_init     = 1,
                accum_out      = 1,
                per_channel    = 1,
                in_dtype       = int(DType.INT8),
                w_dtype        = int(DType.INT8),
                out_dtype      = int(DType.INT8),
                fused_lut      = 1,
                spatial_im2col = 1,
                m_valid        = 16,
                in_base        = b_in,
                weight_base    = b_w,
                epi_base       = b_epi,
                lut_base       = b_lut,
                out_base       = b_out + t_idx * 256,
                in_row_stride  = 16,
                out_row_stride = 16,
                k_len          = k_pad,
                spatial_cfg    = (6 << 16) | 8,
                window_cfg     = pack_win_cfg(3, 3, 1, 1, 1, 1),
                pad_zp_cfg     = pack_pad_zp(1, 1, 0, 0),
                tile_coord     = (8 << 16) | oh_s,
                in2_raw_u32    = (0 << 16) | 1,  # `ow_start = 0, c_blocks = 1`
                out_zp         = out_zp,
                clamp_min      = -128,
                clamp_max      = 127,
            ),
            cfg=cfg,
        )
        if rc != LITEXNN_OK:
            raise RuntimeError(f"HostCSWRuntime Spatial2D+LUT golden failed with rc={rc}")

    return img.tobytes(), wp.tobytes(), epi, lut, ctypes.string_at(b_out, 6 * 8 * 16)


def _make_spatial2d_lut_reuse_tiles(
    *,
    space_id:  int,
    in_off:    int,
    w_off:     int,
    epi_off:   int,
    lut_off:   int,
    out_off:   int,
    out_zp:    int,
    end_fence: bool = False,
) -> list[HWTileDesc]:
    """Create 3 `SPATIAL2D + FUSED_LUT` tiles with `REUSE_EPI=1, REUSE_LUT=1, SP_CACHE_RESET=0`."""
    q_word = (
        pack_quant_word(out_zp, -128, 127) |
        int(TileFlags.REUSE_EPI) |
        int(TileFlags.REUSE_LUT)
    )  # Note: `SP_CACHE_RESET` intentionally kept `0` on ALL tiles to force hardware auto-invalidation!
    tiles: list[HWTileDesc] = []
    for t_idx, oh_s in enumerate((0, 2, 4)):
        is_last = (t_idx == 2)
        tiles.append(
            HWTileDesc(
                flags          = pack_flags_word(
                    op_mode=HWOpMode.GEMM, per_channel=1, m_valid=16, fused_lut=1, spatial_im2col=1,
                ),
                in_base        = in_off,
                weight_base    = w_off,
                epi_base       = epi_off,
                out_base       = out_off + t_idx * 256,
                in_row_stride  = 16,
                out_row_stride = 16,
                k_len          = 3 * 3 * 16,  # `144` (multiple of `TILE_K=16`)
                quant_cfg      = q_word,
                in2_base       = (0 << 16) | 1,
                in2_stride     = lut_off,
                spatial_cfg    = (6 << 16) | 8,
                window_cfg     = pack_win_cfg(3, 3, 1, 1, 1, 1),
                pad_zp_cfg     = pack_pad_zp(1, 1, 0, 0),
                tile_coord     = (8 << 16) | oh_s,
                addr_space_cfg = pack_addr_space_cfg(
                    in_space     = space_id,
                    weight_space = space_id,
                    epi_space    = space_id,
                    out_space    = space_id,
                    lut_space    = space_id,
                    irq_fence    = (1 if (end_fence and is_last) else 0),
                ),
            )
        )
    return tiles


# Main Phase 1B Verification Test Suite ------------------------------------------------------------

class TestV4Phase1BCmdRingV2AndCDC(unittest.TestCase):
    """Vivado `xsim` + static AST / `csr.csv` verification suite for LiteXNN v4 Phase 1B."""

    @classmethod
    def setUpClass(cls) -> None:
        _WORK_ROOT.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(dir=_WORK_ROOT, prefix="xsim_phase1b_")
        cls.work_dir = Path(cls._tmp.name)
        cls.c_sw = HostCSWRuntime(cls.work_dir / "c_sw")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    # ----------------------------------------------------------------------------------------------
    # Contract 7: Static AST & Dual-SoC (`sys` vs `cd_npu`) `csr.csv` Cleanliness Assertions
    # ----------------------------------------------------------------------------------------------

    def test_01_ast_and_csr_csv_single_source_of_truth(self) -> None:
        """Verify Contract 7: zero `SchedulerCSR`/`EventManager`, single-source CSRs & 1:1 `csr.csv`."""
        forbidden_symbols = {"SchedulerCSR", "EventManager", "EventSourceProcess", "EventSourcePulse", "EventSourceLevel"}
        csr_ctor_names    = {"CSRStorage", "CSRStatus", "DevReadbackCSRStorage"}

        # 1. Scan all `.py` files under `core/` and `soc/` for forbidden legacy scheduler/IRQ symbols.
        offenders: list[str] = []
        for sub in ("core", "soc"):
            for py_path in sorted((_REPO_ROOT / sub).rglob("*.py")):
                tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
                rel  = py_path.relative_to(_REPO_ROOT)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Name) and node.id in forbidden_symbols:
                        offenders.append(f"{rel}:{node.lineno}: Name({node.id})")
                    elif isinstance(node, ast.Attribute) and node.attr in forbidden_symbols:
                        offenders.append(f"{rel}:{node.lineno}: Attr({node.attr})")
                    elif isinstance(node, ast.ClassDef) and node.name in forbidden_symbols:
                        offenders.append(f"{rel}:{node.lineno}: ClassDef({node.name})")
                    elif isinstance(node, ast.ImportFrom):
                        for alias in node.names:
                            if alias.name in forbidden_symbols:
                                offenders.append(f"{rel}:{node.lineno}: Import({alias.name})")
        self.assertEqual(offenders, [], "Forbidden legacy SchedulerCSR/EventManager found:\n" + "\n".join(offenders))

        # 2. Assert `TileEngine` (`core/engine.py`) & `_EngineCDCBridge` (`soc/integration.py`) both
        #    call `attach_engine_csrs(...)` and contain zero manual `CSRStorage`/`CSRStatus` calls.
        for rel_file, cls_name in (("core/engine.py", "TileEngine"), ("soc/integration.py", "_EngineCDCBridge")):
            tree = ast.parse((_REPO_ROOT / rel_file).read_text(encoding="utf-8"), filename=rel_file)
            cls_nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name]
            self.assertEqual(len(cls_nodes), 1, f"Missing class {cls_name} in {rel_file}")
            cls_node = cls_nodes[0]

            calls_attach = False
            manual_csrs: list[str] = []
            for node in ast.walk(cls_node):
                if isinstance(node, ast.Call):
                    fn_name = (
                        node.func.id if isinstance(node.func, ast.Name) else
                        node.func.attr if isinstance(node.func, ast.Attribute) else
                        ""
                    )
                    if fn_name == "attach_engine_csrs":
                        calls_attach = True
                    elif fn_name in csr_ctor_names:
                        manual_csrs.append(f"{rel_file}:{node.lineno}:{fn_name}")
            self.assertTrue(calls_attach, f"{cls_name} in {rel_file} does not call attach_engine_csrs()!")
            self.assertEqual(
                manual_csrs, [],
                f"{cls_name} in {rel_file} duplicates CSR declarations outside core/csr_defs.py: {manual_csrs}",
            )

        # 3. Elaborate both `clock_domain='sys'` and `clock_domain='npu'` SoCs and compare `csr.csv`.
        class _DummyCrossbar:
            def get_port(self, mode: str = "read", data_width: int = 128, clock_domain: str = "sys"):
                return LiteDRAMNativePort(
                    mode=mode, address_width=29, data_width=data_width, clock_domain=clock_domain,
                )

        class _DummySDRAM:
            def __init__(self) -> None:
                self.crossbar = _DummyCrossbar()

        def build_csr_map(cd_name: str) -> tuple[list[tuple[str, int, int, str]], dict[str, str]]:
            plat = GenericPlatform("sim", [], [])
            soc  = SoCMini(plat, clk_freq=int(100e6), csr_data_width=32)
            soc.cd_sys = ClockDomain("sys")
            if cd_name != "sys":
                soc.clock_domains.cd_npu = ClockDomain(cd_name)
            soc.sdram = _DummySDRAM()
            add_litexnn(
                soc,
                mode                = "native",
                features            = HWFeature.CNN,
                onchip_arena_kb     = 64,
                clock_domain        = cd_name,
                npu_clk_freq        = (133_333_333 if cd_name != "sys" else None),
                with_irq            = True,
                vram_bytes          = 0x0000_0002_0000_0000,
                mem_is_device_local = True,
            )
            soc.finalize()
            csv_text = get_csr_csv(
                csr_regions = soc.csr.regions,
                constants   = soc.constants,
                mem_regions = soc.bus.regions,
            )
            out_dir = self.work_dir / f"csr_soc_{cd_name}"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "csr.csv").write_text(csv_text, encoding="utf-8")

            regs: list[tuple[str, int, int, str]] = []
            consts: dict[str, str] = {}
            for row in csv.reader(csv_text.splitlines()):
                if not row or row[0].startswith("#"):
                    continue
                if row[0] == "csr_register" and row[1].startswith("litexnn_"):
                    regs.append((row[1], int(row[2], 0), int(row[3], 0), row[4]))
                elif row[0] == "constant" and row[1].startswith("LITEXNN_"):
                    consts[row[1]] = row[2]
            return regs, consts

        regs_sys, consts_sys = build_csr_map("sys")
        regs_npu, consts_npu = build_csr_map("npu")

        self.assertEqual(len(regs_sys), 55, f"Expected 55 LiteXNN CSRs (0x00..0xD8), got {len(regs_sys)}")
        self.assertEqual(regs_sys, regs_npu, "LiteXNN CSR table mismatch between sys and cd_npu SoCs!")
        base_addr = regs_sys[0][1]
        self.assertEqual(regs_sys[0][0],  "litexnn_engine_caps0")
        self.assertEqual(regs_sys[-1][0], "litexnn_cmdq_err_idx")
        self.assertEqual(regs_sys[-1][1] - base_addr, CSR_CMDQ_ERR_IDX_OFF)
        for r_name, _, _, _ in regs_sys:
            self.assertNotIn("scheduler", r_name)
            self.assertFalse(r_name.startswith("litexnn_ev_"), f"Unexpected EventManager CSR: {r_name}")
        self.assertNotIn("LITEXNN_INTERRUPT", set(consts_sys) ^ set(consts_npu))

    # ----------------------------------------------------------------------------------------------
    # Snapshot 1 (`cd_sys`): Contracts 1, 2, 4 & 6 in Real Vivado `xsim`
    # ----------------------------------------------------------------------------------------------

    def test_02_xsim_sync_streaming_wrap_aba_w1c_and_topology(self) -> None:
        """Verify Contracts 1, 2, 4 & 6 on real `LiteXNNCore(sys) + CSRBank` in Vivado `xsim`."""
        if not is_vivado_xsim_available():
            self.skipTest("Vivado xsim binaries not installed.")

        rng     = np.random.default_rng(202612081)
        sim_dir = self.work_dir / "snap_sync_phase1b"
        sim_dir.mkdir(parents=True, exist_ok=True)

        dut  = _Phase1BCoreCSRWrapper(async_npu=False, features=HWFeature.FULL)
        vout = verilog.convert(dut, ios=dut.ios(), name="phase1b_sync_dut")
        (sim_dir / "phase1b_sync_dut.v").write_text(str(vout), encoding="utf-8")

        dram = _SparseDRAMImage()

        # --------------------------------------------------------------------------------------
        # A. Stage Contract 1 (`>4GB` Circular Ring at `0x2_4000_0000`, `ring_order = 5` -> 32 slots,
        #    76 distinct GEMM tiles streamed across TWO `31 -> 0` wraps + poison tail sentinel).
        # --------------------------------------------------------------------------------------
        RING_PHYS_BASE  = 0x0000_0002_4000_0000  # >4 GiB (`9 GiB`)
        RING_TAIL_GUARD = RING_PHYS_BASE + 32 * 64  # `0x2_4000_0800` (immediately after slot 31!)
        C1_DATA_BASE    = 0x0000_0001_4000_0000  # `BASE_REG[2]` (`5 GiB`)
        C1_OUT_BASE     = 0x0000_0001_8000_0000  # `BASE_REG[3]` (`6 GiB`)
        NUM_STREAM_DESCS = 76

        # Fill 1 KiB guard zone right at `[RING_TAIL_GUARD, RING_TAIL_GUARD + 1024)` with poison words.
        poison_1k = b"\xDE\xC0\xAD\xDE\x0D\xF0\xD0\xBA\xBE\xBA\xFE\xCA\xEF\xBE\xAD\xDE" * 64
        dram.write_bytes(RING_TAIL_GUARD, poison_1k)

        w_c1 = rng.integers(-45, 45, size=(16, 16), dtype=np.int8)
        wp_c1, _, _ = pack_weights_nhwc_to_tiles(w_c1, tile_n=16, tile_k=16, simd_k=8)
        m_v, r_v = quantize_multiplier(rng.uniform(0.010, 0.025, size=16))
        epi_c1 = b"".join(
            ChannelEpilogue(int((c - 8) * 17), int(m_v[c]), int(r_v[c]), 0).pack()
            for c in range(16)
        )
        dram.write_bytes(C1_DATA_BASE + 0x0000, wp_c1.tobytes())
        dram.write_bytes(C1_DATA_BASE + 0x0400, epi_c1)

        sw_buf = AlignedBuffer(128 * 1024)
        ctypes.memmove(sw_buf.addr + 0x0000, wp_c1.tobytes(), wp_c1.nbytes)
        ctypes.memmove(sw_buf.addr + 0x0400, epi_c1,          len(epi_c1))

        c1_descs_bytes: list[bytes] = []
        c1_golden:      list[bytes] = []
        for idx in range(NUM_STREAM_DESCS):
            x_i    = rng.integers(-110, 110, size=(16, 16), dtype=np.int8)
            in_off = 0x1000 + idx * 256
            ou_off = idx * 256
            dram.write_bytes(C1_DATA_BASE + in_off, x_i.tobytes())
            ctypes.memmove(sw_buf.addr + 0x1000, x_i.tobytes(), 256)
            ctypes.memset(sw_buf.addr + 0x2000,  0,             256)
            zp_i = int((idx % 11) - 5)
            rc, _, _ = self.c_sw.run_tile(
                CTileDesc(
                    op_mode=int(HWOpMode.GEMM), accum_init=1, accum_out=1, per_channel=1,
                    in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                    in_base=sw_buf.addr + 0x1000, weight_base=sw_buf.addr + 0x0000,
                    epi_base=sw_buf.addr + 0x0400, out_base=sw_buf.addr + 0x2000,
                    in_row_stride=16, out_row_stride=16, k_len=16,
                    out_zp=zp_i, clamp_min=-128, clamp_max=127,
                ),
                cfg=dut.cfg,
            )
            self.assertEqual(rc, LITEXNN_OK)
            c1_golden.append(ctypes.string_at(sw_buf.addr + 0x2000, 256))

            is_final = (idx == NUM_STREAM_DESCS - 1)
            desc_i = HWTileDesc(
                flags          = pack_flags_word(op_mode=HWOpMode.GEMM, per_channel=1),
                in_base        = in_off,
                weight_base    = 0x0000,
                epi_base       = 0x0400,
                out_base       = ou_off,
                in_row_stride  = 16,
                out_row_stride = 16,
                k_len          = 16,
                quant_cfg      = pack_quant_word(zp_i, -128, 127) | int(TileFlags.REUSE_EPI),
                addr_space_cfg = pack_addr_space_cfg(
                    in_space=2, weight_space=2, epi_space=2, out_space=3,
                    irq_fence=(1 if is_final else 0),
                ),
            )
            c1_descs_bytes.append(desc_i.pack())

        # Stage all 76 64B descriptors in an auxiliary staging table at `0x2_4010_0000` so SV can copy
        # batches `[0..20) -> [20..30) -> [30..45) -> [45..70) -> [70..76)` live into the 32-slot ring!
        STAGE_C1_DESCS = 0x0000_0002_4010_0000
        for idx, raw64 in enumerate(c1_descs_bytes):
            dram.write_bytes(STAGE_C1_DESCS + idx * 64, raw64)

        # Post-abort recovery verification descriptor (writes to `C1_OUT_BASE + 0x8000`).
        post_abort_desc = HWTileDesc(
            flags          = pack_flags_word(op_mode=HWOpMode.GEMM, per_channel=1),
            in_base        = 0x1000,
            weight_base    = 0x0000,
            epi_base       = 0x0400,
            out_base       = 0x8000,
            in_row_stride  = 16,
            out_row_stride = 16,
            k_len          = 16,
            quant_cfg      = pack_quant_word(-5, -128, 127),
            addr_space_cfg = pack_addr_space_cfg(
                in_space=2, weight_space=2, epi_space=2, out_space=3, irq_fence=1,
            ),
        )
        STAGE_POST_ABORT_DESC = 0x0000_0002_4012_0000
        dram.write_bytes(STAGE_POST_ABORT_DESC, post_abort_desc.pack())

        # --------------------------------------------------------------------------------------
        # B. Stage Contract 2 (Multi-Model `OP_SET_BASE` 2-Cycle Zero-Copy & 3-Cache ABA Elimination)
        #    Model A (`0x1_0000_0000`), Model B (`0x2_0000_0000`), plus In-Place Eviction Models C & D
        #    loaded into the EXACT SAME 48-bit physical address `0x1_0000_0000`!
        #    ALL share 100% identical 32-bit offsets:
        #      `in_off = 0x1000`, `w_off = 0x2000`, `epi_off = 0x3000`, `lut_off = 0x3400`!
        # --------------------------------------------------------------------------------------
        MODEL_A_BASE = 0x0000_0001_0000_0000
        MODEL_B_BASE = 0x0000_0002_0000_0000
        EVICT_C_STG  = 0x0000_0002_2000_0000  # Copied by SV into `MODEL_A_BASE + 0x1000..0x3500`!
        EVICT_D_STG  = 0x0000_0002_3000_0000  # Copied by SV into `MODEL_A_BASE + 0x1000..0x3500`!

        in_a, wp_a, epi_a, lut_a, gold_a = _build_spatial2d_lut_model_variant(
            rng, self.c_sw, dut.cfg, bias_scale=23, lut_xor=0x5A, out_zp=-3,
        )
        in_b, wp_b, epi_b, lut_b, gold_b = _build_spatial2d_lut_model_variant(
            rng, self.c_sw, dut.cfg, bias_scale=-31, lut_xor=0xA5, out_zp=6,
        )
        in_c, wp_c, epi_c, lut_c, gold_c = _build_spatial2d_lut_model_variant(
            rng, self.c_sw, dut.cfg, bias_scale=41, lut_xor=0x3C, out_zp=-9,
        )
        in_d, wp_d, epi_d, lut_d, gold_d = _build_spatial2d_lut_model_variant(
            rng, self.c_sw, dut.cfg, bias_scale=-19, lut_xor=0xC3, out_zp=4,
        )

        for base_addr, (im_b, wp_b_arr, ep_b, lu_b) in (
            (MODEL_A_BASE, (in_a, wp_a, epi_a, lut_a)),
            (MODEL_B_BASE, (in_b, wp_b, epi_b, lut_b)),
            (EVICT_C_STG,  (in_c, wp_c, epi_c, lut_c)),
            (EVICT_D_STG,  (in_d, wp_d, epi_d, lut_d)),
        ):
            dram.write_bytes(base_addr + 0x1000, im_b)
            dram.write_bytes(base_addr + 0x2000, wp_b_arr)
            dram.write_bytes(base_addr + 0x3000, ep_b)
            dram.write_bytes(base_addr + 0x3400, lu_b)

        # Single non-stop streaming sequence `[OP_SET_BASE(A) -> A_tiles(out=0x4000) -> OP_SET_BASE(B)
        # -> B_tiles(out=0x4000) -> OP_SET_BASE(A) -> A_tiles(out=0x4400) + IRQ_FENCE]` (12 descriptors):
        aba_stream_descs = [
            _make_op_set_base_desc(1, MODEL_A_BASE),
            *_make_spatial2d_lut_reuse_tiles(
                space_id=1, in_off=0x1000, w_off=0x2000, epi_off=0x3000, lut_off=0x3400,
                out_off=0x4000, out_zp=-3, end_fence=False,
            ),
            _make_op_set_base_desc(1, MODEL_B_BASE),
            *_make_spatial2d_lut_reuse_tiles(
                space_id=1, in_off=0x1000, w_off=0x2000, epi_off=0x3000, lut_off=0x3400,
                out_off=0x4000, out_zp=6, end_fence=False,
            ),
            _make_op_set_base_desc(1, MODEL_A_BASE),
            *_make_spatial2d_lut_reuse_tiles(
                space_id=1, in_off=0x1000, w_off=0x2000, epi_off=0x3000, lut_off=0x3400,
                out_off=0x4400, out_zp=-3, end_fence=True,
            ),
        ]
        ABA_RING_BASE = 0x0000_0002_4020_0000  # `ring_order = 6` (64 slots)
        for idx, d in enumerate(aba_stream_descs):
            dram.write_bytes(ABA_RING_BASE + idx * 64, d.pack())

        # Slot `12..15`: In-place physical ABA eviction Model C via `OP_SET_BASE(1, MODEL_A_BASE)`!
        evict_c_descs = [
            _make_op_set_base_desc(1, MODEL_A_BASE),  # Same 64-bit base `0x1_0000_0000`!
            *_make_spatial2d_lut_reuse_tiles(
                space_id=1, in_off=0x1000, w_off=0x2000, epi_off=0x3000, lut_off=0x3400,
                out_off=0x4800, out_zp=-9, end_fence=True,
            ),
        ]
        for idx, d in enumerate(evict_c_descs):
            dram.write_bytes(ABA_RING_BASE + (12 + idx) * 64, d.pack())

        # Slot `16..18`: In-place physical ABA eviction Model D via DIRECT CSR WRITE to `BASE_REG1_LO`
        # (NO `OP_SET_BASE` descriptor in queue, `REUSE_EPI=1, REUSE_LUT=1, SP_CACHE_RESET=0`!)
        evict_d_descs = _make_spatial2d_lut_reuse_tiles(
            space_id=1, in_off=0x1000, w_off=0x2000, epi_off=0x3000, lut_off=0x3400,
            out_off=0x4C00, out_zp=4, end_fence=True,
        )
        for idx, d in enumerate(evict_d_descs):
            dram.write_bytes(ABA_RING_BASE + (16 + idx) * 64, d.pack())

        # Slot `19`: Illegal `OP_SET_BASE(target_space=7)` (`AddrSpaceID.ONCHIP`) -> `cfg_err`!
        dram.write_bytes(ABA_RING_BASE + 19 * 64, _make_op_set_base_desc(AddrSpaceID.ONCHIP, 0x1000).pack())

        # W1C & Coincident Collision Ring (`0x2_4030_0000`, `ring_order = 5`):
        #   Slot 0..2: 3 GEMM tiles with `IRQ_FENCE = 0` (must NEVER assert `fence_done` or `irq`!)
        #   Slot 3:    `OP_NOP_FENCE(IRQ_FENCE = 1)` (Trial 1 calibration & W1C mask tests)
        #   Slot 4:    `OP_NOP_FENCE(IRQ_FENCE = 1)` (Trial 2 exact same-cycle `W1C` + `fence_done`!)
        W1C_RING_BASE = 0x0000_0002_4030_0000
        for idx in range(3):
            no_irq_desc = HWTileDesc(
                flags          = pack_flags_word(op_mode=HWOpMode.GEMM, per_channel=1),
                in_base        = 0x1000 + idx * 256,
                weight_base    = 0x0000,
                epi_base       = 0x0400,
                out_base       = 0x9000 + idx * 256,
                in_row_stride  = 16,
                out_row_stride = 16,
                k_len          = 16,
                quant_cfg      = pack_quant_word(int((idx % 11) - 5), -128, 127),
                addr_space_cfg = pack_addr_space_cfg(
                    in_space=2, weight_space=2, epi_space=2, out_space=3, irq_fence=0,
                ),
            )
            dram.write_bytes(W1C_RING_BASE + idx * 64, no_irq_desc.pack())
        dram.write_bytes(W1C_RING_BASE + 3 * 64, _make_op_nop_fence_desc(irq_fence=1).pack())
        dram.write_bytes(W1C_RING_BASE + 4 * 64, _make_op_nop_fence_desc(irq_fence=1).pack())

        # --------------------------------------------------------------------------------------
        # C. Section 3 Special Deep Check: All 5 Write-Producing Hardware Datapaths
        #    (`GEMM`, `PointwiseEngine`, `DMA2DOpEngine`, `TileTransposeUnit`, `NormReduceEngine`)
        #    under heavy 24-cycle `wr_drain_delay` IMMEDIATELY followed back-to-back by
        #    `OP_SET_BASE(out_space=4, NEXT_64B_BASE)` (`out_base = 0x0000` on every tile)!
        #    Proves `OP_SET_BASE` NEVER clobbers in-flight / draining write addresses of Tile `i`!
        # --------------------------------------------------------------------------------------
        WR_SAFETY_RING = 0x0000_0002_4040_0000
        OUT_BASE_GEMM  = 0x0000_0001_C000_0000
        OUT_BASE_PW    = 0x0000_0001_D000_0000
        OUT_BASE_DMA   = 0x0000_0001_E000_0000
        OUT_BASE_TR    = 0x0000_0001_F000_0000
        OUT_BASE_LN    = 0x0000_0002_1000_0000
        OUT_BASE_GUARD = 0x0000_0002_5000_0000  # Sentinel target: MUST remain 100% untouched `0xAA`!
        dram.write_bytes(OUT_BASE_GUARD, b"\xAA" * 512)

        # (1) `GEMM` (`16x16` at `C1_DATA_BASE + 0x1000` -> `exp = c1_golden[0]`):
        d_ws_gemm = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.GEMM, per_channel=1),
            in_base=0x1000, weight_base=0x0000, epi_base=0x0400, out_base=0x0000,
            in_row_stride=16, out_row_stride=16, k_len=16,
            quant_cfg=pack_quant_word(-5, -128, 127),
            addr_space_cfg=pack_addr_space_cfg(in_space=2, weight_space=2, epi_space=2, out_space=4),
        )

        # (2) `PointwiseEngine` (`ELEMWISE_ADD`, `8x32` bytes):
        pw_in1 = rng.integers(-80, 80, size=(8, 32), dtype=np.int8)
        pw_in2 = rng.integers(-80, 80, size=(8, 32), dtype=np.int8)
        m_pw, r_pw = quantize_multiplier(np.array([0.5, 0.5], dtype=np.float64))
        epi_pw = b"".join(
            ChannelEpilogue(0, int(m_pw[i % 2]), int(r_pw[i % 2]), 0).pack() for i in range(16)
        )
        dram.write_bytes(C1_DATA_BASE + 0xA000, pw_in1.tobytes())
        dram.write_bytes(C1_DATA_BASE + 0xA200, pw_in2.tobytes())
        dram.write_bytes(C1_DATA_BASE + 0xA400, epi_pw)
        ctypes.memmove(sw_buf.addr + 0x4000, pw_in1.tobytes(), 256)
        ctypes.memmove(sw_buf.addr + 0x4200, pw_in2.tobytes(), 256)
        ctypes.memmove(sw_buf.addr + 0x4400, epi_pw,           len(epi_pw))
        ctypes.memset(sw_buf.addr + 0x4800,  0,                256)
        rc, _, _ = self.c_sw.run_tile(
            CTileDesc(
                op_mode=int(HWOpMode.ELEMWISE_ADD), per_channel=1,
                in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                in_base=sw_buf.addr + 0x4000, in2_base=sw_buf.addr + 0x4200,
                epi_base=sw_buf.addr + 0x4400, out_base=sw_buf.addr + 0x4800,
                in_row_stride=32, in2_stride=32, out_row_stride=32, k_len=32, spatial_cfg=8,
                out_zp=0, clamp_min=-128, clamp_max=127,
            ),
            cfg=dut.cfg,
        )
        self.assertEqual(rc, LITEXNN_OK)
        exp_ws_pw = ctypes.string_at(sw_buf.addr + 0x4800, 256)
        d_ws_pw = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.ELEMWISE_ADD, per_channel=1),
            in_base=0xA000, epi_base=0xA400, out_base=0x0000,
            in_row_stride=32, out_row_stride=32, k_len=32,
            quant_cfg=pack_quant_word(0, -128, 127),
            in2_base=0xA200, in2_stride=32, spatial_cfg=8,
            addr_space_cfg=pack_addr_space_cfg(in_space=2, epi_space=2, out_space=4, in2_space=2),
        )

        # (3) `DMA2DOpEngine` (`COPY_2D`, `8x32` bytes):
        cp_in = rng.integers(0, 256, size=(8, 32), dtype=np.uint8)
        dram.write_bytes(C1_DATA_BASE + 0xA600, cp_in.tobytes())
        exp_ws_dma = cp_in.tobytes()
        d_ws_dma = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.DMA_2D_OP),
            in_base=0xA600, out_base=0x0000,
            in_row_stride=32, out_row_stride=32, k_len=32,
            spatial_cfg=8, window_cfg=int(DMAOpSubMode.COPY_2D),
            addr_space_cfg=pack_addr_space_cfg(in_space=2, out_space=4),
        )

        # (4) `TileTransposeUnit` (`TRANSPOSE_2D`, `16x16` bytes):
        tr_mat = rng.integers(-128, 128, size=(16, 16), dtype=np.int8)
        dram.write_bytes(C1_DATA_BASE + 0xA800, tr_mat.tobytes())
        exp_ws_tr = np.ascontiguousarray(tr_mat.T).tobytes()
        d_ws_tr = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.TRANSPOSE_2D, per_channel=0, m_valid=16),
            in_base=0xA800, out_base=0x0000,
            in_row_stride=16, out_row_stride=16, k_len=16,
            quant_cfg=pack_quant_word(0, -128, 127), tile_coord=16,
            addr_space_cfg=pack_addr_space_cfg(in_space=2, out_space=4),
        )

        # (5) `NormReduceEngine` (`LAYERNORM`, `8x32` bytes):
        ln_mat = rng.integers(-105, 105, size=(8, 32), dtype=np.int8)
        ln_eps, ln_g, ln_b = compute_norm_epilogue_params(
            0.04, 0.035, 1e-5, rng.uniform(0.7, 1.4, 32), rng.uniform(-0.2, 0.2, 32), num_channels=32,
        )
        epi_ln = pack_norm_epilogue_records(ln_eps, ln_g, ln_b, per_channel=True, align=64)
        dram.write_bytes(C1_DATA_BASE + 0xAA00, ln_mat.tobytes())
        dram.write_bytes(C1_DATA_BASE + 0xAC00, epi_ln)
        ctypes.memmove(sw_buf.addr + 0x5000, ln_mat.tobytes(), 256)
        ctypes.memmove(sw_buf.addr + 0x5400, epi_ln,           len(epi_ln))
        ctypes.memset(sw_buf.addr + 0x5800,  0,                256)
        rc, _, _ = self.c_sw.run_tile(
            CTileDesc(
                op_mode=int(HWOpMode.LAYERNORM), per_channel=1,
                in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                in_base=sw_buf.addr + 0x5000, epi_base=sw_buf.addr + 0x5400, out_base=sw_buf.addr + 0x5800,
                in_row_stride=32, out_row_stride=32, k_len=32,
                spatial_cfg=(32 << 16) | 8,
                out_zp=-1, clamp_min=-126, clamp_max=126, pad_zp_cfg=0,
            ),
            cfg=dut.cfg,
        )
        self.assertEqual(rc, LITEXNN_OK)
        exp_ws_ln = ctypes.string_at(sw_buf.addr + 0x5800, 256)
        d_ws_ln = HWTileDesc(
            flags=pack_flags_word(op_mode=HWOpMode.LAYERNORM, per_channel=1),
            in_base=0xAA00, epi_base=0xAC00, out_base=0x0000,
            in_row_stride=32, out_row_stride=32, k_len=32,
            quant_cfg=pack_quant_word(-1, -126, 126),
            spatial_cfg=(32 << 16) | 8, pad_zp_cfg=0,
            addr_space_cfg=pack_addr_space_cfg(in_space=2, epi_space=2, out_space=4),
        )

        wr_safety_descs = [
            _make_op_set_base_desc(4, OUT_BASE_GEMM),
            d_ws_gemm,
            _make_op_set_base_desc(4, OUT_BASE_PW),
            d_ws_pw,
            _make_op_set_base_desc(4, OUT_BASE_DMA),
            d_ws_dma,
            _make_op_set_base_desc(4, OUT_BASE_TR),
            d_ws_tr,
            _make_op_set_base_desc(4, OUT_BASE_LN),
            d_ws_ln,
            _make_op_set_base_desc(4, OUT_BASE_GUARD),
            _make_op_nop_fence_desc(irq_fence=1),
        ]
        for idx, d in enumerate(wr_safety_descs):
            dram.write_bytes(WR_SAFETY_RING + idx * 64, d.pack())

        init_path = sim_dir / "dram_init.hex"
        dump_path = sim_dir / "dram_dump.hex"
        dram.dump_init_file(init_path)

        exp_topo = pack_topology_info(
            mem_is_device_local = True,
            phys_addr_bits      = 48,
            cmdq_fifo_depth     = 32,
            max_ring_order      = 16,
            onchip_kb           = 64,
        )

        tb_sv = f"""`timescale 1ns/1ps
{_SV_SPARSE_DRAM_V2}

module tb_phase1b_sync;
    reg         sys_clk          = 1'b0;
    reg         sys_rst          = 1'b1;
    reg         freeze_cmd       = 1'b0;
    reg         freeze_rdata     = 1'b0;
    reg         poison_rdata     = 1'b0;
    reg         det_no_stall     = 1'b0;
    reg  [7:0]  wr_drain_delay   = 8'd4;
    reg  [31:0] seed_in          = 32'h2026_1208;
    reg         seed_load        = 1'b0;
    reg         guard_en         = 1'b0;
    reg  [31:0] guard_lo_widx    = 32'd0;
    reg  [31:0] guard_hi_widx    = 32'd0;

    reg  [13:0] csr_adr          = 14'd0;
    reg         csr_we           = 1'b0;
    reg         csr_re           = 1'b0;
    reg  [31:0] csr_dat_w        = 32'd0;
    wire [31:0] csr_dat_r;
    wire        irq;

    wire        probe_irq_fence_done, probe_irq_err_halt;
    wire        probe_cmdq_busy, probe_cmdq_idle, probe_cmdq_err;
    wire [31:0] probe_cmdq_rptr, probe_cmdq_seq;
    wire        probe_fence_set_pulse, probe_w1c_set_coincident;
    wire        probe_dma_draining;
    wire [15:0] probe_dma_inflight;

    wire        rd_cmd_valid, rd_cmd_ready, rd_rdata_valid, rd_rdata_ready;
    wire [31:0] rd_cmd_addr;
    wire [127:0] rd_rdata_data;
    wire        wr_cmd_valid, wr_cmd_ready, wr_wdata_valid, wr_wdata_ready;
    wire [31:0] wr_cmd_addr;
    wire [15:0] wr_wdata_we;
    wire [127:0] wr_wdata_data;
    wire [31:0] inflight_q_cnt, pending_wr_cnt, guard_hits;

    always #5.0 sys_clk = ~sys_clk;

    sparse_dram_64b_v2 dram (
        .clk(sys_clk), .rst(sys_rst),
        .freeze_cmd(freeze_cmd), .freeze_rdata(freeze_rdata), .poison_rdata(poison_rdata),
        .deterministic_no_stall(det_no_stall), .wr_drain_delay(wr_drain_delay),
        .seed_in(seed_in), .seed_load(seed_load),
        .guard_en(guard_en), .guard_lo_widx(guard_lo_widx), .guard_hi_widx(guard_hi_widx),
        .rd_cmd_valid(rd_cmd_valid), .rd_cmd_ready(rd_cmd_ready), .rd_cmd_addr(rd_cmd_addr),
        .rd_rdata_valid(rd_rdata_valid), .rd_rdata_ready(rd_rdata_ready), .rd_rdata_data(rd_rdata_data),
        .wr_cmd_valid(wr_cmd_valid), .wr_cmd_ready(wr_cmd_ready), .wr_cmd_addr(wr_cmd_addr),
        .wr_wdata_valid(wr_wdata_valid), .wr_wdata_ready(wr_wdata_ready),
        .wr_wdata_we(wr_wdata_we), .wr_wdata_data(wr_wdata_data),
        .inflight_q_cnt(inflight_q_cnt), .pending_wr_cnt(pending_wr_cnt), .guard_hits(guard_hits)
    );

    phase1b_sync_dut dut (
        .sys_clk(sys_clk), .sys_rst(sys_rst),
        .csr_adr(csr_adr), .csr_we(csr_we), .csr_re(csr_re),
        .csr_dat_w(csr_dat_w), .csr_dat_r(csr_dat_r), .irq(irq),
        .probe_irq_fence_done(probe_irq_fence_done), .probe_irq_err_halt(probe_irq_err_halt),
        .probe_cmdq_busy(probe_cmdq_busy), .probe_cmdq_idle(probe_cmdq_idle),
        .probe_cmdq_err(probe_cmdq_err), .probe_cmdq_rptr(probe_cmdq_rptr),
        .probe_cmdq_seq(probe_cmdq_seq), .probe_fence_set_pulse(probe_fence_set_pulse),
        .probe_w1c_set_coincident(probe_w1c_set_coincident),
        .probe_dma_draining(probe_dma_draining), .probe_dma_inflight(probe_dma_inflight),
        .rd_cmd_valid(rd_cmd_valid), .rd_cmd_ready(rd_cmd_ready), .rd_cmd_addr(rd_cmd_addr),
        .rd_rdata_valid(rd_rdata_valid), .rd_rdata_ready(rd_rdata_ready), .rd_rdata_data(rd_rdata_data),
        .wr_cmd_valid(wr_cmd_valid), .wr_cmd_ready(wr_cmd_ready), .wr_cmd_addr(wr_cmd_addr),
        .wr_wdata_valid(wr_wdata_valid), .wr_wdata_ready(wr_wdata_ready),
        .wr_wdata_we(wr_wdata_we), .wr_wdata_data(wr_wdata_data)
    );

    reg forbid_fence_irq   = 1'b0;
    reg coincident_sticky  = 1'b0;
    reg clear_coinc_sticky = 1'b0;
    always @(posedge sys_clk) begin
        if (sys_rst || clear_coinc_sticky)
            coincident_sticky <= 1'b0;
        else if (probe_w1c_set_coincident)
            coincident_sticky <= 1'b1;

        if (!sys_rst && forbid_fence_irq) begin
            if (irq !== 1'b0 || probe_irq_fence_done !== 1'b0)
                $fatal(1, "Spurious IRQ or fence_done asserted during IRQ_FENCE=0 intermediate tiles!");
        end
    end

    task automatic csr_write(input [31:0] byte_off, input [31:0] val);
        begin
            csr_adr   <= byte_off[15:2];
            csr_dat_w <= val;
            csr_we    <= 1'b1;
            @(posedge sys_clk);
            csr_we    <= 1'b0;
            csr_dat_w <= 32'd0;
        end
    endtask

    task automatic csr_read(input [31:0] byte_off, output [31:0] val);
        begin
            csr_adr <= byte_off[15:2];
            csr_re  <= 1'b1;
            @(posedge sys_clk);
            csr_re  <= 1'b0;
            @(posedge sys_clk);
            val = csr_dat_r;
        end
    endtask

    task automatic copy_ring_descs(
        input longint unsigned stage_byte_base,
        input longint unsigned ring_byte_base,
        input int              ring_slots,
        input int              idx_begin,
        input int              idx_end
    );
        int i, b;
        longint unsigned src_w, dst_w;
        begin
            for (i = idx_begin; i < idx_end; i = i + 1) begin
                src_w = (stage_byte_base + longint'(i) * 64) >> 4;
                dst_w = (ring_byte_base  + longint'(i % ring_slots) * 64) >> 4;
                for (b = 0; b < 4; b = b + 1)
                    dram.mem[dst_w + b] = dram.mem[src_w + b];
            end
        end
    endtask

    task automatic copy_phys_range(
        input longint unsigned src_byte_base,
        input longint unsigned dst_byte_base,
        input int              num_bytes
    );
        int w, nwords;
        longint unsigned sw, dw;
        begin
            nwords = num_bytes >> 4;
            sw = src_byte_base >> 4;
            dw = dst_byte_base >> 4;
            for (w = 0; w < nwords; w = w + 1)
                dram.mem[dw + w] = dram.mem.exists(sw + w) ? dram.mem[sw + w] : 128'd0;
        end
    endtask

    task automatic wait_cmdq_idle_or_err(input int max_cycs);
        int c;
        begin
            @(posedge sys_clk);
            #1;
            c = 0;
            while (!( !probe_cmdq_busy && (probe_cmdq_idle || probe_cmdq_err) )) begin
                @(posedge sys_clk);
                #1;
                c = c + 1;
                if (c > max_cycs)
                    $fatal(1, "Timeout waiting for cmdq idle/err (busy=%0d idle=%0d err=%0d rptr=%0d)",
                           probe_cmdq_busy, probe_cmdq_idle, probe_cmdq_err, probe_cmdq_rptr);
            end
        end
    endtask

    integer fd, rc_scan;
    longint unsigned widx_file;
    bit [127:0] wval_file;
    reg [31:0] rd_val, rd_lo, rd_hi;
    integer cal_cycs, c;

    initial begin
        fd = $fopen("{init_path}", "r");
        if (fd == 0) $fatal(1, "Failed to open dram_init.hex");
        while (!$feof(fd)) begin
            rc_scan = $fscanf(fd, "%x %x\\n", widx_file, wval_file);
            if (rc_scan == 2)
                dram.mem[widx_file] = wval_file;
        end
        $fclose(fd);

        repeat (8) @(posedge sys_clk);
        sys_rst <= 1'b0;
        repeat (4) @(posedge sys_clk);

        // ----------------------------------------------------------------------------------
        // 1. Contract 6: Self-Describing `HW_TOPOLOGY` & `>4GB` `VRAM_BYTES_LO/HI` (`8 GiB`)
        // ----------------------------------------------------------------------------------
        csr_read(32'h{CSR_TOPOLOGY_INFO_OFF:02x}, rd_val);
        if (rd_val !== 32'h{exp_topo:08x})
            $fatal(1, "TOPOLOGY_INFO mismatch: got 0x%08x expected 0x{exp_topo:08x}", rd_val);
        csr_read(32'h{CSR_VRAM_BYTES_LO_OFF:02x}, rd_lo);
        csr_read(32'h{CSR_VRAM_BYTES_HI_OFF:02x}, rd_hi);
        if (rd_lo !== 32'h0000_0000 || rd_hi !== 32'h0000_0002)
            $fatal(1, "VRAM_BYTES mismatch: hi=0x%08x lo=0x%08x", rd_hi, rd_lo);

        // ----------------------------------------------------------------------------------
        // 2. Contract 1: Non-Stop Streaming `wptr / rptr` Dynamic Tail-Chasing & 2x Wrap
        //    at `>4GB` `0x2_4000_0000` (`ring_order = 5`, 32 slots, 76 descriptors) + Guard!
        // ----------------------------------------------------------------------------------
        guard_lo_widx <= 32'h{(RING_TAIL_GUARD >> 4):08x};
        guard_hi_widx <= 32'h{((RING_TAIL_GUARD + 1024) >> 4):08x};
        guard_en      <= 1'b1;

        csr_write(32'h{CSR_BASE_REG0_LO_OFF + 2*8:02x}, 32'h{(C1_DATA_BASE & 0xFFFFFFFF):08x});
        csr_write(32'h{CSR_BASE_REG0_HI_OFF + 2*8:02x}, 32'h{(C1_DATA_BASE >> 32):08x});
        csr_write(32'h{CSR_BASE_REG0_LO_OFF + 3*8:02x}, 32'h{(C1_OUT_BASE  & 0xFFFFFFFF):08x});
        csr_write(32'h{CSR_BASE_REG0_HI_OFF + 3*8:02x}, 32'h{(C1_OUT_BASE  >> 32):08x});
        csr_write(32'h{CSR_IRQ_ENABLE_OFF:02x},         32'h0000_0003);

        csr_write(32'h{CSR_CMDQ_RING_BASE_LO_OFF:02x},  32'h{(RING_PHYS_BASE & 0xFFFFFFFF):08x});
        csr_write(32'h{CSR_CMDQ_RING_BASE_HI_OFF:02x},  32'h{(RING_PHYS_BASE >> 32):08x});
        csr_write(32'h{CSR_CMDQ_RING_ORDER_OFF:02x},    32'd5);

        // Batch 1: `wptr: 0 -> 20`
        copy_ring_descs(64'h{STAGE_C1_DESCS:016x}, 64'h{RING_PHYS_BASE:016x}, 32, 0, 20);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd20);

        // Wait until in flight (`rptr >= 3`), confirm `busy == 1`, dynamically push `wptr -> 30`!
        while (probe_cmdq_rptr < 32'd3) @(posedge sys_clk);
        if (!probe_cmdq_busy) $fatal(1, "Expected CommandRing busy during active batch 1!");
        copy_ring_descs(64'h{STAGE_C1_DESCS:016x}, 64'h{RING_PHYS_BASE:016x}, 32, 20, 30);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd30);

        // Wait until `rptr >= 16` (slots `0..15` retired!), dynamically wrap `31 -> 0` (`wptr -> 45`)!
        while (probe_cmdq_rptr < 32'd16) @(posedge sys_clk);
        if (!probe_cmdq_busy) $fatal(1, "Expected CommandRing still busy at rptr>=16!");
        copy_ring_descs(64'h{STAGE_C1_DESCS:016x}, 64'h{RING_PHYS_BASE:016x}, 32, 30, 45);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd45);

        // Wait until `rptr >= 40`, dynamically wrap `63 -> 64` (2nd wrap! `wptr -> 70`)!
        while (probe_cmdq_rptr < 32'd40) @(posedge sys_clk);
        copy_ring_descs(64'h{STAGE_C1_DESCS:016x}, 64'h{RING_PHYS_BASE:016x}, 32, 45, 70);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd70);

        // Wait until `rptr >= 50`, dynamically push final tail `[70..76)` (`wptr -> 76`, `IRQ_FENCE=1`)!
        while (probe_cmdq_rptr < 32'd50) @(posedge sys_clk);
        copy_ring_descs(64'h{STAGE_C1_DESCS:016x}, 64'h{RING_PHYS_BASE:016x}, 32, 70, 76);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd76);

        wait_cmdq_idle_or_err(200000);
        if (probe_cmdq_err || probe_cmdq_rptr !== 32'd76 || probe_cmdq_seq !== 32'd1)
            $fatal(1, "Contract 1 stream failed: err=%0d rptr=%0d seq=%0d",
                   probe_cmdq_err, probe_cmdq_rptr, probe_cmdq_seq);
        if (!irq || !probe_irq_fence_done || guard_hits != 0)
            $fatal(1, "Contract 1 fence/guard check failed: irq=%0d fence=%0d guard_hits=%0d",
                   irq, probe_irq_fence_done, guard_hits);
        csr_write(32'h{CSR_IRQ_STATUS_OFF:02x}, 32'h0000_0001);  // W1C clear fence_done
        @(posedge sys_clk);

        // 2b. Fault Guards: (i) Ring Overflow `(wptr - rptr) = 33 > 32`!
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd109);
        wait_cmdq_idle_or_err(5000);
        csr_read(32'h{CSR_CMDQ_STATUS_OFF:02x},  rd_val);
        csr_read(32'h{CSR_CMDQ_ERR_IDX_OFF:02x}, rd_lo);
        if (((rd_val & 32'h14) !== 32'h14) || (rd_lo !== 32'd76) || !probe_irq_err_halt || !irq)
            $fatal(1, "Overflow guard failed: status=0x%08x err_idx=%0d err_halt=%0d",
                   rd_val, rd_lo, probe_irq_err_halt);

        // Abort -> verify `wptr`, `rptr`, `completed_seq`, `err` all reset to 0!
        csr_write(32'h{CSR_CMDQ_CTRL_OFF:02x},  32'h0000_0001);
        csr_write(32'h{CSR_IRQ_STATUS_OFF:02x}, 32'h0000_0003);
        repeat (3) @(posedge sys_clk);
        csr_read(32'h{CSR_CMDQ_WPTR_OFF:02x},          rd_lo);
        csr_read(32'h{CSR_CMDQ_RPTR_OFF:02x},          rd_hi);
        csr_read(32'h{CSR_CMDQ_COMPLETED_SEQ_OFF:02x}, rd_val);
        if (rd_lo !== 32'd0 || rd_hi !== 32'd0 || rd_val !== 32'd0 || probe_cmdq_err)
            $fatal(1, "Abort reset failed: wptr=%0d rptr=%0d seq=%0d err=%0d",
                   rd_lo, rd_hi, rd_val, probe_cmdq_err);

        // (ii) Invalid `ring_order = 4` (<5) and `ring_order = 17` (>16) -> `cfg_err` + `err_halt`!
        csr_write(32'h{CSR_CMDQ_RING_ORDER_OFF:02x}, 32'd4);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x},       32'd1);
        wait_cmdq_idle_or_err(2000);
        csr_read(32'h{CSR_CMDQ_STATUS_OFF:02x}, rd_val);
        if (((rd_val & 32'h14) !== 32'h14) || !probe_irq_err_halt)
            $fatal(1, "ring_order=4 guard failed: status=0x%08x", rd_val);
        csr_write(32'h{CSR_CMDQ_CTRL_OFF:02x},  32'h1);
        csr_write(32'h{CSR_IRQ_STATUS_OFF:02x}, 32'h3);
        repeat (2) @(posedge sys_clk);

        csr_write(32'h{CSR_CMDQ_RING_ORDER_OFF:02x}, 32'd17);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x},       32'd1);
        wait_cmdq_idle_or_err(2000);
        csr_read(32'h{CSR_CMDQ_STATUS_OFF:02x}, rd_val);
        if (((rd_val & 32'h14) !== 32'h14) || !probe_irq_err_halt)
            $fatal(1, "ring_order=17 guard failed: status=0x%08x", rd_val);
        csr_write(32'h{CSR_CMDQ_CTRL_OFF:02x},       32'h1);
        csr_write(32'h{CSR_IRQ_STATUS_OFF:02x},      32'h3);
        csr_write(32'h{CSR_CMDQ_RING_ORDER_OFF:02x}, 32'd5);
        repeat (2) @(posedge sys_clk);

        // (iii) Misaligned `ring_base` (`+0x20`, not 64B aligned) -> halt & `err_halt`, then abort & 0-ULP!
        csr_write(32'h{CSR_CMDQ_RING_BASE_LO_OFF:02x}, 32'h{((RING_PHYS_BASE + 0x20) & 0xFFFFFFFF):08x});
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x},         32'd1);
        wait_cmdq_idle_or_err(2000);
        csr_read(32'h{CSR_CMDQ_STATUS_OFF:02x}, rd_val);
        if (((rd_val & 32'h04) !== 32'h04) || !probe_irq_err_halt)
            $fatal(1, "Misaligned ring_base guard failed: status=0x%08x", rd_val);
        csr_write(32'h{CSR_CMDQ_CTRL_OFF:02x},         32'h1);
        csr_write(32'h{CSR_IRQ_STATUS_OFF:02x},        32'h3);
        csr_write(32'h{CSR_CMDQ_RING_BASE_LO_OFF:02x}, 32'h{(RING_PHYS_BASE & 0xFFFFFFFF):08x});
        repeat (2) @(posedge sys_clk);

        // Immediately run a post-abort streaming descriptor and verify 0-ULP!
        copy_ring_descs(64'h{STAGE_POST_ABORT_DESC:016x}, 64'h{RING_PHYS_BASE:016x}, 32, 0, 1);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd1);
        wait_cmdq_idle_or_err(20000);
        if (probe_cmdq_err || probe_cmdq_rptr !== 32'd1 || probe_cmdq_seq !== 32'd1)
            $fatal(1, "Post-abort recovery stream failed!");
        csr_write(32'h{CSR_IRQ_STATUS_OFF:02x}, 32'h3);
        guard_en <= 1'b0;

        // ----------------------------------------------------------------------------------
        // 3. Contract 2: Multi-Model `OP_SET_BASE` 2-Cycle Zero-Copy Switch, 3-Cache ABA
        //    Crosstalk Elimination (`A -> B -> A` + In-Place Physical Eviction `C` & CSR `D`),
        //    Live 64-Bit `BASE_REG` Readback & `OP_SET_BASE(space=7)` `cfg_err`!
        // ----------------------------------------------------------------------------------
        csr_write(32'h{CSR_CMDQ_CTRL_OFF:02x},         32'h1);
        repeat (2) @(posedge sys_clk);
        csr_write(32'h{CSR_CMDQ_RING_BASE_LO_OFF:02x}, 32'h{(ABA_RING_BASE & 0xFFFFFFFF):08x});
        csr_write(32'h{CSR_CMDQ_RING_BASE_HI_OFF:02x}, 32'h{(ABA_RING_BASE >> 32):08x});
        csr_write(32'h{CSR_CMDQ_RING_ORDER_OFF:02x},   32'd6);

        // Stream `[OP_SET_BASE(A) -> A_tiles -> OP_SET_BASE(B) -> B_tiles -> OP_SET_BASE(A) -> A_tiles]`
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd12);
        wait_cmdq_idle_or_err(200000);
        if (probe_cmdq_err || probe_cmdq_rptr !== 32'd12 || probe_cmdq_seq !== 32'd1)
            $fatal(1, "Contract 2 A->B->A stream failed: err=%0d rptr=%0d seq=%0d",
                   probe_cmdq_err, probe_cmdq_rptr, probe_cmdq_seq);
        csr_read(32'h{CSR_BASE_REG1_LO_OFF:02x}, rd_lo);
        csr_read(32'h{CSR_BASE_REG1_HI_OFF:02x}, rd_hi);
        if (rd_lo !== 32'h{(MODEL_A_BASE & 0xFFFFFFFF):08x} || rd_hi !== 32'h{(MODEL_A_BASE >> 32):08x})
            $fatal(1, "BASE_REG1 readback after A->B->A mismatch: 0x%08x_%08x", rd_hi, rd_lo);
        csr_write(32'h{CSR_IRQ_STATUS_OFF:02x}, 32'h3);

        // True In-Place 48-Bit Physical ABA Eviction 1: overwrite `MODEL_A_BASE + 0x1000..0x3500`
        // with Model C while `BASE_REG[1]` is ALREADY `MODEL_A_BASE`, then run `OP_SET_BASE(1, MODEL_A_BASE)`!
        copy_phys_range(64'h{(EVICT_C_STG + 0x1000):016x}, 64'h{(MODEL_A_BASE + 0x1000):016x}, 32'h2500);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd16);
        wait_cmdq_idle_or_err(100000);
        if (probe_cmdq_err || probe_cmdq_rptr !== 32'd16 || probe_cmdq_seq !== 32'd2)
            $fatal(1, "Contract 2 in-place OP_SET_BASE ABA eviction C failed!");
        csr_write(32'h{CSR_IRQ_STATUS_OFF:02x}, 32'h3);

        // True In-Place 48-Bit Physical ABA Eviction 2: overwrite `MODEL_A_BASE + 0x1000..0x3500`
        // with Model D, then perform DIRECT CSR WRITE `BASE_REG1_LO/HI = MODEL_A_BASE` (NO OP_SET_BASE!)
        copy_phys_range(64'h{(EVICT_D_STG + 0x1000):016x}, 64'h{(MODEL_A_BASE + 0x1000):016x}, 32'h2500);
        csr_write(32'h{CSR_BASE_REG1_LO_OFF:02x}, 32'h{(MODEL_A_BASE & 0xFFFFFFFF):08x});
        csr_write(32'h{CSR_BASE_REG1_HI_OFF:02x}, 32'h{(MODEL_A_BASE >> 32):08x});
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x},    32'd19);
        wait_cmdq_idle_or_err(100000);
        if (probe_cmdq_err || probe_cmdq_rptr !== 32'd19 || probe_cmdq_seq !== 32'd3)
            $fatal(1, "Contract 2 direct CSR BASE_REG write ABA eviction D failed!");
        csr_write(32'h{CSR_IRQ_STATUS_OFF:02x}, 32'h3);

        // Illegal `OP_SET_BASE(target_space=7)` at slot 19 -> must halt with `cfg_err == 1` & `err_idx == 19`!
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd20);
        wait_cmdq_idle_or_err(5000);
        csr_read(32'h{CSR_CMDQ_STATUS_OFF:02x},  rd_val);
        csr_read(32'h{CSR_CMDQ_ERR_IDX_OFF:02x}, rd_lo);
        if (((rd_val & 32'h14) !== 32'h14) || (rd_lo !== 32'd19) || !probe_irq_err_halt)
            $fatal(1, "OP_SET_BASE(space=7) guard failed: status=0x%08x err_idx=%0d", rd_val, rd_lo);

        // Restore original Model A data at `MODEL_A_BASE + 0x1000` is unnecessary because Pass 1 & 3
        // outputs at `0x4000` and `0x4400` are disjoint from `0x4800` (C) and `0x4C00` (D)!

        // ----------------------------------------------------------------------------------
        // 4. Contract 4: Standard `W1C` `irq_status / irq_enable` & Exact Same-Cycle
        //    `w1c_fence && fence_set_pulse` Zero-Lost-Interrupt Collision!
        // ----------------------------------------------------------------------------------
        // First verify bit-selective `W1C` while `err_halt == 1`:
        // Writing `0` changes nothing; writing `1` to bit 0 leaves `err_halt` (bit 1) set;
        // `irq_enable` independently controls top-level `irq`!
        csr_write(32'h{CSR_IRQ_STATUS_OFF:02x}, 32'h0000_0000);
        @(posedge sys_clk);
        if (!probe_irq_err_halt || !irq)
            $fatal(1, "Writing 0 to W1C irq_status unexpectedly cleared err_halt!");
        csr_write(32'h{CSR_IRQ_ENABLE_OFF:02x}, 32'h0000_0001);  // mask out err_halt
        @(posedge sys_clk);
        if (irq !== 1'b0 || !probe_irq_err_halt)
            $fatal(1, "irq_enable mask failed to gate top-level irq!");
        csr_write(32'h{CSR_IRQ_ENABLE_OFF:02x}, 32'h0000_0003);
        @(posedge sys_clk);
        if (irq !== 1'b1)
            $fatal(1, "Re-enabling irq_enable.err_halt failed to re-assert irq!");

        // Abort queue & clear `err_halt`:
        csr_write(32'h{CSR_CMDQ_CTRL_OFF:02x},  32'h1);
        csr_write(32'h{CSR_IRQ_STATUS_OFF:02x}, 32'h2);
        repeat (3) @(posedge sys_clk);
        if (probe_irq_err_halt || probe_irq_fence_done || irq)
            $fatal(1, "Expected clean irq_status=0 after W1C clear!");

        // Point to `W1C_RING_BASE`: slots `0..2` have `IRQ_FENCE = 0` -> assert ZERO IRQ storm!
        csr_write(32'h{CSR_CMDQ_RING_BASE_LO_OFF:02x}, 32'h{(W1C_RING_BASE & 0xFFFFFFFF):08x});
        csr_write(32'h{CSR_CMDQ_RING_BASE_HI_OFF:02x}, 32'h{(W1C_RING_BASE >> 32):08x});
        csr_write(32'h{CSR_CMDQ_RING_ORDER_OFF:02x},   32'd5);
        forbid_fence_irq <= 1'b1;
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd3);
        wait_cmdq_idle_or_err(50000);
        repeat (4) @(posedge sys_clk);
        forbid_fence_irq <= 1'b0;
        if (probe_cmdq_rptr !== 32'd3 || probe_cmdq_seq !== 32'd0 || probe_irq_fence_done || irq)
            $fatal(1, "IRQ_FENCE=0 tiles must keep completed_seq=0 & fence_done=0!");

        // Deterministic Same-Cycle `W1C` Clear + Hardware `fence_done` Set Collision:
        // Enable deterministic 0-stall DRAM so Trial 1 (`wptr: 3 -> 4`) measures exact cycle latency
        // `cal_cycs` from `wptr` write to `probe_fence_set_pulse == 1`, then Trial 2 (`wptr: 4 -> 5`,
        // with `fence_done == 1` ALREADY set!) issues `W1C` at `cal_cycs - 1` so `w1c_fence == 1`
        // lands on the EXACT SAME clock edge as `probe_fence_set_pulse == 1`!
        det_no_stall   <= 1'b1;
        wr_drain_delay <= 8'd0;
        repeat (3) @(posedge sys_clk);

        // Trial 1 (calibrate exact cycle count `cal_cycs` to `probe_fence_set_pulse`):
        csr_adr   <= (32'h{CSR_CMDQ_WPTR_OFF:02x} >> 2);
        csr_dat_w <= 32'd4;
        csr_we    <= 1'b1;
        @(posedge sys_clk);
        csr_we    <= 1'b0;
        cal_cycs  = 0;
        while (!probe_fence_set_pulse) begin
            @(posedge sys_clk);
            cal_cycs = cal_cycs + 1;
            if (cal_cycs > 200) $fatal(1, "Timeout calibrating OP_NOP_FENCE latency!");
        end
        wait_cmdq_idle_or_err(200);
        repeat (3) @(posedge sys_clk);
        if (!probe_irq_fence_done || !irq)
            $fatal(1, "Expected fence_done=1 latched after Trial 1!");

        // Trial 2 (exact same-cycle `W1C` clear + hardware `fence_set_pulse` collision!):
        clear_coinc_sticky <= 1'b1;
        @(posedge sys_clk);
        clear_coinc_sticky <= 1'b0;
        @(posedge sys_clk);

        csr_adr   <= (32'h{CSR_CMDQ_WPTR_OFF:02x} >> 2);
        csr_dat_w <= 32'd5;
        csr_we    <= 1'b1;
        @(posedge sys_clk);
        csr_we    <= 1'b0;
        for (c = 0; c < cal_cycs - 2; c = c + 1)
            @(posedge sys_clk);
        // Issue W1C write `irq_status <= 1` at `cal_cycs - 2` so `CSRBank` latches `irq_status.re`
        // (`w1c_fence`) in NBA of `cal_cycs - 1`, asserting on the EXACT SAME posedge as `probe_fence_set_pulse`!
        csr_adr   <= (32'h{CSR_IRQ_STATUS_OFF:02x} >> 2);
        csr_dat_w <= 32'h0000_0001;
        csr_we    <= 1'b1;
        @(posedge sys_clk);
        csr_we    <= 1'b0;
        repeat (4) @(posedge sys_clk);
        if (!coincident_sticky)
            $fatal(1, "Failed to hit exact same-cycle w1c_fence & fence_set_pulse coincidence (cal_cycs=%0d)!", cal_cycs);
        if (!probe_irq_fence_done || !irq || probe_cmdq_seq !== 32'd2)
            $fatal(1, "LOST INTERRUPT on simultaneous W1C + fence_done! fence_done=%0d irq=%0d seq=%0d",
                   probe_irq_fence_done, irq, probe_cmdq_seq);

        // ----------------------------------------------------------------------------------
        // 5. Section 3 Deep Check: All 5 Write-Producing Sub-Engines (`GEMM`, `Pointwise`,
        //    `DMA2DOp`, `Transpose2D`, `LayerNorm`) under 24-cycle delayed write drain
        //    IMMEDIATELY followed back-to-back by `OP_SET_BASE(out_space=4, NEXT_64B_BASE)`!
        // ----------------------------------------------------------------------------------
        det_no_stall   <= 1'b0;
        wr_drain_delay <= 8'd24;
        csr_write(32'h{CSR_CMDQ_CTRL_OFF:02x},         32'h1);
        csr_write(32'h{CSR_IRQ_STATUS_OFF:02x},        32'h3);
        repeat (3) @(posedge sys_clk);
        csr_write(32'h{CSR_CMDQ_RING_BASE_LO_OFF:02x}, 32'h{(WR_SAFETY_RING & 0xFFFFFFFF):08x});
        csr_write(32'h{CSR_CMDQ_RING_BASE_HI_OFF:02x}, 32'h{(WR_SAFETY_RING >> 32):08x});
        csr_write(32'h{CSR_CMDQ_RING_ORDER_OFF:02x},   32'd5);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x},         32'd12);
        wait_cmdq_idle_or_err(200000);
        if (probe_cmdq_err || probe_cmdq_rptr !== 32'd12 || probe_cmdq_seq !== 32'd1 || !irq)
            $fatal(1, "5-subengine Tile -> OP_SET_BASE write-drain safety stream failed!");

        // Dump DRAM for Python 0-ULP verification across all 76 streamed tiles + 5 ABA passes + 5 subengines!
        fd = $fopen("{dump_path}", "w");
        if (fd == 0) $fatal(1, "Failed to open dram_dump.hex");
        if (dram.mem.first(widx_file)) begin
            do begin
                $fwrite(fd, "%016x %032x\\n", widx_file, dram.mem[widx_file]);
            end while (dram.mem.next(widx_file));
        end
        $fclose(fd);
        $display("PHASE1B_SYNC_XSIM_OK cal_cycs=%0d", cal_cycs);
        $finish;
    end
endmodule
"""
        tb_path = sim_dir / "tb_phase1b_sync.sv"
        tb_path.write_text(tb_sv, encoding="utf-8")

        _run_vivado_cmd(["xvlog", str(sim_dir / "phase1b_sync_dut.v")], cwd=sim_dir)
        _run_vivado_cmd(["xvlog", "--sv", str(tb_path)], cwd=sim_dir)
        _run_vivado_cmd(["xelab", "-debug", "off", "tb_phase1b_sync", "-s", "snap_p1b_sync"], cwd=sim_dir)
        sim_log = _run_vivado_cmd(["xsim", "snap_p1b_sync", "-runall"], cwd=sim_dir)
        self.assertIn("PHASE1B_SYNC_XSIM_OK", sim_log, sim_log)

        dumped = _SparseDRAMImage.load_dump_file(dump_path)

        # Verify 100% 0-ULP across all 76 non-stop wrap-streamed tiles + post-abort recovery tile:
        for idx, exp_bytes in enumerate(c1_golden):
            got_bytes = dumped.read_bytes(C1_OUT_BASE + idx * 256, 256)
            self.assertEqual(got_bytes, exp_bytes, f"0-ULP mismatch on streamed wrap tile idx={idx}")
        self.assertEqual(
            dumped.read_bytes(C1_OUT_BASE + 0x8000, 256),
            c1_golden[0],
            "0-ULP mismatch on post-abort recovery tile!",
        )

        # Verify 100% 0-ULP across all 5 multi-model `OP_SET_BASE` & CSR `BASE_REG` ABA passes:
        for label, phys_addr, exp_bytes in (
            ("aba_pass1_model_A",        MODEL_A_BASE + 0x4000, gold_a),
            ("aba_pass2_model_B",        MODEL_B_BASE + 0x4000, gold_b),
            ("aba_pass3_model_A_return", MODEL_A_BASE + 0x4400, gold_a),
            ("aba_pass4_evict_C_opset",  MODEL_A_BASE + 0x4800, gold_c),
            ("aba_pass5_evict_D_csr_wr", MODEL_A_BASE + 0x4C00, gold_d),
            ("wr_safety_gemm",           OUT_BASE_GEMM,         c1_golden[0]),
            ("wr_safety_pointwise_add",  OUT_BASE_PW,           exp_ws_pw),
            ("wr_safety_dma2d_copy",     OUT_BASE_DMA,          exp_ws_dma),
            ("wr_safety_transpose2d",    OUT_BASE_TR,           exp_ws_tr),
            ("wr_safety_layernorm",      OUT_BASE_LN,           exp_ws_ln),
            ("wr_safety_guard_untouched", OUT_BASE_GUARD,       b"\xAA" * 512),
        ):
            got_bytes = dumped.read_bytes(phys_addr, len(exp_bytes))
            self.assertEqual(got_bytes, exp_bytes, f"0-ULP ABA/write-drain safety failure on {label}!")

    # ----------------------------------------------------------------------------------------------
    # Snapshot 2 (`100 MHz cd_sys <-> 133.33 MHz cd_npu + LiteDRAMNativePortCDC`):
    # Contracts 1, 2, 3, 4, 5 & 6 + Rapid 1-Cycle Consecutive `wptr` Doorbell Burst
    # ----------------------------------------------------------------------------------------------

    def test_03_xsim_async_cdc_write_drain_fence_rapid_wptr_and_abort_recovery(self) -> None:
        """Verify Contracts 1, 2, 3, 5 & 6 across async `100 MHz cd_sys <-> 133.33 MHz cd_npu` in `xsim`."""
        if not is_vivado_xsim_available():
            self.skipTest("Vivado xsim binaries not installed.")

        rng     = np.random.default_rng(202612082)
        sim_dir = self.work_dir / "snap_async_phase1b"
        sim_dir.mkdir(parents=True, exist_ok=True)

        dut  = _Phase1BCoreCSRWrapper(async_npu=True)
        vout = verilog.convert(dut, ios=dut.ios(), name="phase1b_async_dut")
        (sim_dir / "phase1b_async_dut.v").write_text(str(vout), encoding="utf-8")

        dram = _SparseDRAMImage()

        # --------------------------------------------------------------------------------------
        # 1. Stage 36 GEMM tiles at `>4GB` ring `0x2_4000_0000` (`ring_order = 5` -> wraps `31 -> 0`)
        #    for Rapid Back-to-Back 1-Cycle `cd_sys` `wptr` Doorbell Burst + Cycle-Exact Write-Drain
        #    Fence Monitor (`TILE(..., IRQ_FENCE=1)` on tile 15, `OP_NOP_FENCE(IRQ_FENCE=1)` on slot 35)!
        # --------------------------------------------------------------------------------------
        ASYNC_RING_BASE = 0x0000_0002_4000_0000
        ASYNC_TAIL_GRD  = ASYNC_RING_BASE + 32 * 64
        ASYNC_DATA_BASE = 0x0000_0001_4000_0000  # `BASE_REG[2]`
        ASYNC_OUT_BASE  = 0x0000_0001_8000_0000  # `BASE_REG[3]`

        dram.write_bytes(ASYNC_TAIL_GRD, b"\xFE\xCA\xEF\xBE" * 256)

        w_a = rng.integers(-40, 40, size=(16, 16), dtype=np.int8)
        wp_a_mat, _, _ = pack_weights_nhwc_to_tiles(w_a, tile_n=16, tile_k=16, simd_k=8)
        m_v, r_v = quantize_multiplier(rng.uniform(0.011, 0.023, size=16))
        epi_a_mat = b"".join(
            ChannelEpilogue(int((c - 7) * 15), int(m_v[c]), int(r_v[c]), 0).pack()
            for c in range(16)
        )
        dram.write_bytes(ASYNC_DATA_BASE + 0x0000, wp_a_mat.tobytes())
        dram.write_bytes(ASYNC_DATA_BASE + 0x0400, epi_a_mat)

        sw_buf = AlignedBuffer(64 * 1024)
        ctypes.memmove(sw_buf.addr + 0x0000, wp_a_mat.tobytes(), wp_a_mat.nbytes)
        ctypes.memmove(sw_buf.addr + 0x0400, epi_a_mat,          len(epi_a_mat))

        STAGE_ASYNC_DESCS = 0x0000_0002_4010_0000
        async_tile_golden: list[bytes] = []
        for idx in range(35):
            x_i    = rng.integers(-100, 100, size=(16, 16), dtype=np.int8)
            in_off = 0x1000 + idx * 256
            ou_off = idx * 256
            dram.write_bytes(ASYNC_DATA_BASE + in_off, x_i.tobytes())
            ctypes.memmove(sw_buf.addr + 0x1000, x_i.tobytes(), 256)
            ctypes.memset(sw_buf.addr + 0x2000,  0,             256)
            rc, _, _ = self.c_sw.run_tile(
                CTileDesc(
                    op_mode=int(HWOpMode.GEMM), accum_init=1, accum_out=1, per_channel=1,
                    in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                    in_base=sw_buf.addr + 0x1000, weight_base=sw_buf.addr + 0x0000,
                    epi_base=sw_buf.addr + 0x0400, out_base=sw_buf.addr + 0x2000,
                    in_row_stride=16, out_row_stride=16, k_len=16,
                    out_zp=-2, clamp_min=-128, clamp_max=127,
                ),
                cfg=dut.cfg,
            )
            self.assertEqual(rc, LITEXNN_OK)
            async_tile_golden.append(ctypes.string_at(sw_buf.addr + 0x2000, 256))

            # Fence #1 on Tile 15 (`TILE` with `IRQ_FENCE=1`); Tiles 0..14 & 16..34 have `IRQ_FENCE=0`
            # and Slot 35 is a standalone `OP_NOP_FENCE(IRQ_FENCE=1)` (Fence #2)!
            d_i = HWTileDesc(
                flags          = pack_flags_word(op_mode=HWOpMode.GEMM, per_channel=1),
                in_base        = in_off,
                weight_base    = 0x0000,
                epi_base       = 0x0400,
                out_base       = ou_off,
                in_row_stride  = 16,
                out_row_stride = 16,
                k_len          = 16,
                quant_cfg      = pack_quant_word(-2, -128, 127) | int(TileFlags.REUSE_EPI),
                addr_space_cfg = pack_addr_space_cfg(
                    in_space=2, weight_space=2, epi_space=2, out_space=3,
                    irq_fence=(1 if idx == 15 else 0),
                ),
            )
            dram.write_bytes(STAGE_ASYNC_DESCS + idx * 64, d_i.pack())

        dram.write_bytes(STAGE_ASYNC_DESCS + 35 * 64, _make_op_nop_fence_desc(irq_fence=1).pack())

        # Extract last 128-bit word of Tile 15 (`ASYNC_OUT_BASE + 15*256 + 240`) and Tile 34
        # (`ASYNC_OUT_BASE + 34*256 + 240`) so the cycle-by-cycle SV hardware monitor can assert
        # on the EXACT `posedge sys_clk` `irq`/`fence_done` rises that the final beat has ALREADY
        # drained through `LiteDRAMNativePortCDC` + 14-cycle `wr_drain_delay` into `dram.mem`!
        t15_last_widx = (ASYNC_OUT_BASE + 15 * 256 + 240) >> 4
        t15_last_val  = int.from_bytes(async_tile_golden[15][240:256], "little")
        t34_last_widx = (ASYNC_OUT_BASE + 34 * 256 + 240) >> 4
        t34_last_val  = int.from_bytes(async_tile_golden[34][240:256], "little")

        # --------------------------------------------------------------------------------------
        # 2. Stage Async Multi-Model `OP_SET_BASE` ABA + Post-Abort / Post-Timeout Recovery Queue
        #    at `0x2_4020_0000` (`ring_order = 6`):
        #    `[OP_SET_BASE(A, 0x1_0000_0000) -> A Spatial2D+LUT Tiles -> OP_SET_BASE(B, 0x2_0000_0000)
        #      -> B Spatial2D+LUT Tiles -> OP_SET_BASE(A, 0x1_0000_0000) -> A Tiles + OP_NOP_FENCE(1)]`
        # --------------------------------------------------------------------------------------
        MODEL_A_BASE = 0x0000_0001_0000_0000
        MODEL_B_BASE = 0x0000_0002_0000_0000
        in_a, wp_a_sp, epi_a_sp, lut_a_sp, gold_a_sp = _build_spatial2d_lut_model_variant(
            rng, self.c_sw, dut.cfg, bias_scale=29, lut_xor=0x69, out_zp=-4,
        )
        in_b, wp_b_sp, epi_b_sp, lut_b_sp, gold_b_sp = _build_spatial2d_lut_model_variant(
            rng, self.c_sw, dut.cfg, bias_scale=-27, lut_xor=0x96, out_zp=5,
        )
        for base_addr, (im_b, wp_b_arr, ep_b, lu_b) in (
            (MODEL_A_BASE, (in_a, wp_a_sp, epi_a_sp, lut_a_sp)),
            (MODEL_B_BASE, (in_b, wp_b_sp, epi_b_sp, lut_b_sp)),
        ):
            dram.write_bytes(base_addr + 0x1000, im_b)
            dram.write_bytes(base_addr + 0x2000, wp_b_arr)
            dram.write_bytes(base_addr + 0x3000, ep_b)
            dram.write_bytes(base_addr + 0x3400, lu_b)

        ASYNC_ABA_RING = 0x0000_0002_4020_0000
        async_aba_descs = [
            _make_op_set_base_desc(1, MODEL_A_BASE),
            *_make_spatial2d_lut_reuse_tiles(
                space_id=1, in_off=0x1000, w_off=0x2000, epi_off=0x3000, lut_off=0x3400,
                out_off=0x5000, out_zp=-4, end_fence=False,
            ),
            _make_op_set_base_desc(1, MODEL_B_BASE),
            *_make_spatial2d_lut_reuse_tiles(
                space_id=1, in_off=0x1000, w_off=0x2000, epi_off=0x3000, lut_off=0x3400,
                out_off=0x5000, out_zp=5, end_fence=False,
            ),
            _make_op_set_base_desc(1, MODEL_A_BASE),
            *_make_spatial2d_lut_reuse_tiles(
                space_id=1, in_off=0x1000, w_off=0x2000, epi_off=0x3000, lut_off=0x3400,
                out_off=0x5400, out_zp=-4, end_fence=False,
            ),
            _make_op_nop_fence_desc(irq_fence=1),
        ]  # 13 descriptors (`0..12`)
        for idx, d in enumerate(async_aba_descs):
            dram.write_bytes(ASYNC_ABA_RING + idx * 64, d.pack())

        # Post-timeout recovery sequence (`0..8` at `0x2_4022_0000`): `[OP_SET_BASE(B) -> B_tiles(out=0x5800)
        # -> OP_SET_BASE(A) -> A_tiles(out=0x5800, IRQ_FENCE=1)]`:
        ASYNC_REC_RING = 0x0000_0002_4022_0000
        async_rec_descs = [
            _make_op_set_base_desc(1, MODEL_B_BASE),
            *_make_spatial2d_lut_reuse_tiles(
                space_id=1, in_off=0x1000, w_off=0x2000, epi_off=0x3000, lut_off=0x3400,
                out_off=0x5800, out_zp=5, end_fence=False,
            ),
            _make_op_set_base_desc(1, MODEL_A_BASE),
            *_make_spatial2d_lut_reuse_tiles(
                space_id=1, in_off=0x1000, w_off=0x2000, epi_off=0x3000, lut_off=0x3400,
                out_off=0x5800, out_zp=-4, end_fence=True,
            ),
        ]  # 8 descriptors (`0..7`)
        for idx, d in enumerate(async_rec_descs):
            dram.write_bytes(ASYNC_REC_RING + idx * 64, d.pack())

        aba_last_widx = (MODEL_A_BASE + 0x5400 + 3 * 256 - 16) >> 4
        aba_last_val  = int.from_bytes(gold_a_sp[-16:], "little")

        init_path = sim_dir / "dram_init.hex"
        dump_path = sim_dir / "dram_dump.hex"
        dram.dump_init_file(init_path)

        exp_topo = pack_topology_info(
            mem_is_device_local = True,
            phys_addr_bits      = 48,
            cmdq_fifo_depth     = 32,
            max_ring_order      = 16,
            onchip_kb           = 64,
        )

        tb_sv = f"""`timescale 1ns/1ps
{_SV_SPARSE_DRAM_V2}

module tb_phase1b_async;
    // Asynchronous clocks: 100 MHz `cd_sys` (10.0 ns) <-> 133.33 MHz `cd_npu` (7.5 ns).
    reg         sys_clk          = 1'b0;
    reg         npu_clk          = 1'b0;
    reg         sys_rst          = 1'b1;
    reg         npu_rst          = 1'b1;

    always #5.00 sys_clk = ~sys_clk;
    always #3.75 npu_clk = ~npu_clk;

    reg         freeze_cmd       = 1'b0;
    reg         freeze_rdata     = 1'b0;
    reg         poison_rdata     = 1'b0;
    reg         det_no_stall     = 1'b0;
    reg  [7:0]  wr_drain_delay   = 8'd14;  // 14 `cd_sys` cycles (140 ns) delayed DRAM write commit!
    reg  [31:0] seed_in          = 32'h1357_2468;
    reg         seed_load        = 1'b0;
    reg         guard_en         = 1'b0;
    reg  [31:0] guard_lo_widx    = 32'd0;
    reg  [31:0] guard_hi_widx    = 32'd0;

    reg  [13:0] csr_adr          = 14'd0;
    reg         csr_we           = 1'b0;
    reg         csr_re           = 1'b0;
    reg  [31:0] csr_dat_w        = 32'd0;
    wire [31:0] csr_dat_r;
    wire        irq;

    wire        probe_irq_fence_done, probe_irq_err_halt;
    wire        probe_cmdq_busy, probe_cmdq_idle, probe_cmdq_err;
    wire [31:0] probe_cmdq_rptr, probe_cmdq_seq;
    wire        probe_fence_set_pulse, probe_w1c_set_coincident;
    wire        probe_dma_draining;
    wire [15:0] probe_dma_inflight;

    wire        rd_cmd_valid, rd_cmd_ready, rd_rdata_valid, rd_rdata_ready;
    wire [31:0] rd_cmd_addr;
    wire [127:0] rd_rdata_data;
    wire        wr_cmd_valid, wr_cmd_ready, wr_wdata_valid, wr_wdata_ready;
    wire [31:0] wr_cmd_addr;
    wire [15:0] wr_wdata_we;
    wire [127:0] wr_wdata_data;
    wire [31:0] inflight_q_cnt, pending_wr_cnt, guard_hits;

    sparse_dram_64b_v2 dram (
        .clk(sys_clk), .rst(sys_rst),
        .freeze_cmd(freeze_cmd), .freeze_rdata(freeze_rdata), .poison_rdata(poison_rdata),
        .deterministic_no_stall(det_no_stall), .wr_drain_delay(wr_drain_delay),
        .seed_in(seed_in), .seed_load(seed_load),
        .guard_en(guard_en), .guard_lo_widx(guard_lo_widx), .guard_hi_widx(guard_hi_widx),
        .rd_cmd_valid(rd_cmd_valid), .rd_cmd_ready(rd_cmd_ready), .rd_cmd_addr(rd_cmd_addr),
        .rd_rdata_valid(rd_rdata_valid), .rd_rdata_ready(rd_rdata_ready), .rd_rdata_data(rd_rdata_data),
        .wr_cmd_valid(wr_cmd_valid), .wr_cmd_ready(wr_cmd_ready), .wr_cmd_addr(wr_cmd_addr),
        .wr_wdata_valid(wr_wdata_valid), .wr_wdata_ready(wr_wdata_ready),
        .wr_wdata_we(wr_wdata_we), .wr_wdata_data(wr_wdata_data),
        .inflight_q_cnt(inflight_q_cnt), .pending_wr_cnt(pending_wr_cnt), .guard_hits(guard_hits)
    );

    phase1b_async_dut dut (
        .sys_clk(sys_clk), .sys_rst(sys_rst),
        .npu_clk(npu_clk), .npu_rst(npu_rst),
        .csr_adr(csr_adr), .csr_we(csr_we), .csr_re(csr_re),
        .csr_dat_w(csr_dat_w), .csr_dat_r(csr_dat_r), .irq(irq),
        .probe_irq_fence_done(probe_irq_fence_done), .probe_irq_err_halt(probe_irq_err_halt),
        .probe_cmdq_busy(probe_cmdq_busy), .probe_cmdq_idle(probe_cmdq_idle),
        .probe_cmdq_err(probe_cmdq_err), .probe_cmdq_rptr(probe_cmdq_rptr),
        .probe_cmdq_seq(probe_cmdq_seq), .probe_fence_set_pulse(probe_fence_set_pulse),
        .probe_w1c_set_coincident(probe_w1c_set_coincident),
        .probe_dma_draining(probe_dma_draining), .probe_dma_inflight(probe_dma_inflight),
        .rd_cmd_valid(rd_cmd_valid), .rd_cmd_ready(rd_cmd_ready), .rd_cmd_addr(rd_cmd_addr),
        .rd_rdata_valid(rd_rdata_valid), .rd_rdata_ready(rd_rdata_ready), .rd_rdata_data(rd_rdata_data),
        .wr_cmd_valid(wr_cmd_valid), .wr_cmd_ready(wr_cmd_ready), .wr_cmd_addr(wr_cmd_addr),
        .wr_wdata_valid(wr_wdata_valid), .wr_wdata_ready(wr_wdata_ready),
        .wr_wdata_we(wr_wdata_we), .wr_wdata_data(wr_wdata_data)
    );

    // --------------------------------------------------------------------------------------
    // Contract 3 Cycle-by-Cycle Hardware Write-Drain Fence & Zero-CDC-Reordering Monitor!
    // Asserts on the EXACT `posedge sys_clk` that `irq` or `probe_irq_fence_done` is high:
    //   1) `dram.mem[mon_expect_widx]` ALREADY equals `mon_expect_w128` (100% committed in DRAM)
    //   2) `probe_cmdq_seq >= mon_expect_seq` AND `probe_cmdq_rptr >= mon_expect_rptr` (0 reorder)
    // --------------------------------------------------------------------------------------
    reg              mon_en          = 1'b0;
    longint unsigned mon_expect_widx = 64'd0;
    bit [127:0]      mon_expect_w128 = 128'd0;
    reg [31:0]       mon_expect_seq  = 32'd0;
    reg [31:0]       mon_expect_rptr = 32'd0;
    integer          mon_checks_hit  = 0;
    reg              prev_fence_lvl  = 1'b0;

    always @(posedge sys_clk) begin
        if (sys_rst) begin
            prev_fence_lvl <= 1'b0;
        end else begin
            prev_fence_lvl <= probe_irq_fence_done;
            if (mon_en && ((probe_irq_fence_done && !prev_fence_lvl) || (irq && !prev_fence_lvl))) begin
                mon_checks_hit <= mon_checks_hit + 1;
                if (!dram.mem.exists(mon_expect_widx) || dram.mem[mon_expect_widx] !== mon_expect_w128) begin
                    $fatal(1,
                        "WRITE-DRAIN FENCE VIOLATION on same cd_sys cycle as IRQ! widx=0x%016x got=0x%032x exp=0x%032x pending_wr=%0d",
                        mon_expect_widx,
                        dram.mem.exists(mon_expect_widx) ? dram.mem[mon_expect_widx] : 128'h0,
                        mon_expect_w128,
                        pending_wr_cnt);
                end
                if (probe_cmdq_seq < mon_expect_seq || probe_cmdq_rptr < mon_expect_rptr) begin
                    $fatal(1,
                        "CDC REORDERING VIOLATION on same cd_sys cycle as IRQ! seq=%0d(exp>=%0d) rptr=%0d(exp>=%0d)",
                        probe_cmdq_seq, mon_expect_seq, probe_cmdq_rptr, mon_expect_rptr);
                end
            end
        end
    end

    task automatic csr_write(input [31:0] byte_off, input [31:0] val);
        begin
            csr_adr   <= byte_off[15:2];
            csr_dat_w <= val;
            csr_we    <= 1'b1;
            @(posedge sys_clk);
            csr_we    <= 1'b0;
            csr_dat_w <= 32'd0;
        end
    endtask

    task automatic csr_read(input [31:0] byte_off, output [31:0] val);
        begin
            csr_adr <= byte_off[15:2];
            csr_re  <= 1'b1;
            @(posedge sys_clk);
            csr_re  <= 1'b0;
            @(posedge sys_clk);
            val = csr_dat_r;
        end
    endtask

    task automatic copy_ring_descs(
        input longint unsigned stage_byte_base,
        input longint unsigned ring_byte_base,
        input int              ring_slots,
        input int              idx_begin,
        input int              idx_end
    );
        int i, b;
        longint unsigned src_w, dst_w;
        begin
            for (i = idx_begin; i < idx_end; i = i + 1) begin
                src_w = (stage_byte_base + longint'(i) * 64) >> 4;
                dst_w = (ring_byte_base  + longint'(i % ring_slots) * 64) >> 4;
                for (b = 0; b < 4; b = b + 1)
                    dram.mem[dst_w + b] = dram.mem[src_w + b];
            end
        end
    endtask

    task automatic wait_cmdq_idle_or_err(input int max_cycs);
        int c;
        begin
            @(posedge sys_clk);
            #1;
            c = 0;
            while (!( !probe_cmdq_busy && (probe_cmdq_idle || probe_cmdq_err) )) begin
                @(posedge sys_clk);
                #1;
                c = c + 1;
                if (c > max_cycs)
                    $fatal(1, "Async timeout waiting for cmdq idle/err (busy=%0d idle=%0d err=%0d rptr=%0d)",
                           probe_cmdq_busy, probe_cmdq_idle, probe_cmdq_err, probe_cmdq_rptr);
            end
        end
    endtask

    integer fd, rc_scan, c;
    longint unsigned widx_file;
    bit [127:0] wval_file;
    reg [31:0] rd_val, rd_lo, rd_hi;

    initial begin
        fd = $fopen("{init_path}", "r");
        if (fd == 0) $fatal(1, "Failed to open dram_init.hex");
        while (!$feof(fd)) begin
            rc_scan = $fscanf(fd, "%x %x\\n", widx_file, wval_file);
            if (rc_scan == 2)
                dram.mem[widx_file] = wval_file;
        end
        $fclose(fd);

        repeat (10) @(posedge sys_clk);
        npu_rst <= 1'b0;
        sys_rst <= 1'b0;
        repeat (6) @(posedge sys_clk);

        // ----------------------------------------------------------------------------------
        // 1. Contract 6 on `_EngineCDCBridge`: `HW_TOPOLOGY` & `VRAM_BYTES` (`8 GiB`)
        // ----------------------------------------------------------------------------------
        csr_read(32'h{CSR_TOPOLOGY_INFO_OFF:02x}, rd_val);
        if (rd_val !== 32'h{exp_topo:08x})
            $fatal(1, "Async TOPOLOGY_INFO mismatch: got 0x%08x expected 0x{exp_topo:08x}", rd_val);
        csr_read(32'h{CSR_VRAM_BYTES_LO_OFF:02x}, rd_lo);
        csr_read(32'h{CSR_VRAM_BYTES_HI_OFF:02x}, rd_hi);
        if (rd_lo !== 32'h0000_0000 || rd_hi !== 32'h0000_0002)
            $fatal(1, "Async VRAM_BYTES mismatch: hi=0x%08x lo=0x%08x", rd_hi, rd_lo);

        // ----------------------------------------------------------------------------------
        // 2. Contract 3 + Section 3 Deep Check: Rapid Back-to-Back 1-Cycle `wptr` Doorbell
        //    Bursts Across Async `cd_sys -> cd_npu` + `31 -> 0` Ring Wrap + Cycle-Exact
        //    Write-Drain Fence Monitor (`TILE(..., IRQ_FENCE=1)` & `OP_NOP_FENCE(IRQ_FENCE=1)`)!
        // ----------------------------------------------------------------------------------
        guard_lo_widx <= 32'h{(ASYNC_TAIL_GRD >> 4):08x};
        guard_hi_widx <= 32'h{((ASYNC_TAIL_GRD + 1024) >> 4):08x};
        guard_en      <= 1'b1;

        csr_write(32'h{CSR_BASE_REG0_LO_OFF + 2*8:02x}, 32'h{(ASYNC_DATA_BASE & 0xFFFFFFFF):08x});
        csr_write(32'h{CSR_BASE_REG0_HI_OFF + 2*8:02x}, 32'h{(ASYNC_DATA_BASE >> 32):08x});
        csr_write(32'h{CSR_BASE_REG0_LO_OFF + 3*8:02x}, 32'h{(ASYNC_OUT_BASE  & 0xFFFFFFFF):08x});
        csr_write(32'h{CSR_BASE_REG0_HI_OFF + 3*8:02x}, 32'h{(ASYNC_OUT_BASE  >> 32):08x});
        csr_write(32'h{CSR_IRQ_ENABLE_OFF:02x},         32'h0000_0003);

        csr_write(32'h{CSR_CMDQ_RING_BASE_LO_OFF:02x},  32'h{(ASYNC_RING_BASE & 0xFFFFFFFF):08x});
        csr_write(32'h{CSR_CMDQ_RING_BASE_HI_OFF:02x},  32'h{(ASYNC_RING_BASE >> 32):08x});
        csr_write(32'h{CSR_CMDQ_RING_ORDER_OFF:02x},    32'd5);

        // Arm Fence #1 monitor (Tile 15 has `IRQ_FENCE = 1`):
        mon_expect_widx <= 64'h{t15_last_widx:016x};
        mon_expect_w128 <= 128'h{t15_last_val:032x};
        mon_expect_seq  <= 32'd1;
        mon_expect_rptr <= 32'd16;
        mon_en          <= 1'b1;

        // Fire 6 back-to-back single-cycle `wptr` writes (`1 -> 2 -> 3 -> 5 -> 9 -> 16`) with ZERO
        // gap cycles between CSR writes while `fwd_req_tog_sys` is mid-CDC handshake!
        copy_ring_descs(64'h{STAGE_ASYNC_DESCS:016x}, 64'h{ASYNC_RING_BASE:016x}, 32, 0, 16);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd1);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd2);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd3);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd5);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd9);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd16);

        // Wait for Fence #1 (`irq == 1`), clear W1C, then stream across `31 -> 0` wrap to `wptr = 36`
        // (`OP_NOP_FENCE(IRQ_FENCE=1)` at slot 35 = Fence #2) with rapid 1-cycle `wptr` updates!
        c = 0;
        while (!irq) begin
            @(posedge sys_clk);
            c = c + 1;
            if (c > 150000) $fatal(1, "Timeout waiting for async Fence #1 (rptr=%0d seq=%0d)",
                                   probe_cmdq_rptr, probe_cmdq_seq);
        end
        mon_en <= 1'b0;
        csr_write(32'h{CSR_IRQ_STATUS_OFF:02x}, 32'h0000_0001);
        repeat (2) @(posedge sys_clk);

        // Arm Fence #2 monitor (Slot 35 = standalone `OP_NOP_FENCE(IRQ_FENCE=1)` after Tile 34!):
        mon_expect_widx <= 64'h{t34_last_widx:016x};
        mon_expect_w128 <= 128'h{t34_last_val:032x};
        mon_expect_seq  <= 32'd2;
        mon_expect_rptr <= 32'd36;
        mon_en          <= 1'b1;

        copy_ring_descs(64'h{STAGE_ASYNC_DESCS:016x}, 64'h{ASYNC_RING_BASE:016x}, 32, 16, 36);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd18);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd22);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd29);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd33);  // Wraps `31 -> 0` mid-burst!
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd36);

        wait_cmdq_idle_or_err(200000);
        if (probe_cmdq_err || probe_cmdq_rptr !== 32'd36 || probe_cmdq_seq !== 32'd2 || !irq)
            $fatal(1, "Async rapid-wptr + OP_NOP_FENCE stream failed: err=%0d rptr=%0d seq=%0d irq=%0d",
                   probe_cmdq_err, probe_cmdq_rptr, probe_cmdq_seq, irq);
        @(posedge sys_clk);
        mon_en   <= 1'b0;
        guard_en <= 1'b0;
        csr_write(32'h{CSR_IRQ_STATUS_OFF:02x}, 32'h0000_0003);

        // ----------------------------------------------------------------------------------
        // 3. Contract 5 (Part A): Mid-Burst Read Freeze + `cmdq_abort` Zero-Blind-Window Drain
        //    + Immediate Async Multi-Model `OP_SET_BASE` ABA Streaming (`A -> B -> A`) 0-ULP!
        // ----------------------------------------------------------------------------------
        csr_write(32'h{CSR_CMDQ_CTRL_OFF:02x},         32'h1);
        repeat (4) @(posedge sys_clk);
        csr_write(32'h{CSR_CMDQ_RING_BASE_LO_OFF:02x}, 32'h{(ASYNC_ABA_RING & 0xFFFFFFFF):08x});
        csr_write(32'h{CSR_CMDQ_RING_BASE_HI_OFF:02x}, 32'h{(ASYNC_ABA_RING >> 32):08x});
        csr_write(32'h{CSR_CMDQ_RING_ORDER_OFF:02x},   32'd6);

        // Also verify immediate `wptr -> abort` (before `cd_npu` snapshot crosses back to `cd_sys`!)
        // keeps `probe_cmdq_busy == 1` on cycle 1 with zero blind window!
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd4);
        csr_write(32'h{CSR_CMDQ_CTRL_OFF:02x}, 32'h0000_0001);
        #1;
        if (probe_cmdq_busy !== 1'b1)
            $fatal(1, "BLIND WINDOW BUG on immediate wptr->abort: cmdq_status.busy dropped to 0 on cycle 1!");
        wait_cmdq_idle_or_err(50000);

        // Freeze DRAM read returns so multi-beat reads pile up across `rd_cdc`, then launch queue!
        freeze_rdata <= 1'b1;
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd13);
        c = 0;
        while (inflight_q_cnt < 32'd4) begin
            @(posedge sys_clk);
            c = c + 1;
            if (c > 20000) $fatal(1, "Timeout accumulating in-flight reads before cmdq_abort!");
        end

        // Pulse `cmdq.ctrl.abort` on `cd_sys`: on the VERY NEXT `cd_sys` cycle (`#1` after posedge NBA!),
        // `busy` MUST stay `1` (`0` blind window!) and `wptr`/`rptr` MUST read back `0`!
        csr_write(32'h{CSR_CMDQ_CTRL_OFF:02x}, 32'h0000_0001);
        #1;
        if (probe_cmdq_busy !== 1'b1)
            $fatal(1, "BLIND WINDOW BUG: cmdq_status.busy dropped to 0 on cycle 1 of async cmdq_abort!");
        csr_read(32'h{CSR_CMDQ_WPTR_OFF:02x}, rd_lo);
        csr_read(32'h{CSR_CMDQ_RPTR_OFF:02x}, rd_hi);
        if (rd_lo !== 32'd0 || rd_hi !== 32'd0)
            $fatal(1, "Expected wptr=0 & rptr=0 immediately on cmdq_abort, got %0d / %0d", rd_lo, rd_hi);
        if (probe_cmdq_busy !== 1'b1)
            $fatal(1, "Expected cmdq_status.busy to remain 1 while rd_rdata is frozen!");

        // Unfreeze `rd_rdata` WITH `poison_rdata = 1` so all aborted in-flight beats return `0xDEAD_BEEF...`
        poison_rdata <= 1'b1;
        freeze_rdata <= 1'b0;
        wait_cmdq_idle_or_err(50000);
        poison_rdata <= 1'b0;
        if (probe_cmdq_err || inflight_q_cnt != 0)
            $fatal(1, "Post-abort drain left err=%0d or inflight_q_cnt=%0d!", probe_cmdq_err, inflight_q_cnt);
        csr_write(32'h{CSR_IRQ_STATUS_OFF:02x}, 32'h3);
        repeat (2) @(posedge sys_clk);

        // Immediately stream full 13-descriptor Async Multi-Model `OP_SET_BASE` ABA queue (`A -> B -> A`)
        // with Write-Drain Fence Monitor armed!
        mon_expect_widx <= 64'h{aba_last_widx:016x};
        mon_expect_w128 <= 128'h{aba_last_val:032x};
        mon_expect_seq  <= 32'd1;
        mon_expect_rptr <= 32'd13;
        mon_en          <= 1'b1;

        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd13);
        wait_cmdq_idle_or_err(300000);
        if (probe_cmdq_err || probe_cmdq_rptr !== 32'd13 || probe_cmdq_seq !== 32'd1 || !irq)
            $fatal(1, "Post-abort async OP_SET_BASE ABA stream failed: err=%0d rptr=%0d seq=%0d",
                   probe_cmdq_err, probe_cmdq_rptr, probe_cmdq_seq);
        @(posedge sys_clk);
        mon_en <= 1'b0;

        // Verify live `DevReadbackCSRStorage` readback of `BASE_REG[1]` snapped back across CDC!
        csr_read(32'h{CSR_BASE_REG1_LO_OFF:02x}, rd_lo);
        csr_read(32'h{CSR_BASE_REG1_HI_OFF:02x}, rd_hi);
        if (rd_lo !== 32'h{(MODEL_A_BASE & 0xFFFFFFFF):08x} || rd_hi !== 32'h{(MODEL_A_BASE >> 32):08x})
            $fatal(1, "Async CDC BASE_REG1 readback mismatch: 0x%08x_%08x", rd_hi, rd_lo);
        csr_write(32'h{CSR_IRQ_STATUS_OFF:02x}, 32'h3);

        // ----------------------------------------------------------------------------------
        // 4. Contract 5 (Part B): Async `dma_timeout` -> `err_halt` -> `soft_reset` Drain
        //    -> Immediate Multi-Batch `OP_SET_BASE + Tiles + IRQ_FENCE` 0-ULP Self-Healing!
        // ----------------------------------------------------------------------------------
        csr_write(32'h{CSR_DMA_TIMEOUT_CYCLES_OFF:02x}, 32'd96);
        freeze_cmd   <= 1'b1;
        freeze_rdata <= 1'b1;
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x}, 32'd14);
        wait_cmdq_idle_or_err(20000);
        csr_read(32'h{CSR_CMDQ_STATUS_OFF:02x}, rd_val);
        // `err` (bit 2) | `dma_err` (bit 3) | `dma_timeout` (bit 5) == `0x2C`
        if (((rd_val & 32'h2C) !== 32'h2C) || !probe_irq_err_halt || !irq)
            $fatal(1, "Async dma_timeout failed to set status/err_halt: status=0x%08x err_halt=%0d irq=%0d",
                   rd_val, probe_irq_err_halt, irq);

        // Unfreeze DRAM, restore watchdog threshold, pulse `engine.ctrl.soft_reset` (`bit 1`)!
        freeze_cmd   <= 1'b0;
        freeze_rdata <= 1'b0;
        csr_write(32'h{CSR_DMA_TIMEOUT_CYCLES_OFF:02x}, 32'd1000000);
        csr_write(32'h{CSR_CTRL_OFF:02x},               32'h0000_0002);
        #1;
        if (probe_cmdq_busy !== 1'b1)
            $fatal(1, "BLIND WINDOW BUG on soft_reset: cmdq_status.busy dropped to 0 on cycle 1!");
        wait_cmdq_idle_or_err(50000);
        csr_write(32'h{CSR_IRQ_STATUS_OFF:02x}, 32'h3);
        repeat (3) @(posedge sys_clk);

        // Stream fresh 2-batch `[OP_SET_BASE(B) -> B_tiles -> OP_SET_BASE(A) -> A_tiles + IRQ_FENCE]`!
        csr_write(32'h{CSR_CMDQ_RING_BASE_LO_OFF:02x}, 32'h{(ASYNC_REC_RING & 0xFFFFFFFF):08x});
        csr_write(32'h{CSR_CMDQ_RING_BASE_HI_OFF:02x}, 32'h{(ASYNC_REC_RING >> 32):08x});
        csr_write(32'h{CSR_CMDQ_RING_ORDER_OFF:02x},   32'd6);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x},         32'd4);
        repeat (12) @(posedge sys_clk);
        csr_write(32'h{CSR_CMDQ_WPTR_OFF:02x},         32'd8);
        wait_cmdq_idle_or_err(300000);
        if (probe_cmdq_err || probe_cmdq_rptr !== 32'd8 || probe_cmdq_seq !== 32'd1 || !irq)
            $fatal(1, "Post-timeout/soft_reset async recovery stream failed: err=%0d rptr=%0d seq=%0d",
                   probe_cmdq_err, probe_cmdq_rptr, probe_cmdq_seq);
        if (mon_checks_hit < 3)
            $fatal(1, "Expected >=3 cycle-exact write-drain fence monitor triggers, got %0d!", mon_checks_hit);

        fd = $fopen("{dump_path}", "w");
        if (fd == 0) $fatal(1, "Failed to open dram_dump.hex");
        if (dram.mem.first(widx_file)) begin
            do begin
                $fwrite(fd, "%016x %032x\\n", widx_file, dram.mem[widx_file]);
            end while (dram.mem.next(widx_file));
        end
        $fclose(fd);
        $display("PHASE1B_ASYNC_XSIM_OK fence_mon_hits=%0d", mon_checks_hit);
        $finish;
    end
endmodule
"""
        tb_path = sim_dir / "tb_phase1b_async.sv"
        tb_path.write_text(tb_sv, encoding="utf-8")

        _run_vivado_cmd(["xvlog", str(sim_dir / "phase1b_async_dut.v")], cwd=sim_dir)
        _run_vivado_cmd(["xvlog", "--sv", str(tb_path)], cwd=sim_dir)
        _run_vivado_cmd(["xelab", "-debug", "off", "tb_phase1b_async", "-s", "snap_p1b_async"], cwd=sim_dir)
        sim_log = _run_vivado_cmd(["xsim", "snap_p1b_async", "-runall"], cwd=sim_dir)
        self.assertIn("PHASE1B_ASYNC_XSIM_OK", sim_log, sim_log)

        dumped = _SparseDRAMImage.load_dump_file(dump_path)

        # Verify 100% 0-ULP across all 35 rapid-wptr async-CDC tiles:
        for idx, exp_bytes in enumerate(async_tile_golden):
            got_bytes = dumped.read_bytes(ASYNC_OUT_BASE + idx * 256, 256)
            self.assertEqual(got_bytes, exp_bytes, f"Async CDC rapid-wptr 0-ULP mismatch at tile idx={idx}")

        # Verify 100% 0-ULP across post-abort ABA (`A -> B -> A`) and post-timeout/soft_reset (`B -> A`):
        for label, phys_addr, exp_bytes in (
            ("async_post_abort_aba_A1",   MODEL_A_BASE + 0x5000, gold_a_sp),
            ("async_post_abort_aba_B",    MODEL_B_BASE + 0x5000, gold_b_sp),
            ("async_post_abort_aba_A2",   MODEL_A_BASE + 0x5400, gold_a_sp),
            ("async_post_timeout_rec_B",  MODEL_B_BASE + 0x5800, gold_b_sp),
            ("async_post_timeout_rec_A",  MODEL_A_BASE + 0x5800, gold_a_sp),
        ):
            got_bytes = dumped.read_bytes(phys_addr, len(exp_bytes))
            self.assertEqual(got_bytes, exp_bytes, f"Async CDC 0-ULP mismatch on {label}!")


if __name__ == "__main__":
    unittest.main()
