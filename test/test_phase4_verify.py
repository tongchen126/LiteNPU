#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Step 8: Phase 4 Deep Verification Suite (`FEAT_LOWBIT = 0x08` Multi-Scale Sweep, 2x Throughput, Backpressure Torture & 4 Mixed-Precision Architectures)."""

import ctypes
import math
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from migen import *
from migen.fhdl import verilog
from litedram.common import LiteDRAMNativePort

from litexnn.common import (
    LITEXNN_ALIGN_BYTES,
    LOWBIT_GROUP_SIZES,
    LOWBIT_WIN_GRP_KT_SHIFT_OFF,
    SPATIAL_AUX_POOL_BYPASS,
    SUBFLAG_DECONV_INTERLEAVE,
    ChannelEpilogue,
    DMAOpSubMode,
    DType,
    HWFeature,
    HWOpMode,
    HardwareConfig,
    LayerDesc,
    LayerFlags,
    OpType,
    PackageHeader,
    align_up,
    compute_group_quant_params,
    compute_norm_epilogue_params,
    compute_w4_per_channel_params,
    is_w4_double_k,
    pack_int4_nibbles,
    pack_norm_epilogue_records,
    pack_spatial_im2col_weights_w4_to_tiles,
    pack_weights_w4_to_tiles,
    quantize_multiplier,
    w4_ntile_weight_bytes,
)
from litexnn.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
    dequantize_output,
    evaluate_graph_ir,
    pack_depthwise_weights_to_tiles,
    pack_weights_nhwc_to_tiles,
    quantize_input_nchw_to_nhwc,
    quantize_input_sequence,
)
from litexnn.core import TileEngine, WeightUnpacker
from litexnn.software import get_host_sources, get_include_dir, get_src_dir
from test.test_dma_u5 import _EngineWithDMA
from test.test_phase1_pointwise import CTileDesc, LITEXNN_ERR_HAL_CFG
from test.test_phase1_verify import (
    _VIVADO_BIN,
    _XSimEngineDMAHarness,
    make_axi_stream_protocol_monitor,
    pack_flags_word,
    pack_quant_word,
)
from test.test_phase2_spatial2d import _pack_pad_zp, _pack_win_cfg
from test.test_phase3_verify import generate_phase3_5_distributions
from test.test_phase4_lowbit import (
    _append_qdq,
    _cosine_similarity,
    _make_qdq_scalar_inits,
    _run_ort_disable_all,
)
from test.test_runtime_u6 import (
    LITEXNN_ERR_HW_CAPS_MISMATCH,
    LITEXNN_OK,
    AlignedBuffer,
    CContext,
    CHwCaps,
    CLayerProf,
    CRunStats,
)


# Vivado `xsim` Snapshot Runner & `litexnn_hal_litex.c` Bridge -------------------------------------

class _XSimPhase4VerifyRunner:
    """Reusable Vivado `xsim` snapshot runner supporting ideal/stalled DRAM & self/peer gate checks."""

    ADDR_WIDTH = 16  # 65,536 x 128-bit = 1 MiB simulated DRAM
    MAX_WORDS  = 1 << ADDR_WIDTH
    MAX_JOBS   = 4096

    def __init__(
        self,
        work_dir: Path,
        tag: str,
        cfg: HardwareConfig,
        gate_cfgs: list[tuple[str, HardwareConfig]] | None = None,
        self_bad_flags: list[int] | None = None,
    ):
        self.tag = tag
        self.cfg = cfg
        self.sim_dir = work_dir / f"xsim_{tag}"
        self.sim_dir.mkdir(parents=True, exist_ok=True)
        self.last_batch_cycles   = 0
        self.last_batch_stalls   = 0
        self.last_batch_rd_beats = 0
        self.last_job_cycles: list[int] = []
        self.available = (
            (_VIVADO_BIN / "xvlog").is_file() and
            (_VIVADO_BIN / "xelab").is_file() and
            (_VIVADO_BIN / "xsim").is_file()
        )
        if not self.available:
            return

        mod_name = f"xsim_dut_{tag}"
        tb_name  = f"tb_{tag}"
        self.snap = f"snap_{tag}"

        dut = _XSimEngineDMAHarness(cfg, addr_width=self.ADDR_WIDTH, fifo_depth=32)
        v_files = []
        v_dut = self.sim_dir / f"{mod_name}.v"
        verilog.convert(dut, ios=dut.ios(), name=mod_name).write(str(v_dut))
        v_files.append(str(v_dut))

        gate_decls = []
        gate_checks = []
        for bf in (self_bad_flags or []):
            gate_checks.append(f"""        @(posedge sys_clk);
        c_fl <= 32'h{bf:08x}; c_is <= 32'd16; c_os <= 32'd16; c_kl <= 32'd16; c_i2s <= 32'd16; c_sp <= 32'h00100001;
        @(posedge sys_clk); c_start <= 1'b1;
        @(posedge sys_clk); c_start <= 1'b0;
        repeat (3) @(posedge sys_clk);
        if (c_cerr !== 1'b1 || c_done !== 1'b1 || c_busy !== 1'b0)
            $fatal(1, "self gate {tag} failed to reject fl=0x{bf:08x}");
        c_srst <= 1'b1; @(posedge sys_clk); c_srst <= 1'b0; repeat (2) @(posedge sys_clk);""")

        for g_tag, g_cfg in (gate_cfgs or []):
            g_mod = f"xsim_gate_{g_tag}"
            g_dut = _XSimEngineDMAHarness(g_cfg, addr_width=10, fifo_depth=4)
            g_v   = self.sim_dir / f"{g_mod}.v"
            verilog.convert(g_dut, ios=g_dut.ios(), name=g_mod).write(str(g_v))
            v_files.append(str(g_v))

            gate_decls.append(f"""
    reg        g_{g_tag}_start = 0, g_{g_tag}_srst = 0;
    reg [31:0] g_{g_tag}_fl = 0;
    wire       g_{g_tag}_busy, g_{g_tag}_done, g_{g_tag}_derr, g_{g_tag}_cerr;
    wire [31:0] g_{g_tag}_fm, g_{g_tag}_cy, g_{g_tag}_st;
    {g_mod} u_gate_{g_tag} (
        .sys_clk(sys_clk), .sys_rst(sys_rst),
        .cmd_start(g_{g_tag}_start), .cmd_soft_reset(g_{g_tag}_srst), .cfg_flags(g_{g_tag}_fl),
        .cfg_in_base(0), .cfg_w_base(0), .cfg_epi_base(0), .cfg_out_base(0),
        .cfg_in_stride(32'd{g_cfg.tile_k}), .cfg_out_stride(32'd{g_cfg.tile_n}), .cfg_k_len(32'd{g_cfg.tile_k}), .cfg_quant(0),
        .cfg_in2_base(0), .cfg_in2_stride(32'd{g_cfg.tile_k}), .cfg_spatial(32'h00100001), .cfg_window(0), .cfg_pad_zp(0), .cfg_tile_coord(0),
        .sts_busy(g_{g_tag}_busy), .sts_done(g_{g_tag}_done), .sts_dma_err(g_{g_tag}_derr), .sts_cfg_err(g_{g_tag}_cerr),
        .sts_feat_mask(g_{g_tag}_fm), .sts_cycles(g_{g_tag}_cy), .sts_stalls(g_{g_tag}_st),
        .rd_cmd_valid(), .rd_cmd_ready(1'b1), .rd_cmd_addr(), .rd_rdata_valid(1'b0), .rd_rdata_data({g_cfg.dma_bus_width}'d0),
        .wr_cmd_valid(), .wr_cmd_ready(1'b1), .wr_cmd_addr(), .wr_wdata_valid(), .wr_wdata_ready(1'b1), .wr_wdata_we(), .wr_wdata_data()
    );""")
            bad_flags = [
                pack_flags_word(op_mode=int(HWOpMode.GEMM), w_dtype=int(DType.INT4)),
                pack_flags_word(op_mode=int(HWOpMode.GEMM), w_dtype=int(DType.UINT4)),
                pack_flags_word(op_mode=int(HWOpMode.GEMM), w_dtype=int(DType.INT8)) | (1 << 30),
            ]
            gate_checks.append(f"        if (g_{g_tag}_fm !== 32'd{int(g_cfg.feature_mask)}) $fatal(1, \"gate {g_tag} fm mismatch\");")
            for bf in bad_flags:
                gate_checks.append(f"""        @(posedge sys_clk); g_{g_tag}_fl <= 32'h{bf:08x};
        @(posedge sys_clk); g_{g_tag}_start <= 1'b1;
        @(posedge sys_clk); g_{g_tag}_start <= 1'b0;
        repeat (3) @(posedge sys_clk);
        if (g_{g_tag}_cerr !== 1'b1 || g_{g_tag}_done !== 1'b1 || g_{g_tag}_busy !== 1'b0)
            $fatal(1, "gate {g_tag} failed to reject fl=0x{bf:08x}");
        g_{g_tag}_srst <= 1'b1; @(posedge sys_clk); g_{g_tag}_srst <= 1'b0; @(posedge sys_clk);""")

        tb_sv = self.sim_dir / f"{tb_name}.sv"
        tb_sv.write_text(f"""`timescale 1ns/1ps
module dram_sim_{tag} (
    input  wire         clk, rst,
    input  wire [1:0]   dram_mode,
    input  wire [31:0]  seed_in,
    input  wire         rd_cmd_valid, output wire rd_cmd_ready, input wire [{self.ADDR_WIDTH - 1}:0] rd_cmd_addr,
    output reg          rd_rdata_valid, output reg [127:0] rd_rdata_data,
    input  wire         wr_cmd_valid, output wire wr_cmd_ready, input wire [{self.ADDR_WIDTH - 1}:0] wr_cmd_addr,
    input  wire         wr_wdata_valid, output wire wr_wdata_ready, input wire [15:0] wr_wdata_we, input wire [127:0] wr_wdata_data,
    output reg  [31:0]  rd_beat_cnt
);
    reg [127:0] mem [0:{self.MAX_WORDS - 1}];
    reg [31:0]  lfsr = 32'hCAFE_2026;
    reg [2:0]   bw_cnt = 3'd0;
    reg [{self.ADDR_WIDTH - 1}:0] rd_q [0:63];
    reg [3:0]   rd_l [0:63];
    integer     rh = 0, rt = 0, rc = 0;
    reg [{self.ADDR_WIDTH - 1}:0] wr_q [0:63];
    integer     wh = 0, wt = 0, wc = 0, k;

    wire is_ideal  = (dram_mode == 2'd1);
    wire is_bw_lim = (dram_mode == 2'd2);

    assign rd_cmd_ready   = (!rst) && (rc < 60) && (is_ideal || is_bw_lim || (lfsr[0] | lfsr[2] | lfsr[11]));
    assign wr_cmd_ready   = (!rst) && (wc < 60) && (is_ideal || is_bw_lim || (lfsr[1] | lfsr[4] | lfsr[12]));
    assign wr_wdata_ready = (!rst) && (wc > 0)  && (is_ideal || is_bw_lim || (lfsr[3] | lfsr[5] | lfsr[13]));

    always @(posedge clk) begin
        if (rst) begin
            rd_rdata_valid <= 0;
            rd_rdata_data  <= 0;
            rd_beat_cnt    <= 0;
            bw_cnt         <= 0;
            lfsr           <= (seed_in != 32'd0) ? seed_in : 32'hCAFE_2026;
            rh <= 0; rt <= 0; rc <= 0; wh <= 0; wt <= 0; wc <= 0;
        end else begin
            lfsr <= {{lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]}};
            bw_cnt <= bw_cnt + 3'd1;
            rd_rdata_valid <= 0;
            for (k = 0; k < rc; k = k + 1)
                if (rd_l[(rh + k) % 64] > 0) rd_l[(rh + k) % 64] <= rd_l[(rh + k) % 64] - 1'b1;
            if (rc > 0 && rd_l[rh] == 0 && (is_ideal || (is_bw_lim ? (bw_cnt == 3'd0) : (lfsr[6] | lfsr[7] | lfsr[14])))) begin
                rd_rdata_valid <= 1'b1;
                rd_rdata_data  <= mem[rd_q[rh]];
                rd_beat_cnt    <= rd_beat_cnt + 32'd1;
                rh <= (rh + 1) % 64;
                rc <= rc - 1 + ((rd_cmd_valid && rd_cmd_ready) ? 1 : 0);
            end else if (rd_cmd_valid && rd_cmd_ready) begin
                rc <= rc + 1;
            end
            if (rd_cmd_valid && rd_cmd_ready) begin
                rd_q[rt] <= rd_cmd_addr;
                rd_l[rt] <= (is_ideal || is_bw_lim) ? 4'd0 : (4'd1 + lfsr[9:8]);
                rt <= (rt + 1) % 64;
            end
            if (wr_cmd_valid && wr_cmd_ready) begin
                wr_q[wt] <= wr_cmd_addr;
                wt <= (wt + 1) % 64;
            end
            if (wr_wdata_valid && wr_wdata_ready) begin
                for (k = 0; k < 16; k = k + 1)
                    if (wr_wdata_we[k]) mem[wr_q[wh]][k*8 +: 8] <= wr_wdata_data[k*8 +: 8];
                wh <= (wh + 1) % 64;
            end
            case ({{wr_cmd_valid && wr_cmd_ready, wr_wdata_valid && wr_wdata_ready}})
                2'b10: wc <= wc + 1;
                2'b01: wc <= wc - 1;
                default: ;
            endcase
        end
    end
endmodule

module {tb_name};
    reg sys_clk = 0, sys_rst = 1;
    always #5 sys_clk = ~sys_clk;

    reg        c_start = 0, c_srst = 0;
    reg [31:0] c_fl = 0, c_ib = 0, c_wb = 0, c_eb = 0, c_ob = 0, c_is = 0, c_os = 0, c_kl = 0, c_qt = 0;
    reg [31:0] c_i2b = 0, c_i2s = 0, c_sp = 0, c_wn = 0, c_pd = 0, c_tc = 0;
    wire       c_busy, c_done, c_derr, c_cerr;
    wire [31:0] c_fm, c_cy, c_st;
    wire       rc_v, rc_r, rd_v, wc_v, wc_r, wd_v, wd_r;
    wire [{self.ADDR_WIDTH - 1}:0] rc_a, wc_a;
    wire [15:0] wd_we;
    wire [127:0] rd_d, wd_d;

    reg [31:0] sim_cfg [0:5];
    reg [31:0] jobs_flat [0:{self.MAX_JOBS * 15 - 1}];
    reg [31:0] seed_reg = 32'hCAFE_2026;
    reg [1:0]  dram_mode_reg = 2'd0;
    reg        log_per_job = 0;
    wire [31:0] dram_rd_beats;

    {mod_name} u_dut (
        .sys_clk(sys_clk), .sys_rst(sys_rst),
        .cmd_start(c_start), .cmd_soft_reset(c_srst),
        .cfg_flags(c_fl), .cfg_in_base(c_ib), .cfg_w_base(c_wb), .cfg_epi_base(c_eb), .cfg_out_base(c_ob),
        .cfg_in_stride(c_is), .cfg_out_stride(c_os), .cfg_k_len(c_kl), .cfg_quant(c_qt),
        .cfg_in2_base(c_i2b), .cfg_in2_stride(c_i2s), .cfg_spatial(c_sp), .cfg_window(c_wn),
        .cfg_pad_zp(c_pd), .cfg_tile_coord(c_tc),
        .sts_busy(c_busy), .sts_done(c_done), .sts_dma_err(c_derr), .sts_cfg_err(c_cerr),
        .sts_feat_mask(c_fm), .sts_cycles(c_cy), .sts_stalls(c_st),
        .rd_cmd_valid(rc_v), .rd_cmd_ready(rc_r), .rd_cmd_addr(rc_a), .rd_rdata_valid(rd_v), .rd_rdata_data(rd_d),
        .wr_cmd_valid(wc_v), .wr_cmd_ready(wc_r), .wr_cmd_addr(wc_a), .wr_wdata_valid(wd_v), .wr_wdata_ready(wd_r), .wr_wdata_we(wd_we), .wr_wdata_data(wd_d)
    );

    dram_sim_{tag} u_dram (
        .clk(sys_clk), .rst(sys_rst), .dram_mode(dram_mode_reg), .seed_in(seed_reg),
        .rd_cmd_valid(rc_v), .rd_cmd_ready(rc_r), .rd_cmd_addr(rc_a), .rd_rdata_valid(rd_v), .rd_rdata_data(rd_d),
        .wr_cmd_valid(wc_v), .wr_cmd_ready(wc_r), .wr_cmd_addr(wc_a), .wr_wdata_valid(wd_v), .wr_wdata_ready(wd_r), .wr_wdata_we(wd_we), .wr_wdata_data(wd_d),
        .rd_beat_cnt(dram_rd_beats)
    );
{"".join(gate_decls)}

    integer n_jobs, end_word, run_gates, j, base_i, t;
    longint unsigned tot_cy = 0, tot_st = 0;

    initial begin
        $readmemh("sim_cfg.hex", sim_cfg);
        n_jobs        = sim_cfg[0];
        end_word      = sim_cfg[1];
        seed_reg      = sim_cfg[2];
        run_gates     = sim_cfg[3];
        dram_mode_reg = sim_cfg[4][1:0];
        log_per_job   = (sim_cfg[5] != 32'd0);
        $readmemh("mem_init.hex", u_dram.mem, 0, end_word);
        if (n_jobs > 0)
            $readmemh("jobs_in.hex", jobs_flat, 0, n_jobs * 15 - 1);

        repeat (6) @(posedge sys_clk);
        sys_rst <= 0;
        repeat (2) @(posedge sys_clk);
        if (c_fm !== 32'd{int(cfg.feature_mask)})
            $fatal(1, "Expected feature_mask=0x%x, got 0x%x", 32'd{int(cfg.feature_mask)}, c_fm);

        if (run_gates != 0) begin
{chr(10).join(gate_checks)}
        end

        // Intentionally NO soft_reset between jobs to verify clean FSM transitions across all sub-engines!
        for (j = 0; j < n_jobs; j = j + 1) begin
            base_i = j * 15;
            @(posedge sys_clk);
            c_fl  <= jobs_flat[base_i + 0];
            c_ib  <= jobs_flat[base_i + 1];
            c_wb  <= jobs_flat[base_i + 2];
            c_eb  <= jobs_flat[base_i + 3];
            c_ob  <= jobs_flat[base_i + 4];
            c_is  <= jobs_flat[base_i + 5];
            c_os  <= jobs_flat[base_i + 6];
            c_kl  <= jobs_flat[base_i + 7];
            c_qt  <= jobs_flat[base_i + 8];
            c_i2b <= jobs_flat[base_i + 9];
            c_i2s <= jobs_flat[base_i + 10];
            c_sp  <= jobs_flat[base_i + 11];
            c_wn  <= jobs_flat[base_i + 12];
            c_pd  <= jobs_flat[base_i + 13];
            c_tc  <= jobs_flat[base_i + 14];
            @(posedge sys_clk); c_start <= 1'b1;
            @(posedge sys_clk); c_start <= 1'b0;
            @(posedge sys_clk);
            t = 0;
            while (!(c_done && !c_busy) && t < 2500000) begin
                @(posedge sys_clk);
                t = t + 1;
            end
            if (!c_done || c_busy || c_derr || c_cerr) begin
                $display("XSIM_JOB_FAIL idx=%0d done=%b busy=%b derr=%b cerr=%b t=%0d fl=0x%08x",
                         j, c_done, c_busy, c_derr, c_cerr, t, c_fl);
                $fatal(1);
            end
            if (log_per_job)
                $display("XSIM_JOB_CY idx=%0d cy=%0d st=%0d", j, c_cy, c_st);
            tot_cy = tot_cy + c_cy;
            tot_st = tot_st + c_st;
        end

        $writememh("mem_out.hex", u_dram.mem, 0, end_word);
        $display("XSIM_BATCH_OK jobs=%0d cy=%0d st=%0d rb=%0d", n_jobs, tot_cy, tot_st, dram_rd_beats);
        $finish;
    end
endmodule
""", encoding="utf-8")

        self.env = os.environ.copy()
        self.env["PATH"] = f"{_VIVADO_BIN}:/root/conda_envs/litexR1/bin:{self.env.get('PATH', '')}"
        if os.path.isdir("/usr/lib/x86_64-linux-gnu"):
            self.env["LIBRARY_PATH"] = f"/usr/lib/x86_64-linux-gnu:{self.env.get('LIBRARY_PATH', '')}".rstrip(":")

        for cmd in [
            [str(_VIVADO_BIN / "xvlog"), "-sv", *v_files, str(tb_sv)],
            [str(_VIVADO_BIN / "xelab"), tb_name, "-s", self.snap, "-debug", "off"],
        ]:
            proc = subprocess.run(cmd, cwd=str(self.sim_dir), env=self.env, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"Vivado compile failed ({cmd[0]}):\n{proc.stdout}\n{proc.stderr}")

    def run_jobs(
        self,
        mem_init: bytes | bytearray,
        jobs: list[tuple[int, ...]],
        seed: int = 0x5A3F2026,
        run_gates: bool = False,
        ideal_dram: bool = False,
        bw_limit_dram: bool = False,
        log_per_job: bool = False,
    ) -> bytearray:
        if len(jobs) > self.MAX_JOBS:
            raise ValueError(f"Job count {len(jobs)} exceeds MAX_JOBS={self.MAX_JOBS}.")
        total_bytes = align_up(max(16, len(mem_init)), 16)
        n_words     = total_bytes // 16
        if n_words > self.MAX_WORDS:
            raise ValueError(f"DRAM image {total_bytes}B exceeds {self.MAX_WORDS * 16}B.")
        padded = bytearray(total_bytes)
        padded[:len(mem_init)] = mem_init

        dram_mode = 2 if bw_limit_dram else (1 if ideal_dram else 0)
        (self.sim_dir / "sim_cfg.hex").write_text(
            f"{len(jobs):08x}\n{n_words - 1:08x}\n{seed & 0xFFFFFFFF:08x}\n"
            f"{1 if run_gates else 0:08x}\n{dram_mode:08x}\n{1 if log_per_job else 0:08x}\n",
            encoding="utf-8",
        )
        with open(self.sim_dir / "mem_init.hex", "w", encoding="utf-8") as f:
            f.writelines(f"{padded[w * 16:(w + 1) * 16][::-1].hex()}\n" for w in range(n_words))
        if jobs:
            with open(self.sim_dir / "jobs_in.hex", "w", encoding="utf-8") as f:
                for jb in jobs:
                    assert len(jb) == 15
                    for v in jb:
                        f.write(f"{int(v) & 0xFFFFFFFF:08x}\n")

        proc = subprocess.run(
            [str(_VIVADO_BIN / "xsim"), self.snap, "-R"],
            cwd=str(self.sim_dir),
            env=self.env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or "XSIM_BATCH_OK" not in proc.stdout:
            raise AssertionError(f"xsim ({self.tag}) failed:\n{proc.stdout}\n{proc.stderr}")

        m_cy = re.search(r"XSIM_BATCH_OK jobs=(\d+) cy=(\d+) st=(\d+) rb=(\d+)", proc.stdout)
        if m_cy:
            self.last_batch_cycles   = int(m_cy.group(2))
            self.last_batch_stalls   = int(m_cy.group(3))
            self.last_batch_rd_beats = int(m_cy.group(4))
        if log_per_job:
            self.last_job_cycles = [
                int(m.group(1))
                for m in re.finditer(r"XSIM_JOB_CY idx=\d+ cy=(\d+) st=\d+", proc.stdout)
            ]

        out_mem = bytearray(total_bytes)
        out_lines = [
            ln.strip()
            for ln in (self.sim_dir / "mem_out.hex").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("/")
        ]
        for w in range(n_words):
            out_mem[w * 16:(w + 1) * 16] = bytes.fromhex(out_lines[w])[::-1]
        return out_mem


def _build_xsim_litex_runtime_so(work_dir: Path) -> ctypes.CDLL:
    """Compile `litexnn_runtime.c + litexnn_ops_cpu.c + litexnn_hal_litex.c` bridged live to `xsim`."""
    bridge_c  = work_dir / "xsim_p4_verify_bridge.c"
    bridge_so = work_dir / "liblitexnn_p4_verify_xsim.so"
    bridge_c.write_text(r"""
#include <stddef.h>
#include <stdint.h>
#include "litexnn_hal.h"

#define XSIM_BRIDGE_MAX_JOBS 4096u

typedef void (*litexnn_xsim_flush_fn)(void);

static uint32_t              g_csr[32];
static uintptr_t             g_dram_base = 0u;
static uint32_t              g_jobs[XSIM_BRIDGE_MAX_JOBS * 15u];
static uint32_t              g_job_cnt   = 0u;
static litexnn_xsim_flush_fn g_flush_cb  = NULL;
static uint8_t               g_defer_sync_flush = 0u;

#define CSR_LITEXNN_CAPS0_ADDR 1
#define LITEXNN_DMA_BASE_OFFSET (g_dram_base)

static inline uint32_t litexnn_caps0_read(void)             { return g_csr[0]; }
static inline uint32_t litexnn_caps1_read(void)             { return g_csr[1]; }
static inline uint32_t litexnn_dtype_mask_read(void)        { return g_csr[2]; }
static inline uint32_t litexnn_status_read(void)            { return g_csr[4]; }
static inline uint32_t litexnn_perf_cycles_read(void)       { return g_csr[14]; }
static inline uint32_t litexnn_perf_stall_cycles_read(void) { return g_csr[15]; }
static inline uint32_t litexnn_feature_mask_read(void)      { return g_csr[16]; }

static inline void litexnn_flags_write(uint32_t v)          { g_csr[5]  = v; }
static inline void litexnn_in_base_write(uint32_t v)        { g_csr[6]  = v; }
static inline void litexnn_weight_base_write(uint32_t v)    { g_csr[7]  = v; }
static inline void litexnn_epi_base_write(uint32_t v)       { g_csr[8]  = v; }
static inline void litexnn_out_base_write(uint32_t v)       { g_csr[9]  = v; }
static inline void litexnn_in_row_stride_write(uint32_t v)  { g_csr[10] = v; }
static inline void litexnn_out_row_stride_write(uint32_t v) { g_csr[11] = v; }
static inline void litexnn_k_len_write(uint32_t v)          { g_csr[12] = v; }
static inline void litexnn_quant_cfg_write(uint32_t v)      { g_csr[13] = v; }
static inline void litexnn_in2_base_write(uint32_t v)       { g_csr[17] = v; }
static inline void litexnn_in2_stride_write(uint32_t v)     { g_csr[18] = v; }
static inline void litexnn_spatial_cfg_write(uint32_t v)    { g_csr[19] = v; }
static inline void litexnn_window_cfg_write(uint32_t v)     { g_csr[20] = v; }
static inline void litexnn_pad_zp_cfg_write(uint32_t v)     { g_csr[21] = v; }
static inline void litexnn_tile_coord_write(uint32_t v)     { g_csr[22] = v; }

static inline void litexnn_ctrl_write(uint32_t v)
{
    g_csr[3] = v;
    if ((v & LITEXNN_CTRL_START) != 0u) {
        if (g_job_cnt >= XSIM_BRIDGE_MAX_JOBS && g_flush_cb != NULL) {
            g_flush_cb();
        }
        if (g_job_cnt < XSIM_BRIDGE_MAX_JOBS) {
            uint32_t *d = &g_jobs[g_job_cnt * 15u];
            d[0]  = g_csr[5];
            d[1]  = g_csr[6];
            d[2]  = g_csr[7];
            d[3]  = g_csr[8];
            d[4]  = g_csr[9];
            d[5]  = g_csr[10];
            d[6]  = g_csr[11];
            d[7]  = g_csr[12];
            d[8]  = g_csr[13];
            d[9]  = g_csr[17];
            d[10] = g_csr[18];
            d[11] = g_csr[19];
            d[12] = g_csr[20];
            d[13] = g_csr[21];
            d[14] = g_csr[22];
            g_job_cnt += 1u;
            g_csr[4]  = LITEXNN_STATUS_DONE;
            g_csr[14] = 1u;
            g_csr[15] = 0u;
        }
    }
}

#define litexnn_hal_sync_for_cpu litexnn_hal_sync_for_cpu_inner
#include "litexnn_hal_litex.c"
#undef litexnn_hal_sync_for_cpu

void litexnn_hal_sync_for_cpu(const void *addr, uint32_t bytes)
{
    litexnn_hal_sync_for_cpu_inner(addr, bytes);
    if (g_defer_sync_flush == 0u && g_job_cnt > 0u && g_flush_cb != NULL) {
        g_flush_cb();
    }
}

void xsim_bridge_configure(
    uintptr_t dram_base,
    uint32_t caps0,
    uint32_t caps1,
    uint32_t dtype_mask,
    uint32_t feature_mask,
    uint8_t defer_sync_flush,
    litexnn_xsim_flush_fn cb)
{
    g_dram_base        = dram_base;
    g_csr[0]           = caps0;
    g_csr[1]           = caps1;
    g_csr[2]           = dtype_mask;
    g_csr[4]           = LITEXNN_STATUS_DONE;
    g_csr[16]          = feature_mask;
    g_job_cnt          = 0u;
    g_defer_sync_flush = defer_sync_flush;
    g_flush_cb         = cb;
}

uint32_t xsim_bridge_pop_jobs(uint32_t *out_words)
{
    uint32_t n = g_job_cnt;
    if (out_words != NULL && n > 0u) {
        for (uint32_t i = 0u; i < n * 15u; ++i) {
            out_words[i] = g_jobs[i];
        }
    }
    g_job_cnt = 0u;
    return n;
}
""", encoding="utf-8")

    src_dir = Path(get_src_dir())
    c_files = [
        str(bridge_c),
        *[str(p) for p in get_host_sources() if not str(p).endswith("litexnn_hal_sw.c")],
    ]
    subprocess.run(
        [
            "/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", f"-I{get_include_dir()}", f"-I{src_dir}",
            *c_files, "-o", str(bridge_so),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(bridge_so))
    lib.litexnn_init.argtypes = [
        ctypes.POINTER(CContext), ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
    ]
    lib.litexnn_init.restype = ctypes.c_int
    lib.litexnn_run.argtypes = [ctypes.POINTER(CContext), ctypes.c_void_p, ctypes.c_void_p]
    lib.litexnn_run.restype  = ctypes.c_int
    lib.litexnn_set_max_k_chunk.argtypes = [ctypes.POINTER(CContext), ctypes.c_uint32]
    lib.litexnn_set_max_k_chunk.restype  = None
    lib.xsim_bridge_configure.argtypes = [
        ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8, ctypes.c_void_p,
    ]
    lib.xsim_bridge_configure.restype = None
    lib.xsim_bridge_pop_jobs.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    lib.xsim_bridge_pop_jobs.restype  = ctypes.c_uint32
    return lib


def _run_pkg_on_vivado_xsim(
    xsim_lib: ctypes.CDLL,
    runner: _XSimPhase4VerifyRunner,
    pkg_bytes: bytes,
    q_in: np.ndarray,
    out_bytes: int,
    out_np_dtype: np.dtype,
    seed: int = 0x20261205,
    caps_cfg: HardwareConfig | None = None,
    ideal_dram: bool = False,
    bw_limit_dram: bool = False,
    run_gates: bool = False,
    max_k_chunk: int = 0,
) -> tuple[np.ndarray, int, int, int]:
    """Execute a compiled `litexnn_pkg.bin` end-to-end on Vivado `xsim`, returning `(out, tiles, cyc, stalls)`."""
    hdr       = PackageHeader.unpack(pkg_bytes)
    pkg_off   = 0
    arena_off = align_up(len(pkg_bytes) + 256, 256)
    in_off    = align_up(arena_off + hdr.arena_bytes + 256, 64)
    out_off   = align_up(in_off + align_up(q_in.nbytes, 64) + 64, 64)
    tot_bytes = align_up(out_off + align_up(out_bytes, 64) + 64, 64)

    dram   = AlignedBuffer(tot_bytes)
    in_raw = np.ascontiguousarray(q_in).tobytes()
    ctypes.memmove(dram.addr + pkg_off, pkg_bytes, len(pkg_bytes))
    ctypes.memmove(dram.addr + in_off,  in_raw,    len(in_raw))

    words_buf         = (ctypes.c_uint32 * (runner.MAX_JOBS * 15))()
    dispatched_tiles  = 0
    total_xsim_cycles = 0
    total_xsim_stalls = 0
    pending_gates     = run_gates

    @ctypes.CFUNCTYPE(None)
    def _flush_cb():
        nonlocal dispatched_tiles, total_xsim_cycles, total_xsim_stalls, pending_gates
        n_jobs = int(xsim_lib.xsim_bridge_pop_jobs(words_buf))
        if n_jobs == 0 and not pending_gates:
            return
        dispatched_tiles += n_jobs
        jobs = [
            tuple(int(words_buf[j * 15 + k]) for k in range(15))
            for j in range(n_jobs)
        ]
        cur_img = dram.read_bytes(tot_bytes, 0)
        new_img = runner.run_jobs(
            cur_img,
            jobs,
            seed=seed ^ dispatched_tiles,
            run_gates=pending_gates,
            ideal_dram=ideal_dram,
            bw_limit_dram=bw_limit_dram,
        )
        pending_gates = False
        total_xsim_cycles += runner.last_batch_cycles
        total_xsim_stalls += runner.last_batch_stalls
        ctypes.memmove(dram.addr, bytes(new_img[:tot_bytes]), tot_bytes)

    cfg = caps_cfg if caps_cfg is not None else runner.cfg
    xsim_lib.xsim_bridge_configure(
        dram.addr,
        cfg.hw_caps_word0,
        cfg.hw_caps_word1,
        cfg.dtype_mask,
        cfg.feature_mask,
        0,
        ctypes.cast(_flush_cb, ctypes.c_void_p),
    )

    ctx = CContext()
    rc  = xsim_lib.litexnn_init(
        ctypes.byref(ctx),
        dram.addr + pkg_off,
        len(pkg_bytes),
        dram.addr + arena_off,
        hdr.arena_bytes,
    )
    if rc != LITEXNN_OK:
        raise AssertionError(f"xsim litexnn_init failed with rc={rc}")
    if max_k_chunk > 0:
        xsim_lib.litexnn_set_max_k_chunk(ctypes.byref(ctx), int(max_k_chunk))

    rc = xsim_lib.litexnn_run(
        ctypes.byref(ctx),
        dram.addr + in_off,
        dram.addr + out_off,
    )
    if rc != LITEXNN_OK:
        raise AssertionError(f"xsim litexnn_run failed with rc={rc}")

    _flush_cb()
    xsim_lib.xsim_bridge_configure(0, 0, 0, 0, 0, 0, None)
    out_raw = dram.read_bytes(out_bytes, out_off)
    return np.frombuffer(out_raw, dtype=out_np_dtype).copy(), dispatched_tiles, total_xsim_cycles, total_xsim_stalls


# Synthetic Mixed-Precision ONNX Builders (`W4A8` + `W8A8` + `INT8`/`UINT8` Activations) -----------

def _add_w_dq_2d(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    rng: np.random.Generator,
    prefix: str,
    k_cols: int,
    n_cols: int,
    w_bits: int = 4,
    is_uint: bool = False,
    group_size: int = 0,
    asym_w_zp: bool = False,
    w_kn_fp_override: np.ndarray | None = None,
) -> str:
    """Append a `DequantizeLinear` 2D `[K, N]` weight initializer (`INT4`/`UINT4`/`INT8`) and return its output name."""
    w_kn_fp = (
        np.ascontiguousarray(w_kn_fp_override, dtype=np.float32)
        if w_kn_fp_override is not None
        else (rng.standard_normal((k_cols, n_cols)) * 0.16).astype(np.float32)
    )
    if w_bits == 8:
        sc_n = np.maximum(np.max(np.abs(w_kn_fp), axis=0) / 127.0, 1e-5).astype(np.float32)
        w_q = np.clip(np.rint(w_kn_fp / sc_n[None, :]), -127, 127).astype(np.int8)
        inits.extend([
            numpy_helper.from_array(w_q, f"{prefix}_wq"),
            numpy_helper.from_array(sc_n, f"{prefix}_wsc"),
            numpy_helper.from_array(np.zeros((n_cols,), dtype=np.int8), f"{prefix}_wzp"),
        ])
        nodes.append(helper.make_node("DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"], [f"{prefix}_wdq"], axis=1))
        return f"{prefix}_wdq"

    tp_dt = TensorProto.UINT4 if is_uint else TensorProto.INT4
    if group_size > 0:
        n_grps = (k_cols + group_size - 1) // group_size
        sc_gn = np.zeros((n_grps, n_cols), dtype=np.float32)
        zp_gn = np.zeros((n_grps, n_cols), dtype=(np.uint8 if is_uint else np.int8))
        w_q = np.zeros((k_cols, n_cols), dtype=(np.uint8 if is_uint else np.int8))
        for g in range(n_grps):
            k0, k1 = g * group_size, min(k_cols, (g + 1) * group_size)
            blk = w_kn_fp[k0:k1, :]
            if is_uint:
                if asym_w_zp:
                    lo = np.minimum(-1e-4, blk.min(axis=0))
                    hi = np.maximum(1e-4, blk.max(axis=0))
                    sc = np.maximum((hi - lo) / 15.0, 1e-5).astype(np.float32)
                    zp = np.clip(np.rint(-lo / sc), 0, 15).astype(np.uint8)
                    zp = np.where(zp == 8, 6, zp).astype(np.uint8)
                else:
                    sc = np.maximum(np.max(np.abs(blk), axis=0) / 7.0, 1e-5).astype(np.float32)
                    zp = np.full((n_cols,), 8, dtype=np.uint8)
                q_blk = np.clip(np.rint(blk / sc[None, :]) + zp[None, :], 0, 15).astype(np.uint8)
            else:
                if asym_w_zp:
                    lo = np.minimum(-1e-4, blk.min(axis=0))
                    hi = np.maximum(1e-4, blk.max(axis=0))
                    sc = np.maximum((hi - lo) / 15.0, 1e-5).astype(np.float32)
                    zp = np.clip(np.rint(-lo / sc) - 8, -8, 7).astype(np.int8)
                    zp = np.where(zp == 0, -2, zp).astype(np.int8)
                else:
                    sc = np.maximum(np.max(np.abs(blk), axis=0) / 7.0, 1e-5).astype(np.float32)
                    zp = np.zeros((n_cols,), dtype=np.int8)
                q_blk = np.clip(np.rint(blk / sc[None, :]) + zp[None, :], -8, 7).astype(np.int8)
            sc_gn[g] = sc
            zp_gn[g] = zp
            w_q[k0:k1] = q_blk
        inits.extend([
            helper.make_tensor(f"{prefix}_wq", tp_dt, [k_cols, n_cols], w_q.flatten().tolist()),
            numpy_helper.from_array(sc_gn, f"{prefix}_wsc"),
            helper.make_tensor(f"{prefix}_wzp", tp_dt, [n_grps, n_cols], zp_gn.flatten().tolist()),
        ])
        nodes.append(helper.make_node(
            "DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"],
            [f"{prefix}_wdq"], axis=0, block_size=group_size,
        ))
        return f"{prefix}_wdq"

    if is_uint:
        if asym_w_zp:
            lo = np.minimum(-1e-4, w_kn_fp.min(axis=0))
            hi = np.maximum(1e-4, w_kn_fp.max(axis=0))
            sc_n = np.maximum((hi - lo) / 15.0, 1e-5).astype(np.float32)
            zp_n = np.clip(np.rint(-lo / sc_n), 0, 15).astype(np.uint8)
            zp_n = np.where(zp_n == 8, 5, zp_n).astype(np.uint8)
        else:
            sc_n = np.maximum(np.max(np.abs(w_kn_fp), axis=0) / 7.0, 1e-5).astype(np.float32)
            zp_n = np.full((n_cols,), 8, dtype=np.uint8)
        w_q = np.clip(np.rint(w_kn_fp / sc_n[None, :]) + zp_n[None, :], 0, 15).astype(np.uint8)
    else:
        if asym_w_zp:
            lo = np.minimum(-1e-4, w_kn_fp.min(axis=0))
            hi = np.maximum(1e-4, w_kn_fp.max(axis=0))
            sc_n = np.maximum((hi - lo) / 15.0, 1e-5).astype(np.float32)
            zp_n = np.clip(np.rint(-lo / sc_n) - 8, -8, 7).astype(np.int8)
            zp_n = np.where(zp_n == 0, -3, zp_n).astype(np.int8)
        else:
            sc_n = np.maximum(np.max(np.abs(w_kn_fp), axis=0) / 7.0, 1e-5).astype(np.float32)
            zp_n = np.zeros((n_cols,), dtype=np.int8)
        w_q = np.clip(np.rint(w_kn_fp / sc_n[None, :]) + zp_n[None, :], -8, 7).astype(np.int8)

    inits.extend([
        helper.make_tensor(f"{prefix}_wq", tp_dt, [k_cols, n_cols], w_q.flatten().tolist()),
        numpy_helper.from_array(sc_n, f"{prefix}_wsc"),
        helper.make_tensor(f"{prefix}_wzp", tp_dt, [n_cols], zp_n.flatten().tolist()),
    ])
    nodes.append(helper.make_node("DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"], [f"{prefix}_wdq"], axis=1))
    return f"{prefix}_wdq"


def _add_conv_or_deconv_w_dq(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    rng: np.random.Generator,
    prefix: str,
    shape_4d: tuple[int, int, int, int],
    w_bits: int = 4,
    is_uint: bool = False,
    group_size: int = 0,
    asym_w_zp: bool = False,
    is_deconv_iohw: bool = False,
) -> str:
    """Append a 4D `Conv` (`OIHW`) or `ConvTranspose` (`IOHW`) quantized weight `DequantizeLinear`."""
    d0, d1, kh, kw = shape_4d
    w_fp = (rng.standard_normal(shape_4d) * 0.14).astype(np.float32)
    ch_ax = 1 if is_deconv_iohw else 0
    ic_ax = 0 if is_deconv_iohw else 1
    out_ch = d1 if is_deconv_iohw else d0
    in_ch  = d0 if is_deconv_iohw else d1

    if w_bits == 8:
        moved = np.moveaxis(w_fp, ch_ax, 0).reshape(out_ch, -1)
        sc_1d = np.maximum(np.max(np.abs(moved), axis=1) / 127.0, 1e-5).astype(np.float32)
        bsh = [1, 1, 1, 1]
        bsh[ch_ax] = out_ch
        w_q = np.clip(np.rint(w_fp / sc_1d.reshape(bsh)), -127, 127).astype(np.int8)
        inits.extend([
            numpy_helper.from_array(w_q, f"{prefix}_wq"),
            numpy_helper.from_array(sc_1d, f"{prefix}_wsc"),
            numpy_helper.from_array(np.zeros((out_ch,), dtype=np.int8), f"{prefix}_wzp"),
        ])
        nodes.append(helper.make_node(
            "DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"],
            [f"{prefix}_wdq"], axis=ch_ax,
        ))
        return f"{prefix}_wdq"

    tp_dt = TensorProto.UINT4 if is_uint else TensorProto.INT4
    if group_size > 0:
        n_blk = in_ch // group_size
        sc_sh = list(shape_4d)
        sc_sh[ic_ax] = n_blk
        sc_4d = np.zeros(sc_sh, dtype=np.float32)
        zp_4d = np.zeros(sc_sh, dtype=(np.uint8 if is_uint else np.int8))
        w_q   = np.zeros(shape_4d, dtype=(np.uint8 if is_uint else np.int8))
        for b in range(n_blk):
            c0, c1 = b * group_size, (b + 1) * group_size
            sl = [slice(None)] * 4
            sl[ic_ax] = slice(c0, c1)
            sl_b = [slice(None)] * 4
            sl_b[ic_ax] = b
            sub = w_fp[tuple(sl)]
            if is_uint:
                if asym_w_zp:
                    lo = np.minimum(-1e-4, sub.min(axis=ic_ax))
                    hi = np.maximum(1e-4, sub.max(axis=ic_ax))
                    sc = np.maximum((hi - lo) / 15.0, 1e-5).astype(np.float32)
                    zp = np.clip(np.rint(-lo / sc), 0, 15).astype(np.uint8)
                else:
                    sc = np.maximum(np.max(np.abs(sub), axis=ic_ax) / 7.0, 1e-5).astype(np.float32)
                    zp = np.full(sc.shape, 8, dtype=np.uint8)
                q_sub = np.clip(np.rint(sub / np.expand_dims(sc, axis=ic_ax)) + np.expand_dims(zp, axis=ic_ax), 0, 15).astype(np.uint8)
            else:
                if asym_w_zp:
                    lo = np.minimum(-1e-4, sub.min(axis=ic_ax))
                    hi = np.maximum(1e-4, sub.max(axis=ic_ax))
                    sc = np.maximum((hi - lo) / 15.0, 1e-5).astype(np.float32)
                    zp = np.clip(np.rint(-lo / sc) - 8, -8, 7).astype(np.int8)
                else:
                    sc = np.maximum(np.max(np.abs(sub), axis=ic_ax) / 7.0, 1e-5).astype(np.float32)
                    zp = np.zeros(sc.shape, dtype=np.int8)
                q_sub = np.clip(np.rint(sub / np.expand_dims(sc, axis=ic_ax)) + np.expand_dims(zp, axis=ic_ax), -8, 7).astype(np.int8)
            sc_4d[tuple(sl_b)] = sc
            zp_4d[tuple(sl_b)] = zp
            w_q[tuple(sl)] = q_sub
        inits.extend([
            helper.make_tensor(f"{prefix}_wq", tp_dt, list(shape_4d), w_q.flatten().tolist()),
            numpy_helper.from_array(sc_4d, f"{prefix}_wsc"),
            helper.make_tensor(f"{prefix}_wzp", tp_dt, sc_sh, zp_4d.flatten().tolist()),
        ])
        nodes.append(helper.make_node(
            "DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"],
            [f"{prefix}_wdq"], axis=ic_ax, block_size=group_size,
        ))
        return f"{prefix}_wdq"

    moved = np.moveaxis(w_fp, ch_ax, 0).reshape(out_ch, -1)
    bsh = [1, 1, 1, 1]
    bsh[ch_ax] = out_ch
    if is_uint:
        if asym_w_zp:
            lo = np.minimum(-1e-4, moved.min(axis=1))
            hi = np.maximum(1e-4, moved.max(axis=1))
            sc_1d = np.maximum((hi - lo) / 15.0, 1e-5).astype(np.float32)
            zp_1d = np.clip(np.rint(-lo / sc_1d), 0, 15).astype(np.uint8)
            zp_1d = np.where(zp_1d == 8, 5, zp_1d).astype(np.uint8)
        else:
            sc_1d = np.maximum(np.max(np.abs(moved), axis=1) / 7.0, 1e-5).astype(np.float32)
            zp_1d = np.full((out_ch,), 8, dtype=np.uint8)
        w_q = np.clip(np.rint(w_fp / sc_1d.reshape(bsh)) + zp_1d.reshape(bsh), 0, 15).astype(np.uint8)
    else:
        if asym_w_zp:
            lo = np.minimum(-1e-4, moved.min(axis=1))
            hi = np.maximum(1e-4, moved.max(axis=1))
            sc_1d = np.maximum((hi - lo) / 15.0, 1e-5).astype(np.float32)
            zp_1d = np.clip(np.rint(-lo / sc_1d) - 8, -8, 7).astype(np.int8)
            zp_1d = np.where(zp_1d == 0, -3, zp_1d).astype(np.int8)
        else:
            sc_1d = np.maximum(np.max(np.abs(moved), axis=1) / 7.0, 1e-5).astype(np.float32)
            zp_1d = np.zeros((out_ch,), dtype=np.int8)
        w_q = np.clip(np.rint(w_fp / sc_1d.reshape(bsh)) + zp_1d.reshape(bsh), -8, 7).astype(np.int8)

    inits.extend([
        helper.make_tensor(f"{prefix}_wq", tp_dt, list(shape_4d), w_q.flatten().tolist()),
        numpy_helper.from_array(sc_1d, f"{prefix}_wsc"),
        helper.make_tensor(f"{prefix}_wzp", tp_dt, [out_ch], zp_1d.flatten().tolist()),
    ])
    nodes.append(helper.make_node(
        "DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"],
        [f"{prefix}_wdq"], axis=ch_ax,
    ))
    return f"{prefix}_wdq"


def _build_flexible_w4_gemm_onnx(
    m_rows: int,
    k_cols: int,
    n_cols: int,
    rng: np.random.Generator,
    w_bits: int = 4,
    is_uint_w: bool = False,
    act_uint8: bool = False,
    group_size: int = 0,
    asym_w_zp: bool = False,
    act_op: str | None = None,
    w_kn_fp_override: np.ndarray | None = None,
) -> onnx.ModelProto:
    """Build an Opset 21 QDQ `MatMul + Add [+ Act]` model supporting both `INT8` & `UINT8` activations."""
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    act_dt = TensorProto.UINT8 if act_uint8 else TensorProto.INT8
    in_zp  = 124 if act_uint8 else -5
    out_zp = 131 if act_uint8 else 3
    in_sc  = 0.042
    out_sc = 0.078

    x_dq = _append_qdq(nodes, inits, "X", "x_in", in_sc, in_zp, act_dt)
    w_dq = _add_w_dq_2d(
        nodes, inits, rng, "g0", k_cols, n_cols,
        w_bits=w_bits, is_uint=is_uint_w, group_size=group_size,
        asym_w_zp=asym_w_zp, w_kn_fp_override=w_kn_fp_override,
    )
    b_fp = (rng.standard_normal((n_cols,)) * 0.04).astype(np.float32)
    inits.append(numpy_helper.from_array(b_fp, "b_fp"))
    nodes.append(helper.make_node("MatMul", [x_dq, w_dq], ["mm_raw"], name="mm"))
    nodes.append(helper.make_node("Add", ["mm_raw", "b_fp"], ["mm_b"], name="mm_add"))
    cur = "mm_b"
    if act_op is not None:
        mid_dq = _append_qdq(nodes, inits, cur, "pre_act", out_sc, out_zp, act_dt)
        nodes.append(helper.make_node(act_op, [mid_dq], ["act_fp"], name=f"act_{act_op.lower()}"))
        cur = "act_fp"
    y_dq = _append_qdq(nodes, inits, cur, "y_out", out_sc, out_zp, act_dt)
    nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))

    graph = helper.make_graph(
        nodes,
        f"flex_gemm_m{m_rows}_k{k_cols}_n{n_cols}",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, m_rows, k_cols])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, m_rows, n_cols])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def _append_matmul_nbits_proj(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    rng: np.random.Generator,
    prefix: str,
    x_name: str,
    k_cols: int,
    n_cols: int,
    block_size: int,
    out_sc: float,
    out_zp: int = 0,
    act_dt: int = TensorProto.INT8,
    explicit_zp: bool = False,
) -> str:
    """Append a `com.microsoft::MatMulNBits` (`UINT4`) projection + bias + QDQ and return output name."""
    n_blocks = (k_cols + block_size - 1) // block_size
    w_pad_k  = n_blocks * block_size
    w_u4     = np.full((n_cols, w_pad_k), 8, dtype=np.uint8)
    w_u4[:, :k_cols] = rng.integers(1, 15, size=(n_cols, k_cols), dtype=np.uint8)
    scales   = rng.uniform(0.010, 0.032, size=(n_cols, n_blocks)).astype(np.float32)
    bias_fp  = rng.uniform(-0.04, 0.04, size=(n_cols,)).astype(np.float32)

    mm_ins = [x_name, f"{prefix}_B", f"{prefix}_sc"]
    if explicit_zp:
        zp_u4 = rng.integers(5, 11, size=(n_cols, n_blocks), dtype=np.uint8)
        if k_cols < w_pad_k:
            w_u4[:, k_cols:] = zp_u4[:, -1:]
        inits.append(numpy_helper.from_array(pack_int4_nibbles(zp_u4, is_uint4=True), f"{prefix}_zp"))
        mm_ins.append(f"{prefix}_zp")
    else:
        mm_ins.append("")
    mm_ins.extend(["", f"{prefix}_bias"])

    inits.extend([
        numpy_helper.from_array(pack_int4_nibbles(w_u4.reshape(n_cols, n_blocks, block_size), is_uint4=True), f"{prefix}_B"),
        numpy_helper.from_array(scales, f"{prefix}_sc"),
        numpy_helper.from_array(bias_fp, f"{prefix}_bias"),
    ])
    nodes.append(helper.make_node(
        "MatMulNBits", mm_ins, [f"{prefix}_raw"],
        domain="com.microsoft", K=k_cols, N=n_cols, bits=4, block_size=block_size, name=prefix,
    ))
    return _append_qdq(nodes, inits, f"{prefix}_raw", f"{prefix}_q", out_sc, out_zp, act_dt)


def _build_arch1_vision_cnn_onnx(w4_body: bool = True, seed: int = 8101) -> onnx.ModelProto:
    """Arch 1 (`CNN+LOWBIT = 0x0B`): `W8A8` Stem/Head + `W4A8` (`3x3`/`1x1`/Grouped/Dilated) Body + `DWConv` + SE `Mul`."""
    rng   = np.random.default_rng(seed)
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    wb    = 4 if w4_body else 8

    x0 = _append_qdq(nodes, inits, "X", "in0", 0.032, 0, TensorProto.INT8)

    # 1. Sensitive First Layer (`W8A8` 3x3 Conv `3 -> 16`, pad=1 + SiLU `Sigmoid * x` -> `16x16x16`)
    w_st = _add_conv_or_deconv_w_dq(nodes, inits, rng, "stem", (16, 3, 3, 3), w_bits=8)
    inits.append(numpy_helper.from_array((rng.standard_normal((16,)) * 0.03).astype(np.float32), "stem_b"))
    nodes.append(helper.make_node("Conv", [x0, w_st, "stem_b"], ["stem_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], name="stem_w8"))
    st_c = _append_qdq(nodes, inits, "stem_raw", "stem_c", 0.05, 0, TensorProto.INT8)
    nodes.append(helper.make_node("Sigmoid", [st_c], ["stem_sig_raw"]))
    st_sig = _append_qdq(nodes, inits, "stem_sig_raw", "stem_sig", 1.0 / 128.0, -128, TensorProto.INT8)
    nodes.append(helper.make_node("Mul", [st_c, st_sig], ["stem_silu_raw"]))
    x1 = _append_qdq(nodes, inits, "stem_silu_raw", "stem_out", 0.045, 0, TensorProto.INT8)

    # 2. `W4A8` (`INT4`, `block_size=16`) Stride-2 `3x3` Conv (`16 -> 32` -> `8x8x32`) + Relu
    w_ds = _add_conv_or_deconv_w_dq(nodes, inits, rng, "ds", (32, 16, 3, 3), w_bits=wb, is_uint=False, group_size=16 if w4_body else 0)
    inits.append(numpy_helper.from_array((rng.standard_normal((32,)) * 0.02).astype(np.float32), "ds_b"))
    nodes.append(helper.make_node("Conv", [x1, w_ds, "ds_b"], ["ds_raw"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], name="ds_w4"))
    nodes.append(helper.make_node("Relu", ["ds_raw"], ["ds_relu"]))
    x2 = _append_qdq(nodes, inits, "ds_relu", "ds_out", 0.055, 0, TensorProto.INT8)

    # 3. `W8A8` `3x3` `DWConv` (`group=32`) + SE-Block (`GAP -> W4A8 1x1 Squeeze/Excite + Sigmoid -> Mul`)
    w_dw = _add_conv_or_deconv_w_dq(nodes, inits, rng, "dw", (32, 1, 3, 3), w_bits=8)
    inits.append(numpy_helper.from_array((rng.standard_normal((32,)) * 0.02).astype(np.float32), "dw_b"))
    nodes.append(helper.make_node("Conv", [x2, w_dw, "dw_b"], ["dw_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=32, name="dw_w8"))
    x_dw = _append_qdq(nodes, inits, "dw_raw", "dw_out", 0.055, 0, TensorProto.INT8)

    nodes.append(helper.make_node("GlobalAveragePool", [x_dw], ["se_gap_raw"]))
    se_gap = _append_qdq(nodes, inits, "se_gap_raw", "se_gap", 0.055, 0, TensorProto.INT8)
    w_se1 = _add_conv_or_deconv_w_dq(nodes, inits, rng, "se1", (16, 32, 1, 1), w_bits=wb, is_uint=True, group_size=16 if w4_body else 0)
    nodes.append(helper.make_node("Conv", [se_gap, w_se1], ["se1_raw"], kernel_shape=[1, 1], name="se_fc1_w4"))
    nodes.append(helper.make_node("Relu", ["se1_raw"], ["se1_relu"]))
    se_h = _append_qdq(nodes, inits, "se1_relu", "se_h", 0.05, 0, TensorProto.INT8)
    w_se2 = _add_conv_or_deconv_w_dq(nodes, inits, rng, "se2", (32, 16, 1, 1), w_bits=wb, is_uint=False, asym_w_zp=w4_body)
    nodes.append(helper.make_node("Conv", [se_h, w_se2], ["se2_raw"], kernel_shape=[1, 1], name="se_fc2_w4"))
    se2_q = _append_qdq(nodes, inits, "se2_raw", "se2_pre", 0.06, 0, TensorProto.INT8)
    nodes.append(helper.make_node("Sigmoid", [se2_q], ["se_sig_raw"]))
    se_gate = _append_qdq(nodes, inits, "se_sig_raw", "se_gate", 1.0 / 128.0, -128, TensorProto.INT8)
    nodes.append(helper.make_node("Mul", [x_dw, se_gate], ["se_mul_raw"], name="se_bcast_mul"))
    x3 = _append_qdq(nodes, inits, "se_mul_raw", "se_out", 0.055, 0, TensorProto.INT8)

    # 4. `W4A8` (`UINT4` asym per-channel) `group=2` `3x3` Conv (`32 -> 32`) + `W4A8` (`INT4`, `block_size=32`) Dilated `d=2` `3x3` Conv + Add
    w_gc = _add_conv_or_deconv_w_dq(nodes, inits, rng, "gconv", (32, 16, 3, 3), w_bits=wb, is_uint=True, asym_w_zp=w4_body)
    nodes.append(helper.make_node("Conv", [x3, w_gc], ["gc_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=2, name="grp_conv_w4"))
    x_gc = _append_qdq(nodes, inits, "gc_raw", "gc_out", 0.06, 0, TensorProto.INT8)

    w_dil = _add_conv_or_deconv_w_dq(nodes, inits, rng, "dconv", (32, 32, 3, 3), w_bits=wb, is_uint=False, group_size=32 if w4_body else 0)
    nodes.append(helper.make_node(
        "Conv", [x_gc, w_dil], ["dil_raw"],
        kernel_shape=[3, 3], dilations=[2, 2], pads=[2, 2, 2, 2], name="dil_conv_w4",
    ))
    x_dil = _append_qdq(nodes, inits, "dil_raw", "dil_out", 0.06, 0, TensorProto.INT8)
    nodes.append(helper.make_node("Add", [x3, x_dil], ["res_raw"]))
    x4 = _append_qdq(nodes, inits, "res_raw", "res_out", 0.065, 0, TensorProto.INT8)

    # 5. `W4A8` (`UINT4`, `block_size=16`) `1x1` Conv (`32 -> 32`) + `HardSwish` (`FUSED_LUT`)
    w_pw = _add_conv_or_deconv_w_dq(nodes, inits, rng, "pw", (32, 32, 1, 1), w_bits=wb, is_uint=True, group_size=16 if w4_body else 0)
    inits.append(numpy_helper.from_array((rng.standard_normal((32,)) * 0.02).astype(np.float32), "pw_b"))
    nodes.append(helper.make_node("Conv", [x4, w_pw, "pw_b"], ["pw_raw"], kernel_shape=[1, 1], name="pw1x1_w4"))
    pw_pre = _append_qdq(nodes, inits, "pw_raw", "pw_pre", 0.07, 0, TensorProto.INT8)
    nodes.append(helper.make_node("HardSwish", [pw_pre], ["pw_hs"]))
    x5 = _append_qdq(nodes, inits, "pw_hs", "pw_out", 0.06, 0, TensorProto.INT8)

    # 6. `GAP` -> `Flatten` -> Sensitive Last Layer (`W8A8` `Gemm` `32 -> 10`)
    nodes.append(helper.make_node("GlobalAveragePool", [x5], ["gap_raw"]))
    x_gap = _append_qdq(nodes, inits, "gap_raw", "gap_out", 0.06, 0, TensorProto.INT8)
    nodes.append(helper.make_node("Flatten", [x_gap], ["flat_out"], axis=1))

    w_hd_fp = (rng.standard_normal((10, 32)) * 0.18).astype(np.float32)
    sc_hd   = np.maximum(np.max(np.abs(w_hd_fp), axis=1) / 127.0, 1e-4).astype(np.float32)
    w_hd_q  = np.clip(np.rint(w_hd_fp / sc_hd[:, None]), -127, 127).astype(np.int8)
    inits.extend([
        numpy_helper.from_array(w_hd_q, "hd_wq"),
        numpy_helper.from_array(sc_hd, "hd_wsc"),
        numpy_helper.from_array(np.zeros((10,), dtype=np.int8), "hd_wzp"),
        numpy_helper.from_array((rng.standard_normal((10,)) * 0.03).astype(np.float32), "hd_b"),
    ])
    nodes.append(helper.make_node("DequantizeLinear", ["hd_wq", "hd_wsc", "hd_wzp"], ["hd_wdq"], axis=0))
    nodes.append(helper.make_node("Gemm", ["flat_out", "hd_wdq", "hd_b"], ["logits_raw"], transB=1, name="head_w8"))
    y_dq = _append_qdq(nodes, inits, "logits_raw", "logits_q", 0.075, 0, TensorProto.INT8)
    nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))

    graph = helper.make_graph(
        nodes,
        f"arch1_vision_cnn_w{wb}",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 16, 16])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 10])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def _build_arch2_llm_decoder_block_onnx(seq_len: int, seed: int = 8202) -> onnx.ModelProto:
    """Arch 2 (`SEQ_TF+LOWBIT = 0x0D` / `FULL = 0x0F`): `RMSNorm` + `MatMulNBits` (`g=32/64`) MHSA + `SwiGLU` (`g=16/128`) FFN."""
    rng = np.random.default_rng(seed + seq_len)
    d_model, n_heads, head_dim, ffn_dim = 64, 4, 16, 128
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []

    x0 = _append_qdq(nodes, inits, "X", "in0", 0.045, 0, TensorProto.INT8)

    inits.extend([
        numpy_helper.from_array(rng.uniform(0.85, 1.15, size=(d_model,)).astype(np.float32), "rms1_g"),
        numpy_helper.from_array(rng.uniform(0.85, 1.15, size=(d_model,)).astype(np.float32), "rms2_g"),
        numpy_helper.from_array(np.array([1, seq_len, n_heads, head_dim], dtype=np.int64), "sh_4d"),
        numpy_helper.from_array(np.array([1, seq_len, d_model], dtype=np.int64), "sh_3d"),
        numpy_helper.from_array(np.array(1.0 / math.sqrt(head_dim), dtype=np.float32), "attn_sc"),
    ])

    # 1. Pre-Attention RMSNorm
    nodes.append(helper.make_node("SimplifiedLayerNormalization", [x0, "rms1_g"], ["rms1_raw"], axis=-1, epsilon=1e-5, name="rms1"))
    x_rms1 = _append_qdq(nodes, inits, "rms1_raw", "rms1_q", 0.045, 0, TensorProto.INT8)

    # 2. MHSA (`MatMulNBits` `UINT4` `group_size=32` on Q/K, `group_size=64` + explicit ZP on V/Out)
    q_proj = _append_matmul_nbits_proj(nodes, inits, rng, "q_w4", x_rms1, d_model, d_model, 32, 0.055, explicit_zp=False)
    k_proj = _append_matmul_nbits_proj(nodes, inits, rng, "k_w4", x_rms1, d_model, d_model, 32, 0.055, explicit_zp=True)
    v_proj = _append_matmul_nbits_proj(nodes, inits, rng, "v_w4", x_rms1, d_model, d_model, 64, 0.055, explicit_zp=True)

    for tag, src_p in [("q", q_proj), ("k", k_proj), ("v", v_proj)]:
        nodes.append(helper.make_node("Reshape", [src_p, "sh_4d"], [f"{tag}_4d"]))
    nodes.append(helper.make_node("Transpose", ["q_4d"], ["q_h"], perm=[0, 2, 1, 3]))
    nodes.append(helper.make_node("Transpose", ["v_4d"], ["v_h"], perm=[0, 2, 1, 3]))
    nodes.append(helper.make_node("Transpose", ["k_4d"], ["k_h"], perm=[0, 2, 1, 3]))
    nodes.append(helper.make_node("Transpose", ["k_h"],  ["k_t"], perm=[0, 1, 3, 2]))

    nodes.append(helper.make_node("MatMul", ["q_h", "k_t"], ["qk_raw"]))
    nodes.append(helper.make_node("Mul", ["qk_raw", "attn_sc"], ["qk_sc"]))
    qk_q = _append_qdq(nodes, inits, "qk_sc", "qk_q", 0.075, 0, TensorProto.INT8)
    nodes.append(helper.make_node("Softmax", [qk_q], ["sm_raw"], axis=-1))
    sm_q = _append_qdq(nodes, inits, "sm_raw", "sm_q", 1.0 / 128.0, -128, TensorProto.INT8)
    nodes.append(helper.make_node("MatMul", [sm_q, "v_h"], ["ctx_raw"]))
    ctx_q = _append_qdq(nodes, inits, "ctx_raw", "ctx_q", 0.055, 0, TensorProto.INT8)
    nodes.append(helper.make_node("Transpose", [ctx_q], ["ctx_tr"], perm=[0, 2, 1, 3]))
    nodes.append(helper.make_node("Reshape", ["ctx_tr", "sh_3d"], ["ctx_3d"]))

    o_proj = _append_matmul_nbits_proj(nodes, inits, rng, "o_w4", "ctx_3d", d_model, d_model, 64, 0.06, explicit_zp=False)
    nodes.append(helper.make_node("Add", [x0, o_proj], ["res1_raw"]))
    x_res1 = _append_qdq(nodes, inits, "res1_raw", "res1_q", 0.065, 0, TensorProto.INT8)

    # 3. Pre-FFN RMSNorm + SwiGLU (`Gate: g=16` -> `SiLU` * `Up: INT4 g=64` -> `Down: g=128`)
    nodes.append(helper.make_node("SimplifiedLayerNormalization", [x_res1, "rms2_g"], ["rms2_raw"], axis=-1, epsilon=1e-5, name="rms2"))
    x_rms2 = _append_qdq(nodes, inits, "rms2_raw", "rms2_q", 0.05, 0, TensorProto.INT8)

    gate_q = _append_matmul_nbits_proj(nodes, inits, rng, "ffn_gate", x_rms2, d_model, ffn_dim, 16, 0.07, explicit_zp=True)
    nodes.append(helper.make_node("Sigmoid", [gate_q], ["gate_sig_raw"]))
    gate_sig = _append_qdq(nodes, inits, "gate_sig_raw", "gate_sig", 1.0 / 128.0, -128, TensorProto.INT8)
    nodes.append(helper.make_node("Mul", [gate_q, gate_sig], ["silu_raw"]))
    silu_q = _append_qdq(nodes, inits, "silu_raw", "silu_q", 0.065, 0, TensorProto.INT8)

    w_up_dq = _add_w_dq_2d(nodes, inits, rng, "ffn_up", d_model, ffn_dim, w_bits=4, is_uint=False, group_size=64, asym_w_zp=True)
    nodes.append(helper.make_node("MatMul", [x_rms2, w_up_dq], ["up_raw"]))
    up_q = _append_qdq(nodes, inits, "up_raw", "up_q", 0.065, 0, TensorProto.INT8)

    nodes.append(helper.make_node("Mul", [silu_q, up_q], ["swiglu_raw"]))
    swiglu_q = _append_qdq(nodes, inits, "swiglu_raw", "swiglu_q", 0.065, 0, TensorProto.INT8)

    down_q = _append_matmul_nbits_proj(nodes, inits, rng, "ffn_down", swiglu_q, ffn_dim, d_model, 128, 0.065, explicit_zp=True)
    nodes.append(helper.make_node("Add", [x_res1, down_q], ["res2_raw"]))
    y_dq = _append_qdq(nodes, inits, "res2_raw", "out_q", 0.07, 0, TensorProto.INT8)
    nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))

    graph = helper.make_graph(
        nodes,
        f"arch2_llm_s{seq_len}",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, seq_len, d_model])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, seq_len, d_model])],
        inits,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )
    model.ir_version = 10
    return model


def _build_arch3_mixed_vit_u8_onnx(seed: int = 8303) -> onnx.ModelProto:
    """Arch 3 (`FULL = 0x0F`): `UINT8` Asym `W8A8` Patch-Conv (`28x28 -> S=50` CLS) + `LayerNorm` + `W4A8` (`block_size=32`) MHSA + `GELU` MLP + `W8A8` Head."""
    rng = np.random.default_rng(seed)
    embed_dim, num_heads, head_dim, mlp_dim, num_cls = 32, 2, 16, 64, 10
    seq_len = 50  # 7x7 + 1 CLS
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    u8 = TensorProto.UINT8

    x0 = _append_qdq(nodes, inits, "X", "in0", 0.025, 128, u8)

    # 1. `W8A8` 4x4 s=4 Patch Embedding (`[1, 3, 28, 28] -> [1, 32, 7, 7]`) -> CLS Concat (`S=50`) + PosEmbed Add
    w_pt = _add_conv_or_deconv_w_dq(nodes, inits, rng, "patch", (embed_dim, 3, 4, 4), w_bits=8)
    inits.extend([
        numpy_helper.from_array((rng.standard_normal((embed_dim,)) * 0.03).astype(np.float32), "patch_b"),
        numpy_helper.from_array(np.array([1, embed_dim, 49], dtype=np.int64), "sh_cs"),
        numpy_helper.from_array(np.clip(np.rint(rng.normal(0.0, 0.25, (1, 1, embed_dim)) / 0.045) + 128, 0, 255).astype(np.uint8), "cls_q"),
        numpy_helper.from_array(np.array(0.045, dtype=np.float32), "cls_sc"),
        numpy_helper.from_array(np.array(128, dtype=np.uint8), "cls_zp"),
        numpy_helper.from_array(np.clip(np.rint(rng.normal(0.0, 0.08, (1, seq_len, embed_dim)) / 0.015) + 128, 0, 255).astype(np.uint8), "pos_q"),
        numpy_helper.from_array(np.array(0.015, dtype=np.float32), "pos_sc"),
        numpy_helper.from_array(np.array(128, dtype=np.uint8), "pos_zp"),
    ])
    nodes.extend([
        helper.make_node("Conv", [x0, w_pt, "patch_b"], ["patch_raw"], kernel_shape=[4, 4], strides=[4, 4], name="patch_conv_w8"),
    ])
    patch_q = _append_qdq(nodes, inits, "patch_raw", "patch_q", 0.045, 128, u8)
    nodes.extend([
        helper.make_node("Reshape", [patch_q, "sh_cs"], ["patch_cs"]),
        helper.make_node("Transpose", ["patch_cs"], ["tok_49"], perm=[0, 2, 1]),
        helper.make_node("DequantizeLinear", ["cls_q", "cls_sc", "cls_zp"], ["cls_dq"]),
        helper.make_node("Concat", ["cls_dq", "tok_49"], ["tok_50_raw"], axis=1),
    ])
    tok_50 = _append_qdq(nodes, inits, "tok_50_raw", "tok_50", 0.045, 128, u8)
    nodes.extend([
        helper.make_node("DequantizeLinear", ["pos_q", "pos_sc", "pos_zp"], ["pos_dq"]),
        helper.make_node("Add", [tok_50, "pos_dq"], ["tok_pos_raw"]),
    ])
    cur = _append_qdq(nodes, inits, "tok_pos_raw", "tok_pos", 0.048, 126, u8)

    # 2. LayerNorm + Mixed INT4/UINT4 `DequantizeLinear(block_size=32)` MHSA (`S=50, D=32, H=2, hd=16`)
    inits.extend([
        numpy_helper.from_array(rng.uniform(0.85, 1.15, (embed_dim,)).astype(np.float32), "ln1_g"),
        numpy_helper.from_array(rng.uniform(-0.03, 0.03, (embed_dim,)).astype(np.float32), "ln1_b"),
        numpy_helper.from_array(rng.uniform(0.85, 1.15, (embed_dim,)).astype(np.float32), "ln2_g"),
        numpy_helper.from_array(rng.uniform(-0.03, 0.03, (embed_dim,)).astype(np.float32), "ln2_b"),
        numpy_helper.from_array(rng.uniform(0.85, 1.15, (embed_dim,)).astype(np.float32), "lnf_g"),
        numpy_helper.from_array(rng.uniform(-0.03, 0.03, (embed_dim,)).astype(np.float32), "lnf_b"),
        numpy_helper.from_array(np.array([1, seq_len, num_heads, head_dim], dtype=np.int64), "v_sh_4d"),
        numpy_helper.from_array(np.array([1, seq_len, embed_dim], dtype=np.int64), "v_sh_3d"),
        numpy_helper.from_array(np.array(1.0 / 4.0, dtype=np.float32), "v_scale"),
    ])
    nodes.append(helper.make_node("LayerNormalization", [cur, "ln1_g", "ln1_b"], ["ln1_raw"], axis=-1, epsilon=1e-5))
    x_ln1 = _append_qdq(nodes, inits, "ln1_raw", "ln1_q", 0.042, 128, u8)

    for tag, is_u4, asym in [("q", False, True), ("k", False, False), ("v", True, True)]:
        wdq = _add_w_dq_2d(nodes, inits, rng, f"mh_{tag}", embed_dim, embed_dim, w_bits=4, is_uint=is_u4, group_size=32, asym_w_zp=asym)
        inits.append(numpy_helper.from_array(rng.uniform(-0.03, 0.03, (embed_dim,)).astype(np.float32), f"mh_{tag}_b"))
        nodes.append(helper.make_node("MatMul", [x_ln1, wdq], [f"mh_{tag}_mm"]))
        nodes.append(helper.make_node("Add", [f"mh_{tag}_mm", f"mh_{tag}_b"], [f"mh_{tag}_lin"]))
        qp = _append_qdq(nodes, inits, f"mh_{tag}_lin", f"mh_{tag}_q", 0.052, 127, u8)
        nodes.append(helper.make_node("Reshape", [qp, "v_sh_4d"], [f"mh_{tag}_4d"]))

    nodes.extend([
        helper.make_node("Transpose", ["mh_q_4d"], ["mh_q_h"], perm=[0, 2, 1, 3]),
        helper.make_node("Transpose", ["mh_v_4d"], ["mh_v_h"], perm=[0, 2, 1, 3]),
        helper.make_node("Transpose", ["mh_k_4d"], ["mh_k_h"], perm=[0, 2, 1, 3]),
        helper.make_node("Transpose", ["mh_k_h"],  ["mh_k_t"], perm=[0, 1, 3, 2]),
        helper.make_node("MatMul", ["mh_q_h", "mh_k_t"], ["mh_qk"]),
        helper.make_node("Mul", ["mh_qk", "v_scale"], ["mh_qk_sc"]),
    ])
    qk_q = _append_qdq(nodes, inits, "mh_qk_sc", "mh_qk_q", 0.075, 128, u8)
    nodes.append(helper.make_node("Softmax", [qk_q], ["mh_sm_raw"], axis=-1))
    sm_q = _append_qdq(nodes, inits, "mh_sm_raw", "mh_sm_q", 1.0 / 256.0, 0, u8)
    nodes.append(helper.make_node("MatMul", [sm_q, "mh_v_h"], ["mh_ctx_raw"]))
    ctx_q = _append_qdq(nodes, inits, "mh_ctx_raw", "mh_ctx_q", 0.052, 128, u8)
    nodes.extend([
        helper.make_node("Transpose", [ctx_q], ["mh_ctx_tr"], perm=[0, 2, 1, 3]),
        helper.make_node("Reshape", ["mh_ctx_tr", "v_sh_3d"], ["mh_ctx_3d"]),
    ])
    wo_dq = _add_w_dq_2d(nodes, inits, rng, "mh_o", embed_dim, embed_dim, w_bits=4, is_uint=True, group_size=32, asym_w_zp=True)
    inits.append(numpy_helper.from_array(rng.uniform(-0.03, 0.03, (embed_dim,)).astype(np.float32), "mh_o_b"))
    nodes.extend([
        helper.make_node("MatMul", ["mh_ctx_3d", wo_dq], ["mh_o_mm"]),
        helper.make_node("Add", ["mh_o_mm", "mh_o_b"], ["mh_o_lin"]),
    ])
    mh_o_q = _append_qdq(nodes, inits, "mh_o_lin", "mh_o_q", 0.055, 128, u8)
    nodes.append(helper.make_node("Add", [cur, mh_o_q], ["res1_raw"]))
    x_res1 = _append_qdq(nodes, inits, "res1_raw", "res1_q", 0.058, 126, u8)

    # 3. LayerNorm + `W4A8` (`block_size=32`) `GELU` MLP (`32 -> 64 -> 32`) + Residual Add
    nodes.append(helper.make_node("LayerNormalization", [x_res1, "ln2_g", "ln2_b"], ["ln2_raw"], axis=-1, epsilon=1e-5))
    x_ln2 = _append_qdq(nodes, inits, "ln2_raw", "ln2_q", 0.044, 128, u8)

    fc1_w = _add_w_dq_2d(nodes, inits, rng, "mlp_fc1", embed_dim, mlp_dim, w_bits=4, is_uint=True, group_size=32, asym_w_zp=True)
    inits.append(numpy_helper.from_array(rng.uniform(-0.04, 0.04, (mlp_dim,)).astype(np.float32), "mlp_fc1_b"))
    nodes.extend([
        helper.make_node("MatMul", [x_ln2, fc1_w], ["fc1_mm"]),
        helper.make_node("Add", ["fc1_mm", "mlp_fc1_b"], ["fc1_lin"]),
    ])
    fc1_pre = _append_qdq(nodes, inits, "fc1_lin", "fc1_pre", 0.068, 128, u8)
    nodes.append(helper.make_node("Gelu", [fc1_pre], ["fc1_gelu_raw"]))
    fc1_act = _append_qdq(nodes, inits, "fc1_gelu_raw", "fc1_act", 0.060, 124, u8)

    fc2_w = _add_w_dq_2d(nodes, inits, rng, "mlp_fc2", mlp_dim, embed_dim, w_bits=4, is_uint=False, group_size=32, asym_w_zp=True)
    inits.append(numpy_helper.from_array(rng.uniform(-0.04, 0.04, (embed_dim,)).astype(np.float32), "mlp_fc2_b"))
    nodes.extend([
        helper.make_node("MatMul", [fc1_act, fc2_w], ["fc2_mm"]),
        helper.make_node("Add", ["fc2_mm", "mlp_fc2_b"], ["fc2_lin"]),
    ])
    fc2_q = _append_qdq(nodes, inits, "fc2_lin", "fc2_q", 0.055, 128, u8)
    nodes.append(helper.make_node("Add", [x_res1, fc2_q], ["res2_raw"]))
    x_res2 = _append_qdq(nodes, inits, "res2_raw", "res2_q", 0.060, 127, u8)

    # 4. Final LayerNorm -> CLS `Slice` (`[0:1]`) -> `W8A8` Classifier Head (`32 -> 10`)
    nodes.append(helper.make_node("LayerNormalization", [x_res2, "lnf_g", "lnf_b"], ["lnf_raw"], axis=-1, epsilon=1e-5))
    x_lnf = _append_qdq(nodes, inits, "lnf_raw", "lnf_q", 0.048, 128, u8)

    w_hd_fp = (rng.standard_normal((num_cls, embed_dim)) * 0.18).astype(np.float32)
    sc_hd   = np.maximum(np.max(np.abs(w_hd_fp), axis=1) / 127.0, 1e-4).astype(np.float32)
    w_hd_q  = np.clip(np.rint(w_hd_fp / sc_hd[:, None]), -127, 127).astype(np.int8)
    inits.extend([
        numpy_helper.from_array(np.array([0], dtype=np.int64), "sl_0"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "sl_1"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "sl_ax"),
        numpy_helper.from_array(np.array([1, embed_dim], dtype=np.int64), "sh_cls"),
        numpy_helper.from_array(w_hd_q, "vhd_wq"),
        numpy_helper.from_array(sc_hd, "vhd_wsc"),
        numpy_helper.from_array(np.zeros((num_cls,), dtype=np.int8), "vhd_wzp"),
        numpy_helper.from_array(rng.uniform(-0.05, 0.05, (num_cls,)).astype(np.float32), "vhd_b"),
    ])
    nodes.extend([
        helper.make_node("Slice", [x_lnf, "sl_0", "sl_1", "sl_ax"], ["cls_3d"]),
        helper.make_node("Reshape", ["cls_3d", "sh_cls"], ["cls_2d"]),
        helper.make_node("DequantizeLinear", ["vhd_wq", "vhd_wsc", "vhd_wzp"], ["vhd_wdq"], axis=0),
        helper.make_node("Gemm", ["cls_2d", "vhd_wdq", "vhd_b"], ["logits_raw"], transB=1, name="vit_head_w8"),
    ])
    y_dq = _append_qdq(nodes, inits, "logits_raw", "logits_q", 0.072, 128, u8)
    nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))

    graph = helper.make_graph(
        nodes,
        "arch3_mixed_vit_u8",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 28, 28])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, num_cls])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def _build_arch4_unet_yolo_neck_onnx(seed: int = 8404) -> onnx.ModelProto:
    """Arch 4 (`CNN+LOWBIT = 0x0B`): Multi-Scale U-Net/YOLO Neck (`W4A8` `ConvTranspose2D` s=2 & s=1 + `SPATIAL_IM2COL` + `ResizeNearest` + `Concat` + `Pad` + `Slice`)."""
    rng = np.random.default_rng(seed)
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []

    x0 = _append_qdq(nodes, inits, "X", "in0", 0.035, -4, TensorProto.INT8)

    # 1. C2f-style `Slice` (`[0:16]` & `[16:32]` on `[1, 32, 12, 12]`) + `W4A8` (`INT4` asym) `3x3` Conv -> `Concat` -> `1x1` `W4A8`
    inits.extend([
        numpy_helper.from_array(np.array([1], dtype=np.int64), "ax1"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "s0"),
        numpy_helper.from_array(np.array([16], dtype=np.int64), "s16"),
        numpy_helper.from_array(np.array([32], dtype=np.int64), "s32"),
    ])
    nodes.append(helper.make_node("Slice", [x0, "s0",  "s16", "ax1"], ["sl_a"], name="c2f_slice_a"))
    nodes.append(helper.make_node("Slice", [x0, "s16", "s32", "ax1"], ["sl_b"], name="c2f_slice_b"))

    w_bt = _add_conv_or_deconv_w_dq(nodes, inits, rng, "bt", (16, 16, 3, 3), w_bits=4, is_uint=False, asym_w_zp=True)
    inits.append(numpy_helper.from_array((rng.standard_normal((16,)) * 0.02).astype(np.float32), "bt_b"))
    nodes.append(helper.make_node("Conv", ["sl_b", w_bt, "bt_b"], ["bt_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], name="c2f_bt_w4"))
    nodes.append(helper.make_node("Relu", ["bt_raw"], ["bt_relu"]))
    bt_q = _append_qdq(nodes, inits, "bt_relu", "bt_q", 0.045, -4, TensorProto.INT8)

    nodes.append(helper.make_node("Concat", ["sl_a", bt_q], ["c2f_cat_raw"], axis=1))
    c2f_cat = _append_qdq(nodes, inits, "c2f_cat_raw", "c2f_cat", 0.045, -4, TensorProto.INT8)

    w_cv2 = _add_conv_or_deconv_w_dq(nodes, inits, rng, "cv2", (32, 32, 1, 1), w_bits=4, is_uint=True, group_size=16, asym_w_zp=True)
    nodes.append(helper.make_node("Conv", [c2f_cat, w_cv2], ["p3_raw"], kernel_shape=[1, 1], name="c2f_cv2_w4"))
    p3 = _append_qdq(nodes, inits, "p3_raw", "p3_q", 0.05, -4, TensorProto.INT8)

    # 2. Stride-2 Downsample `W4A8` (`12x12x32 -> 6x6x32`) + Explicit Spatial `Pad` (`[1,1,1,1] -> 8x8x32`) + Valid `3x3` `W4A8` Conv (`-> 6x6x32`)
    w_dn = _add_conv_or_deconv_w_dq(nodes, inits, rng, "dn", (32, 32, 3, 3), w_bits=4, is_uint=False, group_size=16)
    nodes.append(helper.make_node("Conv", [p3, w_dn], ["dn_raw"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], name="dn_conv_w4"))
    nodes.append(helper.make_node("Relu", ["dn_raw"], ["dn_relu"]))
    dn_q = _append_qdq(nodes, inits, "dn_relu", "dn_q", 0.055, 0, TensorProto.INT8)

    inits.extend([
        numpy_helper.from_array(np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64), "sp_pads"),
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), "pad_zero"),
    ])
    nodes.append(helper.make_node("Pad", [dn_q, "sp_pads", "pad_zero"], ["pad_raw"], mode="constant", name="neck_pad"))
    pad_q = _append_qdq(nodes, inits, "pad_raw", "pad_q", 0.055, 0, TensorProto.INT8)

    w_bn = _add_conv_or_deconv_w_dq(nodes, inits, rng, "bn", (32, 32, 3, 3), w_bits=4, is_uint=True, group_size=32)
    nodes.append(helper.make_node("Conv", [pad_q, w_bn], ["bn_raw"], kernel_shape=[3, 3], pads=[0, 0, 0, 0], name="bn_valid_w4"))
    bn_q = _append_qdq(nodes, inits, "bn_raw", "bn_q", 0.055, 0, TensorProto.INT8)

    # 3A. Upsample Branch A: `W4A8` (`INT4`, `block_size=16`) `2x2 s=2 ConvTranspose` (`6x6x32 -> 12x12x16`) + `W4A8` (`UINT4` asym) `3x3 s=1 ConvTranspose`
    w_up_dc = _add_conv_or_deconv_w_dq(
        nodes, inits, rng, "up_dc", (32, 16, 2, 2),
        w_bits=4, is_uint=False, group_size=16, asym_w_zp=True, is_deconv_iohw=True,
    )
    inits.append(numpy_helper.from_array((rng.standard_normal((16,)) * 0.02).astype(np.float32), "up_dc_b"))
    nodes.append(helper.make_node(
        "ConvTranspose", [bn_q, w_up_dc, "up_dc_b"], ["up_dc_raw"],
        kernel_shape=[2, 2], strides=[2, 2], name="deconv_s2_w4",
    ))
    nodes.append(helper.make_node("Relu", ["up_dc_raw"], ["up_dc_relu"]))
    up_a0 = _append_qdq(nodes, inits, "up_dc_relu", "up_a0", 0.055, -4, TensorProto.INT8)

    w_s1_dc = _add_conv_or_deconv_w_dq(
        nodes, inits, rng, "s1_dc", (16, 16, 3, 3),
        w_bits=4, is_uint=True, group_size=0, asym_w_zp=True, is_deconv_iohw=True,
    )
    nodes.append(helper.make_node(
        "ConvTranspose", [up_a0, w_s1_dc], ["up_a1_raw"],
        kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], name="deconv_s1_w4",
    ))
    up_a = _append_qdq(nodes, inits, "up_a1_raw", "up_a", 0.055, -4, TensorProto.INT8)

    # 3B. Upsample Branch B: `W4A8` `1x1` Conv (`6x6x32 -> 6x6x16`) -> `ResizeNearest 2x2` (`-> 12x12x16`)
    w_lat = _add_conv_or_deconv_w_dq(nodes, inits, rng, "lat", (16, 32, 1, 1), w_bits=4, is_uint=True, group_size=16)
    nodes.append(helper.make_node("Conv", [bn_q, w_lat], ["lat_raw"], kernel_shape=[1, 1], name="lat_w4"))
    lat_q = _append_qdq(nodes, inits, "lat_raw", "lat_q", 0.055, -4, TensorProto.INT8)

    inits.extend([
        numpy_helper.from_array(np.array([], dtype=np.float32), "roi_empty"),
        numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), "rsz_2x"),
    ])
    nodes.append(helper.make_node("Resize", [lat_q, "roi_empty", "rsz_2x"], ["up_b_raw"], mode="nearest", name="neck_resize2x"))
    up_b = _append_qdq(nodes, inits, "up_b_raw", "up_b", 0.055, -4, TensorProto.INT8)

    # 4. 3-Way Multi-Scale `Concat` (`up_a`, `up_b`, `sl_a` -> `12x12x48`) -> `W4A8` `3x3` Fusion (`48 -> 16`) -> `W8A8` `1x1` Head
    nodes.append(helper.make_node("Concat", [up_a, up_b, "sl_a"], ["neck_cat_raw"], axis=1, name="neck_concat3"))
    neck_cat = _append_qdq(nodes, inits, "neck_cat_raw", "neck_cat", 0.055, -4, TensorProto.INT8)

    w_fuse = _add_conv_or_deconv_w_dq(nodes, inits, rng, "fuse", (16, 48, 3, 3), w_bits=4, is_uint=True, group_size=16)
    inits.append(numpy_helper.from_array((rng.standard_normal((16,)) * 0.02).astype(np.float32), "fuse_b"))
    nodes.append(helper.make_node("Conv", [neck_cat, w_fuse, "fuse_b"], ["fuse_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], name="fuse_w4"))
    fuse_pre = _append_qdq(nodes, inits, "fuse_raw", "fuse_pre", 0.065, 0, TensorProto.INT8)
    nodes.append(helper.make_node("HardSwish", [fuse_pre], ["fuse_hs"]))
    fuse_q = _append_qdq(nodes, inits, "fuse_hs", "fuse_q", 0.055, 0, TensorProto.INT8)

    w_out = _add_conv_or_deconv_w_dq(nodes, inits, rng, "head", (16, 16, 1, 1), w_bits=8)
    inits.append(numpy_helper.from_array((rng.standard_normal((16,)) * 0.02).astype(np.float32), "head_b"))
    nodes.append(helper.make_node("Conv", [fuse_q, w_out, "head_b"], ["out_raw"], kernel_shape=[1, 1], name="head_1x1_w8"))
    y_dq = _append_qdq(nodes, inits, "out_raw", "out_q", 0.065, 0, TensorProto.INT8)
    nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))

    graph = helper.make_graph(
        nodes,
        "arch4_unet_yolo_neck_w4",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 32, 12, 12])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 16, 12, 12])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


# Phase 4 Deep Multi-Scale Verification Suite ------------------------------------------------------

class TestPhase4Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work_root = Path("/tmp/opencode/litexnn/phase4_verify")
        cls.work_root.mkdir(parents=True, exist_ok=True)
        cls._tmpdir  = tempfile.TemporaryDirectory(dir=cls.work_root, prefix="verify_p4_")
        cls.work_dir = Path(cls._tmpdir.name)

        cls.so_path = cls.work_dir / "liblitexnn_p4_verify.so"
        subprocess.run(
            [
                "/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                "-shared", "-fPIC", f"-I{get_include_dir()}",
                *get_host_sources(), "-o", str(cls.so_path),
            ],
            check=True,
        )
        cls.lib = ctypes.CDLL(str(cls.so_path))
        cls.lib.litexnn_init.argtypes = [
            ctypes.POINTER(CContext), ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ]
        cls.lib.litexnn_init.restype = ctypes.c_int
        cls.lib.litexnn_run.argtypes = [ctypes.POINTER(CContext), ctypes.c_void_p, ctypes.c_void_p]
        cls.lib.litexnn_run.restype  = ctypes.c_int
        cls.lib.litexnn_set_max_k_chunk.argtypes = [ctypes.POINTER(CContext), ctypes.c_uint32]
        cls.lib.litexnn_set_max_k_chunk.restype  = None
        cls.lib.litexnn_get_last_stats.argtypes  = [ctypes.POINTER(CContext), ctypes.POINTER(CRunStats)]
        cls.lib.litexnn_get_last_stats.restype   = None
        cls.lib.litexnn_set_layer_prof_buffer.argtypes = [
            ctypes.POINTER(CContext), ctypes.POINTER(CLayerProf), ctypes.c_uint32,
        ]
        cls.lib.litexnn_set_layer_prof_buffer.restype      = None
        cls.lib.litexnn_hal_sw_set_caps.argtypes           = [ctypes.POINTER(CHwCaps)]
        cls.lib.litexnn_hal_sw_set_caps.restype            = None
        cls.lib.litexnn_hal_sw_reset_default_caps.argtypes = []
        cls.lib.litexnn_hal_sw_reset_default_caps.restype  = None
        cls.lib.litexnn_hal_run_tile.argtypes = [
            ctypes.c_uint8, ctypes.POINTER(CTileDesc),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ]
        cls.lib.litexnn_hal_run_tile.restype = ctypes.c_int

        cls.xsim_lib = _build_xsim_litex_runtime_so(cls.work_dir)
        cls._xsim_full: _XSimPhase4VerifyRunner | None    = None
        cls._xsim_cnn_lb: _XSimPhase4VerifyRunner | None  = None
        cls._xsim_base_lb: _XSimPhase4VerifyRunner | None = None

    @classmethod
    def _get_xsim_full_runner(cls) -> _XSimPhase4VerifyRunner:
        if cls._xsim_full is None:
            gate_cfgs = [
                (tag, HardwareConfig(tile_m=4, tile_n=4, tile_k=4, simd_k=2, lanes_n=4, dma_bus_width=32, features=feat))
                for tag, feat in [
                    ("m0_base", "CORE_BASE"),
                    ("m1_pw",   "POINTWISE"),
                    ("m2_sp",   "SPATIAL2D"),
                    ("m3_cnn",  "CNN"),
                    ("m4_tf",   "TRANSFORMER"),
                    ("m5_seq",  "SEQ_TF"),
                    ("m6_sptf", "SPATIAL2D+TRANSFORMER"),
                    ("m7_vit",  "VIT"),
                ]
            ]
            cls._xsim_full = _XSimPhase4VerifyRunner(
                cls.work_dir,
                "p4_full",
                HardwareConfig(features="FULL"),
                gate_cfgs=gate_cfgs,
            )
        return cls._xsim_full

    @classmethod
    def _get_xsim_cnn_lb_runner(cls) -> _XSimPhase4VerifyRunner:
        if cls._xsim_cnn_lb is None:
            cls._xsim_cnn_lb = _XSimPhase4VerifyRunner(
                cls.work_dir,
                "p4_cnn_lb",
                HardwareConfig(features="CNN+LOWBIT"),
                self_bad_flags=[
                    pack_flags_word(op_mode=int(HWOpMode.BMM_DYN)),
                    pack_flags_word(op_mode=int(HWOpMode.TRANSPOSE_2D)),
                    pack_flags_word(op_mode=int(HWOpMode.LAYERNORM)),
                    pack_flags_word(op_mode=int(HWOpMode.RMSNORM)),
                    pack_flags_word(op_mode=int(HWOpMode.ROW_SOFTMAX)),
                ],
            )
        return cls._xsim_cnn_lb

    @classmethod
    def _get_xsim_base_lb_runner(cls) -> _XSimPhase4VerifyRunner:
        if cls._xsim_base_lb is None:
            cls._xsim_base_lb = _XSimPhase4VerifyRunner(
                cls.work_dir,
                "p4_base_lb",
                HardwareConfig(features="CORE_BASE+LOWBIT"),
                self_bad_flags=[
                    pack_flags_word(op_mode=int(HWOpMode.DMA_2D_OP)),
                    pack_flags_word(op_mode=int(HWOpMode.ELEMWISE_ADD)),
                    pack_flags_word(op_mode=int(HWOpMode.DW_CONV)),
                    pack_flags_word(op_mode=int(HWOpMode.GEMM), spatial_im2col=1),
                    pack_flags_word(op_mode=int(HWOpMode.GEMM), w_dtype=int(DType.INT4), in_dtype=int(DType.UINT8)),
                    pack_flags_word(op_mode=int(HWOpMode.GEMM), w_dtype=int(DType.INT4), fused_lut=1),
                    pack_flags_word(op_mode=int(HWOpMode.BMM_DYN)),
                    pack_flags_word(op_mode=int(HWOpMode.LAYERNORM)),
                ],
            )
        return cls._xsim_base_lb

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def setUp(self):
        self.lib.litexnn_hal_sw_reset_default_caps()

    def _set_sw_caps(self, cfg: HardwareConfig) -> None:
        caps = CHwCaps(
            abi_version  = cfg.abi_version,
            simd_k       = cfg.simd_k,
            lanes_n      = cfg.lanes_n,
            dma_bytes    = cfg.dma_bus_width // 8,
            tile_m       = cfg.tile_m,
            tile_n       = cfg.tile_n,
            tile_k       = cfg.tile_k,
            num_engines  = cfg.num_engines,
            dtype_mask   = cfg.dtype_mask,
            feature_mask = cfg.feature_mask,
        )
        self.lib.litexnn_hal_sw_set_caps(ctypes.byref(caps))

    def _run_c_pkg(
        self,
        cfg: HardwareConfig,
        pkg_bytes: bytes,
        q_in: np.ndarray,
        out_bytes: int,
        out_dtype: np.dtype,
        max_k_chunk: int = 0,
    ) -> tuple[np.ndarray, CRunStats]:
        hdr     = PackageHeader.unpack(pkg_bytes)
        pkg_buf = AlignedBuffer(len(pkg_bytes), pkg_bytes)
        arn_buf = AlignedBuffer(max(64, hdr.arena_bytes))
        in_buf  = AlignedBuffer(max(64, q_in.nbytes), np.ascontiguousarray(q_in).tobytes())
        out_buf = AlignedBuffer(max(64, out_bytes))

        self._set_sw_caps(cfg)
        ctx = CContext()
        rc  = self.lib.litexnn_init(ctypes.byref(ctx), pkg_buf.addr, len(pkg_bytes), arn_buf.addr, arn_buf.size)
        self.assertEqual(rc, LITEXNN_OK, f"litexnn_init failed rc={rc} on {cfg.features_expr}")
        if max_k_chunk > 0:
            self.lib.litexnn_set_max_k_chunk(ctypes.byref(ctx), int(max_k_chunk))
        self.assertEqual(self.lib.litexnn_run(ctypes.byref(ctx), in_buf.addr, out_buf.addr), LITEXNN_OK)

        stats = CRunStats()
        self.lib.litexnn_get_last_stats(ctypes.byref(ctx), ctypes.byref(stats))
        out_arr = np.frombuffer(out_buf.read_bytes(out_bytes, 0), dtype=out_dtype).copy()
        return out_arr, stats

    # ----------------------------------------------------------------------------------------------
    # Test 1 — Vivado `xsim` W4A8 Matrix/Conv Sweep, Exact 2x Throughput & Interleaved All-Features
    # ----------------------------------------------------------------------------------------------
    def test_01_xsim_w4a8_sweep_throughput_and_interleaved_all_features(self):
        """5-way 0-ULP Vivado `xsim` sweep, exact `32.0` cyc/K-tile + `M=1` GEMV speedup, and all-features stress."""
        full_runner    = self._get_xsim_full_runner()
        cnn_lb_runner  = self._get_xsim_cnn_lb_runner()
        base_lb_runner = self._get_xsim_base_lb_runner()
        self.assertTrue(full_runner.available, "Vivado xsim must be available in test environment.")

        rng      = np.random.default_rng(20260801)
        cfg_full = full_runner.cfg
        cfg_cnn  = HardwareConfig(features="CNN")
        total_xsim_jobs = 0

        # ------------------------------------------------------------------------------------------
        # Part 1A: Comprehensive `W4A8` Matrix Sweep
        #   M in (1, 3, 15, 16, 17, 33, 64), N in (7, 16, 29, 48, 64), K in (15, 16, 33, 64, 100, 128, 144, 256),
        #   INT4 & UINT4 (sym & asym), INT8 & UINT8 activations, per_channel & GROUP_QUANT (16, 32, 64, 128),
        #   plus `max_k_chunk = 32` & `64` (specifically testing `max_k_chunk = 32` on `group_size = 64` & `128`!).
        # ------------------------------------------------------------------------------------------
        gemm_sweep = [
            # (M,  K,   N,  is_u4, act_u8, grp_sz, asym_w, act_op,      k_chunk)
            ( 1,  15,   7, False, False,   0, False, None,          0),
            ( 1,  16,  16, False, True,   16, True,  None,          0),
            ( 1, 256,  64, True,  False, 128, True,  None,         32),  # M=1 GEMV + max_k_chunk=32 < gsz=128!
            ( 3,  33,  29, True,  False,   0, False, None,         16),  # UINT4 sym (w_zp=8) + non-16 K=33
            ( 3, 100,  16, False, True,   32, True,  "Gelu",       32),  # Partial trailing group K=100, gsz=32!
            (15,  64,  48, True,  True,    0, True,  "HardSwish",  32),  # UINT4 asym + UINT8 act + FUSED_LUT
            (15, 144,   7, False, False,  64, False, None,         32),  # Partial trailing group K=144, gsz=64 + k_chunk=32 < gsz=64!
            (16,  16,  64, False, False,   0, True,  None,          0),  # Exact single M-tile, INT4 asym
            (16, 128,  29, True,  True,   64, True,  None,         64),  # gsz=64, k_chunk=64
            (17,  33,  16, True,  False,  16, False, "Relu",       16),  # Partial group K=33, gsz=16
            (17, 100,  48, False, True,   64, True,  None,         32),  # Partial group K=100, gsz=64 + k_chunk=32!
            (33, 128,   7, False, False, 128, False, None,         64),  # gsz=128, k_chunk=64 < gsz=128!
            (33, 144,  29, True,  True,  128, True,  "Gelu",       32),  # Partial group K=144, gsz=128 + k_chunk=32 < gsz=128!
            (64,  15,  48, True,  False,   0, True,  None,          0),  # Multi-tile M=64, K=15
            (64,  64,  16, False, True,   16, True,  None,         32),  # Multi-tile M=64, gsz=16, k_chunk=32
            (64, 256,  64, True,  False,  32, False, None,         64),  # Multi-tile M=64, K=256, gsz=32, k_chunk=64
        ]
        self.assertEqual({c[0] for c in gemm_sweep}, {1, 3, 15, 16, 17, 33, 64})
        self.assertEqual({c[1] for c in gemm_sweep}, {15, 16, 33, 64, 100, 128, 144, 256})
        self.assertEqual({c[2] for c in gemm_sweep}, {7, 16, 29, 48, 64})
        self.assertEqual({c[5] for c in gemm_sweep if c[5] > 0}, set(LOWBIT_GROUP_SIZES))

        for idx_s, (m_r, k_c, n_c, is_u4, act_u8, gsz, asym_w, act_op, k_chk) in enumerate(gemm_sweep):
            lbl   = f"w4_gemm[{idx_s}:M{m_r}_K{k_c}_N{n_c}_u4{int(is_u4)}_au8{int(act_u8)}_g{gsz}_az{int(asym_w)}_{act_op}_kc{k_chk}]"
            model = _build_flexible_w4_gemm_onnx(
                m_r, k_c, n_c, rng, w_bits=4, is_uint_w=is_u4, act_uint8=act_u8,
                group_size=gsz, asym_w_zp=asym_w, act_op=act_op,
            )
            comp_hw = compile_onnx_to_package(model, hw_config=cfg_full)
            comp_fb = compile_onnx_to_package(model, hw_config=cfg_cnn)
            gir     = comp_hw.graph_ir
            out_dt  = np.uint8 if gir.output_dtype == DType.UINT8 else np.int8

            x_fp = rng.uniform(-1.5, 1.5, size=(1, m_r, k_c)).astype(np.float32)
            q_in = quantize_input_sequence(x_fp, gir.input_scale, gir.input_zp, gir.input_dtype)

            _, ir_env = evaluate_graph_ir(gir, x_fp, return_intermediates=True)
            y_ir      = ir_env[gir.output_name].reshape(-1)
            emu_hw    = GoldenTileEmulator(comp_hw.pkg_bytes, hw_config=cfg_full, max_k_chunk=k_chk)
            y_emu_hw  = emu_hw.run(q_in).reshape(-1)
            y_emu_fb  = GoldenTileEmulator(comp_fb.pkg_bytes, hw_config=cfg_cnn).run(q_in).reshape(-1)
            y_c_hw, st_hw = self._run_c_pkg(cfg_full, comp_hw.pkg_bytes, q_in, comp_hw.header.output_bytes, out_dt, max_k_chunk=k_chk)
            y_c_fb, st_fb = self._run_c_pkg(cfg_cnn,  comp_fb.pkg_bytes, q_in, comp_fb.header.output_bytes, out_dt)

            self.assertGreater(st_hw.hw_layers, 0, lbl)
            self.assertEqual(st_fb.hw_layers, 0, lbl)
            if gsz in (64, 128) and k_chk == 32 and k_c > gsz and comp_hw.header.num_layers == 1:
                m_tiles = align_up(m_r, 16) // 16
                n_tiles = align_up(n_c, 16) // 16
                exp_chunks = (align_up(k_c, 16) + gsz - 1) // gsz
                self.assertEqual(st_hw.tile_dispatches, m_tiles * n_tiles * exp_chunks, lbl)

            y_xs, n_tiles, _, _ = _run_pkg_on_vivado_xsim(
                self.xsim_lib, full_runner, comp_hw.pkg_bytes, q_in,
                comp_hw.header.output_bytes, out_dt, seed=0x4B170000 ^ idx_s, max_k_chunk=k_chk,
            )
            total_xsim_jobs += n_tiles

            np.testing.assert_array_equal(y_emu_hw, y_ir, f"{lbl}: Emu(HW,kc={k_chk}) != IR")
            np.testing.assert_array_equal(y_emu_fb, y_ir, f"{lbl}: Emu(FB) != IR")
            np.testing.assert_array_equal(y_c_hw,   y_ir, f"{lbl}: C(HW,kc={k_chk}) != IR")
            np.testing.assert_array_equal(y_c_fb,   y_ir, f"{lbl}: C(FB) != IR")
            np.testing.assert_array_equal(y_xs,     y_ir, f"{lbl}: Vivado xsim(kc={k_chk}) != IR")

        self.assertGreater(total_xsim_jobs, 80)

        # Also test entry `in_c = 3` RGB 3x3 `W4A8` Conv with asymmetric negative `INT4` `w_zp < 0` (`PAD` + `SPATIAL_IM2COL`)!
        c_nodes, c_inits = [], []
        cx_dq = _append_qdq(c_nodes, c_inits, "X", "cx_in", 0.035, -3, TensorProto.INT8)
        cw_dq = _add_conv_or_deconv_w_dq(c_nodes, c_inits, rng, "rgb_c", (20, 3, 3, 3), w_bits=4, is_uint=False, asym_w_zp=True)
        c_nodes.append(helper.make_node("Conv", [cx_dq, cw_dq], ["c_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        cy_dq = _append_qdq(c_nodes, c_inits, "c_raw", "cy_out", 0.065, 2, TensorProto.INT8)
        c_nodes.append(helper.make_node("Identity", [cy_dq], ["Y"]))
        m_rgb = helper.make_model(
            helper.make_graph(
                c_nodes, "rgb_i4_asym",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 7, 7])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 20, 7, 7])],
                c_inits,
            ),
            opset_imports=[helper.make_opsetid("", 21)],
            ir_version=10,
        )
        comp_rgb_hw = compile_onnx_to_package(m_rgb, hw_config=cfg_full)
        comp_rgb_fb = compile_onnx_to_package(m_rgb, hw_config=cfg_cnn)
        self.assertTrue(any(d.flags & int(LayerFlags.SPATIAL_IM2COL) for d in comp_rgb_hw.lowered.layer_descs))
        x_rgb = rng.uniform(-1.2, 1.2, size=(1, 3, 7, 7)).astype(np.float32)
        q_rgb = quantize_input_nchw_to_nhwc(x_rgb, comp_rgb_hw.graph_ir.input_scale, comp_rgb_hw.graph_ir.input_zp, DType.INT8)
        _, rgb_env = evaluate_graph_ir(comp_rgb_hw.graph_ir, x_rgb, return_intermediates=True)
        y_rgb_ir = rgb_env[comp_rgb_hw.graph_ir.output_name].reshape(-1)
        np.testing.assert_array_equal(GoldenTileEmulator(comp_rgb_hw.pkg_bytes, hw_config=cfg_full).run(q_rgb).reshape(-1), y_rgb_ir)
        np.testing.assert_array_equal(self._run_c_pkg(cfg_full, comp_rgb_hw.pkg_bytes, q_rgb, comp_rgb_hw.header.output_bytes, np.int8)[0], y_rgb_ir)
        np.testing.assert_array_equal(self._run_c_pkg(cfg_cnn,  comp_rgb_fb.pkg_bytes, q_rgb, comp_rgb_fb.header.output_bytes, np.int8)[0], y_rgb_ir)
        y_rgb_xs, _, _, _ = _run_pkg_on_vivado_xsim(self.xsim_lib, full_runner, comp_rgb_hw.pkg_bytes, q_rgb, comp_rgb_hw.header.output_bytes, np.int8)
        np.testing.assert_array_equal(y_rgb_xs, y_rgb_ir)

        # ------------------------------------------------------------------------------------------
        # Part 1B: Vivado `xsim` Exact `32.0` Cycles/K-Tile (`128 MAC/cycle` = `2.0x` W8A8) & `M=1` GEMV Proof
        # ------------------------------------------------------------------------------------------
        mem_tp  = bytearray(0x20000)
        act_tp  = rng.integers(-90, 90, size=(16, 192), dtype=np.int8)
        w8_tp, _, _ = pack_weights_nhwc_to_tiles(rng.integers(-40, 40, size=(16, 192), dtype=np.int8), 16, 16, 8)
        w4_tp, _, _ = pack_weights_w4_to_tiles(rng.integers(-8, 8, size=(16, 192), dtype=np.int8), cfg_full, is_uint4=False)
        mq, rq  = quantize_multiplier(0.012)
        epi_tp  = b"".join(ChannelEpilogue(0, int(mq), int(rq), 0).pack() for _ in range(16))
        mem_tp[0x0400:0x0400 + act_tp.nbytes] = act_tp.tobytes()
        mem_tp[0x2000:0x2000 + w8_tp.nbytes]  = w8_tp.tobytes()
        mem_tp[0x4000:0x4000 + len(w4_tp)]    = w4_tp
        mem_tp[0x6000:0x6000 + len(epi_tp)]   = epi_tp
        qw_0 = pack_quant_word(0, -128, 127)
        fl_w8 = pack_flags_word(per_channel=1, op_mode=HWOpMode.GEMM, w_dtype=int(DType.INT8))
        fl_w4 = pack_flags_word(per_channel=1, op_mode=HWOpMode.GEMM, w_dtype=int(DType.INT4))
        tp_jobs = [
            (fl_w8, 0x0400, 0x2000, 0x6000, 0x8000, 192, 16,  64, qw_0, 0, 0, 0, 0, 0, 0),
            (fl_w8, 0x0400, 0x2000, 0x6000, 0x8200, 192, 16, 192, qw_0, 0, 0, 0, 0, 0, 0),
            (fl_w4, 0x0400, 0x4000, 0x6000, 0x8400, 192, 16,  64, qw_0, 0, 0, 0, 0, 0, 0),
            (fl_w4, 0x0400, 0x4000, 0x6000, 0x8600, 192, 16, 192, qw_0, 0, 0, 0, 0, 0, 0),
        ]
        full_runner.run_jobs(mem_tp, tp_jobs, ideal_dram=True, log_per_job=True, run_gates=True)
        cy_w8_k64, cy_w8_k192, cy_w4_k64, cy_w4_k192 = full_runner.last_job_cycles
        w8_steady_per_ktile = (cy_w8_k192 - cy_w8_k64) / 8.0
        w4_steady_per_ktile = (cy_w4_k192 - cy_w4_k64) / 8.0
        self.assertEqual(w8_steady_per_ktile, 64.0, f"Expected exact 64.0 cyc/K-tile for W8A8, got {w8_steady_per_ktile}")
        self.assertEqual(w4_steady_per_ktile, 32.0, f"Expected exact 32.0 cyc/K-tile for W4A8, got {w4_steady_per_ktile}")
        self.assertEqual(w8_steady_per_ktile / w4_steady_per_ktile, 2.0)

        # `M = 1` GEMV (`[1, 256] @ [256, 64]`) memory-bandwidth speedup proof in Vivado `xsim`:
        w_gemv_kn = (rng.standard_normal((256, 64)) * 0.14).astype(np.float32)
        m_gemv_w8 = _build_flexible_w4_gemm_onnx(1, 256, 64, rng, w_bits=8, w_kn_fp_override=w_gemv_kn)
        m_gemv_w4 = _build_flexible_w4_gemm_onnx(1, 256, 64, rng, w_bits=4, is_uint_w=False, group_size=0, w_kn_fp_override=w_gemv_kn)
        pkg_gv_w8 = compile_onnx_to_package(m_gemv_w8, hw_config=cfg_full)
        pkg_gv_w4 = compile_onnx_to_package(m_gemv_w4, hw_config=cfg_full)
        self.assertEqual(pkg_gv_w8.header.weights_bytes, 256 * 64)
        self.assertEqual(pkg_gv_w4.header.weights_bytes, (256 * 64) // 2)
        x_gv = rng.uniform(-1.2, 1.2, size=(1, 1, 256)).astype(np.float32)
        q_gv = quantize_input_sequence(x_gv, pkg_gv_w4.graph_ir.input_scale, pkg_gv_w4.graph_ir.input_zp, DType.INT8)
        y_gv8_id, _, cy_gv8_id, _ = _run_pkg_on_vivado_xsim(
            self.xsim_lib, full_runner, pkg_gv_w8.pkg_bytes, q_gv, pkg_gv_w8.header.output_bytes, np.int8, ideal_dram=True
        )
        rb_gv8 = full_runner.last_batch_rd_beats
        y_gv4_id, _, cy_gv4_id, _ = _run_pkg_on_vivado_xsim(
            self.xsim_lib, full_runner, pkg_gv_w4.pkg_bytes, q_gv, pkg_gv_w4.header.output_bytes, np.int8, ideal_dram=True
        )
        rb_gv4 = full_runner.last_batch_rd_beats
        y_gv8_bw, _, cy_gv8_bw, _ = _run_pkg_on_vivado_xsim(
            self.xsim_lib, full_runner, pkg_gv_w8.pkg_bytes, q_gv, pkg_gv_w8.header.output_bytes, np.int8, bw_limit_dram=True
        )
        y_gv4_bw, _, cy_gv4_bw, _ = _run_pkg_on_vivado_xsim(
            self.xsim_lib, full_runner, pkg_gv_w4.pkg_bytes, q_gv, pkg_gv_w4.header.output_bytes, np.int8, bw_limit_dram=True
        )
        np.testing.assert_array_equal(y_gv8_id, GoldenTileEmulator(pkg_gv_w8.pkg_bytes, hw_config=cfg_full).run(q_gv).reshape(-1))
        np.testing.assert_array_equal(y_gv4_id, GoldenTileEmulator(pkg_gv_w4.pkg_bytes, hw_config=cfg_full).run(q_gv).reshape(-1))
        np.testing.assert_array_equal(y_gv8_bw, y_gv8_id)
        np.testing.assert_array_equal(y_gv4_bw, y_gv4_id)
        # Exact DMA read beats (`64` K-tiles: `48 + 64*(1+16) = 1136` vs `48 + 64*(1+8) = 624`, ratio `1.821x`!)
        # and bandwidth-bound DDR wall-clock speedup (`~1.80x`)!
        self.assertEqual(rb_gv8, 1136)
        self.assertEqual(rb_gv4, 624)
        self.assertGreaterEqual(cy_gv8_id - cy_gv4_id, 512)
        self.assertGreaterEqual(rb_gv8 / rb_gv4, 1.80)
        gemv_bw_speedup = cy_gv8_bw / max(1, cy_gv4_bw)
        self.assertGreaterEqual(
            gemv_bw_speedup, 1.75,
            f"Expected ~1.8x-2.0x M=1 GEMV bandwidth-bound speedup in xsim, got {gemv_bw_speedup:.3f}x ({cy_gv8_bw} vs {cy_gv4_bw})",
        )

        # ------------------------------------------------------------------------------------------
        # Part 1C: Interleaved All-Features Stress WITHOUT `soft_reset` (`FULL=0x0F`, `CNN+LOWBIT=0x0B`, `CORE_BASE+LOWBIT=0x08`)
        #   Full 11-op chain on `0x0F`:
        #     `W8A8 GEMM -> W4A8 GROUP_QUANT GEMM -> SPATIAL2D W4A8 3x3 CONV -> DW_CONV -> MAXPOOL ->
        #      BMM_DYN -> ROW_SOFTMAX -> LAYERNORM -> RMSNORM -> DMA_2D_OP -> TRANSPOSE_2D` (x2 rounds!)
        # ------------------------------------------------------------------------------------------
        mem_i = bytearray(b"\x3C" * 0x18000)
        x0    = rng.integers(-80, 80, size=(16, 32), dtype=np.int8)
        w8_g, _, _ = pack_weights_nhwc_to_tiles(rng.integers(-35, 35, size=(16, 16), dtype=np.int8), 16, 16, 8)
        gm_g  = rng.integers(80, 500, size=(16, 2), dtype=np.uint16)
        gz_g  = rng.integers(-4, 4, size=(16, 2), dtype=np.int8)
        w4_gq, _, _ = pack_weights_w4_to_tiles(
            rng.integers(0, 16, size=(16, 32), dtype=np.uint8), cfg_full, is_uint4=True,
            group_size=16, g_mult_ng=gm_g, g_wzp_ng=gz_g,
        )
        w4_i4_asym, _, _ = pack_weights_w4_to_tiles(
            rng.integers(-8, 8, size=(16, 16), dtype=np.int8), cfg_full, is_uint4=False,
        )
        w4_sp, _, kpad_sp = pack_spatial_im2col_weights_w4_to_tiles(
            rng.integers(-8, 8, size=(16, 9 * 16), dtype=np.int8), 3, 3, 16, cfg_full,
            is_uint4=False, group_size=16,
            g_mult_ng=rng.integers(60, 400, size=(16, 9), dtype=np.uint16),
            g_wzp_ng=rng.integers(-3, 4, size=(16, 9), dtype=np.int8),
        )
        w_dw_p, _ = pack_depthwise_weights_to_tiles(rng.integers(-35, 35, size=(16, 9), dtype=np.int8), 3, 3, 16)
        dyn_b = rng.integers(-75, 75, size=(16, 16), dtype=np.int8)

        m_q, r_q   = quantize_multiplier(0.012)
        m_gq, r_gq = quantize_multiplier(0.00012)
        sm_m, sm_r = quantize_multiplier(0.06 * 32.0)
        sm_inv     = int(round(256.0 * 65536.0))
        eps_q, g_q, b_q = compute_norm_epilogue_params(
            0.04, 0.04, 1e-5, rng.uniform(0.7, 1.4, 16), rng.uniform(-0.2, 0.2, 16), num_channels=16
        )
        epi_gm_b  = b"".join(ChannelEpilogue(c * 5, int(m_q),  int(r_q),  -2).pack() for c in range(16))
        epi_gq_b  = b"".join(ChannelEpilogue(c * 3, int(m_gq), int(r_gq),  0).pack() for c in range(16))
        epi_bmm_b = ChannelEpilogue(0, int(m_q), int(r_q), 0).pack().ljust(64, b"\x00")
        epi_sm_b  = ChannelEpilogue(sm_inv, int(sm_m), int(sm_r), 0).pack().ljust(64, b"\x00")
        epi_ln_b  = pack_norm_epilogue_records(eps_q, g_q, b_q,  per_channel=True, align=64)
        epi_rm_b  = pack_norm_epilogue_records(eps_q, g_q, None, per_channel=True, align=64)

        mem_i[0x0400:0x0400 + x0.nbytes]       = x0.tobytes()
        mem_i[0x0800:0x0800 + w8_g.nbytes]     = w8_g.tobytes()
        mem_i[0x0C00:0x0C00 + len(w4_gq)]      = w4_gq
        mem_i[0x1200:0x1200 + len(w4_i4_asym)] = w4_i4_asym
        mem_i[0x1600:0x1600 + len(w4_sp)]      = w4_sp
        mem_i[0x2400:0x2400 + w_dw_p.nbytes]   = w_dw_p.tobytes()
        mem_i[0x2800:0x2800 + dyn_b.nbytes]    = dyn_b.tobytes()
        mem_i[0x2C00:0x2C00 + len(epi_gm_b)]   = epi_gm_b
        mem_i[0x2E00:0x2E00 + len(epi_gq_b)]   = epi_gq_b
        mem_i[0x3000:0x3000 + len(epi_bmm_b)]  = epi_bmm_b
        mem_i[0x3200:0x3200 + len(epi_sm_b)]   = epi_sm_b
        mem_i[0x3400:0x3400 + len(epi_ln_b)]   = epi_ln_b
        mem_i[0x3800:0x3800 + len(epi_rm_b)]   = epi_rm_b

        qw_i8 = pack_quant_word(0, -128, 127)
        qw_sm = pack_quant_word(-128, -128, 127)

        full_jobs: list[tuple[int, ...]] = []
        for rnd in range(2):
            b_off  = 0x4000 + rnd * 0x3000
            src_16 = 0x0400 if rnd == 0 else (0x4000 + 0x2800)
            full_jobs.extend([
                (pack_flags_word(per_channel=1, op_mode=HWOpMode.GEMM, w_dtype=int(DType.INT8)),
                 src_16, 0x0800, 0x2C00, b_off + 0x0000, 16, 16, 16, qw_i8, 0, 0, 0, 0, 0, 0),
                (pack_flags_word(per_channel=1, op_mode=HWOpMode.GEMM, w_dtype=int(DType.UINT4), modifier_flag=1),
                 0x0400, 0x0C00, 0x2E00, b_off + 0x0400, 32, 16, 32, qw_i8, 0, 0, 0, 0 << LOWBIT_WIN_GRP_KT_SHIFT_OFF, 0, 0),
                (pack_flags_word(per_channel=1, op_mode=HWOpMode.GEMM, w_dtype=int(DType.INT4), modifier_flag=1, spatial_im2col=1),
                 b_off + 0x0400, 0x1600, 0x2E00, b_off + 0x0800, 16, 16, kpad_sp, qw_i8, 1, 0,
                 (4 << 16) | 4, _pack_win_cfg(3, 3, 1, 1, 1, 1, 0 << LOWBIT_WIN_GRP_KT_SHIFT_OFF), _pack_pad_zp(1, 1, 0), (4 << 16) | 0),
                (pack_flags_word(per_channel=1, op_mode=HWOpMode.DW_CONV),
                 b_off + 0x0800, 0x2400, 0x2C00, b_off + 0x0C00, 16, 16, 16, qw_i8, 0, 0,
                 (4 << 16) | 4, _pack_win_cfg(3, 3, 1, 1, 1, 1), _pack_pad_zp(1, 1, 0), (4 << 16) | 0),
                (pack_flags_word(per_channel=0, op_mode=HWOpMode.MAXPOOL),
                 b_off + 0x0C00, 0, 0, b_off + 0x1000, 16, 16, 16, qw_i8, 0, 0,
                 (4 << 16) | 4, _pack_win_cfg(3, 3, 1, 1, 1, 1, SPATIAL_AUX_POOL_BYPASS), _pack_pad_zp(1, 1, -128), (4 << 16) | 0),
                (pack_flags_word(per_channel=0, op_mode=HWOpMode.BMM_DYN, modifier_flag=1),
                 b_off + 0x1000, 0, 0x3000, b_off + 0x1400, 16, 16, 16, qw_i8, 0x2800, 16, 0, 0, 0, 0),
                (pack_flags_word(per_channel=0, op_mode=HWOpMode.ROW_SOFTMAX),
                 b_off + 0x1400, 0, 0x3200, b_off + 0x1800, 16, 16, 16, qw_sm, 0, 0, (16 << 16) | 16, 0, 0, 0),
                (pack_flags_word(per_channel=1, op_mode=HWOpMode.LAYERNORM),
                 b_off + 0x1800, 0, 0x3400, b_off + 0x1C00, 16, 16, 16, qw_i8, 0, 0, (16 << 16) | 16, 0, 0, 0),
                (pack_flags_word(per_channel=1, op_mode=HWOpMode.RMSNORM),
                 b_off + 0x1C00, 0, 0x3800, b_off + 0x2000, 16, 16, 16, qw_i8, 0, 0, (16 << 16) | 16, 0, 0, 0),
                (pack_flags_word(per_channel=0, op_mode=HWOpMode.DMA_2D_OP),
                 b_off + 0x2000, 0, 0, b_off + 0x2400, 16, 16, 16, 0, 0, 0, 16, int(DMAOpSubMode.COPY_2D), 0, 0),
                (pack_flags_word(per_channel=0, op_mode=HWOpMode.TRANSPOSE_2D),
                 b_off + 0x2400, 0, 0, b_off + 0x2800, 16, 16, 16, 0, 0, 0, 0, 0, 0, 0),
            ])

        cnn_lb_jobs = [
            (pack_flags_word(per_channel=1, op_mode=HWOpMode.GEMM, w_dtype=int(DType.UINT4), modifier_flag=1),
             0x0400, 0x0C00, 0x2E00, 0xA400, 32, 16, 32, qw_i8, 0, 0, 0, 0, 0, 0),
            (pack_flags_word(per_channel=1, op_mode=HWOpMode.GEMM, w_dtype=int(DType.INT4), modifier_flag=1, spatial_im2col=1),
             0xA400, 0x1600, 0x2E00, 0xA800, 16, 16, kpad_sp, qw_i8, 1, 0,
             (4 << 16) | 4, _pack_win_cfg(3, 3, 1, 1, 1, 1, 0), _pack_pad_zp(1, 1, 0), (4 << 16) | 0),
            (pack_flags_word(per_channel=1, op_mode=HWOpMode.DW_CONV),
             0xA800, 0x2400, 0x2C00, 0xAC00, 16, 16, 16, qw_i8, 0, 0,
             (4 << 16) | 4, _pack_win_cfg(3, 3, 1, 1, 1, 1), _pack_pad_zp(1, 1, 0), (4 << 16) | 0),
            (pack_flags_word(per_channel=0, op_mode=HWOpMode.MAXPOOL),
             0xAC00, 0, 0, 0xB000, 16, 16, 16, qw_i8, 0, 0,
             (4 << 16) | 4, _pack_win_cfg(3, 3, 1, 1, 1, 1, SPATIAL_AUX_POOL_BYPASS), _pack_pad_zp(1, 1, -128), (4 << 16) | 0),
            (pack_flags_word(per_channel=0, op_mode=HWOpMode.ELEMWISE_MUL),
             0xB000, 0, 0x3000, 0xB400, 16, 16, 16, qw_i8, 0x2800, 16, 16, 0, 0, 0),
            (pack_flags_word(per_channel=0, op_mode=HWOpMode.DMA_2D_OP),
             0xB400, 0, 0, 0xB800, 16, 16, 16, 0, 0, 0, 16, int(DMAOpSubMode.COPY_2D), 0, 0),
        ]

        base_lb_jobs = [
            (pack_flags_word(per_channel=1, op_mode=HWOpMode.GEMM, w_dtype=int(DType.INT8)),
             0x0400, 0x0800, 0x2C00, 0xC000, 32, 16, 16, qw_i8, 0, 0, 0, 0, 0, 0),
            (pack_flags_word(per_channel=1, op_mode=HWOpMode.GEMM, w_dtype=int(DType.INT4), asym_w_zp=1),
             0xC000, 0x1200, 0x2C00, 0xC400, 16, 16, 16, qw_i8, 0, 0, 0, 0, 0, 0),
            (pack_flags_word(per_channel=1, op_mode=HWOpMode.GEMM, w_dtype=int(DType.UINT4), modifier_flag=1),
             0x0400, 0x0C00, 0x2E00, 0xC800, 32, 16, 32, qw_i8, 0, 0, 0, 0, 0, 0),
        ]

        def _verify_interleaved_batch(runner: _XSimPhase4VerifyRunner, jobs_list: list[tuple[int, ...]], gates: bool):
            xs_mem = runner.run_jobs(mem_i, jobs_list, seed=0x88CC2026, run_gates=gates)
            sw_mem = AlignedBuffer(len(mem_i), bytes(mem_i))
            self._set_sw_caps(runner.cfg)
            b = sw_mem.addr
            for jb in jobs_list:
                fl, ib, wb, eb, ob, ins, outs, kl, qt, i2b, i2s, sp, wn, pd, tc = jb
                op_m   = (fl >> 3) & 0x1F
                sp_im2 = (fl >> 31) & 1
                has_w  = op_m in (int(HWOpMode.GEMM), int(HWOpMode.DW_CONV))
                has_ep = op_m in (
                    int(HWOpMode.GEMM), int(HWOpMode.DW_CONV), int(HWOpMode.ELEMWISE_MUL),
                    int(HWOpMode.BMM_DYN), int(HWOpMode.LAYERNORM), int(HWOpMode.RMSNORM), int(HWOpMode.ROW_SOFTMAX),
                )
                has_i2 = op_m in (int(HWOpMode.BMM_DYN), int(HWOpMode.ELEMWISE_MUL))
                td = CTileDesc(
                    in_base=b + ib, weight_base=(b + wb) if has_w else None,
                    epi_base=(b + eb) if has_ep else None, out_base=b + ob,
                    in2_base=(b + i2b) if has_i2 else None, lut_base=None,
                    in_row_stride=ins, out_row_stride=outs, in2_stride=i2s, k_len=kl,
                    spatial_cfg=sp, window_cfg=wn, pad_zp_cfg=pd,
                    op_mode=op_m, accum_init=1, accum_out=1, per_channel=(fl >> 2) & 1,
                    in_dtype=(fl >> 8) & 0xF, w_dtype=(fl >> 12) & 0xF, out_dtype=(fl >> 24) & 0xF,
                    asym_w_zp=(fl >> 29) & 1, modifier_flag=(fl >> 30) & 1, spatial_im2col=sp_im2,
                    out_zp=ctypes.c_int8(qt & 0xFF).value,
                    clamp_min=ctypes.c_int8((qt >> 8) & 0xFF).value,
                    clamp_max=ctypes.c_int8((qt >> 16) & 0xFF).value,
                    m_valid=(fl >> 16) & 0xFF, tile_coord=tc,
                    in2_raw_u32=i2b if sp_im2 else 0,
                )
                self.assertEqual(self.lib.litexnn_hal_run_tile(0, ctypes.byref(td), None, None), LITEXNN_OK)
            self.assertEqual(
                bytes(xs_mem[:len(mem_i)]),
                sw_mem.read_bytes(len(mem_i), 0),
                f"Interleaved Vivado xsim ({runner.tag}) != C(hal_sw)!",
            )

        _verify_interleaved_batch(full_runner,    full_jobs,    gates=False)
        _verify_interleaved_batch(cnn_lb_runner,  cnn_lb_jobs,  gates=True)
        _verify_interleaved_batch(base_lb_runner, base_lb_jobs, gates=True)

    # ----------------------------------------------------------------------------------------------
    # Test 2 — Migen RTL AXI-Stream Backpressure, Bus-Width (`64/128/256`, `1x-K` & `2x-K`) & Gates
    # ----------------------------------------------------------------------------------------------
    def test_02_migen_rtl_axi_backpressure_bus_widths_and_caps_interception(self):
        """Torture `TileEngine` (`CNN+LOWBIT` & `FULL`) across `dw=(64,128,256)` (`1x-K` & `2x-K`) + exhaustive non-`LOWBIT` gates."""
        # Part 2A: Exhaustive capability interception across ALL non-`LOWBIT` feature masks (`0x00 .. 0x07`):
        non_lowbit_masks = [
            ("CORE_BASE",             0x00),
            ("POINTWISE",             0x01),
            ("SPATIAL2D",             0x02),
            ("CNN",                   0x03),
            ("TRANSFORMER",           0x04),
            ("SEQ_TF",                0x05),
            ("SPATIAL2D+TRANSFORMER", 0x06),
            ("VIT",                   0x07),
        ]
        rng_g = np.random.default_rng(8020)
        m_w4  = _build_flexible_w4_gemm_onnx(6, 32, 16, rng_g, w_bits=4, is_uint_w=True, group_size=16, asym_w_zp=True)
        pkg_baselb = compile_onnx_to_package(m_w4, hw_config=HardwareConfig(features="CORE_BASE+LOWBIT"))
        pkg_cnnlb  = compile_onnx_to_package(m_w4, hw_config=HardwareConfig(features="CNN+LOWBIT"))
        pkg_full   = compile_onnx_to_package(m_w4, hw_config=HardwareConfig(features="FULL"))
        self.assertEqual(pkg_baselb.header.required_features, HWFeature.LOWBIT)

        gate_suite = Module()
        gate_duts  = {}
        for feat_expr, exp_mask in non_lowbit_masks:
            cfg_std = HardwareConfig(features=feat_expr)
            self.assertEqual(int(cfg_std.feature_mask), exp_mask)
            self.assertNotIn(HWFeature.LOWBIT, cfg_std.features)
            self.assertNotIn(DType.INT4, cfg_std.supported_dtypes)
            self.assertNotIn(DType.UINT4, cfg_std.supported_dtypes)

            for pkg_hw in (pkg_baselb, pkg_cnnlb, pkg_full):
                with self.assertRaises(ValueError, msg=feat_expr):
                    GoldenTileEmulator(pkg_hw.pkg_bytes, hw_config=cfg_std)
                p_buf = AlignedBuffer(len(pkg_hw.pkg_bytes), pkg_hw.pkg_bytes)
                a_buf = AlignedBuffer(max(64, pkg_hw.header.arena_bytes))
                self._set_sw_caps(cfg_std)
                ctx_bad = CContext()
                self.assertEqual(
                    self.lib.litexnn_init(ctypes.byref(ctx_bad), p_buf.addr, len(pkg_hw.pkg_bytes), a_buf.addr, a_buf.size),
                    LITEXNN_ERR_HW_CAPS_MISMATCH,
                    feat_expr,
                )

            cfg_migen = HardwareConfig(tile_m=4, tile_n=4, tile_k=4, simd_k=2, lanes_n=4, dma_bus_width=32, features=feat_expr)
            eng_off   = TileEngine(cfg_migen)
            self.assertFalse(hasattr(eng_off, "unpack"), feat_expr)
            self._set_sw_caps(cfg_migen)
            dummy = AlignedBuffer(512)
            for w_dt, mod_f in [(DType.INT4, 0), (DType.UINT4, 0), (DType.INT8, 1)]:
                bad_td = CTileDesc(
                    in_base=dummy.addr, weight_base=dummy.addr, epi_base=dummy.addr, out_base=dummy.addr + 256,
                    in_row_stride=4, out_row_stride=4, k_len=4,
                    op_mode=int(HWOpMode.GEMM), in_dtype=int(DType.INT8), w_dtype=int(w_dt), out_dtype=int(DType.INT8),
                    modifier_flag=mod_f,
                )
                self.assertEqual(self.lib.litexnn_hal_run_tile(0, ctypes.byref(bad_td), None, None), LITEXNN_ERR_HAL_CFG, feat_expr)
            setattr(gate_suite.submodules, f"g_{exp_mask}", eng_off)
            gate_duts[feat_expr] = eng_off

        def _tb_all_non_lowbit_gates():
            for feat_expr, d in gate_duts.items():
                for w_dt, mod_f in [(int(DType.INT4), 0), (int(DType.UINT4), 0), (int(DType.INT8), 1)]:
                    yield d.ctrl.fields.soft_reset.eq(1)
                    yield
                    yield d.ctrl.fields.soft_reset.eq(0)
                    yield
                    yield d.k_len.storage.eq(4)
                    yield d.in_row_stride.storage.eq(4)
                    yield d.out_row_stride.storage.eq(4)
                    yield d.flags.fields.op_mode.eq(int(HWOpMode.GEMM))
                    yield d.flags.fields.in_dtype.eq(int(DType.INT8))
                    yield d.flags.fields.w_dtype.eq(w_dt)
                    yield d.flags.fields.modifier_flag.eq(mod_f)
                    yield
                    yield d.ctrl.fields.start.eq(1)
                    yield
                    yield d.ctrl.fields.start.eq(0)
                    yield
                    self.assertEqual((yield d.status.fields.cfg_err), 1, f"{feat_expr} w_dt={w_dt} mod={mod_f}")
                    self.assertEqual((yield d.status.fields.done), 1)
                    self.assertEqual((yield d.status.fields.busy), 0)

        run_simulation(gate_suite, _tb_all_non_lowbit_gates())

        # Part 2B: Migen RTL 55% Random Backpressure Torture across `dw in (64, 128, 256)` (`1x-K` AND `2x-K`!)
        bus_geoms = [
            # (dw, tm, tn, tk, sk, ln, exp_double_k, grp_sz)
            ( 64, 16, 16, 16, 8, 8, False,  32),  # 1x-K narrow-bus fallback (`dw // (sk*8) == 1`)!
            ( 64,  8,  8,  8, 4, 4, True,  128),  # 2x-K on 64-bit bus + `grp_kt_shift = 4` (`128 // 8 = 16`)!
            (128, 16, 16, 16, 8, 8, True,   32),  # 2x-K standard 128-bit bus
            (256, 32, 32, 32, 8, 8, True,   32),  # 2x-K wide 256-bit bus (`act_chunks_pword == 4`)
        ]

        for dw, tm, tn, tk, sk, ln, exp_dk, grp_sz in bus_geoms:
            dma_bytes = dw // 8
            for feat in ("CNN+LOWBIT", "FULL"):
                with self.subTest(dma_bus_width=dw, tile_k=tk, double_k=exp_dk, features=feat):
                    cfg = HardwareConfig(
                        tile_m=tm, tile_n=tn, tile_k=tk, simd_k=sk, lanes_n=ln,
                        dma_bus_width=dw, features=feat,
                    )
                    self.assertEqual(is_w4_double_k(cfg), exp_dk)
                    self._set_sw_caps(cfg)

                    rng      = np.random.default_rng(9200 + dw * 11 + tk + (1 if feat == "FULL" else 0))
                    mem_len  = 0x20000
                    mem_rtl  = bytearray(b"\x55" * mem_len)
                    lut_data = bytes(((i * 97 + 29) ^ 0xA3) & 0xFF for i in range(256))
                    mem_rtl[0x0100:0x0200] = lut_data

                    # 1) Multi-chunk `W4A8` Per-Channel (`INT4` asym `w_zp != 0` + `FUSED_LUT=1`, 2 K-chunks):
                    m_v0   = 2 if dw == 256 else min(tm - 1, 5)
                    k_tot0 = 2 * tk
                    a0     = rng.integers(-115, 115, size=(m_v0, k_tot0), dtype=np.int8)
                    w0_raw = rng.integers(-8, 8, size=(tn, k_tot0), dtype=np.int8)
                    wzp0   = rng.integers(-4, 4, size=(tn,), dtype=np.int8)
                    w0_pk, _, _ = pack_weights_w4_to_tiles(w0_raw, cfg, is_uint4=False, w_zp_raw=wzp0)
                    eb0, mu0, rs0, wz0 = compute_w4_per_channel_params(
                        w0_raw, 0.04, -5, DType.INT8, rng.uniform(0.01, 0.03, size=(tn,)), 0.07,
                        w_zp_raw=wzp0, is_uint4=False, n_padded=tn,
                    )
                    epi0 = b"".join(ChannelEpilogue(int(eb0[c]), int(mu0[c]), int(rs0[c]), int(wz0[c])).pack() for c in range(tn))
                    kt_w4_b = (tn * tk) // 2
                    mem_rtl[0x0400:0x0400 + a0.nbytes] = a0.tobytes()
                    mem_rtl[0x1000:0x1000 + len(w0_pk)] = w0_pk
                    mem_rtl[0x2000:0x2000 + len(epi0)]  = epi0

                    # 2) Multi-chunk `W4A8` `GROUP_QUANT` (`UINT4` + `UINT8` act, 2 group chunks):
                    m_v1     = 2 if dw == 256 else min(tm, 5)
                    k_tot1   = 2 * grp_sz
                    a1       = rng.integers(0, 256, size=(m_v1, k_tot1), dtype=np.uint8)
                    w1_raw   = rng.integers(0, 16, size=(tn, k_tot1), dtype=np.uint8)
                    sc1_ng   = rng.uniform(0.01, 0.04, size=(tn, 2)).astype(np.float32)
                    zp1_ng   = rng.integers(4, 12, size=(tn, 2), dtype=np.uint8)
                    eb1, mu1, rs1, gm1, gz1 = compute_group_quant_params(
                        w1_raw, 0.04, 126, DType.UINT8, sc1_ng, 0.08, grp_sz,
                        w_zp_ng=zp1_ng, is_uint4=True, n_padded=tn, k_padded=k_tot1, tile_k=tk,
                    )
                    w1_pk, _, _ = pack_weights_w4_to_tiles(
                        w1_raw, cfg, is_uint4=True, group_size=grp_sz, g_mult_ng=gm1, g_wzp_ng=gz1
                    )
                    epi1     = b"".join(ChannelEpilogue(int(eb1[c]), int(mu1[c]), int(rs1[c]), 0).pack() for c in range(tn))
                    grp_sh1  = int(round(math.log2(grp_sz // tk)))
                    w1_chk_b = w4_ntile_weight_bytes(grp_sz, cfg, grp_sz)
                    mem_rtl[0x2800:0x2800 + a1.nbytes]  = a1.tobytes()
                    mem_rtl[0x4000:0x4000 + len(w1_pk)] = w1_pk
                    mem_rtl[0x6800:0x6800 + len(epi1)]  = epi1

                    # 3) `SPATIAL2D` `W4A8` `spatial_im2col` (`1x2` window, `GROUP_QUANT` `gsz=tk` if `tk>=16` else `16`):
                    sp_gsz = max(16, tk)
                    sp_c   = sp_gsz
                    x_sp   = rng.integers(-110, 110, size=(2, 3, sp_c), dtype=np.int8)
                    w_sp_r = rng.integers(-8, 8, size=(tn, 2 * sp_c), dtype=np.int8)
                    gm_sp  = rng.integers(50, 350, size=(tn, 2), dtype=np.uint16)
                    gz_sp  = rng.integers(-3, 4, size=(tn, 2), dtype=np.int8)
                    w_sp_pk, _, kpad_sp = pack_spatial_im2col_weights_w4_to_tiles(
                        w_sp_r, 1, 2, sp_c, cfg, is_uint4=False, group_size=sp_gsz, g_mult_ng=gm_sp, g_wzp_ng=gz_sp
                    )
                    sp_sh  = int(round(math.log2(sp_gsz // tk)))
                    mem_rtl[0x7000:0x7000 + x_sp.nbytes]    = x_sp.tobytes()
                    mem_rtl[0x7800:0x7800 + len(w_sp_pk)]   = w_sp_pk

                    # 4) `DMA_2D_OP` (`COPY_2D` `num_rows=6 > fifo_depth=4`):
                    x_cp = rng.integers(0, 256, size=(6, 2 * dma_bytes), dtype=np.uint8)
                    mem_rtl[0x8800:0x8800 + x_cp.nbytes] = x_cp.tobytes()

                    jobs = [
                        ("w4_pc_c0", None, 0, dict(
                            op_mode=HWOpMode.GEMM, accum_init=1, accum_out=0, per_channel=1, asym_w_zp=1,
                            in_b=0x0400, w_b=0x1000, epi_b=0x2000, out_b=0xA000,
                            in_s=k_tot0, out_s=tn, k_len=tk, m_valid=m_v0,
                            in_dt=DType.INT8, w_dt=DType.INT4, out_dt=DType.INT8,
                            out_zp=0, cmin=-128, cmax=127, sp_cfg=0, pad_zp=0, tcoord=0,
                        )),
                        ("w4_pc_c1_lut", 0xA000, m_v0 * tn, dict(
                            op_mode=HWOpMode.GEMM, accum_init=0, accum_out=1, per_channel=1, asym_w_zp=1, fused_lut=1,
                            in_b=0x0400 + tk, w_b=0x1000 + kt_w4_b, epi_b=0x2000, lut_b=0x0100, in2_s=0x0100, out_b=0xA000,
                            in_s=k_tot0, out_s=tn, k_len=tk, m_valid=m_v0,
                            in_dt=DType.INT8, w_dt=DType.INT4, out_dt=DType.INT8,
                            out_zp=0, cmin=-120, cmax=120, sp_cfg=0, pad_zp=0, tcoord=0,
                        )),
                        ("w4_gq_c0", None, 0, dict(
                            op_mode=HWOpMode.GEMM, accum_init=1, accum_out=0, per_channel=1, modifier_flag=1,
                            in_b=0x2800, w_b=0x4000, epi_b=0x6800, out_b=0xA800,
                            in_s=k_tot1, out_s=tn, k_len=grp_sz, m_valid=m_v1,
                            in_dt=DType.UINT8, w_dt=DType.UINT4, out_dt=DType.UINT8,
                            out_zp=128, cmin=2, cmax=253,
                            sp_cfg=0, win_cfg=grp_sh1 << LOWBIT_WIN_GRP_KT_SHIFT_OFF, pad_zp=126, tcoord=0,
                        )),
                        ("w4_gq_c1", 0xA800, m_v1 * tn, dict(
                            op_mode=HWOpMode.GEMM, accum_init=0, accum_out=1, per_channel=1, modifier_flag=1,
                            in_b=0x2800 + grp_sz, w_b=0x4000 + w1_chk_b, epi_b=0x6800, out_b=0xA800,
                            in_s=k_tot1, out_s=tn, k_len=grp_sz, m_valid=m_v1,
                            in_dt=DType.UINT8, w_dt=DType.UINT4, out_dt=DType.UINT8,
                            out_zp=128, cmin=2, cmax=253,
                            sp_cfg=0, win_cfg=grp_sh1 << LOWBIT_WIN_GRP_KT_SHIFT_OFF, pad_zp=126, tcoord=0,
                        )),
                        ("w4_sp_im2col", 0xB000, (2 if dw == 256 else 5) * tn, dict(
                            op_mode=HWOpMode.GEMM, spatial_im2col=1, per_channel=1, modifier_flag=1,
                            in_b=0x7000, w_b=0x7800, epi_b=0x6800, out_b=0xB000,
                            in_s=sp_c, out_s=tn, k_len=kpad_sp, m_valid=2 if dw == 256 else 5,
                            in_dt=DType.INT8, w_dt=DType.INT4, out_dt=DType.INT8,
                            out_zp=0, cmin=-128, cmax=127,
                            sp_cfg=(2 << 16) | 3, win_cfg=_pack_win_cfg(1, 2, 1, 1, 1, 1, sp_sh << LOWBIT_WIN_GRP_KT_SHIFT_OFF),
                            pad_zp=_pack_pad_zp(0, 1, 0), tcoord=(3 << 16) | 0, in2_b=sp_c // tk,
                        )),
                        ("dma_copy2d", 0xB800, 6 * dma_bytes, dict(
                            op_mode=HWOpMode.DMA_2D_OP,
                            in_b=0x8800, out_b=0xB800, in_s=2 * dma_bytes, out_s=dma_bytes, k_len=dma_bytes,
                            in_dt=DType.UINT8, w_dt=DType.INT8, out_dt=DType.UINT8,
                            out_zp=0, cmin=0, cmax=255, sp_cfg=6, win_cfg=int(DMAOpSubMode.COPY_2D), pad_zp=0, tcoord=0,
                        )),
                    ]

                    if feat == "FULL":
                        b_dyn = rng.integers(-90, 90, size=(tk, tn), dtype=np.int8)
                        mq_b, rq_b = quantize_multiplier(0.012)
                        epi_b = ChannelEpilogue(0, int(mq_b), int(rq_b), 0).pack().ljust(64, b"\x00")
                        eps_n, g_n, b_n = compute_norm_epilogue_params(0.04, 0.04, 1e-5, rng.uniform(0.8, 1.3, tn - 2), rng.uniform(-0.1, 0.1, tn - 2), num_channels=tn - 2)
                        epi_ln = pack_norm_epilogue_records(eps_n, g_n, b_n, per_channel=True, align=64)
                        mem_rtl[0x9000:0x9000 + b_dyn.nbytes] = b_dyn.tobytes()
                        mem_rtl[0x9400:0x9400 + len(epi_b)]   = epi_b
                        mem_rtl[0x9800:0x9800 + len(epi_ln)]  = epi_ln
                        jobs.extend([
                            ("full_bmm", 0xC000, 3 * tn, dict(
                                op_mode=HWOpMode.BMM_DYN, per_channel=0,
                                in_b=0x0400, in2_b=0x9000, epi_b=0x9400, out_b=0xC000,
                                in_s=k_tot0, in2_s=tn, out_s=tn, k_len=tk, m_valid=3,
                                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                                out_zp=0, cmin=-128, cmax=127, sp_cfg=0, pad_zp=0, tcoord=tn,
                            )),
                            ("full_ln", 0xC400, 2 * tn, dict(
                                op_mode=HWOpMode.LAYERNORM, per_channel=1,
                                in_b=0xC000, epi_b=0x9800, out_b=0xC400,
                                in_s=tn, out_s=tn, k_len=tn,
                                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                                out_zp=0, cmin=-128, cmax=127, sp_cfg=((tn - 2) << 16) | 2, pad_zp=0, tcoord=0,
                            )),
                            ("full_tr", 0xC800, 5 * tm, dict(
                                op_mode=HWOpMode.TRANSPOSE_2D,
                                in_b=0x0400, out_b=0xC800, in_s=k_tot0, out_s=tm, k_len=tn, m_valid=4,
                                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                                out_zp=0, cmin=-128, cmax=127, sp_cfg=0, pad_zp=0, tcoord=5,
                            )),
                        ])

                    mem_sw = AlignedBuffer(mem_len, bytes(mem_rtl))
                    word_shift = {64: 3, 128: 4, 256: 5}[dw]
                    addr_w     = 17 - word_shift
                    rd_p = LiteDRAMNativePort("read",  address_width=addr_w, data_width=dw)
                    wr_p = LiteDRAMNativePort("write", address_width=addr_w, data_width=dw)
                    dut  = _EngineWithDMA(cfg, rd_port=rd_p, wr_port=wr_p, fifo_depth=4)
                    eng  = dut.engine

                    @passive
                    def _dram_55_stall_torture(_rd_p=rd_p, _wr_p=wr_p, _mem=mem_rtl, _db=dma_bytes, _seed=7100 + dw + tk):
                        s_rng = np.random.default_rng(_seed)
                        rd_q  = []
                        wr_q  = []
                        while True:
                            rc_rdy = 1 if (len(rd_q) < 48 and s_rng.random() >= 0.55) else 0
                            wc_rdy = 1 if (len(wr_q) < 48 and s_rng.random() >= 0.55) else 0
                            wd_rdy = 1 if (len(wr_q) > 0  and s_rng.random() >= 0.55) else 0
                            rd_snd = (len(rd_q) > 0 and rd_q[0][0] == 0 and s_rng.random() >= 0.50)

                            yield _rd_p.cmd.ready.eq(rc_rdy)
                            yield _wr_p.cmd.ready.eq(wc_rdy)
                            yield _wr_p.wdata.ready.eq(wd_rdy)
                            if rd_snd:
                                w_adr = rd_q[0][1]
                                yield _rd_p.rdata.valid.eq(1)
                                yield _rd_p.rdata.data.eq(int.from_bytes(_mem[w_adr * _db:(w_adr + 1) * _db], "little"))
                            else:
                                yield _rd_p.rdata.valid.eq(0)

                            yield

                            for item in rd_q:
                                if item[0] > 0:
                                    item[0] -= 1
                            if rd_snd:
                                rd_q.pop(0)
                            if (yield _rd_p.cmd.valid) and rc_rdy:
                                rd_q.append([int(s_rng.integers(1, 5)), (yield _rd_p.cmd.addr)])
                            if (yield _wr_p.cmd.valid) and wc_rdy:
                                wr_q.append((yield _wr_p.cmd.addr))
                            if (yield _wr_p.wdata.valid) and wd_rdy:
                                w_adr = wr_q.pop(0)
                                w_dat = (yield _wr_p.wdata.data)
                                w_we  = (yield _wr_p.wdata.we)
                                raw_b = int(w_dat).to_bytes(_db, "little")
                                base  = w_adr * _db
                                for bi in range(_db):
                                    if (w_we >> bi) & 1:
                                        _mem[base + bi] = raw_b[bi]

                    observed_stalls = 0

                    def _tb_torture(_eng=eng, _jobs=jobs):
                        nonlocal observed_stalls
                        for lbl, _off, _len, kw in _jobs:
                            yield _eng.flags.fields.accum_init.eq(kw.get("accum_init", 1))
                            yield _eng.flags.fields.accum_out.eq(kw.get("accum_out", 1))
                            yield _eng.flags.fields.per_channel.eq(kw.get("per_channel", 0))
                            yield _eng.flags.fields.op_mode.eq(int(kw["op_mode"]))
                            yield _eng.flags.fields.in_dtype.eq(int(kw["in_dt"]))
                            yield _eng.flags.fields.w_dtype.eq(int(kw["w_dt"]))
                            yield _eng.flags.fields.out_dtype.eq(int(kw["out_dt"]))
                            yield _eng.flags.fields.m_valid.eq(kw.get("m_valid", 0))
                            yield _eng.flags.fields.fused_lut.eq(kw.get("fused_lut", 0))
                            yield _eng.flags.fields.asym_w_zp.eq(kw.get("asym_w_zp", 0))
                            yield _eng.flags.fields.modifier_flag.eq(kw.get("modifier_flag", 0))
                            yield _eng.flags.fields.spatial_im2col.eq(kw.get("spatial_im2col", 0))
                            yield _eng.in_base.storage.eq(kw.get("in_b", 0))
                            yield _eng.weight_base.storage.eq(kw.get("w_b", 0))
                            yield _eng.epi_base.storage.eq(kw.get("epi_b", 0))
                            yield _eng.out_base.storage.eq(kw["out_b"])
                            yield _eng.in_row_stride.storage.eq(kw["in_s"])
                            yield _eng.out_row_stride.storage.eq(kw["out_s"])
                            yield _eng.k_len.storage.eq(kw["k_len"])
                            yield _eng.quant_cfg.fields.out_zp.eq(kw["out_zp"] & 0xFF)
                            yield _eng.quant_cfg.fields.clamp_min.eq(kw["cmin"] & 0xFF)
                            yield _eng.quant_cfg.fields.clamp_max.eq(kw["cmax"] & 0xFF)
                            yield _eng.in2_base.storage.eq(kw.get("in2_b", 0))
                            yield _eng.in2_stride.storage.eq(kw.get("in2_s", 0))
                            yield _eng.spatial_cfg.storage.eq(kw["sp_cfg"])
                            yield _eng.window_cfg.storage.eq(kw.get("win_cfg", 0))
                            yield _eng.pad_zp_cfg.storage.eq(kw["pad_zp"])
                            yield _eng.tile_coord.storage.eq(kw["tcoord"])
                            yield
                            yield _eng.ctrl.fields.start.eq(1)
                            yield
                            yield _eng.ctrl.fields.start.eq(0)
                            yield
                            for _ in range(200000):
                                if (yield _eng.status.fields.done) and not (yield _eng.status.fields.busy):
                                    break
                                yield
                            self.assertEqual((yield _eng.status.fields.done),    1, f"{feat} dw={dw} {lbl}")
                            self.assertEqual((yield _eng.status.fields.dma_err), 0, f"{feat} dw={dw} {lbl}")
                            self.assertEqual((yield _eng.status.fields.cfg_err), 0, f"{feat} dw={dw} {lbl}")
                            observed_stalls += (yield _eng.perf_stall_cycles.status)

                    run_simulation(dut, [_tb_torture(), _dram_55_stall_torture(), make_axi_stream_protocol_monitor(eng)])
                    self.assertGreater(observed_stalls, 25, f"Expected active stalls on dw={dw} {feat}")

                    b = mem_sw.addr
                    for lbl, out_off, out_len, kw in jobs:
                        sp_im2 = kw.get("spatial_im2col", 0)
                        td = CTileDesc(
                            in_base=b + kw["in_b"],
                            weight_base=(b + kw["w_b"]) if "w_b" in kw else None,
                            epi_base=(b + kw["epi_b"]) if "epi_b" in kw else None,
                            out_base=b + kw["out_b"],
                            in2_base=None if sp_im2 else ((b + kw["in2_b"]) if "in2_b" in kw else None),
                            lut_base=(b + kw["lut_b"]) if "lut_b" in kw else None,
                            in_row_stride=kw["in_s"], out_row_stride=kw["out_s"], in2_stride=kw.get("in2_s", 0),
                            k_len=kw["k_len"], spatial_cfg=kw["sp_cfg"], window_cfg=kw.get("win_cfg", 0),
                            pad_zp_cfg=kw["pad_zp"], op_mode=int(kw["op_mode"]),
                            accum_init=kw.get("accum_init", 1), accum_out=kw.get("accum_out", 1),
                            per_channel=kw.get("per_channel", 0),
                            in_dtype=int(kw["in_dt"]), w_dtype=int(kw["w_dt"]), out_dtype=int(kw["out_dt"]),
                            fused_lut=kw.get("fused_lut", 0), asym_w_zp=kw.get("asym_w_zp", 0),
                            modifier_flag=kw.get("modifier_flag", 0), spatial_im2col=sp_im2,
                            out_zp=ctypes.c_int8(kw["out_zp"] & 0xFF).value,
                            clamp_min=ctypes.c_int8(kw["cmin"] & 0xFF).value,
                            clamp_max=ctypes.c_int8(kw["cmax"] & 0xFF).value,
                            m_valid=kw.get("m_valid", 0), tile_coord=kw["tcoord"],
                            in2_raw_u32=kw.get("in2_b", 0) if sp_im2 else 0,
                        )
                        self.assertEqual(self.lib.litexnn_hal_run_tile(0, ctypes.byref(td), None, None), LITEXNN_OK, lbl)
                        if out_off is not None:
                            self.assertEqual(
                                bytes(mem_rtl[out_off:out_off + out_len]),
                                mem_sw.read_bytes(out_len, out_off),
                                f"Migen RTL != C(hal_sw) on dw={dw} tk={tk} dk={exp_dk} {feat} {lbl}",
                            )
                    # Also verify end-to-end package `1x-K` / `2x-K` C(HW) == C(CPU fallback) on this geometry!
                    if tm <= 32 and tn <= 32 and tk <= 32:
                        cfg_no_lb = HardwareConfig(tile_m=tm, tile_n=tn, tile_k=tk, simd_k=sk, lanes_n=ln, dma_bus_width=dw, features="CNN")
                        m_dk_fb   = _build_flexible_w4_gemm_onnx(m_v1, k_tot1, tn, rng, w_bits=4, is_uint_w=True, act_uint8=True, group_size=grp_sz, asym_w_zp=True)
                        p_dk_hw   = compile_onnx_to_package(m_dk_fb, hw_config=cfg)
                        p_dk_fb   = compile_onnx_to_package(m_dk_fb, hw_config=cfg_no_lb)
                        x_dk      = rng.uniform(-1.2, 1.2, size=(1, m_v1, k_tot1)).astype(np.float32)
                        q_dk      = quantize_input_sequence(x_dk, p_dk_hw.graph_ir.input_scale, p_dk_hw.graph_ir.input_zp, p_dk_hw.graph_ir.input_dtype)
                        y_dk_hw, _ = self._run_c_pkg(cfg,       p_dk_hw.pkg_bytes, q_dk, p_dk_hw.header.output_bytes, np.uint8)
                        y_dk_fb, _ = self._run_c_pkg(cfg_no_lb, p_dk_fb.pkg_bytes, q_dk, p_dk_fb.header.output_bytes, np.uint8)
                        np.testing.assert_array_equal(y_dk_hw, y_dk_fb, f"1x-K/2x-K C(HW) != C(FB) on dw={dw}")

    # ----------------------------------------------------------------------------------------------
    # Shared 5-Way Multi-Distribution Architecture Verifier (`IR == Emu == C(HW) == C(FB) == xsim`)
    # ----------------------------------------------------------------------------------------------
    def _verify_arch_5_distributions(
        self,
        arch_tag: str,
        model: onnx.ModelProto,
        in_shape: tuple[int, ...],
        is_nchw_img: bool,
        cfg_hw: HardwareConfig,
        cfg_fb: HardwareConfig,
        cfg_reject: HardwareConfig,
        xsim_runner: _XSimPhase4VerifyRunner,
        seed: int,
        min_cos: float = 0.96,
        max_k_chunk: int = 0,
    ):
        comp_hw = compile_onnx_to_package(model, hw_config=cfg_hw)
        comp_fb = compile_onnx_to_package(model, hw_config=cfg_fb)

        # Verify `cfg_reject` intercepts `comp_hw` with `LITEXNN_ERR_HW_CAPS_MISMATCH` & `ValueError`:
        with self.assertRaises(ValueError, msg=arch_tag):
            GoldenTileEmulator(comp_hw.pkg_bytes, hw_config=cfg_reject)
        p_buf = AlignedBuffer(len(comp_hw.pkg_bytes), comp_hw.pkg_bytes)
        a_buf = AlignedBuffer(max(64, comp_hw.header.arena_bytes))
        self._set_sw_caps(cfg_reject)
        ctx_bad = CContext()
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx_bad), p_buf.addr, len(comp_hw.pkg_bytes), a_buf.addr, a_buf.size),
            LITEXNN_ERR_HW_CAPS_MISMATCH,
            arch_tag,
        )

        gir        = comp_hw.graph_ir
        out_np_dt  = np.uint8 if gir.output_dtype == DType.UINT8 else np.int8
        out_nbytes = comp_hw.header.output_bytes
        emu_hw     = GoldenTileEmulator(comp_hw.pkg_bytes, hw_config=cfg_hw, max_k_chunk=max_k_chunk)
        emu_fb     = GoldenTileEmulator(comp_fb.pkg_bytes, hw_config=cfg_fb)

        dists = generate_phase3_5_distributions(
            in_shape, gir.input_scale, gir.input_zp, gir.input_dtype, seed=seed
        )
        self.assertEqual([d[0] for d in dists], ["uniform", "gaussian", "boundary", "sparse", "checkerboard"])

        for d_idx, (d_name, x_fp) in enumerate(dists):
            fp_ir, ir_env = evaluate_graph_ir(gir, x_fp, return_intermediates=True)
            y_ir = ir_env[gir.output_name].reshape(-1)
            q_in = (
                quantize_input_nchw_to_nhwc(x_fp, gir.input_scale, gir.input_zp, gir.input_dtype)
                if is_nchw_img
                else quantize_input_sequence(x_fp, gir.input_scale, gir.input_zp, gir.input_dtype)
            )

            y_emu_hw = emu_hw.run(q_in).reshape(-1)
            y_emu_fb = emu_fb.run(q_in).reshape(-1)
            y_c_hw, st_hw = self._run_c_pkg(cfg_hw, comp_hw.pkg_bytes, q_in, out_nbytes, out_np_dt, max_k_chunk=max_k_chunk)
            y_c_fb, st_fb = self._run_c_pkg(cfg_fb, comp_fb.pkg_bytes, q_in, out_nbytes, out_np_dt)
            y_xsim, n_tiles, _, _ = _run_pkg_on_vivado_xsim(
                self.xsim_lib, xsim_runner, comp_hw.pkg_bytes, q_in, out_nbytes, out_np_dt,
                seed=(seed << 4) ^ d_idx, caps_cfg=cfg_hw, max_k_chunk=max_k_chunk,
            )

            self.assertGreater(n_tiles, 5, f"{arch_tag} [{d_name}] expected >5 HW tile dispatches")
            self.assertGreater(st_hw.hw_layers, st_fb.hw_layers, f"{arch_tag} [{d_name}] expected more HW layers on {cfg_hw.features_expr}")
            np.testing.assert_array_equal(y_emu_hw, y_ir, f"{arch_tag} [{d_name}]: Emu(HW) != IR")
            np.testing.assert_array_equal(y_emu_fb, y_ir, f"{arch_tag} [{d_name}]: Emu(FB) != IR")
            np.testing.assert_array_equal(y_c_hw,   y_ir, f"{arch_tag} [{d_name}]: C(HW) != IR")
            np.testing.assert_array_equal(y_c_fb,   y_ir, f"{arch_tag} [{d_name}]: C(FB) != IR")
            np.testing.assert_array_equal(y_xsim,   y_ir, f"{arch_tag} [{d_name}]: Vivado xsim != IR")

            if d_name in ("uniform", "gaussian", "checkerboard"):
                y_ort = _run_ort_disable_all(model, {"X": x_fp})
                y_lx_fp = dequantize_output(ir_env[gir.output_name], gir.output_scale, gir.output_zp)
                if is_nchw_img and len(gir.output_onnx_shape) == 4:
                    y_lx_fp = y_lx_fp.transpose(2, 0, 1)[None, ...]
                cos = _cosine_similarity(y_lx_fp, y_ort)
                eff_min_cos = (min_cos - 0.015) if d_name == "gaussian" else min_cos
                self.assertGreaterEqual(cos, eff_min_cos, f"{arch_tag} [{d_name}] cosine={cos:.4f} < {eff_min_cos}")

        return comp_hw, comp_fb

    # ----------------------------------------------------------------------------------------------
    # Test 3 (Arch 1) — Mixed-Precision Vision CNN (`CNN+LOWBIT = 0x0B` vs `W8A8` Package Footprint)
    # ----------------------------------------------------------------------------------------------
    def test_03_arch1_mixed_precision_vision_cnn_vivado_xsim(self):
        """Arch 1 (`CNN+LOWBIT=0x0B`): `W8A8` Stem/Head + `W4A8` (`3x3`/`1x1`/Grouped/Dilated) + `DWConv` + SE `Mul`."""
        m_mixed = _build_arch1_vision_cnn_onnx(w4_body=True,  seed=8101)
        m_w8    = _build_arch1_vision_cnn_onnx(w4_body=False, seed=8101)

        cfg_cnnlb = HardwareConfig(features="CNN+LOWBIT")
        cfg_cnn   = HardwareConfig(features="CNN")
        runner    = self._get_xsim_cnn_lb_runner()

        comp_w8 = compile_onnx_to_package(m_w8, hw_config=cfg_cnnlb)
        comp_hw, comp_fb = self._verify_arch_5_distributions(
            "Arch1(MixedVisionCNN)",
            m_mixed,
            (1, 3, 16, 16),
            is_nchw_img=True,
            cfg_hw=cfg_cnnlb,
            cfg_fb=cfg_cnn,
            cfg_reject=cfg_cnn,
            xsim_runner=runner,
            seed=301,
            min_cos=0.95,
        )

        self.assertEqual(comp_hw.header.required_features, HWFeature.CNN | HWFeature.LOWBIT)
        self.assertEqual(comp_fb.header.required_features, HWFeature.CNN)
        # Verify mixed-precision `.pkg.bin` & `weights_bytes` are significantly smaller than pure `W8A8`:
        self.assertLess(len(comp_hw.pkg_bytes), len(comp_w8.pkg_bytes))
        self.assertLess(comp_hw.header.weights_bytes, int(0.70 * comp_w8.header.weights_bytes))

        w4_hw = [d for d in comp_hw.lowered.layer_descs if d.w_dtype in (int(DType.INT4), int(DType.UINT4))]
        self.assertGreaterEqual(len(w4_hw), 6)
        self.assertTrue(all(d.flags & int(LayerFlags.HW_ACCELERATED) for d in w4_hw))
        self.assertTrue(any(d.op_type == int(OpType.DEPTHWISE_CONV2D) and (d.flags & int(LayerFlags.HW_ACCELERATED)) for d in comp_hw.lowered.layer_descs))
        self.assertTrue(any(d.op_type == int(OpType.ELEMWISE_MUL) and (d.flags & int(LayerFlags.BROADCAST_IN2)) for d in comp_hw.lowered.layer_descs))

    # ----------------------------------------------------------------------------------------------
    # Test 4 (Arch 2) — LLM / Decoder Block (`M=1` Decode AND `M=29` Prefill, `SEQ_TF+LOWBIT = 0x0D`)
    # ----------------------------------------------------------------------------------------------
    def test_04_arch2_llm_decoder_m1_decode_and_m29_prefill_vivado_xsim(self):
        """Arch 2 (`SEQ_TF+LOWBIT=0x0D` & `FULL=0x0F`): `S=1` Decode & `S=29` Prefill, `RMSNorm` + `MatMulNBits` + `SwiGLU`."""
        cfg_seqlb = HardwareConfig(features="SEQ_TF+LOWBIT")
        cfg_full  = HardwareConfig(features="FULL")
        cfg_seq   = HardwareConfig(features="SEQ_TF")
        cfg_vit   = HardwareConfig(features="VIT")
        runner    = self._get_xsim_full_runner()

        for seq_len in (1, 29):
            with self.subTest(seq_len=seq_len):
                model = _build_arch2_llm_decoder_block_onnx(seq_len=seq_len, seed=8202)
                comp_hw, comp_fb = self._verify_arch_5_distributions(
                    f"Arch2(LLM-S{seq_len})",
                    model,
                    (1, seq_len, 64),
                    is_nchw_img=False,
                    cfg_hw=cfg_seqlb,
                    cfg_fb=cfg_seq,
                    cfg_reject=cfg_vit,
                    xsim_runner=runner,
                    seed=402 + seq_len,
                    min_cos=0.96,
                    max_k_chunk=32,
                )
                self.assertEqual(comp_hw.header.required_features, HWFeature.SEQ_TF | HWFeature.LOWBIT)
                self.assertEqual(comp_fb.header.required_features, HWFeature.SEQ_TF)
                # Confirm all 4 group sizes `{16, 32, 64, 128}` are simultaneously active in one LLM block!
                gsz_used = {
                    1 << int(d.reserved1)
                    for d in comp_hw.lowered.layer_descs
                    if d.flags & int(LayerFlags.GROUP_QUANT)
                }
                self.assertEqual(gsz_used, {16, 32, 64, 128})

                # Also verify `FULL = 0x0F` compilation produces identical 0-ULP output:
                comp_full = compile_onnx_to_package(model, hw_config=cfg_full)
                x_chk = np.linspace(-0.8, 0.8, seq_len * 64, dtype=np.float32).reshape(1, seq_len, 64)
                q_chk = quantize_input_sequence(x_chk, comp_full.graph_ir.input_scale, comp_full.graph_ir.input_zp, DType.INT8)
                y_full_c, _ = self._run_c_pkg(cfg_full,  comp_full.pkg_bytes, q_chk, comp_full.header.output_bytes, np.int8)
                y_seqlb_c, _ = self._run_c_pkg(cfg_seqlb, comp_hw.pkg_bytes,  q_chk, comp_hw.header.output_bytes,   np.int8)
                np.testing.assert_array_equal(y_full_c, y_seqlb_c)

    # ----------------------------------------------------------------------------------------------
    # Test 5 (Arch 3) — Mixed-Precision `ViT` (`FULL = 0x0F`, `UINT8` Asym + `S=50` CLS + `W4A8` `g=32`)
    # ----------------------------------------------------------------------------------------------
    def test_05_arch3_mixed_precision_vit_uint8_cls50_vivado_xsim(self):
        """Arch 3 (`FULL=0x0F`): `UINT8` Asym `W8A8` Patch-Conv + CLS `S=50` + `LayerNorm` + `W4A8` MHSA + `GELU` MLP + `W8A8` Head."""
        model    = _build_arch3_mixed_vit_u8_onnx(seed=8303)
        cfg_full = HardwareConfig(features="FULL")
        cfg_vit  = HardwareConfig(features="VIT")
        runner   = self._get_xsim_full_runner()

        comp_hw, comp_fb = self._verify_arch_5_distributions(
            "Arch3(MixedViT-UINT8-S50)",
            model,
            (1, 3, 28, 28),
            is_nchw_img=True,
            cfg_hw=cfg_full,
            cfg_fb=cfg_vit,
            cfg_reject=cfg_vit,
            xsim_runner=runner,
            seed=503,
            min_cos=0.95,
        )
        self.assertEqual(comp_hw.header.required_features, HWFeature.FULL)
        self.assertEqual(comp_fb.header.required_features, HWFeature.VIT)

        w4_descs = [d for d in comp_hw.lowered.layer_descs if d.w_dtype in (int(DType.INT4), int(DType.UINT4))]
        self.assertEqual(len(w4_descs), 6)
        self.assertTrue(all(d.flags & int(LayerFlags.HW_ACCELERATED) for d in w4_descs))
        self.assertTrue(any(d.flags & int(LayerFlags.FUSED_LUT) for d in w4_descs))
        w4_fb_descs = [d for d in comp_fb.lowered.layer_descs if d.w_dtype in (int(DType.INT4), int(DType.UINT4))]
        self.assertEqual(len(w4_fb_descs), 6)
        self.assertTrue(all((d.flags & int(LayerFlags.HW_ACCELERATED)) == 0 for d in w4_fb_descs))

    # ----------------------------------------------------------------------------------------------
    # Test 6 (Arch 4) — Multi-Scale `U-Net / YOLO` Neck (`CNN+LOWBIT = 0x0B`, `W4A8` `ConvTranspose2D`)
    # ----------------------------------------------------------------------------------------------
    def test_06_arch4_multiscale_unet_yolo_neck_w4_convtranspose_vivado_xsim(self):
        """Arch 4 (`CNN+LOWBIT=0x0B`): `W4A8` `ConvTranspose2D` (s=2 & s=1 & grouped) + `ResizeNearest` + `Concat` + `Pad` + `Slice`."""
        model     = _build_arch4_unet_yolo_neck_onnx(seed=8404)
        cfg_cnnlb = HardwareConfig(features="CNN+LOWBIT")
        cfg_cnn   = HardwareConfig(features="CNN")
        runner    = self._get_xsim_cnn_lb_runner()

        comp_hw, comp_fb = self._verify_arch_5_distributions(
            "Arch4(UNet-YOLO-Neck-W4)",
            model,
            (1, 32, 12, 12),
            is_nchw_img=True,
            cfg_hw=cfg_cnnlb,
            cfg_fb=cfg_cnn,
            cfg_reject=cfg_cnn,
            xsim_runner=runner,
            seed=604,
            min_cos=0.95,
        )
        self.assertEqual(comp_hw.header.required_features, HWFeature.CNN | HWFeature.LOWBIT)
        self.assertEqual(int(comp_fb.header.required_features & ~HWFeature.CNN), 0)
        self.assertIn(HWFeature.POINTWISE, comp_fb.header.required_features)

        descs = comp_hw.lowered.layer_descs
        # Confirm `s=2` `W4A8` `ConvTranspose` lowered to `HW_ACCELERATED` `W4A8` `CONV2D` + `SUBFLAG_DECONV_INTERLEAVE`,
        # `s=1` `W4A8` `ConvTranspose` lowered to flipped `HW_ACCELERATED` `W4A8` `SPATIAL_IM2COL` `CONV2D`,
        # and `Slice` / `Pad` / `ResizeNearest` / `Concat` all executed via `HW_ACCELERATED` 2D DMA!
        self.assertTrue(any(d.op_type == int(OpType.CONV_TRANSPOSE2D) and (d.reserved5 & SUBFLAG_DECONV_INTERLEAVE) for d in descs))
        for dma_op in (OpType.SLICE, OpType.PAD, OpType.RESIZE_NEAREST, OpType.CONCAT):
            op_ds = [d for d in descs if d.op_type == int(dma_op)]
            self.assertGreater(len(op_ds), 0, dma_op.name)
            self.assertTrue(all(d.flags & int(LayerFlags.HW_ACCELERATED) for d in op_ds), dma_op.name)

        # Also exercise direct fallback `group=2` `W4A8` `ConvTranspose` (`INT4` & `UINT4` `GROUP_QUANT` `gsz=16`):
        rng_g = np.random.default_rng(8499)
        for is_u4, gsz in [(False, 0), (True, 16)]:
            gnodes, ginits = [], []
            gx = _append_qdq(gnodes, ginits, "X", "gx", 0.04, -2, TensorProto.INT8)
            gw = _add_conv_or_deconv_w_dq(
                gnodes, ginits, rng_g, "gdc", (32, 8, 3, 3),
                w_bits=4, is_uint=is_u4, group_size=gsz, asym_w_zp=True, is_deconv_iohw=True,
            )
            gnodes.append(helper.make_node("ConvTranspose", [gx, gw], ["gy_raw"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], group=2))
            gy = _append_qdq(gnodes, ginits, "gy_raw", "gy", 0.06, 0, TensorProto.INT8)
            gnodes.append(helper.make_node("Identity", [gy], ["Y"]))
            gm = helper.make_model(
                helper.make_graph(
                    gnodes, f"grp_deconv_w4_u{int(is_u4)}_g{gsz}",
                    [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 32, 6, 6])],
                    [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 16, 6, 6])],
                    ginits,
                ),
                opset_imports=[helper.make_opsetid("", 21)],
                ir_version=10,
            )
            gc_pkg = compile_onnx_to_package(gm, hw_config=cfg_cnnlb)
            self.assertEqual(gc_pkg.lowered.layer_descs[0].op_type, int(OpType.CONV_TRANSPOSE2D))
            gx_fp = rng_g.uniform(-1.0, 1.0, size=(1, 32, 6, 6)).astype(np.float32)
            gq_in = quantize_input_nchw_to_nhwc(gx_fp, gc_pkg.graph_ir.input_scale, gc_pkg.graph_ir.input_zp, DType.INT8)
            _, genv = evaluate_graph_ir(gc_pkg.graph_ir, gx_fp, return_intermediates=True)
            gy_ir = genv[gc_pkg.graph_ir.output_name].reshape(-1)
            gy_emu = GoldenTileEmulator(gc_pkg.pkg_bytes, hw_config=cfg_cnnlb).run(gq_in).reshape(-1)
            gy_c, _ = self._run_c_pkg(cfg_cnnlb, gc_pkg.pkg_bytes, gq_in, gc_pkg.header.output_bytes, np.int8)
            np.testing.assert_array_equal(gy_emu, gy_ir)
            np.testing.assert_array_equal(gy_c,   gy_ir)


if __name__ == "__main__":
    unittest.main()




