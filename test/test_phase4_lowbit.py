#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 4 Verification Suite: FEAT_LOWBIT (`0x08` / `W4A8` 128 MAC/cycle, `GROUP_QUANT` & Hybrid ViT)."""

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
import onnxruntime as ort

from migen import *
from migen.fhdl import verilog
from litedram.common import LiteDRAMNativePort

from litexnn.common import (
    LITEXNN_ALIGN_BYTES,
    LOWBIT_GROUP_SIZES,
    ChannelEpilogue,
    DType,
    HWFeature,
    HWOpMode,
    HardwareConfig,
    LayerFlags,
    OpType,
    PackageHeader,
    QuantScheme,
    align_up,
    is_w4_double_k,
    pack_int4_nibbles,
    pack_weights_w4_to_tiles,
    w4_ntile_weight_bytes,
)
from litexnn.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
    dequantize_output,
    evaluate_graph_ir,
    export_golden_tile_vectors,
    extract_onnx_qdq_graph,
    quantize_input_nchw_to_nhwc,
    quantize_input_sequence,
)
from litexnn.core import TileEngine, WeightUnpacker
from litexnn.software import get_host_sources, get_include_dir, get_src_dir
from test.test_dma_u5 import _EngineWithDMA, make_litedram_native_model
from test.test_phase1_pointwise import CTileDesc, LITEXNN_ERR_HAL_CFG
from test.test_phase1_verify import (
    _VIVADO_BIN,
    _XSimEngineDMAHarness,
    pack_flags_word,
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


# Helper Utilities & Vivado `xsim` Co-Simulation Bridge --------------------------------------------

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom < 1e-12:
        return 1.0
    return float(np.dot(af, bf) / denom)


def _run_ort_disable_all(model_proto: onnx.ModelProto, feeds: dict[str, np.ndarray]) -> np.ndarray:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(model_proto.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
    return sess.run(None, feeds)[0]


def _make_qdq_scalar_inits(prefix: str, scale: float, zp: int, dt: int = TensorProto.INT8) -> list[onnx.TensorProto]:
    np_zp_dt = np.uint8 if dt == TensorProto.UINT8 else np.int8
    return [
        numpy_helper.from_array(np.array(scale, dtype=np.float32), f"{prefix}_sc"),
        numpy_helper.from_array(np.array(zp, dtype=np_zp_dt), f"{prefix}_zp"),
    ]


def _append_qdq(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    src_fp: str,
    prefix: str,
    scale: float,
    zp: int = 0,
    dt: int = TensorProto.INT8,
) -> str:
    inits.extend(_make_qdq_scalar_inits(prefix, scale, zp, dt))
    q_name = f"{prefix}_q"
    dq_name = f"{prefix}_dq"
    nodes.append(helper.make_node("QuantizeLinear", [src_fp, f"{prefix}_sc", f"{prefix}_zp"], [q_name], name=f"{prefix}_ql"))
    nodes.append(helper.make_node("DequantizeLinear", [q_name, f"{prefix}_sc", f"{prefix}_zp"], [dq_name], name=f"{prefix}_dql"))
    return dq_name


class _XSimPhase4BatchRunner:
    """Reusable Vivado `xsim` snapshot runner for `TileEngine(FULL) + TensorDMA` & feature gates."""

    ADDR_WIDTH = 16  # 65,536 x 128b = 1 MiB simulated DRAM
    MAX_WORDS  = 1 << ADDR_WIDTH
    MAX_JOBS   = 4096

    def __init__(
        self,
        work_dir: Path,
        tag: str,
        cfg: HardwareConfig,
        gate_cfgs: list[tuple[str, HardwareConfig]] | None = None,
    ):
        self.tag = tag
        self.cfg = cfg
        self.sim_dir = work_dir / f"xsim_{tag}"
        self.sim_dir.mkdir(parents=True, exist_ok=True)
        self.last_batch_cycles = 0
        self.last_batch_stalls = 0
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
        for g_tag, g_cfg in (gate_cfgs or []):
            g_mod = f"xsim_gate_{g_tag}"
            g_dut = _XSimEngineDMAHarness(g_cfg, addr_width=self.ADDR_WIDTH, fifo_depth=16)
            g_v = self.sim_dir / f"{g_mod}.v"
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
        .cfg_in_stride(16), .cfg_out_stride(16), .cfg_k_len(16), .cfg_quant(0),
        .cfg_in2_base(0), .cfg_in2_stride(16), .cfg_spatial(32'h00100001), .cfg_window(0), .cfg_pad_zp(0), .cfg_tile_coord(0),
        .sts_busy(g_{g_tag}_busy), .sts_done(g_{g_tag}_done), .sts_dma_err(g_{g_tag}_derr), .sts_cfg_err(g_{g_tag}_cerr),
        .sts_feat_mask(g_{g_tag}_fm), .sts_cycles(g_{g_tag}_cy), .sts_stalls(g_{g_tag}_st),
        .rd_cmd_valid(), .rd_cmd_ready(1'b1), .rd_cmd_addr(), .rd_rdata_valid(1'b0), .rd_rdata_data(128'd0),
        .wr_cmd_valid(), .wr_cmd_ready(1'b1), .wr_cmd_addr(), .wr_wdata_valid(), .wr_wdata_ready(1'b1), .wr_wdata_we(), .wr_wdata_data()
    );""")
            bad_flags = [
                pack_flags_word(op_mode=int(HWOpMode.GEMM), w_dtype=int(DType.INT4)),
                pack_flags_word(op_mode=int(HWOpMode.GEMM), w_dtype=int(DType.UINT4)),
                pack_flags_word(op_mode=int(HWOpMode.GEMM), w_dtype=int(DType.INT8)) | (1 << 30),  # GEMM + modifier_flag=1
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
    input  wire         ideal_mode,
    input  wire [31:0]  seed_in,
    input  wire         rd_cmd_valid, output wire rd_cmd_ready, input wire [{self.ADDR_WIDTH - 1}:0] rd_cmd_addr,
    output reg          rd_rdata_valid, output reg [127:0] rd_rdata_data,
    input  wire         wr_cmd_valid, output wire wr_cmd_ready, input wire [{self.ADDR_WIDTH - 1}:0] wr_cmd_addr,
    input  wire         wr_wdata_valid, output wire wr_wdata_ready, input wire [15:0] wr_wdata_we, input wire [127:0] wr_wdata_data
);
    reg [127:0] mem [0:{self.MAX_WORDS - 1}];
    reg [31:0]  lfsr = 32'hCAFE_2026;
    reg [{self.ADDR_WIDTH - 1}:0] rd_q [0:63];
    reg [3:0]   rd_l [0:63];
    integer     rh = 0, rt = 0, rc = 0;
    reg [{self.ADDR_WIDTH - 1}:0] wr_q [0:63];
    integer     wh = 0, wt = 0, wc = 0, k;

    assign rd_cmd_ready   = (!rst) && (rc < 60) && (ideal_mode || (lfsr[0] | lfsr[2] | lfsr[11]));
    assign wr_cmd_ready   = (!rst) && (wc < 60) && (ideal_mode || (lfsr[1] | lfsr[4] | lfsr[12]));
    assign wr_wdata_ready = (!rst) && (wc > 0)  && (ideal_mode || (lfsr[3] | lfsr[5] | lfsr[13]));

    always @(posedge clk) begin
        if (rst) begin
            rd_rdata_valid <= 0;
            rd_rdata_data  <= 0;
            lfsr           <= (seed_in != 32'd0) ? seed_in : 32'hCAFE_2026;
            rh <= 0; rt <= 0; rc <= 0; wh <= 0; wt <= 0; wc <= 0;
        end else begin
            lfsr <= {{lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]}};
            rd_rdata_valid <= 0;
            for (k = 0; k < rc; k = k + 1)
                if (rd_l[(rh + k) % 64] > 0) rd_l[(rh + k) % 64] <= rd_l[(rh + k) % 64] - 1'b1;
            if (rc > 0 && rd_l[rh] == 0 && (ideal_mode || (lfsr[6] | lfsr[7] | lfsr[14]))) begin
                rd_rdata_valid <= 1'b1;
                rd_rdata_data  <= mem[rd_q[rh]];
                rh <= (rh + 1) % 64;
                rc <= rc - 1 + ((rd_cmd_valid && rd_cmd_ready) ? 1 : 0);
            end else if (rd_cmd_valid && rd_cmd_ready) begin
                rc <= rc + 1;
            end
            if (rd_cmd_valid && rd_cmd_ready) begin
                rd_q[rt] <= rd_cmd_addr;
                rd_l[rt] <= ideal_mode ? 4'd0 : (4'd1 + lfsr[9:8]);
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

    reg [31:0] sim_cfg [0:4];
    reg [31:0] jobs_flat [0:{self.MAX_JOBS * 15 - 1}];
    reg [31:0] seed_reg = 32'hCAFE_2026;
    reg        ideal_reg = 0;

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
        .clk(sys_clk), .rst(sys_rst), .ideal_mode(ideal_reg), .seed_in(seed_reg),
        .rd_cmd_valid(rc_v), .rd_cmd_ready(rc_r), .rd_cmd_addr(rc_a), .rd_rdata_valid(rd_v), .rd_rdata_data(rd_d),
        .wr_cmd_valid(wc_v), .wr_cmd_ready(wc_r), .wr_cmd_addr(wc_a), .wr_wdata_valid(wd_v), .wr_wdata_ready(wd_r), .wr_wdata_we(wd_we), .wr_wdata_data(wd_d)
    );
{"".join(gate_decls)}

    integer n_jobs, end_word, run_gates, j, base_i, t;
    longint unsigned tot_cy = 0, tot_st = 0;

    initial begin
        $readmemh("sim_cfg.hex", sim_cfg);
        n_jobs    = sim_cfg[0];
        end_word  = sim_cfg[1];
        seed_reg  = sim_cfg[2];
        run_gates = sim_cfg[3];
        ideal_reg = (sim_cfg[4] != 32'd0);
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
            while (!(c_done && !c_busy) && t < 1500000) begin
                @(posedge sys_clk);
                t = t + 1;
            end
            if (!c_done || c_busy || c_derr || c_cerr) begin
                $display("XSIM_JOB_FAIL idx=%0d done=%b busy=%b derr=%b cerr=%b t=%0d fl=0x%08x",
                         j, c_done, c_busy, c_derr, c_cerr, t, c_fl);
                $fatal(1);
            end
            tot_cy = tot_cy + c_cy;
            tot_st = tot_st + c_st;
        end

        $writememh("mem_out.hex", u_dram.mem, 0, end_word);
        $display("XSIM_BATCH_OK jobs=%0d cy=%0d st=%0d", n_jobs, tot_cy, tot_st);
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
    ) -> bytearray:
        if len(jobs) > self.MAX_JOBS:
            raise ValueError(f"Job count {len(jobs)} exceeds MAX_JOBS={self.MAX_JOBS}.")
        total_bytes = align_up(max(16, len(mem_init)), 16)
        n_words     = total_bytes // 16
        padded      = bytearray(total_bytes)
        padded[:len(mem_init)] = mem_init

        (self.sim_dir / "sim_cfg.hex").write_text(
            f"{len(jobs):08x}\n{n_words - 1:08x}\n{seed & 0xFFFFFFFF:08x}\n"
            f"{1 if run_gates else 0:08x}\n{1 if ideal_dram else 0:08x}\n",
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

        m_cy = re.search(r"XSIM_BATCH_OK jobs=(\d+) cy=(\d+) st=(\d+)", proc.stdout)
        if m_cy:
            self.last_batch_cycles = int(m_cy.group(2))
            self.last_batch_stalls = int(m_cy.group(3))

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
    bridge_c = work_dir / "xsim_hal_bridge_p4.c"
    bridge_so = work_dir / "liblitexnn_p4_xsim.so"
    bridge_c.write_text(r"""
#include <stddef.h>
#include <stdint.h>
#include "litexnn_hal.h"

typedef void (*litexnn_xsim_flush_fn)(void);

static uint32_t              g_csr[32];
static uintptr_t             g_dram_base = 0u;
static uint32_t              g_jobs[4096 * 15];
static uint32_t              g_job_cnt   = 0u;
static litexnn_xsim_flush_fn g_flush_cb  = NULL;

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
    if ((v & LITEXNN_CTRL_START) != 0u && g_job_cnt < 4096u) {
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

#define litexnn_hal_sync_for_cpu litexnn_hal_sync_for_cpu_inner
#include "litexnn_hal_litex.c"
#undef litexnn_hal_sync_for_cpu

void litexnn_hal_sync_for_cpu(const void *addr, uint32_t bytes)
{
    litexnn_hal_sync_for_cpu_inner(addr, bytes);
    if (g_job_cnt > 0u && g_flush_cb != NULL) {
        g_flush_cb();
    }
}

void xsim_bridge_configure(
    uintptr_t dram_base,
    uint32_t caps0,
    uint32_t caps1,
    uint32_t dtype_mask,
    uint32_t feature_mask,
    litexnn_xsim_flush_fn cb)
{
    g_dram_base = dram_base;
    g_csr[0]    = caps0;
    g_csr[1]    = caps1;
    g_csr[2]    = dtype_mask;
    g_csr[4]    = LITEXNN_STATUS_DONE;
    g_csr[16]   = feature_mask;
    g_job_cnt   = 0u;
    g_flush_cb  = cb;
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
        ctypes.POINTER(CContext), ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t
    ]
    lib.litexnn_init.restype = ctypes.c_int
    lib.litexnn_run.argtypes = [ctypes.POINTER(CContext), ctypes.c_void_p, ctypes.c_void_p]
    lib.litexnn_run.restype = ctypes.c_int
    lib.litexnn_set_max_k_chunk.argtypes = [ctypes.POINTER(CContext), ctypes.c_uint32]
    lib.litexnn_set_max_k_chunk.restype = None
    lib.xsim_bridge_pop_jobs.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    lib.xsim_bridge_pop_jobs.restype = ctypes.c_uint32
    return lib


def _run_full_pkg_on_vivado_xsim(
    xsim_lib: ctypes.CDLL,
    runner: _XSimPhase4BatchRunner,
    pkg_bytes: bytes,
    q_in: np.ndarray,
    out_bytes: int,
    out_np_dtype: np.dtype,
    seed: int = 0x20261205,
    caps_cfg: HardwareConfig | None = None,
    ideal_dram: bool = False,
    run_gates: bool = False,
    max_k_chunk: int = 0,
) -> tuple[np.ndarray, int, int, int]:
    """Execute a compiled `litexnn_pkg.bin` end-to-end on Vivado `xsim`, returning `(out, tiles, cyc, stalls)`."""
    hdr = PackageHeader.unpack(pkg_bytes)
    pkg_off   = 0
    arena_off = align_up(len(pkg_bytes) + 256, 256)
    in_off    = align_up(arena_off + hdr.arena_bytes + 256, 64)
    out_off   = align_up(in_off + align_up(q_in.nbytes, 64) + 64, 64)
    tot_bytes = align_up(out_off + align_up(out_bytes, 64) + 64, 64)

    dram = AlignedBuffer(tot_bytes)
    ctypes.memmove(dram.addr + pkg_off, pkg_bytes, len(pkg_bytes))
    in_raw = np.ascontiguousarray(q_in).tobytes()
    ctypes.memmove(dram.addr + in_off, in_raw, len(in_raw))

    words_buf = (ctypes.c_uint32 * (runner.MAX_JOBS * 15))()
    dispatched_tiles = 0
    total_xsim_cycles = 0
    total_xsim_stalls = 0
    pending_gates = run_gates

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
        )
        pending_gates = False
        total_xsim_cycles += runner.last_batch_cycles
        total_xsim_stalls += runner.last_batch_stalls
        ctypes.memmove(dram.addr, bytes(new_img[:tot_bytes]), tot_bytes)

    cfg = caps_cfg if caps_cfg is not None else runner.cfg
    xsim_lib.xsim_bridge_configure.argtypes = [
        ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
    ]
    xsim_lib.xsim_bridge_configure.restype = None
    xsim_lib.xsim_bridge_configure(
        dram.addr,
        cfg.hw_caps_word0,
        cfg.hw_caps_word1,
        cfg.dtype_mask,
        cfg.feature_mask,
        ctypes.cast(_flush_cb, ctypes.c_void_p),
    )

    ctx = CContext()
    rc = xsim_lib.litexnn_init(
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
    out_raw = dram.read_bytes(out_bytes, out_off)
    return np.frombuffer(out_raw, dtype=out_np_dtype).copy(), dispatched_tiles, total_xsim_cycles, total_xsim_stalls


# Synthetic ONNX Model Builders (W4A8 Opset 21 DQ, MatMulNBits, Decomposed & Hybrid ViT) ------------

def _build_gemm_w4_or_w8_onnx(
    m_rows: int,
    k_cols: int,
    n_cols: int,
    w_nk_fp32: np.ndarray,
    b_n_fp32: np.ndarray | None,
    in_scale: float,
    out_scale: float,
    w_bits: int = 4,
    is_uint: bool = False,
    group_size: int = 0,
    asym_w_zp: bool = False,
    act_op: str | None = None,
) -> onnx.ModelProto:
    """Build an Opset 21 QDQ `MatMul [+ Add] [+ Act]` ONNX model with W4 (`INT4`/`UINT4`) or W8 weights."""
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []

    x_dq = _append_qdq(nodes, inits, "X", "x_in", in_scale, 0, TensorProto.INT8)
    w_kn_fp = np.ascontiguousarray(w_nk_fp32.T, dtype=np.float32)  # [K, N]

    if w_bits == 4:
        tp_dt = TensorProto.UINT4 if is_uint else TensorProto.INT4
        if group_size > 0:
            n_grps = (k_cols + group_size - 1) // group_size
            sc_gn = np.zeros((n_grps, n_cols), dtype=np.float32)
            zp_gn = np.zeros((n_grps, n_cols), dtype=(np.uint8 if is_uint else np.int8))
            w_kn_q = np.zeros((k_cols, n_cols), dtype=(np.uint8 if is_uint else np.int8))
            for g in range(n_grps):
                k0, k1 = g * group_size, min(k_cols, (g + 1) * group_size)
                blk = w_kn_fp[k0:k1, :]
                if is_uint:
                    if asym_w_zp:
                        lo = np.minimum(0.0, blk.min(axis=0))
                        hi = np.maximum(1e-4, blk.max(axis=0))
                        sc = np.maximum((hi - lo) / 15.0, 1e-5).astype(np.float32)
                        zp = np.clip(np.rint(-lo / sc), 0, 15).astype(np.uint8)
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
                    else:
                        sc = np.maximum(np.max(np.abs(blk), axis=0) / 7.0, 1e-5).astype(np.float32)
                        zp = np.zeros((n_cols,), dtype=np.int8)
                    q_blk = np.clip(np.rint(blk / sc[None, :]) + zp[None, :], -8, 7).astype(np.int8)
                sc_gn[g] = sc
                zp_gn[g] = zp
                w_kn_q[k0:k1] = q_blk

            inits.extend([
                helper.make_tensor("w_q", tp_dt, [k_cols, n_cols], w_kn_q.flatten().tolist()),
                numpy_helper.from_array(sc_gn, "w_sc"),
                helper.make_tensor("w_zp", tp_dt, [n_grps, n_cols], zp_gn.flatten().tolist()),
            ])
            nodes.append(helper.make_node("DequantizeLinear", ["w_q", "w_sc", "w_zp"], ["w_dq"], axis=0, block_size=group_size))
        else:
            if is_uint:
                if asym_w_zp:
                    lo = np.minimum(0.0, w_kn_fp.min(axis=0))
                    hi = np.maximum(1e-4, w_kn_fp.max(axis=0))
                    sc_n = np.maximum((hi - lo) / 15.0, 1e-5).astype(np.float32)
                    zp_n = np.clip(np.rint(-lo / sc_n), 0, 15).astype(np.uint8)
                else:
                    sc_n = np.maximum(np.max(np.abs(w_kn_fp), axis=0) / 7.0, 1e-5).astype(np.float32)
                    zp_n = np.full((n_cols,), 8, dtype=np.uint8)
                w_kn_q = np.clip(np.rint(w_kn_fp / sc_n[None, :]) + zp_n[None, :], 0, 15).astype(np.uint8)
            else:
                if asym_w_zp:
                    lo = np.minimum(-1e-4, w_kn_fp.min(axis=0))
                    hi = np.maximum(1e-4, w_kn_fp.max(axis=0))
                    sc_n = np.maximum((hi - lo) / 15.0, 1e-5).astype(np.float32)
                    zp_n = np.clip(np.rint(-lo / sc_n) - 8, -8, 7).astype(np.int8)
                else:
                    sc_n = np.maximum(np.max(np.abs(w_kn_fp), axis=0) / 7.0, 1e-5).astype(np.float32)
                    zp_n = np.zeros((n_cols,), dtype=np.int8)
                w_kn_q = np.clip(np.rint(w_kn_fp / sc_n[None, :]) + zp_n[None, :], -8, 7).astype(np.int8)

            inits.extend([
                helper.make_tensor("w_q", tp_dt, [k_cols, n_cols], w_kn_q.flatten().tolist()),
                numpy_helper.from_array(sc_n, "w_sc"),
                helper.make_tensor("w_zp", tp_dt, [n_cols], zp_n.flatten().tolist()),
            ])
            nodes.append(helper.make_node("DequantizeLinear", ["w_q", "w_sc", "w_zp"], ["w_dq"], axis=1))
    else:
        sc_n = np.maximum(np.max(np.abs(w_kn_fp), axis=0) / 127.0, 1e-5).astype(np.float32)
        zp_n = np.zeros((n_cols,), dtype=np.int8)
        w_kn_q = np.clip(np.rint(w_kn_fp / sc_n[None, :]), -127, 127).astype(np.int8)
        inits.extend([
            numpy_helper.from_array(w_kn_q, "w_q"),
            numpy_helper.from_array(sc_n, "w_sc"),
            numpy_helper.from_array(zp_n, "w_zp"),
        ])
        nodes.append(helper.make_node("DequantizeLinear", ["w_q", "w_sc", "w_zp"], ["w_dq"], axis=1))

    nodes.append(helper.make_node("MatMul", [x_dq, "w_dq"], ["mm_raw"], name="mm"))
    cur = "mm_raw"
    if b_n_fp32 is not None:
        inits.append(numpy_helper.from_array(b_n_fp32.astype(np.float32), "b_fp"))
        nodes.append(helper.make_node("Add", [cur, "b_fp"], ["mm_bias"], name="mm_add"))
        cur = "mm_bias"

    if act_op is not None:
        q_mid = _append_qdq(nodes, inits, cur, "pre_act", out_scale, 0, TensorProto.INT8)
        nodes.append(helper.make_node(act_op, [q_mid], ["act_fp"], name=f"act_{act_op.lower()}"))
        cur = "act_fp"

    y_dq = _append_qdq(nodes, inits, cur, "y_out", out_scale, 0, TensorProto.INT8)
    nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))

    graph = helper.make_graph(
        nodes,
        f"gemm_w{w_bits}",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, m_rows, k_cols])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, m_rows, n_cols])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def _build_conv_w4_or_w8_onnx(
    in_h: int,
    in_w: int,
    in_c: int,
    out_c: int,
    kh: int,
    kw: int,
    w_oihw_fp32: np.ndarray,
    b_fp32: np.ndarray | None,
    in_scale: float,
    out_scale: float,
    w_bits: int = 4,
    is_uint: bool = False,
    group_size: int = 0,
    conv_groups: int = 1,
    pads: tuple[int, int, int, int] = (1, 1, 1, 1),
) -> onnx.ModelProto:
    """Build an Opset 21 QDQ `Conv` ONNX model with W4 (`INT4`/`UINT4`, Per-Channel or `block_size`) or W8."""
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    x_dq = _append_qdq(nodes, inits, "X", "x_in", in_scale, 0, TensorProto.INT8)

    w_ic = in_c // conv_groups
    if w_bits == 4:
        tp_dt = TensorProto.UINT4 if is_uint else TensorProto.INT4
        if group_size > 0:
            n_blk_ic = w_ic // group_size
            sc_4d = np.zeros((out_c, n_blk_ic, kh, kw), dtype=np.float32)
            zp_4d = np.zeros((out_c, n_blk_ic, kh, kw), dtype=(np.uint8 if is_uint else np.int8))
            w_q = np.zeros((out_c, w_ic, kh, kw), dtype=(np.uint8 if is_uint else np.int8))
            for b in range(n_blk_ic):
                c0, c1 = b * group_size, (b + 1) * group_size
                sub = w_oihw_fp32[:, c0:c1, :, :]
                if is_uint:
                    lo = np.minimum(0.0, sub.min(axis=1))
                    hi = np.maximum(1e-4, sub.max(axis=1))
                    sc = np.maximum((hi - lo) / 15.0, 1e-5).astype(np.float32)
                    zp = np.clip(np.rint(-lo / sc), 0, 15).astype(np.uint8)
                    q_sub = np.clip(np.rint(sub / sc[:, None, :, :]) + zp[:, None, :, :], 0, 15).astype(np.uint8)
                else:
                    sc = np.maximum(np.max(np.abs(sub), axis=1) / 7.0, 1e-5).astype(np.float32)
                    zp = np.zeros((out_c, kh, kw), dtype=np.int8)
                    q_sub = np.clip(np.rint(sub / sc[:, None, :, :]), -8, 7).astype(np.int8)
                sc_4d[:, b, :, :] = sc
                zp_4d[:, b, :, :] = zp
                w_q[:, c0:c1, :, :] = q_sub
            inits.extend([
                helper.make_tensor("w_q", tp_dt, [out_c, w_ic, kh, kw], w_q.flatten().tolist()),
                numpy_helper.from_array(sc_4d, "w_sc"),
                helper.make_tensor("w_zp", tp_dt, [out_c, n_blk_ic, kh, kw], zp_4d.flatten().tolist()),
            ])
            nodes.append(helper.make_node("DequantizeLinear", ["w_q", "w_sc", "w_zp"], ["w_dq"], axis=1, block_size=group_size))
        else:
            flat_oc = w_oihw_fp32.reshape(out_c, -1)
            if is_uint:
                lo = np.minimum(0.0, flat_oc.min(axis=1))
                hi = np.maximum(1e-4, flat_oc.max(axis=1))
                sc_1d = np.maximum((hi - lo) / 15.0, 1e-5).astype(np.float32)
                zp_1d = np.clip(np.rint(-lo / sc_1d), 0, 15).astype(np.uint8)
                w_q = np.clip(np.rint(w_oihw_fp32 / sc_1d[:, None, None, None]) + zp_1d[:, None, None, None], 0, 15).astype(np.uint8)
            else:
                sc_1d = np.maximum(np.max(np.abs(flat_oc), axis=1) / 7.0, 1e-5).astype(np.float32)
                zp_1d = np.zeros((out_c,), dtype=np.int8)
                w_q = np.clip(np.rint(w_oihw_fp32 / sc_1d[:, None, None, None]), -8, 7).astype(np.int8)
            inits.extend([
                helper.make_tensor("w_q", tp_dt, [out_c, w_ic, kh, kw], w_q.flatten().tolist()),
                numpy_helper.from_array(sc_1d, "w_sc"),
                helper.make_tensor("w_zp", tp_dt, [out_c], zp_1d.flatten().tolist()),
            ])
            nodes.append(helper.make_node("DequantizeLinear", ["w_q", "w_sc", "w_zp"], ["w_dq"], axis=0))
    else:
        flat_oc = w_oihw_fp32.reshape(out_c, -1)
        sc_1d = np.maximum(np.max(np.abs(flat_oc), axis=1) / 127.0, 1e-5).astype(np.float32)
        zp_1d = np.zeros((out_c,), dtype=np.int8)
        w_q = np.clip(np.rint(w_oihw_fp32 / sc_1d[:, None, None, None]), -127, 127).astype(np.int8)
        inits.extend([
            numpy_helper.from_array(w_q, "w_q"),
            numpy_helper.from_array(sc_1d, "w_sc"),
            numpy_helper.from_array(zp_1d, "w_zp"),
        ])
        nodes.append(helper.make_node("DequantizeLinear", ["w_q", "w_sc", "w_zp"], ["w_dq"], axis=0))

    conv_inputs = [x_dq, "w_dq"]
    if b_fp32 is not None:
        inits.append(numpy_helper.from_array(b_fp32.astype(np.float32), "b_fp"))
        conv_inputs.append("b_fp")
    nodes.append(helper.make_node(
        "Conv", conv_inputs, ["conv_raw"],
        kernel_shape=[kh, kw], strides=[1, 1], pads=list(pads), group=conv_groups, name="conv0",
    ))
    out_h = in_h + pads[0] + pads[2] - kh + 1
    out_w = in_w + pads[1] + pads[3] - kw + 1
    y_dq = _append_qdq(nodes, inits, "conv_raw", "y_out", out_scale, 0, TensorProto.INT8)
    nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))

    graph = helper.make_graph(
        nodes,
        f"conv_w{w_bits}",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, in_c, in_h, in_w])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, out_c, out_h, out_w])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def _build_matmul_nbits_onnx(
    seq_len: int,
    k_cols: int,
    n_cols: int,
    block_size: int,
    with_explicit_zp: bool,
    with_bias_input: bool,
    act_op: str | None,
    seed: int,
) -> onnx.ModelProto:
    """Build a `com.microsoft::MatMulNBits` (`bits=4`) ONNX model."""
    rng = np.random.default_rng(seed)
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []

    x_dq = _append_qdq(nodes, inits, "X", "x_in", 0.045, -3, TensorProto.INT8)
    n_blocks = (k_cols + block_size - 1) // block_size
    w_pad_k = n_blocks * block_size
    w_u4_pad = np.full((n_cols, w_pad_k), 8, dtype=np.uint8)
    w_u4_pad[:, :k_cols] = rng.integers(0, 16, size=(n_cols, k_cols), dtype=np.uint8)
    b_packed = pack_int4_nibbles(w_u4_pad.reshape(n_cols, n_blocks, block_size), is_uint4=True)
    scales = rng.uniform(0.008, 0.045, size=(n_cols, n_blocks)).astype(np.float32)

    inits.append(numpy_helper.from_array(b_packed, "B_packed"))
    inits.append(numpy_helper.from_array(scales, "B_scales"))

    mm_inputs = [x_dq, "B_packed", "B_scales"]
    if with_explicit_zp:
        zp_u4 = rng.integers(3, 13, size=(n_cols, n_blocks), dtype=np.uint8)
        if k_cols < w_pad_k:
            w_u4_pad[:, k_cols:] = zp_u4[:, -1:]
            inits[2] = numpy_helper.from_array(
                pack_int4_nibbles(w_u4_pad.reshape(n_cols, n_blocks, block_size), is_uint4=True),
                "B_packed",
            )
        zp_packed = pack_int4_nibbles(zp_u4, is_uint4=True)
        inits.append(numpy_helper.from_array(zp_packed, "B_zp"))
        mm_inputs.append("B_zp")
    elif with_bias_input:
        mm_inputs.append("")

    bias_fp = rng.uniform(-0.25, 0.25, size=(n_cols,)).astype(np.float32)
    if with_bias_input:
        mm_inputs.append("")  # g_idx
        inits.append(numpy_helper.from_array(bias_fp, "B_bias"))
        mm_inputs.append("B_bias")

    nodes.append(helper.make_node(
        "MatMulNBits",
        mm_inputs,
        ["mm_out"],
        domain="com.microsoft",
        K=k_cols,
        N=n_cols,
        bits=4,
        block_size=block_size,
        name="mm_nbits",
    ))
    cur = "mm_out"
    if not with_bias_input:
        inits.append(numpy_helper.from_array(bias_fp, "add_bias"))
        nodes.append(helper.make_node("Add", [cur, "add_bias"], ["mm_biased"], name="mm_bias_add"))
        cur = "mm_biased"

    if act_op is not None:
        q_mid = _append_qdq(nodes, inits, cur, "mid_q", 0.08, 0, TensorProto.INT8)
        nodes.append(helper.make_node(act_op, [q_mid], ["act_out"], name=f"act_{act_op.lower()}"))
        cur = "act_out"

    y_dq = _append_qdq(nodes, inits, cur, "y_out", 0.075, 2, TensorProto.INT8)
    nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))

    graph = helper.make_graph(
        nodes,
        f"mmnbits_g{block_size}",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, seq_len, k_cols])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, seq_len, n_cols])],
        inits,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )
    model.ir_version = 10
    return model


def _build_decomposed_group_quant_onnx(seq_len: int, k_cols: int, n_cols: int, group_size: int, seed: int) -> onnx.ModelProto:
    """Build a decomposed `(Cast(W_q) - Cast(zp)) * scale -> Reshape([K, N]) -> MatMul` 4-bit model."""
    rng = np.random.default_rng(seed)
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []

    x_dq = _append_qdq(nodes, inits, "X", "x_in", 0.04, 128, TensorProto.UINT8)
    n_grps = k_cols // group_size
    w_q_3d = rng.integers(-8, 8, size=(n_grps, group_size, n_cols), dtype=np.int8)
    zp_3d = rng.integers(-3, 4, size=(n_grps, 1, n_cols), dtype=np.int8)
    sc_3d = rng.uniform(0.01, 0.05, size=(n_grps, 1, n_cols)).astype(np.float32)
    b_fp = rng.uniform(-0.2, 0.2, size=(n_cols,)).astype(np.float32)

    inits.extend([
        numpy_helper.from_array(w_q_3d, "w_q_3d"),
        numpy_helper.from_array(zp_3d, "w_zp_3d"),
        numpy_helper.from_array(sc_3d, "w_sc_3d"),
        numpy_helper.from_array(np.array([k_cols, n_cols], dtype=np.int64), "kn_shape"),
        numpy_helper.from_array(b_fp, "b_fp"),
    ])
    nodes.extend([
        helper.make_node("Cast", ["w_q_3d"], ["w_fp_3d"], to=TensorProto.FLOAT, name="w_cast"),
        helper.make_node("Cast", ["w_zp_3d"], ["zp_fp_3d"], to=TensorProto.FLOAT, name="zp_cast"),
        helper.make_node("Sub", ["w_fp_3d", "zp_fp_3d"], ["w_diff_3d"], name="w_sub"),
        helper.make_node("Mul", ["w_diff_3d", "w_sc_3d"], ["w_deq_3d"], name="w_mul"),
        helper.make_node("Reshape", ["w_deq_3d", "kn_shape"], ["w_kn"], name="w_rsh"),
        helper.make_node("MatMul", [x_dq, "w_kn"], ["mm_raw"], name="mm_decomp"),
        helper.make_node("Add", ["mm_raw", "b_fp"], ["mm_b"], name="mm_add"),
    ])
    y_dq = _append_qdq(nodes, inits, "mm_b", "y_out", 0.065, 125, TensorProto.UINT8)
    nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))

    graph = helper.make_graph(
        nodes,
        f"decomp_w4_g{group_size}",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, seq_len, k_cols])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, seq_len, n_cols])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def _build_hybrid_w8_w4_cnn_vit_onnx(seed: int = 202604) -> onnx.ModelProto:
    """Build a Mixed-Precision `W8A8 + W4A8` Hybrid CNN + ViT Transformer model (`FULL = 0x0F`).

    Architecture (`X: [1, 16, 8, 8]` -> `Y: [1, 16]`):
      1. `W8A8` 3x3 stem `Conv` (`16 -> 32`, stride=2, pad=1 -> `[1, 32, 4, 4]`, `SPATIAL_IM2COL`) + `Relu`
      2. `W4A8` (`INT4`, `block_size=16` `GROUP_QUANT`) 3x3 `Conv` (`32 -> 32`, pad=1, `SPATIAL_IM2COL`) + residual `Add`
      3. ViT patch `Flatten(axis=2)` -> `Transpose([0, 2, 1])` (`[1, S=16, D=32]`, zero-copy)
      4. `LayerNormalization` (`D=32`)
      5. Multi-Head Self-Attention (`H=2, head_dim=16`):
         - Q, K, V via `com.microsoft::MatMulNBits` (`UINT4`, `block_size=16`)
         - `TRANSPOSE_2D` + `BMM_DYN` (`Q @ K^T` * scale -> `Softmax` -> `Attn @ V`)
         - `W8A8` output projection `MatMul + Add` + residual `Add`
      6. `RMSNormalization` (`D=32`)
      7. `W4A8` MLP:
         - Up-proj (`32 -> 64`): Opset 21 `DequantizeLinear(INT4, block_size=16)` + `Gelu` (`FUSED_LUT`)
         - Down-proj (`64 -> 32`): Opset 21 `DequantizeLinear(UINT4, block_size=32)` + residual `Add`
      8. Token `ReduceMean(axis=1, keepdims=0)` (`[1, 32]`) + `W8A8` classifier `Gemm` (`32 -> 16`)!
    """
    rng = np.random.default_rng(seed)
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []

    x0 = _append_qdq(nodes, inits, "X", "in0", 0.035, 0, TensorProto.INT8)

    # 1. W8A8 Stem 3x3 Conv (16 -> 32, stride=2, pad=1 -> [1, 32, 4, 4]) + Relu
    w_stem_fp = (rng.standard_normal((32, 16, 3, 3)) * 0.14).astype(np.float32)
    sc_stem = np.maximum(np.max(np.abs(w_stem_fp.reshape(32, -1)), axis=1) / 127.0, 1e-4).astype(np.float32)
    w_stem_q = np.clip(np.rint(w_stem_fp / sc_stem[:, None, None, None]), -127, 127).astype(np.int8)
    b_stem = (rng.standard_normal((32,)) * 0.03).astype(np.float32)
    inits.extend([
        numpy_helper.from_array(w_stem_q, "stem_wq"),
        numpy_helper.from_array(sc_stem, "stem_wsc"),
        numpy_helper.from_array(np.zeros((32,), dtype=np.int8), "stem_wzp"),
        numpy_helper.from_array(b_stem, "stem_b"),
    ])
    nodes.append(helper.make_node("DequantizeLinear", ["stem_wq", "stem_wsc", "stem_wzp"], ["stem_wdq"], axis=0))
    nodes.append(helper.make_node(
        "Conv", [x0, "stem_wdq", "stem_b"], ["stem_raw"],
        kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], name="stem_conv_w8",
    ))
    nodes.append(helper.make_node("Relu", ["stem_raw"], ["stem_relu"], name="stem_relu"))
    x1 = _append_qdq(nodes, inits, "stem_relu", "stem_out", 0.055, 0, TensorProto.INT8)

    # 2. W4A8 INT4 GROUP_QUANT (block_size=16) 3x3 Conv (32 -> 32, pad=1 -> [1, 32, 4, 4]) + Residual Add
    w_c2_q = rng.integers(-7, 8, size=(32, 32, 3, 3), dtype=np.int8)
    sc_c2 = rng.uniform(0.012, 0.035, size=(32, 2, 3, 3)).astype(np.float32)
    zp_c2 = np.zeros((32, 2, 3, 3), dtype=np.int8)
    b_c2 = (rng.standard_normal((32,)) * 0.02).astype(np.float32)
    inits.extend([
        helper.make_tensor("c2_wq", TensorProto.INT4, [32, 32, 3, 3], w_c2_q.flatten().tolist()),
        numpy_helper.from_array(sc_c2, "c2_wsc"),
        helper.make_tensor("c2_wzp", TensorProto.INT4, [32, 2, 3, 3], zp_c2.flatten().tolist()),
        numpy_helper.from_array(b_c2, "c2_b"),
    ])
    nodes.append(helper.make_node("DequantizeLinear", ["c2_wq", "c2_wsc", "c2_wzp"], ["c2_wdq"], axis=1, block_size=16))
    nodes.append(helper.make_node(
        "Conv", [x1, "c2_wdq", "c2_b"], ["c2_raw"],
        kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], name="stage2_conv_w4",
    ))
    x2_conv = _append_qdq(nodes, inits, "c2_raw", "c2_out", 0.06, 0, TensorProto.INT8)
    nodes.append(helper.make_node("Add", [x1, x2_conv], ["res_cnn_raw"], name="cnn_res_add"))
    x_cnn = _append_qdq(nodes, inits, "res_cnn_raw", "cnn_out", 0.065, 0, TensorProto.INT8)

    # 3. Patch Flatten(axis=2) -> Transpose([0, 2, 1]) -> [1, S=16, D=32]
    nodes.append(helper.make_node("Flatten", [x_cnn], ["patches_cs"], axis=2, name="patch_flat"))
    # Wait: Flatten(axis=2) on 4D [1, 32, 4, 4] in ONNX produces 2D [1*32, 16] = [32, 16]! Use Reshape([1, 32, 16]):
    nodes.pop()
    inits.append(numpy_helper.from_array(np.array([1, 32, 16], dtype=np.int64), "sh_1_32_16"))
    nodes.append(helper.make_node("Reshape", [x_cnn, "sh_1_32_16"], ["patches_cs"], name="patch_rsh"))
    nodes.append(helper.make_node("Transpose", ["patches_cs"], ["tokens_0"], perm=[0, 2, 1], name="patch_tr"))

    # 4. LayerNorm (D=32)
    ln_g = rng.uniform(0.85, 1.15, size=(32,)).astype(np.float32)
    ln_b = rng.uniform(-0.04, 0.04, size=(32,)).astype(np.float32)
    inits.extend([numpy_helper.from_array(ln_g, "ln1_g"), numpy_helper.from_array(ln_b, "ln1_b")])
    nodes.append(helper.make_node("LayerNormalization", ["tokens_0", "ln1_g", "ln1_b"], ["ln1_raw"], axis=-1, epsilon=1e-5, name="ln1"))
    x_ln1 = _append_qdq(nodes, inits, "ln1_raw", "ln1_out", 0.045, 0, TensorProto.INT8)

    # 5. MHSA with W4A8 MatMulNBits Q/K/V (D=32, H=2, head_dim=16, block_size=16) + W8A8 Out-Proj
    inits.extend([
        numpy_helper.from_array(np.array([1, 16, 2, 16], dtype=np.int64), "mh_sh_4d"),
        numpy_helper.from_array(np.array([1, 16, 32], dtype=np.int64), "mh_sh_3d"),
        numpy_helper.from_array(np.array(1.0 / 4.0, dtype=np.float32), "mh_scale"),
    ])
    for tag in ("q", "k", "v"):
        w_u4 = rng.integers(1, 15, size=(32, 32), dtype=np.uint8)
        b_pk = pack_int4_nibbles(w_u4.reshape(32, 2, 16), is_uint4=True)
        sc_pk = rng.uniform(0.015, 0.04, size=(32, 2)).astype(np.float32)
        b_lin = rng.uniform(-0.05, 0.05, size=(32,)).astype(np.float32)
        inits.extend([
            numpy_helper.from_array(b_pk, f"mh_{tag}_B"),
            numpy_helper.from_array(sc_pk, f"mh_{tag}_sc"),
            numpy_helper.from_array(b_lin, f"mh_{tag}_b"),
        ])
        nodes.append(helper.make_node(
            "MatMulNBits", [x_ln1, f"mh_{tag}_B", f"mh_{tag}_sc", "", "", f"mh_{tag}_b"],
            [f"mh_{tag}_raw"], domain="com.microsoft", K=32, N=32, bits=4, block_size=16, name=f"mh_{tag}_w4",
        ))
        q_proj = _append_qdq(nodes, inits, f"mh_{tag}_raw", f"mh_{tag}_out", 0.06, 0, TensorProto.INT8)
        nodes.append(helper.make_node("Reshape", [q_proj, "mh_sh_4d"], [f"mh_{tag}_4d"], name=f"mh_{tag}_rsh"))

    nodes.append(helper.make_node("Transpose", ["mh_q_4d"], ["mh_q_h"], perm=[0, 2, 1, 3], name="mh_q_tr"))
    nodes.append(helper.make_node("Transpose", ["mh_v_4d"], ["mh_v_h"], perm=[0, 2, 1, 3], name="mh_v_tr"))
    nodes.append(helper.make_node("Transpose", ["mh_k_4d"], ["mh_k_h"], perm=[0, 2, 1, 3], name="mh_k_tr1"))
    nodes.append(helper.make_node("Transpose", ["mh_k_h"], ["mh_k_t"], perm=[0, 1, 3, 2], name="mh_k_tr2"))

    nodes.append(helper.make_node("MatMul", ["mh_q_h", "mh_k_t"], ["mh_qk"], name="mh_bmm_qk"))
    nodes.append(helper.make_node("Mul", ["mh_qk", "mh_scale"], ["mh_qk_sc"], name="mh_qk_mul"))
    qk_dq = _append_qdq(nodes, inits, "mh_qk_sc", "mh_qk_q", 0.08, 0, TensorProto.INT8)
    nodes.append(helper.make_node("Softmax", [qk_dq], ["mh_sm_raw"], axis=-1, name="mh_sm"))
    attn_dq = _append_qdq(nodes, inits, "mh_sm_raw", "mh_attn_q", 1.0 / 128.0, -128, TensorProto.INT8)
    nodes.append(helper.make_node("MatMul", [attn_dq, "mh_v_h"], ["mh_ctx_raw"], name="mh_bmm_av"))
    ctx_dq = _append_qdq(nodes, inits, "mh_ctx_raw", "mh_ctx_q", 0.055, 0, TensorProto.INT8)
    nodes.append(helper.make_node("Transpose", [ctx_dq], ["mh_ctx_tr"], perm=[0, 2, 1, 3], name="mh_ctx_swap"))
    nodes.append(helper.make_node("Reshape", ["mh_ctx_tr", "mh_sh_3d"], ["mh_ctx_3d"], name="mh_ctx_rsh"))

    # W8A8 Attention Output Projection + Residual Add
    w_o_fp = (rng.standard_normal((32, 32)) * 0.15).astype(np.float32)
    sc_o = np.maximum(np.max(np.abs(w_o_fp), axis=0) / 127.0, 1e-4).astype(np.float32)
    w_o_q = np.clip(np.rint(w_o_fp / sc_o[None, :]), -127, 127).astype(np.int8)
    b_o = (rng.standard_normal((32,)) * 0.03).astype(np.float32)
    inits.extend([
        numpy_helper.from_array(w_o_q, "mh_wo_q"),
        numpy_helper.from_array(sc_o, "mh_wo_sc"),
        numpy_helper.from_array(np.zeros((32,), dtype=np.int8), "mh_wo_zp"),
        numpy_helper.from_array(b_o, "mh_wo_b"),
    ])
    nodes.append(helper.make_node("DequantizeLinear", ["mh_wo_q", "mh_wo_sc", "mh_wo_zp"], ["mh_wo_dq"], axis=1))
    nodes.append(helper.make_node("MatMul", ["mh_ctx_3d", "mh_wo_dq"], ["mh_o_mm"], name="mh_out_w8"))
    nodes.append(helper.make_node("Add", ["mh_o_mm", "mh_wo_b"], ["mh_o_lin"], name="mh_out_b"))
    mh_out_dq = _append_qdq(nodes, inits, "mh_o_lin", "mh_out_q", 0.06, 0, TensorProto.INT8)
    nodes.append(helper.make_node("Add", ["tokens_0", mh_out_dq], ["res1_raw"], name="res1_add"))
    x_res1 = _append_qdq(nodes, inits, "res1_raw", "res1_q", 0.065, 0, TensorProto.INT8)

    # 6. RMSNormalization (D=32)
    rms_g = rng.uniform(0.85, 1.15, size=(32,)).astype(np.float32)
    inits.append(numpy_helper.from_array(rms_g, "rms2_g"))
    nodes.append(helper.make_node("SimplifiedLayerNormalization", [x_res1, "rms2_g"], ["rms2_raw"], axis=-1, epsilon=1e-5, name="rms2"))
    x_rms2 = _append_qdq(nodes, inits, "rms2_raw", "rms2_q", 0.05, 0, TensorProto.INT8)

    # 7. W4A8 MLP: INT4 block_size=16 Up-Proj (32->64) + Gelu (FUSED_LUT) -> UINT4 block_size=32 Down-Proj (64->32)
    fc1_wq = rng.integers(-8, 8, size=(32, 64), dtype=np.int8)
    fc1_sc = rng.uniform(0.015, 0.04, size=(2, 64)).astype(np.float32)
    fc1_zp = np.zeros((2, 64), dtype=np.int8)
    fc1_b = rng.uniform(-0.08, 0.08, size=(64,)).astype(np.float32)
    inits.extend([
        helper.make_tensor("fc1_wq", TensorProto.INT4, [32, 64], fc1_wq.flatten().tolist()),
        numpy_helper.from_array(fc1_sc, "fc1_sc"),
        helper.make_tensor("fc1_zp", TensorProto.INT4, [2, 64], fc1_zp.flatten().tolist()),
        numpy_helper.from_array(fc1_b, "fc1_b"),
    ])
    nodes.append(helper.make_node("DequantizeLinear", ["fc1_wq", "fc1_sc", "fc1_zp"], ["fc1_wdq"], axis=0, block_size=16))
    nodes.append(helper.make_node("MatMul", [x_rms2, "fc1_wdq"], ["fc1_mm"], name="mlp_up_w4"))
    nodes.append(helper.make_node("Add", ["fc1_mm", "fc1_b"], ["fc1_lin"], name="mlp_up_b"))
    fc1_pre_gelu = _append_qdq(nodes, inits, "fc1_lin", "fc1_pre", 0.075, 0, TensorProto.INT8)
    nodes.append(helper.make_node("Gelu", [fc1_pre_gelu], ["fc1_gelu_raw"], name="mlp_gelu"))
    fc1_act = _append_qdq(nodes, inits, "fc1_gelu_raw", "fc1_act", 0.065, 0, TensorProto.INT8)

    fc2_wq = rng.integers(1, 15, size=(64, 32), dtype=np.uint8)
    fc2_sc = rng.uniform(0.012, 0.035, size=(2, 32)).astype(np.float32)
    fc2_zp = rng.integers(6, 10, size=(2, 32), dtype=np.uint8)
    fc2_b = rng.uniform(-0.05, 0.05, size=(32,)).astype(np.float32)
    inits.extend([
        helper.make_tensor("fc2_wq", TensorProto.UINT4, [64, 32], fc2_wq.flatten().tolist()),
        numpy_helper.from_array(fc2_sc, "fc2_sc"),
        helper.make_tensor("fc2_zp", TensorProto.UINT4, [2, 32], fc2_zp.flatten().tolist()),
        numpy_helper.from_array(fc2_b, "fc2_b"),
    ])
    nodes.append(helper.make_node("DequantizeLinear", ["fc2_wq", "fc2_sc", "fc2_zp"], ["fc2_wdq"], axis=0, block_size=32))
    nodes.append(helper.make_node("MatMul", [fc1_act, "fc2_wdq"], ["fc2_mm"], name="mlp_dn_w4"))
    nodes.append(helper.make_node("Add", ["fc2_mm", "fc2_b"], ["fc2_lin"], name="mlp_dn_b"))
    fc2_dq = _append_qdq(nodes, inits, "fc2_lin", "fc2_q", 0.06, 0, TensorProto.INT8)
    nodes.append(helper.make_node("Add", [x_res1, fc2_dq], ["res2_raw"], name="res2_add"))
    x_res2 = _append_qdq(nodes, inits, "res2_raw", "res2_q", 0.065, 0, TensorProto.INT8)

    # 8. Token ReduceMean(axis=1) -> W8A8 Classifier Head (32 -> 16)
    inits.append(numpy_helper.from_array(np.array([1], dtype=np.int64), "pool_ax1"))
    nodes.append(helper.make_node("ReduceMean", [x_res2, "pool_ax1"], ["pooled_raw"], keepdims=0, name="tok_pool"))
    x_pool = _append_qdq(nodes, inits, "pooled_raw", "pool_q", 0.065, 0, TensorProto.INT8)

    head_w_fp = (rng.standard_normal((16, 32)) * 0.16).astype(np.float32)
    head_sc = np.maximum(np.max(np.abs(head_w_fp), axis=1) / 127.0, 1e-4).astype(np.float32)
    head_wq = np.clip(np.rint(head_w_fp / head_sc[:, None]), -127, 127).astype(np.int8)
    head_b = rng.uniform(-0.1, 0.1, size=(16,)).astype(np.float32)
    inits.extend([
        numpy_helper.from_array(head_wq, "head_wq"),
        numpy_helper.from_array(head_sc, "head_sc"),
        numpy_helper.from_array(np.zeros((16,), dtype=np.int8), "head_zp"),
        numpy_helper.from_array(head_b, "head_b"),
    ])
    nodes.append(helper.make_node("DequantizeLinear", ["head_wq", "head_sc", "head_zp"], ["head_wdq"], axis=0))
    nodes.append(helper.make_node("Gemm", [x_pool, "head_wdq", "head_b"], ["logits_raw"], transB=1, name="cls_head_w8"))
    y_dq = _append_qdq(nodes, inits, "logits_raw", "logits_q", 0.075, 0, TensorProto.INT8)
    nodes.append(helper.make_node("Identity", [y_dq], ["Y"]))

    graph = helper.make_graph(
        nodes,
        "hybrid_w8_w4_cnn_vit",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 16, 8, 8])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 16])],
        inits,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )
    model.ir_version = 10
    return model


# Phase 4 Test Suite -------------------------------------------------------------------------------

class TestPhase4LowBit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work_root = Path("/tmp/opencode/litexnn/phase4_impl")
        cls.work_root.mkdir(parents=True, exist_ok=True)
        cls._tmpdir = tempfile.TemporaryDirectory(dir=cls.work_root, prefix="unit_p4_")
        cls.work_dir = Path(cls._tmpdir.name)

        cls.so_path = cls.work_dir / "liblitexnn_p4.so"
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
            ctypes.POINTER(CContext), ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t
        ]
        cls.lib.litexnn_init.restype = ctypes.c_int
        cls.lib.litexnn_run.argtypes = [ctypes.POINTER(CContext), ctypes.c_void_p, ctypes.c_void_p]
        cls.lib.litexnn_run.restype = ctypes.c_int
        cls.lib.litexnn_set_max_k_chunk.argtypes = [ctypes.POINTER(CContext), ctypes.c_uint32]
        cls.lib.litexnn_set_max_k_chunk.restype = None
        cls.lib.litexnn_get_last_stats.argtypes = [ctypes.POINTER(CContext), ctypes.POINTER(CRunStats)]
        cls.lib.litexnn_get_last_stats.restype = None
        cls.lib.litexnn_set_layer_prof_buffer.argtypes = [
            ctypes.POINTER(CContext), ctypes.POINTER(CLayerProf), ctypes.c_uint32
        ]
        cls.lib.litexnn_set_layer_prof_buffer.restype = None
        cls.lib.litexnn_hal_sw_set_caps.argtypes = [ctypes.POINTER(CHwCaps)]
        cls.lib.litexnn_hal_sw_set_caps.restype = None
        cls.lib.litexnn_hal_sw_reset_default_caps.argtypes = []
        cls.lib.litexnn_hal_sw_reset_default_caps.restype = None
        cls.lib.litexnn_hal_run_tile.argtypes = [
            ctypes.c_uint8, ctypes.POINTER(CTileDesc),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ]
        cls.lib.litexnn_hal_run_tile.restype = ctypes.c_int

        cls.xsim_lib = _build_xsim_litex_runtime_so(cls.work_dir)
        cls._xsim_full: _XSimPhase4BatchRunner | None = None

    @classmethod
    def _get_xsim_full_runner(cls) -> _XSimPhase4BatchRunner:
        if cls._xsim_full is None:
            cls._xsim_full = _XSimPhase4BatchRunner(
                cls.work_dir,
                "full_p4",
                HardwareConfig(features="FULL"),
                gate_cfgs=[
                    ("cnn", HardwareConfig(features="CNN")),
                    ("vit", HardwareConfig(features="VIT")),
                    ("base", HardwareConfig(features="CORE_BASE")),
                ],
            )
        return cls._xsim_full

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

    def _run_c_runtime(
        self,
        pkg_bytes: bytes,
        q_in: np.ndarray,
        caps_cfg: HardwareConfig,
        out_np_dtype: np.dtype,
        max_k_chunk: int = 0,
    ) -> tuple[np.ndarray, CRunStats]:
        self._set_sw_caps(caps_cfg)
        hdr = PackageHeader.unpack(pkg_bytes)
        pkg_buf = AlignedBuffer(len(pkg_bytes))
        arena_buf = AlignedBuffer(max(64, hdr.arena_bytes))
        in_buf = AlignedBuffer(max(64, q_in.nbytes))
        out_buf = AlignedBuffer(max(64, hdr.output_bytes))

        ctypes.memmove(pkg_buf.addr, pkg_bytes, len(pkg_bytes))
        in_raw = np.ascontiguousarray(q_in).tobytes()
        ctypes.memmove(in_buf.addr, in_raw, len(in_raw))

        ctx = CContext()
        rc = self.lib.litexnn_init(
            ctypes.byref(ctx), pkg_buf.addr, len(pkg_bytes), arena_buf.addr, max(64, hdr.arena_bytes)
        )
        self.assertEqual(rc, LITEXNN_OK, f"litexnn_init failed with rc={rc} on {caps_cfg.features_expr}")
        if max_k_chunk > 0:
            self.lib.litexnn_set_max_k_chunk(ctypes.byref(ctx), int(max_k_chunk))

        rc = self.lib.litexnn_run(ctypes.byref(ctx), in_buf.addr, out_buf.addr)
        self.assertEqual(rc, LITEXNN_OK, f"litexnn_run failed with rc={rc} on {caps_cfg.features_expr}")

        stats = CRunStats()
        self.lib.litexnn_get_last_stats(ctypes.byref(ctx), ctypes.byref(stats))
        out_arr = np.frombuffer(out_buf.read_bytes(hdr.output_bytes, 0), dtype=out_np_dtype).copy()
        return out_arr, stats

    # ----------------------------------------------------------------------------------------------
    # 1. Feature Gating (`LITEXNN_ERR_HW_CAPS_MISMATCH`) & Non-`LOWBIT` CPU Fallback
    # ----------------------------------------------------------------------------------------------
    def test_01_feature_gating_and_cpu_fallback(self):
        """Verify `LOWBIT` HW_CAPS gating across Migen/xsim/C/Emulator and bit-exact CPU fallback."""
        for feat_on in ("FULL", "CNN+LOWBIT", "CORE_BASE+LOWBIT"):
            cfg_on = HardwareConfig(features=feat_on)
            self.assertIn(HWFeature.LOWBIT, cfg_on.features)
            self.assertIn(DType.INT4, cfg_on.supported_dtypes)
            self.assertIn(DType.UINT4, cfg_on.supported_dtypes)
            self.assertTrue(is_w4_double_k(cfg_on))
            eng_on = TileEngine(cfg_on)
            self.assertIsInstance(eng_on.unpack, WeightUnpacker, feat_on)

        # Migen RTL + C SW HAL `cfg_err` checks on bitstreams without `LOWBIT`:
        gate_suite = Module()
        gate_duts = {}
        for feat_off in ("CNN", "VIT", "SEQ_TF", "CORE_BASE"):
            cfg_off = HardwareConfig(tile_m=4, tile_n=4, tile_k=4, simd_k=2, lanes_n=4, dma_bus_width=32, features=feat_off)
            eng_off = TileEngine(cfg_off)
            self.assertFalse(hasattr(eng_off, "unpack"), feat_off)
            self._set_sw_caps(cfg_off)
            dummy = AlignedBuffer(512)
            for w_dt, mod_f in [(DType.INT4, 0), (DType.UINT4, 0), (DType.INT8, 1)]:
                bad_td = CTileDesc(
                    in_base=dummy.addr, weight_base=dummy.addr, epi_base=dummy.addr, out_base=dummy.addr + 256,
                    in_row_stride=4, out_row_stride=4, k_len=4,
                    op_mode=int(HWOpMode.GEMM), in_dtype=int(DType.INT8), w_dtype=int(w_dt), out_dtype=int(DType.INT8),
                    modifier_flag=mod_f,
                )
                self.assertEqual(
                    self.lib.litexnn_hal_run_tile(0, ctypes.byref(bad_td), None, None),
                    LITEXNN_ERR_HAL_CFG,
                )
            setattr(gate_suite.submodules, f"g_{feat_off.lower()}", eng_off)
            gate_duts[feat_off] = eng_off

        def tb_lowbit_gates():
            for feat_off, d in gate_duts.items():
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
                    self.assertEqual((yield d.status.fields.cfg_err), 1, f"{feat_off} w_dt={w_dt} mod={mod_f}")
                    self.assertEqual((yield d.status.fields.done), 1)
                    self.assertEqual((yield d.status.fields.busy), 0)

        run_simulation(gate_suite, tb_lowbit_gates())

        # Compile an ONNX `W4A8` `GROUP_QUANT` model for `FULL` / `CNN+LOWBIT` / `CORE_BASE+LOWBIT` vs `CNN` / `CORE_BASE`:
        rng = np.random.default_rng(401)
        w_fp = (rng.standard_normal((20, 48)) * 0.2).astype(np.float32)
        b_fp = (rng.standard_normal((20,)) * 0.05).astype(np.float32)
        model = _build_gemm_w4_or_w8_onnx(
            m_rows=6, k_cols=48, n_cols=20, w_nk_fp32=w_fp, b_n_fp32=b_fp,
            in_scale=0.04, out_scale=0.07, w_bits=4, is_uint=True, group_size=16, asym_w_zp=True,
        )
        x_fp = rng.uniform(-1.5, 1.5, size=(1, 6, 48)).astype(np.float32)
        q_in = quantize_input_sequence(x_fp, 0.04, 0, DType.INT8)

        pkg_full = compile_onnx_to_package(model, hw_config=HardwareConfig(features="FULL"))
        pkg_cnnlb = compile_onnx_to_package(model, hw_config=HardwareConfig(features="CNN+LOWBIT"))
        pkg_baselb = compile_onnx_to_package(model, hw_config=HardwareConfig(features="CORE_BASE+LOWBIT"))
        self.assertIn(HWFeature.LOWBIT, pkg_full.header.required_features)
        self.assertIn(HWFeature.LOWBIT, pkg_cnnlb.header.required_features)
        self.assertEqual(pkg_baselb.header.required_features, HWFeature.LOWBIT)
        self.assertTrue(all(d.flags & int(LayerFlags.HW_ACCELERATED) for d in pkg_full.lowered.layer_descs))

        # Reject `LOWBIT`-accelerated packages on `CNN`, `VIT`, `SEQ_TF`, and `CORE_BASE`:
        for pkg_hw in (pkg_full, pkg_cnnlb, pkg_baselb):
            pkg_buf = AlignedBuffer(len(pkg_hw.pkg_bytes))
            arena_buf = AlignedBuffer(max(64, pkg_hw.header.arena_bytes))
            ctypes.memmove(pkg_buf.addr, pkg_hw.pkg_bytes, len(pkg_hw.pkg_bytes))
            for bad_feat in ("CNN", "VIT", "SEQ_TF", "CORE_BASE"):
                bad_cfg = HardwareConfig(features=bad_feat)
                with self.assertRaises(ValueError):
                    GoldenTileEmulator(pkg_hw.pkg_bytes, hw_config=bad_cfg)
                self._set_sw_caps(bad_cfg)
                ctx = CContext()
                rc = self.lib.litexnn_init(
                    ctypes.byref(ctx), pkg_buf.addr, len(pkg_hw.pkg_bytes),
                    arena_buf.addr, max(64, pkg_hw.header.arena_bytes),
                )
                self.assertEqual(rc, LITEXNN_ERR_HW_CAPS_MISMATCH, f"Expected mismatch on {bad_feat}")

        # CPU fallback compilation (`--features CNN` & `--features CORE_BASE`):
        pkg_cnn_fb = compile_onnx_to_package(model, hw_config=HardwareConfig(features="CNN"))
        pkg_base_fb = compile_onnx_to_package(model, hw_config=HardwareConfig(features="CORE_BASE"))
        self.assertNotIn(HWFeature.LOWBIT, pkg_cnn_fb.header.required_features)
        self.assertEqual(pkg_base_fb.header.required_features, HWFeature.CORE_BASE)
        self.assertEqual(pkg_cnn_fb.lowered.layer_descs[0].flags & int(LayerFlags.HW_ACCELERATED), 0)
        self.assertEqual(pkg_cnn_fb.header.weights_bytes, pkg_full.header.weights_bytes)

        y_ir = np.rint(evaluate_graph_ir(pkg_full.graph_ir, x_fp) / 0.07).astype(np.int8).reshape(-1)
        y_emu_hw = GoldenTileEmulator(pkg_full.pkg_bytes, hw_config=HardwareConfig(features="FULL")).run(q_in).reshape(-1)
        y_emu_fb = GoldenTileEmulator(pkg_cnn_fb.pkg_bytes, hw_config=HardwareConfig(features="CNN")).run(q_in).reshape(-1)
        y_c_hw, st_hw = self._run_c_runtime(pkg_full.pkg_bytes, q_in, HardwareConfig(features="FULL"), np.int8)
        y_c_baselb, _ = self._run_c_runtime(pkg_baselb.pkg_bytes, q_in, HardwareConfig(features="CORE_BASE+LOWBIT"), np.int8)
        y_c_cnn_fb, st_fb = self._run_c_runtime(pkg_cnn_fb.pkg_bytes, q_in, HardwareConfig(features="CNN"), np.int8)
        y_c_base_fb, _ = self._run_c_runtime(pkg_base_fb.pkg_bytes, q_in, HardwareConfig(features="CORE_BASE"), np.int8)

        self.assertGreater(st_hw.hw_layers, 0)
        self.assertEqual(st_fb.hw_layers, 0)
        self.assertGreater(st_fb.cpu_layers, 0)
        np.testing.assert_array_equal(y_ir, y_emu_hw)
        np.testing.assert_array_equal(y_ir, y_emu_fb)
        np.testing.assert_array_equal(y_ir, y_c_hw)
        np.testing.assert_array_equal(y_ir, y_c_baselb)
        np.testing.assert_array_equal(y_ir, y_c_cnn_fb)
        np.testing.assert_array_equal(y_ir, y_c_base_fb)

        runner = self._get_xsim_full_runner()
        if runner.available:
            y_xsim_hw, tiles_hw, _, _ = _run_full_pkg_on_vivado_xsim(
                self.xsim_lib, runner, pkg_full.pkg_bytes, q_in, pkg_full.header.output_bytes, np.int8,
                run_gates=True,
            )
            self.assertGreater(tiles_hw, 0)
            np.testing.assert_array_equal(y_ir, y_xsim_hw)

    # ----------------------------------------------------------------------------------------------
    # 2. 2x Hardware Compute Throughput (`128 MAC/cycle`, `32` cycles/K-tile) & 50% Weight Footprint
    # ----------------------------------------------------------------------------------------------
    def test_02_double_k_throughput_gemm_and_conv2d_migen_and_xsim(self):
        """Verify ~50% weight bytes and ~1.75x-2.0x hardware cycle speedup on GEMM & 3x3 Conv2D."""
        rng = np.random.default_rng(402)
        cfg_full = HardwareConfig(features="FULL")

        # 2A. `[64, 128] @ [128, 64]` GEMM: 16 output tiles, 8 K-tiles per output tile
        w_gemm_fp = (rng.standard_normal((64, 128)) * 0.16).astype(np.float32)
        b_gemm_fp = (rng.standard_normal((64,)) * 0.04).astype(np.float32)
        m_gemm_w8 = _build_gemm_w4_or_w8_onnx(64, 128, 64, w_gemm_fp, b_gemm_fp, 0.04, 0.08, w_bits=8)
        m_gemm_w4 = _build_gemm_w4_or_w8_onnx(64, 128, 64, w_gemm_fp, b_gemm_fp, 0.04, 0.08, w_bits=4, is_uint=False, group_size=0)

        pkg_gemm_w8 = compile_onnx_to_package(m_gemm_w8, hw_config=cfg_full)
        pkg_gemm_w4 = compile_onnx_to_package(m_gemm_w4, hw_config=cfg_full)

        # Weight bytes: W8 = 64 * 128 = 8,192 B vs W4 = (64 * 128) // 2 = 4,096 B (exact 50.0%!)
        self.assertEqual(pkg_gemm_w8.header.weights_bytes, 8192)
        self.assertEqual(pkg_gemm_w4.header.weights_bytes, 4096)
        self.assertAlmostEqual(pkg_gemm_w4.header.weights_bytes / pkg_gemm_w8.header.weights_bytes, 0.50, places=4)

        x_gemm_fp = rng.uniform(-1.5, 1.5, size=(1, 64, 128)).astype(np.float32)
        q_gemm_in = quantize_input_sequence(x_gemm_fp, 0.04, 0, DType.INT8)

        emu_g_w8 = GoldenTileEmulator(pkg_gemm_w8.pkg_bytes, hw_config=cfg_full)
        emu_g_w4 = GoldenTileEmulator(pkg_gemm_w4.pkg_bytes, hw_config=cfg_full)
        y_g_w8 = emu_g_w8.run(q_gemm_in).reshape(-1)
        y_g_w4 = emu_g_w4.run(q_gemm_in).reshape(-1)
        # Golden steady-state compute cycles: 16 tiles * 8 K-tiles * 64 = 8192 vs 16 * 8 * 32 = 4096 (exact 2.0x!)
        self.assertEqual(emu_g_w8.last_hw_cycles, 16 * 8 * 64)
        self.assertEqual(emu_g_w4.last_hw_cycles, 16 * 8 * 32)

        # Migen RTL single `[16, 16] x K=128` (`8` K-tiles) & `K=64` (`4` K-tiles) benchmark with zero-stall DRAM:
        cfg_lb_fast = HardwareConfig(features="CORE_BASE+LOWBIT")
        vec_w8 = export_golden_tile_vectors(pkg_gemm_w8.pkg_bytes, q_gemm_in, layer_idx=0, m_tile=0, n_tile=0)
        vec_w4 = export_golden_tile_vectors(pkg_gemm_w4.pkg_bytes, q_gemm_in, layer_idx=0, m_tile=0, n_tile=0)

        def _make_ideal_native_dram(rd_port, wr_port, mem_bytes: bytearray):
            dma_b = rd_port.data_width // 8

            @passive
            def _ideal_dram():
                rd_q = []
                wr_q = []
                yield rd_port.cmd.ready.eq(1)
                yield wr_port.cmd.ready.eq(1)
                while True:
                    yield rd_port.rdata.valid.eq(0)
                    yield wr_port.wdata.ready.eq(1 if wr_q else 0)
                    if rd_q:
                        waddr = rd_q.pop(0)
                        raw = mem_bytes[waddr * dma_b:(waddr + 1) * dma_b]
                        yield rd_port.rdata.valid.eq(1)
                        yield rd_port.rdata.data.eq(int.from_bytes(raw, "little"))
                    cap_wr = wr_q[0] if wr_q else None
                    yield
                    if (yield rd_port.cmd.valid) and (yield rd_port.cmd.ready):
                        rd_q.append((yield rd_port.cmd.addr))
                    if (yield wr_port.cmd.valid) and (yield wr_port.cmd.ready):
                        wr_q.append((yield wr_port.cmd.addr))
                    if cap_wr is not None and (yield wr_port.wdata.valid):
                        wr_q.pop(0)
                        we = (yield wr_port.wdata.we)
                        wdata = (yield wr_port.wdata.data).to_bytes(dma_b, "little")
                        base = cap_wr * dma_b
                        for b_i in range(dma_b):
                            if we & (1 << b_i):
                                mem_bytes[base + b_i] = wdata[b_i]

            return _ideal_dram()

        def _measure_migen_tile_cycles(pkg_b: bytes, vec: dict, w_dt: DType) -> tuple[int, int, np.ndarray]:
            """Return `(cyc_k128, cyc_k64, out_tile_k128)` from a single Migen `TileEngine` simulation."""
            mem_migen = bytearray(0x20000)
            mem_migen[:len(pkg_b)] = pkg_b
            arena_base = align_up(len(pkg_b) + 256, 256)
            mem_migen[arena_base:arena_base + len(vec["arena_before_layer"])] = vec["arena_before_layer"]

            rd_p = LiteDRAMNativePort("read",  address_width=16, data_width=128)
            wr_p = LiteDRAMNativePort("write", address_width=16, data_width=128)
            dut = _EngineWithDMA(cfg_lb_fast, rd_port=rd_p, wr_port=wr_port if False else wr_p, fifo_depth=32)
            eng = dut.engine
            cyc_res = [0, 0]

            def _run_once(k_len_val: int, accum_out_val: int) -> int:
                yield eng.flags.fields.accum_init.eq(1)
                yield eng.flags.fields.accum_out.eq(accum_out_val)
                yield eng.flags.fields.per_channel.eq(1)
                yield eng.flags.fields.op_mode.eq(int(HWOpMode.GEMM))
                yield eng.flags.fields.in_dtype.eq(int(DType.INT8))
                yield eng.flags.fields.w_dtype.eq(int(w_dt))
                yield eng.flags.fields.out_dtype.eq(int(DType.INT8))
                yield eng.flags.fields.m_valid.eq(0)
                yield eng.in_base.storage.eq(arena_base + vec["act_base_off"])
                yield eng.weight_base.storage.eq(vec["weight_base_off"])
                yield eng.epi_base.storage.eq(vec["epilogue_base_off"])
                yield eng.out_base.storage.eq(arena_base + vec["out_base_off"])
                yield eng.in_row_stride.storage.eq(vec["in_row_stride"])
                yield eng.out_row_stride.storage.eq(vec["out_row_stride"])
                yield eng.k_len.storage.eq(k_len_val)
                yield eng.quant_cfg.fields.out_zp.eq(vec["out_zp"] & 0xFF)
                yield eng.quant_cfg.fields.clamp_min.eq(vec["clamp_min"] & 0xFF)
                yield eng.quant_cfg.fields.clamp_max.eq(vec["clamp_max"] & 0xFF)
                yield
                yield eng.ctrl.fields.start.eq(1)
                yield
                yield eng.ctrl.fields.start.eq(0)
                yield
                for _ in range(20000):
                    if (yield eng.status.fields.done) and not (yield eng.status.fields.busy):
                        break
                    yield
                self.assertEqual((yield eng.status.fields.done), 1)
                self.assertEqual((yield eng.status.fields.cfg_err), 0)
                self.assertEqual((yield eng.status.fields.dma_err), 0)
                return (yield eng.perf_cycles.status)

            def tb():
                cyc_res[1] = (yield from _run_once(64, 0))
                cyc_res[0] = (yield from _run_once(vec["k_padded"], 1))

            run_simulation(dut, [tb(), _make_ideal_native_dram(rd_p, wr_p, mem_migen)])
            out_t = np.zeros((16, 16), dtype=np.int8)
            for r in range(16):
                roff = arena_base + vec["out_base_off"] + r * vec["out_row_stride"]
                out_t[r] = np.frombuffer(mem_migen, dtype=np.int8, count=16, offset=roff)
            return cyc_res[0], cyc_res[1], out_t

        migen_cy_w8, migen_k64_w8, migen_out_w8 = _measure_migen_tile_cycles(pkg_gemm_w8.pkg_bytes, vec_w8, DType.INT8)
        migen_cy_w4, migen_k64_w4, migen_out_w4 = _measure_migen_tile_cycles(pkg_gemm_w4.pkg_bytes, vec_w4, DType.INT4)
        np.testing.assert_array_equal(migen_out_w8, vec_w8["out_tile_i8"])
        np.testing.assert_array_equal(migen_out_w4, vec_w4["out_tile_i8"])
        # Exact steady-state cycles per K-tile (`K=64` = 4 K-tiles, `accum_out=0`):
        #   W8A8: 1 + 3 * 64 + ... -> 64 cycles/K-tile steady state; W4A8: 32 cycles/K-tile steady state!
        migen_speedup = migen_cy_w8 / max(1, migen_cy_w4)
        migen_k64_speedup = migen_k64_w8 / max(1, migen_k64_w4)
        self.assertGreaterEqual(
            migen_speedup, 1.75,
            f"Expected >=1.75x Migen RTL tile speedup, got {migen_speedup:.3f}x ({migen_cy_w8} vs {migen_cy_w4})",
        )
        self.assertGreaterEqual(migen_k64_speedup, 1.80)

        # 2B. `[1, 16, 16, 64]` NHWC (`[1, 64, 16, 16]` NCHW) `3x3 Conv2D` (`SPATIAL_IM2COL` + `IM2COL_NEEDED` burst)
        w_conv_fp = (rng.standard_normal((64, 64, 3, 3)) * 0.14).astype(np.float32)
        b_conv_fp = (rng.standard_normal((64,)) * 0.03).astype(np.float32)
        m_conv_w8 = _build_conv_w4_or_w8_onnx(16, 16, 64, 64, 3, 3, w_conv_fp, b_conv_fp, 0.04, 0.09, w_bits=8)
        m_conv_w4 = _build_conv_w4_or_w8_onnx(16, 16, 64, 64, 3, 3, w_conv_fp, b_conv_fp, 0.04, 0.09, w_bits=4, is_uint=False, group_size=0)

        # `FULL` uses `SPATIAL_IM2COL` (0 scratch); `CORE_BASE+LOWBIT` uses burst-DMA `IM2COL_NEEDED` (100% compute-bound!):
        pkg_conv_w8 = compile_onnx_to_package(m_conv_w8, hw_config=cfg_full)
        pkg_conv_w4 = compile_onnx_to_package(m_conv_w4, hw_config=cfg_full)
        pkg_conv_burst_w8 = compile_onnx_to_package(m_conv_w8, hw_config=cfg_lb_fast)
        pkg_conv_burst_w4 = compile_onnx_to_package(m_conv_w4, hw_config=cfg_lb_fast)
        self.assertTrue(pkg_conv_w4.lowered.layer_descs[0].flags & int(LayerFlags.SPATIAL_IM2COL))
        self.assertTrue(pkg_conv_burst_w4.lowered.layer_descs[0].flags & int(LayerFlags.IM2COL_NEEDED))
        # Weight bytes: W8 = 64 * 576 = 36,864 B vs W4 = (64 * 576) // 2 = 18,432 B (exact 50.0%!)
        self.assertEqual(pkg_conv_w8.header.weights_bytes, 36864)
        self.assertEqual(pkg_conv_w4.header.weights_bytes, 18432)

        x_conv_fp = rng.uniform(-1.5, 1.5, size=(1, 64, 16, 16)).astype(np.float32)
        q_conv_in = quantize_input_nchw_to_nhwc(x_conv_fp, 0.04, 0, DType.INT8)
        y_conv_w8 = GoldenTileEmulator(pkg_conv_w8.pkg_bytes, hw_config=cfg_full).run(q_conv_in).reshape(-1)
        y_conv_w4 = GoldenTileEmulator(pkg_conv_w4.pkg_bytes, hw_config=cfg_full).run(q_conv_in).reshape(-1)

        runner = self._get_xsim_full_runner()
        if runner.available:
            out_g8, _, cy_g8, _ = _run_full_pkg_on_vivado_xsim(
                self.xsim_lib, runner, pkg_gemm_w8.pkg_bytes, q_gemm_in, pkg_gemm_w8.header.output_bytes, np.int8, ideal_dram=True
            )
            out_g4, _, cy_g4, _ = _run_full_pkg_on_vivado_xsim(
                self.xsim_lib, runner, pkg_gemm_w4.pkg_bytes, q_gemm_in, pkg_gemm_w4.header.output_bytes, np.int8, ideal_dram=True
            )
            np.testing.assert_array_equal(out_g8, y_g_w8)
            np.testing.assert_array_equal(out_g4, y_g_w4)
            gemm_xsim_speedup = cy_g8 / max(1, cy_g4)
            self.assertGreaterEqual(
                gemm_xsim_speedup, 1.75,
                f"Expected >=1.75x Vivado xsim GEMM speedup, got {gemm_xsim_speedup:.3f}x ({cy_g8} vs {cy_g4})",
            )

            # Verify 0-ULP on `SPATIAL_IM2COL` 3x3 Conv2D AND >=1.85x compute speedup on burst-DMA 3x3 Conv2D!
            out_c8_sp, _, cy_c8_sp, st_c8_sp = _run_full_pkg_on_vivado_xsim(
                self.xsim_lib, runner, pkg_conv_w8.pkg_bytes, q_conv_in, pkg_conv_w8.header.output_bytes, np.int8, ideal_dram=True
            )
            out_c4_sp, _, cy_c4_sp, st_c4_sp = _run_full_pkg_on_vivado_xsim(
                self.xsim_lib, runner, pkg_conv_w4.pkg_bytes, q_conv_in, pkg_conv_w4.header.output_bytes, np.int8, ideal_dram=True
            )
            np.testing.assert_array_equal(out_c8_sp, y_conv_w8)
            np.testing.assert_array_equal(out_c4_sp, y_conv_w4)
            self.assertLess(cy_c4_sp - st_c4_sp, cy_c8_sp - st_c8_sp)

            out_cb8, _, cy_cb8, _ = _run_full_pkg_on_vivado_xsim(
                self.xsim_lib, runner, pkg_conv_burst_w8.pkg_bytes, q_conv_in, pkg_conv_burst_w8.header.output_bytes, np.int8, ideal_dram=True
            )
            out_cb4, _, cy_cb4, _ = _run_full_pkg_on_vivado_xsim(
                self.xsim_lib, runner, pkg_conv_burst_w4.pkg_bytes, q_conv_in, pkg_conv_burst_w4.header.output_bytes, np.int8, ideal_dram=True
            )
            np.testing.assert_array_equal(out_cb8, y_conv_w8)
            np.testing.assert_array_equal(out_cb4, y_conv_w4)
            conv_xsim_speedup = cy_cb8 / max(1, cy_cb4)
            self.assertGreaterEqual(
                conv_xsim_speedup, 1.85,
                f"Expected >=1.85x Vivado xsim 3x3 Conv2D speedup, got {conv_xsim_speedup:.3f}x ({cy_cb8} vs {cy_cb4})",
            )

    # ----------------------------------------------------------------------------------------------
    # 3. End-to-End ONNX `INT4` & `UINT4` Per-Channel + `GROUP_QUANT` (`16, 32, 64, 128`) 0-ULP
    # ----------------------------------------------------------------------------------------------
    def test_03_end_to_end_onnx_w4a8_per_channel_group_quant_and_matmulnbits(self):
        """Verify 0-ULP bit-exactness across Opset 21 DQ, MatMulNBits & Decomposed Group-Quant."""
        rng = np.random.default_rng(403)
        cfg_full = HardwareConfig(features="FULL")
        cfg_cnn = HardwareConfig(features="CNN")
        runner = self._get_xsim_full_runner()

        def _verify_0ulp_all_targets(
            label: str,
            model: onnx.ModelProto,
            x_fp: np.ndarray,
            nchw_in: bool = False,
            max_k_chunk: int = 0,
            min_cos: float = 0.985,
        ) -> None:
            pkg_hw = compile_onnx_to_package(model, hw_config=cfg_full)
            pkg_fb = compile_onnx_to_package(model, hw_config=cfg_cnn)
            gir = pkg_hw.graph_ir
            out_np = np.uint8 if gir.output_dtype == DType.UINT8 else np.int8
            q_in = quantize_input_nchw_to_nhwc(
                x_fp, gir.input_scale, gir.input_zp, gir.input_dtype, nchw=nchw_in
            )

            _, env_ir = evaluate_graph_ir(gir, x_fp, return_intermediates=True)
            y_ir_q = env_ir[gir.output_name].reshape(-1)
            y_emu_hw = GoldenTileEmulator(pkg_hw.pkg_bytes, hw_config=cfg_full).run(q_in).reshape(-1)
            y_emu_fb = GoldenTileEmulator(pkg_fb.pkg_bytes, hw_config=cfg_cnn).run(q_in).reshape(-1)
            y_c_hw, _ = self._run_c_runtime(pkg_hw.pkg_bytes, q_in, cfg_full, out_np, max_k_chunk=max_k_chunk)
            y_c_fb, _ = self._run_c_runtime(pkg_fb.pkg_bytes, q_in, cfg_cnn, out_np)

            np.testing.assert_array_equal(y_ir_q, y_emu_hw, err_msg=f"{label}: IR vs Emu(FULL)")
            np.testing.assert_array_equal(y_ir_q, y_emu_fb, err_msg=f"{label}: IR vs Emu(CNN-FB)")
            np.testing.assert_array_equal(y_ir_q, y_c_hw, err_msg=f"{label}: IR vs C(FULL)")
            np.testing.assert_array_equal(y_ir_q, y_c_fb, err_msg=f"{label}: IR vs C(CNN-FB)")

            if runner.available:
                y_xsim, _, _, _ = _run_full_pkg_on_vivado_xsim(
                    self.xsim_lib, runner, pkg_hw.pkg_bytes, q_in, pkg_hw.header.output_bytes, out_np,
                    max_k_chunk=max_k_chunk,
                )
                np.testing.assert_array_equal(y_ir_q, y_xsim, err_msg=f"{label}: IR vs Vivado xsim")

            y_ort_fp = _run_ort_disable_all(model, {"X": x_fp})
            y_lx_fp = dequantize_output(env_ir[gir.output_name], gir.output_scale, gir.output_zp)
            if nchw_in and len(gir.output_onnx_shape) == 4:
                y_lx_fp = y_lx_fp.transpose(2, 0, 1)[None, ...]
            cos = _cosine_similarity(y_lx_fp, y_ort_fp)
            self.assertGreaterEqual(cos, min_cos, f"{label}: cosine similarity {cos:.5f} < {min_cos}")

        # 3A. Opset 21 `DequantizeLinear` Per-Channel (`INT4` & `UINT4`, unaligned M/K/N + `FUSED_LUT`)
        for is_u4, asym, act in [(False, False, None), (False, True, "Gelu"), (True, False, None), (True, True, "HardSwish")]:
            w_fp = (rng.standard_normal((22, 44)) * 0.18).astype(np.float32)
            b_fp = (rng.standard_normal((22,)) * 0.05).astype(np.float32)
            m = _build_gemm_w4_or_w8_onnx(
                19, 44, 22, w_fp, b_fp, 0.045, 0.075,
                w_bits=4, is_uint=is_u4, group_size=0, asym_w_zp=asym, act_op=act,
            )
            x = rng.uniform(-1.5, 1.5, size=(1, 19, 44)).astype(np.float32)
            _verify_0ulp_all_targets(f"dq21_perch_u{int(is_u4)}_a{int(asym)}_{act}", m, x, max_k_chunk=16)

        # 3B. Opset 21 `DequantizeLinear(block_size=...)` across ALL `group_size in {16, 32, 64, 128}`
        #     (including partial trailing group `K=48, group_size=32` and multi-K-chunk `max_k_chunk=32`!)
        for gsz, k_dim, is_u4, asym in [
            (16, 48, False, True),
            (32, 48, True,  True),   # Partial trailing group (`K=48, group_size=32`)!
            (64, 128, False, False),
            (128, 256, True, True),
        ]:
            w_fp = (rng.standard_normal((20, k_dim)) * 0.16).astype(np.float32)
            b_fp = (rng.standard_normal((20,)) * 0.04).astype(np.float32)
            m = _build_gemm_w4_or_w8_onnx(
                18, k_dim, 20, w_fp, b_fp, 0.04, 0.08,
                w_bits=4, is_uint=is_u4, group_size=gsz, asym_w_zp=asym, act_op="Gelu" if gsz == 64 else None,
            )
            x = rng.uniform(-1.5, 1.5, size=(1, 18, k_dim)).astype(np.float32)
            _verify_0ulp_all_targets(f"dq21_grp{gsz}_k{k_dim}_u{int(is_u4)}", m, x, max_k_chunk=max(32, gsz))

        # 3C. Opset 21 `Conv` with `W4A8` (`3x3 SPATIAL_IM2COL` `GROUP_QUANT` & `group=2` grouped `Conv`!)
        w_c_grp = (rng.standard_normal((24, 32, 3, 3)) * 0.15).astype(np.float32)
        b_c_grp = (rng.standard_normal((24,)) * 0.03).astype(np.float32)
        m_conv_grp = _build_conv_w4_or_w8_onnx(
            6, 6, 32, 24, 3, 3, w_c_grp, b_c_grp, 0.04, 0.085, w_bits=4, is_uint=True, group_size=16,
        )
        _verify_0ulp_all_targets("conv3x3_u4_grp16", m_conv_grp, rng.uniform(-1.5, 1.5, size=(1, 32, 6, 6)).astype(np.float32), nchw_in=True)

        w_c_g2 = (rng.standard_normal((32, 16, 3, 3)) * 0.15).astype(np.float32)
        m_conv_g2 = _build_conv_w4_or_w8_onnx(
            5, 5, 32, 32, 3, 3, w_c_g2, None, 0.04, 0.08, w_bits=4, is_uint=False, group_size=16, conv_groups=2,
        )
        _verify_0ulp_all_targets("conv3x3_g2_i4_grp16", m_conv_g2, rng.uniform(-1.5, 1.5, size=(1, 32, 5, 5)).astype(np.float32), nchw_in=True)

        # 3D. `com.microsoft::MatMulNBits` across ALL `block_size in {16, 32, 64, 128}`
        for idx_g, gsz in enumerate(LOWBIT_GROUP_SIZES):
            k_dim = gsz * 2 if gsz < 128 else 160  # `160` tests partial trailing block in MatMulNBits!
            m_nb = _build_matmul_nbits_onnx(
                seq_len          = 12,
                k_cols           = k_dim,
                n_cols           = 20,
                block_size       = gsz,
                with_explicit_zp = (idx_g % 2 == 1),
                with_bias_input  = (idx_g < 2),
                act_op           = "Gelu" if idx_g == 1 else ("Relu" if idx_g == 2 else None),
                seed             = 500 + idx_g,
            )
            x_nb = rng.uniform(-1.4, 1.4, size=(1, 12, k_dim)).astype(np.float32)
            _verify_0ulp_all_targets(f"matmul_nbits_g{gsz}", m_nb, x_nb)

        # 3E. Decomposed `(Cast(W_q) - zp) * scale_3d -> Reshape([K, N]) -> MatMul` with `UINT8` activations
        m_decomp = _build_decomposed_group_quant_onnx(seq_len=10, k_cols=64, n_cols=24, group_size=32, seed=777)
        x_decomp = rng.uniform(0.0, 4.0, size=(1, 10, 64)).astype(np.float32)
        _verify_0ulp_all_targets("decomposed_w4_u8act_g32", m_decomp, x_decomp)

    # ----------------------------------------------------------------------------------------------
    # 4. Mixed-Precision `W8A8 + W4A8` Hybrid CNN + ViT Transformer Network (`FULL = 0x0F`) in `xsim`
    # ----------------------------------------------------------------------------------------------
    def test_04_mixed_precision_w8_w4_hybrid_cnn_vit_vivado_xsim(self):
        """Verify end-to-end `W8A8 + W4A8` Hybrid CNN-ViT (`FULL = 0x0F`) 0-ULP in Vivado `xsim`."""
        rng = np.random.default_rng(404)
        model = _build_hybrid_w8_w4_cnn_vit_onnx(seed=202604)

        cfg_full = HardwareConfig(features="FULL")
        cfg_vit = HardwareConfig(features="VIT")

        pkg_full = compile_onnx_to_package(model, hw_config=cfg_full)
        pkg_vit_fb = compile_onnx_to_package(model, hw_config=cfg_vit)

        # Verify `FULL` uses ALL 4 capability bits (`POINTWISE | SPATIAL2D | TRANSFORMER | LOWBIT = 0x0F`)!
        self.assertEqual(pkg_full.header.required_features, HWFeature.FULL)
        self.assertEqual(pkg_vit_fb.header.required_features, HWFeature.VIT)

        w4_hw_layers = [
            d for d in pkg_full.lowered.layer_descs
            if d.w_dtype in (int(DType.INT4), int(DType.UINT4)) and (d.flags & int(LayerFlags.HW_ACCELERATED))
        ]
        w8_hw_layers = [
            d for d in pkg_full.lowered.layer_descs
            if d.op_type in (int(OpType.GEMM), int(OpType.CONV2D)) and d.w_dtype == int(DType.INT8) and (d.flags & int(LayerFlags.HW_ACCELERATED))
        ]
        # 1 W4 SPATIAL_IM2COL Conv + 3 W4 QKV MatMulNBits + 2 W4 MLP (including FUSED_LUT Gelu) = 6 W4 HW layers!
        self.assertEqual(len(w4_hw_layers), 6)
        self.assertGreaterEqual(len(w8_hw_layers), 3)
        self.assertTrue(any(d.flags & int(LayerFlags.FUSED_LUT) for d in w4_hw_layers))
        self.assertTrue(any(d.flags & int(LayerFlags.SPATIAL_IM2COL) for d in w4_hw_layers))

        # On `VIT` (`0x07`, without `LOWBIT`), W8A8/Attention/Norm layers stay HW_ACCELERATED while W4A8 falls back to CPU!
        w4_vit_layers = [
            d for d in pkg_vit_fb.lowered.layer_descs
            if d.w_dtype in (int(DType.INT4), int(DType.UINT4))
        ]
        self.assertEqual(len(w4_vit_layers), 6)
        self.assertTrue(all((d.flags & int(LayerFlags.HW_ACCELERATED)) == 0 for d in w4_vit_layers))

        runner = self._get_xsim_full_runner()
        gir = pkg_full.graph_ir

        for sample_i in range(3):
            x_fp = rng.uniform(-1.2, 1.2, size=(1, 16, 8, 8)).astype(np.float32)
            q_in = quantize_input_nchw_to_nhwc(x_fp, gir.input_scale, gir.input_zp, gir.input_dtype, nchw=True)

            y_ir_fp, env_ir = evaluate_graph_ir(gir, x_fp, return_intermediates=True)
            y_ir_q = env_ir[gir.output_name].reshape(-1)

            y_emu_full = GoldenTileEmulator(pkg_full.pkg_bytes, hw_config=cfg_full).run(q_in).reshape(-1)
            y_emu_vit = GoldenTileEmulator(pkg_vit_fb.pkg_bytes, hw_config=cfg_vit).run(q_in).reshape(-1)
            y_c_full, st_full = self._run_c_runtime(pkg_full.pkg_bytes, q_in, cfg_full, np.int8)
            y_c_vit, st_vit = self._run_c_runtime(pkg_vit_fb.pkg_bytes, q_in, cfg_vit, np.int8)

            # Note: `cpu_layers` counts zero-copy `IN_PLACE_ALIAS` `FLATTEN_RESHAPE` views too (6 views);
            # verify every non-alias compute layer ran on HW under `FULL=0x0F`, and 6 W4 layers fell back on `VIT=0x07`!
            alias_views = sum(
                1 for d in pkg_full.lowered.layer_descs
                if (d.flags & int(LayerFlags.IN_PLACE_ALIAS)) and not (d.flags & int(LayerFlags.HW_ACCELERATED))
            )
            self.assertEqual(st_full.cpu_layers, alias_views, "Expected 0 non-alias CPU fallback layers on FULL=0x0F!")
            self.assertEqual(st_vit.cpu_layers - st_full.cpu_layers, 6, "Expected 6 W4A8 CPU fallback layers on VIT=0x07!")

            np.testing.assert_array_equal(y_ir_q, y_emu_full)
            np.testing.assert_array_equal(y_ir_q, y_emu_vit)
            np.testing.assert_array_equal(y_ir_q, y_c_full)
            np.testing.assert_array_equal(y_ir_q, y_c_vit)

            if runner.available:
                y_xsim, n_tiles, _, _ = _run_full_pkg_on_vivado_xsim(
                    self.xsim_lib, runner, pkg_full.pkg_bytes, q_in, pkg_full.header.output_bytes, np.int8,
                    seed=0x20260400 + sample_i,
                )
                self.assertGreater(n_tiles, 20)
                np.testing.assert_array_equal(y_ir_q, y_xsim)

            y_ort_fp = _run_ort_disable_all(model, {"X": x_fp})
            cos = _cosine_similarity(y_ir_fp, y_ort_fp)
            self.assertGreaterEqual(cos, 0.96, f"Hybrid CNN-ViT sample {sample_i} cosine={cos:.4f}")


if __name__ == "__main__":
    unittest.main()
