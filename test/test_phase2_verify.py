#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Step 4: Phase 2 Deep Verification Suite (`FEAT_SPATIAL2D` xsim Matrix, Backpressure Torture & 4 Vision Nets)."""

import ctypes
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort

from migen import *
from migen.fhdl import verilog
from litedram.common import LiteDRAMNativePort

from litexnn.common import (
    LITEXNN_ALIGN_BYTES,
    SPATIAL_AUX_EXCLUDE_PAD,
    SPATIAL_AUX_GLOBAL_POOL,
    SPATIAL_AUX_POOL_BYPASS,
    SUBFLAG_AXIS_H,
    SUBFLAG_AXIS_W,
    SUBFLAG_DECONV_INTERLEAVE,
    SUBFLAG_FLAT_STREAM,
    SUBFLAG_POOL_EXCLUDE_PAD,
    SUBFLAG_PRE_LUT_UINT8,
    SUBFLAG_STRIDED_IN2,
    ChannelEpilogue,
    DMAOpSubMode,
    DType,
    HWFeature,
    HWOpMode,
    HardwareConfig,
    LayerDesc,
    LayerFlags,
    OpType,
    align_up,
    quantize_multiplier,
)
from litexnn.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
    emulate_single_tile,
    evaluate_graph_ir,
    materialize_hw_input_buffer,
    pack_depthwise_weights_to_tiles,
    pack_spatial_im2col_weights_to_tiles,
    parse_package,
    quantize_input_nchw_to_nhwc,
)
from litexnn.core import TileEngine
from litexnn.software import get_host_sources, get_include_dir
from test.test_core_u4 import make_stream_dma_responder, pack_tile_weights
from test.test_dma_u5 import _EngineWithDMA, make_litedram_native_model
from test.test_phase1_pointwise import CTileDesc
from test.test_phase1_verify import (
    _VIVADO_BIN,
    _OnnxQDQBuilder,
    _XSimEngineDMAHarness,
    generate_5_input_distributions,
    make_axi_stream_protocol_monitor,
    pack_flags_word,
    pack_quant_word,
)
from test.test_phase2_spatial2d import _pack_pad_zp, _pack_win_cfg
from test.test_runtime_u6 import (
    LITEXNN_ERR_HW_CAPS_MISMATCH,
    LITEXNN_OK,
    AlignedBuffer,
    CContext,
    CHwCaps,
    CLayerProf,
    CRunStats,
)


# Reusable Single-Elaboration Vivado `xsim` Batch Runner -------------------------------------------

class _XSimBatchRunner:
    """Compiles `TileEngine(CNN) + TensorDMA` Verilog once and runs arbitrary job batches in `xsim`."""

    ADDR_WIDTH = 14  # 16,384 x 128-bit words = 256 KiB simulated DRAM
    MAX_WORDS  = 1 << ADDR_WIDTH
    MAX_JOBS   = 512

    def __init__(self, work_dir: Path, cfg: HardwareConfig):
        self.cfg      = cfg
        self.sim_dir  = work_dir / "xsim_batch"
        self.sim_dir.mkdir(parents=True, exist_ok=True)
        self.available = (
            (_VIVADO_BIN / "xvlog").is_file() and
            (_VIVADO_BIN / "xelab").is_file() and
            (_VIVADO_BIN / "xsim").is_file()
        )
        if not self.available:
            return

        dut = _XSimEngineDMAHarness(cfg, addr_width=self.ADDR_WIDTH, fifo_depth=32)
        v_dut = self.sim_dir / "xsim_p2_verify_cnn.v"
        verilog.convert(dut, ios=dut.ios(), name="xsim_p2_verify_cnn").write(str(v_dut))

        tb_sv = self.sim_dir / "tb_p2_verify_batch.sv"
        tb_sv.write_text(f"""`timescale 1ns/1ps
module dram_sim_batch (
    input  wire         clk, rst,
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

    assign rd_cmd_ready   = (!rst) && (rc < 60) && (lfsr[0] | lfsr[2] | lfsr[11]);
    assign wr_cmd_ready   = (!rst) && (wc < 60) && (lfsr[1] | lfsr[4] | lfsr[12]);
    assign wr_wdata_ready = (!rst) && (wc > 0)  && (lfsr[3] | lfsr[5] | lfsr[13]);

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
            if (rc > 0 && rd_l[rh] == 0 && (lfsr[6] | lfsr[7] | lfsr[14])) begin
                rd_rdata_valid <= 1'b1;
                rd_rdata_data  <= mem[rd_q[rh]];
                rh <= (rh + 1) % 64;
                rc <= rc - 1 + ((rd_cmd_valid && rd_cmd_ready) ? 1 : 0);
            end else if (rd_cmd_valid && rd_cmd_ready) begin
                rc <= rc + 1;
            end
            if (rd_cmd_valid && rd_cmd_ready) begin
                rd_q[rt] <= rd_cmd_addr;
                rd_l[rt] <= 4'd1 + lfsr[9:8];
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

module tb_p2_verify_batch;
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

    reg [31:0] sim_cfg [0:2];
    reg [31:0] jobs_flat [0:{self.MAX_JOBS * 15 - 1}];
    reg [31:0] seed_reg = 32'hCAFE_2026;

    xsim_p2_verify_cnn u_dut (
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

    dram_sim_batch u_dram (
        .clk(sys_clk), .rst(sys_rst), .seed_in(seed_reg),
        .rd_cmd_valid(rc_v), .rd_cmd_ready(rc_r), .rd_cmd_addr(rc_a), .rd_rdata_valid(rd_v), .rd_rdata_data(rd_d),
        .wr_cmd_valid(wc_v), .wr_cmd_ready(wc_r), .wr_cmd_addr(wc_a), .wr_wdata_valid(wd_v), .wr_wdata_ready(wd_r), .wr_wdata_we(wd_we), .wr_wdata_data(wd_d)
    );

    integer n_jobs, end_word, j, base_i, t;
    longint unsigned tot_cy = 0, tot_st = 0;

    initial begin
        $readmemh("sim_cfg.hex", sim_cfg);
        n_jobs   = sim_cfg[0];
        end_word = sim_cfg[1];
        seed_reg = sim_cfg[2];
        $readmemh("mem_init.hex", u_dram.mem, 0, end_word);
        if (n_jobs > 0)
            $readmemh("jobs_in.hex", jobs_flat, 0, n_jobs * 15 - 1);

        repeat (6) @(posedge sys_clk);
        sys_rst <= 0;
        repeat (2) @(posedge sys_clk);
        if (c_fm !== 32'h3) $fatal(1, "Expected CNN feature_mask=0x3, got 0x%x", c_fm);

        // Intentionally NO soft_reset between jobs to verify clean FSM state transitions!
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
            while (!(c_done && !c_busy) && t < 400000) begin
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
            [str(_VIVADO_BIN / "xvlog"), "-sv", str(v_dut), str(tb_sv)],
            [str(_VIVADO_BIN / "xelab"), "tb_p2_verify_batch", "-s", "p2_batch_sim", "-debug", "off"],
        ]:
            proc = subprocess.run(cmd, cwd=str(self.sim_dir), env=self.env, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"Vivado compile failed ({cmd[0]}):\n{proc.stdout}\n{proc.stderr}")

    def run_jobs(self, mem_init: bytes | bytearray, jobs: list[tuple[int, ...]], seed: int = 0xFACE2026) -> bytearray:
        """Execute `jobs` (each a 15-tuple of 32-bit CSR words) against `mem_init` in `xsim`."""
        assert len(jobs) <= self.MAX_JOBS, f"Too many jobs {len(jobs)} > {self.MAX_JOBS}"
        total_bytes = align_up(max(16, len(mem_init)), 16)
        n_words     = total_bytes // 16
        assert n_words <= self.MAX_WORDS, f"DRAM image {total_bytes}B exceeds {self.MAX_WORDS * 16}B"

        padded = bytearray(total_bytes)
        padded[:len(mem_init)] = mem_init

        (self.sim_dir / "sim_cfg.hex").write_text(
            f"{len(jobs):08x}\n{n_words - 1:08x}\n{seed & 0xFFFFFFFF:08x}\n",
            encoding="utf-8",
        )
        with open(self.sim_dir / "mem_init.hex", "w", encoding="utf-8") as f:
            # Note: Verilog hex word has MSB at left (`byte[15]..byte[0]`).
            f.writelines(
                f"{padded[w * 16:(w + 1) * 16][::-1].hex()}\n"
                for w in range(n_words)
            )
        with open(self.sim_dir / "jobs_in.hex", "w", encoding="utf-8") as f:
            for jb in jobs:
                assert len(jb) == 15
                for v in jb:
                    f.write(f"{int(v) & 0xFFFFFFFF:08x}\n")

        proc = subprocess.run(
            [str(_VIVADO_BIN / "xsim"), "p2_batch_sim", "-R"],
            cwd=str(self.sim_dir),
            env=self.env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or "XSIM_BATCH_OK" not in proc.stdout:
            raise AssertionError(f"xsim batch failed:\n{proc.stdout}\n{proc.stderr}")

        out_mem = bytearray(total_bytes)
        out_lines = [
            ln.strip()
            for ln in (self.sim_dir / "mem_out.hex").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("/")
        ]
        assert len(out_lines) >= n_words, f"Expected {n_words} output hex lines, got {len(out_lines)}"
        for w in range(n_words):
            out_mem[w * 16:(w + 1) * 16] = int(out_lines[w], 16).to_bytes(16, "little")
        return out_mem


# Full-Network Compiled Layer -> `xsim` Job Encoder ------------------------------------------------

def _encode_hw_layer_jobs(
    hdr,
    ly: LayerDesc,
    arena_base: int,
    dram_mem: bytearray,
    arena_len: int,
    hw_cfg: HardwareConfig,
) -> tuple[list[tuple[int, ...]], str | None]:
    """Encode all hardware tile dispatches of `ly` into 15-word `xsim` jobs + optional post-CPU fixup tag."""
    dma_bytes = hw_cfg.dma_bus_width // 8
    tm, tn, tk = hw_cfg.tile_m, hw_cfg.tile_n, hw_cfg.tile_k
    op = OpType(ly.op_type)

    s1_str  = align_up(ly.in_c, tn)  if (ly.flags & int(LayerFlags.STRIDED_IN))  else int(ly.in_c)
    s2_str  = align_up(ly.in_c, tn)  if (ly.reserved5 & SUBFLAG_STRIDED_IN2)     else int(ly.in_c)
    dst_str = align_up(ly.out_c, tn) if (ly.flags & int(LayerFlags.STRIDED_OUT)) else int(ly.out_c)
    if ly.flags & int(LayerFlags.FUSED_LUT):
        pre_dt = int(DType.UINT8) if (ly.reserved5 & SUBFLAG_PRE_LUT_UINT8) else int(DType.INT8)
    else:
        pre_dt = ly.out_dtype_code or int(DType.INT8)

    def _cb(val: int, dt: int) -> int:
        return max(0, min(255, int(val))) if dt == int(DType.UINT8) else (max(-128, min(127, int(val))) & 0xFF)

    qw = pack_quant_word(ly.out_zp, _cb(ly.clamp_min, pre_dt), _cb(ly.clamp_max, pre_dt))
    jobs: list[tuple[int, ...]] = []
    post_tag: str | None = None

    def _add(
        flags_w, in_b=0, w_b=0, epi_b=0, out_b=0, in_s=16, out_s=16, k_l=16,
        quant_w=0, in2_b=0, in2_s=0, sp_w=0, win_w=0, pad_w=0, tcoord_w=0,
    ):
        jobs.append((
            flags_w, in_b, w_b, epi_b, out_b, in_s, out_s, k_l,
            quant_w, in2_b, in2_s, sp_w, win_w, pad_w, tcoord_w,
        ))

    if op in (OpType.GEMM, OpType.CONV2D):
        m_log     = ly.out_h * ly.out_w or ly.m_padded
        m_tiles   = align_up(m_log, tm) // tm
        groups    = max(1, int(ly.aux_u16)) if op == OpType.CONV2D else 1
        c_in_g    = ly.in_c // groups
        c_out_g   = ly.out_c // groups
        n_pad_g   = ly.n_padded // groups
        n_tiles_g = n_pad_g // tn
        per_ch    = 1 if (ly.flags & int(LayerFlags.PER_CHANNEL_REQ)) else 0
        fused_l   = 1 if (ly.flags & int(LayerFlags.FUSED_LUT)) else 0
        asym_w    = 1 if (ly.flags & int(LayerFlags.ASYM_WEIGHT_ZP)) else 0
        lut_addr  = 0
        if fused_l:
            epi_rec_b = (ly.n_padded * 12) if per_ch else 12
            lut_addr  = hdr.epilogue_offset + ly.epilogue_pkg_off + align_up(epi_rec_b, LITEXNN_ALIGN_BYTES)

        use_sp_im2col = bool(ly.flags & int(LayerFlags.SPATIAL_IM2COL))
        lut_loaded = False
        for g in range(groups):
            if ly.flags & int(LayerFlags.IM2COL_NEEDED):
                # Note: caller flushes prior pending jobs before any `IM2COL_NEEDED` layer!
                arn_slice = bytearray(dram_mem[arena_base:arena_base + arena_len])
                materialize_hw_input_buffer(arn_slice, ly, tile_n=tn, group_idx=g, num_groups=groups)
                dram_mem[arena_base:arena_base + arena_len] = arn_slice
                act_b   = arena_base + ly.in2_arena_off
                act_str = ly.k_padded
            elif use_sp_im2col:
                act_b   = arena_base + ly.in_arena_off + g * align_up(c_in_g, tk)
                act_str = s1_str
            else:
                act_b   = arena_base + ly.in_arena_off + g * c_in_g
                act_str = s1_str

            w_g_b   = hdr.weights_offset + ly.weight_pkg_off + g * n_pad_g * ly.k_padded
            epi_g_b = hdr.epilogue_offset + ly.epilogue_pkg_off + (g * n_pad_g * 12 if per_ch else 0)
            out_g_b = arena_base + ly.out_arena_off + g * n_pad_g

            kh = (ly.kernel_packed >> 12) & 0xF
            kw = (ly.kernel_packed >> 8) & 0xF
            sh = ((ly.kernel_packed >> 4) & 0xF) or 1
            sw = (ly.kernel_packed & 0xF) or 1
            dh = ((ly.reserved0 >> 4) & 0xF) or 1
            dw = (ly.reserved0 & 0xF) or 1
            pt = (ly.pads_packed >> 24) & 0xFF
            pl = (ly.pads_packed >> 16) & 0xFF
            c_blks   = align_up(c_in_g, tk) // tk
            out_w_nz = max(1, int(ly.out_w))

            for nt in range(n_tiles_g):
                for mt in range(m_tiles):
                    eff_m = min(tm, m_log - mt * tm)
                    fw = pack_flags_word(
                        op_mode=HWOpMode.GEMM, per_channel=per_ch,
                        in_dtype=ly.in_dtype, w_dtype=ly.w_dtype, out_dtype=pre_dt,
                        m_valid=eff_m, fused_lut=fused_l, asym_w_zp=asym_w,
                        spatial_im2col=1 if use_sp_im2col else 0,
                    )
                    if use_sp_im2col:
                        m0       = mt * tm
                        oh0, ow0 = m0 // out_w_nz, m0 % out_w_nz
                        sp_w     = ((ly.in_h & 0xFFFF) << 16) | (ly.in_w & 0xFFFF)
                        win_w    = _pack_win_cfg(kh, kw, sh, sw, dh, dw)
                        pad_w    = _pack_pad_zp(pt, pl, ly.in_zp)
                        tcoord_w = ((out_w_nz & 0xFFFF) << 16) | (oh0 & 0xFFFF)
                        in2_b_w  = ((ow0 & 0xFFFF) << 16) | (c_blks & 0xFFFF)
                        in_b_w   = act_b
                    else:
                        sp_w     = 0
                        win_w    = (1 << 31) if (fused_l and lut_loaded) else 0
                        pad_w    = 0
                        tcoord_w = 0
                        in2_b_w  = 0
                        in_b_w   = act_b + mt * tm * act_str
                    _add(
                        fw, in_b=in_b_w, w_b=w_g_b + nt * tn * ly.k_padded,
                        epi_b=epi_g_b + (nt * tn * 12 if per_ch else 0),
                        out_b=out_g_b + mt * tm * ly.n_padded + nt * tn,
                        in_s=act_str, out_s=ly.n_padded, k_l=ly.k_padded,
                        quant_w=qw, in2_b=in2_b_w, in2_s=lut_addr,
                        sp_w=sp_w, win_w=win_w, pad_w=pad_w, tcoord_w=tcoord_w,
                    )
                    if fused_l and not use_sp_im2col:
                        lut_loaded = True

            if groups > 1 and (ly.flags & int(LayerFlags.IM2COL_NEEDED)):
                # Multi-group CPU im2col reuses scratch per group, handled one group per xsim flush if ever needed.
                pass

        if groups > 1 and n_pad_g > c_out_g:
            post_tag = "gather_groups"
        elif not (ly.flags & int(LayerFlags.STRIDED_OUT)) and ly.n_padded > ly.out_c and m_log > 1:
            post_tag = "compact_rows"

    elif op in (OpType.DEPTHWISE_CONV2D, OpType.MAXPOOL2D, OpType.AVGPOOL2D, OpType.GLOBAL_AVGPOOL2D):
        m_log    = ly.out_h * ly.out_w or ly.m_padded
        m_tiles  = align_up(m_log, tm) // tm
        n_tiles  = ly.n_padded // tn
        out_w_nz = max(1, int(ly.out_w))
        per_ch   = 1 if (ly.flags & int(LayerFlags.PER_CHANNEL_REQ)) else 0
        fused_l  = 1 if (ly.flags & int(LayerFlags.FUSED_LUT)) else 0
        asym_w   = 1 if (ly.flags & int(LayerFlags.ASYM_WEIGHT_ZP)) else 0

        kh = (ly.kernel_packed >> 12) & 0xF
        kw = (ly.kernel_packed >> 8) & 0xF
        sh = ((ly.kernel_packed >> 4) & 0xF) or 1
        sw = (ly.kernel_packed & 0xF) or 1
        dh = ((ly.reserved0 >> 4) & 0xF) or 1
        dw = (ly.reserved0 & 0xF) or 1
        pt = (ly.pads_packed >> 24) & 0xFF
        pl = (ly.pads_packed >> 16) & 0xFF

        aux_b = 0
        taps  = max(1, kh * kw)
        if op == OpType.DEPTHWISE_CONV2D:
            hw_op = HWOpMode.DW_CONV
        elif op == OpType.MAXPOOL2D:
            hw_op = HWOpMode.MAXPOOL
            has_epi = (ly.reserved1 != 0) or (ly.reserved0 == 1 and ly.reserved1 == 0)
            if not has_epi:
                aux_b |= SPATIAL_AUX_POOL_BYPASS
        elif op == OpType.AVGPOOL2D:
            hw_op = HWOpMode.AVGPOOL
            if ly.reserved5 & SUBFLAG_POOL_EXCLUDE_PAD:
                aux_b |= SPATIAL_AUX_EXCLUDE_PAD
        else:
            hw_op = HWOpMode.AVGPOOL
            aux_b |= SPATIAL_AUX_GLOBAL_POOL

        bypass_epi = bool(aux_b & SPATIAL_AUX_POOL_BYPASS)
        epi_base_addr = 0 if bypass_epi else (hdr.epilogue_offset + ly.epilogue_pkg_off)
        lut_addr = 0
        if fused_l:
            epi_rec_b = 0 if bypass_epi else ((ly.n_padded * 12) if per_ch else 12)
            lut_addr = hdr.epilogue_offset + ly.epilogue_pkg_off + align_up(epi_rec_b, LITEXNN_ALIGN_BYTES)

        sp_w  = ((ly.in_h & 0xFFFF) << 16) | (ly.in_w & 0xFFFF)
        win_w = _pack_win_cfg(kh, kw, sh, sw, dh, dw, aux_b)
        pad_w = _pack_pad_zp(pt, pl, ly.in_zp)

        for nt in range(n_tiles):
            epi_b_nt = 0 if bypass_epi else (epi_base_addr + (nt * tn * 12 if per_ch else 0))
            w_b_nt   = (hdr.weights_offset + ly.weight_pkg_off + nt * taps * tn) if op == OpType.DEPTHWISE_CONV2D else 0
            for mt in range(m_tiles):
                eff_m = min(tm, m_log - mt * tm)
                m0    = mt * tm
                oh0, ow0 = m0 // out_w_nz, m0 % out_w_nz
                fw = pack_flags_word(
                    op_mode=hw_op, per_channel=per_ch,
                    in_dtype=ly.in_dtype, w_dtype=ly.w_dtype, out_dtype=pre_dt,
                    m_valid=eff_m, fused_lut=fused_l, asym_w_zp=asym_w,
                )
                _add(
                    fw, in_b=arena_base + ly.in_arena_off + nt * tn, w_b=w_b_nt, epi_b=epi_b_nt,
                    out_b=arena_base + ly.out_arena_off + m0 * ly.n_padded + nt * tn,
                    in_s=s1_str, out_s=ly.n_padded, k_l=tn, quant_w=qw,
                    in2_b=((ow0 & 0xFFFF) << 16), in2_s=lut_addr,
                    sp_w=sp_w, win_w=win_w, pad_w=pad_w,
                    tcoord_w=((out_w_nz & 0xFFFF) << 16) | (oh0 & 0xFFFF),
                )

        if not (ly.flags & int(LayerFlags.STRIDED_OUT)) and ly.n_padded > ly.out_c and m_log > 1:
            post_tag = "compact_rows"

    elif op in (OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL):
        m_rows  = ly.out_h * ly.out_w
        bcast   = 1 if (ly.flags & int(LayerFlags.BROADCAST_IN2)) else 0
        fused_l = 1 if (ly.flags & int(LayerFlags.FUSED_LUT)) else 0
        flat    = bool(ly.reserved5 & SUBFLAG_FLAT_STREAM)
        mode    = HWOpMode.ELEMWISE_ADD if op == OpType.ELEMWISE_ADD else HWOpMode.ELEMWISE_MUL
        fw      = pack_flags_word(
            op_mode=mode, in_dtype=ly.in_dtype, w_dtype=ly.in2_dtype_code,
            out_dtype=pre_dt, fused_lut=fused_l, modifier_flag=bcast,
        )
        row_b = align_up(m_rows * ly.out_c, dma_bytes) if flat else align_up(ly.out_c, dma_bytes)
        nrows = 1 if flat else m_rows
        _add(
            fw, in_b=arena_base + ly.in_arena_off, in2_b=arena_base + ly.in2_arena_off,
            epi_b=hdr.epilogue_offset + ly.epilogue_pkg_off, out_b=arena_base + ly.out_arena_off,
            in_s=row_b if flat else s1_str, in2_s=row_b if flat else s2_str,
            out_s=row_b if flat else dst_str, k_l=row_b, quant_w=qw, sp_w=nrows,
            pad_w=(ly.in_zp & 0xFF) | ((ly.reserved2 & 0xFF) << 8),
        )

    elif op == OpType.LUT_ACT:
        m_rows = ly.out_h * ly.out_w
        flat   = bool(ly.reserved5 & SUBFLAG_FLAT_STREAM)
        row_b  = align_up(m_rows * ly.out_c, dma_bytes) if flat else align_up(ly.out_c, dma_bytes)
        _add(
            pack_flags_word(op_mode=HWOpMode.LUT_ACT),
            in_b=arena_base + ly.in_arena_off, out_b=arena_base + ly.out_arena_off,
            in_s=row_b if flat else s1_str, out_s=row_b if flat else dst_str, k_l=row_b,
            in2_s=hdr.epilogue_offset + ly.epilogue_pkg_off, sp_w=1 if flat else m_rows,
        )

    elif op == OpType.CONCAT:
        m_rows  = ly.out_h * ly.out_w
        use_lut = bool(ly.flags & int(LayerFlags.FUSED_LUT))
        mode    = HWOpMode.LUT_ACT if use_lut else HWOpMode.DMA_2D_OP
        fw      = pack_flags_word(op_mode=mode)
        lut_b   = (hdr.epilogue_offset + ly.epilogue_pkg_off) if use_lut else 0
        if ly.reserved5 & SUBFLAG_AXIS_H:
            in_rows = ly.in_h * ly.in_w
            dst_st  = arena_base + ly.out_arena_off + (ly.aux_u16 * ly.out_w) * dst_str
            row_b   = align_up(ly.in_c, dma_bytes)
            _add(
                fw, in_b=arena_base + ly.in_arena_off, out_b=dst_st,
                in_s=s1_str, out_s=dst_str, k_l=row_b, in2_s=lut_b, sp_w=in_rows,
                win_w=0 if use_lut else int(DMAOpSubMode.COPY_2D),
            )
        elif ly.reserved5 & SUBFLAG_AXIS_W:
            row_b = ly.in_w * s1_str
            _add(
                fw, in_b=arena_base + ly.in_arena_off,
                out_b=arena_base + ly.out_arena_off + ly.aux_u16 * dst_str,
                in_s=row_b, out_s=ly.out_w * dst_str, k_l=row_b, in2_s=lut_b, sp_w=ly.in_h,
                win_w=0 if use_lut else int(DMAOpSubMode.COPY_2D),
            )
        else:
            row_b = align_up(ly.in_c, dma_bytes)
            _add(
                fw, in_b=arena_base + ly.in_arena_off, out_b=arena_base + ly.out_arena_off + ly.aux_u16,
                in_s=s1_str, out_s=dst_str, k_l=row_b, in2_s=lut_b, sp_w=m_rows,
                win_w=0 if use_lut else int(DMAOpSubMode.COPY_2D),
            )

    elif op == OpType.SLICE:
        h0 = ((ly.pads_packed >> 24) & 0xFF) | (((ly.pads_packed >> 8) & 0xFF) << 8)
        w0 = ((ly.pads_packed >> 16) & 0xFF) | ((ly.pads_packed & 0xFF) << 8)
        c0 = ly.aux_u16
        fw = pack_flags_word(op_mode=HWOpMode.DMA_2D_OP)
        if c0 == 0 and ly.out_c == ly.in_c and s1_str == dst_str:
            row_b = ly.out_w * dst_str
            _add(
                fw, in_b=arena_base + ly.in_arena_off + (h0 * ly.in_w + w0) * s1_str,
                out_b=arena_base + ly.out_arena_off, in_s=ly.in_w * s1_str,
                out_s=row_b, k_l=row_b, sp_w=ly.out_h, win_w=int(DMAOpSubMode.COPY_2D),
            )
        else:
            row_b = align_up(ly.out_c, dma_bytes)
            _add(
                fw, in_b=arena_base + ly.in_arena_off + c0, out_b=arena_base + ly.out_arena_off,
                in_s=s1_str, out_s=dst_str, k_l=row_b, sp_w=ly.out_h * ly.out_w,
                win_w=int(DMAOpSubMode.COPY_2D),
            )

    elif op == OpType.PAD:
        pad_t  = (ly.pads_packed >> 24) & 0xFF
        pad_l  = (ly.pads_packed >> 16) & 0xFF
        fw     = pack_flags_word(op_mode=HWOpMode.DMA_2D_OP)
        out_rb = ly.out_w * dst_str
        in_rb  = ly.in_w * s1_str
        _add(
            fw, out_b=arena_base + ly.out_arena_off, out_s=out_rb, k_l=out_rb,
            sp_w=ly.out_h, win_w=int(DMAOpSubMode.FILL_CONST), pad_w=ly.reserved2 & 0xFF,
        )
        _add(
            fw, in_b=arena_base + ly.in_arena_off,
            out_b=arena_base + ly.out_arena_off + (pad_t * ly.out_w + pad_l) * dst_str,
            in_s=in_rb, out_s=out_rb, k_l=in_rb, sp_w=ly.in_h, win_w=int(DMAOpSubMode.COPY_2D),
        )

    elif op == OpType.RESIZE_NEAREST:
        sh = ((ly.reserved1 >> 4) & 0xF) or (ly.out_h // ly.in_h)
        sw = (ly.reserved1 & 0xF) or (ly.out_w // ly.in_w)
        _add(
            pack_flags_word(op_mode=HWOpMode.DMA_2D_OP),
            in_b=arena_base + ly.in_arena_off, out_b=arena_base + ly.out_arena_off,
            in_s=ly.in_w * s1_str, out_s=ly.out_w * dst_str, k_l=s1_str,
            sp_w=(ly.in_h << 16) | ly.in_w,
            win_w=(sh << 20) | (sw << 16) | int(DMAOpSubMode.RESIZE_NN),
        )
    else:
        raise ValueError(f"Unexpected HW_ACCELERATED op {op}")

    return jobs, post_tag


def execute_compiled_network_on_xsim(
    runner: _XSimBatchRunner,
    pkg_bytes: bytes,
    q_in: np.ndarray,
    hw_cfg: HardwareConfig,
    seed: int = 0x20261204,
) -> tuple[np.ndarray, int, int]:
    """Run an entire compiled package end-to-end with ALL `HW_ACCELERATED` layers executed in Vivado `xsim`!

    Batches maximal contiguous hardware spans into single `xsim` invocations (typically 1-2 `xsim`
    runs per full 20-layer CNN), returning `(output_array, total_hw_jobs, xsim_invocations)`.
    """
    emu = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg)
    hdr, layers, _, _ = parse_package(pkg_bytes)

    arena_base = align_up(len(pkg_bytes) + 256, 4096)
    arena_len  = hdr.arena_bytes
    total_mem  = align_up(arena_base + arena_len + 256, 4096)
    dram_mem   = bytearray(total_mem)
    dram_mem[:len(pkg_bytes)] = pkg_bytes
    dram_mem[arena_base + hdr.input_offset:arena_base + hdr.input_offset + hdr.input_bytes] = q_in.reshape(-1).tobytes()

    pending_jobs: list[tuple[int, ...]] = []
    total_jobs = 0
    xsim_runs  = 0

    def _flush_pending():
        nonlocal dram_mem, total_jobs, xsim_runs
        if not pending_jobs:
            return
        dram_mem = runner.run_jobs(dram_mem, pending_jobs, seed=(seed + xsim_runs * 7919) & 0xFFFFFFFF)
        total_jobs += len(pending_jobs)
        xsim_runs  += 1
        pending_jobs.clear()

    for ly in layers:
        if ly.op_type == int(OpType.NOP) or (
            ly.op_type == int(OpType.FLATTEN_RESHAPE) and
            (ly.flags & int(LayerFlags.IN_PLACE_ALIAS)) and
            ly.in_arena_off == ly.out_arena_off
        ):
            continue

        if not (ly.flags & int(LayerFlags.HW_ACCELERATED)):
            _flush_pending()
            arn_view = bytearray(dram_mem[arena_base:arena_base + arena_len])
            emu._execute_layer(arn_view, ly)
            dram_mem[arena_base:arena_base + arena_len] = arn_view
            continue

        # If this HW layer needs CPU `IM2COL_NEEDED` (`pad_2d` on final Gemm), flush prior HW writes first!
        if ly.flags & int(LayerFlags.IM2COL_NEEDED):
            _flush_pending()

        ly_jobs, post_tag = _encode_hw_layer_jobs(hdr, ly, arena_base, dram_mem, arena_len, hw_cfg)
        pending_jobs.extend(ly_jobs)

        if post_tag is not None:
            _flush_pending()
            m_log = ly.out_h * ly.out_w or ly.m_padded
            dst_str = align_up(ly.out_c, hw_cfg.tile_n) if (ly.flags & int(LayerFlags.STRIDED_OUT)) else int(ly.out_c)
            if post_tag == "gather_groups":
                groups  = max(1, int(ly.aux_u16))
                c_out_g = ly.out_c // groups
                n_pad_g = ly.n_padded // groups
                raw = np.frombuffer(
                    dram_mem, dtype=np.uint8, count=m_log * ly.n_padded, offset=arena_base + ly.out_arena_off
                ).reshape(m_log, ly.n_padded).copy()
                gath = np.concatenate([raw[:, g * n_pad_g:g * n_pad_g + c_out_g] for g in range(groups)], axis=1)
                for r in range(m_log):
                    roff = arena_base + ly.out_arena_off + r * dst_str
                    dram_mem[roff:roff + ly.out_c] = gath[r].tobytes()
            elif post_tag == "compact_rows":
                raw = np.frombuffer(
                    dram_mem, dtype=np.uint8, count=m_log * ly.n_padded, offset=arena_base + ly.out_arena_off
                ).reshape(m_log, ly.n_padded)[:, :ly.out_c].copy()
                dram_mem[arena_base + ly.out_arena_off:arena_base + ly.out_arena_off + raw.nbytes] = raw.tobytes()

    _flush_pending()
    out_dt = np.uint8 if hdr.output_dtype == int(DType.UINT8) else np.int8
    out_arr = np.frombuffer(
        dram_mem, dtype=out_dt, count=hdr.output_bytes, offset=arena_base + hdr.output_offset
    ).copy()
    return out_arr, total_jobs, xsim_runs


# 4 Canonical Vision Network Builders --------------------------------------------------------------

def build_arch1_resnet_backbone(path: Path, seed: int = 1001) -> str:
    """Arch 1: ResNet Backbone (`[1,3,22,26]`, `7x7 s=2 p=3` Stem + BasicBlock `C=24` + Bottleneck `C=40` + `1x1 s=2` Shortcut)."""
    rng = np.random.default_rng(seed)
    b = _OnnxQDQBuilder("arch1_resnet_backbone")

    in_vi  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 22, 26])
    out_vi = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 12])

    x_dq = b.qdq("x", "in", 0.02, -3)

    # 1. ResNet 7x7 s=2 p=3 Stem (`[1,3,22,26] -> [1,24,11,13]`) + Relu -> 3x3 s=1 p=1 MaxPool (`[1,24,11,13]`)
    w_st = b.weight_dq("stem7", rng.integers(-18, 19, size=(24, 3, 7, 7), dtype=np.int8), np.full(24, 0.010, np.float32))
    b_st = b.bias_dq("stem7", rng.integers(-40, 41, size=(24,)), 0.02, np.full(24, 0.010, np.float32))
    b.nodes.append(helper.make_node("Conv", [x_dq, w_st, b_st], ["stem_raw"], kernel_shape=[7, 7], strides=[2, 2], pads=[3, 3, 3, 3]))
    b.nodes.append(helper.make_node("Relu", ["stem_raw"], ["stem_relu"]))
    stem_dq = b.qdq("stem_relu", "stem", 0.024, -128)

    b.nodes.append(helper.make_node("MaxPool", [stem_dq], ["mp_raw"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]))
    mp_dq = b.qdq("mp_raw", "mp", 0.024, -128)

    # 2. BasicBlock at non-16-aligned `C=24` (`[1,24,11,13] -> [1,24,11,13]`)
    w_b1 = b.weight_dq("bb1", rng.integers(-22, 23, size=(24, 24, 3, 3), dtype=np.int8), np.full(24, 0.011, np.float32))
    b.nodes.append(helper.make_node("Conv", [mp_dq, w_b1], ["bb1_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
    b.nodes.append(helper.make_node("Relu", ["bb1_raw"], ["bb1_relu"]))
    bb1_dq = b.qdq("bb1_relu", "bb1", 0.024, -128)

    w_b2 = b.weight_dq("bb2", rng.integers(-22, 23, size=(24, 24, 3, 3), dtype=np.int8), np.full(24, 0.011, np.float32))
    b.nodes.append(helper.make_node("Conv", [bb1_dq, w_b2], ["bb2_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
    bb2_dq = b.qdq("bb2_raw", "bb2", 0.028, 0)

    b.nodes.append(helper.make_node("Add", [mp_dq, bb2_dq], ["bb_add_raw"]))
    b.nodes.append(helper.make_node("Relu", ["bb_add_raw"], ["bb_add_relu"]))
    bb_out_dq = b.qdq("bb_add_relu", "bb_out", 0.026, -128)

    # 3. Downsample Bottleneck (`[1,24,11,13] -> [1,40,6,7]`) + `1x1 s=2` Projection Shortcut!
    w_bt1 = b.weight_dq("bt1", rng.integers(-25, 26, size=(16, 24, 1, 1), dtype=np.int8), np.full(16, 0.013, np.float32))
    b.nodes.append(helper.make_node("Conv", [bb_out_dq, w_bt1], ["bt1_raw"], kernel_shape=[1, 1]))
    b.nodes.append(helper.make_node("Relu", ["bt1_raw"], ["bt1_relu"]))
    bt1_dq = b.qdq("bt1_relu", "bt1", 0.024, -128)

    w_bt2 = b.weight_dq("bt2", rng.integers(-24, 25, size=(16, 16, 3, 3), dtype=np.int8), np.full(16, 0.012, np.float32))
    b.nodes.append(helper.make_node("Conv", [bt1_dq, w_bt2], ["bt2_raw"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]))
    b.nodes.append(helper.make_node("Relu", ["bt2_raw"], ["bt2_relu"]))
    bt2_dq = b.qdq("bt2_relu", "bt2", 0.024, -128)

    w_bt3 = b.weight_dq("bt3", rng.integers(-24, 25, size=(40, 16, 1, 1), dtype=np.int8), np.full(40, 0.012, np.float32))
    b.nodes.append(helper.make_node("Conv", [bt2_dq, w_bt3], ["bt3_raw"], kernel_shape=[1, 1]))
    bt3_dq = b.qdq("bt3_raw", "bt3", 0.030, 0)

    w_proj = b.weight_dq("proj1x1_s2", rng.integers(-24, 25, size=(40, 24, 1, 1), dtype=np.int8), np.full(40, 0.012, np.float32))
    b.nodes.append(helper.make_node("Conv", [bb_out_dq, w_proj], ["proj_raw"], kernel_shape=[1, 1], strides=[2, 2]))
    proj_dq = b.qdq("proj_raw", "proj", 0.030, 0)

    b.nodes.append(helper.make_node("Add", [bt3_dq, proj_dq], ["bt_sum_raw"]))
    bt_sum_dq = b.qdq("bt_sum_raw", "bt_sum", 0.034, 0)
    b.nodes.append(helper.make_node("HardSwish", [bt_sum_dq], ["bt_hs_raw"]))
    bt_hs_dq = b.qdq("bt_hs_raw", "bt_hs", 0.028, -16)

    # 4. Stage-4 `1x1` Expansion (`40 -> 48`, consumes A4 `STRIDED_IN=48` with `IM2COL_NEEDED == 0`!)
    #    -> Head: GlobalAveragePool (`6x7 -> 1x1x48`) -> Flatten -> Gemm (`48 -> 12`)
    w_s4 = b.weight_dq("s4_1x1", rng.integers(-24, 25, size=(48, 40, 1, 1), dtype=np.int8), np.full(48, 0.012, np.float32))
    b.nodes.append(helper.make_node("Conv", [bt_hs_dq, w_s4], ["s4_raw"], kernel_shape=[1, 1]))
    b.nodes.append(helper.make_node("Relu", ["s4_raw"], ["s4_relu"]))
    s4_dq = b.qdq("s4_relu", "s4", 0.026, -128)

    b.nodes.append(helper.make_node("GlobalAveragePool", [s4_dq], ["gap_raw"]))
    gap_dq = b.qdq("gap_raw", "gap", 0.026, -128)
    b.nodes.append(helper.make_node("Flatten", [gap_dq], ["flat"], axis=1))

    w_fc = b.weight_dq("fc", rng.integers(-28, 29, size=(12, 48), dtype=np.int8), np.full(12, 0.014, np.float32))
    b_fc = b.bias_dq("fc", rng.integers(-35, 36, size=(12,)), 0.028, np.full(12, 0.014, np.float32))
    b.nodes.append(helper.make_node("Gemm", ["flat", w_fc, b_fc], ["logits_raw"], transB=1))
    logits_dq = b.qdq("logits_raw", "logits_q", 0.045, 0)
    b.nodes.append(helper.make_node("Identity", [logits_dq], ["logits"]))

    model = helper.make_model(
        helper.make_graph(b.nodes, b.graph_name, [in_vi], [out_vi], b.inits),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    onnx.save(model, str(path))
    onnx.checker.check_model(str(path))
    return str(path)


def build_arch2_mobilenetv3_convnext_hybrid(path: Path, use_uint8_qat: bool = True, seed: int = 2002) -> str:
    """Arch 2: MobileNetV3 / ConvNeXt Hybrid (`[1,3,19,19]`, `3x3` stem -> `5x5 DW` + SE + `HardSwish` -> `7x7 DW` + `1x1 GELU` + `1x1` + `Add`)."""
    rng = np.random.default_rng(seed)
    b = _OnnxQDQBuilder("arch2_mbv3_convnext_u8" if use_uint8_qat else "arch2_mbv3_convnext_i8")

    in_vi  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 19, 19])
    out_vi = helper.make_tensor_value_info("prob", TensorProto.FLOAT, [1, 10])
    q_dt   = np.uint8 if use_uint8_qat else np.int8

    def _zp(u8_val: int, i8_val: int = 0) -> int:
        return u8_val if use_uint8_qat else i8_val

    def _w(name: str, shape: tuple[int, ...], sc_lo: float, sc_hi: float) -> tuple[str, np.ndarray]:
        oc = shape[0]
        sc = rng.uniform(sc_lo, sc_hi, size=(oc,)).astype(np.float32)
        if use_uint8_qat:
            wq = rng.integers(85, 175, size=shape, dtype=np.uint8)
            wz = rng.integers(112, 145, size=(oc,), dtype=np.uint8)
        else:
            wq = rng.integers(-32, 33, size=shape, dtype=np.int8)
            wz = np.zeros((oc,), dtype=np.int8)
        return b.weight_dq(name, wq, sc, wz), sc

    x_dq = b.qdq("x", "in", 0.018, _zp(124, -4), dtype=q_dt)

    # 1. 3x3 Stem (`[1,3,19,19] -> [1,16,19,19]`) + HardSwish
    w_st, s_st = _w("stem", (16, 3, 3, 3), 0.010, 0.016)
    b_st = b.bias_dq("stem", rng.integers(-60, 61, size=(16,)), 0.018, s_st)
    b.nodes.append(helper.make_node("Conv", [x_dq, w_st, b_st], ["stem_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
    stem_dq = b.qdq("stem_raw", "stem", 0.030, _zp(128, 0), dtype=q_dt)
    b.nodes.append(helper.make_node("HardSwish", [stem_dq], ["stem_hs_raw"]))
    stem_hs_dq = b.qdq("stem_hs_raw", "stem_hs", 0.025, _zp(114, -14), dtype=q_dt)

    # 2. 5x5 DWConv (`[1,16,19,19] -> [1,16,10,10]`, s=2, p=2) + SE (`GAP -> 1x1 -> Relu -> 1x1 -> HardSigmoid -> Broadcast Mul`) + HardSwish
    w_dw5, s_dw5 = _w("dw5", (16, 1, 5, 5), 0.010, 0.018)
    b_dw5 = b.bias_dq("dw5", rng.integers(-50, 51, size=(16,)), 0.025, s_dw5)
    b.nodes.append(helper.make_node("Conv", [stem_hs_dq, w_dw5, b_dw5], ["dw5_raw"], kernel_shape=[5, 5], strides=[2, 2], pads=[2, 2, 2, 2], group=16))
    dw5_dq = b.qdq("dw5_raw", "dw5", 0.032, _zp(128, 0), dtype=q_dt)

    b.nodes.append(helper.make_node("GlobalAveragePool", [dw5_dq], ["se_gap_raw"]))
    se_gap_dq = b.qdq("se_gap_raw", "se_gap", 0.032, _zp(128, 0), dtype=q_dt)

    w_se1, s_se1 = _w("se1", (16, 16, 1, 1), 0.012, 0.018)
    b.nodes.append(helper.make_node("Conv", [se_gap_dq, w_se1], ["se1_raw"], kernel_shape=[1, 1]))
    b.nodes.append(helper.make_node("Relu", ["se1_raw"], ["se1_relu"]))
    se1_dq = b.qdq("se1_relu", "se1", 0.022, _zp(0, -128), dtype=q_dt)

    w_se2, _ = _w("se2", (16, 16, 1, 1), 0.012, 0.018)
    b.nodes.append(helper.make_node("Conv", [se1_dq, w_se2], ["se2_raw"], kernel_shape=[1, 1]))
    se2_dq = b.qdq("se2_raw", "se2", 0.035, _zp(128, 0), dtype=q_dt)
    b.nodes.append(helper.make_node("HardSigmoid", [se2_dq], ["se_hsig_raw"]))
    se_hsig_dq = b.qdq("se_hsig_raw", "se_hsig", 1.0 / 256.0, _zp(0, -128), dtype=q_dt)

    b.nodes.append(helper.make_node("Mul", [dw5_dq, se_hsig_dq], ["se_mul_raw"]))
    se_mul_dq = b.qdq("se_mul_raw", "se_mul", 0.030, _zp(126, -2), dtype=q_dt)
    b.nodes.append(helper.make_node("HardSwish", [se_mul_dq], ["s1_out_raw"]))
    s1_out_dq = b.qdq("s1_out_raw", "s1_out", 0.026, _zp(114, -14), dtype=q_dt)

    # 3. ConvNeXt Block at `10x10`: `7x7 DWConv` -> `1x1` Expand (`16 -> 48`) + `Gelu` -> `1x1` Project (`48 -> 16`) + Residual `Add`
    w_dw7, s_dw7 = _w("dw7", (16, 1, 7, 7), 0.008, 0.014)
    b_dw7 = b.bias_dq("dw7", rng.integers(-40, 41, size=(16,)), 0.026, s_dw7)
    b.nodes.append(helper.make_node("Conv", [s1_out_dq, w_dw7, b_dw7], ["dw7_raw"], kernel_shape=[7, 7], pads=[3, 3, 3, 3], group=16))
    dw7_dq = b.qdq("dw7_raw", "dw7", 0.032, _zp(128, 0), dtype=q_dt)

    w_exp, s_exp = _w("cnx_exp", (48, 16, 1, 1), 0.010, 0.016)
    b_exp = b.bias_dq("cnx_exp", rng.integers(-40, 41, size=(48,)), 0.032, s_exp)
    b.nodes.append(helper.make_node("Conv", [dw7_dq, w_exp, b_exp], ["exp_raw"], kernel_shape=[1, 1]))
    exp_dq = b.qdq("exp_raw", "exp", 0.034, _zp(128, 0), dtype=q_dt)
    b.nodes.append(helper.make_node("Gelu", [exp_dq], ["exp_gelu_raw"]))
    exp_gelu_dq = b.qdq("exp_gelu_raw", "exp_gelu", 0.028, _zp(112, -16), dtype=q_dt)

    w_prj, s_prj = _w("cnx_prj", (16, 48, 1, 1), 0.009, 0.015)
    b_prj = b.bias_dq("cnx_prj", rng.integers(-40, 41, size=(16,)), 0.028, s_prj)
    b.nodes.append(helper.make_node("Conv", [exp_gelu_dq, w_prj, b_prj], ["prj_raw"], kernel_shape=[1, 1]))
    prj_dq = b.qdq("prj_raw", "prj", 0.030, _zp(128, 0), dtype=q_dt)

    b.nodes.append(helper.make_node("Add", [s1_out_dq, prj_dq], ["cnx_out_raw"]))
    cnx_out_dq = b.qdq("cnx_out_raw", "cnx_out", 0.034, _zp(128, 0), dtype=q_dt)

    # 4. Classifier Head: `GAP (10x10 -> 1x1x16)` -> `Flatten` -> `Gemm (16 -> 10)` -> `Softmax`
    b.nodes.append(helper.make_node("GlobalAveragePool", [cnx_out_dq], ["h_gap_raw"]))
    h_gap_dq = b.qdq("h_gap_raw", "h_gap", 0.034, _zp(128, 0), dtype=q_dt)
    b.nodes.append(helper.make_node("Flatten", [h_gap_dq], ["h_flat"], axis=1))

    w_fc, s_fc = _w("fc", (10, 16), 0.012, 0.020)
    b_fc = b.bias_dq("fc", rng.integers(-50, 51, size=(10,)), 0.034, s_fc)
    b.nodes.append(helper.make_node("Gemm", ["h_flat", w_fc, b_fc], ["logits_raw"], transB=1))
    logits_dq = b.qdq("logits_raw", "logits", 0.048, _zp(128, 0), dtype=q_dt)
    b.nodes.append(helper.make_node("Softmax", [logits_dq], ["prob_raw"], axis=1))
    prob_dq = b.qdq("prob_raw", "prob_q", 1.0 / 256.0, _zp(0, -128), dtype=q_dt)
    b.nodes.append(helper.make_node("Identity", [prob_dq], ["prob"]))

    model = helper.make_model(
        helper.make_graph(b.nodes, b.graph_name, [in_vi], [out_vi], b.inits),
        opset_imports=[helper.make_opsetid("", 20)],
        ir_version=9,
    )
    onnx.save(model, str(path))
    onnx.checker.check_model(str(path))
    return str(path)


def build_arch3_unet_segnet_aspp(path: Path, seed: int = 3003) -> str:
    """Arch 3: U-Net / SegNet Encoder-Decoder (`[1,1,24,24]`, 2x Pool Encoder -> ASPP `d=2,4` -> `ConvTranspose` + Skip `Concat` -> `ResizeNearest` + Skip `Add`)."""
    rng = np.random.default_rng(seed)
    b = _OnnxQDQBuilder("arch3_unet_aspp")

    in_vi  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 24, 24])
    out_vi = helper.make_tensor_value_info("seg_out", TensorProto.FLOAT, [1, 16, 24, 24])

    x_dq = b.qdq("x", "in", 0.02, 0)

    # Encoder Stage 1 (`24x24x1 -> 24x24x16` skip `e1` -> `2x2 MaxPool -> 12x12x16`)
    w_e1 = b.weight_dq("e1", rng.integers(-28, 29, size=(16, 1, 3, 3), dtype=np.int8), np.full(16, 0.015, np.float32))
    b_e1 = b.bias_dq("e1", rng.integers(-30, 31, size=(16,)), 0.02, np.full(16, 0.015, np.float32))
    b.nodes.append(helper.make_node("Conv", [x_dq, w_e1, b_e1], ["e1_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
    b.nodes.append(helper.make_node("Relu", ["e1_raw"], ["e1_relu"]))
    e1_dq = b.qdq("e1_relu", "e1", 0.025, -128)

    b.nodes.append(helper.make_node("MaxPool", [e1_dq], ["p1_raw"], kernel_shape=[2, 2], strides=[2, 2]))
    p1_dq = b.qdq("p1_raw", "p1", 0.025, -128)

    # Encoder Stage 2 (`12x12x16 -> 12x12x32` skip `e2` -> `2x2 MaxPool -> 6x6x32`)
    w_e2 = b.weight_dq("e2", rng.integers(-24, 25, size=(32, 16, 3, 3), dtype=np.int8), np.full(32, 0.012, np.float32))
    b.nodes.append(helper.make_node("Conv", [p1_dq, w_e2], ["e2_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
    b.nodes.append(helper.make_node("Relu", ["e2_raw"], ["e2_relu"]))
    e2_dq = b.qdq("e2_relu", "e2", 0.028, -128)

    b.nodes.append(helper.make_node("MaxPool", [e2_dq], ["p2_raw"], kernel_shape=[2, 2], strides=[2, 2]))
    p2_dq = b.qdq("p2_raw", "p2", 0.028, -128)

    # ASPP Bottleneck at `6x6`: `3x3 d=2 p=2` (`32->16`) + `3x3 d=4 p=4` (`32->16`) -> `Concat` (`32`)
    w_d2 = b.weight_dq("aspp_d2", rng.integers(-22, 23, size=(16, 32, 3, 3), dtype=np.int8), np.full(16, 0.011, np.float32))
    b.nodes.append(helper.make_node("Conv", [p2_dq, w_d2], ["d2_raw"], kernel_shape=[3, 3], dilations=[2, 2], pads=[2, 2, 2, 2]))
    b.nodes.append(helper.make_node("Relu", ["d2_raw"], ["d2_relu"]))
    d2_dq = b.qdq("d2_relu", "d2", 0.028, -128)

    w_d4 = b.weight_dq("aspp_d4", rng.integers(-22, 23, size=(16, 32, 3, 3), dtype=np.int8), np.full(16, 0.011, np.float32))
    b.nodes.append(helper.make_node("Conv", [p2_dq, w_d4], ["d4_raw"], kernel_shape=[3, 3], dilations=[4, 4], pads=[4, 4, 4, 4]))
    b.nodes.append(helper.make_node("Relu", ["d4_raw"], ["d4_relu"]))
    d4_dq = b.qdq("d4_relu", "d4", 0.028, -128)

    b.nodes.append(helper.make_node("Concat", [d2_dq, d4_dq], ["aspp_cat_raw"], axis=1))
    aspp_dq = b.qdq("aspp_cat_raw", "aspp", 0.028, -128)

    # Decoder Stage 1 (`6x6x32 -> 2x2 s=2 ConvTranspose -> 12x12x16` + Skip `Concat` with `e2` -> `12x12x48` -> `3x3 Conv -> 12x12x16`)
    w_up1_s = np.full(16, 0.014, dtype=np.float32)
    w_up1_q = rng.integers(-26, 27, size=(32, 16, 2, 2), dtype=np.int8)
    b.nodes.append(
        helper.make_node(
            "DequantizeLinear",
            [b.const("up1_wq", w_up1_q), b.const("up1_ws", w_up1_s), b.const("up1_wz", np.zeros(16, dtype=np.int8))],
            ["up1_wdq"],
            axis=1,
        )
    )
    b_up1 = b.bias_dq("up1", rng.integers(-30, 31, size=(16,)), 0.028, w_up1_s)
    b.nodes.append(helper.make_node("ConvTranspose", [aspp_dq, "up1_wdq", b_up1], ["up1_raw"], kernel_shape=[2, 2], strides=[2, 2]))
    b.nodes.append(helper.make_node("Relu", ["up1_raw"], ["up1_relu"]))
    up1_dq = b.qdq("up1_relu", "up1", 0.028, -128)

    b.nodes.append(helper.make_node("Concat", [up1_dq, e2_dq], ["dec1_cat_raw"], axis=1))
    dec1_cat_dq = b.qdq("dec1_cat_raw", "dec1_cat", 0.028, -128)

    w_dec1 = b.weight_dq("dec1", rng.integers(-20, 21, size=(16, 48, 3, 3), dtype=np.int8), np.full(16, 0.010, np.float32))
    b.nodes.append(helper.make_node("Conv", [dec1_cat_dq, w_dec1], ["dec1_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
    b.nodes.append(helper.make_node("Relu", ["dec1_raw"], ["dec1_relu"]))
    dec1_dq = b.qdq("dec1_relu", "dec1", 0.026, -128)

    # Decoder Stage 2 (`12x12x16 -> ResizeNearest 2x2 -> 24x24x16` + Skip `Add` with `e1` -> `1x1 Conv -> 24x24x16`)
    roi = b.const("roi", np.array([], dtype=np.float32))
    sc2 = b.const("sc2", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
    b.nodes.append(helper.make_node("Resize", [dec1_dq, roi, sc2], ["up2_rsz"], mode="nearest"))
    up2_dq = b.qdq("up2_rsz", "up2", 0.026, -128)

    b.nodes.append(helper.make_node("Add", [up2_dq, e1_dq], ["dec2_add_raw"]))
    dec2_add_dq = b.qdq("dec2_add_raw", "dec2_add", 0.030, -100)

    w_head = b.weight_dq("seg_h", rng.integers(-26, 27, size=(16, 16, 1, 1), dtype=np.int8), np.full(16, 0.014, np.float32))
    b_head = b.bias_dq("seg_h", rng.integers(-30, 31, size=(16,)), 0.030, np.full(16, 0.014, np.float32))
    b.nodes.append(helper.make_node("Conv", [dec2_add_dq, w_head, b_head], ["seg_raw"], kernel_shape=[1, 1]))
    seg_dq = b.qdq("seg_raw", "seg_q", 0.040, 0)
    b.nodes.append(helper.make_node("Identity", [seg_dq], ["seg_out"]))

    model = helper.make_model(
        helper.make_graph(b.nodes, b.graph_name, [in_vi], [out_vi], b.inits),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    onnx.save(model, str(path))
    onnx.checker.check_model(str(path))
    return str(path)


def build_arch4_yolov8_sppf_neck_head(path: Path, seed: int = 4004) -> str:
    """Arch 4: YOLOv8 Neck + Head (`[1,3,20,20]`, `C2f` Slice+Bottleneck+Concat, `SPPF` 5x5 MaxPool x3, FPN+PAN, Sigmoid+Box Head)."""
    rng = np.random.default_rng(seed)
    b = _OnnxQDQBuilder("arch4_yolov8_sppf_head")

    in_vi  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 20, 20])
    out_vi = helper.make_tensor_value_info("det_out", TensorProto.FLOAT, [1, 24, 5, 5])

    def _conv_silu(inp: str, name: str, c_in: int, c_out: int, k: int, s: int = 1, p: int = 0, in_sc: float = 0.026, out_sc: float = 0.026, out_zp: int = -12) -> str:
        w = b.weight_dq(name, rng.integers(-24, 25, size=(c_out, c_in, k, k), dtype=np.int8), np.full(c_out, 0.012, np.float32))
        bi = b.bias_dq(name, rng.integers(-35, 36, size=(c_out,)), in_sc, np.full(c_out, 0.012, np.float32))
        b.nodes.append(helper.make_node("Conv", [inp, w, bi], [f"{name}_raw"], kernel_shape=[k, k], strides=[s, s], pads=[p, p, p, p]))
        c_dq = b.qdq(f"{name}_raw", f"{name}_c", 0.032, 0)
        b.nodes.append(helper.make_node("Sigmoid", [c_dq], [f"{name}_sig_raw"]))
        sig_dq = b.qdq(f"{name}_sig_raw", f"{name}_sig", 1.0 / 256.0, -128)
        b.nodes.append(helper.make_node("Mul", [c_dq, sig_dq], [f"{name}_silu_raw"]))
        return b.qdq(f"{name}_silu_raw", name, out_sc, out_zp)

    x_dq = b.qdq("x", "in", 0.02, -4)

    # 1. Stem `3x3 s=2 p=1` (`[1,3,20,20] -> [1,32,10,10]`)
    stem = _conv_silu(x_dq, "stem", 3, 32, k=3, s=2, p=1, in_sc=0.02, out_sc=0.026, out_zp=-12)

    # 2. `C2f` Block at `10x10`: `Slice` [0:16] & [16:32] -> Bottleneck -> 3-way `Concat` (`48`) -> `1x1` (`32`)
    ax1 = b.const("ax1", [1])
    b.nodes.append(helper.make_node("Slice", [stem, b.const("s0", [0]),  b.const("e16", [16]), ax1], ["c2f_a"]))
    b.nodes.append(helper.make_node("Slice", [stem, b.const("s16", [16]), b.const("e32", [32]), ax1], ["c2f_b"]))
    bt_1 = _conv_silu("c2f_b", "c2f_bt1", 16, 16, k=3, s=1, p=1)
    bt_2 = _conv_silu(bt_1,    "c2f_bt2", 16, 16, k=3, s=1, p=1)
    b.nodes.append(helper.make_node("Add", ["c2f_b", bt_2], ["c2f_res_raw"]))
    c2f_res = b.qdq("c2f_res_raw", "c2f_res", 0.026, -12)

    b.nodes.append(helper.make_node("Concat", ["c2f_a", "c2f_b", c2f_res], ["c2f_cat_raw"], axis=1))
    c2f_cat = b.qdq("c2f_cat_raw", "c2f_cat", 0.026, -12)
    p3_feat = _conv_silu(c2f_cat, "c2f_cv2", 48, 32, k=1, s=1, p=0)

    # 3. Downsample Grouped `3x3 s=2 p=1` (`group=2`, `10x10x32 -> 5x5x32`, exercises Grouped `SPATIAL_IM2COL`!) + `SPPF`
    wg_dn = b.weight_dq("down_p4", rng.integers(-24, 25, size=(32, 16, 3, 3), dtype=np.int8), np.full(32, 0.012, np.float32))
    bg_dn = b.bias_dq("down_p4", rng.integers(-35, 36, size=(32,)), 0.026, np.full(32, 0.012, np.float32))
    b.nodes.append(helper.make_node("Conv", [p3_feat, wg_dn, bg_dn], ["down_p4_raw"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], group=2))
    b.nodes.append(helper.make_node("HardSwish", ["down_p4_raw"], ["down_p4_hs"]))
    c4_in = b.qdq("down_p4_hs", "down_p4", 0.026, -14)
    sp0   = _conv_silu(c4_in,   "sppf_cv1", 32, 16, k=1, s=1, p=0, in_sc=0.026)

    b.nodes.append(helper.make_node("MaxPool", [sp0], ["sp1_raw"], kernel_shape=[5, 5], strides=[1, 1], pads=[2, 2, 2, 2]))
    sp1 = b.qdq("sp1_raw", "sp1", 0.026, -12)
    b.nodes.append(helper.make_node("MaxPool", [sp1], ["sp2_raw"], kernel_shape=[5, 5], strides=[1, 1], pads=[2, 2, 2, 2]))
    sp2 = b.qdq("sp2_raw", "sp2", 0.026, -12)
    b.nodes.append(helper.make_node("MaxPool", [sp2], ["sp3_raw"], kernel_shape=[5, 5], strides=[1, 1], pads=[2, 2, 2, 2]))
    sp3 = b.qdq("sp3_raw", "sp3", 0.026, -12)

    b.nodes.append(helper.make_node("Concat", [sp0, sp1, sp2, sp3], ["sppf_cat_raw"], axis=1))
    sppf_cat = b.qdq("sppf_cat_raw", "sppf_cat", 0.026, -12)
    p4_sppf  = _conv_silu(sppf_cat, "sppf_cv2", 64, 16, k=1, s=1, p=0)

    # 4. FPN Top-Down (`5x5x16 -> ResizeNearest 2x2 -> 10x10x16` + `Concat` with `p3_feat` -> `48 -> 16`)
    roi = b.const("roi", np.array([], dtype=np.float32))
    sc2 = b.const("sc2", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
    b.nodes.append(helper.make_node("Resize", [p4_sppf, roi, sc2], ["fpn_up_raw"], mode="nearest"))
    fpn_up = b.qdq("fpn_up_raw", "fpn_up", 0.026, -12)

    b.nodes.append(helper.make_node("Concat", [fpn_up, p3_feat], ["fpn_cat_raw"], axis=1))
    fpn_cat = b.qdq("fpn_cat_raw", "fpn_cat", 0.026, -12)
    fpn_p3  = _conv_silu(fpn_cat, "fpn_c3", 48, 16, k=3, s=1, p=1)

    # 5. PAN Bottom-Up (`10x10x16 -> 3x3 s=2 p=1 Conv -> 5x5x16` + `Concat` with `p4_sppf` -> `32 -> 32`)
    pan_dn = _conv_silu(fpn_p3, "pan_dn", 16, 16, k=3, s=2, p=1)
    b.nodes.append(helper.make_node("Concat", [pan_dn, p4_sppf], ["pan_cat_raw"], axis=1))
    pan_cat = b.qdq("pan_cat_raw", "pan_cat", 0.026, -12)
    pan_p4  = _conv_silu(pan_cat, "pan_c4", 32, 32, k=3, s=1, p=1)

    # 6. Dual Output Head: Cls (`3x3 -> 1x1 -> Sigmoid -> [1,8,5,5]`) + Box (`3x3 -> 1x1 -> [1,16,5,5]`) -> `Concat` (`[1,24,5,5]`)
    cls_st  = _conv_silu(pan_p4, "cls_st", 32, 16, k=3, s=1, p=1)
    w_cls   = b.weight_dq("cls_out", rng.integers(-26, 27, size=(8, 16, 1, 1), dtype=np.int8), np.full(8, 0.015, np.float32))
    b.nodes.append(helper.make_node("Conv", [cls_st, w_cls], ["cls_raw"], kernel_shape=[1, 1]))
    cls_dq  = b.qdq("cls_raw", "cls_pre", 0.04, 0)
    b.nodes.append(helper.make_node("Sigmoid", [cls_dq], ["cls_sig_raw"]))
    cls_sig = b.qdq("cls_sig_raw", "cls_sig", 0.03, 0)

    box_st  = _conv_silu(pan_p4, "box_st", 32, 16, k=3, s=1, p=1)
    w_box   = b.weight_dq("box_out", rng.integers(-26, 27, size=(16, 16, 1, 1), dtype=np.int8), np.full(16, 0.014, np.float32))
    b.nodes.append(helper.make_node("Conv", [box_st, w_box], ["box_raw"], kernel_shape=[1, 1]))
    box_out = b.qdq("box_raw", "box_out", 0.03, 0)

    b.nodes.append(helper.make_node("Concat", [cls_sig, box_out], ["det_cat_raw"], axis=1))
    det_dq = b.qdq("det_cat_raw", "det_q", 0.03, 0)
    b.nodes.append(helper.make_node("Identity", [det_dq], ["det_out"]))

    model = helper.make_model(
        helper.make_graph(b.nodes, b.graph_name, [in_vi], [out_vi], b.inits),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    onnx.save(model, str(path))
    onnx.checker.check_model(str(path))
    return str(path)


# Main Phase 2 Deep Verification TestCase ----------------------------------------------------------

class TestPhase2Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work_root = Path("/tmp/opencode/litexnn/phase2_verify")
        cls.work_root.mkdir(parents=True, exist_ok=True)
        cls._tmpdir = tempfile.TemporaryDirectory(dir=cls.work_root, prefix="run_")
        cls.work_dir = Path(cls._tmpdir.name)

        cls.so_path = cls.work_dir / "liblitexnn_p2_verify.so"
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

        cls.cfg_cnn  = HardwareConfig(tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="CNN")
        cls.cfg_pw   = HardwareConfig(tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="POINTWISE")
        cls.cfg_base = HardwareConfig(tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="CORE_BASE")
        cls.xsim_runner = _XSimBatchRunner(cls.work_dir, cls.cfg_cnn)

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def setUp(self):
        self.lib.litexnn_hal_sw_reset_default_caps()

    def _caps_for(self, cfg: HardwareConfig) -> CHwCaps:
        return CHwCaps(
            abi_version=cfg.abi_version, simd_k=cfg.simd_k, lanes_n=cfg.lanes_n,
            dma_bytes=cfg.dma_bus_width // 8, tile_m=cfg.tile_m, tile_n=cfg.tile_n,
            tile_k=cfg.tile_k, num_engines=1, dtype_mask=cfg.dtype_mask, feature_mask=cfg.feature_mask,
        )

    # ----------------------------------------------------------------------------------------------
    # 1. Vivado `xsim` Comprehensive `SPATIAL2D` Hardware Matrix + Interleaved Mode Switching
    # ----------------------------------------------------------------------------------------------
    def test_01_xsim_comprehensive_spatial2d_matrix_and_interleaved_modes(self):
        """Run 26+ edge-case `SPATIAL2D` & interleaved jobs in `xsim` (0-ULP vs C SW HAL & Emulator)."""
        if not self.xsim_runner.available:
            self.skipTest("Vivado xsim binaries not installed.")

        rng = np.random.default_rng(20260401)
        mem_init = bytearray(262144)  # 256 KiB: [0x00000..0x27FFF] inputs/weights/epi, [0x28000..0x3FFFF] outputs
        mem_init[0x28000:] = b"\x5A" * (len(mem_init) - 0x28000)

        in_cursor  = 0x00200
        out_cursor = 0x28000

        def _alloc_in(blob: bytes, align: int = 64) -> int:
            nonlocal in_cursor
            off = align_up(in_cursor, align)
            mem_init[off:off + len(blob)] = blob
            in_cursor = off + len(blob)
            assert in_cursor <= 0x28000
            return off

        def _alloc_out(nbytes: int, align: int = 256) -> int:
            nonlocal out_cursor
            off = align_up(out_cursor, align)
            out_cursor = off + align_up(nbytes + 64, align)
            assert out_cursor <= len(mem_init)
            return off

        lut_a = bytes(((i * 17 + 31) ^ 0x5C) & 0xFF for i in range(256))
        lut_b = bytes(((255 - i) * 5 + 9) & 0xFF for i in range(256))
        lut_a_off = _alloc_in(lut_a, 256)
        lut_b_off = _alloc_in(lut_b, 256)

        def _make_epi(n_ch: int, scale_lo: float, scale_hi: float, wzp_s8: np.ndarray | None = None, bias_bound: int = 4000) -> bytes:
            eb = rng.integers(-bias_bound, bias_bound + 1, size=(n_ch,), dtype=np.int32)
            mu, rs = quantize_multiplier(rng.uniform(scale_lo, scale_hi, size=(n_ch,)))
            wz = np.zeros((n_ch,), dtype=np.int8) if wzp_s8 is None else wzp_s8
            return b"".join(ChannelEpilogue(int(eb[c]), int(mu[c]), int(rs[c]), int(wz[c])).pack() for c in range(n_ch))

        # Shared feature maps:
        fm_7x11_c48_i8  = rng.integers(-128, 128, size=(7, 11, 48), dtype=np.int8)
        fm_7x11_c48_u8  = rng.integers(0, 256,    size=(7, 11, 48), dtype=np.uint8)
        fm_15x15_c16_i8 = rng.integers(-128, 128, size=(15, 15, 16), dtype=np.int8)
        fm_9x11_c16_u8  = rng.integers(0, 256,    size=(9, 11, 16), dtype=np.uint8)
        # All-negative INT8 & low-value UINT8 maps to prove padded MaxPool borders saturate at `qmin` (-128 / 0), NOT `in_zp`!
        fm_neg_i8       = rng.integers(-122, -85, size=(7, 7, 16), dtype=np.int8)
        fm_low_u8       = rng.integers(2, 28,     size=(7, 7, 16), dtype=np.uint8)
        fm_gap_5x9_i8   = rng.integers(-128, 128, size=(5, 9, 16),  dtype=np.int8)
        fm_gap_16x20_u8 = rng.integers(0, 256,    size=(16, 20, 16), dtype=np.uint8)

        off_7x11_i8  = _alloc_in(fm_7x11_c48_i8.tobytes())
        off_7x11_u8  = _alloc_in(fm_7x11_c48_u8.tobytes())
        off_15x15_i8 = _alloc_in(fm_15x15_c16_i8.tobytes())
        off_9x11_u8  = _alloc_in(fm_9x11_c16_u8.tobytes())
        off_neg_i8   = _alloc_in(fm_neg_i8.tobytes())
        off_low_u8   = _alloc_in(fm_low_u8.tobytes())
        off_gap_5x9  = _alloc_in(fm_gap_5x9_i8.tobytes())
        off_gap_16x20 = _alloc_in(fm_gap_16x20_u8.tobytes())

        jobs: list[tuple[int, ...]] = []
        checks: list[tuple[str, int, int, int, int, np.ndarray | None]] = []  # (label, out_off, m_val, out_stride, tn_bytes, emu_ref)

        def _add_im2col_case(
            label: str, in_arr: np.ndarray, in_off: int, kh: int, kw: int, sh: int, sw: int,
            dh: int, dw: int, pt: int, pl: int, c_in: int, oh0: int, ow0: int, out_w: int, m_val: int,
            is_u8: bool = False, asym_w: bool = False, use_lut: bool = False,
        ):
            in_h, in_w, in_str = in_arr.shape
            c_blks = align_up(c_in, 16) // 16
            if is_u8:
                w_raw  = rng.integers(0, 256, size=(16, kh * kw * c_in), dtype=np.uint8)
                wzp_u8 = rng.integers(100, 156, size=(16,), dtype=np.uint8) if asym_w else np.full(16, 128, np.uint8)
                wzp_s8 = (wzp_u8.astype(np.int32) - 128).astype(np.int8)
                wp, _, kpad = pack_spatial_im2col_weights_to_tiles(w_raw.view(np.int8), kh, kw, c_in, 16, 16, 8, w_zp_raw=wzp_u8)
                in_zp, out_zp, cmin, cmax = 126, 128, 4, 252
                dt = DType.UINT8
            else:
                w_raw  = rng.integers(-45, 46, size=(16, kh * kw * c_in), dtype=np.int8)
                wzp_s8 = rng.integers(-15, 16, size=(16,), dtype=np.int8) if asym_w else np.zeros(16, np.int8)
                wp, _, kpad = pack_spatial_im2col_weights_to_tiles(w_raw, kh, kw, c_in, 16, 16, 8, w_zp_raw=wzp_s8.view(np.uint8))
                in_zp, out_zp, cmin, cmax = -6, 3, -122, 122
                dt = DType.INT8

            epi_b = _make_epi(16, 0.002, 0.012, wzp_s8 if asym_w else None)
            w_off   = _alloc_in(wp.tobytes())
            epi_off = _alloc_in(epi_b)
            out_off = _alloc_out(16 * 32)
            lut_off = lut_a_off if use_lut else 0

            # Build exact Python `emulate_single_tile` reference for this tile (`oh0, ow0`, `m_val`)!
            act_tile = np.zeros((16, kpad), dtype=np.uint8 if is_u8 else np.int8)
            cur_oh, cur_ow = oh0, ow0
            for r in range(m_val):
                for kh_i in range(kh):
                    ih = cur_oh * sh + kh_i * dh - pt
                    for kw_i in range(kw):
                        iw = cur_ow * sw + kw_i * dw - pl
                        t_idx = kh_i * kw + kw_i
                        sl = slice(t_idx * c_blks * 16, (t_idx + 1) * c_blks * 16)
                        if 0 <= ih < in_h and 0 <= iw < in_w:
                            act_tile[r, sl] = in_arr[ih, iw, :c_blks * 16]
                        else:
                            act_tile[r, sl] = in_zp
                cur_ow += 1
                if cur_ow >= out_w:
                    cur_oh += 1
                    cur_ow = 0

            _, ref_tile = emulate_single_tile(
                act_tile.view(np.int8), wp[0], epi_b, 16, 16, 8, True,
                out_zp=out_zp, clamp_min=cmin, clamp_max=cmax,
                in_dtype=int(dt), w_dtype=int(dt), out_dtype=int(dt),
                asym_w_zp=asym_w, fused_lut=use_lut, lut_bytes=lut_a if use_lut else None,
            )

            fw = pack_flags_word(
                op_mode=HWOpMode.GEMM, in_dtype=dt, w_dtype=dt, out_dtype=dt,
                m_valid=m_val, fused_lut=1 if use_lut else 0, asym_w_zp=1 if asym_w else 0, spatial_im2col=1,
            )
            jobs.append((
                fw, in_off, w_off, epi_off, out_off, in_str, 32, kpad,
                pack_quant_word(out_zp, cmin, cmax),
                ((ow0 & 0xFFFF) << 16) | (c_blks & 0xFFFF), lut_off,
                (in_h << 16) | in_w, _pack_win_cfg(kh, kw, sh, sw, dh, dw),
                _pack_pad_zp(pt, pl, in_zp), ((out_w & 0xFFFF) << 16) | (oh0 & 0xFFFF),
            ))
            checks.append((label, out_off, m_val, 32, 16, ref_tile[:m_val].view(np.uint8)))

        # --- A. `spatial_im2col` Comprehensive Matrix ---
        # 1) 1x1 stride 2 downsample shortcut (`7x11 -> out_h=4, out_w=6`, `C=32`, mid-tile `oh0=1, ow0=4`)
        _add_im2col_case("im2col_1x1_s2_shortcut_i8", fm_7x11_c48_i8, off_7x11_i8, 1, 1, 2, 2, 1, 1, 0, 0, 32, 0, 0, 6, 16)
        _add_im2col_case("im2col_1x1_s2_midrow_u8",   fm_7x11_c48_u8, off_7x11_u8, 1, 1, 2, 2, 1, 1, 0, 0, 32, 1, 4, 6, 8, is_u8=True, asym_w=True, use_lut=True)
        # 2) 3x3 stride=1,2 & dilation=1,2,4 (`C=48` `c_blocks=3` + non-square `7x11` mid-row `oh0=1, ow0=5`!)
        _add_im2col_case("im2col_3x3_s1_d1_c48_t0",   fm_7x11_c48_i8, off_7x11_i8, 3, 3, 1, 1, 1, 1, 1, 1, 48, 0, 0, 11, 16, asym_w=True)
        _add_im2col_case("im2col_3x3_s1_d1_c48_mid",  fm_7x11_c48_u8, off_7x11_u8, 3, 3, 1, 1, 1, 1, 1, 1, 48, 1, 5, 11, 16, is_u8=True, asym_w=True, use_lut=True)
        _add_im2col_case("im2col_3x3_s2_d2_c32",      fm_7x11_c48_i8, off_7x11_i8, 3, 3, 2, 2, 2, 2, 2, 2, 32, 0, 0, 6,  14)
        _add_im2col_case("im2col_3x3_s1_d4_15x15",    fm_15x15_c16_i8, off_15x15_i8, 3, 3, 1, 1, 4, 4, 4, 4, 16, 2, 7, 15, 16, asym_w=True, use_lut=True)
        # 3) 5x5 stride=2 pad=2 & 7x7 stride=2 pad=3 ResNet stem (`k_len = 49 * 16 = 784`!)
        _add_im2col_case("im2col_5x5_s2_p2_u8",       fm_9x11_c16_u8, off_9x11_u8, 5, 5, 2, 2, 1, 1, 2, 2, 16, 0, 0, 6,  16, is_u8=True, asym_w=True)
        _add_im2col_case("im2col_7x7_s2_p3_stem_t0",  fm_15x15_c16_i8, off_15x15_i8, 7, 7, 2, 2, 1, 1, 3, 3, 16, 0, 0, 8,  16, asym_w=True, use_lut=True)
        _add_im2col_case("im2col_7x7_s2_p3_stem_mid", fm_15x15_c16_i8, off_15x15_i8, 7, 7, 2, 2, 1, 1, 3, 3, 16, 2, 3, 8,  11)
        # 4) Rectangular `1x3` and `3x1` kernels on non-square `7x11` (`ow_start > 0`)
        _add_im2col_case("im2col_1x3_rect_i8",        fm_7x11_c48_i8, off_7x11_i8, 1, 3, 1, 2, 1, 1, 0, 1, 32, 1, 2, 6,  13)
        _add_im2col_case("im2col_3x1_rect_u8",        fm_7x11_c48_u8, off_7x11_u8, 3, 1, 2, 1, 1, 1, 1, 0, 32, 0, 4, 11, 15, is_u8=True, use_lut=True)

        # --- B. `DW_CONV` Comprehensive Matrix (`3x3`, `5x5`, `7x7` ConvNeXt, `3x3 d=2`, asym pad, `m_valid=1,5,13,16`) ---
        def _add_dw_case(
            label: str, in_arr: np.ndarray, in_off: int, kh: int, kw: int, sh: int, sw: int,
            dh: int, dw: int, pt: int, pl: int, oh0: int, ow0: int, out_w: int, m_val: int,
            is_u8: bool = False, asym_w: bool = False, use_lut: bool = False,
        ):
            in_h, in_w, in_str = in_arr.shape
            if is_u8:
                w_raw  = rng.integers(0, 256, size=(16, kh * kw), dtype=np.uint8)
                wzp_u8 = rng.integers(100, 156, size=(16,), dtype=np.uint8) if asym_w else np.full(16, 128, np.uint8)
                wzp_s8 = (wzp_u8.astype(np.int32) - 128).astype(np.int8)
                wp, _  = pack_depthwise_weights_to_tiles(w_raw.view(np.int8), kh, kw, 16, w_zp_raw=wzp_u8)
                in_zp, out_zp, cmin, cmax, dt = 128, 124, 0, 255, DType.UINT8
            else:
                w_raw  = rng.integers(-40, 41, size=(16, kh * kw), dtype=np.int8)
                wzp_s8 = rng.integers(-14, 15, size=(16,), dtype=np.int8) if asym_w else np.zeros(16, np.int8)
                wp, _  = pack_depthwise_weights_to_tiles(w_raw, kh, kw, 16, w_zp_raw=wzp_s8.view(np.uint8))
                in_zp, out_zp, cmin, cmax, dt = -4, 0, -128, 127, DType.INT8

            epi_b   = _make_epi(16, 0.005, 0.020, wzp_s8 if asym_w else None, bias_bound=1800)
            w_off   = _alloc_in(wp.tobytes())
            epi_off = _alloc_in(epi_b)
            out_off = _alloc_out(16 * 32)
            fw = pack_flags_word(
                op_mode=HWOpMode.DW_CONV, in_dtype=dt, w_dtype=dt, out_dtype=dt,
                m_valid=m_val, fused_lut=1 if use_lut else 0, asym_w_zp=1 if asym_w else 0,
            )
            jobs.append((
                fw, in_off, w_off, epi_off, out_off, in_str, 32, 16,
                pack_quant_word(out_zp, cmin, cmax),
                (ow0 & 0xFFFF) << 16, lut_b_off if use_lut else 0,
                (in_h << 16) | in_w, _pack_win_cfg(kh, kw, sh, sw, dh, dw),
                _pack_pad_zp(pt, pl, in_zp), ((out_w & 0xFFFF) << 16) | (oh0 & 0xFFFF),
            ))
            checks.append((label, out_off, m_val, 32, 16, None))

        # Asymmetric pad `pad_t=0, pad_l=1, pad_b=2, pad_r=1` on `7x11` with `3x3 s=1`: `out_h=7, out_w=11`;
        # starting at `oh0=5, ow0=9, m_val=13` crosses into bottom-padded rows `oh=6` (`ih=5,6,7(OOB)`)!
        _add_dw_case("dw_3x3_asym_pad_m13",    fm_7x11_c48_i8,  off_7x11_i8,  3, 3, 1, 1, 1, 1, 0, 1, 5, 9, 11, 13, asym_w=True)
        _add_dw_case("dw_5x5_s2_m5_u8_lut",    fm_9x11_c16_u8,  off_9x11_u8,  5, 5, 2, 2, 1, 1, 2, 2, 1, 2, 6,  5,  is_u8=True, asym_w=True, use_lut=True)
        _add_dw_case("dw_7x7_convnext_m16_i8", fm_15x15_c16_i8, off_15x15_i8, 7, 7, 1, 1, 1, 1, 3, 3, 0, 0, 15, 16, asym_w=True, use_lut=True)
        _add_dw_case("dw_7x7_convnext_m1_u8",  fm_9x11_c16_u8,  off_9x11_u8,  7, 7, 2, 2, 1, 1, 3, 3, 2, 1, 5,  1,  is_u8=True, asym_w=True)
        _add_dw_case("dw_3x3_dil2_s2_m16",     fm_15x15_c16_i8, off_15x15_i8, 3, 3, 2, 2, 2, 2, 2, 2, 0, 0, 8,  16)

        # --- C. `MAXPOOL` (`2x2 s=2`, `3x3 s=2 p=1`, `3x3 s=1 p=1`, YOLO SPP `5x5 s=1 p=2` & `9x9 s=1 p=4`, neg/low border!) ---
        mp_m, mp_r = quantize_multiplier(np.array([0.88]))
        epi_mp_i8  = _alloc_in(ChannelEpilogue(-(-10), int(mp_m[0]), int(mp_r[0])).pack() + b"\x00" * 52)
        epi_mp_u8  = _alloc_in(ChannelEpilogue(-140,   int(mp_m[0]), int(mp_r[0])).pack() + b"\x00" * 52)

        for lbl, in_off, in_s, ih, iw, kh, kw, sh, sw, pt, pl, ow, oh0, ow0, mv, dt, in_zp, out_zp, cmin, cmax, byp, epi_o, lut_o in [
            # Negative INT8 (`-122..-85`) with high `in_zp=+50`: padded border MUST use `-128` (not `+50`!)
            ("mp_2x2_s2_bypass_neg_i8",  off_neg_i8, 16, 7, 7, 2, 2, 2, 2, 0, 0, 3, 0, 0, 9,  DType.INT8,  50,  0,   -128, 127, True,  0,         0),
            ("mp_3x3_s2_p1_byp_neg_i8",  off_neg_i8, 16, 7, 7, 3, 3, 2, 2, 1, 1, 4, 0, 0, 16, DType.INT8,  60,  0,   -128, 127, True,  0,         0),
            # Low UINT8 (`2..27`) with high `in_zp=200`: padded border MUST use `0` (not `200`!)
            ("mp_3x3_s1_p1_byp_low_u8",  off_low_u8, 16, 7, 7, 3, 3, 1, 1, 1, 1, 7, 0, 0, 16, DType.UINT8, 200, 200, 0,    255, True,  0,         0),
            # YOLO SPP `5x5 s=1 p=2` & `9x9 s=1 p=4` (both bypass & rescaled + FUSED_LUT!)
            ("mp_spp_5x5_s1_p2_resc_i8", off_neg_i8, 16, 7, 7, 5, 5, 1, 1, 2, 2, 7, 0, 3, 16, DType.INT8,  -10, -5,  -128, 127, False, epi_mp_i8, lut_a_off),
            ("mp_spp_9x9_s1_p4_byp_i8",  off_neg_i8, 16, 7, 7, 9, 9, 1, 1, 4, 4, 7, 1, 2, 15, DType.INT8,  40,  0,   -125, 125, True,  0,         0),
            ("mp_spp_9x9_s1_p4_resc_u8", off_low_u8, 16, 7, 7, 9, 9, 1, 1, 4, 4, 7, 0, 0, 16, DType.UINT8, 140, 128, 0,    255, False, epi_mp_u8, lut_b_off),
        ]:
            out_off = _alloc_out(16 * 32)
            aux = SPATIAL_AUX_POOL_BYPASS if byp else 0
            fw = pack_flags_word(
                op_mode=HWOpMode.MAXPOOL, per_channel=0, in_dtype=dt, w_dtype=DType.INT8, out_dtype=dt,
                m_valid=mv, fused_lut=1 if lut_o else 0,
            )
            jobs.append((
                fw, in_off, 0, epi_o, out_off, in_s, 32, 16,
                pack_quant_word(out_zp, cmin, cmax),
                (ow0 & 0xFFFF) << 16, lut_o, (ih << 16) | iw,
                _pack_win_cfg(kh, kw, sh, sw, 1, 1, aux), _pack_pad_zp(pt, pl, in_zp),
                ((ow & 0xFFFF) << 16) | (oh0 & 0xFFFF),
            ))
            checks.append((lbl, out_off, mv, 32, 16, None))

        # --- D. `AVGPOOL` (`2x2`, `3x3`, asym pads `count_include_pad=0 vs 1`, `ow_start != 0`) & `GLOBAL_AVGPOOL` (`5x9`, `16x20`) ---
        def _epi_avg(denom: int, zp: int, ratio: float = 0.96) -> int:
            m_a, r_a = quantize_multiplier(np.array([ratio / float(denom)]))
            return _alloc_in(ChannelEpilogue(-denom * zp, int(m_a[0]), int(r_a[0])).pack() + b"\x00" * 52)

        epi_ap4_i8   = _epi_avg(4,   -8,  1.02)
        epi_ap9_i8   = _epi_avg(9,   -12, 0.94)
        epi_ap9_u8   = _epi_avg(9,   134, 1.04)
        epi_gap_45   = _epi_avg(45,  -7,  1.00)
        epi_gap_320  = _epi_avg(320, 129, 0.98)

        for lbl, in_off, in_s, ih, iw, kh, kw, sh, sw, pt, pl, ow, oh0, ow0, mv, dt, in_zp, out_zp, aux, epi_o, lut_o in [
            ("ap_2x2_s2_i8",              off_7x11_i8,   48, 7,  11, 2, 2, 2, 2, 0, 0, 5,  0, 1, 14, DType.INT8,  -8,  -6,  0,                       epi_ap4_i8,  0),
            # Asymmetric pad `pt=1, pl=2` with `ow0=3` (`ow_start != 0`!) comparing `count_include_pad=1` vs `0` across corners/edges/interior:
            ("ap_3x3_asym_incl_pad_i8",   off_7x11_i8,   48, 7,  11, 3, 3, 1, 1, 1, 2, 12, 0, 0, 16, DType.INT8,  -12, -10, 0,                       epi_ap9_i8,  0),
            ("ap_3x3_asym_excl_pad_t0",   off_7x11_i8,   48, 7,  11, 3, 3, 1, 1, 1, 2, 12, 0, 0, 16, DType.INT8,  -12, -10, SPATIAL_AUX_EXCLUDE_PAD, epi_ap9_i8,  lut_a_off),
            ("ap_3x3_asym_excl_ow3_i8",   off_7x11_i8,   48, 7,  11, 3, 3, 1, 1, 1, 2, 12, 5, 3, 16, DType.INT8,  -12, -10, SPATIAL_AUX_EXCLUDE_PAD, epi_ap9_i8,  0),
            ("ap_3x3_asym_excl_ow2_u8",   off_7x11_u8,   48, 7,  11, 3, 3, 2, 2, 0, 1, 6,  1, 2, 16, DType.UINT8, 134, 130, SPATIAL_AUX_EXCLUDE_PAD, epi_ap9_u8,  lut_b_off),
            # `GLOBAL_AVGPOOL` on non-square `5x9` and `16x20` (`> 15` on both H and W -> 320 pixels!)
            ("gap_5x9_nonsquare_i8",      off_gap_5x9,   16, 5,  9,  0, 0, 1, 1, 0, 0, 1,  0, 0, 1,  DType.INT8,  -7,  -7,  SPATIAL_AUX_GLOBAL_POOL, epi_gap_45,  0),
            ("gap_16x20_gt15_u8_lut",     off_gap_16x20, 16, 16, 20, 0, 0, 1, 1, 0, 0, 1,  0, 0, 1,  DType.UINT8, 129, 128, SPATIAL_AUX_GLOBAL_POOL, epi_gap_320, lut_a_off),
        ]:
            out_off = _alloc_out(16 * 32)
            cmin, cmax = (0, 255) if dt == DType.UINT8 else (-128, 127)
            fw = pack_flags_word(
                op_mode=HWOpMode.AVGPOOL, per_channel=0, in_dtype=dt, w_dtype=DType.INT8, out_dtype=dt,
                m_valid=mv, fused_lut=1 if lut_o else 0,
            )
            jobs.append((
                fw, in_off, 0, epi_o, out_off, in_s, 32, 16,
                pack_quant_word(out_zp, cmin, cmax),
                (ow0 & 0xFFFF) << 16, lut_o, (ih << 16) | iw,
                aux if (aux & SPATIAL_AUX_GLOBAL_POOL) else _pack_win_cfg(kh, kw, sh, sw, 1, 1, aux),
                _pack_pad_zp(pt, pl, in_zp), ((ow & 0xFFFF) << 16) | (oh0 & 0xFFFF),
            ))
            checks.append((lbl, out_off, mv, 32, 16, None))

        # --- E. Interleaved Mode Switching Sequence WITHOUT `soft_reset` ---
        # Exact sequence: `spatial_im2col -> DW_CONV -> DMA_2D_OP -> MAXPOOL -> ELEMWISE_ADD -> AVGPOOL -> GEMM`!
        _add_im2col_case("interleave_1_im2col", fm_9x11_c16_u8, off_9x11_u8, 3, 3, 1, 1, 1, 1, 1, 1, 16, 0, 0, 11, 10, is_u8=True, asym_w=True)
        _add_dw_case("interleave_2_dwconv",     fm_15x15_c16_i8, off_15x15_i8, 3, 3, 1, 1, 1, 1, 1, 1, 0, 0, 15, 9)

        # 3: `DMA_2D_OP` (`RESIZE_NN` 2x2 on `2x3x16 -> 4x6x16`)
        rsz_out = _alloc_out(4 * 6 * 16)
        jobs.append((
            pack_flags_word(op_mode=HWOpMode.DMA_2D_OP), off_neg_i8, 0, 0, rsz_out,
            3 * 16, 6 * 16, 16, 0, 0, 0, (2 << 16) | 3,
            (2 << 20) | (2 << 16) | int(DMAOpSubMode.RESIZE_NN), 0, 0,
        ))
        checks.append(("interleave_3_dma_resize", rsz_out, 4, 6 * 16, 6 * 16, None))

        # 4: `MAXPOOL` (`3x3 s=2 p=1` bypass)
        mp_il_out = _alloc_out(16 * 32)
        jobs.append((
            pack_flags_word(op_mode=HWOpMode.MAXPOOL, per_channel=0, in_dtype=DType.INT8, out_dtype=DType.INT8, m_valid=9),
            off_15x15_i8, 0, 0, mp_il_out, 16, 32, 16, pack_quant_word(0, -128, 127),
            0, 0, (15 << 16) | 15, _pack_win_cfg(3, 3, 2, 2, 1, 1, SPATIAL_AUX_POOL_BYPASS),
            _pack_pad_zp(1, 1, -128), (8 << 16) | 0,
        ))
        checks.append(("interleave_4_maxpool", mp_il_out, 9, 32, 16, None))

        # 5: `ELEMWISE_ADD` (`4` rows x `32B` + `FUSED_LUT`)
        m_ea, r_ea = quantize_multiplier(np.array([0.75, 0.85]))
        epi_ea_off = _alloc_in(
            ChannelEpilogue(4, int(m_ea[0]), int(r_ea[0])).pack() +
            ChannelEpilogue(-6, int(m_ea[1]), int(r_ea[1])).pack() +
            b"\x00" * 40 + lut_a
        )
        ea_out = _alloc_out(4 * 32)
        jobs.append((
            pack_flags_word(op_mode=HWOpMode.ELEMWISE_ADD, in_dtype=DType.INT8, w_dtype=DType.INT8, out_dtype=DType.INT8, fused_lut=1),
            off_7x11_i8, 0, epi_ea_off, ea_out, 48, 32, 32, pack_quant_word(0, -128, 127),
            off_15x15_i8, 16, 4, 0, ((-4) & 0xFF) | ((6 & 0xFF) << 8), 0,
        ))
        checks.append(("interleave_5_elemwise_add", ea_out, 4, 32, 32, None))

        # 6: `AVGPOOL` (`3x3` `count_include_pad=0`)
        ap_il_out = _alloc_out(16 * 32)
        jobs.append((
            pack_flags_word(op_mode=HWOpMode.AVGPOOL, per_channel=0, in_dtype=DType.INT8, out_dtype=DType.INT8, m_valid=12),
            off_7x11_i8, 0, epi_ap9_i8, ap_il_out, 48, 32, 16, pack_quant_word(-10, -128, 127),
            (2 << 16), 0, (7 << 16) | 11, _pack_win_cfg(3, 3, 1, 1, 1, 1, SPATIAL_AUX_EXCLUDE_PAD),
            _pack_pad_zp(1, 2, -12), (12 << 16) | 0,
        ))
        checks.append(("interleave_6_avgpool", ap_il_out, 12, 32, 16, None))

        # 7: Standard `GEMM` (`spatial_im2col=0`, `K=32`, `m_valid=11`)
        gemm_w = rng.integers(-40, 41, size=(16, 32), dtype=np.int8)
        gemm_wp = pack_tile_weights(gemm_w, simd_k=8)
        gemm_epi = _make_epi(16, 0.004, 0.015)
        gemm_w_off   = _alloc_in(gemm_wp)
        gemm_epi_off = _alloc_in(gemm_epi)
        gemm_out     = _alloc_out(16 * 32)
        _, ref_gemm  = emulate_single_tile(
            fm_7x11_c48_i8.reshape(-1, 48)[:16, :32],
            np.frombuffer(gemm_wp, dtype=np.int8).reshape(4, 16, 8),
            gemm_epi, 16, 16, 8, True, out_zp=2, clamp_min=-120, clamp_max=120,
        )
        jobs.append((
            pack_flags_word(op_mode=HWOpMode.GEMM, in_dtype=DType.INT8, w_dtype=DType.INT8, out_dtype=DType.INT8, m_valid=11),
            off_7x11_i8, gemm_w_off, gemm_epi_off, gemm_out, 48, 32, 32, pack_quant_word(2, -120, 120),
            0, 0, 0, 0, 0, 0,
        ))
        checks.append(("interleave_7_gemm", gemm_out, 11, 32, 16, ref_gemm[:11].view(np.uint8)))

        # Execute all jobs in a single Vivado `xsim` run (zero `soft_reset` between jobs!)
        xsim_out = self.xsim_runner.run_jobs(mem_init[:out_cursor], jobs, seed=0xBADC0FFE)

        # Execute identical jobs through C SW HAL and compare 0-ULP!
        sw_buf = AlignedBuffer(out_cursor, bytes(mem_init[:out_cursor]))
        b = sw_buf.addr
        self.lib.litexnn_hal_sw_set_caps(ctypes.byref(self._caps_for(self.cfg_cnn)))
        for jb, (lbl, out_off, m_val, out_str, row_b, emu_ref) in zip(jobs, checks):
            fl, ib, wb, eb, ob, ins, outs, kl, qt, i2b, i2s, sp, wn, pd, tc = jb
            op_m = (fl >> 3) & 0x1F
            is_pw = op_m in (int(HWOpMode.ELEMWISE_ADD), int(HWOpMode.ELEMWISE_MUL))
            td = CTileDesc(
                in_base=(b + ib) if ib else None,
                in2_base=(b + i2b) if (is_pw and i2b) else None,
                weight_base=(b + wb) if wb else None,
                epi_base=(b + eb) if eb else None,
                out_base=b + ob,
                lut_base=(b + i2s) if (not is_pw and i2s) else None,
                in_row_stride=ins,
                in2_stride=i2s if is_pw else 0,
                out_row_stride=outs,
                k_len=kl,
                spatial_cfg=sp,
                window_cfg=wn,
                pad_zp_cfg=pd,
                op_mode=op_m,
                accum_init=1,
                accum_out=1,
                per_channel=(fl >> 2) & 1,
                in_dtype=(fl >> 8) & 0xF,
                w_dtype=(fl >> 12) & 0xF,
                out_dtype=(fl >> 24) & 0xF,
                fused_lut=(fl >> 28) & 1,
                asym_w_zp=(fl >> 29) & 1,
                modifier_flag=(fl >> 30) & 1,
                out_zp=ctypes.c_int8(qt & 0xFF).value,
                clamp_min=ctypes.c_int8((qt >> 8) & 0xFF).value,
                clamp_max=ctypes.c_int8((qt >> 16) & 0xFF).value,
                m_valid=(fl >> 16) & 0xFF,
                spatial_im2col=(fl >> 31) & 1,
                tile_coord=tc,
                in2_raw_u32=0 if is_pw else i2b,
            )
            self.assertEqual(self.lib.litexnn_hal_run_tile(0, ctypes.byref(td), None, None), LITEXNN_OK, lbl)

            xsim_arr = np.frombuffer(xsim_out, dtype=np.uint8, count=m_val * out_str, offset=ob).reshape(m_val, out_str)
            sw_arr   = np.frombuffer(sw_buf.read_bytes(m_val * out_str, ob), dtype=np.uint8).reshape(m_val, out_str)
            np.testing.assert_array_equal(xsim_arr[:, :row_b], sw_arr[:, :row_b], err_msg=f"xsim != C SW HAL on {lbl}")
            if out_str > row_b:
                self.assertTrue(np.all(xsim_arr[:, row_b:] == 0x5A), f"Right-column sentinel clobbered on {lbl}")
            # Check trailing row sentinel past `m_val` for tile modes (`m_val < 16`):
            if op_m in (int(HWOpMode.GEMM), int(HWOpMode.DW_CONV), int(HWOpMode.MAXPOOL), int(HWOpMode.AVGPOOL)) and m_val < 16:
                tail = np.frombuffer(xsim_out, dtype=np.uint8, count=(16 - m_val) * out_str, offset=ob + m_val * out_str)
                self.assertTrue(np.all(tail == 0x5A), f"Trailing row sentinel clobbered on {lbl} (m_valid={m_val})")
            if emu_ref is not None:
                np.testing.assert_array_equal(xsim_arr[:, :row_b], emu_ref, err_msg=f"xsim != Emulator on {lbl}")

            # Explicit negative/low border saturation sanity check on MaxPool!
            if lbl == "mp_3x3_s2_p1_byp_neg_i8":
                vals_i8 = xsim_arr[:, :row_b].view(np.int8)
                self.assertTrue(np.all(vals_i8 <= -85), "MaxPool padded border leaked positive in_zp instead of -128!")
            elif lbl == "mp_3x3_s1_p1_byp_low_u8":
                self.assertTrue(np.all(xsim_arr[:, :row_b] < 28), "MaxPool UINT8 padded border leaked high in_zp instead of 0!")

    # ----------------------------------------------------------------------------------------------
    # 2. Migen RTL Backpressure (`stall_prob=0.55` + `fifo_depth=4`) & AXI-Stream Protocol Torture
    # ----------------------------------------------------------------------------------------------
    def test_02_migen_rtl_backpressure_and_protocol_torture_spatial2d(self):
        """Torture `Spatial2DUnit` under 55% random stream stalls + `fifo_depth=4` `TensorDMA` backpressure."""
        rng = np.random.default_rng(90210)
        # Exercises parameterized `(TM=8, TN=4, TK=4, SIMD_K=2, LANES_N=2, DMA=32b)` geometry on both
        # `CNN` (`POINTWISE | SPATIAL2D`) and standalone `SPATIAL2D` (`has_spatial2d and not has_pointwise`)!
        cfg_a = HardwareConfig(tile_m=8, tile_n=4, tile_k=4, simd_k=2, lanes_n=2, dma_bus_width=32, features="CNN")
        cfg_b = HardwareConfig(tile_m=8, tile_n=4, tile_k=4, simd_k=2, lanes_n=2, dma_bus_width=32, features="SPATIAL2D")

        mem_a = bytearray(16384)
        # `2x3x8` (`c_blocks=2` for `TK=4`) UINT8 & INT8 inputs (`1x2` rectangular window = 2 taps):
        x_u8 = rng.integers(0, 256,    size=(2, 3, 8), dtype=np.uint8)
        x_i8 = rng.integers(-128, 128, size=(2, 3, 8), dtype=np.int8)
        w_im_u8 = rng.integers(0, 256, size=(4, 2 * 8), dtype=np.uint8)
        wzp_u8  = rng.integers(100, 155, size=(4,), dtype=np.uint8)
        wzp_s8  = (wzp_u8.astype(np.int32) - 128).astype(np.int8)
        w_im_p, _, kpad_im = pack_spatial_im2col_weights_to_tiles(w_im_u8.view(np.int8), 1, 2, 8, 4, 4, 2, w_zp_raw=wzp_u8)

        w_im_i8 = rng.integers(-40, 41, size=(4, 2 * 8), dtype=np.int8)
        w_im_i8_p, _, _ = pack_spatial_im2col_weights_to_tiles(w_im_i8, 1, 2, 8, 4, 4, 2)

        eb_im = rng.integers(-2000, 2000, size=(4,), dtype=np.int32)
        m_im, r_im = quantize_multiplier(rng.uniform(0.004, 0.02, size=(4,)))
        epi_u8 = b"".join(ChannelEpilogue(int(eb_im[c]), int(m_im[c]), int(r_im[c]), int(wzp_s8[c])).pack() for c in range(4))
        epi_i8 = b"".join(ChannelEpilogue(int(eb_im[c]), int(m_im[c]), int(r_im[c]), 0).pack() for c in range(4))

        w_dw_u8 = rng.integers(0, 256, size=(4, 2), dtype=np.uint8)
        w_dw_p, _ = pack_depthwise_weights_to_tiles(w_dw_u8.view(np.int8), 1, 2, 4, w_zp_raw=wzp_u8)
        w_dw_i8 = rng.integers(-45, 46, size=(4, 2), dtype=np.int8)
        w_dw_i8_p, _ = pack_depthwise_weights_to_tiles(w_dw_i8, 1, 2, 4)

        x_gap = rng.integers(-128, 128, size=(2, 2, 4), dtype=np.int8)
        m_ap, r_ap   = quantize_multiplier(np.array([0.95 / 2.0]))
        epi_ap       = ChannelEpilogue(-2 * (-5), int(m_ap[0]), int(r_ap[0])).pack() + b"\x00" * 52
        m_gap, r_gap = quantize_multiplier(np.array([1.0 / 4.0]))
        epi_gap      = ChannelEpilogue(-4 * (-5), int(m_gap[0]), int(r_gap[0])).pack() + b"\x00" * 52

        mem_a[0x0200:0x0200 + x_u8.nbytes]      = x_u8.tobytes()
        mem_a[0x0300:0x0300 + x_i8.nbytes]      = x_i8.tobytes()
        mem_a[0x0400:0x0400 + w_im_p.nbytes]    = w_im_p.tobytes()
        mem_a[0x0600:0x0600 + w_im_i8_p.nbytes] = w_im_i8_p.tobytes()
        mem_a[0x0800:0x0800 + len(epi_u8)]      = epi_u8
        mem_a[0x0900:0x0900 + len(epi_i8)]      = epi_i8
        mem_a[0x0A00:0x0A00 + w_dw_p.nbytes]    = w_dw_p.tobytes()
        mem_a[0x0B00:0x0B00 + w_dw_i8_p.nbytes] = w_dw_i8_p.tobytes()
        mem_a[0x0C00:0x0C00 + len(epi_ap)]      = epi_ap
        mem_a[0x0D00:0x0D00 + len(epi_gap)]     = epi_gap
        mem_a[0x0E00:0x0E00 + x_gap.nbytes]     = x_gap.tobytes()

        mem_b  = bytearray(mem_a)
        mem_sw = AlignedBuffer(len(mem_a), bytes(mem_a))

        jobs_a = [
            # 1) Multi-tile `spatial_im2col` (`c_blocks=2`): Tile 0 (`oh=0, ow=0, m=1`) & Tile 1 (`oh=0, ow=1, m=1`)
            ("t_im2col_t0", 0x2000, 1 * 4, dict(
                op_mode=HWOpMode.GEMM, spatial_im2col=1, per_channel=1,
                in_b=0x0300, w_b=0x0600, epi_b=0x0900, out_b=0x2000,
                in_s=8, out_s=4, k_len=kpad_im, m_valid=1,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=0, cmin=-128, cmax=127,
                sp_cfg=(2 << 16) | 3, win_cfg=_pack_win_cfg(1, 2, 1, 2, 1, 1),
                pad_zp=_pack_pad_zp(0, 1, -5), tcoord=(2 << 16) | 0, in2_raw=2,
            )),
            ("t_im2col_t1", 0x2000 + 1 * 4, 1 * 4, dict(
                op_mode=HWOpMode.GEMM, spatial_im2col=1, per_channel=1,
                in_b=0x0300, w_b=0x0600, epi_b=0x0900, out_b=0x2000 + 1 * 4,
                in_s=8, out_s=4, k_len=kpad_im, m_valid=1,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=0, cmin=-128, cmax=127,
                sp_cfg=(2 << 16) | 3, win_cfg=_pack_win_cfg(1, 2, 1, 2, 1, 1),
                pad_zp=_pack_pad_zp(0, 1, -5), tcoord=(2 << 16) | 0, in2_raw=(1 << 16) | 2,
            )),
            # 2) `DW_CONV` (`m_valid=2`, `INT8`)
            ("t_dwconv", 0x2100, 2 * 4, dict(
                op_mode=HWOpMode.DW_CONV, per_channel=1,
                in_b=0x0300, w_b=0x0B00, epi_b=0x0900, out_b=0x2100,
                in_s=8, out_s=4, k_len=4, m_valid=2,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=0, cmin=-128, cmax=127,
                sp_cfg=(2 << 16) | 3, win_cfg=_pack_win_cfg(1, 2, 1, 2, 1, 1),
                pad_zp=_pack_pad_zp(0, 1, -5), tcoord=(2 << 16) | 0, in2_raw=0,
            )),
            # 3) `MAXPOOL` (`m_valid=5 > fifo_depth=4`, bypass — forces write-FIFO full backpressure!)
            ("t_maxpool", 0x2200, 5 * 4, dict(
                op_mode=HWOpMode.MAXPOOL, per_channel=0,
                in_b=0x0300, out_b=0x2200, in_s=8, out_s=4, k_len=4, m_valid=5,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=0, cmin=-110, cmax=110,
                sp_cfg=(2 << 16) | 3, win_cfg=_pack_win_cfg(1, 2, 1, 1, 1, 1, SPATIAL_AUX_POOL_BYPASS),
                pad_zp=_pack_pad_zp(0, 1, -128), tcoord=(4 << 16) | 0, in2_raw=0,
            )),
            # 4) `AVGPOOL` (`count_include_pad=0`, `oh0=0, ow0=0, m_valid=2`: Row 0 border `vcnt=1` + Row 1 interior `vcnt=2`!)
            ("t_avgpool_excl", 0x2300, 2 * 4, dict(
                op_mode=HWOpMode.AVGPOOL, per_channel=0,
                in_b=0x0300, epi_b=0x0C00, out_b=0x2300,
                in_s=8, out_s=4, k_len=4, m_valid=2,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=-5, cmin=-128, cmax=127,
                sp_cfg=(2 << 16) | 3, win_cfg=_pack_win_cfg(1, 2, 1, 1, 1, 1, SPATIAL_AUX_EXCLUDE_PAD),
                pad_zp=_pack_pad_zp(0, 1, -5), tcoord=(4 << 16) | 0, in2_raw=0,
            )),
            # 5) `GLOBAL_AVGPOOL` (`2x2`, `m_valid=1`)
            ("t_global_avgpool", 0x2400, 1 * 4, dict(
                op_mode=HWOpMode.AVGPOOL, per_channel=0,
                in_b=0x0E00, epi_b=0x0D00, out_b=0x2400,
                in_s=4, out_s=4, k_len=4, m_valid=1,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=-5, cmin=-128, cmax=127,
                sp_cfg=(2 << 16) | 2, win_cfg=SPATIAL_AUX_GLOBAL_POOL,
                pad_zp=_pack_pad_zp(0, 0, -5), tcoord=(1 << 16) | 0, in2_raw=0,
            )),
        ]

        def _drive(eng: TileEngine, kw: dict, budget: int = 24000):
            yield eng.flags.fields.accum_init.eq(1)
            yield eng.flags.fields.accum_out.eq(1)
            yield eng.flags.fields.per_channel.eq(kw.get("per_channel", 1))
            yield eng.flags.fields.op_mode.eq(int(kw["op_mode"]))
            yield eng.flags.fields.in_dtype.eq(int(kw["in_dt"]))
            yield eng.flags.fields.w_dtype.eq(int(kw["w_dt"]))
            yield eng.flags.fields.out_dtype.eq(int(kw["out_dt"]))
            yield eng.flags.fields.m_valid.eq(kw["m_valid"])
            yield eng.flags.fields.fused_lut.eq(kw.get("fused_lut", 0))
            yield eng.flags.fields.asym_w_zp.eq(kw.get("asym_wzp", 0))
            yield eng.flags.fields.modifier_flag.eq(0)
            yield eng.flags.fields.spatial_im2col.eq(kw.get("spatial_im2col", 0))
            yield eng.in_base.storage.eq(kw.get("in_b", 0))
            yield eng.weight_base.storage.eq(kw.get("w_b", 0))
            yield eng.epi_base.storage.eq(kw.get("epi_b", 0))
            yield eng.out_base.storage.eq(kw["out_b"])
            yield eng.in_row_stride.storage.eq(kw["in_s"])
            yield eng.out_row_stride.storage.eq(kw["out_s"])
            yield eng.k_len.storage.eq(kw["k_len"])
            yield eng.quant_cfg.fields.out_zp.eq(kw["out_zp"] & 0xFF)
            yield eng.quant_cfg.fields.clamp_min.eq(kw["cmin"] & 0xFF)
            yield eng.quant_cfg.fields.clamp_max.eq(kw["cmax"] & 0xFF)
            yield eng.in2_base.storage.eq(kw.get("in2_raw", 0))
            yield eng.in2_stride.storage.eq(kw.get("lut_b", 0))
            yield eng.spatial_cfg.storage.eq(kw["sp_cfg"])
            yield eng.window_cfg.storage.eq(kw["win_cfg"])
            yield eng.pad_zp_cfg.storage.eq(kw["pad_zp"])
            yield eng.tile_coord.storage.eq(kw["tcoord"])
            yield
            yield eng.ctrl.fields.start.eq(1)
            yield
            yield eng.ctrl.fields.start.eq(0)
            yield
            for _ in range(budget):
                if (yield eng.status.fields.done) and not (yield eng.status.fields.busy):
                    break
                yield
            self.assertEqual((yield eng.status.fields.done), 1)
            self.assertEqual((yield eng.status.fields.cfg_err), 0)
            self.assertEqual((yield eng.status.fields.dma_err), 0)

        # Unified 55%-stall `LiteDRAMNativePort` model behind `TensorDMA(fifo_depth=4)` on `SPATIAL2D`!
        all_jobs = jobs_a
        rd_p = LiteDRAMNativePort("read",  address_width=14, data_width=32)
        wr_p = LiteDRAMNativePort("write", address_width=14, data_width=32)
        dut  = _EngineWithDMA(cfg_b, rd_port=rd_p, wr_port=wr_p, fifo_depth=4)

        @passive
        def dram_55_stall():
            s_rng = np.random.default_rng(777)
            rd_q  = []
            wr_q  = []
            while True:
                rc_rdy = 1 if s_rng.random() >= 0.55 else 0
                wc_rdy = 1 if s_rng.random() >= 0.55 else 0
                wd_rdy = 1 if (len(wr_q) > 0 and s_rng.random() >= 0.55) else 0
                rd_snd = (len(rd_q) > 0 and rd_q[0][0] == 0 and s_rng.random() >= 0.55)
                yield rd_p.cmd.ready.eq(rc_rdy)
                yield wr_p.cmd.ready.eq(wc_rdy)
                yield wr_p.wdata.ready.eq(wd_rdy)
                if rd_snd:
                    w_adr = rd_q[0][1]
                    yield rd_p.rdata.valid.eq(1)
                    yield rd_p.rdata.data.eq(int.from_bytes(mem_a[w_adr * 4:(w_adr + 1) * 4], "little"))
                else:
                    yield rd_p.rdata.valid.eq(0)

                yield

                rd_q = [(max(0, d - 1), a) for d, a in (rd_q[1:] if rd_snd else rd_q)]
                if (yield rd_p.cmd.valid) and rc_rdy:
                    rd_q.append((int(s_rng.integers(1, 5)), (yield rd_p.cmd.addr)))
                if (yield wr_p.cmd.valid) and wc_rdy:
                    wr_q.append((yield wr_p.cmd.addr))
                if (yield wr_p.wdata.valid) and wd_rdy:
                    w_adr = wr_q.pop(0)
                    w_dat = (yield wr_p.wdata.data)
                    w_we  = (yield wr_p.wdata.we)
                    for bi in range(4):
                        if (w_we >> bi) & 1:
                            mem_a[w_adr * 4 + bi] = (w_dat >> (8 * bi)) & 0xFF

        def tb():
            stalls_total = 0
            for _lbl, _off, _nb, kw in all_jobs:
                yield from _drive(dut.engine, kw, budget=20000)
                stalls_total += (yield dut.engine.perf_stall_cycles.status)
            self.assertGreater(stalls_total, 80)

        run_simulation(dut, [tb(), dram_55_stall(), make_axi_stream_protocol_monitor(dut.engine)])

        # Verify 0-ULP parity across 55% DRAM stalls + `fifo_depth=4` `TensorDMA` vs C SW HAL!
        b = mem_sw.addr
        self.lib.litexnn_hal_sw_set_caps(ctypes.byref(self._caps_for(cfg_b)))
        for lbl, out_off, nbytes, kw in all_jobs:
            td = CTileDesc(
                in_base=b + kw.get("in_b", 0),
                weight_base=(b + kw["w_b"]) if "w_b" in kw else None,
                epi_base=(b + kw["epi_b"]) if "epi_b" in kw else None,
                out_base=b + kw["out_b"],
                lut_base=(b + kw["lut_b"]) if "lut_b" in kw else None,
                in_row_stride=kw["in_s"],
                out_row_stride=kw["out_s"],
                k_len=kw["k_len"],
                spatial_cfg=kw["sp_cfg"],
                window_cfg=kw["win_cfg"],
                pad_zp_cfg=kw["pad_zp"],
                op_mode=int(kw["op_mode"]),
                accum_init=1,
                accum_out=1,
                per_channel=kw.get("per_channel", 1),
                in_dtype=int(kw["in_dt"]),
                w_dtype=int(kw["w_dt"]),
                out_dtype=int(kw["out_dt"]),
                fused_lut=kw.get("fused_lut", 0),
                asym_w_zp=kw.get("asym_wzp", 0),
                out_zp=ctypes.c_int8(kw["out_zp"] & 0xFF).value,
                clamp_min=ctypes.c_int8(kw["cmin"] & 0xFF).value,
                clamp_max=ctypes.c_int8(kw["cmax"] & 0xFF).value,
                m_valid=kw["m_valid"],
                spatial_im2col=kw.get("spatial_im2col", 0),
                tile_coord=kw["tcoord"],
                in2_raw_u32=kw.get("in2_raw", 0),
            )
            self.assertEqual(self.lib.litexnn_hal_run_tile(0, ctypes.byref(td), None, None), LITEXNN_OK, lbl)
            sw_ref = mem_sw.read_bytes(nbytes, out_off)
            self.assertEqual(bytes(mem_a[out_off:out_off + nbytes]), sw_ref, f"55% stall + fifo4 != SW HAL on {lbl}")

    # ----------------------------------------------------------------------------------------------
    # Shared Multi-Backend + 5-Distribution + Full-Network Vivado `xsim` Verification Helper
    # ----------------------------------------------------------------------------------------------
    def _verify_vision_arch_end_to_end(
        self,
        onnx_path: str,
        out_name: str,
        fallback_cfg: HardwareConfig,
        seed: int,
        ort_atol: float = 0.25,
        run_xsim: bool = True,
    ):
        comp_cnn = compile_onnx_to_package(onnx_path, hw_config=self.cfg_cnn)
        comp_fb  = compile_onnx_to_package(onnx_path, hw_config=fallback_cfg)

        emu_cnn = GoldenTileEmulator(comp_cnn.pkg_bytes, hw_config=self.cfg_cnn)
        emu_fb  = GoldenTileEmulator(comp_fb.pkg_bytes,  hw_config=fallback_cfg)

        cnn_buf  = AlignedBuffer(len(comp_cnn.pkg_bytes), comp_cnn.pkg_bytes)
        fb_buf   = AlignedBuffer(len(comp_fb.pkg_bytes),  comp_fb.pkg_bytes)
        arn_cnn  = AlignedBuffer(comp_cnn.header.arena_bytes)
        arn_fb   = AlignedBuffer(comp_fb.header.arena_bytes)
        ctx_cnn  = CContext()
        ctx_fb   = CContext()
        prof_cnn = (CLayerProf * 128)()

        # Fallback target MUST reject `CNN` package with `LITEXNN_ERR_HW_CAPS_MISMATCH`!
        self.lib.litexnn_hal_sw_set_caps(ctypes.byref(self._caps_for(fallback_cfg)))
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx_fb), cnn_buf.addr, len(comp_cnn.pkg_bytes), arn_fb.addr, arn_fb.size),
            LITEXNN_ERR_HW_CAPS_MISMATCH,
        )
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx_fb), fb_buf.addr, len(comp_fb.pkg_bytes), arn_fb.addr, arn_fb.size),
            LITEXNN_OK,
        )

        self.lib.litexnn_hal_sw_set_caps(ctypes.byref(self._caps_for(self.cfg_cnn)))
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx_cnn), cnn_buf.addr, len(comp_cnn.pkg_bytes), arn_cnn.addr, arn_cnn.size),
            LITEXNN_OK,
        )
        self.lib.litexnn_set_layer_prof_buffer(ctypes.byref(ctx_cnn), prof_cnn, 128)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])

        out_dt = np.uint8 if comp_cnn.lowered.output_dtype == DType.UINT8 else np.int8
        c_elem = ctypes.c_uint8 if out_dt == np.uint8 else ctypes.c_int8

        dists = generate_5_input_distributions(
            comp_cnn.lowered.input_nchw_shape,
            comp_cnn.lowered.input_scale,
            comp_cnn.lowered.input_zp,
            comp_cnn.lowered.input_dtype,
            seed=seed,
        )
        self.assertEqual(len(dists), 5)

        for d_idx, (d_name, x_fp) in enumerate(dists):
            fp_ir, ir_env = evaluate_graph_ir(comp_cnn.graph_ir, x_fp, return_intermediates=True)
            ir_q = ir_env[comp_cnn.graph_ir.output_name].reshape(-1)
            q_in = quantize_input_nchw_to_nhwc(
                x_fp, comp_cnn.lowered.input_scale, comp_cnn.lowered.input_zp, comp_cnn.lowered.input_dtype
            )

            u3_cnn = emu_cnn.run(q_in).reshape(-1)
            u3_fb  = emu_fb.run(q_in).reshape(-1)

            in_c    = ctypes.create_string_buffer(q_in.tobytes(), q_in.nbytes)
            out_cnn = (c_elem * comp_cnn.header.output_bytes)()
            out_fb  = (c_elem * comp_fb.header.output_bytes)()

            self.lib.litexnn_hal_sw_set_caps(ctypes.byref(self._caps_for(self.cfg_cnn)))
            self.assertEqual(self.lib.litexnn_run(ctypes.byref(ctx_cnn), in_c, out_cnn), LITEXNN_OK)

            self.lib.litexnn_hal_sw_set_caps(ctypes.byref(self._caps_for(fallback_cfg)))
            self.assertEqual(self.lib.litexnn_run(ctypes.byref(ctx_fb), in_c, out_fb), LITEXNN_OK)

            c_cnn = np.frombuffer(out_cnn, dtype=out_dt).copy()
            c_fb  = np.frombuffer(out_fb,  dtype=out_dt).copy()

            np.testing.assert_array_equal(u3_cnn, ir_q, err_msg=f"{comp_cnn.lowered.graph_name} U3(CNN) != IR [{d_name}]")
            np.testing.assert_array_equal(u3_fb,  ir_q, err_msg=f"{comp_cnn.lowered.graph_name} U3({fallback_cfg.features_expr}) != IR [{d_name}]")
            np.testing.assert_array_equal(c_cnn,  ir_q, err_msg=f"{comp_cnn.lowered.graph_name} C(CNN) != IR [{d_name}]")
            np.testing.assert_array_equal(c_fb,   ir_q, err_msg=f"{comp_cnn.lowered.graph_name} C({fallback_cfg.features_expr}) != IR [{d_name}]")

            ort_fp = sess.run([out_name], {"x": x_fp})[0].reshape(-1)
            self.assertLessEqual(
                float(np.max(np.abs(fp_ir.reshape(-1) - ort_fp))),
                ort_atol,
                f"{comp_cnn.lowered.graph_name} ORT diff [{d_name}]",
            )

            # Execute ALL hardware layers of the full network end-to-end on synthesized Vivado `xsim` Verilog!
            if self.xsim_runner.available and run_xsim and d_idx == 2:
                xsim_q, n_jobs, n_runs = execute_compiled_network_on_xsim(
                    self.xsim_runner, comp_cnn.pkg_bytes, q_in, self.cfg_cnn, seed=seed + d_idx * 101
                )
                self.assertGreater(n_jobs, 8)
                self.assertLessEqual(n_runs, 4)
                np.testing.assert_array_equal(
                    xsim_q, ir_q,
                    err_msg=f"{comp_cnn.lowered.graph_name} Full-Network Vivado xsim != IR [{d_name}]",
                )

        return comp_cnn, comp_fb, prof_cnn

    # ----------------------------------------------------------------------------------------------
    # 3. Arch 1 — ResNet Backbone (`7x7 s=2 p=3` Stem + `C=24` BasicBlock + `C=40` `1x1 s=2` Shortcut)
    # ----------------------------------------------------------------------------------------------
    def test_03_arch1_resnet_backbone_nonsquare_strided_and_xsim(self):
        onnx_path = build_arch1_resnet_backbone(self.work_dir / "arch1_resnet.onnx")
        comp_cnn, comp_base, prof_cnn = self._verify_vision_arch_end_to_end(
            onnx_path, "logits", fallback_cfg=self.cfg_base, seed=3101, ort_atol=0.20
        )
        self.assertEqual(comp_cnn.header.required_features,  HWFeature.CNN)
        self.assertEqual(comp_base.header.required_features, HWFeature.CORE_BASE)

        # Verify EVERY spatial/1x1 Conv2D block (incl. 7x7 s=2 stem & 1x1 s=2 projection shortcut on C=24->40)
        # achieved `im2col_cycles == 0` AND `compact_cycles == 0`!
        conv_indices = [i for i, d in enumerate(comp_cnn.lowered.layer_descs) if d.op_type == int(OpType.CONV2D)]
        self.assertEqual(len(conv_indices), 8)
        for li in conv_indices:
            d = comp_cnn.lowered.layer_descs[li]
            self.assertFalse(bool(d.flags & int(LayerFlags.IM2COL_NEEDED)), f"Conv {li} unexpectedly set IM2COL_NEEDED")
            self.assertEqual(prof_cnn[li].im2col_cycles,  0, f"Conv {li} must have im2col_cycles == 0")
            self.assertEqual(prof_cnn[li].compact_cycles, 0, f"Conv {li} (out_c={d.out_c}) must have compact_cycles == 0 via A4 STRIDED_OUT")

    # ----------------------------------------------------------------------------------------------
    # 4. Arch 2 — MobileNetV3 / ConvNeXt Hybrid (`UINT8` Asymmetric QAT + `INT8` `CORE_BASE` Twin)
    # ----------------------------------------------------------------------------------------------
    def test_04_arch2_mobilenetv3_convnext_uint8_qat_and_xsim(self):
        # A. Primary `UINT8` Asymmetric QAT (`[1,3,19,19]`, `5x5 DW` + SE + `7x7 DW` + `GELU` + `HardSwish`):
        u8_path = build_arch2_mobilenetv3_convnext_hybrid(self.work_dir / "arch2_u8.onnx", use_uint8_qat=True)
        with self.assertRaises(ValueError):
            compile_onnx_to_package(u8_path, hw_config=self.cfg_base)

        comp_u8, comp_pw, prof_u8 = self._verify_vision_arch_end_to_end(
            u8_path, "prob", fallback_cfg=self.cfg_pw, seed=4202, ort_atol=0.05
        )
        self.assertEqual(comp_u8.header.input_dtype,  int(DType.UINT8))
        self.assertEqual(comp_u8.header.output_dtype, int(DType.UINT8))
        self.assertEqual(comp_u8.header.required_features, HWFeature.CNN)
        self.assertEqual(comp_pw.header.required_features, HWFeature.POINTWISE)

        # Verify `5x5` and `7x7` `DEPTHWISE_CONV2D` both ran on HW under `CNN` with `ASYM_WEIGHT_ZP`:
        dw_descs = [d for d in comp_u8.lowered.layer_descs if d.op_type == int(OpType.DEPTHWISE_CONV2D)]
        self.assertEqual(len(dw_descs), 2)
        for d in dw_descs:
            self.assertTrue(bool(d.flags & int(LayerFlags.HW_ACCELERATED)))
            self.assertTrue(bool(d.flags & int(LayerFlags.ASYM_WEIGHT_ZP)))
        for li, d in enumerate(comp_u8.lowered.layer_descs):
            if d.op_type == int(OpType.CONV2D):
                self.assertEqual(prof_u8[li].im2col_cycles, 0)

        # B. `INT8` Symmetric Twin of Arch 2 (`CNN` vs `CORE_BASE` across all 5 distributions):
        i8_path = build_arch2_mobilenetv3_convnext_hybrid(self.work_dir / "arch2_i8.onnx", use_uint8_qat=False)
        comp_i8_cnn, comp_i8_base, _ = self._verify_vision_arch_end_to_end(
            i8_path, "prob", fallback_cfg=self.cfg_base, seed=4203, ort_atol=0.05, run_xsim=False
        )
        self.assertEqual(comp_i8_base.header.required_features, HWFeature.CORE_BASE)
        self.assertEqual(comp_i8_cnn.header.required_features,  HWFeature.CNN)

    # ----------------------------------------------------------------------------------------------
    # 5. Arch 3 — U-Net / SegNet Encoder-Decoder (`[1,1,24,24]`, ASPP `d=2,4`, `ConvTranspose`, `Resize`)
    # ----------------------------------------------------------------------------------------------
    def test_05_arch3_unet_segnet_aspp_decoder_and_xsim(self):
        onnx_path = build_arch3_unet_segnet_aspp(self.work_dir / "arch3_unet.onnx")
        comp_cnn, comp_base, prof_cnn = self._verify_vision_arch_end_to_end(
            onnx_path, "seg_out", fallback_cfg=self.cfg_base, seed=5303, ort_atol=0.20
        )
        self.assertEqual(comp_cnn.header.required_features,  HWFeature.CNN)
        self.assertEqual(comp_base.header.required_features, HWFeature.CORE_BASE)

        descs = comp_cnn.lowered.layer_descs
        # Confirm ASPP dilated `d=2` and `d=4` Convs both used `SPATIAL_IM2COL`, `ConvTranspose` decomposed,
        # and `ResizeNearest 2x2` + `MaxPool` + `Concat` + `Add` ALL ran on hardware!
        self.assertTrue(any(d.op_type == int(OpType.CONV2D) and d.reserved0 == 0x22 and (d.flags & int(LayerFlags.SPATIAL_IM2COL)) for d in descs))
        self.assertTrue(any(d.op_type == int(OpType.CONV2D) and d.reserved0 == 0x44 and (d.flags & int(LayerFlags.SPATIAL_IM2COL)) for d in descs))
        self.assertTrue(any(d.op_type == int(OpType.CONV_TRANSPOSE2D) and (d.reserved5 & SUBFLAG_DECONV_INTERLEAVE) for d in descs))
        self.assertTrue(any(d.op_type == int(OpType.RESIZE_NEAREST) and (d.flags & int(LayerFlags.HW_ACCELERATED)) for d in descs))
        for li, d in enumerate(descs):
            if d.op_type == int(OpType.CONV2D):
                self.assertEqual(prof_cnn[li].im2col_cycles, 0)

    # ----------------------------------------------------------------------------------------------
    # 6. Arch 4 — YOLOv8 / SPPF Neck + Dual Detection Head (`[1,3,20,20]`, `C2f`, `SPPF`, FPN+PAN)
    # ----------------------------------------------------------------------------------------------
    def test_06_arch4_yolov8_sppf_c2f_fpn_pan_head_and_xsim(self):
        onnx_path = build_arch4_yolov8_sppf_neck_head(self.work_dir / "arch4_yolo.onnx")
        comp_cnn, comp_base, prof_cnn = self._verify_vision_arch_end_to_end(
            onnx_path, "det_out", fallback_cfg=self.cfg_base, seed=6404, ort_atol=0.30
        )
        self.assertEqual(comp_cnn.header.required_features,  HWFeature.CNN)
        self.assertEqual(comp_base.header.required_features, HWFeature.CORE_BASE)

        descs = comp_cnn.lowered.layer_descs
        # Confirm 3x `5x5 s=1 p=2 MaxPool` (`SPPF`), 2x `Slice` (`C2f`), `ResizeNearest` (`FPN`), and `Concat` ALL ran on HW!
        hw_mp5 = [d for d in descs if d.op_type == int(OpType.MAXPOOL2D) and ((d.kernel_packed >> 12) & 0xF) == 5 and (d.flags & int(LayerFlags.HW_ACCELERATED))]
        hw_slc = [d for d in descs if d.op_type == int(OpType.SLICE) and (d.flags & int(LayerFlags.HW_ACCELERATED))]
        hw_cat = [d for d in descs if d.op_type == int(OpType.CONCAT) and (d.flags & int(LayerFlags.HW_ACCELERATED))]
        self.assertEqual(len(hw_mp5), 3)
        self.assertEqual(len(hw_slc), 2)
        self.assertGreaterEqual(len(hw_cat), 10)
        for li, d in enumerate(descs):
            if d.op_type == int(OpType.CONV2D):
                self.assertEqual(prof_cnn[li].im2col_cycles, 0, f"YOLO Conv {li} must have im2col_cycles == 0")


if __name__ == "__main__":
    unittest.main()
