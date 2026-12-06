#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 3 Verification Suite: FEAT_TRANSFORMER (`TileTransposeUnit`, `BMM_DYN`, `NormReduceEngine`) & ViT."""

import ctypes
import logging
import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)

from migen import *
from migen.fhdl import verilog
from litedram.common import LiteDRAMNativePort

from litexnn.common import (
    LITEXNN_ABI_VERSION,
    LITEXNN_ALIGN_BYTES,
    LITEXNN_PKG_MAGIC,
    SUBFLAG_IN2_UINT8,
    SUBFLAG_STRIDED_IN2,
    TRANSPOSE_SUBOP_MAT2D,
    TRANSPOSE_SUBOP_SWAP_MID,
    ActType,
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
    compute_crc32,
    compute_norm_epilogue_params,
    eval_layernorm_rows_from_params,
    eval_rmsnorm_rows_from_params,
    eval_softmax_rows_from_params,
    pack_norm_epilogue_records,
    quantize_multiplier,
    requantize_int32,
)
from litexnn.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
    evaluate_graph_ir,
    quantize_input_nchw_to_nhwc,
    quantize_input_sequence,
)
from litexnn.core import NormReduceEngine, TileEngine, TileTransposeUnit
from litexnn.software import get_host_sources, get_include_dir, get_src_dir
from test.test_dma_u5 import _EngineWithDMA, make_litedram_native_model
from test.test_phase1_pointwise import CTileDesc, LITEXNN_ERR_HAL_CFG
from test.test_phase1_verify import (
    _VIVADO_BIN,
    _XSimEngineDMAHarness,
    generate_5_input_distributions,
    make_axi_stream_protocol_monitor,
    pack_flags_word,
    pack_quant_word,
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

class _ArrayCalibReader(CalibrationDataReader):
    def __init__(self, input_name: str, samples: list[np.ndarray]):
        self._items = [{input_name: s} for s in samples]
        self._iter = iter(self._items)

    def get_next(self):
        return next(self._iter, None)


def _quantize_qdq_onnx(
    fp32_path: Path,
    qdq_path: Path,
    input_name: str,
    calib_samples: list[np.ndarray],
    act_type: QuantType = QuantType.QInt8,
    wt_type: QuantType = QuantType.QInt8,
    per_channel: bool = True,
    act_sym: bool = True,
) -> Path:
    prep_path = fp32_path.with_name(fp32_path.stem + "_prep.onnx")
    prev_lvl = logging.getLogger().level
    logging.getLogger().setLevel(logging.ERROR)
    try:
        quant_pre_process(
            input_model_path=str(fp32_path),
            output_model_path=str(prep_path),
            skip_symbolic_shape=True,
        )
        quantize_static(
            model_input=str(prep_path),
            model_output=str(qdq_path),
            calibration_data_reader=_ArrayCalibReader(input_name, calib_samples),
            quant_format=QuantFormat.QDQ,
            activation_type=act_type,
            weight_type=wt_type,
            per_channel=per_channel,
            extra_options={
                "ActivationSymmetric": act_sym,
                "WeightSymmetric": (wt_type == QuantType.QInt8),
            },
        )
    finally:
        logging.getLogger().setLevel(prev_lvl)
    return qdq_path


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom < 1e-12:
        return 1.0
    return float(np.dot(af, bf) / denom)


def _build_single_layer_pkg(
    cfg: HardwareConfig,
    desc: LayerDesc,
    epilogue_blob: bytes,
    arena_bytes: int,
    input_offset: int,
    input_bytes: int,
    output_offset: int,
    output_bytes: int,
    input_dtype: DType = DType.INT8,
    output_dtype: DType = DType.INT8,
) -> bytes:
    layers_raw = desc.pack()
    w_off = align_up(PackageHeader.SIZE_BYTES + len(layers_raw), LITEXNN_ALIGN_BYTES)
    layers_pad = b"\x00" * (w_off - (PackageHeader.SIZE_BYTES + len(layers_raw)))
    epi_pad = align_up(len(epilogue_blob), LITEXNN_ALIGN_BYTES) - len(epilogue_blob)
    epi_aligned = epilogue_blob + (b"\x00" * epi_pad)
    payload = layers_raw + layers_pad + epi_aligned
    hdr = PackageHeader(
        magic           = LITEXNN_PKG_MAGIC,
        abi_version     = LITEXNN_ABI_VERSION,
        flags           = int(cfg.features) & 0xFFFF,
        num_layers      = 1,
        arena_bytes     = arena_bytes,
        input_offset    = input_offset,
        input_bytes     = input_bytes,
        output_offset   = output_offset,
        output_bytes    = output_bytes,
        tile_m          = cfg.tile_m,
        tile_n          = cfg.tile_n,
        tile_k          = cfg.tile_k,
        reserved_u8     = cfg.simd_k,
        input_dtype     = int(input_dtype),
        output_dtype    = int(output_dtype),
        input_zp        = 0,
        output_zp       = 0,
        weights_offset  = w_off,
        weights_bytes   = 0,
        epilogue_offset = w_off,
        epilogue_bytes  = len(epi_aligned),
        payload_crc32   = compute_crc32(payload),
    )
    return hdr.pack() + payload


def _append_mhsa_block(
    nodes: list,
    inits: list,
    rng: np.random.Generator,
    prefix: str,
    in_name: str,
    seq_len: int,
    embed_dim: int,
    num_heads: int,
) -> str:
    head_dim = embed_dim // num_heads
    for tag in ("q", "k", "v", "o"):
        w = (rng.standard_normal((embed_dim, embed_dim)) * 0.18).astype(np.float32)
        b = (rng.standard_normal((embed_dim,)) * 0.04).astype(np.float32)
        inits.append(numpy_helper.from_array(w, f"{prefix}_w_{tag}"))
        inits.append(numpy_helper.from_array(b, f"{prefix}_b_{tag}"))

    inits.append(numpy_helper.from_array(np.array([1, seq_len, num_heads, head_dim], dtype=np.int64), f"{prefix}_sh_4d"))
    inits.append(numpy_helper.from_array(np.array([1, seq_len, embed_dim], dtype=np.int64), f"{prefix}_sh_3d"))
    inits.append(numpy_helper.from_array(np.array(1.0 / math.sqrt(head_dim), dtype=np.float32), f"{prefix}_scale"))

    for tag in ("q", "k", "v"):
        nodes.append(helper.make_node("MatMul", [in_name, f"{prefix}_w_{tag}"], [f"{prefix}_{tag}_mm"], name=f"{prefix}_{tag}_mm"))
        nodes.append(helper.make_node("Add", [f"{prefix}_{tag}_mm", f"{prefix}_b_{tag}"], [f"{prefix}_{tag}_lin"], name=f"{prefix}_{tag}_add"))
        nodes.append(helper.make_node("Reshape", [f"{prefix}_{tag}_lin", f"{prefix}_sh_4d"], [f"{prefix}_{tag}_4d"], name=f"{prefix}_{tag}_rsh"))

    nodes.append(helper.make_node("Transpose", [f"{prefix}_q_4d"], [f"{prefix}_q_h"], perm=[0, 2, 1, 3], name=f"{prefix}_q_tr"))
    nodes.append(helper.make_node("Transpose", [f"{prefix}_v_4d"], [f"{prefix}_v_h"], perm=[0, 2, 1, 3], name=f"{prefix}_v_tr"))
    nodes.append(helper.make_node("Transpose", [f"{prefix}_k_4d"], [f"{prefix}_k_h"], perm=[0, 2, 1, 3], name=f"{prefix}_k_tr1"))
    nodes.append(helper.make_node("Transpose", [f"{prefix}_k_h"], [f"{prefix}_k_t"], perm=[0, 1, 3, 2], name=f"{prefix}_k_tr2"))

    nodes.append(helper.make_node("MatMul", [f"{prefix}_q_h", f"{prefix}_k_t"], [f"{prefix}_qk"], name=f"{prefix}_bmm_qk"))
    nodes.append(helper.make_node("Mul", [f"{prefix}_qk", f"{prefix}_scale"], [f"{prefix}_qk_sc"], name=f"{prefix}_qk_mul"))
    nodes.append(helper.make_node("Softmax", [f"{prefix}_qk_sc"], [f"{prefix}_attn"], axis=-1, name=f"{prefix}_sm"))
    nodes.append(helper.make_node("MatMul", [f"{prefix}_attn", f"{prefix}_v_h"], [f"{prefix}_ctx_4d"], name=f"{prefix}_bmm_av"))
    nodes.append(helper.make_node("Transpose", [f"{prefix}_ctx_4d"], [f"{prefix}_ctx_tr"], perm=[0, 2, 1, 3], name=f"{prefix}_ctx_swap"))
    nodes.append(helper.make_node("Reshape", [f"{prefix}_ctx_tr", f"{prefix}_sh_3d"], [f"{prefix}_ctx_3d"], name=f"{prefix}_ctx_rsh"))
    nodes.append(helper.make_node("MatMul", [f"{prefix}_ctx_3d", f"{prefix}_w_o"], [f"{prefix}_out_mm"], name=f"{prefix}_out_mm"))
    nodes.append(helper.make_node("Add", [f"{prefix}_out_mm", f"{prefix}_b_o"], [f"{prefix}_out"], name=f"{prefix}_out_add"))
    return f"{prefix}_out"


def _append_decomposed_layernorm(
    nodes: list,
    inits: list,
    rng: np.random.Generator,
    prefix: str,
    in_name: str,
    ch: int,
) -> str:
    gamma = (0.85 + 0.3 * rng.random((ch,))).astype(np.float32)
    beta = (rng.standard_normal((ch,)) * 0.04).astype(np.float32)
    inits.extend([
        numpy_helper.from_array(gamma, f"{prefix}_gamma"),
        numpy_helper.from_array(beta, f"{prefix}_beta"),
        numpy_helper.from_array(np.array(1e-5, dtype=np.float32), f"{prefix}_eps"),
        numpy_helper.from_array(np.array(2.0, dtype=np.float32), f"{prefix}_two"),
        numpy_helper.from_array(np.array([-1], dtype=np.int64), f"{prefix}_ax"),
    ])
    nodes.extend([
        helper.make_node("ReduceMean", [in_name, f"{prefix}_ax"], [f"{prefix}_mean"], keepdims=1, name=f"{prefix}_m1"),
        helper.make_node("Sub", [in_name, f"{prefix}_mean"], [f"{prefix}_diff"], name=f"{prefix}_sub"),
        helper.make_node("Pow", [f"{prefix}_diff", f"{prefix}_two"], [f"{prefix}_sq"], name=f"{prefix}_sq"),
        helper.make_node("ReduceMean", [f"{prefix}_sq", f"{prefix}_ax"], [f"{prefix}_var"], keepdims=1, name=f"{prefix}_m2"),
        helper.make_node("Add", [f"{prefix}_var", f"{prefix}_eps"], [f"{prefix}_veps"], name=f"{prefix}_eps_add"),
        helper.make_node("Sqrt", [f"{prefix}_veps"], [f"{prefix}_std"], name=f"{prefix}_sqrt"),
        helper.make_node("Div", [f"{prefix}_diff", f"{prefix}_std"], [f"{prefix}_norm"], name=f"{prefix}_div"),
        helper.make_node("Mul", [f"{prefix}_norm", f"{prefix}_gamma"], [f"{prefix}_sc"], name=f"{prefix}_mg"),
        helper.make_node("Add", [f"{prefix}_sc", f"{prefix}_beta"], [f"{prefix}_out"], name=f"{prefix}_ab"),
    ])
    return f"{prefix}_out"


def _append_decomposed_rmsnorm(
    nodes: list,
    inits: list,
    rng: np.random.Generator,
    prefix: str,
    in_name: str,
    ch: int,
) -> str:
    gamma = (0.85 + 0.3 * rng.random((ch,))).astype(np.float32)
    inits.extend([
        numpy_helper.from_array(gamma, f"{prefix}_gamma"),
        numpy_helper.from_array(np.array(1e-5, dtype=np.float32), f"{prefix}_eps"),
        numpy_helper.from_array(np.array(2.0, dtype=np.float32), f"{prefix}_two"),
        numpy_helper.from_array(np.array([-1], dtype=np.int64), f"{prefix}_ax"),
    ])
    nodes.extend([
        helper.make_node("Pow", [in_name, f"{prefix}_two"], [f"{prefix}_sq"], name=f"{prefix}_sq"),
        helper.make_node("ReduceMean", [f"{prefix}_sq", f"{prefix}_ax"], [f"{prefix}_ms"], keepdims=1, name=f"{prefix}_rm"),
        helper.make_node("Add", [f"{prefix}_ms", f"{prefix}_eps"], [f"{prefix}_mse"], name=f"{prefix}_eps_add"),
        helper.make_node("Sqrt", [f"{prefix}_mse"], [f"{prefix}_rms"], name=f"{prefix}_sqrt"),
        helper.make_node("Div", [in_name, f"{prefix}_rms"], [f"{prefix}_norm"], name=f"{prefix}_div"),
        helper.make_node("Mul", [f"{prefix}_norm", f"{prefix}_gamma"], [f"{prefix}_out"], name=f"{prefix}_mg"),
    ])
    return f"{prefix}_out"


def _append_decomposed_erf_gelu(nodes: list, inits: list, prefix: str, in_name: str) -> str:
    inits.extend([
        numpy_helper.from_array(np.array(math.sqrt(2.0), dtype=np.float32), f"{prefix}_sqrt2"),
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), f"{prefix}_one"),
        numpy_helper.from_array(np.array(0.5, dtype=np.float32), f"{prefix}_half"),
    ])
    nodes.extend([
        helper.make_node("Div", [in_name, f"{prefix}_sqrt2"], [f"{prefix}_div"], name=f"{prefix}_div"),
        helper.make_node("Erf", [f"{prefix}_div"], [f"{prefix}_erf"], name=f"{prefix}_erf"),
        helper.make_node("Add", [f"{prefix}_erf", f"{prefix}_one"], [f"{prefix}_add1"], name=f"{prefix}_add1"),
        helper.make_node("Mul", [in_name, f"{prefix}_add1"], [f"{prefix}_mul1"], name=f"{prefix}_mul1"),
        helper.make_node("Mul", [f"{prefix}_mul1", f"{prefix}_half"], [f"{prefix}_out"], name=f"{prefix}_mul2"),
    ])
    return f"{prefix}_out"


class _XSimBatchRunner:
    """Reusable Vivado `xsim` snapshot runner for `TileEngine(cfg) + TensorDMA`."""

    ADDR_WIDTH = 15  # 32,768 x 128b = 512 KiB simulated DRAM
    MAX_WORDS  = 1 << ADDR_WIDTH
    MAX_JOBS   = 2048

    def __init__(self, work_dir: Path, tag: str, cfg: HardwareConfig, gate_cfgs: list[tuple[str, HardwareConfig]] | None = None):
        self.tag = tag
        self.cfg = cfg
        self.sim_dir = work_dir / f"xsim_{tag}"
        self.sim_dir.mkdir(parents=True, exist_ok=True)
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
            if HWFeature.TRANSFORMER not in g_cfg.features:
                bad_flags = [pack_flags_word(op_mode=m) for m in (8, 9, 10, 11, 12)]
            else:
                bad_flags = [
                    pack_flags_word(op_mode=int(HWOpMode.BMM_DYN), in_dtype=int(DType.UINT8)),
                    pack_flags_word(op_mode=int(HWOpMode.BMM_DYN), fused_lut=1),
                    pack_flags_word(op_mode=int(HWOpMode.LAYERNORM), in_dtype=int(DType.UINT8)),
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

    reg [31:0] sim_cfg [0:3];
    reg [31:0] jobs_flat [0:{self.MAX_JOBS * 15 - 1}];
    reg [31:0] seed_reg = 32'hCAFE_2026;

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
        .clk(sys_clk), .rst(sys_rst), .seed_in(seed_reg),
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
    ) -> bytearray:
        if len(jobs) > self.MAX_JOBS:
            raise ValueError(f"Job count {len(jobs)} exceeds MAX_JOBS={self.MAX_JOBS}.")
        total_bytes = align_up(max(16, len(mem_init)), 16)
        n_words     = total_bytes // 16
        padded      = bytearray(total_bytes)
        padded[:len(mem_init)] = mem_init

        (self.sim_dir / "sim_cfg.hex").write_text(
            f"{len(jobs):08x}\n{n_words - 1:08x}\n{seed & 0xFFFFFFFF:08x}\n{1 if run_gates else 0:08x}\n",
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
    bridge_c = work_dir / "xsim_hal_bridge.c"
    bridge_so = work_dir / "liblitexnn_p3_xsim.so"
    bridge_c.write_text(r"""
#include <stddef.h>
#include <stdint.h>
#include "litexnn_hal.h"

typedef void (*litexnn_xsim_flush_fn)(void);

static uint32_t              g_csr[32];
static uintptr_t             g_dram_base = 0u;
static uint32_t              g_jobs[2048 * 15];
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
    if ((v & LITEXNN_CTRL_START) != 0u && g_job_cnt < 2048u) {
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
    lib.xsim_bridge_pop_jobs.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    lib.xsim_bridge_pop_jobs.restype = ctypes.c_uint32
    return lib


def _run_full_pkg_on_vivado_xsim(
    xsim_lib: ctypes.CDLL,
    runner: _XSimBatchRunner,
    pkg_bytes: bytes,
    q_in: np.ndarray,
    out_bytes: int,
    out_np_dtype: np.dtype,
    seed: int = 0x20261205,
    caps_cfg: HardwareConfig | None = None,
) -> tuple[np.ndarray, int]:
    """Execute an entire compiled `litexnn_pkg.bin` end-to-end on Vivado `xsim` via `litexnn_hal_litex.c`."""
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

    @ctypes.CFUNCTYPE(None)
    def _flush_cb():
        nonlocal dispatched_tiles
        n_jobs = int(xsim_lib.xsim_bridge_pop_jobs(words_buf))
        if n_jobs == 0:
            return
        dispatched_tiles += n_jobs
        jobs = [
            tuple(int(words_buf[j * 15 + k]) for k in range(15))
            for j in range(n_jobs)
        ]
        cur_img = dram.read_bytes(tot_bytes, 0)
        new_img = runner.run_jobs(cur_img, jobs, seed=seed ^ dispatched_tiles)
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

    rc = xsim_lib.litexnn_run(
        ctypes.byref(ctx),
        dram.addr + in_off,
        dram.addr + out_off,
    )
    if rc != LITEXNN_OK:
        raise AssertionError(f"xsim litexnn_run failed with rc={rc}")

    # Flush any residual queued jobs if direct_out_hw skipped arena copy.
    _flush_cb()
    out_raw = dram.read_bytes(out_bytes, out_off)
    return np.frombuffer(out_raw, dtype=out_np_dtype).copy(), dispatched_tiles


# Phase 3 Test Suite -------------------------------------------------------------------------------

class TestPhase3Transformer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work_root = Path("/tmp/opencode/litexnn/phase3_impl")
        cls.work_root.mkdir(parents=True, exist_ok=True)
        cls._tmpdir = tempfile.TemporaryDirectory(dir=cls.work_root, prefix="unit_p3_")
        cls.work_dir = Path(cls._tmpdir.name)

        cls.so_path = cls.work_dir / "liblitexnn_p3.so"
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

        cls.xsim_lib = _build_xsim_litex_runtime_so(cls.work_dir)
        cls._xsim_vit: _XSimBatchRunner | None = None
        cls._xsim_seq: _XSimBatchRunner | None = None

    @classmethod
    def _get_xsim_vit_runner(cls) -> _XSimBatchRunner:
        if cls._xsim_vit is None:
            cls._xsim_vit = _XSimBatchRunner(
                cls.work_dir,
                "vit_p3",
                HardwareConfig(features="VIT"),
                gate_cfgs=[
                    ("cnn", HardwareConfig(features="CNN")),
                ],
            )
        return cls._xsim_vit

    @classmethod
    def _get_xsim_seq_runner(cls) -> _XSimBatchRunner:
        return cls._get_xsim_vit_runner()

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

    # ----------------------------------------------------------------------------------------------
    # 1. Migen RTL (`TileEngine + TensorDMA`) vs C SW HAL vs `GoldenTileEmulator` + Feature Gating
    # ----------------------------------------------------------------------------------------------
    def test_01_rtl_migen_transformer_ops_backpressure_and_gating(self):
        """Verify Migen RTL == C SW HAL == GoldenTileEmulator across all Phase 3 ops + feature gating."""
        for feat in ("VIT", "SEQ_TF", "TRANSFORMER"):
            f_cfg = HardwareConfig(tile_m=4, tile_n=4, tile_k=4, simd_k=4, lanes_n=4, dma_bus_width=32, features=feat)
            eng_f = TileEngine(f_cfg)
            self.assertIsInstance(eng_f.transpose, TileTransposeUnit, feat)
            self.assertIsInstance(eng_f.norm_reduce, NormReduceEngine, feat)

        # Combine `CNN` / `POINTWISE` / `CORE_BASE` `cfg_err` gate checks (no `NormReduceEngine` -> < 0.2s):
        gate_suite = Module()
        gate_duts = {}
        for feat in ("CNN", "POINTWISE", "CORE_BASE"):
            g_cfg = HardwareConfig(tile_m=4, tile_n=4, tile_k=4, simd_k=4, lanes_n=4, dma_bus_width=32, features=feat)
            eng_g = TileEngine(g_cfg)
            self.assertFalse(hasattr(eng_g, "transpose"), feat)
            self.assertFalse(hasattr(eng_g, "norm_reduce"), feat)
            self._set_sw_caps(g_cfg)
            dummy = AlignedBuffer(512)
            for mode in (8, 9, 10, 11, 12):
                bad_td = CTileDesc(
                    in_base=dummy.addr, in2_base=dummy.addr, epi_base=dummy.addr, out_base=dummy.addr + 256,
                    in_row_stride=4, out_row_stride=4, in2_stride=4, k_len=4,
                    op_mode=mode, in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                )
                self.assertEqual(
                    self.lib.litexnn_hal_run_tile(0, ctypes.byref(bad_td), None, None),
                    LITEXNN_ERR_HAL_CFG,
                )
            setattr(gate_suite.submodules, f"g_{feat.lower()}", eng_g)
            gate_duts[feat] = eng_g

        def tb_all_gates():
            for feat in ("CNN", "POINTWISE", "CORE_BASE"):
                d = gate_duts[feat]
                for mode in (8, 9, 10, 11, 12):
                    yield d.ctrl.fields.soft_reset.eq(1)
                    yield
                    yield d.ctrl.fields.soft_reset.eq(0)
                    yield
                    yield d.k_len.storage.eq(4)
                    yield d.in_row_stride.storage.eq(4)
                    yield d.out_row_stride.storage.eq(4)
                    yield d.in2_stride.storage.eq(4)
                    yield d.flags.fields.op_mode.eq(mode)
                    yield d.flags.fields.in_dtype.eq(int(DType.INT8))
                    yield d.flags.fields.w_dtype.eq(int(DType.INT8))
                    yield
                    yield d.ctrl.fields.start.eq(1)
                    yield
                    yield d.ctrl.fields.start.eq(0)
                    yield
                    self.assertEqual((yield d.status.fields.cfg_err), 1, f"{feat} mode={mode}")
                    self.assertEqual((yield d.status.fields.done), 1)
                    self.assertEqual((yield d.status.fields.busy), 0)

        run_simulation(gate_suite, tb_all_gates())

        d_tf = TileEngine(HardwareConfig(tile_m=4, tile_n=4, tile_k=4, simd_k=4, lanes_n=4, dma_bus_width=32, features="TRANSFORMER"))

        def tb_tf_gate():
            for op_m, in_dt, flut in [
                (int(HWOpMode.BMM_DYN),   int(DType.UINT8), 0),
                (int(HWOpMode.BMM_DYN),   int(DType.INT8),  1),
                (int(HWOpMode.LAYERNORM), int(DType.UINT8), 0),
            ]:
                yield d_tf.ctrl.fields.soft_reset.eq(1)
                yield
                yield d_tf.ctrl.fields.soft_reset.eq(0)
                yield
                yield d_tf.k_len.storage.eq(4)
                yield d_tf.in_row_stride.storage.eq(4)
                yield d_tf.out_row_stride.storage.eq(4)
                yield d_tf.in2_stride.storage.eq(4)
                yield d_tf.flags.fields.op_mode.eq(op_m)
                yield d_tf.flags.fields.in_dtype.eq(in_dt)
                yield d_tf.flags.fields.w_dtype.eq(int(DType.INT8))
                yield d_tf.flags.fields.fused_lut.eq(flut)
                yield
                yield d_tf.ctrl.fields.start.eq(1)
                yield
                yield d_tf.ctrl.fields.start.eq(0)
                yield
                self.assertEqual((yield d_tf.status.fields.cfg_err), 1)

        run_simulation(d_tf, tb_tf_gate())

        # Now run Migen `TileEngine(SEQ_TF) + TensorDMA` with random backpressure across all Phase 3 ops!
        rng = np.random.default_rng(20261205)
        cfg = HardwareConfig(
            tile_m=4, tile_n=4, tile_k=4, simd_k=4, lanes_n=4, dma_bus_width=32, features="SEQ_TF"
        )
        self._set_sw_caps(cfg)

        mem_rtl = bytearray(0x20000)
        mem_sw  = AlignedBuffer(0x20000)

        lut_u8 = bytes(((255 - i) ^ 0x3C) & 0xFF for i in range(256))
        mem_rtl[0x0100:0x0200] = lut_u8

        # Op 1: BMM_DYN `transB=0`, INT8, partial `m_valid=3, k_valid=3 (k_len=4), n_valid=3`
        a_i8 = rng.integers(-120, 120, size=(3, 4), dtype=np.int8)
        b_i8 = rng.integers(-120, 120, size=(3, 4), dtype=np.int8)
        zp_a0, zp_b0, out_zp0 = -9, 14, -3
        m0, r0 = quantize_multiplier(0.025)
        epi_bmm0 = ChannelEpilogue(4 * zp_a0 * zp_b0 + 45, int(m0), int(r0), 0).pack().ljust(64, b"\x00")
        mem_rtl[0x0400:0x0400 + a_i8.nbytes] = a_i8.tobytes()
        mem_rtl[0x0800:0x0800 + b_i8.nbytes] = b_i8.tobytes()
        mem_rtl[0x0C00:0x0C00 + len(epi_bmm0)] = epi_bmm0

        # Op 2: BMM_DYN `transB=1`, UINT8 asym + per-channel + `FUSED_LUT`, partial `m_valid=3, k_valid=3, n_valid=3`
        a_u8 = rng.integers(0, 256, size=(3, 4), dtype=np.uint8)
        b_u8 = rng.integers(0, 256, size=(3, 4), dtype=np.uint8)
        zpa_u, zpb_u, out_zpu = 121, 136, 128
        zpa_s = int(np.uint8(zpa_u ^ 0x80).view(np.int8))
        zpb_s = int(np.uint8(zpb_u ^ 0x80).view(np.int8))
        m_u, r_u = quantize_multiplier(rng.uniform(0.01, 0.03, size=(4,)))
        rb_u = rng.integers(-150, 151, size=(4,), dtype=np.int32)
        epi_bmm1 = b"".join(
            ChannelEpilogue(int(rb_u[c]) + 4 * zpa_s * zpb_s, int(m_u[c]), int(r_u[c]), 0).pack()
            for c in range(4)
        )
        mem_rtl[0x1000:0x1000 + a_u8.nbytes] = a_u8.tobytes()
        mem_rtl[0x1400:0x1400 + b_u8.nbytes] = b_u8.tobytes()
        mem_rtl[0x1800:0x1800 + len(epi_bmm1)] = epi_bmm1

        # Op 3: TRANSPOSE_2D (`MAT2D`) partial `m_valid=3, n_valid=3` (`in_zp = -7`)
        tr_in = rng.integers(-128, 128, size=(3, 4), dtype=np.int8)
        mem_rtl[0x2000:0x2000 + tr_in.nbytes] = tr_in.tobytes()

        # Op 4: ROW_SOFTMAX (`c_valid=7, row_bytes=8, num_rows=1`; `c_valid=50` verified in xsim Tests 2/4/5)
        seq7 = rng.integers(-128, 128, size=(1, 8), dtype=np.int8)
        mem_rtl[0x2400:0x2400 + seq7.nbytes] = seq7.tobytes()

        sm_m, sm_r = quantize_multiplier(0.075 * 32.0)
        sm_inv = int(round(256.0 * 65536.0))
        epi_sm = ChannelEpilogue(sm_inv, int(sm_m), int(sm_r), 0).pack().ljust(64, b"\x00")
        mem_rtl[0x2800:0x2800 + len(epi_sm)] = epi_sm

        # Op 5 & 6: LAYERNORM & RMSNORM (`c_valid=3, row_bytes=4, num_rows=1`)
        seq3 = rng.integers(-128, 128, size=(1, 4), dtype=np.int8)
        mem_rtl[0x2A00:0x2A00 + seq3.nbytes] = seq3.tobytes()
        ln_eps, ln_g, ln_b = compute_norm_epilogue_params(
            0.045, 0.038, 1e-5, rng.uniform(0.5, 1.8, 3), rng.uniform(-0.4, 0.4, 3), num_channels=3
        )
        epi_ln = pack_norm_epilogue_records(ln_eps, ln_g, ln_b, per_channel=True, align=64)
        epi_rms = pack_norm_epilogue_records(ln_eps, ln_g, None, per_channel=True, align=64)
        mem_rtl[0x3000:0x3000 + len(epi_ln)] = epi_ln
        mem_rtl[0x3600:0x3600 + len(epi_rms)] = epi_rms

        ctypes.memmove(mem_sw.addr, bytes(mem_rtl), len(mem_rtl))

        jobs = [
            ("bmm_i8_tb0", 0x8000, 3 * 4, dict(
                op_mode=HWOpMode.BMM_DYN, per_channel=0, modifier_flag=0,
                in_b=0x0400, in2_b=0x0800, epi_b=0x0C00, out_b=0x8000,
                in_s=4, in2_s=4, out_s=4, k_len=4, m_valid=3,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=out_zp0, cmin=-128, cmax=127,
                sp_cfg=3, pad_zp=((zp_b0 & 0xFF) << 8) | (zp_a0 & 0xFF), tcoord=3,
            )),
            ("bmm_u8_tb1_lut", 0x8400, 3 * 4, dict(
                op_mode=HWOpMode.BMM_DYN, per_channel=1, modifier_flag=1, fused_lut=1,
                in_b=0x1000, in2_b=0x1400, w_b=0x0100, lut_b=0x0100, epi_b=0x1800, out_b=0x8400,
                in_s=4, in2_s=4, out_s=4, k_len=4, m_valid=3,
                in_dt=DType.UINT8, w_dt=DType.UINT8, out_dt=DType.UINT8,
                out_zp=out_zpu, cmin=5, cmax=250,
                sp_cfg=3, pad_zp=((zpb_u & 0xFF) << 8) | (zpa_u & 0xFF), tcoord=3,
            )),
            ("transpose_mat2d", 0x8800, 3 * 4, dict(
                op_mode=HWOpMode.TRANSPOSE_2D, per_channel=0,
                in_b=0x2000, out_b=0x8800,
                in_s=4, out_s=4, k_len=4, m_valid=3,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=0, cmin=-128, cmax=127,
                sp_cfg=0, pad_zp=(-7) & 0xFF, tcoord=3,
            )),
            ("row_softmax_c3", 0x9000, 1 * 4, dict(
                op_mode=HWOpMode.ROW_SOFTMAX, per_channel=0,
                in_b=0x2400, epi_b=0x2800, out_b=0x9000,
                in_s=4, out_s=4, k_len=4, m_valid=0,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=-128, cmin=-128, cmax=127,
                sp_cfg=(3 << 16) | 1, pad_zp=0, tcoord=0,
            )),
            ("layernorm_c3", 0x9400, 1 * 4, dict(
                op_mode=HWOpMode.LAYERNORM, per_channel=1,
                in_b=0x2A00, epi_b=0x3000, out_b=0x9400,
                in_s=4, out_s=4, k_len=4, m_valid=0,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=3, cmin=-120, cmax=120,
                sp_cfg=(3 << 16) | 1, pad_zp=(-4) & 0xFF, tcoord=0,
            )),
            ("rmsnorm_c3", 0x9800, 1 * 4, dict(
                op_mode=HWOpMode.RMSNORM, per_channel=1,
                in_b=0x2A00, epi_b=0x3600, out_b=0x9800,
                in_s=4, out_s=4, k_len=4, m_valid=0,
                in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                out_zp=-2, cmin=-128, cmax=127,
                sp_cfg=(3 << 16) | 1, pad_zp=(-4) & 0xFF, tcoord=0,
            )),
        ]

        rd_port = LiteDRAMNativePort("read",  address_width=19, data_width=32)
        wr_port = LiteDRAMNativePort("write", address_width=19, data_width=32)
        dut = _EngineWithDMA(cfg, rd_port=rd_port, wr_port=wr_port, fifo_depth=16)
        eng = dut.engine

        def run_rtl_job(kw):
            yield eng.flags.fields.accum_init.eq(1)
            yield eng.flags.fields.accum_out.eq(1)
            yield eng.flags.fields.per_channel.eq(kw.get("per_channel", 0))
            yield eng.flags.fields.op_mode.eq(int(kw["op_mode"]))
            yield eng.flags.fields.in_dtype.eq(int(kw["in_dt"]))
            yield eng.flags.fields.w_dtype.eq(int(kw["w_dt"]))
            yield eng.flags.fields.out_dtype.eq(int(kw["out_dt"]))
            yield eng.flags.fields.m_valid.eq(kw.get("m_valid", 0))
            yield eng.flags.fields.fused_lut.eq(kw.get("fused_lut", 0))
            yield eng.flags.fields.asym_w_zp.eq(0)
            yield eng.flags.fields.modifier_flag.eq(kw.get("modifier_flag", 0))
            yield eng.flags.fields.spatial_im2col.eq(0)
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
            yield eng.in2_base.storage.eq(kw.get("in2_b", 0))
            yield eng.in2_stride.storage.eq(kw.get("in2_s", 0))
            yield eng.spatial_cfg.storage.eq(kw["sp_cfg"])
            yield eng.window_cfg.storage.eq(0)
            yield eng.pad_zp_cfg.storage.eq(kw["pad_zp"])
            yield eng.tile_coord.storage.eq(kw["tcoord"])
            yield
            yield eng.ctrl.fields.start.eq(1)
            yield
            yield eng.ctrl.fields.start.eq(0)
            yield
            for _ in range(150000):
                if (yield eng.status.fields.done) and not (yield eng.status.fields.busy):
                    break
                yield
            self.assertEqual((yield eng.status.fields.done), 1)
            self.assertEqual((yield eng.status.fields.dma_err), 0)
            self.assertEqual((yield eng.status.fields.cfg_err), 0)

        def tb():
            for _lbl, _off, _len, kw in jobs:
                yield from run_rtl_job(kw)

        run_simulation(
            dut,
            [
                tb(),
                make_litedram_native_model(rd_port, wr_port, mem_rtl, rd_latency=1, seed=2026),
            ],
        )

        # Compare Migen RTL 0-ULP against C SW HAL AND GoldenTileEmulator!
        b = mem_sw.addr
        for lbl, out_off, out_len, kw in jobs:
            td = CTileDesc(
                in_base        = b + kw["in_b"],
                weight_base    = (b + kw["w_b"]) if "w_b" in kw else None,
                epi_base       = (b + kw["epi_b"]) if "epi_b" in kw else None,
                out_base       = b + kw["out_b"],
                in2_base       = (b + kw["in2_b"]) if "in2_b" in kw else None,
                lut_base       = (b + kw["lut_b"]) if "lut_b" in kw else None,
                in_row_stride  = kw["in_s"],
                out_row_stride = kw["out_s"],
                in2_stride     = kw.get("in2_s", 0),
                k_len          = kw["k_len"],
                spatial_cfg    = kw["sp_cfg"],
                pad_zp_cfg     = kw["pad_zp"],
                op_mode        = int(kw["op_mode"]),
                accum_init     = 1,
                accum_out      = 1,
                per_channel    = kw.get("per_channel", 0),
                in_dtype       = int(kw["in_dt"]),
                w_dtype        = int(kw["w_dt"]),
                out_dtype      = int(kw["out_dt"]),
                fused_lut      = kw.get("fused_lut", 0),
                modifier_flag  = kw.get("modifier_flag", 0),
                out_zp         = ctypes.c_int8(kw["out_zp"] & 0xFF).value,
                clamp_min      = ctypes.c_int8(kw["cmin"] & 0xFF).value,
                clamp_max      = ctypes.c_int8(kw["cmax"] & 0xFF).value,
                m_valid        = kw.get("m_valid", 0),
                tile_coord     = kw["tcoord"],
            )
            self.assertEqual(self.lib.litexnn_hal_run_tile(0, ctypes.byref(td), None, None), LITEXNN_OK, lbl)
            self.assertEqual(
                bytes(mem_rtl[out_off:out_off + out_len]),
                mem_sw.read_bytes(out_len, out_off),
                f"Migen RTL != C SW HAL on {lbl}",
            )

        # Cross-check GoldenTileEmulator on each Phase 3 op (`BMM` tb0 & tb1+LUT, `MAT2D`, `SOFTMAX`, `LN`, `RMS`)!
        # 1) BMM tb=0 INT8 & BMM tb=1 UINT8 + FUSED_LUT
        bmm0_pkg = _build_single_layer_pkg(
            cfg,
            LayerDesc(
                op_type=int(OpType.BATCHED_MATMUL), act_type=int(ActType.NONE),
                in_dtype=int(DType.INT8), w_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.STRIDED_IN),
                in_h=1, in_w=3, in_c=3, out_h=1, out_w=3, out_c=3,
                m_padded=4, n_padded=4, k_padded=4,
                in_arena_off=0, in2_arena_off=512, out_arena_off=2048, epilogue_pkg_off=0,
                clamp_min=-128, clamp_max=127, in_zp=zp_a0, out_zp=out_zp0,
                reserved2=zp_b0 & 0xFF, reserved3=1, reserved4=0,
                reserved5=SUBFLAG_STRIDED_IN2,
            ),
            epi_bmm0,
            arena_bytes=4096, input_offset=0, input_bytes=1024, output_offset=2048, output_bytes=3 * 3,
        )
        in_combo0 = np.zeros((1024,), dtype=np.int8)
        in_combo0[:a_i8.nbytes] = a_i8.reshape(-1)
        in_combo0[512:512 + b_i8.nbytes] = b_i8.reshape(-1)
        emu_bmm0 = GoldenTileEmulator(bmm0_pkg, hw_config=cfg).run(in_combo0).reshape(3, 3)
        rtl_bmm0 = np.frombuffer(bytes(mem_rtl[0x8000:0x8000 + 3 * 4]), dtype=np.int8).reshape(3, 4)[:, :3]
        np.testing.assert_array_equal(emu_bmm0, rtl_bmm0)

        bmm1_pkg = _build_single_layer_pkg(
            cfg,
            LayerDesc(
                op_type=int(OpType.BATCHED_MATMUL), act_type=int(ActType.NONE),
                in_dtype=int(DType.UINT8), w_dtype=int(DType.UINT8), out_dtype=int(DType.UINT8),
                flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.PER_CHANNEL_REQ | LayerFlags.STRIDED_IN | LayerFlags.TRANSPOSE_B | LayerFlags.FUSED_LUT),
                in_h=1, in_w=3, in_c=3, out_h=1, out_w=3, out_c=3,
                m_padded=4, n_padded=4, k_padded=4,
                in_arena_off=0, in2_arena_off=512, out_arena_off=2048, epilogue_pkg_off=0,
                clamp_min=5, clamp_max=250, in_zp=zpa_u, out_zp=out_zpu,
                reserved2=zpb_u, reserved3=1, reserved4=0,
                reserved5=SUBFLAG_IN2_UINT8 | SUBFLAG_STRIDED_IN2 | (1 << 2),
            ),
            epi_bmm1 + (b"\x00" * (align_up(len(epi_bmm1), 64) - len(epi_bmm1))) + lut_u8,
            arena_bytes=4096, input_offset=0, input_bytes=1024, output_offset=2048, output_bytes=3 * 3,
            input_dtype=DType.UINT8, output_dtype=DType.UINT8,
        )
        in_combo = np.zeros((1024,), dtype=np.uint8)
        in_combo[:a_u8.nbytes] = a_u8.reshape(-1)
        in_combo[512:512 + b_u8.nbytes] = b_u8.reshape(-1)
        emu_bmm1 = GoldenTileEmulator(bmm1_pkg, hw_config=cfg).run(in_combo).reshape(3, 3)
        rtl_bmm1 = np.frombuffer(bytes(mem_rtl[0x8400:0x8400 + 3 * 4]), dtype=np.uint8).reshape(3, 4)[:, :3]
        np.testing.assert_array_equal(emu_bmm1, rtl_bmm1)

        # 2) TRANSPOSE_2D (`MAT2D`), SOFTMAX (`c_valid=50`), LAYERNORM (`c_valid=3`), RMSNORM (`c_valid=3`)
        tr_pkg = _build_single_layer_pkg(
            cfg,
            LayerDesc(
                op_type=int(OpType.TRANSPOSE_2D), in_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                flags=int(LayerFlags.HW_ACCELERATED | LayerFlags.STRIDED_IN),
                in_h=1, in_w=3, in_c=3, out_h=1, out_w=3, out_c=3,
                m_padded=4, n_padded=4, k_padded=4,
                in_arena_off=0, out_arena_off=1024, in_zp=-7, reserved0=TRANSPOSE_SUBOP_MAT2D,
            ),
            b"", arena_bytes=4096, input_offset=0, input_bytes=tr_in.nbytes, output_offset=1024, output_bytes=3 * 3,
        )
        emu_tr = GoldenTileEmulator(tr_pkg, hw_config=cfg).run(tr_in).reshape(3, 3)
        rtl_tr = np.frombuffer(bytes(mem_rtl[0x8800:0x8800 + 3 * 4]), dtype=np.int8).reshape(3, 4)[:, :3]
        np.testing.assert_array_equal(emu_tr, rtl_tr)

        for op_t, seq_in, c_log, r_str, epi_b_raw, ozp, cmin, cmax, rtl_off, per_c in [
            (OpType.SOFTMAX,   seq7[:, :4], 3, 4, epi_sm,  -128, -128, 127, 0x9000, False),
            (OpType.LAYERNORM, seq3,        3, 4, epi_ln,     3, -120, 120, 0x9400, True),
            (OpType.RMSNORM,   seq3,        3, 4, epi_rms,   -2, -128, 127, 0x9800, True),
        ]:
            fl = LayerFlags.HW_ACCELERATED | LayerFlags.STRIDED_IN | LayerFlags.STRIDED_OUT
            if per_c:
                fl |= LayerFlags.PER_CHANNEL_REQ
            npkg = _build_single_layer_pkg(
                cfg,
                LayerDesc(
                    op_type=int(op_t), in_dtype=int(DType.INT8), out_dtype=int(DType.INT8),
                    flags=int(fl), in_h=1, in_w=1, in_c=c_log, out_h=1, out_w=1, out_c=c_log,
                    m_padded=1, n_padded=r_str, k_padded=r_str,
                    in_arena_off=0, out_arena_off=1024, epilogue_pkg_off=0,
                    clamp_min=cmin, clamp_max=cmax, in_zp=-4, out_zp=ozp,
                ),
                epi_b_raw, arena_bytes=4096, input_offset=0, input_bytes=seq_in.nbytes, output_offset=1024, output_bytes=r_str,
            )
            _, arn_emu = GoldenTileEmulator(npkg, hw_config=cfg).run(seq_in, return_arena=True)
            self.assertEqual(bytes(arn_emu[1024:1024 + r_str]), bytes(mem_rtl[rtl_off:rtl_off + r_str]))

    # ----------------------------------------------------------------------------------------------
    # 2. Vivado `xsim` Verilog Verification (`VIT` Chained Attention + `TRANSFORMER` & `CNN` Gates)
    # ----------------------------------------------------------------------------------------------
    def test_02_vivado_xsim_attention_pipeline_and_feature_gates(self):
        """Synthesize `TileEngine(VIT/TRANSFORMER/CNN)` to Verilog and verify chained MHSA+Norm in `xsim`."""
        runner = self._get_xsim_vit_runner()
        if not runner.available:
            self.skipTest("Vivado xsim binaries not installed.")

        rng = np.random.default_rng(778899)
        cfg_vit = runner.cfg
        self._set_sw_caps(cfg_vit)

        # Chained 50-token single-head attention + transpose + LayerNorm + RMSNorm in DRAM:
        #   Q[50, 16], K[50, 16], V[50, 16]
        #   -> BMM_DYN (Q @ K^T -> Scores[50, 64] strided, c_valid=50)
        #   -> ROW_SOFTMAX (c_valid=50, row_bytes=64 -> Attn[50, 64] strided)
        #   -> BMM_DYN (Attn @ V -> Ctx[50, 16], k_valid=50)
        #   -> TRANSPOSE_2D (Ctx[50, 16] -> CtxT[16, 64])
        #   -> LAYERNORM (Ctx[50, 16] -> LNOut[50, 16])
        #   -> RMSNORM (LNOut[50, 16] -> RMSOut[50, 16])
        mem = bytearray(b"\x5A" * 0x10000)
        q_mat = rng.integers(-100, 100, size=(50, 16), dtype=np.int8)
        k_mat = rng.integers(-100, 100, size=(50, 16), dtype=np.int8)
        v_mat = rng.integers(-100, 100, size=(50, 16), dtype=np.int8)

        q_off, k_off, v_off = 0x0400, 0x0800, 0x0C00
        sc_off, at_off, cx_off, tr_off, ln_off, rm_off = 0x2000, 0x3000, 0x4000, 0x4800, 0x5000, 0x5800
        epi_qk_off, epi_sm_off, epi_av_off, epi_ln_off, epi_rm_off = 0x1000, 0x1100, 0x1200, 0x1400, 0x1800

        mem[q_off:q_off + q_mat.nbytes] = q_mat.tobytes()
        mem[k_off:k_off + k_mat.nbytes] = k_mat.tobytes()
        mem[v_off:v_off + v_mat.nbytes] = v_mat.tobytes()

        m_qk, r_qk = quantize_multiplier(0.012)
        m_av, r_av = quantize_multiplier(0.008)
        sm_m, sm_r = quantize_multiplier(0.06 * 32.0)
        sm_inv = int(round(256.0 * 65536.0))
        eps_q16, g_q16, b_q16 = compute_norm_epilogue_params(
            0.04, 0.04, 1e-5, rng.uniform(0.6, 1.5, 16), rng.uniform(-0.2, 0.2, 16), num_channels=16
        )

        mem[epi_qk_off:epi_qk_off + 64] = ChannelEpilogue(0, int(m_qk), int(r_qk), 0).pack().ljust(64, b"\x00")
        mem[epi_sm_off:epi_sm_off + 64] = ChannelEpilogue(sm_inv, int(sm_m), int(sm_r), 0).pack().ljust(64, b"\x00")
        mem[epi_av_off:epi_av_off + 64] = ChannelEpilogue(128 * 0, int(m_av), int(r_av), 0).pack().ljust(64, b"\x00")
        ln_rec = pack_norm_epilogue_records(eps_q16, g_q16, b_q16, per_channel=True, align=64)
        rm_rec = pack_norm_epilogue_records(eps_q16, g_q16, None, per_channel=True, align=64)
        mem[epi_ln_off:epi_ln_off + len(ln_rec)] = ln_rec
        mem[epi_rm_off:epi_rm_off + len(rm_rec)] = rm_rec

        jobs: list[tuple[int, ...]] = []
        # 1. Q[50, 16] @ K[50, 16]^T -> Scores[50, 64] (`4x4` tiles of `16x16`, partial M=2 on mt=3, partial N=2 on nt=3)
        for nt in range(4):
            n_val = 2 if nt == 3 else 0
            for mt in range(4):
                m_val = 2 if mt == 3 else 0
                jobs.append((
                    pack_flags_word(per_channel=0, op_mode=HWOpMode.BMM_DYN, m_valid=m_val, modifier_flag=1),
                    q_off + mt * 16 * 16, 0, epi_qk_off, sc_off + mt * 16 * 64 + nt * 16,
                    16, 64, 16, pack_quant_word(0, -128, 127),
                    k_off + nt * 16 * 16, 16, 0, 0, 0, n_val,
                ))

        # 2. ROW_SOFTMAX (`c_valid=50, row_bytes=64, num_rows=50`, `out_zp=-128`)
        jobs.append((
            pack_flags_word(per_channel=0, op_mode=HWOpMode.ROW_SOFTMAX),
            sc_off, 0, epi_sm_off, at_off,
            64, 64, 64, pack_quant_word(-128, -128, 127),
            0, 0, (50 << 16) | 50, 0, 0, 0,
        ))

        # 3. Attn[50, 64] @ V[50, 16] -> Ctx[50, 16] (`k_len=64, k_valid=50`, `zp_a=-128, zp_b=0`)
        for mt in range(4):
            m_val = 2 if mt == 3 else 0
            jobs.append((
                pack_flags_word(per_channel=0, op_mode=HWOpMode.BMM_DYN, m_valid=m_val, modifier_flag=0),
                at_off + mt * 16 * 64, 0, epi_av_off, cx_off + mt * 16 * 16,
                64, 16, 64, pack_quant_word(0, -128, 127),
                v_off, 16, 50, 0, (-128) & 0xFF, 0,
            ))

        # 4. TRANSPOSE_2D (`Ctx[50, 16] -> CtxT[16, 64]`)
        for mt in range(4):
            m_val = 2 if mt == 3 else 0
            jobs.append((
                pack_flags_word(per_channel=0, op_mode=HWOpMode.TRANSPOSE_2D, m_valid=m_val),
                cx_off + mt * 16 * 16, 0, 0, tr_off + mt * 16,
                16, 64, 16, 0, 0, 0, 0, 0, 0, 0,
            ))

        # 5. LAYERNORM (`Ctx[50, 16] -> LNOut[50, 16]`)
        jobs.append((
            pack_flags_word(per_channel=1, op_mode=HWOpMode.LAYERNORM),
            cx_off, 0, epi_ln_off, ln_off,
            16, 16, 16, pack_quant_word(0, -128, 127),
            0, 0, (16 << 16) | 50, 0, 0, 0,
        ))

        # 6. RMSNORM (`LNOut[50, 16] -> RMSOut[50, 16]`)
        jobs.append((
            pack_flags_word(per_channel=1, op_mode=HWOpMode.RMSNORM),
            ln_off, 0, epi_rm_off, rm_off,
            16, 16, 16, pack_quant_word(0, -128, 127),
            0, 0, (16 << 16) | 50, 0, 0, 0,
        ))

        # Run on Vivado `xsim` (including `CNN` & `TRANSFORMER` gate checks!) AND on C SW HAL!
        xsim_out = runner.run_jobs(mem, jobs, seed=0xABCD2026, run_gates=True)

        sw_buf = AlignedBuffer(len(mem), bytes(mem))
        b = sw_buf.addr
        for jb in jobs:
            fl, ib, wb, eb, ob, ins, outs, kl, qt, i2b, i2s, sp, wn, pd, tc = jb
            op_m = (fl >> 3) & 0x1F
            need_epi = op_m in (int(HWOpMode.BMM_DYN), int(HWOpMode.LAYERNORM), int(HWOpMode.RMSNORM), int(HWOpMode.ROW_SOFTMAX))
            need_in2 = (op_m == int(HWOpMode.BMM_DYN))
            td = CTileDesc(
                in_base=b + ib, weight_base=None, epi_base=(b + eb) if need_epi else None,
                out_base=b + ob, in2_base=(b + i2b) if need_in2 else None, lut_base=None,
                in_row_stride=ins, out_row_stride=outs, in2_stride=i2s, k_len=kl,
                spatial_cfg=sp, window_cfg=wn, pad_zp_cfg=pd,
                op_mode=op_m, accum_init=1, accum_out=1, per_channel=(fl >> 2) & 1,
                in_dtype=(fl >> 8) & 0xF, w_dtype=(fl >> 12) & 0xF, out_dtype=(fl >> 24) & 0xF,
                modifier_flag=(fl >> 30) & 1,
                out_zp=ctypes.c_int8(qt & 0xFF).value,
                clamp_min=ctypes.c_int8((qt >> 8) & 0xFF).value,
                clamp_max=ctypes.c_int8((qt >> 16) & 0xFF).value,
                m_valid=(fl >> 16) & 0xFF, tile_coord=tc,
            )
            self.assertEqual(self.lib.litexnn_hal_run_tile(0, ctypes.byref(td), None, None), LITEXNN_OK)

        self.assertEqual(bytes(xsim_out[:len(mem)]), sw_buf.read_bytes(len(mem), 0), "Vivado xsim != C SW HAL!")

        # Also check mathematical outputs directly:
        cx_got = np.frombuffer(xsim_out, dtype=np.int8, count=50 * 16, offset=cx_off).reshape(50, 16)
        tr_got = np.frombuffer(xsim_out, dtype=np.int8, count=16 * 64, offset=tr_off).reshape(16, 64)
        np.testing.assert_array_equal(tr_got[:, :50], cx_got.T)

    # ----------------------------------------------------------------------------------------------
    # 3. E2E ONNX Pure Sequence Transformer Encoder (`SEQ_TF` vs `CORE_BASE` + `CNN` Cap Gate + xsim)
    # ----------------------------------------------------------------------------------------------
    def test_03_e2e_onnx_sequence_transformer_seq_tf_vs_core_base(self):
        """Verify `[1, 24, 32]` Transformer Encoder: IR == Emulator == C(SEQ_TF) == C(CORE_BASE) == Full-Net xsim."""
        rng = np.random.default_rng(3030)
        seq_len, embed_dim, num_heads, mlp_dim = 24, 32, 2, 64

        nodes = []
        inits = [
            numpy_helper.from_array((0.9 + 0.2 * rng.random((embed_dim,))).astype(np.float32), "ln1_g"),
            numpy_helper.from_array((rng.standard_normal((embed_dim,)) * 0.03).astype(np.float32), "ln1_b"),
        ]
        nodes.append(
            helper.make_node("LayerNormalization", ["x", "ln1_g", "ln1_b"], ["ln1_out"], axis=-1, epsilon=1e-5, name="ln1")
        )
        attn_out = _append_mhsa_block(nodes, inits, rng, "mhsa", "ln1_out", seq_len, embed_dim, num_heads)
        nodes.append(helper.make_node("Add", ["x", attn_out], ["res1"], name="res1"))

        rms_out = _append_decomposed_rmsnorm(nodes, inits, rng, "rms1", "res1", embed_dim)
        inits.extend([
            numpy_helper.from_array((rng.standard_normal((embed_dim, mlp_dim)) * 0.16).astype(np.float32), "mlp_w1"),
            numpy_helper.from_array((rng.standard_normal((mlp_dim,)) * 0.03).astype(np.float32), "mlp_b1"),
            numpy_helper.from_array((rng.standard_normal((mlp_dim, embed_dim)) * 0.16).astype(np.float32), "mlp_w2"),
            numpy_helper.from_array((rng.standard_normal((embed_dim,)) * 0.03).astype(np.float32), "mlp_b2"),
        ])
        nodes.extend([
            helper.make_node("MatMul", [rms_out, "mlp_w1"], ["fc1_mm"], name="fc1_mm"),
            helper.make_node("Add", ["fc1_mm", "mlp_b1"], ["fc1"], name="fc1_add"),
            helper.make_node("Gelu", ["fc1"], ["fc1_gelu"], name="mlp_gelu"),
            helper.make_node("MatMul", ["fc1_gelu", "mlp_w2"], ["fc2_mm"], name="fc2_mm"),
            helper.make_node("Add", ["fc2_mm", "mlp_b2"], ["fc2"], name="fc2_add"),
            helper.make_node("Add", ["res1", "fc2"], ["y"], name="res2"),
        ])

        fp32_path = self.work_dir / "seq_tf_e2e_fp32.onnx"
        qdq_path  = self.work_dir / "seq_tf_e2e_qdq.onnx"
        model = helper.make_model(
            helper.make_graph(
                nodes, "seq_tf_encoder_e2e",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, seq_len, embed_dim])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, seq_len, embed_dim])],
                initializer=inits,
            ),
            opset_imports=[helper.make_opsetid("", 20)],
            ir_version=9,
        )
        onnx.save(model, str(fp32_path))
        onnx.checker.check_model(str(fp32_path))

        calib = [rng.uniform(-1.2, 1.2, size=(1, seq_len, embed_dim)).astype(np.float32) for _ in range(10)]
        _quantize_qdq_onnx(fp32_path, qdq_path, "x", calib, QuantType.QInt8, QuantType.QInt8, per_channel=True, act_sym=True)

        cfg_seq  = HardwareConfig(features="SEQ_TF")
        cfg_base = HardwareConfig(features="CORE_BASE")
        cfg_cnn  = HardwareConfig(features="CNN")

        comp_seq  = compile_onnx_to_package(str(qdq_path), hw_config=cfg_seq)
        comp_base = compile_onnx_to_package(str(qdq_path), hw_config=cfg_base)

        self.assertEqual(comp_seq.header.required_features,  HWFeature.SEQ_TF)
        self.assertEqual(comp_base.header.required_features, HWFeature.CORE_BASE)
        self.assertEqual(comp_seq.header.input_bytes,  seq_len * embed_dim)
        self.assertEqual(comp_seq.header.output_bytes, seq_len * embed_dim)

        # Every non-alias compute op in `SEQ_TF` must be `HW_ACCELERATED`, while `CORE_BASE` accelerates ONLY `GEMM`!
        for d in comp_seq.lowered.layer_descs:
            if d.op_type != int(OpType.FLATTEN_RESHAPE):
                self.assertTrue(bool(d.flags & int(LayerFlags.HW_ACCELERATED)), f"Expected HW op={OpType(d.op_type).name}")
        for d in comp_base.lowered.layer_descs:
            if d.op_type == int(OpType.GEMM):
                self.assertTrue(bool(d.flags & int(LayerFlags.HW_ACCELERATED)))
            else:
                self.assertFalse(bool(d.flags & int(LayerFlags.HW_ACCELERATED)), f"Expected CPU fallback op={OpType(d.op_type).name}")

        # Verify `CNN` runtime rejects `SEQ_TF` package with `LITEXNN_ERR_HW_CAPS_MISMATCH`:
        seq_buf  = AlignedBuffer(len(comp_seq.pkg_bytes),  comp_seq.pkg_bytes)
        base_buf = AlignedBuffer(len(comp_base.pkg_bytes), comp_base.pkg_bytes)
        arn_buf  = AlignedBuffer(max(comp_seq.header.arena_bytes, comp_base.header.arena_bytes))

        self._set_sw_caps(cfg_cnn)
        ctx_err = CContext()
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx_err), seq_buf.addr, len(comp_seq.pkg_bytes), arn_buf.addr, arn_buf.size),
            LITEXNN_ERR_HW_CAPS_MISMATCH,
        )
        with self.assertRaises(ValueError):
            GoldenTileEmulator(comp_seq.pkg_bytes, hw_config=cfg_cnn)

        emu_seq  = GoldenTileEmulator(comp_seq.pkg_bytes,  hw_config=cfg_seq)
        emu_base = GoldenTileEmulator(comp_base.pkg_bytes, hw_config=cfg_base)

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(str(qdq_path), sess_options=so, providers=["CPUExecutionProvider"])

        xsim_runner = self._get_xsim_seq_runner()
        dists = generate_5_input_distributions(
            (1, seq_len, embed_dim), comp_seq.graph_ir.input_scale, comp_seq.graph_ir.input_zp,
            comp_seq.graph_ir.input_dtype, seed=404,
        )
        out_nbytes = comp_seq.header.output_bytes

        for d_idx, (d_name, x_fp) in enumerate(dists):
            fp_ir, ir_env = evaluate_graph_ir(comp_seq.graph_ir, x_fp, return_intermediates=True)
            ir_q = ir_env[comp_seq.graph_ir.output_name].reshape(-1)
            q_in = quantize_input_sequence(
                x_fp, comp_seq.graph_ir.input_scale, comp_seq.graph_ir.input_zp, comp_seq.graph_ir.input_dtype
            )

            u3_seq  = emu_seq.run(q_in).reshape(-1)
            u3_base = emu_base.run(q_in).reshape(-1)

            in_c     = ctypes.create_string_buffer(q_in.tobytes(), q_in.nbytes)
            out_seq  = (ctypes.c_int8 * out_nbytes)()
            out_base = (ctypes.c_int8 * out_nbytes)()

            self._set_sw_caps(cfg_seq)
            ctx_seq = CContext()
            self.assertEqual(
                self.lib.litexnn_init(ctypes.byref(ctx_seq), seq_buf.addr, len(comp_seq.pkg_bytes), arn_buf.addr, arn_buf.size),
                LITEXNN_OK,
            )
            self.assertEqual(self.lib.litexnn_run(ctypes.byref(ctx_seq), in_c, out_seq), LITEXNN_OK)

            self._set_sw_caps(cfg_base)
            ctx_base = CContext()
            self.assertEqual(
                self.lib.litexnn_init(ctypes.byref(ctx_base), base_buf.addr, len(comp_base.pkg_bytes), arn_buf.addr, arn_buf.size),
                LITEXNN_OK,
            )
            self.assertEqual(self.lib.litexnn_run(ctypes.byref(ctx_base), in_c, out_base), LITEXNN_OK)

            c_seq_q  = np.frombuffer(out_seq,  dtype=np.int8).copy()
            c_base_q = np.frombuffer(out_base, dtype=np.int8).copy()

            np.testing.assert_array_equal(u3_seq,   ir_q, f"Emulator(SEQ_TF) != IR [{d_name}]")
            np.testing.assert_array_equal(u3_base,  ir_q, f"Emulator(CORE_BASE) != IR [{d_name}]")
            np.testing.assert_array_equal(c_seq_q,  ir_q, f"C(SEQ_TF) != IR [{d_name}]")
            np.testing.assert_array_equal(c_base_q, ir_q, f"C(CORE_BASE) != IR [{d_name}]")

            if d_name != "zeros":
                ort_fp = sess.run(None, {"x": x_fp})[0]
                self.assertGreater(_cosine_similarity(fp_ir, ort_fp), 0.990, f"ORT cosine [{d_name}]")

            if xsim_runner.available and d_idx == 2:
                xsim_q, n_tiles = _run_full_pkg_on_vivado_xsim(
                    self.xsim_lib, xsim_runner, comp_seq.pkg_bytes, q_in, out_nbytes, np.int8,
                    seed=0x3300 + d_idx, caps_cfg=cfg_seq,
                )
                self.assertGreater(n_tiles, 20)
                np.testing.assert_array_equal(xsim_q, ir_q, f"Full-Net Vivado xsim != IR [{d_name}]")

    # ----------------------------------------------------------------------------------------------
    # 4. E2E ONNX Hybrid Vision Transformer (`ViT` Block with `S=50` CLS Token under `VIT` vs `CNN`)
    # ----------------------------------------------------------------------------------------------
    def test_04_e2e_onnx_hybrid_vit_cls_s50_vit_vs_cnn_and_xsim(self):
        """Verify `[1, 3, 14, 14]` ViT (`S=50` CLS): IR == Emulator == C(VIT) == C(CNN) == Full-Net xsim."""
        rng = np.random.default_rng(5050)
        in_c, img_h, img_w = 3, 14, 14
        patch, embed_dim, num_heads, mlp_dim, num_classes = 2, 32, 2, 64, 10
        num_patches = (img_h // patch) * (img_w // patch)  # 49
        seq_len = num_patches + 1                          # 50 (non-16-aligned!)

        for head_kind in ("gather", "slice"):
            with self.subTest(cls_head=head_kind):
                nodes = []
                inits = [
                    numpy_helper.from_array((rng.standard_normal((embed_dim, in_c, patch, patch)) * 0.2).astype(np.float32), "patch_w"),
                    numpy_helper.from_array((rng.standard_normal((embed_dim,)) * 0.03).astype(np.float32), "patch_b"),
                    numpy_helper.from_array((rng.standard_normal((1, 1, embed_dim)) * 0.1).astype(np.float32), "cls_tok"),
                    numpy_helper.from_array((rng.standard_normal((1, seq_len, embed_dim)) * 0.05).astype(np.float32), "pos_emb"),
                ]
                nodes.extend([
                    helper.make_node("Conv", ["img", "patch_w", "patch_b"], ["patch_4d"], kernel_shape=[2, 2], strides=[2, 2], name="patch_conv"),
                    helper.make_node("Flatten", ["patch_4d"], ["patch_2d"], axis=2, name="patch_flat"),
                    helper.make_node("Transpose", ["patch_2d"], ["tok_2d"], perm=[1, 0], name="patch_tr"),
                ])
                inits.append(numpy_helper.from_array(np.array([0], dtype=np.int64), "us_ax0"))
                nodes.extend([
                    helper.make_node("Unsqueeze", ["tok_2d", "us_ax0"], ["tok_49"], name="patch_us0"),
                    helper.make_node("Concat", ["cls_tok", "tok_49"], ["tok_50"], axis=1, name="cls_concat"),
                    helper.make_node("Add", ["tok_50", "pos_emb"], ["tok_pos"], name="pos_add"),
                ])

                ln1_out = _append_decomposed_layernorm(nodes, inits, rng, "v_ln1", "tok_pos", embed_dim)
                attn_out = _append_mhsa_block(nodes, inits, rng, "v_mhsa", ln1_out, seq_len, embed_dim, num_heads)
                nodes.append(helper.make_node("Add", ["tok_pos", attn_out], ["v_res1"], name="v_res1"))

                ln2_out = _append_decomposed_layernorm(nodes, inits, rng, "v_ln2", "v_res1", embed_dim)
                inits.extend([
                    numpy_helper.from_array((rng.standard_normal((embed_dim, mlp_dim)) * 0.15).astype(np.float32), "v_w1"),
                    numpy_helper.from_array((rng.standard_normal((mlp_dim,)) * 0.02).astype(np.float32), "v_b1"),
                    numpy_helper.from_array((rng.standard_normal((mlp_dim, embed_dim)) * 0.15).astype(np.float32), "v_w2"),
                    numpy_helper.from_array((rng.standard_normal((embed_dim,)) * 0.02).astype(np.float32), "v_b2"),
                ])
                nodes.extend([
                    helper.make_node("MatMul", [ln2_out, "v_w1"], ["v_fc1_mm"], name="v_fc1_mm"),
                    helper.make_node("Add", ["v_fc1_mm", "v_b1"], ["v_fc1"], name="v_fc1_add"),
                ])
                v_gelu = _append_decomposed_erf_gelu(nodes, inits, "v_gelu", "v_fc1")
                nodes.extend([
                    helper.make_node("MatMul", [v_gelu, "v_w2"], ["v_fc2_mm"], name="v_fc2_mm"),
                    helper.make_node("Add", ["v_fc2_mm", "v_b2"], ["v_fc2"], name="v_fc2_add"),
                    helper.make_node("Add", ["v_res1", "v_fc2"], ["v_enc"], name="v_res2"),
                ])

                if head_kind == "gather":
                    inits.append(numpy_helper.from_array(np.array(0, dtype=np.int64), "cls_idx0"))
                    nodes.append(helper.make_node("Gather", ["v_enc", "cls_idx0"], ["cls_vec"], axis=1, name="cls_gather"))
                else:
                    inits.extend([
                        numpy_helper.from_array(np.array([0], dtype=np.int64), "sl_st"),
                        numpy_helper.from_array(np.array([1], dtype=np.int64), "sl_en"),
                        numpy_helper.from_array(np.array([1], dtype=np.int64), "sl_ax"),
                        numpy_helper.from_array(np.array([1, embed_dim], dtype=np.int64), "sh_cls"),
                    ])
                    nodes.extend([
                        helper.make_node("Slice", ["v_enc", "sl_st", "sl_en", "sl_ax"], ["cls_3d"], name="cls_slice"),
                        helper.make_node("Reshape", ["cls_3d", "sh_cls"], ["cls_vec"], name="cls_rsh"),
                    ])

                inits.extend([
                    numpy_helper.from_array((rng.standard_normal((num_classes, embed_dim)) * 0.2).astype(np.float32), "head_w"),
                    numpy_helper.from_array((rng.standard_normal((num_classes,)) * 0.02).astype(np.float32), "head_b"),
                ])
                nodes.append(helper.make_node("Gemm", ["cls_vec", "head_w", "head_b"], ["logits"], transB=1, name="cls_head"))

                fp32_path = self.work_dir / f"vit_{head_kind}_fp32.onnx"
                qdq_path  = self.work_dir / f"vit_{head_kind}_qdq.onnx"
                model = helper.make_model(
                    helper.make_graph(
                        nodes, f"vit_s50_{head_kind}",
                        [helper.make_tensor_value_info("img", TensorProto.FLOAT, [1, in_c, img_h, img_w])],
                        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, num_classes])],
                        initializer=inits,
                    ),
                    opset_imports=[helper.make_opsetid("", 18)],
                    ir_version=9,
                )
                onnx.save(model, str(fp32_path))
                onnx.checker.check_model(str(fp32_path))

                calib = [rng.uniform(-1.0, 1.0, size=(1, in_c, img_h, img_w)).astype(np.float32) for _ in range(10)]
                _quantize_qdq_onnx(fp32_path, qdq_path, "img", calib, QuantType.QInt8, QuantType.QInt8, per_channel=True, act_sym=False)

                cfg_vit = HardwareConfig(features="VIT")
                cfg_cnn = HardwareConfig(features="CNN")

                comp_vit = compile_onnx_to_package(str(qdq_path), hw_config=cfg_vit)
                comp_cnn = compile_onnx_to_package(str(qdq_path), hw_config=cfg_cnn)

                self.assertEqual(comp_vit.header.required_features, HWFeature.VIT)
                self.assertEqual(comp_cnn.header.required_features, HWFeature.CNN)

                # Verify `[1, 2, 50, 50]` Softmax & BMMs & decomposed LayerNorms are 100% HW-accelerated via STRIDED_IN/OUT!
                sm_descs = [d for d in comp_vit.lowered.layer_descs if d.op_type == int(OpType.SOFTMAX)]
                ln_descs = [d for d in comp_vit.lowered.layer_descs if d.op_type == int(OpType.LAYERNORM)]
                bmm_descs = [d for d in comp_vit.lowered.layer_descs if d.op_type == int(OpType.BATCHED_MATMUL)]
                conv_descs = [d for d in comp_vit.lowered.layer_descs if d.op_type == int(OpType.CONV2D)]
                self.assertEqual(len(sm_descs), 1)
                self.assertEqual(len(ln_descs), 2)
                self.assertEqual(len(bmm_descs), 2)
                self.assertEqual(len(conv_descs), 1)
                self.assertEqual(sm_descs[0].in_c, 50)
                self.assertTrue(bool(sm_descs[0].flags & int(LayerFlags.HW_ACCELERATED)))
                self.assertTrue(bool(sm_descs[0].flags & int(LayerFlags.STRIDED_IN)))
                self.assertTrue(bool(sm_descs[0].flags & int(LayerFlags.STRIDED_OUT)))
                self.assertTrue(all(bool(d.flags & int(LayerFlags.HW_ACCELERATED)) for d in ln_descs))
                self.assertTrue(all(bool(d.flags & int(LayerFlags.HW_ACCELERATED)) for d in bmm_descs))
                self.assertTrue(bool(conv_descs[0].flags & int(LayerFlags.SPATIAL_IM2COL)))

                # Under `CNN` fallback, `SOFTMAX`, `LAYERNORM`, `BATCHED_MATMUL` cleanly fall back to CPU (`HW_ACCELERATED == 0`)!
                for d in comp_cnn.lowered.layer_descs:
                    if d.op_type in (int(OpType.SOFTMAX), int(OpType.LAYERNORM), int(OpType.BATCHED_MATMUL)):
                        self.assertFalse(bool(d.flags & int(LayerFlags.HW_ACCELERATED)))

                vit_buf = AlignedBuffer(len(comp_vit.pkg_bytes), comp_vit.pkg_bytes)
                cnn_buf = AlignedBuffer(len(comp_cnn.pkg_bytes), comp_cnn.pkg_bytes)
                arn_buf = AlignedBuffer(max(comp_vit.header.arena_bytes, comp_cnn.header.arena_bytes))

                # Loading `VIT` pkg onto `CNN` runtime must fail with `LITEXNN_ERR_HW_CAPS_MISMATCH`:
                self._set_sw_caps(cfg_cnn)
                ctx_bad = CContext()
                self.assertEqual(
                    self.lib.litexnn_init(ctypes.byref(ctx_bad), vit_buf.addr, len(comp_vit.pkg_bytes), arn_buf.addr, arn_buf.size),
                    LITEXNN_ERR_HW_CAPS_MISMATCH,
                )

                emu_vit = GoldenTileEmulator(comp_vit.pkg_bytes, hw_config=cfg_vit)
                emu_cnn = GoldenTileEmulator(comp_cnn.pkg_bytes, hw_config=cfg_cnn)

                so = ort.SessionOptions()
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                sess = ort.InferenceSession(str(qdq_path), sess_options=so, providers=["CPUExecutionProvider"])

                xsim_runner = self._get_xsim_vit_runner()
                dists = generate_5_input_distributions(
                    (1, in_c, img_h, img_w), comp_vit.graph_ir.input_scale, comp_vit.graph_ir.input_zp,
                    comp_vit.graph_ir.input_dtype, seed=606 if head_kind == "gather" else 707,
                )
                if head_kind == "slice":
                    dists = dists[:2]

                for d_idx, (d_name, x_fp) in enumerate(dists):
                    fp_ir, ir_env = evaluate_graph_ir(comp_vit.graph_ir, x_fp, return_intermediates=True)
                    ir_q = ir_env[comp_vit.graph_ir.output_name].reshape(-1)
                    q_in = quantize_input_nchw_to_nhwc(
                        x_fp, comp_vit.graph_ir.input_scale, comp_vit.graph_ir.input_zp, comp_vit.graph_ir.input_dtype
                    )

                    u3_vit = emu_vit.run(q_in).reshape(-1)
                    u3_cnn = emu_cnn.run(q_in).reshape(-1)

                    in_c_buf = ctypes.create_string_buffer(q_in.tobytes(), q_in.nbytes)
                    out_vit  = (ctypes.c_int8 * num_classes)()
                    out_cnn  = (ctypes.c_int8 * num_classes)()

                    self._set_sw_caps(cfg_vit)
                    ctx_vit = CContext()
                    self.assertEqual(
                        self.lib.litexnn_init(ctypes.byref(ctx_vit), vit_buf.addr, len(comp_vit.pkg_bytes), arn_buf.addr, arn_buf.size),
                        LITEXNN_OK,
                    )
                    self.assertEqual(self.lib.litexnn_run(ctypes.byref(ctx_vit), in_c_buf, out_vit), LITEXNN_OK)

                    self._set_sw_caps(cfg_cnn)
                    ctx_cnn = CContext()
                    self.assertEqual(
                        self.lib.litexnn_init(ctypes.byref(ctx_cnn), cnn_buf.addr, len(comp_cnn.pkg_bytes), arn_buf.addr, arn_buf.size),
                        LITEXNN_OK,
                    )
                    self.assertEqual(self.lib.litexnn_run(ctypes.byref(ctx_cnn), in_c_buf, out_cnn), LITEXNN_OK)

                    c_vit_q = np.frombuffer(out_vit, dtype=np.int8).copy()
                    c_cnn_q = np.frombuffer(out_cnn, dtype=np.int8).copy()

                    np.testing.assert_array_equal(u3_vit,  ir_q, f"ViT({head_kind}) Emulator(VIT) != IR [{d_name}]")
                    np.testing.assert_array_equal(u3_cnn,  ir_q, f"ViT({head_kind}) Emulator(CNN) != IR [{d_name}]")
                    np.testing.assert_array_equal(c_vit_q, ir_q, f"ViT({head_kind}) C(VIT) != IR [{d_name}]")
                    np.testing.assert_array_equal(c_cnn_q, ir_q, f"ViT({head_kind}) C(CNN) != IR [{d_name}]")

                    if d_name != "zeros":
                        ort_fp = sess.run(None, {"img": x_fp})[0]
                        self.assertGreater(_cosine_similarity(fp_ir, ort_fp), 0.985, f"ViT({head_kind}) ORT cos [{d_name}]")

                    if xsim_runner.available and head_kind == "gather" and d_idx == 2:
                        xsim_q, n_tiles = _run_full_pkg_on_vivado_xsim(
                            self.xsim_lib, xsim_runner, comp_vit.pkg_bytes, q_in, num_classes, np.int8, seed=0x7700 + d_idx
                        )
                        self.assertGreater(n_tiles, 40)
                        np.testing.assert_array_equal(xsim_q, ir_q, f"ViT({head_kind}) Full-Net Vivado xsim != IR [{d_name}]")

    # ----------------------------------------------------------------------------------------------
    # 5. Compiled ONNX `UINT8` + Odd `M/N/K` `BMM` (`BROADCAST_IN2` + K-Chunking) + `MAT2D`/`SWAP_MID` + `RMSNorm`
    # ----------------------------------------------------------------------------------------------
    def test_05_compiled_uint8_odd_bmm_transpose_norm_softmax_kchunk(self):
        """Verify compiled ONNX `UINT8` odd-shape `BMM` (`transB=0/1`, `BROADCAST_IN2`, `FUSED_LUT`, `k_chunk=16`),
        `MAT2D` & `SWAP_MID` `TRANSPOSE_2D`, `LayerNormalization`, `RMSNormalization`, and `S=50` `Softmax`."""
        from test.test_phase1_verify import _OnnxQDQBuilder

        rng = np.random.default_rng(20261205)
        b = _OnnxQDQBuilder("ops_u8_odd_s50")
        in_vi  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 50, 3, 23])
        out_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 29, 50])

        x_dq = b.qdq("x", "in", 0.03, 124, dtype=np.uint8)
        # `SWAP_MID` (`[1, 50, 3, 23] -> [1, 3, 50, 23]`)
        b.nodes.append(helper.make_node("Transpose", [x_dq], ["x_sw"], perm=[0, 2, 1, 3]))

        g_ln = b.const("g_ln", rng.uniform(0.7, 1.4, size=(23,)).astype(np.float32))
        b_ln = b.const("b_ln", rng.uniform(-0.2, 0.2, size=(23,)).astype(np.float32))
        b.nodes.append(helper.make_node("LayerNormalization", ["x_sw", g_ln, b_ln], ["ln_raw"], axis=-1, epsilon=1e-5))
        ln_dq = b.qdq("ln_raw", "ln", 0.032, 128, dtype=np.uint8)

        g_rm = b.const("g_rm", rng.uniform(0.8, 1.3, size=(23,)).astype(np.float32))
        b.nodes.append(helper.make_node("RMSNormalization", ["x_sw", g_rm], ["rm_raw"], axis=-1, epsilon=1e-5))
        rm_dq = b.qdq("rm_raw", "rm", 0.032, 120, dtype=np.uint8)

        b.nodes.append(helper.make_node("Transpose", [rm_dq], ["rm_t"], perm=[0, 1, 3, 2]))
        b.nodes.append(helper.make_node("MatMul", [ln_dq, "rm_t"], ["sc_raw"]))
        sc_dq = b.qdq("sc_raw", "sc", 0.06, 128, dtype=np.uint8)

        b.nodes.append(helper.make_node("Softmax", [sc_dq], ["sm_raw"], axis=-1))
        sm_dq = b.qdq("sm_raw", "sm", 1.0 / 256.0, 0, dtype=np.uint8)

        b.nodes.append(helper.make_node("Slice", [ln_dq, b.const("s0", [0]), b.const("e1", [1]), b.const("ax1", [1])], ["h0_sl"]))
        w29_s = np.full((29,), 0.015, dtype=np.float32)
        w29_q = b.const("w29_q", rng.integers(60, 196, size=(23, 29), dtype=np.uint8))
        b.nodes.append(helper.make_node("DequantizeLinear", [w29_q, b.const("w29_s", w29_s), b.const("w29_z", np.full((29,), 126, dtype=np.uint8))], ["w29_dq"], axis=1))
        b.nodes.append(helper.make_node("MatMul", ["h0_sl", "w29_dq"], ["rhs29_raw"]))
        rhs29_dq = b.qdq("rhs29_raw", "rhs29", 0.035, 130, dtype=np.uint8)

        b.nodes.append(helper.make_node("MatMul", [sm_dq, rhs29_dq], ["bmm0_raw"]))
        bmm0_dq = b.qdq("bmm0_raw", "bmm0", 0.04, 128, dtype=np.uint8)
        b.nodes.append(helper.make_node("Tanh", [bmm0_dq], ["bmm0_th_raw"]))
        bmm0_th_dq = b.qdq("bmm0_th_raw", "bmm0_th", 1.0 / 128.0, 128, dtype=np.uint8)

        # Standalone `MAT2D` (`[1, 3, 50, 29] -> [1, 3, 29, 50]`)
        b.nodes.append(helper.make_node("Transpose", [bmm0_th_dq], ["y_raw"], perm=[0, 1, 3, 2]))
        y_dq = b.qdq("y_raw", "y_q", 1.0 / 128.0, 128, dtype=np.uint8)
        b.nodes.append(helper.make_node("Identity", [y_dq], ["y"]))

        u8_onnx = self.work_dir / "ops_u8_odd_s50.onnx"
        model_u8 = helper.make_model(
            helper.make_graph(b.nodes, b.graph_name, [in_vi], [out_vi], b.inits),
            opset_imports=[helper.make_opsetid("", 23)],
            ir_version=10,
        )
        onnx.save(model_u8, str(u8_onnx))
        onnx.checker.check_model(str(u8_onnx))

        cfg_seq = HardwareConfig(features="SEQ_TF")
        cfg_cnn = HardwareConfig(features="CNN")
        comp_seq = compile_onnx_to_package(str(u8_onnx), hw_config=cfg_seq)
        comp_cnn = compile_onnx_to_package(str(u8_onnx), hw_config=cfg_cnn)
        self.assertEqual(comp_seq.header.required_features, HWFeature.SEQ_TF)
        self.assertEqual(comp_cnn.header.required_features, HWFeature.POINTWISE)

        x_fp = rng.uniform(-2.5, 2.5, size=(1, 50, 3, 23)).astype(np.float32)
        _, ir_env = evaluate_graph_ir(comp_seq.graph_ir, x_fp, return_intermediates=True)
        ir_q = ir_env[comp_seq.graph_ir.output_name].reshape(-1)
        q_in = quantize_input_sequence(x_fp, comp_seq.graph_ir.input_scale, comp_seq.graph_ir.input_zp, comp_seq.graph_ir.input_dtype)

        emu_seq_q = GoldenTileEmulator(comp_seq.pkg_bytes, hw_config=cfg_seq).run(q_in).reshape(-1)
        emu_cnn_q = GoldenTileEmulator(comp_cnn.pkg_bytes, hw_config=cfg_cnn).run(q_in).reshape(-1)

        self.lib.litexnn_set_max_k_chunk.argtypes = [ctypes.POINTER(CContext), ctypes.c_uint32]
        self.lib.litexnn_set_max_k_chunk.restype = None

        seq_buf = AlignedBuffer(len(comp_seq.pkg_bytes), comp_seq.pkg_bytes)
        cnn_buf = AlignedBuffer(len(comp_cnn.pkg_bytes), comp_cnn.pkg_bytes)
        arn_buf = AlignedBuffer(max(comp_seq.header.arena_bytes, comp_cnn.header.arena_bytes))
        in_c = ctypes.create_string_buffer(q_in.tobytes(), q_in.nbytes)
        out_seq = (ctypes.c_uint8 * comp_seq.header.output_bytes)()
        out_cnn = (ctypes.c_uint8 * comp_cnn.header.output_bytes)()

        self._set_sw_caps(cfg_seq)
        ctx_seq = CContext()
        self.assertEqual(self.lib.litexnn_init(ctypes.byref(ctx_seq), seq_buf.addr, len(comp_seq.pkg_bytes), arn_buf.addr, arn_buf.size), LITEXNN_OK)
        self.lib.litexnn_set_max_k_chunk(ctypes.byref(ctx_seq), 16)
        self.assertEqual(self.lib.litexnn_run(ctypes.byref(ctx_seq), in_c, out_seq), LITEXNN_OK)

        self._set_sw_caps(cfg_cnn)
        ctx_cnn = CContext()
        self.assertEqual(self.lib.litexnn_init(ctypes.byref(ctx_cnn), cnn_buf.addr, len(comp_cnn.pkg_bytes), arn_buf.addr, arn_buf.size), LITEXNN_OK)
        self.assertEqual(self.lib.litexnn_run(ctypes.byref(ctx_cnn), in_c, out_cnn), LITEXNN_OK)

        np.testing.assert_array_equal(emu_seq_q, ir_q)
        np.testing.assert_array_equal(emu_cnn_q, ir_q)
        np.testing.assert_array_equal(np.frombuffer(out_seq, dtype=np.uint8), ir_q)
        np.testing.assert_array_equal(np.frombuffer(out_cnn, dtype=np.uint8), ir_q)

        xsim_runner = self._get_xsim_seq_runner()
        if xsim_runner.available:
            xsim_q, _ = _run_full_pkg_on_vivado_xsim(
                self.xsim_lib, xsim_runner, comp_seq.pkg_bytes, q_in, comp_seq.header.output_bytes, np.uint8,
                seed=0x9988, caps_cfg=cfg_seq,
            )
            np.testing.assert_array_equal(xsim_q, ir_q)


if __name__ == "__main__":
    unittest.main()
