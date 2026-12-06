#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Step 6: Phase 3 Deep Verification Suite (`FEAT_TRANSFORMER` Multi-Scale xsim Sweep, Backpressure Torture & 4 Transformer/ViT Architectures)."""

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
    SPATIAL_AUX_POOL_BYPASS,
    SUBFLAG_IN2_UINT8,
    SUBFLAG_PRE_LUT_UINT8,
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
    pack_depthwise_weights_to_tiles,
    pack_spatial_im2col_weights_to_tiles,
    pack_weights_nhwc_to_tiles,
    quantize_input_nchw_to_nhwc,
    quantize_input_sequence,
)
from litexnn.core import TileEngine
from litexnn.software import get_host_sources, get_include_dir, get_src_dir
from test.test_dma_u5 import _EngineWithDMA
from test.test_phase1_pointwise import CTileDesc
from test.test_phase1_verify import (
    _VIVADO_BIN,
    _XSimEngineDMAHarness,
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


# Multi-Distribution Generator & QDQ ONNX Builders -------------------------------------------------

class _ArrayCalibReader(CalibrationDataReader):
    def __init__(self, input_name: str, samples: list[np.ndarray]):
        self._items = [{input_name: s} for s in samples]
        self._iter  = iter(self._items)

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
    prev_lvl  = logging.getLogger().level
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
                "WeightSymmetric":     (wt_type == QuantType.QInt8),
            },
        )
    finally:
        logging.getLogger().setLevel(prev_lvl)
    return qdq_path


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af    = a.astype(np.float64).reshape(-1)
    bf    = b.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom < 1e-12:
        return 1.0
    return float(np.dot(af, bf) / denom)


def generate_phase3_5_distributions(
    shape: tuple[int, ...],
    in_scale: float,
    in_zp: int,
    in_dtype: DType,
    seed: int = 2026,
) -> list[tuple[str, np.ndarray]]:
    """Generate 5 distinct FP32 input distributions: `uniform`, `gaussian`, `boundary`, `sparse`, `checkerboard`."""
    rng        = np.random.default_rng(seed)
    qmin, qmax = in_dtype.qmin_qmax
    lo_fp      = (qmin - in_zp) * in_scale
    hi_fp      = (qmax - in_zp) * in_scale
    span       = max(abs(lo_fp), abs(hi_fp), 0.5)

    # 1. Uniform random across dynamic range.
    x_uni = rng.uniform(0.92 * lo_fp, 0.92 * hi_fp, size=shape).astype(np.float32)

    # 2. Heavy-tailed Gaussian exercising both linear interior and clamp rails.
    x_gauss = rng.normal(loc=0.0, scale=0.58 * span, size=shape).astype(np.float32)

    # 3. Boundary extremes cycling across (qmin_sat, 0.0 / zero_point, qmax_sat).
    idx_grid = np.indices(shape).sum(axis=0)
    mod3     = idx_grid % 3
    x_bound  = np.where(
        mod3 == 0,
        lo_fp - 0.5 * span,
        np.where(mod3 == 1, 0.0, hi_fp + 0.5 * span),
    ).astype(np.float32)

    # 4. Sparse (~85% exact zeros / zero-point, ~15% sharp impulses stressing Softmax & Norm variance).
    mask_sp  = rng.random(size=shape) < 0.15
    spikes   = rng.choice(
        np.array([0.95 * lo_fp, -0.45 * span, 0.45 * span, 0.95 * hi_fp], dtype=np.float32),
        size=shape,
    )
    x_sparse = np.where(mask_sp, spikes, np.float32(0.0)).astype(np.float32)

    # 5. High-frequency spatial/sequence checkerboard + monotonic gradient ramp.
    lin     = np.linspace(0.80 * lo_fp, 0.80 * hi_fp, int(np.prod(shape)), dtype=np.float32).reshape(shape)
    chk     = np.where((idx_grid % 2) == 0, 0.30 * span, -0.30 * span).astype(np.float32)
    x_check = (0.70 * lin + 0.30 * chk).astype(np.float32)

    return [
        ("uniform",      x_uni),
        ("gaussian",     x_gauss),
        ("boundary",     x_bound),
        ("sparse",       x_sparse),
        ("checkerboard", x_check),
    ]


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
    req_features: HWFeature | None = None,
) -> bytes:
    layers_raw  = desc.pack()
    w_off       = align_up(PackageHeader.SIZE_BYTES + len(layers_raw), LITEXNN_ALIGN_BYTES)
    layers_pad  = b"\x00" * (w_off - (PackageHeader.SIZE_BYTES + len(layers_raw)))
    epi_pad     = align_up(len(epilogue_blob), LITEXNN_ALIGN_BYTES) - len(epilogue_blob)
    epi_aligned = epilogue_blob + (b"\x00" * epi_pad)
    payload     = layers_raw + layers_pad + epi_aligned
    feat_flags  = int(req_features if req_features is not None else cfg.features) & 0xFFFF
    hdr = PackageHeader(
        magic           = LITEXNN_PKG_MAGIC,
        abi_version     = LITEXNN_ABI_VERSION,
        flags           = feat_flags,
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
        b = (rng.standard_normal((embed_dim,)) * 0.03).astype(np.float32)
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
    gamma = (0.85 + 0.30 * rng.random((ch,))).astype(np.float32)
    beta  = (rng.standard_normal((ch,)) * 0.03).astype(np.float32)
    inits.extend([
        numpy_helper.from_array(gamma, f"{prefix}_gamma"),
        numpy_helper.from_array(beta,  f"{prefix}_beta"),
        numpy_helper.from_array(np.array(1e-5, dtype=np.float32), f"{prefix}_eps"),
        numpy_helper.from_array(np.array(2.0,  dtype=np.float32), f"{prefix}_two"),
        numpy_helper.from_array(np.array([-1], dtype=np.int64),   f"{prefix}_ax"),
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
    gamma = (0.85 + 0.30 * rng.random((ch,))).astype(np.float32)
    inits.extend([
        numpy_helper.from_array(gamma, f"{prefix}_gamma"),
        numpy_helper.from_array(np.array(1e-5, dtype=np.float32), f"{prefix}_eps"),
        numpy_helper.from_array(np.array(2.0,  dtype=np.float32), f"{prefix}_two"),
        numpy_helper.from_array(np.array([-1], dtype=np.int64),   f"{prefix}_ax"),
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


# Reusable Vivado `xsim` Snapshot Runner & `litexnn_hal_litex.c` Bridge ----------------------------

class _XSimBatchRunner:
    """Compiles `TileEngine(cfg) + TensorDMA` Verilog once and runs arbitrary job batches in `xsim`."""

    ADDR_WIDTH = 16  # 65,536 x 128-bit = 1 MiB simulated DRAM
    MAX_WORDS  = 1 << ADDR_WIDTH
    MAX_JOBS   = 4096

    def __init__(
        self,
        work_dir: Path,
        tag: str,
        cfg: HardwareConfig,
        check_self_gates: bool = False,
    ):
        self.tag     = tag
        self.cfg     = cfg
        self.sim_dir = work_dir / f"xsim_{tag}"
        self.sim_dir.mkdir(parents=True, exist_ok=True)
        self.available = (
            (_VIVADO_BIN / "xvlog").is_file() and
            (_VIVADO_BIN / "xelab").is_file() and
            (_VIVADO_BIN / "xsim").is_file()
        )
        if not self.available:
            return

        mod_name  = f"xsim_dut_{tag}"
        tb_name   = f"tb_{tag}"
        self.snap = f"snap_{tag}"

        dut   = _XSimEngineDMAHarness(cfg, addr_width=self.ADDR_WIDTH, fifo_depth=32)
        v_dut = self.sim_dir / f"{mod_name}.v"
        verilog.convert(dut, ios=dut.ios(), name=mod_name).write(str(v_dut))

        gate_lines = []
        if check_self_gates and cfg.features == HWFeature.TRANSFORMER:
            # Verify `CORE_BASE + TRANSFORMER` (`0x04`) rejects `POINTWISE` & `SPATIAL2D` modes/dtypes on hardware!
            bad_flags = [
                pack_flags_word(op_mode=int(HWOpMode.DMA_2D_OP)),
                pack_flags_word(op_mode=int(HWOpMode.DW_CONV)),
                pack_flags_word(op_mode=int(HWOpMode.GEMM), spatial_im2col=1),
                pack_flags_word(op_mode=int(HWOpMode.BMM_DYN), in_dtype=int(DType.UINT8)),
                pack_flags_word(op_mode=int(HWOpMode.BMM_DYN), fused_lut=1),
                pack_flags_word(op_mode=int(HWOpMode.LAYERNORM), in_dtype=int(DType.UINT8)),
            ]
            for bf in bad_flags:
                gate_lines.append(f"""            @(posedge sys_clk);
            c_fl <= 32'h{bf:08x}; c_is <= 32'd16; c_os <= 32'd16; c_kl <= 32'd16; c_i2s <= 32'd16; c_sp <= 32'h00100001;
            @(posedge sys_clk); c_start <= 1'b1;
            @(posedge sys_clk); c_start <= 1'b0;
            repeat (3) @(posedge sys_clk);
            if (c_cerr !== 1'b1 || c_done !== 1'b1 || c_busy !== 1'b0)
                $fatal(1, "Expected cfg_err=1 on 0x04 engine for fl=0x{bf:08x}");
            c_srst <= 1'b1; @(posedge sys_clk); c_srst <= 1'b0; repeat (2) @(posedge sys_clk);""")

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
{chr(10).join(gate_lines)}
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
        if n_words > self.MAX_WORDS:
            raise ValueError(f"DRAM image {total_bytes}B exceeds {self.MAX_WORDS * 16}B.")
        padded = bytearray(total_bytes)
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
    bridge_c  = work_dir / "xsim_p3_verify_bridge.c"
    bridge_so = work_dir / "liblitexnn_p3_verify_xsim.so"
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


def _run_full_pkg_on_vivado_xsim(
    xsim_lib: ctypes.CDLL,
    runner: _XSimBatchRunner,
    pkg_bytes: bytes,
    q_in: np.ndarray,
    out_bytes: int,
    out_np_dtype: np.dtype,
    seed: int = 0x20261205,
    caps_cfg: HardwareConfig | None = None,
    max_k_chunk: int = 0,
) -> tuple[np.ndarray, int]:
    """Execute an entire compiled `litexnn_pkg.bin` end-to-end on Vivado `xsim` via `litexnn_hal_litex.c`."""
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

    words_buf        = (ctypes.c_uint32 * (runner.MAX_JOBS * 15))()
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
        xsim_lib.litexnn_set_max_k_chunk(ctypes.byref(ctx), max_k_chunk)

    rc = xsim_lib.litexnn_run(
        ctypes.byref(ctx),
        dram.addr + in_off,
        dram.addr + out_off,
    )
    if rc != LITEXNN_OK:
        raise AssertionError(f"xsim litexnn_run failed with rc={rc}")

    _flush_cb()
    out_raw = dram.read_bytes(out_bytes, out_off)
    return np.frombuffer(out_raw, dtype=out_np_dtype).copy(), dispatched_tiles


# Phase 3 Deep Multi-Scale Verification Suite ------------------------------------------------------

class TestPhase3Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work_root = Path("/tmp/opencode/litexnn/phase3_verify")
        cls.work_root.mkdir(parents=True, exist_ok=True)
        cls._tmpdir  = tempfile.TemporaryDirectory(dir=cls.work_root, prefix="verify_p3_")
        cls.work_dir = Path(cls._tmpdir.name)

        cls.so_path = cls.work_dir / "liblitexnn_p3_verify.so"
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
        cls.lib.litexnn_set_layer_prof_buffer.restype  = None
        cls.lib.litexnn_hal_sw_set_caps.argtypes       = [ctypes.POINTER(CHwCaps)]
        cls.lib.litexnn_hal_sw_set_caps.restype        = None
        cls.lib.litexnn_hal_sw_reset_default_caps.argtypes = []
        cls.lib.litexnn_hal_sw_reset_default_caps.restype  = None
        cls.lib.litexnn_hal_run_tile.argtypes = [
            ctypes.c_uint8, ctypes.POINTER(CTileDesc),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ]
        cls.lib.litexnn_hal_run_tile.restype = ctypes.c_int

        cls.xsim_lib       = _build_xsim_litex_runtime_so(cls.work_dir)
        cls._xsim_vit: _XSimBatchRunner | None     = None
        cls._xsim_core_tf: _XSimBatchRunner | None = None

    @classmethod
    def _get_xsim_vit_runner(cls) -> _XSimBatchRunner:
        if cls._xsim_vit is None:
            cls._xsim_vit = _XSimBatchRunner(
                cls.work_dir,
                "p3_vit",
                HardwareConfig(features="VIT"),
            )
        return cls._xsim_vit

    @classmethod
    def _get_xsim_core_tf_runner(cls) -> _XSimBatchRunner:
        if cls._xsim_core_tf is None:
            cls._xsim_core_tf = _XSimBatchRunner(
                cls.work_dir,
                "p3_core_tf",
                HardwareConfig(features="TRANSFORMER"),
                check_self_gates=True,
            )
        return cls._xsim_core_tf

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
        return_arena: bool = False,
    ):
        hdr     = PackageHeader.unpack(pkg_bytes)
        pkg_buf = AlignedBuffer(len(pkg_bytes), pkg_bytes)
        arn_buf = AlignedBuffer(hdr.arena_bytes)
        in_c    = ctypes.create_string_buffer(np.ascontiguousarray(q_in).tobytes(), q_in.nbytes)
        out_c   = (ctypes.c_uint8 * out_bytes)()

        self._set_sw_caps(cfg)
        ctx = CContext()
        rc  = self.lib.litexnn_init(ctypes.byref(ctx), pkg_buf.addr, len(pkg_bytes), arn_buf.addr, arn_buf.size)
        self.assertEqual(rc, LITEXNN_OK)
        if max_k_chunk > 0:
            self.lib.litexnn_set_max_k_chunk(ctypes.byref(ctx), max_k_chunk)
        self.assertEqual(self.lib.litexnn_run(ctypes.byref(ctx), in_c, out_c), LITEXNN_OK)
        out_arr = np.frombuffer(out_c, dtype=out_dtype).copy()
        if return_arena:
            return out_arr, arn_buf.read_bytes(hdr.arena_bytes, 0)
        return out_arr

    # ----------------------------------------------------------------------------------------------
    # Test 1 — Vivado `xsim` Comprehensive Operator Sweep & Interleaved Sub-Engine Stress
    # ----------------------------------------------------------------------------------------------
    def test_01_xsim_operator_sweep_and_interleaved_subengine_stress(self):
        """4-way 0-ULP Vivado `xsim` sweep over `BMM_DYN`, `TRANSPOSE_2D`, `NormReduceEngine` (`c_valid<=2048`), and back-to-back interleaved `VIT`/`0x04` runs."""
        vit_runner     = self._get_xsim_vit_runner()
        core_tf_runner = self._get_xsim_core_tf_runner()
        self.assertTrue(vit_runner.available, "Vivado xsim must be available in test environment.")
        self.assertTrue(core_tf_runner.available, "Vivado xsim must be available in test environment.")

        rng     = np.random.default_rng(20260601)
        cfg_vit = vit_runner.cfg
        cfg_pw  = HardwareConfig(features="POINTWISE")
        cfg_bs  = HardwareConfig(features="CORE_BASE")

        # Batch queue helper packing single-layer packages into a 1 MiB DRAM image and flushing via xsim:
        DRAM_CAP  = 1 << 20  # 1 MiB
        dram_buf  = AlignedBuffer(DRAM_CAP, b"\xA5" * DRAM_CAP)
        words_buf = (ctypes.c_uint32 * (vit_runner.MAX_JOBS * 15))()
        alloc_ptr = 0
        pending_checks: list[tuple] = []
        total_xsim_jobs = 0

        @ctypes.CFUNCTYPE(None)
        def _flush_batch():
            nonlocal total_xsim_jobs
            n_jobs = int(self.xsim_lib.xsim_bridge_pop_jobs(words_buf))
            if n_jobs == 0:
                return
            total_xsim_jobs += n_jobs
            jobs = [
                tuple(int(words_buf[j * 15 + k]) for k in range(15))
                for j in range(n_jobs)
            ]
            used_len = align_up(max(256, alloc_ptr), 64)
            cur_img  = dram_buf.read_bytes(used_len, 0)
            new_img  = vit_runner.run_jobs(cur_img, jobs, seed=0x517E0000 ^ total_xsim_jobs)
            ctypes.memmove(dram_buf.addr, bytes(new_img[:used_len]), used_len)

        def _reset_slab():
            nonlocal alloc_ptr
            _flush_batch()
            for fn in pending_checks:
                fn()
            pending_checks.clear()
            ctypes.memset(dram_buf.addr, 0xA5, DRAM_CAP)
            alloc_ptr = 0
            self.xsim_lib.xsim_bridge_configure(
                dram_buf.addr,
                cfg_vit.hw_caps_word0,
                cfg_vit.hw_caps_word1,
                cfg_vit.dtype_mask,
                cfg_vit.feature_mask,
                1,  # defer per-layer sync flush so all queued ops run back-to-back without soft_reset!
                ctypes.cast(_flush_batch, ctypes.c_void_p),
            )

        def _enqueue_strided_pkg(
            label: str,
            pkg_hw: bytes,
            q_in: np.ndarray,
            max_k_chunk: int,
            verify_arena_fn,
        ):
            nonlocal alloc_ptr
            hdr      = PackageHeader.unpack(pkg_hw)
            slot_req = (
                align_up(len(pkg_hw) + 128, 128) +
                align_up(hdr.arena_bytes + 128, 128) +
                align_up(q_in.nbytes + 128, 128) +
                align_up(hdr.output_bytes + 128, 128)
            )
            if alloc_ptr + slot_req > DRAM_CAP - 4096:
                _reset_slab()

            p_off   = align_up(alloc_ptr, 128)
            a_off   = align_up(p_off + len(pkg_hw) + 64, 128)
            i_off   = align_up(a_off + hdr.arena_bytes + 64, 64)
            o_off   = align_up(i_off + q_in.nbytes + 64, 64)
            alloc_ptr = align_up(o_off + hdr.output_bytes + 64, 128)

            in_bytes = np.ascontiguousarray(q_in).tobytes()
            ctypes.memmove(dram_buf.addr + p_off, pkg_hw,   len(pkg_hw))
            ctypes.memmove(dram_buf.addr + i_off, in_bytes, len(in_bytes))

            ctx = CContext()
            rc  = self.xsim_lib.litexnn_init(
                ctypes.byref(ctx),
                dram_buf.addr + p_off,
                len(pkg_hw),
                dram_buf.addr + a_off,
                hdr.arena_bytes,
            )
            self.assertEqual(rc, LITEXNN_OK, label)
            if max_k_chunk > 0:
                self.xsim_lib.litexnn_set_max_k_chunk(ctypes.byref(ctx), max_k_chunk)
            rc = self.xsim_lib.litexnn_run(
                ctypes.byref(ctx),
                dram_buf.addr + i_off,
                dram_buf.addr + o_off,
            )
            self.assertEqual(rc, LITEXNN_OK, label)

            captured_a_off = a_off
            captured_a_len = hdr.arena_bytes
            pending_checks.append(
                lambda ao=captured_a_off, al=captured_a_len, fn=verify_arena_fn: fn(dram_buf.read_bytes(al, ao))
            )

        _reset_slab()

        # ------------------------------------------------------------------------------------------
        # Part 1A: Comprehensive `BMM_DYN` Sweep
        #   S/M in (1, 7, 16, 25, 49, 50, 65), K in (8, 16, 21, 32, 48, 64), N in (7, 16, 32, 49, 50),
        #   transB in (0, 1), BROADCAST_IN2 in (0, 1), INT8 sym/asym & UINT8 asym, FUSED_LUT=0/1, max_k_chunk=16.
        # ------------------------------------------------------------------------------------------
        bmm_cases = [
            # (batch, M, K, N, transB, bcast, dt, zp_a, zp_b, out_zp, per_ch, flut, k_chunk)
            (1,  1,  8,  7, 0, 0, DType.INT8,    0,    0,    0, 0, 0,  0),
            (1,  1,  8, 16, 1, 0, DType.INT8,  -15,   21,   -4, 1, 0,  0),
            (1,  7, 16,  7, 0, 0, DType.INT8,  -19,   27,    6, 1, 0,  0),
            (2,  7, 21, 16, 1, 0, DType.UINT8, 113,  147,  128, 1, 1, 16),
            (2, 16, 16, 32, 0, 1, DType.INT8,    0,    0,    0, 0, 0,  0),
            (1, 16, 32, 49, 1, 0, DType.INT8,  -24,   18,   -9, 1, 1, 16),
            (2, 25,  8, 50, 0, 1, DType.UINT8, 121,  139,  125, 1, 0,  0),
            (2, 25, 48,  7, 1, 0, DType.INT8,   13,  -29,    5, 0, 1, 16),
            (1, 49, 21, 32, 0, 0, DType.INT8,  -11,   17,   -2, 1, 0, 16),
            (2, 49, 64, 16, 1, 1, DType.UINT8, 108,  152,  130, 1, 1, 16),
            (1, 50, 16, 50, 1, 0, DType.INT8,    0,    0, -128, 0, 0,  0),
            (1, 50, 64, 49, 0, 0, DType.UINT8, 118,  142,  124, 1, 0, 16),
            (1, 65, 32,  7, 0, 0, DType.INT8,  -22,   31,    8, 1, 1, 16),
            (2, 65, 48, 32, 1, 1, DType.UINT8, 105,  155,  129, 0, 0, 16),
        ]
        # Confirm every requested sweep coordinate is covered:
        self.assertEqual({c[1] for c in bmm_cases}, {1, 7, 16, 25, 49, 50, 65})
        self.assertEqual({c[2] for c in bmm_cases}, {8, 16, 21, 32, 48, 64})
        self.assertEqual({c[3] for c in bmm_cases}, {7, 16, 32, 49, 50})

        lut_bmm = bytes(((i * 73 + 41) ^ 0x5C) & 0xFF for i in range(256))
        lut_arr = np.frombuffer(lut_bmm, dtype=np.uint8)

        for idx_c, (batch, m_per, k_len, n_cols, tb, bcast, dt, zpa, zpb, ozp, per_ch, flut, k_chk) in enumerate(bmm_cases):
            lbl      = f"bmm[{idx_c}:B{batch}_M{m_per}_K{k_len}_N{n_cols}_tb{tb}_bc{bcast}_{dt.name}_pc{per_ch}_lut{flut}_kc{k_chk}]"
            is_u8    = (dt == DType.UINT8)
            np_dt    = np.uint8 if is_u8 else np.int8
            k_pad    = align_up(k_len, 16)
            n_pad    = align_up(n_cols, 16)
            b_cols   = k_len if tb else n_cols
            b_rows   = n_cols if tb else k_len
            b_str    = align_up(b_cols, 16)
            b_batch  = 1 if bcast else batch
            tot_m    = batch * m_per

            if is_u8:
                a_mat = rng.integers(0, 256, size=(batch, m_per, k_len), dtype=np.uint8)
                b_mat = rng.integers(0, 256, size=(b_batch, b_rows, b_cols), dtype=np.uint8)
                cmin, cmax = 6, 249
            else:
                a_mat = rng.integers(-128, 128, size=(batch, m_per, k_len), dtype=np.int8)
                b_mat = rng.integers(-128, 128, size=(b_batch, b_rows, b_cols), dtype=np.int8)
                cmin, cmax = -122, 121

            a_strided = np.full((tot_m, k_pad), zpa, dtype=np_dt)
            a_strided[:, :k_len] = a_mat.reshape(tot_m, k_len)
            b_strided = np.full((b_batch * b_rows, b_str), zpb, dtype=np_dt)
            b_strided[:, :b_cols] = b_mat.reshape(b_batch * b_rows, b_cols)

            za_s8 = int(np.uint8((zpa & 0xFF) ^ (0x80 if is_u8 else 0)).view(np.int8))
            zb_s8 = int(np.uint8((zpb & 0xFF) ^ (0x80 if is_u8 else 0)).view(np.int8))
            zp_bias_term = k_pad * za_s8 * zb_s8

            n_epi = n_pad if per_ch else 1
            raw_b = rng.integers(-400, 401, size=(n_cols if per_ch else 1,), dtype=np.int32)
            m_arr, r_arr = quantize_multiplier(rng.uniform(0.004, 0.022, size=(n_cols if per_ch else 1,)))
            eb_pad = np.zeros((n_epi,), dtype=np.int32)
            mu_pad = np.zeros((n_epi,), dtype=np.int32)
            rs_pad = np.zeros((n_epi,), dtype=np.uint8)
            for c in range(n_cols if per_ch else 1):
                u32_v     = (int(raw_b[c]) + zp_bias_term) & 0xFFFFFFFF
                eb_pad[c] = u32_v - (1 << 32) if u32_v >= (1 << 31) else u32_v
                mu_pad[c] = int(m_arr[c])
                rs_pad[c] = int(r_arr[c])

            epi_hw  = b"".join(ChannelEpilogue(int(eb_pad[c]), int(mu_pad[c]), int(rs_pad[c]), 0).pack() for c in range(n_epi))
            epi_cpu = b"".join(ChannelEpilogue(int(eb_pad[c]), int(mu_pad[c]), int(rs_pad[c]), 0).pack() for c in range(n_cols if per_ch else 1))
            if flut:
                epi_hw  = epi_hw  + (b"\x00" * (align_up(len(epi_hw),  64) - len(epi_hw)))  + lut_bmm
                epi_cpu = epi_cpu + (b"\x00" * (align_up(len(epi_cpu), 64) - len(epi_cpu))) + lut_bmm

            # 1) Exact NumPy reference math:
            a_i32 = a_mat.astype(np.int32) - int(zpa)
            b_i32 = b_mat.astype(np.int32) - int(zpb)
            if tb:
                b_i32 = np.swapaxes(b_i32, -1, -2)
            dots  = np.matmul(a_i32, b_i32).astype(np.int32).reshape(tot_m, n_cols)
            zp_s8 = int(np.uint8((ozp & 0xFF) ^ 0x80).view(np.int8)) if is_u8 else int(ozp)
            cmn_s = int(np.uint8(cmin ^ 0x80).view(np.int8)) if is_u8 else cmin
            cmx_s = int(np.uint8(cmax ^ 0x80).view(np.int8)) if is_u8 else cmax
            acc_ref = ((dots.astype(np.int64) - np.int64(eb_pad[:1 if not per_ch else n_cols] - raw_b)) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
            q_s8    = requantize_int32(
                acc_ref,
                eb_pad[:n_cols if per_ch else 1][None, :],
                mu_pad[:n_cols if per_ch else 1][None, :],
                rs_pad[:n_cols if per_ch else 1][None, :],
                zp_out=zp_s8, clamp_min=cmn_s, clamp_max=cmx_s, out_dtype=np.int8,
            )
            pre_u8 = (q_s8.view(np.uint8) ^ 0x80) if is_u8 else q_s8.view(np.uint8)
            ref_u8 = lut_arr[pre_u8] if flut else pre_u8

            in1_off   = 0
            in2_off   = align_up(a_strided.nbytes + 64, 64)
            in_tot_b  = align_up(in2_off + b_strided.nbytes, 64)
            out_off   = align_up(in_tot_b + 128, 64)
            out_tot_b = tot_m * n_pad
            arn_bytes = align_up(out_off + out_tot_b + 128, 64)

            in_combo = np.zeros((in_tot_b,), dtype=np.uint8)
            in_combo[:a_strided.nbytes] = a_strided.view(np.uint8).reshape(-1)
            in_combo[in2_off:in2_off + b_strided.nbytes] = b_strided.view(np.uint8).reshape(-1)

            fl_base = LayerFlags.STRIDED_IN | LayerFlags.STRIDED_OUT
            if per_ch:
                fl_base |= LayerFlags.PER_CHANNEL_REQ
            if bcast:
                fl_base |= LayerFlags.BROADCAST_IN2
            if tb:
                fl_base |= LayerFlags.TRANSPOSE_B
            if flut:
                fl_base |= LayerFlags.FUSED_LUT

            sub_f = SUBFLAG_STRIDED_IN2
            if is_u8:
                sub_f |= SUBFLAG_IN2_UINT8
                if flut:
                    sub_f |= SUBFLAG_PRE_LUT_UINT8

            aux_lo, aux_hi = LayerDesc.pack_aux_u16(batch)
            in_h_d  = batch if batch > 1 else 1
            out_h_d = batch if batch > 1 else 1
            m_pad_d = min(65535, batch * align_up(m_per, 16))

            desc_hw = LayerDesc(
                op_type=int(OpType.BATCHED_MATMUL), act_type=int(ActType.NONE),
                in_dtype=int(dt), w_dtype=int(dt), out_dtype=int(dt),
                flags=int(fl_base | LayerFlags.HW_ACCELERATED),
                in_h=in_h_d, in_w=m_per, in_c=k_len, out_h=out_h_d, out_w=m_per, out_c=n_cols,
                m_padded=m_pad_d, n_padded=n_pad, k_padded=k_pad,
                in_arena_off=in1_off, in2_arena_off=in2_off, out_arena_off=out_off, epilogue_pkg_off=0,
                clamp_min=cmin, clamp_max=cmax, in_zp=zpa, out_zp=ozp,
                reserved2=zpb & 0xFF, reserved3=aux_lo, reserved4=aux_hi, reserved5=sub_f,
            )
            desc_cpu = LayerDesc(
                op_type=int(OpType.BATCHED_MATMUL), act_type=int(ActType.NONE),
                in_dtype=int(dt), w_dtype=int(dt), out_dtype=int(dt),
                flags=int(fl_base),
                in_h=in_h_d, in_w=m_per, in_c=k_len, out_h=out_h_d, out_w=m_per, out_c=n_cols,
                m_padded=min(65535, tot_m), n_padded=n_pad, k_padded=k_pad,
                in_arena_off=in1_off, in2_arena_off=in2_off, out_arena_off=out_off, epilogue_pkg_off=0,
                clamp_min=cmin, clamp_max=cmax, in_zp=zpa, out_zp=ozp,
                reserved2=zpb & 0xFF, reserved3=aux_lo, reserved4=aux_hi, reserved5=sub_f,
            )

            pkg_hw = _build_single_layer_pkg(
                cfg_vit, desc_hw, epi_hw, arn_bytes, 0, in_tot_b, out_off, out_tot_b, dt, dt
            )
            cpu_cfg = cfg_pw if (is_u8 or flut) else cfg_bs
            pkg_cpu = _build_single_layer_pkg(
                cpu_cfg, desc_cpu, epi_cpu, arn_bytes, 0, in_tot_b, out_off, out_tot_b, dt, dt
            )

            # 2) GoldenTileEmulator vs Math Reference:
            _, arn_emu = GoldenTileEmulator(pkg_hw, hw_config=cfg_vit).run(in_combo.view(np_dt), return_arena=True)
            emu_rows   = np.frombuffer(arn_emu, dtype=np.uint8, count=tot_m * n_pad, offset=out_off).reshape(tot_m, n_pad)
            np.testing.assert_array_equal(emu_rows[:, :n_cols], ref_u8, f"Emulator != Ref on {lbl}")

            # 3) C Runtime `litexnn_hal_sw` (including `max_k_chunk = 16`) & C CPU Fallback:
            _, arn_c_hw = self._run_c_pkg(cfg_vit, pkg_hw, in_combo.view(np_dt), out_tot_b, np_dt, max_k_chunk=k_chk, return_arena=True)
            _, arn_c_fb = self._run_c_pkg(cpu_cfg, pkg_cpu, in_combo.view(np_dt), out_tot_b, np_dt, return_arena=True)
            c_hw_rows   = np.frombuffer(arn_c_hw, dtype=np.uint8, count=tot_m * n_pad, offset=out_off).reshape(tot_m, n_pad)
            c_fb_rows   = np.frombuffer(arn_c_fb, dtype=np.uint8, count=tot_m * n_pad, offset=out_off).reshape(tot_m, n_pad)
            np.testing.assert_array_equal(c_hw_rows[:, :n_cols], ref_u8, f"C(hal_sw) != Ref on {lbl}")
            np.testing.assert_array_equal(c_fb_rows[:, :n_cols], ref_u8, f"C(CPU fb) != Ref on {lbl}")
            np.testing.assert_array_equal(c_hw_rows, emu_rows, f"C(hal_sw) full tile != Emulator on {lbl}")

            # 4) Enqueue for Vivado `xsim` execution:
            def _chk_bmm(arn_xsim: bytes, _off=out_off, _tm=tot_m, _np=n_pad, _exp=c_hw_rows.copy(), _l=lbl):
                xs_rows = np.frombuffer(arn_xsim, dtype=np.uint8, count=_tm * _np, offset=_off).reshape(_tm, _np)
                np.testing.assert_array_equal(xs_rows, _exp, f"Vivado xsim != C(hal_sw) on {_l}")

            _enqueue_strided_pkg(lbl, pkg_hw, in_combo.view(np_dt), k_chk, _chk_bmm)

        # ------------------------------------------------------------------------------------------
        # Part 1B: `TRANSPOSE_2D` Sweep (`MAT2D` & `SWAP_MID`)
        #   MAT2D: `[1, 16, 16]`, `[1, 13, 29]`, `[4, 19, 32]`
        #   SWAP_MID: `[1, 50, 3, 16]`, `[1, 4, 49, 24]`
        # ------------------------------------------------------------------------------------------
        for b_cnt, m_r, n_c, dt, izp in [
            (1, 16, 16, DType.INT8,   -7),
            (1, 13, 29, DType.UINT8, 131),
            (4, 19, 32, DType.INT8,   19),
        ]:
            lbl    = f"tr_mat2d[{b_cnt}x{m_r}x{n_c}_{dt.name}]"
            is_u8  = (dt == DType.UINT8)
            np_dt  = np.uint8 if is_u8 else np.int8
            s1_str = align_up(n_c, 16)
            out_s  = align_up(m_r, 16)
            x_raw  = rng.integers(0 if is_u8 else -128, 256 if is_u8 else 128, size=(b_cnt, m_r, n_c), dtype=np_dt)
            x_str  = np.full((b_cnt * m_r, s1_str), izp, dtype=np_dt)
            x_str[:, :n_c] = x_raw.reshape(b_cnt * m_r, n_c)
            ref_tr = np.ascontiguousarray(x_raw.transpose(0, 2, 1)).reshape(b_cnt * n_c, m_r)

            in_b  = align_up(x_str.nbytes, 64)
            out_o = align_up(in_b + 128, 64)
            out_b = b_cnt * n_c * out_s
            arn_b = align_up(out_o + out_b + 128, 64)
            aux_lo, aux_hi = LayerDesc.pack_aux_u16(b_cnt)

            fl_tr = LayerFlags.STRIDED_IN | LayerFlags.STRIDED_OUT
            d_hw = LayerDesc(
                op_type=int(OpType.TRANSPOSE_2D), in_dtype=int(dt), out_dtype=int(dt),
                flags=int(fl_tr | LayerFlags.HW_ACCELERATED),
                in_h=b_cnt, in_w=m_r, in_c=n_c, out_h=b_cnt, out_w=n_c, out_c=m_r,
                m_padded=min(65535, b_cnt * out_s), n_padded=out_s, k_padded=s1_str,
                in_arena_off=0, out_arena_off=out_o, in_zp=izp, out_zp=izp,
                reserved0=TRANSPOSE_SUBOP_MAT2D, reserved3=aux_lo, reserved4=aux_hi,
            )
            d_fb = LayerDesc(
                op_type=int(OpType.TRANSPOSE_2D), in_dtype=int(dt), out_dtype=int(dt),
                flags=int(fl_tr),
                in_h=b_cnt, in_w=m_r, in_c=n_c, out_h=b_cnt, out_w=n_c, out_c=m_r,
                m_padded=min(65535, b_cnt * n_c), n_padded=out_s, k_padded=s1_str,
                in_arena_off=0, out_arena_off=out_o, in_zp=izp, out_zp=izp,
                reserved0=TRANSPOSE_SUBOP_MAT2D, reserved3=aux_lo, reserved4=aux_hi,
            )
            p_hw = _build_single_layer_pkg(cfg_vit, d_hw, b"", arn_b, 0, x_str.nbytes, out_o, out_b, dt, dt)
            fb_c = cfg_pw if is_u8 else cfg_bs
            p_fb = _build_single_layer_pkg(fb_c, d_fb, b"", arn_b, 0, x_str.nbytes, out_o, out_b, dt, dt)

            _, a_emu = GoldenTileEmulator(p_hw, hw_config=cfg_vit).run(x_str, return_arena=True)
            _, a_chw = self._run_c_pkg(cfg_vit, p_hw, x_str, out_b, np_dt, return_arena=True)
            _, a_cfb = self._run_c_pkg(fb_c,    p_fb, x_str, out_b, np_dt, return_arena=True)

            r_emu = np.frombuffer(a_emu, dtype=np_dt, count=b_cnt * n_c * out_s, offset=out_o).reshape(b_cnt * n_c, out_s)
            r_chw = np.frombuffer(a_chw, dtype=np_dt, count=b_cnt * n_c * out_s, offset=out_o).reshape(b_cnt * n_c, out_s)
            r_cfb = np.frombuffer(a_cfb, dtype=np_dt, count=b_cnt * n_c * out_s, offset=out_o).reshape(b_cnt * n_c, out_s)
            np.testing.assert_array_equal(r_emu[:, :m_r], ref_tr, lbl)
            np.testing.assert_array_equal(r_chw, r_emu, lbl)
            np.testing.assert_array_equal(r_cfb, r_emu, lbl)

            def _chk_mat2d(arn_xs: bytes, _o=out_o, _cnt=b_cnt * n_c * out_s, _dt=np_dt, _sh=(b_cnt * n_c, out_s), _exp=r_chw.copy(), _l=lbl):
                got = np.frombuffer(arn_xs, dtype=_dt, count=_cnt, offset=_o).reshape(_sh)
                np.testing.assert_array_equal(got, _exp, f"xsim MAT2D != C(hal_sw) on {_l}")

            _enqueue_strided_pkg(lbl, p_hw, x_str, 0, _chk_mat2d)

        for b_cnt, d1, d2, ch, dt, izp in [
            (1, 50,  3, 16, DType.INT8,   -9),
            (1,  4, 49, 24, DType.UINT8, 122),
        ]:
            lbl    = f"tr_swapmid[{b_cnt}x{d1}x{d2}x{ch}_{dt.name}]"
            is_u8  = (dt == DType.UINT8)
            np_dt  = np.uint8 if is_u8 else np.int8
            row_s  = align_up(ch, 16)
            x_4d   = rng.integers(0 if is_u8 else -128, 256 if is_u8 else 128, size=(b_cnt, d1, d2, ch), dtype=np_dt)
            x_str  = np.full((b_cnt * d1 * d2, row_s), izp, dtype=np_dt)
            x_str[:, :ch] = x_4d.reshape(b_cnt * d1 * d2, ch)
            ref_sw = np.ascontiguousarray(x_4d.transpose(0, 2, 1, 3)).reshape(b_cnt * d2 * d1, ch)

            in_b  = align_up(x_str.nbytes, 64)
            out_o = align_up(in_b + 128, 64)
            out_b = b_cnt * d2 * d1 * row_s
            arn_b = align_up(out_o + out_b + 128, 64)
            aux_lo, aux_hi = LayerDesc.pack_aux_u16(b_cnt)
            fl_sw = LayerFlags.STRIDED_IN | LayerFlags.STRIDED_OUT

            d_hw = LayerDesc(
                op_type=int(OpType.TRANSPOSE_2D), in_dtype=int(dt), out_dtype=int(dt),
                flags=int(fl_sw | LayerFlags.HW_ACCELERATED),
                in_h=b_cnt * d1, in_w=d2, in_c=ch, out_h=b_cnt * d2, out_w=d1, out_c=ch,
                m_padded=min(65535, b_cnt * d2 * d1), n_padded=row_s, k_padded=row_s,
                in_arena_off=0, out_arena_off=out_o, in_zp=izp, out_zp=izp,
                reserved0=TRANSPOSE_SUBOP_SWAP_MID, reserved3=aux_lo, reserved4=aux_hi,
            )
            d_fb = LayerDesc(
                op_type=int(OpType.TRANSPOSE_2D), in_dtype=int(dt), out_dtype=int(dt),
                flags=int(fl_sw),
                in_h=b_cnt * d1, in_w=d2, in_c=ch, out_h=b_cnt * d2, out_w=d1, out_c=ch,
                m_padded=min(65535, b_cnt * d2 * d1), n_padded=row_s, k_padded=row_s,
                in_arena_off=0, out_arena_off=out_o, in_zp=izp, out_zp=izp,
                reserved0=TRANSPOSE_SUBOP_SWAP_MID, reserved3=aux_lo, reserved4=aux_hi,
            )
            p_hw = _build_single_layer_pkg(cfg_vit, d_hw, b"", arn_b, 0, x_str.nbytes, out_o, out_b, dt, dt)
            fb_c = cfg_pw if is_u8 else cfg_bs
            p_fb = _build_single_layer_pkg(fb_c, d_fb, b"", arn_b, 0, x_str.nbytes, out_o, out_b, dt, dt)

            _, a_emu = GoldenTileEmulator(p_hw, hw_config=cfg_vit).run(x_str, return_arena=True)
            _, a_chw = self._run_c_pkg(cfg_vit, p_hw, x_str, out_b, np_dt, return_arena=True)
            _, a_cfb = self._run_c_pkg(fb_c,    p_fb, x_str, out_b, np_dt, return_arena=True)

            r_emu = np.frombuffer(a_emu, dtype=np_dt, count=b_cnt * d2 * d1 * row_s, offset=out_o).reshape(b_cnt * d2 * d1, row_s)
            r_chw = np.frombuffer(a_chw, dtype=np_dt, count=b_cnt * d2 * d1 * row_s, offset=out_o).reshape(b_cnt * d2 * d1, row_s)
            r_cfb = np.frombuffer(a_cfb, dtype=np_dt, count=b_cnt * d2 * d1 * row_s, offset=out_o).reshape(b_cnt * d2 * d1, row_s)
            np.testing.assert_array_equal(r_emu[:, :ch], ref_sw, lbl)
            np.testing.assert_array_equal(r_chw[:, :ch], ref_sw, lbl)
            np.testing.assert_array_equal(r_cfb[:, :ch], ref_sw, lbl)
            np.testing.assert_array_equal(r_chw, r_emu, lbl)

            def _chk_swap(arn_xs: bytes, _o=out_o, _cnt=b_cnt * d2 * d1 * row_s, _dt=np_dt, _sh=(b_cnt * d2 * d1, row_s), _ch=ch, _exp=ref_sw.copy(), _l=lbl):
                got = np.frombuffer(arn_xs, dtype=_dt, count=_cnt, offset=_o).reshape(_sh)
                np.testing.assert_array_equal(got[:, :_ch], _exp, f"xsim SWAP_MID != Ref on {_l}")

            _enqueue_strided_pkg(lbl, p_hw, x_str, 0, _chk_swap)

        # ------------------------------------------------------------------------------------------
        # Part 1C: `NormReduceEngine` (`LAYERNORM`, `RMSNORM`, `ROW_SOFTMAX`) Full `c_valid` Sweep
        #   c_valid in (1, 7, 16, 31, 49, 50, 64, 128, 197, 384, 768, 2048),
        #   per_channel=0/1, INT8 & UINT8, active [0..c_valid) + deterministic `out_zp` tail [c_valid..row_bytes)!
        # ------------------------------------------------------------------------------------------
        c_valid_list = (1, 7, 16, 31, 49, 50, 64, 128, 197, 384, 768, 2048)
        for idx_w, c_val in enumerate(c_valid_list):
            row_b = align_up(c_val, 16)
            nrows = 2 if c_val == 2048 else 3
            for op_t in (OpType.LAYERNORM, OpType.RMSNORM, OpType.SOFTMAX):
                per_ch_opts = (0,) if op_t == OpType.SOFTMAX else (0, 1)
                for per_ch in per_ch_opts:
                    # Alternate INT8 and UINT8 across every width & explicitly test both on boundary widths (1, 7, 50, 197, 2048):
                    dt_opts = (
                        (DType.INT8, DType.UINT8)
                        if c_val in (1, 7, 50, 197, 2048)
                        else ((DType.UINT8,) if ((idx_w + per_ch) % 2 == 1) else (DType.INT8,))
                    )
                    for dt in dt_opts:
                        lbl   = f"norm[{OpType(op_t).name}_c{c_val}_r{nrows}_pc{per_ch}_{dt.name}]"
                        is_u8 = (dt == DType.UINT8)
                        np_dt = np.uint8 if is_u8 else np.int8
                        izp   = 123 if is_u8 else -11
                        ozp   = (0 if op_t == OpType.SOFTMAX else 134) if is_u8 else (-128 if op_t == OpType.SOFTMAX else 7)
                        cmin  = 0 if (is_u8 and op_t == OpType.SOFTMAX) else (4 if is_u8 else -124)
                        cmax  = 255 if (is_u8 and op_t == OpType.SOFTMAX) else (251 if is_u8 else 123)

                        # Fill input buffer with intentionally hostile non-`izp` tail garbage `[c_val..row_b)`
                        # to prove hardware strictly ignores `[c_val..row_b)` and overwrites output tail with `ozp`!
                        hostile_tail = 250 if is_u8 else 125
                        x_str = np.full((nrows, row_b), hostile_tail, dtype=np_dt)
                        if is_u8:
                            x_act = rng.integers(0, 256, size=(nrows, c_val), dtype=np.uint8)
                        else:
                            x_act = rng.integers(-128, 128, size=(nrows, c_val), dtype=np.int8)
                        # Row 0 on `c_val in (1, 50, 2048)` set to constant `izp` to stress exact zero-variance (`var=0`)!
                        if c_val in (1, 50, 2048):
                            x_act[0, :] = izp
                        x_str[:, :c_val] = x_act

                        if op_t == OpType.SOFTMAX:
                            in_sc, out_sc = 0.055, 1.0 / 256.0
                            sm_m, sm_r    = quantize_multiplier(in_sc * 32.0)
                            inv_q16       = int(round((1.0 / out_sc) * 65536.0))
                            epi_blob      = ChannelEpilogue(inv_q16, int(sm_m), int(sm_r), 0).pack()
                            ref_act       = eval_softmax_rows_from_params(
                                x_act, int(sm_m), int(sm_r), inv_q16, ozp, cmin, cmax, np_dt
                            )
                        else:
                            is_rms = (op_t == OpType.RMSNORM)
                            n_aff  = c_val if per_ch else 1
                            g_f    = rng.uniform(0.55, 1.65, size=(n_aff,)).astype(np.float32)
                            b_f    = None if is_rms else rng.uniform(-0.35, 0.35, size=(n_aff,)).astype(np.float32)
                            eps_q16, g_q16, b_q16 = compute_norm_epilogue_params(
                                0.042, 0.036, 1e-5, g_f, b_f, num_channels=n_aff
                            )
                            epi_blob = pack_norm_epilogue_records(eps_q16, g_q16, b_q16, per_channel=bool(per_ch), align=64)
                            if is_rms:
                                ref_act = eval_rmsnorm_rows_from_params(
                                    x_act, izp, eps_q16, g_q16, ozp, cmin, cmax, np_dt
                                )
                            else:
                                ref_act = eval_layernorm_rows_from_params(
                                    x_act, izp, eps_q16, g_q16, b_q16, ozp, cmin, cmax, np_dt
                                )

                        exp_full = np.full((nrows, row_b), ozp, dtype=np_dt)
                        exp_full[:, :c_val] = ref_act

                        in_b  = align_up(x_str.nbytes, 64)
                        out_o = align_up(in_b + 128, 64)
                        out_b = nrows * row_b
                        arn_b = align_up(out_o + out_b + 128, 64)

                        fl_n = LayerFlags.STRIDED_IN | LayerFlags.STRIDED_OUT
                        if per_ch:
                            fl_n |= LayerFlags.PER_CHANNEL_REQ
                        d_hw = LayerDesc(
                            op_type=int(op_t), in_dtype=int(dt), out_dtype=int(dt),
                            flags=int(fl_n | LayerFlags.HW_ACCELERATED),
                            in_h=1, in_w=nrows, in_c=c_val, out_h=1, out_w=nrows, out_c=c_val,
                            m_padded=nrows, n_padded=row_b, k_padded=row_b,
                            in_arena_off=0, out_arena_off=out_o, epilogue_pkg_off=0,
                            clamp_min=cmin, clamp_max=cmax, in_zp=izp, out_zp=ozp,
                        )
                        d_fb = LayerDesc(
                            op_type=int(op_t), in_dtype=int(dt), out_dtype=int(dt),
                            flags=int(fl_n),
                            in_h=1, in_w=nrows, in_c=c_val, out_h=1, out_w=nrows, out_c=c_val,
                            m_padded=nrows, n_padded=row_b, k_padded=row_b,
                            in_arena_off=0, out_arena_off=out_o, epilogue_pkg_off=0,
                            clamp_min=cmin, clamp_max=cmax, in_zp=izp, out_zp=ozp,
                        )
                        p_hw = _build_single_layer_pkg(cfg_vit, d_hw, epi_blob, arn_b, 0, x_str.nbytes, out_o, out_b, dt, dt)
                        fb_c = cfg_pw if is_u8 else cfg_bs
                        p_fb = _build_single_layer_pkg(fb_c, d_fb, epi_blob, arn_b, 0, x_str.nbytes, out_o, out_b, dt, dt)

                        _, a_emu = GoldenTileEmulator(p_hw, hw_config=cfg_vit).run(x_str, return_arena=True)
                        _, a_chw = self._run_c_pkg(cfg_vit, p_hw, x_str, out_b, np_dt, return_arena=True)
                        _, a_cfb = self._run_c_pkg(fb_c,    p_fb, x_str, out_b, np_dt, return_arena=True)

                        r_emu = np.frombuffer(a_emu, dtype=np_dt, count=nrows * row_b, offset=out_o).reshape(nrows, row_b)
                        r_chw = np.frombuffer(a_chw, dtype=np_dt, count=nrows * row_b, offset=out_o).reshape(nrows, row_b)
                        r_cfb = np.frombuffer(a_cfb, dtype=np_dt, count=nrows * row_b, offset=out_o).reshape(nrows, row_b)
                        # Verify BOTH active [0..c_val) AND deterministic `out_zp` tail [c_val..row_b)!
                        np.testing.assert_array_equal(r_emu, exp_full, f"Emulator != Ref+Tail on {lbl}")
                        np.testing.assert_array_equal(r_chw, exp_full, f"C(hal_sw) != Ref+Tail on {lbl}")
                        np.testing.assert_array_equal(r_cfb, exp_full, f"C(CPU fb) != Ref+Tail on {lbl}")

                        def _chk_norm(arn_xs: bytes, _o=out_o, _cnt=nrows * row_b, _dt=np_dt, _sh=(nrows, row_b), _exp=exp_full.copy(), _l=lbl):
                            got = np.frombuffer(arn_xs, dtype=_dt, count=_cnt, offset=_o).reshape(_sh)
                            np.testing.assert_array_equal(got, _exp, f"xsim NormReduce != Ref+Tail on {_l}")

                        _enqueue_strided_pkg(lbl, p_hw, x_str, 0, _chk_norm)

        # Flush final slab & run all queued xsim assertions!
        _reset_slab()
        self.assertGreater(total_xsim_jobs, 350)

        # ------------------------------------------------------------------------------------------
        # Part 1D: Back-to-Back Interleaved Sub-Engine Stress WITHOUT `soft_reset`
        #   Sequence on `VIT` (`0x07`):
        #     `GEMM -> BMM_DYN -> ROW_SOFTMAX -> DMA_2D_OP -> LAYERNORM -> SPATIAL2D -> RMSNORM -> TRANSPOSE_2D` (x2 rounds!)
        #   Sequence on `CORE_BASE+TRANSFORMER` (`0x04`):
        #     Hardware gate checks + `GEMM -> BMM_DYN -> ROW_SOFTMAX -> LAYERNORM -> RMSNORM -> TRANSPOSE_2D` (x2 rounds!)
        # ------------------------------------------------------------------------------------------
        mem_i = bytearray(b"\x3C" * 0x10000)
        x0    = rng.integers(-90, 90, size=(16, 16), dtype=np.int8)
        w_gm  = rng.integers(-40, 40, size=(16, 16), dtype=np.int8)
        w_gm_p, _, _ = pack_weights_nhwc_to_tiles(w_gm, 16, 16, 8)
        dyn_b = rng.integers(-80, 80, size=(16, 16), dtype=np.int8)
        w_dw  = rng.integers(-35, 35, size=(16, 9),  dtype=np.int8)
        w_dw_p, _ = pack_depthwise_weights_to_tiles(w_dw, 3, 3, 16)

        m_q, r_q = quantize_multiplier(0.015)
        sm_m, sm_r = quantize_multiplier(0.06 * 32.0)
        sm_inv = int(round(256.0 * 65536.0))
        eps_q, g_q, b_q = compute_norm_epilogue_params(
            0.04, 0.04, 1e-5, rng.uniform(0.7, 1.4, 16), rng.uniform(-0.2, 0.2, 16), num_channels=16
        )
        epi_gm_b  = b"".join(ChannelEpilogue(c * 7, int(m_q), int(r_q), 0).pack() for c in range(16))
        epi_bmm_b = ChannelEpilogue(0, int(m_q), int(r_q), 0).pack().ljust(64, b"\x00")
        epi_sm_b  = ChannelEpilogue(sm_inv, int(sm_m), int(sm_r), 0).pack().ljust(64, b"\x00")
        epi_ln_b  = pack_norm_epilogue_records(eps_q, g_q, b_q,  per_channel=True, align=64)
        epi_rm_b  = pack_norm_epilogue_records(eps_q, g_q, None, per_channel=True, align=64)

        mem_i[0x0400:0x0400 + x0.nbytes]     = x0.tobytes()
        mem_i[0x0800:0x0800 + w_gm_p.nbytes] = w_gm_p.tobytes()
        mem_i[0x0C00:0x0C00 + dyn_b.nbytes]  = dyn_b.tobytes()
        mem_i[0x1000:0x1000 + w_dw_p.nbytes] = w_dw_p.tobytes()
        mem_i[0x1400:0x1400 + len(epi_gm_b)] = epi_gm_b
        mem_i[0x1600:0x1600 + len(epi_bmm_b)] = epi_bmm_b
        mem_i[0x1800:0x1800 + len(epi_sm_b)] = epi_sm_b
        mem_i[0x1A00:0x1A00 + len(epi_ln_b)] = epi_ln_b
        mem_i[0x1E00:0x1E00 + len(epi_rm_b)] = epi_rm_b

        qw_i8 = pack_quant_word(0, -128, 127)
        qw_sm = pack_quant_word(-128, -128, 127)

        vit_interleaved_jobs: list[tuple[int, ...]] = []
        for rnd in range(2):
            b_off   = 0x3000 + rnd * 0x3000
            src_in  = 0x0400 if rnd == 0 else (0x3000 + 0x1C00)
            vit_interleaved_jobs.extend([
                # 1. GEMM: `[16, 16] -> b_off + 0x0000`
                (pack_flags_word(per_channel=1, op_mode=HWOpMode.GEMM),
                 src_in, 0x0800, 0x1400, b_off + 0x0000, 16, 16, 16, qw_i8, 0, 0, 0, 0, 0, 0),
                # 2. BMM_DYN (`transB=1`): `-> b_off + 0x0400`
                (pack_flags_word(per_channel=0, op_mode=HWOpMode.BMM_DYN, modifier_flag=1),
                 b_off + 0x0000, 0, 0x1600, b_off + 0x0400, 16, 16, 16, qw_i8, 0x0C00, 16, 0, 0, 0, 0),
                # 3. ROW_SOFTMAX: `-> b_off + 0x0800`
                (pack_flags_word(per_channel=0, op_mode=HWOpMode.ROW_SOFTMAX),
                 b_off + 0x0400, 0, 0x1800, b_off + 0x0800, 16, 16, 16, qw_sm, 0, 0, (16 << 16) | 16, 0, 0, 0),
                # 4. DMA_2D_OP (`COPY_2D`): `-> b_off + 0x0C00`
                (pack_flags_word(per_channel=0, op_mode=HWOpMode.DMA_2D_OP),
                 b_off + 0x0800, 0, 0, b_off + 0x0C00, 16, 16, 16, 0, 0, 0, 16, int(DMAOpSubMode.COPY_2D), 0, 0),
                # 5. LAYERNORM: `-> b_off + 0x1000`
                (pack_flags_word(per_channel=1, op_mode=HWOpMode.LAYERNORM),
                 b_off + 0x0C00, 0, 0x1A00, b_off + 0x1000, 16, 16, 16, qw_i8, 0, 0, (16 << 16) | 16, 0, 0, 0),
                # 6. SPATIAL2D (`DW_CONV` 3x3 pad=1 on `4x4x16` = 16 pixels): `-> b_off + 0x1400`
                (pack_flags_word(per_channel=1, op_mode=HWOpMode.DW_CONV),
                 b_off + 0x1000, 0x1000, 0x1400, b_off + 0x1400, 16, 16, 16, qw_i8, 0, 0,
                 (4 << 16) | 4, _pack_win_cfg(3, 3, 1, 1, 1, 1), _pack_pad_zp(1, 1, 0), (4 << 16) | 0),
                # 7. RMSNORM: `-> b_off + 0x1800`
                (pack_flags_word(per_channel=1, op_mode=HWOpMode.RMSNORM),
                 b_off + 0x1400, 0, 0x1E00, b_off + 0x1800, 16, 16, 16, qw_i8, 0, 0, (16 << 16) | 16, 0, 0, 0),
                # 8. TRANSPOSE_2D (`MAT2D`): `-> b_off + 0x1C00`
                (pack_flags_word(per_channel=0, op_mode=HWOpMode.TRANSPOSE_2D),
                 b_off + 0x1800, 0, 0, b_off + 0x1C00, 16, 16, 16, 0, 0, 0, 0, 0, 0, 0),
            ])

        core_tf_jobs: list[tuple[int, ...]] = []
        for rnd in range(2):
            b_off  = 0x9000 + rnd * 0x2400
            src_in = 0x0400 if rnd == 0 else (0x9000 + 0x1400)
            core_tf_jobs.extend([
                (pack_flags_word(per_channel=1, op_mode=HWOpMode.GEMM),
                 src_in, 0x0800, 0x1400, b_off + 0x0000, 16, 16, 16, qw_i8, 0, 0, 0, 0, 0, 0),
                (pack_flags_word(per_channel=0, op_mode=HWOpMode.BMM_DYN, modifier_flag=1),
                 b_off + 0x0000, 0, 0x1600, b_off + 0x0400, 16, 16, 16, qw_i8, 0x0C00, 16, 0, 0, 0, 0),
                (pack_flags_word(per_channel=0, op_mode=HWOpMode.ROW_SOFTMAX),
                 b_off + 0x0400, 0, 0x1800, b_off + 0x0800, 16, 16, 16, qw_sm, 0, 0, (16 << 16) | 16, 0, 0, 0),
                (pack_flags_word(per_channel=1, op_mode=HWOpMode.LAYERNORM),
                 b_off + 0x0800, 0, 0x1A00, b_off + 0x0C00, 16, 16, 16, qw_i8, 0, 0, (16 << 16) | 16, 0, 0, 0),
                (pack_flags_word(per_channel=1, op_mode=HWOpMode.RMSNORM),
                 b_off + 0x0C00, 0, 0x1E00, b_off + 0x1000, 16, 16, 16, qw_i8, 0, 0, (16 << 16) | 16, 0, 0, 0),
                (pack_flags_word(per_channel=0, op_mode=HWOpMode.TRANSPOSE_2D),
                 b_off + 0x1000, 0, 0, b_off + 0x1400, 16, 16, 16, 0, 0, 0, 0, 0, 0, 0),
            ])

        def _check_interleaved_against_sw(runner: _XSimBatchRunner, cfg_run: HardwareConfig, job_list: list, gates: bool):
            xs_mem = runner.run_jobs(mem_i, job_list, seed=0x77AA2026, run_gates=gates)
            sw_mem = AlignedBuffer(len(mem_i), bytes(mem_i))
            self._set_sw_caps(cfg_run)
            b = sw_mem.addr
            for jb in job_list:
                fl, ib, wb, eb, ob, ins, outs, kl, qt, i2b, i2s, sp, wn, pd, tc = jb
                op_m = (fl >> 3) & 0x1F
                has_w   = op_m in (int(HWOpMode.GEMM), int(HWOpMode.DW_CONV))
                has_epi = op_m in (
                    int(HWOpMode.GEMM), int(HWOpMode.DW_CONV), int(HWOpMode.BMM_DYN),
                    int(HWOpMode.LAYERNORM), int(HWOpMode.RMSNORM), int(HWOpMode.ROW_SOFTMAX),
                )
                has_in2 = (op_m == int(HWOpMode.BMM_DYN))
                td = CTileDesc(
                    in_base=b + ib, weight_base=(b + wb) if has_w else None,
                    epi_base=(b + eb) if has_epi else None, out_base=b + ob,
                    in2_base=(b + i2b) if has_in2 else None, lut_base=None,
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
            self.assertEqual(
                bytes(xs_mem[:len(mem_i)]),
                sw_mem.read_bytes(len(mem_i), 0),
                f"Interleaved Vivado xsim ({runner.tag}) != C(hal_sw)!",
            )

        _check_interleaved_against_sw(vit_runner,     cfg_vit,            vit_interleaved_jobs, gates=False)
        _check_interleaved_against_sw(core_tf_runner, core_tf_runner.cfg, core_tf_jobs,         gates=True)

    # ----------------------------------------------------------------------------------------------
    # Test 2 — Migen RTL Random AXI-Stream Backpressure & Protocol Torture (`64`, `128`, `256`-bit)
    # ----------------------------------------------------------------------------------------------
    def test_02_migen_rtl_axi_backpressure_and_protocol_torture(self):
        """Torture `TileEngine` (`SEQ_TF` & `VIT`) under 55% random DMA stalls + `fifo_depth=4` across `dma_bus_width=(64, 128, 256)`."""
        bus_geoms = [
            # (dma_bus_width, tile_m, tile_n, tile_k, simd_k, lanes_n)
            ( 64,  8,  8,  8, 4, 4),
            (128, 16, 16, 16, 8, 8),
            (256, 32, 32, 32, 8, 8),
        ]

        for dw, tm, tn, tk, sk, ln in bus_geoms:
            dma_bytes = dw // 8
            for feat in ("SEQ_TF", "VIT"):
                with self.subTest(dma_bus_width=dw, features=feat):
                    rng = np.random.default_rng(9000 + dw * 7 + (1 if feat == "VIT" else 0))
                    cfg = HardwareConfig(
                        tile_m=tm, tile_n=tn, tile_k=tk, simd_k=sk, lanes_n=ln,
                        dma_bus_width=dw, features=feat,
                    )
                    self._set_sw_caps(cfg)

                    mem_len  = 0x20000
                    mem_rtl  = bytearray(b"\x55" * mem_len)
                    lut_data = bytes(((255 - i) ^ 0x69) & 0xFF for i in range(256))
                    mem_rtl[0x0100:0x0200] = lut_data

                    # 1) Multi-chunk `BMM_DYN` (`transB=0`, `INT8` asym, 2 K-chunks: `accum_init=1,out=0` -> `init=0,out=1`):
                    m_v0, n_v0 = 3, tn - 3
                    k_tot0     = 2 * tk
                    k_val0     = tk + (tk - 3)  # partial K on chunk 1!
                    a0 = rng.integers(-110, 110, size=(m_v0, k_tot0), dtype=np.int8)
                    b0 = rng.integers(-110, 110, size=(k_tot0, tn),   dtype=np.int8)
                    zpa0, zpb0, ozp0 = -13, 21, -5
                    m_b0, r_b0 = quantize_multiplier(0.014)
                    epi_b0 = ChannelEpilogue(k_tot0 * zpa0 * zpb0 + 37, int(m_b0), int(r_b0), 0).pack().ljust(64, b"\x00")
                    mem_rtl[0x0400:0x0400 + a0.nbytes]    = a0.tobytes()
                    mem_rtl[0x1400:0x1400 + b0.nbytes]    = b0.tobytes()
                    mem_rtl[0x2400:0x2400 + len(epi_b0)]  = epi_b0

                    # 2) `BMM_DYN` (`transB=1`, `UINT8` asym + `per_channel=1` + `FUSED_LUT=1`, partial M/N/K):
                    m_v1, n_v1, k_v1 = 3, tn - 2, tk - 2
                    a1 = rng.integers(0, 256, size=(m_v1, tk), dtype=np.uint8)
                    b1 = rng.integers(0, 256, size=(n_v1, tk), dtype=np.uint8)
                    zpa1, zpb1, ozp1 = 117, 143, 128
                    za1_s = int(np.uint8(zpa1 ^ 0x80).view(np.int8))
                    zb1_s = int(np.uint8(zpb1 ^ 0x80).view(np.int8))
                    m_b1, r_b1 = quantize_multiplier(rng.uniform(0.008, 0.024, size=(tn,)))
                    rb_b1 = rng.integers(-120, 121, size=(tn,), dtype=np.int32)
                    epi_b1 = b"".join(
                        ChannelEpilogue(int(rb_b1[c]) + tk * za1_s * zb1_s, int(m_b1[c]), int(r_b1[c]), 0).pack()
                        for c in range(tn)
                    )
                    mem_rtl[0x2800:0x2800 + a1.nbytes]   = a1.tobytes()
                    mem_rtl[0x3000:0x3000 + b1.nbytes]   = b1.tobytes()
                    mem_rtl[0x3800:0x3800 + len(epi_b1)] = epi_b1

                    # 3) `TRANSPOSE_2D` (`MAT2D`, `n_tr = 5 > fifo_depth = 4` so write FIFO fills under backpressure!):
                    m_tr, n_tr = min(tm - 1, 5), min(tn - 1, 6)
                    x_tr = rng.integers(-128, 128, size=(m_tr, tn), dtype=np.int8)
                    mem_rtl[0x4000:0x4000 + x_tr.nbytes] = x_tr.tobytes()

                    # 4) `DMA_2D_OP` (`COPY_2D`, `num_rows=6 > fifo_depth=4` strided `SWAP_MID`-style copy):
                    x_cp = rng.integers(0, 256, size=(6, 2 * dma_bytes), dtype=np.uint8)
                    mem_rtl[0x4800:0x4800 + x_cp.nbytes] = x_cp.tobytes()

                    # 5) `ROW_SOFTMAX`, `LAYERNORM` (`UINT8`, `per_channel=1`), `RMSNORM` (`INT8`, `per_channel=0`):
                    row_n_b = dma_bytes if dw == 256 else (2 * dma_bytes)
                    c_val_n = 5 if dw == 256 else (row_n_b - 3)
                    nrows_n = 1 if dw == 256 else 2
                    x_sm  = rng.integers(-128, 128, size=(nrows_n, row_n_b), dtype=np.int8)
                    x_ln  = rng.integers(0,    256, size=(nrows_n, row_n_b), dtype=np.uint8)
                    x_rm  = rng.integers(-128, 128, size=(nrows_n, row_n_b), dtype=np.int8)
                    sm_m, sm_r = quantize_multiplier(0.065 * 32.0)
                    epi_sm = ChannelEpilogue(int(round(256.0 * 65536.0)), int(sm_m), int(sm_r), 0).pack().ljust(64, b"\x00")
                    eps_n, g_ln, b_ln = compute_norm_epilogue_params(
                        0.04, 0.035, 1e-5, rng.uniform(0.6, 1.5, c_val_n), rng.uniform(-0.25, 0.25, c_val_n), num_channels=c_val_n
                    )
                    _, g_rm, _ = compute_norm_epilogue_params(
                        0.04, 0.04, 1e-5, np.array([1.25], dtype=np.float32), None, num_channels=1
                    )
                    epi_ln = pack_norm_epilogue_records(eps_n, g_ln, b_ln, per_channel=True,  align=64)
                    epi_rm = pack_norm_epilogue_records(eps_n, g_rm, None, per_channel=False, align=64)

                    mem_rtl[0x5000:0x5000 + x_sm.nbytes]   = x_sm.tobytes()
                    mem_rtl[0x5400:0x5400 + x_ln.nbytes]   = x_ln.tobytes()
                    mem_rtl[0x5800:0x5800 + x_rm.nbytes]   = x_rm.tobytes()
                    mem_rtl[0x5C00:0x5C00 + len(epi_sm)]   = epi_sm
                    mem_rtl[0x6000:0x6000 + len(epi_ln)]   = epi_ln
                    mem_rtl[0x6800:0x6800 + len(epi_rm)]   = epi_rm

                    jobs = [
                        # Chunk 0 (`accum_init=1, accum_out=0`) + Chunk 1 (`accum_init=0, accum_out=1`)
                        ("bmm_c0", None, 0, dict(
                            op_mode=HWOpMode.BMM_DYN, accum_init=1, accum_out=0, per_channel=0, modifier_flag=0,
                            in_b=0x0400, in2_b=0x1400, epi_b=0x2400, out_b=0x9000,
                            in_s=k_tot0, in2_s=tn, out_s=tn, k_len=tk, m_valid=m_v0,
                            in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                            out_zp=ozp0, cmin=-128, cmax=127,
                            sp_cfg=0, pad_zp=((zpb0 & 0xFF) << 8) | (zpa0 & 0xFF), tcoord=n_v0,
                        )),
                        ("bmm_c1", 0x9000, m_v0 * tn, dict(
                            op_mode=HWOpMode.BMM_DYN, accum_init=0, accum_out=1, per_channel=0, modifier_flag=0,
                            in_b=0x0400 + tk, in2_b=0x1400 + tk * tn, epi_b=0x2400, out_b=0x9000,
                            in_s=k_tot0, in2_s=tn, out_s=tn, k_len=tk, m_valid=m_v0,
                            in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                            out_zp=ozp0, cmin=-128, cmax=127,
                            sp_cfg=k_val0 - tk, pad_zp=((zpb0 & 0xFF) << 8) | (zpa0 & 0xFF), tcoord=n_v0,
                        )),
                        ("bmm_u8_tb1_lut", 0x9800, m_v1 * tn, dict(
                            op_mode=HWOpMode.BMM_DYN, accum_init=1, accum_out=1, per_channel=1, modifier_flag=1, fused_lut=1,
                            in_b=0x2800, in2_b=0x3000, w_b=0x0100, lut_b=0x0100, epi_b=0x3800, out_b=0x9800,
                            in_s=tk, in2_s=tk, out_s=tn, k_len=tk, m_valid=m_v1,
                            in_dt=DType.UINT8, w_dt=DType.UINT8, out_dt=DType.UINT8,
                            out_zp=ozp1, cmin=4, cmax=251,
                            sp_cfg=k_v1, pad_zp=((zpb1 & 0xFF) << 8) | (zpa1 & 0xFF), tcoord=n_v1,
                        )),
                        ("transpose_mat2d", 0xA000, n_tr * tm, dict(
                            op_mode=HWOpMode.TRANSPOSE_2D,
                            in_b=0x4000, out_b=0xA000, in_s=tn, out_s=tm, k_len=tn, m_valid=m_tr,
                            in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                            out_zp=0, cmin=-128, cmax=127, sp_cfg=0, pad_zp=(-6) & 0xFF, tcoord=n_tr,
                        )),
                        ("dma_copy2d", 0xA800, 6 * dma_bytes, dict(
                            op_mode=HWOpMode.DMA_2D_OP,
                            in_b=0x4800, out_b=0xA800, in_s=2 * dma_bytes, out_s=dma_bytes, k_len=dma_bytes,
                            in_dt=DType.UINT8, w_dt=DType.INT8, out_dt=DType.UINT8,
                            out_zp=0, cmin=0, cmax=255, sp_cfg=6, win_cfg=int(DMAOpSubMode.COPY_2D), pad_zp=0, tcoord=0,
                        )),
                        ("row_softmax", 0xB000, nrows_n * row_n_b, dict(
                            op_mode=HWOpMode.ROW_SOFTMAX, per_channel=0,
                            in_b=0x5000, epi_b=0x5C00, out_b=0xB000, in_s=row_n_b, out_s=row_n_b, k_len=row_n_b,
                            in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                            out_zp=-128, cmin=-128, cmax=127, sp_cfg=(c_val_n << 16) | nrows_n, pad_zp=0, tcoord=0,
                        )),
                        ("layernorm_u8", 0xB400, nrows_n * row_n_b, dict(
                            op_mode=HWOpMode.LAYERNORM, per_channel=1,
                            in_b=0x5400, epi_b=0x6000, out_b=0xB400, in_s=row_n_b, out_s=row_n_b, k_len=row_n_b,
                            in_dt=DType.UINT8, w_dt=DType.INT8, out_dt=DType.UINT8,
                            out_zp=129, cmin=2, cmax=253, sp_cfg=(c_val_n << 16) | nrows_n, pad_zp=124, tcoord=0,
                        )),
                        ("rmsnorm_i8_bcast", 0xB800, nrows_n * row_n_b, dict(
                            op_mode=HWOpMode.RMSNORM, per_channel=0,
                            in_b=0x5800, epi_b=0x6800, out_b=0xB800, in_s=row_n_b, out_s=row_n_b, k_len=row_n_b,
                            in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                            out_zp=-3, cmin=-125, cmax=125, sp_cfg=(c_val_n << 16) | nrows_n, pad_zp=(-5) & 0xFF, tcoord=0,
                        )),
                    ]

                    if feat == "VIT":
                        # Also interleave `SPATIAL2D` (`DW_CONV` + `MAXPOOL` with `m_valid=5 > fifo_depth=4` + `spatial_im2col`)!
                        x_sp = rng.integers(-120, 120, size=(2, 3, tk), dtype=np.int8)
                        w_dw = rng.integers(-35, 35, size=(tn, 2), dtype=np.int8)
                        w_dw_p, _ = pack_depthwise_weights_to_tiles(w_dw, 1, 2, tn)
                        w_im = rng.integers(-30, 30, size=(tn, 2 * tk), dtype=np.int8)
                        w_im_p, _, kpad_im = pack_spatial_im2col_weights_to_tiles(w_im, 1, 2, tk, tn, tk, sk)
                        epi_sp = b"".join(ChannelEpilogue(c * 5, int(m_b0), int(r_b0), 0).pack() for c in range(tn))
                        mem_rtl[0x7000:0x7000 + x_sp.nbytes]   = x_sp.tobytes()
                        mem_rtl[0x7400:0x7400 + w_dw_p.nbytes] = w_dw_p.tobytes()
                        mem_rtl[0x7800:0x7800 + w_im_p.nbytes] = w_im_p.tobytes()
                        mem_rtl[0x8800:0x8800 + len(epi_sp)]   = epi_sp

                        jobs.append(("vit_dwconv", 0xBC00, 2 * tn, dict(
                            op_mode=HWOpMode.DW_CONV, per_channel=1,
                            in_b=0x7000, w_b=0x7400, epi_b=0x8800, out_b=0xBC00,
                            in_s=tn, out_s=tn, k_len=tn, m_valid=2,
                            in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                            out_zp=0, cmin=-128, cmax=127,
                            sp_cfg=(2 << 16) | 3, win_cfg=_pack_win_cfg(1, 2, 1, 1, 1, 1),
                            pad_zp=_pack_pad_zp(0, 0, 0), tcoord=(2 << 16) | 0,
                        )))
                        jobs.append(("vit_maxpool", 0xC000, 5 * tn, dict(
                            op_mode=HWOpMode.MAXPOOL, per_channel=0,
                            in_b=0x7000, out_b=0xC000, in_s=tn, out_s=tn, k_len=tn, m_valid=5,
                            in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                            out_zp=0, cmin=-120, cmax=120,
                            sp_cfg=(2 << 16) | 3, win_cfg=_pack_win_cfg(1, 2, 1, 1, 1, 1, SPATIAL_AUX_POOL_BYPASS),
                            pad_zp=_pack_pad_zp(0, 1, -128), tcoord=(3 << 16) | 0,
                        )))
                        jobs.append(("vit_sp_im2col", 0xC800, 2 * tn, dict(
                            op_mode=HWOpMode.GEMM, spatial_im2col=1, per_channel=1,
                            in_b=0x7000, w_b=0x7800, epi_b=0x8800, out_b=0xC800,
                            in_s=tk, out_s=tn, k_len=kpad_im, m_valid=2,
                            in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8,
                            out_zp=0, cmin=-128, cmax=127,
                            sp_cfg=(2 << 16) | 3, win_cfg=_pack_win_cfg(1, 2, 1, 1, 1, 1),
                            pad_zp=_pack_pad_zp(0, 0, 0), tcoord=(2 << 16) | 0, in2_b=1,
                        )))

                    mem_sw = AlignedBuffer(mem_len, bytes(mem_rtl))

                    word_shift = {64: 3, 128: 4, 256: 5}[dw]
                    addr_w     = 17 - word_shift
                    rd_p = LiteDRAMNativePort("read",  address_width=addr_w, data_width=dw)
                    wr_p = LiteDRAMNativePort("write", address_width=addr_w, data_width=dw)
                    dut  = _EngineWithDMA(cfg, rd_port=rd_p, wr_port=wr_p, fifo_depth=4)
                    eng  = dut.engine

                    @passive
                    def dram_55_stall_torture(
                        _rd_p=rd_p, _wr_p=wr_p, _mem=mem_rtl, _db=dma_bytes, _seed=7000 + dw
                    ):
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

                    def tb_torture(_eng=eng, _jobs=jobs):
                        nonlocal observed_stalls
                        # Intentionally NO soft_reset between jobs!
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
                            yield _eng.flags.fields.asym_w_zp.eq(0)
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
                            for _ in range(180000):
                                if (yield _eng.status.fields.done) and not (yield _eng.status.fields.busy):
                                    break
                                yield
                            self.assertEqual((yield _eng.status.fields.done),    1, f"{feat} dw={dw} {lbl}")
                            self.assertEqual((yield _eng.status.fields.dma_err), 0, f"{feat} dw={dw} {lbl}")
                            self.assertEqual((yield _eng.status.fields.cfg_err), 0, f"{feat} dw={dw} {lbl}")
                            observed_stalls += (yield _eng.perf_stall_cycles.status)

                    run_simulation(
                        dut,
                        [
                            tb_torture(),
                            dram_55_stall_torture(),
                            make_axi_stream_protocol_monitor(eng),
                        ],
                    )
                    self.assertGreater(observed_stalls, 25, f"Expected active stall cycles on dw={dw} {feat}")

                    # Compare Migen RTL 0-ULP against C `litexnn_hal_sw` across every single output region!
                    b = mem_sw.addr
                    for lbl, out_off, out_len, kw in jobs:
                        sp_im2col = kw.get("spatial_im2col", 0)
                        td = CTileDesc(
                            in_base        = b + kw["in_b"],
                            weight_base    = (b + kw["w_b"]) if "w_b" in kw else None,
                            epi_base       = (b + kw["epi_b"]) if "epi_b" in kw else None,
                            out_base       = b + kw["out_b"],
                            in2_base       = None if sp_im2col else ((b + kw["in2_b"]) if "in2_b" in kw else None),
                            lut_base       = (b + kw["lut_b"]) if "lut_b" in kw else None,
                            in_row_stride  = kw["in_s"],
                            out_row_stride = kw["out_s"],
                            in2_stride     = kw.get("in2_s", 0),
                            k_len          = kw["k_len"],
                            spatial_cfg    = kw["sp_cfg"],
                            window_cfg     = kw.get("win_cfg", 0),
                            pad_zp_cfg     = kw["pad_zp"],
                            op_mode        = int(kw["op_mode"]),
                            accum_init     = kw.get("accum_init", 1),
                            accum_out      = kw.get("accum_out", 1),
                            per_channel    = kw.get("per_channel", 0),
                            in_dtype       = int(kw["in_dt"]),
                            w_dtype        = int(kw["w_dt"]),
                            out_dtype      = int(kw["out_dt"]),
                            fused_lut      = kw.get("fused_lut", 0),
                            modifier_flag  = kw.get("modifier_flag", 0),
                            spatial_im2col = sp_im2col,
                            out_zp         = ctypes.c_int8(kw["out_zp"] & 0xFF).value,
                            clamp_min      = ctypes.c_int8(kw["cmin"] & 0xFF).value,
                            clamp_max      = ctypes.c_int8(kw["cmax"] & 0xFF).value,
                            m_valid        = kw.get("m_valid", 0),
                            tile_coord     = kw["tcoord"],
                            in2_raw_u32    = kw.get("in2_b", 0) if sp_im2col else 0,
                        )
                        self.assertEqual(self.lib.litexnn_hal_run_tile(0, ctypes.byref(td), None, None), LITEXNN_OK, lbl)
                        if out_off is not None:
                            self.assertEqual(
                                bytes(mem_rtl[out_off:out_off + out_len]),
                                mem_sw.read_bytes(out_len, out_off),
                                f"Migen RTL != C(hal_sw) on dw={dw} {feat} {lbl}",
                            )

    # ----------------------------------------------------------------------------------------------
    # Shared 4-Way E2E Model Verifier (5 Distributions x IR == Emu == C(HW) == C(Fallback) == xsim)
    # ----------------------------------------------------------------------------------------------
    def _verify_e2e_architecture_5_dists(
        self,
        arch_tag: str,
        qdq_path: Path,
        input_name: str,
        in_shape: tuple[int, ...],
        is_image_nchw: bool,
        cfg_hw: HardwareConfig,
        cfg_fallback: HardwareConfig,
        cfg_reject: HardwareConfig,
        seed: int,
        max_k_chunk_xsim: int = 0,
    ):
        comp_hw = compile_onnx_to_package(str(qdq_path), hw_config=cfg_hw)
        comp_fb = compile_onnx_to_package(str(qdq_path), hw_config=cfg_fallback)

        # Verify `cfg_reject` (`CNN = 0x03`, etc.) rejects `comp_hw.pkg_bytes` with `LITEXNN_ERR_HW_CAPS_MISMATCH`:
        hw_buf  = AlignedBuffer(len(comp_hw.pkg_bytes), comp_hw.pkg_bytes)
        arn_buf = AlignedBuffer(max(comp_hw.header.arena_bytes, comp_fb.header.arena_bytes))
        self._set_sw_caps(cfg_reject)
        ctx_bad = CContext()
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx_bad), hw_buf.addr, len(comp_hw.pkg_bytes), arn_buf.addr, arn_buf.size),
            LITEXNN_ERR_HW_CAPS_MISMATCH,
            f"{arch_tag}: expected HW_CAPS_MISMATCH on {cfg_reject.features_expr}",
        )
        with self.assertRaises(ValueError):
            GoldenTileEmulator(comp_hw.pkg_bytes, hw_config=cfg_reject)

        emu_hw = GoldenTileEmulator(comp_hw.pkg_bytes, hw_config=cfg_hw)
        emu_fb = GoldenTileEmulator(comp_fb.pkg_bytes, hw_config=cfg_fallback)

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(str(qdq_path), sess_options=so, providers=["CPUExecutionProvider"])

        xsim_runner = self._get_xsim_vit_runner()
        self.assertTrue(xsim_runner.available, "Vivado xsim must be available.")

        out_np_dt  = np.uint8 if comp_hw.graph_ir.output_dtype == DType.UINT8 else np.int8
        out_nbytes = comp_hw.header.output_bytes
        dists = generate_phase3_5_distributions(
            in_shape, comp_hw.graph_ir.input_scale, comp_hw.graph_ir.input_zp, comp_hw.graph_ir.input_dtype, seed=seed
        )
        self.assertEqual([d[0] for d in dists], ["uniform", "gaussian", "boundary", "sparse", "checkerboard"])

        for d_idx, (d_name, x_fp) in enumerate(dists):
            fp_ir, ir_env = evaluate_graph_ir(comp_hw.graph_ir, x_fp, return_intermediates=True)
            ir_q = ir_env[comp_hw.graph_ir.output_name].reshape(-1)
            if is_image_nchw:
                q_in = quantize_input_nchw_to_nhwc(
                    x_fp, comp_hw.graph_ir.input_scale, comp_hw.graph_ir.input_zp, comp_hw.graph_ir.input_dtype
                )
            else:
                q_in = quantize_input_sequence(
                    x_fp, comp_hw.graph_ir.input_scale, comp_hw.graph_ir.input_zp, comp_hw.graph_ir.input_dtype
                )

            u3_hw = emu_hw.run(q_in).reshape(-1)
            u3_fb = emu_fb.run(q_in).reshape(-1)
            c_hw  = self._run_c_pkg(cfg_hw,       comp_hw.pkg_bytes, q_in, out_nbytes, out_np_dt, max_k_chunk=max_k_chunk_xsim).reshape(-1)
            c_fb  = self._run_c_pkg(cfg_fallback, comp_fb.pkg_bytes, q_in, out_nbytes, out_np_dt).reshape(-1)
            xs_q, n_tiles = _run_full_pkg_on_vivado_xsim(
                self.xsim_lib, xsim_runner, comp_hw.pkg_bytes, q_in, out_nbytes, out_np_dt,
                seed=(seed << 4) ^ d_idx, caps_cfg=cfg_hw, max_k_chunk=max_k_chunk_xsim,
            )

            self.assertGreater(n_tiles, 15, f"{arch_tag} [{d_name}] expected >15 HW tile dispatches")
            np.testing.assert_array_equal(u3_hw, ir_q, f"{arch_tag} [{d_name}]: Emulator(HW) != IR")
            np.testing.assert_array_equal(u3_fb, ir_q, f"{arch_tag} [{d_name}]: Emulator(Fallback) != IR")
            np.testing.assert_array_equal(c_hw,  ir_q, f"{arch_tag} [{d_name}]: C(HW) != IR")
            np.testing.assert_array_equal(c_fb,  ir_q, f"{arch_tag} [{d_name}]: C(Fallback) != IR")
            np.testing.assert_array_equal(xs_q,  ir_q, f"{arch_tag} [{d_name}]: Vivado xsim != IR")

            if d_name in ("uniform", "gaussian", "checkerboard"):
                ort_fp = sess.run(None, {input_name: x_fp})[0]
                self.assertGreater(_cosine_similarity(fp_ir, ort_fp), 0.975, f"{arch_tag} [{d_name}] ORT cosine")

        return comp_hw, comp_fb

    # ----------------------------------------------------------------------------------------------
    # Test 3 (Arch 1) — 2-Layer BERT/GPT Sequence Transformer (`hd=16` AND non-16-aligned `hd=12`!)
    # ----------------------------------------------------------------------------------------------
    def test_03_arch1_2layer_bert_gpt_encoder_aligned_and_unaligned_headdim(self):
        """Arch 1 (`SEQ_TF=0x05`): 2-Layer Encoder (`S=37`, native `LayerNorm`, `Erf`-GELU) with BOTH `hd=16` (`D=48,H=3`) & `hd=12` (`D=36,H=3`)."""
        seq_len  = 37
        cfg_seq  = HardwareConfig(features="SEQ_TF")
        cfg_base = HardwareConfig(features="CORE_BASE")
        cfg_cnn  = HardwareConfig(features="CNN")

        for embed_dim, num_heads, mlp_dim in [(48, 3, 96), (36, 3, 72)]:
            head_dim = embed_dim // num_heads
            with self.subTest(embed_dim=embed_dim, head_dim=head_dim):
                rng          = np.random.default_rng(3100 + embed_dim)
                nodes, inits = [], []
                cur          = "x"
                for blk in range(2):
                    g1, b1 = f"b{blk}_ln1_g", f"b{blk}_ln1_b"
                    g2, b2 = f"b{blk}_ln2_g", f"b{blk}_ln2_b"
                    inits.extend([
                        numpy_helper.from_array((0.9 + 0.2 * rng.random((embed_dim,))).astype(np.float32), g1),
                        numpy_helper.from_array((rng.standard_normal((embed_dim,)) * 0.03).astype(np.float32), b1),
                        numpy_helper.from_array((0.9 + 0.2 * rng.random((embed_dim,))).astype(np.float32), g2),
                        numpy_helper.from_array((rng.standard_normal((embed_dim,)) * 0.03).astype(np.float32), b2),
                        numpy_helper.from_array((rng.standard_normal((embed_dim, mlp_dim)) * 0.16).astype(np.float32), f"b{blk}_w1"),
                        numpy_helper.from_array((rng.standard_normal((mlp_dim,)) * 0.03).astype(np.float32), f"b{blk}_b1"),
                        numpy_helper.from_array((rng.standard_normal((mlp_dim, embed_dim)) * 0.16).astype(np.float32), f"b{blk}_w2"),
                        numpy_helper.from_array((rng.standard_normal((embed_dim,)) * 0.03).astype(np.float32), f"b{blk}_b2"),
                    ])
                    ln1 = f"b{blk}_ln1"
                    nodes.append(helper.make_node("LayerNormalization", [cur, g1, b1], [ln1], axis=-1, epsilon=1e-5))
                    attn = _append_mhsa_block(nodes, inits, rng, f"b{blk}_mhsa", ln1, seq_len, embed_dim, num_heads)
                    res1 = f"b{blk}_res1"
                    nodes.append(helper.make_node("Add", [cur, attn], [res1]))

                    ln2 = f"b{blk}_ln2"
                    nodes.append(helper.make_node("LayerNormalization", [res1, g2, b2], [ln2], axis=-1, epsilon=1e-5))
                    nodes.extend([
                        helper.make_node("MatMul", [ln2, f"b{blk}_w1"], [f"b{blk}_fc1_mm"]),
                        helper.make_node("Add", [f"b{blk}_fc1_mm", f"b{blk}_b1"], [f"b{blk}_fc1"]),
                    ])
                    gelu  = _append_decomposed_erf_gelu(nodes, inits, f"b{blk}_gelu", f"b{blk}_fc1")
                    out_n = "y" if blk == 1 else f"b{blk}_res2"
                    nodes.extend([
                        helper.make_node("MatMul", [gelu, f"b{blk}_w2"], [f"b{blk}_fc2_mm"]),
                        helper.make_node("Add", [f"b{blk}_fc2_mm", f"b{blk}_b2"], [f"b{blk}_fc2"]),
                        helper.make_node("Add", [res1, f"b{blk}_fc2"], [out_n]),
                    ])
                    cur = out_n

                fp32_p = self.work_dir / f"arch1_d{embed_dim}_hd{head_dim}_fp32.onnx"
                qdq_p  = self.work_dir / f"arch1_d{embed_dim}_hd{head_dim}_qdq.onnx"
                model = helper.make_model(
                    helper.make_graph(
                        nodes, f"arch1_bert_d{embed_dim}",
                        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, seq_len, embed_dim])],
                        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, seq_len, embed_dim])],
                        initializer=inits,
                    ),
                    opset_imports=[helper.make_opsetid("", 20)],
                    ir_version=9,
                )
                onnx.save(model, str(fp32_p))
                onnx.checker.check_model(str(fp32_p))

                calib = [rng.uniform(-1.2, 1.2, size=(1, seq_len, embed_dim)).astype(np.float32) for _ in range(10)]
                _quantize_qdq_onnx(fp32_p, qdq_p, "x", calib, QuantType.QInt8, QuantType.QInt8, per_channel=True, act_sym=True)

                comp_seq, comp_base = self._verify_e2e_architecture_5_dists(
                    f"Arch1(D={embed_dim},hd={head_dim})",
                    qdq_p, "x", (1, seq_len, embed_dim),
                    is_image_nchw=False,
                    cfg_hw=cfg_seq, cfg_fallback=cfg_base, cfg_reject=cfg_cnn,
                    seed=410 + embed_dim,
                )
                self.assertEqual(comp_seq.header.required_features,  HWFeature.SEQ_TF)
                self.assertEqual(comp_base.header.required_features, HWFeature.CORE_BASE)
                # Even on `head_dim = 12`, all 4 `BATCHED_MATMUL`, all 4 `LAYERNORM`, and both `SOFTMAX` layers run on HW!
                bmm_d = [d for d in comp_seq.lowered.layer_descs if d.op_type == int(OpType.BATCHED_MATMUL)]
                ln_d  = [d for d in comp_seq.lowered.layer_descs if d.op_type == int(OpType.LAYERNORM)]
                sm_d  = [d for d in comp_seq.lowered.layer_descs if d.op_type == int(OpType.SOFTMAX)]
                self.assertEqual(len(bmm_d), 4)
                self.assertEqual(len(ln_d),  4)
                self.assertEqual(len(sm_d),  2)
                self.assertTrue(all(bool(d.flags & int(LayerFlags.HW_ACCELERATED)) for d in (*bmm_d, *ln_d, *sm_d)))
                if head_dim == 16:
                    for d in comp_seq.lowered.layer_descs:
                        if d.op_type != int(OpType.FLATTEN_RESHAPE):
                            self.assertTrue(bool(d.flags & int(LayerFlags.HW_ACCELERATED)))

    # ----------------------------------------------------------------------------------------------
    # Test 4 (Arch 2) — LLaMA / Modern Sequence Block (`RMSNorm` + `SiLU` SwiGLU + `UINT8` Asym QDQ)
    # ----------------------------------------------------------------------------------------------
    def test_04_arch2_llama_rmsnorm_swiglu_uint8_asym(self):
        """Arch 2 (`SEQ_TF=0x05`): 2-Layer LLaMA Block (`S=33, D=48, H=3`, decomposed `RMSNorm`, SwiGLU `SiLU(Gate)*Up`, `UINT8` asym)."""
        rng = np.random.default_rng(4202)
        seq_len, embed_dim, num_heads, ffn_dim = 33, 48, 3, 80
        nodes, inits = [], []
        cur = "x"

        for blk in range(2):
            rms1 = _append_decomposed_rmsnorm(nodes, inits, rng, f"l{blk}_rms1", cur, embed_dim)
            attn = _append_mhsa_block(nodes, inits, rng, f"l{blk}_mhsa", rms1, seq_len, embed_dim, num_heads)
            res1 = f"l{blk}_res1"
            nodes.append(helper.make_node("Add", [cur, attn], [res1]))

            rms2 = _append_decomposed_rmsnorm(nodes, inits, rng, f"l{blk}_rms2", res1, embed_dim)
            for wn, sh in [
                (f"l{blk}_w_gate", (embed_dim, ffn_dim)),
                (f"l{blk}_w_up",   (embed_dim, ffn_dim)),
                (f"l{blk}_w_down", (ffn_dim, embed_dim)),
            ]:
                inits.append(numpy_helper.from_array((rng.standard_normal(sh) * 0.16).astype(np.float32), wn))

            out_n = "y" if blk == 1 else f"l{blk}_res2"
            nodes.extend([
                helper.make_node("MatMul",  [rms2, f"l{blk}_w_gate"], [f"l{blk}_gate"]),
                helper.make_node("Sigmoid", [f"l{blk}_gate"], [f"l{blk}_gate_sig"]),
                helper.make_node("Mul",     [f"l{blk}_gate", f"l{blk}_gate_sig"], [f"l{blk}_silu"]),
                helper.make_node("MatMul",  [rms2, f"l{blk}_w_up"], [f"l{blk}_up"]),
                helper.make_node("Mul",     [f"l{blk}_silu", f"l{blk}_up"], [f"l{blk}_swiglu"]),
                helper.make_node("MatMul",  [f"l{blk}_swiglu", f"l{blk}_w_down"], [f"l{blk}_down"]),
                helper.make_node("Add",     [res1, f"l{blk}_down"], [out_n]),
            ])
            cur = out_n

        fp32_p = self.work_dir / "arch2_llama_u8_fp32.onnx"
        qdq_p  = self.work_dir / "arch2_llama_u8_qdq.onnx"
        model  = helper.make_model(
            helper.make_graph(
                nodes, "arch2_llama_u8",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, seq_len, embed_dim])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, seq_len, embed_dim])],
                initializer=inits,
            ),
            opset_imports=[helper.make_opsetid("", 20)],
            ir_version=9,
        )
        onnx.save(model, str(fp32_p))
        onnx.checker.check_model(str(fp32_p))

        calib = [rng.uniform(-1.1, 1.3, size=(1, seq_len, embed_dim)).astype(np.float32) for _ in range(10)]
        _quantize_qdq_onnx(fp32_p, qdq_p, "x", calib, QuantType.QUInt8, QuantType.QInt8, per_channel=True, act_sym=False)

        cfg_seq = HardwareConfig(features="SEQ_TF")
        cfg_pw  = HardwareConfig(features="POINTWISE")
        cfg_cnn = HardwareConfig(features="CNN")

        comp_seq, comp_pw = self._verify_e2e_architecture_5_dists(
            "Arch2(LLaMA-UINT8-SwiGLU)",
            qdq_p, "x", (1, seq_len, embed_dim),
            is_image_nchw=False,
            cfg_hw=cfg_seq, cfg_fallback=cfg_pw, cfg_reject=cfg_cnn,
            seed=520, max_k_chunk_xsim=16,
        )
        self.assertEqual(comp_seq.header.required_features, HWFeature.SEQ_TF)
        self.assertEqual(comp_pw.header.required_features,  HWFeature.POINTWISE)
        rms_d = [d for d in comp_seq.lowered.layer_descs if d.op_type == int(OpType.RMSNORM)]
        mul_d = [d for d in comp_seq.lowered.layer_descs if d.op_type == int(OpType.ELEMWISE_MUL)]
        self.assertEqual(len(rms_d), 4)
        self.assertGreaterEqual(len(mul_d), 2)
        self.assertTrue(all(bool(d.flags & int(LayerFlags.HW_ACCELERATED)) for d in (*rms_d, *mul_d)))

    # ----------------------------------------------------------------------------------------------
    # Test 5 (Arch 3) — Classic `ViT-Tiny` (`28x28`, Patch=4, `S=50` CLS, 2 Blocks, CLS Slice Head)
    # ----------------------------------------------------------------------------------------------
    def test_05_arch3_vit_tiny_28x28_s50_2blocks_cls_slice(self):
        """Arch 3 (`VIT=0x07`): `[1,3,28,28]` -> `Conv(k=4,s=4)` -> CLS `S=50` -> PosEmbed -> 2 ViT Blocks -> LN -> CLS Slice -> Linear."""
        rng = np.random.default_rng(5303)
        in_c, img_h, img_w = 3, 28, 28
        patch, embed_dim, num_heads, mlp_dim, num_classes = 4, 32, 2, 64, 10
        seq_len = (img_h // patch) * (img_w // patch) + 1  # 49 + 1 = 50

        nodes, inits = [], [
            numpy_helper.from_array((rng.standard_normal((embed_dim, in_c, patch, patch)) * 0.20).astype(np.float32), "patch_w"),
            numpy_helper.from_array((rng.standard_normal((embed_dim,)) * 0.03).astype(np.float32), "patch_b"),
            numpy_helper.from_array((rng.standard_normal((1, 1, embed_dim)) * 0.10).astype(np.float32), "cls_tok"),
            numpy_helper.from_array((rng.standard_normal((1, seq_len, embed_dim)) * 0.05).astype(np.float32), "pos_emb"),
            numpy_helper.from_array(np.array([0], dtype=np.int64), "us_ax0"),
        ]
        nodes.extend([
            helper.make_node("Conv", ["img", "patch_w", "patch_b"], ["patch_4d"], kernel_shape=[4, 4], strides=[4, 4]),
            helper.make_node("Flatten", ["patch_4d"], ["patch_2d"], axis=2),
            helper.make_node("Transpose", ["patch_2d"], ["tok_2d"], perm=[1, 0]),
            helper.make_node("Unsqueeze", ["tok_2d", "us_ax0"], ["tok_49"]),
            helper.make_node("Concat", ["cls_tok", "tok_49"], ["tok_50"], axis=1),
            helper.make_node("Add", ["tok_50", "pos_emb"], ["tok_pos"]),
        ])

        cur = "tok_pos"
        for blk in range(2):
            ln1  = _append_decomposed_layernorm(nodes, inits, rng, f"v{blk}_ln1", cur, embed_dim)
            attn = _append_mhsa_block(nodes, inits, rng, f"v{blk}_mhsa", ln1, seq_len, embed_dim, num_heads)
            res1 = f"v{blk}_res1"
            nodes.append(helper.make_node("Add", [cur, attn], [res1]))

            ln2 = _append_decomposed_layernorm(nodes, inits, rng, f"v{blk}_ln2", res1, embed_dim)
            inits.extend([
                numpy_helper.from_array((rng.standard_normal((embed_dim, mlp_dim)) * 0.15).astype(np.float32), f"v{blk}_w1"),
                numpy_helper.from_array((rng.standard_normal((mlp_dim,)) * 0.02).astype(np.float32), f"v{blk}_b1"),
                numpy_helper.from_array((rng.standard_normal((mlp_dim, embed_dim)) * 0.15).astype(np.float32), f"v{blk}_w2"),
                numpy_helper.from_array((rng.standard_normal((embed_dim,)) * 0.02).astype(np.float32), f"v{blk}_b2"),
            ])
            nodes.extend([
                helper.make_node("MatMul", [ln2, f"v{blk}_w1"], [f"v{blk}_fc1_mm"]),
                helper.make_node("Add", [f"v{blk}_fc1_mm", f"v{blk}_b1"], [f"v{blk}_fc1"]),
            ])
            v_gelu = _append_decomposed_erf_gelu(nodes, inits, f"v{blk}_gelu", f"v{blk}_fc1")
            res2   = f"v{blk}_res2"
            nodes.extend([
                helper.make_node("MatMul", [v_gelu, f"v{blk}_w2"], [f"v{blk}_fc2_mm"]),
                helper.make_node("Add", [f"v{blk}_fc2_mm", f"v{blk}_b2"], [f"v{blk}_fc2"]),
                helper.make_node("Add", [res1, f"v{blk}_fc2"], [res2]),
            ])
            cur = res2

        ln_final = _append_decomposed_layernorm(nodes, inits, rng, "v_ln_final", cur, embed_dim)
        inits.extend([
            numpy_helper.from_array(np.array([0], dtype=np.int64), "sl_st"),
            numpy_helper.from_array(np.array([1], dtype=np.int64), "sl_en"),
            numpy_helper.from_array(np.array([1], dtype=np.int64), "sl_ax"),
            numpy_helper.from_array(np.array([1, embed_dim], dtype=np.int64), "sh_cls"),
            numpy_helper.from_array((rng.standard_normal((num_classes, embed_dim)) * 0.20).astype(np.float32), "head_w"),
            numpy_helper.from_array((rng.standard_normal((num_classes,)) * 0.02).astype(np.float32), "head_b"),
        ])
        nodes.extend([
            helper.make_node("Slice", [ln_final, "sl_st", "sl_en", "sl_ax"], ["cls_3d"]),
            helper.make_node("Reshape", ["cls_3d", "sh_cls"], ["cls_vec"]),
            helper.make_node("Gemm", ["cls_vec", "head_w", "head_b"], ["logits"], transB=1),
        ])

        fp32_p = self.work_dir / "arch3_vit_tiny_28_fp32.onnx"
        qdq_p  = self.work_dir / "arch3_vit_tiny_28_qdq.onnx"
        model  = helper.make_model(
            helper.make_graph(
                nodes, "arch3_vit_tiny_28",
                [helper.make_tensor_value_info("img", TensorProto.FLOAT, [1, in_c, img_h, img_w])],
                [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, num_classes])],
                initializer=inits,
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=9,
        )
        onnx.save(model, str(fp32_p))
        onnx.checker.check_model(str(fp32_p))

        calib = [rng.uniform(-1.0, 1.0, size=(1, in_c, img_h, img_w)).astype(np.float32) for _ in range(10)]
        _quantize_qdq_onnx(fp32_p, qdq_p, "img", calib, QuantType.QInt8, QuantType.QInt8, per_channel=True, act_sym=False)

        cfg_vit = HardwareConfig(features="VIT")
        cfg_cnn = HardwareConfig(features="CNN")

        comp_vit, comp_cnn = self._verify_e2e_architecture_5_dists(
            "Arch3(ViT-Tiny-28x28-S50-2Blk)",
            qdq_p, "img", (1, in_c, img_h, img_w),
            is_image_nchw=True,
            cfg_hw=cfg_vit, cfg_fallback=cfg_cnn, cfg_reject=cfg_cnn,
            seed=630,
        )
        self.assertEqual(comp_vit.header.required_features, HWFeature.VIT)
        self.assertEqual(comp_cnn.header.required_features, HWFeature.CNN)
        sm_d   = [d for d in comp_vit.lowered.layer_descs if d.op_type == int(OpType.SOFTMAX)]
        ln_d   = [d for d in comp_vit.lowered.layer_descs if d.op_type == int(OpType.LAYERNORM)]
        bmm_d  = [d for d in comp_vit.lowered.layer_descs if d.op_type == int(OpType.BATCHED_MATMUL)]
        conv_d = [d for d in comp_vit.lowered.layer_descs if d.op_type == int(OpType.CONV2D)]
        self.assertEqual(len(sm_d),   2)
        self.assertEqual(len(ln_d),   5)
        self.assertEqual(len(bmm_d),  4)
        self.assertEqual(len(conv_d), 1)
        self.assertTrue(bool(conv_d[0].flags & int(LayerFlags.SPATIAL_IM2COL)))
        self.assertTrue(all(bool(d.flags & int(LayerFlags.HW_ACCELERATED)) for d in (*sm_d, *ln_d, *bmm_d)))

    # ----------------------------------------------------------------------------------------------
    # Test 6 (Arch 4) — Hybrid CNN-Attention Backbone (`MobileViT / YOLOv10-PSA`, `VIT = 0x07`)
    # ----------------------------------------------------------------------------------------------
    def test_06_arch4_hybrid_cnn_attention_mobilevit_psa(self):
        """Arch 4 (`VIT=0x07`): `Conv+SiLU -> DWConv -> Strided Conv -> S=49 MHSA+GELU -> 1x1 Conv -> Resize 2x -> Concat + 3x3 Conv -> GAP -> Head`."""
        rng = np.random.default_rng(6404)
        in_c, img_h, img_w = 3, 14, 14
        nodes, inits = [], [
            numpy_helper.from_array((rng.standard_normal((16, 3, 3, 3)) * 0.20).astype(np.float32), "st_w"),
            numpy_helper.from_array((rng.standard_normal((16,)) * 0.03).astype(np.float32), "st_b"),
            numpy_helper.from_array((rng.standard_normal((16, 1, 3, 3)) * 0.20).astype(np.float32), "dw_w"),
            numpy_helper.from_array((rng.standard_normal((16,)) * 0.03).astype(np.float32), "dw_b"),
            numpy_helper.from_array((rng.standard_normal((32, 16, 3, 3)) * 0.18).astype(np.float32), "ds_w"),
            numpy_helper.from_array((rng.standard_normal((32,)) * 0.03).astype(np.float32), "ds_b"),
            numpy_helper.from_array(np.array([1, 49, 32], dtype=np.int64), "sh_seq"),
            numpy_helper.from_array(np.array([1, 7, 7, 32], dtype=np.int64), "sh_nhwc"),
            numpy_helper.from_array((rng.standard_normal((16, 32, 1, 1)) * 0.18).astype(np.float32), "proj_w"),
            numpy_helper.from_array((rng.standard_normal((16,)) * 0.03).astype(np.float32), "proj_b"),
            numpy_helper.from_array(np.array([], dtype=np.float32), "roi_e"),
            numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), "scales_2x"),
            numpy_helper.from_array((rng.standard_normal((16, 32, 3, 3)) * 0.16).astype(np.float32), "fuse_w"),
            numpy_helper.from_array((rng.standard_normal((16,)) * 0.03).astype(np.float32), "fuse_b"),
            numpy_helper.from_array((rng.standard_normal((8, 16)) * 0.20).astype(np.float32), "cls_w"),
            numpy_helper.from_array((rng.standard_normal((8,)) * 0.02).astype(np.float32), "cls_b"),
        ]
        nodes.extend([
            helper.make_node("Conv", ["img", "st_w", "st_b"], ["st_c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            helper.make_node("Sigmoid", ["st_c"], ["st_sig"]),
            helper.make_node("Mul", ["st_c", "st_sig"], ["st_silu"]),
            helper.make_node("Conv", ["st_silu", "dw_w", "dw_b"], ["dw_out"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=16),
            helper.make_node("Relu", ["dw_out"], ["dw_act"]),
            helper.make_node("Conv", ["dw_act", "ds_w", "ds_b"], ["ds_out"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]),
            helper.make_node("Transpose", ["ds_out"], ["ds_nhwc"], perm=[0, 2, 3, 1]),
            helper.make_node("Reshape", ["ds_nhwc", "sh_seq"], ["tok_in"]),
        ])

        m_ln1  = _append_decomposed_layernorm(nodes, inits, rng, "mv_ln1", "tok_in", 32)
        m_attn = _append_mhsa_block(nodes, inits, rng, "mv_mhsa", m_ln1, 49, 32, 2)
        nodes.append(helper.make_node("Add", ["tok_in", m_attn], ["mv_res1"]))

        m_ln2 = _append_decomposed_layernorm(nodes, inits, rng, "mv_ln2", "mv_res1", 32)
        inits.extend([
            numpy_helper.from_array((rng.standard_normal((32, 64)) * 0.16).astype(np.float32), "mv_w1"),
            numpy_helper.from_array((rng.standard_normal((64,)) * 0.02).astype(np.float32), "mv_b1"),
            numpy_helper.from_array((rng.standard_normal((64, 32)) * 0.16).astype(np.float32), "mv_w2"),
            numpy_helper.from_array((rng.standard_normal((32,)) * 0.02).astype(np.float32), "mv_b2"),
        ])
        nodes.extend([
            helper.make_node("MatMul", [m_ln2, "mv_w1"], ["mv_fc1_mm"]),
            helper.make_node("Add", ["mv_fc1_mm", "mv_b1"], ["mv_fc1"]),
        ])
        mv_gelu = _append_decomposed_erf_gelu(nodes, inits, "mv_gelu", "mv_fc1")
        nodes.extend([
            helper.make_node("MatMul", [mv_gelu, "mv_w2"], ["mv_fc2_mm"]),
            helper.make_node("Add", ["mv_fc2_mm", "mv_b2"], ["mv_fc2"]),
            helper.make_node("Add", ["mv_res1", "mv_fc2"], ["mv_tok_out"]),
            helper.make_node("Reshape", ["mv_tok_out", "sh_nhwc"], ["mv_4d_nhwc"]),
            helper.make_node("Transpose", ["mv_4d_nhwc"], ["mv_4d_nchw"], perm=[0, 3, 1, 2]),
            helper.make_node("Conv", ["mv_4d_nchw", "proj_w", "proj_b"], ["mv_proj"], kernel_shape=[1, 1]),
            helper.make_node("Resize", ["mv_proj", "roi_e", "scales_2x"], ["mv_up"], mode="nearest"),
            helper.make_node("Concat", ["dw_act", "mv_up"], ["mv_cat"], axis=1),
            helper.make_node("Conv", ["mv_cat", "fuse_w", "fuse_b"], ["mv_fuse"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["mv_fuse"], ["mv_fuse_act"]),
            helper.make_node("GlobalAveragePool", ["mv_fuse_act"], ["mv_gap"]),
            helper.make_node("Flatten", ["mv_gap"], ["mv_flat"], axis=1),
            helper.make_node("Gemm", ["mv_flat", "cls_w", "cls_b"], ["out"], transB=1),
        ])

        fp32_p = self.work_dir / "arch4_mobilevit_psa_fp32.onnx"
        qdq_p  = self.work_dir / "arch4_mobilevit_psa_qdq.onnx"
        model  = helper.make_model(
            helper.make_graph(
                nodes, "arch4_mobilevit_psa",
                [helper.make_tensor_value_info("img", TensorProto.FLOAT, [1, in_c, img_h, img_w])],
                [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 8])],
                initializer=inits,
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=9,
        )
        onnx.save(model, str(fp32_p))
        onnx.checker.check_model(str(fp32_p))

        calib = [rng.uniform(-1.0, 1.0, size=(1, in_c, img_h, img_w)).astype(np.float32) for _ in range(10)]
        _quantize_qdq_onnx(fp32_p, qdq_p, "img", calib, QuantType.QInt8, QuantType.QInt8, per_channel=True, act_sym=False)

        cfg_vit = HardwareConfig(features="VIT")
        cfg_cnn = HardwareConfig(features="CNN")

        comp_vit, comp_cnn = self._verify_e2e_architecture_5_dists(
            "Arch4(MobileViT-PSA-Hybrid)",
            qdq_p, "img", (1, in_c, img_h, img_w),
            is_image_nchw=True,
            cfg_hw=cfg_vit, cfg_fallback=cfg_cnn, cfg_reject=cfg_cnn,
            seed=740,
        )
        self.assertEqual(comp_vit.header.required_features, HWFeature.VIT)
        self.assertEqual(comp_cnn.header.required_features, HWFeature.CNN)

        descs = comp_vit.lowered.layer_descs
        self.assertTrue(any(d.op_type == int(OpType.CONV2D) and bool(d.flags & int(LayerFlags.SPATIAL_IM2COL)) for d in descs))
        self.assertTrue(any(d.op_type == int(OpType.DEPTHWISE_CONV2D) and bool(d.flags & int(LayerFlags.HW_ACCELERATED)) for d in descs))
        self.assertTrue(any(d.op_type == int(OpType.BATCHED_MATMUL) and bool(d.flags & int(LayerFlags.HW_ACCELERATED)) for d in descs))
        self.assertTrue(any(d.op_type == int(OpType.SOFTMAX) and bool(d.flags & int(LayerFlags.HW_ACCELERATED)) for d in descs))
        self.assertTrue(any(d.op_type == int(OpType.LAYERNORM) and bool(d.flags & int(LayerFlags.HW_ACCELERATED)) for d in descs))
        self.assertTrue(any(d.op_type == int(OpType.RESIZE_NEAREST) and bool(d.flags & int(LayerFlags.HW_ACCELERATED)) for d in descs))
        self.assertTrue(any(d.op_type == int(OpType.CONCAT) and bool(d.flags & int(LayerFlags.HW_ACCELERATED)) for d in descs))
        self.assertTrue(any(bool(d.flags & int(LayerFlags.FUSED_LUT)) for d in descs))


if __name__ == "__main__":
    unittest.main()
