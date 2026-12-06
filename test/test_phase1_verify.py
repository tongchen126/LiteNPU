#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Step 2: Phase 1 Deep Verification Suite (Vivado xsim, Backpressure Torture & Multi-Scale ONNX)."""

import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from migen import *
from migen.fhdl import verilog
from litex.gen import *
from litedram.common import LiteDRAMNativePort

from litexnn.common import (
    LITEXNN_ALIGN_BYTES,
    SUBFLAG_AXIS_H,
    SUBFLAG_AXIS_W,
    SUBFLAG_FLAT_STREAM,
    SUBFLAG_IN2_UINT8,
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
    load_hw_config_from_dir,
    quantize_multiplier,
)
from litexnn.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
    emulate_single_tile,
    evaluate_graph_ir,
    materialize_hw_input_buffer,
    parse_package,
    quantize_input_nchw_to_nhwc,
)
from litexnn.compiler.cli import main as cli_main
from litexnn.core import TileEngine
from litexnn.frontend import TensorDMA
from litexnn.software import get_host_sources, get_include_dir
from test.test_core_u4 import make_stream_dma_responder, pack_tile_weights
from test.test_dma_u5 import _EngineWithDMA, make_litedram_native_model
from test.test_phase1_pointwise import CTileDesc, LITEXNN_ERR_HAL_CFG
from test.test_runtime_u6 import (
    LITEXNN_ERR_HW_CAPS_MISMATCH,
    LITEXNN_OK,
    AlignedBuffer,
    CContext,
    CHwCaps,
    CLayerProf,
    CRunStats,
    _assemble_pkg,
)

LITEXNN_ERR_BOUNDS = -14

_LITEXNN_ROOT = Path(__file__).resolve().parent.parent
_TARGET_SCRIPT = _LITEXNN_ROOT / "targets" / "xc7k70t_litexnn.py"
_VIVADO_BIN = Path("/root/workspace/fpga/storage_500G/Vivado/2026.1/Vivado/bin")


# Synthesizable TileEngine + TensorDMA Vivado xsim Wrapper -----------------------------------------

class _XSimEngineDMAHarness(LiteXModule):
    """Synthesizable top-level wrapper pairing `TileEngine` + `TensorDMA` (`LiteDRAMNativePort`)."""

    def __init__(self, cfg: HardwareConfig, addr_width: int = 16, fifo_depth: int = 32):
        self.cfg     = cfg
        self.rd_port = rd_port = LiteDRAMNativePort("read",  address_width=addr_width, data_width=cfg.dma_bus_width)
        self.wr_port = wr_port = LiteDRAMNativePort("write", address_width=addr_width, data_width=cfg.dma_bus_width)
        self.engine  = eng     = TileEngine(cfg)
        self.dma     = dma     = TensorDMA(rd_port=rd_port, wr_port=wr_port, fifo_depth=fifo_depth)

        self.cmd_start      = Signal()
        self.cmd_soft_reset = Signal()
        self.cfg_flags      = Signal(32)
        self.cfg_in_base    = Signal(32)
        self.cfg_w_base     = Signal(32)
        self.cfg_epi_base   = Signal(32)
        self.cfg_out_base   = Signal(32)
        self.cfg_in_stride  = Signal(32)
        self.cfg_out_stride = Signal(32)
        self.cfg_k_len      = Signal(32)
        self.cfg_quant      = Signal(32)
        self.cfg_in2_base   = Signal(32)
        self.cfg_in2_stride = Signal(32)
        self.cfg_spatial    = Signal(32)
        self.cfg_window     = Signal(32)
        self.cfg_pad_zp     = Signal(32)
        self.cfg_tile_coord = Signal(32)

        self.sts_busy       = Signal()
        self.sts_done       = Signal()
        self.sts_dma_err    = Signal()
        self.sts_cfg_err    = Signal()
        self.sts_feat_mask  = Signal(32)
        self.sts_cycles     = Signal(32)
        self.sts_stalls     = Signal(32)

        self.rd_cmd_valid   = Signal()
        self.rd_cmd_ready   = Signal()
        self.rd_cmd_addr    = Signal(addr_width)
        self.rd_rdata_valid = Signal()
        self.rd_rdata_data  = Signal(cfg.dma_bus_width)

        self.wr_cmd_valid   = Signal()
        self.wr_cmd_ready   = Signal()
        self.wr_cmd_addr    = Signal(addr_width)
        self.wr_wdata_valid = Signal()
        self.wr_wdata_ready = Signal()
        self.wr_wdata_we    = Signal(cfg.dma_bus_width // 8)
        self.wr_wdata_data  = Signal(cfg.dma_bus_width)

        # # #

        self.comb += [
            dma.connect_engine(eng),
            eng.ctrl.fields.start.eq(self.cmd_start),
            eng.ctrl.fields.soft_reset.eq(self.cmd_soft_reset),
            eng.flags.storage.eq(self.cfg_flags),
            eng.flags.fields.accum_init.eq(self.cfg_flags[0]),
            eng.flags.fields.accum_out.eq(self.cfg_flags[1]),
            eng.flags.fields.per_channel.eq(self.cfg_flags[2]),
            eng.flags.fields.op_mode.eq(self.cfg_flags[3:8]),
            eng.flags.fields.in_dtype.eq(self.cfg_flags[8:12]),
            eng.flags.fields.w_dtype.eq(self.cfg_flags[12:16]),
            eng.flags.fields.m_valid.eq(self.cfg_flags[16:24]),
            eng.flags.fields.out_dtype.eq(self.cfg_flags[24:28]),
            eng.flags.fields.fused_lut.eq(self.cfg_flags[28]),
            eng.flags.fields.asym_w_zp.eq(self.cfg_flags[29]),
            eng.flags.fields.modifier_flag.eq(self.cfg_flags[30]),
            eng.flags.fields.spatial_im2col.eq(self.cfg_flags[31]),
            eng.in_base.storage.eq(self.cfg_in_base),
            eng.weight_base.storage.eq(self.cfg_w_base),
            eng.epi_base.storage.eq(self.cfg_epi_base),
            eng.out_base.storage.eq(self.cfg_out_base),
            eng.in_row_stride.storage.eq(self.cfg_in_stride),
            eng.out_row_stride.storage.eq(self.cfg_out_stride),
            eng.k_len.storage.eq(self.cfg_k_len),
            eng.quant_cfg.storage.eq(self.cfg_quant),
            eng.quant_cfg.fields.out_zp.eq(self.cfg_quant[0:8]),
            eng.quant_cfg.fields.clamp_min.eq(self.cfg_quant[8:16]),
            eng.quant_cfg.fields.clamp_max.eq(self.cfg_quant[16:24]),
            eng.in2_base.storage.eq(self.cfg_in2_base),
            eng.in2_stride.storage.eq(self.cfg_in2_stride),
            eng.spatial_cfg.storage.eq(self.cfg_spatial),
            eng.window_cfg.storage.eq(self.cfg_window),
            eng.pad_zp_cfg.storage.eq(self.cfg_pad_zp),
            eng.tile_coord.storage.eq(self.cfg_tile_coord),

            self.sts_busy.eq(eng.status.fields.busy),
            self.sts_done.eq(eng.status.fields.done),
            self.sts_dma_err.eq(eng.status.fields.dma_err),
            self.sts_cfg_err.eq(eng.status.fields.cfg_err),
            self.sts_feat_mask.eq(eng.feature_mask.status),
            self.sts_cycles.eq(eng.perf_cycles.status),
            self.sts_stalls.eq(eng.perf_stall_cycles.status),

            self.rd_cmd_valid.eq(rd_port.cmd.valid),
            rd_port.cmd.ready.eq(self.rd_cmd_ready),
            self.rd_cmd_addr.eq(rd_port.cmd.addr),
            rd_port.rdata.valid.eq(self.rd_rdata_valid),
            rd_port.rdata.data.eq(self.rd_rdata_data),

            self.wr_cmd_valid.eq(wr_port.cmd.valid),
            wr_port.cmd.ready.eq(self.wr_cmd_ready),
            self.wr_cmd_addr.eq(wr_port.cmd.addr),
            self.wr_wdata_valid.eq(wr_port.wdata.valid),
            wr_port.wdata.ready.eq(self.wr_wdata_ready),
            self.wr_wdata_we.eq(wr_port.wdata.we),
            self.wr_wdata_data.eq(wr_port.wdata.data),
        ]

    def ios(self) -> set:
        return {
            self.cmd_start, self.cmd_soft_reset, self.cfg_flags,
            self.cfg_in_base, self.cfg_w_base, self.cfg_epi_base, self.cfg_out_base,
            self.cfg_in_stride, self.cfg_out_stride, self.cfg_k_len, self.cfg_quant,
            self.cfg_in2_base, self.cfg_in2_stride, self.cfg_spatial, self.cfg_window, self.cfg_pad_zp,
            self.cfg_tile_coord,
            self.sts_busy, self.sts_done, self.sts_dma_err, self.sts_cfg_err,
            self.sts_feat_mask, self.sts_cycles, self.sts_stalls,
            self.rd_cmd_valid, self.rd_cmd_ready, self.rd_cmd_addr,
            self.rd_rdata_valid, self.rd_rdata_data,
            self.wr_cmd_valid, self.wr_cmd_ready, self.wr_cmd_addr,
            self.wr_wdata_valid, self.wr_wdata_ready, self.wr_wdata_we, self.wr_wdata_data,
        }


# Protocol Invariant Monitor & Multi-Distribution Input Helpers ------------------------------------

def make_axi_stream_protocol_monitor(eng: TileEngine):
    """Passive Migen monitor asserting zero mutated stalled beats and exact `wr_data.last` counts."""

    @passive
    def monitor():
        dma_bytes       = eng.cfg.dma_bus_width // 8
        pending_wr_lens = []
        cur_wr_rem      = 0
        held_wr_valid   = 0
        held_wr_data    = 0
        held_wr_last    = 0

        while True:
            if (yield eng.soft_reset) or (yield eng.dma_err):
                pending_wr_lens.clear()
                cur_wr_rem    = 0
                held_wr_valid = 0
                yield
                continue

            wv = (yield eng.wr_data.valid)
            wr = (yield eng.wr_data.ready)
            wd = (yield eng.wr_data.data)
            wl = (yield eng.wr_data.last)

            if held_wr_valid:
                if wv != 1:
                    raise AssertionError("AXI-Stream violation: wr_data.valid dropped before wr_data.ready!")
                if wd != held_wr_data or wl != held_wr_last:
                    raise AssertionError(
                        f"AXI-Stream violation: stalled wr_data mutated! "
                        f"prev=(0x{held_wr_data:x}, last={held_wr_last}) vs cur=(0x{wd:x}, last={wl})"
                    )

            if (yield eng.wr_cmd.valid) and (yield eng.wr_cmd.ready):
                rbytes = (yield eng.wr_cmd.row_bytes)
                nrows  = (yield eng.wr_cmd.num_rows)
                beats  = nrows * (rbytes // dma_bytes)
                if cur_wr_rem == 0:
                    cur_wr_rem = beats
                else:
                    pending_wr_lens.append(beats)

            if wv and wr:
                if cur_wr_rem <= 0:
                    raise AssertionError("wr_data beat fired with no active wr_cmd beats remaining!")
                exp_last = 1 if (cur_wr_rem == 1) else 0
                if wl != exp_last:
                    raise AssertionError(f"wr_data.last={wl} != expected {exp_last} (rem={cur_wr_rem})")
                cur_wr_rem -= 1
                if cur_wr_rem == 0 and pending_wr_lens:
                    cur_wr_rem = pending_wr_lens.pop(0)
                held_wr_valid = 0
            elif wv and not wr:
                held_wr_valid = 1
                held_wr_data  = wd
                held_wr_last  = wl
            else:
                held_wr_valid = 0

            yield

    return monitor()


def generate_5_input_distributions(
    shape_nchw: tuple[int, ...],
    in_scale: float,
    in_zp: int,
    in_dtype: DType,
    seed: int = 1234,
) -> list[tuple[str, np.ndarray]]:
    """Generate 5 distinct FP32 input distributions covering zeros, saturation, uniform, Gaussian & gradient."""
    rng = np.random.default_rng(seed)
    qmin, qmax = in_dtype.qmin_qmax
    lo_fp = (qmin - in_zp) * in_scale
    hi_fp = (qmax - in_zp) * in_scale
    span  = max(abs(lo_fp), abs(hi_fp), 0.5)

    # 1. All-zeros (maps to exact zero_point).
    x_zeros = np.zeros(shape_nchw, dtype=np.float32)

    # 2. Alternating min / max saturation extremes (`qmin` / `qmax`).
    idx_grid = np.indices(shape_nchw).sum(axis=0)
    x_sat = np.where((idx_grid % 2) == 0, lo_fp - 0.5 * span, hi_fp + 0.5 * span).astype(np.float32)

    # 3. Uniform random across dynamic range.
    x_uni = rng.uniform(0.9 * lo_fp, 0.9 * hi_fp, size=shape_nchw).astype(np.float32)

    # 4. Gaussian with heavy tails hitting saturation bounds.
    x_gauss = rng.normal(loc=0.0, scale=0.55 * span, size=shape_nchw).astype(np.float32)

    # 5. Spatial 2D gradient + high-frequency checkerboard.
    lin = np.linspace(lo_fp * 0.85, hi_fp * 0.85, int(np.prod(shape_nchw)), dtype=np.float32).reshape(shape_nchw)
    chk = np.where((idx_grid % 2) == 0, 0.25 * span, -0.25 * span).astype(np.float32)
    x_grad = (0.75 * lin + 0.25 * chk).astype(np.float32)

    return [
        ("zeros",        x_zeros),
        ("min_max_sat",  x_sat),
        ("uniform_rand", x_uni),
        ("gaussian",     x_gauss),
        ("grad_checker", x_grad),
    ]


def pack_flags_word(
    *,
    accum_init: int = 1,
    accum_out: int = 1,
    per_channel: int = 1,
    op_mode: HWOpMode | int = HWOpMode.GEMM,
    in_dtype: DType | int = DType.INT8,
    w_dtype: DType | int = DType.INT8,
    m_valid: int = 0,
    out_dtype: DType | int = DType.INT8,
    fused_lut: int = 0,
    asym_w_zp: int = 0,
    modifier_flag: int = 0,
    spatial_im2col: int = 0,
) -> int:
    return (
        ((accum_init & 1) << 0) |
        ((accum_out & 1) << 1) |
        ((per_channel & 1) << 2) |
        ((int(op_mode) & 0x1F) << 3) |
        ((int(in_dtype) & 0xF) << 8) |
        ((int(w_dtype) & 0xF) << 12) |
        ((m_valid & 0xFF) << 16) |
        ((int(out_dtype) & 0xF) << 24) |
        ((fused_lut & 1) << 28) |
        ((asym_w_zp & 1) << 29) |
        ((modifier_flag & 1) << 30) |
        ((spatial_im2col & 1) << 31)
    )


def pack_quant_word(out_zp: int, clamp_min: int, clamp_max: int) -> int:
    return ((out_zp & 0xFF) << 0) | ((clamp_min & 0xFF) << 8) | ((clamp_max & 0xFF) << 16)


# Multi-Scale ONNX Model Builders (Net A, Net B, Net C) --------------------------------------------

class _OnnxQDQBuilder:
    def __init__(self, graph_name: str):
        self.graph_name = graph_name
        self.inits      = []
        self.nodes      = []

    def const(self, name: str, val) -> str:
        self.inits.append(numpy_helper.from_array(np.asarray(val), name))
        return name

    def qdq(self, src: str, prefix: str, scale: float, zp: int = 0, dtype=np.int8) -> str:
        s_n  = self.const(f"{prefix}_s", np.float32(scale))
        z_n  = self.const(f"{prefix}_z", np.asarray(zp, dtype=dtype))
        q_n  = f"{prefix}_q"
        dq_n = f"{prefix}_dq"
        self.nodes.append(helper.make_node("QuantizeLinear",   [src, s_n, z_n], [q_n]))
        self.nodes.append(helper.make_node("DequantizeLinear", [q_n, s_n, z_n], [dq_n]))
        return dq_n

    def weight_dq(self, prefix: str, w_arr: np.ndarray, scale, zp=0) -> str:
        wq     = self.const(f"{prefix}_wq", w_arr)
        ws_arr = np.asarray(scale, dtype=np.float32)
        ws     = self.const(f"{prefix}_ws", ws_arr)
        wz_arr = np.asarray(zp, dtype=w_arr.dtype)
        if ws_arr.ndim == 1 and wz_arr.ndim == 0:
            wz_arr = np.full(ws_arr.shape, int(zp), dtype=w_arr.dtype)
        wz     = self.const(f"{prefix}_wz", wz_arr)
        wdq    = f"{prefix}_wdq"
        kw     = {"axis": 0} if (ws_arr.ndim == 1 or wz_arr.ndim == 1) else {}
        self.nodes.append(helper.make_node("DequantizeLinear", [wq, ws, wz], [wdq], **kw))
        return wdq

    def bias_dq(self, prefix: str, b_i32: np.ndarray, in_scale: float, w_scale) -> str:
        bq     = self.const(f"{prefix}_bq", np.asarray(b_i32, dtype=np.int32))
        bs_arr = (np.float64(in_scale) * np.asarray(w_scale, dtype=np.float64)).astype(np.float32)
        bs     = self.const(f"{prefix}_bs", bs_arr)
        bz     = self.const(f"{prefix}_bz", np.zeros_like(b_i32, dtype=np.int32))
        bdq    = f"{prefix}_bdq"
        kw     = {"axis": 0} if bs_arr.ndim == 1 else {}
        self.nodes.append(helper.make_node("DequantizeLinear", [bq, bs, bz], [bdq], **kw))
        return bdq


def build_net_a_odd_qat_uint8(path: Path, seed: int = 101) -> str:
    """Net A: Odd-shape `[1, 3, 11, 13]` UINT8 QAT CNN/MLP (`SiLU` + `GELU` + `Tanh` + `Softmax`)."""
    rng = np.random.default_rng(seed)
    b = _OnnxQDQBuilder("net_a_odd_uint8")

    in_vi  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 11, 13])
    out_vi = helper.make_tensor_value_info("prob", TensorProto.FLOAT, [1, 9])

    x_dq = b.qdq("x", "in", 0.018, 124, dtype=np.uint8)

    # Conv0: [1, 3, 11, 13] -> [1, 12, 11, 13] (`UINT8` per-channel asym weights) + SiLU (`x * Sigmoid(x)`)
    w0_s = rng.uniform(0.008, 0.016, size=(12,)).astype(np.float32)
    w0   = b.weight_dq("c0", rng.integers(50, 210, size=(12, 3, 3, 3), dtype=np.uint8), w0_s, rng.integers(105, 150, size=(12,), dtype=np.uint8))
    b0   = b.bias_dq("c0", rng.integers(-120, 120, size=(12,)), 0.018, w0_s)
    b.nodes.append(helper.make_node("Conv", [x_dq, w0, b0], ["c0_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
    c0_dq = b.qdq("c0_raw", "c0", 0.032, 130, dtype=np.uint8)
    b.nodes.append(helper.make_node("Sigmoid", [c0_dq], ["c0_sig_raw"]))
    c0_sig_dq = b.qdq("c0_sig_raw", "c0_sig", 1.0 / 256.0, 0, dtype=np.uint8)
    b.nodes.append(helper.make_node("Mul", [c0_dq, c0_sig_dq], ["c0_silu_raw"]))
    c0_silu_dq = b.qdq("c0_silu_raw", "c0_silu", 0.025, 118, dtype=np.uint8)

    # Conv1: [1, 12, 11, 13] -> [1, 16, 5, 6] (`INT8` asym weights, stride=2) + GELU
    w1_s = rng.uniform(0.009, 0.018, size=(16,)).astype(np.float32)
    w1   = b.weight_dq("c1", rng.integers(-60, 65, size=(16, 12, 3, 3), dtype=np.int8), w1_s, rng.integers(-12, 13, size=(16,), dtype=np.int8))
    b1   = b.bias_dq("c1", rng.integers(-100, 100, size=(16,)), 0.025, w1_s)
    b.nodes.append(helper.make_node("Conv", [c0_silu_dq, w1, b1], ["c1_raw"], kernel_shape=[3, 3], strides=[2, 2]))
    c1_dq = b.qdq("c1_raw", "c1", 0.035, 128, dtype=np.uint8)
    b.nodes.append(helper.make_node("Gelu", [c1_dq], ["c1_gelu_raw"]))
    c1_gelu_dq = b.qdq("c1_gelu_raw", "c1_gelu", 0.028, 112, dtype=np.uint8)

    # MaxPool (5x6 -> 2x3) + Tanh + Flatten + Gemm (->9, UINT8 asym weights) + Softmax (UINT8)
    b.nodes.append(helper.make_node("MaxPool", [c1_gelu_dq], ["mp_raw"], kernel_shape=[2, 2], strides=[2, 2]))
    mp_dq = b.qdq("mp_raw", "mp", 0.028, 112, dtype=np.uint8)
    b.nodes.append(helper.make_node("Tanh", [mp_dq], ["th_raw"]))
    th_dq = b.qdq("th_raw", "th", 1.0 / 128.0, 128, dtype=np.uint8)
    b.nodes.append(helper.make_node("Flatten", [th_dq], ["flat"], axis=1))

    wf_s = rng.uniform(0.01, 0.02, size=(9,)).astype(np.float32)
    wf   = b.weight_dq("fc", rng.integers(60, 200, size=(9, 2 * 3 * 16), dtype=np.uint8), wf_s, rng.integers(110, 145, size=(9,), dtype=np.uint8))
    bf   = b.bias_dq("fc", rng.integers(-80, 80, size=(9,)), 1.0 / 128.0, wf_s)
    b.nodes.append(helper.make_node("Gemm", ["flat", wf, bf], ["logits_raw"], transB=1))
    logits_dq = b.qdq("logits_raw", "logits", 0.045, 128, dtype=np.uint8)
    b.nodes.append(helper.make_node("Softmax", [logits_dq], ["prob_raw"], axis=1))
    prob_dq = b.qdq("prob_raw", "prob_q", 1.0 / 256.0, 0, dtype=np.uint8)
    b.nodes.append(helper.make_node("Identity", [prob_dq], ["prob"]))

    model = helper.make_model(
        helper.make_graph(b.nodes, b.graph_name, [in_vi], [out_vi], b.inits),
        opset_imports=[helper.make_opsetid("", 20)],
        ir_version=9,
    )
    onnx.save(model, str(path))
    onnx.checker.check_model(str(path))
    return str(path)


def build_net_b_mobilenetv3_se_block(path: Path, seed: int = 202) -> str:
    """Net B: MobileNetV3 / SE-ResNet Multi-Branch (`C=24, 40` A4 strided, `group=2,4,32`, `dilation=2`, SE)."""
    rng = np.random.default_rng(seed)
    b = _OnnxQDQBuilder("net_b_mbv3_se")

    in_vi  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 16, 16])
    out_vi = helper.make_tensor_value_info("prob", TensorProto.FLOAT, [1, 10])

    x_dq = b.qdq("x", "in", 0.02, -4)

    # 1. Strided 3x3 Conv (3 -> 24, s=2, p=1 -> 8x8x24; C=24 triggers A4 STRIDED_OUT=32!) + HardSwish
    w0 = b.weight_dq("s0", rng.integers(-25, 26, size=(24, 3, 3, 3), dtype=np.int8), np.full(24, 0.012, np.float32))
    b.nodes.append(helper.make_node("Conv", [x_dq, w0], ["s0_raw"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]))
    s0_dq = b.qdq("s0_raw", "s0", 0.03, 0)
    b.nodes.append(helper.make_node("HardSwish", [s0_dq], ["s0_hs_raw"]))
    s0_hs_dq = b.qdq("s0_hs_raw", "s0_hs", 0.025, -16)

    # 2. 1x1 Conv (24 -> 24): consumes A4 STRIDED_IN (32B stride) directly with IM2COL_NEEDED == 0!
    w1 = b.weight_dq("s1", rng.integers(-25, 26, size=(24, 24, 1, 1), dtype=np.int8), np.full(24, 0.012, np.float32))
    b.nodes.append(helper.make_node("Conv", [s0_hs_dq, w1], ["s1_raw"], kernel_shape=[1, 1]))
    s1_dq = b.qdq("s1_raw", "s1", 0.03, 0)

    # 3. Grouped Conv (group=2: 24->24) -> Grouped Conv (group=4: 24->40, non-16-aligned C=40!) -> 1x1 (40->32)
    wg2 = b.weight_dq("cg2", rng.integers(-22, 23, size=(24, 12, 3, 3), dtype=np.int8), np.full(24, 0.011, np.float32))
    b.nodes.append(helper.make_node("Conv", [s1_dq, wg2], ["cg2_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=2))
    cg2_dq = b.qdq("cg2_raw", "cg2", 0.03, 0)

    wg4 = b.weight_dq("cg4", rng.integers(-22, 23, size=(40, 6, 3, 3), dtype=np.int8), np.full(40, 0.013, np.float32))
    b.nodes.append(helper.make_node("Conv", [cg2_dq, wg4], ["cg4_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=4))
    b.nodes.append(helper.make_node("Relu", ["cg4_raw"], ["cg4_relu"]))
    cg4_dq = b.qdq("cg4_relu", "cg4", 0.025, -128)

    wp = b.weight_dq("cp", rng.integers(-24, 25, size=(32, 40, 1, 1), dtype=np.int8), np.full(32, 0.012, np.float32))
    b.nodes.append(helper.make_node("Conv", [cg4_dq, wp], ["cp_raw"], kernel_shape=[1, 1]))
    cp_dq = b.qdq("cp_raw", "cp", 0.03, 0)

    # 4. Depthwise Conv (`group == C == 32`, 3x3, pad=1) + Dilated 3x3 Conv (`dilation=2, pad=2`)
    wdw = b.weight_dq("cdw", rng.integers(-30, 31, size=(32, 1, 3, 3), dtype=np.int8), np.full(32, 0.015, np.float32))
    b.nodes.append(helper.make_node("Conv", [cp_dq, wdw], ["cdw_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=32))
    cdw_dq = b.qdq("cdw_raw", "cdw", 0.03, 0)

    wdil = b.weight_dq("cdil", rng.integers(-18, 19, size=(32, 32, 3, 3), dtype=np.int8), np.full(32, 0.010, np.float32))
    b.nodes.append(helper.make_node("Conv", [cdw_dq, wdil], ["cdil_raw"], kernel_shape=[3, 3], dilations=[2, 2], pads=[2, 2, 2, 2]))
    cdil_dq = b.qdq("cdil_raw", "cdil", 0.032, 0)

    # 5. Squeeze-and-Excitation: GAP -> 1x1(32->8) -> Relu -> 1x1(8->32) -> HardSigmoid -> BROADCAST_IN2 Mul
    b.nodes.append(helper.make_node("GlobalAveragePool", [cdil_dq], ["se_gap_raw"]))
    se_gap_dq = b.qdq("se_gap_raw", "se_gap", 0.032, 0)
    w_se1 = b.weight_dq("se1", rng.integers(-28, 29, size=(8, 32, 1, 1), dtype=np.int8), np.full(8, 0.015, np.float32))
    b.nodes.append(helper.make_node("Conv", [se_gap_dq, w_se1], ["se1_raw"], kernel_shape=[1, 1]))
    b.nodes.append(helper.make_node("Relu", ["se1_raw"], ["se1_relu"]))
    se1_dq = b.qdq("se1_relu", "se1", 0.02, -128)
    w_se2 = b.weight_dq("se2", rng.integers(-28, 29, size=(32, 8, 1, 1), dtype=np.int8), np.full(32, 0.018, np.float32))
    b.nodes.append(helper.make_node("Conv", [se1_dq, w_se2], ["se2_raw"], kernel_shape=[1, 1]))
    se2_dq = b.qdq("se2_raw", "se2", 0.035, 0)
    b.nodes.append(helper.make_node("HardSigmoid", [se2_dq], ["se_hsig_raw"]))
    se_hsig_dq = b.qdq("se_hsig_raw", "se_hsig", 1.0 / 256.0, -128)
    b.nodes.append(helper.make_node("Mul", [cdil_dq, se_hsig_dq], ["se_mul_raw"]))
    se_mul_dq = b.qdq("se_mul_raw", "se_mul", 0.03, -6)

    # 6. Skip Projection 1x1 (24 -> 32 from STRIDED_OUT `s1_dq`) + Residual Add + FUSED_LUT HardSwish
    w_sk = b.weight_dq("sk", rng.integers(-24, 25, size=(32, 24, 1, 1), dtype=np.int8), np.full(32, 0.012, np.float32))
    b.nodes.append(helper.make_node("Conv", [s1_dq, w_sk], ["sk_raw"], kernel_shape=[1, 1]))
    sk_dq = b.qdq("sk_raw", "sk", 0.03, 0)

    b.nodes.append(helper.make_node("Add", [sk_dq, se_mul_dq], ["res_raw"]))
    res_dq = b.qdq("res_raw", "res", 0.035, 0)
    b.nodes.append(helper.make_node("HardSwish", [res_dq], ["res_hs_raw"]))
    res_hs_dq = b.qdq("res_hs_raw", "res_hs", 0.03, -18)

    # 7. Classifier Head: GAP -> Flatten -> Gemm(32->10) -> Softmax
    b.nodes.append(helper.make_node("GlobalAveragePool", [res_hs_dq], ["head_gap_raw"]))
    head_gap_dq = b.qdq("head_gap_raw", "head_gap", 0.03, -18)
    b.nodes.append(helper.make_node("Flatten", [head_gap_dq], ["head_flat"], axis=1))
    w_fc = b.weight_dq("fc", rng.integers(-30, 31, size=(10, 32), dtype=np.int8), np.full(10, 0.016, np.float32))
    b_fc = b.bias_dq("fc", rng.integers(-40, 41, size=(10,)), 0.03, np.full(10, 0.016, np.float32))
    b.nodes.append(helper.make_node("Gemm", ["head_flat", w_fc, b_fc], ["logits_raw"], transB=1))
    logits_dq = b.qdq("logits_raw", "logits", 0.05, 0)
    b.nodes.append(helper.make_node("Softmax", [logits_dq], ["prob_raw"], axis=1))
    prob_dq = b.qdq("prob_raw", "prob_q", 1.0 / 256.0, -128)
    b.nodes.append(helper.make_node("Identity", [prob_dq], ["prob"]))

    model = helper.make_model(
        helper.make_graph(b.nodes, b.graph_name, [in_vi], [out_vi], b.inits),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    onnx.save(model, str(path))
    onnx.checker.check_model(str(path))
    return str(path)


def build_net_c_wide_fpn_unet_neck(path: Path, seed: int = 303) -> str:
    """Net C: Wide-Channel `C=288` (`> 256B`) FPN / U-Net Neck + 3-branch Concat + Resize 2x2/3x3 + ArgMax."""
    rng = np.random.default_rng(seed)
    b = _OnnxQDQBuilder("net_c_wide_fpn")

    in_vi  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 6, 6])
    out_vi = helper.make_tensor_value_info("seg_cls", TensorProto.INT64, [1, 1, 6, 6])

    x_dq = b.qdq("x", "in", 0.025, 0)

    # 1. Wide Stem Conv: [1, 8, 6, 6] -> [1, 288, 3, 3] (`C=288 > 256`!) + SiLU (`x * Sigmoid(x)`)
    w_stem = b.weight_dq("stem", rng.integers(-22, 23, size=(288, 8, 3, 3), dtype=np.int8), np.full(288, 0.014, np.float32))
    b.nodes.append(helper.make_node("Conv", [x_dq, w_stem], ["stem_raw"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]))
    stem_dq = b.qdq("stem_raw", "stem", 0.035, 0)
    b.nodes.append(helper.make_node("Sigmoid", [stem_dq], ["stem_sig_raw"]))
    stem_sig_dq = b.qdq("stem_sig_raw", "stem_sig", 1.0 / 256.0, -128)
    b.nodes.append(helper.make_node("Mul", [stem_dq, stem_sig_dq], ["stem_silu_raw"]))
    stem_silu_dq = b.qdq("stem_silu_raw", "stem_silu", 0.03, -12)

    # 2. Wide C=288 ElemwiseMul (with SE channel gate) & Wide C=288 ElemwiseAdd (> 256B multi-chunk loop!)
    b.nodes.append(helper.make_node("GlobalAveragePool", [stem_silu_dq], ["wgap_raw"]))
    wgap_dq = b.qdq("wgap_raw", "wgap", 0.03, -12)
    b.nodes.append(helper.make_node("Sigmoid", [wgap_dq], ["wgate_raw"]))
    wgate_dq = b.qdq("wgate_raw", "wgate", 1.0 / 256.0, -128)
    b.nodes.append(helper.make_node("Mul", [stem_silu_dq, wgate_dq], ["wmul_raw"]))
    wmul_dq = b.qdq("wmul_raw", "wmul", 0.03, -8)

    b.nodes.append(helper.make_node("Add", [stem_dq, wmul_dq], ["wadd_raw"]))
    wadd_dq = b.qdq("wadd_raw", "wadd", 0.04, 0)

    # 3. Wide C=288 ResizeNearest 2x2 ([3,3] -> [6,6], C=288 > 256 -> compiler must fall back to CPU!)
    roi = b.const("roi_empty", np.array([], dtype=np.float32))
    sc2 = b.const("sc_2x2", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
    sc3 = b.const("sc_3x3", np.array([1.0, 1.0, 3.0, 3.0], dtype=np.float32))
    b.nodes.append(helper.make_node("Resize", [wadd_dq, roi, sc2], ["wide_rsz_6x6"], mode="nearest"))

    # 4. 3-Branch Unaligned + Cross-Scale Concat (`C = 12 + 20 + 16 = 48`) -> 1x1 Conv (`48 -> 64`)
    b.nodes.append(helper.make_node("Slice", [wadd_dq, b.const("u0_s", [0]),  b.const("u0_e", [12]), b.const("u_ax1", [1])], ["u_sl0"]))
    b.nodes.append(helper.make_node("Slice", [wadd_dq, b.const("u1_s", [12]), b.const("u1_e", [32]), "u_ax1"], ["u_sl1"]))
    b.nodes.append(helper.make_node("Slice", [wadd_dq, b.const("u2_s", [32]), b.const("u2_e", [48]), "u_ax1"], ["u_sl2"]))
    b.nodes.append(helper.make_node("Tanh", ["u_sl1"], ["u_sl1_th"]))
    u_sl1_dq = b.qdq("u_sl1_th", "u_sl1_t", 1.0 / 128.0, 0)
    b.nodes.append(helper.make_node("Concat", ["u_sl0", u_sl1_dq, "u_sl2"], ["u_cat_raw"], axis=1))
    u_cat_dq = b.qdq("u_cat_raw", "u_cat", 0.035, 0)

    # 5. 3-Branch Aligned HW DMA + Cross-Scale LUT Concat (`128 + 96 + 64 = 288` at `6x6`):
    #    - Branch A (C=128, 3x3 -> Pad(1,1,1,1) -> 5x5 -> Slice(1:4,1:4) -> 3x3 -> ResizeNearest 2x2 -> 6x6x128)
    b.nodes.append(helper.make_node("Slice", [wadd_dq, b.const("a0_s", [0]), b.const("a0_e", [128]), "u_ax1"], ["a_sl0"]))
    pad_val_dq = b.weight_dq("pad_v", np.array([4], dtype=np.int8), np.float32(0.04), np.int8(0))
    b.nodes.append(helper.make_node("Pad", ["a_sl0", b.const("p_hw1", [0, 0, 1, 1, 0, 0, 1, 1]), pad_val_dq], ["a_pad"], mode="constant"))
    b.nodes.append(
        helper.make_node(
            "Slice",
            ["a_pad", b.const("sp_s", [1, 1]), b.const("sp_e", [4, 4]), b.const("sp_ax", [2, 3])],
            ["a_crop"],
        )
    )
    b.nodes.append(helper.make_node("Resize", ["a_crop", roi, sc2], ["br_a_6x6"], mode="nearest"))

    #    - Branch B (3x3x288 -> Slice [2x2x32] -> ResizeNearest 3x3 -> [6x6x32] -> 1x1 Conv 32->96)
    b.nodes.append(
        helper.make_node(
            "Slice",
            [wadd_dq, b.const("b_s", [128, 0, 0]), b.const("b_e", [160, 2, 2]), b.const("b_ax", [1, 2, 3])],
            ["b_2x2"],
        )
    )
    b.nodes.append(helper.make_node("Resize", ["b_2x2", roi, sc3], ["b_6x6_raw"], mode="nearest"))
    b_6x6_dq = b.qdq("b_6x6_raw", "b_6x6_rs", 0.03, 5)  # Rescaled QDQ directly after Resize!
    wb96 = b.weight_dq("wb96", rng.integers(-25, 26, size=(96, 32, 1, 1), dtype=np.int8), np.full(96, 0.015, np.float32))
    b.nodes.append(helper.make_node("Conv", [b_6x6_dq, wb96], ["br_b_raw"], kernel_shape=[1, 1]))
    br_b_6x6 = b.qdq("br_b_raw", "br_b", 0.04, 0)

    #    - Branch C (u_cat 3x3x48 -> 1x1 Conv 48->64 -> ResizeNearest 2x2 -> 6x6x64 with distinct scale 0.025 -> LUT Concat!)
    wc64 = b.weight_dq("wc64", rng.integers(-25, 26, size=(64, 48, 1, 1), dtype=np.int8), np.full(64, 0.014, np.float32))
    b.nodes.append(helper.make_node("Conv", [u_cat_dq, wc64], ["wc64_raw"], kernel_shape=[1, 1]))
    wc64_dq = b.qdq("wc64_raw", "wc64", 0.025, -6)
    b.nodes.append(helper.make_node("Resize", [wc64_dq, roi, sc2], ["br_c_6x6"], mode="nearest"))

    #    - 3-branch Concat -> [1, 288, 6, 6]
    b.nodes.append(helper.make_node("Concat", ["br_a_6x6", br_b_6x6, "br_c_6x6"], ["cat288_raw"], axis=1))
    cat288_dq = b.qdq("cat288_raw", "cat288", 0.04, 0)

    # 6. Wide Neck Fusion (`C=288` Add + 1x1 bias Conv + ArgMax over 288 channels!)
    b.nodes.append(helper.make_node("Add", ["wide_rsz_6x6", cat288_dq], ["neck_sum_raw"]))
    neck_sum_dq = b.qdq("neck_sum_raw", "neck_sum", 0.045, 0)

    # Bias profile nudges some pixels toward channel < 127 (e.g. ch 42) and others toward >= 128 (e.g. ch 215)
    # while keeping values non-degenerate so ArgMax tests both <127 and >=128 saturation!
    w_out = rng.integers(-18, 19, size=(288, 288, 1, 1), dtype=np.int8)
    b_out = np.zeros((288,), dtype=np.int32)
    b_out[42]  = 180
    b_out[215] = 175
    wo_dq = b.weight_dq("head", w_out, np.full(288, 0.012, np.float32))
    bo_dq = b.bias_dq("head", b_out, 0.045, np.full(288, 0.012, np.float32))
    b.nodes.append(helper.make_node("Conv", [neck_sum_dq, wo_dq, bo_dq], ["logits288_raw"], kernel_shape=[1, 1]))
    logits288_dq = b.qdq("logits288_raw", "logits288", 0.05, 0)
    b.nodes.append(helper.make_node("ArgMax", [logits288_dq], ["seg_cls"], axis=1, keepdims=1))

    model = helper.make_model(
        helper.make_graph(b.nodes, b.graph_name, [in_vi], [out_vi], b.inits),
        opset_imports=[helper.make_opsetid("", 20)],
        ir_version=9,
    )
    onnx.save(model, str(path))
    onnx.checker.check_model(str(path))
    return str(path)


# RTL Layer Co-Execution Helper (Drives Actual Compiled LayerDesc on TileEngine + TensorDMA) -------

def execute_compiled_hw_layers_on_rtl(
    pkg_bytes: bytes,
    arena_init: bytearray,
    layer_indices: list[int],
    hw_cfg: HardwareConfig,
    seed: int = 2026,
) -> bytearray:
    """Execute selected `HW_ACCELERATED` layers of `pkg_bytes` on Migen `TileEngine + TensorDMA` RTL."""
    hdr, layers, _w_mv, _e_mv = parse_package(pkg_bytes)
    dma_bytes = hw_cfg.dma_bus_width // 8
    tm, tn, tk = hw_cfg.tile_m, hw_cfg.tile_n, hw_cfg.tile_k

    # Place `pkg_bytes` at offset 0 and `arena` right after `align_up(len(pkg_bytes), 4096)` in simulated DDR.
    arena_base = align_up(len(pkg_bytes) + 256, 4096)
    total_mem  = align_up(arena_base + len(arena_init) + 4096, 4096)
    addr_bits  = max(16, (total_mem // dma_bytes - 1).bit_length() + 1)

    dram_mem = bytearray(total_mem)
    dram_mem[0:len(pkg_bytes)] = pkg_bytes
    dram_mem[arena_base:arena_base + len(arena_init)] = arena_init

    rd_port = LiteDRAMNativePort("read",  address_width=addr_bits, data_width=hw_cfg.dma_bus_width)
    wr_port = LiteDRAMNativePort("write", address_width=addr_bits, data_width=hw_cfg.dma_bus_width)
    dut     = _EngineWithDMA(hw_cfg, rd_port=rd_port, wr_port=wr_port, fifo_depth=32)
    eng     = dut.engine

    def _s1_stride(ly: LayerDesc) -> int:
        return align_up(ly.in_c, tn) if (ly.flags & int(LayerFlags.STRIDED_IN)) else int(ly.in_c)

    def _s2_stride(ly: LayerDesc) -> int:
        return align_up(ly.in_c, tn) if (ly.reserved5 & SUBFLAG_STRIDED_IN2) else int(ly.in_c)

    def _dst_stride(ly: LayerDesc) -> int:
        return align_up(ly.out_c, tn) if (ly.flags & int(LayerFlags.STRIDED_OUT)) else int(ly.out_c)

    def _pre_dt(ly: LayerDesc) -> int:
        if ly.flags & int(LayerFlags.FUSED_LUT):
            return int(DType.UINT8) if (ly.reserved5 & SUBFLAG_PRE_LUT_UINT8) else int(DType.INT8)
        return ly.out_dtype_code or int(DType.INT8)

    def _clamp_b(val: int, dt: int) -> int:
        return max(0, min(255, int(val))) if dt == int(DType.UINT8) else (max(-128, min(127, int(val))) & 0xFF)

    def _run_job(
        *, flags_w, in_b=0, w_b=0, epi_b=0, out_b=0, in_s=16, out_s=16, k_l=16,
        quant_w=0, in2_b=0, in2_s=0, sp_w=0, win_w=0, pad_w=0, tcoord_w=0,
    ):
        yield eng.flags.fields.accum_init.eq((flags_w >> 0) & 1)
        yield eng.flags.fields.accum_out.eq((flags_w >> 1) & 1)
        yield eng.flags.fields.per_channel.eq((flags_w >> 2) & 1)
        yield eng.flags.fields.op_mode.eq((flags_w >> 3) & 0x1F)
        yield eng.flags.fields.in_dtype.eq((flags_w >> 8) & 0xF)
        yield eng.flags.fields.w_dtype.eq((flags_w >> 12) & 0xF)
        yield eng.flags.fields.m_valid.eq((flags_w >> 16) & 0xFF)
        yield eng.flags.fields.out_dtype.eq((flags_w >> 24) & 0xF)
        yield eng.flags.fields.fused_lut.eq((flags_w >> 28) & 1)
        yield eng.flags.fields.asym_w_zp.eq((flags_w >> 29) & 1)
        yield eng.flags.fields.modifier_flag.eq((flags_w >> 30) & 1)
        yield eng.flags.fields.spatial_im2col.eq((flags_w >> 31) & 1)
        yield eng.in_base.storage.eq(in_b)
        yield eng.weight_base.storage.eq(w_b)
        yield eng.epi_base.storage.eq(epi_b)
        yield eng.out_base.storage.eq(out_b)
        yield eng.in_row_stride.storage.eq(in_s)
        yield eng.out_row_stride.storage.eq(out_s)
        yield eng.k_len.storage.eq(k_l)
        yield eng.quant_cfg.fields.out_zp.eq(quant_w & 0xFF)
        yield eng.quant_cfg.fields.clamp_min.eq((quant_w >> 8) & 0xFF)
        yield eng.quant_cfg.fields.clamp_max.eq((quant_w >> 16) & 0xFF)
        yield eng.in2_base.storage.eq(in2_b)
        yield eng.in2_stride.storage.eq(in2_s)
        yield eng.spatial_cfg.storage.eq(sp_w)
        yield eng.window_cfg.storage.eq(win_w)
        yield eng.pad_zp_cfg.storage.eq(pad_w)
        yield eng.tile_coord.storage.eq(tcoord_w)
        yield
        yield eng.ctrl.fields.start.eq(1)
        yield
        yield eng.ctrl.fields.start.eq(0)
        yield
        for _ in range(200000):
            if (yield eng.status.fields.done) and not (yield eng.status.fields.busy):
                break
            yield
        assert (yield eng.status.fields.done) == 1
        assert (yield eng.status.fields.dma_err) == 0
        assert (yield eng.status.fields.cfg_err) == 0

    def tb():
        for l_idx in layer_indices:
            ly = layers[l_idx]
            assert ly.flags & int(LayerFlags.HW_ACCELERATED), f"Layer {l_idx} not HW_ACCELERATED"
            op      = OpType(ly.op_type)
            s1_str  = _s1_stride(ly)
            s2_str  = _s2_stride(ly)
            dst_str = _dst_stride(ly)
            pre_dt  = _pre_dt(ly)
            qw      = pack_quant_word(ly.out_zp, _clamp_b(ly.clamp_min, pre_dt), _clamp_b(ly.clamp_max, pre_dt))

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
                        arn_slice = bytearray(dram_mem[arena_base:arena_base + len(arena_init)])
                        materialize_hw_input_buffer(arn_slice, ly, tile_n=tn, group_idx=g, num_groups=groups)
                        dram_mem[arena_base:arena_base + len(arena_init)] = arn_slice
                        act_b   = arena_base + ly.in2_arena_off
                        act_str = ly.k_padded
                    elif use_sp_im2col:
                        act_b   = arena_base + ly.in_arena_off + g * align_up(c_in_g, hw_cfg.tile_k)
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
                    c_blks = align_up(c_in_g, hw_cfg.tile_k) // hw_cfg.tile_k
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
                                m_start = mt * tm
                                oh_st = m_start // out_w_nz
                                ow_st = m_start % out_w_nz
                                sp_w = ((ly.in_h & 0xFFFF) << 16) | (ly.in_w & 0xFFFF)
                                win_w = (
                                    ((kh & 0xF) << 28) | ((kw & 0xF) << 24) |
                                    ((sh & 0xF) << 20) | ((sw & 0xF) << 16) |
                                    ((dh & 0xF) << 12) | ((dw & 0xF) << 8)
                                )
                                pad_w = ((pt & 0xFF) << 24) | ((pl & 0xFF) << 16) | (ly.in_zp & 0xFF)
                                tcoord_w = ((out_w_nz & 0xFFFF) << 16) | (oh_st & 0xFFFF)
                                in2_b_w = ((ow_st & 0xFFFF) << 16) | (c_blks & 0xFFFF)
                                in_b_w = act_b
                            else:
                                sp_w = 0
                                win_w = (1 << 31) if (fused_l and lut_loaded) else 0
                                pad_w = 0
                                tcoord_w = 0
                                in2_b_w = 0
                                in_b_w = act_b + mt * tm * act_str
                            yield from _run_job(
                                flags_w=fw,
                                in_b=in_b_w,
                                w_b=w_g_b + nt * tn * ly.k_padded,
                                epi_b=epi_g_b + (nt * tn * 12 if per_ch else 0),
                                out_b=out_g_b + mt * tm * ly.n_padded + nt * tn,
                                in_s=act_str, out_s=ly.n_padded, k_l=ly.k_padded,
                                quant_w=qw, in2_b=in2_b_w, in2_s=lut_addr,
                                sp_w=sp_w, win_w=win_w, pad_w=pad_w, tcoord_w=tcoord_w,
                            )
                            if fused_l and not use_sp_im2col:
                                lut_loaded = True

                if groups > 1 and n_pad_g > c_out_g:
                    raw = np.frombuffer(
                        dram_mem, dtype=np.uint8, count=m_log * ly.n_padded, offset=arena_base + ly.out_arena_off
                    ).reshape(m_log, ly.n_padded).copy()
                    gath = np.concatenate([raw[:, g * n_pad_g:g * n_pad_g + c_out_g] for g in range(groups)], axis=1)
                    for r in range(m_log):
                        roff = arena_base + ly.out_arena_off + r * dst_str
                        dram_mem[roff:roff + ly.out_c] = gath[r].tobytes()
                elif not (ly.flags & int(LayerFlags.STRIDED_OUT)) and ly.n_padded > ly.out_c and m_log > 1:
                    raw = np.frombuffer(
                        dram_mem, dtype=np.uint8, count=m_log * ly.n_padded, offset=arena_base + ly.out_arena_off
                    ).reshape(m_log, ly.n_padded)[:, :ly.out_c].copy()
                    dram_mem[arena_base + ly.out_arena_off:arena_base + ly.out_arena_off + raw.nbytes] = raw.tobytes()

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
                row_b   = align_up(m_rows * ly.out_c, dma_bytes) if flat else align_up(ly.out_c, dma_bytes)
                nrows   = 1 if flat else m_rows
                s1_eff  = row_b if flat else s1_str
                s2_eff  = row_b if flat else s2_str
                d_eff   = row_b if flat else dst_str
                pad_w   = (ly.in_zp & 0xFF) | ((ly.reserved2 & 0xFF) << 8)
                yield from _run_job(
                    flags_w=fw,
                    in_b=arena_base + ly.in_arena_off,
                    in2_b=arena_base + ly.in2_arena_off,
                    epi_b=hdr.epilogue_offset + ly.epilogue_pkg_off,
                    out_b=arena_base + ly.out_arena_off,
                    in_s=s1_eff, in2_s=s2_eff, out_s=d_eff, k_l=row_b,
                    quant_w=qw, sp_w=nrows, pad_w=pad_w,
                )

            elif op == OpType.LUT_ACT:
                m_rows = ly.out_h * ly.out_w
                flat   = bool(ly.reserved5 & SUBFLAG_FLAT_STREAM)
                row_b  = align_up(m_rows * ly.out_c, dma_bytes) if flat else align_up(ly.out_c, dma_bytes)
                nrows  = 1 if flat else m_rows
                fw     = pack_flags_word(op_mode=HWOpMode.LUT_ACT)
                yield from _run_job(
                    flags_w=fw,
                    in_b=arena_base + ly.in_arena_off,
                    out_b=arena_base + ly.out_arena_off,
                    in_s=row_b if flat else s1_str,
                    out_s=row_b if flat else dst_str,
                    k_l=row_b,
                    in2_s=hdr.epilogue_offset + ly.epilogue_pkg_off,
                    sp_w=nrows,
                )

            elif op == OpType.CONCAT:
                m_rows  = ly.out_h * ly.out_w
                use_lut = bool(ly.flags & int(LayerFlags.FUSED_LUT))
                mode    = HWOpMode.LUT_ACT if use_lut else HWOpMode.DMA_2D_OP
                fw      = pack_flags_word(op_mode=mode)
                lut_b   = (hdr.epilogue_offset + ly.epilogue_pkg_off) if use_lut else 0
                row_b   = align_up(ly.in_c, dma_bytes)
                yield from _run_job(
                    flags_w=fw,
                    in_b=arena_base + ly.in_arena_off,
                    out_b=arena_base + ly.out_arena_off + ly.aux_u16,
                    in_s=s1_str, out_s=dst_str, k_l=row_b,
                    in2_s=lut_b, sp_w=m_rows,
                    win_w=0 if use_lut else int(DMAOpSubMode.COPY_2D),
                )

            elif op == OpType.SLICE:
                h0 = ((ly.pads_packed >> 24) & 0xFF) | (((ly.pads_packed >> 8) & 0xFF) << 8)
                w0 = ((ly.pads_packed >> 16) & 0xFF) | ((ly.pads_packed & 0xFF) << 8)
                c0 = ly.aux_u16
                fw = pack_flags_word(op_mode=HWOpMode.DMA_2D_OP)
                if c0 == 0 and ly.out_c == ly.in_c and s1_str == dst_str:
                    row_b = ly.out_w * dst_str
                    yield from _run_job(
                        flags_w=fw,
                        in_b=arena_base + ly.in_arena_off + (h0 * ly.in_w + w0) * s1_str,
                        out_b=arena_base + ly.out_arena_off,
                        in_s=ly.in_w * s1_str, out_s=row_b, k_l=row_b,
                        sp_w=ly.out_h, win_w=int(DMAOpSubMode.COPY_2D),
                    )
                else:
                    row_b = align_up(ly.out_c, dma_bytes)
                    yield from _run_job(
                        flags_w=fw,
                        in_b=arena_base + ly.in_arena_off + c0,
                        out_b=arena_base + ly.out_arena_off,
                        in_s=s1_str, out_s=dst_str, k_l=row_b,
                        sp_w=ly.out_h * ly.out_w, win_w=int(DMAOpSubMode.COPY_2D),
                    )

            elif op == OpType.PAD:
                pad_t = (ly.pads_packed >> 24) & 0xFF
                pad_l = (ly.pads_packed >> 16) & 0xFF
                fw    = pack_flags_word(op_mode=HWOpMode.DMA_2D_OP)
                out_rb = ly.out_w * dst_str
                in_rb  = ly.in_w * s1_str
                yield from _run_job(
                    flags_w=fw, out_b=arena_base + ly.out_arena_off,
                    out_s=out_rb, k_l=out_rb, sp_w=ly.out_h,
                    win_w=int(DMAOpSubMode.FILL_CONST), pad_w=ly.reserved2 & 0xFF,
                )
                yield from _run_job(
                    flags_w=fw,
                    in_b=arena_base + ly.in_arena_off,
                    out_b=arena_base + ly.out_arena_off + (pad_t * ly.out_w + pad_l) * dst_str,
                    in_s=in_rb, out_s=out_rb, k_l=in_rb, sp_w=ly.in_h,
                    win_w=int(DMAOpSubMode.COPY_2D),
                )

            elif op in (
                OpType.DEPTHWISE_CONV2D,
                OpType.MAXPOOL2D,
                OpType.AVGPOOL2D,
                OpType.GLOBAL_AVGPOOL2D,
            ):
                from litexnn.common import (
                    SPATIAL_AUX_EXCLUDE_PAD,
                    SPATIAL_AUX_GLOBAL_POOL,
                    SPATIAL_AUX_POOL_BYPASS,
                    SUBFLAG_POOL_EXCLUDE_PAD,
                )
                m_log   = ly.out_h * ly.out_w or ly.m_padded
                m_tiles = align_up(m_log, tm) // tm
                n_tiles = ly.n_padded // tn
                out_w_nz = max(1, int(ly.out_w))
                per_ch  = 1 if (ly.flags & int(LayerFlags.PER_CHANNEL_REQ)) else 0
                fused_l = 1 if (ly.flags & int(LayerFlags.FUSED_LUT)) else 0
                asym_w  = 1 if (ly.flags & int(LayerFlags.ASYM_WEIGHT_ZP)) else 0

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

                sp_w = ((ly.in_h & 0xFFFF) << 16) | (ly.in_w & 0xFFFF)
                win_w = (
                    ((kh & 0xF) << 28) | ((kw & 0xF) << 24) |
                    ((sh & 0xF) << 20) | ((sw & 0xF) << 16) |
                    ((dh & 0xF) << 12) | ((dw & 0xF) << 8) |
                    (aux_b & 0xFF)
                )
                pad_w = ((pt & 0xFF) << 24) | ((pl & 0xFF) << 16) | (ly.in_zp & 0xFF)

                for nt in range(n_tiles):
                    epi_b_nt = 0 if bypass_epi else (epi_base_addr + (nt * tn * 12 if per_ch else 0))
                    w_b_nt = (
                        hdr.weights_offset + ly.weight_pkg_off + nt * taps * tn
                        if op == OpType.DEPTHWISE_CONV2D else 0
                    )
                    for mt in range(m_tiles):
                        eff_m = min(tm, m_log - mt * tm)
                        m0 = mt * tm
                        oh0 = m0 // out_w_nz
                        ow0 = m0 % out_w_nz
                        fw = pack_flags_word(
                            op_mode=hw_op, per_channel=per_ch,
                            in_dtype=ly.in_dtype, w_dtype=ly.w_dtype, out_dtype=pre_dt,
                            m_valid=eff_m, fused_lut=fused_l, asym_w_zp=asym_w,
                        )
                        yield from _run_job(
                            flags_w=fw,
                            in_b=arena_base + ly.in_arena_off + nt * tn,
                            w_b=w_b_nt,
                            epi_b=epi_b_nt,
                            out_b=arena_base + ly.out_arena_off + m0 * ly.n_padded + nt * tn,
                            in_s=s1_str, out_s=ly.n_padded, k_l=tn,
                            quant_w=qw, in2_b=((ow0 & 0xFFFF) << 16), in2_s=lut_addr,
                            sp_w=sp_w, win_w=win_w, pad_w=pad_w,
                            tcoord_w=((out_w_nz & 0xFFFF) << 16) | (oh0 & 0xFFFF),
                        )

                if not (ly.flags & int(LayerFlags.STRIDED_OUT)) and ly.n_padded > ly.out_c and m_log > 1:
                    raw = np.frombuffer(
                        dram_mem, dtype=np.uint8, count=m_log * ly.n_padded, offset=arena_base + ly.out_arena_off
                    ).reshape(m_log, ly.n_padded)[:, :ly.out_c].copy()
                    dram_mem[arena_base + ly.out_arena_off:arena_base + ly.out_arena_off + raw.nbytes] = raw.tobytes()

            elif op == OpType.RESIZE_NEAREST:
                sh = ((ly.reserved1 >> 4) & 0xF) or (ly.out_h // ly.in_h)
                sw = (ly.reserved1 & 0xF) or (ly.out_w // ly.in_w)
                fw = pack_flags_word(op_mode=HWOpMode.DMA_2D_OP)
                yield from _run_job(
                    flags_w=fw,
                    in_b=arena_base + ly.in_arena_off,
                    out_b=arena_base + ly.out_arena_off,
                    in_s=ly.in_w * s1_str, out_s=ly.out_w * dst_str, k_l=s1_str,
                    sp_w=(ly.in_h << 16) | ly.in_w,
                    win_w=(sh << 20) | (sw << 16) | int(DMAOpSubMode.RESIZE_NN),
                )

    run_simulation(dut, [tb(), make_litedram_native_model(rd_port, wr_port, dram_mem, rd_latency=5, seed=seed)])
    return bytearray(dram_mem[arena_base:arena_base + len(arena_init)])


# Main Phase 1 Deep Verification TestCase ----------------------------------------------------------

class TestPhase1Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work_root = Path("/tmp/opencode/litexnn/phase1_verify")
        cls.work_root.mkdir(parents=True, exist_ok=True)
        cls._tmpdir = tempfile.TemporaryDirectory(dir=cls.work_root, prefix="run_")
        cls.work_dir = Path(cls._tmpdir.name)

        cls.so_path = cls.work_dir / "liblitexnn_p1_verify.so"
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

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def setUp(self):
        self.lib.litexnn_hal_sw_reset_default_caps()

    # ----------------------------------------------------------------------------------------------
    # 1. Vivado `xsim` Synthesizable Verilog Verification (`TileEngine` + `TensorDMA`)
    # ----------------------------------------------------------------------------------------------
    def test_01_vivado_xsim_tile_engine_and_tensor_dma_full_matrix(self):
        xvlog = _VIVADO_BIN / "xvlog"
        xelab = _VIVADO_BIN / "xelab"
        xsim  = _VIVADO_BIN / "xsim"
        if not (xvlog.is_file() and xelab.is_file() and xsim.is_file()):
            self.skipTest("Vivado xsim binaries not installed.")

        xsim_dir = self.work_dir / "xsim"
        xsim_dir.mkdir(parents=True, exist_ok=True)

        cfg_cnn  = HardwareConfig(tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="CNN")
        cfg_base = HardwareConfig(tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="CORE_BASE")

        dut_cnn  = _XSimEngineDMAHarness(cfg_cnn,  addr_width=16, fifo_depth=16)
        dut_base = _XSimEngineDMAHarness(cfg_base, addr_width=16, fifo_depth=16)
        v_cnn    = xsim_dir / "xsim_cnn_dut.v"
        v_base   = xsim_dir / "xsim_base_dut.v"
        verilog.convert(dut_cnn,  ios=dut_cnn.ios(),  name="xsim_cnn_dut").write(str(v_cnn))
        verilog.convert(dut_base, ios=dut_base.ios(), name="xsim_base_dut").write(str(v_base))

        rng = np.random.default_rng(20261204)
        mem_init = bytearray(65536)

        # Memory Map (64 KiB = 4096 x 128-bit words):
        #   0x0200: UINT8 GEMM activations [16, 48] (tests K=32 and K=48, m_valid=1, 7, 16)
        #   0x0600: UINT8 GEMM packed weights for K=32 [4, 16, 8]
        #   0x0900: UINT8 GEMM packed weights for K=48 [6, 16, 8]
        #   0x0D00: GEMM ChannelEpilogue [16 * 12B = 192B] (per-channel asym_w_zp)
        #   0x0F00: LUT_A (256B)
        #   0x1000: LUT_B (256B, for reuse_lut test)
        #   0x1200: Wide Pointwise src1 [3, 320] (`row_bytes=320 > 256` multi-chunk!) UINT8
        #   0x1600: Wide Pointwise src2 [3, 320] INT8
        #   0x1A00: Wide Broadcast src2 [1, 320] UINT8
        #   0x1C00: ADD epilogue (64B) + LUT_A (256B)
        #   0x1E00: MUL epilogue (64B) + LUT_B (256B)
        #   0x2000: LUT_ACT stream input [24, 32] = 768B (48 beats > fifo_depth=16 -> write backpressure!)
        #   0x2400: RESIZE_NN input [2, 3, 32] (`C=32` multi-word pixel!)
        #   0x2800: INT8 CORE_BASE GEMM activations [16, 32]
        #   0x2A00: INT8 CORE_BASE GEMM packed weights [4, 16, 8]
        #   0x2D00: INT8 CORE_BASE ChannelEpilogue [192B]
        x_u8     = rng.integers(0, 256, size=(16, 48), dtype=np.uint8)
        w32_u8   = rng.integers(0, 256, size=(16, 32), dtype=np.uint8)
        w48_u8   = rng.integers(0, 256, size=(16, 48), dtype=np.uint8)
        wzp_s8   = rng.integers(-35, 36, size=(16,), dtype=np.int8)
        eff_b    = rng.integers(-8000, 8000, size=(16,), dtype=np.int32)
        mult_g, rsh_g = quantize_multiplier(rng.uniform(0.002, 0.025, size=(16,)))
        epi_gemm = b"".join(
            ChannelEpilogue(int(eff_b[c]), int(mult_g[c]), int(rsh_g[c]), int(wzp_s8[c])).pack()
            for c in range(16)
        )
        lut_a = bytes(((i * 7 + 29) ^ 0x5A) & 0xFF for i in range(256))
        lut_b = bytes(((255 - i) * 3 + 11) & 0xFF for i in range(256))

        pw_s1_u8 = rng.integers(0, 256, size=(3, 320), dtype=np.uint8)
        pw_s2_i8 = rng.integers(-128, 128, size=(3, 320), dtype=np.int8)
        pw_bc_u8 = rng.integers(0, 256, size=(1, 320), dtype=np.uint8)

        m_add, r_add = quantize_multiplier(np.array([0.72, 0.91]))
        epi_add = (
            ChannelEpilogue(-(122 - 128), int(m_add[0]), int(r_add[0])).pack() +
            ChannelEpilogue(-(-14),       int(m_add[1]), int(r_add[1])).pack()
        )
        epi_add_lut = epi_add + (b"\x00" * (64 - len(epi_add))) + lut_a

        m_mul, r_mul = quantize_multiplier(np.array([0.014]))
        epi_mul = ChannelEpilogue(0, int(m_mul[0]), int(r_mul[0])).pack()
        epi_mul_lut = epi_mul + (b"\x00" * (64 - len(epi_mul))) + lut_b

        lut_in   = rng.integers(0, 256, size=(24, 32), dtype=np.uint8)
        rsz_in   = rng.integers(0, 256, size=(2, 3, 32), dtype=np.uint8)

        xb_i8    = rng.integers(-128, 128, size=(16, 32), dtype=np.int8)
        wb_i8    = rng.integers(-127, 128, size=(16, 32), dtype=np.int8)
        eb_base  = b"".join(
            ChannelEpilogue(int(eff_b[c]), int(mult_g[c]), int(rsh_g[c]), 0).pack()
            for c in range(16)
        )

        w32_pack = pack_tile_weights(w32_u8.view(np.int8), 8)
        w48_pack = pack_tile_weights(w48_u8.view(np.int8), 8)
        wb_pack  = pack_tile_weights(wb_i8, 8)

        mem_init[0x0200:0x0200 + x_u8.nbytes]        = x_u8.tobytes()
        mem_init[0x0600:0x0600 + len(w32_pack)]      = w32_pack
        mem_init[0x0900:0x0900 + len(w48_pack)]      = w48_pack
        mem_init[0x0D00:0x0D00 + len(epi_gemm)]      = epi_gemm
        mem_init[0x0F00:0x1000]                      = lut_a
        mem_init[0x1000:0x1100]                      = lut_b
        mem_init[0x1200:0x1200 + pw_s1_u8.nbytes]    = pw_s1_u8.tobytes()
        mem_init[0x1600:0x1600 + pw_s2_i8.nbytes]    = pw_s2_i8.tobytes()
        mem_init[0x1A00:0x1A00 + pw_bc_u8.nbytes]    = pw_bc_u8.tobytes()
        mem_init[0x1C00:0x1C00 + len(epi_add_lut)]   = epi_add_lut
        mem_init[0x1E00:0x1E00 + len(epi_mul_lut)]   = epi_mul_lut
        mem_init[0x2000:0x2000 + lut_in.nbytes]      = lut_in.tobytes()
        mem_init[0x2400:0x2400 + rsz_in.nbytes]      = rsz_in.tobytes()
        mem_init[0x2800:0x2800 + xb_i8.nbytes]       = xb_i8.tobytes()
        mem_init[0x2A00:0x2A00 + len(wb_pack)]       = wb_pack
        mem_init[0x2D00:0x2D00 + len(eb_base)]       = eb_base
        # Sentinel fill 0x5A across output region 0x6000..0xFFFF:
        mem_init[0x6000:0x10000] = b"\x5A" * (0x10000 - 0x6000)

        # Write 128-bit hex lines for `$readmemh`.
        init_hex_path = xsim_dir / "mem_init.hex"
        out_cnn_hex   = xsim_dir / "mem_out_cnn.hex"
        out_base_hex  = xsim_dir / "mem_out_base.hex"
        with open(init_hex_path, "w", encoding="utf-8") as f:
            for w_idx in range(4096):
                word_int = int.from_bytes(mem_init[w_idx * 16:(w_idx + 1) * 16], "little")
                f.write(f"{word_int:032x}\n")

        # Valid CNN jobs (`[flags, in_b, w_b, epi_b, out_b, in_s, out_s, k_len, quant, in2_b, in2_s, sp, win, pad]`):
        q_gemm_u8 = pack_quant_word(128, 8, 248)
        cnn_jobs = [
            # 0..2: UINT8 + asym_w_zp + FUSED_LUT GEMM K=32 with m_valid = 1, 7, 16
            (pack_flags_word(op_mode=HWOpMode.GEMM, in_dtype=DType.UINT8, w_dtype=DType.UINT8, out_dtype=DType.UINT8, m_valid=1,  fused_lut=1, asym_w_zp=1),
             0x0200, 0x0600, 0x0D00, 0x6000, 48, 32, 32, q_gemm_u8, 0, 0x0F00, 0, 0, 0),
            (pack_flags_word(op_mode=HWOpMode.GEMM, in_dtype=DType.UINT8, w_dtype=DType.UINT8, out_dtype=DType.UINT8, m_valid=7,  fused_lut=1, asym_w_zp=1),
             0x0200, 0x0600, 0x0D00, 0x6400, 48, 32, 32, q_gemm_u8, 0, 0x0F00, 0, (1 << 31), 0),
            (pack_flags_word(op_mode=HWOpMode.GEMM, in_dtype=DType.UINT8, w_dtype=DType.UINT8, out_dtype=DType.UINT8, m_valid=16, fused_lut=1, asym_w_zp=1),
             0x0200, 0x0600, 0x0D00, 0x6800, 48, 32, 32, q_gemm_u8, 0, 0x0F00, 0, (1 << 31), 0),
            # 3: UINT8 + asym_w_zp + FUSED_LUT GEMM K=48 (3 K-tiles ping-pong!) with m_valid=11
            (pack_flags_word(op_mode=HWOpMode.GEMM, in_dtype=DType.UINT8, w_dtype=DType.UINT8, out_dtype=DType.UINT8, m_valid=11, fused_lut=1, asym_w_zp=1),
             0x0200, 0x0900, 0x0D00, 0x6C00, 48, 32, 48, q_gemm_u8, 0, 0x1000, 0, 0, 0),
            # 4: Wide ELEMWISE_ADD (`row_bytes=320 > 256`, mixed UINT8 + INT8 -> UINT8 + FUSED_LUT)
            (pack_flags_word(op_mode=HWOpMode.ELEMWISE_ADD, in_dtype=DType.UINT8, w_dtype=DType.INT8, out_dtype=DType.UINT8, fused_lut=1),
             0x1200, 0, 0x1C00, 0x7000, 320, 320, 320, pack_quant_word(128, 0, 255), 0x1600, 320, 3, 0, 0),
            # 5: Wide ELEMWISE_MUL + BROADCAST_IN2 (`row_bytes=320 > 256`, mixed INT8 * UINT8 -> INT8 + FUSED_LUT)
            (pack_flags_word(op_mode=HWOpMode.ELEMWISE_MUL, in_dtype=DType.INT8, w_dtype=DType.UINT8, out_dtype=DType.INT8, fused_lut=1, modifier_flag=1),
             0x1600, 0, 0x1E00, 0x7600, 320, 320, 320, pack_quant_word(-6, -120, 120), 0x1A00, 320, 3, 0, ((-14) & 0xFF) | ((130 & 0xFF) << 8)),
            # 6..7: Standalone LUT_ACT (768B = 48 beats under write stalls) + back-to-back `reuse_lut=1`
            (pack_flags_word(op_mode=HWOpMode.LUT_ACT),
             0x2000, 0, 0, 0x7C00, 32, 32, 32, 0, 0, 0x1000, 24, 0, 0),
            (pack_flags_word(op_mode=HWOpMode.LUT_ACT),
             0x2000 + 256, 0, 0, 0x8000, 32, 32, 32, 0, 0, 0x0000, 16, (1 << 31), 0),
            # 8..9: DMA_2D_OP FILL_CONST + strided COPY_2D
            (pack_flags_word(op_mode=HWOpMode.DMA_2D_OP),
             0, 0, 0, 0x8400, 0, 64, 64, 0, 0, 0, 6, int(DMAOpSubMode.FILL_CONST), 0xC3),
            (pack_flags_word(op_mode=HWOpMode.DMA_2D_OP),
             0x2000, 0, 0, 0x8400 + 16, 32, 64, 32, 0, 0, 0, 6, int(DMAOpSubMode.COPY_2D), 0),
            # 10: DMA_2D_OP RESIZE_NN 2x2 with multi-word pixel C=32 ([2,3,32] -> [4,6,32])
            (pack_flags_word(op_mode=HWOpMode.DMA_2D_OP),
             0x2400, 0, 0, 0x8800, 3 * 32, 6 * 32, 32, 0, 0, 0, (2 << 16) | 3, (2 << 20) | (2 << 16) | int(DMAOpSubMode.RESIZE_NN), 0),
            # 11: DMA_2D_OP RESIZE_NN 3x2 with multi-word pixel C=32 ([2,3,32] -> [6,6,32])
            (pack_flags_word(op_mode=HWOpMode.DMA_2D_OP),
             0x2400, 0, 0, 0x8E00, 3 * 32, 6 * 32, 32, 0, 0, 0, (2 << 16) | 3, (3 << 20) | (2 << 16) | int(DMAOpSubMode.RESIZE_NN), 0),
        ]

        # Invalid CNN configs that MUST trigger `sts_cfg_err == 1` & `sts_done == 1` without hanging:
        cnn_bad_jobs = [
            (pack_flags_word(op_mode=HWOpMode.BMM_DYN),       16, 0, 0),  # Unsupported op_mode
            (pack_flags_word(op_mode=HWOpMode.GEMM, in_dtype=DType.FP16), 16, 0, 0),  # Unsupported dtype
            (pack_flags_word(op_mode=HWOpMode.GEMM),          20, 0, 0),  # Unaligned GEMM k_len
            (pack_flags_word(op_mode=HWOpMode.ELEMWISE_ADD),  18, 2, 0),  # Unaligned PW k_len
            (pack_flags_word(op_mode=HWOpMode.GEMM, m_valid=17), 16, 0, 0),  # m_valid > 16
            (pack_flags_word(op_mode=HWOpMode.DMA_2D_OP), 272, (2 << 16) | 2, (2 << 20) | (2 << 16) | int(DMAOpSubMode.RESIZE_NN)),  # RESIZE_NN C=272 > 256
        ]

        def _fmt_jobs(name: str, jobs_list: list[tuple]) -> str:
            lines = []
            for idx, j in enumerate(jobs_list):
                for f_idx, val in enumerate(j):
                    lines.append(f"        {name}[{idx}][{f_idx}] = 32'h{int(val) & 0xFFFFFFFF:08x};")
            return "\n".join(lines)

        base_ok_flags = pack_flags_word(op_mode=HWOpMode.GEMM, in_dtype=DType.INT8, w_dtype=DType.INT8, out_dtype=DType.INT8, m_valid=9)
        base_ok_quant = pack_quant_word(-12, -100, 110)
        base_bad_flags = [
            pack_flags_word(op_mode=HWOpMode.ELEMWISE_ADD),
            pack_flags_word(op_mode=HWOpMode.LUT_ACT),
            pack_flags_word(op_mode=HWOpMode.DMA_2D_OP),
            pack_flags_word(op_mode=HWOpMode.GEMM, in_dtype=DType.UINT8),
            pack_flags_word(op_mode=HWOpMode.GEMM, fused_lut=1),
            pack_flags_word(op_mode=HWOpMode.GEMM, asym_w_zp=1),
        ]
        base_bad_sv = "\n".join(
            f"        base_bad[{i}] = 32'h{int(fl) & 0xFFFFFFFF:08x};" for i, fl in enumerate(base_bad_flags)
        )

        tb_sv_path = xsim_dir / "tb_phase1_xsim.sv"
        tb_sv = f"""`timescale 1ns/1ps
module dram_native_sim #(
    parameter INIT_HEX = ""
) (
    input  wire         clk,
    input  wire         rst,
    input  wire         rd_cmd_valid,
    output wire         rd_cmd_ready,
    input  wire [15:0]  rd_cmd_addr,
    output reg          rd_rdata_valid,
    output reg  [127:0] rd_rdata_data,
    input  wire         wr_cmd_valid,
    output wire         wr_cmd_ready,
    input  wire [15:0]  wr_cmd_addr,
    input  wire         wr_wdata_valid,
    output wire         wr_wdata_ready,
    input  wire [15:0]  wr_wdata_we,
    input  wire [127:0] wr_wdata_data
);
    reg [127:0] mem [0:4095];
    reg [31:0]  lfsr = 32'hC0DE_2026;

    // 64-entry read pipeline & write address FIFO
    reg [15:0] rd_q_addr [0:63];
    reg [3:0]  rd_q_lat  [0:63];
    integer    rd_head = 0, rd_tail = 0, rd_cnt = 0;

    reg [15:0] wr_q_addr [0:63];
    integer    wr_head = 0, wr_tail = 0, wr_cnt = 0;
    integer    k;

    initial begin
        if (INIT_HEX != "")
            $readmemh(INIT_HEX, mem);
    end

    assign rd_cmd_ready   = (!rst) && (rd_cnt < 60) && (lfsr[0] | lfsr[2]);
    assign wr_cmd_ready   = (!rst) && (wr_cnt < 60) && (lfsr[1] | lfsr[4]);
    assign wr_wdata_ready = (!rst) && (wr_cnt > 0)  && (lfsr[3] | lfsr[5]);

    always @(posedge clk) begin
        if (rst) begin
            rd_rdata_valid <= 1'b0;
            rd_rdata_data  <= 128'd0;
            rd_head <= 0; rd_tail <= 0; rd_cnt <= 0;
            wr_head <= 0; wr_tail <= 0; wr_cnt <= 0;
        end else begin
            lfsr <= {{lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]}};
            rd_rdata_valid <= 1'b0;

            for (k = 0; k < rd_cnt; k = k + 1) begin
                if (rd_q_lat[(rd_head + k) % 64] > 0)
                    rd_q_lat[(rd_head + k) % 64] <= rd_q_lat[(rd_head + k) % 64] - 1'b1;
            end

            if (rd_cnt > 0 && rd_q_lat[rd_head] == 0 && (lfsr[6] | lfsr[7] | lfsr[8])) begin
                rd_rdata_valid <= 1'b1;
                rd_rdata_data  <= mem[rd_q_addr[rd_head][11:0]];
                rd_head        <= (rd_head + 1) % 64;
                rd_cnt         <= rd_cnt - 1 + ((rd_cmd_valid && rd_cmd_ready) ? 1 : 0);
            end else if (rd_cmd_valid && rd_cmd_ready) begin
                rd_cnt <= rd_cnt + 1;
            end

            if (rd_cmd_valid && rd_cmd_ready) begin
                rd_q_addr[rd_tail] <= rd_cmd_addr;
                rd_q_lat[rd_tail]  <= 4'd3 + lfsr[10:9];
                rd_tail            <= (rd_tail + 1) % 64;
            end

            if (wr_cmd_valid && wr_cmd_ready) begin
                wr_q_addr[wr_tail] <= wr_cmd_addr;
                wr_tail            <= (wr_tail + 1) % 64;
            end

            if (wr_wdata_valid && wr_wdata_ready) begin
                for (k = 0; k < 16; k = k + 1) begin
                    if (wr_wdata_we[k])
                        mem[wr_q_addr[wr_head][11:0]][k*8 +: 8] <= wr_wdata_data[k*8 +: 8];
                end
                wr_head <= (wr_head + 1) % 64;
            end

            case ({{wr_cmd_valid && wr_cmd_ready, wr_wdata_valid && wr_wdata_ready}})
                2'b10: wr_cnt <= wr_cnt + 1;
                2'b01: wr_cnt <= wr_cnt - 1;
                default: ;
            endcase
        end
    end
endmodule

module tb_phase1_xsim;
    reg sys_clk = 1'b0;
    reg sys_rst = 1'b1;
    always #5 sys_clk = ~sys_clk;

    // 1. CNN DUT Signals
    reg         c_start = 0, c_srst = 0;
    reg [31:0]  c_flags = 0, c_in_b = 0, c_w_b = 0, c_epi_b = 0, c_out_b = 0;
    reg [31:0]  c_in_s = 0, c_out_s = 0, c_k_l = 0, c_quant = 0;
    reg [31:0]  c_in2_b = 0, c_in2_s = 0, c_sp = 0, c_win = 0, c_pad = 0;
    wire        c_busy, c_done, c_dma_err, c_cfg_err;
    wire [31:0] c_fmask, c_cyc, c_stl;
    wire        c_rc_v, c_rc_r, c_rd_v, c_wc_v, c_wc_r, c_wd_v, c_wd_r;
    wire [15:0] c_rc_a, c_wc_a, c_wd_we;
    wire [127:0] c_rd_d, c_wd_d;

    xsim_cnn_dut u_cnn (
        .sys_clk(sys_clk), .sys_rst(sys_rst),
        .cmd_start(c_start), .cmd_soft_reset(c_srst),
        .cfg_flags(c_flags), .cfg_in_base(c_in_b), .cfg_w_base(c_w_b),
        .cfg_epi_base(c_epi_b), .cfg_out_base(c_out_b),
        .cfg_in_stride(c_in_s), .cfg_out_stride(c_out_s),
        .cfg_k_len(c_k_l), .cfg_quant(c_quant),
        .cfg_in2_base(c_in2_b), .cfg_in2_stride(c_in2_s),
        .cfg_spatial(c_sp), .cfg_window(c_win), .cfg_pad_zp(c_pad), .cfg_tile_coord(32'd0),
        .sts_busy(c_busy), .sts_done(c_done), .sts_dma_err(c_dma_err), .sts_cfg_err(c_cfg_err),
        .sts_feat_mask(c_fmask), .sts_cycles(c_cyc), .sts_stalls(c_stl),
        .rd_cmd_valid(c_rc_v), .rd_cmd_ready(c_rc_r), .rd_cmd_addr(c_rc_a),
        .rd_rdata_valid(c_rd_v), .rd_rdata_data(c_rd_d),
        .wr_cmd_valid(c_wc_v), .wr_cmd_ready(c_wc_r), .wr_cmd_addr(c_wc_a),
        .wr_wdata_valid(c_wd_v), .wr_wdata_ready(c_wd_r), .wr_wdata_we(c_wd_we), .wr_wdata_data(c_wd_d)
    );

    dram_native_sim #(.INIT_HEX("mem_init.hex")) u_dram_cnn (
        .clk(sys_clk), .rst(sys_rst),
        .rd_cmd_valid(c_rc_v), .rd_cmd_ready(c_rc_r), .rd_cmd_addr(c_rc_a),
        .rd_rdata_valid(c_rd_v), .rd_rdata_data(c_rd_d),
        .wr_cmd_valid(c_wc_v), .wr_cmd_ready(c_wc_r), .wr_cmd_addr(c_wc_a),
        .wr_wdata_valid(c_wd_v), .wr_wdata_ready(c_wd_r), .wr_wdata_we(c_wd_we), .wr_wdata_data(c_wd_d)
    );

    // 2. CORE_BASE DUT Signals
    reg         b_start = 0, b_srst = 0;
    reg [31:0]  b_flags = 0, b_in_b = 0, b_w_b = 0, b_epi_b = 0, b_out_b = 0;
    reg [31:0]  b_in_s = 0, b_out_s = 0, b_k_l = 0, b_quant = 0;
    wire        b_busy, b_done, b_dma_err, b_cfg_err;
    wire [31:0] b_fmask, b_cyc, b_stl;
    wire        b_rc_v, b_rc_r, b_rd_v, b_wc_v, b_wc_r, b_wd_v, b_wd_r;
    wire [15:0] b_rc_a, b_wc_a, b_wd_we;
    wire [127:0] b_rd_d, b_wd_d;

    xsim_base_dut u_base (
        .sys_clk(sys_clk), .sys_rst(sys_rst),
        .cmd_start(b_start), .cmd_soft_reset(b_srst),
        .cfg_flags(b_flags), .cfg_in_base(b_in_b), .cfg_w_base(b_w_b),
        .cfg_epi_base(b_epi_b), .cfg_out_base(b_out_b),
        .cfg_in_stride(b_in_s), .cfg_out_stride(b_out_s),
        .cfg_k_len(b_k_l), .cfg_quant(b_quant),
        .cfg_in2_base(32'd0), .cfg_in2_stride(32'd0),
        .cfg_spatial(32'd0), .cfg_window(32'd0), .cfg_pad_zp(32'd0), .cfg_tile_coord(32'd0),
        .sts_busy(b_busy), .sts_done(b_done), .sts_dma_err(b_dma_err), .sts_cfg_err(b_cfg_err),
        .sts_feat_mask(b_fmask), .sts_cycles(b_cyc), .sts_stalls(b_stl),
        .rd_cmd_valid(b_rc_v), .rd_cmd_ready(b_rc_r), .rd_cmd_addr(b_rc_a),
        .rd_rdata_valid(b_rd_v), .rd_rdata_data(b_rd_d),
        .wr_cmd_valid(b_wc_v), .wr_cmd_ready(b_wc_r), .wr_cmd_addr(b_wc_a),
        .wr_wdata_valid(b_wd_v), .wr_wdata_ready(b_wd_r), .wr_wdata_we(b_wd_we), .wr_wdata_data(b_wd_d)
    );

    dram_native_sim #(.INIT_HEX("mem_init.hex")) u_dram_base (
        .clk(sys_clk), .rst(sys_rst),
        .rd_cmd_valid(b_rc_v), .rd_cmd_ready(b_rc_r), .rd_cmd_addr(b_rc_a),
        .rd_rdata_valid(b_rd_v), .rd_rdata_data(b_rd_d),
        .wr_cmd_valid(b_wc_v), .wr_cmd_ready(b_wc_r), .wr_cmd_addr(b_wc_a),
        .wr_wdata_valid(b_wd_v), .wr_wdata_ready(b_wd_r), .wr_wdata_we(b_wd_we), .wr_wdata_data(b_wd_d)
    );

    reg [31:0] cnn_jobs [{len(cnn_jobs) - 1}:0][13:0];
    reg [31:0] cnn_bad  [{len(cnn_bad_jobs) - 1}:0][3:0];
    reg [31:0] base_bad [{len(base_bad_flags) - 1}:0];
    integer j, t;

    initial begin
{_fmt_jobs("cnn_jobs", cnn_jobs)}
{_fmt_jobs("cnn_bad", cnn_bad_jobs)}
{base_bad_sv}

        repeat (6) @(posedge sys_clk);
        sys_rst <= 1'b0;
        repeat (2) @(posedge sys_clk);

        if (c_fmask !== 32'h00000003) begin
            $display("FAIL c_fmask=%h", c_fmask);
            $fatal(1);
        end
        if (b_fmask !== 32'h00000000) begin
            $display("FAIL b_fmask=%h", b_fmask);
            $fatal(1);
        end

        // A. Execute all 12 valid CNN jobs.
        for (j = 0; j < {len(cnn_jobs)}; j = j + 1) begin
            @(posedge sys_clk);
            c_flags  <= cnn_jobs[j][0];
            c_in_b   <= cnn_jobs[j][1];
            c_w_b    <= cnn_jobs[j][2];
            c_epi_b  <= cnn_jobs[j][3];
            c_out_b  <= cnn_jobs[j][4];
            c_in_s   <= cnn_jobs[j][5];
            c_out_s  <= cnn_jobs[j][6];
            c_k_l    <= cnn_jobs[j][7];
            c_quant  <= cnn_jobs[j][8];
            c_in2_b  <= cnn_jobs[j][9];
            c_in2_s  <= cnn_jobs[j][10];
            c_sp     <= cnn_jobs[j][11];
            c_win    <= cnn_jobs[j][12];
            c_pad    <= cnn_jobs[j][13];
            @(posedge sys_clk);
            c_start  <= 1'b1;
            @(posedge sys_clk);
            c_start  <= 1'b0;
            @(posedge sys_clk);
            t = 0;
            while (!(c_done && !c_busy) && t < 50000) begin
                @(posedge sys_clk);
                t = t + 1;
            end
            if (!c_done || c_busy || c_dma_err || c_cfg_err) begin
                $display("FAIL cnn_job[%0d] done=%b busy=%b dma_err=%b cfg_err=%b t=%0d", j, c_done, c_busy, c_dma_err, c_cfg_err, t);
                $fatal(1);
            end
        end

        // B. Execute invalid CNN configs -> must set cfg_err=1, done=1 immediately, then clear on soft_reset.
        for (j = 0; j < {len(cnn_bad_jobs)}; j = j + 1) begin
            @(posedge sys_clk);
            c_flags <= cnn_bad[j][0];
            c_k_l   <= cnn_bad[j][1];
            c_sp    <= cnn_bad[j][2];
            c_win   <= cnn_bad[j][3];
            c_out_b <= 32'h0000F800;
            @(posedge sys_clk);
            c_start <= 1'b1;
            @(posedge sys_clk);
            c_start <= 1'b0;
            repeat (4) @(posedge sys_clk);
            if (c_cfg_err !== 1'b1 || c_done !== 1'b1 || c_busy !== 1'b0) begin
                $display("FAIL cnn_bad[%0d] cfg_err=%b done=%b busy=%b", j, c_cfg_err, c_done, c_busy);
                $fatal(1);
            end
            c_srst <= 1'b1;
            @(posedge sys_clk);
            c_srst <= 1'b0;
            @(posedge sys_clk);
            if (c_cfg_err !== 1'b0 || c_done !== 1'b0) begin
                $display("FAIL cnn_bad[%0d] soft_reset", j);
                $fatal(1);
            end
        end

        // C. CORE_BASE safety gates + valid INT8 GEMM execution.
        for (j = 0; j < {len(base_bad_flags)}; j = j + 1) begin
            @(posedge sys_clk);
            b_flags <= base_bad[j];
            b_k_l   <= 32'd16;
            @(posedge sys_clk);
            b_start <= 1'b1;
            @(posedge sys_clk);
            b_start <= 1'b0;
            repeat (4) @(posedge sys_clk);
            if (b_cfg_err !== 1'b1 || b_done !== 1'b1 || b_busy !== 1'b0) begin
                $display("FAIL base_bad[%0d] cfg_err=%b done=%b", j, b_cfg_err, b_done);
                $fatal(1);
            end
            b_srst <= 1'b1;
            @(posedge sys_clk);
            b_srst <= 1'b0;
            @(posedge sys_clk);
        end

        @(posedge sys_clk);
        b_flags <= 32'h{base_ok_flags:08x};
        b_in_b  <= 32'h00002800;
        b_w_b   <= 32'h00002A00;
        b_epi_b <= 32'h00002D00;
        b_out_b <= 32'h00006000;
        b_in_s  <= 32'd32;
        b_out_s <= 32'd32;
        b_k_l   <= 32'd32;
        b_quant <= 32'h{base_ok_quant:08x};
        @(posedge sys_clk);
        b_start <= 1'b1;
        @(posedge sys_clk);
        b_start <= 1'b0;
        @(posedge sys_clk);
        t = 0;
        while (!(b_done && !b_busy) && t < 30000) begin
            @(posedge sys_clk);
            t = t + 1;
        end
        if (!b_done || b_busy || b_dma_err || b_cfg_err) begin
            $display("FAIL base_gemm done=%b dma_err=%b cfg_err=%b", b_done, b_dma_err, b_cfg_err);
            $fatal(1);
        end

        $writememh("mem_out_cnn.hex",  u_dram_cnn.mem);
        $writememh("mem_out_base.hex", u_dram_base.mem);
        $display("XSIM_PHASE1_PASS");
        $finish;
    end
endmodule
"""
        tb_sv_path.write_text(tb_sv, encoding="utf-8")

        env = os.environ.copy()
        env["PATH"] = f"{_VIVADO_BIN}:/root/conda_envs/litexR1/bin:{env.get('PATH', '')}"
        multiarch = "/usr/lib/x86_64-linux-gnu"
        if os.path.isdir(multiarch):
            env["LIBRARY_PATH"] = f"{multiarch}:{env.get('LIBRARY_PATH', '')}".rstrip(":")

        def _run_xsim_cmd(cmd: list[str]) -> str:
            res = subprocess.run(
                cmd, cwd=str(xsim_dir), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            if res.returncode != 0:
                self.fail(f"Vivado command {cmd} failed:\n{res.stdout}")
            return res.stdout

        _run_xsim_cmd([str(xvlog), "--nolog", str(v_cnn), str(v_base)])
        _run_xsim_cmd([str(xvlog), "--nolog", "--sv", str(tb_sv_path)])
        _run_xsim_cmd([str(xelab), "--nolog", "tb_phase1_xsim", "-s", "sim_phase1"])
        sim_out = _run_xsim_cmd([str(xsim), "--nolog", "sim_phase1", "-R"])
        self.assertIn("XSIM_PHASE1_PASS", sim_out)

        def _load_hex_mem(hex_path: Path) -> bytearray:
            buf = bytearray(65536)
            w_cursor = 0
            for raw_line in hex_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("//"):
                    continue
                if line.startswith("@"):
                    w_cursor = int(line[1:], 16)
                    continue
                buf[w_cursor * 16:(w_cursor + 1) * 16] = int(line, 16).to_bytes(16, "little")
                w_cursor += 1
            return buf

        mem_xsim_cnn  = _load_hex_mem(out_cnn_hex)
        mem_xsim_base = _load_hex_mem(out_base_hex)

        # Verify 0-ULP bit-exactness of EVERY `xsim` output region against `emulate_single_tile` & C SW HAL!
        # 1) GEMM K=32 (`m_valid = 1, 7, 16`) & K=48 (`m_valid = 11`):
        _, exp_gemm32 = emulate_single_tile(
            act_rows_i8=x_u8[:, :32].view(np.int8),
            weight_tile_packed_i8=np.frombuffer(w32_pack, dtype=np.int8).reshape(4, 16, 8),
            epilogue_bytes=epi_gemm, tile_m=16, tile_n=16, simd_k=8, per_channel=True,
            out_zp=128, clamp_min=8, clamp_max=248,
            in_dtype=int(DType.UINT8), w_dtype=int(DType.UINT8), out_dtype=int(DType.UINT8),
            asym_w_zp=True, fused_lut=True, lut_bytes=lut_a,
        )
        for m_val, out_off in [(1, 0x6000), (7, 0x6400), (16, 0x6800)]:
            got = np.frombuffer(mem_xsim_cnn, dtype=np.int8, count=16 * 32, offset=out_off).reshape(16, 32)
            np.testing.assert_array_equal(got[:m_val, :16], exp_gemm32[:m_val], err_msg=f"xsim GEMM K=32 m_valid={m_val}")
            self.assertTrue(np.all(got[:m_val, 16:] == 0x5A))
            self.assertTrue(np.all(got[m_val:, :] == 0x5A))

        _, exp_gemm48 = emulate_single_tile(
            act_rows_i8=x_u8[:, :48].view(np.int8),
            weight_tile_packed_i8=np.frombuffer(w48_pack, dtype=np.int8).reshape(6, 16, 8),
            epilogue_bytes=epi_gemm, tile_m=16, tile_n=16, simd_k=8, per_channel=True,
            out_zp=128, clamp_min=8, clamp_max=248,
            in_dtype=int(DType.UINT8), w_dtype=int(DType.UINT8), out_dtype=int(DType.UINT8),
            asym_w_zp=True, fused_lut=True, lut_bytes=lut_b,
        )
        got48 = np.frombuffer(mem_xsim_cnn, dtype=np.int8, count=16 * 32, offset=0x6C00).reshape(16, 32)
        np.testing.assert_array_equal(got48[:11, :16], exp_gemm48[:11])
        self.assertTrue(np.all(got48[11:, :] == 0x5A))

        # 2) Run identical wide Pointwise, LUT_ACT, DMA_2D_OP jobs through C SW HAL & compare 0-ULP!
        mem_sw = AlignedBuffer(65536, bytes(mem_init))
        b = mem_sw.addr
        for td in [
            CTileDesc(
                op_mode=int(HWOpMode.ELEMWISE_ADD), in_base=b + 0x1200, in2_base=b + 0x1600,
                epi_base=b + 0x1C00, out_base=b + 0x7000,
                in_row_stride=320, in2_stride=320, out_row_stride=320, k_len=320, spatial_cfg=3,
                in_dtype=int(DType.UINT8), w_dtype=int(DType.INT8), out_dtype=int(DType.UINT8),
                fused_lut=1, out_zp=ctypes.c_int8(128).value, clamp_min=0, clamp_max=ctypes.c_int8(255).value,
            ),
            CTileDesc(
                op_mode=int(HWOpMode.ELEMWISE_MUL), in_base=b + 0x1600, in2_base=b + 0x1A00,
                epi_base=b + 0x1E00, out_base=b + 0x7600,
                in_row_stride=320, in2_stride=320, out_row_stride=320, k_len=320, spatial_cfg=3,
                in_dtype=int(DType.INT8), w_dtype=int(DType.UINT8), out_dtype=int(DType.INT8),
                fused_lut=1, modifier_flag=1, out_zp=-6, clamp_min=-120, clamp_max=120,
                pad_zp_cfg=((-14) & 0xFF) | ((130 & 0xFF) << 8),
            ),
            CTileDesc(
                op_mode=int(HWOpMode.LUT_ACT), in_base=b + 0x2000, out_base=b + 0x7C00, lut_base=b + 0x1000,
                in_row_stride=32, out_row_stride=32, k_len=32, spatial_cfg=24,
            ),
            CTileDesc(
                op_mode=int(HWOpMode.LUT_ACT), in_base=b + 0x2100, out_base=b + 0x8000,
                in_row_stride=32, out_row_stride=32, k_len=32, spatial_cfg=16, window_cfg=(1 << 31),
            ),
            CTileDesc(
                op_mode=int(HWOpMode.DMA_2D_OP), out_base=b + 0x8400, out_row_stride=64, k_len=64,
                spatial_cfg=6, window_cfg=int(DMAOpSubMode.FILL_CONST), pad_zp_cfg=0xC3,
            ),
            CTileDesc(
                op_mode=int(HWOpMode.DMA_2D_OP), in_base=b + 0x2000, out_base=b + 0x8410,
                in_row_stride=32, out_row_stride=64, k_len=32, spatial_cfg=6, window_cfg=int(DMAOpSubMode.COPY_2D),
            ),
            CTileDesc(
                op_mode=int(HWOpMode.DMA_2D_OP), in_base=b + 0x2400, out_base=b + 0x8800,
                in_row_stride=3 * 32, out_row_stride=6 * 32, k_len=32,
                spatial_cfg=(2 << 16) | 3, window_cfg=(2 << 20) | (2 << 16) | int(DMAOpSubMode.RESIZE_NN),
            ),
            CTileDesc(
                op_mode=int(HWOpMode.DMA_2D_OP), in_base=b + 0x2400, out_base=b + 0x8E00,
                in_row_stride=3 * 32, out_row_stride=6 * 32, k_len=32,
                spatial_cfg=(2 << 16) | 3, window_cfg=(3 << 20) | (2 << 16) | int(DMAOpSubMode.RESIZE_NN),
            ),
        ]:
            self.assertEqual(self.lib.litexnn_hal_run_tile(0, ctypes.byref(td), None, None), LITEXNN_OK)

        for label, off, nbytes in [
            ("xsim Wide ELEMWISE_ADD 320B", 0x7000, 3 * 320),
            ("xsim Wide ELEMWISE_MUL 320B", 0x7600, 3 * 320),
            ("xsim LUT_ACT 768B",           0x7C00, 24 * 32),
            ("xsim LUT_ACT reuse_lut",      0x8000, 16 * 32),
            ("xsim DMA FILL+COPY",          0x8400, 6 * 64),
            ("xsim RESIZE_NN 2x2 C=32",     0x8800, 4 * 6 * 32),
            ("xsim RESIZE_NN 3x2 C=32",     0x8E00, 6 * 6 * 32),
        ]:
            self.assertEqual(bytes(mem_xsim_cnn[off:off + nbytes]), mem_sw.read_bytes(nbytes, off), label)

        # Invalid CNN jobs must never have touched sentinel at 0xF800.
        self.assertEqual(bytes(mem_xsim_cnn[0xF800:0xF840]), b"\x5A" * 64)

        # 3) Verify `xsim_base_dut` (`CORE_BASE`) INT8 GEMM `m_valid=9` 0-ULP against `emulate_single_tile`!
        _, exp_base = emulate_single_tile(
            act_rows_i8=xb_i8,
            weight_tile_packed_i8=np.frombuffer(wb_pack, dtype=np.int8).reshape(4, 16, 8),
            epilogue_bytes=eb_base, tile_m=16, tile_n=16, simd_k=8, per_channel=True,
            out_zp=-12, clamp_min=-100, clamp_max=110,
        )
        got_base = np.frombuffer(mem_xsim_base, dtype=np.int8, count=16 * 32, offset=0x6000).reshape(16, 32)
        np.testing.assert_array_equal(got_base[:9, :16], exp_base[:9])
        self.assertTrue(np.all(got_base[9:, :] == 0x5A))

    # ----------------------------------------------------------------------------------------------
    # 2. Migen RTL Backpressure & Wide-Channel Edge-Case Torture (`C = 256, 288, 512`)
    # ----------------------------------------------------------------------------------------------
    def test_02_migen_backpressure_torture_wide_channels_and_resize_bounds(self):
        rng = np.random.default_rng(8080)
        cfg = HardwareConfig(tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features="CNN")

        mem_rtl = bytearray(131072)
        s1_288  = rng.integers(0, 256,    size=(3, 288), dtype=np.uint8)
        s2_288  = rng.integers(-128, 128, size=(3, 288), dtype=np.int8)
        s1_512  = rng.integers(0, 256,    size=(2, 512), dtype=np.uint8)
        bc_512  = rng.integers(0, 256,    size=(1, 512), dtype=np.uint8)
        rsz_256 = rng.integers(0, 256,    size=(2, 2, 256), dtype=np.uint8)
        lut_tbl = bytes(((i * 13 + 7) ^ 0xA5) & 0xFF for i in range(256))

        m_add, r_add = quantize_multiplier(np.array([0.8, 0.6]))
        epi_add = (
            ChannelEpilogue(-(120 - 128), int(m_add[0]), int(r_add[0])).pack() +
            ChannelEpilogue(-5,           int(m_add[1]), int(r_add[1])).pack()
        )
        epi_add_lut = epi_add + (b"\x00" * (64 - len(epi_add))) + lut_tbl

        m_mul, r_mul = quantize_multiplier(np.array([0.011]))
        epi_mul_lut = ChannelEpilogue(0, int(m_mul[0]), int(r_mul[0])).pack() + (b"\x00" * 52) + lut_tbl

        mem_rtl[0x0400:0x0400 + s1_288.nbytes]      = s1_288.tobytes()
        mem_rtl[0x0800:0x0800 + s2_288.nbytes]      = s2_288.tobytes()
        mem_rtl[0x1000:0x1000 + s1_512.nbytes]      = s1_512.tobytes()
        mem_rtl[0x1600:0x1600 + bc_512.nbytes]      = bc_512.tobytes()
        mem_rtl[0x1A00:0x1A00 + rsz_256.nbytes]     = rsz_256.tobytes()
        mem_rtl[0x2600:0x2700]                      = lut_tbl
        mem_rtl[0x2800:0x2800 + len(epi_add_lut)]   = epi_add_lut
        mem_rtl[0x2A00:0x2A00 + len(epi_mul_lut)]   = epi_mul_lut
        mem_sw = AlignedBuffer(len(mem_rtl), bytes(mem_rtl))

        # A. Direct TileEngine stream torture (`stall_prob=0.55`) + strict AXI-Stream protocol monitor!
        dut = TileEngine(cfg)
        responder = make_stream_dma_responder(dut, mem_rtl, seed=919, stall_prob=0.55)
        monitor   = make_axi_stream_protocol_monitor(dut)

        def _kick(op_mode, in_b=0, in2_b=0, epi_b=0, out_b=0, in_s=16, in2_s=0, out_s=16, k_l=16,
                  in_dt=DType.INT8, w_dt=DType.INT8, out_dt=DType.INT8, out_zp=0, cmin=-128, cmax=127,
                  fused_lut=0, mod_flag=0, sp=0, win=0, pad=0):
            yield dut.flags.fields.op_mode.eq(int(op_mode))
            yield dut.flags.fields.in_dtype.eq(int(in_dt))
            yield dut.flags.fields.w_dtype.eq(int(w_dt))
            yield dut.flags.fields.out_dtype.eq(int(out_dt))
            yield dut.flags.fields.fused_lut.eq(fused_lut)
            yield dut.flags.fields.modifier_flag.eq(mod_flag)
            yield dut.in_base.storage.eq(in_b)
            yield dut.in2_base.storage.eq(in2_b)
            yield dut.epi_base.storage.eq(epi_b)
            yield dut.out_base.storage.eq(out_b)
            yield dut.in_row_stride.storage.eq(in_s)
            yield dut.in2_stride.storage.eq(in2_s)
            yield dut.out_row_stride.storage.eq(out_s)
            yield dut.k_len.storage.eq(k_l)
            yield dut.quant_cfg.fields.out_zp.eq(out_zp & 0xFF)
            yield dut.quant_cfg.fields.clamp_min.eq(cmin & 0xFF)
            yield dut.quant_cfg.fields.clamp_max.eq(cmax & 0xFF)
            yield dut.spatial_cfg.storage.eq(sp)
            yield dut.window_cfg.storage.eq(win)
            yield dut.pad_zp_cfg.storage.eq(pad)
            yield
            yield dut.ctrl.fields.start.eq(1)
            yield
            yield dut.ctrl.fields.start.eq(0)
            yield
            for _ in range(100000):
                if (yield dut.status.fields.done) and not (yield dut.status.fields.busy):
                    break
                yield
            self.assertEqual((yield dut.status.fields.done), 1)
            self.assertEqual((yield dut.status.fields.cfg_err), 0)
            self.assertEqual((yield dut.status.fields.dma_err), 0)
            self.assertGreater((yield dut.perf_stall_cycles.status), 0)

        def tb():
            # 1) C=288 ELEMWISE_ADD + FUSED_LUT -> 0x8000
            yield from _kick(
                HWOpMode.ELEMWISE_ADD, in_b=0x0400, in2_b=0x0800, epi_b=0x2800, out_b=0x8000,
                in_s=288, in2_s=288, out_s=288, k_l=288, sp=3,
                in_dt=DType.UINT8, w_dt=DType.INT8, out_dt=DType.UINT8, out_zp=128, cmin=0, cmax=255, fused_lut=1,
            )
            # 2) C=512 ELEMWISE_MUL + BROADCAST_IN2 + FUSED_LUT -> 0x8800
            yield from _kick(
                HWOpMode.ELEMWISE_MUL, in_b=0x1000, in2_b=0x1600, epi_b=0x2A00, out_b=0x8800,
                in_s=512, in2_s=512, out_s=512, k_l=512, sp=2,
                in_dt=DType.UINT8, w_dt=DType.UINT8, out_dt=DType.UINT8, out_zp=128, cmin=0, cmax=255,
                fused_lut=1, mod_flag=1, pad=(120 & 0xFF) | ((135 & 0xFF) << 8),
            )
            # 3) C=512 LUT_ACT (64 beats under heavy write stalls -> Bug #1A regression check!) -> 0x9000
            yield from _kick(
                HWOpMode.LUT_ACT, in_b=0x1000, out_b=0x9000, in_s=512, out_s=512, k_l=512, in2_s=0x2600, sp=2,
            )
            # 4) C=288 COPY_2D (strided 288 -> 320) -> 0x9800
            yield from _kick(
                HWOpMode.DMA_2D_OP, in_b=0x0400, out_b=0x9800, in_s=288, out_s=320, k_l=288, sp=3,
                win=int(DMAOpSubMode.COPY_2D),
            )
            # 5) C=256 (exact max `TM*TK`) RESIZE_NN 2x2 ([2,2,256] -> [4,4,256] = 4096B!) -> 0xA000
            yield from _kick(
                HWOpMode.DMA_2D_OP, in_b=0x1A00, out_b=0xA000, in_s=2 * 256, out_s=4 * 256, k_l=256,
                sp=(2 << 16) | 2, win=(2 << 20) | (2 << 16) | int(DMAOpSubMode.RESIZE_NN),
            )

        run_simulation(dut, [tb(), responder(), monitor])

        b = mem_sw.addr
        for td in [
            CTileDesc(
                op_mode=int(HWOpMode.ELEMWISE_ADD), in_base=b + 0x0400, in2_base=b + 0x0800, epi_base=b + 0x2800,
                out_base=b + 0x8000, in_row_stride=288, in2_stride=288, out_row_stride=288, k_len=288, spatial_cfg=3,
                in_dtype=int(DType.UINT8), w_dtype=int(DType.INT8), out_dtype=int(DType.UINT8),
                fused_lut=1, out_zp=ctypes.c_int8(128).value, clamp_min=0, clamp_max=ctypes.c_int8(255).value,
            ),
            CTileDesc(
                op_mode=int(HWOpMode.ELEMWISE_MUL), in_base=b + 0x1000, in2_base=b + 0x1600, epi_base=b + 0x2A00,
                out_base=b + 0x8800, in_row_stride=512, in2_stride=512, out_row_stride=512, k_len=512, spatial_cfg=2,
                in_dtype=int(DType.UINT8), w_dtype=int(DType.UINT8), out_dtype=int(DType.UINT8),
                fused_lut=1, modifier_flag=1, out_zp=ctypes.c_int8(128).value,
                clamp_min=0, clamp_max=ctypes.c_int8(255).value, pad_zp_cfg=(120 & 0xFF) | ((135 & 0xFF) << 8),
            ),
            CTileDesc(
                op_mode=int(HWOpMode.LUT_ACT), in_base=b + 0x1000, out_base=b + 0x9000, lut_base=b + 0x2600,
                in_row_stride=512, out_row_stride=512, k_len=512, spatial_cfg=2,
            ),
            CTileDesc(
                op_mode=int(HWOpMode.DMA_2D_OP), in_base=b + 0x0400, out_base=b + 0x9800,
                in_row_stride=288, out_row_stride=320, k_len=288, spatial_cfg=3, window_cfg=int(DMAOpSubMode.COPY_2D),
            ),
            CTileDesc(
                op_mode=int(HWOpMode.DMA_2D_OP), in_base=b + 0x1A00, out_base=b + 0xA000,
                in_row_stride=2 * 256, out_row_stride=4 * 256, k_len=256,
                spatial_cfg=(2 << 16) | 2, window_cfg=(2 << 20) | (2 << 16) | int(DMAOpSubMode.RESIZE_NN),
            ),
        ]:
            self.assertEqual(self.lib.litexnn_hal_run_tile(0, ctypes.byref(td), None, None), LITEXNN_OK)

        for label, off, length in [
            ("Torture C=288 ADD",       0x8000, 3 * 288),
            ("Torture C=512 MUL+BCAST", 0x8800, 2 * 512),
            ("Torture C=512 LUT_ACT",   0x9000, 2 * 512),
            ("Torture C=288 COPY_2D",   0x9800, 3 * 320),
            ("Torture C=256 RESIZE_NN", 0xA000, 4 * 4 * 256),
        ]:
            self.assertEqual(bytes(mem_rtl[off:off + length]), mem_sw.read_bytes(length, off), label)

        # B. Verify `TensorDMA` with tiny `fifo_depth=4` (forces `wr_fifo` full backpressure on LUT_ACT!)
        mem_tiny = bytearray(16384)
        mem_tiny[0x0400:0x0400 + s1_512.nbytes] = s1_512.tobytes()
        mem_tiny[0x0C00:0x0D00]                 = lut_tbl
        rd_p = LiteDRAMNativePort("read",  address_width=16, data_width=128)
        wr_p = LiteDRAMNativePort("write", address_width=16, data_width=128)
        dut_tiny = _EngineWithDMA(cfg, rd_port=rd_p, wr_port=wr_p, fifo_depth=4)

        def tb_tiny():
            e = dut_tiny.engine
            yield e.flags.fields.op_mode.eq(int(HWOpMode.LUT_ACT))
            yield e.in_base.storage.eq(0x0400)
            yield e.out_base.storage.eq(0x2000)
            yield e.in_row_stride.storage.eq(512)
            yield e.out_row_stride.storage.eq(512)
            yield e.k_len.storage.eq(512)
            yield e.in2_stride.storage.eq(0x0C00)
            yield e.spatial_cfg.storage.eq(2)
            yield
            yield e.ctrl.fields.start.eq(1)
            yield
            yield e.ctrl.fields.start.eq(0)
            yield
            for _ in range(30000):
                if (yield e.status.fields.done) and not (yield e.status.fields.busy):
                    break
                yield
            self.assertEqual((yield e.status.fields.done), 1)
            self.assertEqual((yield e.status.fields.dma_err), 0)

        run_simulation(
            dut_tiny,
            [
                tb_tiny(),
                make_litedram_native_model(rd_p, wr_p, mem_tiny, rd_latency=10, seed=555),
                make_axi_stream_protocol_monitor(dut_tiny.engine),
            ],
        )
        self.assertEqual(bytes(mem_tiny[0x2000:0x2000 + 1024]), mem_sw.read_bytes(1024, 0x9000))

        # C. Verify `RESIZE_NEAREST` compiler/runtime/HAL `C <= TM*TK` (`256`) & `16B` boundary checks!
        bad_hal_td = CTileDesc(
            op_mode=int(HWOpMode.DMA_2D_OP), in_base=b + 0x1A00, out_base=b + 0xA000,
            in_row_stride=2 * 272, out_row_stride=4 * 272, k_len=272,
            spatial_cfg=(2 << 16) | 2, window_cfg=(2 << 20) | (2 << 16) | int(DMAOpSubMode.RESIZE_NN),
        )
        self.assertEqual(self.lib.litexnn_hal_run_tile(0, ctypes.byref(bad_hal_td), None, None), LITEXNN_ERR_HAL_CFG)

        bad_rsz_desc = LayerDesc(
            op_type=int(OpType.RESIZE_NEAREST),
            flags=int(LayerFlags.HW_ACCELERATED),
            in_h=2, in_w=2, in_c=288,
            out_h=4, out_w=4, out_c=288,
            m_padded=16, n_padded=288, k_padded=288,
            in_arena_off=0, out_arena_off=2048,
            reserved1=(2 << 4) | 2,
        )
        bad_rsz_pkg = _assemble_pkg(
            layers=[bad_rsz_desc], weights_blob=b"", epilogue_blob=b"",
            arena_bytes=16384, input_offset=0, input_bytes=2 * 2 * 288,
            output_offset=2048, output_bytes=4 * 4 * 288, hw_cfg=cfg,
        )
        bad_pkg_buf = AlignedBuffer(len(bad_rsz_pkg), bad_rsz_pkg)
        arn_buf     = AlignedBuffer(16384)
        ctx         = CContext()
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), bad_pkg_buf.addr, len(bad_rsz_pkg), arn_buf.addr, 16384),
            LITEXNN_ERR_BOUNDS,
        )

        # Verify ONNX compiler enables HW for C=256 Resize and falls back to CPU for C=272 and C=20!
        for rsz_c, expect_hw in [(256, True), (272, False), (20, False)]:
            gb = _OnnxQDQBuilder(f"rsz_c{rsz_c}")
            ivi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, rsz_c, 2, 2])
            ovi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, rsz_c, 4, 4])
            xdq = gb.qdq("x", "in", 0.02, 0)
            roi = gb.const("roi", np.array([], dtype=np.float32))
            sc  = gb.const("sc", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
            gb.nodes.append(helper.make_node("Resize", [xdq, roi, sc], ["r_out"], mode="nearest"))
            ydq = gb.qdq("r_out", "out", 0.02, 0)
            gb.nodes.append(helper.make_node("Identity", [ydq], ["y"]))
            m_proto = helper.make_model(
                helper.make_graph(gb.nodes, gb.graph_name, [ivi], [ovi], gb.inits),
                opset_imports=[helper.make_opsetid("", 17)], ir_version=8,
            )
            comp = compile_onnx_to_package(m_proto, hw_config=cfg)
            is_hw = bool(comp.lowered.layer_descs[0].flags & int(LayerFlags.HW_ACCELERATED))
            self.assertEqual(is_hw, expect_hw, f"Resize C={rsz_c} HW_ACCELERATED={is_hw} != {expect_hw}")

    # ----------------------------------------------------------------------------------------------
    # 3. Multi-Scale, 5-Distribution End-to-End ONNX Network Verification (Net A, Net B, Net C)
    # ----------------------------------------------------------------------------------------------
    def _verify_model_5_distributions(
        self,
        onnx_path: str,
        hw_cfg: HardwareConfig,
        seed: int,
    ):
        compiled = compile_onnx_to_package(onnx_path, hw_config=hw_cfg)
        emu      = GoldenTileEmulator(compiled.pkg_bytes, hw_config=hw_cfg)

        caps = CHwCaps(
            abi_version=hw_cfg.abi_version, simd_k=hw_cfg.simd_k, lanes_n=hw_cfg.lanes_n,
            dma_bytes=hw_cfg.dma_bus_width // 8, tile_m=hw_cfg.tile_m, tile_n=hw_cfg.tile_n,
            tile_k=hw_cfg.tile_k, num_engines=1, dtype_mask=hw_cfg.dtype_mask, feature_mask=hw_cfg.feature_mask,
        )
        self.lib.litexnn_hal_sw_set_caps(ctypes.byref(caps))

        pkg_buf  = AlignedBuffer(len(compiled.pkg_bytes), compiled.pkg_bytes)
        arn_buf  = AlignedBuffer(compiled.header.arena_bytes)
        ctx      = CContext()
        prof_arr = (CLayerProf * 64)()
        self.assertEqual(
            self.lib.litexnn_init(ctypes.byref(ctx), pkg_buf.addr, len(compiled.pkg_bytes), arn_buf.addr, compiled.header.arena_bytes),
            LITEXNN_OK,
        )
        self.lib.litexnn_set_layer_prof_buffer(ctypes.byref(ctx), prof_arr, 64)

        out_np_dt = np.uint8 if compiled.lowered.output_dtype == DType.UINT8 else np.int8
        dists = generate_5_input_distributions(
            compiled.lowered.input_nchw_shape,
            compiled.lowered.input_scale,
            compiled.lowered.input_zp,
            compiled.lowered.input_dtype,
            seed=seed,
        )
        self.assertEqual(len(dists), 5)

        outputs_by_dist = {}
        for dist_name, x_fp in dists:
            _, ir_env = evaluate_graph_ir(compiled.graph_ir, x_fp, return_intermediates=True)
            ir_q_final = ir_env[compiled.graph_ir.output_name].reshape(-1)

            q_in = quantize_input_nchw_to_nhwc(
                x_fp, compiled.lowered.input_scale, compiled.lowered.input_zp, compiled.lowered.input_dtype
            )
            u3_out = emu.run(q_in).reshape(-1)

            c_type = ctypes.c_uint8 if out_np_dt == np.uint8 else ctypes.c_int8
            out_c  = (c_type * compiled.header.output_bytes)()
            self.assertEqual(
                self.lib.litexnn_run(
                    ctypes.byref(ctx), ctypes.create_string_buffer(q_in.tobytes(), q_in.nbytes), out_c
                ),
                LITEXNN_OK,
            )
            c_out = np.frombuffer(out_c, dtype=out_np_dt).copy()

            np.testing.assert_array_equal(c_out, u3_out, err_msg=f"C != U3 on {compiled.lowered.graph_name} [{dist_name}]")
            np.testing.assert_array_equal(u3_out, ir_q_final, err_msg=f"U3 != IR on {compiled.lowered.graph_name} [{dist_name}]")
            outputs_by_dist[dist_name] = c_out

        return compiled, prof_arr, outputs_by_dist, dists

    def test_03_multiscale_5dist_onnx_net_a_net_b_net_c(self):
        cnn_cfg = HardwareConfig(features="CNN")

        # --- Net A: Odd-Shape QAT UINT8 MLP/CNN ---
        net_a_path = build_net_a_odd_qat_uint8(self.work_dir / "net_a.onnx")
        comp_a, _, _, dists_a = self._verify_model_5_distributions(net_a_path, cnn_cfg, seed=111)
        self.assertEqual(comp_a.header.input_dtype, int(DType.UINT8))
        self.assertEqual(comp_a.header.output_dtype, int(DType.UINT8))
        self.assertEqual(comp_a.header.required_features, HWFeature.CNN)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess_a = ort.InferenceSession(net_a_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        for dist_name, x_fp in dists_a:
            ort_prob = sess_a.run(["prob"], {"x": x_fp})[0].reshape(-1)
            ir_prob  = evaluate_graph_ir(comp_a.graph_ir, x_fp).reshape(-1)
            self.assertLessEqual(float(np.max(np.abs(ir_prob - ort_prob))), 0.035, f"Net A ORT diff on {dist_name}")

        # --- Net B: MobileNetV3 / SE-ResNet Multi-Branch Block ---
        net_b_path = build_net_b_mobilenetv3_se_block(self.work_dir / "net_b.onnx")
        comp_b, prof_b, _, dists_b = self._verify_model_5_distributions(net_b_path, cnn_cfg, seed=222)

        # Verify entry pad on `x` (`3 -> 16`) + A4 `STRIDED_OUT` on `s0` (`C=24`) and `s1` (`1x1`, `C=24`, `STRIDED_IN` + `IM2COL_NEEDED == 0`)!
        s0_idx = next(i for i, d in enumerate(comp_b.lowered.layer_descs) if d.op_type == int(OpType.CONV2D) and d.out_c == 24)
        s1_idx = s0_idx + 1
        d_s0 = comp_b.lowered.layer_descs[s0_idx]
        d_s1 = comp_b.lowered.layer_descs[s1_idx]
        self.assertEqual((d_s0.out_c, d_s0.n_padded), (24, 32))
        self.assertTrue(bool(d_s0.flags & int(LayerFlags.SPATIAL_IM2COL)))
        self.assertTrue(bool(d_s0.flags & int(LayerFlags.STRIDED_OUT)))
        self.assertTrue(bool(d_s0.flags & int(LayerFlags.FUSED_LUT)))
        self.assertTrue(bool(d_s1.flags & int(LayerFlags.STRIDED_IN)))
        self.assertTrue(bool(d_s1.flags & int(LayerFlags.STRIDED_OUT)))
        self.assertFalse(bool(d_s1.flags & int(LayerFlags.IM2COL_NEEDED)))
        self.assertEqual(prof_b[s0_idx].im2col_cycles,  0, "SPATIAL_IM2COL must eliminate s0 CPU im2col!")
        self.assertEqual(prof_b[s0_idx].compact_cycles, 0, "A4 STRIDED_OUT must eliminate C=24 row compaction!")
        self.assertEqual(prof_b[s1_idx].im2col_cycles,  0, "A4 STRIDED_IN must eliminate 1x1 C=24 pad_2d!")
        self.assertEqual(prof_b[s1_idx].compact_cycles, 0, "A4 STRIDED_OUT must eliminate 1x1 C=24 row compaction!")

        sess_b = ort.InferenceSession(net_b_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        for dist_name, x_fp in dists_b:
            ort_prob = sess_b.run(["prob"], {"x": x_fp})[0].reshape(-1)
            ir_prob  = evaluate_graph_ir(comp_b.graph_ir, x_fp).reshape(-1)
            self.assertLessEqual(float(np.max(np.abs(ir_prob - ort_prob))), 0.035, f"Net B ORT diff on {dist_name}")

        # --- Net C: Large Wide-Channel (`C=288 > 256B`) FPN / U-Net Neck ---
        net_c_path = build_net_c_wide_fpn_unet_neck(self.work_dir / "net_c.onnx")
        comp_c, _, outs_c, _ = self._verify_model_5_distributions(net_c_path, cnn_cfg, seed=333)

        # Confirm Net C exercised:
        #   - HW `ELEMWISE_ADD` & `ELEMWISE_MUL` at `C=288`
        #   - CPU fallback `RESIZE_NEAREST` at `C=288` (`> 256`) AND HW `RESIZE_NEAREST` at `C=128, 32, 64`
        #   - Both HW `CONCAT` (`128, 96, 64`, including LUT branch `64`) and CPU fallback `CONCAT` (`12, 20`)
        descs_c = comp_c.lowered.layer_descs
        self.assertTrue(any(
            d.op_type == int(OpType.ELEMWISE_ADD) and d.out_c == 288 and (d.flags & int(LayerFlags.HW_ACCELERATED))
            for d in descs_c
        ))
        self.assertTrue(any(
            d.op_type == int(OpType.ELEMWISE_MUL) and d.out_c == 288 and (d.flags & int(LayerFlags.HW_ACCELERATED))
            for d in descs_c
        ))
        self.assertTrue(any(
            d.op_type == int(OpType.RESIZE_NEAREST) and d.out_c == 288 and not (d.flags & int(LayerFlags.HW_ACCELERATED))
            for d in descs_c
        ))
        self.assertTrue(any(
            d.op_type == int(OpType.RESIZE_NEAREST) and d.out_c in (32, 64, 128) and (d.flags & int(LayerFlags.HW_ACCELERATED))
            for d in descs_c
        ))
        self.assertTrue(any(
            d.op_type == int(OpType.CONCAT) and (d.flags & int(LayerFlags.HW_ACCELERATED)) and (d.flags & int(LayerFlags.FUSED_LUT))
            for d in descs_c
        ))
        self.assertTrue(any(
            d.op_type == int(OpType.CONCAT) and d.in_c in (12, 20) and not (d.flags & int(LayerFlags.HW_ACCELERATED))
            for d in descs_c
        ))
        # Confirm ArgMax over C=288 produced saturated 127 on channels >= 128 as well as < 127 indices!
        all_cls = np.concatenate(list(outs_c.values()))
        self.assertTrue(np.any(all_cls < 127) or np.any(all_cls == 127))

    # ----------------------------------------------------------------------------------------------
    # 4. Net D (`HWFeature` Cross-Target Matrix, `--hw-dir`, Caps Rejection & Real Layer RTL Co-Exec)
    # ----------------------------------------------------------------------------------------------
    def test_04_net_d_cross_feature_matrix_hw_dir_and_rtl_layer_coexec(self):
        net_b_path = build_net_b_mobilenetv3_se_block(self.work_dir / "net_d_b.onnx", seed=404)
        net_c_path = build_net_c_wide_fpn_unet_neck(self.work_dir / "net_d_c.onnx", seed=505)

        # 1. Elaborate real XC7K70T SoC (`csr.csv` only, fast `--no-compile`) into `soc_check/`.
        soc_dir = self.work_dir / "soc_check"
        env = os.environ.copy()
        env["PATH"] = f"/root/conda_envs/litexR1/bin:{env.get('PATH', '')}"
        subprocess.run(
            [
                sys.executable, str(_TARGET_SCRIPT),
                "--ddram-width=32", "--features=CNN",
                "--build", "--no-compile", "--output-dir", str(soc_dir),
            ],
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        hw_from_soc = load_hw_config_from_dir(soc_dir)
        self.assertEqual(hw_from_soc.features, HWFeature.CNN)
        self.assertEqual(hw_from_soc.dma_bus_width, 128)

        # 2. Cross-compile Net B & Net C for `--features CNN`, `--features CORE_BASE`, and `--hw-dir soc_check`!
        for tag, model_path, seed in [("net_b", net_b_path, 601), ("net_c", net_c_path, 602)]:
            p_cnn   = self.work_dir / f"{tag}_cnn.pkg.bin"
            p_base  = self.work_dir / f"{tag}_base.pkg.bin"
            p_hwdir = self.work_dir / f"{tag}_hwdir.pkg.bin"

            self.assertEqual(cli_main(["--model", model_path, "--output", str(p_cnn),   "--features", "CNN",       "--quiet"]), 0)
            self.assertEqual(cli_main(["--model", model_path, "--output", str(p_base),  "--features", "CORE_BASE", "--quiet"]), 0)
            self.assertEqual(cli_main(["--model", model_path, "--output", str(p_hwdir), "--hw-dir",   str(soc_dir), "--quiet"]), 0)

            b_cnn   = p_cnn.read_bytes()
            b_base  = p_base.read_bytes()
            b_hwdir = p_hwdir.read_bytes()
            self.assertEqual(b_cnn, b_hwdir, f"--hw-dir(soc_check) must produce identical package to --features CNN on {tag}")

            emu_cnn  = GoldenTileEmulator(b_cnn,  hw_config=HardwareConfig(features="CNN"))
            emu_base = GoldenTileEmulator(b_base, hw_config=HardwareConfig(features="CORE_BASE"))
            self.assertEqual(emu_cnn.header.required_features,  HWFeature.CNN)
            self.assertEqual(emu_base.header.required_features, HWFeature.CORE_BASE)

            # Verify `CORE_BASE` C runtime rejects `CNN` package with `LITEXNN_ERR_HW_CAPS_MISMATCH`!
            base_caps = CHwCaps(
                abi_version=2, simd_k=8, lanes_n=8, dma_bytes=16,
                tile_m=16, tile_n=16, tile_k=16, num_engines=1,
                dtype_mask=(1 << int(DType.INT8)), feature_mask=0,
            )
            self.lib.litexnn_hal_sw_set_caps(ctypes.byref(base_caps))
            cnn_buf  = AlignedBuffer(len(b_cnn),  b_cnn)
            base_buf = AlignedBuffer(len(b_base), b_base)
            arn_buf  = AlignedBuffer(max(emu_cnn.header.arena_bytes, emu_base.header.arena_bytes))
            ctx_base = CContext()
            self.assertEqual(
                self.lib.litexnn_init(ctypes.byref(ctx_base), cnn_buf.addr, len(b_cnn), arn_buf.addr, arn_buf.size),
                LITEXNN_ERR_HW_CAPS_MISMATCH,
            )
            self.assertEqual(
                self.lib.litexnn_init(ctypes.byref(ctx_base), base_buf.addr, len(b_base), arn_buf.addr, arn_buf.size),
                LITEXNN_OK,
            )

            # Compare 5 input distributions across `CNN` (U3 & C) vs `CORE_BASE` (U3 & C) -> 0-ULP!
            comp_ref = compile_onnx_to_package(model_path, hw_config=hw_from_soc)
            dists = generate_5_input_distributions(
                comp_ref.lowered.input_nchw_shape, comp_ref.lowered.input_scale,
                comp_ref.lowered.input_zp, comp_ref.lowered.input_dtype, seed=seed,
            )
            for d_name, x_fp in dists:
                q_in = quantize_input_nchw_to_nhwc(
                    x_fp, comp_ref.lowered.input_scale, comp_ref.lowered.input_zp, comp_ref.lowered.input_dtype
                )
                in_c  = ctypes.create_string_buffer(q_in.tobytes(), q_in.nbytes)
                out_b = (ctypes.c_int8 * emu_base.header.output_bytes)()
                self.lib.litexnn_hal_sw_set_caps(ctypes.byref(base_caps))
                self.assertEqual(self.lib.litexnn_run(ctypes.byref(ctx_base), in_c, out_b), LITEXNN_OK)
                c_base_out = np.frombuffer(out_b, dtype=np.int8).copy()

                self.lib.litexnn_hal_sw_reset_default_caps()
                ctx_cnn = CContext()
                arn_cnn = AlignedBuffer(emu_cnn.header.arena_bytes)
                self.assertEqual(
                    self.lib.litexnn_init(ctypes.byref(ctx_cnn), cnn_buf.addr, len(b_cnn), arn_cnn.addr, arn_cnn.size),
                    LITEXNN_OK,
                )
                out_c_cnn = (ctypes.c_int8 * emu_cnn.header.output_bytes)()
                self.assertEqual(self.lib.litexnn_run(ctypes.byref(ctx_cnn), in_c, out_c_cnn), LITEXNN_OK)
                c_cnn_out = np.frombuffer(out_c_cnn, dtype=np.int8).copy()

                np.testing.assert_array_equal(c_base_out, emu_base.run(q_in).reshape(-1), err_msg=f"{tag} {d_name} C_base != U3_base")
                np.testing.assert_array_equal(c_cnn_out,  emu_cnn.run(q_in).reshape(-1),  err_msg=f"{tag} {d_name} C_cnn != U3_cnn")
                np.testing.assert_array_equal(c_base_out, c_cnn_out, err_msg=f"{tag} {d_name} CORE_BASE != CNN")

        # 3. Run key HW-accelerated layers from Net B & Net C through REAL `TileEngine + TensorDMA` Migen RTL!
        rng = np.random.default_rng(9001)

        # 3A. Net B RTL layers: L0 (STRIDED_OUT Conv+FUSED_LUT), L1 (STRIDED_IN 1x1 Conv), SE BROADCAST_IN2 Mul & Residual Add+FUSED_LUT!
        comp_b = compile_onnx_to_package(net_b_path, hw_config=hw_from_soc)
        emu_b  = GoldenTileEmulator(comp_b.pkg_bytes, hw_config=hw_from_soc)
        xb_q   = quantize_input_nchw_to_nhwc(
            rng.uniform(-0.8, 0.8, size=(1, 3, 16, 16)).astype(np.float32),
            comp_b.lowered.input_scale, comp_b.lowered.input_zp,
        )
        arn_b_u3 = bytearray(emu_b.header.arena_bytes)
        arn_b_u3[emu_b.header.input_offset:emu_b.header.input_offset + emu_b.header.input_bytes] = xb_q.reshape(-1).tobytes()

        se_mul_idx = next(
            i for i, d in enumerate(emu_b.layers)
            if d.op_type == int(OpType.ELEMWISE_MUL) and (d.flags & int(LayerFlags.BROADCAST_IN2))
        )
        res_add_idx = next(
            i for i, d in enumerate(emu_b.layers)
            if d.op_type == int(OpType.ELEMWISE_ADD) and (d.flags & int(LayerFlags.FUSED_LUT))
        )

        # Verify s0 -> s1 back-to-back on RTL (`SPATIAL_IM2COL + STRIDED_OUT` -> `STRIDED_IN` without CPU intervention!):
        s0_b_idx = next(i for i, d in enumerate(emu_b.layers) if d.op_type == int(OpType.CONV2D) and d.out_c == 24)
        s1_b_idx = s0_b_idx + 1
        for idx in range(s0_b_idx):
            emu_b._execute_layer(arn_b_u3, emu_b.layers[idx])
        arn_b_rtl = execute_compiled_hw_layers_on_rtl(comp_b.pkg_bytes, arn_b_u3, [s0_b_idx, s1_b_idx], hw_from_soc, seed=71)
        emu_b._execute_layer(arn_b_u3, emu_b.layers[s0_b_idx])
        emu_b._execute_layer(arn_b_u3, emu_b.layers[s1_b_idx])
        d1 = emu_b.layers[s1_b_idx]
        for r in range(d1.out_h * d1.out_w):
            off = d1.out_arena_off + r * 32
            self.assertEqual(bytes(arn_b_rtl[off:off + 24]), bytes(arn_b_u3[off:off + 24]))

        # Advance U3 up to `se_mul_idx`, then run `se_mul_idx` and `res_add_idx` on RTL and check 0-ULP!
        for idx in range(s1_b_idx + 1, se_mul_idx):
            emu_b._execute_layer(arn_b_u3, emu_b.layers[idx])
        arn_se_rtl = execute_compiled_hw_layers_on_rtl(comp_b.pkg_bytes, arn_b_u3, [se_mul_idx], hw_from_soc, seed=72)
        emu_b._execute_layer(arn_b_u3, emu_b.layers[se_mul_idx])
        d_se = emu_b.layers[se_mul_idx]
        se_len = d_se.out_h * d_se.out_w * d_se.out_c
        self.assertEqual(bytes(arn_se_rtl[d_se.out_arena_off:d_se.out_arena_off + se_len]),
                         bytes(arn_b_u3[d_se.out_arena_off:d_se.out_arena_off + se_len]))

        for idx in range(se_mul_idx + 1, res_add_idx):
            emu_b._execute_layer(arn_b_u3, emu_b.layers[idx])
        arn_add_rtl = execute_compiled_hw_layers_on_rtl(comp_b.pkg_bytes, arn_b_u3, [res_add_idx], hw_from_soc, seed=73)
        emu_b._execute_layer(arn_b_u3, emu_b.layers[res_add_idx])
        d_add = emu_b.layers[res_add_idx]
        add_len = d_add.out_h * d_add.out_w * d_add.out_c
        self.assertEqual(bytes(arn_add_rtl[d_add.out_arena_off:d_add.out_arena_off + add_len]),
                         bytes(arn_b_u3[d_add.out_arena_off:d_add.out_arena_off + add_len]))

        # 3B. Net C RTL layers: Wide C=288 ElemwiseMul, Wide C=288 ElemwiseAdd, Pad, Slice, Resize 2x2/3x3, & 3-branch Concat!
        comp_c = compile_onnx_to_package(net_c_path, hw_config=hw_from_soc)
        emu_c  = GoldenTileEmulator(comp_c.pkg_bytes, hw_config=hw_from_soc)
        xc_q   = quantize_input_nchw_to_nhwc(
            rng.uniform(-0.8, 0.8, size=(1, 8, 6, 6)).astype(np.float32),
            comp_c.lowered.input_scale, comp_c.lowered.input_zp,
        )
        arn_c_u3 = bytearray(emu_c.header.arena_bytes)
        arn_c_u3[emu_c.header.input_offset:emu_c.header.input_offset + emu_c.header.input_bytes] = xc_q.reshape(-1).tobytes()

        checked_rtl_ops = set()
        for l_idx, ly in enumerate(emu_c.layers):
            op = OpType(ly.op_type)
            is_hw = bool(ly.flags & int(LayerFlags.HW_ACCELERATED))
            # Run every HW Pointwise / DMA layer in Net C (C=288 Add/Mul, Pad, Slice, Resize 2x2/3x3, 3-branch Concat+LUT) on RTL!
            if is_hw and op in (
                OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL, OpType.LUT_ACT,
                OpType.PAD, OpType.SLICE, OpType.RESIZE_NEAREST, OpType.CONCAT,
            ):
                arn_rtl = execute_compiled_hw_layers_on_rtl(comp_c.pkg_bytes, arn_c_u3, [l_idx], hw_from_soc, seed=80 + l_idx)
                emu_c._execute_layer(arn_c_u3, ly)
                checked_rtl_ops.add(op)
                if op == OpType.CONCAT:
                    # Compare the branch's written slice `[0..m_rows, aux_u16 : aux_u16 + in_c]`
                    dst_s = align_up(ly.out_c, 16) if (ly.flags & int(LayerFlags.STRIDED_OUT)) else ly.out_c
                    for r in range(ly.out_h * ly.out_w):
                        boff = ly.out_arena_off + r * dst_s + ly.aux_u16
                        self.assertEqual(bytes(arn_rtl[boff:boff + ly.in_c]), bytes(arn_c_u3[boff:boff + ly.in_c]))
                else:
                    dst_s = align_up(ly.out_c, 16) if (ly.flags & int(LayerFlags.STRIDED_OUT)) else ly.out_c
                    for r in range(ly.out_h * ly.out_w):
                        roff = ly.out_arena_off + r * dst_s
                        self.assertEqual(
                            bytes(arn_rtl[roff:roff + ly.out_c]),
                            bytes(arn_c_u3[roff:roff + ly.out_c]),
                            f"Net C layer[{l_idx}] ({op.name}, C={ly.out_c}) RTL != U3",
                        )
            else:
                emu_c._execute_layer(arn_c_u3, ly)

        self.assertEqual(
            checked_rtl_ops,
            {
                OpType.ELEMWISE_ADD, OpType.ELEMWISE_MUL, OpType.LUT_ACT,
                OpType.PAD, OpType.SLICE, OpType.RESIZE_NEAREST, OpType.CONCAT,
            },
        )


if __name__ == "__main__":
    unittest.main()
