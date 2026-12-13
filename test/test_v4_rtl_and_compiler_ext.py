#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 1 0-ULP verification for RTL micro-tweaks and compiler extensions."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from migen import Module, Signal, run_simulation

from litenpu.common import (
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    IO_LAYOUT_NCL,
    IO_LAYOUT_NCHW,
    IO_LAYOUT_RAW,
    DMAOpSubMode,
    DType,
    HWFeature,
    HWOpMode,
    HWTileDesc,
    HardwareConfig,
    LayerFlags,
    OpType,
    PackageHeader,
    get_build_dir,
    pack_spatial_window_5b,
    unpack_package_io_bindings,
)
from litenpu.compiler import (
    GoldenTileEmulator,
    build_metadata_dict,
    compile_onnx_to_package,
    evaluate_graph_ir,
    format_c_header,
    quantize_input_nchw_to_nhwc,
)
from litenpu.compiler.frontend_onnx import evaluate_graph_ir_multi
from litenpu.core import DMA2DOpEngine, DMAStreamMux
from test.harness import (
    LITENPU_OK,
    HostCSWRuntime,
    MigenRTLRunner,
    OnnxQDQGraphBuilder,
    VivadoXSimRunner,
    XSimSnapshotRunner,
    build_parametric_gemm_onnx,
    build_parametric_spatial2d_onnx,
    build_w4a8_comprehensive_onnx,
    is_vivado_xsim_available,
    pack_flags_word,
    pack_quant_word,
    quantize_for_graph,
    retarget_hw_config,
    run_ir_reference,
)
from test.test_core_u4 import make_stream_dma_responder


def _assert_ir_vs_emulator_0ulp(
    testcase: unittest.TestCase,
    model: onnx.ModelProto,
    hw_cfg: HardwareConfig,
    x_input: np.ndarray,
    *,
    label: str,
    c_sw: HostCSWRuntime | None = None,
):
    """Compile ONNX model, run IR reference and GoldenTileEmulator (and optional C-SW), and assert strict 0-ULP."""
    compiled = compile_onnx_to_package(model, hw_config=hw_cfg)
    ir_q, _  = run_ir_reference(compiled, x_input)
    q_in     = quantize_for_graph(compiled.graph_ir, x_input)
    emu      = GoldenTileEmulator(compiled.pkg_bytes, hw_config=hw_cfg)
    emu_q    = np.asarray(emu.run(q_in), dtype=ir_q.dtype).reshape(-1)
    np.testing.assert_array_equal(emu_q, ir_q, err_msg=f"0-ULP mismatch (emulator != ir) on {label}")
    if c_sw is not None:
        c_q, _ = c_sw.run_package(compiled.pkg_bytes, q_in, hw_cfg)
        np.testing.assert_array_equal(
            np.asarray(c_q, dtype=ir_q.dtype).reshape(-1),
            ir_q,
            err_msg=f"0-ULP mismatch (c_sw != ir) on {label}",
        )
    return compiled, ir_q, emu_q, q_in


class TestV4RtlAndCompilerExt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = get_build_dir("verify_stage1_ext")
        base.mkdir(parents=True, exist_ok=True)
        cls._tmp     = tempfile.TemporaryDirectory(dir=base, prefix="run_")
        cls.work_dir = Path(cls._tmp.name)
        cls.c_sw     = HostCSWRuntime(cls.work_dir / "c_sw")
        cls.migen    = MigenRTLRunner(cls.work_dir / "migen", stall_prob=0.15)
        cls.has_xsim = is_vivado_xsim_available()
        cls.xsim     = VivadoXSimRunner(cls.work_dir / "xsim", dram_mode="stalled") if cls.has_xsim else None

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    # 1. RTL Simulation (Migen < 2,000 cycles & Vivado xsim) ---------------------------------------

    def test_01_spatial2d_5bit_window_stride_rtl(self):
        """Verify Spatial2DUnit 5-bit kh=16, kw=16, sh=16, sw=16 (`quant_cfg[31:28]`) 0-ULP in RTL."""
        self.assertTrue(self.has_xsim, "Vivado xsim must be available for Stage 1 RTL verification")
        rng     = np.random.default_rng(101)
        cfg_vit = HardwareConfig(features=HWFeature.VIT)

        # (A) Fast Migen RTL (<2,000 cycles) via CommandRing: 16x1x8 -> 1x1x8 MAXPOOL (kh=16,kw=1,sh=16,sw=1).
        cfg_fast = HardwareConfig(tile_m=4, tile_n=8, tile_k=8, simd_k=4, lanes_n=4, dma_bus_width=64, features=HWFeature.CNN)
        x_fast   = rng.integers(-128, 128, size=(16, 1, 8), dtype=np.int8)
        win_f, q_hi_f = pack_spatial_window_5b(16, 1, 16, 1)
        hd_fast = HWTileDesc(
            flags=pack_flags_word(accum_init=1, accum_out=1, op_mode=HWOpMode.MAXPOOL, m_valid=1),
            in_base=0x0400, out_base=0x2000, in_row_stride=8, out_row_stride=8, k_len=8,
            quant_cfg=pack_quant_word(0, -128, 127) | q_hi_f,
            spatial_cfg=(16 << 16) | 1, window_cfg=win_f | 0x04, tile_coord=(1 << 16),
        )
        mem_fast = bytearray(0x4000)
        mem_fast[0x0400 : 0x0400 + x_fast.nbytes] = x_fast.tobytes()
        mem_fast[0x3000 : 0x3040] = hd_fast.pack()
        out_fast, cyc_fast, _stl, st_wf, comp_nf, _eidx = self.migen.run_cmdq_batch(
            cfg_fast, mem_fast, cmdq_base=0x3000, cmdq_count=1, seed=0x1601, stall_prob=0.10,
        )
        self.assertEqual(st_wf & (1 << 2), 0)
        self.assertEqual(comp_nf, 1)
        self.assertLess(cyc_fast, 2000, f"Expected Migen sim < 2,000 cycles, got {cyc_fast}")
        np.testing.assert_array_equal(
            np.frombuffer(bytes(out_fast[0x2000 : 0x2008]), dtype=np.int8),
            x_fast.reshape(16, 8).max(axis=0).astype(np.int8),
        )

        # (B) Vivado xsim via CommandRing: 16x16x16 -> 1x1x16 MAXPOOL (kh=16, kw=16, sh=16, sw=16).
        x_pool = rng.integers(-128, 128, size=(16, 16, 16), dtype=np.int8)
        win_cfg, q_hi = pack_spatial_window_5b(16, 16, 16, 16)
        hd_pool = HWTileDesc(
            flags=pack_flags_word(accum_init=1, accum_out=1, op_mode=HWOpMode.MAXPOOL, m_valid=1),
            in_base=0x0400, out_base=0x2000, in_row_stride=16, out_row_stride=16, k_len=16,
            quant_cfg=pack_quant_word(0, -128, 127) | q_hi,
            spatial_cfg=(16 << 16) | 16, window_cfg=win_cfg | 0x04, tile_coord=(1 << 16),
        )
        mem_pool = bytearray(0x4000)
        mem_pool[0x0400 : 0x0400 + x_pool.nbytes] = x_pool.tobytes()
        mem_pool[0x3000 : 0x3040] = hd_pool.pack()
        snap = XSimSnapshotRunner.get_or_build(self.work_dir / "xsim", cfg_vit)
        out_pool, _cyc, _stl, st_w, comp_n, _eidx = snap.run_cmdq_batch(mem_pool, 0x3000, 1, dram_mode=0)
        self.assertEqual(st_w & (1 << 2), 0)
        self.assertEqual(comp_n, 1)
        np.testing.assert_array_equal(
            np.frombuffer(bytes(out_pool[0x2000 : 0x2010]), dtype=np.int8),
            x_pool.reshape(256, 16).max(axis=0).astype(np.int8),
        )

        # (C) End-to-end ViT-B/16 patch embed Conv (32x32x16 -> 2x2x16, kh=16, kw=16, sh=16, sw=16).
        b = OnnxQDQGraphBuilder("vit_b16_patch_embed", act_dtype=DType.INT8)
        x_dq = b.qdq("X", "in", 0.04, -3)
        out_c = b.conv2d(rng, x_dq, "patch", 16, 16, kh=16, kw=16, stride=16, pad=0, act=None)
        model = b.finalize("X", (1, 16, 32, 32), out_c, (1, 16, 2, 2))

        compiled = compile_onnx_to_package(model, hw_config=cfg_vit)
        self.assertEqual(compiled.header.required_features, HWFeature.SPATIAL2D)
        conv_desc = next(d for d in compiled.lowered.layer_descs if d.op_type == int(OpType.CONV2D))
        self.assertNotEqual(conv_desc.flags & int(LayerFlags.HW_ACCELERATED), 0)
        self.assertNotEqual(conv_desc.flags & int(LayerFlags.SPATIAL_IM2COL), 0)
        self.assertEqual(conv_desc.unpack_kernel(), (16, 16, 16, 16))

        x_fp = rng.uniform(-1.0, 1.0, size=(1, 16, 32, 32)).astype(np.float32)
        ir_q, _ = run_ir_reference(compiled, x_fp)
        q_in    = quantize_for_graph(compiled.graph_ir, x_fp)
        emu_q   = np.asarray(GoldenTileEmulator(compiled.pkg_bytes, hw_config=cfg_vit).run(q_in), dtype=ir_q.dtype).reshape(-1)
        np.testing.assert_array_equal(emu_q, ir_q)

        rtl_q, rtl_met = self.xsim.run_package(compiled.pkg_bytes, q_in, cfg_vit, cmd_ring=True)
        self.assertGreater(rtl_met["dispatched_tiles"], 0)
        np.testing.assert_array_equal(np.asarray(rtl_q, dtype=ir_q.dtype).reshape(-1), ir_q)

        c_q, _ = self.c_sw.run_package(compiled.pkg_bytes, q_in, cfg_vit)
        np.testing.assert_array_equal(np.asarray(c_q, dtype=ir_q.dtype).reshape(-1), ir_q)

    def test_02_norm_reduce_4096_rtl(self):
        """Verify NormReduceEngine max_row_bytes=4096 for LayerNorm, RMSNorm & Row-Softmax (3072 & 4096)."""
        self.assertTrue(self.has_xsim, "Vivado xsim must be available for Stage 1 NormReduce 4096 RTL verification")
        rng = np.random.default_rng(202)
        cfg = HardwareConfig(features=HWFeature.VIT)
        self.assertEqual(cfg.norm_max_row_bytes, 4096)

        for row_bytes in (3072, 4096):
            # 1) LayerNormalization
            b_ln = OnnxQDQGraphBuilder(f"ln_{row_bytes}", act_dtype=DType.INT8)
            x_ln = b_ln.qdq("X", "in", 0.03, -4)
            g_ln = b_ln.const("gamma", rng.uniform(0.6, 1.5, size=(row_bytes,)).astype(np.float32))
            bt_ln = b_ln.const("beta", rng.uniform(-0.3, 0.3, size=(row_bytes,)).astype(np.float32))
            b_ln.nodes.append(helper.make_node("LayerNormalization", [x_ln, g_ln, bt_ln], ["ln_r"], axis=-1, epsilon=1e-5))
            y_ln = b_ln.qdq("ln_r", "out", 0.035, 2)
            m_ln = b_ln.finalize("X", (1, 2, row_bytes), y_ln, (1, 2, row_bytes))

            # 2) RMSNormalization (`SimplifiedLayerNormalization`)
            b_rms = OnnxQDQGraphBuilder(f"rms_{row_bytes}", act_dtype=DType.INT8)
            x_rms = b_rms.qdq("X", "in", 0.03, -4)
            g_rms = b_rms.const("gamma", rng.uniform(0.6, 1.5, size=(row_bytes,)).astype(np.float32))
            b_rms.nodes.append(helper.make_node("SimplifiedLayerNormalization", [x_rms, g_rms], ["rms_r"], axis=-1, epsilon=1e-5))
            y_rms = b_rms.qdq("rms_r", "out", 0.035, -2)
            m_rms = b_rms.finalize("X", (1, 2, row_bytes), y_rms, (1, 2, row_bytes))

            # 3) Row-Softmax
            b_sm = OnnxQDQGraphBuilder(f"sm_{row_bytes}", act_dtype=DType.INT8)
            x_sm = b_sm.qdq("X", "in", 0.05, 0)
            b_sm.nodes.append(helper.make_node("Softmax", [x_sm], ["sm_r"], axis=-1))
            y_sm = b_sm.qdq("sm_r", "out", 1.0 / 256.0, -128)
            m_sm = b_sm.finalize("X", (1, 2, row_bytes), y_sm, (1, 2, row_bytes))

            for tag, model, exp_op in (
                (f"layernorm_{row_bytes}", m_ln, OpType.LAYERNORM),
                (f"rmsnorm_{row_bytes}",   m_rms, OpType.RMSNORM),
                (f"softmax_{row_bytes}",   m_sm, OpType.SOFTMAX),
            ):
                x_fp = rng.uniform(-1.2, 1.2, size=(1, 2, row_bytes)).astype(np.float32)
                compiled, ir_q, _emu_q, q_in = _assert_ir_vs_emulator_0ulp(self, model, cfg, x_fp, label=tag)
                self.assertEqual(compiled.header.required_features, HWFeature.TRANSFORMER, tag)
                op_desc = next(d for d in compiled.lowered.layer_descs if d.op_type == int(exp_op))
                self.assertNotEqual(op_desc.flags & int(LayerFlags.HW_ACCELERATED), 0, tag)
                rtl_q, rtl_met = self.xsim.run_package(compiled.pkg_bytes, q_in, cfg, cmd_ring=True)
                self.assertGreater(rtl_met["dispatched_tiles"], 0, tag)
                np.testing.assert_array_equal(
                    np.asarray(rtl_q, dtype=ir_q.dtype).reshape(-1), ir_q,
                    err_msg=f"0-ULP mismatch (xsim != ir) on {tag}",
                )

    def test_03_dma2d_resize_nn_1024_rtl(self):
        """Verify DMA2DOpEngine.RESIZE_NN max_pixel_bytes=1024 for C=512 and C=1024 (2x2 upsample) 0-ULP."""
        rng = np.random.default_rng(303)
        cfg = HardwareConfig(features=HWFeature.VIT)
        self.assertEqual(cfg.resize_max_pixel_bytes, 1024)

        # (A) Fast Migen RTL (<2,000 cycles) on standalone DMAStreamMux + DMA2DOpEngine(max_pixel_bytes=1024).
        class _ResizeDUT(Module):
            def __init__(self):
                self.cfg                = cfg
                self.submodules.mux     = DMAStreamMux(dma_bus_width=128, n_clients=2)
                self.submodules.dma_ops = DMA2DOpEngine(dma_bus_width=128, tile_m=16, tile_k=16, max_pixel_bytes=1024)
                self.rd_cmd  = self.mux.rd_cmd
                self.rd_data = self.mux.rd_data
                self.wr_cmd  = self.mux.wr_cmd
                self.wr_data = self.mux.wr_data
                self.wr_done = Signal(reset=1)
                self.dma_err = Signal()
                self.comb += [
                    self.mux.connect_subengine(1, self.dma_ops),
                    self.dma_ops.wr_done.eq(self.wr_done),
                    self.dma_ops.dma_err.eq(self.dma_err),
                ]

        dut = _ResizeDUT()
        mem = bytearray(32768)
        src_512  = rng.integers(0, 256, size=(1, 2, 512), dtype=np.uint8)
        src_1024 = rng.integers(0, 256, size=(1, 1, 1024), dtype=np.uint8)
        mem[0x0200 : 0x0200 + src_512.nbytes]  = src_512.tobytes()
        mem[0x1000 : 0x1000 + src_1024.nbytes] = src_1024.tobytes()
        resp = make_stream_dma_responder(dut, mem, seed=303, stall_prob=0.15)
        cyc_counts: list[int] = []

        def _kick_rsz(in_b, out_b, ih, iw, c_bytes):
            d = dut.dma_ops
            yield dut.mux.sel_next.eq(1)
            yield dut.mux.sel_we.eq(1)
            yield d.in_base.eq(in_b)
            yield d.out_base.eq(out_b)
            yield d.in_row_stride.eq(iw * c_bytes)
            yield d.out_row_stride.eq((2 * iw) * c_bytes)
            yield d.row_bytes.eq(c_bytes)
            yield d.spatial_cfg.eq((ih << 16) | iw)
            yield d.window_cfg.eq((2 << 20) | (2 << 16) | int(DMAOpSubMode.RESIZE_NN))
            yield
            self.assertEqual((yield d.cfg_ok), 1)
            yield dut.mux.sel_we.eq(0)
            yield d.start.eq(1)
            yield
            yield d.start.eq(0)
            saw_done = False
            cy = 0
            for cy in range(2000):
                if (yield d.done_pulse):
                    saw_done = True
                if saw_done and not (yield d.busy):
                    break
                yield
            self.assertTrue(saw_done)
            self.assertLess(cy, 2000)
            cyc_counts.append(cy)

        def tb():
            yield from _kick_rsz(0x0200, 0x2000, 1, 2, 512)
            yield from _kick_rsz(0x1000, 0x4000, 1, 1, 1024)
            # C=1040 > max_pixel_bytes=1024 must report cfg_ok == 0.
            yield dut.dma_ops.row_bytes.eq(1040)
            yield dut.dma_ops.spatial_cfg.eq((1 << 16) | 1)
            yield dut.dma_ops.window_cfg.eq((2 << 20) | (2 << 16) | int(DMAOpSubMode.RESIZE_NN))
            yield
            self.assertEqual((yield dut.dma_ops.cfg_ok), 0)

        run_simulation(dut, [tb(), resp()])
        np.testing.assert_array_equal(
            np.frombuffer(bytes(mem[0x2000 : 0x2000 + 2 * 4 * 512]), dtype=np.uint8).reshape(2, 4, 512),
            np.repeat(np.repeat(src_512, 2, axis=0), 2, axis=1),
        )
        np.testing.assert_array_equal(
            np.frombuffer(bytes(mem[0x4000 : 0x4000 + 2 * 2 * 1024]), dtype=np.uint8).reshape(2, 2, 1024),
            np.repeat(np.repeat(src_1024, 2, axis=0), 2, axis=1),
        )

        # (B) End-to-end ONNX Resize(nearest) C=512 and C=1024 across IR, Emulator, C-SW & Vivado xsim.
        self.assertTrue(self.has_xsim)
        for channels, in_h, in_w in ((512, 1, 2), (1024, 1, 1)):
            out_h, out_w = in_h * 2, in_w * 2
            b = OnnxQDQGraphBuilder(f"rsz_nn_c{channels}", act_dtype=DType.INT8)
            x_dq = b.qdq("X", "in", 0.025, -5)
            roi = b.const("roi", np.array([], dtype=np.float32))
            sc  = b.const("scales", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
            b.nodes.append(helper.make_node("Resize", [x_dq, roi, sc], ["rsz_out"], mode="nearest"))
            model = b.finalize("X", (1, channels, in_h, in_w), "rsz_out", (1, channels, out_h, out_w))

            x_fp = rng.uniform(-1.5, 1.5, size=(1, channels, in_h, in_w)).astype(np.float32)
            compiled, ir_q, _emu_q, q_in = _assert_ir_vs_emulator_0ulp(
                self, model, cfg, x_fp, label=f"resize_nn_c{channels}",
            )
            rsz_desc = next(d for d in compiled.lowered.layer_descs if d.op_type == int(OpType.RESIZE_NEAREST))
            self.assertNotEqual(rsz_desc.flags & int(LayerFlags.HW_ACCELERATED), 0)

            rtl_q, rtl_met = self.xsim.run_package(compiled.pkg_bytes, q_in, cfg, cmd_ring=True)
            self.assertGreater(rtl_met["dispatched_tiles"], 0)
            np.testing.assert_array_equal(np.asarray(rtl_q, dtype=ir_q.dtype).reshape(-1), ir_q)

            c_q, _ = self.c_sw.run_package(compiled.pkg_bytes, q_in, cfg)
            np.testing.assert_array_equal(np.asarray(c_q, dtype=ir_q.dtype).reshape(-1), ir_q)

        # C=1040 > 1024 must cleanly fall back to CPU (`HW_ACCELERATED == 0`) with 0-ULP.
        b_big = OnnxQDQGraphBuilder("rsz_nn_c1040", act_dtype=DType.INT8)
        x_big = b_big.qdq("X", "in", 0.025, -5)
        roi_b = b_big.const("roi", np.array([], dtype=np.float32))
        sc_b  = b_big.const("scales", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
        b_big.nodes.append(helper.make_node("Resize", [x_big, roi_b, sc_b], ["rsz_big"], mode="nearest"))
        m_big = b_big.finalize("X", (1, 1040, 1, 1), "rsz_big", (1, 1040, 2, 2))
        comp_big, _, _, _ = _assert_ir_vs_emulator_0ulp(
            self, m_big, cfg, rng.uniform(-1.0, 1.0, size=(1, 1040, 1, 1)).astype(np.float32), label="resize_nn_c1040",
        )
        rsz_big = next(d for d in comp_big.lowered.layer_descs if d.op_type == int(OpType.RESIZE_NEAREST))
        self.assertEqual(rsz_big.flags & int(LayerFlags.HW_ACCELERATED), 0)

    # 2. Compiler Permissive Fallback & Extended ONNX Ops ------------------------------------------

    def test_04_core_base_permissive_fallback(self):
        """Verify UINT8 MLP/Conv, asym_w_zp DWConv & W4A8 compile under CORE_BASE with 0-ULP fallback."""
        rng      = np.random.default_rng(404)
        cfg_base = HardwareConfig(features=HWFeature.CORE_BASE)

        # (1) UINT8 MLP
        m_u8_mlp = build_parametric_gemm_onnx(
            m_rows=4, k_cols=16, n_cols=16, hidden_dim=16, act_dtype=DType.UINT8, act="relu", seed=41,
        )
        # (2) UINT8 Conv + Relu + asym_w_zp DWConv
        b_conv = OnnxQDQGraphBuilder("u8_conv_asym_dw", act_dtype=DType.UINT8)
        x_dq   = b_conv.qdq("X", "in", 0.025, 128)
        c1     = b_conv.conv2d(rng, x_dq, "c1", 3, 16, kh=3, kw=3, pad=1, act="relu")
        dw     = b_conv.conv2d(rng, c1, "dw", 16, 16, kh=3, kw=3, pad=1, groups=16, asym_w_zp=True, act=None)
        m_u8_conv = b_conv.finalize("X", (1, 3, 6, 6), dw, (1, 16, 6, 6))

        # (3) Explicit INT8 + asym_w_zp DWConv model (build_parametric_spatial2d_onnx)
        m_sp2d_asym = build_parametric_spatial2d_onnx(
            in_c=3, in_h=8, in_w=8, dw_c=16, dil_c=16, out_classes=4, act_dtype=DType.INT8, seed=42,
        )

        # (4) W4A8 (INT4/UINT4 group-quant + MatMulNBits)
        m_w4a8 = build_w4a8_comprehensive_onnx(m_rows=8, seed=43)

        cases = [
            ("u8_mlp",     m_u8_mlp,    (1, 4, 16)),
            ("u8_conv_dw", m_u8_conv,   (1, 3, 6, 6)),
            ("sp2d_asym",  m_sp2d_asym, (1, 3, 8, 8)),
            ("w4a8",       m_w4a8,      (1, 8, 48)),
        ]
        for label, model, shp in cases:
            x_fp = rng.uniform(-1.0, 1.0, size=shp).astype(np.float32)
            compiled, _, _, _ = _assert_ir_vs_emulator_0ulp(self, model, cfg_base, x_fp, label=label)
            self.assertEqual(compiled.header.required_features, HWFeature.CORE_BASE, label)

    def test_05_multi_input_multi_output_pkg(self):
        """Verify multi-in/multi-out ONNX package trailer, header.reserved_u8==4, and 0-ULP run_multi."""
        rng = np.random.default_rng(505)
        cfg = HardwareConfig(features=HWFeature.CNN)

        b = OnnxQDQGraphBuilder("multi_io_add_split", act_dtype=DType.INT8)
        x0_dq = b.qdq("X0", "in0", 0.03, -4)
        x1_dq = b.qdq("X1", "in1", 0.03, 5)
        b.nodes.append(helper.make_node("Add", [x0_dq, x1_dq], ["add_r"], name="add"))
        add_dq = b.qdq("add_r", "add", 0.04, 0)
        b.nodes.append(helper.make_node("Split", [add_dq, b.const("sp_sz", np.array([16, 16], dtype=np.int64))], ["sp0", "sp1"], axis=1, name="split"))
        y0 = b.conv2d(rng, "sp0", "head0", 16, 8, kh=1, kw=1, pad=0, act="relu")
        y1 = b.conv2d(rng, "sp1", "head1", 16, 12, kh=1, kw=1, pad=0, act=None)

        graph = helper.make_graph(
            b.nodes,
            "multi_io_graph",
            [
                helper.make_tensor_value_info("X0", TensorProto.FLOAT, [1, 32, 4, 4]),
                helper.make_tensor_value_info("X1", TensorProto.FLOAT, [1, 32, 4, 4]),
            ],
            [
                helper.make_tensor_value_info(y0, TensorProto.FLOAT, [1, 8, 4, 4]),
                helper.make_tensor_value_info(y1, TensorProto.FLOAT, [1, 12, 4, 4]),
            ],
            initializer=b.inits,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
        onnx.checker.check_model(model)

        compiled = compile_onnx_to_package(model, hw_config=cfg)
        self.assertEqual(compiled.header.reserved_u8, 4)
        bindings = unpack_package_io_bindings(compiled.pkg_bytes, compiled.header)
        self.assertEqual(len(bindings), 4)
        self.assertEqual([bd.direction for bd in bindings], [IO_DIR_INPUT, IO_DIR_INPUT, IO_DIR_OUTPUT, IO_DIR_OUTPUT])
        self.assertEqual([bd.name for bd in bindings], [*compiled.graph_ir.input_names, *compiled.graph_ir.output_names])

        x0_fp = rng.uniform(-1.0, 1.0, size=(1, 32, 4, 4)).astype(np.float32)
        x1_fp = rng.uniform(-1.0, 1.0, size=(1, 32, 4, 4)).astype(np.float32)
        _ir_outs, ir_env = evaluate_graph_ir_multi(compiled.graph_ir, {"X0": x0_fp, "X1": x1_fp}, return_intermediates=True)

        q_inputs = {
            name: quantize_input_nchw_to_nhwc(
                arr,
                float(compiled.graph_ir.tensors[name].scale.reshape(-1)[0]),
                int(compiled.graph_ir.tensors[name].zero_point),
                compiled.graph_ir.tensors[name].dtype,
                nchw=(compiled.graph_ir.tensors[name].orig_nchw_shape is not None),
            )
            for name, arr in (("X0", x0_fp), ("X1", x1_fp))
        }
        emu_outs = GoldenTileEmulator(compiled.pkg_bytes, hw_config=cfg).run_multi(q_inputs)
        out_ir_names = list(compiled.graph_ir.output_names)
        self.assertEqual(set(emu_outs.keys()), set(out_ir_names))
        for oname in out_ir_names:
            np.testing.assert_array_equal(
                np.asarray(emu_outs[oname]).reshape(-1),
                np.asarray(ir_env[oname]).reshape(-1),
                err_msg=f"0-ULP mismatch on multi-output '{oname}'",
            )

        c_outs = self.c_sw.run_multi(compiled.pkg_bytes, q_inputs, cfg)
        self.assertEqual(set(c_outs.keys()), set(out_ir_names))
        for oname in out_ir_names:
            np.testing.assert_array_equal(
                np.asarray(c_outs[oname]).reshape(-1),
                np.asarray(ir_env[oname]).reshape(-1),
                err_msg=f"0-ULP mismatch (c_sw != ir) on multi-output '{oname}'",
            )

        # Standard 1-in/1-out model now emits PackageIOBinding trailer (reserved_u8 == 2) by default
        # with accurate scale, shape, and layout, while include_io_bindings=False preserves legacy opt-out.
        m_single = build_parametric_gemm_onnx(m_rows=4, k_cols=16, n_cols=16, seed=55)
        comp_s   = compile_onnx_to_package(m_single, hw_config=cfg)
        self.assertEqual(comp_s.header.reserved_u8, 2)
        bds_s = unpack_package_io_bindings(comp_s.pkg_bytes, comp_s.header)
        self.assertEqual([bd.direction for bd in bds_s], [IO_DIR_INPUT, IO_DIR_OUTPUT])
        self.assertEqual(bds_s[0].layout, IO_LAYOUT_RAW)
        self.assertEqual(bds_s[1].layout, IO_LAYOUT_RAW)
        self.assertAlmostEqual(bds_s[0].scale, float(comp_s.lowered.input_scale), places=6)
        self.assertAlmostEqual(bds_s[1].scale, float(comp_s.lowered.output_scale), places=6)
        self.assertEqual((bds_s[0].ndim, bds_s[0].shape0, bds_s[0].shape1, bds_s[0].shape2), (3, 1, 4, 16))
        self.assertEqual((bds_s[1].ndim, bds_s[1].shape0, bds_s[1].shape1, bds_s[1].shape2), (3, 1, 4, 16))

        comp_s_legacy = compile_onnx_to_package(m_single, hw_config=cfg, include_io_bindings=False)
        self.assertEqual(comp_s_legacy.header.reserved_u8, 0)
        self.assertEqual(unpack_package_io_bindings(comp_s_legacy.pkg_bytes, comp_s_legacy.header), [])

        # 4D NCHW Conv2D 1-in/1-out package must emit IO_LAYOUT_NCHW and logical [N, C, H, W] shape.
        rng_c = np.random.default_rng(56)
        bc = OnnxQDQGraphBuilder("conv_layout_net", act_dtype=DType.INT8)
        x_c = bc.qdq("X", "in", 0.02, -4)
        y_c = bc.conv2d(rng_c, x_c, "c1", 8, 16, kh=3, kw=3, stride=1, pad=1, act="relu")
        m_conv = bc.finalize("X", (1, 8, 4, 4), y_c, (1, 16, 4, 4))
        comp_c = compile_onnx_to_package(m_conv, hw_config=cfg)
        self.assertEqual(comp_c.header.reserved_u8, 2)
        bds_c = unpack_package_io_bindings(comp_c.pkg_bytes, comp_c.header)
        self.assertEqual(bds_c[0].layout, IO_LAYOUT_NCHW)
        self.assertEqual((bds_c[0].ndim, bds_c[0].shape0, bds_c[0].shape1, bds_c[0].shape2, bds_c[0].shape3), (4, 1, 8, 4, 4))
        self.assertEqual(bds_c[1].layout, IO_LAYOUT_NCHW)
        self.assertEqual((bds_c[1].ndim, bds_c[1].shape0, bds_c[1].shape1, bds_c[1].shape2, bds_c[1].shape3), (4, 1, 16, 4, 4))

    def test_06_global_maxpool_cnn_and_core_base(self):
        """Verify GlobalMaxPool is HW_ACCELERATED=1 under CNN and CPU fallback under CORE_BASE with 0-ULP."""
        rng = np.random.default_rng(606)
        b = OnnxQDQGraphBuilder("global_maxpool_net", act_dtype=DType.INT8)
        x_dq = b.qdq("X", "in", 0.03, -6)
        c0   = b.conv2d(rng, x_dq, "c0", 3, 16, kh=3, kw=3, pad=1, act="relu")
        b.nodes.append(helper.make_node("GlobalMaxPool", [c0], ["gmp_r"], name="gmp"))
        gmp_dq = b.qdq("gmp_r", "gmp", 0.03, -6)
        model = b.finalize("X", (1, 3, 6, 6), gmp_dq, (1, 16, 1, 1))

        x_fp = rng.uniform(-1.0, 1.0, size=(1, 3, 6, 6)).astype(np.float32)

        cfg_cnn = HardwareConfig(features=HWFeature.CNN)
        comp_cnn, ir_q, _, q_in = _assert_ir_vs_emulator_0ulp(
            self, model, cfg_cnn, x_fp, label="gmp_cnn", c_sw=self.c_sw,
        )
        gmp_desc_cnn = next(d for d in comp_cnn.lowered.layer_descs if d.op_type == int(OpType.GLOBAL_MAXPOOL2D))
        self.assertNotEqual(gmp_desc_cnn.flags & int(LayerFlags.HW_ACCELERATED), 0)

        # Fast Migen RTL (<2,000 cycles) on standalone GlobalMaxPool (1x8x4x4 -> 1x8x1x1).
        b_mg = OnnxQDQGraphBuilder("gmp_fast", act_dtype=DType.INT8)
        x_mg = b_mg.qdq("X", "in", 0.03, -6)
        b_mg.nodes.append(helper.make_node("GlobalMaxPool", [x_mg], ["gmp_f_r"], name="gmp_f"))
        y_mg = b_mg.qdq("gmp_f_r", "gmp_f", 0.03, -6)
        m_mg = b_mg.finalize("X", (1, 8, 4, 4), y_mg, (1, 8, 1, 1))
        x_mg_fp = rng.uniform(-1.0, 1.0, size=(1, 8, 4, 4)).astype(np.float32)

        cfg_migen = HardwareConfig(tile_m=4, tile_n=8, tile_k=8, simd_k=4, lanes_n=4, dma_bus_width=64, features=HWFeature.CNN)
        comp_mg, ir_mg, _, q_mg = _assert_ir_vs_emulator_0ulp(
            self, m_mg, cfg_migen, x_mg_fp, label="gmp_cnn_migen", c_sw=self.c_sw,
        )
        rtl_q, rtl_met = self.migen.run_package(comp_mg.pkg_bytes, q_mg, cfg_migen, cmd_ring=True)
        self.assertGreater(rtl_met["dispatched_tiles"], 0)
        self.assertLess(rtl_met["rtl_cycles"], 2000)
        np.testing.assert_array_equal(np.asarray(rtl_q, dtype=ir_mg.dtype).reshape(-1), ir_mg)

        if self.has_xsim:
            cfg_vit = HardwareConfig(features=HWFeature.VIT)
            comp_v, ir_v, _, q_v = _assert_ir_vs_emulator_0ulp(
                self, model, cfg_vit, x_fp, label="gmp_cnn_xsim", c_sw=self.c_sw,
            )
            xsim_q, xsim_met = self.xsim.run_package(comp_v.pkg_bytes, q_v, cfg_vit, cmd_ring=True)
            self.assertGreater(xsim_met["dispatched_tiles"], 0)
            np.testing.assert_array_equal(np.asarray(xsim_q, dtype=ir_v.dtype).reshape(-1), ir_v)

        cfg_base = HardwareConfig(features=HWFeature.CORE_BASE)
        comp_base, _, _, _ = _assert_ir_vs_emulator_0ulp(
            self, model, cfg_base, x_fp, label="gmp_core_base", c_sw=self.c_sw,
        )
        gmp_desc_base = next(d for d in comp_base.lowered.layer_descs if d.op_type == int(OpType.GLOBAL_MAXPOOL2D))
        self.assertEqual(gmp_desc_base.flags & int(LayerFlags.HW_ACCELERATED), 0)

    def test_07_conv1d_maxpool1d_3d_ncl(self):
        """Verify 3D Conv1d + MaxPool1d ([1, C, L] audio-style) ONNX model matches 0-ULP."""
        rng = np.random.default_rng(707)
        b = OnnxQDQGraphBuilder("audio_conv1d_pool1d", act_dtype=DType.INT8)
        x_dq = b.qdq("X", "in", 0.03, -4)

        w_fp  = (rng.standard_normal((16, 16, 3)) * 0.15).astype(np.float32)
        sc_w  = np.maximum(np.max(np.abs(w_fp), axis=(1, 2)) / 110.0, 1e-4).astype(np.float32)
        zp_w  = np.zeros((16,), dtype=np.int8)
        w_q   = np.clip(np.rint(w_fp / sc_w[:, None, None]), -127, 127).astype(np.int8)
        wq_n  = b.const("c1d_wq", w_q)
        ws_n  = b.const("c1d_ws", sc_w)
        wz_n  = b.const("c1d_wz", zp_w)
        b.nodes.append(helper.make_node("DequantizeLinear", [wq_n, ws_n, wz_n], ["c1d_wdq"], axis=0))
        b_n   = b.const("c1d_b", (rng.standard_normal((16,)) * 0.05).astype(np.float32))
        b.nodes.append(helper.make_node("Conv", [x_dq, "c1d_wdq", b_n], ["c1d_r"], strides=[1], pads=[1, 1], dilations=[1]))
        b.nodes.append(helper.make_node("Relu", ["c1d_r"], ["c1d_relu"]))
        c1d_dq = b.qdq("c1d_relu", "c1d", 0.035, -128)
        b.nodes.append(helper.make_node("MaxPool", [c1d_dq], ["mp1d_r"], kernel_shape=[3], strides=[2], pads=[1, 1]))
        mp1d_dq = b.qdq("mp1d_r", "mp1d", 0.035, -128)

        model = b.finalize("X", (1, 16, 32), mp1d_dq, (1, 16, 16))
        x_fp  = rng.uniform(-1.0, 1.0, size=(1, 16, 32)).astype(np.float32)
        for feat in (HWFeature.CNN, HWFeature.CORE_BASE):
            _assert_ir_vs_emulator_0ulp(self, model, HardwareConfig(features=feat), x_fp, label=f"conv1d_{feat.name}")

    def test_08_gqa_matmul_8q_2kv(self):
        """Verify GQA MatMul (H_q=8, H_kv=2) with kv_head_repeat=4 matches 0-ULP."""
        rng = np.random.default_rng(808)
        b = OnnxQDQGraphBuilder("gqa_matmul", act_dtype=DType.INT8)
        q_dq  = b.qdq("Q", "q", 0.03, 0)
        kt_dq = b.qdq("K_T", "kt", 0.03, 0)
        v_dq  = b.qdq("V", "v", 0.03, 0)

        b.nodes.append(helper.make_node("MatMul", [q_dq, kt_dq], ["qk_r"], name="gqa_qk"))
        qk_dq = b.qdq("qk_r", "qk", 0.05, 0)
        b.nodes.append(helper.make_node("Softmax", [qk_dq], ["prob_r"], axis=-1, name="gqa_sm"))
        prob_dq = b.qdq("prob_r", "prob", 1.0 / 256.0, -128)
        b.nodes.append(helper.make_node("MatMul", [prob_dq, v_dq], ["ctx_r"], name="gqa_pv"))
        ctx_dq = b.qdq("ctx_r", "ctx", 0.03, 0)

        graph = helper.make_graph(
            b.nodes,
            "gqa_graph",
            [
                helper.make_tensor_value_info("Q",   TensorProto.FLOAT, [1, 8, 6, 16]),
                helper.make_tensor_value_info("K_T", TensorProto.FLOAT, [1, 2, 16, 6]),
                helper.make_tensor_value_info("V",   TensorProto.FLOAT, [1, 2, 6, 16]),
            ],
            [helper.make_tensor_value_info(ctx_dq, TensorProto.FLOAT, [1, 8, 6, 16])],
            initializer=b.inits,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
        onnx.checker.check_model(model)

        inputs = {
            "Q":   rng.uniform(-1.0, 1.0, size=(1, 8, 6, 16)).astype(np.float32),
            "K_T": rng.uniform(-1.0, 1.0, size=(1, 2, 16, 6)).astype(np.float32),
            "V":   rng.uniform(-1.0, 1.0, size=(1, 2, 6, 16)).astype(np.float32),
        }
        for feat in (HWFeature.VIT, HWFeature.CORE_BASE):
            cfg = HardwareConfig(features=feat)
            compiled = compile_onnx_to_package(model, hw_config=cfg)
            self.assertEqual([ly.kv_head_repeat for ly in compiled.graph_ir.layers if ly.op_type == OpType.BATCHED_MATMUL], [4, 4])
            _outs, ir_env = evaluate_graph_ir_multi(compiled.graph_ir, inputs, return_intermediates=True)
            q_in_map = {
                n: quantize_input_nchw_to_nhwc(
                    inputs[n],
                    float(compiled.graph_ir.tensors[n].scale.reshape(-1)[0]),
                    int(compiled.graph_ir.tensors[n].zero_point),
                    compiled.graph_ir.tensors[n].dtype,
                    nchw=False,
                )
                for n in ("Q", "K_T", "V")
            }
            emu_outs = GoldenTileEmulator(compiled.pkg_bytes, hw_config=cfg).run_multi(q_in_map)
            out_ir_n = compiled.graph_ir.output_name
            np.testing.assert_array_equal(
                np.asarray(emu_outs[out_ir_n]).reshape(-1),
                np.asarray(ir_env[out_ir_n]).reshape(-1),
                err_msg=f"0-ULP mismatch on GQA ({feat.name})",
            )

    def test_09_unary_lut_math_and_dynamic_sub(self):
        """Verify Neg, Abs, Exp, Sqrt, Cos, Sin LUT math + dynamic Sub(a, b) match 0-ULP."""
        rng = np.random.default_rng(909)
        cfg = HardwareConfig(features=HWFeature.CNN)

        b = OnnxQDQGraphBuilder("unary_lut_and_sub", act_dtype=DType.INT8)
        a_dq = b.qdq("A", "a", 0.02, -3)
        b_dq = b.qdq("B", "b", 0.02, 4)

        b.nodes.append(helper.make_node("Sub", [a_dq, b_dq], ["sub_r"], name="dyn_sub"))
        cur = b.qdq("sub_r", "sub", 0.03, 0)
        for op_name, out_sc in (
            ("Neg",  0.03),
            ("Abs",  0.03),
            ("Exp",  0.08),
            ("Sqrt", 0.03),
            ("Cos",  0.015),
            ("Sin",  0.015),
        ):
            r_name = f"{op_name.lower()}_r"
            b.nodes.append(helper.make_node(op_name, [cur], [r_name], name=f"op_{op_name.lower()}"))
            cur = b.qdq(r_name, f"q_{op_name.lower()}", out_sc, 0)

        graph = helper.make_graph(
            b.nodes,
            "unary_sub_graph",
            [
                helper.make_tensor_value_info("A", TensorProto.FLOAT, [1, 16, 4, 4]),
                helper.make_tensor_value_info("B", TensorProto.FLOAT, [1, 16, 4, 4]),
            ],
            [helper.make_tensor_value_info(cur, TensorProto.FLOAT, [1, 16, 4, 4])],
            initializer=b.inits,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
        onnx.checker.check_model(model)

        compiled = compile_onnx_to_package(model, hw_config=cfg)
        inputs = {
            "A": rng.uniform(-1.0, 1.0, size=(1, 16, 4, 4)).astype(np.float32),
            "B": rng.uniform(-1.0, 1.0, size=(1, 16, 4, 4)).astype(np.float32),
        }
        _outs, ir_env = evaluate_graph_ir_multi(compiled.graph_ir, inputs, return_intermediates=True)
        q_in_map = {
            n: quantize_input_nchw_to_nhwc(
                inputs[n],
                float(compiled.graph_ir.tensors[n].scale.reshape(-1)[0]),
                int(compiled.graph_ir.tensors[n].zero_point),
                compiled.graph_ir.tensors[n].dtype,
                nchw=True,
            )
            for n in ("A", "B")
        }
        emu_outs = GoldenTileEmulator(compiled.pkg_bytes, hw_config=cfg).run_multi(q_in_map)
        out_ir_n = compiled.graph_ir.output_name
        np.testing.assert_array_equal(
            np.asarray(emu_outs[out_ir_n]).reshape(-1),
            np.asarray(ir_env[out_ir_n]).reshape(-1),
        )

    def test_10_extended_onnx_ops_matrix(self):
        """Verify PRelu, Resize(linear), D2S(DCR/CRD), S2D, BN, GN, IN, Reduce*, Expand, Where, Pad(edge/reflect) 0-ULP."""
        rng = np.random.default_rng(1010)
        cfg = HardwareConfig(features=HWFeature.VIT)

        # (1) PRelu (scalar + per-channel)
        for p_tag, slope_shape in (("prelu_scalar", (1,)), ("prelu_per_ch", (1, 16, 1, 1))):
            b = OnnxQDQGraphBuilder(p_tag, act_dtype=DType.INT8)
            x_dq = b.qdq("X", "in", 0.03, -4)
            sl_n = b.const("slope", rng.uniform(0.05, 0.4, size=slope_shape).astype(np.float32))
            b.nodes.append(helper.make_node("PRelu", [x_dq, sl_n], ["pr_r"]))
            y_dq = b.qdq("pr_r", "out", 0.03, -4)
            m = b.finalize("X", (1, 16, 4, 4), y_dq, (1, 16, 4, 4))
            _assert_ir_vs_emulator_0ulp(self, m, cfg, rng.uniform(-1.0, 1.0, size=(1, 16, 4, 4)).astype(np.float32), label=p_tag, c_sw=self.c_sw)

        # (2) Resize (mode="linear" bilinear)
        b_lin = OnnxQDQGraphBuilder("resize_linear", act_dtype=DType.INT8)
        x_lin = b_lin.qdq("X", "in", 0.03, -5)
        roi_l = b_lin.const("roi", np.array([], dtype=np.float32))
        sc_l  = b_lin.const("scales", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
        b_lin.nodes.append(helper.make_node("Resize", [x_lin, roi_l, sc_l], ["rsz_l"], mode="linear"))
        y_lin = b_lin.qdq("rsz_l", "out", 0.03, -5)
        m_lin = b_lin.finalize("X", (1, 8, 3, 4), y_lin, (1, 8, 6, 8))
        _assert_ir_vs_emulator_0ulp(self, m_lin, cfg, rng.uniform(-1.0, 1.0, size=(1, 8, 3, 4)).astype(np.float32), label="resize_linear", c_sw=self.c_sw)

        # (3) DepthToSpace (DCR & CRD) + SpaceToDepth
        for mode_s in ("DCR", "CRD"):
            b_d2s = OnnxQDQGraphBuilder(f"d2s_{mode_s}", act_dtype=DType.INT8)
            x_d2s = b_d2s.qdq("X", "in", 0.03, 0)
            b_d2s.nodes.append(helper.make_node("DepthToSpace", [x_d2s], ["d2s_r"], blocksize=2, mode=mode_s))
            m_d2s = b_d2s.finalize("X", (1, 16, 3, 4), "d2s_r", (1, 4, 6, 8))
            _assert_ir_vs_emulator_0ulp(self, m_d2s, cfg, rng.uniform(-1.0, 1.0, size=(1, 16, 3, 4)).astype(np.float32), label=f"d2s_{mode_s}", c_sw=self.c_sw)

        b_s2d = OnnxQDQGraphBuilder("s2d", act_dtype=DType.INT8)
        x_s2d = b_s2d.qdq("X", "in", 0.03, 0)
        b_s2d.nodes.append(helper.make_node("SpaceToDepth", [x_s2d], ["s2d_r"], blocksize=2))
        m_s2d = b_s2d.finalize("X", (1, 4, 6, 8), "s2d_r", (1, 16, 3, 4))
        _assert_ir_vs_emulator_0ulp(self, m_s2d, cfg, rng.uniform(-1.0, 1.0, size=(1, 4, 6, 8)).astype(np.float32), label="s2d", c_sw=self.c_sw)

        # (4) BatchNormalization
        b_bn = OnnxQDQGraphBuilder("batchnorm", act_dtype=DType.INT8)
        x_bn = b_bn.qdq("X", "in", 0.03, -3)
        b_bn.nodes.append(helper.make_node(
            "BatchNormalization",
            [
                x_bn,
                b_bn.const("scale", rng.uniform(0.5, 1.5, size=(16,)).astype(np.float32)),
                b_bn.const("B",     rng.uniform(-0.3, 0.3, size=(16,)).astype(np.float32)),
                b_bn.const("mean",  rng.uniform(-0.2, 0.2, size=(16,)).astype(np.float32)),
                b_bn.const("var",   rng.uniform(0.2, 1.5, size=(16,)).astype(np.float32)),
            ],
            ["bn_r"],
            epsilon=1e-5,
        ))
        y_bn = b_bn.qdq("bn_r", "out", 0.035, 2)
        m_bn = b_bn.finalize("X", (1, 16, 4, 4), y_bn, (1, 16, 4, 4))
        _assert_ir_vs_emulator_0ulp(self, m_bn, cfg, rng.uniform(-1.0, 1.0, size=(1, 16, 4, 4)).astype(np.float32), label="batchnorm", c_sw=self.c_sw)

        # (5) GroupNormalization (opset 23 `(C,)` weights) & InstanceNormalization
        b_gn = OnnxQDQGraphBuilder("groupnorm", act_dtype=DType.INT8)
        x_gn = b_gn.qdq("X", "in", 0.03, -2)
        b_gn.nodes.append(helper.make_node(
            "GroupNormalization",
            [
                x_gn,
                b_gn.const("gamma", rng.uniform(0.5, 1.5, size=(16,)).astype(np.float32)),
                b_gn.const("beta",  rng.uniform(-0.2, 0.2, size=(16,)).astype(np.float32)),
            ],
            ["gn_r"],
            num_groups=4,
            epsilon=1e-5,
        ))
        y_gn = b_gn.qdq("gn_r", "out", 0.035, 1)
        m_gn = b_gn.finalize("X", (1, 16, 4, 4), y_gn, (1, 16, 4, 4))
        onnx.checker.check_model(m_gn)
        _assert_ir_vs_emulator_0ulp(self, m_gn, cfg, rng.uniform(-1.0, 1.0, size=(1, 16, 4, 4)).astype(np.float32), label="groupnorm", c_sw=self.c_sw)

        b_in = OnnxQDQGraphBuilder("instancenorm", act_dtype=DType.INT8)
        x_in = b_in.qdq("X", "in", 0.03, -2)
        b_in.nodes.append(helper.make_node(
            "InstanceNormalization",
            [
                x_in,
                b_in.const("gamma", rng.uniform(0.5, 1.5, size=(16,)).astype(np.float32)),
                b_in.const("beta",  rng.uniform(-0.2, 0.2, size=(16,)).astype(np.float32)),
            ],
            ["in_r"],
            epsilon=1e-5,
        ))
        y_in = b_in.qdq("in_r", "out", 0.035, 1)
        m_in = b_in.finalize("X", (1, 16, 4, 4), y_in, (1, 16, 4, 4))
        _assert_ir_vs_emulator_0ulp(self, m_in, cfg, rng.uniform(-1.0, 1.0, size=(1, 16, 4, 4)).astype(np.float32), label="instancenorm", c_sw=self.c_sw)

        # (6) General ReduceMean / ReduceMax / ReduceSum (channel axis=1 -> REDUCE_OP)
        for red_op in ("ReduceMean", "ReduceMax", "ReduceSum"):
            b_rd = OnnxQDQGraphBuilder(f"gen_{red_op}", act_dtype=DType.INT8)
            x_rd = b_rd.qdq("X", "in", 0.03, -4)
            ax_n = b_rd.const("axes", np.array([1], dtype=np.int64))
            b_rd.nodes.append(helper.make_node(red_op, [x_rd, ax_n], ["rd_r"], keepdims=1))
            y_rd = b_rd.qdq("rd_r", "out", 0.06 if red_op == "ReduceSum" else 0.03, 0)
            m_rd = b_rd.finalize("X", (1, 16, 4, 4), y_rd, (1, 1, 4, 4))
            comp_rd, _, _, _ = _assert_ir_vs_emulator_0ulp(
                self, m_rd, cfg, rng.uniform(-1.0, 1.0, size=(1, 16, 4, 4)).astype(np.float32), label=red_op, c_sw=self.c_sw,
            )
            self.assertTrue(any(d.op_type == int(OpType.REDUCE_OP) for d in comp_rd.lowered.layer_descs), red_op)

        # (7) Expand
        b_ex = OnnxQDQGraphBuilder("expand", act_dtype=DType.INT8)
        x_ex = b_ex.qdq("X", "in", 0.03, 0)
        sh_n = b_ex.const("shape", np.array([1, 16, 3, 4], dtype=np.int64))
        b_ex.nodes.append(helper.make_node("Expand", [x_ex, sh_n], ["ex_r"]))
        m_ex = b_ex.finalize("X", (1, 1, 3, 1), "ex_r", (1, 16, 3, 4))
        _assert_ir_vs_emulator_0ulp(self, m_ex, cfg, rng.uniform(-1.0, 1.0, size=(1, 1, 3, 1)).astype(np.float32), label="expand", c_sw=self.c_sw)

        # (8) Where (BOOL condition + X tensor + Y tensor)
        b_wh = OnnxQDQGraphBuilder("where_op", act_dtype=DType.INT8)
        x_wh = b_wh.qdq("X", "x", 0.03, -2)
        y_wh = b_wh.qdq("Y", "y", 0.03, 3)
        b_wh.nodes.append(helper.make_node("Where", ["COND", x_wh, y_wh], ["wh_r"]))
        z_wh = b_wh.qdq("wh_r", "out", 0.03, 0)
        g_wh = helper.make_graph(
            b_wh.nodes,
            "where_graph",
            [
                helper.make_tensor_value_info("COND", TensorProto.BOOL, [1, 16, 1]),
                helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 16, 8]),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 16, 8]),
            ],
            [helper.make_tensor_value_info(z_wh, TensorProto.FLOAT, [1, 16, 8])],
            initializer=b_wh.inits,
        )
        m_wh = helper.make_model(g_wh, opset_imports=[helper.make_opsetid("", 21)])
        onnx.checker.check_model(m_wh)
        comp_wh = compile_onnx_to_package(m_wh, hw_config=cfg)
        wh_inputs = {
            "COND": rng.integers(0, 2, size=(1, 16, 1), dtype=bool),
            "X":    rng.uniform(-1.0, 1.0, size=(1, 16, 8)).astype(np.float32),
            "Y":    rng.uniform(-1.0, 1.0, size=(1, 16, 8)).astype(np.float32),
        }
        _wh_outs, wh_env = evaluate_graph_ir_multi(comp_wh.graph_ir, wh_inputs, return_intermediates=True)
        wh_q_in = {
            n: quantize_input_nchw_to_nhwc(
                wh_inputs[n],
                float(comp_wh.graph_ir.tensors[n].scale.reshape(-1)[0]),
                int(comp_wh.graph_ir.tensors[n].zero_point),
                comp_wh.graph_ir.tensors[n].dtype,
                nchw=False,
            )
            for n in ("COND", "X", "Y")
        }
        wh_emu   = GoldenTileEmulator(comp_wh.pkg_bytes, hw_config=cfg).run_multi(wh_q_in)
        wh_out_n = comp_wh.graph_ir.output_name
        np.testing.assert_array_equal(np.asarray(wh_emu[wh_out_n]).reshape(-1), np.asarray(wh_env[wh_out_n]).reshape(-1))
        wh_c     = self.c_sw.run_multi(comp_wh.pkg_bytes, wh_q_in, cfg)
        np.testing.assert_array_equal(
            np.asarray(wh_c[wh_out_n]).reshape(-1),
            np.asarray(wh_env[wh_out_n]).reshape(-1),
            err_msg="0-ULP mismatch (c_sw != ir) on Where",
        )

        # (9) Pad (edge & reflect)
        for p_mode in ("edge", "reflect"):
            b_pd = OnnxQDQGraphBuilder(f"pad_{p_mode}", act_dtype=DType.INT8)
            x_pd = b_pd.qdq("X", "in", 0.03, -4)
            pd_n = b_pd.const("pads", np.array([0, 0, 1, 2, 0, 0, 2, 1], dtype=np.int64))
            b_pd.nodes.append(helper.make_node("Pad", [x_pd, pd_n], ["pd_r"], mode=p_mode))
            m_pd = b_pd.finalize("X", (1, 8, 4, 5), "pd_r", (1, 8, 7, 8))
            _assert_ir_vs_emulator_0ulp(self, m_pd, cfg, rng.uniform(-1.0, 1.0, size=(1, 8, 4, 5)).astype(np.float32), label=f"pad_{p_mode}", c_sw=self.c_sw)

    def test_11_multihead_edge_cases(self):
        """Verify shared-output fusion guards, aliased/long IO bindings, ArgMax INT32, 3D NCL Split+GN/BN, and hybrid 4D NCHW."""
        rng = np.random.default_rng(1111)
        cfg = HardwareConfig(features=HWFeature.VIT)

        def _assert_multi_0ulp(model: onnx.ModelProto, inputs: dict[str, np.ndarray], *, label: str, hw_cfg: HardwareConfig = cfg):
            comp = compile_onnx_to_package(model, hw_config=hw_cfg)
            ir_outs, _ = evaluate_graph_ir_multi(comp.graph_ir, inputs, return_intermediates=True)
            q_in_map = {}
            for in_t, b_name, in_sh in zip(comp.graph_ir.input_tensors, comp.graph_ir.input_binding_names, comp.graph_ir.input_onnx_shapes):
                is_ncl = (in_t.orig_nchw_shape is not None and len(in_sh) == 3)
                is_nchw = (in_t.orig_nchw_shape is not None and not is_ncl)
                q_in_map[b_name] = quantize_input_nchw_to_nhwc(
                    inputs[in_t.name],
                    float(in_t.scale.reshape(-1)[0]),
                    int(in_t.zero_point),
                    in_t.dtype,
                    nchw=is_nchw,
                    ncl_3d=is_ncl,
                )
            emu_outs = GoldenTileEmulator(comp.pkg_bytes, hw_config=hw_cfg).run_multi(q_in_map)
            self.assertEqual(list(emu_outs.keys()), list(ir_outs.keys()), label)
            for idx_o, (out_k, out_t) in enumerate(zip(ir_outs.keys(), comp.graph_ir.output_tensors)):
                is_ncl_o = (out_t.orig_nchw_shape is not None and len(comp.graph_ir.output_onnx_shapes[idx_o]) == 3)
                is_nchw_o = (out_t.orig_nchw_shape is not None and not is_ncl_o)
                exp_q = quantize_input_nchw_to_nhwc(
                    ir_outs[out_k],
                    float(out_t.scale.reshape(-1)[0]),
                    int(out_t.zero_point),
                    out_t.dtype,
                    nchw=is_nchw_o,
                    ncl_3d=is_ncl_o,
                )
                np.testing.assert_array_equal(
                    np.asarray(emu_outs[out_k]).reshape(-1),
                    np.asarray(exp_q).reshape(-1),
                    err_msg=f"0-ULP mismatch (emu != ir) on {label}:{out_k}",
                )
            if getattr(self, "c_sw", None) is not None:
                c_outs = self.c_sw.run_multi(comp.pkg_bytes, q_in_map, hw_cfg)
                self.assertEqual(list(c_outs.keys()), list(emu_outs.keys()), f"{label} c_sw keys")
                for out_k in emu_outs:
                    self.assertEqual(c_outs[out_k].shape, emu_outs[out_k].shape, f"{label} c_sw shape {out_k}")
                    np.testing.assert_array_equal(
                        np.asarray(c_outs[out_k]).reshape(-1),
                        np.asarray(emu_outs[out_k]).reshape(-1),
                        err_msg=f"0-ULP mismatch (c_sw != emu) on {label}:{out_k}",
                    )
            return comp, ir_outs, emu_outs

        # (1a) Shared graph output before downstream Relu -> must NOT fuse Relu into Conv1.
        b_sh = OnnxQDQGraphBuilder("shared_head_relu", act_dtype=DType.INT8)
        x_sh = b_sh.qdq("X", "in", 0.03, -2)
        c_sh = b_sh.conv2d(rng, x_sh, "c0", 8, 8, kh=1, kw=1, pad=0, act=None)
        b_sh.nodes.append(helper.make_node("Relu", [c_sh], ["relu_raw"]))
        y_relu = b_sh.qdq("relu_raw", "relu", 0.03, -128)
        g_sh = helper.make_graph(
            b_sh.nodes,
            "shared_head_relu_g",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 8, 4, 4])],
            [
                helper.make_tensor_value_info(c_sh, TensorProto.FLOAT, [1, 8, 4, 4]),
                helper.make_tensor_value_info(y_relu, TensorProto.FLOAT, [1, 8, 4, 4]),
            ],
            initializer=b_sh.inits,
        )
        m_sh = helper.make_model(g_sh, opset_imports=[helper.make_opsetid("", 21)])
        onnx.checker.check_model(m_sh)
        x_sh_fp = rng.uniform(-1.0, 1.0, size=(1, 8, 4, 4)).astype(np.float32)
        comp_sh, ir_sh, _ = _assert_multi_0ulp(m_sh, {"X": x_sh_fp}, label="shared_head_relu")
        self.assertTrue(np.any(np.asarray(ir_sh[comp_sh.graph_ir.output_binding_names[0]]) < 0.0))
        self.assertTrue(np.all(np.asarray(ir_sh[comp_sh.graph_ir.output_binding_names[1]]) >= -0.05))

        # (1b) Shared Sigmoid output inside SiLU (Sigmoid -> Q -> DQ -> Mul) -> must NOT fuse SiLU.
        b_si = OnnxQDQGraphBuilder("shared_silu_gate", act_dtype=DType.INT8)
        x_si = b_si.qdq("X", "in", 0.03, 0)
        b_si.nodes.append(helper.make_node("Sigmoid", [x_si], ["sig_raw"]))
        sig_dq = b_si.qdq("sig_raw", "sig", 1.0 / 255.0, -128)
        b_si.nodes.append(helper.make_node("Mul", [x_si, sig_dq], ["mul_raw"]))
        mul_dq = b_si.qdq("mul_raw", "mul", 0.03, 0)
        g_si = helper.make_graph(
            b_si.nodes,
            "shared_silu_g",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 8, 4, 4])],
            [
                helper.make_tensor_value_info(sig_dq, TensorProto.FLOAT, [1, 8, 4, 4]),
                helper.make_tensor_value_info(mul_dq, TensorProto.FLOAT, [1, 8, 4, 4]),
            ],
            initializer=b_si.inits,
        )
        m_si = helper.make_model(g_si, opset_imports=[helper.make_opsetid("", 21)])
        onnx.checker.check_model(m_si)
        _assert_multi_0ulp(m_si, {"X": rng.uniform(-1.0, 1.0, size=(1, 8, 4, 4)).astype(np.float32)}, label="shared_silu")

        # (2) Aliased outputs (`Y2 = Identity(Y1)`) & 23-byte name truncation collision disambiguation.
        b_al = OnnxQDQGraphBuilder("aliased_outputs", act_dtype=DType.INT8)
        x_al = b_al.qdq("X", "in", 0.03, 0)
        c_al = b_al.conv2d(rng, x_al, "c0", 8, 8, kh=1, kw=1, pad=0, act="relu")
        long_out0 = "very_long_output_binding_name_collision_head_alpha"
        long_out1 = "very_long_output_binding_name_collision_head_beta"
        b_al.nodes.append(helper.make_node("Identity", [c_al], [long_out0]))
        b_al.nodes.append(helper.make_node("Identity", [c_al], [long_out1]))
        sh_al = b_al.const("rsh_shape", np.array([1, 128], dtype=np.int64))
        b_al.nodes.append(helper.make_node("Reshape", [c_al, sh_al], ["flat_out"]))
        g_al = helper.make_graph(
            b_al.nodes,
            "aliased_outputs_g",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 8, 4, 4])],
            [
                helper.make_tensor_value_info(long_out0, TensorProto.FLOAT, [1, 8, 4, 4]),
                helper.make_tensor_value_info(long_out1, TensorProto.FLOAT, [1, 8, 4, 4]),
                helper.make_tensor_value_info("flat_out", TensorProto.FLOAT, [1, 128]),
            ],
            initializer=b_al.inits,
        )
        m_al = helper.make_model(g_al, opset_imports=[helper.make_opsetid("", 21)])
        onnx.checker.check_model(m_al)
        comp_al, _, emu_al = _assert_multi_0ulp(
            m_al, {"X": rng.uniform(-1.0, 1.0, size=(1, 8, 4, 4)).astype(np.float32)}, label="aliased_outputs",
        )
        out_bds = [bd for bd in unpack_package_io_bindings(comp_al.pkg_bytes, comp_al.header) if bd.direction == IO_DIR_OUTPUT]
        self.assertEqual(len(out_bds), 3)
        self.assertEqual(len({bd.name for bd in out_bds}), 3)
        for bd in out_bds:
            self.assertLessEqual(len(bd.name.encode("utf-8")), 23)
            self.assertEqual(bd.pack()[36 + 23], 0)
        self.assertEqual(emu_al[out_bds[0].name].shape, (4, 4, 8))
        self.assertEqual(emu_al[out_bds[1].name].shape, (4, 4, 8))
        self.assertEqual(emu_al[out_bds[2].name].shape, (1, 1, 128))

        # Check metadata dict & C header multi-IO macros.
        meta_al = build_metadata_dict(comp_al.header, comp_al.lowered, len(comp_al.pkg_bytes))
        self.assertEqual(len(meta_al["inputs"]), 1)
        self.assertEqual(len(meta_al["outputs"]), 3)
        hdr_c = format_c_header(comp_al.pkg_bytes, comp_al.lowered)
        self.assertIn("#define LITENPU_MODEL_NUM_OUTPUTS  3u", hdr_c)

        # (3) ArgMax with C=140 > 128 -> INT32 index without clamping at 127.
        b_am = OnnxQDQGraphBuilder("argmax_140", act_dtype=DType.INT8)
        x_am = b_am.qdq("X", "in", 0.05, 0)
        b_am.nodes.append(helper.make_node("ArgMax", [x_am], ["idx_out"], axis=1, keepdims=1))
        g_am = helper.make_graph(
            b_am.nodes,
            "argmax_140_g",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 140, 2, 2])],
            [helper.make_tensor_value_info("idx_out", TensorProto.INT64, [1, 1, 2, 2])],
            initializer=b_am.inits,
        )
        m_am = helper.make_model(g_am, opset_imports=[helper.make_opsetid("", 21)])
        onnx.checker.check_model(m_am)
        x_am_fp = rng.uniform(-1.0, 0.2, size=(1, 140, 2, 2)).astype(np.float32)
        x_am_fp[0, 135, 0, 0] = 3.0
        x_am_fp[0, 139, 1, 1] = 3.0
        x_am_fp[0, 12,  0, 1] = 3.0
        x_am_fp[0, 129, 1, 0] = 3.0
        comp_am, ir_q_am, emu_q_am, _ = _assert_ir_vs_emulator_0ulp(
            self, m_am, cfg, x_am_fp, label="argmax_140", c_sw=getattr(self, "c_sw", None),
        )
        self.assertEqual(comp_am.header.output_dtype, int(DType.INT32))
        self.assertEqual(ir_q_am.dtype, np.int32)
        self.assertEqual(set(emu_q_am.tolist()), {12, 129, 135, 139})

        # (4) 3D NCL Split + GroupNormalization + BatchNormalization.
        b_1d = OnnxQDQGraphBuilder("ncl_split_gn_bn", act_dtype=DType.INT8)
        x_1d = b_1d.qdq("X", "in", 0.03, -2)
        sp_sz = b_1d.const("sp_sizes", np.array([8, 8], dtype=np.int64))
        b_1d.nodes.append(helper.make_node("Split", [x_1d, sp_sz], ["sp0", "sp1"], axis=1))
        b_1d.nodes.append(helper.make_node(
            "GroupNormalization",
            [
                "sp0",
                b_1d.const("gn_g", rng.uniform(0.5, 1.5, size=(8,)).astype(np.float32)),
                b_1d.const("gn_b", rng.uniform(-0.2, 0.2, size=(8,)).astype(np.float32)),
            ],
            ["gn_r"],
            num_groups=2,
            epsilon=1e-5,
        ))
        y_gn1d = b_1d.qdq("gn_r", "gn", 0.035, 1)
        b_1d.nodes.append(helper.make_node(
            "BatchNormalization",
            [
                "sp1",
                b_1d.const("bn_s", rng.uniform(0.5, 1.5, size=(8,)).astype(np.float32)),
                b_1d.const("bn_b", rng.uniform(-0.2, 0.2, size=(8,)).astype(np.float32)),
                b_1d.const("bn_m", rng.uniform(-0.2, 0.2, size=(8,)).astype(np.float32)),
                b_1d.const("bn_v", rng.uniform(0.2, 1.5, size=(8,)).astype(np.float32)),
            ],
            ["bn_r"],
            epsilon=1e-5,
        ))
        y_bn1d = b_1d.qdq("bn_r", "bn", 0.035, -1)
        g_1d = helper.make_graph(
            b_1d.nodes,
            "ncl_split_gn_bn_g",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 16, 12])],
            [
                helper.make_tensor_value_info(y_gn1d, TensorProto.FLOAT, [1, 8, 12]),
                helper.make_tensor_value_info(y_bn1d, TensorProto.FLOAT, [1, 8, 12]),
            ],
            initializer=b_1d.inits,
        )
        m_1d = helper.make_model(g_1d, opset_imports=[helper.make_opsetid("", 21)])
        onnx.checker.check_model(m_1d)
        _assert_multi_0ulp(m_1d, {"X": rng.uniform(-1.0, 1.0, size=(1, 16, 12)).astype(np.float32)}, label="ncl_split_gn_bn")

        # (5) Per-input 2-input hybrid (NCHW image + 4D attention [1, H, S, D]).
        b_hy = OnnxQDQGraphBuilder("hybrid_nchw_attn", act_dtype=DType.INT8)
        x_img = b_hy.qdq("X_img", "img", 0.03, 0)
        x_att = b_hy.qdq("X_attn", "att", 0.03, 0)
        y_img = b_hy.conv2d(rng, x_img, "c0", 8, 8, kh=3, kw=3, pad=1, act="relu")
        w_att, _ = b_hy.weight_2d(rng, "watt", 16, 16)
        b_hy.nodes.append(helper.make_node("MatMul", [x_att, w_att], ["att_r"]))
        y_att = b_hy.qdq("att_r", "yatt", 0.04, 0)
        g_hy = helper.make_graph(
            b_hy.nodes,
            "hybrid_nchw_attn_g",
            [
                helper.make_tensor_value_info("X_img",  TensorProto.FLOAT, [1, 8, 4, 4]),
                helper.make_tensor_value_info("X_attn", TensorProto.FLOAT, [1, 4, 6, 16]),
            ],
            [
                helper.make_tensor_value_info(y_img, TensorProto.FLOAT, [1, 8, 4, 4]),
                helper.make_tensor_value_info(y_att, TensorProto.FLOAT, [1, 4, 6, 16]),
            ],
            initializer=b_hy.inits,
        )
        m_hy = helper.make_model(g_hy, opset_imports=[helper.make_opsetid("", 21)])
        onnx.checker.check_model(m_hy)
        comp_hy, _, _ = _assert_multi_0ulp(
            m_hy,
            {
                "X_img":  rng.uniform(-1.0, 1.0, size=(1, 8, 4, 4)).astype(np.float32),
                "X_attn": rng.uniform(-1.0, 1.0, size=(1, 4, 6, 16)).astype(np.float32),
            },
            label="hybrid_nchw_attn",
        )
        self.assertEqual(comp_hy.graph_ir.tensors["X_img"].orig_nchw_shape, (1, 8, 4, 4))
        self.assertIsNone(comp_hy.graph_ir.tensors["X_attn"].orig_nchw_shape)

        # (6) retarget_hw_config preserves non-feature fields.
        custom_cfg = HardwareConfig(
            features=HWFeature.FULL, cmdq_fifo_depth=64, max_ring_order=12,
            phys_addr_width=36, norm_max_row_bytes=8192, resize_max_pixel_bytes=2048,
        )
        cloned_cfg = retarget_hw_config(custom_cfg, HWFeature.CNN)
        self.assertEqual(cloned_cfg.features, HWFeature.CNN)
        self.assertEqual(cloned_cfg.cmdq_fifo_depth, 64)
        self.assertEqual(cloned_cfg.max_ring_order, 12)
        self.assertEqual(cloned_cfg.phys_addr_width, 36)
        self.assertEqual(cloned_cfg.norm_max_row_bytes, 8192)
        self.assertEqual(cloned_cfg.resize_max_pixel_bytes, 2048)

    def test_12_groupnorm_opset_scale_bias_validation_0ulp(self):
        """Verify opset-aware GroupNorm/InstanceNorm scale/bias shape validation & 0-ULP vs ORT/emulator/C-SW."""
        try:
            import onnxruntime as ort
        except ImportError:
            ort = None

        cfg = HardwareConfig(features=HWFeature.VIT)
        in_c, num_groups = 16, 4

        def _build_gn_model(
            opset: int,
            scale_shape: tuple[int, ...],
            bias_shape: tuple[int, ...],
            op_type: str = "GroupNormalization",
            rng_seed: int = 0,
        ) -> tuple[onnx.ModelProto, str, np.ndarray]:
            r = np.random.default_rng(rng_seed)
            b = OnnxQDQGraphBuilder(f"{op_type.lower()}_{opset}", act_dtype=DType.INT8)
            x = b.qdq("X", "in", 0.03, -2)
            g_arr = r.uniform(0.5, 1.5, size=scale_shape).astype(np.float32)
            b_arr = r.uniform(-0.2, 0.2, size=bias_shape).astype(np.float32)
            attrs = {"epsilon": 1e-5}
            if op_type == "GroupNormalization":
                attrs["num_groups"] = num_groups
            b.nodes.append(
                helper.make_node(
                    op_type,
                    [x, b.const("scale", g_arr), b.const("bias", b_arr)],
                    ["gn_r"],
                    **attrs,
                )
            )
            y = b.qdq("gn_r", "out", 0.035, 1)
            b.nodes.append(helper.make_node("Identity", [y], ["Y"]))
            q_out_name = next(
                n.output[0]
                for n in b.nodes
                if n.op_type == "QuantizeLinear" and n.input[0] == "gn_r"
            )
            graph = helper.make_graph(
                b.nodes,
                f"{op_type.lower()}_{opset}_g",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, in_c, 4, 4])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, in_c, 4, 4])],
                b.inits,
            )
            model = helper.make_model(
                graph,
                opset_imports=[helper.make_opsetid("", opset)],
                ir_version=(9 if opset < 21 else 10),
            )
            x_fp = r.uniform(-1.0, 1.0, size=(1, in_c, 4, 4)).astype(np.float32)
            return model, q_out_name, x_fp

        # 1. Valid opset 18 (G,), opset 21 (C,), and opset 23 (C,) pass IR + Emulator + C-SW + ORT (0-ULP).
        for opset, param_shape in ((18, (num_groups,)), (21, (in_c,)), (23, (in_c,))):
            with self.subTest(valid_opset=opset, shape=param_shape):
                model, q_out_name, x_fp = _build_gn_model(opset, param_shape, param_shape, rng_seed=0)
                if opset >= 21:
                    onnx.checker.check_model(model)
                _comp, _ir_q, emu_q, _q_in = _assert_ir_vs_emulator_0ulp(
                    self, model, cfg, x_fp, label=f"gn_opset{opset}", c_sw=self.c_sw,
                )
                if ort is not None:
                    m_q = onnx.ModelProto()
                    m_q.CopyFrom(model)
                    m_q.graph.output.append(helper.make_tensor_value_info(q_out_name, TensorProto.INT8, None))
                    so = ort.SessionOptions()
                    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                    sess = ort.InferenceSession(
                        m_q.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"]
                    )
                    _, ort_q = sess.run(["Y", q_out_name], {"X": x_fp})
                    ort_q_nhwc = np.ascontiguousarray(ort_q[0].transpose(1, 2, 0)).reshape(-1)
                    np.testing.assert_array_equal(
                        emu_q, ort_q_nhwc,
                        err_msg=f"GroupNormalization opset {opset} emulator != ORT (0-ULP)",
                    )

        # 2. Invalid shapes must fail loudly with ValueError.
        invalid_cases = [
            (18, "GroupNormalization", (in_c,),       (num_groups,)),
            (18, "GroupNormalization", (num_groups,), (in_c,)),
            (18, "GroupNormalization", (),            (num_groups,)),
            (21, "GroupNormalization", (num_groups,), (in_c,)),
            (21, "GroupNormalization", (in_c,),       (num_groups,)),
            (21, "GroupNormalization", (3,),          (in_c,)),
            (21, "GroupNormalization", (1, in_c),     (in_c,)),
            (23, "GroupNormalization", (num_groups,), (in_c,)),
            (23, "GroupNormalization", (in_c,),       (3,)),
            (23, "GroupNormalization", (in_c,),       (1, in_c)),
            (23, "InstanceNormalization", (num_groups,), (in_c,)),
            (23, "InstanceNormalization", (in_c,),       (1, in_c)),
        ]
        for opset, op_type, sc_shp, b_shp in invalid_cases:
            with self.subTest(invalid_opset=opset, op=op_type, sc=sc_shp, b=b_shp):
                bad_model, _, _ = _build_gn_model(opset, sc_shp, b_shp, op_type=op_type)
                with self.assertRaises(ValueError):
                    compile_onnx_to_package(bad_model, hw_config=cfg)

    def test_13_ncl_layout_lowering_edge_cases(self):
        """Verify IO_LAYOUT_NCL lowering for nchw_flattened_cs and spatial-drop Reduce/Gather vs 3D RAW."""
        try:
            import onnxruntime as ort
        except ImportError:
            ort = None

        cfg = HardwareConfig(features=HWFeature.FULL)
        rng = np.random.default_rng(1301)

        def _run_ort_q_out(model: onnx.ModelProto, q_name: str, x_fp: np.ndarray) -> np.ndarray | None:
            if ort is None:
                return None
            m_q = onnx.ModelProto()
            m_q.CopyFrom(model)
            m_q.graph.output.append(helper.make_tensor_value_info(q_name, TensorProto.INT8, None))
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            sess = ort.InferenceSession(m_q.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
            _, q_ort = sess.run(["Y", q_name], {"X": x_fp})
            return np.asarray(q_ort)

        # Case A: 4D NCHW (1, C=8, H=2, W=4) -> Reshape -> 3D (1, 8, 8) (`nchw_flattened_cs=True`) graph output.
        b_res = OnnxQDQGraphBuilder("nchw_flat_3d_out", act_dtype=DType.INT8)
        x_a = b_res.qdq("X", "in", 0.03, -4)
        c_a = b_res.conv2d(rng, x_a, "c0", 4, 8, kh=3, kw=3, pad=1, act="relu")
        b_res.nodes.append(
            helper.make_node("Reshape", [c_a, b_res.const("r_shp", np.array([1, 8, 8], dtype=np.int64))], ["r_out"])
        )
        y_a = b_res.qdq("r_out", "out", 0.03, -4)
        m_a = b_res.finalize("X", (1, 4, 2, 4), y_a, (1, 8, 8))
        comp_a = compile_onnx_to_package(m_a, hw_config=cfg)
        bds_a  = unpack_package_io_bindings(comp_a.pkg_bytes, comp_a.header)
        self.assertEqual(bds_a[0].layout, IO_LAYOUT_NCHW)
        self.assertEqual(bds_a[1].layout, IO_LAYOUT_NCL)
        self.assertEqual((bds_a[1].ndim, bds_a[1].shape0, bds_a[1].shape1, bds_a[1].shape2), (3, 1, 8, 8))

        x_a_fp = rng.uniform(-1.0, 1.0, size=(1, 4, 2, 4)).astype(np.float32)
        q_a_in = quantize_input_nchw_to_nhwc(x_a_fp, comp_a.lowered.input_scale, comp_a.lowered.input_zp, DType.INT8, nchw=True)
        emu_a_raw = GoldenTileEmulator(comp_a.pkg_bytes, cfg).run(q_a_in)
        c_a_raw, _ = self.c_sw.run_package(comp_a.pkg_bytes, q_a_in, cfg)
        np.testing.assert_array_equal(np.asarray(c_a_raw, dtype=np.int8).reshape(-1), emu_a_raw.reshape(-1))
        emu_a  = emu_a_raw.reshape(1, 8, 8).transpose(0, 2, 1)
        q_a_ort = _run_ort_q_out(m_a, f"{y_a[:-3]}_q" if y_a.endswith("_dq") else y_a, x_a_fp)
        if q_a_ort is not None:
            self.assertLessEqual(int(np.max(np.abs(emu_a.astype(np.int32) - q_a_ort.astype(np.int32)))), 1)
            self.assertFalse(np.array_equal(emu_a_raw.reshape(1, 8, 8), q_a_ort))

        # Case B1: 4D NCHW (1, C=8, H=4, W=8) -> ReduceMean(axis=2, keepdims=0) -> 3D (1, 8, 8) (`IO_LAYOUT_NCL`).
        b_red = OnnxQDQGraphBuilder("nchw_reduce_h_3d_out", act_dtype=DType.INT8)
        x_b = b_red.qdq("X", "in", 0.03, -4)
        c_b = b_red.conv2d(rng, x_b, "c0", 4, 8, kh=3, kw=3, pad=1, act="relu")
        b_red.nodes.append(
            helper.make_node("ReduceMean", [c_b, b_red.const("axes", np.array([2], dtype=np.int64))], ["rm_out"], keepdims=0)
        )
        y_b = b_red.qdq("rm_out", "out", 0.03, -4)
        m_b = b_red.finalize("X", (1, 4, 4, 8), y_b, (1, 8, 8))
        comp_b = compile_onnx_to_package(m_b, hw_config=cfg)
        bds_b  = unpack_package_io_bindings(comp_b.pkg_bytes, comp_b.header)
        self.assertEqual(bds_b[1].layout, IO_LAYOUT_NCL)
        self.assertEqual((bds_b[1].ndim, bds_b[1].shape0, bds_b[1].shape1, bds_b[1].shape2), (3, 1, 8, 8))

        x_b_fp = rng.uniform(-1.0, 1.0, size=(1, 4, 4, 8)).astype(np.float32)
        q_b_in = quantize_input_nchw_to_nhwc(x_b_fp, comp_b.lowered.input_scale, comp_b.lowered.input_zp, DType.INT8, nchw=True)
        emu_b_raw = GoldenTileEmulator(comp_b.pkg_bytes, cfg).run(q_b_in)
        c_b_raw, _ = self.c_sw.run_package(comp_b.pkg_bytes, q_b_in, cfg)
        np.testing.assert_array_equal(np.asarray(c_b_raw, dtype=np.int8).reshape(-1), emu_b_raw.reshape(-1))
        emu_b  = emu_b_raw.reshape(1, 8, 8).transpose(0, 2, 1)
        q_b_ort = _run_ort_q_out(m_b, f"{y_b[:-3]}_q", x_b_fp)
        if q_b_ort is not None:
            self.assertLessEqual(int(np.max(np.abs(emu_b.astype(np.int32) - q_b_ort.astype(np.int32)))), 1)
            self.assertFalse(np.array_equal(emu_b_raw.reshape(1, 8, 8), q_b_ort))

        # Case B2: 4D NCHW (1, C=8, H=4, W=6) -> scalar Gather(axis=2, idx=1) -> 3D (1, 8, 6) (`IO_LAYOUT_NCL`).
        b_gat = OnnxQDQGraphBuilder("nchw_gather_h_3d_out", act_dtype=DType.INT8)
        x_g = b_gat.qdq("X", "in", 0.03, -4)
        c_g = b_gat.conv2d(rng, x_g, "c0", 4, 8, kh=3, kw=3, pad=1, act="relu")
        b_gat.nodes.append(
            helper.make_node("Gather", [c_g, b_gat.const("idx", np.array(1, dtype=np.int64))], ["g_out"], axis=2)
        )
        y_g = b_gat.qdq("g_out", "out", 0.03, -4)
        m_g = b_gat.finalize("X", (1, 4, 4, 6), y_g, (1, 8, 6))
        comp_g = compile_onnx_to_package(m_g, hw_config=cfg)
        bds_g  = unpack_package_io_bindings(comp_g.pkg_bytes, comp_g.header)
        self.assertEqual(bds_g[1].layout, IO_LAYOUT_NCL)
        self.assertEqual((bds_g[1].ndim, bds_g[1].shape0, bds_g[1].shape1, bds_g[1].shape2), (3, 1, 8, 6))

        x_g_fp = rng.uniform(-1.0, 1.0, size=(1, 4, 4, 6)).astype(np.float32)
        q_g_in = quantize_input_nchw_to_nhwc(x_g_fp, comp_g.lowered.input_scale, comp_g.lowered.input_zp, DType.INT8, nchw=True)
        emu_g_raw = GoldenTileEmulator(comp_g.pkg_bytes, cfg).run(q_g_in)
        c_g_raw, _ = self.c_sw.run_package(comp_g.pkg_bytes, q_g_in, cfg)
        np.testing.assert_array_equal(np.asarray(c_g_raw, dtype=np.int8).reshape(-1), emu_g_raw.reshape(-1))
        emu_g  = emu_g_raw.reshape(1, 6, 8).transpose(0, 2, 1)
        q_g_ort = _run_ort_q_out(m_g, f"{y_g[:-3]}_q", x_g_fp)
        if q_g_ort is not None:
            self.assertLessEqual(int(np.max(np.abs(emu_g.astype(np.int32) - q_g_ort.astype(np.int32)))), 1)
            self.assertFalse(np.array_equal(emu_g_raw.reshape(1, 8, 6), q_g_ort))

        # Case C: Channel-axis ReduceMean(axis=1, keepdims=0) stays RAW ((1, H, W) row-major), and
        # genuine 3D sequence [1, S=8, C=8] (even with S==C) stays IO_LAYOUT_RAW.
        b_ch = OnnxQDQGraphBuilder("nchw_reduce_c_raw", act_dtype=DType.INT8)
        x_rc = b_ch.qdq("X", "in", 0.03, -4)
        c_rc = b_ch.conv2d(rng, x_rc, "c0", 4, 8, kh=3, kw=3, pad=1, act="relu")
        b_ch.nodes.append(
            helper.make_node("ReduceMean", [c_rc, b_ch.const("axes", np.array([1], dtype=np.int64))], ["rmc_out"], keepdims=0)
        )
        y_rc = b_ch.qdq("rmc_out", "out", 0.03, -4)
        m_rc = b_ch.finalize("X", (1, 4, 4, 6), y_rc, (1, 4, 6))
        comp_rc = compile_onnx_to_package(m_rc, hw_config=cfg)
        bds_rc  = unpack_package_io_bindings(comp_rc.pkg_bytes, comp_rc.header)
        self.assertEqual(bds_rc[1].layout, IO_LAYOUT_RAW)

        b_seq = OnnxQDQGraphBuilder("seq_3d_sym_raw", act_dtype=DType.INT8)
        x_sq = b_seq.qdq("X", "in", 0.03, 0)
        y_sq = b_seq.linear(rng, x_sq, "fc", 8, 8, act="relu")
        m_sq = b_seq.finalize("X", (1, 8, 8), y_sq, (1, 8, 8))
        comp_sq = compile_onnx_to_package(m_sq, hw_config=cfg)
        bds_sq  = unpack_package_io_bindings(comp_sq.pkg_bytes, comp_sq.header)
        self.assertEqual(bds_sq[0].layout, IO_LAYOUT_RAW)
        self.assertEqual(bds_sq[1].layout, IO_LAYOUT_RAW)


if __name__ == "__main__":
    unittest.main()
