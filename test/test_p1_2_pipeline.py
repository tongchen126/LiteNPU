#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase P1-2 Verification Suite: Spatial2D Line Buffer, Pointwise Ping-Pong & Intra-Layer `REUSE_EPI`."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
from onnx import TensorProto, helper, numpy_helper

from litenpu.common import (
    ChannelEpilogue,
    DType,
    HWFeature,
    HWOpMode,
    HWTileDesc,
    HardwareConfig,
    SPATIAL_AUX_CACHE_RESET,
    TileFlags,
    align_up,
    get_build_dir,
    quantize_multiplier,
)
from litenpu.compiler import (
    GoldenTileEmulator,
    compile_onnx_to_package,
    pack_weights_nhwc_to_tiles,
)
from test.harness import (
    LITENPU_OK,
    AlignedBuffer,
    CHwTileDesc,
    CTileDesc,
    HostCSWRuntime,
    MigenRTLRunner,
    VivadoXSimRunner,
    assert_0ulp_byte_exact,
    build_parametric_gemm_onnx,
    generate_distribution_sample,
    is_vivado_xsim_available,
    pack_flags_word,
    pack_quant_word,
    pack_win_cfg,
    quantize_for_graph,
    run_ir_reference,
)


_WORK_ROOT = get_build_dir("harness")


def _qdq(ns: list, ins: list, src: str, tag: str, scale: float, zp: int = 0, u8: bool = False) -> str:
    dt = np.uint8 if u8 else np.int8
    ins.extend([
        numpy_helper.from_array(np.array(scale, dtype=np.float32), f"{tag}_sc"),
        numpy_helper.from_array(np.array(zp, dtype=dt), f"{tag}_zp"),
    ])
    ns.append(helper.make_node("QuantizeLinear", [src, f"{tag}_sc", f"{tag}_zp"], [f"{tag}_q"]))
    ns.append(helper.make_node("DequantizeLinear", [f"{tag}_q", f"{tag}_sc", f"{tag}_zp"], [f"{tag}_dq"]))
    return f"{tag}_dq"


def _build_conv2d_qdq_onnx(
    *,
    name: str,
    in_c: int,
    in_h: int,
    in_w: int,
    out_c: int,
    kh: int,
    kw: int,
    sh: int = 1,
    sw: int = 1,
    dh: int = 1,
    dw: int = 1,
    pads: tuple[int, int, int, int] = (0, 0, 0, 0),
    group: int = 1,
    u8: bool = False,
    asym_w: bool = False,
    seed: int = 123,
):
    rng = np.random.default_rng(seed)
    ns, ins = [], []
    zp_in = 120 if u8 else -7
    zp_out = 132 if u8 else 5
    x_dq = _qdq(ns, ins, "X", "xin", 0.045, zp_in, u8=u8)

    w_shape = (out_c, in_c // group, kh, kw)
    w_fp = (rng.standard_normal(w_shape) * 0.16).astype(np.float32)
    w_sc = np.maximum(np.max(np.abs(w_fp.reshape(out_c, -1)), axis=1) / 60.0, 1e-4).astype(np.float32)
    if u8:
        w_zp_v = rng.integers(110, 145, size=(out_c,), dtype=np.uint8) if asym_w else np.full((out_c,), 128, dtype=np.uint8)
        w_q = np.clip(np.rint(w_fp / w_sc[:, None, None, None]) + w_zp_v[:, None, None, None], 0, 255).astype(np.uint8)
    else:
        w_zp_v = rng.integers(-15, 16, size=(out_c,), dtype=np.int8) if asym_w else np.zeros((out_c,), dtype=np.int8)
        w_q = np.clip(np.rint(w_fp / w_sc[:, None, None, None]) + w_zp_v[:, None, None, None], -127, 127).astype(np.int8)

    ins.extend([
        numpy_helper.from_array(w_q, "cw_q"),
        numpy_helper.from_array(w_sc, "cw_sc"),
        numpy_helper.from_array(w_zp_v, "cw_zp"),
        numpy_helper.from_array((rng.standard_normal((out_c,)) * 0.03).astype(np.float32), "cb"),
    ])
    ns.append(helper.make_node("DequantizeLinear", ["cw_q", "cw_sc", "cw_zp"], ["cw_dq"], axis=0))
    ns.append(helper.make_node(
        "Conv", [x_dq, "cw_dq", "cb"], ["conv_raw"],
        kernel_shape=[kh, kw], strides=[sh, sw], dilations=[dh, dw], pads=list(pads), group=group,
    ))
    ns.append(helper.make_node("Relu", ["conv_raw"], ["conv_relu"]))
    y_dq = _qdq(ns, ins, "conv_relu", "yout", 0.055, zp_out, u8=u8)
    ns.append(helper.make_node("Identity", [y_dq], ["Y"]))

    eff_kh = (kh - 1) * dh + 1
    eff_kw = (kw - 1) * dw + 1
    out_h = (in_h + pads[0] + pads[2] - eff_kh) // sh + 1
    out_w = (in_w + pads[1] + pads[3] - eff_kw) // sw + 1
    return helper.make_model(
        helper.make_graph(
            ns, name,
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, in_c, in_h, in_w])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, out_c, out_h, out_w])],
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )


def _build_pool_qdq_onnx(
    *,
    name: str,
    op: str,
    c: int,
    h: int,
    w: int,
    kh: int = 2,
    kw: int = 2,
    sh: int = 2,
    sw: int = 2,
    pads: tuple[int, int, int, int] = (0, 0, 0, 0),
    count_include_pad: int = 0,
    u8: bool = False,
):
    ns, ins = [], []
    zp_in = 122 if u8 else -6
    x_dq = _qdq(ns, ins, "X", "xin", 0.045, zp_in, u8=u8)
    attrs = dict(kernel_shape=[kh, kw], strides=[sh, sw], pads=list(pads))
    if op == "AveragePool":
        attrs["count_include_pad"] = count_include_pad
    ns.append(helper.make_node(op, [x_dq], ["p_raw"], **attrs))
    out_sc = 0.045 if op == "MaxPool" else 0.049
    out_zp = zp_in if op == "MaxPool" else (126 if u8 else -3)
    y_dq = _qdq(ns, ins, "p_raw", "yout", out_sc, out_zp, u8=u8)
    ns.append(helper.make_node("Identity", [y_dq], ["Y"]))
    out_h = (h + pads[0] + pads[2] - kh) // sh + 1
    out_w = (w + pads[1] + pads[3] - kw) // sw + 1
    return helper.make_model(
        helper.make_graph(
            ns, name,
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, c, h, w])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, c, out_h, out_w])],
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )


def _build_pointwise_qdq_onnx(
    *,
    name: str,
    op: str,
    c: int,
    h: int,
    w: int,
    bcast_in2: bool = False,
    with_hardswish: bool = False,
    u8: bool = False,
    seed: int = 99,
):
    rng = np.random.default_rng(seed)
    ns, ins = [], []
    zp_a = 120 if u8 else -8
    zp_b = 134 if u8 else 6
    zp_y = 128 if u8 else -2
    x_dq = _qdq(ns, ins, "X", "xin", 0.045, zp_a, u8=u8)

    if op == "HardSwish":
        ns.append(helper.make_node("HardSwish", [x_dq], ["act_raw"]))
        y_dq = _qdq(ns, ins, "act_raw", "yout", 0.050, zp_y, u8=u8)
        ns.append(helper.make_node("Identity", [y_dq], ["Y"]))
    else:
        if bcast_in2:
            ns.append(helper.make_node("GlobalAveragePool", [x_dq], ["b_gap"]))
            b_dq = _qdq(ns, ins, "b_gap", "qb", 0.048, zp_b, u8=u8)
            a_dq = x_dq
        else:
            b_const = (rng.uniform(-1.0, 1.0, size=(1, c, h, w)) * 0.5).astype(np.float32)
            dt_np = np.uint8 if u8 else np.int8
            qmin, qmax = (0, 255) if u8 else (-128, 127)
            b_q = np.clip(np.rint(b_const / 0.052) + zp_b, qmin, qmax).astype(dt_np)
            ins.extend([
                numpy_helper.from_array(b_q, "b_init_q"),
                numpy_helper.from_array(np.array(0.052, dtype=np.float32), "b_init_sc"),
                numpy_helper.from_array(np.array(zp_b, dtype=dt_np), "b_init_zp"),
            ])
            ns.append(helper.make_node("DequantizeLinear", ["b_init_q", "b_init_sc", "b_init_zp"], ["b_dq"]))
            a_dq = x_dq
            b_dq = "b_dq"

        ns.append(helper.make_node(op, [a_dq, b_dq], ["pw_raw"]))
        pw_dq = _qdq(ns, ins, "pw_raw", "pw_mid", 0.060, zp_y, u8=u8)
        if with_hardswish:
            ns.append(helper.make_node("HardSwish", [pw_dq], ["hs_raw"]))
            y_dq = _qdq(ns, ins, "hs_raw", "yout", 0.055, zp_y, u8=u8)
        else:
            y_dq = pw_dq
        ns.append(helper.make_node("Identity", [y_dq], ["Y"]))

    return helper.make_model(
        helper.make_graph(
            ns, name,
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, c, h, w])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, c, h, w])],
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )


class TestPhaseP12Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _WORK_ROOT.mkdir(parents=True, exist_ok=True)
        cls._tmp = tempfile.TemporaryDirectory(dir=str(_WORK_ROOT), prefix="p1_2_")
        cls.work_dir = Path(cls._tmp.name)
        cls.c_sw = HostCSWRuntime(cls.work_dir)
        cls.migen_ideal = MigenRTLRunner(cls.work_dir, stall_prob=0.0)
        if is_vivado_xsim_available():
            cls.rtl_ideal = VivadoXSimRunner(cls.work_dir, dram_mode="ideal")
            cls.rtl_stall = VivadoXSimRunner(cls.work_dir, dram_mode="stalled")
            cls.rtl_tier_name = "xsim"
        else:
            cls.rtl_ideal = cls.migen_ideal
            cls.rtl_stall = MigenRTLRunner(cls.work_dir, stall_prob=0.20)
            cls.rtl_tier_name = "migen_sim"

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _verify_0ulp_ir_csw_rtl(
        self,
        proto,
        cfg: HardwareConfig,
        *,
        label: str,
        runner: MigenRTLRunner | None = None,
        dist: str = "uniform",
        seed: int = 101,
        cmd_ring: bool = True,
    ) -> dict:
        r = self.rtl_stall if runner is None else runner
        comp = compile_onnx_to_package(proto, hw_config=cfg)
        sample = generate_distribution_sample(
            dist,
            tuple(comp.graph_ir.input_nchw_shape),
            comp.graph_ir.input_scale,
            comp.graph_ir.input_zp,
            comp.graph_ir.input_dtype,
            seed=seed,
        )
        ir_q, _ = run_ir_reference(comp, sample.x_fp32)
        q_in = quantize_for_graph(comp.graph_ir, sample.x_fp32)
        emu_q = GoldenTileEmulator(comp.pkg_bytes, hw_config=cfg).run(q_in).reshape(-1)
        csw_q, _ = self.c_sw.run_package(comp.pkg_bytes, q_in, cfg, cmd_ring=cmd_ring)
        rtl_q, rtl_meta = r.run_package(comp.pkg_bytes, q_in, cfg, seed=seed, cmd_ring=cmd_ring)

        assert_0ulp_byte_exact(ir_q, emu_q, model_name=label, features_expr=cfg.features_expr,
                               sample_name=dist, ref_tier="ir", got_tier="emulator")
        assert_0ulp_byte_exact(ir_q, csw_q, model_name=label, features_expr=cfg.features_expr,
                               sample_name=dist, ref_tier="ir", got_tier="c_sw")
        assert_0ulp_byte_exact(ir_q, rtl_q, model_name=label, features_expr=cfg.features_expr,
                               sample_name=dist, ref_tier="ir", got_tier=self.rtl_tier_name, telemetry=rtl_meta)
        return rtl_meta

    def test_01_spatial2d_line_buffer_0ulp_matrix_fallback_and_cycle_speedup(self):
        """Verify `Spatial2DUnit` Line Buffer 0-ULP across kernels/strides/dilations/odd shapes + fallback + cycle drop."""
        cfg_lb = HardwareConfig(
            tile_m=8, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128,
            features=HWFeature.CNN, sp_linebuf_bytes=8192,
        )
        cfg_nolb = replace(cfg_lb, sp_linebuf_bytes=0)

        # 1. Cycle reduction check on `Conv3x3 s=1 p=1` (`[1, 16, 8, 8] -> [1, 32, 8, 8]`):
        #    Line Buffer caches full rows across both `mt` sliding rows and `nt = 0..1` weight tiles!
        m_c3x3 = _build_conv2d_qdq_onnx(
            name="conv3x3_s1", in_c=16, in_h=8, in_w=8, out_c=32, kh=3, kw=3, sh=1, sw=1,
            pads=(1, 1, 1, 1), seed=201,
        )
        meta_lb = self._verify_0ulp_ir_csw_rtl(m_c3x3, cfg_lb, label="conv3x3_lb", runner=self.rtl_stall, seed=201)
        meta_no = self._verify_0ulp_ir_csw_rtl(m_c3x3, cfg_nolb, label="conv3x3_nolb", runner=self.rtl_stall, seed=201)
        self.assertLess(
            meta_lb["rtl_cycles"], int(meta_no["rtl_cycles"] * 0.72),
            f"Expected substantial Spatial2D Line Buffer cycle reduction, got lb={meta_lb['rtl_cycles']} vs nolb={meta_no['rtl_cycles']}",
        )

        # 2. Diverse spatial geometries (`1x1 pad`, `3x3 s=2`, `d=2`, `5x5 asym pad`, odd `C=3/24/40` & `11x13`):
        cases = [
            ("conv1x1_pad1", _build_conv2d_qdq_onnx(name="c1x1p", in_c=16, in_h=5, in_w=7, out_c=16, kh=1, kw=1, pads=(1, 0, 0, 1), seed=202)),
            ("conv3x3_s2_odd_c3", _build_conv2d_qdq_onnx(name="c3s2_c3", in_c=3, in_h=11, in_w=13, out_c=24, kh=3, kw=3, sh=2, sw=2, pads=(1, 1, 0, 1), u8=True, asym_w=True, seed=203)),
            ("conv3x3_d2_c24", _build_conv2d_qdq_onnx(name="c3d2_c24", in_c=24, in_h=7, in_w=9, out_c=40, kh=3, kw=3, dh=2, dw=2, pads=(2, 1, 1, 2), seed=204)),
            ("conv5x5_asym", _build_conv2d_qdq_onnx(name="c5x5_asym", in_c=16, in_h=7, in_w=8, out_c=24, kh=5, kw=5, sh=1, sw=2, pads=(2, 1, 1, 3), seed=205)),
            ("dwconv3x3_asym", _build_conv2d_qdq_onnx(name="dw3x3", in_c=32, in_h=6, in_w=7, out_c=32, kh=3, kw=3, pads=(1, 1, 1, 1), group=32, u8=True, asym_w=True, seed=206)),
            ("maxpool3x3_s1", _build_pool_qdq_onnx(name="mp3", op="MaxPool", c=32, h=6, w=7, kh=3, kw=3, sh=1, sw=1, pads=(1, 1, 1, 1), u8=True)),
            ("avgpool3x3_excl", _build_pool_qdq_onnx(name="ap3_ex", op="AveragePool", c=16, h=5, w=7, kh=3, kw=3, sh=2, sw=2, pads=(1, 1, 1, 1), count_include_pad=0)),
        ]
        for lbl, proto in cases:
            with self.subTest(case=lbl):
                self._verify_0ulp_ir_csw_rtl(proto, cfg_lb, label=lbl, dist="checkerboard", seed=303)

        # 3. Ultra-wide feature map graceful fallback (`in_w=12 > slot_words=8` when `sp_linebuf_bytes=1024`):
        #    Both `SPATIAL_IM2COL` (`Conv3x3`) and `DW_CONV` must transparently bypass the Line Buffer
        #    and match IR/Emulator/C-SW 0-ULP!
        cfg_tiny_lb = replace(cfg_lb, sp_linebuf_bytes=1024)  # 8 slots x 8 words (128B/slot)
        m_wide_conv = _build_conv2d_qdq_onnx(
            name="wide_conv_fallback", in_c=32, in_h=4, in_w=12, out_c=16, kh=3, kw=3, pads=(1, 1, 1, 1), seed=209
        )
        m_wide_dw = _build_conv2d_qdq_onnx(
            name="wide_dw_fallback", in_c=32, in_h=4, in_w=12, out_c=32, kh=3, kw=3, pads=(1, 1, 1, 1), group=32, seed=210
        )
        self._verify_0ulp_ir_csw_rtl(m_wide_conv, cfg_tiny_lb, label="wide_conv_fb", seed=209)
        self._verify_0ulp_ir_csw_rtl(m_wide_dw, cfg_tiny_lb, label="wide_dw_fb", seed=210)

        # 4. Back-to-back invocations on the SAME address with mutated input data (`SP_CACHE_RESET` safety):
        comp_w = compile_onnx_to_package(m_c3x3, hw_config=cfg_lb)
        q1 = np.full((comp_w.header.input_bytes,), -25, dtype=np.int8)
        q2 = np.full((comp_w.header.input_bytes,), 41, dtype=np.int8)
        emu = GoldenTileEmulator(comp_w.pkg_bytes, hw_config=cfg_lb)
        r1, _ = self.rtl_ideal.run_package(comp_w.pkg_bytes, q1, cfg_lb, seed=1)
        r2, _ = self.rtl_ideal.run_package(comp_w.pkg_bytes, q2, cfg_lb, seed=1)
        np.testing.assert_array_equal(r1, emu.run(q1).reshape(-1))
        np.testing.assert_array_equal(r2, emu.run(q2).reshape(-1))

    def test_02_pointwise_double_buffered_streaming_0ulp_and_throughput_boost(self):
        """Verify `PointwiseEngine` continuous double-buffered bursts (`ADD`, `MUL`, `LUT_ACT`) 0-ULP & speedup."""
        cfg_fast = HardwareConfig(
            tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128,
            features=HWFeature.POINTWISE, pw_chunk_bytes=1024,
        )
        cfg_small = replace(cfg_fast, pw_chunk_bytes=256)

        # Measure continuous streaming cycle reduction vs small single-tile-sized chunks on 8 KiB Add & Mul:
        for op_name in ("Add", "Mul"):
            proto = _build_pointwise_qdq_onnx(name=f"pw_{op_name.lower()}_8k", op=op_name, c=64, h=8, w=16, seed=401)
            m_fast = self._verify_0ulp_ir_csw_rtl(proto, cfg_fast, label=f"{op_name}_1024b", runner=self.rtl_ideal, seed=401)
            m_small = self._verify_0ulp_ir_csw_rtl(proto, cfg_small, label=f"{op_name}_256b", runner=self.rtl_ideal, seed=401)
            self.assertLess(m_fast["rtl_cycles"], m_small["rtl_cycles"])

        # Contiguous + `[1, 1, C]` broadcast + odd non-16-aligned flat stream + `FUSED_LUT` + standalone `LUT_ACT`:
        pw_cases = [
            ("add_bcast_u8", _build_pointwise_qdq_onnx(name="add_bc", op="Add", c=48, h=5, w=7, bcast_in2=True, u8=True, seed=410)),
            ("mul_bcast_hs", _build_pointwise_qdq_onnx(name="mul_bc_hs", op= "Mul", c=32, h=6, w=5, bcast_in2=True, with_hardswish=True, seed=411)),
            ("add_odd_flat", _build_pointwise_qdq_onnx(name="add_odd", op="Add", c=19, h=5, w=7, bcast_in2=False, seed=412)),
            ("mul_odd_flat", _build_pointwise_qdq_onnx(name="mul_odd", op="Mul", c=23, h=3, w=9, bcast_in2=False, u8=True, seed=413)),
            ("lut_act_odd", _build_pointwise_qdq_onnx(name="lut_odd", op="HardSwish", c=21, h=5, w=5, u8=True, seed=414)),
        ]
        for lbl, proto in pw_cases:
            with self.subTest(case=lbl):
                self._verify_0ulp_ir_csw_rtl(proto, cfg_fast, label=lbl, dist="gaussian", seed=450)

    def test_03_reuse_epi_residency_and_hw_epi_addr_mismatch_safety(self):
        """Verify `TileFlags.REUSE_EPI` skips `LOAD_EPI` when `epi_base` matches and safely reloads on mismatch!"""
        cfg = HardwareConfig(tile_m=4, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128, features=HWFeature.FULL)
        rng = np.random.default_rng(512)

        # 1. Multi-tile W4A8 `GROUP_QUANT` GEMM (`M=32, N=32, K=64` -> `8 mt x 2 nt = 16 tiles`):
        #    Exercises `(nt_outer, mt_inner)` `REUSE_EPI` across `mt = 1..7` and reload on `nt = 1`!
        m_w4 = build_parametric_gemm_onnx(
            m_rows=32, k_cols=64, n_cols=32, w_bits=4, group_size=32, is_uint_w=True, asym_w_zp=True, act="Relu", seed=512
        )
        self._verify_0ulp_ir_csw_rtl(m_w4, cfg, label="w4_grp_reuse_epi_ring", runner=self.rtl_stall, seed=512, cmd_ring=True)
        self._verify_0ulp_ir_csw_rtl(m_w4, cfg, label="w4_grp_reuse_epi_csr", runner=self.rtl_ideal, seed=512, cmd_ring=False)

        # 2. Hardware `cached_epi_addr` safety guard test via raw `CommandRing` descriptors:
        #    - Tile 0 loads `epi_0` (`0x1000`);
        #    - Tile 1 sets `REUSE_EPI` with SAME `epi_base = 0x1000` -> MUST skip `LOAD_EPI` (fewer cycles!)
        #      even if we overwrite `0x1000` only in an alternate test, here we verify cycle savings;
        #    - Tile 2 sets `REUSE_EPI` BUGGILY while changing `epi_base = 0x1200` (`epi_1` != `epi_0`) ->
        #      Hardware `epi_base == cached_epi_addr` guard MUST reject reuse and load `epi_1` cleanly!
        mem = bytearray(0x4000)
        x0 = rng.integers(-64, 64, size=(4, 16), dtype=np.int8)
        x1 = rng.integers(-64, 64, size=(4, 16), dtype=np.int8)
        w_nhwc = rng.integers(-32, 32, size=(16, 16), dtype=np.int8)
        w_packed, _, _ = pack_weights_nhwc_to_tiles(w_nhwc, tile_n=16, tile_k=16, simd_k=8)

        m0, r0 = quantize_multiplier(np.full((16,), 0.025))
        m1, r1 = quantize_multiplier(np.full((16,), 0.060))
        epi0 = b"".join(ChannelEpilogue(100 + c * 7, int(m0[c]), int(r0[c]), 0).pack() for c in range(16))
        epi1 = b"".join(ChannelEpilogue(-300 + c * 13, int(m1[c]), int(r1[c]), 0).pack() for c in range(16))

        mem[0x0400 : 0x0400 + x0.nbytes] = x0.tobytes()
        mem[0x0500 : 0x0500 + x1.nbytes] = x1.tobytes()
        mem[0x0800 : 0x0800 + w_packed.nbytes] = w_packed.tobytes()
        mem[0x1000 : 0x1000 + len(epi0)] = epi0
        mem[0x1200 : 0x1200 + len(epi1)] = epi1

        fl = pack_flags_word(op_mode=HWOpMode.GEMM, per_channel=1, m_valid=4)
        q_noreuse = pack_quant_word(0, -128, 127, reuse_epi=False)
        q_reuse = pack_quant_word(0, -128, 127, reuse_epi=True)
        self.assertTrue(bool(q_reuse & int(TileFlags.REUSE_EPI)))

        descs_reuse = [
            HWTileDesc(flags=fl, in_base=0x0400, weight_base=0x0800, epi_base=0x1000, out_base=0x2000,
                       in_row_stride=16, out_row_stride=16, k_len=16, quant_cfg=q_noreuse),
            HWTileDesc(flags=fl, in_base=0x0500, weight_base=0x0800, epi_base=0x1000, out_base=0x2100,
                       in_row_stride=16, out_row_stride=16, k_len=16, quant_cfg=q_reuse),
            # Intentionally pass `REUSE_EPI=1` with a DIFFERENT `epi_base=0x1200`!
            HWTileDesc(flags=fl, in_base=0x0500, weight_base=0x0800, epi_base=0x1200, out_base=0x2200,
                       in_row_stride=16, out_row_stride=16, k_len=16, quant_cfg=q_reuse),
        ]
        descs_plain = [replace(d, quant_cfg=q_noreuse) for d in descs_reuse]

        mem_r = bytearray(mem)
        mem_p = bytearray(mem)
        for i, d in enumerate(descs_reuse):
            mem_r[0x3000 + i * 64 : 0x3000 + (i + 1) * 64] = d.pack()
        for i, d in enumerate(descs_plain):
            mem_p[0x3000 + i * 64 : 0x3000 + (i + 1) * 64] = d.pack()

        out_r, cyc_r, _, _, comp_r, _ = self.migen_ideal.run_cmdq_batch(cfg, mem_r, 0x3000, 3, stall_prob=0.0)
        out_p, cyc_p, _, _, comp_p, _ = self.migen_ideal.run_cmdq_batch(cfg, mem_p, 0x3000, 3, stall_prob=0.0)
        self.assertEqual(comp_r, 3)
        self.assertEqual(comp_p, 3)
        # Tile 1 skipped `ISSUE_EPI_CMD -> LOAD_EPI`, so `cyc_r < cyc_p`:
        self.assertLess(cyc_r, cyc_p)
        # All 3 output tiles (including Tile 2 where `epi_base` changed from `0x1000 -> 0x1200`!) match 0-ULP!
        self.assertEqual(bytes(out_r[0x2000:0x2040]), bytes(out_p[0x2000:0x2040]))
        self.assertEqual(bytes(out_r[0x2100:0x2140]), bytes(out_p[0x2100:0x2140]))
        self.assertEqual(bytes(out_r[0x2200:0x2240]), bytes(out_p[0x2200:0x2240]))
        self.assertNotEqual(bytes(out_r[0x2100:0x2140]), bytes(out_r[0x2200:0x2240]))

        # Also verify `HostCSWRuntime` `submit_desc_batch` matches RTL 0-ULP on the exact same 3 descriptors:
        self.c_sw.set_caps(cfg)
        sw_buf = AlignedBuffer(len(mem_r), bytes(mem_r))
        self.c_sw.lib.litenpu_hal_sw_set_dma_base(sw_buf.addr)
        try:
            import ctypes
            c_arr = ctypes.cast(sw_buf.addr + 0x3000, ctypes.POINTER(CHwTileDesc))
            comp_c = ctypes.c_uint32(0)
            err_c = ctypes.c_uint32(0)
            cyc_c = ctypes.c_uint32(0)
            stl_c = ctypes.c_uint32(0)
            rc = self.c_sw.lib.litenpu_hal_submit_desc_batch(
                0, c_arr, 3,
                ctypes.byref(comp_c), ctypes.byref(err_c), ctypes.byref(cyc_c), ctypes.byref(stl_c),
            )
            self.assertEqual(rc, LITENPU_OK)
            self.assertEqual(sw_buf.read_bytes(0x40, 0x2000), bytes(out_r[0x2000:0x2040]))
            self.assertEqual(sw_buf.read_bytes(0x40, 0x2100), bytes(out_r[0x2100:0x2140]))
            self.assertEqual(sw_buf.read_bytes(0x40, 0x2200), bytes(out_r[0x2200:0x2240]))
        finally:
            self.c_sw.lib.litenpu_hal_sw_set_dma_base(0)


if __name__ == "__main__":
    unittest.main()
