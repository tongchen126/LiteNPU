#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Merged Wave [P2-1 + P3-1] Verification Suite: PAD64, Tile-Blocked, On-Chip Scratchpad & `cd_npu` CDC."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from migen import Module, run_simulation
from litex.build.generic_platform import GenericPlatform
from litex.soc.integration.soc_core import SoCMini
from litedram.common import LiteDRAMNativePort
from litedram.frontend.adapter import LiteDRAMNativePortCDC

from litenpu.bench.models import (
    build_or_load_real_model,
    compile_real_model_for_hw,
)
from litenpu.bench.profiler import (
    compute_analytical_roofline,
    convert_xadc_raw_sample,
    decompose_job_cycle_shares,
)
from litenpu.common import (
    LITENPU_HW_ABI_VERSION,
    LITENPU_PKG_ABI_VERSION,
    LITENPU_SERIAL_ACK,
    LITENPU_SERIAL_SYNC,
    AddrSpaceID,
    ChannelEpilogue,
    DType,
    HWFeature,
    HWOpMode,
    HWTileDesc,
    HardwareConfig,
    LayerFlags,
    OpType,
    PackageHeader,
    SerialCmd,
    TileFlags,
    align_up,
    anti_conflict_row_stride,
    compute_crc32,
    get_build_dir,
    needs_anti_conflict_pad64,
    pack_addr_space_cfg,
    quantize_multiplier,
)
from litenpu.compiler import (
    CompiledPackage,
    GoldenTileEmulator,
    emulate_single_tile,
    export_golden_tile_vectors,
    extract_onnx_qdq_graph,
    lower_graph_ir,
    pack_weights_nhwc_to_tiles,
    serialize_package,
)
from litenpu.frontend import OnChipArenaScratchpad
from litenpu.soc import LiteNPUCore, add_litenpu
from litenpu.software import get_host_sources, get_include_dir
from test.harness import (
    LITENPU_ERR_HW_CAPS_MISMATCH,
    LITENPU_OK,
    EngineDMAHarness,
    HostCSWRuntime,
    VivadoXSimRunner,
    assert_0ulp_byte_exact,
    build_parametric_vit_onnx,
    is_vivado_xsim_available,
    make_native_dram_sim_model,
    pack_flags_word,
    pack_quant_word,
    quantize_for_graph,
    run_golden_emulator,
    run_ir_reference,
)


def _find_cc() -> str:
    cand = os.environ.get("CC", "").strip()
    if cand:
        return shutil.which(cand) or cand
    return shutil.which("gcc") or "gcc"


def _check_0ulp(ref_arr: np.ndarray, got_arr: np.ndarray, model_name: str, ref_tier: str, got_tier: str) -> None:
    assert_0ulp_byte_exact(
        ref_arr,
        got_arr,
        model_name    = model_name,
        features_expr = "FULL",
        sample_name   = "uniform",
        ref_tier      = ref_tier,
        got_tier      = got_tier,
    )


def _qdq(ns: list, ins: list, src: str, tag: str, scale: float, zp: int = 0, u8: bool = False) -> str:
    dt = np.uint8 if u8 else np.int8
    ins.extend([
        numpy_helper.from_array(np.array(scale, dtype=np.float32), f"{tag}_sc"),
        numpy_helper.from_array(np.array(zp, dtype=dt), f"{tag}_zp"),
    ])
    ns.append(helper.make_node("QuantizeLinear", [src, f"{tag}_sc", f"{tag}_zp"], [f"{tag}_q"]))
    ns.append(helper.make_node("DequantizeLinear", [f"{tag}_q", f"{tag}_sc", f"{tag}_zp"], [f"{tag}_dq"]))
    return f"{tag}_dq"


def _add_linear_qdq(
    ns: list,
    ins: list,
    rng: np.random.Generator,
    src_dq: str,
    tag: str,
    in_k: int,
    out_n: int,
    out_scale: float,
    out_zp: int = 0,
    with_relu: bool = False,
) -> str:
    w_fp = (rng.standard_normal((in_k, out_n)) * (0.35 / np.sqrt(max(1, in_k)))).astype(np.float32)
    w_sc = np.maximum(np.max(np.abs(w_fp), axis=0) / 62.0, 1e-4).astype(np.float32)
    w_q  = np.clip(np.rint(w_fp / w_sc[None, :]), -127, 127).astype(np.int8)
    w_zp = np.zeros((out_n,), dtype=np.int8)
    b_fp = (rng.uniform(-0.08, 0.08, size=(out_n,))).astype(np.float32)

    ins.extend([
        numpy_helper.from_array(w_q,  f"{tag}_wq"),
        numpy_helper.from_array(w_sc, f"{tag}_wsc"),
        numpy_helper.from_array(w_zp, f"{tag}_wzp"),
        numpy_helper.from_array(b_fp, f"{tag}_b"),
    ])
    ns.append(helper.make_node("DequantizeLinear", [f"{tag}_wq", f"{tag}_wsc", f"{tag}_wzp"], [f"{tag}_wdq"], axis=1))
    ns.append(helper.make_node("MatMul", [src_dq, f"{tag}_wdq"], [f"{tag}_mm"]))
    ns.append(helper.make_node("Add", [f"{tag}_mm", f"{tag}_b"], [f"{tag}_lin"]))
    pre_out = f"{tag}_lin"
    if with_relu:
        ns.append(helper.make_node("Relu", [pre_out], [f"{tag}_relu"]))
        pre_out = f"{tag}_relu"
    return _qdq(ns, ins, pre_out, f"{tag}_out", out_scale, out_zp, u8=False)


def _build_two_layer_gemm_k1024_model(m_rows: int, k_mid: int, n_out: int, seed: int = 2026) -> onnx.ModelProto:
    rng     = np.random.default_rng(seed)
    ns, ins = [], []
    x_dq    = _qdq(ns, ins, "X", "xin", 0.04, -3)
    h_dq    = _add_linear_qdq(ns, ins, rng, x_dq, "fc1", 16, k_mid, 0.05, -2, with_relu=True)
    y_dq    = _add_linear_qdq(ns, ins, rng, h_dq, "fc2", k_mid, n_out, 0.06, 1, with_relu=False)
    ns.append(helper.make_node("Identity", [y_dq], ["Y"]))

    g = helper.make_graph(
        ns,
        f"mlp_m{m_rows}_k{k_mid}_n{n_out}",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [m_rows, 16])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [m_rows, n_out])],
        initializer=ins,
    )
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)


def _build_gemm_layernorm_gemm_k1024_model(m_rows: int = 18, d_model: int = 1024, n_out: int = 32) -> onnx.ModelProto:
    rng     = np.random.default_rng(7711)
    ns, ins = [], []
    x_dq    = _qdq(ns, ins, "X", "xin", 0.04, 0)
    h_dq    = _add_linear_qdq(ns, ins, rng, x_dq, "proj1", 64, d_model, 0.05, 0, with_relu=False)

    gamma = rng.uniform(0.8, 1.2, size=(d_model,)).astype(np.float32)
    beta  = rng.uniform(-0.05, 0.05, size=(d_model,)).astype(np.float32)
    ins.extend([
        numpy_helper.from_array(gamma, "ln_g"),
        numpy_helper.from_array(beta,  "ln_b"),
    ])
    ns.append(helper.make_node("LayerNormalization", [h_dq, "ln_g", "ln_b"], ["ln_y"], axis=-1, epsilon=1e-5))
    ln_dq = _qdq(ns, ins, "ln_y", "ln_out", 0.045, -1)
    y_dq  = _add_linear_qdq(ns, ins, rng, ln_dq, "proj2", d_model, n_out, 0.06, 2, with_relu=False)
    ns.append(helper.make_node("Identity", [y_dq], ["Y"]))

    g = helper.make_graph(
        ns,
        f"ln_k{d_model}_m{m_rows}",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [m_rows, 64])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [m_rows, n_out])],
        initializer=ins,
    )
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)


def _build_residual_mlp_model(m_rows: int = 32, hidden_c: int = 64, with_w4_head: bool = False) -> onnx.ModelProto:
    """Build `X -> Stem -> (Main1 -> Main2 + Skip) -> Head -> Y` exercising residual & spill."""
    rng     = np.random.default_rng(4242)
    ns, ins = [], []
    x_dq    = _qdq(ns, ins, "X", "xin", 0.04, -4)
    skip_dq = _add_linear_qdq(ns, ins, rng, x_dq, "stem", 32, hidden_c, 0.045, -1, with_relu=True)
    m1_dq   = _add_linear_qdq(ns, ins, rng, skip_dq, "res_fc1", hidden_c, hidden_c, 0.05, 0, with_relu=True)
    m2_dq   = _add_linear_qdq(ns, ins, rng, m1_dq, "res_fc2", hidden_c, hidden_c, 0.05, 2, with_relu=False)

    ns.append(helper.make_node("Add", [m2_dq, skip_dq], ["res_sum"]))
    ns.append(helper.make_node("Relu", ["res_sum"], ["res_relu"]))
    res_dq = _qdq(ns, ins, "res_relu", "res_out", 0.055, -2)

    if with_w4_head:
        # 4-bit `MatMulNBits` head (`N=32, K=hidden_c, block_size=32`) -> CPU fallback under `CNN`!
        n_out    = 32
        blk_sz   = 32
        n_blks   = hidden_c // blk_sz
        nibs_u8  = rng.integers(1, 15, size=(n_out, n_blks, blk_sz), dtype=np.uint8)
        packed   = ((nibs_u8[:, :, 1::2] << 4) | nibs_u8[:, :, 0::2]).astype(np.uint8)
        scales   = rng.uniform(0.015, 0.04, size=(n_out, n_blks)).astype(np.float32)
        ins.extend([
            numpy_helper.from_array(packed, "w4_b"),
            numpy_helper.from_array(scales, "w4_s"),
        ])
        ns.append(
            helper.make_node(
                "MatMulNBits",
                [res_dq, "w4_b", "w4_s"],
                ["head_mm"],
                domain="com.microsoft",
                K=hidden_c,
                N=n_out,
                bits=4,
                block_size=blk_sz,
            )
        )
        y_dq = _qdq(ns, ins, "head_mm", "yout", 0.07, 0)
    else:
        n_out = 32
        y_dq  = _add_linear_qdq(ns, ins, rng, res_dq, "head", hidden_c, n_out, 0.06, 0, with_relu=False)

    ns.append(helper.make_node("Identity", [y_dq], ["Y"]))
    opsets = [helper.make_opsetid("", 18)]
    if with_w4_head:
        opsets.append(helper.make_opsetid("com.microsoft", 1))
    g = helper.make_graph(
        ns,
        f"res_m{m_rows}_c{hidden_c}_w4_{int(with_w4_head)}",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [m_rows, 32])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [m_rows, n_out])],
        initializer=ins,
    )
    return helper.make_model(g, opset_imports=opsets, ir_version=9)


def _compile_model_variant(
    model: onnx.ModelProto,
    work_dir: Path,
    tag: str,
    cfg: HardwareConfig,
    *,
    allow_tile_blocked: bool = True,
    allow_pad64: bool = True,
) -> CompiledPackage:
    onnx_path = work_dir / f"{tag}.onnx"
    onnx.save(model, str(onnx_path))
    graph_ir       = extract_onnx_qdq_graph(str(onnx_path))
    lowered        = lower_graph_ir(
        graph_ir,
        hw_config          = cfg,
        allow_tile_blocked = allow_tile_blocked,
        allow_pad64        = allow_pad64,
    )
    hdr, pkg_bytes = serialize_package(lowered)
    return CompiledPackage(graph_ir=graph_ir, lowered=lowered, header=hdr, pkg_bytes=pkg_bytes)


class TestWaveP2_1AndP3_1(unittest.TestCase):
    """Fast smoke & 0-ULP verification for Phase P2-1 memory optimizations & Phase P3-1 `cd_npu`."""

    @classmethod
    def setUpClass(cls) -> None:
        base_dir = get_build_dir("v3", "p2_1_p3_1_fix_smoke")
        base_dir.mkdir(parents=True, exist_ok=True)
        cls._tmp_dir = tempfile.TemporaryDirectory(dir=str(base_dir), prefix="unit_v2_")
        cls.work_dir = Path(cls._tmp_dir.name)
        cls.c_sw = HostCSWRuntime(cls.work_dir / "c_sw")
        cls.xsim = VivadoXSimRunner(cls.work_dir / "xsim", dram_mode="stalled")

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp_dir"):
            cls._tmp_dir.cleanup()

    def test_01_abi_and_xadc_profiler_helpers(self) -> None:
        """Verify C11 `abi_check.c`, `+64B` stride math, XADC conversion, and dual-clock `cd_npu` profiler."""
        abi_so = self.work_dir / "libabi_check_p2_p3.so"
        abi_c  = Path(__file__).resolve().parent / "c_fixtures" / "abi_check.c"
        subprocess.run(
            [
                _find_cc(), "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                "-shared", "-fPIC", f"-I{get_include_dir()}",
                str(abi_c), "-o", str(abi_so),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(abi_so))
        lib.litenpu_abi_ok.restype = ctypes.c_int
        lib.litenpu_pkg_abi_ok.restype = ctypes.c_int
        self.assertEqual(int(lib.litenpu_abi_ok()), LITENPU_HW_ABI_VERSION)       # HW ABI (CAPS0[31:24])
        self.assertEqual(int(lib.litenpu_pkg_abi_ok()), LITENPU_PKG_ABI_VERSION)  # model package ABI

        # $2^k$ / 512B-multiple (>= 1024B) anti-conflict stride helper checks.
        self.assertFalse(needs_anti_conflict_pad64(512))
        self.assertFalse(needs_anti_conflict_pad64(768))
        self.assertFalse(needs_anti_conflict_pad64(1040))
        self.assertTrue(needs_anti_conflict_pad64(1024))
        self.assertTrue(needs_anti_conflict_pad64(1536))
        self.assertTrue(needs_anti_conflict_pad64(2048))
        self.assertEqual(anti_conflict_row_stride(1024), 1088)
        self.assertEqual(anti_conflict_row_stride(1536), 1600)
        self.assertEqual(anti_conflict_row_stride(2048), 2112)
        self.assertEqual(anti_conflict_row_stride(640),  640)

        # 7-Series XADC raw 12-bit code conversion (`2457 * 503.975 / 4096 - 273.15 = 29.20 C`).
        xa = convert_xadc_raw_sample(
            2457, raw_vccint=1365, raw_vccaux=2458, raw_vccbram=1365,
            temp_divisor=4096, voltage_divisor=4096, temp_scale=503.975, temp_offset=273.15, voltage_scale=3.0,
        )
        self.assertAlmostEqual(float(xa["temp_c"]),   29.20, delta=0.05)
        self.assertAlmostEqual(float(xa["vccint_v"]), 1.000, delta=0.002)
        self.assertAlmostEqual(float(xa["vccaux_v"]), 1.800, delta=0.002)

        # Dual-clock (`sys=100 MHz`, `npu=150 MHz`) GOPS & cycle-share accounting.
        cfg_full = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=64 * 1024)
        rf = compute_analytical_roofline(
            cfg_full,
            logical_ops  = 38_400_000,
            padded_ops   = 38_400_000,
            has_w4_macs  = True,
            e2e_cycles   = 110_000,  # 1.10 ms @ 100 MHz sys
            hw_cycles    = 150_000,  # 1.00 ms @ 150 MHz npu (`hw_cycles > e2e_cycles`!)
            sys_clk_freq = 100_000_000,
            npu_clk_freq = 150_000_000,
        )
        self.assertAlmostEqual(rf["peak_gops"],       38.4, places=2)
        self.assertAlmostEqual(rf["hw_logical_gops"], 38.4, places=2)

        shares = decompose_job_cycle_shares(
            e2e_cycles      = 110_000,
            hw_cycles       = 150_000,
            hw_stall_cycles = 15_000,
            tile_dispatches = 100,
            sys_clk_freq    = 100_000_000,
            npu_clk_freq    = 150_000_000,
        )
        self.assertAlmostEqual(shares["e2e_ms"], 1.10, places=3)
        self.assertAlmostEqual(shares["hw_ms"],  1.00, places=3)
        self.assertGreater(shares["mmio_pct_of_e2e"], 8.0)

    def test_02_pad64_and_tile_blocked_k1024_aligned_and_odd_0ulp(self) -> None:
        """Verify `+64B` (`1088B`) padding & `[M/16, K/16, 16, 16]` tile-blocking at `0-ULP` + `xsim` burst drop."""
        self.assertTrue(is_vivado_xsim_available(), "Vivado xsim must be available in Stage A.")
        cfg = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=0)
        rng = np.random.default_rng(20261207)

        for m_rows, n_out, seed in ((32, 48, 101), (29, 40, 202)):
            model = _build_two_layer_gemm_k1024_model(m_rows=m_rows, k_mid=1024, n_out=n_out, seed=seed)
            x_fp  = rng.uniform(-1.2, 1.2, size=(m_rows, 16)).astype(np.float32)

            comp_base = _compile_model_variant(
                model, self.work_dir, f"k1024_base_m{m_rows}", cfg,
                allow_tile_blocked=False, allow_pad64=False,
            )
            comp_p64  = _compile_model_variant(
                model, self.work_dir, f"k1024_p64_m{m_rows}", cfg,
                allow_tile_blocked=False, allow_pad64=True,
            )
            comp_tb   = _compile_model_variant(
                model, self.work_dir, f"k1024_tb_m{m_rows}", cfg,
                allow_tile_blocked=True, allow_pad64=True,
            )

            # Check emitted LayerFlags on `PAD64` vs `TILE_BLOCKED`.
            self.assertTrue(bool(comp_p64.lowered.layer_descs[0].flags & int(LayerFlags.PAD64_OUT)))
            self.assertTrue(bool(comp_p64.lowered.layer_descs[1].flags & int(LayerFlags.PAD64_IN)))
            self.assertTrue(bool(comp_tb.lowered.layer_descs[0].flags  & int(LayerFlags.TILE_BLOCKED_OUT)))
            self.assertTrue(bool(comp_tb.lowered.layer_descs[1].flags  & int(LayerFlags.TILE_BLOCKED_IN)))

            q_in = quantize_for_graph(comp_tb.graph_ir, x_fp)
            ir_q, _ = run_ir_reference(comp_tb, x_fp)

            for vname, comp in (("base", comp_base), ("pad64", comp_p64), ("tile_blocked", comp_tb)):
                emu_q            = run_golden_emulator(comp.pkg_bytes, q_in, cfg)
                c_on_q, _        = self.c_sw.run_package(comp.pkg_bytes, q_in, cfg, cmd_ring=True)
                c_off_q, _       = self.c_sw.run_package(comp.pkg_bytes, q_in, cfg, cmd_ring=False)
                c_kchunk_q, _    = self.c_sw.run_package(comp.pkg_bytes, q_in, cfg, max_k_chunk=256, cmd_ring=True)
                emu_kchunk_q     = run_golden_emulator(comp.pkg_bytes, q_in, cfg, max_k_chunk=256)
                _check_0ulp(ir_q, emu_q,             f"{vname}_m{m_rows}",       "ir",     "emulator")
                _check_0ulp(ir_q, c_on_q,            f"{vname}_m{m_rows}",       "ir",     "c_sw_ring")
                _check_0ulp(ir_q, c_off_q,           f"{vname}_m{m_rows}",       "ir",     "c_sw_csr")
                _check_0ulp(emu_kchunk_q, c_kchunk_q, f"{vname}_m{m_rows}_kc256", "emu_kc", "c_kc")

            # Run Vivado `xsim` on baseline vs `PAD64` vs `TILE_BLOCKED` (+ `max_k_chunk=256` on odd M=29!).
            xs_base_q, meta_base = self.xsim.run_package(comp_base.pkg_bytes, q_in, cfg, cmd_ring=True)
            xs_p64_q,  meta_p64  = self.xsim.run_package(comp_p64.pkg_bytes,  q_in, cfg, cmd_ring=True)
            xs_tb_q,   meta_tb   = self.xsim.run_package(comp_tb.pkg_bytes,   q_in, cfg, cmd_ring=True)
            _check_0ulp(ir_q, xs_base_q, f"xsim_base_m{m_rows}", "ir", "xsim")
            _check_0ulp(ir_q, xs_p64_q,  f"xsim_p64_m{m_rows}",  "ir", "xsim")
            _check_0ulp(ir_q, xs_tb_q,   f"xsim_tb_m{m_rows}",   "ir", "xsim")

            # Verify dramatic DRAM read-burst consolidation (`eff_m x 16B` strided -> `1 x (eff_m*16B)` contiguous)!
            n_tiles_l2 = align_up(n_out, 16) // 16
            k_tiles_l2 = 1024 // 16
            exp_saved  = (m_rows - align_up(m_rows, 16) // 16) * n_tiles_l2 * k_tiles_l2
            self.assertGreaterEqual(
                meta_base["dram_rd_bursts"] - meta_tb["dram_rd_bursts"],
                exp_saved - 8,
                f"Expected ~{exp_saved} eliminated DRAM bursts with TILE_BLOCKED "
                f"(got tb={meta_tb['dram_rd_bursts']} vs base={meta_base['dram_rd_bursts']}, p64={meta_p64['dram_rd_bursts']})",
            )
            self.assertLess(
                meta_tb["dram_rd_bursts"] * 2,
                meta_base["dram_rd_bursts"],
            )

            if m_rows == 29:
                xs_tb_kc_q, _ = self.xsim.run_package(comp_tb.pkg_bytes, q_in, cfg, max_k_chunk=256, cmd_ring=True)
                emu_kc_q      = run_golden_emulator(comp_tb.pkg_bytes, q_in, cfg, max_k_chunk=256)
                _check_0ulp(emu_kc_q, xs_tb_kc_q, "xsim_tb_m29_kc256", "emu_kc", "xsim_kc")

        # Also verify non-GEMM consumer (`GEMM -> LayerNorm -> GEMM` at `D=1024`) uses `PAD64` (`1088B`) at 0-ULP!
        ln_model = _build_gemm_layernorm_gemm_k1024_model(m_rows=18, d_model=1024, n_out=32)
        comp_ln  = _compile_model_variant(ln_model, self.work_dir, "ln_k1024_p64", cfg)
        self.assertTrue(bool(comp_ln.lowered.layer_descs[0].flags & int(LayerFlags.PAD64_OUT)))
        self.assertTrue(bool(comp_ln.lowered.layer_descs[1].flags & int(LayerFlags.PAD64_IN)))
        self.assertTrue(bool(comp_ln.lowered.layer_descs[1].flags & int(LayerFlags.PAD64_OUT)))
        self.assertTrue(bool(comp_ln.lowered.layer_descs[2].flags & int(LayerFlags.PAD64_IN)))

        x_ln     = rng.uniform(-1.0, 1.0, size=(18, 64)).astype(np.float32)
        q_ln     = quantize_for_graph(comp_ln.graph_ir, x_ln)
        ir_ln, _ = run_ir_reference(comp_ln, x_ln)
        emu_ln   = run_golden_emulator(comp_ln.pkg_bytes, q_ln, cfg)
        c_ln, _  = self.c_sw.run_package(comp_ln.pkg_bytes, q_ln, cfg)
        xs_ln, _ = self.xsim.run_package(comp_ln.pkg_bytes, q_ln, cfg)
        _check_0ulp(ir_ln, emu_ln, "ln_k1024", "ir", "emulator")
        _check_0ulp(ir_ln, c_ln,   "ln_k1024", "ir", "c_sw")
        _check_0ulp(ir_ln, xs_ln,  "ln_k1024", "ir", "xsim")

    def test_03_onchip_scratchpad_three_modes_residual_and_oob_guard_0ulp(self) -> None:
        """Verify `onchip_arena_kb = 0 / 64 / 4` (pure DDR, full on-chip + in-place residual, partial spill & OOB)."""
        rng   = np.random.default_rng(9090)
        model = _build_residual_mlp_model(m_rows=32, hidden_c=128, with_w4_head=False)
        x_fp  = rng.uniform(-1.0, 1.0, size=(32, 32)).astype(np.float32)

        cfg_0k  = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=0)
        cfg_64k = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=64 * 1024)
        cfg_4k  = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=4 * 1024)

        comp_0k  = _compile_model_variant(model, self.work_dir, "res_oc0k",  cfg_0k)
        comp_64k = _compile_model_variant(model, self.work_dir, "res_oc64k", cfg_64k)
        comp_4k  = _compile_model_variant(model, self.work_dir, "res_oc4k",  cfg_4k)

        # 1) Mode 1 (`0 KiB`): zero on-chip tensors; loading `64 KiB` package on `0 KiB` HW -> `HW_CAPS_MISMATCH`.
        self.assertEqual(comp_0k.header.required_onchip_kb, 0)
        for d in comp_0k.lowered.layer_descs:
            self.assertFalse(d.out_onchip)
        self.assertEqual(self.c_sw.check_init(comp_64k.pkg_bytes, cfg_0k), LITENPU_ERR_HW_CAPS_MISMATCH)

        # 2) Mode 2 (`64 KiB` full fit): all 4 intermediate tensors live in On-Chip Scratchpad (`AddrSpaceID.ONCHIP`),
        #    AND `ELEMWISE_ADD` reuses its dying main-branch input offset in-place!
        self.assertGreater(comp_64k.header.required_onchip_kb, 0)
        self.assertLess(comp_64k.header.arena_bytes, comp_0k.header.arena_bytes)
        descs_64 = comp_64k.lowered.layer_descs
        add_descs = [d for d in descs_64 if d.op_type == int(OpType.ELEMWISE_ADD)]
        self.assertEqual(len(add_descs), 1)
        self.assertTrue(add_descs[0].in_onchip)
        self.assertTrue(add_descs[0].in2_onchip)
        self.assertTrue(add_descs[0].out_onchip)
        self.assertEqual(add_descs[0].out_arena_off, add_descs[0].in_arena_off)

        # 3) Mode 3 (`4 KiB` partial fit + DDR spill): each `[32, 128]` tensor is `4,096B` (`4 KiB`),
        #    so at least 1 hot tensor fits in `4 KiB` on-chip while overlapping live branches spill to DDR!
        self.assertEqual(comp_4k.header.required_onchip_kb, 4)
        inter_descs_4k = comp_4k.lowered.layer_descs[:-1]
        self.assertTrue(any(d.out_onchip for d in inter_descs_4k))
        self.assertTrue(any(not d.out_onchip for d in inter_descs_4k))

        q_in     = quantize_for_graph(comp_64k.graph_ir, x_fp)
        ir_q, _  = run_ir_reference(comp_64k, x_fp)
        xs_0_q,  meta_0  = self.xsim.run_package(comp_0k.pkg_bytes,  q_in, cfg_0k)
        xs_64_q, meta_64 = self.xsim.run_package(comp_64k.pkg_bytes, q_in, cfg_64k)
        # Note: `comp_4k` (`required_onchip_kb == 4 <= 64`) runs on BOTH `cfg_4k` (`c_sw`/`emu`) AND `cfg_64k` (`xsim`)!
        xs_4_q,  meta_4  = self.xsim.run_package(comp_4k.pkg_bytes,  q_in, cfg_64k)

        for tag, comp, cfg_cur, xs_q in (
            ("oc_0k",  comp_0k,  cfg_0k,  xs_0_q),
            ("oc_64k", comp_64k, cfg_64k, xs_64_q),
            ("oc_4k",  comp_4k,  cfg_4k,  xs_4_q),
        ):
            emu_q      = run_golden_emulator(comp.pkg_bytes, q_in, cfg_cur)
            c_q, _     = self.c_sw.run_package(comp.pkg_bytes, q_in, cfg_cur, cmd_ring=True)
            c_csr_q, _ = self.c_sw.run_package(comp.pkg_bytes, q_in, cfg_cur, cmd_ring=False)
            _check_0ulp(ir_q, emu_q,   tag, "ir", "emulator")
            _check_0ulp(ir_q, c_q,     tag, "ir", "c_sw_ring")
            _check_0ulp(ir_q, c_csr_q, tag, "ir", "c_sw_csr")
            _check_0ulp(ir_q, xs_q,    tag, "ir", "xsim")

        # Full on-chip scratchpad (`64 KiB`) eliminates all intermediate DDR writes (`dram_wr_beats` drops >3x)!
        self.assertLess(meta_64["dram_wr_beats"], meta_0["dram_wr_beats"] // 3)
        self.assertLess(meta_4["dram_wr_beats"],  meta_0["dram_wr_beats"])

        # 4) Mixed HW + CPU-fallback graph safety (`W4A8` head under `CNN + 64 KiB` scratchpad):
        #    Tensors feeding the CPU-fallback `W4A8` head MUST remain in DDR while pure-HW stem/residual live on-chip!
        mix_model = _build_residual_mlp_model(m_rows=32, hidden_c=64, with_w4_head=True)
        cfg_cnn   = HardwareConfig(features=HWFeature.CNN, onchip_arena_bytes=64 * 1024)
        comp_mix  = _compile_model_variant(mix_model, self.work_dir, "res_mix_cpu", cfg_cnn)
        head_desc = comp_mix.lowered.layer_descs[-1]
        self.assertEqual(head_desc.flags & int(LayerFlags.HW_ACCELERATED), 0)
        self.assertFalse(head_desc.in_onchip)
        self.assertTrue(any(d.out_onchip for d in comp_mix.lowered.layer_descs[:-1]))

        q_mix     = quantize_for_graph(comp_mix.graph_ir, x_fp)
        ir_mix, _ = run_ir_reference(comp_mix, x_fp)
        emu_mix   = run_golden_emulator(comp_mix.pkg_bytes, q_mix, cfg_cnn)
        c_mix, _  = self.c_sw.run_package(comp_mix.pkg_bytes, q_mix, cfg_cnn)
        _check_0ulp(ir_mix, emu_mix, "mix_cpu_fb", "ir", "emulator")
        _check_0ulp(ir_mix, c_mix,   "mix_cpu_fb", "ir", "c_sw")

        # 5) Micro RTL OOB guard check (`< 30` cycles): accessing `0x1000` on `4 KiB` scratchpad asserts `dma_err`!
        sc_dut = OnChipArenaScratchpad(data_width=128, size_bytes=4096)

        def oob_tb():
            yield sc_dut.rd_cmd.base.eq(0x1000)
            yield sc_dut.rd_cmd.onchip.eq(1)
            yield sc_dut.rd_cmd.row_bytes.eq(16)
            yield sc_dut.rd_cmd.num_rows.eq(1)
            yield sc_dut.rd_cmd.row_stride.eq(16)
            yield sc_dut.rd_cmd.valid.eq(1)
            yield
            yield sc_dut.rd_cmd.valid.eq(0)
            yield
            self.assertEqual((yield sc_dut.dma_err), 1)

        run_simulation(sc_dut, oob_tb())

    def test_04_dual_clock_cd_npu_cdc_multiclock_simulation_0ulp(self) -> None:
        """Verify asynchronous `cd_sys (10 ns) <-> cd_npu (7 ns)` `LiteNPUCore` + `LiteDRAMNativePortCDC` at 0-ULP."""
        cfg = HardwareConfig(features=HWFeature.CORE_BASE, onchip_arena_bytes=4096)
        rng = np.random.default_rng(133150)

        class _DualClockHarness(Module):
            def __init__(self):
                self.npu_rd = LiteDRAMNativePort("read",  address_width=14, data_width=128, clock_domain="npu")
                self.npu_wr = LiteDRAMNativePort("write", address_width=14, data_width=128, clock_domain="npu")
                self.sys_rd = LiteDRAMNativePort("read",  address_width=14, data_width=128, clock_domain="sys")
                self.sys_wr = LiteDRAMNativePort("write", address_width=14, data_width=128, clock_domain="sys")
                self.submodules.rd_cdc = LiteDRAMNativePortCDC(self.npu_rd, self.sys_rd)
                self.submodules.wr_cdc = LiteDRAMNativePortCDC(self.npu_wr, self.sys_wr)
                self.submodules.core   = LiteNPUCore(
                    cfg          = cfg,
                    rd_port      = self.npu_rd,
                    wr_port      = self.npu_wr,
                    sys_wr_port  = self.sys_wr,
                    fifo_depth   = 32,
                    clock_domain = "npu",
                )

        dut = _DualClockHarness()
        mem = bytearray(64 * 1024)

        # Stage a 4-tile 2-layer GEMM chain inside `CommandRing`:
        #   - Tiles 0 & 1 (`nt=0,1`): Layer 1 `[16, 16] @ [32, 16]^T -> [16, 32]` written to On-Chip Scratchpad
        #     IN TILE-BLOCKED LAYOUT (`AddrSpaceID.ONCHIP`: `nt=0` -> `0x0000`, `nt=1` -> `0x0100`, `out_row_stride=16`)!
        #   - Tiles 2 & 3 (`nt=0,1`): Layer 2 `[16, 32] @ [32, 32]^T -> [16, 32]` reading On-Chip Scratchpad
        #     with `TILE_BLOCKED_IN` (`AddrSpaceID.ONCHIP`, `in_base=0x0000`, `in_row_stride=16`, `k_len=32`) -> DDR `out_off`!
        x_in = rng.integers(-60, 60, size=(16, 16), dtype=np.int8)
        w1   = rng.integers(-30, 30, size=(32, 16), dtype=np.int8)
        w2   = rng.integers(-25, 25, size=(32, 32), dtype=np.int8)

        w1_pack, _, _ = pack_weights_nhwc_to_tiles(w1, tile_n=16, tile_k=16, simd_k=8)
        w2_pack, _, _ = pack_weights_nhwc_to_tiles(w2, tile_n=16, tile_k=16, simd_k=8)
        m_i32, r_u8   = quantize_multiplier(0.015)
        epi1 = b"".join(ChannelEpilogue(int(c * 13 - 40), int(m_i32), int(r_u8)).pack() for c in range(32))
        epi2 = b"".join(ChannelEpilogue(int(50 - c * 9),  int(m_i32), int(r_u8)).pack() for c in range(32))

        in_off   = 0x0400
        w1_off   = 0x0800
        epi1_off = 0x1000
        w2_off   = 0x1400
        epi2_off = 0x2000
        out_off  = 0x2800
        ring_off = 0x3000

        mem[in_off   : in_off   + x_in.nbytes]    = x_in.tobytes()
        mem[w1_off   : w1_off   + w1_pack.nbytes] = w1_pack.tobytes()
        mem[epi1_off : epi1_off + len(epi1)]      = epi1
        mem[w2_off   : w2_off   + w2_pack.nbytes] = w2_pack.tobytes()
        mem[epi2_off : epi2_off + len(epi2)]      = epi2

        # Compute exact 0-ULP reference via `emulate_single_tile`.
        h_mid = np.zeros((16, 32), dtype=np.int8)
        for nt in range(2):
            _, t_out = emulate_single_tile(
                x_in, w1_pack[nt], epi1[nt * 192 : (nt + 1) * 192],
                tile_m=16, tile_n=16, simd_k=8, per_channel=True, out_zp=0, clamp_min=-128, clamp_max=127,
            )
            h_mid[:, nt * 16 : (nt + 1) * 16] = t_out

        y_ref = np.zeros((16, 32), dtype=np.int8)
        for nt in range(2):
            _, t_out = emulate_single_tile(
                h_mid, w2_pack[nt], epi2[nt * 192 : (nt + 1) * 192],
                tile_m=16, tile_n=16, simd_k=8, per_channel=True, out_zp=2, clamp_min=-128, clamp_max=127,
            )
            y_ref[:, nt * 16 : (nt + 1) * 16] = t_out

        fl_gemm = pack_flags_word(accum_init=1, accum_out=1, per_channel=1, op_mode=HWOpMode.GEMM)
        descs = [
            HWTileDesc(
                flags=fl_gemm, in_base=in_off, weight_base=w1_off + nt * 256,
                epi_base=epi1_off + nt * 192, out_base=nt * 256,
                in_row_stride=16, out_row_stride=16, k_len=16,
                quant_cfg=pack_quant_word(0, -128, 127),
                addr_space_cfg=pack_addr_space_cfg(out_space=AddrSpaceID.ONCHIP),
            )
            for nt in range(2)
        ] + [
            HWTileDesc(
                flags=fl_gemm, in_base=0, weight_base=w2_off + nt * 512,
                epi_base=epi2_off + nt * 192, out_base=out_off + nt * 16,
                in_row_stride=16, out_row_stride=32, k_len=32,
                quant_cfg=pack_quant_word(2, -128, 127, tile_blocked_in=True),
                addr_space_cfg=pack_addr_space_cfg(in_space=AddrSpaceID.ONCHIP),
            )
            for nt in range(2)
        ]
        ring_blob = b"".join(d.pack() for d in descs)
        mem[ring_off : ring_off + len(ring_blob)] = ring_blob

        dram_gen = make_native_dram_sim_model(dut.sys_rd, dut.sys_wr, mem, rd_latency=2, stall_prob=0.05, seed=77)

        def sys_tb():
            core = dut.core
            self.assertEqual((yield core.cmdq.status.fields.onchip_kb), 4)

            # 1) 4-tile CommandRing v2 stream across `cd_sys (10) <-> cd_npu (7)`.
            yield core.cmdq.ring_base_lo.storage.eq(ring_off)
            yield core.cmdq.ring_order.storage.eq(10)
            yield
            yield core.cmdq.wptr.storage.eq(4)
            yield
            # Immediate launch guarantee in `cd_sys`: `busy == 1` and `idle == 0` on the very first `cd_sys` cycle!
            self.assertEqual((yield core.cmdq.status.fields.busy), 1)
            self.assertEqual((yield core.cmdq.status.fields.idle), 0)

            ticks = 0
            while not ((yield core.cmdq.status.fields.idle) and not (yield core.cmdq.status.fields.busy)):
                yield
                ticks += 1
                if ticks > 1500:
                    raise TimeoutError("Dual-clock cd_npu CommandRing timed out!")

            self.assertEqual((yield core.cmdq.status.fields.err), 0)
            self.assertEqual((yield core.cmdq.rptr.status), 4)
            self.assertGreater((yield core.engine.perf_cycles.status), 80)

            # 2) Direct single-tile CSR error handshake (`k_len = 3` -> `cfg_err == 1`) across `cd_sys <-> cd_npu`.
            yield core.engine.k_len.storage.eq(3)
            yield
            yield core.engine.ctrl.fields.start.eq(1)
            yield
            yield core.engine.ctrl.fields.start.eq(0)
            yield
            self.assertEqual((yield core.engine.status.fields.busy), 1)
            self.assertEqual((yield core.engine.status.fields.done), 0)

            ticks = 0
            while not ((yield core.engine.status.fields.done) and not (yield core.engine.status.fields.busy)):
                yield
                ticks += 1
                if ticks > 200:
                    raise TimeoutError("Dual-clock cd_npu direct CSR error check timed out!")
            self.assertEqual((yield core.engine.status.fields.cfg_err), 1)

        run_simulation(dut, {"sys": [sys_tb(), dram_gen]}, clocks={"sys": 10, "npu": 7})

        y_got = np.frombuffer(mem, dtype=np.int8, count=16 * 32, offset=out_off).reshape(16, 32)
        _check_0ulp(y_ref, y_got, "cd_npu_cdc_4tile", "emulator", "migen_cdc")

    def test_05_stage_b_reproducers_bmm_csw_and_multibatch_vit_xsim(self) -> None:
        """Verify multi-row zero-DSP OOB guard, L3 `BMM_DYN` `c_sw` `64 KiB`, and multi-batch `medium_vit_cls_s50` `xsim`."""
        # 1) Multi-row OOB write guard on `4 KiB` scratchpad (`row 0` at `0x0800` valid, `row 1` at `0x1000` OOB!):
        sc_dut = OnChipArenaScratchpad(data_width=128, size_bytes=4096)

        def multirow_oob_tb():
            yield sc_dut.wr_cmd.base.eq(0x0800)
            yield sc_dut.wr_cmd.onchip.eq(1)
            yield sc_dut.wr_cmd.row_bytes.eq(16)
            yield sc_dut.wr_cmd.num_rows.eq(2)
            yield sc_dut.wr_cmd.row_stride.eq(0x0800)
            yield sc_dut.wr_cmd.valid.eq(1)
            yield
            yield sc_dut.wr_cmd.valid.eq(0)
            # Push Row 0 beat (valid: `0x0800 < 0x1000`), then offer Row 1 beat (`0x1000` OOB -> rejected with `dma_err`!).
            yield sc_dut.wr_data.data.eq(0x11223344)
            yield sc_dut.wr_data.valid.eq(1)
            for _ in range(8):
                yield
                if (yield sc_dut.dma_err):
                    break
            self.assertEqual((yield sc_dut.dma_err), 1)

        run_simulation(sc_dut, multirow_oob_tb())

        # 2) Stage B Reproducer A: `HostCSWRuntime` `cmd_ring=True` on `l3_tinyllm_w4a8_grp` & `l3_vit_patch_int8`
        #    with `onchip_arena_bytes = 64 * 1024` (where `BMM_DYN` inputs/outputs live on-chip while `epi_base` is 64-bit!).
        cfg_64k = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=64 * 1024)
        for mid in ("l3_tinyllm_w4a8_grp", "l3_vit_patch_int8"):
            art      = build_or_load_real_model(mid, cache_dir=self.work_dir / "bench_cache")
            comp_res = compile_real_model_for_hw(art, cfg_64k)
            compiled = comp_res["compiled"]
            q_in0    = art.quantize_inputs(compiled.lowered.input_scale, compiled.lowered.input_zp, num_samples=1)[0]
            emu_q    = run_golden_emulator(compiled.pkg_bytes, q_in0, cfg_64k)
            c_q, _   = self.c_sw.run_package(compiled.pkg_bytes, q_in0, cfg_64k, cmd_ring=True)
            _check_0ulp(emu_q, c_q, mid, "emulator", "c_sw_ring")

        # 3) Stage B Reproducer B: `VivadoXSimRunner` `cmd_ring=True` on `medium_vit_cls_s50` with
        #    `onchip_arena_bytes = 4096` (multi-batch execution persisting `onchip_scratchpad_mem` across `xsim` invocations!).
        #    MF-02 removed the entry CPU PAD, so a full `HWFeature.VIT` (with SPATIAL2D) config compiles this
        #    model as one pure-HW command batch (`flush_batches=1`). Use `SEQ_TF` (POINTWISE|TRANSFORMER)
        #    so the patch conv/reshape entries remain hybrid CPU-prepass steps separated by 2 HW segments,
        #    preserving >=2 xsim batch flushes and on-chip scratchpad persistence coverage.
        cfg_vit_4k = HardwareConfig(features=HWFeature.SEQ_TF, onchip_arena_bytes=4096)
        vit_model  = build_parametric_vit_onnx(
            in_c=3, img_h=14, img_w=14, patch=2, d_model=32, num_heads=2, mlp_dim=64, num_classes=10, seed=205
        )
        comp_vit   = _compile_model_variant(vit_model, self.work_dir, "medium_vit_cls_s50_oc4k", cfg_vit_4k)
        rng        = np.random.default_rng(205)
        x_vit      = rng.uniform(-1.0, 1.0, size=(1, 3, 14, 14)).astype(np.float32)
        q_vit      = quantize_for_graph(comp_vit.graph_ir, x_vit)
        ir_vit, _  = run_ir_reference(comp_vit, x_vit)
        emu_vit    = run_golden_emulator(comp_vit.pkg_bytes, q_vit, cfg_vit_4k)
        c_vit, _   = self.c_sw.run_package(comp_vit.pkg_bytes, q_vit, cfg_vit_4k, cmd_ring=True)
        xs_vit, xm = self.xsim.run_package(comp_vit.pkg_bytes, q_vit, cfg_vit_4k, cmd_ring=True)
        self.assertGreaterEqual(xm["flush_batches"], 2)
        _check_0ulp(ir_vit, emu_vit, "medium_vit_cls_s50_oc4k", "ir", "emulator")
        _check_0ulp(ir_vit, c_vit,   "medium_vit_cls_s50_oc4k", "ir", "c_sw")
        _check_0ulp(ir_vit, xs_vit,  "medium_vit_cls_s50_oc4k", "ir", "xsim")

        # 4) Stage B Defect 3: `export_golden_tile_vectors` with `_DualArena` (`onchip_arena_bytes > 0`):
        hw_idx = next(i for i, d in enumerate(comp_vit.lowered.layer_descs) if LayerFlags.HW_ACCELERATED in LayerFlags(d.flags))
        vec    = export_golden_tile_vectors(comp_vit.pkg_bytes, q_vit, layer_idx=hw_idx, m_tile=0, n_tile=0)
        self.assertIsInstance(vec["arena_before_layer"], bytes)
        self.assertIsInstance(vec["arena_after_layer"], bytes)

    def test_06_lxsl_read_mem_live_mmio_toctou_and_atomic_32b_snapshot(self) -> None:
        """Regression test for `STAGEB-P3-1-XADC-TOCTOU-CRC`: atomic 32-bit snapshot before UART TX & CRC32."""
        so_path = self.work_dir / "liblitenpu_sched_toctou.so"
        subprocess.run(
            [
                _find_cc(), "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                "-shared", "-fPIC", f"-I{get_include_dir()}", *get_host_sources(),
                "-o", str(so_path),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(so_path))

        GETC_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32)
        PUTC_FN = ctypes.CFUNCTYPE(None, ctypes.c_uint8)
        lib.litenpu_sched_sizeof.argtypes = []
        lib.litenpu_sched_sizeof.restype  = ctypes.c_size_t
        lib.litenpu_sched_init_table.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.litenpu_sched_init_table.restype  = ctypes.c_int
        lib.litenpu_sched_set_addr_base.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.litenpu_sched_set_addr_base.restype  = None
        lib.litenpu_sched_service_serial_once.argtypes = [ctypes.c_void_p, GETC_FN, GETC_FN, PUTC_FN]
        lib.litenpu_sched_service_serial_once.restype  = ctypes.c_int

        sched_raw = (ctypes.c_uint8 * (lib.litenpu_sched_sizeof() + 64))()
        sched_ptr = align_up(ctypes.addressof(sched_raw), 64)

        sim_mem = (ctypes.c_uint8 * (8192 + 64))()
        mem_base = align_up(ctypes.addressof(sim_mem), 64)
        self.assertEqual(
            lib.litenpu_sched_init_table(sched_ptr, mem_base, 2048, 4, 0x1000, 0x800),
            LITENPU_OK,
        )
        lib.litenpu_sched_set_addr_base(sched_ptr, mem_base)

        mmio_off = 0x0C00
        mmio_u32 = (ctypes.c_uint32 * 4).from_address(mem_base + mmio_off)
        rx_q = bytearray()
        tx_q = bytearray()

        @GETC_FN
        def q_getc(ch_p, _to):
            if not rx_q:
                return -15
            ch_p[0] = rx_q[0]
            del rx_q[0]
            return 0

        @PUTC_FN
        def mutating_putc(b):
            tx_q.append(int(b))
            # Mutate all 4 live XADC words across `0x0FF <-> 0x100` carry boundaries on EVERY UART byte!
            for idx in range(4):
                mmio_u32[idx] = (int(mmio_u32[idx]) + 0x01010003 + idx) & 0xFFFFFFFF

        def encode_frame(cmd_code: SerialCmd, payload: bytes) -> bytes:
            hdr = struct.pack("<IBHII", LITENPU_SERIAL_SYNC, int(cmd_code), 1, len(payload), len(payload))
            crc = struct.pack("<I", compute_crc32(payload))
            return hdr + payload + crc

        # 1) 32 back-to-back 16B aligned MMIO reads (exact `read_xadc_telemetry()` geometry) under live mutation.
        for trial in range(32):
            init_words = (
                0x000009FF + trial,
                0x00000500 ^ trial,
                0x000008FF + (trial * 3),
                0x000004FF + trial,
            )
            for idx, w in enumerate(init_words):
                mmio_u32[idx] = w
            expected_snap = struct.pack("<IIII", *init_words)

            tx_q.clear()
            rx_q.extend(encode_frame(SerialCmd.READ_MEM, struct.pack("<II", mmio_off, 16)))
            rc = lib.litenpu_sched_service_serial_once(sched_ptr, q_getc, q_getc, mutating_putc)
            self.assertEqual(rc, LITENPU_OK)
            self.assertEqual(tx_q[0], LITENPU_SERIAL_ACK)
            sync, rcmd, _seq, clen, _tlen = struct.unpack("<IBHII", bytes(tx_q[1:16]))
            self.assertEqual(sync, LITENPU_SERIAL_SYNC)
            self.assertEqual(rcmd, int(SerialCmd.REPLY))
            self.assertEqual(clen, 16)
            body = bytes(tx_q[16 : 16 + clen])
            (rcrc,) = struct.unpack("<I", bytes(tx_q[16 + clen : 20 + clen]))
            self.assertEqual(rcrc, compute_crc32(body), f"TOCTOU CRC32 mismatch on trial {trial}!")
            self.assertEqual(body, expected_snap, f"Torn or post-ACK mutated snapshot on trial {trial}!")

        # 2) Unaligned / odd-length (`mmio_off + 1`, `11` bytes) fallback under live `tx_putc` mutation.
        for idx, w in enumerate((0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF00)):
            mmio_u32[idx] = w
        expected_unaligned = struct.pack("<IIII", 0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF00)[1:12]
        tx_q.clear()
        rx_q.extend(encode_frame(SerialCmd.READ_MEM, struct.pack("<II", mmio_off + 1, 11)))
        self.assertEqual(lib.litenpu_sched_service_serial_once(sched_ptr, q_getc, q_getc, mutating_putc), LITENPU_OK)
        body_u = bytes(tx_q[16:27])
        (rcrc_u,) = struct.unpack("<I", bytes(tx_q[27:31]))
        self.assertEqual(rcrc_u, compute_crc32(body_u))
        self.assertEqual(body_u, expected_unaligned)

    def test_07_add_litenpu_deep_cd_npu_native_port_cdc_no_starvation_0ulp(self) -> None:
        """Verify `add_litenpu(clock_domain='npu', fifo_depth=64)` deepens `LiteDRAMNativePortCDC` & eliminates stalls."""
        class _MockCrossbar:
            def __init__(self):
                self.ports = []

            def get_port(self, mode="both", data_width=None, clock_domain="sys", reverse=False):
                p = LiteDRAMNativePort(
                    mode          = mode,
                    address_width = 24,
                    data_width    = 128 if data_width is None else data_width,
                    clock_domain  = clock_domain,
                    id            = len(self.ports),
                )
                self.ports.append(p)
                return p

        class _MockSDRAM:
            def __init__(self):
                self.crossbar = _MockCrossbar()

        class _MockNativeSoC(SoCMini):
            def __init__(self):
                SoCMini.__init__(self, GenericPlatform("sim", [], []), clk_freq=int(100e6))
                self.sdram = _MockSDRAM()
                self.core = add_litenpu(
                    self,
                    mode            = "native",
                    fifo_depth      = 64,
                    features        = "CORE_BASE",
                    onchip_arena_kb = 4,
                    clock_domain    = "npu",
                    npu_clk_freq    = 133_333_333,
                )

        soc = _MockNativeSoC()
        self.assertEqual([p.clock_domain for p in soc.sdram.crossbar.ports], ["sys", "sys"])
        self.assertEqual(soc.core.dma.backend.rd_port.clock_domain, "npu")
        self.assertEqual(soc.core.dma.backend.wr_port.clock_domain, "npu")
        self.assertTrue(hasattr(soc, "litenpu_rd_cdc") and isinstance(soc.litenpu_rd_cdc, LiteDRAMNativePortCDC))
        self.assertTrue(hasattr(soc, "litenpu_wr_cdc") and isinstance(soc.litenpu_wr_cdc, LiteDRAMNativePortCDC))

        # Multi-clock (`sys=10 ns`, `npu=7 ns`) DDR2 round-trip + bank-stall (`rd_latency=26`, `stall_prob=0.25`)
        # A/B comparison on a 64-beat `DMA_2D_OP` (`COPY_2D`) + 2-tile `GEMM` `CommandRing` batch:
        # Deep `(64, 64, 128)` CDC FIFOs eliminate read-credit & cmd-queue starvation vs `(8, 16, 32)` at 0-ULP!
        cfg = HardwareConfig(features=HWFeature.CNN)
        rng = np.random.default_rng(20261208)
        x_raw = rng.integers(-50, 50, size=(16, 64), dtype=np.int8)
        w_m   = rng.integers(-30, 30, size=(32, 64), dtype=np.int8)
        w_pk, _, _ = pack_weights_nhwc_to_tiles(w_m, tile_n=16, tile_k=16, simd_k=8)
        m_i32, r_u8 = quantize_multiplier(0.012)
        epi = b"".join(ChannelEpilogue(int(c * 7 - 20), int(m_i32), int(r_u8)).pack() for c in range(32))

        y_ref = np.zeros((16, 32), dtype=np.int8)
        for nt in range(2):
            _, t_out = emulate_single_tile(
                x_raw, w_pk[nt], epi[nt * 192 : (nt + 1) * 192],
                tile_m=16, tile_n=16, simd_k=8, per_channel=True, out_zp=0, clamp_min=-128, clamp_max=127,
            )
            y_ref[:, nt * 16 : (nt + 1) * 16] = t_out

        fl_copy = pack_flags_word(accum_init=0, accum_out=0, per_channel=0, op_mode=HWOpMode.DMA_2D_OP)
        fl_gemm = pack_flags_word(accum_init=1, accum_out=1, per_channel=1, op_mode=HWOpMode.GEMM)
        src_off, in_off, w_off, epi_off, out_off, ring_off = 0x0400, 0x0800, 0x1000, 0x3000, 0x3800, 0x4000
        descs = [
            HWTileDesc(
                flags=fl_copy, in_base=src_off, out_base=in_off,
                in_row_stride=64, out_row_stride=64, k_len=64,
                spatial_cfg=16, window_cfg=0,
            ),
        ] + [
            HWTileDesc(
                flags=fl_gemm, in_base=in_off, weight_base=w_off + nt * 1024,
                epi_base=epi_off + nt * 192, out_base=out_off + nt * 16,
                in_row_stride=64, out_row_stride=32, k_len=64,
                quant_cfg=pack_quant_word(0, -128, 127),
            )
            for nt in range(2)
        ]
        ring_blob = b"".join(d.pack() for d in descs)

        def _run_ab(cmd_d: int, wdata_d: int, rdata_d: int) -> tuple[int, int]:
            class _ABHarness(Module):
                def __init__(self):
                    self.npu_rd = LiteDRAMNativePort("read",  address_width=14, data_width=128, clock_domain="npu")
                    self.npu_wr = LiteDRAMNativePort("write", address_width=14, data_width=128, clock_domain="sys_unused" if False else "npu")
                    self.sys_rd = LiteDRAMNativePort("read",  address_width=14, data_width=128, clock_domain="sys")
                    self.sys_wr = LiteDRAMNativePort("write", address_width=14, data_width=128, clock_domain="sys")
                    self.submodules.rd_cdc = LiteDRAMNativePortCDC(
                        self.npu_rd, self.sys_rd, cmd_depth=cmd_d, wdata_depth=wdata_d, rdata_depth=rdata_d,
                    )
                    self.submodules.wr_cdc = LiteDRAMNativePortCDC(
                        self.npu_wr, self.sys_wr, cmd_depth=cmd_d, wdata_depth=wdata_d, rdata_depth=rdata_d,
                    )
                    self.submodules.core = LiteNPUCore(
                        cfg=cfg, rd_port=self.npu_rd, wr_port=self.npu_wr,
                        sys_wr_port=self.sys_wr, fifo_depth=64, clock_domain="npu",
                    )

            h_dut = _ABHarness()
            mem = bytearray(32 * 1024)
            mem[src_off  : src_off  + x_raw.nbytes] = x_raw.tobytes()
            mem[w_off    : w_off    + w_pk.nbytes]  = w_pk.tobytes()
            mem[epi_off  : epi_off  + len(epi)]     = epi
            mem[ring_off : ring_off + len(ring_blob)] = ring_blob
            dram_gen = make_native_dram_sim_model(
                h_dut.sys_rd, h_dut.sys_wr, mem, rd_latency=38, stall_prob=0.0, seed=42,
            )
            res = {}

            def tb():
                yield h_dut.core.cmdq.ring_base_lo.storage.eq(ring_off)
                yield h_dut.core.cmdq.ring_order.storage.eq(10)
                yield
                yield h_dut.core.cmdq.wptr.storage.eq(len(descs))
                yield
                for _ in range(4000):
                    if (yield h_dut.core.cmdq.status.fields.idle) and not (yield h_dut.core.cmdq.status.fields.busy):
                        break
                    yield
                self.assertEqual((yield h_dut.core.cmdq.status.fields.err), 0)
                res["cyc"]   = int((yield h_dut.core.engine.perf_cycles.status))
                res["stall"] = int((yield h_dut.core.engine.perf_stall_cycles.status))

            run_simulation(h_dut, {"sys": [tb(), dram_gen]}, clocks={"sys": 10, "npu": 7})
            y_got = np.frombuffer(mem, dtype=np.int8, count=16 * 32, offset=out_off).reshape(16, 32)
            _check_0ulp(y_ref, y_got, f"cdc_ab_{cmd_d}_{rdata_d}", "emulator", "migen_cdc")
            return res["cyc"], res["stall"]

        cyc_shallow, stall_shallow = _run_ab(8, 16, 32)
        cyc_deep,    stall_deep    = _run_ab(64, 64, 128)
        self.assertLess(stall_deep, stall_shallow)
        self.assertLess(cyc_deep, cyc_shallow)

    def test_08_transpose_2d_after_partial_m_tile_launch_go_0ulp(self) -> None:
        """Regression guard for `core/engine.py:677`: `TRANSPOSE_2D` after `m_valid < 16` latches `run_effm`."""
        cfg = HardwareConfig(features=HWFeature.SEQ_TF)
        dut = EngineDMAHarness(cfg, addr_width=14, fifo_depth=32)
        mem = bytearray(32 * 1024)

        src16 = (np.arange(256, dtype=np.uint8).reshape(16, 16) ^ 0x35)
        src5  = (np.arange(80,  dtype=np.uint8).reshape(5,  16) ^ 0xA7)
        mem[0x1000 : 0x1100] = src16.tobytes()
        mem[0x1200 : 0x1250] = src5.tobytes()

        m_i32, r_u8 = quantize_multiplier(0.01)
        mem[0x0800 : 0x08C0] = b"".join(ChannelEpilogue(0, int(m_i32), int(r_u8)).pack() for _ in range(16))

        # Chain `GEMM(m_valid=2)` -> `TRANSPOSE_2D(m_valid=0 -> 16)` -> `TRANSPOSE_2D(m_valid=5)` -> `TRANSPOSE_2D(m_valid=0 -> 16)`.
        descs = [
            HWTileDesc(
                flags=pack_flags_word(accum_init=1, accum_out=1, per_channel=1, op_mode=HWOpMode.GEMM, m_valid=2),
                in_base=0x0400, weight_base=0x0600, epi_base=0x0800, out_base=0x0C00,
                in_row_stride=16, out_row_stride=16, k_len=16, quant_cfg=pack_quant_word(0, -128, 127),
            ),
            HWTileDesc(
                flags=pack_flags_word(
                    accum_init=0, accum_out=0, per_channel=0, op_mode=HWOpMode.TRANSPOSE_2D,
                    in_dtype=DType.UINT8, w_dtype=DType.UINT8, out_dtype=DType.UINT8, m_valid=0,
                ),
                in_base=0x1000, out_base=0x2000, in_row_stride=16, out_row_stride=16, pad_zp_cfg=128, tile_coord=16,
            ),
            HWTileDesc(
                flags=pack_flags_word(
                    accum_init=0, accum_out=0, per_channel=0, op_mode=HWOpMode.TRANSPOSE_2D,
                    in_dtype=DType.UINT8, w_dtype=DType.UINT8, out_dtype=DType.UINT8, m_valid=5,
                ),
                in_base=0x1200, out_base=0x2200, in_row_stride=16, out_row_stride=16, pad_zp_cfg=128, tile_coord=16,
            ),
            HWTileDesc(
                flags=pack_flags_word(
                    accum_init=0, accum_out=0, per_channel=0, op_mode=HWOpMode.TRANSPOSE_2D,
                    in_dtype=DType.UINT8, w_dtype=DType.UINT8, out_dtype=DType.UINT8, m_valid=0,
                ),
                in_base=0x1000, out_base=0x2400, in_row_stride=16, out_row_stride=16, pad_zp_cfg=128, tile_coord=16,
            ),
        ]
        ring_blob = b"".join(d.pack() for d in descs)
        mem[0x3000 : 0x3000 + len(ring_blob)] = ring_blob

        def tb():
            yield dut.cmdq_base.eq(0x3000)
            yield dut.cmdq_ring_order.eq(10)
            yield dut.cmdq_wptr.eq(len(descs))
            yield
            yield
            for _ in range(1500):
                if (yield dut.sts_cmdq_done) and not (yield dut.sts_cmdq_busy):
                    break
                yield
            self.assertEqual((yield dut.sts_cmdq_err), 0)

        dram_gen = make_native_dram_sim_model(dut.rd_port, dut.wr_port, mem, rd_latency=1, stall_prob=0.0, seed=7)
        run_simulation(dut, [tb(), dram_gen])

        got_a = np.frombuffer(mem, dtype=np.uint8, count=256, offset=0x2000).reshape(16, 16)
        got_b = np.frombuffer(mem, dtype=np.uint8, count=256, offset=0x2200).reshape(16, 16)
        got_c = np.frombuffer(mem, dtype=np.uint8, count=256, offset=0x2400).reshape(16, 16)
        ref_b = np.full((16, 16), 128, dtype=np.uint8)
        ref_b[:, :5] = src5.T
        _check_0ulp(src16.T, got_a, "tr_after_gemm_m2", "numpy", "migen_rtl")
        _check_0ulp(ref_b,   got_b, "tr_partial_m5",    "numpy", "migen_rtl")
        _check_0ulp(src16.T, got_c, "tr_after_tr_m5",   "numpy", "migen_rtl")


if __name__ == "__main__":
    unittest.main()
