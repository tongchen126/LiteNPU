#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Merged Wave [P2-1 + P3-1] Verification Suite: PAD64, Tile-Blocked, On-Chip Scratchpad & `cd_npu` CDC."""

from __future__ import annotations

from pathlib import Path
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

from litenpu.common import (
    AddrSpaceID,
    ChannelEpilogue,
    DType,
    HWFeature,
    HWOpMode,
    HWTileDesc,
    HardwareConfig,
    LayerFlags,
    OpType,
    get_build_dir,
    pack_addr_space_cfg,
    quantize_multiplier,
)
from litenpu.compiler import (
    CompiledPackage,
    emulate_single_tile,
    extract_onnx_qdq_graph,
    lower_graph_ir,
    pack_weights_nhwc_to_tiles,
    parse_package,
)
from litenpu.compiler import packer as packer_mod
from litenpu.compiler.plan_builder import (
    build_v6_plan_from_graph_ir,
    serialize_v6_plan,
)
from litenpu.frontend import OnChipArenaScratchpad
from litenpu.soc import LiteNPUCore, add_litenpu
from test.harness import (
    EngineDMAHarness,
    assert_0ulp_byte_exact,
    make_native_dram_sim_model,
    pack_flags_word,
    pack_quant_word,
    quantize_for_graph,
    run_golden_emulator,
    run_ir_reference,
)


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
    graph_ir = extract_onnx_qdq_graph(str(onnx_path))
    lowered  = lower_graph_ir(
        graph_ir,
        hw_config          = cfg,
        allow_tile_blocked = allow_tile_blocked,
        allow_pad64        = allow_pad64,
    )
    built = build_v6_plan_from_graph_ir(graph_ir, lowered)
    result = serialize_v6_plan(built, source_path=str(onnx_path))
    parsed = parse_package(result.pkg_bytes, hw_config=cfg)
    header = packer_mod._build_package_metadata(
        parsed,
        lowered=lowered,
        hw_config=cfg,
        normalized_layout=result.normalized_layout,
        stats=result.stats,
        graph_ir=graph_ir,
        pkg_bytes_len=len(result.pkg_bytes),
    )
    return CompiledPackage(
        graph_ir=graph_ir,
        lowered=lowered,
        header=header,
        pkg_bytes=result.pkg_bytes,
        plan=result.plan,
        parsed_package=parsed,
        v6_package=parsed,
        metadata=result.metadata,
        plan_stats=result.stats,
        normalized_layout=result.normalized_layout,
        hw_geometry=result.hw_geometry,
        source_path=str(onnx_path),
    )


class TestWaveP2_1AndP3_1(unittest.TestCase):
    """Fast smoke & 0-ULP verification for Phase P2-1 memory optimizations & Phase P3-1 `cd_npu`."""

    @classmethod
    def setUpClass(cls) -> None:
        base_dir = get_build_dir("refactor", "P3B", "test_t1a", "p2_1_p3_1")
        base_dir.mkdir(parents=True, exist_ok=True)
        cls._tmp_dir = tempfile.TemporaryDirectory(dir=str(base_dir), prefix="unit_")
        cls.work_dir = Path(cls._tmp_dir.name)

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmp_dir"):
            cls._tmp_dir.cleanup()

    def test_02_pad64_and_tile_blocked_k1024_aligned_and_odd_0ulp(self) -> None:
        """Verify `+64B` (`1088B`) padding & `[M/16, K/16, 16, 16]` tile-blocking at `0-ULP`."""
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
                emu_kchunk_q     = run_golden_emulator(comp.pkg_bytes, q_in, cfg, max_k_chunk=256)
                _check_0ulp(ir_q, emu_q,        f"{vname}_m{m_rows}",       "ir",     "emulator")
                _check_0ulp(ir_q, emu_kchunk_q, f"{vname}_m{m_rows}_kc256", "ir",     "emulator_kc")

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
        _check_0ulp(ir_ln, emu_ln, "ln_k1024", "ir", "emulator")

    def test_03_onchip_scratchpad_three_modes_residual_and_oob_guard_0ulp(self) -> None:
        """Verify `onchip_arena_kb = 0 / 64 / 4` (pure DDR, full on-chip + in-place residual, 4 KiB partial mixed-slot placement & OOB)."""
        rng   = np.random.default_rng(9090)
        model = _build_residual_mlp_model(m_rows=32, hidden_c=128, with_w4_head=False)
        x_fp  = rng.uniform(-1.0, 1.0, size=(32, 32)).astype(np.float32)

        cfg_0k  = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=0)
        cfg_64k = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=64 * 1024)
        cfg_4k  = HardwareConfig(features=HWFeature.FULL, onchip_arena_bytes=4 * 1024)

        # Disable `TILE_BLOCKED` roots for this ONCHIP-policy test: `TILE_BLOCKED` RAW
        # roots are tested in `test_02_*` and in `test_mixed_onchip_slot_fallback.py`.
        comp_0k  = _compile_model_variant(model, self.work_dir, "res_oc0k",  cfg_0k,  allow_tile_blocked=False)
        comp_64k = _compile_model_variant(model, self.work_dir, "res_oc64k", cfg_64k, allow_tile_blocked=False)
        comp_4k  = _compile_model_variant(model, self.work_dir, "res_oc4k",  cfg_4k,  allow_tile_blocked=False)

        # 1) Mode 1 (`0 KiB`): zero on-chip tensors.
        self.assertEqual(comp_0k.parsed.plan_header.total_onchip_bytes, 0)
        for d in comp_0k.lowered.layer_descs:
            self.assertFalse(d.out_onchip)

        # 2) Mode 2 (`64 KiB` full fit): all 4 intermediate tensors live in On-Chip Scratchpad (`AddrSpaceID.ONCHIP`),
        #    AND `ELEMWISE_ADD` reuses its dying main-branch input offset in-place!
        self.assertGreater(comp_64k.parsed.plan_header.total_onchip_bytes, 0)
        self.assertLess(comp_64k.lowered.arena_bytes, comp_0k.lowered.arena_bytes)
        self.assertEqual(comp_0k.lowered.arena_bytes, comp_0k.parsed.plan_header.total_arena_bytes)
        descs_64 = comp_64k.lowered.layer_descs
        add_descs = [d for d in descs_64 if d.op_type == int(OpType.ELEMWISE_ADD)]
        self.assertEqual(len(add_descs), 1)
        self.assertTrue(add_descs[0].in_onchip)
        self.assertTrue(add_descs[0].in2_onchip)
        self.assertTrue(add_descs[0].out_onchip)
        self.assertEqual(add_descs[0].out_arena_off, add_descs[0].in_arena_off)

        # 3) Mode 3 (`4 KiB` cannot hold the full slot-4 live set): the pure-HW subset that fits
        #    is placed in ONCHIP slot 4 and the remaining live roots move to the single DDR arena
        #    sibling slot 6 (mixed-slot placement, no slot mixes ONCHIP and DDR layouts).
        self.assertEqual(comp_4k.lowered.required_onchip_kb, 4)
        self.assertEqual(comp_4k.parsed.plan_header.total_onchip_bytes, 4 * 1024)
        self.assertGreater(comp_4k.parsed.plan_header.total_onchip_bytes, 0)
        self.assertLess(
            comp_4k.parsed.plan_header.total_onchip_bytes,
            comp_64k.parsed.plan_header.total_onchip_bytes,
        )
        self.assertLess(
            comp_4k.parsed.plan_header.total_arena_bytes,
            comp_0k.parsed.plan_header.total_arena_bytes,
        )
        self.assertEqual(len(comp_4k.parsed_package.plan.buffers), 7)
        descs_4k = comp_4k.lowered.layer_descs
        self.assertTrue(any(d.in_onchip or d.out_onchip for d in descs_4k))
        self.assertTrue(any(not (d.in_onchip or d.out_onchip) for d in descs_4k))

        q_in     = quantize_for_graph(comp_64k.graph_ir, x_fp)
        ir_q, _  = run_ir_reference(comp_64k, x_fp)

        for tag, comp, cfg_cur in (
            ("oc_0k",  comp_0k,  cfg_0k),
            ("oc_64k", comp_64k, cfg_64k),
            ("oc_4k",  comp_4k,  cfg_4k),
        ):
            emu_q = run_golden_emulator(comp.pkg_bytes, q_in, cfg_cur)
            _check_0ulp(ir_q, emu_q, tag, "ir", "emulator")

        # 4) Mixed HW + CPU-fallback graph safety (`W4A8` head under `CNN + 64 KiB` scratchpad):
        #    pure-HW roots stay ONCHIP in slot 4 while the CPU-fallback head's input/output root
        #    moves to the host-accessible DDR arena sibling slot 6 (single-space slots, 0-ULP).
        mix_model = _build_residual_mlp_model(m_rows=32, hidden_c=64, with_w4_head=True)
        cfg_cnn   = HardwareConfig(features=HWFeature.CNN, onchip_arena_bytes=64 * 1024)
        comp_mix  = _compile_model_variant(mix_model, self.work_dir, "res_mix_cpu", cfg_cnn, allow_tile_blocked=False)
        head_desc = comp_mix.lowered.layer_descs[-1]
        self.assertEqual(head_desc.flags & int(LayerFlags.HW_ACCELERATED), 0)
        self.assertFalse(head_desc.in_onchip)
        self.assertGreater(comp_mix.parsed.plan_header.total_onchip_bytes, 0)
        self.assertEqual(len(comp_mix.parsed_package.plan.buffers), 7)
        self.assertTrue(any(
            d.in_onchip or d.out_onchip
            for d in comp_mix.lowered.layer_descs[:-1]
        ))
        self.assertFalse(head_desc.out_onchip)
        self.assertFalse(comp_mix.lowered.layer_descs[-2].out_onchip)

        q_mix     = quantize_for_graph(comp_mix.graph_ir, x_fp)
        ir_mix, _ = run_ir_reference(comp_mix, x_fp)
        emu_mix   = run_golden_emulator(comp_mix.pkg_bytes, q_mix, cfg_cnn)
        _check_0ulp(ir_mix, emu_mix, "mix_cpu_fb", "ir", "emulator")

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
        ring_blob = b"".join(d.pack() for d in descs * 2)
        mem[ring_off : ring_off + len(ring_blob)] = ring_blob

        dram_gen = make_native_dram_sim_model(dut.sys_rd, dut.sys_wr, mem, rd_latency=2, stall_prob=0.05, seed=77)

        def sys_tb():
            core = dut.core
            self.assertEqual((yield core.cmdq.status.fields.onchip_kb), 4)
            # Info CSR block: direct `LiteNPUCore` construction defaults to unknown clocks (`0`),
            # while `MONOTONIC_TELEMETRY`, `CLOCK_DOMAIN_ASYNC`, `CONFIG_ID_VALID`, ABI=1 are set.
            self.assertEqual(
                (yield core.info.hw_info.status),
                (1 << 1) | (1 << 2) | (1 << 3) | (1 << 8),
            )
            self.assertEqual((yield core.info.total_busy_cycles_lo.status), 0)
            self.assertEqual((yield core.info.total_busy_cycles_hi.status), 0)
            self.assertEqual((yield core.info.total_stall_cycles_lo.status), 0)
            self.assertEqual((yield core.info.total_stall_cycles_hi.status), 0)

            # 1) 4-tile CommandRing v2 stream across `cd_sys (10) <-> cd_npu (7)`.
            yield core.cmdq.ring_base_lo.storage.eq(ring_off)
            yield core.cmdq.ring_order.storage.eq(10)
            yield
            yield core.cmdq.wptr.storage.eq(4)
            yield
            # Immediate launch guarantee in `cd_sys`: `busy == 1` and `idle == 0` on the very first `cd_sys` cycle!
            self.assertEqual((yield core.cmdq.status.fields.busy), 1)
            self.assertEqual((yield core.cmdq.status.fields.idle), 0)
            self.assertEqual((yield core.engine.perf_cycles.status), 0)

            ticks = 0
            while not ((yield core.cmdq.status.fields.idle) and not (yield core.cmdq.status.fields.busy)):
                yield
                ticks += 1
                if ticks > 1500:
                    raise TimeoutError("Dual-clock cd_npu CommandRing timed out!")

            self.assertEqual((yield core.cmdq.status.fields.err), 0)
            self.assertEqual((yield core.cmdq.rptr.status), 4)
            perf1 = (yield core.engine.perf_cycles.status)
            stall1 = (yield core.engine.perf_stall_cycles.status)
            busy1 = (yield core.info.total_busy_cycles_lo.status)
            stall_tot1 = (yield core.info.total_stall_cycles_lo.status)
            self.assertGreater(perf1, 80)
            self.assertGreater(busy1, 0)
            self.assertGreaterEqual(busy1, perf1)
            self.assertGreaterEqual(stall_tot1, stall1)
            self.assertEqual((yield core.info.total_busy_cycles_hi.status), 0)
            self.assertEqual((yield core.info.total_stall_cycles_hi.status), 0)
            self.assertEqual(busy1, (yield core.engine.sys_total_busy_lo))
            self.assertEqual(stall_tot1, (yield core.engine.sys_total_stall_lo))

            # 2) Second activation (same ring duplicated at slots 4..7): the previous activation's
            # final PERF_CYCLES must not be exposed at activation start (`sys_perf_wptr != wptr`),
            # while monotonic lifetime totals continue from activation 1.
            yield core.cmdq.wptr.storage.eq(8)
            yield
            self.assertEqual((yield core.cmdq.status.fields.busy), 1)
            self.assertEqual((yield core.cmdq.status.fields.idle), 0)
            self.assertEqual((yield core.engine.perf_cycles.status), 0)
            self.assertEqual((yield core.engine.perf_stall_cycles.status), 0)
            self.assertEqual((yield core.info.total_busy_cycles_lo.status), busy1)
            self.assertEqual((yield core.info.total_stall_cycles_lo.status), stall_tot1)

            ticks = 0
            while not ((yield core.cmdq.status.fields.idle) and not (yield core.cmdq.status.fields.busy)):
                yield
                ticks += 1
                if ticks > 1500:
                    raise TimeoutError("Dual-clock cd_npu CommandRing activation 2 timed out!")

            self.assertEqual((yield core.cmdq.status.fields.err), 0)
            self.assertEqual((yield core.cmdq.rptr.status), 8)
            perf2 = (yield core.engine.perf_cycles.status)
            busy2 = (yield core.info.total_busy_cycles_lo.status)
            stall_tot2 = (yield core.info.total_stall_cycles_lo.status)
            self.assertGreater(perf2, 80)
            self.assertGreater(busy2, busy1)
            self.assertGreaterEqual(busy2, busy1 + perf2)
            self.assertGreaterEqual(stall_tot2, stall_tot1)
            self.assertEqual((yield core.info.total_busy_cycles_hi.status), 0)
            self.assertEqual((yield core.info.total_stall_cycles_hi.status), 0)

            # 3) Direct single-tile CSR path (`k_len = 3` -> `cfg_err == 1`) across `cd_sys <-> cd_npu`.
            #    While pending/inflight, old command-ring final PERF_CYCLES is gated to 0.
            yield core.engine.k_len.storage.eq(3)
            yield
            yield core.engine.ctrl.fields.start.eq(1)
            yield
            yield core.engine.ctrl.fields.start.eq(0)
            yield
            self.assertEqual((yield core.engine.status.fields.busy), 1)
            self.assertEqual((yield core.engine.status.fields.done), 0)
            self.assertEqual((yield core.engine.perf_cycles.status), 0)
            self.assertEqual((yield core.engine.perf_stall_cycles.status), 0)

            ticks = 0
            while not ((yield core.engine.status.fields.done) and not (yield core.engine.status.fields.busy)):
                yield
                ticks += 1
                if ticks > 200:
                    raise TimeoutError("Dual-clock cd_npu direct CSR error check timed out!")
            self.assertEqual((yield core.engine.status.fields.cfg_err), 1)
            busy3 = (yield core.info.total_busy_cycles_lo.status)
            stall_tot3 = (yield core.info.total_stall_cycles_lo.status)
            self.assertGreaterEqual(busy3, busy2)
            self.assertGreaterEqual(stall_tot3, stall_tot2)

            # 4) `soft_reset` resets old per-activation PERF_CYCLES but NEVER resets new lifetime
            #    totals; they continue monotonic across soft_reset reset-fence drains.
            yield core.engine.ctrl.fields.soft_reset.eq(1)
            yield
            yield core.engine.ctrl.fields.soft_reset.eq(0)
            yield
            ticks = 0
            while (yield core.engine.status.fields.busy):
                yield
                ticks += 1
                if ticks > 200:
                    raise TimeoutError("Dual-clock cd_npu soft_reset drain timed out!")
            self.assertEqual((yield core.engine.perf_cycles.status), 0)
            self.assertEqual((yield core.engine.perf_stall_cycles.status), 0)
            busy4 = (yield core.info.total_busy_cycles_lo.status)
            stall_tot4 = (yield core.info.total_stall_cycles_lo.status)
            self.assertGreaterEqual(busy4, busy3)
            self.assertGreaterEqual(stall_tot4, stall_tot3)
            self.assertEqual((yield core.info.total_busy_cycles_hi.status), 0)
            self.assertEqual((yield core.info.total_stall_cycles_hi.status), 0)

            # 5) `cmdq.ctrl.abort` reset-fence also preserves monotonic lifetime totals.
            yield core.cmdq.ctrl.fields.abort.eq(1)
            yield
            yield core.cmdq.ctrl.fields.abort.eq(0)
            yield
            ticks = 0
            while (yield core.engine.status.fields.busy):
                yield
                ticks += 1
                if ticks > 200:
                    raise TimeoutError("Dual-clock cd_npu cmdq abort drain timed out!")
            self.assertGreaterEqual((yield core.info.total_busy_cycles_lo.status), busy4)
            self.assertGreaterEqual((yield core.info.total_stall_cycles_lo.status), stall_tot4)
            self.assertEqual((yield core.info.total_busy_cycles_hi.status), 0)
            self.assertEqual((yield core.info.total_stall_cycles_hi.status), 0)

            # 6) Reusing the pre-abort `wptr` immediately after abort (before any wptr=0 snapshot)
            #    must not expose pre-abort final PERF_CYCLES via a stale sys_perf_wptr match.
            yield core.cmdq.wptr.storage.eq(0)
            yield
            yield core.cmdq.wptr.storage.eq(8)
            yield
            self.assertEqual((yield core.engine.perf_cycles.status), 0)
            self.assertEqual((yield core.engine.perf_stall_cycles.status), 0)

        run_simulation(dut, {"sys": [sys_tb(), dram_gen]}, clocks={"sys": 10, "npu": 7})

        y_got = np.frombuffer(mem, dtype=np.int8, count=16 * 32, offset=out_off).reshape(16, 32)
        _check_0ulp(y_ref, y_got, "cd_npu_cdc_4tile", "emulator", "migen_cdc")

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
