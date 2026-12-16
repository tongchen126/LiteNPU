#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 4 regression tests for W4/GROUP_SYM canonical weight quant + plan payloads.

Compiles the ``vit_w4`` proxy (including ``mhsa_37_q_38``, a W4 UINT4 group-quant
GEMM) and W4 per-channel/group variants through the v6 compiler, verifies
canonical ``QuantDesc`` metadata/aux references and payload routing
(``GROUP_SYM`` GEMM -> ``COMPUTE_HW`` + ``payload_kind=NONE`` OpRecord while still
emitting real templates/relocs), and checks ``GoldenTileEmulator`` vs IR 0-ULP.
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    DType,
    HWFeature,
    HardwareConfig,
    LayerFlags,
    OpType,
)
from litenpu.compiler import plan_builder as pb  # noqa: E402
from litenpu.compiler import plan_payload as pp  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler.emulator import GoldenTileEmulator  # noqa: E402
from litenpu.compiler.packer import compile_onnx_to_package  # noqa: E402
from test.harness.backends import run_golden_emulator, run_ir_reference  # noqa: E402
from test.harness.distributions import generate_input_suite, quantize_for_graph  # noqa: E402
from test.harness.mock_plan_runtime import run_mockplan_tier  # noqa: E402
from test.harness.models import (  # noqa: E402
    build_parametric_gemm_onnx,
    build_parametric_vit_onnx,
)


def _cfg(features: HWFeature) -> HardwareConfig:
    return HardwareConfig(
        features=features,
        tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128,
    )


def _sample_and_oracle_0ulp(testcase: unittest.TestCase, compiled, cfg):
    sample = generate_input_suite(
        tuple(compiled.graph_ir.input_nchw_shape),
        compiled.graph_ir.input_scale,
        compiled.graph_ir.input_zp,
        compiled.graph_ir.input_dtype,
        distributions=("uniform",),
        seed=77,
    )[0]
    q_in = quantize_for_graph(compiled.graph_ir, sample.x_fp32)
    ir_q, _ = run_ir_reference(compiled, sample.x_fp32)
    emu_q = run_golden_emulator(compiled.pkg_bytes, q_in, cfg)
    out_rec = next(r for r in compiled.normalized_layout.io_records if int(r.direction) == 1)
    testcase.assertEqual(ir_q.nbytes, int(out_rec.byte_size))
    testcase.assertEqual(emu_q.nbytes, int(out_rec.byte_size))
    np.testing.assert_array_equal(ir_q.view(np.uint8), emu_q.view(np.uint8))
    emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=cfg)
    shaped = emu.run(q_in)
    testcase.assertEqual(shaped.nbytes, int(out_rec.byte_size))
    return q_in, emu_q


def _assert_w4_group_step_metadata(testcase: unittest.TestCase, compiled, step_name: str,
                                   expected_group: int, expected_dtype: int) -> None:
    norm = compiled.normalized_layout
    hdr = pp.unpack_constants_header(compiled.parsed.constants)
    aux_lo = int(hdr.aux_offset)
    aux_hi = aux_lo + int(hdr.aux_size)
    ns = norm.step_by_layer_name(step_name)
    layer = compiled.lowered.effective_layers[ns.layer_index]
    desc = ns.layer_desc
    parsed_step = compiled.parsed.steps[ns.layer_index]
    testcase.assertEqual(int(desc.op_type), int(OpType.GEMM))
    testcase.assertTrue(int(desc.flags) & int(LayerFlags.GROUP_QUANT))
    testcase.assertEqual(int(layer.group_size), int(expected_group))
    testcase.assertEqual(int(desc.reserved1) & 0x0F, int(expected_group).bit_length() - 1)
    # Group-quant GEMM cannot be represented by frozen GemmParams (no group_size);
    # route through OpRecord payload while keeping real TileEngine templates.
    testcase.assertEqual(int(ns.step_kind), int(ps.StepKind.COMPUTE_HW))
    testcase.assertEqual(int(ns.engine_id), int(ps.EngineId.TILE))
    testcase.assertEqual(int(ns.payload_kind), int(ps.PayloadKind.NONE))
    testcase.assertFalse(ns.is_gemm_payload)
    testcase.assertIsNone(ns.gemm_params)
    testcase.assertEqual(int(parsed_step.payload_kind), int(ps.PayloadKind.NONE))
    testcase.assertEqual(int(parsed_step.payload_size), int(pp.OP_RECORD_BYTES))
    testcase.assertEqual(
        int(parsed_step.payload_offset),
        int(hdr.op_records_offset) + int(ns.layer_index) * int(pp.OP_RECORD_BYTES),
    )
    testcase.assertGreater(int(parsed_step.template_size), 0)
    testcase.assertEqual(int(parsed_step.template_size) % int(pp.TILE_TEMPLATE_BYTES), 0)
    testcase.assertEqual(int(parsed_step.tile_loop.tile_count), int(parsed_step.template_size) // 64)

    w_idx = int(ns.weight_tensor_index)
    wt = norm.tensors[w_idx]
    q = wt.quant
    testcase.assertEqual(norm.tensor_roles[w_idx], "weight")
    testcase.assertEqual(int(wt.dtype), int(expected_dtype))
    testcase.assertIn(int(expected_dtype), (int(DType.INT4), int(DType.UINT4)))
    testcase.assertEqual((int(wt.valid_m), int(wt.valid_n)), (int(layer.out_c), int(layer.in_c)))
    testcase.assertEqual(int(wt.layout_kind), int(ps.LayoutKind.RAW))
    testcase.assertEqual(int(wt.spans[0].buffer_slot), 1)

    testcase.assertEqual(int(q.mode), int(ps.QuantMode.GROUP_SYM))
    testcase.assertEqual(int(q.group_size), int(expected_group))
    testcase.assertEqual(int(q.zero_point), 0)
    expected_scales = np.asarray(layer.w_scales_ng, dtype=np.float32).reshape(-1)
    testcase.assertEqual(int(q.scale_count), int(expected_scales.size))
    scale_ref = int(q.scale_ref)
    group_ref = int(q.group_scale_ref)
    zp_ref = int(q.zp_ref)
    testcase.assertEqual(group_ref, scale_ref)
    testcase.assertGreaterEqual(scale_ref, aux_lo)
    testcase.assertLessEqual(scale_ref + 4 * expected_scales.size, aux_hi)
    testcase.assertGreaterEqual(group_ref, aux_lo)
    testcase.assertLessEqual(group_ref + 4, aux_hi)
    testcase.assertGreaterEqual(zp_ref, aux_lo)
    testcase.assertLessEqual(zp_ref + expected_scales.size, aux_hi)
    scales = np.asarray(
        pp.unpack_f32_array(
            compiled.parsed.constants[scale_ref:scale_ref + 4 * expected_scales.size],
            int(expected_scales.size),
        ),
        dtype=np.float32,
    )
    np.testing.assert_array_equal(scales, expected_scales)
    zp_src = getattr(layer, "w_zp_ng", None)
    if zp_src is None:
        zp_src = getattr(layer, "g_wzp_s8", None)
    if zp_src is not None and np.asarray(zp_src).size >= expected_scales.size:
        expected_zp = np.asarray(zp_src, dtype=np.int8).reshape(-1)[:expected_scales.size].tobytes()
        testcase.assertEqual(
            compiled.parsed.constants[zp_ref:zp_ref + expected_scales.size], expected_zp,
        )


class TestW4LayoutFix(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Same architecture/parameters as model_matrix `vit_w4` / `build_vit_w4_proxy`.
        cls.cfg = _cfg(HWFeature.FULL)
        cls.proto = build_parametric_vit_onnx(
            in_c=3, img_h=14, img_w=14, patch=2, d_model=32, num_heads=2,
            mlp_dim=64, num_classes=10, w4_attn=True, seed=2503,
        )
        cls.compiled = compile_onnx_to_package(cls.proto, hw_config=cls.cfg)
        ps.validate_plan(cls.compiled.parsed)

    def test_mhsa_37_q_38_w4_group_compiles_and_quant_descriptors(self):
        compiled = self.compiled
        norm = compiled.normalized_layout
        # Build_v6_package_from_onnx alias uses the same fixed path.
        built = pb.build_v6_package_from_onnx(self.proto, hw_config=self.cfg)
        self.assertEqual(built.parsed.steps[11].payload_kind, int(ps.PayloadKind.NONE))
        testcase = self
        _assert_w4_group_step_metadata(testcase, compiled, "mhsa_37_q_38", 16, int(DType.UINT4))
        for name, group, dtype in (
            ("mhsa_37_k_46", 16, int(DType.UINT4)),
            ("mhsa_37_v_54", 16, int(DType.UINT4)),
            ("mhsa_37_out_74", 16, int(DType.UINT4)),
            ("fc1_91_mm", 16, int(DType.INT4)),
            ("fc2_101_mm", 32, int(DType.UINT4)),
        ):
            _assert_w4_group_step_metadata(testcase, compiled, name, group, dtype)
        # All W4 group GEMM steps are payload NONE with real templates; W8 layers keep payload GEMM.
        w4_gemm = 0
        for ns in norm.steps:
            layer = compiled.lowered.effective_layers[ns.layer_index]
            if (
                int(ns.op_type) == int(OpType.GEMM)
                and int(layer.w_dtype) in (int(DType.INT4), int(DType.UINT4))
            ):
                group = int(layer.group_size)
                if group > 0:
                    w4_gemm += 1
                    self.assertEqual(int(ns.payload_kind), int(ps.PayloadKind.NONE))
                    self.assertGreater(int(compiled.parsed.steps[ns.layer_index].template_size), 0)
                    q = norm.tensors[ns.weight_tensor_index].quant
                    self.assertEqual(int(q.mode), int(ps.QuantMode.GROUP_SYM))
                    self.assertEqual(int(q.group_size), group)
        self.assertGreaterEqual(w4_gemm, 3)

    def test_mhsa_37_q_38_oracle_0ulp(self):
        _sample_and_oracle_0ulp(self, self.compiled, self.cfg)

    def test_w4_group_variants_and_per_channel_quant(self):
        cases = (
            ("grp16_i4", dict(
                m_rows=8, k_cols=32, n_cols=32, hidden_dim=0, w_bits=4,
                group_size=16, is_uint_w=False, seed=3,
            ), 16, int(DType.INT4), True),
            ("grp32_u4_asym", dict(
                m_rows=8, k_cols=64, n_cols=32, hidden_dim=0, w_bits=4,
                group_size=32, is_uint_w=True, asym_w_zp=True, seed=4,
            ), 32, int(DType.UINT4), True),
            ("nbits16", dict(
                m_rows=8, k_cols=32, n_cols=32, hidden_dim=0, w_bits=4,
                group_size=16, use_matmul_nbits=True, seed=5,
            ), 16, int(DType.UINT4), True),
            ("per_channel_i4", dict(
                m_rows=8, k_cols=32, n_cols=32, hidden_dim=0, w_bits=4,
                group_size=0, is_uint_w=False, seed=1,
            ), 0, int(DType.INT4), False),
            ("per_channel_u4_asym", dict(
                m_rows=8, k_cols=32, n_cols=32, hidden_dim=0, w_bits=4,
                group_size=0, is_uint_w=True, asym_w_zp=True, seed=2,
            ), 0, int(DType.UINT4), False),
        )
        cfg = _cfg(HWFeature.SEQ_TF | HWFeature.LOWBIT)
        for label, kwargs, group, dtype, is_group in cases:
            with self.subTest(case=label):
                proto = build_parametric_gemm_onnx(**kwargs)
                compiled = compile_onnx_to_package(proto, hw_config=cfg)
                ps.validate_plan(compiled.parsed)
                norm = compiled.normalized_layout
                self.assertEqual(len(norm.steps), 1)
                ns = norm.steps[0]
                wt = norm.tensors[ns.weight_tensor_index]
                q = wt.quant
                self.assertEqual(int(wt.dtype), dtype)
                self.assertIn(int(wt.dtype), (int(DType.INT4), int(DType.UINT4)))
                layer = compiled.lowered.effective_layers[0]
                if is_group:
                    _assert_w4_group_step_metadata(
                        self, compiled, str(layer.name), group, dtype,
                    )
                    q_in, emu_q = _sample_and_oracle_0ulp(self, compiled, cfg)
                    mp, _meta = run_mockplan_tier(compiled.pkg_bytes, q_in, cfg)
                    mp_u8 = mp.astype("int8").view(np.uint8).reshape(-1)
                    self.assertTrue(
                        np.array_equal(mp_u8, emu_q.view(np.uint8).reshape(-1)),
                        f"mockplan 0-ULP mismatch for {label}",
                    )
                else:
                    self.assertEqual(int(q.mode), int(ps.QuantMode.PER_CHANNEL_SYM))
                    self.assertEqual(int(q.group_size), 0)
                    self.assertEqual(int(q.group_scale_ref), 0)
                    self.assertEqual(int(q.scale_count), int(layer.out_c))
                    self.assertEqual(int(ns.payload_kind), int(ps.PayloadKind.GEMM))
                    self.assertTrue(ns.is_gemm_payload)
                    self.assertIsNotNone(ns.gemm_params)
                    _sample_and_oracle_0ulp(self, compiled, cfg)


if __name__ == "__main__":
    unittest.main()
