#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""P7-W0B mandatory compiler-emitted full-config descriptor gate tests.

Covers:

  * representative small compiler models (GEMM, spatial Conv/DW/Pool, W4/group,
    Transformer norm/softmax/transpose/BMM, pointwise/DMA2D) emit v6 packages
    whose every template descriptor passes generated
    ``evaluate_descriptor(..., check_config=True)`` with target ``HardwareConfig``
    geometry/features/dtype mask/on-chip capacity;
  * address-free raw templates and ``OP_SET_BASE`` pseudo-descriptors are
    validated by the same gate;
  * negative self-check behavior (real evaluator failure + monkeypatched
    failure through the public emitter path) raises ``PlanEmitterError`` with
    error id/context;
  * emission remains deterministic and byte-identical on repeated builds.
"""

from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    DType,
    HWFeature,
    HardwareConfig,
)
from litenpu.compiler import plan_builder as pb  # noqa: E402
from litenpu.compiler import plan_emitter as pe  # noqa: E402
from litenpu.compiler import plan_payload as pp  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler import _hw_desc_contract_gen as hwd  # noqa: E402
from litenpu.compiler.frontend_onnx import extract_onnx_qdq_graph  # noqa: E402
from litenpu.compiler.layout_normalize import layout_normalize_full  # noqa: E402
from litenpu.compiler.lowering import lower_graph_ir  # noqa: E402
from test.harness.models import (  # noqa: E402
    build_parametric_pointwise_dma_onnx,
    build_parametric_spatial2d_onnx,
    build_transformer_odd_ops_onnx,
    build_w4a8_comprehensive_onnx,
)
from test.test_plan_loader import _build_qdq_gemm_onnx  # noqa: E402


def _eval_inputs(cfg: HardwareConfig) -> dict[str, int]:
    return {
        "tile_m": int(cfg.tile_m),
        "tile_n": int(cfg.tile_n),
        "tile_k": int(cfg.tile_k),
        "simd_k": int(cfg.simd_k),
        "lanes_n": int(cfg.lanes_n),
        "dma_bytes": int(cfg.dma_bus_width) // 8,
        "feature_mask": int(cfg.feature_mask),
        "dtype_mask": int(cfg.dtype_mask),
        "onchip_bytes": int(cfg.onchip_arena_bytes),
        "check_config": True,
    }


class TestEmitterFullConfigGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg_core = HardwareConfig(
            features=HWFeature.CORE_BASE,
            tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128,
        )
        cls.cfg_cnn = HardwareConfig(
            features=HWFeature.CNN,
            tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128,
        )
        cls.cfg_full = HardwareConfig(
            features=HWFeature.FULL,
            tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128,
        )
        cls.cases: dict[str, tuple[object, HardwareConfig]] = {
            "micro_gemm": (_build_qdq_gemm_onnx(), cls.cfg_core),
            "spatial2d_conv_pool": (
                build_parametric_spatial2d_onnx(
                    in_c=3, in_h=4, in_w=4, dw_c=16, dil_c=16, out_classes=8
                ),
                cls.cfg_cnn,
            ),
            "w4_group": (
                build_w4a8_comprehensive_onnx(m_rows=3, seed=1701),
                cls.cfg_full,
            ),
            "transformer_odd_norm_softmax": (
                build_transformer_odd_ops_onnx(),
                cls.cfg_full,
            ),
            "pointwise_dma": (
                build_parametric_pointwise_dma_onnx(
                    in_c=3, in_h=4, in_w=4, mid_c=8, out_classes=6
                ),
                cls.cfg_full,
            ),
        }
        cls.compiled = {
            name: pb.compile_onnx_to_v6_package(model, hw_config=cfg)
            for name, (model, cfg) in cls.cases.items()
        }

    def test_01_all_emitted_templates_pass_generated_full_config_evaluator(self) -> None:
        seen_modes: dict[str, set[str]] = {}
        seen_submodes: dict[str, set[str]] = {}
        for name, _ in self.cases.items():
            cfg = self.cases[name][1]
            compiled = self.compiled[name]
            parsed = compiled.parsed
            self.assertIsNotNone(parsed)
            self.assertGreater(len(parsed.templates), 0, name)
            self.assertEqual(len(parsed.templates) % int(ps.LP_HW_TILE_DESC_BYTES), 0)
            inputs = _eval_inputs(cfg)
            modes: set[str] = set()
            submodes: set[str] = set()
            for idx in range(0, len(parsed.templates), int(ps.LP_HW_TILE_DESC_BYTES)):
                template = parsed.templates[idx:idx + int(ps.LP_HW_TILE_DESC_BYTES)]
                res = hwd.evaluate_descriptor(template, **inputs)
                self.assertTrue(
                    res.ok,
                    f"{name} template {idx // 64} failed full config: "
                    f"error={res.error} id={res.error_id} "
                    f"desc={res.selected_desc_opcode} op={res.selected_op_mode} "
                    f"submode={res.selected_submode}",
                )
                if res.selected_op_mode is not None:
                    modes.add(str(res.selected_op_mode))
                if res.selected_submode is not None:
                    submodes.add(str(res.selected_submode))
            seen_modes[name] = modes
            seen_submodes[name] = submodes
            # Deterministic repeated compile is byte-identical.
            repeat = pb.compile_onnx_to_v6_package(
                self.cases[name][0], hw_config=cfg
            )
            self.assertEqual(repeat.pkg_bytes, compiled.pkg_bytes)

        self.assertIn("GEMM", seen_modes["micro_gemm"])
        self.assertTrue({"DW_CONV", "MAXPOOL", "AVGPOOL"} <= seen_modes["spatial2d_conv_pool"])
        self.assertIn("GEMM", seen_modes["w4_group"])
        self.assertTrue(
            {"TRANSPOSE_2D", "LAYERNORM", "RMSNORM", "BMM_DYN", "ROW_SOFTMAX"}
            <= seen_modes["transformer_odd_norm_softmax"]
        )
        self.assertTrue(
            {"ELEMWISE_ADD", "ELEMWISE_MUL", "LUT_ACT", "DMA_2D_OP"}
            <= seen_modes["pointwise_dma"]
        )
        self.assertTrue(
            {"COPY_2D", "FILL_CONST", "RESIZE_NN"} <= seen_submodes["pointwise_dma"]
        )

        # W4/group package really carries W4/group descriptors that pass full config.
        parsed_w4 = self.compiled["w4_group"].parsed
        w4_flags = [
            struct.unpack_from("<I", parsed_w4.templates, idx)[0]
            for idx in range(0, len(parsed_w4.templates), int(ps.LP_HW_TILE_DESC_BYTES))
        ]
        w_dtypes = {
            (f >> int(hwd.HWD_FLAGS_W_DTYPE_SHIFT)) & int(hwd.HWD_FLAGS_W_DTYPE_MASK)
            for f in w4_flags
        }
        self.assertTrue(
            int(DType.INT4) in w_dtypes or int(DType.UINT4) in w_dtypes
        )
        self.assertTrue(any((f >> int(hwd.HWD_FLAGS_MODIFIER_SHIFT)) & 1 for f in w4_flags))

    def test_02_address_free_templates_and_op_set_base_pseudo_desc_pass_gate(self) -> None:
        model = _build_qdq_gemm_onnx()
        cfg = self.cfg_core
        gir = extract_onnx_qdq_graph(model)
        lowered = lower_graph_ir(gir, hw_config=cfg)
        normalized = layout_normalize_full(gir, lowered)
        hw_step = next(
            s for s in normalized.steps
            if int(s.step_kind) == int(ps.StepKind.COMPUTE_HW)
        )
        base = pe.emit_step_templates(hw_step, cfg)
        ordered = pe.emit_step_templates(hw_step, cfg, binding_mode="op_set_base")
        self.assertGreater(ordered.template_count, base.template_count)
        opcodes = []
        inputs = _eval_inputs(cfg)
        for idx in range(0, len(ordered.templates), int(ps.LP_HW_TILE_DESC_BYTES)):
            tpl = ordered.templates[idx:idx + int(ps.LP_HW_TILE_DESC_BYTES)]
            opcodes.append(hwd.extract_bitfield(
                "addr_space_cfg", "opcode",
                struct.unpack_from("<I", tpl, int(hwd.HWD_FIELD_OFFSETS["addr_space_cfg"]))[0],
            ))
            res = hwd.evaluate_descriptor(tpl, **inputs)
            self.assertTrue(res.ok, f"ordered template {idx // 64}: {res}")
        self.assertIn(int(hwd.HWD_DESC_OPCODE_OP_SET_BASE), opcodes)
        self.assertIn(int(hwd.HWD_DESC_OPCODE_TILE), opcodes)
        # Standalone pseudo-descriptor emission also passes the generated evaluator.
        for space_id in range(int(hwd.HWD_MAX_SET_BASE_SPACE_ID) + 1):
            raw = pe.make_op_set_base_template(space_id, irq_fence=bool(space_id & 1))
            res = hwd.evaluate_descriptor(raw, **inputs)
            self.assertTrue(res.ok, res)

    def test_03_self_check_negative_direct_evaluator_failure(self) -> None:
        # Malformed all-zero TILE descriptor (invalid dtypes) fails full config.
        with self.assertRaises(pe.PlanEmitterError) as cm:
            pe._self_check_emitted_templates(b"\x00" * 64, self.cfg_core, context="negative-zero")
        err = cm.exception
        self.assertEqual(err.code, "EMITTED_DESCRIPTOR_CONTRACT")
        self.assertEqual(err.details["context"], "negative-zero")
        self.assertEqual(err.details["template_index"], 0)
        self.assertEqual(err.details["error"], "EINVAL")
        self.assertIsNotNone(err.details["error_id"])
        self.assertIn("error_id=", str(err))

        # A valid emitted template fails when evaluated against an incompatible
        # target config (INT8-only package on a UINT8-only dtype-mask config).
        parsed = self.compiled["micro_gemm"].parsed
        template = parsed.templates[:64]
        bad_cfg = HardwareConfig(
            features=HWFeature.CORE_BASE,
            supported_dtypes=(DType.UINT8,),
            tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128,
        )
        with self.assertRaises(pe.PlanEmitterError) as cm2:
            pe._self_check_emitted_templates(template, bad_cfg, context="bad-dtype")
        self.assertEqual(cm2.exception.code, "EMITTED_DESCRIPTOR_CONTRACT")
        self.assertEqual(cm2.exception.details["error_id"], "gemm_in_dtype_supported")
        self.assertEqual(cm2.exception.details["dtype_mask"], int(bad_cfg.dtype_mask))

    def test_04_self_check_gate_called_by_public_emitter_path(self) -> None:
        failed = hwd.HwdEvalResult(
            ok=False,
            error="EINVAL",
            error_id="synthetic_emitter_gate_failure",
            selected_desc_opcode="TILE",
            selected_op_mode="GEMM",
            selected_op_mode_code=0,
            selected_submode=None,
            selected_submode_code=None,
            required_features=0,
            used_space_mask=0,
            min_space_bytes=(0,) * 8,
            operands={},
        )
        with mock.patch.object(pe.hwd, "evaluate_descriptor", return_value=failed) as patched:
            with self.assertRaises(pe.PlanEmitterError) as cm:
                pb.compile_onnx_to_v6_package(
                    _build_qdq_gemm_onnx(), hw_config=self.cfg_core
                )
        err = cm.exception
        self.assertEqual(err.code, "EMITTED_DESCRIPTOR_CONTRACT")
        self.assertEqual(err.details["error_id"], "synthetic_emitter_gate_failure")
        self.assertEqual(err.details["template_index"], 0)
        self.assertIn("step ", str(err.details["context"]))
        self.assertGreaterEqual(patched.call_count, 1)

        # Pseudo-descriptor emission path also runs the gate.
        with mock.patch.object(pe.hwd, "evaluate_descriptor", return_value=failed):
            with self.assertRaises(pe.PlanEmitterError) as cm_sb:
                pe.make_op_set_base_template(1)
        self.assertEqual(cm_sb.exception.code, "EMITTED_DESCRIPTOR_CONTRACT")
        self.assertIn("OP_SET_BASE", str(cm_sb.exception.details["context"]))


if __name__ == "__main__":
    unittest.main()
