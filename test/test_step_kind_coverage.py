#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 3A closed `lp_step_kind_t` contract and model-matrix coverage tests.

This test is the coverage-matrix evidence required by ADR-0011 §2 / A-22:
the step-kind enum is a closed 9-entry set shared by ``spec/plan_contract.json``,
``compiler/plan_schema.py``, the generated Python/C contract artifacts, and the C
``litenpu_plan.h`` enum.  Every ONNX operator and IR ``OpType`` used by the
``test/model_matrix`` catalog must be expressible as a sequence of those existing
step kinds; an unmapped operator or a need for a new kind fails here instead of
being silently added to the enum later.

Mapping basis (existing contracts):
  * ``compiler/capabilities.py`` marks direct TileEngine hardware capability
    (``hw_capable``) and CPU-only categories; hardware-capable compute ops use
    ``COMPUTE_HW`` (with ``COMPUTE_CPU`` fallback when feature-gated), CPU-only /
    metadata ops use ``COMPUTE_CPU`` or explicit non-compute layout primitives;
  * explicit layout operations use the closed layout step kinds:
    ``COPY_STRIDED``, ``PAD_TAIL``, ``TRANSPOSE``, ``COMPACT_ROWS``,
    ``QUANTIZE``, ``DEQUANTIZE``;
  * cross-engine range synchronization uses ``SYNC_RANGE`` (not an operator math
    step; represented explicitly in the closed inventory below);
  * TILED_BLOCKED is not a step kind (descriptor layout kind only), and no
    generic or escape "OTHER" step kind exists.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import unittest

import onnx

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import HardwareConfig, LayerFlags, OpType  # noqa: E402
from litenpu.compiler import capabilities as capmod  # noqa: E402
from litenpu.compiler import compile_onnx_to_package  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler import _plan_contract_gen as plan_gen  # noqa: E402
from litenpu.compiler.frontend_onnx import extract_onnx_qdq_graph  # noqa: E402
from litenpu.compiler.lowering import lower_graph_ir  # noqa: E402
from test.model_matrix.catalog import get_matrix_catalog  # noqa: E402


# Expected Frozen Closed Set (independent literal of the ADR-0011 §2 enum) ---------------------------

EXPECTED_STEP_KINDS: dict[str, int] = {
    "COMPUTE_HW": 0,
    "COMPUTE_CPU": 1,
    "COPY_STRIDED": 2,
    "PAD_TAIL": 3,
    "TRANSPOSE": 4,
    "COMPACT_ROWS": 5,
    "QUANTIZE": 6,
    "DEQUANTIZE": 7,
    "SYNC_RANGE": 8,
}
_CLOSED_KINDS = frozenset(EXPECTED_STEP_KINDS)
_REQUIRED_MODELS = ("resnet18", "mobilenetv3_small", "bert_base", "vit_b16", "yolov8n_w4")

# Allowed closed step kinds per IR OpType (superset of the exact emitted sequence; every entry
# is a subset of the frozen closed enum so any new kind requirement fails explicitly).
_HW_OR_CPU = frozenset({"COMPUTE_HW", "COMPUTE_CPU"})
_CPU_ONLY = frozenset({"COMPUTE_CPU"})
_DMA_COPY = frozenset({"COMPUTE_HW", "COPY_STRIDED", "COMPACT_ROWS", "COMPUTE_CPU"})

OPTYPE_STEP_KINDS: dict[str, frozenset[str]] = {
    "NOP": _CPU_ONLY,
    # Direct hardware-capable compute / DMA / transformer operators.
    "GEMM": _HW_OR_CPU,
    "CONV2D": _HW_OR_CPU,
    "DEPTHWISE_CONV2D": _HW_OR_CPU,
    "BATCHED_MATMUL": _HW_OR_CPU,
    "MAXPOOL2D": _HW_OR_CPU,
    "AVGPOOL2D": _HW_OR_CPU,
    "GLOBAL_AVGPOOL2D": _HW_OR_CPU,
    "GLOBAL_MAXPOOL2D": _HW_OR_CPU,
    "ELEMWISE_ADD": _HW_OR_CPU,
    "ELEMWISE_MUL": _HW_OR_CPU,
    "SOFTMAX_FP32": _HW_OR_CPU,
    "LUT_ACT": _HW_OR_CPU,
    "LAYERNORM": _HW_OR_CPU,
    "RMSNORM": _HW_OR_CPU,
    # DMA / layout subengine operators (hardware path plus explicit layout primitives).
    "CONCAT": _DMA_COPY,
    "SLICE": _DMA_COPY,
    "RESIZE_NEAREST": frozenset({"COMPUTE_HW", "COPY_STRIDED", "PAD_TAIL", "COMPUTE_CPU"}),
    "PAD": frozenset({"COMPUTE_HW", "PAD_TAIL", "COPY_STRIDED", "COMPUTE_CPU"}),
    "GATHER": _DMA_COPY,
    "TRANSPOSE_2D": frozenset({"COMPUTE_HW", "TRANSPOSE", "COMPUTE_CPU"}),
    # Non-hardware metadata / boundary / CPU-only operators.
    "FLATTEN_RESHAPE": frozenset({"COPY_STRIDED", "COMPACT_ROWS", "COMPUTE_CPU"}),
    "QUANTIZE_INPUT": frozenset({"QUANTIZE", "COMPUTE_CPU"}),
    "DEQUANTIZE_OUTPUT": frozenset({"DEQUANTIZE", "COMPUTE_CPU"}),
    "CONV_TRANSPOSE2D": frozenset({"COMPUTE_CPU", "COPY_STRIDED"}),
    "ARGMAX": _CPU_ONLY,
    "RESIZE_BILINEAR": _CPU_ONLY,
    "DEPTH_TO_SPACE": _CPU_ONLY,
    "GROUPNORM": _CPU_ONLY,
    "REDUCE_OP": _CPU_ONLY,
    "WHERE_SELECT": _CPU_ONLY,
    "PRELU": _CPU_ONLY,
}

# Allowed closed step kinds per ONNX op_type, plus the possible IR OpTypes it can lower to.
# Covers every ONNX node op_type produced by the full `test/model_matrix` catalog, and a few
# representative CPU-only / layout-only frontend operators to cover the remaining OpTypes.
ONNX_OP_STEP_KINDS: dict[str, frozenset[str]] = {
    "Add": _HW_OR_CPU,
    "AveragePool": _HW_OR_CPU,
    "Concat": _DMA_COPY,
    "Conv": _HW_OR_CPU,
    "DequantizeLinear": frozenset({"DEQUANTIZE", "COMPUTE_CPU"}),
    "Flatten": frozenset({"COPY_STRIDED", "COMPACT_ROWS", "COMPUTE_CPU"}),
    "Gather": _DMA_COPY,
    "Gelu": _HW_OR_CPU,
    "Gemm": _HW_OR_CPU,
    "GlobalAveragePool": _HW_OR_CPU,
    "HardSwish": _HW_OR_CPU,
    "Identity": frozenset({"COMPUTE_CPU", "COPY_STRIDED", "COMPACT_ROWS"}),
    "LayerNormalization": _HW_OR_CPU,
    "MatMul": _HW_OR_CPU,
    "MatMulNBits": _HW_OR_CPU,
    "MaxPool": _HW_OR_CPU,
    "Mul": _HW_OR_CPU,
    "QuantizeLinear": frozenset({"COMPUTE_HW", "COMPUTE_CPU", "QUANTIZE"}),
    "RMSNormalization": _HW_OR_CPU,
    "Relu": _HW_OR_CPU,
    "Reshape": frozenset({"COPY_STRIDED", "COMPACT_ROWS", "COMPUTE_CPU"}),
    "Resize": frozenset({"COMPUTE_HW", "COPY_STRIDED", "PAD_TAIL", "COMPUTE_CPU"}),
    "Sigmoid": _HW_OR_CPU,
    "Slice": _DMA_COPY,
    "Softmax": _HW_OR_CPU,
    "Transpose": frozenset({"TRANSPOSE", "COMPUTE_HW", "COMPUTE_CPU", "COPY_STRIDED", "COMPACT_ROWS"}),
    "Unsqueeze": frozenset({"COPY_STRIDED", "COMPACT_ROWS", "COMPUTE_CPU"}),
    # Additional frontend operators (CPU-only / alternative ONNX forms) used to verify
    # the mapping of all non-catalog operator families without requiring new step kinds.
    "ArgMax": _CPU_ONLY,
    "ConvTranspose": frozenset({"COMPUTE_CPU", "COMPUTE_HW", "COPY_STRIDED"}),
    "DepthToSpace": _CPU_ONLY,
    "GroupNormalization": _CPU_ONLY,
    "InstanceNormalization": _CPU_ONLY,
    "PRelu": frozenset({"COMPUTE_CPU", "COMPUTE_HW"}),
    "Pad": frozenset({"COMPUTE_HW", "PAD_TAIL", "COPY_STRIDED", "COMPUTE_CPU"}),
    "ReduceMean": _CPU_ONLY,
    "Where": _CPU_ONLY,
}

ONNX_OP_TO_OPTYPES: dict[str, frozenset[str]] = {
    "Add": frozenset({"ELEMWISE_ADD"}),
    "AveragePool": frozenset({"AVGPOOL2D"}),
    "Concat": frozenset({"CONCAT"}),
    "Conv": frozenset({"CONV2D", "DEPTHWISE_CONV2D"}),
    "DequantizeLinear": frozenset({"DEQUANTIZE_OUTPUT"}),
    "Flatten": frozenset({"FLATTEN_RESHAPE"}),
    "Gather": frozenset({"GATHER", "SLICE"}),
    "Gelu": frozenset({"LUT_ACT"}),
    "Gemm": frozenset({"GEMM"}),
    "GlobalAveragePool": frozenset({"GLOBAL_AVGPOOL2D"}),
    "HardSwish": frozenset({"LUT_ACT"}),
    "Identity": frozenset({"NOP", "FLATTEN_RESHAPE"}),
    "LayerNormalization": frozenset({"LAYERNORM"}),
    "MatMul": frozenset({"GEMM", "BATCHED_MATMUL"}),
    "MatMulNBits": frozenset({"GEMM"}),
    "MaxPool": frozenset({"MAXPOOL2D"}),
    "Mul": frozenset({"ELEMWISE_MUL"}),
    "QuantizeLinear": frozenset({"QUANTIZE_INPUT", "LUT_ACT"}),
    "RMSNormalization": frozenset({"RMSNORM"}),
    "Relu": frozenset({"LUT_ACT"}),
    "Reshape": frozenset({"FLATTEN_RESHAPE"}),
    "Resize": frozenset({"RESIZE_NEAREST", "RESIZE_BILINEAR"}),
    "Sigmoid": frozenset({"LUT_ACT"}),
    "Slice": frozenset({"SLICE", "GATHER"}),
    "Softmax": frozenset({"SOFTMAX_FP32"}),
    "Transpose": frozenset({"TRANSPOSE_2D", "FLATTEN_RESHAPE"}),
    "Unsqueeze": frozenset({"FLATTEN_RESHAPE"}),
    "ArgMax": frozenset({"ARGMAX"}),
    "ConvTranspose": frozenset({"CONV_TRANSPOSE2D", "CONV2D"}),
    "DepthToSpace": frozenset({"DEPTH_TO_SPACE"}),
    "GroupNormalization": frozenset({"GROUPNORM"}),
    "InstanceNormalization": frozenset({"GROUPNORM"}),
    "PRelu": frozenset({"PRELU", "LUT_ACT"}),
    "Pad": frozenset({"PAD"}),
    "ReduceMean": frozenset({"REDUCE_OP"}),
    "Where": frozenset({"WHERE_SELECT"}),
}


def _parse_c_header_step_kind_macros(text: str) -> dict[str, int]:
    values: dict[str, int] = {}
    for match in re.finditer(r"^\s*#define\s+(LP_STEP_KIND_[A-Z0-9_]+)\s+([0-9]+)[uU]?\s*$", text, re.M):
        name = match.group(1)[len("LP_STEP_KIND_"):]
        if name in values:
            raise AssertionError(f"duplicate generated C step-kind macro {match.group(1)}")
        values[name] = int(match.group(2))
    return values


def _parse_c_header_payload_macros(text: str) -> dict[str, int]:
    values: dict[str, int] = {}
    for match in re.finditer(
        r"^\s*#define\s+(LP_PAYLOAD_KIND_[A-Z0-9_]+)\s+([0-9]+)[uU]?\s*$", text, re.M
    ):
        name = match.group(1)[len("LP_PAYLOAD_KIND_"):]
        if name in values:
            raise AssertionError(f"duplicate generated C payload-kind macro {match.group(1)}")
        values[name] = int(match.group(2))
    return values


def _parse_c_enum_step_kinds(text: str) -> list[tuple[str, str]]:
    block = re.search(r"typedef\s+enum\s*\{([^}]*)\}\s*lp_step_kind_t\s*;", text, re.S)
    if block is None:
        raise AssertionError("lp_step_kind_t enum not found in litenpu_plan.h")
    out: list[tuple[str, str]] = []
    for item in block.group(1).split(","):
        item = re.sub(r"/\*.*?\*/", "", item, flags=re.S).strip()
        if not item:
            continue
        match = re.match(r"^(LP_STEP_[A-Z0-9_]+)\s*=\s*(LP_STEP_KIND_[A-Z0-9_]+)$", item)
        if not match:
            raise AssertionError(f"unexpected lp_step_kind_t enum entry: {item!r}")
        out.append((match.group(1), match.group(2)))
    return out


# Expected hardware resource engine for each hardware-capable OpType (contract resource classes).
_HW_ENGINE_BY_OPTYPE: dict[str, str] = {
    "GEMM": "TILE",
    "CONV2D": "TILE",
    "DEPTHWISE_CONV2D": "TILE",
    "BATCHED_MATMUL": "TILE",
    "MAXPOOL2D": "TILE",
    "AVGPOOL2D": "TILE",
    "GLOBAL_AVGPOOL2D": "TILE",
    "GLOBAL_MAXPOOL2D": "TILE",
    "GATHER": "TILE",
    "CONCAT": "DMA2D",
    "SLICE": "DMA2D",
    "PAD": "DMA2D",
    "RESIZE_NEAREST": "DMA2D",
    "ELEMWISE_ADD": "POINTWISE",
    "ELEMWISE_MUL": "POINTWISE",
    "LUT_ACT": "POINTWISE",
    "LAYERNORM": "NORM_REDUCE",
    "RMSNORM": "NORM_REDUCE",
    "SOFTMAX_FP32": "NORM_REDUCE",
    "TRANSPOSE_2D": "TRANSPOSE",
}

# Frozen CPU/layout kind mapping for non-HW steps (contract CPU fallback classification).
_CPU_LAYOUT_STEP_KIND: dict[str, str] = {
    "FLATTEN_RESHAPE": "COPY_STRIDED",
    "QUANTIZE_INPUT": "QUANTIZE",
    "DEQUANTIZE_OUTPUT": "DEQUANTIZE",
    "TRANSPOSE_2D": "TRANSPOSE",
    "PAD": "PAD_TAIL",
    "CONCAT": "COPY_STRIDED",
    "SLICE": "COPY_STRIDED",
    "RESIZE_NEAREST": "COPY_STRIDED",
}

# Expected architecture coverage for the five required high-value matrix proxies.
_REQUIRED_MODEL_EXPECTED_OPS: dict[str, frozenset[str]] = {
    "resnet18": frozenset({
        "CONV2D", "ELEMWISE_ADD", "GLOBAL_AVGPOOL2D", "GEMM",
    }),
    "mobilenetv3_small": frozenset({
        "CONV2D", "DEPTHWISE_CONV2D", "GLOBAL_AVGPOOL2D", "ELEMWISE_MUL",
        "ELEMWISE_ADD", "GEMM",
    }),
    "bert_base": frozenset({
        "LAYERNORM", "GEMM", "TRANSPOSE_2D", "BATCHED_MATMUL",
        "SOFTMAX_FP32", "ELEMWISE_ADD",
    }),
    "vit_b16": frozenset({
        "CONV2D", "GEMM", "CONCAT", "ELEMWISE_ADD", "LAYERNORM",
        "TRANSPOSE_2D", "BATCHED_MATMUL", "SOFTMAX_FP32", "SLICE",
    }),
    "yolov8n_w4": frozenset({
        "CONV2D", "MAXPOOL2D", "CONCAT", "RESIZE_NEAREST",
    }),
}

_REQUIRED_MODEL_EXPECTED_ENGINES: dict[str, frozenset[str]] = {
    "resnet18": frozenset({"TILE", "POINTWISE"}),
    "mobilenetv3_small": frozenset({"TILE", "POINTWISE"}),
    "bert_base": frozenset({"TILE", "NORM_REDUCE", "TRANSPOSE", "POINTWISE"}),
    "vit_b16": frozenset({
        "TILE", "DMA2D", "NORM_REDUCE", "POINTWISE", "TRANSPOSE",
    }),
    "yolov8n_w4": frozenset({"TILE", "DMA2D"}),
}


def _expected_emitted_kind(op_name: str, hw_accelerated: bool) -> str:
    if hw_accelerated:
        return "COMPUTE_HW"
    return _CPU_LAYOUT_STEP_KIND.get(op_name, "COMPUTE_CPU")


def _mini_model_config(model) -> HardwareConfig:
    return HardwareConfig(
        features=model.features,
        tile_m=16, tile_n=16, tile_k=16, simd_k=8, lanes_n=8, dma_bus_width=128,
    )


class TestClosedStepKindContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec_path = _REPO_ROOT / "spec" / "plan_contract.json"
        cls.spec = json.loads(cls.spec_path.read_text(encoding="utf-8"))

    def test_01_closed_set_matches_spec_python_and_c_generated_artifacts(self) -> None:
        # Literal contract set is exactly nine names/values, no aliases/extra entries.
        self.assertEqual(len(EXPECTED_STEP_KINDS), 9)
        spec_kinds = self.spec["enums"]["step_kind"]
        self.assertEqual(spec_kinds, EXPECTED_STEP_KINDS)
        self.assertEqual(len(spec_kinds), 9)

        # compiler.plan_schema.StepKind closed enum matches names/values exactly.
        py_kinds = {member.name: int(member.value) for member in ps.StepKind}
        self.assertEqual(py_kinds, EXPECTED_STEP_KINDS)
        self.assertEqual(len(list(ps.StepKind)), 9)
        self.assertEqual(ps._STEP_KINDS, frozenset(EXPECTED_STEP_KINDS.values()))
        self.assertEqual(ps._STEP_KINDS, frozenset(range(9)))
        self.assertEqual(int(ps.LP_ERR_BAD_PLAN), int(self.spec["errors"]["BAD_PLAN"]))

        # Generated Python constants (`compiler/_plan_contract_gen.py`) have no extra step kinds.
        gen_attrs = {
            name[len("LP_STEP_KIND_"):]: int(getattr(plan_gen, name))
            for name in dir(plan_gen)
            if name.startswith("LP_STEP_KIND_")
        }
        self.assertEqual(gen_attrs, EXPECTED_STEP_KINDS)

        # Generated C header macros match exactly (name suffix + numeric value), no extras.
        gen_header = (
            _REPO_ROOT / "driver" / "include" / "internal" / "litenpu_plan_contract_gen.h"
        ).read_text(encoding="utf-8")
        c_macros = _parse_c_header_step_kind_macros(gen_header)
        self.assertEqual(c_macros, EXPECTED_STEP_KINDS)

        # C enum aliases in litenpu_plan.h cover the same nine macros and nothing else.
        plan_header = (
            _REPO_ROOT / "driver" / "include" / "internal" / "litenpu_plan.h"
        ).read_text(encoding="utf-8")
        c_enum = _parse_c_enum_step_kinds(plan_header)
        self.assertEqual(len(c_enum), 9)
        self.assertEqual(
            [rhs[len("LP_STEP_KIND_"):] for _, rhs in c_enum],
            list(EXPECTED_STEP_KINDS),
        )
        self.assertEqual(
            {lhs[len("LP_STEP_"):] for lhs, _ in c_enum},
            set(EXPECTED_STEP_KINDS),
        )

        # PayloadKind is also a small closed set matching spec/Python/C generated artifacts.
        spec_payload = self.spec["enums"]["payload_kind"]
        py_payload = {m.name: int(m.value) for m in ps.PayloadKind}
        self.assertEqual(py_payload, spec_payload)
        self.assertEqual(set(spec_payload), {"NONE", "GEMM"})
        self.assertEqual(_parse_c_header_payload_macros(gen_header), spec_payload)

        # Explicitly prove there is no escape generic/other kind in any representation.
        forbidden = {"OTHER", "UNKNOWN", "CUSTOM", "GENERIC", "PLUGIN", "VENDOR"}
        for label, names in (
            ("spec", set(spec_kinds)),
            ("python", set(py_kinds)),
            ("c_header", set(c_macros)),
            ("c_enum", {lhs[len("LP_STEP_"):] for lhs, _ in c_enum}),
        ):
            with self.subTest(representation=label):
                self.assertFalse(names & forbidden)

    def test_01b_p8s2_op_type_members_alias_and_closed_set_parity(self) -> None:
        # H2 interface: 32 canonical OpTypes + SOFTMAX alias = 33 __members__.
        spec_members = list(self.spec["enums"]["op_type"].items())
        self.assertEqual(len(spec_members), 32)
        self.assertEqual(len({code for _, code in spec_members}), 32)
        self.assertEqual(self.spec["enum_aliases"], {"op_type": {"SOFTMAX": "SOFTMAX_FP32"}})
        members = list(OpType.__members__.items())
        self.assertEqual(len(members), 33)
        self.assertEqual(len(list(OpType)), 32)
        self.assertEqual(len({int(m.value) for m in OpType}), 32)
        self.assertIs(OpType.SOFTMAX, OpType.SOFTMAX_FP32)
        self.assertEqual(members, list(plan_gen.LP_OP_TYPE_MEMBERS.items()))
        self.assertEqual(spec_members, list(plan_gen.LP_OP_TYPE_CODES.items()))
        self.assertEqual(plan_gen.LP_OP_TYPE_ALIASES, {"SOFTMAX": "SOFTMAX_FP32"})
        alias_index = [name for name, _ in members].index("SOFTMAX")
        self.assertEqual([name for name, _ in members][alias_index - 1], "SOFTMAX_FP32")
        canonical_names = [m.name for m in OpType]
        self.assertEqual(canonical_names, [name for name, _ in spec_members])
        self.assertEqual(len(canonical_names), 32)
        for name, code in spec_members:
            self.assertEqual(int(OpType[name]), code)
            self.assertEqual(getattr(plan_gen, f"LP_OP_TYPE_{name}"), code)
        self.assertEqual(plan_gen.LP_OP_TYPE_SOFTMAX, plan_gen.LP_OP_TYPE_SOFTMAX_FP32)
        self.assertEqual(int(OpType.SOFTMAX), 0x18)

        # Coverage map is keyed by the 32 canonical OpTypes only (no alias/extra/missing entry).
        self.assertEqual(len(OPTYPE_STEP_KINDS), 32)
        self.assertNotIn("SOFTMAX", OPTYPE_STEP_KINDS)
        self.assertEqual(set(OPTYPE_STEP_KINDS), set(canonical_names))

    def test_02_validate_plan_and_parse_accept_all_nine_and_reject_unknown_deterministically(self) -> None:
        # All nine closed kinds are accepted by both in-memory validation and v6 package parsing.
        steps = tuple(
            ps.Step(
                kind=int(ps.StepKind[name]),
                engine_id=int(ps.EngineId.SYNC if name == "SYNC_RANGE" else ps.EngineId.TILE),
                flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
                payload_kind=int(ps.PayloadKind.NONE),
            )
            for name in EXPECTED_STEP_KINDS
        )
        plan = ps.Plan(steps=steps)
        ps.validate_plan(plan)
        pkg = ps.build_v6_package(plan)
        parsed = ps.parse_v6_package(pkg)
        self.assertEqual([int(s.kind) for s in parsed.steps], list(range(9)))
        self.assertEqual([ps.StepKind(int(s.kind)).name for s in parsed.steps], list(EXPECTED_STEP_KINDS))

        # Unknown step kinds (immediately after closed enum and out-of-range u8) are rejected
        # with BAD_PLAN by validate_plan, parse_v6_package, and not skipped/partially accepted.
        for unknown in (9, 10, 42, 255):
            with self.subTest(unknown_kind=unknown):
                bad_step = ps.Step(
                    kind=unknown,
                    engine_id=int(ps.EngineId.TILE),
                    flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
                    payload_kind=int(ps.PayloadKind.NONE),
                )
                bad_plan = ps.Plan(steps=(bad_step,))
                errors: list[ps.PlanValidationError] = []
                for _ in range(2):
                    with self.assertRaises(ps.PlanValidationError) as ctx:
                        ps.validate_plan(bad_plan)
                    errors.append(ctx.exception)
                self.assertEqual(errors[0].code, ps.LP_ERR_BAD_PLAN)
                self.assertEqual(errors[0].details.get("step"), 0)
                self.assertEqual(errors[0].details.get("kind"), unknown)
                self.assertEqual((errors[0].code, errors[0].details), (errors[1].code, errors[1].details))
                self.assertIn("unknown kind", errors[0].message)

                # Wire package parse path: build_v6_package only serializes; parser must reject
                # unknown kind deterministically before accepting the plan.
                bad_pkg = ps.build_v6_package(bad_plan)
                parse_errors: list[ps.PlanValidationError] = []
                for _ in range(2):
                    with self.assertRaises(ps.PlanValidationError) as ctx:
                        ps.parse_v6_package(bad_pkg)
                    parse_errors.append(ctx.exception)
                self.assertEqual(parse_errors[0].code, ps.LP_ERR_BAD_PLAN)
                self.assertEqual(parse_errors[0].details.get("step"), 0)
                self.assertEqual(parse_errors[0].details.get("kind"), unknown)
                self.assertEqual(
                    (parse_errors[0].code, parse_errors[0].details),
                    (parse_errors[1].code, parse_errors[1].details),
                )
                self.assertIn("unknown kind", parse_errors[0].message)

        # Negative kind is rejected by the packer's u8 field validation (not representable on wire).
        with self.assertRaises(ValueError):
            ps.build_v6_package(ps.Plan(steps=(ps.Step(kind=-1, flags=int(ps.STEP_FLAG_EXPLICIT_DEPS)),)))
        # Sanity: a valid one-step package still parses; rejection above was not blanket failure.
        valid_pkg = ps.build_v6_package(ps.Plan(steps=(ps.Step(
            kind=int(ps.StepKind.COMPUTE_CPU),
            engine_id=int(ps.EngineId.CPU),
            flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
        ),)))
        parsed_one = ps.parse_v6_package(valid_pkg)
        self.assertEqual(len(parsed_one.steps), 1)
        self.assertEqual(parsed_one.steps[0].kind, int(ps.StepKind.COMPUTE_CPU))


class TestStepKindCoverageMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = get_matrix_catalog()
        missing_required = [name for name in _REQUIRED_MODELS if name not in cls.catalog]
        if missing_required:
            raise AssertionError(f"required catalog models missing: {missing_required}")
        if len(cls.catalog) < 30:
            raise AssertionError(f"unexpectedly small matrix catalog: {len(cls.catalog)} rows")
        # Build every proxy once and collect node op types. Builders are deterministic and
        # intentionally compact; failing to build a model must fail (never silently skip).
        cls.models = {}
        for name, model in cls.catalog.items():
            proto = model.build_fn()
            if not isinstance(proto, onnx.ModelProto):
                raise AssertionError(f"catalog builder for {name} did not return onnx.ModelProto")
            ops = sorted({str(node.op_type) for node in proto.graph.node})
            if not ops:
                raise AssertionError(f"catalog model {name} has no ONNX nodes")
            cls.models[name] = (model, proto, ops)
        # Compile the required high-value proxies through the real v6 compiler once. These
        # emitted packages/plans are the primary step-kind evidence below (never skipped).
        cls.required_compiled = {}
        for name in _REQUIRED_MODELS:
            model = cls.catalog[name]
            cls.required_compiled[name] = compile_onnx_to_package(
                model.build_fn(), hw_config=_mini_model_config(model),
            )

    def test_03_onnx_op_coverage_all_catalog_rows(self) -> None:
        # Explicit mapping tables themselves must only reference existing closed step kinds.
        for op_type, kinds in OPTYPE_STEP_KINDS.items():
            with self.subTest(table="optype", op_type=op_type):
                self.assertTrue(kinds, f"empty step-kind mapping for OpType {op_type}")
                self.assertTrue(kinds <= _CLOSED_KINDS, f"unknown step kind in OpType {op_type}: {kinds - _CLOSED_KINDS}")
        for onnx_op, kinds in ONNX_OP_STEP_KINDS.items():
            with self.subTest(table="onnx", onnx_op=onnx_op):
                self.assertTrue(kinds, f"empty step-kind mapping for ONNX op {onnx_op}")
                self.assertTrue(kinds <= _CLOSED_KINDS, f"unknown step kind in ONNX op {onnx_op}: {kinds - _CLOSED_KINDS}")

        all_onnx_ops: set[str] = set()
        summary: list[str] = []
        for name in self.catalog:
            model, proto, onnx_ops = self.models[name]
            all_onnx_ops.update(onnx_ops)
            model_kinds: set[str] = set()
            for onnx_op in onnx_ops:
                with self.subTest(model=name, onnx_op=onnx_op):
                    self.assertIn(
                        onnx_op,
                        ONNX_OP_STEP_KINDS,
                        f"{name} uses unmapped ONNX op {onnx_op!r}; cannot express as closed step kinds",
                    )
                    kinds = ONNX_OP_STEP_KINDS[onnx_op]
                    self.assertTrue(kinds)
                    self.assertTrue(kinds <= _CLOSED_KINDS)
                    model_kinds.update(kinds)
            summary.append(f"{name}: onnx_ops={len(onnx_ops)} candidate_step_kinds={sorted(model_kinds)}")

        # Ensure the coverage is substantive: the matrix exercised the major families.
        self.assertEqual(len(all_onnx_ops), len(set(all_onnx_ops)))
        required_ops = {
            "Conv", "Gemm", "MatMul", "MatMulNBits", "Add", "Mul",
            "LayerNormalization", "RMSNormalization", "Softmax", "Transpose",
            "Resize", "Concat", "Slice", "Gather", "MaxPool", "AveragePool",
            "GlobalAveragePool", "Relu", "Sigmoid", "HardSwish", "Gelu",
        }
        self.assertTrue(
            required_ops <= all_onnx_ops,
            f"catalog coverage missing expected op families: {sorted(required_ops - all_onnx_ops)}",
        )
        self.assertEqual(len(summary), len(self.catalog))
        self.assertTrue(all(line.strip() for line in summary))

    def test_04_ir_and_lowered_optypes_cover_all_catalog_models(self) -> None:
        all_ir_ops: set[str] = set()
        all_lowered_ops: set[str] = set()
        for name in self.catalog:
            model, proto, onnx_ops = self.models[name]
            graph_ir = extract_onnx_qdq_graph(proto)
            ir_ops = sorted({OpType(int(layer.op_type)).name for layer in graph_ir.layers})
            all_ir_ops.update(ir_ops)

            allowed_ir_ops: set[str] = set()
            for onnx_op in onnx_ops:
                self.assertIn(onnx_op, ONNX_OP_TO_OPTYPES, f"missing ONNX->IR map for {onnx_op}")
                allowed_ir_ops.update(ONNX_OP_TO_OPTYPES[onnx_op])

            for ir_op in ir_ops:
                with self.subTest(model=name, ir_op=ir_op):
                    self.assertIn(
                        ir_op,
                        OPTYPE_STEP_KINDS,
                        f"{name} IR op {ir_op} lacks closed step-kind mapping",
                    )
                    self.assertIn(
                        ir_op,
                        allowed_ir_ops,
                        f"{name} IR op {ir_op} is not explained by its ONNX ops {onnx_ops}",
                    )
                    kinds = OPTYPE_STEP_KINDS[ir_op]
                    self.assertTrue(kinds)
                    self.assertTrue(kinds <= _CLOSED_KINDS)
                    capability = capmod.operator_capability(OpType[ir_op])
                    if not capability.hw_capable:
                        self.assertNotIn("COMPUTE_HW", kinds, f"non-HW IR op {ir_op} mapped to COMPUTE_HW")
                        self.assertIn("COMPUTE_CPU", kinds, f"non-HW IR op {ir_op} lacks COMPUTE_CPU path")

            # Lower with the model's declared feature mask and verify allowed step path per layer
            # (the real emitted v6 Plan step kind/engine/payload mapping for required models is
            # compiled and asserted independently in test_06 below).
            lowered = lower_graph_ir(graph_ir, hw_config=_mini_model_config(model))
            self.assertGreater(len(lowered.layer_descs), 0, name)
            for layer_idx, desc in enumerate(lowered.layer_descs):
                op = OpType(int(desc.op_type))
                op_name = op.name
                all_lowered_ops.add(op_name)
                flags = LayerFlags(int(desc.flags))
                capability = capmod.operator_capability(op)
                with self.subTest(model=name, layer=layer_idx, op_type=op_name):
                    self.assertIn(op_name, OPTYPE_STEP_KINDS)
                    kinds = OPTYPE_STEP_KINDS[op_name]
                    self.assertTrue(kinds <= _CLOSED_KINDS)
                    if capability.hw_capable:
                        self.assertIn("COMPUTE_HW", kinds)
                    else:
                        self.assertNotIn("COMPUTE_HW", kinds)
                        self.assertIn("COMPUTE_CPU", kinds)
                    if capability.category is capmod.OperatorCategory.CPU_ONLY:
                        self.assertIn("COMPUTE_CPU", kinds)
                        self.assertNotIn("COMPUTE_HW", kinds)
                        if op in (OpType.QUANTIZE_INPUT, OpType.DEQUANTIZE_OUTPUT):
                            self.assertTrue(kinds <= {"COMPUTE_CPU", "QUANTIZE", "DEQUANTIZE"})
                        else:
                            self.assertEqual(kinds, _CPU_ONLY)
                    is_hw = bool(flags & LayerFlags.HW_ACCELERATED)
                    selected = _expected_emitted_kind(op_name, is_hw)
                    self.assertIn(selected, kinds, f"{name} layer {layer_idx} ({op_name}) selected {selected}")
                    if selected == "COMPUTE_HW":
                        self.assertTrue(capability.hw_capable, f"{name} {op_name} hardware path is not capable")

        # The full catalog must exercise hardware compute, CPU-only layout glue, and layout step
        # kinds; provably identity reshape views fold out of the lowered plan (the closed
        # FLATTEN_RESHAPE -> COPY_STRIDED mapping remains asserted below and exercised by the
        # real layout-transform negative coverage).
        self.assertIn("CONV2D", all_lowered_ops)
        self.assertIn("GEMM", all_lowered_ops)
        self.assertIn("TRANSPOSE_2D", all_lowered_ops)
        self.assertNotIn("FLATTEN_RESHAPE", all_lowered_ops)
        used_kinds = set().union(*(OPTYPE_STEP_KINDS[op] for op in all_lowered_ops))
        self.assertIn("COMPUTE_HW", used_kinds)
        self.assertIn("COMPUTE_CPU", used_kinds)
        self.assertIn("TRANSPOSE", used_kinds)
        self.assertIn("COPY_STRIDED", used_kinds)
        self.assertIn("COMPACT_ROWS", used_kinds)
        self.assertIn("PAD_TAIL", used_kinds)

        # Required high-value models all exercised in the full loop and mapped.
        for required in _REQUIRED_MODELS:
            model, proto, onnx_ops = self.models[required]
            graph_ir = extract_onnx_qdq_graph(proto)
            self.assertGreater(len(graph_ir.layers), 0, required)

    def test_05_all_closed_optypes_and_cpu_only_semantics_are_mapped(self) -> None:
        all_optypes = {op.name for op in OpType}
        self.assertEqual(set(OPTYPE_STEP_KINDS), all_optypes)
        capabilities = capmod.OPERATOR_CAPABILITIES
        self.assertEqual({op.name for op in capabilities}, all_optypes)
        self.assertEqual(set(ONNX_OP_STEP_KINDS), set(ONNX_OP_TO_OPTYPES))
        # Every IR OpType referenced by an ONNX mapping must itself be mapped.
        for onnx_op, optypes in ONNX_OP_TO_OPTYPES.items():
            with self.subTest(onnx_op=onnx_op):
                self.assertTrue(optypes)
                self.assertTrue(optypes <= all_optypes, f"{onnx_op} maps unknown OpType {optypes - all_optypes}")

        for op in OpType:
            capability = capabilities[op]
            kinds = OPTYPE_STEP_KINDS[op.name]
            with self.subTest(op_type=op.name, category=capability.category.value, hw_capable=capability.hw_capable):
                self.assertTrue(kinds <= _CLOSED_KINDS)
                if capability.cpu_only:
                    self.assertNotIn("COMPUTE_HW", kinds)
                    self.assertIn("COMPUTE_CPU", kinds)
                if capability.category is capmod.OperatorCategory.CPU_ONLY:
                    self.assertIn("COMPUTE_CPU", kinds)
                    self.assertNotIn("COMPUTE_HW", kinds)
                    if op in (OpType.QUANTIZE_INPUT, OpType.DEQUANTIZE_OUTPUT):
                        self.assertTrue(kinds <= {"COMPUTE_CPU", "QUANTIZE", "DEQUANTIZE"})
                    else:
                        self.assertEqual(kinds, _CPU_ONLY)
                if capability.hw_capable:
                    self.assertIn("COMPUTE_HW", kinds)
                else:
                    self.assertFalse("COMPUTE_HW" in kinds, f"{op.name} not HW capable")

        # Explicit layout/transform OpTypes map to their dedicated closed step kinds.
        self.assertIn("TRANSPOSE", OPTYPE_STEP_KINDS["TRANSPOSE_2D"])
        self.assertIn("PAD_TAIL", OPTYPE_STEP_KINDS["PAD"])
        self.assertIn("QUANTIZE", OPTYPE_STEP_KINDS["QUANTIZE_INPUT"])
        self.assertIn("DEQUANTIZE", OPTYPE_STEP_KINDS["DEQUANTIZE_OUTPUT"])
        self.assertTrue(OPTYPE_STEP_KINDS["FLATTEN_RESHAPE"] & {"COPY_STRIDED", "COMPACT_ROWS"})
        self.assertTrue(OPTYPE_STEP_KINDS["CONCAT"] & {"COPY_STRIDED", "COMPACT_ROWS"})
        self.assertIn("COPY_STRIDED", OPTYPE_STEP_KINDS["RESIZE_NEAREST"])

        # Closed enum has no unused/unknown step kind: every kind is reachable via operator
        # mappings, layout transforms, or explicit range synchronization (SYNC_RANGE).
        mapped_kinds = set().union(*OPTYPE_STEP_KINDS.values())
        self.assertEqual(mapped_kinds | {"SYNC_RANGE"}, _CLOSED_KINDS)
        self.assertNotIn("SYNC_RANGE", mapped_kinds)  # sync is a plan step, not an operator math kind

    def test_06_required_models_emit_closed_v6_plan_steps_and_payload_refs(self) -> None:
        closed_kind_ids = {int(k): n for n, k in EXPECTED_STEP_KINDS.items()}
        closed_payload_ids = {int(m.value): m.name for m in ps.PayloadKind}
        closed_engine_ids = {int(e.value): e.name for e in ps.EngineId}
        self.assertEqual(set(closed_kind_ids.values()), _CLOSED_KINDS)
        self.assertEqual(set(closed_payload_ids.values()), {"NONE", "GEMM"})

        all_kinds: set[str] = set()
        all_engines: set[str] = set()
        all_payloads: set[str] = set()
        all_ops: set[str] = set()

        for name in _REQUIRED_MODELS:
            compiled = self.required_compiled[name]
            plan = compiled.plan
            parsed = compiled.parsed_package
            layout = compiled.normalized_layout
            self.assertIsNotNone(plan, name)
            self.assertIsNotNone(parsed, name)
            self.assertIsNotNone(layout, name)
            self.assertEqual(int(parsed.header.abi_version), 6, name)
            self.assertEqual(int(compiled.header.abi_version), 6, name)
            self.assertEqual(int(parsed.required_features) & ~int(
                _mini_model_config(self.catalog[name]).feature_mask
            ), 0, name)

            plan_steps = tuple(plan.steps)
            parsed_steps = tuple(parsed.steps)
            norm_steps = tuple(layout.steps)
            self.assertEqual(len(plan_steps), len(parsed_steps), name)
            self.assertGreater(len(norm_steps), 0, name)
            self.assertEqual(len(norm_steps), len(compiled.lowered.layer_descs), name)
            self.assertGreaterEqual(len(plan_steps), len(norm_steps), name)

            # Contract allows an optional final SYNC_RANGE (NOP) step only.
            for extra_idx in range(len(norm_steps), len(plan_steps)):
                extra = plan_steps[extra_idx]
                with self.subTest(model=name, extra_step=extra_idx):
                    self.assertEqual(
                        int(extra.kind), int(ps.StepKind.SYNC_RANGE),
                        f"{name} extra plan step is not SYNC_RANGE",
                    )
                    self.assertEqual(
                        int(extra.payload_kind), int(ps.PayloadKind.NONE),
                        f"{name} SYNC_RANGE payload_kind must be NONE",
                    )
                    self.assertEqual(int(extra.payload_size), 128)
                    self.assertFalse(extra.tile_loop.active)
                    self.assertEqual(int(extra.template_size), 0)
                    # Trailing OpRecord payload reference must stay in CONSTANTS bounds.
                    self.assertEqual(
                        int(extra.payload_offset),
                        int(layout.constants_header.op_records_offset) + extra_idx * 128,
                    )

            constants = bytes(parsed.constants)
            chdr = layout.constants_header
            templates_len = len(parsed.templates)
            tensor_count = len(parsed.tensors)
            model_kinds: set[str] = set()
            model_engines: set[str] = set()
            model_payloads: set[str] = set()
            model_ops: set[str] = set()

            for idx, (nstep, pstep, wstep) in enumerate(
                zip(norm_steps, plan_steps, parsed_steps)
            ):
                # In-memory emitted Plan must survive wire serialization/parse identically.
                self.assertEqual(
                    (
                        int(pstep.kind), int(pstep.engine_id), int(pstep.payload_kind),
                        int(pstep.payload_offset), int(pstep.payload_size),
                    ),
                    (
                        int(wstep.kind), int(wstep.engine_id), int(wstep.payload_kind),
                        int(wstep.payload_offset), int(wstep.payload_size),
                    ),
                    f"{name} step {idx} Plan/wire field mismatch",
                )
                kind_id = int(pstep.kind)
                engine_id = int(pstep.engine_id)
                payload_id = int(pstep.payload_kind)
                op_name = OpType(int(nstep.op_type)).name
                with self.subTest(model=name, step=idx, op_type=op_name):
                    # Closed sets: no new step kind / payload kind / engine id accepted.
                    self.assertIn(kind_id, closed_kind_ids)
                    kind_name = closed_kind_ids[kind_id]
                    self.assertIn(kind_name, _CLOSED_KINDS)
                    self.assertIn(payload_id, closed_payload_ids)
                    payload_name = closed_payload_ids[payload_id]
                    self.assertIn(engine_id, closed_engine_ids)
                    engine_name = closed_engine_ids[engine_id]

                    # Emitted Plan step matches normalized classification and lowered flags.
                    self.assertEqual(kind_id, int(nstep.step_kind))
                    self.assertEqual(engine_id, int(nstep.engine_id))
                    self.assertEqual(payload_id, int(nstep.payload_kind))
                    self.assertIn(op_name, OPTYPE_STEP_KINDS)
                    allowed_kinds = OPTYPE_STEP_KINDS[op_name]
                    self.assertTrue(allowed_kinds <= _CLOSED_KINDS)
                    self.assertIn(
                        kind_name, allowed_kinds,
                        f"{name} step {idx} ({op_name}) emitted disallowed kind {kind_name}",
                    )
                    flags = int(nstep.layer_desc.flags)
                    is_hw = bool(flags & int(LayerFlags.HW_ACCELERATED))
                    capability = capmod.operator_capability(OpType[op_name])
                    expected_kind = _expected_emitted_kind(op_name, is_hw)
                    self.assertEqual(
                        kind_name, expected_kind,
                        f"{name} step {idx} ({op_name}) kind {kind_name} != expected {expected_kind}",
                    )
                    if is_hw:
                        self.assertTrue(
                            capability.hw_capable,
                            f"{name} step {idx} ({op_name}) HW path is not hw_capable",
                        )
                        self.assertIn(op_name, _HW_ENGINE_BY_OPTYPE)
                        expected_engine = _HW_ENGINE_BY_OPTYPE[op_name]
                    else:
                        expected_engine = "CPU"
                        self.assertNotEqual(kind_name, "COMPUTE_HW")
                    self.assertEqual(
                        engine_name, expected_engine,
                        f"{name} step {idx} ({op_name}) engine {engine_name} != {expected_engine}",
                    )
                    if capability.category is capmod.OperatorCategory.CPU_ONLY:
                        self.assertNotEqual(kind_name, "COMPUTE_HW")

                    # Payload references must be valid in v6 CONSTANTS / LCP2 / OpRecords.
                    off = int(pstep.payload_offset)
                    size = int(pstep.payload_size)
                    self.assertGreaterEqual(off, 0)
                    self.assertLessEqual(off + size, len(constants))
                    self.assertEqual(int(nstep.payload_span.byte_offset), off)
                    self.assertGreaterEqual(int(nstep.payload_span.byte_len), size)
                    if payload_name == "GEMM":
                        self.assertEqual(kind_name, "COMPUTE_HW")
                        self.assertEqual(op_name, "GEMM")
                        self.assertFalse(bool(flags & int(LayerFlags.FUSED_LUT)))
                        self.assertEqual(size, 32)
                        self.assertEqual(off % 64, 0)
                        cp = ps.ComputePayload.unpack(constants[off:off + 32])
                        self.assertEqual(cp.params_size, 128)
                        self.assertEqual(cp.params_offset, off + 32)
                        self.assertLessEqual(cp.params_offset + cp.params_size, len(constants))
                        self.assertEqual((cp.reserved0, cp.reserved1), (0, 0))
                        for ref_name in (
                            "input_tensor", "input2_tensor", "weight_tensor",
                            "output_tensor", "epilogue_tensor", "lut_tensor",
                        ):
                            ref = int(getattr(cp, ref_name))
                            self.assertTrue(
                                ref == int(ps.GEMM_TENSOR_REF_NONE) or ref < tensor_count,
                                f"{name} step {idx} {ref_name}={ref} invalid",
                            )
                        self.assertNotEqual(cp.input_tensor, int(ps.GEMM_TENSOR_REF_NONE))
                        self.assertNotEqual(cp.weight_tensor, int(ps.GEMM_TENSOR_REF_NONE))
                        self.assertNotEqual(cp.output_tensor, int(ps.GEMM_TENSOR_REF_NONE))
                        self.assertNotEqual(cp.epilogue_tensor, int(ps.GEMM_TENSOR_REF_NONE))
                    else:
                        self.assertEqual(payload_name, "NONE")
                        self.assertEqual(size, 128)
                        self.assertEqual(off, int(chdr.op_records_offset) + idx * 128)

                    # Tile loop/template contract: active only on COMPUTE_HW steps.
                    if kind_name == "COMPUTE_HW":
                        self.assertTrue(pstep.tile_loop.active)
                        self.assertEqual(int(pstep.tile_loop.pipe_depth), 0)
                        self.assertGreater(int(pstep.tile_loop.tile_count), 0)
                        self.assertGreater(int(pstep.template_size), 0)
                        self.assertEqual(int(pstep.template_size) % 64, 0)
                        self.assertEqual(
                            int(pstep.tile_loop.tile_count) * 64,
                            int(pstep.template_size),
                        )
                        self.assertEqual(int(pstep.template_offset) % 64, 0)
                        self.assertLessEqual(
                            int(pstep.template_offset) + int(pstep.template_size),
                            templates_len,
                        )
                        self.assertTrue(any(
                            int(stage.engine_id) == int(ps.EngineId.TILE)
                            and int(stage.lag) == 0
                            for stage in pstep.tile_loop.stages
                        ))
                    else:
                        self.assertFalse(pstep.tile_loop.active)
                        self.assertEqual(int(pstep.template_size), 0)

                    model_kinds.add(kind_name)
                    model_engines.add(engine_name)
                    model_payloads.add(payload_name)
                    model_ops.add(op_name)

            with self.subTest(model=name, summary=True):
                self.assertIn("COMPUTE_HW", model_kinds)
                self.assertTrue(
                    _REQUIRED_MODEL_EXPECTED_OPS[name] <= model_ops,
                    f"{name} missing expected emitted ops: "
                    f"{sorted(_REQUIRED_MODEL_EXPECTED_OPS[name] - model_ops)}",
                )
                self.assertTrue(
                    _REQUIRED_MODEL_EXPECTED_ENGINES[name] <= model_engines,
                    f"{name} missing expected engines: "
                    f"{sorted(_REQUIRED_MODEL_EXPECTED_ENGINES[name] - model_engines)}",
                )
                self.assertTrue(model_kinds <= _CLOSED_KINDS)
                self.assertTrue(model_payloads <= {"NONE", "GEMM"})
                self.assertTrue(model_engines <= set(closed_engine_ids.values()))
                # Models with CPU layout glue must emit its closed layout kind.
                if any(
                    not bool(int(s.layer_desc.flags) & int(LayerFlags.HW_ACCELERATED))
                    for s in norm_steps
                ):
                    self.assertIn("COPY_STRIDED", model_kinds)

            all_kinds |= model_kinds
            all_engines |= model_engines
            all_payloads |= model_payloads
            all_ops |= model_ops

        # Required high-value models fold identity reshape views to pure-HW segments while still
        # exercising the closed HW engine/payload mapping variety.
        self.assertIn("COMPUTE_HW", all_kinds)
        self.assertEqual(all_kinds, {"COMPUTE_HW"})
        self.assertTrue(all_kinds <= _CLOSED_KINDS)
        self.assertEqual(all_payloads, {"NONE", "GEMM"})
        self.assertTrue({
            "TILE", "DMA2D", "NORM_REDUCE", "POINTWISE", "TRANSPOSE",
        } <= all_engines)
        self.assertTrue(all_engines <= set(closed_engine_ids.values()))
        self.assertIn("CONV2D", all_ops)
        self.assertIn("GEMM", all_ops)
        self.assertIn("BATCHED_MATMUL", all_ops)
        self.assertIn("LAYERNORM", all_ops)
        self.assertIn("MAXPOOL2D", all_ops)
        self.assertIn("CONCAT", all_ops)
        self.assertIn("RESIZE_NEAREST", all_ops)

        # All nine closed kinds remain expressible/validated end-to-end even when the current
        # real plans do not emit the optional final SYNC_RANGE or CPU-only layout steps.
        composite = [
            "COMPUTE_HW", "COMPUTE_CPU", "COPY_STRIDED", "PAD_TAIL", "TRANSPOSE",
            "COMPACT_ROWS", "QUANTIZE", "DEQUANTIZE", "SYNC_RANGE",
        ]
        self.assertEqual(set(composite), _CLOSED_KINDS)
        steps = tuple(
            ps.Step(
                kind=int(ps.StepKind[kind]),
                engine_id=int(
                    ps.EngineId.SYNC if kind == "SYNC_RANGE" else ps.EngineId.TILE
                ),
                flags=int(ps.STEP_FLAG_EXPLICIT_DEPS),
                payload_kind=int(ps.PayloadKind.NONE),
            )
            for kind in composite
        )
        ps.validate_plan(ps.Plan(steps=steps))
        parsed_all = ps.parse_v6_package(ps.build_v6_package(ps.Plan(steps=steps)))
        self.assertEqual(
            [ps.StepKind(int(s.kind)).name for s in parsed_all.steps],
            composite,
        )

if __name__ == "__main__":
    unittest.main()
