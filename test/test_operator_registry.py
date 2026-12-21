#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""P8.S7 operator metadata registry parity, tamper, and negative tests.

Covers the single-source operator registry contract (``spec/ops.json`` +
``spec/plan_contract.json`` + 9 generated artifacts + thin ``compiler/operators.py``):

* P8.S2 interface segment: independent 32 canonical codes, 33 ``OpType`` members,
  ``SOFTMAX -> SOFTMAX_FP32`` alias identity, generated Python/C exports, strict
  C99 probe, and duplicate-code/unknown-alias/alias-conflict generator negatives.
* spec <-> generated Python/C tables <-> ``OpType``/aliases <-> 32
  ``OperatorCapability``/86 ``OnnxOpCapability`` fields <-> ONNX roles/dispatch/
  exception/nonlinear/static-const <-> diagnostic groups <-> liveness 256-code
  identity (independent legacy family map) <-> frontend ``_NODE_DISPATCH`` 85 keys
  <-> frozen P3 CPU fallback surface (parsed C files + hashes) <-> 7 explicit hand
  policy sets <-> model-matrix 27 catalogue ops + step-kind maps <-> validator
  known-op all-256 behavior.
* synthetic negative/tamper fixtures against the shared
  ``check_layers.collect_operator_registry_parity_findings()`` scanner and
  ``ownership_metrics.py --stage P8.S7`` activation.

No RTL or board access is used; artifacts go under ``build/``.
"""

from __future__ import annotations

import ast
import copy
from collections import Counter
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import (  # noqa: E402
    HWFeature,
    HardwareConfig,
    OpType,
    get_build_dir,
)
from litenpu.compiler import capabilities  # noqa: E402
from litenpu.compiler import compiler_diagnostics  # noqa: E402
from litenpu.compiler import operators  # noqa: E402
from litenpu.compiler import _op_registry_gen as reg  # noqa: E402
from litenpu.compiler import _plan_contract_gen as plan_gen  # noqa: E402
from litenpu.compiler import plan_builder as pb  # noqa: E402
from litenpu.compiler import plan_payload as pp  # noqa: E402
from litenpu.compiler import plan_schema as ps  # noqa: E402
from litenpu.compiler.frontend_onnx import _NODE_DISPATCH  # noqa: E402
from litenpu.compiler.onnx_frontend import (  # noqa: E402
    _NONLINEAR_OPS as FRONTEND_NONLINEAR_OPS,
    _STATIC_CONST_OPS as FRONTEND_STATIC_CONST_OPS,
)
from litenpu.compiler.onnx_frontend import utils as frontend_utils  # noqa: E402
from litenpu.compiler.passes import (  # noqa: E402
    entry_binding,
    fallback_diagnostics,
    pad_elimination,
)
from test.harness.validator_sources import _validator_sources  # noqa: E402
from test.model_matrix.catalog import get_matrix_catalog  # noqa: E402
from tools import check_layers as cl  # noqa: E402
from tools import gen_contracts as gc  # noqa: E402


_SPEC = json.loads((_REPO_ROOT / "spec" / "ops.json").read_text(encoding="utf-8"))
_PLAN_SPEC = json.loads((_REPO_ROOT / "spec" / "plan_contract.json").read_text(encoding="utf-8"))

# Independent literals (not read from common/compiler) for non-tautological parity checks.
_P8S2_CANONICAL = (
    ("NOP", 0),
    ("GEMM", 1),
    ("CONV2D", 2),
    ("DEPTHWISE_CONV2D", 3),
    ("CONV_TRANSPOSE2D", 4),
    ("BATCHED_MATMUL", 5),
    ("QUANTIZE_INPUT", 16),
    ("DEQUANTIZE_OUTPUT", 17),
    ("MAXPOOL2D", 18),
    ("AVGPOOL2D", 19),
    ("GLOBAL_AVGPOOL2D", 20),
    ("FLATTEN_RESHAPE", 21),
    ("ELEMWISE_ADD", 22),
    ("ARGMAX", 23),
    ("SOFTMAX_FP32", 24),
    ("ELEMWISE_MUL", 25),
    ("LUT_ACT", 26),
    ("CONCAT", 27),
    ("SLICE", 28),
    ("RESIZE_NEAREST", 29),
    ("PAD", 30),
    ("TRANSPOSE_2D", 31),
    ("LAYERNORM", 32),
    ("RMSNORM", 33),
    ("GATHER", 34),
    ("GLOBAL_MAXPOOL2D", 35),
    ("RESIZE_BILINEAR", 36),
    ("DEPTH_TO_SPACE", 37),
    ("GROUPNORM", 38),
    ("REDUCE_OP", 39),
    ("WHERE_SELECT", 40),
    ("PRELU", 41),
)
_P8S2_ALIASES = {"SOFTMAX": "SOFTMAX_FP32"}
_P8S2_MEMBERS = (
    ("NOP", 0), ("GEMM", 1), ("CONV2D", 2), ("DEPTHWISE_CONV2D", 3),
    ("CONV_TRANSPOSE2D", 4), ("BATCHED_MATMUL", 5), ("QUANTIZE_INPUT", 16),
    ("DEQUANTIZE_OUTPUT", 17), ("MAXPOOL2D", 18), ("AVGPOOL2D", 19),
    ("GLOBAL_AVGPOOL2D", 20), ("FLATTEN_RESHAPE", 21), ("ELEMWISE_ADD", 22),
    ("ARGMAX", 23), ("SOFTMAX_FP32", 24), ("SOFTMAX", 24),
    ("ELEMWISE_MUL", 25), ("LUT_ACT", 26), ("CONCAT", 27), ("SLICE", 28),
    ("RESIZE_NEAREST", 29), ("PAD", 30), ("TRANSPOSE_2D", 31),
    ("LAYERNORM", 32), ("RMSNORM", 33), ("GATHER", 34),
    ("GLOBAL_MAXPOOL2D", 35), ("RESIZE_BILINEAR", 36),
    ("DEPTH_TO_SPACE", 37), ("GROUPNORM", 38), ("REDUCE_OP", 39),
    ("WHERE_SELECT", 40), ("PRELU", 41),
)

# Independent legacy liveness-family table (the removed hand-written switch semantics).
_LEGACY_LIVENESS_FAMILY_BY_OP = {
    "NOP": "NONE",
    "GEMM": "GEMM_CONV",
    "CONV2D": "GEMM_CONV",
    "DEPTHWISE_CONV2D": "GEMM_CONV",
    "CONV_TRANSPOSE2D": "GEMM_CONV",
    "BATCHED_MATMUL": "GEMM_CONV",
    "QUANTIZE_INPUT": "DATA_MOVE",
    "DEQUANTIZE_OUTPUT": "DATA_MOVE",
    "MAXPOOL2D": "DATA_MOVE",
    "AVGPOOL2D": "DATA_MOVE",
    "GLOBAL_AVGPOOL2D": "DATA_MOVE",
    "FLATTEN_RESHAPE": "DATA_MOVE",
    "ELEMWISE_ADD": "POINTWISE",
    "ARGMAX": "POINTWISE",
    "SOFTMAX_FP32": "NORM",
    "ELEMWISE_MUL": "POINTWISE",
    "LUT_ACT": "POINTWISE",
    "CONCAT": "DATA_MOVE",
    "SLICE": "DATA_MOVE",
    "RESIZE_NEAREST": "DATA_MOVE",
    "PAD": "DATA_MOVE",
    "TRANSPOSE_2D": "TRANSPOSE",
    "LAYERNORM": "NORM",
    "RMSNORM": "NORM",
    "GATHER": "GATHER",
    "GLOBAL_MAXPOOL2D": "DATA_MOVE",
    "RESIZE_BILINEAR": "DATA_MOVE",
    "DEPTH_TO_SPACE": "DATA_MOVE",
    "GROUPNORM": "NORM",
    "REDUCE_OP": "DATA_MOVE",
    "WHERE_SELECT": "POINTWISE",
    "PRELU": "POINTWISE",
}
_LIVENESS_FAMILY_ORDER = (
    "NONE", "GEMM_CONV", "NORM", "POINTWISE", "TRANSPOSE", "GATHER",
    "DATA_MOVE", "CPU_FALLBACK", "LAYOUT", "SYNC", "UNKNOWN",
)

# Independent catalog ONNX operator set (27 ops exercised by test/model_matrix proxies).
_CATALOG_27_ONNX_OPS = frozenset({
    "Add", "AveragePool", "Concat", "Conv", "DequantizeLinear", "Flatten",
    "Gather", "Gelu", "Gemm", "GlobalAveragePool", "HardSwish", "Identity",
    "LayerNormalization", "MatMul", "MatMulNBits", "MaxPool", "Mul",
    "QuantizeLinear", "RMSNormalization", "Relu", "Reshape", "Resize",
    "Sigmoid", "Slice", "Softmax", "Transpose", "Unsqueeze",
})

_DISPATCH_EXCEPTION_NOTE = (
    "Folded by the ONNX frontend constant-expression prepass; "
    "not a node-dispatch operator."
)
_FROZEN_FILE_SHA256 = {
    "driver/common/litenpu_cpu_fallback.c":
        "8fbc8a2890f591ce742db95f34270e2f89e93baa4892417020724e4fb7f9099b",
    "driver/common/litenpu_cpu_fallback_ops.c":
        "53b6bc8b88ee55a76ccc3608cb2236a9b00f4a5233d38fe6883db6addcf228bf",
    "driver/common/litenpu_cpu_step.c":
        "2e1922a569653ec490104bd2056dc5eba9691e29d8ae1c7741b8fc72a8c834c8",
    "driver/common/litenpu_cpu_step_helpers.c":
        "6eb484a1e58e7f8d87302b353841304808a25d2877544414c0b6d62d76dc6269",
}
_FROZEN_FLAG_COUNTS = {
    "cf_exec_case": 30,
    "cs_build_desc_switch_case": 27,
    "cs_build_desc_token": 30,
    "cs_validate_case": 28,
    "cs_step_helpers_token": 6,
}

_WORK_DIR = Path(get_build_dir("refactor", "swstack2", "P8", "S7", "partC1"))


def _find_cc() -> list[str]:
    cc = os.environ.get("CC", "").strip()
    argv = shlex.split(cc) if cc else []
    if not argv:
        gcc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
        if not gcc:
            raise AssertionError("host C compiler is required (no silent skip)")
        argv = [gcc]
    elif shutil.which(argv[0]) is None:
        raise AssertionError(f"configured CC {argv[0]!r} not found")
    return argv


def _run_cmd(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd, cwd=str(_REPO_ROOT), capture_output=True, text=True,
        timeout=kwargs.pop("timeout", 120), check=False, **kwargs,
    )


def _frozen_token_to_canonical(token: str) -> str | None:
    prefix = "LITENPU_OP_"
    if not token.startswith(prefix):
        return None
    raw = token[len(prefix):]
    canonical = {name for name, _ in _P8S2_CANONICAL}
    if raw in canonical:
        return raw
    if raw in _P8S2_ALIASES:
        return _P8S2_ALIASES[raw]
    return None


def _copy_parity_fixture(root: Path) -> None:
    for rel in cl._OPERATOR_PARITY_REQUIRED_FILES:
        src = _REPO_ROOT / rel
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


class TestOperatorRegistryStaticParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gc = gc
        cls.gc.validate_plan_spec(_PLAN_SPEC)
        cls.gc.validate_ops_spec(_SPEC, _PLAN_SPEC)
        cls.canonical_names = tuple(name for name, _ in _P8S2_CANONICAL)
        cls.canonical_set = frozenset(cls.canonical_names)
        cls.op_by_name = {entry["name"]: entry for entry in _SPEC["ops"]}
        cls.onnx_by_name = {entry["op_name"]: entry for entry in _SPEC["onnx_ops"]}
        cls.onnx_names = frozenset(cls.onnx_by_name)

    # P8.S2 interface segment ---------------------------------------------------------------------
    def test_01_p8s2_optype_interface_generated_and_generator_negatives(self) -> None:
        self.assertEqual(list(_PLAN_SPEC["enums"]["op_type"].items()), list(_P8S2_CANONICAL))
        self.assertEqual(len(_PLAN_SPEC["enums"]["op_type"]), 32)
        self.assertEqual(len({code for _, code in _P8S2_CANONICAL}), 32)
        self.assertEqual(_PLAN_SPEC["enum_aliases"], {"op_type": dict(_P8S2_ALIASES)})
        self.assertEqual(_SPEC["aliases"], dict(_P8S2_ALIASES))

        members = list(OpType.__members__.items())
        self.assertEqual(len(members), 33)
        self.assertEqual(members, list(_P8S2_MEMBERS))
        self.assertEqual(len(list(OpType)), 32)
        self.assertEqual(len({int(m.value) for m in OpType}), 32)
        self.assertIs(OpType.SOFTMAX, OpType.SOFTMAX_FP32)
        self.assertIs(OpType["SOFTMAX"], OpType["SOFTMAX_FP32"])
        self.assertEqual(int(OpType.SOFTMAX), 0x18)
        self.assertEqual([m.name for m in OpType], list(self.canonical_names))
        for name, code in _P8S2_CANONICAL:
            self.assertEqual(int(OpType[name]), code)
            self.assertEqual(getattr(plan_gen, f"LP_OP_TYPE_{name}"), code)
        self.assertEqual(plan_gen.LP_OP_TYPE_SOFTMAX, plan_gen.LP_OP_TYPE_SOFTMAX_FP32)
        self.assertEqual(list(plan_gen.LP_OP_TYPE_CODES.items()), list(_P8S2_CANONICAL))
        self.assertEqual(plan_gen.LP_OP_TYPE_ALIASES, dict(_P8S2_ALIASES))
        self.assertEqual(list(plan_gen.LP_OP_TYPE_MEMBERS.items()), list(_P8S2_MEMBERS))
        op_attrs = {
            name for name in dir(plan_gen)
            if name.startswith("LP_OP_TYPE_")
            and name not in {"LP_OP_TYPE_CODES", "LP_OP_TYPE_ALIASES", "LP_OP_TYPE_MEMBERS"}
        }
        self.assertEqual(
            op_attrs,
            {f"LP_OP_TYPE_{name}" for name, _ in _P8S2_CANONICAL}
            | {"LP_OP_TYPE_SOFTMAX"},
        )

        gen_header = (
            _REPO_ROOT / "driver" / "include" / "internal"
            / "litenpu_plan_contract_gen.h"
        ).read_text(encoding="utf-8")
        c_ops: dict[str, str] = {}
        for line in gen_header.splitlines():
            parts = line.strip().split()
            if (
                len(parts) == 3
                and parts[0] == "#define"
                and parts[1].startswith("LP_OP_TYPE_")
            ):
                self.assertNotIn(parts[1], c_ops, f"duplicate {parts[1]}")
                c_ops[parts[1]] = parts[2]
        expected_c = {
            f"LP_OP_TYPE_{name}": f"{code}u" for name, code in _P8S2_CANONICAL
        }
        expected_c["LP_OP_TYPE_SOFTMAX"] = "LP_OP_TYPE_SOFTMAX_FP32"
        self.assertEqual(c_ops, expected_c)

        # Generator negative fixtures: duplicate code, unknown alias target, alias conflict.
        clean_text = (_REPO_ROOT / "spec" / "plan_contract.json").read_text(encoding="utf-8")
        base_plan = json.loads(clean_text)

        def mutate(fn):
            plan = copy.deepcopy(base_plan)
            fn(plan)
            return plan

        negatives = {
            "duplicate_code": (
                lambda p: p["enums"]["op_type"].__setitem__("PRELU", 0),
                "duplicate integer code",
            ),
            "unknown_alias_target": (
                lambda p: p["enum_aliases"]["op_type"].__setitem__(
                    "SOFTMAX", "NO_SUCH_OP"
                ),
                "targets unknown canonical member",
            ),
            "alias_conflict": (
                lambda p: p["enum_aliases"]["op_type"].__setitem__(
                    "GEMM", "SOFTMAX_FP32"
                ),
                "collides with canonical op_type member",
            ),
        }
        for label, (fn, message) in negatives.items():
            with self.subTest(case=label):
                bad = mutate(fn)
                with self.assertRaisesRegex(ValueError, message):
                    self.gc.validate_plan_spec(bad)
                with self.assertRaisesRegex(ValueError, message):
                    self.gc.render_contracts(
                        json.loads(
                            (_REPO_ROOT / "spec" / "capability_geometry.json").read_text(
                                encoding="utf-8"
                            )
                        ),
                        bad,
                    )

    # spec <-> generated Python tables ------------------------------------------------------------
    def test_02_spec_ops_generated_python_tables_exact_parity(self) -> None:
        self.assertEqual(_SPEC["schema_version"], 1)
        self.assertEqual(list(_SPEC), ["schema_version", "aliases", "ops", "onnx_ops"])
        self.assertEqual(len(_SPEC["ops"]), 32)
        self.assertEqual(len(_SPEC["onnx_ops"]), 86)
        self.assertEqual(reg.OP_ORDER, self.canonical_names)
        self.assertEqual(reg.OP_ALIASES, _P8S2_ALIASES)
        self.assertEqual(dict(reg.OP_CODES), dict(_P8S2_CANONICAL))
        self.assertIs(reg.OP_CODES, plan_gen.LP_OP_TYPE_CODES)

        expected_op_fields = (
            "name", "category", "hw_capable", "required_features", "note",
            "diagnostic_groups", "liveness_family", "boundary_passthrough",
            "frozen_cpu_surface", "onnx_ops",
        )
        for spec_entry in _SPEC["ops"]:
            name = spec_entry["name"]
            entry = reg.OP_REGISTRY[name]
            self.assertEqual(tuple(entry), expected_op_fields, name)
            self.assertEqual(entry["name"], name)
            self.assertEqual(entry["category"], spec_entry["category"])
            self.assertIs(entry["hw_capable"], spec_entry["hw_capable"])
            self.assertEqual(entry["required_features"], spec_entry["required_features"])
            self.assertEqual(entry["note"], spec_entry["note"])
            self.assertEqual(tuple(entry["diagnostic_groups"]), tuple(spec_entry["diagnostic_groups"]))
            self.assertEqual(entry["liveness_family"], spec_entry["liveness_family"])
            self.assertIs(entry["boundary_passthrough"], spec_entry["boundary_passthrough"])
            self.assertEqual(entry["frozen_cpu_surface"], spec_entry["frozen_cpu_surface"])
            self.assertEqual(tuple(entry["onnx_ops"]), tuple(spec_entry["onnx_ops"]))
        self.assertEqual(tuple(reg.OP_REGISTRY), self.canonical_names)

        expected_onnx_fields = (
            "op_name", "kind", "hw_capable", "required_features",
            "compiler_supported", "boundary_passthrough", "core_base_fusable",
            "layout", "shape_constraint", "axis_constraint", "allowed_modes",
            "hw_modes", "notes", "dispatch", "dispatch_note", "frontend_roles",
        )
        for spec_entry in _SPEC["onnx_ops"]:
            name = spec_entry["op_name"]
            entry = reg.ONNX_REGISTRY[name]
            self.assertEqual(tuple(entry), expected_onnx_fields, name)
            for field in expected_onnx_fields:
                expected = spec_entry[field]
                if field in ("allowed_modes", "hw_modes", "frontend_roles"):
                    expected = tuple(expected)
                self.assertEqual(entry[field], expected, (name, field))
        self.assertEqual(
            tuple(reg.ONNX_REGISTRY),
            tuple(entry["op_name"] for entry in _SPEC["onnx_ops"]),
        )

        expected_dispatch = frozenset(
            entry["op_name"] for entry in _SPEC["onnx_ops"] if entry["dispatch"]
        )
        expected_exceptions = {
            entry["op_name"]: entry["dispatch_note"]
            for entry in _SPEC["onnx_ops"] if not entry["dispatch"]
        }
        expected_nonlinear = frozenset(
            entry["op_name"] for entry in _SPEC["onnx_ops"]
            if "nonlinear" in entry["frontend_roles"]
        )
        expected_static = frozenset(
            entry["op_name"] for entry in _SPEC["onnx_ops"]
            if "static_const" in entry["frontend_roles"]
        )
        self.assertEqual(reg.ONNX_DISPATCH_OPS, expected_dispatch)
        self.assertEqual(len(reg.ONNX_DISPATCH_OPS), 85)
        self.assertIs(type(reg.ONNX_DISPATCH_EXCEPTIONS), dict)
        self.assertEqual(reg.ONNX_DISPATCH_EXCEPTIONS, expected_exceptions)
        self.assertEqual(reg.ONNX_DISPATCH_EXCEPTIONS, {"DequantizeLinear": _DISPATCH_EXCEPTION_NOTE})
        self.assertEqual(reg.ONNX_NONLINEAR_OPS, expected_nonlinear)
        self.assertEqual(reg.ONNX_STATIC_CONST_OPS, expected_static)
        self.assertEqual(len(reg.ONNX_NONLINEAR_OPS), 25)
        self.assertEqual(len(reg.ONNX_STATIC_CONST_OPS), 23)

        expected_group_sets = {
            group: frozenset(
                entry["name"] for entry in _SPEC["ops"]
                if group in entry["diagnostic_groups"]
            )
            for group in ("MAC", "NORM", "POINTWISE_SIMPLE", "METADATA_CPU")
        }
        self.assertEqual(
            {group: frozenset(ops) for group, ops in reg.DIAGNOSTIC_GROUP_OPS.items()},
            expected_group_sets,
        )
        expected_liveness_sets = {
            family: frozenset(
                entry["name"] for entry in _SPEC["ops"]
                if entry["liveness_family"] == family
            )
            for family in _LIVENESS_FAMILY_ORDER[:7]
        }
        expected_liveness_sets = {
            family: names for family, names in expected_liveness_sets.items() if names
        }
        self.assertEqual(
            {family: frozenset(ops) for family, ops in reg.LIVENESS_FAMILY_OPS.items()},
            expected_liveness_sets,
        )
        expected_frozen_tokens = {}
        for entry in _SPEC["ops"]:
            active = tuple(
                flag for flag in _FROZEN_FLAG_COUNTS
                if entry["frozen_cpu_surface"][flag]
            )
            expected_frozen_tokens[entry["name"]] = active
        self.assertEqual(reg.OP_FROZEN_TOKENS, expected_frozen_tokens)
        self.assertEqual(
            tuple(reg.__all__),
            (
                "OP_REGISTRY", "OP_CODES", "OP_ALIASES", "OP_ORDER",
                "ONNX_REGISTRY", "ONNX_DISPATCH_OPS", "ONNX_DISPATCH_EXCEPTIONS",
                "ONNX_NONLINEAR_OPS", "ONNX_STATIC_CONST_OPS", "OP_FROZEN_TOKENS",
                "DIAGNOSTIC_GROUP_OPS", "LIVENESS_FAMILY_OPS",
            ),
        )
        gen_source = (
            _REPO_ROOT / "compiler" / "_op_registry_gen.py"
        ).read_text(encoding="utf-8")
        self.assertIn("DO NOT EDIT", gen_source)
        tree = ast.parse(gen_source)
        int_constants = [
            node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
        ]
        self.assertEqual(int_constants, [], "generated registry must not copy numeric opcodes")
        self.assertTrue(any(
            isinstance(node, ast.ImportFrom)
            and any(alias.name == "LP_OP_TYPE_CODES" for alias in node.names)
            for node in tree.body
        ))
        # Generated C header exact render parity and structural tables.
        expected_header = self.gc.render_op_registry_header(_SPEC, _PLAN_SPEC)
        actual_header = (
            _REPO_ROOT / "driver" / "include" / "internal"
            / "litenpu_op_registry_gen.h"
        ).read_text(encoding="utf-8")
        self.assertEqual(actual_header, expected_header)
        self.assertIn("DO NOT EDIT", actual_header)
        self.assertEqual(
            self.gc.render_op_registry_python_module(_SPEC, _PLAN_SPEC),
            gen_source,
        )

    # operators.py thin query API -----------------------------------------------------------------
    def test_03_operators_thin_query_api_alias_unknown_and_copy_semantics(self) -> None:
        self.assertEqual(operators.op_names(), self.canonical_names)
        self.assertEqual(operators.op_aliases(), dict(_P8S2_ALIASES))
        self.assertEqual(operators.op_codes(), dict(_P8S2_CANONICAL))
        self.assertEqual(
            operators.boundary_passthrough_op_names(),
            tuple(
                entry["name"] for entry in _SPEC["ops"]
                if entry["boundary_passthrough"]
            ),
        )
        expected_boundary_codes = frozenset(
            code for name, code in _P8S2_CANONICAL
            if self.op_by_name[name]["boundary_passthrough"]
        )
        self.assertEqual(expected_boundary_codes, frozenset({0, 16, 17, 21}))
        self.assertEqual(
            operators.ops_with_boundary_passthrough(), expected_boundary_codes
        )
        self.assertEqual(
            operators.diagnostic_groups(),
            ("MAC", "NORM", "POINTWISE_SIMPLE", "METADATA_CPU"),
        )
        self.assertEqual(
            operators.liveness_families(),
            tuple(
                family for family in _LIVENESS_FAMILY_ORDER[:7]
                if any(
                    entry["liveness_family"] == family for entry in _SPEC["ops"]
                )
            ),
        )
        self.assertEqual(operators.onnx_op_names(), tuple(self.onnx_by_name))
        self.assertEqual(operators.onnx_dispatch_ops(), reg.ONNX_DISPATCH_OPS)
        self.assertEqual(operators.onnx_dispatch_exceptions(), reg.ONNX_DISPATCH_EXCEPTIONS)
        self.assertEqual(operators.onnx_nonlinear_ops(), reg.ONNX_NONLINEAR_OPS)
        self.assertEqual(operators.onnx_static_const_ops(), reg.ONNX_STATIC_CONST_OPS)

        for name in self.canonical_names:
            entry = self.op_by_name[name]
            code = dict(_P8S2_CANONICAL)[name]
            self.assertTrue(operators.op_exists(name))
            self.assertEqual(operators.canonical_op_name(name), name)
            self.assertEqual(operators.op_code(name), code)
            meta = operators.op_metadata(name)
            self.assertEqual(
                meta,
                {
                    "name": name,
                    "category": entry["category"],
                    "hw_capable": entry["hw_capable"],
                    "required_features": entry["required_features"],
                    "note": entry["note"],
                    "diagnostic_groups": tuple(entry["diagnostic_groups"]),
                    "liveness_family": entry["liveness_family"],
                    "boundary_passthrough": entry["boundary_passthrough"],
                    "frozen_cpu_surface": entry["frozen_cpu_surface"],
                    "onnx_ops": tuple(entry["onnx_ops"]),
                },
            )
            self.assertEqual(operators.op_onnx_members(name), tuple(entry["onnx_ops"]))
            self.assertEqual(
                operators.op_frozen_surface(name), entry["frozen_cpu_surface"]
            )
            self.assertEqual(
                operators.diagnostic_groups_for_op(name),
                tuple(entry["diagnostic_groups"]),
            )
            self.assertEqual(
                operators.liveness_family_for_op(name), entry["liveness_family"]
            )
            self.assertEqual(
                operators.frozen_tokens(name),
                tuple(
                    flag for flag in _FROZEN_FLAG_COUNTS
                    if entry["frozen_cpu_surface"][flag]
                ),
            )

        alias_meta = operators.op_metadata("SOFTMAX")
        self.assertEqual(alias_meta, operators.op_metadata("SOFTMAX_FP32"))
        self.assertEqual(operators.canonical_op_name("SOFTMAX"), "SOFTMAX_FP32")
        self.assertEqual(operators.op_code("SOFTMAX"), 0x18)
        self.assertEqual(operators.liveness_family_for_op("SOFTMAX"), "NORM")
        self.assertEqual(operators.frozen_tokens("SOFTMAX"), operators.frozen_tokens("SOFTMAX_FP32"))
        self.assertFalse(operators.op_exists("NO_SUCH_OP"))
        self.assertIsNone(operators.canonical_op_name("NO_SUCH_OP"))
        self.assertIsNone(operators.op_code("NO_SUCH_OP"))
        self.assertIsNone(operators.op_metadata("NO_SUCH_OP"))
        self.assertIsNone(operators.op_frozen_surface("NO_SUCH_OP"))
        self.assertEqual(operators.op_onnx_members("NO_SUCH_OP"), ())
        self.assertEqual(operators.diagnostic_group_ops("NO_SUCH_GROUP"), frozenset())
        self.assertEqual(operators.liveness_family_ops("NO_SUCH_FAMILY"), frozenset())
        self.assertIsNone(operators.liveness_family_for_op("NO_SUCH_OP"))
        self.assertEqual(operators.frozen_tokens("NO_SUCH_OP"), ())
        self.assertFalse(operators.onnx_op_exists("NoSuchOnnxOp"))
        self.assertIsNone(operators.onnx_metadata("NoSuchOnnxOp"))

        for entry in _SPEC["onnx_ops"]:
            name = entry["op_name"]
            self.assertTrue(operators.onnx_op_exists(name))
            self.assertEqual(
                operators.onnx_metadata(name),
                {
                    field: (
                        tuple(entry[field])
                        if field in ("allowed_modes", "hw_modes", "frontend_roles")
                        else entry[field]
                    )
                    for field in reg.ONNX_REGISTRY[name]
                },
            )

        # Mutable lookups must return copies (callers cannot mutate generated tables).
        meta_copy = operators.op_metadata("GEMM")
        meta_copy["name"] = "MUTATED"
        meta_copy["frozen_cpu_surface"]["cf_exec_case"] = False
        self.assertEqual(operators.op_metadata("GEMM")["name"], "GEMM")
        self.assertTrue(operators.op_metadata("GEMM")["frozen_cpu_surface"]["cf_exec_case"])
        codes_copy = operators.op_codes()
        codes_copy["NOP"] = 99
        self.assertEqual(operators.op_code("NOP"), 0)
        aliases_copy = operators.op_aliases()
        aliases_copy.clear()
        self.assertEqual(operators.op_aliases(), dict(_P8S2_ALIASES))
        exc_copy = operators.onnx_dispatch_exceptions()
        exc_copy["X"] = "Y"
        self.assertEqual(operators.onnx_dispatch_exceptions(), {"DequantizeLinear": _DISPATCH_EXCEPTION_NOTE})
        onnx_copy = operators.onnx_metadata("Conv")
        onnx_copy["op_name"] = "MUTATED"
        self.assertEqual(operators.onnx_metadata("Conv")["op_name"], "Conv")

        # Thin pure module: allowlisted for dynamic-hook scanning, no literal list, scanners clean.
        self.assertIn("compiler/operators.py", cl.PHASE3A_APPROVED_PYTHON_RELS)
        self.assertTrue(cl.is_phase3a_approved_layout_plan_module("compiler/operators.py"))
        ops_source = (_REPO_ROOT / "compiler" / "operators.py").read_text(encoding="utf-8")
        ops_tree = ast.parse(ops_source)
        self.assertEqual(
            cl.scan_phase3a_dynamic_dispatch("compiler/operators.py", ops_source, tree=ops_tree),
            [],
        )
        self.assertEqual(
            cl.collect_operator_registry_parity_findings(_REPO_ROOT),
            [],
        )
        op_assign_names = {
            node.target.id
            for node in ops_tree.body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        } | {
            target.id
            for node in ops_tree.body
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        self.assertEqual(op_assign_names, {"__all__"})

    # capabilities dataclass parity -----------------------------------------------------------------
    def test_04_capabilities_dataclass_fields_and_boundary_ops_exact_parity(self) -> None:
        self.assertEqual(len(capabilities._OPERATOR_CAPABILITY_LIST), 32)
        self.assertEqual(len(capabilities._ONNX_OP_CAPABILITY_LIST), 86)
        self.assertEqual(set(capabilities.OPERATOR_CAPABILITIES), set(OpType))
        self.assertEqual(set(capabilities.OPERATOR_REQUIREMENTS), set(OpType))
        self.assertEqual(
            [cap.op_name for cap in capabilities._OPERATOR_CAPABILITY_LIST],
            list(self.canonical_names),
        )
        self.assertEqual(
            [cap.op_name for cap in capabilities._ONNX_OP_CAPABILITY_LIST],
            [entry["op_name"] for entry in _SPEC["onnx_ops"]],
        )
        for name, code in _P8S2_CANONICAL:
            entry = self.op_by_name[name]
            op = OpType[name]
            cap = capabilities.OPERATOR_CAPABILITIES[op]
            self.assertIs(cap.op_type, op)
            self.assertEqual(cap.op_name, name)
            self.assertEqual(cap.category.value, entry["category"])
            self.assertIs(cap.hw_capable, entry["hw_capable"])
            self.assertEqual(
                cap.required_features, HWFeature.parse(entry["required_features"])
            )
            self.assertEqual(cap.note, entry["note"])
            self.assertIs(cap.cpu_only, not entry["hw_capable"])
            req = capabilities.OPERATOR_REQUIREMENTS[op]
            if entry["hw_capable"]:
                self.assertEqual(req, HWFeature.parse(entry["required_features"]))
            else:
                self.assertIsNone(req)
            self.assertIs(capabilities.operator_capability(name), cap)
            self.assertIs(capabilities.operator_capability(code), cap)
            self.assertEqual(
                capabilities.operator_supported(op, entry["required_features"]),
                entry["hw_capable"],
            )
            if not entry["hw_capable"]:
                self.assertFalse(capabilities.operator_supported(op, "FULL"))

        for entry in _SPEC["onnx_ops"]:
            cap = capabilities.ONNX_OP_CAPABILITIES[entry["op_name"]]
            self.assertEqual(cap.op_name, entry["op_name"])
            self.assertEqual(cap.kind.value, entry["kind"])
            self.assertIs(cap.hw_capable, entry["hw_capable"])
            expected_req = (
                None if entry["required_features"] is None
                else HWFeature.parse(entry["required_features"])
            )
            self.assertEqual(cap.required_features, expected_req)
            self.assertIs(cap.compiler_supported, entry["compiler_supported"])
            self.assertIs(cap.boundary_passthrough, entry["boundary_passthrough"])
            self.assertIs(cap.core_base_fusable, entry["core_base_fusable"])
            self.assertEqual(cap.layout, entry["layout"])
            self.assertEqual(cap.shape_constraint, entry["shape_constraint"])
            self.assertEqual(cap.axis_constraint, entry["axis_constraint"])
            self.assertEqual(tuple(cap.allowed_modes), tuple(entry["allowed_modes"]))
            self.assertEqual(tuple(cap.hw_modes), tuple(entry["hw_modes"]))
            self.assertEqual(cap.notes, entry["notes"])
            self.assertIs(capabilities.onnx_op_capability(entry["op_name"]), cap)

        self.assertEqual(
            capabilities.ONNX_BOUNDARY_OPS,
            frozenset(
                entry["op_name"] for entry in _SPEC["onnx_ops"]
                if entry["boundary_passthrough"]
            ),
        )
        self.assertEqual(len(capabilities.ONNX_BOUNDARY_OPS), 9)
        self.assertEqual(
            capabilities.ONNX_CPU_ONLY_OPS,
            frozenset(
                entry["op_name"] for entry in _SPEC["onnx_ops"]
                if entry["kind"] == "cpu_fallback"
            ),
        )
        self.assertEqual(len(capabilities.ONNX_CPU_ONLY_OPS), 17)
        self.assertEqual(
            capabilities.ONNX_SPATIAL_POOL_OPS,
            frozenset(
                entry["op_name"] for entry in _SPEC["onnx_ops"]
                if entry["kind"] == "spatial"
            ),
        )
        self.assertEqual(
            capabilities.ONNX_TRANSFORMER_OPS,
            frozenset(
                entry["op_name"] for entry in _SPEC["onnx_ops"]
                if entry["kind"] == "transformer"
            ),
        )
        self.assertEqual(
            capabilities.ONNX_POINTWISE_DMA_OPS,
            frozenset(
                entry["op_name"] for entry in _SPEC["onnx_ops"]
                if entry["kind"] in (
                    "pointwise", "fusable_activation", "fusable_bias_add",
                )
            ),
        )
        expected_boundary = frozenset({0, 16, 17, 21})
        self.assertEqual(capabilities.BOUNDARY_PASS_LAYER_OPS, expected_boundary)
        self.assertEqual(
            capabilities.BOUNDARY_PASS_LAYER_OPS,
            frozenset(operators.ops_with_boundary_passthrough()),
        )
        self.assertEqual(
            operators.boundary_passthrough_op_names(),
            ("NOP", "QUANTIZE_INPUT", "DEQUANTIZE_OUTPUT", "FLATTEN_RESHAPE"),
        )
        cap_source = (_REPO_ROOT / "compiler" / "capabilities.py").read_text(encoding="utf-8")
        self.assertIn(
            "BOUNDARY_PASS_LAYER_OPS = frozenset("
            "operators.ops_with_boundary_passthrough())",
            cap_source,
        )
        for removed in (
            "_ONNX_NONLINEAR_OPS", "_ONNX_BOUNDARY_OP_NAMES", "_ONNX_LINEAR_OP_NAMES",
            "_ONNX_SPATIAL_POOL_OP_NAMES", "_ONNX_TRANSFORMER_OP_NAMES",
            "_ONNX_POINTWISE_OP_NAMES", "_ONNX_CPU_FALLBACK_OP_NAMES",
        ):
            self.assertNotIn(removed, cap_source)

    # ONNX 86/detail/roles/dispatch ----------------------------------------------------------------
    def test_05_spec_onnx_86_roles_dispatch_frontend_and_utils(self) -> None:
        entries = _SPEC["onnx_ops"]
        self.assertEqual(len(entries), 86)
        self.assertEqual(len(self.onnx_by_name), 86)
        member_tokens: list[str] = []
        for op in _SPEC["ops"]:
            members = op["onnx_ops"]
            self.assertIsInstance(members, list)
            self.assertEqual(len(members), len(set(members)))
            member_tokens.extend(members)
        self.assertEqual(len(member_tokens), 86)
        self.assertEqual(set(member_tokens), self.onnx_names)
        self.assertEqual(len(member_tokens), len(set(member_tokens)))
        self.assertEqual(
            {e["op_name"] for e in entries if e["dispatch"]},
            reg.ONNX_DISPATCH_OPS,
        )
        self.assertEqual(
            {e["op_name"] for e in entries if not e["dispatch"]},
            {"DequantizeLinear"},
        )
        self.assertEqual(
            reg.ONNX_DISPATCH_EXCEPTIONS,
            {"DequantizeLinear": _DISPATCH_EXCEPTION_NOTE},
        )
        self.assertIs(type(operators.onnx_dispatch_exceptions()), dict)
        self.assertEqual(operators.onnx_dispatch_exceptions(), reg.ONNX_DISPATCH_EXCEPTIONS)
        self.assertEqual(
            operators.onnx_nonlinear_ops(),
            frozenset(e["op_name"] for e in entries if "nonlinear" in e["frontend_roles"]),
        )
        self.assertEqual(
            operators.onnx_static_const_ops(),
            frozenset(e["op_name"] for e in entries if "static_const" in e["frontend_roles"]),
        )
        self.assertEqual(len(operators.onnx_nonlinear_ops()), 25)
        self.assertEqual(len(operators.onnx_static_const_ops()), 23)
        self.assertIs(frontend_utils._NONLINEAR_OPS, FRONTEND_NONLINEAR_OPS)
        self.assertIs(frontend_utils._STATIC_CONST_OPS, FRONTEND_STATIC_CONST_OPS)
        self.assertEqual(FRONTEND_NONLINEAR_OPS, operators.onnx_nonlinear_ops())
        self.assertEqual(FRONTEND_STATIC_CONST_OPS, operators.onnx_static_const_ops())
        self.assertEqual(frontend_utils._NONLINEAR_OPS, reg.ONNX_NONLINEAR_OPS)
        self.assertEqual(frontend_utils._STATIC_CONST_OPS, reg.ONNX_STATIC_CONST_OPS)
        self.assertEqual(
            set(operators.onnx_dispatch_ops()) | set(operators.onnx_dispatch_exceptions()),
            self.onnx_names,
        )
        self.assertEqual(
            set(operators.onnx_dispatch_ops()) & set(operators.onnx_dispatch_exceptions()),
            frozenset(),
        )
        self.assertEqual(len(_NODE_DISPATCH), 85)
        self.assertEqual(set(_NODE_DISPATCH), set(operators.onnx_dispatch_ops()))
        self.assertEqual(set(_NODE_DISPATCH), reg.ONNX_DISPATCH_OPS)
        self.assertNotIn("DequantizeLinear", _NODE_DISPATCH)
        self.assertEqual(
            set(_NODE_DISPATCH) | set(operators.onnx_dispatch_exceptions()),
            self.onnx_names,
        )
        # No new handler: direct literal keys + generated nonlinear expansion exactly cover
        # the spec dispatch set, and every handler is callable.
        self.assertTrue(all(callable(handler) for handler in _NODE_DISPATCH.values()))
        fe_source = (_REPO_ROOT / "compiler" / "frontend_onnx.py").read_text(encoding="utf-8")
        fe_tree = ast.parse(fe_source)
        dispatch_nodes = cl._op_ast_find_assignments(fe_tree, "_NODE_DISPATCH")
        self.assertEqual(len(dispatch_nodes), 1)
        self.assertEqual(
            [op for op, _code in _P8S2_CANONICAL if op == "SOFTMAX_FP32"],
            ["SOFTMAX_FP32"],
        )
        fe_direct = [
            node.value
            for node in ast.walk(dispatch_nodes[0].value)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value in self.onnx_names
        ]
        # The nonlinear expansion contributes exactly 25 keys; direct literal bindings cover
        # the remaining 60 dispatch ops.
        self.assertEqual(len(set(fe_direct)), 85 - len(operators.onnx_nonlinear_ops()))

    # diagnostics / liveness / policy sets ---------------------------------------------------------
    def test_06_diagnostic_groups_liveness_tables_and_seven_policy_sets(self) -> None:
        expected_groups = {
            "MAC": (
                "GEMM", "CONV2D", "DEPTHWISE_CONV2D", "CONV_TRANSPOSE2D",
                "BATCHED_MATMUL",
            ),
            "NORM": ("SOFTMAX_FP32", "LAYERNORM", "RMSNORM"),
            "POINTWISE_SIMPLE": (
                "MAXPOOL2D", "AVGPOOL2D", "GLOBAL_AVGPOOL2D", "ELEMWISE_ADD",
                "ELEMWISE_MUL", "LUT_ACT", "GLOBAL_MAXPOOL2D",
            ),
            "METADATA_CPU": ("NOP", "FLATTEN_RESHAPE"),
        }
        self.assertEqual(
            {g: len(ops) for g, ops in expected_groups.items()},
            {"MAC": 5, "NORM": 3, "POINTWISE_SIMPLE": 7, "METADATA_CPU": 2},
        )
        for group, names in expected_groups.items():
            expected = frozenset(OpType[name] for name in names)
            self.assertEqual(
                expected,
                frozenset(
                    OpType[e["name"]] for e in _SPEC["ops"]
                    if group in e["diagnostic_groups"]
                ),
            )
            self.assertEqual(operators.diagnostic_group_ops(group), frozenset(names))
        for attr, group in (
            ("_MAC_OPS", "MAC"),
            ("_NORM_OPS", "NORM"),
            ("_POINTWISE_SIMPLE_OPS", "POINTWISE_SIMPLE"),
            ("_METADATA_CPU_OPS", "METADATA_CPU"),
        ):
            got = getattr(compiler_diagnostics, attr)
            self.assertEqual(
                got, frozenset(OpType[name] for name in expected_groups[group])
            )
            self.assertTrue(all(isinstance(op, OpType) for op in got))
        diag_source = (
            _REPO_ROOT / "compiler" / "compiler_diagnostics.py"
        ).read_text(encoding="utf-8")
        self.assertIn("_diagnostic_group_op_types", diag_source)
        self.assertIn("operators.diagnostic_group_ops(group)", diag_source)

        # Liveness inverse tables + independent legacy 32-op mapping.
        self.assertEqual(len(_LEGACY_LIVENESS_FAMILY_BY_OP), 32)
        self.assertEqual(set(_LEGACY_LIVENESS_FAMILY_BY_OP), self.canonical_set)
        for family in _LIVENESS_FAMILY_ORDER[:7]:
            expected = frozenset(
                name for name, fam in _LEGACY_LIVENESS_FAMILY_BY_OP.items()
                if fam == family
            )
            if expected:
                self.assertEqual(operators.liveness_family_ops(family), expected)
            else:
                self.assertEqual(operators.liveness_family_ops(family), frozenset())
        self.assertEqual(
            {family: frozenset(names) for family, names in reg.LIVENESS_FAMILY_OPS.items()},
            {
                family: frozenset(
                    name for name, fam in _LEGACY_LIVENESS_FAMILY_BY_OP.items()
                    if fam == family
                )
                for family in _LIVENESS_FAMILY_ORDER[:7]
                if any(fam == family for fam in _LEGACY_LIVENESS_FAMILY_BY_OP.values())
            },
        )
        for name, family in _LEGACY_LIVENESS_FAMILY_BY_OP.items():
            self.assertEqual(operators.liveness_family_for_op(name), family)
        self.assertEqual(
            _SPEC_LIVENESS := {
                entry["name"]: entry["liveness_family"] for entry in _SPEC["ops"]
            },
            _LEGACY_LIVENESS_FAMILY_BY_OP,
        )

        # Seven explicit hand policy sets: every member resolves in spec/OpType.
        capability_policies = {
            "_W4_DTYPE_CAPABLE_ONNX_OPS": capabilities._W4_DTYPE_CAPABLE_ONNX_OPS,
            "_CORE_BASE_EPILOGUE_PRODUCERS": capabilities._CORE_BASE_EPILOGUE_PRODUCERS,
            "_CORE_BASE_BIAS_PRODUCERS": capabilities._CORE_BASE_BIAS_PRODUCERS,
        }
        for name, members in capability_policies.items():
            self.assertTrue(members, name)
            self.assertTrue(set(members) <= self.onnx_names, (name, set(members) - self.onnx_names))
        optype_policies = {
            "_FUSABLE_PRE_OPS": entry_binding._FUSABLE_PRE_OPS,
            "_SPATIAL_POOL_OPS": entry_binding._SPATIAL_POOL_OPS,
            "_STRIDED_ENTRY_CONSUMER_OPS": pad_elimination._STRIDED_ENTRY_CONSUMER_OPS,
            "_GLUE_CPU_OPS": fallback_diagnostics._GLUE_CPU_OPS,
        }
        valid_optype_members = self.canonical_set | set(_P8S2_ALIASES)
        for name, members in optype_policies.items():
            self.assertTrue(members, name)
            for member in members:
                self.assertIsInstance(member, OpType, (name, member))
                self.assertIn(member.name, valid_optype_members, (name, member))
        self.assertIn(OpType.SOFTMAX, optype_policies["_STRIDED_ENTRY_CONSUMER_OPS"])
        self.assertIs(OpType.SOFTMAX, OpType.SOFTMAX_FP32)

    # frozen P3 CPU fallback parity ----------------------------------------------------------------
    def test_07_frozen_cpu_fallback_spec_manifest_files_and_hash_guard(self) -> None:
        self.assertEqual(cl.CPU_FALLBACK_FROZEN_FILES, tuple(_FROZEN_FILE_SHA256))
        for rel, expected_sha in _FROZEN_FILE_SHA256.items():
            text = (_REPO_ROOT / rel).read_text(encoding="utf-8")
            actual_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            self.assertEqual(actual_sha, expected_sha, rel)
            self.assertEqual(cl.scan_cpu_fallback_freeze(rel, text), [], rel)

        for flag, expected_count in _FROZEN_FLAG_COUNTS.items():
            flagged = [
                entry["name"] for entry in _SPEC["ops"]
                if entry["frozen_cpu_surface"][flag]
            ]
            self.assertEqual(len(flagged), expected_count, flag)
            for entry in _SPEC["ops"]:
                self.assertIn(
                    entry["frozen_cpu_surface"][flag], (True, False), entry["name"]
                )
        for entry in _SPEC["ops"]:
            self.assertEqual(
                set(entry["frozen_cpu_surface"]),
                set(_FROZEN_FLAG_COUNTS),
                entry["name"],
            )

        expected_sets = {
            flag: {
                entry["name"] for entry in _SPEC["ops"]
                if entry["frozen_cpu_surface"][flag]
            }
            for flag in _FROZEN_FLAG_COUNTS
        }
        manifest_sets = {
            "cf_exec_case": cl.CPU_FALLBACK_FROZEN_CF_EXEC_CASES,
            "cs_build_desc_switch_case": cl.CPU_FALLBACK_FROZEN_CS_BUILD_DESC_CASES,
            "cs_build_desc_token": tuple(cl.CPU_FALLBACK_FROZEN_CS_BUILD_DESC_OP_COUNTS),
            "cs_validate_case": cl.CPU_FALLBACK_FROZEN_CS_VALIDATE_CASES,
            "cs_step_helpers_token": tuple(
                cl.CPU_FALLBACK_FROZEN_FILE_OPS[
                    "driver/common/litenpu_cpu_step_helpers.c"
                ]
            ),
        }
        for flag, tokens in manifest_sets.items():
            resolved = [_frozen_token_to_canonical(tok) for tok in tokens]
            self.assertNotIn(None, resolved, flag)
            self.assertEqual(len(tokens), _FROZEN_FLAG_COUNTS[flag], flag)
            self.assertEqual(set(resolved), expected_sets[flag], flag)

        expected_file_ops = {
            "driver/common/litenpu_cpu_fallback.c": expected_sets["cf_exec_case"],
            "driver/common/litenpu_cpu_fallback_ops.c": set(),
            "driver/common/litenpu_cpu_step.c": (
                expected_sets["cf_exec_case"] | {"QUANTIZE_INPUT", "DEQUANTIZE_OUTPUT"}
            ),
            "driver/common/litenpu_cpu_step_helpers.c": expected_sets["cs_step_helpers_token"],
        }
        for rel, expected in expected_file_ops.items():
            tokens = cl.CPU_FALLBACK_FROZEN_FILE_OPS[rel]
            resolved = [_frozen_token_to_canonical(tok) for tok in tokens]
            self.assertNotIn(None, resolved, rel)
            self.assertEqual(set(resolved), expected, rel)

        # Independently parse the frozen C function bodies to verify actual case/token sets.
        def _extract_function_body(rel: str, fn_name: str) -> tuple[str, Counter[str]]:
            text = (_REPO_ROOT / rel).read_text(encoding="utf-8")
            stripped = cl._strip_c_comments_and_strings(text)
            stripped = cl._blank_c_preprocessor_lines(stripped)
            defs = cl._c_function_definitions(stripped)
            matches = [d for d in defs if d[0] == fn_name]
            self.assertEqual(len(matches), 1, (rel, fn_name))
            _name, _static, _line, body_start, body_end = matches[0]
            body = stripped[body_start:body_end]
            tokens = Counter(re.findall(r"\bLITENPU_OP_[A-Z0-9_]+\b", body))
            return body, tokens

        exec_body, exec_tokens = _extract_function_body(
            "driver/common/litenpu_cpu_fallback.c", "cf_exec_op_with_layout"
        )
        exec_cases = {
            label.strip()
            for label in re.findall(r"\bcase\s+([^:;{}]+?)\s*:", exec_body)
        }
        self.assertEqual(len(exec_cases), 30)
        self.assertEqual(
            {_frozen_token_to_canonical(tok) for tok in exec_cases},
            expected_sets["cf_exec_case"],
        )
        build_body, build_tokens = _extract_function_body(
            "driver/common/litenpu_cpu_step.c", "cs_build_desc_impl"
        )
        build_cases = {
            label.strip()
            for label in re.findall(r"\bcase\s+([^:;{}]+?)\s*:", build_body)
        }
        self.assertEqual(len(build_cases), 27)
        self.assertEqual(
            {_frozen_token_to_canonical(tok) for tok in build_cases},
            expected_sets["cs_build_desc_switch_case"],
        )
        self.assertEqual(sum(build_tokens.values()), 52)
        self.assertEqual(set(build_tokens), set(cl.CPU_FALLBACK_FROZEN_CS_BUILD_DESC_OP_COUNTS))
        self.assertEqual(
            dict(build_tokens), dict(cl.CPU_FALLBACK_FROZEN_CS_BUILD_DESC_OP_COUNTS)
        )
        validate_body, validate_tokens = _extract_function_body(
            "driver/common/litenpu_cpu_step.c", "cs_validate_operands"
        )
        validate_cases = {
            label.strip()
            for label in re.findall(r"\bcase\s+([^:;{}]+?)\s*:", validate_body)
        }
        self.assertEqual(len(validate_cases), 28)
        self.assertEqual(
            {_frozen_token_to_canonical(tok) for tok in validate_cases},
            expected_sets["cs_validate_case"],
        )
        self.assertEqual(sum(validate_tokens.values()), 34)
        self.assertEqual(
            dict(validate_tokens), dict(cl.CPU_FALLBACK_FROZEN_CS_VALIDATE_OP_COUNTS)
        )
        helpers_text = (
            _REPO_ROOT / "driver/common/litenpu_cpu_step_helpers.c"
        ).read_text(encoding="utf-8")
        helper_tokens = {
            tok for tok in re.findall(r"\bLITENPU_OP_[A-Z0-9_]+\b", helpers_text)
        }
        self.assertEqual(len(helper_tokens), 6)
        self.assertEqual(
            {_frozen_token_to_canonical(tok) for tok in helper_tokens},
            expected_sets["cs_step_helpers_token"],
        )
        self.assertEqual(set(exec_tokens),
                         {f"LITENPU_OP_{name}" if name != "SOFTMAX_FP32"
                          else "LITENPU_OP_SOFTMAX" for name in expected_sets["cf_exec_case"]})

    # model matrix + step kinds --------------------------------------------------------------------
    def test_08_model_matrix_27_ops_and_step_kind_maps_parity(self) -> None:
        catalog = get_matrix_catalog()
        self.assertGreaterEqual(len(catalog), 30)
        all_ops: set[str] = set()
        for name, model in catalog.items():
            proto = model.build_fn()
            ops = {str(node.op_type) for node in proto.graph.node}
            self.assertTrue(ops, name)
            all_ops.update(ops)
        self.assertEqual(len(all_ops), 27)
        self.assertEqual(all_ops, set(_CATALOG_27_ONNX_OPS))
        self.assertTrue(all_ops <= self.onnx_names)
        for op in sorted(all_ops):
            self.assertIn(op, reg.ONNX_REGISTRY)
            self.assertTrue(operators.onnx_op_exists(op))
            self.assertTrue(operators.onnx_dispatch_ops() & {op} or op in operators.onnx_dispatch_exceptions())

        import test.test_step_kind_coverage as skc
        self.assertEqual(skc.EXPECTED_STEP_KINDS, _PLAN_SPEC["enums"]["step_kind"])
        self.assertEqual(len(skc.EXPECTED_STEP_KINDS), 9)
        closed_kinds = frozenset(skc.EXPECTED_STEP_KINDS)
        self.assertEqual(set(skc.OPTYPE_STEP_KINDS), self.canonical_set)
        self.assertNotIn("SOFTMAX", skc.OPTYPE_STEP_KINDS)
        for op_name, kinds in skc.OPTYPE_STEP_KINDS.items():
            self.assertTrue(kinds, op_name)
            self.assertTrue(set(kinds) <= closed_kinds, (op_name, kinds))
        self.assertEqual(set(skc.ONNX_OP_STEP_KINDS), set(skc.ONNX_OP_TO_OPTYPES))
        self.assertEqual(len(skc.ONNX_OP_STEP_KINDS), 36)
        self.assertTrue(set(skc.ONNX_OP_STEP_KINDS) <= self.onnx_names)
        self.assertTrue(_CATALOG_27_ONNX_OPS <= set(skc.ONNX_OP_STEP_KINDS))
        for onnx_op, kinds in skc.ONNX_OP_STEP_KINDS.items():
            self.assertTrue(set(kinds) <= closed_kinds, (onnx_op, kinds))
        for onnx_op, optypes in skc.ONNX_OP_TO_OPTYPES.items():
            self.assertTrue(optypes, onnx_op)
            self.assertTrue(set(optypes) <= self.canonical_set, (onnx_op, optypes))

    # shared parity scanner tamper negatives -------------------------------------------------------
    def test_09_shared_parity_scanner_clean_and_tamper_negatives(self) -> None:
        self.assertEqual(cl.OPERATOR_REGISTRY_PARITY_RULE, "operator_registry_parity")
        self.assertNotIn(cl.OPERATOR_REGISTRY_PARITY_RULE, cl.RULE_NAMES)
        self.assertEqual(cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR,
                         "operator_metadata_manual_mirror")
        self.assertIn(cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR, cl.RULE_NAMES)
        self.assertIn(cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR,
                      cl.OPERATOR_METADATA_RULES)
        self.assertEqual(cl.count_operator_registry_parity_failures(_REPO_ROOT), 0)
        self.assertEqual(
            cl.count_operator_metadata_manual_mirror_findings(_REPO_ROOT), 0
        )
        with tempfile.TemporaryDirectory(
            dir=str(_WORK_DIR), prefix="parity_clean_"
        ) as tmp_name:
            root = Path(tmp_name)
            _copy_parity_fixture(root)
            self.assertEqual(cl.collect_operator_registry_parity_findings(root), [])

        mutations = (
            (
                "generated_python",
                "compiler/_op_registry_gen.py",
                lambda t: t.replace("'category': 'metadata'", "'category': 'linear'", 1),
                "compiler/_op_registry_gen.py",
                "generated-content",
            ),
            (
                "generated_c_header",
                "driver/include/internal/litenpu_op_registry_gen.h",
                lambda t: t.replace(
                    "{ LP_OP_TYPE_NOP, LP_OP_REGISTRY_LIVENESS_FAMILY_NONE }",
                    "{ LP_OP_TYPE_NOP, LP_OP_REGISTRY_LIVENESS_FAMILY_NORM }",
                    1,
                ),
                "driver/include/internal/litenpu_op_registry_gen.h",
                "generated-content",
            ),
            (
                "plan_generated_python",
                "compiler/_plan_contract_gen.py",
                lambda t: t.replace("LP_OP_TYPE_NOP = 0", "LP_OP_TYPE_NOP = 1", 1),
                "compiler/_plan_contract_gen.py",
                "generated-content",
            ),
            (
                "spec_ops_invalid_json",
                "spec/ops.json",
                lambda t: t[:-8],
                "spec/ops.json",
                "json",
            ),
            (
                "spec_ops_note_drift",
                "spec/ops.json",
                lambda t: t.replace(
                    '"note": "No-op marker; no hardware submission."',
                    '"note": "No-op marker tampered."',
                    1,
                ),
                "compiler/_op_registry_gen.py",
                "generated-content",
            ),
            (
                "capabilities_literal_mirror",
                "compiler/capabilities.py",
                lambda t: t + '\n_ONNX_LINEAR_OP_NAMES = frozenset({"Conv"})\n',
                "compiler/capabilities.py",
                "Conv",
            ),
            (
                "capabilities_boundary_literal",
                "compiler/capabilities.py",
                lambda t: t.replace(
                    "BOUNDARY_PASS_LAYER_OPS = frozenset(operators.ops_with_boundary_passthrough())",
                    "BOUNDARY_PASS_LAYER_OPS = frozenset({0, 16, 17, 21})",
                    1,
                ),
                "compiler/capabilities.py",
                "BOUNDARY_PASS_LAYER_OPS",
            ),
            (
                "capabilities_field_rewire",
                "compiler/capabilities.py",
                lambda t: t.replace(
                    'hw_capable=bool(meta["hw_capable"])',
                    "hw_capable=True",
                    1,
                ),
                "compiler/capabilities.py",
                "_operator_capability_from_metadata.hw_capable",
            ),
            (
                "diagnostics_group_swap",
                "compiler/compiler_diagnostics.py",
                lambda t: t.replace(
                    '_MAC_OPS = _diagnostic_group_op_types("MAC")',
                    '_MAC_OPS = _diagnostic_group_op_types("NORM")',
                    1,
                ),
                "compiler/compiler_diagnostics.py",
                "_MAC_OPS",
            ),
            (
                "utils_set_alias_swap",
                "compiler/onnx_frontend/utils.py",
                lambda t: t.replace(
                    "_STATIC_CONST_OPS = operators.onnx_static_const_ops()",
                    "_STATIC_CONST_OPS = operators.onnx_nonlinear_ops()",
                    1,
                ),
                "compiler/onnx_frontend/utils.py",
                "_STATIC_CONST_OPS",
            ),
            (
                "frontend_extra_dispatch",
                "compiler/frontend_onnx.py",
                lambda t: t.replace(
                    '"QuantizeLinear":               handle_standalone_quantize_node,',
                    '"QuantizeLinear":               handle_standalone_quantize_node,\n'
                    '    "DequantizeLinear":             handle_identity_or_dropout_node,',
                    1,
                ),
                "compiler/frontend_onnx.py",
                "_NODE_DISPATCH",
            ),
            (
                "operators_literal_table",
                "compiler/operators.py",
                lambda t: t + '\n_OP_NAMES = ("NOP", "GEMM")\n',
                "compiler/operators.py",
                "NOP",
            ),
            (
                "operators_dynamic_eval",
                "compiler/operators.py",
                lambda t: t + '\n_EVAL_PROBE = eval("1")\n',
                "compiler/operators.py",
                "eval",
            ),
            (
                "liveness_consumer_revert",
                "driver/common/litenpu_liveness.c",
                lambda t: t.replace(
                    "return lp_op_registry_liveness_family(rec.op_type);",
                    "return (uint8_t)LITENPU_LIVENESS_FAMILY_UNKNOWN;",
                    1,
                ),
                "driver/common/litenpu_liveness.c",
                "lp_op_registry_liveness_family(rec.op_type)",
            ),
            (
                "validator_consumer_revert",
                "driver/common/litenpu_plan_validator_payload.c",
                lambda t: t.replace(
                    "lp_op_registry_op_known(rec.op_type) == 0",
                    "lp_pv_op_type_known(rec.op_type) == 0",
                ),
                "driver/common/litenpu_plan_validator_payload.c",
                "lp_pv_op_type_known",
            ),
            (
                "frozen_file_new_export",
                "driver/common/litenpu_cpu_fallback.c",
                lambda t: t + "\nint litenpu_cpu_fallback_extra_probe(void) { return 0; }\n",
                "driver/common/litenpu_cpu_fallback.c",
                "litenpu_cpu_fallback_extra_probe",
            ),
            (
                "hw_regs_numeric_mirror",
                "driver/include/internal/litenpu_hw_regs.h",
                lambda t: t.replace(
                    "#define LITENPU_OP_PRELU             LP_OP_TYPE_PRELU",
                    "#define LITENPU_OP_PRELU             41u",
                    1,
                ),
                "driver/include/internal/litenpu_hw_regs.h",
                "LITENPU_OP_PRELU",
            ),
            (
                "policy_set_bogus_member",
                "compiler/passes/pad_elimination.py",
                lambda t: t.replace(
                    "    OpType.TRANSPOSE_2D,\n})",
                    "    OpType.TRANSPOSE_2D,\n    OpType.NOT_A_REAL_OP,\n})",
                    1,
                ),
                "compiler/passes/pad_elimination.py",
                "NOT_A_REAL_OP",
            ),
            (
                "step_map_unknown_onnx",
                "test/test_step_kind_coverage.py",
                lambda t: t.replace(
                    '    "Add": _HW_OR_CPU,',
                    '    "NoSuchStepOnnxOp": _HW_OR_CPU,',
                    1,
                ),
                "test/test_step_kind_coverage.py",
                "ONNX_OP_STEP_KINDS",
            ),
            (
                "builder_unknown_onnx",
                "test/model_matrix/builders.py",
                lambda t: t.replace(
                    'helper.make_node("Add"',
                    'helper.make_node("NoSuchBuilderOnnxOp"',
                    1,
                ),
                "test/model_matrix/builders.py",
                "NoSuchBuilderOnnxOp",
            ),
            (
                "liveness_enum_reorder",
                "driver/include/internal/litenpu_liveness.h",
                lambda t: t.replace(
                    "LITENPU_LIVENESS_FAMILY_NONE = 0,\n"
                    "    LITENPU_LIVENESS_FAMILY_GEMM_CONV,",
                    "LITENPU_LIVENESS_FAMILY_NONE = 1,\n"
                    "    LITENPU_LIVENESS_FAMILY_GEMM_CONV,",
                    1,
                ),
                "driver/include/internal/litenpu_liveness.h",
                "litenpu_liveness_family_t",
            ),
        )
        for label, rel, mutate, expected_path, expected_symbol in mutations:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory(
                    dir=str(_WORK_DIR), prefix=f"parity_{label}_"
                ) as tmp_name:
                    root = Path(tmp_name)
                    _copy_parity_fixture(root)
                    target = root / rel
                    original = target.read_text(encoding="utf-8")
                    mutated = mutate(original)
                    self.assertNotEqual(mutated, original, (label, rel))
                    target.write_text(mutated, encoding="utf-8")
                    hits = cl.collect_operator_registry_parity_findings(root)
                    self.assertTrue(
                        any(
                            v.path == expected_path and v.symbol == expected_symbol
                            for v in hits
                        ),
                        (label, [(v.path, v.symbol) for v in hits[:12]]),
                    )

        # Missing required file fails closed.
        with tempfile.TemporaryDirectory(
            dir=str(_WORK_DIR), prefix="parity_missing_"
        ) as tmp_name:
            root = Path(tmp_name)
            _copy_parity_fixture(root)
            (root / "compiler" / "operators.py").unlink()
            hits = cl.collect_operator_registry_parity_findings(root)
            self.assertTrue(any(
                v.path == "compiler/operators.py" and v.symbol == "missing-file"
                for v in hits
            ), hits)

        # Dynamic-hook scanner rejects callbacks/register/eval identifiers in operators.py.
        clean_source = (_REPO_ROOT / "compiler" / "operators.py").read_text(encoding="utf-8")
        for bad_snippet in (
            "def register_hook():\n    return None\n",
            "callback = None\n",
            "importlib.import_module('x')\n",
        ):
            self.assertTrue(
                cl.scan_phase3a_dynamic_dispatch(
                    "compiler/operators.py",
                    clean_source + "\n" + bad_snippet,
                ),
                bad_snippet,
            )

    # ownership_metrics P8.S7 activation (real repo) ----------------------------------------------
    def test_10_ownership_metrics_p8s7_activation_and_scan_delegation(self) -> None:
        from tools import ownership_metrics as om

        expected_active = sorted([
            "call_chain_max_hops",
            "cross_layer_private_field_accesses",
            "direct_bypass_calls",
            "graph_handle_owner_violations",
            "last_error_storage_declarations",
            "operator_registry_parity_failures",
            "ownership_include_direction",
            "prepared_graph_cross_layer_ptrs",
            "representative_call_chains_incomplete",
            "runtime_probe_direct_field_accesses",
            "session_executor_direct_kops",
            "session_shell_violations",
            "single_error_diag_owner_failures",
            "validator_submodule_violations",
        ])
        self.assertEqual(sorted(om.STAGE_THRESHOLDS["P8.S7"]), expected_active)
        self.assertEqual(om.STAGE_THRESHOLDS["P8.S7"]["operator_registry_parity_failures"], 0)
        self.assertNotIn("operator_registry_parity_failures", om._UNIMPLEMENTED_METRICS)
        self.assertEqual(om._UNIMPLEMENTED_METRICS, frozenset())
        self.assertEqual(
            sorted(om.STAGE_THRESHOLDS["P8.S6"]),
            sorted(set(expected_active) - {"operator_registry_parity_failures"}),
        )
        expected_p8s8 = sorted(
            expected_active + ["operator_metadata_manual_mirror_findings"]
        )
        for stage in ("P8.S8", "P8.S9", "P8", "P10.S1", "P10.S2", "P10"):
            self.assertEqual(sorted(om.STAGE_THRESHOLDS[stage]), expected_p8s8)
        payload = om.build_metrics_payload("P8.S7", repo_root=_REPO_ROOT)
        self.assertEqual(payload["stage"], "P8.S7")
        self.assertEqual(payload["active_metrics"], expected_active)
        self.assertEqual(payload["metrics"]["operator_registry_parity_failures"], 0)
        self.assertEqual(payload["metrics"]["operator_registry_parity_failures"],
                         cl.count_operator_registry_parity_failures(_REPO_ROOT))
        self.assertIsNone(payload["metrics"]["operator_metadata_manual_mirror_findings"])
        self.assertEqual(payload["threshold_failures"], [])
        self.assertEqual(payload["violations"], [])
        self.assertEqual(payload["pending_legacy"], [])
        p8s8 = om.build_metrics_payload("P8.S8", repo_root=_REPO_ROOT)
        self.assertEqual(p8s8["stage"], "P8.S8")
        self.assertEqual(p8s8["active_metrics"], expected_p8s8)
        self.assertEqual(
            p8s8["metrics"]["operator_metadata_manual_mirror_findings"], 0
        )
        self.assertEqual(
            p8s8["metrics"]["operator_metadata_manual_mirror_findings"],
            cl.count_operator_metadata_manual_mirror_findings(_REPO_ROOT),
        )
        self.assertEqual(p8s8["metrics"]["operator_registry_parity_failures"], 0)
        self.assertEqual(p8s8["threshold_failures"], [])
        self.assertEqual(p8s8["violations"], [])
        self.assertEqual(p8s8["pending_legacy"], [])
        for stage in ("P8.S9", "P8", "P10.S1", "P10.S2", "P10"):
            future = om.build_metrics_payload(stage, repo_root=_REPO_ROOT)
            self.assertEqual(future["active_metrics"], expected_p8s8)
            self.assertEqual(
                future["metrics"]["operator_metadata_manual_mirror_findings"], 0
            )
            self.assertEqual(future["threshold_failures"], [])
            self.assertEqual(future["violations"], [])


class TestOperatorMetadataManualMirrorP8S8(unittest.TestCase):
    _MIRROR_WORK_DIR = Path(
        get_build_dir("refactor", "swstack2", "P8", "S8", "partA", "mirror_tests")
    )

    @classmethod
    def setUpClass(cls) -> None:
        cls.work_dir = cls._MIRROR_WORK_DIR
        cls.work_dir.mkdir(parents=True, exist_ok=True)
        cls.canonical = frozenset(name for name, _ in _P8S2_CANONICAL)
        cls.optype_members = frozenset(OpType.__members__)
        cls.onnx_names = frozenset(
            entry["op_name"] for entry in _SPEC["onnx_ops"]
        )

    def _scan_py(self, rel: str, source: str) -> list[cl.Violation]:
        hits = cl.scan_operator_metadata_manual_mirror(
            rel, source, repo_root=_REPO_ROOT
        )
        self.assertEqual(
            hits,
            sorted(set(hits), key=lambda v: v.sort_key()),
            f"scan findings must be deterministic for {rel}",
        )
        for hit in hits:
            self.assertEqual(hit.rule, cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR)
            self.assertEqual(hit.path, rel)
        return hits

    def _scan_c(self, rel: str, source: str) -> list[cl.Violation]:
        hits = cl.scan_operator_metadata_manual_mirror(
            rel, source, repo_root=_REPO_ROOT
        )
        self.assertEqual(
            hits,
            sorted(set(hits), key=lambda v: v.sort_key()),
            f"scan findings must be deterministic for {rel}",
        )
        for hit in hits:
            self.assertEqual(hit.rule, cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR)
            self.assertEqual(hit.path, rel)
        return hits

    def _copy_mirror_fixture(self, root: Path) -> None:
        for rel in cl.list_working_files(_REPO_ROOT):
            if not cl.is_operator_metadata_manual_mirror_scan_target(rel):
                continue
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_REPO_ROOT / rel, dst)
        for rel in ("spec/ops.json", "spec/plan_contract.json"):
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_REPO_ROOT / rel, dst)

    def test_00_rule_registration_scan_scope_and_exact_exemptions(self) -> None:
        self.assertEqual(
            cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR,
            "operator_metadata_manual_mirror",
        )
        self.assertEqual(
            cl.OPERATOR_METADATA_RULES,
            (cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR,),
        )
        self.assertIn(cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR, cl.RULE_NAMES)
        self.assertEqual(
            cl.OPERATOR_METADATA_MANUAL_MIRROR_ACTIVATION, "P8.S8"
        )
        expected_exempt = frozenset({
            ("compiler/capabilities.py", "_W4_DTYPE_CAPABLE_ONNX_OPS"),
            ("compiler/capabilities.py", "_CORE_BASE_EPILOGUE_PRODUCERS"),
            ("compiler/capabilities.py", "_CORE_BASE_BIAS_PRODUCERS"),
            ("compiler/passes/entry_binding.py", "_FUSABLE_PRE_OPS"),
            ("compiler/passes/entry_binding.py", "_SPATIAL_POOL_OPS"),
            ("compiler/passes/pad_elimination.py", "_STRIDED_ENTRY_CONSUMER_OPS"),
            ("compiler/passes/fallback_diagnostics.py", "_GLUE_CPU_OPS"),
        })
        self.assertEqual(cl.OPERATOR_METADATA_EXEMPT_SYMBOLS, expected_exempt)
        self.assertEqual(len(cl.OPERATOR_METADATA_EXEMPT_SYMBOLS), 7)
        self.assertEqual(
            cl.LITENPU_HW_REGS_DESC_OPCODE_ALIASES,
            frozenset({"LITENPU_OP_SET_BASE", "LITENPU_OP_NOP_FENCE"}),
        )
        python_targets = (
            "compiler/capabilities.py",
            "compiler/compiler_diagnostics.py",
            "compiler/frontend_onnx.py",
            "compiler/operators.py",
            "compiler/onnx_frontend/utils.py",
            "compiler/onnx_frontend/context.py",
            "compiler/onnx_frontend/ops_pointwise.py",
            "compiler/passes/entry_binding.py",
            "compiler/passes/pad_elimination.py",
            "compiler/passes/arena_plan.py",
            "compiler/passes/pipeline.py",
        )
        for rel in python_targets:
            self.assertTrue(
                cl.is_operator_metadata_manual_mirror_scan_target(rel), rel
            )
        for rel in sorted(cl.PHASE3A_VALIDATOR_C_RELS):
            self.assertTrue(
                cl.is_operator_metadata_manual_mirror_scan_target(rel), rel
            )
        for rel in (
            cl.OPERATOR_METADATA_LIVENESS_REL,
            cl.OPERATOR_METADATA_HW_REGS_REL,
        ):
            self.assertTrue(
                cl.is_operator_metadata_manual_mirror_scan_target(rel), rel
            )
        non_targets = (
            "compiler/_op_registry_gen.py",
            "driver/include/internal/litenpu_op_registry_gen.h",
            "driver/include/internal/litenpu_plan_contract_gen.h",
            "driver/include/internal/litenpu_hw_desc_contract_gen.h",
            "driver/include/internal/litenpu_capability_gen.h",
            "test/test_operator_registry.py",
            "docs/operator_support.md",
            "tools/check_layers.py",
            "compiler/emulator.py",
            "compiler/plan_emitter.py",
        )
        for rel in non_targets:
            self.assertFalse(
                cl.is_operator_metadata_manual_mirror_scan_target(rel), rel
            )
        for rel in sorted(cl.CPU_FALLBACK_FROZEN_FILES):
            self.assertFalse(
                cl.is_operator_metadata_manual_mirror_scan_target(rel), rel
            )
        self.assertIn(
            "compiler/_op_registry_gen.py", cl._HWD_GENERATED_CONTRACT_RELS
        )
        self.assertIn(
            "driver/include/internal/litenpu_op_registry_gen.h",
            cl._HWD_GENERATED_CONTRACT_RELS,
        )

    def test_01_real_consumers_generated_and_exempt_policy_sets_are_clean(self) -> None:
        self.assertEqual(
            cl.collect_operator_metadata_manual_mirror_findings(_REPO_ROOT), []
        )
        target_rels = [
            rel for rel in cl.list_working_files(_REPO_ROOT)
            if cl.is_operator_metadata_manual_mirror_scan_target(rel)
        ]
        self.assertGreaterEqual(len(target_rels), 30)
        for rel in target_rels:
            text = (_REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertEqual(
                cl.scan_operator_metadata_manual_mirror(
                    rel, text, repo_root=_REPO_ROOT
                ),
                [],
                rel,
            )
        generated_py = (_REPO_ROOT / "compiler" / "_op_registry_gen.py").read_text(
            encoding="utf-8"
        )
        self.assertEqual(
            self._scan_py("compiler/_op_registry_gen.py", generated_py), []
        )
        generated_h = (
            _REPO_ROOT / "driver" / "include" / "internal"
            / "litenpu_op_registry_gen.h"
        ).read_text(encoding="utf-8")
        self.assertEqual(
            self._scan_c(
                "driver/include/internal/litenpu_op_registry_gen.h", generated_h
            ),
            [],
        )
        # Exact 7 exempt policy/fusion/lowering sets are present and every member
        # resolves in spec/ONNX metadata or OpType (no bogus/unknown member).
        for rel, symbol in sorted(cl.OPERATOR_METADATA_EXEMPT_SYMBOLS):
            tree = ast.parse((_REPO_ROOT / rel).read_text(encoding="utf-8"))
            nodes = cl._op_ast_find_assignments(tree, symbol)
            self.assertEqual(len(nodes), 1, (rel, symbol))
            members = cl._op_ast_policy_members(nodes[0].value)
            self.assertTrue(members, (rel, symbol))
            allowed = (
                self.onnx_names
                if symbol in (
                    "_W4_DTYPE_CAPABLE_ONNX_OPS",
                    "_CORE_BASE_EPILOGUE_PRODUCERS",
                    "_CORE_BASE_BIAS_PRODUCERS",
                )
                else self.optype_members
            )
            for member in members:
                self.assertIn(member, allowed, (rel, symbol, member))
        self.assertNotIn(
            ("compiler/capabilities.py", "BOUNDARY_PASS_LAYER_OPS"),
            cl.OPERATOR_METADATA_EXEMPT_SYMBOLS,
        )

    def test_02_python_mirror_positives_renamed_and_capability_fields(self) -> None:
        cases = (
            ("capabilities_onx_cap_list",
             "compiler/capabilities.py",
             '_ONNX_OP_CAPABILITY_LIST = ("Conv", "Gemm")\n',
             "_ONNX_OP_CAPABILITY_LIST"),
            ("capabilities_op_cap_list",
             "compiler/capabilities.py",
             "_OPERATOR_CAPABILITY_LIST = (OpType.GEMM,)\n",
             "_OPERATOR_CAPABILITY_LIST"),
            ("utils_nonlinear_literal",
             "compiler/onnx_frontend/utils.py",
             '_NONLINEAR_OPS = {"Sigmoid", "Relu"}\n',
             "_NONLINEAR_OPS"),
            ("utils_static_const_literal",
             "compiler/onnx_frontend/utils.py",
             '_STATIC_CONST_OPS = {"Identity"}\n',
             "_STATIC_CONST_OPS"),
            ("capabilities_onnx_linear_names",
             "compiler/capabilities.py",
             '_ONNX_LINEAR_OP_NAMES = frozenset({"Conv"})\n',
             "_ONNX_LINEAR_OP_NAMES"),
            ("capabilities_onnx_cpu_fallback_names",
             "compiler/capabilities.py",
             '_ONNX_CPU_FALLBACK_OP_NAMES = frozenset({"Identity"})\n',
             "_ONNX_CPU_FALLBACK_OP_NAMES"),
            ("diag_mac_ops",
             "compiler/compiler_diagnostics.py",
             "_MAC_OPS = frozenset({OpType.GEMM})\n",
             "_MAC_OPS"),
            ("diag_norm_ops",
             "compiler/compiler_diagnostics.py",
             '_NORM_OPS = frozenset({"SOFTMAX_FP32"})\n',
             "_NORM_OPS"),
            ("diag_pointwise_simple_ops",
             "compiler/compiler_diagnostics.py",
             "_POINTWISE_SIMPLE_OPS = frozenset({OpType.ELEMWISE_ADD})\n",
             "_POINTWISE_SIMPLE_OPS"),
            ("diag_metadata_cpu_ops",
             "compiler/compiler_diagnostics.py",
             '_METADATA_CPU_OPS = frozenset({"Identity"})\n',
             "_METADATA_CPU_OPS"),
            ("boundary_numeric_literal",
             "compiler/capabilities.py",
             "BOUNDARY_PASS_LAYER_OPS = frozenset({0, 16, 17, 21})\n",
             "BOUNDARY_PASS_LAYER_OPS"),
            ("boundary_name_literal",
             "compiler/capabilities.py",
             'BOUNDARY_PASS_LAYER_OPS = frozenset({"NOP", "QUANTIZE_INPUT"})\n',
             "BOUNDARY_PASS_LAYER_OPS"),
            ("frontend_extra_op_list",
             "compiler/frontend_onnx.py",
             '_EXTRA_OP_NAMES = ("Conv", "Relu")\n',
             "_EXTRA_OP_NAMES"),
            ("frontend_extra_dict",
             "compiler/frontend_onnx.py",
             '_EXTRA_HANDLERS = {"Conv": handle_conv_node}\n',
             "_EXTRA_HANDLERS"),
            ("capability_field_dict",
             "compiler/capabilities.py",
             '_CAP_MIRROR = {"hw_capable": True, "required_features": "CORE_BASE"}\n',
             "_CAP_MIRROR"),
            ("capability_field_single",
             "compiler/onnx_frontend/context.py",
             '_CAP_LAYOUT = {"layout": "NHWC"}\n',
             "_CAP_LAYOUT"),
            ("capability_field_keyword",
             "compiler/onnx_frontend/context.py",
             '_CAP_TEMPLATE = make_cap(hw_capable=True, core_base_fusable=False)\n',
             "_CAP_TEMPLATE"),
            ("renamed_op_string_list",
             "compiler/passes/arena_plan.py",
             '_ARBITRARY_TABLE = ("Conv", "Relu")\n',
             "_ARBITRARY_TABLE"),
            ("renamed_op_type_list",
             "compiler/passes/arena_plan.py",
             "_ARBITRARY_TYPES = (OpType.GEMM, OpType.CONV2D)\n",
             "_ARBITRARY_TYPES"),
            ("renamed_opcode_set",
             "compiler/passes/arena_plan.py",
             "_ARBITRARY_CODES = frozenset({0, 16, 17, 21})\n",
             "_ARBITRARY_CODES"),
            ("renamed_field_dict",
             "compiler/passes/arena_plan.py",
             '_ARBITRARY_FIELDS = {"kind": "spatial", "hw_capable": True}\n',
             "_ARBITRARY_FIELDS"),
            ("optype_alias_import",
             "compiler/passes/arena_plan.py",
             "from litenpu.common import OpType as OT\n_ALIAS_TABLE = (OT.GEMM,)\n",
             "_ALIAS_TABLE"),
            ("onx_set_dict_ops",
             "compiler/onnx_frontend/ops_conv_spatial.py",
             '_LOCAL_DISPATCH = {"Conv": "handle"}\n',
             "_LOCAL_DISPATCH"),
            ("mixed_string_concat_op",
             "compiler/passes/arena_plan.py",
             '_ARBITRARY_CONCAT = ("GE" + "MM",)\n',
             "_ARBITRARY_CONCAT"),
            ("fstring_constant_expr_op",
             "compiler/passes/arena_plan.py",
             '_ARBITRARY_FSTRING = (f"{\'GE\'}MM",)\n',
             "_ARBITRARY_FSTRING"),
            ("nested_numeric_opcode_set",
             "compiler/passes/arena_plan.py",
             '_ARBITRARY_NESTED_CODES = {"codes": {0, 16, 17, 21}}\n',
             "_ARBITRARY_NESTED_CODES"),
            ("call_wrapped_numeric_opcode_list",
             "compiler/passes/arena_plan.py",
             "_ARBITRARY_CALL_CODES = set(map(str, [0, 16, 17, 21]))\n",
             "_ARBITRARY_CALL_CODES"),
            ("boundary_union_with_literal",
             "compiler/capabilities.py",
             "BOUNDARY_PASS_LAYER_OPS = "
             "operators.ops_with_boundary_passthrough() | {5}\n",
             "BOUNDARY_PASS_LAYER_OPS"),
            ("capability_field_concat_key",
             "compiler/passes/arena_plan.py",
             '_ARBITRARY_FIELD_CONCAT = {"hw_" + "capable": True}\n',
             "_ARBITRARY_FIELD_CONCAT"),
        )
        for label, rel, snippet, symbol in cases:
            with self.subTest(case=label):
                hits = self._scan_py(rel, snippet)
                self.assertTrue(hits, label)
                self.assertIn(
                    symbol, {hit.symbol for hit in hits}, (label, hits)
                )

        # Exempt symbol in the wrong file, or an extra symbol, is not exempt.
        hits = self._scan_py(
            "compiler/passes/entry_binding.py",
            '_W4_DTYPE_CAPABLE_ONNX_OPS = frozenset({"Conv"})\n',
        )
        self.assertTrue(hits)
        hits = self._scan_py(
            "compiler/passes/entry_binding.py",
            "_EXTRA_EXEMPT_OPS = (OpType.GEMM,)\n",
        )
        self.assertTrue(hits)

    def test_03_operators_python_callable_register_hook_and_dynamic_positives(self) -> None:
        cases = (
            ("callable_import", "from typing import Callable\n", "Callable"),
            ("callable_annotation",
             "def query(cb: Callable) -> None:\n    pass\n", "Callable"),
            ("register_hook_def",
             "def register_hook():\n    return None\n", "register_hook"),
            ("callback_def",
             "def add_callback():\n    return None\n", "add_callback"),
            ("hook_table_assign", "_HOOKS = {}\n", "_HOOKS"),
            ("data_table_assign", "_MY_TABLE = {'x': 1}\n", "_MY_TABLE"),
            ("eval_call", '_PROBE = eval("1")\n', "eval"),
            ("import_module_call",
             'import importlib\nimportlib.import_module("os")\n', "import_module"),
            ("fnptr_assign", "fnptr = None\n", "fnptr"),
            ("dynamic_getattr",
             'getattr(object, "name")\n', "getattr"),
            ("import_hook_module",
             "import hook_module\n", "hook_module"),
            ("import_from_star",
             "from hook_module import *\n", "*"),
            ("import_typing_star",
             "from typing import *\n", "*"),
        )
        for label, snippet, symbol in cases:
            with self.subTest(case=label):
                hits = self._scan_py("compiler/operators.py", snippet)
                self.assertTrue(hits, label)
                self.assertIn(symbol, {hit.symbol for hit in hits}, (label, hits))
        # Minimal clean query module and the real module stay clean.
        clean = (
            "def op_names():\n"
            "    return ()\n"
            "__all__ = ['op_names']\n"
        )
        self.assertEqual(self._scan_py("compiler/operators.py", clean), [])
        real_operators = (
            _REPO_ROOT / "compiler" / "operators.py"
        ).read_text(encoding="utf-8")
        self.assertEqual(
            self._scan_py("compiler/operators.py", real_operators), []
        )

    def test_04_python_negative_false_positives_and_scope_exemptions(self) -> None:
        # Comments, docstrings, prose strings, function-local lists and query
        # derivations are not module-level literal mirrors.
        clean_cases = (
            ("comment_only",
             "compiler/capabilities.py",
             '# _ONNX_OP_CAPABILITY_LIST = ("Conv", "Gemm")\n'),
            ("docstring",
             "compiler/onnx_frontend/ops_conv_spatial.py",
             '"""Handles Conv/Gemm/Relu ONNX nodes (prose only)."""\n'),
            ("prose_string_assignment",
             "compiler/capabilities.py",
             '_DOC = "Unsupported ONNX operator Conv is rejected by the frontend."\n'),
            ("field_name_prose_string",
             "compiler/capabilities.py",
             '_FIELD_NOTE = "hw_capable"\n'),
            ("function_local_literal",
             "compiler/onnx_frontend/ops_pointwise.py",
             "def build_local():\n"
             "    local_ops = ('Relu', 'Clip')\n"
             "    return local_ops\n"),
            ("derived_query",
             "compiler/onnx_frontend/utils.py",
             "_DERIVED_NONLINEAR = tuple(operators.onnx_nonlinear_ops())\n"),
            ("derived_boundary",
             "compiler/capabilities.py",
             "BOUNDARY_PASS_LAYER_OPS = frozenset("
             "operators.ops_with_boundary_passthrough())\n"),
            ("unrelated_dict",
             "compiler/capabilities.py",
             "_POLICY_CODES = {'auto': 0, 'disabled': 1}\n"),
            ("node_dispatch_handler_dict",
             "compiler/frontend_onnx.py",
             "_NODE_DISPATCH = {'Conv': handle_conv_node, "
             "**{op: handle_nonlinear_or_clip_node for op in _NONLINEAR_OPS}}\n"),
            ("node_dispatch_real_shape",
             "compiler/frontend_onnx.py",
             (_REPO_ROOT / "compiler" / "frontend_onnx.py").read_text(
                 encoding="utf-8"
             )),
        )
        for label, rel, source in clean_cases:
            with self.subTest(case=label):
                self.assertEqual(self._scan_py(rel, source), [], label)

        # Exact 7 exempt symbols accept literal policy sets only in their exact
        # (file, symbol) pair.
        for rel, symbol in sorted(cl.OPERATOR_METADATA_EXEMPT_SYMBOLS):
            if symbol in (
                "_W4_DTYPE_CAPABLE_ONNX_OPS",
                "_CORE_BASE_EPILOGUE_PRODUCERS",
                "_CORE_BASE_BIAS_PRODUCERS",
            ):
                source = f'{symbol} = frozenset({{"Conv"}})\n'
            else:
                source = f"{symbol} = (OpType.GEMM,)\n"
            with self.subTest(exempt_pair=(rel, symbol)):
                self.assertEqual(self._scan_py(rel, source), [])

        # Extra op list in frontend_onnx next to an allowed _NODE_DISPATCH triggers.
        source = (
            "_NODE_DISPATCH = {'Conv': handle_conv_node}\n"
            '_EXTRA = ("Conv",)\n'
        )
        hits = self._scan_py("compiler/frontend_onnx.py", source)
        self.assertTrue(hits)
        self.assertIn("_EXTRA", {hit.symbol for hit in hits})

        # Generated module, tests, docs, tools, and frozen C fallback files are
        # outside scan scope (rogue content must not produce findings).
        rogue = '_ROGUE_OPS = ("Conv", "Relu")\n'
        for rel in (
            "compiler/_op_registry_gen.py",
            "test/test_fake_mirror_probe.py",
            "docs/fake_mirror_doc.md",
            "tools/fake_mirror_tool.py",
            "compiler/emulator.py",
        ):
            with self.subTest(out_of_scope=rel):
                self.assertEqual(self._scan_py(rel, rogue), [])
        c_rogue = (
            "int f(uint8_t op) { switch (op) { case LITENPU_OP_GEMM: "
            "return 1; default: return 0; } }\n"
        )
        for rel in sorted(cl.CPU_FALLBACK_FROZEN_FILES):
            with self.subTest(out_of_scope_c=rel):
                self.assertEqual(self._scan_c(rel, c_rogue), [])
        for rel in ("driver/include/internal/litenpu_op_registry_gen.h",):
            with self.subTest(out_of_scope_c=rel):
                self.assertEqual(self._scan_c(rel, c_rogue), [])
        for rel in ("test/c_fixtures/fake_mirror.c",):
            with self.subTest(out_of_scope_c=rel):
                self.assertEqual(self._scan_c(rel, c_rogue), [])

    def test_05_c_validator_liveness_and_hw_regs_mirror_positives_negatives(self) -> None:
        validator_rels = tuple(cl.PHASE3A_VALIDATOR_C_RELS)
        self.assertEqual(len(validator_rels), 5)
        legacy_helper = (
            "static int lp_pv_op_type_known(uint8_t op)\n"
            "{\n"
            "    switch (op) {\n"
            "    case LITENPU_OP_GEMM: return 1;\n"
            "    default: return 0;\n"
            "    }\n"
            "}\n"
        )
        switch_mirror = (
            "static int hand_known(uint8_t op)\n"
            "{\n"
            "    switch (op) {\n"
            "    case LITENPU_OP_CONV2D: return 1;\n"
            "    default: return 0;\n"
            "    }\n"
            "}\n"
        )
        numeric_switch_mirror = (
            "static int hand_numeric_known(uint8_t code)\n"
            "{\n"
            "    switch (code) {\n"
            "    case 0: return 1;\n"
            "    case 16: return 1;\n"
            "    case 17: return 1;\n"
            "    case 21: return 1;\n"
            "    default: return 0;\n"
            "    }\n"
            "}\n"
        )
        for rel in validator_rels:
            real_text = (_REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertEqual(self._scan_c(rel, real_text), [], rel)
            with self.subTest(validator_legacy=rel):
                hits = self._scan_c(rel, real_text + "\n" + legacy_helper)
                self.assertTrue(hits)
                self.assertIn(
                    "lp_pv_op_type_known", {hit.symbol for hit in hits}
                )
            with self.subTest(validator_switch=rel):
                hits = self._scan_c(rel, real_text + "\n" + switch_mirror)
                self.assertTrue(hits)
                self.assertIn(
                    "LITENPU_OP_CONV2D", {hit.symbol for hit in hits}
                )
            with self.subTest(validator_numeric_switch=rel):
                hits = self._scan_c(
                    rel, real_text + "\n" + numeric_switch_mirror
                )
                self.assertTrue(hits)
                self.assertIn(
                    "numeric-opcode-cases", {hit.symbol for hit in hits}
                )
        payload_rel = cl.OPERATOR_METADATA_VALIDATOR_PAYLOAD_REL
        payload_real = (_REPO_ROOT / payload_rel).read_text(encoding="utf-8")
        self.assertIn("lp_op_registry_op_known(rec.op_type) == 0", payload_real)
        mutated = payload_real.replace(
            "lp_op_registry_op_known(rec.op_type) == 0", "1", 1
        )
        self.assertNotEqual(mutated, payload_real)
        hits = self._scan_c(payload_rel, mutated)
        self.assertTrue(hits)
        self.assertIn("lp_op_registry_op_known", {hit.symbol for hit in hits})
        mutated = payload_real.replace(
            '#include "litenpu_op_registry_gen.h"\n', "", 1
        )
        hits = self._scan_c(payload_rel, mutated)
        self.assertTrue(hits)
        self.assertIn(
            "litenpu_op_registry_gen.h", {hit.symbol for hit in hits}
        )
        commented = payload_real.replace(
            '#include "litenpu_op_registry_gen.h"\n',
            '/*\n#include "litenpu_op_registry_gen.h"\n*/\n', 1
        )
        hits = self._scan_c(payload_rel, commented)
        self.assertIn(
            "litenpu_op_registry_gen.h", {hit.symbol for hit in hits}
        )

        liveness_rel = cl.OPERATOR_METADATA_LIVENESS_REL
        liveness_real = (_REPO_ROOT / liveness_rel).read_text(encoding="utf-8")
        self.assertEqual(self._scan_c(liveness_rel, liveness_real), [])
        legacy_family = (
            "static uint8_t lv_family_from_op_type(uint8_t op)\n"
            "{\n"
            "    switch (op) {\n"
            "    case LITENPU_OP_GEMM: return LITENPU_LIVENESS_FAMILY_GEMM_CONV;\n"
            "    case LITENPU_OP_RELU_PLACEHOLDER: return LITENPU_LIVENESS_FAMILY_POINTWISE;\n"
            "    default: return LITENPU_LIVENESS_FAMILY_UNKNOWN;\n"
            "    }\n"
            "}\n"
        ).replace("LITENPU_OP_RELU_PLACEHOLDER", "LITENPU_OP_LUT_ACT")
        hits = self._scan_c(liveness_rel, liveness_real + "\n" + legacy_family)
        self.assertTrue(hits)
        self.assertIn("lv_family_from_op_type", {hit.symbol for hit in hits})
        hits = self._scan_c(
            liveness_rel, liveness_real + "\n" + switch_mirror
        )
        self.assertTrue(hits)
        self.assertIn("LITENPU_OP_CONV2D", {hit.symbol for hit in hits})
        hits = self._scan_c(
            liveness_rel, liveness_real + "\n" + numeric_switch_mirror
        )
        self.assertTrue(hits)
        self.assertIn("numeric-opcode-cases", {hit.symbol for hit in hits})
        mutated = liveness_real.replace(
            "return lp_op_registry_liveness_family(rec.op_type);",
            "return (uint8_t)LITENPU_LIVENESS_FAMILY_UNKNOWN;",
            1,
        )
        self.assertNotEqual(mutated, liveness_real)
        hits = self._scan_c(liveness_rel, mutated)
        self.assertTrue(hits)
        self.assertIn(
            "lp_op_registry_liveness_family", {hit.symbol for hit in hits}
        )
        mutated = liveness_real.replace(
            '#include "litenpu_op_registry_gen.h"\n', "", 1
        )
        hits = self._scan_c(liveness_rel, mutated)
        self.assertIn(
            "litenpu_op_registry_gen.h", {hit.symbol for hit in hits}
        )
        commented = liveness_real.replace(
            '#include "litenpu_op_registry_gen.h"\n',
            '/*\n#include "litenpu_op_registry_gen.h"\n*/\n', 1
        )
        hits = self._scan_c(liveness_rel, commented)
        self.assertIn(
            "litenpu_op_registry_gen.h", {hit.symbol for hit in hits}
        )
        hits = self._scan_c(
            liveness_rel,
            liveness_real
            + "\nint probe_lp(uint8_t op) { return (op == LP_OP_TYPE_GEMM); }\n",
        )
        self.assertIn("LP_OP_TYPE_GEMM", {hit.symbol for hit in hits})
        # Comments/strings containing mirror tokens in C are ignored.
        harmless = (
            liveness_real
            + "\n/* switch (op) case LITENPU_OP_GEMM lp_family_from_op_type */\n"
            + 'static const char *doc = "case LITENPU_OP_GEMM switch(op)";\n'
        )
        self.assertEqual(
            self._scan_c(liveness_rel, harmless),
            [],
            "comments/strings must not false-positive in liveness.c",
        )

        hw_rel = cl.OPERATOR_METADATA_HW_REGS_REL
        hw_real = (_REPO_ROOT / hw_rel).read_text(encoding="utf-8")
        self.assertEqual(self._scan_c(hw_rel, hw_real), [])
        valid_hw = (
            '#include "litenpu_plan_contract_gen.h"\n'
            "#define LITENPU_OP_GEMM LP_OP_TYPE_GEMM\n"
            "#define LITENPU_OP_SET_BASE  ((uint8_t)LITENPU_DESC_OP_SET_BASE)\n"
            "#define LITENPU_OP_NOP_FENCE ((uint8_t)LITENPU_DESC_OP_NOP_FENCE)\n"
        )
        self.assertEqual(self._scan_c(hw_rel, valid_hw), [])
        hw_cases = (
            ("topology_numeric",
             hw_real.replace(
                 "#define LITENPU_OP_PRELU             LP_OP_TYPE_PRELU",
                 "#define LITENPU_OP_PRELU             41u",
                 1,
             ),
             "LITENPU_OP_PRELU"),
            ("set_base_numeric",
             hw_real.replace(
                 "#define LITENPU_OP_SET_BASE  ((uint8_t)LITENPU_DESC_OP_SET_BASE)",
                 "#define LITENPU_OP_SET_BASE  0u",
                 1,
             ),
             "LITENPU_OP_SET_BASE"),
            ("nop_fence_numeric",
             hw_real.replace(
                 "#define LITENPU_OP_NOP_FENCE ((uint8_t)LITENPU_DESC_OP_NOP_FENCE)",
                 "#define LITENPU_OP_NOP_FENCE ((uint8_t)0u)",
                 1,
             ),
             "LITENPU_OP_NOP_FENCE"),
            ("enum_mirror",
             hw_real
             + "\ntypedef enum { LITENPU_OP_GEMM = 1, LITENPU_OP_CONV2D = 2 } "
               "litenpu_op_mirror_t;\n",
             "LITENPU_OP_GEMM"),
            ("const_mirror",
             hw_real + "\nstatic const int LITENPU_OP_PRELU = 41;\n",
             "LITENPU_OP_PRELU"),
            ("rogue_numeric_macro",
             hw_real + "\n#define LITENPU_OP_ROGUE 42u\n",
             "LITENPU_OP_ROGUE"),
            ("alias_numeric_arithmetic",
             hw_real + "\n#define LITENPU_OP_EXTRA (LP_OP_TYPE_GEMM + 1)\n",
             "LITENPU_OP_EXTRA"),
            ("rogue_generated_alias",
             hw_real + "\n#define LITENPU_OP_ROGUE LP_OP_TYPE_GEMM\n",
             "LITENPU_OP_ROGUE"),
            ("missing_descriptor_alias",
             hw_real.replace(
                 "#define LITENPU_OP_SET_BASE  ((uint8_t)LITENPU_DESC_OP_SET_BASE)\n",
                 "", 1
             ),
             "LITENPU_OP_SET_BASE"),
        )
        for label, source, expected_symbol in hw_cases:
            with self.subTest(case=label):
                self.assertNotEqual(source, hw_real)
                hits = self._scan_c(hw_rel, source)
                self.assertTrue(hits, label)
                self.assertIn(
                    expected_symbol, {hit.symbol for hit in hits}, (label, hits)
                )
        mutated = hw_real.replace(
            '#include "litenpu_plan_contract_gen.h"\n', "", 1
        )
        hits = self._scan_c(hw_rel, mutated)
        self.assertTrue(hits)
        self.assertIn(
            "litenpu_plan_contract_gen.h", {hit.symbol for hit in hits}
        )
        commented = hw_real.replace(
            '#include "litenpu_plan_contract_gen.h"\n',
            '/*\n#include "litenpu_plan_contract_gen.h"\n*/\n', 1
        )
        hits = self._scan_c(hw_rel, commented)
        self.assertIn(
            "litenpu_plan_contract_gen.h", {hit.symbol for hit in hits}
        )
        harmless_hw = (
            hw_real
            + '\n/* #define LITENPU_OP_GEMM 1 */\n'
            + 'static const char *doc = "LITENPU_OP_GEMM 1";\n'
        )
        self.assertEqual(
            self._scan_c(hw_rel, harmless_hw),
            [],
            "comments/strings must not false-positive in litenpu_hw_regs.h",
        )

    def test_06_collector_and_metrics_activation_with_mirror_tamper(self) -> None:
        with tempfile.TemporaryDirectory(
            dir=str(self.work_dir), prefix="mirror_clean_"
        ) as tmp_name:
            root = Path(tmp_name)
            self._copy_mirror_fixture(root)
            self.assertEqual(
                cl.collect_operator_metadata_manual_mirror_findings(root), []
            )
        mutations = (
            ("python_literal_mirror",
             "compiler/capabilities.py",
             "\n_ONNX_LINEAR_OP_NAMES = frozenset({\"Conv\"})\n"),
            ("python_field_dict_mirror",
             "compiler/passes/entry_binding.py",
             "\n_EXTRA_META_MIRROR = {\"hw_capable\": True}\n"),
            ("liveness_switch_mirror",
             "driver/common/litenpu_liveness.c",
             "\nstatic int hand_family(uint8_t op) {\n"
             "    switch (op) { case LITENPU_OP_GEMM: return 1; default: return 0; }\n"
             "}\n"),
            ("validator_legacy_mirror",
             "driver/common/litenpu_plan_validator_plan.c",
             "\nstatic int lp_pv_op_type_known(uint8_t op) { return op == 0; }\n"),
            ("hw_regs_topology_mirror",
             "driver/include/internal/litenpu_hw_regs.h",
             "\n#define LITENPU_OP_ROGUE 42u\n"),
        )
        for label, rel, addition in mutations:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory(
                    dir=str(self.work_dir), prefix=f"mirror_{label}_"
                ) as tmp_name:
                    root = Path(tmp_name)
                    self._copy_mirror_fixture(root)
                    target = root / rel
                    target.write_text(
                        target.read_text(encoding="utf-8") + addition,
                        encoding="utf-8",
                    )
                    hits = cl.collect_operator_metadata_manual_mirror_findings(
                        root
                    )
                    self.assertTrue(
                        any(
                            hit.path == rel
                            and hit.rule == cl.RULE_OPERATOR_METADATA_MANUAL_MIRROR
                            for hit in hits
                        ),
                        (label, hits),
                    )


class TestOperatorRegistryCProbes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cc = _find_cc()
        cls.include_dir = _REPO_ROOT / "driver" / "include" / "internal"
        cls.probe_dir = _WORK_DIR / "c_probes"
        cls.probe_dir.mkdir(parents=True, exist_ok=True)

    def test_01_generated_c_header_values_liveness_all_256_and_p8s2_asserts(self) -> None:
        lines = [
            "#include <stdint.h>",
            '#include "litenpu_op_registry_gen.h"',
            '#include "litenpu_liveness.h"',
            "extern int printf(const char *fmt, ...);",
            "#define LP_P8S7_SA(cond, name) "
            "typedef char lp_p8s7_sa_##name[(cond) ? 1 : -1]",
        ]
        for idx, (name, code) in enumerate(_P8S2_CANONICAL):
            lines.append(f"LP_P8S7_SA(LP_OP_TYPE_{name} == {code}u, op_{idx});")
        lines += [
            "LP_P8S7_SA(LP_OP_TYPE_SOFTMAX == LP_OP_TYPE_SOFTMAX_FP32, op_alias_same);",
            "LP_P8S7_SA(LP_OP_TYPE_SOFTMAX == 0x18u, op_alias_val);",
            "LP_P8S7_SA(LP_OP_REGISTRY_SCHEMA_VERSION == 1u, schema);",
            "LP_P8S7_SA(LP_OP_REGISTRY_CANONICAL_COUNT == 32u, canon_count);",
            "LP_P8S7_SA(LP_OP_REGISTRY_ONNX_OP_COUNT == 86u, onnx_count);",
            "LP_P8S7_SA(LP_OP_TYPE_SOFTMAX == (uint8_t)LITENPU_OP_SOFTMAX, c_alias);",
        ]
        for idx, family in enumerate(_LIVENESS_FAMILY_ORDER):
            lines.append(
                f"LP_P8S7_SA(LP_OP_REGISTRY_LIVENESS_FAMILY_{family} == {idx}u, fam_{idx});"
            )
            lines.append(
                f"LP_P8S7_SA(LP_OP_REGISTRY_LIVENESS_FAMILY_{family} == "
                f"(uint8_t)LITENPU_LIVENESS_FAMILY_{family}, cfam_{idx});"
            )
        lines += [
            "int main(void)",
            "{",
            "    uint8_t i;",
            "    for (i = 0u; i < 255u; ++i) {",
            '        printf("%u %d %u\\n", (unsigned)i,',
            "               lp_op_registry_op_known(i),",
            "               (unsigned)lp_op_registry_liveness_family(i));",
            "    }",
            '    printf("255 %d %u\\n", lp_op_registry_op_known((uint8_t)255u),',
            "           (unsigned)lp_op_registry_liveness_family((uint8_t)255u));",
            "    return 0;",
            "}",
        ]
        src = self.probe_dir / "ops_registry_probe.c"
        src.write_text("\n".join(lines) + "\n", encoding="utf-8")
        obj = self.probe_dir / "ops_registry_probe.o"
        exe = self.probe_dir / "ops_registry_probe"
        compile_proc = _run_cmd([
            *self.cc, "-std=c99", "-pedantic", "-ffreestanding", "-fno-builtin",
            "-Wall", "-Wextra", "-Werror",
            "-I", str(self.include_dir),
            "-I", str(_REPO_ROOT / "driver" / "common"),
            "-c", str(src), "-o", str(obj),
        ])
        self.assertEqual(compile_proc.returncode, 0, compile_proc.stderr)
        link_proc = _run_cmd([*self.cc, str(obj), "-o", str(exe)])
        self.assertEqual(link_proc.returncode, 0, link_proc.stderr)
        run_proc = _run_cmd([str(exe)])
        self.assertEqual(run_proc.returncode, 0, run_proc.stderr)
        rows = [line.split() for line in run_proc.stdout.splitlines() if line.strip()]
        self.assertEqual(len(rows), 256)
        canonical_code_by_name = dict(_P8S2_CANONICAL)
        code_to_family = {
            canonical_code_by_name[name]: _LEGACY_LIVENESS_FAMILY_BY_OP[name]
            for name in canonical_code_by_name
        }
        family_code = {name: idx for idx, name in enumerate(_LIVENESS_FAMILY_ORDER)}
        for row in rows:
            op_code = int(row[0])
            known = int(row[1])
            family = int(row[2])
            if op_code in code_to_family:
                self.assertEqual(known, 1, op_code)
                self.assertEqual(
                    family, family_code[code_to_family[op_code]], op_code
                )
            else:
                self.assertEqual(known, 0, op_code)
                self.assertEqual(family, family_code["UNKNOWN"], op_code)
        for name, code in _P8S2_CANONICAL:
            self.assertEqual(code, int(OpType[name]))
            self.assertEqual(code, plan_gen.LP_OP_TYPE_CODES[name])
        self.assertEqual(
            sum(int(row[1]) for row in rows), 32
        )
        self.assertEqual(
            sum(1 for row in rows if int(row[1]) == 1), 32
        )

    def test_02_liveness_consumer_and_validator_known_op_all_256_behavior(self) -> None:
        # Consumer source migration assertions.
        liveness_src = (
            _REPO_ROOT / "driver/common/litenpu_liveness.c"
        ).read_text(encoding="utf-8")
        self.assertIn('#include "litenpu_op_registry_gen.h"', liveness_src)
        self.assertNotIn("lv_family_from_op_type", liveness_src)
        self.assertIn("lp_op_registry_liveness_family(rec.op_type)", liveness_src)
        payload_src = (
            _REPO_ROOT / "driver/common/litenpu_plan_validator_payload.c"
        ).read_text(encoding="utf-8")
        self.assertIn('#include "litenpu_op_registry_gen.h"', payload_src)
        self.assertNotIn("lp_pv_op_type_known", payload_src)
        self.assertIn("lp_op_registry_op_known(rec.op_type) == 0", payload_src)

        # Strict freestanding compile of liveness.c (generated header consumer).
        liv_obj = self.probe_dir / "litenpu_liveness.o"
        liv_proc = _run_cmd([
            *self.cc, "-std=c99", "-pedantic", "-ffreestanding", "-fno-builtin",
            "-Wall", "-Wextra", "-Werror",
            "-I", str(self.include_dir),
            "-I", str(_REPO_ROOT / "driver" / "common"),
            "-c", str(_REPO_ROOT / "driver/common/litenpu_liveness.c"),
            "-o", str(liv_obj),
        ])
        self.assertEqual(liv_proc.returncode, 0, liv_proc.stderr)

        # Compile the five validator owner modules + loader + reloc helper + probe.
        import test.test_validator_diag_parity as vdp

        out_dir = self.probe_dir / "validator_known_op"
        out_dir.mkdir(parents=True, exist_ok=True)
        probe_src = out_dir / "validator_diag_single_probe.c"
        probe_src.write_text(vdp._PROBE_SRC, encoding="utf-8")
        sources = [
            _REPO_ROOT / "driver" / "common" / "litenpu_plan_loader.c",
            *_validator_sources(),
        ]
        sources.append(
            _REPO_ROOT / "driver" / "common" / "litenpu_reloc_binding.c"
        )
        sources.append(probe_src)
        objs: list[Path] = []
        for src in sources:
            obj = out_dir / (src.stem + ".o")
            proc = _run_cmd([
                *self.cc, "-std=c99", "-Wall", "-Wextra", "-Werror",
                "-I", str(self.include_dir), "-c", str(src), "-o", str(obj),
            ])
            self.assertEqual(proc.returncode, 0, f"{src}:\n{proc.stderr}")
            objs.append(obj)
        probe_bin = out_dir / "validator_diag_single_probe"
        link_proc = _run_cmd([
            *self.cc, *(str(obj) for obj in objs), "-o", str(probe_bin),
        ])
        self.assertEqual(link_proc.returncode, 0, link_proc.stderr)

        def run_probe(pkg: bytes, geom, avail: int, dmask: int,
                      flags: int, mode: int) -> dict[str, str]:
            header = struct.pack(
                "<IIIIIIQ",
                len(pkg),
                int(avail) & 0xFFFFFFFF,
                int(dmask) & 0xFFFFFFFF,
                int(flags) & 0xFFFFFFFF,
                1 if geom is not None else 0,
                int(mode),
                0,
            )
            payload = header + pkg
            if geom is not None:
                payload += geom.pack()
            proc = subprocess.run(
                [str(probe_bin)],
                input=payload,
                cwd=str(_REPO_ROOT),
                capture_output=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
            return dict(
                line.split("=", 1)
                for line in proc.stdout.decode("utf-8", "replace").splitlines()
                if "=" in line
            )

        cfg = HardwareConfig(features=HWFeature.CORE_BASE)
        compiled = pb.compile_onnx_to_v6_package(
            vdp._build_qdq_gemm_onnx(), hw_config=cfg
        )
        parsed = compiled.parsed
        geom = ps.hw_geometry_from_hw_config(cfg)
        avail = int(cfg.feature_mask)
        dmask = int(cfg.dtype_mask)
        chdr = pp.unpack_constants_header(parsed.constants)
        op_off = int(chdr.op_records_offset)
        recs = list(pp.unpack_op_records(
            parsed.constants[op_off:op_off + int(chdr.op_records_size)],
            int(chdr.record_count),
        ))
        consts_base = bytearray(parsed.constants)
        canonical_codes = sorted(code for _name, code in _P8S2_CANONICAL)
        self.assertEqual(len(canonical_codes), 32)
        self.assertEqual(int(OpType.SOFTMAX.value), 24)
        self.assertEqual(int(OpType.SOFTMAX_FP32.value), 24)
        canonical_set = set(canonical_codes)
        const_off = int(vdp._entry_for(
            compiled.pkg_bytes, ps.SECTION_ID_CONSTANTS
        )["offset"])
        expected_field = const_off + int(chdr.op_records_offset) + int(
            pp.OP_RECORD_OFFSETS["op_type"]
        )
        unknown_diag_hexes: set[str] = set()
        # All 32 canonical codes accepted; representative unknown/reserved/gap codes
        # rejected with the exact diag payload. The full 0..255 sweep through the same
        # probe is recorded by P8.S7 partB; the generated header's all-256 behavior is
        # covered in test_01 above.
        unknown_samples = sorted(
            set(range(6, 16)) | {42, 43, 127, 128, 254, 255}
        )
        checked_codes = canonical_codes + unknown_samples
        for op_type in checked_codes:
            consts = bytearray(consts_base)
            recs2 = list(recs)
            recs2[0] = replace(recs[0], op_type=op_type)
            packed = pp.pack_op_records(recs2)
            consts[op_off:op_off + len(packed)] = packed
            pkg = ps.build_v6_package(parsed.plan, constants=bytes(consts))
            f0 = run_probe(pkg, geom, avail, dmask, 1, 0)
            f1 = run_probe(pkg, geom, avail, dmask, 1, 1)
            f2 = run_probe(pkg, geom, avail, dmask, 1, 2)
            self.assertEqual(f0["rc"], f1["rc"], op_type)
            self.assertEqual(f0["rc"], f2["rc"], op_type)
            self.assertEqual(f0["diag_hex"], f2["diag_hex"], op_type)
            rc = int(f0["rc"])
            if op_type in canonical_set:
                self.assertEqual(rc, 0, (op_type, f0))
            else:
                self.assertEqual(rc, int(ps.LP_ERR_BAD_PACKAGE), (op_type, f0))
                self.assertEqual(int(f0["diag_code"]), int(ps.LP_ERR_BAD_PACKAGE))
                self.assertEqual(int(f0["diag_section"]), int(ps.SECTION_ID_CONSTANTS))
                self.assertEqual(int(f0["diag_step"]), 0xFFFFFFFF)
                self.assertEqual(int(f0["diag_tile"]), 0xFFFFFFFF)
                self.assertEqual(int(f0["diag_field"]), expected_field)
                self.assertEqual(int(f0["diag_expected"]), 41)
                self.assertEqual(int(f0["diag_actual"]), op_type)
                unknown_diag_hexes.add(f0["diag_hex"])
        self.assertEqual(len(unknown_diag_hexes), len(unknown_samples))
        # Alias acceptance: 0x18 is in the accepted canonical code set and maps to
        # SOFTMAX_FP32; SOFTMAX is an alias, not a separate code value.
        self.assertIn(int(OpType.SOFTMAX), canonical_set)
        self.assertEqual(
            dict(_P8S2_CANONICAL)["SOFTMAX_FP32"], int(OpType.SOFTMAX)
        )


if __name__ == "__main__":
    unittest.main()
