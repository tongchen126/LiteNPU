#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 3A oracle-independence checks (AST + frozen golden corpus provenance).

Enforces the architectural rule that the numpy golden oracle
(`compiler/emulator.py`) is independent of runtime layout primitives, the v6
plan builder/layout-normalize/payload schema, driver layout modules, and the
mock plan runtime/executor.  Also verifies that frozen golden expectations are
read-only data generated from the numpy oracle rather than runtime layout
primitives.
"""

from __future__ import annotations

import ast
import json
import hashlib
from pathlib import Path
import subprocess
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_EMULATOR_REL = Path("compiler") / "emulator.py"
_EMULATOR_MATH_REL = Path("compiler") / "emulator_math.py"
_ORACLE_RELS = (_EMULATOR_REL, _EMULATOR_MATH_REL)
_GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
_GOLDEN_TEST_REL = Path("test") / "test_golden_corpus.py"

# Forbidden module prefixes for the clean-room v6 oracle.  The oracle must decode package bytes
# entirely itself using only stdlib/numpy + pure constants/types from litenpu.common + its private
# emulator_math module: no compiler plan/pass/emitter/normalizer/packer/lowering/onnx_frontend
# modules, no ONNX imports, and no runtime layout helpers.
FORBIDDEN_ORACLE_MODULES: tuple[str, ...] = (
    "litenpu.driver",
    "litenpu.driver.common",
    "litenpu.driver.common.layout",
    "litenpu.adapters",
    "litenpu.compiler.plan_ir",
    "litenpu.compiler.plan_emitter",
    "litenpu.compiler.plan_builder",
    "litenpu.compiler.plan_builder_module",
    "litenpu.compiler.plan_payload",
    "litenpu.compiler.plan_schema",
    "litenpu.compiler.layout_normalize",
    "litenpu.compiler.desc_layout",
    "litenpu.compiler.packer",
    "litenpu.compiler.lowering",
    "litenpu.compiler.lowering_context",
    "litenpu.compiler.lowering_passes",
    "litenpu.compiler.passes",
    "litenpu.compiler.compiler_diagnostics",
    "litenpu.compiler.onnx_frontend",
    "litenpu.compiler.frontend_onnx",
    "litenpu.compiler.ir",
    "litenpu.compiler.geometry",
    "litenpu.compiler.capabilities",
    "litenpu.layout",
    "litenpu.test.harness.mock_plan_runtime",
    "test.harness.mock_plan_runtime",
    "test.harness.pipeline",
    "mock_plan_runtime",
    "litenpu_driver",
    "litenpu_layout",
    "litenpu_plan",
    "onnx",
    "onnxruntime",
)

# Golden generator/verifier source guards.  Golden tooling may call the public
# `litenpu.compiler.compile_onnx_to_package` compile API plus the independent oracle, but must
# not import compiler.packer/plan/pass/emitter/normalizer/lowering or runtime-layout internals.
FORBIDDEN_GOLDEN_MODULES: tuple[str, ...] = FORBIDDEN_ORACLE_MODULES

FORBIDDEN_ORACLE_SYMBOLS: frozenset[str] = frozenset({
    "plan_builder",
    "layout_normalize",
    "layout_normalize_full",
    "desc_layout",
    "plan_payload",
    "plan_schema",
    "plan_ir",
    "plan_emitter",
    "NormalizedPlan",
    "NormalizedStep",
    "emit_step_templates",
    "parse_package",
    "unpack_package_io_bindings",
    "MockPlanRuntime",
    "MockPlanResult",
    "run_mock_plan",
    "execute_mock_plan",
    "execute_v6_package",
    "run_mockplan_tier",
    "load_v6_package",
    "relocate_templates",
    "apply_relocations",
    "ComputePayload",
    "GemmParams",
    "TileTemplate",
    "EpilogueRecord",
    "build_v6_plan_from_compiled",
    "build_v6_plan_from_graph_ir",
    "serialize_v6_plan",
    "build_v6_package_from_onnx",
    "compile_onnx_to_v6_package",
    "plan_budget_breakdown",
    "plan_budget_bytes",
})

# Pure constants/enums/data structures permitted from `litenpu.common` in the clean-room oracle.
ORACLE_ALLOWED_COMMON_SYMBOLS: frozenset[str] = frozenset({
    "D2S_FLAG_CRD",
    "D2S_FLAG_S2D",
    "GATHER_R0_CONST_INDICES",
    "GATHER_R0_WEIGHT_TABLE",
    "IO_DIR_INPUT",
    "IO_DIR_OUTPUT",
    "IO_DIR_STATE_INOUT",
    "IO_LAYOUT_NCHW",
    "IO_LAYOUT_NCL",
    "IO_PREPACK_CH_PAD_NHWC",
    "IO_PREPACK_NONE",
    "LITENPU_ALIGN_BYTES",
    "LITENPU_PAD64_CONFLICT_MOD",
    "LITENPU_PAD64_EXTRA_BYTES",
    "LITENPU_PAD64_MIN_STRIDE",
    "LOWBIT_GROUP_ENTRY_BYTES",
    "LOWBIT_GROUP_SIZES",
    "PAD_MODE_EDGE",
    "PAD_MODE_REFLECT",
    "R0_PAD64_IN2",
    "REDUCE_MODE_MAX",
    "REDUCE_MODE_MIN",
    "RESIZE_COORD_ALIGN_CORNERS",
    "RESIZE_COORD_ASYMMETRIC",
    "RESIZE_MODE_BILINEAR",
    "SOFTMAX_R0_CAUSAL_MASK",
    "SUBFLAG_AXIS_H",
    "SUBFLAG_AXIS_W",
    "SUBFLAG_DECONV_INTERLEAVE",
    "SUBFLAG_IN2_UINT8",
    "SUBFLAG_POOL_EXCLUDE_PAD",
    "SUBFLAG_PRE_LUT_UINT8",
    "SUBFLAG_STRIDED_IN2",
    "TRANSPOSE_SUBOP_MAT2D",
    "TRANSPOSE_SUBOP_SWAP_MID",
    "ChannelEpilogue",
    "DType",
    "HWFeature",
    "HardwareConfig",
    "LayerFlags",
    "OpType",
})

# Explicit shared function-level math/packing/stride/quantization/geometry symbols forbidden
# in oracle modules even if a future refactor broadens the common import surface.
# Covers every top-level function in `common.py` and `compiler/onnx_frontend/utils.py`.
ORACLE_FORBIDDEN_SHARED_SYMBOLS: frozenset[str] = frozenset({
    "_compute_clamp_bounds_for_dtype",
    "_dtype_from_np",
    "_dtype_from_onnx_elem",
    "_dtypes_from_mask",
    "_eval_norm_rows_common",
    "_extract_value_dtypes",
    "_extract_value_shapes",
    "_from_s8_for_dtype",
    "_get_attr",
    "_hw_cfg_manifest_decode_bool",
    "_hw_cfg_manifest_decode_dtype_mask",
    "_hw_cfg_manifest_decode_feature_mask",
    "_hw_cfg_manifest_decode_features",
    "_hw_cfg_manifest_decode_int",
    "_hw_cfg_manifest_decode_small_ram_style",
    "_hw_cfg_manifest_decode_supported_dtypes",
    "_hw_cfg_manifest_decode_w4_dsp_lanes",
    "_hw_cfg_manifest_encode_bool",
    "_hw_cfg_manifest_encode_features",
    "_hw_cfg_manifest_encode_int",
    "_hw_cfg_manifest_encode_small_ram_style",
    "_hw_cfg_manifest_encode_supported_dtypes",
    "_hw_cfg_manifest_encode_w4_dsp_lanes",
    "_hw_cfg_manifest_manifest_value",
    "_hw_cfg_manifest_paired_int",
    "_load_contract_gen",
    "_load_hw_desc_contract_gen",
    "_load_plan_contract_gen",
    "_make_nonlinear_fn",
    "_np_dtype_for",
    "_onnx_shape_to_nhwc",
    "_read_hw_cfg_onchip_bytes",
    "_read_hw_cfg_ordered",
    "_read_hw_cfg_split_lo_hi",
    "_resize_coord_q16",
    "_scalar_zp",
    "_sdiv_round_half_away",
    "_seq_logical_to_nhwc",
    "_to_s8",
    "_toposort_nodes",
    "_validate_hw_config_manifest_keys",
    "align_up",
    "anti_conflict_row_stride",
    "build_lut_256",
    "compute_crc32",
    "compute_group_quant_params",
    "compute_layernorm_quantized",
    "compute_norm_epilogue_params",
    "compute_rmsnorm_quantized",
    "compute_softmax_lut_quantized",
    "compute_w4_per_channel_params",
    "dequantize_output",
    "derive_dtypes_for_features",
    "dtype_element_bytes",
    "eval_depth_to_space",
    "eval_groupnorm_integer",
    "eval_layernorm_rows_from_params",
    "eval_prelu_integer",
    "eval_reduce_integer",
    "eval_resize_bilinear_q16",
    "eval_rmsnorm_rows_from_params",
    "eval_softmax_rows_from_params",
    "eval_w4_gemm_from_params",
    "eval_w4_group_gemm_from_params",
    "eval_where_bytes",
    "get_build_dir",
    "get_tool_env",
    "get_vivado_bin",
    "io_binding_logical_channels",
    "io_binding_logical_rows",
    "io_binding_requires_prepack",
    "io_binding_storage_bytes",
    "is_w4_double_k",
    "isqrt_u64",
    "load_hw_config_from_dir",
    "load_local_env",
    "load_repo_env",
    "needs_anti_conflict_pad64",
    "pack_addr_space_cfg",
    "pack_flags_word",
    "pack_group_quant_header",
    "pack_int4_nibbles",
    "pack_norm_epilogue_records",
    "pack_quant_word",
    "pack_spatial_im2col_weights_w4_to_tiles",
    "pack_spatial_window_5b",
    "pack_topology_info",
    "pack_w4_ktile_bytes",
    "pack_weights_w4_to_tiles",
    "prepack_io_bytes",
    "quantize_input_nchw_to_nhwc",
    "quantize_input_sequence",
    "quantize_multiplier",
    "read_board_constant",
    "requantize_int32",
    "resolve_jtag_cable",
    "serialize_hw_config_manifest",
    "unpack_group_quant_header",
    "unpack_int4_nibbles",
    "unpack_w4_ktile_bytes",
    "unpack_weights_w4_from_tiles",
    "w4_ntile_weight_bytes",
})

DYNAMIC_IMPORT_CALLS: frozenset[str] = frozenset({"__import__", "import_module"})

# Dynamic execution/import identifiers forbidden in clean-room oracle modules.
ORACLE_FORBIDDEN_DYNAMIC_NAMES: frozenset[str] = frozenset({
    "eval",
    "exec",
    "compile",
    "__import__",
    "import_module",
    "__builtins__",
})

ORACLE_FORBIDDEN_RUNTIME_MODULES: tuple[str, ...] = ("builtins", "importlib")

PURE_GENERATED_ORACLE_MODULE = "litenpu.compiler._plan_contract_gen"


def _oracle_generated_symbol_allowed(name: str) -> bool:
    """Generated pure constants module exposes only LP_*/LITENPU_* data constants."""
    return name.startswith(("LP_", "LITENPU_"))


ORACLE_ALLOWED_MODULE_PATHS: frozenset[str] = frozenset({
    "litenpu",
    "litenpu.common",
    "litenpu.compiler",
    "litenpu.compiler.emulator_math",
    # P8.S2 generated pure constants module (no imports/functions/shared math).
    PURE_GENERATED_ORACLE_MODULE,
})

FRESH_IMPORT_FORBIDDEN_MODULES: tuple[str, ...] = (
    "litenpu.compiler.plan_ir",
    "litenpu.compiler.plan_emitter",
    "litenpu.compiler.plan_builder",
    "litenpu.compiler.plan_payload",
    "litenpu.compiler.plan_schema",
    "litenpu.compiler.layout_normalize",
    "litenpu.compiler.desc_layout",
    "litenpu.compiler.packer",
    "litenpu.compiler.lowering",
    "litenpu.compiler.lowering_context",
    "litenpu.compiler.lowering_passes",
    "litenpu.compiler.passes",
    "litenpu.compiler.compiler_diagnostics",
    "litenpu.compiler.onnx_frontend",
    "litenpu.compiler.frontend_onnx",
    "litenpu.compiler.ir",
    "litenpu.compiler.geometry",
    "litenpu.compiler.capabilities",
    "litenpu.driver",
    "test.harness.mock_plan_runtime",
    "onnx",
    "onnxruntime",
)

FRESH_IMPORT_ALLOWED_MODULES: tuple[str, ...] = (
    "numpy",
    "litenpu.common",
    "litenpu.compiler",
    "litenpu.compiler.emulator",
    "litenpu.compiler.emulator_math",
    "litenpu.compiler._plan_contract_gen",
)

_FRESH_IMPORT_PROBE = "\n".join([
    "import json",
    "import sys",
    "import litenpu.compiler.emulator as emulator",
    "exposed = {}",
    "for name in ('GoldenTileEmulator', 'emulate_single_tile'):",
    "    obj = getattr(emulator, name, None)",
    "    exposed[name] = {",
    "        'present': obj is not None,",
    "        'callable': callable(obj),",
    "        'module': getattr(obj, '__module__', None),",
    "    }",
    "payload = {",
    "    'file': emulator.__file__,",
    "    'loaded': sorted(sys.modules),",
    "    'exposed': exposed,",
    "}",
    "print(json.dumps(payload))",
])


def _module_forbidden(module: str, forbidden: tuple[str, ...]) -> str | None:
    mod = module.strip()
    for bad in forbidden:
        if mod == bad or mod.startswith(bad + "."):
            return bad
        # Catch path-like or embedded relative references (e.g. driver/common/layout).
        if bad in mod:
            return bad
    return None


def _module_prefix_forbidden(module: str, forbidden: tuple[str, ...]) -> str | None:
    """Strict module-path prefix match (no substring match on symbol names)."""
    mod = module.strip()
    for bad in forbidden:
        if mod == bad or mod.startswith(bad + "."):
            return bad
    return None


_ORACLE_TOP_LEVEL_PACKAGES: frozenset[str] = frozenset({
    "compiler", "core", "soc", "software", "driver", "frontend", "adapters",
    "targets", "deploy", "bench", "test", "demo", "tools",
})


def _canonical_module(module: str) -> str:
    if not module:
        return ""
    if module == "litenpu" or module.startswith("litenpu."):
        return module
    first = module.split(".", 1)[0]
    if first in _ORACLE_TOP_LEVEL_PACKAGES:
        return "litenpu." + module
    return module


def _resolve_import_from_base(rel_path: str, node: ast.ImportFrom) -> tuple[str, str]:
    """Return `(raw_base, canonical_base)` for an ImportFrom node (absolute/relative)."""
    if node.level == 0:
        raw = node.module or ""
        return raw, _canonical_module(raw)
    file_parts = list(Path(rel_path).parts)
    pkg_parts = ["litenpu", *file_parts[:-1]]
    up = max(0, node.level - 1)
    if up:
        pkg_parts = [] if up >= len(pkg_parts) else pkg_parts[:-up]
    base_parts = list(pkg_parts)
    if node.module:
        base_parts.extend(node.module.split("."))
    raw = "." * node.level + (node.module or "")
    canon = ".".join(part for part in base_parts if part)
    return raw, _canonical_module(canon)


def _oracle_module_forbidden_prefix(
    path: str,
    forbidden_modules: tuple[str, ...] = FORBIDDEN_ORACLE_MODULES,
) -> str | None:
    matched = _module_prefix_forbidden(path, forbidden_modules)
    if matched is not None:
        return matched
    return _module_prefix_forbidden(path, ORACLE_FORBIDDEN_RUNTIME_MODULES)


def _oracle_is_tracked_module_path(
    path: str,
    forbidden_modules: tuple[str, ...] = FORBIDDEN_ORACLE_MODULES,
) -> bool:
    return (
        path == "litenpu"
        or path.startswith("litenpu.")
        or _oracle_module_forbidden_prefix(path, forbidden_modules) is not None
    )


def _oracle_is_private_math_path(path: str) -> bool:
    return path == "litenpu.compiler.emulator_math" or path.startswith(
        "litenpu.compiler.emulator_math."
    )


def _oracle_module_bindings(
    rel_path: str,
    tree: ast.AST,
    forbidden_modules: tuple[str, ...] = FORBIDDEN_ORACLE_MODULES,
) -> dict[str, str]:
    """Collect local names bound to module paths relevant to the oracle guard."""
    bindings: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                canon = _canonical_module(alias.name)
                if alias.asname:
                    if _oracle_is_tracked_module_path(canon, forbidden_modules):
                        bindings[alias.asname] = canon
                else:
                    root = alias.name.split(".", 1)[0]
                    canon_root = _canonical_module(root)
                    if _oracle_is_tracked_module_path(canon_root, forbidden_modules):
                        bindings[root] = canon_root
        elif isinstance(node, ast.ImportFrom):
            _raw, base = _resolve_import_from_base(rel_path, node)
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                candidate = f"{base}.{alias.name}" if base else alias.name
                if base in ("litenpu.common", "litenpu.compiler.emulator_math", "litenpu.compiler._plan_contract_gen"):
                    continue
                if base == "litenpu":
                    if alias.name in ("common", "compiler") or alias.name in _ORACLE_TOP_LEVEL_PACKAGES:
                        bindings[local] = candidate
                    continue
                if base == "litenpu.compiler":
                    bindings[local] = candidate
                    continue
                if base.startswith("litenpu."):
                    bindings[local] = candidate
                    continue
                if _oracle_is_tracked_module_path(candidate, forbidden_modules):
                    bindings[local] = candidate
    return bindings


def _oracle_attr_chain(node: ast.AST) -> tuple[str, list[str]] | None:
    attrs: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        attrs.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    attrs.reverse()
    return cur.id, attrs


def _oracle_is_getattr_call(node: ast.Call) -> bool:
    func = node.func
    return (
        (isinstance(func, ast.Name) and func.id == "getattr")
        or (isinstance(func, ast.Attribute) and func.attr == "getattr")
    )


def _oracle_alias_path(node: ast.AST, bindings: dict[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        return bindings.get(node.id)
    chain = _oracle_attr_chain(node)
    if chain is None:
        return None
    root, attrs = chain
    base = bindings.get(root)
    if base is None:
        return None
    return ".".join([base, *attrs]) if attrs else base


def analyze_python_imports(
    source: str,
    *,
    forbidden_modules: tuple[str, ...],
    oracle_shared_guard: bool = False,
    rel_path: str = "compiler/emulator.py",
) -> list[str]:
    """Return violations for forbidden imports/references/dynamic imports in Python source."""
    tree = ast.parse(source)
    violations: list[str] = []
    bindings = (
        _oracle_module_bindings(rel_path, tree, forbidden_modules)
        if oracle_shared_guard else {}
    )
    parents: dict[ast.AST, ast.AST] = {}
    if oracle_shared_guard:
        for parent_node in ast.walk(tree):
            for child in ast.iter_child_nodes(parent_node):
                parents[child] = parent_node
    common_or_litenpu = ("litenpu", "litenpu.common")

    def chain_violations(line: int, base: str, attrs: list[str]) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        display_path = ".".join([base, *attrs]) if attrs else base
        if base.startswith("litenpu.") and (
            base not in ORACLE_ALLOWED_MODULE_PATHS and not _oracle_is_private_math_path(base)
        ):
            out.append((
                f"attribute access to non-oracle litenpu module {display_path!r} at line {line}",
                display_path,
            ))
            return out
        bad_base = _oracle_module_forbidden_prefix(base, forbidden_modules)
        if bad_base is not None:
            out.append((
                f"attribute access to forbidden module {display_path!r} (forbidden {bad_base!r}) "
                f"at line {line}",
                display_path,
            ))
            return out
        current = base
        for attr in attrs:
            next_path = f"{current}.{attr}" if current else attr
            bad = _oracle_module_forbidden_prefix(next_path, forbidden_modules)
            if bad is not None:
                out.append((
                    f"attribute access to forbidden module {next_path!r} (forbidden {bad!r}) "
                    f"at line {line}",
                    next_path,
                ))
                return out
            if current == "litenpu.common":
                if attr not in ORACLE_ALLOWED_COMMON_SYMBOLS:
                    out.append((
                        f"attribute access to non-whitelisted shared litenpu.common symbol "
                        f"{attr!r} at line {line}",
                        attr,
                    ))
                return out
            if current == "litenpu":
                if next_path == "litenpu.common":
                    current = next_path
                    continue
                if next_path == "litenpu.compiler":
                    current = next_path
                    continue
                if attr in ORACLE_ALLOWED_COMMON_SYMBOLS:
                    return out
                out.append((
                    f"attribute access to non-whitelisted litenpu symbol {attr!r} "
                    f"at line {line}",
                    attr,
                ))
                return out
            if current == "litenpu.compiler":
                if next_path == "litenpu.compiler.emulator_math" or next_path in ORACLE_ALLOWED_MODULE_PATHS:
                    current = next_path
                    continue
                out.append((
                    f"attribute access to non-oracle compiler module {next_path!r} "
                    f"at line {line}",
                    next_path,
                ))
                return out
            if _oracle_is_private_math_path(current):
                return out
            if current == PURE_GENERATED_ORACLE_MODULE:
                # Generated pure constants module: only direct LP_*/LITENPU_* constants.
                if not _oracle_generated_symbol_allowed(attr):
                    out.append((
                        f"attribute access to non-constant generated symbol {attr!r} "
                        f"from {current!r} at line {line}",
                        attr,
                    ))
                return out
            if current.startswith("litenpu.") or _oracle_module_forbidden_prefix(
                current, forbidden_modules
            ) is not None:
                out.append((
                    f"attribute access to non-oracle/forbidden module {current!r} "
                    f"at line {line}",
                    current,
                ))
                return out
            current = next_path
        if current in ("litenpu", "litenpu.common"):
            out.append((
                f"{current} module object leaked in oracle at line {line}",
                current,
            ))
        elif current in ("litenpu.compiler", "litenpu.compiler.common"):
            out.append((
                f"{current} module object leaked in oracle at line {line}",
                current,
            ))
        return out

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for mod_candidate in (alias.name, _canonical_module(alias.name)):
                    bad = _module_forbidden(mod_candidate, forbidden_modules)
                    if bad is not None:
                        violations.append(
                            f"import {alias.name!r} (forbidden {bad!r}) "
                            f"at line {getattr(node, 'lineno', 0)}"
                        )
                        break
                canon = _canonical_module(alias.name)
                if oracle_shared_guard:
                    bad_rt = _module_prefix_forbidden(canon, ORACLE_FORBIDDEN_RUNTIME_MODULES)
                    if bad_rt is not None:
                        violations.append(
                            f"import {alias.name!r} (forbidden {bad_rt!r}) "
                            f"at line {getattr(node, 'lineno', 0)}"
                        )
                if oracle_shared_guard and canon.startswith("litenpu.") and (
                    canon not in ORACLE_ALLOWED_MODULE_PATHS
                    and not _oracle_is_private_math_path(canon)
                    and _module_prefix_forbidden(canon, forbidden_modules) is None
                ):
                    violations.append(
                        f"import {canon!r} non-oracle litenpu module forbidden in oracle "
                        f"at line {getattr(node, 'lineno', 0)}"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            raw_base, base_canon = _resolve_import_from_base(rel_path, node)
            for mod_candidate in (mod, base_canon, raw_base):
                if not mod_candidate:
                    continue
                bad = _module_forbidden(mod_candidate, forbidden_modules)
                if bad is not None:
                    violations.append(
                        f"from {mod_candidate!r} import ... (forbidden {bad!r}) "
                        f"at line {getattr(node, 'lineno', 0)}"
                    )
                    break
            is_common_from = base_canon == "litenpu.common"
            is_top_litenpu_from = base_canon == "litenpu"
            is_litenpu_base = base_canon == "litenpu" or base_canon.startswith("litenpu.")
            if oracle_shared_guard:
                bad_rt = _module_prefix_forbidden(base_canon, ORACLE_FORBIDDEN_RUNTIME_MODULES)
                if bad_rt is not None:
                    violations.append(
                        f"from {base_canon!r} import ... (forbidden {bad_rt!r}) "
                        f"at line {getattr(node, 'lineno', 0)}"
                    )
            if oracle_shared_guard and base_canon.startswith("litenpu.") and (
                base_canon not in ORACLE_ALLOWED_MODULE_PATHS
                and not _oracle_is_private_math_path(base_canon)
                and _module_prefix_forbidden(base_canon, forbidden_modules) is None
            ):
                violations.append(
                    f"from {base_canon!r} imports non-oracle litenpu module "
                    f"at line {getattr(node, 'lineno', 0)}"
                )
            if oracle_shared_guard and any(alias.name == "*" for alias in node.names) and (
                is_litenpu_base
                or _oracle_module_forbidden_prefix(base_canon, forbidden_modules) is not None
            ):
                violations.append(
                    f"star import from {base_canon!r} forbidden in oracle "
                    f"at line {getattr(node, 'lineno', 0)}"
                )
            for alias in node.names:
                if alias.name in FORBIDDEN_ORACLE_SYMBOLS:
                    violations.append(
                        f"from {mod!r} imports forbidden symbol {alias.name!r} "
                        f"at line {getattr(node, 'lineno', 0)}"
                    )
                if alias.name != "*":
                    candidate = f"{base_canon}.{alias.name}" if base_canon else alias.name
                    bad_child = _module_prefix_forbidden(candidate, forbidden_modules)
                    if bad_child is None and oracle_shared_guard:
                        bad_child = _oracle_module_forbidden_prefix(candidate, forbidden_modules)
                    if bad_child is not None:
                        violations.append(
                            f"from {base_canon!r} imports forbidden module/symbol "
                            f"{alias.name!r} ({bad_child!r}) at line {getattr(node, 'lineno', 0)}"
                        )
                if oracle_shared_guard:
                    if alias.name == "*":
                        continue
                    if is_common_from:
                        if alias.name not in ORACLE_ALLOWED_COMMON_SYMBOLS:
                            violations.append(
                                f"from 'litenpu.common' imports non-whitelisted shared symbol "
                                f"{alias.name!r} at line {getattr(node, 'lineno', 0)}"
                            )
                    elif is_top_litenpu_from:
                        if alias.name in ("common", "compiler"):
                            continue
                        if alias.name not in ORACLE_ALLOWED_COMMON_SYMBOLS:
                            violations.append(
                                f"from 'litenpu' imports non-whitelisted shared symbol "
                                f"{alias.name!r} at line {getattr(node, 'lineno', 0)}"
                            )
                    elif base_canon == "litenpu.compiler":
                        candidate = f"{base_canon}.{alias.name}"
                        if alias.name == "emulator_math" or candidate in ORACLE_ALLOWED_MODULE_PATHS:
                            continue
                        if _oracle_module_forbidden_prefix(candidate, forbidden_modules) is None:
                            violations.append(
                                f"from 'litenpu.compiler' imports non-oracle compiler "
                                f"module/symbol {alias.name!r} at line {getattr(node, 'lineno', 0)}"
                            )
                        elif alias.name in ORACLE_FORBIDDEN_SHARED_SYMBOLS:
                            violations.append(
                                f"from {base_canon!r} imports shared math/packing/geometry "
                                f"symbol {alias.name!r} at line {getattr(node, 'lineno', 0)}"
                            )
                    elif base_canon == "litenpu.compiler.emulator_math":
                        continue
                    elif base_canon == PURE_GENERATED_ORACLE_MODULE:
                        if not _oracle_generated_symbol_allowed(alias.name):
                            violations.append(
                                f"from {base_canon!r} imports non-constant generated symbol "
                                f"{alias.name!r} at line {getattr(node, 'lineno', 0)}"
                            )
                    elif (
                        alias.name in ORACLE_FORBIDDEN_SHARED_SYMBOLS
                        and base_canon != "litenpu.compiler.emulator_math"
                    ):
                        violations.append(
                            f"from {base_canon!r} imports shared math/packing/geometry symbol "
                            f"{alias.name!r} at line {getattr(node, 'lineno', 0)}"
                        )
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_ORACLE_SYMBOLS:
                violations.append(f"reference to forbidden symbol {node.id!r} at line {getattr(node, 'lineno', 0)}")
            if (
                node.id in DYNAMIC_IMPORT_CALLS
                or (oracle_shared_guard and node.id in ORACLE_FORBIDDEN_DYNAMIC_NAMES)
            ):
                violations.append(
                    f"dynamic import/eval call {node.id!r} at line {getattr(node, 'lineno', 0)}"
                )
            if oracle_shared_guard and node.id in bindings:
                base = bindings[node.id]
                parent = parents.get(node)
                if isinstance(parent, ast.Attribute) and parent.value is node:
                    continue
                if (
                    isinstance(parent, ast.Call)
                    and _oracle_is_getattr_call(parent)
                    and parent.args
                    and parent.args[0] is node
                ):
                    continue
                if not _oracle_is_tracked_module_path(base, forbidden_modules):
                    continue
                if _oracle_is_private_math_path(base):
                    continue
                if base in common_or_litenpu:
                    violations.append(
                        f"oracle module alias {node.id!r} ({base}) used outside direct "
                        f"allowlisted attribute access at line {getattr(node, 'lineno', 0)}"
                    )
                else:
                    violations.append(
                        f"oracle non-oracle/forbidden module alias {node.id!r} ({base}) "
                        f"used at line {getattr(node, 'lineno', 0)}"
                    )
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ORACLE_SYMBOLS:
                violations.append(f"attribute reference to forbidden symbol {node.attr!r} at line {getattr(node, 'lineno', 0)}")
            if (
                node.attr in DYNAMIC_IMPORT_CALLS
                or (oracle_shared_guard and node.attr in ORACLE_FORBIDDEN_DYNAMIC_NAMES)
            ):
                violations.append(
                    f"dynamic import/eval call {node.attr!r} at line {getattr(node, 'lineno', 0)}"
                )
            if oracle_shared_guard:
                chain = _oracle_attr_chain(node)
                parent = parents.get(node)
                is_inner_attr = isinstance(parent, ast.Attribute) and parent.value is node
                root_base = bindings.get(chain[0]) if chain is not None else None
                is_module_alias_chain = (
                    chain is not None
                    and root_base is not None
                    and _oracle_is_tracked_module_path(root_base, forbidden_modules)
                )
                own_private_chain = (
                    chain is not None
                    and root_base is not None
                    and _oracle_is_private_math_path(root_base)
                )
                if not is_inner_attr and is_module_alias_chain:
                    assert chain is not None and root_base is not None
                    for msg, _sym in chain_violations(
                        getattr(node, "lineno", 0), root_base, chain[1]
                    ):
                        violations.append(msg)
                if not is_module_alias_chain and not own_private_chain:
                    if node.attr in ORACLE_FORBIDDEN_SHARED_SYMBOLS:
                        violations.append(
                            f"attribute reference to shared math/packing/geometry symbol "
                            f"{node.attr!r} at line {getattr(node, 'lineno', 0)}"
                        )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in FORBIDDEN_ORACLE_SYMBOLS:
                violations.append(
                    f"string reference to forbidden symbol {node.value!r} at line {getattr(node, 'lineno', 0)}"
                )
            if oracle_shared_guard and node.value in ORACLE_FORBIDDEN_SHARED_SYMBOLS:
                violations.append(
                    f"string reference to shared math/packing/geometry symbol {node.value!r} "
                    f"at line {getattr(node, 'lineno', 0)}"
                )
        elif (
            oracle_shared_guard
            and isinstance(node, ast.Call)
            and _oracle_is_getattr_call(node)
            and node.args
        ):
            target = _oracle_alias_path(node.args[0], bindings)
            if target is None:
                continue
            attr_name = "<dynamic>"
            if (
                len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
            ):
                attr_name = node.args[1].value
            bad = _oracle_module_forbidden_prefix(target, forbidden_modules)
            if bad is not None:
                violations.append(
                    f"getattr on forbidden module {target!r} ({attr_name!r}) "
                    f"(forbidden {bad!r}) at line {getattr(node, 'lineno', 0)}"
                )
            elif target in common_or_litenpu:
                violations.append(
                    f"getattr on oracle module alias {target!r} ({attr_name!r}) "
                    f"is forbidden at line {getattr(node, 'lineno', 0)}"
                )
            elif _oracle_is_tracked_module_path(target, forbidden_modules):
                violations.append(
                    f"getattr on oracle module alias {target!r} ({attr_name!r}) "
                    f"is forbidden at line {getattr(node, 'lineno', 0)}"
                )
    return violations


def _collect_imported_modules(source: str) -> set[str]:
    tree = ast.parse(source)
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                mods.add(node.module)
    return mods


def _collect_defined_symbols(source: str) -> set[str]:
    tree = ast.parse(source)
    out: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
    return out


class TestOracleIndependence(unittest.TestCase):
    def test_emulator_has_no_forbidden_imports_or_runtime_reuse(self) -> None:
        emulator_path = _REPO_ROOT / _EMULATOR_REL
        math_path = _REPO_ROOT / _EMULATOR_MATH_REL
        self.assertTrue(emulator_path.is_file(), f"missing oracle source {_EMULATOR_REL}")
        self.assertTrue(math_path.is_file(), f"missing private oracle math source {_EMULATOR_MATH_REL}")
        emulator_source = emulator_path.read_text(encoding="utf-8")
        math_source = math_path.read_text(encoding="utf-8")
        # Ensure we are parsing the real non-trivial oracle implementation.
        self.assertGreater(len(emulator_source.splitlines()), 500)
        self.assertGreater(len(math_source.splitlines()), 200)
        emulator_defined = _collect_defined_symbols(emulator_source)
        self.assertIn("GoldenTileEmulator", emulator_defined)
        self.assertIn("emulate_single_tile", emulator_defined)
        math_defined = _collect_defined_symbols(math_source)
        for moved in (
            "eval_resize_bilinear_q16",
            "eval_depth_to_space",
            "eval_groupnorm_integer",
            "eval_prelu_integer",
            "eval_where_bytes",
            "eval_layernorm_rows_from_params",
            "eval_rmsnorm_rows_from_params",
            "eval_softmax_rows_from_params",
            "eval_w4_gemm_from_params",
            "prepack_io_bytes",
            "io_binding_requires_prepack",
            "io_binding_storage_bytes",
            "align_up",
            "anti_conflict_row_stride",
            "requantize_int32",
            "is_w4_double_k",
            "unpack_int4_nibbles",
            "unpack_weights_w4_from_tiles",
            "w4_ntile_weight_bytes",
        ):
            self.assertIn(moved, math_defined, f"emulator_math.py missing moved helper {moved!r}")

        emulator_imports = _collect_imported_modules(emulator_source)
        # Allowed existing dependencies must be present (proves substantive parse).
        for expected in (
            "numpy",
            "litenpu.common",
            "litenpu.compiler.emulator_math",
        ):
            self.assertIn(expected, emulator_imports, f"emulator.py expected allowed import {expected!r}")
        self.assertNotIn("litenpu.compiler.onnx_frontend.utils", emulator_imports)
        self.assertNotIn("onnx", emulator_imports)

        for rel, source in ((_EMULATOR_REL, emulator_source), (_EMULATOR_MATH_REL, math_source)):
            violations = analyze_python_imports(
                source,
                forbidden_modules=FORBIDDEN_ORACLE_MODULES,
                oracle_shared_guard=True,
            )
            self.assertEqual(
                violations,
                [],
                f"{rel.as_posix()} oracle independence violation(s):\n" + "\n".join(violations),
            )

    def test_p8s2_generated_constants_module_is_pure_data_and_oracle_allowed(self) -> None:
        gen_path = _REPO_ROOT / Path("compiler") / "_plan_contract_gen.py"
        self.assertTrue(gen_path.is_file())
        gen_source = gen_path.read_text(encoding="utf-8")
        gen_tree = ast.parse(gen_source)
        # Generated constants module is pure data: only top-level constant assignments and
        # the trailing `__all__` assignment; no imports/functions/classes/calls/lambdas.
        self.assertTrue(gen_tree.body)
        future_annotation_imports = 0
        for idx, node in enumerate(gen_tree.body):
            if idx == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue  # module docstring
            if isinstance(node, ast.ImportFrom) and node.module == "__future__" and [a.name for a in node.names] == ["annotations"]:
                future_annotation_imports += 1
                continue
            self.assertIsInstance(node, ast.Assign, f"unexpected top-level node {type(node).__name__}")
        self.assertLessEqual(future_annotation_imports, 1)
        forbidden_nodes = (
            ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef,
            ast.ClassDef, ast.Call, ast.Lambda,
        )
        all_export_nodes = set(map(id, ast.walk(gen_tree.body[-1])))  # `__all__ = [...]`
        for node in ast.walk(gen_tree):
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                continue
            if isinstance(node, ast.Call) and id(node) in all_export_nodes:
                continue
            self.assertNotIsInstance(
                node, forbidden_nodes,
                f"generated _plan_contract_gen.py must stay pure constants (found {type(node).__name__})",
            )
        self.assertIn("litenpu.compiler._plan_contract_gen", ORACLE_ALLOWED_MODULE_PATHS)
        positive_sources = (
            "from litenpu.compiler import _plan_contract_gen as pg\nx = pg.LP_CONSTANTS_MAGIC\n",
            "from litenpu.compiler._plan_contract_gen import LP_OP_TYPE_GEMM\nx = LP_OP_TYPE_GEMM\n",
            "from litenpu.compiler import _plan_contract_gen as pg\nx = pg.LP_OP_TYPE_SOFTMAX + pg.LP_OP_RECORD_BYTES\n",
            "from litenpu.compiler._plan_contract_gen import LITENPU_ERR_BAD_MAGIC\nx = LITENPU_ERR_BAD_MAGIC\n",
        )
        from tools import check_layers as cl
        for source in positive_sources:
            with self.subTest(positive=source.strip()):
                self.assertEqual(
                    analyze_python_imports(
                        source,
                        forbidden_modules=FORBIDDEN_ORACLE_MODULES,
                        oracle_shared_guard=True,
                    ),
                    [],
                )
                self.assertEqual(
                    cl._scan_oracle_shared_symbols("compiler/emulator.py", ast.parse(source)),
                    [],
                )
        # Similar-looking non-generated compiler/layout modules (including desc_layout) remain rejected.
        for source in (
            "from litenpu.compiler import desc_layout as d\nx = d.out_stride\n",
            "from litenpu.compiler import plan_payload as p\nx = p.OP_RECORD_MAGIC\n",
            "from litenpu.compiler import _plan_contract_gen as pg\nx = getattr(pg, 'LP_OP_TYPE_GEMM')\n",
            "from litenpu.compiler import _plan_contract_gen as pg\nx = pg.__builtins__\n",
            "from litenpu.compiler import _plan_contract_gen as pg\nx = pg.annotations\n",
            "from litenpu.compiler._plan_contract_gen import __builtins__\nx = __builtins__\n",
        ):
            with self.subTest(negative=source.strip()):
                self.assertNotEqual(
                    analyze_python_imports(
                        source,
                        forbidden_modules=FORBIDDEN_ORACLE_MODULES,
                        oracle_shared_guard=True,
                    ),
                    [],
                )
                self.assertNotEqual(
                    cl._scan_oracle_shared_symbols("compiler/emulator.py", ast.parse(source)),
                    [],
                )

    def test_fresh_process_emulator_import_does_not_load_forbidden_modules(self) -> None:
        # Fresh interpreter catches transitive package imports (e.g. compiler/__init__)
        # that the source-AST check above cannot observe.
        self.assertTrue(FRESH_IMPORT_FORBIDDEN_MODULES)
        completed = subprocess.run(
            [sys.executable, "-c", _FRESH_IMPORT_PROBE],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            completed.returncode,
            0,
            "fresh emulator import probe failed:\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
        )
        lines = completed.stdout.strip().splitlines()
        self.assertTrue(
            lines,
            "fresh emulator import probe produced no output; "
            f"stderr:\n{completed.stderr}",
        )
        try:
            payload = json.loads(lines[-1])
        except json.JSONDecodeError as exc:
            self.fail(
                f"fresh emulator import probe emitted invalid JSON: {exc}\n"
                f"stdout:\n{completed.stdout}"
            )
        self.assertEqual(
            Path(payload["file"]).resolve(),
            (_REPO_ROOT / _EMULATOR_REL).resolve(),
            "fresh process did not import the repository emulator module",
        )
        loaded = set(payload["loaded"])
        # Non-vacuity: the oracle and its allowed dependencies must actually be loaded.
        for expected in FRESH_IMPORT_ALLOWED_MODULES:
            self.assertIn(
                expected,
                loaded,
                f"fresh emulator import missing allowed module {expected!r}",
            )
        exposed = payload["exposed"]
        for symbol in ("GoldenTileEmulator", "emulate_single_tile"):
            meta = exposed.get(symbol, {})
            self.assertTrue(meta.get("present"), f"emulator missing {symbol}")
            self.assertTrue(meta.get("callable"), f"emulator symbol {symbol} is not callable")
            self.assertEqual(meta.get("module"), "litenpu.compiler.emulator")
        for forbidden in FRESH_IMPORT_FORBIDDEN_MODULES:
            matches = sorted(
                module for module in loaded
                if module == forbidden or module.startswith(forbidden + ".")
            )
            self.assertEqual(
                matches,
                [],
                "fresh litenpu.compiler.emulator import loaded forbidden "
                f"module(s): {matches}",
            )
        broad_hits = sorted(
            f"{module} (forbidden {bad})"
            for module in loaded
            for bad in (_module_forbidden(module, FORBIDDEN_ORACLE_MODULES),)
            if bad is not None
        )
        self.assertEqual(
            broad_hits,
            [],
            "fresh litenpu.compiler.emulator import loaded forbidden module(s):\n"
            + "\n".join(broad_hits),
        )

    def test_analyzer_detects_synthetic_forbidden_imports_and_symbols(self) -> None:
        # Negative self-test to prove the oracle check is substantive, not tautological.
        sample = "\n".join([
            "import numpy as np",
            "from litenpu.driver.common.layout import compute_stride",
            "from litenpu.compiler.plan_builder import build_v6_plan_from_compiled",
            "from litenpu.compiler.plan_emitter import emit_step_templates",
            "from litenpu.compiler import layout_normalize",
            "from litenpu.compiler import desc_layout",
            "from litenpu.compiler import plan_payload",
            "from litenpu.compiler.packer import parse_package",
            "from litenpu.compiler.lowering import lower_graph_ir",
            "from litenpu.compiler.onnx_frontend.utils import eval_where_bytes",
            "from test.harness.mock_plan_runtime import MockPlanRuntime",
            "x = MockPlanRuntime",
            "import importlib",
            "importlib.import_module('x')",
        ])
        violations = analyze_python_imports(sample, forbidden_modules=FORBIDDEN_ORACLE_MODULES)
        self.assertGreaterEqual(len(violations), 10)
        joined = "\n".join(violations)
        for token in (
            "litenpu.driver.common.layout",
            "plan_builder",
            "plan_emitter",
            "layout_normalize",
            "desc_layout",
            "plan_payload",
            "packer",
            "lowering",
            "mock_plan_runtime",
            "MockPlanRuntime",
            "onnx_frontend",
            "dynamic import",
        ):
            self.assertIn(token, joined)

    def test_analyzer_enforces_oracle_common_whitelist_and_shared_math_symbols(self) -> None:
        allowed = "\n".join([
            "import numpy as np",
            "from litenpu.common import (",
            "    DType, HWFeature, HardwareConfig, LayerFlags, OpType, ChannelEpilogue,",
            "    LITENPU_ALIGN_BYTES, LOWBIT_GROUP_SIZES, IO_DIR_INPUT, PAD_MODE_EDGE,",
            "    SUBFLAG_IN2_UINT8, TRANSPOSE_SUBOP_MAT2D, D2S_FLAG_CRD, REDUCE_MODE_MAX,",
            ")",
            "from litenpu.compiler.emulator_math import align_up, requantize_int32",
            "x = align_up(3, 64)",
        ])
        self.assertEqual(
            analyze_python_imports(
                allowed,
                forbidden_modules=FORBIDDEN_ORACLE_MODULES,
                oracle_shared_guard=True,
            ),
            [],
        )
        forbidden = "\n".join([
            "import litenpu.common as common",
            "from litenpu.common import align_up, prepack_io_bytes, requantize_int32",
            "from litenpu.common import *",
            "from litenpu.compiler.onnx_frontend.utils import eval_where_bytes",
            "x = common.eval_w4_gemm_from_params",
            "y = getattr(common, 'is_w4_double_k')",
        ])
        violations = analyze_python_imports(
            forbidden,
            forbidden_modules=FORBIDDEN_ORACLE_MODULES,
            oracle_shared_guard=True,
        )
        joined = "\n".join(violations)
        for token in (
            "onnx_frontend",
            "align_up",
            "prepack_io_bytes",
            "requantize_int32",
            "star import",
            "eval_where_bytes",
            "eval_w4_gemm_from_params",
            "is_w4_double_k",
        ):
            self.assertIn(token, joined)
        self.assertGreaterEqual(len(violations), 6)
        # A future shared common helper outside the explicit allowlist is also rejected.
        unknown = analyze_python_imports(
            "from litenpu.common import future_shared_math_helper\n",
            forbidden_modules=FORBIDDEN_ORACLE_MODULES,
            oracle_shared_guard=True,
        )
        self.assertTrue(any("non-whitelisted" in v for v in unknown), unknown)

    def test_analyzer_catches_common_module_alias_relative_and_forbidden_alias_bypasses(self) -> None:
        positive_sources = (
            "import litenpu.common as common\nx = common.IO_DIR_INPUT\ny = common.DType\nz = common.DType.INT8\n",
            "from litenpu import common as c\nx = c.LITENPU_ALIGN_BYTES\n",
            "from litenpu import common\nx = common.IO_DIR_INPUT\n",
            "import litenpu\nx = litenpu.common.LOWBIT_GROUP_SIZES\n",
            "from litenpu import DType\nx = DType.INT8\n",
            "from ..common import DType, LITENPU_ALIGN_BYTES\nx = DType\n",
        )
        for rel in ("compiler/emulator.py", "compiler/emulator_math.py"):
            for source in positive_sources:
                with self.subTest(alias_positive_rel=rel, source=source.strip()):
                    self.assertEqual(
                        analyze_python_imports(
                            source,
                            forbidden_modules=FORBIDDEN_ORACLE_MODULES,
                            oracle_shared_guard=True,
                            rel_path=rel,
                        ),
                        [],
                    )
        negative_cases = (
            (
                "import litenpu.common as common\nx = common.compute_group_quant_params\n",
                "compute_group_quant_params",
            ),
            (
                "from litenpu import common\nx = common.compute_w4_per_channel_params\n",
                "compute_w4_per_channel_params",
            ),
            (
                "import litenpu\nx = litenpu.common.pack_spatial_window_5b\n",
                "pack_spatial_window_5b",
            ),
            (
                "from litenpu import common as c\nx = c.pack_addr_space_cfg\n",
                "pack_addr_space_cfg",
            ),
            (
                "from ..common import pack_spatial_window_5b\n",
                "pack_spatial_window_5b",
            ),
            (
                "from .. import common\nx = common.compute_group_quant_params\n",
                "compute_group_quant_params",
            ),
            (
                "import litenpu.common\nx = litenpu.common.compute_w4_per_channel_params\n",
                "compute_w4_per_channel_params",
            ),
            (
                "from litenpu import compute_group_quant_params\n",
                "compute_group_quant_params",
            ),
            (
                "import litenpu\nx = litenpu.align_up\n",
                "align_up",
            ),
            (
                "from litenpu import common\nx = common\n",
                "litenpu.common",
            ),
            (
                "from litenpu import common\ny = getattr(common, 'compute_group_quant_params')\n",
                "compute_group_quant_params",
            ),
            (
                "import litenpu.compiler.onnx_frontend as u\nx = u.eval_where_bytes\n",
                "eval_where_bytes",
            ),
            (
                "from litenpu.compiler import onnx_frontend as u\nx = u.some_attr\n",
                "onnx_frontend",
            ),
        )
        for rel in ("compiler/emulator.py", "compiler/emulator_math.py"):
            for source, expected_token in negative_cases:
                with self.subTest(alias_negative_rel=rel, source=source.strip()):
                    violations = analyze_python_imports(
                        source,
                        forbidden_modules=FORBIDDEN_ORACLE_MODULES,
                        oracle_shared_guard=True,
                        rel_path=rel,
                    )
                    self.assertTrue(violations, source)
                    joined = "\n".join(violations)
                    self.assertIn(expected_token, joined)

    def test_analyzer_catches_parent_package_alias_and_dynamic_execution_bypasses(self) -> None:
        positive_sources = (
            "import litenpu.compiler as c\nx = c.emulator_math\n",
            "import litenpu.compiler as c\nx = c.emulator_math.align_up\n",
            "from litenpu import compiler as c\nx = c.emulator_math\n",
            "from litenpu import compiler as c\nx = c.emulator_math.align_up\n",
            "from litenpu.compiler import emulator_math as em\nx = em.align_up\n",
            "from litenpu.compiler.emulator_math import align_up\nx = align_up(3, 64)\n",
            "from .. import compiler as c\nx = c.emulator_math.align_up\n",
            "from . import emulator_math as em\nx = em.align_up\n",
            "import litenpu\nx = litenpu.compiler.emulator_math.align_up\n",
        )
        for rel in ("compiler/emulator.py", "compiler/emulator_math.py"):
            for source in positive_sources:
                with self.subTest(parent_alias_positive_rel=rel, source=source.strip()):
                    self.assertEqual(
                        analyze_python_imports(
                            source,
                            forbidden_modules=FORBIDDEN_ORACLE_MODULES,
                            oracle_shared_guard=True,
                            rel_path=rel,
                        ),
                        [],
                    )
        negative_cases = (
            (
                "import litenpu.compiler as c\nx = c.onnx_frontend\n",
                "onnx_frontend",
            ),
            (
                "import litenpu.compiler as c\nx = c.plan_builder\n",
                "plan_builder",
            ),
            (
                "import litenpu.compiler as c\nx = c.geometry\n",
                "geometry",
            ),
            (
                "import litenpu.compiler as c\nx = c.whatever\n",
                "whatever",
            ),
            (
                "import litenpu.compiler as c\nx = getattr(c, 'onnx_frontend')\n",
                "onnx_frontend",
            ),
            (
                "import litenpu.compiler as c\nx = getattr(c, 'em' + 'ulator_math')\n",
                "litenpu.compiler",
            ),
            (
                "import litenpu.compiler as c\nm = c.onnx_frontend.utils\nf = getattr(m, 'eval_' + 'where_bytes')\n",
                "onnx_frontend",
            ),
            (
                "from litenpu import compiler as c\nx = c.onnx_frontend\n",
                "onnx_frontend",
            ),
            (
                "from litenpu import compiler as c\nx = getattr(c, 'plan_builder')\n",
                "plan_builder",
            ),
            (
                "from .. import compiler as c\nx = c.onnx_frontend\n",
                "onnx_frontend",
            ),
            (
                "import litenpu.compiler as c\nx = c\n",
                "litenpu.compiler",
            ),
            (
                'exec("from litenpu.common import requantize_int32")\n',
                "exec",
            ),
            (
                "eval(\"getattr(__import__('litenpu.common'), 'requantize_int32')\")\n",
                "eval",
            ),
            (
                'compile("1+1", "<s>", "eval")\n',
                "compile",
            ),
            (
                "m = __import__('litenpu.common')\nf = getattr(m, 'requant' + 'ize_int32')\n",
                "__import__",
            ),
            (
                "f = eval\nf('1')\n",
                "eval",
            ),
            (
                "import builtins\nx = builtins.eval('1')\n",
                "eval",
            ),
            (
                "import builtins as b\nx = b.exec('1')\n",
                "exec",
            ),
            (
                "import importlib\nm = importlib.import_module('litenpu.common')\n",
                "import_module",
            ),
            (
                "import importlib as il\nm = il.import_module('litenpu.common')\n",
                "import_module",
            ),
            (
                "from importlib import import_module\nm = import_module('litenpu.common')\n",
                "import_module",
            ),
            (
                "__builtins__['eval']('1')\n",
                "__builtins__",
            ),
        )
        for rel in ("compiler/emulator.py", "compiler/emulator_math.py"):
            for source, expected_token in negative_cases:
                with self.subTest(parent_alias_negative_rel=rel, source=source.strip()):
                    violations = analyze_python_imports(
                        source,
                        forbidden_modules=FORBIDDEN_ORACLE_MODULES,
                        oracle_shared_guard=True,
                        rel_path=rel,
                    )
                    self.assertTrue(violations, source)
                    joined = "\n".join(violations)
                    self.assertIn(expected_token, joined)

    def test_golden_generator_uses_oracle_not_layout_or_mock_runtime(self) -> None:
        golden_sources = sorted(_GOLDEN_DIR.rglob("*.py"))
        self.assertTrue(golden_sources, "expected golden generator source under test/golden")
        found_oracle_emulator_import = False
        all_imports: set[str] = set()
        for path in golden_sources:
            source = path.read_text(encoding="utf-8")
            imports = _collect_imported_modules(source)
            all_imports |= imports
            self.assertNotIn("test.harness.mock_plan_runtime", imports)
            self.assertNotIn("litenpu.compiler.plan_builder", imports)
            self.assertNotIn("litenpu.compiler.plan_ir", imports)
            self.assertNotIn("litenpu.compiler.plan_emitter", imports)
            self.assertNotIn("litenpu.compiler.layout_normalize", imports)
            self.assertNotIn("litenpu.compiler.plan_payload", imports)
            self.assertNotIn("litenpu.compiler.plan_schema", imports)
            self.assertNotIn("litenpu.compiler.passes", imports)
            self.assertNotIn("litenpu.compiler.lowering", imports)
            self.assertNotIn("litenpu.compiler.compiler_diagnostics", imports)
            self.assertNotIn("litenpu.driver", imports)
            if "litenpu.compiler.emulator" in imports:
                found_oracle_emulator_import = True
            violations = analyze_python_imports(source, forbidden_modules=FORBIDDEN_GOLDEN_MODULES)
            self.assertEqual(
                violations,
                [],
                f"golden source {path.relative_to(_REPO_ROOT)} violates oracle independence:\n"
                + "\n".join(violations),
            )
        self.assertIn("litenpu.compiler", all_imports)
        self.assertNotIn("litenpu.compiler.packer", all_imports)
        self.assertTrue(
            found_oracle_emulator_import,
            "golden generator must use the numpy emulator oracle directly",
        )

    def test_golden_verifier_does_not_use_layout_primitives_or_mockplan(self) -> None:
        verifier_path = _REPO_ROOT / _GOLDEN_TEST_REL
        self.assertTrue(verifier_path.is_file())
        source = verifier_path.read_text(encoding="utf-8")
        imports = _collect_imported_modules(source)
        for forbidden in (
            "test.harness.mock_plan_runtime",
            "litenpu.compiler.packer",
            "litenpu.compiler.plan_builder",
            "litenpu.compiler.plan_ir",
            "litenpu.compiler.plan_emitter",
            "litenpu.compiler.layout_normalize",
            "litenpu.compiler.plan_payload",
            "litenpu.compiler.plan_schema",
            "litenpu.compiler.passes",
            "litenpu.compiler.lowering",
            "litenpu.compiler.compiler_diagnostics",
            "litenpu.driver",
        ):
            self.assertNotIn(forbidden, imports)
        self.assertIn("litenpu.compiler", imports)
        self.assertIn("litenpu.compiler.emulator", imports)
        violations = analyze_python_imports(source, forbidden_modules=FORBIDDEN_GOLDEN_MODULES)
        # `test.harness.pipeline` etc are forbidden; allow no violations.
        self.assertEqual(violations, [], "golden verifier violations:\n" + "\n".join(violations))

    def test_golden_corpus_is_frozen_data_manifest_and_files(self) -> None:
        manifest_path = _GOLDEN_DIR / "manifest.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest.get("schema"), "litenpu_golden_corpus")
        self.assertEqual(manifest.get("schema_version"), 1)
        oracle = manifest.get("oracle", {})
        self.assertEqual(oracle.get("kind"), "numpy_golden_tile_emulator")
        self.assertEqual(oracle.get("module"), "litenpu.compiler.emulator")
        self.assertEqual(oracle.get("entrypoint"), "GoldenTileEmulator")
        self.assertEqual(oracle.get("source_path"), "compiler/emulator.py")
        expected_sources = ("compiler/emulator.py", "compiler/emulator_math.py")
        self.assertEqual(oracle.get("source_paths"), list(expected_sources))
        source_files = oracle.get("source_files")
        self.assertIsInstance(source_files, list)
        self.assertEqual([item.get("path") for item in source_files], list(expected_sources))
        for item in source_files:
            rel = item.get("path")
            self.assertFalse(Path(rel).is_absolute())
            actual = hashlib.sha256((_REPO_ROOT / rel).read_bytes()).hexdigest()
            self.assertEqual(item.get("sha256"), actual, rel)
        self.assertIn("--refreeze", str(oracle.get("refreeze_command", "")))
        entries = manifest.get("entries", [])
        self.assertGreaterEqual(len(entries), 2)
        for entry in entries:
            for section in ("input", "output"):
                meta = entry[section]
                rel = Path(meta["file"])
                self.assertFalse(rel.is_absolute())
                self.assertNotIn("..", rel.parts)
                self.assertTrue((_GOLDEN_DIR / rel).is_file(), f"missing frozen file {rel}")
                self.assertGreater(int(meta["bytes"]), 0)
            self.assertIn(entry["sample"]["distribution"], ("uniform", "boundary"))
            self.assertEqual(entry["features_mask"], 0)
        # Golden corpus stores byte/JSON files only; no ONNX or package binary blobs.
        for p in _GOLDEN_DIR.rglob("*"):
            if not p.is_file():
                continue
            self.assertNotIn(p.suffix.lower(), (".onnx", ".pkg"), f"unexpected blob {p.name}")
            self.assertFalse(p.name.endswith(".pkg.bin"), f"unexpected package blob {p.name}")
            if p.parent.name in ("inputs", "outputs"):
                self.assertEqual(p.suffix, ".bin")
                self.assertTrue(p.name.startswith("micro_gemm_odd_m1_"))


if __name__ == "__main__":
    unittest.main()
