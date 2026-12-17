#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""LiteNPU offline compiler package (ONNX QDQ frontend, pass pipeline, v6 plan/packer, oracle).

Public package exports are resolved lazily via PEP 562 ``__getattr__`` so importing a
submodule (for example ``litenpu.compiler.emulator``) does not eagerly load unrelated
plan/layout modules. Package emission/parsing is v6-only (no legacy v4/v5 package API).
"""

from __future__ import annotations

import importlib
import sys
from types import ModuleType

# Lazy Public Exports (PEP 562) --------------------------------------------------------------------

_LAZY_MODULE_EXPORTS: dict[str, str] = {
    "capabilities": "litenpu.compiler.capabilities",
    "compiler_diagnostics": "litenpu.compiler.compiler_diagnostics",
    "diagnostics": "litenpu.compiler.diagnostics",
    "geometry": "litenpu.compiler.geometry",
    "plan_ir": "litenpu.compiler.plan_ir",
    "plan_payload": "litenpu.compiler.plan_payload",
    "plan_schema": "litenpu.compiler.plan_schema",
    "plan_builder": "litenpu.compiler.plan_builder",
    "layout_normalize_module": "litenpu.compiler.layout_normalize",
}

_LAZY_SYMBOL_GROUPS: dict[str, tuple[str, ...]] = {
    "litenpu.compiler.ir": (
        "GraphIR",
        "LayerIR",
        "TensorIR",
        "TransposeSubOp",
    ),
    "litenpu.compiler.frontend_onnx": (
        "dequantize_output",
        "evaluate_graph_ir",
        "evaluate_graph_ir_multi",
        "extract_onnx_graph_ir",
        "extract_onnx_qdq_graph",
        "quantize_input_nchw_to_nhwc",
        "quantize_input_sequence",
    ),
    "litenpu.compiler.lowering": (
        "ArenaAllocation",
        "LoweredProgram",
        "lower_graph_ir",
        "lower_graph_ir_with_diagnostics",
        "pack_depthwise_weights_to_tiles",
        "pack_spatial_im2col_weights_to_tiles",
        "pack_weights_nhwc_to_tiles",
        "unpack_weights_from_tiles",
    ),
    "litenpu.compiler.packer": (
        "CompiledPackage",
        "PackageMetadata",
        "PackageParseError",
        "build_metadata_dict",
        "compile_onnx_to_package",
        "compute_layer_ops",
        "format_c_header",
        "parse_package",
        "parse_v6_package_bytes",
    ),
    "litenpu.compiler.compiler_diagnostics": (
        "COMPILE_ERROR_EXIT_CODE",
        "STRICT_HW_EXIT_CODE",
        "ConstraintRecord",
        "StrictHWError",
        "build_compile_diagnostics",
        "build_constraint_records",
        "build_constraints_summary",
        "compute_padded_op_stats",
        "derive_padded_op_ratios",
        "diagnostics_to_json",
        "strict_hw_violations",
        "write_diagnostics_json",
    ),
    "litenpu.compiler.plan_ir": (
        "NormalizedPlan",
        "NormalizedPlanIR",
        "NormalizedStep",
    ),
    "litenpu.compiler.plan_schema": (
        "ParsedPackage",
        "Plan",
        "PlanValidationError",
        "build_v6_package",
        "parse_v6_package",
    ),
    "litenpu.compiler.emulator": (
        "GoldenTileEmulator",
        "emulate_single_tile",
        "export_golden_tile_vectors",
        "materialize_hw_input_buffer",
    ),
    "litenpu.compiler.layout_normalize": (
        "BUFFER_ROLES",
        "BUFFER_SLOT_ARENA",
        "BUFFER_SLOT_ARENA_DDR",
        "BUFFER_SLOT_COUNT",
        "BUFFER_SLOT_EPILOGUE",
        "BUFFER_SLOT_INPUT",
        "BUFFER_SLOT_OUTPUT",
        "BUFFER_SLOT_PARAMS",
        "BUFFER_SLOT_WEIGHTS",
        "BUFFER_SPACE_IDS",
        "buffer_slot_space_id",
        "LayoutNormalizeError",
        "NormalizedLayer",
        "NormalizedLayout",
        "layout_normalize",
        "layout_normalize_full",
        "layout_normalize_graph",
        "normalize_plan",
    ),
    "litenpu.compiler.plan_payload": (
        "BUFFER_ROLE_SPACE_IDS",
        "HW_TILE_DESC_BYTES",
        "HW_TILE_DESC_FMT",
        "HW_TILE_DESC_OFFSETS",
        "TILE_TEMPLATE_BYTES",
        "TileTemplate",
        "pack_tile_template",
        "unpack_tile_template",
    ),
    "litenpu.compiler.plan_builder": (
        "BuiltV6Plan",
        "PlanStats",
        "V6CompileResult",
        "buffer_space_bindings",
        "build_v6_package_from_onnx",
        "build_v6_plan_from_compiled",
        "build_v6_plan_from_graph_ir",
        "compile_onnx_to_v6_package",
        "compute_plan_stats",
        "compute_wait_derivation_stats",
        "plan_budget_breakdown",
        "plan_budget_bytes",
        "serialize_v6_plan",
    ),
}

_LAZY_SYMBOL_EXPORTS: dict[str, tuple[str, str]] = {
    symbol: (module_name, symbol)
    for module_name, symbols in _LAZY_SYMBOL_GROUPS.items()
    for symbol in symbols
}


class _CompilerPackageModule(ModuleType):
    """Keep the historical ``layout_normalize`` function vs module export split.

    ``litenpu.compiler.layout_normalize`` is the normalization function while
    ``litenpu.compiler.layout_normalize_module`` is the submodule object. Python's
    import machinery sets the submodule on the parent package as ``layout_normalize``;
    intercept that assignment so lazy loading preserves the eager-import behavior.
    """

    def __setattr__(self, name: str, value: object) -> None:
        if name == "layout_normalize" and isinstance(value, ModuleType):
            super().__setattr__("layout_normalize_module", value)
            super().__setattr__("layout_normalize", getattr(value, "layout_normalize"))
            return
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _CompilerPackageModule


def __getattr__(name: str) -> object:
    module_name = _LAZY_MODULE_EXPORTS.get(name)
    if module_name is not None:
        module = importlib.import_module(module_name)
        globals()[name] = module
        return module
    try:
        module_name, attr_name = _LAZY_SYMBOL_EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "geometry",
    "capabilities",
    "compiler_diagnostics",
    "diagnostics",
    "plan_ir",
    "plan_schema",
    "plan_payload",
    "plan_builder",
    "layout_normalize_module",
    "GraphIR",
    "LayerIR",
    "TensorIR",
    "TransposeSubOp",
    "quantize_input_nchw_to_nhwc",
    "quantize_input_sequence",
    "dequantize_output",
    "extract_onnx_qdq_graph",
    "extract_onnx_graph_ir",
    "evaluate_graph_ir",
    "evaluate_graph_ir_multi",
    "ArenaAllocation",
    "LoweredProgram",
    "pack_weights_nhwc_to_tiles",
    "pack_spatial_im2col_weights_to_tiles",
    "pack_depthwise_weights_to_tiles",
    "unpack_weights_from_tiles",
    "lower_graph_ir",
    "lower_graph_ir_with_diagnostics",
    "CompiledPackage",
    "PackageMetadata",
    "PackageParseError",
    "parse_package",
    "parse_v6_package_bytes",
    "format_c_header",
    "compute_layer_ops",
    "build_metadata_dict",
    "compile_onnx_to_package",
    "build_compile_diagnostics",
    "build_constraints_summary",
    "compute_padded_op_stats",
    "strict_hw_violations",
    "diagnostics_to_json",
    "write_diagnostics_json",
    "StrictHWError",
    "NormalizedPlan",
    "NormalizedPlanIR",
    "NormalizedStep",
    "ParsedPackage",
    "Plan",
    "PlanValidationError",
    "build_v6_package",
    "parse_v6_package",
    "GoldenTileEmulator",
    "emulate_single_tile",
    "materialize_hw_input_buffer",
    "export_golden_tile_vectors",
    "BUFFER_ROLES",
    "BUFFER_SLOT_INPUT",
    "BUFFER_SLOT_WEIGHTS",
    "BUFFER_SLOT_EPILOGUE",
    "BUFFER_SLOT_PARAMS",
    "BUFFER_SLOT_ARENA",
    "BUFFER_SLOT_ARENA_DDR",
    "BUFFER_SLOT_OUTPUT",
    "BUFFER_SLOT_COUNT",
    "BUFFER_SPACE_IDS",
    "buffer_slot_space_id",
    "BUFFER_ROLE_SPACE_IDS",
    "HW_TILE_DESC_BYTES",
    "HW_TILE_DESC_FMT",
    "HW_TILE_DESC_OFFSETS",
    "TILE_TEMPLATE_BYTES",
    "TileTemplate",
    "pack_tile_template",
    "unpack_tile_template",
    "LayoutNormalizeError",
    "NormalizedLayer",
    "NormalizedLayout",
    "layout_normalize",
    "layout_normalize_full",
    "layout_normalize_graph",
    "normalize_plan",
    "BuiltV6Plan",
    "PlanStats",
    "V6CompileResult",
    "build_v6_plan_from_graph_ir",
    "build_v6_plan_from_compiled",
    "serialize_v6_plan",
    "compile_onnx_to_v6_package",
    "build_v6_package_from_onnx",
    "compute_plan_stats",
    "compute_wait_derivation_stats",
    "buffer_space_bindings",
    "plan_budget_breakdown",
    "plan_budget_bytes",
]
