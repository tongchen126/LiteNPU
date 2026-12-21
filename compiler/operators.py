#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Thin pure query helpers over generated operator metadata (`spec/ops.json`).

Every value returned by this module is read from the generated
:mod:`litenpu.compiler._op_registry_gen` tables.  This module owns no hand-maintained operator or
ONNX lists and performs only direct table lookups.
"""

from __future__ import annotations

from typing import Any, Mapping

from litenpu.compiler import _op_registry_gen as _gen


def _copy_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _copy_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return tuple(_copy_value(item) for item in value)
    return value


def _copy_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): _copy_value(value) for key, value in entry.items()}


def _canonical_name(name: str) -> str | None:
    key = str(name)
    if key in _gen.OP_REGISTRY:
        return key
    return _gen.OP_ALIASES.get(key)


def _raw_op_metadata(name: str) -> Mapping[str, Any] | None:
    canonical = _canonical_name(name)
    if canonical is None:
        return None
    return _gen.OP_REGISTRY[canonical]


# Canonical OpType Metadata Queries ----------------------------------------------------------------

def op_names() -> tuple[str, ...]:
    """Return canonical `OpType` names in generated registry order."""
    return tuple(_gen.OP_ORDER)


def op_aliases() -> dict[str, str]:
    """Return the generated `OpType` alias -> canonical name mapping."""
    return dict(_gen.OP_ALIASES)


def op_codes() -> dict[str, int]:
    """Return the generated canonical `OpType` name -> integer code mapping."""
    return dict(_gen.OP_CODES)


def op_exists(name: str) -> bool:
    """Return True when `name` is a canonical or aliased operator name."""
    return _canonical_name(name) is not None


def canonical_op_name(name: str) -> str | None:
    """Resolve a canonical or aliased operator name, or return None if unknown."""
    return _canonical_name(name)


def op_code(name: str) -> int | None:
    """Return the integer code for a canonical or aliased operator name, else None."""
    canonical = _canonical_name(name)
    if canonical is None:
        return None
    return int(_gen.OP_CODES[canonical])


def op_metadata(name: str) -> dict[str, Any] | None:
    """Return a generated metadata mapping copy for a canonical or aliased operator, else None."""
    entry = _raw_op_metadata(name)
    if entry is None:
        return None
    return _copy_entry(entry)


def ops_with_boundary_passthrough() -> frozenset[int]:
    """Return canonical `OpType` codes whose generated `boundary_passthrough` flag is true."""
    return frozenset(
        int(_gen.OP_CODES[name])
        for name in _gen.OP_ORDER
        if bool(_gen.OP_REGISTRY[name]["boundary_passthrough"])
    )


def boundary_passthrough_op_names() -> tuple[str, ...]:
    """Return canonical operator names whose generated `boundary_passthrough` flag is true."""
    return tuple(
        name for name in _gen.OP_ORDER
        if bool(_gen.OP_REGISTRY[name]["boundary_passthrough"])
    )


def op_onnx_members(name: str) -> tuple[str, ...]:
    """Return generated ONNX member names owned by a canonical operator."""
    entry = _raw_op_metadata(name)
    if entry is None:
        return ()
    return tuple(entry["onnx_ops"])


def op_frozen_surface(name: str) -> dict[str, bool] | None:
    """Return the generated frozen CPU fallback surface flags for a canonical operator."""
    entry = _raw_op_metadata(name)
    if entry is None:
        return None
    return {
        str(key): bool(value) for key, value in entry["frozen_cpu_surface"].items()
    }


# Diagnostic Group Queries -------------------------------------------------------------------------

def diagnostic_groups() -> tuple[str, ...]:
    """Return generated diagnostic group names in generated order."""
    return tuple(_gen.DIAGNOSTIC_GROUP_OPS)


def diagnostic_group_ops(group: str) -> frozenset[str]:
    """Return canonical operator names assigned to diagnostic `group` (empty if unknown)."""
    return frozenset(_gen.DIAGNOSTIC_GROUP_OPS.get(str(group), ()))


def diagnostic_groups_for_op(name: str) -> tuple[str, ...]:
    """Return generated diagnostic group names assigned to an operator."""
    entry = _raw_op_metadata(name)
    if entry is None:
        return ()
    return tuple(entry["diagnostic_groups"])


# Liveness Family Queries --------------------------------------------------------------------------

def liveness_families() -> tuple[str, ...]:
    """Return generated liveness family names in generated order."""
    return tuple(_gen.LIVENESS_FAMILY_OPS)


def liveness_family_ops(family: str) -> frozenset[str]:
    """Return canonical operator names assigned to liveness `family` (empty if unknown)."""
    return frozenset(_gen.LIVENESS_FAMILY_OPS.get(str(family), ()))


def liveness_family_for_op(name: str) -> str | None:
    """Return the generated liveness family name for an operator, else None."""
    entry = _raw_op_metadata(name)
    if entry is None:
        return None
    return str(entry["liveness_family"])


def frozen_tokens(name: str) -> tuple[str, ...]:
    """Return active frozen CPU fallback token labels for a canonical operator."""
    canonical = _canonical_name(name)
    if canonical is None:
        return ()
    return tuple(_gen.OP_FROZEN_TOKENS.get(canonical, ()))


# ONNX Operator Metadata Queries -------------------------------------------------------------------

def onnx_op_names() -> tuple[str, ...]:
    """Return detailed ONNX operator names in generated order."""
    return tuple(_gen.ONNX_REGISTRY)


def onnx_op_exists(op_name: str) -> bool:
    """Return True when `op_name` has generated detailed ONNX metadata."""
    return str(op_name) in _gen.ONNX_REGISTRY


def onnx_metadata(op_name: str) -> dict[str, Any] | None:
    """Return a generated detailed metadata mapping copy for ONNX `op_name`, else None."""
    entry = _gen.ONNX_REGISTRY.get(str(op_name))
    if entry is None:
        return None
    return _copy_entry(entry)


def onnx_dispatch_ops() -> frozenset[str]:
    """Return generated ONNX node-dispatch operator names."""
    return frozenset(_gen.ONNX_DISPATCH_OPS)


def onnx_dispatch_exceptions() -> dict[str, str]:
    """Return a copy of the generated ONNX dispatch exception note mapping."""
    return dict(_gen.ONNX_DISPATCH_EXCEPTIONS)


def onnx_nonlinear_ops() -> frozenset[str]:
    """Return generated nonlinear ONNX activation/elementwise operator names."""
    return frozenset(_gen.ONNX_NONLINEAR_OPS)


def onnx_static_const_ops() -> frozenset[str]:
    """Return generated static-constant ONNX operator names."""
    return frozenset(_gen.ONNX_STATIC_CONST_OPS)


__all__ = [
    "op_names",
    "op_aliases",
    "op_codes",
    "op_exists",
    "canonical_op_name",
    "op_code",
    "op_metadata",
    "ops_with_boundary_passthrough",
    "boundary_passthrough_op_names",
    "op_onnx_members",
    "op_frozen_surface",
    "diagnostic_groups",
    "diagnostic_group_ops",
    "diagnostic_groups_for_op",
    "liveness_families",
    "liveness_family_ops",
    "liveness_family_for_op",
    "frozen_tokens",
    "onnx_op_names",
    "onnx_op_exists",
    "onnx_metadata",
    "onnx_dispatch_ops",
    "onnx_dispatch_exceptions",
    "onnx_nonlinear_ops",
    "onnx_static_const_ops",
]
