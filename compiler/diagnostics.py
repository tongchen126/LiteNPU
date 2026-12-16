#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Versioned compile-time execution diagnostics contract for LiteNPU.

Schema version 1 defines a deterministic JSON-serializable per-layer and whole-graph summary of
how an operator is executed (pure hardware, hybrid, CPU fallback, or unsupported), including
operation counts, tile padding ratios, descriptor/hardware submission counts, and fallback reasons.

This module owns the schema-v1 contract; :mod:`litenpu.compiler.compiler_diagnostics` builds
validated deterministic instances from the lowered program/pass diagnostics and the CLI exposes
them via ``--diagnostics-json`` / ``--json-diagnostics`` / ``--strict-hw``.  Optional counts-only
additive fields (padded-op stats, constraints, pass diagnostics, strict-hw violations) are omitted
from default serialization so legacy schema-v1 payloads stay byte-compatible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import copy
import json
import math
import numbers
from typing import Any, Iterable, Mapping

from litenpu.common import OpType


SCHEMA_VERSION = 1


class ExecutionClass(str, Enum):
    """Execution classification for one compiled graph layer."""
    PURE_HW      = "pure_hw"
    HYBRID       = "hybrid"
    CPU_FALLBACK = "cpu_fallback"
    UNSUPPORTED  = "unsupported"


EXECUTION_CLASSES: tuple[str, ...] = tuple(item.value for item in ExecutionClass)
DiagnosticClass = ExecutionClass

_COMPUTED_LAYER_KEYS = frozenset({
    "effective_ratio",
    "padded_ratio",
    "padding_ratio",
    "padded_to_effective_ratio",
})

_DERIVED_RATIO_KEYS = frozenset({
    "effective_ratio",
    "padded_ratio",
    "padding_ratio",
    "padded_to_effective_ratio",
    "effective_row_ratio",
    "nk_padded_ratio",
    "raw_onnx_ratio",
    "raw_onnx_padded_ratio",
    "ratio",
    "ratios",
    "padding_factor",
})


def _is_derived_ratio_key(key: Any) -> bool:
    if not isinstance(key, str):
        return False
    low = key.strip().lower()
    return low in _DERIVED_RATIO_KEYS or low.endswith("_ratio")


def _find_derived_ratio_keys(payload: Any, prefix: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            key_s = str(key)
            path = f"{prefix}.{key_s}" if prefix else key_s
            if _is_derived_ratio_key(key):
                found.append(path)
            found.extend(_find_derived_ratio_keys(value, path))
    elif isinstance(payload, (list, tuple)):
        for idx, item in enumerate(payload):
            found.extend(_find_derived_ratio_keys(item, f"{prefix}[{idx}]"))
    return sorted(set(found))


def _plain_json_value(name: str, value: Any) -> Any:
    """Validate a JSON-safe counts/metadata payload (no derived ratios, no NaN/inf)."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} contains non-finite number {value!r}.")
        return float(value)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{name} mapping keys must be strings, got {key!r}.")
            if _is_derived_ratio_key(key):
                raise ValueError(
                    "Computed/derived ratio field(s) must not be serialized/supplied: "
                    f"{key}."
                )
            out[key] = _plain_json_value(f"{name}.{key}", item)
        return out
    if isinstance(value, (list, tuple)):
        return [_plain_json_value(f"{name}[{idx}]", item) for idx, item in enumerate(value)]
    raise ValueError(f"{name} contains non-JSON-serializable value {value!r}.")


def _normalize_exec_class(value: Any) -> Any:
    if isinstance(value, ExecutionClass):
        return value.value
    if isinstance(value, str):
        return value.strip().lower()
    return value


def _normalize_op_type(value: Any) -> str:
    if isinstance(value, OpType):
        return value.name
    if isinstance(value, int) and not isinstance(value, bool):
        try:
            return OpType(value).name
        except ValueError:
            return str(value)
    if isinstance(value, str):
        key = value.strip()
        if not key:
            return ""
        try:
            return OpType[key.upper()].name
        except KeyError:
            try:
                return OpType(int(key, 0)).name
            except (KeyError, ValueError):
                return key
    if value is None:
        return ""
    return str(value)


def _safe_ratio(numerator: int | float, denominator: int | float) -> float:
    num = float(numerator)
    den = float(denominator)
    if den <= 0.0:
        return 0.0
    return num / den


def _validate_nonnegative_number(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a non-negative number, got {value!r}.")
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if float(value) < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}.")


def _validate_nonnegative_int(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}.")


def _validate_bool(name: str, value: Any) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}.")


# Per-Layer Diagnostic -----------------------------------------------------------------------------

@dataclass(init=False)
class LayerDiagnostic:
    """Deterministic per-layer compile/execution diagnostic record (schema v1 layer payload)."""

    layer_index: int
    layer_name: str
    op_type: str
    exec_class: str
    reason_code: str
    reason: str
    fallback_reason: str | None
    logical_ops: int | float
    effective_ops: int | float
    padded_ops: int | float
    steps: int
    hw_submissions: int
    pure_hw_single_seg: bool
    raw_onnx_ops: int | float | None
    nk_padded_ops: int | float | None
    source_op_index: int | None

    def __init__(
        self,
        layer_name: str = "",
        *,
        layer_index: int = 0,
        name: str | None = None,
        index: int | None = None,
        op_type: str | OpType | int = "",
        exec_class: str | ExecutionClass = ExecutionClass.PURE_HW,
        layer_class: str | ExecutionClass | None = None,
        classification: str | ExecutionClass | None = None,
        reason_code: str = "",
        code: str | None = None,
        reason: str = "",
        fallback_reason: str | None = None,
        logical_ops: int | float = 0,
        effective_ops: int | float | None = None,
        padded_ops: int | float = 0,
        steps: int = 0,
        hw_submissions: int = 0,
        pure_hw_single_seg: bool = False,
        raw_onnx_ops: int | float | None = None,
        nk_padded_ops: int | float | None = None,
        source_op_index: int | None = None,
        **extra: Any,
    ) -> None:
        if extra:
            unexpected = ", ".join(sorted(extra))
            raise TypeError(f"Unexpected LayerDiagnostic keyword argument(s): {unexpected}.")
        if name is not None and not layer_name:
            layer_name = name
        if index is not None and layer_index == 0:
            layer_index = index
        if layer_class is not None:
            exec_class = layer_class
        if classification is not None:
            exec_class = classification
        if code is not None and not reason_code:
            reason_code = code
        self.layer_index = layer_index
        self.layer_name = layer_name
        self.op_type = _normalize_op_type(op_type)
        self.exec_class = _normalize_exec_class(exec_class)
        self.reason_code = reason_code
        self.reason = reason
        self.fallback_reason = fallback_reason
        self.logical_ops = logical_ops
        self.effective_ops = logical_ops if effective_ops is None else effective_ops
        self.padded_ops = padded_ops
        self.steps = steps
        self.hw_submissions = hw_submissions
        self.pure_hw_single_seg = pure_hw_single_seg
        self.raw_onnx_ops = raw_onnx_ops
        self.nk_padded_ops = nk_padded_ops
        self.source_op_index = source_op_index

    # Alias properties for ergonomic/schema compatibility.
    @property
    def name(self) -> str:
        return self.layer_name

    @property
    def index(self) -> int:
        return self.layer_index

    @property
    def layer_class(self) -> str:
        return self.exec_class

    @property
    def classification(self) -> str:
        return self.exec_class

    @property
    def code(self) -> str:
        return self.reason_code

    @property
    def effective_ratio(self) -> float:
        """`effective_ops / logical_ops` (0.0 when `logical_ops == 0`)."""
        return _safe_ratio(self.effective_ops, self.logical_ops)

    @property
    def padded_ratio(self) -> float:
        """`padded_ops / logical_ops` padding overhead factor (0.0 when `logical_ops == 0`)."""
        return _safe_ratio(self.padded_ops, self.logical_ops)

    @property
    def padding_ratio(self) -> float:
        """Alias for `padded_ratio`."""
        return self.padded_ratio

    @property
    def padded_to_effective_ratio(self) -> float:
        """`padded_ops / effective_ops` (0.0 when `effective_ops == 0`)."""
        return _safe_ratio(self.padded_ops, self.effective_ops)

    def validate(self) -> None:
        """Validate field types/ranges; raise `ValueError` on malformed diagnostics."""
        _validate_nonnegative_int("layer_index", self.layer_index)
        if not isinstance(self.layer_name, str):
            raise ValueError(f"layer_name must be a str, got {type(self.layer_name).__name__}.")
        if not isinstance(self.op_type, str):
            raise ValueError(f"op_type must be a str, got {type(self.op_type).__name__}.")
        cls_val = self.exec_class.value if isinstance(self.exec_class, ExecutionClass) else self.exec_class
        if cls_val not in EXECUTION_CLASSES:
            raise ValueError(
                f"exec_class {self.exec_class!r} must be one of {EXECUTION_CLASSES}."
            )
        if not isinstance(self.reason_code, str):
            raise ValueError(f"reason_code must be a str, got {type(self.reason_code).__name__}.")
        if not isinstance(self.reason, str):
            raise ValueError(f"reason must be a str, got {type(self.reason).__name__}.")
        if self.fallback_reason is not None and not isinstance(self.fallback_reason, str):
            raise ValueError(
                f"fallback_reason must be a str or None, got {type(self.fallback_reason).__name__}."
            )
        _validate_nonnegative_number("logical_ops", self.logical_ops)
        _validate_nonnegative_number("effective_ops", self.effective_ops)
        _validate_nonnegative_number("padded_ops", self.padded_ops)
        _validate_nonnegative_int("steps", self.steps)
        _validate_nonnegative_int("hw_submissions", self.hw_submissions)
        _validate_bool("pure_hw_single_seg", self.pure_hw_single_seg)
        if self.raw_onnx_ops is not None:
            _validate_nonnegative_number("raw_onnx_ops", self.raw_onnx_ops)
        if self.nk_padded_ops is not None:
            _validate_nonnegative_number("nk_padded_ops", self.nk_padded_ops)
        if self.source_op_index is not None:
            _validate_nonnegative_int("source_op_index", self.source_op_index)

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serializable dictionary for this layer."""
        self.validate()
        out = {
            "layer_index":             int(self.layer_index),
            "layer_name":              str(self.layer_name),
            "op_type":                 str(self.op_type),
            "exec_class":              str(self.exec_class),
            "reason_code":             str(self.reason_code),
            "reason":                  str(self.reason),
            "fallback_reason":         None if self.fallback_reason is None else str(self.fallback_reason),
            "logical_ops":             self.logical_ops,
            "effective_ops":           self.effective_ops,
            "padded_ops":              self.padded_ops,
            "steps":                   int(self.steps),
            "hw_submissions":          int(self.hw_submissions),
            "pure_hw_single_seg":      bool(self.pure_hw_single_seg),
        }
        if self.raw_onnx_ops is not None:
            out["raw_onnx_ops"] = self.raw_onnx_ops
        if self.nk_padded_ops is not None:
            out["nk_padded_ops"] = self.nk_padded_ops
        if self.source_op_index is not None:
            out["source_op_index"] = int(self.source_op_index)
        return out

    def to_json(self, indent: int | None = 2, *, sort_keys: bool = True) -> str:
        """Deterministic JSON representation (`json.loads(to_json()) == to_dict()`)."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=sort_keys, allow_nan=False)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "LayerDiagnostic":
        """Build a `LayerDiagnostic` from `to_dict()` output (validates schema keys/values)."""
        if not isinstance(payload, Mapping):
            raise ValueError(f"LayerDiagnostic.from_dict expects a mapping, got {type(payload).__name__}.")
        computed = set(payload) & _COMPUTED_LAYER_KEYS
        ratio_paths = _find_derived_ratio_keys(payload)
        if computed or ratio_paths:
            names = sorted(set(computed) | set(ratio_paths))
            raise ValueError(
                "Computed LayerDiagnostic field(s) must not be serialized/supplied: "
                f"{', '.join(names)}."
            )
        allowed = {
            "layer_index", "layer_name", "name", "index", "op_type", "exec_class",
            "layer_class", "classification", "reason_code", "code", "reason",
            "fallback_reason", "logical_ops", "effective_ops", "padded_ops",
            "steps", "hw_submissions", "pure_hw_single_seg",
            "raw_onnx_ops", "nk_padded_ops", "source_op_index",
        }
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(f"Unknown LayerDiagnostic field(s): {', '.join(sorted(unknown))}.")
        diag = cls(
            layer_name=payload.get("layer_name", payload.get("name", "")),
            layer_index=payload.get("layer_index", payload.get("index", 0)),
            op_type=payload.get("op_type", ""),
            exec_class=payload.get("exec_class", payload.get("layer_class", payload.get("classification", ExecutionClass.PURE_HW))),
            reason_code=payload.get("reason_code", payload.get("code", "")),
            reason=payload.get("reason", ""),
            fallback_reason=payload.get("fallback_reason"),
            logical_ops=payload.get("logical_ops", 0),
            effective_ops=payload.get("effective_ops"),
            padded_ops=payload.get("padded_ops", 0),
            steps=payload.get("steps", 0),
            hw_submissions=payload.get("hw_submissions", 0),
            pure_hw_single_seg=payload.get("pure_hw_single_seg", False),
            raw_onnx_ops=payload.get("raw_onnx_ops"),
            nk_padded_ops=payload.get("nk_padded_ops"),
            source_op_index=payload.get("source_op_index"),
        )
        diag.validate()
        return diag

    @classmethod
    def from_json(cls, text: str) -> "LayerDiagnostic":
        """Parse a `LayerDiagnostic` from JSON text."""
        try:
            payload = json.loads(text)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid LayerDiagnostic JSON: {exc}") from exc
        return cls.from_dict(payload)


# Whole-Graph Compile Diagnostics ------------------------------------------------------------------

@dataclass
class CompileDiagnostics:
    """Versioned whole-graph compilation execution diagnostics (schema version 1)."""

    SCHEMA_VERSION = SCHEMA_VERSION

    schema_version: int = SCHEMA_VERSION
    graph_name: str = ""
    layers: list[LayerDiagnostic] = field(default_factory=list)
    pure_hw_single_seg: bool = False
    padded_op_stats: Mapping[str, Any] | None = None
    constraints: Mapping[str, Any] | None = None
    pass_diagnostics: Mapping[str, Any] | None = None
    strict_hw_violations: list[Mapping[str, Any]] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.layers, tuple):
            self.layers = list(self.layers)
        elif isinstance(self.layers, list):
            normalized: list[LayerDiagnostic] = []
            for item in self.layers:
                if isinstance(item, LayerDiagnostic):
                    normalized.append(item)
                elif isinstance(item, Mapping):
                    normalized.append(LayerDiagnostic.from_dict(item))
                else:
                    normalized.append(item)  # Let validate() report a clear error.
            self.layers = normalized
        if (
            self.pure_hw_single_seg is False and
            self.layers and
            all(
                isinstance(layer, LayerDiagnostic) and
                layer.exec_class == ExecutionClass.PURE_HW.value and
                bool(layer.pure_hw_single_seg)
                for layer in self.layers
            )
        ):
            self.pure_hw_single_seg = True

    @classmethod
    def from_layers(
        cls,
        layers: Iterable[LayerDiagnostic],
        *,
        graph_name: str = "",
        pure_hw_single_seg: bool = False,
        padded_op_stats: Mapping[str, Any] | None = None,
        constraints: Mapping[str, Any] | None = None,
        pass_diagnostics: Mapping[str, Any] | None = None,
        strict_hw_violations: list[Mapping[str, Any]] | None = None,
    ) -> "CompileDiagnostics":
        """Construct a schema-v1 diagnostics object from an iterable of layer records."""
        return cls(
            schema_version=SCHEMA_VERSION,
            graph_name=graph_name,
            layers=list(layers),
            pure_hw_single_seg=pure_hw_single_seg,
            padded_op_stats=padded_op_stats,
            constraints=constraints,
            pass_diagnostics=pass_diagnostics,
            strict_hw_violations=strict_hw_violations,
        )

    @property
    def is_pure_hw_single_segment(self) -> bool:
        """True when the explicit flag is set or every non-empty layer is pure-HW single-segment."""
        if self.pure_hw_single_seg:
            return True
        if not self.layers:
            return False
        return all(
            isinstance(layer, LayerDiagnostic) and
            layer.exec_class == ExecutionClass.PURE_HW.value and
            bool(layer.pure_hw_single_seg)
            for layer in self.layers
        )

    @property
    def layer_count(self) -> int:
        return len(self.layers)

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    def validate(self) -> None:
        """Validate schema version, layers, and summary flags; raise `ValueError` if malformed."""
        if isinstance(self.schema_version, bool) or not isinstance(self.schema_version, int):
            raise ValueError(f"schema_version must be an integer, got {self.schema_version!r}.")
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported CompileDiagnostics schema_version={self.schema_version}; "
                f"supported schema version is {SCHEMA_VERSION}."
            )
        if not isinstance(self.graph_name, str):
            raise ValueError(f"graph_name must be a str, got {type(self.graph_name).__name__}.")
        _validate_bool("pure_hw_single_seg", self.pure_hw_single_seg)
        if not isinstance(self.layers, (list, tuple)):
            raise ValueError(f"layers must be a list of LayerDiagnostic, got {type(self.layers).__name__}.")
        for idx, layer in enumerate(self.layers):
            if not isinstance(layer, LayerDiagnostic):
                raise ValueError(
                    f"layers[{idx}] must be a LayerDiagnostic, got {type(layer).__name__}."
                )
            layer.validate()
        if self.padded_op_stats is not None and not isinstance(self.padded_op_stats, Mapping):
            raise ValueError(
                f"padded_op_stats must be a mapping, got {type(self.padded_op_stats).__name__}."
            )
        if self.constraints is not None and not isinstance(self.constraints, Mapping):
            raise ValueError(f"constraints must be a mapping, got {type(self.constraints).__name__}.")
        if self.pass_diagnostics is not None and not isinstance(self.pass_diagnostics, Mapping):
            raise ValueError(
                f"pass_diagnostics must be a mapping, got {type(self.pass_diagnostics).__name__}."
            )
        if self.strict_hw_violations is not None and not isinstance(self.strict_hw_violations, (list, tuple)):
            raise ValueError(
                f"strict_hw_violations must be a list, got {type(self.strict_hw_violations).__name__}."
            )
        if self.padded_op_stats is not None:
            _plain_json_value("padded_op_stats", self.padded_op_stats)
        if self.constraints is not None:
            _plain_json_value("constraints", self.constraints)
        if self.pass_diagnostics is not None:
            _plain_json_value("pass_diagnostics", self.pass_diagnostics)
        if self.strict_hw_violations is not None:
            _plain_json_value("strict_hw_violations", self.strict_hw_violations)

    def summary(self) -> dict[str, Any]:
        """Return deterministic aggregate counts, steps, ops totals, and padding ratios."""
        summary = summarize_layers(self.layers)
        summary["pure_hw_single_seg"] = bool(self.is_pure_hw_single_segment)
        return summary

    summarize = summary
    totals = summary

    def to_dict(self) -> dict[str, Any]:
        """Return deterministic, JSON-serializable whole-schema dictionary."""
        self.validate()
        out: dict[str, Any] = {
            "schema_version":      int(SCHEMA_VERSION),
            "graph_name":          str(self.graph_name),
            "pure_hw_single_seg":  bool(self.is_pure_hw_single_segment),
            "layers":              [layer.to_dict() for layer in self.layers],
        }
        if self.padded_op_stats is not None:
            out["padded_op_stats"] = _plain_json_value("padded_op_stats", self.padded_op_stats)
        if self.constraints is not None:
            out["constraints"] = _plain_json_value("constraints", self.constraints)
        if self.pass_diagnostics is not None:
            out["pass_diagnostics"] = _plain_json_value("pass_diagnostics", self.pass_diagnostics)
        if self.strict_hw_violations is not None:
            out["strict_hw_violations"] = _plain_json_value(
                "strict_hw_violations", self.strict_hw_violations,
            )
        return out

    def to_json(self, indent: int | None = 2, *, sort_keys: bool = True) -> str:
        """Deterministic JSON string (`json.loads(to_json()) == to_dict()`)."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=sort_keys, allow_nan=False)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CompileDiagnostics":
        """Build a `CompileDiagnostics` from `to_dict()` output (validates schema)."""
        if not isinstance(payload, Mapping):
            raise ValueError(f"CompileDiagnostics.from_dict expects a mapping, got {type(payload).__name__}.")
        ratio_paths = _find_derived_ratio_keys(payload)
        if ratio_paths:
            raise ValueError(
                "Computed/derived ratio field(s) must not be serialized/supplied: "
                f"{', '.join(ratio_paths)}."
            )
        allowed = {
            "schema_version", "graph_name", "layers", "pure_hw_single_seg",
            "padded_op_stats", "constraints", "pass_diagnostics", "strict_hw_violations",
        }
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(f"Unknown CompileDiagnostics field(s): {', '.join(sorted(unknown))}.")
        raw_layers = payload.get("layers", [])
        if not isinstance(raw_layers, (list, tuple)):
            raise ValueError(f"layers must be a list, got {type(raw_layers).__name__}.")
        layers = [
            item if isinstance(item, LayerDiagnostic) else LayerDiagnostic.from_dict(item)
            for item in raw_layers
        ]
        diag = cls(
            schema_version=payload.get("schema_version", SCHEMA_VERSION),
            graph_name=payload.get("graph_name", ""),
            layers=layers,
            pure_hw_single_seg=payload.get("pure_hw_single_seg", False),
            padded_op_stats=copy.deepcopy(payload.get("padded_op_stats")),
            constraints=copy.deepcopy(payload.get("constraints")),
            pass_diagnostics=copy.deepcopy(payload.get("pass_diagnostics")),
            strict_hw_violations=copy.deepcopy(payload.get("strict_hw_violations")),
        )
        diag.validate()
        return diag

    @classmethod
    def from_json(cls, text: str) -> "CompileDiagnostics":
        """Parse a `CompileDiagnostics` from JSON text."""
        try:
            payload = json.loads(text)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid CompileDiagnostics JSON: {exc}") from exc
        return cls.from_dict(payload)

    # Summary convenience properties.
    @property
    def pure_hw_layers(self) -> int:
        return sum(1 for layer in self.layers if layer.exec_class == ExecutionClass.PURE_HW.value)

    @property
    def hybrid_layers(self) -> int:
        return sum(1 for layer in self.layers if layer.exec_class == ExecutionClass.HYBRID.value)

    @property
    def cpu_fallback_layers(self) -> int:
        return sum(1 for layer in self.layers if layer.exec_class == ExecutionClass.CPU_FALLBACK.value)

    @property
    def unsupported_layers(self) -> int:
        return sum(1 for layer in self.layers if layer.exec_class == ExecutionClass.UNSUPPORTED.value)

    @property
    def fallback_layers(self) -> int:
        return sum(1 for layer in self.layers if layer.exec_class != ExecutionClass.PURE_HW.value)

    @property
    def total_steps(self) -> int:
        return sum(int(layer.steps) for layer in self.layers)

    @property
    def steps(self) -> int:
        return self.total_steps

    @property
    def steps_total(self) -> int:
        return self.total_steps

    @property
    def total_hw_submissions(self) -> int:
        return sum(int(layer.hw_submissions) for layer in self.layers)

    @property
    def hw_submissions(self) -> int:
        return self.total_hw_submissions

    @property
    def logical_ops(self) -> int | float:
        return sum(layer.logical_ops for layer in self.layers)

    @property
    def effective_ops(self) -> int | float:
        return sum(layer.effective_ops for layer in self.layers)

    @property
    def padded_ops(self) -> int | float:
        return sum(layer.padded_ops for layer in self.layers)

    @property
    def effective_ratio(self) -> float:
        return _safe_ratio(self.effective_ops, self.logical_ops)

    @property
    def padded_ratio(self) -> float:
        return _safe_ratio(self.padded_ops, self.logical_ops)

    @property
    def padding_ratio(self) -> float:
        return self.padded_ratio

    @property
    def padded_to_effective_ratio(self) -> float:
        return _safe_ratio(self.padded_ops, self.effective_ops)


# Summary Helpers ----------------------------------------------------------------------------------

def _layer_list(layers: Iterable[LayerDiagnostic]) -> list[LayerDiagnostic]:
    layer_list = list(layers)
    for idx, layer in enumerate(layer_list):
        if not isinstance(layer, LayerDiagnostic):
            raise ValueError(f"layers[{idx}] must be a LayerDiagnostic, got {type(layer).__name__}.")
        layer.validate()
    return layer_list


def summarize_layers(layers: Iterable[LayerDiagnostic]) -> dict[str, Any]:
    """Summarize per-layer diagnostics into deterministic whole-graph totals and ratios."""
    layer_list = _layer_list(layers)
    counts = {cls: 0 for cls in EXECUTION_CLASSES}
    fallback_reason_layers = 0
    logical_total: int | float = 0
    effective_total: int | float = 0
    padded_total: int | float = 0
    steps_total = 0
    hw_submissions_total = 0

    for layer in layer_list:
        cls_key = layer.exec_class.value if isinstance(layer.exec_class, ExecutionClass) else layer.exec_class
        counts[cls_key] = counts.get(cls_key, 0) + 1
        if layer.fallback_reason:
            fallback_reason_layers += 1
        logical_total += layer.logical_ops
        effective_total += layer.effective_ops
        padded_total += layer.padded_ops
        steps_total += int(layer.steps)
        hw_submissions_total += int(layer.hw_submissions)

    fallback_layers = (
        counts.get(ExecutionClass.HYBRID.value, 0) +
        counts.get(ExecutionClass.CPU_FALLBACK.value, 0) +
        counts.get(ExecutionClass.UNSUPPORTED.value, 0)
    )
    pure_hw_single_seg = bool(layer_list) and all(
        layer.exec_class == ExecutionClass.PURE_HW.value and bool(layer.pure_hw_single_seg)
        for layer in layer_list
    )
    padded_ratio = _safe_ratio(padded_total, logical_total)
    effective_ratio = _safe_ratio(effective_total, logical_total)
    padded_to_effective_ratio = _safe_ratio(padded_total, effective_total)
    return {
        "num_layers":                  len(layer_list),
        "layer_count":                 len(layer_list),
        "pure_hw_layers":              counts.get(ExecutionClass.PURE_HW.value, 0),
        "hybrid_layers":               counts.get(ExecutionClass.HYBRID.value, 0),
        "cpu_fallback_layers":         counts.get(ExecutionClass.CPU_FALLBACK.value, 0),
        "unsupported_layers":          counts.get(ExecutionClass.UNSUPPORTED.value, 0),
        "fallback_layers":             fallback_layers,
        "fallback_reason_layers":      fallback_reason_layers,
        "logical_ops":                 logical_total,
        "effective_ops":               effective_total,
        "padded_ops":                  padded_total,
        "effective_ratio":             effective_ratio,
        "padded_ratio":                padded_ratio,
        "padding_ratio":               padded_ratio,
        "padded_to_effective_ratio":   padded_to_effective_ratio,
        "steps":                       steps_total,
        "total_steps":                 steps_total,
        "hw_submissions":              hw_submissions_total,
        "total_hw_submissions":        hw_submissions_total,
        "pure_hw_single_seg":          pure_hw_single_seg,
    }


def summarize_diagnostics(
    diagnostics: CompileDiagnostics | Mapping[str, Any] | Iterable[LayerDiagnostic],
) -> dict[str, Any]:
    """Summarize a `CompileDiagnostics` object, its dict form, or an iterable of layers."""
    if isinstance(diagnostics, CompileDiagnostics):
        return diagnostics.summary()
    if isinstance(diagnostics, Mapping):
        return CompileDiagnostics.from_dict(diagnostics).summary()
    return summarize_layers(diagnostics)


# Convenience aliases.
summarize = summarize_diagnostics
summarize_totals = summarize_diagnostics


def validate_diagnostics(
    diagnostics: CompileDiagnostics | Mapping[str, Any],
) -> CompileDiagnostics:
    """Validate a diagnostics object or dict, returning the normalized `CompileDiagnostics`."""
    if isinstance(diagnostics, CompileDiagnostics):
        diagnostics.validate()
        return diagnostics
    if isinstance(diagnostics, Mapping):
        return CompileDiagnostics.from_dict(diagnostics)
    raise ValueError(
        f"validate_diagnostics expects CompileDiagnostics or mapping, got {type(diagnostics).__name__}."
    )


__all__ = [
    "SCHEMA_VERSION",
    "ExecutionClass",
    "DiagnosticClass",
    "EXECUTION_CLASSES",
    "LayerDiagnostic",
    "CompileDiagnostics",
    "summarize_layers",
    "summarize_diagnostics",
    "summarize",
    "summarize_totals",
    "validate_diagnostics",
]
