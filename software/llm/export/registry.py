#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Strictly lazy exporter registry for `software/llm/export/`.

Importing this module and calling `list_exporters()` or `get_exporter_spec()`
NEVER imports `hf_exporter`, `onnx_exporter`, `onnxruntime`,
`onnxruntime_genai`, or `fastapi`. Each exporter module is loaded on demand
only when its class is explicitly requested.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable

from litenpu.software.llm.export.base import BaseLlmExporter, ExporterSpec


_BUILTIN_ORDER: tuple[str, ...] = ("hf", "onnx")

_EXPORTER_REGISTRY: dict[str, ExporterSpec] = {
    "hf": ExporterSpec(
        name="hf",
        module_path="litenpu.software.llm.export.hf_exporter",
        exporter_cls_name="HfSafetensorsExporter",
        default_lm_head_dtype="fp16",
        description=(
            "HuggingFace / ModelScope SafeTensors -> LiteNPU W4A8 stateful "
            "ONNX bundle exporter (pure NumPy, zero torch/ORT dependency)."
        ),
    ),
    "onnx": ExporterSpec(
        name="onnx",
        module_path="litenpu.software.llm.export.onnx_exporter",
        exporter_cls_name="OnnxRewriteExporter",
        default_lm_head_dtype="keep",
        description=(
            "Pre-exported ONNX LLM -> LiteNPU W4A8 bundle rewriter and compiler "
            "(preserves host ORT fused kernels and multimodal/GDN sidecars)."
        ),
    ),
}


def _normalize_exporter_name(name: str) -> str:
    norm = str(name).strip().lower()
    if not norm:
        raise ValueError("Exporter name must be a non-empty string.")
    return norm


def _validate_exporter_cls(exporter_cls: type[BaseLlmExporter] | None) -> None:
    if exporter_cls is not None and (
        not isinstance(exporter_cls, type) or not issubclass(exporter_cls, BaseLlmExporter)
    ):
        raise TypeError(
            f"exporter_cls must be a BaseLlmExporter subclass, got {exporter_cls!r}."
        )


def register_exporter(
    name: str,
    *,
    exporter_cls: type[BaseLlmExporter] | None = None,
    module_path: str | None = None,
    exporter_cls_name: str | None = None,
    default_lm_head_dtype: str | None = None,
    description: str | None = None,
) -> ExporterSpec | Callable[[type[BaseLlmExporter]], type[BaseLlmExporter]]:
    """Register an exporter dynamically via direct call or `@register_exporter(name)`."""
    key = _normalize_exporter_name(name)
    _validate_exporter_cls(exporter_cls)

    def _upsert(cls: type[BaseLlmExporter] | None) -> ExporterSpec:
        prev = _EXPORTER_REGISTRY.get(key)
        eff_cls = cls if cls is not None else (prev.exporter_cls if prev else None)
        eff_mod = (
            module_path
            if module_path is not None
            else (
                cls.__module__
                if cls is not None
                else (prev.module_path if prev else "")
            )
        )
        eff_cls_name = (
            exporter_cls_name
            if exporter_cls_name is not None
            else (
                eff_cls.__name__
                if eff_cls is not None
                else (prev.exporter_cls_name if prev else "")
            )
        )
        eff_lm_head = (
            default_lm_head_dtype
            if default_lm_head_dtype is not None
            else (
                str(getattr(eff_cls, "default_lm_head_dtype", "keep"))
                if eff_cls is not None
                else (prev.default_lm_head_dtype if prev else "keep")
            )
        )
        eff_desc = (
            description
            if description is not None
            else (
                getattr(eff_cls, "description", "")
                if eff_cls is not None and getattr(eff_cls, "description", "")
                else (prev.description if prev else "")
            )
        )
        spec = ExporterSpec(
            name=key,
            module_path=str(eff_mod),
            exporter_cls_name=str(eff_cls_name),
            default_lm_head_dtype=str(eff_lm_head),
            description=str(eff_desc),
            exporter_cls=eff_cls,
        )
        _EXPORTER_REGISTRY[key] = spec
        return spec

    def _decorator(cls: type[BaseLlmExporter]) -> type[BaseLlmExporter]:
        _validate_exporter_cls(cls)
        _upsert(cls)
        return cls

    if exporter_cls is not None or module_path is not None:
        spec = _upsert(exporter_cls)

        class _RegisteredExporterSpec(ExporterSpec):
            def __call__(self, cls: type[BaseLlmExporter]) -> type[BaseLlmExporter]:
                return _decorator(cls)

        return _RegisteredExporterSpec(
            name=spec.name,
            module_path=spec.module_path,
            exporter_cls_name=spec.exporter_cls_name,
            default_lm_head_dtype=spec.default_lm_head_dtype,
            description=spec.description,
            exporter_cls=spec.exporter_cls,
        )

    return _decorator


def unregister_exporter(name: str) -> None:
    """Remove a non-builtin exporter registration (primarily for test cleanup)."""
    key = _normalize_exporter_name(name)
    if key in _BUILTIN_ORDER:
        raise ValueError(f"Cannot unregister builtin exporter {key!r}.")
    _EXPORTER_REGISTRY.pop(key, None)


def list_exporters() -> list[str]:
    """Return registered exporter names (`['hf', 'onnx', ...]`) without importing modules."""
    ordered = [e for e in _BUILTIN_ORDER if e in _EXPORTER_REGISTRY]
    extras = [e for e in _EXPORTER_REGISTRY if e not in _BUILTIN_ORDER]
    return ordered + extras


def get_exporter_spec(name: str) -> ExporterSpec:
    """Return the `ExporterSpec` for `name` without importing its exporter module."""
    key = _normalize_exporter_name(name)
    spec = _EXPORTER_REGISTRY.get(key)
    if spec is None:
        known = ", ".join(list_exporters())
        raise KeyError(
            f"Unknown LLM exporter {name!r}; registered exporters: [{known}]."
        )
    return spec


def get_exporter_class(name: str) -> type[BaseLlmExporter]:
    """Lazily import and return the `BaseLlmExporter` subclass for `name`."""
    spec = get_exporter_spec(name)
    if spec.exporter_cls is not None:
        return spec.exporter_cls
    if not spec.module_path or not spec.exporter_cls_name:
        raise RuntimeError(
            f"Exporter {spec.name!r} does not define a module/class target."
        )
    mod = importlib.import_module(spec.module_path)
    cls = getattr(mod, spec.exporter_cls_name)
    if not isinstance(cls, type) or not issubclass(cls, BaseLlmExporter):
        raise TypeError(
            f"Exporter {spec.name!r} class {spec.exporter_cls_name!r} is not a BaseLlmExporter."
        )
    return cls


def create_exporter(name: str, *args: Any, **kwargs: Any) -> BaseLlmExporter:
    """Instantiate the registered `BaseLlmExporter` for `name`."""
    cls = get_exporter_class(name)
    return cls(*args, **kwargs)


__all__ = [
    "create_exporter",
    "get_exporter_class",
    "get_exporter_spec",
    "list_exporters",
    "register_exporter",
    "unregister_exporter",
]
