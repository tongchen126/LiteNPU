#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Strictly lazy execution backend registry for `software/llm/backend/`.

Importing this module and querying `list_backends()` or `get_backend_spec()`
NEVER imports `onnxruntime`, `onnxruntime_genai`, `backend.ort`, or
`backend.genai`. Each backend module is loaded on demand only when its runner
or multi-turn backend class is explicitly requested.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable

from litenpu.software.llm.backend.base import (
    BackendSpec,
    BaseLlmRunner,
    BaseMultiTurnBackend,
)


_BUILTIN_ORDER: tuple[str, ...] = ("ort", "genai")

_BACKEND_REGISTRY: dict[str, BackendSpec] = {
    "ort": BackendSpec(
        name="ort",
        module_path="litenpu.software.llm.backend.ort",
        runner_cls_name="LitenpuOrtRunner",
        multiturn_cls_name="OrtMultiTurnBackend",
        supports_vision=True,
        supports_kv_slot_export=True,
        description=(
            "Pure ONNX Runtime backend (CustomOp / Plugin EP, hybrid GDN, "
            "3D MRoPE vision, host-RAM KV slot export/import)."
        ),
    ),
    "genai": BackendSpec(
        name="genai",
        module_path="litenpu.software.llm.backend.genai",
        runner_cls_name="LitenpuGenaiRunner",
        multiturn_cls_name="GenaiMultiTurnBackend",
        supports_vision=False,
        supports_kv_slot_export=False,
        description=(
            "onnxruntime-genai C++ Generator backend for standard KV-cache "
            "text decoders."
        ),
    ),
}


def _normalize_backend_name(name: str) -> str:
    norm = str(name).strip().lower()
    if not norm:
        raise ValueError("Backend name must be a non-empty string.")
    return norm


def _validate_cls_args(
    runner_cls: type[BaseLlmRunner] | None,
    multiturn_cls: type[BaseMultiTurnBackend] | None,
) -> None:
    if runner_cls is not None and (
        not isinstance(runner_cls, type) or not issubclass(runner_cls, BaseLlmRunner)
    ):
        raise TypeError(
            f"runner_cls must be a BaseLlmRunner subclass, got {runner_cls!r}."
        )
    if multiturn_cls is not None and (
        not isinstance(multiturn_cls, type)
        or not issubclass(multiturn_cls, BaseMultiTurnBackend)
    ):
        raise TypeError(
            f"multiturn_cls must be a BaseMultiTurnBackend subclass, got {multiturn_cls!r}."
        )


def register_backend(
    name: str,
    *,
    runner_cls: type[BaseLlmRunner] | None = None,
    multiturn_cls: type[BaseMultiTurnBackend] | None = None,
    module_path: str | None = None,
    runner_cls_name: str | None = None,
    multiturn_cls_name: str | None = None,
    supports_vision: bool | None = None,
    supports_kv_slot_export: bool | None = None,
    description: str | None = None,
) -> BackendSpec | Callable[[type[Any]], type[Any]]:
    """Register a backend dynamically (either via direct call or `@register_backend(name)`)."""
    key = _normalize_backend_name(name)
    _validate_cls_args(runner_cls, multiturn_cls)

    def _upsert(
        r_cls: type[BaseLlmRunner] | None,
        m_cls: type[BaseMultiTurnBackend] | None,
    ) -> BackendSpec:
        prev = _BACKEND_REGISTRY.get(key)
        eff_r_cls = r_cls if r_cls is not None else (prev.runner_cls if prev else None)
        eff_m_cls = m_cls if m_cls is not None else (prev.multiturn_cls if prev else None)
        eff_mod = (
            module_path
            if module_path is not None
            else (
                r_cls.__module__
                if r_cls is not None
                else (
                    m_cls.__module__
                    if m_cls is not None
                    else (prev.module_path if prev else "")
                )
            )
        )
        eff_r_name = (
            runner_cls_name
            if runner_cls_name is not None
            else (
                eff_r_cls.__name__
                if eff_r_cls is not None
                else (prev.runner_cls_name if prev else "")
            )
        )
        eff_m_name = (
            multiturn_cls_name
            if multiturn_cls_name is not None
            else (
                eff_m_cls.__name__
                if eff_m_cls is not None
                else (prev.multiturn_cls_name if prev else "")
            )
        )
        eff_vis = (
            bool(supports_vision)
            if supports_vision is not None
            else (prev.supports_vision if prev else False)
        )
        if supports_kv_slot_export is not None:
            eff_kv = bool(supports_kv_slot_export)
        elif eff_m_cls is not None:
            eff_kv = bool(getattr(eff_m_cls, "supports_kv_slot_export", False))
        else:
            eff_kv = prev.supports_kv_slot_export if prev else False
        eff_desc = (
            description
            if description is not None
            else (prev.description if prev else "")
        )
        spec = BackendSpec(
            name=key,
            module_path=str(eff_mod),
            runner_cls_name=str(eff_r_name),
            multiturn_cls_name=str(eff_m_name),
            supports_vision=eff_vis,
            supports_kv_slot_export=eff_kv,
            description=str(eff_desc),
            runner_cls=eff_r_cls,
            multiturn_cls=eff_m_cls,
        )
        _BACKEND_REGISTRY[key] = spec
        return spec

    def _decorator(cls: type[Any]) -> type[Any]:
        if isinstance(cls, type) and issubclass(cls, BaseLlmRunner):
            _upsert(cls, None)
            return cls
        if isinstance(cls, type) and issubclass(cls, BaseMultiTurnBackend):
            _upsert(None, cls)
            return cls
        raise TypeError(
            "@register_backend decorator must be applied to a BaseLlmRunner or "
            f"BaseMultiTurnBackend subclass, got {cls!r}."
        )

    if runner_cls is not None or multiturn_cls is not None or module_path is not None:
        spec = _upsert(runner_cls, multiturn_cls)

        class _RegisteredBackendSpec(BackendSpec):
            def __call__(self, cls: type[Any]) -> type[Any]:
                return _decorator(cls)

        return _RegisteredBackendSpec(
            name=spec.name,
            module_path=spec.module_path,
            runner_cls_name=spec.runner_cls_name,
            multiturn_cls_name=spec.multiturn_cls_name,
            supports_vision=spec.supports_vision,
            supports_kv_slot_export=spec.supports_kv_slot_export,
            description=spec.description,
            runner_cls=spec.runner_cls,
            multiturn_cls=spec.multiturn_cls,
        )

    return _decorator


def unregister_backend(name: str) -> None:
    """Remove a non-builtin backend registration (primarily for test cleanup)."""
    key = _normalize_backend_name(name)
    if key in _BUILTIN_ORDER:
        raise ValueError(f"Cannot unregister builtin backend {key!r}.")
    _BACKEND_REGISTRY.pop(key, None)


def list_backends() -> list[str]:
    """Return registered backend names (`['ort', 'genai', ...]`) without importing modules."""
    ordered = [b for b in _BUILTIN_ORDER if b in _BACKEND_REGISTRY]
    extras = [b for b in _BACKEND_REGISTRY if b not in _BUILTIN_ORDER]
    return ordered + extras


def get_backend_spec(name: str) -> BackendSpec:
    """Return the `BackendSpec` for `name` without importing its backend module."""
    key = _normalize_backend_name(name)
    spec = _BACKEND_REGISTRY.get(key)
    if spec is None:
        known = ", ".join(list_backends())
        raise KeyError(f"Unknown LLM backend {name!r}; registered backends: [{known}].")
    return spec


def get_runner_class(name: str) -> type[BaseLlmRunner]:
    """Lazily resolve and return the `BaseLlmRunner` class for backend `name`."""
    spec = get_backend_spec(name)
    if spec.runner_cls is not None:
        return spec.runner_cls
    if not spec.module_path or not spec.runner_cls_name:
        raise RuntimeError(
            f"Backend {spec.name!r} does not define a single-turn runner class."
        )
    mod = importlib.import_module(spec.module_path)
    cls = getattr(mod, spec.runner_cls_name)
    if not isinstance(cls, type) or not issubclass(cls, BaseLlmRunner):
        raise TypeError(
            f"Backend {spec.name!r} runner {spec.runner_cls_name!r} is not a BaseLlmRunner."
        )
    return cls


def get_multiturn_backend_class(name: str) -> type[BaseMultiTurnBackend]:
    """Lazily resolve and return the `BaseMultiTurnBackend` class for backend `name`."""
    spec = get_backend_spec(name)
    if spec.multiturn_cls is not None:
        return spec.multiturn_cls
    if not spec.module_path or not spec.multiturn_cls_name:
        raise RuntimeError(
            f"Backend {spec.name!r} does not define a multi-turn backend class."
        )
    mod = importlib.import_module(spec.module_path)
    cls = getattr(mod, spec.multiturn_cls_name)
    if not isinstance(cls, type) or not issubclass(cls, BaseMultiTurnBackend):
        raise TypeError(
            f"Backend {spec.name!r} multiturn class {spec.multiturn_cls_name!r} "
            "is not a BaseMultiTurnBackend."
        )
    return cls


def create_runner(name: str, *args: Any, **kwargs: Any) -> BaseLlmRunner:
    """Instantiate the `BaseLlmRunner` for backend `name`."""
    cls = get_runner_class(name)
    return cls(*args, **kwargs)


def create_multiturn_backend(
    name: str, *args: Any, **kwargs: Any
) -> BaseMultiTurnBackend:
    """Instantiate the `BaseMultiTurnBackend` for backend `name`."""
    cls = get_multiturn_backend_class(name)
    return cls(*args, **kwargs)


__all__ = [
    "create_multiturn_backend",
    "create_runner",
    "get_backend_spec",
    "get_multiturn_backend_class",
    "get_runner_class",
    "list_backends",
    "register_backend",
    "unregister_backend",
]
