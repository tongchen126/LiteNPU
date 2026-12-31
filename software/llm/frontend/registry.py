#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Strictly lazy frontend registry for `software/llm/frontend/`.

Importing this module and calling `list_frontends()` or `get_frontend_spec()`
NEVER imports `cli`, `chat_session`, `openai_server`, `fastapi`, `uvicorn`,
`onnxruntime`, or `onnxruntime_genai`.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable

from litenpu.software.llm.frontend.base import BaseLlmFrontend, FrontendSpec


_BUILTIN_ORDER: tuple[str, ...] = ("cli", "openai")

_FRONTEND_REGISTRY: dict[str, FrontendSpec] = {
    "cli": FrontendSpec(
        name="cli",
        module_path="litenpu.software.llm.frontend.cli",
        frontend_cls_name="CliLlmFrontend",
        description="Unified single-turn runner and multi-turn interactive/scripted CLI frontend.",
    ),
    "openai": FrontendSpec(
        name="openai",
        module_path="litenpu.software.llm.frontend.openai_server",
        frontend_cls_name="OpenAIServerFrontend",
        description="OpenAI-compatible HTTP/SSE chat completions server frontend.",
    ),
}


def _normalize_frontend_name(name: str) -> str:
    norm = str(name).strip().lower()
    if not norm:
        raise ValueError("Frontend name must be a non-empty string.")
    return norm


def _validate_frontend_cls(frontend_cls: type[BaseLlmFrontend] | None) -> None:
    if frontend_cls is not None and (
        not isinstance(frontend_cls, type) or not issubclass(frontend_cls, BaseLlmFrontend)
    ):
        raise TypeError(
            f"frontend_cls must be a BaseLlmFrontend subclass, got {frontend_cls!r}."
        )


def register_frontend(
    name: str,
    *,
    frontend_cls: type[BaseLlmFrontend] | None = None,
    module_path: str | None = None,
    frontend_cls_name: str | None = None,
    description: str | None = None,
) -> FrontendSpec | Callable[[type[BaseLlmFrontend]], type[BaseLlmFrontend]]:
    """Register a frontend dynamically via direct call or `@register_frontend(name)`."""
    key = _normalize_frontend_name(name)
    _validate_frontend_cls(frontend_cls)

    def _upsert(cls: type[BaseLlmFrontend] | None) -> FrontendSpec:
        prev = _FRONTEND_REGISTRY.get(key)
        eff_cls = cls if cls is not None else (prev.frontend_cls if prev else None)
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
            frontend_cls_name
            if frontend_cls_name is not None
            else (
                eff_cls.__name__
                if eff_cls is not None
                else (prev.frontend_cls_name if prev else "")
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
        spec = FrontendSpec(
            name=key,
            module_path=str(eff_mod),
            frontend_cls_name=str(eff_cls_name),
            description=str(eff_desc),
            frontend_cls=eff_cls,
        )
        _FRONTEND_REGISTRY[key] = spec
        return spec

    def _decorator(cls: type[BaseLlmFrontend]) -> type[BaseLlmFrontend]:
        _validate_frontend_cls(cls)
        _upsert(cls)
        return cls

    if frontend_cls is not None or module_path is not None:
        spec = _upsert(frontend_cls)

        class _RegisteredFrontendSpec(FrontendSpec):
            def __call__(self, cls: type[BaseLlmFrontend]) -> type[BaseLlmFrontend]:
                return _decorator(cls)

        return _RegisteredFrontendSpec(
            name=spec.name,
            module_path=spec.module_path,
            frontend_cls_name=spec.frontend_cls_name,
            description=spec.description,
            frontend_cls=spec.frontend_cls,
        )

    return _decorator


def unregister_frontend(name: str) -> None:
    """Remove a non-builtin frontend registration (primarily for test cleanup)."""
    key = _normalize_frontend_name(name)
    if key in _BUILTIN_ORDER:
        raise ValueError(f"Cannot unregister builtin frontend {key!r}.")
    _FRONTEND_REGISTRY.pop(key, None)


def list_frontends() -> list[str]:
    """Return registered frontend names (`['cli', 'openai', ...]`) without importing modules."""
    ordered = [f for f in _BUILTIN_ORDER if f in _FRONTEND_REGISTRY]
    extras = [f for f in _FRONTEND_REGISTRY if f not in _BUILTIN_ORDER]
    return ordered + extras


def get_frontend_spec(name: str) -> FrontendSpec:
    """Return the `FrontendSpec` for `name` without importing its frontend module."""
    key = _normalize_frontend_name(name)
    spec = _FRONTEND_REGISTRY.get(key)
    if spec is None:
        known = ", ".join(list_frontends())
        raise KeyError(
            f"Unknown LLM frontend {name!r}; registered frontends: [{known}]."
        )
    return spec


def get_frontend_class(name: str) -> type[BaseLlmFrontend]:
    """Lazily import and return the `BaseLlmFrontend` subclass for `name`."""
    spec = get_frontend_spec(name)
    if spec.frontend_cls is not None:
        return spec.frontend_cls
    if not spec.module_path or not spec.frontend_cls_name:
        raise RuntimeError(
            f"Frontend {spec.name!r} does not define a module/class target."
        )
    mod = importlib.import_module(spec.module_path)
    cls = getattr(mod, spec.frontend_cls_name)
    if not isinstance(cls, type) or not issubclass(cls, BaseLlmFrontend):
        raise TypeError(
            f"Frontend {spec.name!r} class {spec.frontend_cls_name!r} is not a BaseLlmFrontend."
        )
    return cls


def create_frontend(name: str, *args: Any, **kwargs: Any) -> BaseLlmFrontend:
    """Instantiate the registered `BaseLlmFrontend` for `name`."""
    cls = get_frontend_class(name)
    return cls(*args, **kwargs)


__all__ = [
    "create_frontend",
    "get_frontend_class",
    "get_frontend_spec",
    "list_frontends",
    "register_frontend",
    "unregister_frontend",
]
