#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Model adapter registry and auto-detection for `software/llm/model/`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, TypeVar

from litenpu.software.llm.model.base import (
    BaseModelAdapter,
    BaseVisionAdapter,
    extract_chat_template_text,
)
from litenpu.software.llm.model.config import (
    LlmModelConfig,
    load_llm_model_config,
    load_tokenizer_config,
)


_TAdapter = TypeVar("_TAdapter", bound=BaseModelAdapter)

_REGISTRY: dict[str, type[BaseModelAdapter]] = {}
_ALIASES: dict[str, str] = {}
_BUILTINS_LOADED: bool = False


def _normalize_key(name: str) -> str:
    return str(name).strip().lower()


def register_model_adapter(cls: type[_TAdapter]) -> type[_TAdapter]:
    """Class decorator registering a concrete `BaseModelAdapter` and its aliases."""
    if not isinstance(cls, type) or not issubclass(cls, BaseModelAdapter):
        raise TypeError(
            f"register_model_adapter requires a BaseModelAdapter subclass, got {cls!r}."
        )
    canonical = _normalize_key(cls.name)
    if not canonical:
        raise ValueError(f"Adapter class {cls.__name__} must define a non-empty `name`.")
    _REGISTRY[canonical] = cls
    _ALIASES[canonical] = canonical
    for alias in getattr(cls, "aliases", ()):
        norm_alias = _normalize_key(alias)
        if norm_alias:
            _ALIASES[norm_alias] = canonical
    return cls


def _ensure_builtin_adapters_loaded() -> None:
    """Import all built-in adapter modules once (strictly lazy, no heavy deps)."""
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    # Registration order defines deterministic listing & tie-breaking order.
    from litenpu.software.llm.model import (  # noqa: F401
        deepseek,
        gemma,
        generic,
        llama_mistral,
        qwen,
    )


def list_model_adapters() -> list[str]:
    """Return canonical names of all registered model adapters in deterministic order."""
    _ensure_builtin_adapters_loaded()
    preferred = (
        "qwen2.5",
        "qwen3",
        "qwen3.5",
        "gemma",
        "llama3",
        "mistral",
        "zephyr",
        "deepseek",
        "plain",
    )
    ordered = [name for name in preferred if name in _REGISTRY]
    extras = [name for name in _REGISTRY if name not in preferred]
    return ordered + extras


def get_model_adapter_class(name_or_alias: str) -> type[BaseModelAdapter]:
    """Resolve a registered `BaseModelAdapter` class by canonical name or alias."""
    _ensure_builtin_adapters_loaded()
    key = _normalize_key(name_or_alias)
    canonical = _ALIASES.get(key)
    if canonical is None or canonical not in _REGISTRY:
        known = ", ".join(list_model_adapters())
        raise KeyError(
            f"Unknown model adapter {name_or_alias!r}; registered adapters: [{known}]."
        )
    return _REGISTRY[canonical]


def create_model_adapter(
    name_or_alias: str,
    *,
    model_config: LlmModelConfig | None = None,
    tokenizer_config: Mapping[str, Any] | None = None,
    vision_adapter: BaseVisionAdapter | None = None,
) -> BaseModelAdapter:
    """Instantiate a registered model adapter by canonical name or alias."""
    cls = get_model_adapter_class(name_or_alias)
    return cls(
        model_config=model_config,
        tokenizer_config=tokenizer_config,
        vision_adapter=vision_adapter,
    )


def _coerce_model_config(
    model_config: LlmModelConfig | Mapping[str, Any] | None,
) -> LlmModelConfig | None:
    if model_config is None or isinstance(model_config, LlmModelConfig):
        return model_config
    if isinstance(model_config, Mapping):
        if isinstance(model_config.get("llm_config"), Mapping):
            return LlmModelConfig.from_manifest_dict(model_config["llm_config"])
        return LlmModelConfig.from_manifest_dict(model_config)
    raise TypeError(
        f"model_config must be LlmModelConfig, Mapping, or None; got {type(model_config).__name__}."
    )


def detect_model_adapter(
    bundle_dir: Path | str | None = None,
    *,
    model_config: LlmModelConfig | Mapping[str, Any] | None = None,
    tokenizer_config: Mapping[str, Any] | None = None,
    tokenizer_chat_template: str | None = None,
    template_override: str | None = None,
) -> BaseModelAdapter:
    """Auto-detect (or explicitly override) the best `BaseModelAdapter` for a bundle/config."""
    _ensure_builtin_adapters_loaded()

    cfg = _coerce_model_config(model_config)
    tc: dict[str, Any] | None = (
        dict(tokenizer_config) if isinstance(tokenizer_config, Mapping) else None
    )

    if bundle_dir is not None:
        bdir = Path(bundle_dir)
        if cfg is None:
            try:
                cfg = load_llm_model_config(bdir)
            except (FileNotFoundError, ValueError, KeyError, TypeError):
                cfg = None
        if tc is None:
            loaded_tc = load_tokenizer_config(bdir)
            if loaded_tc:
                tc = loaded_tc

    if template_override is not None:
        override = _normalize_key(template_override)
        if override and override != "auto":
            return create_model_adapter(
                override,
                model_config=cfg,
                tokenizer_config=tc,
            )

    tpl = extract_chat_template_text(tc, tokenizer_chat_template)
    best_cls: type[BaseModelAdapter] | None = None
    best_score = 0
    for name in list_model_adapters():
        cls = _REGISTRY[name]
        score = int(
            cls.matches(
                model_config=cfg,
                tokenizer_config=tc,
                tokenizer_chat_template=tpl,
            )
        )
        if score > best_score:
            best_score = score
            best_cls = cls

    if best_cls is None:
        best_cls = get_model_adapter_class("plain")
    return best_cls(model_config=cfg, tokenizer_config=tc)
