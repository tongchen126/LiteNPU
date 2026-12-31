#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""OpenAI-compatible FastAPI + Uvicorn HTTP/SSE server frontend for LiteNPU LLMs.

Features:
  * Standard OpenAI endpoints:
      - `GET  /health`
      - `GET  /v1/models`
      - `GET  /v1/models/{model_id:path}`
      - `POST /v1/chat/completions` (sync & SSE `stream: true`, `include_usage`)
      - `POST /v1/completions` (sync & SSE `stream: true`, `include_usage`)
  * Multi-slot host-RAM LRU KV/state prefix cache (`HostLruKvCachePool`) when
    running on KV-slot-capable backends (`--backend ort`).
  * Reasoning/answer separation (`<think>...</think>` -> `reasoning_content` vs
    `content`) via `ThinkingStreamFilter`.
  * Multimodal `image_url` support (`data:image/...;base64,...` always enabled;
    local `file://` / filesystem paths gated behind `--allow-local-image-paths`).
  * Strict lazy backend loading via `backend.registry`: `--backend ort` never
    imports `onnxruntime_genai`, and `--backend genai` never imports `onnxruntime`.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, AsyncIterator, Callable, Mapping, Sequence
from urllib.parse import unquote, urlparse
import uuid

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

from litenpu.software.llm.backend.base import (
    BaseMultiTurnBackend,
    OrtExecutionOptions,
    parse_ort_spin_flag,
)
from litenpu.software.llm.backend.registry import (
    create_multiturn_backend,
    get_backend_spec,
)
from litenpu.software.llm.common.streaming import (
    ThinkingStreamFilter,
    prefix_opens_thinking,
)
from litenpu.software.llm.common.telemetry import (
    resolve_custom_op_plugin_path,
    resolve_ep_plugin_path,
    validate_device_uri,
)
from litenpu.software.llm.frontend.kv_cache_pool import (
    HostLruKvCachePool,
    KvPrefixMatch,
)
from litenpu.software.llm.model.base import BaseModelAdapter
from litenpu.software.llm.model.qwen35_vision import decode_data_uri_or_base64
from litenpu.software.llm.model.registry import detect_model_adapter

try:
    from litenpu.software.llm.frontend.base import BaseLlmFrontend
except ImportError:  # pragma: no cover - fallback when base.py is built in parallel
    from abc import ABC, abstractmethod

    class BaseLlmFrontend(ABC):  # type: ignore[no-redef]
        name: str = "base"

        @abstractmethod
        def run(self, args: argparse.Namespace) -> int:
            raise NotImplementedError


# --------------------------------------------------------------------------- #
# Configuration & Internal Runtime Config Adapter                             #
# --------------------------------------------------------------------------- #


@dataclass
class OpenAIServerConfig:
    """Configuration for `OpenAIServerService` and `serve_llm.py`."""

    bundle_dir: Path
    backend: str = "ort"
    plugin_so: Path | None = None
    ep_plugin_so: Path | None = None
    execution_provider: str = "custom_op"
    engine_mask: int | None = None
    fallback_policy: str | None = None
    uri: str = "npu://"
    hw_dir: Path | None = None
    host: str = "0.0.0.0"
    port: int = 8000
    model_id: str | None = None
    api_key: str | None = None
    max_kv_slots: int = 8
    max_kv_ram_mib: float = 0.0
    max_context_len: int = 2048
    default_max_tokens: int = 256
    template: str | None = None
    default_thinking: bool | None = None
    image_max_pixels: int | None = None
    allow_local_image_paths: bool = False
    ort_threads: int | None = None
    inter_op_threads: int | None = None
    allow_spinning: bool | None = None
    cpu_affinity: str | None = None
    log_level: str = "info"

    def __post_init__(self) -> None:
        self.bundle_dir = Path(self.bundle_dir)
        self.backend = str(self.backend).strip().lower()
        if self.plugin_so is not None:
            self.plugin_so = Path(self.plugin_so)
        if self.ep_plugin_so is not None:
            self.ep_plugin_so = Path(self.ep_plugin_so)
        if self.hw_dir is not None:
            self.hw_dir = Path(self.hw_dir)
        if self.api_key is not None and not str(self.api_key).strip():
            self.api_key = None


@dataclass
class _ServerRuntimeConfig:
    """Duck-typed runtime config matching attributes read by ORT & GenAI backends."""

    max_new_tokens: int = 256
    max_context_len: int = 2048
    temperature: float = 0.0
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.0
    seed: int = 42
    merge_pending_token: bool = True
    image_max_pixels: int | None = None
    do_sample: bool | None = None
    repetition_window: int = 128


# --------------------------------------------------------------------------- #
# OpenAI API Error & Pydantic Request Schemas                                 #
# --------------------------------------------------------------------------- #


class OpenAIAPIError(Exception):
    """Structured OpenAI-compatible HTTP error payload."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        error_type: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = str(message)
        self.status_code = int(status_code)
        self.error_type = str(error_type)
        self.param = param
        self.code = code

    def to_payload(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "param": self.param,
                "code": self.code,
            }
        }


class ChatMessage(BaseModel):
    role: str
    content: Any = None
    name: str | None = None

    model_config = ConfigDict(extra="allow")


class StreamOptions(BaseModel):
    include_usage: bool = False

    model_config = ConfigDict(extra="allow")


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    user: str | None = None
    session_id: str | None = None
    seed: int | None = None
    n: int = 1
    chat_template_kwargs: dict[str, Any] | None = None
    reasoning_effort: str | None = None
    effort: str | None = None

    model_config = ConfigDict(extra="allow")


class CompletionRequest(BaseModel):
    model: str
    prompt: str | list[str]
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    user: str | None = None
    session_id: str | None = None
    seed: int | None = None
    n: int = 1
    echo: bool = False

    model_config = ConfigDict(extra="allow")


@dataclass(frozen=True)
class _ResolvedSampling:
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float
    seed: int | None


@dataclass(frozen=True)
class _PreparedExecution:
    request_id: str
    created: int
    model_id: str
    user_key: str | None
    prompt_text: str
    base_prompt_ids: list[int]
    stop_strings: tuple[str, ...]
    sampling: _ResolvedSampling
    prefix_open: bool
    is_chat: bool
    include_usage: bool
    echo: bool
    image_sources: tuple[Any, ...]
    image_signatures: tuple[str, ...]


# --------------------------------------------------------------------------- #
# Helper Functions                                                            #
# --------------------------------------------------------------------------- #


def _normalize_stop_param(stop: str | list[str] | None) -> tuple[str, ...]:
    if stop is None:
        return ()
    if isinstance(stop, str):
        return (stop,) if stop else ()
    out: list[str] = []
    for item in stop:
        s = str(item)
        if s and s not in out:
            out.append(s)
    return tuple(out)


def _merge_stop_strings(*groups: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    for group in groups:
        for s in group:
            if s and s not in out:
                out.append(str(s))
    return tuple(out)


def _resolve_user_key(
    request_user: str | None,
    header_session: str | None,
    request_session_id: str | None,
) -> str | None:
    for candidate in (request_user, header_session, request_session_id):
        if isinstance(candidate, str):
            trimmed = candidate.strip()
            if trimmed:
                return trimmed
    return None


def _resolve_sampling(
    *,
    max_tokens: int | None,
    default_max_tokens: int,
    temperature: float | None,
    top_p: float | None,
    top_k: int | None,
    repetition_penalty: float | None,
    seed: int | None,
    n: int,
) -> _ResolvedSampling:
    if int(n) != 1:
        raise OpenAIAPIError(
            f"Only n=1 is supported (got n={n}).",
            status_code=400,
            param="n",
        )
    eff_max = int(default_max_tokens if max_tokens is None else max_tokens)
    if eff_max < 1:
        raise OpenAIAPIError(
            f"max_tokens must be >= 1 (got {eff_max}).",
            status_code=400,
            param="max_tokens",
        )
    eff_temp = float(0.0 if temperature is None else temperature)
    if not math.isfinite(eff_temp) or eff_temp < 0.0:
        raise OpenAIAPIError(
            f"temperature must be finite and >= 0.0 (got {eff_temp!r}).",
            status_code=400,
            param="temperature",
        )
    eff_top_p = float(0.9 if top_p is None else top_p)
    if not math.isfinite(eff_top_p) or not (0.0 < eff_top_p <= 1.0):
        raise OpenAIAPIError(
            f"top_p must be finite and in (0, 1] (got {eff_top_p!r}).",
            status_code=400,
            param="top_p",
        )
    eff_top_k = int(50 if top_k is None else top_k)
    if eff_top_k < 0:
        raise OpenAIAPIError(
            f"top_k must be >= 0 (got {eff_top_k}).",
            status_code=400,
            param="top_k",
        )
    eff_rep = float(1.0 if repetition_penalty is None else repetition_penalty)
    if not math.isfinite(eff_rep) or eff_rep < 1.0:
        raise OpenAIAPIError(
            f"repetition_penalty must be finite and >= 1.0 (got {eff_rep!r}).",
            status_code=400,
            param="repetition_penalty",
        )
    eff_seed = int(seed) if seed is not None else None
    return _ResolvedSampling(
        max_tokens=eff_max,
        temperature=eff_temp,
        top_p=eff_top_p,
        top_k=eff_top_k,
        repetition_penalty=eff_rep,
        seed=eff_seed,
    )


def _extract_images_from_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    allow_local_image_paths: bool,
) -> tuple[list[Any], list[str]]:
    """Extract and validate OpenAI `image_url` parts in message order."""
    sources: list[Any] = []
    signatures: list[str] = []

    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, (list, tuple)):
            continue
        for part in content:
            if not isinstance(part, Mapping):
                continue
            ptype = str(part.get("type", "")).strip().lower()
            if ptype not in ("image_url", "image", "input_image"):
                continue

            raw_url: Any = part.get("image_url")
            if isinstance(raw_url, Mapping):
                raw_url = raw_url.get("url")
            if raw_url is None:
                raw_url = part.get("url")
            if not isinstance(raw_url, str) or not raw_url.strip():
                raise OpenAIAPIError(
                    "Image content part is missing a non-empty 'image_url.url' string.",
                    status_code=400,
                    param="messages",
                )
            url = raw_url.strip()

            if url.startswith("data:"):
                try:
                    raw_bytes = decode_data_uri_or_base64(url)
                except ValueError as exc:
                    raise OpenAIAPIError(
                        f"Invalid base64 image data URI: {exc}",
                        status_code=400,
                        param="messages",
                    ) from exc
                digest = hashlib.sha256(raw_bytes).hexdigest()
                sources.append(url)
                signatures.append(f"data:{digest}")
            elif url.startswith(("http://", "https://")):
                raise OpenAIAPIError(
                    "Remote HTTP(S) image URLs are disabled for security; "
                    "pass a base64 'data:image/...;base64,...' data URI instead.",
                    status_code=400,
                    param="messages",
                )
            else:
                if not allow_local_image_paths:
                    raise OpenAIAPIError(
                        "Local image paths and file:// URIs are disabled on this server; "
                        "pass a base64 'data:image/...;base64,...' data URI or start the "
                        "server with --allow-local-image-paths.",
                        status_code=400,
                        param="messages",
                    )
                local_str = (
                    unquote(urlparse(url).path) if url.startswith("file://") else url
                )
                p = Path(local_str)
                if not p.is_file():
                    raise OpenAIAPIError(
                        f"Local image file not found: {p.name}",
                        status_code=400,
                        param="messages",
                    )
                try:
                    st = p.stat()
                    resolved = str(p.resolve())
                except OSError as exc:
                    raise OpenAIAPIError(
                        f"Failed to stat local image file '{p.name}': {exc}",
                        status_code=400,
                        param="messages",
                    ) from exc
                sources.append(p)
                signatures.append(f"file:{resolved}:{int(st.st_mtime_ns)}:{int(st.st_size)}")

    return sources, signatures


def _derive_model_id(
    cfg: OpenAIServerConfig,
    manifest: Mapping[str, Any] | None,
) -> str:
    if cfg.model_id and str(cfg.model_id).strip():
        return str(cfg.model_id).strip()
    if isinstance(manifest, Mapping):
        for key in ("source_model_id", "repo_id", "model_id"):
            val = manifest.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    name = cfg.bundle_dir.name.strip()
    return name if name else "litenpu-llm"


def _sse_data(payload: Mapping[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


# --------------------------------------------------------------------------- #
# Core OpenAI Serving Engine                                                  #
# --------------------------------------------------------------------------- #


class OpenAIServerService:
    """Thread-safe service coordinating a LiteNPU backend, adapter, and KV pool."""

    def __init__(
        self,
        cfg: OpenAIServerConfig,
        *,
        backend: BaseMultiTurnBackend | None = None,
        model_adapter: BaseModelAdapter | None = None,
    ) -> None:
        self.cfg = cfg
        self._exec_lock = threading.Lock()
        self.created_ts: int = int(time.time())
        max_ram_bytes = (
            int(round(float(cfg.max_kv_ram_mib) * 1024 * 1024))
            if cfg.max_kv_ram_mib and float(cfg.max_kv_ram_mib) > 0.0
            else None
        )
        self.kv_pool = HostLruKvCachePool(
            max_slots=int(cfg.max_kv_slots),
            max_ram_bytes=max_ram_bytes,
        )
        self._backend: BaseMultiTurnBackend | None = None
        self._model_adapter: BaseModelAdapter | None = None
        self._owns_backend: bool = backend is None
        self._started: bool = False
        self.model_id: str = _derive_model_id(cfg, None)

        if backend is not None:
            self._backend = backend
            self._model_adapter = self._resolve_adapter(
                backend=backend,
                explicit_adapter=model_adapter,
            )
            self._apply_template_spec(backend, self._model_adapter)
            manifest = getattr(backend, "manifest", None)
            self.model_id = _derive_model_id(cfg, manifest)
            self._started = True

    @property
    def is_started(self) -> bool:
        return self._started and self._backend is not None

    @property
    def backend(self) -> BaseMultiTurnBackend:
        if self._backend is None:
            raise RuntimeError("OpenAIServerService has not been started.")
        return self._backend

    @property
    def model_adapter(self) -> BaseModelAdapter:
        if self._model_adapter is None:
            raise RuntimeError("OpenAIServerService has not been started.")
        return self._model_adapter

    @property
    def supports_kv_pool(self) -> bool:
        return bool(
            self._backend is not None
            and getattr(self._backend, "supports_kv_slot_export", False)
            and callable(getattr(self._backend, "export_kv_slot", None))
            and callable(getattr(self._backend, "import_kv_slot", None))
        )

    def _resolve_adapter(
        self,
        *,
        backend: BaseMultiTurnBackend,
        explicit_adapter: BaseModelAdapter | None = None,
    ) -> BaseModelAdapter:
        if explicit_adapter is not None:
            return explicit_adapter
        if self.cfg.template:
            bdir = self.cfg.bundle_dir if self.cfg.bundle_dir.is_dir() else None
            return detect_model_adapter(
                bdir,
                model_config=getattr(backend, "model_config", None),
                template_override=self.cfg.template,
            )
        existing = getattr(backend, "model_adapter", None)
        if existing is not None:
            return existing
        bdir = self.cfg.bundle_dir if self.cfg.bundle_dir.is_dir() else None
        return detect_model_adapter(
            bdir,
            model_config=getattr(backend, "model_config", None),
            template_override=self.cfg.template,
        )

    @staticmethod
    def _apply_template_spec(
        backend: BaseMultiTurnBackend,
        adapter: BaseModelAdapter,
    ) -> None:
        fn = getattr(backend, "set_template_spec", None)
        spec = getattr(adapter, "template_spec", None)
        if callable(fn) and spec is not None:
            fn(spec)

    def start(self) -> OpenAIServerService:
        """Open the configured LiteNPU backend and initialize adapter metadata."""
        if self._started and self._backend is not None:
            return self
        uri = validate_device_uri(self.cfg.uri, allow_mock=True)
        spec = get_backend_spec(self.cfg.backend)
        rt_cfg = _ServerRuntimeConfig(
            max_new_tokens=int(self.cfg.default_max_tokens),
            max_context_len=int(self.cfg.max_context_len),
            temperature=0.0,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.0,
            seed=42,
            merge_pending_token=True,
            image_max_pixels=self.cfg.image_max_pixels,
        )
        if spec.name == "ort":
            if self.cfg.execution_provider == "plugin_ep":
                ep_so = resolve_ep_plugin_path(
                    self.cfg.ep_plugin_so,
                    plugin_path=self.cfg.plugin_so,
                    search_dirs=(self.cfg.bundle_dir,),
                )
                plugin_so = self.cfg.plugin_so
            else:
                plugin_so = resolve_custom_op_plugin_path(
                    self.cfg.plugin_so,
                    search_dirs=(self.cfg.bundle_dir,),
                )
                ep_so = self.cfg.ep_plugin_so
            ort_opts = OrtExecutionOptions(
                intra_op_num_threads=self.cfg.ort_threads,
                inter_op_num_threads=self.cfg.inter_op_threads,
                allow_spinning=self.cfg.allow_spinning,
                cpu_affinity=self.cfg.cpu_affinity,
            )
            backend = create_multiturn_backend(
                "ort",
                self.cfg.bundle_dir,
                plugin_so,
                uri,
                rt_cfg,
                ort_exec_options=ort_opts,
                hw_dir=self.cfg.hw_dir,
                execution_provider=self.cfg.execution_provider,
                ep_plugin_so=ep_so,
                engine_mask=self.cfg.engine_mask,
                fallback_policy=self.cfg.fallback_policy,
            )
        elif spec.name == "genai":
            plugin_so = resolve_custom_op_plugin_path(
                self.cfg.plugin_so,
                search_dirs=(self.cfg.bundle_dir,),
            )
            backend = create_multiturn_backend(
                "genai",
                self.cfg.bundle_dir,
                plugin_so,
                uri,
                rt_cfg,
                hw_dir=self.cfg.hw_dir,
            )
        else:
            plugin_so = (
                resolve_custom_op_plugin_path(
                    self.cfg.plugin_so,
                    search_dirs=(self.cfg.bundle_dir,),
                )
                if self.cfg.plugin_so is not None
                else None
            )
            backend = create_multiturn_backend(
                spec.name,
                self.cfg.bundle_dir,
                plugin_so,
                uri,
                rt_cfg,
                hw_dir=self.cfg.hw_dir,
            )

        backend.__enter__()
        try:
            self._backend = backend
            self._model_adapter = self._resolve_adapter(backend=backend)
            self._apply_template_spec(backend, self._model_adapter)
            self.model_id = _derive_model_id(
                self.cfg, getattr(backend, "manifest", None)
            )
            self._owns_backend = True
            self._started = True
        except Exception:
            backend.close()
            self._backend = None
            self._model_adapter = None
            raise
        return self

    def close(self) -> None:
        """Release the backend (if owned) and clear host-RAM KV cache slots."""
        self.kv_pool.clear()
        if self._owns_backend and self._backend is not None:
            try:
                self._backend.close()
            finally:
                self._backend = None
                self._model_adapter = None
                self._started = False

    def __enter__(self) -> OpenAIServerService:
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.close()

    # ------------------------------------------------------------------ #
    # Metadata & Health Views                                            #
    # ------------------------------------------------------------------ #

    def kv_cache_stats(self) -> dict[str, Any]:
        if self.supports_kv_pool:
            return self.kv_pool.stats()
        return {
            "enabled": False,
            "supported": False,
            "max_slots": 0,
            "max_ram_mib": None,
            "active_slots": 0,
            "total_nbytes": 0,
            "total_ram_mib": 0.0,
            "hits": 0,
            "misses": 0,
            "forks": 0,
            "evictions": 0,
            "reused_tokens": 0,
            "prefilled_tokens": 0,
            "slots": [],
        }

    def model_card(self) -> dict[str, Any]:
        img_support = self.backend.image_support() if self.is_started else {"supported": False}
        supports_thinking = (
            bool(self.model_adapter.supports_thinking) if self.is_started else False
        )
        return {
            "id": self.model_id,
            "object": "model",
            "created": self.created_ts,
            "owned_by": "litenpu",
            "root": self.model_id,
            "capabilities": {
                "vision": bool(img_support.get("supported", False)),
                "thinking": supports_thinking,
                "kv_cache_pool": bool(self.supports_kv_pool and self.kv_pool.enabled),
            },
        }

    def health_payload(self) -> dict[str, Any]:
        img_support = self.backend.image_support() if self.is_started else {"supported": False}
        payload: dict[str, Any] = {
            "status": "ok" if self.is_started else "starting",
            "model_id": self.model_id,
            "backend": getattr(self._backend, "engine", self.cfg.backend),
            "uri": self.cfg.uri,
            "device_name": getattr(self._backend, "device_name", None),
            "vram_allocated_mib": getattr(self._backend, "vram_allocated_mib", None),
            "supports_vision": bool(img_support.get("supported", False)),
            "supports_thinking": (
                bool(self.model_adapter.supports_thinking) if self.is_started else False
            ),
            "kv_cache": self.kv_cache_stats(),
        }
        if self.is_started:
            try:
                tele = self.backend.query_hw_telemetry()
            except Exception:
                tele = None
            if tele is not None:
                payload["hw_telemetry"] = tele
        return payload

    def validate_model_id(self, requested_model: str) -> None:
        if str(requested_model) != self.model_id:
            raise OpenAIAPIError(
                f"The model '{requested_model}' does not exist (available: '{self.model_id}').",
                status_code=404,
                error_type="invalid_request_error",
                param="model",
                code="model_not_found",
            )

    # ------------------------------------------------------------------ #
    # Request Preparation (Runs Before StreamingResponse Starts)         #
    # ------------------------------------------------------------------ #

    def prepare_chat_request(
        self,
        req: ChatCompletionRequest,
        *,
        header_session: str | None = None,
    ) -> _PreparedExecution:
        self.validate_model_id(req.model)
        if not req.messages:
            raise OpenAIAPIError(
                "messages must contain at least one message.",
                status_code=400,
                param="messages",
            )
        max_tokens_in = (
            req.max_completion_tokens
            if req.max_completion_tokens is not None
            else req.max_tokens
        )
        sampling = _resolve_sampling(
            max_tokens=max_tokens_in,
            default_max_tokens=self.cfg.default_max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            repetition_penalty=req.repetition_penalty,
            seed=req.seed,
            n=req.n,
        )

        # Resolve thinking & effort settings against adapter contract.
        requested_thinking: bool | None = self.cfg.default_thinking
        if isinstance(req.chat_template_kwargs, Mapping) and (
            "enable_thinking" in req.chat_template_kwargs
        ):
            raw_th = req.chat_template_kwargs.get("enable_thinking")
            requested_thinking = None if raw_th is None else bool(raw_th)
        enable_thinking = self.model_adapter.resolve_thinking(requested_thinking)

        raw_effort = (
            req.reasoning_effort
            if req.reasoning_effort is not None
            else (req.effort if req.effort is not None else "off")
        )
        try:
            self.model_adapter.format_effort_system_note(raw_effort)
        except ValueError as exc:
            raise OpenAIAPIError(
                str(exc),
                status_code=400,
                param="reasoning_effort",
            ) from exc

        msg_dicts = [m.model_dump() for m in req.messages]
        image_sources, image_signatures = _extract_images_from_messages(
            msg_dicts,
            allow_local_image_paths=bool(self.cfg.allow_local_image_paths),
        )
        if image_sources:
            img_support = self.backend.image_support()
            if not img_support.get("supported", False):
                reason = img_support.get("reason") or "vision input unavailable"
                raise OpenAIAPIError(
                    f"Image inputs are not supported by this model/backend: {reason}.",
                    status_code=400,
                    param="messages",
                )

        try:
            prompt_text = self.model_adapter.render_messages(
                msg_dicts,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
                effort=raw_effort,
            )
        except ValueError as exc:
            raise OpenAIAPIError(
                str(exc),
                status_code=400,
                param="messages",
            ) from exc

        base_prompt_ids = [int(t) for t in self.backend.encode(prompt_text)]
        if not base_prompt_ids:
            raise OpenAIAPIError(
                "Rendered chat prompt encoded to 0 tokens.",
                status_code=400,
                param="messages",
            )
        stop_strings = _merge_stop_strings(
            getattr(self.model_adapter, "stop_strings", ()),
            _normalize_stop_param(req.stop),
        )
        include_usage = bool(
            req.stream_options is not None and req.stream_options.include_usage
        )
        return _PreparedExecution(
            request_id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
            created=int(time.time()),
            model_id=self.model_id,
            user_key=_resolve_user_key(req.user, header_session, req.session_id),
            prompt_text=prompt_text,
            base_prompt_ids=base_prompt_ids,
            stop_strings=stop_strings,
            sampling=sampling,
            prefix_open=prefix_opens_thinking(prompt_text),
            is_chat=True,
            include_usage=include_usage,
            echo=False,
            image_sources=tuple(image_sources),
            image_signatures=tuple(image_signatures),
        )

    def prepare_completion_request(
        self,
        req: CompletionRequest,
        *,
        header_session: str | None = None,
    ) -> _PreparedExecution:
        self.validate_model_id(req.model)
        if isinstance(req.prompt, list):
            if len(req.prompt) != 1:
                raise OpenAIAPIError(
                    "Only a single prompt string (or 1-element list) is supported.",
                    status_code=400,
                    param="prompt",
                )
            prompt_text = str(req.prompt[0])
        else:
            prompt_text = str(req.prompt)

        sampling = _resolve_sampling(
            max_tokens=req.max_tokens,
            default_max_tokens=self.cfg.default_max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            repetition_penalty=req.repetition_penalty,
            seed=req.seed,
            n=req.n,
        )
        base_prompt_ids = [int(t) for t in self.backend.encode(prompt_text)]
        if not base_prompt_ids:
            raise OpenAIAPIError(
                "Prompt encoded to 0 tokens.",
                status_code=400,
                param="prompt",
            )
        stop_strings = _normalize_stop_param(req.stop)
        include_usage = bool(
            req.stream_options is not None and req.stream_options.include_usage
        )
        return _PreparedExecution(
            request_id=f"cmpl-{uuid.uuid4().hex[:24]}",
            created=int(time.time()),
            model_id=self.model_id,
            user_key=_resolve_user_key(req.user, header_session, req.session_id),
            prompt_text=prompt_text,
            base_prompt_ids=base_prompt_ids,
            stop_strings=stop_strings,
            sampling=sampling,
            prefix_open=False,
            is_chat=False,
            include_usage=include_usage,
            echo=bool(req.echo),
            image_sources=(),
            image_signatures=(),
        )

    # ------------------------------------------------------------------ #
    # Serialized Backend Execution + KV Prefix Reuse                     #
    # ------------------------------------------------------------------ #

    def _backend_has_fixed_states(self) -> bool:
        runner = getattr(self.backend, "runner", None)
        if runner is not None and hasattr(runner, "has_fixed_states"):
            return bool(runner.has_fixed_states)
        return bool(getattr(self.backend, "has_fixed_states", False))

    def _expand_multimodal_prompt(
        self,
        base_prompt_ids: Sequence[int],
        prepared_records: Sequence[Any],
    ) -> tuple[list[int], list[tuple[int, int]], int] | None:
        """Expand image placeholders into exact KV token positions for ORT multimodal reuse."""
        if not prepared_records:
            return None
        expand_fn = getattr(self.backend, "_expand_with_records", None)
        runner = getattr(self.backend, "runner", None)
        if not callable(expand_fn) or runner is None:
            return None
        try:
            expanded, _grids, _feats, _cfg, _recs = expand_fn(
                list(base_prompt_ids), list(prepared_records)
            )
            spec = runner.vision_token_spec()
            expanded_ids = [int(x) for x in expanded.input_ids.tolist()]
            spans = [(int(s[0]), int(s[1])) for s in expanded.image_token_spans]
            return expanded_ids, spans, int(spec.image_token_id)
        except Exception:
            return None

    @staticmethod
    def _collapse_suffix_image_spans(
        expanded_ids: Sequence[int],
        spans: Sequence[tuple[int, int]],
        start_pos: int,
        image_token_id: int,
    ) -> list[int]:
        """Collapse any remaining image spans at/after `start_pos` back to single placeholders."""
        out: list[int] = []
        cursor = int(start_pos)
        for sp_start, sp_end in spans:
            if sp_end <= cursor:
                continue
            if sp_start < cursor:
                # Defensive guard: should never happen because pool avoids splitting runs.
                raise ValueError("Cannot split inside an image token span.")
            out.extend(int(t) for t in expanded_ids[cursor:sp_start])
            out.append(int(image_token_id))
            cursor = sp_end
        out.extend(int(t) for t in expanded_ids[cursor:])
        return out

    def _apply_request_sampling(
        self, sampling: _ResolvedSampling
    ) -> dict[str, Any]:
        """Apply per-request sampling fields to `backend.cfg`, returning saved defaults."""
        cfg_obj = getattr(self.backend, "cfg", None)
        saved: dict[str, Any] = {}
        if cfg_obj is None:
            return saved
        updates = {
            "max_new_tokens": sampling.max_tokens,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "top_k": sampling.top_k,
            "repetition_penalty": sampling.repetition_penalty,
        }
        if sampling.seed is not None:
            updates["seed"] = sampling.seed
        changed = False
        for key, new_val in updates.items():
            if hasattr(cfg_obj, key):
                old_val = getattr(cfg_obj, key)
                saved[key] = old_val
                if old_val != new_val:
                    setattr(cfg_obj, key, new_val)
                    changed = True
        if sampling.seed is not None and hasattr(self.backend, "rng"):
            try:
                import numpy as np

                saved["_rng"] = self.backend.rng
                self.backend.rng = np.random.default_rng(int(sampling.seed))
            except Exception:
                pass
        if changed:
            self.backend.on_sampling_updated()
        saved["_changed"] = changed
        return saved

    def _restore_request_sampling(self, saved: dict[str, Any]) -> None:
        cfg_obj = getattr(self.backend, "cfg", None)
        if cfg_obj is None or not saved:
            return
        changed = bool(saved.pop("_changed", False))
        prev_rng = saved.pop("_rng", None)
        for key, old_val in saved.items():
            if hasattr(cfg_obj, key):
                setattr(cfg_obj, key, old_val)
        if prev_rng is not None and hasattr(self.backend, "rng"):
            self.backend.rng = prev_rng
        if changed:
            self.backend.on_sampling_updated()

    def _execute_prepared(
        self,
        prep: _PreparedExecution,
        *,
        on_delta: Callable[[str, str], None] | None = None,
    ) -> dict[str, Any]:
        """Run one prepared request under `self._exec_lock` with KV prefix reuse."""
        with self._exec_lock:
            prepared_records: list[Any] = []
            if prep.image_sources:
                try:
                    prepared_records = self.backend.prepare_images(
                        prep.image_sources,
                        max_pixels=self.cfg.image_max_pixels,
                    )
                except (ValueError, FileNotFoundError, RuntimeError) as exc:
                    raise OpenAIAPIError(
                        str(exc),
                        status_code=400,
                        param="messages",
                    ) from exc

            use_pool = self.supports_kv_pool and self.kv_pool.enabled
            has_fixed = self._backend_has_fixed_states()
            match: KvPrefixMatch | None = None
            cached_tokens = 0
            delta_ids: list[int]
            delta_images: list[Any] | None = None
            prompt_tokens = len(prep.base_prompt_ids)

            if prepared_records:
                mm_expanded = self._expand_multimodal_prompt(
                    prep.base_prompt_ids, prepared_records
                )
                if mm_expanded is not None:
                    expanded_ids, spans, img_tok_id = mm_expanded
                    prompt_tokens = len(expanded_ids)
                    if use_pool:
                        match = self.kv_pool.match_prefix(
                            expanded_ids,
                            user_key=prep.user_key,
                            image_signatures=prep.image_signatures,
                            has_fixed_states=has_fixed,
                        )
                    if match is not None and match.usable_lcp > 0:
                        cached_tokens = int(match.usable_lcp)
                        reused_imgs = sum(1 for _s, e in spans if e <= cached_tokens)
                        remaining_records = prepared_records[reused_imgs:]
                        if remaining_records:
                            delta_ids = self._collapse_suffix_image_spans(
                                expanded_ids, spans, cached_tokens, img_tok_id
                            )
                            delta_images = remaining_records
                        else:
                            delta_ids = list(expanded_ids[cached_tokens:])
                            delta_images = None
                    else:
                        match = None
                        delta_ids = list(prep.base_prompt_ids)
                        delta_images = prepared_records
                else:
                    delta_ids = list(prep.base_prompt_ids)
                    delta_images = prepared_records
            else:
                if use_pool:
                    match = self.kv_pool.match_prefix(
                        prep.base_prompt_ids,
                        user_key=prep.user_key,
                        image_signatures=(),
                        has_fixed_states=has_fixed,
                    )
                if match is not None and match.usable_lcp > 0:
                    cached_tokens = int(match.usable_lcp)
                    delta_ids = list(prep.base_prompt_ids[cached_tokens:])
                else:
                    match = None
                    delta_ids = list(prep.base_prompt_ids)

            saved_sampling = self._apply_request_sampling(prep.sampling)
            try:
                if match is not None and cached_tokens > 0:
                    self.backend.import_kv_slot(  # type: ignore[attr-defined]
                        match.state,
                        truncate_len=cached_tokens,
                        copy_arrays=True,
                    )
                else:
                    self.backend.reset()

                answer_chunks: list[str] = []
                reasoning_chunks: list[str] = []
                saw_raw_delta = False

                if prep.is_chat:

                    def _on_filtered(chunk: str, kind: str) -> None:
                        if not chunk:
                            return
                        if kind == "reasoning":
                            reasoning_chunks.append(chunk)
                        else:
                            answer_chunks.append(chunk)
                        if on_delta is not None:
                            on_delta(chunk, kind)

                    think_filter = ThinkingStreamFilter(
                        stream=None,
                        prefix_open=prep.prefix_open,
                        show_thinking=True,
                        dim_thinking=False,
                        on_delta=_on_filtered,
                    )

                    def _on_raw_delta(chunk: str) -> None:
                        nonlocal saw_raw_delta
                        if not chunk:
                            return
                        saw_raw_delta = True
                        think_filter.write(chunk)

                    result = self.backend.prefill_and_decode(
                        delta_ids,
                        stop_strings=prep.stop_strings,
                        stream=False,
                        images=delta_images,
                        on_delta=_on_raw_delta,
                    )
                    if not saw_raw_delta and result.get("response"):
                        think_filter.write(str(result["response"]))
                    think_filter.close()
                else:
                    raw_chunks: list[str] = []
                    if prep.echo and prep.prompt_text:
                        raw_chunks.append(prep.prompt_text)
                        if on_delta is not None:
                            on_delta(prep.prompt_text, "answer")

                    def _on_raw_completion(chunk: str) -> None:
                        nonlocal saw_raw_delta
                        if not chunk:
                            return
                        saw_raw_delta = True
                        raw_chunks.append(chunk)
                        if on_delta is not None:
                            on_delta(chunk, "answer")

                    result = self.backend.prefill_and_decode(
                        delta_ids,
                        stop_strings=prep.stop_strings,
                        stream=False,
                        images=None,
                        on_delta=_on_raw_completion,
                    )
                    if not saw_raw_delta and result.get("response"):
                        resp_txt = str(result["response"])
                        raw_chunks.append(resp_txt)
                        if on_delta is not None:
                            on_delta(resp_txt, "answer")
                    answer_chunks = raw_chunks

                prefilled_new = int(result.get("prefill_new_tokens", len(delta_ids)))
                if not prepared_records:
                    prompt_tokens = len(prep.base_prompt_ids)
                elif cached_tokens + prefilled_new > prompt_tokens:
                    prompt_tokens = cached_tokens + prefilled_new

                if use_pool:
                    exported_slot = self.backend.export_kv_slot(  # type: ignore[attr-defined]
                        copy_arrays=True,
                        image_signatures=prep.image_signatures,
                    )
                    self.kv_pool.commit(
                        exported_slot,
                        user_key=prep.user_key,
                        matched=match,
                        prefilled_tokens=prefilled_new,
                    )
                elif self.supports_kv_pool:
                    self.kv_pool.record_prefill_only(prefilled_new)

                generated_ids = list(result.get("generated_ids", []))
                stopped_by_eos = bool(result.get("stopped_by_eos", False))
                finish_reason = (
                    "length"
                    if (len(generated_ids) >= prep.sampling.max_tokens and not stopped_by_eos)
                    else "stop"
                )
                completion_tokens = len(generated_ids)
                usage = {
                    "prompt_tokens": int(prompt_tokens),
                    "completion_tokens": int(completion_tokens),
                    "total_tokens": int(prompt_tokens + completion_tokens),
                    "prompt_tokens_details": {
                        "cached_tokens": int(cached_tokens),
                    },
                }
                return {
                    "content": "".join(answer_chunks),
                    "reasoning_content": "".join(reasoning_chunks),
                    "finish_reason": finish_reason,
                    "usage": usage,
                }
            finally:
                self._restore_request_sampling(saved_sampling)

    # ------------------------------------------------------------------ #
    # Sync & Streaming Endpoint Execution                                #
    # ------------------------------------------------------------------ #

    def run_chat_sync(self, prep: _PreparedExecution) -> dict[str, Any]:
        out = self._execute_prepared(prep)
        message: dict[str, Any] = {
            "role": "assistant",
            "content": out["content"],
        }
        if out["reasoning_content"]:
            message["reasoning_content"] = out["reasoning_content"]
        return {
            "id": prep.request_id,
            "object": "chat.completion",
            "created": prep.created,
            "model": prep.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "logprobs": None,
                    "finish_reason": out["finish_reason"],
                }
            ],
            "usage": out["usage"],
        }

    def run_completion_sync(self, prep: _PreparedExecution) -> dict[str, Any]:
        out = self._execute_prepared(prep)
        return {
            "id": prep.request_id,
            "object": "text_completion",
            "created": prep.created,
            "model": prep.model_id,
            "choices": [
                {
                    "index": 0,
                    "text": out["content"],
                    "logprobs": None,
                    "finish_reason": out["finish_reason"],
                }
            ],
            "usage": out["usage"],
        }

    async def stream_prepared(self, prep: _PreparedExecution) -> AsyncIterator[str]:
        """Yield OpenAI SSE chunks as each token decodes in a background thread."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        def _push(event: tuple[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, event)

        def _worker() -> None:
            try:
                if prep.is_chat:
                    _push(("role", None))

                def _on_delta(text: str, kind: str) -> None:
                    if text:
                        _push(("delta", (kind, text)))

                out = self._execute_prepared(prep, on_delta=_on_delta)
                _push(("finish", (out["finish_reason"], out["usage"])))
            except Exception as exc:
                _push(("error", exc))
            finally:
                _push(("done", None))

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()

        while True:
            ev_type, payload = await queue.get()
            if ev_type == "role":
                yield _sse_data(
                    {
                        "id": prep.request_id,
                        "object": "chat.completion.chunk",
                        "created": prep.created,
                        "model": prep.model_id,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": ""},
                                "logprobs": None,
                                "finish_reason": None,
                            }
                        ],
                    }
                )
            elif ev_type == "delta":
                kind, text = payload
                if prep.is_chat:
                    delta_obj = (
                        {"reasoning_content": text}
                        if kind == "reasoning"
                        else {"content": text}
                    )
                    yield _sse_data(
                        {
                            "id": prep.request_id,
                            "object": "chat.completion.chunk",
                            "created": prep.created,
                            "model": prep.model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": delta_obj,
                                    "logprobs": None,
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                else:
                    yield _sse_data(
                        {
                            "id": prep.request_id,
                            "object": "text_completion",
                            "created": prep.created,
                            "model": prep.model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "text": text,
                                    "logprobs": None,
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
            elif ev_type == "finish":
                finish_reason, usage = payload
                if prep.is_chat:
                    yield _sse_data(
                        {
                            "id": prep.request_id,
                            "object": "chat.completion.chunk",
                            "created": prep.created,
                            "model": prep.model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {},
                                    "logprobs": None,
                                    "finish_reason": finish_reason,
                                }
                            ],
                        }
                    )
                    if prep.include_usage:
                        yield _sse_data(
                            {
                                "id": prep.request_id,
                                "object": "chat.completion.chunk",
                                "created": prep.created,
                                "model": prep.model_id,
                                "choices": [],
                                "usage": usage,
                            }
                        )
                else:
                    yield _sse_data(
                        {
                            "id": prep.request_id,
                            "object": "text_completion",
                            "created": prep.created,
                            "model": prep.model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "text": "",
                                    "logprobs": None,
                                    "finish_reason": finish_reason,
                                }
                            ],
                        }
                    )
                    if prep.include_usage:
                        yield _sse_data(
                            {
                                "id": prep.request_id,
                                "object": "text_completion",
                                "created": prep.created,
                                "model": prep.model_id,
                                "choices": [],
                                "usage": usage,
                            }
                        )
            elif ev_type == "error":
                exc = payload
                if isinstance(exc, OpenAIAPIError):
                    err_payload = exc.to_payload()
                else:
                    err_payload = {
                        "error": {
                            "message": str(exc),
                            "type": "server_error",
                            "param": None,
                            "code": None,
                        }
                    }
                yield _sse_data(err_payload)
            elif ev_type == "done":
                yield "data: [DONE]\n\n"
                break


# --------------------------------------------------------------------------- #
# FastAPI Application Factory                                                 #
# --------------------------------------------------------------------------- #


def create_openai_app(service: OpenAIServerService) -> FastAPI:
    """Build the FastAPI application bound to `service`."""

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        started_here = False
        if not service.is_started:
            service.start()
            started_here = True
        try:
            yield
        finally:
            if started_here:
                service.close()

    app = FastAPI(
        title="LiteNPU OpenAI-Compatible LLM Server",
        version="1.0.0",
        lifespan=_lifespan,
    )
    app.state.service = service

    @app.exception_handler(OpenAIAPIError)
    async def _handle_openai_error(
        _request: Request, exc: OpenAIAPIError
    ) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_payload())

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "validation_error",
                }
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_error(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "message": str(exc.detail),
                    "type": "invalid_request_error"
                    if exc.status_code < 500
                    else "server_error",
                    "param": None,
                    "code": None,
                }
            },
        )

    def _require_auth(
        authorization: str | None = Header(default=None),
    ) -> None:
        expected = service.cfg.api_key
        if not expected:
            return
        if not authorization:
            raise OpenAIAPIError(
                "Missing Authorization header (expected 'Bearer <api_key>').",
                status_code=401,
                error_type="authentication_error",
                code="invalid_api_key",
            )
        parts = authorization.strip().split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            raise OpenAIAPIError(
                "Invalid Authorization header format (expected 'Bearer <api_key>').",
                status_code=401,
                error_type="authentication_error",
                code="invalid_api_key",
            )
        if not hmac.compare_digest(parts[1].strip(), expected):
            raise OpenAIAPIError(
                "Incorrect API key provided.",
                status_code=401,
                error_type="authentication_error",
                code="invalid_api_key",
            )

    @app.get("/health")
    async def get_health() -> dict[str, Any]:
        return service.health_payload()

    @app.get("/v1/models", dependencies=[Depends(_require_auth)])
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [service.model_card()],
        }

    @app.get("/v1/models/{model_id:path}", dependencies=[Depends(_require_auth)])
    async def get_model(model_id: str) -> dict[str, Any]:
        service.validate_model_id(model_id)
        return service.model_card()

    @app.post("/v1/chat/completions", dependencies=[Depends(_require_auth)])
    async def post_chat_completions(
        req: ChatCompletionRequest,
        x_litenpu_session: str | None = Header(default=None, alias="X-LiteNPU-Session"),
    ) -> Any:
        prep = service.prepare_chat_request(req, header_session=x_litenpu_session)
        if req.stream:
            return StreamingResponse(
                service.stream_prepared(prep),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )
        return await asyncio.to_thread(service.run_chat_sync, prep)

    @app.post("/v1/completions", dependencies=[Depends(_require_auth)])
    async def post_completions(
        req: CompletionRequest,
        x_litenpu_session: str | None = Header(default=None, alias="X-LiteNPU-Session"),
    ) -> Any:
        prep = service.prepare_completion_request(req, header_session=x_litenpu_session)
        if req.stream:
            return StreamingResponse(
                service.stream_prepared(prep),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )
        return await asyncio.to_thread(service.run_completion_sync, prep)

    return app


# --------------------------------------------------------------------------- #
# CLI Argument Parser & Frontend Entrypoint                                   #
# --------------------------------------------------------------------------- #


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return int(default)
    try:
        return int(raw, 0)
    except ValueError:
        return int(default)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)


def _parse_optional_int_auto(val: str | None) -> int | None:
    if val is None:
        return None
    text = str(val).strip()
    if not text:
        return None
    return int(text, 0)


_SERVE_LLM_EPILOG = r"""Examples:
  1. Launch OpenAI-compatible HTTP/SSE server for Qwen3.5-0.8B (multi-slot host-RAM LRU KV cache):
     python3 software/llm/serve_llm.py \
       --backend ort \
       --bundle-dir build/llm_models/qwen35_0.8b_bundle \
       --plugin build/live_hw_driver/liblitenpu_ort.so \
       --uri npu:// \
       --host 0.0.0.0 --port 8000 \
       --model-id Qwen3.5-0.8B \
       --max-kv-slots 8

  2. Send a streaming chat request via curl:
     curl -N http://127.0.0.1:8000/v1/chat/completions \
       -H "Content-Type: application/json" \
       -d '{"model":"Qwen3.5-0.8B","user":"alice","stream":true,"temperature":0,"max_tokens":128,"messages":[{"role":"user","content":"Explain what an FPGA is in two sentences."}]}'
"""


def build_arg_parser(
    parser: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    """Build (or populate) the CLI parser for `serve_llm.py`."""
    p = parser or argparse.ArgumentParser(
        prog="serve_llm",
        description="Serve a LiteNPU LLM bundle via an OpenAI-compatible HTTP/SSE API.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.epilog = _SERVE_LLM_EPILOG
    p.add_argument(
        "--bundle-dir",
        type=Path,
        required=True,
        help="Path to the compiled LiteNPU LLM bundle directory.",
    )
    p.add_argument(
        "--backend",
        choices=("ort", "genai"),
        default="ort",
        help="Execution backend (default: ort).",
    )
    p.add_argument(
        "--plugin",
        type=Path,
        default=None,
        help="Path to liblitenpu_ort.so (auto-resolved from bundle/build dirs if omitted).",
    )
    p.add_argument(
        "--ep-plugin",
        type=Path,
        default=None,
        help="Path to liblitenpu_ort_ep.so when using --ep plugin_ep.",
    )
    p.add_argument(
        "--ep",
        choices=("custom_op", "plugin_ep"),
        default="custom_op",
        help="ORT execution provider mode (default: custom_op).",
    )
    p.add_argument(
        "--engine-mask",
        type=str,
        default=None,
        help="Optional engine bitmask (e.g. 0x1 or 3) for Plugin EP mode.",
    )
    p.add_argument(
        "--fallback-policy",
        type=str,
        default=None,
        help="Optional fallback policy string for Plugin EP mode.",
    )
    p.add_argument(
        "--uri",
        type=str,
        default="npu://",
        help="LiteNPU device URI (default: npu://).",
    )
    p.add_argument(
        "--hw-dir",
        type=Path,
        default=None,
        help="Optional hardware artifact directory (csr.csv / hw_manifest.json).",
    )
    p.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Bind host address (default: 0.0.0.0).",
    )
    p.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind TCP port (default: 8000).",
    )
    p.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Public OpenAI model identifier (defaults to manifest source_model_id/bundle name).",
    )
    p.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("LITENPU_OPENAI_API_KEY") or None,
        help="Optional Bearer API key protecting /v1/* endpoints (default: $LITENPU_OPENAI_API_KEY).",
    )
    p.add_argument(
        "--max-kv-slots",
        type=int,
        default=_env_int("LITENPU_OPENAI_MAX_KV_SLOTS", 8),
        help="Max host-RAM LRU KV/state slots for prefix reuse (0 disables; default: 8).",
    )
    p.add_argument(
        "--max-kv-ram-mib",
        type=float,
        default=_env_float("LITENPU_OPENAI_MAX_KV_RAM_MIB", 0.0),
        help="Max total host-RAM MiB for KV cache slots (0 = unlimited; default: 0).",
    )
    p.add_argument(
        "--max-context-len",
        type=int,
        default=2048,
        help="Maximum context token length (default: 2048).",
    )
    p.add_argument(
        "--default-max-tokens",
        type=int,
        default=256,
        help="Default max completion tokens when omitted in request (default: 256).",
    )
    p.add_argument(
        "--template",
        type=str,
        default=None,
        help="Optional chat template / model adapter override (e.g. qwen3.5, llama3, auto).",
    )
    p.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Default enable/disable thinking mode when not set per request.",
    )
    p.add_argument(
        "--image-max-pixels",
        type=int,
        default=None,
        help="Optional maximum resized pixel budget for multimodal image inputs.",
    )
    p.add_argument(
        "--allow-local-image-paths",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow local filesystem paths and file:// URIs in image_url (default: disabled).",
    )
    p.add_argument(
        "--ort-threads",
        "--intra-op-threads",
        dest="ort_threads",
        type=int,
        default=None,
        help="ORT intra-op thread count override.",
    )
    p.add_argument(
        "--inter-op-threads",
        type=int,
        default=None,
        help="ORT inter-op thread count override.",
    )
    p.add_argument(
        "--allow-spinning",
        type=str,
        default=None,
        help="ORT thread-pool spinning toggle (on|off|true|false|1|0).",
    )
    p.add_argument(
        "--cpu-affinity",
        type=str,
        default=None,
        help="Linux-style CPU affinity list/range (e.g. '0-3,6').",
    )
    p.add_argument(
        "--log-level",
        type=str,
        default="info",
        help="Uvicorn log level (default: info).",
    )
    return p


class OpenAIServerFrontend(BaseLlmFrontend):
    """Registered `'openai'` frontend launching the FastAPI + Uvicorn server."""

    name: str = "openai"

    @classmethod
    def build_arg_parser(
        cls, parser: argparse.ArgumentParser | None = None
    ) -> argparse.ArgumentParser:
        return build_arg_parser(parser)

    @staticmethod
    def config_from_args(args: argparse.Namespace) -> OpenAIServerConfig:
        allow_spin = (
            parse_ort_spin_flag(args.allow_spinning)
            if getattr(args, "allow_spinning", None) is not None
            else None
        )
        return OpenAIServerConfig(
            bundle_dir=Path(args.bundle_dir),
            backend=str(getattr(args, "backend", "ort")),
            plugin_so=getattr(args, "plugin", None),
            ep_plugin_so=getattr(args, "ep_plugin", None),
            execution_provider=str(getattr(args, "ep", "custom_op")),
            engine_mask=_parse_optional_int_auto(getattr(args, "engine_mask", None)),
            fallback_policy=getattr(args, "fallback_policy", None),
            uri=str(getattr(args, "uri", "npu://")),
            hw_dir=getattr(args, "hw_dir", None),
            host=str(getattr(args, "host", "0.0.0.0")),
            port=int(getattr(args, "port", 8000)),
            model_id=getattr(args, "model_id", None),
            api_key=getattr(args, "api_key", None),
            max_kv_slots=int(getattr(args, "max_kv_slots", 8)),
            max_kv_ram_mib=float(getattr(args, "max_kv_ram_mib", 0.0)),
            max_context_len=int(getattr(args, "max_context_len", 2048)),
            default_max_tokens=int(getattr(args, "default_max_tokens", 256)),
            template=getattr(args, "template", None),
            default_thinking=getattr(args, "thinking", None),
            image_max_pixels=getattr(args, "image_max_pixels", None),
            allow_local_image_paths=bool(
                getattr(args, "allow_local_image_paths", False)
            ),
            ort_threads=getattr(args, "ort_threads", None),
            inter_op_threads=getattr(args, "inter_op_threads", None),
            allow_spinning=allow_spin,
            cpu_affinity=getattr(args, "cpu_affinity", None),
            log_level=str(getattr(args, "log_level", "info")),
        )

    def run(self, args: argparse.Namespace) -> int:
        import uvicorn

        cfg = self.config_from_args(args)
        service = OpenAIServerService(cfg)
        app = create_openai_app(service)
        uvicorn.run(
            app,
            host=cfg.host,
            port=cfg.port,
            log_level=cfg.log_level,
        )
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return OpenAIServerFrontend().run(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


__all__ = [
    "ChatCompletionRequest",
    "ChatMessage",
    "CompletionRequest",
    "OpenAIAPIError",
    "OpenAIServerConfig",
    "OpenAIServerFrontend",
    "OpenAIServerService",
    "StreamOptions",
    "build_arg_parser",
    "create_openai_app",
    "main",
]
