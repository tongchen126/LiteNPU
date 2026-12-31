#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Backend base contracts and shared engine-neutral dataclasses for `software/llm/backend/`.

Pure lightweight module:
  * Imports ONLY Python standard library + `litenpu.software.llm.common.streaming`,
    `litenpu.software.llm.common.tokenizer`, and `litenpu.software.llm.model.*`.
  * Contains ZERO `onnxruntime`, `onnxruntime_genai`, `numpy`, `onnx`,
    `frontend`, `targets`, or legacy flat `software/llm/*.py` imports.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from litenpu.software.llm.common.streaming import (
    clean_prefix_token_count,
    compute_utf8_safe_delta,
    stream_holdback_chars,
    trim_stop_strings,
)
from litenpu.software.llm.common.tokenizer import image_unsupported_hint
from litenpu.software.llm.model.base import BaseModelAdapter
from litenpu.software.llm.model.config import LlmModelConfig


# --------------------------------------------------------------------------- #
# Shared Backend Specification & Execution/Image Metadata                     #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class BackendSpec:
    """Lazy metadata descriptor for a registered LLM execution backend."""

    name: str
    module_path: str
    runner_cls_name: str
    multiturn_cls_name: str
    supports_vision: bool = False
    supports_kv_slot_export: bool = False
    description: str = ""
    runner_cls: type[BaseLlmRunner] | None = None
    multiturn_cls: type[BaseMultiTurnBackend] | None = None


def parse_ort_spin_flag(value: Any) -> bool:
    """Parse an explicit ORT thread-pool spinning toggle (`on|off|true|false|1|0`)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        tok = value.strip().lower()
        if tok in ("1", "true", "on", "yes"):
            return True
        if tok in ("0", "false", "off", "no"):
            return False
    raise ValueError(
        f"ort allow_spinning must be one of on, off, true, false, 1, 0 (got {value!r})."
    )


def parse_cpu_affinity_spec(
    spec: str | Sequence[int] | None,
) -> tuple[int, ...] | None:
    """Parse a Linux-style 0-based CPU list/range spec (e.g. '0-3,6') into sorted CPU IDs.

    Returns `None` when omitted/empty (preserving the default process/ORT affinity).
    """
    if spec is None:
        return None
    if isinstance(spec, str):
        text = spec.strip()
        if not text:
            return None
        cpus: set[int] = set()
        for raw_part in text.split(","):
            part = raw_part.strip()
            if not part:
                raise ValueError(f"Empty token in cpu_affinity spec {spec!r}.")
            if "-" in part:
                bounds = part.split("-")
                if len(bounds) != 2 or not bounds[0].strip() or not bounds[1].strip():
                    raise ValueError(
                        f"Invalid CPU range {part!r} in cpu_affinity spec {spec!r}."
                    )
                try:
                    start = int(bounds[0].strip(), 10)
                    end = int(bounds[1].strip(), 10)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid CPU range {part!r} in cpu_affinity spec {spec!r}."
                    ) from exc
                if start < 0 or end < start:
                    raise ValueError(
                        f"CPU range must satisfy 0 <= start <= end; got {part!r}."
                    )
                cpus.update(range(start, end + 1))
            else:
                try:
                    cid = int(part, 10)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid CPU id {part!r} in cpu_affinity spec {spec!r}."
                    ) from exc
                if cid < 0:
                    raise ValueError(f"CPU id must be >= 0; got {cid}.")
                cpus.add(cid)
        if not cpus:
            raise ValueError(f"cpu_affinity spec {spec!r} selected no CPUs.")
        return tuple(sorted(cpus))

    cpus_seq: set[int] = set()
    for item in spec:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"CPU id must be a non-negative int; got {item!r}.")
        if item < 0:
            raise ValueError(f"CPU id must be >= 0; got {item}.")
        cpus_seq.add(int(item))
    if not cpus_seq:
        return None
    return tuple(sorted(cpus_seq))


@dataclass(frozen=True)
class OrtExecutionOptions:
    """Optional ORT host execution tuning knobs (all None = preserve exact legacy defaults)."""

    intra_op_num_threads: int | None = None
    inter_op_num_threads: int | None = None
    allow_spinning: bool | None = None
    cpu_affinity: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.intra_op_num_threads is not None:
            if isinstance(self.intra_op_num_threads, bool) or int(self.intra_op_num_threads) <= 0:
                raise ValueError(
                    "intra_op_num_threads must be a positive int, "
                    f"got {self.intra_op_num_threads!r}."
                )
            object.__setattr__(self, "intra_op_num_threads", int(self.intra_op_num_threads))
        if self.inter_op_num_threads is not None:
            if isinstance(self.inter_op_num_threads, bool) or int(self.inter_op_num_threads) <= 0:
                raise ValueError(
                    "inter_op_num_threads must be a positive int, "
                    f"got {self.inter_op_num_threads!r}."
                )
            object.__setattr__(self, "inter_op_num_threads", int(self.inter_op_num_threads))
        if self.allow_spinning is not None:
            object.__setattr__(self, "allow_spinning", parse_ort_spin_flag(self.allow_spinning))
        if self.cpu_affinity is not None:
            object.__setattr__(self, "cpu_affinity", parse_cpu_affinity_spec(self.cpu_affinity))

    @property
    def is_default(self) -> bool:
        return (
            self.intra_op_num_threads is None
            and self.inter_op_num_threads is None
            and self.allow_spinning is None
            and self.cpu_affinity is None
        )

    @property
    def has_session_overrides(self) -> bool:
        return (
            self.inter_op_num_threads is not None
            or self.allow_spinning is not None
            or self.cpu_affinity is not None
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "intra_op_num_threads": self.intra_op_num_threads,
            "inter_op_num_threads": self.inter_op_num_threads,
            "allow_spinning": self.allow_spinning,
            "cpu_affinity": (
                list(self.cpu_affinity) if self.cpu_affinity is not None else None
            ),
        }


@dataclass(frozen=True)
class ChatImageRecord:
    """Engine-neutral metadata for one prepared image attached to a conversation turn.

    The backend owns image decoding/encoding and attaches an opaque `feature_key`
    so rebuild/rollback/retry can reuse cached visual embeddings without
    re-running the vision encoder. `grid_thw` is `(temporal, patch_h, patch_w)`.
    """

    path: str
    orig_height: int = 0
    orig_width: int = 0
    resized_height: int = 0
    resized_width: int = 0
    grid_h: int = 0
    grid_w: int = 0
    grid_thw: tuple[int, int, int] = (1, 0, 0)
    visual_tokens: int = 0
    max_pixels_used: int = 0
    feature_key: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "orig_height": int(self.orig_height),
            "orig_width": int(self.orig_width),
            "resized_height": int(self.resized_height),
            "resized_width": int(self.resized_width),
            "grid_h": int(self.grid_h),
            "grid_w": int(self.grid_w),
            "grid_thw": [int(x) for x in self.grid_thw],
            "visual_tokens": int(self.visual_tokens),
            "max_pixels_used": int(self.max_pixels_used),
        }


# --------------------------------------------------------------------------- #
# Abstract Runner & Multi-Turn Backend Contracts                              #
# --------------------------------------------------------------------------- #


class BaseLlmRunner(ABC):
    """Abstract single-prompt / context-managed LLM runner."""

    engine: str = "base"
    bundle_dir: Path
    uri: str
    manifest: dict[str, Any]
    model_config: LlmModelConfig
    model_adapter: BaseModelAdapter
    load_s: float = 0.0
    vram_allocated_mib: float | None = None
    device_name: str | None = None
    hw_fingerprint: dict[str, Any] | None = None

    def __enter__(self) -> BaseLlmRunner:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @abstractmethod
    def close(self) -> None:
        """Release runtime sessions, handles, and environment overrides."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.0,
        seed: int = 42,
        stream: bool = True,
        on_delta: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run prefill and autoregressive generation for `prompt`."""

    def query_hw_telemetry(self) -> dict[str, Any] | None:
        """Query live hardware telemetry counters if supported, else return None."""
        return None


class BaseMultiTurnBackend(ABC):
    """Abstract persistent multi-turn KV/state-cache LLM backend."""

    supports_kv_slot_export: bool = False
    engine: str = "base"

    def __enter__(self) -> BaseMultiTurnBackend:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @abstractmethod
    def close(self) -> None:
        """Release resident state caches and underlying runner resources."""

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        """Tokenize `text` into integer token IDs."""

    @abstractmethod
    def decode(self, ids: list[int]) -> str:
        """Detokenize integer token IDs into text."""

    @abstractmethod
    def token_to_id(self, tok_str: str) -> int | None:
        """Resolve a vocabulary token string to its integer ID, or None if absent."""

    @abstractmethod
    def kv_token_count(self) -> int:
        """Return total token count tracked in the active cache (cached + pending)."""

    @abstractmethod
    def prev_turn_closed(self, turn_end_tok_id: int | None) -> bool:
        """Return True if the last cached/pending token equals `turn_end_tok_id`."""

    @abstractmethod
    def kv_stats(self) -> dict[str, Any]:
        """Return KV/state cache token count, RAM usage (MiB), and dtype metadata."""

    @abstractmethod
    def snapshot(self) -> Any:
        """Capture an opaque rollback snapshot of the current conversation state."""

    @abstractmethod
    def can_rollback(self, snap: Any) -> bool:
        """Return True if `snap` represents a non-empty restorable prefix."""

    @abstractmethod
    def rollback(self, snap: Any) -> None:
        """Restore the backend cache/state to a previously captured snapshot."""

    @abstractmethod
    def reset(self) -> None:
        """Clear all cached KV/recurrent states back to position 0."""

    @abstractmethod
    def rebuild_from_ids(
        self,
        full_ids: list[int],
        *,
        images: Sequence[Any] | None = None,
    ) -> None:
        """Reset and prefill the full history token sequence (and optional images)."""

    @abstractmethod
    def prefill_and_decode(
        self,
        delta_ids: list[int],
        *,
        stop_strings: tuple[str, ...],
        stream: bool,
        images: Sequence[Any] | None = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Prefill incremental turn `delta_ids` and autoregressively decode a reply."""

    def image_support(self) -> dict[str, Any]:
        """Return multimodal image-input readiness metadata for this backend."""
        return {
            "supported": False,
            "reason": f"backend '{self.engine}' does not support image input",
        }

    def prepare_images(
        self,
        images: Sequence[Any],
        *,
        max_pixels: int | None = None,
    ) -> list[Any]:
        """Preprocess and encode image inputs into backend-cached records."""
        del max_pixels
        items = list(images)
        if not items:
            return []
        support = self.image_support()
        raise ValueError(image_unsupported_hint(support.get("reason")))

    def on_sampling_updated(self) -> None:
        """Hook invoked after live sampling parameters on `cfg` are updated."""

    def query_hw_telemetry(self) -> dict[str, Any] | None:
        """Query live hardware telemetry counters if supported, else return None."""
        return None

    def set_template_spec(self, spec: Any) -> None:
        """Notify the backend of the active chat template specification."""


__all__ = [
    "BackendSpec",
    "BaseLlmRunner",
    "BaseMultiTurnBackend",
    "ChatImageRecord",
    "OrtExecutionOptions",
    "clean_prefix_token_count",
    "compute_utf8_safe_delta",
    "image_unsupported_hint",
    "parse_cpu_affinity_spec",
    "parse_ort_spin_flag",
    "stream_holdback_chars",
    "trim_stop_strings",
]
