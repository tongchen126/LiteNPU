#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Engine-neutral multi-turn chat session, slash commands, and backend factories.

Architecture contract:
  * Single canonical `ChatImageRecord` and `OrtExecutionOptions` re-exported
    from `litenpu.software.llm.backend.base`.
  * Uses `detect_model_adapter(...)` from `litenpu.software.llm.model.registry`
    so all 9 registered model families (Qwen2.5, Qwen3, Qwen3.5, Gemma,
    Llama3, Mistral, Zephyr, DeepSeek, Plain) share one rendering path.
  * NEVER imports `backend.ort`, `backend.genai`, `onnxruntime`,
    `onnxruntime_genai`, `fastapi`, `uvicorn`, `cv2`, `numpy`, or legacy flat
    `software/llm/*.py` modules at module import time.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import shlex
import sys
from typing import Any, Callable, Sequence

from litenpu.software.llm.backend.base import (
    ChatImageRecord,
    OrtExecutionOptions,
    parse_cpu_affinity_spec,
    parse_ort_spin_flag,
)
from litenpu.software.llm.backend.registry import (
    create_multiturn_backend,
    get_backend_spec,
    get_multiturn_backend_class,
)
from litenpu.software.llm.common.streaming import (
    ThinkingStreamFilter,
    clean_prefix_token_count,
    prefix_opens_thinking,
    split_thinking_content,
    stream_holdback_chars,
    trim_stop_strings,
)
from litenpu.software.llm.common.telemetry import (
    collect_hw_fingerprint,
    resolve_liblitenpu_path,
    sanitize_telemetry_path,
)
from litenpu.software.llm.common.tokenizer import (
    DEFAULT_SYSTEM_PROMPT,
    EFFORT_TEMPLATE_UNSUPPORTED_HINT,
    EFFORT_UNSUPPORTED_HINT,
    IMAGE_CONTENT_PLACEHOLDER,
    THINKING_UNSUPPORTED_HINT,
    image_unsupported_hint,
    normalize_reasoning_effort,
)
from litenpu.software.llm.model.base import BaseModelAdapter, VALID_REASONING_EFFORTS
from litenpu.software.llm.model.registry import detect_model_adapter


# --------------------------------------------------------------------------- #
# Configuration & Turn History Dataclasses                                    #
# --------------------------------------------------------------------------- #


@dataclass
class ChatConfig:
    """Mutable session-level chat and sampling configuration."""

    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_new_tokens: int = 256
    max_context_len: int = 2048
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    repetition_penalty: float = 1.05
    stop_strings: tuple[str, ...] = ()
    seed: int = 42
    thinking: bool | None = None
    show_thinking: bool = False
    effort: str | None = None
    reasoning_effort: str | None = None
    template: str | None = None
    image_max_pixels: int | None = None
    merge_pending_token: bool = True

    def __post_init__(self) -> None:
        if self.thinking is not None:
            self.thinking = bool(self.thinking)
        self.show_thinking = bool(self.show_thinking)
        self.merge_pending_token = bool(self.merge_pending_token)
        norm_effort = normalize_reasoning_effort(self.effort)
        norm_reasoning_effort = normalize_reasoning_effort(self.reasoning_effort)
        if norm_effort is not None and norm_reasoning_effort is not None:
            if norm_effort != norm_reasoning_effort:
                raise ValueError(
                    f"Conflicting effort ({norm_effort!r}) and "
                    f"reasoning_effort ({norm_reasoning_effort!r}) values."
                )
            eff = norm_effort
        else:
            eff = norm_reasoning_effort if norm_reasoning_effort is not None else norm_effort
        self.effort = eff
        self.reasoning_effort = eff
        if self.template is not None:
            tpl = str(self.template).strip()
            self.template = tpl if tpl else None
        if self.image_max_pixels is not None:
            cap = int(self.image_max_pixels)
            if cap <= 0:
                raise ValueError(
                    f"image_max_pixels must be positive, got {self.image_max_pixels}."
                )
            self.image_max_pixels = cap


@dataclass
class ChatTurnRecord:
    """Recorded single user/assistant exchange aligned with backend KV state."""

    user: str
    assistant: str
    backend_snapshot: Any
    reasoning: str = ""
    raw_assistant: str = ""
    thinking: bool = False
    reasoning_effort: str | None = None
    assistant_prefix: str = ""
    images: tuple[ChatImageRecord, ...] = ()
    rope_delta: int | None = None

    @property
    def image_count(self) -> int:
        return len(self.images)

    @property
    def image_tokens(self) -> int:
        return int(sum(int(img.visual_tokens) for img in self.images))

    @property
    def context_assistant(self) -> str:
        """Assistant text embedded when rebuilding KV-cache from conversation turns."""
        return self.raw_assistant if self.raw_assistant else self.assistant

    @property
    def prefix_open(self) -> bool:
        """True when `assistant_prefix` leaves a `<think>` section open."""
        return prefix_opens_thinking(self.assistant_prefix)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "user": self.user,
            "assistant": self.assistant,
            "reasoning": self.reasoning,
            "thinking": bool(self.thinking),
            "reasoning_effort": self.reasoning_effort,
        }
        if self.images:
            out["images"] = [img.to_dict() for img in self.images]
        if self.rope_delta is not None:
            out["rope_delta"] = int(self.rope_delta)
        return out


# --------------------------------------------------------------------------- #
# Engine-Neutral Multi-Turn Chat Session Base                                 #
# --------------------------------------------------------------------------- #


class BaseChatSession:
    """Engine-neutral multi-turn chat manager with incremental KV-cache & context eviction."""

    def __init__(
        self,
        bundle_dir: Path | str,
        plugin_so: Path | str | None,
        uri: str,
        *,
        engine: str,
        backend: Any,
        config: ChatConfig | None = None,
        hw_dir: Path | str | None = None,
        model_adapter: BaseModelAdapter | None = None,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.plugin_so: Path | None = Path(plugin_so) if plugin_so is not None else None
        self.uri = str(uri)
        self.engine = str(engine)
        self.hw_dir: Path | None = Path(hw_dir) if hw_dir is not None else None
        self.cfg = config if config is not None else ChatConfig()

        if model_adapter is not None:
            self.model_adapter: BaseModelAdapter = model_adapter
        else:
            self.model_adapter = detect_model_adapter(
                self.bundle_dir,
                template_override=self.cfg.template,
            )
        self.template = self.model_adapter.template_spec

        # Never keep/fake unsupported capability state on direct API construction.
        if not self.model_adapter.supports_thinking:
            self.cfg.thinking = False
        elif self.cfg.thinking is None:
            self.cfg.thinking = self.model_adapter.resolve_thinking(None)
        else:
            self.cfg.thinking = bool(self.cfg.thinking)

        if not self.model_adapter.effort_support.supported:
            self.cfg.effort = None
            self.cfg.reasoning_effort = None

        self.backend = backend
        set_template_spec = getattr(self.backend, "set_template_spec", None)
        if callable(set_template_spec):
            set_template_spec(self.template)

        self.turns: list[ChatTurnRecord] = []
        self.turn_end_tok_id: int | None = None
        self.total_evicted_turns: int = 0
        self._tele_open: dict[str, Any] | None = None
        self._hw_fingerprint: dict[str, Any] | None = None
        self.pending_images: list[ChatImageRecord] = []
        self._prefill_images: list[ChatImageRecord] = []

    def _clamp_max_context_len(self) -> None:
        """Clamp `cfg.max_context_len` to bundle/model limits BEFORE backend initialization."""
        manifest_path = self.bundle_dir / "llm_manifest.json"
        if not manifest_path.is_file():
            return
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        lcfg = manifest.get("llm_config", {})
        if manifest.get("max_seq_len") is not None:
            max_pos = int(manifest["max_seq_len"])
        else:
            max_pos = int(lcfg.get("max_position_embeddings", 2048))
            if manifest.get("architecture") == "per_token_dynamic_w4a8_4island":
                max_pos = min(max_pos, 2048)
        genai_path = self.bundle_dir / "genai_config.json"
        if genai_path.is_file():
            gcfg = json.loads(genai_path.read_text(encoding="utf-8"))
            g_ctx = gcfg.get("model", {}).get("context_length")
            if g_ctx is not None and int(g_ctx) > 0:
                max_pos = min(max_pos, int(g_ctx))
        if max_pos > 0 and self.cfg.max_context_len > max_pos:
            self.cfg.max_context_len = max_pos

    def get_hw_fingerprint(self, *, refresh: bool = False) -> dict[str, Any]:
        """Return hardware/config fingerprint telemetry with graceful fallback."""
        if not refresh and self._hw_fingerprint is not None:
            return self._hw_fingerprint
        backend_fn = getattr(self.backend, "query_hw_fingerprint", None)
        if callable(backend_fn):
            try:
                fp = backend_fn()
                if isinstance(fp, dict):
                    self._hw_fingerprint = fp
                    return fp
            except Exception:
                pass
        runner = getattr(self.backend, "runner", None)
        runner_fp = getattr(runner, "hw_fingerprint", None) if runner is not None else None
        if isinstance(runner_fp, dict) and (
            self.hw_dir is None or runner_fp.get("hw_dir") is not None
        ):
            self._hw_fingerprint = runner_fp
            return runner_fp
        manifest = getattr(self.backend, "manifest", None)
        lib_so = getattr(runner, "lib_so", None) if runner is not None else None
        if lib_so is None:
            lib_so = resolve_liblitenpu_path(self.plugin_so, search_dirs=(self.bundle_dir,))
        self._hw_fingerprint = collect_hw_fingerprint(
            lib_so=lib_so,
            uri=self.uri,
            hw_dir=self.hw_dir,
            bundle_dir=self.bundle_dir,
            manifest=manifest if isinstance(manifest, dict) else None,
        )
        return self._hw_fingerprint

    def __enter__(self) -> BaseChatSession:
        self._clamp_max_context_len()
        self.backend.__enter__()
        if self.template.turn_end_token:
            self.turn_end_tok_id = self.backend.token_to_id(self.template.turn_end_token)
        self._tele_open = self.backend.query_hw_telemetry()
        self.get_hw_fingerprint(refresh=True)
        return self

    def close(self) -> None:
        try:
            self.backend.close()
        finally:
            self.model_adapter.close()

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def kv_token_count(self) -> int:
        """Return the current number of cached KV tokens managed by this session."""
        return int(self.backend.kv_token_count())

    # ------------------------------------------------------------------ #
    # Engine-Neutral Image Input Capability & Pending Queue              #
    # ------------------------------------------------------------------ #

    def _backend_image_support(self) -> dict[str, Any]:
        fn = getattr(self.backend, "image_support", None)
        if not callable(fn):
            return {
                "supported": False,
                "reason": f"chat backend '{self.engine}' does not implement image input",
            }
        try:
            info = fn()
        except Exception as exc:
            return {"supported": False, "reason": f"image capability probe failed: {exc}"}
        if isinstance(info, dict):
            supported = bool(info.get("supported"))
            reason = info.get("reason")
            out = dict(info)
            out["supported"] = supported
            out["reason"] = None if reason is None else str(reason)
            return out
        if isinstance(info, (tuple, list)) and info:
            supported = bool(info[0])
            reason = str(info[1]) if len(info) > 1 and info[1] is not None else None
            return {"supported": supported, "reason": reason}
        return {"supported": bool(info), "reason": None}

    def image_capability(self) -> dict[str, Any]:
        """Return engine-neutral image input capability/status for this session."""
        info = self._backend_image_support()
        supported = bool(info.get("supported"))
        reason = info.get("reason")
        if supported and not self.model_adapter.supports_image_placeholders:
            supported = False
            reason = (
                f"image input requires a chatml chat template; bundle template "
                f"family is '{self.template.family}'"
            )
        max_pixels = info.get("max_pixels")
        if max_pixels is None:
            max_pixels = self.cfg.image_max_pixels
        vision_model = info.get("vision_model")
        out: dict[str, Any] = {
            "supported": bool(supported),
            "reason": None if supported else (reason or "unsupported"),
            "template_family": self.template.family,
            "adapter": self.model_adapter.name,
        }
        if max_pixels is not None:
            out["max_pixels"] = int(max_pixels)
        if vision_model is not None:
            out["vision_model"] = str(vision_model)
        return out

    def _normalize_image_items(self, images: Any) -> list[Any]:
        if images is None:
            return []
        if isinstance(images, (str, Path, ChatImageRecord)):
            return [images]
        return list(images)

    def prepare_images(self, images: Any) -> list[ChatImageRecord]:
        """Validate/prepare images via the backend (preprocess + vision encode cache)."""
        items = self._normalize_image_items(images)
        if not items:
            return []
        cap = self.image_capability()
        if not cap["supported"]:
            raise ValueError(image_unsupported_hint(cap.get("reason")))
        prepare = getattr(self.backend, "prepare_images", None)
        if not callable(prepare):
            raise ValueError(
                image_unsupported_hint(f"chat backend '{self.engine}' cannot prepare images")
            )
        records = prepare(items, max_pixels=self.cfg.image_max_pixels)
        out: list[ChatImageRecord] = []
        for rec in records:
            if not isinstance(rec, ChatImageRecord):
                raise TypeError(
                    f"Backend prepare_images returned {type(rec).__name__}, expected ChatImageRecord."
                )
            out.append(rec)
        return out

    def queue_images(self, images: Any) -> list[ChatImageRecord]:
        """Prepare and append image(s) to the pending queue for the next user turn."""
        records = self.prepare_images(images)
        if records:
            self.pending_images.extend(records)
        return records

    def stage_images(self, images: Any) -> list[ChatImageRecord]:
        """Alias for `queue_images()`."""
        return self.queue_images(images)

    def clear_pending_images(self) -> int:
        n = len(self.pending_images)
        self.pending_images.clear()
        return n

    def clear_images(self) -> int:
        """Alias for `clear_pending_images()`."""
        return self.clear_pending_images()

    def _expanded_token_count(
        self, base_ids: list[int], images: list[ChatImageRecord]
    ) -> int:
        if not images:
            return len(base_ids)
        fn = getattr(self.backend, "expanded_token_count", None)
        if not callable(fn):
            raise ValueError(
                image_unsupported_hint(f"chat backend '{self.engine}' cannot expand image tokens")
            )
        return int(fn(base_ids, images))

    def _backend_image_stats(self) -> dict[str, Any]:
        fn = getattr(self.backend, "image_stats", None)
        if not callable(fn):
            return {}
        try:
            st = fn()
        except Exception:
            return {}
        return dict(st) if isinstance(st, dict) else {}

    # ------------------------------------------------------------------ #
    # Prompt Formatting (Delegated to `BaseModelAdapter`)                #
    # ------------------------------------------------------------------ #

    def _active_stop_strings(self) -> tuple[str, ...]:
        return tuple(self.model_adapter.stop_strings) + tuple(self.cfg.stop_strings)

    def _current_assistant_prefix(self, *, thinking: bool | None = None) -> str:
        th = bool(self.cfg.thinking) if thinking is None else bool(thinking)
        return self.model_adapter.format_assistant_prefix(enable_thinking=th, effort=None)

    def _format_first_turn(
        self, user_text: str, *, images: list[ChatImageRecord] | None = None
    ) -> str:
        return self.model_adapter.render_first_turn(
            self.cfg.system_prompt,
            user_text,
            enable_thinking=bool(self.cfg.thinking),
            effort=None,
            num_images=len(images or ()),
        )

    def _format_next_turn(
        self,
        user_text: str,
        *,
        prev_closed: bool,
        images: list[ChatImageRecord] | None = None,
    ) -> str:
        return self.model_adapter.render_next_turn(
            user_text,
            prev_closed=prev_closed,
            enable_thinking=bool(self.cfg.thinking),
            effort=None,
            num_images=len(images or ()),
        )

    def _render_full_history(
        self,
        completed_turns: list[tuple[str, str]],
        next_user: str | None = None,
        *,
        turn_thinking: list[bool] | tuple[bool, ...] | None = None,
        turn_image_counts: list[int] | tuple[int, ...] | None = None,
        next_image_count: int = 0,
    ) -> str:
        return self.model_adapter.render_full_history(
            self.cfg.system_prompt,
            completed_turns,
            next_user,
            enable_thinking=bool(self.cfg.thinking),
            turn_thinking=turn_thinking,
            next_thinking=bool(self.cfg.thinking),
            turn_image_counts=turn_image_counts,
            next_image_count=next_image_count,
        )

    def _render_records_history(
        self,
        records: list[ChatTurnRecord],
        next_user: str | None = None,
        *,
        next_images: list[ChatImageRecord] | None = None,
    ) -> str:
        """Render full history from records using each turn's original settings."""
        pairs = [(r.user, r.context_assistant) for r in records]
        return self._render_full_history(
            pairs,
            next_user,
            turn_thinking=[bool(r.thinking) for r in records],
            turn_image_counts=[len(r.images) for r in records],
            next_image_count=len(next_images or ()),
        )

    def _flatten_turn_images(
        self,
        records: list[ChatTurnRecord],
        next_images: list[ChatImageRecord] | None = None,
    ) -> list[ChatImageRecord]:
        flat: list[ChatImageRecord] = []
        for rec in records:
            flat.extend(rec.images)
        if next_images:
            flat.extend(next_images)
        return flat

    def _fit_first_turn_ids(
        self,
        user_text: str,
        max_prompt: int,
        *,
        images: list[ChatImageRecord] | None = None,
    ) -> list[int]:
        """Fit a Turn-1 prompt into `max_prompt` tokens while preserving BOS + system prompt."""
        turn_images = list(images or ())
        if not turn_images:
            text = self._format_first_turn(user_text)
            ids = self.backend.encode(text)
            if len(ids) <= max_prompt:
                return ids
            overhead = len(self.backend.encode(self._format_first_turn("")))
            user_budget = max_prompt - overhead
            if user_budget > 0:
                user_ids = self.backend.encode(user_text)
                if len(user_ids) > user_budget:
                    trunc_user = self.backend.decode(user_ids[:user_budget])
                    ids = self.backend.encode(self._format_first_turn(trunc_user))
                    while user_budget > 1 and len(ids) > max_prompt:
                        user_budget = max(1, user_budget - max(1, len(ids) - max_prompt))
                        trunc_user = self.backend.decode(user_ids[:user_budget])
                        ids = self.backend.encode(self._format_first_turn(trunc_user))
                    if len(ids) <= max_prompt:
                        return ids
            return ids[:max_prompt]

        text = self._format_first_turn(user_text, images=turn_images)
        ids = self.backend.encode(text)
        expanded_len = self._expanded_token_count(ids, turn_images)
        if expanded_len <= max_prompt:
            return ids
        overhead_ids = self.backend.encode(self._format_first_turn("", images=turn_images))
        overhead_expanded = self._expanded_token_count(overhead_ids, turn_images)
        if overhead_expanded >= max_prompt:
            raise RuntimeError(
                f"Image turn overhead expands to {overhead_expanded} prompt tokens but the "
                f"available first-turn budget is {max_prompt} tokens "
                f"(max_context_len={self.cfg.max_context_len}); reduce image pixel cap/count "
                f"or raise --max-context-len."
            )
        user_ids = self.backend.encode(user_text)
        user_budget = max(0, max_prompt - overhead_expanded)
        trunc_user = self.backend.decode(user_ids[:user_budget]) if user_budget > 0 else ""
        ids = self.backend.encode(self._format_first_turn(trunc_user, images=turn_images))
        expanded_len = self._expanded_token_count(ids, turn_images)
        while user_budget > 0 and expanded_len > max_prompt:
            user_budget = max(0, user_budget - max(1, expanded_len - max_prompt))
            trunc_user = self.backend.decode(user_ids[:user_budget]) if user_budget > 0 else ""
            ids = self.backend.encode(self._format_first_turn(trunc_user, images=turn_images))
            expanded_len = self._expanded_token_count(ids, turn_images)
        if expanded_len <= max_prompt:
            return ids
        raise RuntimeError(
            f"Image turn cannot fit into {max_prompt} prompt tokens without splitting the "
            f"image block (expanded={expanded_len}); reduce image size/count or raise "
            f"--max-context-len."
        )

    def _ensure_context_capacity(
        self,
        user_text: str,
        *,
        images: list[ChatImageRecord] | None = None,
    ) -> tuple[list[int], int]:
        """Return `(delta_ids_to_prefill, evicted_turns_count)`, compacting KV if near budget."""
        turn_images = list(images or ())
        self._prefill_images = []
        if not self.turns:
            max_prompt = max(
                1,
                self.cfg.max_context_len
                - min(self.cfg.max_new_tokens, self.cfg.max_context_len // 2)
                - 4,
            )
            ids = self._fit_first_turn_ids(user_text, max_prompt, images=turn_images)
            self._prefill_images = list(turn_images)
            return ids, 0

        prev_closed = self.backend.prev_turn_closed(self.turn_end_tok_id)
        delta_text = self._format_next_turn(
            user_text, prev_closed=prev_closed, images=turn_images
        )
        delta_ids = self.backend.encode(delta_text)
        delta_expanded = self._expanded_token_count(delta_ids, turn_images)
        cur_kv = self.backend.kv_token_count()
        reserve = min(int(self.cfg.max_new_tokens), max(16, int(self.cfg.max_context_len) // 2))
        if cur_kv + delta_expanded + reserve + 4 <= self.cfg.max_context_len:
            self._prefill_images = list(turn_images)
            return delta_ids, 0

        # RoPE-safe sliding-window eviction: drop oldest turns and rebuild KV from position 0.
        target_prompt_budget = max(
            16,
            min(
                self.cfg.max_context_len - reserve - 4,
                int(self.cfg.max_context_len * 0.75),
            ),
        )
        max_evict_prompt = max(1, self.cfg.max_context_len - 8)
        kept_records = list(self.turns)
        evicted = 0

        def _render_keep() -> tuple[list[int], int, list[ChatImageRecord]]:
            flat = self._flatten_turn_images(kept_records, turn_images)
            base_ids = self.backend.encode(
                self._render_records_history(kept_records, user_text, next_images=turn_images)
            )
            expanded = self._expanded_token_count(base_ids, flat)
            return base_ids, expanded, flat

        full_ids, full_expanded, flat_images = _render_keep()
        budget = min(target_prompt_budget, max_evict_prompt)
        while kept_records and full_expanded > budget:
            kept_records.pop(0)
            evicted += 1
            full_ids, full_expanded, flat_images = _render_keep()

        if evicted == 0 and kept_records:
            kept_records.pop(0)
            evicted = 1
            full_ids, full_expanded, flat_images = _render_keep()

        self.backend.reset()
        self.turns = [
            ChatTurnRecord(
                user=rec.user,
                assistant=rec.assistant,
                backend_snapshot=self.backend.snapshot(),
                reasoning=rec.reasoning,
                raw_assistant=rec.raw_assistant,
                thinking=rec.thinking,
                reasoning_effort=rec.reasoning_effort,
                assistant_prefix=rec.assistant_prefix,
                images=tuple(rec.images),
                rope_delta=rec.rope_delta,
            )
            for rec in kept_records
        ]
        self.total_evicted_turns += evicted
        if full_expanded > max_evict_prompt:
            if not kept_records:
                full_ids = self._fit_first_turn_ids(
                    user_text, max_evict_prompt, images=turn_images
                )
                flat_images = list(turn_images)
                full_expanded = self._expanded_token_count(full_ids, flat_images)
            else:
                raise RuntimeError(
                    f"Context compaction could not fit history into "
                    f"{max_evict_prompt} tokens without splitting an image block."
                )
        if not kept_records and not turn_images:
            full_ids = full_ids[:max_evict_prompt] if len(full_ids) > max_evict_prompt else full_ids
        self._prefill_images = flat_images
        return full_ids, evicted

    # ------------------------------------------------------------------ #
    # Core Turn Execution & Conversation Controls                        #
    # ------------------------------------------------------------------ #

    def send(
        self,
        user_text: str,
        *,
        stream: bool = True,
        images: Any = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Send one user turn, reusing live KV-cache incrementally and returning full metrics."""
        if images is None:
            turn_images = list(self.pending_images)
        else:
            turn_images = self.prepare_images(images)
        if turn_images:
            cap = self.image_capability()
            if not cap["supported"]:
                raise ValueError(image_unsupported_hint(cap.get("reason")))
        if images is None and turn_images:
            self.pending_images.clear()

        tele_start = self.backend.query_hw_telemetry()
        kv_before = self.backend.kv_token_count()
        try:
            delta_ids, evicted = self._ensure_context_capacity(
                user_text, images=turn_images
            )
        except Exception:
            if images is None and turn_images:
                self.pending_images = turn_images + list(self.pending_images)
            raise
        prefill_images = list(self._prefill_images)
        self._prefill_images = []
        if evicted > 0 and stream:
            print(
                f"[kv-cache] context compaction: evicted {evicted} oldest turn(s) "
                f"(prev_kv={kv_before} -> rebuilding {len(delta_ids)} toks)",
                flush=True,
            )

        turn_snap = self.backend.snapshot()
        turn_thinking = bool(self.cfg.thinking)
        turn_effort = self.cfg.reasoning_effort
        assistant_prefix = self._current_assistant_prefix(thinking=turn_thinking)
        prefix_open = prefix_opens_thinking(assistant_prefix)
        prefill_kwargs: dict[str, Any] = {
            "stop_strings": self._active_stop_strings(),
            "stream": bool(stream),
        }
        if prefill_images:
            prefill_kwargs["images"] = prefill_images
        if on_delta is not None:
            prefill_kwargs["on_delta"] = on_delta
        try:
            if stream:
                real_stdout = sys.stdout
                stream_filter = ThinkingStreamFilter(
                    real_stdout,
                    prefix_open=prefix_open,
                    show_thinking=bool(self.cfg.show_thinking),
                )
                sys.stdout = stream_filter
                try:
                    raw = self.backend.prefill_and_decode(delta_ids, **prefill_kwargs)
                finally:
                    sys.stdout = real_stdout
                    stream_filter.close()
            else:
                raw = self.backend.prefill_and_decode(delta_ids, **prefill_kwargs)
        except Exception:
            if images is None and turn_images:
                self.pending_images = turn_images + list(self.pending_images)
            raise

        raw_response = str(raw["response"])
        reasoning, answer, had_think = split_thinking_content(
            raw_response, prefix_open=prefix_open
        )
        img_st = self._backend_image_stats()
        turn_rope_delta = raw.get("rope_delta", img_st.get("rope_delta"))
        self.turns.append(
            ChatTurnRecord(
                user=user_text,
                assistant=answer,
                backend_snapshot=turn_snap,
                reasoning=reasoning,
                raw_assistant=raw_response,
                thinking=turn_thinking,
                reasoning_effort=turn_effort,
                assistant_prefix=assistant_prefix,
                images=tuple(turn_images),
                rope_delta=None if turn_rope_delta is None else int(turn_rope_delta),
            )
        )

        tele_end = self.backend.query_hw_telemetry()
        kv_st = self.backend.kv_stats()
        ttft_s = float(raw["ttft_s"])
        dec_s = float(raw["decode_s"])
        dec_steps = int(raw["decode_steps"])

        res: dict[str, Any] = {
            "turn_index": len(self.turns),
            "engine": self.engine,
            "user": user_text,
            "response": answer,
            "reasoning": reasoning,
            "had_thinking": had_think,
            "generated_ids": raw["generated_ids"],
            "generated_tokens": len(raw["generated_ids"]),
            "kv_reused_tokens": int(raw["kv_reused_tokens"]),
            "prefill_new_tokens": int(raw["prefill_new_tokens"]),
            "kv_total_tokens": int(kv_st["kv_tokens"]),
            "max_context_len": int(self.cfg.max_context_len),
            "kv_ram_mib": kv_st["kv_ram_mib"],
            "kv_dtype": kv_st["kv_dtype"],
            "evicted_turns": evicted,
            "interrupted": bool(raw["interrupted"]),
            "ttft_s": round(ttft_s, 6),
            "ttft_ms": round(ttft_s * 1000.0, 2),
            "prefill_tok_s": round(int(raw["prefill_new_tokens"]) / max(ttft_s, 1e-6), 2),
            "decode_steps": dec_steps,
            "decode_ms_per_tok": round((dec_s * 1000.0) / max(dec_steps, 1), 2),
            "decode_tok_s": round(dec_steps / max(dec_s, 1e-6), 2) if dec_steps > 0 else 0.0,
        }
        if "merged_pending_tokens" in raw:
            res["merged_pending_tokens"] = int(raw["merged_pending_tokens"])
        if turn_images:
            res.update(
                {
                    "images": [img.to_dict() for img in turn_images],
                    "image_count": len(turn_images),
                    "image_tokens": int(sum(img.visual_tokens for img in turn_images)),
                    "image_grids": [[int(x) for x in img.grid_thw] for img in turn_images],
                    "rope_delta": int(turn_rope_delta if turn_rope_delta is not None else 0),
                }
            )
            for key in (
                "text_prompt_tokens",
                "image_token_spans",
                "vision_preprocess_s",
                "vision_encode_s",
                "vision_model",
            ):
                if key in raw:
                    res[key] = raw[key]
        elif turn_rope_delta is not None and (
            img_st.get("has_images") or int(img_st.get("rope_delta", 0)) != 0
        ):
            res["rope_delta"] = int(turn_rope_delta)
        if tele_start and tele_end:
            hw_tele: dict[str, Any] = {
                "device": self.backend.device_name or tele_end["name"],
                "vram_allocated_mib": self.backend.vram_allocated_mib,
                "jobs_completed": int(tele_end["completed_jobs"] - tele_start["completed_jobs"]),
                "per_core_jobs": [
                    int(tele_end["per_core_completed"][c] - tele_start["per_core_completed"][c])
                    for c in range(tele_end["num_cores"])
                ],
                "hw_cycles": int(tele_end["total_hw_cycles"] - tele_start["total_hw_cycles"]),
                "failed_jobs": int(tele_end["failed_jobs"] - tele_start["failed_jobs"]),
            }
            if tele_start.get("h2c_bytes") is not None and tele_end.get("h2c_bytes") is not None:
                hw_tele["h2c_bytes"] = max(
                    0, int(tele_end["h2c_bytes"]) - int(tele_start["h2c_bytes"])
                )
            if tele_start.get("c2h_bytes") is not None and tele_end.get("c2h_bytes") is not None:
                hw_tele["c2h_bytes"] = max(
                    0, int(tele_end["c2h_bytes"]) - int(tele_start["c2h_bytes"])
                )
            if (
                tele_start.get("total_stall_cycles") is not None
                and tele_end.get("total_stall_cycles") is not None
            ):
                hw_tele["stall_cycles"] = max(
                    0, int(tele_end["total_stall_cycles"]) - int(tele_start["total_stall_cycles"])
                )
            res["hw_telemetry"] = hw_tele
        return res

    def ask(
        self,
        user_text: str,
        *,
        stream: bool = True,
        images: Any = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Alias for `send()`."""
        return self.send(user_text, stream=stream, images=images, on_delta=on_delta)

    def undo(self) -> ChatTurnRecord | None:
        """Pop the last turn and roll back the KV-cache in O(1)."""
        if not self.turns:
            return None
        popped = self.turns.pop()
        if self.turns and not self.backend.can_rollback(popped.backend_snapshot):
            self._rebuild_kv_from_turns()
        else:
            self.backend.rollback(popped.backend_snapshot)
        return popped

    def retry(
        self,
        *,
        stream: bool = True,
        on_delta: Callable[[str], None] | None = None,
    ) -> dict[str, Any] | None:
        """Roll back the last turn and regenerate the assistant reply."""
        popped = self.undo()
        if popped is None:
            return None
        return self.send(
            popped.user,
            stream=stream,
            images=list(popped.images) if popped.images else None,
            on_delta=on_delta,
        )

    def _rebuild_kv_from_turns(self) -> None:
        self.backend.reset()
        if not self.turns:
            return
        full_text = self._render_records_history(self.turns, next_user=None)
        full_ids = self.backend.encode(full_text)
        flat_images = self._flatten_turn_images(self.turns)
        if flat_images:
            self.backend.rebuild_from_ids(full_ids, images=flat_images)
        elif full_ids:
            self.backend.rebuild_from_ids(full_ids)

    def clear(self) -> None:
        """Clear dialogue history, pending images and reset KV-cache (FPGA VRAM stays resident)."""
        self.turns.clear()
        self.pending_images.clear()
        self._prefill_images.clear()
        self.backend.reset()

    def reset(self) -> None:
        """Alias for `clear()`."""
        self.clear()

    def set_system_prompt(self, new_system: str) -> None:
        self.cfg.system_prompt = str(new_system)
        self.clear()

    def set_system(self, new_system: str) -> None:
        """Alias for `set_system_prompt()`."""
        self.set_system_prompt(new_system)

    def handle_command(
        self,
        line: str,
        *,
        stream: bool = True,
        quiet_metrics: bool = False,
        events: list[dict[str, Any]] | None = None,
    ) -> bool:
        """Dispatch one slash command on this session. Returns False to quit."""
        ev_list = events if events is not None else []
        return handle_chat_command(
            line,
            self,
            stream=stream,
            quiet_metrics=quiet_metrics,
            events=ev_list,
        )

    def stats(self) -> dict[str, Any]:
        kv_st = self.backend.kv_stats()
        supports_effort = bool(self.model_adapter.effort_support.supported)
        image_cap = self.image_capability()
        image_st = self._backend_image_stats()
        image_turns = [t for t in self.turns if t.images]
        total_images = int(sum(t.image_count for t in self.turns))
        total_image_tokens = int(sum(t.image_tokens for t in self.turns))
        info: dict[str, Any] = {
            "engine": self.engine,
            "adapter": self.model_adapter.name,
            "template": self.template.family,
            "thinking": bool(self.cfg.thinking),
            "show_thinking": bool(self.cfg.show_thinking),
            "reasoning_effort": self.cfg.reasoning_effort,
            "supports_thinking": bool(self.model_adapter.supports_thinking),
            "supports_reasoning_effort": supports_effort,
            "supports_images": bool(image_cap["supported"]),
            "image_capability": image_cap,
            "image_max_pixels": self.cfg.image_max_pixels,
            "pending_images": [img.to_dict() for img in self.pending_images],
            "pending_image_count": len(self.pending_images),
            "image_turn_count": len(image_turns),
            "total_images": total_images,
            "total_image_tokens": total_image_tokens,
            "rope_delta": int(image_st.get("rope_delta", 0)),
            "images_in_kv": int(image_st.get("images_in_kv", 0)),
            "image_tokens_in_kv": int(image_st.get("image_tokens_in_kv", 0)),
            "template_mentions_reasoning_effort": bool(
                self.model_adapter.template_mentions_reasoning_effort
            ),
            "thinking_prefix_mode": self.model_adapter.thinking_prefix_mode,
            "template_capabilities": {
                "adapter": self.model_adapter.name,
                "family": self.template.family,
                "supports_thinking": bool(self.model_adapter.supports_thinking),
                "supports_reasoning_effort": supports_effort,
                "template_mentions_reasoning_effort": bool(
                    self.model_adapter.template_mentions_reasoning_effort
                ),
                "thinking_prefix_mode": self.model_adapter.thinking_prefix_mode,
            },
            "turns": len(self.turns),
            "evicted_turns_total": self.total_evicted_turns,
            "max_context_len": self.cfg.max_context_len,
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "top_k": self.cfg.top_k,
            "repetition_penalty": self.cfg.repetition_penalty,
            "max_new_tokens": self.cfg.max_new_tokens,
            "merge_pending_token": bool(
                getattr(self.backend, "merge_pending_token", self.cfg.merge_pending_token)
            ),
            "session_load_s": round(float(getattr(self.backend, "load_s", 0.0)), 3),
            **kv_st,
        }
        exec_info_fn = getattr(self.backend, "execution_options_info", None)
        if callable(exec_info_fn):
            try:
                exec_info = exec_info_fn()
            except Exception:
                exec_info = None
            if isinstance(exec_info, dict):
                info["ort_execution"] = exec_info
        if image_st.get("vision_model"):
            info["vision_model"] = image_st["vision_model"]
        if image_st.get("cached_image_grids"):
            info["kv_image_grids"] = image_st["cached_image_grids"]
        info["hw_fingerprint"] = self.get_hw_fingerprint()
        tele_now = self.backend.query_hw_telemetry()
        if tele_now and self._tele_open:
            manifest = getattr(self.backend, "manifest", {}) or {}
            hw_sess: dict[str, Any] = {
                "device": getattr(self.backend, "device_name", None) or tele_now["name"],
                "vram_allocated_mib": getattr(self.backend, "vram_allocated_mib", None),
                "estimated_vram_1x_mib": round(
                    manifest.get("estimated_vram_1x_bytes", 0) / (1024 * 1024), 2
                ),
                "total_jobs": int(tele_now["completed_jobs"] - self._tele_open["completed_jobs"]),
                "per_core_jobs": [
                    int(
                        tele_now["per_core_completed"][c]
                        - self._tele_open["per_core_completed"][c]
                    )
                    for c in range(tele_now["num_cores"])
                ],
                "total_hw_cycles": int(
                    tele_now["total_hw_cycles"] - self._tele_open["total_hw_cycles"]
                ),
                "failed_jobs": int(tele_now["failed_jobs"] - self._tele_open["failed_jobs"]),
            }
            if (
                self._tele_open.get("h2c_bytes") is not None
                and tele_now.get("h2c_bytes") is not None
            ):
                hw_sess["h2c_bytes"] = max(
                    0, int(tele_now["h2c_bytes"]) - int(self._tele_open["h2c_bytes"])
                )
            if (
                self._tele_open.get("c2h_bytes") is not None
                and tele_now.get("c2h_bytes") is not None
            ):
                hw_sess["c2h_bytes"] = max(
                    0, int(tele_now["c2h_bytes"]) - int(self._tele_open["c2h_bytes"])
                )
            info["hw_session"] = hw_sess
        return info

    def summary_json(
        self,
        *,
        events: Sequence[dict[str, Any]] | None = None,
        indent: int = 2,
    ) -> str:
        """Serialize session telemetry, stats, turns, and optional events to portable JSON."""
        final_stats = self.stats()
        payload: dict[str, Any] = {
            "engine": self.engine,
            "bundle_dir": sanitize_telemetry_path(self.bundle_dir),
            "uri": self.uri,
            "hw_fingerprint": final_stats.get("hw_fingerprint"),
            "final_stats": final_stats,
            "turns": [t.to_dict() for t in self.turns],
        }
        if events is not None:
            payload["events"] = list(events)
        return json.dumps(payload, indent=indent, ensure_ascii=False)


# --------------------------------------------------------------------------- #
# Slash Command Dispatcher & Metric Formatting                                #
# --------------------------------------------------------------------------- #

HELP_TEXT = """Commands:
  /help               Show this command summary
  /stats              Show KV-cache occupancy, sampling config & live FPGA telemetry
  /kv                 Show compact KV-cache token/RAM occupancy summary
  /history            Show active multi-turn conversation history
  /undo               Pop last turn and roll back KV-cache in O(1)
  /retry              Roll back last turn and regenerate assistant response
  /clear | /reset     Clear conversation history & reset KV-cache (keeps FPGA weights loaded)
  /system <text>      Set a new system prompt and reset KV-cache
  /temp <float>       Set sampling temperature (0 = greedy)
  /top_p <float>      Set nucleus sampling top_p
  /top_k <int>        Set top_k cap
  /rep <float>        Set repetition penalty (>= 1.0)
  /max_tokens <int>   Set max generated tokens per turn
  /thinking on|off|show|hide|status  Toggle/query model thinking mode or live thinking display
  /effort low|medium|high|off|status  Query reasoning effort (currently unsupported: native template reasoning_effort rendering not implemented)
  /image [PATH...]|clear|status  Queue image(s) for the next user turn (Qwen3.5 vision bundle)
  /clear_images       Clear all queued pending images
  /exit | /quit       Exit chat"""


def print_turn_metrics(res: dict[str, Any]) -> None:
    hw_part = ""
    if "hw_telemetry" in res:
        t = res["hw_telemetry"]
        hw_part = f" | jobs={t['jobs_completed']} {t['per_core_jobs']} failed={t['failed_jobs']}"
    img_part = ""
    if "image_count" in res:
        img_part = (
            f" | images={res['image_count']} visual_tokens={res.get('image_tokens', 0)} "
            f"rope_delta={res.get('rope_delta', 0)}"
        )
    elif "rope_delta" in res:
        img_part = f" | rope_delta={res['rope_delta']}"
    print(
        f"[kv] reused={res['kv_reused_tokens']} + new_prefill={res['prefill_new_tokens']} "
        f"-> {res['kv_total_tokens']}/{res['max_context_len']} toks "
        f"({res['kv_ram_mib']} MiB {res['kv_dtype']}) | "
        f"TTFT={res['ttft_ms']}ms ({res['prefill_tok_s']} tok/s) | "
        f"decode={res['decode_tok_s']} tok/s ({res['decode_ms_per_tok']}ms/tok)"
        f"{img_part}{hw_part}",
        flush=True,
    )


def handle_chat_command(
    line: str,
    session: BaseChatSession,
    *,
    stream: bool,
    quiet_metrics: bool,
    events: list[dict[str, Any]],
) -> bool:
    """Handle one `/command`. Returns False to exit REPL, True to continue."""
    parts = line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit"):
        return False
    if cmd == "/help":
        print(HELP_TEXT, flush=True)
        return True
    if cmd == "/stats":
        st = session.stats()
        print(json.dumps(st, indent=2, ensure_ascii=False), flush=True)
        events.append({"command": "/stats", "stats": st})
        return True
    if cmd == "/kv":
        kv_st = session.backend.kv_stats()
        kv_payload = {
            **kv_st,
            "max_context_len": int(session.cfg.max_context_len),
            "turns": len(session.turns),
            "evicted_turns_total": int(session.total_evicted_turns),
        }
        print(
            f"[kv] tokens={kv_payload['kv_tokens']}/{kv_payload['max_context_len']} "
            f"({kv_payload['kv_ram_mib']} MiB {kv_payload['kv_dtype']}) | "
            f"turns={kv_payload['turns']} evicted={kv_payload['evicted_turns_total']}",
            flush=True,
        )
        events.append({"command": "/kv", "kv": kv_payload})
        return True
    if cmd == "/history":
        if not session.turns:
            print("(empty history)", flush=True)
        else:
            for idx, t in enumerate(session.turns, 1):
                img_line = ""
                if t.images:
                    desc = ", ".join(
                        f"{img.path} [grid={tuple(img.grid_thw)}, visual_tokens={img.visual_tokens}]"
                        for img in t.images
                    )
                    img_line = f"Images: {desc}\n"
                if t.reasoning:
                    print(
                        f"--- Turn {idx} ---\n{img_line}User: {t.user}\n"
                        f"Reasoning: {t.reasoning}\nAssistant: {t.assistant}",
                        flush=True,
                    )
                else:
                    print(
                        f"--- Turn {idx} ---\n{img_line}User: {t.user}\nAssistant: {t.assistant}",
                        flush=True,
                    )
        return True
    if cmd == "/clear_images":
        cap = session.image_capability()
        cleared = session.clear_pending_images()
        print(f"[chat] Cleared {cleared} pending image(s).", flush=True)
        events.append(
            {
                "command": "/clear_images",
                "action": "clear",
                "supported": bool(cap["supported"]),
                "cleared": cleared,
                "pending_image_count": 0,
            }
        )
        return True
    if cmd == "/image":
        raw_arg = arg.strip()
        cap = session.image_capability()
        if not raw_arg or raw_arg.lower() == "status":
            pending = [img.to_dict() for img in session.pending_images]
            if cap["supported"]:
                max_px_s = (
                    f", max_pixels={cap['max_pixels']}"
                    if cap.get("max_pixels") is not None
                    else ""
                )
                print(
                    f"[chat] image input = supported (template={cap.get('template_family')}"
                    f"{max_px_s}); pending_images={len(pending)}",
                    flush=True,
                )
                for idx, img in enumerate(session.pending_images, 1):
                    print(
                        f"  pending[{idx}]: {img.path} resized={img.resized_width}x{img.resized_height} "
                        f"grid={tuple(img.grid_thw)} visual_tokens={img.visual_tokens}",
                        flush=True,
                    )
            else:
                print(
                    f"[chat] image input = unsupported ({cap.get('reason')}); "
                    f"pending_images={len(pending)}",
                    flush=True,
                )
            events.append(
                {
                    "command": "/image",
                    "action": "status",
                    "supported": bool(cap["supported"]),
                    "reason": cap.get("reason"),
                    "pending_images": pending,
                    "pending_image_count": len(pending),
                }
            )
            return True
        if raw_arg.lower() == "clear":
            cleared = session.clear_pending_images()
            print(f"[chat] Cleared {cleared} pending image(s).", flush=True)
            events.append(
                {
                    "command": "/image",
                    "action": "clear",
                    "supported": bool(cap["supported"]),
                    "cleared": cleared,
                    "pending_image_count": 0,
                }
            )
            return True
        if not cap["supported"]:
            print(image_unsupported_hint(cap.get("reason")), flush=True)
            events.append(
                {
                    "command": "/image",
                    "action": "queue",
                    "supported": False,
                    "requested": raw_arg,
                    "reason": cap.get("reason"),
                    "pending_image_count": len(session.pending_images),
                }
            )
            return True
        try:
            image_paths = shlex.split(raw_arg)
        except ValueError as exc:
            print(f"[chat] Invalid /image arguments: {exc}", flush=True)
            return True
        if not image_paths:
            print(
                "[chat] Usage: /image PATH [PATH...] | /image clear | /image status",
                flush=True,
            )
            return True
        try:
            added = session.queue_images(image_paths)
        except Exception as exc:
            print(f"[chat] Failed to queue image(s): {exc}", flush=True)
            events.append(
                {
                    "command": "/image",
                    "action": "queue",
                    "supported": True,
                    "requested": raw_arg,
                    "error": str(exc),
                    "pending_image_count": len(session.pending_images),
                }
            )
            return True
        for idx, img in enumerate(added, start=1):
            print(
                f"[chat] Queued image {idx}/{len(added)} for next user turn: {img.path} "
                f"resized={img.resized_width}x{img.resized_height} grid={tuple(img.grid_thw)} "
                f"visual_tokens={img.visual_tokens}",
                flush=True,
            )
        all_pending = [img.to_dict() for img in session.pending_images]
        events.append(
            {
                "command": "/image",
                "action": "queue",
                "supported": True,
                "images": [img.to_dict() for img in added],
                "pending_images": all_pending,
                "pending_image_count": len(all_pending),
            }
        )
        return True
    if cmd in ("/clear", "/reset"):
        session.clear()
        print("[chat] History cleared and KV-cache reset to 0 tokens.", flush=True)
        events.append({"command": cmd, "kv_tokens": session.backend.kv_token_count()})
        return True
    if cmd == "/undo":
        popped = session.undo()
        if popped is None:
            print("[chat] Nothing to undo.", flush=True)
        else:
            kv_now = session.backend.kv_token_count()
            print(
                f"[chat] Undid turn ({popped.user[:40]}...); KV-cache rolled back to {kv_now} tokens.",
                flush=True,
            )
            events.append(
                {"command": "/undo", "kv_tokens": kv_now, "remaining_turns": len(session.turns)}
            )
        return True
    if cmd == "/retry":
        popped = session.undo()
        if popped is None:
            print("[chat] Nothing to retry.", flush=True)
            return True
        print("Assistant > ", end="", flush=True)
        res = session.send(
            popped.user,
            stream=stream,
            images=list(popped.images) if popped.images else None,
        )
        events.append(res)
        if not quiet_metrics:
            print_turn_metrics(res)
        return True
    if cmd == "/system":
        if not arg:
            print(f"[chat] Current system prompt: {session.cfg.system_prompt}", flush=True)
        else:
            session.set_system_prompt(arg)
            print("[chat] System prompt updated and KV-cache reset.", flush=True)
            events.append({"command": "/system", "system_prompt": arg})
        return True
    if cmd == "/thinking":
        raw_arg = arg.strip().lower()
        supported = bool(session.model_adapter.supports_thinking)
        if not raw_arg or raw_arg == "status":
            state = "on" if session.cfg.thinking else "off"
            cap = "supported" if supported else "unsupported"
            extra = (
                f"; prefix_mode={session.model_adapter.thinking_prefix_mode}"
                if supported
                else ""
            )
            print(
                f"[chat] thinking = {state} ({cap}; show_thinking={'on' if session.cfg.show_thinking else 'off'}; "
                f"chat_template {'has' if supported else 'lacks'} enable_thinking/<think>{extra})",
                flush=True,
            )
            return True
        if raw_arg in ("show", "hide"):
            session.cfg.show_thinking = raw_arg == "show"
            print(
                f"[chat] show_thinking = {'on' if session.cfg.show_thinking else 'off'}",
                flush=True,
            )
            events.append(
                {
                    "command": "/thinking",
                    "action": raw_arg,
                    "show_thinking": bool(session.cfg.show_thinking),
                }
            )
            return True
        if raw_arg not in ("on", "off"):
            print("[chat] Usage: /thinking on|off|show|hide|status", flush=True)
            return True
        if not supported:
            print(THINKING_UNSUPPORTED_HINT, flush=True)
            events.append(
                {
                    "command": "/thinking",
                    "supported": False,
                    "requested": raw_arg,
                    "thinking": bool(session.cfg.thinking),
                }
            )
            return True
        session.cfg.thinking = raw_arg == "on"
        print(
            f"[chat] thinking = {'on' if session.cfg.thinking else 'off'} "
            "(applies to next assistant turn; per-turn settings recorded; KV-cache kept)",
            flush=True,
        )
        events.append(
            {
                "command": "/thinking",
                "supported": True,
                "thinking": bool(session.cfg.thinking),
                "prefix_mode": session.model_adapter.thinking_prefix_mode,
            }
        )
        return True
    if cmd == "/effort":
        raw_arg = arg.strip().lower()
        supported = bool(session.model_adapter.effort_support.supported)
        mentions_effort = bool(session.model_adapter.template_mentions_reasoning_effort)
        if not raw_arg or raw_arg == "status":
            cur = session.cfg.reasoning_effort or "off"
            if supported:
                cap = "supported"
                detail = "chat_template has native reasoning_effort rendering"
            elif mentions_effort:
                cap = "unsupported"
                detail = (
                    "chat_template mentions reasoning_effort but native template "
                    "rendering is not implemented"
                )
            else:
                cap = "unsupported"
                detail = "chat_template lacks reasoning_effort"
            print(f"[chat] reasoning_effort = {cur} ({cap}; {detail})", flush=True)
            return True
        if raw_arg not in VALID_REASONING_EFFORTS:
            print("[chat] Usage: /effort low|medium|high|off|status", flush=True)
            return True
        norm_requested = normalize_reasoning_effort(raw_arg)
        if not supported:
            if norm_requested is None:
                print(
                    "[chat] reasoning_effort = off (unsupported; state unchanged)",
                    flush=True,
                )
                events.append(
                    {
                        "command": "/effort",
                        "supported": False,
                        "requested": raw_arg,
                        "reasoning_effort": session.cfg.reasoning_effort,
                        "template_mentions_reasoning_effort": mentions_effort,
                    }
                )
            else:
                print(session.model_adapter.effort_unsupported_hint(), flush=True)
                events.append(
                    {
                        "command": "/effort",
                        "supported": False,
                        "requested": raw_arg,
                        "reasoning_effort": session.cfg.reasoning_effort,
                        "template_mentions_reasoning_effort": mentions_effort,
                        "reason": (
                            "native_template_rendering_not_implemented"
                            if mentions_effort
                            else "template_lacks_reasoning_effort"
                        ),
                    }
                )
            return True
        session.cfg.effort = norm_requested
        session.cfg.reasoning_effort = norm_requested
        print(
            f"[chat] reasoning_effort = {session.cfg.reasoning_effort or 'off'} "
            "(applies to next assistant turn)",
            flush=True,
        )
        events.append(
            {
                "command": "/effort",
                "supported": True,
                "reasoning_effort": session.cfg.reasoning_effort,
                "template_mentions_reasoning_effort": mentions_effort,
            }
        )
        return True
    try:
        if cmd == "/temp" and arg:
            val = float(arg)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError("temperature must be finite and >= 0")
            session.cfg.temperature = val
            session.backend.on_sampling_updated()
            print(f"[chat] temperature = {session.cfg.temperature}", flush=True)
            return True
        if cmd == "/top_p" and arg:
            val = float(arg)
            if not math.isfinite(val) or not (0.0 < val <= 1.0):
                raise ValueError("top_p must be finite and in (0, 1]")
            session.cfg.top_p = val
            session.backend.on_sampling_updated()
            print(f"[chat] top_p = {session.cfg.top_p}", flush=True)
            return True
        if cmd == "/top_k" and arg:
            val = int(arg)
            if val < 0:
                raise ValueError("top_k must be >= 0")
            session.cfg.top_k = val
            session.backend.on_sampling_updated()
            print(f"[chat] top_k = {session.cfg.top_k}", flush=True)
            return True
        if cmd == "/rep" and arg:
            val = float(arg)
            if not math.isfinite(val) or val < 1.0:
                raise ValueError("repetition_penalty must be finite and >= 1.0")
            session.cfg.repetition_penalty = val
            session.backend.on_sampling_updated()
            print(f"[chat] repetition_penalty = {session.cfg.repetition_penalty}", flush=True)
            return True
        if cmd == "/max_tokens" and arg:
            val = int(arg)
            if val < 1:
                raise ValueError("max_tokens must be >= 1")
            session.cfg.max_new_tokens = val
            print(f"[chat] max_new_tokens = {session.cfg.max_new_tokens}", flush=True)
            return True
    except ValueError as exc:
        print(f"[chat] Invalid numeric argument for {cmd}: {exc}", flush=True)
        return True

    print(
        f"[chat] Unknown or malformed command '{line}'. Type /help for usage.",
        flush=True,
    )
    return True


# --------------------------------------------------------------------------- #
# Concrete Backend-Backed Sessions & Registry Factory                         #
# --------------------------------------------------------------------------- #


class LitenpuOrtChatSession(BaseChatSession):
    """Pure-`onnxruntime` multi-turn chat session (lazily loads only `backend.ort`)."""

    def __init__(
        self,
        bundle_dir: Path | str,
        plugin_so: Path | str | None = None,
        uri: str = "npu://",
        *,
        config: ChatConfig | None = None,
        intra_op_num_threads: int | None = None,
        inter_op_num_threads: int | None = None,
        allow_spinning: bool | None = None,
        cpu_affinity: str | Sequence[int] | None = None,
        ort_exec_options: OrtExecutionOptions | None = None,
        merge_pending_token: bool | None = None,
        hw_dir: Path | str | None = None,
        enable_ort_profile: bool = False,
        ort_profile_dir: Path | str | None = None,
        use_host_iobinding: bool = False,
        execution_provider: str = "custom_op",
        ep_plugin_so: Path | str | None = None,
        engine_mask: int | str | None = None,
        fallback_policy: str | None = None,
    ) -> None:
        cfg = config if config is not None else ChatConfig()
        if config is None and merge_pending_token is not None:
            cfg.merge_pending_token = bool(merge_pending_token)
        backend_cls = get_multiturn_backend_class("ort")
        backend = backend_cls(
            Path(bundle_dir),
            Path(plugin_so) if plugin_so is not None else None,
            uri,
            cfg,
            intra_op_num_threads=intra_op_num_threads,
            inter_op_num_threads=inter_op_num_threads,
            allow_spinning=allow_spinning,
            cpu_affinity=cpu_affinity,
            ort_exec_options=ort_exec_options,
            merge_pending_token=merge_pending_token,
            hw_dir=Path(hw_dir) if hw_dir is not None else None,
            enable_ort_profile=enable_ort_profile,
            ort_profile_dir=Path(ort_profile_dir) if ort_profile_dir is not None else None,
            use_host_iobinding=use_host_iobinding,
            execution_provider=execution_provider,
            ep_plugin_so=Path(ep_plugin_so) if ep_plugin_so is not None else None,
            engine_mask=engine_mask,
            fallback_policy=fallback_policy,
        )
        super().__init__(
            bundle_dir,
            plugin_so,
            uri,
            engine="ort",
            backend=backend,
            config=cfg,
            hw_dir=hw_dir,
        )


class LitenpuGenaiChatSession(BaseChatSession):
    """`onnxruntime-genai` multi-turn chat session (lazily loads only `backend.genai`)."""

    def __init__(
        self,
        bundle_dir: Path | str,
        plugin_so: Path | str,
        uri: str = "npu://",
        *,
        config: ChatConfig | None = None,
        hw_dir: Path | str | None = None,
    ) -> None:
        cfg = config if config is not None else ChatConfig()
        backend_cls = get_multiturn_backend_class("genai")
        backend = backend_cls(
            Path(bundle_dir),
            Path(plugin_so),
            uri,
            cfg,
            hw_dir=Path(hw_dir) if hw_dir is not None else None,
        )
        super().__init__(
            bundle_dir,
            plugin_so,
            uri,
            engine="genai",
            backend=backend,
            config=cfg,
            hw_dir=hw_dir,
        )


def create_chat_session(
    backend: str = "ort",
    *,
    bundle_dir: Path | str,
    plugin_so: Path | str | None = None,
    uri: str = "npu://",
    config: ChatConfig | None = None,
    hw_dir: Path | str | None = None,
    **backend_kwargs: Any,
) -> BaseChatSession:
    """Create a multi-turn chat session for any registered LLM backend."""
    spec = get_backend_spec(backend)
    if spec.name == "ort":
        return LitenpuOrtChatSession(
            bundle_dir,
            plugin_so,
            uri,
            config=config,
            hw_dir=hw_dir,
            **backend_kwargs,
        )
    if spec.name == "genai":
        if plugin_so is None:
            raise ValueError("plugin_so is required for the 'genai' backend.")
        return LitenpuGenaiChatSession(
            bundle_dir,
            plugin_so,
            uri,
            config=config,
            hw_dir=hw_dir,
        )
    cfg = config if config is not None else ChatConfig()
    be = create_multiturn_backend(
        spec.name,
        Path(bundle_dir),
        Path(plugin_so) if plugin_so is not None else None,
        uri,
        cfg,
        **backend_kwargs,
    )
    return BaseChatSession(
        bundle_dir,
        plugin_so,
        uri,
        engine=spec.name,
        backend=be,
        config=cfg,
        hw_dir=hw_dir,
    )


__all__ = [
    "BaseChatSession",
    "ChatConfig",
    "ChatImageRecord",
    "ChatTurnRecord",
    "DEFAULT_SYSTEM_PROMPT",
    "EFFORT_TEMPLATE_UNSUPPORTED_HINT",
    "EFFORT_UNSUPPORTED_HINT",
    "HELP_TEXT",
    "IMAGE_CONTENT_PLACEHOLDER",
    "LitenpuGenaiChatSession",
    "LitenpuOrtChatSession",
    "OrtExecutionOptions",
    "THINKING_UNSUPPORTED_HINT",
    "ThinkingStreamFilter",
    "clean_prefix_token_count",
    "create_chat_session",
    "handle_chat_command",
    "image_unsupported_hint",
    "normalize_reasoning_effort",
    "parse_cpu_affinity_spec",
    "parse_ort_spin_flag",
    "prefix_opens_thinking",
    "print_turn_metrics",
    "split_thinking_content",
    "stream_holdback_chars",
    "trim_stop_strings",
]
