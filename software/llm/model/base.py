#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Base contracts for LLM model adapters, vision adapters, and prompt rendering.

Pure stdlib module (zero imports of `cv2`, `onnxruntime`, `onnxruntime_genai`,
`fastapi`, `uvicorn`, or legacy flat `software/llm/*.py` modules).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

from litenpu.software.llm.model.config import LlmModelConfig, SPECIAL_STOP_TOKENS


# --------------------------------------------------------------------------- #
# Shared Prompt / Thinking / Effort Protocol Constants                        #
# --------------------------------------------------------------------------- #

DEFAULT_SYSTEM_PROMPT = "You are a helpful, concise assistant."

THINKING_PREFIX_MODE_OPEN_ON_TRUE = "open_on_true"
THINKING_PREFIX_MODE_CLOSED_ON_FALSE = "closed_on_false"

# The Jinja-free manual formatter cannot render a template's native
# `reasoning_effort` variable placement/semantics. Keep this False until a
# genuine template-native renderer exists; template scans only report
# `template_mentions_reasoning_effort` and never synthesize directives.
NATIVE_REASONING_EFFORT_RENDERING_SUPPORTED = False

EMPTY_CLOSED_THINK_BLOCK = "<think>\n\n</think>\n\n"

IMAGE_CONTENT_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"

VALID_REASONING_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "off")

THINKING_UNSUPPORTED_HINT = (
    "[chat] 当前模型不支持 thinking 控制 (unsupported): "
    "tokenizer chat_template 未检测到 enable_thinking/<think>。"
)
EFFORT_UNSUPPORTED_HINT = (
    "[chat] 当前模型不支持 effort 控制 (unsupported): "
    "tokenizer chat_template 未检测到 reasoning_effort 变量。"
)
EFFORT_TEMPLATE_UNSUPPORTED_HINT = (
    "[chat] chat_template 声明了 reasoning_effort 变量，但手动模板渲染器未实现"
    "该变量的原生模板渲染 (unsupported: native template reasoning_effort rendering "
    "not implemented); reasoning_effort 状态保持不变。"
)

_JINJA_BLOCK_RE = re.compile(r"\{\{.*?\}\}|\{%.*?%\}", re.DOTALL)
_JINJA_STRING_RE = re.compile(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"")
_JINJA_EFFORT_IDENT_RE = re.compile(r"\b(?:reasoning_)?effort\b")
_JINJA_IF_RE = re.compile(r"\{%-?\s*if\b(?P<cond>.*?)-?%\}", re.DOTALL)


# --------------------------------------------------------------------------- #
# Shared Pure Helpers (Template Inspection, Effort, Thinking, Image Parts)    #
# --------------------------------------------------------------------------- #

def normalize_reasoning_effort(value: str | None) -> str | None:
    """Normalize `/effort` values to `low|medium|high` or `None` (off/unset)."""
    if value is None:
        return None
    val = str(value).strip().lower()
    if val in ("", "off"):
        return None
    if val not in ("low", "medium", "high"):
        raise ValueError(
            f"reasoning_effort must be one of low, medium, high, off (got {value!r})"
        )
    return val


def validate_num_images(num_images: int) -> int:
    n_img = int(num_images)
    if n_img < 0:
        raise ValueError(f"num_images must be >= 0, got {num_images}.")
    return n_img


def prefix_opens_thinking(prefix: str) -> bool:
    """Return True if an assistant generation prefix leaves `<think>` open."""
    return prefix.rfind("<think>") > prefix.rfind("</think>")


def split_thinking_content(
    text: str,
    *,
    prefix_open: bool = False,
) -> tuple[str, str, bool]:
    """Split `<think>...</think>` reasoning from final assistant answer text.

    Returns `(reasoning, answer, had_think)`. Matches `chat_common.split_thinking_content`.
    """
    if not text:
        return "", text, False
    open_pos = text.find("<think>")
    close_pos = text.find("</think>")
    if open_pos >= 0:
        if close_pos > open_pos:
            reasoning = text[open_pos + len("<think>") : close_pos]
            answer = text[close_pos + len("</think>") :]
            return reasoning.strip(), answer.strip(), True
        reasoning = text[open_pos + len("<think>") :]
        return reasoning.strip(), "", True
    if close_pos >= 0:
        reasoning = text[:close_pos]
        answer = text[close_pos + len("</think>") :]
        return reasoning.strip(), answer.strip(), True
    if prefix_open:
        return text.strip(), "", True
    return "", text, False


def extract_chat_template_text(
    tokenizer_config: Mapping[str, Any] | None = None,
    tokenizer_chat_template: str | None = None,
) -> str:
    """Extract normalized `chat_template` Jinja text from config or explicit string."""
    if tokenizer_chat_template is not None:
        return str(tokenizer_chat_template)
    if not isinstance(tokenizer_config, Mapping):
        return ""
    raw = tokenizer_config.get("chat_template", "")
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, Mapping):
                parts.append(str(item.get("template", item.get("chat_template", ""))))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(raw, Mapping):
        return str(raw.get("template", raw.get("chat_template", "")))
    return str(raw or "")


def template_supports_thinking(tpl: str) -> bool:
    return bool(re.search(r"\benable_thinking\b", tpl) or "<think>" in tpl)


def template_thinking_prefix_mode(tpl: str) -> str:
    """Detect thinking assistant-prefix polarity from `enable_thinking` branches."""
    for match in _JINJA_IF_RE.finditer(tpl):
        cond = match.group("cond")
        if not re.search(r"\benable_thinking\b", cond):
            continue
        if (
            re.search(
                r"\benable_thinking\b\s*(?:is\s+false|==\s*false|!=\s*true|is\s+not\s+true)\b",
                cond,
            )
            or re.search(r"\bnot\s+enable_thinking\b", cond)
        ):
            return THINKING_PREFIX_MODE_CLOSED_ON_FALSE
        if re.search(
            r"\benable_thinking\b\s*(?:is\s+true|==\s*true|!=\s*false|is\s+not\s+false)\b",
            cond,
        ):
            return THINKING_PREFIX_MODE_OPEN_ON_TRUE
        cleaned = re.sub(r"\benable_thinking\s+is\s+(?:defined|undefined)\b", " ", cond)
        if re.search(r"\benable_thinking\b", cleaned):
            return THINKING_PREFIX_MODE_OPEN_ON_TRUE
    return THINKING_PREFIX_MODE_OPEN_ON_TRUE


def template_mentions_reasoning_effort(tpl: str) -> bool:
    """Detect a Jinja `reasoning_effort`/`effort` variable conservatively."""
    for block in _JINJA_BLOCK_RE.findall(tpl):
        cleaned = _JINJA_STRING_RE.sub(" ", block)
        if _JINJA_EFFORT_IDENT_RE.search(cleaned):
            return True
    return False


def extract_message_content(
    content: Any,
    *,
    image_placeholder: str = IMAGE_CONTENT_PLACEHOLDER,
) -> tuple[str, int]:
    """Flatten OpenAI-style string or multi-part message content into `(text, num_images)`."""
    if content is None:
        return "", 0
    if isinstance(content, str):
        return content, 0
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        chunks: list[str] = []
        image_count = 0
        for part in content:
            if isinstance(part, str):
                chunks.append(part)
                continue
            if not isinstance(part, Mapping):
                chunks.append(str(part))
                continue
            ptype = str(part.get("type", "")).strip().lower()
            if ptype in ("text", "input_text", "output_text"):
                chunks.append(str(part.get("text", "")))
            elif ptype in ("image_url", "image", "input_image"):
                chunks.append(image_placeholder)
                image_count += 1
            elif "text" in part and part.get("text") is not None:
                chunks.append(str(part["text"]))
        return "".join(chunks), image_count
    return str(content), 0


def _lookup_token_id(tokenizer: Any, token_str: str) -> int | None:
    if tokenizer is None or not token_str or "\n" in token_str or " " in token_str:
        return None
    for attr in ("token_to_id", "to_token_id", "convert_tokens_to_ids"):
        fn = getattr(tokenizer, attr, None)
        if not callable(fn):
            continue
        try:
            tid = fn(token_str)
        except Exception:
            continue
        if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0:
            return int(tid)
    return None


@dataclass(frozen=True)
class EffortSupport:
    """Truthful reasoning-effort capability metadata."""

    supported: bool = False
    template_mentions_effort: bool = False
    valid_levels: tuple[str, ...] = VALID_REASONING_EFFORTS


@dataclass(frozen=True)
class TemplateSpec:
    """Compact summary of a model adapter's chat-template contract."""

    name: str
    family: str
    turn_end_token: str | None
    stop_strings: tuple[str, ...]
    supports_thinking: bool = False
    supports_reasoning_effort: bool = False
    template_mentions_reasoning_effort: bool = False
    thinking_prefix_mode: str = THINKING_PREFIX_MODE_OPEN_ON_TRUE
    template_owns_special_tokens: bool = False


# --------------------------------------------------------------------------- #
# Base Vision Adapter                                                         #
# --------------------------------------------------------------------------- #

class BaseVisionAdapter(ABC):
    """Abstract multimodal vision adapter owned by a `BaseModelAdapter`."""

    name: str = "base_vision"

    def __enter__(self) -> BaseVisionAdapter:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @abstractmethod
    def supports_bundle(
        self,
        bundle_dir: Path,
        *,
        manifest: Mapping[str, Any] | None = None,
    ) -> bool:
        """Return True if `bundle_dir` contains valid vision artifacts for this adapter."""

    @abstractmethod
    def resolve_artifacts(
        self,
        bundle_dir: Path,
        *,
        manifest: Mapping[str, Any] | None = None,
    ) -> Any:
        """Locate vision encoder, processor config, embed sidecar, and special token IDs."""

    @abstractmethod
    def format_image_placeholder(self, num_tokens: int = 1) -> str:
        """Return the chat-template placeholder string for `num_tokens` image tokens."""

    @abstractmethod
    def encode_image(
        self,
        image: Any,
        *,
        bundle_dir: Path,
        manifest: Mapping[str, Any] | None = None,
        max_pixels: int | None = None,
    ) -> Any:
        """Preprocess and encode a single image into visual embeddings."""

    @abstractmethod
    def prepare_inputs_embeds(
        self,
        token_ids: Sequence[int],
        images: Sequence[Any],
        *,
        embed_fn: Callable[[Sequence[int]], Any],
        bundle_dir: Path,
        manifest: Mapping[str, Any] | None = None,
        max_pixels: int | None = None,
    ) -> Any:
        """Expand image placeholders, build multimodal positions, and merge embeddings."""

    @abstractmethod
    def close(self) -> None:
        """Release any lazily loaded vision encoder sessions and caches."""


# --------------------------------------------------------------------------- #
# Base Model Adapter                                                          #
# --------------------------------------------------------------------------- #

class BaseModelAdapter(ABC):
    """Abstract model-family adapter encapsulating chat templates, stop rules, and vision."""

    name: str = "base"
    family: str = "plain"
    aliases: tuple[str, ...] = ()
    model_types: tuple[str, ...] = ()
    architectures: tuple[str, ...] = ()
    supports_thinking: bool = False
    default_thinking: bool = False
    stop_strings: tuple[str, ...] = ()
    extra_stop_tokens: tuple[str, ...] = ()

    # Additional template metadata preserving 100% `chat_common.py` fidelity.
    turn_end_token: str | None = None
    template_owns_special_tokens: bool = False
    thinking_prefix_mode: str = THINKING_PREFIX_MODE_OPEN_ON_TRUE
    supports_reasoning_effort: bool = False
    supports_image_placeholders: bool = False
    assistant_turn_close: str = ""
    user_turn_prefix: str = ""

    def __init__(
        self,
        *,
        model_config: LlmModelConfig | None = None,
        tokenizer_config: Mapping[str, Any] | None = None,
        vision_adapter: BaseVisionAdapter | None = None,
    ) -> None:
        self.model_config: LlmModelConfig | None = model_config
        self.tokenizer_config: dict[str, Any] | None = (
            dict(tokenizer_config) if isinstance(tokenizer_config, Mapping) else None
        )
        self.vision_adapter: BaseVisionAdapter | None = vision_adapter
        tpl = extract_chat_template_text(self.tokenizer_config)
        self.template_mentions_reasoning_effort: bool = (
            template_mentions_reasoning_effort(tpl) if tpl else False
        )
        self.thinking_prefix_mode: str = type(self).thinking_prefix_mode
        if tpl and template_supports_thinking(tpl) and self.family == "chatml":
            self.thinking_prefix_mode = template_thinking_prefix_mode(tpl)

    @property
    def effort_support(self) -> EffortSupport:
        return EffortSupport(
            supported=bool(
                self.supports_reasoning_effort
                and NATIVE_REASONING_EFFORT_RENDERING_SUPPORTED
            ),
            template_mentions_effort=bool(self.template_mentions_reasoning_effort),
        )

    @property
    def template_spec(self) -> TemplateSpec:
        return TemplateSpec(
            name=self.name,
            family=self.family,
            turn_end_token=self.turn_end_token,
            stop_strings=self.stop_strings,
            supports_thinking=bool(self.supports_thinking),
            supports_reasoning_effort=bool(self.effort_support.supported),
            template_mentions_reasoning_effort=bool(self.template_mentions_reasoning_effort),
            thinking_prefix_mode=self.thinking_prefix_mode,
            template_owns_special_tokens=bool(self.template_owns_special_tokens),
        )

    @classmethod
    def _config_match_score(cls, model_config: LlmModelConfig | None) -> int:
        if model_config is None:
            return 0
        mt = (model_config.model_type or "").strip().lower()
        tmt = (model_config.text_model_type or "").strip().lower()
        type_hit = bool(cls.model_types) and (mt in cls.model_types or tmt in cls.model_types)
        arch_hit = bool(cls.architectures) and any(
            arch in cls.architectures for arch in (model_config.architectures or ())
        )
        if type_hit and arch_hit:
            return 70
        if type_hit:
            return 60
        if arch_hit:
            return 50
        return 0

    @classmethod
    @abstractmethod
    def matches(
        cls,
        model_config: LlmModelConfig | None = None,
        tokenizer_config: Mapping[str, Any] | None = None,
        tokenizer_chat_template: str | None = None,
    ) -> int:
        """Return match priority score (>0 on match, 0 otherwise)."""

    def _image_placeholder(self) -> str:
        if self.vision_adapter is not None:
            return self.vision_adapter.format_image_placeholder(1)
        return IMAGE_CONTENT_PLACEHOLDER

    def _check_images_allowed(self, num_images: int) -> int:
        n_img = validate_num_images(num_images)
        if n_img > 0 and not self.supports_image_placeholders:
            raise ValueError(
                f"Image content placeholders require a chatml chat template; "
                f"got family '{self.family}'."
            )
        return n_img

    def resolve_thinking(self, requested: bool | None) -> bool:
        """Resolve effective thinking mode against adapter capabilities."""
        if not self.supports_thinking:
            return False
        if requested is None:
            return bool(self.default_thinking)
        return bool(requested)

    def format_effort_system_note(self, effort: str | None = "off") -> str | None:
        """Validate `effort` and return an optional system note.

        Matches `chat_common.py`: validates effort level (`low|medium|high|off|None`,
        raising `ValueError` otherwise) and returns `None` because synthetic effort
        directives are never injected.
        """
        normalize_reasoning_effort(effort)
        return None

    def effort_unsupported_hint(self) -> str:
        """Return the truthful unsupported-effort hint matching `chat_common.py`."""
        if self.template_mentions_reasoning_effort:
            return EFFORT_TEMPLATE_UNSUPPORTED_HINT
        return EFFORT_UNSUPPORTED_HINT

    def resolve_capability_settings(
        self,
        *,
        thinking: bool | None = None,
        effort: str | None = None,
    ) -> tuple[bool, str | None, list[str]]:
        """Resolve requested thinking/effort flags against adapter capabilities."""
        hints: list[str] = []
        eff_thinking = False
        if thinking is not None and bool(thinking):
            if self.supports_thinking:
                eff_thinking = True
            else:
                hints.append(THINKING_UNSUPPORTED_HINT)
        eff_effort: str | None = None
        if effort is not None:
            norm = normalize_reasoning_effort(effort)
            if norm is not None:
                if self.effort_support.supported:
                    eff_effort = norm
                else:
                    hints.append(self.effort_unsupported_hint())
        return eff_thinking, eff_effort, hints

    @abstractmethod
    def format_assistant_prefix(
        self,
        *,
        enable_thinking: bool | None = None,
        effort: str | None = "off",
    ) -> str:
        """Return the assistant generation prefix string."""

    @abstractmethod
    def render_first_turn(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        enable_thinking: bool | None = None,
        effort: str | None = "off",
        num_images: int = 0,
    ) -> str:
        """Render Turn 1 prompt from position 0 (KV-cache start)."""

    @abstractmethod
    def render_next_turn(
        self,
        user_prompt: str,
        *,
        prev_closed: bool = False,
        enable_thinking: bool | None = None,
        effort: str | None = "off",
        num_images: int = 0,
    ) -> str:
        """Render incremental Turn N>1 delta appended to an active KV-cache."""

    def render_turn_delta(
        self,
        user_prompt: str,
        *,
        is_first_turn: bool = False,
        system_prompt: str = "",
        prev_closed: bool = False,
        enable_thinking: bool | None = None,
        effort: str | None = "off",
        num_images: int = 0,
    ) -> str:
        """Unified incremental delta entry point for `ChatSession`."""
        if is_first_turn:
            return self.render_first_turn(
                system_prompt,
                user_prompt,
                enable_thinking=enable_thinking,
                effort=effort,
                num_images=num_images,
            )
        return self.render_next_turn(
            user_prompt,
            prev_closed=prev_closed,
            enable_thinking=enable_thinking,
            effort=effort,
            num_images=num_images,
        )

    def _format_history_assistant_content(self, text: str) -> str:
        return text

    def render_full_history(
        self,
        system_prompt: str,
        completed_turns: Sequence[tuple[str, str]],
        next_user: str | None = None,
        *,
        enable_thinking: bool | None = None,
        effort: str | None = "off",
        turn_thinking: Sequence[bool] | None = None,
        next_thinking: bool | None = None,
        turn_image_counts: Sequence[int] | None = None,
        next_image_count: int = 0,
    ) -> str:
        """Render `[system + completed_turns (+ optional next_user)]` from position 0."""
        self.format_effort_system_note(effort)
        if turn_thinking is not None and len(turn_thinking) != len(completed_turns):
            raise ValueError("turn_thinking must match completed_turns length")
        if turn_image_counts is not None and len(turn_image_counts) != len(completed_turns):
            raise ValueError("turn_image_counts must match completed_turns length")
        base_thinking = self.resolve_thinking(enable_thinking)
        nxt_thinking = base_thinking if next_thinking is None else bool(next_thinking)
        nxt_images = validate_num_images(next_image_count)

        def _turn_th(idx: int) -> bool:
            if turn_thinking is None:
                return base_thinking
            return bool(turn_thinking[idx])

        def _turn_imgs(idx: int) -> int:
            if turn_image_counts is None:
                return 0
            return validate_num_images(turn_image_counts[idx])

        if not completed_turns:
            if next_user is None:
                return ""
            return self.render_first_turn(
                system_prompt,
                next_user,
                enable_thinking=nxt_thinking,
                effort=effort,
                num_images=nxt_images,
            )
        u0, a0 = completed_turns[0]
        parts = [
            self.render_first_turn(
                system_prompt,
                u0,
                enable_thinking=_turn_th(0),
                effort=effort,
                num_images=_turn_imgs(0),
            ),
            self._format_history_assistant_content(a0),
        ]
        for idx, (u, a) in enumerate(completed_turns[1:], start=1):
            parts.append(
                self.render_next_turn(
                    u,
                    prev_closed=False,
                    enable_thinking=_turn_th(idx),
                    effort=effort,
                    num_images=_turn_imgs(idx),
                )
            )
            parts.append(self._format_history_assistant_content(a))
        if next_user is not None:
            parts.append(
                self.render_next_turn(
                    next_user,
                    prev_closed=False,
                    enable_thinking=nxt_thinking,
                    effort=effort,
                    num_images=nxt_images,
                )
            )
        return "".join(parts)

    def render_single_turn(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        enable_thinking: bool | None = None,
        effort: str = "off",
        num_images: int = 0,
    ) -> str:
        """Render a single-turn user prompt (with optional `system_prompt`)."""
        self.format_effort_system_note(effort)
        n_img = self._check_images_allowed(num_images)
        if system_prompt is not None:
            return self.render_first_turn(
                system_prompt,
                prompt,
                enable_thinking=enable_thinking,
                effort=effort,
                num_images=n_img,
            )
        user_content: Any = (
            (self._image_placeholder() * n_img) + prompt if n_img > 0 else prompt
        )
        return self.render_messages(
            [{"role": "user", "content": user_content}],
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            effort=effort,
        )

    @abstractmethod
    def render_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
        effort: str = "off",
    ) -> str:
        """Render an OpenAI-style `messages` sequence (supporting multi-part content)."""

    def stop_token_ids(self, tokenizer: Any) -> set[int]:
        """Collect EOS and template-specific stop token IDs for `tokenizer`."""
        ids: set[int] = set()
        if self.model_config is not None:
            for tid in self.model_config.eos_token_ids:
                if int(tid) >= 0:
                    ids.add(int(tid))
        if tokenizer is not None:
            raw_eos_list = getattr(tokenizer, "eos_token_ids", None)
            if isinstance(raw_eos_list, (list, tuple, set)):
                for tid in raw_eos_list:
                    if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0:
                        ids.add(int(tid))
            raw_eos = getattr(tokenizer, "eos_token_id", None)
            if isinstance(raw_eos, int) and not isinstance(raw_eos, bool) and raw_eos >= 0:
                ids.add(int(raw_eos))
            elif isinstance(raw_eos, (list, tuple, set)):
                for tid in raw_eos:
                    if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0:
                        ids.add(int(tid))

        candidates: list[str] = []
        if self.turn_end_token:
            candidates.append(self.turn_end_token)
        candidates.extend(self.extra_stop_tokens)
        candidates.extend(self.stop_strings)
        candidates.extend(SPECIAL_STOP_TOKENS)
        for tok in candidates:
            tid = _lookup_token_id(tokenizer, tok)
            if tid is not None:
                ids.add(tid)
        return ids

    def supports_vision(self, bundle_dir: Path | None = None) -> bool:
        """Return True if this adapter supports vision input (optionally checking `bundle_dir`)."""
        if self.vision_adapter is None:
            return False
        if bundle_dir is not None:
            return bool(self.vision_adapter.supports_bundle(Path(bundle_dir)))
        if self.model_config is None:
            return True
        return bool(
            self.model_config.vision_config is not None
            or self.model_config.image_token_id is not None
        )

    def describe(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this adapter and its capabilities."""
        return {
            "name": self.name,
            "family": self.family,
            "aliases": list(self.aliases),
            "model_types": list(self.model_types),
            "architectures": list(self.architectures),
            "supports_thinking": bool(self.supports_thinking),
            "default_thinking": bool(self.default_thinking),
            "thinking_prefix_mode": self.thinking_prefix_mode,
            "supports_reasoning_effort": bool(self.effort_support.supported),
            "template_mentions_reasoning_effort": bool(self.template_mentions_reasoning_effort),
            "template_owns_special_tokens": bool(self.template_owns_special_tokens),
            "turn_end_token": self.turn_end_token,
            "stop_strings": list(self.stop_strings),
            "extra_stop_tokens": list(self.extra_stop_tokens),
            "supports_vision": self.vision_adapter is not None,
            "vision_adapter": self.vision_adapter.name if self.vision_adapter is not None else None,
            "model_type": self.model_config.model_type if self.model_config is not None else None,
            "text_model_type": (
                self.model_config.text_model_type if self.model_config is not None else None
            ),
        }

    def close(self) -> None:
        """Release any resources held by an attached vision adapter."""
        if self.vision_adapter is not None:
            self.vision_adapter.close()
