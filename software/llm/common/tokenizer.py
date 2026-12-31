#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Tokenizer loading, chat-template formatting, EOS resolution, and UTF-8 stream decode.

Self-contained module under `software/llm/common/`:
  * Imports ONLY Python standard library + `.streaming` at module import time.
  * Lazily imports `tokenizers` inside `load_hf_tokenizer()` so metadata /
    chat-template inspection works without `tokenizers`, `numpy`, `onnx`, or
    `onnxruntime`.
"""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .streaming import compute_utf8_safe_delta, prefix_opens_thinking


DEFAULT_SYSTEM_PROMPT = "You are a helpful, concise assistant."

SPECIAL_STOP_TOKENS: tuple[str, ...] = (
    "<|im_end|>",
    "<|eot_id|>",
    "<|end_of_text|>",
    "<|endoftext|>",
    "</s>",
)

# Assistant generation-prefix polarity modes for thinking-capable chatml
# templates (detected from the template's `enable_thinking` branch).
THINKING_PREFIX_MODE_OPEN_ON_TRUE = "open_on_true"
THINKING_PREFIX_MODE_CLOSED_ON_FALSE = "closed_on_false"

# Manual Jinja-free formatter does not render native `reasoning_effort`.
NATIVE_REASONING_EFFORT_RENDERING_SUPPORTED = False

_EMPTY_CLOSED_THINK_BLOCK = "<think>\n\n</think>\n\n"

# Per-image content placeholder emitted by Qwen3.5's chat template.
IMAGE_CONTENT_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"

_VALID_REASONING_EFFORTS = ("low", "medium", "high", "off")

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


def image_unsupported_hint(reason: str | None = None) -> str:
    """Return a truthful `/image` hint for backends/bundles without image input."""
    detail = f": {reason}" if reason else ""
    return (
        "[chat] 当前模型不支持图像输入 (unsupported)"
        f"{detail}。图像输入需要带 vision_encoder_model 的 Qwen3.5 vision bundle、"
        "chatml 模板和 pure-ORT 后端；pending images 未改变。"
    )


def _validate_num_images(num_images: int) -> int:
    n_img = int(num_images)
    if n_img < 0:
        raise ValueError(f"num_images must be >= 0, got {num_images}.")
    return n_img


def _image_content_prefix(num_images: int, user: str) -> str:
    n_img = _validate_num_images(num_images)
    return (IMAGE_CONTENT_PLACEHOLDER * n_img) + user if n_img > 0 else user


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


@dataclass(frozen=True)
class ChatTemplateSpec:
    """Engine-neutral chat template specification detected from `tokenizer_config.json`."""

    family: str
    turn_end_token: str | None
    stop_strings: tuple[str, ...]
    supports_thinking: bool = False
    supports_reasoning_effort: bool = False
    template_mentions_reasoning_effort: bool = False
    thinking_prefix_mode: str = THINKING_PREFIX_MODE_OPEN_ON_TRUE
    template_owns_special_tokens: bool = False

    def format_assistant_prefix(
        self,
        *,
        thinking: bool = False,
        effort: str | None = None,
    ) -> str:
        """Return the assistant generation prefix for the template family."""
        if effort is not None:
            normalize_reasoning_effort(effort)
        if self.family == "chatml":
            prefix = "<|im_start|>assistant\n"
            if not self.supports_thinking:
                return prefix
            if self.thinking_prefix_mode == THINKING_PREFIX_MODE_CLOSED_ON_FALSE:
                return prefix if thinking else prefix + _EMPTY_CLOSED_THINK_BLOCK
            return prefix + ("<think>\n" if thinking else _EMPTY_CLOSED_THINK_BLOCK)
        if self.family == "llama3":
            return "<|start_header_id|>assistant<|end_header_id|>\n\n"
        if self.family == "zephyr":
            return "<|assistant|>\n"
        if self.family == "deepseek":
            return "<｜Assistant｜>"
        if self.family == "gemma":
            return "<start_of_turn>model\n"
        return "Assistant: "

    def format_first_turn(
        self,
        system: str,
        user: str,
        *,
        thinking: bool = False,
        effort: str | None = None,
        num_images: int = 0,
    ) -> str:
        if effort is not None:
            normalize_reasoning_effort(effort)
        n_img = _validate_num_images(num_images)
        if n_img > 0 and self.family != "chatml":
            raise ValueError(
                f"Image content placeholders require a chatml chat template; "
                f"got family '{self.family}'."
            )
        if self.family == "chatml":
            user_content = _image_content_prefix(n_img, user)
            return (
                f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{user_content}<|im_end|>\n"
                + self.format_assistant_prefix(thinking=thinking)
            )
        if self.family == "llama3":
            return (
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                f"{system}<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
                "<|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        if self.family == "zephyr":
            return f"<|system|>\n{system}</s>\n<|user|>\n{user}</s>\n<|assistant|>\n"
        if self.family == "deepseek":
            return f"<｜begin▁of▁sentence｜>{system}<｜User｜>{user}<｜Assistant｜>"
        if self.family == "gemma":
            first_user_prefix = f"{system}\n\n" if system else ""
            return (
                f"<bos><start_of_turn>user\n{first_user_prefix}{user.strip()}"
                "<end_of_turn>\n<start_of_turn>model\n"
            )
        return f"System: {system}\n\nUser: {user}\nAssistant: "

    def format_next_turn(
        self,
        user: str,
        *,
        prev_closed: bool,
        thinking: bool = False,
        effort: str | None = None,
        num_images: int = 0,
    ) -> str:
        if effort is not None:
            normalize_reasoning_effort(effort)
        n_img = _validate_num_images(num_images)
        if n_img > 0 and self.family != "chatml":
            raise ValueError(
                f"Image content placeholders require a chatml chat template; "
                f"got family '{self.family}'."
            )
        if self.family == "chatml":
            user_content = _image_content_prefix(n_img, user)
            prefix = "\n" if prev_closed else "<|im_end|>\n"
            return (
                f"{prefix}<|im_start|>user\n{user_content}<|im_end|>\n"
                + self.format_assistant_prefix(thinking=thinking)
            )
        if self.family == "llama3":
            prefix = "" if prev_closed else "<|eot_id|>"
            return (
                f"{prefix}<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
                "<|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        if self.family == "zephyr":
            prefix = "\n" if prev_closed else "</s>\n"
            return f"{prefix}<|user|>\n{user}</s>\n<|assistant|>\n"
        if self.family == "deepseek":
            prefix = "" if prev_closed else "<｜end▁of▁sentence｜>"
            return f"{prefix}<｜User｜>{user}<｜Assistant｜>"
        if self.family == "gemma":
            prefix = "\n" if prev_closed else "<end_of_turn>\n"
            return (
                f"{prefix}<start_of_turn>user\n{user.strip()}"
                "<end_of_turn>\n<start_of_turn>model\n"
            )
        return f"\nUser: {user}\nAssistant: "

    def render_full_history(
        self,
        system: str,
        completed_turns: list[tuple[str, str]],
        next_user: str | None = None,
        *,
        thinking: bool = False,
        effort: str | None = None,
        turn_thinking: list[bool] | tuple[bool, ...] | None = None,
        next_thinking: bool | None = None,
        turn_image_counts: list[int] | tuple[int, ...] | None = None,
        next_image_count: int = 0,
    ) -> str:
        """Render `[system + completed_turns (+ optional next_user)]` from position 0."""
        if effort is not None:
            normalize_reasoning_effort(effort)
        if turn_thinking is not None and len(turn_thinking) != len(completed_turns):
            raise ValueError("turn_thinking must match completed_turns length")
        if turn_image_counts is not None and len(turn_image_counts) != len(completed_turns):
            raise ValueError("turn_image_counts must match completed_turns length")
        nxt_thinking = bool(thinking if next_thinking is None else next_thinking)
        nxt_images = _validate_num_images(next_image_count)

        def _turn_thinking(idx: int) -> bool:
            if turn_thinking is None:
                return bool(thinking)
            return bool(turn_thinking[idx])

        def _turn_images(idx: int) -> int:
            if turn_image_counts is None:
                return 0
            return _validate_num_images(turn_image_counts[idx])

        def _assistant_content(text: str) -> str:
            return text.strip() if self.family == "gemma" else text

        if not completed_turns:
            if next_user is None:
                return ""
            return self.format_first_turn(
                system, next_user, thinking=nxt_thinking, num_images=nxt_images
            )
        u0, a0 = completed_turns[0]
        parts = [
            self.format_first_turn(
                system,
                u0,
                thinking=_turn_thinking(0),
                num_images=_turn_images(0),
            ),
            _assistant_content(a0),
        ]
        for idx, (u, a) in enumerate(completed_turns[1:], start=1):
            parts.append(
                self.format_next_turn(
                    u,
                    prev_closed=False,
                    thinking=_turn_thinking(idx),
                    num_images=_turn_images(idx),
                )
            )
            parts.append(_assistant_content(a))
        if next_user is not None:
            parts.append(
                self.format_next_turn(
                    next_user,
                    prev_closed=False,
                    thinking=nxt_thinking,
                    num_images=nxt_images,
                )
            )
        return "".join(parts)


def supports_reasoning_effort_control(template: ChatTemplateSpec) -> bool:
    """Return whether the manual renderer can actually apply reasoning effort."""
    return bool(
        template.supports_reasoning_effort
        and NATIVE_REASONING_EFFORT_RENDERING_SUPPORTED
    )


def effort_unsupported_hint(template: ChatTemplateSpec) -> str:
    """Return the truthful `/effort` hint for the given template capabilities."""
    if template.template_mentions_reasoning_effort:
        return EFFORT_TEMPLATE_UNSUPPORTED_HINT
    return EFFORT_UNSUPPORTED_HINT


def resolve_capability_settings(
    template: ChatTemplateSpec,
    *,
    thinking: bool | None = None,
    effort: str | None = None,
) -> tuple[bool, str | None, list[str]]:
    """Resolve requested thinking/effort flags against template capabilities."""
    hints: list[str] = []
    eff_thinking = False
    if thinking is not None:
        if bool(thinking):
            if template.supports_thinking:
                eff_thinking = True
            else:
                hints.append(THINKING_UNSUPPORTED_HINT)
    eff_effort: str | None = None
    if effort is not None:
        norm = normalize_reasoning_effort(effort)
        if norm is not None:
            if supports_reasoning_effort_control(template):
                eff_effort = norm
            else:
                hints.append(effort_unsupported_hint(template))
    return eff_thinking, eff_effort, hints


def _chat_template_text(tc: Mapping[str, Any]) -> str:
    raw = tc.get("chat_template", "")
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, dict):
                parts.append(str(item.get("template", item.get("chat_template", ""))))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(raw, dict):
        return str(raw.get("template", raw.get("chat_template", "")))
    return str(raw or "")


def _template_supports_thinking(tpl: str) -> bool:
    return bool(re.search(r"\benable_thinking\b", tpl) or "<think>" in tpl)


def _template_thinking_prefix_mode(tpl: str) -> str:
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


def _template_mentions_reasoning_effort(tpl: str) -> bool:
    """Detect a Jinja `reasoning_effort`/`effort` variable conservatively."""
    for block in _JINJA_BLOCK_RE.findall(tpl):
        cleaned = _JINJA_STRING_RE.sub(" ", block)
        if _JINJA_EFFORT_IDENT_RE.search(cleaned):
            return True
    return False


def detect_chat_template(bundle_dir: Path | str) -> ChatTemplateSpec:
    """Detect the chat template family and capabilities from `bundle_dir/tokenizer_config.json`."""
    tc_path = Path(bundle_dir) / "tokenizer_config.json"
    tpl = ""
    if tc_path.is_file():
        tc = json.loads(tc_path.read_text(encoding="utf-8"))
        if isinstance(tc, dict):
            tpl = _chat_template_text(tc)
    thinking_detected = _template_supports_thinking(tpl)
    mentions_effort = _template_mentions_reasoning_effort(tpl)
    prefix_mode = (
        _template_thinking_prefix_mode(tpl)
        if thinking_detected
        else THINKING_PREFIX_MODE_OPEN_ON_TRUE
    )
    if "<|start_header_id|>" in tpl:
        return ChatTemplateSpec(
            family="llama3",
            turn_end_token="<|eot_id|>",
            stop_strings=("<|eot_id|>", "<|start_header_id|>"),
            supports_thinking=False,
            supports_reasoning_effort=False,
            template_mentions_reasoning_effort=mentions_effort,
        )
    if "<|im_start|>" in tpl:
        return ChatTemplateSpec(
            family="chatml",
            turn_end_token="<|im_end|>",
            stop_strings=("<|im_end|>", "<|im_start|>"),
            supports_thinking=thinking_detected,
            supports_reasoning_effort=False,
            template_mentions_reasoning_effort=mentions_effort,
            thinking_prefix_mode=prefix_mode,
        )
    if "<｜User｜>" in tpl and "<｜Assistant｜>" in tpl:
        return ChatTemplateSpec(
            family="deepseek",
            turn_end_token="<｜end▁of▁sentence｜>",
            stop_strings=("<｜end▁of▁sentence｜>", "<｜Assistant｜>", "<｜User｜>"),
            supports_thinking=False,
            supports_reasoning_effort=False,
            template_mentions_reasoning_effort=mentions_effort,
            template_owns_special_tokens=True,
        )
    if "<start_of_turn>" in tpl and "<end_of_turn>" in tpl:
        return ChatTemplateSpec(
            family="gemma",
            turn_end_token="<end_of_turn>",
            stop_strings=("<end_of_turn>", "<start_of_turn>"),
            supports_thinking=False,
            supports_reasoning_effort=False,
            template_mentions_reasoning_effort=mentions_effort,
            template_owns_special_tokens=True,
        )
    if "<|user|>" in tpl:
        return ChatTemplateSpec(
            family="zephyr",
            turn_end_token="</s>",
            stop_strings=("</s>", "<|user|>"),
            supports_thinking=False,
            supports_reasoning_effort=False,
            template_mentions_reasoning_effort=mentions_effort,
        )
    return ChatTemplateSpec(
        family="plain",
        turn_end_token="</s>",
        stop_strings=("\nUser:",),
        supports_thinking=False,
        supports_reasoning_effort=False,
        template_mentions_reasoning_effort=mentions_effort,
    )


def format_chat_prompt(
    prompt: str,
    bundle_dir: Path | str,
    raw_prompt: bool = False,
    *,
    thinking: bool = False,
    effort: str | None = None,
    num_images: int = 0,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """Format a single-turn chat prompt using the detected bundle `ChatTemplateSpec`."""
    n_img = int(num_images)
    if n_img < 0:
        raise ValueError(f"num_images must be >= 0, got {num_images}.")
    if raw_prompt:
        if n_img > 0:
            raise ValueError(
                "Raw prompts cannot be combined with image inputs; use chat formatting."
            )
        return prompt
    spec = detect_chat_template(Path(bundle_dir))
    if spec.family == "plain":
        if n_img > 0:
            raise ValueError(
                "Image prompt formatting requires a chatml chat template "
                "(Qwen3.5 multimodal); bundle template family is 'plain'."
            )
        return prompt
    user_content = prompt
    if n_img > 0:
        if spec.family != "chatml":
            raise ValueError(
                f"Image prompt formatting requires a chatml chat template; got family "
                f"'{spec.family}'."
            )
        user_content = (IMAGE_CONTENT_PLACEHOLDER * n_img) + prompt
    return spec.format_first_turn(
        system_prompt,
        user_content,
        thinking=thinking,
        effort=effort,
    )


# --------------------------------------------------------------------------- #
# HuggingFace Rust Tokenizer Loading, EOS Resolution & Incremental Decoding   #
# --------------------------------------------------------------------------- #


def load_hf_tokenizer(tokenizer_json: Path | str) -> Any:
    """Load a HuggingFace Rust `tokenizer.json` with a clear dependency error message."""
    try:
        from tokenizers import Tokenizer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Missing Python dependency 'tokenizers'; install via 'pip install tokenizers'."
        ) from exc

    tok = Tokenizer.from_file(str(tokenizer_json))
    if hasattr(tok, "compile") and not hasattr(tok, "encode"):
        tok = tok.compile()
    return tok


def encode_hf_ids(
    tok: Any,
    text: str,
    *,
    add_special_tokens: bool = True,
) -> list[int]:
    """Encode text with a HF tokenizer, optionally suppressing post-processor special tokens."""
    if add_special_tokens:
        return [int(x) for x in tok.encode(text).ids]
    try:
        enc = tok.encode(text, add_special_tokens=False)
    except TypeError:
        enc = tok.encode(text)
    return [int(x) for x in enc.ids]


def collect_eos_token_ids(
    tok: Any,
    config_eos_ids: Sequence[int] | int | None = None,
    *,
    extra_stop_tokens: Sequence[str] = SPECIAL_STOP_TOKENS,
) -> set[int]:
    """Merge config EOS IDs with vocabulary IDs of canonical stop tokens."""
    eos: set[int] = set()
    if isinstance(config_eos_ids, int):
        eos.add(int(config_eos_ids))
    elif config_eos_ids is not None:
        eos.update(int(x) for x in config_eos_ids)
    token_to_id = getattr(tok, "token_to_id", None)
    if callable(token_to_id):
        for special in extra_stop_tokens:
            tid = token_to_id(special)
            if tid is not None:
                eos.add(int(tid))
    return eos


class IncrementalTokenDecoder:
    """Incremental UTF-8-safe token stream decoder built on `LlmTokenizer.decode()`."""

    def __init__(
        self,
        decode_fn: Any,
        *,
        skip_special_tokens: bool = True,
    ) -> None:
        self._decode_fn = decode_fn
        self._skip_special_tokens = bool(skip_special_tokens)
        self._token_ids: list[int] = []
        self._emitted_len: int = 0
        self._full_text: str = ""

    @property
    def token_ids(self) -> list[int]:
        return list(self._token_ids)

    @property
    def full_text(self) -> str:
        return self._full_text

    def push(self, token_id: int) -> str:
        """Append one token ID and return any newly-complete UTF-8 text delta."""
        self._token_ids.append(int(token_id))
        self._full_text = str(
            self._decode_fn(self._token_ids, skip_special_tokens=self._skip_special_tokens)
        )
        delta, self._emitted_len = compute_utf8_safe_delta(
            self._emitted_len, self._full_text, final=False
        )
        return delta

    def flush(self) -> str:
        """Flush any remaining buffered text (including trailing replacement chars at EOS)."""
        if not self._token_ids:
            return ""
        self._full_text = str(
            self._decode_fn(self._token_ids, skip_special_tokens=self._skip_special_tokens)
        )
        delta, self._emitted_len = compute_utf8_safe_delta(
            self._emitted_len, self._full_text, final=True
        )
        return delta

    def reset(self) -> None:
        self._token_ids.clear()
        self._emitted_len = 0
        self._full_text = ""


class LlmTokenizer:
    """Unified engine-neutral LLM tokenizer wrapping HF `tokenizers` + `ChatTemplateSpec`."""

    def __init__(
        self,
        tok: Any,
        *,
        template: ChatTemplateSpec | None = None,
        eos_token_ids: Sequence[int] | AbstractSet[int] = (),
        bos_token_id: int | None = None,
        bundle_dir: Path | str | None = None,
    ) -> None:
        self._tok = tok
        self.bundle_dir: Path | None = Path(bundle_dir) if bundle_dir is not None else None
        if template is not None:
            self.template = template
        elif self.bundle_dir is not None:
            self.template = detect_chat_template(self.bundle_dir)
        else:
            self.template = ChatTemplateSpec("plain", "</s>", ("\nUser:",))
        self.eos_token_ids: frozenset[int] = frozenset(
            collect_eos_token_ids(self._tok, list(eos_token_ids))
        )
        self.bos_token_id: int | None = int(bos_token_id) if bos_token_id is not None else None

    @classmethod
    def from_file(
        cls,
        tokenizer_json: Path | str,
        *,
        template: ChatTemplateSpec | None = None,
        eos_token_ids: Sequence[int] | AbstractSet[int] = (),
        bos_token_id: int | None = None,
    ) -> LlmTokenizer:
        p = Path(tokenizer_json)
        tok = load_hf_tokenizer(p)
        return cls(
            tok,
            template=template,
            eos_token_ids=eos_token_ids,
            bos_token_id=bos_token_id,
            bundle_dir=p.parent,
        )

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: Path | str,
        *,
        llm_config: Mapping[str, Any] | None = None,
    ) -> LlmTokenizer:
        bdir = Path(bundle_dir)
        tok = load_hf_tokenizer(bdir / "tokenizer.json")
        template = detect_chat_template(bdir)
        cfg: Mapping[str, Any] = {}
        if isinstance(llm_config, Mapping):
            cfg = llm_config
        else:
            manifest_p = bdir / "llm_manifest.json"
            if manifest_p.is_file():
                try:
                    raw_m = json.loads(manifest_p.read_text(encoding="utf-8"))
                    if isinstance(raw_m, dict) and isinstance(raw_m.get("llm_config"), dict):
                        cfg = raw_m["llm_config"]
                except Exception:
                    cfg = {}
            if not cfg:
                cfg_p = bdir / "config.json"
                if cfg_p.is_file():
                    try:
                        raw_c = json.loads(cfg_p.read_text(encoding="utf-8"))
                        if isinstance(raw_c, dict):
                            text_c = raw_c.get("text_config")
                            cfg = text_c if isinstance(text_c, dict) else raw_c
                    except Exception:
                        cfg = {}

        raw_eos = cfg.get("eos_token_ids", cfg.get("eos_token_id"))
        if isinstance(raw_eos, int):
            eos_ids: list[int] = [int(raw_eos)]
        elif isinstance(raw_eos, (list, tuple, set, frozenset)):
            eos_ids = [int(x) for x in raw_eos]
        else:
            eos_ids = []
        raw_bos = cfg.get("bos_token_id")
        bos_id = int(raw_bos) if raw_bos is not None else None
        return cls(
            tok,
            template=template,
            eos_token_ids=eos_ids,
            bos_token_id=bos_id,
            bundle_dir=bdir,
        )

    @property
    def raw_tokenizer(self) -> Any:
        return self._tok

    @property
    def template_owns_special_tokens(self) -> bool:
        return bool(self.template.template_owns_special_tokens)

    def encode(self, text: str, *, add_special_tokens: bool | None = None) -> list[int]:
        add_spec = (
            not self.template.template_owns_special_tokens
            if add_special_tokens is None
            else bool(add_special_tokens)
        )
        return encode_hf_ids(self._tok, text, add_special_tokens=add_spec)

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        if not ids:
            return ""
        int_ids = [int(x) for x in ids]
        try:
            return str(self._tok.decode(int_ids, skip_special_tokens=skip_special_tokens))
        except TypeError:
            return str(self._tok.decode(int_ids))

    def token_to_id(self, token: str) -> int | None:
        tid = self._tok.token_to_id(token)
        return int(tid) if tid is not None else None

    def id_to_token(self, token_id: int) -> str | None:
        fn = getattr(self._tok, "id_to_token", None)
        if callable(fn):
            val = fn(int(token_id))
            return str(val) if val is not None else None
        return None

    def is_eos(self, token_id: int) -> bool:
        return int(token_id) in self.eos_token_ids

    def create_stream_decoder(self, *, skip_special_tokens: bool = True) -> IncrementalTokenDecoder:
        return IncrementalTokenDecoder(self.decode, skip_special_tokens=skip_special_tokens)

    def assistant_prefix_opens_thinking(self, *, thinking: bool = False) -> bool:
        prefix = self.template.format_assistant_prefix(thinking=thinking)
        return prefix_opens_thinking(prefix)

    def format_chat_prompt(
        self,
        prompt: str,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        raw_prompt: bool = False,
        thinking: bool = False,
        effort: str | None = None,
        num_images: int = 0,
    ) -> str:
        n_img = _validate_num_images(num_images)
        if raw_prompt:
            if n_img > 0:
                raise ValueError(
                    "Raw prompts cannot be combined with image inputs; use chat formatting."
                )
            return prompt
        if self.template.family == "plain":
            if n_img > 0:
                raise ValueError(
                    "Image prompt formatting requires a chatml chat template "
                    "(Qwen3.5 multimodal); bundle template family is 'plain'."
                )
            return prompt
        return self.template.format_first_turn(
            system_prompt,
            prompt,
            thinking=thinking,
            effort=effort,
            num_images=n_img,
        )

    def format_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        default_system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        thinking: bool = False,
        effort: str | None = None,
    ) -> str:
        """Render OpenAI-style `[{role, content}, ...]` messages into a template prompt."""
        system_parts: list[str] = []
        completed_turns: list[tuple[str, str]] = []
        turn_image_counts: list[int] = []
        pending_user: str | None = None
        pending_images: int = 0

        for msg in messages:
            role = str(msg.get("role", "")).strip().lower()
            raw_content = msg.get("content", "")
            img_count = 0
            if isinstance(raw_content, list):
                text_parts: list[str] = []
                for part in raw_content:
                    if isinstance(part, Mapping):
                        ptype = str(part.get("type", "")).strip().lower()
                        if ptype in ("text", "input_text"):
                            text_parts.append(str(part.get("text", "")))
                        elif ptype in ("image_url", "input_image", "image"):
                            img_count += 1
                    elif isinstance(part, str):
                        text_parts.append(part)
                text = "".join(text_parts)
            elif raw_content is None:
                text = ""
            else:
                text = str(raw_content)

            if role == "system":
                if text:
                    system_parts.append(text)
            elif role == "user":
                if pending_user is not None:
                    completed_turns.append((pending_user, ""))
                    turn_image_counts.append(pending_images)
                pending_user = text
                pending_images = img_count
            elif role == "assistant":
                completed_turns.append((pending_user or "", text))
                turn_image_counts.append(pending_images)
                pending_user = None
                pending_images = 0

        system_prompt = "\n\n".join(system_parts) if system_parts else default_system_prompt
        return self.template.render_full_history(
            system_prompt,
            completed_turns,
            next_user=pending_user,
            thinking=thinking,
            effort=effort,
            turn_image_counts=turn_image_counts,
            next_image_count=pending_images,
        )


__all__ = [
    "ChatTemplateSpec",
    "DEFAULT_SYSTEM_PROMPT",
    "EFFORT_TEMPLATE_UNSUPPORTED_HINT",
    "EFFORT_UNSUPPORTED_HINT",
    "IMAGE_CONTENT_PLACEHOLDER",
    "IncrementalTokenDecoder",
    "LlmTokenizer",
    "NATIVE_REASONING_EFFORT_RENDERING_SUPPORTED",
    "SPECIAL_STOP_TOKENS",
    "THINKING_PREFIX_MODE_CLOSED_ON_FALSE",
    "THINKING_PREFIX_MODE_OPEN_ON_TRUE",
    "THINKING_UNSUPPORTED_HINT",
    "_VALID_REASONING_EFFORTS",
    "collect_eos_token_ids",
    "detect_chat_template",
    "effort_unsupported_hint",
    "encode_hf_ids",
    "format_chat_prompt",
    "image_unsupported_hint",
    "load_hf_tokenizer",
    "normalize_reasoning_effort",
    "resolve_capability_settings",
    "supports_reasoning_effort_control",
]
