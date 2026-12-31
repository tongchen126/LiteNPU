#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""DeepSeek / DeepSeek-R1 / DeepSeek-V2 / DeepSeek-V3 model adapter."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from litenpu.software.llm.model.base import (
    BaseModelAdapter,
    extract_chat_template_text,
    extract_message_content,
)
from litenpu.software.llm.model.config import LlmModelConfig
from litenpu.software.llm.model.registry import register_model_adapter


_DEEPSEEK_BOS = "<｜begin▁of▁sentence｜>"
_DEEPSEEK_EOS = "<｜end▁of▁sentence｜>"
_DEEPSEEK_USER = "<｜User｜>"
_DEEPSEEK_ASSISTANT = "<｜Assistant｜>"


@register_model_adapter
class DeepSeekModelAdapter(BaseModelAdapter):
    """DeepSeek role-token adapter (`<｜User｜>` / `<｜Assistant｜>`).

    DeepSeek-R1 models emit `<think>...</think>` natively without injecting a
    prompt-side `<think>` prefix; prompt formatting stays 100% byte-identical
    to `chat_common.py`.
    """

    name: str = "deepseek"
    family: str = "deepseek"
    aliases: tuple[str, ...] = ("deepseek_r1", "deepseek_v2", "deepseek_v3")
    model_types: tuple[str, ...] = ("deepseek", "deepseek_v2", "deepseek_v3")
    architectures: tuple[str, ...] = (
        "DeepseekForCausalLM",
        "DeepseekV2ForCausalLM",
        "DeepseekV3ForCausalLM",
    )
    supports_thinking: bool = False
    default_thinking: bool = False
    turn_end_token: str | None = _DEEPSEEK_EOS
    stop_strings: tuple[str, ...] = (_DEEPSEEK_EOS, _DEEPSEEK_ASSISTANT, _DEEPSEEK_USER)
    extra_stop_tokens: tuple[str, ...] = (_DEEPSEEK_EOS,)
    template_owns_special_tokens: bool = True
    supports_image_placeholders: bool = False
    assistant_turn_close: str = _DEEPSEEK_EOS
    user_turn_prefix: str = _DEEPSEEK_USER

    @classmethod
    def matches(
        cls,
        model_config: LlmModelConfig | None = None,
        tokenizer_config: Mapping[str, Any] | None = None,
        tokenizer_chat_template: str | None = None,
    ) -> int:
        tpl = extract_chat_template_text(tokenizer_config, tokenizer_chat_template)
        cfg_score = cls._config_match_score(model_config)
        if _DEEPSEEK_USER in tpl and _DEEPSEEK_ASSISTANT in tpl:
            return 110 if cfg_score > 0 else 100
        return cfg_score

    def format_assistant_prefix(
        self,
        *,
        enable_thinking: bool | None = None,
        effort: str | None = "off",
    ) -> str:
        self.format_effort_system_note(effort)
        return _DEEPSEEK_ASSISTANT

    def render_first_turn(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        enable_thinking: bool | None = None,
        effort: str | None = "off",
        num_images: int = 0,
    ) -> str:
        self.format_effort_system_note(effort)
        self._check_images_allowed(num_images)
        return f"{_DEEPSEEK_BOS}{system_prompt}{_DEEPSEEK_USER}{user_prompt}{_DEEPSEEK_ASSISTANT}"

    def render_next_turn(
        self,
        user_prompt: str,
        *,
        prev_closed: bool = False,
        enable_thinking: bool | None = None,
        effort: str | None = "off",
        num_images: int = 0,
    ) -> str:
        self.format_effort_system_note(effort)
        self._check_images_allowed(num_images)
        prefix = "" if prev_closed else _DEEPSEEK_EOS
        return f"{prefix}{_DEEPSEEK_USER}{user_prompt}{_DEEPSEEK_ASSISTANT}"

    def render_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
        effort: str = "off",
    ) -> str:
        self.format_effort_system_note(effort)
        parts = [_DEEPSEEK_BOS]
        for msg in messages:
            role = str(msg.get("role", "user")).strip().lower() or "user"
            text, n_img = extract_message_content(msg.get("content"))
            self._check_images_allowed(n_img)
            if role == "system":
                parts.append(text)
            elif role == "user":
                parts.append(f"{_DEEPSEEK_USER}{text}")
            elif role == "assistant":
                parts.append(f"{_DEEPSEEK_ASSISTANT}{text}{_DEEPSEEK_EOS}")
            else:
                parts.append(f"<｜{role}｜>{text}")
        if add_generation_prompt:
            parts.append(_DEEPSEEK_ASSISTANT)
        return "".join(parts)
