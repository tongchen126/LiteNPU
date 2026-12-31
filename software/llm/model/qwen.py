#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Qwen2.5, Qwen3, and Qwen3.5 model adapters (ChatML family)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from litenpu.software.llm.model.base import (
    BaseModelAdapter,
    BaseVisionAdapter,
    EMPTY_CLOSED_THINK_BLOCK,
    THINKING_PREFIX_MODE_CLOSED_ON_FALSE,
    THINKING_PREFIX_MODE_OPEN_ON_TRUE,
    extract_chat_template_text,
    extract_message_content,
    template_supports_thinking,
    template_thinking_prefix_mode,
)
from litenpu.software.llm.model.config import LlmModelConfig
from litenpu.software.llm.model.qwen35_vision import Qwen35VisionAdapter
from litenpu.software.llm.model.registry import register_model_adapter


class _ChatMLModelAdapter(BaseModelAdapter):
    """Shared ChatML rendering implementation for Qwen2.5, Qwen3, and Qwen3.5."""

    family: str = "chatml"
    turn_end_token: str | None = "<|im_end|>"
    stop_strings: tuple[str, ...] = ("<|im_end|>", "<|im_start|>")
    extra_stop_tokens: tuple[str, ...] = ("<|im_end|>", "<|endoftext|>")
    template_owns_special_tokens: bool = False
    supports_image_placeholders: bool = True
    assistant_turn_close: str = "<|im_end|>\n"
    user_turn_prefix: str = "<|im_start|>user\n"

    def format_assistant_prefix(
        self,
        *,
        enable_thinking: bool | None = None,
        effort: str | None = "off",
    ) -> str:
        self.format_effort_system_note(effort)
        prefix = "<|im_start|>assistant\n"
        if not self.supports_thinking:
            return prefix
        thinking = self.resolve_thinking(enable_thinking)
        if self.thinking_prefix_mode == THINKING_PREFIX_MODE_CLOSED_ON_FALSE:
            return prefix if thinking else prefix + EMPTY_CLOSED_THINK_BLOCK
        return prefix + ("<think>\n" if thinking else EMPTY_CLOSED_THINK_BLOCK)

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
        n_img = self._check_images_allowed(num_images)
        user_content = (
            (self._image_placeholder() * n_img) + user_prompt if n_img > 0 else user_prompt
        )
        return (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            + self.format_assistant_prefix(enable_thinking=enable_thinking, effort=effort)
        )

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
        n_img = self._check_images_allowed(num_images)
        user_content = (
            (self._image_placeholder() * n_img) + user_prompt if n_img > 0 else user_prompt
        )
        prefix = "\n" if prev_closed else "<|im_end|>\n"
        return (
            f"{prefix}<|im_start|>user\n{user_content}<|im_end|>\n"
            + self.format_assistant_prefix(enable_thinking=enable_thinking, effort=effort)
        )

    def render_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
        effort: str = "off",
    ) -> str:
        self.format_effort_system_note(effort)
        placeholder = self._image_placeholder()
        parts: list[str] = []
        for msg in messages:
            role = str(msg.get("role", "user")).strip() or "user"
            text, _n_img = extract_message_content(
                msg.get("content"), image_placeholder=placeholder
            )
            parts.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")
        if add_generation_prompt:
            parts.append(
                self.format_assistant_prefix(enable_thinking=enable_thinking, effort=effort)
            )
        return "".join(parts)


@register_model_adapter
class Qwen25ModelAdapter(_ChatMLModelAdapter):
    """Qwen2 / Qwen2.5 and plain ChatML model adapter (non-thinking)."""

    name: str = "qwen2.5"
    aliases: tuple[str, ...] = ("qwen2", "qwen25", "chatml")
    model_types: tuple[str, ...] = ("qwen2", "qwen2_5_vl", "qwen2_5_vl_text")
    architectures: tuple[str, ...] = (
        "Qwen2ForCausalLM",
        "Qwen2_5_VLForConditionalGeneration",
    )
    supports_thinking: bool = False
    default_thinking: bool = False
    thinking_prefix_mode: str = THINKING_PREFIX_MODE_OPEN_ON_TRUE

    @classmethod
    def matches(
        cls,
        model_config: LlmModelConfig | None = None,
        tokenizer_config: Mapping[str, Any] | None = None,
        tokenizer_chat_template: str | None = None,
    ) -> int:
        tpl = extract_chat_template_text(tokenizer_config, tokenizer_chat_template)
        if "<|im_start|>" in tpl:
            if template_supports_thinking(tpl):
                return 80
            return 100
        return cls._config_match_score(model_config)


@register_model_adapter
class Qwen3ModelAdapter(_ChatMLModelAdapter):
    """Qwen3 ChatML model adapter with `closed_on_false` thinking prefix polarity."""

    name: str = "qwen3"
    aliases: tuple[str, ...] = ("qwen3_moe",)
    model_types: tuple[str, ...] = ("qwen3", "qwen3_moe", "qwen3_vl", "qwen3_vl_text")
    architectures: tuple[str, ...] = (
        "Qwen3ForCausalLM",
        "Qwen3MoeForCausalLM",
        "Qwen3VLForConditionalGeneration",
    )
    supports_thinking: bool = True
    default_thinking: bool = False
    thinking_prefix_mode: str = THINKING_PREFIX_MODE_CLOSED_ON_FALSE

    @classmethod
    def matches(
        cls,
        model_config: LlmModelConfig | None = None,
        tokenizer_config: Mapping[str, Any] | None = None,
        tokenizer_chat_template: str | None = None,
    ) -> int:
        tpl = extract_chat_template_text(tokenizer_config, tokenizer_chat_template)
        cfg_score = cls._config_match_score(model_config)
        if "<|im_start|>" in tpl:
            if template_supports_thinking(tpl):
                mode = template_thinking_prefix_mode(tpl)
                if mode == THINKING_PREFIX_MODE_CLOSED_ON_FALSE:
                    return 120 if cfg_score > 0 else 115
                return 95 if cfg_score > 0 else 90
            return 0
        return cfg_score


@register_model_adapter
class Qwen35ModelAdapter(_ChatMLModelAdapter):
    """Qwen3.5 multimodal ChatML adapter with `open_on_true` thinking and vision support."""

    name: str = "qwen3.5"
    aliases: tuple[str, ...] = (
        "qwen35",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
    )
    model_types: tuple[str, ...] = (
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
    )
    architectures: tuple[str, ...] = (
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
    )
    supports_thinking: bool = True
    default_thinking: bool = False
    thinking_prefix_mode: str = THINKING_PREFIX_MODE_OPEN_ON_TRUE

    def __init__(
        self,
        *,
        model_config: LlmModelConfig | None = None,
        tokenizer_config: Mapping[str, Any] | None = None,
        vision_adapter: BaseVisionAdapter | None = None,
    ) -> None:
        attached_vision = (
            vision_adapter
            if vision_adapter is not None
            else Qwen35VisionAdapter(model_config=model_config)
        )
        super().__init__(
            model_config=model_config,
            tokenizer_config=tokenizer_config,
            vision_adapter=attached_vision,
        )

    @classmethod
    def matches(
        cls,
        model_config: LlmModelConfig | None = None,
        tokenizer_config: Mapping[str, Any] | None = None,
        tokenizer_chat_template: str | None = None,
    ) -> int:
        tpl = extract_chat_template_text(tokenizer_config, tokenizer_chat_template)
        cfg_score = cls._config_match_score(model_config)
        if "<|im_start|>" in tpl:
            if template_supports_thinking(tpl):
                mode = template_thinking_prefix_mode(tpl)
                if mode == THINKING_PREFIX_MODE_OPEN_ON_TRUE:
                    return 120 if cfg_score > 0 else 115
                return 95 if cfg_score > 0 else 90
            return 0
        return cfg_score
