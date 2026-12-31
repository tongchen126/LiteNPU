#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Llama3, Mistral/Mixtral, and Zephyr/TinyLlama model adapters."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from litenpu.software.llm.model.base import (
    BaseModelAdapter,
    extract_chat_template_text,
    extract_message_content,
)
from litenpu.software.llm.model.config import LlmModelConfig
from litenpu.software.llm.model.registry import register_model_adapter


@register_model_adapter
class Llama3ModelAdapter(BaseModelAdapter):
    """Llama 3 / 3.1 / 3.2 `<|start_header_id|>` / `<|eot_id|>` adapter."""

    name: str = "llama3"
    family: str = "llama3"
    aliases: tuple[str, ...] = ("llama", "llama3.1", "llama3.2")
    model_types: tuple[str, ...] = ("llama", "llama3")
    architectures: tuple[str, ...] = ("LlamaForCausalLM",)
    supports_thinking: bool = False
    default_thinking: bool = False
    turn_end_token: str | None = "<|eot_id|>"
    stop_strings: tuple[str, ...] = ("<|eot_id|>", "<|start_header_id|>")
    extra_stop_tokens: tuple[str, ...] = ("<|eot_id|>", "<|end_of_text|>")
    template_owns_special_tokens: bool = False
    supports_image_placeholders: bool = False
    assistant_turn_close: str = "<|eot_id|>"
    user_turn_prefix: str = "<|start_header_id|>user<|end_header_id|>\n\n"

    @classmethod
    def matches(
        cls,
        model_config: LlmModelConfig | None = None,
        tokenizer_config: Mapping[str, Any] | None = None,
        tokenizer_chat_template: str | None = None,
    ) -> int:
        tpl = extract_chat_template_text(tokenizer_config, tokenizer_chat_template)
        cfg_score = cls._config_match_score(model_config)
        if "<|start_header_id|>" in tpl:
            return 110 if cfg_score > 0 else 100
        return cfg_score

    def format_assistant_prefix(
        self,
        *,
        enable_thinking: bool | None = None,
        effort: str | None = "off",
    ) -> str:
        self.format_effort_system_note(effort)
        return "<|start_header_id|>assistant<|end_header_id|>\n\n"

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
        return (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            f"{system_prompt}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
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
        self._check_images_allowed(num_images)
        prefix = "" if prev_closed else "<|eot_id|>"
        return (
            f"{prefix}<|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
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
        parts = ["<|begin_of_text|>"]
        for msg in messages:
            role = str(msg.get("role", "user")).strip() or "user"
            text, n_img = extract_message_content(msg.get("content"))
            self._check_images_allowed(n_img)
            parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{text}<|eot_id|>")
        if add_generation_prompt:
            parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(parts)


@register_model_adapter
class MistralModelAdapter(BaseModelAdapter):
    """Mistral / Mixtral `<s>[INST] ... [/INST]` instruct adapter."""

    name: str = "mistral"
    family: str = "mistral"
    aliases: tuple[str, ...] = ("mixtral",)
    model_types: tuple[str, ...] = ("mistral", "mixtral")
    architectures: tuple[str, ...] = ("MistralForCausalLM", "MixtralForCausalLM")
    supports_thinking: bool = False
    default_thinking: bool = False
    turn_end_token: str | None = "</s>"
    stop_strings: tuple[str, ...] = ("</s>", "[INST]")
    extra_stop_tokens: tuple[str, ...] = ("</s>",)
    template_owns_special_tokens: bool = True
    supports_image_placeholders: bool = False
    assistant_turn_close: str = "</s>"
    user_turn_prefix: str = "[INST] "

    @classmethod
    def matches(
        cls,
        model_config: LlmModelConfig | None = None,
        tokenizer_config: Mapping[str, Any] | None = None,
        tokenizer_chat_template: str | None = None,
    ) -> int:
        tpl = extract_chat_template_text(tokenizer_config, tokenizer_chat_template)
        cfg_score = cls._config_match_score(model_config)
        if "[INST]" in tpl and "[/INST]" in tpl:
            return 110 if cfg_score > 0 else 100
        return cfg_score

    def format_assistant_prefix(
        self,
        *,
        enable_thinking: bool | None = None,
        effort: str | None = "off",
    ) -> str:
        self.format_effort_system_note(effort)
        return ""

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
        content = f"{system_prompt}\n\n{user_prompt}" if system_prompt else user_prompt
        return f"<s>[INST] {content} [/INST]"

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
        prefix = "" if prev_closed else "</s>"
        return f"{prefix}[INST] {user_prompt} [/INST]"

    def render_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
        effort: str = "off",
    ) -> str:
        self.format_effort_system_note(effort)
        del add_generation_prompt  # Mistral closes user turns with `[/INST]` directly.
        system_parts: list[str] = []
        turns: list[tuple[str, str]] = []
        for msg in messages:
            role = str(msg.get("role", "user")).strip().lower() or "user"
            text, n_img = extract_message_content(msg.get("content"))
            self._check_images_allowed(n_img)
            if role == "system" and not turns:
                if text:
                    system_parts.append(text)
                continue
            turns.append((role, text))

        system_block = "\n\n".join(system_parts)
        if not turns and not system_block:
            return ""
        if not turns:
            return f"<s>[INST] {system_block} [/INST]"

        parts = ["<s>"]
        first_user_done = False
        for role, content in turns:
            if role == "assistant":
                parts.append(f"{content}</s>")
            else:
                if not first_user_done and system_block:
                    body = f"{system_block}\n\n{content}"
                else:
                    body = content
                first_user_done = True
                parts.append(f"[INST] {body} [/INST]")
        return "".join(parts)


@register_model_adapter
class ZephyrModelAdapter(BaseModelAdapter):
    """Zephyr / TinyLlama / SmolLM `<|system|>` / `<|user|>` / `<|assistant|>` adapter."""

    name: str = "zephyr"
    family: str = "zephyr"
    aliases: tuple[str, ...] = ("tinyllama", "smollm_zephyr")
    model_types: tuple[str, ...] = ()
    architectures: tuple[str, ...] = ()
    supports_thinking: bool = False
    default_thinking: bool = False
    turn_end_token: str | None = "</s>"
    stop_strings: tuple[str, ...] = ("</s>", "<|user|>")
    extra_stop_tokens: tuple[str, ...] = ("</s>",)
    template_owns_special_tokens: bool = False
    supports_image_placeholders: bool = False
    assistant_turn_close: str = "</s>\n"
    user_turn_prefix: str = "<|user|>\n"

    @classmethod
    def matches(
        cls,
        model_config: LlmModelConfig | None = None,
        tokenizer_config: Mapping[str, Any] | None = None,
        tokenizer_chat_template: str | None = None,
    ) -> int:
        del model_config
        tpl = extract_chat_template_text(tokenizer_config, tokenizer_chat_template)
        if "<|user|>" in tpl:
            return 100
        return 0

    def format_assistant_prefix(
        self,
        *,
        enable_thinking: bool | None = None,
        effort: str | None = "off",
    ) -> str:
        self.format_effort_system_note(effort)
        return "<|assistant|>\n"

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
        return (
            f"<|system|>\n{system_prompt}</s>\n"
            f"<|user|>\n{user_prompt}</s>\n"
            "<|assistant|>\n"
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
        self._check_images_allowed(num_images)
        prefix = "\n" if prev_closed else "</s>\n"
        return f"{prefix}<|user|>\n{user_prompt}</s>\n<|assistant|>\n"

    def render_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
        effort: str = "off",
    ) -> str:
        self.format_effort_system_note(effort)
        parts: list[str] = []
        for msg in messages:
            role = str(msg.get("role", "user")).strip() or "user"
            text, n_img = extract_message_content(msg.get("content"))
            self._check_images_allowed(n_img)
            parts.append(f"<|{role}|>\n{text}</s>\n")
        if add_generation_prompt:
            parts.append("<|assistant|>\n")
        return "".join(parts)
