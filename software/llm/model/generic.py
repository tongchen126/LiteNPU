#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Plain / generic fallback model adapter."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from litenpu.software.llm.model.base import (
    BaseModelAdapter,
    extract_message_content,
)
from litenpu.software.llm.model.config import LlmModelConfig
from litenpu.software.llm.model.registry import register_model_adapter


@register_model_adapter
class PlainModelAdapter(BaseModelAdapter):
    """Generic fallback adapter (`System: ... / User: ... / Assistant: `)."""

    name: str = "plain"
    family: str = "plain"
    aliases: tuple[str, ...] = ("generic", "raw")
    model_types: tuple[str, ...] = ()
    architectures: tuple[str, ...] = ()
    supports_thinking: bool = False
    default_thinking: bool = False
    turn_end_token: str | None = "</s>"
    stop_strings: tuple[str, ...] = ("\nUser:",)
    extra_stop_tokens: tuple[str, ...] = ("</s>",)
    template_owns_special_tokens: bool = False
    supports_image_placeholders: bool = False
    assistant_turn_close: str = "\n"
    user_turn_prefix: str = "User: "

    @classmethod
    def matches(
        cls,
        model_config: LlmModelConfig | None = None,
        tokenizer_config: Mapping[str, Any] | None = None,
        tokenizer_chat_template: str | None = None,
    ) -> int:
        del model_config, tokenizer_config, tokenizer_chat_template
        return 1

    def format_assistant_prefix(
        self,
        *,
        enable_thinking: bool | None = None,
        effort: str | None = "off",
    ) -> str:
        self.format_effort_system_note(effort)
        return "Assistant: "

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
        return f"System: {system_prompt}\n\nUser: {user_prompt}\nAssistant: "

    def render_next_turn(
        self,
        user_prompt: str,
        *,
        prev_closed: bool = False,
        enable_thinking: bool | None = None,
        effort: str | None = "off",
        num_images: int = 0,
    ) -> str:
        del prev_closed
        self.format_effort_system_note(effort)
        self._check_images_allowed(num_images)
        return f"\nUser: {user_prompt}\nAssistant: "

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
        seen_non_system = False
        for msg in messages:
            role = str(msg.get("role", "user")).strip().lower() or "user"
            text, n_img = extract_message_content(msg.get("content"))
            self._check_images_allowed(n_img)
            if role == "system":
                if parts:
                    parts.append(f"\nSystem: {text}\n\n")
                else:
                    parts.append(f"System: {text}\n\n")
            elif role == "assistant":
                parts.append(f"Assistant: {text}")
                seen_non_system = True
            else:
                prefix = "\nUser: " if seen_non_system else "User: "
                parts.append(f"{prefix}{text}\n")
                seen_non_system = True
        if add_generation_prompt:
            parts.append("Assistant: ")
        return "".join(parts)
