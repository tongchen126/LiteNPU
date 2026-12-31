#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Gemma / Gemma2 / Gemma3 model adapter."""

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
class GemmaModelAdapter(BaseModelAdapter):
    """Official Gemma / Gemma2 / Gemma3 `<start_of_turn>`/`<end_of_turn>` adapter.

    Emits `<bos>` explicitly (so callers encode with `add_special_tokens=False`),
    folds any system prompt into the first user turn as `{system}\\n\\n{user}`,
    maps `assistant` -> `model`, and trims user/assistant turn content identically
    to `chat_common.py`.
    """

    name: str = "gemma"
    family: str = "gemma"
    aliases: tuple[str, ...] = ("gemma2", "gemma3", "gemma3_text", "gemma3_vl_text")
    model_types: tuple[str, ...] = (
        "gemma",
        "gemma2",
        "gemma3",
        "gemma3_text",
        "gemma3_vl_text",
    )
    architectures: tuple[str, ...] = (
        "GemmaForCausalLM",
        "Gemma2ForCausalLM",
        "Gemma3ForCausalLM",
        "Gemma3ForConditionalGeneration",
    )
    supports_thinking: bool = False
    default_thinking: bool = False
    turn_end_token: str | None = "<end_of_turn>"
    stop_strings: tuple[str, ...] = ("<end_of_turn>", "<start_of_turn>")
    extra_stop_tokens: tuple[str, ...] = ("<end_of_turn>", "<eos>")
    template_owns_special_tokens: bool = True
    supports_image_placeholders: bool = False
    assistant_turn_close: str = "<end_of_turn>\n"
    user_turn_prefix: str = "<start_of_turn>user\n"

    @classmethod
    def matches(
        cls,
        model_config: LlmModelConfig | None = None,
        tokenizer_config: Mapping[str, Any] | None = None,
        tokenizer_chat_template: str | None = None,
    ) -> int:
        tpl = extract_chat_template_text(tokenizer_config, tokenizer_chat_template)
        cfg_score = cls._config_match_score(model_config)
        if "<start_of_turn>" in tpl and "<end_of_turn>" in tpl:
            return 110 if cfg_score > 0 else 100
        return cfg_score

    def _format_history_assistant_content(self, text: str) -> str:
        return text.strip()

    def format_assistant_prefix(
        self,
        *,
        enable_thinking: bool | None = None,
        effort: str | None = "off",
    ) -> str:
        self.format_effort_system_note(effort)
        return "<start_of_turn>model\n"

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
        first_user_prefix = f"{system_prompt}\n\n" if system_prompt else ""
        return (
            f"<bos><start_of_turn>user\n{first_user_prefix}{user_prompt.strip()}"
            "<end_of_turn>\n<start_of_turn>model\n"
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
        prefix = "\n" if prev_closed else "<end_of_turn>\n"
        return (
            f"{prefix}<start_of_turn>user\n{user_prompt.strip()}"
            "<end_of_turn>\n<start_of_turn>model\n"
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
            mapped_role = "model" if role == "assistant" else role
            turns.append((mapped_role, text))

        system_block = "\n\n".join(system_parts)
        first_user_prefix = f"{system_block}\n\n" if system_block else ""

        if not turns and not system_block:
            return "<bos><start_of_turn>model\n" if add_generation_prompt else ""
        if not turns:
            out = f"<bos><start_of_turn>user\n{system_block.strip()}<end_of_turn>\n"
            return out + ("<start_of_turn>model\n" if add_generation_prompt else "")

        parts = ["<bos>"]
        for idx, (role, content) in enumerate(turns):
            prefix = first_user_prefix if idx == 0 else ""
            parts.append(f"<start_of_turn>{role}\n{prefix}{content.strip()}<end_of_turn>\n")
        if add_generation_prompt:
            parts.append("<start_of_turn>model\n")
        return "".join(parts)
