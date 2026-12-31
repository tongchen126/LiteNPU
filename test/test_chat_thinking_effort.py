#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Phase 2 tests for model-agnostic `/thinking` and `/effort` chat capabilities.

Uses fake bundle directories (`tokenizer_config.json` only; no model weights)
to verify template capability detection, Qwen3/Qwen3.5 native prefix polarity,
exact prompt formatting, truthful unsupported `/effort` hints (no synthetic
directives), response thinking separation (including open-prefix truncated
reasoning and streaming filtering), per-turn setting persistence across KV
rebuild/eviction, REPL command handling, CLI parser flags, and single-turn
prompt formatting through `common.tokenizer.format_chat_prompt`.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from litenpu.common import get_build_dir
from litenpu.software.llm.common.streaming import (
    prefix_opens_thinking,
    split_thinking_content,
)
from litenpu.software.llm.common.tokenizer import (
    ChatTemplateSpec,
    EFFORT_TEMPLATE_UNSUPPORTED_HINT,
    EFFORT_UNSUPPORTED_HINT,
    THINKING_PREFIX_MODE_CLOSED_ON_FALSE,
    THINKING_PREFIX_MODE_OPEN_ON_TRUE,
    THINKING_UNSUPPORTED_HINT,
    _VALID_REASONING_EFFORTS,
    detect_chat_template,
    format_chat_prompt,
    normalize_reasoning_effort,
    resolve_capability_settings,
    supports_reasoning_effort_control,
)
from litenpu.software.llm.frontend.chat_session import (
    BaseChatSession,
    ChatConfig,
    ChatTurnRecord,
    HELP_TEXT,
    handle_chat_command,
)
from litenpu.software.llm.frontend.cli import build_unified_arg_parser


QWEN35_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "    {{- '<|im_start|>assistant\\n' }}"
    "    {%- if enable_thinking is defined and enable_thinking is true %}"
    "        {{- '<think>\\n' }}"
    "    {%- else %}"
    "        {{- '<think>\\n\\n</think>\\n\\n' }}"
    "    {%- endif %}"
    "{%- endif %}"
)

# Real Qwen3 tokenizer_config.json branch shape: explicit `enable_thinking is
# false` adds the closed empty think block; true/undefined keep plain prefix.
QWEN3_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "    {{- '<|im_start|>assistant\\n' }}"
    "    {%- if enable_thinking is defined and enable_thinking is false %}"
    "        {{- '<think>\\n\\n</think>\\n\\n' }}"
    "    {%- endif %}"
    "{%- endif %}"
)

PLAIN_QWEN25_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "    {{- '<|im_start|>assistant\\n' }}"
    "{%- endif %}"
)

SYNTHETIC_EFFORT_TEMPLATE = (
    "{%- if reasoning_effort is defined %}"
    "{{- 'Reasoning: ' + reasoning_effort + '\\n' }}"
    "{%- endif %}"
    "{{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}"
    "{%- if add_generation_prompt %}"
    "    {{- '<|im_start|>assistant\\n' }}"
    "{%- endif %}"
)

# DeepSeek-R1-Distill style template: BOS + raw system + `<｜User｜>` /
# `<｜Assistant｜>` role markers + `<｜end▁of▁sentence｜>` turn terminator; no
# `enable_thinking` toggle (the model emits `<think>...</think>` natively).
DEEPSEEK_TEMPLATE = (
    "{{bos_token}}"
    "{%- for message in messages %}"
    "{%- if message['role'] == 'system' %}{{ message['content'] }}{%- endif %}"
    "{%- if message['role'] == 'user' %}{{ '<｜User｜>' + message['content'] }}{%- endif %}"
    "{%- if message['role'] == 'assistant' %}"
    "{{ '<｜Assistant｜>' + message['content'] + '<｜end▁of▁sentence｜>' }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{ '<｜Assistant｜>' }}{%- endif %}"
)

DEEPSEEK_FIRST_FORMATTED = "<｜begin▁of▁sentence｜>SYS<｜User｜>USER<｜Assistant｜>"
DEEPSEEK_BOS = "<｜begin▁of▁sentence｜>"
DEEPSEEK_EOS = "<｜end▁of▁sentence｜>"
DEEPSEEK_ASSISTANT = "<｜Assistant｜>"

PLAIN_CHATML_FORMATTED = (
    "<|im_start|>system\nSYS<|im_end|>\n"
    "<|im_start|>user\nUSER<|im_end|>\n"
    "<|im_start|>assistant\n"
)

QWEN35_PREFIX_ON = "<|im_start|>assistant\n<think>\n"
QWEN35_PREFIX_OFF = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN3_PREFIX_ON = "<|im_start|>assistant\n"
QWEN3_PREFIX_OFF = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
CLOSED_THINK_BLOCK = "<think>\n\n</think>\n\n"


def _write_bundle(path: Path, chat_template: str) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": chat_template}),
        encoding="utf-8",
    )
    return path


class _FakeBackend:
    def __init__(self, response: str = "plain answer") -> None:
        self.manifest = {"repo_id": "fake-model", "estimated_vram_1x_bytes": 1024}
        self.load_s = 0.0
        self.vram_allocated_mib = None
        self.device_name = None
        self.kv = 0
        self.response = response
        self.encoded_texts: list[str] = []
        self.rebuilt_ids: list[int] | None = None
        self.decode_new = True

    def query_hw_telemetry(self):
        return None

    def encode(self, text: str) -> list[int]:
        self.encoded_texts.append(text)
        return [1] * max(1, len(text) // 8)

    def decode(self, ids: list[int]) -> str:
        return ""

    def token_to_id(self, tok_str: str) -> int | None:
        return 2

    def kv_token_count(self) -> int:
        return self.kv

    def snapshot(self):
        return self.kv

    def can_rollback(self, snap) -> bool:
        return True

    def rollback(self, snap) -> None:
        self.kv = int(snap)

    def reset(self) -> None:
        self.kv = 0

    def rebuild_from_ids(self, full_ids: list[int]) -> None:
        self.rebuilt_ids = list(full_ids)
        self.kv = len(full_ids)

    def prev_turn_closed(self, turn_end_tok_id: int | None) -> bool:
        return True

    def on_sampling_updated(self) -> None:
        pass

    def kv_stats(self) -> dict:
        return {
            "kv_tokens": self.kv,
            "kv_cached_tokens": self.kv,
            "kv_ram_mib": 0.0,
            "kv_dtype": "float32",
        }

    def prefill_and_decode(self, delta_ids, *, stop_strings, stream):
        self.kv += len(delta_ids) + 2
        return {
            "response": self.response,
            "generated_ids": [10, 11],
            "kv_reused_tokens": 0,
            "prefill_new_tokens": len(delta_ids),
            "ttft_s": 0.01,
            "decode_steps": 1,
            "decode_s": 0.01,
            "interrupted": False,
            "stopped_by_eos": True,
        }


class _StreamingFakeBackend(_FakeBackend):
    """Emits the raw response in chunks to stdout like the live backends."""

    def __init__(self, response: str, chunks: tuple[str, ...]) -> None:
        super().__init__(response=response)
        self.chunks = chunks

    def prefill_and_decode(self, delta_ids, *, stop_strings, stream):
        res = super().prefill_and_decode(
            delta_ids, stop_strings=stop_strings, stream=stream
        )
        if stream:
            for chunk in self.chunks:
                print(chunk, end="", flush=True)
            print("", flush=True)
        return res


class TestChatThinkingEffort(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(get_build_dir()) / "test_chat_thinking_effort"
        root.mkdir(parents=True, exist_ok=True)
        self._td = tempfile.TemporaryDirectory(dir=str(root))
        self.tmp = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _make_session(
        self,
        template: str,
        *,
        cfg: ChatConfig | None = None,
        backend: _FakeBackend | None = None,
    ) -> BaseChatSession:
        bundle = _write_bundle(self.tmp / "bundle", template)
        return BaseChatSession(
            bundle,
            self.tmp / "liblitenpu_ort.so",
            "mock://",
            engine="fake",
            backend=backend if backend is not None else _FakeBackend(),
            config=cfg if cfg is not None else ChatConfig(),
        )

    def _run_cmd(self, line: str, session: BaseChatSession, events: list[dict]) -> str:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            keep = handle_chat_command(
                line, session, stream=False, quiet_metrics=True, events=events
            )
        self.assertTrue(keep)
        return out.getvalue()

    # ------------------------------------------------------------------ #
    # Capability detection                                               #
    # ------------------------------------------------------------------ #
    def test_detect_flags_qwen35_qwen3_plain_qwen25_and_effort_template(self) -> None:
        qwen35_dir = _write_bundle(self.tmp / "qwen35", QWEN35_TEMPLATE)
        spec = detect_chat_template(qwen35_dir)
        self.assertEqual(spec.family, "chatml")
        self.assertTrue(spec.supports_thinking)
        self.assertFalse(spec.supports_reasoning_effort)
        self.assertFalse(spec.template_mentions_reasoning_effort)
        self.assertEqual(spec.thinking_prefix_mode, THINKING_PREFIX_MODE_OPEN_ON_TRUE)

        qwen3_dir = _write_bundle(self.tmp / "qwen3", QWEN3_TEMPLATE)
        qwen3 = detect_chat_template(qwen3_dir)
        self.assertEqual(qwen3.family, "chatml")
        self.assertTrue(qwen3.supports_thinking)
        self.assertFalse(qwen3.supports_reasoning_effort)
        self.assertFalse(qwen3.template_mentions_reasoning_effort)
        self.assertEqual(qwen3.thinking_prefix_mode, THINKING_PREFIX_MODE_CLOSED_ON_FALSE)

        plain_dir = _write_bundle(self.tmp / "qwen25", PLAIN_QWEN25_TEMPLATE)
        plain = detect_chat_template(plain_dir)
        self.assertEqual(plain.family, "chatml")
        self.assertFalse(plain.supports_thinking)
        self.assertFalse(plain.supports_reasoning_effort)
        self.assertFalse(plain.template_mentions_reasoning_effort)

        effort_dir = _write_bundle(self.tmp / "effort", SYNTHETIC_EFFORT_TEMPLATE)
        effort = detect_chat_template(effort_dir)
        self.assertEqual(effort.family, "chatml")
        self.assertFalse(effort.supports_thinking)
        # Template scan metadata is separate from actual manual-renderer support.
        self.assertTrue(effort.template_mentions_reasoning_effort)
        self.assertFalse(effort.supports_reasoning_effort)
        self.assertFalse(supports_reasoning_effort_control(effort))

    def test_detect_and_format_deepseek_role_token_template(self) -> None:
        ds_dir = _write_bundle(self.tmp / "deepseek", DEEPSEEK_TEMPLATE)
        spec = detect_chat_template(ds_dir)
        self.assertEqual(spec.family, "deepseek")
        self.assertEqual(spec.turn_end_token, DEEPSEEK_EOS)
        self.assertEqual(spec.stop_strings, (DEEPSEEK_EOS, DEEPSEEK_ASSISTANT, "<｜User｜>"))
        self.assertFalse(spec.supports_thinking)
        self.assertFalse(spec.supports_reasoning_effort)
        self.assertFalse(spec.template_mentions_reasoning_effort)
        self.assertTrue(spec.template_owns_special_tokens)

        self.assertEqual(spec.format_first_turn("SYS", "USER"), DEEPSEEK_FIRST_FORMATTED)
        self.assertEqual(
            spec.format_first_turn("SYS", "USER", thinking=True, effort="high"),
            DEEPSEEK_FIRST_FORMATTED,
        )
        self.assertEqual(spec.format_assistant_prefix(), DEEPSEEK_ASSISTANT)
        self.assertEqual(
            spec.format_next_turn("U2", prev_closed=False),
            f"{DEEPSEEK_EOS}<｜User｜>U2{DEEPSEEK_ASSISTANT}",
        )
        self.assertEqual(
            spec.format_next_turn("U2", prev_closed=True),
            f"<｜User｜>U2{DEEPSEEK_ASSISTANT}",
        )
        self.assertEqual(
            spec.render_full_history(
                "SYS", [("u1", "a1"), ("u2", "a2")], next_user="u3"
            ),
            f"{DEEPSEEK_BOS}SYS<｜User｜>u1{DEEPSEEK_ASSISTANT}a1{DEEPSEEK_EOS}"
            f"<｜User｜>u2{DEEPSEEK_ASSISTANT}a2{DEEPSEEK_EOS}"
            f"<｜User｜>u3{DEEPSEEK_ASSISTANT}",
        )
        expected_prompt = spec.format_first_turn(ChatConfig.system_prompt, "hi")
        self.assertEqual(format_chat_prompt("hi", ds_dir), expected_prompt)
        self.assertEqual(format_chat_prompt("raw hi", ds_dir, raw_prompt=True), "raw hi")

    def test_deepseek_template_capability_hints_and_native_think_split(self) -> None:
        backend = _FakeBackend(response="<think>reasoning</think>\nfinal answer")
        session = self._make_session(
            DEEPSEEK_TEMPLATE,
            cfg=ChatConfig(system_prompt="SYS", max_new_tokens=2, max_context_len=4096),
            backend=backend,
        )
        events: list[dict] = []

        out = self._run_cmd("/thinking status", session, events)
        self.assertIn("thinking = off", out)
        self.assertIn("unsupported", out)
        self.assertIn("lacks enable_thinking/<think>", out)

        out = self._run_cmd("/thinking on", session, events)
        self.assertEqual(out.strip(), THINKING_UNSUPPORTED_HINT)
        self.assertFalse(session.cfg.thinking)
        self.assertFalse(events[-1]["supported"])

        out = self._run_cmd("/effort status", session, events)
        self.assertIn("reasoning_effort = off", out)
        self.assertIn("unsupported", out)
        self.assertIn("lacks reasoning_effort", out)

        out = self._run_cmd("/effort high", session, events)
        self.assertEqual(out.strip(), EFFORT_UNSUPPORTED_HINT)
        self.assertIsNone(session.cfg.reasoning_effort)
        self.assertFalse(events[-1]["supported"])

        res = session.send("hello", stream=False)
        self.assertEqual(backend.encoded_texts[0], f"{DEEPSEEK_BOS}SYS<｜User｜>hello{DEEPSEEK_ASSISTANT}")
        self.assertEqual(res["reasoning"], "reasoning")
        self.assertEqual(res["response"], "final answer")
        self.assertTrue(res["had_thinking"])

    def test_detect_reasoning_effort_ignores_prose_strings(self) -> None:
        tpl = (
            "{{ '<|im_start|>Make a best effort at answering<|im_end|>' }}"
            "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
        )
        spec = detect_chat_template(_write_bundle(self.tmp / "prose", tpl))
        self.assertEqual(spec.family, "chatml")
        self.assertFalse(spec.supports_thinking)
        self.assertFalse(spec.supports_reasoning_effort)
        self.assertFalse(spec.template_mentions_reasoning_effort)

    def test_manual_chat_template_spec_defaults_backward_compatible(self) -> None:
        spec = ChatTemplateSpec("chatml", "<|im_end|>", ("<|im_end|>",))
        self.assertFalse(spec.supports_thinking)
        self.assertFalse(spec.supports_reasoning_effort)
        self.assertFalse(spec.template_mentions_reasoning_effort)
        self.assertEqual(spec.thinking_prefix_mode, THINKING_PREFIX_MODE_OPEN_ON_TRUE)
        self.assertEqual(spec.format_first_turn("SYS", "USER"), PLAIN_CHATML_FORMATTED)
        self.assertEqual(
            spec.format_first_turn("SYS", "USER", thinking=True, effort="high"),
            PLAIN_CHATML_FORMATTED,
        )

    # ------------------------------------------------------------------ #
    # Prompt formatting                                                  #
    # ------------------------------------------------------------------ #
    def test_qwen35_first_next_history_first_exact(self) -> None:
        spec = ChatTemplateSpec(
            "chatml",
            "<|im_end|>",
            ("<|im_end|>", "<|im_start|>"),
            supports_thinking=True,
        )
        base = "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nUSER<|im_end|>\n"
        self.assertEqual(
            spec.format_first_turn("SYS", "USER", thinking=True),
            base + QWEN35_PREFIX_ON,
        )
        self.assertEqual(
            spec.format_first_turn("SYS", "USER", thinking=False),
            base + QWEN35_PREFIX_OFF,
        )
        self.assertEqual(
            spec.format_next_turn("USER", prev_closed=True, thinking=True),
            "\n<|im_start|>user\nUSER<|im_end|>\n" + QWEN35_PREFIX_ON,
        )
        self.assertEqual(
            spec.format_next_turn("USER", prev_closed=False, thinking=False),
            "<|im_end|>\n<|im_start|>user\nUSER<|im_end|>\n" + QWEN35_PREFIX_OFF,
        )

    def test_qwen35_render_full_history_consistent(self) -> None:
        spec = ChatTemplateSpec(
            "chatml",
            "<|im_end|>",
            ("<|im_end|>", "<|im_start|>"),
            supports_thinking=True,
        )
        for thinking, prefix in ((True, QWEN35_PREFIX_ON), (False, QWEN35_PREFIX_OFF)):
            rendered = spec.render_full_history(
                "SYS",
                [("u1", "a1"), ("u2", "a2")],
                next_user="u3",
                thinking=thinking,
            )
            expected = (
                f"<|im_start|>system\nSYS<|im_end|>\n"
                f"<|im_start|>user\nu1<|im_end|>\n{prefix}"
                f"a1"
                f"<|im_end|>\n<|im_start|>user\nu2<|im_end|>\n{prefix}"
                f"a2"
                f"<|im_end|>\n<|im_start|>user\nu3<|im_end|>\n{prefix}"
            )
            self.assertEqual(rendered, expected)

    def test_plain_chatml_unchanged(self) -> None:
        plain = ChatTemplateSpec("chatml", "<|im_end|>", ("<|im_end|>", "<|im_start|>"))
        self.assertEqual(plain.format_first_turn("SYS", "USER"), PLAIN_CHATML_FORMATTED)
        self.assertEqual(
            plain.format_first_turn("SYS", "USER", thinking=True, effort="high"),
            PLAIN_CHATML_FORMATTED,
        )
        self.assertEqual(
            plain.format_next_turn("USER", prev_closed=True, thinking=True, effort="high"),
            "\n<|im_start|>user\nUSER<|im_end|>\n<|im_start|>assistant\n",
        )
        self.assertEqual(
            plain.render_full_history(
                "SYS", [("u1", "a1")], next_user="u2", thinking=True, effort="high"
            ),
            PLAIN_CHATML_FORMATTED.replace("USER", "u1") + "a1"
            + "<|im_end|>\n<|im_start|>user\nu2<|im_end|>\n<|im_start|>assistant\n",
        )

    def test_qwen3_first_next_history_native_prefixes(self) -> None:
        spec = detect_chat_template(_write_bundle(self.tmp / "qwen3_fmt", QWEN3_TEMPLATE))
        self.assertEqual(spec.family, "chatml")
        self.assertEqual(spec.thinking_prefix_mode, THINKING_PREFIX_MODE_CLOSED_ON_FALSE)
        self.assertFalse(prefix_opens_thinking(spec.format_assistant_prefix(thinking=True)))
        self.assertFalse(prefix_opens_thinking(spec.format_assistant_prefix(thinking=False)))
        base = "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nUSER<|im_end|>\n"
        self.assertEqual(
            spec.format_first_turn("SYS", "USER", thinking=True),
            base + QWEN3_PREFIX_ON,
        )
        self.assertEqual(
            spec.format_first_turn("SYS", "USER", thinking=False),
            base + QWEN3_PREFIX_OFF,
        )
        self.assertEqual(
            spec.format_next_turn("USER", prev_closed=True, thinking=True),
            "\n<|im_start|>user\nUSER<|im_end|>\n" + QWEN3_PREFIX_ON,
        )
        self.assertEqual(
            spec.format_next_turn("USER", prev_closed=False, thinking=False),
            "<|im_end|>\n<|im_start|>user\nUSER<|im_end|>\n" + QWEN3_PREFIX_OFF,
        )
        # Mixed per-turn thinking prefixes in a rebuild use recorded turn settings.
        rendered = spec.render_full_history(
            "SYS",
            [("u1", "a1"), ("u2", "a2")],
            next_user="u3",
            thinking=False,
            turn_thinking=[True, False],
            next_thinking=True,
        )
        expected = (
            f"<|im_start|>system\nSYS<|im_end|>\n"
            f"<|im_start|>user\nu1<|im_end|>\n{QWEN3_PREFIX_ON}a1"
            f"<|im_end|>\n<|im_start|>user\nu2<|im_end|>\n{QWEN3_PREFIX_OFF}a2"
            f"<|im_end|>\n<|im_start|>user\nu3<|im_end|>\n{QWEN3_PREFIX_ON}"
        )
        self.assertEqual(rendered, expected)

    def test_qwen35_selects_open_on_true_and_qwen3_closed_on_false(self) -> None:
        qwen35 = detect_chat_template(_write_bundle(self.tmp / "q35mode", QWEN35_TEMPLATE))
        qwen3 = detect_chat_template(_write_bundle(self.tmp / "q3mode", QWEN3_TEMPLATE))
        # Default thinking=False matches each template's native no-thinking prefix.
        self.assertEqual(qwen35.format_assistant_prefix(thinking=False), QWEN35_PREFIX_OFF)
        self.assertEqual(qwen3.format_assistant_prefix(thinking=False), QWEN3_PREFIX_OFF)
        self.assertEqual(qwen35.format_assistant_prefix(thinking=True), QWEN35_PREFIX_ON)
        self.assertEqual(qwen3.format_assistant_prefix(thinking=True), QWEN3_PREFIX_ON)
        # Qwen3.5 opens `<think>` in the prompt prefix; Qwen3 leaves it to the model.
        self.assertTrue(prefix_opens_thinking(qwen35.format_assistant_prefix(thinking=True)))
        self.assertFalse(prefix_opens_thinking(qwen35.format_assistant_prefix(thinking=False)))
        self.assertFalse(prefix_opens_thinking(qwen3.format_assistant_prefix(thinking=True)))
        self.assertFalse(prefix_opens_thinking(qwen3.format_assistant_prefix(thinking=False)))

    def test_effort_template_never_injects_synthetic_directive(self) -> None:
        mention_spec = detect_chat_template(
            _write_bundle(self.tmp / "effort_fmt", SYNTHETIC_EFFORT_TEMPLATE)
        )
        specs = [
            mention_spec,
            # Even a manually-set legacy flag must not synthesize a directive.
            ChatTemplateSpec(
                "chatml",
                "<|im_end|>",
                ("<|im_end|>", "<|im_start|>"),
                supports_reasoning_effort=True,
            ),
            ChatTemplateSpec(
                "llama3",
                "<|eot_id|>",
                ("<|eot_id|>",),
                supports_reasoning_effort=True,
            ),
            ChatTemplateSpec(
                "zephyr",
                "</s>",
                ("</s>",),
                supports_reasoning_effort=True,
            ),
            ChatTemplateSpec(
                "plain",
                "</s>",
                ("\nUser:",),
                supports_reasoning_effort=True,
            ),
        ]
        for spec in specs:
            high_first = spec.format_first_turn("SYS", "USER", effort="high")
            self.assertNotIn("Reasoning effort", high_first)
            self.assertNotIn("Reasoning effort", high_first.replace("SYS", ""))
            self.assertEqual(high_first, spec.format_first_turn("SYS", "USER"))
            high_next = spec.format_next_turn("USER", prev_closed=True, effort="high")
            self.assertNotIn("Reasoning effort", high_next)
            self.assertEqual(high_next, spec.format_next_turn("USER", prev_closed=True))
            full_high = spec.render_full_history(
                "SYS", [("u1", "a1"), ("u2", "a2")], next_user="u3", effort="high"
            )
            full_off = spec.render_full_history(
                "SYS", [("u1", "a1"), ("u2", "a2")], next_user="u3"
            )
            self.assertEqual(full_high, full_off)
            self.assertNotIn("Reasoning effort", full_high)
            self.assertEqual(
                spec.format_first_turn("SYS", "USER", effort="off"),
                spec.format_first_turn("SYS", "USER"),
            )
            with self.assertRaises(ValueError):
                spec.format_first_turn("SYS", "USER", effort="extreme")

    # ------------------------------------------------------------------ #
    # Response parsing                                                   #
    # ------------------------------------------------------------------ #
    def test_split_thinking_content_cases(self) -> None:
        self.assertEqual(
            split_thinking_content("<think>reasoning here</think>\nanswer"),
            ("reasoning here", "answer", True),
        )
        self.assertEqual(split_thinking_content("plain answer"), ("", "plain answer", False))
        self.assertEqual(split_thinking_content(" plain "), ("", " plain ", False))
        self.assertEqual(
            split_thinking_content("<think>still thinking"),
            ("still thinking", "", True),
        )
        self.assertEqual(
            split_thinking_content("<think>line 1\nline 2</think>\nline 3\nline 4"),
            ("line 1\nline 2", "line 3\nline 4", True),
        )
        self.assertEqual(
            split_thinking_content("step one</think>\nfinal"),
            ("step one", "final", True),
        )
        self.assertEqual(
            split_thinking_content("step one</think>\nfinal", prefix_open=True),
            ("step one", "final", True),
        )
        self.assertEqual(
            split_thinking_content("truncated thought", prefix_open=True),
            ("truncated thought", "", True),
        )
        self.assertEqual(
            split_thinking_content("plain answer", prefix_open=True),
            ("plain answer", "", True),
        )
        self.assertEqual(split_thinking_content(""), ("", "", False))
        self.assertEqual(split_thinking_content("partial <thi"), ("", "partial <thi", False))

    def test_base_session_send_separates_reasoning_and_rebuilds_raw(self) -> None:
        backend = _FakeBackend(response="<think>reason</think>\n<final>")
        cfg = ChatConfig(thinking=True, max_context_len=4096)
        session = self._make_session(
            QWEN35_TEMPLATE,
            cfg=cfg,
            backend=backend,
        )
        res = session.send("hello", stream=False)
        self.assertEqual(res["response"], "<final>")
        self.assertEqual(res["reasoning"], "reason")
        self.assertTrue(res["had_thinking"])
        self.assertEqual(session.turns[0].assistant, "<final>")
        self.assertEqual(session.turns[0].reasoning, "reason")
        self.assertEqual(session.turns[0].raw_assistant, "<think>reason</think>\n<final>")
        # First-turn prompt used thinking=True prefix.
        self.assertTrue(backend.encoded_texts[0].endswith(QWEN35_PREFIX_ON))

        # Raw assistant text (not just final answer) is used for KV rebuild.
        session._rebuild_kv_from_turns()
        self.assertIsNotNone(backend.rebuilt_ids)
        rebuilt_text = backend.encoded_texts[-1]
        self.assertIn("<think>reason</think>\n<final>", rebuilt_text)

        # Non-thinking response without tags remains unchanged.
        plain_backend = _FakeBackend(response="just answer")
        plain_session = self._make_session(
            PLAIN_QWEN25_TEMPLATE,
            cfg=ChatConfig(),
            backend=plain_backend,
        )
        plain_res = plain_session.send("hi", stream=False)
        self.assertEqual(plain_res["response"], "just answer")
        self.assertEqual(plain_res["reasoning"], "")
        self.assertFalse(plain_res["had_thinking"])

        # Thinking-off prompts keep plain responses unchanged.
        off_backend = _FakeBackend(response="just answer")
        off_session = self._make_session(
            QWEN35_TEMPLATE,
            cfg=ChatConfig(thinking=False, max_context_len=4096),
            backend=off_backend,
        )
        off_res = off_session.send("hi", stream=False)
        self.assertEqual(off_res["response"], "just answer")
        self.assertEqual(off_res["reasoning"], "")
        self.assertFalse(off_res["had_thinking"])
        self.assertTrue(off_backend.encoded_texts[0].endswith(QWEN35_PREFIX_OFF))

        # Closing-only output from an open-prefix prompt still splits cleanly.
        close_only_backend = _FakeBackend(response="step one</think>\nfinal answer")
        close_only_session = self._make_session(
            QWEN35_TEMPLATE,
            cfg=ChatConfig(thinking=True, max_context_len=4096),
            backend=close_only_backend,
        )
        close_only_res = close_only_session.send("hi", stream=False)
        self.assertEqual(close_only_res["response"], "final answer")
        self.assertEqual(close_only_res["reasoning"], "step one")
        self.assertTrue(close_only_res["had_thinking"])

        # Open-prefix prompt with truncated/unclosed tagless output is reasoning,
        # not answer, and history replay keeps the open `<think>\n` prefix.
        trunc_backend = _FakeBackend(response="truncated thought")
        trunc_session = self._make_session(
            QWEN35_TEMPLATE,
            cfg=ChatConfig(thinking=True, max_context_len=4096),
            backend=trunc_backend,
        )
        trunc_res = trunc_session.send("hi", stream=False)
        self.assertEqual(trunc_res["response"], "")
        self.assertEqual(trunc_res["reasoning"], "truncated thought")
        self.assertTrue(trunc_res["had_thinking"])
        self.assertEqual(trunc_session.turns[0].raw_assistant, "truncated thought")
        self.assertEqual(trunc_session.turns[0].assistant_prefix, QWEN35_PREFIX_ON)
        trunc_session._rebuild_kv_from_turns()
        self.assertIn(QWEN35_PREFIX_ON + "truncated thought", trunc_backend.encoded_texts[-1])

        # Qwen3 with thinking=True uses the plain prefix; model-emitted tags split.
        qwen3_backend = _FakeBackend(response="<think>q3 reason</think>\nq3 answer")
        qwen3_session = self._make_session(
            QWEN3_TEMPLATE,
            cfg=ChatConfig(thinking=True, max_context_len=4096),
            backend=qwen3_backend,
        )
        qwen3_res = qwen3_session.send("hi", stream=False)
        self.assertEqual(qwen3_res["response"], "q3 answer")
        self.assertEqual(qwen3_res["reasoning"], "q3 reason")
        self.assertTrue(qwen3_res["had_thinking"])
        self.assertTrue(qwen3_backend.encoded_texts[0].endswith(QWEN3_PREFIX_ON))
        self.assertEqual(qwen3_session.turns[0].assistant_prefix, QWEN3_PREFIX_ON)

    def test_streaming_filters_think_tags_and_reasoning(self) -> None:
        # Complete closing-only output with cross-chunk tags: no raw tag/reasoning leak.
        out = io.StringIO()
        backend = _StreamingFakeBackend(
            "reason</think>\nanswer",
            ("rea", "son</think", ">\nans", "wer"),
        )
        session = self._make_session(
            QWEN35_TEMPLATE,
            cfg=ChatConfig(thinking=True, max_context_len=4096),
            backend=backend,
        )
        with contextlib.redirect_stdout(out):
            res = session.send("hi", stream=True)
        text = out.getvalue()
        self.assertEqual(res["response"], "answer")
        self.assertEqual(res["reasoning"], "reason")
        self.assertNotIn("<think>", text)
        self.assertNotIn("</think>", text)
        self.assertNotIn("reason", text)
        self.assertIn("answer", text)

        # Truncated open-prefix reasoning leaks neither text nor tags.
        out_trunc = io.StringIO()
        trunc = _StreamingFakeBackend(
            "thinking forever", ("think", "ing forever")
        )
        session_trunc = self._make_session(
            QWEN35_TEMPLATE,
            cfg=ChatConfig(thinking=True, max_context_len=4096),
            backend=trunc,
        )
        with contextlib.redirect_stdout(out_trunc):
            res_trunc = session_trunc.send("hi", stream=True)
        self.assertEqual(res_trunc["response"], "")
        self.assertEqual(res_trunc["reasoning"], "thinking forever")
        self.assertNotIn("thinking", out_trunc.getvalue())
        self.assertNotIn("<think>", out_trunc.getvalue())

        # Model-emitted think block with thinking off is also filtered in the stream.
        out_model = io.StringIO()
        model_tags = _StreamingFakeBackend(
            "<think>secret</think>visible",
            ("<thi", "nk>sec", "ret</think>", "visible"),
        )
        session_model = self._make_session(
            QWEN35_TEMPLATE,
            cfg=ChatConfig(thinking=False, max_context_len=4096),
            backend=model_tags,
        )
        with contextlib.redirect_stdout(out_model):
            res_model = session_model.send("hi", stream=True)
        self.assertEqual(res_model["response"], "visible")
        self.assertEqual(res_model["reasoning"], "secret")
        self.assertNotIn("secret", out_model.getvalue())
        self.assertNotIn("<think>", out_model.getvalue())
        self.assertIn("visible", out_model.getvalue())

        # Plain output (no think tags) streams unchanged when thinking is off.
        out_plain = io.StringIO()
        plain = _StreamingFakeBackend("plain stream answer", ("plain ", "stream answer"))
        session_plain = self._make_session(
            PLAIN_QWEN25_TEMPLATE,
            cfg=ChatConfig(),
            backend=plain,
        )
        with contextlib.redirect_stdout(out_plain):
            res_plain = session_plain.send("hi", stream=True)
        self.assertEqual(res_plain["response"], "plain stream answer")
        self.assertIn("plain stream answer", out_plain.getvalue())

    # ------------------------------------------------------------------ #
    # REPL commands, help, stats                                         #
    # ------------------------------------------------------------------ #
    def test_help_text_lists_thinking_and_effort(self) -> None:
        self.assertIn("/thinking on|off|show|hide|status", HELP_TEXT)
        self.assertIn("/effort low|medium|high|off|status", HELP_TEXT)

    def test_thinking_commands_supported_model(self) -> None:
        session = self._make_session(QWEN35_TEMPLATE)
        events: list[dict] = []

        out = self._run_cmd("/thinking status", session, events)
        self.assertIn("thinking = off", out)
        self.assertIn("supported", out)
        self.assertIn(f"prefix_mode={THINKING_PREFIX_MODE_OPEN_ON_TRUE}", out)

        out = self._run_cmd("/thinking on", session, events)
        self.assertTrue(session.cfg.thinking)
        self.assertIn("thinking = on", out)
        self.assertEqual(events[-1]["command"], "/thinking")
        self.assertTrue(events[-1]["thinking"])
        self.assertEqual(
            events[-1]["prefix_mode"], THINKING_PREFIX_MODE_OPEN_ON_TRUE
        )

        out = self._run_cmd("/thinking off", session, events)
        self.assertFalse(session.cfg.thinking)
        self.assertIn("thinking = off", out)

        out = self._run_cmd("/thinking maybe", session, events)
        self.assertIn("Usage: /thinking", out)
        self.assertFalse(session.cfg.thinking)

    def test_effort_commands_unsupported_model_never_fakes(self) -> None:
        session = self._make_session(QWEN35_TEMPLATE)
        events: list[dict] = []
        out = self._run_cmd("/effort high", session, events)
        self.assertEqual(out.strip(), EFFORT_UNSUPPORTED_HINT)
        self.assertIn("reasoning_effort", out)
        self.assertIn("unsupported", out)
        self.assertIsNone(session.cfg.reasoning_effort)
        self.assertEqual(events[-1]["command"], "/effort")
        self.assertFalse(events[-1]["supported"])
        self.assertFalse(events[-1]["template_mentions_reasoning_effort"])
        self.assertEqual(events[-1]["reason"], "template_lacks_reasoning_effort")

        out = self._run_cmd("/effort status", session, events)
        self.assertIn("reasoning_effort = off", out)
        self.assertIn("unsupported", out)
        self.assertIn("lacks reasoning_effort", out)

    def test_thinking_and_effort_commands_unsupported_plain_model(self) -> None:
        session = self._make_session(PLAIN_QWEN25_TEMPLATE)
        events: list[dict] = []

        out = self._run_cmd("/thinking on", session, events)
        self.assertEqual(out.strip(), THINKING_UNSUPPORTED_HINT)
        self.assertIn("chat_template", out)
        self.assertIn("enable_thinking", out)
        self.assertFalse(session.cfg.thinking)
        self.assertFalse(events[-1]["supported"])

        out = self._run_cmd("/effort low", session, events)
        self.assertEqual(out.strip(), EFFORT_UNSUPPORTED_HINT)
        self.assertIsNone(session.cfg.reasoning_effort)
        self.assertFalse(events[-1]["supported"])

    def test_effort_commands_template_mentions_but_never_fakes(self) -> None:
        session = self._make_session(SYNTHETIC_EFFORT_TEMPLATE)
        events: list[dict] = []
        self.assertTrue(session.template.template_mentions_reasoning_effort)
        self.assertFalse(session.template.supports_reasoning_effort)

        for requested in ("low", "medium", "high"):
            out = self._run_cmd(f"/effort {requested}", session, events)
            self.assertEqual(out.strip(), EFFORT_TEMPLATE_UNSUPPORTED_HINT)
            self.assertIn("native template reasoning_effort rendering not implemented", out)
            self.assertIsNone(session.cfg.reasoning_effort)
            self.assertEqual(events[-1]["command"], "/effort")
            self.assertEqual(events[-1]["requested"], requested)
            self.assertFalse(events[-1]["supported"])
            self.assertTrue(events[-1]["template_mentions_reasoning_effort"])
            self.assertEqual(
                events[-1]["reason"], "native_template_rendering_not_implemented"
            )

        out = self._run_cmd("/effort off", session, events)
        self.assertIn("reasoning_effort = off", out)
        self.assertIn("unsupported", out)
        self.assertIsNone(session.cfg.reasoning_effort)
        self.assertFalse(events[-1]["supported"])

        out = self._run_cmd("/effort status", session, events)
        self.assertIn("reasoning_effort = off", out)
        self.assertIn("unsupported", out)
        self.assertIn("native template rendering is not implemented", out)

        out = self._run_cmd("/effort extreme", session, events)
        self.assertIn("Usage: /effort", out)
        self.assertIsNone(session.cfg.reasoning_effort)

        # Direct ChatConfig with unsupported effort is normalized away truthfully.
        direct = self._make_session(
            SYNTHETIC_EFFORT_TEMPLATE, cfg=ChatConfig(reasoning_effort="high")
        )
        self.assertIsNone(direct.cfg.reasoning_effort)

    def test_stats_reports_capabilities(self) -> None:
        session = self._make_session(QWEN35_TEMPLATE, cfg=ChatConfig(thinking=True))
        st = session.stats()
        self.assertTrue(st["thinking"])
        self.assertIsNone(st["reasoning_effort"])
        self.assertTrue(st["supports_thinking"])
        self.assertFalse(st["supports_reasoning_effort"])
        self.assertFalse(st["template_mentions_reasoning_effort"])
        self.assertEqual(st["thinking_prefix_mode"], THINKING_PREFIX_MODE_OPEN_ON_TRUE)
        self.assertEqual(st["template_capabilities"]["family"], "chatml")
        self.assertTrue(st["template_capabilities"]["supports_thinking"])
        self.assertFalse(st["template_capabilities"]["supports_reasoning_effort"])
        self.assertEqual(
            st["template_capabilities"]["thinking_prefix_mode"],
            THINKING_PREFIX_MODE_OPEN_ON_TRUE,
        )

        mention_session = self._make_session(SYNTHETIC_EFFORT_TEMPLATE)
        mention_st = mention_session.stats()
        self.assertFalse(mention_st["supports_reasoning_effort"])
        self.assertTrue(mention_st["template_mentions_reasoning_effort"])
        self.assertIsNone(mention_st["reasoning_effort"])
        self.assertFalse(mention_st["template_capabilities"]["supports_reasoning_effort"])
        self.assertTrue(
            mention_st["template_capabilities"]["template_mentions_reasoning_effort"]
        )

    def test_normalize_and_resolve_helpers(self) -> None:
        self.assertEqual(normalize_reasoning_effort("HIGH"), "high")
        self.assertEqual(normalize_reasoning_effort("medium"), "medium")
        self.assertIsNone(normalize_reasoning_effort("off"))
        self.assertIsNone(normalize_reasoning_effort(""))
        self.assertIsNone(normalize_reasoning_effort(None))
        with self.assertRaises(ValueError):
            normalize_reasoning_effort("extreme")
        with self.assertRaises(ValueError):
            normalize_reasoning_effort("none")
        with self.assertRaises(ValueError):
            normalize_reasoning_effort("auto")

        self.assertEqual(ChatConfig(reasoning_effort=" HIGH ").reasoning_effort, "high")
        self.assertIsNone(ChatConfig(reasoning_effort="off").reasoning_effort)
        self.assertIsNone(ChatConfig(reasoning_effort="").reasoning_effort)
        self.assertTrue(ChatConfig(thinking=1).thinking)
        with self.assertRaises(ValueError):
            ChatConfig(reasoning_effort="extreme")
        with self.assertRaises(ValueError):
            ChatConfig(reasoning_effort="none")

        plain = ChatTemplateSpec("chatml", "<|im_end|>", ("<|im_end|>",))
        thinking, effort, hints = resolve_capability_settings(
            plain, thinking=True, effort="high"
        )
        self.assertFalse(thinking)
        self.assertIsNone(effort)
        self.assertEqual(hints, [THINKING_UNSUPPORTED_HINT, EFFORT_UNSUPPORTED_HINT])

        mention = detect_chat_template(
            _write_bundle(self.tmp / "resolve_mention", SYNTHETIC_EFFORT_TEMPLATE)
        )
        thinking, effort, hints = resolve_capability_settings(
            mention, thinking=False, effort="high"
        )
        self.assertFalse(thinking)
        self.assertIsNone(effort)
        self.assertEqual(hints, [EFFORT_TEMPLATE_UNSUPPORTED_HINT])

        qwen35 = detect_chat_template(_write_bundle(self.tmp / "resolve_q35", QWEN35_TEMPLATE))
        thinking, effort, hints = resolve_capability_settings(
            qwen35, thinking=True, effort="off"
        )
        self.assertTrue(thinking)
        self.assertIsNone(effort)
        self.assertEqual(hints, [])

        thinking, effort, hints = resolve_capability_settings(
            qwen35, thinking=True, effort="high"
        )
        self.assertTrue(thinking)
        self.assertIsNone(effort)
        self.assertEqual(hints, [EFFORT_UNSUPPORTED_HINT])

    # ------------------------------------------------------------------ #
    # CLI parser & shared formatter                                      #
    # ------------------------------------------------------------------ #
    def test_build_chat_arg_parser_thinking_and_effort(self) -> None:
        parser = build_unified_arg_parser()
        base = ["--bundle-dir", str(self.tmp / "b"), "--plugin", str(self.tmp / "p.so")]
        args = parser.parse_args(base)
        self.assertIsNone(args.thinking)
        self.assertIsNone(args.effort)
        self.assertEqual(_VALID_REASONING_EFFORTS, ("low", "medium", "high", "off"))

        args = parser.parse_args(base + ["--thinking"])
        self.assertTrue(args.thinking)
        args = parser.parse_args(base + ["--no-thinking"])
        self.assertFalse(args.thinking)
        args = parser.parse_args(base + ["--effort", "HIGH"])
        self.assertEqual(args.effort, "high")

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit):
                parser.parse_args(base + ["--thinking", "--no-thinking"])
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(base + ["--effort", "extreme"])

    def test_mid_chat_thinking_toggle_preserves_per_turn_history(self) -> None:
        backend = _FakeBackend(response="reason1</think>\nanswer1")
        cfg = ChatConfig(system_prompt="SYS", thinking=True, max_context_len=4096)
        session = self._make_session(QWEN35_TEMPLATE, cfg=cfg, backend=backend)
        res1 = session.send("q1", stream=False)
        self.assertEqual(res1["response"], "answer1")
        self.assertEqual(res1["reasoning"], "reason1")
        self.assertTrue(session.turns[0].thinking)
        self.assertEqual(session.turns[0].assistant_prefix, QWEN35_PREFIX_ON)
        self.assertIsNone(session.turns[0].reasoning_effort)
        self.assertTrue(session.turns[0].prefix_open)

        events: list[dict] = []
        self._run_cmd("/thinking off", session, events)
        self.assertFalse(session.cfg.thinking)
        backend.response = "answer2"
        res2 = session.send("q2", stream=False)
        self.assertEqual(res2["response"], "answer2")
        self.assertFalse(session.turns[1].thinking)
        self.assertEqual(session.turns[1].assistant_prefix, QWEN35_PREFIX_OFF)
        self.assertFalse(session.turns[1].prefix_open)
        # The new turn's live delta uses the current (off) prefix.
        self.assertTrue(backend.encoded_texts[-1].endswith(QWEN35_PREFIX_OFF))

        # Rebuild while current thinking is off must still render turn 1 with the
        # recorded ON prefix and turn 2 with the recorded OFF prefix.
        session._rebuild_kv_from_turns()
        expected2 = (
            f"<|im_start|>system\nSYS<|im_end|>\n"
            f"<|im_start|>user\nq1<|im_end|>\n{QWEN35_PREFIX_ON}reason1</think>\nanswer1"
            f"<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n{QWEN35_PREFIX_OFF}answer2"
        )
        self.assertEqual(backend.encoded_texts[-1], expected2)

        # Toggle back on: turn 3 uses ON, rebuild keeps mixed per-turn prefixes.
        self._run_cmd("/thinking on", session, events)
        self.assertTrue(session.cfg.thinking)
        backend.response = "reason3</think>\nanswer3"
        session.send("q3", stream=False)
        self.assertTrue(session.turns[2].thinking)
        self.assertEqual(session.turns[2].assistant_prefix, QWEN35_PREFIX_ON)
        self.assertTrue(backend.encoded_texts[-1].endswith(QWEN35_PREFIX_ON))
        session._rebuild_kv_from_turns()
        expected3 = (
            expected2
            + f"<|im_end|>\n<|im_start|>user\nq3<|im_end|>\n"
            + f"{QWEN35_PREFIX_ON}reason3</think>\nanswer3"
        )
        self.assertEqual(backend.encoded_texts[-1], expected3)

        # Next-user rendering uses the current setting while keeping old prefixes.
        rendered_next = session._render_records_history(session.turns, next_user="q4")
        self.assertEqual(
            rendered_next,
            expected3
            + f"<|im_end|>\n<|im_start|>user\nq4<|im_end|>\n{QWEN35_PREFIX_ON}",
        )

        # Legacy-constructed ChatTurnRecord defaults remain backward-compatible.
        legacy = ChatTurnRecord(user="u", assistant="a", backend_snapshot=None)
        self.assertFalse(legacy.thinking)
        self.assertIsNone(legacy.reasoning_effort)
        self.assertEqual(legacy.assistant_prefix, "")
        self.assertEqual(legacy.context_assistant, "a")
        self.assertFalse(legacy.prefix_open)

    def test_eviction_rebuild_uses_recorded_per_turn_thinking(self) -> None:
        backend = _FakeBackend(response="r1</think>\nA1")
        cfg = ChatConfig(
            system_prompt="SYS",
            thinking=True,
            max_new_tokens=1,
            max_context_len=200,
        )
        session = self._make_session(QWEN35_TEMPLATE, cfg=cfg, backend=backend)
        session.send("q1", stream=False)
        events: list[dict] = []
        self._run_cmd("/thinking off", session, events)
        backend.response = "A2"
        session.send("q2", stream=False)
        self._run_cmd("/thinking on", session, events)
        # Force compaction with a tiny context budget and inspect the rendered
        # history text: whatever kept turns survive must keep their own settings
        # (current setting is ON, so a revived turn-2 must still use OFF prefix).
        session.cfg.max_context_len = 32
        delta_ids, evicted = session._ensure_context_capacity("q3")
        self.assertGreaterEqual(evicted, 1)
        self.assertTrue(delta_ids)
        full_render = backend.encoded_texts[-1]
        self.assertIn(f"{QWEN35_PREFIX_OFF}A2", full_render)
        self.assertTrue(full_render.endswith(f"<|im_start|>user\nq3<|im_end|>\n{QWEN35_PREFIX_ON}"))
        # Turn 1 was evicted, kept turn 2 retains its recorded OFF prefix even
        # though the current setting is ON.
        self.assertNotIn("q1", full_render)

    def test_format_chat_prompt_passes_thinking_and_effort(self) -> None:
        qwen35_dir = _write_bundle(self.tmp / "fmt_qwen35", QWEN35_TEMPLATE)
        on_prompt = format_chat_prompt("hi", qwen35_dir, thinking=True)
        off_prompt = format_chat_prompt("hi", qwen35_dir, thinking=False)
        self.assertTrue(on_prompt.endswith(QWEN35_PREFIX_ON))
        self.assertTrue(off_prompt.endswith(QWEN35_PREFIX_OFF))
        self.assertEqual(format_chat_prompt("raw hi", qwen35_dir, raw_prompt=True), "raw hi")

        qwen3_dir = _write_bundle(self.tmp / "fmt_qwen3", QWEN3_TEMPLATE)
        qwen3_on = format_chat_prompt("hi", qwen3_dir, thinking=True)
        qwen3_off = format_chat_prompt("hi", qwen3_dir, thinking=False)
        qwen3_default = format_chat_prompt("hi", qwen3_dir)
        self.assertTrue(qwen3_on.endswith(QWEN3_PREFIX_ON))
        self.assertTrue(qwen3_off.endswith(QWEN3_PREFIX_OFF))
        self.assertEqual(qwen3_default, qwen3_off)
        self.assertNotEqual(qwen3_on, qwen3_off)

        plain_dir = _write_bundle(self.tmp / "fmt_plain", PLAIN_QWEN25_TEMPLATE)
        plain_on = format_chat_prompt("hi", plain_dir, thinking=True)
        plain_default = format_chat_prompt("hi", plain_dir)
        self.assertEqual(plain_on, plain_default)
        self.assertTrue(plain_on.endswith("<|im_start|>assistant\n"))

        effort_dir = _write_bundle(self.tmp / "fmt_effort", SYNTHETIC_EFFORT_TEMPLATE)
        effort_default = format_chat_prompt("hi", effort_dir)
        effort_prompt = format_chat_prompt("hi", effort_dir, effort="high")
        self.assertEqual(effort_prompt, effort_default)
        self.assertNotIn("Reasoning effort", effort_prompt)
        with self.assertRaises(ValueError):
            format_chat_prompt("hi", effort_dir, effort="extreme")


if __name__ == "__main__":
    unittest.main()
