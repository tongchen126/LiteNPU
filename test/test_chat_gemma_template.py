#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 5B tests for the Gemma chat-template family.

Covers:
  * `detect_chat_template()` recognition of the Gemma `<start_of_turn>` /
    `<end_of_turn>` template family (with `template_owns_special_tokens=True`
    and truthful unsupported thinking/effort capability flags).
  * Exact first-turn / next-turn / full-history prompt formatting matching the
    official Gemma template (`<bos>`, system prompt prepended to the first user
    turn content as `{system}\\n\\n{user}`, trimmed user/assistant content,
    `<start_of_turn>model\\n` generation prompt).
  * Single-BOS, single-token special encoding via `encode_hf_ids(...,
    add_special_tokens=False)` on template-owned prompts (simulated tokenizer
    post-processor that auto-prepends BOS when enabled).
  * `/thinking` and `/effort` truthful unsupported hints (no state mutation),
    plus `<think>...</think>` response splitting when a model emits literal
    tags despite lacking template thinking controls.
  * `format_chat_prompt()` single-turn integration.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from litenpu.common import get_build_dir
from litenpu.software.llm.common.streaming import split_thinking_content
from litenpu.software.llm.common.tokenizer import (
    ChatTemplateSpec,
    EFFORT_UNSUPPORTED_HINT,
    THINKING_UNSUPPORTED_HINT,
    detect_chat_template,
    encode_hf_ids,
    format_chat_prompt,
)
from litenpu.software.llm.frontend.chat_session import (
    BaseChatSession,
    ChatConfig,
    handle_chat_command,
)


# Representative official Gemma3 `tokenizer_config.json` template shape:
# explicit BOS, optional system prompt prepended to the first user turn as
# `{system}\n\n{user}` (literal text, no `<system>` token), `user`/`model` role markers, `| trim` on message content, and
# a trailing `<start_of_turn>model\n` generation prompt. No enable_thinking /
# reasoning_effort branch.
GEMMA_TEMPLATE = (
    "{{ bos_token }}"
    "{%- if messages[0]['role'] == 'system' -%}"
    "    {%- set first_user_prefix = messages[0]['content'] + '\\n\\n' -%}"
    "    {%- set loop_messages = messages[1:] -%}"
    "{%- else -%}"
    "    {%- set first_user_prefix = \"\" -%}"
    "    {%- set loop_messages = messages -%}"
    "{%- endif -%}"
    "{%- for message in loop_messages -%}"
    "    {%- if message['role'] == 'assistant' -%}"
    "        {%- set role = \"model\" -%}"
    "    {%- else -%}"
    "        {%- set role = message['role'] -%}"
    "    {%- endif -%}"
    "    {{ '<start_of_turn>' + role + '\\n' + (first_user_prefix if loop.first else \"\") }}"
    "    {{ message['content'] | trim }}"
    "    {{ '<end_of_turn>\\n' }}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "    {{'<start_of_turn>model\\n'}}"
    "{%- endif -%}"
)

GEMMA_FIRST_WITH_SYSTEM = (
    "<bos><start_of_turn>user\nSYS\n\nUSER<end_of_turn>\n"
    "<start_of_turn>model\n"
)
GEMMA_FIRST_NO_SYSTEM = (
    "<bos><start_of_turn>user\nUSER<end_of_turn>\n"
    "<start_of_turn>model\n"
)
GEMMA_ASSISTANT_PREFIX = "<start_of_turn>model\n"


def _write_bundle(path: Path, chat_template: str) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": chat_template}),
        encoding="utf-8",
    )
    return path


class _FakeGemmaTokenizer:
    """Minimal legacy-HF tokenizer with Gemma special tokens and auto-BOS post-processor."""

    _SPECIALS = (
        ("<bos>", 2),
        ("<start_of_turn>", 105),
        ("<end_of_turn>", 106),
    )

    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []

    def encode(self, text: str, add_special_tokens: bool = True):
        self.calls.append((text, bool(add_special_tokens)))
        ids: list[int] = [2] if add_special_tokens else []
        pos = 0
        while pos < len(text):
            for token, token_id in self._SPECIALS:
                if text.startswith(token, pos):
                    ids.append(token_id)
                    pos += len(token)
                    break
            else:
                ids.append(300 + (ord(text[pos]) % 97))
                pos += 1
        return type("_Encoding", (), {"ids": ids})()


class _FakeBackend:
    def __init__(self, response: str = "answer") -> None:
        self.manifest = {"repo_id": "gemma3-1b", "estimated_vram_1x_bytes": 1024}
        self.load_s = 0.0
        self.vram_allocated_mib = None
        self.device_name = None
        self.kv = 0
        self.response = response
        self.encoded_texts: list[str] = []

    def __enter__(self):
        return self

    def close(self) -> None:
        pass

    def __exit__(self, *args: object) -> None:
        self.close()

    def query_hw_telemetry(self):
        return None

    def set_template_spec(self, spec) -> None:
        self.template = spec

    def encode(self, text: str) -> list[int]:
        self.encoded_texts.append(text)
        return [1] * max(1, len(text) // 8)

    def decode(self, ids: list[int]) -> str:
        return ""

    def token_to_id(self, tok_str: str) -> int | None:
        return {"<end_of_turn>": 106, "<start_of_turn>": 105}.get(tok_str)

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
        self.kv = len(full_ids)

    def prev_turn_closed(self, turn_end_tok_id: int | None) -> bool:
        return False

    def on_sampling_updated(self) -> None:
        pass

    def kv_stats(self) -> dict:
        return {
            "kv_tokens": self.kv,
            "kv_cached_tokens": self.kv,
            "kv_ram_mib": 0.0,
            "kv_dtype": "float16",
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


class TestChatGemmaTemplate(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(get_build_dir()) / "test_chat_gemma_template"
        root.mkdir(parents=True, exist_ok=True)
        self._td = tempfile.TemporaryDirectory(dir=str(root))
        self.tmp = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _make_session(
        self,
        *,
        cfg: ChatConfig | None = None,
        backend: _FakeBackend | None = None,
    ) -> BaseChatSession:
        bundle = _write_bundle(self.tmp / "bundle_gemma", GEMMA_TEMPLATE)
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

    def test_detect_gemma_template_capabilities(self) -> None:
        bundle = _write_bundle(self.tmp / "detect_gemma", GEMMA_TEMPLATE)
        spec = detect_chat_template(bundle)
        self.assertEqual(spec.family, "gemma")
        self.assertEqual(spec.turn_end_token, "<end_of_turn>")
        self.assertEqual(spec.stop_strings, ("<end_of_turn>", "<start_of_turn>"))
        self.assertFalse(spec.supports_thinking)
        self.assertFalse(spec.supports_reasoning_effort)
        self.assertFalse(spec.template_mentions_reasoning_effort)
        self.assertTrue(spec.template_owns_special_tokens)

    def test_gemma_prompt_formatting_first_next_history(self) -> None:
        spec = detect_chat_template(_write_bundle(self.tmp / "fmt_gemma", GEMMA_TEMPLATE))
        self.assertEqual(spec.format_first_turn("SYS", "USER"), GEMMA_FIRST_WITH_SYSTEM)
        self.assertEqual(spec.format_first_turn("", "USER"), GEMMA_FIRST_NO_SYSTEM)
        # Official template applies `| trim` to user and assistant message content.
        self.assertEqual(
            spec.format_first_turn("SYS", "  USER \n"),
            GEMMA_FIRST_WITH_SYSTEM,
        )
        self.assertEqual(spec.format_assistant_prefix(), GEMMA_ASSISTANT_PREFIX)
        self.assertEqual(
            spec.format_assistant_prefix(thinking=True, effort="high"),
            GEMMA_ASSISTANT_PREFIX,
        )
        self.assertEqual(
            spec.format_next_turn("NEXT", prev_closed=False),
            "<end_of_turn>\n<start_of_turn>user\nNEXT<end_of_turn>\n"
            "<start_of_turn>model\n",
        )
        self.assertEqual(
            spec.format_next_turn("NEXT", prev_closed=True),
            "\n<start_of_turn>user\nNEXT<end_of_turn>\n<start_of_turn>model\n",
        )
        self.assertEqual(
            spec.format_next_turn("NEXT", prev_closed=False, thinking=True, effort="high"),
            spec.format_next_turn("NEXT", prev_closed=False),
        )
        rendered = spec.render_full_history(
            "SYS",
            [("u1", "a1\n"), ("u2", "a2")],
            next_user="u3",
            thinking=True,
            effort="high",
        )
        self.assertEqual(
            rendered,
            "<bos><start_of_turn>user\nSYS\n\nu1<end_of_turn>\n"
            "<start_of_turn>model\na1<end_of_turn>\n"
            "<start_of_turn>user\nu2<end_of_turn>\n"
            "<start_of_turn>model\na2<end_of_turn>\n"
            "<start_of_turn>user\nu3<end_of_turn>\n"
            "<start_of_turn>model\n",
        )
        # effort="extreme" is always rejected even for unsupported templates.
        with self.assertRaises(ValueError):
            spec.format_first_turn("SYS", "USER", effort="extreme")

    def test_gemma_special_token_encoding_single_bos_single_tokens(self) -> None:
        spec = detect_chat_template(_write_bundle(self.tmp / "enc_gemma", GEMMA_TEMPLATE))
        tok = _FakeGemmaTokenizer()
        prompt = spec.format_first_turn("SYS", "What is 2+2?")
        ids = encode_hf_ids(
            tok,
            prompt,
            add_special_tokens=not spec.template_owns_special_tokens,
        )
        # Template owns BOS: encoding suppresses the tokenizer post-processor BOS.
        self.assertEqual(tok.calls[-1], (prompt, False))
        self.assertEqual(ids.count(2), 1)
        self.assertEqual(ids[0], 2)
        self.assertIn(105, ids)
        self.assertIn(106, ids)
        # Each role/BOS marker is a single token, never split.
        self.assertEqual(ids.count(105), 2)  # user + model generation prompt
        self.assertEqual(ids.count(106), 1)

        # Naive default encoding would duplicate the template-emitted BOS.
        naive_ids = encode_hf_ids(tok, prompt, add_special_tokens=True)
        self.assertEqual(naive_ids.count(2), 2)

        # Subsequent-turn delta owns no BOS and must not add one.
        delta = spec.format_next_turn("NEXT", prev_closed=False)
        delta_ids = encode_hf_ids(tok, delta, add_special_tokens=False)
        self.assertNotIn(2, delta_ids)
        self.assertEqual(delta_ids.count(105), 2)
        self.assertEqual(delta_ids.count(106), 2)

        # Full-history rebuild owns exactly one BOS.
        full = spec.render_full_history("SYS", [("u1", "a1")], next_user="u2")
        full_ids = encode_hf_ids(tok, full, add_special_tokens=False)
        self.assertEqual(full_ids.count(2), 1)

    def test_gemma_capability_commands_truthful_and_think_parser_works(self) -> None:
        backend = _FakeBackend(response="<think>2+2 is 4</think>\n4")
        session = self._make_session(
            cfg=ChatConfig(system_prompt="SYS", max_new_tokens=2, max_context_len=4096),
            backend=backend,
        )
        session.__enter__()
        self.addCleanup(session.close)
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

        res = session.send("What is 2+2?", stream=False)
        self.assertEqual(backend.encoded_texts[0], GEMMA_FIRST_WITH_SYSTEM.replace("USER", "What is 2+2?"))
        self.assertEqual(res["reasoning"], "2+2 is 4")
        self.assertEqual(res["response"], "4")
        self.assertTrue(res["had_thinking"])
        self.assertEqual(session.template.family, "gemma")
        self.assertEqual(session.stats()["template"], "gemma")
        self.assertEqual(session.turn_end_tok_id, 106)

        # Direct construction also clears unsupported capability state.
        direct = self._make_session(
            cfg=ChatConfig(system_prompt="SYS", thinking=True, reasoning_effort="high")
        )
        self.assertFalse(direct.cfg.thinking)
        self.assertIsNone(direct.cfg.reasoning_effort)
        self.assertFalse(direct.stats()["supports_thinking"])
        self.assertFalse(direct.stats()["supports_reasoning_effort"])
        self.assertFalse(direct.stats()["template_mentions_reasoning_effort"])

    def test_gemma_think_split_parser_plain_and_tagged(self) -> None:
        self.assertEqual(
            split_thinking_content("<think>r</think>\nanswer"),
            ("r", "answer", True),
        )
        self.assertEqual(split_thinking_content("plain answer"), ("", "plain answer", False))

    def test_gemma_format_chat_prompt(self) -> None:
        bundle = _write_bundle(self.tmp / "fmt_prompt_gemma", GEMMA_TEMPLATE)
        prompt = format_chat_prompt("What is 2+2?", bundle)
        self.assertEqual(
            prompt,
            "<bos><start_of_turn>user\n"
            f"{ChatConfig().system_prompt}\n\nWhat is 2+2?<end_of_turn>\n"
            "<start_of_turn>model\n",
        )
        self.assertEqual(
            format_chat_prompt("What is 2+2?", bundle, thinking=True, effort="high"),
            prompt,
        )
        self.assertEqual(format_chat_prompt("raw prompt", bundle, raw_prompt=True), "raw prompt")

    def test_manual_spec_gemma_family_behavior(self) -> None:
        spec = ChatTemplateSpec(
            "gemma",
            "<end_of_turn>",
            ("<end_of_turn>", "<start_of_turn>"),
            template_owns_special_tokens=True,
        )
        self.assertEqual(spec.format_first_turn("SYS", "USER"), GEMMA_FIRST_WITH_SYSTEM)
        self.assertEqual(spec.format_first_turn("", "USER"), GEMMA_FIRST_NO_SYSTEM)


if __name__ == "__main__":
    unittest.main()
