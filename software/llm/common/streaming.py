#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Pure-stdlib streaming text filters, `<think>` separation, stop-string & formatting helpers.

Strict leaf module for `software/llm/common/`:
  * Uses ONLY Python standard library (ZERO imports of `numpy`, `onnx`,
    `onnxruntime`, `onnxruntime_genai`, `cv2`, `fastapi`, `uvicorn`).
  * `ThinkingStreamFilter` supports both stdout/stream wrapping (hidden or
    ANSI-dimmed reasoning) and structured callback delivery
    `on_delta(chunk, kind)` with `kind in ("answer", "reasoning")` for SSE/API
    frontends without touching `sys.stdout`.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence


_ANSI_DIM = "\x1b[2m"
_ANSI_RESET = "\x1b[0m"
_REPLACEMENT_CHAR = "\ufffd"


def format_bytes(num_bytes: int | float | None) -> str:
    """Format a byte count as a human-readable binary-prefixed string (B/KiB/MiB/GiB)."""
    if num_bytes is None:
        return "n/a"
    val = float(num_bytes)
    sign = "-" if val < 0 else ""
    mag = abs(val)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if mag < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{sign}{int(round(mag))} B"
            return f"{sign}{mag:.2f} {unit}"
        mag /= 1024.0
    return f"{sign}{mag:.2f} TiB"


def prefix_opens_thinking(prefix: str) -> bool:
    """Return True if an assistant generation prefix leaves `<think>` open."""
    return prefix.rfind("<think>") > prefix.rfind("</think>")


def split_thinking_content(
    text: str,
    *,
    prefix_open: bool = False,
) -> tuple[str, str, bool]:
    """Split `<think>...</think>` reasoning from final assistant answer text.

    Returns `(reasoning, answer, had_think)`. Plain text without think markers
    is returned unchanged as `answer` (`reasoning == ""`, `had_think == False`),
    preserving legacy behavior. Handles complete `<think>...</think>` blocks,
    closing-only output (`reasoning</think>answer`, produced when the assistant
    prompt already emitted `<think>\n`), and unclosed `<think>` tags (including
    truncated streaming output when `prefix_open=True`). Partial tag text never
    raises and is treated as plain content.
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


def trim_stop_strings(text: str, stops: Sequence[str]) -> tuple[str, bool]:
    """Trim `text` at the first matched stop string and report whether a stop hit."""
    for st in stops:
        if not st:
            continue
        pos = text.find(st)
        if pos >= 0:
            return text[:pos], True
    return text, False


def clean_prefix_token_count(
    decode_fn: Callable[[list[int]], str],
    generated_ids: list[int],
    trimmed_text: str,
) -> int:
    """Return the largest prefix length `k` whose decoded text is a prefix of `trimmed_text`."""
    for k in range(len(generated_ids), 0, -1):
        if trimmed_text.startswith(decode_fn(generated_ids[:k])):
            return k
    return 0


def stream_holdback_chars(stops: Sequence[str]) -> int:
    """Minimum trailing character holdback so stop strings never partially leak to output."""
    return max((len(s) for s in stops if s), default=1) - 1


def compute_utf8_safe_delta(
    prev_emitted_len: int,
    full_text: str,
    *,
    final: bool = False,
) -> tuple[str, int]:
    """Return `(delta, new_emitted_len)` holding back trailing incomplete UTF-8 U+FFFD chars."""
    if len(full_text) <= prev_emitted_len:
        return "", prev_emitted_len
    delta = full_text[prev_emitted_len:]
    if not final and _REPLACEMENT_CHAR in delta:
        cut = delta.find(_REPLACEMENT_CHAR)
        delta = delta[:cut]
    return delta, prev_emitted_len + len(delta)


class ThinkingStreamFilter:
    """Filter and route `<think>...</think>` reasoning vs final answer chunks.

    Supports two composable modes:
      1. **Stream-wrapping mode** (`stream=<file-like>`):
         * `show_thinking=False` (default): hides `<think>` / `</think>` literals
           and reasoning content so streamed stdout matches the split final
           answer (`res["response"]`), matching legacy `_ThinkingStreamFilter`.
         * `show_thinking=True`: streams reasoning chunks to `stream`, wrapped
           in ANSI dim styling (`\\x1b[2m...\\x1b[0m`) when `dim_thinking=True`
           and ANSI styling is enabled (auto-detected via `stream.isatty()` or
           overridden with `ansi_style=True/False`).
      2. **Structured callback mode** (`on_delta=Callable[[str, str], None]`):
         * Invokes `on_delta(chunk, kind)` with `kind == "reasoning"` for
           reasoning body text and `kind == "answer"` for answer text (tag
           literals `<think>` / `</think>` are never emitted).
         * When `stream=None`, never touches `sys.stdout`.

    Partial `<think>` / `</think>` tags split across chunk boundaries are held
    back and resolved once enough characters arrive or flushed cleanly on
    `close()`.
    """

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(
        self,
        stream: Any = None,
        *,
        prefix_open: bool = False,
        show_thinking: bool = False,
        dim_thinking: bool = True,
        on_delta: Callable[[str, str], None] | None = None,
        ansi_style: bool | None = None,
    ) -> None:
        self._stream = stream
        self._in_think = bool(prefix_open)
        self._show_thinking = bool(show_thinking)
        self._dim_thinking = bool(dim_thinking)
        self._on_delta = on_delta
        if ansi_style is not None:
            self._use_ansi = bool(ansi_style) and self._dim_thinking
        elif stream is not None and self._dim_thinking:
            isatty_fn = getattr(stream, "isatty", None)
            try:
                self._use_ansi = bool(callable(isatty_fn) and isatty_fn())
            except Exception:
                self._use_ansi = False
        else:
            self._use_ansi = False
        self._ansi_dim_active = False
        self._pending = ""
        self._wrote = False
        self._wrote_reasoning = False
        self._closed = False

    @property
    def in_thinking(self) -> bool:
        return self._in_think

    @property
    def wrote_answer(self) -> bool:
        return self._wrote

    @property
    def wrote_reasoning(self) -> bool:
        return self._wrote_reasoning

    @staticmethod
    def _suffix_prefix(text: str, tags: tuple[str, ...]) -> str:
        max_len = min(len(text), max(len(t) for t in tags) - 1)
        for n in range(max_len, 0, -1):
            suffix = text[-n:]
            if any(t.startswith(suffix) for t in tags):
                return suffix
        return ""

    def _exit_ansi_dim(self) -> None:
        if self._ansi_dim_active and self._stream is not None:
            self._stream.write(_ANSI_RESET)
            self._ansi_dim_active = False

    def _emit_answer(self, text: str) -> None:
        if not text:
            return
        self._wrote = True
        if self._stream is not None:
            self._exit_ansi_dim()
            self._stream.write(text)
        if self._on_delta is not None:
            self._on_delta(text, "answer")

    def _emit_reasoning(self, text: str) -> None:
        if not text:
            return
        self._wrote_reasoning = True
        if self._stream is not None and self._show_thinking:
            if self._use_ansi and not self._ansi_dim_active:
                self._stream.write(_ANSI_DIM)
                self._ansi_dim_active = True
            self._stream.write(text)
        if self._on_delta is not None:
            self._on_delta(text, "reasoning")

    def write(self, text: str) -> int:
        if not text:
            return 0
        self._pending += text
        while self._pending:
            if self._in_think:
                close_idx = self._pending.find(self._CLOSE)
                if close_idx >= 0:
                    if close_idx > 0:
                        self._emit_reasoning(self._pending[:close_idx])
                    self._pending = self._pending[close_idx + len(self._CLOSE) :]
                    self._in_think = False
                    self._exit_ansi_dim()
                    continue
                suffix = self._suffix_prefix(self._pending, (self._CLOSE,))
                emit_len = len(self._pending) - len(suffix)
                if emit_len > 0:
                    self._emit_reasoning(self._pending[:emit_len])
                self._pending = suffix
                break
            open_idx = self._pending.find(self._OPEN)
            close_idx = self._pending.find(self._CLOSE)
            candidates = [
                (pos, tag)
                for pos, tag in ((open_idx, self._OPEN), (close_idx, self._CLOSE))
                if pos >= 0
            ]
            if candidates:
                pos, tag = min(candidates, key=lambda item: item[0])
                self._emit_answer(self._pending[:pos])
                if tag == self._OPEN:
                    self._in_think = True
                self._pending = self._pending[pos + len(tag) :]
                continue
            suffix = self._suffix_prefix(self._pending, (self._OPEN, self._CLOSE))
            emit_len = len(self._pending) - len(suffix)
            if emit_len > 0:
                self._emit_answer(self._pending[:emit_len])
            self._pending = suffix
            break
        self.flush()
        return len(text)

    def flush(self) -> None:
        if self._stream is not None:
            try:
                self._stream.flush()
            except Exception:
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._in_think:
            if self._pending:
                if self._show_thinking or self._on_delta is not None:
                    self._emit_reasoning(self._pending)
                self._pending = ""
            self._exit_ansi_dim()
            if self._stream is not None and not self._show_thinking:
                # Drop incomplete reasoning text; terminate the assistant prompt line
                # (the backend's trailing newline was suppressed with the reasoning).
                self._stream.write("\n")
        else:
            if self._pending:
                self._emit_answer(self._pending)
                self._pending = ""
            self._exit_ansi_dim()
        self.flush()

    def __enter__(self) -> ThinkingStreamFilter:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __getattr__(self, name: str) -> Any:
        if self._stream is not None:
            return getattr(self._stream, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")


_ThinkingStreamFilter = ThinkingStreamFilter


__all__ = [
    "ThinkingStreamFilter",
    "_ThinkingStreamFilter",
    "clean_prefix_token_count",
    "compute_utf8_safe_delta",
    "format_bytes",
    "prefix_opens_thinking",
    "split_thinking_content",
    "stream_holdback_chars",
    "trim_stop_strings",
]
