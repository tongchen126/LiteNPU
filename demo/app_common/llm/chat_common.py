#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Engine-neutral multi-turn chat protocol, context management, and REPL helpers.

Pure Python leaf module shared by the two completely independent chat demos:
  * `demo/app_common/llm/chat_ort_litenpu.py` (pure `onnxruntime`)
  * `demo/app_common/llm/chat_genai_litenpu.py` (`onnxruntime-genai`)

Contains ZERO `onnxruntime` and ZERO `onnxruntime_genai` imports.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable


# --------------------------------------------------------------------------- #
# Multi-Turn Chat Template Protocol                                           #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ChatTemplateSpec:
    family: str
    turn_end_token: str | None
    stop_strings: tuple[str, ...]

    def format_first_turn(self, system: str, user: str) -> str:
        if self.family == "chatml":
            return (
                f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{user}<|im_end|>\n"
                "<|im_start|>assistant\n"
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
        return f"System: {system}\n\nUser: {user}\nAssistant: "

    def format_next_turn(self, user: str, *, prev_closed: bool) -> str:
        if self.family == "chatml":
            prefix = "\n" if prev_closed else "<|im_end|>\n"
            return f"{prefix}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        if self.family == "llama3":
            prefix = "" if prev_closed else "<|eot_id|>"
            return (
                f"{prefix}<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
                "<|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        if self.family == "zephyr":
            prefix = "\n" if prev_closed else "</s>\n"
            return f"{prefix}<|user|>\n{user}</s>\n<|assistant|>\n"
        return f"\nUser: {user}\nAssistant: "

    def render_full_history(
        self,
        system: str,
        completed_turns: list[tuple[str, str]],
        next_user: str | None = None,
    ) -> str:
        """Render `[system + completed_turns (+ optional next_user)]` from position 0."""
        if not completed_turns:
            if next_user is None:
                return ""
            return self.format_first_turn(system, next_user)
        u0, a0 = completed_turns[0]
        parts = [self.format_first_turn(system, u0), a0]
        for u, a in completed_turns[1:]:
            parts.append(self.format_next_turn(u, prev_closed=False))
            parts.append(a)
        if next_user is not None:
            parts.append(self.format_next_turn(next_user, prev_closed=False))
        return "".join(parts)


def detect_chat_template(bundle_dir: Path) -> ChatTemplateSpec:
    tc_path = Path(bundle_dir) / "tokenizer_config.json"
    tpl = ""
    if tc_path.is_file():
        tc = json.loads(tc_path.read_text(encoding="utf-8"))
        tpl = str(tc.get("chat_template", ""))
    if "<|start_header_id|>" in tpl:
        return ChatTemplateSpec(
            family="llama3",
            turn_end_token="<|eot_id|>",
            stop_strings=("<|eot_id|>", "<|start_header_id|>"),
        )
    if "<|im_start|>" in tpl:
        return ChatTemplateSpec(
            family="chatml",
            turn_end_token="<|im_end|>",
            stop_strings=("<|im_end|>", "<|im_start|>"),
        )
    if "<|user|>" in tpl:
        return ChatTemplateSpec(
            family="zephyr",
            turn_end_token="</s>",
            stop_strings=("</s>", "<|user|>"),
        )
    return ChatTemplateSpec(
        family="plain",
        turn_end_token="</s>",
        stop_strings=("\nUser:",),
    )


# --------------------------------------------------------------------------- #
# Sampling Configuration & Streaming Stop-String Helpers                      #
# --------------------------------------------------------------------------- #

@dataclass
class ChatConfig:
    system_prompt: str = "You are a helpful, concise assistant."
    max_new_tokens: int = 256
    max_context_len: int = 2048
    temperature: float = 0.0
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.05
    stop_strings: tuple[str, ...] = ()
    seed: int = 42


@dataclass
class ChatTurnRecord:
    user: str
    assistant: str
    backend_snapshot: Any


def trim_stop_strings(text: str, stops: tuple[str, ...]) -> tuple[str, bool]:
    for st in stops:
        if not st:
            continue
        pos = text.find(st)
        if pos >= 0:
            return text[:pos], True
    return text, False


def clean_prefix_token_count(decode_fn: Any, generated_ids: list[int], trimmed_text: str) -> int:
    """Return the largest prefix length `k` whose decoded text is a prefix of `trimmed_text`."""
    for k in range(len(generated_ids), 0, -1):
        if trimmed_text.startswith(decode_fn(generated_ids[:k])):
            return k
    return 0


def stream_holdback_chars(stops: tuple[str, ...]) -> int:
    return max((len(s) for s in stops if s), default=1) - 1


# --------------------------------------------------------------------------- #
# Engine-Neutral Multi-Turn Chat Session Base                                 #
# --------------------------------------------------------------------------- #

class BaseChatSession:
    """Engine-neutral multi-turn chat manager with incremental KV-cache & context eviction."""

    def __init__(
        self,
        bundle_dir: Path,
        plugin_so: Path,
        uri: str,
        *,
        engine: str,
        backend: Any,
        config: ChatConfig | None = None,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.plugin_so = Path(plugin_so)
        self.uri = uri
        self.engine = engine
        self.cfg = config if config is not None else ChatConfig()
        self.template = detect_chat_template(self.bundle_dir)
        self.backend = backend
        self.turns: list[ChatTurnRecord] = []
        self.turn_end_tok_id: int | None = None
        self.total_evicted_turns: int = 0
        self._tele_open: dict[str, Any] | None = None

    def _clamp_max_context_len(self) -> None:
        """Clamp `cfg.max_context_len` to bundle/model limits BEFORE backend initialization."""
        manifest_path = self.bundle_dir / "llm_manifest.json"
        if not manifest_path.is_file():
            return
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        lcfg = manifest.get("llm_config", {})
        if manifest.get("max_seq_len") is not None:
            max_pos = int(manifest["max_seq_len"])
        else:
            max_pos = int(lcfg.get("max_position_embeddings", 2048))
            if manifest.get("architecture") == "per_token_dynamic_w4a8_4island":
                max_pos = min(max_pos, 2048)
        genai_path = self.bundle_dir / "genai_config.json"
        if genai_path.is_file():
            gcfg = json.loads(genai_path.read_text(encoding="utf-8"))
            g_ctx = gcfg.get("model", {}).get("context_length")
            if g_ctx is not None and int(g_ctx) > 0:
                max_pos = min(max_pos, int(g_ctx))
        if max_pos > 0 and self.cfg.max_context_len > max_pos:
            self.cfg.max_context_len = max_pos

    def __enter__(self) -> BaseChatSession:
        self._clamp_max_context_len()
        self.backend.__enter__()
        if self.template.turn_end_token:
            self.turn_end_tok_id = self.backend.token_to_id(self.template.turn_end_token)
        self._tele_open = self.backend.query_hw_telemetry()
        return self

    def close(self) -> None:
        self.backend.close()

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def kv_token_count(self) -> int:
        """Return the current number of cached KV tokens managed by this session."""
        return self.backend.kv_token_count()

    def _active_stop_strings(self) -> tuple[str, ...]:
        return self.template.stop_strings + self.cfg.stop_strings

    def _fit_first_turn_ids(self, user_text: str, max_prompt: int) -> list[int]:
        """Fit a Turn-1 prompt into `max_prompt` tokens while preserving BOS + system prompt."""
        text = self.template.format_first_turn(self.cfg.system_prompt, user_text)
        ids = self.backend.encode(text)
        if len(ids) <= max_prompt:
            return ids
        overhead = len(self.backend.encode(self.template.format_first_turn(self.cfg.system_prompt, "")))
        user_budget = max_prompt - overhead
        if user_budget > 0:
            user_ids = self.backend.encode(user_text)
            if len(user_ids) > user_budget:
                trunc_user = self.backend.decode(user_ids[:user_budget])
                ids = self.backend.encode(self.template.format_first_turn(self.cfg.system_prompt, trunc_user))
                while user_budget > 1 and len(ids) > max_prompt:
                    user_budget = max(1, user_budget - max(1, len(ids) - max_prompt))
                    trunc_user = self.backend.decode(user_ids[:user_budget])
                    ids = self.backend.encode(self.template.format_first_turn(self.cfg.system_prompt, trunc_user))
                if len(ids) <= max_prompt:
                    return ids
        return ids[:max_prompt]

    def _ensure_context_capacity(self, user_text: str) -> tuple[list[int], int]:
        """Return `(delta_ids_to_prefill, evicted_turns_count)`, compacting KV if near budget."""
        if not self.turns:
            max_prompt = max(
                1,
                self.cfg.max_context_len - min(self.cfg.max_new_tokens, self.cfg.max_context_len // 2) - 4,
            )
            return self._fit_first_turn_ids(user_text, max_prompt), 0

        prev_closed = self.backend.prev_turn_closed(self.turn_end_tok_id)
        delta_text = self.template.format_next_turn(user_text, prev_closed=prev_closed)
        delta_ids = self.backend.encode(delta_text)
        cur_kv = self.backend.kv_token_count()
        reserve = min(int(self.cfg.max_new_tokens), max(16, int(self.cfg.max_context_len) // 2))
        if cur_kv + len(delta_ids) + reserve + 4 <= self.cfg.max_context_len:
            return delta_ids, 0

        # RoPE-safe sliding-window eviction: drop oldest turns and rebuild KV from position 0.
        target_prompt_budget = max(
            16,
            min(
                self.cfg.max_context_len - reserve - 4,
                int(self.cfg.max_context_len * 0.75),
            ),
        )
        kept_pairs = [(t.user, t.assistant) for t in self.turns]
        evicted = 0
        full_ids = self.backend.encode(
            self.template.render_full_history(self.cfg.system_prompt, kept_pairs, user_text)
        )
        while kept_pairs and len(full_ids) > target_prompt_budget:
            kept_pairs.pop(0)
            evicted += 1
            full_ids = self.backend.encode(
                self.template.render_full_history(self.cfg.system_prompt, kept_pairs, user_text)
            )

        if evicted == 0 and kept_pairs:
            kept_pairs.pop(0)
            evicted = 1
            full_ids = self.backend.encode(
                self.template.render_full_history(self.cfg.system_prompt, kept_pairs, user_text)
            )

        self.backend.reset()
        self.turns = [
            ChatTurnRecord(user=u, assistant=a, backend_snapshot=self.backend.snapshot())
            for u, a in kept_pairs
        ]
        self.total_evicted_turns += evicted
        max_evict_prompt = max(1, self.cfg.max_context_len - 8)
        if len(full_ids) > max_evict_prompt:
            if not kept_pairs:
                full_ids = self._fit_first_turn_ids(user_text, max_evict_prompt)
            else:
                full_ids = full_ids[:max_evict_prompt]
        return full_ids, evicted

    def send(self, user_text: str, *, stream: bool = True) -> dict[str, Any]:
        """Send one user turn, reusing live KV-cache incrementally and returning full metrics."""
        tele_start = self.backend.query_hw_telemetry()
        kv_before = self.backend.kv_token_count()
        delta_ids, evicted = self._ensure_context_capacity(user_text)
        if evicted > 0 and stream:
            print(
                f"[kv-cache] context compaction: evicted {evicted} oldest turn(s) "
                f"(prev_kv={kv_before} -> rebuilding {len(delta_ids)} toks)",
                flush=True,
            )

        turn_snap = self.backend.snapshot()
        raw = self.backend.prefill_and_decode(
            delta_ids,
            stop_strings=self._active_stop_strings(),
            stream=stream,
        )
        self.turns.append(
            ChatTurnRecord(user=user_text, assistant=raw["response"], backend_snapshot=turn_snap)
        )

        tele_end = self.backend.query_hw_telemetry()
        kv_st = self.backend.kv_stats()
        ttft_s = float(raw["ttft_s"])
        dec_s = float(raw["decode_s"])
        dec_steps = int(raw["decode_steps"])

        res: dict[str, Any] = {
            "turn_index": len(self.turns),
            "engine": self.engine,
            "user": user_text,
            "response": raw["response"],
            "generated_ids": raw["generated_ids"],
            "generated_tokens": len(raw["generated_ids"]),
            "kv_reused_tokens": int(raw["kv_reused_tokens"]),
            "prefill_new_tokens": int(raw["prefill_new_tokens"]),
            "kv_total_tokens": int(kv_st["kv_tokens"]),
            "max_context_len": int(self.cfg.max_context_len),
            "kv_ram_mib": kv_st["kv_ram_mib"],
            "kv_dtype": kv_st["kv_dtype"],
            "evicted_turns": evicted,
            "interrupted": bool(raw["interrupted"]),
            "ttft_ms": round(ttft_s * 1000.0, 2),
            "prefill_tok_s": round(int(raw["prefill_new_tokens"]) / max(ttft_s, 1e-6), 2),
            "decode_steps": dec_steps,
            "decode_ms_per_tok": round((dec_s * 1000.0) / max(dec_steps, 1), 2),
            "decode_tok_s": round(dec_steps / max(dec_s, 1e-6), 2) if dec_steps > 0 else 0.0,
        }
        if tele_start and tele_end:
            res["hw_telemetry"] = {
                "device": self.backend.device_name or tele_end["name"],
                "vram_allocated_mib": self.backend.vram_allocated_mib,
                "jobs_completed": int(tele_end["completed_jobs"] - tele_start["completed_jobs"]),
                "per_core_jobs": [
                    int(tele_end["per_core_completed"][c] - tele_start["per_core_completed"][c])
                    for c in range(tele_end["num_cores"])
                ],
                "hw_cycles": int(tele_end["total_hw_cycles"] - tele_start["total_hw_cycles"]),
                "failed_jobs": int(tele_end["failed_jobs"] - tele_start["failed_jobs"]),
            }
        return res

    def undo(self) -> ChatTurnRecord | None:
        """Pop the last turn and roll back the KV-cache in O(1)."""
        if not self.turns:
            return None
        popped = self.turns.pop()
        if self.turns and not self.backend.can_rollback(popped.backend_snapshot):
            self._rebuild_kv_from_turns()
        else:
            self.backend.rollback(popped.backend_snapshot)
        return popped

    def _rebuild_kv_from_turns(self) -> None:
        self.backend.reset()
        if not self.turns:
            return
        pairs = [(t.user, t.assistant) for t in self.turns]
        full_text = self.template.render_full_history(self.cfg.system_prompt, pairs, next_user=None)
        full_ids = self.backend.encode(full_text)
        if full_ids:
            self.backend.rebuild_from_ids(full_ids)

    def clear(self) -> None:
        """Clear dialogue history and reset KV-cache to 0 tokens (keeping FPGA VRAM resident)."""
        self.turns.clear()
        self.backend.reset()

    def set_system_prompt(self, new_system: str) -> None:
        self.cfg.system_prompt = new_system
        self.clear()

    def stats(self) -> dict[str, Any]:
        kv_st = self.backend.kv_stats()
        info: dict[str, Any] = {
            "engine": self.engine,
            "template": self.template.family,
            "turns": len(self.turns),
            "evicted_turns_total": self.total_evicted_turns,
            "max_context_len": self.cfg.max_context_len,
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "top_k": self.cfg.top_k,
            "repetition_penalty": self.cfg.repetition_penalty,
            "max_new_tokens": self.cfg.max_new_tokens,
            "session_load_s": round(self.backend.load_s, 3),
            **kv_st,
        }
        tele_now = self.backend.query_hw_telemetry()
        if tele_now and self._tele_open:
            info["hw_session"] = {
                "device": self.backend.device_name or tele_now["name"],
                "vram_allocated_mib": self.backend.vram_allocated_mib,
                "estimated_vram_1x_mib": round(
                    self.backend.manifest["estimated_vram_1x_bytes"] / (1024 * 1024), 2
                ),
                "total_jobs": int(tele_now["completed_jobs"] - self._tele_open["completed_jobs"]),
                "per_core_jobs": [
                    int(tele_now["per_core_completed"][c] - self._tele_open["per_core_completed"][c])
                    for c in range(tele_now["num_cores"])
                ],
                "total_hw_cycles": int(tele_now["total_hw_cycles"] - self._tele_open["total_hw_cycles"]),
                "failed_jobs": int(tele_now["failed_jobs"] - self._tele_open["failed_jobs"]),
            }
        return info


# --------------------------------------------------------------------------- #
# Shared Interactive REPL & Scripted Multi-Turn CLI                           #
# --------------------------------------------------------------------------- #

HELP_TEXT = """Commands:
  /help               Show this command summary
  /stats              Show KV-cache occupancy, sampling config & live FPGA telemetry
  /history            Show active multi-turn conversation history
  /undo               Pop last turn and roll back KV-cache in O(1)
  /retry              Roll back last turn and regenerate assistant response
  /clear              Clear conversation history & reset KV-cache (keeps FPGA weights loaded)
  /system <text>      Set a new system prompt and reset KV-cache
  /temp <float>       Set sampling temperature (0 = greedy)
  /top_p <float>      Set nucleus sampling top_p
  /top_k <int>        Set top_k cap
  /rep <float>        Set repetition penalty (>= 1.0)
  /max_tokens <int>   Set max generated tokens per turn
  /exit | /quit       Exit chat"""


def print_turn_metrics(res: dict[str, Any]) -> None:
    hw_part = ""
    if "hw_telemetry" in res:
        t = res["hw_telemetry"]
        hw_part = f" | jobs={t['jobs_completed']} {t['per_core_jobs']} failed={t['failed_jobs']}"
    print(
        f"[kv] reused={res['kv_reused_tokens']} + new_prefill={res['prefill_new_tokens']} "
        f"-> {res['kv_total_tokens']}/{res['max_context_len']} toks ({res['kv_ram_mib']} MiB {res['kv_dtype']}) | "
        f"TTFT={res['ttft_ms']}ms ({res['prefill_tok_s']} tok/s) | "
        f"decode={res['decode_tok_s']} tok/s ({res['decode_ms_per_tok']}ms/tok){hw_part}",
        flush=True,
    )


def handle_chat_command(
    line: str,
    session: BaseChatSession,
    *,
    stream: bool,
    quiet_metrics: bool,
    events: list[dict[str, Any]],
) -> bool:
    """Handle one `/command`. Returns False to exit REPL, True to continue."""
    parts = line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit"):
        return False
    if cmd == "/help":
        print(HELP_TEXT, flush=True)
        return True
    if cmd == "/stats":
        st = session.stats()
        print(json.dumps(st, indent=2, ensure_ascii=False), flush=True)
        events.append({"command": "/stats", "stats": st})
        return True
    if cmd == "/history":
        if not session.turns:
            print("(empty history)", flush=True)
        else:
            for idx, t in enumerate(session.turns, 1):
                print(f"--- Turn {idx} ---\nUser: {t.user}\nAssistant: {t.assistant}", flush=True)
        return True
    if cmd == "/clear":
        session.clear()
        print("[chat] History cleared and KV-cache reset to 0 tokens.", flush=True)
        events.append({"command": "/clear", "kv_tokens": session.backend.kv_token_count()})
        return True
    if cmd == "/undo":
        popped = session.undo()
        if popped is None:
            print("[chat] Nothing to undo.", flush=True)
        else:
            kv_now = session.backend.kv_token_count()
            print(f"[chat] Undid turn ({popped.user[:40]}...); KV-cache rolled back to {kv_now} tokens.", flush=True)
            events.append({"command": "/undo", "kv_tokens": kv_now, "remaining_turns": len(session.turns)})
        return True
    if cmd == "/retry":
        popped = session.undo()
        if popped is None:
            print("[chat] Nothing to retry.", flush=True)
            return True
        print("Assistant > ", end="", flush=True)
        res = session.send(popped.user, stream=stream)
        events.append(res)
        if not quiet_metrics:
            print_turn_metrics(res)
        return True
    if cmd == "/system":
        if not arg:
            print(f"[chat] Current system prompt: {session.cfg.system_prompt}", flush=True)
        else:
            session.set_system_prompt(arg)
            print("[chat] System prompt updated and KV-cache reset.", flush=True)
            events.append({"command": "/system", "system_prompt": arg})
        return True
    try:
        if cmd == "/temp" and arg:
            val = float(arg)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError("temperature must be finite and >= 0")
            session.cfg.temperature = val
            session.backend.on_sampling_updated()
            print(f"[chat] temperature = {session.cfg.temperature}", flush=True)
            return True
        if cmd == "/top_p" and arg:
            val = float(arg)
            if not math.isfinite(val) or not (0.0 < val <= 1.0):
                raise ValueError("top_p must be finite and in (0, 1]")
            session.cfg.top_p = val
            session.backend.on_sampling_updated()
            print(f"[chat] top_p = {session.cfg.top_p}", flush=True)
            return True
        if cmd == "/top_k" and arg:
            val = int(arg)
            if val < 0:
                raise ValueError("top_k must be >= 0")
            session.cfg.top_k = val
            session.backend.on_sampling_updated()
            print(f"[chat] top_k = {session.cfg.top_k}", flush=True)
            return True
        if cmd == "/rep" and arg:
            val = float(arg)
            if not math.isfinite(val) or val < 1.0:
                raise ValueError("repetition_penalty must be finite and >= 1.0")
            session.cfg.repetition_penalty = val
            session.backend.on_sampling_updated()
            print(f"[chat] repetition_penalty = {session.cfg.repetition_penalty}", flush=True)
            return True
        if cmd == "/max_tokens" and arg:
            val = int(arg)
            if val < 1:
                raise ValueError("max_tokens must be >= 1")
            session.cfg.max_new_tokens = val
            print(f"[chat] max_new_tokens = {session.cfg.max_new_tokens}", flush=True)
            return True
    except ValueError as exc:
        print(f"[chat] Invalid numeric argument for {cmd}: {exc}", flush=True)
        return True

    print(f"[chat] Unknown or malformed command '{line}'. Type /help for usage.", flush=True)
    return True


def build_chat_arg_parser(engine_label: str, description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--bundle-dir", type=Path, required=True, help="Exported/rewritten LiteNPU LLM bundle directory.")
    p.add_argument("--plugin", type=Path, required=True, help="Path to liblitenpu_ort.so.")
    p.add_argument("--uri", type=str, default="npu://", help="LiteNPU device URI (default: npu://).")
    p.add_argument("--system", type=str, default="You are a helpful, concise assistant.", help="System prompt.")
    p.add_argument("--max-new-tokens", type=int, default=256, help="Max new tokens generated per turn (default: 256).")
    p.add_argument("--max-context-len", type=int, default=2048, help="KV-cache context window cap (default: 2048).")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = greedy, default: 0.0).")
    p.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling top-p (default: 0.9).")
    p.add_argument("--top-k", type=int, default=50, help="Top-k sampling cap (default: 50).")
    p.add_argument("--repetition-penalty", type=float, default=1.05, help="Repetition penalty (default: 1.05).")
    p.add_argument("--stop", type=str, action="append", default=[], help="Extra stop string (repeatable).")
    p.add_argument(
        "--turn",
        type=str,
        action="append",
        default=None,
        help="Scripted user message or /command (repeatable; runs non-interactively when set).",
    )
    p.add_argument("--quiet-metrics", action="store_true", help="Hide per-turn KV-cache and FPGA metric lines.")
    p.add_argument("--json-out", type=Path, default=None, help="Optional path to save multi-turn session JSON report.")
    p.set_defaults(_engine_label=engine_label)
    return p


def run_chat_cli(
    session_factory: Callable[[argparse.Namespace, ChatConfig], BaseChatSession],
    parser: argparse.ArgumentParser,
    argv: list[str] | None = None,
) -> int:
    args = parser.parse_args(argv)
    engine_label = str(getattr(args, "_engine_label", "unknown"))
    cfg = ChatConfig(
        system_prompt=args.system,
        max_new_tokens=args.max_new_tokens,
        max_context_len=args.max_context_len,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        stop_strings=tuple(args.stop or ()),
    )

    events: list[dict[str, Any]] = []
    with session_factory(args, cfg) as session:
        st0 = session.stats()
        vram_s = ""
        if "hw_session" in st0 and st0["hw_session"].get("vram_allocated_mib") is not None:
            vram_s = (
                f" | vram={st0['hw_session']['vram_allocated_mib']} MiB "
                f"(est_1x={st0['hw_session']['estimated_vram_1x_mib']} MiB)"
            )
        print(
            f"[LiteNPU Chat] model={session.backend.manifest.get('repo_id', args.bundle_dir.name)} "
            f"| engine={engine_label} | template={st0['template']} | max_ctx={cfg.max_context_len} "
            f"| kv_dtype={st0['kv_dtype']} | load={st0['session_load_s']}s{vram_s}",
            flush=True,
        )

        if args.turn is not None:
            for item in args.turn:
                msg = item.strip()
                if not msg:
                    continue
                if msg.startswith("/"):
                    print(f"\nCommand > {msg}", flush=True)
                    if not handle_chat_command(
                        msg, session, stream=True, quiet_metrics=args.quiet_metrics, events=events
                    ):
                        break
                else:
                    print(f"\nYou > {msg}", flush=True)
                    print("Assistant > ", end="", flush=True)
                    res = session.send(msg, stream=True)
                    events.append(res)
                    if not args.quiet_metrics:
                        print_turn_metrics(res)
        else:
            try:
                import readline  # noqa: F401
            except ImportError:
                pass
            print("Type your message and press Enter. Type /help for commands, /exit or Ctrl+D to quit.\n", flush=True)
            while True:
                try:
                    line = input("You > ")
                except EOFError:
                    print("\nBye!", flush=True)
                    break
                except KeyboardInterrupt:
                    print("\n(Press /exit or Ctrl+D to quit)", flush=True)
                    continue
                text = line.strip()
                if not text:
                    continue
                if text.startswith("/"):
                    if not handle_chat_command(
                        text, session, stream=True, quiet_metrics=args.quiet_metrics, events=events
                    ):
                        print("Bye!", flush=True)
                        break
                    continue
                print("Assistant > ", end="", flush=True)
                res = session.send(text, stream=True)
                events.append(res)
                if not args.quiet_metrics:
                    print_turn_metrics(res)

        final_stats = session.stats()

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "engine": engine_label,
            "bundle_dir": str(args.bundle_dir),
            "uri": args.uri,
            "final_stats": final_stats,
            "events": events,
        }
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0
