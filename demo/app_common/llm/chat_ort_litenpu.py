#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Standalone Pure-`onnxruntime` Multi-Turn LLM Chat Demo for LiteNPU.

Keeps live `past_key_values` tensors (`float16`/`float32`) resident across
conversation turns, prefilling ONLY each new turn's delta tokens, with O(1)
KV-cache rollback (`/undo`, `/retry`), RoPE-safe sliding-window context
compaction, live sampling controls, and dual-core FPGA telemetry.

Completely independent of `onnxruntime-genai` (see `chat_genai_litenpu.py` for
the standalone `onnxruntime-genai` multi-turn chat demo).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_LLM_DIR = Path(__file__).resolve().parent
_LITENPU_ROOT = _LLM_DIR.parents[2]
if str(_LITENPU_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_LITENPU_ROOT.parent))
if importlib.util.find_spec("litenpu") is None:
    _spec = importlib.util.spec_from_file_location(
        "litenpu", str(_LITENPU_ROOT / "__init__.py"), submodule_search_locations=[str(_LITENPU_ROOT)]
    )
    if _spec is not None and _spec.loader is not None:
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules["litenpu"] = _mod
        _spec.loader.exec_module(_mod)

from litenpu.demo.app_common.llm.chat_common import (
    BaseChatSession,
    ChatConfig,
    build_chat_arg_parser,
    clean_prefix_token_count,
    run_chat_cli,
    stream_holdback_chars,
    trim_stop_strings,
)
from litenpu.demo.app_common.llm.llm_common import query_device_telemetry
from litenpu.demo.app_common.llm.run_ort_llm_litenpu import LitenpuOrtRunner


def sample_token_ort(
    logits: np.ndarray,
    recent_ids: list[int],
    cfg: ChatConfig,
    rng: np.random.Generator,
) -> int:
    vec = logits.astype(np.float64).copy()
    if cfg.repetition_penalty > 1.0 and recent_ids:
        for tid in set(recent_ids[-128:]):
            if 0 <= tid < vec.size:
                if vec[tid] > 0.0:
                    vec[tid] /= cfg.repetition_penalty
                else:
                    vec[tid] *= cfg.repetition_penalty
    if cfg.temperature <= 1e-6:
        return int(np.argmax(vec))
    vec /= float(cfg.temperature)
    if cfg.top_k > 0 and cfg.top_k < vec.size:
        kth = np.argpartition(vec, -cfg.top_k)[-cfg.top_k :]
        mask = np.ones(vec.size, dtype=bool)
        mask[kth] = False
        vec[mask] = -1e30
    vec -= np.max(vec)
    probs = np.exp(vec)
    probs /= np.sum(probs)
    order = np.argsort(probs)[::-1]
    sorted_p = probs[order]
    cdf = np.cumsum(sorted_p)
    cutoff = int(np.searchsorted(cdf, cfg.top_p)) + 1
    top_idx = order[: max(1, cutoff)]
    top_probs = probs[top_idx]
    top_probs /= np.sum(top_probs)
    return int(rng.choice(top_idx, p=top_probs))


class OrtMultiTurnBackend:
    """Pure `onnxruntime` incremental KV-cache backend reusing one `LitenpuOrtRunner`."""

    def __init__(
        self,
        bundle_dir: Path,
        plugin_so: Path,
        uri: str,
        cfg: ChatConfig,
        *,
        intra_op_num_threads: int | None = None,
    ) -> None:
        self.engine = "ort"
        self.runner = LitenpuOrtRunner(
            bundle_dir, plugin_so, uri, intra_op_num_threads=intra_op_num_threads
        )
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.past_kv: dict[str, np.ndarray] = {}
        self.cached_ids: list[int] = []
        self.pending_ids: list[int] = []

    def __enter__(self) -> OrtMultiTurnBackend:
        self.runner.__enter__()
        self.reset()
        return self

    def close(self) -> None:
        self.past_kv.clear()
        self.cached_ids.clear()
        self.pending_ids.clear()
        self.runner.close()

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def manifest(self) -> dict[str, Any]:
        return self.runner.manifest

    @property
    def load_s(self) -> float:
        return self.runner.load_s

    @property
    def vram_allocated_mib(self) -> float | None:
        return self.runner.vram_allocated_mib

    @property
    def device_name(self) -> str | None:
        return self.runner.device_name

    def query_hw_telemetry(self) -> dict[str, Any] | None:
        return query_device_telemetry(self.runner.lib_so, self.runner.uri)

    def encode(self, text: str) -> list[int]:
        return [int(x) for x in self.runner.tok.encode(text).ids]

    def decode(self, ids: list[int]) -> str:
        return str(self.runner.tok.decode(ids, skip_special_tokens=True)) if ids else ""

    def token_to_id(self, tok_str: str) -> int | None:
        tid = self.runner.tok.token_to_id(tok_str)
        return int(tid) if tid is not None else None

    def kv_token_count(self) -> int:
        return len(self.cached_ids) + len(self.pending_ids)

    def prev_turn_closed(self, turn_end_tok_id: int | None) -> bool:
        if turn_end_tok_id is None:
            return False
        if self.pending_ids:
            return self.pending_ids[-1] == turn_end_tok_id
        if self.cached_ids:
            return self.cached_ids[-1] == turn_end_tok_id
        return False

    def snapshot(self) -> tuple[int, list[int]]:
        return (len(self.cached_ids), list(self.pending_ids))

    def can_rollback(self, snap: tuple[int, list[int]]) -> bool:
        keep_len, prev_pending = snap
        return int(keep_len) > 0 or len(prev_pending) > 0

    def rollback(self, snap: tuple[int, list[int]]) -> None:
        keep_len, prev_pending = snap
        for past_nm in list(self.past_kv.keys()):
            self.past_kv[past_nm] = np.ascontiguousarray(self.past_kv[past_nm][:, :, :keep_len, :])
        self.cached_ids = self.cached_ids[:keep_len]
        self.pending_ids = list(prev_pending)

    def reset(self) -> None:
        self.past_kv = {
            past_nm: np.zeros((1, n_kv, 0, h_d), dtype=np_dt)
            for past_nm, _, np_dt, n_kv, h_d in self.runner.kv_specs
        }
        self.cached_ids = []
        self.pending_ids = []

    def rebuild_from_ids(self, full_ids: list[int]) -> None:
        assert self.runner.sess is not None
        feeds = self.runner.build_step_feeds(full_ids, 0, self.past_kv)
        outs = self.runner.sess.run(self.runner.out_names, feeds)
        for past_nm, pres_idx, _, _, _ in self.runner.kv_specs:
            self.past_kv[past_nm] = outs[pres_idx]
        self.cached_ids = list(full_ids)
        self.pending_ids = []

    def on_sampling_updated(self) -> None:
        # Pure-ORT reads `self.cfg` dynamically on every step — zero generator rebuild needed.
        pass

    def kv_stats(self) -> dict[str, Any]:
        kv_bytes = int(sum(arr.nbytes for arr in self.past_kv.values()))
        kv_dt = str(next(iter(self.past_kv.values())).dtype) if self.past_kv else "float32"
        return {
            "kv_tokens": self.kv_token_count(),
            "kv_cached_tokens": len(self.cached_ids),
            "kv_ram_mib": round(kv_bytes / (1024 * 1024), 2),
            "kv_dtype": kv_dt,
        }

    def prefill_and_decode(
        self,
        delta_ids: list[int],
        *,
        stop_strings: tuple[str, ...],
        stream: bool,
    ) -> dict[str, Any]:
        assert self.runner.sess is not None
        t_pre0 = time.monotonic()
        if self.pending_ids:
            p_feeds = self.runner.build_step_feeds(self.pending_ids, len(self.cached_ids), self.past_kv)
            p_outs = self.runner.sess.run(self.runner.out_names, p_feeds)
            for past_nm, pres_idx, _, _, _ in self.runner.kv_specs:
                self.past_kv[past_nm] = p_outs[pres_idx]
            self.cached_ids.extend(self.pending_ids)
            self.pending_ids = []

        step_in = list(delta_ids)
        kv_reused = len(self.cached_ids)
        prefill_new = len(step_in)

        feeds = self.runner.build_step_feeds(step_in, kv_reused, self.past_kv)
        outs = self.runner.sess.run(self.runner.out_names, feeds)
        ttft_s = time.monotonic() - t_pre0

        logits = outs[self.runner.logits_out_idx][0, -1, :].astype(np.float32)
        for past_nm, pres_idx, _, _, _ in self.runner.kv_specs:
            self.past_kv[past_nm] = outs[pres_idx]
        self.cached_ids.extend(step_in)
        self.pending_ids = []
        prefill_end_len = len(self.cached_ids)

        generated: list[int] = []
        prev_text = ""
        prev_printed = ""
        holdback = stream_holdback_chars(stop_strings)
        interrupted = False
        stopped_by_eos = False
        decode_steps = 0
        max_gen = min(
            int(self.cfg.max_new_tokens),
            max(1, int(self.cfg.max_context_len) - len(self.cached_ids)),
        )

        next_tok = sample_token_ort(logits, self.cached_ids, self.cfg, self.rng)
        t_dec0 = time.monotonic()
        try:
            while len(generated) < max_gen:
                if next_tok in self.runner.eos_ids:
                    stopped_by_eos = True
                    break
                generated.append(next_tok)
                cur_text = self.decode(generated)
                trimmed, hit_stop = trim_stop_strings(cur_text, stop_strings)
                prev_text = trimmed
                if hit_stop:
                    keep_k = clean_prefix_token_count(self.decode, generated, trimmed)
                    generated = generated[:keep_k]
                    target_cached = prefill_end_len + keep_k
                    if target_cached < len(self.cached_ids):
                        self.rollback((target_cached, []))
                    else:
                        self.pending_ids = []
                    break
                if stream:
                    safe = trimmed.rstrip("\ufffd")
                    printable = (safe[:-holdback] if len(safe) > holdback else "") if holdback > 0 else safe
                    if len(printable) > len(prev_printed):
                        print(printable[len(prev_printed) :], end="", flush=True)
                        prev_printed = printable
                if len(generated) >= max_gen or (len(self.cached_ids) + 1) >= self.cfg.max_context_len:
                    self.pending_ids = [next_tok]
                    break

                feeds = self.runner.build_step_feeds([next_tok], len(self.cached_ids), self.past_kv)
                outs = self.runner.sess.run(self.runner.out_names, feeds)
                decode_steps += 1
                for past_nm, pres_idx, _, _, _ in self.runner.kv_specs:
                    self.past_kv[past_nm] = outs[pres_idx]
                self.cached_ids.append(next_tok)
                logits = outs[self.runner.logits_out_idx][0, -1, :].astype(np.float32)
                next_tok = sample_token_ort(logits, self.cached_ids, self.cfg, self.rng)
        except KeyboardInterrupt:
            interrupted = True
            if generated and (not self.cached_ids or self.cached_ids[-1] != generated[-1]):
                self.pending_ids = [generated[-1]]

        dec_s = time.monotonic() - t_dec0
        if stream:
            final_printable = prev_text.rstrip("\ufffd")
            if len(final_printable) > len(prev_printed):
                print(final_printable[len(prev_printed) :], end="", flush=True)
            print("", flush=True)

        return {
            "response": prev_text,
            "generated_ids": generated,
            "kv_reused_tokens": kv_reused,
            "prefill_new_tokens": prefill_new,
            "ttft_s": ttft_s,
            "decode_steps": decode_steps,
            "decode_s": dec_s,
            "interrupted": interrupted,
            "stopped_by_eos": stopped_by_eos,
        }


class LitenpuOrtChatSession(BaseChatSession):
    """Standalone pure-`onnxruntime` multi-turn chat session with incremental KV-cache."""

    def __init__(
        self,
        bundle_dir: Path,
        plugin_so: Path,
        uri: str = "npu://",
        *,
        config: ChatConfig | None = None,
        intra_op_num_threads: int | None = None,
    ) -> None:
        cfg = config if config is not None else ChatConfig()
        backend = OrtMultiTurnBackend(
            bundle_dir, plugin_so, uri, cfg, intra_op_num_threads=intra_op_num_threads
        )
        super().__init__(bundle_dir, plugin_so, uri, engine="ort", backend=backend, config=cfg)


def main(argv: list[str] | None = None) -> int:
    parser = build_chat_arg_parser(
        "ort",
        "Interactive & scripted multi-turn LLM chat demo on LiteNPU (pure onnxruntime).",
    )
    parser.add_argument(
        "--intra-threads",
        type=int,
        default=None,
        help="ORT intra-op CPU thread cap (default: min(4, cpu_count)).",
    )
    return run_chat_cli(
        lambda args, cfg: LitenpuOrtChatSession(
            args.bundle_dir,
            args.plugin,
            args.uri,
            config=cfg,
            intra_op_num_threads=args.intra_threads,
        ),
        parser,
        argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
