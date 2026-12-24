#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Standalone `onnxruntime-genai` Multi-Turn LLM Chat Demo for LiteNPU.

Keeps a persistent `onnxruntime-genai` C++ `og.Generator` resident across
conversation turns, appending ONLY each new turn's delta tokens via
`generator.append_tokens()`, with O(1) `generator.rewind_to()` rollback
(`/undo`, `/retry`), RoPE-safe sliding-window context compaction, live sampling
controls, and dual-core FPGA telemetry.

Completely independent of the pure-`onnxruntime` runners (`run_ort_llm_litenpu.py`
and `chat_ort_litenpu.py`).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import time
from typing import Any

import onnx
from onnx import TensorProto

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
from litenpu.demo.app_common.llm.llm_common import (
    SPECIAL_STOP_TOKENS,
    GenaiBundleError,
    query_device_telemetry,
)
from litenpu.demo.app_common.llm.run_genai_litenpu import LitenpuGenaiRunner


class GenaiMultiTurnBackend:
    """`onnxruntime-genai` persistent C++ `og.Generator` incremental KV-cache backend."""

    def __init__(self, bundle_dir: Path, plugin_so: Path, uri: str, cfg: ChatConfig) -> None:
        self.engine = "genai"
        self.bundle_dir = Path(bundle_dir)
        self.runner = LitenpuGenaiRunner(bundle_dir, plugin_so, uri)
        self.cfg = cfg
        self.gen: Any = None
        self.eos_ids: set[int] = set()
        self._kv_elem_bytes = 4
        self._kv_dtype = "float32"
        # Coalesce consecutive rollback() calls into a single `og.Generator.rewind_to()` before
        # the next `append_tokens()`, avoiding an upstream ort-genai 0.20 double-rewind quirk.
        self._pending_rewind_len: int | None = None

    def _flush_pending_rewind(self) -> None:
        if self._pending_rewind_len is None:
            return
        target = self._pending_rewind_len
        self._pending_rewind_len = None
        if target <= 0:
            self.gen = self._build_generator()
        elif self.gen is not None and int(self.gen.token_count()) > target:
            self.gen.rewind_to(int(target))

    def _detect_kv_dtype(self) -> None:
        try:
            m = onnx.load(str(self.bundle_dir / "model.onnx"), load_external_data=False)
        except Exception as exc:
            raise GenaiBundleError(
                f"failed to load model.onnx for KV-cache dtype detection: {exc}"
            ) from exc
        for inp in m.graph.input:
            if "past" in inp.name and inp.type.HasField("tensor_type"):
                if inp.type.tensor_type.elem_type == TensorProto.FLOAT16:
                    self._kv_elem_bytes = 2
                    self._kv_dtype = "float16"
                else:
                    self._kv_elem_bytes = 4
                    self._kv_dtype = "float32"
                break

    def _build_generator(self) -> Any:
        assert self.runner.og is not None and self.runner.model is not None
        params = self.runner.og.GeneratorParams(self.runner.model)
        do_sample = bool(self.cfg.temperature > 1e-6)
        opts: dict[str, Any] = {
            "max_length": int(self.cfg.max_context_len),
            "do_sample": do_sample,
            "repetition_penalty": float(self.cfg.repetition_penalty),
        }
        if do_sample:
            opts["temperature"] = float(self.cfg.temperature)
            opts["top_p"] = float(self.cfg.top_p)
            opts["top_k"] = int(self.cfg.top_k)
        params.set_search_options(**opts)
        return self.runner.og.Generator(self.runner.model, params)

    def __enter__(self) -> GenaiMultiTurnBackend:
        # Run bundle preflight (including model.onnx load/validation) before
        # touching the graph directly, so missing/corrupt models fail cleanly
        # through GenaiBundleError (CLI exit 2, no traceback).
        self.runner.__enter__()
        self._detect_kv_dtype()
        assert self.runner.og_tok is not None
        self.eos_ids = set(int(x) for x in self.runner.lcfg.get("eos_token_ids", []))
        try:
            self.eos_ids.update(int(x) for x in self.runner.og_tok.eos_token_ids)
        except Exception:
            pass
        for sp in SPECIAL_STOP_TOKENS:
            tid = self.token_to_id(sp)
            if tid is not None:
                self.eos_ids.add(tid)
        self.gen = self._build_generator()
        return self

    def close(self) -> None:
        self.gen = None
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
        assert self.runner.og_tok is not None
        return [int(x) for x in self.runner.og_tok.encode(text)]

    def decode(self, ids: list[int]) -> str:
        assert self.runner.og_tok is not None
        return str(self.runner.og_tok.decode(ids)) if ids else ""

    def token_to_id(self, tok_str: str) -> int | None:
        assert self.runner.og_tok is not None
        try:
            tid = int(self.runner.og_tok.to_token_id(tok_str))
            return tid if tid >= 0 else None
        except Exception:
            return None

    def kv_token_count(self) -> int:
        if self._pending_rewind_len is not None:
            return int(self._pending_rewind_len)
        return int(self.gen.token_count()) if self.gen is not None else 0

    def prev_turn_closed(self, turn_end_tok_id: int | None) -> bool:
        if turn_end_tok_id is None or self.gen is None:
            return False
        cnt = self.kv_token_count()
        if cnt <= 0:
            return False
        seq = self.gen.get_sequence(0)
        return int(seq[cnt - 1]) == turn_end_tok_id

    def snapshot(self) -> int:
        return self.kv_token_count()

    def can_rollback(self, snap_len: int) -> bool:
        return int(snap_len) > 0

    def rollback(self, snap_len: int) -> None:
        if snap_len <= 0:
            self.reset()
        else:
            self._pending_rewind_len = int(snap_len)

    def reset(self) -> None:
        self._pending_rewind_len = None
        self.gen = self._build_generator()

    def rebuild_from_ids(self, full_ids: list[int]) -> None:
        assert self.gen is not None
        self.gen.append_tokens(full_ids)

    def on_sampling_updated(self) -> None:
        if self.gen is None:
            return
        cur_cnt = self.kv_token_count()
        saved = [int(x) for x in self.gen.get_sequence(0)[:cur_cnt]] if cur_cnt > 0 else []
        self._pending_rewind_len = None
        self.gen = self._build_generator()
        if saved:
            self.gen.append_tokens(saved)

    def kv_stats(self) -> dict[str, Any]:
        lcfg = self.runner.lcfg
        toks = self.kv_token_count()
        kv_bytes = (
            2
            * int(lcfg["num_hidden_layers"])
            * int(lcfg["num_key_value_heads"])
            * toks
            * int(lcfg["head_dim"])
            * self._kv_elem_bytes
        )
        return {
            "kv_tokens": toks,
            "kv_cached_tokens": toks,
            "kv_ram_mib": round(kv_bytes / (1024 * 1024), 2),
            "kv_dtype": self._kv_dtype,
        }

    def prefill_and_decode(
        self,
        delta_ids: list[int],
        *,
        stop_strings: tuple[str, ...],
        stream: bool,
    ) -> dict[str, Any]:
        self._flush_pending_rewind()
        assert self.gen is not None and self.runner.og_tok is not None
        kv_reused = int(self.gen.token_count())
        prefill_new = len(delta_ids)
        max_gen = min(
            int(self.cfg.max_new_tokens),
            max(1, int(self.cfg.max_context_len) - (kv_reused + prefill_new)),
        )

        t_pre0 = time.monotonic()
        self.gen.append_tokens(delta_ids)
        prefill_end_cnt = kv_reused + prefill_new
        generated: list[int] = []
        prev_text = ""
        prev_printed = ""
        holdback = stream_holdback_chars(stop_strings)
        interrupted = False
        stopped_by_eos = False
        decode_steps = 0
        ttft_s = 0.0
        hit_stop = False

        if not self.gen.is_done():
            prev_cnt = int(self.gen.token_count())
            self.gen.generate_next_token()
            ttft_s = time.monotonic() - t_pre0
            if int(self.gen.token_count()) > prev_cnt:
                first_tok = int(self.gen.get_next_tokens()[0])
                if first_tok in self.eos_ids:
                    stopped_by_eos = True
                else:
                    generated.append(first_tok)
                    cur_text = self.decode(generated)
                    trimmed, hit_stop = trim_stop_strings(cur_text, stop_strings)
                    prev_text = trimmed
                    if hit_stop:
                        keep_k = clean_prefix_token_count(self.decode, generated, trimmed)
                        generated = generated[:keep_k]
                        self.rollback(prefill_end_cnt + keep_k)
                    elif stream:
                        safe = trimmed.rstrip("\ufffd")
                        printable = (safe[:-holdback] if len(safe) > holdback else "") if holdback > 0 else safe
                        if printable:
                            print(printable, end="", flush=True)
                            prev_printed = printable
            else:
                stopped_by_eos = True
        else:
            ttft_s = time.monotonic() - t_pre0
            stopped_by_eos = True

        t_dec0 = time.monotonic()
        try:
            while (
                not stopped_by_eos
                and not hit_stop
                and not self.gen.is_done()
                and len(generated) < max_gen
            ):
                prev_cnt = int(self.gen.token_count())
                self.gen.generate_next_token()
                decode_steps += 1
                if int(self.gen.token_count()) <= prev_cnt:
                    stopped_by_eos = True
                    break
                new_tok = int(self.gen.get_next_tokens()[0])
                if new_tok in self.eos_ids:
                    stopped_by_eos = True
                    break
                generated.append(new_tok)
                cur_text = self.decode(generated)
                trimmed, hit_stop = trim_stop_strings(cur_text, stop_strings)
                prev_text = trimmed
                if hit_stop:
                    keep_k = clean_prefix_token_count(self.decode, generated, trimmed)
                    generated = generated[:keep_k]
                    self.rollback(prefill_end_cnt + keep_k)
                    break
                if stream:
                    safe = trimmed.rstrip("\ufffd")
                    printable = (safe[:-holdback] if len(safe) > holdback else "") if holdback > 0 else safe
                    if len(printable) > len(prev_printed):
                        print(printable[len(prev_printed) :], end="", flush=True)
                        prev_printed = printable
        except KeyboardInterrupt:
            interrupted = True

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


class LitenpuGenaiChatSession(BaseChatSession):
    """Standalone `onnxruntime-genai` multi-turn chat session with C++ KV-cache."""

    def __init__(
        self,
        bundle_dir: Path,
        plugin_so: Path,
        uri: str = "npu://",
        *,
        config: ChatConfig | None = None,
    ) -> None:
        cfg = config if config is not None else ChatConfig()
        backend = GenaiMultiTurnBackend(bundle_dir, plugin_so, uri, cfg)
        super().__init__(bundle_dir, plugin_so, uri, engine="genai", backend=backend, config=cfg)


def main(argv: list[str] | None = None) -> int:
    parser = build_chat_arg_parser(
        "genai",
        "Interactive & scripted multi-turn LLM chat demo on LiteNPU (onnxruntime-genai).",
    )
    try:
        return run_chat_cli(
            lambda args, cfg: LitenpuGenaiChatSession(
                args.bundle_dir,
                args.plugin,
                args.uri,
                config=cfg,
            ),
            parser,
            argv,
        )
    except GenaiBundleError as exc:
        print(f"[chat] {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
