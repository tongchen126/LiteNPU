#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Standalone Pure-`onnxruntime` Stateful KV-Cache LLM Runner for LiteNPU.

Loads an exported or rewritten LiteNPU LLM bundle (`model.onnx` +
`pkgs/*.pkg.bin` + `llm_manifest.json` + `tokenizer.json`), registers
`liblitenpu_ort.so`, runs prefill (`{M=32}` strip-mining + multi-core sharding)
and autoregressive decode (`{M=1}` zero-copy dual-core fast path), prints
latency/VRAM/dual-core hardware telemetry, and optionally verifies 0-ULP
bit-exact silicon parity against `GoldenTileEmulator`.

Completely independent of `onnxruntime-genai` (see `run_genai_litenpu.py` for
the standalone `onnxruntime-genai` runner).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import onnxruntime as ort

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

from litenpu.demo.app_common.llm.llm_common import (
    SPECIAL_STOP_TOKENS,
    format_chat_prompt,
    query_device_telemetry,
    verify_bundle_hw_parity,
)


# --------------------------------------------------------------------------- #
# Token Sampling                                                              #
# --------------------------------------------------------------------------- #


def sample_next_token(
    logits: np.ndarray,
    generated_ids: list[int],
    *,
    temperature: float = 0.0,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    rng: np.random.Generator | None = None,
) -> int:
    vec = logits.astype(np.float64).copy()
    if repetition_penalty > 1.0 and generated_ids:
        for tid in set(generated_ids[-64:]):
            if 0 <= tid < vec.size:
                if vec[tid] > 0.0:
                    vec[tid] /= repetition_penalty
                else:
                    vec[tid] *= repetition_penalty
    if temperature <= 1e-6:
        return int(np.argmax(vec))
    vec = vec / float(temperature)
    vec -= np.max(vec)
    probs = np.exp(vec)
    probs /= np.sum(probs)
    order = np.argsort(probs)[::-1]
    sorted_p = probs[order]
    cdf = np.cumsum(sorted_p)
    cutoff = int(np.searchsorted(cdf, top_p)) + 1
    top_idx = order[: max(1, cutoff)]
    top_probs = probs[top_idx]
    top_probs /= np.sum(top_probs)
    gen = rng if rng is not None else np.random.default_rng()
    return int(gen.choice(top_idx, p=top_probs))


# --------------------------------------------------------------------------- #
# Stateful KV-Cache Pure-ORT Runner                                           #
# --------------------------------------------------------------------------- #

_ORT_TYPE_TO_NP: dict[str, Any] = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(bool)": np.bool_,
}


class LitenpuOrtRunner:
    """Context-managed pure-`onnxruntime` LLM runner reusing one resident FPGA session."""

    def __init__(
        self,
        bundle_dir: Path,
        plugin_so: Path,
        uri: str,
        *,
        intra_op_num_threads: int | None = None,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.plugin_so = Path(plugin_so)
        self.uri = uri
        self.intra_op_num_threads = (
            int(intra_op_num_threads)
            if intra_op_num_threads is not None
            else min(4, os.cpu_count() or 1)
        )
        self.lib_so = self.plugin_so.parent / "liblitenpu.so"
        self.manifest = json.loads((self.bundle_dir / "llm_manifest.json").read_text(encoding="utf-8"))
        self.lcfg = self.manifest["llm_config"]
        self.n_layers = int(self.lcfg["num_hidden_layers"])
        self.n_kv = int(self.lcfg["num_key_value_heads"])
        self.head_dim = int(self.lcfg["head_dim"])
        self.eos_ids: set[int] = set(int(x) for x in self.lcfg["eos_token_ids"])

        from tokenizers import Tokenizer  # type: ignore

        tok = Tokenizer.from_file(str(self.bundle_dir / "tokenizer.json"))
        if hasattr(tok, "compile") and not hasattr(tok, "encode"):
            tok = tok.compile()
        self.tok = tok
        for special in SPECIAL_STOP_TOKENS:
            tid = self.tok.token_to_id(special)
            if tid is not None:
                self.eos_ids.add(int(tid))

        self.sess: ort.InferenceSession | None = None
        self.out_names: list[str] = []
        self.logits_out_idx: int = 0
        self.in_meta: dict[str, Any] = {}
        self.kv_specs: list[tuple[str, int, Any, int, int]] = []
        self.load_s = 0.0
        self.vram_allocated_mib: float | None = None
        self.vram_total_mib: float | None = None
        self.device_name: str | None = None
        self._prev_uri: str | None = None
        self._prev_pkg_dir: str | None = None

    def __enter__(self) -> LitenpuOrtRunner:
        tele_before = query_device_telemetry(self.lib_so, self.uri)
        self._prev_uri = os.environ.get("LITENPU_DEVICE_URI")
        self._prev_pkg_dir = os.environ.get("LITENPU_ORT_PKG_DIR")
        os.environ["LITENPU_DEVICE_URI"] = self.uri
        os.environ["LITENPU_ORT_PKG_DIR"] = str(self.bundle_dir / "pkgs")
        t0 = time.monotonic()
        so = ort.SessionOptions()
        # Match onnxruntime-genai's default ORT_ENABLE_ALL so host FP16/FP32 RMSNorm/Cast ops
        # fuse cleanly (all NPU linear ops are opaque LiteNPUSubgraph CustomOps, unaffected by CPU QDQ bugs).
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Cap ORT CPU spin-wait threads so host threads do not contend with PCIe NPU IRQ wakeups
        # during multi-core parallel group execution.
        so.intra_op_num_threads = max(1, int(self.intra_op_num_threads))
        so.inter_op_num_threads = 1
        so.register_custom_ops_library(str(self.plugin_so))
        self.sess = ort.InferenceSession(
            str(self.bundle_dir / "model.onnx"),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        self.load_s = time.monotonic() - t0
        self.out_names = [o.name for o in self.sess.get_outputs()]
        out_name_to_idx = {nm: idx for idx, nm in enumerate(self.out_names)}
        self.logits_out_idx = out_name_to_idx.get("logits", 0)

        self.in_meta = {inp.name: inp for inp in self.sess.get_inputs()}
        self.kv_specs = []
        non_logits_outs = [idx for idx, nm in enumerate(self.out_names) if idx != self.logits_out_idx]
        kv_fallback_cursor = 0
        for inp in self.sess.get_inputs():
            nm = inp.name
            if "past" not in nm:
                continue
            cand_pres = (
                nm.replace("past_key_values.", "present.", 1)
                if nm.startswith("past_key_values.")
                else nm.replace("past", "present", 1)
            )
            if cand_pres in out_name_to_idx:
                pres_idx = out_name_to_idx[cand_pres]
            else:
                pres_idx = non_logits_outs[kv_fallback_cursor]
            kv_fallback_cursor += 1
            np_dt = _ORT_TYPE_TO_NP.get(inp.type, np.float32)
            shp = inp.shape
            n_kv = int(shp[1]) if (len(shp) >= 2 and isinstance(shp[1], int) and shp[1] > 0) else self.n_kv
            h_d = int(shp[3]) if (len(shp) >= 4 and isinstance(shp[3], int) and shp[3] > 0) else self.head_dim
            self.kv_specs.append((nm, pres_idx, np_dt, n_kv, h_d))

        tele_loaded = query_device_telemetry(self.lib_so, self.uri)
        if tele_before and tele_loaded:
            self.device_name = tele_loaded["name"]
            self.vram_allocated_mib = round(
                (tele_loaded["mem_used_bytes"] - tele_before["mem_used_bytes"]) / (1024 * 1024), 2
            )
            self.vram_total_mib = round(tele_loaded["mem_total_bytes"] / (1024 * 1024), 1)
        return self

    def close(self) -> None:
        self.sess = None
        if self._prev_uri is None:
            os.environ.pop("LITENPU_DEVICE_URI", None)
        else:
            os.environ["LITENPU_DEVICE_URI"] = self._prev_uri
        if self._prev_pkg_dir is None:
            os.environ.pop("LITENPU_ORT_PKG_DIR", None)
        else:
            os.environ["LITENPU_ORT_PKG_DIR"] = self._prev_pkg_dir

    def __exit__(self, *args: object) -> None:
        self.close()

    def build_step_feeds(
        self,
        token_ids: list[int],
        past_len: int,
        past_kv: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        cur_len = len(token_ids)
        total_len = past_len + cur_len
        feeds: dict[str, np.ndarray] = dict(past_kv)
        id_dt = _ORT_TYPE_TO_NP.get(self.in_meta["input_ids"].type, np.int64)
        feeds["input_ids"] = np.asarray([token_ids], dtype=id_dt)
        if "attention_mask" in self.in_meta:
            m_dt = _ORT_TYPE_TO_NP.get(self.in_meta["attention_mask"].type, np.int64)
            feeds["attention_mask"] = np.ones((1, total_len), dtype=m_dt)
        if "position_ids" in self.in_meta:
            p_dt = _ORT_TYPE_TO_NP.get(self.in_meta["position_ids"].type, np.int64)
            feeds["position_ids"] = np.arange(past_len, total_len, dtype=p_dt).reshape(1, cur_len)
        if "cache_position" in self.in_meta:
            c_dt = _ORT_TYPE_TO_NP.get(self.in_meta["cache_position"].type, np.int64)
            feeds["cache_position"] = np.arange(past_len, total_len, dtype=c_dt)
        if "use_cache_branch" in self.in_meta:
            feeds["use_cache_branch"] = np.asarray([past_len > 0], dtype=np.bool_)
        return feeds

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        raw_prompt: bool = False,
        stream: bool = True,
        seed: int = 42,
    ) -> dict[str, Any]:
        assert self.sess is not None, "LitenpuOrtRunner must be entered via 'with'"
        tele_start = query_device_telemetry(self.lib_so, self.uri)

        formatted = format_chat_prompt(prompt, self.bundle_dir, raw_prompt=raw_prompt)
        prompt_ids = self.tok.encode(formatted).ids
        if not prompt_ids:
            prompt_ids = [int(self.lcfg.get("bos_token_id") or 1)]
        prompt_len = len(prompt_ids)

        past_kv: dict[str, np.ndarray] = {
            past_nm: np.zeros((1, n_kv, 0, h_d), dtype=np_dt)
            for past_nm, _, np_dt, n_kv, h_d in self.kv_specs
        }

        rng = np.random.default_rng(seed)

        # 1. Prefill pass (S = prompt_len, exercises {M=32} strip-mining / dual-core sharding)
        feeds = self.build_step_feeds(prompt_ids, 0, past_kv)
        t_pre0 = time.monotonic()
        outs = self.sess.run(self.out_names, feeds)
        ttft_s = time.monotonic() - t_pre0

        logits = outs[self.logits_out_idx][0, -1, :].astype(np.float32)
        for past_nm, pres_idx, _, _, _ in self.kv_specs:
            past_kv[past_nm] = outs[pres_idx]

        generated: list[int] = []
        next_tok = sample_next_token(
            logits,
            generated,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            rng=rng,
        )
        prev_text = ""

        # 2. Autoregressive Decode loop (S = 1, exercises {M=1} dual-core fast path)
        t_dec0 = time.monotonic()
        decode_steps = 0
        pos = prompt_len
        while len(generated) < max_new_tokens:
            if next_tok in self.eos_ids:
                break
            generated.append(next_tok)
            if stream:
                cur_text = self.tok.decode(generated, skip_special_tokens=True)
                delta = cur_text[len(prev_text) :]
                if delta:
                    print(delta, end="", flush=True)
                prev_text = cur_text
            if len(generated) >= max_new_tokens:
                break

            feeds = self.build_step_feeds([next_tok], pos, past_kv)
            outs = self.sess.run(self.out_names, feeds)
            decode_steps += 1
            pos += 1
            logits = outs[self.logits_out_idx][0, -1, :].astype(np.float32)
            for past_nm, pres_idx, _, _, _ in self.kv_specs:
                past_kv[past_nm] = outs[pres_idx]
            next_tok = sample_next_token(
                logits,
                generated,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                rng=rng,
            )

        dec_s = time.monotonic() - t_dec0
        if stream:
            print("", flush=True)

        tele_end = query_device_telemetry(self.lib_so, self.uri)
        response_text = self.tok.decode(generated, skip_special_tokens=True)
        result: dict[str, Any] = {
            "engine": "onnxruntime",
            "repo_id": self.manifest.get("repo_id"),
            "uri": self.uri,
            "prompt": prompt,
            "prompt_tokens": prompt_len,
            "generated_tokens": len(generated),
            "generated_ids": generated,
            "response": response_text,
            "session_load_s": round(self.load_s, 3),
            "ttft_ms": round(ttft_s * 1000.0, 2),
            "prefill_tok_s": round(prompt_len / max(ttft_s, 1e-6), 2),
            "decode_steps": decode_steps,
            "decode_ms_per_tok": round((dec_s * 1000.0) / max(decode_steps, 1), 2),
            "decode_tok_s": round(decode_steps / max(dec_s, 1e-6), 2) if decode_steps > 0 else 0.0,
            "estimated_vram_1x_mib": round(self.manifest["estimated_vram_1x_bytes"] / (1024 * 1024), 2),
        }
        if tele_start and tele_end:
            result["hw_telemetry"] = {
                "device": self.device_name or tele_end["name"],
                "vram_allocated_mib": self.vram_allocated_mib,
                "vram_total_mib": self.vram_total_mib,
                "jobs_completed": int(tele_end["completed_jobs"] - tele_start["completed_jobs"]),
                "per_core_jobs": [
                    int(tele_end["per_core_completed"][c] - tele_start["per_core_completed"][c])
                    for c in range(tele_end["num_cores"])
                ],
                "hw_cycles": int(tele_end["total_hw_cycles"] - tele_start["total_hw_cycles"]),
                "failed_jobs": int(tele_end["failed_jobs"] - tele_start["failed_jobs"]),
            }
        return result


# Backward-compatible alias within the standalone ORT runner module.
LitenpuLlmRunner = LitenpuOrtRunner


def generate_text(
    bundle_dir: Path,
    plugin_so: Path,
    uri: str,
    prompt: str,
    *,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    raw_prompt: bool = False,
    stream: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Convenience single-prompt wrapper around `LitenpuOrtRunner`."""
    with LitenpuOrtRunner(bundle_dir, plugin_so, uri) as runner:
        return runner.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            raw_prompt=raw_prompt,
            stream=stream,
            seed=seed,
        )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run exported/rewritten LiteNPU W4A8 LLM bundle via pure ONNX Runtime."
    )
    p.add_argument("--bundle-dir", type=Path, required=True, help="Exported bundle directory (model.onnx, pkgs/, llm_manifest.json).")
    p.add_argument("--plugin", type=Path, required=True, help="Path to liblitenpu_ort.so.")
    p.add_argument("--hw-dir", type=Path, default=None, help="Optional HW build directory for --verify-hw-parity.")
    p.add_argument("--uri", type=str, default="npu://", help="LiteNPU device URI (default: npu://).")
    p.add_argument("--prompt", type=str, action="append", default=None, help="Prompt string (repeatable).")
    p.add_argument("--raw-prompt", action="store_true", help="Do not apply chat template.")
    p.add_argument("--max-new-tokens", type=int, default=64, help="Maximum generated tokens per prompt.")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = greedy).")
    p.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling top-p.")
    p.add_argument("--repetition-penalty", type=float, default=1.1, help="Repetition penalty (>= 1.0).")
    p.add_argument("--intra-threads", type=int, default=None, help="ORT intra-op CPU thread cap (default: min(4, cpu_count)).")
    p.add_argument("--verify-hw-parity", action="store_true", help="Verify 0-ULP silicon parity against GoldenTileEmulator.")
    p.add_argument("--parity-layers", type=int, default=2, help="Number of layers to check for --verify-hw-parity.")
    p.add_argument("--json-out", type=Path, default=None, help="Optional path to save benchmark JSON report.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    prompts = args.prompt or ["Explain what an FPGA is in two simple sentences."]
    report: dict[str, Any] = {
        "engine": "onnxruntime",
        "bundle_dir": str(args.bundle_dir),
        "uri": args.uri,
        "runs": [],
    }

    if args.verify_hw_parity:
        print(f"[parity] Checking 0-ULP hardware parity on {args.uri}...", flush=True)
        parity = verify_bundle_hw_parity(
            args.bundle_dir, args.plugin, args.hw_dir, args.uri, max_layers_check=args.parity_layers
        )
        report["hw_parity"] = parity
        print(f"[parity] {parity}", flush=True)

    with LitenpuOrtRunner(
        args.bundle_dir, args.plugin, args.uri, intra_op_num_threads=args.intra_threads
    ) as runner:
        for idx, pr in enumerate(prompts):
            print(f"\n=== [ort] Prompt {idx + 1}: {pr} ===", flush=True)
            res = runner.generate(
                pr,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                raw_prompt=args.raw_prompt,
                stream=True,
            )
            report["runs"].append(res)
            print(
                f"[metrics] engine=onnxruntime prompt_toks={res['prompt_tokens']} "
                f"gen_toks={res['generated_tokens']} TTFT={res['ttft_ms']}ms ({res['prefill_tok_s']} tok/s) "
                f"decode={res['decode_ms_per_tok']}ms/tok ({res['decode_tok_s']} tok/s) "
                f"load={res['session_load_s']}s",
                flush=True,
            )
            if "hw_telemetry" in res:
                t = res["hw_telemetry"]
                print(
                    f"[hw] device={t['device']} vram_alloc={t['vram_allocated_mib']} MiB "
                    f"(est_1x={res['estimated_vram_1x_mib']} MiB) jobs={t['jobs_completed']} "
                    f"per_core={t['per_core_jobs']} cycles={t['hw_cycles']} failed={t['failed_jobs']}",
                    flush=True,
                )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
