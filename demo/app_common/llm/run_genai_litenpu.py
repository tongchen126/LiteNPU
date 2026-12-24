#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""`onnxruntime-genai` Wrapper & CLI Runner for LiteNPU W4A8 LLM Bundles.

Hands outer autoregressive generation, search/sampling strategies, streaming
detokenization, and C++ KV-cache buffer management to `onnxruntime-genai`
(`og.Config` / `og.Model` / `og.Generator`), while registering LiteNPU's
`liblitenpu_ort.so` CustomOp library dynamically in memory via `cfg.overlay()`
so `genai_config.json` on disk stays 100% portable (zero hardcoded paths).

Works seamlessly with BOTH:
  * Pre-exported online ONNX LLM bundles rewritten via `rewrite_onnx_llm_litenpu.py`
  * SafeTensors LLM bundles exported via `export_llm_litenpu.py`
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
    build_genai_config_dict,
    format_chat_prompt,
    query_device_telemetry,
    verify_bundle_hw_parity,
)


def ensure_genai_config(bundle_dir: Path, *, overwrite: bool = False) -> Path:
    """Ensure `bundle_dir / 'genai_config.json'` exists and matches `model.onnx`."""
    bundle_dir = Path(bundle_dir)
    dst = bundle_dir / "genai_config.json"
    if dst.is_file() and not overwrite:
        return dst
    manifest = json.loads((bundle_dir / "llm_manifest.json").read_text(encoding="utf-8"))
    existing = json.loads(dst.read_text(encoding="utf-8")) if dst.is_file() else None
    max_seq = manifest.get("max_seq_len")
    cfg_dict = build_genai_config_dict(
        bundle_dir / "model.onnx",
        manifest["llm_config"],
        existing,
        max_seq_len=int(max_seq) if max_seq is not None else None,
    )
    dst.write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    return dst


def _import_og() -> Any:
    try:
        import onnxruntime_genai as og  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime-genai is not installed. Install a version matching your "
            "onnxruntime (e.g. `pip install --no-deps onnxruntime-genai`) or run "
            "the standalone pure-ORT runner `demo/app_common/llm/run_ort_llm_litenpu.py`."
        ) from exc
    return og


class LitenpuGenaiRunner:
    """Context-managed `onnxruntime-genai` LLM runner backed by LiteNPU `liblitenpu_ort.so`."""

    def __init__(self, bundle_dir: Path, plugin_so: Path, uri: str) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.plugin_so = Path(plugin_so)
        self.uri = uri
        self.lib_so = self.plugin_so.parent / "liblitenpu.so"
        self.manifest = json.loads((self.bundle_dir / "llm_manifest.json").read_text(encoding="utf-8"))
        self.lcfg = self.manifest["llm_config"]

        self.og: Any = None
        self.model: Any = None
        self.og_tok: Any = None
        self.load_s = 0.0
        self.vram_allocated_mib: float | None = None
        self.vram_total_mib: float | None = None
        self.device_name: str | None = None
        self._prev_uri: str | None = None
        self._prev_pkg_dir: str | None = None

    def __enter__(self) -> LitenpuGenaiRunner:
        self.og = _import_og()
        ensure_genai_config(self.bundle_dir, overwrite=False)

        tele_before = query_device_telemetry(self.lib_so, self.uri)
        self._prev_uri = os.environ.get("LITENPU_DEVICE_URI")
        self._prev_pkg_dir = os.environ.get("LITENPU_ORT_PKG_DIR")
        os.environ["LITENPU_DEVICE_URI"] = self.uri
        os.environ["LITENPU_ORT_PKG_DIR"] = str(self.bundle_dir / "pkgs")

        t0 = time.monotonic()
        cfg = self.og.Config(str(self.bundle_dir))
        overlay = {
            "model": {
                "decoder": {
                    "session_options": {
                        "custom_ops_library": str(self.plugin_so.resolve()),
                    }
                }
            }
        }
        cfg.overlay(json.dumps(overlay))
        self.model = self.og.Model(cfg)
        self.og_tok = self.og.Tokenizer(self.model)
        self.load_s = time.monotonic() - t0

        tele_loaded = query_device_telemetry(self.lib_so, self.uri)
        if tele_before and tele_loaded:
            self.device_name = tele_loaded["name"]
            self.vram_allocated_mib = round(
                (tele_loaded["mem_used_bytes"] - tele_before["mem_used_bytes"]) / (1024 * 1024), 2
            )
            self.vram_total_mib = round(tele_loaded["mem_total_bytes"] / (1024 * 1024), 1)
        return self

    def close(self) -> None:
        self.og_tok = None
        self.model = None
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

    def _format_prompt(self, prompt: str, raw_prompt: bool) -> str:
        if raw_prompt:
            return prompt
        # Prefer consistent chat formatting (trying og_tok.apply_chat_template if a template exists).
        return format_chat_prompt(prompt, self.bundle_dir, raw_prompt=False)

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.0,
        num_beams: int = 1,
        raw_prompt: bool = False,
        stream: bool = True,
        seed: int = 42,
    ) -> dict[str, Any]:
        assert self.model is not None and self.og_tok is not None, "LitenpuGenaiRunner must be entered via 'with'"
        del seed  # handled by onnxruntime-genai search config
        tele_start = query_device_telemetry(self.lib_so, self.uri)

        formatted = self._format_prompt(prompt, raw_prompt=raw_prompt)
        prompt_tokens = self.og_tok.encode(formatted)
        prompt_len = int(len(prompt_tokens))
        if prompt_len == 0:
            prompt_tokens = [int(self.lcfg.get("bos_token_id") or 1)]
            prompt_len = 1

        eos_ids: set[int] = set(int(x) for x in self.lcfg.get("eos_token_ids", []))
        try:
            eos_ids.update(int(x) for x in self.og_tok.eos_token_ids)
        except Exception:
            pass
        for special in SPECIAL_STOP_TOKENS:
            try:
                tid = int(self.og_tok.to_token_id(special))
                if tid >= 0:
                    eos_ids.add(tid)
            except Exception:
                pass

        params = self.og.GeneratorParams(self.model)
        do_sample = bool(temperature > 1e-6)
        search_opts: dict[str, Any] = {
            "max_length": int(prompt_len + max_new_tokens),
            "do_sample": do_sample,
            "num_beams": int(num_beams),
            "repetition_penalty": float(repetition_penalty),
        }
        if do_sample:
            search_opts["temperature"] = float(temperature)
            search_opts["top_p"] = float(top_p)
            search_opts["top_k"] = int(top_k)
        params.set_search_options(**search_opts)

        generator = self.og.Generator(self.model, params)
        tok_stream = self.og_tok.create_stream()

        # 1. Prefill + first generated token (TTFT)
        t_pre0 = time.monotonic()
        generator.append_tokens(prompt_tokens)
        generated: list[int] = []
        ttft_s = 0.0
        if not generator.is_done():
            prev_cnt = int(generator.token_count())
            generator.generate_next_token()
            ttft_s = time.monotonic() - t_pre0
            if int(generator.token_count()) > prev_cnt:
                first_tok = int(generator.get_next_tokens()[0])
                if first_tok not in eos_ids:
                    generated.append(first_tok)
                    if stream:
                        piece = tok_stream.decode(first_tok)
                        if piece:
                            print(piece, end="", flush=True)
        else:
            ttft_s = time.monotonic() - t_pre0

        # 2. Autoregressive Decode loop managed entirely in C++ by onnxruntime-genai
        t_dec0 = time.monotonic()
        decode_steps = 0
        while not generator.is_done() and len(generated) < max_new_tokens:
            if generated and generated[-1] in eos_ids:
                break
            prev_cnt = int(generator.token_count())
            generator.generate_next_token()
            decode_steps += 1
            if int(generator.token_count()) <= prev_cnt:
                break
            new_tok = int(generator.get_next_tokens()[0])
            if new_tok in eos_ids:
                break
            generated.append(new_tok)
            if stream:
                piece = tok_stream.decode(new_tok)
                if piece:
                    print(piece, end="", flush=True)

        dec_s = time.monotonic() - t_dec0
        if stream:
            print("", flush=True)

        tele_end = query_device_telemetry(self.lib_so, self.uri)
        response_text = str(self.og_tok.decode(generated)) if generated else ""
        result: dict[str, Any] = {
            "engine": "onnxruntime-genai",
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


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run exported/rewritten LiteNPU W4A8 LLM bundle via onnxruntime-genai."
    )
    p.add_argument("--bundle-dir", type=Path, required=True, help="LiteNPU LLM bundle directory.")
    p.add_argument("--plugin", type=Path, required=True, help="Path to liblitenpu_ort.so.")
    p.add_argument("--hw-dir", type=Path, default=None, help="Optional HW build directory for --verify-hw-parity.")
    p.add_argument("--uri", type=str, default="npu://", help="LiteNPU device URI (default: npu://).")
    p.add_argument("--prompt", type=str, action="append", default=None, help="Prompt string (repeatable).")
    p.add_argument("--raw-prompt", action="store_true", help="Do not apply chat template.")
    p.add_argument("--max-new-tokens", type=int, default=64, help="Maximum generated tokens per prompt.")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = greedy).")
    p.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling top-p.")
    p.add_argument("--top-k", type=int, default=50, help="Top-k sampling cap.")
    p.add_argument("--repetition-penalty", type=float, default=1.0, help="Repetition penalty (>= 1.0, default: 1.0).")
    p.add_argument("--num-beams", type=int, default=1, help="Beam search width (default: 1).")
    p.add_argument("--verify-hw-parity", action="store_true", help="Verify 0-ULP silicon parity against GoldenTileEmulator.")
    p.add_argument("--parity-layers", type=int, default=2, help="Number of layers to check for --verify-hw-parity.")
    p.add_argument("--json-out", type=Path, default=None, help="Optional path to save benchmark JSON report.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    prompts = args.prompt or ["Explain what an FPGA is in two simple sentences."]
    report: dict[str, Any] = {
        "engine": "onnxruntime-genai",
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

    with LitenpuGenaiRunner(args.bundle_dir, args.plugin, args.uri) as runner:
        for idx, pr in enumerate(prompts):
            print(f"\n=== [genai] Prompt {idx + 1}: {pr} ===", flush=True)
            res = runner.generate(
                pr,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                repetition_penalty=args.repetition_penalty,
                num_beams=args.num_beams,
                raw_prompt=args.raw_prompt,
                stream=True,
            )
            report["runs"].append(res)
            print(
                f"[metrics] engine=onnxruntime-genai prompt_toks={res['prompt_tokens']} "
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
