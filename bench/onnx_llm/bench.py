#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Generalized LiteNPU LLM benchmark client, server manager, and report formatter.

The benchmark drives the production OpenAI-compatible HTTP/SSE server
(`software/llm/serve_llm.py`) so measurements include the real host ORT graph,
LiteNPU plugin, PCIe/device runtime, and KV-cache path.  It is model-agnostic
and supports managed servers (one ephemeral server per bundle) or an existing
`--endpoint` server.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Iterator, Sequence


DEFAULT_PREFILL_TARGETS: tuple[int, ...] = (64, 128, 256, 512, 1024, 1600)
DEFAULT_DECODE_MAX_TOKENS: tuple[int, ...] = (64, 128, 256, 512)
DEFAULT_CONCURRENCY: tuple[int, ...] = (1, 2, 4)
DEFAULT_STREAM_CASES: tuple[tuple[str, str], ...] = (
    (
        "short_essay_en(~30 tok)",
        "Explain what an FPGA is in two simple sentences.",
    ),
    (
        "short_count(~53 tok)",
        "Count from one to twenty in words, separated by commas, then say done.",
    ),
)
DEFAULT_SUITES: tuple[str, ...] = (
    "prefill",
    "decode",
    "opentpu",
    "stream_ttft",
    "concurrency",
)
DEFAULT_DECODE_TOKENS: int = 48
DEFAULT_REFERENCE_MAX_TOKENS: int = 64

_PROMPT_SEED = (
    "The architecture of a field-programmable gate array combines configurable "
    "logic blocks, dedicated digital signal processing slices, block memory, and "
    "a programmable routing fabric. Modern accelerators pipeline matrix operations "
    "through parallel processing elements while overlapping direct memory access "
    "transfers with computation. "
)


class LLMBenchError(RuntimeError):
    """Raised when benchmark setup, server startup, or a required suite fails."""


# --------------------------------------------------------------------------- #
# Prompt Construction & Linear Fit Helpers                                    #
# --------------------------------------------------------------------------- #


def make_prompt(target_tokens: int, nonce: str = "") -> str:
    """Build a deterministic ~`target_tokens` prompt (~4 chars/token heuristic).

    Used only as a fallback when no bundle tokenizer is available. When a
    tokenizer is present the benchmark builds exact-length token prompts via
    `tokenizers.Tokenizer` and calibrates chat-template overhead separately.
    """
    chars = max(32, int(target_tokens) * 4)
    text = (_PROMPT_SEED * ((chars // len(_PROMPT_SEED)) + 1))[:chars]
    text = text.rsplit(" ", 1)[0] if " " in text else text
    if nonce:
        prefix = f"Req {nonce}: "
        keep = max(16, chars - len(prefix))
        text = text[:keep].rsplit(" ", 1)[0]
        return f"{prefix}{text}"
    return text


def _load_tokenizer(bundle_dir: Path | None) -> Any | None:
    if bundle_dir is None:
        return None
    tok_path = Path(bundle_dir) / "tokenizer.json"
    if not tok_path.is_file():
        return None
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_path))
        if hasattr(tok, "compile") and not hasattr(tok, "encode"):
            tok = tok.compile()
        if hasattr(tok, "no_truncation"):
            tok.no_truncation()
        if hasattr(tok, "no_padding"):
            tok.no_padding()
        return tok
    except Exception:  # noqa: BLE001 - optional fast path; heuristic fallback is safe
        return None


def _build_tokenizer_prompt(tok: Any, raw_tokens: int, nonce: str = "") -> str:
    target = max(4, int(raw_tokens))
    prefix = f"Req {nonce}: " if nonce else ""
    prefix_ids = tok.encode(prefix, add_special_tokens=False).ids if prefix else []
    body_target = max(2, target - len(prefix_ids))
    seed_ids = tok.encode(_PROMPT_SEED, add_special_tokens=False).ids
    if not seed_ids:
        return make_prompt(target, nonce)
    ids = (seed_ids * ((body_target + len(seed_ids) - 1) // len(seed_ids)))[:body_target]
    text = tok.decode(ids, skip_special_tokens=False)
    for _ in range(3):
        actual = len(tok.encode(prefix + text, add_special_tokens=False).ids)
        if actual == target:
            break
        scaled = max(2, int(round(body_target * (target / max(actual - len(prefix_ids), 1)))))
        ids = (seed_ids * ((scaled + len(seed_ids) - 1) // len(seed_ids)))[:scaled]
        text = tok.decode(ids, skip_special_tokens=False)
    return f"{prefix}{text}"


def fit_linear(xs: Sequence[float], ys: Sequence[float]) -> dict[str, float]:
    """Least-squares fit `y = intercept + slope * x` (returns slope/intercept/R2)."""
    n = len(xs)
    if n != len(ys) or n < 2:
        raise ValueError("fit_linear requires >=2 paired samples.")
    x_mean = sum(xs) / n
    y_mean = sum(ys) / n
    sxx = sum((x - x_mean) ** 2 for x in xs)
    if sxx <= 0.0:
        raise ValueError("fit_linear requires at least two distinct x values.")
    sxy = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = y_mean - slope * x_mean
    syy = sum((y - y_mean) ** 2 for y in ys)
    sse = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - (sse / syy) if syy > 0.0 else 1.0
    return {
        "slope_s": float(slope),
        "intercept_s": float(intercept),
        "r2": float(r2),
    }


# --------------------------------------------------------------------------- #
# Bundle Metadata & HTTP OpenAI Client                                        #
# --------------------------------------------------------------------------- #


def _slugify(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip()).strip("._-")
    return slug or "model"


def load_bundle_summary(bundle_dir: Path) -> dict[str, Any]:
    """Read model and hardware metadata from a LiteNPU LLM bundle manifest."""
    bdir = Path(bundle_dir)
    summary: dict[str, Any] = {
        "bundle_dir": str(bdir),
        "label": bdir.name,
        "repo_id": None,
        "model_id": None,
        "manifest_present": False,
    }
    mpath = bdir / "llm_manifest.json"
    if not mpath.is_file():
        return summary
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LLMBenchError(f"Failed to read bundle manifest {mpath}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise LLMBenchError(f"Bundle manifest {mpath} is not a JSON object.")
    summary["manifest_present"] = True
    repo_id = manifest.get("repo_id") or manifest.get("source_model_id")
    model_id = manifest.get("model_id")
    label = repo_id or model_id or bdir.name
    summary.update(
        {
            "label": str(label),
            "repo_id": repo_id,
            "model_id": model_id,
            "architecture": manifest.get("architecture"),
            "prefill_m": manifest.get("prefill_m"),
            "block_size": manifest.get("block_size"),
            "lm_head_dtype": manifest.get("lm_head_dtype"),
            "lm_head_offloaded": manifest.get("lm_head_offloaded"),
            "parallel_profile": manifest.get("parallel_profile"),
            "target_cores": manifest.get("target_cores"),
            "estimated_vram_1x_bytes": manifest.get("estimated_vram_1x_bytes"),
            "total_hw_steps": manifest.get("total_hw_steps"),
            "total_cpu_fallback_steps": manifest.get("total_cpu_fallback_steps"),
            "max_onchip_arena_used_bytes": manifest.get("max_onchip_arena_used_bytes"),
            "hw_geometry": manifest.get("hw_geometry"),
            "llm_config": _compact_llm_config(manifest.get("llm_config")),
        }
    )
    return summary


def _compact_llm_config(cfg: Any) -> dict[str, Any]:
    if not isinstance(cfg, dict):
        return {}
    keys = (
        "model_type",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
        "tie_word_embeddings",
        "layer_types_count",
    )
    out: dict[str, Any] = {}
    for key in keys:
        if key == "layer_types_count":
            lt = cfg.get("layer_types")
            if isinstance(lt, list):
                out["hybrid_layer_types"] = {
                    "total": len(lt),
                    "full_attention": sum(1 for x in lt if x == "full_attention"),
                    "linear_attention": sum(1 for x in lt if x == "linear_attention"),
                }
            continue
        if key in cfg and cfg[key] is not None:
            out[key] = cfg[key]
    return out


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = 60.0,
    method: str | None = None,
) -> tuple[int, Any]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method=method or ("POST" if payload is not None else "GET"),
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            return int(resp.status), json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            body: Any = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            body = raw
        return int(exc.code), body


class LlmBenchClient:
    """Minimal OpenAI-compatible synchronous/SSE client (stdlib urllib only)."""

    def __init__(
        self,
        base_url: str,
        *,
        api: str = "chat",
        timeout: float = 600.0,
        api_key: str | None = None,
    ) -> None:
        url = str(base_url).strip().rstrip("/")
        if not url.startswith(("http://", "https://")):
            raise LLMBenchError(f"Endpoint URL must start with http:// or https://: {base_url!r}")
        self.base_url = url
        self.api = str(api).strip().lower()
        if self.api not in ("chat", "completions"):
            raise LLMBenchError(f"Unsupported API kind {api!r}; expected 'chat' or 'completions'.")
        self.timeout = float(timeout)
        self.api_key = api_key
        self.model_id: str | None = None
        self._request_counter = 0

    def _headers(self, *, sse: bool = False) -> dict[str, str]:
        headers = {"Accept": "text/event-stream" if sse else "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _root_url(self) -> str:
        base = self.base_url
        return base[:-3] if base.endswith("/v1") else base

    def _endpoint_url(self, path: str) -> str:
        return f"{self._root_url()}/v1/{path.lstrip('/')}"

    def _next_user(self, prefix: str = "bench") -> str:
        self._request_counter += 1
        return f"{prefix}-{self._request_counter}"

    def _payload(
        self,
        prompt: str,
        max_tokens: int,
        *,
        user: str | None,
        stream: bool,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        if self.model_id is None:
            raise LLMBenchError("Client model_id is not initialized; call wait_ready() first.")
        payload: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
        if user:
            payload["user"] = user
        if self.api == "chat":
            payload["messages"] = [{"role": "user", "content": prompt}]
            if stream:
                payload["stream_options"] = {"include_usage": True}
        else:
            payload["prompt"] = prompt
            if stream:
                payload["stream_options"] = {"include_usage": True}
        if stream:
            payload["stream"] = True
        return payload

    def query_health(self, timeout: float = 10.0) -> dict[str, Any]:
        status, body = _http_json(f"{self._root_url()}/health", timeout=timeout)
        if status != 200 or not isinstance(body, dict):
            raise LLMBenchError(f"GET /health failed: status={status} body={body!r}")
        return body

    def wait_ready(
        self,
        *,
        timeout: float = 180.0,
        proc: subprocess.Popen[Any] | None = None,
        log_path: Path | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        last_error: str | None = None
        while time.perf_counter() - t0 < timeout:
            if proc is not None and proc.poll() is not None:
                tail = _tail_file(log_path) if log_path is not None else ""
                raise LLMBenchError(
                    f"LLM server exited before becoming ready (rc={proc.returncode}).\n{tail}"
                )
            try:
                health = self.query_health(timeout=2.0)
                if str(health.get("status", "")).lower() == "ok":
                    self.model_id = str(health.get("model_id") or "")
                    if not self.model_id:
                        _, models = _http_json(self._endpoint_url("models"), timeout=5.0)
                        data = models.get("data") if isinstance(models, dict) else None
                        if isinstance(data, list) and data and isinstance(data[0], dict):
                            self.model_id = str(data[0].get("id") or "")
                    if not self.model_id:
                        raise LLMBenchError("Server is ready but did not report a model_id.")
                    return health
                last_error = f"health status={health.get('status')!r}"
            except (urllib.error.URLError, OSError, TimeoutError, LLMBenchError, json.JSONDecodeError) as exc:
                last_error = str(exc)
            time.sleep(0.25)
        tail = _tail_file(log_path) if log_path is not None else ""
        raise LLMBenchError(
            f"Timed out after {timeout:.1f}s waiting for LLM server readiness "
            f"(last error: {last_error}).\n{tail}"
        )

    def chat_sync(
        self,
        prompt: str,
        max_tokens: int,
        *,
        temperature: float = 0.0,
        user: str | None = None,
    ) -> dict[str, Any]:
        path = "chat/completions" if self.api == "chat" else "completions"
        payload = self._payload(
            prompt, max_tokens, user=user, stream=False, temperature=temperature
        )
        t0 = time.perf_counter()
        status, body = _http_json(
            self._endpoint_url(path),
            payload,
            timeout=self.timeout,
        )
        elapsed = time.perf_counter() - t0
        if status != 200 or not isinstance(body, dict):
            raise LLMBenchError(
                f"POST /v1/{path} failed: status={status} body={str(body)[:400]}"
            )
        choice = (body.get("choices") or [{}])[0]
        message = choice.get("message") if self.api == "chat" else None
        text = (
            str(message.get("content") or "")
            if isinstance(message, dict)
            else str(choice.get("text") or "")
        )
        usage = body.get("usage") or {}
        return {
            "text": text,
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "cached_tokens": int(
                (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            ),
            "total_s": float(elapsed),
        }

    def chat_stream(
        self,
        prompt: str,
        max_tokens: int,
        *,
        temperature: float = 0.0,
        user: str | None = None,
    ) -> dict[str, Any]:
        path = "chat/completions" if self.api == "chat" else "completions"
        payload = self._payload(
            prompt, max_tokens, user=user, stream=True, temperature=temperature
        )
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self._endpoint_url(path),
            data=data,
            headers={"Content-Type": "application/json", **self._headers(sse=True)},
            method="POST",
        )
        t0 = time.perf_counter()
        first_chunk_s: float | None = None
        chunks = 0
        finish_reason = None
        usage: dict[str, Any] = {}
        parts: list[str] = []
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj.get("error"), dict):
                        raise LLMBenchError(f"Stream error: {obj['error']}")
                    if isinstance(obj.get("usage"), dict):
                        usage = obj["usage"]
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice.get("finish_reason")
                    if self.api == "chat":
                        delta = choice.get("delta") or {}
                        piece = str(delta.get("content") or delta.get("reasoning_content") or "")
                    else:
                        piece = str(choice.get("text") or "")
                    if piece:
                        if first_chunk_s is None:
                            first_chunk_s = time.perf_counter() - t0
                        chunks += 1
                        parts.append(piece)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            raise LLMBenchError(
                f"POST /v1/{path} (stream) failed: status={exc.code} body={body[:400]}"
            ) from exc
        total_s = time.perf_counter() - t0
        completion_tokens = int(usage.get("completion_tokens", 0))
        return {
            "text": "".join(parts),
            "finish_reason": finish_reason,
            "ttft_s": float(first_chunk_s if first_chunk_s is not None else total_s),
            "saw_chunk": first_chunk_s is not None,
            "chunks": int(chunks),
            "total_s": float(total_s),
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": completion_tokens,
            "cached_tokens": int(
                (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            ),
        }


# --------------------------------------------------------------------------- #
# Managed Server Process                                                      #
# --------------------------------------------------------------------------- #


@dataclass
class ServerConfig:
    bundle_dir: Path
    backend: str = "ort"
    uri: str = "npu://"
    plugin: Path | None = None
    ep: str = "custom_op"
    ep_plugin: Path | None = None
    engine_mask: str | None = None
    fallback_policy: str | None = None
    hw_dir: Path | None = None
    template: str | None = None
    max_kv_slots: int = 0
    max_kv_ram_mib: float = 0.0
    max_context_len: int = 2048
    ort_threads: int | None = None
    inter_op_threads: int | None = None
    api_key: str | None = None
    model_id: str | None = None
    extra_args: Sequence[str] = ()
    start_timeout_s: float = 180.0
    log_level: str = "warning"


def _tail_file(path: Path | None, max_chars: int = 4000) -> str:
    if path is None or not path.is_file():
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-max_chars:]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_plugin(cfg: ServerConfig) -> Path | None:
    if cfg.plugin is not None:
        return Path(cfg.plugin)
    if cfg.hw_dir is not None:
        cand = Path(cfg.hw_dir) / "liblitenpu_ort.so"
        if cand.is_file():
            return cand
    return None


@contextmanager
def managed_llm_server(
    cfg: ServerConfig,
    *,
    log_path: Path,
) -> Iterator[tuple[LlmBenchClient, dict[str, Any], float]]:
    """Start one `software/llm/serve_llm.py` subprocess and yield a ready client."""
    repo = _repo_root()
    script = repo / "software" / "llm" / "serve_llm.py"
    if not script.is_file():
        raise LLMBenchError(f"LLM server script not found: {script}")
    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}/v1"
    cmd: list[str] = [
        sys.executable,
        str(script),
        "--backend",
        str(cfg.backend),
        "--bundle-dir",
        str(Path(cfg.bundle_dir)),
        "--uri",
        str(cfg.uri),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-kv-slots",
        str(int(cfg.max_kv_slots)),
        "--max-kv-ram-mib",
        str(float(cfg.max_kv_ram_mib)),
        "--max-context-len",
        str(int(cfg.max_context_len)),
        "--log-level",
        str(cfg.log_level),
    ]
    plugin = _resolve_plugin(cfg)
    if plugin is not None:
        cmd.extend(["--plugin", str(plugin)])
    if cfg.ep and cfg.ep != "custom_op":
        cmd.extend(["--ep", str(cfg.ep)])
    if cfg.ep_plugin is not None:
        cmd.extend(["--ep-plugin", str(cfg.ep_plugin)])
    if cfg.engine_mask:
        cmd.extend(["--engine-mask", str(cfg.engine_mask)])
    if cfg.fallback_policy:
        cmd.extend(["--fallback-policy", str(cfg.fallback_policy)])
    if cfg.hw_dir is not None:
        cmd.extend(["--hw-dir", str(Path(cfg.hw_dir))])
    if cfg.template:
        cmd.extend(["--template", str(cfg.template)])
    if cfg.ort_threads is not None:
        cmd.extend(["--ort-threads", str(int(cfg.ort_threads))])
    if cfg.inter_op_threads is not None:
        cmd.extend(["--inter-op-threads", str(int(cfg.inter_op_threads))])
    if cfg.api_key:
        cmd.extend(["--api-key", str(cfg.api_key)])
    if cfg.model_id:
        cmd.extend(["--model-id", str(cfg.model_id)])
    cmd.extend([str(a) for a in cfg.extra_args])

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w", encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    client = LlmBenchClient(
        base_url,
        api="chat",
        timeout=600.0,
        api_key=cfg.api_key,
    )
    try:
        health = client.wait_ready(
            timeout=float(cfg.start_timeout_s),
            proc=proc,
            log_path=log_path,
        )
        startup_s = time.perf_counter() - t0
        yield client, health, startup_s
    finally:
        try:
            proc.terminate()
            try:
                proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10.0)
        finally:
            log_file.close()


# --------------------------------------------------------------------------- #
# Benchmark Suites                                                            #
# --------------------------------------------------------------------------- #


def _run_prefill_suite(
    client: LlmBenchClient,
    targets: Sequence[int],
    *,
    nonce_prefix: str,
    prompt_fn: Any,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for idx, target in enumerate(targets):
        prompt = prompt_fn(int(target), f"{nonce_prefix}-prefill-{idx}-{target}")
        res = client.chat_sync(
            prompt,
            max_tokens=1,
            temperature=0.0,
            user=client._next_user("prefill"),
        )
        prompt_tokens = max(1, int(res["prompt_tokens"]))
        total_s = max(float(res["total_s"]), 1e-9)
        rows.append(
            {
                "target": int(target),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": int(res["completion_tokens"]),
                "total_s": total_s,
                "cached_tokens": int(res["cached_tokens"]),
                "effective_tok_per_s": prompt_tokens / total_s,
            }
        )
    fit = fit_linear(
        [float(r["prompt_tokens"]) for r in rows],
        [float(r["total_s"]) for r in rows],
    )
    slope = fit["slope_s"]
    return {
        "rows": rows,
        "fit": {
            "intercept_s": float(fit["intercept_s"]),
            "ms_per_token": float(slope * 1000.0),
            "prefill_tok_per_s": float(1.0 / slope) if slope > 0 else 0.0,
            "r2": float(fit["r2"]),
        },
    }


def _run_decode_suite(
    client: LlmBenchClient,
    max_tokens_list: Sequence[int],
    *,
    nonce_prefix: str,
    prompt_fn: Any,
) -> dict[str, Any]:
    prompt = (
        prompt_fn(40, f"{nonce_prefix}-decode").rstrip()
        + " Continue this technical explanation in detail:"
    )
    rows: list[dict[str, Any]] = []
    for max_tokens in max_tokens_list:
        res = client.chat_sync(
            prompt,
            max_tokens=int(max_tokens),
            temperature=0.0,
            user=client._next_user("decode"),
        )
        completion_tokens = int(res["completion_tokens"])
        total_s = max(float(res["total_s"]), 1e-9)
        rows.append(
            {
                "max_tokens": int(max_tokens),
                "prompt_tokens": int(res["prompt_tokens"]),
                "completion_tokens": completion_tokens,
                "total_s": total_s,
                "finish_reason": res["finish_reason"],
                "cached_tokens": int(res["cached_tokens"]),
                "effective_e2e_tok_per_s": completion_tokens / total_s,
            }
        )
    # Robustness for tiny chat models that emit EOS early: if every row stopped
    # at the same token count, add one shorter row to anchor the linear fit.
    distinct = {int(r["completion_tokens"]) for r in rows if int(r["completion_tokens"]) > 0}
    if len(distinct) < 2:
        anchor_max = max(4, min(distinct) // 2) if distinct else 8
        res = client.chat_sync(
            prompt,
            max_tokens=int(anchor_max),
            temperature=0.0,
            user=client._next_user("decode-anchor"),
        )
        completion_tokens = int(res["completion_tokens"])
        total_s = max(float(res["total_s"]), 1e-9)
        rows.append(
            {
                "max_tokens": int(anchor_max),
                "prompt_tokens": int(res["prompt_tokens"]),
                "completion_tokens": completion_tokens,
                "total_s": total_s,
                "finish_reason": res["finish_reason"],
                "cached_tokens": int(res["cached_tokens"]),
                "effective_e2e_tok_per_s": completion_tokens / total_s,
                "fit_anchor": True,
            }
        )
    fit_rows = [r for r in rows if int(r["completion_tokens"]) > 0]
    if len(fit_rows) < 2:
        raise LLMBenchError("Decode suite produced fewer than two completed-generation rows.")
    fit = fit_linear(
        [float(r["completion_tokens"]) for r in fit_rows],
        [float(r["total_s"]) for r in fit_rows],
    )
    slope = fit["slope_s"]
    return {
        "rows": rows,
        "fit": {
            "intercept_s": float(fit["intercept_s"]),
            "ms_per_token": float(slope * 1000.0),
            "decode_tok_per_s": float(1.0 / slope) if slope > 0 else 0.0,
            "r2": float(fit["r2"]),
        },
    }


def _run_stream_ttft_suite(
    client: LlmBenchClient,
    cases: Sequence[tuple[str, str]],
    *,
    max_tokens: int = 64,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, (label, prompt) in enumerate(cases):
        res = client.chat_stream(
            prompt,
            max_tokens=int(max_tokens),
            temperature=0.0,
            user=client._next_user(f"stream-{idx}"),
        )
        total_s = max(float(res["total_s"]), 1e-9)
        ttft_s = max(float(res["ttft_s"]), 1e-9)
        decode_window = max(total_s - ttft_s, 1e-9)
        completion_tokens = int(res["completion_tokens"])
        rows.append(
            {
                "label": str(label),
                "prompt_tokens": int(res["prompt_tokens"]),
                "completion_tokens": completion_tokens,
                "ttft_observed_s": float(res["ttft_s"]),
                "total_s": total_s,
                "chunks": int(res["chunks"]),
                "decode_tok_per_s": completion_tokens / decode_window,
                "chunk_rate_per_s": int(res["chunks"]) / decode_window,
            }
        )
    return rows


def _run_concurrency_suite(
    client: LlmBenchClient,
    levels: Sequence[int],
    *,
    nonce_prefix: str,
    prompt_fn: Any,
    max_tokens: int = DEFAULT_DECODE_TOKENS,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    prompt = prompt_fn(40, f"{nonce_prefix}-concurrency")
    for level in levels:
        conc = max(1, int(level))

        def _one(i: int) -> dict[str, Any]:
            res = client.chat_sync(
                f"{prompt} (stream {i})",
                max_tokens=int(max_tokens),
                temperature=0.0,
                user=client._next_user(f"conc{conc}"),
            )
            return {
                "latency_s": float(res["total_s"]),
                "completion_tokens": int(res["completion_tokens"]),
                "ok": True,
            }

        t0 = time.perf_counter()
        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=conc) as pool:
            futures = [pool.submit(_one, i) for i in range(conc)]
            for fut in as_completed(futures):
                try:
                    results.append(fut.result())
                except Exception:  # noqa: BLE001 - recorded as failed request
                    results.append({"latency_s": 0.0, "completion_tokens": 0, "ok": False})
        wall_s = max(time.perf_counter() - t0, 1e-9)
        ok_results = [r for r in results if r["ok"]]
        latencies = [float(r["latency_s"]) for r in ok_results]
        total_tokens = sum(int(r["completion_tokens"]) for r in ok_results)
        per_req = [
            int(r["completion_tokens"]) / max(float(r["latency_s"]), 1e-9)
            for r in ok_results
        ]
        rows.append(
            {
                "concurrency": conc,
                "wall_s": float(wall_s),
                "requests_ok": len(ok_results),
                "total_completion_tokens": int(total_tokens),
                "aggregate_tok_per_s": float(total_tokens / wall_s),
                "latency_min_s": float(min(latencies)) if latencies else 0.0,
                "latency_mean_s": float(statistics.mean(latencies)) if latencies else 0.0,
                "latency_max_s": float(max(latencies)) if latencies else 0.0,
                "single_request_tok_per_s_mean": (
                    float(statistics.mean(per_req)) if per_req else 0.0
                ),
            }
        )
    return rows


def _run_opentpu_reference_suite(
    client: LlmBenchClient,
    *,
    nonce_prefix: str,
    prompt_fn: Any,
    prompt_tokens_target: int = 512,
    max_tokens: int = DEFAULT_REFERENCE_MAX_TOKENS,
) -> dict[str, Any]:
    """Mirror openTPU's headline method: 512-token prefill, 64-token decode."""
    prompt_prefill = prompt_fn(prompt_tokens_target, f"{nonce_prefix}-ref-prefill")
    prompt_decode = (
        prompt_fn(prompt_tokens_target, f"{nonce_prefix}-ref-decode").rstrip()
        + " Continue this technical explanation in detail:"
    )
    prefill_res = client.chat_sync(
        prompt_prefill,
        max_tokens=1,
        temperature=0.0,
        user=client._next_user("ref-prefill"),
    )
    prefill_tokens = max(1, int(prefill_res["prompt_tokens"]))
    prefill_s = max(float(prefill_res["total_s"]), 1e-9)
    decode_res = client.chat_stream(
        prompt_decode,
        max_tokens=int(max_tokens),
        temperature=0.0,
        user=client._next_user("ref-decode"),
    )
    total_s = max(float(decode_res["total_s"]), 1e-9)
    ttft_s = max(float(decode_res["ttft_s"]), 1e-9)
    completion_tokens = int(decode_res["completion_tokens"])
    decode_window = max(total_s - ttft_s, 1e-9)
    decode_tokens_after_first = max(completion_tokens - 1, 0)
    return {
        "prompt_target": int(prompt_tokens_target),
        "prompt_tokens": prefill_tokens,
        "prefill_s": prefill_s,
        "prefill_tok_per_s": prefill_tokens / prefill_s,
        "decode_s": decode_window,
        "decode_completion_tokens": completion_tokens,
        "total_s": total_s,
        "decode_tok_per_s": (
            decode_tokens_after_first / decode_window
            if decode_tokens_after_first > 0
            else completion_tokens / decode_window
        ),
        "decode_e2e_tok_per_s": completion_tokens / total_s,
        "finish_reason": decode_res["finish_reason"],
        "cached_tokens": int(decode_res["cached_tokens"]),
    }


# --------------------------------------------------------------------------- #
# Orchestration & Reports                                                     #
# --------------------------------------------------------------------------- #


def _parse_csv_ints(text: str) -> list[int]:
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def _parse_suites(suites: Sequence[str]) -> list[str]:
    out: list[str] = []
    for raw in suites:
        for item in str(raw).split(","):
            name = item.strip().lower()
            if not name:
                continue
            if name == "all":
                for s in DEFAULT_SUITES:
                    if s not in out:
                        out.append(s)
                continue
            if name not in DEFAULT_SUITES:
                raise LLMBenchError(
                    f"Unknown suite {name!r}; expected one of {', '.join(DEFAULT_SUITES)} or 'all'."
                )
            if name not in out:
                out.append(name)
    if not out:
        raise LLMBenchError("At least one benchmark suite must be selected.")
    return out


def run_llm_benchmark(
    *,
    client: LlmBenchClient,
    bundle_summary: dict[str, Any],
    suites: Sequence[str],
    prefill_targets: Sequence[int] = DEFAULT_PREFILL_TARGETS,
    decode_max_tokens: Sequence[int] = DEFAULT_DECODE_MAX_TOKENS,
    concurrency_levels: Sequence[int] = DEFAULT_CONCURRENCY,
    stream_cases: Sequence[tuple[str, str]] = DEFAULT_STREAM_CASES,
    decode_concurrency_tokens: int = DEFAULT_DECODE_TOKENS,
    reference_prompt_tokens: int = 512,
    reference_max_tokens: int = DEFAULT_REFERENCE_MAX_TOKENS,
    health_start: dict[str, Any] | None = None,
    startup_s: float | None = None,
) -> dict[str, Any]:
    """Run the requested suites on one ready server client and return a report."""
    health = health_start if health_start is not None else client.query_health()
    client.model_id = client.model_id or str(health.get("model_id") or "")
    if not client.model_id:
        raise LLMBenchError("Cannot determine server model_id.")
    label = str(bundle_summary.get("label") or client.model_id)
    nonce_prefix = _slugify(label)
    selected = _parse_suites(suites)
    report: dict[str, Any] = {
        "schema_version": 1,
        "model": label,
        "model_id": client.model_id,
        "bundle": bundle_summary,
        "endpoint": client.base_url,
        "api": client.api,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "suites": selected,
        "server_startup_s": float(startup_s) if startup_s is not None else None,
        "health_start": health,
    }
    tok = _load_tokenizer(Path(bundle_summary["bundle_dir"]) if bundle_summary.get("bundle_dir") else None)
    overhead_tokens = 0
    if tok is not None:
        try:
            probe_text = "hello"
            probe_res = client.chat_sync(
                probe_text,
                max_tokens=1,
                temperature=0.0,
                user=client._next_user("calib"),
            )
            raw_probe = len(tok.encode(probe_text, add_special_tokens=False).ids)
            overhead_tokens = max(0, int(probe_res["prompt_tokens"]) - raw_probe)
        except Exception:  # noqa: BLE001 - fall back to heuristic prompt lengths
            tok = None
    report["prompt_calibration"] = {
        "tokenizer_loaded": tok is not None,
        "template_overhead_tokens": int(overhead_tokens),
    }

    def prompt_fn(target_tokens: int, nonce: str = "") -> str:
        tgt = max(8, int(target_tokens))
        short_nonce = hashlib.sha256(str(nonce).encode("utf-8")).hexdigest()[:6] if nonce else ""
        if tok is not None:
            raw = max(4, tgt - int(overhead_tokens))
            return _build_tokenizer_prompt(tok, raw, short_nonce)
        return make_prompt(tgt, short_nonce)

    t0 = time.perf_counter()
    if "prefill" in selected:
        report["prefill"] = _run_prefill_suite(
            client, prefill_targets, nonce_prefix=nonce_prefix, prompt_fn=prompt_fn
        )
    if "decode" in selected:
        report["decode"] = _run_decode_suite(
            client, decode_max_tokens, nonce_prefix=nonce_prefix, prompt_fn=prompt_fn
        )
    if "opentpu" in selected:
        report["opentpu_reference"] = _run_opentpu_reference_suite(
            client,
            nonce_prefix=nonce_prefix,
            prompt_fn=prompt_fn,
            prompt_tokens_target=int(reference_prompt_tokens),
            max_tokens=int(reference_max_tokens),
        )
    if "stream_ttft" in selected:
        report["stream_ttft"] = _run_stream_ttft_suite(client, stream_cases)
    if "concurrency" in selected:
        report["concurrency"] = _run_concurrency_suite(
            client,
            concurrency_levels,
            nonce_prefix=nonce_prefix,
            prompt_fn=prompt_fn,
            max_tokens=int(decode_concurrency_tokens),
        )
    report["total_bench_s"] = float(time.perf_counter() - t0)
    try:
        report["health_end"] = client.query_health()
    except Exception:  # noqa: BLE001 - optional telemetry
        report["health_end"] = None
    return report


def _prefill_512_value(report: dict[str, Any]) -> float | None:
    prefill = report.get("prefill")
    if isinstance(prefill, dict):
        for row in prefill.get("rows") or []:
            if int(row.get("target", 0)) == 512:
                return float(row.get("effective_tok_per_s", 0.0))
        fit = prefill.get("fit") or {}
        if fit.get("prefill_tok_per_s"):
            return float(fit["prefill_tok_per_s"])
    ref = report.get("opentpu_reference")
    if isinstance(ref, dict) and ref.get("prefill_tok_per_s"):
        return float(ref["prefill_tok_per_s"])
    return None


def format_llm_benchmark_markdown(reports: Sequence[dict[str, Any]], *, title: str = "LiteNPU LLM Benchmark Report") -> str:
    """Render one or more benchmark reports into a GitHub-Flavored Markdown summary."""
    lines = [f"# {title}", ""]
    if reports:
        first = reports[0]
        health = first.get("health_start") or {}
        tele = health.get("hw_telemetry") or {}
        device = health.get("device_name") or tele.get("device")
        total_vram_mib = tele.get("vram_total_mib")
        if total_vram_mib is None and tele.get("mem_total_bytes") is not None:
            total_vram_mib = round(float(tele["mem_total_bytes"]) / (1024.0 * 1024.0), 2)
        lines.extend(
            [
                f"- **Generated**: `{first.get('time', '')}`",
                f"- **Device**: `{device}` | URI: `{health.get('uri')}` | "
                f"backend: `{health.get('backend')}`",
                f"- **VRAM**: allocated `{health.get('vram_allocated_mib')}` MiB | "
                f"total `{total_vram_mib}` MiB | "
                f"failed jobs `{tele.get('failed_jobs')}`",
                f"- **Hardware telemetry**: `{json.dumps(tele, ensure_ascii=False)}`",
                "",
                "## Headline Throughput (openTPU-style method)",
                "",
                "Decode/prefill include host ORT graph + LiteNPU plugin + NPU runtime. "
                "`Decode (fit)` is the linear-fit slope of decode-only latency over completion lengths; "
                "`Decode 512p+64` is 64 greedy tokens after a 512-token prompt.",
                "",
                "| Model | Arch / Layers / Hidden / Vocab | VRAM MiB | Prefill tok/s (fit) | "
                "Prefill 512 tok/s | Decode tok/s (fit) | Decode 512p+64 tok/s | "
                "TTFT short (s) | C=4 agg tok/s | Failed jobs |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for rep in reports:
            bundle = rep.get("bundle") or {}
            cfg = bundle.get("llm_config") or {}
            arch = cfg.get("model_type") or bundle.get("architecture") or "-"
            layers = cfg.get("num_hidden_layers", "-")
            hidden = cfg.get("hidden_size", "-")
            vocab = cfg.get("vocab_size", "-")
            vram_mib = None
            if bundle.get("estimated_vram_1x_bytes") is not None:
                vram_mib = float(bundle["estimated_vram_1x_bytes"]) / (1024.0 * 1024.0)
            end_health = rep.get("health_end") or rep.get("health_start") or {}
            end_tele = end_health.get("hw_telemetry") or {}
            failed = end_tele.get("failed_jobs", "n/a")
            prefill_fit = ((rep.get("prefill") or {}).get("fit") or {}).get("prefill_tok_per_s")
            prefill_512 = _prefill_512_value(rep)
            decode_fit = ((rep.get("decode") or {}).get("fit") or {}).get("decode_tok_per_s")
            ref = rep.get("opentpu_reference") or {}
            decode_ref = ref.get("decode_tok_per_s")
            stream_rows = rep.get("stream_ttft") or []
            ttft = stream_rows[0].get("ttft_observed_s") if stream_rows else None
            conc_rows = rep.get("concurrency") or []
            agg4 = None
            for row in conc_rows:
                if int(row.get("concurrency", 0)) == 4:
                    agg4 = row.get("aggregate_tok_per_s")
                    break

            def _fmt(val: Any, digits: int = 2) -> str:
                return f"{float(val):.{digits}f}" if isinstance(val, (int, float)) else "n/a"

            lines.append(
                f"| `{rep.get('model')}` | {arch} / {layers} / {hidden} / {vocab} | "
                f"{_fmt(vram_mib, 1)} | {_fmt(prefill_fit, 1)} | {_fmt(prefill_512, 1)} | "
                f"{_fmt(decode_fit, 2)} | {_fmt(decode_ref, 2)} | "
                f"{_fmt(ttft, 3)} | {_fmt(agg4, 2)} | {failed} |"
            )
        lines.append("")

    for rep in reports:
        name = rep.get("model")
        lines.extend(
            [
                f"## Details: `{name}`",
                "",
                f"- Endpoint: `{rep.get('endpoint')}` | API: `{rep.get('api')}` | "
                f"suites: `{', '.join(rep.get('suites') or [])}` | "
                f"total: `{float(rep.get('total_bench_s', 0.0)):.1f}s`",
            ]
        )
        if rep.get("server_startup_s") is not None:
            lines.append(f"- Server startup/load: `{float(rep['server_startup_s']):.2f}s`")
        prefill = rep.get("prefill")
        if isinstance(prefill, dict):
            fit = prefill.get("fit") or {}
            lines.extend(
                [
                    "",
                    f"**Prefill**: `{float(fit.get('prefill_tok_per_s', 0.0)):.2f} tok/s` "
                    f"(intercept `{float(fit.get('intercept_s', 0.0)):.4f}s`, "
                    f"`{float(fit.get('ms_per_token', 0.0)):.4f} ms/tok`, R² `{float(fit.get('r2', 0.0)):.5f}`)",
                    "",
                    "| Target | Prompt Tokens | Total (s) | Effective tok/s | Cached Tokens |",
                    "| ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for row in prefill.get("rows") or []:
                lines.append(
                    f"| {row['target']} | {row['prompt_tokens']} | {float(row['total_s']):.4f} | "
                    f"{float(row['effective_tok_per_s']):.2f} | {row.get('cached_tokens', 0)} |"
                )
        decode = rep.get("decode")
        if isinstance(decode, dict):
            fit = decode.get("fit") or {}
            lines.extend(
                [
                    "",
                    f"**Decode**: `{float(fit.get('decode_tok_per_s', 0.0)):.2f} tok/s` "
                    f"(intercept `{float(fit.get('intercept_s', 0.0)):.4f}s`, "
                    f"`{float(fit.get('ms_per_token', 0.0)):.3f} ms/tok`, R² `{float(fit.get('r2', 0.0)):.5f}`)",
                    "",
                    "| Max Tokens | Completion Tokens | Total (s) | E2E tok/s | Finish |",
                    "| ---: | ---: | ---: | ---: | :--- |",
                ]
            )
            for row in decode.get("rows") or []:
                lines.append(
                    f"| {row['max_tokens']} | {row['completion_tokens']} | {float(row['total_s']):.4f} | "
                    f"{float(row['effective_e2e_tok_per_s']):.2f} | {row.get('finish_reason')} |"
                )
        ref = rep.get("opentpu_reference")
        if isinstance(ref, dict):
            lines.extend(
                [
                    "",
                    f"**openTPU-style reference**: prompt `{ref['prompt_tokens']}` tokens, "
                    f"prefill `{float(ref['prefill_tok_per_s']):.2f} tok/s`; "
                    f"decode `{ref['decode_completion_tokens']}` tokens after 512 prompt = "
                    f"`{float(ref['decode_tok_per_s']):.2f} tok/s` "
                    f"(e2e `{float(ref['decode_e2e_tok_per_s']):.2f} tok/s`, "
                    f"finish `{ref.get('finish_reason')}`).",
                ]
            )
        stream_rows = rep.get("stream_ttft")
        if isinstance(stream_rows, list) and stream_rows:
            lines.extend(
                [
                    "",
                    "**Streaming TTFT**",
                    "",
                    "| Case | Prompt Tokens | Completion Tokens | TTFT (s) | Total (s) | Decode tok/s | Chunks |",
                    "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for row in stream_rows:
                lines.append(
                    f"| {row['label']} | {row['prompt_tokens']} | {row['completion_tokens']} | "
                    f"{float(row['ttft_observed_s']):.3f} | {float(row['total_s']):.3f} | "
                    f"{float(row['decode_tok_per_s']):.2f} | {row['chunks']} |"
                )
        conc_rows = rep.get("concurrency")
        if isinstance(conc_rows, list) and conc_rows:
            lines.extend(
                [
                    "",
                    "**Concurrency**",
                    "",
                    "| Concurrency | Wall (s) | Requests OK | Completion Tokens | Aggregate tok/s | Latency Mean (s) | Single-Request tok/s |",
                    "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for row in conc_rows:
                lines.append(
                    f"| {row['concurrency']} | {float(row['wall_s']):.3f} | {row['requests_ok']} | "
                    f"{row['total_completion_tokens']} | {float(row['aggregate_tok_per_s']):.2f} | "
                    f"{float(row['latency_mean_s']):.3f} | "
                    f"{float(row['single_request_tok_per_s_mean']):.2f} |"
                )
        lines.append("")
    return "\n".join(lines)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_llm_benchmarks(
    *,
    bundle_dirs: Sequence[Path] | None = None,
    endpoint: str | None = None,
    out_dir: Path | None = None,
    out_json: Path | None = None,
    out_md: Path | None = None,
    suites: Sequence[str] = DEFAULT_SUITES,
    prefill_targets: Sequence[int] = DEFAULT_PREFILL_TARGETS,
    decode_max_tokens: Sequence[int] = DEFAULT_DECODE_MAX_TOKENS,
    concurrency_levels: Sequence[int] = DEFAULT_CONCURRENCY,
    stream_cases: Sequence[tuple[str, str]] = DEFAULT_STREAM_CASES,
    decode_concurrency_tokens: int = DEFAULT_DECODE_TOKENS,
    reference_prompt_tokens: int = 512,
    reference_max_tokens: int = DEFAULT_REFERENCE_MAX_TOKENS,
    server_cfg: ServerConfig | None = None,
    api: str = "chat",
    api_key: str | None = None,
    request_timeout: float = 600.0,
    allow_error: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Benchmark one or more bundles (managed servers) or an existing endpoint.

    Returns `(reports, errors)`.  When `allow_error` is false, the first error is raised.
    """
    out_root = Path(out_dir) if out_dir is not None else _repo_root() / "build" / "llm_benchmark"
    out_root.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    if endpoint:
        if bundle_dirs and len(bundle_dirs) > 1:
            raise LLMBenchError("--endpoint can only be combined with a single --bundle-dir.")
        bundle_dir = Path(bundle_dirs[0]) if bundle_dirs else None
        summary = (
            load_bundle_summary(bundle_dir)
            if bundle_dir is not None
            else {
                "bundle_dir": None,
                "label": "endpoint",
                "manifest_present": False,
            }
        )
        client = LlmBenchClient(
            endpoint,
            api=api,
            timeout=float(request_timeout),
            api_key=api_key,
        )
        try:
            t0 = time.perf_counter()
            health = client.wait_ready(timeout=30.0)
            startup_s = time.perf_counter() - t0
            rep = run_llm_benchmark(
                client=client,
                bundle_summary=summary,
                suites=suites,
                prefill_targets=prefill_targets,
                decode_max_tokens=decode_max_tokens,
                concurrency_levels=concurrency_levels,
                stream_cases=stream_cases,
                decode_concurrency_tokens=decode_concurrency_tokens,
                reference_prompt_tokens=reference_prompt_tokens,
                reference_max_tokens=reference_max_tokens,
                health_start=health,
                startup_s=startup_s,
            )
            reports.append(rep)
            slug = _slugify(str(summary.get("label") or rep.get("model") or "endpoint"))
            _write_json(out_root / f"{slug}.json", rep)
        except Exception as exc:  # noqa: BLE001 - recorded per model
            errors.append({"model": summary.get("label"), "error": str(exc)})
            if not allow_error:
                raise
        _write_summary_files(out_root, reports, errors, out_json=out_json, out_md=out_md)
        return reports, errors

    if not bundle_dirs:
        raise LLMBenchError("Provide --bundle-dir (one or more) or --endpoint.")
    for raw_bundle in bundle_dirs:
        bdir = Path(raw_bundle)
        if not bdir.is_dir():
            err = {"model": str(bdir), "error": f"Bundle directory not found: {bdir}"}
            errors.append(err)
            if not allow_error:
                raise LLMBenchError(err["error"])
            continue
        summary = load_bundle_summary(bdir)
        slug = _slugify(str(summary.get("label") or bdir.name))
        cfg = server_cfg or ServerConfig(bundle_dir=bdir)
        cfg = ServerConfig(**{**cfg.__dict__, "bundle_dir": bdir})
        log_path = out_root / "logs" / f"{slug}.server.log"
        try:
            with managed_llm_server(cfg, log_path=log_path) as (client, health, startup_s):
                client.api = str(api).strip().lower()
                client.timeout = float(request_timeout)
                if client.api not in ("chat", "completions"):
                    raise LLMBenchError(
                        f"Unsupported API kind {api!r}; expected 'chat' or 'completions'."
                    )
                rep = run_llm_benchmark(
                    client=client,
                    bundle_summary=summary,
                    suites=suites,
                    prefill_targets=prefill_targets,
                    decode_max_tokens=decode_max_tokens,
                    concurrency_levels=concurrency_levels,
                    stream_cases=stream_cases,
                    decode_concurrency_tokens=decode_concurrency_tokens,
                    reference_prompt_tokens=reference_prompt_tokens,
                    reference_max_tokens=reference_max_tokens,
                    health_start=health,
                    startup_s=startup_s,
                )
            rep["server_log"] = str(log_path)
            reports.append(rep)
            _write_json(out_root / f"{slug}.json", rep)
        except Exception as exc:  # noqa: BLE001 - recorded per model
            tail = _tail_file(log_path, max_chars=1500)
            errors.append(
                {
                    "model": summary.get("label") or bdir.name,
                    "bundle_dir": str(bdir),
                    "error": str(exc),
                    "server_log_tail": tail,
                }
            )
            if not allow_error:
                raise
    _write_summary_files(out_root, reports, errors, out_json=out_json, out_md=out_md)
    return reports, errors


def _write_summary_files(
    out_root: Path,
    reports: Sequence[dict[str, Any]],
    errors: Sequence[dict[str, Any]],
    *,
    out_json: Path | None,
    out_md: Path | None = None,
) -> None:
    md_text = format_llm_benchmark_markdown(reports)
    if errors:
        md_text += "\n## Errors\n\n"
        for err in errors:
            md_text += f"- `{err.get('model')}`: {err.get('error')}\n"
            tail = err.get("server_log_tail")
            if tail:
                md_text += f"\n```text\n{tail}\n```\n"
    summary_payload = {
        "schema_version": 1,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": list(reports),
        "errors": list(errors),
    }
    _write_json(out_root / "llm_bench_summary.json", summary_payload)
    (out_root / "llm_bench_summary.md").write_text(md_text, encoding="utf-8")
    if out_md is not None:
        target_md = Path(out_md)
        target_md.parent.mkdir(parents=True, exist_ok=True)
        target_md.write_text(md_text, encoding="utf-8")
    if out_json is not None:
        target = Path(out_json)
        if len(reports) == 1 and not errors:
            _write_json(target, reports[0])
        else:
            _write_json(target, summary_payload)
    if len(reports) == 1 and not errors:
        _write_json(out_root / "llm_bench_results.json", reports[0])


def parse_targets_csv(text: str) -> tuple[int, ...]:
    vals = _parse_csv_ints(text)
    if not vals:
        raise LLMBenchError("Expected a non-empty comma-separated integer list.")
    return tuple(vals)
