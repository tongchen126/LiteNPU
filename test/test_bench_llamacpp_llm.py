#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unit tests for the pure-stdlib ``bench/llamacpp_llm/`` benchmark package."""

from __future__ import annotations

import ast
import ctypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.llamacpp_llm import bench as llamacpp_bench  # noqa: E402
from bench.llamacpp_llm import cli as llamacpp_cli  # noqa: E402
from software.llamacpp import launcher as _launcher  # noqa: E402
from tools.check_layers import find_absolute_paths_in_text  # noqa: E402

BENCH_PKG_DIR = REPO_ROOT / "bench" / "llamacpp_llm"

_GGUF_UINT32 = 4
_GGUF_STRING = 8


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(path: Path, kvs: list[tuple[str, int, Any]]) -> Path:
    buf = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 2, len(kvs)))
    for key, vtype, val in kvs:
        buf.extend(_pack_gguf_str(key))
        buf.extend(struct.pack("<I", vtype))
        if vtype == _GGUF_STRING:
            buf.extend(_pack_gguf_str(str(val)))
        elif vtype == _GGUF_UINT32:
            buf.extend(struct.pack("<I", int(val)))
        else:
            raise AssertionError(f"Unsupported type {vtype}")
    buf.extend(b"\x00" * 64)
    path.write_bytes(bytes(buf))
    return path


def _env_without_pythonpath() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    return env


def _make_dev(idx: int, vram_mib: int) -> _launcher.NpuDeviceInfo:
    vram_bytes = vram_mib * 1024 * 1024
    return _launcher.NpuDeviceInfo(
        uri=f"npu://{idx}",
        ggml_device_name=f"LiteNPU{idx}",
        moe_buft_name=f"LiteNPU{idx}_MoE",
        name=f"Card{idx}",
        num_cores=2,
        mem_total_bytes=vram_bytes,
        mem_free_bytes=vram_bytes,
    )


class TestIsolationAndHygiene(unittest.TestCase):
    """Verify pure-stdlib isolation, ABI layout, and zero hardcoded absolute paths."""

    def test_ast_pure_stdlib_imports_only(self) -> None:
        forbidden_roots = {
            "numpy",
            "onnx",
            "onnxruntime",
            "fastapi",
            "uvicorn",
            "pydantic",
            "torch",
            "litenpu",
            "software.llm",
        }
        allowed_non_stdlib = {"software"}
        stdlib_names = set(sys.stdlib_module_names)

        py_files = sorted(BENCH_PKG_DIR.glob("*.py"))
        self.assertEqual([p.name for p in py_files], ["__init__.py", "bench.py", "cli.py"])

        for py_file in py_files:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".", 1)[0]
                        self.assertNotIn(root, forbidden_roots, msg=f"{py_file}: {alias.name}")
                        self.assertNotIn("software.llm", alias.name)
                        self.assertIn(
                            root,
                            stdlib_names | allowed_non_stdlib,
                            msg=f"{py_file} imports non-stdlib module {alias.name!r}",
                        )
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        continue
                    mod = node.module or ""
                    root = mod.split(".", 1)[0]
                    self.assertNotIn(root, forbidden_roots, msg=f"{py_file}: {mod}")
                    self.assertFalse(mod.startswith("software.llm"), msg=f"{py_file}: {mod}")
                    if root == "software":
                        self.assertTrue(
                            mod.startswith("software.llamacpp"),
                            msg=f"{py_file} may only import software.llamacpp, got {mod!r}",
                        )
                    self.assertIn(
                        root,
                        stdlib_names | allowed_non_stdlib,
                        msg=f"{py_file} imports non-stdlib module {mod!r}",
                    )

    def test_runtime_subprocess_imports_zero_heavy_deps(self) -> None:
        probe = (
            "import sys; "
            "sys.path.insert(0, 'bench/llamacpp_llm'); "
            "import bench, cli; "
            "bad = [m for m in ('numpy','onnx','onnxruntime','fastapi','uvicorn',"
            "'litenpu.common','software.llm') if m in sys.modules]; "
            "assert not bad, f'Forbidden modules loaded: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(REPO_ROOT),
            env=_env_without_pythonpath(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_zero_hardcoded_absolute_paths(self) -> None:
        targets = [
            *sorted(p for p in BENCH_PKG_DIR.iterdir() if p.is_file() and p.suffix in (".py", ".md")),
            REPO_ROOT / "bench" / "README.md",
            Path(__file__).resolve(),
        ]
        for path in targets:
            rel = str(path.relative_to(REPO_ROOT))
            hits = find_absolute_paths_in_text(path.read_text(encoding="utf-8"), rel)
            self.assertEqual(hits, [], msg=f"Hardcoded absolute paths in {rel}: {hits}")

    def test_litenpu_hw_info_ctypes_layout(self) -> None:
        self.assertEqual(ctypes.sizeof(llamacpp_bench.LitenpuHwInfo), 176)
        self.assertEqual(llamacpp_bench.LitenpuHwInfo.sys_clk_hz.offset, 88)
        self.assertEqual(llamacpp_bench.LitenpuHwInfo.npu_clk_hz.offset, 96)
        self.assertEqual(llamacpp_bench.LitenpuHwInfo.vram_bytes.offset, 104)
        self.assertEqual(llamacpp_bench.LitenpuHwInfo.mem_total_bytes.offset, 128)


class TestCommandBuildersAndParsers(unittest.TestCase):
    """Test Dense/MoE/ablation/multi-NPU/CPU-baseline plans and output parsers."""

    def test_dense_vs_moe_modes_and_ablation(self) -> None:
        dense = _launcher.GgufMetadata(architecture="qwen3", block_count=28, is_moe=False)
        moe = _launcher.GgufMetadata(
            architecture="qwen3moe",
            block_count=48,
            expert_count=128,
            expert_used_count=8,
            is_moe=True,
        )
        dev0 = _make_dev(0, 2048)

        # 1. Dense + auto -> single npu regime, -nkvo 1, -o json, no -ot
        cfg_auto = llamacpp_bench.BenchConfig(moe_mode="auto", threads=8)
        regimes_dense = llamacpp_bench.resolve_regimes_for_model(dense, cfg_auto)
        self.assertEqual([r["regime"] for r in regimes_dense], ["npu"])
        plan_dense = llamacpp_bench.build_llama_bench_plan(
            "dense.gguf", cfg_auto, regime_spec=regimes_dense[0], devices=[dev0], gguf=dense, base_env={}
        )
        self.assertEqual(plan_dense.argv[plan_dense.argv.index("-nkvo") + 1], "1")
        self.assertEqual(plan_dense.argv[plan_dense.argv.index("-o") + 1], "json")
        self.assertEqual(plan_dense.argv[plan_dense.argv.index("-t") + 1], "8")
        self.assertEqual(plan_dense.argv[plan_dense.argv.index("-ngl") + 1], "99")
        self.assertNotIn("-ot", plan_dense.argv)
        self.assertNotIn("-ncmoe", plan_dense.argv)

        # 2. MoE + auto -> cache mode with -ot exps=LiteNPU0_MoE and LITENPU_MOE_STATS=1
        regimes_moe_auto = llamacpp_bench.resolve_regimes_for_model(moe, cfg_auto)
        self.assertEqual([r["regime"] for r in regimes_moe_auto], ["moe_cache"])
        plan_moe_auto = llamacpp_bench.build_llama_bench_plan(
            "moe.gguf", cfg_auto, regime_spec=regimes_moe_auto[0], devices=[dev0], gguf=moe, base_env={}
        )
        self.assertEqual(plan_moe_auto.argv[plan_moe_auto.argv.index("-ot") + 1], "exps=LiteNPU0_MoE")
        self.assertEqual(plan_moe_auto.env_overrides["LITENPU_MOE_STATS"], "1")
        self.assertEqual(plan_moe_auto.env_overrides["LITENPU_MOE_SCHED_MODE"], "auto")

        # 3. MoE + cpu-moe -> -ncmoe 48
        cfg_cmoe = llamacpp_bench.BenchConfig(moe_mode="cpu-moe")
        reg_cmoe = llamacpp_bench.resolve_regimes_for_model(moe, cfg_cmoe)
        plan_cmoe = llamacpp_bench.build_llama_bench_plan(
            "moe.gguf", cfg_cmoe, regime_spec=reg_cmoe[0], devices=[dev0], gguf=moe, base_env={}
        )
        self.assertEqual(plan_cmoe.argv[plan_cmoe.argv.index("-ncmoe") + 1], "48")
        self.assertNotIn("-ot", plan_cmoe.argv)

        # 4. MoE + ablation + include_cpu_baseline -> cpu_baseline, cpu_moe, cache_additive, cache_npu_first
        cfg_ablation = llamacpp_bench.BenchConfig(
            moe_mode="ablation",
            include_cpu_baseline=True,
            fit_target=128,
        )
        regs_ab = llamacpp_bench.resolve_regimes_for_model(moe, cfg_ablation)
        self.assertEqual(
            [r["regime"] for r in regs_ab],
            ["cpu_baseline", "cpu_moe", "cache_additive", "cache_npu_first"],
        )
        plans_ab = [
            llamacpp_bench.build_llama_bench_plan(
                "moe.gguf", cfg_ablation, regime_spec=r, devices=[dev0], gguf=moe, base_env={}
            )
            for r in regs_ab
        ]
        # cpu_baseline uses -ngl 0 and omits -fitt / -ot / -ncmoe
        self.assertEqual(plans_ab[0].argv[plans_ab[0].argv.index("-ngl") + 1], "0")
        self.assertNotIn("-fitt", plans_ab[0].argv)
        self.assertNotIn("-ot", plans_ab[0].argv)
        self.assertNotIn("-ncmoe", plans_ab[0].argv)
        # cpu_moe uses -ncmoe 48 and -fitt 128
        self.assertEqual(plans_ab[1].argv[plans_ab[1].argv.index("-ncmoe") + 1], "48")
        self.assertEqual(plans_ab[1].argv[plans_ab[1].argv.index("-fitt") + 1], "128")
        # cache_additive & cache_npu_first set LITENPU_MOE_SCHED_MODE + LITENPU_MOE_STATS=1
        self.assertEqual(plans_ab[2].env_overrides["LITENPU_MOE_SCHED_MODE"], "additive")
        self.assertEqual(plans_ab[2].env_overrides["LITENPU_MOE_STATS"], "1")
        self.assertEqual(plans_ab[3].env_overrides["LITENPU_MOE_SCHED_MODE"], "npu_first")
        self.assertEqual(plans_ab[3].env_overrides["LITENPU_MOE_STATS"], "1")

        # 5. Dense + ablation -> skips MoE ablation cleanly (only cpu_baseline + npu)
        regs_dense_ab = llamacpp_bench.resolve_regimes_for_model(dense, cfg_ablation)
        self.assertEqual([r["regime"] for r in regs_dense_ab], ["cpu_baseline", "npu"])

    def test_multi_npu_layer_split_for_llama_bench_and_serve(self) -> None:
        moe = _launcher.GgufMetadata(
            architecture="qwen3moe",
            block_count=30,
            expert_count=64,
            expert_used_count=6,
            is_moe=True,
        )
        devs = [_make_dev(0, 2048), _make_dev(1, 8192)]
        cfg = llamacpp_bench.BenchConfig(moe_mode="cache", fit_target=64)

        plan = llamacpp_bench.build_llama_bench_plan(
            "moe.gguf", cfg, devices=devs, gguf=moe, base_env={}
        )
        self.assertEqual(plan.effective_multi_npu, "layer")
        # llama-bench uses '/' in -ts and ';' inside a single -ot arg
        self.assertEqual(plan.tensor_split, "1/4")
        self.assertEqual(plan.argv[plan.argv.index("-sm") + 1], "layer")
        self.assertEqual(plan.argv[plan.argv.index("-ts") + 1], "1/4")
        self.assertEqual(plan.argv.count("-ot"), 1)
        ot_val = plan.argv[plan.argv.index("-ot") + 1]
        rules = ot_val.split(";")
        self.assertEqual(len(rules), 2)

        # Verify every layer 0..29 matches exactly one card's regex
        compiled = [
            (re.compile(rf"^{r.split('=', 1)[0]}$"), r.split("=", 1)[1]) for r in rules
        ]
        per_buft: dict[str, list[int]] = {}
        for layer in range(30):
            hits = [b for pat, b in compiled if pat.match(f"blk.{layer}.ffn_gate_exps")]
            self.assertEqual(len(hits), 1, msg=f"Layer {layer} matched {hits}")
            per_buft.setdefault(hits[0], []).append(layer)
        self.assertEqual(per_buft["LiteNPU0_MoE"], list(range(0, 7)))
        self.assertEqual(per_buft["LiteNPU1_MoE"], list(range(7, 30)))

        # Managed serve.py command passes -np, --fit on, -- --no-cache-prompt --fit-target 64
        serve_cmd, serve_plan = llamacpp_bench.build_serve_command(
            "moe.gguf", cfg, port=8123, parallel=8, devices=devs, gguf=moe, base_env={}
        )
        self.assertIn("serve.py", serve_cmd[1])
        self.assertEqual(serve_cmd[serve_cmd.index("-np") + 1], "8")
        self.assertEqual(serve_cmd[serve_cmd.index("--fit") + 1], "on")
        self.assertIn("--no-cache-prompt", serve_cmd)
        self.assertEqual(serve_cmd[serve_cmd.index("--fit-target") + 1], "64")
        self.assertEqual(serve_plan.tensor_split, "1,4")

    def test_parsers_and_telemetry_delta(self) -> None:
        raw_stdout = (
            "some warning line\n"
            + json.dumps(
                [
                    {
                        "n_prompt": 512,
                        "n_gen": 0,
                        "avg_ts": 145.25,
                        "stddev_ts": 1.1,
                        "avg_ns": 3524956970,
                        "stddev_ns": 120000,
                        "n_gpu_layers": 99,
                        "n_threads": 8,
                        "model_type": "qwen3moe 30B.A3B Q4_K - Medium",
                        "model_size": 17000000000,
                        "model_n_params": 30000000000,
                    },
                    {
                        "n_prompt": 0,
                        "n_gen": 64,
                        "avg_ts": 18.75,
                        "stddev_ts": 0.25,
                        "avg_ns": 3413333333,
                        "stddev_ns": 45000,
                        "n_gpu_layers": 99,
                        "n_threads": 8,
                        "model_type": "qwen3moe 30B.A3B Q4_K - Medium",
                        "model_size": 17000000000,
                        "model_n_params": 30000000000,
                    },
                ]
            )
        )
        rows = llamacpp_bench.parse_llama_bench_json(raw_stdout)
        self.assertEqual(len(rows), 2)
        summary = llamacpp_bench.summarize_llama_bench_rows(rows)
        self.assertAlmostEqual(summary["pp_tok_s"], 145.25)
        self.assertAlmostEqual(summary["tg_tok_s"], 18.75)
        self.assertEqual(summary["pp_n_prompt"], 512)
        self.assertEqual(summary["tg_n_gen"], 64)

        stderr = (
            "[ggml-litenpu] LiteNPU0_MoE MoE stats: slots=240 (per_layer=5, pp=4) "
            "decode_hits=180/200 (90.0%) npu_exp=160 cpu_exp=40 decode_pcie_bytes=0 "
            "prefill_hits=50/100 pp_loads=50 vram_peak=1820.50/2048.00 MiB failed_jobs=0\n"
        )
        mstats = llamacpp_bench.parse_moe_stats_stderr(stderr)
        self.assertEqual(len(mstats), 1)
        self.assertEqual(mstats[0]["device"], "LiteNPU0_MoE")
        self.assertEqual(mstats[0]["decode_hits"], 180)
        self.assertEqual(mstats[0]["decode_lookups"], 200)
        self.assertAlmostEqual(mstats[0]["decode_hit_pct"], 90.0)
        self.assertEqual(mstats[0]["decode_pcie_weight_bytes"], 0)
        self.assertEqual(mstats[0]["failed_jobs"], 0)

        mib = 1024 * 1024
        s0 = {
            "npu://0": {
                "timestamp_ns": 1_000_000_000,
                "num_cores": 2,
                "mem_total_bytes": 2048 * mib,
                "mem_used_bytes": 100 * mib,
                "h2c_bytes": 10 * mib,
                "c2h_bytes": 5 * mib,
                "completed_jobs": 100,
                "failed_jobs": 0,
                "cores": [
                    {"core_id": 0, "busy_cycles": 1000, "stall_cycles": 100, "completed_jobs": 50},
                    {"core_id": 1, "busy_cycles": 2000, "stall_cycles": 200, "completed_jobs": 50},
                ],
            }
        }
        s1 = {
            "npu://0": {
                "timestamp_ns": 2_000_000_000,
                "num_cores": 2,
                "mem_total_bytes": 2048 * mib,
                "mem_used_bytes": 120 * mib,
                "h2c_bytes": 110 * mib,
                "c2h_bytes": 25 * mib,
                "completed_jobs": 600,
                "failed_jobs": 0,
                "cores": [
                    {"core_id": 0, "busy_cycles": 100_001_000, "stall_cycles": 10_000_100, "completed_jobs": 300},
                    {"core_id": 1, "busy_cycles": 50_002_000, "stall_cycles": 5_000_200, "completed_jobs": 300},
                ],
            }
        }
        delta = llamacpp_bench.compute_telemetry_delta(
            s0,
            s1,
            {"npu://0": 1536 * mib},
            elapsed_s=1.0,
            npu_hz_by_uri={"npu://0": 200_000_000.0},
        )
        self.assertTrue(delta["available"])
        self.assertAlmostEqual(delta["peak_vram_mib"], 1536.0)
        self.assertAlmostEqual(delta["mem_after_mib"], 120.0)
        self.assertAlmostEqual(delta["h2c_mb"], 100.0)
        self.assertAlmostEqual(delta["c2h_mb"], 20.0)
        self.assertEqual(delta["completed_jobs"], 500)
        self.assertEqual(delta["failed_jobs"], 0)
        self.assertAlmostEqual(delta["stall_ratio_pct"], 10.0)
        # core0=50%, core1=25% -> mean duty cycle = 37.5%
        self.assertAlmostEqual(delta["npu_duty_cycle_pct"], 37.5)
        self.assertEqual(delta["cores"]["core0"]["busy_cycles"], 100_000_000)
        self.assertEqual(delta["cores"]["core1"]["stall_cycles"], 5_000_000)


class TestDryRunCli(unittest.TestCase):
    """Test ``--dry-run`` via direct script and module execution without ``PYTHONPATH``."""

    def test_script_and_module_dry_run_dense_and_moe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            _write_synthetic_gguf(
                mdir / "a_dense.gguf",
                [
                    ("general.architecture", _GGUF_STRING, "qwen3"),
                    ("qwen3.block_count", _GGUF_UINT32, 28),
                    ("qwen3.context_length", _GGUF_UINT32, 8192),
                ],
            )
            _write_synthetic_gguf(
                mdir / "b_moe.gguf",
                [
                    ("general.architecture", _GGUF_STRING, "qwen3moe"),
                    ("qwen3moe.block_count", _GGUF_UINT32, 48),
                    ("qwen3moe.expert_count", _GGUF_UINT32, 128),
                    ("qwen3moe.expert_used_count", _GGUF_UINT32, 8),
                    ("qwen3moe.context_length", _GGUF_UINT32, 32768),
                ],
            )

            env = _env_without_pythonpath()
            commands = [
                [
                    sys.executable,
                    "bench/llamacpp_llm/cli.py",
                    "--models-dir", str(mdir),
                    "--uri", "mock://2",
                    "--suites", "all",
                    "--moe-mode", "ablation",
                    "--include-cpu-baseline",
                    "--concurrency", "1,2,4",
                    "--dry-run",
                ],
                [
                    sys.executable,
                    "-m", "litenpu.bench.llamacpp_llm.cli",
                    "--models-dir", str(mdir),
                    "--uri", "mock://2",
                    "--suites", "all",
                    "--moe-mode", "ablation",
                    "--include-cpu-baseline",
                    "--concurrency", "1,2,4",
                    "--dry-run",
                ],
            ]
            for cmd in commands:
                proc = subprocess.run(
                    cmd,
                    cwd=str(REPO_ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    msg=f"Command failed: {cmd}\nstdout={proc.stdout}\nstderr={proc.stderr}",
                )
                self.assertIn("[LiteNPU llama.cpp Benchmark Dry-Run Plan]", proc.stdout)
                self.assertIn("a_dense.gguf", proc.stdout)
                self.assertIn("type=Dense", proc.stdout)
                self.assertIn("b_moe.gguf", proc.stdout)
                self.assertIn("type=MoE (128 experts, top-8)", proc.stdout)
                self.assertIn("regime=cpu_baseline", proc.stdout)
                self.assertIn("regime=cpu_moe", proc.stdout)
                self.assertIn("regime=cache_additive", proc.stdout)
                self.assertIn("regime=cache_npu_first", proc.stdout)
                self.assertIn("LITENPU_MOE_STATS=1", proc.stdout)
                self.assertIn("-nkvo 1", proc.stdout)
                self.assertIn("--no-cache-prompt", proc.stdout)
                self.assertIn("-np 4", proc.stdout)


class _MockOpenAIState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []


def _make_mock_handler(state: _MockOpenAIState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
            elif self.path == "/v1/models":
                self._send_json(200, {"data": [{"id": "mock-qwen3-q4"}]})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with state.lock:
                state.requests.append(body)

            max_tokens = int(body.get("max_tokens", 16))
            is_stream = bool(body.get("stream", False))
            prompt_text = str(((body.get("messages") or [{}])[0]).get("content") or "")
            prompt_tokens = max(1, len(prompt_text) // 4)

            if not is_stream:
                time.sleep(0.02)
                self._send_json(
                    200,
                    {
                        "id": "cmpl-mock",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "ok " * max_tokens},
                                "finish_reason": "length",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": max_tokens,
                        },
                    },
                )
                return

            # Deterministic SSE streaming: initial TTFT delay + steady per-token spacing
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            n_chunks = min(max_tokens, 8)
            time.sleep(0.03)
            for idx in range(n_chunks):
                if idx > 0:
                    time.sleep(0.01)
                chunk = {
                    "id": "cmpl-stream",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": f"tok{idx} "},
                            "finish_reason": "length" if idx == n_chunks - 1 else None,
                        }
                    ],
                }
                if idx == n_chunks - 1:
                    chunk["usage"] = {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": max_tokens,
                    }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


class TestMockedHttpReferenceAndConcurrency(unittest.TestCase):
    """End-to-end test of HTTP/SSE reference, concurrency, and Markdown formatting."""

    def setUp(self) -> None:
        self.state = _MockOpenAIState()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_handler(self.state))
        self.port = int(self.server.server_address[1])
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.endpoint = f"http://127.0.0.1:{self.port}/v1"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)

    def test_reference_concurrency_and_markdown_end_to_end(self) -> None:
        client = llamacpp_bench.LlamaServerClient(self.endpoint, timeout=15.0)
        health = client.wait_ready(timeout=5.0)
        self.assertEqual(health.get("status"), "ok")
        self.assertEqual(client.model_id, "mock-qwen3-q4")

        # 1. Reference suite (512p+64)
        ref = llamacpp_bench.run_reference_suite(
            client, prompt_tokens=512, max_tokens=64, nonce_prefix="unit-ref"
        )
        self.assertEqual(ref["completion_tokens"], 64)
        self.assertGreater(ref["prompt_tokens"], 400)
        self.assertGreater(ref["ttft_s"], 0.01)
        self.assertGreater(ref["total_s"], ref["ttft_s"])
        # Verify exact metric formulas (allowing tiny rounding delta from 6-dp seconds)
        self.assertAlmostEqual(
            ref["prefill_tok_s"],
            ref["prompt_tokens"] / ref["prefill_s"],
            delta=max(0.5, ref["prefill_tok_s"] * 1e-3),
        )
        self.assertAlmostEqual(
            ref["stream_decode_tok_s"],
            63.0 / ref["decode_window_s"],
            delta=max(0.5, ref["stream_decode_tok_s"] * 1e-3),
        )
        self.assertAlmostEqual(
            ref["e2e_tok_s"],
            64.0 / ref["total_s"],
            delta=max(0.5, ref["e2e_tok_s"] * 1e-3),
        )

        # 2. Concurrency suite (C = 1, 2, 4)
        conc_rows = llamacpp_bench.run_concurrency_suite(
            client, levels=(1, 2, 4), max_tokens=32, nonce_prefix="unit-conc"
        )
        self.assertEqual([r["concurrency"] for r in conc_rows], [1, 2, 4])
        for row in conc_rows:
            c = row["concurrency"]
            self.assertEqual(row["requests_ok"], c)
            self.assertEqual(row["requests_failed"], 0)
            self.assertEqual(row["total_completion_tokens"], c * 32)
            self.assertAlmostEqual(
                row["aggregate_tok_s"],
                row["total_completion_tokens"] / row["wall_s"],
                delta=max(0.5, row["aggregate_tok_s"] * 1e-3),
            )
            self.assertLessEqual(row["latency_min_s"], row["latency_mean_s"] + 1e-6)
            self.assertLessEqual(row["latency_mean_s"], row["latency_max_s"] + 1e-6)
            self.assertGreater(row["per_request_tok_s_mean"], 0.0)

        # Verify cache_prompt=False and unique prompts across all concurrency requests
        conc_reqs = self.state.requests[2:]
        self.assertEqual(len(conc_reqs), 1 + 2 + 4)
        self.assertTrue(all(r.get("cache_prompt") is False for r in conc_reqs))
        self.assertTrue(all(r.get("temperature") == 0.0 for r in conc_reqs))
        prompt_texts = [r["messages"][0]["content"] for r in conc_reqs]
        self.assertEqual(len(set(prompt_texts)), len(prompt_texts))

        # 3. Full run_benchmarks(endpoint=...) with mock:// URI (never touches live NPU)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "bench_out"
            cfg = llamacpp_bench.BenchConfig(
                uri="mock://2",
                concurrency_levels=(1, 2),
                concurrency_max_tokens=16,
                reference_prompt_tokens=128,
                reference_max_tokens=16,
            )
            summary, errors = llamacpp_bench.run_benchmarks(
                endpoint=self.endpoint,
                suites="reference,concurrency",
                cfg=cfg,
                out_dir=out_dir,
            )
            self.assertEqual(errors, [])
            self.assertEqual(len(summary["results"]), 1)
            self.assertTrue((out_dir / "llamacpp_bench_summary.json").is_file())
            self.assertTrue((out_dir / "llamacpp_bench_summary.md").is_file())

            # 4. Verify Markdown formatter with full synthetic summary (including llama_bench + telemetry)
            md_payload = {
                "generated": "2027-01-01T00:00:00Z",
                "suites": ["llama_bench", "reference", "concurrency"],
                "devices": [
                    {
                        "uri": "npu://0",
                        "ggml_device_name": "LiteNPU0",
                        "mem_total_bytes": 2048 * 1024 * 1024,
                    }
                ],
                "results": [
                    {
                        "label": "qwen3_moe",
                        "model": {"name": "qwen3_moe.gguf", "model_kind": "MoE"},
                        "llama_bench": [
                            {
                                "regime": "cache_additive",
                                "summary": {"pp_tok_s": 145.25, "tg_tok_s": 18.75},
                                "moe_stats": [
                                    {
                                        "decode_hit_pct": 90.0,
                                        "raw_line": "[ggml-litenpu] LiteNPU0_MoE MoE stats: decode_hits=180/200 (90.0%)",
                                    }
                                ],
                                "telemetry": {
                                    "available": True,
                                    "peak_vram_mib": 1536.0,
                                    "mem_after_mib": 120.0,
                                    "h2c_mb": 100.0,
                                    "c2h_mb": 20.0,
                                    "completed_jobs": 500,
                                    "failed_jobs": 0,
                                    "devices": {
                                        "npu://0": {
                                            "cores": [
                                                {"core_id": 0, "busy_cycles": 100000, "stall_cycles": 10000},
                                                {"core_id": 1, "busy_cycles": 50000, "stall_cycles": 5000},
                                            ]
                                        }
                                    },
                                },
                            }
                        ],
                        "reference": ref,
                        "concurrency": conc_rows,
                    }
                ],
                "errors": [],
            }
            md = llamacpp_bench.format_benchmark_markdown(md_payload)
            self.assertIn("## Native `llama-bench` Throughput", md)
            self.assertIn("## HTTP/SSE Reference (`512p+64`)", md)
            self.assertIn("## Concurrency (`M > 1`): `qwen3_moe.gguf`", md)
            self.assertIn("145.25", md)
            self.assertIn("18.75", md)
            self.assertIn("90.0%", md)
            self.assertIn("npu://0:core0(busy=100000,stall=10000)", md)
            self.assertEqual(find_absolute_paths_in_text(md, "llamacpp_bench_summary.md"), [])

    def test_managed_server_process_group_cleanup_no_orphan_and_edge_metrics(self) -> None:
        # 1. Degenerate single-token / zero-chunk stream never reports ~1e9 tok/s
        class _DegenerateClient:
            def chat_sync(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
                return {"prompt_tokens": 16, "completion_tokens": 1, "total_s": 0.05}

            def chat_stream(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
                return {
                    "prompt_tokens": 16,
                    "completion_tokens": 1,
                    "chunks": 0,
                    "ttft_s": 0.05,
                    "total_s": 0.05,
                    "finish_reason": "stop",
                }

        deg = llamacpp_bench.run_reference_suite(
            _DegenerateClient(),  # type: ignore[arg-type]
            prompt_tokens=16,
            max_tokens=1,
            nonce_prefix="deg",
        )
        self.assertEqual(deg["stream_decode_tok_s"], 0.0)
        self.assertEqual(deg["decode_window_s"], 0.0)

        # 2. build_serve_command sizes ctx for concurrency prompt+max tokens too
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "dense.gguf"
            model_path.write_bytes(b"GGUF")
            cfg = llamacpp_bench.BenchConfig(
                uri="mock://1",
                ctx_size=1024,
                reference_prompt_tokens=64,
                reference_max_tokens=32,
                concurrency_prompt_tokens=512,
                concurrency_max_tokens=256,
            )
            cmd, _ = llamacpp_bench.build_serve_command(
                model_path,
                cfg,
                port=18089,
                parallel=4,
                devices=[_make_dev(0, 2048)],
                gguf=_launcher.GgufMetadata(
                    architecture="qwen3",
                    block_count=24,
                    expert_count=0,
                    expert_used_count=0,
                ),
                inspect_gguf=False,
                probe_hw=False,
            )
            ctx_val = int(cmd[cmd.index("-c") + 1])
            self.assertGreaterEqual(ctx_val, 4 * (512 + 256 + 128))

            # 3. _terminate_process_group kills wrapper AND grandchild (no orphan leak)
            if os.name == "posix":
                pid_file = Path(td) / "grandchild.pid"
                child_script = (
                    "import os, subprocess, sys, time\n"
                    "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                    f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
                    "time.sleep(60)\n"
                )
                proc = subprocess.Popen(
                    [sys.executable, "-c", child_script],
                    start_new_session=True,
                )
                deadline = time.monotonic() + 5.0
                while not pid_file.is_file() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(pid_file.is_file(), "grandchild pid file was not created")
                gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
                llamacpp_bench._terminate_process_group(proc, timeout_s=5.0)
                with self.assertRaises(ProcessLookupError):
                    os.kill(gc_pid, 0)


if __name__ == "__main__":
    unittest.main()
