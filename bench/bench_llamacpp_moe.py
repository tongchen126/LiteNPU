#!/usr/bin/env python3
"""Stage 6 WP6C: Reproducible LiteNPU ``llama.cpp`` MoE Benchmark & Ablation Driver.

Zero hardcoded absolute paths and zero hardcoded VRAM capacities: driven strictly
via environment variables (``LLAMA_CPP_DIR``, ``LITENPU_HW_URI``,
``LITENPU_BUILD_DIR``) and CLI flags, logging structured JSON to
``${LITENPU_BUILD_DIR}/bench_llamacpp_moe_results.json``.

Modes:
  - ``--mode synthetic`` (default when ``--model`` is omitted):
      Compiles and runs a self-contained C++ ggml ``GGML_OP_MUL_MAT_ID`` MoE
      benchmark comparing four regimes:
        1. ``ggml_cpu``         — pure ``ggml-cpu`` baseline
        2. ``stage4_cpu_moe``   — Stage 4 ``--cpu-moe`` (experts on CPU buft)
        3. ``stage6_additive``  — Stage 6 ``LiteNPU<i>_MoE`` (``additive`` NPU||CPU overlap)
        4. ``stage6_npu_first`` — Stage 6 ``LiteNPU<i>_MoE`` (``npu_first`` full NPU cache)
      across Decode (``M=1``) and Prefill (``M=16`` / ``M=32``), recording latency,
      effective ``tok/s``, cosine similarity vs ``ggml-cpu``, hit rates, dynamic
      VRAM peak (``< 92%`` queried ``vram_bytes``), ``decode_pcie_weight_bytes == 0``,
      and ``failed_jobs == 0``.

  - ``--mode gguf --model <path.gguf>``:
      Wraps external ``llama-bench`` / ``llama-completion`` with single-card
      ``-ot "exps=LiteNPU0_MoE"`` or multi-card Layer-Split (``-sm layer -ts ...``
      + per-layer ``-ot`` overrides) across the same four regimes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_build_dir() -> Path:
    raw = os.environ.get("LITENPU_BUILD_DIR", "build").strip() or "build"
    p = Path(raw)
    return p if p.is_absolute() else (REPO_ROOT / p)


def _resolve_llama_dir(build_dir: Path, cli_dir: str | None) -> Path:
    raw = (cli_dir or os.environ.get("LLAMA_CPP_DIR") or "").strip()
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else (REPO_ROOT / p)
    return build_dir / "llama.cpp"


SYNTHETIC_BENCH_CPP = r'''
#include "ggml.h"
#include "ggml-backend.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct moe_telemetry_t {
    uint32_t struct_size;
    uint32_t sched_mode;
    uint32_t last_k_npu_cap;
    uint32_t total_slots;
    uint32_t decode_slots_per_layer;
    uint32_t ping_pong_slots;
    uint64_t vram_total_bytes;
    uint64_t vram_peak_bytes;
    uint64_t allocated_slab_bytes;
    uint64_t ping_pong_bytes;
    uint64_t decode_lookups;
    uint64_t decode_hits;
    uint64_t decode_misses;
    uint64_t decode_npu_experts;
    uint64_t decode_cpu_experts;
    uint64_t decode_pcie_weight_bytes;
    uint64_t prefill_lookups;
    uint64_t prefill_hits;
    uint64_t prefill_loads;
    uint64_t ping_pong_loads;
    uint64_t bg_promotions_enqueued;
    uint64_t bg_promotions_completed;
    uint64_t evictions;
    uint64_t failed_jobs;
};

using get_moe_tel_fn_t = bool (*)(ggml_backend_dev_t, void *, size_t);
using moe_flush_bg_fn_t = bool (*)(ggml_backend_dev_t);

static void die(const std::string & msg) {
    std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
    std::exit(1);
}

static enum ggml_type parse_qtype(const std::string & s) {
    if (s == "q4_0" || s == "Q4_0") return GGML_TYPE_Q4_0;
    if (s == "q4_1" || s == "Q4_1") return GGML_TYPE_Q4_1;
    if (s == "q4_K" || s == "Q4_K" || s == "q4_k") return GGML_TYPE_Q4_K;
    if (s == "q6_K" || s == "Q6_K" || s == "q6_k") return GGML_TYPE_Q6_K;
    if (s == "q8_0" || s == "Q8_0") return GGML_TYPE_Q8_0;
    die("unsupported qtype: " + s);
    return GGML_TYPE_Q4_K;
}

static std::vector<float> make_f32(size_t n, uint32_t seed, float scale) {
    std::vector<float> out(n);
    uint64_t s = static_cast<uint64_t>(seed) * 6364136223846793005ULL + 1442695040888963407ULL;
    for (size_t i = 0; i < n; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        const int32_t v = static_cast<int32_t>((s >> 33) & 0x7fffffffU);
        const float u = (static_cast<float>(v) / 1073741824.0f) - 1.0f;
        out[i] = u * scale;
    }
    return out;
}

static double cosine_f32(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    const double d = std::sqrt(na) * std::sqrt(nb);
    return (d > 1e-12) ? (dot / d) : 1.0;
}

static ggml_backend_buffer_type_t find_buft(const std::string & name) {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        auto * buft = ggml_backend_dev_buffer_type(dev);
        if (buft && name == ggml_backend_buft_name(buft)) {
            return buft;
        }
    }
    return nullptr;
}

static std::vector<float> run_once(
        ggml_backend_t backend,
        ggml_backend_t cpu_backend,
        struct ggml_tensor * as,
        int64_t top_k,
        int64_t n_tok,
        const std::vector<float> & x_f32,
        const std::vector<int32_t> & ids_i32,
        double * elapsed_ms_out) {
    const int64_t K = as->ne[0];
    const int64_t N = as->ne[1];
    struct ggml_init_params p = {
        ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096, nullptr, true
    };
    struct ggml_context * ctx = ggml_init(p);
    struct ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tok);
    struct ggml_tensor * dst = ggml_mul_mat_id(ctx, as, b, ids);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu_backend);
    ggml_backend_tensor_set(b, x_f32.data(), 0, x_f32.size() * sizeof(float));
    ggml_backend_tensor_set(ids, ids_i32.data(), 0, ids_i32.size() * sizeof(int32_t));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    const auto t0 = std::chrono::steady_clock::now();
    const enum ggml_status st = ggml_backend_graph_compute(backend, gf);
    const auto t1 = std::chrono::steady_clock::now();
    if (st != GGML_STATUS_SUCCESS) {
        die("ggml_backend_graph_compute failed");
    }
    if (elapsed_ms_out != nullptr) {
        *elapsed_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    std::vector<float> out(static_cast<size_t>(N * top_k * n_tok), 0.0f);
    ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 12) {
        std::fprintf(stderr,
            "Usage: %s <regime> <cpu_so> <npu_so> <qtype> <K> <N> <E> <top_k> <prefill_m> <dec_iters> <pf_iters>\n",
            argv[0]);
        return 2;
    }
    const std::string regime = argv[1];
    const char * cpu_so = argv[2];
    const char * npu_so = argv[3];
    const enum ggml_type qtype = parse_qtype(argv[4]);
    const int64_t K         = std::stoll(argv[5]);
    const int64_t N         = std::stoll(argv[6]);
    const int64_t E         = std::stoll(argv[7]);
    const int64_t top_k     = std::stoll(argv[8]);
    const int64_t prefill_m = std::stoll(argv[9]);
    const int     dec_iters = std::stoi(argv[10]);
    const int     pf_iters  = std::stoi(argv[11]);

    ggml_backend_reg_t cpu_reg = ggml_backend_load(cpu_so);
    if (!cpu_reg) die("failed to load cpu_so");
    ggml_backend_t cpu_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu_backend) die("failed to init CPU backend");

    const bool use_npu = (regime == "stage6_additive" || regime == "stage6_npu_first");
    ggml_backend_reg_t npu_reg = nullptr;
    ggml_backend_dev_t npu_dev = nullptr;
    ggml_backend_t     npu_backend = nullptr;
    ggml_backend_buffer_type_t target_buft = ggml_backend_cpu_buffer_type();
    get_moe_tel_fn_t get_tel = nullptr;

    if (use_npu) {
        npu_reg = ggml_backend_load(npu_so);
        if (!npu_reg || ggml_backend_reg_dev_count(npu_reg) < 1u) {
            die("failed to load LiteNPU plugin or 0 devices discovered");
        }
        npu_dev = ggml_backend_reg_dev_get(npu_reg, 0);
        npu_backend = ggml_backend_dev_init(npu_dev, nullptr);
        target_buft = find_buft("LiteNPU0_MoE");
        get_tel = reinterpret_cast<get_moe_tel_fn_t>(
            ggml_backend_reg_get_proc_address(npu_reg, "ggml_litenpu_get_moe_telemetry"));
        if (!npu_backend || !target_buft) {
            die("failed to initialize LiteNPU0 / LiteNPU0_MoE");
        }
    }

    const auto w_f32 = make_f32(static_cast<size_t>(K * N * E), 2027u, 0.30f);
    const size_t row_bytes = ggml_row_size(qtype, K);
    std::vector<uint8_t> w_q(row_bytes * static_cast<size_t>(N * E), 0u);
    ggml_quantize_chunk(qtype, w_f32.data(), w_q.data(), 0, N * E, K, nullptr);

    /* Allocate CPU reference weight + target weight. */
    struct ggml_init_params wp = { ggml_tensor_overhead() * 8 + 1024, nullptr, true };
    struct ggml_context * wc_ref = ggml_init(wp);
    struct ggml_tensor  * as_ref = ggml_new_tensor_3d(wc_ref, qtype, K, N, E);
    ggml_backend_buffer_t wb_ref = ggml_backend_alloc_ctx_tensors(wc_ref, cpu_backend);
    ggml_backend_tensor_set(as_ref, w_q.data(), 0, w_q.size());

    struct ggml_context * wc_tgt = ggml_init(wp);
    struct ggml_tensor  * as_tgt = ggml_new_tensor_3d(wc_tgt, qtype, K, N, E);
    ggml_set_name(as_tgt, "blk.0.ffn_gate_exps.weight");
    ggml_backend_buffer_t wb_tgt = ggml_backend_alloc_ctx_tensors_from_buft(wc_tgt, target_buft);
    ggml_backend_buffer_set_usage(wb_tgt, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(as_tgt, w_q.data(), 0, w_q.size());

    const auto x_pf = make_f32(static_cast<size_t>(K * prefill_m), 5001u, 1.0f);
    std::vector<int32_t> ids_pf(static_cast<size_t>(top_k * prefill_m));
    for (int64_t t = 0; t < prefill_m; ++t) {
        for (int64_t ki = 0; ki < top_k; ++ki) {
            ids_pf[t * top_k + ki] = static_cast<int32_t>((t + ki * 4) % E);
        }
    }

    const auto x_dec = make_f32(static_cast<size_t>(K), 6001u, 1.0f);
    std::vector<int32_t> ids_dec(static_cast<size_t>(top_k));
    for (int64_t ki = 0; ki < top_k; ++ki) {
        ids_dec[ki] = static_cast<int32_t>((ki * 3 + 1) % E);
    }

    const auto ref_pf  = run_once(cpu_backend, cpu_backend, as_ref, top_k, prefill_m, x_pf, ids_pf, nullptr);
    const auto ref_dec = run_once(cpu_backend, cpu_backend, as_ref, top_k, 1, x_dec, ids_dec, nullptr);

    ggml_backend_t exec_backend = use_npu ? npu_backend : cpu_backend;

    /* Warmup Prefill (also warms LFU slab slots for Decode steady-state measurement). */
    std::vector<float> got_pf = run_once(exec_backend, cpu_backend, as_tgt, top_k, prefill_m, x_pf, ids_pf, nullptr);
    const double cos_pf = cosine_f32(got_pf, ref_pf);

    double pf_total_ms = 0.0;
    for (int it = 0; it < pf_iters; ++it) {
        double ms = 0.0;
        got_pf = run_once(exec_backend, cpu_backend, as_tgt, top_k, prefill_m, x_pf, ids_pf, &ms);
        pf_total_ms += ms;
    }
    const double pf_avg_ms = pf_total_ms / std::max(1, pf_iters);
    const double pf_tok_s  = (pf_avg_ms > 0.0) ? (static_cast<double>(prefill_m) * 1000.0 / pf_avg_ms) : 0.0;

    /* Warmup + timed Decode (M=1). */
    std::vector<float> got_dec = run_once(exec_backend, cpu_backend, as_tgt, top_k, 1, x_dec, ids_dec, nullptr);
    const double cos_dec = cosine_f32(got_dec, ref_dec);

    double dec_total_ms = 0.0;
    for (int it = 0; it < dec_iters; ++it) {
        double ms = 0.0;
        got_dec = run_once(exec_backend, cpu_backend, as_tgt, top_k, 1, x_dec, ids_dec, &ms);
        dec_total_ms += ms;
    }
    const double dec_avg_ms = dec_total_ms / std::max(1, dec_iters);
    const double dec_tok_s  = (dec_avg_ms > 0.0) ? (1000.0 / dec_avg_ms) : 0.0;

    moe_telemetry_t tel{};
    if (use_npu && get_tel != nullptr) {
        (void)get_tel(npu_dev, &tel, sizeof(tel));
    }

    const double hit_rate = (tel.decode_lookups > 0u)
        ? (static_cast<double>(tel.decode_hits) / static_cast<double>(tel.decode_lookups))
        : 0.0;
    const double vram_peak_pct = (tel.vram_total_bytes > 0u)
        ? (100.0 * static_cast<double>(tel.vram_peak_bytes) / static_cast<double>(tel.vram_total_bytes))
        : 0.0;

    std::printf(
        "{\"regime\":\"%s\",\"prefill_m\":%lld,\"prefill_ms\":%.4f,\"prefill_tok_s\":%.2f,"
        "\"prefill_cosine\":%.6f,\"decode_ms\":%.4f,\"decode_tok_s\":%.2f,\"decode_cosine\":%.6f,"
        "\"decode_lookups\":%llu,\"decode_hits\":%llu,\"decode_hit_rate\":%.4f,"
        "\"decode_npu_experts\":%llu,\"decode_cpu_experts\":%llu,"
        "\"decode_pcie_weight_bytes\":%llu,\"prefill_hits\":%llu,\"prefill_loads\":%llu,"
        "\"ping_pong_loads\":%llu,\"vram_peak_bytes\":%llu,\"vram_total_bytes\":%llu,"
        "\"vram_peak_pct\":%.2f,\"failed_jobs\":%llu}\n",
        regime.c_str(),
        static_cast<long long>(prefill_m),
        pf_avg_ms, pf_tok_s, cos_pf,
        dec_avg_ms, dec_tok_s, cos_dec,
        static_cast<unsigned long long>(tel.decode_lookups),
        static_cast<unsigned long long>(tel.decode_hits),
        hit_rate,
        static_cast<unsigned long long>(tel.decode_npu_experts),
        static_cast<unsigned long long>(tel.decode_cpu_experts),
        static_cast<unsigned long long>(tel.decode_pcie_weight_bytes),
        static_cast<unsigned long long>(tel.prefill_hits),
        static_cast<unsigned long long>(tel.prefill_loads),
        static_cast<unsigned long long>(tel.ping_pong_loads),
        static_cast<unsigned long long>(tel.vram_peak_bytes),
        static_cast<unsigned long long>(tel.vram_total_bytes),
        vram_peak_pct,
        static_cast<unsigned long long>(tel.failed_jobs));

    ggml_backend_buffer_free(wb_tgt);
    ggml_free(wc_tgt);
    ggml_backend_buffer_free(wb_ref);
    ggml_free(wc_ref);
    if (npu_backend) ggml_backend_free(npu_backend);
    if (npu_reg) ggml_backend_unload(npu_reg);
    ggml_backend_free(cpu_backend);
    ggml_backend_unload(cpu_reg);
    return 0;
}
'''


def _run_checked(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _ensure_plugin_and_driver(build_dir: Path, llama_dir: Path, uri: str) -> tuple[Path, Path]:
    is_mock = uri.startswith("mock://")
    driver_dir = build_dir / ("driver_mock" if is_mock else "driver_prod")
    plugin_dir = build_dir / ("ggml_litenpu_mock" if is_mock else "ggml_litenpu_prod")

    if not (driver_dir / "liblitenpu.so").is_file():
        make_args = ["make", "-C", str(REPO_ROOT / "driver"), f"OUT_DIR={driver_dir}"]
        if is_mock:
            make_args.append("ENABLE_MOCK_BACKEND=1")
        make_args.append("all")
        _run_checked(make_args)

    _run_checked([
        "make", "-C", str(REPO_ROOT / "adapters" / "ggml"),
        f"LLAMA_CPP_DIR={llama_dir}",
        f"DRIVER_DIR={driver_dir}",
        f"OUT_DIR={plugin_dir}",
        "all",
    ])
    return driver_dir, plugin_dir / "libggml-litenpu.so"


def _build_synthetic_bench(build_dir: Path, llama_dir: Path) -> Path:
    work_dir = build_dir / "bench_llamacpp_moe"
    work_dir.mkdir(parents=True, exist_ok=True)
    src = work_dir / "synthetic_moe_bench.cpp"
    exe = work_dir / "synthetic_moe_bench"
    if not src.is_file() or src.read_text(encoding="utf-8") != SYNTHETIC_BENCH_CPP:
        src.write_text(SYNTHETIC_BENCH_CPP, encoding="utf-8")
    llama_bin = llama_dir / "build" / "bin"
    _run_checked([
        os.environ.get("CXX", "g++"),
        "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
        f"-I{llama_dir / 'ggml' / 'include'}",
        str(src),
        f"-L{llama_bin}",
        "-lggml", "-lggml-base", "-ldl", "-pthread", "-lm",
        "-o", str(exe),
    ])
    return exe


def _run_synthetic(args: argparse.Namespace, build_dir: Path, llama_dir: Path) -> dict[str, Any]:
    uri = args.uri or os.environ.get("LITENPU_HW_URI") or os.environ.get("LITENPU_DEVICE_URI") or "npu://"
    driver_dir, plugin_so = _ensure_plugin_and_driver(build_dir, llama_dir, uri)
    bench_exe = _build_synthetic_bench(build_dir, llama_dir)
    llama_bin = llama_dir / "build" / "bin"
    cpu_so = llama_bin / "libggml-cpu.so"

    regimes = [
        ("ggml_cpu", {}),
        ("stage4_cpu_moe", {}),
        ("stage6_additive", {"LITENPU_MOE_SCHED_MODE": "additive"}),
        ("stage6_npu_first", {"LITENPU_MOE_SCHED_MODE": "npu_first"}),
    ]

    results: list[dict[str, Any]] = []
    for name, extra in regimes:
        env = os.environ.copy()
        ld = [str(llama_bin), str(driver_dir), str(plugin_so.parent)]
        if env.get("LD_LIBRARY_PATH"):
            ld.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = ":".join(ld)
        env["LITENPU_HW_URI"] = uri
        env.pop("LITENPU_DEVICE_URI", None)
        if args.vram_budget_mb is not None:
            env["LITENPU_MOE_VRAM_BUDGET_MB"] = str(args.vram_budget_mb)
        else:
            env.pop("LITENPU_MOE_VRAM_BUDGET_MB", None)
        if args.npu_cap is not None:
            env["LITENPU_MOE_NPU_CAP"] = str(args.npu_cap)
        else:
            env.pop("LITENPU_MOE_NPU_CAP", None)
        env.update(extra)

        proc = _run_checked([
            str(bench_exe),
            name,
            str(cpu_so),
            str(plugin_so),
            args.qtype,
            str(args.k),
            str(args.n),
            str(args.experts),
            str(args.top_k),
            str(args.prefill_m),
            str(args.decode_iters),
            str(args.prefill_iters),
        ], env=env)
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
        if not lines:
            raise RuntimeError(f"No JSON result produced for regime {name}:\n{proc.stdout}")
        row = json.loads(lines[-1])
        results.append(row)

    return {
        "mode": "synthetic",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "uri": uri,
        "config": {
            "qtype": args.qtype,
            "k": args.k,
            "n": args.n,
            "experts": args.experts,
            "top_k": args.top_k,
            "prefill_m": args.prefill_m,
            "decode_iters": args.decode_iters,
            "prefill_iters": args.prefill_iters,
            "vram_budget_mb": args.vram_budget_mb,
            "npu_cap": args.npu_cap,
        },
        "regimes": results,
    }


def _build_multi_card_ot_args(n_cards: int, total_layers: int) -> list[str]:
    if n_cards <= 1:
        return ["-ot", "exps=LiteNPU0_MoE"]
    args_out: list[str] = ["-sm", "layer", "-ts", ",".join(["1"] * n_cards)]
    per = max(1, (total_layers + n_cards - 1) // n_cards)
    for idx in range(n_cards):
        lo = idx * per
        hi = min(total_layers - 1, (idx + 1) * per - 1)
        if lo > hi:
            break
        layer_alt = "|".join(str(x) for x in range(lo, hi + 1))
        args_out += ["-ot", f"blk\\.({layer_alt})\\.ffn_.*_exps=LiteNPU{idx}_MoE"]
    return args_out


def _parse_moe_stats_stderr(stderr_text: str) -> list[dict[str, Any]]:
    stats: list[dict[str, Any]] = []
    pat = re.compile(
        r"\[ggml-litenpu\]\s+(\S+)\s+MoE stats:.*?"
        r"decode_hits=(\d+)/(\d+)\s+\(([\d.]+)%\).*?"
        r"decode_pcie_bytes=(\d+).*?"
        r"vram_peak=([\d.]+)/([\d.]+)\s+MiB\s+failed_jobs=(\d+)"
    )
    for m in pat.finditer(stderr_text):
        v_peak = float(m.group(6))
        v_tot = float(m.group(7))
        stats.append({
            "device": m.group(1),
            "decode_hits": int(m.group(2)),
            "decode_lookups": int(m.group(3)),
            "decode_hit_pct": float(m.group(4)),
            "decode_pcie_weight_bytes": int(m.group(5)),
            "vram_peak_mib": v_peak,
            "vram_total_mib": v_tot,
            "vram_peak_pct": round((100.0 * v_peak / v_tot) if v_tot > 0 else 0.0, 2),
            "failed_jobs": int(m.group(8)),
        })
    return stats


def _run_gguf(args: argparse.Namespace, build_dir: Path, llama_dir: Path) -> dict[str, Any]:
    if not args.model:
        raise SystemExit("--model <path.gguf> is required for --mode gguf")
    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(f"GGUF model file not found: {model_path}")

    uri = args.uri or os.environ.get("LITENPU_HW_URI") or os.environ.get("LITENPU_DEVICE_URI") or "npu://"
    driver_dir, plugin_so = _ensure_plugin_and_driver(build_dir, llama_dir, uri)
    llama_bin = llama_dir / "build" / "bin"
    llama_bench = llama_bin / "llama-bench"
    if not llama_bench.is_file():
        raise SystemExit(f"llama-bench binary not found under {llama_bin}")

    n_cards = max(1, len([u for u in uri.split(",") if u.strip()]))
    ot_args = _build_multi_card_ot_args(n_cards, args.n_layers)

    regimes = [
        ("ggml_cpu", ["-ngl", "0"], {}),
        ("stage4_cpu_moe", ["-ngl", "99", "-cmoe"], {}),
        ("stage6_additive", ["-ngl", "99", *ot_args], {"LITENPU_MOE_SCHED_MODE": "additive"}),
        ("stage6_npu_first", ["-ngl", "99", *ot_args], {"LITENPU_MOE_SCHED_MODE": "npu_first"}),
    ]

    results: list[dict[str, Any]] = []
    for name, cli_flags, extra_env in regimes:
        env = os.environ.copy()
        ld = [str(llama_bin), str(driver_dir), str(plugin_so.parent)]
        if env.get("LD_LIBRARY_PATH"):
            ld.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = ":".join(ld)
        env["LITENPU_HW_URI"] = uri
        env["LITENPU_MOE_STATS"] = "1"
        if args.vram_budget_mb is not None:
            env["LITENPU_MOE_VRAM_BUDGET_MB"] = str(args.vram_budget_mb)
        if args.npu_cap is not None:
            env["LITENPU_MOE_NPU_CAP"] = str(args.npu_cap)
        env.update(extra_env)

        cmd = [
            str(llama_bench),
            "-m", str(model_path),
            "-p", str(args.prefill_m),
            "-n", str(args.decode_iters),
            "-r", str(args.reps),
            "-o", "json",
            *cli_flags,
        ]
        proc = _run_checked(cmd, env=env)
        bench_json: Any = None
        try:
            bench_json = json.loads(proc.stdout)
        except json.JSONDecodeError:
            bench_json = proc.stdout.strip()
        results.append({
            "regime": name,
            "cli_flags": cli_flags,
            "llama_bench": bench_json,
            "moe_stats": _parse_moe_stats_stderr(proc.stderr),
        })

    return {
        "mode": "gguf",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "uri": uri,
        "model": str(model_path),
        "n_cards": n_cards,
        "regimes": results,
    }


def _print_summary(report: dict[str, Any]) -> None:
    if report["mode"] != "synthetic":
        print(json.dumps(report, indent=2))
        return
    print(f"LiteNPU llama.cpp MoE Synthetic Ablation (uri={report['uri']}, "
          f"qtype={report['config']['qtype']}, E={report['config']['experts']}, "
          f"top_k={report['config']['top_k']}, K={report['config']['k']}, N={report['config']['n']})")
    print(f"{'Regime':<18} {'PF tok/s':>10} {'PF cos':>9} {'DEC tok/s':>10} {'DEC cos':>9} "
          f"{'Hit%':>7} {'PCIe B':>7} {'VRAM%':>7} {'Fail':>5}")
    for r in report["regimes"]:
        print(
            f"{r['regime']:<18} {r['prefill_tok_s']:10.1f} {r['prefill_cosine']:9.6f} "
            f"{r['decode_tok_s']:10.1f} {r['decode_cosine']:9.6f} "
            f"{r['decode_hit_rate'] * 100.0:6.1f}% {r['decode_pcie_weight_bytes']:7d} "
            f"{r['vram_peak_pct']:6.1f}% {r['failed_jobs']:5d}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LiteNPU llama.cpp MoE Benchmark Driver (Stage 6 WP6C)")
    parser.add_argument("--mode", choices=("synthetic", "gguf"), default=None)
    parser.add_argument("--model", default=None, help="Path to GGUF model (implies --mode gguf)")
    parser.add_argument("--uri", default=None, help="Device URI(s), e.g. npu://, npu://0,npu://1, mock://2")
    parser.add_argument("--llama-cpp-dir", default=None, help="External llama.cpp checkout (defaults to $LLAMA_CPP_DIR)")
    parser.add_argument("--qtype", default="q4_K", choices=("q4_0", "q4_1", "q4_K", "q6_K", "q8_0"))
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--experts", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--prefill-m", type=int, default=16)
    parser.add_argument("--decode-iters", type=int, default=16)
    parser.add_argument("--prefill-iters", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=32, help="Total MoE layers for multi-card -ot regex split")
    parser.add_argument("--reps", type=int, default=3, help="llama-bench repetitions (--mode gguf)")
    parser.add_argument("--vram-budget-mb", type=float, default=None, help="Optional LITENPU_MOE_VRAM_BUDGET_MB override")
    parser.add_argument("--npu-cap", type=int, default=None, help="Optional LITENPU_MOE_NPU_CAP override")
    parser.add_argument("--output", default=None, help="JSON output path (default: $LITENPU_BUILD_DIR/bench_llamacpp_moe_results.json)")
    args = parser.parse_args(argv)

    mode = args.mode or ("gguf" if args.model else "synthetic")
    build_dir = _resolve_build_dir()
    llama_dir = _resolve_llama_dir(build_dir, args.llama_cpp_dir)
    out_path = Path(args.output) if args.output else (build_dir / "bench_llamacpp_moe_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report = _run_synthetic(args, build_dir, llama_dir) if mode == "synthetic" else _run_gguf(args, build_dir, llama_dir)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print_summary(report)
    print(f"Saved JSON report to: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
