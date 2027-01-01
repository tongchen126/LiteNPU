#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
"""Offline MoE Router Trace Replay Simulator (Stage 6 / WP6A).

Models realistic skewed Zipf + topic-shift MoE router traces across arbitrary
VRAM capacities (256 MiB -> 64 GiB+) and multi-card layer-split configurations
(each card holds ``L / num_cards`` layers).

Compares:
  1. Global LRU (shared pool across all layers on a card)
  2. Per-Layer LRU (equal slot partition ``S_layer = S_total // L``)
  3. Per-Layer Exponential-Decay LFU (``half = 32`` by default):
       ``use[g] = log2(2^(use[g] - t / half) + 1) + t / half``
     implemented in numerically stable form:
       ``max(a, b) + log2(1 + 2^(-|a - b|))``

Also evaluates optimal Fiddler ``K_npu_cap`` curves for ``additive`` vs
``npu_first`` bandwidth balancing modes and writes a JSON summary under
``${LITENPU_BUILD_DIR}/moe_cache_replay_summary.json``.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import get_build_dir  # noqa: E402

MIB = 1024 * 1024
GIB = 1024 * MIB

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "granite-3.1-3b": {
        "layers": 40,
        "experts": 32,
        "top_k": 2,
        "expert_mb": 1.25,
    },
    "olmoe-1b-7b": {
        "layers": 16,
        "experts": 64,
        "top_k": 8,
        "expert_mb": 3.80,
    },
    "deepseek-v2-lite": {
        "layers": 26,
        "experts": 64,
        "top_k": 6,
        "expert_mb": 4.20,
    },
    "qwen3.5-35b-a3b": {
        "layers": 40,
        "experts": 256,
        "top_k": 8,
        "expert_mb": 1.73,
    },
}

DEFAULT_CAPACITIES_MIB = [256, 2048, 8192, 16384, 65536]


def stable_decay_lfu_update(
    prev_score: float,
    has_prev: bool,
    step: int,
    half_life: float,
) -> float:
    """Numerically stable O(1) decayed LFU update:
    ``log2(2^(prev - step/half) + 1) + step/half == max(a,b) + log2(1 + 2^(-|a-b|))``.
    """
    y = float(step) / float(half_life)
    if not has_prev:
        return y
    hi = prev_score if prev_score >= y else y
    diff = abs(prev_score - y)
    if diff > 54.0:
        return hi
    return hi + math.log2(1.0 + math.pow(2.0, -diff))


def generate_router_trace(
    num_tokens: int,
    num_layers: int,
    num_experts: int,
    top_k: int,
    zipf_alpha: float = 1.25,
    topic_shift_interval: int = 128,
    seed: int = 42,
) -> np.ndarray:
    """Generate synthetic skewed Zipf + topic-shift router trace ``[T, L, top_k]``."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    base_probs = np.power(ranks, -zipf_alpha)
    base_probs /= base_probs.sum()

    trace = np.empty((num_tokens, num_layers, top_k), dtype=np.int32)
    num_topics = max(1, (num_tokens + topic_shift_interval - 1) // topic_shift_interval)

    for topic_idx in range(num_topics):
        t0 = topic_idx * topic_shift_interval
        t1 = min(num_tokens, t0 + topic_shift_interval)
        # Each topic permutes hot experts per layer to model domain/topic shifts.
        for layer in range(num_layers):
            perm = rng.permutation(num_experts)
            probs = np.empty(num_experts, dtype=np.float64)
            probs[perm] = base_probs
            for t in range(t0, t1):
                trace[t, layer] = rng.choice(
                    num_experts, size=top_k, replace=False, p=probs
                )
    return trace


def simulate_global_lru(trace: np.ndarray, total_slots: int) -> dict[str, float]:
    """Global LRU across all layers on a single card."""
    if total_slots <= 0:
        return {"hit_rate": 0.0, "hits": 0, "total": int(trace.size)}
    cache: OrderedDict[tuple[int, int], None] = OrderedDict()
    hits = 0
    total = 0
    num_tokens, num_layers, _ = trace.shape
    for t in range(num_tokens):
        for layer in range(num_layers):
            for e in trace[t, layer]:
                key = (layer, int(e))
                total += 1
                if key in cache:
                    hits += 1
                    cache.move_to_end(key)
                else:
                    if len(cache) >= total_slots:
                        cache.popitem(last=False)
                    cache[key] = None
    return {"hit_rate": hits / max(total, 1), "hits": hits, "total": total}


def simulate_per_layer_lru(trace: np.ndarray, total_slots: int) -> dict[str, float]:
    """Per-layer equal slot partition with LRU eviction."""
    num_tokens, num_layers, _ = trace.shape
    slots_per_layer = total_slots // max(num_layers, 1)
    if slots_per_layer <= 0:
        return {"hit_rate": 0.0, "hits": 0, "total": int(trace.size), "slots_per_layer": 0}
    caches: list[OrderedDict[int, None]] = [OrderedDict() for _ in range(num_layers)]
    hits = 0
    total = 0
    for t in range(num_tokens):
        for layer in range(num_layers):
            c = caches[layer]
            for e in trace[t, layer]:
                ei = int(e)
                total += 1
                if ei in c:
                    hits += 1
                    c.move_to_end(ei)
                else:
                    if len(c) >= slots_per_layer:
                        c.popitem(last=False)
                    c[ei] = None
    return {
        "hit_rate": hits / max(total, 1),
        "hits": hits,
        "total": total,
        "slots_per_layer": slots_per_layer,
    }


def simulate_per_layer_decayed_lfu(
    trace: np.ndarray,
    total_slots: int,
    num_experts: int,
    half_life: float = 32.0,
) -> dict[str, float]:
    """Per-layer equal slot partition with O(1) exponential-decay LFU."""
    num_tokens, num_layers, _ = trace.shape
    slots_per_layer = min(num_experts, total_slots // max(num_layers, 1))
    if slots_per_layer <= 0:
        return {"hit_rate": 0.0, "hits": 0, "total": int(trace.size), "slots_per_layer": 0}

    scores = np.full((num_layers, num_experts), -1e300, dtype=np.float64)
    seen = np.zeros((num_layers, num_experts), dtype=bool)
    residents: list[set[int]] = [set() for _ in range(num_layers)]

    hits = 0
    total = 0
    for t in range(num_tokens):
        for layer in range(num_layers):
            res = residents[layer]
            sc = scores[layer]
            sn = seen[layer]
            for e in trace[t, layer]:
                ei = int(e)
                total += 1
                sc[ei] = stable_decay_lfu_update(sc[ei], bool(sn[ei]), t, half_life)
                sn[ei] = True
                if ei in res:
                    hits += 1
                else:
                    if len(res) < slots_per_layer:
                        res.add(ei)
                    else:
                        victim = min(res, key=lambda idx: sc[idx])
                        if sc[ei] > sc[victim]:
                            res.remove(victim)
                            res.add(ei)
    return {
        "hit_rate": hits / max(total, 1),
        "hits": hits,
        "total": total,
        "slots_per_layer": slots_per_layer,
    }


def compute_fiddler_npu_cap(
    top_k: int,
    bw_npu_gbps: float,
    bw_cpu_gbps: float,
    hit_count: int,
    mode: str = "additive",
) -> int:
    """Optimal integer ``K_npu_cap`` minimizing ``max(k/BW_npu, (K-k)/BW_cpu)``."""
    eff_hits = min(top_k, max(0, hit_count))
    if top_k <= 0 or eff_hits <= 0:
        return 0
    if mode == "npu_first":
        return eff_hits
    if bw_npu_gbps <= 0.0:
        return 0
    if bw_cpu_gbps <= 0.0:
        return eff_hits
    best_k = 0
    best_time = float(top_k) / bw_cpu_gbps
    for k in range(1, eff_hits + 1):
        t_layer = max(float(k) / bw_npu_gbps, float(top_k - k) / bw_cpu_gbps)
        if t_layer <= best_time + 1e-12:
            best_time = t_layer
            best_k = k
    return best_k


def evaluate_fiddler_curve(top_k: int, hit_rate: float) -> list[dict[str, Any]]:
    """Evaluate additive vs npu_first effective speedup across BW profiles."""
    profiles = [
        ("strong_host_32b_ddr4", 15.0, 45.0),
        ("balanced_host_64b_ddr4", 35.0, 45.0),
        ("weak_edge_host", 15.0, 12.0),
        ("hbm_accelerator", 200.0, 50.0),
    ]
    exp_hits = int(round(top_k * hit_rate))
    rows: list[dict[str, Any]] = []
    for name, bw_npu, bw_cpu in profiles:
        k_add = compute_fiddler_npu_cap(top_k, bw_npu, bw_cpu, exp_hits, "additive")
        k_nf = compute_fiddler_npu_cap(top_k, bw_npu, bw_cpu, exp_hits, "npu_first")
        t_cpu = float(top_k) / bw_cpu
        t_add = max(float(k_add) / bw_npu if k_add else 0.0, float(top_k - k_add) / bw_cpu)
        t_nf = max(float(k_nf) / bw_npu if k_nf else 0.0, float(top_k - k_nf) / bw_cpu)
        rows.append({
            "profile": name,
            "bw_npu_gbps": bw_npu,
            "bw_cpu_gbps": bw_cpu,
            "expected_hits": exp_hits,
            "k_npu_cap_additive": k_add,
            "k_npu_cap_npu_first": k_nf,
            "speedup_additive_vs_cpu": round(t_cpu / max(t_add, 1e-9), 3),
            "speedup_npu_first_vs_cpu": round(t_cpu / max(t_nf, 1e-9), 3),
        })
    return rows


def run_sweep(
    model_name: str,
    num_tokens: int,
    capacities_mib: list[int],
    num_cards: int,
    half_lives: list[float],
    zipf_alpha: float,
    topic_shift: int,
    seed: int,
) -> dict[str, Any]:
    spec = MODEL_PRESETS[model_name]
    layers_per_card = max(1, (spec["layers"] + num_cards - 1) // num_cards)
    num_experts = spec["experts"]
    top_k = spec["top_k"]
    expert_bytes = int(round(spec["expert_mb"] * MIB))

    trace = generate_router_trace(
        num_tokens=num_tokens,
        num_layers=layers_per_card,
        num_experts=num_experts,
        top_k=top_k,
        zipf_alpha=zipf_alpha,
        topic_shift_interval=topic_shift,
        seed=seed,
    )

    results = []
    for cap_mib in capacities_mib:
        budget_bytes = int(cap_mib * MIB * 0.85)
        total_slots = budget_bytes // expert_bytes
        g_lru = simulate_global_lru(trace, total_slots)
        pl_lru = simulate_per_layer_lru(trace, total_slots)
        lfu_by_half = {}
        for hl in half_lives:
            lfu_by_half[str(int(hl) if hl.is_integer() else hl)] = (
                simulate_per_layer_decayed_lfu(trace, total_slots, num_experts, half_life=hl)
            )
        lfu32 = lfu_by_half.get("32", next(iter(lfu_by_half.values())))
        results.append({
            "vram_mib_per_card": cap_mib,
            "effective_budget_mib": round(budget_bytes / MIB, 1),
            "total_slots_per_card": total_slots,
            "slots_per_layer": min(num_experts, total_slots // layers_per_card),
            "capacity_ratio": round(
                min(1.0, (total_slots // layers_per_card) / float(num_experts)), 4
            ),
            "global_lru_hit_rate": round(g_lru["hit_rate"], 4),
            "per_layer_lru_hit_rate": round(pl_lru["hit_rate"], 4),
            "per_layer_lfu_by_half": {
                k: round(v["hit_rate"], 4) for k, v in lfu_by_half.items()
            },
            "fiddler_curves": evaluate_fiddler_curve(top_k, lfu32["hit_rate"]),
        })

    return {
        "model": model_name,
        "num_cards": num_cards,
        "layers_total": spec["layers"],
        "layers_per_card": layers_per_card,
        "experts_per_layer": num_experts,
        "top_k": top_k,
        "expert_mb": spec["expert_mb"],
        "num_tokens": num_tokens,
        "zipf_alpha": zipf_alpha,
        "topic_shift_interval": topic_shift,
        "capacities": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline MoE Router Trace Replay Simulator")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["olmoe-1b-7b", "qwen3.5-35b-a3b"],
        choices=sorted(MODEL_PRESETS.keys()),
        help="MoE model presets to simulate",
    )
    parser.add_argument("--tokens", type=int, default=384, help="Tokens per trace")
    parser.add_argument("--zipf-alpha", type=float, default=1.25, help="Zipf skew exponent")
    parser.add_argument("--topic-shift", type=int, default=128, help="Tokens per topic shift")
    parser.add_argument("--cards", type=int, nargs="+", default=[1, 2], help="Card counts (layer-split)")
    parser.add_argument(
        "--half-lives",
        type=float,
        nargs="+",
        default=[16.0, 32.0, 64.0],
        help="Decayed LFU half-lives to compare",
    )
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed")
    parser.add_argument("--output", type=str, default="", help="Optional summary JSON path")
    args = parser.parse_args(argv)

    out_path = Path(args.output) if args.output else (
        Path(get_build_dir()) / "moe_cache_replay_summary.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sweeps = []
    for model_name in args.models:
        for ncards in args.cards:
            sweeps.append(
                run_sweep(
                    model_name=model_name,
                    num_tokens=args.tokens,
                    capacities_mib=DEFAULT_CAPACITIES_MIB,
                    num_cards=ncards,
                    half_lives=args.half_lives,
                    zipf_alpha=args.zipf_alpha,
                    topic_shift=args.topic_shift,
                    seed=args.seed,
                )
            )

    payload = {
        "recommended_defaults": {
            "policy": "per_layer_decayed_lfu",
            "decay_half_life": 32,
            "layer_partition": "equal_per_layer",
            "vram_budget_fraction_free": 0.85,
            "vram_budget_fraction_total": 0.88,
            "promote_interval_tokens": 4,
        },
        "sweeps": sweeps,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    for s in sweeps:
        print(
            f"\n=== {s['model']} (cards={s['num_cards']}, L/card={s['layers_per_card']}, "
            f"E={s['experts_per_layer']}, top_k={s['top_k']}, expert={s['expert_mb']} MB) ==="
        )
        print(
            f"{'VRAM/card':>10} | {'Slots/L':>7} | {'GlobalLRU':>9} | {'PerL-LRU':>8} | "
            f"{'LFU(16)':>7} | {'LFU(32)':>7} | {'LFU(64)':>7}"
        )
        for row in s["capacities"]:
            lfu = row["per_layer_lfu_by_half"]
            print(
                f"{row['vram_mib_per_card']:>7} MiB | {row['slots_per_layer']:>7d} | "
                f"{row['global_lru_hit_rate']:>8.1%} | {row['per_layer_lru_hit_rate']:>7.1%} | "
                f"{lfu.get('16', 0.0):>6.1%} | {lfu.get('32', 0.0):>6.1%} | {lfu.get('64', 0.0):>6.1%}"
            )
    print(f"\nWrote replay summary to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
