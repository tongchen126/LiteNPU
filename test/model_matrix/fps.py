#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""First-order throughput estimates for the 16x16 @ 133 MHz reference array.

The model is deliberately simple and fully transparent::

    peak_macs_s = simd_k * lanes_n * clock_hz          (x2 when W4A8 is active)
    t_compute   = model_macs / (peak_macs_s * efficiency)
    t_weights   = int8_weight_bytes / weight_bandwidth
    t_overhead  = fixed_us + layers * per_layer_us
    t_total     = max(t_compute, t_weights) + t_overhead
    throughput  = 1 / t_total

With ``simd_k = lanes_n = 16`` the array executes 256 W8A8 MACs/cycle (512 with the W4A8
2x-K path) at 133 MHz, i.e. ``2 * 256 * 133e6 = 68.096 GOPS`` W8A8 and ``136.192 GOPS`` W4A8.

``efficiency`` is a per-family MAC-array utilisation assumption (tile padding, depthwise
under-utilisation, attention softmax/normalisation bubbles).  The defaults are calibrated
against the silicon measurements published in the repository README (10.5-11.7 GOPS busy on
an 8x8 array at 100 MHz, i.e. ~80 % array utilisation on well-formed tiles; whole-model
efficiency is lower because of small layers, DMA and CPU dispatch).  The per-family factors are
kept unchanged when scaling the reference array from 8x8 @ 100 MHz to 16x16 @ 133 MHz; only the
array peak moves.

These numbers are engineering estimates for *ranking* feature sets, not benchmark results.
They do not include I/O, framework overhead, pre/post-processing, NMS, tokenizer or sampling.
"""

from __future__ import annotations

from dataclasses import dataclass

from test.model_matrix.catalog import MatrixModel


# Reference Array & Memory Defaults -----------------------------------------------------------------

DEFAULT_SIMD_K        = 16
DEFAULT_LANES_N       = 16
DEFAULT_CLOCK_HZ      = 133e6
DEFAULT_WEIGHT_BW     = 1.35 * (1 << 30)   # measured 128-bit LiteDRAM NativePort at 100 MHz
                                            # (kept conservative for the 133 MHz estimate)
DEFAULT_FIXED_US      = 100.0              # driver/session/package entry cost
DEFAULT_PER_LAYER_US  = 20.0               # CPU tile dispatch + cache maintenance per weighted layer


@dataclass(frozen=True)
class ThroughputEstimate:
    """Result of :func:`estimate_throughput`."""

    model:            str
    features:         str
    peak_macs_s:      float
    ideal_fps:        float
    estimated_fps:    float
    compute_ms:       float
    weight_ms:        float
    overhead_ms:      float
    bottleneck:       str


def estimate_throughput(
    model: MatrixModel,
    *,
    simd_k: int = DEFAULT_SIMD_K,
    lanes_n: int = DEFAULT_LANES_N,
    clock_hz: float = DEFAULT_CLOCK_HZ,
    weight_bandwidth: float = DEFAULT_WEIGHT_BW,
    fixed_us: float = DEFAULT_FIXED_US,
    per_layer_us: float = DEFAULT_PER_LAYER_US,
) -> ThroughputEstimate:
    """Estimate inferences/s for one matrix row on the given array geometry."""
    w4_factor    = 2.0 if model.w4 else 1.0
    peak_macs_s  = float(simd_k) * float(lanes_n) * float(clock_hz) * w4_factor
    if model.macs <= 0:
        raise ValueError(f"{model.name}: catalog row has no MAC count.")

    eff          = model.efficiency if model.efficiency > 0 else 0.30
    compute_s    = model.macs / (peak_macs_s * eff)
    weight_s     = (model.params_mb * (1 << 20)) / max(weight_bandwidth, 1.0)
    overhead_s   = (fixed_us + per_layer_us * max(model.layers, 1)) * 1e-6
    total_s      = max(compute_s, weight_s) + overhead_s
    ideal_fps    = peak_macs_s / model.macs

    bottleneck = "compute"
    if weight_s > compute_s:
        bottleneck = "weight-bandwidth"
    if overhead_s > max(compute_s, weight_s):
        bottleneck = "dispatch-overhead"

    return ThroughputEstimate(
        model         = model.name,
        features      = model.features_expr,
        peak_macs_s   = peak_macs_s,
        ideal_fps     = ideal_fps,
        estimated_fps = 1.0 / total_s,
        compute_ms    = compute_s * 1e3,
        weight_ms     = weight_s * 1e3,
        overhead_ms   = overhead_s * 1e3,
        bottleneck    = bottleneck,
    )


def estimate_decode_tokens_per_second(
    model: MatrixModel,
    *,
    simd_k: int = DEFAULT_SIMD_K,
    lanes_n: int = DEFAULT_LANES_N,
    clock_hz: float = DEFAULT_CLOCK_HZ,
) -> float:
    """Estimate autoregressive decode throughput (tokens/s) for an LLM row.

    Decode is one token at a time: 2 MAC per parameter.  W4A8 halves the weight footprint but
    keeps the same parameter count (the array executes 2x the MACs per cycle).
    """
    w4_factor  = 2.0 if model.w4 else 1.0
    peak_macs  = float(simd_k) * float(lanes_n) * float(clock_hz) * w4_factor
    param_count = model.params_mb * (1 << 20) * (2.0 if model.w4 else 1.0)
    eff = model.efficiency if model.efficiency > 0 else 0.30
    return peak_macs * eff / max(2.0 * param_count, 1.0)


def format_throughput(model: MatrixModel, estimate: ThroughputEstimate) -> str:
    """Human-readable matrix cell: CNN/vision => FPS, LLM => tokens/s."""
    if model.family == "llm":
        tok_s = estimate_decode_tokens_per_second(model)
        return f"{tok_s:.2f} tok/s decode"
    unit = "FPS" if model.is_cnn else "inf/s"
    return f"{estimate.estimated_fps:,.1f} {unit}"


def throughput_table(models: list[MatrixModel]) -> list[dict[str, object]]:
    """Render the catalog as a list of JSON-friendly throughput rows."""
    out: list[dict[str, object]] = []
    for model in models:
        est = estimate_throughput(model)
        out.append({
            "name":            model.name,
            "reference":       model.reference,
            "features":        model.features_expr,
            "is_cnn":          model.is_cnn,
            "w4":              model.w4,
            "macs":            model.macs,
            "params_mb":       model.params_mb,
            "layers":          model.layers,
            "efficiency":      model.efficiency,
            "ideal_fps":       round(est.ideal_fps, 3),
            "estimated_fps":   round(est.estimated_fps, 3),
            "decode_tok_s":    round(estimate_decode_tokens_per_second(model), 3)
                               if model.family == "llm" else None,
            "compute_ms":      round(est.compute_ms, 3),
            "weight_ms":       round(est.weight_ms, 3),
            "overhead_ms":     round(est.overhead_ms, 3),
            "bottleneck":      est.bottleneck,
        })
    return out
