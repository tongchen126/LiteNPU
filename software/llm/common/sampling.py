#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Bit-exact token sampling utilities (greedy fastpath, repetition penalty, top-k, top-p).

Preserves exact numerical behavior across:
  * Greedy decoding (`temperature <= 1e-6`, `do_sample=False`, or `top_k == 1`)
    with zero-copy native-dtype argmax fastpath, exact tie-breaking, NaN/`-inf`
    parity against float64 reference transforms, and zero RNG consumption.
  * Repetition penalty (positive logits divided, non-positive multiplied),
    optional boolean/additive logit masks, banned token IDs, `top_k`
    partitioning, and `top_p` nucleus sampling.
"""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class SamplingConfig:
    """Engine-neutral token sampling parameters."""

    temperature: float = 0.0
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.05
    do_sample: bool | None = None
    seed: int | None = 42
    repetition_window: int = 128

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.temperature)):
            raise ValueError(f"temperature must be finite, got {self.temperature!r}.")
        if not math.isfinite(float(self.top_p)) or not (0.0 < float(self.top_p) <= 1.0):
            raise ValueError(f"top_p must be finite and in (0, 1], got {self.top_p!r}.")
        if int(self.top_k) < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k!r}.")
        if not math.isfinite(float(self.repetition_penalty)) or float(self.repetition_penalty) < 1.0:
            raise ValueError(
                f"repetition_penalty must be finite and >= 1.0, got {self.repetition_penalty!r}."
            )
        if int(self.repetition_window) < 0:
            raise ValueError(
                f"repetition_window must be >= 0, got {self.repetition_window!r}."
            )


def is_greedy_sampling(
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    do_sample: bool | None = None,
) -> bool:
    """Return True when sampling deterministically collapses to greedy argmax."""
    if do_sample is False:
        return True
    if float(temperature) <= 1e-6:
        return True
    if int(top_k) == 1:
        return True
    return False


def apply_logit_transforms_f64(
    logits: np.ndarray,
    recent_ids: Sequence[int] = (),
    *,
    repetition_penalty: float = 1.0,
    repetition_window: int = 128,
    banned_token_ids: Sequence[int] | AbstractSet[int] | None = None,
    logit_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply repetition penalty, optional logit mask, and banned token masking in float64."""
    vec = np.asarray(logits, dtype=np.float64).reshape(-1).copy()
    pen = float(repetition_penalty)
    if pen > 1.0 and recent_ids and repetition_window > 0:
        window = recent_ids[-int(repetition_window) :]
        for tid in set(window):
            itid = int(tid)
            if 0 <= itid < vec.size:
                if vec[itid] > 0.0:
                    vec[itid] /= pen
                else:
                    vec[itid] *= pen
    if logit_mask is not None:
        mask_arr = np.asarray(logit_mask).reshape(-1)
        if mask_arr.size != vec.size:
            raise ValueError(
                f"logit_mask size {mask_arr.size} != logits size {vec.size}."
            )
        if mask_arr.dtype == np.bool_:
            vec[~mask_arr] = -np.inf
        else:
            vec += mask_arr.astype(np.float64, copy=False)
    if banned_token_ids:
        for tid in banned_token_ids:
            itid = int(tid)
            if 0 <= itid < vec.size:
                vec[itid] = -np.inf
    return vec


def sample_token_greedy_fast(
    logits: np.ndarray,
    recent_ids: Sequence[int] = (),
    *,
    repetition_penalty: float = 1.0,
    repetition_window: int = 128,
    banned_token_ids: Sequence[int] | AbstractSet[int] | None = None,
    logit_mask: np.ndarray | None = None,
) -> int:
    """Direct argmax greedy fastpath with exact tie-breaking & float64 transform parity."""
    arr = np.asarray(logits)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    size = int(arr.size)
    if size <= 0:
        raise ValueError("logits must be non-empty.")

    is_float = bool(np.issubdtype(arr.dtype, np.floating))
    pen = float(repetition_penalty)
    has_rep = bool(pen > 1.0 and recent_ids and repetition_window > 0)
    recent_set: set[int] = (
        {int(tid) for tid in recent_ids[-int(repetition_window) :] if 0 <= int(tid) < size}
        if has_rep
        else set()
    )
    banned_set: set[int] = (
        {int(tid) for tid in banned_token_ids if 0 <= int(tid) < size}
        if banned_token_ids
        else set()
    )

    if logit_mask is not None:
        mask_arr = np.asarray(logit_mask).reshape(-1)
        if mask_arr.size != size:
            raise ValueError(f"logit_mask size {mask_arr.size} != logits size {size}.")
        if mask_arr.dtype != np.bool_ or not is_float:
            vec = apply_logit_transforms_f64(
                arr,
                recent_ids,
                repetition_penalty=pen,
                repetition_window=repetition_window,
                banned_token_ids=banned_set or None,
                logit_mask=mask_arr,
            )
            return int(np.argmax(vec))
        tmp = np.array(arr, copy=True)
        tmp[~mask_arr] = -np.inf
        if banned_set:
            tmp[np.fromiter(banned_set, dtype=np.intp, count=len(banned_set))] = -np.inf
        recent_active = {tid for tid in recent_set if mask_arr[tid] and tid not in banned_set}
        if not recent_active:
            return int(np.argmax(tmp))
    else:
        # Fastest zero-copy path: direct argmax in native dtype (no float64 copy).
        raw_idx = int(np.argmax(arr))
        if not recent_set and not banned_set:
            return raw_idx
        raw_is_nan = bool(is_float and np.isnan(arr[raw_idx]))
        if not raw_is_nan and raw_idx not in banned_set and raw_idx not in recent_set:
            # No NaNs exist anywhere, raw_idx is neither banned nor penalized,
            # every banned token drops to -inf, and penalty (pen > 1) never
            # increases any recent token's logit -> raw_idx is mathematically exact.
            return raw_idx
        if raw_is_nan and raw_idx not in banned_set:
            # First NaN survives repetition penalty unchanged.
            return raw_idx
        if not is_float:
            vec = apply_logit_transforms_f64(
                arr,
                recent_ids,
                repetition_penalty=pen,
                repetition_window=repetition_window,
                banned_token_ids=banned_set or None,
            )
            return int(np.argmax(vec))
        tmp = np.array(arr, copy=True)
        if banned_set:
            tmp[np.fromiter(banned_set, dtype=np.intp, count=len(banned_set))] = -np.inf
        recent_active = recent_set - banned_set
        if not recent_active:
            return int(np.argmax(tmp))

    # Native-dtype max outside recent_active, combined with exact float64
    # penalized values on the active recent tokens.
    tmp[np.fromiter(recent_active, dtype=np.intp, count=len(recent_active))] = -np.inf
    other_idx = int(np.argmax(tmp))
    other_val_raw = tmp[other_idx]
    sorted_recent = sorted(recent_active)
    if np.isnan(other_val_raw):
        for tid in sorted_recent:
            if math.isnan(float(arr[tid])) and tid < other_idx:
                return int(tid)
        return other_idx

    if other_val_raw == -np.inf:
        best_idx = 0
        best_val = -math.inf
    else:
        best_idx = other_idx
        best_val = float(arr[other_idx])

    for tid in sorted_recent:
        v = float(arr[tid])
        if math.isnan(v):
            return int(tid)
        v = (v / pen) if v > 0.0 else (v * pen)
        if v > best_val or (v == best_val and tid < best_idx):
            best_idx = tid
            best_val = v
    return int(best_idx)


def sample_next_token(
    logits: np.ndarray,
    generated_ids: Sequence[int] = (),
    *,
    temperature: float = 0.0,
    top_p: float = 0.9,
    top_k: int = 0,
    repetition_penalty: float = 1.1,
    repetition_window: int = 64,
    do_sample: bool | None = None,
    banned_token_ids: Sequence[int] | AbstractSet[int] | None = None,
    logit_mask: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> int:
    """Sample the next token ID from `logits` (greedy fastpath or top-k/top-p nucleus)."""
    if is_greedy_sampling(temperature=temperature, top_k=top_k, do_sample=do_sample):
        return sample_token_greedy_fast(
            logits,
            generated_ids,
            repetition_penalty=repetition_penalty,
            repetition_window=repetition_window,
            banned_token_ids=banned_token_ids,
            logit_mask=logit_mask,
        )
    vec = apply_logit_transforms_f64(
        logits,
        generated_ids,
        repetition_penalty=repetition_penalty,
        repetition_window=repetition_window,
        banned_token_ids=banned_token_ids,
        logit_mask=logit_mask,
    )
    vec /= float(temperature)
    k_val = int(top_k)
    if k_val > 0 and k_val < vec.size:
        kth = np.argpartition(vec, -k_val)[-k_val:]
        mask = np.ones(vec.size, dtype=bool)
        mask[kth] = False
        vec[mask] = -1e30
    max_v = float(np.max(vec))
    if not math.isfinite(max_v):
        return int(np.argmax(vec))
    vec -= max_v
    probs = np.exp(vec)
    prob_sum = float(np.sum(probs))
    if not math.isfinite(prob_sum) or prob_sum <= 0.0:
        return int(np.argmax(vec))
    probs /= prob_sum
    order = np.argsort(probs)[::-1]
    sorted_p = probs[order]
    cdf = np.cumsum(sorted_p)
    cutoff = int(np.searchsorted(cdf, float(top_p))) + 1
    top_idx = order[: max(1, cutoff)]
    top_probs = probs[top_idx]
    top_probs /= np.sum(top_probs)
    gen = rng if rng is not None else np.random.default_rng()
    return int(gen.choice(top_idx, p=top_probs))


def sample_token_with_config(
    logits: np.ndarray,
    recent_ids: Sequence[int],
    cfg: Any,
    rng: np.random.Generator | None = None,
    *,
    do_sample: bool | None = None,
    banned_token_ids: Sequence[int] | AbstractSet[int] | None = None,
    logit_mask: np.ndarray | None = None,
    repetition_window: int | None = None,
) -> int:
    """Sample a token using any duck-typed config (`SamplingConfig`, `ChatConfig`, etc.)."""
    eff_do_sample = do_sample if do_sample is not None else getattr(cfg, "do_sample", None)
    eff_window = (
        int(repetition_window)
        if repetition_window is not None
        else int(getattr(cfg, "repetition_window", 128))
    )
    return sample_next_token(
        logits,
        recent_ids,
        temperature=float(getattr(cfg, "temperature", 0.0)),
        top_p=float(getattr(cfg, "top_p", 0.9)),
        top_k=int(getattr(cfg, "top_k", 50)),
        repetition_penalty=float(getattr(cfg, "repetition_penalty", 1.05)),
        repetition_window=eff_window,
        do_sample=eff_do_sample,
        banned_token_ids=banned_token_ids,
        logit_mask=logit_mask,
        rng=rng,
    )


sample_token_ort = sample_token_with_config


__all__ = [
    "SamplingConfig",
    "apply_logit_transforms_f64",
    "is_greedy_sampling",
    "sample_next_token",
    "sample_token_greedy_fast",
    "sample_token_ort",
    "sample_token_with_config",
]
