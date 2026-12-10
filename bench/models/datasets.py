#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Deterministic offline-resilient dataset loaders & generators cached under `build/bench_cache/`."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

try:
    from litenpu.common import get_build_dir
except ImportError:
    from common import get_build_dir

from litenpu.bench.fixtures.mnist.dataset import generate_mnist28_dataset, load_idx_mnist


DEFAULT_CACHE_DIR = get_build_dir("bench_cache")
DEFAULT_BENCH_CACHE_DIR = DEFAULT_CACHE_DIR

VISION16_CLASS_NAMES = (
    "sky_grass_horizon",
    "vertical_bark_stripes",
    "crimson_object_disc",
    "checker_tile_facade",
    "diagonal_ridge_edge",
    "concentric_water_rings",
    "sunset_warm_gradient",
    "emerald_cross_emblem",
)


def resolve_cache_dir(cache_dir: Path | str | None = None) -> Path:
    root = Path(cache_dir).expanduser().resolve() if cache_dir is not None else DEFAULT_BENCH_CACHE_DIR.resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


# 1. Level 1 Dataset: MNIST 28x28 Grayscale Digits (`[N, 1, 28, 28]`) ------------------------------

def load_or_build_mnist_dataset(
    *,
    cache_dir: Path | str | None = None,
    mnist_dir: Path | str | None = None,
    n_train: int = 1200,
    n_test: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Load real IDX MNIST if present locally, otherwise cache deterministic stroke-rendered MNIST."""
    cdir = resolve_cache_dir(cache_dir) / "datasets"
    cdir.mkdir(parents=True, exist_ok=True)

    search_dirs: list[Path] = []
    if mnist_dir is not None:
        search_dirs.append(Path(mnist_dir).expanduser().resolve())
    else:
        if cache_dir is not None:
            search_dirs.append(Path(cache_dir).expanduser().resolve() / "mnist")
        search_dirs.append(Path(cdir).parent / "mnist")
        search_dirs.append(get_build_dir("mnist").resolve())
    search_dirs.append(cdir / "mnist_idx")

    for cand in search_dirs:
        if cand.is_dir():
            try:
                x_tr, y_tr, x_te, y_te = load_idx_mnist(str(cand))
                return {
                    "name":       "mnist_idx_28x28",
                    "source":     f"idx:{cand}",
                    "x_train":    np.ascontiguousarray(x_tr[:n_train], dtype=np.float32),
                    "y_train":    np.ascontiguousarray(y_tr[:n_train], dtype=np.int64),
                    "x_test":     np.ascontiguousarray(x_te[:n_test],  dtype=np.float32),
                    "y_test":     np.ascontiguousarray(y_te[:n_test],  dtype=np.int64),
                    "num_classes": 10,
                }
            except FileNotFoundError:
                pass

    npz_path = cdir / f"mnist28_n{n_train}_{n_test}_s{seed}.npz"
    if npz_path.is_file():
        data = np.load(npz_path)
        return {
            "name":        "mnist28_stroke",
            "source":      f"cached:{npz_path}",
            "x_train":     data["x_train"],
            "y_train":     data["y_train"],
            "x_test":      data["x_test"],
            "y_test":      data["y_test"],
            "num_classes": 10,
        }

    x_tr, y_tr, x_te, y_te = generate_mnist28_dataset(n_train=n_train, n_test=n_test, seed=seed)
    np.savez_compressed(npz_path, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te)
    return {
        "name":        "mnist28_stroke",
        "source":      f"generated:{npz_path}",
        "x_train":     x_tr,
        "y_train":     y_tr,
        "x_test":      x_te,
        "y_test":      y_te,
        "num_classes": 10,
    }


# 2. Level 2 & ViT Dataset: Natural-Scene / Object RGB `16x16x3` + Segmentation Masks --------------

def _render_vision16_sample(cls_id: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Render a jittered `[3, 16, 16]` RGB float32 scene in `[-1, 1]` + `[16, 16]` foreground mask."""
    yy, xx = np.mgrid[0:16, 0:16].astype(np.float32)
    yn = (yy - 7.5) / 7.5
    xn = (xx - 7.5) / 7.5

    dx = float(rng.uniform(-0.22, 0.22))
    dy = float(rng.uniform(-0.22, 0.22))
    gain = float(rng.uniform(0.82, 1.15))
    xs = xn - dx
    ys = yn - dy

    img  = np.zeros((3, 16, 16), dtype=np.float32)
    mask = np.zeros((16, 16), dtype=np.uint8)

    if cls_id == 0:
        # Sky / grass horizon scene
        h_line = float(rng.uniform(-0.20, 0.25)) + 0.10 * xs
        sky    = (ys < h_line).astype(np.float32)
        grass  = 1.0 - sky
        tex    = 0.14 * np.sin(9.0 * xs + 4.0 * ys)
        img[0] = -0.55 * sky - 0.35 * grass + 0.08 * tex
        img[1] =  0.15 * sky + 0.65 * grass + tex
        img[2] =  0.80 * sky - 0.55 * grass
        mask   = (grass > 0.5).astype(np.uint8)
    elif cls_id == 1:
        # Vertical oriented bark / Gabor texture
        freq  = float(rng.uniform(7.5, 10.5))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        wave  = np.cos(freq * (xs + 0.15 * ys) + phase)
        img[0] =  0.48 + 0.42 * wave
        img[1] =  0.08 + 0.34 * wave
        img[2] = -0.45 + 0.22 * wave
        mask   = (wave > 0.10).astype(np.uint8)
    elif cls_id == 2:
        # Shaded crimson sphere object on slate background
        rad   = float(rng.uniform(0.46, 0.64))
        r2    = xs * xs + ys * ys
        obj   = np.clip((rad * rad - r2) * 5.5, 0.0, 1.0)
        shade = np.clip(1.0 - 0.55 * ((xs + 0.25) ** 2 + (ys + 0.25) ** 2), 0.3, 1.0)
        img[0] = -0.45 * (1.0 - obj) + 0.90 * obj * shade
        img[1] = -0.30 * (1.0 - obj) - 0.35 * obj
        img[2] =  0.10 * (1.0 - obj) - 0.55 * obj
        mask   = (r2 <= (rad * rad)).astype(np.uint8)
    elif cls_id == 3:
        # Masonry / checkerboard facade
        period = float(rng.uniform(3.4, 4.6))
        gx     = (np.floor((xx + rng.uniform(-1.5, 1.5)) / period).astype(np.int32) & 1)
        gy     = (np.floor((yy + rng.uniform(-1.5, 1.5)) / period).astype(np.int32) & 1)
        chk    = (gx ^ gy).astype(np.float32)
        img[0] =  0.65 * chk - 0.25 * (1.0 - chk)
        img[1] =  0.45 * chk - 0.40 * (1.0 - chk)
        img[2] =  0.15 * chk - 0.50 * (1.0 - chk)
        mask   = chk.astype(np.uint8)
    elif cls_id == 4:
        # Diagonal illuminated ridge
        ang  = float(rng.uniform(0.60, 0.95))
        proj = xs * np.cos(ang) + ys * np.sin(ang)
        side = 1.0 / (1.0 + np.exp(-9.0 * proj))
        ridge = np.exp(-14.0 * proj * proj)
        img[0] = 0.70 * side - 0.60 * (1.0 - side) + 0.25 * ridge
        img[1] = 0.50 * side - 0.20 * (1.0 - side) + 0.30 * ridge
        img[2] = -0.40 * side + 0.65 * (1.0 - side) + 0.25 * ridge
        mask   = (proj >= 0.0).astype(np.uint8)
    elif cls_id == 5:
        # Concentric water rings
        r     = np.sqrt(xs * xs + ys * ys + 1e-4)
        rings = np.cos(10.5 * r + float(rng.uniform(-0.8, 0.8)))
        img[0] = -0.55 + 0.22 * rings
        img[1] =  0.25 + 0.55 * rings
        img[2] =  0.55 + 0.40 * rings
        mask   = (rings > 0.0).astype(np.uint8)
    elif cls_id == 6:
        # Atmospheric warm sunset gradient + solar band
        t = np.clip(0.5 * (ys + 1.0) + 0.15 * xs, 0.0, 1.0)
        band = np.exp(-10.0 * ((ys - 0.25) ** 2))
        img[0] = -0.10 + 0.95 * t + 0.15 * band
        img[1] = -0.65 + 1.15 * (t ** 1.4) + 0.25 * band
        img[2] =  0.65 - 1.10 * t
        mask   = (t > 0.52).astype(np.uint8)
    else:
        # Bright emerald cross emblem on slate background
        w_bar = float(rng.uniform(0.18, 0.26))
        span  = float(rng.uniform(0.68, 0.85))
        cross = (
            ((np.abs(xs) <= w_bar) & (np.abs(ys) <= span)) |
            ((np.abs(ys) <= w_bar) & (np.abs(xs) <= span))
        ).astype(np.float32)
        img[0] = -0.50 * (1.0 - cross) - 0.15 * cross
        img[1] = -0.45 * (1.0 - cross) + 0.88 * cross
        img[2] = -0.25 * (1.0 - cross) + 0.35 * cross
        mask   = (cross > 0.5).astype(np.uint8)

    noise = rng.normal(0.0, 0.08, size=(3, 16, 16)).astype(np.float32)
    img   = np.clip(gain * img + noise, -1.0, 1.0).astype(np.float32)
    return img, mask


def load_or_build_vision16_dataset(
    *,
    cache_dir: Path | str | None = None,
    n_train: int = 800,
    n_test: int = 160,
    seed: int = 2026,
) -> dict[str, Any]:
    """Load or deterministically generate & cache the 8-class `16x16x3` RGB vision + seg dataset."""
    cdir = resolve_cache_dir(cache_dir) / "datasets"
    cdir.mkdir(parents=True, exist_ok=True)
    npz_path = cdir / f"vision16_rgb8_n{n_train}_{n_test}_s{seed}.npz"

    if npz_path.is_file():
        data = np.load(npz_path)
        return {
            "name":        "vision16_rgb8",
            "source":      f"cached:{npz_path}",
            "class_names": list(VISION16_CLASS_NAMES),
            "x_train":     data["x_train"],
            "y_train":     data["y_train"],
            "seg_train":   data["seg_train"],
            "x_test":      data["x_test"],
            "y_test":      data["y_test"],
            "seg_test":    data["seg_test"],
            "num_classes": 8,
        }

    rng = np.random.default_rng(seed)

    def _split(count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        labels = np.arange(count, dtype=np.int64) % 8
        rng.shuffle(labels)
        xs   = np.empty((count, 3, 16, 16), dtype=np.float32)
        segs = np.empty((count, 16, 16), dtype=np.uint8)
        for i, lbl in enumerate(labels):
            xs[i], segs[i] = _render_vision16_sample(int(lbl), rng)
        return xs, labels, segs

    x_tr, y_tr, s_tr = _split(n_train)
    x_te, y_te, s_te = _split(n_test)
    np.savez_compressed(
        npz_path,
        x_train=x_tr, y_train=y_tr, seg_train=s_tr,
        x_test=x_te,  y_test=y_te,  seg_test=s_te,
    )
    return {
        "name":        "vision16_rgb8",
        "source":      f"generated:{npz_path}",
        "class_names": list(VISION16_CLASS_NAMES),
        "x_train":     x_tr,
        "y_train":     y_tr,
        "seg_train":   s_tr,
        "x_test":      x_te,
        "y_test":      y_te,
        "seg_test":    s_te,
        "num_classes": 8,
    }


# 3. Level 3 Dataset: Structured Token-Motif Sequences (`[N, S=16, D=32]`) -------------------------

def load_or_build_sequence_dataset(
    *,
    cache_dir: Path | str | None = None,
    seq_len: int = 16,
    d_model: int = 32,
    num_classes: int = 8,
    n_train: int = 800,
    n_test: int = 160,
    seed: int = 3030,
) -> dict[str, Any]:
    """Build & cache an 8-class contextual token sequence dataset (`[N, S, D]`) for TinyLLM."""
    cdir = resolve_cache_dir(cache_dir) / "datasets"
    cdir.mkdir(parents=True, exist_ok=True)
    npz_path = cdir / f"seq_tokens_s{seq_len}_d{d_model}_c{num_classes}_n{n_train}_{n_test}_sd{seed}.npz"

    if npz_path.is_file():
        data = np.load(npz_path)
        return {
            "name":        f"seq_motif_s{seq_len}_d{d_model}",
            "source":      f"cached:{npz_path}",
            "x_train":     data["x_train"],
            "y_train":     data["y_train"],
            "x_test":      data["x_test"],
            "y_test":      data["y_test"],
            "seq_len":     seq_len,
            "d_model":     d_model,
            "num_classes": num_classes,
        }

    rng = np.random.default_rng(seed)
    # Orthogonal-ish prototype embeddings for 16 vocabulary motifs + positional wave.
    vocab_protos = rng.normal(0.0, 0.55, size=(num_classes * 2 + 8, d_model)).astype(np.float32)
    vocab_protos /= np.maximum(np.linalg.norm(vocab_protos, axis=1, keepdims=True), 1e-6)
    pos_idx = np.arange(seq_len, dtype=np.float32)[:, None]
    dim_idx = np.arange(d_model, dtype=np.float32)[None, :]
    pos_emb = (0.12 * np.sin(pos_idx / (1.5 + 0.25 * dim_idx))).astype(np.float32)

    def _split(count: int) -> tuple[np.ndarray, np.ndarray]:
        labels = np.arange(count, dtype=np.int64) % num_classes
        rng.shuffle(labels)
        xs = np.empty((count, seq_len, d_model), dtype=np.float32)
        for i, c in enumerate(labels):
            ci = int(c)
            # Background filler tokens from shared distractor pool:
            bg_ids = rng.integers(2 * num_classes, vocab_protos.shape[0], size=(seq_len,))
            seq = 0.35 * vocab_protos[bg_ids] + pos_emb
            # Inject two class-specific motif tokens at random context positions + query prompt at `S - 1`:
            p1 = int(rng.integers(1, max(2, seq_len // 2)))
            p2 = int(rng.integers(max(2, seq_len // 2), seq_len - 1))
            seq[p1] = 0.85 * vocab_protos[2 * ci] + pos_emb[p1]
            seq[p2] = 0.85 * vocab_protos[2 * ci + 1] + pos_emb[p2]
            # Final query token carries contextual summary cue + query vector:
            seq[-1] = (
                0.55 * vocab_protos[2 * ci]
                + 0.45 * vocab_protos[2 * ci + 1]
                + 0.25 * seq[: seq_len - 1].mean(axis=0)
            )
            noise = rng.normal(0.0, 0.10, size=(seq_len, d_model)).astype(np.float32)
            xs[i] = np.clip(seq + noise, -1.5, 1.5).astype(np.float32)
        return xs, labels

    x_tr, y_tr = _split(n_train)
    x_te, y_te = _split(n_test)
    np.savez_compressed(npz_path, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te)
    return {
        "name":        f"seq_motif_s{seq_len}_d{d_model}",
        "source":      f"generated:{npz_path}",
        "x_train":     x_tr,
        "y_train":     y_tr,
        "x_test":      x_te,
        "y_test":      y_te,
        "seq_len":     seq_len,
        "d_model":     d_model,
        "num_classes": num_classes,
    }
