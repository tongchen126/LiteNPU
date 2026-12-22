#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Offline 28x28 digit dataset generator + optional IDX MNIST loader.

Provides a deterministic, zero-network-dependency 10-class (digits 0..9) `[N, 1, 28, 28]`
grayscale dataset with realistic stroke thickness, affine jitter (translation, slant/shear,
scale), stroke intensity variation, and sensor noise so `LiteNPU` can always train, calibrate,
quantize, and verify MNIST-shaped models out of the box without external downloads.
"""

import os
import gzip
import struct

import numpy as np

# Vector Stroke Definitions for Digits 0..9 (Normalized [0, 1] x [0, 1] Canvas) --------------------

_DIGIT_POLYLINES = {
    0: [[(0.50, 0.14), (0.74, 0.24), (0.78, 0.50), (0.74, 0.76), (0.50, 0.86),
         (0.26, 0.76), (0.22, 0.50), (0.26, 0.24), (0.50, 0.14)]],
    1: [[(0.34, 0.28), (0.52, 0.14), (0.52, 0.86)],
        [(0.32, 0.86), (0.70, 0.86)]],
    2: [[(0.26, 0.28), (0.44, 0.14), (0.68, 0.18), (0.74, 0.34),
         (0.62, 0.52), (0.24, 0.85), (0.78, 0.85)]],
    3: [[(0.26, 0.20), (0.56, 0.14), (0.74, 0.28), (0.58, 0.48), (0.42, 0.48)],
        [(0.58, 0.48), (0.76, 0.66), (0.58, 0.86), (0.26, 0.80)]],
    4: [[(0.64, 0.86), (0.64, 0.14), (0.22, 0.62), (0.80, 0.62)]],
    5: [[(0.74, 0.16), (0.30, 0.16), (0.28, 0.46), (0.58, 0.44),
         (0.76, 0.60), (0.66, 0.82), (0.38, 0.86), (0.24, 0.76)]],
    6: [[(0.68, 0.16), (0.40, 0.26), (0.24, 0.54), (0.28, 0.78),
         (0.52, 0.86), (0.74, 0.72), (0.68, 0.50), (0.44, 0.46), (0.25, 0.56)]],
    7: [[(0.22, 0.18), (0.78, 0.18), (0.42, 0.86)]],
    8: [[(0.50, 0.48), (0.30, 0.36), (0.32, 0.18), (0.50, 0.14),
         (0.68, 0.18), (0.70, 0.36), (0.50, 0.48), (0.26, 0.64),
         (0.28, 0.82), (0.50, 0.86), (0.72, 0.82), (0.74, 0.64), (0.50, 0.48)]],
    9: [[(0.74, 0.44), (0.52, 0.54), (0.28, 0.44), (0.26, 0.24),
         (0.50, 0.14), (0.74, 0.24), (0.74, 0.54), (0.56, 0.86), (0.34, 0.84)]],
}

# Precomputed pixel coordinate grid [28, 28].
_GRID_Y, _GRID_X = np.mgrid[0:28, 0:28].astype(np.float32)


def _render_digit(digit: int, rng: np.random.Generator) -> np.ndarray:
    """Render a single jittered 28x28 grayscale digit in float32 [0.0, 1.0]."""
    scale_x = rng.uniform(0.82, 1.15)
    scale_y = rng.uniform(0.82, 1.15)
    shear_x = rng.uniform(-0.22, 0.22)
    rot_rad = rng.uniform(-0.20, 0.20)
    shift_x = rng.uniform(-2.4, 2.4)
    shift_y = rng.uniform(-2.4, 2.4)
    sigma   = rng.uniform(1.05, 1.55)
    gain    = rng.uniform(0.85, 1.10)

    cos_r = float(np.cos(rot_rad))
    sin_r = float(np.sin(rot_rad))

    def transform_pt(px: float, py: float) -> tuple[float, float]:
        cx = (px - 0.5) * scale_x + shear_x * (py - 0.5)
        cy = (py - 0.5) * scale_y
        rx = cx * cos_r - cy * sin_r
        ry = cx * sin_r + cy * cos_r
        return (rx * 22.0 + 13.5 + shift_x, ry * 22.0 + 13.5 + shift_y)

    min_dist_sq = np.full((28, 28), 1e6, dtype=np.float32)
    for stroke in _DIGIT_POLYLINES[digit]:
        pts = [transform_pt(px + rng.normal(0.0, 0.015), py + rng.normal(0.0, 0.015)) for px, py in stroke]
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            vx = x1 - x0
            vy = y1 - y0
            denom = vx * vx + vy * vy + 1e-6
            t = np.clip(((_GRID_X - x0) * vx + (_GRID_Y - y0) * vy) / denom, 0.0, 1.0)
            proj_x = x0 + t * vx
            proj_y = y0 + t * vy
            dist_sq = (_GRID_X - proj_x) ** 2 + (_GRID_Y - proj_y) ** 2
            min_dist_sq = np.minimum(min_dist_sq, dist_sq)

    img = gain * np.exp(-min_dist_sq / (2.0 * sigma * sigma))
    noise = rng.normal(0.0, 0.035, size=(28, 28)).astype(np.float32)
    return np.clip(img + noise, 0.0, 1.0).astype(np.float32)


def generate_mnist28_dataset(
    n_train: int = 2000,
    n_test:  int = 400,
    seed:    int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic `[N, 1, 28, 28]` float32 train/test splits for digits 0..9."""
    rng = np.random.default_rng(seed)

    def make_split(count: int) -> tuple[np.ndarray, np.ndarray]:
        labels = np.arange(count, dtype=np.int64) % 10
        rng.shuffle(labels)
        images = np.empty((count, 1, 28, 28), dtype=np.float32)
        for idx, lbl in enumerate(labels):
            images[idx, 0] = _render_digit(int(lbl), rng)
        return images, labels

    x_train, y_train = make_split(n_train)
    x_test, y_test   = make_split(n_test)
    return x_train, y_train, x_test, y_test


# Optional Standard IDX MNIST Loader ---------------------------------------------------------------

def _read_idx_file(path: str) -> np.ndarray:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        magic, ndim = struct.unpack(">HBB", f.read(4))[0], struct.unpack(">B", b"\x00")[0]
        f.seek(0)
        zero, dtype_code, ndim = struct.unpack(">HBB", f.read(4))
        if zero != 0 or dtype_code != 0x08:
            raise ValueError(f"Unsupported IDX header in {path}.")
        dims = [struct.unpack(">I", f.read(4))[0] for _ in range(ndim)]
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(dims)


def load_idx_mnist(mnist_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load standard LeCun IDX MNIST files if the user provides `--mnist-dir`."""
    candidates = [
        ("train-images-idx3-ubyte", "train-labels-idx1-ubyte", "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"),
        ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"),
    ]
    for names in candidates:
        paths = [os.path.join(mnist_dir, name) for name in names]
        if all(os.path.exists(p) for p in paths):
            x_tr = (_read_idx_file(paths[0]).astype(np.float32) / 255.0)[:, None, :, :]
            y_tr = _read_idx_file(paths[1]).astype(np.int64)
            x_te = (_read_idx_file(paths[2]).astype(np.float32) / 255.0)[:, None, :, :]
            y_te = _read_idx_file(paths[3]).astype(np.int64)
            return x_tr, y_tr, x_te, y_te
    raise FileNotFoundError(f"Could not find IDX MNIST files under {mnist_dir}.")
