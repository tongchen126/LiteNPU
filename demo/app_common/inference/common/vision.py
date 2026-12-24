#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Backend-independent vision constants and post-processing for the inference demo.

The three compact INT8 QDQ models built in :mod:`vision_models` share the input
contract ``X = [1, 3, 64, 64]`` float32 RGB in ``[0, 1]`` and expose a single
float32 output ``Y``:

* classification: ``[1, 4]`` logits over :data:`CLASS_NAMES`
* detection:      ``[1, 8, 16, 16]`` NCHW grid head (see :func:`decode_detection`)
* segmentation:   ``[1, 4, 64, 64]`` NCHW logits over :data:`SEG_CLASSES`

This module intentionally has no ONNX / runtime backend dependency so the same
decoders can be used by the desktop, host, SBC and board-side runners.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

VISION_TASKS: tuple[str, ...] = ("classification", "detection", "segmentation")


# Model / Scene Convention Constants -----------------------------------------------------------------

MODEL_INPUT_SIZE: int = 64

CLASS_NAMES: tuple[str, ...] = (
    "empty",
    "red_defect",
    "blue_package",
    "green_bottle",
)

DETECTION_CLASSES: tuple[str, ...] = (
    "red_defect",
    "blue_package",
    "green_bottle",
)

SEG_CLASSES: tuple[str, ...] = (
    "background",
    "red_defect",
    "blue_package",
    "green_bottle",
)

# RGBA-free RGB palette matching the synthetic video convention:
# class 0 background -> black (rendered transparent by the caller),
# class 1 red_defect   -> (220, 55, 55),
# class 2 blue_package -> (55, 110, 230),
# class 3 green_bottle -> (55, 205, 95).
SEG_PALETTE: np.ndarray = np.asarray(
    (
        (0, 0, 0),
        (220, 55, 55),
        (55, 110, 230),
        (55, 205, 95),
    ),
    dtype=np.uint8,
)

DETECTION_GRID: int = 16
DETECTION_CHANNELS: int = 8

DETECTION_BOX_MIN_SIZE: float = 0.02
DETECTION_BOX_MAX_SIZE: float = 1.0


# Numeric Helpers ------------------------------------------------------------------------------------

def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax over ``axis`` (returns float64 probabilities)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    x_max = np.max(arr, axis=axis, keepdims=True)
    shifted = arr - x_max
    exp = np.exp(shifted)
    denom = np.sum(exp, axis=axis, keepdims=True)
    return exp / denom


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable element-wise sigmoid on float64 input."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    pos = arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    exp_x = np.exp(arr[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


# Classification Decoding ----------------------------------------------------------------------------

def decode_classification(output: np.ndarray) -> dict:
    """Decode ``[1, 4]`` (or flattenable ``[4]``) FP32 classification logits.

    Returns a dictionary with the top-1 ``class_id``/``label``/``confidence``
    and the full softmax ``probabilities`` list.
    """
    arr = np.asarray(output, dtype=np.float64)
    if arr.size != len(CLASS_NAMES):
        raise ValueError(
            f"decode_classification expects {len(CLASS_NAMES)} logits "
            f"(shape [1, {len(CLASS_NAMES)}] or [{len(CLASS_NAMES)}]), got shape {arr.shape}."
        )
    logits = arr.reshape(len(CLASS_NAMES))
    if not np.all(np.isfinite(logits)):
        raise ValueError(f"decode_classification received non-finite logits: {logits!r}.")
    probs = softmax(logits, axis=0)
    class_id = int(np.argmax(probs))
    return {
        "class_id": class_id,
        "label": CLASS_NAMES[class_id],
        "confidence": float(probs[class_id]),
        "probabilities": [float(p) for p in probs.reshape(-1)],
    }


# Object Detection Decoding --------------------------------------------------------------------------

def _box_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Compute IoU of two normalized ``(x0, y0, x1, y1)`` boxes."""
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    inter_w = max(0.0, ix1 - ix0)
    inter_h = max(0.0, iy1 - iy0)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def decode_detection(
    output: np.ndarray,
    *,
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
) -> list[dict]:
    """Decode a ``[1, 8, 16, 16]`` NCHW grid detection head into boxes.

    Per-cell channel contract (``G = DETECTION_GRID = 16``):

    * channel 0: objectness logit ``o`` -> ``obj_prob = sigmoid(o)``;
    * channels 1..3: class logits -> softmax over :data:`DETECTION_CLASSES`,
      the class id is ``argmax`` and ``class_prob = max`` softmax probability;
    * detection score is ``obj_prob * class_prob`` (filtered by
      ``score >= conf_threshold``);
    * channels 4, 5: cell-local centre offsets ``(ox, oy)``, **raw-clamped** to
      ``[0, 1]`` (no sigmoid), giving normalized centre
      ``cx = (gx + ox) / G`` and ``cy = (gy + oy) / G``;
    * channels 6, 7: normalized box width/height, clipped to
      ``[0.02, 1.0]``; the box is ``cx +/- w/2``, ``cy +/- h/2`` clipped to
      ``[0, 1]``.

    Non-maximum suppression is **per class** (greedy, highest score first,
    suppressing candidates of the same class with IoU > ``iou_threshold``).
    The returned list is sorted by descending score and each entry is
    ``{"box": (x0, y0, x1, y1), "label": str, "class_id": int, "score": float}``.
    """
    arr = np.asarray(output, dtype=np.float64)
    grid = DETECTION_GRID
    channels = DETECTION_CHANNELS
    if arr.size == 0:
        return []
    if arr.ndim == 3 and arr.shape == (channels, grid, grid):
        arr = arr[np.newaxis, ...]
    if arr.ndim == 4 and arr.shape[0] == 0 and arr.shape[1:] == (channels, grid, grid):
        return []
    if arr.shape != (1, channels, grid, grid):
        raise ValueError(
            f"decode_detection expects shape (1, {channels}, {grid}, {grid}) NCHW, got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("decode_detection received non-finite values in output tensor.")

    # (G, G) tensors: [gy, gx].
    obj_prob = _sigmoid(arr[0, 0])
    class_probs = softmax(arr[0, 1:4], axis=0)
    class_ids = np.argmax(class_probs, axis=0)
    class_prob = np.max(class_probs, axis=0)
    scores = obj_prob * class_prob

    ox = np.clip(arr[0, 4], 0.0, 1.0)
    oy = np.clip(arr[0, 5], 0.0, 1.0)
    w = np.clip(arr[0, 6], DETECTION_BOX_MIN_SIZE, DETECTION_BOX_MAX_SIZE)
    h = np.clip(arr[0, 7], DETECTION_BOX_MIN_SIZE, DETECTION_BOX_MAX_SIZE)

    gy_idx, gx_idx = np.meshgrid(
        np.arange(grid, dtype=np.float64),
        np.arange(grid, dtype=np.float64),
        indexing="ij",
    )
    cx = (gx_idx + ox) / float(grid)
    cy = (gy_idx + oy) / float(grid)
    x0 = np.clip(cx - w * 0.5, 0.0, 1.0)
    y0 = np.clip(cy - h * 0.5, 0.0, 1.0)
    x1 = np.clip(cx + w * 0.5, 0.0, 1.0)
    y1 = np.clip(cy + h * 0.5, 0.0, 1.0)

    candidates: list[dict] = []
    for gy in range(grid):
        for gx in range(grid):
            score = float(scores[gy, gx])
            if score < float(conf_threshold):
                continue
            cid = int(class_ids[gy, gx])
            box = (
                float(x0[gy, gx]),
                float(y0[gy, gx]),
                float(x1[gy, gx]),
                float(y1[gy, gx]),
            )
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            candidates.append(
                {
                    "box": box,
                    "label": DETECTION_CLASSES[cid],
                    "class_id": cid,
                    "score": score,
                }
            )

    if not candidates:
        return []

    # Stable descending score order; cell order breaks exact ties deterministically.
    candidates.sort(key=lambda d: (-d["score"], d["class_id"], d["box"]))

    kept: list[dict] = []
    for cls_id in range(len(DETECTION_CLASSES)):
        cls_candidates = [c for c in candidates if c["class_id"] == cls_id]
        cls_kept: list[dict] = []
        for cand in cls_candidates:
            if all(
                _box_iou(cand["box"], other["box"]) <= float(iou_threshold)
                for other in cls_kept
            ):
                cls_kept.append(cand)
        kept.extend(cls_kept)

    kept.sort(key=lambda d: (-d["score"], d["class_id"], d["box"]))
    return kept


# Semantic Segmentation Decoding ---------------------------------------------------------------------

def decode_segmentation(output: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Decode ``[1, 4, 64, 64]`` segmentation logits into an int32 class mask.

    Channel ``c`` of :data:`SEG_CLASSES` is selected by argmax. The resulting
    ``64x64`` mask is resized to ``(out_h, out_w)`` with nearest-neighbour
    sampling and returned as an ``int32`` array of shape ``[out_h, out_w]``.
    """
    arr = np.asarray(output, dtype=np.float64)
    size = MODEL_INPUT_SIZE
    n_cls = len(SEG_CLASSES)
    if arr.ndim == 3 and arr.shape == (n_cls, size, size):
        arr = arr[np.newaxis, ...]
    if arr.shape != (1, n_cls, size, size):
        raise ValueError(
            f"decode_segmentation expects shape (1, {n_cls}, {size}, {size}) NCHW, got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("decode_segmentation received non-finite values in output tensor.")
    if int(out_h) != out_h or int(out_w) != out_w or int(out_h) <= 0 or int(out_w) <= 0:
        raise ValueError(f"decode_segmentation requires positive integer output size, got ({out_h}, {out_w}).")
    out_h = int(out_h)
    out_w = int(out_w)

    mask_small = np.argmax(arr[0], axis=0).astype(np.int32)
    if out_h == size and out_w == size:
        return mask_small
    ys = np.minimum((np.arange(out_h, dtype=np.int64) * size) // out_h, size - 1)
    xs = np.minimum((np.arange(out_w, dtype=np.int64) * size) // out_w, size - 1)
    return mask_small[np.ix_(ys, xs)].astype(np.int32)


def mask_to_rgb(
    mask: np.ndarray,
    palette: Sequence[Sequence[int]] | np.ndarray = SEG_PALETTE,
) -> np.ndarray:
    """Map an integer class mask to an RGB ``uint8`` image using ``palette``."""
    pal = np.asarray(palette, dtype=np.uint8)
    if pal.ndim != 2 or pal.shape[1] != 3 or pal.shape[0] == 0:
        raise ValueError(f"mask_to_rgb palette must be [N, 3] uint8-like, got shape {pal.shape}.")
    m = np.asarray(mask)
    if not np.issubdtype(m.dtype, np.integer):
        raise ValueError(f"mask_to_rgb expects an integer mask, got dtype {m.dtype}.")
    if m.size and (int(m.min()) < 0 or int(m.max()) >= pal.shape[0]):
        raise ValueError(
            f"mask_to_rgb class indices must be in [0, {pal.shape[0] - 1}], "
            f"got range [{int(m.min())}, {int(m.max())}]."
        )
    return pal[m.astype(np.int64, copy=False)]


__all__ = [
    "VISION_TASKS",
    "MODEL_INPUT_SIZE",
    "CLASS_NAMES",
    "DETECTION_CLASSES",
    "SEG_CLASSES",
    "SEG_PALETTE",
    "DETECTION_GRID",
    "DETECTION_CHANNELS",
    "DETECTION_BOX_MIN_SIZE",
    "DETECTION_BOX_MAX_SIZE",
    "softmax",
    "decode_classification",
    "decode_detection",
    "decode_segmentation",
    "mask_to_rgb",
]
