#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Pure-NumPy RGB frame drawing and inference-overlay helpers.

All public functions return a new frame and never mutate the input array.
Text uses a compact built-in 5x7 bitmap font (ASCII letters are rendered
uppercase, digits and common punctuation are supported).
"""

from __future__ import annotations

from collections.abc import Sequence
import zlib

import numpy as np

from .video_io import resize_nearest

_GLYPH_WIDTH = 5
_GLYPH_HEIGHT = 7
_CHAR_ADVANCE = 6
_LINE_STEP = 9

_COLOR_RED = (220, 55, 55)
_COLOR_BLUE = (55, 110, 230)
_COLOR_GREEN = (55, 205, 95)
_COLOR_GRAY = (190, 190, 196)

_DEFAULT_SEG_PALETTE = (_COLOR_RED, _COLOR_BLUE, _COLOR_GREEN)
_DETECTION_PALETTE = (
    _COLOR_RED,
    _COLOR_BLUE,
    _COLOR_GREEN,
    (230, 180, 40),
    (180, 80, 220),
    (40, 200, 210),
    (240, 120, 40),
)

# Compact 5x7 bitmap font: each glyph is 7 rows of 5-bit masks (MSB = left pixel).
_FONT_5X7: dict[str, tuple[int, ...]] = {
    " ": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06),
    ",": (0x00, 0x00, 0x00, 0x00, 0x06, 0x04, 0x08),
    ":": (0x00, 0x06, 0x06, 0x00, 0x06, 0x06, 0x00),
    ";": (0x00, 0x06, 0x06, 0x00, 0x06, 0x04, 0x08),
    "-": (0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00),
    "_": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F),
    "+": (0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00),
    "/": (0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10),
    "\\": (0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01),
    "%": (0x19, 0x1A, 0x04, 0x08, 0x10, 0x0B, 0x13),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    "[": (0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E),
    "]": (0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E),
    "!": (0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04),
    "?": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04),
    "=": (0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00),
    "#": (0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A),
    "'": (0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00),
    '"': (0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00),
    "<": (0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02),
    ">": (0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08),
    "|": (0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "*": (0x00, 0x15, 0x0E, 0x1F, 0x0E, 0x15, 0x00),
    "@": (0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E),
    "&": (0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D),
    "$": (0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04),
    "^": (0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00),
    "~": (0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00),
    "`": (0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00),
    "{": (0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02),
    "}": (0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08),
}


# Frame & Primitive Helpers ------------------------------------------------------------------------

def _copy_frame(frame: np.ndarray) -> np.ndarray:
    """Return a writable contiguous RGB uint8 copy without touching the input."""
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        pass
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[:, :, :3]
    else:
        raise ValueError(
            f"Expected an HxWx3 RGB frame (or HxW / HxWx4), got shape {arr.shape}."
        )
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.array(arr, dtype=np.uint8, copy=True, order="C")


def _norm_color(color: Sequence[int]) -> tuple[int, int, int]:
    vals = list(color)
    if len(vals) < 3:
        raise ValueError(f"Color must have 3 channels, got {color!r}.")
    return tuple(max(0, min(255, int(round(float(vals[i]))))) for i in range(3))  # type: ignore[return-value]


def _fill_rect_inplace(
    out: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
) -> None:
    h, w = out.shape[:2]
    x0 = max(0, min(w, int(round(x0))))
    x1 = max(0, min(w, int(round(x1))))
    y0 = max(0, min(h, int(round(y0))))
    y1 = max(0, min(h, int(round(y1))))
    if x1 <= x0 or y1 <= y0:
        return
    out[y0:y1, x0:x1] = color


def _draw_rect_inplace(
    out: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    h, w = out.shape[:2]
    x0i, y0i, x1i, y1i = (
        int(round(x0)),
        int(round(y0)),
        int(round(x1)),
        int(round(y1)),
    )
    if x1i < x0i:
        x0i, x1i = x1i, x0i
    if y1i < y0i:
        y0i, y1i = y1i, y0i
    cx0 = max(0, min(w, x0i))
    cx1 = max(0, min(w, x1i))
    cy0 = max(0, min(h, y0i))
    cy1 = max(0, min(h, y1i))
    if cx1 <= cx0 or cy1 <= cy0:
        return
    t = max(1, int(thickness))
    # Top/bottom bands.
    _fill_rect_inplace(out, cx0, cy0, cx1, min(cy1, cy0 + t), color)
    _fill_rect_inplace(out, cx0, max(cy0, cy1 - t), cx1, cy1, color)
    # Left/right bands.
    _fill_rect_inplace(out, cx0, cy0, min(cx1, cx0 + t), cy1, color)
    _fill_rect_inplace(out, max(cx0, cx1 - t), cy0, cx1, cy1, color)


def _draw_text_inplace(
    out: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: Sequence[int] = (255, 255, 255),
    bg_color: Sequence[int] | None = None,
    scale: int = 1,
) -> None:
    s = str(text)
    if not s:
        return
    scale = int(scale)
    if scale < 1:
        raise ValueError(f"Text scale must be >= 1, got {scale}.")
    x = int(round(x))
    y = int(round(y))
    lines = s.upper().split("\n")
    max_chars = max((len(line) for line in lines), default=0)
    text_w = max(0, max_chars * _CHAR_ADVANCE * scale - scale)
    text_h = max(0, (len(lines) - 1) * _LINE_STEP * scale + _GLYPH_HEIGHT * scale)
    fg = _norm_color(color)
    if bg_color is not None:
        bg = _norm_color(bg_color)
        pad = 2 * scale
        _fill_rect_inplace(out, x - pad, y - pad, x + text_w + pad, y + text_h + pad, bg)
    for line_idx, line in enumerate(lines):
        line_y = y + line_idx * _LINE_STEP * scale
        cursor_x = x
        for ch in line:
            glyph = _FONT_5X7.get(ch, _FONT_5X7["?"])
            for row in range(_GLYPH_HEIGHT):
                bits = glyph[row]
                if bits == 0:
                    continue
                for col in range(_GLYPH_WIDTH):
                    if bits & (1 << (_GLYPH_WIDTH - 1 - col)):
                        px0 = cursor_x + col * scale
                        py0 = line_y + row * scale
                        _fill_rect_inplace(out, px0, py0, px0 + scale, py0 + scale, fg)
            cursor_x += _CHAR_ADVANCE * scale


# Public Drawing Primitives ------------------------------------------------------------------------

def draw_text(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: Sequence[int] = (255, 255, 255),
    bg_color: Sequence[int] | None = None,
    scale: int = 1,
) -> np.ndarray:
    """Draw ASCII text using the built-in 5x7 bitmap font.

    Lowercase input is rendered with the uppercase glyphs. When ``bg_color`` is
    provided, a filled padded box is drawn behind the text for readability.
    Coordinates are clipped safely against the frame bounds. Returns a copy.
    """
    out = _copy_frame(frame)
    _draw_text_inplace(out, text, x, y, color=color, bg_color=bg_color, scale=scale)
    return out


def draw_rect(
    frame: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: Sequence[int],
    thickness: int = 1,
) -> np.ndarray:
    """Draw an outlined rectangle in half-open pixel coordinates ``[x0, x1)`` x ``[y0, y1)``.

    The border extends inward by ``thickness`` pixels and is clipped to the
    frame. Returns a copy.
    """
    out = _copy_frame(frame)
    _draw_rect_inplace(out, x0, y0, x1, y1, _norm_color(color), thickness)
    return out


def resize_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Nearest-neighbor resize of an RGB frame (returns a new ``uint8`` array)."""
    rgb = _copy_frame(frame)
    return resize_nearest(rgb, int(width), int(height))


# Overlay Helpers ----------------------------------------------------------------------------------

def _detection_color(class_id: object, label: str) -> tuple[int, int, int]:
    low = label.lower()
    if "red" in low or "defect" in low:
        return _COLOR_RED
    if "blue" in low or "package" in low or "carton" in low or "box" in low:
        return _COLOR_BLUE
    if "green" in low or "bottle" in low or "pill" in low:
        return _COLOR_GREEN
    if class_id is not None:
        try:
            return _DETECTION_PALETTE[int(class_id) % len(_DETECTION_PALETTE)]
        except (TypeError, ValueError):
            pass
    if label:
        idx = zlib.crc32(label.encode("utf-8")) % len(_DETECTION_PALETTE)
        return _DETECTION_PALETTE[idx]
    return _DETECTION_PALETTE[0]


def _classification_color(class_id: object, label: str) -> tuple[int, int, int]:
    low = label.lower()
    if "red" in low or "defect" in low:
        return _COLOR_RED
    if "blue" in low or "package" in low or "carton" in low or "box" in low:
        return _COLOR_BLUE
    if "green" in low or "bottle" in low or "pill" in low:
        return _COLOR_GREEN
    try:
        cid = int(class_id)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        cid = None
    if cid is not None:
        if cid == 0:
            return _COLOR_GRAY
        if 1 <= cid <= len(_DEFAULT_SEG_PALETTE):
            return _DEFAULT_SEG_PALETTE[cid - 1]
        return _DETECTION_PALETTE[cid % len(_DETECTION_PALETTE)]
    if label:
        idx = zlib.crc32(label.encode("utf-8")) % len(_DETECTION_PALETTE)
        return _DETECTION_PALETTE[idx]
    return _COLOR_GRAY


def _contrast_text_color(bg: tuple[int, int, int]) -> tuple[int, int, int]:
    luminance = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
    return (0, 0, 0) if luminance > 130.0 else (255, 255, 255)


def overlay_classification(frame: np.ndarray, pred: dict) -> np.ndarray:
    """Return a copy of ``frame`` with a top-left classification prediction overlay."""
    out = _copy_frame(frame)
    h, w = out.shape[:2]
    pred = pred or {}
    class_id = pred.get("class_id")
    label = pred.get("label")
    if label is None:
        label = pred.get("class_name", f"class_{class_id}" if class_id is not None else "class")
    label = str(label)
    try:
        confidence = float(pred.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    conf = max(0.0, min(1.0, confidence))
    color = _classification_color(class_id, label)

    text = f"{label} {conf * 100.0:.1f}%"
    _draw_text_inplace(out, text, 4, 4, color=(255, 255, 255), bg_color=(18, 18, 22), scale=1)
    text_w = len(text.upper()) * _CHAR_ADVANCE - 1
    bar_x0 = 4
    bar_x1 = min(max(0, w - 4), max(bar_x0 + 32, bar_x0 + text_w))
    bar_y0 = 17
    bar_y1 = 23
    if w > 8 and h > 24 and bar_x1 > bar_x0:
        _fill_rect_inplace(out, bar_x0, bar_y0, bar_x1, bar_y1, (18, 18, 22))
        bar_w = bar_x1 - bar_x0 - 2
        fill_w = int(round(bar_w * conf))
        if fill_w > 0:
            _fill_rect_inplace(out, bar_x0 + 1, bar_y0 + 1, bar_x0 + 1 + fill_w, bar_y1 - 1, color)

    probabilities = pred.get("probabilities")
    if probabilities is not None:
        try:
            probs = [float(p) for p in list(probabilities)]
        except (TypeError, ValueError):
            probs = []
        max_bars = min(len(probs), 6)
        if max_bars > 0 and h > 40 and w > 32:
            bar_max_w = min(48, max(18, w // 3))
            line_h = 10
            panel_x0 = 2
            panel_x1 = min(w, panel_x0 + bar_max_w + 34)
            panel_y1 = h - 2
            panel_y0 = max(0, panel_y1 - (max_bars * line_h + 4))
            _fill_rect_inplace(out, panel_x0, panel_y0, panel_x1, panel_y1, (18, 18, 22))
            for idx in range(max_bars):
                p = max(0.0, min(1.0, probs[idx]))
                by0 = panel_y0 + 3 + idx * line_h
                if by0 + 5 > panel_y1:
                    break
                bx0 = panel_x0 + 3
                bx1 = bx0 + bar_max_w
                _fill_rect_inplace(out, bx0, by0, bx1, by0 + 5, (58, 58, 66))
                fill_w = int(round(bar_max_w * p))
                if fill_w > 0:
                    c = _classification_color(idx, "")
                    _fill_rect_inplace(out, bx0, by0, bx0 + fill_w, by0 + 5, c)
                _draw_text_inplace(
                    out,
                    f"{idx}:{p * 100.0:.0f}%",
                    bx1 + 3,
                    by0 - 1,
                    color=(235, 235, 240),
                    bg_color=None,
                    scale=1,
                )
    return out


def overlay_detection(frame: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Return a copy of ``frame`` with detection boxes and filled label tags."""
    out = _copy_frame(frame)
    h, w = out.shape[:2]
    if not detections:
        return out
    thickness = 2 if min(w, h) >= 64 else 1
    for det in detections:
        if not isinstance(det, dict):
            continue
        box = det.get("box")
        if box is None:
            continue
        try:
            vals = [float(v) for v in list(box)[:4]]
        except (TypeError, ValueError):
            continue
        if len(vals) != 4:
            continue
        nx0, ny0, nx1, ny1 = vals
        nx0, nx1 = sorted((max(0.0, min(1.0, nx0)), max(0.0, min(1.0, nx1))))
        ny0, ny1 = sorted((max(0.0, min(1.0, ny0)), max(0.0, min(1.0, ny1))))
        x0 = int(round(nx0 * w))
        y0 = int(round(ny0 * h))
        x1 = int(round(nx1 * w))
        y1 = int(round(ny1 * h))
        x0 = max(0, min(w, x0))
        y0 = max(0, min(h, y0))
        x1 = max(0, min(w, x1))
        y1 = max(0, min(h, y1))
        if x1 <= x0:
            x1 = min(w, x0 + 1)
            if x1 <= x0:
                x0 = max(0, x1 - 1)
        if y1 <= y0:
            y1 = min(h, y0 + 1)
            if y1 <= y0:
                y0 = max(0, y1 - 1)
        if x1 <= x0 or y1 <= y0:
            continue

        label = det.get("label")
        if label is None:
            label = det.get("class_name", "")
        label = str(label or "")
        try:
            score = float(det.get("score", det.get("confidence", 0.0)))
        except (TypeError, ValueError):
            score = 0.0
        color = _detection_color(det.get("class_id"), label)
        _draw_rect_inplace(out, x0, y0, x1, y1, color, thickness)

        tag_text = f"{label} {score:.2f}".strip()
        if not tag_text:
            continue
        scale = 1
        pad = 2 * scale
        text_w = len(tag_text.upper()) * _CHAR_ADVANCE * scale - scale
        text_h = _GLYPH_HEIGHT * scale
        tag_w = text_w + 2 * pad
        tag_h = text_h + 2 * pad
        tag_x0 = x0
        if tag_x0 + tag_w > w:
            tag_x0 = max(0, w - tag_w)
        tag_y0 = y0 - tag_h
        if tag_y0 < 0:
            tag_y0 = y0
        if tag_y0 + tag_h > h:
            tag_y0 = max(0, h - tag_h)
        fg = _contrast_text_color(color)
        _draw_text_inplace(
            out,
            tag_text,
            tag_x0 + pad,
            tag_y0 + pad,
            color=fg,
            bg_color=color,
            scale=scale,
        )
    return out


def _normalize_palette(
    palette: Sequence[Sequence[int]] | None,
) -> list[tuple[int, int, int]] | None:
    if palette is None:
        return None
    colors = [_norm_color(entry) for entry in palette]
    if not colors:
        raise ValueError("Segmentation palette must not be empty.")
    return colors


def _segmentation_color(
    label: int, palette: list[tuple[int, int, int]] | None
) -> tuple[int, int, int]:
    if palette is None:
        return _DEFAULT_SEG_PALETTE[(label - 1) % len(_DEFAULT_SEG_PALETTE)]
    # Support both [bg, c1, c2, ...] (leading black background) and
    # [c1, c2, ...] (foreground colors for labels 1..N) conventions.
    leading_bg = len(palette) >= 2 and all(c <= 8 for c in palette[0])
    if leading_bg:
        if label < len(palette):
            return palette[label]
        foreground = palette[1:]
        return foreground[(label - 1) % len(foreground)]
    return palette[(label - 1) % len(palette)]


def overlay_segmentation(
    frame: np.ndarray,
    mask: np.ndarray,
    palette: Sequence[Sequence[int]] | None = None,
    alpha: float = 0.45,
) -> np.ndarray:
    """Alpha-blend non-background segmentation labels onto a copy of ``frame``.

    ``mask`` is an integer ``(H, W)`` array where label ``0`` is transparent.
    With ``palette=None`` labels 1/2/3 map to red/blue/green. A supplied palette
    is interpreted as label-indexed if it starts with a black background entry,
    otherwise as foreground colors for labels ``1..N``.
    """
    out = _copy_frame(frame)
    h, w = out.shape[:2]
    arr = np.asarray(mask)
    if arr.ndim != 2 or arr.shape != (h, w):
        raise ValueError(
            f"Segmentation mask must have shape ({h}, {w}), got {arr.shape}."
        )
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Segmentation mask must have integer labels, got dtype {arr.dtype}.")
    alpha_f = float(alpha)
    if not np.isfinite(alpha_f) or alpha_f < 0.0 or alpha_f > 1.0:
        raise ValueError(f"Segmentation alpha must be in [0, 1], got {alpha}.")
    palette_colors = _normalize_palette(palette)
    if alpha_f <= 0.0:
        return out

    for label in np.unique(arr):
        label_int = int(label)
        if label_int <= 0:
            continue
        color = np.asarray(_segmentation_color(label_int, palette_colors), dtype=np.float32)
        selected = arr == label
        original = out[selected].astype(np.float32)
        blended = original * (1.0 - alpha_f) + color[None, :] * alpha_f
        out[selected] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return out


def add_header(
    frame: np.ndarray,
    text: str,
    color: Sequence[int] = (255, 255, 255),
) -> np.ndarray:
    """Return a copy of ``frame`` with a dark header bar and text drawn at the top."""
    out = _copy_frame(frame)
    h, w = out.shape[:2]
    bar_h = min(h, _GLYPH_HEIGHT + 6)
    _fill_rect_inplace(out, 0, 0, w, bar_h, (20, 20, 26))
    if text:
        _draw_text_inplace(out, str(text), 4, 3, color=color, bg_color=None, scale=1)
    return out


__all__ = [
    "add_header",
    "draw_rect",
    "draw_text",
    "overlay_classification",
    "overlay_detection",
    "overlay_segmentation",
    "resize_frame",
]
