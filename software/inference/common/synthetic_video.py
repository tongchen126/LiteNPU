#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Deterministic synthetic industrial-conveyor videos for the inference demos.

Three task variants are provided:

* ``classification``: cycles four scene classes (empty belt, red defect, blue
  package, green bottle) across four roughly equal frame segments.
* ``detection``: three colored objects moving along separate conveyor lanes.
* ``segmentation``: three separated colored regions moving smoothly over the
  gray conveyor background.

All frames are ``uint8`` RGB arrays with shape ``(height, width, 3)``. The
output is fully deterministic for a given ``(task, frame_index, width, height,
num_frames, seed)`` combination.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .video_io import open_video_writer

# Fixed object palette (RGB).
COLOR_RED = (220, 55, 55)
COLOR_BLUE = (55, 110, 230)
COLOR_GREEN = (55, 205, 95)

DEFAULT_WIDTH = 128
DEFAULT_HEIGHT = 128
DEFAULT_FPS = 12
DEFAULT_NUM_FRAMES = 48
DEFAULT_SEED = 1234

SUPPORTED_TASKS = ("classification", "detection", "segmentation")

# Classification scene-class ids and semantic labels.
CLASSIFICATION_CLASSES = {
    0: "empty_conveyor",
    1: "red_defect",
    2: "blue_package",
    3: "green_bottle",
}

_STRIPE_PERIOD = 24
_STRIPE_WIDTH = 5


# Low-level drawing helpers (RGB uint8, clipped to frame bounds) -----------------------------------

def _fill_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
    h, w = img.shape[:2]
    x0 = max(0, min(w, int(x0)))
    x1 = max(0, min(w, int(x1)))
    y0 = max(0, min(h, int(y0)))
    y1 = max(0, min(h, int(y1)))
    if x1 <= x0 or y1 <= y0:
        return
    img[y0:y1, x0:x1] = color


def _fill_circle(img: np.ndarray, cx: int, cy: int, radius: int, color: tuple[int, int, int]) -> None:
    if radius < 0:
        return
    h, w = img.shape[:2]
    x0 = max(0, int(cx) - radius)
    x1 = min(w, int(cx) + radius + 1)
    y0 = max(0, int(cy) - radius)
    y1 = min(h, int(cy) + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius
    img[y0:y1, x0:x1][mask] = color


def _fill_pill(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
    """Draw a filled vertical capsule / circle (square box) with pixel-center sampling."""
    h, w = img.shape[:2]
    x0i, y0i, x1i, y1i = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    box_w = x1i - x0i
    box_h = y1i - y0i
    if box_w <= 1 or box_h <= 1:
        return
    bx0 = max(0, x0i)
    by0 = max(0, y0i)
    bx1 = min(w, x1i)
    by1 = min(h, y1i)
    if bx1 <= bx0 or by1 <= by0:
        return
    yy, xx = np.ogrid[by0:by1, bx0:bx1]
    px = xx + 0.5
    py = yy + 0.5
    if box_w <= box_h:
        radius = box_w / 2.0
        cx = x0i + box_w / 2.0
        cy_top = y0i + radius
        cy_bot = y1i - radius
        inside = (
            ((px - cx) ** 2 + (py - cy_top) ** 2 <= radius * radius)
            | ((px - cx) ** 2 + (py - cy_bot) ** 2 <= radius * radius)
            | ((np.abs(px - cx) <= radius) & (py >= cy_top) & (py <= cy_bot))
        )
    else:
        radius = box_h / 2.0
        cy = y0i + box_h / 2.0
        cx_left = x0i + radius
        cx_right = x1i - radius
        inside = (
            ((px - cx_left) ** 2 + (py - cy) ** 2 <= radius * radius)
            | ((px - cx_right) ** 2 + (py - cy) ** 2 <= radius * radius)
            | ((np.abs(py - cy) <= radius) & (px >= cx_left) & (px <= cx_right))
        )
    img[by0:by1, bx0:bx1][inside] = color


def _clamped_box(
    x0: float,
    y0: float,
    w: float,
    h: float,
    frame_w: int,
    frame_h: int,
    *,
    margin_x: int = 0,
    margin_top: int = 0,
    margin_bottom: int = 0,
) -> tuple[int, int, int, int]:
    """Clip/fit a rectangle to the available region and return ``(x0, y0, x1, y1)``."""
    margin_x = max(0, min(int(margin_x), frame_w // 2))
    margin_top = max(0, min(int(margin_top), frame_h // 2))
    margin_bottom = max(0, min(int(margin_bottom), frame_h // 2))
    avail_w = max(1, frame_w - 2 * margin_x)
    avail_h = max(1, frame_h - margin_top - margin_bottom)
    bw = max(1, min(int(round(w)), avail_w))
    bh = max(1, min(int(round(h)), avail_h))
    x0 = int(round(x0))
    y0 = int(round(y0))
    min_x0 = margin_x
    max_x0 = frame_w - margin_x - bw
    if max_x0 < min_x0:
        min_x0 = max_x0 = max(0, (frame_w - bw) // 2)
    x0 = max(min_x0, min(x0, max_x0))
    min_y0 = margin_top
    max_y0 = frame_h - margin_bottom - bh
    if max_y0 < min_y0:
        min_y0 = max_y0 = max(0, (frame_h - bh) // 2)
    y0 = max(min_y0, min(y0, max_y0))
    return x0, y0, x0 + bw, y0 + bh


# Object drawing (outline + exact palette interior) ------------------------------------------------

def _draw_red_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    _fill_rect(img, x0, y0, x1, y1, (150, 34, 34))
    _fill_rect(img, x0 + 2, y0 + 2, x1 - 2, y1 - 2, COLOR_RED)


def _draw_blue_carton(img: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    _fill_rect(img, x0, y0, x1, y1, (34, 72, 172))
    _fill_rect(img, x0 + 2, y0 + 2, x1 - 2, y1 - 2, COLOR_BLUE)
    # Packing-tape band across the middle to read as a carton/package.
    if (x1 - x0) > 10 and (y1 - y0) > 10:
        tape_y0 = (y0 + y1) // 2 - 2
        _fill_rect(img, x0 + 2, tape_y0, x1 - 2, tape_y0 + 4, (95, 150, 245))


def _draw_green_pill(img: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    _fill_pill(img, x0, y0, x1, y1, (28, 132, 62))
    if (x1 - x0) > 6 and (y1 - y0) > 6:
        _fill_pill(img, x0 + 2, y0 + 2, x1 - 2, y1 - 2, COLOR_GREEN)


# Conveyor Background ------------------------------------------------------------------------------

def _make_background(frame_index: int, width: int, height: int, seed: int) -> np.ndarray:
    """Create the deterministic gray industrial conveyor background."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = xx / max(1.0, float(width - 1))
    yn = yy / max(1.0, float(height - 1))

    rail_h = min(8, max(1, height // 8))
    # Smooth metal-gradient base (grays ~85..130 before stripes/noise).
    gray = 112.0 - 26.0 * yn + 14.0 * np.cos((xn - 0.5) * np.pi)
    frame_f = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)

    # Moving belt stripes / grooves across the central conveyor belt.
    if height > 2 * rail_h:
        phase = (xx + float(frame_index) * 2.0 + float(int(seed) % _STRIPE_PERIOD)) % _STRIPE_PERIOD
        stripe = phase < _STRIPE_WIDTH
        groove = (phase >= 11.0) & (phase < 13.0)
        delta = np.zeros((height, width), dtype=np.float32)
        belt = slice(rail_h, height - rail_h)
        delta[belt, :] = np.where(
            stripe[belt, :], 12.0, np.where(groove[belt, :], -10.0, 0.0)
        )
        delta[rail_h, :] -= 12.0
        delta[height - rail_h - 1, :] -= 8.0
        frame_f += delta[..., None]

    # Top and bottom metal rails with a bevel highlight.
    if rail_h > 0:
        frame_f[:rail_h, :, :] = (78.0 + 9.0 * xn[:rail_h, :])[..., None]
        frame_f[-rail_h:, :, :] = (74.0 + 8.0 * xn[-rail_h:, :])[..., None]
        bevel_top = min(rail_h - 1, height - 1)
        frame_f[bevel_top, :, :] = (138.0 + 6.0 * xn[bevel_top, :])[:, None]
        bevel_bottom = max(0, height - rail_h)
        frame_f[bevel_bottom, :, :] = (124.0 + 5.0 * xn[bevel_bottom, :])[:, None]
        frame_f[0, :, :] = 74.0
        frame_f[height - 1, :, :] = 74.0

    # Low-amplitude static per-pixel grain (deterministic for seed + dimensions).
    rng = np.random.default_rng(
        (int(seed) & 0xFFFFFFFF) ^ (width * 73856093) ^ (height * 19349663)
    )
    noise = rng.integers(-3, 4, size=(height, width, 1), dtype=np.int16).astype(np.float32)
    frame_f += noise
    frame = np.clip(np.rint(frame_f), 0, 255).astype(np.uint8)

    # Corner/edge conveyor bolts on the upper and lower rails.
    if rail_h >= 3 and width >= 24:
        bolt_radius = 2 if rail_h >= 6 else 1
        inner_radius = max(0, bolt_radius - 1)
        y_top = max(0, rail_h // 2 - 1)
        y_bot = min(height - 1, height - rail_h + max(0, rail_h // 2 - 1))
        margin = max(4, width // 6)
        bolt_xs = sorted({margin, width // 2, width - margin})
        for bx in bolt_xs:
            for by in (y_top, y_bot):
                _fill_circle(frame, bx, by, bolt_radius, (70, 70, 70))
                _fill_circle(frame, bx, by, inner_radius, (148, 148, 148))
    return frame


# Task Renderers -----------------------------------------------------------------------------------

def _render_classification(
    frame_index: int, width: int, height: int, num_frames: int, seed: int
) -> np.ndarray:
    frame = _make_background(frame_index, width, height, seed)
    segment = min(3, (frame_index * 4) // max(1, num_frames))
    if segment == 0:
        return frame

    seg_start = (segment * num_frames) // 4
    seg_end = ((segment + 1) * num_frames) // 4
    seg_len = max(1, seg_end - seg_start)
    local = (frame_index - seg_start) / float(max(1, seg_len - 1))
    local = max(0.0, min(1.0, local))
    angle = 2.0 * np.pi * local

    cx = width / 2.0 + np.sin(angle) * min(8.0, width * 0.06)
    cy = height / 2.0 + np.sin(2.0 * angle) * min(3.0, height * 0.025)
    rail_h = min(8, max(1, height // 8))
    margin_x = max(2, min(8, width // 16))
    margin_y = min(rail_h + 2, max(0, height // 8))

    if segment == 1:
        w, h = 30, 26
        x0, y0, x1, y1 = _clamped_box(
            cx - w / 2.0, cy - h / 2.0, w, h, width, height,
            margin_x=margin_x, margin_top=margin_y, margin_bottom=margin_y,
        )
        _draw_red_rect(frame, x0, y0, x1, y1)
    elif segment == 2:
        w, h = 30, 28
        x0, y0, x1, y1 = _clamped_box(
            cx - w / 2.0, cy - h / 2.0, w, h, width, height,
            margin_x=margin_x, margin_top=margin_y, margin_bottom=margin_y,
        )
        _draw_blue_carton(frame, x0, y0, x1, y1)
    else:
        w, h = 26, 32
        x0, y0, x1, y1 = _clamped_box(
            cx - w / 2.0, cy - h / 2.0, w, h, width, height,
            margin_x=margin_x, margin_top=margin_y, margin_bottom=margin_y,
        )
        _draw_green_pill(frame, x0, y0, x1, y1)
    return frame


def _render_detection(
    frame_index: int, width: int, height: int, num_frames: int, seed: int
) -> np.ndarray:
    frame = _make_background(frame_index, width, height, seed)
    rail_h = min(8, max(1, height // 8))
    margin_x = max(2, min(8, width // 16))
    belt_top = rail_h + 1
    belt_bottom = max(belt_top + 1, height - rail_h - 1)
    belt_h = belt_bottom - belt_top

    rng = np.random.default_rng((int(seed) & 0xFFFFFFFF) ^ 0x5A5A1234)
    # (kind, nominal width, nominal height, lane fraction, speed px/frame, bob phase)
    specs = (
        ("red", 26, 20, 0.23, 2, 0.0),
        ("blue", 24, 22, 0.52, -3, 2.0 * np.pi / 3.0),
        ("green", 24, 24, 0.79, 1, 4.0 * np.pi / 3.0),
    )
    for kind, nominal_w, nominal_h, lane_frac, speed, bob_phase in specs:
        obj_w = max(4, min(nominal_w, width - 2 * margin_x))
        obj_h = max(4, min(nominal_h, max(4, belt_h - 4)))
        travel = max(0, width - 2 * margin_x - obj_w)
        phase = int(rng.integers(0, travel + 1)) if travel > 0 else 0
        offset = (phase + frame_index * int(speed)) % (travel + 1)
        x0 = margin_x + int(offset)
        lane_center = belt_top + lane_frac * belt_h
        bob = int(round(1.5 * np.sin(2.0 * np.pi * (frame_index / max(1, num_frames)) + bob_phase)))
        y0 = int(round(lane_center + bob - obj_h / 2.0))
        bx0, by0, bx1, by1 = _clamped_box(
            x0, y0, obj_w, obj_h, width, height,
            margin_x=margin_x, margin_top=belt_top, margin_bottom=height - belt_bottom,
        )
        if kind == "red":
            _draw_red_rect(frame, bx0, by0, bx1, by1)
        elif kind == "blue":
            _draw_blue_carton(frame, bx0, by0, bx1, by1)
        else:
            _draw_green_pill(frame, bx0, by0, bx1, by1)
    return frame


def _render_segmentation(
    frame_index: int, width: int, height: int, num_frames: int, seed: int
) -> np.ndarray:
    frame = _make_background(frame_index, width, height, seed)
    rail_h = min(8, max(1, height // 8))
    margin_x = max(2, min(10, width // 16))
    margin_y = min(rail_h + 2, max(0, height // 8))
    angle = 2.0 * np.pi * (frame_index % max(1, num_frames)) / float(max(1, num_frames))

    amp_x = min(5.0, width * 0.04)
    amp_y = min(4.0, height * 0.03)

    # Red defect (rectangle) upper-left.
    red_w, red_h = 28, 24
    red_cx = width * 0.27 + np.sin(angle) * amp_x
    red_cy = height * 0.32 + np.cos(angle) * amp_y
    rx0, ry0, rx1, ry1 = _clamped_box(
        red_cx - red_w / 2.0, red_cy - red_h / 2.0, red_w, red_h, width, height,
        margin_x=margin_x, margin_top=margin_y, margin_bottom=margin_y,
    )
    _draw_red_rect(frame, rx0, ry0, rx1, ry1)

    # Blue package (carton) upper-right.
    blue_w, blue_h = 30, 28
    blue_cx = width * 0.73 + np.cos(angle) * amp_x
    blue_cy = height * 0.31 + np.sin(angle) * amp_y
    bx0, by0, bx1, by1 = _clamped_box(
        blue_cx - blue_w / 2.0, blue_cy - blue_h / 2.0, blue_w, blue_h, width, height,
        margin_x=margin_x, margin_top=margin_y, margin_bottom=margin_y,
    )
    _draw_blue_carton(frame, bx0, by0, bx1, by1)

    # Green bottle/pill region lower-center.
    green_w, green_h = 28, 28
    green_cx = width * 0.50 + np.sin(angle + np.pi / 2.0) * min(6.0, width * 0.05)
    green_cy = height * 0.72 + np.cos(angle) * amp_y
    gx0, gy0, gx1, gy1 = _clamped_box(
        green_cx - green_w / 2.0, green_cy - green_h / 2.0, green_w, green_h, width, height,
        margin_x=margin_x, margin_top=margin_y, margin_bottom=margin_y,
    )
    _draw_green_pill(frame, gx0, gy0, gx1, gy1)
    return frame


# Public API ---------------------------------------------------------------------------------------

def render_synthetic_frame(
    task: str,
    frame_index: int,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    num_frames: int = DEFAULT_NUM_FRAMES,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Render one deterministic synthetic RGB frame for ``task``.

    Args:
        task: ``"classification"``, ``"detection"``, or ``"segmentation"``.
        frame_index: Non-negative frame index.
        width: Frame width in pixels.
        height: Frame height in pixels.
        num_frames: Total frames in the clip (sets animation timing/segments).
        seed: Deterministic seed for background grain and object phases.

    Returns:
        Contiguous ``uint8`` RGB array with shape ``(height, width, 3)``.
    """
    if task not in SUPPORTED_TASKS:
        raise ValueError(
            f"Unknown synthetic video task {task!r}; expected one of {SUPPORTED_TASKS}."
        )
    width = int(width)
    height = int(height)
    num_frames = int(num_frames)
    frame_index = int(frame_index)
    seed = int(seed)
    if width <= 0 or height <= 0:
        raise ValueError(f"Frame dimensions must be positive, got {width}x{height}.")
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}.")
    if frame_index < 0:
        raise ValueError(f"frame_index must be non-negative, got {frame_index}.")
    if task == "classification":
        frame = _render_classification(frame_index, width, height, num_frames, seed)
    elif task == "detection":
        frame = _render_detection(frame_index, width, height, num_frames, seed)
    else:
        frame = _render_segmentation(frame_index, width, height, num_frames, seed)
    return np.ascontiguousarray(frame, dtype=np.uint8)


def generate_synthetic_video(
    task: str,
    output_path: str | Path,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    num_frames: int = DEFAULT_NUM_FRAMES,
    fps: float = DEFAULT_FPS,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Render a synthetic clip and write it as an uncompressed AVI file.

    Returns the ``Path`` passed in ``output_path`` (with parent directories
    created as needed).
    """
    if task not in SUPPORTED_TASKS:
        raise ValueError(
            f"Unknown synthetic video task {task!r}; expected one of {SUPPORTED_TASKS}."
        )
    width = int(width)
    height = int(height)
    num_frames = int(num_frames)
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open_video_writer(out_path, width, height, fps) as writer:
        for idx in range(num_frames):
            writer.write_frame(
                render_synthetic_frame(
                    task,
                    idx,
                    width=width,
                    height=height,
                    num_frames=num_frames,
                    seed=seed,
                )
            )
    return out_path


__all__ = [
    "CLASSIFICATION_CLASSES",
    "COLOR_BLUE",
    "COLOR_GREEN",
    "COLOR_RED",
    "DEFAULT_FPS",
    "DEFAULT_HEIGHT",
    "DEFAULT_NUM_FRAMES",
    "DEFAULT_SEED",
    "DEFAULT_WIDTH",
    "SUPPORTED_TASKS",
    "generate_synthetic_video",
    "render_synthetic_frame",
]
