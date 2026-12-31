#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Qwen3.5 image preprocessing, host ORT vision encoder, and 3D MRoPE helpers.

This is a pure leaf module for the single-turn ORT runner (zero sibling imports;
no dependency on `chat_common`, `llm_common`, or any runner). It implements the
validated Qwen3.5-0.8B image-input contract:

  * ``smart_resize`` (factor 32, shortest/longest-edge limits, aspect guard).
  * RGB decode/resize/normalize + merge-block patchify to
    ``pixel_values [num_patches, C*temporal*patch*patch]`` and
    ``image_grid_thw [num_images, 3]``.
  * Lazy host ORT CPU ``vision_encoder*.onnx`` wrapper (``image_features [N, H]``).
  * Chat-prompt image placeholder expansion (one ``<|image_pad|>`` per image
    expanded to ``(t*h*w)/(merge_size**2)`` tokens), 3D MRoPE ``position_ids
    [3, S]`` + ``rope_delta``, and image-feature embedding merge.

Pure helper functions (geometry, patchify, MRoPE, merge) only need numpy;
``cv2`` is imported lazily by image decode/resize and ``onnxruntime`` lazily by
the vision encoder session so importing this module stays lightweight and safe.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np


# --------------------------------------------------------------------------- #
# Qwen3.5 Vision Contract Constants                                          #
# --------------------------------------------------------------------------- #

QWEN35_IMAGE_TOKEN_ID = 248056
QWEN35_VIDEO_TOKEN_ID = 248057
QWEN35_VISION_START_TOKEN_ID = 248053
QWEN35_VISION_END_TOKEN_ID = 248054

QWEN35_PATCH_SIZE = 16
QWEN35_TEMPORAL_PATCH_SIZE = 2
QWEN35_MERGE_SIZE = 2
QWEN35_MIN_PIXELS = 65536
QWEN35_CONFIG_MAX_PIXELS = 16777216
# Safe default cap (512x512 equivalent, <= 256 visual tokens after merge).
# The effective cap is always min(requested/default, processor longest_edge).
DEFAULT_IMAGE_MAX_PIXELS = 512 * 512

QWEN35_IMAGE_MEAN = (0.5, 0.5, 0.5)
QWEN35_IMAGE_STD = (0.5, 0.5, 0.5)
QWEN35_RESCALE_FACTOR = 1.0 / 255.0


# --------------------------------------------------------------------------- #
# Vision Processor / Preprocessor Configuration                              #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class VisionProcessorConfig:
    """Qwen3.5 image processor settings (from ``processor_config.json``)."""

    patch_size: int = QWEN35_PATCH_SIZE
    temporal_patch_size: int = QWEN35_TEMPORAL_PATCH_SIZE
    merge_size: int = QWEN35_MERGE_SIZE
    min_pixels: int = QWEN35_MIN_PIXELS
    config_max_pixels: int = QWEN35_CONFIG_MAX_PIXELS
    image_mean: tuple[float, float, float] = QWEN35_IMAGE_MEAN
    image_std: tuple[float, float, float] = QWEN35_IMAGE_STD
    rescale_factor: float = QWEN35_RESCALE_FACTOR

    def __post_init__(self) -> None:
        if int(self.patch_size) <= 0:
            raise ValueError(f"patch_size must be positive, got {self.patch_size}.")
        if int(self.temporal_patch_size) <= 0:
            raise ValueError(
                f"temporal_patch_size must be positive, got {self.temporal_patch_size}."
            )
        if int(self.merge_size) <= 0:
            raise ValueError(f"merge_size must be positive, got {self.merge_size}.")
        if int(self.min_pixels) <= 0:
            raise ValueError(f"min_pixels must be positive, got {self.min_pixels}.")
        if int(self.config_max_pixels) < int(self.min_pixels):
            raise ValueError(
                f"config max_pixels={self.config_max_pixels} must be >= "
                f"min_pixels={self.min_pixels}."
            )
        if len(tuple(self.image_mean)) != 3 or len(tuple(self.image_std)) != 3:
            raise ValueError("image_mean/image_std must have exactly 3 channels.")
        if any(float(v) == 0.0 for v in self.image_std):
            raise ValueError("image_std entries must be non-zero.")
        if float(self.rescale_factor) <= 0.0:
            raise ValueError("rescale_factor must be positive.")

    @property
    def spatial_factor(self) -> int:
        return int(self.patch_size) * int(self.merge_size)

    @property
    def patch_dim(self) -> int:
        return 3 * int(self.temporal_patch_size) * int(self.patch_size) * int(self.patch_size)

    def effective_max_pixels(self, requested: int | None = None) -> int:
        """Return the pixel cap used for resize, bounded by processor config.

        ``requested=None`` uses ``min(config longest_edge, DEFAULT_IMAGE_MAX_PIXELS)``
        so 1080p photos cannot explode into thousands of visual tokens. An explicit
        request is capped to ``config_max_pixels`` and rejected if below the
        processor's ``min_pixels`` (which would otherwise force upscaling).
        """
        config_max = int(self.config_max_pixels)
        min_px = int(self.min_pixels)
        if requested is None:
            return int(min(config_max, DEFAULT_IMAGE_MAX_PIXELS))
        req = int(requested)
        if req <= 0:
            raise ValueError(f"max_pixels must be positive, got {requested}.")
        cap = min(req, config_max)
        if cap < min_px:
            raise ValueError(
                f"max_pixels={req} is below the processor minimum {min_px}; "
                f"raise --image-max-pixels to at least {min_px}."
            )
        return int(cap)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> VisionProcessorConfig:
        """Parse either ``processor_config.json`` (nested) or preprocessor JSON."""
        if not isinstance(raw, Mapping):
            raise TypeError(f"processor config must be a mapping, got {type(raw).__name__}.")
        src: Mapping[str, Any] = raw
        nested = raw.get("image_processor")
        if isinstance(nested, Mapping):
            src = nested
        size = src.get("size", raw.get("size"))
        min_pixels = raw.get("min_pixels", src.get("min_pixels"))
        max_pixels = raw.get("max_pixels", src.get("max_pixels"))
        if isinstance(size, Mapping):
            if min_pixels is None:
                min_pixels = size.get("shortest_edge", size.get("min_pixels"))
            if max_pixels is None:
                max_pixels = size.get("longest_edge", size.get("max_pixels"))
        elif isinstance(size, (int, float)) and not isinstance(size, bool):
            # A square image size: derive equal pixel bounds if not set explicitly.
            px = int(size) * int(size)
            if min_pixels is None:
                min_pixels = px
            if max_pixels is None:
                max_pixels = px

        mean = src.get("image_mean", raw.get("image_mean", QWEN35_IMAGE_MEAN))
        std = src.get("image_std", raw.get("image_std", QWEN35_IMAGE_STD))
        if not isinstance(mean, (list, tuple)) or len(mean) != 3:
            raise ValueError(f"Unsupported image_mean={mean!r}.")
        if not isinstance(std, (list, tuple)) or len(std) != 3:
            raise ValueError(f"Unsupported image_std={std!r}.")
        return cls(
            patch_size=int(src.get("patch_size", raw.get("patch_size", QWEN35_PATCH_SIZE))),
            temporal_patch_size=int(
                src.get(
                    "temporal_patch_size",
                    raw.get("temporal_patch_size", QWEN35_TEMPORAL_PATCH_SIZE),
                )
            ),
            merge_size=int(src.get("merge_size", raw.get("merge_size", QWEN35_MERGE_SIZE))),
            min_pixels=int(min_pixels if min_pixels is not None else QWEN35_MIN_PIXELS),
            config_max_pixels=int(
                max_pixels if max_pixels is not None else QWEN35_CONFIG_MAX_PIXELS
            ),
            image_mean=tuple(float(x) for x in mean),  # type: ignore[arg-type]
            image_std=tuple(float(x) for x in std),  # type: ignore[arg-type]
            rescale_factor=float(
                src.get("rescale_factor", raw.get("rescale_factor", QWEN35_RESCALE_FACTOR))
            ),
        )


def _manifest_file_reference(manifest: Mapping[str, Any], key: str) -> str | None:
    raw: Any = manifest.get(key)
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        for sub_key in ("path", "file", "filename", "model", "name"):
            if raw.get(sub_key):
                raw = raw[sub_key]
                break
        else:
            return None
    text = str(raw).strip()
    return text or None


def resolve_vision_aux_file(
    bundle_dir: Path,
    manifest: Mapping[str, Any] | None,
    manifest_key: str,
    filename: str,
    *,
    explicit_path: str | Path | None = None,
) -> Path | None:
    """Resolve a vision config/template file via explicit path, manifest, or search dirs."""
    bundle_dir = Path(bundle_dir)
    manifest = manifest or {}
    if explicit_path is not None:
        p = Path(explicit_path)
        candidates = [p] if p.is_absolute() else [bundle_dir / p, p]
        for cand in candidates:
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"Vision file '{explicit_path}' was not found.")

    raw = _manifest_file_reference(manifest, manifest_key)
    if raw is not None:
        p = Path(raw)
        candidates = [p] if p.is_absolute() else [bundle_dir / p, p]
        for cand in candidates:
            if cand.is_file():
                return cand
        base = bundle_dir / p.name
        if base.is_file():
            return base
        raise FileNotFoundError(
            f"Manifest {manifest_key}='{raw}' was not found in bundle '{bundle_dir}'."
        )

    search_dirs = [
        bundle_dir,
        bundle_dir / "onnx",
        bundle_dir.parent,
        bundle_dir.parent / "onnx",
        bundle_dir.parent / "source",
        bundle_dir.parent / "source" / "onnx",
        bundle_dir.parent.parent / "source",
    ]
    seen: set[Path] = set()
    for d in search_dirs:
        if not d.is_dir():
            continue
        cand = d / filename
        if cand.is_file():
            key = cand.resolve()
            if key not in seen:
                seen.add(key)
                return cand
    return None


def load_vision_processor_config(
    bundle_dir: Path,
    manifest: Mapping[str, Any] | None = None,
    *,
    required: bool = False,
) -> VisionProcessorConfig:
    """Load and merge ``processor_config.json`` + ``preprocessor_config.json``.

    Both files are optional; when neither exists the Qwen3.5 defaults are used
    (or ``FileNotFoundError`` when ``required=True``). A manifest reference that
    points at a missing file always raises.
    """
    bundle_dir = Path(bundle_dir)
    manifest = manifest or {}
    merged: dict[str, Any] = {}
    found_paths: list[Path] = []
    for manifest_key, filename in (
        ("processor_config", "processor_config.json"),
        ("preprocessor_config", "preprocessor_config.json"),
    ):
        path = resolve_vision_aux_file(bundle_dir, manifest, manifest_key, filename)
        if path is None:
            continue
        found_paths.append(path)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Failed to parse vision config '{path}': {exc}") from exc
        if not isinstance(raw, Mapping):
            raise ValueError(f"Vision config '{path}' must contain a JSON object.")
        nested = raw.get("image_processor")
        src = nested if isinstance(nested, Mapping) else raw
        merged.update({k: v for k, v in src.items() if k in {
            "size",
            "min_pixels",
            "max_pixels",
            "patch_size",
            "temporal_patch_size",
            "merge_size",
            "image_mean",
            "image_std",
            "rescale_factor",
        }})
    if not found_paths and required:
        raise FileNotFoundError(
            f"No processor_config.json / preprocessor_config.json found for bundle '{bundle_dir}'."
        )
    return VisionProcessorConfig.from_mapping(merged) if merged else VisionProcessorConfig()


# --------------------------------------------------------------------------- #
# Image Geometry, Decode, Resize & Merge-Block Patchify                      #
# --------------------------------------------------------------------------- #

def smart_resize(
    height: int,
    width: int,
    *,
    patch_size: int = QWEN35_PATCH_SIZE,
    merge_size: int = QWEN35_MERGE_SIZE,
    min_pixels: int = QWEN35_MIN_PIXELS,
    max_pixels: int = DEFAULT_IMAGE_MAX_PIXELS,
) -> tuple[int, int]:
    """Compute Qwen3.5 ``smart_resize`` dimensions (factor = patch_size * merge_size)."""
    h = int(height)
    w = int(width)
    if h <= 0 or w <= 0:
        raise ValueError(f"Image height/width must be positive, got {height}x{width}.")
    factor = int(patch_size) * int(merge_size)
    if factor <= 0:
        raise ValueError(f"Resize factor must be positive, got {factor}.")
    if max(h, w) / min(h, w) > 200.0:
        raise ValueError(
            f"Aspect ratio {max(h, w) / min(h, w):.1f} exceeds 200 for image {width}x{height}."
        )
    m_px = int(min_pixels)
    x_px = int(max_pixels)
    if m_px <= 0 or x_px <= 0:
        raise ValueError(f"min_pixels/max_pixels must be positive, got {m_px}/{x_px}.")
    if x_px < m_px:
        raise ValueError(f"max_pixels={x_px} must be >= min_pixels={m_px}.")

    # Python round() is half-to-even, matching upstream Qwen2VL smart_resize.
    h_bar = max(factor, int(round(h / factor)) * factor)
    w_bar = max(factor, int(round(w / factor)) * factor)
    if h_bar * w_bar > x_px:
        beta = math.sqrt((h * w) / float(x_px))
        h_bar = max(factor, int(math.floor(h / beta / factor)) * factor)
        w_bar = max(factor, int(math.floor(w / beta / factor)) * factor)
    elif h_bar * w_bar < m_px:
        beta = math.sqrt(float(m_px) / (h * w))
        h_bar = max(factor, int(math.ceil(h * beta / factor)) * factor)
        w_bar = max(factor, int(math.ceil(w * beta / factor)) * factor)
    return int(h_bar), int(w_bar)


def _require_cv2() -> Any:
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Image input requires OpenCV ('opencv-python-headless' / 'cv2'); "
            "install cv2 or supply a pre-decoded RGB array."
        ) from exc
    return cv2


def load_rgb_image(path: str | Path) -> np.ndarray:
    """Decode an image file to contiguous RGB uint8 ``[H, W, 3]`` using cv2."""
    cv2 = _require_cv2()
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Image file not found: {p}")
    try:
        raw = np.fromfile(str(p), dtype=np.uint8)
    except OSError as exc:
        raise OSError(f"Failed to read image file '{p}': {exc}") from exc
    img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to decode image file '{p}'.")
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.ndim == 3 and img.shape[2] == 4:
        # Drop alpha channel (matches PIL RGB conversion semantics).
        rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    elif img.ndim == 3 and img.shape[2] == 3:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif img.ndim == 3 and img.shape[2] == 2:
        rgb = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2RGB)
    else:
        raise ValueError(f"Unsupported decoded image shape {img.shape} for '{p}'.")
    return np.ascontiguousarray(rgb)


def patchify_image(
    resized_rgb: np.ndarray,
    config: VisionProcessorConfig | None = None,
) -> tuple[np.ndarray, int, int]:
    """Normalize and patchify an RGB image already resized to valid patch grid.

    Returns ``(pixel_values [grid_h*grid_w, 1536] float32, grid_h, grid_w)`` in
    Qwen3.5 merge-block row order with per-patch order
    ``C (3) -> temporal (2, duplicated) -> patch_h (16) -> patch_w (16)``.
    """
    cfg = config or VisionProcessorConfig()
    rgb = np.asarray(resized_rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image [H, W, 3], got shape {rgb.shape}.")
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    patch = int(cfg.patch_size)
    merge = int(cfg.merge_size)
    temporal = int(cfg.temporal_patch_size)
    if h <= 0 or w <= 0 or h % patch != 0 or w % patch != 0:
        raise ValueError(
            f"Image shape {(h, w)} is not divisible by patch_size={patch}."
        )
    grid_h, grid_w = h // patch, w // patch
    if grid_h % merge != 0 or grid_w % merge != 0:
        raise ValueError(
            f"Patch grid {(grid_h, grid_w)} is not divisible by merge_size={merge}."
        )
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    mean = np.asarray(cfg.image_mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(cfg.image_std, dtype=np.float32).reshape(1, 1, 3)
    x = rgb.astype(np.float32) * np.float32(cfg.rescale_factor)
    x = (x - mean) / std
    # [H, W, C] -> [C, H, W] -> split grid/merge axes.
    x = np.ascontiguousarray(x.transpose(2, 0, 1))
    x = x.reshape(3, grid_h // merge, merge, patch, grid_w // merge, merge, patch)
    # [block_h, block_w, merge_h, merge_w, C, patch_h, patch_w]
    patches = x.transpose(1, 4, 2, 5, 0, 3, 6)
    # Insert temporal axis after C, then duplicate the single image frame.
    patches = np.repeat(patches[:, :, :, :, :, None, :, :], temporal, axis=5)
    pixel_values = np.ascontiguousarray(
        patches.reshape(grid_h * grid_w, cfg.patch_dim), dtype=np.float32
    )
    return pixel_values, int(grid_h), int(grid_w)


@dataclass(frozen=True)
class PreprocessedImage:
    """One preprocessed image ready for the vision encoder."""

    pixel_values: np.ndarray
    image_grid_thw: np.ndarray
    orig_height: int
    orig_width: int
    resized_height: int
    resized_width: int
    grid_h: int
    grid_w: int
    visual_tokens: int
    max_pixels_used: int
    source_path: str | None = None


def preprocess_rgb_array(
    rgb: np.ndarray,
    *,
    config: VisionProcessorConfig | None = None,
    max_pixels: int | None = None,
    source_path: str | None = None,
) -> PreprocessedImage:
    """Run smart_resize + bicubic resize + normalize + patchify on RGB uint8."""
    cfg = config or VisionProcessorConfig()
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image [H, W, 3], got shape {arr.shape}.")
    orig_h, orig_w = int(arr.shape[0]), int(arr.shape[1])
    cap = cfg.effective_max_pixels(max_pixels)
    resized_h, resized_w = smart_resize(
        orig_h,
        orig_w,
        patch_size=cfg.patch_size,
        merge_size=cfg.merge_size,
        min_pixels=cfg.min_pixels,
        max_pixels=cap,
    )
    cv2 = _require_cv2()
    resized = cv2.resize(
        arr, (resized_w, resized_h), interpolation=cv2.INTER_CUBIC
    )
    pixel_values, grid_h, grid_w = patchify_image(resized, cfg)
    grid = np.array([[1, grid_h, grid_w]], dtype=np.int64)
    merge_area = int(cfg.merge_size) * int(cfg.merge_size)
    total_patches = int(grid_h * grid_w)
    if total_patches % merge_area != 0:
        raise RuntimeError(
            f"Patch grid {grid_h}x{grid_w} is not divisible by merge area {merge_area}."
        )
    visual_tokens = total_patches // merge_area
    return PreprocessedImage(
        pixel_values=pixel_values,
        image_grid_thw=grid,
        orig_height=orig_h,
        orig_width=orig_w,
        resized_height=resized_h,
        resized_width=resized_w,
        grid_h=int(grid_h),
        grid_w=int(grid_w),
        visual_tokens=int(visual_tokens),
        max_pixels_used=int(cap),
        source_path=source_path,
    )


def preprocess_image(
    path: str | Path,
    *,
    config: VisionProcessorConfig | None = None,
    max_pixels: int | None = None,
) -> PreprocessedImage:
    """Decode an image path (RGB via cv2) and preprocess it for Qwen3.5."""
    rgb = load_rgb_image(path)
    return preprocess_rgb_array(
        rgb, config=config, max_pixels=max_pixels, source_path=str(path)
    )


# --------------------------------------------------------------------------- #
# Host ORT CPU Vision Encoder Wrapper                                        #
# --------------------------------------------------------------------------- #

def resolve_vision_encoder_model_path(
    bundle_dir: Path,
    manifest: Mapping[str, Any] | None = None,
    *,
    explicit_path: str | Path | None = None,
) -> Path:
    """Resolve ``vision_encoder*.onnx`` via manifest key, bundle, or source dirs."""
    bundle_dir = Path(bundle_dir)
    manifest = manifest or {}

    def _resolve_explicit(raw: Any) -> Path | None:
        raw_s = _manifest_file_reference({"value": raw}, "value")
        if raw_s is None:
            return None
        p = Path(raw_s)
        candidates = [p] if p.is_absolute() else [bundle_dir / p, p]
        for cand in candidates[:1]:
            if cand.is_file():
                return cand
        if p.is_absolute() and p.is_file():
            return p
        base = bundle_dir / p.name
        if base.is_file():
            return base
        # Non-absolute path from CWD (e.g. test fixture root).
        if not p.is_absolute() and p.is_file():
            return p
        return None

    if explicit_path is not None:
        resolved = _resolve_explicit(str(explicit_path))
        if resolved is not None:
            return resolved
        raise FileNotFoundError(f"Vision encoder model '{explicit_path}' was not found.")

    containers: list[Mapping[str, Any]] = [manifest]
    for key in ("artifacts", "files", "models", "extra_models"):
        sub = manifest.get(key)
        if isinstance(sub, Mapping):
            containers.append(sub)
    for cont in containers:
        for key in (
            "vision_encoder_model",
            "vision_encoder",
            "vision_model",
            "vision_encoder_path",
        ):
            raw = cont.get(key)
            if not raw:
                continue
            raw_s = _manifest_file_reference(cont, key)
            if raw_s is None:
                continue
            resolved = _resolve_explicit(raw_s)
            if resolved is not None:
                return resolved
            raise FileNotFoundError(
                f"Manifest {key}='{raw_s}' was not found in bundle '{bundle_dir}'."
            )

    search_dirs = [
        bundle_dir,
        bundle_dir / "onnx",
        bundle_dir.parent / "onnx",
        bundle_dir.parent / "source" / "onnx",
        bundle_dir.parent.parent / "source" / "onnx",
    ]
    candidates: list[Path] = []
    seen: set[Path] = set()
    for d in search_dirs:
        if not d.is_dir():
            continue
        for pattern in ("vision_encoder*.onnx", "vision_model*.onnx"):
            for hit in sorted(d.glob(pattern)):
                if not hit.is_file():
                    continue
                key = hit.resolve()
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(hit)
    if not candidates:
        raise FileNotFoundError(
            f"Bundle '{bundle_dir}' has no vision encoder ONNX sidecar. Place "
            f"vision_encoder*.onnx (+ .onnx_data) in the bundle or set "
            f"manifest['vision_encoder_model']."
        )
    stem_low = str(manifest.get("source_onnx_name", "")).lower()
    for tag in ("q4f16", "fp16", "q4", "int8", "q8", "f32"):
        if tag in stem_low:
            for hit in candidates:
                if tag in hit.name.lower():
                    return hit
            break
    for tag in ("q4f16", "fp16", "q4", "quantized", "f32"):
        for hit in candidates:
            if tag in hit.name.lower():
                return hit
    return candidates[0]


class Qwen35VisionEncoder:
    """Lazy host CPU `onnxruntime` wrapper for the Qwen3.5 vision encoder."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        intra_op_num_threads: int | None = None,
        log_severity_level: int = 3,
        expected_hidden_size: int | None = None,
        spatial_merge_size: int = QWEN35_MERGE_SIZE,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Vision encoder model not found: {self.model_path}")
        self.intra_op_num_threads = (
            int(intra_op_num_threads)
            if intra_op_num_threads is not None
            else min(4, os.cpu_count() or 1)
        )
        self.log_severity_level = int(log_severity_level)
        self.expected_hidden_size = (
            int(expected_hidden_size) if expected_hidden_size else None
        )
        self.spatial_merge_size = int(spatial_merge_size)
        self._sess: Any | None = None
        self.input_names: tuple[str, ...] = ()
        self.output_name: str = "image_features"
        self.load_s: float = 0.0
        self.last_run_s: float = 0.0

    @property
    def session(self) -> Any | None:
        return self._sess

    def _ensure_session(self) -> Any:
        if self._sess is not None:
            return self._sess
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "Vision encoder requires 'onnxruntime'; install onnxruntime."
            ) from exc
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = max(1, int(self.intra_op_num_threads))
        so.inter_op_num_threads = 1
        so.log_severity_level = int(self.log_severity_level)
        t0 = time.monotonic()
        try:
            sess = ort.InferenceSession(
                str(self.model_path),
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load vision encoder '{self.model_path}': {exc}"
            ) from exc
        self.load_s = time.monotonic() - t0
        input_names = tuple(str(i.name) for i in sess.get_inputs())
        missing = {"pixel_values", "image_grid_thw"} - set(input_names)
        if missing:
            raise RuntimeError(
                f"Vision encoder '{self.model_path}' is missing required input(s) "
                f"{sorted(missing)} (found {list(input_names)})."
            )
        output_names = [str(o.name) for o in sess.get_outputs()]
        if "image_features" not in output_names:
            raise RuntimeError(
                f"Vision encoder '{self.model_path}' is missing 'image_features' "
                f"output (found {output_names})."
            )
        self._sess = sess
        self.input_names = input_names
        self.output_name = "image_features"
        return sess

    def close(self) -> None:
        self._sess = None

    def encode(
        self,
        pixel_values: np.ndarray,
        image_grid_thw: np.ndarray,
    ) -> np.ndarray:
        """Run vision encoder on packed patches + grids; return ``[N, H]`` float32."""
        sess = self._ensure_session()
        pv = np.ascontiguousarray(np.asarray(pixel_values, dtype=np.float32))
        if pv.ndim != 2:
            raise ValueError(
                f"pixel_values must be rank-2 [num_patches, dim], got shape {pv.shape}."
            )
        grids = np.asarray(image_grid_thw, dtype=np.int64)
        if grids.ndim == 1 and grids.size == 3:
            grids = grids.reshape(1, 3)
        if grids.ndim != 2 or grids.shape[1] != 3:
            raise ValueError(
                f"image_grid_thw must have shape [num_images, 3], got {grids.shape}."
            )
        if grids.shape[0] == 0:
            raise ValueError("image_grid_thw must contain at least one image row.")
        if not np.all(grids > 0):
            raise ValueError(f"image_grid_thw entries must be positive, got {grids.tolist()}.")
        merge = int(self.spatial_merge_size)
        merge_area = merge * merge
        total_patches = 0
        expected_rows = 0
        for row in grids:
            t, h, w = (int(row[0]), int(row[1]), int(row[2]))
            if h % merge != 0 or w % merge != 0:
                raise ValueError(
                    f"image_grid_thw row {row.tolist()} has h/w not divisible by "
                    f"spatial_merge_size={merge}."
                )
            if (t * h * w) % merge_area != 0:
                raise ValueError(
                    f"image_grid_thw row {row.tolist()} patch count is not divisible by "
                    f"{merge_area}."
                )
            total_patches += t * h * w
            expected_rows += (t * h * w) // merge_area
        if int(pv.shape[0]) != int(total_patches):
            raise ValueError(
                f"pixel_values has {pv.shape[0]} rows but image_grid_thw expects "
                f"{total_patches} patches."
            )
        t0 = time.monotonic()
        out = sess.run(
            [self.output_name],
            {"pixel_values": pv, "image_grid_thw": np.ascontiguousarray(grids)},
        )[0]
        self.last_run_s = time.monotonic() - t0
        arr = np.asarray(out)
        if arr.ndim != 2 or int(arr.shape[0]) != int(expected_rows):
            raise RuntimeError(
                f"Vision encoder produced shape {arr.shape}; expected "
                f"[{expected_rows}, hidden]."
            )
        if self.expected_hidden_size is not None and int(arr.shape[1]) != int(
            self.expected_hidden_size
        ):
            raise RuntimeError(
                f"Vision encoder produced hidden dim {arr.shape[1]}; expected "
                f"{self.expected_hidden_size}."
            )
        arr = np.ascontiguousarray(arr.astype(np.float32, copy=False))
        if not np.isfinite(arr).all():
            raise RuntimeError("Vision encoder produced non-finite image features.")
        return arr


def encode_preprocessed_images(
    encoder: Qwen35VisionEncoder,
    preprocessed: Sequence[PreprocessedImage],
) -> list[np.ndarray]:
    """Pack multiple preprocessed images into one encoder call; return per-image slices."""
    if not preprocessed:
        return []
    pv = np.concatenate([p.pixel_values for p in preprocessed], axis=0)
    grids = np.concatenate([p.image_grid_thw for p in preprocessed], axis=0)
    feats = encoder.encode(pv, grids)
    out: list[np.ndarray] = []
    cursor = 0
    for p in preprocessed:
        n = int(p.visual_tokens)
        if cursor + n > int(feats.shape[0]):
            raise RuntimeError(
                f"Vision encoder output rows {feats.shape[0]} < expected "
                f"{sum(x.visual_tokens for x in preprocessed)}."
            )
        out.append(np.ascontiguousarray(feats[cursor : cursor + n]))
        cursor += n
    if cursor != int(feats.shape[0]):
        raise RuntimeError(
            f"Vision encoder output rows {feats.shape[0]} != expected {cursor}."
        )
    return out


# --------------------------------------------------------------------------- #
# Token Expansion, 3D MRoPE Positions & Embedding Merge                      #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class VisionTokenIds:
    """Special token IDs required for image prompt expansion/MRoPE."""

    image_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int


def vision_token_ids_from_llm_config(llm_config: Mapping[str, Any]) -> VisionTokenIds:
    """Read vision special token IDs from manifest ``llm_config``; error if absent."""
    if not isinstance(llm_config, Mapping):
        raise TypeError("llm_config must be a mapping.")
    missing = [
        key
        for key in ("image_token_id", "vision_start_token_id", "vision_end_token_id")
        if llm_config.get(key) is None
    ]
    if missing:
        raise ValueError(
            f"Model manifest llm_config is missing vision token id(s) {missing}; "
            f"image input requires Qwen3.5 multimodal config metadata."
        )
    return VisionTokenIds(
        image_token_id=int(llm_config["image_token_id"]),
        vision_start_token_id=int(llm_config["vision_start_token_id"]),
        vision_end_token_id=int(llm_config["vision_end_token_id"]),
    )


@dataclass(frozen=True)
class ExpandedPrompt:
    """Tokenized prompt after per-image ``<|image_pad|>`` expansion."""

    input_ids: np.ndarray
    mm_token_type_ids: np.ndarray
    image_token_counts: tuple[int, ...]
    image_token_spans: tuple[tuple[int, int], ...]
    base_token_count: int

    @property
    def num_image_tokens(self) -> int:
        return int(sum(self.image_token_counts))

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[0])


def _normalize_grids(image_grid_thw: Any) -> np.ndarray:
    grids = np.asarray(image_grid_thw, dtype=np.int64)
    if grids.ndim == 1 and grids.size == 3:
        grids = grids.reshape(1, 3)
    if grids.ndim != 2 or grids.shape[1] != 3:
        raise ValueError(
            f"image_grid_thw must have shape [num_images, 3], got {grids.shape}."
        )
    if not np.all(grids > 0):
        raise ValueError(f"image_grid_thw entries must be positive, got {grids.tolist()}.")
    return grids


def expand_image_placeholders(
    token_ids: Sequence[int],
    image_grid_thw: Any,
    *,
    image_token_id: int = QWEN35_IMAGE_TOKEN_ID,
    spatial_merge_size: int = QWEN35_MERGE_SIZE,
) -> ExpandedPrompt:
    """Expand one ``<|image_pad|>`` per image into ``(t*h*w)//merge^2`` image tokens."""
    ids = [int(x) for x in token_ids]
    grids = _normalize_grids(image_grid_thw)
    merge = int(spatial_merge_size)
    if merge <= 0:
        raise ValueError(f"spatial_merge_size must be positive, got {spatial_merge_size}.")
    merge_area = merge * merge
    counts: list[int] = []
    for row in grids:
        t, h, w = (int(row[0]), int(row[1]), int(row[2]))
        if h % merge != 0 or w % merge != 0:
            raise ValueError(
                f"image_grid_thw row {row.tolist()} has h/w not divisible by "
                f"spatial_merge_size={merge}."
            )
        if (t * h * w) % merge_area != 0:
            raise ValueError(
                f"image_grid_thw row {row.tolist()} patch count is not divisible by "
                f"{merge_area}."
            )
        counts.append((t * h * w) // merge_area)

    placeholder_positions = [i for i, tok in enumerate(ids) if tok == int(image_token_id)]
    if len(placeholder_positions) != int(grids.shape[0]):
        raise ValueError(
            f"Prompt contains {len(placeholder_positions)} image placeholder token(s) "
            f"(id={image_token_id}) but {int(grids.shape[0])} image(s) were provided."
        )

    out_ids: list[int] = []
    mm_types: list[int] = []
    spans: list[tuple[int, int]] = []
    grid_idx = 0
    for tok in ids:
        if tok == int(image_token_id):
            n = int(counts[grid_idx])
            start = len(out_ids)
            out_ids.extend([int(image_token_id)] * n)
            mm_types.extend([1] * n)
            spans.append((start, len(out_ids)))
            grid_idx += 1
        else:
            out_ids.append(tok)
            mm_types.append(0)
    return ExpandedPrompt(
        input_ids=np.asarray(out_ids, dtype=np.int64),
        mm_token_type_ids=np.asarray(mm_types, dtype=np.int64),
        image_token_counts=tuple(counts),
        image_token_spans=tuple(spans),
        base_token_count=len(ids),
    )


def build_mrope_position_ids(
    token_ids: Sequence[int],
    mm_token_type_ids: Sequence[int],
    image_grid_thw: Any,
    *,
    spatial_merge_size: int = QWEN35_MERGE_SIZE,
) -> tuple[np.ndarray, int]:
    """Compute Qwen3.5 3D MRoPE ``position_ids [3, S]`` and ``rope_delta``.

    Text runs increment all three axes by ``current_pos + arange(L)``. Image
    runs consume the next ``(t, h, w)`` grid and emit
    ``(current_pos + t, current_pos + h, current_pos + w)`` in
    ``(t, h_merged, w_merged)`` row-major order with ``w`` fastest, then advance
    ``current_pos`` to ``max(vision positions) + 1``. ``rope_delta`` is
    ``max(all positions) + 1 - S`` for decode positioning ``past_len + delta``.
    """
    ids_len = len(token_ids)
    mm = [int(x) for x in mm_token_type_ids]
    if ids_len != len(mm):
        raise ValueError(
            f"token_ids length {ids_len} != mm_token_type_ids length {len(mm)}."
        )
    if ids_len <= 0:
        raise ValueError("Cannot build MRoPE positions for an empty token sequence.")
    if any(x not in (0, 1) for x in mm):
        raise ValueError("mm_token_type_ids entries must be 0 (text) or 1 (image).")
    merge = int(spatial_merge_size)
    if merge <= 0:
        raise ValueError(f"spatial_merge_size must be positive, got {spatial_merge_size}.")
    grids = _normalize_grids(image_grid_thw)

    pos = np.zeros((3, ids_len), dtype=np.int64)
    cur = 0
    grid_idx = 0
    i = 0
    while i < ids_len:
        typ = mm[i]
        j = i + 1
        while j < ids_len and mm[j] == typ:
            j += 1
        run_len = j - i
        if typ == 0:
            offset = np.arange(run_len, dtype=np.int64) + int(cur)
            pos[:, i:j] = offset[None, :]
            cur += run_len
        else:
            if grid_idx >= int(grids.shape[0]):
                raise ValueError(
                    f"Image token run at [{i}:{j}] has no matching image_grid_thw row."
                )
            t, h, w = (int(x) for x in grids[grid_idx])
            grid_idx += 1
            if h % merge != 0 or w % merge != 0:
                raise ValueError(
                    f"image_grid_thw row {grids[grid_idx - 1].tolist()} has h/w not "
                    f"divisible by spatial_merge_size={merge}."
                )
            llm_t, llm_h, llm_w = t, h // merge, w // merge
            expected = llm_t * llm_h * llm_w
            if run_len != expected:
                raise ValueError(
                    f"Image token run length {run_len} does not match grid "
                    f"{grids[grid_idx - 1].tolist()} -> {expected} visual tokens."
                )
            t_idx, h_idx, w_idx = np.meshgrid(
                np.arange(llm_t, dtype=np.int64),
                np.arange(llm_h, dtype=np.int64),
                np.arange(llm_w, dtype=np.int64),
                indexing="ij",
            )
            vision_pos = np.stack([t_idx, h_idx, w_idx], axis=0).reshape(3, -1) + int(cur)
            pos[:, i:j] = vision_pos
            cur = int(vision_pos.max()) + 1
        i = j
    if grid_idx != int(grids.shape[0]):
        raise ValueError(
            f"Unused image_grid_thw rows: consumed {grid_idx} of {int(grids.shape[0])}."
        )
    max_pos = int(pos.max())
    rope_delta = max_pos + 1 - ids_len
    return pos, int(rope_delta)


def merge_image_embeddings(
    token_embeddings: np.ndarray,
    image_features: Sequence[np.ndarray] | np.ndarray,
    token_ids: Sequence[int],
    *,
    image_token_id: int = QWEN35_IMAGE_TOKEN_ID,
) -> np.ndarray:
    """Replace expanded image placeholder embedding rows with vision features.

    ``token_embeddings`` is ``[1, S, H]`` (or ``[S, H]``); ``image_features`` is
    either one concatenated ``[N_total, H]`` array or a per-image sequence whose
    rows sum to ``N_total``. Features are written sequentially into placeholder
    positions in token order and cast to the embedding dtype.
    """
    emb = np.asarray(token_embeddings)
    if emb.ndim == 2:
        emb = emb[None, :, :]
    if emb.ndim != 3 or int(emb.shape[0]) != 1:
        raise ValueError(
            f"token_embeddings must have shape [1, S, H] or [S, H], got {emb.shape}."
        )
    seq_len = int(emb.shape[1])
    hidden = int(emb.shape[2])
    ids = np.asarray([int(x) for x in token_ids], dtype=np.int64)
    if int(ids.shape[0]) != seq_len:
        raise ValueError(
            f"token_ids length {ids.shape[0]} != token_embeddings sequence length {seq_len}."
        )
    if isinstance(image_features, np.ndarray):
        feats = [image_features]
    else:
        feats = list(image_features)
    arrays: list[np.ndarray] = []
    for idx, feat in enumerate(feats):
        arr = np.asarray(feat)
        if arr.ndim != 2:
            raise ValueError(
                f"image_features[{idx}] must be rank-2 [N, H], got shape {arr.shape}."
            )
        if int(arr.shape[1]) != hidden:
            raise ValueError(
                f"image_features[{idx}] hidden dim {arr.shape[1]} != embeddings hidden "
                f"dim {hidden}."
            )
        arrays.append(arr)

    positions = np.flatnonzero(ids == int(image_token_id))
    total_rows = int(sum(arr.shape[0] for arr in arrays))
    if int(positions.shape[0]) != total_rows:
        raise ValueError(
            f"Token sequence has {int(positions.shape[0])} image placeholder rows but "
            f"image_features supply {total_rows} rows."
        )
    out = np.array(emb, copy=True)
    cursor = 0
    for arr in arrays:
        n = int(arr.shape[0])
        if n == 0:
            continue
        rows = positions[cursor : cursor + n]
        out[0, rows, :] = arr.astype(out.dtype, copy=False)
        cursor += n
    return np.ascontiguousarray(out)
