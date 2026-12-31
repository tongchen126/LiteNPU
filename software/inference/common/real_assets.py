#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Real-world video asset download and conversion helpers for the inference demos.

Three real sample videos from the public Intel IoT DevKit ``sample-videos``
repository (CC BY 4.0) are downloaded, trimmed to a deterministic clip, and
converted into uncompressed 24-bit RGB AVI files under
``build/inference_demo/real_assets/videos/`` so that demo runtimes only need
the dependency-free pure-Python AVI reader in :mod:`common.video_io`:

* ``classification`` -> ``bottle-detection.mp4``
  (industrial water-bottle inspection line)
* ``detection``      -> ``store-aisle-detection.mp4``
  (retail store aisle with people, COCO/VOC-detectable objects)
* ``segmentation``   -> ``worker-zone-detection.mp4``
  (industrial warehouse workers in high-visibility vests)

Video decoding/conversion requires an optional decoder in the *preparation*
environment (OpenCV via ``pip install opencv-python-headless`` is preferred and
was used to generate the cached AVIs; an ``imageio``/``imageio-ffmpeg`` fallback
is also implemented). Once the cached AVI exists, reading it back needs only
NumPy and the built-in AVI reader; OpenCV is never imported on the cached path.

No absolute paths are hardcoded: the default asset root is
``<LITENPU_BUILD_DIR>/inference_demo/real_assets`` via
:func:`common.paths.default_work_dir`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import urllib.error
import urllib.request
from typing import Any

import numpy as np

from .paths import REPO_ROOT, default_work_dir
from .video_io import open_video_reader, open_video_writer


# Public Constants ---------------------------------------------------------------------------------

REAL_TASKS: tuple[str, ...] = ("classification", "detection", "segmentation")

RAW_VIDEOS_DIRNAME: str = "raw_videos"
VIDEOS_DIRNAME: str = "videos"
VIDEO_SIDECAR_SUFFIX: str = ".json"
REAL_VIDEO_MANIFEST_VERSION: int = 1

# Default in-repository raw-video cache path (relative to the repository root,
# no hardcoded absolute path). Functions always accept an explicit cache_dir.
RAW_VIDEOS_DIR: Path = REPO_ROOT / "build" / "inference_demo" / "real_assets" / RAW_VIDEOS_DIRNAME

_INTEL_BASE = "https://github.com/intel-iot-devkit/sample-videos/raw/master/"

# Intel IoT DevKit sample-videos (https://github.com/intel-iot-devkit/sample-videos),
# licensed CC BY 4.0 (Attribution 4.0 International).
REAL_VIDEO_URLS: dict[str, str] = {
    "classification": f"{_INTEL_BASE}bottle-detection.mp4",
    "detection": f"{_INTEL_BASE}store-aisle-detection.mp4",
    "segmentation": f"{_INTEL_BASE}worker-zone-detection.mp4",
}

REAL_VIDEO_CREDITS: dict[str, dict[str, str]] = {
    "classification": {
        "title": "Intel IoT DevKit sample-videos: bottle-detection.mp4",
        "source": "https://github.com/intel-iot-devkit/sample-videos",
        "url": REAL_VIDEO_URLS["classification"],
        "license": "CC BY 4.0 (Attribution 4.0 International)",
        "credit": (
            "Intel IoT DevKit sample-videos (bottle-detection.mp4), CC BY 4.0. "
            "Real overhead footage of water bottles on an inspection table/conveyor."
        ),
        "description": "Real industrial water-bottle inspection line.",
    },
    "detection": {
        "title": "Intel IoT DevKit sample-videos: store-aisle-detection.mp4",
        "source": "https://github.com/intel-iot-devkit/sample-videos",
        "url": REAL_VIDEO_URLS["detection"],
        "license": "CC BY 4.0 (Attribution 4.0 International)",
        "credit": (
            "Intel IoT DevKit sample-videos (store-aisle-detection.mp4), CC BY 4.0. "
            "Real retail store-aisle footage with people restocking shelves."
        ),
        "description": "Real store-aisle scene with people (VOC/COCO-detectable persons).",
    },
    "segmentation": {
        "title": "Intel IoT DevKit sample-videos: worker-zone-detection.mp4",
        "source": "https://github.com/intel-iot-devkit/sample-videos",
        "url": REAL_VIDEO_URLS["segmentation"],
        "license": "CC BY 4.0 (Attribution 4.0 International)",
        "credit": (
            "Intel IoT DevKit sample-videos (worker-zone-detection.mp4), CC BY 4.0. "
            "Real warehouse footage of workers in high-visibility safety vests."
        ),
        "description": "Real industrial warehouse worker-zone scene.",
    },
}

# Deterministic conversion recipes. All clips keep the source frame rate and are
# resized to a sensible 480x270 uncompressed AVI (~58 MB per 150-frame clip) to
# keep headless default demo runs reasonable.
REAL_VIDEO_SPECS: dict[str, dict[str, Any]] = {
    "classification": {
        "task": "classification",
        "output_filename": "classification.avi",
        "source_filename": "bottle-detection.mp4",
        "source_url": REAL_VIDEO_URLS["classification"],
        "clip_start_sec": 0.0,
        "clip_frames": 150,
        "output_width": 480,
        "output_height": 270,
        "description": "Water bottles on inspection table (ImageNet 'water bottle' clip).",
        "credit": REAL_VIDEO_CREDITS["classification"]["credit"],
    },
    "detection": {
        "task": "detection",
        "output_filename": "detection.avi",
        "source_filename": "store-aisle-detection.mp4",
        "source_url": REAL_VIDEO_URLS["detection"],
        "clip_start_sec": 27.5,
        "clip_frames": 150,
        "output_width": 480,
        "output_height": 270,
        "description": "People walking/working in a store aisle (Tiny YOLOv2 'person' clip).",
        "credit": REAL_VIDEO_CREDITS["detection"]["credit"],
    },
    "segmentation": {
        "task": "segmentation",
        "output_filename": "segmentation.avi",
        "source_filename": "worker-zone-detection.mp4",
        "source_url": REAL_VIDEO_URLS["segmentation"],
        "clip_start_sec": 13.0,
        "clip_frames": 150,
        "output_width": 480,
        "output_height": 270,
        "description": "Warehouse workers in hi-vis vests (Fast-SCNN person/worker clip).",
        "credit": REAL_VIDEO_CREDITS["segmentation"]["credit"],
    },
}

_USER_AGENT = "LiteNPU-real-assets/1.0 (+https://github.com/OpenXiangShan/LiteNPU)"


# Path Helpers -------------------------------------------------------------------------------------

def _validate_task(task: str) -> str:
    if not isinstance(task, str) or task not in REAL_VIDEO_SPECS:
        raise ValueError(
            f"Unknown real video task {task!r}; expected one of {', '.join(REAL_TASKS)}."
        )
    return task


def real_assets_dir(cache_dir: str | Path | None = None) -> Path:
    """Return the real-assets root directory (default: ``<work_dir>/real_assets``)."""
    if cache_dir is None:
        root = default_work_dir() / "real_assets"
    else:
        root = Path(cache_dir).expanduser()
        if not root.is_absolute():
            root = (Path.cwd() / root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def real_videos_dir(cache_dir: str | Path | None = None) -> Path:
    """Return the cached uncompressed-AVI video directory."""
    path = real_assets_dir(cache_dir) / VIDEOS_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def raw_videos_dir(cache_dir: str | Path | None = None) -> Path:
    """Return the raw-download video cache directory."""
    path = real_assets_dir(cache_dir) / RAW_VIDEOS_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def real_video_path(task: str, cache_dir: str | Path | None = None) -> Path:
    """Return the deterministic cached AVI path for ``task`` (no I/O)."""
    task = _validate_task(task)
    return real_videos_dir(cache_dir) / REAL_VIDEO_SPECS[task]["output_filename"]


def video_sidecar_path(task: str, cache_dir: str | Path | None = None) -> Path:
    """Return the JSON sidecar path describing the cached video clip."""
    task = _validate_task(task)
    out_path = real_video_path(task, cache_dir)
    return out_path.with_name(out_path.name + VIDEO_SIDECAR_SUFFIX)


# Download / Decode / Conversion Helpers -----------------------------------------------------------

def _download_file(url: str, dest: Path, *, timeout: float = 120.0, retries: int = 3) -> Path:
    """Download ``url`` to ``dest`` atomically (``.part`` temp + ``os.replace``)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    last_error: Exception | None = None
    for attempt in range(max(1, int(retries))):
        tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{attempt}.part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1 << 16)
            if tmp.stat().st_size <= 0:
                raise RuntimeError(f"Downloaded empty file from {url}")
            os.replace(tmp, dest)
            return dest
        except (OSError, urllib.error.URLError, RuntimeError) as exc:
            last_error = exc
            try:
                tmp.unlink()
            except OSError:
                pass
    raise RuntimeError(
        f"Failed to download real video asset {url!r} to {dest}: {last_error}"
    ) from last_error


def _numpy_resize_rgb(frame: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Bilinear resize of an RGB uint8 HxWx3 frame using only NumPy."""
    arr = np.asarray(frame, dtype=np.float32)
    in_h, in_w = int(arr.shape[0]), int(arr.shape[1])
    out_w, out_h = int(out_w), int(out_h)
    if in_h <= 0 or in_w <= 0 or out_w <= 0 or out_h <= 0:
        raise ValueError(f"Invalid resize dimensions: {in_w}x{in_h} -> {out_w}x{out_h}.")
    if (in_h, in_w) == (out_h, out_w):
        return np.ascontiguousarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8))
    y = (np.arange(out_h, dtype=np.float64) + 0.5) * (in_h / out_h) - 0.5
    x = (np.arange(out_w, dtype=np.float64) + 0.5) * (in_w / out_w) - 0.5
    y = np.clip(y, 0.0, in_h - 1)
    x = np.clip(x, 0.0, in_w - 1)
    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (y - y0).astype(np.float32)[:, None, None]
    wx = (x - x0).astype(np.float32)[None, :, None]
    top = arr[y0[:, None], x0[None, :]] * (1.0 - wx) + arr[y0[:, None], x1[None, :]] * wx
    bot = arr[y1[:, None], x0[None, :]] * (1.0 - wx) + arr[y1[:, None], x1[None, :]] * wx
    out = top * (1.0 - wy) + bot * wy
    return np.ascontiguousarray(np.clip(np.rint(out), 0, 255).astype(np.uint8))


def _decode_video_frames_cv2(
    raw_path: Path,
    *,
    start_frame: int,
    max_frames: int,
    out_w: int,
    out_h: int,
) -> tuple[list[np.ndarray], float]:
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - depends on optional env
        raise ImportError("cv2 not installed") from exc

    cap = cv2.VideoCapture(str(raw_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"OpenCV could not open downloaded video {raw_path}.")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 25.0
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))
        frames: list[np.ndarray] = []
        for _ in range(int(max_frames)):
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            interp = cv2.INTER_AREA if bgr.shape[1] > out_w and bgr.shape[0] > out_h else cv2.INTER_LINEAR
            resized = cv2.resize(bgr, (int(out_w), int(out_h)), interpolation=interp)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            frames.append(np.ascontiguousarray(rgb, dtype=np.uint8))
        return frames, fps
    finally:
        cap.release()


def _decode_video_frames_imageio(
    raw_path: Path,
    *,
    start_sec: float,
    max_frames: int,
    out_w: int,
    out_h: int,
) -> tuple[list[np.ndarray], float]:
    try:
        import imageio.v3 as iio  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("imageio not installed") from exc
    try:
        meta = iio.immeta(str(raw_path))
    except Exception:  # pragma: no cover - backend dependent
        meta = {}
    fps = float(meta.get("fps", 25.0) or 25.0) if isinstance(meta, dict) else 25.0
    if not np.isfinite(fps) or fps <= 0.0:
        fps = 25.0
    start_frame = max(0, int(round(float(start_sec) * fps)))
    frames: list[np.ndarray] = []
    try:
        iterator = iio.imiter(str(raw_path))
    except Exception as exc:
        raise RuntimeError(
            f"imageio could not decode {raw_path}: {exc}. "
            "Install an imageio ffmpeg plugin (`pip install imageio[ffmpeg]`) or "
            "`pip install opencv-python-headless`."
        ) from exc
    for idx, raw in enumerate(iterator):
        if idx < start_frame:
            continue
        if len(frames) >= int(max_frames):
            break
        arr = np.asarray(raw)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr[:, :, :3]
        else:
            raise ValueError(f"Unsupported frame shape {arr.shape} from imageio.")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        frames.append(_numpy_resize_rgb(arr, out_w, out_h))
    return frames, fps


def _decode_clip(
    raw_path: Path,
    *,
    start_sec: float,
    max_frames: int,
    out_w: int,
    out_h: int,
) -> tuple[list[np.ndarray], float, str]:
    """Decode ``max_frames`` frames starting at ``start_sec`` using an optional backend."""
    # Determine start frame with cv2 or imageio; frame index is computed from fps.
    errors: list[str] = []
    try:
        # First peek fps using cv2 if available via a lightweight open in decode helper.
        import cv2  # type: ignore[import-not-found]  # noqa: F401

        cap = cv2.VideoCapture(str(raw_path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"OpenCV could not open downloaded video {raw_path}.")
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS))
        finally:
            cap.release()
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 25.0
        start_frame = max(0, int(round(float(start_sec) * fps)))
        frames, fps = _decode_video_frames_cv2(
            raw_path,
            start_frame=start_frame,
            max_frames=max_frames,
            out_w=out_w,
            out_h=out_h,
        )
        return frames, fps, "opencv-python-headless"
    except ImportError:
        errors.append("OpenCV not installed")
    except Exception as exc:
        errors.append(f"OpenCV failed: {exc}")

    try:
        frames, fps = _decode_video_frames_imageio(
            raw_path,
            start_sec=float(start_sec),
            max_frames=max_frames,
            out_w=out_w,
            out_h=out_h,
        )
        if not frames:
            raise RuntimeError(
                f"Clip start {start_sec:.2f}s is past the end of {raw_path}."
            )
        return frames, fps, "imageio"
    except ImportError:
        errors.append("imageio not installed")
    except Exception as exc:
        errors.append(f"imageio failed: {exc}")

    raise RuntimeError(
        f"No usable video decoder for {raw_path}. Install a decoder in the asset "
        "preparation environment, e.g. `pip install opencv-python-headless` "
        f"(or `pip install imageio[ffmpeg]`). Details: {'; '.join(errors)}"
    )


def _validate_cached_video(path: Path) -> dict[str, Any] | None:
    if not path.is_file() or path.stat().st_size <= 0:
        return None
    try:
        with open_video_reader(path) as reader:
            if reader.frame_count <= 0 or reader.width <= 0 or reader.height <= 0:
                return None
            return {
                "width": int(reader.width),
                "height": int(reader.height),
                "fps": float(reader.fps),
                "frame_count": int(reader.frame_count),
                "size_bytes": int(path.stat().st_size),
            }
    except Exception:
        return None


def _write_video_sidecar(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


# Public API ---------------------------------------------------------------------------------------

def ensure_real_video(
    task: str,
    cache_dir: str | Path | None = None,
    *,
    force_download: bool = False,
) -> Path:
    """Return the cached uncompressed AVI for ``task``, converting it when needed.

    The cache location is ``<real_assets_root>/videos/<task>.avi`` where
    ``real_assets_root`` defaults to ``build/inference_demo/real_assets``.
    Downloading/decoding uses urllib + OpenCV (or imageio) only on a cache miss
    or when ``force_download=True``; cached reads need only the pure-Python AVI
    reader.
    """
    task = _validate_task(task)
    spec = REAL_VIDEO_SPECS[task]
    out_path = real_video_path(task, cache_dir)
    sidecar_path = video_sidecar_path(task, cache_dir)

    if not force_download:
        info = _validate_cached_video(out_path)
        if info is not None:
            # Refresh sidecar if older manifests are missing the stamped fields.
            if not sidecar_path.is_file():
                try:
                    _write_video_sidecar(
                        sidecar_path,
                        {
                            "schema_version": REAL_VIDEO_MANIFEST_VERSION,
                            "task": task,
                            "cache_path": str(out_path),
                            "converted_video": info,
                            **spec,
                        },
                    )
                except OSError:
                    pass
            return out_path

    raw_path = raw_videos_dir(cache_dir) / spec["source_filename"]
    if force_download and raw_path.is_file():
        try:
            raw_path.unlink()
        except OSError:
            pass
    if not raw_path.is_file():
        _download_file(str(spec["source_url"]), raw_path)

    frames, src_fps, decoder = _decode_clip(
        raw_path,
        start_sec=float(spec["clip_start_sec"]),
        max_frames=int(spec["clip_frames"]),
        out_w=int(spec["output_width"]),
        out_h=int(spec["output_height"]),
    )
    if not frames:
        raise RuntimeError(f"Decoded zero frames from {raw_path} for task {task!r}.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.stem}.{os.getpid()}.tmp.avi")
    try:
        with open_video_writer(
            tmp_path,
            int(spec["output_width"]),
            int(spec["output_height"]),
            float(src_fps),
        ) as writer:
            for frame in frames:
                writer.write_frame(frame)
        os.replace(tmp_path, out_path)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass

    info = _validate_cached_video(out_path)
    if info is None:
        raise RuntimeError(f"Converted video failed validation: {out_path}")
    payload = {
        "schema_version": REAL_VIDEO_MANIFEST_VERSION,
        "task": task,
        "cache_path": str(out_path),
        "raw_path": str(raw_path),
        "decoder": decoder,
        "source_fps": float(src_fps),
        "converted_video": info,
        **spec,
    }
    _write_video_sidecar(sidecar_path, payload)
    return out_path


def real_video_metadata(task: str, cache_dir: str | Path | None = None) -> dict[str, Any]:
    """Return metadata for the cached video of ``task`` (preparing it if needed)."""
    task = _validate_task(task)
    path = ensure_real_video(task, cache_dir)
    info = _validate_cached_video(path)
    if info is None:
        raise RuntimeError(f"Cached real video is unreadable: {path}")
    return {
        "task": task,
        "path": str(path),
        **info,
        "spec": dict(REAL_VIDEO_SPECS[task]),
        "credit": dict(REAL_VIDEO_CREDITS[task]),
    }


__all__ = [
    "RAW_VIDEOS_DIR",
    "RAW_VIDEOS_DIRNAME",
    "REAL_TASKS",
    "REAL_VIDEO_CREDITS",
    "REAL_VIDEO_MANIFEST_VERSION",
    "REAL_VIDEO_SPECS",
    "REAL_VIDEO_URLS",
    "VIDEOS_DIRNAME",
    "ensure_real_video",
    "raw_videos_dir",
    "real_assets_dir",
    "real_video_metadata",
    "real_video_path",
    "real_videos_dir",
    "video_sidecar_path",
]
