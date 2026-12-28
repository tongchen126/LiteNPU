#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Backend-agnostic vision demo framework shared by all inference backends.

Backends implement :class:`VisionBackend` (CLI flags, hardware resolution, and
model loading into :class:`OpenVisionModel`). Everything else -- CLI parsing,
real/synthetic input resolution, preprocessing, decoding, overlay rendering,
prediction tracking, headless AVI output, live GUI playback, and summary
reporting -- lives here once instead of being duplicated per backend.
"""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any

import numpy as np

from .live_gui import LiveVideoGUI
from .paths import default_work_dir
from .real_assets import ensure_real_video
from .real_models import (
    REAL_MODEL_SPECS,
    decode_real_output,
    ensure_real_model,
    overlay_real_prediction,
    preprocess_real_frame,
)
from .render import (
    overlay_classification,
    overlay_detection,
    overlay_segmentation,
)
from .synthetic_video import generate_synthetic_video
from .video_io import open_video_reader, open_video_writer, to_model_input
from .vision import (
    CLASS_NAMES,
    DETECTION_CLASSES,
    MODEL_INPUT_SIZE,
    SEG_CLASSES,
    SEG_PALETTE,
    VISION_TASKS,
    decode_classification,
    decode_detection,
    decode_segmentation,
)
from .vision_models import ensure_vision_model

# Backend contract ---------------------------------------------------------------------------------

@dataclass
class OpenVisionModel:
    """A loaded single-input/single-output vision model plus reporting metadata."""

    tag: str
    backend: str
    backend_label: str
    device: str
    model_path: Path
    display_name: str
    run: Callable[[np.ndarray], np.ndarray]
    close: Callable[[], None]
    summary_fields: Sequence[tuple[str, Any]] = ()
    result_extras: Mapping[str, Any] = field(default_factory=dict)
    run_async: Callable[[np.ndarray], Any] | None = None

    def close_model(self) -> None:
        """Release backend resources (idempotent)."""
        try:
            self.close()
        except Exception:
            pass


class VisionBackend(ABC):
    """Backend adapter interface consumed by the shared vision demo runner."""

    tag: str
    backend_name: str
    backend_label: str
    model_suffixes: tuple[str, ...] = (".onnx",)

    def add_cli_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Add backend-specific CLI flags (hardware/session options)."""

    def validate_args(self, args: argparse.Namespace) -> None:
        """Validate backend-specific CLI arguments after common validation."""

    @abstractmethod
    def resolve_hardware(self, args: argparse.Namespace) -> tuple[Path, Any]:
        """Return ``(hw_dir, hw_config)`` for the selected hardware build."""

    @abstractmethod
    def open_model(
        self,
        task: str,
        args: argparse.Namespace,
        work_dir: Path,
        input_video: Path,
        synthetic_mode: bool,
        hw_dir: Path,
        hw_config: Any,
        mode_label: str,
    ) -> OpenVisionModel:
        """Load/compile the task model and return an :class:`OpenVisionModel`."""


# CLI helpers --------------------------------------------------------------------------------------

def _async_depth_arg(raw: str) -> int:
    try:
        value = int(str(raw), 10)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            f"--async-depth must be an integer in [1, 4], got {raw!r}."
        ) from exc
    if value < 1 or value > 4:
        raise argparse.ArgumentTypeError(
            f"--async-depth must be in [1, 4], got {value}."
        )
    return value


def build_vision_parser(backend: VisionBackend, task: str) -> argparse.ArgumentParser:
    """Build the shared CLI parser for a vision task on ``backend``."""
    parser = argparse.ArgumentParser(
        description=(
            f"LiteNPU {backend.backend_label} {task} video demo. By default runs "
            "the real pretrained INT8-QDQ model on the cached real sample video; "
            "pass --synthetic for the legacy compact synthetic demo."
        )
    )
    parser.add_argument(
        "--video",
        default=None,
        help=(
            "Input video path (AVI). Omit for the cached real sample clip for the "
            "task (prepared under <work-dir>/real_assets/videos); pass 'synthetic' "
            "to select the legacy synthetic model/clip."
        ),
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help=(
            "Use the legacy compact synthetic demo model and generated conveyor "
            "clip instead of the real pretrained model/video."
        ),
    )
    parser.add_argument(
        "--execution-mode",
        "--exec-mode",
        dest="execution_mode",
        choices=("async", "sync"),
        default="async",
        help=(
            "Inference execution mode (default: async). 'async' uses each "
            "backend's native async API and pipelines up to --async-depth frames "
            "in headless mode; 'sync' uses the legacy synchronous per-frame call."
        ),
    )
    parser.add_argument(
        "--async-depth",
        type=_async_depth_arg,
        default=2,
        help=(
            "Maximum in-flight frames for the headless async pipeline (1..4, "
            "default: 2). Ignored in sync mode and GUI mode (GUI still uses the "
            "native async API per frame)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output overlay AVI path. Headless default: "
            f"<work-dir>/out/{backend.tag}_{task}_overlay.avi. With --gui, only "
            "written when explicitly provided (records the first live inference pass)."
        ),
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help=(
            "Open the live auto-playing dual-pane Tkinter GUI (original video left, "
            "live per-frame inference overlay right, continuous loop). No "
            "pre-rendering is performed before the GUI opens."
        ),
    )
    parser.add_argument(
        "--gui-auto-close-ms",
        type=int,
        default=None,
        help="Auto-close the live GUI after N milliseconds (useful for headless smoke tests).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help=(
            "Process at most N frames (headless default: all frames; with --gui "
            "caps total live frames processed, otherwise the GUI loops forever)."
        ),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help=(
            "Override the model path ("
            f"{', '.join(backend.model_suffixes)}). Default: cached real task "
            "model under <work-dir>/real_assets/models; with --synthetic: legacy "
            "<work-dir>/models. Must match the selected mode/task contract."
        ),
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.35,
        help="Detection confidence threshold (default: 0.35).",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.45,
        help="Detection NMS IoU threshold (default: 0.45).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed used when generating the synthetic video (default: 0).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Scratch/output directory (default: build/inference_demo).",
    )
    backend.add_cli_arguments(parser)
    return parser


def _validate_vision_args(
    backend: VisionBackend, args: argparse.Namespace
) -> None:
    if args.max_frames is not None and int(args.max_frames) <= 0:
        raise ValueError(f"--max-frames must be > 0, got {args.max_frames}.")
    if args.gui_auto_close_ms is not None and int(args.gui_auto_close_ms) < 0:
        raise ValueError(
            f"--gui-auto-close-ms must be >= 0, got {args.gui_auto_close_ms}."
        )
    exec_mode = str(getattr(args, "execution_mode", "async")).strip().lower()
    if exec_mode not in ("async", "sync"):
        raise ValueError(
            f"--execution-mode must be 'async' or 'sync', got {args.execution_mode!r}."
        )
    try:
        async_depth = int(getattr(args, "async_depth", 2))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"--async-depth must be an integer in [1, 4], got {getattr(args, 'async_depth', None)!r}."
        ) from exc
    if async_depth < 1 or async_depth > 4:
        raise ValueError(f"--async-depth must be in [1, 4], got {async_depth}.")
    if not math.isfinite(args.conf_threshold) or args.conf_threshold < 0.0:
        raise ValueError(
            f"--conf-threshold must be finite and >= 0, got {args.conf_threshold}."
        )
    if not math.isfinite(args.iou_threshold) or not (0.0 <= args.iou_threshold <= 1.0):
        raise ValueError(
            f"--iou-threshold must be finite and in [0, 1], got {args.iou_threshold}."
        )
    if args.video is not None and str(args.video).strip().lower() != "synthetic":
        video_path = Path(str(args.video)).expanduser()
        if not video_path.is_file():
            raise FileNotFoundError(f"Input video not found: {video_path}")
    if args.model is not None:
        model_path = Path(args.model).expanduser()
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        suffix = model_path.suffix.lower()
        if suffix not in backend.model_suffixes:
            allowed = " or ".join(backend.model_suffixes)
            raise ValueError(f"--model must be a {allowed} file, got {model_path}.")
    backend.validate_args(args)


def is_synthetic_mode(args: argparse.Namespace) -> bool:
    raw_video = None if args.video is None else str(args.video).strip()
    video_is_synthetic = raw_video is not None and raw_video.lower() == "synthetic"
    return bool(args.synthetic or video_is_synthetic)


def resolve_model_path(
    task: str,
    args: argparse.Namespace,
    work_dir: Path,
    synthetic_mode: bool,
) -> Path:
    """Resolve the source ONNX model path for the selected mode/task."""
    if args.model is not None:
        model_path = Path(args.model).expanduser().resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        return model_path
    if synthetic_mode:
        return Path(ensure_vision_model(task, work_dir / "models")).resolve()
    assets_root = work_dir / "real_assets"
    try:
        return Path(ensure_real_model(task, assets_root)).resolve()
    except Exception as exc:
        raise RuntimeError(
            f"Failed to prepare cached real model for {task} under {assets_root}: "
            f"{exc}. Run `python3 demo/app_common/inference/prepare_real_assets.py` "
            "(needs ONNX + ONNX Runtime) or pass --synthetic for the legacy demo."
        ) from exc


def resolve_input_video(
    task: str,
    args: argparse.Namespace,
    work_dir: Path,
    synthetic_mode: bool,
    tag: str,
) -> Path:
    """Resolve or generate the input AVI for the selected mode/task."""
    raw_video = None if args.video is None else str(args.video).strip()
    if synthetic_mode:
        if raw_video is not None and raw_video != "" and raw_video.lower() != "synthetic":
            video_path = Path(raw_video).expanduser().resolve()
            if not video_path.is_file():
                raise FileNotFoundError(f"Input video not found: {video_path}")
            return video_path
        video_path = work_dir / "videos" / f"{task}_synthetic.avi"
        if not video_path.is_file():
            print(f"[{tag}-{task}] generating synthetic video: {video_path}", flush=True)
            generate_synthetic_video(task, video_path, seed=int(args.seed))
        return video_path

    if raw_video is not None and raw_video != "" and raw_video.lower() != "synthetic":
        video_path = Path(raw_video).expanduser().resolve()
        if not video_path.is_file():
            raise FileNotFoundError(f"Input video not found: {video_path}")
        return video_path

    assets_root = work_dir / "real_assets"
    try:
        return Path(ensure_real_video(task, assets_root)).resolve()
    except Exception as exc:
        raise RuntimeError(
            f"Failed to prepare cached real video for {task} under {assets_root}: "
            f"{exc}. Run `python3 demo/app_common/inference/prepare_real_assets.py "
            "--videos-only` (optional decoder: pip install opencv-python-headless) "
            "or pass --synthetic for the legacy synthetic clip."
        ) from exc


def model_display_label(
    task: str,
    args: argparse.Namespace,
    model_path: Path,
    real_mode: bool,
) -> str:
    """Return a concise GUI/log model label for the selected model."""
    if args.model is None:
        if real_mode:
            return str(REAL_MODEL_SPECS[task]["display_name"])
        return f"synthetic-{task}"
    return model_path.name


# Prediction tracking ------------------------------------------------------------------------------

def _shorten(text: str, limit: int) -> str:
    text = str(text)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


class VisionTracker:
    """Accumulates task-level prediction statistics across processed frames."""

    def __init__(self, task: str, real_mode: bool) -> None:
        self.task = task
        self.real_mode = bool(real_mode)
        if real_mode:
            self.labels: tuple[str, ...] = tuple(
                str(v) for v in REAL_MODEL_SPECS[task]["labels"]
            )
        elif task == "classification":
            self.labels = tuple(CLASS_NAMES)
        elif task == "detection":
            self.labels = tuple(DETECTION_CLASSES)
        else:
            self.labels = tuple(SEG_CLASSES)
        self.last_prediction: Any = None
        self.last_info = ""
        self.total_detections = 0
        self.last_detection_count = 0
        self.detections_per_class: dict[str, int] = {}
        self.seg_classes_seen: set[int] = set()
        self.seg_last_counts: dict[str, int] = {}

    def record(self, frame_shape: tuple[int, ...], pred: Any) -> None:
        if self.task == "classification":
            self.last_prediction = pred
            label = str(pred.get("label", "class"))
            conf = float(pred.get("confidence", 0.0))
            self.last_info = f"{_shorten(label, 42)} {conf * 100.0:.1f}%"
            return
        if self.task == "detection":
            detections = list(pred or [])
            self.last_prediction = detections
            self.total_detections += len(detections)
            self.last_detection_count = len(detections)
            counts: dict[str, int] = {}
            for det in detections:
                label = str(det.get("label", ""))
                self.detections_per_class[label] = (
                    self.detections_per_class.get(label, 0) + 1
                )
                counts[label] = counts.get(label, 0) + 1
            if detections:
                parts = [
                    f"{lbl}={cnt}"
                    for lbl, cnt in sorted(
                        counts.items(), key=lambda kv: (-kv[1], kv[0])
                    )[:3]
                ]
                self.last_info = f"{len(detections)} det ({', '.join(parts)})"
            else:
                self.last_info = "0 det"
            return

        self.last_prediction = pred
        if self.real_mode and isinstance(pred, dict):
            present = list(pred.get("present", []))
            self.seg_classes_seen.update(int(entry["class_id"]) for entry in present)
            self.seg_last_counts = {
                str(entry["label"]): int(entry.get("pixels", 0))
                for entry in present
            }
            if present:
                top = present[0]
                self.last_info = (
                    f"{_shorten(str(top['label']), 32)} "
                    f"{float(top['fraction']) * 100.0:.1f}%"
                )
            else:
                self.last_info = "no classes"
            return

        mask = np.asarray(pred)
        values, counts = np.unique(mask.reshape(-1), return_counts=True)
        self.seg_classes_seen.update(int(v) for v in values)
        total = float(mask.size) if mask.size else 1.0
        self.seg_last_counts = {
            str(self.labels[int(v)]): int(c)
            for v, c in zip(values, counts)
            if 0 <= int(v) < len(self.labels)
        }
        if len(values):
            order = np.argsort(-counts)
            top_id = int(values[int(order[0])])
            fraction = float(counts[int(order[0])]) / total
            top_label = (
                str(self.labels[top_id])
                if 0 <= top_id < len(self.labels)
                else f"class_{top_id}"
            )
            self.last_info = f"{_shorten(top_label, 32)} {fraction * 100.0:.1f}%"
        else:
            self.last_info = "empty mask"


def print_task_info(tag: str, tracker: VisionTracker) -> None:
    if tracker.task == "classification":
        pred = tracker.last_prediction
        if isinstance(pred, dict):
            if tracker.real_mode:
                print(
                    f"[{tag}] last_prediction={pred['label']} "
                    f"confidence={float(pred['confidence']):.3f}",
                    flush=True,
                )
            else:
                probs = ", ".join(
                    f"{CLASS_NAMES[i]}={p:.3f}"
                    for i, p in enumerate(pred.get("probabilities", []))
                )
                print(
                    f"[{tag}] last_prediction={pred['label']} "
                    f"confidence={float(pred['confidence']):.3f} probs=[{probs}]",
                    flush=True,
                )
    elif tracker.task == "detection":
        per_class = ", ".join(
            f"{name}={count}"
            for name, count in sorted(tracker.detections_per_class.items())
            if count > 0
        )
        print(
            f"[{tag}] total_detections={tracker.total_detections} "
            f"last_frame_detections={tracker.last_detection_count} "
            f"per_class=[{per_class}]",
            flush=True,
        )
    else:
        last_desc = ", ".join(
            f"{name}={count}" for name, count in tracker.seg_last_counts.items()
        )
        seen_desc = ", ".join(
            str(tracker.labels[c])
            for c in sorted(tracker.seg_classes_seen)
            if 0 <= c < len(tracker.labels)
        )
        print(
            f"[{tag}] last_frame_mask_classes=[{last_desc}] "
            f"classes_seen=[{seen_desc}]",
            flush=True,
        )


# Inference & overlay ------------------------------------------------------------------------------

def decode_and_overlay(
    task: str,
    real_mode: bool,
    frame: np.ndarray,
    output: Any,
    meta: Any,
    tracker: VisionTracker,
    conf_threshold: float,
    iou_threshold: float,
) -> np.ndarray:
    if real_mode:
        pred = decode_real_output(
            task,
            output,
            frame.shape,
            meta,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
        overlay = overlay_real_prediction(task, frame, pred)
    elif task == "classification":
        pred = decode_classification(output)
        overlay = overlay_classification(frame, pred)
    elif task == "detection":
        pred = decode_detection(
            output,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
        overlay = overlay_detection(frame, pred)
    else:
        mask = decode_segmentation(output, int(frame.shape[0]), int(frame.shape[1]))
        pred = mask
        overlay = overlay_segmentation(frame, mask, palette=SEG_PALETTE, alpha=0.45)
    tracker.record(tuple(int(v) for v in frame.shape), pred)
    return overlay


def _preprocess_frame(
    task: str, real_mode: bool, frame: np.ndarray
) -> tuple[np.ndarray, Any]:
    if real_mode:
        return preprocess_real_frame(task, frame)
    return to_model_input(frame, MODEL_INPUT_SIZE), None


def _wait_async_handle(handle: Any, timeout: float | None = None) -> Any:
    if handle is None:
        raise RuntimeError("Async inference returned no result handle.")
    wait_fn = getattr(handle, "wait", None)
    if not callable(wait_fn):
        raise TypeError(
            "Async inference handle must expose a callable wait(timeout=None) method."
        )
    if timeout is None:
        return wait_fn()
    try:
        return wait_fn(timeout=timeout)
    except TypeError:
        return wait_fn()


def _dispose_async_handle(handle: Any) -> None:
    """Best-effort cancel/wait for a pending handle on error/unwind paths."""
    if handle is None:
        return
    cancel_fn = getattr(handle, "cancel", None)
    if callable(cancel_fn):
        try:
            cancel_fn()
        except Exception:
            pass
    wait_fn = getattr(handle, "wait", None)
    if callable(wait_fn):
        try:
            wait_fn()
        except Exception:
            pass


@dataclass
class _PendingVisionFrame:
    frame: np.ndarray
    model_input: np.ndarray
    meta: Any
    handle: Any
    submit_time: float


def _submit_async_frame(
    task: str,
    real_mode: bool,
    model: OpenVisionModel,
    frame: np.ndarray,
) -> _PendingVisionFrame:
    if model.run_async is None:
        raise RuntimeError("Backend model does not support async execution.")
    model_input, meta = _preprocess_frame(task, real_mode, frame)
    t0 = time.perf_counter()
    handle = model.run_async(model_input)
    if handle is None or not callable(getattr(handle, "wait", None)):
        raise TypeError(
            "model.run_async() must return a handle with a callable wait() method."
        )
    return _PendingVisionFrame(
        frame=frame,
        model_input=model_input,
        meta=meta,
        handle=handle,
        submit_time=t0,
    )


def _finish_async_frame(
    task: str,
    real_mode: bool,
    pending: _PendingVisionFrame,
    tracker: VisionTracker,
    conf_threshold: float,
    iou_threshold: float,
) -> tuple[np.ndarray, float]:
    output = _wait_async_handle(pending.handle)
    infer_ms = max(0.0, (time.perf_counter() - pending.submit_time) * 1000.0)
    overlay = decode_and_overlay(
        task,
        real_mode,
        pending.frame,
        output,
        pending.meta,
        tracker,
        conf_threshold,
        iou_threshold,
    )
    return overlay, infer_ms


def make_frame_processor(
    task: str,
    real_mode: bool,
    model: OpenVisionModel,
    tracker: VisionTracker,
    conf_threshold: float,
    iou_threshold: float,
    execution_mode: str = "sync",
):
    mode = str(execution_mode).strip().lower()
    if mode not in ("sync", "async"):
        raise ValueError(
            f"execution_mode must be 'sync' or 'async', got {execution_mode!r}."
        )
    use_async = mode == "async" and model.run_async is not None

    def process_frame(frame: np.ndarray) -> tuple[np.ndarray, float]:
        model_input, meta = _preprocess_frame(task, real_mode, frame)
        t0 = time.perf_counter()
        if use_async:
            handle = model.run_async(model_input)
            output = _wait_async_handle(handle)
        else:
            output = model.run(model_input)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        overlay = decode_and_overlay(
            task,
            real_mode,
            frame,
            output,
            meta,
            tracker,
            conf_threshold,
            iou_threshold,
        )
        return overlay, infer_ms

    return process_frame


# Summary formatting -------------------------------------------------------------------------------

def _summary_line(
    *,
    tag: str,
    mode_label: str,
    model: OpenVisionModel,
    fields: Sequence[tuple[str, Any]],
    exec_mode: str | None = None,
) -> str:
    parts = [
        f"[{tag}]",
        f"mode={mode_label}",
    ]
    if exec_mode is not None:
        parts.append(f"exec_mode={exec_mode}")
    parts.extend(
        [
            f"backend={model.backend}",
            f"device={model.device}",
        ]
    )
    parts.extend(f"{key}={value}" for key, value in model.summary_fields)
    parts.extend(f"{key}={value}" for key, value in fields)
    return " ".join(parts)


# Execution modes ----------------------------------------------------------------------------------

def _run_headless(
    task: str,
    args: argparse.Namespace,
    model: OpenVisionModel,
    input_video: Path,
    output_video: Path | None,
    tracker: VisionTracker,
    frame_processor,
    mode_label: str,
    execution_mode: str = "sync",
    async_depth: int = 2,
) -> dict[str, Any]:
    if output_video is None:
        raise RuntimeError("Headless vision mode requires an output video path.")
    output_video.parent.mkdir(parents=True, exist_ok=True)
    reader = None
    writer = None
    infer_times_ms: list[float] = []
    frames_processed = 0
    real_mode = mode_label != "synthetic"
    async_mode = execution_mode == "async" and model.run_async is not None
    effective_depth = max(1, int(async_depth)) if async_mode else 1
    conf_threshold = float(args.conf_threshold)
    iou_threshold = float(args.iou_threshold)
    pending_frames: deque[_PendingVisionFrame] = deque()

    try:
        reader = open_video_reader(input_video)
        width = int(reader.width)
        height = int(reader.height)
        video_fps = float(reader.fps) if float(reader.fps) > 0.0 else 12.0
        frame_count = int(reader.frame_count)
        if frame_count <= 0:
            raise RuntimeError(f"Input video has no frames: {input_video}")
        frames_to_run = (
            frame_count
            if args.max_frames is None
            else min(frame_count, int(args.max_frames))
        )
        if frames_to_run <= 0:
            raise RuntimeError(f"No frames to process for {input_video}")

        writer = open_video_writer(output_video, width, height, video_fps)
        pipeline_start = time.perf_counter()
        try:
            for idx in range(frames_to_run):
                frame = reader.read_frame(idx)
                if async_mode:
                    pending = _submit_async_frame(task, real_mode, model, frame)
                    pending_frames.append(pending)
                    if len(pending_frames) >= effective_depth:
                        done = pending_frames.popleft()
                        try:
                            overlay, infer_ms = _finish_async_frame(
                                task,
                                real_mode,
                                done,
                                tracker,
                                conf_threshold,
                                iou_threshold,
                            )
                            writer.write_frame(overlay)
                        except BaseException:
                            _dispose_async_handle(done.handle)
                            raise
                        infer_times_ms.append(float(infer_ms))
                        frames_processed += 1
                else:
                    overlay, infer_ms = frame_processor(frame)
                    writer.write_frame(overlay)
                    infer_times_ms.append(float(infer_ms))
                    frames_processed += 1
            while pending_frames:
                done = pending_frames.popleft()
                try:
                    overlay, infer_ms = _finish_async_frame(
                        task,
                        real_mode,
                        done,
                        tracker,
                        conf_threshold,
                        iou_threshold,
                    )
                    writer.write_frame(overlay)
                except BaseException:
                    _dispose_async_handle(done.handle)
                    raise
                infer_times_ms.append(float(infer_ms))
                frames_processed += 1
            elapsed_s = max(0.0, time.perf_counter() - pipeline_start)
        except BaseException:
            while pending_frames:
                _dispose_async_handle(pending_frames.popleft().handle)
            raise
    finally:
        if writer is not None:
            writer.close()
        if reader is not None:
            reader.close()

    tag = f"{model.tag}-{task}"
    if tracker.last_prediction is not None:
        print_task_info(tag, tracker)
    n = max(1, frames_processed)
    avg_infer_ms = float(sum(infer_times_ms) / n) if infer_times_ms else 0.0
    infer_fps = (1000.0 / avg_infer_ms) if avg_infer_ms > 0.0 else 0.0
    throughput_fps = (
        float(frames_processed) / elapsed_s
        if elapsed_s > 0.0 and frames_processed > 0
        else 0.0
    )
    print(
        _summary_line(
            tag=tag,
            mode_label=mode_label,
            exec_mode=execution_mode,
            model=model,
            fields=(
                ("async_depth", effective_depth),
                ("frames", frames_processed),
                ("avg_infer_ms", f"{avg_infer_ms:.2f}"),
                ("fps", f"{throughput_fps:.1f}"),
                ("infer_fps", f"{infer_fps:.1f}"),
                ("elapsed_s", f"{elapsed_s:.2f}"),
                ("model", model.model_path),
                ("output", output_video),
            ),
        ),
        flush=True,
    )
    result: dict[str, Any] = {
        "task": task,
        "mode": mode_label,
        "exec_mode": execution_mode,
        "execution_mode": execution_mode,
        "async_depth": effective_depth,
        "backend": model.backend,
        "device": model.device,
        "frames": frames_processed,
        "frames_processed": frames_processed,
        "avg_infer_ms": avg_infer_ms,
        "fps": throughput_fps,
        "infer_fps": infer_fps,
        "elapsed_s": elapsed_s,
        "last_info": tracker.last_info,
        "output": output_video,
        "model": model.model_path,
        "gui": False,
    }
    result.update(model.result_extras)
    return result


def _run_gui(
    task: str,
    args: argparse.Namespace,
    model: OpenVisionModel,
    input_video: Path,
    output_video: Path | None,
    tracker: VisionTracker,
    frame_processor,
    mode_label: str,
    execution_mode: str = "sync",
) -> dict[str, Any]:
    reader = None
    writer = None
    recorded_path: Path | None = None
    stats: dict[str, Any] = {}
    callback_error: list[BaseException] = []

    try:
        reader = open_video_reader(input_video)
        width = int(reader.width)
        height = int(reader.height)
        video_fps = float(reader.fps) if float(reader.fps) > 0.0 else 12.0
        frame_count = int(reader.frame_count)
        if frame_count <= 0:
            raise RuntimeError(f"Input video has no frames: {input_video}")

        if output_video is not None:
            output_video.parent.mkdir(parents=True, exist_ok=True)
            writer = open_video_writer(output_video, width, height, video_fps)
            recorded_path = output_video

        def gui_process_frame(frame: np.ndarray):
            try:
                overlay, infer_ms = frame_processor(frame)
            except BaseException as exc:
                callback_error.append(exc)
                raise
            return overlay, {"infer_ms": infer_ms, "info": tracker.last_info}

        info_fields = {
            "Model": model.display_name,
            "Backend": model.backend_label,
            "Device": model.device,
            "Exec": execution_mode,
            "Task": f"{task} ({mode_label})",
            "Video": (
                f"{input_video.name} ({width}x{height}, {frame_count} frames "
                f"@ {video_fps:.1f} fps)"
            ),
        }
        gui = LiveVideoGUI(
            title=(
                f"LiteNPU {task} | {model.display_name} | "
                f"{model.backend_label} | {model.device}"
            ),
            reader=reader,
            process_frame=gui_process_frame,
            fps=video_fps,
            auto_close_ms=args.gui_auto_close_ms,
            info_fields=info_fields,
            loop=True,
            auto_play=True,
            display_px=384,
            max_frames=args.max_frames,
            record_writer=writer,
            record_first_pass_only=True,
        )
        stats = gui.run()
        if callback_error:
            raise callback_error[0]
    finally:
        if writer is not None:
            writer.close()
        if reader is not None:
            reader.close()

    tag = f"{model.tag}-{task}"
    frames_processed = int(stats.get("frames_processed", 0))
    if frames_processed > 0 and tracker.last_prediction is not None:
        print_task_info(tag, tracker)
    loops_completed = int(stats.get("loops_completed", 0))
    avg_infer_ms = float(stats.get("avg_infer_ms", 0.0))
    observed_fps = float(stats.get("fps", 0.0))
    elapsed_s = float(stats.get("elapsed_s", 0.0))
    recorded_desc = str(recorded_path) if recorded_path is not None else "-"
    print(
        _summary_line(
            tag=tag,
            mode_label=mode_label,
            exec_mode=execution_mode,
            model=model,
            fields=(
                ("gui", "live"),
                ("async_depth", 1),
                ("frames_processed", frames_processed),
                ("loops_completed", loops_completed),
                ("avg_infer_ms", f"{avg_infer_ms:.2f}"),
                ("fps", f"{observed_fps:.1f}"),
                ("elapsed_s", f"{elapsed_s:.2f}"),
                ("last_info", repr(tracker.last_info)),
                ("model", model.model_path),
                ("output", recorded_desc),
            ),
        ),
        flush=True,
    )
    result: dict[str, Any] = {
        "task": task,
        "mode": mode_label,
        "exec_mode": execution_mode,
        "execution_mode": execution_mode,
        "async_depth": 1,
        "backend": model.backend,
        "device": model.device,
        "frames": frames_processed,
        "frames_processed": frames_processed,
        "loops_completed": loops_completed,
        "avg_infer_ms": avg_infer_ms,
        "fps": observed_fps,
        "elapsed_s": elapsed_s,
        "total_infer_ms": float(stats.get("total_infer_ms", 0.0)),
        "last_info": tracker.last_info,
        "output": recorded_path,
        "model": model.model_path,
        "gui": True,
    }
    result.update(model.result_extras)
    return result


def _run_vision_inference(
    backend: VisionBackend,
    task: str,
    args: argparse.Namespace,
    work_dir: Path,
    input_video: Path,
    output_video: Path | None,
    synthetic_mode: bool,
) -> dict[str, Any]:
    real_mode = not synthetic_mode
    mode_label = "synthetic" if synthetic_mode else "real"
    requested_exec_mode = str(getattr(args, "execution_mode", "async")).strip().lower()
    if requested_exec_mode not in ("async", "sync"):
        raise ValueError(
            f"--execution-mode must be 'async' or 'sync', got {requested_exec_mode!r}."
        )
    requested_depth = int(getattr(args, "async_depth", 2))
    if requested_depth < 1 or requested_depth > 4:
        raise ValueError(f"--async-depth must be in [1, 4], got {requested_depth}.")
    gui_selected = bool(getattr(args, "gui", False))
    startup_depth = (
        1 if (requested_exec_mode != "async" or gui_selected) else requested_depth
    )
    print(
        f"[{backend.tag}-{task}] execution_mode={requested_exec_mode} "
        f"async_depth={startup_depth} gui={gui_selected}",
        flush=True,
    )
    hw_dir, hw_config = backend.resolve_hardware(args)
    model = backend.open_model(
        task,
        args,
        work_dir,
        input_video,
        synthetic_mode,
        hw_dir,
        hw_config,
        mode_label,
    )
    try:
        resolved_exec_mode = requested_exec_mode
        if resolved_exec_mode == "async" and model.run_async is None:
            print(
                f"[{backend.tag}-{task}] warning: backend model does not expose "
                "run_async(); falling back to synchronous execution.",
                file=sys.stderr,
                flush=True,
            )
            resolved_exec_mode = "sync"
        effective_depth = requested_depth if resolved_exec_mode == "async" else 1
        tracker = VisionTracker(task, real_mode)
        frame_processor = make_frame_processor(
            task,
            real_mode,
            model,
            tracker,
            float(args.conf_threshold),
            float(args.iou_threshold),
            execution_mode=resolved_exec_mode,
        )
        if args.gui:
            return _run_gui(
                task,
                args,
                model,
                input_video,
                output_video,
                tracker,
                frame_processor,
                mode_label,
                execution_mode=resolved_exec_mode,
            )
        return _run_headless(
            task,
            args,
            model,
            input_video,
            output_video,
            tracker,
            frame_processor,
            mode_label,
            execution_mode=resolved_exec_mode,
            async_depth=effective_depth,
        )
    finally:
        model.close_model()


def vision_main(
    backend: VisionBackend,
    task: str,
    argv: list[str] | None = None,
) -> int:
    """Run a vision demo task on ``backend`` and return a process exit code."""
    task_name = str(task).strip().lower()
    if task_name not in VISION_TASKS:
        print(
            f"[{backend.tag}] error: unknown vision task {task!r}; expected one of "
            f"{', '.join(VISION_TASKS)}.",
            file=sys.stderr,
        )
        return 2
    parser = build_vision_parser(backend, task_name)
    args = parser.parse_args(argv)
    work_dir_arg = (
        default_work_dir() if args.work_dir is None else Path(args.work_dir).expanduser()
    )
    work_dir = work_dir_arg.resolve()
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        _validate_vision_args(backend, args)
        synthetic_mode = is_synthetic_mode(args)
        input_video = resolve_input_video(
            task_name, args, work_dir, synthetic_mode, backend.tag
        )
        if args.output is not None:
            output_video: Path | None = Path(args.output).expanduser()
        elif args.gui:
            output_video = None
        else:
            output_video = (
                work_dir / "out" / f"{backend.tag}_{task_name}_overlay.avi"
            )
        _run_vision_inference(
            backend,
            task_name,
            args,
            work_dir,
            input_video,
            output_video,
            synthetic_mode,
        )
        return 0
    except KeyboardInterrupt:
        print(f"[{backend.tag}-{task_name}] interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"[{backend.tag}-{task_name}] error: {exc}", file=sys.stderr)
        if os.environ.get("LITENPU_DEBUG", "").strip():
            traceback.print_exc()
        return 1


__all__ = [
    "OpenVisionModel",
    "VISION_TASKS",
    "VisionBackend",
    "VisionTracker",
    "build_vision_parser",
    "decode_and_overlay",
    "is_synthetic_mode",
    "make_frame_processor",
    "model_display_label",
    "print_task_info",
    "resolve_input_video",
    "resolve_model_path",
    "vision_main",
]
