#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Reusable auto-playing Tkinter GUI for live per-frame vision inference.

This module runs a caller-supplied inference/overlay callback on every frame
while the video is playing. Left pane shows the current input frame; right pane shows
the live prediction/overlay frame. Playback starts automatically on
:meth:`LiveVideoGUI.run`, loops continuously by default, and displays live
statistics (frame index, loop count, inference ms, observed GUI fps).

Only Tkinter + NumPy are required; frames are converted to binary PPM bytes
and loaded into ``tkinter.PhotoImage`` so Pillow/OpenCV are not needed.

Ownership contract:
    * The caller owns the video reader and is responsible for closing it.
      The GUI never closes the reader.
    * The caller owns ``record_writer`` (if provided) and closes it after
      :meth:`run` returns. During the first pass the GUI writes the raw
      prediction/overlay frames at the writer's resolution; it does not close
      or flush/finalize the writer.
"""

from __future__ import annotations

import math
import sys
import time
import traceback
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from .video_io import frame_to_ppm_bytes, resize_nearest


ProcessResult = np.ndarray | tuple[np.ndarray, Mapping[str, Any]]


# Frame Helpers ------------------------------------------------------------------------------------

def _resize_nearest(frame: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    return resize_nearest(frame, int(out_w), int(out_h))


def _frame_to_ppm_bytes(frame: np.ndarray) -> bytes:
    return frame_to_ppm_bytes(frame)


def _as_rgb_uint8(frame: Any) -> np.ndarray:
    """Return a contiguous ``uint8`` RGB array from grayscale/RGBA/float frames."""
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        pass
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    else:
        raise ValueError(
            f"Expected an HxWx3 RGB frame (or HxW / HxWx4), got shape {arr.shape}."
        )
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Frame has invalid dimensions {arr.shape[:2]}.")
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


# Live GUI -----------------------------------------------------------------------------------------

class LiveVideoGUI:
    """Auto-playing dual-pane Tkinter GUI with live per-frame inference.

    Args:
        title: Window title.
        reader: VideoReader-like object exposing ``fps``, ``width``,
            ``height``, ``frame_count`` and ``read_frame(index) -> RGB uint8``.
        process_frame: Callback invoked once per displayed frame with the
            current RGB input frame. It must return either ``pred_frame`` or
            ``(pred_frame, extra_stats)``. ``extra_stats`` may include
            ``infer_ms`` (numeric override for reported inference timing),
            ``info`` (shown in the status line), or arbitrary task data.
        fps: Target playback rate. ``None`` uses ``reader.fps``; ``<= 0`` or
            non-finite plays as fast as possible (1 ms tick delay).
        auto_close_ms: If not ``None``, close the window automatically after
            this many milliseconds (useful for headless tests).
        status_text: Extra text appended to the live status line.
        info_fields: Optional ordered mapping of label -> value shown in the
            structured info bar (for example ``{"Model": ..., "Backend": ...}``).
        loop: Loop the video continuously (default ``True``).
        auto_play: Start playback immediately when :meth:`run` is called.
        display_px: Maximum side length for either displayed pane; frames are
            scaled (up or down) preserving aspect ratio with nearest sampling.
        max_frames: Optional cap on total frames processed by the playback
            loop (useful for tests).
        record_writer: Optional ``VideoWriter``-like object. Prediction frames
            are written at the writer's resolution (caller owns and closes it).
        record_first_pass_only: If ``True`` (default), only record frames
            during the first pass so looping does not grow the output file.
        on_stats: Optional ``Callable[[dict], None]`` invoked after every
            processed frame with a snapshot of the live stats.
    """

    ERROR_CLOSE_DELAY_MS = 400

    def __init__(
        self,
        *,
        title: str,
        reader,
        process_frame: Callable[[np.ndarray], ProcessResult],
        fps: float | None = None,
        auto_close_ms: int | None = None,
        status_text: str = "",
        info_fields: Mapping[str, str] | None = None,
        loop: bool = True,
        auto_play: bool = True,
        display_px: int = 384,
        max_frames: int | None = None,
        record_writer=None,
        record_first_pass_only: bool = True,
        on_stats: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        try:
            import tkinter as tk
            from tkinter import ttk
        except Exception as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "LiveVideoGUI requires tkinter, which is not available in this "
                f"Python environment: {exc}"
            ) from exc

        if not callable(process_frame):
            raise TypeError("process_frame must be callable.")
        if on_stats is not None and not callable(on_stats):
            raise TypeError("on_stats must be callable or None.")
        if reader is None or not callable(getattr(reader, "read_frame", None)):
            raise TypeError("reader must expose a callable read_frame(index) method.")

        try:
            frame_count = int(
                reader.frame_count if hasattr(reader, "frame_count") else len(reader)
            )
        except Exception as exc:
            raise ValueError("Video reader must expose an integer 'frame_count'.") from exc
        if frame_count <= 0:
            raise ValueError(f"Video reader has no frames (frame_count={frame_count}).")

        if auto_close_ms is not None:
            auto_close_ms = int(auto_close_ms)
            if auto_close_ms < 0:
                raise ValueError(f"auto_close_ms must be >= 0, got {auto_close_ms}.")
        if max_frames is not None:
            max_frames = int(max_frames)
            if max_frames <= 0:
                raise ValueError(f"max_frames must be > 0, got {max_frames}.")
        display_px = int(display_px)
        if display_px <= 0:
            raise ValueError(f"display_px must be > 0, got {display_px}.")

        if fps is None:
            raw_fps = getattr(reader, "fps", 0.0)
            try:
                candidate = float(raw_fps) if raw_fps is not None else 0.0
            except (TypeError, ValueError):
                candidate = 0.0
            target_fps = candidate if math.isfinite(candidate) and candidate > 0.0 else 0.0
        else:
            try:
                candidate = float(fps)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"fps must be a number or None, got {fps!r}.") from exc
            target_fps = candidate if math.isfinite(candidate) and candidate > 0.0 else 0.0

        self._tk = tk
        self._ttk = ttk
        self.title = str(title)
        self.reader = reader
        self.process_frame = process_frame
        self.fps = target_fps
        self.target_fps = target_fps
        self.auto_close_ms = auto_close_ms
        if info_fields is not None and not isinstance(info_fields, Mapping):
            raise TypeError("info_fields must be a mapping of label -> value or None.")
        self.info_fields: dict[str, str] = {
            str(key): str(value)
            for key, value in (info_fields or {}).items()
            if str(value)
        }
        self.model_name: str = self.info_fields.get("Model", "")
        self.info_labels: dict[str, Any] = {}
        self.status_text = str(status_text)
        self.loop = bool(loop)
        self.auto_play = bool(auto_play)
        self.display_px = display_px
        self.max_frames = max_frames
        self.record_writer = record_writer
        self.record_first_pass_only = bool(record_first_pass_only)
        self.on_stats = on_stats
        self.frame_count = frame_count

        # Playback / statistics state.
        self.current_index = 0
        self._displayed_index = 0
        self.frames_processed = 0
        self.loops_completed = 0
        self.total_infer_ms = 0.0
        self._last_infer_ms = 0.0
        self._last_extra: dict[str, Any] = {}
        self._last_info: str | None = None
        self._elapsed_base = 0.0
        self._active_since: float | None = None
        self.is_playing = False
        self._paused = False
        self._finished = False
        self._max_frames_reached = False
        self._fatal_error: str | None = None
        self._record_failed = False
        self._record_error = ""
        self._record_frames_written = 0
        self._record_first_pass_done = False

        self._closed = False
        self._running = False
        self._after_id: str | None = None
        self._auto_close_id: str | None = None
        self._error_close_id: str | None = None
        self._left_photo = None
        self._right_photo = None

        # Display geometry derived from reader dimensions (and clamped sanely).
        src_w = int(getattr(reader, "width", 0) or 0)
        src_h = int(getattr(reader, "height", 0) or 0)
        if src_w <= 0 or src_h <= 0:
            src_w, src_h = 128, 128
        self.display_width, self.display_height = self._fit_size(src_h, src_w)

        try:
            self.root = tk.Tk()
        except Exception as exc:
            raise RuntimeError(
                "Unable to initialize a Tk GUI window (is DISPLAY set? On headless "
                f"systems run under xvfb-run, e.g. `xvfb-run -a python3 ...`): {exc}"
            ) from exc

        self.root.title(self.title)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        try:
            self._build_ui()
            self._update_controls()
            self._update_status_label(frame_index=0)
            self.root.update_idletasks()
        except Exception:
            try:
                self.root.destroy()
            except Exception:
                pass
            self._closed = True
            raise

    # UI Construction ------------------------------------------------------------------------------

    def _build_ui(self) -> None:
        tk = self._tk
        ttk = self._ttk
        root = self.root

        try:
            root.configure(bg="#1c1c22")
        except Exception:
            pass

        main = ttk.Frame(root, padding=8)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(2, weight=1)

        header_text = self.title
        if self.status_text:
            header_text = f"{header_text} | {self.status_text}"
        self.header_label = ttk.Label(
            main,
            text=header_text,
            font=("TkDefaultFont", 11, "bold"),
            anchor="w",
        )
        self.header_label.grid(row=0, column=0, sticky="ew", pady=(0, 4))

        self.info_bar = ttk.Frame(main, padding=(0, 0, 0, 4))
        self.info_bar.grid(row=1, column=0, sticky="ew", pady=(0, 4))
        for col in (1, 3):
            self.info_bar.columnconfigure(col, weight=1)
        for idx, (key, value) in enumerate(self.info_fields.items()):
            row = idx // 2
            col = (idx % 2) * 2
            ttk.Label(
                self.info_bar,
                text=f"{key}:",
                font=("TkDefaultFont", 9, "bold"),
            ).grid(row=row, column=col, sticky="e", padx=(0, 4), pady=1)
            value_label = ttk.Label(
                self.info_bar,
                text=value,
                font=("TkDefaultFont", 9),
                anchor="w",
                justify="left",
                wraplength=320,
            )
            value_label.grid(row=row, column=col + 1, sticky="w", padx=(0, 12), pady=1)
            self.info_labels[key] = value_label

        panels = ttk.Frame(main)
        panels.grid(row=2, column=0, sticky="nsew")
        panels.columnconfigure(0, weight=1)
        panels.columnconfigure(1, weight=1)

        left_panel = ttk.Frame(panels, padding=4)
        left_panel.grid(row=0, column=0, sticky="n")
        right_panel = ttk.Frame(panels, padding=4)
        right_panel.grid(row=0, column=1, sticky="n")

        self.left_title = ttk.Label(
            left_panel,
            text="Input Video (live)",
            font=("TkDefaultFont", 10, "bold"),
        )
        self.left_title.pack(pady=(0, 4))
        self.right_title = ttk.Label(
            right_panel,
            text="Prediction (live inference)",
            font=("TkDefaultFont", 10, "bold"),
        )
        self.right_title.pack(pady=(0, 4))

        self.left_image_label = tk.Label(
            left_panel, bg="#111111", bd=1, relief="solid"
        )
        self.left_image_label.pack()
        self.right_image_label = tk.Label(
            right_panel, bg="#111111", bd=1, relief="solid"
        )
        self.right_image_label.pack()

        controls = ttk.Frame(main, padding=(0, 8, 0, 0))
        controls.grid(row=3, column=0, sticky="ew")

        buttons = ttk.Frame(controls)
        buttons.pack(fill="x")
        self.prev_button = ttk.Button(
            buttons, text="Prev", command=self.prev_frame, takefocus=False
        )
        self.prev_button.pack(side="left")
        self.play_button = ttk.Button(
            buttons, text="Pause" if self.auto_play else "Play",
            command=self.toggle_play, takefocus=False,
        )
        self.play_button.pack(side="left", padx=(6, 0))
        self.next_button = ttk.Button(
            buttons, text="Next", command=self.next_frame, takefocus=False
        )
        self.next_button.pack(side="left", padx=(6, 0))
        self.restart_button = ttk.Button(
            buttons, text="Restart", command=self.restart, takefocus=False
        )
        self.restart_button.pack(side="left", padx=(6, 0))

        self.loop_var = tk.BooleanVar(master=root, value=self.loop)
        self.loop_check = ttk.Checkbutton(
            buttons,
            text="Loop",
            variable=self.loop_var,
            command=self._on_loop_toggle,
            takefocus=False,
        )
        self.loop_check.pack(side="left", padx=(12, 0))
        self.auto_label = ttk.Label(buttons, text="Auto-play: ON" if self.auto_play else "Auto-play: OFF")
        self.auto_label.pack(side="left", padx=(12, 0))

        self.status_label = ttk.Label(
            controls,
            text=self.status_text,
            anchor="w",
            justify="left",
            font=("TkDefaultFont", 10),
            wraplength=max(420, 2 * self.display_px + 120),
        )
        self.status_label.pack(fill="x", pady=(6, 0))

        root.bind("<space>", self._on_key_space)
        root.bind("<Escape>", self._on_key_escape)
        root.bind("<Left>", self._on_key_left)
        root.bind("<Right>", self._on_key_right)
        root.bind("<r>", self._on_key_restart)
        root.bind("<R>", self._on_key_restart)
        root.focus_set()

    # Frame Rendering ------------------------------------------------------------------------------

    def _fit_size(self, height: int, width: int) -> tuple[int, int]:
        height = int(height)
        width = int(width)
        if height <= 0 or width <= 0:
            raise ValueError(f"Frame dimensions must be positive, got {width}x{height}.")
        scale = float(self.display_px) / float(max(height, width))
        out_w = max(1, int(round(width * scale)))
        out_h = max(1, int(round(height * scale)))
        return out_w, out_h

    def _frame_to_photo(self, frame: Any):
        rgb = _as_rgb_uint8(frame)
        height, width = rgb.shape[:2]
        out_w, out_h = self._fit_size(height, width)
        scaled = _resize_nearest(rgb, out_w, out_h)
        ppm_data = _frame_to_ppm_bytes(scaled)
        return self._tk.PhotoImage(master=self.root, data=ppm_data)

    def _show_left(self, frame: Any) -> None:
        photo = self._frame_to_photo(frame)
        self._left_photo = photo
        self.left_image_label.configure(image=photo)

    def _show_right(self, frame: Any) -> None:
        photo = self._frame_to_photo(frame)
        self._right_photo = photo
        self.right_image_label.configure(image=photo)

    def _clear_right(self) -> None:
        self._right_photo = None
        try:
            self.right_image_label.configure(image="")
        except Exception:
            pass

    # Inference Callback Handling ------------------------------------------------------------------

    @staticmethod
    def _split_result(result: Any) -> tuple[Any, dict[str, Any]]:
        if isinstance(result, tuple):
            if len(result) == 2 and isinstance(result[1], Mapping):
                pred_frame, extra = result
                return pred_frame, dict(extra)
            if len(result) == 1:
                return result[0], {}
            raise ValueError(
                "process_frame must return an RGB frame or a (frame, extra_stats_dict) tuple."
            )
        if result is None or isinstance(result, Mapping):
            raise ValueError(
                "process_frame must return an RGB frame or a (frame, extra_stats_dict) tuple."
            )
        return result, {}

    @staticmethod
    def _resolve_infer_ms(measured_ms: float, extra: Mapping[str, Any]) -> float:
        raw = extra.get("infer_ms") if extra else None
        if raw is not None:
            try:
                value = float(raw)
            except (TypeError, ValueError):
                value = float("nan")
            if math.isfinite(value) and value >= 0.0:
                return value
        return max(0.0, float(measured_ms))

    def _predict_and_show(
        self, frame: Any
    ) -> tuple[np.ndarray, float, dict[str, Any], float]:
        """Display the input frame, run inference, and display the prediction."""
        self._show_left(frame)
        t0 = time.perf_counter()
        result = self.process_frame(frame)
        measured_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
        pred_raw, extra = self._split_result(result)
        frame_infer_ms = self._resolve_infer_ms(measured_ms, extra)
        pred_rgb = _as_rgb_uint8(pred_raw)
        self._show_right(pred_rgb)

        self._last_extra = extra
        info = extra.get("info") if isinstance(extra, Mapping) else None
        self._last_info = None if info is None else str(info)
        self._last_infer_ms = frame_infer_ms
        return pred_rgb, frame_infer_ms, extra, measured_ms

    def _record_prediction(self, pred_rgb: np.ndarray) -> None:
        writer = self.record_writer
        if writer is None or self._record_failed:
            return
        if self.record_first_pass_only and self._record_first_pass_done:
            return
        try:
            out = pred_rgb
            writer_w = int(getattr(writer, "width", 0) or 0)
            writer_h = int(getattr(writer, "height", 0) or 0)
            if writer_w > 0 and writer_h > 0 and out.shape[:2] != (writer_h, writer_w):
                out = _resize_nearest(out, writer_w, writer_h)
            writer.write_frame(out)
            self._record_frames_written += 1
        except Exception as exc:
            self._record_failed = True
            self._record_error = str(exc)
            traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)

    # Timing & Stats -------------------------------------------------------------------------------

    def _resume_timer(self) -> None:
        if self._active_since is None:
            self._active_since = time.perf_counter()

    def _pause_timer(self) -> None:
        if self._active_since is not None:
            self._elapsed_base += time.perf_counter() - self._active_since
            self._active_since = None

    def _elapsed_s(self) -> float:
        elapsed = self._elapsed_base
        if self._active_since is not None:
            elapsed += time.perf_counter() - self._active_since
        return max(0.0, float(elapsed))

    def get_stats(self) -> dict[str, Any]:
        """Return a snapshot of the live statistics dictionary."""
        elapsed = self._elapsed_s()
        total = float(self.total_infer_ms)
        processed = int(self.frames_processed)
        avg_infer_ms = (total / processed) if processed > 0 else 0.0
        fps = (processed / elapsed) if elapsed > 0.0 else 0.0
        stats: dict[str, Any] = {
            "frames_processed": processed,
            "loops_completed": int(self.loops_completed),
            "elapsed_s": float(elapsed),
            "avg_infer_ms": float(avg_infer_ms),
            "fps": float(fps),
            "total_infer_ms": float(total),
            "paused": bool(self._paused),
            "closed": bool(self._closed),
        }
        if self.model_name:
            stats["model"] = self.model_name
        if self.info_fields:
            stats["info_fields"] = dict(self.info_fields)
        return stats

    def _stats_for_callback(
        self, frame_index: int, frame_infer_ms: float, extra: Mapping[str, Any]
    ) -> dict[str, Any]:
        snapshot = self.get_stats()
        snapshot["frame_index"] = int(frame_index)
        snapshot["infer_ms"] = float(frame_infer_ms)
        snapshot["loop"] = int(self.loops_completed)
        snapshot["extra"] = dict(extra)
        if "info" in extra and extra["info"] is not None:
            snapshot["info"] = extra["info"]
        return snapshot

    def _notify_stats(
        self, frame_index: int, frame_infer_ms: float, extra: Mapping[str, Any]
    ) -> None:
        if self.on_stats is None:
            return
        try:
            self.on_stats(self._stats_for_callback(frame_index, frame_infer_ms, extra))
        except Exception:
            traceback.print_exc(file=sys.stderr)

    # Status / Control Updates ---------------------------------------------------------------------

    def _status_line(self, frame_index: int, note: str = "") -> str:
        stats = self.get_stats()
        parts: list[str] = []
        if self.model_name:
            parts.append(f"Model: {self.model_name}")
        parts.extend(
            [
                f"FPS: {stats['fps']:.1f}",
                f"Infer: {self._last_infer_ms:.1f} ms (avg {stats['avg_infer_ms']:.1f} ms)",
                f"Frame: {frame_index + 1}/{self.frame_count}",
                f"Loop: {stats['loops_completed']}",
            ]
        )
        if self.status_text:
            parts.append(self.status_text)
        if self._last_info:
            parts.append(f"Prediction: {self._last_info}")
        if self._record_error:
            parts.append(f"record error: {self._record_error}")
        if note:
            parts.append(note)
        return " | ".join(parts)

    def _update_status_label(self, frame_index: int | None = None, note: str = "") -> None:
        if self._closed:
            return
        if frame_index is None:
            frame_index = self._displayed_index
        if self._fatal_error:
            text = f"Error: {self._fatal_error}"
        else:
            if self._paused and note != "paused":
                note = "paused" if not note else f"paused | {note}"
            text = self._status_line(int(frame_index), note)
        try:
            self.status_label.configure(text=text)
        except Exception:
            pass

    def _update_controls(self) -> None:
        if self._closed:
            return
        try:
            self.play_button.configure(text="Pause" if self.is_playing else "Play")
            if self.is_playing:
                auto_text = "Auto-play: ON"
            elif self._fatal_error:
                auto_text = "Auto-play: error"
            elif self._finished:
                auto_text = "Auto-play: done"
            elif self._paused:
                auto_text = "Auto-play: paused"
            else:
                auto_text = "Auto-play: OFF"
            self.auto_label.configure(text=auto_text)
        except Exception:
            pass

    # Playback Loop --------------------------------------------------------------------------------

    def _cancel_after(self) -> None:
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _next_delay_ms(self, tick_start: float) -> int:
        if self.target_fps <= 0.0:
            return 1
        period_ms = 1000.0 / self.target_fps
        work_ms = (time.perf_counter() - tick_start) * 1000.0
        return max(1, int(round(period_ms - work_ms)))

    def _fail(self, message: str, exc: BaseException | None) -> None:
        """Stop playback cleanly, log the traceback, and show the error."""
        self._fatal_error = message
        self._finished = True
        self.is_playing = False
        self._paused = False
        self._cancel_after()
        self._pause_timer()
        if exc is not None:
            traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
        else:
            print(f"LiveVideoGUI error: {message}", file=sys.stderr)
        self._update_controls()
        if not self._closed:
            try:
                self._update_status_label()
                self.root.update_idletasks()
            except Exception:
                pass
            if self._error_close_id is None:
                try:
                    self._error_close_id = self.root.after(
                        self.ERROR_CLOSE_DELAY_MS, self._on_error_close
                    )
                except Exception:
                    pass

    def _tick(self) -> None:
        self._after_id = None
        if self._closed or not self.is_playing or self._finished:
            return
        tick_start = time.perf_counter()
        idx = self.current_index

        try:
            frame = self.reader.read_frame(idx)
        except Exception as exc:
            self._fail(f"Frame read error at frame {idx}: {exc}", exc)
            return

        try:
            pred_rgb, frame_infer_ms, extra, _measured_ms = self._predict_and_show(frame)
        except Exception as exc:
            self._fail(f"Inference error at frame {idx}: {exc}", exc)
            return

        self._record_prediction(pred_rgb)

        self.frames_processed += 1
        self.total_infer_ms += frame_infer_ms
        self._displayed_index = idx

        next_index = idx + 1
        note = ""
        if next_index >= self.frame_count:
            if self.loop:
                next_index = 0
                self.loops_completed += 1
                if not self._record_first_pass_done:
                    self._record_first_pass_done = True
            else:
                next_index = idx
                self._finished = True
                note = "done (end of video)"
        if self.max_frames is not None and self.frames_processed >= self.max_frames:
            self._finished = True
            self._max_frames_reached = True
            note = "done (max frames reached)"
        self.current_index = next_index

        if self._finished:
            self.is_playing = False
            self._paused = False
            self._pause_timer()

        self._update_controls()
        self._update_status_label(frame_index=idx, note=note)
        self._notify_stats(idx, frame_infer_ms, extra)
        if self._closed:
            return
        if self._finished:
            return
        if not self.is_playing:
            return

        delay_ms = self._next_delay_ms(tick_start)
        try:
            self._after_id = self.root.after(delay_ms, self._tick)
        except Exception:
            self._after_id = None

    def _preview_frame(self, index: int) -> None:
        """Show input frame only (paused/static preview, no inference call)."""
        try:
            frame = self.reader.read_frame(index)
            self._show_left(frame)
            self._displayed_index = int(index)
            self.current_index = int(index)
            self._clear_right()
        except Exception as exc:
            self._fail(f"Frame read error at frame {index}: {exc}", exc)

    def _step_frame(self, index: int) -> None:
        """Paused single-frame step: run inference once and display both panes."""
        idx = int(index) % self.frame_count
        self._paused = True
        self.is_playing = False
        self._cancel_after()
        self._pause_timer()
        try:
            frame = self.reader.read_frame(idx)
        except Exception as exc:
            self._fail(f"Frame read error at frame {idx}: {exc}", exc)
            return
        try:
            self._predict_and_show(frame)
        except Exception as exc:
            self._fail(f"Inference error at frame {idx}: {exc}", exc)
            return
        self._displayed_index = idx
        if self.loop:
            self.current_index = (idx + 1) % self.frame_count
        else:
            self.current_index = min(idx + 1, self.frame_count - 1)
        self._finished = False
        self._update_controls()
        self._update_status_label(frame_index=idx, note="paused")

    # Public Controls ------------------------------------------------------------------------------

    def play(self) -> None:
        """Start or resume auto-play from the current frame."""
        if self._closed or self.is_playing:
            return
        if self._fatal_error is not None or self._max_frames_reached:
            self._update_status_label(
                frame_index=self._displayed_index,
                note="press Restart to play again",
            )
            return
        if self._finished:
            if self.current_index >= self.frame_count:
                self.current_index = 0
            self._finished = False
        self.is_playing = True
        self._paused = False
        self._resume_timer()
        self._update_controls()
        self._update_status_label(frame_index=self._displayed_index)
        self._cancel_after()
        try:
            self._after_id = self.root.after(0, self._tick)
        except Exception:
            self._after_id = None

    def pause(self) -> None:
        """Pause playback (window remains responsive and stats stay live)."""
        if self._closed:
            return
        self._cancel_after()
        self.is_playing = False
        if not self._finished and self._fatal_error is None:
            self._paused = True
        self._pause_timer()
        self._update_controls()
        self._update_status_label(frame_index=self._displayed_index, note="paused")

    def toggle_play(self) -> None:
        """Toggle between playing and paused."""
        if self.is_playing:
            self.pause()
        else:
            self.play()

    def restart(self) -> None:
        """Reset playback to frame 0 and restart statistics."""
        if self._closed:
            return
        was_playing = self.is_playing
        self._cancel_after()
        self.is_playing = False
        self._paused = False
        self._finished = False
        self._max_frames_reached = False
        self._fatal_error = None
        self.current_index = 0
        self._displayed_index = 0
        self.frames_processed = 0
        self.loops_completed = 0
        self.total_infer_ms = 0.0
        self._last_infer_ms = 0.0
        self._last_extra = {}
        self._last_info = None
        self._elapsed_base = 0.0
        self._active_since = None
        self._record_failed = False
        self._record_error = ""
        if self.record_first_pass_only and self._record_frames_written > 0:
            self._record_first_pass_done = True
        if self._record_frames_written == 0:
            self._record_first_pass_done = False
        if was_playing:
            self.play()
        else:
            self._paused = True
            self._update_controls()
            self._preview_frame(0)
            if not self._closed:
                self._update_status_label(frame_index=0, note="paused")

    def next_frame(self) -> None:
        """Pause and step forward one frame with live inference."""
        if self._closed:
            return
        base = self._displayed_index + 1
        if self.loop:
            idx = base % self.frame_count
        else:
            idx = min(base, self.frame_count - 1)
        self._step_frame(idx)

    def prev_frame(self) -> None:
        """Pause and step backward one frame with live inference."""
        if self._closed:
            return
        base = self._displayed_index - 1
        if self.loop:
            idx = base % self.frame_count
        else:
            idx = max(base, 0)
        self._step_frame(idx)

    def _on_loop_toggle(self) -> None:
        try:
            self.loop = bool(self.loop_var.get())
        except Exception:
            pass

    # Key Bindings ---------------------------------------------------------------------------------

    def _on_key_space(self, _event) -> str:
        self.toggle_play()
        return "break"

    def _on_key_escape(self, _event) -> str:
        self.close()
        return "break"

    def _on_key_left(self, _event) -> str:
        self.prev_frame()
        return "break"

    def _on_key_right(self, _event) -> str:
        self.next_frame()
        return "break"

    def _on_key_restart(self, _event) -> str:
        self.restart()
        return "break"

    # Lifecycle ------------------------------------------------------------------------------------

    def _on_auto_close(self) -> None:
        self._auto_close_id = None
        self.close()

    def _on_error_close(self) -> None:
        self._error_close_id = None
        self.close()

    def run(self) -> dict[str, Any]:
        """Start the Tk mainloop (auto-playing immediately) and return stats on close.

        Playback starts at frame 0 without user interaction. The first tick is
        scheduled immediately via ``root.after``. Returns the statistics dict
        with keys ``frames_processed``, ``loops_completed``, ``elapsed_s``,
        ``avg_infer_ms``, ``fps``, ``total_infer_ms``, ``paused`` and
        ``closed``; when ``info_fields`` is provided it also carries ``model``
        and ``info_fields``.
        """
        if self._running:
            raise RuntimeError("LiveVideoGUI.run() is already running.")
        if self._closed:
            return self.get_stats()
        self._running = True
        try:
            if self.auto_play:
                self.play()
            else:
                self.pause()
                self._preview_frame(0)
                if not self._closed:
                    self._update_status_label(frame_index=0, note="paused")
            if self.auto_close_ms is not None and self._auto_close_id is None:
                self._auto_close_id = self.root.after(
                    self.auto_close_ms, self._on_auto_close
                )
            self.root.mainloop()
        finally:
            self._running = False
            self.close()
        return self.get_stats()

    def close(self) -> None:
        """Stop playback and destroy the Tk window (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self.is_playing = False
        self._pause_timer()
        for attr_name in ("_after_id", "_auto_close_id", "_error_close_id"):
            after_id = getattr(self, attr_name, None)
            if after_id is not None:
                try:
                    self.root.after_cancel(after_id)
                except Exception:
                    pass
                setattr(self, attr_name, None)
        root = getattr(self, "root", None)
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass
        self._left_photo = None
        self._right_photo = None


__all__ = ["LiveVideoGUI"]
