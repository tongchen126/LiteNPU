#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Dependency-free video I/O helpers for the inference visualization demos.

The built-in reader/writer implement uncompressed 24-bit BGR AVI (RIFF AVI,
``BI_RGB``/``BITMAPINFOHEADER``, ``movi`` ``00db`` chunks, optional ``idx1``)
using only the standard library and NumPy. Frames are always exchanged as
top-down ``uint8`` RGB arrays with shape ``(H, W, 3)``.

If OpenCV or ImageIO is installed, :func:`open_video_reader` can fall back to
those libraries for other containers/codecs. No such dependency is required.
"""

from __future__ import annotations

from fractions import Fraction
import struct
from pathlib import Path
from typing import BinaryIO, Iterator

import numpy as np

_AVIF_HASINDEX = 0x00000010
_AVIIF_KEYFRAME = 0x00000010


# AVI RIFF Helpers ---------------------------------------------------------------------------------

def _chunk_bytes(fourcc: bytes, payload: bytes) -> bytes:
    """Encode one RIFF chunk (fourcc + uint32 size + payload + pad byte)."""
    if len(fourcc) != 4:
        raise ValueError(f"RIFF chunk id must be 4 bytes, got {fourcc!r}")
    out = fourcc + struct.pack("<I", len(payload)) + payload
    if len(payload) & 1:
        out += b"\x00"
    return out


def _list_bytes(list_type: bytes, payload: bytes) -> bytes:
    """Encode a RIFF ``LIST`` chunk with a four-character list type."""
    if len(list_type) != 4:
        raise ValueError(f"RIFF list type must be 4 bytes, got {list_type!r}")
    body = list_type + payload
    out = b"LIST" + struct.pack("<I", len(body)) + body
    if len(body) & 1:
        out += b"\x00"
    return out


def _as_rgb_uint8(frame: np.ndarray) -> np.ndarray:
    """Return a 3-channel RGB view/array, converting dtype and grayscale/alpha if needed."""
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        pass
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    else:
        raise ValueError(
            f"Expected an HxWx3 RGB frame (or HxW / HxWx4), got shape {arr.shape}."
        )
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


# Pure-Python AVI Writer ---------------------------------------------------------------------------

class VideoWriter:
    """Write uncompressed 24-bit BGR AVI files with a ``movi`` list and ``idx1``."""

    def __init__(self, path: str | Path, width: int, height: int, fps: float) -> None:
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Video dimensions must be positive, got {self.width}x{self.height}.")
        if not np.isfinite(self.fps) or self.fps <= 0.0:
            raise ValueError(f"Video fps must be a positive finite number, got {self.fps}.")

        self._row_stride = (self.width * 3 + 3) & ~3
        self._frame_size = self._row_stride * self.height
        self._frames_written = 0
        self._idx_entries: list[tuple[int, int]] = []
        self._closed = False
        self._fh: BinaryIO | None = None
        self._riff_size_pos = 0
        self._movi_list_start = 0
        self._movi_size_pos = 0
        self._movi_fourcc_pos = 0
        self._avih_off = 0
        self._strh_off = 0

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("wb")
        try:
            self._write_header()
        except Exception:
            self._fh.close()
            self._fh = None
            self._closed = True
            raise

    def _write_header(self) -> None:
        assert self._fh is not None
        fh = self._fh

        frac = Fraction(self.fps).limit_denominator(1_000_000)
        scale = int(frac.denominator)
        rate = int(frac.numerator)
        if scale <= 0 or rate <= 0:
            raise ValueError(f"Invalid fps value: {self.fps}")
        microsec = max(1, int(round(1_000_000.0 * scale / rate)))
        max_bytes_per_sec = max(
            0, min(0xFFFFFFFF, int(round(self._frame_size * self.fps)))
        )

        avih_payload = struct.pack(
            "<IIIIIIIIII",
            microsec,
            max_bytes_per_sec,
            0,                  # dwPaddingGranularity
            _AVIF_HASINDEX,
            0,                  # dwTotalFrames (patched on close)
            0,                  # dwInitialFrames
            1,                  # dwStreams
            self._frame_size,   # dwSuggestedBufferSize
            self.width,
            self.height,
        ) + b"\x00" * 16       # dwReserved[4]

        strh_payload = struct.pack(
            "<4s4sIHHIIIIIIIIhhhh",
            b"vids",
            b"DIB ",
            0,                  # dwFlags
            0,                  # wPriority
            0,                  # wLanguage
            0,                  # dwInitialFrames
            scale,              # dwScale
            rate,               # dwRate
            0,                  # dwStart
            0,                  # dwLength (patched on close)
            self._frame_size,   # dwSuggestedBufferSize
            0xFFFFFFFF,         # dwQuality
            0,                  # dwSampleSize
            0, 0, min(self.width, 32767), min(self.height, 32767),
        )

        strf_payload = struct.pack(
            "<IiiHHIIiiII",
            40,                 # biSize (BITMAPINFOHEADER)
            self.width,
            self.height,        # positive height => bottom-up rows
            1,                  # biPlanes
            24,                 # biBitCount
            0,                  # biCompression = BI_RGB
            self._frame_size,   # biSizeImage
            0, 0, 0, 0,
        )

        # hdrl payload = avih chunk + LIST strl (strh + strf)
        hdrl_payload = bytearray()
        hdrl_payload += _chunk_bytes(b"avih", avih_payload)
        strl_payload = bytearray()
        strl_payload += _chunk_bytes(b"strh", strh_payload)
        strl_payload += _chunk_bytes(b"strf", strf_payload)
        strl_offset_in_hdrl = len(hdrl_payload)
        hdrl_payload += _list_bytes(b"strl", bytes(strl_payload))
        hdrl_list = _list_bytes(b"hdrl", bytes(hdrl_payload))

        fh.write(b"RIFF")
        self._riff_size_pos = fh.tell()
        fh.write(b"\x00\x00\x00\x00")
        fh.write(b"AVI ")

        hdrl_list_start = fh.tell()  # 12
        # LIST(4) + size(4) + list_type(4) precede the hdrl payload.
        hdrl_payload_file_off = hdrl_list_start + 12
        self._avih_off = hdrl_payload_file_off + 8
        self._strh_off = hdrl_payload_file_off + strl_offset_in_hdrl + 12 + 8
        fh.write(hdrl_list)

        self._movi_list_start = fh.tell()
        fh.write(b"LIST")
        self._movi_size_pos = fh.tell()
        fh.write(b"\x00\x00\x00\x00")
        self._movi_fourcc_pos = fh.tell()
        fh.write(b"movi")

    @property
    def frame_count(self) -> int:
        """Number of frames written so far."""
        return self._frames_written

    @property
    def closed(self) -> bool:
        return self._closed

    def write_frame(self, frame: np.ndarray) -> None:
        """Append one top-down RGB ``uint8`` frame of shape ``(height, width, 3)``."""
        if self._closed or self._fh is None:
            raise ValueError("Cannot write to a closed VideoWriter.")
        arr = np.asarray(frame)
        if arr.ndim != 3 or arr.shape != (self.height, self.width, 3):
            raise ValueError(
                f"Expected RGB frame shape ({self.height}, {self.width}, 3), got {arr.shape}."
            )
        if arr.dtype != np.uint8:
            raise TypeError(f"Expected uint8 RGB frame, got dtype {arr.dtype}.")

        width_bytes = self.width * 3
        bgr_rows = np.ascontiguousarray(arr[..., ::-1]).reshape(self.height, width_bytes)
        if self._row_stride == width_bytes:
            packed = bgr_rows
        else:
            packed = np.zeros((self.height, self._row_stride), dtype=np.uint8)
            packed[:, :width_bytes] = bgr_rows
        payload = np.ascontiguousarray(packed[::-1]).tobytes()
        assert len(payload) == self._frame_size

        chunk_pos = self._fh.tell()
        self._fh.write(b"00db")
        self._fh.write(struct.pack("<I", len(payload)))
        self._fh.write(payload)
        if len(payload) & 1:
            self._fh.write(b"\x00")
        self._idx_entries.append((chunk_pos - self._movi_fourcc_pos, len(payload)))
        self._frames_written += 1

    def close(self) -> None:
        """Finalize the AVI header/index and close the file (idempotent)."""
        if self._closed:
            return
        self._closed = True
        fh = self._fh
        self._fh = None
        if fh is None:
            return
        try:
            end_movi = fh.tell()
            idx_payload = bytearray()
            for offset, size in self._idx_entries:
                idx_payload += struct.pack(
                    "<4sIII", b"00db", _AVIIF_KEYFRAME, offset & 0xFFFFFFFF, size & 0xFFFFFFFF
                )
            fh.write(b"idx1")
            fh.write(struct.pack("<I", len(idx_payload)))
            fh.write(idx_payload)
            if len(idx_payload) & 1:
                fh.write(b"\x00")
            end_file = fh.tell()

            fh.seek(self._riff_size_pos)
            fh.write(struct.pack("<I", (end_file - 8) & 0xFFFFFFFF))
            fh.seek(self._movi_size_pos)
            movi_body_size = end_movi - (self._movi_list_start + 8)
            fh.write(struct.pack("<I", movi_body_size & 0xFFFFFFFF))
            fh.seek(self._avih_off + 4)
            max_bps = max(0, min(0xFFFFFFFF, int(round(self._frame_size * self.fps))))
            fh.write(struct.pack("<I", max_bps))
            fh.seek(self._avih_off + 16)
            fh.write(struct.pack("<I", self._frames_written & 0xFFFFFFFF))
            fh.seek(self._strh_off + 32)
            fh.write(struct.pack("<I", self._frames_written & 0xFFFFFFFF))
            fh.flush()
        finally:
            fh.close()

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        try:
            if not self._closed and self._fh is not None:
                self.close()
        except Exception:
            pass


# Pure-Python AVI Reader ---------------------------------------------------------------------------

def _parse_avih_payload(payload: bytes) -> dict[str, int]:
    if len(payload) < 40:
        return {}
    vals = struct.unpack_from("<10I", payload, 0)
    return {
        "microsec": int(vals[0]),
        "flags": int(vals[3]),
        "total_frames": int(vals[4]),
        "streams": int(vals[6]),
        "width": int(vals[8]),
        "height": int(vals[9]),
    }


def _parse_strh_payload(payload: bytes) -> dict[str, object] | None:
    if len(payload) < 56:
        return None
    vals = struct.unpack_from("<4s4sIHHIIIIIIIIhhhh", payload, 0)
    return {
        "type": vals[0],
        "handler": vals[1],
        "scale": int(vals[6]),
        "rate": int(vals[7]),
        "length": int(vals[9]),
        "left": int(vals[13]),
        "top": int(vals[14]),
        "right": int(vals[15]),
        "bottom": int(vals[16]),
    }


def _parse_strf_payload(payload: bytes) -> dict[str, object] | None:
    if len(payload) < 12:
        return None
    header_size = struct.unpack_from("<I", payload, 0)[0]
    if header_size == 12:
        width, height, _planes, bits = struct.unpack_from("<HHHH", payload, 4)
        return {
            "width": int(width),
            "height": int(height),
            "bit_count": int(bits),
            "compression": 0,
            "top_down": False,
            "size_image": 0,
        }
    if len(payload) < 40:
        return None
    size, width, height, _planes, bits, comp, size_img, _xppm, _yppm, _clr_used, _clr_imp = (
        struct.unpack_from("<IiiHHIIiiII", payload, 0)
    )
    return {
        "width": abs(int(width)),
        "height": abs(int(height)),
        "bit_count": int(bits),
        "compression": int(comp),
        "top_down": int(height) < 0,
        "size_image": int(size_img),
    }


def _parse_strl(fh: BinaryIO, start: int, end: int) -> dict[str, object]:
    info: dict[str, object] = {
        "type": None,
        "handler": None,
        "scale": None,
        "rate": None,
        "length": None,
        "strf": None,
    }
    pos = start
    while pos + 8 <= end:
        fh.seek(pos)
        hdr = fh.read(8)
        if len(hdr) < 8:
            break
        ckid = hdr[:4]
        cksize = struct.unpack_from("<I", hdr, 4)[0]
        data_pos = pos + 8
        avail = max(0, min(cksize, end - data_pos))
        payload = b""
        if avail > 0:
            fh.seek(data_pos)
            payload = fh.read(avail)
        if ckid == b"strh":
            parsed = _parse_strh_payload(payload)
            if parsed is not None:
                info["type"] = parsed["type"]
                info["handler"] = parsed["handler"]
                info["scale"] = parsed["scale"]
                info["rate"] = parsed["rate"]
                info["length"] = parsed["length"]
        elif ckid == b"strf":
            parsed = _parse_strf_payload(payload)
            if parsed is not None:
                info["strf"] = parsed
        next_pos = data_pos + cksize + (cksize & 1)
        if next_pos <= pos:
            break
        pos = next_pos
    return info


def _parse_hdrl(fh: BinaryIO, start: int, end: int) -> tuple[dict[str, int], list[dict[str, object]]]:
    avih: dict[str, int] = {}
    streams: list[dict[str, object]] = []
    pos = start
    while pos + 8 <= end:
        fh.seek(pos)
        hdr = fh.read(8)
        if len(hdr) < 8:
            break
        ckid = hdr[:4]
        cksize = struct.unpack_from("<I", hdr, 4)[0]
        data_pos = pos + 8
        if ckid == b"LIST" and cksize >= 4 and data_pos + 4 <= end:
            fh.seek(data_pos)
            list_type = fh.read(4)
            if list_type == b"strl":
                streams.append(_parse_strl(fh, data_pos + 4, min(data_pos + cksize, end)))
        elif ckid == b"avih":
            avail = max(0, min(cksize, end - data_pos))
            fh.seek(data_pos)
            parsed = _parse_avih_payload(fh.read(avail))
            if parsed:
                avih = parsed
        next_pos = data_pos + cksize + (cksize & 1)
        if next_pos <= pos:
            break
        pos = next_pos
    return avih, streams


class VideoReader:
    """Read uncompressed 24-bit/32-bit BGR AVI files into top-down RGB arrays."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.path}")
        self.width = 0
        self.height = 0
        self.fps = 0.0
        self.frame_count = 0
        self._fh: BinaryIO | None = None
        self._frames: list[tuple[int, int]] = []
        self._top_down = False
        self._bytes_per_pixel = 3
        self._row_stride = 0
        self._expected_frame_size = 0
        self._closed = False
        try:
            self._fh = self.path.open("rb")
            self._parse()
        except ValueError:
            if self._fh is not None:
                self._fh.close()
                self._fh = None
            self._closed = True
            raise
        except Exception as exc:
            if self._fh is not None:
                self._fh.close()
                self._fh = None
            self._closed = True
            raise ValueError(f"Malformed AVI file {self.path}: {exc}") from exc

    def _parse(self) -> None:
        assert self._fh is not None
        fh = self._fh
        fh.seek(0, 2)
        file_size = fh.tell()
        fh.seek(0)
        header = fh.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"AVI ":
            raise ValueError(f"{self.path} is not a RIFF AVI file.")
        riff_size = struct.unpack_from("<I", header, 4)[0]
        riff_end = min(file_size, 8 + riff_size)
        if riff_end < 12:
            raise ValueError(f"Malformed AVI RIFF header in {self.path}.")

        avih: dict[str, int] = {}
        streams: list[dict[str, object]] = []
        movi_ranges: list[tuple[int, int]] = []

        pos = 12
        while pos + 8 <= riff_end:
            fh.seek(pos)
            hdr = fh.read(8)
            if len(hdr) < 8:
                break
            ckid = hdr[:4]
            cksize = struct.unpack_from("<I", hdr, 4)[0]
            data_pos = pos + 8
            chunk_end = min(data_pos + cksize, file_size)
            if ckid == b"LIST" and cksize >= 4 and data_pos + 4 <= file_size:
                fh.seek(data_pos)
                list_type = fh.read(4)
                if list_type == b"hdrl":
                    avih, streams = _parse_hdrl(fh, data_pos + 4, chunk_end)
                elif list_type == b"movi":
                    movi_ranges.append((data_pos + 4, chunk_end))
            next_pos = data_pos + cksize + (cksize & 1)
            if next_pos <= pos:
                break
            pos = next_pos

        video_stream: dict[str, object] | None = None
        for stream in streams:
            if stream.get("type") == b"vids" and stream.get("strf") is not None:
                video_stream = stream
                break
        if video_stream is None:
            for stream in streams:
                if stream.get("strf") is not None:
                    video_stream = stream
                    break
        if video_stream is None:
            raise ValueError(f"AVI file {self.path} has no video stream header (strf).")

        strf = video_stream.get("strf")
        if not isinstance(strf, dict):
            raise ValueError(f"AVI file {self.path} has an invalid video strf header.")
        width = int(strf.get("width") or 0) or int(avih.get("width") or 0)
        height = int(strf.get("height") or 0) or int(avih.get("height") or 0)
        if width <= 0 or height <= 0:
            raise ValueError(f"AVI file {self.path} has invalid dimensions {width}x{height}.")
        bit_count = int(strf.get("bit_count") or 0)
        compression = int(strf.get("compression") or 0)
        if compression != 0 or bit_count not in (24, 32):
            raise ValueError(
                f"Unsupported AVI video format in {self.path}: bit_count={bit_count}, "
                f"compression={compression}; pure-Python reader requires uncompressed "
                "24-bit BGR (BI_RGB)."
            )

        bytes_per_pixel = bit_count // 8
        row_stride = ((width * bytes_per_pixel + 3) // 4) * 4
        expected_frame_size = row_stride * height

        rate = video_stream.get("rate")
        scale = video_stream.get("scale")
        fps = 0.0
        if isinstance(rate, int) and isinstance(scale, int) and rate > 0 and scale > 0:
            fps = float(rate) / float(scale)
        if fps <= 0.0:
            microsec = int(avih.get("microsec") or 0)
            if microsec > 0:
                fps = 1_000_000.0 / float(microsec)
        if fps <= 0.0:
            fps = 12.0

        frames_db: list[tuple[int, int]] = []
        frames_dc: list[tuple[int, int]] = []
        for start, end in movi_ranges:
            self._scan_movi(fh, start, end, frames_db, frames_dc)
        frames = frames_db if frames_db else frames_dc
        if not frames:
            raise ValueError(f"AVI file {self.path} contains no video frame chunks in its movi list.")
        for _data_pos, size in frames:
            if size < expected_frame_size:
                raise ValueError(
                    f"AVI file {self.path} contains a truncated/compressed frame chunk "
                    f"({size} < {expected_frame_size} bytes); expected uncompressed "
                    f"frames of {expected_frame_size} bytes."
                )

        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.frame_count = len(frames)
        self._frames = frames
        self._top_down = bool(strf.get("top_down", False))
        self._bytes_per_pixel = int(bytes_per_pixel)
        self._row_stride = int(row_stride)
        self._expected_frame_size = int(expected_frame_size)

    def _scan_movi(
        self,
        fh: BinaryIO,
        start: int,
        end: int,
        frames_db: list[tuple[int, int]],
        frames_dc: list[tuple[int, int]],
        depth: int = 0,
    ) -> None:
        if depth > 8:
            return
        pos = start
        while pos + 8 <= end:
            fh.seek(pos)
            hdr = fh.read(8)
            if len(hdr) < 8:
                break
            ckid = hdr[:4]
            cksize = struct.unpack_from("<I", hdr, 4)[0]
            data_pos = pos + 8
            if ckid == b"LIST" and cksize >= 4 and data_pos + 4 <= end:
                fh.seek(data_pos)
                list_type = fh.read(4)
                if list_type in (b"rec ", b"movi"):
                    self._scan_movi(
                        fh,
                        data_pos + 4,
                        min(data_pos + cksize, end),
                        frames_db,
                        frames_dc,
                        depth + 1,
                    )
            elif ckid == b"00db":
                frames_db.append((data_pos, int(cksize)))
            elif ckid == b"00dc":
                frames_dc.append((data_pos, int(cksize)))
            next_pos = data_pos + cksize + (cksize & 1)
            if next_pos <= pos:
                break
            pos = next_pos

    @property
    def closed(self) -> bool:
        return self._closed

    def read_frame(self, index: int) -> np.ndarray:
        """Read frame ``index`` as a top-down ``uint8`` RGB array ``(H, W, 3)``."""
        if self._closed or self._fh is None:
            raise ValueError("Cannot read from a closed VideoReader.")
        if not isinstance(index, (int, np.integer)):
            raise TypeError(f"Frame index must be an integer, got {type(index).__name__}.")
        idx = int(index)
        if idx < 0:
            idx += self.frame_count
        if idx < 0 or idx >= self.frame_count:
            raise IndexError(
                f"Frame index {index} out of range for video with {self.frame_count} frames."
            )
        data_pos, size = self._frames[idx]
        if size < self._expected_frame_size:
            raise ValueError(
                f"Frame {idx} chunk too small ({size} < {self._expected_frame_size} bytes)."
            )
        self._fh.seek(data_pos)
        raw = self._fh.read(self._expected_frame_size)
        if len(raw) < self._expected_frame_size:
            raise ValueError(f"Unexpected end-of-file while reading frame {idx} of {self.path}.")
        rows = np.frombuffer(raw, dtype=np.uint8, count=self.height * self._row_stride)
        rows = rows.reshape(self.height, self._row_stride)
        pixels = rows[:, : self.width * self._bytes_per_pixel].reshape(
            self.height, self.width, self._bytes_per_pixel
        )
        if self._bytes_per_pixel == 3:
            rgb = pixels[..., ::-1]
        else:
            rgb = pixels[..., 2::-1]
        if not self._top_down:
            rgb = rgb[::-1, :, :]
        return np.array(rgb, dtype=np.uint8, copy=True, order="C")

    def iter_frames(
        self,
        start: int = 0,
        stop: int | None = None,
        step: int = 1,
    ) -> Iterator[np.ndarray]:
        """Yield frames using Python slice semantics (``step`` must be non-zero)."""
        norm_start, norm_stop, norm_step = slice(start, stop, step).indices(self.frame_count)
        for idx in range(norm_start, norm_stop, norm_step):
            yield self.read_frame(idx)

    def close(self) -> None:
        """Close the underlying file handle (idempotent)."""
        if self._closed:
            return
        self._closed = True
        fh = self._fh
        self._fh = None
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass

    def __len__(self) -> int:
        return self.frame_count

    def __iter__(self) -> Iterator[np.ndarray]:
        return self.iter_frames()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass


# Optional Non-AVI Backends ------------------------------------------------------------------------

class _Cv2VideoReader:
    """Optional OpenCV-backed reader used only when installed and AVI parsing fails."""

    def __init__(self, path: Path) -> None:
        import cv2  # type: ignore[import-not-found]

        self._cv2 = cv2
        self.path = Path(path)
        self._closed = False
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            self._cap.release()
            raise ValueError(f"OpenCV could not open {self.path}")
        self.width = int(round(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        self.height = int(round(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        self.fps = fps if fps > 0 else 30.0
        count = int(round(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if self.width <= 0 or self.height <= 0:
            self._cap.release()
            raise ValueError(f"OpenCV reported invalid dimensions for {self.path}")
        if count <= 0:
            count = 0
            while True:
                ok, _frame = self._cap.read()
                if not ok:
                    break
                count += 1
            self._cap.release()
            self._cap = cv2.VideoCapture(str(self.path))
            if not self._cap.isOpened():
                raise ValueError(f"OpenCV could not reopen {self.path}")
        self.frame_count = int(count)
        if self.frame_count <= 0:
            self._cap.release()
            raise ValueError(f"Video {self.path} has no frames.")

    def read_frame(self, index: int) -> np.ndarray:
        cv2 = self._cv2
        if self._closed:
            raise ValueError("Cannot read from a closed VideoReader.")
        idx = int(index)
        if idx < 0:
            idx += self.frame_count
        if idx < 0 or idx >= self.frame_count:
            raise IndexError(f"Frame index {index} out of range for {self.frame_count} frames.")
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise IndexError(f"OpenCV failed to read frame {idx} from {self.path}.")
        if frame.ndim == 2:
            frame = np.repeat(frame[:, :, None], 3, axis=2)
        elif frame.shape[2] == 4:
            frame = frame[:, :, :3]
        return np.ascontiguousarray(frame[:, :, ::-1]).copy()

    def iter_frames(self, start: int = 0, stop: int | None = None, step: int = 1) -> Iterator[np.ndarray]:
        norm_start, norm_stop, norm_step = slice(start, stop, step).indices(self.frame_count)
        for idx in range(norm_start, norm_stop, norm_step):
            yield self.read_frame(idx)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._cap.release()
        except Exception:
            pass

    def __len__(self) -> int:
        return self.frame_count

    def __iter__(self) -> Iterator[np.ndarray]:
        return self.iter_frames()

    def __enter__(self) -> "_Cv2VideoReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class _ImageioVideoReader:
    """Optional ImageIO-backed reader used only when installed and AVI parsing fails."""

    def __init__(self, path: Path) -> None:
        import imageio.v3 as iio  # type: ignore[import-not-found]

        self.path = Path(path)
        self._closed = False
        frames: list[np.ndarray] = []
        for raw in iio.imiter(str(self.path)):
            arr = np.asarray(raw)
            if arr.ndim == 2:
                arr = np.repeat(arr[:, :, None], 3, axis=2)
            elif arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[:, :, :3]
            elif arr.ndim != 3 or arr.shape[2] < 3:
                raise ValueError(f"Unsupported frame shape {arr.shape} from imageio.")
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            frames.append(np.array(arr[:, :, :3], dtype=np.uint8, copy=True, order="C"))
        if not frames:
            raise ValueError(f"ImageIO read no frames from {self.path}.")
        self._frames = frames
        self.height, self.width = int(frames[0].shape[0]), int(frames[0].shape[1])
        self.frame_count = len(frames)
        fps = 30.0
        try:
            meta = iio.immeta(str(self.path))
            if isinstance(meta, dict) and meta.get("fps"):
                fps = float(meta["fps"])
        except Exception:
            pass
        self.fps = fps if fps > 0 else 30.0

    def read_frame(self, index: int) -> np.ndarray:
        if self._closed:
            raise ValueError("Cannot read from a closed VideoReader.")
        idx = int(index)
        if idx < 0:
            idx += self.frame_count
        if idx < 0 or idx >= self.frame_count:
            raise IndexError(f"Frame index {index} out of range for {self.frame_count} frames.")
        return self._frames[idx].copy()

    def iter_frames(self, start: int = 0, stop: int | None = None, step: int = 1) -> Iterator[np.ndarray]:
        norm_start, norm_stop, norm_step = slice(start, stop, step).indices(self.frame_count)
        for idx in range(norm_start, norm_stop, norm_step):
            yield self.read_frame(idx)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._frames = []

    def __len__(self) -> int:
        return self.frame_count

    def __iter__(self) -> Iterator[np.ndarray]:
        return self.iter_frames()

    def __enter__(self) -> "_ImageioVideoReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# Public Video Helpers -----------------------------------------------------------------------------

def open_video_reader(path: str | Path) -> VideoReader:
    """Open a video file, preferring the built-in pure-Python AVI reader.

    Falls back to OpenCV or ImageIO if installed for other containers/codecs;
    otherwise raises a clear ``ValueError`` describing the unsupported format.
    """
    video_path = Path(path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    try:
        return VideoReader(video_path)
    except ValueError as avi_error:
        errors = [f"built-in AVI reader: {avi_error}"]
        for backend in (_Cv2VideoReader, _ImageioVideoReader):
            try:
                return backend(video_path)  # type: ignore[return-value]
            except ImportError as exc:
                errors.append(f"{backend.__name__}: unavailable ({exc})")
            except Exception as exc:
                errors.append(f"{backend.__name__}: {exc}")
        raise ValueError(
            f"Unable to read video {video_path}. The built-in reader supports only "
            "uncompressed 24-bit BGR AVI files; install opencv-python or imageio for "
            f"other containers/codecs. Details: {'; '.join(errors)}"
        ) from avi_error


def open_video_writer(path: str | Path, width: int, height: int, fps: float) -> VideoWriter:
    """Create an uncompressed 24-bit BGR AVI writer, creating parent directories."""
    return VideoWriter(path, width, height, fps)


def resize_nearest(frame: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Resize ``frame`` to ``(out_h, out_w)`` with nearest-neighbor sampling."""
    arr = np.asarray(frame)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D frame, got shape {arr.shape}.")
    out_w = int(out_w)
    out_h = int(out_h)
    if out_w <= 0 or out_h <= 0:
        raise ValueError(f"Output size must be positive, got {out_w}x{out_h}.")
    in_h, in_w = arr.shape[:2]
    if in_h <= 0 or in_w <= 0:
        raise ValueError(f"Input frame has invalid shape {arr.shape}.")
    ys = (np.arange(out_h, dtype=np.int64) * in_h) // out_h
    xs = (np.arange(out_w, dtype=np.int64) * in_w) // out_w
    resized = arr[ys[:, None], xs[None, :]]
    return np.ascontiguousarray(resized)


def to_model_input(frame: np.ndarray, size: int = 64) -> np.ndarray:
    """Convert an RGB frame to float32 NCHW model input ``[1, 3, size, size]`` in 0..1."""
    size = int(size)
    if size <= 0:
        raise ValueError(f"Model input size must be positive, got {size}.")
    rgb = _as_rgb_uint8(frame)
    scaled = resize_nearest(rgb, size, size)
    tensor = scaled.astype(np.float32) / np.float32(255.0)
    nchw = np.transpose(tensor, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(nchw, dtype=np.float32)


def frame_to_ppm_bytes(frame: np.ndarray) -> bytes:
    """Encode an RGB frame as binary PPM (P6) bytes for ``tkinter.PhotoImage(data=...)``."""
    rgb = _as_rgb_uint8(frame)
    height, width = rgb.shape[:2]
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    return header + np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()


__all__ = [
    "VideoReader",
    "VideoWriter",
    "frame_to_ppm_bytes",
    "open_video_reader",
    "open_video_writer",
    "resize_nearest",
    "to_model_input",
]
