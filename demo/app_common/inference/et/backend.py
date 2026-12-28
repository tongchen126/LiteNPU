#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""ctypes bridge to the standalone ExecuTorch `LiteNPUBackend` adapter.

`et_bridge.cpp` wraps `litenpu::executorch::LiteNPUBackend` from
``adapters/executorch/litenpu_et_backend.cpp`` compiled without ExecuTorch
headers. It is linked against the target hardware build's ``liblitenpu.a``
(with ``--whole-archive`` so the Linux NPU backend auto-registers) and loaded
through :mod:`ctypes`, giving Python fast in-process access to the exact
ETLT delegate init/execute path used by the ExecuTorch runtime. Python demo
code executes models only through ONNX Runtime or this ExecuTorch adapter and
never calls the lower-level C runtime API directly.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from typing import Any

import numpy as np

from ..common.paths import (
    REPO_ROOT,
    default_work_dir,
    resolve_hw_dir,
)

ET_DIR: Path = Path(__file__).resolve().parent
ADAPTER_DIR: Path = REPO_ROOT / "adapters" / "executorch"
ADAPTER_COMMON_DIR: Path = REPO_ROOT / "adapters" / "common"
DRIVER_INCLUDE_DIR: Path = REPO_ROOT / "driver" / "include"

BRIDGE_SOURCE: Path = ET_DIR / "et_bridge.cpp"
ADAPTER_SOURCE: Path = ADAPTER_DIR / "litenpu_et_backend.cpp"
ADAPTER_HEADER: Path = ADAPTER_DIR / "litenpu_et_backend.h"
ADAPTER_IO_HEADER: Path = ADAPTER_COMMON_DIR / "litenpu_adapter_io.h"

BRIDGE_LIBRARY_NAME: str = "liblitenpu_et_bridge.so"
BRIDGE_STAMP_NAME: str = "liblitenpu_et_bridge.stamp.json"
BRIDGE_BUILD_SCHEMA_VERSION: int = 1

FALLBACK_POLICY_CODES: dict[str, int] = {
    "auto": 0,
    "auto_cpu": 0,
    "disabled": 1,
    "force_cpu": 2,
}
FALLBACK_POLICIES: tuple[str, ...] = ("auto_cpu", "disabled", "force_cpu")
DEFAULT_DEVICE_URI: str = "npu://0"
DEFAULT_FALLBACK_POLICY: str = "auto_cpu"

# Public `litenpu.h` `litenpu_dtype_t` codes (returned by bridge io_info).
LITENPU_DTYPE_INT8 = 1
LITENPU_DTYPE_UINT8 = 2
LITENPU_DTYPE_INT32 = 4
LITENPU_DTYPE_FP32 = 9
LITENPU_ERR_HAL_TIMEOUT = -13
LITENPU_DTYPE_NAMES: dict[int, str] = {
    1: "INT8",
    2: "UINT8",
    3: "INT16",
    4: "INT32",
    5: "INT4",
    6: "UINT4",
    7: "FP16",
    8: "BF16",
    9: "FP32",
}


class LitenpuAsyncHandle(ctypes.Structure):
    """``litenpu_async_handle_t`` (32 bytes, frozen public ABI)."""

    _fields_ = [
        ("handle_id", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 3),
    ]


if ctypes.sizeof(LitenpuAsyncHandle) != 32:
    raise ImportError(
        f"ABI layout mismatch for LitenpuAsyncHandle: ctypes size "
        f"{ctypes.sizeof(LitenpuAsyncHandle)} != expected 32."
    )


_LIB_CACHE: dict[tuple[str, int, int], ctypes.CDLL] = {}


def _resolve_hw_path(hw_dir: str | Path) -> Path:
    """Resolve a hardware build directory (or a csr.csv path) without requiring csr.csv here."""
    path = Path(hw_dir).expanduser()
    if path.is_file() and path.name.lower().endswith(".csv"):
        return resolve_hw_dir(path)
    if not path.is_absolute():
        path = Path.cwd() / path
    path = path.resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"LiteNPU hardware build directory not found: {path}")
    return path


def _bridge_stamp_payload(hw_path: Path, lib_path: Path) -> dict[str, Any]:
    inputs = [
        BRIDGE_SOURCE,
        ADAPTER_SOURCE,
        ADAPTER_HEADER,
        ADAPTER_IO_HEADER,
        lib_path,
    ]
    entries: list[dict[str, Any]] = []
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required ExecuTorch bridge build input not found: {path}"
            )
        stat = path.stat()
        entries.append(
            {
                "path": str(path.resolve()),
                "mtime_ns": int(stat.st_mtime_ns),
                "size": int(stat.st_size),
            }
        )
    return {
        "schema": BRIDGE_BUILD_SCHEMA_VERSION,
        "hw_dir": str(hw_path.resolve()),
        "lib": str(lib_path.resolve()),
        "inputs": entries,
    }


def ensure_bridge_library(
    hw_dir: str | Path,
    work_dir: str | Path | None = None,
    *,
    rebuild: bool = False,
) -> Path:
    """Build (when missing/stale) and return ``liblitenpu_et_bridge.so``.

    The shared library compiles ``et_bridge.cpp`` and the standalone adapter
    ``litenpu_et_backend.cpp`` (without ``EXECUTORCH_HEADER_AVAILABLE``) and
    links ``<hw_dir>/liblitenpu.a`` inside ``--whole-archive``. Output lives at
    ``<work_dir>/et_bridge/liblitenpu_et_bridge.so``.
    """
    hw_path = _resolve_hw_path(hw_dir)
    lib_path = hw_path / "liblitenpu.a"
    if not lib_path.is_file():
        raise FileNotFoundError(
            f"LiteNPU static driver library not found: {lib_path}. Build the driver "
            "archive (e.g. `make -C driver OUT_DIR=<hw_dir>`) or pass --driver-dir / "
            "--csr-csv pointing at a hardware build directory containing liblitenpu.a."
        )

    wd = default_work_dir() if work_dir is None else Path(work_dir).expanduser()
    if not wd.is_absolute():
        wd = (Path.cwd() / wd).resolve()
    else:
        wd = wd.resolve()
    bridge_dir = wd / "et_bridge"
    bridge_dir.mkdir(parents=True, exist_ok=True)
    output_path = bridge_dir / BRIDGE_LIBRARY_NAME
    stamp_path = bridge_dir / BRIDGE_STAMP_NAME

    stamp_payload = _bridge_stamp_payload(hw_path, lib_path)
    stamp_text = json.dumps(stamp_payload, sort_keys=True, indent=2)

    if not rebuild and output_path.is_file() and output_path.stat().st_size > 0:
        try:
            existing = stamp_path.read_text(encoding="utf-8")
        except OSError:
            existing = ""
        if existing == stamp_text:
            return output_path

    cxx = shutil.which("g++") or "g++"
    tmp_output = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    cmd = [
        cxx,
        "-std=c++17",
        "-O2",
        "-fPIC",
        "-shared",
        "-I",
        str(DRIVER_INCLUDE_DIR),
        "-I",
        str(ADAPTER_DIR),
        "-I",
        str(ADAPTER_COMMON_DIR),
        str(BRIDGE_SOURCE),
        str(ADAPTER_SOURCE),
        "-Wl,--whole-archive",
        str(lib_path),
        "-Wl,--no-whole-archive",
        "-pthread",
        "-lm",
        "-o",
        str(tmp_output),
    ]
    try:
        proc = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        print(
            "[et-bridge] compilation failed\n"
            f"command: {' '.join(cmd)}\n"
            f"stdout:\n{stdout}\n"
            f"stderr:\n{stderr}",
            file=sys.stderr,
        )
        try:
            if tmp_output.exists():
                tmp_output.unlink()
        except OSError:
            pass
        raise RuntimeError(
            f"Failed to build ExecuTorch bridge library {output_path} "
            f"(g++ rc={exc.returncode}). Command: {' '.join(cmd)}\n"
            f"stdout:\n{stdout}\nstderr:\n{stderr}"
        ) from exc
    except FileNotFoundError as exc:
        print(
            f"[et-bridge] compiler not found: {cxx} (command: {' '.join(cmd)})",
            file=sys.stderr,
        )
        try:
            if tmp_output.exists():
                tmp_output.unlink()
        except OSError:
            pass
        raise RuntimeError(
            f"Failed to build ExecuTorch bridge library {output_path}: C++ compiler "
            f"not found ({cxx!r}). Ensure g++ is installed and on PATH."
        ) from exc

    if not tmp_output.is_file() or tmp_output.stat().st_size == 0:
        try:
            if tmp_output.exists():
                tmp_output.unlink()
        except OSError:
            pass
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"ExecuTorch bridge build produced no output at {tmp_output}: {detail}"
        )
    os.replace(tmp_output, output_path)

    tmp_stamp = stamp_path.with_name(f".{stamp_path.name}.{os.getpid()}.tmp")
    try:
        tmp_stamp.write_text(stamp_text, encoding="utf-8")
        os.replace(tmp_stamp, stamp_path)
    finally:
        try:
            if tmp_stamp.exists():
                tmp_stamp.unlink()
        except OSError:
            pass
    return output_path


def _configure_library(lib: ctypes.CDLL) -> None:
    c_void_p = ctypes.c_void_p
    c_size_t = ctypes.c_size_t
    c_int = ctypes.c_int
    c_uint32 = ctypes.c_uint32
    c_int64 = ctypes.c_int64
    c_float = ctypes.c_float
    c_int32 = ctypes.c_int32
    p_uint32 = ctypes.POINTER(c_uint32)
    p_int64 = ctypes.POINTER(c_int64)
    p_float = ctypes.POINTER(c_float)
    p_int32 = ctypes.POINTER(c_int32)
    p_size_t = ctypes.POINTER(c_size_t)

    lib.litenpu_et_bridge_open.argtypes = [c_void_p, c_size_t, ctypes.c_char_p, c_int]
    lib.litenpu_et_bridge_open.restype = c_void_p

    lib.litenpu_et_bridge_close.argtypes = [c_void_p]
    lib.litenpu_et_bridge_close.restype = None

    lib.litenpu_et_bridge_last_error.argtypes = [c_void_p]
    lib.litenpu_et_bridge_last_error.restype = ctypes.c_char_p

    lib.litenpu_et_bridge_io_info.argtypes = [
        c_void_p,
        p_uint32,
        p_uint32,
        p_uint32,
        p_uint32,
        p_int64,
        p_uint32,
        p_int64,
        p_uint32,
    ]
    lib.litenpu_et_bridge_io_info.restype = c_int

    lib.litenpu_et_bridge_run_f32.argtypes = [
        c_void_p,
        p_float,
        c_size_t,
        p_int64,
        c_uint32,
        p_float,
        c_size_t,
        p_int64,
        c_uint32,
        p_size_t,
    ]
    lib.litenpu_et_bridge_run_f32.restype = c_int

    lib.litenpu_et_bridge_run_i32.argtypes = [
        c_void_p,
        p_int32,
        c_size_t,
        p_int64,
        c_uint32,
        p_float,
        c_size_t,
        p_int64,
        c_uint32,
        p_size_t,
    ]
    lib.litenpu_et_bridge_run_i32.restype = c_int

    p_async_handle = ctypes.POINTER(LitenpuAsyncHandle)
    if hasattr(lib, "litenpu_et_bridge_run_async_f32"):
        lib.litenpu_et_bridge_run_async_f32.argtypes = [
            c_void_p,
            p_float,
            c_size_t,
            p_int64,
            c_uint32,
            p_float,
            c_size_t,
            p_int64,
            c_uint32,
            p_size_t,
            p_async_handle,
        ]
        lib.litenpu_et_bridge_run_async_f32.restype = c_int
    if hasattr(lib, "litenpu_et_bridge_run_async_i32"):
        lib.litenpu_et_bridge_run_async_i32.argtypes = [
            c_void_p,
            p_int32,
            c_size_t,
            p_int64,
            c_uint32,
            p_float,
            c_size_t,
            p_int64,
            c_uint32,
            p_size_t,
            p_async_handle,
        ]
        lib.litenpu_et_bridge_run_async_i32.restype = c_int
    if hasattr(lib, "litenpu_et_bridge_poll"):
        lib.litenpu_et_bridge_poll.argtypes = [c_void_p, p_async_handle]
        lib.litenpu_et_bridge_poll.restype = c_int
    if hasattr(lib, "litenpu_et_bridge_wait"):
        lib.litenpu_et_bridge_wait.argtypes = [c_void_p, p_async_handle, c_uint32]
        lib.litenpu_et_bridge_wait.restype = c_int
    if hasattr(lib, "litenpu_et_bridge_cancel"):
        lib.litenpu_et_bridge_cancel.argtypes = [c_void_p, p_async_handle]
        lib.litenpu_et_bridge_cancel.restype = c_int

    if hasattr(lib, "litenpu_et_bridge_last_open_error"):
        lib.litenpu_et_bridge_last_open_error.argtypes = []
        lib.litenpu_et_bridge_last_open_error.restype = ctypes.c_char_p
    if hasattr(lib, "litenpu_et_bridge_last_open_rc"):
        lib.litenpu_et_bridge_last_open_rc.argtypes = []
        lib.litenpu_et_bridge_last_open_rc.restype = c_int


def load_bridge_library(library_path: str | Path) -> ctypes.CDLL:
    """Load a built ``liblitenpu_et_bridge.so`` and configure ctypes signatures."""
    path = Path(library_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"ExecuTorch bridge library not found: {path}")
    stat = path.stat()
    key = (str(path), int(stat.st_mtime_ns), int(stat.st_size))
    lib = _LIB_CACHE.get(key)
    if lib is None:
        try:
            lib = ctypes.CDLL(str(path))
        except OSError as exc:
            raise RuntimeError(
                f"Failed to load ExecuTorch bridge library {path}: {exc}"
            ) from exc
        _configure_library(lib)
        _LIB_CACHE[key] = lib
    return lib


def _decode_c_string(raw: bytes | str | None) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def _normalize_fallback_policy(fallback_policy: str) -> tuple[str, int]:
    key = str(fallback_policy).strip().lower()
    if key == "auto":
        key = "auto_cpu"
    if key not in FALLBACK_POLICIES:
        raise ValueError(
            f"Unsupported fallback_policy {fallback_policy!r}; expected one of "
            f"{', '.join(FALLBACK_POLICIES)}."
        )
    return key, FALLBACK_POLICY_CODES[key]


def _normalize_input_dtype(input_dtype: str) -> str:
    key = str(input_dtype).strip().lower()
    if key in ("float32", "float", "f32", "fp32"):
        return "float32"
    if key in ("int32", "int", "i32"):
        return "int32"
    raise ValueError(
        f"Unsupported input_dtype {input_dtype!r}; expected 'float32' or 'int32'."
    )


class EtAsyncResult:
    """Handle returned by :meth:`EtModel.run_async`.

    The actual ``LiteNPUBackend::execute_async`` / ``poll`` / ``wait`` calls
    run on one of ``EtModel``'s persistent worker threads because the adapter
    owns async handles in a per-calling-thread execution context (TLS). Waiting
    here returns the float32 output array in frame order and releases the
    worker for the next request.
    """

    def __init__(
        self,
        model: "EtModel",
        future: Future,
        cancel_event: threading.Event,
    ) -> None:
        self._model = model
        self._future = future
        self._cancel_event = cancel_event

    def wait(self, timeout: float | None = None) -> np.ndarray:
        """Wait for completion and return the float32 output array."""
        try:
            if timeout is None:
                return self._future.result()
            return self._future.result(timeout=float(timeout))
        finally:
            if self._future.done():
                self._model._forget_future(self._future)

    def cancel(self) -> bool:
        """Request best-effort cancellation.

        Queued requests are cancelled directly via the future; already-running
        requests are signalled via the cancel event and the worker attempts the
        native ``cancel`` on its owning TLS context at its next wait timeout.
        Returns ``True`` when cancellation was requested (request was still
        pending) and ``False`` if the request had already completed.
        """
        if self._future.done():
            return False
        self._cancel_event.set()
        try:
            self._future.cancel()
        except Exception:
            pass
        return True


class EtModel:
    """Single-input/single-output LPU model executed through `LiteNPUBackend`."""

    def __init__(
        self,
        blob_path: str | Path,
        *,
        hw_dir: str | Path,
        device_uri: str = DEFAULT_DEVICE_URI,
        fallback_policy: str = DEFAULT_FALLBACK_POLICY,
        input_shape: tuple[int, ...],
        output_shape: tuple[int, ...],
        work_dir: str | Path | None = None,
        rebuild_bridge: bool = False,
        input_dtype: str = "float32",
        async_workers: int = 4,
    ) -> None:
        self._closed = True
        self._handle: int | None = None
        self._lib: ctypes.CDLL | None = None
        self._blob = b""
        self._buf: Any = None
        self.io_info: dict[str, Any] | None = None
        self._async_workers = int(async_workers)
        if self._async_workers < 1 or self._async_workers > 4:
            raise ValueError(
                f"async_workers must be in [1, 4], got {async_workers!r}."
            )
        self._executor: ThreadPoolExecutor | None = None
        self._executor_lock = threading.Lock()
        self._pending_requests: dict[Future, threading.Event] = {}

        self.blob_path = Path(blob_path).expanduser().resolve()
        if not self.blob_path.is_file():
            raise FileNotFoundError(f"ExecuTorch delegate blob not found: {self.blob_path}")
        self.hw_dir = _resolve_hw_path(hw_dir)
        self.work_dir = (
            default_work_dir()
            if work_dir is None
            else Path(work_dir).expanduser().resolve()
        )
        self.input_shape = tuple(int(d) for d in input_shape)
        self.output_shape = tuple(int(d) for d in output_shape)
        if not self.input_shape or any(d <= 0 for d in self.input_shape):
            raise ValueError(f"input_shape must contain positive dimensions, got {input_shape!r}")
        if not self.output_shape or any(d <= 0 for d in self.output_shape):
            raise ValueError(f"output_shape must contain positive dimensions, got {output_shape!r}")
        self.input_dtype = _normalize_input_dtype(input_dtype)
        self.device_uri = "" if device_uri is None else str(device_uri).strip()
        policy_name, policy_code = _normalize_fallback_policy(fallback_policy)
        self.fallback_policy = policy_name
        self.fallback_policy_code = policy_code

        self.bridge_path = ensure_bridge_library(
            self.hw_dir, self.work_dir, rebuild=bool(rebuild_bridge)
        )
        self._lib = load_bridge_library(self.bridge_path)

        blob = self.blob_path.read_bytes()
        if not blob:
            raise ValueError(f"ExecuTorch delegate blob is empty: {self.blob_path}")
        self._blob = blob
        self._buf = ctypes.create_string_buffer(blob, len(blob))
        uri_bytes = self.device_uri.encode("utf-8") if self.device_uri else None
        handle = self._lib.litenpu_et_bridge_open(
            ctypes.cast(self._buf, ctypes.c_void_p),
            ctypes.c_size_t(len(blob)),
            uri_bytes,
            ctypes.c_int(self.fallback_policy_code),
        )
        if not handle:
            rc_value: int | None = None
            open_fn = getattr(self._lib, "litenpu_et_bridge_last_open_rc", None)
            if open_fn is not None:
                try:
                    rc_value = int(open_fn())
                except Exception:
                    rc_value = None
            err_text = ""
            err_fn = getattr(self._lib, "litenpu_et_bridge_last_open_error", None)
            if err_fn is not None:
                try:
                    err_text = _decode_c_string(err_fn())
                except Exception:
                    err_text = ""
            rc_part = f"rc={rc_value} " if rc_value is not None else ""
            raise RuntimeError(
                f"Failed to open ExecuTorch LiteNPU model {self.blob_path} "
                f"({rc_part}device={self.device_uri or 'auto'}, "
                f"fallback_policy={self.fallback_policy}): {err_text or 'unknown error'}"
            )
        self._handle = int(handle)
        self._closed = False
        try:
            self._init_after_open()
        except Exception:
            self.close()
            raise

    def _init_after_open(self) -> None:
        assert self._lib is not None and self._handle is not None
        num_in = ctypes.c_uint32(0)
        num_out = ctypes.c_uint32(0)
        in_dtype = ctypes.c_uint32(0)
        out_dtype = ctypes.c_uint32(0)
        in_shape = (ctypes.c_int64 * 6)()
        out_shape = (ctypes.c_int64 * 6)()
        in_ndim = ctypes.c_uint32(0)
        out_ndim = ctypes.c_uint32(0)
        rc = int(
            self._lib.litenpu_et_bridge_io_info(
                ctypes.c_void_p(self._handle),
                ctypes.byref(num_in),
                ctypes.byref(num_out),
                ctypes.byref(in_dtype),
                ctypes.byref(out_dtype),
                in_shape,
                ctypes.byref(in_ndim),
                out_shape,
                ctypes.byref(out_ndim),
            )
        )
        if rc < 0:
            raise RuntimeError(
                f"Failed to query ExecuTorch model IO info for {self.blob_path} (rc={rc})."
            )
        if int(num_in.value) != 1 or int(num_out.value) != 1:
            raise RuntimeError(
                f"EtModel supports single-input/single-output models; {self.blob_path} "
                f"reports {int(num_in.value)} input(s) and {int(num_out.value)} output(s)."
            )
        actual_in_shape = tuple(int(in_shape[i]) for i in range(int(in_ndim.value)))
        actual_out_shape = tuple(int(out_shape[i]) for i in range(int(out_ndim.value)))
        if actual_in_shape != self.input_shape:
            raise ValueError(
                f"Input shape mismatch for {self.blob_path}: model reports "
                f"{actual_in_shape}, expected {self.input_shape}."
            )
        if actual_out_shape != self.output_shape:
            raise ValueError(
                f"Output shape mismatch for {self.blob_path}: model reports "
                f"{actual_out_shape}, expected {self.output_shape}."
            )

        info_in_dtype = int(in_dtype.value)
        info_out_dtype = int(out_dtype.value)
        view_in_code = (
            LITENPU_DTYPE_FP32 if self.input_dtype == "float32" else LITENPU_DTYPE_INT32
        )
        compatible_input = (
            view_in_code == info_in_dtype
            or (
                view_in_code == LITENPU_DTYPE_FP32
                and info_in_dtype in (LITENPU_DTYPE_INT8, LITENPU_DTYPE_UINT8, LITENPU_DTYPE_FP32)
            )
        )
        if not compatible_input:
            raise RuntimeError(
                f"Input dtype mismatch for {self.blob_path}: host view dtype is "
                f"{LITENPU_DTYPE_NAMES.get(view_in_code, view_in_code)}, model IO dtype is "
                f"{LITENPU_DTYPE_NAMES.get(info_in_dtype, info_in_dtype)}."
            )
        if info_out_dtype not in (
            LITENPU_DTYPE_INT8,
            LITENPU_DTYPE_UINT8,
            LITENPU_DTYPE_FP32,
        ):
            raise RuntimeError(
                f"Unsupported output dtype for {self.blob_path}: model IO dtype is "
                f"{LITENPU_DTYPE_NAMES.get(info_out_dtype, info_out_dtype)}; EtModel "
                "returns float32 outputs and supports INT8/UINT8/FP32 model outputs."
            )

        self.input_model_dtype = info_in_dtype
        self.input_model_dtype_name = LITENPU_DTYPE_NAMES.get(info_in_dtype, str(info_in_dtype))
        self.output_model_dtype = info_out_dtype
        self.output_model_dtype_name = LITENPU_DTYPE_NAMES.get(
            info_out_dtype, str(info_out_dtype)
        )
        self.io_info = {
            "num_inputs": int(num_in.value),
            "num_outputs": int(num_out.value),
            "input_dtype": info_in_dtype,
            "input_dtype_name": self.input_model_dtype_name,
            "input_shape": actual_in_shape,
            "input_ndim": int(in_ndim.value),
            "output_dtype": info_out_dtype,
            "output_dtype_name": self.output_model_dtype_name,
            "output_shape": actual_out_shape,
            "output_ndim": int(out_ndim.value),
        }

        self._in_shape_c = (ctypes.c_int64 * len(self.input_shape))(*self.input_shape)
        self._out_shape_c = (ctypes.c_int64 * len(self.output_shape))(*self.output_shape)
        self._in_elems = int(np.prod(self.input_shape, dtype=np.int64))
        self._out_elems = int(np.prod(self.output_shape, dtype=np.int64))

    @property
    def closed(self) -> bool:
        return bool(self._closed) or self._handle is None

    def last_error(self) -> str:
        """Return the current `LiteNPUBackend::last_error` snapshot (already copied)."""
        handle = self._handle
        lib = self._lib
        if handle is None or lib is None:
            return ""
        try:
            raw = lib.litenpu_et_bridge_last_error(ctypes.c_void_p(handle))
        except Exception:
            return ""
        return _decode_c_string(raw)

    def _prepare_input(self, input_array: np.ndarray) -> np.ndarray:
        if self.closed:
            raise RuntimeError("EtModel is closed.")
        if self.input_dtype == "float32":
            arr = np.ascontiguousarray(input_array, dtype=np.float32)
        else:
            arr = np.ascontiguousarray(input_array, dtype=np.int32)
        if tuple(arr.shape) != self.input_shape:
            raise ValueError(
                f"Input shape mismatch: got {tuple(arr.shape)}, expected {self.input_shape} "
                f"({self.input_dtype})."
            )
        if int(arr.size) != self._in_elems:
            raise ValueError(
                f"Input element count mismatch: got {int(arr.size)}, expected {self._in_elems}."
            )
        return arr

    def _forget_future(self, future: Future) -> None:
        lock = getattr(self, "_executor_lock", None)
        if lock is None:
            return
        with lock:
            pending = getattr(self, "_pending_requests", None)
            if pending is not None:
                pending.pop(future, None)

    def run(self, input_array: np.ndarray) -> np.ndarray:
        """Run one inference and return the float32 output reshaped to ``output_shape``."""
        if self.closed:
            raise RuntimeError("EtModel is closed.")
        assert self._lib is not None and self._handle is not None
        arr = self._prepare_input(input_array)

        out = np.zeros(self.output_shape, dtype=np.float32)
        out_elems_out = ctypes.c_size_t(0)
        out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if self.input_dtype == "float32":
            in_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            rc = int(
                self._lib.litenpu_et_bridge_run_f32(
                    ctypes.c_void_p(self._handle),
                    in_ptr,
                    ctypes.c_size_t(int(arr.size)),
                    self._in_shape_c,
                    ctypes.c_uint32(len(self.input_shape)),
                    out_ptr,
                    ctypes.c_size_t(int(out.size)),
                    self._out_shape_c,
                    ctypes.c_uint32(len(self.output_shape)),
                    ctypes.byref(out_elems_out),
                )
            )
        else:
            in_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            rc = int(
                self._lib.litenpu_et_bridge_run_i32(
                    ctypes.c_void_p(self._handle),
                    in_ptr,
                    ctypes.c_size_t(int(arr.size)),
                    self._in_shape_c,
                    ctypes.c_uint32(len(self.input_shape)),
                    out_ptr,
                    ctypes.c_size_t(int(out.size)),
                    self._out_shape_c,
                    ctypes.c_uint32(len(self.output_shape)),
                    ctypes.byref(out_elems_out),
                )
            )
        if rc != 0:
            detail = self.last_error()
            raise RuntimeError(
                f"ExecuTorch LiteNPU inference failed (rc={rc}): "
                f"{detail or 'unknown error'}"
            )
        if int(out_elems_out.value) != int(out.size):
            raise RuntimeError(
                f"ExecuTorch LiteNPU bridge returned {int(out_elems_out.value)} output "
                f"elements, expected {int(out.size)}."
            )
        return out

    def _run_async_on_worker(
        self,
        arr: np.ndarray,
        out: np.ndarray,
        cancel_event: threading.Event,
    ) -> np.ndarray:
        """Worker-thread body: submit ``execute_async`` and wait on this TLS context."""
        lib = self._lib
        handle = self._handle
        if lib is None or handle is None:
            raise RuntimeError("EtModel is closed.")
        submit_fn = getattr(lib, "litenpu_et_bridge_run_async_f32", None)
        if self.input_dtype != "float32":
            submit_fn = getattr(lib, "litenpu_et_bridge_run_async_i32", None)
        wait_fn = getattr(lib, "litenpu_et_bridge_wait", None)
        cancel_fn = getattr(lib, "litenpu_et_bridge_cancel", None)
        if submit_fn is None or wait_fn is None or cancel_fn is None:
            raise RuntimeError(
                "ExecuTorch bridge library does not expose the async ABI; rebuild "
                "liblitenpu_et_bridge.so (pass --rebuild-bridge)."
            )

        out_elems_out = ctypes.c_size_t(0)
        async_handle = LitenpuAsyncHandle()
        out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if self.input_dtype == "float32":
            in_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            in_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        rc = int(
            submit_fn(
                ctypes.c_void_p(handle),
                in_ptr,
                ctypes.c_size_t(int(arr.size)),
                self._in_shape_c,
                ctypes.c_uint32(len(self.input_shape)),
                out_ptr,
                ctypes.c_size_t(int(out.size)),
                self._out_shape_c,
                ctypes.c_uint32(len(self.output_shape)),
                ctypes.byref(out_elems_out),
                ctypes.byref(async_handle),
            )
        )
        if rc != 0:
            detail = _decode_c_string(
                lib.litenpu_et_bridge_last_error(ctypes.c_void_p(handle))
            )
            raise RuntimeError(
                f"ExecuTorch LiteNPU async submit failed (rc={rc}): "
                f"{detail or 'unknown error'}"
            )
        if int(out_elems_out.value) != int(out.size):
            raise RuntimeError(
                f"ExecuTorch LiteNPU bridge returned {int(out_elems_out.value)} output "
                f"elements, expected {int(out.size)}."
            )

        while True:
            wait_rc = int(
                wait_fn(
                    ctypes.c_void_p(handle),
                    ctypes.byref(async_handle),
                    ctypes.c_uint32(1000),
                )
            )
            if wait_rc == 0:
                return out
            if wait_rc == LITENPU_ERR_HAL_TIMEOUT:
                if cancel_event.is_set():
                    cancel_rc = int(
                        cancel_fn(
                            ctypes.c_void_p(handle),
                            ctypes.byref(async_handle),
                        )
                    )
                    if cancel_rc == 0:
                        # Reap the cancelled slot state on this thread's context.
                        try:
                            wait_fn(
                                ctypes.c_void_p(handle),
                                ctypes.byref(async_handle),
                                ctypes.c_uint32(1000),
                            )
                        except Exception:
                            pass
                        raise RuntimeError("ExecuTorch LiteNPU async inference cancelled")
                continue
            detail = _decode_c_string(
                lib.litenpu_et_bridge_last_error(ctypes.c_void_p(handle))
            )
            raise RuntimeError(
                f"ExecuTorch LiteNPU async inference failed (rc={wait_rc}): "
                f"{detail or 'unknown error'}"
            )

    def run_async(self, input_array: np.ndarray) -> EtAsyncResult:
        """Submit one inference on a worker thread using the native async ABI.

        Up to ``async_workers`` requests can be in flight concurrently; each
        persistent worker thread owns its own adapter execution context (TLS).
        Input validation runs synchronously before submission so shape/dtype
        errors fail fast. Output/input buffers remain alive in the worker until
        the request completes.
        """
        if self.closed:
            raise RuntimeError("EtModel is closed.")
        arr = self._prepare_input(input_array)
        async_symbol = (
            "litenpu_et_bridge_run_async_f32"
            if self.input_dtype == "float32"
            else "litenpu_et_bridge_run_async_i32"
        )
        for symbol in (
            async_symbol,
            "litenpu_et_bridge_wait",
            "litenpu_et_bridge_cancel",
        ):
            if not hasattr(self._lib, symbol):
                raise RuntimeError(
                    "ExecuTorch bridge library does not expose the async ABI "
                    f"({symbol} missing); rebuild liblitenpu_et_bridge.so "
                    "(pass --rebuild-bridge)."
                )
        out = np.zeros(self.output_shape, dtype=np.float32)
        cancel_event = threading.Event()
        with self._executor_lock:
            if self.closed:
                raise RuntimeError("EtModel is closed.")
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=self._async_workers,
                    thread_name_prefix="litenpu-et-async",
                )
            future = self._executor.submit(
                self._run_async_on_worker, arr, out, cancel_event
            )
            self._pending_requests[future] = cancel_event
        return EtAsyncResult(self, future, cancel_event)

    def close(self) -> None:
        """Destroy the backend handle and release resources (idempotent)."""
        self._closed = True
        lock = getattr(self, "_executor_lock", None)
        executor: ThreadPoolExecutor | None = None
        pending: list[tuple[Future, threading.Event]] = []
        if lock is not None:
            with lock:
                executor = getattr(self, "_executor", None)
                self._executor = None
                pending = list(getattr(self, "_pending_requests", {}).items())
        else:
            executor = getattr(self, "_executor", None)
            self._executor = None
        if executor is not None:
            for future, cancel_event in pending:
                try:
                    cancel_event.set()
                except Exception:
                    pass
                try:
                    future.cancel()
                except Exception:
                    pass
            try:
                executor.shutdown(wait=True)
            except Exception:
                pass
        if lock is not None:
            with lock:
                pending_map = getattr(self, "_pending_requests", None)
                if pending_map is not None:
                    pending_map.clear()
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        self._handle = None
        if handle is not None and lib is not None:
            try:
                lib.litenpu_et_bridge_close(ctypes.c_void_p(handle))
            except Exception:
                pass
        self._buf = None
        self._blob = b""

    def __enter__(self) -> "EtModel":
        if self.closed:
            raise RuntimeError("EtModel is closed.")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "BRIDGE_LIBRARY_NAME",
    "DEFAULT_DEVICE_URI",
    "DEFAULT_FALLBACK_POLICY",
    "EtAsyncResult",
    "EtModel",
    "FALLBACK_POLICIES",
    "FALLBACK_POLICY_CODES",
    "LITENPU_DTYPE_INT8",
    "LITENPU_DTYPE_INT32",
    "LITENPU_DTYPE_FP32",
    "LITENPU_DTYPE_UINT8",
    "LitenpuAsyncHandle",
    "ensure_bridge_library",
    "load_bridge_library",
]
