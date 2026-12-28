#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Python ctypes bindings to the public ``liblitenpu.so`` C API.

The direct library backend loads a compiled v6 ``.pkg.bin`` package and
executes single-input/single-output vision models through the frozen public
C ABI in ``driver/include/litenpu.h`` (device open, immutable model load with
structured load diagnostics, execution-context creation, synchronous FP32
tensor-view execution, and teardown). No ONNX Runtime or ExecuTorch runtime is
involved once the package has been compiled.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

LIBRARY_NAME: str = "liblitenpu.so"

FALLBACK_POLICY_CODES: dict[str, int] = {
    "auto": 0,
    "auto_cpu": 0,
    "disabled": 1,
    "force_cpu": 2,
}
FALLBACK_POLICIES: tuple[str, ...] = ("auto_cpu", "disabled", "force_cpu")
DEFAULT_DEVICE_URI: str = "npu://0"
DEFAULT_FALLBACK_POLICY: str = "auto_cpu"

LITENPU_OK = 0
LITENPU_ERR_NOT_FOUND = -22
LITENPU_ERR_BACKEND = -24
LITENPU_ERR_HAL_TIMEOUT = -13
LITENPU_POLL_DONE = 1
LITENPU_POLL_PENDING = 0

# Frozen public `litenpu_dtype_t` / layout codes from `driver/include/litenpu.h`.
LITENPU_DTYPE_INT8 = 1
LITENPU_DTYPE_UINT8 = 2
LITENPU_DTYPE_INT16 = 3
LITENPU_DTYPE_INT32 = 4
LITENPU_DTYPE_FP32 = 9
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
LITENPU_IO_LAYOUT_LOGICAL = 4


class LitenpuIoInfo(ctypes.Structure):
    """``litenpu_io_info_t`` (64 bytes, frozen public ABI)."""

    _fields_ = [
        ("direction", ctypes.c_uint8),
        ("dtype", ctypes.c_uint8),
        ("zp", ctypes.c_int8),
        ("ndim", ctypes.c_uint8),
        ("arena_offset", ctypes.c_uint32),
        ("byte_size", ctypes.c_uint32),
        ("row_stride_bytes", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("shape", ctypes.c_uint32 * 4),
        ("name", ctypes.c_char * 25),
        ("layout", ctypes.c_uint8),
        ("prepack_kind", ctypes.c_uint8),
        ("prepack_pad_value", ctypes.c_uint8),
    ]


class LitenpuModelInfo(ctypes.Structure):
    """``litenpu_model_info_t`` (32 bytes, frozen public ABI)."""

    _fields_ = [
        ("num_layers", ctypes.c_uint32),
        ("required_features", ctypes.c_uint32),
        ("total_arena_bytes", ctypes.c_uint64),
        ("onchip_arena_bytes", ctypes.c_uint64),
        ("num_inputs", ctypes.c_uint32),
        ("num_outputs", ctypes.c_uint32),
    ]


class LitenpuLoadDiag(ctypes.Structure):
    """``litenpu_load_diag_t`` (64 bytes, frozen public ABI)."""

    _fields_ = [
        ("code", ctypes.c_int32),
        ("cause", ctypes.c_int32),
        ("section_id", ctypes.c_uint16),
        ("reserved0", ctypes.c_uint16),
        ("step_index", ctypes.c_uint32),
        ("tile_index", ctypes.c_uint32),
        ("field_offset", ctypes.c_uint32),
        ("expected", ctypes.c_uint64),
        ("actual", ctypes.c_uint64),
        ("required_bytes", ctypes.c_uint64),
        ("available_bytes", ctypes.c_uint64),
        ("required_onchip_bytes", ctypes.c_uint32),
        ("available_onchip_bytes", ctypes.c_uint32),
    ]


class LitenpuModelCfg(ctypes.Structure):
    """``litenpu_model_cfg_t`` (16 bytes, frozen public ABI)."""

    _fields_ = [
        ("fallback_policy", ctypes.c_int32),
        ("_reserved_core", ctypes.c_uint32),
        ("timeout_ms", ctypes.c_uint32),
        ("enable_hw_baking", ctypes.c_bool),
        ("copy_pkg_blob", ctypes.c_bool),
    ]


class LitenpuContextCfg(ctypes.Structure):
    """``litenpu_context_cfg_t`` (128 bytes, frozen public ABI)."""

    _fields_ = [
        ("fallback_policy", ctypes.c_int32),
        ("preferred_core", ctypes.c_uint32),
        ("timeout_ms", ctypes.c_uint32),
        ("enable_hw_baking", ctypes.c_bool),
        ("enable_shape_cache", ctypes.c_bool),
        ("static_arena_buf", ctypes.c_void_p),
        ("static_arena_bytes", ctypes.c_size_t),
        ("static_staging_buf", ctypes.c_void_p),
        ("static_staging_bytes", ctypes.c_size_t),
        ("static_desc_buf", ctypes.c_void_p),
        ("static_desc_cap", ctypes.c_uint32),
        ("_reserved_u32", ctypes.c_uint32),
        ("_reserved_ptrs", ctypes.c_void_p * 4),
        ("_reserved_u64s", ctypes.c_uint64 * 4),
    ]


class LitenpuTensorView(ctypes.Structure):
    """``litenpu_tensor_view_t`` (144 bytes, frozen public ABI)."""

    _fields_ = [
        ("data", ctypes.c_void_p),
        ("_reserved_hw0", ctypes.c_uint64),
        ("bo", ctypes.c_void_p),
        ("bo_offset", ctypes.c_uint64),
        ("dtype", ctypes.c_uint8),
        ("layout", ctypes.c_uint8),
        ("ndim", ctypes.c_uint32),
        ("shape", ctypes.c_int64 * 6),
        ("byte_strides", ctypes.c_int64 * 6),
        ("scale", ctypes.c_float),
        ("zero_point", ctypes.c_int32),
    ]


class LitenpuRunStats(ctypes.Structure):
    """``litenpu_run_stats_t`` (56 bytes, frozen public ABI)."""

    _fields_ = [
        ("elapsed_us", ctypes.c_uint64),
        ("hw_cycles", ctypes.c_uint64),
        ("stall_cycles", ctypes.c_uint64),
        ("logical_ops", ctypes.c_uint64),
        ("padded_ops", ctypes.c_uint64),
        ("total_layers", ctypes.c_uint32),
        ("hw_layers", ctypes.c_uint32),
        ("cpu_fallback_layers", ctypes.c_uint32),
        ("gops_x100", ctypes.c_uint32),
    ]


class LitenpuAsyncHandle(ctypes.Structure):
    """``litenpu_async_handle_t`` (32 bytes, frozen public ABI)."""

    _fields_ = [
        ("handle_id", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 3),
    ]


# Guard the frozen public ABI layouts verified against driver/include/litenpu.h.
_ABI_SIZES: tuple[tuple[type[ctypes.Structure], int], ...] = (
    (LitenpuIoInfo, 64),
    (LitenpuModelInfo, 32),
    (LitenpuLoadDiag, 64),
    (LitenpuModelCfg, 16),
    (LitenpuContextCfg, 128),
    (LitenpuTensorView, 144),
    (LitenpuRunStats, 56),
    (LitenpuAsyncHandle, 32),
)
for _struct_type, _expected_size in _ABI_SIZES:
    if ctypes.sizeof(_struct_type) != _expected_size:
        raise ImportError(
            f"ABI layout mismatch for {_struct_type.__name__}: "
            f"ctypes size {ctypes.sizeof(_struct_type)} != expected {_expected_size}."
        )

_LIB_CACHE: dict[tuple[str, int, int], ctypes.CDLL] = {}


def _resolve_candidate_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def resolve_library_path(
    library: str | Path | None = None,
    hw_dir: str | Path | None = None,
) -> Path:
    """Resolve the ``liblitenpu.so`` shared library path.

    Resolution order: explicit ``library`` path, ``<hw_dir>/liblitenpu.so``,
    then hardware-build auto-discovery requiring ``liblitenpu.so``.
    """
    if library is not None and str(library).strip():
        candidate = _resolve_candidate_path(str(library))
        if not candidate.is_file():
            raise FileNotFoundError(
                f"LiteNPU shared library not found: {candidate}. Pass --library PATH "
                "pointing to a built liblitenpu.so or build it in the hardware "
                "build directory."
            )
        return candidate

    base_dir: Path | None = None
    if hw_dir is not None and str(hw_dir).strip():
        base_dir = _resolve_candidate_path(str(hw_dir))
        if base_dir.is_file() and base_dir.name.lower().endswith(".csv"):
            base_dir = base_dir.parent
    if base_dir is None:
        from ..common.paths import resolve_hw_dir

        base_dir = resolve_hw_dir(None, required_artifacts=(LIBRARY_NAME,))
    candidate = base_dir / LIBRARY_NAME
    if not candidate.is_file():
        raise FileNotFoundError(
            f"LiteNPU shared library not found: {candidate}. Build liblitenpu.so "
            "in the hardware build directory or pass --library PATH."
        )
    return candidate.resolve()


def _configure_library(lib: ctypes.CDLL) -> None:
    c_void_p = ctypes.c_void_p
    c_size_t = ctypes.c_size_t
    c_int = ctypes.c_int
    c_uint32 = ctypes.c_uint32
    c_char_p = ctypes.c_char_p
    p_model_cfg = ctypes.POINTER(LitenpuModelCfg)
    p_context_cfg = ctypes.POINTER(LitenpuContextCfg)
    p_load_diag = ctypes.POINTER(LitenpuLoadDiag)
    p_io_info = ctypes.POINTER(LitenpuIoInfo)
    p_model_info = ctypes.POINTER(LitenpuModelInfo)
    p_tensor_view = ctypes.POINTER(LitenpuTensorView)
    p_run_stats = ctypes.POINTER(LitenpuRunStats)
    p_async_handle = ctypes.POINTER(LitenpuAsyncHandle)

    lib.litenpu_strerror.argtypes = [c_int]
    lib.litenpu_strerror.restype = c_char_p

    lib.litenpu_open_uri.argtypes = [c_char_p, c_void_p, ctypes.POINTER(c_void_p)]
    lib.litenpu_open_uri.restype = c_int

    lib.litenpu_close.argtypes = [c_void_p]
    lib.litenpu_close.restype = None

    lib.litenpu_load_diag_init.argtypes = [p_load_diag]
    lib.litenpu_load_diag_init.restype = None

    lib.litenpu_load_diag_cause_name.argtypes = [c_int]
    lib.litenpu_load_diag_cause_name.restype = c_char_p

    lib.litenpu_model_cfg_init_default.argtypes = [p_model_cfg]
    lib.litenpu_model_cfg_init_default.restype = None

    lib.litenpu_model_load_buffer_ex.argtypes = [
        c_void_p,
        c_void_p,
        c_size_t,
        p_model_cfg,
        ctypes.POINTER(c_void_p),
        p_load_diag,
    ]
    lib.litenpu_model_load_buffer_ex.restype = c_int

    lib.litenpu_model_destroy.argtypes = [c_void_p]
    lib.litenpu_model_destroy.restype = None

    lib.litenpu_model_num_inputs.argtypes = [c_void_p]
    lib.litenpu_model_num_inputs.restype = c_uint32

    lib.litenpu_model_num_outputs.argtypes = [c_void_p]
    lib.litenpu_model_num_outputs.restype = c_uint32

    lib.litenpu_model_get_input_info.argtypes = [c_void_p, c_uint32, p_io_info]
    lib.litenpu_model_get_input_info.restype = c_int

    lib.litenpu_model_get_output_info.argtypes = [c_void_p, c_uint32, p_io_info]
    lib.litenpu_model_get_output_info.restype = c_int

    lib.litenpu_model_get_info.argtypes = [c_void_p, p_model_info]
    lib.litenpu_model_get_info.restype = c_int

    lib.litenpu_context_cfg_init_default.argtypes = [p_context_cfg]
    lib.litenpu_context_cfg_init_default.restype = None

    lib.litenpu_model_create_context_ex.argtypes = [
        c_void_p,
        p_context_cfg,
        ctypes.POINTER(c_void_p),
        p_load_diag,
    ]
    lib.litenpu_model_create_context_ex.restype = c_int

    lib.litenpu_context_destroy.argtypes = [c_void_p]
    lib.litenpu_context_destroy.restype = None

    lib.litenpu_context_run.argtypes = [
        c_void_p,
        p_tensor_view,
        c_uint32,
        p_tensor_view,
        c_uint32,
        p_run_stats,
    ]
    lib.litenpu_context_run.restype = c_int

    if hasattr(lib, "litenpu_context_run_async"):
        lib.litenpu_context_run_async.argtypes = [
            c_void_p,
            p_tensor_view,
            c_uint32,
            p_tensor_view,
            c_uint32,
            p_async_handle,
        ]
        lib.litenpu_context_run_async.restype = c_int
    if hasattr(lib, "litenpu_context_poll"):
        lib.litenpu_context_poll.argtypes = [c_void_p, LitenpuAsyncHandle]
        lib.litenpu_context_poll.restype = c_int
    if hasattr(lib, "litenpu_context_wait"):
        lib.litenpu_context_wait.argtypes = [
            c_void_p,
            LitenpuAsyncHandle,
            c_uint32,
            p_run_stats,
        ]
        lib.litenpu_context_wait.restype = c_int
    if hasattr(lib, "litenpu_context_cancel"):
        lib.litenpu_context_cancel.argtypes = [c_void_p, LitenpuAsyncHandle]
        lib.litenpu_context_cancel.restype = c_int

    lib.litenpu_context_last_error.argtypes = [c_void_p]
    lib.litenpu_context_last_error.restype = c_char_p


def load_library(library_path: str | Path) -> ctypes.CDLL:
    """Load a built ``liblitenpu.so`` and configure its ctypes signatures."""
    path = Path(library_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"LiteNPU shared library not found: {path}")
    stat = path.stat()
    key = (str(path), int(stat.st_mtime_ns), int(stat.st_size))
    lib = _LIB_CACHE.get(key)
    if lib is None:
        try:
            lib = ctypes.CDLL(str(path))
        except OSError as exc:
            raise RuntimeError(f"Failed to load LiteNPU shared library {path}: {exc}") from exc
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


def _format_strerror(lib: ctypes.CDLL, rc: int) -> str:
    try:
        text = _decode_c_string(lib.litenpu_strerror(int(rc)))
    except Exception:
        text = ""
    return text or "unknown error"


def _format_load_diag(lib: ctypes.CDLL, diag: LitenpuLoadDiag) -> str:
    try:
        cause_name = _decode_c_string(
            lib.litenpu_load_diag_cause_name(int(diag.cause))
        )
    except Exception:
        cause_name = ""
    if not cause_name:
        cause_name = "UNKNOWN"
    return (
        f"load_diag code={int(diag.code)} cause={cause_name}({int(diag.cause)}) "
        f"required_bytes={int(diag.required_bytes)} "
        f"available_bytes={int(diag.available_bytes)} "
        f"required_onchip_bytes={int(diag.required_onchip_bytes)} "
        f"available_onchip_bytes={int(diag.available_onchip_bytes)} "
        f"section_id={int(diag.section_id)} step_index={int(diag.step_index)} "
        f"tile_index={int(diag.tile_index)} field_offset={int(diag.field_offset)} "
        f"expected={int(diag.expected)} actual={int(diag.actual)}"
    )


def _decode_struct_name(raw_name: Any) -> str:
    if isinstance(raw_name, bytes):
        raw = raw_name.split(b"\x00", 1)[0]
        return raw.decode("utf-8", errors="replace")
    return str(raw_name or "")


def _stats_to_dict(stats: LitenpuRunStats) -> dict[str, int]:
    return {
        "elapsed_us": int(stats.elapsed_us),
        "hw_cycles": int(stats.hw_cycles),
        "stall_cycles": int(stats.stall_cycles),
        "logical_ops": int(stats.logical_ops),
        "padded_ops": int(stats.padded_ops),
        "total_layers": int(stats.total_layers),
        "hw_layers": int(stats.hw_layers),
        "cpu_fallback_layers": int(stats.cpu_fallback_layers),
        "gops_x100": int(stats.gops_x100),
    }


class LibAsyncResult:
    """Waitable handle returned by :meth:`LibLitenpuModel.run_async`.

    Uses the public C async API (``litenpu_context_run_async`` /
    ``litenpu_context_wait`` / ``litenpu_context_cancel``). The input/output
    NumPy arrays, tensor views and stats struct stay referenced here until
    ``wait`` completes so the native runtime never observes freed buffers.
    """

    def __init__(
        self,
        model: "LibLitenpuModel",
        ctx: int,
        arr: np.ndarray,
        out: np.ndarray,
        in_view: LitenpuTensorView,
        out_view: LitenpuTensorView,
        stats: LitenpuRunStats,
        handle: LitenpuAsyncHandle,
    ) -> None:
        self._model = model
        self._ctx = int(ctx)
        self._arr = arr
        self._out = out
        self._in_view = in_view
        self._out_view = out_view
        self._stats = stats
        self._handle = handle
        self._lock = threading.Lock()
        self._wait_lock = threading.Lock()
        self._finished = False
        self._error: BaseException | None = None
        self._result: np.ndarray | None = None

    def _complete(self, result: np.ndarray | None, error: BaseException | None) -> bool:
        with self._lock:
            if self._finished:
                return False
            self._finished = True
            self._result = result
            self._error = error
        self._model._finish_async_result(
            self,
            self._ctx,
            self._stats if error is None else None,
        )
        return True

    def wait(self, timeout: float | None = None) -> np.ndarray:
        """Wait for completion and return the float32 output array.

        Concurrent ``wait`` calls on the same handle are serialized so only one
        thread calls the native ``litenpu_context_wait`` for the request; later
        waiters observe the stored result/error once the first completes.
        """
        with self._wait_lock:
            with self._lock:
                if self._finished:
                    if self._error is not None:
                        raise self._error
                    assert self._result is not None
                    return self._result
            model = self._model
            lib = model._lib
            if lib is None:
                raise RuntimeError("LibLitenpuModel is closed.")
            if model.closed:
                raise RuntimeError("LibLitenpuModel is closed.")
            ctx = self._ctx
            deadline = (
                None
                if timeout is None
                else time.perf_counter() + max(0.0, float(timeout))
            )
            while True:
                if deadline is None:
                    wait_ms = 1000
                else:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0.0:
                        raise TimeoutError(
                            "Timed out waiting for LiteNPU async inference."
                        )
                    wait_ms = max(1, min(1000, int(remaining * 1000.0)))
                rc = int(
                    lib.litenpu_context_wait(
                        ctypes.c_void_p(ctx),
                        self._handle,
                        ctypes.c_uint32(wait_ms),
                        ctypes.byref(self._stats),
                    )
                )
                if rc == LITENPU_OK:
                    self._complete(result=self._out, error=None)
                    return self._out
                if rc == LITENPU_ERR_HAL_TIMEOUT:
                    if deadline is not None and time.perf_counter() >= deadline:
                        raise TimeoutError(
                            "Timed out waiting for LiteNPU async inference."
                        )
                    continue
                err = RuntimeError(model._format_run_error(lib, rc, ctx))
                self._complete(result=None, error=err)
                raise err

    def cancel(self) -> bool:
        """Best-effort cancellation; reaps the runtime slot when successful."""
        with self._lock:
            if self._finished:
                return False
        lib = self._model._lib
        if lib is None or not hasattr(lib, "litenpu_context_cancel"):
            return False
        rc = int(
            lib.litenpu_context_cancel(
                ctypes.c_void_p(self._ctx),
                self._handle,
            )
        )
        if rc != LITENPU_OK:
            return False
        try:
            # Wait clears the cancelled async slot and releases the context.
            self.wait()
        except Exception:
            pass
        return True


class LibLitenpuModel:
    """Single-input/single-output model executed directly via ``liblitenpu.so``."""

    def __init__(
        self,
        package_path: str | Path,
        *,
        library_path: str | Path | None = None,
        hw_dir: str | Path | None = None,
        device_uri: str = DEFAULT_DEVICE_URI,
        fallback_policy: str = DEFAULT_FALLBACK_POLICY,
        input_shape: tuple[int, ...],
        output_shape: tuple[int, ...],
        max_async_contexts: int = 4,
    ) -> None:
        self._closed = True
        self._lib: ctypes.CDLL | None = None
        self._dev: int | None = None
        self._model: int | None = None
        self._ctx: int | None = None
        self._contexts: list[int] = []
        self._busy_contexts: set[int] = set()
        self._pending_results: set[LibAsyncResult] = set()
        self._last_ctx: int | None = None
        self._lock = threading.RLock()
        self._max_async_contexts = int(max_async_contexts)
        if self._max_async_contexts < 1 or self._max_async_contexts > 8:
            raise ValueError(
                f"max_async_contexts must be in [1, 8], got {max_async_contexts!r}."
            )

        self.package_path = Path(package_path).expanduser().resolve()
        if not self.package_path.is_file():
            raise FileNotFoundError(f"LiteNPU v6 package not found: {self.package_path}")
        self.hw_dir = None if hw_dir is None else Path(hw_dir).expanduser().resolve()
        self.library_path = resolve_library_path(library_path, self.hw_dir)

        self.input_shape = tuple(int(d) for d in input_shape)
        self.output_shape = tuple(int(d) for d in output_shape)
        if not self.input_shape or any(d <= 0 for d in self.input_shape):
            raise ValueError(
                f"input_shape must contain positive dimensions, got {input_shape!r}"
            )
        if not self.output_shape or any(d <= 0 for d in self.output_shape):
            raise ValueError(
                f"output_shape must contain positive dimensions, got {output_shape!r}"
            )
        if len(self.input_shape) > 6 or len(self.output_shape) > 6:
            raise ValueError("input_shape/output_shape exceed LITENPU_TENSOR_MAX_DIMS=6.")

        self._requested_device_uri = "" if device_uri is None else str(device_uri).strip()
        self.device_uri = self._requested_device_uri
        policy_name, policy_code = _normalize_fallback_policy(fallback_policy)
        self.fallback_policy = policy_name
        self.fallback_policy_code = policy_code
        self.package_bytes = 0
        self.model_info: dict[str, int] | None = None
        self.io_info: dict[str, Any] | None = None
        self.last_stats: dict[str, int] | None = None
        self.input_model_dtype = 0
        self.output_model_dtype = 0
        self.input_model_dtype_name = ""
        self.output_model_dtype_name = ""

        try:
            self._lib = load_library(self.library_path)
            device, effective_uri = self._open_device()
            self._dev = device
            self.device_uri = effective_uri
            self._load_package()
            self._query_model_io()
            self._create_context()
            self._closed = False
        except Exception:
            self.close()
            raise

    # Device / model / context setup ------------------------------------------------------------

    def _try_open_device(self, uri: str) -> tuple[int, int | None]:
        assert self._lib is not None
        dev = ctypes.c_void_p()
        rc = int(
            self._lib.litenpu_open_uri(
                uri.encode("utf-8"),
                ctypes.c_void_p(0),
                ctypes.byref(dev),
            )
        )
        if rc != LITENPU_OK or not dev.value:
            if dev.value:
                try:
                    self._lib.litenpu_close(dev)
                except Exception:
                    pass
            return rc, None
        return rc, int(dev.value)

    def _open_device(self) -> tuple[int, str]:
        assert self._lib is not None
        lib = self._lib
        explicit = self._requested_device_uri
        if explicit:
            rc, handle = self._try_open_device(explicit)
            if rc != LITENPU_OK or handle is None:
                raise RuntimeError(
                    f"Failed to open LiteNPU device {explicit!r} "
                    f"(rc={rc} {_format_strerror(lib, rc)})."
                )
            return handle, explicit

        env_uri = os.environ.get("LITENPU_DEVICE_URI", "").strip()
        if env_uri:
            rc, handle = self._try_open_device(env_uri)
            if rc != LITENPU_OK or handle is None:
                raise RuntimeError(
                    f"Failed to open LiteNPU device {env_uri!r} from "
                    f"LITENPU_DEVICE_URI (rc={rc} {_format_strerror(lib, rc)})."
                )
            return handle, env_uri

        candidates = ["npu://", "baremetal://"]
        if os.environ.get("LITENPU_ALLOW_MOCK_FALLBACK", "").strip() == "1":
            candidates.append("mock://")
        attempts: list[str] = []
        last_rc = LITENPU_ERR_NOT_FOUND
        for uri in candidates:
            rc, handle = self._try_open_device(uri)
            if rc == LITENPU_OK and handle is not None:
                return handle, uri
            last_rc = rc
            attempts.append(f"{uri} (rc={rc} {_format_strerror(lib, rc)})")
        raise RuntimeError(
            "Failed to open any LiteNPU device URI ["
            + "; ".join(attempts)
            + f"] (last rc={last_rc} {_format_strerror(lib, last_rc)}); "
            "pass --device URI or set LITENPU_DEVICE_URI."
        )

    def _load_package(self) -> None:
        assert self._lib is not None and self._dev is not None
        lib = self._lib
        pkg_bytes = self.package_path.read_bytes()
        if not pkg_bytes:
            raise ValueError(f"LiteNPU v6 package is empty: {self.package_path}")
        self.package_bytes = len(pkg_bytes)
        buf = ctypes.create_string_buffer(pkg_bytes, len(pkg_bytes))

        cfg = LitenpuModelCfg()
        lib.litenpu_model_cfg_init_default(ctypes.byref(cfg))
        cfg.fallback_policy = self.fallback_policy_code
        cfg.copy_pkg_blob = True

        diag = LitenpuLoadDiag()
        lib.litenpu_load_diag_init(ctypes.byref(diag))
        model_handle = ctypes.c_void_p()
        rc = int(
            lib.litenpu_model_load_buffer_ex(
                ctypes.c_void_p(self._dev),
                ctypes.cast(buf, ctypes.c_void_p),
                ctypes.c_size_t(len(pkg_bytes)),
                ctypes.byref(cfg),
                ctypes.byref(model_handle),
                ctypes.byref(diag),
            )
        )
        if rc != LITENPU_OK or not model_handle.value:
            raise RuntimeError(
                f"Failed to load LiteNPU v6 package {self.package_path} "
                f"(rc={rc} {_format_strerror(lib, rc)}, bytes={len(pkg_bytes)}, "
                f"device={self.device_uri}, fallback_policy={self.fallback_policy}): "
                f"{_format_load_diag(lib, diag)}"
            )
        self._model = int(model_handle.value)

    def _query_model_io(self) -> None:
        assert self._lib is not None and self._model is not None
        lib = self._lib
        num_in = int(lib.litenpu_model_num_inputs(ctypes.c_void_p(self._model)))
        num_out = int(lib.litenpu_model_num_outputs(ctypes.c_void_p(self._model)))
        if num_in != 1 or num_out != 1:
            raise RuntimeError(
                f"LibLitenpuModel supports single-input/single-output models; "
                f"{self.package_path} reports {num_in} input(s) and {num_out} output(s)."
            )

        in_info = LitenpuIoInfo()
        out_info = LitenpuIoInfo()
        rc = int(
            lib.litenpu_model_get_input_info(
                ctypes.c_void_p(self._model), 0, ctypes.byref(in_info)
            )
        )
        if rc != LITENPU_OK:
            raise RuntimeError(
                f"Failed to query LiteNPU model input info for {self.package_path} "
                f"(rc={rc} {_format_strerror(lib, rc)})."
            )
        rc = int(
            lib.litenpu_model_get_output_info(
                ctypes.c_void_p(self._model), 0, ctypes.byref(out_info)
            )
        )
        if rc != LITENPU_OK:
            raise RuntimeError(
                f"Failed to query LiteNPU model output info for {self.package_path} "
                f"(rc={rc} {_format_strerror(lib, rc)})."
            )

        def _shape(info: LitenpuIoInfo, label: str) -> tuple[int, ...]:
            ndim = int(info.ndim)
            if ndim <= 0 or ndim > 4:
                raise RuntimeError(
                    f"Unsupported {label} ndim {ndim} for {self.package_path}; "
                    "litenpu_io_info_t supports 1..4 dimensions."
                )
            shape = tuple(int(info.shape[d]) for d in range(ndim))
            if any(d <= 0 for d in shape):
                raise RuntimeError(
                    f"Invalid {label} shape {shape} for {self.package_path}."
                )
            return shape

        actual_in_shape = _shape(in_info, "input")
        actual_out_shape = _shape(out_info, "output")
        if actual_in_shape != self.input_shape:
            raise ValueError(
                f"Input shape mismatch for {self.package_path}: model reports "
                f"{actual_in_shape}, expected {self.input_shape}."
            )
        if actual_out_shape != self.output_shape:
            raise ValueError(
                f"Output shape mismatch for {self.package_path}: model reports "
                f"{actual_out_shape}, expected {self.output_shape}."
            )

        info_in_dtype = int(in_info.dtype)
        info_out_dtype = int(out_info.dtype)
        if info_in_dtype not in (
            LITENPU_DTYPE_INT8,
            LITENPU_DTYPE_UINT8,
            LITENPU_DTYPE_FP32,
        ):
            raise RuntimeError(
                f"Unsupported input dtype for {self.package_path}: model IO dtype is "
                f"{LITENPU_DTYPE_NAMES.get(info_in_dtype, info_in_dtype)}; "
                "LibLitenpuModel passes FP32 host views and supports "
                "INT8/UINT8/FP32 model inputs."
            )
        if info_out_dtype not in (
            LITENPU_DTYPE_INT8,
            LITENPU_DTYPE_UINT8,
            LITENPU_DTYPE_FP32,
        ):
            raise RuntimeError(
                f"Unsupported output dtype for {self.package_path}: model IO dtype is "
                f"{LITENPU_DTYPE_NAMES.get(info_out_dtype, info_out_dtype)}; "
                "LibLitenpuModel returns float32 outputs and supports "
                "INT8/UINT8/FP32 model outputs."
            )

        self.input_model_dtype = info_in_dtype
        self.input_model_dtype_name = LITENPU_DTYPE_NAMES.get(
            info_in_dtype, str(info_in_dtype)
        )
        self.output_model_dtype = info_out_dtype
        self.output_model_dtype_name = LITENPU_DTYPE_NAMES.get(
            info_out_dtype, str(info_out_dtype)
        )
        self.io_info = {
            "num_inputs": num_in,
            "num_outputs": num_out,
            "input_dtype": info_in_dtype,
            "input_dtype_name": self.input_model_dtype_name,
            "input_shape": actual_in_shape,
            "input_ndim": int(in_info.ndim),
            "input_name": _decode_struct_name(in_info.name),
            "input_layout": int(in_info.layout),
            "output_dtype": info_out_dtype,
            "output_dtype_name": self.output_model_dtype_name,
            "output_shape": actual_out_shape,
            "output_ndim": int(out_info.ndim),
            "output_name": _decode_struct_name(out_info.name),
            "output_layout": int(out_info.layout),
        }

        model_info = LitenpuModelInfo()
        info_rc = int(
            lib.litenpu_model_get_info(
                ctypes.c_void_p(self._model), ctypes.byref(model_info)
            )
        )
        if info_rc == LITENPU_OK:
            self.model_info = {
                "num_layers": int(model_info.num_layers),
                "required_features": int(model_info.required_features),
                "total_arena_bytes": int(model_info.total_arena_bytes),
                "onchip_arena_bytes": int(model_info.onchip_arena_bytes),
                "num_inputs": int(model_info.num_inputs),
                "num_outputs": int(model_info.num_outputs),
            }

        self._in_elems = int(np.prod(self.input_shape, dtype=np.int64))
        self._out_elems = int(np.prod(self.output_shape, dtype=np.int64))

    def _create_context_handle(self) -> int:
        assert self._lib is not None and self._model is not None
        lib = self._lib
        cfg = LitenpuContextCfg()
        lib.litenpu_context_cfg_init_default(ctypes.byref(cfg))
        cfg.fallback_policy = self.fallback_policy_code

        diag = LitenpuLoadDiag()
        lib.litenpu_load_diag_init(ctypes.byref(diag))
        ctx_handle = ctypes.c_void_p()
        rc = int(
            lib.litenpu_model_create_context_ex(
                ctypes.c_void_p(self._model),
                ctypes.byref(cfg),
                ctypes.byref(ctx_handle),
                ctypes.byref(diag),
            )
        )
        if rc != LITENPU_OK or not ctx_handle.value:
            detail = ""
            if ctx_handle.value:
                try:
                    detail = _decode_c_string(
                        lib.litenpu_context_last_error(ctx_handle)
                    )
                    lib.litenpu_context_destroy(ctx_handle)
                except Exception:
                    detail = ""
            raise RuntimeError(
                f"Failed to create LiteNPU context for {self.package_path} "
                f"(rc={rc} {_format_strerror(lib, rc)}, device={self.device_uri}, "
                f"fallback_policy={self.fallback_policy}): "
                f"{_format_load_diag(lib, diag)} "
                f"litenpu_context_last_error={detail!r}"
            )
        return int(ctx_handle.value)

    def _create_context(self) -> None:
        ctx = self._create_context_handle()
        self._ctx = ctx
        self._contexts = [ctx]

    def _acquire_context(self) -> int:
        with self._lock:
            if self.closed:
                raise RuntimeError("LibLitenpuModel is closed.")
            for ctx in self._contexts:
                if ctx not in self._busy_contexts:
                    self._busy_contexts.add(ctx)
                    return ctx
            if len(self._contexts) < self._max_async_contexts:
                ctx = self._create_context_handle()
                self._contexts.append(ctx)
                self._busy_contexts.add(ctx)
                return ctx
            raise RuntimeError(
                f"LibLitenpuModel: all {len(self._contexts)} execution context(s) "
                "are busy; wait for an in-flight async request or increase "
                "max_async_contexts."
            )

    def _release_context(self, ctx: int) -> None:
        with self._lock:
            self._busy_contexts.discard(int(ctx))

    def _finish_async_result(
        self,
        result: LibAsyncResult,
        ctx: int,
        stats: LitenpuRunStats | None,
    ) -> None:
        with self._lock:
            self._busy_contexts.discard(int(ctx))
            self._pending_results.discard(result)
            self._last_ctx = int(ctx)
            if stats is not None:
                self.last_stats = _stats_to_dict(stats)

    # Runtime execution --------------------------------------------------------------------------

    @property
    def closed(self) -> bool:
        return bool(self._closed) or self._model is None or self._ctx is None

    def _format_run_error(self, lib: ctypes.CDLL, rc: int, ctx: int) -> str:
        detail = ""
        try:
            detail = _decode_c_string(
                lib.litenpu_context_last_error(ctypes.c_void_p(int(ctx)))
            )
        except Exception:
            detail = ""
        return (
            f"LiteNPU inference failed (rc={rc} {_format_strerror(lib, rc)}, "
            f"device={self.device_uri}, fallback_policy={self.fallback_policy}): "
            f"litenpu_context_last_error={detail or 'unknown error'}"
        )

    def last_error(self) -> str:
        """Return the current ``litenpu_context_last_error`` snapshot."""
        ctx = self._last_ctx if self._last_ctx is not None else self._ctx
        lib = self._lib
        if ctx is None or lib is None:
            return ""
        try:
            return _decode_c_string(
                lib.litenpu_context_last_error(ctypes.c_void_p(ctx))
            )
        except Exception:
            return ""

    def _make_tensor_view(
        self, data_ptr: int, shape: tuple[int, ...]
    ) -> LitenpuTensorView:
        view = LitenpuTensorView()
        view.data = ctypes.c_void_p(int(data_ptr))
        view._reserved_hw0 = 0xFFFFFFFFFFFFFFFF
        view.bo = None
        view.bo_offset = 0
        view.dtype = LITENPU_DTYPE_FP32
        view.layout = LITENPU_IO_LAYOUT_LOGICAL
        view.ndim = len(shape)
        for idx, dim in enumerate(shape):
            view.shape[idx] = int(dim)
        for idx in range(6):
            view.byte_strides[idx] = 0
        view.scale = 0.0
        view.zero_point = 0
        return view

    def _prepare_input(self, input_array: np.ndarray) -> np.ndarray:
        if self.closed:
            raise RuntimeError("LibLitenpuModel is closed.")
        arr = np.ascontiguousarray(input_array, dtype=np.float32)
        if tuple(arr.shape) != self.input_shape:
            raise ValueError(
                f"Input shape mismatch: got {tuple(arr.shape)}, expected "
                f"{self.input_shape} (float32)."
            )
        if int(arr.size) != self._in_elems:
            raise ValueError(
                f"Input element count mismatch: got {int(arr.size)}, "
                f"expected {self._in_elems}."
            )
        return arr

    def run(self, input_array: np.ndarray) -> np.ndarray:
        """Run one inference and return the float32 output shaped to ``output_shape``."""
        if self.closed:
            raise RuntimeError("LibLitenpuModel is closed.")
        assert self._lib is not None and self._ctx is not None
        lib = self._lib
        arr = self._prepare_input(input_array)
        out = np.zeros(self.output_shape, dtype=np.float32)
        if int(out.size) != self._out_elems:
            raise RuntimeError(
                f"Output buffer has {int(out.size)} elements, expected {self._out_elems}."
            )
        in_view = self._make_tensor_view(int(arr.ctypes.data), self.input_shape)
        out_view = self._make_tensor_view(int(out.ctypes.data), self.output_shape)
        stats = LitenpuRunStats()
        ctx = self._acquire_context()
        try:
            rc = int(
                lib.litenpu_context_run(
                    ctypes.c_void_p(ctx),
                    ctypes.byref(in_view),
                    1,
                    ctypes.byref(out_view),
                    1,
                    ctypes.byref(stats),
                )
            )
        finally:
            self._release_context(ctx)
        with self._lock:
            self._last_ctx = ctx
        if rc != LITENPU_OK:
            raise RuntimeError(self._format_run_error(lib, rc, ctx))
        with self._lock:
            self.last_stats = _stats_to_dict(stats)
        return out

    def run_async(self, input_array: np.ndarray) -> LibAsyncResult:
        """Submit one inference through ``litenpu_context_run_async``.

        A free execution context is checked out from a lazily grown pool (up to
        ``max_async_contexts``) so multiple frames can be in flight on distinct
        contexts/cores. Buffers and results stay owned by the returned handle
        until :meth:`LibAsyncResult.wait` completes.
        """
        if self.closed:
            raise RuntimeError("LibLitenpuModel is closed.")
        assert self._lib is not None and self._ctx is not None
        lib = self._lib
        if not hasattr(lib, "litenpu_context_run_async"):
            raise RuntimeError(
                "Loaded liblitenpu.so does not expose litenpu_context_run_async."
            )
        arr = self._prepare_input(input_array)
        out = np.zeros(self.output_shape, dtype=np.float32)
        if int(out.size) != self._out_elems:
            raise RuntimeError(
                f"Output buffer has {int(out.size)} elements, expected {self._out_elems}."
            )
        in_view = self._make_tensor_view(int(arr.ctypes.data), self.input_shape)
        out_view = self._make_tensor_view(int(out.ctypes.data), self.output_shape)
        stats = LitenpuRunStats()
        ctx = self._acquire_context()
        submitted = False
        try:
            handle = LitenpuAsyncHandle()
            rc = int(
                lib.litenpu_context_run_async(
                    ctypes.c_void_p(ctx),
                    ctypes.byref(in_view),
                    1,
                    ctypes.byref(out_view),
                    1,
                    ctypes.byref(handle),
                )
            )
            if rc != LITENPU_OK:
                detail = ""
                try:
                    detail = _decode_c_string(
                        lib.litenpu_context_last_error(ctypes.c_void_p(ctx))
                    )
                except Exception:
                    detail = ""
                raise RuntimeError(
                    f"LiteNPU inference failed (rc={rc} {_format_strerror(lib, rc)}, "
                    f"device={self.device_uri}, fallback_policy={self.fallback_policy}): "
                    f"litenpu_context_last_error={detail or 'unknown error'}"
                )
            submitted = True
        finally:
            if not submitted:
                self._release_context(ctx)
        result = LibAsyncResult(self, ctx, arr, out, in_view, out_view, stats, handle)
        with self._lock:
            self._last_ctx = ctx
            self._pending_results.add(result)
        return result

    def close(self) -> None:
        """Destroy all contexts/model/device and release resources (idempotent)."""
        with self._lock:
            pending = list(getattr(self, "_pending_results", ()))
        for result in pending:
            try:
                result.cancel()
            except Exception:
                pass
            try:
                result.wait()
            except Exception:
                pass
        with self._lock:
            contexts = list(getattr(self, "_contexts", ()))
            ctx_primary = getattr(self, "_ctx", None)
            if ctx_primary is not None and ctx_primary not in contexts:
                contexts.insert(0, ctx_primary)
            model = getattr(self, "_model", None)
            dev = getattr(self, "_dev", None)
            lib = getattr(self, "_lib", None)
            self._contexts = []
            self._busy_contexts = set()
            self._pending_results = set()
            self._last_ctx = None
            self._ctx = None
            self._model = None
            self._dev = None
            self._closed = True
        if lib is not None:
            for ctx in contexts:
                try:
                    lib.litenpu_context_destroy(ctypes.c_void_p(int(ctx)))
                except Exception:
                    pass
            if model is not None:
                try:
                    lib.litenpu_model_destroy(ctypes.c_void_p(model))
                except Exception:
                    pass
            if dev is not None:
                try:
                    lib.litenpu_close(ctypes.c_void_p(dev))
                except Exception:
                    pass

    def __enter__(self) -> "LibLitenpuModel":
        if self.closed:
            raise RuntimeError("LibLitenpuModel is closed.")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "DEFAULT_DEVICE_URI",
    "DEFAULT_FALLBACK_POLICY",
    "FALLBACK_POLICIES",
    "FALLBACK_POLICY_CODES",
    "LIBRARY_NAME",
    "LITENPU_DTYPE_FP32",
    "LITENPU_DTYPE_INT8",
    "LITENPU_DTYPE_INT32",
    "LITENPU_DTYPE_NAMES",
    "LITENPU_DTYPE_UINT8",
    "LITENPU_ERR_HAL_TIMEOUT",
    "LITENPU_IO_LAYOUT_LOGICAL",
    "LITENPU_POLL_DONE",
    "LITENPU_POLL_PENDING",
    "LibAsyncResult",
    "LibLitenpuModel",
    "LitenpuAsyncHandle",
    "LitenpuContextCfg",
    "LitenpuIoInfo",
    "LitenpuLoadDiag",
    "LitenpuModelCfg",
    "LitenpuModelInfo",
    "LitenpuRunStats",
    "LitenpuTensorView",
    "load_library",
    "resolve_library_path",
]
