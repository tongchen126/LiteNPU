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


# Guard the frozen public ABI layouts verified against driver/include/litenpu.h.
_ABI_SIZES: tuple[tuple[type[ctypes.Structure], int], ...] = (
    (LitenpuIoInfo, 64),
    (LitenpuModelInfo, 32),
    (LitenpuLoadDiag, 64),
    (LitenpuModelCfg, 16),
    (LitenpuContextCfg, 128),
    (LitenpuTensorView, 144),
    (LitenpuRunStats, 56),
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
    ) -> None:
        self._closed = True
        self._lib: ctypes.CDLL | None = None
        self._dev: int | None = None
        self._model: int | None = None
        self._ctx: int | None = None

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

    def _create_context(self) -> None:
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
        self._ctx = int(ctx_handle.value)

    # Runtime execution --------------------------------------------------------------------------

    @property
    def closed(self) -> bool:
        return bool(self._closed) or self._model is None or self._ctx is None

    def last_error(self) -> str:
        """Return the current ``litenpu_context_last_error`` snapshot."""
        ctx = self._ctx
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

    def run(self, input_array: np.ndarray) -> np.ndarray:
        """Run one inference and return the float32 output shaped to ``output_shape``."""
        if self.closed:
            raise RuntimeError("LibLitenpuModel is closed.")
        assert self._lib is not None and self._ctx is not None
        lib = self._lib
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
        out = np.zeros(self.output_shape, dtype=np.float32)
        if int(out.size) != self._out_elems:
            raise RuntimeError(
                f"Output buffer has {int(out.size)} elements, expected {self._out_elems}."
            )
        in_view = self._make_tensor_view(int(arr.ctypes.data), self.input_shape)
        out_view = self._make_tensor_view(int(out.ctypes.data), self.output_shape)
        stats = LitenpuRunStats()
        rc = int(
            lib.litenpu_context_run(
                ctypes.c_void_p(self._ctx),
                ctypes.byref(in_view),
                1,
                ctypes.byref(out_view),
                1,
                ctypes.byref(stats),
            )
        )
        if rc != LITENPU_OK:
            detail = self.last_error()
            raise RuntimeError(
                f"LiteNPU inference failed (rc={rc} {_format_strerror(lib, rc)}, "
                f"device={self.device_uri}, fallback_policy={self.fallback_policy}): "
                f"litenpu_context_last_error={detail or 'unknown error'}"
            )
        self.last_stats = {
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
        return out

    def close(self) -> None:
        """Destroy context/model/device and release resources (idempotent)."""
        ctx = getattr(self, "_ctx", None)
        model = getattr(self, "_model", None)
        dev = getattr(self, "_dev", None)
        lib = getattr(self, "_lib", None)
        self._ctx = None
        self._model = None
        self._dev = None
        self._closed = True
        if lib is not None:
            if ctx is not None:
                try:
                    lib.litenpu_context_destroy(ctypes.c_void_p(ctx))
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
    "LITENPU_IO_LAYOUT_LOGICAL",
    "LibLitenpuModel",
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
