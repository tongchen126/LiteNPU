#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Core pure-stdlib launcher utilities for upstream ``llama.cpp`` + ``libggml-litenpu.so``.

Provides:
  * Dynamic artifact discovery (``LLAMA_CPP_DIR``, ``libggml-litenpu.so``, ``liblitenpu.so``)
  * Dynamic NPU hardware & VRAM discovery via ``ctypes`` against ``liblitenpu.so``
  * Fast pure-stdlib GGUF v2/v3 header & KV metadata inspection
  * Exact compact integer-range regex generation for multi-card MoE layer overrides
  * Single-card / multi-card CLI & environment assembly and process execution
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
import ctypes
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys
from typing import Any, Mapping, Sequence


# --------------------------------------------------------------------------- #
# Constants & Canonical URI Validation                                        #
# --------------------------------------------------------------------------- #

VALID_URI_SCHEMES: tuple[str, ...] = ("npu://", "baremetal://", "mock://")

LITENPU_MONITOR_MAX_DEVICES = 16
LITENPU_MONITOR_MAX_CORES = 8

_GGUF_MAGIC = b"GGUF"
_GGUF_SUPPORTED_VERSIONS = (2, 3)

# Defensive limits for pure-stdlib GGUF header parsing (prevent OOM / DoS on corrupt files)
_GGUF_MAX_STRING_BYTES = 1024 * 1024  # 1 MiB cap for allocated key / needed string reads
_GGUF_MAX_KV_COUNT = 1_000_000
_GGUF_MAX_ARRAY_ELEMENTS = 4_194_304
_GGUF_MIN_KV_BYTES = 13  # 8B key len + 4B value type + >= 1B value payload
_GGUF_MIN_ARRAY_HEADER_BYTES = 12  # 4B elem_type + 8B count

# GGUF metadata value type IDs (gguf_metadata_value_type)
_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

_GGUF_SCALAR_STRUCT: dict[int, tuple[str, int]] = {
    _GGUF_TYPE_UINT8: ("<B", 1),
    _GGUF_TYPE_INT8: ("<b", 1),
    _GGUF_TYPE_UINT16: ("<H", 2),
    _GGUF_TYPE_INT16: ("<h", 2),
    _GGUF_TYPE_UINT32: ("<I", 4),
    _GGUF_TYPE_INT32: ("<i", 4),
    _GGUF_TYPE_FLOAT32: ("<f", 4),
    _GGUF_TYPE_BOOL: ("<B", 1),
    _GGUF_TYPE_UINT64: ("<Q", 8),
    _GGUF_TYPE_INT64: ("<q", 8),
    _GGUF_TYPE_FLOAT64: ("<d", 8),
}

_GGUF_INT_TYPES = frozenset({
    _GGUF_TYPE_UINT8,
    _GGUF_TYPE_INT8,
    _GGUF_TYPE_UINT16,
    _GGUF_TYPE_INT16,
    _GGUF_TYPE_UINT32,
    _GGUF_TYPE_INT32,
    _GGUF_TYPE_UINT64,
    _GGUF_TYPE_INT64,
})

_GGUF_INTERESTING_SUFFIXES = frozenset({
    "block_count",
    "expert_count",
    "expert_used_count",
    "context_length",
})


def get_repo_root() -> Path:
    """Return the repository root directory relative to this module."""
    return Path(__file__).resolve().parents[2]


def get_build_dir(
    *,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve ``$LITENPU_BUILD_DIR`` (defaults to ``<repo_root>/build``)."""
    root = repo_root if repo_root is not None else get_repo_root()
    env_map = os.environ if env is None else env
    raw = str(env_map.get("LITENPU_BUILD_DIR", "") or "").strip()
    if raw:
        candidate = Path(raw)
        return candidate if candidate.is_absolute() else (root / candidate)
    return root / "build"


def validate_device_uri(uri: str) -> str:
    """Validate and normalize a single canonical LiteNPU device URI."""
    cleaned = str(uri or "").strip()
    if not cleaned:
        raise ValueError(
            "Empty LiteNPU device URI; expected one of: "
            + ", ".join(VALID_URI_SCHEMES)
        )
    if not any(cleaned.startswith(scheme) for scheme in VALID_URI_SCHEMES):
        raise ValueError(
            f"Unsupported LiteNPU device URI {cleaned!r}; "
            f"must start with one of {VALID_URI_SCHEMES}"
        )
    return cleaned


def parse_uri_list(uri_spec: str) -> list[str]:
    """Parse and validate a comma-separated list of canonical LiteNPU URIs."""
    raw_items = [part.strip() for part in str(uri_spec or "").split(",") if part.strip()]
    if not raw_items:
        raise ValueError(
            "Empty LiteNPU URI specification; expected comma-separated URIs "
            f"starting with {VALID_URI_SCHEMES}"
        )
    return [validate_device_uri(item) for item in raw_items]


def _is_mock_uri_list(uris: Sequence[str]) -> bool:
    return any(u.startswith("mock://") for u in uris)


# --------------------------------------------------------------------------- #
# C ABI Struct Layouts for `driver/include/litenpu_monitor.h`                 #
# --------------------------------------------------------------------------- #


class LitenpuMonitorDeviceDesc(ctypes.Structure):
    """Exact ctypes layout matching ``litenpu_monitor_device_desc_t``."""

    _fields_ = [
        ("uri", ctypes.c_char * 32),
        ("sysfs_name", ctypes.c_char * 16),
        ("pci_bdf", ctypes.c_char * 16),
        ("dev_index", ctypes.c_uint32),
        ("bus_type", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 2),
    ]


class LitenpuMonitorInfo(ctypes.Structure):
    """Exact ctypes layout matching ``litenpu_monitor_info_t``."""

    _fields_ = [
        ("uri", ctypes.c_char * 32),
        ("name", ctypes.c_char * 32),
        ("pci_bdf", ctypes.c_char * 16),
        ("bus_type", ctypes.c_uint32),
        ("dev_index", ctypes.c_uint32),
        ("num_cores", ctypes.c_uint32),
        ("tile_m", ctypes.c_uint32),
        ("tile_n", ctypes.c_uint32),
        ("tile_k", ctypes.c_uint32),
        ("simd_k", ctypes.c_uint32),
        ("lanes_n", ctypes.c_uint32),
        ("dma_bytes", ctypes.c_uint32),
        ("feature_mask", ctypes.c_uint32),
        ("feature_mask_any", ctypes.c_uint32),
        ("dtype_mask", ctypes.c_uint32),
        ("mem_is_device_local", ctypes.c_uint32),
        ("pci_link_speed_mts", ctypes.c_uint32),
        ("pci_link_width", ctypes.c_uint32),
        ("pci_max_link_speed_mts", ctypes.c_uint32),
        ("pci_max_link_width", ctypes.c_uint32),
        ("mem_total_bytes", ctypes.c_uint64),
        ("onchip_total_bytes", ctypes.c_uint64),
    ]


class LitenpuMonitorCore(ctypes.Structure):
    """Exact ctypes layout matching ``litenpu_monitor_core_t``."""

    _fields_ = [
        ("busy_cycles", ctypes.c_uint64),
        ("stall_cycles", ctypes.c_uint64),
        ("completed_jobs", ctypes.c_uint64),
        ("active_jobs", ctypes.c_uint32),
        ("in_flight_descs", ctypes.c_uint32),
        ("queued_descs", ctypes.c_uint32),
        ("watchdog_resets", ctypes.c_uint32),
        ("reset_epoch", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 3),
    ]


class LitenpuMonitorSnapshot(ctypes.Structure):
    """Exact ctypes layout matching ``litenpu_monitor_snapshot_t``."""

    _fields_ = [
        ("timestamp_ns", ctypes.c_uint64),
        ("num_cores", ctypes.c_uint32),
        ("bus_type", ctypes.c_uint32),
        ("mem_total_bytes", ctypes.c_uint64),
        ("mem_free_bytes", ctypes.c_uint64),
        ("mem_used_bytes", ctypes.c_uint64),
        ("h2c_bytes", ctypes.c_uint64),
        ("c2h_bytes", ctypes.c_uint64),
        ("submitted_jobs", ctypes.c_uint64),
        ("completed_jobs", ctypes.c_uint64),
        ("failed_jobs", ctypes.c_uint64),
        ("active_jobs", ctypes.c_uint32),
        ("peak_qdepth", ctypes.c_uint32),
        ("watchdog_resets", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("cores", LitenpuMonitorCore * LITENPU_MONITOR_MAX_CORES),
    ]


# --------------------------------------------------------------------------- #
# Structured Data Models                                                      #
# --------------------------------------------------------------------------- #


@dataclass
class NpuDeviceInfo:
    """Dynamically discovered LiteNPU device metadata."""

    uri: str
    ggml_device_name: str
    moe_buft_name: str
    name: str = ""
    pci_bdf: str = ""
    num_cores: int = 0
    mem_total_bytes: int = 0
    mem_free_bytes: int = 0
    onchip_total_bytes: int = 0
    feature_mask: int = 0
    dtype_mask: int = 0


@dataclass
class GgufMetadata:
    """Lightweight metadata extracted from a GGUF v2/v3 file header."""

    architecture: str | None = None
    block_count: int | None = None
    expert_count: int | None = None
    expert_used_count: int | None = None
    context_length: int | None = None
    file_size_bytes: int = 0
    is_moe: bool = False
    version: int = 0
    tensor_count: int = 0
    metadata_kv_count: int = 0


@dataclass
class ArtifactPaths:
    """Resolved runtime directories and shared library locations."""

    build_dir: Path
    llama_cpp_dir: Path
    llama_bin_dir: Path
    plugin_dir: Path
    plugin_so: Path
    driver_dir: Path
    driver_so: Path


@dataclass
class LaunchPlan:
    """Complete resolved invocation plan for an upstream ``llama.cpp`` binary."""

    binary: Path
    binary_found: bool
    argv: list[str]
    env_overrides: dict[str, str]
    env: dict[str, str]
    devices: list[NpuDeviceInfo]
    artifacts: ArtifactPaths
    gguf: GgufMetadata | None
    effective_moe_mode: str
    effective_multi_npu: str
    tensor_split: str | None = None
    layer_partitions: list[tuple[int, int, int]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Artifact & Binary Discovery                                                 #
# --------------------------------------------------------------------------- #


def _normalize_dir_arg(raw: str | Path, expected_lib_name: str) -> Path:
    path = Path(raw)
    if path.name == expected_lib_name or path.suffix == ".so":
        return path.parent
    return path


def resolve_llama_binary(
    binary_name: str,
    llama_cpp_dir: Path,
    *,
    fallback_names: Sequence[str] = (),
) -> tuple[Path, bool]:
    """Locate a ``llama.cpp`` binary across build/bin, bin, and ``PATH``.

    Returns ``(resolved_path, found_on_disk)``. When no candidate exists on
    disk (for example during ``--dry-run`` on an unbuilt checkout), returns
    ``(<llama_cpp_dir>/build/bin/<binary_name>, False)``.
    """
    candidates = [binary_name, *fallback_names]
    search_dirs = (llama_cpp_dir / "build" / "bin", llama_cpp_dir / "bin")
    for name in candidates:
        for directory in search_dirs:
            cand = directory / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand, True
        which_hit = shutil.which(name)
        if which_hit:
            return Path(which_hit), True
    return llama_cpp_dir / "build" / "bin" / binary_name, False


def discover_artifacts(
    *,
    llama_cpp_dir: str | Path | None = None,
    plugin_dir: str | Path | None = None,
    driver_dir: str | Path | None = None,
    is_mock: bool = False,
    build_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> ArtifactPaths:
    """Resolve ``llama.cpp``, ``libggml-litenpu.so``, and ``liblitenpu.so`` paths."""
    env_map = os.environ if env is None else env
    resolved_build = build_dir if build_dir is not None else get_build_dir(env=env_map)

    # 1. LLAMA_CPP_DIR
    if llama_cpp_dir is not None and str(llama_cpp_dir).strip():
        resolved_llama = Path(llama_cpp_dir)
    elif str(env_map.get("LLAMA_CPP_DIR", "") or "").strip():
        resolved_llama = Path(env_map["LLAMA_CPP_DIR"].strip())
    else:
        resolved_llama = resolved_build / "llama.cpp"

    if (resolved_llama / "build" / "bin").is_dir():
        llama_bin_dir = resolved_llama / "build" / "bin"
    elif (resolved_llama / "bin").is_dir():
        llama_bin_dir = resolved_llama / "bin"
    else:
        llama_bin_dir = resolved_llama / "build" / "bin"

    # 2. libggml-litenpu.so dir
    if plugin_dir is not None and str(plugin_dir).strip():
        resolved_plugin_dir = _normalize_dir_arg(plugin_dir, "libggml-litenpu.so")
    elif str(env_map.get("LITENPU_GGML_PLUGIN_DIR", "") or "").strip():
        resolved_plugin_dir = _normalize_dir_arg(
            env_map["LITENPU_GGML_PLUGIN_DIR"].strip(),
            "libggml-litenpu.so",
        )
    else:
        primary_plugin = resolved_build / ("ggml_litenpu_mock" if is_mock else "ggml_litenpu_prod")
        fallback_plugin = resolved_build / "ggml_litenpu_cmake"
        if (primary_plugin / "libggml-litenpu.so").is_file():
            resolved_plugin_dir = primary_plugin
        elif (fallback_plugin / "libggml-litenpu.so").is_file():
            resolved_plugin_dir = fallback_plugin
        else:
            resolved_plugin_dir = primary_plugin

    # 3. liblitenpu.so dir
    if driver_dir is not None and str(driver_dir).strip():
        resolved_driver_dir = _normalize_dir_arg(driver_dir, "liblitenpu.so")
    elif str(env_map.get("LITENPU_DRIVER_DIR", "") or "").strip():
        resolved_driver_dir = _normalize_dir_arg(
            env_map["LITENPU_DRIVER_DIR"].strip(),
            "liblitenpu.so",
        )
    else:
        primary_driver = resolved_build / ("driver_mock" if is_mock else "driver_prod")
        fallback_driver = resolved_build / "driver"
        if (primary_driver / "liblitenpu.so").is_file():
            resolved_driver_dir = primary_driver
        elif (fallback_driver / "liblitenpu.so").is_file():
            resolved_driver_dir = fallback_driver
        else:
            resolved_driver_dir = primary_driver

    return ArtifactPaths(
        build_dir=resolved_build,
        llama_cpp_dir=resolved_llama,
        llama_bin_dir=llama_bin_dir,
        plugin_dir=resolved_plugin_dir,
        plugin_so=resolved_plugin_dir / "libggml-litenpu.so",
        driver_dir=resolved_driver_dir,
        driver_so=resolved_driver_dir / "liblitenpu.so",
    )


# --------------------------------------------------------------------------- #
# Dynamic Hardware & VRAM Discovery via ctypes (`liblitenpu.so`)              #
# --------------------------------------------------------------------------- #


def _decode_c_str(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()


def _load_monitor_library(driver_so: Path) -> ctypes.CDLL | None:
    """Load ``liblitenpu.so`` and configure ctypes prototypes for monitor APIs."""
    if not driver_so.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(driver_so))
    except OSError:
        return None

    try:
        lib.litenpu_monitor_list_devices.argtypes = [
            ctypes.POINTER(LitenpuMonitorDeviceDesc),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.litenpu_monitor_list_devices.restype = ctypes.c_int

        lib.litenpu_monitor_open.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.litenpu_monitor_open.restype = ctypes.c_int

        lib.litenpu_monitor_close.argtypes = [ctypes.c_void_p]
        lib.litenpu_monitor_close.restype = None

        lib.litenpu_monitor_get_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(LitenpuMonitorInfo),
        ]
        lib.litenpu_monitor_get_info.restype = ctypes.c_int

        lib.litenpu_monitor_query.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(LitenpuMonitorSnapshot),
        ]
        lib.litenpu_monitor_query.restype = ctypes.c_int
    except AttributeError:
        return None

    return lib


def _probe_single_device(
    lib: ctypes.CDLL | None,
    uri: str,
    idx: int,
    *,
    fallback_bdf: str = "",
) -> NpuDeviceInfo:
    """Query live device info & free VRAM for a single URI, degrading gracefully."""
    dev = NpuDeviceInfo(
        uri=uri,
        ggml_device_name=f"LiteNPU{idx}",
        moe_buft_name=f"LiteNPU{idx}_MoE",
        pci_bdf=fallback_bdf,
    )
    if lib is None or not uri.startswith("npu://"):
        return dev

    mon_handle = ctypes.c_void_p()
    rc = lib.litenpu_monitor_open(uri.encode("utf-8"), ctypes.byref(mon_handle))
    if rc != 0 or not mon_handle.value:
        return dev

    try:
        info = LitenpuMonitorInfo()
        if lib.litenpu_monitor_get_info(mon_handle, ctypes.byref(info)) == 0:
            dev.name = _decode_c_str(info.name)
            bdf = _decode_c_str(info.pci_bdf)
            if bdf:
                dev.pci_bdf = bdf
            dev.num_cores = int(info.num_cores)
            dev.mem_total_bytes = int(info.mem_total_bytes)
            dev.onchip_total_bytes = int(info.onchip_total_bytes)
            dev.feature_mask = int(info.feature_mask)
            dev.dtype_mask = int(info.dtype_mask)

        snap = LitenpuMonitorSnapshot()
        if lib.litenpu_monitor_query(mon_handle, ctypes.byref(snap)) == 0:
            if dev.mem_total_bytes == 0 and snap.mem_total_bytes > 0:
                dev.mem_total_bytes = int(snap.mem_total_bytes)
            dev.mem_free_bytes = int(snap.mem_free_bytes)
            if dev.num_cores == 0 and snap.num_cores > 0:
                dev.num_cores = int(snap.num_cores)
    finally:
        lib.litenpu_monitor_close(mon_handle)

    return dev


def discover_npu_devices(
    *,
    uri: str | None = None,
    driver_dir: str | Path | None = None,
    build_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> list[NpuDeviceInfo]:
    """Discover LiteNPU devices and query dynamic hardware/VRAM metadata.

    Resolution priority for target URIs:
      1. Explicit ``uri`` argument (comma-separated, e.g. ``npu://0,npu://1``)
      2. ``$LITENPU_HW_URI``
      3. ``$LITENPU_DEVICE_URI``
      4. Automatic enumeration via ``litenpu_monitor_list_devices()``
    """
    env_map = os.environ if env is None else env
    explicit_spec = (
        uri
        if (uri is not None and str(uri).strip())
        else (
            str(env_map.get("LITENPU_HW_URI", "") or "").strip()
            or str(env_map.get("LITENPU_DEVICE_URI", "") or "").strip()
            or None
        )
    )

    explicit_uris: list[str] | None = None
    if explicit_spec is not None:
        explicit_uris = parse_uri_list(explicit_spec)

    is_mock = _is_mock_uri_list(explicit_uris) if explicit_uris is not None else False
    artifacts = discover_artifacts(
        driver_dir=driver_dir,
        is_mock=is_mock,
        build_dir=build_dir,
        env=env_map,
    )
    lib = None if is_mock else _load_monitor_library(artifacts.driver_so)

    if explicit_uris is not None:
        return [
            _probe_single_device(lib, dev_uri, idx)
            for idx, dev_uri in enumerate(explicit_uris)
        ]

    if lib is None:
        return []

    desc_array = (LitenpuMonitorDeviceDesc * LITENPU_MONITOR_MAX_DEVICES)()
    count = ctypes.c_uint32(0)
    rc = lib.litenpu_monitor_list_devices(
        desc_array,
        LITENPU_MONITOR_MAX_DEVICES,
        ctypes.byref(count),
    )
    if rc != 0 or count.value == 0:
        return []

    n_found = min(int(count.value), LITENPU_MONITOR_MAX_DEVICES)
    devices: list[NpuDeviceInfo] = []
    for idx in range(n_found):
        desc = desc_array[idx]
        dev_uri = _decode_c_str(desc.uri) or f"npu://{int(desc.dev_index)}"
        bdf = _decode_c_str(desc.pci_bdf)
        devices.append(_probe_single_device(lib, dev_uri, idx, fallback_bdf=bdf))
    return devices


# --------------------------------------------------------------------------- #
# Pure-Stdlib GGUF v2/v3 Header & KV Metadata Reader                          #
# --------------------------------------------------------------------------- #


def _read_exact(fh: Any, n: int, file_size: int) -> bytes:
    if n < 0:
        raise ValueError(f"Invalid negative GGUF read length: {n}")
    pos = fh.tell()
    if pos + n > file_size:
        raise ValueError(
            f"GGUF truncated: need {n} bytes at offset {pos}, file size is {file_size}"
        )
    data = fh.read(n)
    if len(data) != n:
        raise ValueError(f"GGUF unexpected EOF: expected {n} bytes, got {len(data)}")
    return data


def _skip_bytes(fh: Any, n: int, file_size: int) -> None:
    if n < 0:
        raise ValueError(f"Invalid negative GGUF skip length: {n}")
    pos = fh.tell()
    if pos + n > file_size:
        raise ValueError(
            f"GGUF truncated: cannot skip {n} bytes at offset {pos} (file size {file_size})"
        )
    fh.seek(n, os.SEEK_CUR)


def _read_gguf_string(
    fh: Any,
    file_size: int,
    *,
    max_bytes: int = _GGUF_MAX_STRING_BYTES,
) -> str:
    (slen,) = struct.unpack("<Q", _read_exact(fh, 8, file_size))
    if slen > max_bytes:
        raise ValueError(
            f"GGUF string length {slen} exceeds maximum allowed ({max_bytes} bytes)"
        )
    raw = _read_exact(fh, slen, file_size)
    return raw.decode("utf-8", errors="replace")


def _read_gguf_key(
    fh: Any,
    file_size: int,
    *,
    max_bytes: int = _GGUF_MAX_STRING_BYTES,
) -> str | None:
    """Read a GGUF metadata key, skipping oversized keys without RAM allocation."""
    (slen,) = struct.unpack("<Q", _read_exact(fh, 8, file_size))
    if slen > max_bytes:
        _skip_bytes(fh, slen, file_size)
        return None
    raw = _read_exact(fh, slen, file_size)
    return raw.decode("utf-8", errors="replace")


def _skip_gguf_string(fh: Any, file_size: int) -> None:
    (slen,) = struct.unpack("<Q", _read_exact(fh, 8, file_size))
    _skip_bytes(fh, slen, file_size)


def _skip_gguf_value(fh: Any, vtype: int, file_size: int, *, depth: int = 0) -> None:
    if depth > 16:
        raise ValueError("GGUF array nesting exceeds maximum depth (16)")
    scalar = _GGUF_SCALAR_STRUCT.get(vtype)
    if scalar is not None:
        _skip_bytes(fh, scalar[1], file_size)
        return
    if vtype == _GGUF_TYPE_STRING:
        _skip_gguf_string(fh, file_size)
        return
    if vtype == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12, file_size))
        elem_scalar = _GGUF_SCALAR_STRUCT.get(elem_type)
        if elem_scalar is not None:
            _skip_bytes(fh, count * elem_scalar[1], file_size)
            return
        remaining = file_size - fh.tell()
        if elem_type == _GGUF_TYPE_STRING:
            if count > _GGUF_MAX_ARRAY_ELEMENTS:
                raise ValueError(
                    f"GGUF string array length {count} exceeds maximum allowed "
                    f"({_GGUF_MAX_ARRAY_ELEMENTS})"
                )
            if count * 8 > remaining:
                raise ValueError(
                    f"GGUF truncated: string array of {count} elements requires at least "
                    f"{count * 8} bytes, only {remaining} bytes remain"
                )
            for _ in range(count):
                _skip_gguf_string(fh, file_size)
            return
        if elem_type == _GGUF_TYPE_ARRAY:
            if count > _GGUF_MAX_ARRAY_ELEMENTS:
                raise ValueError(
                    f"GGUF nested array length {count} exceeds maximum allowed "
                    f"({_GGUF_MAX_ARRAY_ELEMENTS})"
                )
            if count * _GGUF_MIN_ARRAY_HEADER_BYTES > remaining:
                raise ValueError(
                    f"GGUF truncated: nested array of {count} elements requires at least "
                    f"{count * _GGUF_MIN_ARRAY_HEADER_BYTES} bytes, only {remaining} bytes remain"
                )
            for _ in range(count):
                _skip_gguf_value(fh, _GGUF_TYPE_ARRAY, file_size, depth=depth + 1)
            return
        raise ValueError(f"Unsupported GGUF array element type: {elem_type}")
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def inspect_gguf_metadata(model_path: str | Path) -> GgufMetadata | None:
    """Inspect a GGUF v2/v3 file header and extract lightweight model metadata.

    Reads only header & KV metadata (never tensor payloads), skipping unused
    arrays and strings in-place with strict bounds checks.
    Returns ``None`` gracefully when ``model_path`` does not exist.
    """
    path = Path(model_path)
    if not path.is_file():
        return None

    file_size = path.stat().st_size
    with path.open("rb") as fh:
        header = _read_exact(fh, 24, file_size)
        magic, version, tensor_count, kv_count = struct.unpack("<4sIQQ", header)
        if magic != _GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file (magic={magic!r}): {path}")
        if version not in _GGUF_SUPPORTED_VERSIONS:
            raise ValueError(
                f"Unsupported GGUF version {version} (expected {_GGUF_SUPPORTED_VERSIONS})"
            )
        if kv_count > _GGUF_MAX_KV_COUNT:
            raise ValueError(
                f"GGUF metadata_kv_count {kv_count} exceeds maximum allowed "
                f"({_GGUF_MAX_KV_COUNT})"
            )
        remaining = file_size - fh.tell()
        if kv_count * _GGUF_MIN_KV_BYTES > remaining:
            raise ValueError(
                f"GGUF truncated: metadata_kv_count {kv_count} requires at least "
                f"{kv_count * _GGUF_MIN_KV_BYTES} bytes, only {remaining} bytes remain"
            )

        architecture: str | None = None
        int_kvs: dict[str, int] = {}

        for _ in range(kv_count):
            key = _read_gguf_key(fh, file_size)
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4, file_size))

            if key is None:
                _skip_gguf_value(fh, vtype, file_size)
                continue

            if key == "general.architecture" and vtype == _GGUF_TYPE_STRING:
                architecture = _read_gguf_string(fh, file_size)
                continue

            dot_idx = key.rfind(".")
            suffix = key[dot_idx + 1 :] if dot_idx >= 0 else ""
            if suffix in _GGUF_INTERESTING_SUFFIXES and vtype in _GGUF_INT_TYPES:
                fmt, size = _GGUF_SCALAR_STRUCT[vtype]
                (val,) = struct.unpack(fmt, _read_exact(fh, size, file_size))
                int_kvs[key] = int(val)
                continue

            _skip_gguf_value(fh, vtype, file_size)

    block_count: int | None = None
    expert_count: int | None = None
    expert_used_count: int | None = None
    context_length: int | None = None

    if architecture:
        block_count = int_kvs.get(f"{architecture}.block_count")
        expert_count = int_kvs.get(f"{architecture}.expert_count")
        expert_used_count = int_kvs.get(f"{architecture}.expert_used_count")
        context_length = int_kvs.get(f"{architecture}.context_length")

    is_moe = expert_count is not None and expert_count > 1
    return GgufMetadata(
        architecture=architecture,
        block_count=block_count,
        expert_count=expert_count,
        expert_used_count=expert_used_count,
        context_length=context_length,
        file_size_bytes=file_size,
        is_moe=is_moe,
        version=version,
        tensor_count=tensor_count,
        metadata_kv_count=kv_count,
    )


# --------------------------------------------------------------------------- #
# Compact Exact Integer-Range Regex & Layer Partitioning                      #
# --------------------------------------------------------------------------- #


def _digit_class(lo: str, hi: str) -> str:
    if lo == hi:
        return lo
    return f"[{lo}-{hi}]"


def _fixed_width_range_terms(sa: str, sb: str) -> list[str]:
    """Return regex terms matching all fixed-width decimal strings ``sa <= x <= sb``."""
    width = len(sa)
    diff = 0
    while diff < width and sa[diff] == sb[diff]:
        diff += 1
    if diff == width:
        return [sa]

    prefix = sa[:diff]
    rem = width - diff
    if rem == 1:
        return [prefix + _digit_class(sa[diff], sb[diff])]

    zeros = "0" * (rem - 1)
    nines = "9" * (rem - 1)
    if sa[diff + 1 :] == zeros and sb[diff + 1 :] == nines:
        return [prefix + _digit_class(sa[diff], sb[diff]) + "[0-9]" * (rem - 1)]

    terms: list[str] = []
    lo_d = int(sa[diff])
    hi_d = int(sb[diff])

    if sa[diff + 1 :] != zeros:
        terms.extend(_fixed_width_range_terms(sa, sa[: diff + 1] + nines))
        lo_d += 1

    upper_tail = sb[diff + 1 :] != nines
    mid_hi = hi_d - 1 if upper_tail else hi_d
    if lo_d <= mid_hi:
        terms.append(prefix + _digit_class(str(lo_d), str(mid_hi)) + "[0-9]" * (rem - 1))

    if upper_tail:
        terms.extend(_fixed_width_range_terms(sb[: diff + 1] + zeros, sb))

    return terms


def build_int_range_regex(start: int, end: int) -> str:
    """Build a compact comma-free regex matching exact decimal integers ``start..end``.

    The returned pattern is safe inside ``blk\\.(<pattern>)\\.ffn_.*_exps`` and
    contains no commas (required because ``llama.cpp -ot`` splits on commas).
    """
    if start < 0 or end < start:
        raise ValueError(f"Invalid non-negative integer range: [{start}, {end}]")
    if start == end:
        return str(start)

    terms: list[str] = []
    cur = start
    while cur <= end:
        digits = len(str(cur))
        bucket_max = min(end, (10**digits) - 1)
        terms.extend(_fixed_width_range_terms(str(cur), str(bucket_max)))
        cur = bucket_max + 1
    return "|".join(terms)


def parse_tensor_split(spec: str, expected_count: int | None = None) -> list[float]:
    """Parse a comma- or slash-separated ``--tensor-split`` specification."""
    parts = [p.strip() for p in re.split(r"[,/]+", str(spec or "").strip()) if p.strip()]
    if not parts:
        raise ValueError("Empty --tensor-split specification")
    weights: list[float] = []
    for part in parts:
        try:
            val = float(part)
        except ValueError as exc:
            raise ValueError(f"Invalid --tensor-split value {part!r}") from exc
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"--tensor-split values must be finite and >= 0, got {val}")
        weights.append(val)
    if sum(weights) <= 0.0:
        raise ValueError("--tensor-split sum must be positive")
    if expected_count is not None and len(weights) != expected_count:
        raise ValueError(
            f"--tensor-split has {len(weights)} entries, but {expected_count} devices were resolved"
        )
    return weights


def _f32(val: float) -> float:
    """Round a Python float to IEEE-754 binary32 matching C++ ``float``."""
    return float(struct.unpack("<f", struct.pack("<f", float(val)))[0])


def _resolve_n_gpu_layers(block_count: int, n_gpu_layers: str | int | None) -> int:
    """Resolve ``-ngl`` to an integer matching upstream ``llama-model.cpp``."""
    if n_gpu_layers is None:
        return block_count + 1
    if isinstance(n_gpu_layers, bool):
        raise ValueError(f"Invalid --ngl value {n_gpu_layers!r}")
    if isinstance(n_gpu_layers, int):
        return n_gpu_layers if n_gpu_layers >= 0 else block_count + 1
    cleaned = str(n_gpu_layers).strip().lower()
    if cleaned in ("", "all", "auto"):
        return block_count + 1
    try:
        parsed = int(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Invalid --ngl value {n_gpu_layers!r}: expected integer, 'all', or 'auto'"
        ) from exc
    return parsed if parsed >= 0 else block_count + 1


def compute_tensor_split(
    devices: Sequence[NpuDeviceInfo],
    *,
    explicit_split: str | None = None,
) -> tuple[str, list[float]]:
    """Compute ``-ts`` ratio string and exact matching numeric weights from device VRAM.

    Never assumes fixed VRAM capacities; supports arbitrary VRAM sizes across
    all devices. The returned numeric weights match the formatted ``-ts``
    values so ``compute_layer_partitions()`` stays bit-exact with upstream
    ``llama.cpp``.
    """
    n_dev = len(devices)
    if n_dev == 0:
        raise ValueError("Cannot compute tensor split for 0 devices")

    if explicit_split is not None and str(explicit_split).strip():
        weights = parse_tensor_split(explicit_split, expected_count=n_dev)
        tokens = [
            str(int(w)) if w.is_integer() else f"{w:.9g}" for w in weights
        ]
        formatted = ",".join(tokens)
        return formatted, [float(tok) for tok in tokens]

    if all(d.mem_total_bytes > 0 for d in devices):
        mib_weights = [max(1, round(d.mem_total_bytes / (1024 * 1024))) for d in devices]
        divisor = math.gcd(*mib_weights)
        reduced = [w // divisor for w in mib_weights]
        return ",".join(str(w) for w in reduced), [float(w) for w in reduced]

    equal = [1] * n_dev
    return ",".join(str(w) for w in equal), [1.0] * n_dev


def compute_layer_partitions(
    block_count: int,
    weights: Sequence[float],
    *,
    n_gpu_layers: str | int | None = None,
) -> list[tuple[int, int, int]]:
    """Partition offloaded repeating layers across devices matching ``llama-model.cpp``.

    Mirrors upstream ``llama.cpp`` ``llama_model::load_tensors()`` exactly:
      * Includes the ``+1`` output layer slot (``n_layer_all + 1``)
      * Applies ``i_gpu_start = max(n_layer_all + 1 - n_gpu_layers, 0)`` and
        ``act_gpu_layers = min(n_gpu_layers, n_layer_all + 1)``
      * Uses IEEE-754 ``float`` cumulative normalized splits with
        ``std::upper_bound(splits, float(il - i_gpu_start) / act_gpu_layers)``

    Returns ``[(device_idx, start_layer, end_layer_inclusive), ...]`` for
    devices that receive at least one repeating layer ``0..block_count-1``.
    Layers left on CPU (when ``il < i_gpu_start``) are omitted so their expert
    tensors stay on CPU alongside their attention weights.
    """
    if block_count <= 0:
        raise ValueError(f"block_count must be positive, got {block_count}")
    if not weights:
        raise ValueError("weights must be non-empty")

    n_dev = len(weights)
    split_sum = _f32(0.0)
    cum_splits: list[float] = []
    for w in weights:
        wf = _f32(float(w))
        if not math.isfinite(wf) or wf < 0.0:
            raise ValueError(f"weights must be finite and >= 0, got {w}")
        split_sum = _f32(split_sum + wf)
        cum_splits.append(split_sum)
    if split_sum <= 0.0:
        raise ValueError("weights sum must be positive")
    for idx in range(n_dev):
        cum_splits[idx] = _f32(cum_splits[idx] / split_sum)

    ngl_eff = _resolve_n_gpu_layers(block_count, n_gpu_layers)
    i_gpu_start = max(block_count + 1 - ngl_eff, 0)
    act_gpu_layers = min(ngl_eff, block_count + 1)
    if act_gpu_layers <= 0:
        return []

    act_gpu_f32 = _f32(float(act_gpu_layers))
    per_dev_layers: dict[int, list[int]] = {}
    for layer_idx in range(block_count):
        if layer_idx < i_gpu_start or (layer_idx - i_gpu_start) >= act_gpu_layers:
            continue
        pos = _f32(_f32(float(layer_idx - i_gpu_start)) / act_gpu_f32)
        dev_idx = bisect_right(cum_splits, pos)
        if dev_idx >= n_dev:
            dev_idx = n_dev - 1
        per_dev_layers.setdefault(dev_idx, []).append(layer_idx)

    partitions: list[tuple[int, int, int]] = []
    for dev_idx in sorted(per_dev_layers):
        layers = per_dev_layers[dev_idx]
        partitions.append((dev_idx, layers[0], layers[-1]))
    return partitions


# --------------------------------------------------------------------------- #
# CLI Argument Definitions & Launch Plan Assembly                             #
# --------------------------------------------------------------------------- #


_DEFAULT_VALUE_OPTIONS: frozenset[str] = frozenset({
    # Common options (add_common_args)
    "-m", "--model",
    "--uri",
    "-c", "--ctx-size",
    "-t", "--threads",
    "-ngl", "--ngl", "--n-gpu-layers",
    "--fit",
    "--moe-mode",
    "--moe-sched-mode",
    "--moe-npu-cap",
    "--moe-vram-budget-mb",
    "--moe-bg-promote",
    "--moe-promote-interval",
    "--moe-cpu-threads",
    "--multi-npu",
    "--tensor-split",
    "--num-layers",
    "--llama-cpp-dir",
    "--plugin-dir",
    "--driver-dir",
    "--extra-arg",
    # chat.py options
    "-p", "--prompt",
    "--system",
    "-n", "--max-tokens",
    "--temperature",
    "--top-p",
    "--top-k",
    "--binary",
    # serve.py options
    "--host",
    "--port",
    "--alias", "--model-id",
    "--api-key",
    "-np", "--parallel",
})


def _extract_value_options(parser: argparse.ArgumentParser) -> frozenset[str]:
    opts: set[str] = set()
    for action in parser._actions:
        if action.nargs != 0 and action.option_strings:
            opts.update(action.option_strings)
    return frozenset(opts)


def split_passthrough_args(
    argv: Sequence[str] | None,
    *,
    parser: argparse.ArgumentParser | None = None,
) -> tuple[list[str], list[str]]:
    """Split ``argv`` on the first standalone ``--`` into launcher & passthrough args.

    Respects value-taking options so ``-p --``, ``--prompt --``, or
    ``--extra-arg --`` pass ``--`` as the option's value instead of prematurely
    splitting passthrough arguments. Also normalizes ``--extra-arg <val>`` into
    ``--extra-arg=<val>`` so values starting with ``-`` (for example
    ``--extra-arg --no-perf``) are accepted cleanly by ``argparse``.
    """
    items = list(sys.argv[1:] if argv is None else argv)
    val_opts = (
        _extract_value_options(parser)
        if parser is not None
        else _DEFAULT_VALUE_OPTIONS
    )

    normalized: list[str] = []
    passthrough: list[str] = []
    pos = 0
    while pos < len(items):
        tok = items[pos]
        if tok == "--":
            passthrough = items[pos + 1 :]
            break
        if tok == "--extra-arg" and pos + 1 < len(items):
            normalized.append(f"--extra-arg={items[pos + 1]}")
            pos += 2
            continue
        if tok in val_opts and pos + 1 < len(items):
            nxt = items[pos + 1]
            if nxt == "--":
                if len(tok) == 2 and tok.startswith("-") and not tok.startswith("--"):
                    normalized.append(f"{tok}{nxt}")
                else:
                    normalized.append(f"{tok}={nxt}")
            else:
                normalized.extend([tok, nxt])
            pos += 2
            continue
        normalized.append(tok)
        pos += 1
    return normalized, passthrough


def add_common_args(
    parser: argparse.ArgumentParser,
    *,
    default_ctx_size: int | None = None,
) -> None:
    """Register shared model, device, MoE, multi-NPU, and discovery CLI options."""
    parser.add_argument(
        "-m",
        "--model",
        required=True,
        help="Path to the GGUF model file.",
    )
    parser.add_argument(
        "--uri",
        default=None,
        help=(
            "LiteNPU device URI or comma-separated list "
            "(e.g. npu://0, npu://0,npu://1, mock://2). "
            "Defaults to $LITENPU_HW_URI / $LITENPU_DEVICE_URI / auto-discovery."
        ),
    )
    parser.add_argument(
        "-c",
        "--ctx-size",
        type=int,
        default=default_ctx_size,
        help=(
            f"Context window size (default: {default_ctx_size})."
            if default_ctx_size is not None
            else "Context window size (default: model default)."
        ),
    )
    parser.add_argument(
        "-t",
        "--threads",
        type=int,
        default=None,
        help="Number of CPU threads for host/attention compute.",
    )
    parser.add_argument(
        "-ngl",
        "--ngl",
        "--n-gpu-layers",
        dest="ngl",
        default=None,
        help=(
            "Number of layers to offload to LiteNPU ('all', 'auto', or integer). "
            "Defaults to 99 when --fit off, or omitted when --fit on so llama.cpp "
            "can auto-fit layers to free VRAM."
        ),
    )
    parser.add_argument(
        "--fit",
        choices=("off", "on"),
        default="off",
        help=(
            "Pass --fit [off|on] to llama.cpp (default: off, because upstream "
            "defaults to --fit on with a 1024 MiB safety margin that drops layers "
            "to CPU on 256 MiB-2 GiB FPGA cards)."
        ),
    )
    parser.add_argument(
        "--kv-offload",
        action="store_true",
        default=False,
        help=(
            "Allow KV cache offload to NPU VRAM (omits -nkvo). Disabled by default "
            "because LiteNPU accelerates linear/MoE GEMMs while attention/SET_ROWS "
            "runs on Host CPU."
        ),
    )

    moe = parser.add_argument_group("MoE & heterogeneous scheduling")
    moe.add_argument(
        "--moe-mode",
        choices=("auto", "cache", "cpu-moe", "none"),
        default="auto",
        help=(
            "MoE placement policy: auto (cache for MoE GGUFs, none for dense), "
            "cache (LiteNPU<i>_MoE dynamic slab cache), cpu-moe (--cpu-moe), or none."
        ),
    )
    moe.add_argument(
        "--moe-sched-mode",
        choices=("auto", "additive", "npu_first"),
        default=None,
        help="Set LITENPU_MOE_SCHED_MODE (defaults to 'auto' in cache mode).",
    )
    moe.add_argument(
        "--moe-npu-cap",
        type=int,
        default=None,
        help="Set LITENPU_MOE_NPU_CAP (max hit experts routed to NPU per decode token).",
    )
    moe.add_argument(
        "--moe-vram-budget-mb",
        type=int,
        default=None,
        help="Set LITENPU_MOE_VRAM_BUDGET_MB (optional MoE slab VRAM cap in MiB).",
    )
    moe.add_argument(
        "--moe-bg-promote",
        choices=("0", "1"),
        default=None,
        help="Set LITENPU_MOE_BG_PROMOTE (0 or 1).",
    )
    moe.add_argument(
        "--moe-promote-interval",
        type=int,
        default=None,
        help="Set LITENPU_MOE_PROMOTE_INTERVAL (minimum decode tokens between promotions).",
    )
    moe.add_argument(
        "--moe-cpu-threads",
        type=int,
        default=None,
        help="Set LITENPU_MOE_CPU_THREADS (concurrent host CPU expert worker threads).",
    )
    moe.add_argument(
        "--moe-stats",
        action="store_true",
        default=False,
        help="Set LITENPU_MOE_STATS=1 to print MoE telemetry on exit.",
    )
    moe.add_argument(
        "--offload-lm-head",
        action="store_true",
        default=False,
        help="Set LITENPU_GGML_OFFLOAD_LM_HEAD=1 to allow offloading output/lm_head.",
    )

    multi = parser.add_argument_group("Multi-NPU placement")
    multi.add_argument(
        "--multi-npu",
        choices=("auto", "layer", "off"),
        default="auto",
        help="Multi-card layer split mode: auto (layer when >1 device), layer, or off.",
    )
    multi.add_argument(
        "--tensor-split",
        default=None,
        help="Explicit comma-separated split proportions for -ts (default: dynamic VRAM ratio).",
    )
    multi.add_argument(
        "--num-layers",
        type=int,
        default=None,
        help="Override block_count for multi-card MoE regex partitioning when GGUF is absent.",
    )

    disc = parser.add_argument_group("Artifact discovery & execution")
    disc.add_argument(
        "--llama-cpp-dir",
        default=None,
        help="Path to llama.cpp checkout (default: $LLAMA_CPP_DIR or <build_dir>/llama.cpp).",
    )
    disc.add_argument(
        "--plugin-dir",
        default=None,
        help="Directory containing libggml-litenpu.so (default: $LITENPU_GGML_PLUGIN_DIR or auto).",
    )
    disc.add_argument(
        "--driver-dir",
        default=None,
        help="Directory containing liblitenpu.so (default: $LITENPU_DRIVER_DIR or auto).",
    )
    disc.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print the resolved configuration and shell command without executing.",
    )
    disc.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Additional argument passed verbatim to llama.cpp (repeatable; or use `-- ...`).",
    )


def _merge_ld_library_path(entries: Sequence[Path], existing: str | None) -> str:
    merged: list[str] = []
    seen: set[str] = set()
    for item in [str(p) for p in entries] + (existing.split(":") if existing else []):
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            merged.append(cleaned)
    return ":".join(merged)


def build_launch_plan(
    *,
    binary_name: str,
    model_path: str | Path,
    fallback_binaries: Sequence[str] = (),
    uri: str | None = None,
    devices: Sequence[NpuDeviceInfo] | None = None,
    gguf: GgufMetadata | None = None,
    inspect_gguf: bool = True,
    ngl: str | int | None = None,
    fit: str = "off",
    kv_offload: bool = False,
    ctx_size: int | None = None,
    threads: int | None = None,
    moe_mode: str = "auto",
    moe_sched_mode: str | None = None,
    moe_npu_cap: int | None = None,
    moe_vram_budget_mb: int | None = None,
    moe_bg_promote: str | int | None = None,
    moe_promote_interval: int | None = None,
    moe_cpu_threads: int | None = None,
    moe_stats: bool = False,
    offload_lm_head: bool = False,
    multi_npu: str = "auto",
    tensor_split: str | None = None,
    num_layers: int | None = None,
    llama_cpp_dir: str | Path | None = None,
    plugin_dir: str | Path | None = None,
    driver_dir: str | Path | None = None,
    tool_args: Sequence[str] = (),
    extra_args: Sequence[str] = (),
    build_dir: Path | None = None,
    base_env: Mapping[str, str] | None = None,
) -> LaunchPlan:
    """Assemble the full command line and environment for ``llama.cpp`` on LiteNPU."""
    env_map = dict(os.environ if base_env is None else base_env)
    notes: list[str] = []

    # 1. Devices
    if devices is not None:
        resolved_devices = list(devices)
    else:
        resolved_devices = discover_npu_devices(
            uri=uri,
            driver_dir=driver_dir,
            build_dir=build_dir,
            env=env_map,
        )

    if not resolved_devices:
        resolved_devices = [
            NpuDeviceInfo(
                uri="npu://",
                ggml_device_name="LiteNPU0",
                moe_buft_name="LiteNPU0_MoE",
            )
        ]
        notes.append("No NPU devices enumerated; defaulting LITENPU_HW_URI to 'npu://'.")

    is_mock = _is_mock_uri_list([d.uri for d in resolved_devices])

    # 2. Artifacts & binary
    artifacts = discover_artifacts(
        llama_cpp_dir=llama_cpp_dir,
        plugin_dir=plugin_dir,
        driver_dir=driver_dir,
        is_mock=is_mock,
        build_dir=build_dir,
        env=env_map,
    )
    binary_path, binary_found = resolve_llama_binary(
        binary_name,
        artifacts.llama_cpp_dir,
        fallback_names=fallback_binaries,
    )

    # 3. GGUF metadata
    if gguf is not None:
        resolved_gguf: GgufMetadata | None = gguf
    elif inspect_gguf:
        resolved_gguf = inspect_gguf_metadata(model_path)
    else:
        resolved_gguf = None

    # 4. Effective multi-NPU & MoE modes
    if num_layers is not None and num_layers <= 0:
        raise ValueError(f"--num-layers must be positive, got {num_layers}")
    if multi_npu not in ("auto", "layer", "off"):
        raise ValueError(f"Invalid multi_npu mode: {multi_npu!r}")
    if multi_npu == "auto":
        effective_multi_npu = "layer" if len(resolved_devices) > 1 else "off"
    elif multi_npu == "layer" and len(resolved_devices) <= 1:
        effective_multi_npu = "off"
        notes.append(
            "--multi-npu layer requested with only 1 device; "
            "using single-card mode (omitting -sm layer)."
        )
    else:
        effective_multi_npu = multi_npu

    if moe_mode not in ("auto", "cache", "cpu-moe", "none"):
        raise ValueError(f"Invalid moe_mode: {moe_mode!r}")
    if fit not in ("off", "on"):
        raise ValueError(f"Invalid fit mode: {fit!r}")
    if moe_mode == "auto":
        effective_moe_mode = (
            "cache" if (resolved_gguf is not None and resolved_gguf.is_moe) else "none"
        )
    else:
        effective_moe_mode = moe_mode

    # 5. CLI arguments
    effective_ngl: str | int | None = (
        ngl if ngl is not None else ("99" if fit == "off" else None)
    )
    argv: list[str] = [
        str(binary_path),
        "-m",
        str(model_path),
    ]
    if effective_ngl is not None:
        argv.extend(["-ngl", str(effective_ngl)])
    argv.extend(["--fit", str(fit)])
    if not kv_offload:
        argv.append("-nkvo")
    if ctx_size is not None:
        argv.extend(["-c", str(ctx_size)])
    if threads is not None:
        argv.extend(["-t", str(threads)])

    ts_formatted: str | None = None
    split_weights: list[float] | None = None
    layer_partitions: list[tuple[int, int, int]] = []

    if effective_multi_npu == "layer" and len(resolved_devices) > 1:
        ts_formatted, split_weights = compute_tensor_split(
            resolved_devices,
            explicit_split=tensor_split,
        )
        if tensor_split is None or not str(tensor_split).strip():
            unknown_vram = [
                d.ggml_device_name for d in resolved_devices if d.mem_total_bytes <= 0
            ]
            known_vram = [
                d.ggml_device_name for d in resolved_devices if d.mem_total_bytes > 0
            ]
            if unknown_vram and known_vram:
                notes.append(
                    "Partial VRAM discovery ("
                    + ", ".join(unknown_vram)
                    + " reported 0 bytes); falling back to equal -ts "
                    + f"{ts_formatted} (pass --tensor-split to override)."
                )
        argv.extend(["-sm", "layer", "-ts", ts_formatted])

    if effective_moe_mode == "cache":
        if effective_multi_npu == "layer" and len(resolved_devices) > 1:
            block_count = (
                num_layers
                if num_layers is not None
                else (resolved_gguf.block_count if resolved_gguf is not None else None)
            )
            if block_count is not None and block_count > 0:
                weights_for_layers = (
                    split_weights
                    if split_weights is not None
                    else [1.0] * len(resolved_devices)
                )
                layer_partitions = compute_layer_partitions(
                    block_count,
                    weights_for_layers,
                    n_gpu_layers=effective_ngl,
                )
                if layer_partitions:
                    for dev_idx, start_layer, end_layer in layer_partitions:
                        range_re = build_int_range_regex(start_layer, end_layer)
                        buft = resolved_devices[dev_idx].moe_buft_name
                        argv.extend(["-ot", rf"blk\.({range_re})\.ffn_.*_exps={buft}"])
                else:
                    notes.append(
                        f"No repeating layers offloaded to LiteNPU at -ngl {effective_ngl}; "
                        "omitting per-card MoE -ot overrides."
                    )
            else:
                notes.append(
                    "Model block_count unavailable; falling back to single-card "
                    f"MoE override exps={resolved_devices[0].moe_buft_name} "
                    "(pass --num-layers to partition across cards in --dry-run)."
                )
                argv.extend(["-ot", f"exps={resolved_devices[0].moe_buft_name}"])
        else:
            argv.extend(["-ot", f"exps={resolved_devices[0].moe_buft_name}"])
    elif effective_moe_mode == "cpu-moe":
        argv.append("--cpu-moe")

    argv.extend(str(a) for a in tool_args)
    argv.extend(str(a) for a in extra_args)

    # 6. Environment assembly
    ld_library_path = _merge_ld_library_path(
        [artifacts.driver_dir, artifacts.plugin_dir, artifacts.llama_bin_dir],
        env_map.get("LD_LIBRARY_PATH"),
    )
    env_overrides: dict[str, str] = {
        "LD_LIBRARY_PATH": ld_library_path,
        "GGML_BACKEND_PATH": str(artifacts.plugin_so),
        "LITENPU_HW_URI": ",".join(d.uri for d in resolved_devices),
    }

    if effective_moe_mode == "cache":
        env_overrides["LITENPU_MOE_SCHED_MODE"] = (
            str(moe_sched_mode) if moe_sched_mode else "auto"
        )
    elif moe_sched_mode is not None:
        env_overrides["LITENPU_MOE_SCHED_MODE"] = str(moe_sched_mode)

    if moe_npu_cap is not None:
        env_overrides["LITENPU_MOE_NPU_CAP"] = str(moe_npu_cap)
    if moe_vram_budget_mb is not None:
        env_overrides["LITENPU_MOE_VRAM_BUDGET_MB"] = str(moe_vram_budget_mb)
    if moe_bg_promote is not None:
        env_overrides["LITENPU_MOE_BG_PROMOTE"] = str(moe_bg_promote)
    if moe_promote_interval is not None:
        env_overrides["LITENPU_MOE_PROMOTE_INTERVAL"] = str(moe_promote_interval)
    if moe_cpu_threads is not None:
        env_overrides["LITENPU_MOE_CPU_THREADS"] = str(moe_cpu_threads)
    if moe_stats:
        env_overrides["LITENPU_MOE_STATS"] = "1"
    if offload_lm_head:
        env_overrides["LITENPU_GGML_OFFLOAD_LM_HEAD"] = "1"

    merged_env = dict(env_map)
    merged_env.update(env_overrides)

    return LaunchPlan(
        binary=binary_path,
        binary_found=binary_found,
        argv=argv,
        env_overrides=env_overrides,
        env=merged_env,
        devices=resolved_devices,
        artifacts=artifacts,
        gguf=resolved_gguf,
        effective_moe_mode=effective_moe_mode,
        effective_multi_npu=effective_multi_npu,
        tensor_split=ts_formatted,
        layer_partitions=layer_partitions,
        notes=notes,
    )


def _format_bytes_mib(nbytes: int) -> str:
    if nbytes <= 0:
        return "unknown"
    mib = nbytes / (1024.0 * 1024.0)
    if mib >= 1024.0:
        return f"{mib / 1024.0:.2f} GiB ({int(round(mib))} MiB)"
    return f"{int(round(mib))} MiB"


def format_launch_plan(plan: LaunchPlan) -> str:
    """Format a human-readable dry-run summary plus copy-pasteable shell command."""
    lines: list[str] = ["[LiteNPU llama.cpp Launch Plan]"]
    lines.append(
        f"  binary       : {plan.binary}"
        + ("" if plan.binary_found else " (not found on disk)")
    )
    lines.append(f"  plugin       : {plan.artifacts.plugin_so}")
    lines.append(f"  driver       : {plan.artifacts.driver_so}")
    lines.append(f"  moe_mode     : {plan.effective_moe_mode}")
    lines.append(
        f"  multi_npu    : {plan.effective_multi_npu}"
        + (f" (-ts {plan.tensor_split})" if plan.tensor_split else "")
    )
    if plan.gguf is not None:
        g = plan.gguf
        kind = (
            f"MoE ({g.expert_count} experts, top-{g.expert_used_count})"
            if g.is_moe
            else "Dense"
        )
        lines.append(
            f"  gguf         : arch={g.architecture or 'unknown'}, "
            f"layers={g.block_count if g.block_count is not None else 'unknown'}, "
            f"ctx={g.context_length if g.context_length is not None else 'unknown'}, "
            f"type={kind}, size={_format_bytes_mib(g.file_size_bytes)}"
        )
    else:
        lines.append("  gguf         : not inspected (file absent)")

    lines.append("  devices      :")
    for idx, dev in enumerate(plan.devices):
        vram_str = _format_bytes_mib(dev.mem_total_bytes)
        free_str = _format_bytes_mib(dev.mem_free_bytes) if dev.mem_free_bytes > 0 else "n/a"
        detail = f"{dev.ggml_device_name} ({dev.uri})"
        if dev.pci_bdf:
            detail += f" bdf={dev.pci_bdf}"
        if dev.num_cores > 0:
            detail += f" cores={dev.num_cores}"
        detail += f" vram={vram_str} free={free_str}"
        part = next((p for p in plan.layer_partitions if p[0] == idx), None)
        if part is not None:
            detail += f" layers={part[1]}..{part[2]}"
        lines.append(f"    - {detail}")

    for note in plan.notes:
        lines.append(f"  note         : {note}")

    env_prefix = " ".join(
        f"{key}={shlex.quote(val)}" for key, val in plan.env_overrides.items()
    )
    cmd_str = " ".join(shlex.quote(tok) for tok in plan.argv)
    lines.append("")
    lines.append(f"{env_prefix} {cmd_str}")
    return "\n".join(lines)


def run_launch_plan(plan: LaunchPlan, *, exec_replace: bool = False) -> int:
    """Execute a ``LaunchPlan`` via ``subprocess.run`` or ``os.execvpe``."""
    if not plan.binary_found and not plan.binary.is_file():
        print(
            f"[litenpu-llamacpp] Error: llama.cpp binary not found: {plan.binary}\n"
            f"  Set --llama-cpp-dir or $LLAMA_CPP_DIR to a built llama.cpp directory.",
            file=sys.stderr,
        )
        return 127

    if not plan.artifacts.plugin_so.is_file():
        print(
            f"[litenpu-llamacpp] Error: LiteNPU ggml plugin not found: {plan.artifacts.plugin_so}\n"
            f"  Build adapters/ggml or set --plugin-dir / $LITENPU_GGML_PLUGIN_DIR.",
            file=sys.stderr,
        )
        return 127

    if exec_replace:
        os.execvpe(str(plan.binary), plan.argv, plan.env)
        return 0  # pragma: no cover

    proc = subprocess.run(plan.argv, env=plan.env, check=False)
    return int(proc.returncode)
